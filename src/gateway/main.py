"""FastAPI front door: OpenAI-style generate endpoint + ops APIs.

- POST /v1/generate  (sync JSON or SSE streaming)
- GET  /health, /metrics (Prometheus), /api/stats, /dashboard
- Admin: /admin/tenants, /admin/billing, /admin/chaos/kill, /admin/scale

Auth is a simple per-tenant API key in `X-API-Key` (demo-grade; in
production this would be a signed JWT / API gateway integration).
"""
from __future__ import annotations

import asyncio
import hmac
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.background import BackgroundTask

from .config import Settings
from .dashboard import dashboard_html
from .models import ChaosKillRequest, ErrorResponse, GenerateRequest, GenerateResponse, ScaleRequest
from .service import ConcurrencyExceeded, GatewayService, QueueFull, RateLimited
from .workers import CompletedRequest


def create_app(settings: Settings | None = None) -> FastAPI:
    service = GatewayService(settings or Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await service.start()
        yield
        await service.stop()

    app = FastAPI(title="Inference Gateway", lifespan=lifespan)
    app.state.service = service

    def require_tenant(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        tenant = service.tenants.auth(x_api_key)
        if tenant is None:
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
        return tenant

    def require_admin(
        x_admin_api_key: str | None = Header(default=None, alias="X-Admin-API-Key"),
    ) -> None:
        if service.settings.admin_api_key is None:
            raise HTTPException(status_code=404, detail="admin endpoints are disabled")
        if x_admin_api_key is None or not hmac.compare_digest(
            x_admin_api_key.encode(), service.settings.admin_api_key.encode()
        ):
            raise HTTPException(status_code=401, detail="missing or invalid X-Admin-API-Key")

    # -- inference ------------------------------------------------------
    @app.post("/v1/generate", response_model=GenerateResponse,
              responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse},
                         502: {"model": ErrorResponse}, 504: {"model": ErrorResponse}})
    async def generate(req: GenerateRequest, request: Request,
                       x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        tenant = require_tenant(x_api_key)

        def outcome(status: int) -> None:  # gw_requests_total{tenant, status}
            service.metrics.inc_labeled("requests_total", tenant=tenant.id, status=status)

        try:
            qreq = await service.submit(tenant, req)
        except (RateLimited, ConcurrencyExceeded, QueueFull) as e:
            outcome(e.status_code)
            raise HTTPException(status_code=e.status_code, detail=e.detail,
                                headers={"Retry-After": "2"}) from None
        if req.stream:
            outcome(200)  # headers go out now; later failures arrive as SSE error events
            # The background task runs even if the generator never started
            # (client vanished before the first byte); release() is idempotent.
            return StreamingResponse(
                _stream_tokens(service, qreq), media_type="text/event-stream",
                background=BackgroundTask(_finalize, service, qreq))
        try:
            result: CompletedRequest = await asyncio.wait_for(
                qreq.done, timeout=service.settings.request_timeout_s + 10)
        except asyncio.CancelledError:
            # Client disconnected (or the server is stopping): free the GPU
            # slot and bill partial work, then let the cancellation propagate.
            # Swallowing it would leave the request generating for nobody.
            service.cancel(qreq)
            outcome(499)  # client closed request (nginx convention)
            raise
        except TimeoutError as e:  # gateway timeout, or expired while queued
            service.cancel(qreq)
            outcome(504)
            raise HTTPException(status_code=504, detail=str(e) or "request timed out") from None
        except Exception as e:  # noqa: BLE001 - translate worker failures to 502
            outcome(502)
            raise HTTPException(status_code=502, detail=f"inference failed: {e}") from e
        finally:
            service.release(qreq)
        outcome(200)
        return _to_response(result)

    # -- ops ------------------------------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok", "queue_depth": service.scheduler.total_queued(),
                "workers": len([w for w in service.pool.workers if w.alive])}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return service.metrics.prometheus()

    @app.get("/api/stats")
    async def stats():
        return JSONResponse(service.stats())

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard():
        return dashboard_html()

    @app.get("/")
    async def root():
        return {"service": "inference-gateway",
                "dashboard": "/dashboard", "metrics": "/metrics", "stats": "/api/stats"}

    # -- admin ----------------------------------------------------------
    @app.get("/admin/tenants", dependencies=[Depends(require_admin)])
    async def tenants():
        return [{"id": t.id, "name": t.name, "tier": t.tier.name,
                 "active": t.active, "requests_ok": t.requests_ok,
                 "requests_rejected": t.requests_rejected} for t in service.tenants.all()]

    @app.get("/admin/billing", dependencies=[Depends(require_admin)])
    async def billing():
        return [{"tenant_id": t.id, "tier": t.tier.name,
                 "prompt_tokens": t.prompt_tokens, "completion_tokens": t.completion_tokens,
                 "cost_usd": round(t.cost_usd, 4)} for t in service.tenants.all()]

    @app.post("/admin/chaos/kill", dependencies=[Depends(require_admin)])
    async def chaos_kill(req: ChaosKillRequest):
        if req.profile is not None and req.profile not in service.settings.profiles:
            raise HTTPException(status_code=400, detail="unknown profile")
        killed = service.pool.kill(req.count, req.profile)
        return {"killed": killed}

    @app.post("/admin/scale", dependencies=[Depends(require_admin)])
    async def scale(req: ScaleRequest):
        if req.profile not in service.settings.profiles:
            raise HTTPException(status_code=400, detail="unknown profile")
        service.pool.set_size(req.profile, req.count)
        return {"profile": req.profile, "target": req.count}

    @app.post("/admin/autoscale", dependencies=[Depends(require_admin)])
    async def autoscale(body: dict):
        enabled = bool(body.get("enabled", True))
        service.autoscaler.enabled = enabled
        return {"autoscale_enabled": enabled}

    return app


async def _stream_tokens(service: GatewayService, qreq):
    """SSE token stream. On client disconnect we cancel the request so the
    GPU doesn't keep burning tokens nobody reads."""
    waiter = asyncio.ensure_future(_await_done(service, qreq))
    getter: asyncio.Future | None = None
    try:
        while True:
            # Wait for a token OR for the request to fail/expire, so an error
            # that never produces the end-of-stream sentinel cannot hang us.
            getter = asyncio.ensure_future(qreq.token_queue.get())
            await asyncio.wait({getter, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if not getter.done():
                getter.cancel()
                if qreq.token_queue.empty():
                    break  # request ended without a sentinel
                continue
            tok = getter.result()
            if tok is None:
                break
            yield f"data: {json.dumps({'id': qreq.id, 'token': tok})}\n\n"
        while not qreq.token_queue.empty():  # flush tokens racing the finish
            tok = qreq.token_queue.get_nowait()
            if tok is not None:
                yield f"data: {json.dumps({'id': qreq.id, 'token': tok})}\n\n"
        try:
            await waiter  # surface any terminal error before [DONE]
        except HTTPException as e:
            yield f"data: {json.dumps({'error': e.detail})}\n\n"
            return
        except asyncio.CancelledError:
            if not waiter.cancelled():
                raise
            yield f"data: {json.dumps({'error': 'request cancelled'})}\n\n"
            return
        yield "data: [DONE]\n\n"
    except (asyncio.CancelledError, GeneratorExit):
        service.cancel(qreq)
        raise
    finally:
        # A disconnect can land while we wait on the queue: cancel both helper
        # tasks, or the getter would block on the token queue forever (leak).
        for task in (getter, waiter):
            if task is not None and not task.done():
                task.cancel()
        service.release(qreq)


async def _finalize(service: GatewayService, qreq) -> None:
    """Runs after the response ends, however it ended."""
    if not qreq.done.done():
        service.cancel(qreq)  # response gone but generation still running
    service.release(qreq)


async def _await_done(service: GatewayService, qreq):
    try:
        return await asyncio.wait_for(qreq.done, timeout=service.settings.request_timeout_s + 10)
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e)) from None
    except RuntimeError as e:  # e.g. gateway shutting down
        raise HTTPException(status_code=503, detail=str(e)) from None


def _to_response(r: CompletedRequest) -> GenerateResponse:
    return GenerateResponse(
        id=r.id, tenant_id=r.tenant_id, model=r.model, text=r.text,
        prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
        ttft_ms=round(r.ttft_ms, 1), e2e_ms=round(r.e2e_ms, 1),
        preemptions=r.preemptions, fell_back=r.fell_back,
    )


app = create_app()
