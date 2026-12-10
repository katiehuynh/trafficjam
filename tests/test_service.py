"""GatewayService: admission control and end-to-end flow without HTTP.

Admission control runs three checks, in order, before a request is queued:
  1. rate limits (token buckets)     -> RateLimited (429)
  2. per-tenant concurrency cap      -> ConcurrencyExceeded (429)
  3. global queue capacity           -> QueueFull (429, "load shedding")
"""
import asyncio

import pytest
from conftest import fast_settings

from gateway.config import TenantTier
from gateway.models import GenerateRequest
from gateway.service import ConcurrencyExceeded, GatewayService, QueueFull, RateLimited
from gateway.tenants import Tenant, TenantRegistry


def _service(tier: TenantTier | None = None, **settings_kw) -> tuple[GatewayService, Tenant]:
    tier = tier or TenantTier("test", req_per_min=1000, tokens_per_min=1_000_000,
                              max_concurrency=100, default_priority=1)
    reg = TenantRegistry()
    tenant = Tenant(id="t", name="t", api_key="k", tier=tier)
    reg.add(tenant)
    return GatewayService(fast_settings(**settings_kw), reg), tenant


def _req(**kw) -> GenerateRequest:
    kw.setdefault("prompt", "hello world")
    kw.setdefault("max_tokens", 4)
    return GenerateRequest(**kw)


# -- admission control (no workers needed) ------------------------------------

def test_accepted_request_is_queued_and_counted():
    async def go():
        svc, tenant = _service()
        q = await svc.submit(tenant, _req(model="large"))
        assert svc.scheduler.total_queued() == 1
        assert tenant.active == 1
        assert q.model == "large" and q.priority == 1  # tier default priority
        assert svc.metrics.counters["requests_accepted"] == 1
        svc.release(q)
        assert tenant.active == 0
    asyncio.run(go())


def test_explicit_priority_overrides_tier_default():
    async def go():
        svc, tenant = _service()
        q = await svc.submit(tenant, _req(priority=0))
        assert q.priority == 0
    asyncio.run(go())


def test_rate_limit_rejects_with_429():
    async def go():
        tier = TenantTier("tiny", req_per_min=1, tokens_per_min=1_000_000,
                          max_concurrency=100, default_priority=1)
        svc, tenant = _service(tier)
        await svc.submit(tenant, _req())
        with pytest.raises(RateLimited) as exc:
            await svc.submit(tenant, _req())
        assert exc.value.status_code == 429
        assert "requests_per_min" in exc.value.detail
        assert tenant.requests_rejected == 1
        assert svc.metrics.counters["rate_limited"] == 1
    asyncio.run(go())


def test_token_quota_rejects_oversized_request():
    async def go():
        tier = TenantTier("tiny", req_per_min=100, tokens_per_min=10,
                          max_concurrency=100, default_priority=1)
        svc, tenant = _service(tier)
        with pytest.raises(RateLimited, match="tokens_per_min"):
            await svc.submit(tenant, _req(max_tokens=50))
    asyncio.run(go())


def test_concurrency_cap_rejects_until_released():
    async def go():
        tier = TenantTier("tiny", req_per_min=100, tokens_per_min=1_000_000,
                          max_concurrency=1, default_priority=1)
        svc, tenant = _service(tier)
        first = await svc.submit(tenant, _req())
        with pytest.raises(ConcurrencyExceeded):
            await svc.submit(tenant, _req())
        svc.release(first)
        await svc.submit(tenant, _req())  # slot freed -> accepted again
    asyncio.run(go())


def test_full_queue_sheds_load():
    async def go():
        svc, tenant = _service(max_queue=2)
        await svc.submit(tenant, _req())
        await svc.submit(tenant, _req())
        with pytest.raises(QueueFull):
            await svc.submit(tenant, _req())
        assert svc.metrics.counters["requests_shed"] == 1
        # shed requests count against availability
        assert svc.stats()["slos"]["availability"]["actual"] < 1.0
    asyncio.run(go())


def test_auto_model_picks_least_loaded_profile():
    async def go():
        svc, tenant = _service()
        svc.pool.add_worker("large")
        svc.pool.add_worker("small")
        for _ in range(3):
            await svc.submit(tenant, _req(model="large"))
        q = await svc.submit(tenant, _req(model="auto"))
        assert q.model == "small"
        svc.pool.kill(10)
    asyncio.run(go())


def test_unknown_model_name_is_treated_as_auto():
    async def go():
        svc, tenant = _service()
        q = await svc.submit(tenant, _req(model="gpt-9000"))
        assert q.model in ("large", "small")
    asyncio.run(go())


def test_cancel_marks_request():
    async def go():
        svc, tenant = _service()
        q = await svc.submit(tenant, _req())
        svc.cancel(q)
        assert q.cancelled
    asyncio.run(go())


# -- end to end (real scheduler + workers, no HTTP) ---------------------------

def test_end_to_end_request_completes_and_bills():
    async def go():
        svc, tenant = _service()
        await svc.start()
        try:
            q = await svc.submit(tenant, _req(max_tokens=6))
            result = await asyncio.wait_for(q.done, 5)
            assert result.completion_tokens == 6
            stats = svc.stats()
            assert stats["tenants"][0]["requests_ok"] == 1
            assert stats["tenants"][0]["cost_usd"] > 0
            assert stats["latency"]["e2e_ms"]["n"] == 1
        finally:
            await svc.stop()
    asyncio.run(go())


def test_end_to_end_urgent_request_preempts_batch_work():
    """Fill the only large worker with priority-2 work, then an urgent
    priority-0 request evicts it and finishes first."""
    async def go():
        svc, tenant = _service(min_workers_large=1, min_workers_small=0)
        svc.autoscaler.enabled = False
        await svc.start()
        try:
            batch = [await svc.submit(tenant, _req(priority=2, model="large", max_tokens=512,
                                                   allow_fallback=False))
                     for _ in range(4)]  # fast profile max_batch=4
            for _ in range(200):
                if all(r.started_at for r in batch):
                    break
                await asyncio.sleep(0.005)

            urgent = await svc.submit(tenant, _req(priority=0, model="large", max_tokens=3))
            result = await asyncio.wait_for(urgent.done, 5)

            assert result.completion_tokens == 3
            assert svc.metrics.counters["preemptions"] == 4
            assert all(r.preemptions >= 1 and not r.done.done() for r in batch)
        finally:
            await svc.stop()
    asyncio.run(go())


def test_end_to_end_chaos_kill_recovers_transparently():
    async def go():
        svc, tenant = _service(min_workers_large=1, min_workers_small=0)
        await svc.start()
        try:
            q = await svc.submit(tenant, _req(model="large", max_tokens=200, allow_fallback=False))
            for _ in range(200):
                if q.tokens_generated > 0:
                    break
                await asyncio.sleep(0.005)
            svc.pool.kill(1)
            svc.pool.add_worker("large")  # replacement capacity
            result = await asyncio.wait_for(q.done, 5)
            assert result.completion_tokens == 200
            assert result.preemptions == 1
        finally:
            await svc.stop()
    asyncio.run(go())


@pytest.mark.xfail(strict=True, reason=(
    "Known bug: when a streaming request is requeued (worker death or "
    "preemption), it restarts from token 0, and the tokens it already sent "
    "are sent to the client a second time."))
def test_streaming_request_is_not_duplicated_after_requeue():
    async def go():
        svc, tenant = _service(min_workers_large=1, min_workers_small=0)
        await svc.start()
        try:
            q = await svc.submit(tenant, _req(model="large", max_tokens=200, stream=True,
                                              allow_fallback=False))
            for _ in range(200):
                if q.tokens_generated >= 20:
                    break
                await asyncio.sleep(0.005)
            svc.pool.kill(1)
            svc.pool.add_worker("large")
            await asyncio.wait_for(q.done, 5)
            streamed = []
            while not q.token_queue.empty():
                streamed.append(q.token_queue.get_nowait())
            assert len(streamed) - 1 == 200  # minus the end-of-stream sentinel
        finally:
            await svc.stop()
    asyncio.run(go())
