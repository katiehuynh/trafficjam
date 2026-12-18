"""Failure-mode tests: preemption round-trips, disconnects, crashes, stalls,
autoscaler behavior, starvation, and shutdown.

These run real workers on fast model profiles (about 1 ms per token) inside
pytest-asyncio's event loop, so every scenario finishes in well under a second.
"""
from __future__ import annotations

import asyncio
import contextlib

import httpx

from conftest import fast_profiles, fast_settings, make_request, make_tenant, wait_until
from gateway.config import TenantTier
from gateway.main import _stream_tokens, create_app
from gateway.models import GenerateRequest
from gateway.scheduler import Scheduler
from gateway.service import GatewayService, QueueFull
from gateway.tenants import Tenant, TenantRegistry

BIG = TenantTier("big", req_per_min=100_000, tokens_per_min=10_000_000, max_concurrency=1000, default_priority=1)


def make_service(**settings_kw) -> tuple[GatewayService, Tenant]:
    settings_kw.setdefault("min_workers_large", 0)
    settings_kw.setdefault("min_workers_small", 0)
    settings_kw.setdefault("fallback_after_s", 1000.0)
    settings_kw.setdefault("request_timeout_s", 60.0)
    settings = fast_settings(**settings_kw)
    reg = TenantRegistry()
    tenant = Tenant(id="t", name="t", api_key="k", tier=BIG)
    reg.add(tenant)
    svc = GatewayService(settings, reg)
    svc.autoscaler.enabled = False  # tests drive the autoscaler by hand
    return svc, tenant


def gen(**kw) -> GenerateRequest:
    kw.setdefault("prompt", "hello world")
    kw.setdefault("model", "large")
    kw.setdefault("allow_fallback", False)
    return GenerateRequest(**kw)


async def drain_stream(q) -> list[str]:
    tokens = []
    while (tok := await asyncio.wait_for(q.token_queue.get(), 5)) is not None:
        tokens.append(tok)
    return tokens


# -- preemption round trip ---------------------------------------------------

async def test_preempted_stream_resumes_without_duplicates_or_drops_and_bills_once():
    svc, tenant = make_service(profiles=fast_profiles(max_batch=1), min_workers_large=1)
    await svc.start()
    try:
        low = await svc.submit(tenant, gen(prompt="the low priority prompt", max_tokens=80, priority=2, stream=True))
        await wait_until(lambda: low.tokens_generated >= 10)
        high = await svc.submit(tenant, gen(prompt="urgent", max_tokens=5, priority=0))

        high_result = await asyncio.wait_for(high.done, 5)
        low_result = await asyncio.wait_for(low.done, 5)
        streamed = await drain_stream(low)

        assert low_result.preemptions >= 1, "the low-priority request should have been evicted"
        assert high_result.preemptions == 0
        # Client saw every token exactly once, in order, and the stream equals the final text.
        assert len(streamed) == 80
        assert "".join(streamed) == low_result.text
        assert low_result.completion_tokens == 80
        # Billing: counted once for both requests, never for the discarded first attempt.
        assert tenant.requests_ok == 2
        assert tenant.completion_tokens == 80 + 5
        assert svc.metrics.counters["preemptions"] >= 1
    finally:
        await svc.stop()


async def test_preemption_is_capped_so_a_request_cannot_be_evicted_forever():
    svc, _ = make_service(max_preemptions=2)
    sched = svc.scheduler
    worker = svc.pool.add_worker("large")
    victim = make_request(priority=2, tenant=make_tenant("a"))
    victim.preemptions = 2  # already evicted twice
    worker.batch.append(victim)
    urgent = make_request(priority=0, tenant=make_tenant("b"))
    assert sched._try_preempt(urgent, "large") is False
    victim.preemptions = 1
    assert sched._try_preempt(urgent, "large") is True
    worker.kill()


# -- client disconnects ------------------------------------------------------

async def test_cancelling_a_running_request_frees_the_slot_and_bills_partial_tokens():
    svc, tenant = make_service(min_workers_large=1)
    await svc.start()
    try:
        q = await svc.submit(tenant, gen(max_tokens=500))
        worker = svc.pool.workers[0]
        await wait_until(lambda: q.tokens_generated >= 5)
        assert tenant.active == 1

        svc.cancel(q)

        assert worker.batch == [], "GPU slot must be free immediately, not at the next tick"
        assert tenant.active == 0, "concurrency slot released"
        assert q.done.cancelled()
        assert tenant.requests_ok == 0, "a cancelled request is not a success"
        assert tenant.completion_tokens >= 5, "tokens already generated are still billed"
        assert tenant.completion_tokens < 500
        billed = tenant.completion_tokens
        await asyncio.sleep(0.05)
        assert tenant.completion_tokens == billed, "billed once, no further generation"
        assert svc.metrics.counters["requests_cancelled"] == 1
    finally:
        await svc.stop()


async def test_cancelling_a_queued_request_removes_it_without_cost():
    svc, tenant = make_service(profiles=fast_profiles(max_batch=1), min_workers_large=1)
    await svc.start()
    try:
        blocker = await svc.submit(tenant, gen(max_tokens=400))
        queued = await svc.submit(tenant, gen(max_tokens=10))
        await wait_until(lambda: svc.scheduler.total_queued() == 1)

        svc.cancel(queued)

        assert svc.scheduler.total_queued() == 0
        assert queued.done.cancelled()
        assert tenant.active == 1  # only the blocker is still counted
        svc.cancel(blocker)
    finally:
        await svc.stop()


async def test_release_is_idempotent():
    svc, tenant = make_service()
    a = await svc.submit(tenant, gen())
    b = await svc.submit(tenant, gen())
    assert tenant.active == 2
    svc.release(a)
    svc.release(a)
    svc.release(a)
    assert tenant.active == 1, "double release must not free someone else's slot"
    svc.release(b)
    assert tenant.active == 0


async def test_http_client_disconnect_releases_gpu_slot_and_concurrency():
    app = create_app(fast_settings())
    svc: GatewayService = app.state.service
    acme = svc.tenants.auth("sk-acme-enterprise-001")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            call = asyncio.create_task(client.post(
                "/v1/generate", headers={"X-API-Key": "sk-acme-enterprise-001"},
                json={"prompt": "hi", "max_tokens": 512, "model": "large", "allow_fallback": False}))
            await wait_until(lambda: any(w.batch for w in svc.pool.workers))
            assert acme.active == 1

            call.cancel()  # what the server sees when the client hangs up
            with contextlib.suppress(asyncio.CancelledError):
                await call

            await wait_until(lambda: not any(w.batch for w in svc.pool.workers), msg="GPU slot leaked")
            assert acme.active == 0
            assert svc.metrics.counters["requests_cancelled"] == 1


# -- streaming integrity -----------------------------------------------------

async def test_stream_does_not_hang_when_request_expires_in_the_queue():
    # No workers at all, so the request can only expire. The SSE reader must
    # get an error event and finish instead of waiting forever.
    svc, tenant = make_service(request_timeout_s=0.2)
    await svc.start()
    try:
        q = await svc.submit(tenant, gen(stream=True))
        events = []

        async def consume():
            async for chunk in _stream_tokens(svc, q):
                events.append(chunk)

        await asyncio.wait_for(consume(), timeout=5)
        assert any("error" in e for e in events)
        assert not any("[DONE]" in e for e in events)
        assert tenant.active == 0
        assert svc.metrics.counters["requests_expired"] == 1
    finally:
        await svc.stop()


async def test_expiry_runs_even_when_no_scheduling_event_arrives():
    # Regression: the scheduler used to sleep until the next event, so with all
    # workers stalled nothing ever expired.
    svc, tenant = make_service(request_timeout_s=0.1, profiles=fast_profiles(max_batch=1), min_workers_large=1)
    await svc.start()
    try:
        w = svc.pool.workers[0]
        w._tick_s = lambda: 3600.0  # stalled GPU: no completions, so no wakeups
        await svc.submit(tenant, gen(max_tokens=50))
        waiting = await svc.submit(tenant, gen(max_tokens=5))
        await wait_until(lambda: w.batch)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(waiting.done, 3)
        assert waiting.done.done() and isinstance(waiting.done.exception(), TimeoutError)
    finally:
        await svc.stop()


# -- worker failure injection ------------------------------------------------

async def test_crashing_worker_requeues_its_batch_and_requests_still_complete():
    svc, tenant = make_service()
    await svc.start()
    try:
        bad = svc.pool.add_worker("large")
        good = svc.pool.add_worker("large")

        def boom():
            raise RuntimeError("GPU fell off the bus")
        bad._decode_tick = boom

        q = await svc.submit(tenant, gen(max_tokens=10))
        result = await asyncio.wait_for(q.done, 5)

        assert result.completion_tokens == 10 and result.preemptions >= 1
        assert bad.alive is False, "a crashed worker must never stay schedulable"
        assert good.alive
        assert svc.metrics.counters["worker_crashes"] == 1
        assert svc.metrics.counters["requests_requeued_after_death"] >= 1
        svc.release(q)
        assert tenant.active == 0
        svc.pool.reap_once()
        assert bad not in svc.pool.workers, "dead workers are removed, not accumulated"
        assert tenant.requests_ok == 1 and tenant.completion_tokens == 10
    finally:
        await svc.stop()


async def test_stalled_worker_is_detected_killed_and_its_requests_recovered():
    svc, tenant = make_service(worker_stall_timeout_s=0.15)
    await svc.start()
    try:
        stuck = svc.pool.add_worker("large")
        stuck._tick_s = lambda: 3600.0  # decode never returns
        q = await svc.submit(tenant, gen(max_tokens=8))
        await wait_until(lambda: q in stuck.batch)
        healthy = svc.pool.add_worker("large")

        async def watchdog():
            while True:
                svc.pool.reap_once()
                await asyncio.sleep(0.02)
        dog = asyncio.create_task(watchdog())
        try:
            result = await asyncio.wait_for(q.done, 5)
        finally:
            dog.cancel()

        assert result.completion_tokens == 8
        assert svc.metrics.counters["worker_stalls"] == 1
        assert not stuck.alive and stuck.batch == []
        assert healthy.alive
    finally:
        await svc.stop()


# -- autoscaler --------------------------------------------------------------

async def _drive(svc, stop: asyncio.Event, timeline: list[int]) -> None:
    while not stop.is_set():
        for profile in ("large", "small"):
            svc.autoscaler._reconcile(profile)
        svc.pool.reap_once()
        timeline.append(len([w for w in svc.pool.workers_of("large") if not w.draining]))
        await asyncio.sleep(0.02)


async def test_scale_from_zero_then_back_to_zero_without_dropping_requests_or_oscillating():
    svc, tenant = make_service(
        max_workers_large=3, scale_up_queue_wait_s=0.05, scale_cooldown_s=0.1, scale_down_idle_s=0.2)
    await svc.start()
    stop, timeline = asyncio.Event(), []
    driver = asyncio.create_task(_drive(svc, stop, timeline))
    try:
        assert timeline == [] and svc.pool.workers == [], "starts at zero workers"
        reqs = [await svc.submit(tenant, gen(max_tokens=25)) for _ in range(14)]
        results = await asyncio.wait_for(asyncio.gather(*(r.done for r in reqs)), 10)

        assert all(r.completion_tokens == 25 for r in results), "no request dropped or truncated"
        assert max(timeline) >= 2, "load spike scaled up"

        await wait_until(lambda: timeline and timeline[-1] == 0, timeout_s=5, msg="did not scale to zero")
        # One rise followed by one fall: no up/down/up flapping.
        counts = [x for i, x in enumerate(timeline) if i == 0 or x != timeline[i - 1]]
        peak = counts.index(max(counts))
        assert counts[: peak + 1] == sorted(counts[: peak + 1]), f"scaled down mid-spike: {counts}"
        assert counts[peak:] == sorted(counts[peak:], reverse=True), f"scaled back up after peak: {counts}"
    finally:
        stop.set()
        await driver
        await svc.stop()


async def test_scale_down_never_removes_a_worker_with_requests_in_flight():
    svc, tenant = make_service(
        min_workers_large=1, max_workers_large=2, scale_down_idle_s=0.0, scale_cooldown_s=0.0)
    await svc.start()
    try:
        extra = svc.pool.add_worker("large")
        busy = await svc.submit(tenant, gen(max_tokens=300))
        await wait_until(lambda: busy.tokens_generated > 3)
        for _ in range(20):
            svc.autoscaler._reconcile("large")
            svc.pool.reap_once()
            await asyncio.sleep(0.01)
        result = await asyncio.wait_for(busy.done, 5)
        assert result.completion_tokens == 300, "the request survived the scale-down pressure"
        assert extra.alive or extra not in svc.pool.workers
    finally:
        await svc.stop()


async def test_scale_up_revives_a_draining_worker_instead_of_creating_a_new_one():
    svc, _ = make_service(max_workers_large=2, scale_up_queue_wait_s=0.5, scale_cooldown_s=0.0)
    worker = svc.pool.add_worker("large")
    worker.draining = True
    svc.scheduler.enqueue(make_request(model="large", age_s=5.0))
    svc.autoscaler._reconcile("large")
    assert worker.draining is False
    assert len(svc.pool.workers) == 1, "reused the warm worker, no cold start"
    worker.kill()


# -- starvation --------------------------------------------------------------

async def test_aging_promotes_long_waiting_low_priority_requests():
    svc, _ = make_service(aging_interval_s=30.0)
    sched: Scheduler = svc.scheduler
    old_low = make_request(priority=2, tenant_id="t1", age_s=65.0)  # waited >2 intervals
    fresh_high = make_request(priority=0, tenant_id="t1")
    sched.enqueue(old_low)
    sched.enqueue(fresh_high)

    sched._apply_aging()

    assert old_low.priority == 0 and old_low.base_priority == 2
    assert svc.metrics.counters["requests_aged"] == 1
    assert sched._next_request("large") is old_low, "oldest request in the top class goes first"
    assert sched._next_request("large") is fresh_high


async def test_low_priority_work_completes_under_sustained_high_priority_load():
    svc, tenant = make_service(
        profiles=fast_profiles(max_batch=2), min_workers_large=1, aging_interval_s=0.15,
        max_preemptions=1000, max_queue=100_000)
    await svc.start()
    stop = asyncio.Event()

    async def hammer():  # keeps priority-0 work queued behind a full worker, forever
        while not stop.is_set():
            await svc.submit(tenant, gen(prompt="vip", max_tokens=6, priority=0))
            await asyncio.sleep(0.001)
    task = asyncio.create_task(hammer())
    try:
        await wait_until(lambda: svc.scheduler.total_queued() > 5, msg="never saturated")
        starving = await svc.submit(tenant, gen(prompt="starving", max_tokens=6, priority=2))
        result = await asyncio.wait_for(starving.done, 8)
        assert result.completion_tokens == 6
        assert svc.metrics.counters["requests_aged"] >= 1, "it got through only because aging promoted it"
        assert svc.scheduler.total_queued() > 0, "high-priority backlog was still present"
    finally:
        stop.set()
        await task
        await svc.stop()


# -- shutdown ----------------------------------------------------------------

async def test_graceful_shutdown_drains_in_flight_requests_and_refuses_new_ones():
    svc, tenant = make_service(min_workers_large=1, shutdown_drain_s=5.0)
    await svc.start()
    q = await svc.submit(tenant, gen(max_tokens=40))
    await wait_until(lambda: q.tokens_generated > 0)

    stopping = asyncio.create_task(svc.stop())
    await wait_until(lambda: svc.draining)
    try:
        await svc.submit(tenant, gen())
        raise AssertionError("new work must be refused while draining")
    except QueueFull:
        pass
    result = await asyncio.wait_for(q.done, 5)
    await stopping
    assert result.completion_tokens == 40, "in-flight request finished, not truncated"
