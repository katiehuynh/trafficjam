"""Simulated GPU workers and the worker pool.

These run real GPUWorker tasks with fast model profiles (see conftest.py),
so a request finishes in a few milliseconds.
"""
import asyncio

import pytest

from conftest import fast_settings, make_request, make_tenant
from gateway.metrics import Metrics
from gateway.scheduler import Scheduler
from gateway.workers import CompletedRequest, GPUWorker, WorkerPool, next_token


def _pool(**settings_kw):
    settings = fast_settings(**settings_kw)
    metrics = Metrics()
    holder = {}
    scheduler = Scheduler(settings, metrics, get_workers=lambda: holder["pool"].workers)
    pool = WorkerPool(settings, metrics, scheduler)
    holder["pool"] = pool
    return pool, scheduler, metrics


async def _wait_until(cond, timeout=2.0):  # noqa: ASYNC109
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.001)


# -- a single worker --------------------------------------------------------

def test_worker_completes_request_and_meters_tenant():
    async def go():
        pool, _, metrics = _pool()
        w = pool.add_worker("large")
        tenant = make_tenant("acme")
        r = make_request(1, tenant=tenant, max_tokens=5)
        w.assign(r)
        result: CompletedRequest = await asyncio.wait_for(r.done, 2)

        assert result.completion_tokens == 5
        assert len(result.text.split()) == 5
        assert result.model == "large"
        assert 0 < result.ttft_ms <= result.e2e_ms
        assert tenant.requests_ok == 1 and tenant.completion_tokens == 5
        assert tenant.cost_usd > 0
        assert metrics.counters["requests_completed"] == 1
        assert metrics.counters["tokens_generated"] == 5
        assert w.batch == []
        w.kill()
    asyncio.run(go())


def test_worker_streams_each_token_then_end_sentinel():
    async def go():
        pool, _, _ = _pool()
        w = pool.add_worker("small")
        r = make_request(1, model="small", max_tokens=3, stream=True)
        w.assign(r)
        result = await asyncio.wait_for(r.done, 2)
        streamed = [r.token_queue.get_nowait() for _ in range(r.token_queue.qsize())]
        assert streamed[-1] is None
        assert "".join(streamed[:-1]) == result.text
        w.kill()
    asyncio.run(go())


def test_generated_text_is_deterministic_per_prompt():
    async def go():
        a = make_request(prompt="same prompt")
        b = make_request(prompt="same prompt")
        c = make_request(prompt="different prompt")
        assert next_token(a) == next_token(b)
        assert next_token(a) != next_token(c)
    asyncio.run(go())


def test_cancelled_request_stops_without_billing():
    async def go():
        pool, _, _ = _pool()
        w = pool.add_worker("large")
        tenant = make_tenant()
        r = make_request(tenant=tenant, max_tokens=1000)
        r.cancelled = True
        w.assign(r)
        await _wait_until(lambda: r.done.done())
        assert r.done.cancelled()
        assert tenant.requests_ok == 0 and tenant.cost_usd == 0
        w.kill()
    asyncio.run(go())


def test_decode_gets_slower_as_batch_grows():
    async def go():
        settings = fast_settings()
        w = GPUWorker("large-x", settings.profiles["large"], Metrics(),
                      on_change=lambda: None, on_death=lambda reqs: None)
        empty = w._tick_s()
        w.batch = [make_request() for _ in range(4)]
        assert w._tick_s() > empty
        assert w.free_slots == settings.profiles["large"].max_batch - 4
    asyncio.run(go())


# -- the pool ---------------------------------------------------------------

def test_killed_worker_requeues_in_flight_requests():
    async def go():
        pool, scheduler, metrics = _pool()
        w = pool.add_worker("large")
        r = make_request(max_tokens=100_000)
        w.assign(r)
        await _wait_until(lambda: r.tokens_generated > 0)

        assert pool.kill(1) == 1
        await _wait_until(lambda: scheduler.total_queued() == 1)

        assert scheduler.queues[r.priority][0] is r
        assert r.preemptions == 1 and r.tokens_generated == 0
        assert not r.done.done()  # the client sees extra latency, not an error
        assert metrics.counters["worker_kills"] == 1
        assert metrics.counters["requests_requeued_after_death"] == 1
        assert metrics.gauges["workers_large"] == 0
    asyncio.run(go())


def test_kill_respects_count_and_profile():
    async def go():
        pool, _, _ = _pool()
        for _ in range(2):
            pool.add_worker("large")
        pool.add_worker("small")
        assert pool.kill(5, profile="small") == 1
        assert len(pool.workers_of("small")) == 0
        assert len(pool.workers_of("large")) == 2
        assert pool.kill(1) == 1
        assert len(pool.workers_of("large")) == 1
        pool.kill(10)
    asyncio.run(go())


def test_set_size_grows_and_drains():
    async def go():
        pool, _, metrics = _pool()
        pool.set_size("large", 3)
        assert len(pool.workers_of("large")) == 3
        assert metrics.gauges["workers_large"] == 3

        pool.set_size("large", 1)
        draining = [w for w in pool.workers if w.draining]
        assert len(draining) == 2  # scale-down is graceful: drain, don't kill
        assert all(w.alive for w in draining)
        pool.kill(10)
    asyncio.run(go())


def test_worker_ids_are_unique_and_named_by_profile():
    async def go():
        pool, _, _ = _pool()
        ids = [pool.add_worker(p).id for p in ("large", "small", "large")]
        assert len(set(ids)) == 3
        assert ids[0].startswith("large-") and ids[1].startswith("small-")
        pool.kill(10)
    asyncio.run(go())


@pytest.mark.parametrize("profile", ["large", "small"])
def test_pricing_follows_model_profile(profile):
    async def go():
        pool, _, _ = _pool()
        w = pool.add_worker(profile)
        tenant = make_tenant()
        r = make_request(tenant=tenant, model=profile, prompt="x" * 400, max_tokens=100)
        w.assign(r)
        await asyncio.wait_for(r.done, 2)
        price = pool.settings.profiles[profile].price_per_1k_tokens
        assert tenant.cost_usd == pytest.approx((100 + 100) / 1000 * price)
        w.kill()
    asyncio.run(go())
