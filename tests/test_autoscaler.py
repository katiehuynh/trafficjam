"""Autoscaler: adds a worker when requests wait too long, removes one when
every worker has been idle for a while.

`_reconcile(profile)` is one decision step; the background loop just calls
it every 2s. Tests call it directly.
"""
import asyncio
import time

from conftest import fast_settings, make_request

from gateway.autoscaler import Autoscaler
from gateway.metrics import Metrics
from gateway.scheduler import Scheduler
from gateway.workers import WorkerPool


def _setup(**settings_kw):
    settings_kw.setdefault("scale_cooldown_s", 0.0)
    settings = fast_settings(**settings_kw)
    metrics = Metrics()
    holder = {}
    scheduler = Scheduler(settings, metrics, get_workers=lambda: holder["pool"].workers)
    pool = WorkerPool(settings, metrics, scheduler)
    holder["pool"] = pool
    return Autoscaler(settings, scheduler, pool, metrics), scheduler, pool


def _active(pool, profile="large"):
    return [w for w in pool.workers_of(profile) if not w.draining]


def test_scales_up_when_head_of_line_wait_is_long():
    async def go():
        auto, sched, pool = _setup(scale_up_queue_wait_s=3.0, max_workers_large=4)
        pool.add_worker("large")
        sched.enqueue(make_request(model="large", age_s=10.0))
        auto._reconcile("large")
        assert len(_active(pool)) == 2
        pool.kill(10)
    asyncio.run(go())


def test_does_not_scale_up_for_short_waits():
    """Queue length alone is not a reason to scale: only wait time is."""
    async def go():
        auto, sched, pool = _setup(scale_up_queue_wait_s=3.0)
        pool.add_worker("large")
        for _ in range(50):
            sched.enqueue(make_request(model="large", age_s=0.0))
        auto._reconcile("large")
        assert len(_active(pool)) == 1
        pool.kill(10)
    asyncio.run(go())


def test_never_exceeds_max_workers():
    async def go():
        auto, sched, pool = _setup(max_workers_large=2)
        pool.set_size("large", 2)
        sched.enqueue(make_request(model="large", age_s=60.0))
        auto._reconcile("large")
        assert len(_active(pool)) == 2
        pool.kill(10)
    asyncio.run(go())


def test_cooldown_prevents_back_to_back_scaling():
    async def go():
        auto, sched, pool = _setup(scale_cooldown_s=60.0, max_workers_large=4)
        pool.add_worker("large")
        sched.enqueue(make_request(model="large", age_s=60.0))
        auto._reconcile("large")
        auto._reconcile("large")
        assert len(_active(pool)) == 2  # second call was inside the cooldown
        pool.kill(10)
    asyncio.run(go())


def test_scales_down_when_all_workers_idle():
    async def go():
        auto, _, pool = _setup(scale_down_idle_s=20.0, min_workers_large=1)
        pool.set_size("large", 3)
        for w in pool.workers:
            w.last_busy = time.monotonic() - 60
        auto._reconcile("large")
        assert len(_active(pool)) == 2
        pool.kill(10)
    asyncio.run(go())


def test_no_scale_down_while_any_worker_busy_or_at_min():
    async def go():
        auto, _, pool = _setup(scale_down_idle_s=20.0, min_workers_large=1)
        pool.set_size("large", 2)
        pool.workers[0].last_busy = time.monotonic() - 60  # idle
        pool.workers[1].last_busy = time.monotonic()       # busy just now
        auto._reconcile("large")
        assert len(_active(pool)) == 2

        pool.set_size("large", 1)
        for w in pool.workers:
            w.last_busy = time.monotonic() - 60
        auto._reconcile("large")
        assert len(_active(pool)) == 1  # already at min_workers_large
        pool.kill(10)
    asyncio.run(go())


def test_profiles_scale_independently():
    async def go():
        auto, sched, pool = _setup()
        pool.add_worker("large")
        pool.add_worker("small")
        sched.enqueue(make_request(model="small", age_s=60.0))
        auto._reconcile("large")
        auto._reconcile("small")
        assert len(_active(pool, "large")) == 1
        assert len(_active(pool, "small")) == 2
        pool.kill(10)
    asyncio.run(go())
