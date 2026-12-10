"""Scheduler: decides which queued request runs next, and on which worker.

These tests use StubWorker (see conftest.py), so they never generate
tokens: they only check queueing and placement decisions.
"""
import asyncio

from conftest import StubWorker, make_request

from gateway.config import Settings
from gateway.metrics import Metrics
from gateway.scheduler import Scheduler


def _sched(workers, **settings_kw):
    m = Metrics()
    return Scheduler(Settings(**settings_kw), m, get_workers=lambda: workers), m


# -- ordering ---------------------------------------------------------------

def test_strict_priority_order():
    async def go():
        s, _ = _sched([])
        for p in (2, 1, 0):
            s.enqueue(make_request(p))
        assert [s._next_request("large").priority for _ in range(3)] == [0, 1, 2]
    asyncio.run(go())


def test_tenant_round_robin_within_priority():
    async def go():
        s, _ = _sched([])
        s.enqueue(make_request(1, "t1"))
        s.enqueue(make_request(1, "t1"))
        s.enqueue(make_request(1, "t2"))
        got = [s._next_request("large").tenant_id for _ in range(3)]
        assert got == ["t1", "t2", "t1"], got  # t2 not starved by t1's burst
    asyncio.run(go())


def test_noisy_tenant_burst_does_not_starve_others():
    """A tenant with 10 queued requests still only gets every other slot."""
    async def go():
        s, _ = _sched([])
        for _ in range(10):
            s.enqueue(make_request(1, "noisy"))
        s.enqueue(make_request(1, "quiet"))
        first_two = {s._next_request("large").tenant_id for _ in range(2)}
        assert first_two == {"noisy", "quiet"}
    asyncio.run(go())


def test_fifo_within_one_tenant():
    async def go():
        s, _ = _sched([])
        reqs = [make_request(1, "t1") for _ in range(3)]
        for r in reqs:
            s.enqueue(r)
        assert [s._next_request("large") for _ in range(3)] == reqs
    asyncio.run(go())


def test_next_request_only_returns_matching_model():
    async def go():
        s, _ = _sched([])
        small = make_request(0, model="small")
        large = make_request(2, model="large")
        s.enqueue(small)
        s.enqueue(large)
        assert s._next_request("large") is large  # priority 0 'small' is skipped
        assert s._next_request("large") is None
        assert s._next_request("small") is small
    asyncio.run(go())


def test_queue_bookkeeping_helpers():
    async def go():
        s, _ = _sched([])
        assert s.total_queued() == 0
        assert s.oldest_wait_s("large") == 0.0
        s.enqueue(make_request(1, model="large", age_s=5.0))
        s.enqueue(make_request(0, model="small", age_s=1.0))
        assert s.total_queued() == 2
        assert 5.0 <= s.oldest_wait_s("large") < 6.0
        assert 1.0 <= s.oldest_wait_s("small") < 2.0
    asyncio.run(go())


def test_requeue_front_resets_progress_and_jumps_queue():
    async def go():
        s, _ = _sched([])
        waiting = make_request(1)
        s.enqueue(waiting)
        evicted = make_request(1)
        evicted.tokens_generated = 3
        evicted.prefilled = True
        s.requeue_front(evicted)
        assert s.queues[1][0] is evicted
        assert evicted.tokens_generated == 0 and evicted.prefilled is False
    asyncio.run(go())


# -- dispatch ---------------------------------------------------------------

def test_dispatch_packs_workers_and_wakes_on_free_slot():
    async def go():
        w = StubWorker("large-0", max_batch=2)
        s, m = _sched([w])
        for _ in range(3):
            s.enqueue(make_request(1))
        s._dispatch()
        assert len(w.batch) == 2 and s.total_queued() == 1
        # free a slot -> scheduler refills
        w.batch.pop(0)
        s._dispatch()
        assert len(w.batch) == 2 and s.total_queued() == 0
        assert m.counters["requests_dispatched"] == 3
    asyncio.run(go())


def test_dispatch_spreads_load_to_least_busy_worker():
    async def go():
        a, b = StubWorker("large-a", max_batch=4), StubWorker("large-b", max_batch=4)
        s, _ = _sched([a, b])
        for _ in range(4):
            s.enqueue(make_request(1))
        s._dispatch()
        assert len(a.batch) == 2 and len(b.batch) == 2
    asyncio.run(go())


def test_dispatch_skips_dead_draining_and_wrong_profile_workers():
    async def go():
        dead = StubWorker("large-dead")
        dead.alive = False
        draining = StubWorker("large-drain")
        draining.draining = True
        small = StubWorker("small-0", profile_name="small")
        s, _ = _sched([dead, draining, small], preemption_enabled=False)
        s.enqueue(make_request(1, model="large"))
        s._dispatch()
        assert not dead.batch and not draining.batch and not small.batch
        assert s.total_queued() == 1  # stays queued until a usable worker exists
    asyncio.run(go())


# -- preemption -------------------------------------------------------------

def test_preemption_evicts_lower_priority_batch():
    async def go():
        w = StubWorker("large-0", max_batch=2)
        s, m = _sched([w])
        low = [make_request(2), make_request(2)]
        for r in low:
            w.assign(r)
        urgent = make_request(0)
        assert s._try_preempt(urgent, "large") is True
        assert w.batch == [urgent]
        assert s.total_queued() == 2  # evicted requests requeued at head
        assert all(r.preemptions == 1 for r in low)
        assert m.counters["preemptions"] == 2
    asyncio.run(go())


def test_dispatch_preemption_does_not_leave_urgent_request_queued():
    async def go():
        w = StubWorker("large-0", max_batch=1)
        s, _ = _sched([w])
        low_priority = make_request(2)
        urgent = make_request(0)
        w.assign(low_priority)
        s.enqueue(urgent)

        s._dispatch()

        assert w.batch == [urgent]
        assert s.total_queued() == 1
        assert s.queues[2][0] is low_priority
    asyncio.run(go())


def test_no_preemption_against_equal_or_higher_priority():
    async def go():
        w = StubWorker("large-0", max_batch=2)
        s, _ = _sched([w])
        w.assign(make_request(0))
        assert s._try_preempt(make_request(1), "large") is False
        assert s._try_preempt(make_request(0), "large") is False
        assert len(w.batch) == 1
    asyncio.run(go())


def test_no_preemption_of_mixed_batch():
    """A batch holding even one request as important as the newcomer is
    never evicted (prevents thrash)."""
    async def go():
        w = StubWorker("large-0", max_batch=2)
        s, _ = _sched([w])
        w.assign(make_request(2))
        w.assign(make_request(1))
        assert s._try_preempt(make_request(1), "large") is False
        assert len(w.batch) == 2
    asyncio.run(go())


def test_preemption_picks_least_important_batch():
    async def go():
        pro = StubWorker("large-pro", max_batch=1)
        free = StubWorker("large-free", max_batch=1)
        s, _ = _sched([pro, free])
        pro.assign(make_request(1))
        free.assign(make_request(2))
        urgent = make_request(0)
        assert s._try_preempt(urgent, "large") is True
        assert free.batch == [urgent]  # priority-2 batch evicted, priority-1 untouched
        assert len(pro.batch) == 1 and pro.batch[0].priority == 1
    asyncio.run(go())


def test_preemption_can_be_disabled():
    async def go():
        w = StubWorker("large-0", max_batch=1)
        s, _ = _sched([w], preemption_enabled=False)
        low = make_request(2)
        w.assign(low)
        s.enqueue(make_request(0))
        s._dispatch()
        assert w.batch == [low]
        assert s.total_queued() == 1
    asyncio.run(go())


# -- fallback and expiry ----------------------------------------------------

def test_fallback_after_long_wait():
    async def go():
        s, m = _sched([], fallback_after_s=0.01)
        r = make_request(1, model="large", age_s=5.0)
        s.enqueue(r)
        s._apply_fallbacks()
        assert r.model == "small" and r.fell_back
        assert m.counters["fallbacks"] == 1
    asyncio.run(go())


def test_no_fallback_when_disallowed_or_not_waited_long_enough():
    async def go():
        s, m = _sched([], fallback_after_s=8.0)
        opted_out = make_request(1, model="large", allow_fallback=False, age_s=60.0)
        fresh = make_request(1, model="large", age_s=0.0)
        s.enqueue(opted_out)
        s.enqueue(fresh)
        s._apply_fallbacks()
        assert opted_out.model == "large" and fresh.model == "large"
        assert m.counters["fallbacks"] == 0
    asyncio.run(go())


def test_reap_expired_requests():
    async def go():
        s, m = _sched([], request_timeout_s=0.01)
        r = make_request(1, age_s=5.0)
        s.enqueue(r)
        s._reap_expired()
        assert s.total_queued() == 0
        assert isinstance(r.done.exception(), TimeoutError)
        assert m.counters["requests_expired"] == 1
    asyncio.run(go())


def test_run_loop_dispatches_enqueued_work():
    """The background loop wakes on enqueue and places the request."""
    async def go():
        w = StubWorker("large-0")
        s, m = _sched([w])
        task = asyncio.create_task(s.run())
        try:
            s.enqueue(make_request(1))
            for _ in range(50):
                if w.batch:
                    break
                await asyncio.sleep(0.001)
            assert len(w.batch) == 1
            assert m.gauges["queue_depth"] == 0
        finally:
            task.cancel()
    asyncio.run(go())
