"""Load behavior and quota boundaries: noisy neighbors and concurrent rate limiting."""
from __future__ import annotations

import asyncio

from conftest import fast_profiles, fast_settings, wait_until
from gateway.config import TenantTier
from gateway.metrics import percentile
from gateway.models import GenerateRequest
from gateway.service import ConcurrencyExceeded, GatewayService, RateLimited
from gateway.tenants import Tenant, TenantRegistry

HUGE = TenantTier("huge", req_per_min=1_000_000, tokens_per_min=100_000_000, max_concurrency=10_000, default_priority=1)


def gen(**kw) -> GenerateRequest:
    kw.setdefault("prompt", "hello world")
    kw.setdefault("model", "large")
    kw.setdefault("allow_fallback", False)
    return GenerateRequest(**kw)


def service_with(*tenants: Tenant, **settings_kw) -> GatewayService:
    settings_kw.setdefault("min_workers_small", 0)
    settings_kw.setdefault("fallback_after_s", 1000.0)
    settings_kw.setdefault("request_timeout_s", 60.0)
    reg = TenantRegistry()
    for t in tenants:
        reg.add(t)
    svc = GatewayService(fast_settings(**settings_kw), reg)
    svc.autoscaler.enabled = False
    return svc


# -- noisy neighbor ----------------------------------------------------------

async def test_noisy_low_priority_neighbor_does_not_break_high_priority_ttft_slo():
    """A batch tenant floods the only worker while a VIP sends a burst. VIP p99 TTFT
    must stay inside the SLO, and the batch work must still finish, exactly once."""
    slo_ms = 400.0
    noisy = Tenant(id="noisy", name="noisy", api_key="n", tier=HUGE)
    vip = Tenant(id="vip", name="vip", api_key="v", tier=HUGE)
    svc = service_with(noisy, vip, profiles=fast_profiles(max_batch=4), min_workers_large=1, max_queue=10_000)
    await svc.start()
    try:
        flood = [await svc.submit(noisy, gen(prompt=f"batch {i}", max_tokens=40, priority=2)) for i in range(48)]
        await wait_until(lambda: svc.pool.workers[0].batch and svc.scheduler.total_queued() > 20)

        burst = []
        for i in range(24):  # bursty arrivals, a few ms apart
            burst.append(await svc.submit(vip, gen(prompt=f"urgent {i}", max_tokens=6, priority=0)))
            await asyncio.sleep(0.004 if i % 6 else 0.03)

        vip_results = await asyncio.wait_for(asyncio.gather(*(q.done for q in burst)), 10)
        batch_results = await asyncio.wait_for(asyncio.gather(*(q.done for q in flood)), 30)

        ttft_p99 = percentile(sorted(r.ttft_ms for r in vip_results), 99)
        assert ttft_p99 <= slo_ms, f"VIP p99 TTFT {ttft_p99:.0f}ms breached the {slo_ms:.0f}ms SLO"
        assert svc.metrics.counters["preemptions"] > 0, "VIP got capacity by preempting the flood"
        assert all(r.completion_tokens == 40 for r in batch_results), "no batch request lost or truncated"
        # Preempted work is recomputed, but the customer is billed for the output once.
        assert noisy.completion_tokens == 48 * 40
        assert noisy.requests_ok == 48 and vip.requests_ok == 24
    finally:
        await svc.stop()


async def test_round_robin_keeps_one_tenant_from_monopolising_a_priority_class():
    a = Tenant(id="a", name="a", api_key="a", tier=HUGE)
    b = Tenant(id="b", name="b", api_key="b", tier=HUGE)
    svc = service_with(a, b, profiles=fast_profiles(max_batch=1), min_workers_large=1, max_queue=10_000)
    await svc.start()
    try:
        hog = [await svc.submit(a, gen(max_tokens=10, priority=1)) for _ in range(30)]
        single = await svc.submit(b, gen(max_tokens=10, priority=1))
        await asyncio.wait_for(single.done, 10)
        finished_hog = sum(1 for q in hog if q.done.done())
        assert finished_hog <= 3, f"tenant b waited behind {finished_hog} of a's 30 requests"
    finally:
        await svc.stop()


# -- quota boundaries --------------------------------------------------------

async def _burst(svc, tenant, n, **req_kw):
    outcomes = await asyncio.gather(*(svc.submit(tenant, gen(**req_kw)) for _ in range(n)), return_exceptions=True)
    accepted = [o for o in outcomes if not isinstance(o, BaseException)]
    rejected = [o for o in outcomes if isinstance(o, BaseException)]
    return accepted, rejected


async def test_concurrent_requests_cannot_exceed_requests_per_minute():
    tier = TenantTier("rpm", req_per_min=10, tokens_per_min=10_000_000, max_concurrency=1000, default_priority=1)
    t = Tenant(id="t", name="t", api_key="t", tier=tier)
    svc = service_with(t)
    accepted, rejected = await _burst(svc, t, 60)
    assert len(accepted) == 10, "exactly the bucket capacity, never more"
    assert all(isinstance(e, RateLimited) for e in rejected)
    assert t.active == 10


async def test_concurrent_requests_cannot_exceed_tokens_per_minute():
    # est tokens per request = len(prompt)//4 + max_tokens = 10 + 90 = 100; capacity 1000 -> 10 requests
    tier = TenantTier("tpm", req_per_min=100_000, tokens_per_min=1000, max_concurrency=1000, default_priority=1)
    t = Tenant(id="t", name="t", api_key="t", tier=tier)
    svc = service_with(t)
    accepted, rejected = await _burst(svc, t, 60, prompt="x" * 40, max_tokens=90)
    assert len(accepted) == 10
    assert all(isinstance(e, RateLimited) and "tokens_per_min" in e.detail for e in rejected)


async def test_request_rejected_by_token_limit_does_not_burn_request_quota():
    tier = TenantTier("tpm", req_per_min=20, tokens_per_min=100, max_concurrency=1000, default_priority=1)
    t = Tenant(id="t", name="t", api_key="t", tier=tier)
    svc = service_with(t)
    before = t.req_bucket._tokens
    _, rejected = await _burst(svc, t, 30, prompt="x" * 40, max_tokens=500)  # est 510 > 100: always rejected
    assert len(rejected) == 30
    assert t.req_bucket._tokens >= before - 0.01, "30 rejected requests must not have consumed RPM budget"


async def test_request_rejected_by_concurrency_cap_is_refunded_both_quotas():
    tier = TenantTier("cap", req_per_min=100, tokens_per_min=100_000, max_concurrency=1, default_priority=1)
    t = Tenant(id="t", name="t", api_key="t", tier=tier)
    svc = service_with(t)
    accepted, rejected = await _burst(svc, t, 20, max_tokens=10)
    assert len(accepted) == 1
    assert all(isinstance(e, ConcurrencyExceeded) for e in rejected)
    est = len("hello world") // 4 + 10
    assert t.req_bucket._tokens >= 100 - 1 - 0.1
    assert t.token_bucket._tokens >= 100_000 - est - 1.0
