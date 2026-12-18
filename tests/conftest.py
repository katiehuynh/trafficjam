"""Shared test helpers.

Most components are tested in isolation with small fakes:

- `make_request(...)` builds a QueuedRequest (what the scheduler queues).
- `StubWorker` stands in for a GPU worker: it only tracks its batch, it
  never runs, so scheduler tests are synchronous and deterministic.
- `fast_settings(...)` returns Settings whose simulated models run in
  microseconds, so tests that use real workers finish quickly.

QueuedRequest holds an asyncio Future, so anything that builds one must
run inside an event loop; tests do that with `asyncio.run(...)`.
"""
from __future__ import annotations

import asyncio
import itertools
import time

from gateway.config import TIERS, ModelProfile, Settings
from gateway.scheduler import QueuedRequest
from gateway.tenants import Tenant

_ids = itertools.count()


def make_tenant(tenant_id: str = "t1", tier: str = "pro") -> Tenant:
    return Tenant(id=tenant_id, name=tenant_id, api_key=f"k-{tenant_id}", tier=TIERS[tier])


def make_request(
    priority: int = 1,
    tenant_id: str = "t1",
    *,
    tenant: Tenant | None = None,
    model: str = "large",
    allow_fallback: bool = True,
    age_s: float = 0.0,
    max_tokens: int = 4,
    prompt: str = "hello",
    stream: bool = False,
) -> QueuedRequest:
    """Build a queued request. Must be called inside a running event loop.

    `age_s` backdates `enqueued_at`, which is how tests simulate a request
    that has already waited a long time (for fallback / expiry / autoscale).
    """
    tenant = tenant or make_tenant(tenant_id)
    return QueuedRequest(
        id=f"r{next(_ids)}-p{priority}-{tenant.id}",
        tenant=tenant, tenant_id=tenant.id, priority=priority,
        prompt=prompt, prompt_tokens=max(1, len(prompt) // 4), max_tokens=max_tokens,
        model=model, allow_fallback=allow_fallback,
        enqueued_at=time.monotonic() - age_s, stream=stream,
        token_queue=asyncio.Queue(), done=asyncio.get_running_loop().create_future(),
    )


class StubWorker:
    """Minimal WorkerLike: holds a batch, never generates anything."""

    def __init__(self, wid: str, profile_name: str = "large", max_batch: int = 8):
        self.id = wid
        self.profile_name = profile_name
        self.draining = False
        self.alive = True
        self.batch: list[QueuedRequest] = []
        self._max = max_batch

    @property
    def free_slots(self) -> int:
        return self._max - len(self.batch)

    def assign(self, req: QueuedRequest) -> None:
        self.batch.append(req)

    def evict(self, reqs: list[QueuedRequest]) -> None:
        for r in reqs:
            if r in self.batch:
                self.batch.remove(r)


def fast_profiles(max_batch: int = 4) -> dict[str, ModelProfile]:
    """Model profiles that take ~1ms per token, for quick real-worker tests."""
    return {
        "large": ModelProfile("large", prefill_ms_per_token=0.01, decode_ms_per_token=1.0,
                              max_batch=max_batch, price_per_1k_tokens=2.00),
        "small": ModelProfile("small", prefill_ms_per_token=0.01, decode_ms_per_token=1.0,
                              max_batch=max_batch, price_per_1k_tokens=0.20),
    }


def fast_settings(**overrides) -> Settings:
    overrides.setdefault("profiles", fast_profiles())
    overrides.setdefault("admin_api_key", None)
    overrides.setdefault("shutdown_drain_s", 0.0)  # tests never wait on a drain
    return Settings(**overrides)


async def wait_until(cond, timeout_s: float = 2.0, msg: str = "condition not met in time") -> None:
    """Poll `cond()` on the running loop until truthy, or fail after `timeout_s`."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not cond():
        if loop.time() > deadline:
            raise AssertionError(msg)
        await asyncio.sleep(0.002)
