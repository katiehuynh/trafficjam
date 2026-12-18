"""Prometheus exposition: label cardinality, bucket design, and histogram invariants."""
from __future__ import annotations

import re

import pytest

from conftest import fast_settings
from gateway.metrics import BUCKETS_MS, Metrics
from gateway.models import GenerateRequest
from gateway.service import GatewayService

ALLOWED_LABEL_NAMES = {"tenant", "priority", "status", "le"}
LABEL_RE = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse(text: str):
    """Yield (metric_name, {label: value}, float_value) for every sample line."""
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(\w+)(?:\{(.*)\})? (\S+)$", line)
        assert m, f"malformed exposition line: {line!r}"
        yield m.group(1), dict(LABEL_RE.findall(m.group(2) or "")), float(m.group(3))


async def run_traffic() -> GatewayService:
    svc = GatewayService(fast_settings(min_workers_large=1, min_workers_small=1))
    await svc.start()
    acme, globex = svc.tenants.auth("sk-acme-enterprise-001"), svc.tenants.auth("sk-globex-pro-002")
    reqs = []
    for tenant in (acme, globex):
        for i in range(6):
            reqs.append(await svc.submit(tenant, GenerateRequest(prompt=f"p{i}", max_tokens=5, model="auto")))
    for q in reqs:
        await q.done
    await svc.stop()
    return svc


async def test_only_bounded_labels_appear_and_request_ids_never_do():
    svc = await run_traffic()
    text = svc.metrics.prometheus()
    seen: dict[str, set[str]] = {}
    for _, labels, _ in parse(text):
        for k, v in labels.items():
            assert k in ALLOWED_LABEL_NAMES, f"unexpected label {k!r}: possible cardinality trap"
            seen.setdefault(k, set()).add(v)
    assert seen["tenant"] <= {t.id for t in svc.tenants.all()}
    assert seen["priority"] <= {"0", "1", "2"}
    assert not any(len(v) > 40 for vals in seen.values() for v in vals)


def test_observe_rejects_unbounded_label_names():
    m = Metrics()
    with pytest.raises(ValueError, match="request_id"):
        m.observe("ttft_ms", 10.0, request_id="abc123")
    with pytest.raises(ValueError):
        m.observe("ttft_ms", 10.0, prompt="secret text")


def test_series_count_is_bounded_by_tenants_times_priorities_not_by_request_count():
    m = Metrics()
    for i in range(5000):
        m.observe("ttft_ms", float(i % 300), tenant=f"t{i % 3}", priority=i % 3)
    series = {(k[0], k[1]) for k in m._hists}
    assert len(series) <= 9


async def test_histograms_are_cumulative_and_inf_bucket_equals_count():
    svc = await run_traffic()
    samples = list(parse(svc.metrics.prometheus()))
    groups: dict[tuple, list[tuple[float, float]]] = {}
    counts: dict[tuple, float] = {}
    for name, labels, value in samples:
        key_labels = tuple(sorted((k, v) for k, v in labels.items() if k != "le"))
        if name.endswith("_bucket"):
            le = float("inf") if labels["le"] == "+Inf" else float(labels["le"])
            groups.setdefault((name[:-7], key_labels), []).append((le, value))
        elif name.endswith("_count") and any(n == name[:-6] + "_bucket" for n, _, _ in samples):
            counts[(name[:-6], key_labels)] = value
    assert groups, "expected histogram series"
    for key, buckets in groups.items():
        buckets.sort()
        values = [v for _, v in buckets]
        assert values == sorted(values), f"{key}: buckets must be cumulative"
        assert buckets[-1][0] == float("inf")
        assert buckets[-1][1] == counts[key], f"{key}: +Inf bucket must equal _count"


def test_bucket_boundaries_fit_llm_latency_and_the_configured_slos():
    s = fast_settings()
    ttft, tpot, e2e = BUCKETS_MS["ttft_ms"], BUCKETS_MS["tpot_ms"], BUCKETS_MS["e2e_ms"]
    # TTFT: resolves tens of ms and brackets the SLO exactly, so attainment is readable.
    assert ttft[0] <= 10 and s.slo_ttft_p99_ms in ttft and ttft[-1] > s.slo_ttft_p99_ms
    # TPOT: per-token latency lives in single/double-digit ms, not seconds.
    assert tpot[0] <= 5 and tpot[-1] <= 1000 and any(25 <= b <= 50 for b in tpot)
    # E2E: reaches the SLO and the request timeout, so no request hides in +Inf.
    assert s.slo_e2e_p99_ms in e2e and e2e[-1] >= s.request_timeout_s * 1000
    for name, bounds in BUCKETS_MS.items():
        assert list(bounds) == sorted(set(bounds)), f"{name}: bounds must be strictly increasing"


def test_every_series_has_a_type_line_and_counters_are_typed_counter():
    m = Metrics()
    m.inc("requests_completed", 3)
    m.gauges["queue_depth"] = 4
    m.observe("ttft_ms", 50.0, tenant="acme", priority=0)
    text = m.prometheus()
    assert "# TYPE gw_requests_completed counter" in text
    assert "# TYPE gw_queue_depth gauge" in text
    assert "# TYPE gw_ttft_ms histogram" in text
    assert 'gw_ttft_ms_bucket{priority="0",tenant="acme",le="+Inf"} 1' in text
