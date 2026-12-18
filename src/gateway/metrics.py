"""Metrics: latency distributions, SLO tracking, Prometheus exposition.

Design notes:
- Latency observations live in bounded ring buffers; percentiles are
  computed on demand. At demo scale this is exact and simple; in production
  you'd use real histograms (Prometheus client / HDR).
- A 1-second history loop keeps recent per-second snapshots so the
  dashboard can draw live charts without a TSDB.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter, defaultdict, deque


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


# Histogram bucket upper bounds (ms), tuned per signal. Prometheus computes
# quantiles from these with histogram_quantile(), and they aggregate across
# replicas (unlike pre-computed p99 gauges).
BUCKETS_MS: dict[str, tuple[float, ...]] = {
    # first token: tens of ms (small model, idle) up to multi-second queueing
    "ttft_ms": (10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000),
    # inter-token latency: single-digit to hundreds of ms
    "tpot_ms": (5, 10, 15, 25, 35, 50, 75, 100, 200, 500),
    # whole generation: sub-second to the 120s request timeout
    "e2e_ms": (100, 250, 500, 1000, 2500, 5000, 10000, 20000, 30000, 60000, 120000),
    "queue_wait_ms": (1, 5, 10, 50, 100, 500, 1000, 2000, 5000, 10000, 30000),
}
DEFAULT_BUCKETS_MS = BUCKETS_MS["e2e_ms"]
# Only these labels may appear on a metric. Every value comes from a bounded set
# (tenant ids from the registry, priority 0-2, HTTP status codes). Request ids,
# prompts, API keys and other unbounded strings must never be labels.
ALLOWED_LABELS = frozenset({"tenant", "priority", "status"})


class _Histogram:
    def __init__(self, bounds: tuple[float, ...]) -> None:
        self.bounds = bounds
        self.counts = [0] * (len(bounds) + 1)  # last slot = +Inf
        self.sum = 0.0

    def add(self, v: float) -> None:
        self.sum += v
        for i, b in enumerate(self.bounds):
            if v <= b:
                self.counts[i] += 1
                return
        self.counts[-1] += 1


def _esc(v: object) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self) -> None:
        self._bufs: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=5000))
        self._hists: dict[tuple[str, tuple[tuple[str, str], ...]], _Histogram] = {}
        self.counters: Counter[str] = Counter()
        self.labeled_counters: Counter[tuple[str, tuple[tuple[str, str], ...]]] = Counter()
        self.events: deque[str] = deque(maxlen=60)
        self.history: deque[dict] = deque(maxlen=240)  # ~4 min at 1s cadence
        self._started = time.time()
        # externally-updated gauges
        self.gauges: dict[str, float] = {"queue_depth": 0.0, "workers_large": 0.0, "workers_small": 0.0}

    # -- observations -----------------------------------------------------
    def observe(self, name: str, value_ms: float, **labels: object) -> None:
        bad = set(labels) - ALLOWED_LABELS
        if bad:
            raise ValueError(f"label(s) {sorted(bad)} not allowed (unbounded cardinality risk)")
        self._bufs[name].append(value_ms)
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        h = self._hists.get(key)
        if h is None:
            h = self._hists[key] = _Histogram(BUCKETS_MS.get(name, DEFAULT_BUCKETS_MS))
        h.add(value_ms)

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def inc_labeled(self, name: str, n: int = 1, **labels: object) -> None:
        """Counter with bounded labels, e.g. requests_total{tenant, status}."""
        bad = set(labels) - ALLOWED_LABELS
        if bad:
            raise ValueError(f"label(s) {sorted(bad)} not allowed (unbounded cardinality risk)")
        self.labeled_counters[(name, tuple(sorted((k, str(v)) for k, v in labels.items())))] += n

    def event(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.events.appendleft(f"[{ts}] {msg}")

    # -- reads ------------------------------------------------------------
    def pct(self, name: str, p: float) -> float:
        return percentile(sorted(self._bufs[name]), p)

    def count(self, name: str) -> int:
        return len(self._bufs[name])

    def snapshot(self, slo_ttft_p99_ms: float, slo_e2e_p99_ms: float) -> dict:
        ttft_p99 = self.pct("ttft_ms", 99)
        e2e_p99 = self.pct("e2e_ms", 99)
        completed = self.counters["requests_completed"]
        shed = self.counters["requests_shed"]
        availability = 1.0 - (shed / max(1, completed + shed))
        return {
            "uptime_s": round(time.time() - self._started, 1),
            "latency": {
                "ttft_ms": {"p50": round(self.pct("ttft_ms", 50), 1), "p99": round(ttft_p99, 1), "n": self.count("ttft_ms")},
                "tpot_ms": {"p50": round(self.pct("tpot_ms", 50), 1), "p99": round(self.pct("tpot_ms", 99), 1)},
                "e2e_ms": {"p50": round(self.pct("e2e_ms", 50), 1), "p99": round(e2e_p99, 1), "n": self.count("e2e_ms")},
                "queue_wait_ms": {"p50": round(self.pct("queue_wait_ms", 50), 1), "p99": round(self.pct("queue_wait_ms", 99), 1)},
            },
            "slos": {
                "ttft_p99_ms": {"target": slo_ttft_p99_ms, "actual": round(ttft_p99, 1), "met": ttft_p99 <= slo_ttft_p99_ms},
                "e2e_p99_ms": {"target": slo_e2e_p99_ms, "actual": round(e2e_p99, 1), "met": e2e_p99 <= slo_e2e_p99_ms},
                "availability": {"target": 0.999, "actual": round(availability, 5), "met": availability >= 0.999},
            },
            "counts": dict(self.counters),
            "gauges": dict(self.gauges),
            "events": list(self.events)[:12],
            "history": list(self.history)[-120:],
        }

    def prometheus(self) -> str:
        lines: list[str] = []
        # True histograms (cumulative buckets, monotonic _sum/_count).
        for name in sorted({k[0] for k in self._hists}):
            lines.append(f"# TYPE gw_{name} histogram")
            for (hname, labels), h in sorted(self._hists.items()):
                if hname != name:
                    continue
                base = ",".join(f'{k}="{_esc(v)}"' for k, v in labels)
                cum = 0
                for bound, c in zip((*h.bounds, float("inf")), h.counts, strict=True):
                    cum += c
                    le = "+Inf" if bound == float("inf") else f"{bound:g}"
                    lines.append(f'gw_{name}_bucket{{{base + "," if base else ""}le="{le}"}} {cum}')
                suffix = f"{{{base}}}" if base else ""
                lines.append(f"gw_{name}_sum{suffix} {h.sum:.3f}")
                lines.append(f"gw_{name}_count{suffix} {cum}")
        # Rolling-window percentiles for dashboards that cannot run PromQL.
        # They are gauges over the last <=5000 samples and cannot be aggregated.
        for name, buf in self._bufs.items():
            vals = sorted(buf)
            if not vals:
                continue
            lines.append(f"# TYPE gw_{name}_p50 gauge")
            lines.append(f"gw_{name}_p50 {percentile(vals, 50):.3f}")
            lines.append(f"# TYPE gw_{name}_p99 gauge")
            lines.append(f"gw_{name}_p99 {percentile(vals, 99):.3f}")
        for name, val in sorted(self.counters.items()):
            lines.append(f"# TYPE gw_{name} counter")
            lines.append(f"gw_{name} {val}")
        for name in sorted({k[0] for k in self.labeled_counters}):
            lines.append(f"# TYPE gw_{name} counter")
            for (cname, labels), val in sorted(self.labeled_counters.items()):
                if cname == name:
                    base = ",".join(f'{k}="{_esc(v)}"' for k, v in labels)
                    lines.append(f"gw_{name}{{{base}}} {val}")
        for name, gval in sorted(self.gauges.items()):
            lines.append(f"# TYPE gw_{name} gauge")
            lines.append(f"gw_{name} {gval}")
        return "\n".join(lines) + "\n"

    async def history_loop(self) -> None:
        """Record a per-second snapshot for live charts."""
        while True:
            await asyncio.sleep(1.0)
            completed = self.counters["requests_completed"]
            prev = self.history[-1]["completed"] if self.history else 0
            self.history.append(
                {
                    "t": time.time(),
                    "rps": completed - prev,
                    "ttft_p99": round(self.pct("ttft_ms", 99), 1),
                    "e2e_p99": round(self.pct("e2e_ms", 99), 1),
                    "queue": self.gauges["queue_depth"],
                    "completed": completed,
                }
            )
