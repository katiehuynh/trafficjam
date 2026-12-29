---
title: Trafficjam Inference Gateway
emoji: 🚦
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Trafficjam: an inference gateway

## What is this?

When many customers send prompts to a large language model (LLM), something
has to sit between them and the GPUs and decide **who runs next, on which
machine, and what to do when there isn't enough room**. That "something" is an
*inference gateway*. Trafficjam is a small, working one.

An analogy: think of a restaurant with a limited number of tables (GPUs).

| Restaurant | Trafficjam |
|---|---|
| Customers with different memberships (VIP, regular, free) | **Tenants** on `enterprise`, `pro`, and `free` tiers |
| The host who decides who gets seated next | The **scheduler** |
| VIPs can bump a table of walk-ins | **Preemption**: urgent work evicts low-priority work |
| "Max 2 tables per free member" | **Rate limits** and **concurrency caps** |
| "We're full, come back in a few minutes" | **Load shedding**: reply `429` instead of an endless wait |
| Opening more tables when the wait gets long | The **autoscaler** adds workers |
| Seating someone at the bar instead of a table | **Fallback** from the `large` model to the `small` one |
| The bill at the end | **Metering**: tokens used and cost per tenant |

The GPUs are **simulated**, so it runs on any laptop. The simulation still
behaves like a real GPU server: it processes requests in batches, and each
token takes longer when the batch is bigger. Scheduling choices therefore
change the latency you see. The simulated worker sits behind one class
(`GPUWorker`), so a real backend such as vLLM could replace it without
changes to the rest of the code.

## How a request flows

```
 client ──POST /v1/generate──▶ 1. API          checks the X-API-Key, validates the body
                                   │
                               2. Admission    rate limit? concurrency cap? queue full?
                                   │           any "no" → 429 with Retry-After
                                   ▼
                               3. Scheduler    picks the next request:
                                   │             highest priority first,
                                   │             then round-robin between tenants
                                   │           puts it on the least busy worker
                                   │             (or evicts lower-priority work)
                                   ▼
                               4. GPU worker   reads the prompt ("prefill"),
                                   │           then produces one token at a time ("decode")
                                   ▼
                               5. Response     full JSON, or a token-by-token stream (SSE);
                                               usage is billed to the tenant

 Background loops: the autoscaler (every 2s), metrics history (every 1s),
 and a reaper that removes workers after they finish draining.
```

```mermaid
flowchart LR
    C[Client] -->|POST /v1/generate| API[FastAPI<br/>auth + validation]
    API --> ADM{Admission<br/>rate limit, concurrency,<br/>queue capacity}
    ADM -->|429 + Retry-After| C
    ADM --> Q[(Priority queues<br/>P0 / P1 / P2<br/>tenant round-robin + aging)]
    Q --> S[Scheduler loop]
    S -->|assign| W1[GPU worker large-0]
    S -->|assign| W2[GPU worker small-0]
    S -.->|preempt lower-priority batch| W1
    W1 -->|tokens / SSE| C
    W2 -->|tokens / SSE| C
    AS[Autoscaler] -.->|add / drain| W1
    Q -.->|oldest wait| AS
    W1 -.->|stall or crash: requeue| Q
    API --> M[/metrics<br/>Prometheus histograms/]
```

## Glossary

| Term | Meaning |
|---|---|
| **Tenant** | One customer, identified by an API key. Each has a tier with its own limits. |
| **Priority** | `0` (most urgent) to `2` (batch work). Defaults to the tier's priority: enterprise 0, pro 1, free 2. |
| **Token** | A piece of a word. Prompt tokens are estimated as `len(prompt) / 4`. |
| **Batch** | The set of requests a worker processes together, up to `max_batch`. |
| **Prefill / decode** | Reading the prompt (prefill), then generating the reply one token at a time (decode). |
| **TTFT** | *Time to first token*: how long the user waits before anything appears. |
| **TPOT** | *Time per output token*: how fast the reply streams after the first token. |
| **E2E** | *End to end*: total time from request to the last token. |
| **p50 / p99** | The median, and the time that 99% of requests beat. p99 measures the worst cases. |
| **SLO** | *Service level objective*: a target such as "TTFT p99 under 4s". The dashboard shows whether each one is met. |
| **Availability** | `1 − (shed requests / all requests)`. The target is 99.9%. |
| **Preemption** | Evicting a running batch so a more urgent request can use the worker. Evicted requests go back to the front of the queue and start over. |
| **Fallback** | A request waiting too long for the `large` model moves to the `small` one (unless `allow_fallback: false`). |
| **Load shedding** | Rejecting new work with `429` when the queue is full, so that latency stays bounded. |

## Quickstart

**With Docker** (nothing else to install):

```bash
docker compose up --build
# open http://localhost:7860/dashboard
```

The image is multi-stage, runs as a non-root user, has a healthcheck, and shuts
down gracefully on `SIGTERM` (in-flight requests and streams finish first).

**Without Docker:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export GATEWAY_ADMIN_API_KEY="pick-any-private-string"   # optional: enables /admin/*
uvicorn gateway.main:app --port 8000
```

Open the live dashboard at http://127.0.0.1:8000/dashboard, then send a request:

```bash
curl -X POST localhost:8000/v1/generate \
  -H "X-API-Key: sk-acme-enterprise-001" -H "Content-Type: application/json" \
  -d '{"prompt":"Explain caching in one sentence.","max_tokens":24}'
```

The reply is placeholder text (no real model runs), plus timing details:

```json
{"id":"…","tenant_id":"acme","model":"large","text":"…","prompt_tokens":8,
 "completion_tokens":24,"ttft_ms":72.4,"e2e_ms":905.1,"preemptions":0,"fell_back":false}
```

Add `"stream": true` and `curl -N` to receive tokens one at a time as
Server-Sent Events, ending with `data: [DONE]`:

```bash
curl -N -X POST localhost:8000/v1/generate \
  -H "X-API-Key: sk-acme-enterprise-001" -H "Content-Type: application/json" \
  -d '{"prompt":"Explain caching in one sentence.","max_tokens":8,"stream":true}'
```
```
data: {"id": "9f2c1a7e04b1", "token": "time"}

data: {"id": "9f2c1a7e04b1", "token": " also"}

…
data: [DONE]
```

If a request is preempted or its worker dies mid-stream, it is recomputed and
the stream **continues where it left off**: the client never sees a token twice.
If the client disconnects, the request is cancelled and its GPU slot is freed
immediately. Tokens already generated are billed once; it does not count as a
successful request. If a request fails before finishing, the stream ends with
`data: {"error": "..."}` instead of `[DONE]`.

### Demo tenants

| API key | Tenant | Tier | Requests/min | Tokens/min | Max concurrent | Default priority |
|---|---|---|---|---|---|---|
| `sk-acme-enterprise-001` | Acme Corp | enterprise | 600 | 200,000 | 32 | 0 |
| `sk-globex-pro-002` | Globex | pro | 120 | 40,000 | 8 | 1 |
| `sk-initech-free-003` | Initech | free | 20 | 5,000 | 2 | 2 |

These keys are public demo credentials. They are **not** admin keys.

### Request body (`POST /v1/generate`)

| Field | Default | Allowed | Notes |
|---|---|---|---|
| `prompt` | required | 1–8000 chars | |
| `max_tokens` | `32` | 1–512 | |
| `model` | `"large"` | `large`, `small`, `auto` | `auto` (or any unknown name) picks the less loaded model |
| `priority` | tier default | 0–2 | 0 is most urgent |
| `stream` | `false` | | SSE token stream |
| `allow_fallback` | `true` | | allow moving to `small` after a long wait |

### Admin endpoints

Admin routes are **off** unless `GATEWAY_ADMIN_API_KEY` is set (they return
404). When it is set, send its value in the `X-Admin-API-Key` header:

```bash
export ADMIN="X-Admin-API-Key: $GATEWAY_ADMIN_API_KEY"
curl localhost:8000/admin/billing -H "$ADMIN"
```

## API reference

| Endpoint | Auth | Description |
|---|---|---|
| `POST /v1/generate` | `X-API-Key` | Generate text; `stream:true` for SSE |
| `GET /health` | none | Liveness, queue depth, worker count |
| `GET /dashboard` | none | Live ops dashboard (latency charts, tenants, workers, events) |
| `GET /metrics` | none | Prometheus text format |
| `GET /api/stats` | none | JSON snapshot: latencies, SLOs, tenants, workers |
| `GET /admin/tenants` | admin | Tenants and request counts |
| `GET /admin/billing` | admin | Per-tenant token usage and cost |
| `POST /admin/chaos/kill` | admin | `{"count":1,"profile":"large"}`: kill workers to test recovery |
| `POST /admin/scale` | admin | `{"profile":"small","count":3}`: set the worker count |
| `POST /admin/autoscale` | admin | `{"enabled":false}`: turn the autoscaler off or on |

Error codes: `401` bad or missing key · `422` invalid body · `429` rate
limited, at the concurrency cap, or queue full (with `Retry-After: 2`) ·
`504` timed out · `502` worker failure.

## Use it from Claude (MCP server)

`src/gateway/mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io)
server, so an AI assistant can operate the gateway. It calls the same HTTP API
as everyone else, so rate limits, quotas, and admin auth still apply.

| Tool | What it does | Key needed |
|---|---|---|
| `send_prompt` | Send a prompt; returns the reply, token counts, and latency | tenant |
| `check_health` | Status, queue depth, live workers | none |
| `get_performance` | p50/p99 latency, SLO status, queue and worker counts | none |
| `get_usage` | Tokens and cost per tenant | admin |
| `scale_workers` | Set the worker count for a model | admin |
| `set_autoscaling` | Turn the autoscaler on or off | admin |

```bash
pip install -e ".[mcp]"
export GATEWAY_ADMIN_API_KEY="pick-any-private-string"
uvicorn gateway.main:app --port 8000        # leave running

# in a second terminal, from the repo, with the same venv and admin key:
claude mcp add trafficjam \
  -e GATEWAY_API_KEY=sk-acme-enterprise-001 \
  -e GATEWAY_ADMIN_API_KEY="$GATEWAY_ADMIN_API_KEY" \
  -- "$(which python)" -m gateway.mcp_server
```

Then ask Claude: "Turn off autoscaling, scale the small model to 3 workers,
send a prompt, and tell me if every SLO is met."

### The `gateway-ops` agent

The repository includes a Claude Code agent, `.claude/agents/gateway-ops.md`,
that diagnoses the gateway. `.mcp.json` connects it to the MCP server, so there
is no `claude mcp add` step. With the gateway running on port 8000:

```bash
pip install -e ".[mcp]"                     # in .venv
export GATEWAY_ADMIN_API_KEY="..."          # the same value the gateway is running with
claude                                      # approve the trafficjam server when asked
```

Then ask: "Use the gateway-ops agent: is every SLO being met, and which tenant
costs the most?"

It is **read-only**: Claude Code gives it only `check_health`, `get_performance`,
and `get_usage`. Asked to scale workers, it recommends a value and leaves the
change to you. It runs on your own Claude Code login.

## Demo scenarios

Each scenario assumes the server is running and `$ADMIN` is set as shown above.

**1. Baseline and dashboard.** Send mixed traffic, then watch TTFT/E2E p99,
queue depth, and per-tenant cost:
```bash
python scripts/load_gen.py --duration 60 --rps 5 --concurrency 6
```

**2. Noisy neighbor.** Under load, the free-tier tenant gets `429`s once it
uses up its quota, while enterprise and pro requests keep completing.

**3. Priority preemption.** Pin capacity to one large worker, fill it with
batch work, then send an urgent request:
```bash
curl -X POST localhost:8000/admin/autoscale -H "$ADMIN" -H "Content-Type: application/json" -d '{"enabled":false}'
curl -X POST localhost:8000/admin/scale     -H "$ADMIN" -H "Content-Type: application/json" -d '{"profile":"large","count":1}'
# fill the worker: 8 long priority-2 requests in the background
for i in $(seq 8); do
  curl -s -X POST localhost:8000/v1/generate -H "X-API-Key: sk-acme-enterprise-001" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"batch job","max_tokens":512,"priority":2,"model":"large","allow_fallback":false}' >/dev/null &
done
sleep 1
curl -X POST localhost:8000/v1/generate -H "X-API-Key: sk-acme-enterprise-001" \
  -H "Content-Type: application/json" -d '{"prompt":"urgent","max_tokens":4,"priority":0}'
# → all 8 batch requests are evicted and requeued; the urgent one finishes in ~200ms
```

**4. Chaos.** Kill workers under load. In-flight requests go back to the
queue, the autoscaler replaces capacity, and the dashboard shows the dip and
the recovery:
```bash
python scripts/load_gen.py --duration 60 --chaos-at 30
# or by hand:
curl -X POST localhost:8000/admin/chaos/kill -H "$ADMIN" -H "Content-Type: application/json" -d '{"count":1}'
```

## Benchmark

`scripts/load_gen.py` sends a seeded mix of tenants, models, priorities, and
streaming/non-streaming requests, then prints latency percentiles and server
counters. Same seed, same traffic mix, so runs are comparable.

```bash
uvicorn gateway.main:app --port 8000 &
python scripts/load_gen.py --duration 60 --rps 6 --concurrency 6 --seed 1 --json bench.json
```

One local run (20 s, laptop, simulated GPUs, so these numbers describe the
scheduler and not any real model):

| Completed | 429s (free-tier quota) | TTFT p50 / p99 | E2E p50 / p99 |
|---|---|---|---|
| 102 | 12 | 27 ms / 94 ms | 709 ms / 2.3 s |

Add `--chaos-at 30` (with `GATEWAY_ADMIN_API_KEY` set) to kill a worker mid-run
and watch the dashboard recover. Pre-computed percentiles hide the effect of
priorities, so the noisy-neighbor guarantee is asserted in
`tests/test_load_and_quota.py`: VIP p99 TTFT stays inside its SLO while a batch
tenant floods the only worker.

## Observability

`GET /metrics` serves Prometheus text format:

- **Histograms** `gw_ttft_ms`, `gw_tpot_ms`, `gw_e2e_ms`, `gw_queue_wait_ms`,
  labelled by `tenant` and `priority` only. Bucket bounds are tuned per signal:
  TTFT from 10 ms to 16 s (the 4 s SLO is a bucket edge), TPOT 5-500 ms, E2E up
  to the 120 s timeout. Use `histogram_quantile(0.99, sum by (le) (rate(gw_ttft_ms_bucket[5m])))`.
- **Cardinality is bounded by design.** `observe()` rejects any label other than
  `tenant` (from the registry) and `priority` (0-2); request ids, prompts, and
  keys can never become labels.
- **Counters and gauges** for admission (`rate_limited`, `requests_shed`),
  scheduling (`preemptions`, `fallbacks`, `requests_aged`), and failures
  (`worker_crashes`, `worker_stalls`, `requests_cancelled`, `requests_expired`).
- `gw_*_p50` / `gw_*_p99` gauges over the last 5000 samples remain for the
  dashboard. They cannot be aggregated across replicas; alert on the histograms.

## Reliability behavior

| Situation | What happens |
|---|---|
| Higher-priority request arrives | May evict a batch holding only lower-priority work. A request can be evicted at most `max_preemptions` (3) times. |
| Low-priority request waits a long time | Every `aging_interval_s` (30 s) of waiting promotes it one class, so it cannot starve. |
| Client disconnects (JSON or SSE) | Slot freed at once, concurrency released, partial tokens billed once. |
| Worker crashes | Its batch is requeued at the head; the worker is marked dead and removed. |
| Worker stalls (no progress for `worker_stall_timeout_s`) | Watchdog kills it and requeues its batch. |
| Request waits past `request_timeout_s` | 504; streams receive an error event instead of hanging. |
| Rate-limit or concurrency rejection | Quota taken for the request is refunded, so rejected requests cost nothing. |
| `SIGTERM` | New work is refused, in-flight requests finish (up to `shutdown_drain_s`), then workers stop. |

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q          # about 130 tests, under 20 seconds, no GPU or server needed
pytest -q --cov    # with coverage (CI enforces a floor of 85%)
ruff check src tests scripts && mypy   # lint and type check, both run in CI
```

| File | What it checks |
|---|---|
| `tests/test_tenants.py` | Token buckets, tier defaults, API-key lookup, cost ledger |
| `tests/test_scheduler.py` | Priority order, tenant round-robin, worker packing, preemption rules, fallback, expiry |
| `tests/test_workers.py` | Simulated GPU: token generation, streaming, cancellation, billing, worker death and requeue, scaling |
| `tests/test_autoscaler.py` | Scale up on long waits, scale down when idle, min/max limits, cooldown |
| `tests/test_service.py` | Admission control (rate limit, concurrency, queue full) and end-to-end preemption and chaos recovery |
| `tests/test_metrics.py` | Percentile math, SLO pass/fail, Prometheus output |
| `tests/test_resilience.py` | Preemption round-trip (no duplicate or dropped tokens, billed once), client disconnects, worker crash and stall recovery, scale-from-zero and anti-flapping, starvation/aging, graceful shutdown |
| `tests/test_load_and_quota.py` | Noisy-neighbor p99 TTFT SLO, tenant fairness, concurrent RPM/TPM boundaries, quota refunds |
| `tests/test_observability.py` | Bounded label cardinality, histogram invariants, bucket design vs. SLOs |
| `tests/test_api.py` | Every HTTP route: auth, validation, streaming, 429s, admin endpoints |
| `tests/test_mcp_server.py` | Every MCP tool against the real app: results, admin auth, bad arguments, unreachable gateway |
| `tests/test_gateway_ops_agent.py` | The Claude Code agent may use exactly the read-only MCP tools |

`tests/conftest.py` holds shared helpers: `make_request`, a `StubWorker`
for scheduler tests, and `fast_settings()`, whose simulated models take about
1ms per token so tests that use real workers stay fast.

## Free hosted demo (Hugging Face Spaces)

The root `Dockerfile` serves the app on port `7860`, which a Docker-SDK
Hugging Face Space uses as is. Add `GATEWAY_ADMIN_API_KEY` as a Space
**secret** only if you need admin endpoints. Never put it in the repository or
in a public variable. Free Spaces sleep when idle and have limited CPU, so
this is a demo deployment, not production hosting.

## Project structure

```
src/gateway/
  config.py      # tiers, model profiles, SLO targets, scaling knobs (start here)
  models.py      # request/response schemas
  main.py        # FastAPI routes (JSON + SSE streaming)
  service.py     # admission control; wires everything together
  scheduler.py   # priority queues, tenant fairness, preemption, fallback
  workers.py     # simulated GPU workers + worker pool (the backend seam)
  autoscaler.py  # adds/removes workers based on queue wait
  tenants.py     # API keys, token-bucket quotas, usage ledger
  metrics.py     # latency percentiles, SLOs, Prometheus, history
  dashboard.py   # single-file live dashboard
  mcp_server.py  # MCP tools over the HTTP API, for AI assistants
.mcp.json            # connects Claude Code to the MCP server
.claude/agents/gateway-ops.md  # read-only operations agent for Claude Code
scripts/load_gen.py  # mixed-tenant load generator with chaos mode
docs/ARCHITECTURE.md # deeper design notes
```

**Suggested reading order:** `config.py` → `service.py` → `scheduler.py` →
`workers.py`. The tests in `tests/test_scheduler.py` also serve as short,
runnable examples of each scheduling rule.

## Key design decisions

| Decision | Why |
|---|---|
| Scale on how long the oldest request has **waited**, not on queue length | A long queue of tiny requests can still meet SLOs. Wait time is the latency users feel. |
| Reject with 429 instead of queueing without limit | A bounded queue keeps tail latency predictable, and shed requests appear in the availability SLO. |
| Only preempt batches where *every* request is lower priority | Avoids thrashing: a batch holding one urgent request is never evicted for another. |
| Round-robin between tenants *within* each priority | Quotas stop floods at the door; round-robin stops one admitted tenant from starving the rest. |
| Simulated workers behind one class | Scheduling, quotas, and SLOs are testable without GPUs; swap `GPUWorker.run` for vLLM later. |
| Token bucket rather than fixed-window rate limits | Allows short bursts but still caps the sustained rate. |

## Known limitations

- Workers are simulated; a real backend would be vLLM or TensorRT-LLM behind the same seam.
- Single process: scheduler state would need to move to shared storage (e.g. Redis Streams) to run several gateway replicas.
- Auth uses static demo API keys; production would need JWT/OIDC and key rotation.
- Preemption discards KV-cache progress and recomputes from scratch (as vLLM's recompute mode does); swapping KV state to host memory is not modelled.
- Rate-limit quota is charged on the *estimated* token count (`prompt/4 + max_tokens`) and not trued-up to actual usage afterwards.
- A request that deterministically crashes workers would be retried on each one; there is no per-request retry cap or poison-pill quarantine yet.
- The availability SLO target shown in `/api/stats` is fixed at 0.999; `Settings.slo_availability` is not read yet.
- Not yet built: request hedging, KV-cache-aware routing, prefix caching.

## Tech

Python 3.11+, FastAPI, asyncio, Pydantic, pytest + pytest-asyncio, ruff, mypy, Docker. No GPU required.
