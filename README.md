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

Add `"stream": true` (and `curl -N`) to receive tokens one at a time as
Server-Sent Events, ending with `data: [DONE]`.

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

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q          # about 80 tests, about 2 seconds, no GPU or server needed
```

| File | What it checks |
|---|---|
| `tests/test_tenants.py` | Token buckets, tier defaults, API-key lookup, cost ledger |
| `tests/test_scheduler.py` | Priority order, tenant round-robin, worker packing, preemption rules, fallback, expiry |
| `tests/test_workers.py` | Simulated GPU: token generation, streaming, cancellation, billing, worker death and requeue, scaling |
| `tests/test_autoscaler.py` | Scale up on long waits, scale down when idle, min/max limits, cooldown |
| `tests/test_service.py` | Admission control (rate limit, concurrency, queue full) and end-to-end preemption and chaos recovery |
| `tests/test_metrics.py` | Percentile math, SLO pass/fail, Prometheus output |
| `tests/test_api.py` | Every HTTP route: auth, validation, streaming, 429s, admin endpoints |

`tests/conftest.py` holds shared helpers: `make_request`, a `StubWorker`
for scheduler tests, and `fast_settings()`, whose simulated models take about
1ms per token so tests that use real workers stay fast.

One test is marked `xfail`: it records a known bug. A streaming request
that is requeued (after preemption or worker death) restarts from the
first token, so the client receives tokens it already got a second time.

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
- Metrics use in-memory ring buffers; production would use real histograms (Prometheus client).
- Streaming requests can send duplicate tokens after preemption or worker death (see the `xfail` test).
- The availability SLO target shown in `/api/stats` is fixed at 0.999; `Settings.slo_availability` is not read yet.
- Not yet built: request hedging, KV-cache-aware routing, prefix caching.

## Tech

Python 3.11+, FastAPI, asyncio, Pydantic, pytest, Docker. No GPU required.
