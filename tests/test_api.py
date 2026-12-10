"""HTTP API: the FastAPI routes in gateway/main.py, called through TestClient.

The app is started with fast simulated models (see conftest.py) and the
autoscaler disabled, so worker counts only change when a test asks.
"""
import pytest
from conftest import fast_settings
from fastapi.testclient import TestClient

from gateway.config import Settings
from gateway.main import create_app

KEY = "sk-acme-enterprise-001"       # enterprise tier, priority 0
FREE_KEY = "sk-initech-free-003"     # free tier: 20 req/min, 2 concurrent
ADMIN_KEY = "test-admin-key"
ADMIN = {"X-Admin-API-Key": ADMIN_KEY}


@pytest.fixture()
def client():
    settings = fast_settings(min_workers_large=1, max_workers_large=2,
                             min_workers_small=1, max_workers_small=1,
                             admin_api_key=ADMIN_KEY)
    app = create_app(settings)
    with TestClient(app) as c:
        c.app.state.service.autoscaler.enabled = False
        yield c


def _generate(client, key=KEY, **body):
    body.setdefault("prompt", "hello world")
    body.setdefault("max_tokens", 4)
    return client.post("/v1/generate", json=body, headers={"X-API-Key": key})


# -- /v1/generate -------------------------------------------------------------

def test_generate_roundtrip(client):
    r = _generate(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["completion_tokens"] == 4
    assert len(body["text"].split()) == 4
    assert body["ttft_ms"] > 0 and body["e2e_ms"] >= body["ttft_ms"]
    assert body["tenant_id"] == "acme"
    assert body["preemptions"] == 0 and body["fell_back"] is False


def test_generate_honours_requested_model(client):
    assert _generate(client, model="small").json()["model"] == "small"
    assert _generate(client, model="large").json()["model"] == "large"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "sk-not-a-real-key"}])
def test_unauthorized_without_valid_key(client, headers):
    r = client.post("/v1/generate", json={"prompt": "hi", "max_tokens": 2}, headers=headers)
    assert r.status_code == 401


@pytest.mark.parametrize("body", [
    {"prompt": "", "max_tokens": 4},          # empty prompt
    {"prompt": "hi", "max_tokens": 0},        # too few tokens
    {"prompt": "hi", "max_tokens": 10_000},   # too many tokens
    {"prompt": "hi", "priority": 7},          # priority must be 0-2
    {"max_tokens": 4},                        # prompt missing
])
def test_invalid_request_body_is_rejected(client, body):
    r = client.post("/v1/generate", json=body, headers={"X-API-Key": KEY})
    assert r.status_code == 422


def test_streaming_ends_with_done(client):
    r = _generate(client, prompt="hi", max_tokens=3, stream=True)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.rstrip().endswith("data: [DONE]")
    assert r.text.count('"token"') == 3


def test_free_tier_is_rate_limited_with_retry_after(client):
    """The free tenant has a 20 req/min bucket: request 21 in a burst is a 429."""
    codes = [_generate(client, key=FREE_KEY, max_tokens=1).status_code for _ in range(21)]
    assert codes[:20] == [200] * 20
    assert codes[20] == 429
    r = _generate(client, key=FREE_KEY, max_tokens=1)
    assert r.headers["Retry-After"] == "2"
    # a noisy free tenant does not affect the enterprise tenant
    assert _generate(client).status_code == 200


def test_tenant_concurrency_released_after_requests(client):
    for _ in range(3):
        _generate(client)
    tenants = {t["id"]: t for t in client.get("/api/stats").json()["tenants"]}
    assert tenants["acme"]["active"] == 0
    assert tenants["acme"]["requests_ok"] == 3


# -- ops endpoints ------------------------------------------------------------

def test_health_metrics_stats(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["workers"] == 2
    _generate(client)
    metrics = client.get("/metrics").text
    assert "gw_requests_completed 1" in metrics
    assert "gw_e2e_ms_p99" in metrics
    stats = client.get("/api/stats").json()
    assert {"latency", "slos", "tenants", "workers", "counts", "gauges"} <= stats.keys()
    assert len(stats["tenants"]) == 3


def test_root_and_dashboard(client):
    assert client.get("/").json()["dashboard"] == "/dashboard"
    r = client.get("/dashboard")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


# -- admin endpoints ----------------------------------------------------------

def test_admin_routes_require_admin_key(client):
    assert client.get("/admin/billing").status_code == 401
    assert client.get("/admin/billing", headers={"X-Admin-API-Key": "wrong"}).status_code == 401
    # a tenant key is not an admin key
    assert client.get("/admin/billing", headers={"X-Admin-API-Key": KEY}).status_code == 401
    assert client.get("/admin/billing", headers=ADMIN).status_code == 200


def test_admin_routes_are_disabled_without_configured_key():
    app = create_app(Settings(admin_api_key=None))
    with TestClient(app) as client:
        assert client.get("/admin/tenants").status_code == 404
        assert client.post(
            "/admin/chaos/kill",
            json={"count": 1},
            headers={"X-Admin-API-Key": "anything"},
        ).status_code == 404


def test_billing_reflects_usage(client):
    _generate(client, max_tokens=10)
    rows = {row["tenant_id"]: row for row in client.get("/admin/billing", headers=ADMIN).json()}
    assert rows["acme"]["completion_tokens"] == 10
    assert rows["acme"]["cost_usd"] > 0
    assert rows["globex"]["cost_usd"] == 0


def test_admin_tenants_lists_demo_tenants(client):
    tiers = {t["id"]: t["tier"] for t in client.get("/admin/tenants", headers=ADMIN).json()}
    assert tiers == {"acme": "enterprise", "globex": "pro", "initech": "free"}


def test_chaos_kill(client):
    r = client.post("/admin/chaos/kill", json={"count": 1, "profile": "small"}, headers=ADMIN)
    assert r.json() == {"killed": 1}
    assert client.get("/api/stats").json()["gauges"]["workers_small"] == 0
    bad = client.post("/admin/chaos/kill", json={"count": 1, "profile": "huge"}, headers=ADMIN)
    assert bad.status_code == 400


def test_manual_scale(client):
    r = client.post("/admin/scale", json={"profile": "small", "count": 3}, headers=ADMIN)
    assert r.json() == {"profile": "small", "target": 3}
    assert client.get("/api/stats").json()["gauges"]["workers_small"] == 3
    bad = client.post("/admin/scale", json={"profile": "huge", "count": 1}, headers=ADMIN)
    assert bad.status_code == 400


def test_autoscale_toggle(client):
    service = client.app.state.service
    r = client.post("/admin/autoscale", json={"enabled": True}, headers=ADMIN)
    assert r.json() == {"autoscale_enabled": True} and service.autoscaler.enabled
    client.post("/admin/autoscale", json={"enabled": False}, headers=ADMIN)
    assert service.autoscaler.enabled is False
