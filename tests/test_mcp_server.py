"""MCP server: a real MCP client calls each tool against the real FastAPI app.

Nothing is mocked except the network: httpx talks to the app in-process.
"""
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import Client

from conftest import fast_settings
from gateway.main import create_app
from gateway.mcp_server import create_server

KEY = "sk-acme-enterprise-001"
ADMIN_KEY = "test-admin-key"


@asynccontextmanager
async def connect(api_key=KEY, admin_api_key=ADMIN_KEY):
    app = create_app(fast_settings(min_workers_large=1, min_workers_small=1, admin_api_key=ADMIN_KEY))
    async with app.router.lifespan_context(app):
        app.state.service.autoscaler.enabled = False
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            async with Client(create_server(http, api_key, admin_api_key)) as client:
                yield client, app.state.service


async def ok(client, tool, **args):
    result = await client.call_tool(tool, args)
    assert not result.is_error, result.content
    return result.structured_content


async def error(client, tool, **args):
    result = await client.call_tool(tool, args)
    assert result.is_error
    return result.content[0].text


async def test_lists_every_tool_with_a_description():
    async with connect() as (client, _):
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == {"send_prompt", "check_health", "get_performance",
                                       "get_usage", "scale_workers", "set_autoscaling"}
    assert all(t.description for t in tools)


async def test_send_prompt_returns_reply_and_latency():
    async with connect() as (client, _):
        reply = await ok(client, "send_prompt", prompt="hello", max_tokens=4, model="small")
    assert reply["tenant_id"] == "acme" and reply["model"] == "small"
    assert reply["completion_tokens"] == 4 and reply["e2e_ms"] > 0


async def test_health_and_performance_reflect_traffic():
    async with connect() as (client, _):
        await ok(client, "send_prompt", prompt="hello", max_tokens=4)
        health = await ok(client, "check_health")
        perf = await ok(client, "get_performance")
    assert health["status"] == "ok" and health["workers"] == 2
    assert perf["latency"]["e2e_ms"]["n"] == 1
    assert "ttft_p99_ms" in perf["slos"]


async def test_usage_bills_the_calling_tenant():
    async with connect() as (client, _):
        await ok(client, "send_prompt", prompt="hello", max_tokens=4)
        usage = await ok(client, "get_usage")
    tokens = {t["tenant_id"]: t["completion_tokens"] for t in usage["tenants"]}
    assert tokens["acme"] == 4 and tokens["globex"] == 0


async def test_scale_workers_and_autoscaling_change_the_gateway():
    async with connect() as (client, service):
        await ok(client, "scale_workers", profile="small", count=3)
        health = await ok(client, "check_health")
        await ok(client, "set_autoscaling", enabled=True)
        assert service.autoscaler.enabled is True
    assert health["workers"] == 4  # 1 large + 3 small


@pytest.mark.parametrize("tool,args", [
    ("get_usage", {}),
    ("scale_workers", {"profile": "small", "count": 3}),
    ("set_autoscaling", {"enabled": True}),
])
async def test_admin_tools_need_the_right_admin_key(tool, args):
    async with connect(admin_api_key=None) as (client, _):
        assert "GATEWAY_ADMIN_API_KEY is not set" in await error(client, tool, **args)
    async with connect(admin_api_key="wrong") as (client, service):
        assert "401" in await error(client, tool, **args)
        assert service.autoscaler.enabled is False


async def test_send_prompt_needs_a_valid_tenant_key():
    async with connect(api_key=None) as (client, _):
        assert "GATEWAY_API_KEY is not set" in await error(client, "send_prompt", prompt="hi")
    async with connect(api_key="wrong") as (client, _):
        assert "401" in await error(client, "send_prompt", prompt="hi")


async def test_out_of_range_arguments_are_rejected():
    async with connect() as (client, _):
        await error(client, "scale_workers", profile="small", count=99)
        await error(client, "send_prompt", prompt="hi", max_tokens=9999)
        assert (await ok(client, "check_health"))["workers"] == 2


async def test_unreachable_gateway_is_reported():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse), base_url="http://gateway") as http:
        async with Client(create_server(http, KEY, ADMIN_KEY)) as client:
            assert "could not reach the gateway" in await error(client, "check_health")
