"""MCP server: lets an AI assistant such as Claude operate a running gateway.

It is a thin client. Each tool makes one HTTP call to the gateway's public
API, so rate limits, tenant quotas, and admin auth still apply: the assistant
can do nothing that a person holding the same keys could not do.

Run with `python -m gateway.mcp_server` (speaks MCP over stdio). Settings come
from the environment, so keys never pass through the conversation:

- GATEWAY_URL            default http://127.0.0.1:8000
- GATEWAY_API_KEY        tenant key, needed by send_prompt
- GATEWAY_ADMIN_API_KEY  needed by get_usage, scale_workers, set_autoscaling
"""
from __future__ import annotations

import os
from typing import Annotated, Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field


def create_server(http: httpx.AsyncClient, api_key: str | None = None,
                  admin_api_key: str | None = None) -> MCPServer:
    """Build the server around an HTTP client (tests pass one bound to the app)."""
    server = MCPServer("trafficjam")

    async def call(method: str, path: str, *, headers: dict[str, str] | None = None,
                   body: dict[str, Any] | None = None) -> Any:
        try:
            r = await http.request(method, path, headers=headers, json=body)
        except httpx.HTTPError as e:
            raise ToolError(f"could not reach the gateway: {e or type(e).__name__}") from e
        if r.is_success:
            return r.json()
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ToolError(f"gateway returned {r.status_code}: {detail}")

    def admin() -> dict[str, str]:
        if not admin_api_key:
            raise ToolError("GATEWAY_ADMIN_API_KEY is not set, so admin tools are unavailable")
        return {"X-Admin-API-Key": admin_api_key}

    @server.tool()
    async def send_prompt(
        prompt: Annotated[str, Field(min_length=1, max_length=8000)],
        max_tokens: Annotated[int, Field(ge=1, le=512)] = 32,
        model: Literal["large", "small", "auto"] = "auto",
    ) -> dict[str, Any]:
        """Send a prompt through the gateway. Returns the reply text, token counts, and latency.
        The GPU workers are simulated, so the text is placeholder words, not a real answer."""
        if not api_key:
            raise ToolError("GATEWAY_API_KEY is not set, so prompts cannot be sent")
        return await call("POST", "/v1/generate", headers={"X-API-Key": api_key},
                          body={"prompt": prompt, "max_tokens": max_tokens, "model": model})

    @server.tool()
    async def check_health() -> dict[str, Any]:
        """Check that the gateway is up, with its queue depth and number of live workers."""
        return await call("GET", "/health")

    @server.tool()
    async def get_performance() -> dict[str, Any]:
        """Get p50/p99 latency, whether each SLO is being met, and current queue and worker counts."""
        stats = await call("GET", "/api/stats")
        return {k: stats[k] for k in ("latency", "slos", "gauges")}

    @server.tool()
    async def get_usage() -> dict[str, Any]:
        """Get token usage and cost for every tenant. Needs the admin key."""
        return {"tenants": await call("GET", "/admin/billing", headers=admin())}

    @server.tool()
    async def scale_workers(
        profile: Literal["large", "small"],
        count: Annotated[int, Field(ge=0, le=16)],
    ) -> dict[str, Any]:
        """Set how many workers serve a model. Needs the admin key.
        The autoscaler may change the count again unless it is turned off first."""
        return await call("POST", "/admin/scale", headers=admin(),
                          body={"profile": profile, "count": count})

    @server.tool()
    async def set_autoscaling(enabled: bool) -> dict[str, Any]:
        """Turn the autoscaler on or off. Needs the admin key."""
        return await call("POST", "/admin/autoscale", headers=admin(), body={"enabled": enabled})

    return server


def main() -> None:
    # Just above the gateway's own limit (request_timeout_s + 10 = 130s), so a slow
    # request comes back as the gateway's 504 instead of a client-side timeout.
    http = httpx.AsyncClient(base_url=os.getenv("GATEWAY_URL", "http://127.0.0.1:8000"), timeout=140)
    create_server(http, os.getenv("GATEWAY_API_KEY"), os.getenv("GATEWAY_ADMIN_API_KEY")).run()


if __name__ == "__main__":
    main()
