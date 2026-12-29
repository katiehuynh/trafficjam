"""Claude Code agent (.claude/agents/gateway-ops.md): its tool list stays valid and read-only.

Claude Code enforces the list, so what matters here is that the list is right.
"""
from pathlib import Path

import httpx
from mcp import Client

from gateway.mcp_server import create_server

AGENT = Path(__file__).parent.parent / ".claude" / "agents" / "gateway-ops.md"
CHANGES_THE_GATEWAY = {"send_prompt", "scale_workers", "set_autoscaling"}


async def test_agent_may_use_exactly_the_read_only_tools():
    line = next(x for x in AGENT.read_text().splitlines() if x.startswith("tools:"))
    allowed = {name.strip().removeprefix("mcp__trafficjam__") for name in line.removeprefix("tools:").split(",")}
    async with httpx.AsyncClient(base_url="http://unused") as http, Client(create_server(http)) as client:
        existing = {t.name for t in (await client.list_tools()).tools}
    assert allowed == existing - CHANGES_THE_GATEWAY
