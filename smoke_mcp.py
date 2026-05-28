"""Smoke test for the FastMCP server: launch via stdio, call each exposed tool, verify."""

import asyncio
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastmcp import Client


async def run() -> int:
    # FastMCP 3.x: pass the python path to the server script; FastMCP spawns it via stdio.
    async with Client("server/mcp_server.py") as client:
        print(f"[mcp] connected to {client}")

        tools = await client.list_tools()
        print(f"[mcp] {len(tools)} tools exposed:")
        for t in tools:
            print(f"    - {t.name}")

        # 1. count_rows(intent='get_refund')
        r = await client.call_tool("count_rows", {"intent": "get_refund"})
        print(f"\n[mcp] count_rows(intent='get_refund') -> {r.data}")
        assert isinstance(r.data, int) and r.data > 0, "count_rows should return positive int"

        # 2. get_intent_distribution('ACCOUNT')
        r = await client.call_tool("get_intent_distribution", {"category": "ACCOUNT"})
        print(f"[mcp] get_intent_distribution('ACCOUNT') -> {len(r.data)} intents, sample: {list(r.data.items())[:2]}")
        assert isinstance(r.data, dict) and len(r.data) > 0, "should return non-empty distribution"

        # 3. get_examples(category='SHIPPING', n=2)
        r = await client.call_tool("get_examples", {"category": "SHIPPING", "n": 2})
        print(f"[mcp] get_examples('SHIPPING', n=2) -> {len(r.data)} rows, first intent: {r.data[0]['intent'] if r.data else 'EMPTY'}")
        assert isinstance(r.data, list) and len(r.data) == 2, "should return 2 example rows"

        # 4. search_text(keyword='money back')
        r = await client.call_tool("search_text", {"keyword": "money back", "n": 3})
        print(f"[mcp] search_text('money back') -> {len(r.data)} matches")
        assert isinstance(r.data, list), "should return list"

        print("\n[smoke MCP PASSED]")
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
