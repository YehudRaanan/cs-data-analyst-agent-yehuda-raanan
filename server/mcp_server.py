"""FastMCP server exposing the pandas analytics tools over the MCP protocol.

Run:
    python -m server.mcp_server                   # stdio transport (default — for MCP clients)
    python -m server.mcp_server --http 8765       # HTTP transport (for browser-based clients)

Connects to the same Bitext customer-service dataset (data/customer_service_data.csv) that
the LangGraph agent uses. Tools mirror the agent's tool set so any MCP-compatible client
(Claude Desktop, Cursor, Cline, etc.) can call them directly.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

# When MCP clients spawn this script directly (no `python -m`), sys.path may not include
# the project root. Add it so `from src.tools import ...` works regardless of how we're launched.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Force UTF-8 for stdio (Windows cp1255 console safety).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastmcp import FastMCP

# Import the LangChain @tool-decorated functions; we call them via .invoke({...}) below.
from src.tools import (
    count_rows as _t_count_rows,
    get_examples as _t_get_examples,
    get_intent_distribution as _t_get_intent_distribution,
    search_text as _t_search_text,
)

mcp = FastMCP("CustomerServiceDataAnalyst")


@mcp.tool()
def count_rows(category: str | None = None, intent: str | None = None) -> int:
    """Count rows in the Bitext customer-service dataset matching optional filters.

    Use for 'how many' questions, e.g. count_rows(intent="get_refund") returns the
    number of refund-request rows. Returns 0 if no rows match.
    """
    return _t_count_rows.invoke({"category": category, "intent": intent})


@mcp.tool()
def get_intent_distribution(category: str) -> dict[str, int]:
    """Return the {intent: row_count} distribution for a single category.

    Use to characterise a category's composition, e.g. get_intent_distribution(category="ACCOUNT")
    returns the row count per intent inside ACCOUNT.
    """
    return _t_get_intent_distribution.invoke({"category": category})


@mcp.tool()
def get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 3,
) -> list[dict]:
    """Return N sample rows (instruction + response + category + intent) matching filters.

    Use when you want to see actual data rows, e.g. get_examples(category="SHIPPING", n=3)
    returns 3 random rows from the SHIPPING category. Default n=3; max 20.
    """
    return _t_get_examples.invoke({"category": category, "intent": intent, "n": n})


@mcp.tool()
def search_text(
    keyword: str,
    field: Literal["instruction", "response"] = "instruction",
    n: int = 5,
) -> list[dict]:
    """Case-insensitive substring search over the instruction or response text column.

    Use for paraphrased / colloquial queries that don't map to a category/intent, e.g.
    search_text(keyword="money back") finds rows where users phrased a refund request
    informally. Returns up to N matching rows.
    """
    return _t_search_text.invoke({"keyword": keyword, "field": field, "n": n})


def main() -> None:
    # Choose transport from argv (stdio default).
    if len(sys.argv) > 1 and sys.argv[1] == "--http":
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
        mcp.run(transport="http", port=port)
    else:
        mcp.run()  # stdio


if __name__ == "__main__":
    main()
