"""End-to-end smoke test: run the exact stress query that hit the JSON-fallback bug,
verify the final assistant message is prose (no tool-call JSON)."""

import sys
import traceback

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, ".")

from langchain_core.messages import HumanMessage

from src.agent import _looks_like_tool_json, build_graph

QUERY = (
    "Give me the row count for every single category and the row count for every "
    "single intent and tell me which is the largest and which is the smallest"
)


def main() -> int:
    print(f"Query: {QUERY!r}\n")
    graph = build_graph()
    config = {"configurable": {"thread_id": "fallback-e2e"}}
    initial = {
        "messages": [HumanMessage(content=QUERY)],
        "user_id": "smoke",
        "session_id": "fallback-e2e",
    }

    try:
        graph.invoke(initial, config)
    except Exception:
        traceback.print_exc()
        return 1

    state = graph.get_state(config).values
    final = state["messages"][-1]
    budget = state.get("budget")
    answer = (getattr(final, "content", "") or "").strip()

    print("=" * 75)
    print("Final assistant message:")
    print("=" * 75)
    print(answer)
    print("=" * 75)

    print(f"\nBudget: {budget.badge if budget else '?'} {budget.level.value if budget else '?'}")
    print(f"  iters={budget.iterations_used if budget else 0}  "
          f"tokens={budget.tokens_used if budget else 0}  "
          f"cost=${budget.cost_usd if budget else 0:.5f}  "
          f"elapsed={budget.elapsed_s if budget else 0:.2f}s")

    print("\n" + "=" * 75)
    print("Assertions:")
    print("=" * 75)

    is_json = _looks_like_tool_json(answer)
    print(f"  [{'FAIL' if is_json else 'PASS'}] answer is prose, not tool-call JSON")

    starts_clean = not answer.startswith("{") and not answer.startswith("[")
    print(f"  [{'PASS' if starts_clean else 'FAIL'}] answer does NOT start with {{ or [")

    has_partial = any(
        kw in answer.lower()
        for kw in ["processing limit", "gathered", "partial", "limit reached", "categor", "intent", "row"]
    )
    print(f"  [{'PASS' if has_partial else 'FAIL'}] answer references partial/data content")

    if is_json or not starts_clean:
        print("\n[BAD] graceful_fallback still emits JSON — defensive intercept did NOT fire.")
        return 1
    print("\n[PASS] graceful_fallback intercept works — Chainlit will show prose, not JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
