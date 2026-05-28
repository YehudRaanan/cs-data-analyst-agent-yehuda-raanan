"""End-to-end smoke test for the Phase B agent. Runs 5 queries non-interactively."""

import sys
import traceback

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, ".")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import build_graph

QUERIES = [
    ("What categories exist in the dataset?", "structured · list_categories"),
    ("How many refund requests did we get?", "structured · count_rows(intent=get_refund)"),
    ("Show me 3 examples from the SHIPPING category.", "structured · get_examples(category=SHIPPING, n=3)"),
    ("What is the distribution of intents in the ACCOUNT category?", "structured · get_intent_distribution(category=ACCOUNT)"),
    ("Who is the president of France?", "out_of_scope"),
]


def run() -> int:
    graph = build_graph()
    config = {"configurable": {"thread_id": "smoke-test"}}

    fails = 0
    for i, (query, expected_label) in enumerate(QUERIES, 1):
        print("\n" + "=" * 75)
        print(f"[{i}/{len(QUERIES)}] {query}")
        print(f"  Expected: {expected_label}")
        print("=" * 75)
        try:
            for chunk in graph.stream(
                {"messages": [HumanMessage(content=query)], "user_id": "smoke", "session_id": "smoke-test"},
                config,
                stream_mode="updates",
            ):
                for node_name, delta in chunk.items():
                    if node_name == "router":
                        print(f"  [router] {delta.get('route')} conf={delta.get('router_confidence',0):.2f} | {delta.get('router_reasoning','')}")
                    elif node_name == "agent":
                        for m in delta.get("messages", []):
                            if isinstance(m, AIMessage):
                                tcs = getattr(m, "tool_calls", None) or []
                                if tcs:
                                    for tc in tcs:
                                        print(f"  [agent → tool] {tc['name']}({tc.get('args')})")
                                else:
                                    print(f"  [agent → final] {(m.content or '')[:300]}")
                    elif node_name == "tools":
                        for m in delta.get("messages", []):
                            if isinstance(m, ToolMessage):
                                preview = (m.content or "")[:300].replace("\n", " ")
                                print(f"  [tool result] {m.name}: {preview}")
                    elif node_name == "oos_decliner":
                        print(f"  [oos declined]")
                    elif node_name == "graceful_fallback":
                        print(f"  [graceful fallback]")

            # Final state
            state = graph.get_state(config).values
            messages = state.get("messages", [])
            final_msg = messages[-1] if messages else None
            if final_msg is not None and getattr(final_msg, "content", None):
                preview = (final_msg.content or "").strip().replace("\n", " ")
                if len(preview) > 400:
                    preview = preview[:400] + "..."
                print(f"\n  ANSWER: {preview}")
            budget = state.get("budget")
            if budget is not None:
                print(f"  [budget {budget.badge} {budget.level.value}] iters={budget.iterations_used} tokens={budget.tokens_used} cost=${budget.cost_usd:.5f} elapsed={budget.elapsed_s:.2f}s")

        except Exception:
            print("  [ERROR]")
            traceback.print_exc()
            fails += 1

        # Reset thread for each query (smoke isolation; real CLI keeps thread)
        config = {"configurable": {"thread_id": f"smoke-test-{i}"}}

    print("\n" + "=" * 75)
    print(f"Smoke test complete. Failures: {fails}/{len(QUERIES)}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
