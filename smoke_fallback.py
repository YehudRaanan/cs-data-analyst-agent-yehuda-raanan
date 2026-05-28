"""Smoke-test the graceful_fallback JSON detection + manual summary helpers."""
import sys

sys.path.insert(0, ".")

from langchain_core.messages import ToolMessage

from src.agent import _looks_like_tool_json, _manual_partial_summary, build_graph


def main() -> int:
    cases = [
        ("empty", "", False),
        ("plain prose", "There are 997 refund requests.", False),
        ("just a number", "997", False),
        ("the bad case", '{"name": "count_rows", "parameters": {"category": "ORDER"}}', True),
        ("array form", '[{"name": "count_rows"}]', True),
        ("tool_calls form", '{"tool_calls": [{"name": "x"}]}', True),
        ("indented prose with brace", "Result: {ACCOUNT: 5986}", False),
    ]
    fails = 0
    for label, text, expected in cases:
        got = _looks_like_tool_json(text)
        ok = got == expected
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: expected={expected} got={got}")
        if not ok:
            fails += 1

    print("\nmanual_partial_summary on 2 tool results:")
    print(
        _manual_partial_summary(
            [
                ToolMessage(tool_call_id="a", name="count_rows", content="3988"),
                ToolMessage(
                    tool_call_id="b",
                    name="list_categories",
                    content='["ACCOUNT", "ORDER", "REFUND"]',
                ),
            ]
        )
    )

    print("\nbuild_graph compiles:", bool(build_graph()))
    return fails


if __name__ == "__main__":
    sys.exit(main())
