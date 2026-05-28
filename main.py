"""CLI entry point for the Customer Service Data Analyst Agent.

Usage:
    python main.py                                  # both --user and --session default to "default"
    python main.py --user alice --session morning   # full form, resumes prior conversation
    python main.py --user alice                     # session defaults to today's date
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import traceback
from typing import Any

# Force UTF-8 stdout/stderr so emoji + arrow output survives Windows cp1255 consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import build_graph
from src.config import PROFILE_MERGE_EVERY_N_TURNS
from src.memory import (
    get_checkpointer,
    load_profile,
    merge_profile,
    profile_is_empty,
    save_profile,
)
from src.session_intel import save_session_metadata, summarize_session


def _print_node_update(node_name: str, delta: dict[str, Any]) -> None:
    """Pretty-print a single LangGraph node update as a reasoning step."""
    if node_name == "router":
        route = delta.get("route", "?")
        conf = delta.get("router_confidence", 0.0)
        reason = delta.get("router_reasoning", "")
        print(f"  [router] {route}  (conf={conf:.2f})  — {reason}")

    elif node_name == "agent":
        for msg in delta.get("messages", []) or []:
            if isinstance(msg, AIMessage):
                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls:
                    for tc in tool_calls:
                        args_str = ", ".join(f"{k}={v!r}" for k, v in (tc.get("args") or {}).items())
                        print(f"  [agent → tool]  {tc['name']}({args_str})")
                else:
                    print("  [agent → final answer]")

    elif node_name == "tools":
        for msg in delta.get("messages", []) or []:
            if isinstance(msg, ToolMessage):
                content = (msg.content or "").strip().replace("\n", " ")
                preview = content[:200] + ("…" if len(content) > 200 else "")
                print(f"  [tool result]  {msg.name}: {preview}")

    elif node_name == "oos_decliner":
        print("  [out-of-scope — declined politely]")

    elif node_name == "graceful_fallback":
        print("  [budget cap reached → graceful fallback synthesis]")

    elif node_name == "start_turn":
        pass  # silent


def _default_session_id() -> str:
    return dt.date.today().isoformat()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Customer Service Data Analyst Agent (Bitext dataset)."
    )
    p.add_argument(
        "--user", default="default",
        help="User ID — drives the persistent profile. Default: 'default'.",
    )
    p.add_argument(
        "--session", default=None,
        help="Session ID — drives the conversation checkpoint. Default: today's date.",
    )
    return p.parse_args()


def _run_profile_merge(user_id: str, recent_messages: list) -> None:
    """Single LLM call to fold recent conversation into the persistent profile."""
    profile = load_profile(user_id)
    new_profile, telemetry = merge_profile(profile, recent_messages)
    save_profile(new_profile)
    print(
        f"  [profile merged]  tokens={telemetry['input_tokens']}+{telemetry['output_tokens']}  "
        f"cost=${telemetry['cost_usd']:.5f}  latency={telemetry['latency_ms']:.0f} ms"
    )


def _run_session_summary(user_id: str, session_id: str, messages: list) -> None:
    """Beyond-rubric BI: single LLM call → SessionMetadata row in SQLite."""
    meta, telemetry = summarize_session(user_id, session_id, messages)
    save_session_metadata(meta)
    print(
        f"  [session summarised] sentiment={meta.user_satisfaction_sentiment}  "
        f"insights={len(meta.distilled_insights)}  oos_topics={len(meta.out_of_scope_interests)}  "
        f"tokens={telemetry['input_tokens']}+{telemetry['output_tokens']}  "
        f"cost=${telemetry['cost_usd']:.5f}"
    )


def main() -> int:
    args = parse_args()
    user_id = args.user
    session_id = args.session or _default_session_id()

    profile = load_profile(user_id)

    print("=" * 70)
    print("Customer Service Data Analyst Agent")
    print(f"  user:    {user_id}")
    print(f"  session: {session_id}")
    if not profile_is_empty(profile):
        print(f"  profile: loaded ({profile.last_updated or 'no timestamp'})")
    print("  Type your question, or /exit to quit.")
    print("=" * 70)

    checkpointer = get_checkpointer()
    graph = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": session_id}}

    turn_count = 0

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[session interrupted]")
            user_input = "/exit"

        if not user_input:
            continue

        if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
            # Final profile merge + session summary before exit (best-effort).
            try:
                final_state = graph.get_state(config).values
                msgs = final_state.get("messages", [])
                if msgs:
                    print("\n[session closing — merging profile + summarising session…]")
                    _run_profile_merge(user_id, msgs)
                    _run_session_summary(user_id, session_id, msgs)
            except Exception as e:
                print(f"  [session-close artifacts skipped: {e}]")
            print("[session closed]")
            return 0

        initial: dict[str, Any] = {
            "messages": [HumanMessage(content=user_input)],
            "user_id": user_id,
            "session_id": session_id,
        }

        print("\n--- reasoning ---")
        try:
            for chunk in graph.stream(initial, config, stream_mode="updates"):
                for node_name, delta in chunk.items():
                    _print_node_update(node_name, delta)
        except Exception:
            print("\n[ERROR during agent execution]")
            traceback.print_exc()
            continue

        # Pull the final state to display the answer + budget summary
        state = graph.get_state(config).values
        final_msg = state["messages"][-1]
        budget = state.get("budget")
        answer = getattr(final_msg, "content", "") or ""

        print("\n--- answer ---")
        print(f"Assistant: {answer}")
        if budget is not None:
            print(
                f"\n  [{budget.badge} {budget.level.value}]  "
                f"iters={budget.iterations_used}  tokens={budget.tokens_used}  "
                f"cost=${budget.cost_usd:.5f}  elapsed={budget.elapsed_s:.2f}s"
            )

        # Periodic profile merge + session summary (every N turns; crash-safety)
        turn_count += 1
        if turn_count % PROFILE_MERGE_EVERY_N_TURNS == 0:
            try:
                print(f"\n[opportunistic merge + summary — turn {turn_count}]")
                _run_profile_merge(user_id, state["messages"])
                _run_session_summary(user_id, session_id, state["messages"])
            except Exception as e:
                print(f"  [opportunistic merge skipped: {e}]")


if __name__ == "__main__":
    sys.exit(main())
