"""Phase C smoke test: SqliteSaver memory + UserProfile + simulated restart."""

import sys
import shutil
import tempfile
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, ".")

# Redirect data paths to an isolated temp dir so the smoke test doesn't pollute the real data/.
TMP = Path(tempfile.mkdtemp(prefix="ex3_smoke_c_"))
print(f"[smoke] isolated data dir: {TMP}")

import src.config as cfg

cfg.PROFILES_DIR = TMP / "profiles"
cfg.SESSIONS_DB = TMP / "sessions.db"

# Late imports — must come AFTER config patch so they see the new paths.
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.agent import build_graph  # noqa: E402
from src.memory import (  # noqa: E402
    get_checkpointer,
    load_profile,
    merge_profile,
    save_profile,
)


USER_ID = "yehuda"
SESSION_ID = "smoke-c"


def run_turn(graph, config, user_input: str) -> dict:
    """Run one turn; print reasoning; return final state."""
    print(f"\n>>> USER: {user_input}")
    initial = {
        "messages": [HumanMessage(content=user_input)],
        "user_id": USER_ID,
        "session_id": SESSION_ID,
    }
    for chunk in graph.stream(initial, config, stream_mode="updates"):
        for node_name, delta in chunk.items():
            if node_name == "router":
                print(f"  [router] {delta.get('route')} conf={delta.get('router_confidence',0):.2f}")
            elif node_name == "agent":
                for m in delta.get("messages", []):
                    if isinstance(m, AIMessage):
                        tcs = getattr(m, "tool_calls", None) or []
                        if tcs:
                            for tc in tcs:
                                print(f"  [agent → tool] {tc['name']}({tc.get('args')})")
                        else:
                            print(f"  [agent → final]")
            elif node_name == "tools":
                for m in delta.get("messages", []):
                    if isinstance(m, ToolMessage):
                        preview = (m.content or "")[:160].replace("\n", " ")
                        print(f"  [tool result] {m.name}: {preview}")
            elif node_name == "oos_decliner":
                print(f"  [oos declined]")
            elif node_name == "graceful_fallback":
                print(f"  [graceful fallback]")

    state = graph.get_state(config).values
    final = state["messages"][-1]
    print(f"\n  ASSISTANT: {(final.content or '')[:400]}")
    return state


def phase_1() -> None:
    """Session #1: turns 1-3, then write the profile to disk."""
    print("\n" + "=" * 70)
    print("PHASE 1 — fresh session, three turns")
    print("=" * 70)

    checkpointer = get_checkpointer(cfg.SESSIONS_DB)
    graph = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": SESSION_ID}}

    run_turn(graph, config, "Hi, my name is Yehuda and I'm interested in refund patterns.")
    run_turn(graph, config, "How many refund requests did we get?")
    state = run_turn(graph, config, "What about shipping?")

    # Save profile based on this conversation
    print("\n[merging profile…]")
    profile = load_profile(USER_ID)
    new_profile, tel = merge_profile(profile, state["messages"])
    save_profile(new_profile)
    print(f"  profile after merge: {new_profile.model_dump_json(indent=2)}")


def phase_2() -> None:
    """Simulated restart: NEW graph, NEW checkpointer connection against same DB. Validate
    that the conversation history persisted AND that the profile recall works."""
    print("\n" + "=" * 70)
    print("PHASE 2 — simulated restart (new process, same DB)")
    print("=" * 70)

    checkpointer = get_checkpointer(cfg.SESSIONS_DB)
    graph = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": SESSION_ID}}

    # Sanity-check: the SqliteSaver should have history for this thread
    state = graph.get_state(config).values
    n_msgs = len(state.get("messages", []))
    print(f"  history restored from SqliteSaver: {n_msgs} messages")
    assert n_msgs > 0, "Checkpoint did not restore conversation history!"

    # Follow-up that requires earlier turns
    run_turn(graph, config, "What was the refund count again?")
    run_turn(graph, config, "What do you remember about me?")


def verify_profile() -> None:
    print("\n" + "=" * 70)
    print("PROFILE VERIFICATION")
    print("=" * 70)
    profile = load_profile(USER_ID)
    print(profile.model_dump_json(indent=2))
    assert profile.user_id == USER_ID, "Profile user_id mismatch"
    if profile.name and "yehuda" in profile.name.lower():
        print("  ✓ profile captured the user's name")
    else:
        print("  ⚠ profile did NOT capture the user's name (LLM may have been conservative)")
    if profile.recurring_topics:
        print(f"  ✓ recurring_topics populated: {profile.recurring_topics}")
    else:
        print("  ⚠ no recurring topics captured")


def main() -> int:
    try:
        phase_1()
        phase_2()
        verify_profile()
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        # Clean up temp data dir
        try:
            shutil.rmtree(TMP)
        except Exception:
            pass
    print("\n[smoke test PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
