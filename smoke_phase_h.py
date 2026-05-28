"""Phase H smoke test: session_summarizer + SQLite persistence + recall."""

import sys
import shutil
import tempfile
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, ".")

TMP = Path(tempfile.mkdtemp(prefix="ex3_smoke_h_"))
print(f"[smoke] isolated data dir: {TMP}")

import src.config as cfg

cfg.PROFILES_DIR = TMP / "profiles"
cfg.SESSIONS_DB = TMP / "sessions.db"

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.session_intel import (  # noqa: E402
    list_recent_session_insights_for_user,
    load_session_metadata,
    save_session_metadata,
    summarize_session,
)


USER_ID = "yehuda"
SESSION_ID = "smoke-h-2026-05-28"


def synthetic_session() -> list:
    """A short canned conversation: 1 in-scope refund query, 1 OOS, an expression of mild frustration."""
    return [
        HumanMessage(content="How many refund requests did we get?"),
        AIMessage(content="", tool_calls=[{"id": "1", "name": "count_rows", "args": {"intent": "get_refund"}}]),
        ToolMessage(tool_call_id="1", name="count_rows", content="997"),
        AIMessage(content="We got 997 refund requests."),
        HumanMessage(content="Can you compare us to Zendesk's refund-to-resolution time?"),
        AIMessage(content="I'm a data analyst for the Bitext customer-service dataset — I can only answer questions about the data we have. I can't help with Zendesk comparisons."),
        HumanMessage(content="Ugh, that's annoying. OK then, show me 3 examples from the SHIPPING category."),
        AIMessage(content="", tool_calls=[{"id": "2", "name": "get_examples", "args": {"category": "SHIPPING", "n": 3}}]),
        ToolMessage(tool_call_id="2", name="get_examples", content='[{"category": "SHIPPING", "intent": "set_up_shipping_address", "instruction": "help with new address", "response": "..."}]'),
        AIMessage(content="Here are 3 shipping examples. [...]"),
        HumanMessage(content="Thanks, that's useful."),
        AIMessage(content="You're welcome."),
    ]


def main() -> int:
    try:
        msgs = synthetic_session()
        print(f"[smoke] synthetic conversation: {len(msgs)} messages")

        # 1. Summarise
        print("\n[1] running session_summarizer…")
        meta, telemetry = summarize_session(USER_ID, SESSION_ID, msgs)
        print(f"   tokens: {telemetry['input_tokens']}+{telemetry['output_tokens']}  cost: ${telemetry['cost_usd']:.5f}  latency: {telemetry['latency_ms']:.0f} ms")
        print(f"\n   produced SessionMetadata:")
        print(meta.model_dump_json(indent=2))

        # 2. Save
        print("\n[2] saving to SQLite…")
        save_session_metadata(meta)
        print(f"   db: {cfg.SESSIONS_DB}")

        # 3. Reload and verify
        print("\n[3] reloading and verifying…")
        reloaded = load_session_metadata(SESSION_ID)
        assert reloaded is not None, "Did not reload session metadata"
        assert reloaded.session_id == SESSION_ID
        assert reloaded.user_id == USER_ID
        print(f"   ✓ reload OK; sentiment={reloaded.user_satisfaction_sentiment}")

        # 4. Recent insights API
        print("\n[4] list_recent_session_insights_for_user…")
        rows = list_recent_session_insights_for_user(USER_ID, limit=5)
        print(f"   {len(rows)} row(s) returned")
        for r in rows:
            print(f"   - insights={r['distilled_insights']}; sentiment_src={r['user_satisfaction_source'][:80]!r}")

        # 5. Sanity assertions
        print("\n[5] assertions…")
        if meta.user_satisfaction_sentiment in ("POSITIVE", "NEUTRAL", "NEGATIVE", "MIXED"):
            print("   ✓ sentiment label valid")
        else:
            print(f"   ⚠ unexpected sentiment: {meta.user_satisfaction_sentiment}")
        if any("zendesk" in s.lower() or "comparison" in s.lower() or "crm" in s.lower() for s in meta.out_of_scope_interests):
            print(f"   ✓ OOS interest captured (Zendesk/comparison): {meta.out_of_scope_interests}")
        else:
            print(f"   ⚠ OOS interest list may have missed Zendesk: {meta.out_of_scope_interests}")
        # Categories should include REFUND, SHIPPING based on the conversation
        cats_lower = [c.lower() for c in meta.categories_queried]
        if any("refund" in c for c in cats_lower) or any("shipping" in c for c in cats_lower):
            print(f"   ✓ categories_queried captured: {meta.categories_queried}")
        else:
            print(f"   ⚠ categories_queried may have missed REFUND/SHIPPING: {meta.categories_queried}")

    except Exception:
        traceback.print_exc()
        return 1
    finally:
        try:
            shutil.rmtree(TMP)
        except Exception:
            pass
    print("\n[smoke H PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
