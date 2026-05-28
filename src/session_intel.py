"""Beyond-rubric session intelligence layer (PRD §7.3).

Distils each session into a structured `SessionMetadata` row via ONE LLM call. Captures:
- categories/intents touched, OOS ratio, OOS interests (product-expansion mining),
- user satisfaction sentiment + 1-sentence rationale,
- distilled_insights to feed the profile merger.

Triggered at session close (and every N turns for crash safety) from main.py / chainlit_app.py.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from src.config import GENERATION_MODEL, SESSIONS_DB
from src.nebius_client import call_llm, compute_cost
from src.prompts import SESSION_SUMMARIZER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class SessionMetadata(BaseModel):
    """Structured BI record for one chat session."""

    session_id: str
    user_id: str
    timestamp_start: str = ""
    timestamp_end: str = ""
    total_turns: int = 0
    categories_queried: list[str] = Field(default_factory=list)
    intents_queried: list[str] = Field(default_factory=list)
    oos_ratio: float = 0.0
    out_of_scope_interests: list[str] = Field(
        default_factory=list,
        description="OOS topics the user asked about — mined for product expansion ideas.",
    )
    user_satisfaction_sentiment: Literal["POSITIVE", "NEUTRAL", "NEGATIVE", "MIXED"] = "NEUTRAL"
    user_satisfaction_source: str = ""
    distilled_insights: list[str] = Field(
        default_factory=list,
        description="Free-form insights for the profile-merge step to fold into long-term profile.",
    )


# ---------------------------------------------------------------------------
# SQLite table
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS session_metadata (
    session_id              TEXT PRIMARY KEY,
    user_id                 TEXT NOT NULL,
    timestamp_start         TEXT,
    timestamp_end           TEXT,
    total_turns             INTEGER,
    categories_queried      TEXT,
    intents_queried         TEXT,
    oos_ratio               REAL,
    out_of_scope_interests  TEXT,
    user_satisfaction_sentiment TEXT,
    user_satisfaction_source    TEXT,
    distilled_insights      TEXT
);
CREATE INDEX IF NOT EXISTS idx_session_metadata_user ON session_metadata(user_id);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the sessions DB (same file SqliteSaver uses) and ensure the BI table exists."""
    if db_path is None:
        db_path = SESSIONS_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.executescript(_DDL)
    return conn


# ---------------------------------------------------------------------------
# LLM-driven summarisation
# ---------------------------------------------------------------------------


def _format_messages(messages: list[BaseMessage], max_per_msg: int = 500) -> str:
    """Compact rendering of the session's message history for the summariser."""
    lines: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            role = "User"
            text = m.content or ""
        elif isinstance(m, AIMessage):
            tcs = getattr(m, "tool_calls", None) or []
            if tcs:
                tool_names = ", ".join(tc["name"] for tc in tcs)
                role = "Agent[calls tools]"
                text = tool_names
            else:
                role = "Agent"
                text = m.content or ""
        elif isinstance(m, ToolMessage):
            role = f"Tool[{m.name}]"
            text = (m.content or "")[:200]
        else:
            role = type(m).__name__
            text = getattr(m, "content", "") or ""
        if len(text) > max_per_msg:
            text = text[:max_per_msg] + "..."
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def summarize_session(
    user_id: str,
    session_id: str,
    messages: list[BaseMessage],
) -> tuple[SessionMetadata, dict]:
    """One LLM call → SessionMetadata. Returns (metadata, telemetry)."""
    if not messages:
        return SessionMetadata(user_id=user_id, session_id=session_id), {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0.0,
        }

    convo = _format_messages(messages)
    now = dt.datetime.now().isoformat(timespec="seconds")
    user_prompt = (
        f"-- Session identifiers --\n"
        f"session_id: {session_id}\nuser_id: {user_id}\nclosed_at: {now}\n"
        f"-- End --\n\n"
        f"-- Full conversation --\n{convo}\n-- End conversation --\n\n"
        f"Emit a SessionMetadata JSON object summarising this session."
    )

    r = call_llm(
        SESSION_SUMMARIZER_SYSTEM_PROMPT,
        user_prompt,
        GENERATION_MODEL,
        response_format=SessionMetadata,
        temperature=0.0,
        max_tokens=900,
    )

    try:
        meta = SessionMetadata.model_validate_json(r["text"])
    except Exception:
        # Robust fallback: empty record with required identifiers preserved.
        meta = SessionMetadata(user_id=user_id, session_id=session_id)

    # Always overwrite identifiers — the LLM shouldn't be allowed to forge them.
    meta.user_id = user_id
    meta.session_id = session_id
    if not meta.timestamp_end:
        meta.timestamp_end = now

    telemetry = {
        "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"],
        "cost_usd": compute_cost(r["input_tokens"], r["output_tokens"], GENERATION_MODEL),
        "latency_ms": r["latency_ms"],
    }
    return meta, telemetry


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_session_metadata(meta: SessionMetadata, db_path: Path | None = None) -> None:
    """Idempotent upsert by session_id."""
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO session_metadata
              (session_id, user_id, timestamp_start, timestamp_end, total_turns,
               categories_queried, intents_queried, oos_ratio,
               out_of_scope_interests, user_satisfaction_sentiment, user_satisfaction_source,
               distilled_insights)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
              user_id=excluded.user_id,
              timestamp_start=excluded.timestamp_start,
              timestamp_end=excluded.timestamp_end,
              total_turns=excluded.total_turns,
              categories_queried=excluded.categories_queried,
              intents_queried=excluded.intents_queried,
              oos_ratio=excluded.oos_ratio,
              out_of_scope_interests=excluded.out_of_scope_interests,
              user_satisfaction_sentiment=excluded.user_satisfaction_sentiment,
              user_satisfaction_source=excluded.user_satisfaction_source,
              distilled_insights=excluded.distilled_insights
            """,
            (
                meta.session_id,
                meta.user_id,
                meta.timestamp_start,
                meta.timestamp_end,
                meta.total_turns,
                json.dumps(meta.categories_queried, ensure_ascii=False),
                json.dumps(meta.intents_queried, ensure_ascii=False),
                meta.oos_ratio,
                json.dumps(meta.out_of_scope_interests, ensure_ascii=False),
                meta.user_satisfaction_sentiment,
                meta.user_satisfaction_source,
                json.dumps(meta.distilled_insights, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_session_metadata(session_id: str, db_path: Path | None = None) -> SessionMetadata | None:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "SELECT * FROM session_metadata WHERE session_id = ?", (session_id,)
        )
        row = cur.fetchone()
        if not row:
            return None
        cols = [d[0] for d in cur.description]
        rec = dict(zip(cols, row))
        return SessionMetadata(
            session_id=rec["session_id"],
            user_id=rec["user_id"],
            timestamp_start=rec.get("timestamp_start") or "",
            timestamp_end=rec.get("timestamp_end") or "",
            total_turns=rec.get("total_turns") or 0,
            categories_queried=json.loads(rec.get("categories_queried") or "[]"),
            intents_queried=json.loads(rec.get("intents_queried") or "[]"),
            oos_ratio=rec.get("oos_ratio") or 0.0,
            out_of_scope_interests=json.loads(rec.get("out_of_scope_interests") or "[]"),
            user_satisfaction_sentiment=rec.get("user_satisfaction_sentiment") or "NEUTRAL",
            user_satisfaction_source=rec.get("user_satisfaction_source") or "",
            distilled_insights=json.loads(rec.get("distilled_insights") or "[]"),
        )
    finally:
        conn.close()


def list_recent_session_insights_for_user(
    user_id: str, limit: int = 5, db_path: Path | None = None
) -> list[dict]:
    """Return recent {distilled_insights, user_satisfaction_source} dicts for profile merging."""
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            SELECT distilled_insights, user_satisfaction_source, timestamp_end
              FROM session_metadata
             WHERE user_id = ?
             ORDER BY timestamp_end DESC
             LIMIT ?
            """,
            (user_id, limit),
        )
        out: list[dict] = []
        for row in cur.fetchall():
            out.append(
                {
                    "distilled_insights": json.loads(row[0] or "[]"),
                    "user_satisfaction_source": row[1] or "",
                    "timestamp_end": row[2] or "",
                }
            )
        return out
    finally:
        conn.close()
