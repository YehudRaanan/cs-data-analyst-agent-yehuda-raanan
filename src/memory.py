"""Memory module: SqliteSaver checkpointer + per-user distilled profile + profile-merge node.

- Episodic memory (conversation history) lives in `data/sessions.db` via SqliteSaver,
  keyed by `thread_id == session_id`.
- User profile lives at `data/profiles/<user_id>.json` (Pydantic-validated).
- `merge_profile()` runs ONE LLM call to distil recent messages into the profile.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Iterable

import aiosqlite
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from src.config import GENERATION_MODEL, PROFILES_DIR, SESSIONS_DB
from src.nebius_client import call_llm, compute_cost
from src.prompts import PROFILE_MERGE_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# User profile
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    """Distilled facts about a user. NOT a replay of conversation history."""

    user_id: str
    name: str | None = Field(default=None, description="User's stated name, if shared.")
    recurring_topics: list[str] = Field(
        default_factory=list,
        description="Topics the user has asked about repeatedly (e.g. 'refunds', 'shipping policy').",
    )
    preferences: list[str] = Field(
        default_factory=list,
        description="Stated preferences (e.g. 'prefers terse answers', 'wants distributions').",
    )
    freeform_notes: list[str] = Field(
        default_factory=list,
        description="Other distilled facts (e.g. 'works in e-commerce ops').",
    )
    last_updated: str = ""


def _profile_path(user_id: str) -> Path:
    return PROFILES_DIR / f"{user_id}.json"


def load_profile(user_id: str) -> UserProfile:
    """Read profile from disk; return an empty one if not yet written."""
    p = _profile_path(user_id)
    if p.exists():
        try:
            return UserProfile.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:
            # Corrupted file — start fresh, don't crash the user's session.
            pass
    return UserProfile(user_id=user_id)


def save_profile(profile: UserProfile) -> None:
    """Atomically write profile JSON. Updates `last_updated`."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    profile.last_updated = dt.datetime.now().isoformat(timespec="seconds")
    out = _profile_path(profile.user_id)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(out)


def profile_is_empty(profile: UserProfile) -> bool:
    """True if no distilled facts have been recorded yet."""
    return (
        profile.name is None
        and not profile.recurring_topics
        and not profile.preferences
        and not profile.freeform_notes
    )


def format_profile_for_prompt(profile: UserProfile) -> str:
    """Render the profile as a compact human-readable block for the agent's system prompt."""
    if profile_is_empty(profile):
        return ""
    lines = [f"- user_id: {profile.user_id}"]
    if profile.name:
        lines.append(f"- name: {profile.name}")
    if profile.recurring_topics:
        lines.append(f"- recurring_topics: {', '.join(profile.recurring_topics)}")
    if profile.preferences:
        lines.append(f"- preferences: {', '.join(profile.preferences)}")
    if profile.freeform_notes:
        lines.append(f"- notes: {', '.join(profile.freeform_notes)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Profile merge (single LLM call)
# ---------------------------------------------------------------------------


def _messages_to_excerpt(messages: Iterable[BaseMessage], max_per_msg: int = 400) -> str:
    """Render the last few messages as a short text excerpt for the merge prompt."""
    out: list[str] = []
    for m in messages:
        content = getattr(m, "content", None)
        if not content:
            continue
        role = type(m).__name__.replace("Message", "")
        text = content if len(content) <= max_per_msg else content[:max_per_msg] + "..."
        out.append(f"{role}: {text}")
    return "\n".join(out)


def merge_profile(
    profile: UserProfile,
    recent_messages: list[BaseMessage],
    *,
    max_messages: int = 12,
) -> tuple[UserProfile, dict]:
    """Run one LLM call to fold new info from `recent_messages` into `profile`.

    Returns (updated_profile, telemetry). Telemetry has input_tokens, output_tokens,
    cost_usd, latency_ms so callers can charge the budget.
    """
    if not recent_messages:
        return profile, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms": 0.0}

    tail = recent_messages[-max_messages:]
    excerpt = _messages_to_excerpt(tail)

    user_prompt = (
        "-- Existing Profile (JSON) --\n"
        f"{profile.model_dump_json(indent=2)}\n"
        "-- End of Existing Profile --\n\n"
        "-- Recent Conversation Excerpt --\n"
        f"{excerpt}\n"
        "-- End of Recent Conversation Excerpt --\n\n"
        "Return the UPDATED user profile as JSON (matching the existing schema). "
        "Preserve prior facts unless contradicted. Do NOT invent facts. If nothing new "
        "is learned, return the existing profile unchanged."
    )

    r = call_llm(
        PROFILE_MERGE_SYSTEM_PROMPT,
        user_prompt,
        GENERATION_MODEL,
        response_format=UserProfile,
        temperature=0.0,
        max_tokens=600,
    )
    try:
        new_profile = UserProfile.model_validate_json(r["text"])
    except Exception:
        # On parse failure, keep the prior profile rather than crash.
        new_profile = profile
    # Always preserve the canonical user_id (the LLM shouldn't be allowed to change it).
    new_profile.user_id = profile.user_id

    telemetry = {
        "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"],
        "cost_usd": compute_cost(r["input_tokens"], r["output_tokens"], GENERATION_MODEL),
        "latency_ms": r["latency_ms"],
    }
    return new_profile, telemetry


# ---------------------------------------------------------------------------
# Checkpointer (SqliteSaver)
# ---------------------------------------------------------------------------


def get_checkpointer(db_path: Path | None = None) -> SqliteSaver:
    """Create a SqliteSaver against a persistent on-disk DB (SYNC — for CLI / eval harness).

    Connection lives as long as the returned saver does. Multiple threads can use it
    safely (`check_same_thread=False`).
    """
    if db_path is None:
        db_path = SESSIONS_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


async def get_async_checkpointer(db_path: Path | None = None) -> AsyncSqliteSaver:
    """Create an AsyncSqliteSaver — required for ASYNC callers (Chainlit's astream).

    Caller is responsible for closing the underlying aiosqlite connection at shutdown
    (typically in `@cl.on_chat_end`). Access the connection via `saver.conn`.
    """
    if db_path is None:
        db_path = SESSIONS_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path))
    return AsyncSqliteSaver(conn)
