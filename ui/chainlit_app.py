"""Chainlit chat UI for the Customer Service Data Analyst Agent.

Run:
    chainlit run ui/chainlit_app.py
    # then open the printed URL in your browser

Features:
- Live streaming reasoning steps (router decision, tool calls, tool results) as `cl.Step`s
- Budget pressure badge (🟢/🟡/🟠/🔴) shown at the end of each assistant message
- User ID + Session ID configurable via the ⚙ Settings panel (sidebar)
- Profile auto-loaded at chat start; auto-merged on chat end
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

# Hard cap on a single turn's wall-clock time in the UI. The agent's own budget guard
# (project_requirements.md §6) caps at max_latency_s=25; this is a belt-and-suspenders
# safety net in case anything (LLM, aiosqlite, tool) hangs at the OS / network layer.
TURN_TIMEOUT_S = 120.0

# Ensure project root is importable (Chainlit may launch from any cwd).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import TextInput  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.agent import build_graph  # noqa: E402
from src.memory import (  # noqa: E402
    get_async_checkpointer,
    load_profile,
    merge_profile,
    profile_is_empty,
    save_profile,
)
from src.session_intel import save_session_metadata, summarize_session  # noqa: E402


def _default_session_id() -> str:
    return dt.date.today().isoformat()


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialise the per-chat graph, default identities, and Settings sidebar."""
    user_id = "default"
    session_id = _default_session_id()

    # Settings panel — lets the user override identity mid-chat.
    await cl.ChatSettings(
        [
            TextInput(
                id="user_id",
                label="User ID (drives persistent profile)",
                initial=user_id,
            ),
            TextInput(
                id="session_id",
                label="Session ID (resume a prior conversation by ID)",
                initial=session_id,
            ),
        ]
    ).send()

    checkpointer = await get_async_checkpointer()
    graph = build_graph(checkpointer=checkpointer)

    cl.user_session.set("graph", graph)
    cl.user_session.set("checkpointer", checkpointer)
    cl.user_session.set("user_id", user_id)
    cl.user_session.set("session_id", session_id)

    profile = load_profile(user_id)

    # Visible welcome — short, actionable.
    welcome = (
        "**Customer Service Data Analyst Agent**\n\n"
        "Ask me anything about the Bitext customer-service dataset — counts, "
        "distributions, examples, summarisations. Or just say *what do you "
        "remember about me?*"
    )
    if not profile_is_empty(profile):
        welcome += f"\n\n_Profile loaded ({profile.last_updated or 'no timestamp'})._"
    await cl.Message(content=welcome).send()

    # Session / dataset details — collapsed by default so they don't dominate the chat.
    details_lines = [
        f"- user: `{user_id}`  ·  session: `{session_id}`",
        "- 26 872 rows · 11 categories · 27 intents",
    ]
    async with cl.Step(name="ℹ️ Session info", type="run") as step:
        step.output = "\n".join(details_lines)


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    """Settings changed — reload identity. If session_id changed, future turns use the new thread."""
    new_user = (settings.get("user_id") or "").strip() or "default"
    new_session = (settings.get("session_id") or "").strip() or _default_session_id()

    prev_user = cl.user_session.get("user_id")
    prev_session = cl.user_session.get("session_id")
    cl.user_session.set("user_id", new_user)
    cl.user_session.set("session_id", new_session)

    if new_user != prev_user or new_session != prev_session:
        msg = "_Settings updated: "
        if new_user != prev_user:
            msg += f"user `{prev_user}` → `{new_user}`. "
        if new_session != prev_session:
            msg += f"session `{prev_session}` → `{new_session}`. "
        msg += "Next turn will use these._"
        await cl.Message(content=msg).send()


def _format_tool_args(args: dict | None) -> str:
    if not args:
        return "{}"
    try:
        return json.dumps(args, indent=2, ensure_ascii=False)
    except Exception:
        return str(args)


def _format_tool_result(content: str) -> str:
    """Pretty-print tool result; truncate if very long."""
    s = (content or "").strip()
    if len(s) > 1500:
        s = s[:1500] + "\n…(truncated)"
    # Try to pretty-print JSON-ish content
    try:
        parsed = json.loads(s)
        return "```json\n" + json.dumps(parsed, indent=2, ensure_ascii=False) + "\n```"
    except Exception:
        return s


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Run one agent turn. Stream reasoning steps as cl.Steps; emit final answer + budget badge."""
    graph = cl.user_session.get("graph")
    user_id = cl.user_session.get("user_id")
    session_id = cl.user_session.get("session_id")

    if graph is None:
        await cl.Message(content="Agent not initialised. Please refresh the page.").send()
        return

    config = {"configurable": {"thread_id": session_id}}
    initial = {
        "messages": [HumanMessage(content=message.content)],
        "user_id": user_id,
        "session_id": session_id,
    }

    # Visible "Thinking…" placeholder so the user can tell slow ≠ stuck.
    status_msg = cl.Message(content="🧠 Thinking…")
    await status_msg.send()

    # Remember tool-call args as the agent emits them; we render the step
    # ATOMICALLY when the tool result arrives so the UI doesn't reorder it.
    pending_tool_args: dict[str, dict] = {}

    async def _set_status(text: str) -> None:
        status_msg.content = text
        await status_msg.update()

    async def _run_turn() -> None:
        """Inner coroutine — wrapped by `asyncio.wait_for` for a hard timeout."""
        async for chunk in graph.astream(initial, config, stream_mode="updates"):
            for node_name, delta in chunk.items():
                if node_name == "router":
                    async with cl.Step(name="🧭 Router", type="llm") as step:
                        route = delta.get("route", "?")
                        conf = delta.get("router_confidence", 0.0)
                        reason = delta.get("router_reasoning", "")
                        step.input = message.content
                        step.output = f"**Route:** `{route}`  (conf={conf:.2f})\n\n{reason}"
                    await _set_status(f"🧭 Routed as **{route}** — picking tools…")

                elif node_name == "agent":
                    for m in delta.get("messages", []) or []:
                        if isinstance(m, AIMessage):
                            tcs = getattr(m, "tool_calls", None) or []
                            for tc in tcs:
                                key = tc.get("id") or tc["name"]
                                pending_tool_args[key] = tc.get("args") or {}
                                pending_tool_args.setdefault(tc["name"], tc.get("args") or {})
                            if tcs:
                                names = ", ".join(f"`{tc['name']}`" for tc in tcs)
                                hint = ""
                                if any(tc["name"] == "summarize_category" for tc in tcs):
                                    hint = "  _(this one is slow — typically 20-40 s on Nebius)_"
                                await _set_status(f"🔧 Calling {names}…{hint}")
                            elif (m.content or "").strip():
                                await _set_status("✍️ Writing the answer…")

                elif node_name == "tools":
                    for m in delta.get("messages", []) or []:
                        if isinstance(m, ToolMessage):
                            args = (
                                pending_tool_args.pop(m.tool_call_id, None)
                                or pending_tool_args.pop(m.name, None)
                                or {}
                            )
                            async with cl.Step(name=f"🔧 {m.name}", type="tool") as step:
                                step.input = _format_tool_args(args)
                                step.output = _format_tool_result(m.content)
                    await _set_status("📊 Tool results received — synthesising answer…")

                elif node_name == "oos_decliner":
                    async with cl.Step(name="🛑 Out-of-scope decliner", type="run") as step:
                        step.output = "Query classified as out-of-scope — agent declined."

                elif node_name == "graceful_fallback":
                    async with cl.Step(name="⚠️ Graceful fallback", type="run") as step:
                        step.output = "Budget cap reached. Synthesising best-effort partial answer from gathered tool results."
                    await _set_status("⚠️ Budget cap reached — writing a partial answer…")

        # Final state + answer + budget badge
        snapshot = await graph.aget_state(config)
        state = snapshot.values
        final_msg = state["messages"][-1]
        budget = state.get("budget")

        answer = (getattr(final_msg, "content", "") or "").strip()
        if budget is not None:
            badge = (
                f"\n\n---\n"
                f"{budget.badge} **{budget.level.value}**  ·  "
                f"iters={budget.iterations_used}  ·  tokens={budget.tokens_used}  ·  "
                f"cost=`${budget.cost_usd:.5f}`  ·  elapsed={budget.elapsed_s:.2f}s"
            )
        else:
            badge = ""

        # Drop the "Thinking…" placeholder (which is anchored at the TOP of the turn)
        # and emit the final answer as a fresh message — it lands at the bottom,
        # below the router + tool steps, where the user expects it.
        try:
            await status_msg.remove()
        except Exception:
            # If `remove` isn't supported by this Chainlit version, fall back to
            # blanking the placeholder so it doesn't carry stale status text.
            status_msg.content = ""
            await status_msg.update()
        await cl.Message(content=answer + badge).send()

    # ---- Hard timeout: cancel the entire turn if it overruns ----
    try:
        await asyncio.wait_for(_run_turn(), timeout=TURN_TIMEOUT_S)
    except asyncio.TimeoutError:
        status_msg.content = (
            f"⏱ **Hard timeout** — agent did not finish in {TURN_TIMEOUT_S:.0f} s.\n\n"
            "Likely causes: a stuck LLM call, slow Nebius response, or `summarize_category` "
            "looping. Try the same query again, simplify it, or restart Chainlit."
        )
        await status_msg.update()
    except Exception as exc:
        status_msg.content = f"❌ Error: `{type(exc).__name__}: {exc}`"
        await status_msg.update()


@cl.on_chat_end
async def on_chat_end() -> None:
    """Best-effort profile merge + session intelligence summary when the chat closes.
    Also closes the aiosqlite connection backing the AsyncSqliteSaver."""
    graph = cl.user_session.get("graph")
    user_id = cl.user_session.get("user_id")
    session_id = cl.user_session.get("session_id")
    checkpointer = cl.user_session.get("checkpointer")

    if graph and user_id:
        try:
            config = {"configurable": {"thread_id": session_id}}
            snapshot = await graph.aget_state(config)
            msgs = snapshot.values.get("messages", [])
            if msgs:
                # 1. Profile merge (sync LLM call — fine inside an async handler)
                profile = load_profile(user_id)
                new_profile, _ = merge_profile(profile, msgs)
                save_profile(new_profile)
                # 2. Beyond-rubric: session intelligence row
                meta, _ = summarize_session(user_id, session_id, msgs)
                save_session_metadata(meta)
        except Exception:
            # Silent — don't error out a closing chat.
            pass

    # Always try to close the aiosqlite connection, even if the above failed.
    try:
        conn = getattr(checkpointer, "conn", None)
        if conn is not None:
            await conn.close()
    except Exception:
        pass
