"""LangGraph StateGraph wiring the data-analyst agent: router → ReAct loop → fallback.

Phase B uses in-memory checkpointing. Phase C swaps to SqliteSaver for cross-restart memory.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.budget import BudgetState, PressureLevel
from src.config import GENERATION_MODEL
from src.memory import format_profile_for_prompt, load_profile
from src.nebius_client import compute_cost, make_chat_model
from src.prompts import (
    AGENT_SYSTEM_PROMPT,
    GRACEFUL_FALLBACK_PROMPT,
    OOS_DECLINE_MESSAGE,
)
from src.router import classify
from src.tools import ALL_TOOLS, get_tools


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    route: str               # "structured" | "unstructured" | "out_of_scope"
    router_reasoning: str
    router_confidence: float
    budget: BudgetState
    user_id: str
    session_id: str


# ---------------------------------------------------------------------------
# Shared LLM (built once)
# ---------------------------------------------------------------------------

_LLM = make_chat_model(GENERATION_MODEL, temperature=0.0)


def _update_budget_from_llm_response(budget: BudgetState, response: AIMessage) -> None:
    """Read token usage off a LangChain response and accrue it onto the budget."""
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return
    in_t = usage.get("input_tokens", 0)
    out_t = usage.get("output_tokens", 0)
    cost = compute_cost(in_t, out_t, GENERATION_MODEL)
    budget.add_call(in_t, out_t, cost)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def start_turn(state: AgentState) -> dict:
    """Fresh BudgetState for every user turn (doesn't persist across turns)."""
    return {"budget": BudgetState()}


def router_node(state: AgentState) -> dict:
    """Classify the incoming query as structured / unstructured / out_of_scope."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {
            "route": "out_of_scope",
            "router_reasoning": "no user message found",
            "router_confidence": 1.0,
        }

    # Last few messages (excluding the new user msg) as follow-up context
    prior = list(state["messages"])
    if last_human in prior:
        prior.remove(last_human)
    context_msgs = prior[-6:]
    recent_context = "\n".join(
        f"{type(m).__name__}: {(m.content or '')[:200]}"
        for m in context_msgs
        if hasattr(m, "content") and m.content
    )

    decision, telemetry = classify(last_human.content, recent_context)

    budget = state.get("budget") or BudgetState()
    budget.add_call(
        telemetry["input_tokens"],
        telemetry["output_tokens"],
        telemetry["cost_usd"],
    )

    return {
        "route": decision.route,
        "router_reasoning": decision.reasoning,
        "router_confidence": decision.confidence,
        "budget": budget,
    }


def _build_system_prompt(user_id: str | None) -> str:
    """Compose the agent's system prompt, optionally appending the distilled user profile."""
    sys = AGENT_SYSTEM_PROMPT
    if user_id:
        profile = load_profile(user_id)
        profile_text = format_profile_for_prompt(profile)
        if profile_text:
            sys += (
                "\n\n-- Known about user (use to personalise; reference if asked "
                "'what do you remember about me') --\n"
                f"{profile_text}\n"
                "-- End of profile --"
            )
    return sys


def _agent_prep(state: AgentState):
    """Shared setup for both the sync and async agent-node implementations."""
    budget = state["budget"]
    exclude_expensive = budget.level in (
        PressureLevel.CONSERVATIVE,
        PressureLevel.EMERGENCY,
    )
    llm_with_tools = _LLM.bind_tools(get_tools(exclude_expensive=exclude_expensive))

    sys_content = _build_system_prompt(state.get("user_id"))
    msgs: list[BaseMessage] = [SystemMessage(content=sys_content)]
    hint = budget.hint_message()
    if hint:
        msgs.append(SystemMessage(content=hint))
    msgs.extend(state["messages"])
    return budget, llm_with_tools, msgs


def agent_node_sync(state: AgentState) -> dict:
    """Sync agent node — used by graph.invoke() / graph.stream() (CLI, eval)."""
    budget, llm_with_tools, msgs = _agent_prep(state)
    response = llm_with_tools.invoke(msgs)
    _update_budget_from_llm_response(budget, response)
    return {"messages": [response], "budget": budget}


async def agent_node_async(state: AgentState) -> dict:
    """Async agent node — used by graph.astream() (Chainlit). Native asyncio call
    keeps the event loop unblocked and avoids the threadpool deadlocks that caused
    the synthesis-step hang."""
    budget, llm_with_tools, msgs = _agent_prep(state)
    response = await llm_with_tools.ainvoke(msgs)
    _update_budget_from_llm_response(budget, response)
    return {"messages": [response], "budget": budget}


def oos_decliner_node(state: AgentState) -> dict:
    """Polite refusal for out-of-scope queries."""
    return {"messages": [AIMessage(content=OOS_DECLINE_MESSAGE)]}


def _looks_like_tool_json(text: str) -> bool:
    """Detect the Llama-3.3-70B failure mode where it emits its next intended tool call
    as TEXT JSON instead of using the structured tool_calls API. We catch this in the
    fallback path and replace it with a manual prose summary so the user never sees
    `{"name": "count_rows", ...}` as the final 'answer'."""
    s = (text or "").strip()
    if not s:
        return False
    if not (s.startswith("{") or s.startswith("[")):
        return False
    needles = ('"name"', '"parameters"', '"function"', '"tool_calls"', '"arguments"')
    return any(n in s for n in needles)


def _manual_partial_summary(messages: list[BaseMessage]) -> str:
    """Build a readable partial answer from accumulated ToolMessage results — used
    when the LLM degenerates and emits JSON instead of prose in the fallback path."""
    tool_results = [m for m in messages if isinstance(m, ToolMessage)]
    if not tool_results:
        return (
            "I reached my processing limit before any tool results came back. "
            "Please try a simpler query."
        )
    lines = ["I reached my processing limit before producing a clean final answer. "
             "Here is what I gathered before stopping:\n"]
    seen: set[tuple[str, str]] = set()
    for tm in tool_results:
        preview = (tm.content or "").strip().replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:220] + "…"
        key = (tm.name, preview)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- **{tm.name}** → {preview}")
    lines.append(
        "\n_Processing limit reached — try a more focused query "
        "(e.g. one category or one intent at a time)._"
    )
    return "\n".join(lines)


def _fallback_postprocess(state: AgentState, response: AIMessage, budget) -> dict:
    """Shared post-step for both sync/async fallback nodes: budget update + JSON intercept."""
    _update_budget_from_llm_response(budget, response)
    if _looks_like_tool_json(response.content or ""):
        response = AIMessage(content=_manual_partial_summary(state["messages"]))
    return {"messages": [response], "budget": budget}


def graceful_fallback_node_sync(state: AgentState) -> dict:
    """Sync graceful fallback — used by graph.invoke() / graph.stream()."""
    budget = state["budget"]
    msgs: list[BaseMessage] = [SystemMessage(content=GRACEFUL_FALLBACK_PROMPT)]
    msgs.extend(state["messages"])
    response = _LLM.invoke(msgs)
    return _fallback_postprocess(state, response, budget)


async def graceful_fallback_node_async(state: AgentState) -> dict:
    """Async graceful fallback — used by graph.astream() (Chainlit)."""
    budget = state["budget"]
    msgs: list[BaseMessage] = [SystemMessage(content=GRACEFUL_FALLBACK_PROMPT)]
    msgs.extend(state["messages"])
    response = await _LLM.ainvoke(msgs)
    return _fallback_postprocess(state, response, budget)


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------


def route_from_router(state: AgentState) -> Literal["agent", "oos_decliner"]:
    return "oos_decliner" if state.get("route") == "out_of_scope" else "agent"


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    """If the agent called tools, dispatch them; otherwise the answer is final."""
    last = state["messages"][-1]
    has_tool_calls = isinstance(last, AIMessage) and bool(getattr(last, "tool_calls", None))
    return "tools" if has_tool_calls else END


def route_after_tools(state: AgentState) -> Literal["agent", "graceful_fallback"]:
    """After tool execution, decide whether to loop back to the agent or bail to fallback."""
    budget = state["budget"]
    if (
        budget.iterations_used >= budget.max_iterations
        or budget.pressure >= 0.95
    ):
        return "graceful_fallback"
    return "agent"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph(checkpointer=None):
    """Compile the agent graph. `checkpointer` defaults to MemorySaver (in-memory).
    Phase C passes a SqliteSaver instead.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    builder = StateGraph(AgentState)

    builder.add_node("start_turn", start_turn)
    builder.add_node("router", router_node)
    # Dual sync+async registration so both graph.invoke() (CLI/eval) and graph.astream()
    # (Chainlit) pick the right path. The async path avoids threadpool deadlocks.
    builder.add_node(
        "agent",
        RunnableLambda(agent_node_sync, afunc=agent_node_async),
    )
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_node("oos_decliner", oos_decliner_node)
    builder.add_node(
        "graceful_fallback",
        RunnableLambda(graceful_fallback_node_sync, afunc=graceful_fallback_node_async),
    )

    builder.add_edge(START, "start_turn")
    builder.add_edge("start_turn", "router")
    builder.add_conditional_edges(
        "router",
        route_from_router,
        {"agent": "agent", "oos_decliner": "oos_decliner"},
    )
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", END: END},
    )
    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "graceful_fallback": "graceful_fallback"},
    )
    builder.add_edge("oos_decliner", END)
    builder.add_edge("graceful_fallback", END)

    return builder.compile(checkpointer=checkpointer)
