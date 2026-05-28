"""Router node — dedicated LLM call that classifies an incoming query as
structured / unstructured / out_of_scope. Rubric: 15 pts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.config import ROUTER_MODEL
from src.nebius_client import call_llm, compute_cost
from src.prompts import ROUTER_SYSTEM_PROMPT


class RouteDecision(BaseModel):
    """Structured output schema for the router node."""

    route: Literal["structured", "unstructured", "out_of_scope"] = Field(
        description="Routing decision."
    )
    reasoning: str = Field(
        description="One-sentence rationale for the decision (used for CLI logging)."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in [0, 1].",
    )


def classify(
    user_query: str,
    recent_context: str = "",
    model: str | None = None,
) -> tuple[RouteDecision, dict]:
    """Run the router LLM. Returns (decision, telemetry).

    `model` overrides the default ROUTER_MODEL (used by the benchmark harness to
    A/B-test alternative routers without re-importing the agent).
    `telemetry` carries input_tokens, output_tokens, cost_usd, latency_ms so the agent
    state's budget can be updated.
    """
    model = model or ROUTER_MODEL
    user_prompt = user_query
    if recent_context:
        user_prompt = (
            f"-- Recent conversation context (for follow-up resolution) --\n"
            f"{recent_context}\n"
            f"-- End of context --\n\n"
            f"Latest user message to classify: {user_query}"
        )

    r = call_llm(
        ROUTER_SYSTEM_PROMPT,
        user_prompt,
        model,
        response_format=RouteDecision,
        temperature=0.0,
        max_tokens=200,
    )
    decision = RouteDecision.model_validate_json(r["text"])
    telemetry = {
        "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"],
        "cost_usd": compute_cost(r["input_tokens"], r["output_tokens"], model),
        "latency_ms": r["latency_ms"],
    }
    return decision, telemetry
