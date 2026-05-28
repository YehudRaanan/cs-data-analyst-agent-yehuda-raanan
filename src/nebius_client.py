"""Nebius Token Factory client. Ported from Ex1/dev/helpers.py and extended for LangChain."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.config import NEBIUS_BASE_URL, PRICING

load_dotenv()

NEBIUS_API_KEY = os.environ.get("NEBIUS_API_KEY", "")

# ---------------------------------------------------------------------------
# Raw OpenAI-compatible client (singleton) — used for non-LangGraph calls
# ---------------------------------------------------------------------------

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not NEBIUS_API_KEY:
            raise RuntimeError(
                "NEBIUS_API_KEY missing. Copy .env.example to .env and fill it in."
            )
        _client = OpenAI(base_url=NEBIUS_BASE_URL, api_key=NEBIUS_API_KEY)
    return _client


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    response_format: Any = None,
    **params: Any,
) -> dict[str, Any]:
    """Call Nebius via the OpenAI SDK. Returns text + token counts + latency.

    If `response_format` is a Pydantic model class, it is sent as a json_schema constraint.
    """
    client = _get_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {"model": model, "messages": messages, **params}

    if response_format is not None:
        schema = response_format.model_json_schema()
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": response_format.__name__, "schema": schema},
        }

    for attempt in range(2):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000
            break
        except Exception as e:
            if attempt == 0 and "timeout" in str(e).lower():
                continue
            raise

    return {
        "text": resp.choices[0].message.content,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens,
    }


# ---------------------------------------------------------------------------
# LangChain wrapper — used by LangGraph nodes (router, agent, summarizer)
# ---------------------------------------------------------------------------


def make_chat_model(model: str, temperature: float = 0.0, **kwargs: Any) -> ChatOpenAI:
    """Create a LangChain ChatOpenAI pointed at Nebius. Cached construction is fine — the
    client itself is created lazily inside ChatOpenAI."""
    if not NEBIUS_API_KEY:
        raise RuntimeError(
            "NEBIUS_API_KEY missing. Copy .env.example to .env and fill it in."
        )
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=NEBIUS_API_KEY,
        base_url=NEBIUS_BASE_URL,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


_warned_unknown_pricing: set[str] = set()


def compute_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    """Convert token counts to USD using PRICING (per 1M tokens).

    For unknown models (e.g. one-off benchmark candidates), returns 0.0 and prints a
    one-time warning rather than raising — keeps the benchmark harness from crashing on
    unfamiliar model IDs. Add the model to PRICING in src/config.py for accurate cost.
    """
    if model not in PRICING:
        if model not in _warned_unknown_pricing:
            import sys
            print(
                f"[warn] no pricing info for '{model}' — reporting cost=0.00. "
                "Add it to PRICING in src/config.py for accurate accounting.",
                file=sys.stderr,
            )
            _warned_unknown_pricing.add(model)
        return 0.0
    p = PRICING[model]
    return (
        (input_tokens / 1_000_000) * p["input_per_1m"]
        + (output_tokens / 1_000_000) * p["output_per_1m"]
    )
