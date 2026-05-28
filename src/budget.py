"""Budget-aware adaptive agent state. Tracks iterations, tokens, cost, and wall-clock,
exposes a `pressure` property in [0, 1+], and a `PressureLevel` enum used by the agent
to degrade gracefully under load. See project_requirements.md §6."""

from __future__ import annotations

import time
from enum import Enum

from pydantic import BaseModel, Field

from src.config import (
    MAX_COST_USD_PER_TURN,
    MAX_ITERATIONS,
    MAX_LATENCY_S_PER_TURN,
    MAX_TOKENS_PER_TURN,
)


class PressureLevel(str, Enum):
    NORMAL = "NORMAL"          # 🟢  < 0.6
    CAUTIOUS = "CAUTIOUS"      # 🟡  0.6 – 0.8
    CONSERVATIVE = "CONSERVATIVE"  # 🟠  0.8 – 0.95
    EMERGENCY = "EMERGENCY"    # 🔴  ≥ 0.95


_BADGE = {
    PressureLevel.NORMAL: "🟢",
    PressureLevel.CAUTIOUS: "🟡",
    PressureLevel.CONSERVATIVE: "🟠",
    PressureLevel.EMERGENCY: "🔴",
}


class BudgetState(BaseModel):
    """Per-turn budget tracker. Reset at the start of each user turn."""

    iterations_used: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    started_at: float = Field(default_factory=time.monotonic)

    max_iterations: int = MAX_ITERATIONS
    max_tokens: int = MAX_TOKENS_PER_TURN
    max_cost_usd: float = MAX_COST_USD_PER_TURN
    max_latency_s: float = MAX_LATENCY_S_PER_TURN

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def pressure(self) -> float:
        """Worst-case utilisation across all four dimensions; can exceed 1.0 in EMERGENCY."""
        return max(
            self.iterations_used / self.max_iterations,
            self.tokens_used / self.max_tokens,
            self.cost_usd / self.max_cost_usd,
            self.elapsed_s / self.max_latency_s,
        )

    @property
    def level(self) -> PressureLevel:
        p = self.pressure
        if p < 0.6:
            return PressureLevel.NORMAL
        if p < 0.8:
            return PressureLevel.CAUTIOUS
        if p < 0.95:
            return PressureLevel.CONSERVATIVE
        return PressureLevel.EMERGENCY

    @property
    def badge(self) -> str:
        return _BADGE[self.level]

    def add_call(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        """Record one LLM call's usage."""
        self.tokens_used += input_tokens + output_tokens
        self.cost_usd += cost_usd
        self.iterations_used += 1

    def hint_message(self) -> str | None:
        """System hint to prepend to the next LLM call. None at NORMAL pressure."""
        pct = int(self.pressure * 100)
        iters_left = max(0, self.max_iterations - self.iterations_used)
        common = f"⚠️ BUDGET: {pct}% used · {iters_left} iteration(s) left · ${self.cost_usd:.5f}/${self.max_cost_usd:.3f}."
        if self.level == PressureLevel.CAUTIOUS:
            return common + " Prefer one direct tool call; avoid exploratory calls."
        if self.level == PressureLevel.CONSERVATIVE:
            return common + " Answer from data already gathered if possible; avoid new tool calls. Expensive tools (summarize_category) are disabled."
        if self.level == PressureLevel.EMERGENCY:
            return common + " Stop calling tools. Produce a best-effort partial answer from what you have."
        return None

    def reset(self) -> None:
        """Reset for a new user turn."""
        self.iterations_used = 0
        self.tokens_used = 0
        self.cost_usd = 0.0
        self.started_at = time.monotonic()
