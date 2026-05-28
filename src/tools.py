"""Pandas tools for the data-analyst agent. Each tool has an explicit Pydantic
input schema and an LLM-facing description in its docstring."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import (
    CATEGORIES,
    DATASET_CSV,
    GENERATION_MODEL,
    INTENT_TO_CATEGORY,
    INTENTS,
)

# ---------------------------------------------------------------------------
# Dataset (loaded once)
# ---------------------------------------------------------------------------

_df: pd.DataFrame | None = None


def _get_df() -> pd.DataFrame:
    global _df
    if _df is None:
        _df = pd.read_csv(DATASET_CSV)
    return _df


def _norm(s: str | None) -> str | None:
    """Normalise a user-supplied category/intent token to the canonical case."""
    if s is None:
        return None
    return s.strip()


def _validate_category(c: str | None) -> str | None:
    c = _norm(c)
    if c is None:
        return None
    if c.upper() in CATEGORIES:
        return c.upper()
    raise ValueError(
        f"Unknown category '{c}'. Valid: {CATEGORIES}"
    )


def _validate_intent(i: str | None) -> str | None:
    i = _norm(i)
    if i is None:
        return None
    if i.lower() in INTENTS:
        return i.lower()
    raise ValueError(
        f"Unknown intent '{i}'. Valid examples: {INTENTS[:5]}... (27 total)"
    )


_MAX_RESPONSE_PREVIEW = 280


def _row_to_example(row: pd.Series) -> dict:
    """Project a dataframe row to the LLM-facing dict (drop noisy `flags` col).

    The `response` field is truncated to ~280 chars to keep tool-result tokens bounded;
    full text is rarely needed at the agent layer (summarize_category does that internally).
    """
    resp = row["response"]
    if isinstance(resp, str) and len(resp) > _MAX_RESPONSE_PREVIEW:
        resp = resp[:_MAX_RESPONSE_PREVIEW].rstrip() + "..."
    return {
        "category": row["category"],
        "intent": row["intent"],
        "instruction": row["instruction"],
        "response": resp,
    }


# ---------------------------------------------------------------------------
# 1. list_categories
# ---------------------------------------------------------------------------


class ListCategoriesInput(BaseModel):
    """No arguments — returns the canonical list of 11 categories."""


@tool("list_categories", args_schema=ListCategoriesInput)
def list_categories() -> list[str]:
    """Return all 11 categories present in the customer-service dataset.

    Use this when the user asks what topics, categories, or domains the dataset covers,
    or when you need to validate that a user-mentioned category exists before filtering.
    """
    return CATEGORIES.copy()


# ---------------------------------------------------------------------------
# 2. list_intents
# ---------------------------------------------------------------------------


class ListIntentsInput(BaseModel):
    category: str | None = Field(
        default=None,
        description=(
            "Optional category filter (one of: ACCOUNT, CANCEL, CONTACT, DELIVERY, "
            "FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION). "
            "If omitted, returns all 27 intents."
        ),
    )


@tool("list_intents", args_schema=ListIntentsInput)
def list_intents(category: str | None = None) -> list[str]:
    """Return intents — all 27, or only those belonging to a specific category.

    Use this when the user asks what specific request types exist (e.g. 'what intents are
    in REFUND?'), or to enumerate valid values before filtering.
    """
    category = _validate_category(category)
    if category is None:
        return INTENTS.copy()
    return sorted(i for i, c in INTENT_TO_CATEGORY.items() if c == category)


# ---------------------------------------------------------------------------
# 3. count_rows
# ---------------------------------------------------------------------------


class CountRowsInput(BaseModel):
    category: str | None = Field(
        default=None,
        description="Optional category filter (one of the 11 canonical categories).",
    )
    intent: str | None = Field(
        default=None,
        description="Optional intent filter (one of the 27 canonical intents).",
    )


@tool("count_rows", args_schema=CountRowsInput)
def count_rows(category: str | None = None, intent: str | None = None) -> int:
    """Count rows in the dataset matching optional category and/or intent filters.

    Use this for 'how many X' questions — e.g. 'How many refund requests did we get?'
    maps to count_rows(intent='get_refund'). Returns 0 if no rows match.
    """
    df = _get_df()
    category = _validate_category(category)
    intent = _validate_intent(intent)
    mask = pd.Series(True, index=df.index)
    if category is not None:
        mask &= df["category"] == category
    if intent is not None:
        mask &= df["intent"] == intent
    return int(mask.sum())


# ---------------------------------------------------------------------------
# 4. get_intent_distribution
# ---------------------------------------------------------------------------


class GetIntentDistributionInput(BaseModel):
    category: str = Field(
        description="Category whose intent breakdown is requested (one of the 11 canonical categories)."
    )


@tool("get_intent_distribution", args_schema=GetIntentDistributionInput)
def get_intent_distribution(category: str) -> dict[str, int]:
    """Return the {intent: row_count} distribution for a single category.

    Use this when the user asks for the breakdown, distribution, or composition of a
    category — e.g. 'What is the distribution of intents in the ACCOUNT category?'.
    """
    df = _get_df()
    category = _validate_category(category)
    sub = df[df["category"] == category]
    return sub["intent"].value_counts().to_dict()


# ---------------------------------------------------------------------------
# 5. get_examples
# ---------------------------------------------------------------------------


class GetExamplesInput(BaseModel):
    category: str | None = Field(
        default=None,
        description="Optional category filter (one of the 11 canonical categories).",
    )
    intent: str | None = Field(
        default=None,
        description="Optional intent filter (one of the 27 canonical intents).",
    )
    n: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of example rows to return (1-20). Default 3.",
    )


@tool("get_examples", args_schema=GetExamplesInput)
def get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 3,
) -> list[dict]:
    """Return N sample rows (instruction + response + labels) matching optional filters.

    Use this when the user asks for examples, samples, instances, or wants to see actual
    data — e.g. 'Show me 3 examples from the SHIPPING category'. Each row contains
    category, intent, instruction (user query), and response (agent reply).
    """
    df = _get_df()
    category = _validate_category(category)
    intent = _validate_intent(intent)
    mask = pd.Series(True, index=df.index)
    if category is not None:
        mask &= df["category"] == category
    if intent is not None:
        mask &= df["intent"] == intent
    sub = df[mask]
    if len(sub) == 0:
        return []
    take = min(n, len(sub))
    sampled = sub.sample(n=take, random_state=None)
    return [_row_to_example(row) for _, row in sampled.iterrows()]


# ---------------------------------------------------------------------------
# 6. search_text
# ---------------------------------------------------------------------------


class SearchTextInput(BaseModel):
    keyword: str = Field(
        description="Substring (case-insensitive) to search for in the chosen text field.",
    )
    field: Literal["instruction", "response"] = Field(
        default="instruction",
        description=(
            "Which text column to search: 'instruction' (user queries) or 'response' "
            "(agent replies). Default 'instruction'."
        ),
    )
    n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Max matches to return (1-20). Default 5.",
    )


@tool("search_text", args_schema=SearchTextInput)
def search_text(
    keyword: str,
    field: Literal["instruction", "response"] = "instruction",
    n: int = 5,
) -> list[dict]:
    """Substring-search the instruction or response text column for matches.

    Use for colloquial or paraphrased queries that don't map cleanly to a category/intent —
    e.g. 'people wanting their money back' → search_text(keyword='money back'). Returns
    up to N matching rows (full row dicts, same fields as get_examples).
    """
    df = _get_df()
    kw = keyword.strip()
    if not kw:
        return []
    mask = df[field].str.contains(kw, case=False, na=False, regex=False)
    matches = df[mask]
    if len(matches) == 0:
        return []
    take = min(n, len(matches))
    return [_row_to_example(row) for _, row in matches.head(take).iterrows()]


# ---------------------------------------------------------------------------
# 7. summarize_category (expensive — uses LLM)
# ---------------------------------------------------------------------------


class SummarizeCategoryInput(BaseModel):
    category: str = Field(
        description="Category to summarize (one of the 11 canonical categories)."
    )
    sample_n: int = Field(
        default=20,
        ge=5,
        le=50,
        description="How many rows to sample as context for the summary (5-50). Default 20.",
    )


@tool("summarize_category", args_schema=SummarizeCategoryInput)
def summarize_category(category: str, sample_n: int = 20) -> str:
    """Generate a natural-language summary of a category by sampling rows and summarising them.

    Use this only for open-ended summarisation requests like 'Summarize the FEEDBACK category'
    or 'How do agents typically respond to cancellation requests?'. This is an EXPENSIVE tool
    (makes an LLM call inside) — prefer get_examples + your own summary for short queries.
    """
    # Import here to avoid circular dependency at module load.
    from src.nebius_client import call_llm

    df = _get_df()
    category = _validate_category(category)
    sub = df[df["category"] == category]
    if len(sub) == 0:
        return f"No rows found for category '{category}'."
    take = min(sample_n, len(sub))
    sampled = sub.sample(n=take, random_state=None)

    rows_text = "\n\n".join(
        f"[{row['intent']}] User: {row['instruction']}\nAgent: {row['response']}"
        for _, row in sampled.iterrows()
    )
    system = (
        "You are a customer-service analyst. Summarise patterns in a sample of "
        "user-instruction / agent-response pairs. Be concise (under 150 words). Use "
        "only what you see in the sample; do not invent statistics."
    )
    user = (
        f"-- Sample (n={take}) from category '{category}' --\n"
        f"{rows_text}\n"
        f"-- End of Sample --\n\n"
        f"Summarise the common user intents, typical agent response style, and any "
        f"notable patterns. Plain prose, no bullet points needed.\n\nSummary:"
    )
    r = call_llm(system, user, GENERATION_MODEL, max_tokens=300, temperature=0.2)
    return r["text"]


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    list_categories,
    list_intents,
    count_rows,
    get_intent_distribution,
    get_examples,
    search_text,
    summarize_category,
]

# Tools considered "expensive" — filtered out under CONSERVATIVE budget pressure.
EXPENSIVE_TOOLS = {"summarize_category"}


def get_tools(exclude_expensive: bool = False):
    """Return the tool list to bind to the LLM. Phase D's budget guard sets exclude_expensive=True."""
    if not exclude_expensive:
        return ALL_TOOLS
    return [t for t in ALL_TOOLS if t.name not in EXPENSIVE_TOOLS]
