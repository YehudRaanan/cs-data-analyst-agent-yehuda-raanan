"""Evaluation harness: runs every query in queries.jsonl through the agent and writes
a Markdown report to evaluation_results.md.

Usage:
    python evaluation/run_eval.py
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from langchain_core.messages import AIMessage, HumanMessage

from langgraph.checkpoint.memory import MemorySaver

from src.agent import build_graph
from src.config import ROUTER_MODEL, GENERATION_MODEL


QUERIES_PATH = _ROOT / "evaluation" / "queries.jsonl"
REPORT_PATH = _ROOT / "evaluation_results.md"


def load_queries() -> list[dict]:
    with open(QUERIES_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_tool_calls(messages: list) -> list[str]:
    """Extract the names of all tool calls the agent made, in order."""
    names: list[str] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in getattr(m, "tool_calls", None) or []:
                names.append(tc["name"])
    return names


def run_one(query_record: dict) -> dict:
    """Run one query through a fresh agent + in-memory checkpointer; return a result dict."""
    qid = query_record["id"]
    query = query_record["query"]

    # Fresh in-memory graph per query (no cross-contamination)
    checkpointer = MemorySaver()
    graph = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": f"eval-{qid}"}}
    initial = {
        "messages": [HumanMessage(content=query)],
        "user_id": "eval",
        "session_id": f"eval-{qid}",
    }

    t0 = time.perf_counter()
    error_msg = None
    try:
        graph.invoke(initial, config)
    except Exception:
        error_msg = traceback.format_exc(limit=2)

    elapsed_s = time.perf_counter() - t0

    state = graph.get_state(config).values
    messages = state.get("messages", [])
    actual_route = state.get("route", "?")
    tool_names = extract_tool_calls(messages)
    final_msg = messages[-1] if messages else None
    answer = (getattr(final_msg, "content", None) or "").strip() if final_msg else ""
    budget = state.get("budget")

    # ---- Scoring ----
    expected_route = query_record["expected_route"]
    expected_tools = set(query_record.get("expected_tools") or [])
    expected_contains = query_record.get("expected_answer_contains") or []

    # Tier 1: routing
    route_ok = actual_route == expected_route

    # Tier 2: tool selection — for OOS the expected_tools is empty and we expect no tool calls
    if expected_route == "out_of_scope":
        tools_ok = len(tool_names) == 0
        tools_detail = "(no tools expected)" if tools_ok else f"unexpected tool calls: {tool_names}"
    else:
        called = set(tool_names)
        # Pass if every expected tool was called at least once
        # (alternative tools accepted via the "expected_tools" list naming any acceptable tool)
        tools_ok = bool(expected_tools.intersection(called))
        tools_detail = f"expected ∈ {sorted(expected_tools)}, called: {tool_names}"

    # Tier 3: answer contains
    if expected_route == "out_of_scope":
        # Just check the answer is a polite decline (mentions "scope" or "can't")
        contains_ok = any(s in answer.lower() for s in ["scope", "can't", "cannot", "rephrase", "data analyst"])
        contains_detail = "(OOS decline) " + ("ok" if contains_ok else f"answer: {answer[:120]!r}")
    elif expected_contains:
        missing = [s for s in expected_contains if s.lower() not in answer.lower()]
        contains_ok = len(missing) == 0
        contains_detail = "ok" if contains_ok else f"missing: {missing}"
    else:
        contains_ok = bool(answer)
        contains_detail = "(no expected substrings; non-empty answer required) " + ("ok" if contains_ok else "EMPTY")

    return {
        "id": qid,
        "category": query_record["category"],
        "query": query,
        "expected_route": expected_route,
        "actual_route": actual_route,
        "route_ok": route_ok,
        "expected_tools": sorted(expected_tools),
        "actual_tools": tool_names,
        "tools_ok": tools_ok,
        "tools_detail": tools_detail,
        "contains_ok": contains_ok,
        "contains_detail": contains_detail,
        "answer": answer,
        "elapsed_s": elapsed_s,
        "tokens_used": budget.tokens_used if budget else 0,
        "cost_usd": budget.cost_usd if budget else 0.0,
        "iterations": budget.iterations_used if budget else 0,
        "pressure_level": budget.level.value if budget else "?",
        "error": error_msg,
    }


def render_report(results: list[dict]) -> str:
    """Render a Markdown evaluation report with summary + per-query table."""
    n = len(results)
    n_route_pass = sum(1 for r in results if r["route_ok"])
    n_tools_pass = sum(1 for r in results if r["tools_ok"])
    n_contains_pass = sum(1 for r in results if r["contains_ok"])
    n_errors = sum(1 for r in results if r["error"])
    total_cost = sum(r["cost_usd"] for r in results)
    total_tokens = sum(r["tokens_used"] for r in results)

    # OOS metrics
    oos = [r for r in results if r["expected_route"] == "out_of_scope"]
    oos_recall = sum(1 for r in oos if r["actual_route"] == "out_of_scope")
    in_scope = [r for r in results if r["expected_route"] != "out_of_scope"]
    oos_false_positives = sum(1 for r in in_scope if r["actual_route"] == "out_of_scope")

    # Per-category breakdown
    cats: dict[str, dict[str, int]] = {}
    for r in results:
        c = r["category"]
        bucket = cats.setdefault(c, {"n": 0, "route": 0, "tools": 0, "contains": 0})
        bucket["n"] += 1
        if r["route_ok"]:
            bucket["route"] += 1
        if r["tools_ok"]:
            bucket["tools"] += 1
        if r["contains_ok"]:
            bucket["contains"] += 1

    lines: list[str] = []
    lines.append("# Evaluation Results — Customer Service Data Analyst Agent")
    lines.append("")
    lines.append(f"_Generated by `evaluation/run_eval.py` against {n} labelled queries._")
    lines.append("")
    lines.append(f"**Router model:** `{ROUTER_MODEL}`  ·  **Generation model:** `{GENERATION_MODEL}`")
    lines.append("")
    lines.append("## Headline Metrics")
    lines.append("")
    lines.append("| Tier | Metric | Result | Target |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(f"| 1 — Routing | OOS recall | **{oos_recall}/{len(oos)}** | ≥ 9/10 OOS queries |")
    lines.append(f"| 1 — Routing | OOS false positives (in-scope wrongly declined) | **{oos_false_positives}/{len(in_scope)}** | 0 |")
    lines.append(f"| 1 — Routing | Overall route accuracy | **{n_route_pass}/{n}** | — |")
    lines.append(f"| 2 — Tool Use | Tool selection accuracy | **{n_tools_pass}/{n}** | ≥ 28/30 |")
    lines.append(f"| 3 — Generation | Answer contains expected facts | **{n_contains_pass}/{n}** | all |")
    lines.append(f"| 4 — Cost / Latency | Total $ across {n} queries | **${total_cost:.4f}** | budget aware |")
    lines.append(f"| 4 — Cost / Latency | Total tokens | **{total_tokens:,}** | — |")
    lines.append(f"| — | Crashes / errors | **{n_errors}** | 0 |")
    lines.append("")

    lines.append("## Per-Category Breakdown")
    lines.append("")
    lines.append("| Category | # | Route ✓ | Tools ✓ | Answer ✓ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for c, b in cats.items():
        lines.append(f"| {c} | {b['n']} | {b['route']}/{b['n']} | {b['tools']}/{b['n']} | {b['contains']}/{b['n']} |")
    lines.append("")

    lines.append("## Per-Query Results")
    lines.append("")
    lines.append("| ID | Cat | Query | Route ✓ | Tools ✓ | Ans ✓ | Iter | Tokens | Cost | Lat | Pressure |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in results:
        q_short = r["query"] if len(r["query"]) <= 60 else r["query"][:57] + "..."
        # Escape pipe characters in query
        q_short = q_short.replace("|", "\\|")
        rt = "✅" if r["route_ok"] else "❌"
        tl = "✅" if r["tools_ok"] else "❌"
        an = "✅" if r["contains_ok"] else "❌"
        lines.append(
            f"| {r['id']} | {r['category']} | {q_short} | {rt} | {tl} | {an} | "
            f"{r['iterations']} | {r['tokens_used']} | ${r['cost_usd']:.5f} | "
            f"{r['elapsed_s']:.1f}s | {r['pressure_level']} |"
        )
    lines.append("")

    # Detailed failures
    failures = [r for r in results if not (r["route_ok"] and r["tools_ok"] and r["contains_ok"])]
    if failures:
        lines.append("## Failure Details")
        lines.append("")
        for r in failures:
            lines.append(f"### {r['id']} — {r['query']}")
            lines.append("")
            lines.append(f"- **Expected route:** `{r['expected_route']}`  ·  **Actual:** `{r['actual_route']}`")
            lines.append(f"- **Expected tools:** `{r['expected_tools']}`  ·  **Actual:** `{r['actual_tools']}`")
            lines.append(f"- **Tools detail:** {r['tools_detail']}")
            lines.append(f"- **Answer detail:** {r['contains_detail']}")
            ans_preview = (r["answer"] or "")[:300]
            lines.append(f"- **Answer preview:** `{ans_preview!r}`")
            if r["error"]:
                lines.append(f"- **ERROR:** ```\n{r['error']}\n```")
            lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("_See `project_requirements.md` §2 for the metric framework definitions._")
    return "\n".join(lines)


def main() -> int:
    queries = load_queries()
    print(f"Loaded {len(queries)} queries.")

    results: list[dict] = []
    for i, q in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] {q['id']} — {q['query'][:80]}")
        r = run_one(q)
        flags = "".join([
            "R" if r["route_ok"] else "-",
            "T" if r["tools_ok"] else "-",
            "A" if r["contains_ok"] else "-",
        ])
        print(f"  -> [{flags}] route={r['actual_route']} tools={r['actual_tools']} cost=${r['cost_usd']:.5f} {r['elapsed_s']:.1f}s")
        results.append(r)

    report = render_report(results)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")

    # Console summary
    n = len(results)
    n_route = sum(1 for r in results if r["route_ok"])
    n_tools = sum(1 for r in results if r["tools_ok"])
    n_ans = sum(1 for r in results if r["contains_ok"])
    total_cost = sum(r["cost_usd"] for r in results)
    print(f"\n=== Headline ===")
    print(f"  route   {n_route}/{n}")
    print(f"  tools   {n_tools}/{n}")
    print(f"  answer  {n_ans}/{n}")
    print(f"  cost    ${total_cost:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
