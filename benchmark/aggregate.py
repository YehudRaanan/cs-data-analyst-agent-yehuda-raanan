"""J3: Aggregate J1 (router_bench.json) + J2 (generation_bench.json) into a single
model_comparison.md report at the project root. Picks winners per role with rationale."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent.parent
RESULTS = _ROOT / "benchmark" / "results"
OUT = _ROOT / "model_comparison.md"


def _load(name: str) -> object:
    p = RESULTS / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def render_router_section(rows: list[dict]) -> str:
    if not rows:
        return "_Router benchmark results not found._"

    valid = [r for r in rows if "n" in r]
    if not valid:
        return "_Router benchmark produced no valid results._"

    # Best by accuracy, then by median latency.
    def key(r: dict):
        return (-r.get("n_pass", 0), r.get("median_latency_ms") or 99999)

    ranked = sorted(valid, key=key)
    winner = ranked[0]

    lines = [
        "## J1 — Router benchmark (10 routing-only queries)",
        "",
        "| Model | Accuracy | Median latency | Total cost (10 q) | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in valid:
        errors = sum(1 for row in r.get("rows", []) if row.get("actual") == "ERROR")
        notes = []
        if errors:
            notes.append(f"{errors} structured-output failure(s)")
        if r is winner:
            notes.append("**winner**")
        notes_str = "; ".join(notes) or "—"
        lines.append(
            f"| `{r['model']}` "
            f"| **{r['n_pass']}/{r['n']}** "
            f"| {r['median_latency_ms']:.0f} ms "
            f"| ${r['total_cost_usd']:.5f} "
            f"| {notes_str} |"
        )

    # Failure detail
    lines.append("")
    failed_rows: list[tuple[str, dict]] = []
    for r in valid:
        for row in r.get("rows", []):
            if not row.get("ok") and row.get("actual") != "ERROR":
                failed_rows.append((r["model"], row))
    if failed_rows:
        lines.append("**Routing misses**:")
        lines.append("")
        for model, row in failed_rows:
            lines.append(
                f"- `{model}` · query `{row['id']}` · expected "
                f"`{row['expected']}`, got `{row['actual']}` — *{row.get('reasoning', '')[:120]}*"
            )

    lines.append("")
    lines.append(
        f"**Pick**: `{winner['model']}` — {winner['n_pass']}/{winner['n']} accuracy, "
        f"{winner['median_latency_ms']:.0f} ms median, "
        f"${winner['total_cost_usd']:.5f} for 10 queries."
    )
    return "\n".join(lines)


def render_generation_section(rows: list[dict]) -> str:
    if not rows:
        return "_Generation benchmark results not found._"

    valid = [r for r in rows if "headlines" in r and r["headlines"]]
    if not valid:
        return "_Generation benchmark produced no parseable headlines. See raw JSON._"

    def head(r: dict, key: str) -> int:
        return r["headlines"].get(key, {}).get("got", 0)

    # Score = route_acc + tool_acc + answer_acc (each out of 31), with cost as tiebreaker.
    def key(r: dict):
        score = head(r, "route_accuracy") + head(r, "tool_accuracy") + head(r, "answer_pass")
        cost = r["headlines"].get("total_cost_usd", 99.0)
        return (-score, cost)

    ranked = sorted(valid, key=key)
    winner = ranked[0]

    lines = [
        "## J2 — Generation benchmark (full 31-query eval per candidate)",
        "",
        "Router held constant (Qwen3-30B-A3B-Instruct-2507). Only the generation / tool-use model varies.",
        "",
        "| Model | Route ✓ | Tools ✓ | Answer ✓ | Total cost | Wall-clock |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in valid:
        h = r["headlines"]
        cost = h.get("total_cost_usd", 0.0)
        ra = h.get("route_accuracy", {})
        ta = h.get("tool_accuracy", {})
        an = h.get("answer_pass", {})
        marker = " **(winner)**" if r is winner else ""
        lines.append(
            f"| `{r['model']}`{marker} "
            f"| {ra.get('got', '?')}/{ra.get('of', '?')} "
            f"| **{ta.get('got', '?')}/{ta.get('of', '?')}** "
            f"| {an.get('got', '?')}/{an.get('of', '?')} "
            f"| ${cost:.4f} "
            f"| {r.get('wall_s', 0):.0f} s |"
        )

    # OOS detail
    lines.append("")
    lines.append("**OOS guardrails (lower-is-better for false positives)**:")
    lines.append("")
    lines.append("| Model | OOS recall | OOS false positives |")
    lines.append("| :--- | :---: | :---: |")
    for r in valid:
        h = r["headlines"]
        recall = h.get("oos_recall", {})
        fp = h.get("oos_fp", {})
        lines.append(
            f"| `{r['model']}` "
            f"| {recall.get('got', '?')}/{recall.get('of', '?')} "
            f"| {fp.get('got', '?')}/{fp.get('of', '?')} |"
        )

    lines.append("")
    lines.append(
        f"**Pick**: `{winner['model']}` — best combined (route + tool + answer) score "
        f"across the 31-query suite."
    )
    return "\n".join(lines)


def main() -> int:
    router = _load("router_bench.json") or []
    gen = _load("generation_bench.json") or []

    out_lines = [
        "# Model Comparison — Customer Service Data Analyst Agent",
        "",
        "_Empirical comparison of Nebius Token Factory models for the two agent roles "
        "(router and generation). Re-running on 2026-05-28._",
        "",
        "## Methodology",
        "",
        "Two sub-benchmarks (much cheaper than a full N×M router-times-generation grid):",
        "",
        "- **J1 Router**: 10 routing-only queries covering all 3 route types (structured / "
        "unstructured / out-of-scope) plus noisy in-scope queries. Each candidate evaluated "
        "in-process via `classify(model=...)`.",
        "- **J2 Generation**: full 31-query eval suite (`evaluation/run_eval.py`) per generation "
        "candidate. Router held constant at the J1 default. Each candidate runs in a "
        "fresh subprocess with `EX3_GENERATION_MODEL` env override.",
        "",
        "Metrics captured per (model, task): route correctness, tool selection (rubric "
        "Tier 2 ≥ 28/30 target), answer-contains, latency, tokens, cost.",
        "",
        "Per-candidate detailed reports live in `benchmark/results/eval_<model_slug>.md`.",
        "",
        render_router_section(router if isinstance(router, list) else []),
        "",
        render_generation_section(gen if isinstance(gen, list) else []),
        "",
        "## Production choice",
        "",
        "_(Filled in by hand after reviewing the benchmark above — see README "
        "§Model choice for the final pick and rationale.)_",
        "",
    ]
    OUT.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
