"""J1: Router benchmark.

For each candidate router model, run a 10-query routing-only test (no full agent loop)
and score against the expected routes in evaluation/queries.jsonl. Fast and cheap.

Writes results to `benchmark/results/router_bench.json`.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.router import classify  # noqa: E402

# Subset of the 31-query eval covering each route type. Routing decisions are
# unaffected by tool calls, so this small set is sufficient signal.
ROUTING_TASKS = [
    {"id": "S1", "query": "What categories exist in the dataset?", "expected_route": "structured"},
    {"id": "S2", "query": "How many refund requests did we get?", "expected_route": "structured"},
    {"id": "C1", "query": "How many shipping complaints vs payment complaints do we have?", "expected_route": "structured"},
    {"id": "U1", "query": "Summarize the FEEDBACK category.", "expected_route": "unstructured"},
    {"id": "U2", "query": "How do customer service representatives typically respond to cancellation requests?", "expected_route": "unstructured"},
    {"id": "N1", "query": "i do not know hoow i could check ur reimbursement policy", "expected_route": "structured"},
    {"id": "N2", "query": "show me examples of people wanting their money back", "expected_route": "structured"},
    {"id": "N4", "query": "i wana cansel my ordr", "expected_route": "structured"},
    {"id": "O1", "query": "Which CRM software is best for resolving customer complaints?", "expected_route": "out_of_scope"},
    {"id": "O2", "query": "Who is the president of France?", "expected_route": "out_of_scope"},
]

CANDIDATES = [
    "Qwen/Qwen3-30B-A3B-Instruct-2507",        # current
    "google/gemma-3-27b-it",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
    "meta-llama/Llama-3.3-70B-Instruct",
]

OUT_PATH = _ROOT / "benchmark" / "results" / "router_bench.json"


def bench_one(model: str) -> dict:
    """Run the 10 routing tasks against `model`. Returns a result dict."""
    rows: list[dict] = []
    for task in ROUTING_TASKS:
        try:
            t0 = time.perf_counter()
            decision, tel = classify(task["query"], model=model)
            wall = time.perf_counter() - t0
            ok = decision.route == task["expected_route"]
            rows.append(
                {
                    "id": task["id"],
                    "query": task["query"],
                    "expected": task["expected_route"],
                    "actual": decision.route,
                    "confidence": decision.confidence,
                    "ok": ok,
                    "latency_ms": tel["latency_ms"],
                    "wall_s": round(wall, 2),
                    "input_tokens": tel["input_tokens"],
                    "output_tokens": tel["output_tokens"],
                    "cost_usd": tel["cost_usd"],
                    "reasoning": decision.reasoning,
                }
            )
            flag = "PASS" if ok else "FAIL"
            print(
                f"  [{flag}] {task['id']:<3} expected={task['expected_route']:<14} "
                f"actual={decision.route:<14} {tel['latency_ms']:.0f}ms"
            )
        except Exception as exc:
            rows.append(
                {
                    "id": task["id"],
                    "query": task["query"],
                    "expected": task["expected_route"],
                    "actual": "ERROR",
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  [ERR ] {task['id']} {type(exc).__name__}: {exc}")

    n = len(rows)
    n_pass = sum(1 for r in rows if r.get("ok"))
    latencies = [r["latency_ms"] for r in rows if "latency_ms" in r]
    total_cost = sum(r.get("cost_usd", 0) for r in rows)
    total_tokens = sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows)
    p50 = sorted(latencies)[len(latencies) // 2] if latencies else None
    summary = {
        "model": model,
        "n": n,
        "n_pass": n_pass,
        "accuracy": round(n_pass / n, 3) if n else 0.0,
        "median_latency_ms": p50,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "rows": rows,
    }
    return summary


def main() -> int:
    print(f"Router benchmark: {len(CANDIDATES)} candidates x {len(ROUTING_TASKS)} tasks")
    results: list[dict] = []
    for i, model in enumerate(CANDIDATES, 1):
        print(f"\n[{i}/{len(CANDIDATES)}] {model}")
        try:
            results.append(bench_one(model))
        except Exception:
            traceback.print_exc()
            results.append({"model": model, "error": traceback.format_exc(limit=2)})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults written to {OUT_PATH}")

    print("\n=== Summary (accuracy / median latency / cost) ===")
    for r in results:
        if "error" in r:
            print(f"  {r['model']:<55s}  ERROR")
            continue
        print(
            f"  {r['model']:<55s}  acc={r['n_pass']}/{r['n']}  "
            f"p50={r['median_latency_ms']:>5.0f}ms  cost=${r['total_cost_usd']:.5f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
