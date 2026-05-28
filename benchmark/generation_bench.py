"""J2: Generation benchmark.

For each candidate generation model, spawn a subprocess that runs the full 31-query
eval (`evaluation/run_eval.py`) with EX3_GENERATION_MODEL set. The router is held
constant at the default (Qwen3-30B-A3B-Instruct-2507) so only the generation model
varies.

After each candidate finishes, capture the produced `evaluation_results.md` and the
per-query JSON results, then aggregate.

Writes results to `benchmark/results/generation_bench.json` and copies each candidate's
report to `benchmark/results/eval_<model_slug>.md`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

CANDIDATES = [
    "meta-llama/Llama-3.3-70B-Instruct",          # current
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai/gpt-oss-120b-fast",
]

OUT_PATH = _ROOT / "benchmark" / "results" / "generation_bench.json"
EVAL_RUN = _ROOT / "evaluation" / "run_eval.py"
EVAL_REPORT = _ROOT / "evaluation_results.md"


def slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", model).strip("_")


def parse_eval_report(md_text: str) -> dict:
    """Pull the headline counts out of evaluation_results.md."""
    out: dict = {}
    patterns = {
        "route_accuracy": r"Overall route accuracy.*?\*\*(\d+)\s*/\s*(\d+)\*\*",
        "tool_accuracy": r"Tool selection accuracy.*?\*\*(\d+)\s*/\s*(\d+)\*\*",
        "answer_pass": r"Answer contains expected facts.*?\*\*(\d+)\s*/\s*(\d+)\*\*",
        "oos_recall": r"OOS recall.*?\*\*(\d+)\s*/\s*(\d+)\*\*",
        "oos_fp": r"OOS false positives.*?\*\*(\d+)\s*/\s*(\d+)\*\*",
    }
    for key, pat in patterns.items():
        m = re.search(pat, md_text, re.DOTALL)
        if m:
            out[key] = {"got": int(m.group(1)), "of": int(m.group(2))}
    cost_m = re.search(r"Total \$.*?\*\*\$(\d+\.\d+)\*\*", md_text)
    if cost_m:
        out["total_cost_usd"] = float(cost_m.group(1))
    tok_m = re.search(r"Total tokens.*?\*\*([\d,]+)\*\*", md_text)
    if tok_m:
        out["total_tokens"] = int(tok_m.group(1).replace(",", ""))
    return out


def bench_one(model: str) -> dict:
    """Run the full eval with EX3_GENERATION_MODEL=model. Returns parsed result dict."""
    env = os.environ.copy()
    env["EX3_GENERATION_MODEL"] = model
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(_ROOT)

    print(f"  spawning eval subprocess (model={model})…")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(EVAL_RUN)],
        env=env,
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall = time.perf_counter() - t0
    print(f"  finished in {wall:.1f}s (exit {proc.returncode})")
    if proc.returncode != 0:
        print(f"  STDERR tail:\n{proc.stderr[-2000:]}")

    report_copy = _ROOT / "benchmark" / "results" / f"eval_{slug(model)}.md"
    if EVAL_REPORT.exists():
        shutil.copyfile(EVAL_REPORT, report_copy)
        report_md = EVAL_REPORT.read_text(encoding="utf-8")
        headlines = parse_eval_report(report_md)
    else:
        headlines = {}
        report_md = ""

    console_tail = "\n".join(proc.stdout.splitlines()[-12:])

    return {
        "model": model,
        "wall_s": round(wall, 1),
        "exit_code": proc.returncode,
        "report_path": str(report_copy.relative_to(_ROOT)) if EVAL_REPORT.exists() else None,
        "headlines": headlines,
        "console_tail": console_tail,
    }


def main() -> int:
    print(f"Generation benchmark: {len(CANDIDATES)} candidates x 31 queries each")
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

    print("\n=== Summary ===")
    for r in results:
        if "error" in r:
            print(f"  {r['model']:<60s}  ERROR")
            continue
        h = r.get("headlines", {})
        ra = h.get("route_accuracy", {})
        ta = h.get("tool_accuracy", {})
        an = h.get("answer_pass", {})
        cost = h.get("total_cost_usd", 0.0)
        print(
            f"  {r['model']:<60s}  "
            f"route={ra.get('got','?')}/{ra.get('of','?')}  "
            f"tools={ta.get('got','?')}/{ta.get('of','?')}  "
            f"ans={an.get('got','?')}/{an.get('of','?')}  "
            f"cost=${cost:.4f}  wall={r['wall_s']:.0f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
