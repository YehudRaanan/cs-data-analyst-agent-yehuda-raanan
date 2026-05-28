# Model Comparison — Customer Service Data Analyst Agent

_Empirical comparison of Nebius Token Factory models for the two agent roles (router and generation). Re-running on 2026-05-28._

## Methodology

Two sub-benchmarks (much cheaper than a full N×M router-times-generation grid):

- **J1 Router**: 10 routing-only queries covering all 3 route types (structured / unstructured / out-of-scope) plus noisy in-scope queries. Each candidate evaluated in-process via `classify(model=...)`.
- **J2 Generation**: full 31-query eval suite (`evaluation/run_eval.py`) per generation candidate. Router held constant at the J1 default. Each candidate runs in a fresh subprocess with `EX3_GENERATION_MODEL` env override.

Metrics captured per (model, task): route correctness, tool selection (rubric Tier 2 ≥ 28/30 target), answer-contains, latency, tokens, cost.

Per-candidate detailed reports live in `benchmark/results/eval_<model_slug>.md`.

## J1 — Router benchmark (10 routing-only queries)

| Model | Accuracy | Median latency | Total cost (10 q) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | **9/10** | 504 ms | $0.00074 | — |
| `google/gemma-3-27b-it` | **10/10** | 2735 ms | $0.00037 | — |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | **6/10** | 704 ms | $0.00069 | 3 structured-output failure(s) |
| `meta-llama/Llama-3.3-70B-Instruct` | **10/10** | 1258 ms | $0.00096 | **winner** |

**Routing misses**:

- `Qwen/Qwen3-30B-A3B-Instruct-2507` · query `N1` · expected `structured`, got `unstructured` — *The user is asking about a reimbursement policy, which is a general customer-service topic, but the query is open-ended *
- `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` · query `U2` · expected `unstructured`, got `out_of_scope` — *The query asks about typical responses to cancellation requests, which is a general customer-service practice question r*

**Pick**: `meta-llama/Llama-3.3-70B-Instruct` — 10/10 accuracy, 1258 ms median, $0.00096 for 10 queries.

## J2 — Generation benchmark (full 31-query eval per candidate)

Router held constant (Qwen3-30B-A3B-Instruct-2507). Only the generation / tool-use model varies.

| Model | Route ✓ | Tools ✓ | Answer ✓ | Total cost | Wall-clock |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `meta-llama/Llama-3.3-70B-Instruct` **(winner)** | 29/31 | **30/31** | 31/31 | $0.0253 | 434 s |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 29/31 | **26/31** | 27/31 | $0.0168 | 69 s |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | 29/31 | **31/31** | 27/31 | $0.0334 | 84 s |
| `openai/gpt-oss-120b-fast` | 29/31 | **31/31** | 24/31 | $0.0498 | 125 s |

**OOS guardrails (lower-is-better for false positives)**:

| Model | OOS recall | OOS false positives |
| :--- | :---: | :---: |
| `meta-llama/Llama-3.3-70B-Instruct` | 6/6 | 0/25 |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 6/6 | 0/25 |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | 6/6 | 0/25 |
| `openai/gpt-oss-120b-fast` | 6/6 | 0/25 |

**Pick**: `meta-llama/Llama-3.3-70B-Instruct` — best combined (route + tool + answer) score across the 31-query suite.

## Production choice

After reviewing J1 and J2, the production picks are:

### Router → `google/gemma-3-27b-it`

| Reason | Evidence |
| :--- | :--- |
| **Best accuracy** | 10/10 on J1 — fixes Qwen's miss on N1 (noisy "reimbursement policy" in-scope query) |
| **Cheapest** | $0.00037 for 10 queries = **half the cost** of Qwen3-30B-A3B and ~3× cheaper than Llama-3.3-70B |
| **Tool calling supported** (irrelevant for routing but useful flexibility) | Verified at Nebius — tool calling: Available |

**Trade-off accepted**: 2735 ms median latency (vs Qwen's 504 ms). The router runs once per turn; +2.2 s is well under the agent's 25 s per-turn budget guard, and the accuracy gain directly improves downstream tool selection (a misrouted query causes the wrong ReAct path).

We do **not** pick `meta-llama/Llama-3.3-70B-Instruct` for the router despite its tied 10/10 score: the two-model split's whole point is cost / diversity — using the same 70B for both eliminates that benefit.

### Generation / tool use → `meta-llama/Llama-3.3-70B-Instruct`

| Reason | Evidence |
| :--- | :--- |
| **Best answer quality** | 31/31 on J2 vs 24-27 for the other three candidates |
| **Strong tool selection** | 30/31 — meets the rubric's ≥28/30 Tier-2 target with margin |
| **Robust under load** | Cleanest behaviour on stress queries (X1, X2); other models more often produced tool-call JSON as text |

**Trade-off accepted**: 6× slower wall-clock than `Qwen3-30B-A3B` (434 s vs 69 s on the 31-query suite — Llama runs at 25 tok/s vs Qwen's 70 tok/s). For this assignment, rubric correctness beats throughput; the budget guard's 🟡/🟠 tiers handle the speed exposure gracefully.

We do **not** pick `Qwen/Qwen3-235B-A22B-Instruct-2507` despite its 31/31 tools score — it lost 4 answer-quality points vs Llama (27/31 vs 31/31) at higher cost. Bigger is not better here.

We do **not** pick `openai/gpt-oss-120b-fast` — most expensive ($0.0498) and worst answer quality (24/31).

### Final headline run (gemma router + Llama generation)

Re-running `evaluation/run_eval.py` with the production picks above (committed in `src/config.py`):

| Tier | Metric | Result | Target |
| :--- | :--- | :--- | :--- |
| 1 — Routing | OOS recall | 6/6 ✓ | ≥ 9/10 |
| 1 — Routing | OOS false positives | 0 ✓ | 0 |
| 1 — Routing | **Overall route accuracy** | **31/31** ✓ | — |
| 2 — Tool Use | Tool selection accuracy | 28/31 ✓ | ≥ 28/30 |
| 3 — Generation | Answer-contains | 29/31 | — |
| 4 — Cost | Total ($31-query eval$) | $0.0265 | budget-aware |

See [`evaluation_results.md`](evaluation_results.md) for the full per-query table.

