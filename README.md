# Customer Service Data Analyst Agent — Ex3

> Author: **Yehuda Raanan** (solo submission) · Course: *From AI Model to AI Product* · Due 2026-05-29

A LangGraph ReAct agent that answers questions about the **Bitext Customer Service** dataset (26 872 rows · 11 categories · 27 intents). Includes a CLI, a Chainlit chat UI, and a FastMCP server. Memory across restarts via `SqliteSaver`; distilled user profile + a beyond-rubric **session intelligence layer** with sentiment & out-of-scope-interest mining.

> ⚠️ **Bonus-A note**: the assignment specifies a *Streamlit* chat app for Bonus A (+10 pts). We deliberately chose **Chainlit** instead because it has native LangGraph integration, live reasoning-step rendering, and a much better default UX for agents. We accept the risk that the Bonus-A points may not apply.

---

## 1 · Setup (≤ 5 minutes)

```bash
git clone <repo-url>
cd <repo-folder>

# Create a virtualenv (any tool works — uv shown for speed)
python -m venv .venv
.venv\Scripts\activate                   # Windows
# source .venv/bin/activate              # macOS/Linux

pip install -r requirements.txt

# Configure your Nebius API key
copy .env.example .env                   # Windows
# cp .env.example .env                   # macOS/Linux
# Edit .env and set NEBIUS_API_KEY=...
```

The dataset (`data/customer_service_data.csv`, ~19 MB) is already in the repo. No download needed.

---

## 2 · Running the agent

### CLI (interactive)

```bash
python main.py                                  # both --user and --session default
python main.py --user alice --session morning   # full form, resumes prior conversation
python main.py --user alice                     # session defaults to today's date
```

The CLI prints every reasoning step (router decision, tool calls, tool results) and the live **budget pressure badge** (🟢/🟡/🟠/🔴). Type `/exit` to close the chat — triggers final profile merge + session intelligence summary.

### Chainlit chat UI

```bash
chainlit run ui/chainlit_app.py
# open the URL it prints (defaults to http://localhost:8000)
```

Features:

* Live streaming reasoning steps as nested `cl.Step` expanders
* Budget pressure badge appended to every assistant message
* `user_id` and `session_id` editable in the ⚙ Settings sidebar (resume a prior conversation by entering its ID)
* Profile auto-loaded on chat start; profile merge + session intelligence run on chat end

### MCP server

```bash
python -m server.mcp_server               # stdio (default; for Claude Desktop, Cursor, Cline, …)
python -m server.mcp_server --http 8765   # HTTP transport
```

Exposes **4 of the agent's pandas tools** as MCP tools: `count_rows`, `get_intent_distribution`, `get_examples`, `search_text`.

#### Connect a client (Python)

```python
import asyncio
from fastmcp import Client

async def demo():
    async with Client("server/mcp_server.py") as c:
        tools = await c.list_tools()
        print(f"{len(tools)} tools:", [t.name for t in tools])
        r = await c.call_tool("count_rows", {"intent": "get_refund"})
        print("refund rows:", r.data)
        r = await c.call_tool("get_intent_distribution", {"category": "ACCOUNT"})
        print("ACCOUNT distribution:", r.data)

asyncio.run(demo())
```

Run it: `python smoke_mcp.py` (a slightly more thorough version is included in the repo).

---

## 3 · Architecture overview

```
┌─────────────┐      ┌──────────┐                          ┌────────────────────┐
│  Chainlit / │      │  Router  │  structured/unstructured │   ReAct agent loop │
│    CLI      │───▶ │ (gemma-  │ ──────────────────────── ▶│ (Llama-3.3-70B)    │
│             │      │  3-27b)  │                          │  ⇄ pandas tools    │
└─────────────┘      └──────────┘ ──── out_of_scope ──┐    └──────┬─────────────┘
       │                                              │           │
       │                                       ┌──────▼────┐  ┌───▼─────────────┐
       │                                       │ OOS       │  │ graceful        │
       │                                       │ decliner  │  │ fallback        │
       │                                       └───────────┘  └─────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│   SqliteSaver checkpointer (sessions.db) — persists per session_id          │
│   UserProfile JSON (data/profiles/<user_id>.json) — distilled facts         │
│   session_metadata SQLite table — BI / sentiment / OOS-interest mining      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Model choice (evidence-based)

The two model picks below were chosen **empirically** by benchmarking 4 router candidates and 4 generation candidates against the full eval suite. Full methodology and numbers in [`model_comparison.md`](model_comparison.md).

| Role | Model | $/1M in | $/1M out | Throughput | Context |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Router** | `google/gemma-3-27b-it` | $0.05* | $0.15* | ~ slower | — |
| **Generation / tool use** | `meta-llama/Llama-3.3-70B-Instruct` | $0.13 | $0.40 | 25 tok/s | 128 k |

_\* gemma pricing is approximate — verify on Nebius's pricing page. Llama pricing verified 2026-05-28._

**Why these two (with data)**:

| Pick | Evidence | Trade-off accepted |
| :--- | :--- | :--- |
| **gemma-3-27b-it for router** | 10/10 routing accuracy on benchmark (vs Qwen3-30B-A3B's 9/10 — Qwen misroutes noisy in-scope queries like *"i do not know hoow i could check ur reimbursement policy"*); also the **cheapest** candidate ($0.00037 / 10 queries — half of Qwen's cost) | Slower (2.7 s p50 vs Qwen's 0.5 s) — but routing runs once per turn, +2.2 s is well under the 25 s budget guard ceiling |
| **Llama-3.3-70B for generation** | **31/31** answer-contains score on the 31-query eval (vs 24-27 for Qwen 30B / Qwen 235B / gpt-oss 120B); 30/31 tool selection accuracy; cleanest behaviour on stress queries | 6× slower wall-clock than Qwen3-30B-A3B (25 tok/s); the budget guard's 🟡/🟠 tiers handle this gracefully |

Two-model split is intentional: the router runs **once per turn** with a tiny ~30-token prompt — using gemma there avoids paying the 70B's input price for trivial classification, and gemma's higher routing accuracy directly improves downstream tool selection (a misrouted query causes the wrong ReAct path).

Models we rejected (with reasons):

- ❌ `Qwen/Qwen3-30B-A3B-Instruct-2507` (router) — fastest but missed 1 noisy in-scope query (90% vs gemma's 100%); was our pre-benchmark default.
- ❌ `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` (router) — only 6/10 accuracy; can't reliably produce structured output (3 schema-validation errors).
- ❌ `Qwen/Qwen3-235B-A22B-Instruct-2507` (generation) — tied tool selection (31/31) but only 27/31 answer quality at higher cost.
- ❌ `openai/gpt-oss-120b-fast` (generation) — most expensive AND worst answer quality (24/31).

Prices encoded in [`src/config.py::PRICING`](src/config.py) and used by the budget guard (§4).

### Tools (all have explicit Pydantic input schemas)

| Tool | Returns | When the agent uses it |
| :--- | :--- | :--- |
| `list_categories` | `list[str]` | "What topics / categories exist?" |
| `list_intents` | `list[str]` | "What intents are in REFUND?" |
| `count_rows` | `int` | "How many X?" with optional filters |
| `get_intent_distribution` | `dict[str, int]` | "Distribution of intents in ACCOUNT" |
| `get_examples` | `list[dict]` | "Show me 3 examples from SHIPPING" |
| `search_text` | `list[dict]` | Colloquial / paraphrased queries ("money back") |
| `summarize_category` | `str` | Open-ended summarisation (samples rows + LLM call) |

### File layout

```
Ex3/
├── data/                          ← Bitext CSV + sessions.db + profiles/
├── src/                           ← Agent code (tools, router, agent, memory, …)
├── server/mcp_server.py           ← FastMCP server
├── ui/chainlit_app.py             ← Chainlit chat UI
├── evaluation/
│   ├── queries.jsonl              ← 31 labelled eval queries
│   └── run_eval.py                ← eval harness
├── main.py                        ← CLI entry point
├── eda.py                         ← EDA script (re-run if dataset changes)
├── evaluation_results.md          ← latest eval results
├── project_requirements.md        ← full PRD (design rationale)
├── requirements.txt
├── .env.example
└── README.md                      ← this file
```

---

## 4 · Beyond the rubric — what makes this project distinctive

### 4a · Budget-aware adaptive agent

The agent monitors its own **iteration count, tokens, cost, and wall-clock latency** as a single normalised "pressure" score. When pressure crosses thresholds it degrades gracefully:

| Pressure | Behaviour |
| :---: | :--- |
| 🟢 < 0.6 | Full reasoning, all tools available |
| 🟡 0.6–0.8 | System hint injected: *"Prefer one direct tool call; avoid exploration."* |
| 🟠 0.8–0.95 | Expensive tools (`summarize_category`) **stripped from the bound tool list**; LLM must answer from data already gathered |
| 🔴 ≥ 0.95 | Skip the next LLM call; route to `graceful_fallback` node → synthesise best-effort partial answer |

Implementation: `src/budget.py` (`BudgetState`) + conditional edges in `src/agent.py::route_after_tools`. The hard `max_iterations=12` cap (assignment rubric) is enforced through the same fallback path — one mechanism, dual entry.

### 4b · Session intelligence layer

At session close (and every 10 turns for crash-safety) **one LLM call** distils the conversation into a structured `SessionMetadata` row in SQLite:

```sql
CREATE TABLE session_metadata (
    session_id PRIMARY KEY,
    user_id,
    timestamp_start, timestamp_end, total_turns,
    categories_queried, intents_queried,         -- JSON lists
    oos_ratio,
    out_of_scope_interests,                      -- "asked about Zendesk comparison"
    user_satisfaction_sentiment,                 -- POSITIVE/NEUTRAL/NEGATIVE/MIXED
    user_satisfaction_source,                    -- 1-sentence rationale
    distilled_insights                           -- folded into UserProfile by the profile merger
);
```

The `out_of_scope_interests` list captures what users *want* from the agent but couldn't get — mineable as **product-expansion signal**. The sentiment label is grounded by a one-sentence `user_satisfaction_source` so it isn't just an unjustified vibe.

Implementation: `src/session_intel.py`. Wired into `main.py` (CLI `/exit`) and `ui/chainlit_app.py` (`@cl.on_chat_end`).

### 4c · Two decoupled identity keys

* `user_id` → keys the **distilled UserProfile** (`data/profiles/<user_id>.json`)
* `session_id` → keys the **LangGraph checkpoint** (one thread per conversation)

One user can have many sessions. Profile merge aggregates insights across all of them.

---

## 5 · Evaluation

```bash
python evaluation/run_eval.py
# writes evaluation_results.md
```

* **31 labelled queries** across 6 buckets: simple_structured, compound_structured, unstructured, high_noise, hard_oos, stress
* Latest results (see [`evaluation_results.md`](evaluation_results.md) for the full table — gemma router + Llama generation):

| Tier | Metric | Result | Target |
| :--- | :--- | :--- | :--- |
| 1 | OOS recall | **6 / 6** ✓ | ≥ 9/10 |
| 1 | OOS false positives | **0** ✓ | 0 |
| 1 | Overall route accuracy | **31 / 31** ✓ | — |
| 2 | Tool selection accuracy | **28 / 31** ✓ | ≥ 28/30 |
| 3 | Answer contains expected facts | **29 / 31** | — |
| 4 | Total cost (31 queries) | **$0.027** | budget-aware |

Remaining answer failures are concentrated on a known model quirk: Llama-3.3-70B occasionally re-invokes `summarize_category` instead of synthesising from the first result, hitting the budget cap. The eval explicitly stress-tests this — see X1/X2 in `evaluation/queries.jsonl`. The model comparison ([`model_comparison.md`](model_comparison.md)) shows why Llama is still the right pick despite this: every other tested generation model lost 4+ answer-quality points (24-27/31).

---

## 6 · Memory — verifying the rubric

```bash
# Episodic memory (assignment 2a) — survives process restart
python main.py --user alice --session morning
> How many refund requests did we get?
> /exit

# Restart — same answers, can do follow-ups
python main.py --user alice --session morning
> Show me 3 more examples from REFUND          # references prior context
> What do you remember about me?               # cites distilled profile facts
```

The profile is a **distilled summary** (name, recurring topics, preferences, freeform notes) — not a replay of past messages. Stored at `data/profiles/<user_id>.json`. See `src/memory.py::UserProfile`.

---

## 7 · Troubleshooting

* **Pylance / IDE shows "cannot find module chainlit / fastmcp"** — your IDE Python interpreter points at a different env than `.venv`. Set it to the project venv.
* **Windows + Google Drive Stream (`G:\`)** — DriveFS races with `pip install` and Chainlit's translation-file writes. Either move the project off the synced drive or host the `.venv` on a local path.
* **Chainlit's `.chainlit/` is missing files** after a partial init — run `python -m chainlit init` 2-3 times; it only re-creates missing files.
* **"Deserializing unregistered type" warning** from LangGraph — non-blocking; will be silenced in a future release.
* **Sessions DB location** — Python's `sqlite3` on Windows uses ANSI-encoded paths and cannot open DB files whose path contains non-ASCII chars (e.g. Hebrew). If the project root has non-ASCII chars, `src/config.py` automatically relocates `sessions.db` to `%LOCALAPPDATA%\ex3-cs-agent\sessions.db`. Profiles and the dataset CSV stay in the project's `data/` folder (Python `open()` handles Unicode paths fine).

---

## 8 · Project requirements & design rationale

See [`project_requirements.md`](project_requirements.md) for the full PRD that drove every architectural and prompt-engineering decision (router design, budget tiers, memory architecture, evaluation methodology, beyond-rubric features).
