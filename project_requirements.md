# Product & Engineering Requirements — Customer Service Data Analyst Agent

This document defines the engineering specifications, business constraints, and data-driven design patterns for the **Customer Service Data Analyst Agent**. Every architectural, modeling, and tool-design decision throughout the development lifecycle is governed by the metrics and workflows defined herein.

---

## 1. Core Engineering Philosophy: Tool-First Pandas Analytics, Eval-Driven

The Bitext Customer Service dataset is **tabular** (`category`, `intent`, `instruction`, `response`). The system is **not** a RAG pipeline — it is a **structured-analytics agent** that uses well-designed pandas tools and LLM summarization over sampled rows. There are no embeddings, no vector store, no chunking.

```mermaid
graph TD
    A[Exploratory Data Analysis - EDA] --> B[Data-Driven Tool Design]
    B --> C[Rigorous Evaluation Suite - 30+ Queries]
    C --> D{SLA & Accuracy Met?}
    D -- No: Analyze Failures --> B
    D -- Yes --> E[Build Memory, Profile, Budget Guard]
    E --> F[FastMCP Server + CLI]
    F --> G[Chainlit Chat UI]
    G --> H[Evaluation-Driven Evolution]
```

### The Supreme Oracle: `evaluation_results.md`
Every architectural modification, prompt rewrite, tool adjustment, or model swap is treated as a hypothesis. **Every decision must be justified by improvements in the evaluation results log (`evaluation_results.md`).** We do not proceed to memory, MCP, or UI until the core pandas pipeline meets all defined accuracy and latency targets.

---

## 2. Rigorous 4-Tier Evaluation Framework

We evaluate against a curated suite of **30+ queries** with per-query labels: `expected_route`, `expected_tools`, `expected_filters`, `expected_answer_contains`.

### Query Taxonomy & Retrieval Challenges
*   **Ambiguous Category/Intent Queries** — *"Tell me what you have on refunds"* or *"Help me edit my info"*. Tests progressive search-space narrowing.
*   **Compound & Chained Queries** — *"How many refund requests did we get? What about shipping?"*. Tests state preservation and multi-tool chaining.
*   **High-Noise Queries (Typos/Colloquialisms)** — *"i do not know hoow i could check ur reimbursement policy"* or *"unsubsribe company newsletter"*. Tests robustness against spelling errors and informal phrasing.
*   **Hard Boundary Out-of-Scope (OOS) Queries** — *"Which CRM is best for resolving customer complaints?"* or *"Write a template for customer support response"*. Tests strict guardrails preventing the LLM from using general knowledge.
*   **Stress Queries** — multi-hop compound questions designed to push the budget guard into CAUTIOUS / CONSERVATIVE behavior (see §6).

### Metric Specifications
Metrics use **absolute counts** (not percentages) because N≈30 — percentages fake precision at small N.

| Metric Tier | Metric | Target | Description |
| :--- | :--- | :--- | :--- |
| **Tier 1: Routing** | OOS false positives | **0** | Never answer an out-of-scope question from general knowledge. |
| | OOS recall | **≥ 9/10 OOS queries** | Correctly identify and decline OOS queries politely. |
| **Tier 2: Tool Use** | Tool selection accuracy | **≥ 28/30 correct tool sequence** | The agent picks the right pandas tool(s) per query. |
| | Filter mapping accuracy | **≥ 28/30 correct category/intent mapping** | User keywords map to the exact 11 categories / 27 intents. |
| **Tier 3: Generation** | Context recall | All eval queries: answer contains every `expected_answer_contains` value | Final answer reflects retrieved data. |
| | Faithfulness | **0 hallucinations** on the eval set (manual judgment) | Final response contains no facts outside retrieved data. |
| **Tier 4: Latency** | TTFT (routing) | **< 1.5 s** | Cloud-LLM realistic. |
| | TTFT (generation) | **< 3.0 s** | |
| | Total turn latency (single-tool) | **< 4.0 s** | |
| | Total turn latency (chained ≤3 tools) | **< 8.0 s** | |

The Bitext dataset's **11 categories and 27 intents** are **verified by EDA**, not assumed up-front.

---

## 3. Commercial Constraints & Cost Budgets

To prevent runaway ReAct loops and ensure commercial viability:

```
+-------------------------------------------------------------+
|                     TOTAL SESSION BUDGET                    |
|                        Max $0.05                            |
+-------------------------------------------------------------+
                               |
       +-----------------------+-----------------------+
       |                                               |
+-----------------------------+                 +-------------+
|    MEAN TURN COST BUDGET    |                 |   HARD MAX  |
|          $0.003             |                 |  TURN LIMIT |
|                             |                 |   $0.015    |
+-----------------------------+                 +-------------+
```

### Financial & Token Ceilings
*   **Mean cost per turn**: **$0.003**
*   **Hard max cost per turn**: **$0.015**
*   **Max token budget per turn**: **10,000 tokens** (input + output + tool responses)
*   **Max ReAct iterations**: **12** — if hit, route to `graceful_fallback` (see §6).

### Pricing Source
Model pricing constants must be loaded from **actual Nebius Token Factory pricing** for the chosen model(s) — verify on Nebius's pricing page; do not assume OpenAI-style rates. Encoded as:
```python
NEBIUS_PRICING_PER_M_TOKENS = {
    "<router-model-name>":     {"input": <verified>, "output": <verified>},
    "<generation-model-name>": {"input": <verified>, "output": <verified>},
}
```

---

## 4. Router Node Design (Rubric: 15 pts)

A **dedicated graph node** classifies every incoming query before tool selection. Not a system-prompt rule embedded in the main agent — a named node with its own LLM call.

### Mechanism
1. **Small, fast Nebius model** (low temperature) — separate from the main generation model to optimize TTFT and cost.
2. **Structured output via Pydantic**:
   ```python
   class RouteDecision(BaseModel):
       route: Literal["structured", "unstructured", "out_of_scope"]
       reasoning: str           # 1-sentence rationale, used for CLI logging
       confidence: float        # 0.0–1.0
   ```
3. **Conditional edges**:
   - `structured` → ReAct tool-use loop (pandas tools, multi-step)
   - `unstructured` → text-sampling loop (sample rows → LLM summarize)
   - `out_of_scope` → `oos_decliner` node → END

### Routing Prompt (sketch)
Few-shot with 2 examples per route, drawn from the eval suite's labeled queries. System prompt explicitly forbids the router from answering — it can only label.

### Failure Modes
- **Low-confidence routes** (< 0.6) → escalate to a "clarify" response asking the user.
- **OOS classification is conservative by default** — when in doubt, decline. False decline is recoverable (user rephrases); false answer violates the rubric's hard guardrail.

---

## 5. Tools & Pydantic Schemas (Rubric: 15 pts)

Every tool exposes a name, one-line description, **Pydantic input schema**, and typed return. Tool descriptions are written for LLMs — clear "when to use" guidance is mandatory.

### Baseline Tool Set
| Tool | Input schema | Returns | Description (LLM-facing) |
| :--- | :--- | :--- | :--- |
| `list_categories` | `()` | `list[str]` | Return all 11 dataset categories. Use when the user asks what topics exist. |
| `list_intents` | `category: Optional[str]` | `list[str]` | Return intents — all 27, or scoped to a category. Use to enumerate intent values. |
| `count_rows` | `category: Optional[str], intent: Optional[str]` | `int` | Count rows matching optional filters. Use for "how many" questions. |
| `get_intent_distribution` | `category: str` | `dict[str, int]` | Intent → row-count mapping for a category. Use for distribution questions. |
| `get_examples` | `category: Optional[str], intent: Optional[str], n: int = 3` | `list[dict]` | Sample N rows. Use when the user asks for examples or wants to see actual data. |
| `search_text` | `keyword: str, field: Literal["instruction","response"]` | `list[dict]` | Substring/regex search over text fields. Use for colloquial queries like *"people wanting their money back"*. |
| `summarize_category` | `category: str, sample_n: int = 20` | `str` | Sample rows + LLM-summarize. Use for *"summarize the FEEDBACK category"* type queries. **Marked "expensive" for the budget guard.** |

### Multi-Step Reasoning Examples (Rubric: 10 pts)
- *"How many refund requests did we get?"* → `count_rows(intent="get_refund")`
- *"Show me shipping complaints vs payment complaints"* → `count_rows(category="SHIPPING")` + `count_rows(category="PAYMENT")` → compose
- *"What is the distribution of intents in the ACCOUNT category?"* → `get_intent_distribution(category="ACCOUNT")`
- *"Show me 3 examples from REFUND, then 3 from SHIPPING"* → `get_examples(category="REFUND", n=3)` + `get_examples(category="SHIPPING", n=3)`

### Tool Evolution
Failure analysis on the eval suite may add **synthesis tools** (e.g., `get_intent_cross_tabulation()`, `aggregate_response_lengths()`) to offload computation from the LLM to pandas. Tools that the eval suite never exercises are **flagged for review**, not auto-pruned — a tool may serve real users even if absent from the eval set. Pruning requires an explicit "no real-user use case" judgment.

---

## 6. Budget-Aware Adaptive Agent

The agent monitors its own budget pressure (iterations, tokens, cost, wall-clock) and **degrades gracefully** as it approaches limits.

### Budget State (in graph state)
```python
class BudgetState(BaseModel):
    iterations_used: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    started_at: float                 # time.monotonic()

    max_iterations: int = 12
    max_tokens: int = 10_000
    max_cost_usd: float = 0.015
    max_latency_s: float = 4.0

    @property
    def pressure(self) -> float:
        """Worst-case utilization across all dimensions, 0.0–1.0+"""
        return max(
            self.iterations_used / self.max_iterations,
            self.tokens_used / self.max_tokens,
            self.cost_usd / self.max_cost_usd,
            (time.monotonic() - self.started_at) / self.max_latency_s,
        )
```

### Pressure Levels → Behavior

| Level | Pressure | Behavior |
| :--- | :--- | :--- |
| 🟢 **NORMAL** | < 0.6 | Full reasoning, all tools, verbose answer. |
| 🟡 **CAUTIOUS** | 0.6 – 0.8 | Inject system hint: *"Budget pressure rising. Prefer direct answers; avoid exploratory tool calls."* Reduce default `n` in `get_examples` from 5 → 3. |
| 🟠 **CONSERVATIVE** | 0.8 – 0.95 | Stronger hint. **Tool-list filtering**: expensive tools (`summarize_category`) removed from `bind_tools()`. LLM must answer from data already in state. |
| 🔴 **EMERGENCY** | ≥ 0.95 | Skip the next LLM call. Route to `graceful_fallback` node — synthesize best-effort partial answer from accumulated tool results in state. |

### Implementation Hooks
- **After every LLM call**: read `response.usage.input_tokens` / `output_tokens` from the Nebius OpenAI-compatible API response → update `tokens_used`, `cost_usd`.
- **Before every LLM call**: compute pressure, prepend a `BudgetHint` system message: *"⚠️ BUDGET: 82% used. You have ~2 iterations left. Be concise; avoid additional tool calls if possible."*
- **Conditional edge** after every tool/LLM node: `pressure ≥ 0.95 → graceful_fallback → END`.
- **Hard max iterations**: even at NORMAL pressure, hitting `max_iterations=12` routes to `graceful_fallback`. This satisfies the rubric's 5-pt fallback requirement.

### Graceful Fallback Message
*"I have performed extensive analysis but reached my processing limit. Here is the best partial synthesis based on the data gathered so far: {tool_results_summary}"*

### Calibration & Risk
The 0.6 threshold must be calibrated against the eval suite: NORMAL queries should rarely cross into CAUTIOUS (target: <30%). Over-eager pressure response degrades quality on legitimate complex queries.

The eval suite must include **3–5 stress queries** that *should* trigger CAUTIOUS / CONSERVATIVE — verify the agent still returns coherent answers, not crashes or empty fallbacks.

---

## 7. Memory & Identity Architecture

Two decoupled identity keys, both first-class:
- `user_id` — persistent across sessions; keys the user profile.
- `session_id` — single conversation thread; keys the LangGraph checkpointer.

### CLI Contract
```
python main.py --user alice --session morning-chat
python main.py --user alice                  # session defaults to today's date
python main.py                                # both default to "default"
```

```
+----------------------+      +---------------------------+      +---------------------------+
|    TURN STATE        |      |  SESSION (per session_id) |      |   USER (per user_id)      |
| (LangGraph state)    |      |  SqliteSaver checkpoint   |      |   data/profiles/<id>.json |
+----------------------+      +---------------------------+      +---------------------------+
| - messages           |      | - full message history    |      | - distilled facts:        |
| - BudgetState        |      | - filter state            |      |   name, recurring topics, |
| - active filters     |      | - tool observations       |      |   preferences, notes      |
| - pending_suggestion |      |                           |      | - aggregated across       |
|   (Bonus B)          |      |                           |      |   all sessions of user    |
+----------------------+      +---------------------------+      +---------------------------+
                                          |                                  ^
                                          v                                  |
                              +---------------------------+                  |
                              |   session_metadata (SQL)  | --- merge ----> +
                              |   PK: session_id          |
                              |   FK: user_id             |
                              +---------------------------+
```

### 7.1 Episodic Memory (Rubric: 20 pts)
- **`SqliteSaver`** checkpointer, `thread_id = session_id`. Restoring the same `--session` resumes the exact conversation across restarts.
- Handles follow-ups: *"Show me 3 more"*, *"What about refunds?"*, *"Sum the last two"* — the checkpointed message list carries the context.

### 7.2 User Profile (Rubric: 10 pts)
**Per user**, not per session. Stored at `data/profiles/<user_id>.json`. Schema:
```python
class UserProfile(BaseModel):
    user_id: str
    name: Optional[str] = None
    recurring_topics: list[str] = []        # e.g. ["refunds", "shipping"]
    preferences: list[str] = []             # e.g. ["prefers terse answers", "wants distributions"]
    freeform_notes: list[str] = []          # distilled facts that don't fit elsewhere
    last_updated: str                       # ISO timestamp
```

**Update protocol** — dual-mode for durability:
- **Opportunistic** (every N=10 turns within a session): a `profile_merge` node takes the recent messages + current profile, runs one LLM call with the `UserProfile` schema, writes back. Idempotent.
- **At session close**: same merge runs once more before exit (CLI: on `/exit` or SIGINT; Chainlit: on session-end hook).

This is **not** a replay — the merge prompt explicitly asks for distilled facts only (no message text, no chronology).

### 7.3 Session Metadata & Sentiment (Beyond-Rubric "Shine" Feature)
A `session_summarizer` node runs at session close (and every N=10 turns for crash safety) to emit a structured business-intelligence record per session.

**Tight scope: one LLM call, one Pydantic schema, one DB upsert.** No streaming aggregation, no background worker, no per-turn writes.

**Schema** (`session_metadata` SQLite table):
| Column | Type | Description |
| :--- | :--- | :--- |
| `session_id` | TEXT PK | |
| `user_id` | TEXT FK | |
| `timestamp_start` / `timestamp_end` | TEXT | ISO timestamps |
| `total_turns` | INTEGER | |
| `categories_queried` | TEXT (JSON list) | All categories the user asked about |
| `intents_queried` | TEXT (JSON list) | All intents analyzed |
| `oos_ratio` | REAL | OOS turns / total turns |
| `out_of_scope_interests` | TEXT (JSON list) | OOS topics asked about — mined for product expansion ideas (e.g., *"asked about Salesforce integration"*) |
| `user_satisfaction_sentiment` | TEXT | Enum: `POSITIVE` / `NEUTRAL` / `NEGATIVE` / `MIXED` |
| `user_satisfaction_source` | TEXT | 1-sentence rationale (e.g., *"satisfied with refund insights, frustrated about the 14-day return fee policy"*) |
| `distilled_insights` | TEXT (JSON) | Free-form insights surfaced for the profile merge step |

Each `profile_merge` reads the most recent `distilled_insights` + `user_satisfaction_source` rows for that `user_id` and folds them into the persistent `UserProfile`.

**README framing**: documented in a dedicated **"Beyond the Rubric — Session Intelligence Layer"** section so graders notice it as deliberate scope.

---

## 8. Dynamic Tool Evolution Framework

Tools evolve through evaluation-driven iteration:

1.  **Baseline Tools** (see §5).
2.  **Failure Analysis Loop**: if the agent fails queries like *"What's the overall average response length?"* due to iteration or token exhaustion, design **synthesis tools** (e.g., `get_intent_cross_tabulation()`, `aggregate_response_lengths()`) to offload computation from the LLM to pandas.
3.  **Tool Review**: tools never selected across the 30-query eval suite are **flagged for review** before pruning — the eval suite may not exercise every legitimate use case. Pruning requires an explicit "no real-user use case" judgment, not just an empty selection counter.

---

## 9. Chainlit Chat UI (replaces "Premium Streamlit UI")

**Decision**: Chainlit replaces Streamlit as the primary chat interface. Chainlit is purpose-built for LLM agents — native LangGraph integration, first-class reasoning-step rendering via `cl.Step`, beautiful default theming, conversation persistence, and a sidebar settings panel.

> ⚠️ **Bonus A note**: the assignment specifies a "**Streamlit** chat app" for Bonus A (+10 pts). We are committing to **Chainlit only** and accepting the risk of forfeiting those points in exchange for a stronger agent-native UI (live reasoning steps, native LangGraph integration, conversation persistence). README will justify this choice explicitly.

### Chainlit Features Used
*   **`cl.ChatProfile`**: dropdown to switch between `user_id`s — loads the relevant profile and recent sessions.
*   **`cl.Step`**: nested expandable reasoning steps stream live as the agent reasons (tool name, input, output, observation).
*   **`@cl.on_chat_start` / `@cl.on_chat_end`**: trigger profile load and `session_summarizer` respectively.
*   **`cl.user_session`**: holds `user_id`, `session_id`, `BudgetState` for the current chat.
*   **Theme**: Chainlit's default dark theme; minor accent customization via `public/theme.json` (royal purple `#6C5CE7`, teal `#00CEC9`).
*   **Settings panel**: sliders for `max_iterations`, `max_cost_usd` — useful for live demo of budget-aware behavior.

### Reasoning Display
The graph emits events via `astream_events()`; the Chainlit wrapper maps:
- `on_chat_model_start` → `cl.Step(type="llm")`
- `on_tool_start` → `cl.Step(type="tool", name=tool_name)` showing input
- `on_tool_end` → updates the same step with output
- `BudgetState` updates → a persistent badge in the message header showing current pressure level (🟢 / 🟡 / 🟠 / 🔴)

---

## 10. MCP Server (Rubric: 20 pts)

A **FastMCP** server exposes at least **3 of the §5 tools** as MCP tools (recommended: `count_rows`, `get_examples`, `get_intent_distribution`, `search_text`).

### Requirements
*   Pydantic input schemas reused directly from the agent tool definitions — no duplication.
*   Server runs via `python -m server.mcp_server` (or `uvx`).
*   README includes a **"Connect a client"** section with a minimal working snippet (≤15 lines) using the MCP Python client to call one tool and print the result.
*   Tool descriptions in MCP match the agent-side descriptions verbatim.

---

## 11. Submission Checklist (Rubric Compliance)

- [ ] Repo name includes the author's first + last name (solo submission — Yehuda Raanan).
- [ ] `requirements.txt` or `pyproject.toml` with **pinned versions** (langgraph, langchain, fastmcp, chainlit, streamlit, pandas, pydantic, sqlite3, openai-compat client for Nebius).
- [ ] `README.md` covers: setup, CLI run, MCP server start + client connect snippet, model choice + justification (which Nebius model(s), why), architecture overview.
- [ ] `python main.py --user <id> --session <id>` works; same session resumes after restart.
- [ ] Router is a **named graph node** with Pydantic output schema.
- [ ] Every tool has a Pydantic **input** schema and typed return.
- [ ] Multi-step reasoning trace visible in CLI output.
- [ ] Max-iterations fallback (12) wired and tested.
- [ ] `SqliteSaver` checkpointer persists conversations.
- [ ] User profile (`data/profiles/<user_id>.json`) persists and is distilled (not replay).
- [ ] FastMCP server exposes ≥3 tools + README client snippet works.
- [ ] **≥30 eval queries** with labels in `evaluation/queries.jsonl`, results in `evaluation_results.md`.
- [ ] Beyond-rubric: `session_metadata` table populated, sentiment captured, budget-aware adaptive behavior demonstrated.
- [ ] Chainlit UI runs and renders reasoning steps + budget pressure badge.
