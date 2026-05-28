"""Centralised configuration: model IDs, pricing, paths, canonical dataset constants.

Constants discovered by EDA in `eda.py`. Do not hand-edit CATEGORIES / INTENTS — re-run EDA
if the dataset changes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROFILES_DIR = DATA_DIR / "profiles"
DATASET_CSV = DATA_DIR / "customer_service_data.csv"


def _sessions_db_path() -> Path:
    """Pick a SQLite-safe location for the sessions DB.

    Python's `sqlite3` on Windows uses ANSI-encoded paths and CANNOT open files whose
    path contains non-ASCII characters (e.g. Hebrew, CJK). If the project root has any
    non-ASCII char, fall back to %LOCALAPPDATA%/ex3-cs-agent/ which is always ASCII.
    Profiles and the dataset CSV stay in the project's `data/` folder — Python's
    `open()` handles Unicode paths just fine.
    """
    candidate = DATA_DIR / "sessions.db"
    if sys.platform != "win32":
        return candidate
    try:
        str(candidate).encode("ascii")
        return candidate
    except UnicodeEncodeError:
        base = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        return base / "ex3-cs-agent" / "sessions.db"


SESSIONS_DB = _sessions_db_path()

# ---------------------------------------------------------------------------
# Nebius Token Factory
# ---------------------------------------------------------------------------

NEBIUS_BASE_URL = "https://api.studio.nebius.ai/v1/"

# Models. Defaults are the verified production choices; the benchmark harness
# (`benchmark/`) overrides these via env vars to evaluate alternative candidates
# without needing to re-import the agent code in a subprocess.
ROUTER_MODEL = os.environ.get(
    "EX3_ROUTER_MODEL", "google/gemma-3-27b-it"
)
GENERATION_MODEL = os.environ.get(
    "EX3_GENERATION_MODEL", "meta-llama/Llama-3.3-70B-Instruct"
)

# Prices per 1M tokens (Nebius Token Factory, eu-north1, fp8 — production models verified
# 2026-05-28). Throughput numbers are Nebius's published tok/s for output generation.
#
# Entries marked "approx (benchmark)" are best-effort placeholders for benchmark candidates
# — exact prices were not verified, so absolute cost numbers in `model_comparison.md` for
# those models are approximate. Latency/accuracy comparisons remain unaffected.
PRICING = {
    # --- Production (verified) ---
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {
        # 70 tok/s · 262K context · MoE (3B active params, 30B total). Tool calling supported.
        "input_per_1m": 0.10,
        "output_per_1m": 0.30,
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        # 25 tok/s · 128K context · dense 70B. Tool calling supported.
        # Lower tok/s explains why long-form outputs (summarize_category) are slow.
        "input_per_1m": 0.13,
        "output_per_1m": 0.40,
    },
    # --- Benchmark candidates (approx — verify before depending on cost numbers) ---
    "google/gemma-3-27b-it": {  # approx (benchmark)
        "input_per_1m": 0.05,
        "output_per_1m": 0.15,
    },
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": {  # approx (benchmark)
        "input_per_1m": 0.10,
        "output_per_1m": 0.30,
    },
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {  # approx (benchmark)
        "input_per_1m": 0.20,
        "output_per_1m": 0.60,
    },
    "openai/gpt-oss-120b-fast": {  # approx (benchmark)
        "input_per_1m": 0.20,
        "output_per_1m": 0.60,
    },
}

# ---------------------------------------------------------------------------
# Budget ceilings (see project_requirements.md §3, §6)
#
# Calibrated empirically against Llama-3.3-70B latency on Nebius (~1-2s per call).
# PRD's original 4.0 s latency cap was a TARGET, not a HARD CAP — the hard caps below
# allow normal queries to finish; pressure ramps up CAUTIOUS/CONSERVATIVE behavior
# only for genuinely runaway loops.
# ---------------------------------------------------------------------------

MAX_ITERATIONS = 12
MAX_TOKENS_PER_TURN = 30_000
MAX_COST_USD_PER_TURN = 0.05
MAX_LATENCY_S_PER_TURN = 25.0
MAX_SESSION_COST_USD = 0.20

# ---------------------------------------------------------------------------
# Profile / session sync cadence
# ---------------------------------------------------------------------------

PROFILE_MERGE_EVERY_N_TURNS = 10
SESSION_SUMMARIZE_EVERY_N_TURNS = 10

# ---------------------------------------------------------------------------
# Canonical dataset taxonomy — discovered by EDA (eda.py)
# 26,872 rows · 11 categories · 27 intents · 1-to-1 intent→category mapping · 0 nulls
# Re-run `python eda.py` if the dataset changes.
# ---------------------------------------------------------------------------

CATEGORIES: list[str] = [
    "ACCOUNT",
    "CANCEL",
    "CONTACT",
    "DELIVERY",
    "FEEDBACK",
    "INVOICE",
    "ORDER",
    "PAYMENT",
    "REFUND",
    "SHIPPING",
    "SUBSCRIPTION",
]

INTENTS: list[str] = [
    "cancel_order",
    "change_order",
    "change_shipping_address",
    "check_cancellation_fee",
    "check_invoice",
    "check_payment_methods",
    "check_refund_policy",
    "complaint",
    "contact_customer_service",
    "contact_human_agent",
    "create_account",
    "delete_account",
    "delivery_options",
    "delivery_period",
    "edit_account",
    "get_invoice",
    "get_refund",
    "newsletter_subscription",
    "payment_issue",
    "place_order",
    "recover_password",
    "registration_problems",
    "review",
    "set_up_shipping_address",
    "switch_account",
    "track_order",
    "track_refund",
]

INTENT_TO_CATEGORY: dict[str, str] = {
    "cancel_order": "ORDER",
    "change_order": "ORDER",
    "change_shipping_address": "SHIPPING",
    "check_cancellation_fee": "CANCEL",
    "check_invoice": "INVOICE",
    "check_payment_methods": "PAYMENT",
    "check_refund_policy": "REFUND",
    "complaint": "FEEDBACK",
    "contact_customer_service": "CONTACT",
    "contact_human_agent": "CONTACT",
    "create_account": "ACCOUNT",
    "delete_account": "ACCOUNT",
    "delivery_options": "DELIVERY",
    "delivery_period": "DELIVERY",
    "edit_account": "ACCOUNT",
    "get_invoice": "INVOICE",
    "get_refund": "REFUND",
    "newsletter_subscription": "SUBSCRIPTION",
    "payment_issue": "PAYMENT",
    "place_order": "ORDER",
    "recover_password": "ACCOUNT",
    "registration_problems": "ACCOUNT",
    "review": "FEEDBACK",
    "set_up_shipping_address": "SHIPPING",
    "switch_account": "ACCOUNT",
    "track_order": "ORDER",
    "track_refund": "REFUND",
}
