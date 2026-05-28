"""One-shot EDA: discover canonical taxonomy and emit Python literals for src/config.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CSV = Path(__file__).parent / "data" / "customer_service_data.csv"

df = pd.read_csv(CSV)

print(f"=== Shape: {df.shape}")
print(f"=== Columns: {list(df.columns)}")
print(f"=== Dtypes:\n{df.dtypes}")
print(f"=== Nulls per column:\n{df.isna().sum()}")
print()

print(f"=== Categories ({df['category'].nunique()} unique):")
cats = sorted(df["category"].unique().tolist())
for c in cats:
    print(f"  {c}  ({(df['category'] == c).sum()} rows)")
print()

print(f"=== Intents ({df['intent'].nunique()} unique):")
intents = sorted(df["intent"].unique().tolist())
for i in intents:
    print(f"  {i}  ({(df['intent'] == i).sum()} rows)")
print()

print("=== Intent -> Category mapping:")
intent_to_cat = (
    df.groupby("intent")["category"]
    .agg(lambda s: s.value_counts().index[0])
    .to_dict()
)
intent_cat_counts = df.groupby("intent")["category"].nunique()
multi = intent_cat_counts[intent_cat_counts > 1]
print(f"  Intents spanning multiple categories: {len(multi)}")
if len(multi) > 0:
    print(f"  Examples: {multi.head(5).to_dict()}")
print()

print("=== Text length stats (instruction):")
print(df["instruction"].str.len().describe())
print()

print("=== Text length stats (response):")
print(df["response"].str.len().describe())
print()

print("=== Flags column unique values (top 10):")
print(df["flags"].value_counts().head(10))
print()

print("=" * 70)
print("PYTHON LITERALS for src/config.py:")
print("=" * 70)
print()
print("CATEGORIES = " + json.dumps(cats, indent=4))
print()
print("INTENTS = " + json.dumps(intents, indent=4))
print()
print("INTENT_TO_CATEGORY = " + json.dumps(intent_to_cat, indent=4, sort_keys=True))
