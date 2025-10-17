# pipeline/personality_classification.py
from __future__ import annotations

import math
from typing import Optional, Union
try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

import numpy as np
import pandas as pd

Period = Literal["overall", "monthly", "yearly"]


# ---------- Utilities ----------

def _ensure_types(df: pd.DataFrame) -> pd.DataFrame:
    """Safe copy with guaranteed dtypes & required columns."""
    tx = df.copy()
    tx["date"] = pd.to_datetime(tx.get("date"), errors="coerce")
    tx["amount"] = pd.to_numeric(df.get("amount", np.nan), errors="coerce")
    if "category" not in tx.columns:
        tx["category"] = ""
    tx["category"] = tx["category"].fillna("").astype(str).str.strip()
    tx = tx.dropna(subset=["date", "amount"])
    return tx


def _cluster_and_label_category_sums(g: pd.DataFrame) -> pd.DataFrame:
    """
    Input: DataFrame with columns ['category','amount'] for a period.
    Output: ['category','total_amount','spend_rank','spend_band','label']
    """
    out = (
        g.groupby("category", as_index=False)["amount"]
         .sum()
         .rename(columns={"amount": "total_amount"})
    )
    if out.empty:
        return pd.DataFrame(columns=["category", "total_amount", "spend_rank", "spend_band", "label"])

    out = out.sort_values("total_amount", ascending=False).reset_index(drop=True)
    out["spend_rank"] = np.arange(1, len(out) + 1)

    q_low = out["total_amount"].quantile(0.33)
    q_high = out["total_amount"].quantile(0.67)

    def band(v: float) -> str:
        if v <= q_low:
            return "Low"
        elif v >= q_high:
            return "High"
        else:
            return "Medium"

    out["spend_band"] = out["total_amount"].apply(band)

    label_map = {"High": "Core Spend", "Medium": "Regular Spend", "Low": "Occasional Spend"}
    out["label"] = out["spend_band"].map(label_map)
    return out


# ---------- Public API ----------

def classify_personality(transactions: pd.DataFrame, period: Period = "overall") -> pd.DataFrame:
    """
    Personality clustering of spending by category for:
      - 'overall'  -> all time (per-category)
      - 'monthly'  -> by calendar month (adds 'month' column)
      - 'yearly'   -> by calendar year (adds 'year' column)
    """
    tx = _ensure_types(transactions)

    if tx.empty:
        base_cols = ["category", "total_amount", "spend_rank", "spend_band", "label"]
        if period == "monthly":
            return pd.DataFrame(columns=["month"] + base_cols)
        if period == "yearly":
            return pd.DataFrame(columns=["year"] + base_cols)
        return pd.DataFrame(columns=base_cols)

    if period == "overall":
        return _cluster_and_label_category_sums(tx[["category", "amount"]])

    if period == "monthly":
        tx["month"] = tx["date"].dt.to_period("M")
        monthly = tx.groupby(["month", "category"])["amount"].sum().reset_index()
        out = (
            monthly.groupby("month")
                   .apply(lambda g: _cluster_and_label_category_sums(g[["category", "amount"]]).assign(month=str(g.name)))
                   .reset_index(drop=True)
        )
        return out[["month", "category", "total_amount", "spend_rank", "spend_band", "label"]]

    if period == "yearly":
        tx["year"] = tx["date"].dt.to_period("Y")
        yearly = tx.groupby(["year", "category"])["amount"].sum().reset_index()
        out = (
            yearly.groupby("year")
                  .apply(lambda g: _cluster_and_label_category_sums(g[["category", "amount"]]).assign(year=str(g.name)))
                  .reset_index(drop=True)
        )
        return out[["year", "category", "total_amount", "spend_rank", "spend_band", "label"]]

    raise ValueError(f"Unknown period: {period}")
