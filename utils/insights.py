"""Rule-based findings computed directly from the data (no API needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _outlier_counts(numeric: pd.DataFrame) -> dict[str, int]:
    counts = {}
    for col in numeric.columns:
        s = numeric[col].dropna()
        if len(s) < 8:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        n = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n:
            counts[col] = n
    return counts


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    counts = _outlier_counts(numeric)
    rows = [
        {"Column": c, "Outliers": n, "Share %": round(n / len(df) * 100, 1)}
        for c, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    return pd.DataFrame(rows, columns=["Column", "Outliers", "Share %"])


def generate_insights(df: pd.DataFrame, score: float) -> list[dict]:
    """Return findings as [{'tone': 'good|info|warn|bad', 'text': str}, ...]."""
    out: list[dict] = []
    add = lambda tone, text: out.append({"tone": tone, "text": text})

    rows, cols = df.shape
    numeric = df.select_dtypes(include="number")
    add("info", f"The dataset has {rows:,} rows and {cols} columns "
                f"({numeric.shape[1]} numeric, {cols - numeric.shape[1]} categorical).")

    # Missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        add("good", "No missing values were found.")
    else:
        worst = ", ".join(
            f"{c} ({v / rows * 100:.1f}%)" for c, v in missing.head(3).items()
        )
        tone = "bad" if missing.max() / rows > 0.3 else "warn"
        add(tone, f"{int(missing.sum()):,} missing values across {len(missing)} "
                  f"column(s). Most affected: {worst}.")

    # Duplicates
    dups = int(df.duplicated().sum())
    if dups:
        add("warn", f"{dups:,} duplicate rows ({dups / rows * 100:.1f}% of the data).")
    else:
        add("good", "No duplicate rows were found.")

    # Constant / high-cardinality columns
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        add("warn", "Constant columns carry no information: " + ", ".join(constant) + ".")
    id_like = [
        c for c in df.select_dtypes(exclude="number").columns
        if rows > 20 and df[c].nunique() / rows > 0.9
    ]
    if id_like:
        add("info", "Columns that look like identifiers or free text: "
                    + ", ".join(id_like) + ".")

    # Outliers
    outliers = _outlier_counts(numeric)
    if outliers:
        top = sorted(outliers.items(), key=lambda kv: -kv[1])[:3]
        add("warn", "Potential outliers (IQR rule): "
                    + ", ".join(f"{c} ({n})" for c, n in top) + ".")

    # Correlation
    if numeric.shape[1] > 1:
        corr = numeric.corr().abs()
        corr = corr.where(~np.eye(len(corr), dtype=bool), 0)
        best = corr.stack().sort_values(ascending=False)
        if not best.empty and best.iloc[0] >= 0.7:
            (a, b), v = best.index[0], best.iloc[0]
            add("info", f"Strongest relationship: {a} and {b} (|r| = {v:.2f}). "
                        "Consider this when selecting model features.")

    # Skew
    if not numeric.empty:
        skew = numeric.skew().abs().sort_values(ascending=False)
        if skew.iloc[0] > 1:
            add("info", f"{skew.index[0]} is strongly skewed (skewness {skew.iloc[0]:.1f}); "
                        "a log transform may help.")

    # Overall
    if score >= 90:
        add("good", "Overall quality is excellent. The data is ready for analysis.")
    elif score >= 75:
        add("info", "Overall quality is good, with some cleaning recommended.")
    else:
        add("bad", "Overall quality is low. Clean the data before modelling.")

    return out
