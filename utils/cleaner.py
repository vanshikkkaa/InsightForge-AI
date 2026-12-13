from __future__ import annotations

import pandas as pd


# Single-step helpers (kept for reuse and testing) ---------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates()


def fill_missing_mean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="number").columns:
        out[col] = out[col].fillna(out[col].mean())
    return out


def fill_missing_median(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="number").columns:
        out[col] = out[col].fillna(out[col].median())
    return out


def fill_missing_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing text/categorical values with the most frequent value."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        mode = out[col].mode(dropna=True)
        if not mode.empty:
            out[col] = out[col].fillna(mode.iloc[0])
    return out


def trim_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            out[col] = out[col].replace("", pd.NA)
    return out


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna()


# Pipeline -------------------------------------------------------------------

def clean_dataset(
    df: pd.DataFrame,
    *,
    trim: bool = False,
    dedupe: bool = False,
    numeric_fill: str = "none",  # "none" | "mean" | "median"
    text_fill: bool = False,
    drop_remaining: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply the chosen steps and return (df, change log).

    Order: trim, fill gaps, de-duplicate, drop. Filling first matters because it can
    turn near-duplicate rows into exact duplicates, which are then removed.
    """
    out, log = df.copy(), []

    def record(label: str, before: pd.DataFrame, after: pd.DataFrame):
        rows = len(before) - len(after)
        gaps = int(before.isnull().sum().sum() - after.isnull().sum().sum())
        bits = []
        if rows:
            bits.append(f"{rows} rows removed")
        if gaps:
            bits.append(f"{gaps} missing values resolved")
        log.append(f"{label}: " + (", ".join(bits) if bits else "no changes needed"))

    if trim:
        before, out = out, trim_whitespace(out)
        record("Trim whitespace", before, out)
    if numeric_fill == "mean":
        before, out = out, fill_missing_mean(out)
        record("Fill numeric gaps with mean", before, out)
    elif numeric_fill == "median":
        before, out = out, fill_missing_median(out)
        record("Fill numeric gaps with median", before, out)
    if text_fill:
        before, out = out, fill_missing_mode(out)
        record("Fill text gaps with most frequent value", before, out)
    if dedupe:
        before, out = out, remove_duplicates(out)
        record("Remove duplicates", before, out)
    if drop_remaining:
        before, out = out, drop_missing(out)
        record("Drop rows with missing values", before, out)

    return out.reset_index(drop=True), log
