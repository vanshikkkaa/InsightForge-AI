import pandas as pd


def data_quality(df: pd.DataFrame) -> dict:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "numeric": len(df.select_dtypes(include="number").columns),
        "categorical": len(df.select_dtypes(exclude="number").columns),
    }


def quality_score(df: pd.DataFrame) -> float:
    """100 minus the share of cells that are missing or belong to duplicate rows."""
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return 0.0

    penalty = df.isnull().sum().sum() + df.duplicated().sum() * df.shape[1]
    return round(max(0.0, 100 - penalty / total_cells * 100), 1)


def score_label(score: float) -> tuple[str, str]:
    """Return (label, tone) for a quality score."""
    if score >= 90:
        return "Excellent", "good"
    if score >= 75:
        return "Good", "info"
    if score >= 50:
        return "Needs attention", "warn"
    return "Poor", "bad"


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing count/percent and unique values."""
    n = max(len(df), 1)
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Missing": df.isnull().sum().values,
            "Missing %": (df.isnull().sum().values / n * 100).round(1),
            "Unique": df.nunique().values,
        }
    )
