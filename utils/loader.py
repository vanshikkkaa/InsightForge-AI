from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_file(source) -> pd.DataFrame:
    """Load a CSV or Excel file from a path or a Streamlit UploadedFile."""
    name = str(source) if isinstance(source, (str, Path)) else source.name
    lower = name.lower()

    if lower.endswith(".csv"):
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            if hasattr(source, "seek"):
                source.seek(0)
            try:
                return pd.read_csv(source, encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not decode this CSV file.")

    if lower.endswith(".xlsx"):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(source)

    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")
