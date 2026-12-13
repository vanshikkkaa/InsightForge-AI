"""OpenRouter client used by the executive summary and the dataset chat.

The prompts are grounded in a computed profile of the *whole* dataset
(schema, statistics, missing values, correlations) rather than a handful of
preview rows, so answers about counts and averages are based on real numbers.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b:free"
REQUEST_TIMEOUT = 60  # seconds


class LLMError(Exception):
    """Raised with a user-friendly message when the AI request fails."""


def get_api_key() -> str | None:
    """Read the key from the environment or Streamlit secrets. Never logged."""
    key = os.getenv("OPENROUTER_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("OPENROUTER_API_KEY")
    except Exception:
        return None


def is_configured() -> bool:
    return bool(get_api_key())


# --------------------------------------------------------------------------
# Dataset profile (what the model actually sees)
# --------------------------------------------------------------------------

def profile_dataset(df: pd.DataFrame, max_categories: int = 5) -> str:
    lines = [f"Rows: {len(df)}", f"Columns: {df.shape[1]}", "", "Column details:"]

    for col in df.columns:
        s = df[col]
        parts = [
            f"- {col} ({s.dtype})",
            f"missing={int(s.isna().sum())}",
            f"unique={int(s.nunique())}",
        ]
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            parts.append(
                f"min={s.min():.4g}, mean={s.mean():.4g}, median={s.median():.4g}, "
                f"max={s.max():.4g}, std={s.std():.4g}"
            )
        else:
            top = s.value_counts().head(max_categories)
            parts.append(
                "top values: " + ", ".join(f"{k} ({v})" for k, v in top.items())
            )
        lines.append("; ".join(parts))

    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] > 1:
        corr = numeric.corr().abs()
        corr = corr.where(~np.eye(len(corr), dtype=bool), 0)
        pairs = corr.stack().sort_values(ascending=False)
        seen, top_pairs = set(), []
        for (a, b), v in pairs.items():
            if frozenset((a, b)) in seen:
                continue
            seen.add(frozenset((a, b)))
            top_pairs.append(f"{a} vs {b}: {v:.2f}")
            if len(top_pairs) == 5:
                break
        lines += ["", "Strongest absolute correlations: " + "; ".join(top_pairs)]

    lines += ["", "First 5 rows:", df.head(5).to_string(index=False)]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Request helper
# --------------------------------------------------------------------------

def _complete(messages: list[dict], max_tokens: int = 900) -> str:
    key = get_api_key()
    if not key:
        raise LLMError(
            "No API key found. Add OPENROUTER_API_KEY to your .env file "
            "(or Streamlit secrets) to enable AI features."
        )

    try:
        resp = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL),
                "messages": messages,
                "max_tokens": max_tokens,
                "reasoning": {"effort": "low"},
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.Timeout:
        raise LLMError("The AI service took too long to respond. Please try again.")
    except requests.RequestException:
        raise LLMError("Could not reach the AI service. Check your connection.")

    if resp.status_code == 401:
        raise LLMError("The API key was rejected. Check OPENROUTER_API_KEY.")
    if resp.status_code == 429:
        raise LLMError("Rate limit reached (free models are limited). Wait a moment and retry.")
    if not resp.ok:
        raise LLMError(f"The AI service returned an error ({resp.status_code}).")

    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError("The AI service returned an unexpected response.")

    if not content:
        raise LLMError("The AI service returned an empty answer. Please try again.")

    if "</think>" in content:
        content = content.split("</think>")[-1]
    return content.strip()


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def generate_summary(df: pd.DataFrame, quality: dict, score: float) -> str:
    prompt = f"""You are a senior data analyst writing for a business audience.

Dataset quality: {quality["rows"]} rows, {quality["columns"]} columns,
{quality["missing"]} missing values, {quality["duplicates"]} duplicate rows,
quality score {score}%.

{profile_dataset(df)}

Write the report in Markdown only (no HTML) using exactly this structure:

## Executive Summary
2-3 sentences describing what the data appears to contain and its overall condition.

## Key Findings
- 3 to 5 bullets, each citing specific columns and numbers from the profile.

## Recommendations
- 3 to 4 concrete next steps (cleaning, analysis or modelling).

Be concise and factual. Only state numbers that appear in the profile."""
    return _complete([{"role": "user", "content": prompt}], max_tokens=1000)


def ask_dataset(df: pd.DataFrame, question: str, history: list[dict] | None = None) -> str:
    system = (
        "You are a careful data analyst answering questions about one dataset. "
        "Use only the dataset profile below. If the profile is not enough to give an "
        "exact answer, say so and explain how the user could compute it. "
        "Keep answers short, specific, and in Markdown.\n\n"
        f"DATASET PROFILE\n{profile_dataset(df)}"
    )
    messages = [{"role": "system", "content": system}]
    messages += (history or [])[-6:]
    messages.append({"role": "user", "content": question})
    return _complete(messages, max_tokens=700)
