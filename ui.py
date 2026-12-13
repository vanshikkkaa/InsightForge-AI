"""Small presentation helpers so app.py stays readable."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"


def inject_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


def brand() -> None:
    st.markdown(
        '<div class="brand"><div class="brand-mark">IF</div>'
        '<div class="brand-name">InsightForge AI</div></div>'
        '<div class="brand-tag">Data analysis, cleaning and reporting</div>',
        unsafe_allow_html=True,
    )


def side_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{escape(text)}</div>', unsafe_allow_html=True)


def side_rows(rows: list[tuple[str, str]]) -> None:
    html = "".join(
        f'<div class="side-row"><span>{escape(k)}</span><span>{escape(str(v))}</span></div>'
        for k, v in rows
    )
    st.markdown(html, unsafe_allow_html=True)


def status_dot(label: str, on: bool) -> None:
    st.markdown(
        f'<div class="side-row"><span><span class="dot {"on" if on else "off"}"></span>'
        f"{escape(label)}</span></div>",
        unsafe_allow_html=True,
    )


def page_head(title: str, subtitle: str, chips: list[tuple[str, str]] | None = None) -> None:
    chip_html = "".join(
        f'<span class="chip">{escape(k)} <b>{escape(str(v))}</b></span>' for k, v in (chips or [])
    )
    st.markdown(
        f'<div class="page-head"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>'
        f'<div class="chips">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def section(title: str, description: str = "") -> None:
    desc = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(f'<div class="sec"><h3>{escape(title)}</h3>{desc}</div>', unsafe_allow_html=True)


def kpi_grid(items: list[tuple[str, str, str, str]], cols: int = 6) -> None:
    """items: (label, value, hint, tone) where tone is '', 'good', 'warn' or 'bad'."""
    cells = "".join(
        f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value">{escape(str(value))}</div>'
        f'<div class="kpi-hint {tone}">{escape(hint)}</div></div>'
        for label, value, hint, tone in items
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat({cols},1fr)">{cells}</div>',
        unsafe_allow_html=True,
    )


def callout(text: str, tone: str = "info") -> None:
    st.markdown(
        f'<div class="callout {tone}"><span>{escape(text)}</span></div>',
        unsafe_allow_html=True,
    )


def landing() -> None:
    st.markdown(
        """
<div class="hero">
  <div class="eyebrow">Upload a CSV or Excel file from the sidebar to begin</div>
  <h1>Understand your data in minutes.</h1>
  <p>Profile data quality, clean it, explore it visually, ask questions in plain English
  and export a polished PDF report, all in one place.</p>
</div>
<div class="feature-grid">
  <div class="feature"><div class="num">01</div><h4>Check quality</h4>
    <p>Missing values, duplicates, outliers and a single health score for your dataset.</p></div>
  <div class="feature"><div class="num">02</div><h4>Clean and explore</h4>
    <p>Fix common problems in a few clicks, then explore distributions and correlations.</p></div>
  <div class="feature"><div class="num">03</div><h4>Ask and report</h4>
    <p>Chat with your data, generate an AI summary and download a professional PDF.</p></div>
</div>
""",
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="foot">InsightForge AI &middot; Built with Streamlit, Pandas, Plotly and OpenRouter</div>',
        unsafe_allow_html=True,
    )
