"""Plotly charts sharing one visual theme. Card titles are rendered by the UI,
so figures carry no title of their own."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ACCENT = "#4F46E5"
PALETTE = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#14B8A6"]
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"


def _style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK),
        colorway=PALETTE,
        hoverlabel=dict(font_family=FONT, bgcolor="white", bordercolor=GRID),
        legend=dict(orientation="h", y=1.1, x=0, title=None),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, title_font_color=MUTED)
    return fig


def quality_ring(score: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            values=[score, max(0.0, 100 - score)],
            hole=0.78,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[color, "#EEF2F7"]),
            textinfo="none",
            hoverinfo="skip",
        )
    )
    fig.add_annotation(
        text=f"<b>{score:g}</b><span style='font-size:16px;color:{MUTED}'>/100</span>",
        showarrow=False, font=dict(size=38, family=FONT, color=INK),
    )
    fig.update_layout(
        height=230, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def missing_chart(df: pd.DataFrame) -> go.Figure | None:
    pct = (df.isnull().mean() * 100)
    pct = pct[pct > 0].sort_values()
    if pct.empty:
        return None
    fig = px.bar(x=pct.values, y=pct.index, orientation="h",
                 labels={"x": "Missing (%)", "y": ""})
    fig.update_traces(marker_color="#F59E0B", hovertemplate="%{y}: %{x:.1f}%<extra></extra>")
    return _style(fig, height=max(220, 38 * len(pct) + 60))


def correlation_heatmap(df: pd.DataFrame) -> go.Figure | None:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None
    fig = px.imshow(
        numeric.corr(), text_auto=".2f", aspect="auto",
        color_continuous_scale=["#EF4444", "#FFFFFF", ACCENT],
        zmin=-1, zmax=1,
    )
    fig.update_coloraxes(colorbar=dict(thickness=10, len=0.8, title=None))
    fig.update_xaxes(side="bottom", tickangle=-35)
    return _style(fig, height=max(340, 52 * numeric.shape[1]))


def distribution_chart(df: pd.DataFrame, column: str) -> go.Figure:
    fig = px.histogram(df, x=column, nbins=30, marginal="box")
    fig.update_traces(marker_color=ACCENT, selector=dict(type="histogram"))
    fig.update_traces(marker_color=ACCENT, selector=dict(type="box"))
    fig.update_layout(bargap=0.04, yaxis_title="Count")
    return _style(fig, height=380)


def category_chart(df: pd.DataFrame, column: str, top: int = 15) -> go.Figure:
    counts = df[column].value_counts(dropna=False).head(top).sort_values()
    fig = px.bar(x=counts.values, y=counts.index.astype(str), orientation="h",
                 labels={"x": "Rows", "y": ""})
    fig.update_traces(marker_color=ACCENT)
    return _style(fig, height=max(240, 34 * len(counts) + 60))


def scatter_chart(df: pd.DataFrame, x: str, y: str, color: str | None = None) -> go.Figure:
    fig = px.scatter(df, x=x, y=y, color=color, opacity=0.75)
    if color is None:
        fig.update_traces(marker=dict(color=ACCENT, size=8))
    return _style(fig, height=420)


def line_chart(df: pd.DataFrame, column: str) -> go.Figure:
    fig = px.line(df, y=column, labels={"index": "Row"})
    fig.update_traces(line_color=ACCENT)
    return _style(fig, height=380)
