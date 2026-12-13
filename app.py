from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="InsightForge AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

import ui  # noqa: E402  (must come after set_page_config)
from utils import charts  # noqa: E402
from utils.cleaner import clean_dataset  # noqa: E402
from utils.insights import generate_insights, outlier_table  # noqa: E402
from utils.llm import LLMError, ask_dataset, generate_summary, is_configured  # noqa: E402
from utils.loader import load_file  # noqa: E402
from utils.pdf_generator import generate_pdf  # noqa: E402
from utils.validator import column_profile, data_quality, quality_score, score_label  # noqa: E402

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "student_performance_dirty.csv"
TONE_COLORS = {"good": "#059669", "info": "#4F46E5", "warn": "#D97706", "bad": "#DC2626"}
SUGGESTIONS = [
    "Summarize this dataset",
    "Which columns have missing values?",
    "Which features relate most to each other?",
    "Is this data ready for machine learning?",
]

ui.inject_css()


# --------------------------------------------------------------------------
# Data loading and state
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def read_dataset(name: str, data: bytes):
    buf = BytesIO(data)
    buf.name = name
    return load_file(buf)


def reset_derived_state() -> None:
    for key in ("cleaned_df", "clean_log", "clean_before", "summary", "pdf", "messages"):
        st.session_state.pop(key, None)
    st.session_state["version"] = "Original"


def apply_cleaning() -> None:
    """Button callback: runs before the next script run, so widget state can be set."""
    ss = st.session_state
    cleaned, log = clean_dataset(
        ss["_original_df"],
        trim=ss.get("opt_trim", False),
        dedupe=ss.get("opt_dedupe", False),
        numeric_fill=ss.get("opt_numeric", "none"),
        text_fill=ss.get("opt_text", False),
        drop_remaining=ss.get("opt_drop", False),
    )
    ss["clean_before"] = (quality_score(ss["_original_df"]), data_quality(ss["_original_df"]))
    ss["cleaned_df"], ss["clean_log"] = cleaned, log
    ss["version"] = "Cleaned"
    ss.pop("summary", None)
    ss.pop("pdf", None)


def revert_cleaning() -> None:
    for key in ("cleaned_df", "clean_log", "clean_before", "summary", "pdf"):
        st.session_state.pop(key, None)
    st.session_state["version"] = "Original"


def request_sample() -> None:
    st.session_state["use_sample"] = True


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    ui.brand()
    ui.side_label("Dataset")
    uploaded = st.file_uploader(
        "Upload a dataset", type=["csv", "xlsx"], label_visibility="collapsed",
        key="upload",
    )
    if uploaded is None:
        st.button("Use sample dataset", on_click=request_sample, width="stretch")

# Resolve the data source
source_name, source_bytes = None, None
if uploaded is not None:
    st.session_state["use_sample"] = False
    source_name, source_bytes = uploaded.name, uploaded.getvalue()
elif st.session_state.get("use_sample") and SAMPLE_PATH.exists():
    source_name, source_bytes = SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()

if source_name is None:
    with st.sidebar:
        ui.side_label("AI features")
        ui.status_dot("OpenRouter key detected" if is_configured() else "No API key set", is_configured())
    ui.landing()
    ui.footer()
    st.stop()

# Reset derived state whenever the dataset changes
signature = (source_name, len(source_bytes))
if st.session_state.get("_signature") != signature:
    reset_derived_state()
    st.session_state["_signature"] = signature

try:
    original_df = read_dataset(source_name, source_bytes)
except Exception as exc:  # unreadable file
    st.error(f"Could not read this file: {exc}")
    st.stop()

st.session_state["_original_df"] = original_df
has_cleaned = "cleaned_df" in st.session_state

with st.sidebar:
    ui.side_label("Active data")
    if has_cleaned:
        st.radio("Data version", ["Original", "Cleaned"], key="version",
                 horizontal=True, label_visibility="collapsed")
    df = st.session_state["cleaned_df"] if (has_cleaned and st.session_state.get("version") == "Cleaned") else original_df
    using_cleaned = df is not original_df
    ui.side_rows([
        ("File", source_name if len(source_name) < 26 else source_name[:23] + "..."),
        ("Rows", f"{len(df):,}"),
        ("Columns", df.shape[1]),
        ("Version", "Cleaned" if using_cleaned else "Original"),
    ])
    ui.side_label("AI features")
    ui.status_dot("OpenRouter key detected" if is_configured() else "No API key set", is_configured())

quality = data_quality(df)
score = quality_score(df)
score_text, score_tone = score_label(score)
insights = generate_insights(df, score)
numeric_cols = df.select_dtypes(include="number").columns.tolist()
category_cols = [c for c in df.columns if c not in numeric_cols]
stem = Path(source_name).stem

ui.page_head(
    source_name,
    "Review quality, explore patterns and export your findings.",
    chips=[("Rows", f"{len(df):,}"), ("Columns", df.shape[1]),
           ("Quality", f"{score:g}%"), ("Version", "Cleaned" if using_cleaned else "Original")],
)

tab_overview, tab_explore, tab_clean, tab_ai, tab_chat, tab_report = st.tabs(
    ["Overview", "Explore", "Clean", "AI insights", "Ask your data", "Report"]
)


# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------

with tab_overview:
    cells = df.shape[0] * df.shape[1]
    miss_pct = quality["missing"] / cells * 100 if cells else 0
    ui.kpi_grid([
        ("Rows", f"{quality['rows']:,}", "records", ""),
        ("Columns", quality["columns"], "features", ""),
        ("Missing", f"{quality['missing']:,}", f"{miss_pct:.1f}% of cells",
         "good" if quality["missing"] == 0 else "warn"),
        ("Duplicates", f"{quality['duplicates']:,}", "repeated rows",
         "good" if quality["duplicates"] == 0 else "warn"),
        ("Numeric", quality["numeric"], "columns", ""),
        ("Categorical", quality["categorical"], "columns", ""),
    ])

    left, right = st.columns([1, 2], gap="medium")
    with left:
        with st.container(border=True):
            ui.section("Quality score", "Completeness and uniqueness combined")
            st.plotly_chart(charts.quality_ring(score, TONE_COLORS[score_tone]),
                            width="stretch", config={"displayModeBar": False})
            st.markdown(
                f'<div class="score-label {score_tone}">{score_text}</div>'
                f'<div class="score-text">{quality["missing"]:,} missing values and '
                f'{quality["duplicates"]:,} duplicate rows reduce the score.</div>',
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            ui.section("Column profile", "Type, completeness and cardinality for every column")
            st.dataframe(
                column_profile(df), hide_index=True, width="stretch", height=300,
                column_config={
                    "Missing %": st.column_config.ProgressColumn(
                        "Missing %", min_value=0, max_value=100, format="%.1f%%"),
                },
            )

    with st.container(border=True):
        ui.section("Data preview", "Scroll to inspect the full dataset")
        st.dataframe(df, width="stretch", height=320)


# --------------------------------------------------------------------------
# Explore
# --------------------------------------------------------------------------

with tab_explore:
    if numeric_cols:
        with st.container(border=True):
            ui.section("Distribution", "Histogram with a box plot to show spread and outliers")
            selected = st.selectbox("Numeric column", numeric_cols, key="dist_col")
            c1, c2 = st.columns([3, 2], gap="medium")
            with c1:
                st.plotly_chart(charts.distribution_chart(df, selected), width="stretch",
                                config={"displayModeBar": False})
            with c2:
                st.caption("Outliers per column (IQR rule)")
                out_tbl = outlier_table(df)
                if out_tbl.empty:
                    ui.callout("No outliers detected.", "good")
                else:
                    st.dataframe(out_tbl, hide_index=True, width="stretch")

    if len(numeric_cols) > 1:
        with st.container(border=True):
            ui.section("Correlation", "Pearson correlation between numeric columns")
            st.plotly_chart(charts.correlation_heatmap(df), width="stretch",
                            config={"displayModeBar": False})

        with st.container(border=True):
            ui.section("Relationship explorer", "Compare two numeric columns")
            a, b, c = st.columns(3)
            x = a.selectbox("X axis", numeric_cols, key="sc_x")
            y = b.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols) - 1), key="sc_y")
            color_options = ["None"] + [col for col in category_cols if df[col].nunique() <= 10]
            color = c.selectbox("Color by", color_options, key="sc_color")
            st.plotly_chart(
                charts.scatter_chart(df, x, y, None if color == "None" else color),
                width="stretch", config={"displayModeBar": False})

    miss_fig = charts.missing_chart(df)
    if category_cols or miss_fig is not None:
        left, right = st.columns(2, gap="medium")
        with left:
            if category_cols:
                with st.container(border=True):
                    ui.section("Category breakdown", "Most common values in a text column")
                    cat = st.selectbox("Categorical column", category_cols, key="cat_col")
                    st.plotly_chart(charts.category_chart(df, cat), width="stretch",
                                    config={"displayModeBar": False})
        with right:
            with st.container(border=True):
                ui.section("Missing values", "Share of empty cells per column")
                if miss_fig is None:
                    ui.callout("No missing values found.", "good")
                else:
                    st.plotly_chart(miss_fig, width="stretch", config={"displayModeBar": False})

    if not numeric_cols:
        ui.callout("This dataset has no numeric columns, so numeric charts are hidden.", "info")


# --------------------------------------------------------------------------
# Clean
# --------------------------------------------------------------------------

with tab_clean:
    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        with st.container(border=True):
            ui.section("Cleaning steps", "Choose what to apply, in one pass")
            st.checkbox("Trim whitespace in text columns", key="opt_trim")
            st.checkbox("Remove duplicate rows", key="opt_dedupe")
            st.radio("Missing numeric values", ["none", "mean", "median"],
                     format_func=lambda v: {"none": "Leave as is", "mean": "Fill with mean",
                                            "median": "Fill with median"}[v],
                     key="opt_numeric")
            st.checkbox("Fill missing text with most frequent value", key="opt_text")
            st.checkbox("Drop rows that still contain missing values", key="opt_drop")
            st.button("Apply cleaning", type="primary", on_click=apply_cleaning, width="stretch")
            if has_cleaned:
                st.button("Revert to original", on_click=revert_cleaning, width="stretch")

    with right:
        with st.container(border=True):
            ui.section("Result", "Compare the dataset before and after cleaning")
            if not has_cleaned:
                ui.callout("Select steps and apply them to see the impact here.", "info")
            else:
                cleaned = st.session_state["cleaned_df"]
                before_score, before_q = st.session_state["clean_before"]
                after_q, after_score = data_quality(cleaned), quality_score(cleaned)
                ui.kpi_grid([
                    ("Quality", f"{after_score:g}%", f"was {before_score:g}%", "good" if after_score >= before_score else "bad"),
                    ("Rows", f"{after_q['rows']:,}", f"was {before_q['rows']:,}", ""),
                    ("Missing", f"{after_q['missing']:,}", f"was {before_q['missing']:,}", ""),
                    ("Duplicates", f"{after_q['duplicates']:,}", f"was {before_q['duplicates']:,}", ""),
                ], cols=4)
                for line in st.session_state["clean_log"] or ["No steps were selected."]:
                    ui.callout(line, "info")
                st.download_button(
                    "Download cleaned CSV", cleaned.to_csv(index=False).encode("utf-8"),
                    f"{stem}_cleaned.csv", "text/csv", type="primary",
                )
                ui.callout("The cleaned data is now active across every tab. "
                           "Switch back any time from the sidebar.", "good")
    if has_cleaned:
        with st.container(border=True):
            ui.section("Cleaned data preview")
            st.dataframe(st.session_state["cleaned_df"], width="stretch", height=300)


# --------------------------------------------------------------------------
# AI insights
# --------------------------------------------------------------------------

with tab_ai:
    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(border=True):
            ui.section("Automatic findings", "Computed directly from your data")
            for item in insights:
                ui.callout(item["text"], item["tone"])

    with right:
        with st.container(border=True):
            ui.section("Executive summary", "A written summary generated by AI")
            if not is_configured():
                ui.callout("Add OPENROUTER_API_KEY to a .env file (or Streamlit secrets) "
                           "to enable AI-written summaries.", "info")
            else:
                if st.button("Generate summary", type="primary", key="gen_summary"):
                    with st.spinner("Analyzing your dataset..."):
                        try:
                            st.session_state["summary"] = generate_summary(df, quality, score)
                            st.session_state.pop("pdf", None)
                        except LLMError as exc:
                            st.error(str(exc))
                if st.session_state.get("summary"):
                    st.markdown(st.session_state["summary"])


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------

with tab_chat:
    with st.container(border=True):
        ui.section("Ask your data", "Questions are answered from a statistical profile of the full dataset")
        if st.session_state.get("messages") and st.button("Clear chat", key="clear_chat"):
            st.session_state["messages"] = []
            st.rerun()

        if not is_configured():
            ui.callout("Add OPENROUTER_API_KEY to a .env file (or Streamlit secrets) "
                       "to chat with your data.", "info")
        else:
            messages = st.session_state.setdefault("messages", [])
            if not messages:
                cols = st.columns(len(SUGGESTIONS))
                for col, text in zip(cols, SUGGESTIONS):
                    if col.button(text, key=f"sg_{text}", width="stretch"):
                        messages.append({"role": "user", "content": text})
                        st.rerun()

            for m in messages:
                with st.chat_message(m["role"]):
                    (st.error if m.get("error") else st.markdown)(m["content"])

            # A user message without an answer yet: get one, then redraw in order.
            if messages and messages[-1]["role"] == "user":
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        history = [{"role": m["role"], "content": m["content"]}
                                   for m in messages[:-1] if not m.get("error")]
                        try:
                            reply = {"role": "assistant",
                                     "content": ask_dataset(df, messages[-1]["content"], history)}
                        except LLMError as exc:
                            reply = {"role": "assistant", "content": str(exc), "error": True}
                messages.append(reply)
                st.rerun()

            if prompt := st.chat_input("Ask a question about your dataset"):
                messages.append({"role": "user", "content": prompt})
                st.rerun()


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

with tab_report:
    with st.container(border=True):
        ui.section("PDF report", "A shareable summary of quality, findings and column statistics")
        include_stats = st.checkbox("Include statistical summary", value=True, key="rep_stats")
        has_summary = bool(st.session_state.get("summary"))
        include_ai = st.checkbox(
            "Include AI executive summary", value=has_summary, disabled=not has_summary,
            key="rep_ai",
            help=None if has_summary else "Generate a summary in the AI insights tab first.",
        )
        if st.button("Build report", type="primary", key="build_pdf"):
            with st.spinner("Building PDF..."):
                try:
                    st.session_state["pdf"] = generate_pdf(
                        df, quality, score, insights,
                        dataset_name=source_name,
                        ai_summary=st.session_state.get("summary", "") if include_ai else "",
                        include_stats=include_stats,
                    )
                except Exception as exc:
                    st.error(f"Could not build the report: {exc}")
        if st.session_state.get("pdf"):
            ui.callout("Your report is ready.", "good")
            st.download_button(
                "Download PDF", st.session_state["pdf"], f"{stem}_report.pdf",
                "application/pdf", type="primary", key="dl_pdf",
            )

ui.footer()
