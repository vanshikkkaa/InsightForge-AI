# InsightForge AI

Turn a messy CSV or Excel file into a clean, explored and documented dataset: profile its quality, fix common problems, explore it visually, ask questions in plain English and export a PDF report.

**Live demo:** https://reportflow-ai-bezxbsue8ahbpjjqwspidd.streamlit.app/

![Overview](assets/screenshots/overview.png)

## Features

| Tab | What it does |
| --- | --- |
| **Overview** | Row, column, missing and duplicate counts, a 0-100 quality score and a per-column profile. |
| **Explore** | Distributions with box plots, IQR outlier detection, correlation heatmap, scatter explorer, category breakdowns and missing-value chart. |
| **Clean** | Trim whitespace, fill gaps (mean, median or most frequent), remove duplicates, with a before/after comparison and CSV download. Cleaned data becomes active across every tab. |
| **AI insights** | Rule-based findings computed from your data (no API needed) plus an AI-written executive summary. |
| **Ask your data** | Chat with your dataset. Answers are grounded in a statistical profile of the *whole* dataset, not just a few preview rows. |
| **Report** | A professional PDF with KPIs, findings, column profile and statistics. |

| | |
| --- | --- |
| ![Explore](assets/screenshots/explore.png) | ![Clean](assets/screenshots/clean.png) |
| ![AI insights](assets/screenshots/insights.png) | ![Chat](assets/screenshots/chat.png) |

## Quick start

```bash
git clone https://github.com/vanshikkkaa/InsightForge-AI.git
cd InsightForge-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No data handy? Click **Use sample dataset** in the sidebar.

### Enabling the AI features

The app works without a key. The executive summary and chat need an [OpenRouter](https://openrouter.ai/keys) API key:

```bash
cp .env.example .env     # then edit .env and paste your key
```

On Streamlit Community Cloud, add `OPENROUTER_API_KEY` under **Settings > Secrets** instead. The default model is a free one and can be rate-limited; set `OPENROUTER_MODEL` to use another.

## Project structure

```
app.py                  Streamlit app (layout and tab logic)
ui.py                   UI components: KPI grid, callouts, page header
assets/styles.css       Theme and component styles
.streamlit/config.toml  Base theme colors
sample_data/            Example dirty dataset
utils/
  loader.py             CSV / Excel loading (encoding fallback)
  validator.py          Quality metrics, score and column profile
  cleaner.py            Cleaning steps and pipeline
  insights.py           Rule-based findings and outlier detection
  charts.py             Plotly charts with a shared theme
  llm.py                OpenRouter client and dataset profiling
  pdf_generator.py      In-memory PDF report (ReportLab)
```

## How the quality score works

`score = 100 - (missing cells + duplicate rows x columns) / total cells x 100`, floored at 0. It rewards completeness and uniqueness; it does not judge whether values are *correct*.

## Roadmap

- Authentication and saved sessions
- Multi-dataset comparison
- Scheduled reports
- Basic ML baselines (regression / classification)
- Unit tests for the cleaning and scoring logic

## Author

**Vanshika Jain** - [github.com/vanshikkkaa](https://github.com/vanshikkkaa)
