from __future__ import annotations

import re
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils.validator import column_profile, score_label

ACCENT = colors.HexColor("#4F46E5")
INK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
LINE = colors.HexColor("#E2E8F0")
SOFT = colors.HexColor("#F8FAFC")
TONES = {
    "good": colors.HexColor("#059669"),
    "info": colors.HexColor("#4F46E5"),
    "warn": colors.HexColor("#D97706"),
    "bad": colors.HexColor("#DC2626"),
}


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=24, leading=28, textColor=INK, alignment=TA_LEFT,
                                spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=11, textColor=MUTED,
                              spaceAfter=14),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, textColor=INK, spaceBefore=16, spaceAfter=8),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=10, leading=15,
                               textColor=INK),
        "bullet": ParagraphStyle("bl", parent=base["BodyText"], fontSize=10, leading=15,
                                 textColor=INK, leftIndent=14, bulletIndent=2,
                                 spaceAfter=3),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontSize=8.5, leading=11,
                               textColor=INK),
        "kpi_l": ParagraphStyle("kl", parent=base["Normal"], fontSize=8, textColor=MUTED),
        "kpi_v": ParagraphStyle("kv", parent=base["Normal"], fontName="Helvetica-Bold",
                                fontSize=17, leading=21, textColor=INK),
    }


def _kpi_table(items, st):
    cells = [
        [Paragraph(label.upper(), st["kpi_l"]), Paragraph(str(value), st["kpi_v"])]
        for label, value in items
    ]
    # Lay out as 3 columns x 2 rows of stacked label/value cells
    grid = [
        [[c[0], c[1]] for c in cells[i:i + 3]]
        for i in range(0, len(cells), 3)
    ]
    t = Table(grid, colWidths=[57 * mm] * 3)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    return t


def _data_table(header, rows, col_widths, st):
    data = [[Paragraph(f"<b>{escape(str(h))}</b>", st["cell"]) for h in header]]
    for row in rows:
        data.append([Paragraph(escape(str(v)), st["cell"]) for v in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _markdown_to_flowables(text: str, st):
    """Render the small Markdown subset produced by the AI summary."""
    flow = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(line))
        if line.startswith("#"):
            flow.append(Paragraph(escape(line.lstrip("# ").strip()), st["h2"]))
        elif line[:2] in ("- ", "* "):
            flow.append(Paragraph(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(line[2:])),
                                  st["bullet"], bulletText="•"))
        else:
            flow.append(Paragraph(safe, st["body"]))
    return flow


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "InsightForge AI  |  Data analysis report")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf(
    df: pd.DataFrame,
    quality: dict,
    score: float,
    insights: list[dict],
    dataset_name: str = "Dataset",
    ai_summary: str = "",
    include_stats: bool = True,
) -> bytes:
    """Build the report in memory and return the PDF bytes."""
    st = _styles()
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=22 * mm,
        title="InsightForge AI report", author="InsightForge AI",
    )
    label, tone = score_label(score)
    story = [
        Paragraph("Data analysis report", st["title"]),
        Paragraph(
            f"{escape(dataset_name)}  |  Generated {datetime.now():%d %B %Y, %H:%M}",
            st["sub"],
        ),
        _kpi_table([
            ("Rows", f"{quality['rows']:,}"),
            ("Columns", quality["columns"]),
            ("Quality score", f"{score:g}% ({label})"),
            ("Missing values", f"{quality['missing']:,}"),
            ("Duplicate rows", f"{quality['duplicates']:,}"),
            ("Numeric columns", quality["numeric"]),
        ], st),
    ]

    if ai_summary:
        story.append(Paragraph("Executive summary", st["h2"]))
        story += _markdown_to_flowables(ai_summary, st)

    story.append(Paragraph("Key findings", st["h2"]))
    for item in insights:
        style = ParagraphStyle("f", parent=st["bullet"], bulletColor=TONES.get(item["tone"], ACCENT),
                               bulletFontSize=12)
        story.append(Paragraph(escape(item["text"]), style, bulletText="\u2022"))

    story.append(Paragraph("Column profile", st["h2"]))
    prof = column_profile(df)
    story.append(_data_table(
        ["Column", "Type", "Missing", "Missing %", "Unique"],
        prof.values.tolist(),
        [62 * mm, 30 * mm, 24 * mm, 26 * mm, 24 * mm], st,
    ))

    numeric = df.select_dtypes(include="number")
    if include_stats and not numeric.empty:
        d = numeric.describe().T.round(2)[["count", "mean", "std", "min", "50%", "max"]]
        d.columns = ["Count", "Mean", "Std", "Min", "Median", "Max"]
        rows = [[idx, *vals] for idx, vals in zip(d.index, d.values.tolist())]
        story.append(KeepTogether([
            Paragraph("Statistical summary", st["h2"]),
            _data_table(["Column", *d.columns], rows,
                        [44 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm], st),
        ]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
