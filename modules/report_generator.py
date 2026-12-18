"""Weekly, monthly, and custom-period report generation (PDF and CSV exports)."""

from __future__ import annotations

import io
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from modules.analytics import (
    build_ai_context_summary,
    compute_correlations,
    compute_dashboard_kpis,
    compute_descriptive_stats,
    discover_hidden_patterns,
    prepare_time_features,
)
from modules.config import MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.gemini_ai import generate_report_narrative
from modules.visualization import build_matplotlib_report_chart


def filter_period_dataframe(df: pd.DataFrame, period_type: str) -> tuple[pd.DataFrame, str]:
    """Slice DataFrame to Weekly (latest 7 days), Monthly (latest 30 days), or Full History."""
    if df.empty:
        return df.copy(), "No Data"

    ordered = prepare_time_features(df)
    max_date = ordered["date"].max()

    if period_type == "Weekly (Last 7 Days)":
        cutoff = max_date - pd.Timedelta(days=6)
        sliced = ordered[ordered["date"] >= cutoff].copy()
        label = f"Weekly Report ({cutoff.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')})"
    elif period_type == "Monthly (Last 30 Days)":
        cutoff = max_date - pd.Timedelta(days=29)
        sliced = ordered[ordered["date"] >= cutoff].copy()
        label = f"Monthly Report ({cutoff.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')})"
    else:
        sliced = ordered.copy()
        label = (
            f"Full Period Report ({ordered['date'].min().strftime('%Y-%m-%d')} "
            f"to {max_date.strftime('%Y-%m-%d')})"
        )
    return sliced, label


def assemble_report_bundle(
    df_period: pd.DataFrame,
    period_label: str,
    *,
    is_demo_data: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Compute all structured report tables and AI/statistical narrative for a period."""
    kpis = compute_dashboard_kpis(df_period)
    stats_df = compute_descriptive_stats(df_period)
    _, ranked_corr = compute_correlations(df_period)
    patterns = discover_hidden_patterns(df_period)
    context_payload = build_ai_context_summary(df_period, is_demo_data=is_demo_data)
    narrative = generate_report_narrative(context_payload, period_label, api_key=api_key)

    return {
        "period_label": period_label,
        "is_demo_data": is_demo_data,
        "kpis": kpis,
        "stats_df": stats_df,
        "ranked_corr": ranked_corr,
        "patterns": patterns,
        "narrative": narrative,
        "records_df": df_period,
    }


def export_report_csv_bytes(bundle: dict[str, Any]) -> bytes:
    """Create a structured CSV download combining period summary metrics and daily records."""
    buf = io.StringIO()
    kpis = bundle["kpis"]
    buf.write(f"# LifePattern AI - {bundle['period_label']}\n")
    buf.write(
        f"# Dataset Source: {'SYNTHETIC SAMPLE DATA' if bundle['is_demo_data'] else 'USER LOGGED DATA'}\n"
    )
    buf.write(f"# Generated At: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    buf.write(f"# Total Days: {kpis['total_days']} | Avg Productivity: {kpis['avg_productivity']}/100 | Avg Sleep: {kpis['avg_sleep']} hrs\n")
    buf.write(f"# {MEDICAL_AND_CAUSATION_DISCLAIMER}\n\n")

    records = bundle["records_df"].copy()
    if "date" in records.columns:
        records["date"] = pd.to_datetime(records["date"]).dt.strftime("%Y-%m-%d")
    export_cols = [
        c
        for c in [
            "date",
            "sleep_hours",
            "study_work_hours",
            "screen_time_hours",
            "exercise_minutes",
            "water_intake_liters",
            "break_minutes",
            "tasks_completed",
            "mood_score",
            "productivity_score",
        ]
        if c in records.columns
    ]
    records[export_cols].to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _pdf_safe(text: str) -> str:
    """Normalize Unicode punctuation so built-in FPDF core fonts never fail."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00b2": "^2",
        "\u00d7": "x",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def export_report_pdf_bytes(bundle: dict[str, Any]) -> bytes:
    """Render a clean, formatted PDF report with KPIs, chart, correlations, and narrative."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.epw

    # Header
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(
        usable_w,
        10,
        _pdf_safe("LifePattern AI - Personal Lifestyle Analytics Report"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 116, 139)
    source_tag = "SYNTHETIC DEMO DATA" if bundle["is_demo_data"] else "USER TRACKED DATA"
    pdf.cell(
        usable_w,
        6,
        _pdf_safe(
            f"{bundle['period_label']}  |  Source: {source_tag}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    # Disclaimer banner
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(51, 65, 85)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(usable_w, 5, _pdf_safe(MEDICAL_AND_CAUSATION_DISCLAIMER), fill=True)
    pdf.ln(4)

    # Performance Summary
    kpis = bundle["kpis"]
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(15, 23, 42)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 8, "1. Performance Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    summary_lines = [
        f"Total Days Tracked: {kpis['total_days']}",
        f"Average Productivity Score: {kpis['avg_productivity']} / 100",
        f"Average Sleep Duration: {kpis['avg_sleep']} hrs/day",
        f"Average Study / Work: {kpis['avg_study']} hrs/day",
        f"Average Leisure Screen Time: {kpis['avg_screen']} hrs/day",
        f"Average Exercise Duration: {kpis['avg_exercise']} min/day",
        f"Average Mood Rating: {kpis['avg_mood']} / 10",
    ]
    for line in summary_lines:
        pdf.set_x(pdf.l_margin)
        pdf.cell(usable_w, 6, _pdf_safe(f"  - {line}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Chart Image (Matplotlib)
    records_df = bundle["records_df"]
    if len(records_df) >= 2:
        chart_bytes = build_matplotlib_report_chart(records_df)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(chart_bytes)
            tmp_path = Path(tmp.name)
        try:
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_x(pdf.l_margin)
            pdf.cell(usable_w, 8, "2. Productivity & Sleep Visual Overview", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.image(str(tmp_path), x=pdf.l_margin, w=usable_w)
            pdf.ln(4)
        finally:
            tmp_path.unlink(missing_ok=True)

    # Top Correlations
    ranked_corr = bundle["ranked_corr"]
    if not ranked_corr.empty:
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            usable_w,
            8,
            "3. Habit Associations with Productivity (Pearson r)",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font("Helvetica", "", 9.5)
        for _, row in ranked_corr.head(6).iterrows():
            line = (
                f"  - {row['Habit / Metric']}: r = {row['Correlation (r)']:+.3f} "
                f"({row['Strength']} {row['Direction']}, p={row['p-value']:.4f})"
            )
            pdf.set_x(pdf.l_margin)
            pdf.cell(usable_w, 5.5, _pdf_safe(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    # Narrative (Gemini or statistical fallback)
    narrative_info = bundle["narrative"]
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_x(pdf.l_margin)
    pdf.cell(
        usable_w,
        8,
        _pdf_safe(f"4. Key Findings & Recommendations ({narrative_info['source']})"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 9.5)
    clean_md = narrative_info["narrative_md"].replace("### ", "").replace("**", "")
    for paragraph in clean_md.splitlines():
        line = paragraph.strip()
        if not line:
            pdf.ln(2)
            continue
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 5.2, _pdf_safe(line))

    raw_output = pdf.output()
    return bytes(raw_output)
