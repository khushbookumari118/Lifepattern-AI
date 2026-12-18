"""Module 9: Weekly, Monthly, and Full-Period Reports & Exports page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.config import MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.report_generator import (
    assemble_report_bundle,
    export_report_csv_bytes,
    export_report_pdf_bytes,
    filter_period_dataframe,
)
from modules.theme import render_kpi_card, render_page_header
from modules.visualization import plot_productivity_trend


def render(
    df: pd.DataFrame,
    *,
    dark_mode: bool = False,
    is_demo_data: bool = False,
    api_key: str | None = None,
) -> None:
    """Render structured Weekly/Monthly reports with PDF and CSV download buttons."""
    render_page_header(
        "Reports & Actionable Insights",
        "Generate structured weekly, monthly, or full-period reports and export them as PDF or CSV.",
        badge="PDF & CSV EXPORTS",
    )

    if df.empty:
        st.warning("No records available to generate a report.")
        return

    period_choice = st.selectbox(
        "Select Report Window",
        options=["Weekly (Last 7 Days)", "Monthly (Last 30 Days)", "Full History"],
    )
    df_period, period_label = filter_period_dataframe(df, period_choice)

    if df_period.empty:
        st.warning("No records fall inside the selected window.")
        return

    cache_key = f"report_bundle::{period_label}::{len(df_period)}::{is_demo_data}"
    if st.button("Generate / Refresh Report", type="primary") or cache_key not in st.session_state:
        with st.spinner("Compiling statistics and narrative..."):
            st.session_state[cache_key] = assemble_report_bundle(
                df_period,
                period_label,
                is_demo_data=is_demo_data,
                api_key=api_key,
            )

    bundle = st.session_state[cache_key]
    kpis = bundle["kpis"]

    st.subheader(bundle["period_label"])
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Days in Period", f"{kpis['total_days']}")
    with c2:
        render_kpi_card("Avg Productivity", f"{kpis['avg_productivity']}/100")
    with c3:
        render_kpi_card("Avg Sleep", f"{kpis['avg_sleep']} hrs")
    with c4:
        render_kpi_card("Avg Screen Time", f"{kpis['avg_screen']} hrs")

    st.plotly_chart(
        plot_productivity_trend(bundle["records_df"], dark_mode=dark_mode),
        use_container_width=True,
    )

    col_stat, col_corr = st.columns(2)
    with col_stat:
        st.markdown("**Habit Summary Table**")
        st.dataframe(bundle["stats_df"], use_container_width=True, hide_index=True)
    with col_corr:
        st.markdown("**Associations with Productivity**")
        if bundle["ranked_corr"].empty:
            st.info("Need at least 3 days in this window to calculate correlations.")
        else:
            st.dataframe(
                bundle["ranked_corr"][["Habit / Metric", "Correlation (r)", "Strength", "Direction"]],
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")
    st.subheader(f"Narrative & Recommendations ({bundle['narrative']['source']})")
    st.markdown(bundle["narrative"]["narrative_md"])

    st.markdown("---")
    st.subheader("Download Report")
    dl1, dl2 = st.columns(2)
    with dl1:
        pdf_bytes = export_report_pdf_bytes(bundle)
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="lifepattern_ai_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with dl2:
        csv_bytes = export_report_csv_bytes(bundle)
        st.download_button(
            label="Download CSV Report",
            data=csv_bytes,
            file_name="lifepattern_ai_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
