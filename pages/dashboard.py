"""Module 1: Home Dashboard page for LifePattern AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.analytics import (
    compute_correlations,
    compute_dashboard_kpis,
    compute_trends,
)
from modules.config import MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.theme import render_kpi_card, render_page_header
from modules.visualization import (
    plot_productivity_trend,
    plot_weekly_or_monthly_trend,
)


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render the Home Dashboard view."""
    badge = "SYNTHETIC SAMPLE DATA (120 DAYS)" if is_demo_data else "PERSONAL LIFESTYLE LOGS"
    render_page_header(
        "LifePattern AI — Personal Lifestyle Dashboard",
        "Track daily habits, uncover statistical productivity patterns, and turn your routine data into clear insights.",
        badge=badge,
    )

    if is_demo_data:
        st.info(
            "You are currently exploring the **synthetic 120-day demo dataset**. "
            "It is computer-generated for demonstration and does not represent real-world or clinical research."
        )

    if df.empty:
        st.warning(
            "No lifestyle records are loaded yet. Log your first day in **Daily Tracker**, "
            "upload a CSV/Excel file in **Upload Dataset**, or load the 120-day synthetic demo dataset from the sidebar."
        )
        return

    kpis = compute_dashboard_kpis(df)
    trends = compute_trends(df)
    _, ranked_corr = compute_correlations(df)

    # Top row KPI cards
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Total Days Tracked",
            f"{kpis['total_days']} days",
            f"{kpis['date_min']} to {kpis['date_max']}",
        )
    with c2:
        delta = kpis["productivity_delta_7d"]
        delta_txt = (
            f"Last 7d: {kpis['recent_7d_productivity']}/100 ({delta:+.1f} vs prior 7d)"
            if delta is not None
            else f"Last 7d avg: {kpis['recent_7d_productivity']}/100"
        )
        render_kpi_card("Avg Productivity Score", f"{kpis['avg_productivity']} / 100", delta_txt)
    with c3:
        render_kpi_card("Avg Sleep Duration", f"{kpis['avg_sleep']} hrs", f"Avg mood: {kpis['avg_mood']}/10")

    c4, c5, c6 = st.columns(3)
    with c4:
        render_kpi_card("Avg Study / Work", f"{kpis['avg_study']} hrs", f"Avg tasks: {kpis['avg_tasks']}/day")
    with c5:
        render_kpi_card("Avg Screen Time", f"{kpis['avg_screen']} hrs", f"Avg breaks: {kpis['avg_breaks']} min")
    with c6:
        render_kpi_card("Avg Exercise", f"{kpis['avg_exercise']} min", f"Avg water: {kpis['avg_water']} L/day")

    st.markdown("---")

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.plotly_chart(
            plot_productivity_trend(trends["daily"], dark_mode=dark_mode),
            use_container_width=True,
        )
    with col_right:
        weekly_df = trends["weekly"]
        st.plotly_chart(
            plot_weekly_or_monthly_trend(
                weekly_df.tail(10),
                "week_start",
                "Weekly Performance Summary (Latest 10 Weeks)",
                dark_mode=dark_mode,
            ),
            use_container_width=True,
        )

    col_a, col_b = st.columns([1.0, 1.2])
    with col_a:
        st.subheader("Top Observed Associations")
        if ranked_corr.empty:
            st.info("Log at least 3 days to compute correlations.")
        else:
            display_corr = ranked_corr[["Habit / Metric", "Correlation (r)", "Strength", "Direction"]].head(5)
            st.dataframe(display_corr, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Weekly Summary Table (Latest 6 Weeks)")
        if not weekly_df.empty:
            recent_weeks = weekly_df.tail(6)[
                [
                    "week_start",
                    "days_logged",
                    "productivity_score",
                    "productivity_change",
                    "sleep_hours",
                    "study_work_hours",
                    "screen_time_hours",
                ]
            ].rename(
                columns={
                    "week_start": "Week Starting",
                    "days_logged": "Days",
                    "productivity_score": "Avg Prod",
                    "productivity_change": "WoW Delta",
                    "sleep_hours": "Sleep (h)",
                    "study_work_hours": "Study/Work (h)",
                    "screen_time_hours": "Screen (h)",
                }
            )
            st.dataframe(recent_weeks, use_container_width=True, hide_index=True)

    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
