"""Module 4: Exploratory Data Analysis (EDA) page for LifePattern AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.analytics import (
    compute_correlations,
    compute_descriptive_stats,
    compute_trends,
    explain_variable_relationship,
)
from modules.config import COLUMN_SPECS_MAP, FEATURE_COLS, MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.theme import render_page_header
from modules.visualization import (
    plot_correlation_heatmap,
    plot_feature_vs_productivity,
    plot_productivity_trend,
    plot_weekly_or_monthly_trend,
)


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render statistical EDA summaries, trends, correlations, and chart explanations."""
    render_page_header(
        "Exploratory Data Analysis (EDA)",
        "Inspect statistical distributions, daily/weekly/monthly trends, and bivariate habit correlations.",
        badge="STATISTICAL EDA",
    )

    if df.empty or len(df) < 3:
        st.warning("Log or load at least 3 days of lifestyle records to run Exploratory Data Analysis.")
        return

    st.subheader("1. Descriptive Statistics (Mean, Median, Std Dev)")
    stats_df = compute_descriptive_stats(df)
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.subheader("2. Daily, Weekly & Monthly Trends")
    trends = compute_trends(df)
    tab_d, tab_w, tab_m = st.tabs(["Daily Trend", "Weekly Trend", "Monthly Trend"])
    with tab_d:
        st.plotly_chart(
            plot_productivity_trend(trends["daily"], dark_mode=dark_mode),
            use_container_width=True,
        )
        st.caption(
            "Tracks day-by-day productivity alongside a 7-day rolling average to smooth short-term fluctuations."
        )
    with tab_w:
        st.plotly_chart(
            plot_weekly_or_monthly_trend(
                trends["weekly"], "week_start", "Weekly Productivity & Sleep Averages", dark_mode=dark_mode
            ),
            use_container_width=True,
        )
        st.dataframe(trends["weekly"], use_container_width=True, hide_index=True)
    with tab_m:
        st.plotly_chart(
            plot_weekly_or_monthly_trend(
                trends["monthly"], "month_label", "Monthly Productivity & Sleep Averages", dark_mode=dark_mode
            ),
            use_container_width=True,
        )
        st.dataframe(trends["monthly"], use_container_width=True, hide_index=True)

    st.subheader("3. Correlation Matrix & Ranked Associations")
    corr_method = st.radio(
        "Correlation Method",
        options=["pearson", "spearman"],
        horizontal=True,
        format_func=lambda m: "Pearson (Linear)" if m == "pearson" else "Spearman (Rank / Monotonic)",
    )
    corr_matrix, ranked_corr = compute_correlations(df, method=corr_method)

    c_heat, c_tbl = st.columns([1.25, 1.0])
    with c_heat:
        st.plotly_chart(
            plot_correlation_heatmap(corr_matrix, dark_mode=dark_mode),
            use_container_width=True,
        )
    with c_tbl:
        st.markdown("**Associations Ranked by Strength (vs Productivity)**")
        st.dataframe(
            ranked_corr[["Habit / Metric", "Correlation (r)", "p-value", "Strength", "Direction"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Values closer to +1.0 indicate positive co-movement; closer to -1.0 indicate inverse co-movement. "
            "Statistical correlation does not prove causation."
        )

    st.subheader("4. Key Habit vs Productivity Relationships")
    core_pairs = [
        "sleep_hours",
        "screen_time_hours",
        "exercise_minutes",
        "study_work_hours",
        "mood_score",
    ]
    for i in range(0, len(core_pairs), 2):
        cols = st.columns(2)
        for j, col_widget in enumerate(cols):
            idx = i + j
            if idx >= len(core_pairs):
                break
            metric_col = core_pairs[idx]
            with col_widget:
                st.plotly_chart(
                    plot_feature_vs_productivity(df, metric_col, dark_mode=dark_mode),
                    use_container_width=True,
                )
                st.markdown(explain_variable_relationship(df, metric_col))

    with st.expander("Explore Additional Variables (Water Intake, Break Duration, Tasks Completed)"):
        extra_col = st.selectbox(
            "Choose variable",
            options=[c for c in FEATURE_COLS if c not in core_pairs],
            format_func=lambda c: COLUMN_SPECS_MAP[c].label,
        )
        st.plotly_chart(
            plot_feature_vs_productivity(df, extra_col, dark_mode=dark_mode),
            use_container_width=True,
        )
        st.markdown(explain_variable_relationship(df, extra_col))

    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
