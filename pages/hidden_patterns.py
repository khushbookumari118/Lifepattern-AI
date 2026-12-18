"""Module 5: Hidden Pattern Discovery page for LifePattern AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.analytics import discover_hidden_patterns
from modules.config import MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.theme import render_kpi_card, render_page_header
from modules.visualization import (
    plot_day_of_week_performance,
    plot_habit_comparison,
)


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render Hidden Pattern Discovery insights computed strictly from statistical metrics."""
    render_page_header(
        "Hidden Pattern Discovery",
        "Uncover top vs bottom days, weekday effects, routine consistency, weekly shifts, and statistical anomalies.",
        badge="PATTERN ENGINE",
    )

    patterns = discover_hidden_patterns(df)
    if not patterns.get("sufficient"):
        st.warning(patterns.get("message", "Not enough records to discover patterns."))
        return

    dow_df = patterns["dow_summary"]
    best_dow = dow_df.loc[dow_df["avg_productivity"].idxmax()]
    worst_dow = dow_df.loc[dow_df["avg_productivity"].idxmin()]
    top_day = patterns["top_days"].iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Routine Consistency",
            f"{patterns['overall_consistency_score']} / 100",
            "Based on habit Coefficient of Variation (CV)",
        )
    with c2:
        render_kpi_card(
            "Peak Day of Week",
            f"{best_dow['day_name']}",
            f"Avg productivity: {best_dow['avg_productivity']}/100",
        )
    with c3:
        render_kpi_card(
            "Lowest Day of Week",
            f"{worst_dow['day_name']}",
            f"Avg productivity: {worst_dow['avg_productivity']}/100 (Best day: {pd.to_datetime(top_day['date']).strftime('%Y-%m-%d')})",
        )

    st.markdown("---")

    col_left, col_right = st.columns([1.05, 1.0])
    with col_left:
        st.plotly_chart(
            plot_habit_comparison(patterns["habit_comparison"], dark_mode=dark_mode),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            plot_day_of_week_performance(dow_df, dark_mode=dark_mode),
            use_container_width=True,
        )

    st.subheader(f"Habits on High vs Low Productivity Days ({patterns['group_label']})")
    st.dataframe(patterns["habit_comparison"], use_container_width=True, hide_index=True)

    c_top, c_low = st.columns(2)
    with c_top:
        st.subheader("Most Productive Days")
        top_disp = patterns["top_days"].copy()
        top_disp["date"] = pd.to_datetime(top_disp["date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(top_disp, use_container_width=True, hide_index=True)
    with c_low:
        st.subheader("Least Productive Days")
        bot_disp = patterns["bottom_days"].copy()
        bot_disp["date"] = pd.to_datetime(bot_disp["date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(bot_disp, use_container_width=True, hide_index=True)

    c_cons, c_anom = st.columns([1.0, 1.1])
    with c_cons:
        st.subheader("Routine Consistency by Habit")
        st.dataframe(patterns["consistency_df"], use_container_width=True, hide_index=True)
    with c_anom:
        st.subheader("Unusual Lifestyle Patterns (|Z-Score| >= 2.0)")
        anomalies = patterns["anomalies"]
        if anomalies.empty:
            st.info("No extreme statistical outliers (|Z| >= 2.0) detected in this period.")
        else:
            st.dataframe(anomalies.head(15), use_container_width=True, hide_index=True)

    st.subheader("Weekly Productivity Changes")
    weekly = patterns["weekly_trends"][
        ["week_start", "days_logged", "productivity_score", "productivity_change", "sleep_hours", "screen_time_hours"]
    ].rename(
        columns={
            "week_start": "Week Starting",
            "days_logged": "Days",
            "productivity_score": "Avg Productivity",
            "productivity_change": "Change vs Prior Week",
            "sleep_hours": "Avg Sleep (h)",
            "screen_time_hours": "Avg Screen (h)",
        }
    )
    st.dataframe(weekly, use_container_width=True, hide_index=True)
    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
