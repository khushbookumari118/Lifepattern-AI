"""Module 2: Daily Lifestyle Data Entry page for LifePattern AI."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from database.db import delete_record, insert_record, record_exists
from modules.config import COLUMN_SPECS_MAP
from modules.data_cleaning import validate_single_record
from modules.theme import render_page_header


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render the Daily Tracker form and record management table."""
    render_page_header(
        "Daily Lifestyle Tracker",
        "Log your daily routine metrics with automatic validation and duplicate-date protection.",
        badge="SQLITE STORAGE",
    )

    with st.form("daily_entry_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            entry_date = st.date_input("Date", value=date.today())
            sleep_hours = st.number_input(
                "Sleep Duration (hours)",
                min_value=0.0,
                max_value=24.0,
                value=float(COLUMN_SPECS_MAP["sleep_hours"].default_val),
                step=0.25,
            )
            study_work_hours = st.number_input(
                "Study / Work Hours",
                min_value=0.0,
                max_value=24.0,
                value=float(COLUMN_SPECS_MAP["study_work_hours"].default_val),
                step=0.25,
            )
        with col2:
            screen_time_hours = st.number_input(
                "Leisure Screen Time (hours)",
                min_value=0.0,
                max_value=24.0,
                value=float(COLUMN_SPECS_MAP["screen_time_hours"].default_val),
                step=0.25,
            )
            exercise_minutes = st.number_input(
                "Exercise Duration (minutes)",
                min_value=0,
                max_value=600,
                value=int(COLUMN_SPECS_MAP["exercise_minutes"].default_val),
                step=5,
            )
            water_intake_liters = st.number_input(
                "Water Intake (litres)",
                min_value=0.0,
                max_value=15.0,
                value=float(COLUMN_SPECS_MAP["water_intake_liters"].default_val),
                step=0.1,
            )
        with col3:
            break_minutes = st.number_input(
                "Break Duration (minutes)",
                min_value=0,
                max_value=480,
                value=int(COLUMN_SPECS_MAP["break_minutes"].default_val),
                step=5,
            )
            tasks_completed = st.number_input(
                "Tasks Completed",
                min_value=0,
                max_value=100,
                value=int(COLUMN_SPECS_MAP["tasks_completed"].default_val),
                step=1,
            )
            mood_score = st.slider("Mood Score (1–10)", min_value=1, max_value=10, value=7)
            productivity_score = st.slider("Productivity Score (1–100)", min_value=1, max_value=100, value=75)

        overwrite = st.checkbox(
            "Overwrite if a record for this date already exists",
            value=False,
            help="Prevents accidental duplicate daily entries unless explicitly checked.",
        )
        submitted = st.form_submit_button("Save Daily Record", type="primary", use_container_width=True)

    if submitted:
        date_str = entry_date.isoformat()
        payload = {
            "date": date_str,
            "sleep_hours": sleep_hours,
            "study_work_hours": study_work_hours,
            "screen_time_hours": screen_time_hours,
            "exercise_minutes": exercise_minutes,
            "water_intake_liters": water_intake_liters,
            "break_minutes": break_minutes,
            "tasks_completed": tasks_completed,
            "mood_score": mood_score,
            "productivity_score": productivity_score,
        }
        errors = validate_single_record(payload)
        if errors:
            for err in errors:
                st.error(err)
        elif record_exists(date_str) and not overwrite:
            st.warning(
                f"A record for **{date_str}** already exists in the database. "
                "Check **Overwrite if a record for this date already exists** above to update it."
            )
        else:
            ok, msg = insert_record(payload, is_synthetic=False, overwrite=overwrite)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    st.markdown("---")
    st.subheader("Logged Records Manager")
    if df.empty:
        st.info("No records stored yet.")
        return

    display_df = df.sort_values("date", ascending=False).copy()
    display_df["date"] = pd.to_datetime(display_df["date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(display_df.head(25), use_container_width=True, hide_index=True)

    with st.expander("Delete a specific daily record"):
        available_dates = display_df["date"].tolist()
        del_date = st.selectbox("Select date to delete", options=available_dates)
        if st.button("Delete Selected Record", type="secondary"):
            if delete_record(del_date):
                st.success(f"Deleted record for {del_date}.")
                st.rerun()
            else:
                st.error("Record could not be deleted.")
