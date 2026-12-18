"""Module 3: CSV/Excel Dataset Upload, Inspection, Cleaning, and Template Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import bulk_insert_dataframe, clear_records
from modules.data_cleaning import (
    clean_lifestyle_dataframe,
    get_template_csv_bytes,
    inspect_raw_dataframe,
    load_uploaded_file,
)
from modules.theme import render_page_header


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render the CSV/Excel Upload and Data Cleaning workflow."""
    render_page_header(
        "Upload & Clean Lifestyle Dataset",
        "Import CSV or Excel logs, inspect missing values and duplicate dates, and preview cleaned records before saving.",
        badge="CSV & EXCEL INGESTION",
    )

    col_dl, col_info = st.columns([1.0, 2.0])
    with col_dl:
        st.download_button(
            label="Download Sample CSV Template",
            data=get_template_csv_bytes(),
            file_name="lifepattern_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_info:
        st.caption(
            "Required columns: `date`, `sleep_hours`, `study_work_hours`, `screen_time_hours`, "
            "`exercise_minutes`, `water_intake_liters`, `break_minutes`, `tasks_completed`, "
            "`mood_score`, `productivity_score`. Common header variations (e.g. `water_intake_litres`) are auto-mapped."
        )

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Your file is processed locally and validated before storage.",
    )

    if uploaded_file is None:
        return

    try:
        raw_df = load_uploaded_file(uploaded_file, uploaded_file.name)
    except Exception as exc:
        st.error(f"Could not read `{uploaded_file.name}`: {exc}")
        return

    if raw_df.empty:
        st.warning("The uploaded file has 0 rows.")
        return

    inspection = inspect_raw_dataframe(raw_df)

    st.subheader("1. Raw File Inspection")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", inspection["row_count"])
    m2.metric("Missing Cells", sum(inspection["missing_counts"].values()))
    m3.metric("Exact Duplicate Rows", inspection["exact_duplicates"])
    m4.metric("Duplicate Dates", inspection["duplicate_dates"])

    with st.expander("Preview Raw Uploaded Data & Missing Values Breakdown", expanded=True):
        st.dataframe(raw_df.head(20), use_container_width=True, hide_index=True)
        missing_df = pd.DataFrame(
            [
                {"Column": col, "Missing Values": cnt}
                for col, cnt in inspection["missing_counts"].items()
            ]
        )
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    if inspection["missing_required_columns"]:
        st.error(
            "Missing required columns after header normalization: "
            + ", ".join(inspection["missing_required_columns"])
        )
        return

    st.subheader("2. Cleaning Configuration")
    opt1, opt2 = st.columns(2)
    with opt1:
        missing_strategy = st.selectbox(
            "Missing Habit Values Strategy",
            options=["median", "drop"],
            format_func=lambda x: "Impute with column median (Recommended)" if x == "median" else "Drop rows with missing habit values",
        )
    with opt2:
        dup_keep = st.selectbox(
            "Duplicate Date Handling",
            options=["last", "first"],
            format_func=lambda x: "Keep latest row for duplicate dates" if x == "last" else "Keep first row for duplicate dates",
        )

    try:
        cleaned_df, report = clean_lifestyle_dataframe(
            raw_df,
            missing_strategy=missing_strategy,
            duplicate_keep=dup_keep,
        )
    except Exception as exc:
        st.error(f"Cleaning failed: {exc}")
        return

    st.subheader("3. Cleaned Preview Before Analysis")
    st.success(
        f"Cleaned dataset ready: **{report.cleaned_rows} valid row(s)** retained out of {report.original_rows} raw row(s)."
    )
    for warn in report.warnings:
        st.info(warn)

    preview_clean = cleaned_df.copy()
    preview_clean["date"] = preview_clean["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(preview_clean.head(25), use_container_width=True, hide_index=True)

    st.subheader("4. Save to Database")
    save_mode = st.radio(
        "Import behavior for matching dates",
        options=["skip", "overwrite", "replace_all"],
        format_func={
            "skip": "Append new dates only (skip dates already in database)",
            "overwrite": "Upsert (update matching dates, insert new dates)",
            "replace_all": "Replace existing database records with this cleaned dataset",
        }.get,
    )

    if st.button("Save Cleaned Dataset to SQLite", type="primary"):
        if save_mode == "replace_all":
            clear_records(only_synthetic=False)
        stats_res = bulk_insert_dataframe(
            cleaned_df,
            is_synthetic=False,
            overwrite_duplicates=(save_mode in {"overwrite", "replace_all"}),
        )
        st.success(
            f"Import complete — Inserted: {stats_res['inserted']}, "
            f"Updated: {stats_res['updated']}, Skipped: {stats_res['skipped']}."
        )
        st.rerun()
