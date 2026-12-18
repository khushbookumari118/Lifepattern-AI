"""LifePattern AI — Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from database.db import (
    bulk_insert_dataframe,
    clear_records,
    get_record_counts,
    init_db,
    load_records,
)
from modules.gemini_ai import is_gemini_configured
from modules.sample_data import ensure_sample_dataset
from modules.theme import inject_theme_css
from pages import (
    ai_assistant,
    daily_tracker,
    dashboard,
    data_analytics,
    hidden_patterns,
    predictions,
    reports,
    upload_data,
)

st.set_page_config(
    page_title="LifePattern AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _bootstrap_initial_state() -> None:
    """Initialize SQLite and ensure synthetic demo data exists on first run if DB is empty."""
    init_db()
    sample_df = ensure_sample_dataset(num_days=120)
    counts = get_record_counts()
    if counts["total"] == 0 and not st.session_state.get("lp_demo_dismissed", False):
        bulk_insert_dataframe(sample_df, is_synthetic=True, overwrite_duplicates=False)


def main() -> None:
    _bootstrap_initial_state()

    if "lp_dark_mode" not in st.session_state:
        st.session_state["lp_dark_mode"] = False
    if "lp_gemini_key" not in st.session_state:
        st.session_state["lp_gemini_key"] = ""

    with st.sidebar:
        st.markdown("## 📊 LifePattern AI")
        st.caption("Personal Lifestyle Analytics & ML")

        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Daily Tracker",
                "Upload Dataset",
                "Data Analytics",
                "Hidden Patterns",
                "Productivity Prediction",
                "Gemini AI Assistant",
                "Reports and Insights",
            ],
        )

        st.markdown("---")
        dark_mode = st.toggle("Dark Mode", value=st.session_state["lp_dark_mode"])
        st.session_state["lp_dark_mode"] = dark_mode

        counts = get_record_counts()
        data_scope = st.radio(
            "Active Dataset View",
            options=["All Stored Records", "Personal Records Only"],
            help="Switch to 'Personal Records Only' once you log or upload your own data to exclude synthetic demo rows.",
        )

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("Load Demo", use_container_width=True, help="Load 120-day synthetic sample data"):
                sample_df = ensure_sample_dataset(num_days=120)
                bulk_insert_dataframe(sample_df, is_synthetic=True, overwrite_duplicates=True)
                st.session_state["lp_demo_dismissed"] = False
                st.rerun()
        with col_btn2:
            if st.button("Clear Demo", use_container_width=True, help="Remove synthetic demo records"):
                clear_records(only_synthetic=True)
                st.session_state["lp_demo_dismissed"] = True
                st.rerun()

        st.caption(
            f"Stored: **{counts['user']}** personal | **{counts['synthetic']}** synthetic"
        )

        st.markdown("---")
        with st.expander("Gemini API Settings"):
            session_key = st.text_input(
                "Session GEMINI_API_KEY",
                value=st.session_state["lp_gemini_key"],
                type="password",
                help="Stored only in current browser session memory. For permanent setup, add GEMINI_API_KEY to .env.",
            )
            st.session_state["lp_gemini_key"] = session_key
            ok, msg = is_gemini_configured(session_key)
            if ok:
                st.success("Gemini Ready")
            else:
                st.info("API key not set")

    inject_theme_css(dark_mode=dark_mode)

    include_synthetic = data_scope == "All Stored Records"
    df = load_records(include_synthetic=include_synthetic)
    is_demo_data = bool((not df.empty) and df["is_synthetic"].any())
    api_key = st.session_state.get("lp_gemini_key") or None

    if page == "Home Dashboard":
        dashboard.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Daily Tracker":
        daily_tracker.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Upload Dataset":
        upload_data.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Data Analytics":
        data_analytics.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Hidden Patterns":
        hidden_patterns.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Productivity Prediction":
        predictions.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data)
    elif page == "Gemini AI Assistant":
        ai_assistant.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data, api_key=api_key)
    elif page == "Reports and Insights":
        reports.render(df, dark_mode=dark_mode, is_demo_data=is_demo_data, api_key=api_key)


if __name__ == "__main__":
    main()
