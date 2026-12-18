"""Module 7 & 8: Gemini AI Lifestyle Analyst and Chat with Your Data page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.analytics import build_ai_context_summary
from modules.config import MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.gemini_ai import (
    chat_with_data,
    generate_insight_summary,
    is_gemini_configured,
)
from modules.ml_model import train_and_evaluate_models
from modules.theme import render_page_header


def render(
    df: pd.DataFrame,
    *,
    dark_mode: bool = False,
    is_demo_data: bool = False,
    api_key: str | None = None,
) -> None:
    """Render AI Lifestyle Analyst summaries and interactive Chat with Your Data."""
    render_page_header(
        "Gemini AI Lifestyle Analyst & Chat",
        "Plain-language explanations, weekly plans, and Q&A grounded strictly in Python-computed statistics.",
        badge="GOOGLE GENAI SDK",
    )

    configured, status_msg = is_gemini_configured(api_key)
    if not configured:
        st.warning(status_msg + " You can enter a key temporarily in the sidebar API settings.")

    ml_summary = None
    if len(df) >= 15:
        ml_res = train_and_evaluate_models(df)
        if ml_res.sufficient_data:
            ml_summary = {
                "best_model": ml_res.best_model_name,
                "metrics": ml_res.metrics_table.to_dict(orient="records"),
                "top_features": ml_res.rf_importance_df.head(4).to_dict(orient="records"),
            }

    context_payload = build_ai_context_summary(
        df,
        is_demo_data=is_demo_data,
        ml_summary=ml_summary,
    )

    with st.expander("View Computed Python Analytics Sent to Gemini (No Fabricated Numbers)"):
        st.json(context_payload)

    st.subheader("1. One-Click AI Lifestyle Insights")
    btn_cols = st.columns(5)
    mode_map = [
        ("Overview", "overview"),
        ("Weekly Summary", "weekly_summary"),
        ("Explain Correlations", "correlations"),
        ("Pattern Insights", "patterns"),
        ("7-Day Action Plan", "weekly_plan"),
    ]
    for col_widget, (label, mode_key) in zip(btn_cols, mode_map):
        if col_widget.button(label, use_container_width=True, disabled=not configured):
            with st.spinner(f"Generating {label}..."):
                st.session_state["ai_analyst_output"] = generate_insight_summary(
                    context_payload, mode=mode_key, api_key=api_key
                )
                st.session_state["ai_analyst_title"] = label

    if "ai_analyst_output" in st.session_state and st.session_state["ai_analyst_output"]:
        st.markdown(f"**{st.session_state.get('ai_analyst_title', 'AI Analysis')}**")
        st.markdown(st.session_state["ai_analyst_output"])

    st.markdown("---")
    st.subheader("2. Chat With Your Data")

    if "lp_chat_history" not in st.session_state:
        st.session_state["lp_chat_history"] = []

    quick_questions = [
        "Why was my productivity low this week?",
        "Which habit has the strongest relationship with my productivity?",
        "Am I spending too much time on screens?",
        "How can I improve my routine?",
        "Compare my current week with the previous week.",
    ]

    st.caption("Quick prompts:")
    q_cols = st.columns(len(quick_questions))
    selected_quick: str | None = None
    for idx, (q_col, q_text) in enumerate(zip(q_cols, quick_questions)):
        if q_col.button(q_text, key=f"quick_q_{idx}", use_container_width=True):
            selected_quick = q_text

    if st.button("Clear Chat History", type="secondary"):
        st.session_state["lp_chat_history"] = []
        st.rerun()

    for msg in st.session_state["lp_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about your lifestyle data...")
    prompt_to_send = selected_quick or user_input

    if prompt_to_send:
        st.session_state["lp_chat_history"].append({"role": "user", "content": prompt_to_send})
        with st.chat_message("user"):
            st.markdown(prompt_to_send)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your statistics..."):
                answer = chat_with_data(
                    context_payload,
                    st.session_state["lp_chat_history"][:-1],
                    prompt_to_send,
                    api_key=api_key,
                )
            st.markdown(answer)
        st.session_state["lp_chat_history"].append({"role": "assistant", "content": answer})

    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
