"""Module 6: Machine Learning Productivity Prediction page for LifePattern AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.config import COLUMN_SPECS_MAP, MEDICAL_AND_CAUSATION_DISCLAIMER
from modules.ml_model import (
    predict_from_inputs,
    train_and_evaluate_models,
)
from modules.theme import render_page_header
from modules.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
)


def render(df: pd.DataFrame, *, dark_mode: bool = False, is_demo_data: bool = False) -> None:
    """Render ML model training, evaluation comparison, feature importance, and What-If simulator."""
    render_page_header(
        "Productivity Prediction (Scikit-Learn)",
        "Train and evaluate Linear Regression and Random Forest models with strict split-before-fit pipelines.",
        badge="MACHINE LEARNING",
    )

    with st.expander("Modeling Settings & Leakage Safeguards", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            split_strategy = st.selectbox(
                "Train / Test Split Strategy",
                options=["chronological", "random"],
                format_func=lambda s: "Chronological (Recommended)" if s == "chronological" else "Random 80/20 Split",
                help="Chronological split evaluates the model on the most recent unseen days to avoid temporal leakage.",
            )
        with c2:
            test_pct = st.slider("Test Set Size (%)", min_value=15, max_value=30, value=20, step=5)
        with c3:
            include_tasks = st.checkbox(
                "Include `tasks_completed` feature",
                value=False,
                help="Off by default so predictions rely strictly on pre-outcome lifestyle inputs rather than end-of-day task counts.",
            )

    result = train_and_evaluate_models(
        df,
        test_size=test_pct / 100.0,
        split_strategy=split_strategy,
        include_tasks=include_tasks,
    )

    if not result.sufficient_data:
        st.warning(result.status_message)
        return

    if result.reliability_tier == "low_sample_caution":
        st.warning(result.status_message)
    else:
        st.success(result.status_message + f" Best test RMSE model: **{result.best_model_name}**.")

    st.subheader("1. Model Performance Comparison (Held-Out Test Set)")
    st.dataframe(result.metrics_table, use_container_width=True, hide_index=True)

    if result.cv_summary:
        cv_cols = st.columns(len(result.cv_summary))
        for col_widget, (label, val) in zip(cv_cols, result.cv_summary.items()):
            col_widget.metric(label, f"{val:.2f} pts")

    st.caption(
        "MAE = average absolute error in productivity points (lower is better). "
        "RMSE penalizes large errors. R² closer to 1.0 indicates stronger fit; comparing Train R² vs Test R² checks for overfitting."
    )

    c_pred, c_imp = st.columns([1.25, 1.0])
    with c_pred:
        st.plotly_chart(
            plot_actual_vs_predicted(result.predictions_df, dark_mode=dark_mode),
            use_container_width=True,
        )
    with c_imp:
        st.plotly_chart(
            plot_feature_importance(result.rf_importance_df, dark_mode=dark_mode),
            use_container_width=True,
        )

    with st.expander("Inspect Linear Regression Standardized Coefficients & Test Predictions"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Linear Regression Standardized Coefficients**")
            st.dataframe(result.lr_coefficients_df, use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("**Test Set Actual vs Predicted Table**")
            disp = result.predictions_df.copy()
            disp["date"] = pd.to_datetime(disp["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(disp, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("2. Interactive What-If Productivity Estimator")
    st.caption(
        "Adjust hypothetical daily habits below to estimate expected productivity using your trained model. "
        "Predictions reflect historical patterns in your data, not guaranteed causal outcomes."
    )

    selected_model_name = st.radio(
        "Model for estimation",
        options=["Random Forest Regressor", "Linear Regression (Baseline)"],
        index=0 if result.best_model_name == "Random Forest Regressor" else 1,
        horizontal=True,
    )

    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    s1, s2, s3 = st.columns(3)
    with s1:
        sleep_in = st.slider("Sleep Duration (hrs)", 3.0, 12.0, float(df["sleep_hours"].median()), 0.25)
        study_in = st.slider("Study / Work Hours", 0.0, 14.0, float(df["study_work_hours"].median()), 0.25)
        screen_in = st.slider("Screen Time (hrs)", 0.0, 12.0, float(df["screen_time_hours"].median()), 0.25)
    with s2:
        ex_in = st.slider("Exercise (min)", 0, 180, int(round(df["exercise_minutes"].median())), 5)
        water_in = st.slider("Water Intake (L)", 0.5, 6.0, float(df["water_intake_liters"].median()), 0.1)
        break_in = st.slider("Break Duration (min)", 0, 180, int(round(df["break_minutes"].median())), 5)
    with s3:
        mood_in = st.slider("Mood Score (1–10)", 1, 10, int(round(df["mood_score"].median())), 1)
        day_label = st.selectbox("Day of Week", options=day_names, index=2)
        tasks_in = (
            st.slider("Tasks Completed", 0, 25, int(round(df["tasks_completed"].median())), 1)
            if include_tasks
            else int(round(df["tasks_completed"].median()))
        )

    dow_idx = day_names.index(day_label)
    sim_inputs = {
        "sleep_hours": sleep_in,
        "study_work_hours": study_in,
        "screen_time_hours": screen_in,
        "exercise_minutes": ex_in,
        "water_intake_liters": water_in,
        "break_minutes": break_in,
        "mood_score": mood_in,
        "tasks_completed": tasks_in,
        "day_of_week": dow_idx,
        "is_weekend": 1 if dow_idx >= 5 else 0,
    }
    pred_score = predict_from_inputs(
        result.trained_models[selected_model_name],
        result.feature_names,
        sim_inputs,
    )
    avg_actual = float(df["productivity_score"].mean())
    delta_vs_avg = pred_score - avg_actual
    st.metric(
        label=f"Estimated Productivity Score ({selected_model_name})",
        value=f"{pred_score:.1f} / 100",
        delta=f"{delta_vs_avg:+.1f} vs your historical avg ({avg_actual:.1f})",
    )
    st.caption(MEDICAL_AND_CAUSATION_DISCLAIMER)
