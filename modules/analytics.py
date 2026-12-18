"""Statistical EDA, trend aggregation, correlation, and pattern discovery engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from modules.config import COLUMN_SPECS_MAP, FEATURE_COLS, NUMERIC_COLS


def prepare_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a chronologically sorted copy with calendar and rolling helper columns."""
    if df.empty:
        return df.copy()

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)
    out["day_name"] = out["date"].dt.day_name()
    out["day_of_week"] = out["date"].dt.day_of_week
    out["is_weekend"] = out["day_of_week"] >= 5
    out["week_start"] = (out["date"] - pd.to_timedelta(out["day_of_week"], unit="D")).dt.strftime(
        "%Y-%m-%d"
    )
    out["month_label"] = out["date"].dt.strftime("%Y-%m")
    out["rolling_7d_productivity"] = (
        out["productivity_score"].rolling(window=7, min_periods=1).mean().round(2)
    )
    return out


def compute_dashboard_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level KPI summary metrics and recent 7-day comparison."""
    if df.empty:
        return {
            "total_days": 0,
            "avg_productivity": 0.0,
            "avg_sleep": 0.0,
            "avg_study": 0.0,
            "avg_screen": 0.0,
            "avg_exercise": 0.0,
            "avg_mood": 0.0,
            "avg_water": 0.0,
            "avg_breaks": 0.0,
            "avg_tasks": 0.0,
            "recent_7d_productivity": None,
            "prev_7d_productivity": None,
            "productivity_delta_7d": None,
            "date_min": None,
            "date_max": None,
        }

    ordered = prepare_time_features(df)
    n = len(ordered)
    recent_7 = ordered.tail(7)
    prev_7 = ordered.iloc[-14:-7] if n >= 14 else pd.DataFrame()

    recent_avg = float(recent_7["productivity_score"].mean())
    prev_avg = float(prev_7["productivity_score"].mean()) if not prev_7.empty else None
    delta_7d = round(recent_avg - prev_avg, 2) if prev_avg is not None else None

    return {
        "total_days": int(n),
        "avg_productivity": round(float(ordered["productivity_score"].mean()), 2),
        "avg_sleep": round(float(ordered["sleep_hours"].mean()), 2),
        "avg_study": round(float(ordered["study_work_hours"].mean()), 2),
        "avg_screen": round(float(ordered["screen_time_hours"].mean()), 2),
        "avg_exercise": round(float(ordered["exercise_minutes"].mean()), 1),
        "avg_mood": round(float(ordered["mood_score"].mean()), 2),
        "avg_water": round(float(ordered["water_intake_liters"].mean()), 2),
        "avg_breaks": round(float(ordered["break_minutes"].mean()), 1),
        "avg_tasks": round(float(ordered["tasks_completed"].mean()), 2),
        "recent_7d_productivity": round(recent_avg, 2),
        "prev_7d_productivity": round(prev_avg, 2) if prev_avg is not None else None,
        "productivity_delta_7d": delta_7d,
        "date_min": ordered["date"].min().strftime("%Y-%m-%d"),
        "date_max": ordered["date"].max().strftime("%Y-%m-%d"),
    }


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, std, min, max, and IQR for every numeric metric."""
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for col in NUMERIC_COLS:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        spec = COLUMN_SPECS_MAP[col]
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        rows.append(
            {
                "Metric": spec.label,
                "Column": col,
                "Unit": spec.unit,
                "Count": int(len(series)),
                "Mean": round(float(series.mean()), 2),
                "Median": round(float(series.median()), 2),
                "Std Dev": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
                "Min": round(float(series.min()), 2),
                "Max": round(float(series.max()), 2),
                "IQR": round(q75 - q25, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_trends(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Aggregate daily, weekly, and monthly summaries for trend charts and tables."""
    if df.empty:
        empty = pd.DataFrame()
        return {"daily": empty, "weekly": empty, "monthly": empty}

    ordered = prepare_time_features(df)
    agg_cols = {
        "productivity_score": "mean",
        "sleep_hours": "mean",
        "study_work_hours": "mean",
        "screen_time_hours": "mean",
        "exercise_minutes": "mean",
        "water_intake_liters": "mean",
        "break_minutes": "mean",
        "tasks_completed": "mean",
        "mood_score": "mean",
        "date": "count",
    }

    weekly = (
        ordered.groupby("week_start", as_index=False)
        .agg(agg_cols)
        .rename(columns={"date": "days_logged"})
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    weekly["productivity_change"] = weekly["productivity_score"].diff().round(2)

    monthly = (
        ordered.groupby("month_label", as_index=False)
        .agg(agg_cols)
        .rename(columns={"date": "days_logged"})
        .sort_values("month_label")
        .reset_index(drop=True)
    )

    for frame in (weekly, monthly):
        for col in NUMERIC_COLS:
            frame[col] = frame[col].round(2)

    return {"daily": ordered, "weekly": weekly, "monthly": monthly}


def _correlation_strength_label(r: float) -> str:
    abs_r = abs(r)
    if abs_r >= 0.7:
        return "strong"
    if abs_r >= 0.4:
        return "moderate"
    if abs_r >= 0.2:
        return "weak-to-moderate"
    return "very weak"


def compute_correlations(
    df: pd.DataFrame, method: str = "pearson"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return full correlation matrix and ranked feature-vs-productivity table with p-values."""
    if df.empty or len(df) < 3:
        return pd.DataFrame(), pd.DataFrame()

    corr_matrix = df[NUMERIC_COLS].corr(method=method).round(3)
    ranked_rows: list[dict[str, Any]] = []

    target = pd.to_numeric(df["productivity_score"], errors="coerce")
    for col in FEATURE_COLS:
        x = pd.to_numeric(df[col], errors="coerce")
        valid = pd.concat([x, target], axis=1).dropna()
        if len(valid) < 3 or valid[col].nunique() < 2 or valid["productivity_score"].nunique() < 2:
            r_val, p_val = 0.0, 1.0
        else:
            if method == "spearman":
                r_val, p_val = stats.spearmanr(valid[col], valid["productivity_score"])
            else:
                r_val, p_val = stats.pearsonr(valid[col], valid["productivity_score"])
        r_val = float(0.0 if np.isnan(r_val) else r_val)
        p_val = float(1.0 if np.isnan(p_val) else p_val)
        direction = "positive" if r_val > 0.05 else ("negative" if r_val < -0.05 else "near-zero")
        ranked_rows.append(
            {
                "Habit / Metric": COLUMN_SPECS_MAP[col].label,
                "Column": col,
                "Correlation (r)": round(r_val, 3),
                "Abs |r|": round(abs(r_val), 3),
                "p-value": round(p_val, 4),
                "Strength": _correlation_strength_label(r_val),
                "Direction": direction,
            }
        )

    ranked_df = pd.DataFrame(ranked_rows).sort_values("Abs |r|", ascending=False).reset_index(drop=True)
    return corr_matrix, ranked_df


def explain_variable_relationship(df: pd.DataFrame, col: str) -> str:
    """Generate a plain-language, strictly data-grounded explanation for a variable vs productivity."""
    if df.empty or len(df) < 5 or col not in df.columns:
        return "Insufficient records (need at least 5 days) to summarize this relationship reliably."

    spec = COLUMN_SPECS_MAP[col]
    valid = df[[col, "productivity_score"]].dropna()
    if len(valid) < 5 or valid[col].nunique() < 2:
        return f"Not enough variation in {spec.label} to measure an association with productivity."

    r_val, p_val = stats.pearsonr(valid[col], valid["productivity_score"])
    r_val = float(0.0 if np.isnan(r_val) else r_val)
    strength = _correlation_strength_label(r_val)
    direction = "positive" if r_val > 0.05 else ("negative" if r_val < -0.05 else "very weak / flat")

    median_val = float(valid[col].median())
    low_group = valid[valid[col] <= median_val]["productivity_score"]
    high_group = valid[valid[col] > median_val]["productivity_score"]

    split_text = ""
    if not low_group.empty and not high_group.empty:
        split_text = (
            f" Days above the median ({median_val:.1f} {spec.unit}) averaged "
            f"{high_group.mean():.1f}/100 productivity vs {low_group.mean():.1f}/100 on days at or below median."
        )

    extra_note = ""
    if col == "sleep_hours":
        mid_sleep = valid[(valid["sleep_hours"] >= 7.0) & (valid["sleep_hours"] <= 8.5)]["productivity_score"]
        short_sleep = valid[valid["sleep_hours"] < 6.5]["productivity_score"]
        if not mid_sleep.empty and not short_sleep.empty:
            extra_note = (
                f" Specifically, 7.0–8.5 hr sleep days averaged {mid_sleep.mean():.1f}/100 "
                f"compared with {short_sleep.mean():.1f}/100 when sleeping under 6.5 hrs."
            )

    sig_note = "statistically notable (p < 0.05)" if p_val < 0.05 else f"not statistically significant (p = {p_val:.3f})"
    return (
        f"Across {len(valid)} logged days, **{spec.label}** shows a **{strength} {direction}** linear "
        f"association with productivity (r = {r_val:+.2f}, {sig_note}).{split_text}{extra_note} "
        f"This reflects an observed pattern in your logs, not proven causation."
    )


def discover_hidden_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistical pattern insights: extremes, top/bottom habits, weekday effects, anomalies, consistency."""
    if df.empty:
        return {"sufficient": False, "message": "No records available."}

    ordered = prepare_time_features(df)
    n = len(ordered)
    if n < 7:
        return {
            "sufficient": False,
            "message": f"Only {n} day(s) logged. Log at least 7 days to unlock pattern discovery.",
            "days_logged": n,
        }

    # Most & least productive days
    top_days = ordered.nlargest(min(5, n), "productivity_score")[
        ["date", "day_name", "productivity_score", "sleep_hours", "study_work_hours", "screen_time_hours", "exercise_minutes", "mood_score"]
    ].copy()
    bottom_days = ordered.nsmallest(min(5, n), "productivity_score")[
        ["date", "day_name", "productivity_score", "sleep_hours", "study_work_hours", "screen_time_hours", "exercise_minutes", "mood_score"]
    ].copy()

    # Day of week breakdown
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_summary = (
        ordered.groupby("day_name", as_index=False)
        .agg(
            days=("date", "count"),
            avg_productivity=("productivity_score", "mean"),
            avg_sleep=("sleep_hours", "mean"),
            avg_study=("study_work_hours", "mean"),
            avg_screen=("screen_time_hours", "mean"),
        )
    )
    dow_summary["day_order"] = dow_summary["day_name"].map({d: i for i, d in enumerate(weekday_order)})
    dow_summary = dow_summary.sort_values("day_order").drop(columns=["day_order"]).reset_index(drop=True)
    for c in ["avg_productivity", "avg_sleep", "avg_study", "avg_screen"]:
        dow_summary[c] = dow_summary[c].round(2)

    # Top quartile vs bottom quartile habits
    q75 = ordered["productivity_score"].quantile(0.75)
    q25 = ordered["productivity_score"].quantile(0.25)
    high_df = ordered[ordered["productivity_score"] >= q75]
    low_df = ordered[ordered["productivity_score"] <= q25]
    group_label = "Top 25% vs Bottom 25%"
    if len(high_df) < 3 or len(low_df) < 3 or q75 == q25:
        med = ordered["productivity_score"].median()
        high_df = ordered[ordered["productivity_score"] >= med]
        low_df = ordered[ordered["productivity_score"] < med]
        group_label = "Above Median vs Below Median"

    habit_comparison_rows: list[dict[str, Any]] = []
    for col in FEATURE_COLS:
        spec = COLUMN_SPECS_MAP[col]
        high_mean = float(high_df[col].mean()) if not high_df.empty else 0.0
        low_mean = float(low_df[col].mean()) if not low_df.empty else 0.0
        diff = high_mean - low_mean
        pct_diff = (diff / low_mean * 100.0) if low_mean != 0 else 0.0
        habit_comparison_rows.append(
            {
                "Habit": spec.label,
                "Column": col,
                "Unit": spec.unit,
                "High-Productivity Avg": round(high_mean, 2),
                "Low-Productivity Avg": round(low_mean, 2),
                "Difference": round(diff, 2),
                "Pct Diff (%)": round(pct_diff, 1),
            }
        )
    habit_comparison = pd.DataFrame(habit_comparison_rows)

    # Weekly productivity changes
    weekly_trends = compute_trends(ordered)["weekly"]

    # Unusual lifestyle patterns (Z-score >= 2.0)
    anomaly_rows: list[dict[str, Any]] = []
    for col in NUMERIC_COLS:
        series = ordered[col]
        std = float(series.std(ddof=1))
        if std <= 1e-6:
            continue
        mean = float(series.mean())
        z_scores = (series - mean) / std
        outliers = ordered[z_scores.abs() >= 2.0]
        spec = COLUMN_SPECS_MAP[col]
        for idx, row in outliers.iterrows():
            z_val = float(z_scores.loc[idx])
            anomaly_rows.append(
                {
                    "Date": row["date"].strftime("%Y-%m-%d"),
                    "Metric": spec.label,
                    "Value": f"{row[col]} {spec.unit}",
                    "Average": f"{mean:.1f} {spec.unit}",
                    "Z-Score": round(z_val, 2),
                    "Pattern": "Unusually High" if z_val > 0 else "Unusually Low",
                    "Productivity": int(row["productivity_score"]),
                }
            )
    anomalies_df = (
        pd.DataFrame(anomaly_rows).sort_values("Z-Score", key=lambda s: s.abs(), ascending=False)
        if anomaly_rows
        else pd.DataFrame(columns=["Date", "Metric", "Value", "Average", "Z-Score", "Pattern", "Productivity"])
    )

    # Routine consistency via Coefficient of Variation (CV = std / mean)
    consistency_cols = [
        "sleep_hours",
        "study_work_hours",
        "screen_time_hours",
        "exercise_minutes",
        "water_intake_liters",
        "break_minutes",
    ]
    consistency_rows: list[dict[str, Any]] = []
    cv_values: list[float] = []
    for col in consistency_cols:
        s = ordered[col]
        mean = float(s.mean())
        std = float(s.std(ddof=1))
        cv = (std / mean) if mean > 0 else 1.0
        clipped_cv = min(cv, 1.0)
        cv_values.append(clipped_cv)
        score = round((1.0 - clipped_cv) * 100.0, 1)
        level = "High" if score >= 75 else ("Moderate" if score >= 55 else "Variable")
        consistency_rows.append(
            {
                "Habit": COLUMN_SPECS_MAP[col].label,
                "Mean": round(mean, 2),
                "Std Dev": round(std, 2),
                "CV": round(cv, 3),
                "Consistency Score (0-100)": score,
                "Stability": level,
            }
        )
    consistency_df = pd.DataFrame(consistency_rows)
    overall_consistency = round(float((1.0 - np.mean(cv_values)) * 100.0), 1)

    return {
        "sufficient": True,
        "days_logged": n,
        "group_label": group_label,
        "top_days": top_days,
        "bottom_days": bottom_days,
        "dow_summary": dow_summary,
        "habit_comparison": habit_comparison,
        "weekly_trends": weekly_trends,
        "anomalies": anomalies_df,
        "consistency_df": consistency_df,
        "overall_consistency_score": overall_consistency,
    }


def build_ai_context_summary(
    df: pd.DataFrame,
    *,
    is_demo_data: bool = False,
    ml_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a compact, strictly factual analytics payload for Gemini and report generation."""
    if df.empty:
        return {"days_logged": 0, "has_sufficient_data": False}

    ordered = prepare_time_features(df)
    kpis = compute_dashboard_kpis(ordered)
    _, ranked_corr = compute_correlations(ordered, method="pearson")
    patterns = discover_hidden_patterns(ordered)
    trends = compute_trends(ordered)

    weekly_recent = trends["weekly"].tail(4)
    weekly_list = [
        {
            "week_start": str(r["week_start"]),
            "days": int(r["days_logged"]),
            "avg_productivity": float(r["productivity_score"]),
            "avg_sleep_hrs": float(r["sleep_hours"]),
            "avg_study_hrs": float(r["study_work_hours"]),
            "avg_screen_hrs": float(r["screen_time_hours"]),
            "avg_exercise_min": float(r["exercise_minutes"]),
            "change_vs_prev_week": None if pd.isna(r["productivity_change"]) else float(r["productivity_change"]),
        }
        for _, r in weekly_recent.iterrows()
    ]

    correlations_list = (
        [
            {
                "metric": str(r["Habit / Metric"]),
                "pearson_r": float(r["Correlation (r)"]),
                "p_value": float(r["p-value"]),
                "strength": str(r["Strength"]),
                "direction": str(r["Direction"]),
            }
            for _, r in ranked_corr.iterrows()
        ]
        if not ranked_corr.empty
        else []
    )

    habit_diffs = []
    if patterns.get("sufficient"):
        for _, r in patterns["habit_comparison"].iterrows():
            habit_diffs.append(
                {
                    "habit": str(r["Habit"]),
                    "unit": str(r["Unit"]),
                    "high_prod_avg": float(r["High-Productivity Avg"]),
                    "low_prod_avg": float(r["Low-Productivity Avg"]),
                    "diff": float(r["Difference"]),
                }
            )

    anomalies_list = []
    if patterns.get("sufficient") and not patterns["anomalies"].empty:
        for _, r in patterns["anomalies"].head(6).iterrows():
            anomalies_list.append(
                {
                    "date": str(r["Date"]),
                    "metric": str(r["Metric"]),
                    "value": str(r["Value"]),
                    "average": str(r["Average"]),
                    "z_score": float(r["Z-Score"]),
                    "productivity": int(r["Productivity"]),
                }
            )

    dow_list = []
    if patterns.get("sufficient"):
        for _, r in patterns["dow_summary"].iterrows():
            dow_list.append(
                {
                    "day": str(r["day_name"]),
                    "days_logged": int(r["days"]),
                    "avg_productivity": float(r["avg_productivity"]),
                }
            )

    payload: dict[str, Any] = {
        "dataset_type": "SYNTHETIC_DEMO_DATA" if is_demo_data else "USER_TRACKED_DATA",
        "has_sufficient_data": len(ordered) >= 7,
        "kpis": kpis,
        "correlations_with_productivity": correlations_list,
        "recent_weeks": weekly_list,
        "high_vs_low_productivity_habits": habit_diffs,
        "day_of_week_summary": dow_list,
        "overall_routine_consistency_0_to_100": patterns.get("overall_consistency_score"),
        "notable_anomalies": anomalies_list,
    }
    if ml_summary:
        payload["ml_model_summary"] = ml_summary
    return payload
