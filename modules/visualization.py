"""Interactive Plotly and static Matplotlib visualizations for LifePattern AI."""

from __future__ import annotations

import io

import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from modules.config import COLUMN_SPECS_MAP

PALETTE = {
    "primary": "#4F46E5",
    "secondary": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "muted": "#64748B",
}


def _apply_theme(fig: go.Figure, *, dark_mode: bool = False, height: int = 380) -> go.Figure:
    bg = "#0F172A" if dark_mode else "#FFFFFF"
    grid = "rgba(148, 163, 184, 0.16)" if dark_mode else "rgba(148, 163, 184, 0.25)"
    text = "#E2E8F0" if dark_mode else "#0F172A"
    fig.update_layout(
        template="plotly_dark" if dark_mode else "plotly_white",
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family="Inter, Segoe UI, sans-serif", color=text, size=12),
        height=height,
        margin=dict(l=24, r=24, t=52, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor=grid, zeroline=False),
        yaxis=dict(gridcolor=grid, zeroline=False),
    )
    return fig


def plot_productivity_trend(daily_df: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Line chart of daily productivity score with 7-day rolling average."""
    fig = go.Figure()
    if daily_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["productivity_score"],
            mode="lines+markers",
            name="Daily Score",
            line=dict(color="rgba(79, 70, 229, 0.45)", width=1.8),
            marker=dict(size=5, color=PALETTE["primary"]),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Productivity: %{y}/100<extra></extra>",
        )
    )
    if "rolling_7d_productivity" in daily_df.columns:
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["rolling_7d_productivity"],
                mode="lines",
                name="7-Day Rolling Avg",
                line=dict(color=PALETTE["secondary"], width=3),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>7-Day Avg: %{y:.1f}/100<extra></extra>",
            )
        )

    fig.update_layout(title="Productivity Score Over Time", yaxis_title="Productivity (1-100)", xaxis_title="Date")
    return _apply_theme(fig, dark_mode=dark_mode, height=380)


def plot_weekly_or_monthly_trend(
    agg_df: pd.DataFrame,
    time_col: str,
    title: str,
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Bar chart of average productivity per week or month with sleep overlay."""
    fig = go.Figure()
    if agg_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    fig.add_trace(
        go.Bar(
            x=agg_df[time_col],
            y=agg_df["productivity_score"],
            name="Avg Productivity",
            marker_color=PALETTE["primary"],
            text=agg_df["productivity_score"].round(1),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=agg_df[time_col],
            y=agg_df["sleep_hours"] * 10,
            mode="lines+markers",
            name="Avg Sleep (hrs × 10)",
            line=dict(color=PALETTE["success"], width=2.5),
            hovertemplate="%{x}<br>Avg Sleep: %{customdata:.2f} hrs<extra></extra>",
            customdata=agg_df["sleep_hours"],
        )
    )
    fig.update_layout(title=title, yaxis_title="Score / Scaled Hrs", xaxis_title="Period")
    return _apply_theme(fig, dark_mode=dark_mode, height=370)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Annotated correlation matrix heatmap across all lifestyle metrics."""
    if corr_matrix.empty:
        return _apply_theme(go.Figure(), dark_mode=dark_mode)

    labels = [
        COLUMN_SPECS_MAP[c].label if c in COLUMN_SPECS_MAP else c for c in corr_matrix.columns
    ]
    fig = px.imshow(
        corr_matrix.values,
        x=labels,
        y=labels,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu",
        text_auto=".2f",
        aspect="auto",
        title="Lifestyle Correlation Matrix",
    )
    return _apply_theme(fig, dark_mode=dark_mode, height=480)


def plot_feature_vs_productivity(
    df: pd.DataFrame,
    feature_col: str,
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Scatter plot of a lifestyle variable vs productivity with numpy linear trendline."""
    spec = COLUMN_SPECS_MAP[feature_col]
    fig = go.Figure()
    if df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    valid = df[[feature_col, "productivity_score", "date"]].dropna()
    if valid.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    fig.add_trace(
        go.Scatter(
            x=valid[feature_col],
            y=valid["productivity_score"],
            mode="markers",
            name="Daily Observation",
            marker=dict(
                size=8,
                color=valid["productivity_score"],
                colorscale="Viridis",
                opacity=0.82,
                showscale=False,
            ),
            customdata=pd.to_datetime(valid["date"]).dt.strftime("%Y-%m-%d"),
            hovertemplate=(
                f"Date: %{{customdata}}<br>{spec.label}: %{{x}} {spec.unit}"
                "<br>Productivity: %{y}/100<extra></extra>"
            ),
        )
    )

    if len(valid) >= 3 and valid[feature_col].nunique() >= 2:
        slope, intercept = np.polyfit(valid[feature_col].astype(float), valid["productivity_score"].astype(float), 1)
        x_line = np.linspace(float(valid[feature_col].min()), float(valid[feature_col].max()), 50)
        y_line = slope * x_line + intercept
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Linear Trend",
                line=dict(color=PALETTE["danger"], width=2.4, dash="dash"),
            )
        )

    fig.update_layout(
        title=f"{spec.label} vs Productivity Score",
        xaxis_title=f"{spec.label} ({spec.unit})",
        yaxis_title="Productivity Score (1-100)",
    )
    return _apply_theme(fig, dark_mode=dark_mode, height=360)


def plot_day_of_week_performance(dow_df: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Bar chart of average productivity by day of the week."""
    fig = go.Figure()
    if dow_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    overall_mean = float(dow_df["avg_productivity"].mean())
    colors = [
        PALETTE["success"] if v >= overall_mean else PALETTE["secondary"]
        for v in dow_df["avg_productivity"]
    ]
    fig.add_trace(
        go.Bar(
            x=dow_df["day_name"],
            y=dow_df["avg_productivity"],
            marker_color=colors,
            text=dow_df["avg_productivity"].round(1),
            textposition="outside",
            name="Avg Productivity",
        )
    )
    fig.add_hline(
        y=overall_mean,
        line_dash="dot",
        line_color=PALETTE["warning"],
        annotation_text=f"Overall Mean ({overall_mean:.1f})",
    )
    fig.update_layout(title="Productivity by Day of Week", yaxis_title="Avg Productivity (1-100)")
    return _apply_theme(fig, dark_mode=dark_mode, height=360)


def plot_habit_comparison(habit_comp_df: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Horizontal bar chart comparing percentage habit differences between top and bottom days."""
    fig = go.Figure()
    if habit_comp_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    ordered = habit_comp_df.sort_values("Pct Diff (%)")
    colors = [PALETTE["success"] if v >= 0 else PALETTE["danger"] for v in ordered["Pct Diff (%)"]]
    fig.add_trace(
        go.Bar(
            y=ordered["Habit"],
            x=ordered["Pct Diff (%)"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in ordered["Pct Diff (%)"]],
            textposition="outside",
            name="% Difference (High vs Low Productivity Days)",
        )
    )
    fig.update_layout(
        title="Habit Differences: High vs Low Productivity Days",
        xaxis_title="Difference (%)",
    )
    return _apply_theme(fig, dark_mode=dark_mode, height=380)


def plot_actual_vs_predicted(predictions_df: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Comparison line chart of actual vs Linear Regression & Random Forest test predictions."""
    fig = go.Figure()
    if predictions_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    fig.add_trace(
        go.Scatter(
            x=predictions_df["date"],
            y=predictions_df["Actual Productivity"],
            mode="lines+markers",
            name="Actual",
            line=dict(color=PALETTE["primary"], width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=predictions_df["date"],
            y=predictions_df["Linear Regression Pred"],
            mode="lines+markers",
            name="Linear Regression",
            line=dict(color=PALETTE["warning"], width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=predictions_df["date"],
            y=predictions_df["Random Forest Pred"],
            mode="lines+markers",
            name="Random Forest",
            line=dict(color=PALETTE["success"], width=2.2, dash="dash"),
        )
    )
    fig.update_layout(
        title="Held-Out Test Set: Actual vs Predicted Productivity",
        xaxis_title="Date",
        yaxis_title="Productivity Score",
    )
    return _apply_theme(fig, dark_mode=dark_mode, height=380)


def plot_feature_importance(rf_importance_df: pd.DataFrame, *, dark_mode: bool = False) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    fig = go.Figure()
    if rf_importance_df.empty:
        return _apply_theme(fig, dark_mode=dark_mode)

    ordered = rf_importance_df.sort_values("Importance", ascending=True)
    fig.add_trace(
        go.Bar(
            y=ordered["Feature"],
            x=ordered["Importance"],
            orientation="h",
            marker_color=PALETTE["secondary"],
            text=ordered["Importance"].round(3),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Random Forest Feature Importance (Predictive Contribution)",
        xaxis_title="Relative Importance",
    )
    return _apply_theme(fig, dark_mode=dark_mode, height=360)


def build_matplotlib_report_chart(df: pd.DataFrame) -> bytes:
    """Render a clean Matplotlib summary figure (PNG bytes) for downloadable PDF reports."""
    ordered = df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=140)
    fig.patch.set_facecolor("white")

    # Left panel: Productivity trend
    axes[0].plot(
        ordered["date"],
        ordered["productivity_score"],
        color="#4F46E5",
        alpha=0.45,
        linewidth=1.3,
        label="Daily",
    )
    roll = ordered["productivity_score"].rolling(7, min_periods=1).mean()
    axes[0].plot(ordered["date"], roll, color="#0EA5E9", linewidth=2.2, label="7-Day Avg")
    axes[0].set_title("Productivity Trend", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Score (1-100)")
    axes[0].tick_params(axis="x", rotation=30, labelsize=8)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Right panel: Sleep vs Productivity scatter
    axes[1].scatter(
        ordered["sleep_hours"],
        ordered["productivity_score"],
        color="#10B981",
        alpha=0.7,
        edgecolors="white",
        linewidth=0.5,
    )
    axes[1].set_title("Sleep Duration vs Productivity", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Sleep (hrs)")
    axes[1].set_ylabel("Score (1-100)")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
