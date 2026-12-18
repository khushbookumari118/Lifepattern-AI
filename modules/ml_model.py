"""Scikit-learn productivity prediction pipeline with leakage-free evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modules.analytics import prepare_time_features
from modules.config import COLUMN_SPECS_MAP, PRE_OUTCOME_HABIT_COLS

MIN_ROWS_FOR_TRAINING = 15
RECOMMENDED_ROWS = 30


@dataclass
class ModelEvaluationResult:
    """Container for trained pipelines, evaluation metrics, predictions, and caveats."""

    sufficient_data: bool
    reliability_tier: str
    status_message: str
    sample_count: int
    train_count: int
    test_count: int
    split_strategy: str
    feature_names: list[str]
    metrics_table: pd.DataFrame
    best_model_name: str
    predictions_df: pd.DataFrame
    rf_importance_df: pd.DataFrame
    lr_coefficients_df: pd.DataFrame
    trained_models: dict[str, Pipeline]
    cv_summary: dict[str, float]


def _build_feature_matrix(
    df: pd.DataFrame, *, include_tasks: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Extract clean feature matrix X, target y, and dates without target leakage."""
    ordered = prepare_time_features(df)
    base_features = list(PRE_OUTCOME_HABIT_COLS)
    if include_tasks:
        base_features.append("tasks_completed")
    calendar_features = ["day_of_week", "is_weekend"]
    feature_cols = [*base_features, *calendar_features]

    work = ordered.dropna(subset=["productivity_score"]).copy()
    work["is_weekend"] = work["is_weekend"].astype(int)

    X = work[feature_cols].copy()
    y = work["productivity_score"].astype(float).copy()
    dates = work["date"].copy()
    return X, y, dates, feature_cols


def _friendly_feature_name(col: str) -> str:
    if col == "day_of_week":
        return "Day of Week (0=Mon)"
    if col == "is_weekend":
        return "Is Weekend (0/1)"
    return COLUMN_SPECS_MAP[col].label if col in COLUMN_SPECS_MAP else col


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 3)}


def train_and_evaluate_models(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    split_strategy: str = "chronological",
    include_tasks: bool = False,
) -> ModelEvaluationResult:
    """Train Linear Regression & Random Forest models with strict split-before-fit pipelines."""
    if df.empty or len(df) < MIN_ROWS_FOR_TRAINING:
        n = len(df)
        return ModelEvaluationResult(
            sufficient_data=False,
            reliability_tier="insufficient",
            status_message=(
                f"Only {n} day(s) available. At least {MIN_ROWS_FOR_TRAINING} days of valid records "
                f"(and ideally {RECOMMENDED_ROWS}+ days) are required to train and test a regression model "
                "without severe overfitting."
            ),
            sample_count=n,
            train_count=0,
            test_count=0,
            split_strategy=split_strategy,
            feature_names=[],
            metrics_table=pd.DataFrame(),
            best_model_name="",
            predictions_df=pd.DataFrame(),
            rf_importance_df=pd.DataFrame(),
            lr_coefficients_df=pd.DataFrame(),
            trained_models={},
            cv_summary={},
        )

    X, y, dates, feature_cols = _build_feature_matrix(df, include_tasks=include_tasks)
    n = len(X)
    if n < MIN_ROWS_FOR_TRAINING:
        return ModelEvaluationResult(
            sufficient_data=False,
            reliability_tier="insufficient",
            status_message=f"Only {n} rows have valid productivity targets; need at least {MIN_ROWS_FOR_TRAINING}.",
            sample_count=n,
            train_count=0,
            test_count=0,
            split_strategy=split_strategy,
            feature_names=[],
            metrics_table=pd.DataFrame(),
            best_model_name="",
            predictions_df=pd.DataFrame(),
            rf_importance_df=pd.DataFrame(),
            lr_coefficients_df=pd.DataFrame(),
            trained_models={},
            cv_summary={},
        )

    # Strict train/test split BEFORE fitting imputer or scaler
    if split_strategy == "chronological":
        split_idx = max(10, int(np.floor(n * (1.0 - test_size))))
        split_idx = min(split_idx, n - 3)
        X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
        y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()
        dates_test = dates.iloc[split_idx:].copy()
    else:
        X_train, X_test, y_train, y_test, _, dates_test = train_test_split(
            X, y, dates, test_size=test_size, random_state=42
        )

    lr_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )

    rf_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=3,
                    random_state=42,
                ),
            ),
        ]
    )

    lr_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    lr_train_pred = lr_pipeline.predict(X_train)
    lr_test_pred = lr_pipeline.predict(X_test)
    rf_train_pred = rf_pipeline.predict(X_train)
    rf_test_pred = rf_pipeline.predict(X_test)

    lr_train_m = _compute_regression_metrics(y_train.to_numpy(), lr_train_pred)
    lr_test_m = _compute_regression_metrics(y_test.to_numpy(), lr_test_pred)
    rf_train_m = _compute_regression_metrics(y_train.to_numpy(), rf_train_pred)
    rf_test_m = _compute_regression_metrics(y_test.to_numpy(), rf_test_pred)

    # Naive mean baseline on test set for context
    mean_pred = np.full(len(y_test), float(y_train.mean()))
    baseline_m = _compute_regression_metrics(y_test.to_numpy(), mean_pred)

    metrics_rows = [
        {
            "Model": "Linear Regression (Baseline)",
            "Test MAE": lr_test_m["MAE"],
            "Test RMSE": lr_test_m["RMSE"],
            "Test R²": lr_test_m["R2"],
            "Train MAE": lr_train_m["MAE"],
            "Train R²": lr_train_m["R2"],
        },
        {
            "Model": "Random Forest Regressor",
            "Test MAE": rf_test_m["MAE"],
            "Test RMSE": rf_test_m["RMSE"],
            "Test R²": rf_test_m["R2"],
            "Train MAE": rf_train_m["MAE"],
            "Train R²": rf_train_m["R2"],
        },
        {
            "Model": "Mean Baseline (Reference)",
            "Test MAE": baseline_m["MAE"],
            "Test RMSE": baseline_m["RMSE"],
            "Test R²": baseline_m["R2"],
            "Train MAE": float("nan"),
            "Train R²": 0.0,
        },
    ]
    metrics_table = pd.DataFrame(metrics_rows)

    best_model_name = (
        "Random Forest Regressor"
        if rf_test_m["RMSE"] <= lr_test_m["RMSE"]
        else "Linear Regression (Baseline)"
    )

    predictions_df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates_test).values,
            "Actual Productivity": np.round(y_test.to_numpy(), 1),
            "Linear Regression Pred": np.round(np.clip(lr_test_pred, 1, 100), 1),
            "Random Forest Pred": np.round(np.clip(rf_test_pred, 1, 100), 1),
        }
    ).sort_values("date").reset_index(drop=True)

    # Interpretability: Random Forest feature importances & LR standardized coefficients
    rf_model = rf_pipeline.named_steps["model"]
    rf_importance_df = (
        pd.DataFrame(
            {
                "Feature": [_friendly_feature_name(c) for c in feature_cols],
                "Column": feature_cols,
                "Importance": np.round(rf_model.feature_importances_, 4),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    lr_model = lr_pipeline.named_steps["model"]
    lr_coefficients_df = (
        pd.DataFrame(
            {
                "Feature": [_friendly_feature_name(c) for c in feature_cols],
                "Column": feature_cols,
                "Standardized Coefficient": np.round(lr_model.coef_, 3),
                "Abs Effect": np.round(np.abs(lr_model.coef_), 3),
            }
        )
        .sort_values("Abs Effect", ascending=False)
        .reset_index(drop=True)
    )

    # Cross-validation R² / MAE on full sample for stability check (when n >= 25)
    cv_summary: dict[str, float] = {}
    if n >= 25:
        cv = TimeSeriesSplit(n_splits=4) if split_strategy == "chronological" else KFold(n_splits=5, shuffle=True, random_state=42)
        lr_cv_mae = -cross_val_score(lr_pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error").mean()
        rf_cv_mae = -cross_val_score(rf_pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error").mean()
        cv_summary = {
            "Linear Regression CV MAE": round(float(lr_cv_mae), 2),
            "Random Forest CV MAE": round(float(rf_cv_mae), 2),
        }

    if n < RECOMMENDED_ROWS:
        tier = "low_sample_caution"
        msg = (
            f"Trained on {len(X_train)} days and evaluated on {len(X_test)} days. "
            f"Because total sample size ({n} days) is below {RECOMMENDED_ROWS}, test metrics may vary "
            "substantially across splits. Treat predictions as rough estimates."
        )
    else:
        tier = "ready"
        msg = (
            f"Trained on {len(X_train)} days and evaluated on {len(X_test)} held-out days "
            f"using a {split_strategy} split."
        )

    return ModelEvaluationResult(
        sufficient_data=True,
        reliability_tier=tier,
        status_message=msg,
        sample_count=n,
        train_count=len(X_train),
        test_count=len(X_test),
        split_strategy=split_strategy,
        feature_names=feature_cols,
        metrics_table=metrics_table,
        best_model_name=best_model_name,
        predictions_df=predictions_df,
        rf_importance_df=rf_importance_df,
        lr_coefficients_df=lr_coefficients_df,
        trained_models={
            "Linear Regression (Baseline)": lr_pipeline,
            "Random Forest Regressor": rf_pipeline,
        },
        cv_summary=cv_summary,
    )


def predict_from_inputs(
    model: Pipeline,
    feature_names: list[str],
    inputs: dict[str, Any],
) -> float:
    """Predict productivity score (clipped to 1..100) from a single day's input dict."""
    row = {col: float(inputs.get(col, 0.0)) for col in feature_names}
    X_new = pd.DataFrame([row], columns=feature_names)
    pred = float(model.predict(X_new)[0])
    return round(float(np.clip(pred, 1.0, 100.0)), 1)
