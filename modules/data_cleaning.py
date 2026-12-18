"""Dataset ingestion, schema alignment, inspection, and cleaning utilities."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from modules.config import (
    COLUMN_ALIASES,
    COLUMN_SPECS_MAP,
    NUMERIC_COLS,
    REQUIRED_COLS,
)


@dataclass
class CleaningReport:
    """Summary of raw dataset inspection and cleaning actions performed."""

    original_rows: int
    cleaned_rows: int
    missing_columns: list[str]
    missing_values_by_col: dict[str, int]
    duplicate_rows_count: int
    duplicate_dates_count: int
    invalid_dates_dropped: int
    missing_target_dropped: int
    imputed_cells_count: int
    out_of_range_clipped: dict[str, int]
    warnings: list[str]


def normalize_column_name(col: str) -> str:
    """Normalize arbitrary column headers to canonical schema names when matched."""
    cleaned = (
        str(col)
        .strip()
        .lower()
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )
    cleaned = "_".join(part for part in cleaned.split() if part)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return COLUMN_ALIASES.get(cleaned, cleaned)


def load_uploaded_file(file_obj: Any, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a raw DataFrame."""
    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        return pd.read_csv(file_obj)
    if lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    raise ValueError("Unsupported file format. Please upload a .csv, .xlsx, or .xls file.")


def validate_single_record(record: dict[str, Any]) -> list[str]:
    """Validate a single daily entry dictionary against domain bounds."""
    errors: list[str] = []
    if not record.get("date"):
        errors.append("Date is required.")
    else:
        parsed = pd.to_datetime(record["date"], errors="coerce")
        if pd.isna(parsed):
            errors.append("Date could not be parsed.")

    for col in NUMERIC_COLS:
        spec = COLUMN_SPECS_MAP[col]
        val = record.get(col)
        if val is None or pd.isna(val):
            errors.append(f"{spec.label} is required.")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"{spec.label} must be numeric.")
            continue
        if num < spec.min_val or num > spec.max_val:
            errors.append(
                f"{spec.label} must be between {spec.min_val:g} and {spec.max_val:g} {spec.unit}."
            )

    total_day_hours = float(record.get("sleep_hours", 0) or 0) + float(
        record.get("study_work_hours", 0) or 0
    )
    if total_day_hours > 24.0:
        errors.append(
            "Combined Sleep Duration and Study/Work Hours cannot exceed 24 hours in a single day."
        )
    return errors


def inspect_raw_dataframe(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Inspect a raw DataFrame before cleaning to surface missingness and duplicates."""
    df = df_raw.copy()
    renamed = {col: normalize_column_name(col) for col in df.columns}
    df = df.rename(columns=renamed)

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    exact_dups = int(df.duplicated().sum())
    dup_dates = 0
    if "date" in df.columns:
        parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        dup_dates = int(parsed_dates.dropna().duplicated().sum())

    return {
        "row_count": len(df),
        "column_mapping": renamed,
        "missing_required_columns": missing_cols,
        "missing_counts": missing_counts,
        "exact_duplicates": exact_dups,
        "duplicate_dates": dup_dates,
        "preview_df": df,
    }


def clean_lifestyle_dataframe(
    df_raw: pd.DataFrame,
    *,
    missing_strategy: str = "median",
    duplicate_keep: str = "last",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean, deduplicate, type-cast, and validate an uploaded lifestyle dataset."""
    df = df_raw.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]
    original_rows = len(df)
    warnings: list[str] = []

    # Collapse any duplicate columns created by alias mapping by keeping first occurrence
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    missing_columns = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    # Keep only canonical columns in standard order
    df = df[REQUIRED_COLS].copy()
    missing_values_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows_count = int(df.duplicated().sum())

    # Parse and drop invalid dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates_mask = df["date"].isna()
    invalid_dates_dropped = int(invalid_dates_mask.sum())
    if invalid_dates_dropped > 0:
        warnings.append(f"Dropped {invalid_dates_dropped} row(s) with unparseable dates.")
    df = df.loc[~invalid_dates_mask].copy()

    # Coerce numeric columns
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Deduplicate by date
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    duplicate_dates_count = int(df["date_str"].duplicated().sum())
    if duplicate_dates_count > 0:
        df = df.drop_duplicates(subset=["date_str"], keep=duplicate_keep)
        warnings.append(
            f"Removed {duplicate_dates_count} duplicate date record(s) (kept '{duplicate_keep}')."
        )
    df = df.drop(columns=["date_str"])

    # Drop rows without target (productivity_score), never impute target
    missing_target_mask = df["productivity_score"].isna()
    missing_target_dropped = int(missing_target_mask.sum())
    if missing_target_dropped > 0:
        warnings.append(
            f"Dropped {missing_target_dropped} row(s) missing productivity_score (target is not imputed)."
        )
    df = df.loc[~missing_target_mask].copy()

    # Handle missing feature values
    feature_cols = [c for c in NUMERIC_COLS if c != "productivity_score"]
    imputed_cells_count = 0
    if missing_strategy == "drop":
        before = len(df)
        df = df.dropna(subset=feature_cols).copy()
        dropped_feat = before - len(df)
        if dropped_feat > 0:
            warnings.append(f"Dropped {dropped_feat} row(s) with missing habit values.")
    else:
        for col in feature_cols:
            na_count = int(df[col].isna().sum())
            if na_count > 0:
                fill_val = df[col].median()
                if pd.isna(fill_val):
                    fill_val = COLUMN_SPECS_MAP[col].default_val
                df[col] = df[col].fillna(fill_val)
                imputed_cells_count += na_count
        if imputed_cells_count > 0:
            warnings.append(
                f"Imputed {imputed_cells_count} missing habit value(s) using column medians."
            )

    # Clip out-of-range numeric values to valid physical/scale bounds
    out_of_range_clipped: dict[str, int] = {}
    for col in NUMERIC_COLS:
        spec = COLUMN_SPECS_MAP[col]
        below = df[col] < spec.min_val
        above = df[col] > spec.max_val
        clipped_n = int((below | above).sum())
        if clipped_n > 0:
            out_of_range_clipped[col] = clipped_n
            df[col] = df[col].clip(lower=spec.min_val, upper=spec.max_val)
        if spec.is_int:
            df[col] = df[col].round().astype(int)
        else:
            df[col] = df[col].round(2)

    if out_of_range_clipped:
        details = ", ".join(f"{k}: {v}" for k, v in out_of_range_clipped.items())
        warnings.append(f"Clipped out-of-range values to valid bounds ({details}).")

    df = df.sort_values("date").reset_index(drop=True)

    report = CleaningReport(
        original_rows=original_rows,
        cleaned_rows=len(df),
        missing_columns=missing_columns,
        missing_values_by_col=missing_values_by_col,
        duplicate_rows_count=duplicate_rows_count,
        duplicate_dates_count=duplicate_dates_count,
        invalid_dates_dropped=invalid_dates_dropped,
        missing_target_dropped=missing_target_dropped,
        imputed_cells_count=imputed_cells_count,
        out_of_range_clipped=out_of_range_clipped,
        warnings=warnings,
    )
    return df, report


def get_template_csv_bytes() -> bytes:
    """Return a clean downloadable CSV template with headers and 3 example rows."""
    template = pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "sleep_hours": 7.5,
                "study_work_hours": 7.0,
                "screen_time_hours": 2.5,
                "exercise_minutes": 40,
                "water_intake_liters": 2.4,
                "break_minutes": 45,
                "tasks_completed": 7,
                "mood_score": 8,
                "productivity_score": 82,
            },
            {
                "date": "2026-12-02",
                "sleep_hours": 6.0,
                "study_work_hours": 6.5,
                "screen_time_hours": 4.5,
                "exercise_minutes": 0,
                "water_intake_liters": 1.6,
                "break_minutes": 25,
                "tasks_completed": 4,
                "mood_score": 5,
                "productivity_score": 61,
            },
            {
                "date": "2026-12-03",
                "sleep_hours": 8.0,
                "study_work_hours": 7.5,
                "screen_time_hours": 2.0,
                "exercise_minutes": 45,
                "water_intake_liters": 2.8,
                "break_minutes": 50,
                "tasks_completed": 8,
                "mood_score": 8,
                "productivity_score": 88,
            },
        ]
    )
    buf = io.StringIO()
    template.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
