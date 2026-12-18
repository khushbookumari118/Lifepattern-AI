"""Automated test suite for LifePattern AI core modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from database.db import (
    bulk_insert_dataframe,
    clear_records,
    delete_record,
    get_record_counts,
    init_db,
    insert_record,
    load_records,
)
from modules.analytics import (
    build_ai_context_summary,
    compute_correlations,
    compute_dashboard_kpis,
    compute_descriptive_stats,
    compute_trends,
    discover_hidden_patterns,
)
from modules.data_cleaning import (
    clean_lifestyle_dataframe,
    get_template_csv_bytes,
    validate_single_record,
)
from modules.gemini_ai import chat_with_data, generate_report_narrative, is_gemini_configured
from modules.ml_model import predict_from_inputs, train_and_evaluate_models
from modules.report_generator import (
    assemble_report_bundle,
    export_report_csv_bytes,
    export_report_pdf_bytes,
    filter_period_dataframe,
)
from modules.sample_data import generate_synthetic_lifestyle_data


def test_synthetic_dataset_generation() -> None:
    df = generate_synthetic_lifestyle_data(num_days=120, seed=42)
    assert len(df) == 120
    assert df["productivity_score"].between(1, 100).all()
    assert df["mood_score"].between(1, 10).all()
    assert df["sleep_hours"].between(0, 24).all()


def test_sqlite_crud_and_duplicate_protection(tmp_path: Path) -> None:
    db_file = tmp_path / "test_lifepattern.db"
    init_db(db_file)

    record = {
        "date": "2026-12-01",
        "sleep_hours": 7.5,
        "study_work_hours": 7.0,
        "screen_time_hours": 2.5,
        "exercise_minutes": 40,
        "water_intake_liters": 2.5,
        "break_minutes": 45,
        "tasks_completed": 7,
        "mood_score": 8,
        "productivity_score": 84,
    }
    ok, _ = insert_record(record, is_synthetic=False, overwrite=False, db_path=db_file)
    assert ok

    # Duplicate blocked when overwrite=False
    ok_dup, _ = insert_record(record, is_synthetic=False, overwrite=False, db_path=db_file)
    assert not ok_dup

    # Overwrite updates existing row
    record["productivity_score"] = 90
    ok_upd, _ = insert_record(record, is_synthetic=False, overwrite=True, db_path=db_file)
    assert ok_upd

    loaded = load_records(db_path=db_file)
    assert len(loaded) == 1
    assert int(loaded.iloc[0]["productivity_score"]) == 90

    counts = get_record_counts(db_file)
    assert counts == {"total": 1, "user": 1, "synthetic": 0}

    assert delete_record("2026-12-01", db_path=db_file)
    assert load_records(db_path=db_file).empty


def test_data_cleaning_and_validation() -> None:
    raw = pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "sleep_duration": 7.5,
                "study_hours": 7.0,
                "screen_time": 2.5,
                "exercise_min": 30,
                "water_intake_litres": 2.2,
                "break_duration": 40,
                "tasks": 6,
                "mood": 8,
                "productivity": 80,
            },
            {
                "Date": "2026-12-01",  # duplicate date
                "sleep_duration": 8.0,
                "study_hours": 6.5,
                "screen_time": 2.0,
                "exercise_min": 45,
                "water_intake_litres": 2.5,
                "break_duration": 50,
                "tasks": 7,
                "mood": 9,
                "productivity": 85,
            },
            {
                "Date": "2026-12-02",
                "sleep_duration": None,  # missing habit -> median imputed
                "study_hours": 6.0,
                "screen_time": 3.0,
                "exercise_min": 20,
                "water_intake_litres": 2.0,
                "break_duration": 30,
                "tasks": 5,
                "mood": 7,
                "productivity": 72,
            },
        ]
    )
    cleaned, report = clean_lifestyle_dataframe(raw, missing_strategy="median", duplicate_keep="last")
    assert len(cleaned) == 2
    assert report.duplicate_dates_count == 1
    assert report.imputed_cells_count == 1
    assert int(cleaned.iloc[0]["productivity_score"]) == 85

    errors = validate_single_record({"date": "2026-12-05", "sleep_hours": 18, "study_work_hours": 10})
    assert len(errors) > 0
    assert len(get_template_csv_bytes()) > 50


def test_analytics_and_patterns() -> None:
    df = generate_synthetic_lifestyle_data(num_days=100, seed=7)
    kpis = compute_dashboard_kpis(df)
    assert kpis["total_days"] == 100

    stats_df = compute_descriptive_stats(df)
    assert not stats_df.empty

    trends = compute_trends(df)
    assert not trends["weekly"].empty
    assert not trends["monthly"].empty

    corr_matrix, ranked = compute_correlations(df)
    assert not corr_matrix.empty
    assert not ranked.empty

    patterns = discover_hidden_patterns(df)
    assert patterns["sufficient"] is True
    assert 0 <= patterns["overall_consistency_score"] <= 100

    ctx = build_ai_context_summary(df, is_demo_data=True)
    assert ctx["dataset_type"] == "SYNTHETIC_DEMO_DATA"
    assert ctx["has_sufficient_data"] is True


def test_ml_pipeline_and_small_dataset_guard() -> None:
    small_df = generate_synthetic_lifestyle_data(num_days=8, seed=1)
    small_res = train_and_evaluate_models(small_df)
    assert small_res.sufficient_data is False

    df = generate_synthetic_lifestyle_data(num_days=120, seed=42)
    res = train_and_evaluate_models(df, split_strategy="chronological", include_tasks=False)
    assert res.sufficient_data is True
    assert len(res.metrics_table) == 3
    assert "Random Forest Regressor" in res.trained_models

    sample_input = {
        "sleep_hours": 7.5,
        "study_work_hours": 7.0,
        "screen_time_hours": 2.5,
        "exercise_minutes": 40,
        "water_intake_liters": 2.5,
        "break_minutes": 45,
        "mood_score": 8,
        "day_of_week": 2,
        "is_weekend": 0,
    }
    pred = predict_from_inputs(res.trained_models["Random Forest Regressor"], res.feature_names, sample_input)
    assert 1.0 <= pred <= 100.0


def test_report_generation_pdf_and_csv() -> None:
    df = generate_synthetic_lifestyle_data(num_days=45, seed=11)
    period_df, label = filter_period_dataframe(df, "Monthly (Last 30 Days)")
    assert len(period_df) == 30

    bundle = assemble_report_bundle(period_df, label, is_demo_data=True, api_key=None)
    csv_bytes = export_report_csv_bytes(bundle)
    pdf_bytes = export_report_pdf_bytes(bundle)
    assert b"LifePattern AI" in csv_bytes
    assert pdf_bytes.startswith(b"%PDF")


def test_gemini_graceful_fallback_without_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    ok, _ = is_gemini_configured(None)
    assert ok is False

    answer = chat_with_data({"days_logged": 2}, [], "Why was productivity low?")
    assert "at least 3 to 7 days" in answer

    narrative = generate_report_narrative({"has_sufficient_data": True, "kpis": {"total_days": 10}}, "Weekly")
    assert "Statistical Fallback" in narrative["source"]


def test_bulk_insert_and_clear(tmp_path: Path) -> None:
    db_file = tmp_path / "bulk.db"
    df = generate_synthetic_lifestyle_data(num_days=15, seed=3)
    res = bulk_insert_dataframe(df, is_synthetic=True, db_path=db_file)
    assert res["inserted"] == 15
    assert clear_records(only_synthetic=True, db_path=db_file) == 15
