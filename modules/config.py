"""Shared constants, schema definitions, validation bounds, and UI helpers for LifePattern AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample_lifestyle_data.csv"
DB_PATH = DATA_DIR / "lifepattern.db"


@dataclass(frozen=True)
class ColumnSpec:
    """Validation and display metadata for a lifestyle tracking column."""

    name: str
    label: str
    unit: str
    min_val: float
    max_val: float
    default_val: float
    step: float
    is_int: bool = False


LIFESTYLE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("sleep_hours", "Sleep Duration", "hrs", 0.0, 24.0, 7.2, 0.25),
    ColumnSpec("study_work_hours", "Study / Work Hours", "hrs", 0.0, 24.0, 6.5, 0.25),
    ColumnSpec("screen_time_hours", "Screen Time (Leisure)", "hrs", 0.0, 24.0, 3.0, 0.25),
    ColumnSpec("exercise_minutes", "Exercise Duration", "min", 0.0, 600.0, 35.0, 5.0, is_int=True),
    ColumnSpec("water_intake_liters", "Water Intake", "L", 0.0, 15.0, 2.2, 0.1),
    ColumnSpec("break_minutes", "Break Duration", "min", 0.0, 480.0, 45.0, 5.0, is_int=True),
    ColumnSpec("tasks_completed", "Tasks Completed", "tasks", 0.0, 100.0, 6.0, 1.0, is_int=True),
    ColumnSpec("mood_score", "Mood Rating", "/10", 1.0, 10.0, 7.0, 1.0, is_int=True),
    ColumnSpec("productivity_score", "Productivity Score", "/100", 1.0, 100.0, 74.0, 1.0, is_int=True),
)

NUMERIC_COLS: list[str] = [spec.name for spec in LIFESTYLE_COLUMNS]
FEATURE_COLS: list[str] = [spec.name for spec in LIFESTYLE_COLUMNS if spec.name != "productivity_score"]
PRE_OUTCOME_HABIT_COLS: list[str] = [
    "sleep_hours",
    "study_work_hours",
    "screen_time_hours",
    "exercise_minutes",
    "water_intake_liters",
    "break_minutes",
    "mood_score",
]
REQUIRED_COLS: list[str] = ["date", *NUMERIC_COLS]
COLUMN_SPECS_MAP: dict[str, ColumnSpec] = {spec.name: spec for spec in LIFESTYLE_COLUMNS}

COLUMN_ALIASES: dict[str, str] = {
    "date": "date",
    "day": "date",
    "record_date": "date",
    "sleep": "sleep_hours",
    "sleep_duration": "sleep_hours",
    "sleep_hrs": "sleep_hours",
    "sleep_hours": "sleep_hours",
    "study_hours": "study_work_hours",
    "work_hours": "study_work_hours",
    "study_work": "study_work_hours",
    "study_work_hours": "study_work_hours",
    "study_or_work_hours": "study_work_hours",
    "screen_time": "screen_time_hours",
    "screen_hours": "screen_time_hours",
    "screen_time_hrs": "screen_time_hours",
    "screen_time_hours": "screen_time_hours",
    "exercise": "exercise_minutes",
    "exercise_duration": "exercise_minutes",
    "exercise_min": "exercise_minutes",
    "exercise_minutes": "exercise_minutes",
    "water": "water_intake_liters",
    "water_liters": "water_intake_liters",
    "water_litres": "water_intake_liters",
    "water_intake": "water_intake_liters",
    "water_intake_litres": "water_intake_liters",
    "water_intake_liters": "water_intake_liters",
    "break": "break_minutes",
    "breaks": "break_minutes",
    "break_duration": "break_minutes",
    "break_min": "break_minutes",
    "break_minutes": "break_minutes",
    "tasks": "tasks_completed",
    "tasks_done": "tasks_completed",
    "number_of_tasks_completed": "tasks_completed",
    "tasks_completed": "tasks_completed",
    "mood": "mood_score",
    "mood_rating": "mood_score",
    "mood_score": "mood_score",
    "productivity": "productivity_score",
    "productivity_rating": "productivity_score",
    "daily_productivity_score": "productivity_score",
    "productivity_score": "productivity_score",
}

MEDICAL_AND_CAUSATION_DISCLAIMER = (
    "Note: LifePattern AI identifies statistical associations in your logged data. "
    "Correlation does not imply causation, and outputs are not medical, clinical, or psychological advice."
)
