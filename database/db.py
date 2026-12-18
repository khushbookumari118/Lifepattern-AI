"""SQLite persistence layer for LifePattern AI daily lifestyle records."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from modules.config import DB_PATH, NUMERIC_COLS, REQUIRED_COLS

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lifestyle_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    sleep_hours REAL NOT NULL,
    study_work_hours REAL NOT NULL,
    screen_time_hours REAL NOT NULL,
    exercise_minutes INTEGER NOT NULL,
    water_intake_liters REAL NOT NULL,
    break_minutes INTEGER NOT NULL,
    tasks_completed INTEGER NOT NULL,
    mood_score INTEGER NOT NULL,
    productivity_score INTEGER NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row factory and automatic commit/close."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(SCHEMA_SQL)


def record_exists(record_date: str, db_path: Path = DB_PATH) -> bool:
    """Return True if a lifestyle record already exists for `record_date` (YYYY-MM-DD)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM lifestyle_records WHERE date = ? LIMIT 1",
            (record_date,),
        ).fetchone()
        return row is not None


def insert_record(
    record: dict[str, Any],
    *,
    is_synthetic: bool = False,
    overwrite: bool = False,
    db_path: Path = DB_PATH,
) -> tuple[bool, str]:
    """Insert a single daily lifestyle record, preventing accidental duplicates."""
    init_db(db_path)
    record_date = str(record["date"])
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    exists = record_exists(record_date, db_path)
    if exists and not overwrite:
        return False, f"A record for {record_date} already exists. Enable update mode or pick another date."

    params = (
        record_date,
        float(record["sleep_hours"]),
        float(record["study_work_hours"]),
        float(record["screen_time_hours"]),
        int(round(float(record["exercise_minutes"]))),
        float(record["water_intake_liters"]),
        int(round(float(record["break_minutes"]))),
        int(round(float(record["tasks_completed"]))),
        int(round(float(record["mood_score"]))),
        int(round(float(record["productivity_score"]))),
        1 if is_synthetic else 0,
    )

    with get_connection(db_path) as conn:
        if exists and overwrite:
            conn.execute(
                """
                UPDATE lifestyle_records
                SET sleep_hours = ?,
                    study_work_hours = ?,
                    screen_time_hours = ?,
                    exercise_minutes = ?,
                    water_intake_liters = ?,
                    break_minutes = ?,
                    tasks_completed = ?,
                    mood_score = ?,
                    productivity_score = ?,
                    is_synthetic = ?,
                    updated_at = ?
                WHERE date = ?
                """,
                (*params[1:], now_iso, record_date),
            )
            return True, f"Updated existing record for {record_date}."

        conn.execute(
            """
            INSERT INTO lifestyle_records (
                date, sleep_hours, study_work_hours, screen_time_hours,
                exercise_minutes, water_intake_liters, break_minutes,
                tasks_completed, mood_score, productivity_score,
                is_synthetic, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (*params, now_iso, now_iso),
        )
        return True, f"Saved daily record for {record_date}."


def bulk_insert_dataframe(
    df: pd.DataFrame,
    *,
    is_synthetic: bool = False,
    overwrite_duplicates: bool = False,
    db_path: Path = DB_PATH,
) -> dict[str, int]:
    """Insert cleaned DataFrame rows into SQLite and return insert/update/skip counts."""
    init_db(db_path)
    inserted = 0
    updated = 0
    skipped = 0

    for _, row in df.iterrows():
        record = {col: row[col] for col in REQUIRED_COLS}
        record_date = pd.to_datetime(record["date"]).strftime("%Y-%m-%d")
        record["date"] = record_date
        existed = record_exists(record_date, db_path)
        ok, _ = insert_record(
            record,
            is_synthetic=is_synthetic,
            overwrite=overwrite_duplicates,
            db_path=db_path,
        )
        if ok:
            if existed:
                updated += 1
            else:
                inserted += 1
        else:
            skipped += 1

    return {"inserted": inserted, "updated": updated, "skipped": skipped}


def load_records(
    *,
    include_synthetic: bool = True,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Load lifestyle records ordered chronologically with parsed date column."""
    init_db(db_path)
    query = (
        "SELECT date, sleep_hours, study_work_hours, screen_time_hours, "
        "exercise_minutes, water_intake_liters, break_minutes, tasks_completed, "
        "mood_score, productivity_score, is_synthetic "
        "FROM lifestyle_records "
    )
    if not include_synthetic:
        query += "WHERE is_synthetic = 0 "
    query += "ORDER BY date ASC"

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn)

    if df.empty:
        return pd.DataFrame(columns=[*REQUIRED_COLS, "is_synthetic"])

    df["date"] = pd.to_datetime(df["date"])
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_synthetic"] = df["is_synthetic"].astype(bool)
    return df


def delete_record(record_date: str, db_path: Path = DB_PATH) -> bool:
    """Delete a record by ISO date string (YYYY-MM-DD)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM lifestyle_records WHERE date = ?", (record_date,))
        return cursor.rowcount > 0


def clear_records(*, only_synthetic: bool = False, db_path: Path = DB_PATH) -> int:
    """Delete all records or only synthetic demo records; returns deleted row count."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if only_synthetic:
            cursor = conn.execute("DELETE FROM lifestyle_records WHERE is_synthetic = 1")
        else:
            cursor = conn.execute("DELETE FROM lifestyle_records")
        return cursor.rowcount


def get_record_counts(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return total, user, and synthetic record counts stored in SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN is_synthetic = 0 THEN 1 ELSE 0 END) AS user_count,
                SUM(CASE WHEN is_synthetic = 1 THEN 1 ELSE 0 END) AS synthetic_count
            FROM lifestyle_records
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "user": int(row["user_count"] or 0),
        "synthetic": int(row["synthetic_count"] or 0),
    }
