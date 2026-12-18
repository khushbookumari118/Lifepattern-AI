"""Synthetic lifestyle dataset generator for LifePattern AI.

IMPORTANT: All records produced by this module are 100% synthetic and intended
strictly for demonstration, testing, and portfolio exploration.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from modules.config import SAMPLE_DATA_PATH


def generate_synthetic_lifestyle_data(
    num_days: int = 120,
    end_date: date | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic daily lifestyle records over `num_days`.

    Models weekday/weekend variation, sleep sweet-spot curves, diminishing
    returns on overwork without breaks, leisure screen-time drag, and natural
    day-to-day noise. Clearly synthetic—never represents real human research.
    """
    rng = np.random.default_rng(seed)
    final_date = end_date or date(2026, 12, 15)
    start_date = final_date - timedelta(days=num_days - 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]

    records: list[dict[str, object]] = []
    # Slow lifestyle drift (e.g., mid-period slump, late-period recovery)
    phase = np.linspace(0, 2.5 * np.pi, num_days)
    energy_wave = 0.4 * np.sin(phase)

    for idx, current_date in enumerate(dates):
        is_weekend = current_date.weekday() >= 5

        # Sleep duration: slightly longer on weekends, bounded realistically
        base_sleep = 7.7 if is_weekend else 7.0
        sleep_hours = float(np.clip(base_sleep + energy_wave[idx] * 0.6 + rng.normal(0, 0.85), 4.5, 10.0))

        # Study / work hours: higher on weekdays, lower on weekends
        base_study = 3.2 if is_weekend else 7.1
        study_work_hours = float(
            np.clip(base_study + energy_wave[idx] * 0.7 + rng.normal(0, 1.35), 1.0, 11.5)
        )

        # Screen time (leisure/non-work): higher on weekends and when tired
        base_screen = 4.4 if is_weekend else 2.8
        fatigue_bump = max(0.0, 7.0 - sleep_hours) * 0.45
        screen_time_hours = float(
            np.clip(base_screen + fatigue_bump + rng.normal(0, 0.95), 0.5, 8.5)
        )

        # Exercise minutes: bursts on active days, occasional rest days (0 min)
        active_prob = 0.72 if is_weekend else 0.62
        if rng.random() < active_prob:
            exercise_minutes = int(np.clip(rng.normal(42 + energy_wave[idx] * 8, 16), 15, 110))
        else:
            exercise_minutes = 0

        # Water intake in liters
        water_intake_liters = float(
            np.clip(2.0 + (exercise_minutes / 120.0) + rng.normal(0, 0.45), 0.8, 4.5)
        )

        # Break duration in minutes: proportional to study/work with variation
        break_minutes = int(
            np.clip(22 + study_work_hours * 5.2 + rng.normal(0, 14), 10, 120)
        )

        # Mood score (1-10): associated with sleep, exercise, and excessive screen time
        mood_latent = (
            5.6
            + 0.45 * (sleep_hours - 7.0)
            + 0.018 * exercise_minutes
            - 0.28 * max(0.0, screen_time_hours - 3.0)
            + 0.35 * energy_wave[idx]
            + rng.normal(0, 0.95)
        )
        mood_score = int(np.clip(np.round(mood_latent), 2, 10))

        # Tasks completed: driven by focused study/work, sleep, and mood
        tasks_latent = (
            1.4
            + 0.72 * study_work_hours
            + 0.35 * (sleep_hours - 6.5)
            + 0.22 * (mood_score - 5)
            - 0.25 * max(0.0, screen_time_hours - 3.5)
            + rng.normal(0, 1.3)
        )
        tasks_completed = int(np.clip(np.round(tasks_latent), 1, 14))

        # Productivity score (1-100): non-linear realistic synthetic relationship
        sleep_effect = -3.8 * ((sleep_hours - 7.6) ** 2) + 8.0
        overwork_penalty = -2.4 * max(0.0, study_work_hours - 8.5)
        break_bonus = 4.0 if 30 <= break_minutes <= 75 else -1.5
        prod_latent = (
            42.0
            + sleep_effect
            + 3.1 * min(study_work_hours, 8.5)
            + overwork_penalty
            - 3.4 * screen_time_hours
            + 0.14 * exercise_minutes
            + 2.3 * water_intake_liters
            + break_bonus
            + 2.0 * mood_score
            + 1.3 * tasks_completed
            + rng.normal(0, 4.8)
        )
        productivity_score = int(np.clip(np.round(prod_latent), 18, 98))

        records.append(
            {
                "date": current_date.isoformat(),
                "sleep_hours": round(sleep_hours, 2),
                "study_work_hours": round(study_work_hours, 2),
                "screen_time_hours": round(screen_time_hours, 2),
                "exercise_minutes": exercise_minutes,
                "water_intake_liters": round(water_intake_liters, 2),
                "break_minutes": break_minutes,
                "tasks_completed": tasks_completed,
                "mood_score": mood_score,
                "productivity_score": productivity_score,
            }
        )

    df = pd.DataFrame(records)
    return df


def ensure_sample_dataset(path: Path = SAMPLE_DATA_PATH, num_days: int = 120) -> pd.DataFrame:
    """Create the synthetic sample dataset CSV if missing, and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        df = generate_synthetic_lifestyle_data(num_days=num_days)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)


if __name__ == "__main__":
    df_out = generate_synthetic_lifestyle_data(num_days=120)
    SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(SAMPLE_DATA_PATH, index=False)
    print(f"Generated {len(df_out)} synthetic rows at {SAMPLE_DATA_PATH}")
