"""End-to-end Streamlit AppTest checks across all 8 LifePattern AI pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_navigates_all_eight_pages_without_errors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    pages = [
        "Home Dashboard",
        "Daily Tracker",
        "Upload Dataset",
        "Data Analytics",
        "Hidden Patterns",
        "Productivity Prediction",
        "Gemini AI Assistant",
        "Reports and Insights",
    ]

    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception raised on page: {page_name} -> {at.exception}"
