# LifePattern AI — Discover the Hidden Patterns in Your Daily Life

**LifePattern AI** is an end-to-end personal lifestyle analytics, machine learning, and Gemini-assisted web application built with **Python** and **Streamlit**. It transforms daily habit logs (sleep, study/work, screen time, exercise, hydration, breaks, tasks, mood, and productivity) into statistical insights, leakage-free ML predictions, downloadable PDF/CSV reports, and grounded AI coaching.

> **Important Disclaimer:** LifePattern AI performs observational statistical analysis on user-logged or synthetic demonstration data. Correlation does **not** imply causation, and outputs do not constitute medical, clinical, or psychological advice.

---

## Key Features

1. **Home Dashboard**: Executive KPI cards (days tracked, average productivity with 7-day delta, sleep, study/work, screen time, exercise), rolling 7-day productivity trends, and weekly performance summaries.
2. **Daily Lifestyle Tracker**: Validated daily entry form backed by **SQLite** with automatic duplicate-date prevention and record management.
3. **CSV / Excel Upload & Cleaning**: Ingest `.csv`, `.xlsx`, or `.xls` datasets, inspect missing values and duplicate dates, preview cleaned output, download a sample CSV template, and save to SQLite.
4. **Exploratory Data Analysis (EDA)**: Descriptive statistics (mean, median, std dev, min, max, IQR), daily/weekly/monthly trends, Pearson & Spearman correlation heatmaps, and plain-language chart explanations.
5. **Hidden Pattern Discovery**: Top vs. bottom productivity days, quartile habit comparisons, day-of-week performance, routine consistency index (Coefficient of Variation), week-over-week shifts, and Z-score anomaly detection.
6. **Productivity Prediction (Scikit-Learn)**: Compares **Linear Regression** (baseline) and **Random Forest Regressor** using strict split-before-fit `Pipeline`s (MAE, RMSE, R², cross-validation, feature importance, and an interactive What-If simulator). Enforces minimum sample safeguards.
7. **Gemini AI Lifestyle Analyst & Chat**: Uses the official `google-genai` SDK strictly grounded in Python-computed JSON statistics—explaining correlations, summarizing weeks, creating 7-day habit plans, and answering natural-language data questions.
8. **Reports & Insights**: Generates Weekly, Monthly, or Full-Period reports downloadable as **PDF** (with embedded Matplotlib charts) or **CSV**.
9. **Light & Dark Theme**: Built-in sidebar theme toggle with SaaS-inspired styling.

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit Multi-Page UI (app.py + pages/*)"] --> DB["SQLite Persistence (database/db.py)"]
    UI --> Clean["Data Ingestion & Cleaning (modules/data_cleaning.py)"]
    Clean --> DB
    DB --> EDA["Statistical EDA & Pattern Engine (modules/analytics.py)"]
    EDA --> Viz["Plotly & Matplotlib Charts (modules/visualization.py)"]
    EDA --> ML["Scikit-Learn Pipeline (modules/ml_model.py)"]
    EDA --> AI["Gemini AI Analyst (modules/gemini_ai.py)"]
    ML --> AI
    EDA --> Reports["PDF & CSV Report Builder (modules/report_generator.py)"]
    AI --> Reports
```

---

## Project Structure

```text
LifePattern_AI/
├── app.py                        # Main Streamlit entry point & sidebar navigation
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template for GEMINI_API_KEY
├── README.md
├── .streamlit/
│   └── config.toml               # Streamlit UI configuration
├── data/
│   └── sample_lifestyle_data.csv # 120-day synthetic sample dataset
├── database/
│   └── db.py                     # SQLite CRUD & duplicate prevention
├── modules/
│   ├── config.py                 # Canonical schema, aliases, validation bounds
│   ├── sample_data.py            # 120-day synthetic data generator
│   ├── data_cleaning.py          # CSV/Excel ingestion, inspection & cleaning
│   ├── analytics.py              # KPIs, EDA, correlations & pattern discovery
│   ├── visualization.py          # Interactive Plotly + Matplotlib report charts
│   ├── ml_model.py               # Leakage-free Linear Regression & Random Forest
│   ├── gemini_ai.py              # Grounded google-genai integration
│   ├── report_generator.py       # PDF & CSV export builder
│   └── theme.py                  # Light/Dark CSS theme & KPI cards
├── pages/
│   ├── dashboard.py              # 1. Home Dashboard
│   ├── daily_tracker.py          # 2. Daily Tracker
│   ├── upload_data.py            # 3. Upload Dataset
│   ├── data_analytics.py         # 4. Data Analytics (EDA)
│   ├── hidden_patterns.py        # 5. Hidden Patterns
│   ├── predictions.py            # 6. Productivity Prediction
│   ├── ai_assistant.py           # 7. Gemini AI Assistant & Chat
│   └── reports.py                # 8. Reports and Insights
└── tests/
    └── test_lifepattern.py       # Automated pytest suite
```

---

## Installation & Quick Start

1. **Navigate to the project directory**:
   ```bash
   cd LifePattern_AI
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key** (optional for statistical features, required for AI Analyst & Chat):
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Set `GEMINI_API_KEY=your_actual_key` inside `.env` (or enter it in the sidebar **Gemini API Settings** during your session). Never commit `.env` to Git.

5. **Run the application**:
   ```bash
   streamlit run app.py
   ```

6. **Run automated tests**:
   ```bash
   pytest -v
   ```

---

## Synthetic Sample Data Notice

The included `data/sample_lifestyle_data.csv` (120 days) is **100% synthetic** and generated programmatically by `modules/sample_data.py`. It is clearly labeled inside the UI as **SYNTHETIC SAMPLE DATA** so demo observations are never confused with personal logs or real-world clinical research.
