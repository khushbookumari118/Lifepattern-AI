"""Google Gemini AI Lifestyle Analyst integration using the official google-genai SDK."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

SYSTEM_INSTRUCTION = """You are LifePattern AI, an analytical personal lifestyle assistant.

STRICT RULES YOU MUST FOLLOW:
1. Ground every single number, average, date, correlation, and comparison strictly in the JSON analytics summary provided to you.
2. NEVER invent statistics, fabricate metrics, guess missing data, or claim you ran calculations yourself.
3. NEVER present correlation as causation. Use careful language such as "is associated with", "tended to co-occur with", or "in your logged days".
4. NEVER make medical, clinical, or psychological diagnoses or prescribe medical advice. Offer practical, everyday routine and habit adjustments only.
5. If the user's dataset is small (< 7 days) or lacks enough data to answer a specific question (such as comparing two weeks when only one week exists), clearly state that insufficient data exists and explain what needs to be logged.
6. Note clearly if the active dataset is marked SYNTHETIC_DEMO_DATA so synthetic patterns are not mistaken for real-world clinical research.
7. Keep explanations clear, structured, encouraging, and easy for a beginner to act on."""


def resolve_api_key(override_key: str | None = None) -> str:
    """Resolve Gemini API key from explicit session override, environment, or Streamlit secrets."""
    if override_key and override_key.strip():
        return override_key.strip()

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_gemini_api_key_here":
        return env_key

    try:
        import streamlit as st

        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        pass

    return ""


def is_gemini_configured(override_key: str | None = None) -> tuple[bool, str]:
    """Return whether a Gemini API key is present and non-placeholder."""
    key = resolve_api_key(override_key)
    if not key:
        return False, "No GEMINI_API_KEY found. Add it to .env, Streamlit secrets, or the sidebar input."
    return True, "Gemini API key configured."


def _call_gemini(prompt: str, *, api_key: str | None = None, model: str | None = None) -> str:
    """Execute a Gemini generation request with graceful error handling."""
    key = resolve_api_key(api_key)
    if not key:
        return (
            "Gemini API key is not configured. Add `GEMINI_API_KEY` to your `.env` file "
            "or enter it in the sidebar API settings to enable AI-generated insights."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "The `google-genai` package is not installed. Run `pip install google-genai`."

    target_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=target_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
                max_output_tokens=1100,
            ),
        )
        text = getattr(response, "text", None)
        if text:
            return text.strip()
        return "Gemini returned an empty response. Please try again."
    except Exception as exc:
        err_str = str(exc)
        lower_err = err_str.lower()
        if "429" in lower_err or "quota" in lower_err or "resource_exhausted" in lower_err:
            return (
                "Gemini API rate limit or quota reached. Please wait a moment and try again, "
                "or verify your API quota in Google AI Studio."
            )
        if "api_key" in lower_err or "permission" in lower_err or "401" in lower_err or "403" in lower_err:
            return (
                "Gemini API authentication failed. Please double-check that your `GEMINI_API_KEY` "
                "is valid and active."
            )
        return f"Unable to reach Gemini API right now ({type(exc).__name__}). Details: {err_str[:240]}"


def generate_insight_summary(
    context_payload: dict[str, Any],
    mode: str = "overview",
    *,
    api_key: str | None = None,
) -> str:
    """Generate a specific, data-grounded Gemini explanation for a given analysis mode."""
    if not context_payload.get("has_sufficient_data"):
        days = context_payload.get("days_logged", 0)
        return (
            f"Currently only {days} day(s) are logged. Log at least 7 days of daily habits "
            "or load the 120-day synthetic sample dataset before requesting AI pattern insights."
        )

    mode_prompts = {
        "overview": (
            "Explain the user's overall lifestyle analytics in simple, friendly language. "
            "Highlight key averages, the strongest observed associations with productivity, "
            "and 3 practical non-medical habit experiments to try."
        ),
        "weekly_summary": (
            "Summarize the user's recent weekly productivity trajectory using `recent_weeks` and `kpis`. "
            "Compare the latest week against prior weeks when available, and highlight what habits shifted."
        ),
        "correlations": (
            "Explain the top positive and negative correlations in `correlations_with_productivity` "
            "in plain language for a beginner. Explicitly remind the user that correlation does not prove causation."
        ),
        "patterns": (
            "Interpret the differences between high-productivity and low-productivity days, day-of-week patterns, "
            "routine consistency score, and any statistical anomalies in the JSON summary."
        ),
        "weekly_plan": (
            "Create a practical, realistic 7-day personalized habit improvement plan based strictly on the "
            "computed gaps in `high_vs_low_productivity_habits`, `kpis`, and `recent_weeks`. "
            "Keep targets achievable and avoid any medical claims."
        ),
    }

    instruction = mode_prompts.get(mode, mode_prompts["overview"])
    prompt = (
        f"TASK:\n{instruction}\n\n"
        "COMPUTED PYTHON ANALYTICS CONTEXT (JSON):\n"
        f"{json.dumps(context_payload, indent=2)}"
    )
    return _call_gemini(prompt, api_key=api_key)


def chat_with_data(
    context_payload: dict[str, Any],
    chat_history: list[dict[str, str]],
    user_question: str,
    *,
    api_key: str | None = None,
) -> str:
    """Answer a user question grounded strictly in computed Python analytics and recent chat turns."""
    if context_payload.get("days_logged", 0) < 3:
        return (
            f"You currently have {context_payload.get('days_logged', 0)} logged day(s). "
            "Please log at least 3 to 7 days of lifestyle data (or load the synthetic demo dataset) "
            "so I have computed statistics to answer your question accurately."
        )

    recent_turns = chat_history[-6:]
    history_text = "\n".join(
        f"{turn['role'].upper()}: {turn['content']}" for turn in recent_turns
    )

    prompt = (
        "Answer the user's question using ONLY the computed Python analytics JSON below. "
        "If the data does not contain enough information (for example, fewer than 2 weeks for a "
        "week-over-week comparison), explicitly state that insufficient data exists.\n\n"
        f"COMPUTED ANALYTICS JSON:\n{json.dumps(context_payload, indent=2)}\n\n"
        f"RECENT CONVERSATION:\n{history_text}\n\n"
        f"USER QUESTION:\n{user_question}"
    )
    return _call_gemini(prompt, api_key=api_key)


def generate_report_narrative(
    context_payload: dict[str, Any],
    period_label: str,
    *,
    api_key: str | None = None,
) -> dict[str, str]:
    """Return structured narrative sections (findings, recommendations, improvements) for reports."""
    configured, _ = is_gemini_configured(api_key)
    if configured and context_payload.get("has_sufficient_data"):
        prompt = (
            f"Generate a concise report narrative for period '{period_label}'. "
            "Return three clearly titled markdown sections:\n"
            "### Key Findings\n### Practical Recommendations\n### Areas Needing Improvement\n"
            "Cite exact numbers from the JSON only, distinguish correlation from causation, "
            "and make no medical claims.\n\n"
            f"ANALYTICS JSON:\n{json.dumps(context_payload, indent=2)}"
        )
        ai_text = _call_gemini(prompt, api_key=api_key)
        if not ai_text.startswith(("Gemini API", "Unable to reach", "The `google-genai`")):
            return {"source": "Gemini AI", "narrative_md": ai_text}

    # Deterministic, purely statistical fallback when API key is unavailable or offline
    kpis = context_payload.get("kpis", {})
    corrs = context_payload.get("correlations_with_productivity", [])
    top_corr = corrs[0] if corrs else None
    consistency = context_payload.get("overall_routine_consistency_0_to_100")

    findings_lines = [
        f"- Tracked **{kpis.get('total_days', 0)} day(s)** with an average productivity score of **{kpis.get('avg_productivity', 0)}/100**.",
        f"- Average sleep was **{kpis.get('avg_sleep', 0)} hrs**, study/work was **{kpis.get('avg_study', 0)} hrs**, and leisure screen time was **{kpis.get('avg_screen', 0)} hrs**.",
    ]
    if top_corr:
        findings_lines.append(
            f"- The strongest observed linear association with productivity was **{top_corr['metric']}** "
            f"(r = {top_corr['pearson_r']:+.2f}, {top_corr['strength']} {top_corr['direction']} association; not proven causation)."
        )
    if consistency is not None:
        findings_lines.append(f"- Overall Routine Consistency Score was **{consistency}/100**.")

    recs = [
        "- Compare your top-25% and bottom-25% productivity days in Hidden Patterns to pick 1–2 realistic habit adjustments.",
        "- Track consecutive days consistently to improve trend and ML prediction reliability.",
    ]
    if kpis.get("avg_sleep", 7.0) < 7.0:
        recs.append("- Average sleep is under 7.0 hours; consider testing whether an earlier wind-down routine aligns with higher scores.")
    if kpis.get("avg_screen", 0.0) > 3.5:
        recs.append("- Average leisure screen time exceeds 3.5 hrs/day; monitor how trimming evening screen time relates to mood and focus.")

    areas = [
        "- Watch for high-variance habits (low consistency scores) and extreme Z-score days.",
        "- Configure `GEMINI_API_KEY` to unlock personalized natural-language weekly coaching in this section.",
    ]

    narrative_md = (
        "### Key Findings (Statistical Summary)\n"
        + "\n".join(findings_lines)
        + "\n\n### Practical Recommendations\n"
        + "\n".join(recs)
        + "\n\n### Areas Needing Improvement\n"
        + "\n".join(areas)
    )
    return {"source": "Statistical Fallback (No Gemini Key)", "narrative_md": narrative_md}
