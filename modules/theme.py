"""Modern SaaS-style Light/Dark theming and reusable UI components for LifePattern AI."""

from __future__ import annotations

import html
import streamlit as st


def inject_theme_css(*, dark_mode: bool = False) -> None:
    """Apply clean, modern SaaS styling with Light or Dark palette."""
    if dark_mode:
        bg = "#0B1120"
        surface = "#111827"
        card_border = "#1F2937"
        text_primary = "#F8FAFC"
        text_muted = "#94A3B8"
        sidebar_bg = "#0F172A"
        accent = "#6366F1"
        badge_bg = "rgba(99, 102, 241, 0.16)"
    else:
        bg = "#F8FAFC"
        surface = "#FFFFFF"
        card_border = "#E2E8F0"
        text_primary = "#0F172A"
        text_muted = "#475569"
        sidebar_bg = "#FFFFFF"
        accent = "#4F46E5"
        badge_bg = "rgba(79, 70, 229, 0.10)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text_primary};
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {card_border};
        }}
        h1, h2, h3, h4, p, label, .stMarkdown {{
            color: {text_primary};
        }}
        .lp-hero {{
            background: linear-gradient(135deg, rgba(79,70,229,0.12), rgba(14,165,233,0.10));
            border: 1px solid {card_border};
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
        }}
        .lp-hero-title {{
            font-size: 1.6rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: {text_primary};
        }}
        .lp-hero-sub {{
            font-size: 0.95rem;
            color: {text_muted};
            margin: 0;
        }}
        .lp-card {{
            background-color: {surface};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.75rem;
        }}
        .lp-card-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {text_muted};
            margin-bottom: 0.25rem;
        }}
        .lp-card-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {text_primary};
            line-height: 1.15;
        }}
        .lp-card-sub {{
            font-size: 0.8rem;
            color: {accent};
            margin-top: 0.25rem;
            font-weight: 500;
        }}
        .lp-badge {{
            display: inline-block;
            background-color: {badge_bg};
            color: {accent};
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, *, badge: str | None = None) -> None:
    """Render a consistent SaaS hero header at the top of each page."""
    badge_html = f'<span class="lp-badge">{html.escape(badge)}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="lp-hero">
            {badge_html}
            <div class="lp-hero-title">{html.escape(title)}</div>
            <p class="lp-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean styled KPI metric card."""
    sub_html = f'<div class="lp-card-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="lp-card">
            <div class="lp-card-label">{html.escape(label)}</div>
            <div class="lp-card-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
