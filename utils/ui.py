"""Shared Streamlit layout helpers."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .stApp { background-color: #F4F6F8; }
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .hero {
        background: linear-gradient(135deg, #0B1F3A 0%, #1F4E79 100%);
        color: white;
        padding: 1.6rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        color: white;
        margin: 0;
        font-size: clamp(1.15rem, 2.4vw, 1.85rem);
        line-height: 1.3;
    }
    .project-card {
        background: white;
        border: 1px solid #D9E1EA;
        border-radius: 16px;
        padding: 1.4rem 1.3rem 1.1rem 1.3rem;
        min-height: 150px;
        box-shadow: 0 1px 2px rgba(11, 31, 58, 0.06);
        margin-bottom: 0.7rem;
    }
    .project-kicker {
        color: #2F5D8C;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-size: 0.82rem;
        margin-bottom: 0.45rem;
    }
    .project-card h2 {
        color: #0B1F3A;
        margin: 0;
        font-size: clamp(1.15rem, 2vw, 1.45rem);
        line-height: 1.3;
    }
    .project-heading {
        color: #0B1F3A;
        font-size: clamp(1.1rem, 2.2vw, 1.55rem);
        font-weight: 700;
        padding-top: 0.35rem;
    }
    .card {
        background: white;
        border: 1px solid #D9E1EA;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #D9E1EA;
        border-radius: 12px;
        padding: 0.6rem 0.8rem;
    }
    @media (max-width: 768px) {
        .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
        .hero { padding: 1.1rem 1rem; border-radius: 12px; }
        .project-card { min-height: auto; padding: 1.1rem 1rem 0.9rem 1rem; }
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    }
</style>
"""


def apply_page_style() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def hero(title: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
