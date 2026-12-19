"""Shared Streamlit layout helpers."""

from __future__ import annotations

import streamlit as st

from utils.constants import APP_TAGLINE, APP_TITLE, AUTHOR_NAME


CUSTOM_CSS = """
<style>
    .stApp { background-color: #F4F6F8; }
    [data-testid="stSidebar"] { background-color: #0B1F3A; }
    [data-testid="stSidebar"] * { color: #F4F6F8 !important; }
    [data-testid="stSidebar"] .stRadio label { color: #F4F6F8 !important; }
    .hero {
        background: linear-gradient(135deg, #0B1F3A 0%, #1F4E79 100%);
        color: white;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin-bottom: 0.3rem; font-size: 1.9rem; }
    .hero p { color: #E6EDF5; font-size: 1.05rem; }
    .card {
        background: white;
        border: 1px solid #D9E1EA;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 1px 2px rgba(11, 31, 58, 0.05);
    }
    .card h3 { color: #0B1F3A; margin-top: 0; }
    .disclosure {
        background: #F8F1E7;
        border-left: 5px solid #8A5A12;
        padding: 0.9rem 1rem;
        border-radius: 8px;
        margin: 0.8rem 0 1rem 0;
        color: #1A2332;
    }
    .muted { color: #5B6775; }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #D9E1EA;
        border-radius: 12px;
        padding: 0.6rem 0.8rem;
    }
</style>
"""


def apply_page_style() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    st.sidebar.markdown(f"**{AUTHOR_NAME}**")
    st.sidebar.caption("Unsupervised Machine Learning")
    st.sidebar.markdown("---")
    st.sidebar.caption(APP_TAGLINE)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="card">
            <h3>{title}</h3>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def disclosure(text: str) -> None:
    st.markdown(f'<div class="disclosure"><strong>Dataset disclosure.</strong> {text}</div>', unsafe_allow_html=True)


def page_title(title: str, caption: str | None = None) -> None:
    st.markdown(f"## {title}")
    if caption:
        st.caption(caption)


def footer() -> None:
    st.markdown("---")
    st.caption(f"{APP_TITLE}  ·  {APP_TAGLINE}")
