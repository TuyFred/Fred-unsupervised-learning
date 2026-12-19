"""FRED TUYISHIME — UNSUPERVISED MACHINE LEARNING.

Choose a project card, test the model, then go back to choose the other project.
"""

import streamlit as st

from utils.constants import APP_TITLE
from utils.testing import render_financial_tester, render_isoko_tester
from utils.ui import apply_page_style, hero

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_page_style()

if "selected_project" not in st.session_state:
    st.session_state.selected_project = None

project = st.session_state.selected_project

if project is None:
    hero(APP_TITLE)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="project-card project-card-1">
                <div class="project-kicker">Project 1</div>
                <h2>Isoko Customer Segmentation</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Project 1", key="open_isoko", width="stretch"):
            st.session_state.selected_project = "isoko"
            st.rerun()
    with right:
        st.markdown(
            """
            <div class="project-card project-card-2">
                <div class="project-kicker">Project 2</div>
                <h2>Financial Inclusion Behaviour in Rwanda</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Project 2", key="open_financial", width="stretch"):
            st.session_state.selected_project = "financial"
            st.rerun()
else:
    top_left, top_right = st.columns([1, 5])
    with top_left:
        if st.button("Back", key="back_to_projects", width="stretch"):
            st.session_state.selected_project = None
            st.rerun()
    with top_right:
        title = (
            "Project 1 · Isoko Customer Segmentation"
            if project == "isoko"
            else "Project 2 · Financial Inclusion Behaviour in Rwanda"
        )
        st.markdown(f"<div class='project-heading'>{title}</div>", unsafe_allow_html=True)

    if project == "isoko":
        render_isoko_tester()
    else:
        render_financial_tester()
