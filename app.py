"""FRED TUYISHIME — UNSUPERVISED MACHINE LEARNING."""

import streamlit as st

from utils.constants import APP_TITLE
from utils.ui import apply_page_style, render_sidebar_brand

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_page_style()
render_sidebar_brand()

pages = [
    st.Page("pages/home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/isoko.py", title="Project 1: Isoko Customer Segmentation", icon="🛒"),
    st.Page(
        "pages/financial_inclusion.py",
        title="Project 2: Financial Inclusion Behaviour in Rwanda",
        icon="📘",
    ),
    st.Page("pages/comparison.py", title="Compare the Projects", icon="⚖️"),
    st.Page("pages/methodology.py", title="Machine Learning Methodology", icon="🧪"),
    st.Page("pages/about.py", title="About Fred Tuyishime", icon="👤"),
]

navigation = st.navigation(pages, position="sidebar")
navigation.run()
