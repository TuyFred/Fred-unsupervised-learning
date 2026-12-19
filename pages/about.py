import streamlit as st

from utils.constants import APP_TAGLINE, APP_TITLE, AUTHOR_NAME, GITHUB_REPO
from utils.ui import card, footer, hero

hero(f"About {AUTHOR_NAME}", APP_TAGLINE)

st.markdown(
    f"""
    **{AUTHOR_NAME}** prepared this academic portfolio to present two unsupervised machine learning practicals
    in one professional website.

    The platform is titled **{APP_TITLE}**. It is designed for lecturers, students and other visitors who want
    to inspect the original analysis, understand the modelling choices, and test the saved clustering pipelines.
    """
)

card(
    "Academic purpose",
    "The site documents the exact datasets, features, preprocessing, algorithms and evaluation results from the original notebooks and reports. "
    "It does not replace those sources. Cluster names and recommended actions follow the interpretations written after profiling the trained models.",
)
card(
    "Project 1",
    "Customer Segmentation Using Unsupervised Learning — Isoko Supermarket. "
    "The study groups fictional supermarket customers by shopping behaviour to support targeted marketing suggestions.",
)
card(
    "Project 2",
    "Segmenting Financial Inclusion Behaviour in Rwanda Using Unsupervised Learning. "
    "The study uses a simulated survey-style dataset to form broad financial-behaviour profiles and suggested interventions.",
)

st.markdown("### Source repository")
st.write(GITHUB_REPO)
st.caption("The public application is intended to be deployed from this repository on Streamlit Community Cloud.")

st.markdown("### Responsible use")
st.write(
    "The Isoko records describe a fictional supermarket created for training. "
    "The financial inclusion file is synthetic. Neither project should be used as evidence about real customers or as official national statistics."
)

footer()
