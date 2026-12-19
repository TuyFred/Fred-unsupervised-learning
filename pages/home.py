import streamlit as st

from utils.constants import APP_TAGLINE, APP_TITLE, AUTHOR_NAME, FINANCIAL_REPORT, ISOKO_REPORT
from utils.ui import card, footer, hero

hero(
    APP_TITLE,
    f"{APP_TAGLINE}<br>An academic portfolio for exploring two unsupervised learning projects.",
)

st.markdown(
    f"""
    Welcome. This website presents the practical machine learning work of **{AUTHOR_NAME}**.
    Lecturers, students and other visitors can inspect the original methods, review the reported
    results, and test both clustering models from one public application.
    """
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Projects", "2")
c2.metric("Isoko customers", f"{ISOKO_REPORT['unique_customers']}")
c3.metric("Financial respondents", f"{FINANCIAL_REPORT['respondents']}")
c4.metric("Learning type", "Unsupervised")

st.markdown("### Explore the two projects")
left, right = st.columns(2)
with left:
    card(
        "Project 1 · Isoko Customer Segmentation",
        "Customer Segmentation Using Unsupervised Learning — Isoko Supermarket. "
        "K-Means with k = 3 groups 300 unique customers by shopping behaviour. "
        "The best silhouette score is 0.55. Hierarchical clustering agrees strongly (ARI 0.9783).",
    )
    st.page_link("pages/isoko.py", label="Open the Isoko dashboard", icon="🛒")
with right:
    card(
        "Project 2 · Financial Inclusion Behaviour in Rwanda",
        "Segmenting Financial Inclusion Behaviour in Rwanda Using Unsupervised Learning. "
        "K-Means with k = 4 profiles 1,500 simulated respondents. "
        "The clusters overlap, so they are broad behavioural profiles rather than perfectly separated groups.",
    )
    st.page_link("pages/financial_inclusion.py", label="Open the financial inclusion dashboard", icon="📘")

st.markdown("### What visitors can do")
a, b, c = st.columns(3)
with a:
    card("Inspect the original work", "Each project keeps its own dataset, preprocessing, saved scaler, K-Means model and PCA transformation.")
with b:
    card("Test the models", "Enter one record or upload a CSV. The app validates the inputs, applies the original preprocessing and returns the report segment name.")
with c:
    card("Compare the studies", "The comparison page places dataset size, algorithms, silhouette scores, PCA variance and limitations side by side.")

st.info(
    "Both datasets used in these practical projects are simulated training files. "
    "Project 2 is a synthetic survey-style dataset and must not be read as official Rwanda statistics."
)

st.markdown("### Navigation")
n1, n2, n3 = st.columns(3)
with n1:
    st.page_link("pages/comparison.py", label="Compare the Projects", icon="⚖️")
with n2:
    st.page_link("pages/methodology.py", label="Machine Learning Methodology", icon="🧪")
with n3:
    st.page_link("pages/about.py", label="About Fred Tuyishime", icon="👤")

footer()
