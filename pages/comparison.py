import pandas as pd
import streamlit as st

from utils.constants import FINANCIAL_REPORT, ISOKO_REPORT
from utils.ui import footer, hero
from utils.visualization import comparison_bars

hero(
    "Compare the Projects",
    "Two unsupervised studies, two datasets, and two different clustering structures.",
)

comparison = pd.DataFrame(
    [
        ["Dataset size after cleaning", "300 customers", "1,500 respondents"],
        ["Original file", "305 rows, 10 columns", "1,505 rows, 30 columns"],
        ["Clustering features", "7 numeric shopping features", "9 engineered financial-behaviour features"],
        ["Main algorithm", "K-Means", "K-Means"],
        ["Comparison algorithm", "Ward hierarchical clustering", "Ward hierarchical clustering"],
        ["Number of clusters", "3", "4"],
        ["K-Means settings", "random_state=42, n_init=20", "random_state=42, n_init=50"],
        ["Preprocessing", "Duplicate removal, median imputation, StandardScaler", "Duplicate removal, category cleaning, income treatment, feature engineering, StandardScaler"],
        ["Silhouette score", f"{ISOKO_REPORT['silhouette']:.2f} (reported as 0.55)", f"{FINANCIAL_REPORT['silhouette']:.3f}"],
        ["PCA variance", "First two components: 87.94%", "First two components: 25.8%; seven components: 80.9%"],
        ["Hierarchical agreement (ARI)", "0.9783", "0.551"],
        ["Other evaluation", "k chosen with elbow and silhouette", "Davies-Bouldin 2.405; Calinski-Harabasz 137.6; stability ARI 0.627"],
        ["Model limitation", "Simulated supermarket data; no promotion-response outcomes", "Simulated survey data; overlapping clusters; not national statistics"],
    ],
    columns=["Item", "Project 1: Isoko", "Project 2: Financial Inclusion"],
)
st.dataframe(comparison, width='stretch', hide_index=True)

st.markdown("### Selected numeric comparison")
st.plotly_chart(
    comparison_bars(
        ["Silhouette", "Hierarchical ARI", "PCA 2-component variance"],
        [ISOKO_REPORT["silhouette"], ISOKO_REPORT["hierarchical_ari"], ISOKO_REPORT["pca_two_components"] / 100],
        [FINANCIAL_REPORT["silhouette"], FINANCIAL_REPORT["hierarchical_ari"], FINANCIAL_REPORT["pca_two_components"] / 100],
        "Isoko",
        "Financial inclusion",
        "Selected evaluation values",
    ),
    width='stretch',
)

st.warning(
    "Silhouette scores from different datasets are not directly equivalent measures of overall project quality. "
    "A lower silhouette on the financial inclusion data reflects overlapping behavioural profiles in a weakly correlated feature space. "
    "It does not, by itself, mean that Project 2 is a poorer academic study than Project 1."
)

st.markdown("### How to read the difference")
st.markdown(
    """
    - Isoko customers separate clearly. The first two principal components keep 87.94% of the variance, and K-Means almost fully agrees with hierarchical clustering.
    - Financial inclusion features are almost uncorrelated. Seven components are needed to keep 80.9% of the variance, and the first two components keep only 25.8%.
    - Project 2 clusters should therefore be interpreted as broad behavioural profiles, not perfectly separated groups.
    - Recommendations in both projects are suggestions derived from the observed profiles. They are not proven business or policy outcomes.
    """
)

footer()
