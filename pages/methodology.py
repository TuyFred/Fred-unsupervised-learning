import streamlit as st

from utils.constants import FINANCIAL_FEATURES, ISOKO_FEATURES
from utils.ui import card, footer, hero

hero(
    "Machine Learning Methodology",
    "Shared unsupervised workflow, with a separate pipeline for each project.",
)

st.markdown(
    """
    Both practicals follow the same academic sequence: understand the data, clean it, select features,
    standardise, choose the number of clusters, fit K-Means, compare with hierarchical clustering,
    inspect PCA, and interpret the profiles. The two projects never share features, scalers or models.
    """
)

st.markdown("### Shared workflow")
steps = [
    ("1. Explore", "Inspect structure, missing values, duplicates, distributions and correlations."),
    ("2. Clean", "Remove duplicate records and treat missing or invalid values with the method chosen in the original notebook."),
    ("3. Select features", "Keep behavioural numeric features for clustering. Identifiers and many demographic fields are used only for description."),
    ("4. Standardise", "Apply StandardScaler so that distance-based methods are not dominated by large units such as income."),
    ("5. Choose k", "Use the elbow method and silhouette analysis. Project 2 also uses Davies-Bouldin and Calinski-Harabasz."),
    ("6. Cluster", "Fit K-Means as the main model and Ward hierarchical clustering as a comparison."),
    ("7. Reduce with PCA", "Project the scaled features to principal components for visualisation and variance analysis."),
    ("8. Interpret", "Name clusters from their original-unit profiles and write recommended actions from those profiles."),
]
for title, body in steps:
    card(title, body)

st.markdown("### Project 1 pipeline")
st.write("Clustering features:")
st.code(", ".join(ISOKO_FEATURES), language="text")
st.markdown(
    """
    - Original file: 305 rows and 10 columns.
    - Five exact duplicate rows removed, leaving 300 customers.
    - Missing Age, MonthlyIncome_RWF and Distance_km filled with training medians.
    - K-Means: `k = 3`, `random_state = 42`, `n_init = 20`.
    - Hierarchical clustering: Ward linkage, `k = 3`.
    - CustomerID is an identifier. Gender and District are descriptive only.
    """
)

st.markdown("### Project 2 pipeline")
st.write("Clustering features:")
st.code(", ".join(FINANCIAL_FEATURES), language="text")
st.markdown(
    """
    - Original file: 1,505 rows and 30 columns.
    - Five duplicate respondent IDs removed, leaving 1,500 respondents.
    - Residence spelling standardised; invalid incomes set to missing; missing income filled with employment-group medians.
    - Extreme incomes capped at the training 1st and 99th percentiles.
    - Missing literacy_q3 filled with 0; missing education filled with the mode (Primary).
    - Income transformed with `log(1 + cleaned income)` before scaling.
    - K-Means: `k = 4`, `random_state = 42`, `n_init = 50`. Cluster IDs are then numbered from the largest group to the smallest.
    - Hierarchical clustering: Ward linkage, `k = 4`.
    """
)

st.markdown("### Deployment rules used by this website")
st.markdown(
    """
    - New records are scored with the saved training imputer or preprocessing artefacts, the saved StandardScaler, and the saved K-Means model.
    - Feature order is preserved exactly as in the notebooks.
    - PCA charts for new records use the already fitted PCA transformation. The PCA model is not refitted on uploaded files.
    - If a required field is missing or invalid on an individual form, the app refuses to invent a cluster.
    - Original `.joblib` model files were not present in the submitted folders, so the pipelines were retrained from the notebooks and checked against the saved cluster labels.
    """
)

footer()
