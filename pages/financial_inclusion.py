import pandas as pd
import streamlit as st

from utils.constants import (
    EDUCATION_OPTIONS,
    EMPLOYMENT_OPTIONS,
    FINANCIAL_CLUSTER_ACTIONS,
    FINANCIAL_CLUSTER_NAMES,
    FINANCIAL_CLUSTER_TRAITS,
    FINANCIAL_COLORS,
    FINANCIAL_FEATURES,
    FINANCIAL_REPORT,
    GENDER_OPTIONS,
    PROVINCE_OPTIONS,
    RESIDENCE_OPTIONS,
    SYNTHETIC_DISCLOSURE,
)
from utils.financial_processing import financial_form_to_raw
from utils.loaders import get_financial_labeled, get_financial_pipeline, get_financial_raw
from utils.prediction import predict_financial
from utils.ui import card, disclosure, footer, hero
from utils.visualization import bar_counts, grouped_means, pca_scatter, pie_counts, variance_chart

hero(
    "Segmenting Financial Inclusion Behaviour in Rwanda Using Unsupervised Learning",
    "Project 2 identifies groups of adults with different financial behaviours, including savings, financial literacy, emergency funds and financial product usage.",
)

disclosure(SYNTHETIC_DISCLOSURE)

pipeline = get_financial_pipeline()
labeled = get_financial_labeled()
raw = get_financial_raw()

section = st.radio(
    "Project section",
    [
        "Overview",
        "Cluster profiles",
        "Behaviour analysis",
        "PCA and methods",
        "Evaluation",
        "Assign one respondent",
        "CSV upload",
    ],
    horizontal=True,
    key="financial_section",
    label_visibility="collapsed",
)

if section == "Overview":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original rows", FINANCIAL_REPORT["original_rows"])
    m2.metric("Respondents after cleaning", FINANCIAL_REPORT["respondents"])
    m3.metric("Engineered features", FINANCIAL_REPORT["n_features"])
    m4.metric("Clusters", FINANCIAL_REPORT["n_clusters"])

    st.write(
        "The objective is to understand different financial inclusion profiles and recommend appropriate interventions. "
        "Gender, province, residence and employment status were kept for descriptive analysis and were not used as clustering features."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_counts(labeled["cluster"], "Respondents by cluster", FINANCIAL_COLORS, FINANCIAL_CLUSTER_NAMES),
            width='stretch',
        )
    with c2:
        st.plotly_chart(
            pie_counts(labeled["cluster"], "Cluster share", FINANCIAL_CLUSTER_NAMES, FINANCIAL_COLORS),
            width='stretch',
        )
    st.dataframe(labeled, width='stretch', hide_index=True)
    st.download_button(
        "Download original clustered results",
        labeled.to_csv(index=False).encode("utf-8"),
        file_name="financial_inclusion_with_clusters.csv",
        mime="text/csv",
    )

elif section == "Cluster profiles":
    st.markdown("#### Financial behaviour segmentation")
    for cluster_id, name in FINANCIAL_CLUSTER_NAMES.items():
        subset = labeled[labeled["cluster"] == cluster_id]
        card(
            f"Cluster {cluster_id}: {name}",
            f"{len(subset)} respondents ({len(subset) / len(labeled) * 100:.1f}%). "
            f"{FINANCIAL_CLUSTER_TRAITS[cluster_id]} Suggested action: {FINANCIAL_CLUSTER_ACTIONS[cluster_id]}",
        )
    profile = labeled.groupby("cluster")[FINANCIAL_FEATURES].mean().round(2)
    profile["Respondents"] = labeled.groupby("cluster").size()
    st.dataframe(profile, width='stretch')
    st.caption(
        "These recommendations are suggestions derived from the synthetic dataset. They are not proven national policy outcomes."
    )

    st.markdown("#### Demographic check")
    st.write(
        "The original report found that the clusters are not copies of province, residence or employment. "
        "Rural share stays between about 62% and 69% in every cluster."
    )
    st.dataframe(pd.crosstab(labeled["cluster"], labeled["residence"], normalize="index").mul(100).round(1))

elif section == "Behaviour analysis":
    st.markdown("#### Savings behaviour analysis")
    st.plotly_chart(
        grouped_means(labeled, "cluster", "savings_channels_count", "Average savings channels by cluster", FINANCIAL_CLUSTER_NAMES),
        width='stretch',
    )
    st.markdown("#### Emergency fund analysis")
    emergency = labeled.groupby("cluster")["has_emergency_fund"].mean().mul(100).round(1)
    st.bar_chart(emergency.rename("Emergency fund ownership (%)"))
    st.write(
        "Cluster 1 has 0% emergency-fund ownership. Cluster 2 has 100%. "
        "Cluster 3 has 18.4% and Cluster 4 has 28.2%."
    )
    st.markdown("#### Financial literacy analysis")
    l1, l2 = st.columns(2)
    with l1:
        st.plotly_chart(
            grouped_means(labeled, "cluster", "literacy_score", "Average literacy score", FINANCIAL_CLUSTER_NAMES),
            width='stretch',
        )
    with l2:
        st.plotly_chart(
            grouped_means(labeled, "cluster", "education_rank", "Average education rank", FINANCIAL_CLUSTER_NAMES),
            width='stretch',
        )
    st.markdown("#### Financial product usage")
    st.plotly_chart(
        grouped_means(labeled, "cluster", "products_count", "Average number of financial products", FINANCIAL_CLUSTER_NAMES),
        width='stretch',
    )
    product_share = labeled.groupby("cluster")[
        ["uses_mobile_money", "has_bank_account", "uses_sacco", "uses_mfi", "has_insurance", "has_pension"]
    ].mean().mul(100).round(1)
    st.dataframe(product_share, width='stretch')

elif section == "PCA and methods":
    st.markdown("#### PCA visualization")
    st.write(
        "Seven PCA components explain 80.9% of variance. The first two components explain only 25.8%. "
        "PC1 is Financial knowledge and education. PC2 is Planning habit versus savings assets. "
        "The financial inclusion clusters overlap in this two-dimensional view."
    )
    st.plotly_chart(
        variance_chart(pipeline["metrics"]["pca_explained_variance_ratio"], "Financial inclusion PCA explained variance"),
        width='stretch',
    )
    st.plotly_chart(
        pca_scatter(labeled, "cluster", "Clusters in PCA space", FINANCIAL_CLUSTER_NAMES, FINANCIAL_COLORS),
        width='stretch',
    )
    loadings = pd.DataFrame(
        pipeline["pca_2d"].components_.T,
        index=FINANCIAL_FEATURES,
        columns=["PC1", "PC2"],
    ).round(3)
    st.dataframe(loadings, width='stretch')

    st.markdown("#### Hierarchical clustering comparison")
    st.write(
        "Ward hierarchical clustering was fitted with k = 4. Agreement with K-Means is moderate (ARI 0.551). "
        "K-Means clusters 1 and 2 are recovered almost completely; clusters 3 and 4 are softer."
    )
    st.dataframe(pd.crosstab(labeled["cluster"], labeled["cluster_hier"]), width='stretch')
    st.caption("Rows are K-Means clusters after size-based numbering. Columns are hierarchical cluster labels.")

elif section == "Evaluation":
    st.markdown("#### Model evaluation dashboard")
    e1, e2, e3 = st.columns(3)
    e1.metric("Silhouette", "0.101")
    e2.metric("Davies-Bouldin", "2.405")
    e3.metric("Calinski-Harabasz", "137.6")
    e4, e5, e6 = st.columns(3)
    e4.metric("Stability ARI", "0.627")
    e5.metric("Hierarchical ARI", "0.551")
    e6.metric("PCA 2D variance", "25.8%")
    st.warning(
        "The silhouette score is low, so the clusters touch and overlap. They remain higher than random labels, "
        "and the core of each group is reasonably stable, but the borders move. Interpret the segments as broad behavioural profiles, not perfectly separated groups."
    )
    st.markdown(
        """
        - Silhouette is highest at k = 2, then stays almost flat from k = 4 onward.
        - k = 4 was chosen because two groups are too coarse, the elbow is flattening, and four profiles are usable for suggested actions.
        - Stability testing used 30 repeats on 80% samples. Mean ARI with the main result is 0.627.
        """
    )

elif section == "Assign one respondent":
    st.markdown("#### Individual respondent analysis")
    st.write(
        "Complete the survey fields used by the original feature engineering. "
        "The app rebuilds the nine clustering features, applies the saved income caps and scaler, and assigns a K-Means cluster."
    )
    with st.form("financial_form"):
        c1, c2, c3 = st.columns(3)
        respondent_id = c1.text_input("respondent_id (optional)", value="SYN-NEW")
        age = c2.number_input("age", min_value=16, max_value=100, value=34, step=1)
        gender = c3.selectbox("gender", GENDER_OPTIONS)
        province = c1.selectbox("province", PROVINCE_OPTIONS)
        residence = c2.selectbox("residence", RESIDENCE_OPTIONS)
        education = c3.selectbox("education_level", EDUCATION_OPTIONS, index=1)
        employment = c1.selectbox("employment_status", EMPLOYMENT_OPTIONS)
        income = c2.number_input("monthly_income_rwf", min_value=1.0, value=115000.0, step=1000.0)
        income_sources = c3.number_input("income_sources_count", min_value=1, max_value=5, value=2, step=1)
        savings = c1.number_input("savings_channels_count", min_value=0, max_value=5, value=1, step=1)
        emergency = c2.selectbox("has_emergency_fund", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        business_owner = c3.selectbox("business_owner", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        st.markdown("Literacy questions (1 = correct, 0 = not correct)")
        lit = []
        lit_cols = st.columns(5)
        for i, col in enumerate(lit_cols, start=1):
            lit.append(col.selectbox(f"literacy_q{i}", [0, 1], key=f"lit_{i}"))

        st.markdown("Financial products")
        pcols = st.columns(6)
        products = {
            "uses_mobile_money": pcols[0].selectbox("Mobile money", [0, 1]),
            "has_bank_account": pcols[1].selectbox("Bank account", [0, 1]),
            "uses_sacco": pcols[2].selectbox("SACCO", [0, 1]),
            "uses_mfi": pcols[3].selectbox("MFI", [0, 1]),
            "has_insurance": pcols[4].selectbox("Insurance", [0, 1]),
            "has_pension": pcols[5].selectbox("Pension", [0, 1]),
        }
        st.markdown("Planning habits")
        h1, h2, h3 = st.columns(3)
        uses_budget = h1.selectbox("uses_budget", [0, 1])
        tracks = h2.selectbox("tracks_expenses", [0, 1])
        goal = h3.selectbox("has_financial_goal", [0, 1])
        submitted = st.form_submit_button("Assign cluster")

    if submitted:
        values = {
            "respondent_id": respondent_id,
            "age": age,
            "gender": gender,
            "province": province,
            "residence": residence,
            "education_level": education,
            "employment_status": employment,
            "business_owner": business_owner,
            "monthly_income_rwf": income,
            "income_sources_count": income_sources,
            "uses_budget": uses_budget,
            "tracks_expenses": tracks,
            "savings_channels_count": savings,
            "has_formal_savings": 0,
            "has_emergency_fund": emergency,
            "experienced_financial_shock": 0,
            "has_financial_goal": goal,
            "business_finance_need": 0,
            "formal_financial_service_access": 0,
            "literacy_q1": lit[0],
            "literacy_q2": lit[1],
            "literacy_q3": lit[2],
            "literacy_q4": lit[3],
            "literacy_q5": lit[4],
            **products,
        }
        result, errors, _info = predict_financial(financial_form_to_raw(values), pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            row = result.iloc[0]
            st.success(f"Assigned cluster {int(row['cluster'])}: {row['Segment']}")
            st.write(row["Characteristics"])
            st.info(
                "Suggested action from the synthetic-data profiles: " + row["Recommended_Action"]
            )
            st.caption("This assignment is a model result on a simulated-data pipeline. It is not an official classification of a real citizen.")
            st.plotly_chart(
                pca_scatter(
                    labeled,
                    "cluster",
                    "Training respondents with the new record marked",
                    FINANCIAL_CLUSTER_NAMES,
                    FINANCIAL_COLORS,
                    extra=result,
                ),
                width='stretch',
            )

elif section == "CSV upload":
    st.markdown("#### CSV upload and segmentation")
    st.write(
        "Upload either the original survey schema or a file that already contains the nine engineered features. "
        "Raw files follow the original cleaning rules, using the saved employment medians and income caps."
    )
    st.download_button(
        "Download a sample financial CSV",
        raw.head(8).to_csv(index=False).encode("utf-8"),
        file_name="financial_sample.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Upload financial inclusion records", type=["csv"], key="fi_upload")
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"The file could not be read as CSV: {exc}")
        else:
            result, errors, info = predict_financial(incoming, pipeline, allow_imputation=True)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                st.success(f"Segmented {len(result)} respondents using schema: {info.get('schema')}.")
                st.dataframe(result, width='stretch', hide_index=True)
                st.plotly_chart(
                    bar_counts(result["cluster"], "Uploaded respondents by cluster", FINANCIAL_COLORS, FINANCIAL_CLUSTER_NAMES),
                    width='stretch',
                )
                st.download_button(
                    "Download segmentation results",
                    result.to_csv(index=False).encode("utf-8"),
                    file_name="financial_segmentation_results.csv",
                    mime="text/csv",
                )

st.markdown("### Limitations")
st.write(
    "The data is simulated. The method can be demonstrated, but the findings would need to be repeated on real survey data before any real programme is designed. "
    "The clusters overlap, self-reported counts do not show amounts saved, and the suggested actions are academic recommendations from this synthetic file."
)

footer()
