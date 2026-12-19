import pandas as pd
import streamlit as st

from utils.constants import (
    DISTRICT_OPTIONS,
    GENDER_OPTIONS,
    ISOKO_CLUSTER_ACTIONS,
    ISOKO_CLUSTER_NAMES,
    ISOKO_CLUSTER_TRAITS,
    ISOKO_COLORS,
    ISOKO_FEATURES,
    ISOKO_REPORT,
)
from utils.loaders import get_isoko_labeled, get_isoko_pipeline, get_isoko_raw
from utils.prediction import predict_isoko
from utils.ui import card, footer, hero
from utils.visualization import bar_counts, grouped_means, pca_scatter, pie_counts, variance_chart

hero(
    "Customer Segmentation Using Unsupervised Learning — Isoko Supermarket",
    "Project 1 identifies customers with similar shopping behaviours to support targeted marketing strategies.",
)

st.caption(
    "Isoko Supermarket is a fictional supermarket in Kigali. The dataset is simulated for academic training and does not describe real people."
)

pipeline = get_isoko_pipeline()
labeled = get_isoko_labeled()
raw = get_isoko_raw()

section = st.radio(
    "Project section",
    [
        "Dashboard",
        "Profiles and actions",
        "Spending and Mobile Money",
        "PCA",
        "Assign one customer",
        "CSV upload",
    ],
    horizontal=True,
    key="isoko_section",
    label_visibility="collapsed",
)

if section == "Dashboard":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original rows", ISOKO_REPORT["original_rows"])
    m2.metric("Unique customers", ISOKO_REPORT["unique_customers"])
    m3.metric("Clusters", ISOKO_REPORT["n_clusters"])
    m4.metric("Silhouette (k=3)", f"{ISOKO_REPORT['silhouette']:.2f}")

    st.markdown("#### Research background")
    st.write(
        "The original file contains 305 rows and 10 columns. After five exact duplicate rows were removed, "
        "300 unique customers remained. Clustering uses seven numeric features. CustomerID is an identifier. "
        "Gender and District describe the groups and are not clustering features."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_counts(labeled["KMeans_Cluster"], "Customer count by cluster", ISOKO_COLORS, ISOKO_CLUSTER_NAMES),
            width='stretch',
        )
    with c2:
        st.plotly_chart(
            pie_counts(labeled["KMeans_Cluster"], "Cluster share", ISOKO_CLUSTER_NAMES, ISOKO_COLORS),
            width='stretch',
        )

    st.markdown("#### Evaluation results from the original work")
    e1, e2, e3 = st.columns(3)
    e1.metric("Best silhouette", "0.55 at k = 3")
    e2.metric("Hierarchical ARI", "0.9783")
    e3.metric("PCA, first two components", "87.94%")

    st.markdown("#### Clustered customer table")
    st.dataframe(labeled, width='stretch', hide_index=True)
    st.download_button(
        "Download original clustered results",
        labeled.to_csv(index=False).encode("utf-8"),
        file_name="isoko_customers_with_clusters.csv",
        mime="text/csv",
    )

elif section == "Profiles and actions":
    st.markdown("#### Cluster interpretation")
    for cluster_id, name in ISOKO_CLUSTER_NAMES.items():
        subset = labeled[labeled["KMeans_Cluster"] == cluster_id]
        card(
            f"Cluster {cluster_id}: {name}",
            f"{len(subset)} customers ({len(subset) / len(labeled) * 100:.2f}%). "
            f"{ISOKO_CLUSTER_TRAITS[cluster_id]} Recommended action: {ISOKO_CLUSTER_ACTIONS[cluster_id]}",
        )

    profile = labeled.groupby("KMeans_Cluster")[ISOKO_FEATURES].mean().round(2)
    profile["Customers"] = labeled.groupby("KMeans_Cluster").size()
    profile["Percent"] = (profile["Customers"] / len(labeled) * 100).round(2)
    st.dataframe(profile, width='stretch')

    st.markdown("#### Gender and district are descriptive only")
    g1, g2 = st.columns(2)
    with g1:
        st.dataframe(pd.crosstab(labeled["KMeans_Cluster"], labeled["Gender"], normalize="index").mul(100).round(1))
    with g2:
        st.dataframe(pd.crosstab(labeled["KMeans_Cluster"], labeled["District"], normalize="index").mul(100).round(1))
    st.caption("Gender and district are spread across the clusters, so they do not define the segments.")

    st.markdown("#### k = 4 check from the original notebook")
    st.write(
        "The elbow plot also supports k = 4. In that check, Clusters 0 and 2 stay the same, while Cluster 1 splits into "
        "newest young low-spend customers and middle-income customers. The k = 3 solution remains the main result because it has the highest silhouette score and is simpler to act on."
    )

elif section == "Spending and Mobile Money":
    st.markdown("#### Customer spending comparisons")
    s1, s2 = st.columns(2)
    with s1:
        st.plotly_chart(
            grouped_means(labeled, "KMeans_Cluster", "AvgBasket_RWF", "Average basket by cluster", ISOKO_CLUSTER_NAMES),
            width='stretch',
        )
    with s2:
        st.plotly_chart(
            grouped_means(labeled, "KMeans_Cluster", "MonthlyIncome_RWF", "Average monthly income by cluster", ISOKO_CLUSTER_NAMES),
            width='stretch',
        )
    st.markdown("#### Mobile Money usage analysis")
    st.plotly_chart(
        grouped_means(labeled, "KMeans_Cluster", "MoMoPayment_Percent", "Average Mobile Money payment share", ISOKO_CLUSTER_NAMES),
        width='stretch',
    )
    st.write(
        "Cluster 0 and Cluster 1 use Mobile Money heavily (about 68.5% and 67.7%). "
        "Cluster 2, the loyal nearby frequent shoppers, uses Mobile Money much less (about 22.8%)."
    )
    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(
            grouped_means(labeled, "KMeans_Cluster", "VisitsPerMonth", "Average visits per month", ISOKO_CLUSTER_NAMES),
            width='stretch',
        )
    with v2:
        st.plotly_chart(
            grouped_means(labeled, "KMeans_Cluster", "Distance_km", "Average distance from the shop", ISOKO_CLUSTER_NAMES),
            width='stretch',
        )

elif section == "PCA":
    st.markdown("#### PCA visualisation")
    st.write(
        "PCA was fitted on the standardised seven features. PC1 is Customer Loyalty and Maturity. "
        "PC2 is Affluence and Basket Size. The first two components explain 87.94% of variance."
    )
    st.plotly_chart(
        variance_chart(pipeline["metrics"]["pca_explained_variance_ratio"], "Isoko PCA explained variance"),
        width='stretch',
    )
    st.plotly_chart(
        pca_scatter(labeled, "KMeans_Cluster", "Customers projected onto PC1 and PC2", ISOKO_CLUSTER_NAMES, ISOKO_COLORS),
        width='stretch',
    )
    loadings = pd.DataFrame(
        pipeline["pca"].components_[:2].T,
        index=ISOKO_FEATURES,
        columns=["PC1 loading", "PC2 loading"],
    ).round(3)
    st.dataframe(loadings, width='stretch')
    st.caption(
        "The scatter plot uses the fitted training PCA. New uploaded customers, if added later, are transformed with this same fitted PCA and are not used to refit it."
    )

elif section == "Assign one customer":
    st.markdown("#### Individual customer cluster assignment")
    st.write("Complete every clustering field. The model uses the original seven features, the saved median imputer, the saved StandardScaler and the saved K-Means model.")
    with st.form("isoko_form"):
        c1, c2, c3 = st.columns(3)
        customer_id = c1.text_input("CustomerID (optional)", value="")
        gender = c2.selectbox("Gender (descriptive only)", GENDER_OPTIONS)
        district = c3.selectbox("District (descriptive only)", DISTRICT_OPTIONS)
        age = c1.number_input("Age", min_value=0.0, max_value=120.0, value=35.0, step=1.0)
        income = c2.number_input("MonthlyIncome_RWF", min_value=0.0, value=250000.0, step=1000.0)
        visits = c3.number_input("VisitsPerMonth", min_value=0.0, value=5.0, step=1.0)
        basket = c1.number_input("AvgBasket_RWF", min_value=0.0, value=10000.0, step=100.0)
        momo = c2.number_input("MoMoPayment_Percent", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
        distance = c3.number_input("Distance_km", min_value=0.0, value=3.0, step=0.1)
        membership = c1.number_input("Membership_Months", min_value=0.0, value=18.0, step=1.0)
        submitted = st.form_submit_button("Assign cluster")

    if submitted:
        record = pd.DataFrame(
            [
                {
                    "CustomerID": customer_id or "NEW",
                    "Gender": gender,
                    "District": district,
                    "Age": age,
                    "MonthlyIncome_RWF": income,
                    "VisitsPerMonth": visits,
                    "AvgBasket_RWF": basket,
                    "MoMoPayment_Percent": momo,
                    "Distance_km": distance,
                    "Membership_Months": membership,
                }
            ]
        )
        result, errors = predict_isoko(record, pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            row = result.iloc[0]
            st.success(f"Assigned cluster {int(row['KMeans_Cluster'])}: {row['Segment']}")
            st.write(row["Characteristics"])
            st.info(f"Recommended marketing action: {row['Recommended_Action']}")
            st.plotly_chart(
                pca_scatter(
                    labeled,
                    "KMeans_Cluster",
                    "Training customers with the new record marked",
                    ISOKO_CLUSTER_NAMES,
                    ISOKO_COLORS,
                    extra=result,
                ),
                width='stretch',
            )
            st.caption("The new point is transformed with the fitted training PCA. The PCA model was not refitted.")

elif section == "CSV upload":
    st.markdown("#### CSV upload and bulk segmentation")
    st.write(
        "Upload a CSV with the seven clustering features. Optional columns: CustomerID, Gender, District. "
        "Missing numeric values are filled with the original training medians. Invalid ranges are rejected."
    )
    sample = raw.head(8).to_csv(index=False).encode("utf-8")
    st.download_button("Download a sample Isoko CSV", sample, file_name="isoko_sample.csv", mime="text/csv")
    uploaded = st.file_uploader("Upload Isoko customers", type=["csv"], key="isoko_upload")
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"The file could not be read as CSV: {exc}")
        else:
            result, errors = predict_isoko(incoming, pipeline, allow_imputation=True)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                st.success(f"Segmented {len(result)} customers with the saved Isoko pipeline.")
                st.dataframe(result, width='stretch', hide_index=True)
                st.plotly_chart(
                    bar_counts(result["KMeans_Cluster"], "Uploaded customers by cluster", ISOKO_COLORS, ISOKO_CLUSTER_NAMES),
                    width='stretch',
                )
                st.plotly_chart(
                    pca_scatter(
                        labeled,
                        "KMeans_Cluster",
                        "Training PCA with uploaded records marked",
                        ISOKO_CLUSTER_NAMES,
                        ISOKO_COLORS,
                        extra=result,
                    ),
                    width='stretch',
                )
                st.download_button(
                    "Download segmentation results",
                    result.to_csv(index=False).encode("utf-8"),
                    file_name="isoko_segmentation_results.csv",
                    mime="text/csv",
                )

st.markdown("### Limitations")
st.write(
    "The dataset is simulated, so the segments may not represent actual Isoko Supermarket customers. "
    "The data does not record responses to previous promotions, so clustering shows behavioural similarity and cannot prove that an offer will cause more purchases."
)

footer()
