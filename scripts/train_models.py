"""Reproduce the original notebook pipelines and save deployment artefacts.

Original trained model files were not available in the project folders.
This script retrains the exact pipelines from the notebooks and verifies
that cluster labels match the saved notebook outputs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.constants import FINANCIAL_FEATURES, ISOKO_FEATURES
from utils.financial_processing import (
    clean_financial_training,
    engineer_financial_features,
    fit_financial_scaler,
    load_raw_financial,
    scale_financial_features,
)
from utils.isoko_processing import (
    apply_isoko_imputer,
    fit_isoko_imputer,
    fit_isoko_scaler,
    load_raw_isoko,
    prepare_training_frame,
    scale_isoko_features,
)
from utils.paths import DATA_DIR, MODELS_DIR


def train_isoko() -> dict:
    raw = load_raw_isoko(DATA_DIR / "isoko_customers.csv")
    df, notes = prepare_training_frame(raw)
    imputer = fit_isoko_imputer(df)
    df = apply_isoko_imputer(df, imputer)
    scaler = fit_isoko_scaler(df)
    X = scale_isoko_features(df, scaler)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X)
    hierarchical = AgglomerativeClustering(n_clusters=3, linkage="ward")
    hier_labels = hierarchical.fit_predict(X)
    pca = PCA(random_state=42)
    pca.fit(X)
    pca_2d = PCA(n_components=2, random_state=42)
    coords = pca_2d.fit_transform(X)

    df = df.copy()
    df["KMeans_Cluster"] = labels
    df["Hierarchical_Cluster"] = hier_labels
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]

    saved_path = ROOT / "ISOKO_CUSTOMER_SEGMENTATION" / "outputs" / "results" / "isoko_customers_with_clusters.csv"
    label_match = None
    if saved_path.exists():
        saved = pd.read_csv(saved_path)
        label_match = bool(np.array_equal(labels, saved["KMeans_Cluster"].to_numpy()))

    metrics = {
        "n_customers": int(len(df)),
        "cluster_sizes": pd.Series(labels).value_counts().sort_index().astype(int).to_dict(),
        "silhouette": float(silhouette_score(X, labels)),
        "hierarchical_ari": float(adjusted_rand_score(labels, hier_labels)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_two_components": float(pca.explained_variance_ratio_[:2].sum()),
        "label_match_with_notebook": label_match,
        "imputer_medians": dict(zip(ISOKO_FEATURES, imputer.statistics_.tolist())),
        "notes": notes,
    }

    artefact = {
        "project": "isoko",
        "features": ISOKO_FEATURES,
        "imputer": imputer,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "pca_2d": pca_2d,
        "metrics": metrics,
        "retrained": True,
        "source": "Question_1_Customer_Segmentation.ipynb",
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefact, MODELS_DIR / "isoko_pipeline.joblib")
    df.to_csv(DATA_DIR / "isoko_labeled.csv", index=False)
    return metrics


def train_financial() -> dict:
    raw = load_raw_financial(DATA_DIR / "financial.csv")
    df, artefacts = clean_financial_training(raw)
    df = engineer_financial_features(df)
    scaler = fit_financial_scaler(df)
    X = scale_financial_features(df, scaler)

    kmeans = KMeans(n_clusters=4, n_init=50, random_state=42)
    raw_labels = kmeans.fit_predict(X)
    order = pd.Series(raw_labels).value_counts().index.tolist()
    remap = {int(old): int(new) for new, old in enumerate(order, start=1)}
    labels = pd.Series(raw_labels).map(remap).to_numpy()

    hierarchical = AgglomerativeClustering(n_clusters=4, linkage="ward")
    hier_labels = hierarchical.fit_predict(X)
    pca = PCA(random_state=42)
    pca.fit(X)
    pca_2d = PCA(n_components=2, random_state=42)
    coords = pca_2d.fit_transform(X)

    df = df.copy()
    df["cluster"] = labels
    df["cluster_hier"] = hier_labels
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]

    saved_path = (
        ROOT
        / "financial intelligence-unispervised"
        / "outputs"
        / "results"
        / "cluster_assignments.csv"
    )
    label_match = None
    if saved_path.exists():
        saved = pd.read_csv(saved_path)
        label_match = bool(np.array_equal(labels, saved["cluster"].to_numpy()))

    metrics = {
        "n_respondents": int(len(df)),
        "cluster_sizes": pd.Series(labels).value_counts().sort_index().astype(int).to_dict(),
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "hierarchical_ari": float(adjusted_rand_score(labels, hier_labels)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_two_components": float(pca.explained_variance_ratio_[:2].sum()),
        "pca_seven_components": float(pca.explained_variance_ratio_[:7].sum()),
        "label_match_with_notebook": label_match,
        "cluster_remap": remap,
        "preprocessing": {
            "employment_medians": artefacts["employment_medians"],
            "overall_income_median": artefacts["overall_income_median"],
            "income_lo": artefacts["income_lo"],
            "income_hi": artefacts["income_hi"],
            "education_mode": artefacts["education_mode"],
        },
        "notes": artefacts["notes"],
    }

    artefact = {
        "project": "financial_inclusion",
        "features": FINANCIAL_FEATURES,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "pca_2d": pca_2d,
        "cluster_remap": remap,
        "preprocessing": metrics["preprocessing"],
        "metrics": metrics,
        "retrained": True,
        "source": "Question2.ipynb",
    }
    joblib.dump(artefact, MODELS_DIR / "financial_pipeline.joblib")
    df.to_csv(DATA_DIR / "financial_labeled.csv", index=False)
    return metrics


def main() -> None:
    isoko = train_isoko()
    financial = train_financial()
    summary = {"isoko": isoko, "financial": financial}
    (MODELS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    if not isoko.get("label_match_with_notebook"):
        raise SystemExit("Isoko labels do not match the original notebook output.")
    if not financial.get("label_match_with_notebook"):
        raise SystemExit("Financial labels do not match the original notebook output.")
    print("Training complete. Labels match the original notebooks.")


if __name__ == "__main__":
    main()
