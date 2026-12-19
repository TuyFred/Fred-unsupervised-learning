"""Load saved pipelines and assign clusters to new records."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from utils.constants import (
    FINANCIAL_CLUSTER_ACTIONS,
    FINANCIAL_CLUSTER_NAMES,
    FINANCIAL_CLUSTER_TRAITS,
    FINANCIAL_FEATURES,
    ISOKO_CLUSTER_ACTIONS,
    ISOKO_CLUSTER_NAMES,
    ISOKO_CLUSTER_TRAITS,
    ISOKO_FEATURES,
)
from utils.financial_processing import prepare_financial_inference, scale_financial_features
from utils.isoko_processing import transform_new_isoko, validate_new_isoko_records
from utils.paths import MODELS_DIR


def load_isoko_pipeline() -> dict[str, Any]:
    path = MODELS_DIR / "isoko_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(
            "Isoko model artefacts are missing. Run scripts/train_models.py before starting the app."
        )
    return joblib.load(path)


def load_financial_pipeline() -> dict[str, Any]:
    path = MODELS_DIR / "financial_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(
            "Financial inclusion model artefacts are missing. Run scripts/train_models.py before starting the app."
        )
    return joblib.load(path)


def _isoko_result_frame(prepared: pd.DataFrame, labels: np.ndarray, coords: np.ndarray) -> pd.DataFrame:
    out = prepared.copy()
    out["KMeans_Cluster"] = labels
    out["Segment"] = [ISOKO_CLUSTER_NAMES[int(c)] for c in labels]
    out["Characteristics"] = [ISOKO_CLUSTER_TRAITS[int(c)] for c in labels]
    out["Recommended_Action"] = [ISOKO_CLUSTER_ACTIONS[int(c)] for c in labels]
    out["PC1"] = coords[:, 0]
    out["PC2"] = coords[:, 1]
    return out


def predict_isoko(
    df: pd.DataFrame,
    pipeline: dict[str, Any],
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame | None, list[str]]:
    work = df.copy()
    if allow_imputation:
        work = work.drop_duplicates().reset_index(drop=True)
    validated, errors = validate_new_isoko_records(work, allow_imputation=allow_imputation)
    if errors:
        return None, errors
    prepared, scaled = transform_new_isoko(validated, pipeline["imputer"], pipeline["scaler"])
    labels = pipeline["kmeans"].predict(scaled)
    coords = pipeline["pca_2d"].transform(scaled)
    return _isoko_result_frame(prepared, labels, coords), []


def _remap_financial(raw_labels: np.ndarray, remap: dict) -> np.ndarray:
    mapped = []
    for lab in raw_labels:
        key = int(lab)
        if key not in remap and str(key) in remap:
            mapped.append(int(remap[str(key)]))
        else:
            mapped.append(int(remap[key]))
    return np.array(mapped, dtype=int)


def predict_financial(
    df: pd.DataFrame,
    pipeline: dict[str, Any],
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame | None, list[str], dict[str, Any]]:
    prepared, errors, info = prepare_financial_inference(
        df, pipeline["preprocessing"], allow_imputation=allow_imputation
    )
    if errors:
        return None, errors, info
    scaled = scale_financial_features(prepared, pipeline["scaler"])
    raw_labels = pipeline["kmeans"].predict(scaled)
    labels = _remap_financial(raw_labels, pipeline["cluster_remap"])
    coords = pipeline["pca_2d"].transform(scaled)
    out = prepared.copy()
    out["cluster"] = labels
    out["Segment"] = [FINANCIAL_CLUSTER_NAMES[int(c)] for c in labels]
    out["Characteristics"] = [FINANCIAL_CLUSTER_TRAITS[int(c)] for c in labels]
    out["Recommended_Action"] = [FINANCIAL_CLUSTER_ACTIONS[int(c)] for c in labels]
    out["PC1"] = coords[:, 0]
    out["PC2"] = coords[:, 1]
    return out, [], info


def nearest_center_distance(scaled_row: np.ndarray, centers: np.ndarray, label_index: int) -> float:
    return float(np.linalg.norm(scaled_row - centers[label_index]))


def explain_isoko_assignment(pipeline: dict[str, Any], row: pd.Series) -> dict[str, Any]:
    frame = pd.DataFrame([row])
    prepared, scaled = transform_new_isoko(frame, pipeline["imputer"], pipeline["scaler"])
    label = int(pipeline["kmeans"].predict(scaled)[0])
    distance = nearest_center_distance(scaled[0], pipeline["kmeans"].cluster_centers_, label)
    return {
        "cluster": label,
        "segment": ISOKO_CLUSTER_NAMES[label],
        "characteristics": ISOKO_CLUSTER_TRAITS[label],
        "action": ISOKO_CLUSTER_ACTIONS[label],
        "distance_to_center": distance,
        "features": {f: float(prepared.iloc[0][f]) for f in ISOKO_FEATURES},
    }
