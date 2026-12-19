"""Compare deployed predictions with the original notebook cluster labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.financial_processing import financial_form_to_raw
from utils.prediction import load_financial_pipeline, load_isoko_pipeline, predict_financial, predict_isoko


def test_isoko() -> None:
    pipeline = load_isoko_pipeline()
    raw = pd.read_csv(ROOT / "data" / "isoko_customers.csv")
    labeled = pd.read_csv(ROOT / "data" / "isoko_labeled.csv")
    result, errors = predict_isoko(raw, pipeline, allow_imputation=True)
    assert not errors, errors
    merged = result.merge(labeled[["CustomerID", "KMeans_Cluster"]], on="CustomerID", suffixes=("_pred", "_true"))
    match = (merged["KMeans_Cluster_pred"] == merged["KMeans_Cluster_true"]).mean()
    print(f"Isoko original-file match: {match:.4f} on {len(merged)} customers")
    assert match == 1.0

    sample = labeled.iloc[0]
    one = sample.to_frame().T
    one_result, one_errors = predict_isoko(one, pipeline, allow_imputation=False)
    assert not one_errors, one_errors
    assert int(one_result.iloc[0]["KMeans_Cluster"]) == int(sample["KMeans_Cluster"])
    print("Isoko single-record assignment matches notebook label:", sample["CustomerID"], int(sample["KMeans_Cluster"]))

    bad = one.copy()
    bad["Age"] = None
    _, bad_errors = predict_isoko(bad, pipeline, allow_imputation=False)
    assert bad_errors, "Incomplete Isoko form should be rejected"
    print("Isoko incomplete form rejected")


def test_financial() -> None:
    pipeline = load_financial_pipeline()
    raw = pd.read_csv(ROOT / "data" / "financial.csv")
    labeled = pd.read_csv(ROOT / "data" / "financial_labeled.csv")
    result, errors, info = predict_financial(raw, pipeline, allow_imputation=True)
    assert not errors, errors
    merged = result.merge(labeled[["respondent_id", "cluster"]], on="respondent_id", suffixes=("_pred", "_true"))
    match = (merged["cluster_pred"] == merged["cluster_true"]).mean()
    print(f"Financial original-file match: {match:.4f} on {len(merged)} respondents; schema={info['schema']}")
    assert match == 1.0

    sample = labeled.iloc[0]
    raw_one = raw[raw["respondent_id"] == sample["respondent_id"]].head(1)
    one_result, one_errors, _ = predict_financial(raw_one, pipeline, allow_imputation=False)
    assert not one_errors, one_errors
    assert int(one_result.iloc[0]["cluster"]) == int(sample["cluster"])
    print("Financial single-record assignment matches notebook label:", sample["respondent_id"], int(sample["cluster"]))

    incomplete = financial_form_to_raw({"respondent_id": "X", "age": 30})
    _, bad_errors, _ = predict_financial(incomplete, pipeline, allow_imputation=False)
    assert bad_errors, "Incomplete financial form should be rejected"
    print("Financial incomplete form rejected")


if __name__ == "__main__":
    test_isoko()
    test_financial()
    print("All pipeline tests passed.")
