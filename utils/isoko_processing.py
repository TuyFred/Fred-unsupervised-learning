"""Isoko customer segmentation preprocessing, matching Question 1 notebook."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from utils.constants import ISOKO_FEATURES


ISOKO_REQUIRED_UPLOAD_COLUMNS = ISOKO_FEATURES.copy()
ISOKO_OPTIONAL_COLUMNS = ["CustomerID", "Gender", "District"]

ISOKO_RANGE_CHECKS = {
    "Age": (0, 120),
    "MonthlyIncome_RWF": (0, None),
    "VisitsPerMonth": (0, None),
    "AvgBasket_RWF": (0, None),
    "MoMoPayment_Percent": (0, 100),
    "Distance_km": (0, None),
    "Membership_Months": (0, None),
}


def load_raw_isoko(path) -> pd.DataFrame:
    return pd.read_csv(path)


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    cleaned = df.drop_duplicates().copy()
    return cleaned, before - len(cleaned)


def validate_isoko_ranges(df: pd.DataFrame) -> dict[str, int]:
    invalid_counts: dict[str, int] = {}
    for col, (lower, upper) in ISOKO_RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        invalid = series < lower
        if upper is not None:
            invalid = invalid | (series > upper)
        invalid_counts[col] = int(invalid.fillna(False).sum())
    return invalid_counts


def fit_isoko_imputer(df: pd.DataFrame) -> SimpleImputer:
    imputer = SimpleImputer(strategy="median")
    imputer.fit(df[ISOKO_FEATURES])
    return imputer


def apply_isoko_imputer(df: pd.DataFrame, imputer: SimpleImputer) -> pd.DataFrame:
    out = df.copy()
    out[ISOKO_FEATURES] = imputer.transform(out[ISOKO_FEATURES])
    return out


def fit_isoko_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[ISOKO_FEATURES])
    return scaler


def scale_isoko_features(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df[ISOKO_FEATURES])


def prepare_training_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce the original training cleaning steps."""
    notes: dict[str, Any] = {
        "original_rows": int(len(raw)),
        "original_columns": int(raw.shape[1]),
        "missing_before": raw.isna().sum().to_dict(),
    }
    df, n_dup = drop_exact_duplicates(raw)
    notes["duplicates_removed"] = int(n_dup)
    notes["rows_after_duplicates"] = int(len(df))
    notes["invalid_counts"] = validate_isoko_ranges(df)
    return df, notes


def coerce_isoko_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ISOKO_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def validate_new_isoko_records(
    df: pd.DataFrame,
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate uploaded or form-entered Isoko records.

    Individual form submissions must be complete. CSV uploads may contain
    missing numeric values; those are later filled with the training medians.
    """
    errors: list[str] = []
    missing_cols = [c for c in ISOKO_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append("Missing required columns: " + ", ".join(missing_cols))
        return df, errors

    work = coerce_isoko_numeric(df)
    if work.empty:
        errors.append("The uploaded file contains no rows.")
        return work, errors

    range_issues = validate_isoko_ranges(work)
    bad_range_cols = [c for c, n in range_issues.items() if n]
    if bad_range_cols:
        details = ", ".join(f"{c} ({range_issues[c]} invalid)" for c in bad_range_cols)
        errors.append("Out-of-range values found: " + details)

    if not allow_imputation:
        missing_mask = work[ISOKO_FEATURES].isna().any(axis=1)
        if missing_mask.any():
            errors.append(
                f"{int(missing_mask.sum())} record(s) have missing clustering features. "
                "Complete every required field before requesting a cluster assignment."
            )
    else:
        all_missing = work[ISOKO_FEATURES].isna().all(axis=1)
        if all_missing.any():
            errors.append(
                f"{int(all_missing.sum())} record(s) have no clustering features at all and cannot be scored."
            )

    return work, errors


def transform_new_isoko(
    df: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> tuple[pd.DataFrame, np.ndarray]:
    prepared = apply_isoko_imputer(df, imputer)
    scaled = scale_isoko_features(prepared, scaler)
    return prepared, scaled
