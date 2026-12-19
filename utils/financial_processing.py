"""Financial inclusion preprocessing, matching Question 2 notebook."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.constants import (
    EDU_MAP,
    FINANCIAL_FEATURES,
    LIT_COLS,
    PLAN_COLS,
    PRODUCT_COLS,
)


RAW_FINANCIAL_COLUMNS = [
    "respondent_id",
    "age",
    "gender",
    "province",
    "residence",
    "education_level",
    "employment_status",
    "business_owner",
    "monthly_income_rwf",
    "income_sources_count",
    "uses_budget",
    "tracks_expenses",
    "savings_channels_count",
    "has_formal_savings",
    "has_emergency_fund",
    "experienced_financial_shock",
    "has_financial_goal",
    "business_finance_need",
    "uses_mobile_money",
    "has_bank_account",
    "uses_sacco",
    "uses_mfi",
    "has_insurance",
    "has_pension",
    "literacy_q1",
    "literacy_q2",
    "literacy_q3",
    "literacy_q4",
    "literacy_q5",
    "formal_financial_service_access",
]

ENGINEERED_UPLOAD_COLUMNS = FINANCIAL_FEATURES.copy()


def load_raw_financial(path) -> pd.DataFrame:
    return pd.read_csv(path)


def _standardise_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.title()


def clean_financial_training(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce the original Question 2 cleaning pipeline and save artefacts."""
    df = raw.copy()
    notes: dict[str, Any] = {"original_rows": int(len(df)), "original_columns": int(raw.shape[1])}

    n0 = len(df)
    df = df.drop_duplicates(subset="respondent_id", keep="first").reset_index(drop=True)
    notes["duplicates_removed"] = int(n0 - len(df))

    df["residence"] = _standardise_text(df["residence"])
    df.loc[df["monthly_income_rwf"] <= 0, "monthly_income_rwf"] = np.nan

    employment_medians = (
        df.groupby("employment_status")["monthly_income_rwf"].median().to_dict()
    )
    overall_income_median = float(df["monthly_income_rwf"].median())
    df["monthly_income_rwf"] = df.groupby("employment_status")["monthly_income_rwf"].transform(
        lambda s: s.fillna(s.median())
    )

    lo, hi = df["monthly_income_rwf"].quantile([0.01, 0.99])
    df["income_clean"] = df["monthly_income_rwf"].clip(lo, hi)

    df["literacy_q3"] = df["literacy_q3"].fillna(0)
    df["province"] = df["province"].fillna("Unknown")
    education_mode = str(df["education_level"].mode()[0])
    df["education_level"] = df["education_level"].fillna(education_mode)

    artefacts = {
        "employment_medians": {str(k): float(v) for k, v in employment_medians.items()},
        "overall_income_median": overall_income_median,
        "income_lo": float(lo),
        "income_hi": float(hi),
        "education_mode": education_mode,
        "notes": notes,
    }
    return df, artefacts


def engineer_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_income"] = np.log1p(out["income_clean"])
    out["literacy_score"] = out[LIT_COLS].sum(axis=1)
    out["education_rank"] = out["education_level"].map(EDU_MAP)
    out["products_count"] = out[PRODUCT_COLS].sum(axis=1)
    out["planning_score"] = out[PLAN_COLS].sum(axis=1)
    return out


def fit_financial_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[FINANCIAL_FEATURES])
    return scaler


def scale_financial_features(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df[FINANCIAL_FEATURES])


def detect_financial_upload_schema(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if set(FINANCIAL_FEATURES).issubset(cols) and "monthly_income_rwf" not in cols:
        return "engineered"
    if {"age", "monthly_income_rwf", "employment_status", "education_level"}.issubset(cols):
        return "raw"
    if set(FINANCIAL_FEATURES).issubset(cols):
        return "engineered"
    return "unknown"


def _to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def prepare_financial_inference(
    raw: pd.DataFrame,
    artefacts: dict[str, Any],
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Apply the original cleaning and feature engineering to new records."""
    errors: list[str] = []
    info: dict[str, Any] = {"schema": detect_financial_upload_schema(raw)}
    df = raw.copy()

    if info["schema"] == "unknown":
        errors.append(
            "The file must contain either the original survey columns "
            "(age, monthly_income_rwf, employment_status, education_level, ...) "
            "or the nine engineered clustering features."
        )
        return df, errors, info

    if info["schema"] == "engineered":
        df = _to_numeric(df, FINANCIAL_FEATURES)
        missing = [c for c in FINANCIAL_FEATURES if c not in df.columns]
        if missing:
            errors.append("Missing engineered features: " + ", ".join(missing))
            return df, errors, info
        if df[FINANCIAL_FEATURES].isna().any().any() and not allow_imputation:
            errors.append("Engineered feature rows contain missing values.")
        if df["education_rank"].dropna().lt(0).any() or df["education_rank"].dropna().gt(4).any():
            errors.append("education_rank must be between 0 and 4.")
        if df["has_emergency_fund"].dropna().isin([0, 1]).eq(False).any():
            errors.append("has_emergency_fund must be 0 or 1.")
        return df, errors, info

    # Raw survey schema
    required = [
        "age",
        "employment_status",
        "monthly_income_rwf",
        "income_sources_count",
        "savings_channels_count",
        "has_emergency_fund",
        "education_level",
        *LIT_COLS,
        *PRODUCT_COLS,
        *PLAN_COLS,
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append("Missing required survey columns: " + ", ".join(missing_cols))
        return df, errors, info

    if "respondent_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="respondent_id", keep="first").reset_index(drop=True)
        info["duplicates_removed"] = int(before - len(df))

    if "residence" in df.columns:
        df["residence"] = _standardise_text(df["residence"])

    numeric_cols = [
        "age",
        "monthly_income_rwf",
        "income_sources_count",
        "savings_channels_count",
        "has_emergency_fund",
        *LIT_COLS,
        *PRODUCT_COLS,
        *PLAN_COLS,
    ]
    df = _to_numeric(df, numeric_cols)

    df.loc[df["monthly_income_rwf"] <= 0, "monthly_income_rwf"] = np.nan

    if allow_imputation:
        def _fill_income(row):
            if pd.notna(row["monthly_income_rwf"]):
                return row["monthly_income_rwf"]
            emp = row.get("employment_status")
            medians = artefacts["employment_medians"]
            if pd.isna(emp) or str(emp) not in medians:
                return artefacts["overall_income_median"]
            return medians[str(emp)]

        df["monthly_income_rwf"] = df.apply(_fill_income, axis=1)
        df["literacy_q3"] = df["literacy_q3"].fillna(0)
        if "province" in df.columns:
            df["province"] = df["province"].fillna("Unknown")
        df["education_level"] = df["education_level"].fillna(artefacts["education_mode"])
    else:
        incomplete = df[required].isna().any(axis=1)
        if incomplete.any():
            errors.append(
                f"{int(incomplete.sum())} record(s) have missing required fields. "
                "Complete every field before requesting a cluster assignment."
            )

    unknown_edu = ~df["education_level"].isin(EDU_MAP.keys()) & df["education_level"].notna()
    if unknown_edu.any():
        errors.append("Unknown education_level values were found. Use the original five education categories.")

    df["income_clean"] = df["monthly_income_rwf"].clip(artefacts["income_lo"], artefacts["income_hi"])
    df = engineer_financial_features(df)

    if df["education_rank"].isna().any():
        errors.append("education_rank could not be created for one or more records.")
    if df[FINANCIAL_FEATURES].isna().any().any():
        errors.append("One or more clustering features are missing after preprocessing.")

    return df, errors, info


def financial_form_to_raw(values: dict[str, Any]) -> pd.DataFrame:
    row = {col: values.get(col) for col in RAW_FINANCIAL_COLUMNS}
    return pd.DataFrame([row])
