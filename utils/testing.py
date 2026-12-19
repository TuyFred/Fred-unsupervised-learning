"""Model-testing views for both unsupervised projects."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.constants import (
    DISTRICT_OPTIONS,
    EDUCATION_OPTIONS,
    EMPLOYMENT_OPTIONS,
    FINANCIAL_CLUSTER_NAMES,
    FINANCIAL_FEATURES,
    FINANCIAL_REPORT,
    GENDER_OPTIONS,
    ISOKO_CLUSTER_NAMES,
    ISOKO_FEATURES,
    ISOKO_REPORT,
    LIT_COLS,
    PLAN_COLS,
    PRODUCT_COLS,
    PROVINCE_OPTIONS,
    RESIDENCE_OPTIONS,
)
from utils.financial_processing import financial_form_to_raw
from utils.loaders import (
    get_financial_labeled,
    get_financial_pipeline,
    get_financial_raw,
    get_isoko_labeled,
    get_isoko_pipeline,
    get_isoko_raw,
)
from utils.prediction import predict_financial, predict_isoko
from utils.ui import result_box, test_panel, test_section, trained_banner


def _same_number(left: Any, right: Any) -> bool:
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return str(left) == str(right)


def _warn_if_form_changed(form_matches_last_test: bool) -> None:
    if not form_matches_last_test:
        st.warning("Form changed. Click Test this record.")


@st.cache_data(show_spinner=False)
def verify_isoko_training() -> dict[str, Any]:
    pipeline = get_isoko_pipeline()
    raw = get_isoko_raw()
    labeled = get_isoko_labeled()
    result, errors = predict_isoko(raw, pipeline, allow_imputation=True)
    if errors or result is None:
        return {"ok": False, "errors": errors, "matched": 0, "total": 0}
    merged = result.merge(
        labeled[["CustomerID", "KMeans_Cluster"]],
        on="CustomerID",
        suffixes=("_pred", "_true"),
    )
    matched = int((merged["KMeans_Cluster_pred"] == merged["KMeans_Cluster_true"]).sum())
    return {
        "ok": matched == len(merged) and len(merged) == ISOKO_REPORT["unique_customers"],
        "errors": [],
        "matched": matched,
        "total": int(len(merged)),
    }


@st.cache_data(show_spinner=False)
def verify_financial_training() -> dict[str, Any]:
    pipeline = get_financial_pipeline()
    raw = get_financial_raw()
    labeled = get_financial_labeled()
    result, errors, _info = predict_financial(raw, pipeline, allow_imputation=True)
    if errors or result is None:
        return {"ok": False, "errors": errors, "matched": 0, "total": 0}
    merged = result.merge(
        labeled[["respondent_id", "cluster"]],
        on="respondent_id",
        suffixes=("_pred", "_true"),
    )
    matched = int((merged["cluster_pred"] == merged["cluster_true"]).sum())
    return {
        "ok": matched == len(merged) and len(merged) == FINANCIAL_REPORT["respondents"],
        "errors": [],
        "matched": matched,
        "total": int(len(merged)),
    }


def _show_model_health_isoko() -> None:
    check = verify_isoko_training()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("This deployed model", "Trained")
    c2.metric("K-Means", "k = 3")
    c3.metric("Silhouette", f"{ISOKO_REPORT['silhouette']:.2f}")
    c4.metric("Notebook match", f"{check['matched']}/{check['total']}")
    if check["ok"]:
        st.success(f"Match: {check['matched']}/{check['total']}")
    else:
        st.error("Notebook match failed.")
        for err in check.get("errors") or []:
            st.error(err)


def _show_model_health_financial() -> None:
    check = verify_financial_training()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("This deployed model", "Trained")
    c2.metric("K-Means", "k = 4")
    c3.metric("Silhouette", f"{FINANCIAL_REPORT['silhouette']:.3f}")
    c4.metric("Notebook match", f"{check['matched']}/{check['total']}")
    if check["ok"]:
        st.success(f"Match: {check['matched']}/{check['total']}")
    else:
        st.error("Notebook match failed.")
        for err in check.get("errors") or []:
            st.error(err)


def render_isoko_tester() -> None:
    pipeline = get_isoko_pipeline()
    labeled = get_isoko_labeled()
    raw = get_isoko_raw()
    check = verify_isoko_training()
    trained_banner(check["matched"], check["total"], check["ok"])

    with test_panel("model"):
        test_section("model", "Test 1", "This deployed model", "See if this deployed model matches the notebook.")
        _show_model_health_isoko()

    with test_panel("record"):
        test_section("record", "Test 2", "One record", "Change the values, then click Test this record.")
        options = labeled["CustomerID"].astype(str).tolist()
        default_index = options.index("C239") if "C239" in options else 0
        selected = st.selectbox("Customer", options, index=default_index, key="isoko_selected_id")
        row = labeled.loc[labeled["CustomerID"].astype(str) == selected].iloc[0]

        original_cluster = int(row["KMeans_Cluster"])
        original_name = ISOKO_CLUSTER_NAMES[original_cluster]
        st.caption(f"Notebook: Cluster {original_cluster} · {original_name}")

        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox(
            "Gender",
            GENDER_OPTIONS,
            index=GENDER_OPTIONS.index(row["Gender"]) if row["Gender"] in GENDER_OPTIONS else 0,
            key=f"isoko_gender_{selected}",
        )
        district = c2.selectbox(
            "District",
            DISTRICT_OPTIONS,
            index=DISTRICT_OPTIONS.index(row["District"]) if row["District"] in DISTRICT_OPTIONS else 0,
            key=f"isoko_district_{selected}",
        )
        c3.text_input("CustomerID", value=selected, disabled=True, key=f"isoko_id_{selected}")
        age = c1.number_input("Age", min_value=0.0, max_value=120.0, value=float(row["Age"]), step=1.0, key=f"isoko_age_{selected}")
        income = c2.number_input("MonthlyIncome_RWF", min_value=0.0, value=float(row["MonthlyIncome_RWF"]), step=1000.0, key=f"isoko_income_{selected}")
        visits = c3.number_input("VisitsPerMonth", min_value=0.0, value=float(row["VisitsPerMonth"]), step=1.0, key=f"isoko_visits_{selected}")
        basket = c1.number_input("AvgBasket_RWF", min_value=0.0, value=float(row["AvgBasket_RWF"]), step=100.0, key=f"isoko_basket_{selected}")
        momo = c2.number_input("MoMoPayment_Percent", min_value=0.0, max_value=100.0, value=float(row["MoMoPayment_Percent"]), step=1.0, key=f"isoko_momo_{selected}")
        distance = c3.number_input("Distance_km", min_value=0.0, value=float(row["Distance_km"]), step=0.1, key=f"isoko_distance_{selected}")
        membership = c1.number_input("Membership_Months", min_value=0.0, value=float(row["Membership_Months"]), step=1.0, key=f"isoko_membership_{selected}")
        submitted = st.button("Test this record", key=f"isoko_test_{selected}", type="primary", width="stretch")

        record = pd.DataFrame(
            [
                {
                    "CustomerID": selected,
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
        current_record = record
        if submitted:
            st.session_state["isoko_tested_id"] = selected
            st.session_state["isoko_tested_record"] = current_record
        if st.session_state.get("isoko_tested_id") == selected and "isoko_tested_record" in st.session_state:
            record = st.session_state["isoko_tested_record"]
            form_matches_last_test = all(
                _same_number(current_record.iloc[0][feature], record.iloc[0][feature]) for feature in ISOKO_FEATURES
            )
            _warn_if_form_changed(form_matches_last_test)
        else:
            record = row.to_frame().T

        result, errors = predict_isoko(record, pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            pred = result.iloc[0]
            pred_cluster = int(pred["KMeans_Cluster"])
            pred_name = str(pred["Segment"])
            result_box(pred_cluster, pred_name)
            r1, r2 = st.columns(2)
            r1.metric("Predicted cluster", pred_cluster)
            r2.metric("Segment", pred_name)
            st.dataframe(record[ISOKO_FEATURES], width="stretch", hide_index=True)

    with test_panel("csv"):
        test_section("csv", "Test 3", "CSV upload", "Upload a file to test many records.")
        st.download_button(
            "Sample CSV",
            raw.head(8).to_csv(index=False).encode("utf-8"),
            file_name="isoko_sample.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="isoko_upload")
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"CSV error: {exc}")
            else:
                bulk, bulk_errors = predict_isoko(incoming, pipeline, allow_imputation=True)
                if bulk_errors:
                    for err in bulk_errors:
                        st.error(err)
                else:
                    st.dataframe(bulk, width="stretch", hide_index=True)
                    st.download_button(
                        "Download results",
                        bulk.to_csv(index=False).encode("utf-8"),
                        file_name="isoko_segmentation_results.csv",
                        mime="text/csv",
                    )


def _int01(value: Any) -> int:
    return int(float(value))


def render_financial_tester() -> None:
    pipeline = get_financial_pipeline()
    labeled = get_financial_labeled()
    raw = get_financial_raw()
    check = verify_financial_training()
    trained_banner(check["matched"], check["total"], check["ok"])

    with test_panel("model"):
        test_section("model", "Test 1", "This deployed model", "See if this deployed model matches the notebook.")
        _show_model_health_financial()

    with test_panel("record"):
        test_section("record", "Test 2", "One record", "Change the values, then click Test this record.")
        options = labeled["respondent_id"].astype(str).tolist()
        default_index = options.index("SYN00001") if "SYN00001" in options else 0
        selected = st.selectbox("Respondent", options, index=default_index, key="fi_selected_id")
        row = labeled.loc[labeled["respondent_id"].astype(str) == selected].iloc[0]

        original_cluster = int(row["cluster"])
        original_name = FINANCIAL_CLUSTER_NAMES[original_cluster]
        st.caption(f"Notebook: Cluster {original_cluster} · {original_name}")

        yes_no = lambda x: "Yes" if x == 1 else "No"
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("age", min_value=16, max_value=100, value=int(row["age"]), step=1, key=f"fi_age_{selected}")
        gender = c2.selectbox("gender", GENDER_OPTIONS, index=GENDER_OPTIONS.index(row["gender"]) if row["gender"] in GENDER_OPTIONS else 0, key=f"fi_gender_{selected}")
        province = c3.selectbox("province", PROVINCE_OPTIONS, index=PROVINCE_OPTIONS.index(row["province"]) if row["province"] in PROVINCE_OPTIONS else 0, key=f"fi_province_{selected}")
        residence = c1.selectbox("residence", RESIDENCE_OPTIONS, index=RESIDENCE_OPTIONS.index(row["residence"]) if row["residence"] in RESIDENCE_OPTIONS else 0, key=f"fi_residence_{selected}")
        education = c2.selectbox("education_level", EDUCATION_OPTIONS, index=EDUCATION_OPTIONS.index(row["education_level"]) if row["education_level"] in EDUCATION_OPTIONS else 0, key=f"fi_education_{selected}")
        employment = c3.selectbox("employment_status", EMPLOYMENT_OPTIONS, index=EMPLOYMENT_OPTIONS.index(row["employment_status"]) if row["employment_status"] in EMPLOYMENT_OPTIONS else 0, key=f"fi_employment_{selected}")
        income = c1.number_input("monthly_income_rwf", min_value=1.0, value=float(row["monthly_income_rwf"]), step=1000.0, key=f"fi_income_{selected}")
        income_sources = c2.number_input("income_sources_count", min_value=1, max_value=5, value=int(row["income_sources_count"]), step=1, key=f"fi_sources_{selected}")
        savings = c3.number_input("savings_channels_count", min_value=0, max_value=5, value=int(row["savings_channels_count"]), step=1, key=f"fi_savings_{selected}")
        emergency = c1.selectbox("has_emergency_fund", [0, 1], index=_int01(row["has_emergency_fund"]), format_func=yes_no, key=f"fi_emergency_{selected}")
        business_owner = c2.selectbox("business_owner", [0, 1], index=_int01(row["business_owner"]), format_func=yes_no, key=f"fi_business_{selected}")

        lit_cols = st.columns(5)
        literacy = {}
        for i, col in enumerate(lit_cols, start=1):
            literacy[f"literacy_q{i}"] = col.selectbox(
                f"literacy_q{i}",
                [0, 1],
                index=_int01(row[f"literacy_q{i}"]) if pd.notna(row[f"literacy_q{i}"]) else 0,
                key=f"fi_lit_{i}_{selected}",
            )

        pcols = st.columns(6)
        products = {
            "uses_mobile_money": pcols[0].selectbox("Mobile money", [0, 1], index=_int01(row["uses_mobile_money"]), key=f"fi_momo_{selected}"),
            "has_bank_account": pcols[1].selectbox("Bank account", [0, 1], index=_int01(row["has_bank_account"]), key=f"fi_bank_{selected}"),
            "uses_sacco": pcols[2].selectbox("SACCO", [0, 1], index=_int01(row["uses_sacco"]), key=f"fi_sacco_{selected}"),
            "uses_mfi": pcols[3].selectbox("MFI", [0, 1], index=_int01(row["uses_mfi"]), key=f"fi_mfi_{selected}"),
            "has_insurance": pcols[4].selectbox("Insurance", [0, 1], index=_int01(row["has_insurance"]), key=f"fi_ins_{selected}"),
            "has_pension": pcols[5].selectbox("Pension", [0, 1], index=_int01(row["has_pension"]), key=f"fi_pension_{selected}"),
        }
        h1, h2, h3 = st.columns(3)
        uses_budget = h1.selectbox("uses_budget", [0, 1], index=_int01(row["uses_budget"]), key=f"fi_budget_{selected}")
        tracks = h2.selectbox("tracks_expenses", [0, 1], index=_int01(row["tracks_expenses"]), key=f"fi_tracks_{selected}")
        goal = h3.selectbox("has_financial_goal", [0, 1], index=_int01(row["has_financial_goal"]), key=f"fi_goal_{selected}")
        submitted = st.button("Test this record", key=f"fi_test_{selected}", type="primary", width="stretch")

        values = {
            "respondent_id": selected,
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
            "has_formal_savings": _int01(row["has_formal_savings"]) if pd.notna(row["has_formal_savings"]) else 0,
            "has_emergency_fund": emergency,
            "experienced_financial_shock": _int01(row["experienced_financial_shock"]) if pd.notna(row["experienced_financial_shock"]) else 0,
            "has_financial_goal": goal,
            "business_finance_need": _int01(row["business_finance_need"]) if pd.notna(row["business_finance_need"]) else 0,
            "formal_financial_service_access": _int01(row["formal_financial_service_access"]) if pd.notna(row["formal_financial_service_access"]) else 0,
            **literacy,
            **products,
        }
        current_values = values
        if submitted:
            st.session_state["fi_tested_id"] = selected
            st.session_state["fi_tested_values"] = current_values
        if st.session_state.get("fi_tested_id") == selected and "fi_tested_values" in st.session_state:
            values = st.session_state["fi_tested_values"]
            compare_now = [
                "age",
                "education_level",
                "employment_status",
                "monthly_income_rwf",
                "income_sources_count",
                "savings_channels_count",
                "has_emergency_fund",
                *LIT_COLS,
                *PRODUCT_COLS,
                *PLAN_COLS,
            ]
            form_matches_last_test = True
            for field in compare_now:
                left = current_values[field]
                right = values[field]
                if field in {"education_level", "employment_status"}:
                    if str(left) != str(right):
                        form_matches_last_test = False
                        break
                elif not _same_number(left, right):
                    form_matches_last_test = False
                    break
            _warn_if_form_changed(form_matches_last_test)
        else:
            values = {col: row[col] if col in row.index else current_values.get(col) for col in current_values}

        result, errors, _info = predict_financial(financial_form_to_raw(values), pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            pred = result.iloc[0]
            pred_cluster = int(pred["cluster"])
            pred_name = str(pred["Segment"])
            result_box(pred_cluster, pred_name)
            r1, r2 = st.columns(2)
            r1.metric("Predicted cluster", pred_cluster)
            r2.metric("Segment", pred_name)
            features_view = pd.DataFrame([{f: pred[f] for f in FINANCIAL_FEATURES}])
            st.dataframe(features_view, width="stretch", hide_index=True)

    with test_panel("csv"):
        test_section("csv", "Test 3", "CSV upload", "Upload a file to test many records.")
        st.download_button(
            "Sample CSV",
            raw.head(8).to_csv(index=False).encode("utf-8"),
            file_name="financial_sample.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="fi_upload")
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"CSV error: {exc}")
            else:
                bulk, bulk_errors, _info = predict_financial(incoming, pipeline, allow_imputation=True)
                if bulk_errors:
                    for err in bulk_errors:
                        st.error(err)
                else:
                    st.dataframe(bulk, width="stretch", hide_index=True)
                    st.download_button(
                        "Download results",
                        bulk.to_csv(index=False).encode("utf-8"),
                        file_name="financial_segmentation_results.csv",
                        mime="text/csv",
                    )
