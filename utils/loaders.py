"""Cached loading of models and labelled datasets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.paths import DATA_DIR
from utils.prediction import load_financial_pipeline, load_isoko_pipeline


@st.cache_resource(show_spinner=False)
def get_isoko_pipeline():
    return load_isoko_pipeline()


@st.cache_resource(show_spinner=False)
def get_financial_pipeline():
    return load_financial_pipeline()


@st.cache_data(show_spinner=False)
def get_isoko_labeled() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "isoko_labeled.csv")


@st.cache_data(show_spinner=False)
def get_financial_labeled() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "financial_labeled.csv")


@st.cache_data(show_spinner=False)
def get_isoko_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "isoko_customers.csv")


@st.cache_data(show_spinner=False)
def get_financial_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "financial.csv")
