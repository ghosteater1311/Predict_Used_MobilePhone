"""Cached loaders for the files the demo reads."""

import json

import pandas as pd
import streamlit as st

from .settings import (CONFIG_FILE, CUTOFFS_FILE, EXAMPLE_FILE, FEATURES_FILE, LISTINGS_FILE,
                       UNKNOWN)


@st.cache_data
def load_example():
    return pd.read_csv(EXAMPLE_FILE, encoding="utf-8-sig").iloc[0]


@st.cache_data
def load_choices():
    """Brands, models by brand, conditions and provinces seen in the training data."""
    cols = ["hang", "dong_may", "tinh_trang", "tinh"]
    data = pd.read_csv(FEATURES_FILE, encoding="utf-8-sig", usecols=cols, dtype="string")
    data = data.fillna(UNKNOWN)

    def sorted_values(series):
        values = sorted(set(series) - {UNKNOWN}, key=str.casefold)
        return values + [UNKNOWN]

    models_by_brand = {
        brand: sorted_values(group["dong_may"]) for brand, group in data.groupby("hang")
    }
    return {
        "hang": sorted_values(data["hang"]),
        "dong_may": models_by_brand,
        "tinh_trang": sorted_values(data["tinh_trang"]),
        "tinh": sorted_values(data["tinh"]),
    }


@st.cache_data
def load_listings():
    """All crawled Chợ Tốt ads (Aug to Dec 2026) with battery % from features.csv."""
    cols = ["list_id", "tieu_de", "hang", "dong_may", "dung_luong_gb", "tinh_trang", "tinh",
            "thoi_gian_dang", "gia_ban_dau", "gia", "trang_thai", "so_gio_ton_tai"]
    ads = pd.read_csv(LISTINGS_FILE, encoding="utf-8-sig", usecols=cols, low_memory=False)
    pin = pd.read_csv(FEATURES_FILE, encoding="utf-8-sig", usecols=["list_id", "pin_pct"])
    ads = ads.merge(pin, on="list_id", how="left")
    ads["thoi_gian_dang"] = pd.to_datetime(ads["thoi_gian_dang"], errors="coerce")
    return ads


@st.cache_data
def load_cutoffs():
    """The team's bargain / overpriced gaps, chosen on validation ads (src/cutoffs/cutoffs.py)."""
    try:
        cutoffs = json.loads(CUTOFFS_FILE.read_text(encoding="utf-8"))
        return float(cutoffs["hoi_neu_gap_duoi"]), float(cutoffs["ngao_neu_gap_tren"])
    except (OSError, KeyError, ValueError):
        return -0.2, 0.1


@st.cache_data
def model_names():
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))["final"]
    default = config["default_model"]
    names = list(config["models"])
    return [default] + [n for n in names if n != default]
