"""Sections 1 to 3: the input form. Returns the values the prediction needs."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from .data import model_names
from .settings import (EXAMPLE_LISTED_PRICE, FLAGS, STORAGE_GB, TIMEZONE, UNKNOWN, index_of,
                       storage_label)


def prefill(example):
    """Fill the form with the example phone the first time the page opens."""
    if "prefilled" in st.session_state:
        return
    st.session_state.prefilled = True
    st.session_state.hang = example["hang"]
    st.session_state.tinh_trang = example["tinh_trang"]
    st.session_state.tinh = example["tinh"]
    st.session_state.dung_luong_gb = (
        None if pd.isna(example["dung_luong_gb"]) else int(example["dung_luong_gb"]))
    st.session_state.pin_unknown = bool(pd.isna(example["pin_pct"]))
    st.session_state.pin_pct = 90 if pd.isna(example["pin_pct"]) else int(example["pin_pct"])
    st.session_state.so_anh = int(example["so_anh"])
    st.session_state.so_tin = int(example["so_tin_da_ban_cua_nguoi_ban"])
    st.session_state.gia_rao = EXAMPLE_LISTED_PRICE
    for flag in FLAGS:
        st.session_state[flag] = bool(example[flag])


def phone_section(choices, example):
    """1. The phone: brand, model, storage, condition, battery."""
    st.subheader("1. Thông tin cơ bản")
    col1, col2 = st.columns(2)
    with col1:
        hang = st.selectbox("Hãng", choices["hang"], key="hang")
    with col2:
        brand_models = choices["dong_may"].get(hang, [UNKNOWN])
        default_model = example["dong_may"] if hang == example["hang"] else brand_models[0]
        dong_may = st.selectbox(
            "Dòng máy", brand_models, index=index_of(brand_models, default_model),
            key=f"dong_may_{hang}", accept_new_options=True,
            help="Chỉ hiện các dòng máy của hãng đã chọn. Gõ để tìm. "
                 "A model the data has never seen is allowed, but the guess is less reliable.",
        )

    col1, col2 = st.columns(2)
    with col1:
        dung_luong_gb = st.selectbox(
            "Dung lượng", [*STORAGE_GB, None], format_func=storage_label,
            key="dung_luong_gb",
        )
    with col2:
        tinh_trang = st.selectbox(
            "Tình trạng", choices["tinh_trang"], key="tinh_trang",
            help="Đã sử dụng (chưa sửa chữa) = used, never repaired. "
                 "Đã sử dụng (qua sửa chữa) = used, has been repaired.",
        )

    pin_unknown = st.checkbox("Không biết % pin", key="pin_unknown")
    pin_pct = st.slider("Pin còn bao nhiêu %", 50, 100, key="pin_pct",
                        disabled=pin_unknown)
    return {
        "hang": hang,
        "dong_may": dong_may or UNKNOWN,
        "tinh_trang": tinh_trang,
        "dung_luong_gb": float("nan") if dung_luong_gb is None else float(dung_luong_gb),
        "pin_pct": float("nan") if pin_unknown else float(pin_pct),
    }


def ad_section(choices):
    """2. The ad: listed price, province, photos, seller, text flags.

    Returns the ad's model inputs and the listed price (None when not given).
    """
    st.subheader("2. Tin đăng")
    gia_rao = st.number_input(
        "Giá rao trong tin, VND", min_value=0, step=100_000, key="gia_rao",
        placeholder="Ví dụ 3150000", format="%d",
        help="Không bắt buộc. Nhập để biết giá này hời, hợp lý hay cao. "
             "Optional: enter it to see if the price is a bargain, fair or overpriced.",
    )
    tinh = st.selectbox("Tỉnh / Thành phố", choices["tinh"], key="tinh")
    col1, col2 = st.columns(2)
    with col1:
        so_anh = st.number_input("Số ảnh trong tin", 0, 50, step=1, key="so_anh")
    with col2:
        so_tin = st.number_input(
            "Số tin đã bán của người bán", 0, 10_000, step=1, key="so_tin",
            help="Số trên trang người bán. Để 0 nếu không thấy (0 if not shown).",
        )

    st.markdown("**Tin đăng có nhắc tới…**")
    st.caption("Đánh dấu nếu tiêu đề hoặc mô tả có nói tới. Tick a box if the title or description says so.")
    col1, col2 = st.columns(2)
    for i, (flag, (vi, en)) in enumerate(FLAGS.items()):
        with (col1 if i % 2 == 0 else col2):
            st.checkbox(vi, key=flag, help=en)

    ad = {
        "tinh": tinh,
        "so_anh": int(so_anh),
        "so_tin_da_ban_cua_nguoi_ban": int(so_tin),
        **{flag: int(st.session_state[flag]) for flag in FLAGS},
    }
    return ad, float(gia_rao) if gia_rao else None


def predict_section():
    """3. Model and price date pickers. Returns (model_name, date)."""
    st.subheader("3. Dự đoán")
    col1, col2 = st.columns(2)
    with col1:
        model_name = st.selectbox("Mô hình", model_names())
    with col2:  
        today = datetime.now(ZoneInfo(TIMEZONE)).date()
        date = st.date_input("Ngày định giá", today, format="DD/MM/YYYY",
                             help="Dùng để tính tuổi của dòng máy. Used to work out how old the model is.")
    return model_name, date
