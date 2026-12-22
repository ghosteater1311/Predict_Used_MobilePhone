"""Section 4: past ads for the same phone, closest matches first."""

import pandas as pd
import streamlit as st

from .data import load_listings
from .settings import SIMILAR_SHOWN, UNKNOWN, storage_label


def find_similar(phone):
    """Ads for the same model, same storage when known. Closest matches first."""
    ads = load_listings()
    same = ads[ads["dong_may"].str.casefold() == str(phone["dong_may"]).casefold()]
    if phone["dong_may"] == UNKNOWN:
        same = same[same["hang"] == phone["hang"]]
    storage_matched = pd.notna(phone["dung_luong_gb"])
    if storage_matched:
        same = same[same["dung_luong_gb"] == phone["dung_luong_gb"]]
    same = same.assign(
        _condition=(same["tinh_trang"] != phone["tinh_trang"]).astype(int),
        _pin=(same["pin_pct"] - phone["pin_pct"]).abs() if pd.notna(phone["pin_pct"]) else 0,
        _province=(same["tinh"] != phone["tinh"]).astype(int),
    )
    same = same.sort_values(["_condition", "_pin", "_province", "thoi_gian_dang"],
                            ascending=[True, True, True, False], na_position="last")
    return same, storage_matched


def show_similar(phone, listed):
    same, storage_matched = find_similar(phone)
    what = phone["dong_may"] + (f" {storage_label(int(phone['dung_luong_gb']))}"
                                if storage_matched else "")
    st.subheader(f"4. Tin tương tự (Similar listings): {what}")
    if same.empty:
        st.info("Chưa có tin nào cho máy này trong dữ liệu. No ads for this phone in the data.")
        return
    _show_summary(same, listed)
    _show_table(same)


def _show_summary(same, listed):
    prices = same["gia_ban_dau"]
    gone = same[same["trang_thai"] == "đã mua"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Số tin (Ads)", f"{len(same):,}")
    col2.metric("Giá rao giữa (Median price)", f"{prices.median():,.0f}")
    col3.metric("Tin đã biến mất (Gone ads), giá giữa",
                f"{gone['gia_ban_dau'].median():,.0f}" if len(gone) else "–",
                help="Giá rao ban đầu giữa của các tin đã không còn trên Chợ Tốt (thường là đã bán). "
                     "Median first price of ads that left Chợ Tốt, usually because they sold.")
    note = (f"Một nửa số tin rao từ {prices.quantile(0.25):,.0f} đến {prices.quantile(0.75):,.0f} VND. "
            f"Half of the ads asked between these prices.")
    if listed:
        cheaper = (prices < listed).mean()
        note += (f" Giá rao bạn nhập cao hơn {cheaper:.0%} số tin này. "
                 f"Your listed price is above {cheaper:.0%} of them.")
    st.caption(note)


def _show_table(same):
    table = same.head(SIMILAR_SHOWN)
    table = pd.DataFrame({
        "Ngày đăng (Posted)": table["thoi_gian_dang"].dt.strftime("%d/%m/%Y"),
        "Tiêu đề (Title)": table["tieu_de"],
        "Giá rao đầu (First price)": table["gia_ban_dau"],
        "Giá cuối (Last price)": table["gia"],
        "Pin %": table["pin_pct"],
        "Tình trạng": table["tinh_trang"].str.replace("Đã sử dụng ", "", regex=False),
        "Tỉnh (Province)": table["tinh"],
        "Trạng thái (Status)": table["trang_thai"].map(
            {"đã mua": "Đã biến mất (gone)", "đang rao": "Còn rao (listed)"}),
        "Số ngày trên sàn (Days up)": (table["so_gio_ton_tai"] / 24).round(1),
        "Link": "https://www.chotot.com/" + table["list_id"].astype(str) + ".htm",
    })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Giá rao đầu (First price)": st.column_config.NumberColumn(format="localized"),
            "Giá cuối (Last price)": st.column_config.NumberColumn(format="localized"),
            "Link": st.column_config.LinkColumn(display_text="Mở tin"),
        },
    )
    st.caption(f"Hiện {len(table)} tin gần nhất với máy của bạn: cùng tình trạng, % pin gần nhất, "
               "cùng tỉnh, rồi tin mới nhất. Dữ liệu quét từ Chợ Tốt, 08 đến 12/2026; "
               "tin cũ có thể đã bị gỡ. Closest matches first: same condition, nearest battery %, "
               "same province, then newest. Old ads may no longer open.")
