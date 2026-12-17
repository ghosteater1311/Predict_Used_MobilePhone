"""Streamlit demo: guess the first asking price of a used phone.

Run from the project folder:
    streamlit run app.py
"""

import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.end2end.predict import predict

ROOT = Path(__file__).resolve().parent
EXAMPLE_FILE = ROOT / "shared" / "example_phone.csv"
FEATURES_FILE = ROOT / "data" / "features.csv"
CONFIG_FILE = ROOT / "src" / "end2end" / "config.json"
CUTOFFS_FILE = ROOT / "data" / "cutoffs.json"
LISTINGS_FILE = ROOT / "data" / "clean.csv"
SIMILAR_SHOWN = 20
UNKNOWN = "Không rõ"

# Average test error per model (shared/README.md, Launch-age demo / Test).
TEST_MAE = {"XGBoost": 1_343_282, "Random Forest": 1_468_110}

# The ten text flags. Each one is 1 when the ad's title or description mentions it.
FLAGS = {
    "co_zin": ("Máy zin, nguyên bản, chưa sửa", "Original parts, never repaired"),
    "co_tray": ("Có trầy, xước, cấn, móp", "Scratches, dents or chipped paint"),
    "co_vo": ("Bị vỡ, bể, nứt", "Cracked or broken"),
    "co_loi_man": ("Lỗi màn hình (sọc, ám, ố, chảy mực) hoặc đã thay màn",
                   "Screen problems (lines, burn-in, stains, leaking) or replaced screen"),
    "co_thay_pin": ("Đã thay pin", "Battery has been replaced"),
    "co_icloud_lock": ("Dính iCloud / MDM / khóa mạng", "iCloud lock, MDM or carrier lock"),
    "co_mat_face": ("Mất Face ID / vân tay", "Face ID or fingerprint does not work"),
    "co_xac": ("Bán xác (máy hỏng, lấy linh kiện)", "Sold for parts (dead phone)"),
    "co_fullbox": ("Còn hộp, đủ phụ kiện (fullbox)", "Comes with the original box"),
    "co_bao_hanh": ("Còn bảo hành", "Still under warranty"),
}

# The example ad's real first asking price (list_id 121804833 in data/clean.csv).
EXAMPLE_LISTED_PRICE = 3_150_000

STORAGE_GB = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def storage_label(gb):
    if gb is None:
        return f"{UNKNOWN} (unknown)"
    return f"{gb // 1024} TB" if gb >= 1024 else f"{gb} GB"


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


@st.cache_data
def load_cutoffs():
    """The team's bargain / overpriced gaps, chosen on validation ads (src/cutoffs/cutoffs.py)."""
    try:
        cutoffs = json.loads(CUTOFFS_FILE.read_text(encoding="utf-8"))
        return float(cutoffs["hoi_neu_gap_duoi"]), float(cutoffs["ngao_neu_gap_tren"])
    except (OSError, KeyError, ValueError):
        return -0.2, 0.1


def show_verdict(listed, predicted):
    bargain, overpriced = load_cutoffs()
    gap = listed / predicted - 1
    st.metric("Giá rao trong tin (Listed price)", f"{listed:,.0f} VND",
              delta=f"{gap:+.0%} so với dự đoán (vs. predicted)", delta_color="inverse")
    # Treat floating-point rounding at the inclusive thresholds as equality.
    if gap <= bargain or math.isclose(gap, bargain, rel_tol=0.0, abs_tol=1e-12):
        st.success(f"🟢 **Giá hời (Bargain).** Rẻ hơn dự đoán {-gap:.0%}. "
                   "Nên kiểm tra kỹ máy vì giá thấp bất thường có thể do lỗi chưa nói rõ. "
                   "Check the phone carefully: a very low price can hide a problem.")
    elif gap >= overpriced or math.isclose(gap, overpriced, rel_tol=0.0, abs_tol=1e-12):
        st.error(f"🔴 **Giá cao (Overpriced).** Đắt hơn dự đoán {gap:.0%}. "
                 "Bạn có thể thương lượng giảm giá. You have room to negotiate.")
    else:
        st.info("⚪ **Giá hợp lý (Fair price).** Gần với giá dự đoán. Close to the predicted price.")
    st.caption(
        f"Cách phân loại: giá rao thấp hơn dự đoán từ {-bargain:.0%} trở lên là hời, cao hơn từ "
        f"{overpriced:.0%} trở lên là giá cao, còn lại là hợp lý. Ngưỡng này do nhóm chọn trên tập "
        "validation: ở các mức đó, tỉ lệ tin biến mất trong 72 giờ khác mức trung bình ít nhất 10 điểm. "
        f"(Bargain if at least {-bargain:.0%} below the prediction, overpriced if at least "
        f"{overpriced:.0%} above. The team chose these cut-offs on validation ads, where those "
        "gaps changed the share of ads gone within 72 hours by 10+ points.)"
    )


@st.cache_data
def model_names():
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))["final"]
    default = config["default_model"]
    names = list(config["models"])
    return [default] + [n for n in names if n != default]


def index_of(options, value):
    return options.index(value) if value in options else len(options) - 1


st.set_page_config(page_title="Định giá điện thoại cũ", page_icon="📱", layout="centered")
st.title("📱 Định giá điện thoại cũ")
st.caption("Used phone price check. Nhập thông tin chiếc điện thoại bạn thấy trên mạng "
           "(ví dụ tin đăng Chợ Tốt) để xem giá rao ban đầu mà mô hình dự đoán.")

example = load_example()
choices = load_choices()

# Prefill the form with the example phone the first time the page opens.
if "prefilled" not in st.session_state:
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

# ---- 1. The phone ----
st.subheader("1. Điện thoại (The phone)")
col1, col2 = st.columns(2)
with col1:
    hang = st.selectbox("Hãng (Brand)", choices["hang"], key="hang")
with col2:
    brand_models = choices["dong_may"].get(hang, [UNKNOWN])
    default_model = example["dong_may"] if hang == example["hang"] else brand_models[0]
    dong_may = st.selectbox(
        "Dòng máy (Model)", brand_models, index=index_of(brand_models, default_model),
        key=f"dong_may_{hang}", accept_new_options=True,
        help="Chỉ hiện các dòng máy của hãng đã chọn. Gõ để tìm. "
             "A model the data has never seen is allowed, but the guess is less reliable.",
    )

col1, col2 = st.columns(2)
with col1:
    dung_luong_gb = st.selectbox(
        "Dung lượng (Storage)", [*STORAGE_GB, None], format_func=storage_label,
        key="dung_luong_gb",
    )
with col2:
    tinh_trang = st.selectbox(
        "Tình trạng (Condition)", choices["tinh_trang"], key="tinh_trang",
        help="Đã sử dụng (chưa sửa chữa) = used, never repaired. "
             "Đã sử dụng (qua sửa chữa) = used, has been repaired.",
    )

pin_unknown = st.checkbox("Không biết % pin (battery health not stated)", key="pin_unknown")
pin_pct = st.slider("Pin còn bao nhiêu % (Battery health)", 50, 100, key="pin_pct",
                    disabled=pin_unknown)

# ---- 2. The ad ----
st.subheader("2. Tin đăng (The ad)")
gia_rao = st.number_input(
    "Giá rao trong tin, VND (Listed price)", min_value=0, step=100_000, key="gia_rao",
    placeholder="Ví dụ 3150000", format="%d",
    help="Không bắt buộc. Nhập để biết giá này hời, hợp lý hay cao. "
         "Optional: enter it to see if the price is a bargain, fair or overpriced.",
)
tinh = st.selectbox("Tỉnh / thành phố (Province)", choices["tinh"], key="tinh")
col1, col2 = st.columns(2)
with col1:
    so_anh = st.number_input("Số ảnh trong tin (Number of photos)", 0, 50, step=1, key="so_anh")
with col2:
    so_tin = st.number_input(
        "Số tin đã bán của người bán (Seller's sold ads)", 0, 10_000, step=1, key="so_tin",
        help="Số trên trang người bán. Để 0 nếu không thấy (0 if not shown).",
    )

st.markdown("**Tin đăng có nhắc tới… (Does the ad mention…)**")
st.caption("Đánh dấu nếu tiêu đề hoặc mô tả có nói tới. Tick a box if the title or description says so.")
col1, col2 = st.columns(2)
for i, (flag, (vi, en)) in enumerate(FLAGS.items()):
    with (col1 if i % 2 == 0 else col2):
        st.checkbox(vi, key=flag, help=en)

# ---- 3. Predict ----
st.subheader("3. Dự đoán (Prediction)")
col1, col2 = st.columns(2)
with col1:
    model_name = st.selectbox("Mô hình (Model)", model_names())
with col2:
    today = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date()
    date = st.date_input("Ngày định giá (Price date)", today, format="DD/MM/YYYY",
                         help="Dùng để tính tuổi của dòng máy. Used to work out how old the model is.")

if st.button("Dự đoán giá (Predict price)", type="primary", width="stretch"):
    phone = {
        "hang": hang,
        "dong_may": dong_may or UNKNOWN,
        "tinh_trang": tinh_trang,
        "tinh": tinh,
        "so_anh": int(so_anh),
        "so_tin_da_ban_cua_nguoi_ban": int(so_tin),
        "dung_luong_gb": float("nan") if dung_luong_gb is None else float(dung_luong_gb),
        "pin_pct": float("nan") if pin_unknown else float(pin_pct),
        **{flag: int(st.session_state[flag]) for flag in FLAGS},
    }
    try:
        with st.spinner("Đang tính… (working)"):
            price = predict(phone, date=str(date), model_name=model_name)
    except FileNotFoundError:
        st.error("Không tìm thấy file mô hình. Model file missing: run "
                 "`python src/end2end/train.py` first.")
    else:
        st.metric("Giá rao ban đầu dự đoán (Predicted first asking price)", f"{price:,.0f} VND")
        mae = TEST_MAE.get(model_name)
        if mae:
            st.caption(f"Khoảng {price / 1e6:,.1f} triệu đồng. Trên tập kiểm tra, {model_name} "
                       f"sai trung bình khoảng {mae / 1e6:,.2f} triệu (average test error "
                       f"{mae:,.0f} VND).")
        if gia_rao:
            show_verdict(float(gia_rao), price)
        else:
            st.caption("Nhập giá rao ở mục 2 để so sánh. Enter the listed price in section 2 to compare.")
        with st.expander("Dữ liệu gửi cho mô hình (Inputs sent to the model)"):
            st.dataframe(pd.DataFrame([phone]).T.rename(columns={0: "value"}).astype("string"))
        show_similar(phone, float(gia_rao) if gia_rao else None)
