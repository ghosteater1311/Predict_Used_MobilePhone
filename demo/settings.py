"""File paths, constants, and small helpers shared by the demo modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_FILE = ROOT / "shared" / "example_phone.csv"
FEATURES_FILE = ROOT / "data" / "features.csv"
CONFIG_FILE = ROOT / "src" / "end2end" / "config.json"
CUTOFFS_FILE = ROOT / "data" / "cutoffs.json"
LISTINGS_FILE = ROOT / "data" / "clean.csv"
SIMILAR_SHOWN = 20
UNKNOWN = "unknown"
TIMEZONE = "Asia/Ho_Chi_Minh"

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

EXAMPLE_LISTED_PRICE = 3_150_000

STORAGE_GB = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

def storage_label(gb):
    if gb is None:
        return f"{UNKNOWN} (unknown)"
    return f"{gb} GB"

def index_of(options, value):
    return options.index(value) if value in options else len(options) - 1