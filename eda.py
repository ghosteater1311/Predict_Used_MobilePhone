"""EDA v3 for the Chợ Tốt used phone project (T10 in the team plan, 4 Dec 2026).

Inputs (from the frozen project snapshot):
  - data/clean.csv                Huân's T2 output (Drop rules applied, split column)
  - data/bao_cao_thieu.csv         missing % before/after cleaning
  - data/bao_cao_loai.csv          rows dropped per rule
  - data/nhat_ky_quet_20261202.csv scan log (T1 freeze, 2 Dec)
  - data/labels.csv               official T5 labels, including repost correction
Rules follow the plan's Overview tab: target = gia_ban_dau (asking price), split by posting date,
"đã mua" = ad disappeared (not a sale), scan times are UTC.
Outputs: slides/charts/0[1-5]_*.png, data/eda_summary.json
Run: .venv/bin/python eda.py
v2 (5 Nov, Huân's first sheet) is eda_v2_20261105.py; its charts are in slides/charts_v2/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SRC = ROOT / "data"
CLEAN = SRC
LOG = SRC / "nhat_ky_quet_20261202.csv"
OUT = ROOT / "slides" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
})


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=15, color=INK, fontweight="bold", pad=24 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=INK2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# ---------- load ----------
df = pd.read_csv(CLEAN / "clean.csv", dtype=str, encoding="utf-8-sig")
dropped = pd.read_csv(CLEAN / "bao_cao_loai.csv", encoding="utf-8-sig")
missing = pd.read_csv(CLEAN / "bao_cao_thieu.csv", encoding="utf-8-sig", index_col=0)
log = pd.read_csv(LOG, dtype=str)

df["price"] = pd.to_numeric(df["gia_ban_dau"], errors="coerce")  # target: first asking price
df["hours"] = pd.to_numeric(df["so_gio_ton_tai"], errors="coerce")
df["posted"] = pd.to_datetime(df["thoi_gian_dang"], errors="coerce")
df["gone"] = df["trang_thai"].eq("đã mua")

S = {"source": "clean.csv from team Drive (data cleaning.zip, 3 Dec 00:03)"}
S["rows_clean"] = len(df)
S["dup_list_id"] = int(df["list_id"].duplicated().sum())
S["dropped_by_rule"] = dict(zip(dropped.iloc[:, 0], dropped.iloc[:, 1].astype(int)))
S["rows_before_drop"] = len(df) + int(dropped.iloc[:, 1].sum())
S["split"] = df["split"].fillna("after 27 Nov (not used)").value_counts().to_dict()
S["posted_range"] = [str(df["posted"].min().date()), str(df["posted"].max().date())]
S["scans"] = len(log)
S["scan_range_utc"] = [log["thoi_diem"].iloc[0], log["thoi_diem"].iloc[-1]]
S["missing_pct_before_after"] = {k: [float(r.iloc[0]), float(r.iloc[1])] for k, r in missing.iterrows()}
S["price_outside_200k_60M"] = int((~df["price"].between(200_000, 60_000_000)).sum())

p = df["price"]
S["price"] = {k: int(v) for k, v in p.quantile([.1, .25, .5, .75, .9]).items()}
S["price_median_apple_vs_other"] = [int(p[df["hang"].eq("Apple")].median()), int(p[~df["hang"].eq("Apple")].median())]
S["round_100k_pct"] = round(float((p % 100_000 == 0).mean() * 100), 1)
S["round_500k_pct"] = round(float((p % 500_000 == 0).mean() * 100), 1)
S["condition"] = df["tinh_trang"].value_counts().to_dict()
S["brand"] = df["hang"].value_counts().head(8).to_dict()
S["storage"] = df["dung_luong"].value_counts().head(6).to_dict()
S["top_province"] = df["tinh"].value_counts().head(5).to_dict()
S["gone_total"] = int(df["gone"].sum())
S["gone_over_1400h"] = int((df["gone"] & df["hours"].ge(1400)).sum())
S["price_changed"] = int(pd.to_numeric(df["so_lan_doi_gia"], errors="coerce").gt(0).sum())
S["new_per_scan_median"] = float(pd.to_numeric(log["tin_moi"], errors="coerce").iloc[1:].median())

# ---------- chart 1: price distribution ----------
LOW, HIGH = 200_000, 60_000_000
fig, ax = plt.subplots(figsize=(10, 5))
bins = np.logspace(np.log10(LOW), np.log10(HIGH), 50)
ax.hist(p, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1)
ax.set_xscale("log")
ticks = [5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7]
ax.set_xticks(ticks, ["0.5M", "1M", "2M", "5M", "10M", "20M", "50M"])
ax.axvline(S["price"][0.5], color=INK, linewidth=1.5, linestyle="--")
ax.text(S["price"][0.5] * 1.05, ax.get_ylim()[1] * 0.93, f"median {S['price'][0.5]/1e6:.1f}M", color=INK, fontsize=11)
ax.set_xlabel("First asking price (VND, log scale)"); ax.set_ylabel("Listings")
title(ax, "Asking price distribution", f"{len(df):,} listings after cleaning")
save(fig, "01_price_distribution.png")

# ---------- chart 2: brands ----------
b = df["hang"].value_counts()
b = pd.concat([b.head(6), pd.Series({"Other": b.iloc[6:].sum()})])[::-1]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(b.index, b.values, color=BLUE, height=0.65)
for i, v in enumerate(b.values):
    ax.text(v + b.max() * 0.01, i, f"{v:,}  ({v/b.sum():.0%})", va="center", color=INK2, fontsize=11)
ax.grid(axis="y", visible=False); ax.set_xlabel("Listings")
ax.set_xlim(0, b.max() * 1.18)
title(ax, "Listings by brand", f"{len(df):,} listings after cleaning")
save(fig, "02_brands.png")

# ---------- chart 3: iPhone generation, same configuration ----------
ip = df[df["dong_may"].str.match(r"^iPhone (1[1-7]) Pro Max$", na=False)
        & df["tinh_trang"].str.contains("chưa sửa", na=False)
        & df["dung_luong"].eq("256 GB")].copy()
ip["gen"] = ip["dong_may"].str.extract(r"(\d+)", expand=False).astype(int)
piv = ip.groupby("gen")["price"].agg(["median", "count"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(piv.index, piv["median"] / 1e6, color=BLUE, width=0.6)
for g, r in piv.iterrows():
    ax.text(g, r["median"] / 1e6 + 0.4, f"{r['median']/1e6:.1f}M", ha="center", color=INK, fontsize=11)
    ax.text(g, 0.5, f"n={int(r['count'])}", ha="center", color=SURFACE, fontsize=9)
ax.set_xticks(piv.index, [f"{g} PM" for g in piv.index]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Median asking price (M VND)")
title(ax, "Median price by iPhone generation", "Same configuration: Pro Max, 256 GB, used, never repaired")
save(fig, "03_iphone_generation.png")
S["iphone_pm_256_median"] = {int(k): [int(r["median"]), int(r["count"])] for k, r in piv.iterrows()}

# ---------- baseline + price gap (no leakage: peer medians from the train split only) ----------
df["peer_key"] = df["dong_may"] + "|" + df["dung_luong"].fillna("?") + "|" + df["tinh_trang"]
train = df[df["split"].eq("train") & df["dung_luong"].notna()]
g = train.groupby("peer_key")["price"].agg(["median", "count"])
g = g[g["count"] >= 10]
df["peer_median"] = df["peer_key"].map(g["median"])
S["baseline_groups"] = len(g)
for sp in ["val", "test"]:
    part = df[df["split"].eq(sp)]
    hit = part.dropna(subset=["peer_median"])
    err = (hit["price"] - hit["peer_median"]).abs()
    S[f"baseline_{sp}"] = {
        "rows": len(part), "covered": len(hit), "coverage_pct": round(len(hit) / len(part) * 100, 1),
        "mae_vnd": int(err.mean()), "median_pct_error": round(float((err / hit["price"]).median() * 100), 1),
    }

# ---------- chart 4: gone within 72 h by price gap (T5 label definition) ----------
# T5-labelled ads posted 5–27 Nov with an available train peer median.
win = df[df["posted"].between("2026-11-05", "2026-11-28") & df["peer_median"].notna()].copy()
# Use T5 as the single source of truth. Unlabelled ads are outside the T5 cohort.
t5 = pd.read_csv(SRC / "labels.csv", dtype={"list_id": str},
                 usecols=["list_id", "gone_72h"])
if not t5["list_id"].is_unique or not t5["gone_72h"].isin([0, 1]).all():
    raise ValueError("labels.csv must have unique list_id and binary gone_72h.")
win = win.merge(t5, on="list_id", how="inner", validate="one_to_one")
win["gap"] = win["price"] / win["peer_median"] - 1
edges = [-np.inf, -0.2, -0.05, 0.05, 0.2, np.inf]
labels = ["> 20% below", "5–20% below", "Within ±5%", "5–20% above", "> 20% above"]
win["bucket"] = pd.cut(win["gap"], edges, labels=labels)
r = win.groupby("bucket", observed=False)["gone_72h"].agg(["mean", "count"])
S["gone_72h_by_gap"] = {k: [round(v["mean"] * 100, 1), int(v["count"])] for k, v in r.iterrows()}
S["gone_72h_window"] = {"rows": len(win), "base_rate_pct": round(float(win["gone_72h"].mean() * 100), 1)}
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(labels)), r["mean"] * 100, color=BLUE, width=0.6)
for i, (k, v) in enumerate(r.iterrows()):
    ax.text(i, v["mean"] * 100 + 0.8, f"{v['mean']*100:.0f}%", ha="center", color=INK, fontsize=13, fontweight="bold")
    ax.text(i, 1.5, f"n={int(v['count']):,}", ha="center", color=SURFACE, fontsize=10)
ax.set_xticks(range(len(labels)), labels); ax.grid(axis="x", visible=False)
ax.set_ylim(0, r["mean"].max() * 100 * 1.2)
ax.set_ylabel("% of ads gone within 72 hours")
ax.set_xlabel("First asking price vs. train median of same model + storage + condition")
title(ax, "Cheaper ads disappear faster", f"{len(win):,} ads posted 5–27 Nov; 'gone' means the ad disappeared, not a confirmed sale")
save(fig, "04_gone_rate_by_price_gap.png")

# ---------- chart 5: missing values before vs after cleaning ----------
m = missing.loc[["dong_may", "dung_luong", "mau", "bao_hanh"]].copy()
m.index = ["Model", "Storage", "Color", "Warranty"]
m = m.iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 4.5))
y = np.arange(len(m)); h = 0.38
ax.barh(y + h/2, m.iloc[:, 0], h, color=MUTED, label="Before cleaning")
ax.barh(y - h/2, m.iloc[:, 1], h, color=BLUE, label="After cleaning")
for i in range(len(m)):
    ax.text(m.iloc[i, 0] + 1, y[i] + h/2, f"{m.iloc[i, 0]:.1f}%", va="center", color=INK2, fontsize=10)
    ax.text(m.iloc[i, 1] + 1, y[i] - h/2, f"{m.iloc[i, 1]:.1f}%", va="center", color=INK, fontsize=10)
ax.set_yticks(y, m.index)
ax.set_xlim(0, 100); ax.set_xlabel("% of listings missing this field"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="upper right")
title(ax, "Missing values before and after cleaning", "Model filled from title and description; warranty left as is")
save(fig, "05_missing_values.png")

(ROOT / "data" / "eda_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=str))
print(json.dumps(S, ensure_ascii=False, indent=1, default=str))
