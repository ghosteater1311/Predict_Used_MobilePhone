"""Add months_since_launch to any table with dong_may and a date column.

Usage in features.py / predict.py:
    from add_launch_age import add_launch_age
    df = add_launch_age(df, date_col="thoi_gian_dang")      # training: age when the ad was posted
    row = add_launch_age(row, date=pd.Timestamp.today())     # demo: age today; the price change is learned

How it works: launch_dates.csv lists iPhone launch dates. Phones not in the list (Android, "iPhone SE"
with no generation) get NaN; XGBoost handles NaN, Random Forest needs a fill (e.g. -1).
Assumption to state in the report: an older generation today shows what a newer one will cost later.
That is a comparison across models at one time, not price history; it also mixes age with the newer phone being better.
"""
from pathlib import Path

import pandas as pd

def add_launch_age(df, date_col=None, date=None, *, dates_file=Path(__file__).with_name("launch_dates.csv")):
    dates = pd.read_csv(dates_file, parse_dates=["launch_date"])
    launch_dates = dict(zip(dates["dong_may"].str.strip().str.lower(), dates["launch_date"]))
    df = df.copy()
    launch = df["dong_may"].str.strip().str.lower().map(launch_dates)
    when = pd.to_datetime(df[date_col]) if date_col else pd.Timestamp(date)
    df["months_since_launch"] = ((when - launch).dt.days / 30.44).clip(lower=0).round(1)  # 2 ads predate launch
    return df
