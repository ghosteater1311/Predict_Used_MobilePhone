"""Predict the first asking price in VND for one phone."""

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

local_features = Path(__file__).with_name("features").is_dir()
if local_features and __package__:
    from .features.add_launch_age import add_launch_age
elif __package__ and "." in __package__:
    from ..features.add_launch_age import add_launch_age
else:
    if not __package__ and not local_features:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from features.add_launch_age import add_launch_age


def predict(row, *, date=None, model_name=None):
    """Use one row of phone features. By default, use today's date in Vietnam."""
    folder = Path(__file__).resolve().parent
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))["final"]
    if model_name is None:
        model_name = config["default_model"]
    model = joblib.load(folder / config["models"][model_name])
    details = row.copy() if isinstance(row, pd.DataFrame) else pd.DataFrame([row])
    if len(details) != 1:
        raise ValueError("Give one phone per call to predict().")
    needed = [col for col in model.feature_names_in_ if col != "months_since_launch"]
    missing = [col for col in needed if col not in details]
    if missing:
        raise ValueError(f"Missing phone details: {', '.join(missing)}.")
    details["dong_may"] = details["dong_may"].astype("string")
    if date is None:
        date = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date()
    else:
        date = pd.Timestamp(date)
        if date.tzinfo is not None:
            date = date.tz_convert("Asia/Ho_Chi_Minh")
        date = date.date()
    details = add_launch_age(details, date=date, dates_file=folder / config["launch_dates_file"])
    return float(model.predict(details[model.feature_names_in_])[0])
