"""Run the training option selected in config.json next to this file."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
NAMES = ["hang", "dong_may", "tinh_trang", "tinh"]
NUMBERS = [
    "so_anh", "so_tin_da_ban_cua_nguoi_ban", "dung_luong_gb", "pin_pct",
    "co_zin", "co_tray", "co_vo", "co_loi_man", "co_thay_pin", "co_icloud_lock",
    "co_mat_face", "co_xac", "co_fullbox", "co_bao_hanh",
]
AGE = "months_since_launch"

GROUP_COLUMNS = ["dong_may", "dung_luong", "tinh_trang"]
FEATURES = ["hang", *GROUP_COLUMNS]
TARGET = "gia_ban_dau"


def load_listings(path):
    """Read the phone details and the first asking price from a prepared CSV."""
    rows = pd.read_csv(
        path, encoding="utf-8-sig", usecols=["list_id", *FEATURES, TARGET],
        dtype={"list_id": "string"},
    ).set_index("list_id")
    if rows.empty or rows.index.hasnans or not rows.index.is_unique:
        raise ValueError(f"{path.name} needs at least one row and a unique ID for each listing.")
    prices = pd.to_numeric(rows[TARGET], errors="raise")
    if not (np.isfinite(prices) & prices.gt(0)).all():
        raise ValueError(f"Each {TARGET} in {path.name} must be a finite price above zero.")
    rows[TARGET] = prices
    return rows


def predict_baseline(train, test_details):
    groups = train.groupby(GROUP_COLUMNS)[TARGET]
    table = groups.agg(train_count="count", predicted_vnd="median")
    supported = table.loc[table["train_count"] >= 10, "predicted_vnd"]
    return test_details.join(supported, on=GROUP_COLUMNS)["predicted_vnd"]


def train_and_predict(train, test_details):
    """Use the same features, log prices, and tree settings as the notebooks."""
    predictions = pd.DataFrame(index=test_details.index)
    predictions["Median baseline"] = predict_baseline(train, test_details)
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=2,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror", n_estimators=250, learning_rate=0.10,
            max_depth=5, tree_method="hist", random_state=42, n_jobs=2,
        ),
    }
    for name, tree_model in models.items():
        encoder = OneHotEncoder(handle_unknown="ignore")
        model = TransformedTargetRegressor(
            regressor=make_pipeline(encoder, tree_model),
            func=np.log, inverse_func=np.exp,
        )
        model.fit(train[FEATURES], train[TARGET])
        predictions[name] = model.predict(test_details)
    return predictions


def evaluate_prices(actual, predicted):
    """Score guesses in VND. A missing guess only counts towards coverage."""
    if not actual.index.equals(predicted.index):
        raise ValueError("Actual prices and guesses must have the same listing IDs in order.")
    covered = predicted.notna()
    prices = actual[covered]
    guesses = predicted[covered].astype(float)
    if not (np.isfinite(guesses) & guesses.gt(0)).all():
        raise ValueError("Each guess must be missing or a finite price above zero.")
    errors = (guesses - prices).abs()
    return {
        "Predictions": len(guesses),
        "Coverage (%)": 100 * covered.mean(),
        "MAE (VND)": errors.mean(),
        "RMSE (VND)": np.sqrt((errors ** 2).mean()),
        "R²": r2_score(prices, guesses) if prices.nunique() > 1 else np.nan,
        "Median abs error (%)": (100 * errors / prices).median(),
    }


def main(config_path=CONFIG_PATH):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    option = str(config["training_option"])
    if option == "final":
        train_final(config["final"], config_path.parent)
        return

    training_files = config["training_files"]
    if option not in training_files:
        raise ValueError(f"Set training_option in config.json to final or one of: {', '.join(training_files)}.")

    train = load_listings(config_path.parent / training_files[option])
    test = load_listings(config_path.parent / config["test_file"])
    if not train.index.intersection(test.index).empty:
        raise ValueError("The training and test files contain the same listing ID.")

    predictions = train_and_predict(train, test[FEATURES])
    actual = test[TARGET]
    scores = {name: evaluate_prices(actual, predictions[name]) for name in predictions}
    results = pd.DataFrame.from_dict(scores, orient="index")
    # Compare all three models on the phones that they all priced.
    shared = predictions.dropna()
    results["Shared MAE (VND)"] = shared.sub(actual.loc[shared.index], axis=0).abs().mean()
    print(f"Training option {option} | {len(train):,} training listings | "
          f"{len(test):,} test listings | {len(shared):,} shared predictions per model")
    print(results.to_string(float_format="{:,.3f}".format, na_rep="N/A"))


def load_release_splits(config, folder, splits):
    """Read the chosen groups and find each listing's age on its posting date."""
    if __package__ and "." in __package__:
        from ..features.add_launch_age import add_launch_age
    else:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from features.add_launch_age import add_launch_age

    parts = []
    for split in splits:
        frame = pd.read_csv(
            folder / config["split_files"][split], index_col="list_id", dtype={"list_id": "string"},
            usecols=["list_id", *NAMES, *NUMBERS, TARGET],
        )
        parts.append(frame.assign(split=split))
    pool = pd.concat(parts, verify_integrity=True)
    dates = pd.read_csv(
        folder / config["clean_file"], index_col="list_id", dtype={"list_id": "string", "split": "string"},
        usecols=["list_id", "thoi_gian_dang", "split"], parse_dates=["thoi_gian_dang"],
    )
    pool = pool.join(dates.rename(columns={"split": "split_clean"}), validate="one_to_one")
    if pool.index.hasnans or pool["thoi_gian_dang"].isna().any():
        raise ValueError("Every listing needs an ID and a posting date.")
    if not pool["split"].eq(pool["split_clean"]).fillna(False).all():
        raise ValueError("Each listing must have the same split as in clean.csv.")
    if not (np.isfinite(pool[TARGET]) & pool[TARGET].gt(0)).all():
        raise ValueError("The first asking prices must be positive and finite.")
    return add_launch_age(pool, date_col="thoi_gian_dang", dates_file=folder / config["launch_dates_file"])


def load_training_pool(config, folder):
    return load_release_splits(config, folder, ("train", "val"))


def make_price_model(name, xgboost_settings=None):
    if name == "Random Forest":
        tree = RandomForestRegressor(n_estimators=100, min_samples_leaf=1, max_features=0.5,
                                     random_state=42, n_jobs=2)
        age_rule = SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True)
    elif name == "XGBoost":
        if xgboost_settings is None:
            xgboost_settings = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["final"]["xgboost_settings"]
        tree = XGBRegressor(**xgboost_settings, tree_method="hist", objective="reg:squarederror",
                            random_state=42, n_jobs=2)
        age_rule = "passthrough"
    else:
        raise ValueError(f"Unknown model: {name}")

    encoder = OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist",
                            sparse_output=False, dtype=np.float32)
    preprocess = ColumnTransformer([
        ("names", encoder, NAMES),
        ("numbers", SimpleImputer(strategy="median", add_indicator=True), NUMBERS),
        ("launch_age", age_rule, [AGE]),
    ])
    return TransformedTargetRegressor(regressor=make_pipeline(preprocess, tree),
                                      func=np.log, inverse_func=np.exp)


def train_final(config, folder):
    pool = load_training_pool(config, folder)
    inputs = pool[[*NAMES, *NUMBERS, AGE]]
    print(f"Training listings: {len(pool):,}. Known launch age: {inputs[AGE].count():,}.", flush=True)
    for name, file_name in config["models"].items():
        model = make_price_model(name, config["xgboost_settings"])
        model.fit(inputs, pool[TARGET])
        path = folder / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path, compress=3)
        print(f"{name}: saved {file_name}", flush=True)


if __name__ == "__main__":
    main()
