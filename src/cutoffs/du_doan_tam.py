# temp fair price model, thay bang predict cua Duc Anh khi co T7
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

c = pd.read_csv("clean.csv", low_memory=False, usecols=["list_id", "gia_ban_dau", "split"])
d = pd.read_csv("features.csv").merge(c, on="list_id")

X = d.drop(columns=["list_id", "gia_ban_dau", "split"])
for col in ["hang", "dong_may", "tinh_trang", "tinh"]:
    X[col] = X[col].astype("category")
y = np.log(d["gia_ban_dau"])

# train only, predict val + test
tr = d["split"] == "train"
m = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                 colsample_bytree=0.8, enable_categorical=True, tree_method="hist", random_state=42)
m.fit(X[tr], y[tr])

ra = d["split"].isin(["val", "test"])
out = pd.DataFrame({"list_id": d.loc[ra, "list_id"], "gia_hop_ly": np.exp(m.predict(X[ra])).round(-3)})
out.to_csv("du_doan_tam.csv", index=False)
print(f"du_doan_tam.csv: {len(out)} tin")
