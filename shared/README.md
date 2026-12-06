# Phone price demo

Give the demo the details of one used phone. It returns a guess for the seller’s first asking price in VND. XGBoost is the default model. Both saved models learned from 25,126 listings posted up to 19 November 2026.

## Try one phone

Copy this whole folder. Open a terminal in it. With Python 3.13, run:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python
```

Then run this Python example:

```python
import pandas as pd
from predict import predict

phone = pd.read_csv("example_phone.csv").iloc[0]
print(f"{predict(phone):,.0f} VND")
```

The example is a 64 GB iPhone XS Max. For a repeatable check, `predict(phone, date="2026-12-05")` gives **2,944,879 VND** for this row, rounded to the nearest VND. To try the other model, call `predict(phone, model_name="Random Forest")`. On macOS, if XGBoost reports a missing `libomp.dylib`, install the OpenMP library with `brew install libomp`.

## Give it a different phone

Pass a dictionary, a pandas row, or a one-row table. Use all 18 columns from [example_phone.csv](example_phone.csv). A row from the team’s `features.csv` works too.

| Fields | What to give the model |
| --- | --- |
| `hang`, `dong_may`, `tinh_trang`, `tinh` | Brand, model, condition, and province. Keep the names used by the team. Use `"Không rõ"` for an unknown name. |
| `dung_luong_gb`, `pin_pct` | Storage in GB and battery health in percent. Leave an unknown value blank in the CSV. |
| `so_anh`, `so_tin_da_ban_cua_nguoi_ban` | Photo count and the seller’s sold-ad count. The team’s feature file uses 0 for a missing count. |
| The ten columns starting with `co_` | Use the 0 or 1 values from the team’s text checks. For example, `co_tray = 1` means the ad mentions scratches or dents. |

`predict()` calculates input 19, the age of the phone model in months, using the [launch dates](features/launch_dates.csv) and today’s date in Vietnam. Unknown launch dates are supported. Some listings were updated after the price was first recorded. A new date can change the age without changing the predicted price.

## Read the scores

In [results.csv](results.csv), start with the `Version` and `Split` columns.

- **Launch-age demo / Validation.** We used the demo settings to fit separate models on 19,914 training listings. We checked them on 5,212 later validation phones. Both tree models gave every phone a price. XGBoost used 750 trees, depth 9, and a learning rate of 0.10. Its average error was **1,399,058 VND**. Random Forest had an average error of **1,406,815 VND**. After the check, the demo models were trained on all 25,126 listings.
- **Launch-age demo / Test.** The saved models learned from all 25,126 training and validation listings. We used the same 750-tree XGBoost settings and found each phone model’s age on its posting date. On all 5,621 test phones, the average error was **1,343,282 VND** for XGBoost and **1,468,110 VND** for Random Forest. These are the same test listings we used in the earlier comparison.

Use the **Same phones** rows to compare all three methods on listings where the median baseline could also give a price. Read the full-set coverage to see how often each method gave a price.

Keep `model.joblib`, `random_forest.joblib`, `predict.py`, `config.json`, and the `features/` folder together. The models already include the steps that prepare their inputs.
