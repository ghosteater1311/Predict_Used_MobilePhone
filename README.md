# Used phone asking prices on Chợ Tốt

Given the details in one phone ad, how close can we get to the seller’s first asking price? We predict `gia_ban_dau` in Vietnamese đồng (VND). The data records the asking price. The final sale price is unknown.

The December demo uses **XGBoost**. It gave a price for all **5,621 test listings**, with an average error of **1,343,282 VND**. A simpler rule worked well when enough similar listings were available. Read the [project report](docs/report.tex) for the methods, results, and discussion.

## Try the saved model

From the project folder, set up Python 3.13 on macOS or Linux.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run this example in Python. It uses a 64 GB iPhone XS Max. The fixed date makes the result easy to check.

```python
import pandas as pd
from src.end2end.predict import predict

phone = pd.read_csv("shared/example_phone.csv").iloc[0]
price = predict(phone, date="2026-12-05")
print(f"{price:,.0f} VND")  # 2,944,879 VND
```

Use `predict(phone)` for today’s date in Vietnam. To use Random Forest, pass `model_name="Random Forest"`. The function reads 18 phone details and adds the time since the phone model came out. If XGBoost reports a missing `libomp.dylib` on macOS, run `brew install libomp`.

To give the demo to a teammate, copy the whole [shared folder](shared/). It includes both saved models, a sample phone, the scores, and a [short user guide](shared/README.md).

## Train and check the December models

Choose the project environment as the notebook kernel. Run the notebooks from top to bottom. The prepared CSVs and trained models are already in this project.

1. **Prepare the data.** Match the rows in `clean.csv` and `features.csv` by `list_id`. Save one CSV for each group in `data/data_release/`. Input and output paths for this step are in [train_config.json](src/train_config.json). [Prepare data notebook](src/prepare_data.ipynb)
2. **Choose the settings.** Learn from 19,914 training listings and check guesses on 5,212 validation listings. This notebook tests 18 inputs and chooses the settings with the lowest average error in VND. [Choose model settings](src/select_models.ipynb)
3. **Train the final models.** Set `training_option` to `"final"` in [the training config](src/end2end/config.json). Run the command below from the project folder. It adds launch age as input 19 and fits both tree models on the 25,126 training and validation listings. It saves XGBoost in `results/model.joblib` and Random Forest in `results/random_forest.joblib`.
4. **Check the scores.** The final notebook checks the 19-input settings on validation using models fitted on training only. For test, it loads the saved models from step 3. It also builds the median baseline from the same training rows as the trees in each check. [Final test notebook](src/final_test.ipynb)

```bash
python src/end2end/train.py
```

To change the final XGBoost settings, edit `final.xgboost_settings` in the training config. The paths there start from `src/end2end/`. The copy of the model inside `shared/` is for the demo. After a new training run, copy the new model files from `results/` into `shared/` to update that copy.

## Read the December results

Validation covers **13–19 November 2026**. Test covers **20–27 November 2026**. For each listing, we compare the guess with the seller’s first asking price. **MAE** means the average size of the error in VND. The last column compares all three methods on exactly the same listings.

| Model | Test listings priced | Test MAE on listings priced | MAE on the same 3,630 listings |
| --- | ---: | ---: | ---: |
| Median baseline | 3,630 of 5,621 | 1,241,802 VND | 1,241,802 VND |
| Random Forest | 5,621 of 5,621 | 1,468,110 VND | 1,407,816 VND |
| XGBoost | 5,621 of 5,621 | 1,343,282 VND | 1,272,113 VND |

The baseline needs at least ten earlier listings with the same model, storage, and condition. It had the smallest average error on the listings it could price. XGBoost had the smallest average error among models that priced every listing. We also used this test period for an earlier model comparison.

- For validation and test scores, including coverage, use [shared/results.csv](shared/results.csv).
- For the actual price and all three guesses on each test listing, use [test_predictions.csv](results/test_predictions.csv).
- For errors by brand, use [errors_by_brand.csv](results/errors_by_brand.csv).

## Follow the first experiment from 5 November

We started with `data/data_clean.csv`. Four rows had no asking price and four had a price of zero. We kept 14,030 listings and split them by posting day. These notebooks show each step on the smaller dataset.

| Step | What to look for |
| --- | --- |
| [Load data](src/load_data.ipynb) and [split data](src/split_data.ipynb) | Find the target and make the groups of 9,827 training, 2,141 validation, and 2,062 test listings. |
| [Median baseline](src/baseline.ipynb) and [metrics](src/metrics.ipynb) | Check a median by hand and see how a missing guess affects coverage. |
| [Random Forest](src/random_forest.ipynb) and [XGBoost](src/xgboost.ipynb) | Follow a phone through each model and compare their validation guesses. |
| [Compare on test](src/compare_in_test_set.ipynb) | See what changed when we added 2,141 newer listings to training and scored the same test phones again. |

To repeat the first experiment, set `training_option` to `"9827"` or `"11968"` in the training config and run the same training command. These options read prepared CSVs in `data/data_for_prep_model/` and print scores on the same 2,062 test listings.
