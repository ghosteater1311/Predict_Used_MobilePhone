USED PHONE ASKING PRICE PREDICTION ON CHỢ TỐT
Data snapshot: 2 December 2026

1. Run the Streamlit demo

Extract the entire archive. Open a terminal in the project root, the folder
containing main.py, README.md and requirements.txt. Use 64-bit Python 3.13.
Internet access is needed to install the packages. The project includes
trained models. No compilation, data collection or retraining is required.

Windows PowerShell
  py -3.13 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe -m pip check
  .\.venv\Scripts\python.exe -m streamlit run main.py --server.address 127.0.0.1

Linux or macOS
  python3.13 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  python -m pip check
  python -m streamlit run main.py --server.address 127.0.0.1

Open http://127.0.0.1:8501 and stop the server with Ctrl+C when done.
For later runs, repeat the last command. On Linux or macOS, activate the
environment first in each new terminal. If port 8501 is busy, append
--server.port 8502 to the launch command and open http://127.0.0.1:8502.
On macOS, if XGBoost reports missing libomp.dylib, run brew install libomp.

2. Check the demo on another laptop

Keep the default iPhone XS Max 64 GB details, select XGBoost and set the
date to 17 December 2026. Click Predict price. Expect about 2,944,879 VND.
Change only the listed price and click Predict price after each change.

  Listed price (VND)    Expected verdict
  2000000               Bargain
  3000000               Fair price
  4000000               Overpriced

Check the similar listings and the median asking price. Record the operating
system, Python version, verdicts and any errors for the handover.
The app compares the listed price with the predicted first asking price.
The gap is listed price / prediction - 1. The thresholds in data/cutoffs.json
are -20% or below for a bargain and +10% or above for an overpriced listing.
The dataset does not record the final transaction price.

3. Sample data and saved models

shared/example_phone.csv supplies the single prefilled example. data/sample.csv
contains 100 distinct input rows with the same 18 columns, sampled from
data/features.csv (10 per brand for the 10 most frequent brands after removing
duplicate feature rows, random seed 42). It excludes listing IDs, free text,
seller names and prices. Use it to try predictions. The balanced sample
does not represent brand market shares or provide a model evaluation set.
Keep data/clean.csv and data/features.csv in place for the full app.

To try the first sample, start Python in the project root using
.\.venv\Scripts\python.exe on Windows or python in the activated environment
on Linux/macOS. Enter the following lines at the Python prompt.

  import pandas as pd
  from src.end2end.predict import predict
  phones = pd.read_csv("data/sample.csv")
  print(predict(phones.iloc[0], date="2026-12-05"))
  exit()

The predictor adds months_since_launch as input 19. The app loads the models
in results/ using src/end2end/config.json. The shared/ folder has its own
standalone model copies and requirements. Use the root requirements.txt for
the full project. Load only trusted joblib files. Review the full listing
data for personal information before sharing it publicly.

4. Reproduce the team's five EDA charts

From the project root, run one of these commands.

  Windows PowerShell    .\.venv\Scripts\python.exe eda.py
  Linux/macOS           python eda.py

The script reads clean.csv, bao_cao_loai.csv, bao_cao_thieu.csv,
nhat_ky_quet_20261202.csv and labels.csv from data/. Chart 4 uses the
official T5 labels, including the repost correction. It creates data/eda_summary.json
and five PNGs in slides/charts/ covering price distribution, brands,
iPhone generations, disappearance by price gap and missing values.
A listing disappearing within 72 hours does not confirm a sale.
The exploratory price-gap chart uses a training median. The separate
results/gone72h_theo_gap_test.png uses model predictions.

5. Rebuild data and models (optional)

Use a working copy. These steps overwrite generated files. Start at the root.

Windows PowerShell
  $phonePython = (Resolve-Path .\.venv\Scripts\python.exe).Path
  Set-Location data
  & $phonePython ../src/clean/clean.py
  & $phonePython ../src/features/features.py
  & $phonePython ../src/label/label.py
  Set-Location ..

Linux/macOS with the environment active
  cd data
  python ../src/clean/clean.py
  python ../src/features/features.py
  python ../src/label/label.py
  cd ..

The cleaning script reads theo_doi_20261202.csv and sua_tay.csv. Expect
34,224 cleaned listings and feature rows. The separate 72-hour tracking
criteria yield 16,982 labels.

Use a notebook interface such as VS Code with the Jupyter extension and
select the project environment as the kernel. Follow README.md for details.
  1. src/prepare_data.ipynb creates train, val and test in data/data_release/
     with 19,914, 5,212 and 5,621 rows respectively.
  2. src/select_models.ipynb compares settings on validation data.
  3. Back up results/. With training_option set to final in
     src/end2end/config.json, run from the root:
       Windows     .\.venv\Scripts\python.exe src/end2end/train.py
       Linux/macOS python src/end2end/train.py
     This fits both models on 25,126 training and validation rows and
     overwrites results/model.joblib and results/random_forest.joblib.
     Restart Streamlit to use the new models. The shared/ copies stay unchanged.
  4. See src/final_test.ipynb for evaluation. Training alone does not refresh
     results/results.csv. Keep test data separate from model selection.

For new data collection, use a separate Google Sheet. Open Extensions >
Apps Script, paste src/crawler/crawler.gs and save. Review permissions.
Run kiemTra, caiDat and quet in order. caiDat schedules scans every 30
minutes. Keep the original snapshot for reproducibility.
