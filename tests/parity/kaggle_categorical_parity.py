"""scikit-learn's boosting with S6E1's text columns as categories, on the fixed split of
tests/kaggle.rs (first 504,000 rows train, last 126,000 test), for
boosting_adaboost_and_search_score_like_scikit_learn_on_the_kaggle_files.

python3 tests/parity/kaggle_categorical_parity.py
Above 200,000 rows scikit-learn's buckets come from a sample drawn by random_state, so three
seeds show its range.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error

warnings.filterwarnings("ignore")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
text = list(df.select_dtypes(exclude="number").columns)
df[text] = df[text].astype("category")
train, test = df.iloc[:504_000], df.iloc[504_000:]
x, y = train.drop(columns="exam_score"), train["exam_score"]
xt, yt = test.drop(columns="exam_score"), test["exam_score"]
for seed in range(3):
    m = HistGradientBoostingRegressor(early_stopping=False, random_state=seed).fit(x, y)
    p = m.predict(xt)
    print(f"s6e1 boosting categorical 100 rounds seed {seed}: test r2 {r2_score(yt, p):.6f} rmse {root_mean_squared_error(yt, p):.6f} categorical {m.is_categorical_.tolist()}")
