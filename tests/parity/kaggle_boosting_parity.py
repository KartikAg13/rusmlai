"""scikit-learn's side of `boosting_and_search_score_like_scikit_learn_on_the_kaggle_files`.

python3 tests/parity/kaggle_boosting_parity.py
The fixed split of tests/kaggle.rs (first 504,000 rows train, last 126,000 test). Three seeds
where scikit-learn draws something: the rows held out for early stopping, or the 200,000 rows its
quantile buckets come from.
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, log_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
TEXT = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"]

df = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
xt, yt, xv, yv = train.drop(columns="Heart Disease"), train["Heart Disease"], test.drop(columns="Heart Disease"), test["Heart Disease"]
for name, kw in [("100 rounds", dict(early_stopping=False)), ("early stopping", dict())]:
    for seed in range(3):
        m = HistGradientBoostingClassifier(random_state=seed, **kw).fit(xt, yt)
        print(f"s6e2 boosting {name} seed {seed}: n_iter {m.n_iter_} test accuracy {accuracy_score(yv, m.predict(xv)):.6f} log_loss {log_loss(yv, m.predict_proba(xv)):.6f}")
        if name == "100 rounds":
            break  # nothing is drawn: 13 features of at most 150 values, no rows held out
m = AdaBoostClassifier(n_estimators=50, random_state=0).fit(xt, yt)
print(f"s6e2 adaboost 50 stumps: test accuracy {accuracy_score(yv, m.predict(xv)):.6f} log_loss {log_loss(yv, m.predict_proba(xv)):.6f} first weights {np.round(m.estimator_weights_[:3], 6).tolist()}")
t = time.perf_counter()
s = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [4, 8, 12], "min_samples_leaf": [1, 50]}, cv=5).fit(xt, yt)
print(f"s6e2 search 6 trees x 5 folds ({time.perf_counter() - t:.1f} s): mean {np.round(s.cv_results_['mean_test_score'], 6).tolist()} rank {s.cv_results_['rank_test_score'].tolist()} best {s.best_params_} test accuracy {accuracy_score(yv, s.predict(xv)):.6f}")

df = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
enc = OrdinalEncoder().fit(train[TEXT])
def prep(part):
    out = part.drop(columns="exam_score").copy()
    out[TEXT] = enc.transform(part[TEXT])
    return out
xt, yt, xv, yv = prep(train), train["exam_score"], prep(test), test["exam_score"]
for name, kw in [("100 rounds", dict(early_stopping=False)), ("early stopping", dict())]:
    for seed in range(3):
        m = HistGradientBoostingRegressor(random_state=seed, **kw).fit(xt, yt)
        p = m.predict(xv)
        print(f"s6e1 boosting {name} seed {seed}: n_iter {m.n_iter_} test r2 {r2_score(yv, p):.6f} rmse {root_mean_squared_error(yv, p):.6f}")
