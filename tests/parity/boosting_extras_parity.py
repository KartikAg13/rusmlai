"""The scikit-learn values that the tests of boosting.rs reproduce for the losses, categorical
features, class weights and row weights added on 2026-11-17 (evening).

python3 tests/parity/boosting_extras_parity.py
`table()` is the 400-row table of parity.py, plus `cat`, a text feature of 7 categories with
nulls, and `pos`, a target above 0 for the Poisson and gamma losses.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

warnings.filterwarnings("ignore")


def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float)
    b = (i * 53 % 17).astype(float)
    c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    names = np.array(["red", "green", "blue", "cyan", "gold", "pink", "teal"])
    cat = names[i * 19 % 7]
    effect = pd.Series(cat).map({"red": 0, "green": 9, "blue": -7, "cyan": 15, "gold": 4, "pink": -12, "teal": 22}).to_numpy()
    cat = np.where(i % 23 == 0, None, cat)
    return pd.DataFrame({
        "a": a, "b": b, "c": c, "cat": cat,
        "class": (score // 40).astype(int) % 3,
        "y": score / 4,
        "y2": (score + effect) / 4,
        "pos": (score - score.min()) / 10 + 1,
    })


t = table()
x = t[["a", "b", "c"]]
first = x[:4]
for name, model, y in [
    ("absolute_error", HistGradientBoostingRegressor(loss="absolute_error", max_iter=20, min_samples_leaf=5), t["y"]),
    ("quantile 0.8", HistGradientBoostingRegressor(loss="quantile", quantile=0.8, max_iter=20, min_samples_leaf=5), t["y"]),
    ("poisson", HistGradientBoostingRegressor(loss="poisson", max_iter=20, min_samples_leaf=5), t["pos"]),
    ("gamma", HistGradientBoostingRegressor(loss="gamma", max_iter=20, min_samples_leaf=5), t["pos"]),
]:
    model.fit(x, y)
    leaves = sum(p[0].get_n_leaf_nodes() for p in model._predictors)
    print(f"== {name}: baseline {model._baseline_prediction.ravel().tolist()} leaves {leaves} score {model.score(x, y)!r}")
    print("first", model.predict(first).tolist())

# A text feature as categories: pandas' category dtype, scikit-learn's default "from_dtype".
xc = t[["a", "b", "c", "cat"]].copy()
xc["cat"] = xc["cat"].astype("category")
print("categories", list(xc["cat"].cat.categories))
for name, model, y in [
    ("categorical regressor", HistGradientBoostingRegressor(max_iter=20, min_samples_leaf=5), t["y2"]),
    ("categorical regressor, no limit, depth 3", HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=5, max_leaf_nodes=None, max_depth=3), t["y2"]),
]:
    model.fit(xc, y)
    leaves = sum(p[0].get_n_leaf_nodes() for p in model._predictors)
    root = model._predictors[0][0].nodes[0]
    print(f"== {name}: leaves {leaves} score {model.score(xc, y)!r} root feature {root['feature_idx']} categorical {root['is_categorical']}")
    print("first", model.predict(xc[:4]).tolist())
    unseen = xc[:4].copy()
    unseen["cat"] = pd.Categorical(["violet", None, "red", "teal"], categories=list(xc["cat"].cat.categories) + ["violet"])
    print("unseen and missing", model.predict(unseen).tolist())

binary = (t["class"] == 1).astype(int)
for name, model in [
    ("balanced", HistGradientBoostingClassifier(class_weight="balanced", max_iter=20, min_samples_leaf=5)),
    ("weights 1:4", HistGradientBoostingClassifier(class_weight={0: 1.0, 1: 4.0}, max_iter=20, min_samples_leaf=5)),
]:
    model.fit(x, binary)
    print(f"== {name}: baseline {model._baseline_prediction.ravel().tolist()} score {model.score(x, binary)!r}")
    print("proba row 0..3", model.predict_proba(first)[:, 1].tolist())

w = (np.arange(400) * 7 % 4).astype(float)
model = HistGradientBoostingRegressor(max_iter=20, min_samples_leaf=5).fit(x, t["y"], sample_weight=w)
leaves = sum(p[0].get_n_leaf_nodes() for p in model._predictors)
print(f"== row weights 0 to 3: baseline {model._baseline_prediction.ravel().tolist()} leaves {leaves}")
print("first", model.predict(first).tolist())
