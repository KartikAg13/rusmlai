"""The LightGBM values that the tests of src/models/lightgbm.rs reproduce.

python3 tests/parity/lightgbm_parity.py
`table()` is the 400-row table of tests/parity/tree_parity.py; every feature has
at most 101 distinct values, each in 3 rows or more, so LightGBM's buckets hold one value each.
"""
import warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")

def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})

t = table(); x = t[["a", "b", "c"]]
t["pos"] = t["y"] - t["y"].min() + 1.0
t["hit"] = (t["class"] == 1).astype(int)
R = lambda **kw: lgb.LGBMRegressor(n_estimators=5, verbose=-1, **kw)
C = lambda **kw: lgb.LGBMClassifier(n_estimators=5, verbose=-1, **kw)
cases = [
    ("default", R(), "y"),
    ("small leaves", R(num_leaves=8, min_child_samples=5, max_depth=3), "y"),
    ("l1", R(objective="regression_l1"), "y"),
    ("huber", R(objective="huber", alpha=2.0), "y"),
    ("fair", R(objective="fair", fair_c=2.0), "y"),
    ("quantile", R(objective="quantile", alpha=0.8), "y"),
    ("mape", R(objective="mape"), "pos"),
    ("poisson", R(objective="poisson"), "pos"),
    ("gamma", R(objective="gamma"), "pos"),
    ("tweedie", R(objective="tweedie"), "pos"),
    ("penalties", R(reg_alpha=5.0, reg_lambda=3.0, min_split_gain=2.0, max_delta_step=1.0), "y"),
    ("no average", R(boost_from_average=False), "y"),
    ("binary", C(), "hit"),
    ("unbalance", C(is_unbalance=True), "hit"),
    ("scale_pos_weight", C(scale_pos_weight=3.0), "hit"),
    ("classes", C(), "class"),
]
R = lambda T, **kw: lgb.LGBMRegressor(n_estimators=T, n_jobs=1, verbose=-1, **kw)
C = lambda T, **kw: lgb.LGBMClassifier(n_estimators=T, n_jobs=1, verbose=-1, **kw)
cases += [
    ("dart", R(20, boosting_type="dart", drop_rate=0.3), "y"),
    ("dart l1", R(6, boosting_type="dart", skip_drop=0.0, max_drop=3, objective="regression_l1", random_state=7), "y"),
    ("dart uniform", R(20, boosting_type="dart", drop_rate=0.3, uniform_drop=True, boost_from_average=False, random_state=0), "y"),
    ("dart as xgboost", R(20, boosting_type="dart", drop_rate=0.3, xgboost_dart_mode=True), "y"),
    ("goss", R(12, data_sample_strategy="goss", learning_rate=0.5), "y"),
    ("goss gamma", R(12, boosting_type="goss", top_rate=0.3, other_rate=0.3, learning_rate=0.5, objective="gamma", random_state=42), "pos"),
    ("dart goss", R(12, boosting_type="dart", data_sample_strategy="goss", learning_rate=0.5, drop_rate=0.5), "y"),
    ("dart binary", C(20, boosting_type="dart", drop_rate=0.3), "hit"),
    ("dart classes", C(8, boosting_type="dart", drop_rate=0.5, skip_drop=0.2), "class"),
    ("goss binary", C(12, data_sample_strategy="goss", learning_rate=0.5), "hit"),
    ("goss classes", C(8, data_sample_strategy="goss", learning_rate=0.5, random_state=3), "class"),
]
for name, m, target in cases:
    m.fit(x, t[target])
    if isinstance(m, lgb.LGBMClassifier):
        out = m.predict_proba(x)[:, 1] if target == "hit" else m.predict_proba(x).ravel()
    else:
        out = m.predict(x)
    leaves = sum(tr["num_leaves"] for tr in m.booster_.dump_model()["tree_info"])
    print(f'("{name}", ({leaves}, {float(np.mean(out))!r}, [{", ".join(repr(float(v)) for v in out[:4])}])),')

# 3,000 rows: GOSS has one generator per 1,024 rows, and 400 rows only ever use the first.
big = table(3000); big["hit"] = (big["class"] == 1).astype(int)
for name, m, target in [
    ("goss, 3,000 rows", R(12, data_sample_strategy="goss", learning_rate=0.5), "y"),
    ("goss binary, 3,000 rows", C(12, data_sample_strategy="goss", learning_rate=0.5, random_state=5), "hit"),
]:
    m.fit(big[["a", "b", "c"]], big[target])
    out = m.predict(big[["a", "b", "c"]]) if target == "y" else m.predict_proba(big[["a", "b", "c"]])[:, 1]
    leaves = sum(tr["num_leaves"] for tr in m.booster_.dump_model()["tree_info"])
    print(f'("{name}", ({leaves}, {float(np.mean(out))!r}, [{", ".join(repr(float(v)) for v in out[:4])}])),')
