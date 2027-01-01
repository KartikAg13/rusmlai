"""The XGBoost values that the tests of src/models/xgboost.rs reproduce.

python3 tests/parity/xgboost_parity.py
`table()` is the 400-row table of tests/parity/tree_parity.py; every feature has
at most 101 distinct values, so XGBoost's buckets hold one value each, like rusmlai's.
"""
import json, warnings
import numpy as np, pandas as pd, xgboost as xgb
warnings.filterwarnings("ignore")

def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})

t = table(); x = t[["a", "b", "c"]]
t["pos"] = t["y"] - t["y"].min() + 1.0
t["hit"] = (t["class"] == 1).astype(int)
R = xgb.XGBRegressor; C = xgb.XGBClassifier
cases = [
    ("default", R(n_estimators=5), "y"),
    ("shallow", R(n_estimators=5, max_depth=3, reg_lambda=0.0, min_child_weight=0.0), "y"),
    ("absolute", R(n_estimators=5, objective="reg:absoluteerror"), "y"),
    ("quantile", R(n_estimators=5, objective="reg:quantileerror", quantile_alpha=0.8), "y"),
    ("pseudohuber", R(n_estimators=5, objective="reg:pseudohubererror", huber_slope=2.0), "y"),
    ("poisson", R(n_estimators=5, objective="count:poisson"), "pos"),
    ("gamma", R(n_estimators=5, objective="reg:gamma"), "pos"),
    ("tweedie", R(n_estimators=5, objective="reg:tweedie"), "pos"),
    ("penalties", R(n_estimators=5, gamma=50.0, reg_alpha=5.0, max_delta_step=1.0), "y"),
    ("lossguide", R(n_estimators=5, grow_policy="lossguide", max_leaves=8, max_depth=0), "y"),
    ("base_score", R(n_estimators=5, base_score=10.0), "y"),
    ("binary", C(n_estimators=5), "hit"),
    ("scale_pos_weight", C(n_estimators=5, scale_pos_weight=3.0), "hit"),
    ("classes", C(n_estimators=5), "class"),
    ("rate_drop", R(n_estimators=12, rate_drop=0.3, random_state=7), "y"),
    ("skip one weighted forest", R(n_estimators=12, rate_drop=0.1, skip_drop=0.3, one_drop=1, sample_type="weighted", normalize_type="forest"), "y"),
    ("one_drop", R(n_estimators=12, one_drop=1, objective="reg:gamma"), "pos"),
    ("dart binary", C(n_estimators=12, rate_drop=0.4, sample_type="weighted"), "hit"),
    ("dart classes", C(n_estimators=8, rate_drop=0.2, one_drop=1), "class"),
]
for name, m, target in cases:
    m.fit(x, t[target])
    out = m.predict_proba(x)[:, -1] if isinstance(m, C) and target == "hit" else (m.predict_proba(x).ravel() if isinstance(m, C) else m.predict(x))
    base = json.loads(m.get_booster().save_config())["learner"]["learner_model_param"]["base_score"]
    leaves = sum(d.count("leaf=") for d in m.get_booster().get_dump())
    print(f'("{name}", {leaves}, {float(np.mean(out))!r}, [{", ".join(repr(float(v)) for v in out[:4])}]),  # base {base}')
