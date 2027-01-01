"""LightGBM's boosting_type="rf": the values that `the_forest_matches_lightgbm` in
src/models/lightgbm.rs reproduces, for Rust to compare. python3 rf_parity.py"""
import warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")

def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    t = pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})
    t["pos"] = t["y"] - t["y"].min() + 1.0
    t["hit"] = (t["class"] == 1).astype(int)
    return t

bag = dict(boosting_type="rf", n_jobs=1, verbose=-1, subsample_freq=1)
R = lambda T, **kw: lgb.LGBMRegressor(n_estimators=T, **{**bag, **kw})
C = lambda T, **kw: lgb.LGBMClassifier(n_estimators=T, **{**bag, **kw})
small, big = table(), table(3000)
X = ["a", "b", "c"]
def show(name, m, out):
    leaves = sum(tr["num_leaves"] for tr in m.booster_.dump_model()["tree_info"])
    print(f'("{name}", ({leaves}, {float(np.mean(out))!r}, [{", ".join(repr(float(v)) for v in out[:4])}])),')
def answers(m, t, target):
    return m.predict(t[X]) if isinstance(m, lgb.LGBMRegressor) else m.predict_proba(t[X])[:, 1] if target == "hit" else m.predict_proba(t[X]).ravel()
for name, m, t, target in [
    ("rf", R(10, subsample=0.7), small, "y"),
    ("rf every third", R(10, subsample=0.4, subsample_freq=3, random_state=7), small, "y"),
    ("rf l1", R(10, subsample=0.7, objective="regression_l1"), small, "y"),
    ("rf gamma", R(10, subsample=0.7, objective="gamma", reg_lambda=1.0), small, "pos"),
    ("rf from 0", R(10, subsample=0.7, boost_from_average=False), small, "y"),
    ("rf columns", R(4, subsample_freq=0, colsample_bytree=0.99), small, "y"),
    ("rf goss", R(12, data_sample_strategy="goss", learning_rate=0.5), small, "y"),
    ("rf 3,000 rows", R(10, subsample=0.6), big, "y"),
    ("rf binary", C(3, subsample=0.7), small, "hit"),  # in the fourth tree two splits tie
    ("rf classes", C(8, subsample=0.7, random_state=3), small, "class"),
]:
    m.fit(t[X], t[target]); show(name, m, answers(m, t, target))
# Early stopping on the mean of the trees so far.
m = R(60, subsample=0.3, random_state=1).fit(small[X][:300], small["y"][:300], eval_set=[(small[X][300:], small["y"][300:])], callbacks=[lgb.early_stopping(4, verbose=False)])
print("best", m.best_iteration_, [float(v) for v in m.evals_result_["valid_0"]["l2"][:6]]); show("rf early", m, m.predict(small[X]))
