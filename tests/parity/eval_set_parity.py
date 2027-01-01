"""The XGBoost, LightGBM and scikit-learn values that the eval-set tests reproduce.

python3 tests/parity/eval_set_parity.py
table() is xgb-parity.py's 400-row table: train on rows 0-299, watch rows 300-399.
"""
import warnings
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
warnings.filterwarnings("ignore")

def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})

t = table()
t["hit"] = (t["class"] == 1).astype(int)
tr, ev = t.iloc[:300], t.iloc[300:]
X = ["a", "b", "c"]

def show(name, n_iter, out):
    out = np.asarray(out, dtype=float)
    print(f'("{name}", {n_iter}, {out.mean()!r}, [{", ".join(repr(float(v)) for v in out[:4])}]),')

for name, m, target in [
    ("xgb_reg", xgb.XGBRegressor(n_estimators=200, learning_rate=0.3, early_stopping_rounds=5), "y"),
    ("xgb_bin", xgb.XGBClassifier(n_estimators=200, learning_rate=0.3, early_stopping_rounds=5), "hit"),
    ("xgb_multi", xgb.XGBClassifier(n_estimators=200, learning_rate=0.3, early_stopping_rounds=5), "class"),
]:
    m.fit(tr[X], tr[target], eval_set=[(ev[X], ev[target])], verbose=False)
    out = m.predict(ev[X]) if target == "y" else (m.predict_proba(ev[X])[:, 1] if target == "hit" else m.predict_proba(ev[X]).ravel())
    show(name, m.best_iteration + 1, out)

for name, m, target in [
    ("lgbm_reg", lgb.LGBMRegressor(n_estimators=200, learning_rate=0.3, verbose=-1), "y"),
    ("lgbm_bin", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.3, verbose=-1), "hit"),
    ("lgbm_multi", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.3, verbose=-1), "class"),
]:
    m.fit(tr[X], tr[target], eval_set=[(ev[X], ev[target])], callbacks=[lgb.early_stopping(5, verbose=False)])
    out = m.predict(ev[X]) if target == "y" else (m.predict_proba(ev[X])[:, 1] if target == "hit" else m.predict_proba(ev[X]).ravel())
    show(name, m.best_iteration_, out)

for name, m, target in [
    ("hgb_reg", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.3, early_stopping=True, n_iter_no_change=5, random_state=42), "y"),
    ("hgb_multi", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.3, early_stopping=True, n_iter_no_change=5, random_state=42), "class"),
]:
    m.fit(tr[X], tr[target], X_val=ev[X], y_val=ev[target])
    out = m.predict(ev[X]) if target == "y" else m.predict_proba(ev[X]).ravel()
    show(name, m.n_iter_, out)
