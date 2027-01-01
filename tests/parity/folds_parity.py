# scikit-learn's side of the tests in src/models/folds.rs, on tree::tests::table().
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LinearRegression, LogisticRegression
def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})
t = table(); x = t[["a", "b", "c"]]
kf = KFold(5, shuffle=True, random_state=42)
print("kfold first test rows", [f[1][:6].tolist() for f in kf.split(x)])
skf = StratifiedKFold(5, shuffle=True, random_state=7)
print("skf first test rows", [f[1][:6].tolist() for f in skf.split(x, t["class"])])
oof = cross_val_predict(LinearRegression(), x, t["y"], cv=kf)
print("linear oof", oof[:4].tolist(), "sum", repr(oof.sum()))
p = cross_val_predict(LogisticRegression(solver="newton-cholesky"), x, t["class"], cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")
print("logistic proba row0", p[0].tolist(), "sum col0", repr(p[:, 0].sum()))
from sklearn.linear_model import RidgeCV
for fi in (True, False):
    m = RidgeCV(alphas=[0.01, 1, 100, 1e4, 1e6], fit_intercept=fi).fit(x, t["y"])
    print("ridgecv", fi, m.alpha_, repr(m.best_score_), m.coef_.tolist(), repr(m.intercept_))
