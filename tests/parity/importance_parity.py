"""scikit-learn's permutation_importance for the test of src/models/importance.rs."""
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
i = np.arange(300)
X = pd.DataFrame({"a": (i * 7) % 11, "b": (i * 5) % 13, "c": (i * 3) % 17}, dtype=float)
y = 2 * X["a"] - X["b"] + i % 4
m = LinearRegression().fit(X, y)
for kw in ({"scoring": "r2"}, {"scoring": "neg_mean_absolute_error", "n_repeats": 3, "random_state": 7}, {"max_samples": 0.4}, {"max_samples": 2, "n_repeats": 2}, {"max_samples": 299, "n_repeats": 2}):
    kw = {"random_state": 42, **kw}
    r = permutation_importance(m, X, y, **kw)
    print(kw, r.importances_mean.tolist(), r.importances_std.tolist(), r.importances[:, -1].tolist())
c = np.where(y > 6, "hi", "lo")
p = make_pipeline(StandardScaler(), LogisticRegression(tol=1e-10)).fit(X, c)
r = permutation_importance(p, X, c, scoring="roc_auc", n_repeats=4, random_state=42)
print(r.importances_mean.tolist(), r.importances_std.tolist())
