"""scikit-learn's GaussianNB and CategoricalNB for the tests of src/models/bayes.rs."""
import numpy as np, pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.model_selection import cross_val_score
np.set_printoptions(precision=17)
i = np.arange(120)
X = pd.DataFrame({"a": (i * 7) % 11 + (i % 3) * 2.5, "b": 1000 + ((i * 5) % 13) * 0.25, "c": ((i * 3) % 17) ** 2}, dtype=float)
y = np.array(["x", "y", "z"])[(i * i + i // 7) % 3]
print("classes", np.unique(y, return_counts=True))
def show(m, X):
    p = m.predict_proba(X)
    print("  proba", p[:3].tolist(), "sum", (p ** 2).sum(axis=0).tolist())
for kw in ({}, {"var_smoothing": 1e-2}, {"priors": [0.2, 0.3, 0.5]}):
    m = GaussianNB(**kw).fit(X, y)
    print("GaussianNB", kw, m.epsilon_, m.class_prior_.tolist(), "\n  theta", m.theta_[1].tolist(), "\n  var", m.var_[1].tolist())
    show(m, X); print("  score", m.score(X, y))
print(cross_val_score(GaussianNB(), X, y, cv=4, scoring="neg_log_loss").tolist())
C = pd.DataFrame({"a": (i * 7) % 5, "b": (i * i) % 7, "c": (i % 4 == 0).astype(int)})
print([np.unique(C[c]).tolist() for c in C])
for kw in ({}, {"alpha": 0.1}, {"fit_prior": False}, {"class_prior": [0.2, 0.3, 0.5]}, {"min_categories": 9}, {"min_categories": [5, 10, 2]}, {"alpha": 0}, {"alpha": 0, "force_alpha": False}):
    m = CategoricalNB(**kw).fit(C, y)
    print("CategoricalNB", kw, m.n_categories_.tolist(), m.class_log_prior_.tolist(), "\n  counts", m.category_count_[1][0].tolist(), "\n  log", m.feature_log_prob_[1][2].tolist())
    show(m, C); print("  score", m.score(C, y))
