"""imbalanced-learn's samplers for the tests of src/preprocess/sampler.rs."""
import numpy as np, pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
M = (1 << 64) - 1
def digest(v):
    h = 0
    for x in v:
        h = (h * 1000003 + int(x) + 1) & M
    return h
i = np.arange(200)
X = i.reshape(-1, 1).astype(float)
r = i * i % 40
three = np.where(r < 1, "c", np.where(r < 9, "a", "b"))      # uneven
tied = np.array(["p", "q", "r", "r", "s", "s"])[i % 6]         # p and q tie for the least, r and s for the most
two = np.where(r < 4, 1, 0)
for n, y in (("three", three), ("tied", tied), ("two", two)):
    print(n, np.unique(y, return_counts=True))
def show(name, s, y):
    s.fit_resample(X, y)
    print(f"{name:60} {len(s.sample_indices_):5} {digest(s.sample_indices_)}")
for n, y in (("three", three), ("tied", tied), ("two", two)):
    for st in ("auto", "minority", "not minority", "all"):
        show(f"over {n} {st}", RandomOverSampler(sampling_strategy=st, random_state=42), y)
    for st in ("auto", "majority", "not majority", "all"):
        show(f"under {n} {st}", RandomUnderSampler(sampling_strategy=st, random_state=42), y)
    show(f"under {n} replacement 7", RandomUnderSampler(replacement=True, random_state=7), y)
for ratio in (0.5, 1.0): show(f"over two {ratio}", RandomOverSampler(sampling_strategy=ratio, random_state=42), two)
for ratio in (0.4, 1.0): show(f"under two {ratio}", RandomUnderSampler(sampling_strategy=ratio, random_state=42), two)
c = dict(zip(*np.unique(three, return_counts=True)))
show("over three rows", RandomOverSampler(sampling_strategy={"c": 50, "a": int(c["a"])}, random_state=0), three)
show("under three rows", RandomUnderSampler(sampling_strategy={"b": 60, "a": 20}, random_state=0), three)
D = pd.DataFrame({"a": (i * 7) % 11, "b": (i * 5) % 13}, dtype=float)
t = np.where((D["a"] + D["b"] + i % 5) > 19, "yes", "no")
print(np.unique(t, return_counts=True))
for name, s in (("over", RandomOverSampler(random_state=42)), ("under", RandomUnderSampler(random_state=42))):
    p = Pipeline([("prep", StandardScaler()), ("s", s), ("m", LogisticRegression(tol=1e-10, solver="newton-cholesky"))])
    print(name, cross_val_score(p, D, t, cv=4, scoring="neg_log_loss").tolist(), p.fit(D, t)["m"].coef_.tolist(), p.score(D, t))
