"""scikit-learn's folds for the tests of src/models/folds.rs, and validation_curve's scores for search.rs."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RepeatedKFold, ShuffleSplit, TimeSeriesSplit, cross_val_score, validation_curve
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression

M = (1 << 64) - 1
def digest(folds):
    h = 0
    for a, b in folds:
        for side in (a, b):
            for v in [len(side), *map(int, side)]:
                h = (h * 1000003 + v + 1) & M
    return h

n = 57
i = np.arange(n)
X = i.reshape(-1, 1)
g = i * i * 7 % 23                       # 12 groups of uneven, tied sizes, numbers past 10
text = np.array([f"g{v}" for v in g])
print("groups", len(np.unique(g)), np.unique(g, return_counts=True)[1])
cases = {}
for k in (2, 5, 12):
    cases[f"GroupKFold {k}"] = GroupKFold(k).split(X, groups=g)
    cases[f"GroupKFold {k} text"] = GroupKFold(k).split(X, groups=text)
    for seed in (0, 42):
        cases[f"GroupKFold {k} shuffle {seed}"] = GroupKFold(k, shuffle=True, random_state=seed).split(X, groups=g)
for a, b in ((None, None), (0.25, None), (None, 0.7), (0.2, 0.5), (7, None), (None, 30), (7, 0.5), (0.3, 0.7), (1, 1)):
    cases[f"ShuffleSplit {a} {b}"] = ShuffleSplit(4, test_size=a, train_size=b, random_state=42).split(X)
for kw in ({}, {"n_splits": 3}, {"max_train_size": 10}, {"test_size": 4, "gap": 3}, {"n_splits": 2, "test_size": 25, "max_train_size": 3, "gap": 2}):
    cases[f"TimeSeriesSplit {kw}"] = TimeSeriesSplit(**kw).split(X)
for k, r, s in ((5, 10, 42), (2, 3, 0), (57, 2, 7)):
    cases[f"RepeatedKFold {k} {r} {s}"] = RepeatedKFold(n_splits=k, n_repeats=r, random_state=s).split(X)
for name, folds in cases.items():
    print(f"{digest(list(folds)):>20}  {name}")

x = np.arange(60.0)
a, b = (x * 7) % 11, (x * 5) % 13
y = 2 * a - b + (x % 4)
cls = np.where(y > 6, "hi", "lo")
D = pd.DataFrame({"a": a, "b": b})
for cv in (5, ShuffleSplit(3, test_size=0.25, random_state=42), TimeSeriesSplit(3)):
    t, s = validation_curve(LinearRegression(), D, y, param_name="fit_intercept", param_range=[True, False], cv=cv, scoring="r2")
    print("LinearRegression", t.tolist(), s.tolist())
grp = i = np.arange(60) * np.arange(60) % 9
print(np.unique(grp, return_counts=True))
print("group scores", cross_val_score(LinearRegression(), D, y, cv=GroupKFold(3), groups=grp, scoring="r2").tolist())
t, s = validation_curve(DecisionTreeClassifier(random_state=42), D, cls, param_name="max_depth", param_range=[1, 2, 5], cv=RepeatedKFold(n_splits=3, n_repeats=2, random_state=42), scoring="accuracy")
print(t.tolist(), s.tolist())
