"""The scikit-learn values that the tests and doc examples of src/models/tree.rs must reproduce.

python3 tests/parity/tree_parity.py
Each tree is fitted with 20 values of random_state: scikit-learn breaks ties between equally
good splits at random, rusmlai takes the first, so only a tree that is the same for every seed
is a fair reference.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def show(name, make, x, y):
    trees = [make(seed).fit(x, y) for seed in range(20)]
    t = trees[0].tree_
    same = all(
        np.array_equal(m.tree_.feature, t.feature) and np.allclose(m.tree_.threshold, t.threshold)
        for m in trees
    )
    print(f"== {name}: nodes {t.node_count}, depth {t.max_depth}, leaves {t.n_leaves}, same for 20 seeds: {same}")
    print("feature  ", [int(f) if f >= 0 else -1 for f in t.feature])
    print("threshold", [float(v) if f >= 0 else 0.0 for v, f in zip(t.threshold, t.feature)])
    print("right    ", [int(r) if r >= 0 else 0 for r in t.children_right])
    print("missing_left", [int(m) for m in t.missing_go_to_left])
    print("samples  ", t.n_node_samples.tolist())
    if hasattr(trees[0], "classes_"):
        print("value    ", (t.value[:, 0, :] * t.n_node_samples[:, None]).round().astype(int).tolist())
    else:
        print("value    ", t.value[:, 0, 0].tolist())
    print("importances", trees[0].feature_importances_.tolist())
    print("score", trees[0].score(x, y))
    return trees[0]


# The doc example of DecisionTreeClassifier.
doc = pd.DataFrame({
    "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    "sleep": [8.0, 4.0, 7.0, 5.0, 4.5, 8.0, 6.0, 7.5, 5.0, 6.5],
    "passed": ["no", "no", "no", "yes", "no", "yes", "no", "yes", "yes", "yes"],
})
m = show("doc classifier", lambda s: DecisionTreeClassifier(random_state=s), doc[["hours", "sleep"]], doc["passed"])
print("proba", m.predict_proba(doc[["hours", "sleep"]])[:3].tolist())
m = show("doc classifier depth 1", lambda s: DecisionTreeClassifier(max_depth=1, random_state=s), doc[["hours", "sleep"]], doc["passed"])
print("proba", m.predict_proba(doc[["hours", "sleep"]])[[0, 9]].tolist())

# The doc example of DecisionTreeRegressor.
reg = pd.DataFrame({
    "area": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    "rooms": [1, 2, 2, 3, 3, 3, 4, 4],
    "price": [150.0, 180.0, 200.0, 260.0, 270.0, 310.0, 400.0, 420.0],
})
m = show("doc regressor", lambda s: DecisionTreeRegressor(random_state=s), reg[["area", "rooms"]], reg["price"])
m = show("doc regressor depth 2", lambda s: DecisionTreeRegressor(max_depth=2, random_state=s), reg[["area", "rooms"]], reg["price"])
print("predict", m.predict(reg[["area", "rooms"]]).tolist())


def table(n=400):
    """The same rows as `table()` in the tests: whole-number formulas, no random numbers."""
    i = np.arange(n)
    a = (i * 37 % 101).astype(float)
    b = (i * 53 % 17).astype(float)
    c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})


t = table()
x = t[["a", "b", "c"]]
for name, kw in [
    ("gini depth 3", dict(max_depth=3)),
    ("entropy depth 3", dict(criterion="entropy", max_depth=3)),
    ("gini leaf 20", dict(min_samples_leaf=20)),
    ("gini split 150", dict(min_samples_split=150)),
    ("gini decrease 0.02", dict(min_impurity_decrease=0.02)),
    ("gini full", dict()),
]:
    show("table " + name, lambda s: DecisionTreeClassifier(random_state=s, **kw), x, t["class"])
for name, kw in [
    ("mse depth 3", dict(max_depth=3)),
    ("mse leaf 25", dict(min_samples_leaf=25)),
    ("mse decrease 2", dict(min_impurity_decrease=2.0)),
    ("mse full", dict()),
]:
    show("table " + name, lambda s: DecisionTreeRegressor(random_state=s, **kw), x, t["y"])

# Missing values: every third `a` and every fifth `b` is missing.
miss = x.copy()
miss.loc[miss.index % 3 == 0, "a"] = np.nan
miss.loc[miss.index % 5 == 0, "b"] = np.nan
m = show("missing gini depth 3", lambda s: DecisionTreeClassifier(max_depth=3, random_state=s), miss, t["class"])
print("proba of [nan, nan, 0]", m.predict_proba(pd.DataFrame({"a": [np.nan], "b": [np.nan], "c": [0.0]})).tolist())
m = show("missing mse depth 3", lambda s: DecisionTreeRegressor(max_depth=3, random_state=s), miss, t["y"])
