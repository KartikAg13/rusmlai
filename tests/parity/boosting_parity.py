"""The scikit-learn values that the tests of boosting.rs, adaboost.rs, search.rs and the leaf-wise
and class-weight tests of tree.rs must reproduce.

python3 tests/parity/boosting_parity.py
`table()` is the 400-row table of tests/parity/tree_parity.py. A value is a fair
reference only when it is the same for every random_state (scikit-learn breaks ties at random).
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")


def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float)
    b = (i * 53 % 17).astype(float)
    c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})


t = table()
x = t[["a", "b", "c"]]


def nodes(tree):
    """(rows, feature, threshold) of every node, sorted: the same for any node order."""
    t_ = tree.tree_
    return sorted((int(n), int(f) if f >= 0 else -1, float(v) if f >= 0 else 0.0) for n, f, v in zip(t_.n_node_samples, t_.feature, t_.threshold))


def same(make, y):
    first = nodes(make(0).fit(x, y))
    return all(nodes(make(s).fit(x, y)) == first for s in range(1, 20))


for name, make, y in [
    ("leaf-wise classifier, 8 leaves", lambda s: DecisionTreeClassifier(max_leaf_nodes=8, random_state=s), t["class"]),
    ("leaf-wise regressor, 10 leaves", lambda s: DecisionTreeRegressor(max_leaf_nodes=10, random_state=s), t["y"]),
    ("balanced classifier, depth 3", lambda s: DecisionTreeClassifier(class_weight="balanced", max_depth=3, random_state=s), t["class"]),
    ("weighted classifier, depth 3", lambda s: DecisionTreeClassifier(class_weight={0: 1.0, 1: 3.0, 2: 0.5}, max_depth=3, random_state=s), t["class"]),
]:
    m = make(0).fit(x, y)
    print(f"== {name}: same for 20 seeds {same(make, y)}, score {m.score(x, y)!r}, leaves {m.get_n_leaves()}")
    print("nodes", nodes(m))
    if "classifier" in name and "leaf-wise" not in name:
        t_ = m.tree_
        print("feature", [int(f) if f >= 0 else -1 for f in t_.feature])
        print("threshold", [float(v) if f >= 0 else 0.0 for v, f in zip(t_.threshold, t_.feature)])
        print("root weights", (t_.value[0, 0] * t_.weighted_n_node_samples[0]).tolist())
        print("proba row 0", m.predict_proba(x[:1]).tolist())

print("== boosting")
binary = (t["class"] == 1).astype(int)
for name, m, y in [
    ("regressor 20 rounds leaf 5", HistGradientBoostingRegressor(max_iter=20, min_samples_leaf=5, early_stopping=False), t["y"]),
    ("regressor depth 3 no leaf limit l2 1", HistGradientBoostingRegressor(max_iter=15, min_samples_leaf=5, max_depth=3, max_leaf_nodes=None, l2_regularization=1.0, learning_rate=0.3, early_stopping=False), t["y"]),
    ("binary 20 rounds leaf 5", HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=5, early_stopping=False), binary),
    ("classes 10 rounds leaf 5", HistGradientBoostingClassifier(max_iter=10, min_samples_leaf=5, early_stopping=False), t["class"]),
]:
    m.fit(x, y)
    out = m.predict(x[:4]).tolist() if "regressor" in name else m.predict_proba(x[:2]).tolist()
    leaves = [p.get_n_leaf_nodes() for it in m._predictors for p in it]
    print(f"{name}: score {m.score(x, y)!r} n_iter {m.n_iter_} leaves {sum(leaves)} baseline {np.ravel(m._baseline_prediction).tolist()}")
    print("  first", out)

print("== adaboost")
for name, y in [("classes", t["class"]), ("binary", binary)]:
    fits = [AdaBoostClassifier(n_estimators=10, random_state=s).fit(x, y) for s in range(10)]
    m = fits[0]
    stable = all(np.allclose(f.estimator_weights_, m.estimator_weights_) for f in fits)
    print(f"{name}: same for 10 seeds {stable}, score {m.score(x, y)!r}, estimators {len(m.estimators_)}")
    print("  weights", m.estimator_weights_.tolist())
    print("  errors", m.estimator_errors_.tolist())
    print("  proba row 0", m.predict_proba(x[:1]).tolist())
m = AdaBoostClassifier(n_estimators=5, learning_rate=0.5, estimator=DecisionTreeClassifier(max_depth=2), random_state=0).fit(x, t["class"])
print("depth 2, rate 0.5: score", repr(m.score(x, t["class"])), "weights", m.estimator_weights_.tolist())

print("== search")
grid = {"max_depth": [2, 3, 5], "min_samples_leaf": [1, 10]}
searches = [GridSearchCV(DecisionTreeClassifier(random_state=s), grid, cv=5).fit(x, t["class"]) for s in range(10)]
s0 = searches[0]
print("classifier same for 10 seeds", all(np.allclose(s.cv_results_["mean_test_score"], s0.cv_results_["mean_test_score"]) for s in searches))
print("params", s0.cv_results_["params"])
print("mean", s0.cv_results_["mean_test_score"].tolist())
print("std", s0.cv_results_["std_test_score"].tolist())
print("rank", s0.cv_results_["rank_test_score"].tolist())
print("split0", s0.cv_results_["split0_test_score"].tolist())
print("best", s0.best_params_, repr(s0.best_score_), "refit score", repr(s0.score(x, t["class"])))
print("cross_val_score classifier depth 3", cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), x, t["class"], cv=5).tolist())
print("cross_val_score regressor depth 3 cv 4", cross_val_score(DecisionTreeRegressor(max_depth=3, random_state=0), x, t["y"], cv=4).tolist())
s1 = GridSearchCV(ElasticNet(), {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.8]}, cv=5).fit(x, t["y"])
print("elastic net mean", s1.cv_results_["mean_test_score"].tolist())
print("elastic net rank", s1.cv_results_["rank_test_score"].tolist(), "best", s1.best_params_, repr(s1.best_score_))
s2 = GridSearchCV(ElasticNet(), {"alpha": [0.01, 1.0]}, cv=3, scoring="neg_root_mean_squared_error").fit(x, t["y"])
print("elastic net rmse cv 3", s2.cv_results_["mean_test_score"].tolist(), s2.best_params_)
s3 = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 4]}, cv=3, scoring="neg_log_loss").fit(x, t["class"])
print("classifier neg_log_loss cv 3", s3.cv_results_["mean_test_score"].tolist(), s3.best_params_)
