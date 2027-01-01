"""scikit-learn's trees for the parity test `trees_match_scikit_learn_on_the_kaggle_files`.

python3 tests/parity/kaggle_tree_parity.py
The split is fixed (first 504,000 rows train, last 126,000 test). S6E2's 13 features are numbers
with at most 150 distinct values, so rusmlai's buckets are exact there. S6E1 gets its text columns
as OrdinalEncoder codes; two of its features have more than 255 distinct values.
Three seeds each: scikit-learn breaks ties at random.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
TEXT = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"]


def report(name, model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    tree = model[-1] if isinstance(model, Pipeline) else model
    t = tree.tree_
    extra = ""
    if hasattr(tree, "classes_"):
        extra = f" log_loss {log_loss(y_test, model.predict_proba(x_test)):.12f}"
    print(
        f"{name}: nodes {t.node_count} leaves {t.n_leaves} depth {t.max_depth} "
        f"train {model.score(x_train, y_train):.12f} test {model.score(x_test, y_test):.12f}{extra} "
        f"root {tree.feature_names_in_[t.feature[0]] if hasattr(tree, 'feature_names_in_') else t.feature[0]} <= {t.threshold[0]}"
    )


df = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
xy = (train.drop(columns="Heart Disease"), train["Heart Disease"], test.drop(columns="Heart Disease"), test["Heart Disease"])
for name, kw in [("depth 8", dict(max_depth=8)), ("leaf 50", dict(min_samples_leaf=50)), ("entropy depth 12", dict(criterion="entropy", max_depth=12)), ("full", dict())]:
    for seed in range(3):
        report(f"s6e2 classifier {name} seed {seed}", DecisionTreeClassifier(random_state=seed, **kw), *xy)

df = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
xy = (train.drop(columns="exam_score"), train["exam_score"], test.drop(columns="exam_score"), test["exam_score"])
for name, kw in [("depth 8", dict(max_depth=8)), ("leaf 50", dict(min_samples_leaf=50)), ("full", dict())]:
    for seed in range(3):
        prep = ColumnTransformer([("cat", OrdinalEncoder(), TEXT)], remainder="passthrough")
        report(f"s6e1 regressor {name} seed {seed}", Pipeline([("prep", prep), ("model", DecisionTreeRegressor(random_state=seed, **kw))]), *xy)
