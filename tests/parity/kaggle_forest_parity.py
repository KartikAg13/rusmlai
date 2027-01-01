"""scikit-learn's forests and bags for the parity test `forests_score_like_scikit_learn_on_the_kaggle_files`.

python3 tests/parity/kaggle_forest_parity.py
The same fixed split as kaggle-parity.py (first 504,000 rows train, last 126,000 test). A forest
draws its rows and features at random, so two libraries (or two seeds) never grow the same trees:
three seeds each show how far two fits of the same model are apart.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, BaggingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
TEXT = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"]


def report(name, model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    forest = model[-1] if isinstance(model, Pipeline) else model
    nodes = sum(tree.tree_.node_count for tree in forest.estimators_)
    predicted = model.predict(x_test)
    if hasattr(forest, "classes_"):
        extra = f"log_loss {log_loss(y_test, model.predict_proba(x_test)):.6f}"
    else:
        extra = f"rmse {root_mean_squared_error(y_test, predicted):.6f}"
    oob = f" oob {forest.oob_score_:.6f}" if hasattr(forest, "oob_score_") else ""
    print(f"{name}: nodes {nodes} train {model.score(x_train, y_train):.6f} test {model.score(x_test, y_test):.6f} {extra}{oob}")


df = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
xy = (train.drop(columns="Heart Disease"), train["Heart Disease"], test.drop(columns="Heart Disease"), test["Heart Disease"])
for seed in range(3):
    report(f"s6e2 forest 20 trees seed {seed}", RandomForestClassifier(n_estimators=20, oob_score=True, n_jobs=-1, random_state=seed), *xy)
for seed in range(3):
    report(f"s6e2 forest 20 trees leaf 5 seed {seed}", RandomForestClassifier(n_estimators=20, min_samples_leaf=5, oob_score=True, n_jobs=-1, random_state=seed), *xy)
for seed in range(3):
    report(f"s6e2 bag 10 trees leaf 5 seed {seed}", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=5), n_jobs=-1, random_state=seed), *xy)

df = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
xy = (train.drop(columns="exam_score"), train["exam_score"], test.drop(columns="exam_score"), test["exam_score"])
prep = lambda: ColumnTransformer([("cat", OrdinalEncoder(), TEXT)], remainder="passthrough")
for seed in range(3):
    forest = RandomForestRegressor(n_estimators=20, min_samples_leaf=5, oob_score=True, n_jobs=-1, random_state=seed)
    report(f"s6e1 forest 20 trees leaf 5 seed {seed}", Pipeline([("prep", prep()), ("model", forest)]), *xy)
for seed in range(3):
    forest = RandomForestRegressor(n_estimators=20, min_samples_leaf=5, max_features=0.33, oob_score=True, n_jobs=-1, random_state=seed)
    report(f"s6e1 forest 20 trees leaf 5 third seed {seed}", Pipeline([("prep", prep()), ("model", forest)]), *xy)
for seed in range(3):
    bag = BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), n_jobs=-1, random_state=seed)
    report(f"s6e1 bag 10 trees leaf 5 seed {seed}", Pipeline([("prep", prep()), ("model", bag)]), *xy)
