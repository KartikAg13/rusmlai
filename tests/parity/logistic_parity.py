"""scikit-learn's numbers for the parity test `logistic_regression_matches_scikit_learn_on_s6e2`.

The split is fixed (first 504,000 rows train, last 126,000 test), so both libraries see the
same rows. The preprocessing is the one of `examples/s6e2.rs` and fits on the train rows only.
"""

from pathlib import Path
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
CODES = ["Chest pain type", "EKG results", "Slope of ST", "Number of vessels fluro", "Thallium"]
TARGET = "Heart Disease"

df = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
x_train, y_train = train.drop(columns=TARGET), train[TARGET]
x_test, y_test = test.drop(columns=TARGET), test[TARGET]
for solver in ["newton-cholesky", "lbfgs"]:
    prep = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC), ("code", OneHotEncoder(sparse_output=False), CODES)],
        remainder="passthrough",
    )
    pipe = Pipeline([("prep", prep), ("model", LogisticRegression(solver=solver))])
    start = time.perf_counter()
    pipe.fit(x_train, y_train)
    seconds = time.perf_counter() - start
    model = pipe["model"]
    print(
        f"{solver}: accuracy {accuracy_score(y_test, pipe.predict(x_test)):.12f} "
        f"log_loss {log_loss(y_test, pipe.predict_proba(x_test)):.12f} "
        f"intercept {model.intercept_[0]:.12f} n_iter {model.n_iter_[0]} "
        f"features {model.coef_.shape[1]} classes {model.classes_.tolist()} pipeline_fit {seconds:.3f}s"
    )
