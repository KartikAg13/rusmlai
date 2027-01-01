"""scikit-learn's metrics for the parity test `linear_models_match_scikit_learn_on_s6e1`.

The split is fixed (first 504,000 rows train, last 126,000 test), so both libraries see the
same rows. The preprocessing fits on the train rows only.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["age", "study_hours", "class_attendance", "sleep_hours"]
TEXT = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"]

df = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
x_train, y_train = train.drop(columns="exam_score"), train["exam_score"]
x_test, y_test = test.drop(columns="exam_score"), test["exam_score"]
for name, model in [("LinearRegression", LinearRegression()), ("Ridge", Ridge())]:
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(sparse_output=False), TEXT)])
    pipe = Pipeline([("prep", prep), ("model", model)]).fit(x_train, y_train)
    p = pipe.predict(x_test)
    print(
        f"{name}: r2 {r2_score(y_test, p):.12f} mse {mean_squared_error(y_test, p):.12f} "
        f"rmse {root_mean_squared_error(y_test, p):.12f} mae {mean_absolute_error(y_test, p):.12f} "
        f"intercept {pipe['model'].intercept_:.12f}"
    )
