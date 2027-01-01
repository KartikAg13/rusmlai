"""Python's side of benches/programs/e2e/e2e_s6e1.rs: the same steps on Kaggle S6E1 (regression) with
pandas, scikit-learn, XGBoost, LightGBM, CatBoost and seaborn. Run the Rust example first; this
one then compares the scores and the time of each section with its report.

    python3 benches/python/e2e_s6e1.py
    E2E_ROWS=5000 python3 benches/python/e2e_s6e1.py

Cross-validation and the grid search use `n_jobs=-1` over one-thread models, as rusmlai runs
its folds as tasks. The boosters get pandas categories, made once in "preprocessing".
"""

from e2e_common import Report  # first: see common.py

import joblib
import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
import statsmodels.api as sm
from catboost import CatBoostRegressor
from common import chart, stage
from hill import climb, rmse_scores
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (BaggingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import (PredictionErrorDisplay, mean_absolute_error, mean_squared_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (KBinsDiscretizer, MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   QuantileTransformer, RobustScaler, StandardScaler)
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

SEED = 42
TARGET = "exam_score"
NUMERIC = ["age", "study_hours", "class_attendance", "sleep_hours", "study_attendance"]
TEXT = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating",
        "exam_difficulty"]
# The models in the Rust example's order.
MODELS = ["HistGradientBoostingRegressor", "DummyRegressor", "LinearRegression", "Ridge", "Lasso",
          "ElasticNet", "RidgeCV", "DecisionTreeRegressor", "RandomForestRegressor",
          "ExtraTreesRegressor", "BaggingRegressor", "StackingRegressor", "XGBRegressor",
          "LGBMRegressor", "CatBoostRegressor"]
CATEGORIES = {"HistGradientBoostingRegressor", "XGBRegressor", "LGBMRegressor"}


def engineer(table: pd.DataFrame) -> pd.DataFrame:
    table = table.drop(columns="id")
    table["study_attendance"] = table["study_hours"] * table["class_attendance"]
    return table


def onehot() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(sparse_output=False), TEXT),
    ])


def codes() -> ColumnTransformer:
    return ColumnTransformer([("cat", OrdinalEncoder(), TEXT)], remainder="passthrough")


def make(name: str, jobs: int):
    linear = {"LinearRegression": LinearRegression(n_jobs=jobs), "Ridge": Ridge(random_state=SEED),
              "Lasso": Lasso(random_state=SEED), "ElasticNet": ElasticNet(random_state=SEED),
              "RidgeCV": RidgeCV()}
    if name in linear:
        return make_pipeline(onehot(), linear[name])
    match name:
        case "DummyRegressor":
            return DummyRegressor()
        case "DecisionTreeRegressor":
            return make_pipeline(codes(), DecisionTreeRegressor(random_state=SEED))
        case "RandomForestRegressor":
            return make_pipeline(codes(), RandomForestRegressor(n_estimators=10, n_jobs=jobs, random_state=SEED))
        case "ExtraTreesRegressor":
            return make_pipeline(codes(), ExtraTreesRegressor(n_estimators=10, n_jobs=jobs, random_state=SEED))
        case "BaggingRegressor":
            return make_pipeline(codes(), BaggingRegressor(DecisionTreeRegressor(random_state=SEED),
                                                           n_jobs=jobs, random_state=SEED))
        case "StackingRegressor":
            return make_pipeline(codes(), StackingRegressor(
                [("ridge", Ridge(random_state=SEED)),
                 ("hgb", HistGradientBoostingRegressor(early_stopping=False, random_state=SEED))],
                n_jobs=jobs))
        case "HistGradientBoostingRegressor":
            return HistGradientBoostingRegressor(early_stopping=False, random_state=SEED)
        case "XGBRegressor":
            return XGBRegressor(enable_categorical=True, n_jobs=jobs, random_state=SEED)
        case "LGBMRegressor":
            return LGBMRegressor(n_jobs=jobs, random_state=SEED, verbose=-1)
        case "CatBoostRegressor":
            return CatBoostRegressor(iterations=200, cat_features=TEXT, max_ctr_complexity=1,
                                     thread_count=jobs, random_seed=SEED, verbose=False,
                                     allow_writing_files=False)
    raise SystemExit(f"unknown model {name}")


def qqplot(ax, values: pd.Series) -> None:
    values = np.sort(values.to_numpy())
    probabilities = (np.arange(1, len(values) + 1) - 0.3175) / (len(values) + 0.365)
    points = np.linspace(0, len(values) - 1, min(1000, len(values))).astype(int)
    expected = scipy.stats.norm.ppf(probabilities[points])
    ax.plot(expected, values[points], "o", markersize=3)
    ends = expected[[0, -1]]
    ax.plot(ends, values.mean() + ends * values.std(ddof=1))


def main() -> None:
    report = Report("s6e1")
    plots = report.plots

    with stage("load", "train.csv"):
        raw = report.read("train.csv")
    with stage("load", "test.csv"):
        submit = report.read("test.csv")

    with stage("eda", "head, info, describe"):
        print(raw.head())
        raw.info()
        print(raw.describe(include="all"))
    with stage("eda", "value_counts, nunique, isna"):
        print(raw["course"].value_counts(normalize=True))
        print(raw.nunique())
        print(raw.isna().sum())
    with stage("eda", "groupby, pivot_table, corr"):
        print(raw.groupby("study_method", as_index=False).agg({"exam_score": "mean", "study_hours": "median"}))
        print(raw.pivot_table(values=TARGET, index="study_method", columns="course", aggfunc="mean"))
        print(raw.select_dtypes("number").corr())
    with stage("eda", "query, sort, nlargest, rank, sample, drop_duplicates"):
        print(len(raw.query("study_hours > 6")), "rows study over 6 hours")
        print(raw.sort_values(["exam_score", "age"], ascending=[False, True]).head())
        print(raw.nlargest(10, TARGET))
        print(raw[["exam_score", "study_hours"]].rank().head())
        print(raw.sample(10, random_state=SEED))
        print(raw.drop_duplicates(subset=["course", "study_method"]))

    few = raw.sample(min(len(raw), 2500), random_state=SEED)  # rusmlai draws 2,500 rows too
    with chart("hist", "Exam scores", plots) as ax:
        sns.histplot(data=raw, x=TARGET, bins=40, ax=ax)
    with chart("kdeplot", "Score density by sleep quality", plots) as ax:
        sns.kdeplot(data=raw, x=TARGET, hue="sleep_quality", ax=ax)
    with chart("boxplot", "Scores per course", plots) as ax:
        sns.boxplot(data=raw, x="course", y=TARGET, ax=ax)
    with chart("violinplot", "Score shapes by sleep quality", plots) as ax:
        sns.violinplot(data=raw.sample(min(len(raw), 50_000), random_state=SEED), x="sleep_quality",
                       y=TARGET, gridsize=200, ax=ax)
    with chart("scatter", "Study hours against score", plots) as ax:
        sns.scatterplot(data=few, x="study_hours", y=TARGET, hue="exam_difficulty", ax=ax)
    with chart("regplot", "Attendance pays off", plots) as ax:
        sns.regplot(data=few, x="class_attendance", y=TARGET, ci=None, ax=ax)
    with chart("plot", "Mean score by hours of sleep", plots) as ax:
        sns.lineplot(data=raw, x="sleep_hours", y=TARGET, errorbar=None, ax=ax)
    with chart("qqplot", "Are exam scores normal?", plots) as ax:
        qqplot(ax, raw[TARGET])

    with stage("preprocessing", "features"):
        data = engineer(raw)
    with stage("preprocessing", "train_test_split"):
        train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    with stage("preprocessing", "cv sample"):
        sample = train.sample(min(len(train), 100_000), random_state=SEED)
    with stage("preprocessing", "category columns"):
        kinds = {c: pd.CategoricalDtype(sorted(data[c].unique())) for c in TEXT}
        x, xt, xs = (t.drop(columns=TARGET) for t in (train, test, sample))
        y, yt, ys = train[TARGET], test[TARGET], sample[TARGET]
        x_cat, xt_cat, xs_cat = (t.astype(kinds) for t in (x, xt, xs))
    with stage("preprocessing", "one-hot fit_transform"):
        prep = onehot()
        print(prep.fit_transform(x)[:3])
        print(prep.get_feature_names_out())
    with stage("preprocessing", "other scalers and binning"):
        numbers = train[["age", "study_hours", "class_attendance", "sleep_hours"]]
        MinMaxScaler().fit_transform(numbers)
        RobustScaler().fit_transform(numbers)
        KBinsDiscretizer(encode="ordinal", random_state=SEED).fit_transform(numbers)
        QuantileTransformer(random_state=SEED).fit_transform(numbers)

    predictions: dict[str, np.ndarray] = {}
    for name in MODELS:
        train_x, test_x, sample_x = (x_cat, xt_cat, xs_cat) if name in CATEGORIES else (x, xt, xs)
        model = make(name, -1)
        with stage("training", f"{name} fit"):
            model.fit(train_x, y)
        with stage("training", f"{name} predict"):
            predicted = model.predict(test_x)
        predictions[name] = predicted
        with stage("training", f"{name} score"):
            model.score(test_x, yt)
        if name == "HistGradientBoostingRegressor":
            hgb_model = model  # the only one used later: rusmlai drops the others too
        report.score(name, "rmse", root_mean_squared_error(yt, predicted))
        report.score(name, "r2", r2_score(yt, predicted))
        del model
        if name == "StackingRegressor":  # cross-validates inside
            continue
        folds = KFold(5, shuffle=True, random_state=SEED)
        with stage("cross_validation", name):
            if name == "CatBoostRegressor":  # scikit-learn can't clone its cat_features
                scores = []
                for a, b in folds.split(sample_x):
                    fold = make(name, -1).fit(sample_x.iloc[a], ys.iloc[a])
                    scores.append(-root_mean_squared_error(ys.iloc[b], fold.predict(sample_x.iloc[b])))
            else:
                scores = cross_val_score(make(name, 1), sample_x, ys, cv=folds,
                                         scoring="neg_root_mean_squared_error", n_jobs=-1)
        report.score(name, "cv_rmse", -np.mean(scores))

    with stage("search_and_blend", "GridSearchCV"):
        search = GridSearchCV(make("HistGradientBoostingRegressor", 1),
                              {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63]},
                              cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(xs_cat, ys)
    print("best settings:", search.best_params_)
    report.score("GridSearchCV", "cv_rmse", -search.best_score_)
    with stage("search_and_blend", "cross_val_predict"):
        folds = KFold(5, shuffle=True, random_state=SEED)
        out_of_fold = np.column_stack([
            cross_val_predict(make("Ridge", 1), xs, ys, cv=folds, n_jobs=-1),
            cross_val_predict(make("HistGradientBoostingRegressor", 1), xs_cat, ys, cv=folds, n_jobs=-1),
            cross_val_predict(make("LGBMRegressor", 1), xs_cat, ys, cv=folds, n_jobs=-1),
        ])
    with stage("search_and_blend", "HillClimbing"):
        score, _, weights = climb(out_of_fold, ys.to_numpy(), rmse_scores)
    print("blend weights:", weights)
    report.score("HillClimbing", "cv_rmse", -score)

    hgb = predictions["HistGradientBoostingRegressor"]
    with stage("metrics", "blend the held-out predictions"):
        blended = np.column_stack(
            [predictions["Ridge"], hgb, predictions["LGBMRegressor"]]) @ weights
    report.score("blend", "rmse", root_mean_squared_error(yt, blended))
    report.score("blend", "r2", r2_score(yt, blended))
    with stage("metrics", "mae, mse"):
        print("boosting MAE", mean_absolute_error(yt, hgb))
        print("boosting MSE", mean_squared_error(yt, hgb))
    with stage("metrics", "OLS summary"):
        print(sm.OLS(y, sm.add_constant(train[NUMERIC])).fit().summary())
    with chart("PredictionErrorDisplay", "Prediction error", plots) as ax:
        PredictionErrorDisplay.from_estimator(hgb_model, xt_cat, yt,
                                              kind="residual_vs_predicted", ax=ax)
    report.leaderboard(["rmse", "r2", "cv_rmse"], ascending=True)

    with stage("predict_and_submit", "features of test.csv"):
        unseen = engineer(submit).astype(kinds)
    with stage("predict_and_submit", "fit on all rows"):
        last = make("HistGradientBoostingRegressor", -1).fit(data.drop(columns=TARGET).astype(kinds), data[TARGET])
    with stage("predict_and_submit", "predict test.csv"):
        predicted = last.predict(unseen)
    with stage("predict_and_submit", "submission.csv"):
        pd.DataFrame({"id": submit["id"], TARGET: predicted}).to_csv(report.dir / "submission.csv", index=False)
    with stage("predict_and_submit", "save, load"):
        joblib.dump(last, report.dir / "model.joblib")
        assert np.array_equal(joblib.load(report.dir / "model.joblib").predict(unseen), predicted)
    with stage("predict_and_submit", "numbers-only XGBRegressor, save_model"):
        numbers = make("XGBRegressor", -1).fit(data[NUMERIC], data[TARGET])
        numbers.save_model(report.dir / "xgboost.json")
    report.finish()


if __name__ == "__main__":
    main()
