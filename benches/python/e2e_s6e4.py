"""Python's side of benches/programs/e2e/e2e_s6e4.rs: the same steps on Kaggle S6E4 (3 classes) with
pandas, scikit-learn, XGBoost, LightGBM, CatBoost and seaborn. Run the Rust example first; this
one then compares the scores and the time of each section with its report.

    python3 benches/python/e2e_s6e4.py
    E2E_ROWS=5000 python3 benches/python/e2e_s6e4.py

Cross-validation and the grid search use `n_jobs=-1` over one-thread models, as rusmlai runs
its folds as tasks. The boosters get pandas categories, made once in "preprocessing".
"""

from e2e_common import Report, information_gain  # first: see common.py

import joblib
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from common import chart, stage, top_with_other
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (LabelEncoder, MaxAbsScaler, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
TARGET = "Irrigation_Need"
NUMERIC = ["Soil_pH", "Soil_Moisture", "Organic_Carbon", "Electrical_Conductivity", "Temperature_C",
           "Humidity", "Rainfall_mm", "Sunlight_Hours", "Wind_Speed_kmh", "Field_Area_hectare",
           "Previous_Irrigation_mm", "rain_per_degree"]
TEXT = ["Soil_Type", "Crop_Type", "Crop_Growth_Stage", "Season", "Irrigation_Type", "Water_Source",
        "Mulching_Used", "Region"]
# The models in the Rust example's order.
MODELS = ["HistGradientBoostingClassifier", "LogisticRegression", "LogisticRegressionCV",
          "RidgeClassifier", "DecisionTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier",
          "BaggingClassifier", "AdaBoostClassifier", "StackingClassifier", "XGBClassifier",
          "LGBMClassifier", "CatBoostClassifier"]
CATEGORIES = {"HistGradientBoostingClassifier", "XGBClassifier", "LGBMClassifier"}
NO_CV = {"LogisticRegressionCV", "StackingClassifier"}  # they cross-validate inside


def engineer(table: pd.DataFrame) -> pd.DataFrame:
    table = table.drop(columns="id")
    table["rain_per_degree"] = table["Rainfall_mm"] / table["Temperature_C"]
    return table


def onehot() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(sparse_output=False), TEXT),
    ])


def codes() -> ColumnTransformer:
    return ColumnTransformer([("cat", OrdinalEncoder(), TEXT)], remainder="passthrough")


def logistic() -> LogisticRegression:
    return LogisticRegression(solver="newton-cholesky", random_state=SEED)


def make(name: str, jobs: int):
    match name:
        case "LogisticRegression":
            return make_pipeline(onehot(), logistic())
        case "LogisticRegressionCV":
            return make_pipeline(onehot(), LogisticRegressionCV(solver="newton-cholesky", scoring="accuracy",
                                                                n_jobs=jobs, random_state=SEED))
        case "RidgeClassifier":
            return make_pipeline(onehot(), RidgeClassifier(random_state=SEED))
        case "DecisionTreeClassifier":
            return make_pipeline(codes(), DecisionTreeClassifier(random_state=SEED))
        case "RandomForestClassifier":
            return make_pipeline(codes(), RandomForestClassifier(n_estimators=10, n_jobs=jobs, random_state=SEED))
        case "ExtraTreesClassifier":
            return make_pipeline(codes(), ExtraTreesClassifier(n_estimators=10, n_jobs=jobs, random_state=SEED))
        case "BaggingClassifier":
            return make_pipeline(codes(), BaggingClassifier(DecisionTreeClassifier(random_state=SEED),
                                                            n_jobs=jobs, random_state=SEED))
        case "AdaBoostClassifier":
            return make_pipeline(codes(), AdaBoostClassifier(random_state=SEED))
        case "StackingClassifier":
            return make_pipeline(codes(), StackingClassifier(
                [("logistic", logistic()),
                 ("hgb", HistGradientBoostingClassifier(early_stopping=False, random_state=SEED))],
                final_estimator=logistic(), n_jobs=jobs))
        case "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)
        case "XGBClassifier":
            return XGBClassifier(enable_categorical=True, n_jobs=jobs, random_state=SEED)
        case "LGBMClassifier":
            return LGBMClassifier(n_jobs=jobs, random_state=SEED, verbose=-1)
        case "CatBoostClassifier":
            return CatBoostClassifier(iterations=200, cat_features=TEXT, max_ctr_complexity=1,
                                      thread_count=jobs, random_seed=SEED, verbose=False,
                                      allow_writing_files=False)
    raise SystemExit(f"unknown model {name}")


def main() -> None:
    report = Report("s6e4")
    plots = report.plots

    with stage("load", "train.csv"):
        raw = report.read("train.csv")
    with stage("load", "test.csv"):
        submit = report.read("test.csv")

    with stage("eda", "head, info, describe"):
        print(raw.head())
        raw.info()
        print(raw.describe(include="all"))
    with stage("eda", "value_counts, nunique, unique, isna"):
        print(raw[TARGET].value_counts(normalize=True))
        print(raw.nunique())
        print(raw["Crop_Type"].unique())
        print(raw.isna().sum())
    with stage("eda", "groupby, pivot_table, melt, get_dummies"):
        print(raw.groupby("Crop_Type", as_index=False).agg({"Soil_Moisture": "mean", "Rainfall_mm": "mean"}))
        print(raw.pivot_table(values="Soil_Moisture", index="Crop_Type", columns="Season", aggfunc="mean"))
        print(raw.melt(id_vars=TARGET, value_vars=["Temperature_C", "Humidity", "Rainfall_mm"]).head())
        print(pd.get_dummies(raw, columns=["Season"]).head())
    with stage("eda", "tail, nsmallest, max, missing values, shift, diff, round"):
        print(raw.tail(3))
        print(raw.nsmallest(5, "Soil_Moisture"))
        print(raw.select_dtypes("number").max())
        print(raw.notna().sum())
        rain = raw[["Rainfall_mm"]]
        print(rain.shift(1).head(3))
        print(rain.diff().head(3))
        print(rain.dropna().ffill().bfill().round(1).head(3))
    with stage("eda", "merge, concat"):
        means = (raw.groupby("Crop_Type", as_index=False).agg({"Soil_Moisture": "mean"})
                 .rename(columns={"Soil_Moisture": "crop_mean_moisture"}))
        print(raw.merge(means, on="Crop_Type", how="left").head())
        print(pd.concat([raw[TEXT], submit[TEXT]]).nunique())
    with stage("eda", "information_gain"):
        for column, gain in information_gain(raw.drop(columns="id"), TARGET)[:8]:
            print(f"{column}: {gain:.4f}")

    with chart("countplot", "Irrigation need", plots) as ax:
        sns.countplot(data=raw, x=TARGET, order=raw[TARGET].value_counts().index, ax=ax)
    with chart("pie", "Crops", plots) as ax:
        counts = top_with_other(raw["Crop_Type"].value_counts(), 8)
        ax.pie(counts, labels=counts.index, autopct="%.1f%%")
    with chart("bar", "Soil moisture by crop and need", plots) as ax:
        sns.barplot(data=raw, x="Crop_Type", y="Soil_Moisture", hue=TARGET, errorbar=None, ax=ax)
    with chart("heatmap", "Soil moisture by crop and season", plots) as ax:
        grid = raw.pivot_table(values="Soil_Moisture", index="Season", columns="Crop_Type", aggfunc="mean")
        sns.heatmap(grid, annot=True, fmt=".1f", ax=ax)
    with chart("stripplot", "Soil moisture by need", plots) as ax:
        sns.stripplot(data=raw.sample(min(len(raw), 2500), random_state=SEED), x=TARGET, y="Soil_Moisture", ax=ax)
    with chart("missing", "Missing values", plots) as ax:
        msno.bar(raw, ax=ax)

    with stage("preprocessing", "features"):
        data = engineer(raw)
    with stage("preprocessing", "train_test_split"):
        train, test = train_test_split(data, test_size=0.2, random_state=SEED, stratify=data[TARGET])
    with stage("preprocessing", "cv sample"):
        sample = train.sample(min(len(train), 100_000), random_state=SEED)
    with stage("preprocessing", "category columns"):
        kinds = {c: pd.CategoricalDtype(sorted(data[c].unique())) for c in TEXT}
        x, xt, xs = (t.drop(columns=TARGET) for t in (train, test, sample))
        y, yt, ys = train[TARGET], test[TARGET], sample[TARGET]
        x_cat, xt_cat, xs_cat = (t.astype(kinds) for t in (x, xt, xs))
        classes = sorted(y.unique())
        names = np.asarray(classes, dtype=object)
    with stage("preprocessing", "one-hot fit_transform"):
        prep = onehot()
        print(prep.fit_transform(x)[:3])
        print(prep.get_feature_names_out())
    with stage("preprocessing", "other encoders and weights"):
        LabelEncoder().fit_transform(y)
        train[TEXT].apply(lambda c: c.map(c.value_counts()))  # rusmlai's CountEncoder
        MaxAbsScaler().fit_transform(train[["Soil_pH", "Soil_Moisture", "Temperature_C"]])
        print("balanced weights of the first rows:", compute_sample_weight("balanced", y)[:5])

    probabilities: dict[str, np.ndarray] = {}
    for name in MODELS:
        train_x, test_x, sample_x = (x_cat, xt_cat, xs_cat) if name in CATEGORIES else (x, xt, xs)
        xgb = name == "XGBClassifier"  # XGBoost takes class numbers, not text
        model = make(name, -1)
        with stage("training", f"{name} fit"):
            model.fit(train_x, y.map(classes.index) if xgb else y)
        with stage("training", f"{name} predict"):
            predicted = names[model.predict(test_x)] if xgb else np.ravel(model.predict(test_x))  # CatBoost: a column
        with stage("training", f"{name} score"):
            model.score(test_x, yt.map(classes.index) if xgb else yt)
        if name == "HistGradientBoostingClassifier":
            hgb_model = model  # the only one used later: rusmlai drops the others too
        report.score(name, "balanced_accuracy", balanced_accuracy_score(yt, predicted))
        report.score(name, "accuracy", accuracy_score(yt, predicted))
        if hasattr(model, "predict_proba"):
            with stage("training", f"{name} predict_proba"):
                probabilities[name] = model.predict_proba(test_x)
            report.score(name, "log_loss", log_loss(yt, probabilities[name], labels=classes))
        del model
        if name in NO_CV:
            continue
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        with stage("cross_validation", name):
            if name == "CatBoostClassifier":  # scikit-learn can't clone its cat_features
                scores = []
                for a, b in folds.split(sample_x, ys):
                    fold = make(name, -1).fit(sample_x.iloc[a], ys.iloc[a])
                    scores.append(balanced_accuracy_score(ys.iloc[b], fold.predict(sample_x.iloc[b]).ravel()))
            else:
                scores = cross_val_score(make(name, 1), sample_x, ys.map(classes.index) if xgb else ys,
                                         cv=folds, scoring="balanced_accuracy", n_jobs=-1)
        report.score(name, "cv_balanced_accuracy", np.mean(scores))

    with stage("search_and_blend", "GridSearchCV"):
        search = GridSearchCV(make("HistGradientBoostingClassifier", 1),
                              {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63]},
                              cv=3, scoring="balanced_accuracy", n_jobs=-1).fit(xs_cat, ys)
    print("best settings:", search.best_params_)
    report.score("GridSearchCV", "cv_balanced_accuracy", search.best_score_)
    with stage("search_and_blend", "cross_val_predict, soft vote"):
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        out_of_fold = [
            cross_val_predict(make(name, 1), table, ys, cv=folds, method="predict_proba", n_jobs=-1)
            for name, table in [("LogisticRegression", xs), ("HistGradientBoostingClassifier", xs_cat),
                                ("LGBMClassifier", xs_cat)]
        ]
        voted = names[np.sum(out_of_fold, axis=0).argmax(axis=1)]
    report.score("blend", "cv_balanced_accuracy", balanced_accuracy_score(ys, voted))

    with stage("metrics", "soft vote of the held-out probabilities"):
        parts = [probabilities[n] for n in ("LogisticRegression", "HistGradientBoostingClassifier", "LGBMClassifier")]
        blended = names[np.sum(parts, axis=0).argmax(axis=1)]
    report.score("blend", "balanced_accuracy", balanced_accuracy_score(yt, blended))
    report.score("blend", "accuracy", accuracy_score(yt, blended))
    with stage("metrics", "report, confusion matrix, precision, recall, f1"):
        hgb = hgb_model.predict(xt_cat)
        print(classification_report(yt, hgb))
        print(confusion_matrix(yt, hgb))
        print("precision", precision_score(yt, hgb, average="macro"))
        print("recall", recall_score(yt, hgb, average="macro"))
        print("f1", f1_score(yt, hgb, average="macro"))
    with chart("ConfusionMatrixDisplay", "Confusion matrix", plots) as ax:
        ConfusionMatrixDisplay.from_estimator(hgb_model, xt_cat, yt, ax=ax)
    report.leaderboard(["balanced_accuracy", "accuracy", "log_loss", "cv_balanced_accuracy"], ascending=False)

    with stage("predict_and_submit", "features of test.csv"):
        unseen = engineer(submit).astype(kinds)
    with stage("predict_and_submit", "fit on all rows"):
        last = make("HistGradientBoostingClassifier", -1).fit(data.drop(columns=TARGET).astype(kinds), data[TARGET])
    with stage("predict_and_submit", "predict test.csv"):
        predicted = last.predict(unseen)
    with stage("predict_and_submit", "submission.csv"):
        pd.DataFrame({"id": submit["id"], TARGET: predicted}).to_csv(report.dir / "submission.csv", index=False)
    with stage("predict_and_submit", "save, load"):
        joblib.dump(last, report.dir / "model.joblib")
        assert np.array_equal(joblib.load(report.dir / "model.joblib").predict(unseen), predicted)
    with stage("predict_and_submit", "numbers-only LGBMClassifier, save_model"):
        numbers = make("LGBMClassifier", -1).fit(data[NUMERIC], data[TARGET])
        numbers.booster_.save_model(report.dir / "lightgbm.txt")
    report.finish()


if __name__ == "__main__":
    main()
