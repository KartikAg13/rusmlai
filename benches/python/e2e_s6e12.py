"""Python's side of benches/programs/e2e/e2e_s6e12.rs: the same steps on Kaggle S6E12 (binary) with pandas,
scikit-learn, XGBoost, LightGBM, CatBoost and seaborn. Run the Rust example first; this one
then compares the scores and the time of each section with its report.

    python3 benches/python/e2e_s6e12.py
    E2E_ROWS=5000 python3 benches/python/e2e_s6e12.py

Cross-validation and the grid search use `n_jobs=-1` over one-thread models, as rusmlai runs
its folds as tasks. The boosters get pandas categories, made once in "preprocessing".
"""

from e2e_common import Report, information_gain  # first: see common.py

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from common import chart, pr_display, roc_display, stage
from hill import climb, multiple_roc_auc_scores
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42
TARGET = "attrition"
YES = "Yes"
NUMERIC = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
           "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
           "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year",
           "training_hours", "manager_support_score", "burnout_score", "engagement_score",
           "work_life_balance_score", "performance_rating", "last_review_score",
           "perceived_ai_job_risk", "uses_ai_tools_at_work", "income_per_level", "promotion_wait_share"]
TEXT = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]
# The models in the Rust example's order.
MODELS = ["HistGradientBoostingClassifier", "LogisticRegression", "LogisticRegressionCV",
          "RidgeClassifier", "DecisionTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier",
          "BaggingClassifier", "AdaBoostClassifier", "StackingClassifier", "XGBClassifier",
          "LGBMClassifier", "CatBoostClassifier"]
CATEGORIES = {"HistGradientBoostingClassifier", "XGBClassifier", "LGBMClassifier"}
NO_CV = {"LogisticRegressionCV", "StackingClassifier"}  # they cross-validate inside


def engineer(table: pd.DataFrame) -> pd.DataFrame:
    table = table.drop(columns="id")
    table["uses_ai_tools_at_work"] = table["uses_ai_tools_at_work"].astype("int64")
    table["income_per_level"] = table["monthly_income"] / table["job_level"]
    table["promotion_wait_share"] = table["years_since_promotion"] / (table["years_at_company"] + 1.0)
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
    report = Report("s6e12")
    plots = report.plots

    with stage("load", "train.csv"):
        raw = report.read("train.csv")
    with stage("load", "test.csv"):
        submit = report.read("test.csv")

    with stage("eda", "head, info, describe"):
        print(raw.head())
        raw.info()
        print(raw.describe(include="all"))
    with stage("eda", "value_counts, isna, dtypes, quantile"):
        print(raw[TARGET].value_counts(normalize=True))
        print(raw.isna().sum())
        print(raw.dtypes)
        print(raw.select_dtypes("number").quantile(0.25))
    with stage("eda", "corr, groupby"):
        print(raw.select_dtypes("number").corr())
        print(raw.groupby(TARGET, as_index=False).agg({"monthly_income": "median", "burnout_score": "mean"}))
    with stage("eda", "fillna, clip, replace, rename"):
        filled = raw.fillna({"last_review_score": 0.0})
        print(filled[["commute_minutes"]].clip(0.0, 60.0).head())
        print(filled.replace({"work_mode": {"Onsite": "Office"}})
              .rename(columns={"work_mode": "workplace"})[["workplace"]].head())
    with stage("eda", "information_gain"):
        for column, gain in information_gain(raw.drop(columns="id"), TARGET)[:8]:
            print(f"{column}: {gain:.4f}")

    with chart("describe_bar", "monthly_income at a glance", plots) as ax:
        raw["monthly_income"].describe().drop("count").plot.bar(ax=ax)
    with chart("corrplot", "Correlation of the numbers", plots) as ax:
        sns.heatmap(raw.drop(columns="id").select_dtypes("number").corr(), annot=True, fmt=".2f",
                    cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    with chart("pairplot", "Who leaves", plots):
        sns.pairplot(raw.sample(min(len(raw), 1000), random_state=SEED),
                     vars=["age", "monthly_income", "engagement_score", "burnout_score"], hue=TARGET)
    with chart("missing_matrix", "Missing values by row", plots) as ax:
        size = -(-len(raw) // 250)  # rusmlai's bands: ceil(rows / 250) rows each
        ax.imshow(raw.isna().groupby(np.arange(len(raw)) // size).sum().to_numpy(), aspect="auto",
                  cmap="Greys", interpolation="nearest")
        ax.set_xticks(range(raw.shape[1]), raw.columns, rotation=45)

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
    with stage("preprocessing", "target encoding"):
        TargetEncoder(random_state=SEED).fit_transform(train[["department", "job_role"]], y)

    yes: dict[str, np.ndarray] = {}
    for name in MODELS:
        train_x, test_x, sample_x = (x_cat, xt_cat, xs_cat) if name in CATEGORIES else (x, xt, xs)
        xgb = name == "XGBClassifier"  # XGBoost takes class numbers, not text
        model = make(name, -1)
        with stage("training", f"{name} fit"):
            model.fit(train_x, y.map(classes.index) if xgb else y)
        with stage("training", f"{name} predict"):
            predicted = names[model.predict(test_x)] if xgb else np.ravel(model.predict(test_x))
        with stage("training", f"{name} score"):
            model.score(test_x, yt.map(classes.index) if xgb else yt)
        if name == "HistGradientBoostingClassifier":
            hgb_model = model  # the only one used later: rusmlai drops the others too
        report.score(name, "accuracy", accuracy_score(yt, predicted))
        report.score(name, "balanced_accuracy", balanced_accuracy_score(yt, predicted))
        if hasattr(model, "predict_proba"):
            with stage("training", f"{name} predict_proba"):
                probabilities = model.predict_proba(test_x)
            report.score(name, "log_loss", log_loss(yt, probabilities, labels=classes))
            yes[name] = probabilities[:, classes.index(YES)]
        else:
            with stage("training", f"{name} decision_function"):
                yes[name] = model.decision_function(test_x)
        report.score(name, "roc_auc", roc_auc_score(yt, yes[name]))
        del model
        if name in NO_CV:
            continue
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        with stage("cross_validation", name):
            if name == "CatBoostClassifier":  # scikit-learn can't clone its cat_features
                scores = []
                for a, b in folds.split(sample_x, ys):
                    fold = make(name, -1).fit(sample_x.iloc[a], ys.iloc[a])
                    scores.append(roc_auc_score(ys.iloc[b], fold.predict_proba(sample_x.iloc[b])[:, 1]))
            else:
                scores = cross_val_score(make(name, 1), sample_x, ys.map(classes.index) if xgb else ys,
                                         cv=folds, scoring="roc_auc", n_jobs=-1)
        report.score(name, "cv_roc_auc", np.mean(scores))

    with stage("search_and_blend", "GridSearchCV"):
        search = GridSearchCV(make("HistGradientBoostingClassifier", 1),
                              {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63]},
                              cv=3, scoring="roc_auc", n_jobs=-1).fit(xs_cat, ys)
    print("best settings:", search.best_params_)
    report.score("GridSearchCV", "cv_roc_auc", search.best_score_)
    with stage("search_and_blend", "cross_val_predict"):
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        out_of_fold = np.column_stack([
            cross_val_predict(make(name, 1), table, ys, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
            for name, table in [("LogisticRegression", xs), ("HistGradientBoostingClassifier", xs_cat),
                                ("LGBMClassifier", xs_cat)]
        ])
    with stage("search_and_blend", "HillClimbing"):
        score, _, weights = climb(out_of_fold, (ys == YES).to_numpy().astype(np.int64), multiple_roc_auc_scores)
    print("blend weights:", weights)
    report.score("HillClimbing", "cv_roc_auc", score)

    with stage("metrics", "blend the held-out probabilities"):
        blended = np.column_stack(
            [yes[n] for n in ("LogisticRegression", "HistGradientBoostingClassifier", "LGBMClassifier")]) @ weights
    report.score("blend", "roc_auc", roc_auc_score(yt, blended))
    hgb_yes = yes["HistGradientBoostingClassifier"]
    with stage("metrics", "report, confusion matrix, precision, recall, f1"):
        hgb = hgb_model.predict(xt_cat)
        print(classification_report(yt, hgb))
        print(confusion_matrix(yt, hgb))
        print("precision", precision_score(yt, hgb, pos_label=YES))
        print("recall", recall_score(yt, hgb, pos_label=YES))
        print("f1", f1_score(yt, hgb, pos_label=YES))
    with stage("metrics", "curves"):
        print("average precision", average_precision_score(yt, hgb_yes, pos_label=YES))
        fpr, _, _ = roc_curve(yt, hgb_yes, pos_label=YES)
        precision, _, _ = precision_recall_curve(yt, hgb_yes, pos_label=YES)
        observed, _ = calibration_curve(yt, hgb_yes, n_bins=10, strategy="uniform", pos_label=YES)
        print(f"{len(fpr)} ROC points, {len(precision)} PR points, observed {observed.round(3)}")
    with chart("RocCurveDisplay", "ROC curve", plots):
        roc_display(yt, hgb_model.predict_proba(xt_cat)[:, 1], YES)
    with chart("PrecisionRecallDisplay", "Precision and recall", plots):
        pr_display(yt, hgb_model.predict_proba(xt_cat)[:, 1], YES)
    with chart("CalibrationDisplay", "Calibration", plots) as ax:
        CalibrationDisplay.from_estimator(hgb_model, xt_cat, yt, n_bins=10, strategy="uniform",
                                          pos_label=YES, ax=ax)
    with chart("ConfusionMatrixDisplay", "Confusion matrix", plots) as ax:
        ConfusionMatrixDisplay.from_estimator(hgb_model, xt_cat, yt, ax=ax)
    report.leaderboard(["roc_auc", "accuracy", "balanced_accuracy", "log_loss", "cv_roc_auc"], ascending=False)

    with stage("predict_and_submit", "features of test.csv"):
        unseen = engineer(submit).astype(kinds)
    with stage("predict_and_submit", "fit on all rows"):
        last = make("HistGradientBoostingClassifier", -1).fit(data.drop(columns=TARGET).astype(kinds), data[TARGET])
    with stage("predict_and_submit", "predict test.csv"):
        probability = last.predict_proba(unseen)[:, 1]
    with stage("predict_and_submit", "submission.csv"):
        pd.DataFrame({"id": submit["id"], TARGET: probability}).to_csv(report.dir / "submission.csv", index=False)
    with stage("predict_and_submit", "save, load"):
        joblib.dump(last, report.dir / "model.joblib")
        assert np.array_equal(joblib.load(report.dir / "model.joblib").predict_proba(unseen)[:, 1], probability)
    with stage("predict_and_submit", "numbers-only CatBoostClassifier, save_model"):
        numbers = CatBoostClassifier(iterations=200, thread_count=-1, random_seed=SEED, verbose=False,
                                     allow_writing_files=False).fit(data[NUMERIC], data[TARGET])
        numbers.save_model(str(report.dir / "catboost.json"), format="json")
    report.finish()


if __name__ == "__main__":
    main()
