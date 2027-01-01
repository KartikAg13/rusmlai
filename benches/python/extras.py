"""scikit-learn's and pandas' side of `benches/extras.rs`: python3 benches/python/extras.py [repeats]

Like for like: the same rows, columns, settings and calls as the Rust bench. Each timing is the
median of `repeats` runs (10 by default) after one warm-up run, on one thread
(`threadpool_limits(1)`, `n_jobs=1`) and on all cores (`n_jobs=-1`). Where scikit-learn has no
`n_jobs` (metrics, splitters, encoders), both columns are the same code; only BLAS threads differ.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, StackingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PredictionErrorDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from common import NUMERIC, ROOT, TEXT, median_ms, pr_display, roc_display, wanted

HEART = "Heart Disease"


def main() -> None:
    repeats: int = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    s6e1: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
    s6e2: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
    x2: np.ndarray = StandardScaler().fit_transform(s6e2.drop(columns=[HEART]).to_numpy(dtype=np.float64))
    y2: np.ndarray = s6e2[HEART].to_numpy()
    design: np.ndarray = np.hstack([
        StandardScaler().fit_transform(s6e1[NUMERIC].to_numpy(dtype=np.float64)),
        OneHotEncoder(sparse_output=False).fit_transform(s6e1[TEXT]),
    ])
    y1: np.ndarray = s6e1["exam_score"].to_numpy(dtype=np.float64)
    assert design.shape == (630_000, 30)

    logistic = LogisticRegression(solver="newton-cholesky").fit(x2, y2)
    score: np.ndarray = logistic.predict_proba(x2)[:, 1]
    predicted: np.ndarray = logistic.predict(x2)
    print(f"roc_auc {roc_auc_score(y2, score):.6f}, balanced accuracy {balanced_accuracy_score(y2, predicted):.6f}", file=sys.stderr)

    kfold = KFold(5, shuffle=True, random_state=42)
    stratified = StratifiedKFold(5, shuffle=True, random_state=42)

    def stack(jobs: int) -> StackingClassifier:
        return StackingClassifier(
            [("logistic", LogisticRegression(solver="newton-cholesky")), ("tree", DecisionTreeClassifier(max_depth=8, random_state=42))],
            final_estimator=LogisticRegression(solver="newton-cholesky"),
            cv=5,
            n_jobs=jobs,
        )

    fitted = stack(-1).fit(x2, y2)
    print(f"stack train accuracy {fitted.score(x2, y2):.6f}", file=sys.stderr)

    codes: np.ndarray = np.hstack([OrdinalEncoder().fit_transform(s6e1[TEXT]), s6e1[NUMERIC].to_numpy(dtype=np.float64)])
    x2raw: np.ndarray = s6e2.drop(columns=[HEART]).to_numpy(dtype=np.float64)
    reg = ExtraTreesRegressor(n_estimators=10, n_jobs=-1, random_state=42).fit(codes, y1)
    clf = ExtraTreesClassifier(n_estimators=10, n_jobs=-1, random_state=42).fit(x2raw, y2)
    print(
        f"ExtraTreesRegressor: nodes {sum(e.tree_.node_count for e in reg.estimators_)} train r2 {reg.score(codes, y1):.6f}; "
        f"ExtraTreesClassifier: nodes {sum(e.tree_.node_count for e in clf.estimators_)} train accuracy {clf.score(x2raw, y2):.6f}",
        file=sys.stderr,
    )

    def pipe() -> Pipeline:
        prep = ColumnTransformer([("te", TargetEncoder(target_type="continuous", random_state=42), TEXT)], remainder="passthrough")
        return Pipeline([("prep", prep), ("model", Ridge())])

    x1 = s6e1.drop(columns=["exam_score"])
    print(f"Pipeline(TargetEncoder, Ridge): train r2 {pipe().fit(x1, y1).score(x1, y1):.6f}", file=sys.stderr)

    linear = LinearRegression().fit(design, y1)
    fitted: np.ndarray = linear.predict(design)
    proba: np.ndarray = logistic.predict_proba(x2)
    import statsmodels.api as sm

    def ols_summary():
        result = sm.OLS(y1, sm.add_constant(design)).fit()
        return result.summary().as_text()  # the formatted table, as rusmlai's `to_string()`

    def svg(display) -> bytes:
        """A display's figure saved as an SVG, as rusmlai's `.svg()` makes one."""
        out = io.BytesIO()
        display.figure_.savefig(out, format="svg")
        plt.close(display.figure_)
        return out.getvalue()

    def count_encode() -> pd.DataFrame:
        return pd.DataFrame({c: s6e1[c].map(s6e1[c].value_counts()) for c in TEXT})

    # name -> work(jobs)
    works = {
        "metric/roc_auc_score": lambda jobs: roc_auc_score(y2, score),
        "metric/roc_curve": lambda jobs: roc_curve(y2, score, pos_label="Presence"),
        "metric/balanced_accuracy_score": lambda jobs: balanced_accuracy_score(y2, predicted),
        "metric/compute_sample_weight": lambda jobs: compute_sample_weight("balanced", y2),
        "metric/confusion_matrix": lambda jobs: confusion_matrix(y2, predicted),
        "metric/precision_recall_curve": lambda jobs: precision_recall_curve(y2, score, pos_label="Presence"),
        "metric/average_precision_score": lambda jobs: average_precision_score(y2, score, pos_label="Presence"),
        "metric/calibration_curve": lambda jobs: calibration_curve(y2, score, n_bins=10, pos_label="Presence"),
        "chart/ConfusionMatrixDisplay": lambda jobs: svg(ConfusionMatrixDisplay.from_predictions(y2, predicted)),
        # Every threshold's point, thinned as rusmlai thins a curve past 2,000 points.
        "chart/RocCurveDisplay": lambda jobs: svg(roc_display(y2, score, "Presence")),
        "chart/PrecisionRecallDisplay": lambda jobs: svg(pr_display(y2, score, "Presence")),
        "chart/CalibrationDisplay": lambda jobs: svg(CalibrationDisplay.from_predictions(y2, score, n_bins=10, pos_label="Presence")),
        # The first 1,000 rows, every one drawn, on both sides.
        "chart/PredictionErrorDisplay": lambda jobs: svg(PredictionErrorDisplay.from_predictions(y1[:1000], fitted[:1000], subsample=None)),
        "chart_from_estimator/ConfusionMatrixDisplay": lambda jobs: svg(ConfusionMatrixDisplay.from_estimator(logistic, x2, y2)),
        "chart_from_estimator/RocCurveDisplay": lambda jobs: svg(roc_display(y2, logistic.predict_proba(x2)[:, 1], "Presence")),
        "chart_from_estimator/PrecisionRecallDisplay": lambda jobs: svg(pr_display(y2, logistic.predict_proba(x2)[:, 1], "Presence")),
        "chart_from_estimator/CalibrationDisplay": lambda jobs: svg(CalibrationDisplay.from_estimator(logistic, x2, y2, n_bins=10, pos_label="Presence")),
        "chart_from_estimator/PredictionErrorDisplay": lambda jobs: svg(PredictionErrorDisplay.from_estimator(linear, design[:1000], y1[:1000], subsample=None)),
        "metric/r2_score": lambda jobs: r2_score(y1, fitted),
        "metric/mean_squared_error": lambda jobs: mean_squared_error(y1, fitted),
        "metric/root_mean_squared_error": lambda jobs: root_mean_squared_error(y1, fitted),
        "metric/mean_absolute_error": lambda jobs: mean_absolute_error(y1, fitted),
        "metric/accuracy_score": lambda jobs: accuracy_score(y2, predicted),
        "metric/log_loss": lambda jobs: log_loss(y2, proba),
        "metric/precision_score": lambda jobs: precision_score(y2, predicted, pos_label="Presence"),
        "metric/recall_score": lambda jobs: recall_score(y2, predicted, pos_label="Presence"),
        "metric/f1_score": lambda jobs: f1_score(y2, predicted, pos_label="Presence"),
        "metric/classification_report": lambda jobs: classification_report(y2, predicted, output_dict=True),
        "summary/LinearRegression": lambda jobs: ols_summary(),
        "split/KFold": lambda jobs: list(kfold.split(x2)),
        "split/StratifiedKFold": lambda jobs: list(stratified.split(x2, y2)),
        "oof/LogisticRegression": lambda jobs: cross_val_predict(
            LogisticRegression(solver="newton-cholesky"), x2, y2, cv=stratified, method="predict_proba", n_jobs=jobs),
        "cross_val_score/DecisionTreeClassifier": lambda jobs: cross_val_score(
            DecisionTreeClassifier(max_depth=4, random_state=42), x2raw, y2,
            cv=stratified, scoring="accuracy", n_jobs=jobs),
        "fit/GridSearchCV": lambda jobs: GridSearchCV(
            DecisionTreeClassifier(random_state=42), {"max_depth": [2, 4]},
            cv=stratified, scoring="accuracy", n_jobs=jobs).fit(x2raw, y2),
        "fit/RidgeCV": lambda jobs: RidgeCV().fit(design, y1),
        "fit/StackingClassifier": lambda jobs: stack(jobs).fit(x2, y2),
        "fit_transform/TargetEncoder": lambda jobs: TargetEncoder(target_type="continuous", random_state=42).fit_transform(s6e1[TEXT], y1),
        "fit/Pipeline(TargetEncoder,Ridge)": lambda jobs: pipe().fit(x1, y1),
        "fit_transform/KBinsDiscretizer": lambda jobs: KBinsDiscretizer(encode="onehot-dense", random_state=42).fit_transform(s6e1[NUMERIC]),
        "fit_transform/QuantileTransformer": lambda jobs: QuantileTransformer(random_state=42).fit_transform(s6e1[NUMERIC]),
        "fit_transform/CountEncoder": lambda jobs: count_encode(),
        "fit/ExtraTreesRegressor": lambda jobs: ExtraTreesRegressor(n_estimators=10, n_jobs=jobs, random_state=42).fit(codes, y1),
        "fit/ExtraTreesClassifier": lambda jobs: ExtraTreesClassifier(n_estimators=10, n_jobs=jobs, random_state=42).fit(x2raw, y2),
    }
    filters = sys.argv[2:]
    print(f"median of {repeats} runs", file=sys.stderr)
    print(f"{'bench':<44} {'1 thread':>10} {'all cores':>10}", file=sys.stderr)
    for name, work in works.items():
        if not wanted(name) or filters and not any(pattern in name for pattern in filters):
            continue
        with threadpool_limits(limits=1):
            one: float = float("nan") if os.environ.get("QUICK") else median_ms(lambda: work(1), repeats)
        many: float = median_ms(lambda: work(-1), repeats)
        print(f"{name:<44} {one:>8.1f}ms {many:>8.1f}ms", file=sys.stderr)


if __name__ == "__main__":
    main()
