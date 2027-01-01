"""scikit-learn's and pandas' side of `benches/coverage.rs`: python3 benches/python/coverage.py [repeats] [filters...]

The cases the benchmark audit of 2026-12-21 (Part 1A) found untimed, like for like: the same rows,
columns, settings and calls as the Rust bench, each named as its criterion bench. The median of
`repeats` runs (10 by default) after one warm-up run, on one thread (`threadpool_limits(1)`,
`n_jobs=1`) and on all cores (`n_jobs=os.cpu_count()`). Where a library has no threads, both
columns are the same code. pandas has no CountEncoder: `value_counts` and `map` stand in, as in
extras.py. Save and load are `joblib.dump` / `joblib.load`. The journal's `load_run` has no Python
counterpart and is not timed here. Fits start from tables with no stats on the Rust side, as
here; the ROC and precision-recall curves are thinned as rusmlai's (past 2,000 points), and the
prediction-error charts draw the same first 1,000 rows on both sides.
"""

import io
import os
import sys

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    Ridge,
    RidgeClassifier,
    RidgeCV,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PredictionErrorDisplay,
    confusion_matrix,
    f1_score,
    get_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor

from common import DPI, NUMERIC, ROOT, SIZE, TEXT, median_ms, plt, pr_display, roc_display, wanted

HEART = "Heart Disease"
ROWS = 100_000
ALL = os.cpu_count()
OUT = ROOT / "target/tmp/coverage-python"


def prep() -> ColumnTransformer:
    return ColumnTransformer([("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(sparse_output=False), TEXT)])


def counts(text: pd.DataFrame, normalize: bool = False) -> dict:
    return {c: text[c].value_counts(normalize=normalize) for c in text.columns}


def count_encode(text: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    return pd.DataFrame({c: text[c].map(fitted[c]) for c in text.columns})


def svg(display) -> bytes:
    out = io.BytesIO()
    display.figure_.savefig(out, format="svg")
    plt.close(display.figure_)
    return out.getvalue()


def every_type(works: dict, xr: np.ndarray, yr: np.ndarray, xc: np.ndarray, yc: np.ndarray) -> None:
    """coverage.rs's `every_type`, on the same 20,000 rows: save / load of each other model type,
    the classifiers' eval set, two more native exports, stacking's transform and a scorer.
    Python has no model journal, so `load_run` has no row here."""
    y01 = (yc == "Presence").astype(int)  # XGBoost takes classes 0 and 1
    reg = {
        "DummyRegressor": DummyRegressor(),
        "Ridge": Ridge(random_state=42),
        "Lasso": Lasso(random_state=42),
        "ElasticNet": ElasticNet(random_state=42),
        "RidgeCV": RidgeCV(),
        "ExtraTreesRegressor": ExtraTreesRegressor(n_estimators=10, random_state=42),
        "BaggingRegressor": BaggingRegressor(DecisionTreeRegressor(random_state=42), random_state=42),
    }
    clf = {
        "RidgeClassifier": RidgeClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(solver="newton-cholesky", random_state=42),
        "LogisticRegressionCV": LogisticRegressionCV(solver="newton-cholesky", scoring="accuracy", random_state=42),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=10, random_state=42),
        "ExtraTreesClassifier": ExtraTreesClassifier(n_estimators=10, random_state=42),
        "BaggingClassifier": BaggingClassifier(DecisionTreeClassifier(random_state=42), random_state=42),
        "AdaBoostClassifier": AdaBoostClassifier(random_state=42),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(early_stopping=False, random_state=42),
        "XGBClassifier": XGBClassifier(random_state=42),
        "LGBMClassifier": LGBMClassifier(random_state=42, verbose=-1),
        "CatBoostClassifier": CatBoostClassifier(iterations=100, verbose=0, random_seed=42, allow_writing_files=False),
    }
    fitted = {name: model.fit(xr, yr) for name, model in reg.items()}
    fitted |= {name: model.fit(xc, y01 if name == "XGBClassifier" else yc) for name, model in clf.items()}
    for name, model in fitted.items():
        path = OUT / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"{name}: {path.stat().st_size // 1000} kB", file=sys.stderr)
        works[f"save/{name}"] = lambda jobs, m=model, p=path: joblib.dump(m, p)
        works[f"load/{name}"] = lambda jobs, p=path: joblib.load(p)

    xt, yt, xe, ye = xc[:16_000], y01[:16_000], xc[16_000:], y01[16_000:]
    works |= {
        "fit_eval_set/XGBClassifier": lambda jobs: XGBClassifier(early_stopping_rounds=10, n_jobs=jobs).fit(
            xt, yt, eval_set=[(xe, ye)], verbose=False),
        "fit_eval_set/LGBMClassifier": lambda jobs: LGBMClassifier(n_jobs=jobs, verbose=-1).fit(
            xt, yt, eval_set=[(xe, ye)], callbacks=[early_stopping(10, verbose=False)]),
        "fit_eval_set/HistGradientBoostingClassifier": lambda jobs: HistGradientBoostingClassifier(
            early_stopping=True, random_state=42).fit(xt, yt, X_val=xe, y_val=ye),
    }
    lgbm, catboost = fitted["LGBMClassifier"], fitted["CatBoostClassifier"]
    works["export/LGBMClassifier"] = lambda jobs: lgbm.booster_.save_model(OUT / "lgbm-classifier.txt")
    works["export/CatBoostClassifier"] = lambda jobs: catboost.save_model(str(OUT / "catboost-classifier.json"), format="json")
    accuracy, logistic = get_scorer("accuracy"), fitted["LogisticRegression"]
    works["evaluate/LogisticRegression"] = lambda jobs: accuracy(logistic, xc, yc)

    regressors = StackingRegressor(
        [("ridge", Ridge()), ("tree", DecisionTreeRegressor(max_depth=8, random_state=42))]).fit(xr, yr)
    classifiers = StackingClassifier(
        [("logistic", LogisticRegression(solver="newton-cholesky")),
         ("tree", DecisionTreeClassifier(max_depth=8, random_state=42))]).fit(xc, yc)
    works["transform/StackingRegressor"] = lambda jobs: regressors.transform(xr)
    works["transform/StackingClassifier"] = lambda jobs: classifiers.transform(xc)


def main() -> None:
    repeats: int = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    OUT.mkdir(parents=True, exist_ok=True)
    raw1: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv")
    s6e1: pd.DataFrame = raw1.drop(columns=["id"])
    s6e2: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
    text, numbers, y1 = s6e1[TEXT], s6e1[NUMERIC], s6e1["exam_score"].to_numpy(dtype=np.float64)
    x1 = s6e1.drop(columns=["exam_score"])
    names2 = [c for c in s6e2.columns if c != HEART]
    x2raw, y2 = s6e2[names2].to_numpy(dtype=np.float64), s6e2[HEART].to_numpy()
    works = {}

    # Transformers: fit and transform apart, and their other settings.
    te = TargetEncoder(target_type="continuous", random_state=42).fit(text, y1)
    kbins = KBinsDiscretizer(encode="onehot-dense", random_state=42).fit(numbers)
    quantile = QuantileTransformer(random_state=42).fit(numbers)
    fitted_counts = counts(text)
    gaps = raw1.copy()
    gaps.loc[gaps["id"] % 10 == 0, NUMERIC] = np.nan
    gaps = gaps[NUMERIC]
    ct = prep().fit(s6e1)
    works |= {
        "preprocess/fit/TargetEncoder": lambda jobs: TargetEncoder(target_type="continuous", random_state=42).fit(text, y1),
        "preprocess/transform/TargetEncoder": lambda jobs: te.transform(text),
        "preprocess/fit_transform/TargetEncoder/binary": lambda jobs: TargetEncoder(target_type="binary", random_state=42).fit_transform(
            text.drop(columns=["internet_access"]), text["internet_access"]),
        "preprocess/fit_transform/TargetEncoder/multiclass": lambda jobs: TargetEncoder(target_type="multiclass", random_state=42).fit_transform(
            text.drop(columns=["exam_difficulty"]), text["exam_difficulty"]),
        "preprocess/fit/KBinsDiscretizer": lambda jobs: KBinsDiscretizer(encode="onehot-dense", random_state=42).fit(numbers),
        "preprocess/transform/KBinsDiscretizer": lambda jobs: kbins.transform(numbers),
        "preprocess/fit/QuantileTransformer": lambda jobs: QuantileTransformer(random_state=42).fit(numbers),
        "preprocess/transform/QuantileTransformer": lambda jobs: quantile.transform(numbers),
        "preprocess/fit/CountEncoder": lambda jobs: counts(text),
        "preprocess/transform/CountEncoder": lambda jobs: count_encode(text, fitted_counts),
        "preprocess/fit_transform/KBinsDiscretizer/ordinal": lambda jobs: KBinsDiscretizer(encode="ordinal", random_state=42).fit_transform(numbers),
        "preprocess/fit_transform/KBinsDiscretizer/uniform": lambda jobs: KBinsDiscretizer(
            encode="onehot-dense", strategy="uniform", random_state=42).fit_transform(numbers),
        "preprocess/fit_transform/KBinsDiscretizer/kmeans": lambda jobs: KBinsDiscretizer(
            encode="onehot-dense", strategy="kmeans", random_state=42).fit_transform(numbers),
        "preprocess/fit_transform/QuantileTransformer/normal": lambda jobs: QuantileTransformer(
            output_distribution="normal", random_state=42).fit_transform(numbers),
        "preprocess/fit_transform/CountEncoder/normalize": lambda jobs: count_encode(text, counts(text, normalize=True)),
        "preprocess/fit_transform/SimpleImputer/nulls/mean": lambda jobs: SimpleImputer().fit_transform(gaps),
        "preprocess/fit_transform/SimpleImputer/nulls/median": lambda jobs: SimpleImputer(strategy="median").fit_transform(gaps),
        "preprocess/fit_transform/SimpleImputer/nulls/constant": lambda jobs: SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(gaps),
        "preprocess/fit_transform/SimpleImputer/nulls/add_indicator": lambda jobs: SimpleImputer(add_indicator=True).fit_transform(gaps),
        "preprocess/get_feature_names_out/column_transformer": lambda jobs: ct.get_feature_names_out(),
    }

    # Pipelines from the raw table: a Ridge regressor and a logistic classifier.
    def regressor() -> Pipeline:
        return Pipeline([("prep", prep()), ("model", Ridge())])

    def classifier() -> Pipeline:
        return Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), names2)])),
                         ("model", LogisticRegression(solver="newton-cholesky"))])

    ridge = regressor().fit(x1, y1)
    print(f"Pipeline(Ridge): train r2 {ridge.score(x1, y1):.6f}", file=sys.stderr)
    logistic_pipe = classifier().fit(s6e2[names2], y2)
    print(f"Pipeline(LogisticRegression): train accuracy {logistic_pipe.score(s6e2[names2], y2):.6f}", file=sys.stderr)
    works |= {
        "pipeline/fit/Ridge": lambda jobs: regressor().fit(x1, y1),
        "pipeline/predict/Ridge": lambda jobs: ridge.predict(x1),
        "pipeline/score/Ridge": lambda jobs: ridge.score(x1, y1),
        "pipeline/fit/LogisticRegression": lambda jobs: classifier().fit(s6e2[names2], y2),
        "pipeline/predict/LogisticRegression": lambda jobs: logistic_pipe.predict(s6e2[names2]),
        "pipeline/predict_proba/LogisticRegression": lambda jobs: logistic_pipe.predict_proba(s6e2[names2]),
        "pipeline/score/LogisticRegression": lambda jobs: logistic_pipe.score(s6e2[names2], y2),
    }

    # Three classes: S6E1's exam difficulty against itself moved up one row.
    y = s6e1["exam_difficulty"].to_numpy()
    moved = np.roll(y, -1)
    for average in ["macro", "micro", "weighted"]:
        works |= {
            f"metric/precision_score/{average}": lambda jobs, a=average: precision_score(y, moved, average=a),
            f"metric/recall_score/{average}": lambda jobs, a=average: recall_score(y, moved, average=a),
            f"metric/f1_score/{average}": lambda jobs, a=average: f1_score(y, moved, average=a),
        }
    works["metric/confusion_matrix/normalize"] = lambda jobs: confusion_matrix(y, moved, normalize="true")

    # Model charts: actual_vs_predicted to an SVG, and each display to a 2x PNG from a figure
    # built first.
    x2 = StandardScaler().fit_transform(x2raw)
    logistic = LogisticRegression(solver="newton-cholesky").fit(x2, y2)
    score, predicted = logistic.predict_proba(x2)[:, 1], logistic.predict(x2)
    design = np.hstack([StandardScaler().fit_transform(numbers.to_numpy(dtype=np.float64)), OneHotEncoder(sparse_output=False).fit_transform(text)])
    fitted = LinearRegression().fit(design, y1).predict(design)
    works["chart/PredictionErrorDisplay/actual_vs_predicted"] = lambda jobs: svg(PredictionErrorDisplay.from_predictions(
        y1[:1000], fitted[:1000], kind="actual_vs_predicted", subsample=None))
    displays = {
        "ConfusionMatrixDisplay": ConfusionMatrixDisplay.from_predictions(y2, predicted),
        "RocCurveDisplay": roc_display(y2, score, "Presence"),
        "PrecisionRecallDisplay": pr_display(y2, score, "Presence"),
        "CalibrationDisplay": CalibrationDisplay.from_predictions(y2, score, n_bins=10, pos_label="Presence"),
        "PredictionErrorDisplay": PredictionErrorDisplay.from_predictions(y1[:1000], fitted[:1000], subsample=None),
    }
    for name, display in displays.items():
        display.figure_.set_size_inches(SIZE)
        works[f"chart_png/{name}"] = lambda jobs, f=display.figure_, n=name: f.savefig(OUT / f"{n}.png", dpi=DPI)

    # Models on S6E1's first 100,000 rows, text as ordinal codes.
    codes = np.hstack([OrdinalEncoder().fit_transform(s6e1[TEXT]), numbers.to_numpy(dtype=np.float64)])[:ROWS]
    yr = y1[:ROWS]
    xt, yt, xe, ye = codes[:80_000], yr[:80_000], codes[80_000:], yr[80_000:]
    kfold = KFold(5)
    stratified = StratifiedKFold(5, shuffle=True, random_state=42)
    works |= {
        "fit_eval_set/XGBRegressor": lambda jobs: XGBRegressor(early_stopping_rounds=10, n_jobs=jobs).fit(
            xt, yt, eval_set=[(xe, ye)], verbose=False),
        "fit_eval_set/LGBMRegressor": lambda jobs: LGBMRegressor(n_jobs=jobs, verbose=-1).fit(
            xt, yt, eval_set=[(xe, ye)], callbacks=[early_stopping(10, verbose=False)]),
        "fit_eval_set/HistGradientBoostingRegressor": lambda jobs: HistGradientBoostingRegressor(
            early_stopping=True, random_state=42).fit(xt, yt, X_val=xe, y_val=ye),
        "fit/HistGradientBoostingRegressor/early_stopping": lambda jobs: HistGradientBoostingRegressor(
            early_stopping=True, random_state=42).fit(codes, yr),
    }
    for loss in ["absolute_error", "quantile", "poisson", "gamma"]:
        works[f"fit/HistGradientBoostingRegressor/{loss}"] = lambda jobs, l=loss: HistGradientBoostingRegressor(
            loss=l, quantile=0.5 if l == "quantile" else None, early_stopping=False, random_state=42).fit(codes, yr)
    for objective in ["reg:absoluteerror", "reg:quantileerror", "reg:pseudohubererror", "count:poisson", "reg:gamma", "reg:tweedie"]:
        works[f"fit/XGBRegressor/{objective}"] = lambda jobs, o=objective: XGBRegressor(
            objective=o, n_jobs=jobs, **({"quantile_alpha": 0.5} if o == "reg:quantileerror" else {})).fit(codes, yr)  # rusmlai's default 0.5; XGBoost has none
    for objective in ["regression_l1", "huber", "fair", "quantile", "mape", "poisson", "gamma", "tweedie"]:
        works[f"fit/LGBMRegressor/{objective}"] = lambda jobs, o=objective: LGBMRegressor(objective=o, n_jobs=jobs, verbose=-1).fit(codes, yr)
    works |= {
        "fit/RandomForestRegressor/oob_score": lambda jobs: RandomForestRegressor(
            n_estimators=10, oob_score=True, n_jobs=jobs, random_state=42).fit(codes, yr),
        "fit/ExtraTreesRegressor/oob_score": lambda jobs: ExtraTreesRegressor(
            n_estimators=10, bootstrap=True, oob_score=True, n_jobs=jobs, random_state=42).fit(codes, yr),
        "fit/BaggingRegressor(LinearRegression)": lambda jobs: BaggingRegressor(
            LinearRegression(), n_estimators=10, n_jobs=jobs, random_state=42).fit(codes, yr),
        "fit/StackingRegressor/passthrough": lambda jobs: StackingRegressor(
            [("ridge", Ridge()), ("tree", DecisionTreeRegressor(max_depth=8, random_state=42))],
            passthrough=True, n_jobs=jobs).fit(codes, yr),
        "oof/LinearRegression": lambda jobs: cross_val_predict(LinearRegression(), codes, yr, cv=kfold, n_jobs=jobs),
        "oof/HistGradientBoostingRegressor": lambda jobs: cross_val_predict(
            HistGradientBoostingRegressor(random_state=42), codes, yr, cv=kfold, n_jobs=jobs),
        "oof/LogisticRegression/multiclass": lambda jobs: cross_val_predict(
            LogisticRegression(solver="newton-cholesky"), numbers[:ROWS], y[:ROWS], cv=stratified,
            method="predict_proba", n_jobs=jobs),
        "split/StratifiedKFold/multiclass": lambda jobs: list(stratified.split(numbers, y)),
    }
    xh, yh = x2raw[:ROWS], y2[:ROWS]
    search = GridSearchCV(DecisionTreeClassifier(random_state=42), {"max_depth": [2, 4]}, cv=stratified, scoring="accuracy").fit(xh, yh)
    works |= {
        "GridSearchCV/predict": lambda jobs: search.predict(xh),
        "GridSearchCV/predict_proba": lambda jobs: search.predict_proba(xh),
        "GridSearchCV/score": lambda jobs: search.score(xh, yh),
    }

    # Save and load with joblib, and XGBoost's JSON of a classifier.
    models = {
        "Pipeline(Ridge)": ridge,
        "LinearRegression": LinearRegression().fit(codes, yr),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42).fit(codes, yr),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(random_state=42).fit(codes, yr),
        "LGBMRegressor": LGBMRegressor(verbose=-1).fit(codes, yr),
        "CatBoostRegressor": CatBoostRegressor(iterations=100, verbose=0, random_seed=42, allow_writing_files=False).fit(codes, yr),
    }
    for name, model in models.items():
        path = OUT / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"{name}: {path.stat().st_size // 1000} kB", file=sys.stderr)
        works[f"save/{name}"] = lambda jobs, m=model, p=path: joblib.dump(m, p)
        works[f"load/{name}"] = lambda jobs, p=path: joblib.load(p)
    xgb = XGBClassifier().fit(xh, (yh == "Presence").astype(int))
    works["export/XGBClassifier"] = lambda jobs: xgb.save_model(OUT / "xgb-classifier.json")
    every_type(works, codes[:20_000], yr[:20_000], x2raw[:20_000], y2[:20_000])

    filters = sys.argv[2:]
    print(f"median of {repeats} runs", file=sys.stderr)
    print(f"{'bench':<56} {'1 thread':>10} {'all cores':>10}", file=sys.stderr)
    for name, work in works.items():
        if not wanted(name) or filters and not any(pattern in name for pattern in filters):
            continue
        with threadpool_limits(limits=1):
            one: float = float("nan") if os.environ.get("QUICK") else median_ms(lambda: work(1), repeats)
        many: float = median_ms(lambda: work(ALL), repeats)
        print(f"{name:<56} {one:>8.1f}ms {many:>8.1f}ms", file=sys.stderr)


if __name__ == "__main__":
    main()
