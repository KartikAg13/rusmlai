"""Python's side of `benches/features.rs`: python3 benches/python/features.py [repeats]

The features of 2026-12-22 and 23, like for like: the same rows, columns, settings and calls as the
Rust bench, each named as its criterion bench. The median of `repeats` runs (10 by default) after a
warm-up, on one thread and on all cores. rusmlai's rows with no twin here: `shap/LinearExplainer`
and `chart/beeswarm` (they need the `shap` package) and `chart/scree_plot`. The SHAP values of the
trees are XGBoost's and LightGBM's own. `BENCH_ROWS=2000` cuts every table, to try the file.
"""

import io
import os
import sys

import numpy as np
import pandas as pd
import skops.io
import xgboost
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMRanker, LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import DecisionBoundaryDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LearningCurveDisplay,
    RandomizedSearchCV,
    RepeatedKFold,
    ShuffleSplit,
    TimeSeriesSplit,
    learning_curve,
    validation_curve,
)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRanker, XGBRegressor

from common import NUMERIC, ROOT, TEXT, median_ms, plt, wanted

HEART = "Heart Disease"
QUERY = 100
ALL = os.cpu_count()
OUT = ROOT / "target/tmp/features-python"


def source(name: str) -> pd.DataFrame:
    rows = int(os.environ["BENCH_ROWS"]) if "BENCH_ROWS" in os.environ else None
    return pd.read_csv(ROOT / f"tests/fixtures/{name}/train.csv").drop(columns=["id"]).head(rows)


def svg(display) -> bytes:
    out = io.BytesIO()
    display.figure_.savefig(out, format="svg")
    plt.close(display.figure_)
    return out.getvalue()


def main() -> None:
    repeats: int = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    OUT.mkdir(parents=True, exist_ok=True)
    s6e1, s6e2 = source("s6e1"), source("s6e2")
    x = np.hstack([OrdinalEncoder().fit_transform(s6e1[TEXT]), s6e1[NUMERIC].to_numpy(dtype=np.float64)])[:100_000]
    y = s6e1["exam_score"].to_numpy(dtype=np.float64)[:100_000]
    names = TEXT + NUMERIC
    works = {}

    # Queries of 100 rows; the label is the score's fifth, 0 to 4.
    label = np.clip(y // 20, 0, 4).astype(np.int64)
    query = np.arange(len(y)) // QUERY
    group = np.bincount(query)
    ndcg = lambda scores: ndcg_score(label.reshape(-1, QUERY), scores.reshape(-1, QUERY))
    xgb_ranker = lambda jobs: XGBRanker(n_jobs=jobs).fit(x, label, qid=query)
    lgbm_ranker = lambda jobs: LGBMRanker(n_jobs=jobs, verbose=-1).fit(x, label, group=group)
    xr, lr = xgb_ranker(ALL), lgbm_ranker(ALL)
    ranked = xr.predict(x)
    print(f"XGBRanker: train score {ndcg(ranked):.6f}\nLGBMRanker: train score {ndcg(lr.predict(x)):.6f}", file=sys.stderr)
    works |= {
        "fit/XGBRanker": xgb_ranker,
        "fit/LGBMRanker": lgbm_ranker,
        "predict/XGBRanker": lambda jobs: xr.set_params(n_jobs=jobs).predict(x),
        "predict/LGBMRanker": lambda jobs: lr.predict(x, num_threads=jobs),
        "metric/ndcg_score": lambda jobs: ndcg(ranked),
    }

    signs = [int(n in ("study_hours", "class_attendance")) for n in names]
    modes = {
        "XGBRegressor/dart": lambda jobs: XGBRegressor(booster="dart", rate_drop=0.1, n_jobs=jobs),
        "LGBMRegressor/dart": lambda jobs: LGBMRegressor(boosting_type="dart", n_jobs=jobs, verbose=-1),
        "LGBMRegressor/goss": lambda jobs: LGBMRegressor(data_sample_strategy="goss", n_jobs=jobs, verbose=-1),
        "LGBMRegressor/rf": lambda jobs: LGBMRegressor(boosting_type="rf", subsample=0.8, subsample_freq=1, n_jobs=jobs, verbose=-1),
        "XGBRegressor/monotone_constraints": lambda jobs: XGBRegressor(monotone_constraints=tuple(signs), n_jobs=jobs),
        "LGBMRegressor/interaction_constraints": lambda jobs: LGBMRegressor(
            interaction_constraints=[list(range(len(TEXT))), list(range(len(TEXT), len(names)))], n_jobs=jobs, verbose=-1),
        "HistGradientBoostingRegressor/monotonic_cst": lambda jobs: HistGradientBoostingRegressor(
            early_stopping=False, monotonic_cst=signs, random_state=42),
    }
    for name, make in modes.items():
        print(f"{name}: train score {make(ALL).fit(x, y).score(x, y):.6f}", file=sys.stderr)
        works[f"fit/{name}"] = lambda jobs, m=make: m(jobs).fit(x, y)

    some, more = x[:10_000], (x[:20_000], y[:20_000])
    booster, lgbm = XGBRegressor().fit(x, y).get_booster(), LGBMRegressor(verbose=-1).fit(x, y)
    hgb = HistGradientBoostingRegressor(early_stopping=False, random_state=42).fit(x, y)

    def xgb_shap(jobs: int):
        booster.set_param({"nthread": jobs})
        return booster.predict(xgboost.DMatrix(some, nthread=jobs), pred_contribs=True)

    lgbm_shap = lambda jobs: lgbm.predict(some, pred_contrib=True, num_threads=jobs)
    importance = lambda jobs: permutation_importance(hgb, *more, scoring="r2", n_repeats=5, random_state=42, n_jobs=jobs)
    hours = names.index("study_hours")
    print(f"shap: mean |study_hours| XGBRegressor {np.abs(xgb_shap(ALL)[:, hours]).mean():.6f}, "
          f"LGBMRegressor {np.abs(lgbm_shap(ALL)[:, hours]).mean():.6f}", file=sys.stderr)
    print(f"permutation_importance: {importance(1).importances_mean.round(4).tolist()}", file=sys.stderr)
    works |= {"shap/XGBRegressor": xgb_shap, "shap/LGBMRegressor": lgbm_shap, "permutation_importance": importance}

    folds = KFold(5)
    search = lambda jobs: RandomizedSearchCV(
        DecisionTreeRegressor(random_state=42), {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [1, 10, 100]},
        n_iter=5, cv=folds, scoring="r2", random_state=42, n_jobs=jobs).fit(x, y)
    learned = lambda jobs: learning_curve(
        DecisionTreeRegressor(max_depth=8, random_state=42), x, y,
        train_sizes=[0.1, 0.325, 0.55, 0.775, 1.0], cv=folds, scoring="r2", n_jobs=jobs)
    valid = lambda jobs: validation_curve(
        DecisionTreeRegressor(random_state=42), x, y, param_name="max_depth", param_range=[2, 4, 6, 8],
        cv=folds, scoring="r2", n_jobs=jobs)
    best, curve = search(ALL), learned(ALL)
    tried = best.cv_results_
    print(f"RandomizedSearchCV: max_depth {tried['param_max_depth'].tolist()}, "
          f"min_samples_leaf {tried['param_min_samples_leaf'].tolist()}, best {best.best_score_:.6f}\n"
          f"learning_curve: {curve[0].tolist()}, last test {curve[2][4].round(6).tolist()}\n"
          f"validation_curve: last test {valid(ALL)[1][3].round(6).tolist()}", file=sys.stderr)
    works |= {
        "fit/RandomizedSearchCV": search,
        "learning_curve": learned,
        "chart/LearningCurveDisplay": lambda jobs: svg(LearningCurveDisplay(
            train_sizes=curve[0], train_scores=curve[1], test_scores=curve[2], score_name="r2").plot()),
        "validation_curve": valid,
    }

    numbers, heart = s6e2.drop(columns=[HEART]), s6e2[HEART]
    x2, y2 = numbers.to_numpy(dtype=np.float64), heart.to_numpy()
    text, internet = s6e1[TEXT].drop(columns=["internet_access"]), s6e1["internet_access"].to_numpy()

    # CategoricalNB takes codes: text becomes codes in the timing, as rusmlai's fit does.
    def categorical_fit(jobs: int):
        encoder = OrdinalEncoder()
        return encoder, CategoricalNB().fit(encoder.fit_transform(text), internet)

    gaussian, (encoder, categorical) = GaussianNB().fit(x2, y2), categorical_fit(1)
    print(f"GaussianNB: train score {gaussian.score(x2, y2):.6f}\n"
          f"CategoricalNB: train score {categorical.score(encoder.transform(text), internet):.6f}", file=sys.stderr)
    pca = lambda solver: PCA(n_components=5, svd_solver=solver, random_state=42).fit(x2)
    fitted = pca("auto")
    print(f"PCA: {fitted.explained_variance_ratio_.round(6).tolist()}\n"
          f"PCA/randomized: {pca('randomized').explained_variance_ratio_.round(6).tolist()}", file=sys.stderr)
    works |= {
        "fit/GaussianNB": lambda jobs: GaussianNB().fit(x2, y2),
        "fit/CategoricalNB": categorical_fit,
        "predict_proba/GaussianNB": lambda jobs: gaussian.predict_proba(x2),
        "predict_proba/CategoricalNB": lambda jobs: categorical.predict_proba(encoder.transform(text)),
        "fit/PCA": lambda jobs: pca("auto"),
        "transform/PCA": lambda jobs: fitted.transform(x2),
        "fit/PCA/randomized": lambda jobs: pca("randomized"),
    }
    for sampler in [RandomOverSampler, RandomUnderSampler]:
        resample = lambda jobs, s=sampler: s(random_state=42).fit_resample(numbers, heart)
        print(f"{sampler.__name__}: {len(resample(1)[0])} rows", file=sys.stderr)
        works[f"fit_resample/{sampler.__name__}"] = resample

    groups = np.arange(len(s6e1)) // QUERY
    works |= {
        "split/GroupKFold": lambda jobs: list(GroupKFold(5).split(s6e1, groups=groups)),
        "split/ShuffleSplit": lambda jobs: list(ShuffleSplit(5, test_size=0.2, random_state=42).split(s6e1)),
        "split/TimeSeriesSplit": lambda jobs: list(TimeSeriesSplit(5).split(s6e1)),
        "split/RepeatedKFold": lambda jobs: list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(s6e1)),
    }

    def warm_start(jobs: int):
        forest = RandomForestRegressor(n_estimators=5, warm_start=True, n_jobs=jobs, random_state=42).fit(x, y)
        return forest.set_params(n_estimators=10).fit(x, y)

    forest = RandomForestRegressor(n_estimators=10, n_jobs=-1, random_state=42).fit(x, y)
    works |= {
        "fit/RandomForestRegressor/warm_start": warm_start,
        "skops/RandomForestRegressor": lambda jobs: skops.io.dump(forest, OUT / "forest.skops"),
        "skops/HistGradientBoostingRegressor": lambda jobs: skops.io.dump(hgb, OUT / "hgb.skops"),
    }

    # The regions of a model of two features, with 1,000 rows on top, on both sides.
    plane, kind = s6e1[["study_hours", "class_attendance"]].head(1000), internet[:1000]
    logistic = LogisticRegression(solver="newton-cholesky").fit(plane, kind)

    def boundary(jobs: int) -> bytes:
        display = DecisionBoundaryDisplay.from_estimator(logistic, plane, response_method="predict_proba")
        display.ax_.scatter(plane.iloc[:, 0], plane.iloc[:, 1], c=kind == "yes", edgecolor="k")
        return svg(display)

    works["chart/DecisionBoundaryDisplay"] = boundary

    print(f"median of {repeats} runs", file=sys.stderr)
    print(f"{'bench':<56} {'1 thread':>10} {'all cores':>10}", file=sys.stderr)
    for name, work in works.items():
        if not wanted(name):
            continue
        with threadpool_limits(limits=1):
            one: float = median_ms(lambda: work(1), repeats)
        many: float = median_ms(lambda: work(ALL), repeats)
        print(f"{name:<56} {one:>8.2f}ms {many:>8.2f}ms", file=sys.stderr)


if __name__ == "__main__":
    main()
