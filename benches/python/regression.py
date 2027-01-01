"""Python's side of the regression bench (benches/run.sh): every rusmlai
regressor's counterpart, trained on Kaggle S6E1 (`exam_score`).

    python3 benches/python/regression.py prep                    # writes the shared inputs, once
    python3 benches/python/regression.py run MODEL THREADS OUT   # THREADS: 1 or all

`prep` splits S6E1 (`id` ending in 0 or 5 held out: 504,000 train rows, 126,000 test rows) and
writes three inputs as Parquet to target/bench-regression/, so rusmlai (benches/programs/bench_regression.rs)
reads the very same rows and columns:

- `onehot`: the 4 numbers and the 7 text columns one-hot (every category kept), for the linear
  models, as a scikit-learn user would feed them;
- `codes`: the 4 numbers and the 7 text columns as ordinal codes (categories sorted), for the trees,
  the forests, bagging and stacking;
- `text`: the 4 numbers and the 7 text columns as text, which the boosters take as categories
  (pandas `category` for scikit-learn, XGBoost and LightGBM, converted inside every timed call,
  as rusmlai encodes there; `cat_features` for CatBoost).

`run` times one model: a first fit (the "cold" fit, also a warm-up), then 3 more if it took
under 20 s, 2 more under 2 minutes, else none (`BENCH_REPEATS` overrides it). Each fit is followed by
separately timed `predict` and `score` calls on the test rows. The JSON records the times, test R²,
RMSE and settings. One thread is `n_jobs=1` / `thread_count=1` with
BLAS and OpenMP limited to 1 (`threadpool_limits`); all cores is `n_jobs=-1` / `thread_count=-1`.
Settings are each library's defaults, except: `random_state=42` everywhere (rusmlai's default),
10 trees in `RandomForestRegressor` and `ExtraTreesRegressor` (100 full trees of scikit-learn do not
fit in 12 GB), and `early_stopping=False` in `HistGradientBoostingRegressor` (its default draws the
validation rows without a seed), and `max_ctr_complexity=1` in `CatBoostRegressor` (rusmlai builds
no combinations of categories yet, so CatBoost builds none either).
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
DATA: Path = ROOT / "target" / "bench-regression"
TARGET: str = "exam_score"
NUMERIC: list[str] = ["age", "study_hours", "class_attendance", "sleep_hours"]
TEXT: list[str] = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"]
SEED: int = 42
# Which input each model reads (the same table as in benches/programs/bench_regression.rs).
INPUT: dict[str, str] = {
    "DummyRegressor": "onehot",
    "LinearRegression": "onehot",
    "Ridge": "onehot",
    "Lasso": "onehot",
    "ElasticNet": "onehot",
    "RidgeCV": "onehot",
    "DecisionTreeRegressor": "codes",
    "RandomForestRegressor": "codes",
    "ExtraTreesRegressor": "codes",
    "BaggingRegressor": "codes",
    "StackingRegressor": "codes",
    "HistGradientBoostingRegressor": "text",
    "XGBRegressor": "text",
    "LGBMRegressor": "text",
    "CatBoostRegressor": "text",
}


def prep() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    raw: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv")
    held: pd.Series = raw["id"] % 5 == 0
    raw = raw.drop(columns=["id"])
    for c in TEXT:
        raw[c] = raw[c].astype(str)
    cats: dict[str, list[str]] = {c: sorted(raw[c].unique()) for c in TEXT}
    onehot: pd.DataFrame = raw[NUMERIC].astype(float)
    for c in TEXT:
        for k in cats[c]:
            onehot[f"{c}_{k}"] = (raw[c] == k).astype(float)
    codes: pd.DataFrame = raw[NUMERIC].astype(float)
    for c in TEXT:
        codes[c] = raw[c].map({k: float(i) for i, k in enumerate(cats[c])})
    text: pd.DataFrame = raw[NUMERIC + TEXT].copy()
    for name, table in [("onehot", onehot), ("codes", codes), ("text", text)]:
        table = table.assign(**{TARGET: raw[TARGET].astype(float)})
        table[~held].to_parquet(DATA / f"{name}_train.parquet", index=False)
        table[held].to_parquet(DATA / f"{name}_test.parquet", index=False)
        print(f"{name}: {table.shape[1] - 1} features, {(~held).sum()} train rows, {held.sum()} test rows")


def make(name: str, jobs: int):
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import (
        BaggingRegressor,
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
        StackingRegressor,
    )
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, RidgeCV
    from sklearn.tree import DecisionTreeRegressor

    match name:
        case "DummyRegressor":
            return DummyRegressor()
        case "LinearRegression":
            return LinearRegression(n_jobs=jobs)
        case "Ridge":
            return Ridge(random_state=SEED)
        case "Lasso":
            return Lasso(random_state=SEED)
        case "ElasticNet":
            return ElasticNet(random_state=SEED)
        case "RidgeCV":
            return RidgeCV()
        case "DecisionTreeRegressor":
            return DecisionTreeRegressor(random_state=SEED)
        case "RandomForestRegressor":
            return RandomForestRegressor(n_estimators=10, n_jobs=jobs, random_state=SEED)
        case "ExtraTreesRegressor":
            return ExtraTreesRegressor(n_estimators=10, n_jobs=jobs, random_state=SEED)
        case "BaggingRegressor":
            return BaggingRegressor(DecisionTreeRegressor(random_state=SEED), n_jobs=jobs, random_state=SEED)
        case "StackingRegressor":
            return StackingRegressor(
                [("ridge", Ridge(random_state=SEED)),
                 ("hgb", HistGradientBoostingRegressor(early_stopping=False, random_state=SEED))],
                n_jobs=jobs,
            )
        case "HistGradientBoostingRegressor":
            return HistGradientBoostingRegressor(early_stopping=False, random_state=SEED)
        case "XGBRegressor":
            from xgboost import XGBRegressor

            return XGBRegressor(enable_categorical=True, n_jobs=jobs, random_state=SEED)
        case "LGBMRegressor":
            from lightgbm import LGBMRegressor

            return LGBMRegressor(n_jobs=jobs, random_state=SEED, verbose=-1)
        case "CatBoostRegressor":
            from catboost import CatBoostRegressor

            # rusmlai builds no combinations of categories, so neither does CatBoost here.
            return CatBoostRegressor(cat_features=TEXT, max_ctr_complexity=1, thread_count=jobs, random_seed=SEED, verbose=False, allow_writing_files=False)
    raise SystemExit(f"unknown model {name}")


def load(name: str, part: str) -> tuple[pd.DataFrame, pd.Series]:
    table: pd.DataFrame = pd.read_parquet(DATA / f"{INPUT[name]}_{part}.parquet")
    y: pd.Series = table.pop(TARGET)
    return table, y


def coded(table: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    """`table` with its text columns as the pandas categories `kinds`. Called inside every timed
    call, because rusmlai encodes its text columns inside `fit` and each predict."""
    return table.astype(kinds) if kinds else table


def run(name: str, threads: str, out: str) -> None:
    from sklearn.metrics import r2_score, root_mean_squared_error
    from threadpoolctl import threadpool_limits

    jobs: int = 1 if threads == "1" else -1
    limits = threadpool_limits(1) if threads == "1" else None
    x, y = load(name, "train")
    xt, yt = load(name, "test")
    template = make(name, jobs)
    # CatBoost takes text itself; the other boosters take pandas categories.
    encode: list[str] = TEXT if INPUT[name] == "text" and name != "CatBoostRegressor" else []
    fits: list[float] = []
    predicts: list[float] = []
    scores: list[float] = []
    repeats: int = 0
    prediction = None
    while len(fits) <= repeats:
        model = make(name, jobs)  # not clone(): it refuses CatBoost's cat_features
        start: float = time.perf_counter()
        table: pd.DataFrame = coded(x, dict.fromkeys(encode, "category"))
        model.fit(table, y)
        fits.append(time.perf_counter() - start)
        # The categories fit found: one code per category on the train and test rows.
        kinds: dict = {c: table[c].dtype for c in encode}
        start = time.perf_counter()
        prediction = model.predict(coded(xt, kinds))
        predicts.append(time.perf_counter() - start)
        start = time.perf_counter()
        model.score(coded(xt, kinds), yt)
        scores.append(time.perf_counter() - start)
        if len(fits) == 1:
            repeats = int(os.environ.get("BENCH_REPEATS", 3 if fits[0] < 20 else 2 if fits[0] < 120 else 0))
        print(f"{name} [{threads}] fit {fits[-1]:.3f} s, predict {predicts[-1]:.3f} s", file=sys.stderr)
    import sklearn

    result: dict = {
        "side": "python",
        "model": name,
        "threads": threads,
        "input": INPUT[name],
        "train_rows": len(x),
        "test_rows": len(xt),
        "features": x.shape[1],
        "cold_fit_seconds": fits[0],
        "fit_seconds": float(np.median(fits[1:] or fits)),
        "predict_seconds": float(np.median(predicts[1:] or predicts)),
        "score_seconds": float(np.median(scores[1:] or scores)),
        "fits": fits,
        "predicts": predicts,
        "scores": scores,
        "r2": float(r2_score(yt, prediction)),
        "rmse": float(root_mean_squared_error(yt, prediction)),
        "params": {k: repr(v) for k, v in template.get_params(deep=False).items()},
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__},
        "cpus": os.cpu_count(),
    }
    for lib in ["xgboost", "lightgbm", "catboost"]:
        try:
            result["versions"][lib] = __import__(lib).__version__
        except ImportError:
            pass
    Path(out).write_text(json.dumps(result, indent=2))
    del limits


if __name__ == "__main__":
    if sys.argv[1:2] == ["prep"]:
        prep()
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 5:
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
