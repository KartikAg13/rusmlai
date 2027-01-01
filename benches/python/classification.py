"""Python's side of the classification bench (benches/run.sh): every rusmlai classifier's
counterpart, on Kaggle S6E12 (binary: `attrition`) and S6E4 (multiclass: `Irrigation_Need`).

    python3 benches/python/classification.py prep                            # the shared inputs, once
    python3 benches/python/classification.py run DATASET MODEL THREADS OUT   # DATASET: binary or multiclass

Built like benches/python/regression.py. `prep` holds out the rows whose `id` ends in 0 or 5 and
writes three inputs per dataset as Parquet to target/bench-classification/{dataset}/, so rusmlai
(benches/programs/bench_classification.rs) reads the very same rows: `onehot` (numbers, then each text
column one-hot) for the linear models, `codes` (text columns as sorted ordinal codes) for the
trees, forests, bagging, AdaBoost and stacking, `text` for the boosters (categories: pandas
`category` for scikit-learn, XGBoost and LightGBM, converted inside every timed call, as rusmlai
encodes there; `cat_features` for CatBoost). The target is text on both sides, so both predict labels, not codes. XGBoost takes only 0..k-1, the class's
place in sorted order, so its twin encodes inside the timed `fit` and decodes inside the timed
`predict` and `score`.

`run` times one model: a cold fit, then 3 more fits (2 past 20 s, none past 2 minutes;
`BENCH_REPEATS` overrides it). Each fit is followed by separately timed `predict`, `score`,
and, where available, `predict_proba` and `decision_function` calls on the test rows. It writes
the medians, test accuracy, log loss (models with probabilities) and binary ROC AUC.
Settings are each library's defaults, except, as in the regression bench: `random_state=42`,
10 trees in the forests, `early_stopping=False` in `HistGradientBoostingClassifier` and
`max_ctr_complexity=1` in CatBoost. Logistic estimators use Newton–Cholesky to match rusmlai.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
SEED: int = 42
DATASETS: dict[str, tuple[str, str]] = {"binary": ("s6e12", "attrition"), "multiclass": ("s6e4", "Irrigation_Need")}
INPUT: dict[str, str] = {
    "LogisticRegression": "onehot",
    "LogisticRegressionCV": "onehot",
    "RidgeClassifier": "onehot",
    "DecisionTreeClassifier": "codes",
    "RandomForestClassifier": "codes",
    "ExtraTreesClassifier": "codes",
    "BaggingClassifier": "codes",
    "AdaBoostClassifier": "codes",
    "StackingClassifier": "codes",
    "HistGradientBoostingClassifier": "text",
    "XGBClassifier": "text",
    "LGBMClassifier": "text",
    "CatBoostClassifier": "text",
}


def data(dataset: str) -> Path:
    return ROOT / "target" / "bench-classification" / dataset


def prep() -> None:
    for dataset, (folder, target) in DATASETS.items():
        data(dataset).mkdir(parents=True, exist_ok=True)
        raw: pd.DataFrame = pd.read_csv(ROOT / f"tests/fixtures/{folder}/train.csv")
        held: pd.Series = raw["id"] % 5 == 0
        y: pd.Series = raw.pop(target).astype(str)
        raw = raw.drop(columns=["id"])
        text: list[str] = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
        numeric: list[str] = [c for c in raw.columns if c not in text]
        for c in text:
            raw[c] = raw[c].astype(str)
        cats: dict[str, list[str]] = {c: sorted(raw[c].unique()) for c in text}
        onehot: pd.DataFrame = raw[numeric].astype(float)
        for c in text:
            for k in cats[c]:
                onehot[f"{c}_{k}"] = (raw[c] == k).astype(float)
        codes: pd.DataFrame = raw[numeric].astype(float)
        for c in text:
            codes[c] = raw[c].map({k: float(i) for i, k in enumerate(cats[c])})
        for name, table in [("onehot", onehot), ("codes", codes), ("text", raw[numeric + text].copy())]:
            table = table.assign(**{target: y})
            table[~held].to_parquet(data(dataset) / f"{name}_train.parquet", index=False)
            table[held].to_parquet(data(dataset) / f"{name}_test.parquet", index=False)
            print(f"{dataset} {name}: {table.shape[1] - 1} features, {(~held).sum()} train rows, {held.sum()} test rows")


def make(name: str, jobs: int, text: list[str]):
    from sklearn.ensemble import (
        AdaBoostClassifier,
        BaggingClassifier,
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
        StackingClassifier,
    )
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeClassifier
    from sklearn.tree import DecisionTreeClassifier

    match name:
        case "LogisticRegression":
            return LogisticRegression(solver="newton-cholesky", random_state=SEED)
        case "LogisticRegressionCV":
            return LogisticRegressionCV(solver="newton-cholesky", scoring="accuracy", n_jobs=jobs, random_state=SEED)
        case "RidgeClassifier":
            return RidgeClassifier(random_state=SEED)
        case "DecisionTreeClassifier":
            return DecisionTreeClassifier(random_state=SEED)
        case "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=10, n_jobs=jobs, random_state=SEED)
        case "ExtraTreesClassifier":
            return ExtraTreesClassifier(n_estimators=10, n_jobs=jobs, random_state=SEED)
        case "BaggingClassifier":
            return BaggingClassifier(DecisionTreeClassifier(random_state=SEED), n_jobs=jobs, random_state=SEED)
        case "AdaBoostClassifier":
            return AdaBoostClassifier(n_estimators=int(os.environ.get("BENCH_ADABOOST_ROUNDS", 50)), random_state=SEED)
        case "StackingClassifier":
            return StackingClassifier(
                [("logistic", LogisticRegression(solver="newton-cholesky", random_state=SEED)),
                 ("hgb", HistGradientBoostingClassifier(early_stopping=False, random_state=SEED))],
                final_estimator=LogisticRegression(solver="newton-cholesky", random_state=SEED),
                n_jobs=jobs,
            )
        case "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)
        case "XGBClassifier":
            from xgboost import XGBClassifier

            return XGBClassifier(enable_categorical=True, n_jobs=jobs, random_state=SEED)
        case "LGBMClassifier":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(n_jobs=jobs, random_state=SEED, verbose=-1)
        case "CatBoostClassifier":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(cat_features=text, max_ctr_complexity=1, thread_count=jobs, random_seed=SEED, verbose=False, allow_writing_files=False)
    raise SystemExit(f"unknown model {name}")


def load(dataset: str, name: str, part: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    target: str = DATASETS[dataset][1]
    table: pd.DataFrame = pd.read_parquet(data(dataset) / f"{INPUT[name]}_{part}.parquet")
    y: pd.Series = table.pop(target)  # text labels, as rusmlai's side reads them
    classes: list[str] = sorted(pd.read_parquet(data(dataset) / "codes_train.parquet", columns=[target])[target].unique())
    text: list[str] = [c for c in table.columns if not pd.api.types.is_numeric_dtype(table[c])]
    return table, y, text, classes


def coded(table: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    """`table` with its text columns as the pandas categories `kinds`. Called inside every timed
    call, because rusmlai encodes its text columns inside `fit` and each predict."""
    return table.astype(kinds) if kinds else table


def run(dataset: str, name: str, threads: str, out: str) -> None:
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from threadpoolctl import threadpool_limits

    jobs: int = 1 if threads == "1" else -1
    limits = threadpool_limits(1) if threads == "1" else None
    x, y, text, classes = load(dataset, name, "train")
    xt, yt, _, _ = load(dataset, name, "test")
    names: np.ndarray = np.asarray(classes, dtype=object)
    code: dict[str, int] = {k: i for i, k in enumerate(classes)}
    xgb: bool = name == "XGBClassifier"
    # CatBoost takes text itself; the other boosters take pandas categories.
    encode: list[str] = [] if name == "CatBoostClassifier" else text
    fits: list[float] = []
    predicts: list[float] = []
    probabilities: list[float] = []
    decisions: list[float] = []
    scores: list[float] = []
    repeats: int = 0
    model = None
    prediction = None
    proba = None
    while len(fits) <= repeats:
        model = make(name, jobs, text)
        start: float = time.perf_counter()
        table: pd.DataFrame = coded(x, dict.fromkeys(encode, "category"))
        model.fit(table, y.map(code) if xgb else y)
        fits.append(time.perf_counter() - start)
        # The categories fit found: one code per category on the train and test rows.
        kinds: dict = {c: table[c].dtype for c in encode}
        start = time.perf_counter()
        prediction = names[model.predict(coded(xt, kinds))] if xgb else model.predict(coded(xt, kinds))
        predicts.append(time.perf_counter() - start)
        start = time.perf_counter()
        accuracy_score(yt, names[model.predict(coded(xt, kinds))]) if xgb else model.score(coded(xt, kinds), yt)
        scores.append(time.perf_counter() - start)
        if hasattr(model, "predict_proba"):
            start = time.perf_counter()
            proba = model.predict_proba(coded(xt, kinds))
            probabilities.append(time.perf_counter() - start)
        if hasattr(model, "decision_function"):
            start = time.perf_counter()
            decision = model.decision_function(coded(xt, kinds))
            decisions.append(time.perf_counter() - start)
            del decision
        if len(fits) == 1:
            repeats = int(os.environ.get("BENCH_REPEATS", 3 if fits[0] < 20 else 2 if fits[0] < 120 else 0))
        print(f"{dataset} {name} [{threads}] fit {fits[-1]:.3f} s, predict {predicts[-1]:.3f} s", file=sys.stderr)
    import sklearn

    result: dict = {
        "side": "python",
        "dataset": dataset,
        "model": name,
        "threads": threads,
        "input": INPUT[name],
        "train_rows": len(x),
        "test_rows": len(xt),
        "features": x.shape[1],
        "classes": len(classes),
        "cold_fit_seconds": fits[0],
        "fit_seconds": float(np.median(fits[1:] or fits)),
        "predict_seconds": float(np.median(predicts[1:] or predicts)),
        "predict_proba_seconds": float(np.median(probabilities[1:] or probabilities)) if probabilities else None,
        "decision_function_seconds": float(np.median(decisions[1:] or decisions)) if decisions else None,
        "score_seconds": float(np.median(scores[1:] or scores)),
        "fits": fits,
        "predicts": predicts,
        "probabilities": probabilities,
        "decisions": decisions,
        "scores": scores,
        "accuracy": float(accuracy_score(yt, np.asarray(prediction).ravel())),
        "log_loss": float(log_loss(yt, proba, labels=classes)) if proba is not None else None,
        "roc_auc": float(roc_auc_score(yt, proba[:, 1])) if proba is not None and len(classes) == 2 else None,
        "params": {k: repr(v) for k, v in model.get_params(deep=False).items()},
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
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 6:
        run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        raise SystemExit(__doc__)
