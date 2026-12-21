"""joblib's side of `benches/persist.rs`: python3 bench-python/persist.py [repeats]

The same models on the same rows (S6E1, text as ordinal codes): scikit-learn's random forest
of 50 full trees and XGBoost (300 rounds, xgboost's own
sklearn wrapper), written with `joblib.dump` and read with `joblib.load`, the usual way. The
median of `repeats` runs (5 by default) after a warm-up.

`python3 bench-python/persist.py native [repeats]` measures native model loading,
rewriting and prediction. Run the Rust `persist/native` group first to create the
model files and reference predictions.
"""

import json
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

from models import ROOT, TEXT
from trees import median_ms


def native(repeats: int) -> None:
    import numpy as np
    from catboost import CatBoostRegressor
    from lightgbm import Booster as LightGBMBooster
    from xgboost import Booster as XGBoostBooster

    columns = ["age", "study_hours", "class_attendance", "sleep_hours"]
    csv = os.environ.get("RUSMLAI_BENCH_CSV", ROOT / "tests/fixtures/s6e1/train.csv")
    x = pd.read_csv(csv, usecols=columns, nrows=12_000).iloc[10_000:][columns]
    folder = ROOT / "target/tmp/native-export"
    paths = {"XGBRegressor": folder / "xgboost.json", "LGBMRegressor": folder / "lightgbm.txt", "CatBoostRegressor": folder / "catboost.json"}

    def load_catboost(path):
        return CatBoostRegressor(thread_count=1).load_model(path, format="json")

    backends = [
        ("XGBRegressor", lambda path: XGBoostBooster(params={"nthread": 1}, model_file=path),
         lambda model, path: model.save_model(path), lambda model: model.inplace_predict(x)),
        ("LGBMRegressor", lambda path: LightGBMBooster(model_file=path),
         lambda model, path: model.save_model(path), lambda model: model.predict(x, num_threads=1)),
        ("CatBoostRegressor", load_catboost,
         lambda model, path: model.save_model(path, format="json"), lambda model: model.predict(x, thread_count=1)),
    ]
    for name, load, save, predict in backends:
        path = paths[name]
        model = load(path)
        expected = np.asarray(json.loads(path.with_suffix(".predictions.json").read_text()))
        actual = predict(model)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-4)
        rewritten = path.with_stem(path.stem + "-python")
        timings = {
            "import": median_ms(lambda: load(path), repeats),
            "export": median_ms(lambda: save(model, rewritten), repeats),
            "predict": median_ms(lambda: predict(model), repeats),
        }
        np.testing.assert_allclose(predict(load(rewritten)), expected, rtol=0.0, atol=2e-4)
        print(f"{name}: {path.stat().st_size} Rust bytes, {rewritten.stat().st_size} Python bytes, "
              f"max prediction error {np.max(np.abs(actual - expected)):.3g}", file=sys.stderr)
        for phase, time in timings.items():
            print(f"{f'persist/native/{phase}/{name}':<50} {time:>10.4f}ms", file=sys.stderr)


def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    raw = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv").drop(columns=["id"])
    x = pd.concat([pd.DataFrame(OrdinalEncoder().fit_transform(raw[TEXT]), columns=TEXT), raw.drop(columns=TEXT + ["exam_score"])], axis=1)
    y = raw["exam_score"]
    forest = RandomForestRegressor(50, n_jobs=-1, random_state=42).fit(x, y)
    boosted = XGBRegressor(n_estimators=300).fit(x, y)
    folder = ROOT / "target/tmp"
    folder.mkdir(parents=True, exist_ok=True)
    files = {"RandomForestRegressor": folder / "forest.joblib", "XGBRegressor": folder / "boosted.joblib"}
    joblib.dump(forest, files["RandomForestRegressor"])
    joblib.dump(boosted, files["XGBRegressor"])
    print(
        f"forest: {sum(e.tree_.node_count for e in forest.estimators_)} nodes, "
        f"{os.path.getsize(files['RandomForestRegressor']) // 1_000_000} MB; boosting: {os.path.getsize(files['XGBRegressor']) // 1_000_000} MB",
        file=sys.stderr,
    )
    for name, model in [("RandomForestRegressor", forest), ("XGBRegressor", boosted)]:
        print(f"persist/save/{name:<24} {median_ms(lambda: joblib.dump(model, files[name]), repeats):>10.1f}ms", file=sys.stderr)
        print(f"persist/load/{name:<24} {median_ms(lambda: joblib.load(files[name]), repeats):>10.1f}ms", file=sys.stderr)
    exported = folder / "boosted.json"
    print(f"persist/export/{'XGBRegressor':<22} {median_ms(lambda: boosted.save_model(exported), repeats):>10.1f}ms", file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["native"]:
        native(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        main()
