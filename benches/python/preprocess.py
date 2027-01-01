"""scikit-learn's side of `benches/preprocess.rs`: python3 benches/python/preprocess.py [repeats]

The same columns of S6E1 (630,000 rows) and the same transformers, each named as its criterion
bench, the median of `repeats` runs (10 by default) after a warm-up. rusmlai's `fit` starts from a
table with no stats, so both sides compute what a fit needs (its `cached/fit/*` has no twin). The
`nulls` group puts a missing value in every tenth row of the numbers, as the Rust bench does.
scikit-learn runs these on one thread, so its one column serves both of rusmlai's.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from common import NUMERIC, ROOT, TEXT, median_ms, wanted


def example() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(sparse_output=False), TEXT),
    ])


def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    filters = sys.argv[2:]
    ds = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv")
    numeric, text, target = ds[NUMERIC], ds[TEXT], ds["exam_difficulty"]
    steps = {
        "standard_scaler": (StandardScaler, numeric),
        "minmax_scaler": (MinMaxScaler, numeric),
        "maxabs_scaler": (MaxAbsScaler, numeric),
        "robust_scaler": (RobustScaler, numeric),
        "imputer_mean": (SimpleImputer, numeric),
        "imputer_most_frequent_numeric": (lambda: SimpleImputer(strategy="most_frequent"), numeric),
        "imputer_most_frequent_text": (lambda: SimpleImputer(strategy="most_frequent"), text),
        "onehot_encoder": (lambda: OneHotEncoder(sparse_output=False), text),
        "ordinal_encoder": (OrdinalEncoder, text),
        "kbins_discretizer": (lambda: KBinsDiscretizer(encode="onehot-dense", random_state=42), numeric),
        "quantile_transformer": (lambda: QuantileTransformer(random_state=42), numeric),
    }
    works = {}
    for name, (new, data) in steps.items():
        fitted = new().fit(data)
        works[f"preprocess/fit/{name}"] = lambda new=new, data=data: new().fit(data)
        works[f"preprocess/transform/{name}"] = lambda fitted=fitted, data=data: fitted.transform(data)
        works[f"preprocess/fit_transform/{name}"] = lambda new=new, data=data: new().fit_transform(data)
    label = LabelEncoder().fit(target)
    codes = label.transform(target)
    works["preprocess/fit/label_encoder"] = lambda: LabelEncoder().fit(target)
    works["preprocess/transform/label_encoder"] = lambda: label.transform(target)
    works["preprocess/fit_transform/label_encoder"] = lambda: LabelEncoder().fit_transform(target)
    works["preprocess/inverse_transform/label_encoder"] = lambda: label.inverse_transform(codes)
    x = ds.drop(columns=["id", "exam_score"])
    prep = example().fit(x)
    works["preprocess/fit/column_transformer"] = lambda: example().fit(x)
    works["preprocess/transform/column_transformer"] = lambda: prep.transform(x)
    works["preprocess/fit_transform/column_transformer"] = lambda: example().fit_transform(x)
    holes = ds.copy()
    holes.loc[holes["id"] % 10 == 0, NUMERIC] = np.nan
    xn = holes.drop(columns=["id", "exam_score"])
    prep_nulls = example().fit(xn)
    works["preprocess/nulls/fit/column_transformer"] = lambda: example().fit(xn)
    works["preprocess/nulls/transform/column_transformer"] = lambda: prep_nulls.transform(xn)
    works["preprocess/nulls/fit_transform/column_transformer"] = lambda: example().fit_transform(xn)
    print(f"median of {repeats} runs", file=sys.stderr)
    for name, work in works.items():
        if wanted(name) and (not filters or any(pattern in name for pattern in filters)):
            print(f"{name:<52} {median_ms(work, repeats):>10.2f}ms", file=sys.stderr)


if __name__ == "__main__":
    main()
