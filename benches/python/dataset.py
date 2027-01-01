"""pandas' side of `benches/dataset.rs` and `benches/metadata.rs`:

    python3 benches/python/dataset.py prep        # S6E1 as TSV, Parquet, Excel and SQLite in target/bench-io/, once
    python3 benches/python/dataset.py [repeats]   # the timings, median of `repeats` runs (10) after a warm-up

The same file (S6E1, 630,000 rows) and the same work, each named as its criterion bench. pandas
keeps no stats, so its side does what rusmlai's does by hand: a cold read parses, computes every
column's stats (the `metadata()` table) and writes them to a JSON file beside the copy; a warm
read parses and reads that file back. Excel and SQL compute the stats on every read, as rusmlai's
do. A write goes to a temporary file renamed over the target, as rusmlai's `to_csv`. The stats
cases compute what rusmlai computes (a number column's describe, variance and, for integers, its
distinct count; a text column's counts, mode and entropy). `csv_parse` is the parse alone. `information_gain` is scikit-learn's `mutual_info_score` per column, numbers in 256
equal bins as rusmlai's. The stats cache, the DTOs and column roles have no pandas counterpart
and are not timed here. Some of pandas' reads
use several threads (`read_csv` of a large file, in 3.1.1), so run.sh runs this file pinned to one
core and again on all.
"""

import io
import os
import shutil
import sqlite3
import sys
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import train_test_split

from common import ROOT, median_ms, wanted

CSV = ROOT / "tests/fixtures/s6e1/train.csv"
IO = ROOT / "target/bench-io"


def prep() -> None:
    IO.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(CSV)
    ds.to_csv(IO / "train.tsv", sep="\t", index=False)
    ds.to_parquet(IO / "train.parquet", index=False)
    with sqlite3.connect(IO / "train.db") as con:
        ds.to_sql("train", con, if_exists="replace", index=False)
    ds.to_excel(IO / "train.xlsx", index=False)  # openpyxl: a few minutes
    print(f"wrote {sorted(p.name for p in IO.iterdir())}", file=sys.stderr)


def table(ds: pd.DataFrame) -> pd.DataFrame:
    """rusmlai's `metadata()` table: each column's type, missing count, distinct count and stats."""
    return pd.DataFrame({"dtype": ds.dtypes.astype(str), "nulls": ds.isna().sum(), "distinct": ds.nunique()}).join(
        ds.describe(include="all").T
    )


def num_stats(s: pd.Series):
    return s.describe(), s.var(), s.nunique() if pd.api.types.is_integer_dtype(s) else None


def cat_stats(s: pd.Series):
    counts = s.value_counts()
    p = counts / counts.sum()
    return counts, counts.index[0], -(p * np.log2(p)).sum()


def read_cold(read, path):
    """A parse, every column's stats, and the stats written beside the file."""
    ds = read(path)
    table(ds).to_json(path.with_suffix(".stats.json"))
    return ds


def read_warm(read, path):
    """A parse and the stats written by `read_cold` read back."""
    return read(path), pd.read_json(path.with_suffix(".stats.json"))


def replace_write(ds: pd.DataFrame, path, **options) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    ds.to_csv(temp, index=False, **options)
    os.replace(temp, path)


def info(ds: pd.DataFrame) -> str:
    out = io.StringIO()
    ds.info(buf=out)
    return out.getvalue()


def information_gain(ds: pd.DataFrame, target: str) -> dict:
    gains = {}
    for column in ds.columns.drop(target):
        rows = ds[[column, target]].dropna()  # rusmlai leaves out each column's missing rows too
        x, y = rows[column], rows[target]
        x = pd.cut(x, 256) if pd.api.types.is_numeric_dtype(x) else x
        y = pd.cut(y, 256) if pd.api.types.is_numeric_dtype(y) else y
        gains[column] = mutual_info_score(x, y)
    return dict(sorted(gains.items(), key=lambda g: -g[1]))


def read_sqlite() -> pd.DataFrame:
    with closing(sqlite3.connect(f"{(IO / 'train.db').as_uri()}?mode=ro", uri=True)) as con:
        return pd.read_sql("SELECT * FROM train", con)


def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    ds = pd.read_csv(CSV)
    score = ds["exam_score"]
    csv = IO / "train.csv"
    shutil.copyfile(CSV, csv)  # the same bytes as the scratch copy the Rust bench reads
    tsv, parquet = IO / "train.tsv", IO / "train.parquet"
    read_cold(pd.read_csv, csv)
    tsv_read = lambda path: pd.read_csv(path, sep="\t")
    works = {
        "dataset/csv_parse": lambda: pd.read_csv(CSV),
        "dataset/read_csv/cold": lambda: read_cold(pd.read_csv, csv),
        "dataset/read_csv/warm": lambda: read_warm(pd.read_csv, csv),
        "dataset/select/2_cols": lambda: ds[["gender", "exam_score"]],
        "dataset/drop/1_col": lambda: ds.drop(columns=["id"]),
        "dataset/columns": lambda: list(ds.columns),
        "dataset/dtypes": lambda: ds.dtypes,
        "dataset/try_numeric_stats": lambda: num_stats(score),
        "dataset/try_categorical_stats": lambda: cat_stats(ds["course"]),
        "dataset/to_list": lambda: score.tolist(),
        "dataset/try_stats": lambda: num_stats(score),
        "dataset/information_gain/numeric_target": lambda: information_gain(ds.drop(columns=["id"]), "exam_score"),
        "dataset/information_gain/text_target": lambda: information_gain(ds.drop(columns=["id"]), "exam_difficulty"),
        "dataset/table/info": lambda: info(ds),
        # rusmlai's describe table holds the number columns only, as pandas' default.
        "dataset/table/describe": lambda: ds.describe(),
        "dataset/table/metadata": lambda: table(ds),
        "dataset/io/read_csv/tsv": lambda: read_cold(tsv_read, tsv),
        "dataset/io/read_parquet": lambda: read_cold(pd.read_parquet, parquet),
        "dataset/io/read_csv/tsv/warm": lambda: read_warm(tsv_read, tsv),
        "dataset/io/read_parquet/warm": lambda: read_warm(pd.read_parquet, parquet),
        "dataset/io/to_csv/tsv": lambda: replace_write(ds, IO / "written-python.tsv", sep="\t"),
        "dataset/io/read_sql": lambda: table(read_sqlite()),
        "dataset/io/to_csv": lambda: replace_write(ds, IO / "written-python.csv"),
        "dataset/split/train_test_split": lambda: train_test_split(ds, test_size=0.2, random_state=42),
        "dataset/split/train_test_split/stratify": lambda: train_test_split(ds, test_size=0.2, random_state=42, stratify=ds["course"]),
    }
    for column in ds.columns:
        kind = "numeric" if pd.api.types.is_numeric_dtype(ds[column]) else "categorical"
        s = ds[column]
        works[f"stats/{kind}/{column}"] = (lambda s=s: num_stats(s)) if kind == "numeric" else (lambda s=s: cat_stats(s))
    works |= {
        "stats/expr/mean": lambda: score.mean(),
        "stats/expr/median": lambda: score.median(),
        "stats/expr/std": lambda: score.std(),
        "stats/expr/var": lambda: score.var(),
        "stats/expr/min": lambda: score.min(),
        "stats/expr/max": lambda: score.max(),
        "stats/expr/q25": lambda: score.quantile(0.25),
        "stats/expr/median+q25+q75": lambda: score.quantile([0.5, 0.25, 0.75]),
        "stats/expr/sort": lambda: score.sort_values(),
        "stats/expr/group_by_len": lambda: ds.groupby("study_method", sort=False).size(),
        "stats/expr/value_counts/parallel=false": lambda: ds["study_method"].value_counts(),
        "stats/expr/value_counts/parallel=true": lambda: ds["study_method"].value_counts(),
    }
    for rows in [10_000, 100_000, len(ds)]:
        part = ds.head(rows)
        works[f"metadata/new/{rows}"] = lambda part=part: table(part)
    print(f"median of {repeats} runs", file=sys.stderr)
    for name, work in works.items():
        if not wanted(name):
            continue
        print(f"{name:<52} {median_ms(work, repeats):>10.2f}ms", file=sys.stderr)
    # Over a minute each: no warm-up.
    for name, options in {"dataset/io/read_excel": {}, "dataset/io/read_excel/named_sheet": {"sheet_name": "Sheet1"}}.items():
        if wanted(name):
            excel = median_ms(lambda: table(pd.read_excel(IO / "train.xlsx", **options)), repeats, warm_up=False)
            print(f"{name:<52} {excel:>10.2f}ms", file=sys.stderr)


if __name__ == "__main__":
    prep() if sys.argv[1:2] == ["prep"] else main()
