# rusmlai

[![CI](https://github.com/KartikAg13/rusmlai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KartikAg13/rusmlai/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rusmlai.svg)](https://crates.io/crates/rusmlai)
[![docs.rs](https://docs.rs/rusmlai/badge.svg)](https://docs.rs/rusmlai)

Tabular machine learning in Rust, with the names you know from pandas, scikit-learn and seaborn, on [Polars](https://pola.rs/). The same code works in a program and in a Jupyter notebook.

**[Documentation](https://kartikag13.github.io/rusmlai/)** · [API reference](https://docs.rs/rusmlai) · [Names from Python](https://kartikag13.github.io/rusmlai/docs/names.html) · [Changelog](CHANGELOG.md)

![SHAP values of a Ridge model on exam scores, drawn by rusmlai](https://raw.githubusercontent.com/KartikAg13/rusmlai/main/site/img/charts/beeswarm-full.svg)

*Drawn by rusmlai: which features move a Ridge model's predictions (SHAP values).*

## Install

```sh
cargo add rusmlai
```

Needs Rust 1.100 or newer. The first build compiles Polars and takes a few minutes. The site covers [faster debug builds](https://kartikag13.github.io/rusmlai/docs/index.html) and [notebooks](https://kartikag13.github.io/rusmlai/docs/notebooks.html).

## Example

```rust,no_run
use rusmlai::prelude::*;

fn main() {
    // 12 students: id, name, age, cgpa, batch, passed. Some cells are empty.
    let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
    ds.head(5);
    ds.describe();

    // In a program, a chart saves itself as a PNG and prints where.
    ds.countplot("batch", "passed")
        .title("Who passed, by batch");

    let (train, test) = train_test_split(&ds, 0.25, 42, "passed");
    let numbers = steps![SimpleImputer::new(), StandardScaler::new()];
    let prep = ColumnTransformer::new()
        .add("num", &["age", "cgpa"], numbers)
        .add("cat", &["batch"], steps![OneHotEncoder::new()]);
    let mut model = Pipeline::new(prep, LogisticRegression::new());
    model.fit(&train, "passed");
    println!("test accuracy: {:.2}", model.score(&test, "passed"));
}
```

The CSV is in this repository, so run the example from a clone: `cargo run --example quickstart`. On x86_64 Linux a clone needs the [mold](https://github.com/rui314/mold) linker (your own project does not).

## What's in it

- **Data:** CSV, TSV, Parquet, Excel and SQL, with pandas' cleaning, grouping and joining.
- **Charts:** 18 data charts with names from seaborn and matplotlib, and scikit-learn's model charts, as SVG or PNG.
- **Preprocessing:** scalers, imputers, encoders, PCA, `ColumnTransformer` and `Pipeline`.
- **Models:** linear models, trees, forests, boosting (also XGBoost, LightGBM and CatBoost types), rankers, naive Bayes and stacking.
- **Selection:** cross-validation, grid and random search, SHAP values.
- **Saving:** a training journal, one-file models, and files that Python can load.

The models are rusmlai's own Rust code, not bindings. Tests compare their results with the Python libraries on fixed data ([scripts](tests/parity/)).

## Speed

Median times on one laptop (Intel i5-1135G7, 4 cores, 8 threads), all cores on both sides. Ratio is Python time ÷ rusmlai time: above 1, rusmlai is faster. Data: Kaggle's S6E1 for `read_csv` (630,000 rows) and `LinearRegression` (504,000 training rows), S6E12 for the classifiers (559,751 training rows, two classes).

| Task | rusmlai | Python | Ratio |
|---|---|---|---|
| `read_csv`, with the stats of every column | 139 ms | 285 ms | 2.05× |
| `LinearRegression` fit | 25.3 ms | 472 ms | 18.69× |
| `LogisticRegression` fit | 1.02 s | 2.43 s | 2.38× |
| `RandomForestClassifier` fit, 10 trees | 1.02 s | 4.59 s | 4.48× |
| `AdaBoostClassifier` fit, 50 rounds | 957 ms | 52.10 s | 54.47× |
| `HistGradientBoostingClassifier` fit | 2.84 s | 4.37 s | 1.54× |
| `XGBClassifier` fit | 2.12 s | 2.63 s | 1.24× |
| `LGBMClassifier` fit | 2.95 s | 2.58 s | 0.87× |
| `CatBoostClassifier` fit | 47.44 s | 123.45 s | 2.60× |

rusmlai is slower at the LightGBM fit, and on one core its `read_csv` with stats is slower too (0.78×). The classifiers, including the 54× [AdaBoost row](benches/RESULTS.md#about-the-adaboost-ratio), were timed with text labels, and scikit-learn takes less time with 0/1 labels than with text labels. [Results, versions and settings](benches/RESULTS.md).

## Before you use it

- To keep scripts and notebook cells short, `read_csv`, `fit` and the like panic with a message that says what to fix and points at your line. Each has a `try_*` form that returns a `Result`.
- Defaults follow scikit-learn (the XGBoost, LightGBM and CatBoost types follow their library), except `random_state`, which is 42 so that a run repeats.
- There is no kNN or clustering, no TLS for PostgreSQL or MySQL, and no way to load a model that Python trained.
- **The `metadata/` folder is trusted like code.** rusmlai keeps stats and models there, next to your data, and reads them back. For data that arrives with someone else's `metadata/` folder, call `set_cache(false)` first or set `RUSMLAI_CACHE=off`.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) explains the setup and the code. Report security problems as [SECURITY.md](SECURITY.md) says.

## License

[Apache-2.0](LICENSE). rusmlai is not affiliated with or endorsed by scikit-learn, pandas, seaborn, XGBoost, LightGBM or CatBoost. Types such as `XGBRegressor` reimplement those libraries' published algorithms under their names.
