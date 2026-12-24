# rusmlai

A Rust library for tabular machine learning, with the names you know from pandas, scikit-learn and seaborn. Tables run on [Polars](https://docs.pola.rs/). The same code works in a `.rs` program and in a Jupyter notebook through the [evcxr](https://github.com/evcxr/evcxr) kernel.

It covers a whole workflow: load a CSV, look at it, clean it, draw charts, preprocess, split, train linear models, trees, forests, boosters and rankers, score them, and compare every run in a training journal. Trained models can go back to Python as the scikit-learn, XGBoost, LightGBM or CatBoost objects they stand for.

## Install

You need Rust 1.100 or newer ([rustup.rs](https://rustup.rs)). Then:

```sh
cargo new first-look
cd first-look
cargo add rusmlai
```

rusmlai runs on Polars, a large crate: the first build prints `Compiling` lines for a few minutes, once. Later builds take seconds.

In a Jupyter notebook, install the [evcxr kernel](https://github.com/evcxr/evcxr/tree/main/evcxr_jupyter) and start with this cell. `:cache` keeps the compiled Polars for the next notebook:

```text
:cache 5000
:dep rusmlai = "1.0"
```

The API reference, with examples in Rust and in Python, is on [docs.rs](https://docs.rs/rusmlai).

In rusmlai 1.0.0, the same data, settings and `random_state` give the same model on one machine. A few calls take or return Polars types (`ds.dataframe()`, the `Series` from `predict`); take them from `rusmlai::polars` and they match.

## What it does

```rust,no_run
use rusmlai::prelude::*;

fn main() {
    let ds: Dataset = read_csv("train.csv"); // stats are cached in metadata/ next to the CSV

    ds.head(5);
    ds.info();               // columns, non-null counts, dtypes
    ds.describe();           // count, mean, std, min, quartiles, max
    ds.metadata(&[]);        // per-column stats, with the top categories of text columns

    let features: Dataset = ds.drop(&["id"]);
    let score = ds.try_numeric_stats("exam_score").unwrap();
    println!("{:?} median {}", features.shape(), score.median);
}
```

- `read_csv` parses the file with Polars and computes stats for every column in one pass. Numeric columns get mean, std, variance, min, max and quartiles. Text columns get category counts and the mode.
- Other sources give the same `Dataset`, with pandas' names:

  | Source | Call |
  |---|---|
  | CSV, or TSV by its `.tsv` extension | `read_csv("train.tsv")` |
  | Parquet | `read_parquet("train.parquet")` |
  | Excel (`.xlsx`, `.xls`, `.xlsb`) and `.ods` | `read_excel("train.xlsx", "")` (`""` is the first sheet) |
  | SQLite | `read_sql("SELECT * FROM students", "school.db")` |
  | PostgreSQL, MySQL | `read_sql(query, "postgresql://user:pw@host/db")` or `"mysql://..."` (no TLS) |

  Parquet caches its stats like a CSV. Excel and SQL compute them on every read: a workbook has several sheets, and a query's rows can change.
- The stats go into a `metadata/` folder next to the CSV, with the size and modification time of the file. The next `read_csv` of an unchanged file loads them and does not compute them again.
- The `metadata/` folder is trusted like code: its files set what scalers, imputers and models learn. For a data folder that came from someone else with its `metadata/` folder, call `set_cache(false)` first (or set `RUSMLAI_CACHE=off`). rusmlai then reads and writes nothing next to your data.
- `select` and `drop` share the stats of the original dataset. They do not copy or compute them again.
- Charts that sum up the rows (bar, count, hist, kde, box, heatmap, corrplot, missing_matrix) keep their numbers per CSV too, so drawing one again does not read the rows, also after a restart.
- Cleaning and reshaping use pandas' names: `dropna`, `fillna`, `astype`, `query`, `assign`, `merge`, `concat`, `groupby`, `pivot_table`, `melt`, `get_dummies`, `sort_values`, `value_counts`, `corr`, `rank` and more. `to_csv` writes the table and its stats.
- Tables print as text in a terminal and as HTML tables in a Jupyter notebook.

Charts use seaborn's names and draw SVG with hover values:

```rust,no_run
use rusmlai::prelude::*;

let ds = read_csv("train.csv");
ds.countplot("course", "");
ds.bar("gender", "exam_score", "course", "mean")
    .palette("colorblind")
    .title("Mean score by gender and course");
ds.hist("exam_score", "", 30);
ds.boxplot("sleep_quality", "exam_score", "gender");
ds.heatmap("course", "study_method", "exam_score", "mean").cmap("viridis");
ds.corrplot();
ds.regplot("study_hours", "exam_score", "");
ds.bar("course", "exam_score", "", "mean")
    .sort("value")
    .horizontal()
    .hline(62.5, "overall mean");
```

- The charts are `bar`, `countplot`, `describe_bar`, `pie`, `hist`, `boxplot`, `stripplot`, `violinplot`, `kdeplot`, `qqplot`, `heatmap`, `corrplot`, `scatter`, `plot`, `regplot`, `pairplot`, `missing` and `missing_matrix`.
- Model charts have scikit-learn's names: `ConfusionMatrixDisplay`, `RocCurveDisplay`, `PrecisionRecallDisplay`, `PredictionErrorDisplay`, `CalibrationDisplay`, `LearningCurveDisplay` and `DecisionBoundaryDisplay`.
- Options chain like keyword arguments in Python: `title`, `subtitle`, `xlabel`, `ylabel`, `palette`, `colors`, `color`, `color_map`, `theme`, `size`, `order`, `hue_order`, `sort`, `top`, `values`, `ylim`, `xlim`, `cmap`, `sample`, `horizontal`, `percent`, `stacked`, `hline`, `vline`, `legend`, `kde`. `set_theme` and `set_palette` set defaults for a whole notebook.
- Colors take hex codes or names: `"teal"`, `"tab:blue"`, or `"C0"` for the first color of the current palette. By default each category gets its own color from the `rusmlai` palette; `colorblind`, `tab10`, `deep` and five more palettes are options.
- Heatmaps draw a color scale. Long category names tilt instead of being cut.
- In a notebook, a chart shows itself. In a program, it saves itself to `metadata/plots/{title}.png` next to the CSV, unless you call `.save(path)` (`.png` or `.svg`).
- A plain `cargo run` builds everything without optimization, which slows down charts and Polars. To optimize the dependencies only, add this to your `Cargo.toml` (the first build then takes longer):

  ```toml
  [profile.dev.package."*"]
  opt-level = 3
  ```

## Models

```rust,no_run
use rusmlai::prelude::*;

fn main() {
    let ds: Dataset = read_csv("train.csv").drop(&["id"]);
    let (train, test) = train_test_split(&ds, 0.2, 42, "");
    let prep = ColumnTransformer::new()
        .add("num", &["study_hours", "class_attendance"], steps![StandardScaler::new()])
        .add("cat", &["course", "sleep_quality"], steps![OneHotEncoder::new()]);
    let mut model = Pipeline::new(prep, LinearRegression::new());
    model.fit(&train, "exam_score");
    println!("R² on the test rows: {:.3}", model.score(&test, "exam_score"));
    ds.journal(); // every model trained on this CSV, with its settings and scores
}
```

- Transformers: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`, `CountEncoder`, `TargetEncoder`, `KBinsDiscretizer`, `QuantileTransformer` and `PCA`, with scikit-learn's settings. Most learn from the cached stats, so their fit makes no pass over the data. `RandomOverSampler` and `RandomUnderSampler` even out the classes of a `Pipeline`'s training rows, with imbalanced-learn's draws.
- Models, each with its library's names, defaults and settings:

  | Family | Types |
  |---|---|
  | Linear | `LinearRegression` (with an OLS `summary`), `Ridge`, `Lasso`, `ElasticNet`, `RidgeCV`, `RidgeClassifier`, `LogisticRegression` (two or more classes), `LogisticRegressionCV` |
  | Trees and forests | `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `Bagging*` (copies of any model), `AdaBoostClassifier` |
  | Boosting | `HistGradientBoosting*`, `XGBRegressor` / `XGBClassifier`, `LGBMRegressor` / `LGBMClassifier`, `CatBoostRegressor` / `CatBoostClassifier` |
  | Ranking | `XGBRanker`, `LGBMRanker` |
  | Naive Bayes | `GaussianNB`, `CategoricalNB` (text columns as they are) |
  | Combining models | `StackingClassifier`, `StackingRegressor`, `HillClimbing` |
  | Baseline | `DummyRegressor` |

  `*` stands for both `Classifier` and `Regressor`.
- How close they are to Python: the linear models and naive Bayes give scikit-learn's numbers. A decision tree is scikit-learn's tree when each feature has at most 255 distinct values and no two splits tie (scikit-learn breaks a tie at random, rusmlai takes the first feature). More values go into 255 buckets, and `max_bins` raises that; on a small table it can matter. A forest draws its own random rows, so its scores agree with scikit-learn's as two of scikit-learn's own seeds agree. The boosters follow the split rules of the library they are named after, and the tests compare them with it on fixed data.
- Trees take missing values as they are, and the boosters take text columns with no encoding. `HistGradientBoosting*`, `XGB*` and `LGBM*` also take an eval set (`fit_eval_set`), and XGB and LGBM take `early_stopping_rounds`, which stop where XGBoost and LightGBM stop (`LGBMRanker` as with `eval_at=[5]`).
- A ranker learns the order of rows inside a group, such as the results of one search. `XGBRanker::new("query")` names the column that says which rows belong together, and `ndcg_score` scores the order. Hold out whole groups with `GroupKFold::new("query")`.
- Metrics with scikit-learn's names: `r2_score`, `mean_squared_error`, `accuracy_score`, `balanced_accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, `log_loss`, `roc_auc_score`, `ndcg_score`, `confusion_matrix` and more.
- Model selection: `GridSearchCV` and `RandomizedSearchCV` (scikit-learn's folds, one scorer or several, `cv_results_`, `best_params_`, nested names such as `estimator__max_depth`), `cross_val_score`, `cross_val_predict`, `learning_curve` and `validation_curve`, with `KFold`, `StratifiedKFold`, `GroupKFold`, `ShuffleSplit`, `TimeSeriesSplit` and `RepeatedKFold`, which give scikit-learn's rows for the same seed. The fits run in parallel, and the candidates of a fold share its bins.
- A fit with the same settings on the same data loads the earlier result from the cache instead of training again. Every fit and score goes into `metadata/{stem}.journal.html`, an offline page with each run's settings, scores and loss curve. `model.load_run(&train, "r03")` brings a run back. `model.save(path)` and `Model::load(path)` keep a model in one file, and the XGBoost, LightGBM and CatBoost types also write their library's own model file. `model.save_skops(path)` writes a file that Python's `skops.io.load` reads as the fitted scikit-learn, XGBoost, LightGBM or CatBoost model, alone or in a `Pipeline`, bag, stack or search. rusmlai cannot load a model that Python trained.
- `TreeExplainer` and `LinearExplainer` give SHAP values, and `.beeswarm()` draws them. `permutation_importance` works on every model. The tree and forest classifiers take `class_weight`, and tree models take monotone constraints; the boosters take interaction constraints too (CatBoost has none). XGB and LGBM take dropout (DART) and leave out the trees that XGBoost and LightGBM leave out. LGBM takes gradient sampling (GOSS) and the random forest mode (`rf`), and draws the rows that LightGBM draws with `n_jobs=1`.
- Errors name the fix: `feature 'course' is str, not a number: encode it with OneHotEncoder or OrdinalEncoder in the ColumnTransformer`.

## Speed

The table compares rusmlai with the same work in Python on one laptop (Intel i5-1135G7, 4 cores, 8 threads), with all cores on both sides. The data is from Kaggle's Playground Series: S6E1 for `read_csv` (630,000 rows) and `LinearRegression` (504,000 training rows), and S6E12 for the classifiers (559,751 training rows, two classes). Python means pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0 and CatBoost 1.2.10. Each time is a median, and the ratio is Python time ÷ rusmlai time, so above 1 rusmlai is faster.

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

Both sides use the default settings, with these exceptions:

- The random forest has 10 trees, and histogram boosting does not stop early.
- The boosters get the text columns as they are. Python's time for `HistGradientBoostingClassifier`, XGBoost and LightGBM includes converting them to pandas `category`, as rusmlai's includes its own encoding.
- The classifiers get the target as text, as it is in the file. scikit-learn takes longer with text labels: its AdaBoost fit takes 26 s with 0/1 labels instead of 52 s.
- Python's `LogisticRegression` uses `solver="newton-cholesky"`, the method rusmlai uses.
- Python's CatBoost runs with `max_ctr_complexity=1`, because rusmlai has no combinations of categories.
- For `read_csv`, Python runs `pd.read_csv`, computes the same stats and writes them beside the file.

rusmlai is not faster everywhere: its LightGBM fit is slower here, and on one core its `read_csv` with stats is slower too (0.78×). `benches/run.sh` runs every bench with its Python twin.

## Conventions

- Function and parameter names follow Python: `read_csv`, `head`, `describe`, `fit`, `predict`, `n_jobs`, `max_depth`. Defaults follow scikit-learn, so you can compare results directly, except `random_state`, which is 42 so that a run repeats. `XGB*`, `LGBM*` and `CatBoost*` keep their library's defaults.
- Each fallible method has a `try_*` form that returns a `Result`. The short form (`read_csv`, `select`) panics with a readable message that points at your line of code. In a notebook, this shows as a failed cell, like a Python exception, and the kernel keeps its variables.
- An empty `&str` means "not used", for example `hue = ""` in a chart.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) explains the setup, where each part of the code lives, the rules it follows, and what to run before a pull request.

## License

Apache-2.0.

rusmlai is not affiliated with or endorsed by scikit-learn, pandas, seaborn, XGBoost, LightGBM or CatBoost. Types such as `XGBRegressor`, `LGBMClassifier` and `CatBoostRegressor` reimplement those libraries' published algorithms under their names, so their users find the settings they know.
