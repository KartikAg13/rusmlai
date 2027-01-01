//! The cases the benchmark audit of 2026-12-21 (Part 1A) found untimed, against
//! `benches/python/coverage.py` (same rows, settings and calls): transformer settings and fit /
//! transform apart, pipelines end to end, multiclass metrics, model charts as PNG, booster
//! losses and early stopping, out-of-bag scores, bagging, stacking and out-of-fold predictions
//! of other models, a fitted search, and save / load of more models. S6E1 (630,000 rows) and
//! S6E2 (630,000 rows); the model fits use S6E1's first 100,000 rows (text as ordinal codes),
//! so the losses and folds run in minutes. Every table is in memory: no model cache.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{
    BatchSize, BenchmarkGroup, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use rusmlai::polars::prelude::{DataFrame, Expr, IntoLazy, NULL, Series, col, lit, when};
use rusmlai::{prelude::*, steps};

const NUMERIC: [&str; 4] = ["age", "study_hours", "class_attendance", "sleep_hours"];
const TEXT: [&str; 7] = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
];
const HEART: &str = "Heart Disease";
const ROWS: usize = 100_000;

type Group<'a> = BenchmarkGroup<'a, WallTime>;

fn frame(name: &str) -> DataFrame {
    common::load(&PathBuf::from(format!(
        "{}/tests/fixtures/{name}/train.csv",
        env!("CARGO_MANIFEST_DIR")
    )))
}

fn source(name: &str) -> Dataset {
    Dataset::new(frame(name), "").drop(&["id"])
}

fn column(ds: &Dataset, name: &str) -> Series {
    ds.dataframe()
        .column(name)
        .unwrap()
        .as_materialized_series()
        .clone()
}

/// A copy with no buckets on its columns: scikit-learn bins every fit.
fn fresh(ds: &Dataset) -> Dataset {
    Dataset::new(ds.dataframe().clone(), "")
}

/// A copy with no stats: a fit computes the stats it needs in the timing, as scikit-learn does.
fn stats_free(data: &Dataset) -> impl FnMut() -> Dataset {
    let frame: DataFrame = data.dataframe().clone();
    move || common::stats_free(frame.clone())
}

fn fit_and_transform<T: Transform + Clone>(g: &mut Group, name: &str, new: T, data: &Dataset) {
    g.bench_function(format!("preprocess/fit/{name}"), |b| {
        b.iter_batched(
            stats_free(data),
            |fresh| {
                let mut step: T = new.clone();
                step.fit(&fresh);
                (fresh, step)
            },
            BatchSize::SmallInput,
        )
    });
    let mut fitted: T = new.clone();
    fitted.fit(data);
    g.bench_function(format!("preprocess/transform/{name}"), |b| {
        b.iter(|| black_box(fitted.transform(data)))
    });
}

fn fit_transform<T: Transform + Clone>(g: &mut Group, name: &str, new: T, data: &Dataset) {
    g.bench_function(format!("preprocess/fit_transform/{name}"), |b| {
        b.iter_batched(
            stats_free(data),
            |fresh| black_box(new.clone().fit_transform(&fresh)),
            BatchSize::SmallInput,
        )
    });
}

fn train<M: Model + Clone>(g: &mut Group, name: &str, model: M, data: &Dataset, target: &str) {
    g.bench_function(format!("fit/{name}"), |b| {
        b.iter_batched(
            || fresh(data).without_stats(target),
            |ds| {
                let mut m: M = model.clone();
                m.fit(&ds, target);
                black_box(m)
            },
            BatchSize::PerIteration,
        )
    });
}

fn persist<M: Model + Default>(g: &mut Group, name: &str, model: &M, dir: &std::path::Path) {
    let path: PathBuf = dir.join(format!("{name}.model"));
    model.save(&path);
    eprintln!(
        "{name}: {} kB",
        std::fs::metadata(&path).unwrap().len() / 1000
    );
    g.bench_function(format!("save/{name}"), |b| {
        b.iter(|| model.try_save(&path).unwrap())
    });
    g.bench_function(format!("load/{name}"), |b| {
        b.iter(|| black_box(<M as Model>::load(&path)))
    });
}

fn prep() -> ColumnTransformer {
    ColumnTransformer::new()
        .add("num", &NUMERIC, steps![StandardScaler::new()])
        .add("cat", &TEXT, steps![OneHotEncoder::new()])
}

fn regressor_pipeline() -> Pipeline<Ridge> {
    Pipeline::new(prep(), Ridge::new())
}

fn preprocess(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let numbers: Dataset = s6e1.select(&NUMERIC);
    let text: Dataset = s6e1.select(&TEXT);
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));

    // TargetEncoder: fit and transform apart, and a binary and a multiclass target.
    let with_target: Dataset = s6e1.select(&[&TEXT[..], &["exam_score"]].concat());
    let continuous = || TargetEncoder::new().target_type("continuous");
    g.bench_function("preprocess/fit/TargetEncoder", |b| {
        b.iter_batched(
            stats_free(&with_target),
            |fresh| {
                let mut encoder = continuous();
                encoder.fit(&fresh, "exam_score");
                (fresh, encoder)
            },
            BatchSize::SmallInput,
        )
    });
    let mut encoder = continuous();
    encoder.fit(&with_target, "exam_score");
    g.bench_function("preprocess/transform/TargetEncoder", |b| {
        b.iter(|| black_box(encoder.transform(&text)))
    });
    for (kind, target) in [
        ("binary", "internet_access"),
        ("multiclass", "exam_difficulty"),
    ] {
        g.bench_function(
            format!("preprocess/fit_transform/TargetEncoder/{kind}"),
            |b| {
                b.iter_batched(
                    stats_free(&text),
                    |fresh| {
                        black_box(
                            TargetEncoder::new()
                                .target_type(kind)
                                .fit_transform(&fresh, target),
                        )
                    },
                    BatchSize::SmallInput,
                )
            },
        );
    }
    fit_and_transform(
        &mut g,
        "KBinsDiscretizer",
        KBinsDiscretizer::new(),
        &numbers,
    );
    fit_and_transform(
        &mut g,
        "QuantileTransformer",
        QuantileTransformer::new(),
        &numbers,
    );
    fit_and_transform(&mut g, "CountEncoder", CountEncoder::new(), &text);
    fit_transform(
        &mut g,
        "KBinsDiscretizer/ordinal",
        KBinsDiscretizer::new().encode("ordinal"),
        &numbers,
    );
    fit_transform(
        &mut g,
        "KBinsDiscretizer/uniform",
        KBinsDiscretizer::new().strategy("uniform"),
        &numbers,
    );
    fit_transform(
        &mut g,
        "KBinsDiscretizer/kmeans",
        KBinsDiscretizer::new().strategy("kmeans"),
        &numbers,
    );
    fit_transform(
        &mut g,
        "QuantileTransformer/normal",
        QuantileTransformer::new().output_distribution("normal"),
        &numbers,
    );
    fit_transform(
        &mut g,
        "CountEncoder/normalize",
        CountEncoder::new().normalize(true),
        &text,
    );

    // SimpleImputer alone on the numbers with every tenth row missing, as `preprocess/nulls`.
    let holes: Vec<Expr> = NUMERIC
        .iter()
        .map(|name| {
            when((col("id") % lit(10)).eq(lit(0)))
                .then(lit(NULL))
                .otherwise(col(*name))
                .alias(*name)
        })
        .collect();
    let gaps: Dataset = Dataset::new(
        frame("s6e1").lazy().with_columns(holes).collect().unwrap(),
        "",
    )
    .select(&NUMERIC);
    fit_transform(
        &mut g,
        "SimpleImputer/nulls/mean",
        SimpleImputer::new(),
        &gaps,
    );
    fit_transform(
        &mut g,
        "SimpleImputer/nulls/median",
        SimpleImputer::new().strategy("median"),
        &gaps,
    );
    fit_transform(
        &mut g,
        "SimpleImputer/nulls/constant",
        SimpleImputer::new().strategy("constant").fill_value(0.0),
        &gaps,
    );
    fit_transform(
        &mut g,
        "SimpleImputer/nulls/add_indicator",
        SimpleImputer::new().add_indicator(true),
        &gaps,
    );

    let mut fitted: ColumnTransformer = prep();
    fitted.fit(&s6e1);
    g.bench_function("preprocess/get_feature_names_out/column_transformer", |b| {
        b.iter(|| black_box(fitted.get_feature_names_out()))
    });
    g.finish();
}

fn pipelines(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let s6e2: Dataset = source("s6e2");
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));

    // A regressor: scaled numbers and one-hot text into a Ridge, from the raw table.
    let mut regressor: Pipeline<Ridge> = regressor_pipeline();
    regressor.fit(&s6e1, "exam_score");
    eprintln!(
        "Pipeline(Ridge): train r2 {:.6}",
        regressor.score(&s6e1, "exam_score")
    );
    g.bench_function("pipeline/fit/Ridge", |b| {
        b.iter_batched(
            stats_free(&s6e1),
            |fresh| {
                let mut model = regressor_pipeline();
                model.try_train(&fresh, "exam_score").unwrap();
                black_box(model)
            },
            BatchSize::SmallInput,
        )
    });
    g.bench_function("pipeline/predict/Ridge", |b| {
        b.iter(|| black_box(regressor.predict(&s6e1)))
    });
    g.bench_function("pipeline/score/Ridge", |b| {
        b.iter(|| black_box(regressor.score(&s6e1, "exam_score")))
    });
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("coverage");
    std::fs::create_dir_all(&dir).unwrap();
    persist(&mut g, "Pipeline(Ridge)", &regressor, &dir);

    // A classifier: S6E2's numbers scaled into a logistic regression.
    let names: Vec<String> = s6e2.columns().into_iter().filter(|c| c != HEART).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let classifier = || {
        Pipeline::new(
            ColumnTransformer::new().add("num", &names, steps![StandardScaler::new()]),
            LogisticRegression::new(),
        )
    };
    let mut fitted = classifier();
    fitted.fit(&s6e2, HEART);
    eprintln!(
        "Pipeline(LogisticRegression): train accuracy {:.6}",
        fitted.score(&s6e2, HEART)
    );
    g.bench_function("pipeline/fit/LogisticRegression", |b| {
        b.iter_batched(
            stats_free(&s6e2),
            |fresh| {
                let mut model = classifier();
                model.try_train(&fresh, HEART).unwrap();
                black_box(model)
            },
            BatchSize::SmallInput,
        )
    });
    g.bench_function("pipeline/predict/LogisticRegression", |b| {
        b.iter(|| black_box(fitted.predict(&s6e2)))
    });
    g.bench_function("pipeline/predict_proba/LogisticRegression", |b| {
        b.iter(|| black_box(fitted.predict_proba(&s6e2)))
    });
    g.bench_function("pipeline/score/LogisticRegression", |b| {
        b.iter(|| black_box(fitted.score(&s6e2, HEART)))
    });
    g.finish();
}

fn metrics_and_charts(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let s6e2: Dataset = source("s6e2");
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));

    // Three classes: S6E1's exam difficulty against itself moved up one row (numpy's roll by -1).
    let y: Series = column(&s6e1, "exam_difficulty");
    let mut moved: Series = y.slice(1, y.len() - 1);
    moved.append(&y.slice(0, 1)).unwrap();
    for average in ["macro", "micro", "weighted"] {
        g.bench_function(format!("metric/precision_score/{average}"), |b| {
            b.iter(|| black_box(precision_score(&y, &moved, "", average)))
        });
        g.bench_function(format!("metric/recall_score/{average}"), |b| {
            b.iter(|| black_box(recall_score(&y, &moved, "", average)))
        });
        g.bench_function(format!("metric/f1_score/{average}"), |b| {
            b.iter(|| black_box(f1_score(&y, &moved, "", average)))
        });
    }
    g.bench_function("metric/confusion_matrix/normalize", |b| {
        b.iter(|| black_box(confusion_matrix(&y, &moved, "true")))
    });

    // The model charts to a 2x PNG on disk from a figure built first, as `plot/png`; and
    // `actual_vs_predicted` to an SVG, as `chart/PredictionErrorDisplay`.
    let scaled: Dataset = ColumnTransformer::new()
        .add("num", &[], steps![StandardScaler::new()])
        .verbose_feature_names_out(false)
        .fit_transform(&s6e2.drop(&[HEART]))
        .dataframe()
        .clone()
        .hstack(&[s6e2.dataframe().column(HEART).unwrap().clone()])
        .map(|frame: DataFrame| Dataset::new(frame, ""))
        .unwrap();
    let heart: Series = column(&s6e2, HEART);
    let mut logistic: LogisticRegression = LogisticRegression::new();
    logistic.fit(&scaled, HEART);
    let score: Series = column(&logistic.predict_proba(&scaled), "Presence");
    let predicted: Series = logistic.predict(&scaled);
    let design: Dataset = fresh(
        &ColumnTransformer::new()
            .add("num", &NUMERIC, steps![StandardScaler::new()])
            .add("cat", &TEXT, steps![OneHotEncoder::new()])
            .remainder("passthrough")
            .fit_transform(&s6e1),
    );
    let mut linear: LinearRegression = LinearRegression::new();
    linear.fit(&design, "exam_score");
    // The first 1,000 rows, every one drawn, on both sides.
    let (actual, fitted): (Series, Series) = (
        column(&design, "exam_score").head(Some(1000)),
        linear.predict(&design).head(Some(1000)),
    );
    g.bench_function("chart/PredictionErrorDisplay/actual_vs_predicted", |b| {
        b.iter(|| {
            black_box(
                PredictionErrorDisplay::from_predictions(&actual, &fitted, "actual_vs_predicted")
                    .svg(),
            )
        })
    });
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("coverage_png");
    std::fs::create_dir_all(&dir).unwrap();
    let figures = [
        (
            "ConfusionMatrixDisplay",
            ConfusionMatrixDisplay::from_predictions(&heart, &predicted, ""),
        ),
        (
            "RocCurveDisplay",
            RocCurveDisplay::from_predictions(&heart, &score, ""),
        ),
        (
            "PrecisionRecallDisplay",
            PrecisionRecallDisplay::from_predictions(&heart, &score, ""),
        ),
        (
            "CalibrationDisplay",
            CalibrationDisplay::from_predictions(&heart, &score, 10, "uniform", ""),
        ),
        (
            "PredictionErrorDisplay",
            PredictionErrorDisplay::from_predictions(&actual, &fitted, "residual_vs_predicted"),
        ),
    ];
    for (name, figure) in &figures {
        let path: PathBuf = dir.join(format!("{name}.png"));
        g.bench_function(format!("chart_png/{name}"), |b| {
            b.iter(|| figure.save(&path))
        });
    }
    g.finish();
}

/// S6E1 with its text columns as ordinal codes.
fn ordinal(s6e1: &Dataset) -> Dataset {
    ColumnTransformer::new()
        .add("cat", &TEXT, steps![OrdinalEncoder::new()])
        .remainder("passthrough")
        .fit_transform(s6e1)
}

fn models(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let s6e2: Dataset = source("s6e2");
    let codes: Dataset = ordinal(&s6e1);
    let rows: Dataset = Dataset::new(codes.dataframe().slice(0, ROWS), "");
    let (train_rows, eval_rows): (Dataset, Dataset) = (
        Dataset::new(rows.dataframe().slice(0, 80_000), ""),
        Dataset::new(rows.dataframe().slice(80_000, 20_000), ""),
    );
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));

    // Early stopping on a held-out set: 80,000 rows to train, 20,000 to stop on.
    macro_rules! eval_set {
        ($name:literal, $model:expr) => {
            g.bench_function(concat!("fit_eval_set/", $name), |b| {
                b.iter_batched(
                    || {
                        (
                            fresh(&train_rows).without_stats("exam_score"),
                            fresh(&eval_rows).without_stats("exam_score"),
                        )
                    },
                    |(t, e)| {
                        let mut model = $model;
                        model.fit_eval_set(&t, "exam_score", &e);
                        black_box(model)
                    },
                    BatchSize::PerIteration,
                )
            });
        };
    }
    eval_set!(
        "XGBRegressor",
        XGBRegressor::new().early_stopping_rounds(10)
    );
    eval_set!(
        "LGBMRegressor",
        LGBMRegressor::new().early_stopping_rounds(10)
    );
    eval_set!(
        "HistGradientBoostingRegressor",
        HistGradientBoostingRegressor::new().early_stopping(true)
    );
    train(
        &mut g,
        "HistGradientBoostingRegressor/early_stopping",
        HistGradientBoostingRegressor::new().early_stopping(true),
        &rows,
        "exam_score",
    );

    // The other regression losses, 100 rounds each.
    for loss in ["absolute_error", "quantile", "poisson", "gamma"] {
        let model = HistGradientBoostingRegressor::new().early_stopping(false);
        let model = if loss == "quantile" {
            model.quantile(0.5)
        } else {
            model
        }
        .loss(loss);
        train(
            &mut g,
            &format!("HistGradientBoostingRegressor/{loss}"),
            model,
            &rows,
            "exam_score",
        );
    }
    for objective in [
        "reg:absoluteerror",
        "reg:quantileerror",
        "reg:pseudohubererror",
        "count:poisson",
        "reg:gamma",
        "reg:tweedie",
    ] {
        train(
            &mut g,
            &format!("XGBRegressor/{objective}"),
            XGBRegressor::new().objective(objective),
            &rows,
            "exam_score",
        );
    }
    for objective in [
        "regression_l1",
        "huber",
        "fair",
        "quantile",
        "mape",
        "poisson",
        "gamma",
        "tweedie",
    ] {
        train(
            &mut g,
            &format!("LGBMRegressor/{objective}"),
            LGBMRegressor::new().objective(objective),
            &rows,
            "exam_score",
        );
    }

    // Out-of-bag scores, bagging of a linear model, stacking with the features passed through.
    train(
        &mut g,
        "RandomForestRegressor/oob_score",
        RandomForestRegressor::new()
            .n_estimators(10)
            .oob_score(true),
        &rows,
        "exam_score",
    );
    train(
        &mut g,
        "ExtraTreesRegressor/oob_score",
        ExtraTreesRegressor::new()
            .n_estimators(10)
            .bootstrap(true)
            .oob_score(true),
        &rows,
        "exam_score",
    );
    train(
        &mut g,
        "BaggingRegressor(LinearRegression)",
        BaggingRegressor::new(LinearRegression::new()).n_estimators(10),
        &rows,
        "exam_score",
    );
    let stack = StackingRegressor::new()
        .add("ridge", Ridge::new())
        .add("tree", DecisionTreeRegressor::new().max_depth(8))
        .passthrough(true);
    train(
        &mut g,
        "StackingRegressor/passthrough",
        stack,
        &rows,
        "exam_score",
    );

    // Out-of-fold predictions of a regressor, a booster and a multiclass model, and the
    // multiclass stratified split.
    let kfold: KFold = KFold::new();
    let stratified: StratifiedKFold = StratifiedKFold::new().shuffle(true);
    g.bench_function("oof/LinearRegression", |b| {
        b.iter_batched(
            || fresh(&rows).without_stats("exam_score"),
            |ds| {
                black_box(cross_val_predict(
                    &LinearRegression::new(),
                    &ds,
                    "exam_score",
                    kfold,
                    "predict",
                ))
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("oof/HistGradientBoostingRegressor", |b| {
        b.iter_batched(
            || fresh(&rows).without_stats("exam_score"),
            |ds| {
                black_box(cross_val_predict(
                    &HistGradientBoostingRegressor::new(),
                    &ds,
                    "exam_score",
                    kfold,
                    "predict",
                ))
            },
            BatchSize::PerIteration,
        )
    });
    let classes: Dataset = s6e1.select(&[&NUMERIC[..], &["exam_difficulty"]].concat());
    let class_rows: Dataset = Dataset::new(classes.dataframe().slice(0, ROWS), "");
    // No stats for the target: the classes are found inside the timing.
    g.bench_function("oof/LogisticRegression/multiclass", |b| {
        b.iter_batched(
            || class_rows.drop(&[]).without_stats("exam_difficulty"),
            |ds| {
                black_box(cross_val_predict(
                    &LogisticRegression::new(),
                    &ds,
                    "exam_difficulty",
                    stratified,
                    "predict_proba",
                ))
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("split/StratifiedKFold/multiclass", |b| {
        b.iter_batched(
            || classes.drop(&[]).without_stats("exam_difficulty"),
            |ds| black_box(stratified.split(&ds, "exam_difficulty")),
            BatchSize::PerIteration,
        )
    });

    // A fitted search answers as its best model.
    let heart_rows: Dataset = Dataset::new(s6e2.dataframe().slice(0, ROWS), "");
    let mut search = GridSearchCV::new(DecisionTreeClassifier::new())
        .cv(stratified)
        .scoring("accuracy")
        .param_grid("max_depth", [2, 4]);
    search.fit(&heart_rows, HEART);
    g.bench_function("GridSearchCV/predict", |b| {
        b.iter(|| black_box(search.predict(&heart_rows)))
    });
    g.bench_function("GridSearchCV/predict_proba", |b| {
        b.iter(|| black_box(search.predict_proba(&heart_rows)))
    });
    g.bench_function("GridSearchCV/score", |b| {
        b.iter(|| black_box(search.score(&heart_rows, HEART)))
    });

    // Save and load of the models persist.rs leaves out, and XGBoost's JSON of a classifier.
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("coverage");
    std::fs::create_dir_all(&dir).unwrap();
    let (mut linear, mut tree, mut hgb) = (
        LinearRegression::new(),
        DecisionTreeRegressor::new(),
        HistGradientBoostingRegressor::new(),
    );
    let (mut lgbm, mut catboost) = (
        LGBMRegressor::new(),
        CatBoostRegressor::new().iterations(100),
    );
    linear.fit(&rows, "exam_score");
    tree.fit(&rows, "exam_score");
    hgb.fit(&rows, "exam_score");
    lgbm.fit(&rows, "exam_score");
    catboost.fit(&rows, "exam_score");
    persist(&mut g, "LinearRegression", &linear, &dir);
    persist(&mut g, "DecisionTreeRegressor", &tree, &dir);
    persist(&mut g, "HistGradientBoostingRegressor", &hgb, &dir);
    persist(&mut g, "LGBMRegressor", &lgbm, &dir);
    persist(&mut g, "CatBoostRegressor", &catboost, &dir);
    let mut xgb = XGBClassifier::new();
    xgb.fit(&heart_rows, HEART);
    let exported: PathBuf = dir.join("xgb-classifier.json");
    g.bench_function("export/XGBClassifier", |b| {
        b.iter(|| xgb.try_save_model(&exported).unwrap())
    });
    g.finish();
}

/// A run of the journal made this model again (rusmlai only: Python has no model journal; its
/// nearest, `joblib.load`, is `load/*` above).
fn load_run(c: &mut Criterion) {
    let csv: PathBuf = common::scratch_csv("coverage_runs");
    let ds: Dataset = read_csv(&csv).drop(&["id"]);
    LinearRegression::new().fit(
        &ds.select(&[&NUMERIC[..], &["exam_score"]].concat()),
        "exam_score",
    ); // r01
    regressor_pipeline().fit(&ds, "exam_score"); // r02
    let numbers: Dataset = ds.select(&[&NUMERIC[..], &["exam_score"]].concat());
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));
    g.bench_function("load_run/LinearRegression", |b| {
        b.iter(|| {
            let mut model = LinearRegression::new();
            model.load_run(&numbers, "r01");
            black_box(model)
        })
    });
    g.bench_function("load_run/Pipeline(Ridge)", |b| {
        b.iter(|| {
            let mut model = regressor_pipeline();
            model.load_run(&ds, "r02");
            black_box(model)
        })
    });
    g.finish();
}

/// Every model type, on 20,000 rows: save / load where `models` and `persist.rs` leave the type
/// out, and `load_run` (rusmlai only) for all but the two `load_run` times. Then the boosting
/// classifiers' eval set, the other two native exports, stacking's `transform` and
/// `try_evaluate`. The tables are CSV files of their own, so every fit is a journal run.
fn every_type(c: &mut Criterion) {
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("coverage_types");
    let _ = std::fs::remove_dir_all(&dir); // a CSV's runs number from r01
    std::fs::create_dir_all(&dir).unwrap();
    let csv = |name: &str, data: &Dataset| -> Dataset {
        let path: PathBuf = dir.join(name);
        Dataset::new(data.dataframe().slice(0, 20_000), "").to_csv(&path);
        read_csv(&path)
    };
    let reg: Dataset = csv("regression.csv", &ordinal(&source("s6e1")));
    let clf: Dataset = csv("classification.csv", &source("s6e2"));
    let mut g = c.benchmark_group("coverage");
    g.sample_size(10).measurement_time(common::seconds(5));

    // Fits, which makes the table's next run, then times `load_run` of it.
    macro_rules! run {
        ($runs:ident, $data:ident, $target:expr, $name:literal, $new:expr) => {{
            let mut model = $new;
            model.fit(&$data, $target);
            $runs += 1;
            let id: String = format!("r{:02}", $runs);
            g.bench_function(concat!("load_run/", $name), |b| {
                b.iter(|| {
                    let mut again = $new;
                    again.load_run(&$data, &id);
                    black_box(again)
                })
            });
            model
        }};
    }
    macro_rules! saved {
        ($runs:ident, $data:ident, $target:expr, $name:literal, $new:expr) => {{
            let model = run!($runs, $data, $target, $name, $new);
            persist(&mut g, $name, &model, &dir);
            model
        }};
    }

    let mut r: usize = 0;
    let y: &str = "exam_score";
    saved!(r, reg, y, "DummyRegressor", DummyRegressor::new());
    saved!(r, reg, y, "Ridge", Ridge::new());
    saved!(r, reg, y, "Lasso", Lasso::new());
    saved!(r, reg, y, "ElasticNet", ElasticNet::new());
    saved!(r, reg, y, "RidgeCV", RidgeCV::new());
    saved!(
        r,
        reg,
        y,
        "ExtraTreesRegressor",
        ExtraTreesRegressor::new().n_estimators(10)
    );
    saved!(
        r,
        reg,
        y,
        "BaggingRegressor",
        BaggingRegressor::new(DecisionTreeRegressor::new())
    );
    // Their save / load rows are in `models` and `persist.rs`.
    run!(
        r,
        reg,
        y,
        "DecisionTreeRegressor",
        DecisionTreeRegressor::new()
    );
    run!(
        r,
        reg,
        y,
        "RandomForestRegressor",
        RandomForestRegressor::new().n_estimators(10)
    );
    run!(
        r,
        reg,
        y,
        "HistGradientBoostingRegressor",
        HistGradientBoostingRegressor::new().early_stopping(false)
    );
    run!(r, reg, y, "XGBRegressor", XGBRegressor::new());
    run!(r, reg, y, "LGBMRegressor", LGBMRegressor::new());
    run!(
        r,
        reg,
        y,
        "CatBoostRegressor",
        CatBoostRegressor::new().iterations(100)
    );

    let mut c: usize = 0;
    saved!(c, clf, HEART, "RidgeClassifier", RidgeClassifier::new());
    let logistic = saved!(
        c,
        clf,
        HEART,
        "LogisticRegression",
        LogisticRegression::new()
    );
    saved!(
        c,
        clf,
        HEART,
        "LogisticRegressionCV",
        LogisticRegressionCV::new()
    );
    saved!(
        c,
        clf,
        HEART,
        "DecisionTreeClassifier",
        DecisionTreeClassifier::new()
    );
    saved!(
        c,
        clf,
        HEART,
        "RandomForestClassifier",
        RandomForestClassifier::new().n_estimators(10)
    );
    saved!(
        c,
        clf,
        HEART,
        "ExtraTreesClassifier",
        ExtraTreesClassifier::new().n_estimators(10)
    );
    saved!(
        c,
        clf,
        HEART,
        "BaggingClassifier",
        BaggingClassifier::new(DecisionTreeClassifier::new())
    );
    saved!(
        c,
        clf,
        HEART,
        "AdaBoostClassifier",
        AdaBoostClassifier::new()
    );
    saved!(
        c,
        clf,
        HEART,
        "HistGradientBoostingClassifier",
        HistGradientBoostingClassifier::new().early_stopping(false)
    );
    saved!(c, clf, HEART, "XGBClassifier", XGBClassifier::new());
    let lgbm = saved!(c, clf, HEART, "LGBMClassifier", LGBMClassifier::new());
    let catboost = saved!(
        c,
        clf,
        HEART,
        "CatBoostClassifier",
        CatBoostClassifier::new().iterations(100)
    );

    // Early stopping of the classifiers: 16,000 rows to train, 4,000 to stop on. CatBoost takes
    // no eval set yet.
    let train_rows: Dataset = Dataset::new(clf.dataframe().slice(0, 16_000), "");
    let eval_rows: Dataset = Dataset::new(clf.dataframe().slice(16_000, 4_000), "");
    macro_rules! eval_set {
        ($name:literal, $model:expr) => {
            g.bench_function(concat!("fit_eval_set/", $name), |b| {
                b.iter_batched(
                    || {
                        (
                            fresh(&train_rows).without_stats(HEART),
                            fresh(&eval_rows).without_stats(HEART),
                        )
                    },
                    |(t, e)| {
                        let mut model = $model;
                        model.fit_eval_set(&t, HEART, &e);
                        black_box(model)
                    },
                    BatchSize::PerIteration,
                )
            });
        };
    }
    eval_set!(
        "XGBClassifier",
        XGBClassifier::new().early_stopping_rounds(10)
    );
    eval_set!(
        "LGBMClassifier",
        LGBMClassifier::new().early_stopping_rounds(10)
    );
    eval_set!(
        "HistGradientBoostingClassifier",
        HistGradientBoostingClassifier::new().early_stopping(true)
    );

    let exported: PathBuf = dir.join("lgbm-classifier.txt");
    g.bench_function("export/LGBMClassifier", |b| {
        b.iter(|| lgbm.try_save_model(&exported).unwrap())
    });
    let exported: PathBuf = dir.join("catboost-classifier.json");
    g.bench_function("export/CatBoostClassifier", |b| {
        b.iter(|| catboost.try_save_model(&exported).unwrap())
    });
    g.bench_function("evaluate/LogisticRegression", |b| {
        b.iter(|| black_box(logistic.try_evaluate(&clf, HEART, "accuracy").unwrap()))
    });

    // Stacks cannot be saved, so `transform` is all they add here.
    let mut regressors = StackingRegressor::new()
        .add("ridge", Ridge::new())
        .add("tree", DecisionTreeRegressor::new().max_depth(8));
    regressors.fit(&reg, y);
    g.bench_function("transform/StackingRegressor", |b| {
        b.iter(|| black_box(regressors.transform(&reg)))
    });
    let mut classifiers = StackingClassifier::new()
        .add("logistic", LogisticRegression::new())
        .add("tree", DecisionTreeClassifier::new().max_depth(8));
    classifiers.fit(&clf, HEART);
    g.bench_function("transform/StackingClassifier", |b| {
        b.iter(|| black_box(classifiers.transform(&clf)))
    });
    g.finish();
}

criterion_group!(
    benches,
    preprocess,
    pipelines,
    metrics_and_charts,
    models,
    load_run,
    every_type
);
criterion_main!(benches);
