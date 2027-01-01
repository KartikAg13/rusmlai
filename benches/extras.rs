//! The pieces added on 2026-11-18 from the Kaggle S6 winners' notebooks, against
//! `benches/python/extras.py` (same rows, settings and calls): the ROC metrics, the shuffled
//! splitters, out-of-fold predictions, `RidgeCV`, stacking, `TargetEncoder`,
//! `KBinsDiscretizer`, `QuantileTransformer`, `CountEncoder`, `compute_sample_weight` and Extra
//! Trees. S6E1 (630,000 rows, 4 numbers and 7 text columns, a number target) for the
//! regressors and encoders, S6E2 (630,000 rows, 13 numbers, a binary text target) for the
//! classifiers. Every table is in memory, so nothing goes into a model cache.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rusmlai::polars::prelude::{DataFrame, Series};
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

fn source(name: &str) -> Dataset {
    let csv: String = format!(
        "{}/tests/fixtures/{name}/train.csv",
        env!("CARGO_MANIFEST_DIR")
    );
    Dataset::new(common::load(&PathBuf::from(csv)), "").drop(&["id"])
}

fn extras(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let s6e2: Dataset = source("s6e2");
    assert_eq!((s6e1.shape(), s6e2.shape()), ((630_000, 12), (630_000, 14)));
    // S6E2's numbers scaled, the target passed through: what the logistic models read.
    let scaled: Dataset = ColumnTransformer::new()
        .add("num", &[], steps![StandardScaler::new()])
        .verbose_feature_names_out(false)
        .fit_transform(&s6e2.drop(&[HEART]))
        .dataframe()
        .clone()
        .hstack(&[s6e2.dataframe().column(HEART).unwrap().clone()])
        .map(|frame: DataFrame| Dataset::new(frame, ""))
        .unwrap();
    // S6E1's design matrix: the numbers scaled and the text one-hot, the target passed through.
    let design: Dataset = ColumnTransformer::new()
        .add("num", &NUMERIC, steps![StandardScaler::new()])
        .add("cat", &TEXT, steps![OneHotEncoder::new()])
        .remainder("passthrough")
        .fit_transform(&s6e1);
    let design: Dataset = Dataset::new(design.dataframe().clone(), "");
    assert_eq!(design.width(), 31);

    let y: Series = s6e2
        .dataframe()
        .column(HEART)
        .unwrap()
        .as_materialized_series()
        .clone();
    let mut logistic: LogisticRegression = LogisticRegression::new();
    logistic.fit(&scaled, HEART);
    let score: Series = logistic
        .predict_proba(&scaled)
        .dataframe()
        .column("Presence")
        .unwrap()
        .as_materialized_series()
        .clone();
    let predicted: Series = logistic.predict(&scaled);
    eprintln!(
        "roc_auc {:.6}, balanced accuracy {:.6}",
        roc_auc_score(&y, &score),
        balanced_accuracy_score(&y, &predicted)
    );

    let mut g = c.benchmark_group("extras");
    g.sample_size(10).measurement_time(common::seconds(10));
    g.bench_function("metric/roc_auc_score", |b| {
        b.iter(|| black_box(roc_auc_score(&y, &score)))
    });
    g.bench_function("metric/roc_curve", |b| {
        b.iter(|| black_box(roc_curve(&y, &score, "")))
    });
    g.bench_function("metric/balanced_accuracy_score", |b| {
        b.iter(|| black_box(balanced_accuracy_score(&y, &predicted)))
    });
    g.bench_function("metric/compute_sample_weight", |b| {
        b.iter(|| black_box(compute_sample_weight("balanced", &y)))
    });
    // The model charts (2026-11-21), to a finished SVG; scikit-learn's side saves an SVG too.
    let mut linear: LinearRegression = LinearRegression::new();
    linear.fit(&design, "exam_score");
    let (actual, fitted): (Series, Series) = (
        design
            .dataframe()
            .column("exam_score")
            .unwrap()
            .as_materialized_series()
            .clone(),
        linear.predict(&design),
    );
    // The prediction-error charts on the first 1,000 rows on both sides, every one drawn (a
    // sample of 630,000 would draw other rows than scikit-learn's `subsample`).
    let (actual_1000, fitted_1000): (Series, Series) =
        (actual.head(Some(1000)), fitted.head(Some(1000)));
    let design_1000: Dataset = Dataset::new(design.dataframe().head(Some(1000)), "");
    g.bench_function("metric/confusion_matrix", |b| {
        b.iter(|| black_box(confusion_matrix(&y, &predicted, "")))
    });
    g.bench_function("metric/precision_recall_curve", |b| {
        b.iter(|| black_box(precision_recall_curve(&y, &score, "")))
    });
    g.bench_function("metric/average_precision_score", |b| {
        b.iter(|| black_box(average_precision_score(&y, &score, "")))
    });
    g.bench_function("metric/calibration_curve", |b| {
        b.iter(|| black_box(calibration_curve(&y, &score, 10, "uniform", "")))
    });
    g.bench_function("chart/ConfusionMatrixDisplay", |b| {
        b.iter(|| black_box(ConfusionMatrixDisplay::from_predictions(&y, &predicted, "").svg()))
    });
    g.bench_function("chart/RocCurveDisplay", |b| {
        b.iter(|| black_box(RocCurveDisplay::from_predictions(&y, &score, "").svg()))
    });
    g.bench_function("chart/PrecisionRecallDisplay", |b| {
        b.iter(|| black_box(PrecisionRecallDisplay::from_predictions(&y, &score, "").svg()))
    });
    g.bench_function("chart/CalibrationDisplay", |b| {
        b.iter(|| {
            black_box(CalibrationDisplay::from_predictions(&y, &score, 10, "uniform", "").svg())
        })
    });
    g.bench_function("chart/PredictionErrorDisplay", |b| {
        b.iter(|| {
            black_box(
                PredictionErrorDisplay::from_predictions(
                    &actual_1000,
                    &fitted_1000,
                    "residual_vs_predicted",
                )
                .svg(),
            )
        })
    });
    g.bench_function("chart_from_estimator/ConfusionMatrixDisplay", |b| {
        b.iter(|| {
            black_box(ConfusionMatrixDisplay::from_estimator(&logistic, &scaled, HEART, "").svg())
        })
    });
    g.bench_function("chart_from_estimator/RocCurveDisplay", |b| {
        b.iter(|| black_box(RocCurveDisplay::from_estimator(&logistic, &scaled, HEART, "").svg()))
    });
    g.bench_function("chart_from_estimator/PrecisionRecallDisplay", |b| {
        b.iter(|| {
            black_box(PrecisionRecallDisplay::from_estimator(&logistic, &scaled, HEART, "").svg())
        })
    });
    g.bench_function("chart_from_estimator/CalibrationDisplay", |b| {
        b.iter(|| {
            black_box(
                CalibrationDisplay::from_estimator(&logistic, &scaled, HEART, 10, "uniform", "")
                    .svg(),
            )
        })
    });
    g.bench_function("chart_from_estimator/PredictionErrorDisplay", |b| {
        b.iter(|| {
            black_box(
                PredictionErrorDisplay::from_estimator(
                    &linear,
                    &design_1000,
                    "exam_score",
                    "residual_vs_predicted",
                )
                .svg(),
            )
        })
    });
    // The everyday metrics (2026-12-20): regression ones on S6E1's least squares fit, class ones
    // on S6E2's logistic predictions.
    let proba: Dataset = logistic.predict_proba(&scaled);
    g.bench_function("metric/r2_score", |b| {
        b.iter(|| black_box(r2_score(&actual, &fitted)))
    });
    g.bench_function("metric/mean_squared_error", |b| {
        b.iter(|| black_box(mean_squared_error(&actual, &fitted)))
    });
    g.bench_function("metric/root_mean_squared_error", |b| {
        b.iter(|| black_box(root_mean_squared_error(&actual, &fitted)))
    });
    g.bench_function("metric/mean_absolute_error", |b| {
        b.iter(|| black_box(mean_absolute_error(&actual, &fitted)))
    });
    g.bench_function("metric/accuracy_score", |b| {
        b.iter(|| black_box(accuracy_score(&y, &predicted)))
    });
    g.bench_function("metric/log_loss", |b| {
        b.iter(|| black_box(log_loss(&y, &proba)))
    });
    g.bench_function("metric/precision_score", |b| {
        b.iter(|| black_box(precision_score(&y, &predicted, "Presence", "binary")))
    });
    g.bench_function("metric/recall_score", |b| {
        b.iter(|| black_box(recall_score(&y, &predicted, "Presence", "binary")))
    });
    g.bench_function("metric/f1_score", |b| {
        b.iter(|| black_box(f1_score(&y, &predicted, "Presence", "binary")))
    });
    g.bench_function("metric/classification_report", |b| {
        b.iter(|| black_box(classification_report(&y, &predicted)))
    });
    // statsmodels' OLS table: a fit plus the standard errors, t and p values, formatted (its
    // `summary()` formats every number into its tables).
    let unread = || design.drop(&[]).without_stats("exam_score");
    g.bench_function("summary/LinearRegression", |b| {
        b.iter_batched(
            unread,
            |data| {
                let mut model: LinearRegression = LinearRegression::new();
                model.fit(&data, "exam_score");
                black_box(model.try_summary(&data, "exam_score").unwrap().to_string())
            },
            BatchSize::PerIteration,
        )
    });
    let kfold: KFold = KFold::new().shuffle(true);
    let stratified: StratifiedKFold = StratifiedKFold::new().shuffle(true);
    g.bench_function("split/KFold", |b| b.iter(|| black_box(kfold.split(&s6e2))));
    // No stats for the target here and in the fits below: the classes are found inside the
    // timing, as scikit-learn finds them.
    g.bench_function("split/StratifiedKFold", |b| {
        b.iter_batched(
            || s6e2.drop(&[]).without_stats(HEART),
            |fresh| black_box(stratified.split(&fresh, HEART)),
            BatchSize::PerIteration,
        )
    });
    g.bench_function("oof/LogisticRegression", |b| {
        b.iter_batched(
            || scaled.drop(&[]).without_stats(HEART),
            |fresh| {
                black_box(cross_val_predict(
                    &LogisticRegression::new(),
                    &fresh,
                    HEART,
                    stratified,
                    "predict_proba",
                ))
            },
            BatchSize::PerIteration,
        )
    });
    let tree: DecisionTreeClassifier = DecisionTreeClassifier::new().max_depth(4);
    // A fresh dataset each time: the trees' buckets stay on the columns (scikit-learn sorts
    // every fit).
    let heart: DataFrame = s6e2.dataframe().clone();
    g.bench_function("cross_val_score/DecisionTreeClassifier", |b| {
        b.iter_batched(
            || Dataset::new(heart.clone(), "").without_stats(HEART),
            |fresh| {
                black_box(cross_val_score(
                    &tree, &fresh, HEART, stratified, "accuracy",
                ))
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("fit/GridSearchCV", |b| {
        b.iter_batched(
            || Dataset::new(heart.clone(), "").without_stats(HEART),
            |fresh| {
                let mut search = GridSearchCV::new(tree.clone())
                    .cv(stratified)
                    .scoring("accuracy")
                    .param_grid("max_depth", [2, 4]);
                search.fit(&fresh, HEART);
                black_box(search)
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("fit/RidgeCV", |b| {
        b.iter_batched(
            unread,
            |data| {
                let mut model: RidgeCV = RidgeCV::new();
                model.fit(&data, "exam_score");
                black_box(model)
            },
            BatchSize::PerIteration,
        )
    });
    let stack = || {
        StackingClassifier::new()
            .add("logistic", LogisticRegression::new())
            .add("tree", DecisionTreeClassifier::new().max_depth(8))
    };
    let mut fitted = stack();
    fitted.fit(&scaled, HEART);
    eprintln!("stack train accuracy {:.6}", fitted.score(&scaled, HEART));
    // A fresh dataset each time: the trees' buckets stay on the columns, and scikit-learn
    // bins every fit.
    g.bench_function("fit/StackingClassifier", |b| {
        b.iter_batched(
            || Dataset::new(scaled.dataframe().clone(), "").without_stats(HEART),
            |fresh| {
                let mut model = stack();
                model.fit(&fresh, HEART);
                black_box(model)
            },
            BatchSize::PerIteration,
        )
    });

    let text: Dataset = s6e1.select(&[&TEXT[..], &["exam_score"]].concat());
    let numbers: Dataset = s6e1.select(&NUMERIC);
    // The encoders and the pipeline from tables with no stats, as scikit-learn computes what it
    // needs in each fit (`cached/*`: from the stats a read cached, rusmlai only).
    let free = |ds: &Dataset| {
        let frame: DataFrame = ds.dataframe().clone();
        move || common::stats_free(frame.clone())
    };
    g.bench_function("fit_transform/TargetEncoder", |b| {
        b.iter_batched(
            free(&text),
            |fresh| {
                black_box(
                    TargetEncoder::new()
                        .target_type("continuous")
                        .fit_transform(&fresh, "exam_score"),
                )
            },
            BatchSize::SmallInput,
        )
    });
    // A TargetEncoder inside a Pipeline: cross-fitted encodings of the training rows, then a
    // Ridge on them and the numbers.
    let pipe = || {
        let prep = ColumnTransformer::new()
            .add(
                "te",
                &TEXT,
                steps![TargetEncoder::new().target_type("continuous")],
            )
            .remainder("passthrough");
        Pipeline::new(prep, Ridge::new())
    };
    let mut fitted = pipe();
    fitted.fit(&s6e1, "exam_score");
    eprintln!(
        "Pipeline(TargetEncoder, Ridge): train r2 {:.6}",
        fitted.score(&s6e1, "exam_score")
    );
    g.bench_function("fit/Pipeline(TargetEncoder,Ridge)", |b| {
        b.iter_batched(
            free(&s6e1),
            |fresh| {
                let mut model = pipe();
                model.try_train(&fresh, "exam_score").unwrap();
                black_box(model)
            },
            BatchSize::SmallInput,
        )
    });
    g.bench_function("fit_transform/KBinsDiscretizer", |b| {
        b.iter_batched(
            free(&numbers),
            |fresh| black_box(KBinsDiscretizer::new().fit_transform(&fresh)),
            BatchSize::SmallInput,
        )
    });
    g.bench_function("fit_transform/QuantileTransformer", |b| {
        b.iter_batched(
            free(&numbers),
            |fresh| black_box(QuantileTransformer::new().fit_transform(&fresh)),
            BatchSize::SmallInput,
        )
    });
    // The counts computed in the timing, as pandas' value_counts computes them; `cached/*` reads
    // the counts a read cached.
    let categories: Dataset = s6e1.select(&TEXT);
    g.bench_function("fit_transform/CountEncoder", |b| {
        b.iter_batched(
            free(&categories),
            |fresh| black_box(CountEncoder::new().fit_transform(&fresh)),
            BatchSize::SmallInput,
        )
    });
    g.bench_function("cached/fit_transform/CountEncoder", |b| {
        b.iter(|| black_box(CountEncoder::new().fit_transform(&categories)))
    });

    // Extra Trees: 10 full trees, like the forests of `benches/python/forests.py`, on the
    // tables of the `tree` group of `benches/models.rs`.
    let codes: Dataset = ColumnTransformer::new()
        .add("cat", &TEXT, steps![OrdinalEncoder::new()])
        .remainder("passthrough")
        .fit_transform(&s6e1);
    let (codes, numbers2): (DataFrame, DataFrame) =
        (codes.dataframe().clone(), s6e2.dataframe().clone());
    let mut regressor = ExtraTreesRegressor::new().n_estimators(10);
    regressor.fit(&Dataset::new(codes.clone(), ""), "exam_score");
    let mut classifier = ExtraTreesClassifier::new().n_estimators(10);
    classifier.fit(&Dataset::new(numbers2.clone(), ""), HEART);
    let nodes =
        |trees: &[rusmlai::models::tree::Tree]| trees.iter().map(|t| t.node_count()).sum::<usize>();
    eprintln!(
        "ExtraTreesRegressor: nodes {} train r2 {:.6}; ExtraTreesClassifier: nodes {} train accuracy {:.6}",
        nodes(&regressor.estimators_),
        regressor.score(&Dataset::new(codes.clone(), ""), "exam_score"),
        nodes(&classifier.estimators_),
        classifier.score(&Dataset::new(numbers2.clone(), ""), HEART),
    );
    g.bench_function("fit/ExtraTreesRegressor", |b| {
        b.iter_batched(
            || Dataset::new(codes.clone(), "").without_stats("exam_score"),
            |ds| {
                let mut model = ExtraTreesRegressor::new().n_estimators(10);
                model.fit(&ds, "exam_score");
                black_box(model)
            },
            BatchSize::PerIteration,
        )
    });
    g.bench_function("fit/ExtraTreesClassifier", |b| {
        b.iter_batched(
            || Dataset::new(numbers2.clone(), "").without_stats(HEART),
            |ds| {
                let mut model = ExtraTreesClassifier::new().n_estimators(10);
                model.fit(&ds, HEART);
                black_box(model)
            },
            BatchSize::PerIteration,
        )
    });
    g.finish();
}

criterion_group!(benches, extras);
criterion_main!(benches);
