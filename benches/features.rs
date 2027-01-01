//! The features of 2026-12-22 and 23, against `benches/python/features.py` (same rows, settings and
//! calls): rankers and NDCG, dropout, one-sided sampling and constraints in the boosters, SHAP
//! values, permutation importance, randomized search and the two curves, naive Bayes, PCA, the
//! samplers, the newer splitters, warm start, skops files and the newer charts. Fits use S6E1's
//! first 100,000 rows (text as ordinal codes); the cheap steps use the whole of S6E1 or S6E2.
//! Every table is in memory: no model cache. `BENCH_ROWS=2000` cuts every table, to try the file.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{
    BatchSize, BenchmarkGroup, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use rusmlai::polars::prelude::{Column, DataFrame, NamedFrom, Series};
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
const TARGET: &str = "exam_score";
const HEART: &str = "Heart Disease";
/// Rows of each query of the ranking table.
const QUERY: usize = 100;

type Group<'a> = BenchmarkGroup<'a, WallTime>;

fn head(ds: &Dataset, rows: usize) -> Dataset {
    Dataset::new(ds.dataframe().head(Some(rows)), "")
}

fn source(name: &str) -> Dataset {
    let path: PathBuf = PathBuf::from(format!(
        "{}/tests/fixtures/{name}/train.csv",
        env!("CARGO_MANIFEST_DIR")
    ));
    let rows: usize = std::env::var("BENCH_ROWS").map_or(usize::MAX, |n| n.parse().unwrap());
    head(&Dataset::new(common::load(&path), "").drop(&["id"]), rows)
}

fn with(ds: &Dataset, columns: &[Column]) -> Dataset {
    Dataset::new(ds.dataframe().hstack(columns).unwrap(), "")
}

/// A copy with no buckets on its columns and no stats of the target: scikit-learn bins every
/// fit, and finds the classes or the mean in it.
fn fresh(ds: &Dataset, target: &str) -> Dataset {
    Dataset::new(ds.dataframe().clone(), "").without_stats(target)
}

/// S6E1 with its text columns as ordinal codes: the codes first, then the numbers.
fn codes(s6e1: &Dataset) -> Dataset {
    ColumnTransformer::new()
        .add("cat", &TEXT, steps![OrdinalEncoder::new()])
        .remainder("passthrough")
        .verbose_feature_names_out(false)
        .fit_transform(s6e1)
}

fn train<M: Model + Clone>(g: &mut Group, name: &str, model: M, data: &Dataset, target: &str) {
    let mut fitted: M = model.clone();
    fitted.fit(data, target);
    eprintln!(
        "{name}: train score {:?}",
        fitted.try_evaluate(data, target, "").unwrap()
    );
    g.bench_function(format!("fit/{name}"), |b| {
        b.iter_batched(
            || fresh(data, target),
            |ds| {
                let mut m: M = model.clone();
                m.fit(&ds, target);
                black_box(m)
            },
            BatchSize::PerIteration,
        )
    });
}

fn ranking(c: &mut Criterion) {
    let rows: Dataset = head(&codes(&source("s6e1")), 100_000);
    let scores: Vec<f64> = rows.to_list(TARGET);
    // Queries of 100 rows; the label is the score's fifth, 0 to 4.
    let label: Vec<i64> = scores
        .iter()
        .map(|s| ((s / 20.0) as i64).clamp(0, 4))
        .collect();
    let query: Vec<i64> = (0..scores.len()).map(|i| (i / QUERY) as i64).collect();
    let (y, qid): (Series, Series) = (
        Series::new("label".into(), label),
        Series::new("query".into(), query),
    );
    let data: Dataset = with(
        &rows.drop(&[TARGET]),
        &[y.clone().into(), qid.clone().into()],
    );
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));
    train(&mut g, "XGBRanker", XGBRanker::new("query"), &data, "label");
    train(
        &mut g,
        "LGBMRanker",
        LGBMRanker::new("query"),
        &data,
        "label",
    );
    let (mut xgb, mut lgbm) = (XGBRanker::new("query"), LGBMRanker::new("query"));
    xgb.fit(&data, "label");
    lgbm.fit(&data, "label");
    g.bench_function("predict/XGBRanker", |b| {
        b.iter(|| black_box(xgb.predict(&data)))
    });
    g.bench_function("predict/LGBMRanker", |b| {
        b.iter(|| black_box(lgbm.predict(&data)))
    });
    let ranked: Series = xgb.predict(&data);
    g.bench_function("metric/ndcg_score", |b| {
        b.iter(|| black_box(ndcg_score(&y, &ranked, &qid, None)))
    });
    g.finish();
}

fn boosting_modes(c: &mut Criterion) {
    let rows: Dataset = head(&codes(&source("s6e1")), 100_000);
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));
    let signs = [("study_hours", 1), ("class_attendance", 1)];
    let xgb = XGBRegressor::new;
    let lgbm = LGBMRegressor::new;
    train(
        &mut g,
        "XGBRegressor/dart",
        xgb().rate_drop(0.1),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "LGBMRegressor/dart",
        lgbm().boosting_type("dart"),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "LGBMRegressor/goss",
        lgbm().data_sample_strategy("goss"),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "LGBMRegressor/rf",
        lgbm().boosting_type("rf").subsample(0.8).subsample_freq(1),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "XGBRegressor/monotone_constraints",
        xgb().monotone_constraints(&signs),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "LGBMRegressor/interaction_constraints",
        lgbm().interaction_constraints(vec![TEXT.to_vec(), NUMERIC.to_vec()]),
        &rows,
        TARGET,
    );
    train(
        &mut g,
        "HistGradientBoostingRegressor/monotonic_cst",
        HistGradientBoostingRegressor::new()
            .early_stopping(false)
            .monotonic_cst(&signs),
        &rows,
        TARGET,
    );
    g.finish();
}

fn explain(c: &mut Criterion) {
    let rows: Dataset = head(&codes(&source("s6e1")), 100_000);
    let (some, more): (Dataset, Dataset) = (head(&rows, 10_000), head(&rows, 20_000));
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));
    let (mut xgb, mut lgbm, mut ridge) = (XGBRegressor::new(), LGBMRegressor::new(), Ridge::new());
    let mut hgb = HistGradientBoostingRegressor::new().early_stopping(false);
    xgb.fit(&rows, TARGET);
    lgbm.fit(&rows, TARGET);
    ridge.fit(&rows, TARGET);
    hgb.fit(&rows, TARGET);
    let mean = |e: &Explanation| -> f64 {
        let hours: Vec<f64> = e.values[0].to_list("study_hours");
        hours.iter().map(|v| v.abs()).sum::<f64>() / hours.len() as f64
    };
    let explained: Explanation = TreeExplainer::new(&xgb).shap_values(&some);
    eprintln!(
        "shap: mean |study_hours| XGBRegressor {:.6}, LGBMRegressor {:.6}",
        mean(&explained),
        mean(&TreeExplainer::new(&lgbm).shap_values(&some)),
    );
    g.bench_function("shap/XGBRegressor", |b| {
        b.iter(|| black_box(TreeExplainer::new(&xgb).shap_values(&some)))
    });
    g.bench_function("shap/LGBMRegressor", |b| {
        b.iter(|| black_box(TreeExplainer::new(&lgbm).shap_values(&some)))
    });
    // rusmlai only: the venv has no `shap`.
    g.bench_function("shap/LinearExplainer", |b| {
        b.iter(|| black_box(LinearExplainer::new(&ridge, &rows).shap_values(&rows)))
    });
    let shuffled = || {
        permutation_importance(&hgb, &more, TARGET, "r2", 5, 42, 1.0).to_list("importances_mean")
    };
    eprintln!("permutation_importance: {:.4?}", shuffled());
    g.bench_function("permutation_importance", |b| {
        b.iter(|| black_box(shuffled()))
    });
    // rusmlai only, as the scree plot below: no twin draws the same chart.
    g.bench_function("chart/beeswarm", |b| {
        b.iter(|| black_box(explained.beeswarm().svg()))
    });
    g.finish();
}

fn searches(c: &mut Criterion) {
    let rows: Dataset = head(&codes(&source("s6e1")), 100_000);
    let tree = DecisionTreeRegressor::new;
    let folds: KFold = KFold::new();
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));
    let search = || {
        RandomizedSearchCV::new(tree())
            .param_distributions("max_depth", [4, 6, 8, 10])
            .param_distributions("min_samples_leaf", [1, 10, 100])
            .n_iter(5)
            .cv(folds)
            .scoring("r2")
    };
    let mut best = search();
    best.fit(&rows, TARGET);
    eprintln!(
        "RandomizedSearchCV: max_depth {:?}, min_samples_leaf {:?}, best {:.6}",
        best.cv_results_.to_list("param_max_depth"),
        best.cv_results_.to_list("param_min_samples_leaf"),
        best.best_score_
    );
    g.bench_function("fit/RandomizedSearchCV", |b| {
        b.iter_batched(
            || fresh(&rows, TARGET),
            |ds| {
                let mut s = search();
                s.fit(&ds, TARGET);
                black_box(s)
            },
            BatchSize::PerIteration,
        )
    });
    let sizes: [f64; 5] = [0.1, 0.325, 0.55, 0.775, 1.0];
    let learned =
        |ds: &Dataset| learning_curve(&tree().max_depth(8), ds, TARGET, sizes, folds, "r2");
    let curve: LearningCurve = learned(&rows);
    eprintln!(
        "learning_curve: {:?}, last test {:.6?}",
        curve.0, curve.2[4]
    );
    g.bench_function("learning_curve", |b| {
        b.iter_batched(
            || fresh(&rows, TARGET),
            |ds| black_box(learned(&ds)),
            BatchSize::PerIteration,
        )
    });
    g.bench_function("chart/LearningCurveDisplay", |b| {
        b.iter(|| black_box(LearningCurveDisplay::from_scores(&curve, "r2").svg()))
    });
    let valid = |ds: &Dataset| {
        validation_curve(&tree(), ds, TARGET, "max_depth", [2, 4, 6, 8], folds, "r2")
    };
    eprintln!("validation_curve: last test {:.6?}", valid(&rows).1[3]);
    g.bench_function("validation_curve", |b| {
        b.iter_batched(
            || fresh(&rows, TARGET),
            |ds| black_box(valid(&ds)),
            BatchSize::PerIteration,
        )
    });
    g.finish();
}

fn bayes_pca_samplers(c: &mut Criterion) {
    let s6e2: Dataset = source("s6e2");
    let text: Dataset = source("s6e1").select(&TEXT);
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));
    train(&mut g, "GaussianNB", GaussianNB::new(), &s6e2, HEART);
    train(
        &mut g,
        "CategoricalNB",
        CategoricalNB::new(),
        &text,
        "internet_access",
    );
    let (mut gaussian, mut categorical) = (GaussianNB::new(), CategoricalNB::new());
    gaussian.fit(&s6e2, HEART);
    categorical.fit(&text, "internet_access");
    g.bench_function("predict_proba/GaussianNB", |b| {
        b.iter(|| black_box(gaussian.predict_proba(&s6e2)))
    });
    g.bench_function("predict_proba/CategoricalNB", |b| {
        b.iter(|| black_box(categorical.predict_proba(&text)))
    });

    let numbers: Dataset = s6e2.drop(&[HEART]);
    let frame: DataFrame = numbers.dataframe().clone();
    for (name, solver) in [("PCA", "auto"), ("PCA/randomized", "randomized")] {
        let pca = || PCA::new().n_components(5).svd_solver(solver);
        let mut fitted: PCA = pca();
        fitted.fit(&numbers);
        eprintln!("{name}: {:.6?}", fitted.explained_variance_ratio_);
        g.bench_function(format!("fit/{name}"), |b| {
            b.iter_batched(
                || common::stats_free(frame.clone()),
                |ds| {
                    let mut p: PCA = pca();
                    p.fit(&ds);
                    black_box(p)
                },
                BatchSize::PerIteration,
            )
        });
        if solver == "auto" {
            g.bench_function("transform/PCA", |b| {
                b.iter(|| black_box(fitted.transform(&numbers)))
            });
            g.bench_function("chart/scree_plot", |b| {
                b.iter(|| black_box(fitted.scree_plot().svg()))
            });
        }
    }

    macro_rules! resample {
        ($name:literal, $sampler:expr) => {
            eprintln!(
                "{}: {} rows",
                $name,
                $sampler.fit_resample(&s6e2, HEART).height()
            );
            g.bench_function(concat!("fit_resample/", $name), |b| {
                b.iter_batched(
                    || fresh(&s6e2, HEART),
                    |ds| black_box($sampler.fit_resample(&ds, HEART)),
                    BatchSize::PerIteration,
                )
            });
        };
    }
    resample!("RandomOverSampler", RandomOverSampler::new());
    resample!("RandomUnderSampler", RandomUnderSampler::new());
    g.finish();
}

fn the_rest(c: &mut Criterion) {
    let s6e1: Dataset = source("s6e1");
    let rows: Dataset = head(&codes(&s6e1), 100_000);
    let mut g = c.benchmark_group("features");
    g.sample_size(10).measurement_time(common::seconds(5));

    let query: Vec<i64> = (0..s6e1.height()).map(|i| (i / QUERY) as i64).collect();
    let grouped: Dataset = with(&s6e1, &[Column::new("query".into(), query)]);
    // A fresh table each time: the groups are found in the timing.
    g.bench_function("split/GroupKFold", |b| {
        b.iter_batched(
            || fresh(&grouped, "query"),
            |ds| black_box(GroupKFold::new("query").split(&ds)),
            BatchSize::PerIteration,
        )
    });
    g.bench_function("split/ShuffleSplit", |b| {
        b.iter(|| black_box(ShuffleSplit::new().n_splits(5).test_size(0.2).split(&s6e1)))
    });
    g.bench_function("split/TimeSeriesSplit", |b| {
        b.iter(|| black_box(TimeSeriesSplit::new().split(&s6e1)))
    });
    g.bench_function("split/RepeatedKFold", |b| {
        b.iter(|| black_box(RepeatedKFold::new().n_splits(5).n_repeats(2).split(&s6e1)))
    });

    // 5 trees, then 5 more on top: both fits in the timing.
    g.bench_function("fit/RandomForestRegressor/warm_start", |b| {
        b.iter_batched(
            || fresh(&rows, TARGET),
            |ds| {
                let mut forest = RandomForestRegressor::new()
                    .n_estimators(5)
                    .warm_start(true);
                forest.fit(&ds, TARGET);
                let mut forest = forest.n_estimators(10);
                forest.fit(&ds, TARGET);
                black_box(forest)
            },
            BatchSize::PerIteration,
        )
    });

    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("features");
    std::fs::create_dir_all(&dir).unwrap();
    let mut forest = RandomForestRegressor::new().n_estimators(10);
    let mut hgb = HistGradientBoostingRegressor::new().early_stopping(false);
    forest.fit(&rows, TARGET);
    hgb.fit(&rows, TARGET);
    let (forest_path, hgb_path) = (dir.join("forest.skops"), dir.join("hgb.skops"));
    g.bench_function("skops/RandomForestRegressor", |b| {
        b.iter(|| forest.try_save_skops(&forest_path).unwrap())
    });
    g.bench_function("skops/HistGradientBoostingRegressor", |b| {
        b.iter(|| hgb.try_save_skops(&hgb_path).unwrap())
    });

    // The regions of a model of two features, with 1,000 rows on top, on both sides.
    let plane: Dataset = head(
        &s6e1.select(&["study_hours", "class_attendance", "internet_access"]),
        1000,
    );
    let mut logistic = LogisticRegression::new();
    logistic.fit(&plane, "internet_access");
    g.bench_function("chart/DecisionBoundaryDisplay", |b| {
        b.iter(|| {
            black_box(
                DecisionBoundaryDisplay::from_estimator(&logistic, &plane, "internet_access", "")
                    .svg(),
            )
        })
    });
    g.finish();
}

criterion_group!(
    benches,
    ranking,
    boosting_modes,
    explain,
    searches,
    bayes_pca_samplers,
    the_rest
);
criterion_main!(benches);
