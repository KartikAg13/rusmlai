//! rusmlai's side of the classification bench (benches/run.sh): one classifier trained on
//! Kaggle S6E12 (binary) or S6E4 (multiclass), timed the way benches/python/classification.py
//! times its counterpart.
//!
//!     python3 benches/python/classification.py prep       # the shared inputs, once
//!     RUSMLAI_CACHE=off [POLARS_MAX_THREADS=1] cargo run --profile bench --example bench_classification -- DATASET MODEL OUT
//!
//! Timed like benches/programs/bench_regression.rs: a cold fit, then 3 more (2 past 20 s, none past 2 min;
//! `BENCH_REPEATS` overrides it), each on a freshly read table and followed by timed predictions
//! on the test rows. Probabilities and margins have their own timings where available. The train
//! table has no stats for the target, so `fit` finds the classes in the timing, as scikit-learn does.

use std::time::Instant;

use rusmlai::polars::prelude::Series;
use rusmlai::prelude::*;
use serde_json::{Value, json};

fn target(dataset: &str) -> &'static str {
    match dataset {
        "binary" => "attrition",
        "multiclass" => "Irrigation_Need",
        other => panic!("unknown dataset {other}"),
    }
}

/// The input each model reads: the same table as benches/python/classification.py's `INPUT`.
fn input(model: &str) -> &'static str {
    match model {
        "LogisticRegression" | "LogisticRegressionCV" | "RidgeClassifier" => "onehot",
        "HistGradientBoostingClassifier"
        | "XGBClassifier"
        | "LGBMClassifier"
        | "CatBoostClassifier" => "text",
        _ => "codes",
    }
}

fn table(dataset: &str, model: &str, part: &str) -> Dataset {
    read_parquet(format!(
        "{}/target/bench-classification/{dataset}/{}_{part}.parquet",
        env!("CARGO_MANIFEST_DIR"),
        input(model)
    ))
}

fn bench<M: Classifier + Clone>(template: M, dataset: &str, name: &str) -> Value {
    let y: &str = target(dataset);
    let test: Dataset = table(dataset, name, "test");
    let mut fits: Vec<f64> = Vec::new();
    let mut predicts: Vec<f64> = Vec::new();
    let mut probabilities: Vec<f64> = Vec::new();
    let mut decisions: Vec<f64> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();
    let mut repeats: usize = 0;
    let mut prediction: Option<Series> = None;
    let mut proba: Option<Dataset> = None;
    let mut decision_supported: bool = true;
    let mut model: M = template.clone();
    while fits.len() <= repeats {
        // No stats for the target, so `fit` finds the classes inside the timing, as
        // scikit-learn's does.
        let train: Dataset = table(dataset, name, "train").without_stats(y);
        model = template.clone();
        let start: Instant = Instant::now();
        model.fit(&train, y);
        fits.push(start.elapsed().as_secs_f64());
        let start: Instant = Instant::now();
        prediction = Some(model.predict(&test));
        predicts.push(start.elapsed().as_secs_f64());
        let start: Instant = Instant::now();
        std::hint::black_box(model.score(&test, y));
        scores.push(start.elapsed().as_secs_f64());
        if model.has_predict_proba() {
            let start: Instant = Instant::now();
            proba = Some(model.predict_proba(&test));
            probabilities.push(start.elapsed().as_secs_f64());
        }
        if decision_supported {
            let start: Instant = Instant::now();
            match model.try_predict_method(&test, "decision_function") {
                Ok(decision) => {
                    decisions.push(start.elapsed().as_secs_f64());
                    std::hint::black_box(decision);
                }
                Err(ModelError::InvalidSetting {
                    setting: "method", ..
                }) => decision_supported = false,
                Err(error) => panic!("{name} decision_function failed: {error}"),
            }
        }
        if fits.len() == 1 {
            repeats = std::env::var("BENCH_REPEATS")
                .ok()
                .and_then(|n| n.parse().ok())
                .unwrap_or(if fits[0] < 20.0 {
                    3
                } else if fits[0] < 120.0 {
                    2
                } else {
                    0
                });
        }
        eprintln!(
            "{dataset} {name} fit {:.3} s, predict {:.3} s",
            fits.last().unwrap(),
            predicts.last().unwrap()
        );
    }
    let truth: Series = test
        .dataframe()
        .column(y)
        .unwrap()
        .as_materialized_series()
        .clone();
    let classes: usize = truth.n_unique().unwrap();
    let auc: Option<f64> = match (&proba, classes) {
        (Some(p), 2) => {
            let last: Series = p
                .dataframe()
                .columns()
                .last()
                .unwrap()
                .as_materialized_series()
                .clone();
            Some(roc_auc_score(&truth, &last))
        }
        _ => None,
    };
    let median = |v: &[f64]| {
        let mut v: Vec<f64> = if v.len() > 1 {
            v[1..].to_vec()
        } else {
            v.to_vec()
        };
        v.sort_by(f64::total_cmp);
        let n: usize = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    };
    json!({
        "side": "rusmlai",
        "dataset": dataset,
        "model": name,
        "input": input(name),
        "train_rows": table(dataset, name, "train").height(),
        "test_rows": test.height(),
        "features": test.width() - 1,
        "classes": classes,
        "cold_fit_seconds": fits[0],
        "fit_seconds": median(&fits),
        "predict_seconds": median(&predicts),
        "predict_proba_seconds": (!probabilities.is_empty()).then(|| median(&probabilities)),
        "decision_function_seconds": (!decisions.is_empty()).then(|| median(&decisions)),
        "score_seconds": median(&scores),
        "fits": fits,
        "predicts": predicts,
        "probabilities": probabilities,
        "decisions": decisions,
        "scores": scores,
        "accuracy": accuracy_score(&truth, prediction.as_ref().unwrap()),
        "log_loss": proba.as_ref().map(|p| log_loss(&truth, p)),
        "roc_auc": auc,
        "params": model.params(),
        "versions": {"rusmlai": env!("CARGO_PKG_VERSION")},
    })
}

fn main() {
    set_cache(false);
    let args: Vec<String> = std::env::args().collect();
    let (dataset, name, out): (&str, &str, &str) = (&args[1], &args[2], &args[3]);
    let mut result: Value = match name {
        "LogisticRegression" => bench(LogisticRegression::new(), dataset, name),
        "LogisticRegressionCV" => bench(LogisticRegressionCV::new(), dataset, name),
        "RidgeClassifier" => bench(RidgeClassifier::new(), dataset, name),
        "DecisionTreeClassifier" => bench(DecisionTreeClassifier::new(), dataset, name),
        "RandomForestClassifier" => bench(
            RandomForestClassifier::new().n_estimators(10),
            dataset,
            name,
        ),
        "ExtraTreesClassifier" => {
            bench(ExtraTreesClassifier::new().n_estimators(10), dataset, name)
        }
        "BaggingClassifier" => bench(
            BaggingClassifier::new(DecisionTreeClassifier::new()),
            dataset,
            name,
        ),
        "AdaBoostClassifier" => {
            let rounds: usize =
                std::env::var("BENCH_ADABOOST_ROUNDS").map_or(50, |n| n.parse().unwrap());
            bench(
                AdaBoostClassifier::new().n_estimators(rounds),
                dataset,
                name,
            )
        }
        "StackingClassifier" => bench(
            StackingClassifier::new()
                .add("logistic", LogisticRegression::new())
                .add(
                    "hgb",
                    HistGradientBoostingClassifier::new().early_stopping(false),
                ),
            dataset,
            name,
        ),
        "HistGradientBoostingClassifier" => bench(
            HistGradientBoostingClassifier::new().early_stopping(false),
            dataset,
            name,
        ),
        "XGBClassifier" => bench(XGBClassifier::new(), dataset, name),
        "LGBMClassifier" => bench(LGBMClassifier::new(), dataset, name),
        "CatBoostClassifier" => bench(CatBoostClassifier::new(), dataset, name),
        other => panic!("unknown model {other}"),
    };
    result["threads"] = json!(std::env::var("POLARS_MAX_THREADS").unwrap_or("all".to_string()));
    result["cpus"] = json!(
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0)
    );
    std::fs::write(out, serde_json::to_string_pretty(&result).unwrap()).unwrap();
}
