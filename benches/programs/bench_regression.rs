//! rusmlai's side of the regression bench (benches/run.sh): one regressor trained
//! on Kaggle S6E1 (`exam_score`), timed the way benches/python/regression.py times its counterpart.
//!
//!     python3 benches/python/regression.py prep        # the shared inputs, once
//!     RUSMLAI_CACHE=off [POLARS_MAX_THREADS=1] cargo run --profile bench --example bench_regression -- MODEL OUT
//!
//! A first fit (the "cold" fit), then 3 more if it took under 20 s, 2 more under 2 minutes, else
//! none (`BENCH_REPEATS` overrides the count). Each is on a freshly read table, so no fit reuses
//! the buckets of the one before, as scikit-learn bins every fit, and each is followed by
//! separately timed `predict` and `score` calls on the test rows. Settings are rusmlai's defaults,
//! which are the libraries' defaults, with the same exceptions as the Python side: 10 trees in the
//! forests and no early stopping in `HistGradientBoostingRegressor`.

use std::time::Instant;

use rusmlai::polars::prelude::Series;
use rusmlai::prelude::*;
use serde_json::{Value, json};

const TARGET: &str = "exam_score";

/// The input each model reads: the same table as benches/python/regression.py's `INPUT`.
fn input(model: &str) -> &'static str {
    match model {
        "DummyRegressor" | "LinearRegression" | "Ridge" | "Lasso" | "ElasticNet" | "RidgeCV" => {
            "onehot"
        }
        "HistGradientBoostingRegressor"
        | "XGBRegressor"
        | "LGBMRegressor"
        | "CatBoostRegressor" => "text",
        _ => "codes",
    }
}

fn table(model: &str, part: &str) -> Dataset {
    read_parquet(format!(
        "{}/target/bench-regression/{}_{part}.parquet",
        env!("CARGO_MANIFEST_DIR"),
        input(model)
    ))
}

fn bench<M: Regressor + Clone>(template: M, name: &str) -> Value {
    let test: Dataset = table(name, "test");
    let mut fits: Vec<f64> = Vec::new();
    let mut predicts: Vec<f64> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();
    let mut repeats: usize = 0;
    let mut prediction: Option<Series> = None;
    let mut r2: f64 = f64::NAN;
    let mut model: M = template.clone();
    while fits.len() <= repeats {
        // The target has no stats: `fit` computes them inside its timing.
        let train: Dataset = table(name, "train").without_stats(TARGET);
        model = template.clone();
        let start: Instant = Instant::now();
        model.fit(&train, TARGET);
        fits.push(start.elapsed().as_secs_f64());
        let start: Instant = Instant::now();
        prediction = Some(model.predict(&test));
        predicts.push(start.elapsed().as_secs_f64());
        let start: Instant = Instant::now();
        r2 = model.score(&test, TARGET);
        scores.push(start.elapsed().as_secs_f64());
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
            "{name} fit {:.3} s, predict {:.3} s",
            fits.last().unwrap(),
            predicts.last().unwrap()
        );
    }
    let truth: Series = test
        .dataframe()
        .column(TARGET)
        .unwrap()
        .as_materialized_series()
        .clone();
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
        "model": name,
        "input": input(name),
        "train_rows": table(name, "train").height(),
        "test_rows": test.height(),
        "features": test.width() - 1,
        "cold_fit_seconds": fits[0],
        "fit_seconds": median(&fits),
        "predict_seconds": median(&predicts),
        "score_seconds": median(&scores),
        "fits": fits,
        "predicts": predicts,
        "scores": scores,
        "r2": r2,
        "rmse": root_mean_squared_error(&truth, prediction.as_ref().unwrap()),
        "params": model.params(),
        "versions": {"rusmlai": env!("CARGO_PKG_VERSION")},
    })
}

fn main() {
    set_cache(false);
    let args: Vec<String> = std::env::args().collect();
    let (name, out): (&str, &str) = (&args[1], &args[2]);
    let mut result: Value = match name {
        "DummyRegressor" => bench(DummyRegressor::new(), name),
        "LinearRegression" => bench(LinearRegression::new(), name),
        "Ridge" => bench(Ridge::new(), name),
        "Lasso" => bench(Lasso::new(), name),
        "ElasticNet" => bench(ElasticNet::new(), name),
        "RidgeCV" => bench(RidgeCV::new(), name),
        "DecisionTreeRegressor" => bench(DecisionTreeRegressor::new(), name),
        "RandomForestRegressor" => bench(RandomForestRegressor::new().n_estimators(10), name),
        "ExtraTreesRegressor" => bench(ExtraTreesRegressor::new().n_estimators(10), name),
        "BaggingRegressor" => bench(BaggingRegressor::new(DecisionTreeRegressor::new()), name),
        "StackingRegressor" => bench(
            StackingRegressor::new().add("ridge", Ridge::new()).add(
                "hgb",
                HistGradientBoostingRegressor::new().early_stopping(false),
            ),
            name,
        ),
        "HistGradientBoostingRegressor" => bench(
            HistGradientBoostingRegressor::new().early_stopping(false),
            name,
        ),
        "XGBRegressor" => bench(XGBRegressor::new(), name),
        "LGBMRegressor" => bench(LGBMRegressor::new(), name),
        "CatBoostRegressor" => bench(CatBoostRegressor::new(), name),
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
