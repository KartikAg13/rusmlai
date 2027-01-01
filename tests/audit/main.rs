//! One check per fix of the 2026-12-08 audit, each against what scikit-learn, pandas or the
//! boosting libraries do on the same input (checked in .venv).
//!
//! The files are split by what a check exercises. The checks came in these batches, which their
//! names and comments still refer to:
//!
//! - H78-H87 (second 2026-12-08 audit).
//! - The 2026-12-09 batch (items 1-21).
//! - H88-H93 (2026-12-09).
//! - H94-H98 (2026-12-09).
//! - H99-H103 (2026-12-09).
//! - H104-H108 and the H21 follow-up (2026-12-09).
//! - Round 3 of the 2026-12-09 audit.
//! - The 2026-12-09 report of six bugs.
//! - The 2026-12-17 review: one check per bug that held up, each against scikit-learn,
//!   statsmodels, pandas or CatBoost on the same input (checked in .venv).
//! - The 2026-12-18 review, each checked in .venv (scikit-learn 1.9.1, pandas 3.1.1, XGBoost
//!   3.4.1, LightGBM 4.7.0).
//! - A third review (2026-12-20).
//! - The 2026-12-20 review, its second round.

mod boosting;
mod charts;
mod data;
mod linear;
mod metrics;
mod persistence;
mod preprocess;
mod selection;
mod trees;

use rusmlai::dataset::split::{SplitError, try_train_test_split};
use rusmlai::polars::prelude::*;
use rusmlai::prelude::*;

fn ds(frame: DataFrame) -> Dataset {
    Dataset::new(frame, "")
}

/// The value of `attr` in each `<tag ...>` of `svg`, in order.
fn attrs(svg: &str, tag: &str, attr: &str) -> Vec<String> {
    svg.split(&format!("<{tag} "))
        .skip(1)
        .filter_map(|t| {
            let i = t
                .find(&format!(" {attr}=\""))
                .map(|i| i + attr.len() + 3)
                .or_else(|| {
                    t.starts_with(&format!("{attr}=\""))
                        .then_some(attr.len() + 2)
                })?;
            Some(t[i..].split('"').next()?.to_string())
        })
        .collect()
}

fn twelve() -> Dataset {
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    ds(df!("x" => x.clone(), "y" => x).unwrap())
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// 60 rows over three lap times: Polars' streaming group_by panics on a duration key of 40 rows
/// or more, so every group-by on a time column goes through its integers (`time_keys`).
fn laps() -> Dataset {
    let micros: Vec<i64> = (0..60)
        .map(|i| [90_000_000i64, 120_000_000, 150_000_000][i % 3])
        .collect();
    let lap = Series::new("lap".into(), micros)
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let group: Vec<&str> = (0..60)
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    let value: Vec<f64> = (0..60).map(f64::from).collect();
    ds(DataFrame::new(
        60,
        vec![
            lap.into(),
            Column::new("g".into(), group),
            Column::new("v".into(), value),
        ],
    )
    .unwrap())
}

/// Every predicted value is a finite number.
fn finite(predicted: &Series) -> bool {
    predicted
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .all(|v| v.is_some_and(f64::is_finite))
}
