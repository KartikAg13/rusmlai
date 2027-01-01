//! `Model::save` / `Model::load` against `benches/python/persist.py` (`joblib.dump` /
//! `joblib.load`): a random forest of 50 full trees on S6E1 (text as ordinal codes) and
//! XGBoost-style boosting of 300 rounds, written to and read from the scratch folder.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{Criterion, criterion_group, criterion_main};
use rusmlai::{prelude::*, steps};

const TEXT: [&str; 7] = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
];

fn native_case(
    g: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    path: &std::path::Path,
    test: &Dataset,
    model: &impl Regressor,
    save: impl Fn() -> Result<(), ModelError>,
) {
    save().unwrap();
    let predicted: Vec<f64> = model
        .predict(test)
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    std::fs::write(
        path.with_extension("predictions.json"),
        serde_json::to_vec(&predicted).unwrap(),
    )
    .unwrap();
    g.bench_function(format!("export/{name}"), |b| b.iter(|| save().unwrap()));
    g.bench_function(format!("predict/{name}"), |b| {
        b.iter(|| black_box(model.predict(test)))
    });
}

/// Python loads the Rust-produced files so both libraries predict with the same trees.
fn native(c: &mut Criterion) {
    let frame = common::load(&common::source_csv());
    let columns = [
        "age",
        "study_hours",
        "class_attendance",
        "sleep_hours",
        "exam_score",
    ];
    let train = Dataset::new(frame.slice(0, 10_000), "").select(&columns);
    let test = Dataset::new(frame.slice(10_000, 2_000), "").select(&columns[..4]);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("native-export");
    std::fs::create_dir_all(&dir).unwrap();
    let mut group = c.benchmark_group("persist/native");
    group.sample_size(10).measurement_time(common::seconds(10));

    let mut xgb = XGBRegressor::new().n_estimators(30);
    xgb.fit(&train, "exam_score");
    let path = dir.join("xgboost.json");
    native_case(&mut group, "XGBRegressor", &path, &test, &xgb, || {
        xgb.try_save_model(&path)
    });

    let mut lgbm = LGBMRegressor::new().n_estimators(30);
    lgbm.fit(&train, "exam_score");
    let path = dir.join("lightgbm.txt");
    native_case(&mut group, "LGBMRegressor", &path, &test, &lgbm, || {
        lgbm.try_save_model(&path)
    });

    let mut catboost = CatBoostRegressor::new().iterations(30);
    catboost.fit(&train, "exam_score");
    let path = dir.join("catboost.json");
    native_case(
        &mut group,
        "CatBoostRegressor",
        &path,
        &test,
        &catboost,
        || catboost.try_save_model(&path),
    );
    group.finish();
}

fn persist(c: &mut Criterion) {
    let csv: String = format!(
        "{}/tests/fixtures/s6e1/train.csv",
        env!("CARGO_MANIFEST_DIR")
    );
    let ds: Dataset = Dataset::new(common::load(&PathBuf::from(csv)), "").drop(&["id"]);
    let codes: Dataset = ColumnTransformer::new()
        .add("cat", &TEXT, steps![OrdinalEncoder::new()])
        .remainder("passthrough")
        .fit_transform(&ds);
    let codes: Dataset = Dataset::new(codes.dataframe().clone(), "");
    let mut forest = RandomForestRegressor::new().n_estimators(50);
    forest.try_train(&codes, "exam_score").unwrap();
    let mut boosted = XGBRegressor::new().n_estimators(300);
    boosted.try_train(&codes, "exam_score").unwrap();
    let dir: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
    std::fs::create_dir_all(&dir).unwrap();
    let (forest_file, boosted_file) = (dir.join("forest.model"), dir.join("boosted.model"));
    forest.save(&forest_file);
    boosted.save(&boosted_file);
    eprintln!(
        "forest: {} nodes, {} MB; boosting: {} MB",
        forest
            .estimators_
            .iter()
            .map(|t| t.node_count())
            .sum::<usize>(),
        std::fs::metadata(&forest_file).unwrap().len() / 1_000_000,
        std::fs::metadata(&boosted_file).unwrap().len() / 1_000_000,
    );
    let mut g = c.benchmark_group("persist");
    g.sample_size(10).measurement_time(common::seconds(10));
    g.bench_function("save/RandomForestRegressor", |b| {
        b.iter(|| forest.try_save(&forest_file).unwrap())
    });
    g.bench_function("load/RandomForestRegressor", |b| {
        b.iter(|| black_box(RandomForestRegressor::load(&forest_file)))
    });
    g.bench_function("save/XGBRegressor", |b| {
        b.iter(|| boosted.try_save(&boosted_file).unwrap())
    });
    g.bench_function("load/XGBRegressor", |b| {
        b.iter(|| black_box(XGBRegressor::load(&boosted_file)))
    });
    // XGBoost's own JSON file, which `xgboost.Booster` loads (2026-12-20).
    let exported: PathBuf = dir.join("boosted.json");
    g.bench_function("export/XGBRegressor", |b| {
        b.iter(|| boosted.try_save_model(&exported).unwrap())
    });
    g.finish();
}

criterion_group!(benches, native, persist);
criterion_main!(benches);
