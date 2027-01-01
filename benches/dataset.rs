//! `src/dataset`: CSV parsing, `read_csv` end to end, and `Dataset` operations.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use polars::frame::DataFrame;
use rusmlai::dataset::{Dataset, read_csv};
use rusmlai::prelude::{
    ColumnRole, read_excel, read_parquet, read_sql, set_cache, train_test_split,
};

fn read(c: &mut Criterion) {
    let csv: PathBuf = common::scratch_csv("dataset");
    let bytes: u64 = std::fs::metadata(&csv).unwrap().len();

    let mut g = c.benchmark_group("dataset");
    g.sample_size(10).measurement_time(common::seconds(10));
    g.throughput(Throughput::Bytes(bytes));

    // Polars CSV parse only, no metadata.
    g.bench_function("csv_parse", |b| b.iter(|| black_box(common::load(&csv))));
    // Parse + cache miss: compute every column's stats + write both cache files.
    g.bench_function("read_csv/cold", |b| {
        b.iter_batched(
            || common::remove_caches(&csv),
            |_| black_box(read_csv(&csv)),
            BatchSize::PerIteration,
        )
    });
    // Parse + cache hit: read both cache files.
    read_csv(&csv);
    g.bench_function("read_csv/warm", |b| b.iter(|| black_box(read_csv(&csv))));
    g.finish();
}

fn ops(c: &mut Criterion) {
    let csv: PathBuf = common::scratch_csv("dataset_ops");
    let ds: Dataset = read_csv(&csv);

    let mut g = c.benchmark_group("dataset");
    g.bench_function("select/2_cols", |b| {
        b.iter(|| black_box(ds.select(&["gender", "exam_score"])))
    });
    g.bench_function("drop/1_col", |b| b.iter(|| black_box(ds.drop(&["id"]))));
    g.bench_function("columns", |b| b.iter(|| black_box(ds.columns())));
    g.bench_function("dtypes", |b| b.iter(|| black_box(ds.dtypes())));
    // The stats computed in the timing, from a table with none yet, as pandas computes them on
    // each call (a cached lookup is `cached/*`, rusmlai only).
    let frame: DataFrame = ds.dataframe().clone();
    let computed = |b: &mut criterion::Bencher, f: fn(&Dataset)| {
        b.iter_batched(
            || common::stats_free(frame.clone()),
            |fresh| f(&fresh),
            BatchSize::SmallInput,
        )
    };
    g.bench_function("try_numeric_stats", |b| {
        computed(b, |d| {
            black_box(d.try_numeric_stats("exam_score").unwrap());
        })
    });
    g.bench_function("try_categorical_stats", |b| {
        computed(b, |d| {
            black_box(d.try_categorical_stats("course").unwrap());
        })
    });
    g.bench_function("try_stats", |b| {
        computed(b, |d| {
            black_box(d.try_stats("exam_score").unwrap());
        })
    });
    g.bench_function("cached/try_numeric_stats", |b| {
        b.iter(|| black_box(ds.try_numeric_stats("exam_score").unwrap()))
    });
    g.bench_function("cached/try_categorical_stats", |b| {
        b.iter(|| black_box(ds.try_categorical_stats("course").unwrap()))
    });
    // 2026-12-21: a column as numbers and its role (the role is rusmlai only).
    g.bench_function("to_list", |b| {
        b.iter(|| black_box(ds.to_list("exam_score")))
    });
    g.bench_function("role", |b| b.iter(|| black_box(ds.role("id"))));
    let mut roles: Dataset = read_csv(&csv);
    g.bench_function("set_role", |b| {
        b.iter(|| roles.set_role("id", ColumnRole::Feature))
    });
    g.finish();
}

/// `information_gain` (one pass per call, nothing cached) and the printed tables.
fn analysis(c: &mut Criterion) {
    let csv: PathBuf = common::scratch_csv("dataset_analysis");
    let ds: Dataset = read_csv(&csv);
    let features: Dataset = ds.drop(&["id"]);

    let mut g = c.benchmark_group("dataset");
    g.sample_size(10);
    // A numeric target (binned) and a text target (counted as it is).
    g.bench_function("information_gain/numeric_target", |b| {
        b.iter(|| black_box(features.information_gain("exam_score")))
    });
    g.bench_function("information_gain/text_target", |b| {
        b.iter(|| black_box(features.information_gain("exam_difficulty")))
    });
    g.finish();

    // Each table from a table with no stats: the null counts and the stats it shows are computed
    // in the timing, as pandas' `info()` / `describe()` compute theirs (cached: `cached/*`).
    let frame: DataFrame = ds.dataframe().clone();
    let mut g = c.benchmark_group("dataset/table");
    g.sample_size(10);
    g.bench_function("info", |b| {
        b.iter_batched(
            || frame.clone(),
            |f| black_box(common::stats_free(f).try_info().unwrap()),
            BatchSize::SmallInput,
        )
    });
    g.bench_function("describe", |b| {
        b.iter_batched(
            || frame.clone(),
            |f| black_box(common::stats_free(f).try_describe().unwrap()),
            BatchSize::SmallInput,
        )
    });
    // `try_describe` fills every column's stats; the metadata table shows them all.
    g.bench_function("metadata", |b| {
        b.iter_batched(
            || frame.clone(),
            |f| {
                let fresh: Dataset = common::stats_free(f);
                fresh.try_describe().unwrap();
                black_box(fresh.metadata.try_metadata(&[]))
            },
            BatchSize::SmallInput,
        )
    });
    g.bench_function("cached/info", |b| {
        b.iter(|| black_box(ds.metadata.try_info()))
    });
    g.bench_function("cached/describe", |b| {
        b.iter(|| black_box(ds.metadata.try_describe()))
    });
    g.bench_function("cached/metadata", |b| {
        b.iter(|| black_box(ds.metadata.try_metadata(&[])))
    });
    g.finish();
}

/// The other readers and `to_csv` (2026-12-20), on the copies of S6E1 that
/// `benches/python/dataset.py prep` writes to target/bench-io/, so pandas reads the same files.
/// Every read is cold: the stats are computed each time.
fn io(c: &mut Criterion) {
    let dir: PathBuf = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/target/bench-io"));
    if !dir.join("train.xlsx").exists() {
        eprintln!("skipping dataset/io: run `python3 benches/python/dataset.py prep` first");
        return;
    }
    let (tsv, parquet, xlsx, db) = (
        dir.join("train.tsv"),
        dir.join("train.parquet"),
        dir.join("train.xlsx"),
        dir.join("train.db"),
    );
    let con: String = db.to_string_lossy().into_owned();
    let mut g = c.benchmark_group("dataset/io");
    g.sample_size(10).measurement_time(common::seconds(10));
    g.bench_function("read_csv/tsv", |b| {
        b.iter_batched(
            || common::remove_caches(&tsv),
            |_| black_box(read_csv(&tsv)),
            BatchSize::PerIteration,
        )
    });
    g.bench_function("read_parquet", |b| {
        b.iter_batched(
            || common::remove_caches(&parquet),
            |_| black_box(read_parquet(&parquet)),
            BatchSize::PerIteration,
        )
    });
    // A stats-cache hit (2026-12-21): the file parsed, the stats read back.
    g.bench_function("read_csv/tsv/warm", |b| {
        b.iter(|| black_box(read_csv(&tsv)))
    });
    g.bench_function("read_parquet/warm", |b| {
        b.iter(|| black_box(read_parquet(&parquet)))
    });
    g.bench_function("read_excel", |b| {
        b.iter(|| black_box(read_excel(&xlsx, "")))
    });
    g.bench_function("read_excel/named_sheet", |b| {
        b.iter(|| black_box(read_excel(&xlsx, "Sheet1")))
    });
    g.bench_function("read_sql", |b| {
        b.iter(|| black_box(read_sql("SELECT * FROM train", &con)))
    });
    let ds: Dataset = read_csv(common::scratch_csv("dataset_io"));
    let out: PathBuf = dir.join("written.csv");
    // The file alone, as pandas writes it: with the cache on, `to_csv` also writes the stats
    // and chart cache files beside it.
    set_cache(false);
    g.bench_function("to_csv", |b| {
        b.iter_batched(
            || Dataset::from_parts(ds.dataframe().clone(), ds.metadata.clone()),
            |mut copy| copy.to_csv(&out),
            BatchSize::PerIteration,
        )
    });
    let out: PathBuf = dir.join("written.tsv");
    g.bench_function("to_csv/tsv", |b| {
        b.iter_batched(
            || Dataset::from_parts(ds.dataframe().clone(), ds.metadata.clone()),
            |mut copy| copy.to_csv(&out),
            BatchSize::PerIteration,
        )
    });
    set_cache(true);
    g.finish();
}

/// `train_test_split`, which needs no file of `dataset.py prep` (inside `io` it was skipped
/// with it).
fn split(c: &mut Criterion) {
    let ds: Dataset = read_csv(common::scratch_csv("dataset_split"));
    let mut g = c.benchmark_group("dataset/split");
    g.bench_function("train_test_split", |b| {
        b.iter(|| black_box(train_test_split(&ds, 0.2, 42, "")))
    });
    // The classes are found inside the timed split, as scikit-learn finds them.
    g.bench_function("train_test_split/stratify", |b| {
        b.iter_batched(
            || ds.drop(&[]).without_stats("course"),
            |ds| black_box(train_test_split(&ds, 0.2, 42, "course")),
            BatchSize::SmallInput,
        )
    });
    g.finish();
}

criterion_group!(benches, read, ops, analysis, io, split);
criterion_main!(benches);
