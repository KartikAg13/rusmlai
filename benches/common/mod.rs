//! Shared by the benches: the source CSV, a scratch copy of it, and cache clean-up.

#![allow(dead_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock},
    time::Duration,
};

use indexmap::IndexMap;

use polars::{
    frame::DataFrame,
    io::{SerReader, csv::read::CsvReadOptions},
};
use rusmlai::dataset::Dataset;
use rusmlai::metadata::{
    Metadata,
    constants::{DATASET_CACHE, PLOTS_CACHE},
    dataset::{DatasetCache, info::ColumnInfo},
    plot::PlotCache,
    utils::cache_path,
};

/// The time criterion measures each bench for: `default` seconds, or `RUSMLAI_BENCH_SECONDS`.
pub fn seconds(default: u64) -> Duration {
    let seconds: Option<u64> = std::env::var("RUSMLAI_BENCH_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok());
    Duration::from_secs(seconds.unwrap_or(default))
}

/// CSV every bench runs on: the Kaggle S6E1 file (630,000 rows x 13 columns, local only).
/// Override with `RUSMLAI_BENCH_CSV=/path/to/file.csv`; the benches name its columns.
pub fn source_csv() -> PathBuf {
    std::env::var_os("RUSMLAI_BENCH_CSV")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/s6e1/train.csv"
            ))
        })
}

/// Copy of the CSV under `target/tmp/<name>/`, so cache files never touch the real fixture.
pub fn scratch_csv(name: &str) -> PathBuf {
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let csv: PathBuf = dir.join("train.csv");
    fs::copy(source_csv(), &csv).expect("bench CSV missing: set RUSMLAI_BENCH_CSV");
    csv
}

pub fn load(csv: &Path) -> DataFrame {
    CsvReadOptions::default()
        .with_rechunk(true)
        .try_into_reader_with_file_path(Some(csv.to_path_buf()))
        .unwrap()
        .finish()
        .unwrap()
}

pub fn remove_caches(csv: &Path) {
    let _ = fs::remove_file(cache_path(csv, DATASET_CACHE));
    let _ = fs::remove_file(cache_path(csv, PLOTS_CACHE));
}

/// The table with each column's dtype and null counts but no stats yet, so a call computes the
/// stats it needs, as pandas computes on each call.
pub fn bare(df: &DataFrame) -> Metadata {
    let columns: IndexMap<String, Arc<ColumnInfo>> = df
        .columns()
        .iter()
        .map(|c| (c.name().to_string(), Arc::new(ColumnInfo::new(c))))
        .collect();
    // Made once: some benches call this inside the timed loop.
    static EMPTY: LazyLock<Metadata> = LazyLock::new(|| Metadata::new(&DataFrame::empty(), ""));
    let mut metadata: Metadata = EMPTY.clone();
    metadata.filepath = None;
    (metadata.height, metadata.width) = df.shape();
    metadata.dataset_cache = DatasetCache::new(columns);
    metadata.plot_cache = PlotCache::default();
    metadata
}

/// `df` as a dataset with no stats: the null counts are taken now, the stats on first use.
pub fn stats_free(df: DataFrame) -> Dataset {
    let metadata: Metadata = bare(&df);
    Dataset::from_parts(df, metadata)
}
