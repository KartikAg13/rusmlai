//! File names of the cache.

/// The folder next to the CSV that holds its cache files.
pub const CACHE_DIRECTORY: &str = "metadata";
/// Suffix of the column stats file: `{stem}.json`.
pub const DATASET_CACHE: &str = ".json";
/// Suffix of the chart cache file: `{stem}.plots.jsonl`.
pub const PLOTS_CACHE: &str = ".plots.jsonl";
/// The version of the chart numbers in the first line of `.plots.jsonl`, after the CSV's
/// fingerprint: raise it when a chart computes its numbers another way with the same JSON
/// shape, so every older line is stale. 1 since 2026-12-07 (before: no version); 2 since
/// 2026-12-08 (`corrplot` scales each column before it squares it).
pub const PLOTS_VERSION: u32 = 2;
/// Suffix of the model cache: `{stem}.models.jsonl`, one line per fit and per score.
pub const MODELS_CACHE: &str = ".models.jsonl";
/// Suffix of the training journal page: `{stem}.journal.html`.
pub const JOURNAL: &str = ".journal.html";
