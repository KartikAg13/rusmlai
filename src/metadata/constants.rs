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
/// 2026-12-08 (`corrplot` scales each column before it squares it); 3 since 2026-12-09
/// (a one-value `hist` spans the value ± 0.5, whiskers reach the box, sums in f64); 4 since
/// 2026-12-10 (a `hist` or `kdeplot` with a hue bins over the rows that have one); 5 since 2026-12-13 (a bar or heatmap sum of
/// integers adds them as integers, a subnormal `hist` span); 6 since 2026-12-14 (a `Series` or
/// `Clustered` result keeps `rest`, the groups the cap left out, so `.percent` counts them; `corrplot` centres on the
/// minimum first); 7 since 2026-12-16 (`read_csv` skips blank lines, so a chart of a CSV that has
/// them counts other rows); 8 since 2026-12-17 (a std estimator scaled at the ends of f64, a
/// subnormal `hist` range split into its fine bins); 9 since 2026-12-18 (`corrplot` of values
/// whose sum overflows or whose range is subnormal); 10 since 2026-12-20 (`read_csv` ends a line at
/// a lone `\r`, reads `"a"b` as `ab` and a quote inside an unquoted field as text, so a chart of
/// such a CSV counts other rows); 11 since 2026-12-22 (`read_csv` reads `Infinity` as inf, so
/// such a column is a number); 12 since 2026-12-22, later (a `hist` value on an edge counts in the bar
/// that starts there, as numpy counts it).
pub const PLOTS_VERSION: u32 = 12;
/// Suffix of the model cache: `{stem}.models.jsonl`, one line per fit and per score.
pub const MODELS_CACHE: &str = ".models.jsonl";
/// Suffix of the training journal page: `{stem}.journal.html`.
pub const JOURNAL: &str = ".journal.html";
