//! Shared by the three `e2e_*` examples: a fresh data folder, a clock per section, the
//! scores, and the report their Python twins (`benches/python/e2e_*.py`) compare with.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rusmlai::polars::prelude::{Column, DataFrame, Series};
use rusmlai::prelude::*;
use serde_json::{Map, Value, json};

/// `E2E_ROWS=5000` runs on the first rows of each file, to try an example quickly.
fn rows() -> Option<usize> {
    std::env::var("E2E_ROWS")
        .ok()
        .map(|n| n.parse().expect("E2E_ROWS is a row count"))
}

/// A column of `dataset` as a series, for the metrics.
pub fn column(dataset: &Dataset, name: &str) -> Series {
    dataset
        .dataframe()
        .column(name)
        .unwrap()
        .as_materialized_series()
        .clone()
}

/// A table of named series: the predictions a blend reads, or a submission.
pub fn table(columns: &[(&str, &Series)]) -> Dataset {
    let height: usize = columns.first().map_or(0, |(_, series)| series.len());
    let columns: Vec<Column> = columns
        .iter()
        .map(|(name, series)| (*series).clone().with_name((*name).into()).into())
        .collect();
    Dataset::new(DataFrame::new(height, columns).unwrap(), "")
}

/// As rusmlai reads `RUSMLAI_CACHE`.
fn cache_off() -> bool {
    std::env::var("RUSMLAI_CACHE")
        .is_ok_and(|v| ["off", "0", "false"].contains(&v.to_ascii_lowercase().as_str()))
}

pub struct Report {
    /// A fresh `target/e2e/{episode}-{rows}[-nocache]/` holding train.csv and test.csv.
    pub dir: PathBuf,
    /// Every timed step: (section, step, seconds).
    steps: Vec<(&'static str, String, f64)>,
    /// "model/metric" to its value.
    scores: Map<String, Value>,
    start: Instant,
}

impl Report {
    /// The folder is emptied, so the model cache starts cold and every fit trains; the
    /// `metadata/` beside the fixtures is never touched.
    pub fn new(episode: &str) -> Report {
        let root: &Path = Path::new(env!("CARGO_MANIFEST_DIR"));
        let size: String = rows().map_or("full".to_string(), |n| n.to_string());
        // A cache-off run has its own folder, so it keeps the journal of the run with the cache.
        let dir: PathBuf = root.join(format!(
            "target/e2e/{episode}-{size}{}",
            if cache_off() { "-nocache" } else { "" }
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(dir.join("plots")).unwrap();
        for file in ["train.csv", "test.csv"] {
            let from: PathBuf = root.join(format!("tests/fixtures/{episode}/{file}"));
            match rows() {
                // Never written through a link: a sampled run has its own folder.
                Some(n) => {
                    let text: String = std::fs::read_to_string(&from).unwrap();
                    let head: String = text.split_inclusive('\n').take(n + 1).collect();
                    std::fs::write(dir.join(file), head).unwrap();
                }
                // A hard link costs no disk, and the caches land beside the link.
                None => std::fs::hard_link(&from, dir.join(file)).unwrap(),
            }
        }
        Report {
            dir,
            steps: Vec::new(),
            scores: Map::new(),
            start: Instant::now(),
        }
    }

    /// Runs `body` and adds its time to `section`.
    pub fn time<T>(&mut self, section: &'static str, step: &str, body: impl FnOnce() -> T) -> T {
        let start: Instant = Instant::now();
        let out: T = body();
        let seconds: f64 = start.elapsed().as_secs_f64();
        eprintln!("{section} / {step}: {seconds:.3} s");
        self.steps.push((section, step.to_string(), seconds));
        out
    }

    pub fn score(&mut self, model: &str, metric: &str, value: f64) {
        println!("{model} {metric}: {value:.6}");
        self.scores
            .insert(format!("{model}/{metric}"), json!(value));
    }

    /// Every model that has `metrics[0]`, one row each, best first. Saved as leaderboard.csv.
    pub fn leaderboard(&self, metrics: &[&str], ascending: bool) {
        let suffix: String = format!("/{}", metrics[0]);
        let models: Vec<&str> = self
            .scores
            .keys()
            .filter_map(|k| k.strip_suffix(&suffix))
            .collect();
        let mut columns: Vec<Column> = vec![Column::new("model".into(), &models)];
        for metric in metrics {
            let values: Vec<f64> = models
                .iter()
                .map(|m| {
                    self.scores
                        .get(&format!("{m}/{metric}"))
                        .and_then(Value::as_f64)
                        .unwrap_or(f64::NAN)
                })
                .collect();
            columns.push(Column::new((*metric).into(), values));
        }
        let table: Dataset = Dataset::new(DataFrame::new(models.len(), columns).unwrap(), "");
        let mut table: Dataset = table.sort_values(&[metrics[0]], &[ascending]);
        println!("{table}");
        table.to_csv(self.dir.join("leaderboard.csv"));
    }

    /// Prints the seconds of each section and the peak memory, and writes `rusmlai.json` for
    /// the Python twin to compare with.
    pub fn finish(self) {
        let total: f64 = self.start.elapsed().as_secs_f64();
        let mut sections: Vec<(&str, f64)> = Vec::new();
        for (section, _, seconds) in &self.steps {
            match sections.iter_mut().find(|(s, _)| s == section) {
                Some((_, sum)) => *sum += seconds,
                None => sections.push((section, *seconds)),
            }
        }
        // VmHWM: the most memory this process ever held (Linux only).
        let peak_mb: f64 = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                let line: &str = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
                line.trim().strip_suffix("kB")?.trim().parse::<f64>().ok()
            })
            .map_or(f64::NAN, |kb| kb / 1024.0);
        println!();
        for (section, seconds) in &sections {
            println!("{section:<20} {seconds:>10.2} s");
        }
        println!(
            "{:<20} {total:>10.2} s\n{:<20} {peak_mb:>10.0} MB",
            "total", "peak memory"
        );
        let report: Value = json!({
            "sections": sections,
            "total": total,
            "peak_mb": peak_mb,
            "scores": self.scores,
            "steps": self.steps,
        });
        let path: PathBuf = self.dir.join("rusmlai.json");
        std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        println!("report: {}", path.display());
    }
}
