//! `src/plot`: every chart, three ways. `cold` is the first draw from a table with no stats and
//! no chart cache (the stats a chart needs, the query and the render), as pandas and seaborn
//! start; `warm` is a redraw (cached stats and numbers + render; rusmlai only); `render` is the
//! SVG alone. `png` is what a program's auto-save costs on top.
//!
//! Each chart draws the same rows as its twin in `benches/python/plot.py`: where rusmlai would
//! sample (strip, scatter and regplot 2,500 rows, pairplot 1,000, violin shapes 50,000), both
//! sides get S6E1's first rows up to that count, so rusmlai's sampler keeps every row and
//! seaborn draws the same ones.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use polars::frame::DataFrame;
use rusmlai::{dataset::Dataset, display::Figure, plot::error::PlotError};

/// A chart's name, the rows it reads (0: all 630,000) and the call.
type Chart = (
    &'static str,
    usize,
    fn(&Dataset) -> Result<Figure, PlotError>,
);

const CHARTS: &[Chart] = &[
    ("bar", 0, |d| d.try_bar("course", "exam_score", "", "mean")),
    ("bar_hue", 0, |d| {
        d.try_bar("course", "exam_score", "gender", "mean")
    }),
    ("count", 0, |d| d.try_bar("course", "", "", "")),
    ("count_hue", 0, |d| d.try_bar("course", "", "gender", "")),
    ("describe_bar", 0, |d| d.try_describe_bar("", "")),
    ("missing", 0, |d| d.try_missing()),
    ("pie", 0, |d| d.try_pie("course")),
    ("hist", 0, |d| d.try_hist("exam_score", "", 30)),
    ("hist_hue", 0, |d| d.try_hist("exam_score", "gender", 30)),
    ("boxplot", 0, |d| d.try_boxplot("course", "exam_score", "")),
    ("stripplot", 2500, |d| {
        d.try_stripplot("course", "exam_score", "")
    }),
    ("kdeplot", 0, |d| d.try_kdeplot("exam_score", "gender")),
    ("violinplot", 50_000, |d| {
        d.try_violinplot("course", "exam_score", "")
    }),
    ("qqplot", 0, |d| d.try_qqplot("exam_score")),
    ("heatmap", 0, |d| {
        d.try_heatmap("course", "study_method", "exam_score", "mean")
    }),
    ("missing_matrix", 0, |d| d.try_missing_matrix()),
    ("corrplot", 0, |d| d.try_corrplot()),
    ("scatter", 2500, |d| {
        d.try_scatter("study_hours", "exam_score", "")
    }),
    ("regplot", 2500, |d| {
        d.try_regplot("study_hours", "exam_score", "")
    }),
    ("line", 0, |d| d.try_plot("study_hours", "exam_score", "")),
    ("pairplot", 1000, |d| {
        d.try_pairplot(
            &["age", "study_hours", "sleep_hours", "exam_score"],
            "gender",
        )
    }),
    // The chart modes (2026-12-21).
    ("bar_horizontal", 0, |d| {
        d.try_bar("course", "exam_score", "", "mean")
            .map(Figure::horizontal)
    }),
    ("count_hue_stacked", 0, |d| {
        d.try_bar("course", "", "gender", "").map(Figure::stacked)
    }),
    ("count_percent", 0, |d| {
        d.try_bar("course", "", "", "").map(Figure::percent)
    }),
    ("hist_kde", 0, |d| {
        d.try_hist("exam_score", "", 30).map(Figure::kde)
    }),
    ("describe_bar_column", 0, |d| {
        d.try_describe_bar("exam_score", "")
    }),
];

fn rows(df: &DataFrame, n: usize) -> DataFrame {
    if n == 0 { df.clone() } else { df.head(Some(n)) }
}

fn charts(c: &mut Criterion) {
    let df: DataFrame = common::load(&common::source_csv());

    let mut g = c.benchmark_group("plot");
    g.sample_size(10)
        .warm_up_time(std::time::Duration::from_secs(1))
        .measurement_time(common::seconds(3));
    for &(name, n, chart) in CHARTS {
        // In memory: no cache files, so nothing here touches the fixture's `metadata/` folder.
        let part: DataFrame = rows(&df, n);
        g.bench_function(format!("cold/{name}"), |b| {
            b.iter_batched(
                || common::stats_free(part.clone()),
                |ds| {
                    let svg: String = chart(&ds).unwrap().svg();
                    (ds, svg) // returned, so dropping them isn't timed
                },
                BatchSize::SmallInput,
            )
        });
        let drawn: Dataset = Dataset::new(part.clone(), "");
        let figure: Figure = chart(&drawn).unwrap();
        g.bench_function(format!("warm/{name}"), |b| {
            b.iter(|| black_box(chart(&drawn).unwrap().svg()))
        });
        g.bench_function(format!("render/{name}"), |b| {
            b.iter(|| black_box(figure.svg()))
        });
    }
    g.finish();
}

/// SVG to PNG: what the auto-save of a program adds to each chart.
fn png(c: &mut Criterion) {
    let df: DataFrame = common::load(&common::source_csv());
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("plot_png");

    let mut g = c.benchmark_group("plot/png");
    g.sample_size(10)
        .warm_up_time(std::time::Duration::from_secs(1))
        .measurement_time(common::seconds(3));
    for &(name, n, chart) in CHARTS {
        let figure: Figure = chart(&Dataset::new(rows(&df, n), "")).unwrap();
        let path: PathBuf = dir.join(format!("{name}.png"));
        g.bench_function(name, |b| b.iter(|| figure.save(&path)));
    }
    g.finish();
}

criterion_group!(benches, charts, png);
criterion_main!(benches);
