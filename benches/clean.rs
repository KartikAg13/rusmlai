//! pandas' cleaning methods and the other pandas methods of `dataset/ops.rs` on a `Dataset`
//! against `benches/python/clean.py` (pandas on the same rows and calls): S6E1, 630,000 rows, in
//! memory.

mod common;

use std::{hint::black_box, path::PathBuf};

use criterion::{
    BatchSize, BenchmarkGroup, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use rusmlai::polars::prelude::{DataFrame, IntoLazy, NULL, col, lit, when};
use rusmlai::prelude::*;

fn fills(g: &mut BenchmarkGroup<'_, WallTime>, frame: &DataFrame) {
    for (name, call) in [
        ("ffill", Dataset::ffill as fn(&Dataset) -> Dataset),
        ("bfill", Dataset::bfill),
    ] {
        g.bench_function(name, |b| {
            b.iter(|| black_box(call(&common::stats_free(frame.clone()))))
        });
    }
}

fn clean(c: &mut Criterion) {
    let csv: String = format!(
        "{}/tests/fixtures/s6e1/train.csv",
        env!("CARGO_MANIFEST_DIR")
    );
    let ds: Dataset = Dataset::new(common::load(&PathBuf::from(csv)), "");
    eprintln!(
        "query rows {}, drop_duplicates rows {}, value_counts {:?}",
        ds.query(col("study_hours").gt(lit(5.0))).height(),
        ds.drop_duplicates(&["course", "gender"], "first").height(),
        ds.value_counts("course", false).to_list("count"),
    );
    let mut g = c.benchmark_group("clean");
    g.sample_size(10).measurement_time(common::seconds(5));
    g.bench_function("dropna", |b| b.iter(|| black_box(ds.dropna(&[]))));
    g.bench_function("fillna", |b| {
        b.iter(|| black_box(ds.fillna(&[("study_hours", 0.0.into())])))
    });
    g.bench_function("astype", |b| {
        b.iter(|| black_box(ds.astype(&[("age", "float64")])))
    });
    g.bench_function("rename", |b| {
        b.iter(|| black_box(ds.rename(&[("age", "years")])))
    });
    g.bench_function("query", |b| {
        b.iter(|| black_box(ds.query(col("study_hours").gt(lit(5.0)))))
    });
    g.bench_function("drop_duplicates", |b| {
        b.iter(|| black_box(ds.drop_duplicates(&["course", "gender"], "first")))
    });
    g.bench_function("sample", |b| b.iter(|| black_box(ds.sample(100_000, 42))));
    g.bench_function("sort_values", |b| {
        b.iter(|| black_box(ds.sort_values(&["exam_score"], &[false])))
    });
    g.bench_function("value_counts", |b| {
        b.iter(|| black_box(ds.value_counts("course", false)))
    });
    let means: Dataset = ds.groupby(&["course"], &[("exam_score", "mean")]);
    g.bench_function("merge", |b| {
        b.iter(|| black_box(ds.merge(&means, &["course"], "left")))
    });
    g.bench_function("concat", |b| {
        b.iter(|| black_box(Dataset::concat(&[&ds, &ds])))
    });
    g.bench_function("groupby", |b| {
        b.iter(|| {
            black_box(ds.groupby(
                &["course", "gender"],
                &[
                    ("exam_score", "mean"),
                    ("study_hours", "max"),
                    ("id", "count"),
                ],
            ))
        })
    });
    g.bench_function("pivot_table", |b| {
        b.iter(|| black_box(ds.pivot_table("exam_score", "course", "gender", "mean")))
    });
    g.bench_function("melt", |b| {
        b.iter(|| black_box(ds.melt(&["id"], &["study_hours", "sleep_hours"])))
    });
    g.bench_function("get_dummies", |b| {
        b.iter(|| black_box(ds.get_dummies(&["course"])))
    });
    g.bench_function("isna", |b| b.iter(|| black_box(ds.isna())));
    g.bench_function("notna", |b| b.iter(|| black_box(ds.notna())));
    // `ffill` and `bfill` skip a column with no missing value, a count taken when the table is
    // built: build it inside the timing, as pandas looks for missing values on each call.
    let frame: DataFrame = ds.dataframe().clone();
    fills(&mut g, &frame);
    g.bench_function("sum", |b| b.iter(|| black_box(ds.sum())));
    // These return a column's cached stats: a table with none, so they compute, as pandas does.
    for (name, call) in [
        ("mean", Dataset::mean as fn(&Dataset) -> Dataset),
        ("std", Dataset::std),
        ("var", Dataset::var),
    ] {
        g.bench_function(name, |b| {
            b.iter_batched(
                || common::stats_free(frame.clone()),
                |fresh| (black_box(call(&fresh)), fresh),
                BatchSize::SmallInput,
            )
        });
    }
    g.bench_function("median", |b| b.iter(|| black_box(ds.median())));
    g.bench_function("min", |b| b.iter(|| black_box(ds.min())));
    g.bench_function("max", |b| b.iter(|| black_box(ds.max())));
    g.bench_function("quantile", |b| b.iter(|| black_box(ds.quantile(0.25))));
    g.bench_function("count", |b| b.iter(|| black_box(ds.count())));
    g.bench_function("nunique", |b| b.iter(|| black_box(ds.nunique())));
    g.bench_function("corr", |b| b.iter(|| black_box(ds.corr())));
    g.bench_function("unique", |b| b.iter(|| black_box(ds.unique("course"))));
    g.bench_function("nlargest", |b| {
        b.iter(|| black_box(ds.nlargest(100, "exam_score")))
    });
    g.bench_function("nsmallest", |b| {
        b.iter(|| black_box(ds.nsmallest(100, "exam_score")))
    });
    g.bench_function("iloc", |b| b.iter(|| black_box(ds.iloc(100_000..200_000))));
    g.bench_function("select_dtypes", |b| {
        b.iter(|| black_box(ds.select_dtypes("number")))
    });
    g.bench_function("assign", |b| {
        b.iter(|| black_box(ds.assign(&[("older", col("age") + lit(1))])))
    });
    g.bench_function("replace", |b| {
        b.iter(|| black_box(ds.replace("course", &[("b.sc".into(), "bsc".into())])))
    });
    g.bench_function("clip", |b| b.iter(|| black_box(ds.clip(0.0, 50.0))));
    g.bench_function("round", |b| b.iter(|| black_box(ds.round(1))));
    g.bench_function("shift", |b| b.iter(|| black_box(ds.shift(1))));
    g.bench_function("diff", |b| b.iter(|| black_box(ds.diff(1))));
    g.bench_function("rank", |b| {
        b.iter(|| black_box(ds.rank("average", true, false)))
    });
    g.finish();

    let frame: DataFrame = ds
        .dataframe()
        .clone()
        .lazy()
        .with_column(
            when((col("id") % lit(10)).eq(lit(0)))
                .then(lit(NULL))
                .otherwise(col("study_hours"))
                .alias("study_hours"),
        )
        .collect()
        .unwrap();
    let holes: Dataset = Dataset::new(frame, "");
    let mut g = c.benchmark_group("clean/nulls");
    g.sample_size(10).measurement_time(common::seconds(5));
    g.bench_function("dropna", |b| b.iter(|| black_box(holes.dropna(&[]))));
    g.bench_function("fillna", |b| {
        b.iter(|| black_box(holes.fillna(&[("study_hours", 0.0.into())])))
    });
    fills(&mut g, holes.dataframe());
    g.finish();
}

criterion_group!(benches, clean);
criterion_main!(benches);
