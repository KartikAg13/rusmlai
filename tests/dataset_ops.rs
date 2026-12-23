//! `select`, `drop` and `after_transform` share column stats instead of copying them.

mod common;

use std::sync::Arc;

use polars::prelude::*;
use rusmlai::{metadata::Metadata, prelude::*};

fn same_stats(a: &Dataset, b: &Dataset, column: &str) -> bool {
    Arc::ptr_eq(
        &a.metadata.dataset_cache.columns[column],
        &b.metadata.dataset_cache.columns[column],
    )
}

#[test]
fn select_and_drop_keep_the_order_and_share_the_stats() {
    let ds: Dataset = read_csv(common::scratch_csv("ops_select"));
    let picked: Dataset = ds.select(&["passed", "age"]);
    assert_eq!(picked.columns(), ["passed", "age"]);
    assert!(same_stats(&ds, &picked, "age"));

    let dropped: Dataset = ds.drop(&["name", "batch"]);
    assert_eq!(dropped.columns(), ["id", "age", "cgpa", "passed"]);
    assert!(same_stats(&ds, &dropped, "cgpa"));
    assert_eq!(dropped.shape(), (12, 4));
}

#[test]
fn after_transform_computes_only_the_changed_columns() {
    let ds: Dataset = read_csv(common::scratch_csv("ops_transform"));
    let doubled: DataFrame = ds
        .dataframe()
        .clone()
        .lazy()
        .with_column(col("cgpa") * lit(2.0))
        .collect()
        .unwrap();
    let probe: Dataset = Dataset::from_parts(doubled.clone(), ds.metadata.clone());
    let metadata: Metadata =
        ds.metadata
            .dataset_cache
            .after_transform(&probe, vec!["cgpa".into()], false);
    let new: Dataset = Dataset::from_parts(doubled, metadata);
    assert!(same_stats(&ds, &new, "age"));
    assert!(!same_stats(&ds, &new, "cgpa"));
    let (old, now): (f64, f64) = (
        ds.try_numeric_stats("cgpa").unwrap().median,
        new.try_numeric_stats("cgpa").unwrap().median,
    );
    assert_eq!(now, 2.0 * old);
}

#[test]
fn after_transform_computes_every_column_when_rows_change() {
    let ds: Dataset = read_csv(common::scratch_csv("ops_rows"));
    let head: DataFrame = ds.dataframe().head(Some(4));
    let probe: Dataset = Dataset::from_parts(head.clone(), ds.metadata.clone());
    let m: Metadata = ds
        .metadata
        .dataset_cache
        .after_transform(&probe, vec![], true);
    let new: Dataset = Dataset::from_parts(head, m);
    assert_eq!(new.shape(), (4, 6));
    for column in ds.columns() {
        assert!(
            !same_stats(&ds, &new, &column),
            "{column} was not computed again"
        );
    }
    assert_eq!(new.try_numeric_stats("id").unwrap().max, 3.0);
}

#[test]
fn ffill_and_bfill_fill_nulls_and_nan_and_pass_complete_columns_through() {
    let frame = df!(
        "f" => [Some(1.0), None, Some(f64::NAN), Some(4.0), None],
        "i" => [1i64, 2, 3, 4, 5],
        "s" => [None, Some("a"), None, Some("b"), None],
    )
    .unwrap();
    let ds: Dataset = Dataset::new(frame, "");
    let (down, up) = (ds.ffill(), ds.bfill());
    let f = |d: &Dataset| {
        d.to_list("f")
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(f(&down), ["1", "1", "1", "4", "4"]);
    assert_eq!(up.to_list("f")[..4], [1.0, 4.0, 4.0, 4.0]);
    assert!(up.to_list("f")[4].is_nan());
    assert_eq!(down.to_list("i"), [1.0, 2.0, 3.0, 4.0, 5.0]);
    let s = |d: &Dataset| {
        d.dataframe()
            .column("s")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .map(|v| v.map(String::from))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        s(&down),
        [
            None,
            Some("a".into()),
            Some("a".into()),
            Some("b".into()),
            Some("b".into())
        ]
    );
    assert_eq!(
        s(&up),
        [
            Some("a".into()),
            Some("a".into()),
            Some("b".into()),
            Some("b".into()),
            None
        ]
    );
    // The complete column is the same column, with the same stats.
    assert!(same_stats(&ds, &down, "i"));
}

#[test]
fn diff_of_whole_columns_matches_a_plain_loop_at_every_period() {
    let n: i64 = 12;
    let ints: Vec<i64> = (0..n).map(|i| (i * i * 37 - 100) % 91 - 40).collect();
    let frame = df!(
        "i64" => ints.clone(),
        "i32" => ints.iter().map(|v| *v as i32).collect::<Vec<_>>(),
        "u8" => ints.iter().map(|v| (v + 140) as u8).collect::<Vec<_>>(),
        "u64" => ints.iter().map(|v| (v + 140) as u64 * 1_000_000_000_000).collect::<Vec<_>>(),
        "withnull" => ints.iter().enumerate().map(|(i, v)| (i != 4).then_some(*v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let ds: Dataset = Dataset::new(frame, "");
    for periods in [-20i64, -7, -1, 0, 1, 2, 5, 11, 12, 50] {
        let out = ds.diff(periods);
        for (name, values) in [
            (
                "i64",
                ints.iter()
                    .map(|v| Some(i128::from(*v)))
                    .collect::<Vec<_>>(),
            ),
            ("i32", ints.iter().map(|v| Some(i128::from(*v))).collect()),
            (
                "u8",
                ints.iter().map(|v| Some(i128::from(v + 140))).collect(),
            ),
            (
                "u64",
                ints.iter()
                    .map(|v| Some(i128::from(v + 140) * 1_000_000_000_000))
                    .collect(),
            ),
            (
                "withnull",
                ints.iter()
                    .enumerate()
                    .map(|(i, v)| (i != 4).then_some(i128::from(*v)))
                    .collect(),
            ),
        ] {
            let got = out.to_list(name);
            for i in 0..n as usize {
                let j: i64 = i as i64 - periods;
                let want: f64 = match (0..n).contains(&j).then(|| (values[i], values[j as usize])) {
                    Some((Some(a), Some(b))) => (a - b) as f64,
                    _ => f64::NAN,
                };
                assert!(
                    got[i] == want || (got[i].is_nan() && want.is_nan()),
                    "{name} periods {periods} row {i}: {} against {want}",
                    got[i]
                );
            }
        }
    }
}

#[test]
fn nlargest_and_nsmallest_keep_ties_in_order_and_put_missing_rows_last() {
    let frame = df!(
        "id" => [0i64, 1, 2, 3, 4, 5, 6, 7, 8],
        "x" => [Some(2.0), Some(f64::NAN), Some(5.0), None, Some(5.0), Some(-0.0), Some(0.0), Some(2.0), Some(-1.0)],
        "k" => [Some(3i64), None, Some(1), Some(3), None, Some(2), Some(3), Some(1), Some(2)],
    )
    .unwrap();
    let ds: Dataset = Dataset::new(frame, "");
    // Descending: 5 (rows 2, 4), 2 (rows 0, 7), then 0 and -0 (rows 5, 6), -1 (row 8), then the missing (rows 1, 3).
    assert_eq!(
        ds.nlargest(9, "x").to_list("id"),
        [2.0, 4.0, 0.0, 7.0, 5.0, 6.0, 8.0, 1.0, 3.0]
    );
    assert_eq!(ds.nsmallest(4, "x").to_list("id"), [8.0, 5.0, 6.0, 0.0]);
    assert_eq!(ds.nlargest(3, "k").to_list("id"), [0.0, 3.0, 6.0]);
    assert_eq!(
        ds.nsmallest(7, "k").to_list("id"),
        [2.0, 7.0, 5.0, 8.0, 0.0, 3.0, 6.0]
    );
    // More than there are rows, and none.
    assert_eq!(ds.nlargest(50, "k").height(), 9);
    assert_eq!(ds.nlargest(0, "x").height(), 0);
    // The original values come out, not the sort key's (-0.0 stays -0.0).
    assert!(ds.nsmallest(3, "x").to_list("x")[1].is_sign_negative());
}

#[test]
fn a_median_next_to_an_infinity_is_pandas_s() {
    // Polars interpolates -inf + inf · ½ = NaN; pandas gives the -inf end.
    let ds = Dataset::new(
        df!("k" => ["a", "a", "a", "a"], "x" => [0.1, 2.0, -3.0, f64::NEG_INFINITY], "j" => ["u", "u", "u", "u"]).unwrap(),
        "",
    );
    // [-1e308, 1e308] in Polars: inf. And a column of its own beside it stays as it is.
    let ends = Dataset::new(df!("x" => [-1e308, 1e308], "z" => [1.0, 4.0]).unwrap(), "");
    for out in [ends.median(), ends.quantile(0.5)] {
        assert_eq!((out.to_list("x"), out.to_list("z")), (vec![0.0], vec![2.5]));
    }
    assert_eq!(ends.quantile(0.25).to_list("x"), [-5e307]);
    let low = Dataset::new(df!("x" => [-1e300, f64::NEG_INFINITY]).unwrap(), "");
    assert_eq!(low.median().to_list("x"), [f64::NEG_INFINITY]);
    assert_eq!(ds.quantile(0.3).to_list("x"), [f64::NEG_INFINITY]);
    assert_eq!(ds.groupby(&["k"], &[("x", "median")]).to_list("x"), [-1.45]);
    let cells = ds.pivot_table("x", "k", "j", "median");
    assert_eq!(cells.to_list("u"), [-1.45]);
    let wild = Dataset::new(
        df!("k" => ["a", "a"], "x" => [f64::NEG_INFINITY, 5.0], "j" => ["u", "u"]).unwrap(),
        "",
    );
    assert_eq!(
        wild.groupby(&["k"], &[("x", "median")]).to_list("x"),
        [f64::NEG_INFINITY]
    );
    assert_eq!(
        wild.pivot_table("x", "k", "j", "median").to_list("u"),
        [f64::NEG_INFINITY]
    );
}
