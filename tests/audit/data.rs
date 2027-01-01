//! Audit checks: data.

use super::*;

#[test]
fn random_splits_part_one_value_from_the_missing_ones() {
    // DecisionTreeRegressor(splitter="random"): 3 nodes for most seeds, missing on the right.
    let mut data = ds(df!("x" => [1.0, 1.0, f64::NAN, f64::NAN, 1.0, f64::NAN], "y" => [1.0, 2.0, 10.0, 11.0, 1.5, 12.0]).unwrap());
    data.set_role("x", ColumnRole::Feature); // one value: a constant column, left out by default
    let split: usize = (0..10)
        .filter(|seed| {
            let mut tree = DecisionTreeRegressor::new()
                .splitter("random")
                .random_state(*seed);
            tree.fit(&data, "y");
            tree.tree_.node_count() == 3
        })
        .count();
    assert!(split > 0, "no seed split the value from the missing ones");
}

#[test]
fn stratify_sees_minus_zero_as_zero() {
    // np.unique([-0.0, 0.0, 1, 1]) has two classes, so each has two rows.
    let data = ds(df!("x" => [1, 2, 3, 4], "y" => [-0.0, 0.0, 1.0, 1.0]).unwrap());
    let (train, test) = try_train_test_split(&data, 2.0, 42, "y").unwrap();
    assert_eq!((train.height(), test.height()), (2, 2));
}

#[test]
fn a_whole_test_size_past_the_rows_is_refused() {
    let data = ds(df!("x" => [1, 2, 3, 4]).unwrap());
    assert!(matches!(
        try_train_test_split(&data, 1e30, 42, ""),
        Err(SplitError::TestSize { .. })
    ));
}

#[test]
fn a_role_set_by_hand_survives_cleaning() {
    let mut data = ds(df!("id" => [Some(1.0), None, Some(3.0)], "y" => [1.0, 2.0, 3.0]).unwrap());
    data.set_role("id", ColumnRole::Identifier);
    assert_eq!(data.dropna(&[]).role("id"), ColumnRole::Identifier);
}

#[test]
fn fillna_keeps_the_column_type() {
    // pandas: an Int32 column filled with 0 stays Int32; a float32 one filled with 0.1 float32.
    let data = ds(df!("a" => [Some(1i32), None], "b" => [Some(1.0f32), None]).unwrap());
    let filled = data.fillna(&[("a", 0i64.into()), ("b", 0.1.into())]);
    assert_eq!(
        filled.dataframe().column("a").unwrap().dtype(),
        &DataType::Int32
    );
    assert_eq!(
        filled.dataframe().column("b").unwrap().dtype(),
        &DataType::Float32
    );
}

#[test]
fn sort_values_by_nothing_keeps_the_rows() {
    // pd.DataFrame({"a": [2, 1]}).sort_values([]) keeps [2, 1].
    let data = ds(df!("a" => [2.0, 1.0]).unwrap());
    assert_eq!(data.sort_values(&[], &[]).to_list("a"), [2.0, 1.0]);
}

#[test]
fn melt_takes_each_column_once_and_may_take_none() {
    // pandas: shapes (2, 3) and (0, 3), the columns id, variable, value.
    let data = ds(df!("id" => [1i64, 2], "x" => [4i64, 3], "z" => [7i64, 8]).unwrap());
    let twice = data.try_melt(&["id"], &["x", "z", "x"]).unwrap();
    assert_eq!(twice.shape(), (4, 3));
    assert_eq!(twice.to_list("value"), [4.0, 3.0, 7.0, 8.0]);
    let none = data.try_melt(&["id"], &["id"]).unwrap();
    assert_eq!(
        (none.shape(), none.columns()),
        (
            (0, 3),
            vec!["id".to_string(), "variable".into(), "value".into()]
        )
    );
}

#[test]
fn nlargest_refuses_text() {
    // pandas: TypeError for an object column.
    let data = ds(df!("id" => [1i64, 2], "s" => ["2", "10"]).unwrap());
    assert!(
        data.try_nlargest(1, "s")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"ColumnNotNumeric { column: "s""#))
    );
    assert!(data.try_nsmallest(1, "id").is_ok());
}

#[test]
fn nan_is_missing_in_the_cached_stats_and_counts() {
    // H12. pandas on [1, NaN, 3]: mean 2, median 2, isna().sum() 1, info() 2 non-null.
    let data = ds(df!("x" => [1.0, f64::NAN, 3.0]).unwrap());
    let stats = data.try_numeric_stats("x").unwrap();
    assert_eq!(
        (stats.mean, stats.median, stats.min, stats.max),
        (2.0, 2.0, 1.0, 3.0)
    );
    let info = data.try_column_info("x").unwrap();
    assert_eq!((info.null_count, info.missing_count), (0, 1));
    assert_eq!(data.isna().to_list("x"), [0.0, 1.0, 0.0]);
    assert!(!data.missing_matrix().svg().contains("no missing values"));
}

#[test]
fn an_indicator_named_like_a_feature_keeps_both() {
    // H44. scikit-learn: rows [2, 90, 0] and [2, 91, 1].
    let data = ds(df!("x" => [Some(2.0), None], "missingindicator_x" => [90.0, 91.0]).unwrap());
    let out = SimpleImputer::new()
        .add_indicator(true)
        .fit_transform(&data);
    assert_eq!(out.shape(), (2, 3));
    assert_eq!(out.to_list("missingindicator_x"), [90.0, 91.0]);
    assert_eq!(out.to_list("missingindicator_x.1"), [0.0, 1.0]);
}

#[test]
fn an_overwritten_column_loses_its_role_and_a_filter_keeps_it() {
    let data = ds(
        df!("id" => [1i64, 2, 3, 4], "c" => [5.0, 5.0, 5.0, 5.0], "y" => [1.0, 2.0, 3.0, 4.0])
            .unwrap(),
    );
    assert_eq!(data.role("c"), ColumnRole::Constant);
    let changed = data.assign(&[(
        "c",
        rusmlai::polars::prelude::col("y") * rusmlai::polars::prelude::lit(2.0),
    )]);
    assert_eq!(changed.role("c"), ColumnRole::Feature);
    assert_eq!(data.iloc(0..2).role("c"), ColumnRole::Constant);
}

#[test]
fn fillna_puts_text_into_nan() {
    // pandas: pd.Series([nan, 1.0, None]).fillna("missing") -> ["missing", 1.0, "missing"].
    let data = ds(df!("x" => [Some(f64::NAN), Some(1.0), None]).unwrap());
    let filled = data.try_fillna(&[("x", "missing".into())]).unwrap();
    let text: Vec<Option<String>> = filled
        .dataframe()
        .column("x")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|v| v.map(String::from))
        .collect();
    assert_eq!(
        text.iter()
            .filter(|v| v.as_deref() == Some("missing"))
            .count(),
        2
    );
}

#[test]
fn duration_columns_cast_split_and_hash() {
    let d = Series::new(
        "d".into(),
        [
            3_600_000_000i64,
            7_200_000_000,
            3_600_000_000,
            7_200_000_000,
        ],
    )
    .cast(&DataType::Duration(TimeUnit::Microseconds))
    .unwrap();
    let frame = DataFrame::new(
        4,
        vec![
            d.into_column(),
            Column::new("y".into(), [1.0, 2.0, 3.0, 4.0]),
        ],
    )
    .unwrap();
    let data = ds(frame);
    assert!(data.try_astype(&[("d", "str")]).is_ok());
    assert_eq!(data.try_get_dummies(&["d"]).unwrap().width(), 3);
    assert!(data.try_melt(&[], &["d", "y"]).is_ok());
    assert!(try_train_test_split(&data, 0.5, 0, "d").is_ok());
    assert!(DummyRegressor::new().try_fit(&data, "y").is_ok());
}

#[test]
fn negative_zero_is_zero_in_metrics_sort_and_rank() {
    // numpy: one class; pandas: rank [1.5, 1.5], sort keeps the order.
    let y = Series::new("y".into(), [0.0, -0.0, 1.0, 1.0]);
    let s = Series::new("s".into(), [0.1, 0.2, 0.8, 0.9]);
    assert_eq!(roc_auc_score(&y, &s), 1.0);
    let data = ds(df!("x" => [0.0, -0.0]).unwrap());
    assert_eq!(data.rank("average", true, false).to_list("x"), [1.5, 1.5]);
    let sorted = data.sort_values(&["x"], &[true]);
    assert!(sorted.to_list("x")[0].is_sign_positive());
    assert!(
        data.try_sort_values(&[], &[true, false])
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "ascending""#))
    );
}

#[test]
fn h90_a_grouped_int32_sum_does_not_overflow() {
    // pandas: df.groupby("g")["x"].sum() == 4_000_000_000.
    let data = ds(df!("g" => ["A", "A"], "x" => [2_000_000_000i32, 2_000_000_000]).unwrap());
    let svg = data.try_bar("g", "x", "", "sum").unwrap().svg();
    assert!(svg.contains("4000000000"));
}

#[test]
fn fillna_with_nothing_to_fill_keeps_a_role_set_by_hand() {
    let mut data = ds(df!("code" => [3.0, 1.0, 2.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    data.set_role("code", ColumnRole::Identifier);
    assert_eq!(
        data.fillna(&[("code", 0.into())]).role("code"),
        ColumnRole::Identifier
    );
}

#[test]
fn shift_by_the_smallest_i64_moves_every_row_out() {
    // pandas: pd.Series([1.0, 2.0, 3.0]).shift(-2**63) is all NaN.
    let data = ds(df!("x" => [1.0, 2.0, 3.0]).unwrap());
    for periods in [i64::MIN, i64::MAX] {
        assert_eq!(
            data.shift(periods)
                .dataframe()
                .column("x")
                .unwrap()
                .null_count(),
            3
        );
        assert_eq!(
            data.diff(periods)
                .dataframe()
                .column("x")
                .unwrap()
                .null_count(),
            3
        );
    }
}

#[test]
fn replace_finds_a_float32_value() {
    // pandas 3: pd.Series(np.array([0.1, 0.2], dtype=np.float32)).replace(0.1, 9.0) == [9.0, 0.2].
    let data = ds(df!("x" => [0.1f32, 0.2f32]).unwrap());
    let out = data.replace("x", &[(0.1.into(), 9.0.into())]);
    assert_eq!(out.to_list("x")[0], 9.0);
}

#[test]
fn merge_refuses_a_suffix_that_names_a_column_twice_and_joins_mixed_number_keys() {
    let left = ds(df!("k" => [1i64, 2], "v" => [1.0, 2.0]).unwrap());
    let right = ds(df!("k" => [1i64, 2], "v" => [3.0, 4.0], "v_x" => [5.0, 6.0]).unwrap());
    assert!(
        left.try_merge(&right, &["k"], "inner")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "merge""#))
    );
    // pandas merges int64 keys with float64 keys by value.
    let floats = ds(df!("k" => [1.0, 2.0], "w" => [7.0, 8.0]).unwrap());
    let out = left.merge(&floats, &["k", "k"], "inner");
    assert_eq!(out.to_list("w"), [7.0, 8.0]);
}

#[test]
fn the_stats_cache_keeps_an_infinite_variance() {
    let dir = std::env::temp_dir().join(format!("rusmlai-inf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("inf.csv");
    std::fs::write(&path, "x\n0\n1e200\n").unwrap();
    let path: &str = path.to_str().unwrap();
    let first = read_csv(path);
    assert_eq!(
        first.try_numeric_stats("x").unwrap().variance,
        f64::INFINITY
    );
    let again = read_csv(path); // from the cache
    assert_eq!(
        again.try_numeric_stats("x").unwrap().variance,
        f64::INFINITY
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stats_of_the_two_largest_floats_do_not_overflow() {
    // pandas: pd.Series([-1e308, 1e308]).median() == 0.0, .var() == inf.
    let data = ds(df!("x" => [-1e308, 1e308]).unwrap());
    let stats = data.try_numeric_stats("x").unwrap();
    assert_eq!(stats.median, 0.0);
    assert_eq!(stats.variance, f64::INFINITY);
}

#[test]
fn merge_keeps_whole_number_keys_of_two_types_apart() {
    // pandas: int64 keys [2^53, 2^53 + 1, 2^53 + 2] against uint64 [2^53 + 1, 2^53 + 2] give 2
    // rows, keys int64 [9007199254740993, 9007199254740994].
    let top: i64 = 1 << 53;
    let left = ds(df!("k" => [top, top + 1, top + 2], "a" => [1.0, 2.0, 3.0]).unwrap());
    let right = ds(df!("k" => [top as u64 + 1, top as u64 + 2], "b" => [4.0, 5.0]).unwrap());
    let out = left.merge(&right, &["k"], "inner");
    assert_eq!(out.to_list("a"), [2.0, 3.0]);
    let keys = out
        .dataframe()
        .column("k")
        .unwrap()
        .cast(&DataType::Int64)
        .unwrap();
    assert_eq!(
        keys.i64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<i64>>(),
        [top + 1, top + 2]
    );
}

#[test]
fn merge_suffixes_a_suffixed_name_found_on_both_sides() {
    // pandas: ['k', 'v_x', 'v_x_x', 'v_y', 'v_x_y'].
    let left = ds(df!("k" => [1i64, 2], "v" => [1.0, 2.0], "v_x" => [3.0, 4.0]).unwrap());
    let right = ds(df!("k" => [1i64, 2], "v" => [5.0, 6.0], "v_x" => [7.0, 8.0]).unwrap());
    let out = left.merge(&right, &["k"], "inner");
    assert_eq!(out.columns(), ["k", "v_x", "v_x_x", "v_y", "v_x_y"]);
    assert_eq!(out.to_list("v_x_y"), [7.0, 8.0]);
}

#[test]
fn concat_keeps_the_rows_of_a_dataset_without_columns() {
    // pandas: concat of 2 rows without columns and x [1, 3] gives x [nan, nan, 1, 3].
    let none = ds(df!("d" => [None::<&str>, None]).unwrap()).get_dummies(&["d"]);
    assert_eq!(none.shape(), (2, 0));
    let x = ds(df!("x" => [1.0, 3.0]).unwrap());
    let out = Dataset::concat(&[&none, &x]);
    assert_eq!(out.shape(), (4, 1));
    let values: Vec<f64> = out.to_list("x");
    assert!(values[0].is_nan() && values[1].is_nan() && values[2..] == [1.0, 3.0]);
    assert_eq!(Dataset::concat(&[&none, &none]).shape(), (4, 0));
}

#[test]
fn merge_keeps_integer_keys_past_2_53_apart_from_float_keys() {
    // pandas matches 2^53.0 to both 2^53 and 2^53 + 1 (as float64 they are one number).
    let top: i64 = 1 << 53;
    let left = ds(df!("k" => [top, top + 1], "a" => [1.0, 2.0]).unwrap());
    let right = ds(df!("k" => [top as f64], "b" => [3.0]).unwrap());
    assert_eq!(left.merge(&right, &["k"], "inner").to_list("a"), [1.0]);
    // A fraction can't be an integer key: refused rather than rounded.
    let half = ds(df!("k" => [0.5, top as f64], "b" => [3.0, 4.0]).unwrap());
    assert!(
        left.try_merge(&half, &["k"], "inner")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "merge""#))
    );
    // Small integers join floats as before.
    let small = ds(df!("k" => [1i64, 2], "a" => [1.0, 2.0]).unwrap());
    let floats = ds(df!("k" => [2.0, 2.5], "b" => [3.0, 4.0]).unwrap());
    assert_eq!(small.merge(&floats, &["k"], "inner").to_list("a"), [2.0]);
}

#[test]
fn to_csv_writes_whole_numbers_past_i64_that_read_csv_reads_back() {
    // pandas reads them as uint64, and -1 beside 2^63 as text.
    let dir = scratch("audit-u64-csv");
    let top: u64 = 1 << 63;
    let mut data = ds(df!("x" => [top, top + 1], "y" => [1i64, 2]).unwrap());
    data.to_csv(dir.join("big.csv"));
    let back: Dataset = read_csv(dir.join("big.csv"));
    let x = back.dataframe().column("x").unwrap();
    assert_eq!(x.dtype(), &DataType::UInt64);
    assert_eq!(
        x.u64().unwrap().into_no_null_iter().collect::<Vec<u64>>(),
        [top, top + 1]
    );
    std::fs::write(dir.join("mixed.csv"), "x\n-1\n9223372036854775808\n").unwrap();
    assert_eq!(
        read_csv(dir.join("mixed.csv"))
            .dataframe()
            .column("x")
            .unwrap()
            .dtype(),
        &DataType::String
    );
}

#[test]
fn read_csv_takes_a_header_that_meets_a_name_polars_makes() {
    // pandas: ['a', 'a.1', 'a_duplicated_0'], every field kept.
    let dir = scratch("audit-dup-header");
    std::fs::write(dir.join("dup.csv"), "a,a,a_duplicated_0\n1,2,3\n").unwrap();
    let back: Dataset = read_csv(dir.join("dup.csv"));
    assert_eq!(back.columns(), ["a", "a.1", "a_duplicated_0"]);
    assert_eq!(back.to_list("a_duplicated_0"), [3.0]);
    // A ragged row stays an error (pandas: "Error tokenizing data"), never generic names.
    for (name, text, line) in [
        ("wide.csv", "a,b\n1,2,3\n", 2),
        ("late.csv", "a,b\n1,2\n3,4,5\n", 3),
        ("rows.csv", "a,b\n1,2,3\n4,5,6\n", 2),
    ] {
        std::fs::write(dir.join(name), text).unwrap();
        let error: String = try_read_csv(dir.join(name)).unwrap_err().to_string();
        assert!(
            error.contains(&format!("line {line} has 3 fields, but the header has 2")),
            "{error}"
        );
    }
}

#[test]
fn a_role_set_by_hand_survives_to_csv_under_the_name_read_csv_gives() {
    let dir = scratch("audit-role-csv");
    let mut data = ds(df!("" => [5.0, 5.0, 5.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    data.set_role("", ColumnRole::Feature);
    data.to_csv(dir.join("roles.csv"));
    let back: Dataset = read_csv(dir.join("roles.csv"));
    assert_eq!(back.columns(), ["Unnamed: 0", "y"]);
    assert_eq!(back.role("Unnamed: 0"), ColumnRole::Feature);
}

#[test]
fn the_std_of_a_very_wide_or_very_narrow_column_is_finite() {
    // About 7.07e199 and 7.07e-201 (pandas and numpy give inf and 0: their squares overflow).
    let wide = ds(df!("x" => [0.0, 1e200]).unwrap());
    let std: f64 = wide.try_numeric_stats("x").unwrap().std;
    assert!((std / (1e200 / 2f64.sqrt()) - 1.0).abs() < 1e-12, "{std}");
    let narrow = ds(df!("x" => [0.0, 1e-200]).unwrap());
    let std: f64 = narrow.try_numeric_stats("x").unwrap().std;
    assert!((std / (1e-200 / 2f64.sqrt()) - 1.0).abs() < 1e-12, "{std}");
    // Ordinary columns keep their exact values; one value has no std, as in pandas.
    assert_eq!(
        ds(df!("x" => [1.0, 2.0, 3.0]).unwrap())
            .try_numeric_stats("x")
            .unwrap()
            .std,
        1.0
    );
    assert!(
        ds(df!("x" => [4.0]).unwrap())
            .try_numeric_stats("x")
            .unwrap()
            .std
            .is_nan()
    );
}

#[test]
fn query_compares_nan_as_pandas_does() {
    // pandas: x > 2 -> [3.0]; x != 2 -> every row; x == x -> no NaN.
    let data =
        ds(df!("x" => [1.0, f64::NAN, 3.0], "n" => [1i64, 2, 3], "s" => ["a", "b", "c"]).unwrap());
    assert_eq!(data.query(col("x").gt(lit(2.0))).to_list("x"), [3.0]);
    assert_eq!(data.query(col("x").lt(lit(2.0))).to_list("x"), [1.0]);
    assert_eq!(data.query(col("x").neq(lit(2.0))).height(), 3);
    assert_eq!(data.query(col("x").eq(col("x"))).to_list("x"), [1.0, 3.0]);
    assert_eq!(data.query(col("x").gt(lit(2.0)).not()).height(), 2);
    assert_eq!(
        data.query(col("n").gt(lit(1)).and(col("s").neq(lit("c"))))
            .to_list("n"),
        [2.0]
    );
}

#[test]
fn an_outer_merge_sorts_integer_keys_past_i64_as_numbers() {
    // pandas (as float64): [-1, 2, 10, 2^63].
    let a = ds(df!("k" => [-1i64, 10, 2], "a" => [1i64, 2, 3]).unwrap());
    let b = ds(df!("k" => [1u64 << 63], "b" => [9i64]).unwrap());
    let joined: Dataset = a.merge(&b, &["k"], "outer");
    let keys: Vec<String> = joined
        .dataframe()
        .column("k")
        .unwrap()
        .cast(&DataType::String)
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|k| k.unwrap().to_string())
        .collect();
    assert_eq!(keys, ["-1", "2", "10", "9223372036854775808"]);
}

#[test]
fn time_columns_of_many_rows_get_their_stats() {
    // Polars' streaming group_by on a duration of 40 rows panicked inside Polars.
    for to in [
        DataType::Duration(TimeUnit::Microseconds),
        DataType::Datetime(TimeUnit::Microseconds, None),
        DataType::Date,
        DataType::Time,
    ] {
        let frame = df!("x" => (0..40).map(|v| v % 3 * 1000).collect::<Vec<i64>>()).unwrap();
        let data = ds(frame
            .lazy()
            .with_columns([col("x").cast(to.clone())])
            .collect()
            .unwrap());
        assert_eq!(
            data.try_categorical_stats("x").unwrap().unique_count,
            3,
            "{to:?}"
        );
        // value_counts and groupby group by the same keys.
        assert_eq!(data.value_counts("x", false).height(), 3, "{to:?}");
        let rows = ds(df!("v" => (0..40).map(f64::from).collect::<Vec<f64>>()).unwrap())
            .dataframe()
            .hstack(data.dataframe().columns())
            .unwrap();
        assert_eq!(
            ds(rows).groupby(&["x"], &[("v", "mean")]).height(),
            3,
            "{to:?}"
        );
    }
}

#[test]
fn concat_and_melt_keep_whole_numbers_past_2_53_apart() {
    let top: u64 = 1 << 63;
    let signed = ds(df!("x" => [-1i64, -2]).unwrap());
    let unsigned = ds(df!("x" => [top, top + 1]).unwrap());
    let texts = |d: &Dataset, c: &str| -> Vec<String> {
        d.dataframe()
            .column(c)
            .unwrap()
            .cast(&DataType::String)
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_string())
            .collect()
    };
    let both: Dataset = Dataset::concat(&[&signed, &unsigned]);
    assert_eq!(
        texts(&both, "x"),
        ["-1", "-2", "9223372036854775808", "9223372036854775809"]
    );
    // Without negatives they fit u64; small ones join as float64, as in pandas.
    assert_eq!(
        Dataset::concat(&[&ds(df!("x" => [1i64]).unwrap()), &unsigned])
            .dataframe()
            .column("x")
            .unwrap()
            .dtype(),
        &DataType::UInt64
    );
    assert_eq!(
        Dataset::concat(&[&signed, &ds(df!("x" => [5u64]).unwrap())])
            .dataframe()
            .column("x")
            .unwrap()
            .dtype(),
        &DataType::Float64
    );
    let wide = ds(df!("a" => [-1i64], "b" => [top], "c" => [top + 1]).unwrap());
    assert_eq!(
        texts(&wide.melt(&[], &[]), "value"),
        ["-1", "9223372036854775808", "9223372036854775809"]
    );
}

#[test]
fn a_replacement_that_finds_no_row_changes_nothing() {
    let big: i64 = (1 << 53) + 1;
    let data = ds(df!("x" => [big, 1]).unwrap());
    let out: Dataset = data.replace("x", &[((-1).into(), 0.5.into())]);
    assert_eq!(
        out.dataframe().column("x").unwrap().i64().unwrap().get(0),
        Some(big)
    );
    // A pair that finds a row still turns the column float, as in pandas.
    assert_eq!(
        data.replace("x", &[(1.into(), 0.5.into())])
            .dataframe()
            .column("x")
            .unwrap()
            .dtype(),
        &DataType::Float64
    );
}

#[test]
fn a_cleaning_step_that_changes_nothing_keeps_a_role_set_by_hand() {
    let mut data = ds(df!("id" => (0..30i64).collect::<Vec<i64>>(), "y" => (0..30).map(|i| f64::from(i) * 2.0).collect::<Vec<f64>>()).unwrap());
    data.set_role("id", ColumnRole::Feature);
    for (step, out) in [("clip", data.clip(-1.0, 100.0)), ("ffill", data.ffill())] {
        assert_eq!(out.role("id"), ColumnRole::Feature, "{step}");
        LinearRegression::new().fit(&out, "y");
    }
    // A step that changes a value makes a new column: its role comes back from its values.
    assert_eq!(
        data.replace("id", &[(0.into(), 100.into())]).role("id"),
        ColumnRole::Identifier
    );
}

#[test]
fn melt_keeps_numbers_beside_a_column_of_nulls() {
    let data = ds(DataFrame::new(
        2,
        vec![
            Column::new("a".into(), [1i64, 2]),
            Column::new_empty("b".into(), &DataType::Null)
                .extend_constant(AnyValue::Null, 2)
                .unwrap(),
        ],
    )
    .unwrap());
    let long: Dataset = data.melt(&[], &[]);
    assert_eq!(
        long.dataframe().column("value").unwrap().dtype(),
        &DataType::Int64
    );
    // Nor does it make whole numbers past 2^53 float.
    let top: u64 = 1 << 63;
    let nulls = Column::new_empty("c".into(), &DataType::Null)
        .extend_constant(AnyValue::Null, 1)
        .unwrap();
    let wide = ds(DataFrame::new(
        1,
        vec![
            Column::new("a".into(), [-1i64]),
            Column::new("b".into(), [top + 1]),
            nulls,
        ],
    )
    .unwrap());
    let value = wide
        .melt(&[], &[])
        .dataframe()
        .column("value")
        .unwrap()
        .clone();
    assert_eq!(value.str().unwrap().get(1), Some("9223372036854775809"));
}

#[test]
fn a_split_carries_the_role_whether_or_not_it_was_asked_for() {
    // 60 distinct keys are an id; the 45 of a split alone are too few to look like one. An
    // assigned column has no stats, so no role, until someone asks.
    let data = || {
        ds(df!("x" => (0..60).map(|i| f64::from(i % 7)).collect::<Vec<f64>>(), "y" => (0..60).map(f64::from).collect::<Vec<f64>>()).unwrap()).assign(&[("key", col("y").cast(DataType::Int64))])
    };
    let (unasked, _) = train_test_split(&data(), 0.25, 42, "");
    let asked: Dataset = data();
    assert_eq!(asked.role("key"), ColumnRole::Identifier);
    let (train, _) = train_test_split(&asked, 0.25, 42, "");
    assert_eq!(unasked.role("key"), ColumnRole::Identifier);
    assert_eq!(train.role("key"), ColumnRole::Identifier);
    // A filter carries it too.
    assert_eq!(
        data().query(col("y").lt(lit(45.0))).role("key"),
        ColumnRole::Identifier
    );
}

#[test]
fn get_dummies_encodes_a_cut_column_by_default() {
    // pandas: get_dummies(df) encodes category columns, which pd.cut makes.
    let data = ds(df!("x" => [1.0, 5.0, 9.0]).unwrap()).assign(&[(
        "bin",
        col("x").cut(vec![4.0], Some(["low", "high"]), false, false),
    )]);
    let out: Dataset = data.get_dummies(&[]);
    assert_eq!(out.columns(), ["x", "bin_low", "bin_high"]); // category order, as pandas
    assert_eq!(out.columns(), data.get_dummies(&["bin"]).columns());
}

fn with_durations(rows: usize) -> Dataset {
    let mut frame = df!(
        "d" => (0..rows as i64).map(|i| (i % 3) * 1_000_000).collect::<Vec<i64>>(),
        "k" => (0..rows).map(|i| if i % 3 == 0 { "a" } else { "b" }).collect::<Vec<&str>>()
    )
    .unwrap();
    let d: Column = frame
        .column("d")
        .unwrap()
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    frame.with_column(d).unwrap();
    ds(frame)
}

#[test]
fn time_columns_of_40_rows_or_more_group_without_a_polars_panic() {
    let data: Dataset = with_durations(50);
    let gains: Vec<(String, f64)> = data.information_gain("k");
    assert_eq!(gains[0].0, "d");
    assert!(gains[0].1 > 0.6, "{gains:?}"); // d sets k: all of its 0.64 nats
    assert_eq!(data.information_gain("d")[0].0, "k");
    // The imputer's mode of a duration, with a null to fill.
    let mut frame: DataFrame = data.dataframe().clone();
    let d: Column = frame.column("d").unwrap().clone();
    let holed: Column = d
        .as_materialized_series()
        .slice(0, 49)
        .extend_constant(AnyValue::Null, 1)
        .unwrap()
        .into();
    frame.with_column(holed).unwrap();
    let holed: Dataset = ds(frame).select(&["d"]);
    let mut imputer = SimpleImputer::new().strategy("most_frequent");
    imputer.fit(&holed);
    let filled: Dataset = imputer.transform(&holed);
    assert_eq!(filled.dataframe().column("d").unwrap().null_count(), 0);
    assert_eq!(
        filled.dataframe().column("d").unwrap().dtype(),
        &DataType::Duration(TimeUnit::Microseconds)
    );
}

#[test]
fn mean_and_median_refuse_a_text_column_even_with_no_values() {
    let empty = ds(df!("x" => [None::<&str>, None]).unwrap());
    for strategy in ["mean", "median"] {
        let mut imputer = SimpleImputer::new()
            .strategy(strategy)
            .keep_empty_features(true);
        assert!(
            imputer.try_fit(&empty).is_err_and(
                |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "x""#)
            ),
            "{strategy}"
        );
    }
}

#[test]
fn float32_columns_meet_values_past_their_range_as_float64() {
    let data = ds(df!("f" => [1.0f32, f32::INFINITY]).unwrap());
    // 1e50 as float32 is inf: it found the inf row.
    let out: Dataset = data.replace("f", &[(1e50.into(), 9.0.into())]);
    assert_eq!(out.to_list("f"), [1.0, f64::INFINITY]);
    let held: Dataset = ds(df!("f" => [1.0f32]).unwrap()).clip(1e50, f64::INFINITY);
    assert_eq!(held.to_list("f"), [1e50]);
    // A whole float finds only its own integer, not 2^53 + 1 beside it.
    let big: i64 = 1 << 53;
    let ints = ds(df!("x" => [big, big + 1]).unwrap());
    let out: Dataset = ints.replace("x", &[((big as f64).into(), 0.into())]);
    assert_eq!(
        out.dataframe()
            .column("x")
            .unwrap()
            .i64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<i64>>(),
        [0, big + 1]
    );
}

#[test]
fn melt_keeps_columns_of_one_date_type_as_dates() {
    let mut frame = df!("id" => [1, 2], "a" => [1i32, 2], "b" => [3i32, 4]).unwrap();
    for c in ["a", "b"] {
        let date: Column = frame.column(c).unwrap().cast(&DataType::Date).unwrap();
        frame.with_column(date).unwrap();
    }
    let long: Dataset = ds(frame).melt(&["id"], &[]);
    assert_eq!(
        long.dataframe().column("value").unwrap().dtype(),
        &DataType::Date
    );
}

#[test]
fn nlargest_past_the_values_keeps_the_roles() {
    let mut data = ds(df!("id" => [1.0, 2.0, 3.0], "x" => [Some(5.0), None, Some(1.0)]).unwrap());
    data.set_role("id", ColumnRole::Feature);
    data.set_role("x", ColumnRole::Identifier);
    assert_eq!(data.nlargest(3, "x").role("x"), ColumnRole::Identifier);
    assert_eq!(data.nsmallest(2, "x").role("x"), ColumnRole::Identifier);
}

#[test]
fn a_chain_of_subsets_keeps_the_roles_of_the_table_it_began_with() {
    let dir = scratch("audit-subset-chain");
    let rows: Vec<String> = (0..60)
        .map(|i| format!("{i},{},{}", i % 7, i % 5))
        .collect();
    std::fs::write(
        dir.join("t.csv"),
        format!("row_id,x,y\n{}\n", rows.join("\n")),
    )
    .unwrap();
    let data: Dataset = read_csv(dir.join("t.csv"));
    assert_eq!(data.role("row_id"), ColumnRole::Identifier);
    let chain: Dataset = data
        .query(col("x").gt(lit(1)))
        .sort_values(&["y"], &[true])
        .iloc(0..10);
    assert_eq!(chain.height(), 10);
    assert_eq!(chain.role("row_id"), ColumnRole::Identifier);
    assert_eq!(chain.role("x"), ColumnRole::Feature);
}

#[test]
fn to_csv_of_a_table_of_plain_numbers_caches_what_read_csv_reads() {
    let dir = scratch("audit-csv-plain");
    let mut plain = ds(df!("" => [1i64, 2, 3], "a" => [0.5, 1.5, 2.5], "b" => [true, false, true], "n" => [Some(1.0), None, Some(3.0)]).unwrap());
    plain.to_csv(dir.join("plain.csv"));
    let back: Dataset = read_csv(dir.join("plain.csv"));
    assert_eq!(back.columns(), ["Unnamed: 0", "a", "b", "n"]);
    assert_eq!(back.dtypes(), ["i64", "f64", "bool", "f64"]);
    // A cache hit, not a recomputation: the stats are the ones `to_csv` wrote.
    assert_eq!(back.try_numeric_stats("a").unwrap().median, 1.5);
    assert_eq!(back.try_numeric_stats("n").unwrap().max, 3.0);
    assert_eq!(back.dataframe().column("n").unwrap().null_count(), 1);
    // A NaN reads back as a null ("NaN" is a missing value), so that table is read again.
    let mut with_nan = ds(df!("x" => [1.0, f64::NAN, 3.0], "y" => [1i64, 2, 3]).unwrap());
    with_nan.to_csv(dir.join("nan.csv"));
    let back: Dataset = read_csv(dir.join("nan.csv"));
    assert_eq!(back.dataframe().column("x").unwrap().null_count(), 1);
    assert_eq!(back.try_numeric_stats("x").unwrap().max, 3.0);
}

#[test]
fn query_takes_a_null_in_a_float_column_as_it_takes_nan() {
    // pandas: a missing value is NaN, and NaN != 1.0 is True: both rows stay.
    let data = ds(df!("x" => [Some(1.0), Some(f64::NAN), None, Some(2.0)]).unwrap());
    assert_eq!(data.query(col("x").neq(lit(1.0))).height(), 3);
    assert_eq!(data.query(col("x").gt(lit(1.0))).height(), 1);
    assert_eq!(data.query(col("x").eq(lit(1.0))).height(), 1);
}

#[test]
fn merge_groupby_pivot_and_dummies_name_a_clash_instead_of_leaking_polars() {
    let left = ds(df!("k" => [1i64, 2], "a" => [1.0, 2.0]).unwrap());
    let right = ds(df!("z" => [1i64, 2]).unwrap());
    // pandas: MergeError "No common columns to perform merge on".
    assert!(
        left.try_merge(&right, &[], "inner")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "on""#))
    );
    assert!(left.try_merge(&left, &[], "inner").is_ok());
    let error = left
        .try_groupby(&["k"], &[("k", "count")])
        .unwrap_err()
        .to_string();
    assert!(error.contains("different names"), "{error}");
    assert!(left.try_groupby(&["k"], &[("a", "sum")]).is_ok());
    // A level named like the index: pivot_table over "k" with columns "k" itself.
    let pivot = ds(df!("g" => ["a", "g"], "v" => [1.0, 2.0], "i" => ["x", "y"]).unwrap());
    assert!(pivot.try_pivot_table("v", "i", "g", "sum").is_ok());
    let clash = ds(df!("i" => ["x", "i"], "v" => [1.0, 2.0], "g" => ["a", "b"]).unwrap());
    assert!(
        clash
            .try_pivot_table("v", "i", "i", "sum")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "columns""#))
    );
    // get_dummies: "a_x" exists already, and "a" is one level "x" of the column "a".
    let dummies = ds(df!("a" => ["x", "y"], "a_x" => [1i64, 2]).unwrap());
    let error = dummies.try_get_dummies(&["a"]).unwrap_err().to_string();
    assert!(error.contains("different names"), "{error}");
    assert!(
        ds(df!("a" => ["x", "y"]).unwrap())
            .try_get_dummies(&["a"])
            .is_ok()
    );
}

#[test]
fn melt_names_a_clash_and_replace_skips_a_pair_of_another_type() {
    let data = ds(df!("value" => [1, 2], "a" => [3, 4]).unwrap());
    assert!(
        data.try_melt(&["value"], &["a"])
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "id_vars""#))
    );
    let nums = ds(df!("x" => [1.0, 2.0]).unwrap());
    let same = nums
        .try_replace(
            "x",
            &[(Value::Text("one".into()), Value::Text("two".into()))],
        )
        .unwrap();
    assert_eq!(same.to_list("x"), vec![1.0, 2.0]);
    let text = ds(df!("x" => ["a", "b"]).unwrap());
    assert!(
        text.try_replace("x", &[(Value::Int(1), Value::Int(2))])
            .is_ok()
    );
}

#[test]
fn query_negation_keeps_nan_and_null_rows_as_pandas() {
    let data = ds(df!("x" => [Some(1.0), Some(f64::NAN), None, Some(3.0)]).unwrap());
    assert_eq!(data.query(col("x").lt(lit(2.0)).not()).height(), 3);
}

#[test]
fn replace_and_fillna_keep_integers_past_two_to_the_53() {
    let data = ds(df!("x" => [i64::MAX, 1]).unwrap());
    let same = data
        .try_replace(
            "x",
            &[(Value::Float(9_223_372_036_854_775_808.0), Value::Int(0))],
        )
        .unwrap();
    assert_eq!(
        same.dataframe().column("x").unwrap().i64().unwrap().get(0),
        Some(i64::MAX)
    );
    let big = ds(df!("x" => [Some(9_007_199_254_740_993i64), None]).unwrap());
    let filled = big.try_fillna(&[("x", Value::Float(0.0))]).unwrap();
    let column = filled
        .dataframe()
        .column("x")
        .unwrap()
        .i64()
        .unwrap()
        .clone();
    assert_eq!(
        (column.get(0), column.get(1)),
        (Some(9_007_199_254_740_993), Some(0))
    );
}

#[test]
fn a_pivot_table_drops_the_rows_and_columns_whose_cells_are_all_nan() {
    let data = ds(df!(
        "g" => ["a", "a", "b"],
        "c" => ["x", "x", "y"],
        "v" => [f64::INFINITY, f64::NEG_INFINITY, 1.0]
    )
    .unwrap());
    let table = data.try_pivot_table("v", "g", "c", "mean").unwrap();
    assert_eq!(table.columns(), ["g", "y"]);
    assert_eq!(table.height(), 1);
}

#[test]
fn csv_numbers_padded_with_spaces_are_numbers_and_text_stays_text() {
    let dir = scratch("audit-padded-csv");
    let write = |name: &str, body: &str| {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        read_csv(&path)
    };
    assert_eq!(write("a.csv", "x\n 2 \n1\n").dtypes(), ["i64"]);
    assert_eq!(write("b.csv", "x\n 2.5 \n1\n").dtypes(), ["f64"]);
    assert_eq!(write("c.csv", "x\n a \n1\n").dtypes(), ["str"]);
}

#[test]
fn excel_text_cells_of_numbers_and_booleans_are_typed_as_pandas_reads_them() {
    // Text cells "001", "true" and "x1" (written with openpyxl): pandas reads 1, True and "x1".
    let data = read_excel("tests/fixtures/data/text_cells.xlsx", "");
    assert_eq!(data.dtypes(), ["i64", "bool", "str"]);
    assert_eq!(data.to_list("a"), [1.0, 2.0]);
}

#[test]
fn a_one_column_csv_keeps_its_nulls_for_pandas() {
    let mut data = ds(df!("x" => [Some(1.0), None, Some(2.0)]).unwrap());
    let path = scratch("audit-one-column-null").join("x.csv");
    data.to_csv(&path);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "x\n1.0\n\"\"\n2.0\n"
    );
    assert_eq!(read_csv(path.to_str().unwrap()).height(), 3);
    // Two columns: a blank field is no blank line.
    let mut two = ds(df!("x" => [Some(1.0), None], "y" => [1, 2]).unwrap());
    two.to_csv(&path);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "x,y\n1.0,1\n,2\n");
}

#[test]
fn drop_duplicates_and_merge_keep_their_shape() {
    let none = ds(df!("a" => [1, 2, 3]).unwrap()).get_dummies(&["a"]);
    let _ = none; // (3 columns of dummies; the zero-column table is below)
    let empty = ds(DataFrame::new(3, vec![]).unwrap());
    assert_eq!(empty.drop_duplicates(&[], "first").shape(), (3, 0));
    let odd = ds(df!("\0key0" => [1.0, 2.0, 2.0], "b" => [1, 2, 3]).unwrap());
    let unique = odd.drop_duplicates(&["b", "\0key0"], "first");
    assert_eq!(unique.to_list("\0key0"), [1.0, 2.0, 2.0]);
    let left = ds(df!("k" => [1, 2], "v" => [1, 2]).unwrap());
    let right = ds(df!("k" => [2, 3], "w" => [5, 6]).unwrap());
    assert_eq!(
        left.merge(&right, &["k"], "right").columns(),
        ["k", "v", "w"]
    );
}

#[test]
fn a_renamed_copy_finds_its_own_role_and_a_class_weight_of_an_unseen_class_is_fine() {
    use rusmlai::polars::prelude::{DataType, col, lit};
    let data = ds(df!("x" => (0..60).map(f64::from).collect::<Vec<f64>>(), "y" => (0..60).map(|i| 2.0 * f64::from(i)).collect::<Vec<f64>>()).unwrap())
        .assign(&[("id", (col("x") / lit(2.0)).floor().cast(DataType::Int64))]);
    let copy = data.rename(&[("id", "plain")]);
    let _ = copy.role("plain");
    assert_eq!(data.role("id"), ColumnRole::Identifier);
    // A fold without the rare class c: its weight is no error (scikit-learn: all three folds run).
    let x: Vec<f64> = (0..31).map(f64::from).collect();
    let y: Vec<&str> = (0..31)
        .map(|i| {
            if i == 30 {
                "c"
            } else if i % 2 == 0 {
                "a"
            } else {
                "b"
            }
        })
        .collect();
    let rare = ds(df!("x" => x, "y" => y).unwrap());
    let model = DecisionTreeClassifier::new().class_weight([("a", 1.0), ("b", 2.0), ("c", 3.0)]);
    assert_eq!(
        try_cross_val_score(&model, &rare, "y", 3, "accuracy")
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn a_sparse_or_signed_number_column_reads_as_numbers_as_pandas_does() {
    // pandas: 105 blank rows then 42 is float64, and "+2" beside "1" is int64.
    let dir = scratch("audit-csv-numbers");
    let mut sparse = String::from("k,a\n");
    (0..105).for_each(|_| sparse.push_str("1,\n"));
    sparse.push_str("1,42\n");
    std::fs::write(dir.join("sparse.csv"), sparse).unwrap();
    std::fs::write(dir.join("signed.csv"), "a,k\n+2,1\n1,1\n").unwrap();
    let kind = |file: &str| {
        read_csv(dir.join(file))
            .dataframe()
            .column("a")
            .unwrap()
            .dtype()
            .clone()
    };
    assert!(kind("sparse.csv").is_integer(), "{}", kind("sparse.csv"));
    assert!(kind("signed.csv").is_integer(), "{}", kind("signed.csv"));
    // A text column that only starts with a sign stays text.
    std::fs::write(dir.join("text.csv"), "a,k\n+x,1\n1,1\n").unwrap();
    assert!(kind("text.csv").is_string());
}

#[test]
fn a_duration_the_finer_unit_cannot_hold_is_refused_not_dropped_from_one_side() {
    let ms = DataType::Duration(TimeUnit::Milliseconds);
    let us = DataType::Duration(TimeUnit::Microseconds);
    let truth = Series::new("t".into(), [1i64, 10_000_000_000_000_000, 2])
        .cast(&ms)
        .unwrap();
    let pred = Series::new("p".into(), [1_000i64, 5, 2_000])
        .cast(&us)
        .unwrap();
    assert!(
        try_confusion_matrix(&truth, &pred, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(InvalidOperation(ErrString"#))
    );
    // Units that fit still compare as one label: 1 ms is 1000 µs.
    let truth = Series::new("t".into(), [1i64, 2]).cast(&ms).unwrap();
    let pred = Series::new("p".into(), [1_000i64, 2_000])
        .cast(&us)
        .unwrap();
    assert_eq!(
        confusion_matrix(&truth, &pred, ""),
        vec![vec![1.0, 0.0], vec![0.0, 1.0]]
    );
}

#[test]
fn replace_keeps_true_false_and_numbers_apart_as_pandas_does() {
    let flags = ds(df!("x" => [true, false]).unwrap());
    let out = flags.replace("x", &[(1.into(), 5.into())]);
    assert!(out.dataframe().column("x").unwrap().dtype().is_bool());
    let ones = ds(df!("x" => [1, 0]).unwrap());
    assert_eq!(
        ones.replace("x", &[(true.into(), 5.into())]).to_list("x"),
        [1.0, 0.0]
    );
    // true finds true.
    assert_eq!(
        flags
            .replace("x", &[(true.into(), false.into())])
            .to_list("x"),
        [0.0, 0.0]
    );
}

#[test]
fn spreads_agree_where_the_mean_is_far_past_the_spread() {
    // The sample std of [b, b, b + 1] is 0.57735 (the cached stats), not 1% off.
    let b = 7e14;
    let data = ds(df!("g" => ["a", "a", "a"], "x" => [b, b, b + 1.0]).unwrap());
    let exact = 1.0 / 3f64.sqrt();
    assert!((data.try_numeric_stats("x").unwrap().std - exact).abs() < 1e-12);
    assert!((data.std().to_list("x")[0] - exact).abs() < 1e-12);
    assert!(
        (data.groupby(&["g"], &[("x", "std")]).to_list("x")[0] - exact).abs() < 1e-12,
        "{}",
        data.groupby(&["g"], &[("x", "std")])
    );
    // The smallest floats: 3e-162 squared and halved is 4.5e-324, the smallest float there is.
    let tiny = ds(df!("x" => [0.0, 3e-162]).unwrap());
    assert_eq!(
        tiny.try_numeric_stats("x").unwrap().variance,
        f64::from_bits(1)
    );
    let least = ds(df!("x" => [0.0, f64::from_bits(2)]).unwrap());
    assert!(
        least.try_numeric_stats("x").unwrap().std > 0.0,
        "{:?}",
        least.try_numeric_stats("x").unwrap()
    );
}

#[test]
fn a_correlation_does_not_move_when_a_constant_is_added() {
    let near = ds(df!("a" => [0.0, 2.0], "b" => [0.0, 1.0]).unwrap());
    let far = ds(df!("a" => [1e16, 1e16 + 2.0], "b" => [0.0, 1.0]).unwrap());
    assert_eq!(near.corr().to_list("b")[0], 1.0);
    assert_eq!(far.corr().to_list("b")[0], 1.0);
}

#[test]
fn a_role_read_before_a_rename_does_not_follow_the_old_name() {
    let data = ds(df!("x" => (0..60).map(f64::from).collect::<Vec<f64>>()).unwrap())
        .assign(&[("id", (col("x") / lit(2.0)).floor().cast(DataType::Int64))]);
    assert_eq!(data.role("id"), ColumnRole::Identifier); // read first
    let copy = data.rename(&[("id", "plain")]);
    let fresh = ds(data.dataframe().clone()).rename(&[("id", "plain")]);
    assert_eq!(copy.role("plain"), fresh.role("plain"));
    // A role set by hand goes with the column.
    let mut set = ds(data.dataframe().clone());
    set.set_role("id", ColumnRole::Constant);
    assert_eq!(
        set.rename(&[("id", "plain")]).role("plain"),
        ColumnRole::Constant
    );
}

#[test]
fn one_fractional_prediction_leaves_the_other_rows_exact() {
    // 2^53 + 1 against 2^53 is an error of 1; the fraction in row 3 costs only its own row.
    let big = 1i64 << 53;
    let truth = Series::new("t".into(), [big + 1, -big, 3]);
    let pred = Series::new("p".into(), [big as f64, -(big as f64), 3.5]);
    assert!((mean_absolute_error(&truth, &pred) - (1.0 + 0.0 + 0.5) / 3.0).abs() < 1e-12);
}

#[test]
fn signed_unsigned_ids_and_a_signed_nan_read_as_pandas_reads_them() {
    let dir = scratch("audit-csv-signed");
    std::fs::write(
        dir.join("ids.csv"),
        "a,k\n+18446744073709551615,1\n+18446744073709551614,1\n",
    )
    .unwrap();
    let ids = read_csv(dir.join("ids.csv"));
    let a = ids.dataframe().column("a").unwrap().clone();
    assert_eq!(a.dtype(), &DataType::UInt64);
    assert_eq!(a.u64().unwrap().get(0), Some(u64::MAX));
    assert_eq!(a.u64().unwrap().get(1), Some(u64::MAX - 1));
    // Beside a negative they are text, as pandas keeps them.
    std::fs::write(
        dir.join("mixed.csv"),
        "a,k\n+18446744073709551615,1\n-1,1\n",
    )
    .unwrap();
    assert!(
        read_csv(dir.join("mixed.csv"))
            .dataframe()
            .column("a")
            .unwrap()
            .dtype()
            .is_string()
    );
    // pandas keeps "+nan" beside 1 as text.
    std::fs::write(dir.join("nan.csv"), "a,k\n+nan,1\n1,1\n").unwrap();
    assert!(
        read_csv(dir.join("nan.csv"))
            .dataframe()
            .column("a")
            .unwrap()
            .dtype()
            .is_string()
    );
}

#[test]
fn a_mean_of_big_values_is_finite_where_their_sum_is_not() {
    let data = ds(df!("x" => [Some(1e308), None, Some(1e308)]).unwrap());
    assert_eq!(data.try_numeric_stats("x").unwrap().mean, 1e308);
    let filled = SimpleImputer::new().fit_transform(&data).to_list("x");
    assert_eq!(filled, [1e308, 1e308, 1e308]);
    let both = ds(df!("x" => [1e308, 1e308]).unwrap());
    assert_eq!(
        StandardScaler::new().fit_transform(&both).to_list("x"),
        [0.0, 0.0]
    );
    let spread = ds(df!("x" => [-1e308, 1e308, 1e308]).unwrap());
    let mean = spread.try_numeric_stats("x").unwrap().mean;
    assert!((mean / (1e308 / 3.0) - 1.0).abs() < 1e-12, "{mean}");
}

#[test]
fn a_column_named_like_the_count_column_gets_its_stats() {
    let data = ds(df!("\0count" => ["a", "b", "b"]).unwrap());
    assert_eq!(data.try_categorical_stats("\0count").unwrap().mode, "b");
}

#[test]
fn quantiles_of_infinite_values() {
    // pandas: the median of [inf, inf] is inf.
    let data = ds(df!("x" => [f64::INFINITY, f64::INFINITY]).unwrap());
    assert_eq!(data.try_numeric_stats("x").unwrap().median, f64::INFINITY);
    // The std of [0, 5e-324] is not 0 (pandas: 3.5e-324).
    let tiny = ds(df!("x" => [0.0, f64::from_bits(1)]).unwrap());
    assert!(tiny.try_numeric_stats("x").unwrap().std > 0.0);
}

#[test]
fn a_pivot_table_on_a_duration_index_with_no_level() {
    let frame = df!("lap" => (0..60i64).collect::<Vec<i64>>(), "g" => vec![None::<&str>; 60], "v" => vec![1.0; 60]).unwrap();
    let frame = frame
        .lazy()
        .with_column(col("lap").cast(DataType::Duration(TimeUnit::Microseconds)))
        .collect()
        .unwrap();
    assert_eq!(ds(frame).pivot_table("v", "lap", "g", "mean").height(), 0);
}

#[test]
fn read_csv_with_a_bom_before_a_quoted_header() {
    let dir = scratch("audit-bom-csv");
    std::fs::write(dir.join("bom.csv"), b"\xef\xbb\xbf\"a\n\nb\",c\n1,2\n").unwrap();
    assert_eq!(read_csv(dir.join("bom.csv")).columns(), ["a\n\nb", "c"]);
}

#[test]
fn to_csv_of_a_row_of_spaces_caches_no_stats_of_it() {
    // pandas writes " " unquoted too, and reads the file back with 2 rows.
    let dir = scratch("audit-space-row");
    let mut data = ds(df!("s" => ["a", " ", "b"]).unwrap());
    data.to_csv(dir.join("s.csv"));
    let back = read_csv(dir.join("s.csv"));
    assert_eq!(back.height(), 2);
    assert_eq!(back.try_categorical_stats("s").unwrap().unique_count, 2);
}

#[test]
fn a_renamed_subset_finds_its_role_with_or_without_stats() {
    let data = ds(df!("id" => (0..60i64).collect::<Vec<i64>>(), "x" => (0..60).map(|i| f64::from(i % 7)).collect::<Vec<f64>>()).unwrap());
    let plain: ColumnRole = data.iloc(0..8).rename(&[("id", "plain")]).role("plain");
    let read = data.iloc(0..8);
    read.try_numeric_stats("id").unwrap();
    assert_eq!(plain, read.rename(&[("id", "plain")]).role("plain"));
}

#[test]
fn groupby_and_concat_with_time_and_category_columns() {
    let frame = df!("d" => [1i64, 1, 2], "v" => [1.0, 2.0, 3.0], "s" => ["a", "b", "c"]).unwrap();
    let frame = frame
        .lazy()
        .with_column(col("d").cast(DataType::Duration(TimeUnit::Microseconds)))
        .collect()
        .unwrap();
    let data = ds(frame);
    let grouped = data.groupby(&["d"], &[("d", "first"), ("d", "last")]);
    assert!(matches!(
        grouped.dataframe().column("d_first").unwrap().dtype(),
        DataType::Duration(_)
    ));
    let text = ds(df!("d" => ["x"]).unwrap());
    let both = Dataset::try_concat(&[&data.select(&["d"]), &text]).unwrap();
    assert_eq!(
        both.dataframe().column("d").unwrap().dtype(),
        &DataType::String
    );
    let cut = data.assign(&[(
        "c",
        col("v").cut(vec![1.5], None::<Vec<String>>, false, false),
    )]);
    assert!(
        cut.try_groupby(&["s"], &[("c", "std")])
            .is_err_and(|e| format!("{e:?}").starts_with(r#"ColumnNotNumeric { column: "c""#))
    );
}

#[test]
fn means_medians_and_correlations_at_the_ends_of_float64() {
    let data = ds(
        df!("x" => [0.0, 1e308, 1e308, 1e308, 1e308], "y" => [1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
    );
    let corr = data.corr();
    assert_eq!(corr.to_list("x")[0], 1.0);
    let wide = ds(df!("x" => [-1e308, 1e308], "z" => [1e308, 1e308]).unwrap());
    assert_eq!(wide.median().to_list("x"), [0.0]);
    assert_eq!(wide.mean().to_list("z"), [1e308]);
    assert_eq!(wide.quantile(0.5).to_list("x"), [0.0]);
    let tiny = ds(df!("x" => [0.0, 5e-324, 0.0, 5e-324], "y" => [1.0, 2.0, 1.0, 2.0]).unwrap());
    assert!((tiny.corr().to_list("y")[0] - 1.0).abs() < 1e-12);
}

#[test]
fn a_median_of_minus_inf_and_a_number_is_minus_inf() {
    // pandas 3.1.1: Series([-inf, 0.0]).median() is -inf.
    // Its quartiles are numpy's lerp: q25 NaN, q75 -inf (and [0, inf]: inf, NaN; median inf).
    let data = ds(df!("x" => [f64::NEG_INFINITY, 0.0]).unwrap());
    let stats = data.try_numeric_stats("x").unwrap();
    assert_eq!(
        (stats.median, stats.quantile_75),
        (f64::NEG_INFINITY, f64::NEG_INFINITY)
    );
    assert!(stats.quantile_25.is_nan());
    let up = ds(df!("x" => [0.0, f64::INFINITY]).unwrap());
    let stats = up.try_numeric_stats("x").unwrap();
    assert_eq!(
        (stats.median, stats.quantile_25),
        (f64::INFINITY, f64::INFINITY)
    );
    assert!(stats.quantile_75.is_nan());
    // A regplot of a constant y of 1e200 still draws its flat line.
    let flat = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [1e200; 3]).unwrap())
        .regplot("x", "y", "")
        .svg();
    assert!(flat.contains("stroke-width=\"2.5\""), "no fit line");
}

#[test]
fn read_csv_of_a_repeated_header_and_no_rows() {
    // pandas: 0 rows of ['a', 'a.1', 'a_duplicated_0'].
    let dir = scratch("audit-header-only");
    std::fs::write(dir.join("h.csv"), "a,a,a_duplicated_0\n").unwrap();
    let data = read_csv(dir.join("h.csv"));
    assert_eq!(
        (data.height(), data.columns()),
        (
            0,
            vec!["a".to_string(), "a.1".into(), "a_duplicated_0".into()]
        )
    );
}

#[test]
fn read_csv_of_lone_cr_line_ends_and_text_after_a_closing_quote() {
    // pandas: (2, 2) for each, a \r inside quotes kept, `"a"b"c` as `ab"c`.
    let dir = scratch("audit-cr-csv");
    let read = |name: &str, text: &[u8]| {
        std::fs::write(dir.join(name), text).unwrap();
        read_csv(dir.join(name))
    };
    let cr = read("cr.csv", b"a,b\r1,2\r\r3,4\r");
    assert_eq!(
        (cr.columns(), cr.to_list("a")),
        (vec!["a".to_string(), "b".into()], vec![1.0, 3.0])
    );
    let inside = read("inside.csv", b"a,b\r\"x\ry\",1\r");
    assert_eq!(
        inside
            .dataframe()
            .column("a")
            .unwrap()
            .str()
            .unwrap()
            .get(0),
        Some("x\ry")
    );
    let after = read(
        "after.csv",
        b"h,k\r\n\"a\"b,1\r\n\"c\"\"d\",2\r\n\"d\"e\"f,3\r\n",
    );
    let h: Vec<Option<&str>> = after
        .dataframe()
        .column("h")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(h, [Some("ab"), Some("c\"d"), Some("de\"f")]);
    // The reads again without a header: a name that meets Polars' own, and no rows.
    let repeated = read("repeated.csv", b"a,a,a_duplicated_0\r1,2,3\r");
    assert_eq!((repeated.columns().len(), repeated.height()), (3, 1));
    let empty = read("empty.csv", b"a,a,a_duplicated_0\r");
    assert_eq!((empty.columns().len(), empty.height()), (3, 0));
    let big = read("big.csv", b"a,b\r18446744073709551615,1\r");
    assert_eq!((big.columns().len(), big.height()), (2, 1));
}

#[test]
fn a_quote_after_leading_spaces_is_text() {
    // pandas: [' "x', '2'] and [' "x y"'].
    let dir = scratch("audit-space-quote");
    std::fs::write(dir.join("a.csv"), b"h,k\n \"x,1\n\n2,3\n").unwrap();
    let a = read_csv(dir.join("a.csv"));
    let h: Vec<Option<&str>> = a
        .dataframe()
        .column("h")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(h, [Some(" \"x"), Some("2")]);
    std::fs::write(dir.join("b.csv"), b"h,k\n \"x y\",1\n").unwrap();
    let b = read_csv(dir.join("b.csv"));
    assert_eq!(
        b.dataframe().column("h").unwrap().str().unwrap().get(0),
        Some(" \"x y\"")
    );
}

#[test]
fn a_blank_line_after_a_byte_order_mark_is_skipped() {
    // pandas: columns ['a', 'b'], [[1, 2]].
    let dir = scratch("audit-bom-blank");
    std::fs::write(dir.join("a.csv"), b"\xef\xbb\xbf\na,b\n1,2\n").unwrap();
    let a = read_csv(dir.join("a.csv"));
    assert_eq!(
        (a.columns(), a.to_list("b")),
        (vec!["a".to_string(), "b".to_string()], vec![2.0])
    );
}

#[test]
fn the_mean_of_pairwise_sums_that_cancel_overflows_to_its_share() {
    let x: Vec<f64> = std::iter::repeat_n(1e308, 128)
        .chain(std::iter::repeat_n(-1e308, 128))
        .collect();
    assert_eq!(ds(df!("x" => x).unwrap()).mean().to_list("x"), [0.0]);
}

#[test]
fn to_csv_of_a_blank_lone_header_keeps_no_stats() {
    // pandas reads the file back as column "1", row [2]: the blank header is skipped.
    let dir = scratch("audit-blank-header");
    let path = dir.join("a.csv");
    ds(df!("   " => [1i64, 2]).unwrap()).to_csv(&path);
    let back = read_csv(&path);
    assert_eq!((back.columns(), back.height()), (vec!["1".to_string()], 1));
    let stats = back.try_numeric_stats("1").unwrap();
    assert_eq!((stats.min, stats.max), (2.0, 2.0));
}

#[test]
fn to_csv_of_rows_without_columns_keeps_the_old_file() {
    // Before: success, and the old CSV became one blank line.
    let path = scratch("audit-no-columns").join("a.csv");
    ds(df!("x" => [1i64, 2]).unwrap()).to_csv(&path);
    let mut empty = ds(DataFrame::empty_with_height(3));
    assert!(matches!(
        empty.try_to_csv(&path),
        Err(DatasetError::Write { .. })
    ));
    assert_eq!(read_csv(&path).to_list("x"), [1.0, 2.0]);
}

#[test]
fn a_time_key_of_many_rows_groups_and_small_integers_read_from_parquet() {
    // Without Polars' temporal dtype features its group_by on a duration key of 40 rows or
    // more hit `unreachable!()`; without dtype-i8 / dtype-i16 an Int8 Parquet column failed.
    let micros = Series::new(
        "lap".into(),
        (0..60)
            .map(|i| i64::from(i % 3) * 1_000_000)
            .collect::<Vec<_>>(),
    )
    .cast(&DataType::Duration(TimeUnit::Microseconds))
    .unwrap();
    let v = Column::new("v".into(), (0..60).map(f64::from).collect::<Vec<_>>());
    let data = ds(DataFrame::new(60, vec![micros.into(), v]).unwrap());
    assert!(data.bar("lap", "v", "", "mean").svg().contains("<svg"));
    assert!(
        data.heatmap("lap", "lap", "v", "mean")
            .svg()
            .contains("<svg")
    );
    let path = scratch("audit-small-ints").join("a.parquet");
    let mut frame = df!("a" => [1i8, -2, 3], "b" => [300i16, -4, 5]).unwrap();
    ParquetWriter::new(std::fs::File::create(&path).unwrap())
        .finish(&mut frame)
        .unwrap();
    let small = read_parquet(&path);
    assert_eq!(small.to_list("b"), [300.0, -4.0, 5.0]);
    let mut model = LinearRegression::new();
    model.fit(&small, "b");
    // A decimal column (pyarrow writes them) panicked inside Polars; it reads as float64.
    let price = Series::new("p".into(), [1.25, 2.5, 3.75])
        .cast(&DataType::Decimal(10, 2))
        .unwrap();
    let mut frame = DataFrame::new(3, vec![price.into()]).unwrap();
    ParquetWriter::new(std::fs::File::create(&path).unwrap())
        .finish(&mut frame)
        .unwrap();
    assert_eq!(read_parquet(&path).to_list("p"), [1.25, 2.5, 3.75]);
}

#[test]
fn a_time_zone_datetime_writes_its_utc_instant() {
    // Polars formats a zone's local time only with its zone database: the instant, marked
    // +00:00, which pandas reads back as the same times.
    let zone = TimeZone::opt_try_new(Some("Asia/Kolkata")).unwrap();
    let utc = Int64Chunked::from_vec("t".into(), vec![0, 3_600_000_000])
        .into_datetime(TimeUnit::Microseconds, zone)
        .into_series();
    assert!(
        matches!(utc.dtype(), DataType::Datetime(_, Some(_))),
        "{}",
        utc.dtype()
    );
    let mut data =
        ds(DataFrame::new(2, vec![utc.into(), Column::new("v".into(), [1.0, 2.0])]).unwrap());
    let path = scratch("audit-time-zone").join("a.csv");
    data.to_csv(&path);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("1970-01-01 01:00:00.000000+00:00"), "{text}");
    assert!(data.bar("t", "v", "", "mean").svg().contains("<svg"));
}

#[test]
fn changing_a_pre_epoch_source_invalidates_its_stats() {
    use std::{
        fs::{File, FileTimes},
        time::{Duration, UNIX_EPOCH},
    };
    let folder = std::env::temp_dir().join(format!("rusmlai-scoped-review-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("test.csv");
    let write = |text: &str, age| {
        std::fs::write(&path, text).unwrap();
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(FileTimes::new().set_modified(UNIX_EPOCH - Duration::from_secs(age)))
            .unwrap();
    };
    write("x\n1\n3\n", 90);
    assert_eq!(read_csv(&path).try_numeric_stats("x").unwrap().mean, 2.0);
    write("x\n5\n7\n", 60);
    let second = read_csv(&path);
    assert_eq!(second.to_list("x"), [5.0, 7.0]);
    let mean = second.try_numeric_stats("x").unwrap().mean;
    std::fs::remove_dir_all(folder).unwrap();
    assert_eq!(mean, 6.0);
}

#[test]
fn renaming_keeps_a_manually_chosen_role_that_matches_detection() {
    let mut data = ds(df!("amount" => [10i64, 20, 30, 40]).unwrap());
    assert_eq!(data.role("amount"), ColumnRole::Feature);
    let auto = data.rename(&[("amount", "amount_id")]);
    assert_eq!(auto.role("amount_id"), ColumnRole::Identifier);
    data.set_role("amount", ColumnRole::Feature);
    assert_eq!(
        data.rename(&[("amount", "amount_id")]).role("amount_id"),
        ColumnRole::Feature
    );
}

#[test]
fn information_gain_keeps_a_two_level_subnormal_feature() {
    let gain = |hi: f64| {
        let data =
            ds(df!("x" => [0.0, hi, 0.0, hi], "label" => [false, true, false, true]).unwrap());
        data.information_gain("label")[0].1
    };
    assert!((gain(1.0) - 2.0f64.ln()).abs() < 1e-12);
    assert!(
        (gain(f64::from_bits(1)) - gain(1.0)).abs() < 1e-12,
        "gain={}",
        gain(f64::from_bits(1))
    );
}
