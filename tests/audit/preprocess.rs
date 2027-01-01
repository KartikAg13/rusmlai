//! Audit checks: preprocess.

use super::*;

#[test]
fn simple_imputer_fills_nan_in_a_column_that_was_whole_in_fit() {
    // scikit-learn imputes np.nan in transform although the fit column held integers.
    let mut imputer = SimpleImputer::new();
    imputer.fit(&ds(df!("a" => [1i64, 3]).unwrap()));
    let out = imputer.transform(&ds(df!("a" => [f64::NAN, 5.0]).unwrap()));
    assert_eq!(out.to_list("a"), [2.0, 5.0]);
}

#[test]
fn label_encoder_keeps_nan_missing_and_refuses_no_rows() {
    let mut encoder = LabelEncoder::new();
    encoder.fit(&ds(df!("y" => [1.0, 2.0]).unwrap()));
    let out = encoder.transform(&ds(df!("y" => [f64::NAN, 2.0]).unwrap()));
    assert_eq!(out.dataframe().column("y").unwrap().null_count(), 1);
    let empty = ds(df!("y" => Vec::<f64>::new()).unwrap());
    assert!(
        LabelEncoder::new()
            .try_fit(&empty)
            .unwrap_err()
            .to_string()
            .contains("no rows")
    );
}

#[test]
fn kmeans_bins_need_a_row_per_bin() {
    // scikit-learn: "n_samples=2 should be >= n_clusters=3".
    let bins = |rows: Vec<f64>| {
        KBinsDiscretizer::new()
            .n_bins(3)
            .strategy("kmeans")
            .encode("ordinal")
            .try_fit(&ds(df!("x" => rows).unwrap()))
            .map(|_| ())
    };
    assert!(
        bins(vec![0.0, 1.0])
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "n_bins""#))
    );
    assert!(bins(vec![0.0, 1.0, 2.0]).is_ok());
    assert!(bins(vec![5.0, 5.0]).is_ok()); // constant: one bin, no k-means
}

#[test]
fn number_transformers_refuse_text_infinity_and_the_imputer_nan() {
    let text = ds(df!("x" => ["1", "inf", "2"]).unwrap());
    assert!(
        KBinsDiscretizer::new().n_bins(2).try_fit(&text).is_err_and(
            |e| format!("{e:?}").starts_with(r#"Infinite { transformer: "KBinsDiscretizer""#)
        )
    );
    // An encoder's "inf" is a category.
    assert!(OneHotEncoder::new().try_fit(&text).is_ok());
    let mut imputer = SimpleImputer::new().missing_values(-1.0);
    imputer.fit(&ds(df!("x" => [1.0, -1.0, 2.0]).unwrap()));
    assert!(
        imputer
            .try_transform(&ds(df!("x" => [1.0, f64::NAN]).unwrap()))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Nan { transformer: "SimpleImputer""#))
    );
    let mut labels = LabelEncoder::new();
    assert!(
        labels
            .try_fit(&ds(df!("y" => [1.0, f64::INFINITY]).unwrap()))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Infinite { transformer: "LabelEncoder""#)
            )
    );
    assert!(labels.classes_.is_empty());
}

#[test]
fn a_pipeline_may_select_a_constant_column_in_cross_validation() {
    let data = ds(df!("c" => [1.0; 6], "x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap());
    let prep = ColumnTransformer::new().add("all", &["c", "x"], steps![StandardScaler::new()]);
    let pipe = Pipeline::new(prep, LinearRegression::new());
    assert!(try_cross_val_score(&pipe, &data, "y", 2, "r2").is_ok());
}

#[test]
fn h100_a_near_constant_column_scales_as_scikit_learn() {
    // scikit-learn 1.9.1: StandardScaler().fit([[b], [b], [b + 1]]).scale_ == [1.0].
    let b: f64 = 707_700_000_000_000.0;
    let mut scaler = StandardScaler::new();
    scaler.fit(&ds(df!("x" => [b, b, b + 1.0]).unwrap()));
    assert_eq!(scaler.scale_["x"], 1.0);
}

#[test]
fn one_hot_finds_a_u64_category_past_i64() {
    // scikit-learn: OneHotEncoder(sparse_output=False).fit_transform(np.array([[1], [2**64 - 1]], dtype=np.uint64)) == [[1, 0], [0, 1]].
    let data = ds(df!("c" => [1u64, u64::MAX]).unwrap());
    for unknown in ["error", "ignore"] {
        let out = OneHotEncoder::new()
            .handle_unknown(unknown)
            .fit_transform(&data);
        assert_eq!(out.columns(), ["c_1", "c_18446744073709551615"]);
        assert_eq!(out.to_list("c_1"), [1.0, 0.0], "{unknown}");
        assert_eq!(
            out.to_list("c_18446744073709551615"),
            [0.0, 1.0],
            "{unknown}"
        );
    }
}

#[test]
fn a_binary_target_encoder_takes_fractional_labels_as_classes() {
    // scikit-learn: TargetEncoder(target_type="binary", smooth=0.0).fit([["a"], ["b"], ["a"], ["b"]],
    // [0.1, 0.2, 0.1, 0.2]).encodings_ == [[0.0, 1.0]], classes_ == [0.1, 0.2].
    let data = ds(df!("c" => ["a", "b", "a", "b"], "y" => [0.1, 0.2, 0.1, 0.2]).unwrap());
    let mut encoder = TargetEncoder::new().target_type("binary").smooth(0.0);
    encoder.fit(&data, "y");
    assert_eq!(encoder.encodings_["c"], [vec![0.0, 1.0]]);
    assert_eq!(encoder.classes_, ["0.1", "0.2"]);
}

#[test]
fn a_target_encoder_step_keeps_a_feature_named_like_its_target() {
    let fit = |name: &str| {
        let c: Vec<&str> = (0..30).map(|i| ["a", "b", "c"][i % 3]).collect();
        let y: Vec<f64> = (0..30)
            .map(|i| f64::from(i % 3 * 10 + i % 4) + 0.5)
            .collect(); // continuous
        let data = ds(df!(name => c, "y" => y).unwrap());
        let prep = ColumnTransformer::new().add("te", &[name], steps![TargetEncoder::new()]);
        let mut pipe = Pipeline::new(prep, LinearRegression::new());
        pipe.fit(&data, "y");
        pipe.predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<f64>>()
    };
    assert_eq!(fit("__rusmlai_target__"), fit("f"));
}

#[test]
fn one_hot_refuses_two_columns_of_one_name() {
    // scikit-learn keeps both 'a_b_c' columns; a Polars frame can't hold two of one name.
    let data = ds(df!("a" => ["b_c", "x"], "a_b" => ["y", "c"]).unwrap());
    let mut encoder = OneHotEncoder::new();
    encoder.try_fit(&data).unwrap();
    let error = encoder.try_transform(&data).unwrap_err().to_string();
    assert!(error.contains("'a_b_c' comes out twice"), "{error}");
}

#[test]
fn ordinal_refuses_an_unknown_value_that_is_a_category_code() {
    // scikit-learn: "The used value for unknown_value 1 is one of the values already used for encoding the seen categories."
    let data = ds(df!("c" => ["a", "b", "c"]).unwrap());
    let mut encoder = OrdinalEncoder::new()
        .handle_unknown("use_encoded_value")
        .unknown_value(1.0);
    assert!(encoder.try_fit(&data).is_err_and(|e| {
        format!("{e:?}").starts_with(r#"InvalidOption { option: "unknown_value""#)
    }));
    let mut encoder = OrdinalEncoder::new()
        .handle_unknown("use_encoded_value")
        .unknown_value(-1.0);
    assert!(encoder.try_fit(&data).is_ok());
}

#[test]
fn a_column_transformer_refuses_two_outputs_of_one_name() {
    // "a" + "x" and a passed-through column "a__x" both come out as "a__x".
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "a__x" => [4.0, 5.0, 6.0]).unwrap());
    let mut ct = ColumnTransformer::new()
        .add("a", &["x"], steps![StandardScaler::new()])
        .remainder("passthrough");
    assert!(
        ct.try_fit(&data)
            .and_then(|_| ct.try_transform(&data))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "add""#))
    );
}

#[test]
fn a_column_transformer_runs_its_imputers_nan_check() {
    let fit = ds(df!("x" => [1.0, -1.0, 3.0]).unwrap());
    let nan = ds(df!("x" => [1.0, f64::NAN, 3.0]).unwrap());
    let mut ct = ColumnTransformer::new().add(
        "i",
        &["x"],
        steps![SimpleImputer::new().missing_values(-1.0)],
    );
    ct.try_fit(&fit).unwrap();
    assert!(
        ct.try_transform(&nan)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Nan { transformer: "SimpleImputer""#))
    );
}

#[test]
fn an_imputer_keeps_a_true_false_column_true_false() {
    let data = ds(df!("b" => [Some(true), None, Some(false)]).unwrap());
    let out = SimpleImputer::new()
        .strategy("constant")
        .fit_transform(&data);
    let column = out.dataframe().column("b").unwrap();
    assert_eq!(column.dtype(), &DataType::Boolean);
    assert_eq!(column.bool().unwrap().get(1), Some(false));
}

#[test]
fn an_imputer_reloads_a_u64_fill_exactly() {
    let data = ds(df!("n" => [Some(u64::MAX), Some(u64::MAX), None]).unwrap());
    let mut imputer = SimpleImputer::new().strategy("most_frequent");
    imputer.fit(&data);
    let back: SimpleImputer =
        serde_json::from_value(serde_json::to_value(&imputer).unwrap()).unwrap();
    let out = back.transform(&data);
    let column = out.dataframe().column("n").unwrap();
    assert_eq!(column.dtype(), &DataType::UInt64);
    assert_eq!(column.u64().unwrap().get(2), Some(u64::MAX));
}

#[test]
fn an_imputer_after_a_scaler_still_refuses_nan() {
    // scikit-learn: make_pipeline(StandardScaler(), SimpleImputer(missing_values=-999)) fit
    // on [0, 2], then transform([nan]): "Input X contains NaN."
    let steps = steps![
        StandardScaler::new(),
        SimpleImputer::new().missing_values(-999.0)
    ];
    let mut prep = ColumnTransformer::new().add("x", &["x"], steps);
    prep.fit(&ds(df!("x" => [0.0, 2.0]).unwrap()));
    assert!(
        prep.try_transform(&ds(df!("x" => [f64::NAN]).unwrap()))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Nan { transformer: "SimpleImputer""#))
    );
    assert!(prep.try_transform(&ds(df!("x" => [1.0]).unwrap())).is_ok());
}

#[test]
fn a_pipeline_refuses_a_target_named_like_a_preprocessing_output() {
    // "num" on x makes num__x: adding the target back would replace that feature.
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let z: Vec<f64> = (0..20).map(|i| f64::from((i * 7) % 5)).collect();
    let data = ds(df!("x" => x.clone(), "z" => z, "num__x" => x).unwrap());
    let prep = ColumnTransformer::new()
        .add("num", &["x"], steps![StandardScaler::new()])
        .add("z", &["z"], steps![StandardScaler::new()]);
    let error = Pipeline::new(prep, LinearRegression::new())
        .try_fit(&data, "num__x")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("num__x") && error.contains("rename"),
        "{error}"
    );
}

#[test]
fn scalers_refuse_text_that_is_no_number() {
    // scikit-learn: "could not convert string to float: 'bad'".
    let text = ds(df!("x" => ["bad"]).unwrap());
    let mut scaler = StandardScaler::new();
    scaler.fit(&ds(df!("x" => [1.0, 2.0]).unwrap()));
    let error = scaler.try_transform(&text).unwrap_err().to_string();
    assert!(
        error.contains("not numeric") && error.contains("no number"),
        "{error}"
    );
    assert!(
        scaler
            .try_transform(&ds(df!("x" => ["1.5"]).unwrap()))
            .is_ok()
    );
    let mut prep = ColumnTransformer::new().add("x", &["x"], steps![MinMaxScaler::new()]);
    prep.fit(&ds(df!("x" => [1.0, 2.0]).unwrap()));
    assert!(
        prep.try_transform(&text).is_err_and(
            |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "x""#)
        )
    );
}

#[test]
fn a_scaler_fits_on_text_of_numbers_as_it_transforms_it() {
    // scikit-learn: mean_ [2.], transform [-1.2247, 0, 1.2247].
    let text = ds(df!("x" => ["1.0", "2.0", "3.0"]).unwrap());
    let mut scaler = StandardScaler::new();
    scaler.fit(&text);
    assert_eq!(scaler.mean_["x"], 2.0);
    let mut numbers = StandardScaler::new();
    numbers.fit(&ds(df!("x" => [1.0, 2.0, 3.0]).unwrap()));
    assert_eq!(
        scaler.transform(&text).to_list("x"),
        numbers.transform(&text).to_list("x")
    );
}

#[test]
fn an_imputer_fit_on_text_fills_nan_that_comes_as_numbers() {
    // scikit-learn fills it: the column is float in transform.
    let mut imputer = SimpleImputer::new().strategy("constant").fill_value(0);
    imputer.fit(&ds(df!("x" => ["1", "2"]).unwrap()));
    let out: Dataset = imputer.transform(&ds(df!("x" => [f64::NAN, 2.0]).unwrap()));
    assert_eq!(out.to_list("x"), [0.0, 2.0]);
    // Text of words stays text: its "nan" is a word (scikit-learn: NaN only, compared as X != X).
    let mut words = SimpleImputer::new().strategy("most_frequent");
    words.fit(&ds(df!("x" => ["a", "a", "nan"]).unwrap()));
    let out: Dataset = words.transform(&ds(df!("x" => ["nan", "b"]).unwrap()));
    assert_eq!(
        out.dataframe().column("x").unwrap().str().unwrap().get(0),
        Some("nan")
    );
}

#[test]
fn kmeans_bins_match_scikit_learn_on_a_tie() {
    // KBinsDiscretizer(n_bins=3, strategy="kmeans").fit([[2], [1], [9], [0], [3]]).bin_edges_
    let data = ds(df!("x" => [2.0, 1.0, 9.0, 0.0, 3.0]).unwrap());
    let mut bins = KBinsDiscretizer::new()
        .n_bins(3)
        .strategy("kmeans")
        .encode("ordinal");
    bins.fit(&data);
    assert_eq!(bins.bin_edges_["x"], [0.0, 2.0, 6.0, 9.0]);
}

#[test]
fn a_column_transformer_refit_that_fails_changes_nothing() {
    let first = ds(df!("a" => [0.0, 2.0], "b" => [1.0, 3.0]).unwrap());
    let mut prep = ColumnTransformer::new()
        .add("one", &["a"], rusmlai::steps![StandardScaler::new()])
        .add("two", &["b"], rusmlai::steps![StandardScaler::new()]);
    prep.fit(&first);
    let before: Vec<f64> = prep.transform(&first).to_list("one__a");
    assert_eq!(before, [-1.0, 1.0]);
    // The second add refuses text: the first must not keep its new scale.
    assert!(
        prep.try_fit(&ds(df!("a" => [10.0, 12.0], "b" => ["x", "y"]).unwrap()))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "b""#)
            )
    );
    assert_eq!(prep.transform(&first).to_list("one__a"), before);
}

#[test]
fn an_imputer_refit_that_fails_changes_nothing() {
    let good = ds(df!("a" => [0.0, 2.0], "b" => [1.0, 3.0]).unwrap());
    let mut imputer = SimpleImputer::new();
    imputer.fit(&good);
    let before: Vec<f64> = imputer.transform(&good).to_list("b");
    // "mean" refuses text in b, after it learned a: the old fit stays whole.
    assert!(
        imputer
            .try_fit(&ds(df!("a" => [10.0, 12.0], "b" => ["x", "y"]).unwrap()))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "b""#)
            )
    );
    assert_eq!(imputer.transform(&good).to_list("b"), before);
}

#[test]
fn a_pipeline_of_a_pipeline_trains_in_folds_on_the_columns_it_picks() {
    // The outer pipeline left out the constant column c before the inner one, which reads it.
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let data = ds(df!("x" => x, "c" => [1.0; 20], "y" => y).unwrap());
    let inner = Pipeline::new(
        ColumnTransformer::new().add("s", &["x", "c"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let outer = Pipeline::new(
        ColumnTransformer::new()
            .add("p", &["x", "c"], steps![SimpleImputer::new()])
            .verbose_feature_names_out(false),
        inner,
    );
    let mut fitted = outer.clone();
    fitted.fit(&data, "y");
    assert!(try_cross_val_score(&outer, &data, "y", 2, "r2").is_ok());
}

#[test]
fn a_pipeline_inside_a_pipeline_saves_both_preprocessings() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13) * 100.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.02 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let inner = Pipeline::new(
        ColumnTransformer::new()
            .add("s", &["x"], steps![StandardScaler::new()])
            .verbose_feature_names_out(false),
        Ridge::new(),
    );
    let mut outer = Pipeline::new(
        ColumnTransformer::new()
            .add("m", &["x"], steps![MinMaxScaler::new()])
            .verbose_feature_names_out(false),
        inner,
    );
    outer.fit(&data, "y");
    let path = scratch("nested-pipeline").join("model.rusmlai");
    outer.save(&path);
    let back = Pipeline::<Pipeline<Ridge>>::load(&path);
    assert_eq!(back.predict(&data), outer.predict(&data));
}

#[test]
fn an_empty_add_reads_the_outputs_no_later_add_took() {
    // imp → ohe reads imp's city → sc(&[]) read imp's text city too, and refused it.
    let data = ds(
        df!("city" => [Some("a"), None, Some("b"), Some("a")], "y" => [1.0, 2.0, 3.0, 4.0])
            .unwrap(),
    );
    let mut ct = ColumnTransformer::new()
        .add(
            "imp",
            &["city"],
            steps![SimpleImputer::new().strategy("most_frequent")],
        )
        .add("ohe", &["imp__city"], steps![OneHotEncoder::new()])
        .add("sc", &[], steps![StandardScaler::new()]);
    let out: Dataset = ct.fit_transform(&data.select(&["city"]));
    assert_eq!(
        out.columns(),
        ["sc__ohe__imp__city_a", "sc__ohe__imp__city_b"]
    );
}

#[test]
fn a_binner_or_encoder_refit_that_fails_changes_nothing() {
    let good = ds(
        df!("a" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b" => [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]).unwrap(),
    );
    let bad = ds(
        df!("a" => [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "b" => ["x", "y", "z", "x", "y", "z"])
            .unwrap(),
    );
    let mut bins = KBinsDiscretizer::new().n_bins(2);
    bins.fit(&good);
    let before: String = bins.transform(&good).to_string();
    assert!(
        bins.try_fit(&bad).is_err_and(
            |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "b""#)
        )
    );
    assert_eq!(bins.transform(&good).to_string(), before);
    let mut quantiles = QuantileTransformer::new().n_quantiles(6);
    quantiles.fit(&good);
    let before: String = quantiles.transform(&good).to_string();
    assert!(
        quantiles.try_fit(&bad).is_err_and(
            |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "b""#)
        )
    );
    assert_eq!(quantiles.transform(&good).to_string(), before);
    // The encoder: column a learns its rare category, then b has one the list doesn't.
    let good = ds(df!("a" => ["x", "x", "x", "y"], "b" => ["p", "q", "p", "q"]).unwrap());
    let bad = ds(df!("a" => ["x", "y", "y", "y"], "b" => ["p", "r", "p", "q"]).unwrap());
    let mut encoder = OneHotEncoder::new()
        .categories(&[&["x", "y"], &["p", "q"]])
        .min_frequency(2.0);
    encoder.fit(&good);
    let before: String = encoder.transform(&good).to_string();
    assert!(encoder.try_fit(&bad).is_err_and(|e| {
        format!("{e:?}").starts_with(r#"UnknownCategory { transformer: "OneHotEncoder""#)
    }));
    assert_eq!(encoder.transform(&good).to_string(), before);
}

#[test]
fn a_robust_scaler_refuses_a_unit_variance_of_the_whole_range() {
    // The normal quantiles of 0 % and 100 % are ±inf: scale 0, and inf and NaN out.
    let data = ds(df!("x" => [1.0, 2.0, 3.0]).unwrap());
    assert!(
        RobustScaler::new()
            .quantile_range(0.0, 100.0)
            .unit_variance(true)
            .try_fit(&data)
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidOption { option: "quantile_range""#)
            )
    );
    // A range near the ends is fine.
    let mut scaler = RobustScaler::new()
        .quantile_range(1.0, 99.0)
        .unit_variance(true);
    scaler.fit(&data);
    assert!(
        scaler
            .transform(&data)
            .to_list("x")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn a_scaler_keeps_the_scale_of_values_near_the_float_limit() {
    // The sample variance of ±1e154 is 2e308, past f64::MAX: scale_ was 1 (scikit-learn: 1e154).
    let data = ds(df!("x" => [-1e154, 1e154]).unwrap());
    let mut scaler = StandardScaler::new();
    scaler.fit(&data);
    let out: Vec<f64> = scaler.transform(&data).to_list("x");
    assert!(
        out.iter()
            .zip([-1.0, 1.0])
            .all(|(g, w)| (g - w).abs() < 1e-12),
        "{out:?}"
    );
    // max − min of ±1e308 is inf: every value came out 0.
    let data = ds(df!("x" => [-1e308, 0.0, 1e308]).unwrap());
    let mut scaler = MinMaxScaler::new();
    scaler.fit(&data);
    let out: Vec<f64> = scaler.transform(&data).to_list("x");
    assert!(
        out.iter()
            .zip([0.0, 0.5, 1.0])
            .all(|(g, w)| (g - w).abs() < 1e-12),
        "{out:?}"
    );
}

#[test]
fn an_add_of_no_columns_with_nothing_left_to_read_says_so() {
    // scikit-learn's SimpleImputer drops an all-missing column: the add made no column, so the
    // next add's "the rest" is empty.
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "n" => [None::<f64>, None, None]).unwrap());
    let mut prep = ColumnTransformer::new()
        .add("a", &["n"], steps![SimpleImputer::new()])
        .add("b", &[], steps![StandardScaler::new()]);
    let error = prep.try_fit(&data).unwrap_err().to_string();
    assert!(
        error.contains("earlier outputs that no add took"),
        "{error}"
    );
}

#[test]
fn a_target_encoder_transforms_a_duration_column_it_fitted() {
    let laps = Series::new(
        "lap".into(),
        (0..20)
            .map(|i| [90_000_000i64, 120_000_000][i % 2])
            .collect::<Vec<_>>(),
    )
    .cast(&DataType::Duration(TimeUnit::Microseconds))
    .unwrap();
    let v: Vec<f64> = (0..20).map(f64::from).collect();
    let data = ds(DataFrame::new(20, vec![laps.into(), Column::new("v".into(), v)]).unwrap());
    let y = data
        .dataframe()
        .column("v")
        .unwrap()
        .as_materialized_series()
        .clone();
    let mut encoder = TargetEncoder::new().target_type("continuous");
    encoder
        .try_fit_with_target(&data.select(&["lap"]), &y)
        .unwrap();
    assert_eq!(
        encoder
            .try_transform(&data.select(&["lap"]))
            .unwrap()
            .height(),
        20
    );
}

#[test]
fn an_imputer_keeps_its_fill_types_through_serde() {
    let data = ds(df!(
        "f" => [Some(1.5f32), None, Some(2.5)],
        "i" => [Some(1i32), None, Some(1)],
        "t" => [None::<&str>, None, None]
    )
    .unwrap());
    let mut imputer = SimpleImputer::new()
        .strategy("most_frequent")
        .keep_empty_features(true);
    imputer.fit(&data);
    let back: SimpleImputer =
        serde_json::from_str(&serde_json::to_string(&imputer).unwrap()).unwrap();
    let (a, b) = (imputer.transform(&data), back.transform(&data));
    for name in ["f", "i", "t"] {
        assert_eq!(
            a.dataframe().column(name).unwrap().dtype(),
            b.dataframe().column(name).unwrap().dtype(),
            "{name}"
        );
    }
}

#[test]
fn encoders_and_transformers_refuse_what_scikit_learn_refuses() {
    let data = ds(df!("a" => [Some("x"), Some("y"), None]).unwrap());
    assert!(
        OrdinalEncoder::new()
            .encoded_missing_value(0.0)
            .try_fit(&data)
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"InvalidOption { option: "encoded_missing_value""#))
    );
    assert!(
        OrdinalEncoder::new()
            .handle_unknown("use_encoded_value")
            .unknown_value(f64::INFINITY)
            .try_fit(&data)
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidOption { option: "unknown_value""#)
            )
    );
    let num = ds(df!("x" => [1.0, 2.0, 3.0]).unwrap());
    let mut ct = ColumnTransformer::new().add("s", &["x", "x"], steps![StandardScaler::new()]);
    assert!(
        ct.try_fit_transform(&num)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "add""#))
    );
    let all_null = ds(df!("a" => [None::<bool>, None]).unwrap());
    assert!(
        SimpleImputer::new()
            .strategy("mean")
            .keep_empty_features(true)
            .try_fit(&all_null)
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "a""#)
            )
    );
}

#[test]
fn a_one_hot_encoder_with_one_category_still_refuses_an_unknown_one() {
    let fit = ds(df!("a" => ["known", "known"]).unwrap());
    let new = ds(df!("a" => ["unknown"]).unwrap());
    let mut encoder = OneHotEncoder::new().drop("first");
    encoder.fit(&fit);
    assert!(
        encoder
            .try_transform(&new)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"UnknownAtTransform { column: "a""#))
    );
    assert!(encoder.try_transform(&fit).is_ok());
}

#[test]
fn a_target_encoder_with_huge_smoothing_blends_without_overflow() {
    let c: Vec<&str> = (0..20).map(|i| ["a", "b"][i % 2]).collect();
    let y: Vec<f64> = (0..20)
        .map(|i| if (i / 2) % 2 == 0 { 10.0 } else { 20.0 })
        .collect();
    let data = ds(df!("c" => c, "y" => y).unwrap());
    let y = data
        .dataframe()
        .column("y")
        .unwrap()
        .as_materialized_series()
        .clone();
    let mut encoder = TargetEncoder::new().target_type("continuous").smooth(1e308);
    encoder
        .try_fit_with_target(&data.select(&["c"]), &y)
        .unwrap();
    let out = encoder
        .try_transform(&data.select(&["c"]))
        .unwrap()
        .to_list("c");
    assert!(out.iter().all(|v| (v - 15.0).abs() < 1e-6), "{out:?}");
}

#[test]
fn k_means_bins_split_the_same_at_any_scale() {
    let edges = |scale: f64| {
        let data = ds(df!("x" => [-scale, -0.9 * scale, 0.9 * scale, scale]).unwrap());
        let mut bins = KBinsDiscretizer::new().n_bins(2).strategy("kmeans");
        bins.fit(&data);
        bins.bin_edges_["x"].clone()
    };
    let (plain, huge) = (edges(1.0), edges(1e155));
    assert!(
        (plain[1]).abs() < 1e-9 && (huge[1] / 1e155).abs() < 1e-9,
        "{plain:?} {huge:?}"
    );
}

#[test]
fn a_one_hot_encoder_finds_a_float_among_integer_categories_past_2_to_the_53() {
    let fit = ds(df!("a" => [1_000_000_000_000_000_000i64, 2_000_000_000_000_000_000]).unwrap());
    let mut encoder = OneHotEncoder::new();
    encoder.fit(&fit);
    let new = ds(df!("a" => [1e18f64]).unwrap());
    assert!(encoder.try_transform(&new).is_ok());
}

#[test]
fn an_imputer_marks_one_integer_and_fits_a_null_column() {
    let data = ds(df!("a" => [9_007_199_254_740_992i64, 9_007_199_254_740_993, 5]).unwrap());
    let mut imputer = SimpleImputer::new()
        .missing_values(9_007_199_254_740_992.0f64)
        .strategy("constant")
        .fill_value(0);
    imputer.fit(&data);
    let out = imputer
        .transform(&data)
        .dataframe()
        .column("a")
        .unwrap()
        .cast(&DataType::Int64)
        .unwrap();
    assert_eq!(
        out.i64().unwrap().into_no_null_iter().collect::<Vec<i64>>(),
        [0, 9_007_199_254_740_993, 5]
    );
    let empty =
        ds(DataFrame::new_infer_height(vec![Series::new_null("a".into(), 2).into()]).unwrap());
    let mut keep = SimpleImputer::new().keep_empty_features(true);
    keep.fit(&empty);
    let later = ds(df!("a" => [f64::NAN, 3.0]).unwrap());
    assert_eq!(keep.transform(&later).to_list("a"), [0.0, 3.0]);
}

#[test]
fn a_robust_scaler_that_only_centers_takes_any_range() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0]).unwrap());
    let mut scaler = RobustScaler::new()
        .with_scaling(false)
        .unit_variance(true)
        .quantile_range(0.0, 100.0);
    scaler.fit(&data);
    assert_eq!(scaler.transform(&data).to_list("x"), [-1.0, 0.0, 1.0]);
}

#[test]
fn encoders_find_an_integer_the_floats_they_learned_hold_exactly() {
    // 1e18 is the float 1e18: numpy compares the two equal.
    let floats = ds(df!("c" => [1e18, 2e18]).unwrap());
    let ints = ds(df!("c" => [1_000_000_000_000_000_000i64, 2_000_000_000_000_000_000]).unwrap());
    let mut hot = OneHotEncoder::new();
    hot.fit(&floats);
    assert_eq!(
        hot.try_transform(&ints).unwrap().to_list("c_1e+18"),
        [1.0, 0.0]
    );
    let mut ordinal = OrdinalEncoder::new();
    ordinal.fit(&floats);
    assert_eq!(
        ordinal.try_transform(&ints).unwrap().to_list("c"),
        [0.0, 1.0]
    );
    let mut target = TargetEncoder::new()
        .columns(&["c"])
        .target_type("continuous")
        .smooth(0.0);
    target.fit(&ds(df!("c" => [1e18, 2e18, 1e18, 2e18, 1e18, 2e18], "y" => [10.0, 20.0, 10.0, 20.0, 10.0, 20.0]).unwrap()), "y");
    assert_eq!(
        target.try_transform(&ints).unwrap().to_list("c"),
        [10.0, 20.0]
    );
    // An integer no float holds stays apart from the float next to it.
    let near = ds(df!("c" => [1_000_000_000_000_000_001i64]).unwrap());
    assert!(
        OneHotEncoder::new()
            .handle_unknown("error")
            .try_fit(&floats)
            .is_ok()
    );
    assert!(
        hot.try_transform(&near)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"UnknownAtTransform { column: "c""#))
    );
}

#[test]
fn a_min_max_scaler_reaches_a_finite_range_whose_width_overflows() {
    let data = ds(df!("x" => [0.0, 0.5, 1.0]).unwrap());
    let out = MinMaxScaler::new()
        .feature_range(-1e308, 1e308)
        .fit_transform(&data)
        .to_list("x");
    assert_eq!(out, [-1e308, 0.0, 1e308]);
    // The usual range is unchanged.
    assert_eq!(
        MinMaxScaler::new().fit_transform(&data).to_list("x"),
        [0.0, 0.5, 1.0]
    );
}

#[test]
fn k_means_edges_between_big_centers_stay_apart() {
    let few = ds(df!("x" => [1.0, 1.1, 1.4, 1.5]).unwrap());
    let big = ds(df!("x" => [1.0e308, 1.1e308, 1.4e308, 1.5e308]).unwrap());
    let bins = |data: &Dataset| {
        KBinsDiscretizer::new()
            .n_bins(2)
            .strategy("kmeans")
            .encode("ordinal")
            .fit_transform(data)
            .to_list("x")
    };
    assert_eq!(bins(&few), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(bins(&big), bins(&few));
}

#[test]
fn a_min_max_scaler_reads_text_of_numbers_and_a_failed_fit_changes_nothing() {
    let text = ds(df!("x" => ["0.0", "2.0"]).unwrap());
    let mut scaler = MinMaxScaler::new();
    scaler.try_fit(&text).unwrap();
    assert_eq!(
        scaler.try_transform(&text).unwrap().to_list("x"),
        [0.0, 1.0]
    );
    // A fit that fails (an infinite value) leaves the fitted scaler as it was.
    let bad = ds(df!("x" => [0.0, f64::INFINITY]).unwrap());
    assert!(
        scaler.try_fit(&bad).is_err_and(
            |e| format!("{e:?}").starts_with(r#"Infinite { transformer: "MinMaxScaler""#)
        )
    );
    assert_eq!(
        scaler.try_transform(&text).unwrap().to_list("x"),
        [0.0, 1.0]
    );
    // The halved line (a range past f64::MAX) works on text too.
    let wide = ds(df!("x" => ["0.0", "0.5", "1.0"]).unwrap());
    assert_eq!(
        MinMaxScaler::new()
            .feature_range(-1e308, 1e308)
            .fit_transform(&wide)
            .to_list("x"),
        [-1e308, 0.0, 1e308]
    );
}

#[test]
fn an_imputer_keeps_the_word_nan_in_text_and_fills_only_a_missing_value() {
    // scikit-learn: SimpleImputer(strategy="most_frequent") on an object column keeps "NaN".
    let train = ds(df!("zip" => ["10001", "10001", "NaN"]).unwrap());
    let test = ds(df!("zip" => [Some("NaN"), None]).unwrap());
    let mut imputer = SimpleImputer::new().strategy("most_frequent");
    imputer.fit(&train);
    let out = imputer.transform(&test);
    let zip: Vec<Option<&str>> = out
        .dataframe()
        .column("zip")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(zip, [Some("NaN"), Some("10001")]);
}

#[test]
fn encoders_refuse_an_unknown_category_in_a_column_fitted_on_nothing_and_a_category_listed_twice() {
    let empty = ds(df!("c" => [None::<&str>, None]).unwrap());
    let later = ds(df!("c" => ["a", "b"]).unwrap());
    let mut hot = OneHotEncoder::new();
    hot.fit(&empty);
    assert!(
        hot.try_transform(&later)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"UnknownAtTransform { column: "c""#))
    );
    let words = ds(df!("x" => ["a", "b"]).unwrap());
    assert!(OrdinalEncoder::new().categories(&[&["a", "a", "b"]]).try_fit(&words).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "categories""#)));
    assert!(OneHotEncoder::new().categories(&[&["a", "a", "b"]]).min_frequency(10.0).try_fit(&words).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "categories""#)));
    assert!(
        OrdinalEncoder::new()
            .categories(&[&["a", "b"]])
            .try_fit(&words)
            .is_ok()
    );
}

#[test]
fn an_ordinal_encoder_of_an_all_null_column_gives_numbers() {
    let data = ds(df!("c" => [None::<f64>, None]).unwrap());
    let out = OrdinalEncoder::new()
        .encoded_missing_value(-1.0)
        .fit_transform(&data);
    assert_eq!(out.to_list("c"), [-1.0, -1.0]);
    // A value where fit saw none is unknown, named as such.
    let mut encoder = OrdinalEncoder::new();
    encoder.fit(&data);
    let error = encoder
        .try_transform(&ds(df!("c" => ["a"]).unwrap()))
        .unwrap_err();
    assert!(
        matches!(
            error,
            rusmlai::preprocess::PreprocessError::UnknownAtTransform { .. }
        ),
        "{error}"
    );
}

#[test]
fn encoders_learn_a_duration_of_many_values() {
    // Past 1,000 values the stats keep no category list, and Polars' streaming group_by
    // panics on a duration key of 40 rows or more.
    let micros: Vec<i64> = (0..1001).collect();
    let column = Series::new("d".into(), &micros)
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let data = ds(DataFrame::new_infer_height(vec![column.into()]).unwrap());
    assert!(OrdinalEncoder::new().try_fit(&data).is_ok());
}

#[test]
fn a_column_transformer_inside_another_checks_its_steps() {
    let inner = ColumnTransformer::new().add("s", &["x"], rusmlai::steps![StandardScaler::new()]);
    let mut outer = ColumnTransformer::new().add("o", &["x"], rusmlai::steps![inner]);
    outer.fit(&ds(df!("x" => [1.0, 2.0]).unwrap()));
    assert!(
        outer
            .try_transform(&ds(df!("x" => ["bad", "inf"]).unwrap()))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Infinite { transformer: "StandardScaler""#)
            )
    );
}

#[test]
fn a_broken_encoder_state_is_an_error_not_a_panic() {
    let data = ds(df!("c" => ["a", "b"]).unwrap());
    let mut encoder = OneHotEncoder::new();
    encoder.fit(&data);
    let good = serde_json::to_value(&encoder).unwrap();
    for (field, value) in [
        (
            "infrequent_categories_",
            serde_json::json!({"c": ["a", "b", "z"]}),
        ),
        ("infrequent_categories_", serde_json::json!({})),
        ("drop_idx_", serde_json::json!({"c": 99})),
    ] {
        let mut broken = good.clone();
        broken[field] = value;
        let broken: OneHotEncoder = serde_json::from_value(broken).unwrap();
        assert!(
            broken.try_transform(&data).is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Step("OneHotEncoder's learned values for colum"#)),
            "{field}"
        );
    }
    let mut ordinal = OrdinalEncoder::new();
    ordinal.fit(&data);
    let mut broken = serde_json::to_value(&ordinal).unwrap();
    broken["infrequent_categories_"] = serde_json::json!({});
    let broken: OrdinalEncoder = serde_json::from_value(broken).unwrap();
    assert!(broken.try_transform(&data).is_err_and(|e| {
        format!("{e:?}").starts_with(r#"Step("OrdinalEncoder's learned values for colu"#)
    }));
}

#[test]
fn the_imputer_keeps_integers_whole() {
    let big = ds(df!("x" => [Some(u64::MAX), None]).unwrap());
    let out = SimpleImputer::new()
        .strategy("constant")
        .fit_transform(&big);
    assert_eq!(
        out.dataframe().column("x").unwrap().u64().unwrap().get(0),
        Some(u64::MAX)
    );
    // 2^63 is no i64: i64::MAX is not that marker, though float64 rounds it there.
    let edge = ds(df!("x" => [i64::MAX, 1]).unwrap());
    let out = SimpleImputer::new()
        .missing_values(9223372036854775808.0)
        .strategy("constant")
        .fill_value(0i64)
        .fit_transform(&edge);
    assert_eq!(
        out.dataframe().column("x").unwrap().i64().unwrap().get(0),
        Some(i64::MAX)
    );
    // numpy 2 compares a float32 column with 0.1 as float32.
    let small = ds(df!("x" => [0.1f32, 2.0]).unwrap());
    let out = SimpleImputer::new()
        .missing_values(0.1)
        .fit_transform(&small);
    assert_eq!(out.to_list("x"), [2.0, 2.0]);
}

#[test]
fn scalers_at_the_ends_of_float64() {
    // scikit-learn 1.9.1: RobustScaler(quantile_range=(10, 90)) gives [-1e308, 1e308] / 1.6e308.
    let wide = ds(df!("x" => [-1e308, 1e308]).unwrap());
    let out = RobustScaler::new()
        .quantile_range(10.0, 90.0)
        .fit_transform(&wide);
    assert!(
        out.to_list("x").iter().all(|v| v.is_finite()),
        "{:?}",
        out.to_list("x")
    );
    let out = MinMaxScaler::new()
        .feature_range(0.0, 1e-20)
        .fit_transform(&wide);
    assert_eq!(out.to_list("x"), [0.0, 1e-20]);
    let out = StandardScaler::new().fit_transform(&ds(df!("x" => [-1e200, 1e200]).unwrap()));
    let x: Vec<f64> = out.to_list("x");
    assert!(
        (x[0] + 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15,
        "{x:?}"
    );
    let out =
        StandardScaler::new().fit_transform(&ds(df!("x" => [1e-200, 2e-200, 3e-200]).unwrap()));
    let x: Vec<f64> = out.to_list("x");
    assert!((x[2] - 1.5f64.sqrt()).abs() < 1e-12, "{x:?}");
}

#[test]
fn one_hot_categories_take_minus_zero_as_zero() {
    let data = ds(df!("c" => [-0.0f64, 1.0]).unwrap());
    assert!(
        OneHotEncoder::new()
            .categories(&[&["0.0", "1.0"]])
            .try_fit(&data)
            .is_ok()
    );
    assert!(
        OrdinalEncoder::new()
            .categories(&[&["0.0", "1.0"]])
            .try_fit(&data)
            .is_ok()
    );
}

#[test]
fn an_imputer_of_zeros_saves_and_loads() {
    let data = ds(df!("x" => [Some(1.0), None]).unwrap());
    let mut imputer = SimpleImputer::new().strategy("constant");
    imputer.fit(&data);
    let back: SimpleImputer =
        serde_json::from_str(&serde_json::to_string(&imputer).unwrap()).unwrap();
    assert_eq!(back.transform(&data).to_list("x"), [1.0, 0.0]);
}

#[test]
fn a_standard_scaler_of_subnormal_values() {
    let data = ds(df!("x" => [0.0, 1e-310, 2e-310]).unwrap());
    let mut scaler = StandardScaler::new();
    scaler.fit(&data);
    let out: Vec<f64> = scaler.transform(&data).to_list("x");
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    assert_eq!(out[1], 0.0);
}

#[test]
fn robust_and_standard_scalers_whose_differences_overflow() {
    // scikit-learn: zeros and NaN; the same values over 1e308 give -0.5 / 0.5 and -1.414.
    let x = ds(df!("x" => [-1.7e308, -1.7e308, 1.7e308, 1.7e308]).unwrap());
    let mut robust = RobustScaler::new();
    let near = |got: Vec<f64>| {
        got.iter()
            .zip([-0.5, -0.5, 0.5, 0.5])
            .all(|(g, w)| (g - w).abs() < 1e-12)
    };
    assert!(near(robust.fit_transform(&x).to_list("x")));
    let back: RobustScaler =
        serde_json::from_str(&serde_json::to_string(&robust).unwrap()).unwrap();
    assert!(near(back.transform(&x).to_list("x")));
    let y = ds(df!("x" => [-1.5e308, 1.5e308, 1.5e308]).unwrap());
    let out = StandardScaler::new().fit_transform(&y).to_list("x");
    assert!(
        (out[0] + 2f64.sqrt()).abs() < 1e-12 && (out[1] - 0.5f64.sqrt()).abs() < 1e-12,
        "{out:?}"
    );
}

#[test]
fn a_typed_null_fill_survives_two_trips() {
    let data = ds(df!("t" => [None::<&str>, None]).unwrap());
    let mut imputer = SimpleImputer::new()
        .strategy("most_frequent")
        .keep_empty_features(true);
    imputer.fit(&data);
    let once: SimpleImputer =
        serde_json::from_str(&serde_json::to_string(&imputer).unwrap()).unwrap();
    let twice: SimpleImputer =
        serde_json::from_str(&serde_json::to_string(&once).unwrap()).unwrap();
    assert_eq!(
        twice
            .transform(&data)
            .dataframe()
            .column("t")
            .unwrap()
            .dtype(),
        &DataType::String
    );
}

#[test]
fn an_infinite_scale_survives_serde() {
    let data = ds(df!("x" => [0.0, 1.0]).unwrap());
    // A range of 2e308 over 1: scale_ is inf, and its halves carry the line.
    let mut scaler = MinMaxScaler::new().feature_range(-1e308, 1e308);
    scaler.fit(&data);
    let back: MinMaxScaler =
        serde_json::from_str(&serde_json::to_string(&scaler).unwrap()).unwrap();
    assert_eq!(back.scale_["x"], scaler.scale_["x"]);
    assert!(scaler.scale_["x"].is_infinite());
    assert_eq!(back.transform(&data).to_list("x"), [-1e308, 1e308]);
}

#[test]
fn robust_scaler_with_a_narrow_unit_variance_range_scales() {
    // x / (range / adjust), adjust = 2 · ppf(0.6): ±0.2533471031357997 for both.
    for v in [7e307, 1.7e308] {
        let data = ds(df!("x" => [-v, -v, -v, v, v, v]).unwrap());
        let mut scaler = RobustScaler::new()
            .quantile_range(40.0, 60.0)
            .unit_variance(true);
        let out = scaler.fit_transform(&data).to_list("x");
        assert!(
            out.iter()
                .all(|o| (o.abs() - 0.2533471031357997).abs() < 1e-12),
            "{out:?}"
        );
    }
}

#[test]
fn min_max_scaler_halves_only_where_the_products_fit() {
    let mut a = MinMaxScaler::new().feature_range(-1e308, 1e308);
    assert_eq!(
        a.fit_transform(&ds(df!("x" => [1.0, 2.0]).unwrap()))
            .to_list("x"),
        [-1e308, 1e308]
    );
    let mut b = MinMaxScaler::new().feature_range(0.0, 1e308);
    assert_eq!(
        b.fit_transform(&ds(df!("x" => [3.0, 4.0]).unwrap()))
            .to_list("x"),
        [0.0, 1e308]
    );
}

#[test]
fn quantile_transformer_on_subnormal_gaps_interpolates() {
    // Exact: a quarter of the way. scikit-learn 1.9.1 gives NaN (numpy's interp slope is inf).
    let mut model = QuantileTransformer::new().n_quantiles(3).subsample(None);
    model.fit(&ds(df!("x" => [0.0, 1e-310, 2e-310]).unwrap()));
    let out = model
        .transform(&ds(df!("x" => [5e-311]).unwrap()))
        .to_list("x");
    assert!((out[0] - 0.25).abs() < 1e-3, "{out:?}");
}

#[test]
fn an_unfitted_column_transformer_refuses_to_transform() {
    let data = ds(df!("x" => [1.0, 2.0]).unwrap());
    assert!(matches!(
        ColumnTransformer::new()
            .remainder("passthrough")
            .try_transform(&data),
        Err(PreprocessError::NotFitted { .. })
    ));
}

// The 2026-12-21 scoped release review: composed transforms, roles, cache recovery.
#[test]
fn finite_sample_variance_produces_finite_scaler() {
    let data = ds(df!("x" => [-8e153, 8e153, -8e153, 8e153, -8e153, 8e153]).unwrap());
    let sample = data.try_numeric_stats("x").unwrap().variance;
    assert!(sample.is_finite());
    let mut scaler = StandardScaler::new();
    let out = scaler.fit_transform(&data);
    eprintln!(
        "sample variance={sample:e} learned scale={:e} observed={:?}",
        scaler.scale_["x"],
        out.to_list("x")
    );
    assert!((out.to_list("x")[1] - 1.0).abs() < 1e-12);
}

#[test]
fn fit_with_target_preserves_names_of_passthrough_features() {
    let name = "\0fitted0\0te__city";
    let original = [91, 92, 93, 94, 95, 96];
    let data =
        ds(df!("city" => ["a", "b", "a", "b", "a", "b"], name => original.map(f64::from)).unwrap());
    let y = Series::new("y".into(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut ct = ColumnTransformer::new()
        .add(
            "te",
            &["city"],
            steps![TargetEncoder::new().target_type("continuous").cv(2)],
        )
        .remainder("passthrough");
    let fitted = ct.try_fit_with_target(&data, &y).unwrap().unwrap();
    let predicted = ct.transform(&data);
    assert_eq!(predicted.to_list(name), original.map(f64::from));
    assert_eq!(fitted.to_list(name), original.map(f64::from));
}

#[test]
fn composed_imputer_keeps_exact_integers_when_no_fill_is_needed() {
    let raw = [9_007_199_254_740_993i64, 9_007_199_254_740_995];
    let data = ds(df!("x" => raw).unwrap());
    let alone = SimpleImputer::new().fit_transform(&data);
    assert_eq!(
        alone.dataframe().column("x").unwrap().i64().unwrap().get(0),
        Some(raw[0])
    );
    let composed = ColumnTransformer::new()
        .add("num", &["x"], steps![SimpleImputer::new()])
        .fit_transform(&data);
    let c = composed.dataframe().column("num__x").unwrap();
    eprintln!("composed={c:?}");
    assert_eq!(
        c.cast(&DataType::Int64).unwrap().i64().unwrap().get(0),
        Some(raw[0])
    );
}

#[test]
fn composed_scaler_refuses_infinite_intermediate_input() {
    let train = ds(df!("x" => [-0.5, 0.5]).unwrap());
    let test = ds(df!("x" => [1e308]).unwrap());
    let mut first = StandardScaler::new();
    let mut second = StandardScaler::new();
    second.fit(&first.fit_transform(&train));
    let intermediate = first.transform(&test);
    assert!(intermediate.to_list("x")[0].is_infinite());
    assert!(second.try_transform(&intermediate).is_err_and(|e| {
        format!("{e:?}").starts_with(r#"Infinite { transformer: "StandardScaler""#)
    }));
    let mut ct = ColumnTransformer::new().add(
        "scale",
        &["x"],
        steps![StandardScaler::new(), StandardScaler::new()],
    );
    ct.fit(&train);
    let result = ct.try_transform(&test);
    assert!(
        result.as_ref().is_err_and(
            |e| format!("{e:?}").starts_with(r#"Infinite { transformer: "ColumnTransformer""#)
        ),
        "{result:?}"
    );
}
