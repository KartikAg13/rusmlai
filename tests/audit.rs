//! One check per fix of the 2026-12-08 audit, each against what scikit-learn, pandas or the
//! boosting libraries do on the same input (checked in .venv).

use rusmlai::dataset::split::{SplitError, try_train_test_split};
use rusmlai::polars::prelude::*;
use rusmlai::prelude::*;

fn ds(frame: DataFrame) -> Dataset {
    Dataset::new(frame, "")
}

#[test]
fn a_model_refuses_a_dataset_with_no_rows() {
    let empty = ds(df!("x" => Vec::<f64>::new(), "y" => Vec::<f64>::new()).unwrap());
    let error = LinearRegression::new().try_fit(&empty, "y").unwrap_err();
    assert!(error.to_string().contains("no rows"), "{error}");
}

#[test]
fn a_one_class_tree_saves_and_loads() {
    // scikit-learn fits and predicts a target of one class.
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => ["a", "a", "a"]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let path = std::env::temp_dir().join(format!(
        "rusmlai-audit-one-class-{}.model",
        std::process::id()
    ));
    tree.save(&path);
    let loaded = DecisionTreeClassifier::load(&path);
    assert_eq!(loaded.predict(&data), tree.predict(&data));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ridge_cv_on_one_row_takes_the_first_alpha() {
    // RidgeCV().fit([[1, 2]], [3]): alpha_ 0.1, best_score_ nan, coef_ [0, 0], intercept_ 3.
    let mut data = ds(df!("a" => [1.0], "b" => [2.0], "y" => [3.0]).unwrap());
    data.set_role("a", ColumnRole::Feature); // one row: constant columns, left out by default
    data.set_role("b", ColumnRole::Feature);
    let mut model = RidgeCV::new();
    model.fit(&data, "y");
    assert_eq!(model.alpha_, 0.1);
    assert!(model.best_score_.is_nan());
}

#[test]
fn a_ridge_classifier_of_one_class_predicts_it() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [5, 5, 5]).unwrap());
    let mut model = RidgeClassifier::new();
    model.fit(&data, "y");
    let predicted: Vec<f64> = model
        .predict(&data)
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert_eq!(predicted, [5.0, 5.0, 5.0]);
}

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
fn precision_reads_a_text_label_against_booleans() {
    // precision_score([True, False], [True, True], pos_label=True) == 0.5
    let t = Series::new("t".into(), [true, false]);
    let p = Series::new("p".into(), [true, true]);
    assert_eq!(try_precision_score(&t, &p, "true", "binary").unwrap(), 0.5);
}

#[test]
fn average_precision_refuses_three_classes() {
    let t = Series::new("t".into(), [0, 1, 2]);
    let s = Series::new("s".into(), [0.1, 0.5, 0.9]);
    assert!(
        try_average_precision_score(&t, &s, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_true""#))
    );
}

#[test]
fn log_loss_reads_boolean_labels_against_number_columns() {
    // log_loss([True, False], [[0.2, 0.8], [0.7, 0.3]]) == 0.2899092476264711
    let t = Series::new("t".into(), [true, false]);
    let proba = ds(df!("0" => [0.2, 0.7], "1" => [0.8, 0.3]).unwrap());
    assert!((try_log_loss(&t, &proba).unwrap() - 0.289_909_247_626_471_1).abs() < 1e-12);
}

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
fn a_hill_climb_refuses_an_infinite_step() {
    let result = std::panic::catch_unwind(|| HillClimbing::new().weights(-0.5, 0.5, f64::INFINITY));
    assert!(
        result
            .unwrap_err()
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("weights"))
    );
}

#[test]
fn catboost_has_no_learning_rate_before_fit() {
    assert_eq!(
        CatBoostRegressor::new().learning_rate(0.1).learning_rate_(),
        0.0
    );
}

#[test]
fn lightgbm_export_refuses_names_lightgbm_refuses() {
    // LightGBM: "Do not support special JSON characters in feature name."
    let data = ds(df!("a,b" => [1.0, 2.0, 3.0, 4.0], "y" => [1.0, 2.0, 3.0, 4.0]).unwrap());
    let mut model = LGBMRegressor::new().n_estimators(2).min_child_samples(1);
    model.fit(&data, "y");
    let path = std::env::temp_dir().join(format!("rusmlai-audit-{}.txt", std::process::id()));
    assert!(
        model.try_save_model(&path).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "save_model""#)
        )
    );
}

#[test]
fn a_stack_ending_in_a_ridge_classifier_has_no_probabilities() {
    let stack = StackingClassifier::new()
        .add("t", DecisionTreeClassifier::new())
        .final_estimator(RidgeClassifier::new());
    assert!(!stack.has_predict_proba());
}

// H78-H87 (second 2026-12-08 audit).

#[test]
fn the_precision_recall_display_scores_the_class_it_plots() {
    // scikit-learn: AP 1.0 with the default pos_label (classes_[1]) and with either class.
    let data = ds(df!("x" => [0.0, 0.0, 1.0, 1.0], "y" => [1i64, 1, 2, 2]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    for label in ["", "1", "2"] {
        let svg = PrecisionRecallDisplay::from_estimator(&tree, &data, "y", label).svg();
        assert!(svg.contains("AP = 1"), "{label}");
    }
}

#[test]
fn the_summary_is_the_least_norm_fit_of_the_whole_design() {
    // statsmodels: sm.OLS(y, [1, a, 1 - a]).fit().params and .bse.
    let a = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let b: Vec<f64> = a.iter().map(|v| 1.0 - v).collect();
    let data = ds(df!("a" => a, "b" => b, "y" => [0.0, 2.0, 1.0, 3.0, 2.0, 4.0]).unwrap());
    let mut ols = LinearRegression::new();
    ols.fit(&data, "y");
    let summary = ols.try_summary(&data, "y").unwrap();
    let close = |got: &[f64], want: &[f64]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-6);
    assert!(
        close(&summary.params, &[4.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0]),
        "{:?}",
        summary.params
    );
    assert!(
        close(&summary.bse, &[0.272166, 0.430331, 0.430331]),
        "{:?}",
        summary.bse
    );
    assert_eq!(summary.df_resid, 4.0);
}

#[test]
fn text_and_number_labels_do_not_compare() {
    // scikit-learn: "Mix of label input types (string and number)".
    let (t, p) = (
        Series::new("t".into(), [0i64, 1]),
        Series::new("p".into(), ["0", "1"]),
    );
    assert!(
        try_accuracy_score(&t, &p)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_pred""#))
    );
    assert!(
        try_confusion_matrix(&t, &p, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_pred""#))
    );
}

#[test]
fn log_loss_keeps_large_integers_and_refuses_fractions() {
    let proba = |a: &str, b: &str| ds(df!(a => [0.9, 0.1], b => [0.1, 0.9]).unwrap());
    let big = Series::new("y".into(), [9_007_199_254_740_993i64, 0]);
    assert!(
        try_log_loss(&big, &proba("9007199254740992", "0")).is_err_and(
            |e| format!("{e:?}").starts_with(r#"UnknownClass { class: "9007199254740993""#)
        )
    );
    let exact = Series::new("y".into(), [9_007_199_254_740_992i64, 0]);
    assert!(try_log_loss(&exact, &proba("9007199254740992", "0")).is_ok());
    let fractions = Series::new("y".into(), [0.25, 0.75]);
    assert!(
        try_log_loss(&fractions, &proba("0.25", "0.75"))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"ContinuousTarget { column: "y""#))
    );
    // An integral float still finds its integer column.
    let whole = Series::new("y".into(), [1.0, 0.0]);
    assert!(try_log_loss(&whole, &proba("1", "0")).is_ok());
}

#[test]
fn calibration_needs_a_binary_target() {
    let p = Series::new("p".into(), [0.1, 0.5, 0.9]);
    let three = Series::new("y".into(), [0i64, 1, 2]);
    assert!(
        try_calibration_curve(&three, &p, 2, "uniform", "2")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_true""#))
    );
    let binary = Series::new("y".into(), [false, false, true]);
    assert!(try_calibration_curve(&binary, &p, 2, "uniform", "").is_ok());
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
fn hill_climbing_weights_stay_in_their_range() {
    let data = ds(df!("a" => [0.0, 0.0], "b" => [1.0, 1.0], "y" => [1.0, 1.0]).unwrap());
    let mut blend = HillClimbing::new()
        .first("a")
        .weights(0.0, 0.0, 1e-10)
        .tol(0.0)
        .max_models(2);
    blend.fit(&data, "y");
    assert!(
        blend.history_[1..].iter().all(|(_, w, _)| *w == 0.0),
        "{:?}",
        blend.history_
    );
    let mut wide = HillClimbing::new()
        .first("a")
        .weights(0.1, 0.3, 0.1)
        .max_models(2);
    wide.fit(&data, "y");
    assert!(
        wide.history_[1..]
            .iter()
            .all(|(_, w, _)| (0.1..=0.3).contains(w)),
        "{:?}",
        wide.history_
    );
}

#[test]
fn estimator_displays_score_the_models_greater_class_on_a_one_class_slice() {
    // scikit-learn: pos_label = classes_[1] = 2; on rows that are all class 1 no row is
    // positive, so every fraction of positives is 0, and ROC draws (with a warning).
    let data = ds(df!("x" => [0.0, 0.0, 1.0, 1.0], "y" => [1i64, 1, 2, 2]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let ones = ds(df!("x" => [0.0, 0.0, 1.0], "y" => [1i64, 1, 1]).unwrap());
    let calibration =
        CalibrationDisplay::try_from_estimator(&tree, &ones, "y", 2, "uniform", "").unwrap();
    let svg = calibration.svg();
    assert!(!svg.contains("Fraction of positives = 1"));
    assert!(RocCurveDisplay::try_from_estimator(&tree, &ones, "y", "").is_ok());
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

// The 2026-12-09 batch (items 1-21).

#[test]
fn lasso_and_elastic_net_refuse_each_others_settings() {
    assert!(
        Lasso::new()
            .try_set_params(ElasticNet::new().params())
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "params""#))
    );
    assert!(
        ElasticNet::new()
            .try_set_params(Lasso::new().params())
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "params""#))
    );
    assert!(Lasso::new().try_set_params(Lasso::new().params()).is_ok());
}

#[test]
fn xgboost_refuses_softmax_for_two_classes() {
    // XGBoost refuses multi:softprob for a binary target.
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [0i64, 1, 0, 1]).unwrap());
    assert!(
        XGBClassifier::new()
            .objective("multi:softprob")
            .try_fit(&data, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "objective""#)
            )
    );
}

#[test]
fn catboost_without_l2_keeps_finite_probabilities() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let y: Vec<i64> = (0..40).map(|i| i64::from(i >= 20 || i == 3)).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut model = CatBoostClassifier::new().l2_leaf_reg(0.0).iterations(300);
    model.fit(&data, "y");
    let proba = model.predict_proba(&data);
    assert!(proba.to_list("1").iter().all(|p| p.is_finite()));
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
fn a_constant_column_draws_its_histogram_bar() {
    let data = ds(df!("x" => [3.0, 3.0, 3.0]).unwrap());
    assert!(!data.hist("x", "", 10).svg().contains("outside the range"));
}

#[test]
fn a_pipeline_of_a_stack_is_not_saved() {
    let data = ds(
        df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
    );
    let stack = StackingRegressor::new()
        .add("lr", LinearRegression::new())
        .cv(2);
    let mut pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        stack,
    );
    pipe.fit(&data, "y");
    let path =
        std::env::temp_dir().join(format!("rusmlai-audit-stack-{}.model", std::process::id()));
    assert!(matches!(
        pipe.try_save(&path),
        Err(ModelError::CantSave { .. })
    ));
    assert!(!path.exists());
}

#[test]
fn infinite_settings_survive_params() {
    let imputer = SimpleImputer::new()
        .strategy("constant")
        .fill_value(f64::INFINITY);
    let json: String = serde_json::to_string(&imputer).unwrap();
    let mut back: SimpleImputer = serde_json::from_str(&json).unwrap();
    let data = ds(df!("x" => [None, Some(1.0)]).unwrap());
    assert_eq!(back.fit_transform(&data).to_list("x"), [f64::INFINITY, 1.0]);
}

#[test]
fn a_bag_refuses_unknown_settings() {
    let bag = BaggingRegressor::new(LinearRegression::new());
    let mut params = bag.params();
    params["typo"] = 1.into();
    assert!(
        BaggingRegressor::new(LinearRegression::new())
            .try_set_params(params)
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("unknown field `typo`, expected one of `n"#))
    );
    let mut nameless = bag.params();
    nameless["estimator"]["model"] = serde_json::Value::Null;
    assert!(
        BaggingRegressor::new(LinearRegression::new())
            .try_set_params(nameless)
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "estimator""#)
            )
    );
    assert!(LogisticRegression::new().try_set_params(serde_json::json!({"C": 1.0, "fit_intercept": true, "max_iter": 100, "tol": 1e-4, "warm_start": false, "typo": 1})).is_err_and(|e| format!("{e:?}").starts_with(r#"Learned(Error("unknown field `typo`, expected one of `C"#)));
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
fn class_weights_and_empty_targets() {
    // scikit-learn: class_weight={"a": 0} leaves "b" at 1.
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => ["a", "b", "a", "b"]).unwrap());
    assert!(
        DecisionTreeClassifier::new()
            .class_weight([("a", 0.0)])
            .try_fit(&data, "y")
            .is_ok()
    );
    let empty = ds(df!("x" => Vec::<f64>::new(), "y" => Vec::<f64>::new()).unwrap());
    assert!(matches!(
        DummyRegressor::new().try_train(&empty, "y"),
        Err(ModelError::NoRows)
    ));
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
fn positive_labels_read_as_numbers() {
    // scikit-learn: precision_score([True, False], [1, 0]) == 1.0.
    let t = Series::new("t".into(), [true, false]);
    let p = Series::new("p".into(), [1i64, 0]);
    assert_eq!(try_precision_score(&t, &p, "", "binary").unwrap(), 1.0);
    assert_eq!(try_precision_score(&t, &p, "true", "binary").unwrap(), 1.0);
    let ints = Series::new("t".into(), [1i64, 0]);
    assert_eq!(
        try_precision_score(&ints, &p, "1.0", "binary").unwrap(),
        1.0
    );
    assert!(
        try_precision_score(&ints, &p, "bogus", "binary")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"UnknownClass { class: "bogus""#))
    );
}

#[test]
fn a_roc_curve_with_no_positive_row_draws_no_nan() {
    let y = Series::new("y".into(), [0i64, 0, 0]);
    let s = Series::new("s".into(), [0.1, 0.5, 0.9]);
    let svg = RocCurveDisplay::try_from_predictions(&y, &s, "1")
        .unwrap()
        .svg();
    assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
}

#[test]
fn a_hue_whose_rows_are_all_dropped_gets_no_legend_entry() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [Some(1.0), Some(2.0), None, None], "h" => ["a", "a", "ghost", "ghost"]).unwrap());
    assert!(!data.scatter("x", "y", "h").svg().contains("ghost"));
}

// H88-H93 (2026-12-09).

#[test]
fn h88_text_labels_that_parse_to_one_number_stay_two_classes() {
    // scikit-learn 1.9.1: RocCurveDisplay.from_estimator(RidgeClassifier().fit(x, y), x, y, pos_label="01"): AUC 1.0.
    let data = ds(df!("x" => [-2.0, -1.0, 1.0, 2.0], "y" => ["01", "01", "1", "1"]).unwrap());
    let mut model = RidgeClassifier::new();
    model.fit(&data, "y");
    let svg = RocCurveDisplay::try_from_estimator(&model, &data, "y", "01")
        .unwrap()
        .svg();
    assert!(svg.contains("AUC = 1<"));
}

#[test]
fn h89_a_row_the_chart_cannot_show_does_not_move_its_line() {
    let with = ds(df!("x" => [-1.0, 0.0, 1.0, 2.0], "y" => [-1.0, 0.0, 1.0, -2.0], "g" => [Some("g"), Some("g"), Some("g"), None]).unwrap());
    let without =
        ds(df!("x" => [-1.0, 0.0, 1.0], "y" => [-1.0, 0.0, 1.0], "g" => ["g", "g", "g"]).unwrap());
    assert_eq!(
        with.regplot("x", "y", "g").svg(),
        without.regplot("x", "y", "g").svg()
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
fn h91_one_value_and_a_narrow_range_bin_as_numpy() {
    // numpy.histogram([2, 2, 2], 2): counts [0, 3]; ([0, 1e-12, 2e-12, 3e-12], 2): [2, 2].
    let one = ds(df!("x" => [2.0, 2.0, 2.0]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert!(
        !one.contains("outside the range") && one.contains("count = 3"),
        "{one}"
    );
    let narrow = ds(df!("x" => [0.0, 1e-12, 2e-12, 3e-12]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert_eq!(narrow.matches("count = 2").count(), 2, "{narrow}");
}

#[test]
fn h92_a_whisker_with_no_value_ends_at_the_box() {
    // matplotlib.cbook.boxplot_stats([0, 0, 0, 100]): whishi 25 (= q3), flier 100.
    let up = ds(df!("x" => [0.0, 0.0, 0.0, 100.0]).unwrap())
        .boxplot("", "x", "")
        .svg();
    assert!(up.contains("upper fence = 25"), "{up}");
    let down = ds(df!("x" => [0.0, 0.0, 0.0, -100.0]).unwrap())
        .boxplot("", "x", "")
        .svg();
    assert!(down.contains("lower fence = -25"), "{down}");
}

#[test]
fn h93_an_integer_residual_is_exact() {
    let n: i64 = 1 << 53;
    let t = Series::new("t".into(), [n + 1, n + 1]);
    let p = Series::new("p".into(), [n, n]);
    let svg = PredictionErrorDisplay::try_from_predictions(&t, &p, "residual_vs_predicted")
        .unwrap()
        .svg();
    assert_eq!(svg.matches(" = 1</title>").count(), 2); // both points' hover: the residual
}

// H94-H98 (2026-12-09).

/// The value of `attr` in each `<tag ...>` of `svg`, in order.
fn attrs(svg: &str, tag: &str, attr: &str) -> Vec<String> {
    svg.split(&format!("<{tag} "))
        .skip(1)
        .filter_map(|t| {
            let i = t
                .find(&format!(" {attr}=\""))
                .map(|i| i + attr.len() + 3)
                .or_else(|| {
                    t.starts_with(&format!("{attr}=\""))
                        .then_some(attr.len() + 2)
                })?;
            Some(t[i..].split('"').next()?.to_string())
        })
        .collect()
}

#[test]
fn h94_a_fit_line_keeps_its_slope_at_any_scale() {
    for a in [1.0, 1e155, 1e-170] {
        let svg = ds(df!("x" => [-a, 0.0, a], "y" => [-1.0, 0.0, 1.0]).unwrap())
            .regplot("x", "y", "")
            .svg();
        let fit = svg
            .split("<line ")
            .find(|t| t.contains("stroke-width=\"2.5\""))
            .unwrap_or_else(|| panic!("a = {a}: no fit line"));
        let get = |k: &str| {
            fit.split(&format!("{k}=\""))
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert!(get("y1") > get("y2") + 100.0, "a = {a}: {fit}"); // rises from left to right
    }
}

#[test]
fn h95_a_narrow_axis_keeps_its_points_apart() {
    let data = ds(df!("x" => [0.0, 1.0, 2.0], "y" => [0.0, 1e-11, 2e-11]).unwrap());
    let svg = data.scatter("x", "y", "").ylim(0.0, 2e-11).svg();
    let cy: Vec<f64> = attrs(&svg, "circle", "cy")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(cy.len(), 3);
    assert!(cy[0] > cy[1] + 50.0 && cy[1] > cy[2] + 50.0, "{cy:?}");
    assert!((cy[0] + cy[2] - 2.0 * cy[1]).abs() < 0.02, "{cy:?}"); // the middle one halfway
    assert!(
        svg.contains("= 1.00e-11</title>"),
        "the hover shows the value, not 0"
    );
    let wide = ds(df!("x" => [-1e-11, 0.0, 1e-11], "y" => [0.0, 1.0, 2.0]).unwrap())
        .scatter("x", "y", "")
        .svg();
    let cx: Vec<f64> = attrs(&wide, "circle", "cx")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(cx[0] + 50.0 < cx[1] && cx[1] + 50.0 < cx[2], "{cx:?}");
}

#[test]
fn h96_a_zoomed_line_keeps_its_slope_and_hides_points_outside() {
    let data = ds(df!("x" => [-1.0, 2.0], "y" => [0.0, 3.0]).unwrap());
    let svg = data.plot("x", "y", "").xlim(0.0, 1.0).ylim(0.0, 3.0).svg();
    assert!(
        svg.contains("d=\"M 82.00 310.00 L 684.00 221.00 \""),
        "{svg}"
    );
    assert!(
        attrs(
            &data.scatter("x", "y", "").xlim(0.0, 1.0).svg(),
            "circle",
            "cx"
        )
        .is_empty()
    );
}

#[test]
fn h97_ticks_and_hovers_tell_values_apart() {
    let data = ds(df!("x" => [-1.0, 2.0], "y" => [0.0, 3.0]).unwrap());
    let svg = data.scatter("x", "y", "").xlim(100.0, 100.01).svg();
    let labels: Vec<&str> = svg
        .split("text-anchor=\"middle\">")
        .skip(1)
        .map(|t| t.split('<').next().unwrap())
        .filter(|t| t.starts_with("100"))
        .collect();
    assert!(labels.len() >= 3, "{labels:?}");
    let mut unique = labels.clone();
    unique.dedup();
    assert_eq!(unique, labels, "two ticks print alike");
}

#[test]
fn h98_a_precision_recall_curve_keeps_its_order_past_1000_points() {
    let first_four = |n: usize| {
        let y: Vec<i32> = (0..n).map(|i| i32::from(i == 1)).collect();
        let s: Vec<f64> = (0..n).map(|i| (n - i) as f64).collect();
        let svg = PrecisionRecallDisplay::try_from_predictions(
            &Series::new("y".into(), y),
            &Series::new("s".into(), s),
            "1",
        )
        .unwrap()
        .svg();
        let (cx, cy) = (attrs(&svg, "circle", "cx"), attrs(&svg, "circle", "cy"));
        cx.into_iter().zip(cy).take(4).collect::<Vec<_>>()
    };
    assert_eq!(first_four(1000), first_four(999));
}

// H99-H103 (2026-12-09).

#[test]
fn h99_r2_does_not_change_with_the_origin() {
    // scikit-learn: r2_score(t, [8] * 8) == 0 with or without 1e16 added to both.
    let t = [8.0, 6.0, 6.0, 6.0, 12.0, 8.0, 4.0, 14.0];
    for shift in [0.0, 1e16] {
        for rotate in 0..t.len() {
            let mut y: Vec<f64> = t.iter().map(|v| v + shift).collect();
            y.rotate_left(rotate);
            let r2 = try_r2_score(
                &Series::new("t".into(), y),
                &Series::new("p".into(), [8.0 + shift; 8]),
            )
            .unwrap();
            assert_eq!(r2, 0.0, "shift {shift}, rotate {rotate}");
        }
    }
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
fn h101_curves_refuse_thresholds_that_collapse() {
    let t = Series::new("t".into(), [0i64, 1]);
    let s = Series::new(
        "s".into(),
        [9_007_199_254_740_992i64, 9_007_199_254_740_993],
    );
    assert!(
        try_precision_recall_curve(&t, &s, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_score""#))
    );
    assert!(
        try_roc_curve(&t, &s, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "y_score""#))
    );
    // What needs no threshold still works, exactly.
    assert_eq!(try_average_precision_score(&t, &s, "").unwrap(), 1.0);
    assert_eq!(try_roc_auc_score(&t, &s).unwrap(), 1.0);
    assert!(PrecisionRecallDisplay::try_from_predictions(&t, &s, "").is_ok());
}

#[test]
fn h102_one_class_still_checks_the_scores() {
    let one = Series::new("t".into(), [0i32, 0]);
    assert!(
        try_roc_auc_score(&one, &Series::new("s".into(), ["bad", "bad"]))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(InvalidOperation(ErrString"#))
    );
    assert!(
        try_roc_auc_score(&one, &Series::new("s".into(), [f64::NAN, 0.5]))
            .is_err_and(|e| format!("{e:?}").starts_with(r#"NotFinite { column: "y_score""#))
    );
    assert!(
        try_roc_auc_score(
            &Series::new("t".into(), [0i32, 1]),
            &Series::new("s".into(), ["bad", "bad"])
        )
        .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(InvalidOperation(ErrString"#))
    );
    assert!(
        try_roc_auc_score(&one, &Series::new("s".into(), [0.1, 0.5]))
            .unwrap()
            .is_nan()
    );
}

#[test]
fn h103_errors_keep_their_scale() {
    for a in [1e-200, 1e154, 1e200] {
        let t = Series::new("t".into(), [-a, a]);
        let zero = Series::new("p".into(), [0.0, 0.0]);
        assert_eq!(try_r2_score(&t, &zero).unwrap(), 0.0, "a = {a}");
        assert_eq!(try_r2_score(&t, &t).unwrap(), 1.0, "a = {a}");
        let rmse = try_root_mean_squared_error(&t, &zero).unwrap();
        assert!((rmse - a).abs() <= 1e-15 * a, "a = {a}: {rmse}");
    }
    assert_eq!(
        try_mean_squared_error(
            &Series::new("t".into(), [-1e154, 1e154]),
            &Series::new("p".into(), [0.0, 0.0])
        )
        .unwrap(),
        1e308
    );
}

// H104-H108 and the H21 follow-up (2026-12-09).

fn twelve() -> Dataset {
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    ds(df!("x" => x.clone(), "y" => x).unwrap())
}

#[test]
fn h104_a_restored_grid_refuses_a_path_through_no_model() {
    let search = GridSearchCV::new(Ridge::new())
        .param_grid("alpha", [0.1, 5.0])
        .cv(2);
    let mut params = search.params();
    let grid = params["param_grid"].as_object_mut().unwrap();
    let values = grid.remove("alpha").unwrap();
    grid.insert("oops__alpha".into(), values.clone());
    let mut restored = GridSearchCV::new(Ridge::new()).cv(2);
    assert!(
        restored.try_set_params(params.clone()).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "param_grid""#)
        )
    );
    // A misspelled leaf too.
    let grid = params["param_grid"].as_object_mut().unwrap();
    grid.remove("oops__alpha");
    grid.insert("alpah".into(), values);
    assert!(
        restored.try_set_params(params).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "param_grid""#)
        )
    );
}

#[test]
fn h21_a_grid_of_only_the_default_is_a_grid() {
    // scikit-learn: GridSearchCV(DecisionTreeClassifier(), {"splitter": ["best"]}, cv=2) fits.
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let y: Vec<i64> = (0..12).map(|i| i % 2).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut search = GridSearchCV::new(DecisionTreeClassifier::new())
        .param_grid("splitter", ["best"])
        .cv(2);
    search.fit(&data, "y");
    assert_eq!(search.best_params_["splitter"], "best");
    let unknown = std::panic::catch_unwind(|| {
        GridSearchCV::new(DecisionTreeClassifier::new()).param_grid("splitterr", ["best"])
    });
    assert!(unknown.err().is_some_and(|e| {
        e.downcast_ref::<String>()
            .is_some_and(|m| m.contains("splitterr"))
    }));
}

#[test]
fn h105_logistic_roc_auc_ranks_by_the_decision_function() {
    // scikit-learn: get_scorer("roc_auc")(LogisticRegression().fit(x, y), [[100], [200]], [0, 1]) == 1.0.
    let mut model = LogisticRegression::new();
    model.fit(
        &ds(df!("x" => [-2.0, -1.0, 1.0, 2.0], "y" => [0i64, 0, 1, 1]).unwrap()),
        "y",
    );
    for (x, y, want) in [
        ([100.0, 200.0], [0i64, 1], 1.0),
        ([100.0, 200.0], [1, 0], 0.0),
        ([-200.0, -100.0], [0, 1], 1.0),
    ] {
        let test = ds(df!("x" => x, "y" => y).unwrap());
        assert_eq!(
            model.try_evaluate(&test, "y", "roc_auc").unwrap(),
            want,
            "{x:?} {y:?}"
        );
    }
    assert_eq!(
        model
            .try_predict_method(&twelve(), "decision_function")
            .unwrap()
            .width(),
        1
    );
}

#[test]
fn h106_a_log_loss_blend_stays_a_probability() {
    let data = ds(df!("a" => [0.1, 0.9], "b" => [0.5, 0.5], "y" => [0i64, 1]).unwrap());
    let mut blend = HillClimbing::new().scoring("neg_log_loss");
    blend.fit(&data, "y");
    assert!(
        blend.weights_.iter().all(|(_, w)| *w >= 0.0),
        "{:?}",
        blend.weights_
    );
    let p: Vec<f64> = blend
        .predict(&data)
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert!(p.iter().all(|p| (0.0..=1.0).contains(p)), "{p:?}");
    let q: Vec<f64> = p.iter().map(|p| 1.0 - p).collect();
    let proba = ds(df!("0" => q, "1" => p).unwrap());
    let rescored = -try_log_loss(&Series::new("y".into(), [0i64, 1]), &proba).unwrap();
    assert!((rescored - blend.history_.last().unwrap().2).abs() < 1e-12);
}

#[test]
fn h107_a_search_scores_by_its_own_scorer_both_ways() {
    // scikit-learn: GridSearchCV(DummyRegressor(), {}, cv=2, scoring="neg_mean_absolute_error").fit(x, y).score(x, y) == -3.
    let data = twelve();
    let mut search = GridSearchCV::new(DummyRegressor::new())
        .cv(2)
        .scoring("neg_mean_absolute_error");
    search.fit(&data, "y");
    assert_eq!(search.try_score(&data, "y").unwrap(), -3.0);
    assert_eq!(search.try_evaluate(&data, "y", "").unwrap(), -3.0);
    assert_eq!(search.try_evaluate(&data, "y", "r2").unwrap(), 0.0);
}

#[test]
fn h108_cross_val_score_runs_a_search_nested() {
    // scikit-learn: cross_val_score(GridSearchCV(DummyRegressor(), {}, cv=2,
    // scoring="neg_mean_absolute_error"), x, y, cv=3) == [-6, -1, -6].
    let search = GridSearchCV::new(DummyRegressor::new())
        .cv(2)
        .scoring("neg_mean_absolute_error");
    assert_eq!(
        try_cross_val_score(&search, &twelve(), "y", 3, "").unwrap(),
        [-6.0, -1.0, -6.0]
    );
}

#[test]
fn a_bag_of_pipelines_reloads_each_copys_preprocessing() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13) * 100.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.02 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        Ridge::new(),
    );
    let mut bag = BaggingRegressor::new(pipe.clone());
    bag.fit(&data, "y");
    let mut weights: Vec<u8> = Vec::new();
    bag.write_weights(&mut weights).unwrap();
    let mut back = BaggingRegressor::new(pipe.clone());
    back.try_load(bag.learned(), &weights, "y").unwrap();
    assert_eq!(back.predict(&data), bag.predict(&data));
    // A record without the copies' preprocessing (an older cache line) trains again.
    let mut old = bag.learned();
    old.as_object_mut().unwrap().remove("preps_");
    assert!(
        BaggingRegressor::new(pipe)
            .try_load(old, &weights, "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("a bag of pipelines without each copy's p"#))
    );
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
fn a_passthrough_stack_of_pipelines_leaves_out_an_id_column() {
    let x: Vec<f64> = (0..40).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let mut data = ds(df!("id" => (0..40i64).collect::<Vec<i64>>(), "x" => x, "y" => y).unwrap());
    data.set_role("id", ColumnRole::Identifier);
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let mut stack = StackingRegressor::new()
        .add("p", pipe)
        .passthrough(true)
        .cv(2);
    stack.try_train(&data, "y").unwrap();
    assert_eq!(stack.feature_names_in_(), ["x"]);
    assert_eq!(stack.predict(&data).len(), 40);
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
fn fillna_with_nothing_to_fill_keeps_a_role_set_by_hand() {
    let mut data = ds(df!("code" => [3.0, 1.0, 2.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    data.set_role("code", ColumnRole::Identifier);
    assert_eq!(
        data.fillna(&[("code", 0.into())]).role("code"),
        ColumnRole::Identifier
    );
}

#[test]
fn mse_fits_where_the_square_of_its_scale_overflows() {
    let t = Series::new("t".into(), [2e154, 0.0, 0.0, 0.0]);
    let p = Series::new("p".into(), [0.0; 4]);
    let mse = mean_squared_error(&t, &p);
    assert!((mse / 1e308 - 1.0).abs() < 1e-12, "{mse}");
    assert!((root_mean_squared_error(&t, &p) / 1e154 - 1.0).abs() < 1e-12);
}

#[test]
fn r2_of_values_near_the_largest_float_is_a_number() {
    let s = |v: Vec<f64>| Series::new("y".into(), v);
    assert_eq!(
        r2_score(&s(vec![-1e308, 1e308]), &s(vec![-1e308, 1e308])),
        1.0
    );
    // 100 rows whose deviations sum past f64::MAX: scikit-learn's r2_score of the same rows
    // over 1e307 is 0.7474747474747474.
    let mut t: Vec<f64> = vec![1e307; 100];
    t[0] = -1e307;
    let mut p: Vec<f64> = t.clone();
    p[1] = 0.0;
    assert!((r2_score(&s(t), &s(p)) - 0.7474747474747474).abs() < 1e-12);
    // R² past the square of the largest error's ratio: 1 - 1e308.
    let r2 = r2_score(
        &s(vec![-1.0, 1.0, -1.0, 1.0]),
        &s(vec![-1.0 + 2e154, 1.0, -1.0, 1.0]),
    );
    assert!((r2 / -1e308 - 1.0).abs() < 1e-12, "{r2}");
}

// Round 3 of the 2026-12-09 audit.

#[test]
fn adaboost_weights_rows_by_its_trees_class_weight() {
    // scikit-learn: AdaBoostClassifier(DecisionTreeClassifier(max_depth=2, class_weight="balanced"), n_estimators=4),
    // the same for random_state 0 to 19.
    let x0: Vec<f64> = (0..30).map(|i| f64::from(i % 7)).collect();
    let x1: Vec<f64> = (0..30).map(|i| f64::from(i * 3 % 5)).collect();
    let y: Vec<i64> = (0..30).map(|i| i64::from(i % 4 == 0)).collect();
    let data = ds(df!("x0" => x0, "x1" => x1, "y" => y).unwrap());
    let tree = DecisionTreeClassifier::new()
        .max_depth(2)
        .class_weight("balanced");
    let mut model = AdaBoostClassifier::new().estimator(tree).n_estimators(4);
    model.fit(&data, "y");
    let (a, b, c): (f64, f64, f64) = (0.533148899872, 0.119202922022, 0.466851100128);
    let want: [f64; 30] = [
        a, b, c, b, c, c, c, b, c, c, c, c, c, b, b, b, c, c, b, c, c, b, b, b, c, c, c, c, c, b,
    ];
    for (got, want) in model.predict_proba(&data).to_list("1").iter().zip(want) {
        assert!((got - want).abs() < 1e-9, "{got} {want}");
    }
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
fn catboost_multiclass_with_no_l2_gives_catboosts_probabilities() {
    // CatBoostClassifier(loss_function="MultiClass", l2_leaf_reg=0, bootstrap_type="No", random_strength=0, iterations=5, depth=2),
    // whose learning rate is then 0.03 (a set l2_leaf_reg turns its automatic rate off). Values
    // without ties, so no split ties either (the softmax hessian is singular at l2 0).
    let x0: Vec<f64> = (0..30).map(|i| f64::from(i * 7 % 30)).collect();
    let x1: Vec<f64> = (0..30)
        .map(|i| f64::from(i * 11 % 30) * 0.37 + 0.01 * f64::from(i))
        .collect();
    let y: Vec<i64> = (0..30).map(|i| i64::from(i % 3)).collect();
    let data = ds(df!("x0" => x0, "x1" => x1, "y" => y).unwrap());
    let mut model = CatBoostClassifier::new()
        .loss_function("MultiClass")
        .l2_leaf_reg(0.0)
        .bootstrap_type("No")
        .random_strength(0.0)
        .iterations(5)
        .depth(2)
        .learning_rate(0.03);
    model.fit(&data, "y");
    let proba = model.predict_proba(&data);
    let want: [[f64; 3]; 2] = [
        [0.375361302914, 0.312315676486, 0.3123230206],
        [0.334768542158, 0.332610591334, 0.332620866508],
    ];
    for (k, class) in ["0", "1", "2"].iter().enumerate() {
        let got: Vec<f64> = proba.to_list(class);
        for (row, want) in [want[0], want[1], want[1], want[1]].iter().enumerate() {
            assert!(
                (got[row] - want[k]).abs() < 1e-8,
                "row {row} class {class}: {} {}",
                got[row],
                want[k]
            );
        }
    }
}

#[test]
fn xgboost_max_bin_counts_value_bins() {
    // XGBoost: max_bin=2 gives one split point, max_bin=3 two (checked with xgboost 3.4.1).
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let data = ds(df!("x" => x.clone(), "y" => x).unwrap());
    for (bins, leaves) in [(2, 2), (3, 3)] {
        let mut model = XGBRegressor::new()
            .max_bin(bins)
            .n_estimators(1)
            .max_depth(2);
        model.fit(&data, "y");
        let mut values: Vec<f64> = model
            .predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        values.dedup();
        assert_eq!(values.len(), leaves, "max_bin {bins}");
    }
}

#[test]
fn a_warm_lasso_zeroes_a_feature_that_became_constant() {
    // scikit-learn: Lasso(alpha=0.01, warm_start=True), fit twice; the second x2 is all 1.
    let x1: Vec<f64> = (0..10).map(f64::from).collect();
    let x2: Vec<f64> = vec![0.0, 2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0, 9.0];
    let y: Vec<f64> = x1.iter().zip(&x2).map(|(a, b)| a + b).collect();
    // `try_train`: `fit` leaves a constant column out (a search or a stack trains directly).
    let mut model = Lasso::new().alpha(0.01).warm_start(true);
    model
        .try_train(
            &ds(df!("x1" => x1.clone(), "x2" => x2, "y" => y).unwrap()),
            "y",
        )
        .unwrap();
    let y: Vec<f64> = x1.iter().map(|a| 1.1 * a - 0.3).collect();
    model
        .try_train(
            &ds(df!("x1" => x1, "x2" => vec![1.0; 10], "y" => y).unwrap()),
            "y",
        )
        .unwrap();
    assert!(
        (model.coef_[0] - 1.09878788).abs() < 1e-6,
        "{:?}",
        model.coef_
    );
    assert_eq!(model.coef_[1], 0.0);
    assert!(
        (model.intercept_ + 0.2945454545454549).abs() < 1e-6,
        "{}",
        model.intercept_
    );
}

#[test]
fn a_prediction_error_display_refuses_text_that_is_no_number() {
    // scikit-learn: np.subtract of "bad" fails; NaN and inf are drawn around (matplotlib skips them).
    let t = Series::new("t".into(), ["1", "bad", "3"]);
    let p = Series::new("p".into(), [1.0, 2.0, 3.0]);
    assert!(
        PredictionErrorDisplay::try_from_predictions(&t, &p, "residual_vs_predicted")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(InvalidOperation(ErrString"#))
    );
}

#[test]
fn mae_of_values_whose_sum_overflows_is_a_number() {
    let t = Series::new("t".into(), [1e308, 1e308]);
    let p = Series::new("p".into(), [0.0, 0.0]);
    assert_eq!(mean_absolute_error(&t, &p), 1e308);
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
fn a_stacking_regressor_refuses_a_classifier() {
    let data = ds(df!("x" => (0..20).map(f64::from).collect::<Vec<f64>>(), "y" => (0..20).map(|i| i64::from(i % 2)).collect::<Vec<i64>>()).unwrap());
    let mut stack = StackingRegressor::new()
        .add("tree", DecisionTreeClassifier::new())
        .cv(2);
    assert!(
        stack
            .try_fit(&data, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "add""#))
    );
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
fn an_absolute_error_leaf_with_no_drawn_row_moves_nothing() {
    // subsample(0.1) of 10 rows draws one: the other leaves have no residual to take a median of.
    let x: Vec<f64> = (0..10).map(f64::from).collect();
    let data = ds(df!("x" => x.clone(), "y" => x).unwrap());
    let mut model = HistGradientBoostingRegressor::new()
        .loss("absolute_error")
        .subsample(0.1)
        .max_iter(3)
        .min_samples_leaf(1);
    model.fit(&data, "y");
    assert!(
        model
            .predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(f64::is_finite)
    );
}

#[test]
fn the_wrappers_take_back_their_own_params() {
    let mut stack = StackingRegressor::new()
        .add("lr", LinearRegression::new())
        .cv(3);
    stack.try_set_params(stack.params()).unwrap();
    let mut stack = StackingClassifier::new().add("tree", DecisionTreeClassifier::new());
    stack.try_set_params(stack.params()).unwrap();
    let mut search = GridSearchCV::new(Ridge::new()).param_grid("alpha", [0.1, 1.0]);
    search.try_set_params(search.params()).unwrap();
    // An unknown key or another model's settings change nothing.
    let mut bad = search.params();
    bad["estimator"]["model"] = "Lasso".into();
    assert!(
        search.try_set_params(bad).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "estimator""#)
        )
    );
    let mut bad = stack.params();
    bad["stack_method"] = "transform".into();
    assert!(stack.try_set_params(bad).is_err_and(|e| {
        format!("{e:?}").starts_with(r#"InvalidSetting { setting: "stack_method""#)
    }));
}

#[test]
fn a_roc_curve_of_a_search_of_ridge_classifiers_takes_the_other_class() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<&str> = (0..20)
        .map(|i| if i * 7 % 13 > 6 { "b" } else { "a" })
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut search = GridSearchCV::new(RidgeClassifier::new())
        .param_grid("alpha", [1.0])
        .cv(2);
    search.fit(&data, "y");
    // A search keeps no classes_: the labels come from y_true, as before.
    assert!(
        RocCurveDisplay::try_from_estimator(&search, &data, "y", "a")
            .map(|f| f.svg())
            .is_ok()
    );
    assert!(
        RocCurveDisplay::try_from_estimator(&search, &data, "y", "c")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Model(UnknownClass { class: "c""#))
    );
}

// The 2026-12-09 report of six bugs.

#[test]
fn two_bags_of_pipelines_on_other_columns_are_two_fits() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("bag_prep_key");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    let mut text: String = "x,z,y\n".into();
    for i in 0..40 {
        text += &format!("{},{},{}\n", i * 7 % 13, i * 5 % 11, 2 * (i * 7 % 13) + 1);
    }
    std::fs::write(&csv, text).unwrap();
    let data: Dataset = read_csv(&csv);
    let on = |column: &str| {
        Pipeline::new(
            ColumnTransformer::new().add(column, &[column], steps![StandardScaler::new()]),
            Ridge::new(),
        )
    };
    let mut by_x = BaggingRegressor::new(on("x"));
    by_x.fit(&data, "y");
    let mut by_z = BaggingRegressor::new(on("z"));
    by_z.fit(&data, "y");
    // A bag of z trained on z: the x bag's run (same Ridge, same rows) is another fit.
    let mut alone = BaggingRegressor::new(on("z"));
    alone.try_train(&data, "y").unwrap();
    assert_eq!(by_z.predict(&data), alone.predict(&data));
    assert_ne!(by_z.predict(&data), by_x.predict(&data));
}

#[test]
fn naming_the_default_positive_label_scores_a_fold_of_negatives_as_the_default() {
    // scikit-learn 1.9.1: f1_score([0, 0], [0, 0], pos_label=1) == 0.0, as without pos_label.
    let y = Series::new("y".into(), [0i64, 0]);
    assert_eq!(f1_score(&y, &y, "1", ""), 0.0);
    assert_eq!(precision_score(&y, &y, "1", ""), 0.0);
    assert_eq!(recall_score(&y, &y, "1", ""), 0.0);
    // Two labels without it stay an error, as in scikit-learn.
    let two = Series::new("y".into(), [0i64, 2]);
    assert!(
        try_f1_score(&two, &two, "1", "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"UnknownClass { class: "1""#))
    );
}

#[test]
fn hill_climbing_on_log_loss_refuses_values_that_are_no_probabilities() {
    let data = ds(df!("m" => [-1.0, 2.0], "y" => [0i64, 1]).unwrap());
    assert!(
        HillClimbing::new()
            .scoring("neg_log_loss")
            .try_fit(&data, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "neg_log_loss""#)
            )
    );
    let data = ds(df!("m" => [0.2, 0.9], "y" => [0i64, 1]).unwrap());
    assert!(
        HillClimbing::new()
            .scoring("neg_log_loss")
            .try_fit(&data, "y")
            .is_ok()
    );
}

#[test]
fn a_dummy_regressor_loads_the_loss_of_the_run_it_loads() {
    let mut a = DummyRegressor::new();
    a.fit(&ds(df!("x" => [0.0, 0.0], "y" => [1.0, 3.0]).unwrap()), "y");
    let mut b = DummyRegressor::new();
    b.fit(&ds(df!("x" => [0.0, 0.0], "y" => [1.0, 9.0]).unwrap()), "y");
    a.try_load(b.learned(), &[], "y").unwrap();
    assert_eq!(a.loss_curve(), b.loss_curve());
    assert_eq!(a.loss_curve(), Some(vec![8.0])); // ½ (4² + 4²) / 2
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

fn first_and_last(model: &dyn Fn(&Dataset) -> Series, data: &Dataset) -> (f64, f64) {
    let p: Vec<f64> = model(data)
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    (p[0], p[p.len() - 1])
}

#[test]
fn boosting_bins_two_floats_whose_mean_is_the_right_one_as_one_value() {
    // The mean of these two floats rounds up to the right one: scikit-learn and LightGBM put
    // both in one bucket and predict 5 on every row.
    let a: f64 = 1.0 + f64::EPSILON;
    let b: f64 = a.next_up();
    assert_eq!((a + b) / 2.0, b);
    let x: Vec<f64> = [vec![a; 20], vec![b; 20]].concat();
    let y: Vec<f64> = [vec![0.0; 20], vec![10.0; 20]].concat();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut hgb = HistGradientBoostingRegressor::new();
    hgb.fit(&data, "y");
    let (low, high) = first_and_last(&|d| hgb.predict(d), &data);
    assert!(
        (low - 5.0).abs() < 1e-12 && (high - 5.0).abs() < 1e-12,
        "{low} {high}"
    );
    let mut lgbm = LGBMRegressor::new();
    lgbm.fit(&data, "y");
    let (low, high) = first_and_last(&|d| lgbm.predict(d), &data);
    assert!(
        (low - 5.0).abs() < 1e-12 && (high - 5.0).abs() < 1e-12,
        "{low} {high}"
    );
}

#[test]
fn xgboost_and_catboost_read_features_as_float32_like_their_files() {
    // 1 and 1 + 1e-9 are one float32: XGBoost and CatBoost (and their saved files) can't part
    // them, so neither does the model here.
    let x: Vec<f64> = (0..20)
        .map(|i| if i % 2 == 0 { 1.0 } else { 1.0 + 1e-9 })
        .collect();
    let y: Vec<f64> = (0..20)
        .map(|i| if i % 2 == 0 { 4.0 } else { 6.0 })
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut cat = CatBoostRegressor::new().iterations(50);
    cat.fit(&data, "y");
    let p = cat.predict(&data);
    assert_eq!(p.get(0).unwrap(), p.get(1).unwrap());
    let mut xgb = XGBRegressor::new().n_estimators(20).min_child_weight(1.0);
    xgb.fit(&data, "y");
    let p = xgb.predict(&data);
    assert_eq!(p.get(0).unwrap(), p.get(1).unwrap());
    // Past float32's range: CatBoost fits it (as inf), so the largest float32 stands in.
    let far = ds(
        df!("x" => [1.0, 2.0, 1e39, 3.0].repeat(5), "y" => [1.0, 2.0, 3.0, 4.0].repeat(5)).unwrap(),
    );
    let mut cat = CatBoostRegressor::new().iterations(2);
    cat.fit(&far, "y");
    assert!(
        cat.predict(&far)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(f64::is_finite)
    );
    XGBRegressor::new().n_estimators(2).fit(&far, "y");
}

#[test]
fn an_ols_summary_of_collinear_features_far_from_zero_matches_the_fit() {
    // statsmodels: R² 0.9367681498829231, params [-9284.464285709, 0.28571431, 0.57142856].
    let x: Vec<f64> = (0..8).map(|i| 10_000.0 + f64::from(i)).collect();
    let z: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
    let y: Vec<f64> = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0]
        .iter()
        .zip(&x)
        .map(|(e, v)| e + 0.5 * v)
        .collect();
    let mut data = ds(df!("x" => x, "z" => z, "y" => y).unwrap());
    data.set_role("x", ColumnRole::Feature);
    data.set_role("z", ColumnRole::Feature);
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let summary = model.summary(&data, "y");
    assert!(
        (summary.rsquared - 0.9367681498829231).abs() < 1e-9,
        "{}",
        summary.rsquared
    );
    let fitted: f64 = r2_score(
        &Series::new("y".into(), data.to_list("y")),
        &model.predict(&data),
    );
    assert!(
        (summary.rsquared - fitted).abs() < 1e-9,
        "{} {fitted}",
        summary.rsquared
    );
    let want: [f64; 3] = [-9284.46428570943, 0.2857143096626018, 0.5714285594541479];
    for (got, want) in summary.params.iter().zip(want) {
        assert!((got - want).abs() < 1e-5, "{:?}", summary.params);
    }
}

#[test]
fn an_ols_summary_of_dummies_of_every_value_keeps_statsmodels_least_norm_answer() {
    // statsmodels: R² 0.08743169398907102, params [3337.5, 1667.75, 1669.75].
    let d1: Vec<f64> = (0..8).map(|i| f64::from(i % 2 == 0)).collect();
    let d2: Vec<f64> = d1.iter().map(|v| 1.0 - v).collect();
    let y: Vec<f64> = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0]
        .iter()
        .enumerate()
        .map(|(i, e)| e + 0.5 * (10_000.0 + i as f64))
        .collect();
    let data = ds(df!("d1" => d1, "d2" => d2, "y" => y).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let summary = model.summary(&data, "y");
    assert!(
        (summary.rsquared - 0.08743169398907102).abs() < 1e-9,
        "{}",
        summary.rsquared
    );
    for (got, want) in summary.params.iter().zip([3337.5, 1667.75, 1669.75]) {
        assert!((got - want).abs() < 1e-6, "{:?}", summary.params);
    }
}

#[test]
fn class_weights_too_small_for_float32_keep_their_ratio() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "a", "b", "b"]).unwrap());
    // scikit-learn: {a: 1e-50, b: 0} gives [1, 0] on every row; {a: 1e-50, b: 1e-60} splits.
    let mut tree = DecisionTreeClassifier::new().class_weight([("a", 1e-50), ("b", 0.0)]);
    tree.fit(&data, "y");
    assert_eq!(tree.predict_proba(&data).to_list("a"), [1.0; 4]);
    let mut tree = DecisionTreeClassifier::new().class_weight([("a", 1e-50), ("b", 1e-60)]);
    tree.fit(&data, "y");
    assert_eq!(tree.predict_proba(&data).to_list("b"), [0.0, 0.0, 1.0, 1.0]);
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
fn accuracy_keeps_integer_labels_past_2_53_apart_from_float_labels() {
    // scikit-learn compares them as float64 and gives 1.0.
    let top: i64 = 1 << 53;
    let truth = Series::new("y".into(), [top + 1]);
    assert_eq!(
        accuracy_score(&truth, &Series::new("p".into(), [top as f64])),
        0.0
    );
    assert_eq!(
        accuracy_score(&truth, &Series::new("p".into(), [(top + 1) as u64])),
        1.0
    );
    assert_eq!(
        accuracy_score(
            &Series::new("y".into(), [1i64, 2]),
            &Series::new("p".into(), [1.0, 2.0])
        ),
        1.0
    );
}

#[test]
fn regression_metrics_subtract_integers_past_2_53_exactly() {
    // scikit-learn casts to float64 first: MSE 0, R² 1. The errors are 1 and 1.
    let top: i64 = 1 << 53;
    let truth = Series::new("y".into(), [top + 1, top + 1]);
    let ints = Series::new("p".into(), [top, top]);
    assert_eq!(mean_squared_error(&truth, &ints), 1.0);
    assert_eq!(mean_absolute_error(&truth, &ints), 1.0);
    assert_eq!(r2_score(&truth, &ints), 0.0);
    assert_eq!(
        mean_squared_error(&truth, &Series::new("p".into(), [top as f64, top as f64])),
        1.0
    );
    let unsigned = Series::new("y".into(), [u64::MAX, u64::MAX - 2]);
    assert_eq!(
        mean_absolute_error(
            &unsigned,
            &Series::new("p".into(), [u64::MAX - 1, u64::MAX - 1])
        ),
        1.0
    );
}

#[test]
fn mae_and_rmse_of_a_difference_past_f64_max_stay_finite() {
    let truth = Series::new("y".into(), [1e308, 0.0, 0.0, 0.0]);
    let pred = Series::new("p".into(), [-1e308, 0.0, 0.0, 0.0]);
    assert_eq!(mean_absolute_error(&truth, &pred), 5e307);
    assert_eq!(root_mean_squared_error(&truth, &pred), 1e308);
    assert!(mean_squared_error(&truth, &pred).is_infinite()); // 5e615 is past f64
}

#[test]
fn a_chart_takes_columns_named_like_its_own_query_columns() {
    let data = ds(df!(
        "__rusmlai_value" => [1.0, 2.0, 2.0, 3.0],
        "__rusmlai_bin" => [1.0, 2.0, 3.0, 4.0],
        "__rusmlai_min" => [4.0, 3.0, 2.0, 1.0],
        "__rusmlai_all" => [1.0, 1.0, 2.0, 2.0],
        "__rusmlai_row" => [Some(1.0), None, Some(2.0), Some(3.0)],
        "__rusmlai_band" => [1.0, 2.0, 3.0, 4.0],
        "g" => ["a", "b", "a", "b"],
        "y" => [1.0, 2.0, 3.0, 4.0]
    )
    .unwrap());
    data.try_plot("__rusmlai_value", "y", "").unwrap().svg();
    data.try_hist("__rusmlai_bin", "", 10).unwrap().svg();
    data.try_boxplot("", "__rusmlai_min", "").unwrap().svg();
    data.try_boxplot("", "__rusmlai_all", "").unwrap().svg();
    data.try_bar("__rusmlai_value", "y", "", "mean")
        .unwrap()
        .svg();
    data.try_heatmap("__rusmlai_value", "g", "", "")
        .unwrap()
        .svg();
    data.try_missing_matrix().unwrap().svg();
}

#[test]
fn a_saved_bag_of_pipelines_loads() {
    let x: Vec<f64> = (0..40).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let mut bag = BaggingRegressor::new(pipe).n_estimators(3);
    bag.fit(&data, "y");
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("audit-bag-of-pipelines.model");
    bag.save(&path);
    let loaded = BaggingRegressor::<Pipeline<LinearRegression>>::load(&path);
    assert_eq!(loaded.predict(&data), bag.predict(&data));
    // A bag of plain models refuses it: its copies hold preprocessing.
    assert!(
        BaggingRegressor::<LinearRegression>::try_load_from(&path).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "estimator""#)
        )
    );
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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
fn axis_limits_cut_curves_and_drop_points_instead_of_pinning_them_to_the_edge() {
    // matplotlib clips to the axes: no point at the edge, no flat run along it.
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0, 100.0]).unwrap());
    let qq: String = data.qqplot("x").ylim(1.0, 4.0).svg();
    assert_eq!(qq.matches("<circle").count(), 4);
    assert_eq!(
        data.stripplot("", "x", "")
            .ylim(1.0, 4.0)
            .svg()
            .matches("<circle")
            .count(),
        4
    );
    let rings = |svg: String| svg.matches("r=\"2.5\" fill=\"none\"").count(); // outliers
    assert_eq!(rings(data.boxplot("", "x", "").svg()), 1);
    assert_eq!(
        rings(data.boxplot("", "x", "").ylim(1.0, 4.0).svg()),
        0,
        "the outlier 100 is past .ylim"
    );
    let peaked = ds(df!("x" => [1.0, 2.0, 2.0, 3.0]).unwrap());
    let kde: String = peaked.kdeplot("x", "").ylim(0.0, 0.1).svg();
    let paths: Vec<&str> = kde
        .split("d=\"M")
        .skip(1)
        .map(|rest| rest.split('"').next().unwrap_or(""))
        .collect();
    assert!(
        !paths.is_empty() && paths.iter().all(|d| d.matches('M').count() == 1),
        "the curve leaves the top and comes back: two pieces"
    );
}

#[test]
fn hist_hue_groups_overlap_in_each_bin() {
    // seaborn's histplot(multiple="layer"): the same bars of two groups at the same place.
    let data = ds(df!("x" => [1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 2.0, 3.0], "g" => ["a", "a", "a", "a", "b", "b", "b", "b"]).unwrap());
    let svg: String = data.hist("x", "g", 3).svg();
    let starts: Vec<&str> = svg
        .split("<path d=\"M ")
        .skip(1)
        .filter_map(|rest| rest.split(',').next())
        .collect();
    assert_eq!(starts.len(), 6);
    let places: std::collections::BTreeSet<&str> = starts.into_iter().collect();
    assert_eq!(places.len(), 3, "{places:?}");
}

/// A CSV of `y = 2x + 1` on 40 rows, read with its cache.
fn line_csv(name: &str) -> Dataset {
    let dir = scratch(name);
    let mut text: String = "x,y\n".into();
    for i in 0..40 {
        text += &format!("{},{}\n", i * 7 % 13, 2 * (i * 7 % 13) + 1);
    }
    std::fs::write(dir.join("data.csv"), text).unwrap();
    read_csv(dir.join("data.csv"))
}

#[test]
fn a_cached_bag_of_pipelines_refits_after_a_role_change() {
    let dir = scratch("audit-bag-roles");
    let mut text: String = "x,z,y\n".into();
    for i in 0..40 {
        text += &format!("{},{},{}\n", i * 7 % 13, i % 2, 2 * (i * 7 % 13) + 1);
    }
    std::fs::write(dir.join("data.csv"), text).unwrap();
    let mut data: Dataset = read_csv(dir.join("data.csv"));
    // x passes through with its role; the inner model leaves an identifier out.
    let prep = ColumnTransformer::new()
        .add("num", &["z"], steps![StandardScaler::new()])
        .remainder("passthrough");
    let pipe = Pipeline::new(prep, LinearRegression::new());
    let mut bag = BaggingRegressor::new(pipe).n_estimators(3);
    data.set_role("x", ColumnRole::Identifier);
    bag.fit(&data, "y");
    let floats = |s: Series| -> Vec<f64> { s.f64().unwrap().into_no_null_iter().collect() };
    let blind: Vec<f64> = floats(bag.predict(&data));
    data.set_role("x", ColumnRole::Feature);
    bag.fit(&data, "y");
    let seeing: Vec<f64> = floats(bag.predict(&data));
    assert_ne!(blind, seeing, "a role change is another fit");
    let y: Vec<f64> = data.to_list("y");
    assert!(
        seeing.iter().zip(&y).all(|(p, t)| (p - t).abs() < 1e-9),
        "{seeing:?}"
    );
}

#[test]
fn a_cache_hit_still_refuses_a_feature_of_another_type() {
    let data: Dataset = line_csv("audit-cache-dtype");
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    // The same counts as a duration hash alike; a fresh fit refuses the column.
    let durations: Dataset = data.assign(&[(
        "x",
        col("x").cast(DataType::Duration(TimeUnit::Microseconds)),
    )]);
    assert!(
        model
            .try_fit(&durations, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"NotNumeric { column: "x""#))
    );
}

#[test]
fn a_tree_refuses_class_and_row_weights_that_leave_no_weight() {
    // scikit-learn fits and gives NaN probabilities; with all row weights 0 it refuses.
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => ["a", "a", "b", "b"]).unwrap());
    let mut tree = DecisionTreeClassifier::new().class_weight([("a", 0.0), ("b", 1.0)]);
    let fitted = tree
        .try_train_weighted(&data, "y", &[1.0, 1.0, 0.0, 0.0])
        .unwrap();
    assert!(fitted.is_err_and(|e| {
        format!("{e:?}").starts_with(r#"InvalidSetting { setting: "class_weight""#)
    }));
    let fitted = tree
        .try_train_weighted(&data, "y", &[1.0, 1.0, 1.0, 0.0])
        .unwrap();
    assert!(fitted.is_ok());
    let proba: Dataset = tree.predict_proba(&data);
    assert!(
        proba
            .columns()
            .iter()
            .flat_map(|c| proba.to_list(c))
            .all(|p| p.is_finite())
    );
    // Histogram boosting multiplies them too (scikit-learn: an internal ValueError).
    let mut boosted = HistGradientBoostingClassifier::new().class_weight([("a", 0.0), ("b", 1.0)]);
    assert!(
        boosted
            .try_train_weighted(&data, "y", &[1.0, 1.0, 0.0, 0.0])
            .unwrap()
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "class_weight""#)
            )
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

/// The `cy` of every dot of `svg`.
fn dots(svg: &str) -> Vec<String> {
    svg.split("<circle")
        .skip(1)
        .filter_map(|c| c.split("cy=\"").nth(1)?.split('"').next().map(String::from))
        .collect()
}

#[test]
fn hidden_hue_groups_leave_strip_and_violin_scales_alone() {
    let both = ds(df!("x" => ["p", "p", "p", "p"], "y" => [1.0, 1.5, 10_000.0, 10_000.0], "g" => ["a", "a", "b", "b"]).unwrap());
    let alone = ds(df!("x" => ["p", "p"], "y" => [1.0, 1.5], "g" => ["a", "a"]).unwrap());
    let strip = |data: &Dataset| dots(&data.stripplot("x", "y", "g").hue_order(&["a"]).svg());
    assert_eq!(strip(&both), strip(&alone));
    // A narrow hidden violin (a tall density) no longer shrinks the shown one.
    let narrow = ds(df!("x" => ["p"; 6], "y" => [1.0, 4.0, 7.0, 4.9, 5.0, 5.1], "g" => ["a", "a", "a", "b", "b", "b"]).unwrap());
    let wide = ds(df!("x" => ["p"; 3], "y" => [1.0, 4.0, 7.0], "g" => ["a"; 3]).unwrap());
    let body = |data: &Dataset| {
        let svg: String = data
            .violinplot("x", "y", "g")
            .hue_order(&["a"])
            .ylim(0.0, 8.0)
            .svg();
        svg.split("<path d=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(body(&narrow), body(&wide));
    // seaborn fits one KDE per group: a far hidden group leaves the shown one as it is alone.
    let far = ds(df!("x" => ["p"; 6], "y" => [1.0, 2.0, 1.5, 2.5, 10_000.0, 12_000.0], "g" => ["a", "a", "a", "a", "b", "b"]).unwrap());
    let near = ds(df!("x" => ["p"; 4], "y" => [1.0, 2.0, 1.5, 2.5], "g" => ["a"; 4]).unwrap());
    let shape = |data: &Dataset| {
        data.violinplot("x", "y", "g")
            .hue_order(&["a"])
            .svg()
            .split("fill-opacity=\"0.7\"")
            .count()
    };
    assert_eq!((shape(&far), shape(&near)), (2, 2), "one body each");
}

#[test]
fn a_violin_of_tiny_values_keeps_its_body() {
    let tiny = ds(df!("y" => [0.0, 1e-16, 2e-16]).unwrap());
    let ones = ds(df!("y" => [0.0, 1.0, 2.0]).unwrap());
    for data in [tiny, ones] {
        assert!(
            data.violinplot("", "y", "")
                .svg()
                .contains("fill-opacity=\"0.7\"")
        );
    }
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
fn catboost_export_keeps_the_label_type() {
    // CatBoost's own files: "Integer" [0, 1], "Boolean" [false, true], "String" ["a", "b"].
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let cases: [(&str, Column, &str); 3] = [
        (
            "Integer",
            Column::new(
                "y".into(),
                (0..20).map(|i| i64::from(i >= 10)).collect::<Vec<i64>>(),
            ),
            "[0,1]",
        ),
        (
            "Boolean",
            Column::new("y".into(), (0..20).map(|i| i >= 10).collect::<Vec<bool>>()),
            "[false,true]",
        ),
        (
            "String",
            Column::new(
                "y".into(),
                (0..20)
                    .map(|i| if i >= 10 { "b" } else { "a" })
                    .collect::<Vec<&str>>(),
            ),
            r#"["a","b"]"#,
        ),
    ];
    for (kind, y, names) in cases {
        let data = ds(DataFrame::new(20, vec![Column::new("x".into(), x.clone()), y]).unwrap());
        let mut model = CatBoostClassifier::new().iterations(3);
        model.fit(&data, "y");
        let path =
            std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("audit-cb-{kind}.json"));
        model.save_model(&path);
        let text: String = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.contains(&format!(r#""class_label_type":"{kind}""#))
                && text.contains(&format!(r#""class_names":{names}"#)),
            "{kind}"
        );
    }
}

#[test]
fn the_precision_recall_display_scores_the_greater_label_by_default() {
    // Its documented rule, that of roc_curve (scikit-learn's display refuses labels 1 and 2).
    let y = Series::new("y".into(), [1i64, 1, 2, 2]);
    let score = Series::new("s".into(), [0.1, 0.2, 0.8, 0.9]);
    let svg: String = PrecisionRecallDisplay::from_predictions(&y, &score, "").svg();
    assert!(
        svg.contains("AP = 1<") || svg.contains("AP = 1.0"),
        "{}",
        &svg[..svg.find("AP = ").map_or(0, |i| i + 12).min(svg.len())]
    );
    assert_eq!(
        PrecisionRecallDisplay::from_predictions(&y, &score, "2").svg(),
        svg
    );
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
fn tiny_class_weights_keep_their_ratio() {
    // 1e-40 and 1e-38 are subnormal or near it as f32: scaled first, they are 0.01 and 1.
    let data = ds(df!("x" => [0.0, 1.0], "y" => ["a", "b"]).unwrap());
    let share = |a: f64, b: f64| {
        let mut tree = DecisionTreeClassifier::new()
            .min_samples_split(3)
            .class_weight([("a", a), ("b", b)]);
        tree.fit(&data, "y");
        tree.predict_proba(&data).to_list("a")[0]
    };
    assert!(
        (share(1e-40, 1e-38) - share(0.01, 1.0)).abs() < 1e-6,
        "{}",
        share(1e-40, 1e-38)
    );
    assert!((share(0.01, 1.0) - 0.01 / 1.01).abs() < 1e-6);
}

#[test]
fn hill_climbing_scores_rmse_past_f64_squares() {
    // RMSE 2e200 and 1e200 both fit; their squares don't.
    let data = ds(df!("y" => [0.0, 0.0], "m1" => [2e200, 2e200], "m2" => [1e200, 1e200]).unwrap());
    let mut hill = HillClimbing::new();
    hill.fit(&data, "y");
    assert_eq!(hill.history_[0].0, "m2");
    assert!(hill.score_.is_finite());
}

#[test]
fn max_models_caps_distinct_models_not_steps() {
    // Two candidates: with max_models(2) the climb still reweights them, as with 3.
    let y: Vec<f64> = (0..8).map(f64::from).collect();
    let data = ds(df!("y" => y.clone(), "a" => y.iter().map(|v| v + 1.0).collect::<Vec<f64>>(), "b" => y.iter().map(|v| v + 1.5).collect::<Vec<f64>>()).unwrap());
    let score = |n: usize| {
        let mut hill = HillClimbing::new().max_models(n);
        hill.fit(&data, "y");
        hill.score_
    };
    assert_eq!(score(2), score(3));
    assert!(score(2) > -0.5, "{}", score(2)); // one step alone reaches 0.75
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
fn a_hist_zoomed_inside_one_fine_bin_keeps_its_rows() {
    let data = ds(df!("x" => [0.0, 1.0]).unwrap());
    let svg: String = data.hist("x", "", 10).xlim(0.0, 0.0001).svg();
    assert!(
        svg.contains("1 rows outside the range"),
        "only 1.0 is outside"
    );
}

#[test]
fn an_eval_set_is_scored_without_the_class_weights() {
    // scikit-learn's X_val without sample_weight_val weighs every row 1.
    let x: Vec<f64> = (0..60).map(|i| f64::from((i * 29) % 71)).collect();
    let y: Vec<i64> = (0..60)
        .map(|i| i64::from((i * 29) % 71 > 50 || i % 9 == 0))
        .collect();
    let train = ds(df!("x" => x, "y" => y).unwrap());
    let eval = ds(df!("x" => [5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 60.0, 65.0], "y" => [0i64, 0, 0, 0, 1, 1, 1, 1]).unwrap());
    let mut model = HistGradientBoostingClassifier::new()
        .class_weight([("0", 1.0), ("1", 10.0)])
        .early_stopping(true)
        .n_iter_no_change(5)
        .min_samples_leaf(5)
        .max_iter(200)
        .learning_rate(0.3);
    model.fit_eval_set(&train, "y", &eval);
    assert!(
        (model.validation_score_[0] + 1.0627500476165395).abs() < 1e-9,
        "{}",
        model.validation_score_[0]
    );
    assert_eq!(model.n_iter_, 11);
    let got: Vec<f64> = model.predict_proba(&eval).to_list("1");
    for (g, w) in got.iter().zip([
        0.01903809079436639,
        0.019032000156874892,
        0.9481565592490789,
    ]) {
        assert!((g - w).abs() < 1e-6, "{got:?}");
    }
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
fn a_pie_shows_the_largest_slices_and_counts_every_other_row() {
    let data = ds(df!("x" => [0i64, 1, 1, 1, 1, 1, 1, 1, 1, 1]).unwrap());
    let svg: String = data.pie("x").top(1).svg();
    assert!(svg.contains("x = 1") && !svg.contains("x = 0"), "{svg}");
    // An inf the chart leaves out is no "Other" slice.
    assert!(
        !ds(df!("x" => [1.0, 1.0, f64::INFINITY]).unwrap())
            .pie("x")
            .svg()
            .contains("Other")
    );
    // 2,000 names, one row each: the cache keeps 1,000, the rest still count.
    let names: Vec<String> = (0..2000).map(|i| format!("n{i:04}")).collect();
    let svg: String = ds(df!("x" => names).unwrap()).pie("x").svg();
    assert!(
        svg.contains("Other\ncount = 1992") || svg.contains("Other&#10;count = 1992"),
        "{}",
        &svg[svg.find("Other").unwrap() - 20..][..80]
    );
}

#[test]
fn a_hidden_hue_group_never_picks_the_bars() {
    let data =
        ds(df!("x" => ["a", "b", "a"], "h" => ["s", "s", "t"], "v" => [1.0, 5.0, 100.0]).unwrap());
    let svg: String = data
        .bar("x", "v", "h", "sum")
        .hue_order(&["s"])
        .sort("value")
        .top(1)
        .svg();
    assert!(svg.contains("x = b") && !svg.contains("x = a"), "{svg}");
}

#[test]
fn a_heatmap_colors_its_ends_apart_however_close() {
    let data = ds(df!("x" => ["a", "b"], "y" => ["r", "r"], "v" => [0.0, 1e-15]).unwrap());
    let svg: String = data.heatmap("x", "y", "v", "mean").svg();
    let fills: Vec<&str> = svg
        .split(r#"rx="6" fill=""#)
        .skip(1)
        .map(|s| &s[..s.find('"').unwrap()])
        .collect();
    assert_eq!(fills.len(), 2, "{svg}");
    assert_ne!(fills[0], fills[1]);
    // The color bar names its top too, beside the cell's own label.
    assert_eq!(svg.matches(">1.00e-15</text>").count(), 2, "{svg}");
    // Spans below any tick step: a subnormal one, and one ulp.
    for (lo, hi) in [(0.0, 5e-324), (1.0, 1.0 + f64::EPSILON)] {
        let svg: String = ds(df!("x" => ["a", "b"], "y" => ["r", "r"], "v" => [lo, hi]).unwrap())
            .heatmap("x", "y", "v", "mean")
            .svg();
        let fills: Vec<&str> = svg
            .split(r#"rx="6" fill=""#)
            .skip(1)
            .map(|s| &s[..s.find('"').unwrap()])
            .collect();
        assert_ne!(fills[0], fills[1], "{lo} {hi}");
    }
}

#[test]
fn a_failed_csv_export_keeps_the_old_file() {
    let path =
        std::env::temp_dir().join(format!("rusmlai-audit-binary-{}.csv", std::process::id()));
    std::fs::write(&path, "a\n1\n").unwrap();
    let mut data = ds(df!("b" => [&b"x"[..]]).unwrap());
    assert!(
        data.try_to_csv(&path)
            .is_err_and(|e| format!("{e:?}").starts_with("Write {"))
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\n1\n");
    // Through a link: the file it points to changes, the link stays a link.
    #[cfg(unix)]
    {
        let link = path.with_extension("link.csv");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&path, &link).unwrap();
        ds(df!("c" => [2i64]).unwrap()).to_csv(&link);
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "c\n2\n");
        let _ = std::fs::remove_file(&link);
    }
    let _ = std::fs::remove_file(&path);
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
fn rows_of_weight_0_leave_a_tree_as_it_was() {
    // scikit-learn's splitter drops them; with 2 quantile buckets they moved the split 5.5 → 6.5.
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    let wide: Vec<f64> = x.iter().copied().chain([100.0, 200.0]).collect();
    let weights: Vec<f32> = [1.0; 10].into_iter().chain([0.0, 0.0]).collect();
    let at6 = ds(df!("x" => [6.0]).unwrap());
    let mut plain = DecisionTreeRegressor::new().max_bins(2);
    plain.fit(&ds(df!("x" => x.clone(), "y" => x.clone()).unwrap()), "y");
    let mut weighed = DecisionTreeRegressor::new().max_bins(2);
    weighed
        .try_train_weighted(
            &ds(df!("x" => wide.clone(), "y" => wide.clone()).unwrap()),
            "y",
            &weights,
        )
        .unwrap()
        .unwrap();
    assert_eq!(weighed.predict(&at6), plain.predict(&at6));
    // The classifier, with labels a up to 6.
    let label = |v: &f64| if *v <= 6.0 { "a" } else { "b" };
    let mut plain = DecisionTreeClassifier::new().max_bins(2);
    plain.fit(
        &ds(df!("x" => x.clone(), "y" => x.iter().map(label).collect::<Vec<&str>>()).unwrap()),
        "y",
    );
    let mut weighed = DecisionTreeClassifier::new().max_bins(2);
    weighed
        .try_train_weighted(
            &ds(
                df!("x" => wide.clone(), "y" => wide.iter().map(label).collect::<Vec<&str>>())
                    .unwrap(),
            ),
            "y",
            &weights,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        weighed.predict_proba(&at6).to_list("a"),
        plain.predict_proba(&at6).to_list("a")
    );
}

#[test]
fn a_kde_group_narrower_than_a_shared_bin_still_draws() {
    let alone: String = ds(df!("x" => [0.0, 1.0], "g" => ["a", "a"]).unwrap())
        .kdeplot("x", "g")
        .svg();
    assert!(alone.contains(">a</text>"));
    let both: String =
        ds(df!("x" => [0.0, 1.0, 10000.0, 10020.0], "g" => ["a", "a", "b", "b"]).unwrap())
            .kdeplot("x", "g")
            .svg();
    assert!(
        both.contains(">a</text>") && both.contains(">b</text>"),
        "{both}"
    );
    let b: String = ds(df!("x" => [10000.0, 10020.0], "g" => ["b", "b"]).unwrap())
        .kdeplot("x", "g")
        .svg();
    assert!(
        both.matches("<path").count() > b.matches("<path").count(),
        "a draws its curve"
    );
}

#[test]
fn a_calibration_chart_always_shows_its_point_and_the_diagonal() {
    // One occupied bin: its point is visible, not an invisible hover target.
    let svg: String = CalibrationDisplay::from_predictions(
        &Series::new("y".into(), [0, 1]),
        &Series::new("p".into(), [0.5, 0.5]),
        5,
        "uniform",
        "",
    )
    .svg();
    assert!(svg.contains(r#"fill-opacity="1""#), "{svg}");
    // Negative rows only: the line of a perfect model is still in view.
    let svg: String = CalibrationDisplay::from_predictions(
        &Series::new("y".into(), [0, 0]),
        &Series::new("p".into(), [0.1, 0.5]),
        2,
        "uniform",
        "",
    )
    .svg();
    assert!(svg.contains("= 0 + 1 ×"), "{svg}");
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
fn a_forest_refuses_class_weights_that_draw_without_end() {
    let data = ds(df!("x" => (0..10).map(f64::from).collect::<Vec<f64>>(), "y" => ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"]).unwrap());
    // scikit-learn draws max_samples × the total class weight (5e20 rows): MemoryError.
    let mut forest = RandomForestClassifier::new()
        .n_estimators(2)
        .class_weight([("a", 1e20), ("b", 1e20)])
        .max_samples(0.5);
    assert!(forest.try_fit(&data, "y").is_err_and(|e| {
        format!("{e:?}").starts_with(r#"InvalidSetting { setting: "max_samples""#)
    }));
    // Weights of 10 draw 50 rows a tree, as scikit-learn.
    let mut forest = RandomForestClassifier::new()
        .n_estimators(2)
        .class_weight([("a", 10.0), ("b", 10.0)])
        .max_samples(0.5);
    forest.fit(&data, "y");
}

#[test]
fn a_boosting_record_with_rounds_past_usize_is_refused_not_a_panic() {
    let data = ds(df!("x" => (0..30).map(f64::from).collect::<Vec<f64>>(), "y" => (0..30).map(|i| ["a", "b", "c"][i % 3]).collect::<Vec<&str>>()).unwrap());
    let mut model = HistGradientBoostingClassifier::new().max_iter(2);
    model.fit(&data, "y");
    let mut weights: Vec<u8> = Vec::new();
    model.write_weights(&mut weights).unwrap();
    let mut learned = model.learned();
    learned["n_iter_"] = serde_json::json!(usize::MAX / 2);
    assert!(
        HistGradientBoostingClassifier::new()
            .try_load(learned, &weights, "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("6 trees for 9223372036854775807 rounds o"#))
    );
}

#[test]
fn a_small_feature_beside_a_large_one_keeps_its_coefficient() {
    // 630,000 rows: an income in dollars (std 5.8e4) and a 0/1 flag. Their Gram eigenvalues
    // differ by 7.5e-11, under the old cut of rows × ε of the largest one, which dropped the flag.
    let n: usize = 630_000;
    let income: Vec<f64> = (0..n).map(|i| ((i * 7919) % 200_003) as f64).collect();
    let flag: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from((i * 31) % 7 < 3)))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 3.0 * flag[i] + 1e-4 * income[i] + ((i * 13) % 17) as f64 / 17.0)
        .collect();
    let data = ds(df!("income" => income, "flag" => flag, "y" => y).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    assert!((model.coef_[1] - 3.0).abs() < 0.01, "{:?}", model.coef_);
    let summary = model.summary(&data, "y");
    assert!(
        (summary.params[2] - 3.0).abs() < 0.01,
        "{:?}",
        summary.params
    );
    // The logistic Newton step had the same cut, on x1 of std 6e5 beside x2 of std 1.
    let n: usize = 10_000;
    let x1: Vec<f64> = (0..n)
        .map(|i| ((i * 7919) % 10_007) as f64 * 200.0 - 1e6)
        .collect();
    let x2: Vec<f64> = (0..n)
        .map(|i| ((i * 31) % 101) as f64 / 29.0 - 1.7)
        .collect();
    let y: Vec<i64> = (0..n)
        .map(|i| i64::from(x2[i] + ((i * 13) % 17) as f64 / 40.0 - 0.2 > 0.0))
        .collect();
    let data = ds(df!("x1" => x1, "x2" => x2, "y" => y.clone()).unwrap());
    let mut model = LogisticRegression::new();
    model.fit(&data, "y");
    let accuracy: f64 = accuracy_score(&Series::new("y".into(), y), &model.predict(&data));
    assert!(
        accuracy > 0.95,
        "{accuracy} {:?} {:?}",
        model.coef_,
        model.intercept_
    );
}

#[test]
fn the_ols_summary_of_a_far_off_target_keeps_its_slope() {
    // y ≈ 1e15: Xcᵀy is Xcᵀ(y − ȳ) plus ȳ times the rounding of Σ(x − x̄), which swamped it.
    let x: Vec<f64> = (1..=7).map(|i| 1e6 + 0.1 * f64::from(i)).collect();
    let y: Vec<f64> = (1..=7).map(|i| 1e15 + f64::from(i)).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let summary = model.summary(&data, "y");
    assert!(
        (summary.params[1] - 10.0).abs() < 1e-3,
        "{:?}",
        summary.params
    );
    assert!(summary.rsquared > 0.999, "{}", summary.rsquared);
}

#[test]
fn a_ridge_classifier_ignores_far_rows_of_weight_0() {
    // Two rows of weight 0 at 1e10 moved the plain mean, and the weighted Gram cancelled to 0.
    let x: Vec<f64> = (0..20).map(|i| f64::from(i % 10)).collect();
    let y: Vec<&str> = x.iter().map(|v| if *v < 5.0 { "b" } else { "c" }).collect();
    let near = ds(df!("x" => x.clone(), "y" => y.clone()).unwrap());
    let mut plain = RidgeClassifier::new();
    plain.fit(&near, "y");
    let far = ds(df!("x" => x.iter().copied().chain([1e10, 1e10]).collect::<Vec<f64>>(), "y" => y.iter().copied().chain(["b", "c"]).collect::<Vec<&str>>()).unwrap());
    let weights: Vec<f32> = [1.0; 20].into_iter().chain([0.0, 0.0]).collect();
    let mut weighed = RidgeClassifier::new();
    weighed
        .try_train_weighted(&far, "y", &weights)
        .unwrap()
        .unwrap();
    assert!(
        (weighed.coef_[0][0] - plain.coef_[0][0]).abs() < 1e-9,
        "{:?} {:?}",
        weighed.coef_,
        plain.coef_
    );
    assert!(
        (weighed.intercept_[0] - plain.intercept_[0]).abs() < 1e-9,
        "{:?} {:?}",
        weighed.intercept_,
        plain.intercept_
    );
}

#[test]
fn a_regression_tree_splits_a_target_far_from_0() {
    // A spread of 25 at 1e8: Σy²/n − mean² rounds by about 2, and the old rule read 35 as noise.
    let data =
        ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [1e8, 1e8, 1e8 + 10.0, 1e8 + 10.0]).unwrap());
    let mut tree = DecisionTreeRegressor::new();
    tree.fit(&data, "y");
    assert_eq!(
        tree.predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<f64>>(),
        [1e8, 1e8, 1e8 + 10.0, 1e8 + 10.0]
    );
    // The forest's out-of-bag R² reads the same target.
    let x: Vec<f64> = (0..60).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|v| 1e8 + 10.0 * f64::from(u8::from(*v >= 30.0)))
        .collect();
    let mut forest = RandomForestRegressor::new()
        .n_estimators(20)
        .oob_score(true);
    forest.fit(&ds(df!("x" => x, "y" => y).unwrap()), "y");
    assert!(forest.oob_score_.unwrap() > 0.9, "{:?}", forest.oob_score_);
    // Values whose squares overflow are refused, not one leaf.
    let huge = ds(df!("x" => [1.0, 2.0], "y" => [-1e155, 1e155]).unwrap());
    assert!(
        DecisionTreeRegressor::new()
            .try_fit(&huge, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "target""#))
    );
}

#[test]
fn a_search_inside_folds_refits_out_of_the_model_cache() {
    let dir = scratch("search-in-folds");
    let csv = dir.join("train.csv");
    let mut text: String = "x,y\n".into();
    for i in 0..30 {
        text += &format!("{},{}\n", i * 7 % 13, 2 * (i * 7 % 13) + i % 3);
    }
    std::fs::write(&csv, text).unwrap();
    let data: Dataset = read_csv(&csv);
    let search = GridSearchCV::new(Ridge::new())
        .param_grid("alpha", [0.1, 5.0])
        .cv(2);
    cross_val_score(&search, &data, "y", 3, "r2");
    // The folds' refits trained in the folds: no run in the CSV's model cache.
    assert!(!dir.join("metadata/train.models.jsonl").exists());
    let mut search = search;
    search.fit(&data, "y");
    assert!(
        dir.join("metadata/train.models.jsonl").exists(),
        "the plain fit's refit is cached"
    );
}

#[test]
fn regression_metrics_stay_exact_for_integers_past_2_53_on_any_row() {
    let big: i64 = 1 << 53;
    let y_true = Series::new("t".into(), [0, big + 1]);
    let y_pred = Series::new("p".into(), [0, big + 2]);
    assert_eq!(mean_absolute_error(&y_true, &y_pred), 0.5);
    assert_eq!(mean_squared_error(&y_true, &y_pred), 0.5);
}

#[test]
fn a_two_row_boosting_node_splits_where_its_library_does() {
    // Left node: x2 = 0 and 2 (bucket 1 empty there). scikit-learn splits after the left row's
    // bucket (0.5), LightGBM before the right row's (1.5); the shortcut split at 1.
    let data = ds(df!("x1" => [0.0, 0.0, 1.0, 1.0], "x2" => [0.0, 2.0, 1.0, 3.0], "y" => [0.0, 10.0, 100.0, 110.0]).unwrap());
    let at = ds(df!("x1" => [0.0, 0.0, 1.0, 1.0], "x2" => [0.75, 1.25, 1.5, 2.5]).unwrap());
    let near =
        |got: Vec<f64>, want: [f64; 4]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9);
    let mut sk = HistGradientBoostingRegressor::new()
        .max_iter(1)
        .learning_rate(1.0)
        .min_samples_leaf(1)
        .l2_regularization(0.0)
        .early_stopping(false);
    sk.fit(&data, "y");
    let got: Vec<f64> = sk.predict(&at).f64().unwrap().into_no_null_iter().collect();
    assert!(near(got.clone(), [10.0, 10.0, 100.0, 110.0]), "{got:?}");
    let mut lgbm = LGBMRegressor::new()
        .n_estimators(1)
        .learning_rate(1.0)
        .min_child_samples(1)
        .min_data_in_bin(1)
        .min_child_weight(0.0)
        .reg_lambda(0.0);
    lgbm.fit(&data, "y");
    let got: Vec<f64> = lgbm
        .predict(&at)
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert!(near(got.clone(), [0.0, 0.0, 100.0, 100.0]), "{got:?}");
}

#[test]
fn an_eval_set_loss_has_no_class_weight_of_the_objective() {
    // XGBoost and LightGBM score the eval set without scale_pos_weight / is_unbalance.
    let x: Vec<f64> = (0..80).map(|i| f64::from(i * 37 % 41)).collect();
    let y: Vec<i64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| i64::from(*v + f64::from(i as u8 % 7) > 30.0))
        .collect();
    let all = ds(df!("x" => x, "y" => y).unwrap());
    let (train, eval): (Dataset, Dataset) = (all.iloc(0..60), all.iloc(60..80));
    let eval_y: Series = eval
        .dataframe()
        .column("y")
        .unwrap()
        .as_materialized_series()
        .clone();
    let mut xgb = XGBClassifier::new().n_estimators(5).scale_pos_weight(3.0);
    xgb.fit_eval_set(&train, "y", &eval);
    let loss: f64 = log_loss(&eval_y, &xgb.predict_proba(&eval.select(&["x"])));
    assert!(
        (-xgb.validation_score_.last().unwrap() - loss).abs() < 1e-6,
        "{:?} {loss}",
        xgb.validation_score_
    );
    let mut lgbm = LGBMClassifier::new().n_estimators(5).is_unbalance(true);
    lgbm.fit_eval_set(&train, "y", &eval);
    let loss: f64 = log_loss(&eval_y, &lgbm.predict_proba(&eval.select(&["x"])));
    assert!(
        (-lgbm.validation_score_.last().unwrap() - loss).abs() < 1e-6,
        "{:?} {loss}",
        lgbm.validation_score_
    );
}

#[test]
fn an_empty_eval_set_or_a_weightless_held_out_set_is_refused() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let data = ds(df!("x" => x.clone(), "y" => x).unwrap());
    let empty: Dataset = data.iloc(0..0);
    assert!(CatBoostRegressor::new().iterations(3).try_fit_eval_set(&data, "y", &empty).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "eval_set""#)));
    assert!(HistGradientBoostingRegressor::new().max_iter(3).try_fit_eval_set(&data, "y", &empty).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "eval_set""#)));
    assert!(XGBRegressor::new().n_estimators(3).try_fit_eval_set(&data, "y", &empty).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "eval_set""#)));
    // Only row 0 weighs: the rows held out to stop early weigh nothing, and their loss was NaN.
    let weights: Vec<f32> = (0..40).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut model = HistGradientBoostingRegressor::new()
        .max_iter(5)
        .early_stopping(true);
    if model
        .try_train_weighted(&data, "y", &weights)
        .is_some_and(|done| done.is_ok())
    {
        assert!(
            model
                .validation_score_
                .iter()
                .chain(&model.train_score_)
                .all(|v| v.is_finite()),
            "{:?}",
            model.validation_score_
        );
    }
}

#[test]
fn class_weights_times_row_weights_past_f32_keep_the_probabilities() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "a", "b", "b"]).unwrap());
    let mut plain = DecisionTreeClassifier::new().class_weight([("a", 1e30), ("b", 1.0)]);
    plain.fit(&data, "y");
    let mut weighed = DecisionTreeClassifier::new().class_weight([("a", 1e30), ("b", 1.0)]);
    weighed
        .try_train_weighted(&data, "y", &[1e20; 4])
        .unwrap()
        .unwrap();
    assert_eq!(
        weighed.predict_proba(&data.select(&["x"])).to_list("a"),
        plain.predict_proba(&data.select(&["x"])).to_list("a")
    );
    // And under: 1e-30 × 1e-20 was 0 in f32, which dropped class a. Its share of 1e-30 is under
    // scikit-learn's impurity ε too, so the root is a leaf there as here.
    let mut tiny = DecisionTreeClassifier::new().class_weight([("a", 1e-30), ("b", 1.0)]);
    tiny.try_train_weighted(&data, "y", &[1e-20; 4])
        .unwrap()
        .unwrap();
    let a: Vec<f64> = tiny.predict_proba(&data.select(&["x"])).to_list("a");
    assert!(a.iter().all(|p| (p / 1e-30 - 1.0).abs() < 1e-6), "{a:?}");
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
fn a_saved_model_without_its_target_is_refused() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [2.0, 4.0, 6.0]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let path = scratch("no-target").join("model.rusmlai");
    model.save(&path);
    let bytes: Vec<u8> = std::fs::read(&path).unwrap();
    let len: usize = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    let mut head: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    head.as_object_mut().unwrap().remove("target");
    let head: Vec<u8> = serde_json::to_vec(&head).unwrap();
    let mut out: Vec<u8> = bytes[..12].to_vec();
    out.extend((head.len() as u64).to_le_bytes());
    out.extend(head);
    out.extend(&bytes[20 + len..]);
    std::fs::write(&path, out).unwrap();
    assert!(
        LinearRegression::try_load_from(&path)
            .is_err_and(|e| e.to_string().contains("it names no target"))
    );
}

#[test]
fn a_search_reaches_a_stacked_model_named_with_a_slash_or_a_tilde() {
    let x: Vec<f64> = (0..30).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| 2.0 * v + f64::from(i as u8 % 3))
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let stack = StackingRegressor::new()
        .add("rf/1", Ridge::new())
        .add("a~b", Ridge::new());
    let mut search = GridSearchCV::new(stack)
        .param_grid("rf/1__alpha", [0.1, 5.0])
        .param_grid("a~b__alpha", [1.0])
        .cv(2);
    search.fit(&data, "y");
    // The two alphas reached the model: they score apart.
    let scores: Vec<f64> = search.cv_results_.to_list("mean_test_score");
    assert!(scores[0] != scores[1], "{scores:?}");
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
fn precision_reads_a_pos_label_in_the_type_the_labels_take() {
    // Int64 past 2^53 beside float predictions: the labels are Int64, and "0" is the label 0,
    // not the float 0.0 its own value fits.
    let big: i64 = (1 << 53) + 1;
    let y_true = Series::new("t".into(), [0, big, 0, big]);
    let y_pred = Series::new("p".into(), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(precision_score(&y_true, &y_pred, "0", "binary"), 0.5);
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
fn settings_whose_numbers_overflow_are_refused() {
    let data = ds(df!("x" => (0..20).map(f64::from).collect::<Vec<f64>>(), "y" => (0..20).map(|i| ["a", "b"][usize::from(i % 7 < 3)]).collect::<Vec<&str>>()).unwrap());
    // AdaBoost: a vote of inf gave NaN probabilities and importances (scikit-learn too).
    // One row of 20 on the wrong side: ln(19) × 1e308 is inf.
    let split = ds(df!("x" => (0..20).map(f64::from).collect::<Vec<f64>>(), "y" => (0..20).map(|i| ["a", "b"][usize::from(i < 10 || i == 15)]).collect::<Vec<&str>>()).unwrap());
    assert!(
        AdaBoostClassifier::new()
            .learning_rate(1e308)
            .try_fit(&split, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "learning_rate""#)
            )
    );
    // Logistic: 1 / (C × rows) of a subnormal C is inf, and the loss NaN.
    assert!(
        LogisticRegression::new()
            .C(1e-320)
            .try_fit(&data, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "C""#))
    );
    // XGBoost's file holds its start as float32: 1e39 was written "[inf]", which XGBoost can't read.
    let numbers = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    let mut model = XGBRegressor::new().n_estimators(2).base_score(1e39);
    model.fit(&numbers, "y");
    assert!(
        model
            .try_save_model(scratch("xgb-inf").join("model.json"))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "base_score""#)
            )
    );
}

#[test]
fn a_violin_or_box_wholly_outside_ylim_draws_nothing() {
    let data = ds(
        df!("x" => ["a", "a", "a", "b", "b", "b"], "y" => [1.0, 2.0, 3.0, 10.0, 11.0, 12.5])
            .unwrap(),
    );
    let svg: String = data.violinplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(!svg.contains(r#"d=" Z""#), "an empty path");
    assert!(!svg.contains("x = a\n"), "a's inner box sat on the edge");
    let svg: String = data.boxplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(!svg.contains("x = a\n"), "a's box sat on the edge");
    // An outlier of a hidden box that lies inside `.ylim` still shows, as in matplotlib.
    let y: Vec<f64> = [1.0, 2.0, 2.0, 2.0, 3.0, 9.0]
        .into_iter()
        .chain([10.0, 11.0, 12.5])
        .collect();
    let data = ds(df!("x" => ["a", "a", "a", "a", "a", "a", "b", "b", "b"], "y" => y).unwrap());
    let svg: String = data.boxplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(
        !svg.contains("x = a\n") && svg.contains("<title>y = 9</title>"),
        "{svg}"
    );
}

#[test]
fn hue_groups_left_out_do_not_sort_or_pick() {
    // Shown group p: b (2) above a (1). The hidden q's 100 made a the top.
    let data = ds(df!("x" => ["a", "a", "b", "b"], "h" => ["p", "q", "p", "q"], "y" => [1.0, 100.0, 2.0, 3.0]).unwrap());
    for svg in [
        data.boxplot("x", "y", "h")
            .hue_order(&["p"])
            .sort("value")
            .top(1)
            .svg(),
        data.stripplot("x", "y", "h")
            .hue_order(&["p"])
            .sort("value")
            .top(1)
            .svg(),
    ] {
        assert!(svg.contains("x = b\n") && !svg.contains("x = a\n"), "{svg}");
    }
}

#[test]
fn model_charts_keep_integer_labels_and_residuals_exact() {
    use rusmlai::plot::model::{PredictionErrorDisplay, RocCurveDisplay};
    let big: i64 = 1 << 53;
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0], "y" => [big, big, big, big, big + 1, big + 1, big + 1, big + 1]).unwrap());
    let mut model = RidgeClassifier::new();
    model.fit(&data, "y");
    // The smaller class ranks by the negative of the greater one's decision function.
    let svg: String = RocCurveDisplay::from_estimator(&model, &data, "y", &big.to_string()).svg();
    assert!(svg.contains(">AUC = 1<"), "{svg}");
    // Residuals of ±1 past i64::MAX.
    let t = Series::new("t".into(), [u64::MAX, u64::MAX - 1]);
    let p = Series::new("p".into(), [u64::MAX - 1, u64::MAX]);
    let svg: String =
        PredictionErrorDisplay::from_predictions(&t, &p, "residual_vs_predicted").svg();
    assert!(svg.contains("(actual - predicted) = -1<"), "{svg}");
}

#[test]
fn a_constant_qq_line_outside_ylim_is_not_drawn() {
    let data = ds(df!("y" => [5.0, 5.0, 5.0, 5.0]).unwrap());
    assert!(!data.qqplot("y").ylim(10.0, 20.0).svg().contains("normal: "));
}

#[test]
fn pairplot_of_no_complete_row_is_an_empty_result_and_draws_narrow_groups() {
    let data = ds(df!("x" => [Some(1.0), None], "z" => [None, Some(2.0)]).unwrap());
    assert!(matches!(
        data.try_pairplot(&[], ""),
        Err(rusmlai::plot::error::PlotError::EmptyResult(_))
    ));
    // q lies in one of the 256 bins of the shared range [0, 1000].
    let x: Vec<f64> = (0..20)
        .map(|i| f64::from(i) * 50.0)
        .chain([500.0, 500.001, 500.002])
        .collect();
    let h: Vec<&str> = (0..23).map(|i| if i < 20 { "p" } else { "q" }).collect();
    let z: Vec<f64> = (0..23).map(f64::from).collect();
    let data = ds(df!("x" => x, "z" => z, "h" => h).unwrap());
    let svg: String = data.pairplot(&["x", "z"], "h").svg();
    // Its curve, not a flat line on the panel's floor.
    let at: usize = svg.find("density of x\nh = q").expect("q's curve");
    let start: usize = at + svg[at..].find("d=\"").unwrap() + 3;
    let path: &str = &svg[start..start + svg[start..].find('"').unwrap()];
    let ys: Vec<f64> = path
        .split(['L', 'M'])
        .skip(1)
        .filter_map(|p| p.trim().split(',').nth(1)?.trim().parse().ok())
        .collect();
    let (low, high) = ys
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &y| (a.min(y), b.max(y)));
    assert!(high - low > 50.0, "{path}");
}

#[test]
fn hist_bins_the_rows_it_draws_and_ticks_apart() {
    // The 1e6 row has no hue, so it is not drawn: it set the range all the same.
    let x: Vec<f64> = (0..11)
        .map(|i| 1.0 + f64::from(i) / 10.0)
        .chain([1e6])
        .collect();
    let h: Vec<Option<&str>> = (0..12).map(|i| (i < 11).then_some("p")).collect();
    let data = ds(df!("x" => x, "h" => h).unwrap());
    assert!(data.hist("x", "h", 10).svg().contains("x = 1.10 to 1.20"));
    let data = ds(df!("x" => [100.0, 100.0005, 100.001]).unwrap());
    assert!(data.hist("x", "", 10).svg().contains(">100.0010</text>"));
    // `.xlim(0, f64::MAX)` drew a tick "inf".
    let data = ds(df!("x" => [1.0, 2.0], "y" => [1.0, 2.0]).unwrap());
    assert!(
        !data
            .scatter("x", "y", "")
            .xlim(0.0, f64::MAX)
            .svg()
            .contains(">inf<")
    );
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
fn scoring_a_cached_model_does_not_repeat_the_fit_warning() {
    let dir = scratch("audit-score-quiet");
    let rows: Vec<String> = (0..60)
        .map(|i| format!("{i},{},{}", i % 7, (i % 7) * 2))
        .collect();
    std::fs::write(
        dir.join("t.csv"),
        format!("zq_id,x,y\n{}\n", rows.join("\n")),
    )
    .unwrap();
    let data: Dataset = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let _ = take_warnings();
    model.score(&data, "y");
    let again: Vec<String> = take_warnings()
        .into_iter()
        .filter(|w| w.contains("zq_id"))
        .collect();
    assert!(again.is_empty(), "{again:?}");
}

#[test]
fn a_duration_column_charts_and_encodes() {
    // An Excel duration column: Polars casts none to text, so charts and encoders must not.
    let micros = Series::new("lap".into(), [90_000_000i64, 120_000_000, 90_000_000])
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let data = ds(DataFrame::new(
        3,
        vec![micros.into(), Column::new("t".into(), [1.0, 2.0, 3.0])],
    )
    .unwrap());
    assert!(data.countplot("lap", "").svg().contains("<svg"));
    assert!(data.bar("lap", "t", "", "").svg().contains("<svg"));
    let mut encoder = OrdinalEncoder::new();
    let coded: Dataset = encoder.fit_transform(&data.select(&["lap"]));
    assert_eq!(coded.to_list("lap"), [0.0, 1.0, 0.0]);
    let mut hot = OneHotEncoder::new();
    assert_eq!(hot.fit_transform(&data.select(&["lap"])).width(), 2);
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
fn lightgbm_refuses_what_lightgbm_refuses() {
    // LightGBM 4.7.0: "Cannot set is_unbalance and scale_pos_weight at the same time", and
    // poisson_max_delta_step must be above 0.
    let data =
        ds(df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y" => [0i64, 0, 0, 1, 1, 1]).unwrap());
    let both = std::panic::catch_unwind(|| {
        LGBMClassifier::new()
            .is_unbalance(true)
            .scale_pos_weight(2.0)
    });
    assert!(
        both.unwrap_err()
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("scale_pos_weight"))
    );
    let late = std::panic::catch_unwind(|| {
        LGBMClassifier::new()
            .scale_pos_weight(2.0)
            .is_unbalance(true)
    });
    assert!(
        late.unwrap_err()
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("is_unbalance"))
    );
    LGBMClassifier::new()
        .is_unbalance(true)
        .scale_pos_weight(1.0)
        .n_estimators(2)
        .fit(&data, "y");
    for step in [0.0, -1.0] {
        let bad = std::panic::catch_unwind(|| {
            LGBMRegressor::new()
                .objective("poisson")
                .poisson_max_delta_step(step)
        });
        assert!(
            bad.unwrap_err()
                .downcast_ref::<String>()
                .is_some_and(|m| m.contains("poisson_max_delta_step")),
            "{step}"
        );
    }
}

#[test]
fn xgboost_takes_any_base_score_with_three_classes() {
    // xgboost 3.4.1: XGBClassifier(base_score=2.0) on three classes fits, and its probabilities
    // are those of base_score=0.3 (a softmax does not move with a constant start).
    let x: Vec<f64> = (0..30).map(f64::from).collect();
    let y: Vec<i64> = (0..30).map(|i| i64::from(i % 3)).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut wide = XGBClassifier::new().n_estimators(3).base_score(2.0);
    wide.fit(&data, "y");
    let mut small = XGBClassifier::new().n_estimators(3).base_score(0.3);
    small.fit(&data, "y");
    let (a, b) = (wide.predict_proba(&data), small.predict_proba(&data));
    for column in a.columns() {
        for (p, q) in a.to_list(&column).iter().zip(b.to_list(&column)) {
            assert!((p - q).abs() < 1e-6, "{column}: {p} {q}");
        }
    }
    // Two classes still refuse it: the logistic loss needs a probability.
    let binary = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0i64, 0, 1, 1]).unwrap());
    assert!(
        XGBClassifier::new()
            .base_score(2.0)
            .try_fit(&binary, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "base_score""#)
            )
    );
}

#[test]
fn a_logistic_cv_scores_with_its_own_scoring() {
    // scikit-learn: LogisticRegressionCV(scoring="neg_log_loss").score is that scorer's value.
    let x: Vec<f64> = (0..40)
        .map(|i| f64::from(i % 10) + f64::from(i) * 0.01)
        .collect();
    let y: Vec<i64> = (0..40)
        .map(|i| i64::from(i % 10 > 4 || i % 7 == 0))
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut model = LogisticRegressionCV::new()
        .cv(2)
        .scoring("neg_log_loss")
        .Cs([1.0]);
    model.fit(&data, "y");
    let log: f64 = -log_loss(
        data.dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series(),
        &model.predict_proba(&data),
    );
    assert_eq!(model.score(&data, "y"), log);
    let accuracy: f64 = accuracy_score(
        data.dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series(),
        &model.predict(&data),
    );
    assert_ne!(model.score(&data, "y"), accuracy);
}

/// 60 rows over three lap times: Polars' streaming group_by panics on a duration key of 40 rows
/// or more, so every group-by on a time column goes through its integers (`time_keys`).
fn laps() -> Dataset {
    let micros: Vec<i64> = (0..60)
        .map(|i| [90_000_000i64, 120_000_000, 150_000_000][i % 3])
        .collect();
    let lap = Series::new("lap".into(), micros)
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let group: Vec<&str> = (0..60)
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    let value: Vec<f64> = (0..60).map(f64::from).collect();
    ds(DataFrame::new(
        60,
        vec![
            lap.into(),
            Column::new("g".into(), group),
            Column::new("v".into(), value),
        ],
    )
    .unwrap())
}

#[test]
fn pivot_table_and_charts_group_by_a_long_duration_column() {
    let data = laps();
    let table = data.pivot_table("v", "lap", "g", "mean");
    assert_eq!(table.height(), 3);
    assert_eq!(table.dtypes()[0], "duration[μs]");
    assert!(data.heatmap("lap", "g", "v", "mean").svg().contains("<svg"));
    assert!(data.bar("lap", "v", "g", "mean").svg().contains("<svg"));
    assert!(data.countplot("lap", "g").svg().contains("<svg"));
    assert!(data.pie("lap").svg().contains("<svg"));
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
fn a_loaded_forest_or_adaboost_of_no_trees_is_refused() {
    let x: Vec<f64> = (0..30).map(f64::from).collect();
    let y: Vec<i64> = (0..30).map(|i| i64::from(i >= 15)).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut forest = RandomForestClassifier::new().n_estimators(3);
    forest.fit(&data, "y");
    let mut again = RandomForestClassifier::new();
    assert!(again.try_load(forest.learned(), &[], "y").is_err_and(|e| {
        format!("{e:?}").starts_with(r#"Learned(Error("no tree in the weights file"#)
    }));
    let mut regressor = RandomForestRegressor::new().n_estimators(3);
    regressor.fit(&data, "y");
    assert!(
        RandomForestRegressor::new()
            .try_load(regressor.learned(), &[], "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Learned(Error("no tree in the weights file"#)
            )
    );
    let mut ada = AdaBoostClassifier::new().n_estimators(3);
    ada.fit(&data, "y");
    assert!(
        AdaBoostClassifier::new()
            .try_load(ada.learned(), &[], "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Learned(Error("no tree in the weights file"#)
            )
    );
}

#[test]
fn huge_targets_do_not_turn_into_nan() {
    // The squares of values near 1e160 overflow: a target encoder gave every category the
    // prior (scikit-learn too: 0 / 0), CatBoost NaN importances; a dummy lost its loss on reload.
    let n: usize = 20;
    let c: Vec<&str> = (0..n).map(|i| if i % 2 == 0 { "a" } else { "b" }).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1e160 } else { 2e160 })
        .collect();
    let data = ds(df!("c" => c, "y" => y.clone()).unwrap());
    let mut encoder = TargetEncoder::new().target_type("continuous");
    let out = encoder
        .try_fit_with_target(
            &data.select(&["c"]),
            data.dataframe()
                .column("y")
                .unwrap()
                .as_materialized_series(),
        )
        .unwrap()
        .unwrap();
    let encoded: Vec<f64> = out.to_list("c");
    assert!(
        (encoded[0] / 1.0e160 - 1.0).abs() < 0.2 && (encoded[1] / 2.0e160 - 1.0).abs() < 0.2,
        "{encoded:?}"
    );
    assert_ne!(encoded[0], encoded[1]);

    let x: Vec<f64> = (0..n).map(|i| f64::from(i as u32)).collect();
    let wide = ds(df!("x" => x, "y" => y).unwrap());
    let error = CatBoostRegressor::new().iterations(2).try_fit(&wide, "y");
    assert!(
        error.is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "target""#))
    );

    let two = ds(df!("x" => [1.0, 2.0], "y" => [0.0, 1e200]).unwrap());
    let mut dummy = DummyRegressor::new();
    dummy.fit(&two, "y");
    assert_eq!(dummy.loss_curve(), Some(vec![f64::INFINITY]));
    let mut loaded = DummyRegressor::new();
    loaded.try_load(dummy.learned(), &[], "y").unwrap();
    assert_eq!(loaded.loss_curve(), Some(vec![f64::INFINITY]));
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
fn a_loaded_cv_model_checks_what_it_reads() {
    let x: Vec<f64> = (0..40)
        .map(|i| f64::from(i % 10) + f64::from(i) * 0.01)
        .collect();
    let y: Vec<i64> = (0..40)
        .map(|i| i64::from(i % 10 > 4 || i % 7 == 0))
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut logistic = LogisticRegressionCV::new().cv(2).Cs([0.5, 1.0]);
    logistic.fit(&data, "y");
    let mut learned = logistic.learned();
    // A fold that scored nothing is written as null, and reads back as NaN.
    learned["scores_"][0][0] = serde_json::Value::Null;
    let mut back = LogisticRegressionCV::new().cv(2).Cs([0.5, 1.0]);
    let weights: Vec<u8> = Vec::new();
    back.try_load(learned.clone(), &weights, "y").unwrap();
    assert!(back.scores_[0][0].is_nan());
    // An iteration row of another length than Cs_ is refused.
    learned["n_iter_"][0] = serde_json::json!([1]);
    assert!(
        LogisticRegressionCV::new()
            .try_load(learned, &weights, "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("2 values of C and a score grid of 2 fold"#))
    );

    let mut ridge = RidgeCV::new();
    ridge.fit(&data, "y");
    for alpha in [0.0, -1.0] {
        let mut learned = ridge.learned();
        learned["alpha_"] = serde_json::json!(alpha);
        assert!(
            RidgeCV::new()
                .try_load(learned, &[], "y")
                .is_err_and(|e| format!("{e:?}").starts_with(r#"Learned(Error("alpha_"#)),
            "{alpha}"
        );
    }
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
fn numeric_categories_match_at_predict_in_a_float32_booster() {
    // 0.1, 0.2 and 0.3 are not exact in float32: the categories CatBoost learns are, so the rows
    // must be read as float32 at predict too (they all fell on "unseen", the same prediction).
    let c: Vec<f64> = (0..60).map(|i| [0.1, 0.2, 0.3][i % 3]).collect();
    let y: Vec<f64> = (0..60).map(|i| [1.0, 5.0, 9.0][i % 3]).collect();
    let data = ds(df!("c" => c, "y" => y).unwrap());
    let mut model = CatBoostRegressor::new().iterations(30).cat_features(&["c"]);
    model.fit(&data, "y");
    let predicted: Vec<f64> = model
        .predict(&data)
        .f64()
        .unwrap()
        .into_no_null_iter()
        .take(3)
        .collect();
    assert!(
        predicted[0] != predicted[2] && predicted[2] > 7.0,
        "{predicted:?}"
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
fn a_stack_of_predictions_takes_text_classes() {
    // scikit-learn's StackingClassifier(stack_method="predict") encodes the classes.
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let t: Vec<&str> = (0..40)
        .map(|i| if i < 20 { "cat" } else { "dog" })
        .collect();
    let data = ds(df!("x" => x, "y" => t).unwrap());
    let mut stack =
        StackingClassifier::new().add("tree", DecisionTreeClassifier::new().max_depth(2));
    let mut params = stack.params();
    params["stack_method"] = "predict".into();
    stack.try_set_params(params).unwrap();
    stack.fit(&data, "y");
    assert_eq!(stack.predict(&data).str().unwrap().get(0), Some("cat"));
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
fn a_search_keeps_its_best_model_s_classes() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let t: Vec<&str> = (0..40)
        .map(|i| if i < 20 { "cat" } else { "dog" })
        .collect();
    let data = ds(df!("x" => x, "y" => t).unwrap());
    let mut search = GridSearchCV::new(DecisionTreeClassifier::new())
        .param_grid("max_depth", [1, 2])
        .cv(3);
    search.fit(&data, "y");
    assert_eq!(
        search.learned()["classes_"],
        serde_json::json!(["cat", "dog"])
    );
}

#[test]
fn small_features_beside_huge_ones_keep_their_coefficients() {
    let n = 40;
    let x1: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1e9 } else { 2e9 }).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i / 2) % 2) as f64).collect();
    let y: Vec<f64> = x2.iter().map(|v| 2.0 * v + 1.0).collect();
    let data = ds(df!("x1" => x1.clone(), "x2" => x2.clone(), "y" => y).unwrap());
    let mut ridge = Ridge::new();
    ridge.fit(&data, "y");
    assert!(ridge.score(&data, "y") > 0.9);
    let classes = ds(df!("x1" => x1, "x2" => x2.clone(), "y" => x2).unwrap());
    let mut logit = LogisticRegression::new();
    logit.fit(&classes, "y");
    assert_eq!(logit.score(&classes, "y"), 1.0);
}

#[test]
fn query_negation_keeps_nan_and_null_rows_as_pandas() {
    let data = ds(df!("x" => [Some(1.0), Some(f64::NAN), None, Some(3.0)]).unwrap());
    assert_eq!(data.query(col("x").lt(lit(2.0)).not()).height(), 3);
}

#[test]
fn one_class_roc_and_mixed_bool_labels_follow_scikit_learn() {
    let y = Series::new("y".into(), [0.0, 0.0, 0.0]);
    let p = Series::new("p".into(), [0.1, 0.2, 0.3]);
    assert_eq!(
        rusmlai::metrics::try_roc_curve(&y, &p, "").unwrap().0.len(),
        3
    );
    let b = Series::new("b".into(), [false, true]);
    let i = Series::new("i".into(), [0i64, 1]);
    assert_eq!(
        rusmlai::metrics::try_precision_score(&i, &b, "true", "binary").unwrap(),
        1.0
    );
}

#[test]
fn duration_labels_score_and_balance() {
    let laps = Series::new(
        "y".into(),
        (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    90_000_000i64
                } else {
                    120_000_000
                }
            })
            .collect::<Vec<_>>(),
    )
    .cast(&DataType::Duration(TimeUnit::Microseconds))
    .unwrap();
    assert_eq!(
        rusmlai::metrics::try_balanced_accuracy_score(&laps, &laps).unwrap(),
        1.0
    );
    assert_eq!(
        rusmlai::metrics::try_precision_score(&laps, &laps, "", "macro").unwrap(),
        1.0
    );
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
fn a_dummy_regressor_knows_an_empty_target_name() {
    let data = ds(df!("" => [1.0, 2.0, 3.0]).unwrap());
    let mut dummy = DummyRegressor::new();
    dummy.fit(&data, "");
    assert_eq!(dummy.target(), Some(""));
}

#[test]
fn duration_labels_come_back_from_predict_and_the_curves() {
    let laps = Series::new(
        "y".into(),
        (0..40)
            .map(|i| if i % 2 == 0 { 1_000_000i64 } else { 2_000_000 })
            .collect::<Vec<_>>(),
    )
    .cast(&DataType::Duration(TimeUnit::Microseconds))
    .unwrap();
    let x: Vec<f64> = (0..40).map(|i| (i % 2) as f64).collect();
    let data =
        ds(DataFrame::new(40, vec![Column::new("x".into(), x), laps.clone().into()]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let predicted = tree.predict(&data);
    assert_eq!(predicted.null_count(), 0);
    assert_eq!(predicted.dtype(), laps.dtype());
    assert!(predicted.equals_missing(&laps.clone().with_name(predicted.name().clone())));
    let score = Series::new(
        "p".into(),
        (0..40).map(|i| (i % 2) as f64).collect::<Vec<_>>(),
    );
    let (_, tpr, _) = rusmlai::metrics::try_roc_curve(&laps, &score, "2s").unwrap();
    assert_eq!(*tpr.last().unwrap(), 1.0);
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
fn a_stack_keeps_its_classes_for_the_charts_and_log_loss_takes_a_float_label_at_2_to_the_53() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let t: Vec<&str> = (0..40).map(|i| if i < 20 { "a" } else { "b" }).collect();
    let data = ds(df!("x" => x, "y" => t).unwrap());
    let mut stack = StackingClassifier::new()
        .add("tree", DecisionTreeClassifier::new().max_depth(2))
        .final_estimator(RidgeClassifier::new());
    stack.fit(&data, "y");
    assert_eq!(stack.learned()["classes_"], serde_json::json!(["a", "b"]));
    let label = 9_007_199_254_740_992.0f64;
    let y = Series::new("y".into(), [label, label]);
    let proba = DataFrame::new(
        2,
        vec![
            Column::new("9007199254740992".into(), [0.8, 0.8]),
            Column::new("9007199254740993".into(), [0.2, 0.2]),
        ],
    )
    .unwrap();
    assert!(rusmlai::metrics::try_log_loss(&y, &ds(proba)).is_ok());
}

#[test]
fn integer_errors_past_2_to_the_53_are_not_rounded_away_and_big_labels_stay_apart() {
    use rusmlai::metrics::*;
    let t = Series::new("t".into(), [0i64, (1 << 53) + 1, i64::MAX]);
    let p = Series::new("p".into(), [0i64, 1 << 53, i64::MAX]);
    assert!((try_mean_absolute_error(&t, &p).unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert!((try_mean_squared_error(&t, &p).unwrap() - 1.0 / 3.0).abs() < 1e-12);
    let ints = Series::new("a".into(), [-1i64, i64::MAX]);
    let floats = Series::new("b".into(), [-1.0f64, 9_223_372_036_854_775_808.0]);
    assert_eq!(try_accuracy_score(&ints, &floats).unwrap(), 0.5);
}

#[test]
fn a_binary_precision_takes_a_duration_pos_label() {
    let laps = Series::new("y".into(), [1_000_000i64, 2_000_000, 1_000_000, 2_000_000])
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    assert_eq!(
        rusmlai::metrics::try_precision_score(&laps, &laps, "2s", "binary").unwrap(),
        1.0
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
fn stacking_predictions_do_not_depend_on_what_the_classes_are_called() {
    let x: Vec<f64> = (0..60)
        .map(|i| f64::from(i) + if i % 7 == 0 { 25.0 } else { 0.0 })
        .collect();
    let make = |low: i64, high: i64| {
        let y: Vec<i64> = (0..60).map(|i| if i < 30 { low } else { high }).collect();
        let data = ds(df!("x" => x.clone(), "y" => y).unwrap());
        let mut stack =
            StackingClassifier::new().add("tree", DecisionTreeClassifier::new().max_depth(2));
        let mut params = stack.params();
        params["stack_method"] = "predict".into();
        stack.try_set_params(params).unwrap();
        stack.fit(&data, "y");
        stack.predict_proba(&data).to_list(&stack.classes_[1])
    };
    assert_eq!(make(0, 1), make(10, 100));
}

#[test]
fn the_journal_calls_the_training_rows_train_with_a_target_encoder_or_an_unused_column() {
    use rusmlai::metadata::models::{Entry, ModelCache};
    let dir = scratch("audit-journal-train");
    let path = dir.join("t.csv");
    let c: Vec<&str> = (0..60).map(|i| ["u", "v", "w"][i % 3]).collect();
    let y: Vec<f64> = (0..60)
        .map(|i| [1.0, 5.0, 9.0][i % 3] + (i % 5) as f64 * 0.1)
        .collect();
    let x: Vec<f64> = (0..60).map(f64::from).collect();
    let mut frame = df!("c" => c, "x" => x.clone(), "y" => y).unwrap();
    let mut file = std::fs::File::create(&path).unwrap();
    CsvWriter::new(&mut file).finish(&mut frame).unwrap();
    let data = read_csv(&path);
    let mut pipe = Pipeline::new(
        ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]),
        LinearRegression::new(),
    );
    pipe.fit(&data, "y");
    pipe.score(&data, "y");
    let last = |data: &Dataset| {
        let entries = ModelCache::of(data).unwrap().entries();
        let fit = entries
            .iter()
            .find_map(|e| {
                if let Entry::Fit(f) = e {
                    Some(f.data.clone())
                } else {
                    None
                }
            })
            .unwrap();
        let score = entries
            .iter()
            .rev()
            .find_map(|e| {
                if let Entry::Score(s) = e {
                    Some(s.data.clone())
                } else {
                    None
                }
            })
            .unwrap();
        (fit, score)
    };
    let (fit, score) = last(&data);
    assert_eq!(
        fit, score,
        "a target-encoded training score is a train score"
    );
    // The same features with another target are other rows: a test score.
    let path3 = dir.join("w.csv");
    let mut frame3 = df!("c" => (0..60).map(|i| ["u", "v", "w"][i % 3]).collect::<Vec<&str>>(), "x" => x.clone(), "y" => x.iter().map(|v| -v).collect::<Vec<f64>>()).unwrap();
    CsvWriter::new(&mut std::fs::File::create(&path3).unwrap())
        .finish(&mut frame3)
        .unwrap();
    pipe.score(&read_csv(&path3), "y");
    let (fit, score) = last(&data);
    assert_ne!(fit, score, "a replaced target is not the training rows");
    // A column the model never read.
    let path2 = dir.join("u.csv");
    let mut frame2 = df!("x" => x.clone(), "y" => x.iter().map(|v| 2.0 * v + 1.0).collect::<Vec<f64>>(), "extra" => x.iter().map(|v| v * v).collect::<Vec<f64>>()).unwrap();
    CsvWriter::new(&mut std::fs::File::create(&path2).unwrap())
        .finish(&mut frame2)
        .unwrap();
    let wide = read_csv(&path2);
    let mut model = LinearRegression::new();
    model.fit(&wide.select(&["x", "y"]), "y");
    model.score(&wide, "y");
    let (fit, score) = last(&wide);
    assert_eq!(
        fit, score,
        "an unused column does not make the training rows test rows"
    );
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
fn a_sample_draws_the_shown_hue_groups_and_the_last_partial_run() {
    let data = ds(df!("x" => [1.0, 2.0], "y" => [1.0, 2.0], "g" => ["a", "b"]).unwrap());
    let drawn = |svg: String| svg.matches("<circle").count();
    assert_eq!(
        drawn(
            data.scatter("x", "y", "g")
                .hue_order(&["a"])
                .sample(1)
                .svg()
        ),
        1
    );
    assert_eq!(
        drawn(
            data.stripplot("g", "y", "g")
                .hue_order(&["a"])
                .sample(1)
                .svg()
        ),
        1
    );
    // 50,001 rows: the last, alone in its group, is drawn too.
    let n = 50_001;
    let g: Vec<&str> = (0..n)
        .map(|i| if i == n - 1 { "last" } else { "rest" })
        .collect();
    let big = ds(
        df!("x" => (0..n).map(|i| i as f64).collect::<Vec<_>>(), "y" => vec![1.0; n], "g" => g)
            .unwrap(),
    );
    let svg: String = big.regplot("x", "y", "g").svg();
    assert!(svg.contains("last"));
}

#[test]
fn a_residual_chart_subtracts_an_integer_and_a_float_exactly() {
    let truth = Series::new("t".into(), [(1i64 << 53) + 1, 5]);
    let pred = Series::new("p".into(), [(1i64 << 53) as f64, 5.0]);
    let svg: String =
        PredictionErrorDisplay::from_predictions(&truth, &pred, "residual_vs_predicted").svg();
    assert!(svg.contains("= 1\n") || svg.contains("= 1<"), "{svg}");
}

#[test]
fn a_bagging_mean_and_a_correlation_stay_finite_at_the_edge_of_f64() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    let mut bag = BaggingRegressor::new(DummyRegressor::new().strategy("constant").constant(1e308))
        .n_estimators(2);
    bag.fit(&data, "y");
    assert_eq!(bag.predict(&data).f64().unwrap().get(0), Some(1e308));
    let pair = ds(df!("a" => [1.7e308, -1e308, -1e308], "b" => [1.0, 0.0, 0.0]).unwrap());
    let r = pair.corr().to_list("b")[0];
    assert!((r - 1.0).abs() < 1e-9, "{r}");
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
fn xgboost_depthwise_with_max_leaves_splits_by_depth_and_exports_a_null_split() {
    // Left half small steps, right half one big step: lossguide splits the right leaf next, depthwise the left.
    let x: Vec<f64> = (0..16).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|v| {
            if *v < 8.0 {
                (*v % 2.0) * 0.1
            } else if *v < 12.0 {
                100.0
            } else {
                120.0
            }
        })
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let fit = |policy: &str| {
        let mut m = XGBRegressor::new()
            .n_estimators(1)
            .max_depth(0)
            .max_leaves(3)
            .grow_policy(policy)
            .learning_rate(1.0)
            .reg_lambda(0.0)
            .min_child_weight(0.0);
        m.fit(&data, "y");
        m.predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<f64>>()
    };
    let (deep, guided) = (fit("depthwise"), fit("lossguide"));
    assert_ne!(deep, guided);
    assert_eq!(
        deep[8], deep[15],
        "depthwise split the shallow left leaf, not the right one"
    );
    assert_ne!(guided[8], guided[15]);
}

#[test]
fn an_xgboost_file_sends_f32_max_with_the_finite_values_of_a_null_split() {
    let x: Vec<Option<f32>> = vec![
        Some(1.0),
        Some(2.0),
        Some(f32::MAX),
        Some(3.0),
        None,
        None,
        Some(1.5),
        None,
    ];
    let data = ds(df!("x" => x, "y" => [0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 0.0, 10.0]).unwrap());
    let mut m = XGBRegressor::new().n_estimators(1).min_child_weight(0.0);
    m.fit(&data, "y");
    let path = scratch("audit-null-split").join("m.json");
    m.save_model(&path);
    assert!(std::fs::read_to_string(&path).unwrap().contains("Infinity"));
}

#[test]
fn duration_labels_of_two_units_and_exact_text_score() {
    let ms = Series::new("a".into(), [1i64, 2])
        .cast(&DataType::Duration(TimeUnit::Milliseconds))
        .unwrap();
    let us = Series::new("a".into(), [1000i64, 3000])
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    assert_eq!(accuracy_score(&ms, &us), 0.5);
}

#[test]
fn plots_take_the_edges_of_float32_and_the_squares_of_big_values() {
    let inf32 = ds(df!("x" => [f32::INFINITY], "y" => [1.0f32]).unwrap());
    assert!(
        inf32
            .try_scatter("x", "y", "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    let tiny = ds(df!("x" => [0.0, 5e-324]).unwrap());
    let svg = tiny.hist("x", "", 10).svg();
    assert!(svg.contains("<title>"), "{svg}");
    let wide = ds(df!("x" => [-1e155, 0.0, 1e155]).unwrap());
    assert!(wide.qqplot("x").svg().matches("<line").count() >= 6);
}

#[test]
fn a_class_weight_shapes_quantile_buckets_as_repeated_rows_do() {
    let x: Vec<f64> = (0..600).map(|i| ((i * 37) % 600) as f64 / 7.0).collect();
    let label = |v: f64| if (v * 3.0) as i64 % 7 < 3 { "a" } else { "b" };
    let y: Vec<&str> = x.iter().map(|v| label(*v)).collect();
    let weighted = ds(df!("x" => x.clone(), "y" => y.clone()).unwrap());
    let (mut rx, mut ry): (Vec<f64>, Vec<&str>) = (Vec::new(), Vec::new());
    for (v, c) in x.iter().zip(&y) {
        for _ in 0..if *c == "a" { 4 } else { 1 } {
            rx.push(*v);
            ry.push(*c);
        }
    }
    let repeated = ds(df!("x" => rx, "y" => ry).unwrap());
    let mut a = DecisionTreeClassifier::new().class_weight([("a", 4.0)]);
    a.fit(&weighted, "y");
    let mut b = DecisionTreeClassifier::new();
    b.fit(&repeated, "y");
    assert_eq!(a.predict(&weighted), b.predict(&weighted));
}

#[test]
fn a_forest_ignores_the_rows_of_a_class_that_weighs_zero() {
    let base = |n: usize| (0..n).map(|i| i as f64 / 7.0).collect::<Vec<f64>>();
    let few = ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0], "y" => ["a", "a", "a", "a", "a", "b", "b", "b", "b", "b"]).unwrap());
    let mut x = vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let mut y = vec!["a", "a", "a", "a", "a", "b", "b", "b", "b", "b"];
    x.extend(base(10_000).iter().map(|v| v * 1000.0 + 100.0));
    y.extend(std::iter::repeat_n("c", 10_000));
    let many = ds(df!("x" => x, "y" => y).unwrap());
    let fit = |data: &Dataset| {
        let mut f = RandomForestClassifier::new()
            .n_estimators(20)
            .class_weight([("a", 1.0), ("b", 1.0), ("c", 0.0)]);
        f.fit(data, "y");
        f.predict(&few)
            .str()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_string())
            .collect::<Vec<String>>()
    };
    assert_eq!(fit(&many), fit(&few));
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
fn keys_regression_errors_log_loss_and_sums_stay_exact_at_the_edge_of_float64() {
    // Bool keys join integer keys: true is 1.
    let a = ds(df!("k" => [true, false], "a" => [1, 2]).unwrap());
    let b = ds(df!("k" => [1, 0, 2], "b" => [10, 20, 30]).unwrap());
    let joined = a.merge(&b, &["k"], "inner");
    assert_eq!(joined.height(), 2);
    // An integer truth beside a float prediction of whole numbers past 2^53.
    let big = 1i64 << 53;
    let truth = Series::new("t".into(), [-big, big + 1]);
    let pred = Series::new("p".into(), [-(big as f64), big as f64]);
    assert_eq!(mean_absolute_error(&truth, &pred), 0.5);
    // A float label of 2^53 + 2 finds the column spelled as that integer.
    let labels = Series::new(
        "y".into(),
        [9_007_199_254_740_994.0f64, 9_007_199_254_740_994.0],
    );
    let proba = ds(df!("9007199254740994" => [0.5, 0.25], "1" => [0.5, 0.75]).unwrap());
    assert!((log_loss(&labels, &proba) - (0.5f64.ln() + 0.25f64.ln()) / -2.0).abs() < 1e-12);
    // A bar of integers 2^53 + 1 and -2^53 is 1 high.
    let sums = ds(df!("g" => ["a", "a"], "v" => [big + 1, -big]).unwrap());
    let svg = sums.bar("g", "v", "", "sum").svg();
    assert!(svg.contains("sum v = 1<"), "{svg}");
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
fn a_percent_count_divides_by_every_row_not_the_groups_the_cap_kept() {
    // 2,000 values of one row each: each is 0.05%, the chart keeps 1,000 of them.
    let data =
        ds(df!("v" => (0..2000).map(|i| format!("v{i:04}")).collect::<Vec<String>>()).unwrap());
    let svg = data.countplot("v", "").percent().svg();
    assert!(svg.contains("0.05%") && !svg.contains("0.1%"), "{svg}");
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
fn a_cached_model_with_no_features_is_not_a_fit() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.0, 6.0, 8.0]).unwrap());
    let mut linear = LinearRegression::new();
    linear.fit(&data, "y");
    let mut learned = linear.learned();
    learned["feature_names_in_"] = serde_json::json!([]);
    learned["coef_"] = serde_json::json!([]);
    assert!(
        LinearRegression::new()
            .try_load(learned, &[], "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Learned(Error("0 coefficients for 0 features"#)
            )
    );
    let labelled = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "b", "a", "b"]).unwrap());
    let mut logistic = LogisticRegression::new();
    logistic.fit(&labelled, "y");
    let mut learned = logistic.learned();
    learned["feature_names_in_"] = serde_json::json!([]);
    learned["coef_"] = serde_json::json!([[]]);
    assert!(
        LogisticRegression::new()
            .try_load(learned, &[], "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("2 classes, 1 coefficient rows and 1 inte"#))
    );
}

#[test]
fn a_summary_counts_the_constant_that_dummy_columns_hold() {
    // statsmodels: sm.OLS(y, np.column_stack([a, 1 - a])) has k_constant 1, R² 0.5766,
    // F 8.1702 on 1 and 6 degrees of freedom, whatever the model's own intercept.
    let a = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let data = ds(
        df!("a" => a, "b" => a.map(|v| 1.0 - v), "y" => [1.0, 2.0, 4.0, 3.0, 6.0, 7.0, 2.0, 9.0])
            .unwrap(),
    );
    let mut model = LinearRegression::new().fit_intercept(false);
    model.fit(&data, "y");
    let summary = model.try_summary(&data, "y").unwrap();
    assert!(
        (summary.rsquared - 0.576_576_576_576_576_6).abs() < 1e-12,
        "{}",
        summary.rsquared
    );
    assert!(
        (summary.fvalue - 8.170_212_765_957_448).abs() < 1e-9,
        "{}",
        summary.fvalue
    );
    assert_eq!((summary.df_model, summary.df_resid), (1.0, 6.0));
    assert!((summary.rsquared_adj - 0.506_006_006_006_006).abs() < 1e-12);
    assert!(
        (summary.aic - 35.32348756703698).abs() < 1e-9
            && (summary.bic - 35.48237065039665).abs() < 1e-9
    );
}

#[test]
fn singular_values_are_min_of_rows_and_features_with_the_dropped_ones_zero() {
    // scikit-learn: LinearRegression().fit(X, y).singular_ == [4.11699153, 3.22237708, 5e-16], rank_ 2.
    let data = ds(df!(
        "a" => [1.0, 2.0, 0.0], "b" => [2.0, 1.0, 3.0], "c" => [0.0, 1.0, 5.0], "d" => [3.0, 0.0, 1.0], "e" => [1.0, 4.0, 2.0],
        "y" => [1.0, 2.0, 3.0]
    ).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let singular = model.singular_.clone().unwrap();
    assert_eq!(singular.len(), 3);
    assert!((singular[0] - 4.11699153).abs() < 1e-7 && (singular[1] - 3.22237708).abs() < 1e-7);
    assert!(singular[2] < 1e-12, "{singular:?}");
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
fn a_flat_long_line_keeps_its_last_point_and_a_narrow_violin_zoom_keeps_its_body() {
    let n = 2003;
    let flat = ds(
        df!("x" => (0..n).map(f64::from).collect::<Vec<f64>>(), "y" => vec![1.0; n as usize])
            .unwrap(),
    );
    let svg = flat.plot("x", "y", "").xlim(2000.0, 2002.0).svg();
    assert!(svg.contains("<path d=\"M"), "{svg}");
    let data = ds(df!("g" => ["a", "a", "a"], "v" => [0.0, 1.0, 2.0]).unwrap());
    let body = |svg: &str| svg.matches("fill-opacity=\"0.7\"").count();
    assert_eq!(body(&data.violinplot("g", "v", "").ylim(0.5, 1.5).svg()), 1);
    assert_eq!(
        body(&data.violinplot("g", "v", "").ylim(0.501, 0.502).svg()),
        1
    );
}

#[test]
fn axis_limits_of_1e307_draw_finite_points() {
    let data = ds(df!("x" => [-1e3, 0.0, 1e3], "y" => [1.0, 2.0, 3.0]).unwrap());
    let svg = data
        .scatter("x", "y", "")
        .xlim(-1e307, 1e307)
        .ylim(-1e307, 1e307)
        .svg();
    assert!(!svg.contains("inf") && !svg.contains("NaN"), "{svg}");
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
fn a_file_of_one_pipeline_does_not_load_as_two_or_the_other_way_round() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13) * 100.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.02 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let one = || {
        Pipeline::new(
            ColumnTransformer::new()
                .add("s", &["x"], steps![StandardScaler::new()])
                .verbose_feature_names_out(false),
            Ridge::new(),
        )
    };
    let mut single = one();
    single.fit(&data, "y");
    let mut double = Pipeline::new(
        ColumnTransformer::new()
            .add("m", &["x"], steps![MinMaxScaler::new()])
            .verbose_feature_names_out(false),
        one(),
    );
    double.fit(&data, "y");
    let dir = scratch("audit-pipeline-levels");
    single.save(dir.join("one.rusmlai"));
    double.save(dir.join("two.rusmlai"));
    assert!(
        Pipeline::<Pipeline<Ridge>>::try_load_from(dir.join("one.rusmlai"))
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("its preprocessing has one level(s) of Pi"#))
    );
    assert!(
        Pipeline::<Ridge>::try_load_from(dir.join("two.rusmlai")).is_err_and(|e| format!("{e:?}")
            .starts_with(r#"Learned(Error("its preprocessing has two or more level("#))
    );
    assert!(Pipeline::<Ridge>::try_load_from(dir.join("one.rusmlai")).is_ok());
    assert!(Pipeline::<Pipeline<Ridge>>::try_load_from(dir.join("two.rusmlai")).is_ok());
}

#[test]
fn a_regression_line_ignores_the_origin_and_a_constant_x() {
    // x = [1e16, 1e16 + 2], y = [0, 2]: the slope is 1, not the 0.5 of a rounded mean.
    let far = ds(df!("x" => [1e16, 1e16 + 2.0], "y" => [0.0, 2.0]).unwrap());
    let svg = far.regplot("x", "y", "").svg();
    assert!(svg.contains("+ 1 × x"), "{svg}");
    // One x value 18 times, whose mean rounds: no line at all.
    let flat = ds(df!("x" => vec![2903.9257737729326; 18], "y" => (0..18).map(f64::from).collect::<Vec<f64>>()).unwrap());
    assert!(
        !flat.regplot("x", "y", "").svg().contains(" × x"),
        "no fit line"
    );
}

#[test]
fn a_pair_plot_reports_the_correlation_the_correlation_matrix_does() {
    let data = ds(
        df!("a" => [1e16, 1e16 + 2.0, 1e16 + 2.0, 1e16 + 2.0], "b" => [0.0, 1.0, 2.0, 3.0])
            .unwrap(),
    );
    let svg = data.pairplot(&[], "").svg();
    assert!(svg.contains("r = 0.77"), "{svg}");
}

#[test]
fn a_qq_line_of_tiny_values_has_the_slope_of_their_std() {
    let data = ds(df!("x" => [1e-200, 2e-200, 3e-200]).unwrap());
    let svg = data.qqplot("x").svg();
    // scipy's probplot: slope 1e-200 (np.std(ddof=1)), not the flat line of a std that underflowed.
    assert!(
        svg.contains("+ 1.00e-200 ×"),
        "{}",
        svg.split("normal:").nth(1).unwrap_or("")
    );
}

#[test]
fn charts_with_wide_or_subnormal_ranges_draw_numbers() {
    let wide = ds(df!("x" => [0.0, 1.0, 2.0]).unwrap());
    for svg in [
        wide.hist("x", "", 10).xlim(-1e307, 1e307).svg(),
        wide.hist("x", "", 10).xlim(-1e307, 1e307).kde().svg(),
        wide.hist("x", "", 10).xlim(1e308, 1.5e308).svg(),
        wide.kdeplot("x", "").xlim(0.0, 1e307).svg(),
    ] {
        assert!(!svg.contains("inf") && !svg.contains("NaN"), "{svg}");
    }
    let tiny = ds(df!("x" => [0.0, 1e-310, 5e-324], "y" => [0.0, 5e-324, 1e-310]).unwrap());
    for svg in [
        tiny.hist("x", "", 10).svg(),
        tiny.scatter("x", "y", "").svg(),
    ] {
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
    }
    // The bars of [0, 1e-310] are told apart: not all in the first bin.
    let two = ds(df!("x" => [0.0, 1e-310]).unwrap());
    let svg = two.hist("x", "", 2).svg();
    assert!(svg.matches("<path d=\"M").count() >= 2, "{svg}");
}

#[test]
fn a_logistic_cv_without_a_refit_averages_big_values_of_c() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let y: Vec<&str> = (0..40)
        .map(|i| if i % 3 == 0 || i > 25 { "a" } else { "b" })
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut model = LogisticRegressionCV::new().Cs([1e308]).cv(2).refit(false);
    model.fit(&data, "y");
    assert!(model.C_.is_finite(), "{}", model.C_);
}

#[test]
fn a_prediction_error_chart_past_the_axis_bound_is_empty_not_blank() {
    let y = Series::new("y".into(), [1e305, 2e305]);
    let p = Series::new("p".into(), [1e305, 2e305]);
    assert!(
        PredictionErrorDisplay::try_from_predictions(&y, &p, "residual_vs_predicted")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
}

#[test]
fn a_constant_target_of_1e308_trains_a_tree() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [1e308; 4]).unwrap());
    let mut tree = DecisionTreeRegressor::new();
    tree.fit(&data, "y");
    assert_eq!(
        tree.predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<f64>>(),
        [1e308; 4]
    );
}

// The 2026-12-17 review: one check per bug that held up, each against scikit-learn,
// statsmodels, pandas or CatBoost on the same input (checked in .venv).

#[test]
fn catboost_multiclass_with_no_l2_keeps_its_classes() {
    // Three separable classes: once class 0's score leads by 37, its probability rounds to 1
    // and the hessian's diagonal p − p² to 0 beside off-diagonals of −1e-17.
    let x: Vec<f64> = (0..60).map(f64::from).collect();
    let y: Vec<i64> = (0..60).map(|i| i / 20).collect();
    let data = ds(df!("x" => &x, "y" => &y).unwrap());
    let mut model = CatBoostClassifier::new()
        .l2_leaf_reg(0.0)
        .learning_rate(0.3)
        .iterations(150)
        .bootstrap_type("No")
        .random_strength(0.0);
    model.fit(&data, "y");
    assert_eq!(model.score(&data, "y"), 1.0);
}

#[test]
fn class_weights_below_one_bin_like_their_multiples() {
    // 300 distinct values: quantile buckets, placed by weight. Weights that add up below 1
    // floored every place to 0 and left two buckets.
    let x: Vec<f64> = (0..300).map(f64::from).collect();
    let y: Vec<&str> = x
        .iter()
        .map(|v| if *v < 150.0 { "a" } else { "b" })
        .collect();
    let data = ds(df!("x" => &x, "y" => &y).unwrap());
    let mut small = DecisionTreeClassifier::new().class_weight([("a", 0.001), ("b", 0.002)]);
    small.fit(&data, "y");
    let mut whole = DecisionTreeClassifier::new().class_weight([("a", 1.0), ("b", 2.0)]);
    whole.fit(&data, "y");
    assert_eq!(small.predict(&data), whole.predict(&data));
    assert!(small.score(&data, "y") > 0.99);
}

#[test]
fn a_warm_logistic_regression_leaves_a_saturated_start() {
    // scikit-learn 1.9.1 (newton-cholesky and lbfgs): accuracy 1 after the labels flip. Every
    // p(1 − p) was 0 at the old answer, so the Newton step was 0 and the fit stayed there.
    let x = || df!("x" => [-100.0, 100.0]);
    let mut model = LogisticRegression::new()
        .C(f64::INFINITY)
        .tol(1e-12)
        .warm_start(true);
    model.fit(
        &ds(x()
            .unwrap()
            .hstack(&[Column::new("y".into(), [0i64, 1])])
            .unwrap()),
        "y",
    );
    let flipped = ds(x()
        .unwrap()
        .hstack(&[Column::new("y".into(), [1i64, 0])])
        .unwrap());
    model.fit(&flipped, "y");
    assert_eq!(model.score(&flipped, "y"), 1.0);
}

#[test]
fn a_linear_fit_with_an_infinite_loss_loads_again() {
    // ‖y − ȳ‖² of [0, 1e200] is inf: written as null, which `loss_curve_` refused on load.
    let data = ds(df!("x" => [1.0, 2.0], "y" => [0.0, 1e200]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let mut loaded = LinearRegression::new();
    let learned = serde_json::from_str(&serde_json::to_string(&model.learned()).unwrap()).unwrap();
    loaded.try_load(learned, &[], "y").unwrap();
    assert_eq!(loaded.predict(&data), model.predict(&data));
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
fn a_column_named_like_the_count_column_gets_its_stats() {
    let data = ds(df!("\0count" => ["a", "b", "b"]).unwrap());
    assert_eq!(data.try_categorical_stats("\0count").unwrap().mode, "b");
}

#[test]
fn the_ols_summary_of_large_features_without_a_constant() {
    // statsmodels 0.14 OLS(y, x): df_model 1, F 1300.49, R² 0.99770 (no constant found).
    let data = ds(df!("x" => [1e7, 2e7, 3e7, 4e7], "y" => [1.1e7, 1.9e7, 3.2e7, 3.9e7]).unwrap());
    let mut model = LinearRegression::new().fit_intercept(false);
    model.fit(&data, "y");
    let summary = model.summary(&data, "y");
    assert_eq!(summary.df_model, 1.0);
    assert!(
        (summary.fvalue - 1300.4928229665084).abs() < 1e-6,
        "{}",
        summary.fvalue
    );
    assert!(
        (summary.rsquared - 0.9976984913555775).abs() < 1e-12,
        "{}",
        summary.rsquared
    );
}

#[test]
fn a_ridge_classifier_centers_on_its_weighted_rows() {
    // scikit-learn 1.9.1, sample_weight [1, 1, 1, 0]: coef [-2/3, 0, 2/3].
    let data =
        ds(df!("x" => [1e10 + 1.0, 1e10 + 2.0, 1e10 + 3.0, 1e27], "y" => [0i64, 1, 2, 0]).unwrap());
    let mut model = RidgeClassifier::new();
    model
        .try_train_weighted(&data, "y", &[1.0, 1.0, 1.0, 0.0])
        .unwrap()
        .unwrap();
    let coef: Vec<f64> = model.coef_.iter().map(|c| c[0]).collect();
    for (got, want) in coef.iter().zip([-2.0 / 3.0, 0.0, 2.0 / 3.0]) {
        assert!((got - want).abs() < 1e-6, "{coef:?}");
    }
}

#[test]
fn ridge_cv_with_as_many_features_as_rows() {
    // scikit-learn 1.9.1: alpha_ 1e-18, best_score_ -2.5. Every hat value was 1 within
    // rounding, and each leave-one-out error 0 / 0.
    let data = ds(df!("a" => [1.0, 0.0], "b" => [0.0, 1.0], "y" => [1.0, 2.0]).unwrap());
    let mut model = RidgeCV::new().alphas([1e-18, 1.0]).fit_intercept(false);
    model.fit(&data, "y");
    assert_eq!(model.alpha_, 1e-18);
    assert!(
        (model.best_score_ + 2.5).abs() < 1e-9,
        "{}",
        model.best_score_
    );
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
fn boosting_losses_stay_finite_on_huge_targets() {
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [1e308, 1e308, 1e308, 1e308]).unwrap());
    let mut l1 = LGBMRegressor::new()
        .objective("regression_l1")
        .n_estimators(2);
    l1.fit(&data, "y");
    assert!(
        l1.predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(|v| v == 1e308)
    );
    let wide = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [-1e308, -1e308, 1e308, 1e308]).unwrap());
    let mut model = HistGradientBoostingRegressor::new()
        .loss("absolute_error")
        .max_iter(2);
    model.fit(&wide, "y");
    assert!(
        model
            .predict(&wide)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(f64::is_finite)
    );
}

#[test]
fn logistic_c_inf_in_a_grid() {
    let data =
        ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0i64, 0, 1, 0, 1, 1]).unwrap());
    let mut search = GridSearchCV::new(LogisticRegression::new())
        .param_grid("C", [f64::INFINITY, 1.0])
        .cv(2);
    search.fit(&data, "y");
}

#[test]
fn a_chart_with_a_long_title_saves() {
    let title: String = "t".repeat(300);
    let data = ds(df!("x" => [1.0, 2.0]).unwrap());
    data.hist("x", "", 2)
        .title(&title)
        .save(std::env::temp_dir().join("rusmlai-long-title.svg"));
    drop(data.hist("x", "", 2).title(&title)); // auto-saved to the temp folder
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
fn ridge_cv_on_a_wide_table_with_an_intercept() {
    // scikit-learn 1.9.1 ("gram" mode, 3 rows × 5 features): alpha_ 10, best_score_
    // -11.884890329678184; with alphas [1e-18, 1]: alpha_ 1, -17.48083304778009 (at 1e-18 every
    // formula gives rounding noise above 17.5: 22.9 there, 19.3 with the ones left out exactly).
    let data = ds(df!(
        "a" => [1.0, 2.0, 0.0], "b" => [2.0, 0.0, 1.0], "c" => [0.5, 1.5, 2.5],
        "d" => [3.0, 1.0, -2.0], "e" => [-1.0, 0.0, 4.0], "y" => [1.0, 3.0, -2.0]
    )
    .unwrap());
    for (alphas, alpha, score) in [
        (vec![0.1, 1.0, 10.0], 10.0, -11.884890329678184),
        (vec![1e-18, 1.0], 1.0, -17.48083304778009),
    ] {
        let mut model = RidgeCV::new().alphas(alphas);
        model.fit(&data, "y");
        assert_eq!(model.alpha_, alpha);
        assert!(
            (model.best_score_ - score).abs() < 1e-9,
            "{}",
            model.best_score_
        );
    }
}

#[test]
fn a_warm_logistic_refit_on_the_same_rows_changes_nothing() {
    let data =
        ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0i64, 0, 1, 0, 1, 1]).unwrap());
    let mut model = LogisticRegression::new().warm_start(true);
    model.fit(&data, "y");
    let before: Vec<Vec<f64>> = model.coef_.clone();
    model.fit(&data, "y");
    // scikit-learn's newton-cholesky: n_iter_ 0 from the answer, no line search, no restart.
    assert_eq!(model.n_iter_, 0);
    assert_eq!(model.coef_, before);
}

#[test]
fn a_regplot_line_near_1e16_and_a_whole_float_pos_label() {
    // x̄ of 1e16 and 1e16 + 2 rounds by one: the line through (x̄, ȳ) had no length.
    let svg = ds(df!("x" => [1e16, 1e16 + 2.0], "y" => [10.0, 12.0]).unwrap())
        .regplot("x", "y", "")
        .svg();
    let line: &str = svg
        .split("<line ")
        .find(|l| l.contains("stroke-width=\"2.5\""))
        .expect("a fit line");
    let attr = |name: &str| -> f64 {
        line.split(&format!("{name}=\""))
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    assert!((attr("y1") - attr("y2")).abs() > 10.0, "{line}");
}

// The 2026-12-18 review, each checked in .venv (scikit-learn 1.9.1, pandas 3.1.1, XGBoost
// 3.4.1, LightGBM 4.7.0).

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
fn a_logistic_fit_on_tiny_features_takes_its_newton_steps() {
    // scikit-learn's newton-cholesky: n_iter_ 5, coef_ 391365.57881835, score 1.0.
    let data = ds(df!("x" => [-1e-5, 1e-5], "y" => [0i64, 1]).unwrap());
    let mut model = LogisticRegression::new().C(1e12);
    model.fit(&data, "y");
    assert!(model.n_iter_ > 0);
    assert!(
        (model.coef_[0][0] / 391365.57881835 - 1.0).abs() < 1e-6,
        "{:?}",
        model.coef_
    );
    assert_eq!(model.score(&data, "y"), 1.0);
}

#[test]
fn a_grid_refuses_nan_and_minus_inf_and_keeps_inf() {
    let refused = |setting: &str, run: &dyn Fn()| {
        let message = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .err()
            .and_then(|e| e.downcast::<String>().ok());
        assert!(
            message.as_ref().is_some_and(|m| m.contains(setting)),
            "{setting}: {message:?}"
        );
    };
    refused("C", &|| {
        drop(GridSearchCV::new(LogisticRegression::new()).param_grid("C", [f64::NAN]))
    });
    refused("C", &|| {
        drop(GridSearchCV::new(LogisticRegression::new()).param_grid("C", [f64::NEG_INFINITY]))
    });
    refused("max_samples", &|| {
        drop(GridSearchCV::new(RandomForestRegressor::new()).param_grid("max_samples", [f64::NAN]))
    });
    let mut params = LogisticRegression::new().params();
    params["C"] = serde_json::Value::Null;
    assert!(
        LogisticRegression::new()
            .try_set_params(params)
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("data did not match any variant of untagg"#))
    );
    let x: Vec<f64> = (0..20).map(|i| f64::from(i % 7)).collect();
    let y: Vec<i64> = (0..20).map(|i| i64::from(i % 7 > 2)).collect();
    let mut search = GridSearchCV::new(LogisticRegression::new())
        .param_grid("C", [1.0, f64::INFINITY])
        .cv(2);
    search.fit(&ds(df!("x" => x, "y" => y).unwrap()), "y");
    let c = &search.best_params_["C"];
    assert!(c.as_f64() == Some(1.0) || c.as_str() == Some("inf"), "{c}");
}

#[test]
fn a_warm_logistic_start_with_no_curvature_starts_again() {
    // scikit-learn: the warm start (coef 10.2) on the flipped rows scores 1.0.
    let mut model = LogisticRegression::new().C(f64::INFINITY).warm_start(true);
    model.fit(&ds(df!("x" => [-1.0, 1.0], "y" => [0i64, 1]).unwrap()), "y");
    let flipped = ds(df!("x" => [-100.0, 100.0], "y" => [1i64, 0]).unwrap());
    model.fit(&flipped, "y");
    assert_eq!(model.score(&flipped, "y"), 1.0);
}

#[test]
fn log_link_boosting_stays_finite() {
    // scikit-learn, LightGBM and XGBoost predict finite numbers here.
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = [vec![1e5; 10], vec![10.0; 10]].concat();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let finite = |s: Series| s.f64().unwrap().into_no_null_iter().all(f64::is_finite);
    let mut hgb = HistGradientBoostingRegressor::new()
        .loss("gamma")
        .min_samples_leaf(1)
        .max_iter(5);
    hgb.fit(&data, "y");
    assert!(finite(hgb.predict(&data)));
    let mut lgbm = LGBMRegressor::new()
        .objective("gamma")
        .min_child_samples(1)
        .n_estimators(5);
    lgbm.fit(&data, "y");
    assert!(finite(lgbm.predict(&data)));
}

#[test]
fn xgboost_quantiles_of_tiny_targets_and_labels_past_float32() {
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [0.0, 0.0, 0.0, 1e-43]).unwrap());
    let mut model = XGBRegressor::new()
        .objective("reg:quantileerror")
        .quantile_alpha(0.5)
        .n_estimators(5);
    model.fit(&data, "y");
    // XGBoost 3.4.1: [0, 0, 0, 0].
    assert!(
        model
            .predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(|v| v.abs() < 1e-30)
    );
    // XGBoost: "Label contains NaN, infinity or a value too large"; and for gamma, a label
    // that is 0 as float32 gives "`base_score` must be greater than 0".
    let big = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [1e40, 1.0, 2.0, 3.0]).unwrap());
    assert!(
        XGBRegressor::new()
            .objective("reg:absoluteerror")
            .try_fit(&big, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "target""#))
    );
    let tiny = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [1e-50; 4]).unwrap());
    assert!(
        XGBRegressor::new()
            .objective("reg:gamma")
            .try_fit(&tiny, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "objective""#)
            )
    );
    // A huber_slope below float32's least normal number: "Out of range value for huber_slope".
    let tiny = std::panic::catch_unwind(|| XGBRegressor::new().huber_slope(1e-200));
    assert!(tiny.err().is_some_and(|e| {
        e.downcast_ref::<String>()
            .is_some_and(|m| m.contains("huber_slope"))
    }));
}

#[test]
fn ridge_cv_on_repeated_columns_as_wide_as_the_rows() {
    // scikit-learn 1.9.1: alpha_ 10, best_score_ -20.41867396359245.
    let v = [0.0, 1.0, 2.0, 0.0];
    let data =
        ds(df!("a" => v, "b" => v, "c" => v, "d" => v, "y" => [1.0, 2.0, 10.0, 3.0]).unwrap());
    let mut model = RidgeCV::new().alphas(vec![0.1, 1.0, 10.0]);
    model.fit(&data, "y");
    assert_eq!(model.alpha_, 10.0);
    assert!(
        (model.best_score_ + 20.41867396359245).abs() < 1e-9,
        "{}",
        model.best_score_
    );
}

#[test]
fn the_ols_summary_keeps_its_constant_beside_features_of_other_scales() {
    let data = ds(df!(
        "a" => [1e8, 2e8, 3e8, 4e8], "b" => [1.0, -1.0, 1.0, -1.0], "y" => [1010.0, 1020.0, 1030.0, 1040.0]
    ).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let summary = model.try_summary(&data, "y").unwrap();
    assert!(
        (summary.params[0] - 1000.0).abs() < 1e-6,
        "{:?}",
        summary.params
    );
    assert!(
        (summary.rsquared - 1.0).abs() < 1e-9,
        "{}",
        summary.rsquared
    );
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
fn adaboost_refuses_votes_that_are_all_zero() {
    let data = ds(df!("x" => [0.0, 0.0, 1.0, 1.0, 1.0], "y" => ["a", "b", "a", "b", "b"]).unwrap());
    assert!(
        AdaBoostClassifier::new()
            .n_estimators(3)
            .learning_rate(5e-324)
            .try_fit(&data, "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "learning_rate""#)
            )
    );
}

#[test]
fn forest_regressors_at_the_ends_of_float64() {
    let data = ds(df!("x" => [1.0, 2.0], "y" => [1e308, 1e308]).unwrap());
    let mut forest = RandomForestRegressor::new().n_estimators(2);
    forest.fit(&data, "y");
    assert_eq!(
        forest
            .predict(&data)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<f64>>(),
        [1e308, 1e308]
    );
    // r2_score of one row is NaN, in scikit-learn and here.
    let mut one = ds(df!("x" => [1.0], "y" => [2.0]).unwrap());
    one.set_role("x", ColumnRole::Feature);
    let mut forest = RandomForestRegressor::new().n_estimators(3).oob_score(true);
    forest.fit(&one, "y");
    assert!(
        forest.oob_score_.unwrap().is_nan(),
        "{:?}",
        forest.oob_score_
    );
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("audit-forest-nan-oob.model");
    forest.save(&path);
    assert!(
        RandomForestRegressor::load(&path)
            .oob_score_
            .unwrap()
            .is_nan()
    );
    let four = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [1e308; 4]).unwrap());
    let mut forest = RandomForestRegressor::new()
        .n_estimators(10)
        .oob_score(true);
    forest.fit(&four, "y");
    assert_eq!(forest.oob_score_, Some(1.0));
}

#[test]
fn a_boxed_pipeline_saves_its_preprocessing() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let mut boxed: Box<dyn rusmlai::models::AnyModel> = Box::new(pipe.clone());
    boxed.fit(&data, "y");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("audit-boxed-pipeline.model");
    boxed.save(&path);
    let mut fitted = pipe;
    fitted.fit(&data, "y");
    assert_eq!(
        Pipeline::<LinearRegression>::load(&path).predict(&data),
        fitted.predict(&data)
    );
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
fn catboost_refuses_a_far_target_without_its_average() {
    let data = ds(
        df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [1e155, 1e155, 1e155 + 1e140, 1e155 + 1e140])
            .unwrap(),
    );
    assert!(
        CatBoostRegressor::new()
            .boost_from_average(false)
            .iterations(5)
            .try_fit(&data, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "target""#))
    );
}

#[test]
fn boosting_losses_of_huge_settings_stay_finite() {
    let x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
    let finite = |s: Series| s.f64().unwrap().into_no_null_iter().all(f64::is_finite);
    // LightGBM 4.7.0: 2.5e10 everywhere.
    let fair = ds(df!("x" => x.clone(), "y" => [1e10, 2e10, 3e10, 4e10]).unwrap());
    let mut model = LGBMRegressor::new()
        .objective("fair")
        .fair_c(1e300)
        .n_estimators(3)
        .min_child_samples(1);
    model.fit(&fair, "y");
    assert!(finite(model.predict(&fair)));
    let wide = ds(df!("x" => x, "y" => [-1e308, -1e308, 1e308, 1e308]).unwrap());
    // Its residuals pass f64::MAX (LightGBM: float32 garbage, ±2.7e37): refused.
    let mut model = LGBMRegressor::new()
        .objective("quantile")
        .alpha(0.5)
        .n_estimators(3)
        .min_child_samples(1);
    assert!(
        model
            .try_train_weighted(&wide, "y", &[1.0; 4])
            .unwrap()
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "target""#))
    );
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
fn a_score_against_another_target_is_no_train_score() {
    let dir = scratch("audit-other-target");
    std::fs::write(
        dir.join("t.csv"),
        "x,y,y2\n1,2,5\n2,4,1\n3,6,7\n4,8,2\n5,10,9\n",
    )
    .unwrap();
    let data = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data.drop(&["y2"]), "y");
    // The rows of the fit with another target: their metrics are of y2, so not a train score.
    let _ = model.score(&data, "y2");
    let _ = model.score(&data.drop(&["y2"]), "y");
    let lines: Vec<serde_json::Value> =
        std::fs::read_to_string(dir.join("metadata/t.models.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    let fit = lines.iter().find(|l| l["kind"] == "fit").unwrap()["data"].clone();
    let scores: Vec<bool> = lines
        .iter()
        .filter(|l| l["kind"] == "score")
        .map(|l| l["data"] == fit)
        .collect();
    assert_eq!(scores, [false, true]);
}

#[test]
fn curves_of_one_text_class_follow_scikit_learn() {
    let y = Series::new("y".into(), ["1", "1"]);
    let s = Series::new("s".into(), [0.2, 0.8]);
    // scikit-learn: average precision 0.0 (pos_label=1 is no text label), and the curves ask
    // for a pos_label.
    assert_eq!(try_average_precision_score(&y, &s, "").unwrap(), 0.0);
    assert!(
        try_roc_curve(&y, &s, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"OneClass { column: "y_true""#))
    );
    assert!(
        try_precision_recall_curve(&y, &s, "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"OneClass { column: "y_true""#))
    );
    let ones = Series::new("y".into(), [1, 1]);
    assert_eq!(try_average_precision_score(&ones, &s, "").unwrap(), 1.0);
    assert!(try_roc_curve(&ones, &s, "").is_ok());
}

#[test]
fn a_whole_float_pos_label_at_2_pow_53() {
    let big: i64 = 1 << 53;
    let y = Series::new("y".into(), [big, 0]);
    let s = Series::new("s".into(), [0.9, 0.1]);
    let (_, tpr, _) = try_roc_curve(&y, &s, "9007199254740992.0").unwrap();
    assert_eq!(tpr.last(), Some(&1.0));
    // One more than 2^53 is another label, which no row holds.
    assert!(
        try_precision_score(
            &y,
            &Series::new("p".into(), [big, 0]),
            "9007199254740993.0",
            "binary"
        )
        .is_err_and(
            |e| format!("{e:?}").starts_with(r#"UnknownClass { class: "9007199254740993.0""#)
        )
    );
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
fn roc_auc_of_a_one_class_classifier_names_one_class() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "a", "a", "a"]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let error = tree
        .try_evaluate(&data, "y", "roc_auc")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("1 class") && !error.contains("2 classes"),
        "{error}"
    );
}

#[test]
fn a_histogram_of_zero_and_the_least_subnormal() {
    // Two bars of one row each: half of 5e-324 rounds to 0, which put both rows in one bar.
    let svg = ds(df!("x" => [0.0, 5e-324]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert!(!svg.contains(">2<"), "a bar of 2 rows");
}

#[test]
fn describe_bar_leaves_out_bars_past_the_axis() {
    assert!(
        ds(df!("x" => [1e308, 1e308]).unwrap())
            .try_describe_bar("x", "sum")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    assert!(
        ds(df!("x" => [1.0]).unwrap())
            .try_describe_bar("x", "std")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    let svg = ds(df!("x" => [-1e308, 1e308]).unwrap())
        .describe_bar("x", "")
        .svg();
    assert!(!svg.contains(">Min<") && svg.contains(">Median<"));
}

#[test]
fn a_category_column_as_bool_and_a_saturated_catboost_leaf() {
    // pandas: a Categorical of strings astype(bool) is True where the text is not empty.
    let data = ds(df!("v" => [1.0, 2.0, 3.0], "s" => ["a", "b", "c"]).unwrap());
    let cut = data.assign(&[(
        "c",
        col("v").cut(vec![1.5], None::<Vec<String>>, false, false),
    )]);
    assert_eq!(
        cut.astype(&[("c", "bool")])
            .dataframe()
            .column("c")
            .unwrap()
            .bool()
            .unwrap()
            .iter()
            .collect::<Vec<Option<bool>>>(),
        [Some(true); 3]
    );
    // Three classes far apart with no l2 and a rate of 4: leaves saturate, and stay finite.
    let x: Vec<f64> = (0..30).map(f64::from).collect();
    let y: Vec<&str> = (0..30).map(|i| ["a", "b", "c"][i / 10]).collect();
    let classes = ds(df!("x" => x, "y" => y).unwrap());
    let mut model = CatBoostClassifier::new()
        .l2_leaf_reg(0.0)
        .learning_rate(4.0)
        .iterations(10);
    model.fit(&classes, "y");
    assert!(model.feature_importances_.iter().all(|v| v.is_finite()));
    assert_eq!(model.score(&classes, "y"), 1.0);
}

// A third review (2026-12-20).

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
fn the_journal_and_run_handle_follow_the_index() {
    let dir = scratch("audit-journal-index");
    std::fs::write(
        dir.join("t.csv"),
        "a,b,y\n1,5,2\n2,3,4\n3,8,6\n4,1,8\n5,2,11\n",
    )
    .unwrap();
    let data = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    // Columns in another order are the same rows: a train score.
    let _ = model.score(&data, "y");
    let _ = model.score(&data.select(&["b", "a", "y"]), "y");
    let lines: Vec<serde_json::Value> =
        std::fs::read_to_string(dir.join("metadata/t.models.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    let fit = lines.iter().find(|l| l["kind"] == "fit").unwrap()["data"].clone();
    assert!(
        lines
            .iter()
            .filter(|l| l["kind"] == "score")
            .all(|l| l["data"] == fit)
    );
    // Its weights and journal deleted, a refit writes both again.
    std::fs::remove_dir_all(dir.join("metadata/models")).unwrap();
    std::fs::remove_file(dir.join("metadata/t.journal.html")).unwrap();
    LinearRegression::new().fit(&data, "y");
    assert!(dir.join("metadata/t.journal.html").exists());
    // An index that can't be written: the model fits, with no run that points at nothing.
    let dir = scratch("audit-journal-unwritable");
    std::fs::write(
        dir.join("t.csv"),
        "a,b,y\n1,5,2\n2,3,4\n3,8,6\n4,1,8\n5,2,11\n",
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("metadata/t.models.jsonl")).unwrap();
    let mut model = LinearRegression::new();
    model.fit(&read_csv(dir.join("t.csv")), "y");
    assert!(model.run().is_none());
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
fn a_form_feed_in_a_label_draws_a_readable_chart() {
    let data = ds(df!("c" => ["a\u{c}b", "a\u{c}b", "c"]).unwrap());
    let path = scratch("audit-form-feed").join("c.png");
    data.countplot("c", "").save(&path);
    assert!(std::fs::metadata(&path).unwrap().len() > 0);
}

#[test]
fn ridge_positive_on_equal_columns_is_exact() {
    // scikit-learn (L-BFGS-B, tol 1e-10): [0.97411765, 0.97411765], intercept 0.25794118;
    // coordinate descent stopped at unequal halves.
    let x: Vec<f64> = (1..=8).map(f64::from).collect();
    let noise = [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, 0.0, -0.1];
    let y: Vec<f64> = x.iter().zip(noise).map(|(x, e)| 2.0 * x + e).collect();
    let mut model = Ridge::new().positive(true);
    model.fit(&ds(df!("a" => &x, "b" => &x, "y" => &y).unwrap()), "y");
    assert!(
        (model.coef_[0] - 0.97411765).abs() < 1e-7
            && (model.coef_[1] - model.coef_[0]).abs() < 1e-12,
        "{:?}",
        model.coef_
    );
    assert!((model.intercept_ - 0.2579411764705881).abs() < 1e-6);
    // A column the bound holds at 0, beside one it doesn't: [1.94833762, 0, 0.0051461].
    let b: Vec<f64> = x
        .iter()
        .zip([1.0, 0.0, 2.0, 0.0, 1.0, 3.0, 0.0, 1.0])
        .map(|(x, e)| -x + e)
        .collect();
    let c: Vec<f64> = x.iter().map(|x| x.sin()).collect();
    let mut model = Ridge::new().alpha(0.5).positive(true);
    model.fit(
        &ds(df!("a" => &x, "b" => b, "c" => c, "y" => y).unwrap()),
        "y",
    );
    for (got, want) in model.coef_.iter().zip([1.94833762, 0.0, 0.0051461]) {
        assert!((got - want).abs() < 1e-7, "{:?}", model.coef_);
    }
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
fn a_stacking_regressor_has_no_classes_and_only_predicts() {
    let data = ds(df!("x" => [0i64, 1, 2, 3, 4, 5], "y" => [0i64, 1, 2, 3, 4, 5]).unwrap());
    let mut stack = StackingRegressor::new()
        .add("lr", LinearRegression::new())
        .cv(2);
    stack.fit(&data, "y");
    assert!(stack.learned().get("classes_").is_none());
    assert!(
        stack
            .try_set_params(serde_json::json!({"stack_method": "predict_proba"}))
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "stack_method""#)
            )
    );
    assert!(
        stack
            .try_set_params(serde_json::json!({"stack_method": "predict"}))
            .is_ok()
    );
}

#[test]
fn box_and_violin_marks_past_ylim_are_not_drawn() {
    // A window on the top whisker only: no box, no median (matplotlib clips them).
    let y: Vec<f64> = (0..=10).map(f64::from).collect();
    let data = ds(df!("g" => ["a"; 11], "y" => y).unwrap());
    let boxes = data.boxplot("g", "y", "").ylim(9.0, 11.0).svg();
    assert!(
        !boxes.contains("fill-opacity=\"0.35\""),
        "a box past the window"
    );
    let violin = data.violinplot("g", "y", "").ylim(9.0, 11.0).svg();
    assert!(
        !violin.contains("r=\"2.6\"") && !violin.contains("stroke-width=\"5\""),
        "an inner box past the window"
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

// The 2026-12-20 review, its second round.

/// Every predicted value is a finite number.
fn finite(predicted: &Series) -> bool {
    predicted
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .all(|v| v.is_some_and(f64::is_finite))
}

/// Runs `f` on a thread, failing after `seconds` where it would hang.
fn within<T: Send + 'static>(seconds: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || send.send(f()).unwrap());
    receive
        .recv_timeout(std::time::Duration::from_secs(seconds))
        .expect("hung")
}

#[test]
fn ridge_positive_ends_where_its_steps_round_to_nothing() {
    let coef = within(60, || {
        let mut a = Ridge::new().positive(true);
        a.fit(
            &ds(df!("x" => [1e150, 2e150], "y" => [1e-180, 2e-180]).unwrap()),
            "y",
        );
        let mut b = Ridge::new().alpha(1e308).positive(true);
        b.fit(
            &ds(df!("x" => [1.0, 2.0, 3.0], "y" => [1e-20, 2e-20, 3e-20]).unwrap()),
            "y",
        );
        [a.coef_[0], b.coef_[0]]
    });
    assert!(coef.iter().all(|c| c.is_finite() && *c >= 0.0), "{coef:?}");
}

#[test]
fn ridge_positive_keeps_a_small_feature_beside_a_large_one() {
    // Ridge(positive=True): coef_ [0, 0.8].
    let data = ds(df!("a" => [-1e13, -1e13, 1e13, 1e13], "b" => [-1.0, 1.0, -1.0, 1.0], "y" => [1.0, 3.0, -3.0, -1.0]).unwrap());
    let mut model = Ridge::new().positive(true);
    model.fit(&data, "y");
    assert!(
        model.coef_[0] == 0.0 && (model.coef_[1] - 0.8).abs() < 1e-12,
        "{:?}",
        model.coef_
    );
}

#[test]
fn ridge_cv_gram_mode_splits_off_the_ones_exactly() {
    // RidgeCV(): alpha_ 0.1, best_score_ -4.0 (K = 2I, where the ones' eigenvalue repeats), and
    // alpha_ 10, best_score_ -9.98258683409464.
    let mut a = ds(df!("a" => [0.0, 1.0], "b" => [0.0, 1.0], "c" => [0.0, 1.0], "d" => [0.0, 1.0], "y" => [1.0, 3.0]).unwrap());
    for c in ["a", "b", "c", "d"] {
        a.set_role(c, ColumnRole::Feature);
    }
    let mut model = RidgeCV::new();
    model.fit(&a, "y");
    assert!(
        model.alpha_ == 0.1 && (model.best_score_ + 4.0).abs() < 1e-9,
        "{} {}",
        model.alpha_,
        model.best_score_
    );
    let b = ds(df!("a" => [0i64, 2, 0, 2], "b" => [1i64, 1, 0, 0], "c" => [1i64, 0, 0, 1], "d" => [2i64, 1, 0, 1], "y" => [1.0, 2.0, 4.0, 7.0]).unwrap());
    model.fit(&b, "y");
    assert!(
        model.alpha_ == 10.0 && (model.best_score_ + 9.98258683409464).abs() < 1e-9,
        "{} {}",
        model.alpha_,
        model.best_score_
    );
}

#[test]
fn tweedie_on_zero_targets_stays_finite() {
    let data = ds(df!("x" => [0.0, 0.0, 1.0, 1.0], "y" => [0.0, 0.0, 10.0, 10.0]).unwrap());
    let mut model = LGBMRegressor::new()
        .objective("tweedie")
        .tweedie_variance_power(1.9999)
        .min_child_samples(1)
        .min_child_weight(0.0)
        .min_data_in_bin(1)
        .n_estimators(2);
    model.fit(&data, "y");
    assert!(finite(&model.predict(&data)));
}

#[test]
fn a_gamma_bag_with_rows_out_of_the_bag_stays_finite() {
    let y: Vec<f64> = (0..20).map(|i| if i < 10 { 1e5 } else { 10.0 }).collect();
    let data = ds(df!("x" => (0..20).map(f64::from).collect::<Vec<f64>>(), "y" => y).unwrap());
    let mut bag = BaggingRegressor::new(
        HistGradientBoostingRegressor::new()
            .loss("gamma")
            .min_samples_leaf(1)
            .max_iter(3)
            .learning_rate(0.2),
    )
    .n_estimators(5);
    bag.fit(&data, "y");
    assert!(finite(&bag.predict(&data)));
}

#[test]
fn a_huge_positive_weight_keeps_probabilities() {
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [0i64, 0, 1, 1]).unwrap());
    let mut lgbm = LGBMClassifier::new()
        .scale_pos_weight(1e50)
        .min_child_samples(1)
        .min_data_in_bin(1)
        .n_estimators(2);
    lgbm.fit(&data, "y");
    // LightGBM 4.7.0: [0.5, 0.5] on every row. XGBoost 3.4.1 refuses the setting ("Out of
    // range value for scale_pos_weight").
    let p = lgbm.predict_proba(&data);
    assert!(
        p.dataframe().columns().iter().all(|c| c
            .f64()
            .unwrap()
            .into_no_null_iter()
            .all(|v| v.is_finite())),
        "{p}"
    );
    let mut params = XGBClassifier::new().params();
    params["scale_pos_weight"] = serde_json::json!(1e50);
    let error = XGBClassifier::new().try_set_params(params).unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::InvalidSetting {
                setting: "scale_pos_weight",
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn xgboost_absolute_and_quantile_losses_at_float32s_ends_stay_finite() {
    // XGBoost 3.4.1 predicts [-3e38] * 4.
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [-3e38, -3e38, -3e38, 3e38]).unwrap());
    let mut quantile = XGBRegressor::new()
        .objective("reg:quantileerror")
        .quantile_alpha(0.5);
    quantile.fit(&data, "y");
    assert!(finite(&quantile.predict(&data)));
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [-2e38, -2e38, 2e38, 2e38]).unwrap());
    let mut absolute = XGBRegressor::new()
        .objective("reg:absoluteerror")
        .base_score(-2e38);
    absolute.fit(&data, "y");
    assert!(finite(&absolute.predict(&data)));
}

#[test]
fn adaboost_weights_meet_class_weights_before_float32() {
    // scikit-learn predicts "b" everywhere.
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0], "y" => ["b", "b", "b", "b", "a"]).unwrap());
    let mut model = AdaBoostClassifier::new()
        .estimator(DecisionTreeClassifier::new().class_weight([("a", 0.0), ("b", 1.0)]))
        .learning_rate(100.0);
    model.fit(&data, "y");
    let predicted = model.predict(&data);
    assert!(
        predicted.str().unwrap().iter().all(|v| v == Some("b")),
        "{predicted}"
    );
}

#[test]
fn a_catboost_export_refuses_a_tree_that_is_not_symmetric() {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|v| {
            if *v < 10.0 {
                0.0
            } else if *v < 30.0 {
                5.0
            } else {
                6.0
            }
        })
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let dir = scratch("audit-catboost-asymmetric");
    let mut cat = CatBoostRegressor::new().iterations(1).depth(2);
    cat.fit(&data, "y");
    cat.save(dir.join("cat.model"));
    let mut lgbm = LGBMRegressor::new()
        .n_estimators(1)
        .num_leaves(3)
        .min_child_samples(1);
    lgbm.fit(&data, "y");
    lgbm.save(dir.join("lgbm.model"));
    // The CatBoost file's head with the LightGBM tree's bytes.
    let split = |bytes: &[u8]| -> usize {
        20 + u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize
    };
    let (a, b) = (
        std::fs::read(dir.join("cat.model")).unwrap(),
        std::fs::read(dir.join("lgbm.model")).unwrap(),
    );
    std::fs::write(
        dir.join("mixed.model"),
        [&a[..split(&a)], &b[split(&b)..]].concat(),
    )
    .unwrap();
    let mixed = CatBoostRegressor::load(dir.join("mixed.model"));
    let error = mixed.try_save_model(dir.join("out.json")).unwrap_err();
    assert!(error.to_string().contains("symmetric"), "{error}");
}

#[test]
fn ols_summary_keeps_the_constant_beside_dummies_and_a_large_feature() {
    // statsmodels: params [666.67, 1e-7, 333.33, 333.33], R² 1, df_model 2; with no constant,
    // [1e-7, 1000, 1000], R² 1, df_model 2.
    let data = ds(df!("a" => [1e8, 2e8, 3e8, 4e8], "d1" => [1.0, 0.0, 1.0, 0.0], "d2" => [0.0, 1.0, 0.0, 1.0], "y" => [1010.0, 1020.0, 1030.0, 1040.0]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let s = model.try_summary(&data, "y").unwrap();
    for (got, want) in s
        .params
        .iter()
        .zip([2000.0 / 3.0, 1e-7, 1000.0 / 3.0, 1000.0 / 3.0])
    {
        assert!(
            (got - want).abs() < 1e-6 * want.abs().max(1.0),
            "{:?}",
            s.params
        );
    }
    assert!(
        (s.rsquared - 1.0).abs() < 1e-9 && s.df_model == 2.0,
        "{} {}",
        s.rsquared,
        s.df_model
    );
    let mut model = LinearRegression::new().fit_intercept(false);
    model.fit(&data, "y");
    let s = model.try_summary(&data, "y").unwrap();
    for (got, want) in s.params.iter().zip([1e-7, 1000.0, 1000.0]) {
        assert!(
            (got - want).abs() < 1e-6 * want.abs().max(1.0),
            "{:?}",
            s.params
        );
    }
    assert!(
        (s.rsquared - 1.0).abs() < 1e-9 && s.df_model == 2.0 && s.fvalue.is_finite(),
        "{} {} {}",
        s.rsquared,
        s.df_model,
        s.fvalue
    );
}

#[test]
fn a_pos_label_past_2_53_reads_in_the_labels_type() {
    let big: i64 = 1 << 53;
    let t = Series::new("t".into(), [big as f64, big as f64]);
    let p = Series::new("p".into(), [big + 1, big]);
    // 2^53 + 1 is predicted once, never true: precision 0 (2^53 has precision 1).
    assert_eq!(
        try_precision_score(&t, &p, &(big + 1).to_string(), "binary").unwrap(),
        0.0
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
fn catboost_keeps_its_rate_and_its_bayesian_weights_within_reach() {
    for rate in [1e50, 1e-50] {
        let mut params = CatBoostRegressor::new().params();
        params["learning_rate"] = serde_json::json!(rate);
        let error = CatBoostRegressor::new().try_set_params(params).unwrap_err();
        assert!(
            matches!(
                error,
                ModelError::InvalidSetting {
                    setting: "learning_rate",
                    ..
                }
            ),
            "{error}"
        );
    }
    let x: Vec<f64> = (0..50).map(f64::from).collect();
    let data = ds(df!("x" => &x, "y" => x.iter().map(|v| v * 2.0).collect::<Vec<f64>>()).unwrap());
    let mut model = CatBoostRegressor::new()
        .iterations(5)
        .bootstrap_type("Bayesian")
        .bagging_temperature(1000.0)
        .l2_leaf_reg(0.0);
    model.fit(&data, "y");
    assert!(finite(&model.predict(&data)));
}

#[test]
fn a_warm_lasso_turned_positive_starts_at_zero_or_above() {
    let data = ds(df!("a" => [1.0, 2.0, 3.0, 4.0], "b" => [4.0, 1.0, 3.0, 2.0], "y" => [-1.0, -2.0, -3.0, -4.0]).unwrap());
    let mut model = Lasso::new().alpha(0.01).warm_start(true);
    model.fit(&data, "y");
    assert!(model.coef_[0] < 0.0);
    let mut model = model.positive(true);
    model.fit(&data, "y");
    assert!(model.coef_.iter().all(|c| *c >= 0.0), "{:?}", model.coef_);
}

#[test]
fn the_mean_of_pairwise_sums_that_cancel_overflows_to_its_share() {
    let x: Vec<f64> = std::iter::repeat_n(1e308, 128)
        .chain(std::iter::repeat_n(-1e308, 128))
        .collect();
    assert_eq!(ds(df!("x" => x).unwrap()).mean().to_list("x"), [0.0]);
}

#[test]
fn a_dummy_quantile_of_wide_values_is_finite() {
    let mut model = DummyRegressor::new().strategy("quantile").quantile(0.5);
    model.fit(
        &ds(df!("x" => [0.0, 1.0], "y" => [-1e308, 1e308]).unwrap()),
        "y",
    );
    assert_eq!(model.constant_, Some(0.0));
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
fn an_unfitted_column_transformer_refuses_to_transform() {
    let data = ds(df!("x" => [1.0, 2.0]).unwrap());
    assert!(matches!(
        ColumnTransformer::new()
            .remainder("passthrough")
            .try_transform(&data),
        Err(PreprocessError::NotFitted { .. })
    ));
}

#[test]
fn r2_of_subnormal_targets_is_exact() {
    // Exact: R² of [0, 5e-324] against [0, 0] is -1; against [0, 1e308] it is below any f64.
    // scikit-learn 1.9.1 gives 1.0 and 0.0 (its total of squares is 0, forced finite).
    let t = Series::new("t".into(), [0.0, f64::from_bits(1)]);
    assert_eq!(r2_score(&t, &Series::new("p".into(), [0.0, 0.0])), -1.0);
    assert_eq!(
        r2_score(&t, &Series::new("p".into(), [0.0, 1e308])),
        f64::NEG_INFINITY
    );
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

#[test]
fn append_after_incomplete_record_spares_the_new_record() {
    use rusmlai::metadata::utils::{append_jsonl, read_jsonl, write_jsonl};
    use std::{fs::File, io::Write};
    let dir = std::env::temp_dir().join(format!("rusmlai-scoped-journal-{}", std::process::id()));
    let path = dir.join("plots.jsonl");
    write_jsonl(&path, (21, 31), &[7u32]).unwrap();
    File::options()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"{\"truncated\":")
        .unwrap();
    assert_eq!(read_jsonl::<u32>(&path, (21, 31)).unwrap(), [7]);
    append_jsonl(&path, &11u32).unwrap();
    let records = read_jsonl::<u32>(&path, (21, 31)).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(records, [7, 11]);
}
