//! Audit checks: metrics.

use super::*;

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

#[test]
fn mae_of_values_whose_sum_overflows_is_a_number() {
    let t = Series::new("t".into(), [1e308, 1e308]);
    let p = Series::new("p".into(), [0.0, 0.0]);
    assert_eq!(mean_absolute_error(&t, &p), 1e308);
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
fn regression_metrics_stay_exact_for_integers_past_2_53_on_any_row() {
    let big: i64 = 1 << 53;
    let y_true = Series::new("t".into(), [0, big + 1]);
    let y_pred = Series::new("p".into(), [0, big + 2]);
    assert_eq!(mean_absolute_error(&y_true, &y_pred), 0.5);
    assert_eq!(mean_squared_error(&y_true, &y_pred), 0.5);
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
