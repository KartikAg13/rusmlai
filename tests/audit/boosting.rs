//! Audit checks: boosting.

use super::*;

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
