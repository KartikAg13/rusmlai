//! Audit checks: linear.

use super::*;

#[test]
fn a_model_refuses_a_dataset_with_no_rows() {
    let empty = ds(df!("x" => Vec::<f64>::new(), "y" => Vec::<f64>::new()).unwrap());
    let error = LinearRegression::new().try_fit(&empty, "y").unwrap_err();
    assert!(error.to_string().contains("no rows"), "{error}");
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
fn a_dummy_regressor_knows_an_empty_target_name() {
    let data = ds(df!("" => [1.0, 2.0, 3.0]).unwrap());
    let mut dummy = DummyRegressor::new();
    dummy.fit(&data, "");
    assert_eq!(dummy.target(), Some(""));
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
fn a_warm_logistic_start_with_no_curvature_starts_again() {
    // scikit-learn: the warm start (coef 10.2) on the flipped rows scores 1.0.
    let mut model = LogisticRegression::new().C(f64::INFINITY).warm_start(true);
    model.fit(&ds(df!("x" => [-1.0, 1.0], "y" => [0i64, 1]).unwrap()), "y");
    let flipped = ds(df!("x" => [-100.0, 100.0], "y" => [1i64, 0]).unwrap());
    model.fit(&flipped, "y");
    assert_eq!(model.score(&flipped, "y"), 1.0);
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
fn a_dummy_quantile_of_wide_values_is_finite() {
    let mut model = DummyRegressor::new().strategy("quantile").quantile(0.5);
    model.fit(
        &ds(df!("x" => [0.0, 1.0], "y" => [-1e308, 1e308]).unwrap()),
        "y",
    );
    assert_eq!(model.constant_, Some(0.0));
}
