//! Audit checks: selection.

use super::*;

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
fn a_stack_ending_in_a_ridge_classifier_has_no_probabilities() {
    let stack = StackingClassifier::new()
        .add("t", DecisionTreeClassifier::new())
        .final_estimator(RidgeClassifier::new());
    assert!(!stack.has_predict_proba());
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
fn logistic_c_inf_in_a_grid() {
    let data =
        ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0i64, 0, 1, 0, 1, 1]).unwrap());
    let mut search = GridSearchCV::new(LogisticRegression::new())
        .param_grid("C", [f64::INFINITY, 1.0])
        .cv(2);
    search.fit(&data, "y");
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
