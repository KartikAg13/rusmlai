//! Audit checks: trees.

use super::*;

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
