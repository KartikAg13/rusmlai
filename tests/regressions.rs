//! One test per bug found by the 2026-11-29 review (`review_hydrogen.md`), each failing
//! before its fix: crashes, wrong numbers, the `Pipeline` cache, and small differences from
//! scikit-learn, pandas, XGBoost and LightGBM. The expected values come from those libraries.

mod common;

use rusmlai::plot::error::PlotError;
use rusmlai::polars::prelude::{
    Column, DataFrame, DataType, IntoLazy, NamedFrom, Series, col, lit,
};
use rusmlai::{models::AnyModel, prelude::*, steps};

fn frame(df: DataFrame) -> Dataset {
    Dataset::new(df, "")
}

/// 597 distinct x, 3 missing, and a target that steps at 150: with `max_bins` 600 every value is its own
/// two-byte bucket, and the impure nodes below the root take the path for nodes with fewer
/// rows than buckets, which marked buckets in a 256-bit set.
fn wide() -> Dataset {
    let x: Vec<f64> = (0..600).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|v| if *v < 150.0 { 0.0 } else { 100.0 + v % 5.0 })
        .collect();
    // Three missing values (all with y = 0): the missing bucket is the last one, 600.
    let x: Vec<f64> = x
        .iter()
        .map(|v| {
            if [10.0, 20.0, 30.0].contains(v) {
                f64::NAN
            } else {
                *v
            }
        })
        .collect();
    frame(df!("x" => &x, "y" => &y).unwrap())
}

#[test]
fn trees_with_more_than_256_buckets_grow_small_nodes() {
    let ds: Dataset = wide();
    let mut shallow: DecisionTreeRegressor =
        DecisionTreeRegressor::new().max_bins(600).max_depth(3);
    shallow.fit(&ds, "y");
    let mut full: DecisionTreeRegressor = DecisionTreeRegressor::new().max_bins(600);
    full.fit(&ds, "y");
    assert_eq!(
        full.score(&ds, "y"),
        1.0,
        "one bucket per value: a full tree learns every row"
    );
    let mut boosted: XGBRegressor = XGBRegressor::new()
        .max_bin(600)
        .n_estimators(5)
        .max_depth(3);
    boosted.fit(&ds, "y");
    assert!(boosted.score(&ds, "y") > 0.9);
}

#[test]
fn kbins_whose_bins_are_all_too_narrow_put_every_row_in_bin_0() {
    // scikit-learn 1.9 (ordinal): bin_edges_ [0.0], n_bins_ 0, every row 0 (one-hot crashes there).
    let ds: Dataset = frame(df!("x" => [0.0, 1e-9, 2e-9, 3e-9, 4e-9, 5e-9]).unwrap());
    let mut kbins: KBinsDiscretizer = KBinsDiscretizer::new()
        .n_bins(3)
        .strategy("quantile")
        .encode("ordinal");
    assert_eq!(kbins.fit_transform(&ds).to_list("x"), [0.0; 6]);
    assert_eq!(kbins.n_bins_["x"], 0);
    // One-hot would have no column (scikit-learn crashes): a clear error instead.
    assert!(
        KBinsDiscretizer::new()
            .n_bins(3)
            .strategy("quantile")
            .try_fit_transform(&ds)
            .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "encode""#))
    );
}

#[test]
fn lgbm_weighted_quantile_interpolates_inside_the_values() {
    // lightgbm 4.7: LGBMRegressor(objective="quantile", alpha=0.1, n_estimators=1,
    // min_child_samples=100).fit(X, y, sample_weight=w).predict(X) == 3.0000002
    let ds: Dataset =
        frame(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0.0, 10.0, 20.0, 100.0]).unwrap());
    let mut model: LGBMRegressor = LGBMRegressor::new()
        .objective("quantile")
        .alpha(0.1)
        .n_estimators(1)
        .min_child_samples(100);
    model
        .try_train_weighted(&ds, "y", &[1.0, 1.0, 1.0, 10.0])
        .unwrap()
        .unwrap();
    let predicted: f64 = model.predict(&ds).f64().unwrap().get(0).unwrap();
    assert!((predicted - 3.0).abs() < 1e-5, "{predicted}");

    let error = LGBMRegressor::new()
        .objective("quantile")
        .alpha(1.5)
        .try_fit(&wide(), "y")
        .unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::InvalidSetting {
                setting: "alpha",
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn a_target_encoder_with_smooth_0_gives_an_unseen_category_the_prior() {
    // scikit-learn: TargetEncoder(smooth=0.0, cv=2, shuffle=False) -> [0.0, 0.0, 0.5, 0.5]
    let ds: Dataset = frame(df!("c" => ["a", "a", "a", "b"], "y" => [0i64, 1, 0, 1]).unwrap());
    let mut encoder: TargetEncoder = TargetEncoder::new().smooth(0.0).cv(2).shuffle(false);
    assert_eq!(
        encoder.fit_transform(&ds, "y").to_list("c"),
        [0.0, 0.0, 0.5, 0.5]
    );
}

#[test]
fn clip_keeps_nan_and_swaps_bounds_given_the_wrong_way_round() {
    // pandas: s.clip(2, 8) == s.clip(8, 2) == [2.0, 5.0, 8.0, NaN]
    let ds: Dataset = frame(df!("v" => [1.0, 5.0, 10.0, f64::NAN]).unwrap());
    for (lower, upper) in [(2.0, 8.0), (8.0, 2.0)] {
        let held: Vec<f64> = ds.clip(lower, upper).to_list("v");
        assert_eq!(held[..3], [2.0, 5.0, 8.0], "clip({lower}, {upper})");
        assert!(held[3].is_nan(), "clip({lower}, {upper}): {held:?}");
    }
}

#[test]
fn value_counts_leaves_nan_out() {
    // pandas: Series([1.0, 2.0, nan, nan]).value_counts() == {1.0: 1, 2.0: 1}
    let ds: Dataset = frame(df!("a" => [1.0, 2.0, f64::NAN, f64::NAN]).unwrap());
    let counts: Dataset = ds.value_counts("a", false);
    assert_eq!(counts.height(), 2, "{counts}");
    assert!(counts.to_list("a").iter().all(|v| v.is_finite()));
}

#[test]
fn round_keeps_float32() {
    let ds: Dataset =
        frame(DataFrame::new(2, vec![Column::new("v".into(), [1.25f32, 2.5])]).unwrap());
    let rounded: Dataset = ds.round(1);
    assert_eq!(
        rounded.dataframe().column("v").unwrap().dtype(),
        &DataType::Float32
    );
    assert_eq!(rounded.to_list("v"), [f64::from(1.2f32), 2.5]);
}

#[test]
fn a_regplot_line_cut_by_ylim_keeps_its_slope() {
    // y = x for x in 0..3, shown for y in 1..2: the line runs from (1, 1) to (2, 2). The plot
    // spans x 0..3 over pixels 82..684 and y 1..2 over pixels 399..114; clamping each end
    // drew (0, 1)-(3, 2) instead, a slope of 1/3.
    let ds: Dataset = frame(df!("x" => [0.0, 1.0, 2.0, 3.0], "y" => [0.0, 1.0, 2.0, 3.0]).unwrap());
    let svg: String = ds.regplot("x", "y", "").ylim(1.0, 2.0).svg();
    let line: &str = svg
        .split("<line")
        .find(|l| l.contains("<title>y = "))
        .unwrap();
    let at = |name: &str| -> f64 {
        line.split(&format!("{name}=\""))
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let x_of = |x: f64| 82.0 + x * (684.0 - 82.0) / 3.0;
    assert!(
        (at("x1") - x_of(1.0)).abs() < 0.5 && (at("x2") - x_of(2.0)).abs() < 0.5,
        "{line}"
    );
    assert!(
        (at("y1") - 399.0).abs() < 0.5 && (at("y2") - 114.0).abs() < 0.5,
        "{line}"
    );
}

#[test]
#[should_panic(expected = ".hue_order(): name at least one hue group")]
fn an_empty_hue_order_is_refused() {
    let ds: Dataset = frame(df!("x" => [1.0, 2.0, 3.0, 2.5], "h" => ["a", "b", "a", "b"]).unwrap());
    let _ = ds.kdeplot("x", "h").hue_order(&[]); // drew NaN and inf coordinates
}

#[test]
fn a_pairplot_column_named_twice_is_drawn_once() {
    let ds: Dataset = frame(df!("x1" => [1.0, 2.0, 3.0], "x2" => [3.0, 1.0, 2.0]).unwrap());
    let twice: String = ds.pairplot(&["x1", "x1"], "").svg();
    let once: String = ds.pairplot(&["x1"], "").svg();
    assert_eq!(twice.matches(">x1<").count(), once.matches(">x1<").count());
}

#[test]
fn a_hist_whose_hue_is_always_missing_has_nothing_to_draw() {
    let ds: Dataset =
        frame(df!("x" => [1.0, 2.0, 3.0], "h" => [None::<&str>, None, None]).unwrap());
    assert!(matches!(
        ds.try_hist("x", "h", 10),
        Err(PlotError::EmptyResult(_))
    ));
}

#[test]
fn a_pipeline_with_a_target_encoder_uses_the_model_cache() {
    let csv = common::scratch_csv("regressions-te-cache");
    let ds: Dataset = read_csv(&csv).select(&["batch", "age", "cgpa"]).dropna(&[]);
    let pipeline = || {
        let prep = ColumnTransformer::new()
            .add(
                "te",
                &["batch"],
                steps![TargetEncoder::new().target_type("continuous")],
            )
            .add("num", &["age"], steps![StandardScaler::new()]);
        Pipeline::new(prep, LinearRegression::new())
    };
    let mut first = pipeline();
    first.fit(&ds, "cgpa");
    assert!(
        first.model.run().is_some(),
        "the encoder's output lost the CSV's path"
    );
    // And the run loads back: the same cross-fitted encodings hash the same.
    let mut loaded = pipeline();
    loaded.try_load_run(&ds, "r01").unwrap();
    assert_eq!(loaded.model.coef_, first.model.coef_);
}

/// x and x + 8 scale to the same rows, so the hash of the preprocessed rows can't tell them
/// apart: the run's saved preprocessing does.
#[test]
fn a_pipeline_run_refuses_raw_rows_that_scale_to_its_rows() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("regressions-prep-run");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("shift.csv");
    frame(df!("x" => [-1.0, 1.0, -1.0, 1.0], "y" => [-1.0, 1.0, -1.0, 1.0]).unwrap()).to_csv(&csv);
    let ds: Dataset = read_csv(&csv);
    let pipeline = || {
        Pipeline::new(
            ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]),
            LinearRegression::new(),
        )
    };
    let mut first = pipeline();
    first.fit(&ds, "y");
    let shifted: Dataset = ds.assign(&[("x", col("x") + lit(8.0))]);
    let error = pipeline()
        .try_load_run(&shifted, "r01")
        .unwrap_err()
        .to_string();
    assert!(error.contains("learned other values"), "{error}");
    let mut back = pipeline();
    back.try_load_run(&ds, "r01").unwrap();
    assert_eq!(back.predict(&ds), first.predict(&ds));
}

/// x and x + 8 scale to the same rows, so a fit on each is one run: either raw rows load it.
#[test]
fn a_pipeline_run_loads_from_the_raw_rows_of_each_fit_that_made_it() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("regressions-prep-two");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("shift.csv");
    frame(df!("x" => [-1.0, 1.0, -1.0, 1.0], "y" => [-1.0, 1.0, -1.0, 1.0]).unwrap()).to_csv(&csv);
    let ds: Dataset = read_csv(&csv);
    let pipeline = || {
        Pipeline::new(
            ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]),
            LinearRegression::new(),
        )
    };
    pipeline().fit(&ds, "y");
    let shifted: Dataset = ds.assign(&[("x", col("x") + lit(8.0))]);
    pipeline().fit(&shifted, "y");
    let mut back = pipeline();
    back.try_load_run(&ds, "r01").unwrap();
    let mut moved = pipeline();
    moved.try_load_run(&shifted, "r01").unwrap();
    assert_eq!(moved.predict(&shifted), back.predict(&ds));
    let error = pipeline()
        .try_load_run(&ds.assign(&[("x", col("x") + lit(3.0))]), "r01")
        .unwrap_err()
        .to_string();
    assert!(error.contains("learned other values"), "{error}");
}

/// A passthrough constant column: fit leaves it out whether or not its stats existed before,
/// and `load_run` hashes the same columns. It was left out only when something had computed
/// its stats, so a fresh read trained on other columns and refused to load its own run.
#[test]
fn a_pipeline_leaves_out_the_same_columns_on_every_run() {
    let csv = common::scratch_csv("regressions-roles");
    let load = || {
        read_csv(&csv)
            .select(&["age", "cgpa"])
            .dropna(&[])
            .assign(&[("k", lit(1.0))])
    };
    let pipeline = || {
        let prep = ColumnTransformer::new()
            .add("num", &["age"], steps![StandardScaler::new()])
            .remainder("passthrough");
        Pipeline::new(prep, LinearRegression::new())
    };
    let ds: Dataset = load();
    let _ = ds.try_role("k"); // something earlier computed k's stats
    let mut first = pipeline();
    first.fit(&ds, "cgpa");
    let mut fresh = pipeline();
    fresh.fit(&load(), "cgpa");
    assert_eq!(fresh.model.feature_names_in_, first.model.feature_names_in_);
    assert_eq!(first.model.feature_names_in_, ["num__age"]);
    pipeline().try_load_run(&load(), "r01").unwrap();
}

#[test]
fn a_forest_oob_score_of_a_constant_target_is_1() {
    // scikit-learn: RandomForestRegressor(oob_score=True) on y = [5.0] * 6 -> oob_score_ 1.0
    let ds: Dataset = frame(df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y" => [5.0; 6]).unwrap());
    let mut forest: RandomForestRegressor = RandomForestRegressor::new()
        .n_estimators(20)
        .oob_score(true);
    forest.fit(&ds, "y");
    assert_eq!(forest.oob_score_, Some(1.0));
}

#[test]
fn f1_of_only_the_negative_label_is_0() {
    // scikit-learn: f1_score([0] * 5, [0] * 5) == 0.0 (pos_label 1 has no rows); [1] * 5 -> 1.0
    let zeros = Series::new("y".into(), [0i64; 5]);
    let ones = Series::new("y".into(), [1i64; 5]);
    assert_eq!(f1_score(&zeros, &zeros, "", "binary"), 0.0);
    assert_eq!(f1_score(&ones, &ones, "", "binary"), 1.0);
}

#[test]
fn xgb_clamps_a_logistic_base_score_of_0_and_refuses_one_below_0() {
    // xgboost 3.4: XGBClassifier(base_score=0.0, n_estimators=3) predicts 6.05e-6 for every
    // row (it starts at 1e-6); -0.5 is an error. The log of 0 used to pin every row to 0.
    let ds: Dataset = frame(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0i64, 0, 1, 1]).unwrap());
    let mut model: XGBClassifier = XGBClassifier::new().base_score(0.0).n_estimators(3);
    model.fit(&ds, "y");
    let p: Vec<f64> = model.predict_proba(&ds).to_list("1");
    assert!(p.iter().all(|v| (v - 6.05e-6).abs() < 1e-7), "{p:?}");
    let error = XGBClassifier::new()
        .base_score(-0.5)
        .try_fit(&ds, "y")
        .unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::InvalidSetting {
                setting: "base_score",
                ..
            }
        ),
        "{error}"
    );
    // XGBoost: "`base_score` must be greater than 0 for gamma regression".
    let positive: Dataset =
        frame(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [1.0, 2.0, 3.0, 4.0]).unwrap());
    let error = XGBRegressor::new()
        .objective("reg:gamma")
        .base_score(0.0)
        .try_fit(&positive, "y")
        .unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::InvalidSetting {
                setting: "base_score",
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn an_all_missing_text_column_kept_by_the_imputer_stays_missing() {
    // scikit-learn: SimpleImputer(strategy="most_frequent", keep_empty_features=True) on an
    // all-None object column gives None, a number column 0.
    let ds: Dataset = frame(df!("s" => [None::<&str>, None], "x" => [1.0, 2.0]).unwrap());
    let out: Dataset = SimpleImputer::new()
        .strategy("most_frequent")
        .keep_empty_features(true)
        .fit_transform(&ds);
    assert_eq!(
        out.dataframe().column("s").unwrap().null_count(),
        2,
        "{out}"
    );
}

#[test]
fn the_imputer_fills_nan_by_default() {
    // scikit-learn: SimpleImputer(add_indicator=True) on [1, nan, 5, nan] gives [1, 3, 5, 3] and
    // the indicator [0, 1, 0, 1]; fit on [1, 2, 3], it fills a NaN met only in transform with 2.
    let ds: Dataset = frame(df!("x" => [Some(1.0), Some(f64::NAN), Some(5.0), None]).unwrap());
    let out: Dataset = SimpleImputer::new().add_indicator(true).fit_transform(&ds);
    assert_eq!(out.to_list("x"), [1.0, 3.0, 5.0, 3.0]);
    assert_eq!(out.to_list("missingindicator_x"), [0.0, 1.0, 0.0, 1.0]);
    let mut imputer: SimpleImputer = SimpleImputer::new();
    imputer.fit(&frame(df!("x" => [1.0, 2.0, 3.0]).unwrap()));
    assert_eq!(
        imputer
            .transform(&frame(df!("x" => [f64::NAN]).unwrap()))
            .to_list("x"),
        [2.0]
    );
}

/// A fit that fails keeps the last good fit: the same predictions come back. A `Pipeline`
/// refits its preprocessing before its model, so a model that then refused the rows left a
/// scaler of the new rows in front of the old weights.
#[test]
fn a_failed_refit_keeps_the_last_good_fit() {
    let good: Dataset =
        frame(df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0i64, 0, 0, 1, 1, 1]).unwrap());
    // LogisticRegression needs two classes: the scaler fits these rows, the model refuses them.
    let one_class: Dataset = frame(df!("x" => [10.0, 20.0, 30.0], "y" => [1i64, 1, 1]).unwrap());
    let prep = ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]);
    let mut pipe = Pipeline::new(prep, LogisticRegression::new());
    pipe.fit(&good, "y");
    let before: Dataset = pipe.predict_proba(&good);
    assert!(
        pipe.try_fit(&one_class, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"OneClass { column: "y""#))
    );
    assert_eq!(pipe.predict_proba(&good).dataframe(), before.dataframe());
    assert!(
        pipe.try_train(&one_class, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"OneClass { column: "y""#))
    );
    assert_eq!(pipe.predict_proba(&good).dataframe(), before.dataframe());

    // A plain model refuses NaN features before it changes anything.
    let mut linear = LinearRegression::new();
    linear.fit(&good, "y");
    let before: Series = linear.predict(&good);
    let nan: Dataset = frame(df!("x" => [1.0, f64::NAN, 3.0], "y" => [5i64, 6, 7]).unwrap());
    assert!(
        linear
            .try_fit(&nan, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"NotFinite { column: "x""#))
    );
    assert_eq!(linear.predict(&good), before);
}

#[test]
fn a_pipeline_inside_a_pipeline_loads_its_run() {
    let csv = common::scratch_csv("regressions-nested-run");
    let ds: Dataset = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let nested = || {
        let inner = Pipeline::new(
            ColumnTransformer::new().add("scale", &["num__age"], steps![MinMaxScaler::new()]),
            LinearRegression::new(),
        );
        Pipeline::new(
            ColumnTransformer::new().add("num", &["age"], steps![StandardScaler::new()]),
            inner,
        )
    };
    let mut first = nested();
    first.fit(&ds, "cgpa");
    let mut loaded = nested();
    loaded.try_load_run(&ds, "r01").unwrap();
    assert_eq!(loaded.predict(&ds), first.predict(&ds));
}

// Guards against the complaints that other libraries' users report most (2026-12-22): leakage,
// categories matched by place, columns that differ from fit's, and runs that don't repeat.

/// 240 rows: a number, a whole number, a text column, a number target and a class.
fn mixed() -> Dataset {
    let n: usize = 240;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 7.0).collect();
    let k: Vec<i64> = (0..n).map(|i| ((i * 53) % 17) as i64).collect();
    let c: Vec<&str> = (0..n)
        .map(|i| ["b", "a", "d", "c"][(i * 7 % 11) % 4])
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| x[i] * 2.0 + k[i] as f64 + if c[i] == "a" { 9.0 } else { 0.0 } + (i % 5) as f64)
        .collect();
    let class: Vec<&str> = y
        .iter()
        .map(|v| if *v > 25.0 { "hi" } else { "lo" })
        .collect();
    frame(df!("x" => x, "k" => k, "c" => c, "y" => y, "class" => class).unwrap())
}

/// `rows` of `ds` as a table of its own, with no stats, roles or buckets of the parent.
fn alone(ds: &Dataset, rows: &[u32]) -> Dataset {
    let rows = Series::new("rows".into(), rows)
        .cast(&DataType::UInt32)
        .unwrap();
    frame(ds.dataframe().take(rows.u32().unwrap()).unwrap())
}

/// Each model that draws at random or reads its features another way, with its target.
fn models_and_targets() -> Vec<(Box<dyn AnyModel>, &'static str)> {
    let regressors: Vec<Box<dyn AnyModel>> = vec![
        Box::new(LinearRegression::new()),
        Box::new(DecisionTreeRegressor::new().max_features(1)),
        Box::new(RandomForestRegressor::new().n_estimators(8).max_features(1)),
        Box::new(ExtraTreesRegressor::new().n_estimators(8)),
        Box::new(BaggingRegressor::new(DecisionTreeRegressor::new())),
        Box::new(
            HistGradientBoostingRegressor::new()
                .max_iter(8)
                .subsample(0.6)
                .max_features(0.5),
        ),
        Box::new(
            XGBRegressor::new()
                .n_estimators(8)
                .subsample(0.6)
                .colsample_bytree(0.5),
        ),
        Box::new(XGBRegressor::new().n_estimators(8).rate_drop(0.5)),
        Box::new(
            LGBMRegressor::new()
                .n_estimators(20)
                .data_sample_strategy("goss"),
        ),
        Box::new(LGBMRegressor::new().n_estimators(8).boosting_type("dart")),
        Box::new(CatBoostRegressor::new().iterations(8)),
        Box::new(
            StackingRegressor::new()
                .add("tree", DecisionTreeRegressor::new().max_depth(3))
                .add("ridge", Ridge::new()),
        ),
    ];
    let classifiers: Vec<Box<dyn AnyModel>> = vec![
        Box::new(LogisticRegression::new()),
        Box::new(RandomForestClassifier::new().n_estimators(8)),
        Box::new(AdaBoostClassifier::new().n_estimators(5)),
        Box::new(CatBoostClassifier::new().iterations(8)),
    ];
    let with = |target: &'static str| move |model| (model, target);
    regressors
        .into_iter()
        .map(with("y"))
        .chain(classifiers.into_iter().map(with("class")))
        .collect()
}

#[test]
fn a_pipeline_fits_its_preprocessing_on_each_fold_s_training_rows_only() {
    let ds: Dataset = mixed();
    let ds: Dataset = ds.select(&["x", "k", "c", "y"]);
    ds.describe(); // the whole table's stats are known, and must not reach a fold
    let cv = KFold::new().n_splits(4).shuffle(true).random_state(3);
    let prep = || {
        ColumnTransformer::new()
            .add("num", &["x", "k"], steps![StandardScaler::new()])
            .add("text", &["c"], steps![TargetEncoder::new()])
    };
    // By hand: each step fitted alone on the training rows of a fold, never on its test rows.
    let by_hand = |alpha: f64| -> Vec<f64> {
        cv.split(&ds)
            .iter()
            .map(|(train, test)| {
                let (train, test): (Dataset, Dataset) = (alone(&ds, train), alone(&ds, test));
                let (mut scaler, mut encoder) = (StandardScaler::new(), TargetEncoder::new());
                let parts = |scaled: Dataset, coded: Dataset, y: &Dataset| {
                    let mut columns: Vec<Column> = scaled.dataframe().columns().to_vec();
                    columns.extend(
                        coded
                            .dataframe()
                            .columns()
                            .iter()
                            .filter(|c| c.name() != "y")
                            .cloned(),
                    );
                    columns.push(
                        y.dataframe()
                            .columns()
                            .iter()
                            .find(|c| c.name() == "y")
                            .unwrap()
                            .clone(),
                    );
                    frame(DataFrame::new(y.height(), columns).unwrap())
                };
                let text: Dataset = train.select(&["c", "y"]);
                let coded: Dataset = encoder.fit_transform(&text, "y");
                let input: Dataset = parts(
                    scaler.fit_transform(&train.select(&["x", "k"])),
                    coded,
                    &train,
                );
                let mut ridge: Ridge = Ridge::new().alpha(alpha);
                ridge.fit(&input, "y");
                let input: Dataset = parts(
                    scaler.transform(&test.select(&["x", "k"])),
                    encoder.transform(&test.select(&["c"])),
                    &test,
                );
                r2_score(
                    &input
                        .dataframe()
                        .column("y")
                        .unwrap()
                        .as_materialized_series()
                        .clone(),
                    &ridge.predict(&input),
                )
            })
            .collect()
    };
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9);
    let (weak, strong): (Vec<f64>, Vec<f64>) = (by_hand(0.5), by_hand(500.0));
    let scores: Vec<f64> = cross_val_score(
        &Pipeline::new(prep(), Ridge::new().alpha(0.5)),
        &ds,
        "y",
        cv,
        "r2",
    );
    assert!(close(&scores, &weak), "{scores:?} {weak:?}");
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut grid = GridSearchCV::new(Pipeline::new(prep(), Ridge::new()))
        .param_grid("alpha", [0.5, 500.0])
        .cv(cv)
        .scoring("r2");
    grid.fit(&ds, "y");
    let mut random = RandomizedSearchCV::new(Pipeline::new(prep(), Ridge::new()))
        .param_distributions("alpha", [0.5, 500.0])
        .n_iter(2)
        .cv(cv)
        .scoring("r2");
    random.fit(&ds, "y");
    for means in [&grid.cv_results_, &random.cv_results_].map(|r| r.to_list("mean_test_score")) {
        let mut means: Vec<f64> = means;
        means.sort_by(f64::total_cmp);
        assert!(
            close(&means, &[mean(&strong), mean(&weak)]),
            "{means:?} {weak:?} {strong:?}"
        );
    }
}

#[test]
fn a_category_is_matched_by_its_value_never_by_its_place() {
    let ds: Dataset = mixed().select(&["c", "k", "y"]);
    // Rows where the first category seen, the count of each and the categories present differ.
    let rows: Vec<u32> = (0..240)
        .rev()
        .filter(|i| ["a", "d"].contains(&["b", "a", "d", "c"][((i * 7 % 11) % 4) as usize]))
        .collect();
    let some: Dataset = alone(&ds, &rows);
    // The same whole numbers as floats: 3 and 3.0 are one category.
    let floats: Dataset = frame(
        some.dataframe()
            .clone()
            .lazy()
            .with_column(col("k").cast(DataType::Float64))
            .collect()
            .unwrap(),
    );
    let same = |name: &str, all: &Dataset, part: Dataset| {
        assert!(
            alone(all, &rows)
                .dataframe()
                .equals_missing(part.dataframe()),
            "{name}: {} {}",
            alone(all, &rows),
            part
        );
    };
    let x: [&str; 2] = ["c", "k"];
    let mut hot = OneHotEncoder::new();
    hot.fit(&ds.select(&x));
    let mut ordinal = OrdinalEncoder::new();
    ordinal.fit(&ds.select(&x));
    let mut count = CountEncoder::new();
    count.fit(&ds.select(&x));
    let mut target = TargetEncoder::new();
    target.fit(&ds, "y");
    for part in [&some, &floats] {
        same(
            "OneHotEncoder",
            &hot.transform(&ds.select(&x)),
            hot.transform(&part.select(&x)),
        );
        same(
            "OrdinalEncoder",
            &ordinal.transform(&ds.select(&x)),
            ordinal.transform(&part.select(&x)),
        );
        same(
            "CountEncoder",
            &count.transform(&ds.select(&x)),
            count.transform(&part.select(&x)),
        );
        same(
            "TargetEncoder",
            &target.transform(&ds.select(&x)),
            target.transform(&part.select(&x)),
        );
    }
    // The models that take categories themselves.
    let models: Vec<Box<dyn AnyModel>> = vec![
        Box::new(
            HistGradientBoostingRegressor::new()
                .max_iter(5)
                .categorical_features(&["c", "k"]),
        ),
        Box::new(XGBRegressor::new().n_estimators(5)),
        Box::new(LGBMRegressor::new().n_estimators(5)),
        Box::new(CatBoostRegressor::new().iterations(5)),
    ];
    for mut model in models {
        model.try_train(&ds, "y").unwrap();
        let all: Dataset = model.try_predict_method(&ds, "predict").unwrap();
        for part in [&some, &floats] {
            same(
                model.name(),
                &all,
                model.try_predict_method(part, "predict").unwrap(),
            );
        }
    }
}

#[test]
fn predict_names_a_missing_column_and_reads_the_others_by_name() {
    let ds: Dataset = mixed().drop(&["c"]);
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("num", &["x", "k"], steps![StandardScaler::new()]),
        Ridge::new(),
    );
    let models = models_and_targets()
        .into_iter()
        .chain([(Box::new(pipe) as Box<dyn AnyModel>, "y")]);
    for (mut model, target) in models {
        let train: Dataset = ds.select(&["x", "k", target]);
        model.try_train(&train, target).unwrap();
        let wanted: Dataset = model.try_predict_method(&train, "predict").unwrap();
        // Another order, no target and columns `fit` never saw: the same prediction.
        let other: DataFrame = df!("extra" => vec!["?"; 240], "k" => ds.to_list("k"), "id" => (0..240).collect::<Vec<i32>>(), "x" => ds.to_list("x")).unwrap();
        let found: Dataset = model.try_predict_method(&frame(other), "predict").unwrap();
        assert!(
            found.dataframe().equals(wanted.dataframe()),
            "{}",
            model.name()
        );
        let error: String = model
            .try_predict_method(&ds.select(&["x", target]), "predict")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("'k'") && error.contains("fit"),
            "{}: {error}",
            model.name()
        );
    }
}

#[test]
fn the_same_seed_gives_the_same_model_to_the_bit() {
    for (model, target) in models_and_targets() {
        let fit = || {
            // A table of its own, so nothing is left over from the other fit, and no cache file.
            let mut model: Box<dyn AnyModel> = model.clone();
            model
                .try_train(&mixed().select(&["x", "k", target]), target)
                .unwrap();
            let mut weights: Vec<u8> = Vec::new();
            model.write_weights(&mut weights).unwrap();
            (model.learned().to_string(), weights)
        };
        assert!(fit() == fit(), "{} {}", model.name(), model.params());
    }
    let split = || train_test_split(&mixed(), 0.25, 7, "");
    let ((a, b), (c, d)) = (split(), split());
    assert!(a.dataframe().equals(c.dataframe()) && b.dataframe().equals(d.dataframe()));
}
