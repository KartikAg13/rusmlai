//! The error variants no other test reaches, and the hints in the messages: each error says
//! what went wrong, with the values, and what to do.

mod common;

use rusmlai::metrics::try_log_loss;
use rusmlai::polars::prelude::{NamedFrom, Series, col, lit};
use rusmlai::{prelude::*, steps};

fn students() -> Dataset {
    read_csv("tests/fixtures/data/students.csv")
}

#[test]
fn an_unknown_column_suggests_the_closest_name() {
    let error: String = students().try_select(&["nmae"]).unwrap_err().to_string();
    assert!(error.contains("Did you mean 'name'?"), "{error}");
    let error: String = students().try_select(&["grade"]).unwrap_err().to_string();
    assert!(!error.contains("Did you mean"), "{error}");
}

#[test]
fn a_column_transformer_add_reading_a_missing_column_suggests_one() {
    let mut prep = ColumnTransformer::new().add("num", &["cgpaa"], steps![StandardScaler::new()]);
    let error: String = prep
        .try_fit(&students().select(&["age", "cgpa"]))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("add 'num' reads column 'cgpaa'") && error.contains("Did you mean 'cgpa'?"),
        "{error}"
    );
}

#[test]
fn to_csv_into_a_folder_that_does_not_exist_says_where() {
    let mut ds = students();
    let path = std::env::temp_dir()
        .join("rusmlai-no-such-folder")
        .join("deeper")
        .join("out.csv");
    let error = ds.try_to_csv(&path).unwrap_err();
    assert!(
        matches!(error, DatasetError::Write { .. } | DatasetError::Polars(_)),
        "{error}"
    );
    assert!(
        error.to_string().contains("out.csv") || error.to_string().contains("No such file"),
        "{error}"
    );
}

#[test]
fn a_csv_that_cannot_be_read_names_the_file_and_the_fix() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("errors-csv");
    std::fs::create_dir_all(&dir).unwrap();
    let message = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes).unwrap();
        let error = try_read_csv(dir.join(name)).unwrap_err();
        assert!(matches!(error, DatasetError::Read { .. }), "{error}");
        assert!(error.to_string().contains(name), "{error}");
        error.to_string()
    };
    // The quoted comma and line end are one field; the long line is the fifth.
    let error = message("long.csv", b"a,b\n\"1,\n1\",2\n\n3,4,5\n");
    assert!(
        error.contains("line 5 has 3 fields, but the header has 2"),
        "{error}"
    );
    assert!(message("long.tsv", b"a\tb\r\n1\t2\t3\r\n").contains("line 2 has 3 fields"));
    assert!(message("latin1.csv", b"name,x\ncaf\xe9,1\n").contains("iconv"));
    message("empty.csv", b"");
    let error = try_read_csv(&dir).unwrap_err().to_string();
    assert!(error.contains("it is a folder"), "{error}");
    let error = try_read_parquet(dir.join("latin1.csv"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("latin1.csv"), "{error}");
    let error = try_read_sql("SELECT 1", "sqlite:///data.db").unwrap_err();
    assert!(
        matches!(error, DatasetError::InvalidOption { option: "con", .. }),
        "{error}"
    );
    assert!(error.to_string().contains("a SQLite file path"), "{error}");
}

#[test]
fn a_polars_failure_says_what_and_drops_the_query_plan() {
    let ds = Dataset::new(df!("x" => [1.0, 2.0]).unwrap(), "");
    let text = Dataset::new(df!("x" => ["a", "b"]).unwrap(), "");
    let error: String = ds
        .try_merge(&text, &["x"], "inner")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("join keys") && error.ends_with("cast one side with Dataset::astype"),
        "{error}"
    );
    let error: String = ds
        .try_query(col("nope").gt(lit(1)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("nope") && !error.contains("Resolved plan"),
        "{error}"
    );
}

#[test]
fn a_label_a_classifier_never_saw_is_named() {
    let y_true = Series::new("y".into(), ["a", "b", "c"]);
    let proba = Dataset::new(
        df!("a" => [0.5, 0.5, 0.5], "b" => [0.5, 0.5, 0.5]).unwrap(),
        "",
    );
    let error: String = try_log_loss(&y_true, &proba).unwrap_err().to_string();
    assert!(error.contains("'c'"), "{error}");
}

#[test]
fn warnings_print_once_and_are_collected() {
    set_warnings(false);
    let _ = take_warnings();
    let ds = Dataset::new(df!("x" => [1.0, 1.0, 1.0]).unwrap(), "");
    for _ in 0..3 {
        let _ = KBinsDiscretizer::new()
            .strategy("uniform")
            .fit_transform(&ds);
    }
    let seen: Vec<String> = take_warnings();
    assert_eq!(
        seen.iter().filter(|w| w.contains("constant")).count(),
        1,
        "{seen:?}"
    );
    // A score nothing records computes no log loss, so a label fit never saw warns nothing.
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(
        &Dataset::new(
            df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "a", "b", "b"]).unwrap(),
            "",
        ),
        "y",
    );
    let unseen = Dataset::new(df!("x" => [1.0, 4.0], "y" => ["a", "c"]).unwrap(), "");
    assert_eq!(tree.score(&unseen, "y"), 0.5);
    let seen: Vec<String> = take_warnings();
    assert!(!seen.iter().any(|w| w.contains("log loss")), "{seen:?}");
    set_warnings(true);
}

// One test per error variant that no other test or doc example names, each raised through a
// public `try_*` call and matched by variant. Not reachable from the public API, so not here:
// the `Polars` wrappers (a Polars failure rusmlai does not cause on purpose),
// `DatasetError::Metadata` (`MetadataError` only wraps a Polars failure),
// `ModelError::Solve` (an eigendecomposition of a p x p matrix that does not converge) and
// `ModelError::Split` (nothing in `models` returns a `SplitError`). `PlotError::InvalidOption`
// and `PlotError::OptionNotAllowed` are panics, tested at the end of this file.

fn frame(ds: polars::prelude::DataFrame) -> Dataset {
    Dataset::new(ds, "")
}

fn letters(values: &[&str]) -> Dataset {
    frame(df!("c" => values).unwrap())
}

#[test]
fn a_transform_before_fit_is_not_fitted() {
    let error = OneHotEncoder::new()
        .try_transform(&letters(&["a", "b"]))
        .unwrap_err();
    assert!(
        matches!(error, PreprocessError::NotFitted { .. }),
        "{error}"
    );
}

#[test]
fn a_category_fit_never_saw_is_named_at_transform() {
    let mut encoder = OneHotEncoder::new();
    encoder.fit(&letters(&["a", "b"]));
    let error = encoder.try_transform(&letters(&["a", "z"])).unwrap_err();
    assert!(
        matches!(&error, PreprocessError::UnknownAtTransform { category: Some(c), .. } if c == "z"),
        "{error}"
    );
}

#[test]
fn a_category_outside_the_given_list_is_named_at_fit() {
    let error = OrdinalEncoder::new()
        .categories(&[&["a"]])
        .try_fit(&letters(&["a", "b"]))
        .unwrap_err();
    assert!(
        matches!(&error, PreprocessError::UnknownCategory { categories, .. } if categories == "b"),
        "{error}"
    );
}

#[test]
fn one_category_list_per_column() {
    let error = OneHotEncoder::new()
        .categories(&[&["a"], &["b"]])
        .try_fit(&letters(&["a"]))
        .unwrap_err();
    assert!(
        matches!(
            error,
            PreprocessError::InvalidOption {
                option: "categories",
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn a_target_encoder_fit_without_the_target_says_so() {
    let mut prep = ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]);
    let error = prep.try_fit(&letters(&["a", "b"])).unwrap_err();
    assert!(
        matches!(
            error,
            PreprocessError::NeedsTarget {
                step: "TargetEncoder"
            }
        ),
        "{error}"
    );
}

#[test]
fn a_target_encoder_step_that_fails_in_a_pipeline_passes_its_message_up() {
    // A target with nulls fails inside the encoder's own fit, and comes out as one step error.
    let ds = frame(
        df!("c" => ["a", "b", "a", "b"], "y" => [Some(1.0), None, Some(0.0), Some(1.0)]).unwrap(),
    );
    let mut prep = ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]);
    let y = ds
        .dataframe()
        .column("y")
        .unwrap()
        .as_materialized_series()
        .clone();
    let error = prep
        .try_fit_with_target(&ds.select(&["c"]), &y)
        .unwrap_err();
    assert!(matches!(error, PreprocessError::Step(_)), "{error}");
}

#[test]
fn a_transform_without_a_column_fit_saw_names_it() {
    let ds = frame(df!("x" => [1.0, 2.0], "c" => ["a", "b"]).unwrap());
    let mut prep = ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]);
    prep.fit(&ds);
    let error = prep.try_transform(&ds.select(&["c"])).unwrap_err();
    assert!(
        matches!(&error, PreprocessError::MissingColumn { column } if column == "x"),
        "{error}"
    );
}

#[test]
fn an_add_reading_an_unknown_column_is_unknown_column() {
    let mut prep = ColumnTransformer::new().add("num", &["cgpaa"], steps![StandardScaler::new()]);
    let error = prep
        .try_fit(&students().select(&["age", "cgpa"]))
        .unwrap_err();
    assert!(
        matches!(error, PreprocessError::UnknownColumn { .. }),
        "{error}"
    );
}

#[test]
fn a_scaler_on_text_wraps_the_dataset_error() {
    let error = StandardScaler::new()
        .try_fit(&letters(&["a", "b"]))
        .unwrap_err();
    assert!(
        matches!(
            error,
            PreprocessError::Dataset(DatasetError::ColumnNotNumeric { .. })
        ),
        "{error}"
    );
}

#[test]
fn a_target_with_nulls_does_not_fit() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => [Some(1.0), None, Some(3.0)]).unwrap());
    let error = LinearRegression::new().try_fit(&ds, "y").unwrap_err();
    assert!(matches!(error, ModelError::TargetNulls { .. }), "{error}");
}

#[test]
fn a_regressor_refuses_a_text_target_and_names_the_way_out() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => ["low", "high", "low"]).unwrap());
    for error in [
        LinearRegression::new().try_fit(&ds, "y").unwrap_err(),
        DecisionTreeRegressor::new().try_fit(&ds, "y").unwrap_err(),
    ] {
        assert!(
            matches!(&error, ModelError::TargetNotNumeric { column, dtype } if column == "y" && dtype == "str"),
            "{error}"
        );
        assert!(error.to_string().contains("LogisticRegression"), "{error}");
    }
}

#[test]
fn a_dataset_of_only_the_target_has_no_features() {
    let error = LinearRegression::new()
        .try_fit(&frame(df!("y" => [1.0, 2.0, 3.0]).unwrap()), "y")
        .unwrap_err();
    assert!(matches!(error, ModelError::NoFeatures { .. }), "{error}");
}

#[test]
fn a_linear_model_refuses_text_and_nulls_in_its_features() {
    let text = frame(df!("c" => ["a", "b", "c"], "y" => [1.0, 2.0, 3.0]).unwrap());
    let error = LinearRegression::new().try_fit(&text, "y").unwrap_err();
    assert!(matches!(error, ModelError::NotNumeric { .. }), "{error}");
    let nulls = frame(df!("x" => [Some(1.0), None, Some(3.0)], "y" => [1.0, 2.0, 3.0]).unwrap());
    let error = LinearRegression::new().try_fit(&nulls, "y").unwrap_err();
    assert!(matches!(error, ModelError::FeatureNulls { .. }), "{error}");
}

#[test]
fn a_classifier_refuses_a_continuous_target() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0.5, 1.5, 0.5, 1.5]).unwrap());
    let error = LogisticRegression::new().try_fit(&ds, "y").unwrap_err();
    assert!(
        matches!(error, ModelError::ContinuousTarget { .. }),
        "{error}"
    );
}

/// Fits `model` on a target of one class and checks that it predicts that class, and with
/// `rest` that the class's probability is 1 minus `rest` (the library's second column).
fn learns_one_class<C: Classifier>(mut model: C, ds: &Dataset, rest: Option<f64>) {
    model.try_fit(ds, "y").unwrap();
    assert_eq!(model.try_score(ds, "y").unwrap(), 1.0);
    let predicted = model.try_predict(ds).unwrap();
    assert_eq!(
        predicted.str().unwrap().iter().collect::<Vec<_>>(),
        [Some("a"); 3]
    );
    if let Some(rest) = rest {
        let shares = model.try_predict_proba(ds).unwrap();
        let names = shares.dataframe().get_column_names();
        assert_eq!(names.len(), 1, "{names:?}");
        for p in shares.to_list(names[0].as_str()) {
            assert!(
                (1.0 - p - rest).abs() <= 1e-3 * rest + 1e-15,
                "{p} against 1 - {rest}"
            );
        }
    }
}

#[test]
fn one_class_fits_where_scikit_learn_fits_it() {
    // scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0: these learn classes_ = ['a'] and
    // predict 'a'. The boosters' second column holds the rest, 1 - p[:, 0]: 2.2e-15
    // (HistGradientBoostingClassifier, 3 rounds), 1.0e-6 (XGBoost), 1.0e-15 (LightGBM).
    // LogisticRegression raises "needs samples of at least 2 classes", CatBoost "Target
    // contains only one unique value".
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => ["a", "a", "a"]).unwrap());
    learns_one_class(DecisionTreeClassifier::new(), &ds, Some(0.0));
    learns_one_class(
        RandomForestClassifier::new().n_estimators(3),
        &ds,
        Some(0.0),
    );
    learns_one_class(ExtraTreesClassifier::new().n_estimators(3), &ds, Some(0.0));
    learns_one_class(
        BaggingClassifier::new(DecisionTreeClassifier::new()).n_estimators(3),
        &ds,
        Some(0.0),
    );
    learns_one_class(AdaBoostClassifier::new().n_estimators(3), &ds, Some(0.0));
    learns_one_class(
        HistGradientBoostingClassifier::new().max_iter(3),
        &ds,
        Some(2.220446049250313e-15),
    );
    learns_one_class(XGBClassifier::new().n_estimators(3), &ds, Some(9.999969e-7));
    learns_one_class(
        LGBMClassifier::new().n_estimators(3),
        &ds,
        Some(1.0000000036274914e-15),
    );
    learns_one_class(RidgeClassifier::new(), &ds, None);
    let error = LogisticRegression::new().try_fit(&ds, "y").unwrap_err();
    assert!(matches!(error, ModelError::OneClass { .. }), "{error}");
    let error = CatBoostClassifier::new()
        .iterations(3)
        .try_fit(&ds, "y")
        .unwrap_err();
    assert!(matches!(error, ModelError::OneClass { .. }), "{error}");
}

#[test]
fn a_float32_target_is_checked_as_a_float64_one() {
    let target = |y: [f32; 4]| frame(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => y).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.try_fit(&target([0.0, 1.0, 0.0, 1.0]), "y").unwrap();
    assert_eq!(tree.classes_, ["0.0", "1.0"]);
    for (y, fraction) in [
        ([0.5, 1.0, 0.0, 1.0], true),
        ([f32::NAN, 1.0, 0.0, 1.0], false),
        ([f32::INFINITY, 1.0, 0.0, 1.0], false),
    ] {
        let error = DecisionTreeClassifier::new()
            .try_fit(&target(y), "y")
            .unwrap_err();
        match fraction {
            true => assert!(
                matches!(error, ModelError::ContinuousTarget { .. }),
                "{error}"
            ),
            false => assert!(matches!(error, ModelError::NotFinite { .. }), "{error}"),
        }
    }
}

#[test]
fn a_text_feature_has_at_most_255_categories() {
    // Each name twice: a column of 300 unique names would be an identifier, which fit leaves out.
    let names: Vec<String> = (0..600).map(|i| format!("c{}", i % 300)).collect();
    let y: Vec<f64> = (0..600).map(f64::from).collect();
    let ds = frame(df!("c" => &names, "y" => &y).unwrap());
    let error = HistGradientBoostingRegressor::new()
        .try_fit(&ds, "y")
        .unwrap_err();
    assert!(
        matches!(error, ModelError::TooManyCategories { .. }),
        "{error}"
    );
}

#[test]
fn a_categorical_feature_that_changes_type_is_named() {
    let ds = frame(df!("c" => ["a", "b", "a", "b"], "y" => [1.0, 2.0, 1.0, 2.0]).unwrap());
    let mut model = HistGradientBoostingRegressor::new().max_iter(2);
    model.fit(&ds, "y");
    let error = model
        .try_predict(&frame(df!("c" => [1.0, 2.0]).unwrap()))
        .unwrap_err();
    assert!(matches!(error, ModelError::CategoryType { .. }), "{error}");
}

#[test]
fn a_missing_target_wraps_the_dataset_error() {
    let error = LinearRegression::new()
        .try_fit(&frame(df!("x" => [1.0, 2.0]).unwrap()), "y")
        .unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::Dataset(DatasetError::ColumnNotFound { .. })
        ),
        "{error}"
    );
}

#[test]
fn a_pipeline_wraps_its_preprocessing_error() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 3.0]).unwrap());
    let prep = ColumnTransformer::new().add("num", &["nope"], steps![StandardScaler::new()]);
    let error = Pipeline::new(prep, LinearRegression::new())
        .try_fit(&ds, "y")
        .unwrap_err();
    assert!(
        matches!(
            error,
            ModelError::Preprocess(PreprocessError::UnknownColumn { .. })
        ),
        "{error}"
    );
}

#[test]
fn a_run_needs_a_cache_and_must_exist() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => [2.0, 4.1, 6.0]).unwrap());
    let error = LinearRegression::new()
        .try_load_run(&ds, "r01")
        .unwrap_err();
    assert!(matches!(error, ModelError::NoCache), "{error}");
    let error = ds.try_journal().unwrap_err();
    assert!(matches!(error, ModelError::NoCache), "{error}");

    let csv = common::scratch_csv("errors-run");
    let ds = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let error = LinearRegression::new()
        .try_load_run(&ds, "r01")
        .unwrap_err();
    assert!(
        error.to_string().contains("no runs yet: fit a model"),
        "{error}"
    );
    LinearRegression::new().fit(&ds, "cgpa");
    let error = LinearRegression::new()
        .try_load_run(&ds, "r99")
        .unwrap_err();
    assert!(matches!(error, ModelError::RunNotFound { .. }), "{error}");
    assert!(error.to_string().contains("one run, r01"), "{error}");
}

#[test]
fn a_saved_file_loads_only_as_its_own_model() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("errors-load");
    std::fs::create_dir_all(&dir).unwrap();
    let ds = frame(df!("x" => [1.0, 2.0, 3.0], "y" => [2.0, 4.1, 6.0]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&ds, "y");
    model.save(dir.join("linear.model"));

    let error = Ridge::try_load_from(dir.join("linear.model")).unwrap_err();
    assert!(matches!(error, ModelError::RunMismatch { .. }), "{error}");
    let error = LinearRegression::try_load_from(dir.join("missing.model")).unwrap_err();
    assert!(matches!(error, ModelError::Io(_)), "{error}");
    assert!(
        error.to_string().contains("could not read") && error.to_string().contains("missing.model"),
        "{error}"
    );
    let error = model
        .try_save(dir.join("no/such/folder.model"))
        .unwrap_err();
    assert!(
        error.to_string().contains("could not write") && error.to_string().contains("folder.model"),
        "{error}"
    );

    // The right header around JSON that does not parse: a tampered file.
    let mut bytes: Vec<u8> = b"RUSMLAI\0".to_vec();
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(9u64.to_le_bytes());
    bytes.extend(b"{not json");
    std::fs::write(dir.join("tampered.model"), bytes).unwrap();
    let error = LinearRegression::try_load_from(dir.join("tampered.model")).unwrap_err();
    assert!(matches!(error, ModelError::Learned(_)), "{error}");

    // A Pipeline names itself after its model, so only its preprocessing tells the files apart.
    let mut pipeline = Pipeline::new(
        ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    pipeline.fit(&ds, "y");
    pipeline.save(dir.join("pipeline.model"));
    let error = LinearRegression::try_load_from(dir.join("pipeline.model")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Pipeline::<LinearRegression>::load"),
        "{error}"
    );
    let error = Pipeline::<LinearRegression>::try_load_from(dir.join("linear.model")).unwrap_err();
    assert!(
        error.to_string().contains("LinearRegression::load"),
        "{error}"
    );
}

#[test]
fn a_continuous_target_encoder_target_with_nulls_does_not_fit() {
    let ds = frame(
        df!("c" => ["a", "b", "a", "b"], "y" => [Some(1.0), None, Some(3.0), Some(4.0)]).unwrap(),
    );
    let error = TargetEncoder::new()
        .target_type("continuous")
        .cv(2)
        .try_fit(&ds, "y")
        .unwrap_err();
    assert!(
        matches!(error, ModelError::TargetNulls { nulls: 1, .. }),
        "{error}"
    );
}

#[test]
fn hill_climbing_refuses_a_target_with_nulls_or_nan() {
    let ds = frame(
        df!("m1" => [0.1, 0.4, 0.8], "m2" => [0.2, 0.3, 0.9], "y" => [Some(0.0), None, Some(1.0)])
            .unwrap(),
    );
    let error = HillClimbing::new().try_fit(&ds, "y").unwrap_err();
    assert!(matches!(error, ModelError::TargetNulls { .. }), "{error}");
    let ds = frame(
        df!("m1" => [0.1, 0.4, 0.8], "m2" => [0.2, 0.3, 0.9], "y" => [0.0, f64::NAN, 1.0]).unwrap(),
    );
    let error = HillClimbing::new().try_fit(&ds, "y").unwrap_err();
    assert!(matches!(error, ModelError::NotFinite { .. }), "{error}");
}

#[test]
fn fit_eval_set_leaves_out_identifiers_and_refuses_a_class_training_never_saw() {
    let x: Vec<f64> = (0..40).map(|i| (i * 7 % 13) as f64).collect();
    let y: Vec<i64> = x.iter().map(|v| i64::from(*v > 6.0)).collect();
    let mut train = frame(
        df!("id" => (0..40i64).collect::<Vec<i64>>(), "x" => x.clone(), "y" => y.clone()).unwrap(),
    );
    train.set_role("id", ColumnRole::Identifier);
    let eval = frame(df!("id" => [100i64, 101], "x" => [1.0, 9.0], "y" => [0i64, 1]).unwrap());
    let mut model = XGBClassifier::new().n_estimators(3);
    model.try_fit_eval_set(&train, "y", &eval).unwrap();
    assert_eq!(model.feature_names_in_, ["x"]);
    let eval = frame(df!("id" => [100i64, 101], "x" => [1.0, 9.0], "y" => [0i64, 2]).unwrap());
    let error = model.try_fit_eval_set(&train, "y", &eval).unwrap_err();
    assert!(
        matches!(&error, ModelError::UnknownClass { class, .. } if class == "2"),
        "{error}"
    );
}

// A chained chart option fails at the caller's line (a panic), so these two variants never
// come back as values. A panicking figure draws and writes nothing.

#[test]
#[should_panic(expected = ".cmap(): ")]
fn an_unknown_color_map_is_an_invalid_option() {
    let _ = students()
        .heatmap("batch", "passed", "", "")
        .cmap("no-such-map");
}

#[test]
#[should_panic(expected = "does not work on a")]
fn an_option_a_chart_does_not_take_is_refused() {
    let _ = students().pie("batch").xlim(0.0, 1.0);
}

#[test]
fn bad_sample_weights_are_refused_before_training() {
    let ds = frame(df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0, 0, 1, 1, 1]).unwrap());
    for weights in [
        vec![f32::NAN, 1.0, 1.0, 1.0, 1.0],
        vec![-1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0; 5],
        vec![1.0; 4],
    ] {
        let mut ridge = RidgeClassifier::new();
        let error = ridge
            .try_train_weighted(&ds, "y", &weights)
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(
                error,
                ModelError::InvalidSetting {
                    setting: "sample_weight",
                    ..
                }
            ),
            "{error}"
        );
        assert!(ridge.coef_.is_empty());
        let error = DecisionTreeClassifier::new()
            .try_train_weighted(&ds, "y", &weights)
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(
                error,
                ModelError::InvalidSetting {
                    setting: "sample_weight",
                    ..
                }
            ),
            "{error}"
        );
    }
    // A row of weight 0 counts as a row left out.
    let mut zero = RidgeClassifier::new();
    zero.try_train_weighted(&ds, "y", &[0.0, 1.0, 1.0, 1.0, 1.0])
        .unwrap()
        .unwrap();
    let mut dropped = RidgeClassifier::new();
    dropped
        .try_train(
            &frame(df!("x" => [2.0, 3.0, 4.0, 5.0], "y" => [0, 1, 1, 1]).unwrap()),
            "y",
        )
        .unwrap();
    assert!((zero.coef_[0][0] - dropped.coef_[0][0]).abs() < 1e-12);
}

#[test]
fn a_file_that_is_not_there_or_not_readable_is_named() {
    let error = try_read_csv("tests/fixtures/data/no-such.csv").unwrap_err();
    assert!(
        matches!(&error, DatasetError::FileNotFound { path, .. } if path.ends_with("no-such.csv")),
        "{error}"
    );
    let error = try_read_excel("tests/fixtures/data/students.xlsx", "nope").unwrap_err();
    assert!(
        matches!(&error, DatasetError::SheetNotFound { sheet, .. } if sheet == "nope"),
        "{error}"
    );
    let error = try_read_excel("tests/fixtures/data/students.csv", "").unwrap_err();
    assert!(matches!(error, DatasetError::Read { .. }), "{error}");
    let error = try_read_sql("SELECT * FROM nope", "tests/fixtures/data/students.db").unwrap_err();
    assert!(
        matches!(&error, DatasetError::Read { reason, .. } if reason.contains("nope")),
        "{error}"
    );
}

#[test]
fn an_option_value_a_dataset_method_does_not_take_is_named() {
    let error = students()
        .try_drop_duplicates(&["batch"], "middle")
        .unwrap_err();
    assert!(
        matches!(&error, DatasetError::InvalidOption { option: "keep", value, .. } if value == "middle"),
        "{error}"
    );
}

#[test]
fn a_stratify_class_of_one_row_cannot_be_split() {
    let ds = letters(&["a", "a", "a", "b"]);
    let error = rusmlai::dataset::split::try_train_test_split(&ds, 0.5, 42, "c").unwrap_err();
    assert!(
        matches!(&error, rusmlai::dataset::split::SplitError::ClassTooSmall { class, .. } if class == "b"),
        "{error}"
    );
}

#[test]
fn a_metric_counts_the_nulls_of_its_input() {
    let y = Series::new("y".into(), [1.0, 2.0, 3.0]);
    let gaps = Series::new("p".into(), [Some(1.0), None, None]);
    let error = rusmlai::metrics::try_r2_score(&y, &gaps).unwrap_err();
    assert!(
        matches!(error, ModelError::MetricNulls { nulls: 2, .. }),
        "{error}"
    );
}

#[test]
fn a_histogram_needs_1_to_1000_bins_and_a_column() {
    let Err(error) = students().try_hist("cgpa", "", 0) else {
        panic!("cgpa drew a chart")
    };
    assert!(
        matches!(error, rusmlai::plot::error::PlotError::InvalidBins(0)),
        "{error}"
    );
    let Err(error) = students().try_hist("gpa", "", 10) else {
        panic!("gpa drew a chart")
    };
    assert!(
        matches!(
            error,
            rusmlai::plot::error::PlotError::Dataset(DatasetError::ColumnNotFound { .. })
        ),
        "{error}"
    );
}
