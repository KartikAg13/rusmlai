//! The contract every model keeps, through the public API only. Each model, on the same
//! synthetic rows:
//!
//! - fits, and predicts one finite value (or one known class) per row;
//! - gives the same predictions when the same settings fit the same rows again;
//! - gives the same predictions after `save` and `load`;
//! - learns the signal: R² above 0.5 (accuracy above 0.75) on rows it never saw;
//! - a classifier gives one probability column per class, sorted like `classes_`, each in
//!   [0, 1], each row summing to 1, and `predict` picks the most likely class.
//!
//! The data is built with `Dataset::new`, which has no CSV and so no model cache: every fit
//! trains. One test at the end checks the cache on a scratch copy of the fixture.

mod common;

use std::{fs, path::PathBuf};

use rusmlai::polars::prelude::*;
use rusmlai::{prelude::*, steps};

const ROWS: usize = 300;
const TRAIN: usize = 240;
const FEATURES: [&str; 4] = ["x0", "x1", "x2", "x3"];

/// Four features uniform in [-10, 10), from a fixed linear congruential generator, so every
/// run draws the same rows. x3 is noise the models should learn to ignore.
fn features() -> Vec<Vec<f64>> {
    let mut state: u64 = 42;
    let flat: Vec<f64> = (0..4 * ROWS)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
        })
        .collect();
    flat.chunks(ROWS).map(<[f64]>::to_vec).collect()
}

/// What the features hold besides four floats.
#[derive(Clone, Copy, PartialEq)]
enum Mix {
    /// Four finite floats.
    Plain,
    /// x3 (the noise feature) missing in every 7th row.
    Nulls,
    /// Nulls, and a text column `g` ("p" / "q" / "r") that moves the target by +6 / 0 / −6.
    Text,
}

/// The rows with one target: `y` (a number), `label` ("no" / "yes"), `flag` (0 / 1, an
/// integer), `kind` ("a" / "b" / "c") or `level` (2 / 10 / 20, the bands of `kind`: numbers
/// sort 2, 10, 20, where their text would sort 10, 2, 20). Every target follows 3·x0 − 2·x1 + 0.5·x2 (plus `g`
/// with [`Mix::Text`]) plus a little noise.
fn table(target: &str, mix: Mix) -> Dataset {
    let x: Vec<Vec<f64>> = features();
    let group = |i: usize| ["p", "q", "r"][i % 3];
    let shift = |i: usize| {
        if mix == Mix::Text {
            [6.0, 0.0, -6.0][i % 3]
        } else {
            0.0
        }
    };
    let signal: Vec<f64> = (0..ROWS)
        .map(|i| {
            3.0 * x[0][i] - 2.0 * x[1][i]
                + 0.5 * x[2][i]
                + shift(i)
                + ((i * 7919) % 101) as f64 / 101.0
                - 0.5
        })
        .collect();
    let y: Column = match target {
        "y" => Column::new("y".into(), &signal),
        "label" => Column::new(
            "label".into(),
            signal
                .iter()
                .map(|&s| if s > 0.0 { "yes" } else { "no" })
                .collect::<Vec<_>>(),
        ),
        "flag" => Column::new(
            "flag".into(),
            signal
                .iter()
                .map(|&s| i64::from(s > 0.0))
                .collect::<Vec<i64>>(),
        ),
        "kind" => Column::new(
            "kind".into(),
            signal
                .iter()
                .map(|&s| {
                    if s < -8.0 {
                        "a"
                    } else if s < 8.0 {
                        "b"
                    } else {
                        "c"
                    }
                })
                .collect::<Vec<_>>(),
        ),
        "level" => Column::new(
            "level".into(),
            signal
                .iter()
                .map(|&s| {
                    if s < -8.0 {
                        2i64
                    } else if s < 8.0 {
                        10
                    } else {
                        20
                    }
                })
                .collect::<Vec<_>>(),
        ),
        other => panic!("no target {other}"),
    };
    let mut columns: Vec<Column> = FEATURES
        .iter()
        .zip(&x)
        .map(|(name, values)| Column::new((*name).into(), values))
        .collect();
    if mix != Mix::Plain {
        let x3: Vec<Option<f64>> = x[3]
            .iter()
            .enumerate()
            .map(|(i, v)| (i % 7 != 0).then_some(*v))
            .collect();
        columns[3] = Column::new("x3".into(), x3);
    }
    if mix == Mix::Text {
        columns.push(Column::new(
            "g".into(),
            (0..ROWS).map(group).collect::<Vec<_>>(),
        ));
    }
    columns.push(y);
    Dataset::new(DataFrame::new(ROWS, columns).unwrap(), "")
}

fn file(name: &str) -> PathBuf {
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("models");
    fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{name}.model"))
}

/// Whether `load` reads back what `save` wrote. A stack's and a search's `save` refuse to
/// write a file (tested in `stacking.rs`), so they have no round trip here.
fn loads(name: &str) -> bool {
    !name.starts_with("Stacking") && !name.starts_with("GridSearchCV")
}

fn numbers(series: &Series) -> Vec<f64> {
    (0..series.len())
        .map(|i| series.get(i).unwrap().extract::<f64>().unwrap_or(f64::NAN))
        .collect()
}

fn labels(series: &Series) -> Vec<String> {
    (0..series.len())
        .map(|i| series.str_value(i).unwrap().into_owned())
        .collect()
}

/// `slot` (the test's name) names the save file, so two tests of one model never write the same file at once.
fn regressor_contract<M: Regressor + Default>(
    name: &str,
    slot: &str,
    mix: Mix,
    make: impl Fn() -> M,
) {
    let ds: Dataset = table("y", mix);
    let (train, test): (Dataset, Dataset) = (ds.iloc(0..TRAIN), ds.iloc(TRAIN..ROWS));
    let mut model: M = make();
    model.fit(&train, "y");
    let predicted: Vec<f64> = numbers(&model.predict(&test));
    assert_eq!(
        predicted.len(),
        ROWS - TRAIN,
        "{name}: one prediction per row"
    );
    assert!(
        predicted.iter().all(|v| v.is_finite()),
        "{name}: {predicted:?}"
    );

    let mut again: M = make();
    again.fit(&train, "y");
    assert_eq!(
        numbers(&again.predict(&test)),
        predicted,
        "{name}: a second fit predicts the same"
    );

    if loads(name) {
        model.save(file(slot));
        let loaded: M = M::load(file(slot));
        assert_eq!(
            numbers(&loaded.predict(&test)),
            predicted,
            "{name}: a loaded model predicts the same"
        );
    }

    if name != "DummyRegressor" {
        let r2: f64 = model.score(&test, "y");
        assert!(r2 > 0.5, "{name}: R² {r2} on unseen rows");
    }
}

fn classifier_contract<M: Classifier + Default>(
    name: &str,
    slot: &str,
    target: &str,
    mix: Mix,
    make: impl Fn() -> M,
) {
    let ds: Dataset = table(target, mix);
    let (train, test): (Dataset, Dataset) = (ds.iloc(0..TRAIN), ds.iloc(TRAIN..ROWS));
    let mut model: M = make();
    model.fit(&train, target);
    let predicted: Vec<String> = labels(&model.predict(&test));
    // classes_ order: numbers by value, text by name, as np.unique sorts them.
    let mut classes: Vec<String> = labels(
        ds.dataframe()
            .column(target)
            .unwrap()
            .as_materialized_series(),
    );
    match classes
        .iter()
        .map(|c| c.parse::<f64>())
        .collect::<Result<Vec<f64>, _>>()
    {
        Ok(_) => classes.sort_by(|a, b| {
            a.parse::<f64>()
                .unwrap()
                .total_cmp(&b.parse::<f64>().unwrap())
        }),
        Err(_) => classes.sort(),
    }
    classes.dedup();
    assert_eq!(
        predicted.len(),
        ROWS - TRAIN,
        "{name}/{target}: one class per row"
    );
    assert!(
        predicted.iter().all(|p| classes.contains(p)),
        "{name}/{target}: {predicted:?}"
    );

    let mut again: M = make();
    again.fit(&train, target);
    assert_eq!(
        labels(&again.predict(&test)),
        predicted,
        "{name}/{target}: a second fit predicts the same"
    );

    let loaded: Option<M> = loads(name).then(|| {
        let key: String = format!("{slot}-{target}");
        model.save(file(&key));
        M::load(file(&key))
    });
    if let Some(loaded) = &loaded {
        assert_eq!(
            labels(&loaded.predict(&test)),
            predicted,
            "{name}/{target}: a loaded model predicts the same"
        );
    }

    // The middle class of `kind` is a band, which one straight line cannot cut off, so a
    // linear one-vs-rest model or AdaBoost's stumps get less; the majority share is about 0.4.
    let floor: f64 = if classes.len() > 2 { 0.6 } else { 0.75 };
    let accuracy: f64 = model.score(&test, target);
    assert!(
        accuracy > floor,
        "{name}/{target}: accuracy {accuracy} on unseen rows"
    );

    let proba: Dataset = match model.try_predict_proba(&test) {
        Err(ModelError::NoProbabilities { .. }) if name == "RidgeClassifier" => return,
        other => other.unwrap(),
    };
    let names: Vec<String> = proba.columns().iter().map(|c| c.to_string()).collect();
    assert_eq!(
        names, classes,
        "{name}/{target}: one column per class, in classes_ order"
    );
    let columns: Vec<Vec<f64>> = names.iter().map(|c| proba.to_list(c)).collect();
    if let Some(loaded) = &loaded {
        let loaded_proba: Dataset = loaded.predict_proba(&test);
        for (c, values) in names.iter().zip(&columns) {
            assert_eq!(
                &loaded_proba.to_list(c),
                values,
                "{name}/{target}: loaded probabilities of {c}"
            );
        }
    }
    for row in 0..test.height() {
        let p: Vec<f64> = columns.iter().map(|column| column[row]).collect();
        assert!(
            p.iter().all(|v| (0.0..=1.0).contains(v)),
            "{name}/{target}: row {row} {p:?}"
        );
        assert!(
            (p.iter().sum::<f64>() - 1.0).abs() < 1e-9,
            "{name}/{target}: row {row} sums to {}",
            p.iter().sum::<f64>()
        );
        // The first of the greatest, as scikit-learn's argmax picks it, also on an exact tie
        // (bagging and Extra Trees have some here).
        let top: f64 = p.iter().copied().fold(f64::MIN, f64::max);
        let best: usize = p.iter().position(|v| *v == top).unwrap();
        let exact: bool = p.iter().all(|v| *v == top || top - v > 1e-9);
        if exact {
            assert_eq!(
                predicted[row], names[best],
                "{name}/{target}: row {row} {p:?}"
            );
        }
    }
}

macro_rules! regressors {
    ($mix:expr; $($test:ident: $make:expr;)*) => {$(
        #[test]
        fn $test() {
            let make = || $make;
            regressor_contract(&format!("{:?}", make()).split([' ', '{', '(']).next().unwrap().to_string(), stringify!($test), $mix, make);
        }
    )*};
}

macro_rules! classifiers {
    ($mix:expr; $($test:ident: $make:expr;)*) => {$(
        #[test]
        fn $test() {
            let make = || $make;
            let name: String = format!("{:?}", make()).split([' ', '{', '(']).next().unwrap().to_string();
            for target in ["label", "flag", "kind", "level"] {
                classifier_contract(&name, stringify!($test), target, $mix, make);
            }
        }
    )*};
}

fn scaled<M: Model>(model: M) -> Pipeline<M> {
    Pipeline::new(
        ColumnTransformer::new().add("num", &FEATURES, steps![StandardScaler::new()]),
        model,
    )
}

regressors! { Mix::Plain;
    dummy_regressor: DummyRegressor::new();
    linear_regression: LinearRegression::new();
    ridge: Ridge::new();
    lasso: Lasso::new();
    elastic_net: ElasticNet::new();
    ridge_cv: RidgeCV::new();
    decision_tree_regressor: DecisionTreeRegressor::new();
    random_forest_regressor: RandomForestRegressor::new().n_estimators(10);
    extra_trees_regressor: ExtraTreesRegressor::new().n_estimators(10);
    bagging_regressor: BaggingRegressor::new(DecisionTreeRegressor::new()).n_estimators(5);
    hist_gradient_boosting_regressor: HistGradientBoostingRegressor::new().max_iter(30);
    xgb_regressor: XGBRegressor::new().n_estimators(30);
    lgbm_regressor: LGBMRegressor::new().n_estimators(30);
    catboost_regressor: CatBoostRegressor::new().iterations(30);
    stacking_regressor: StackingRegressor::new().add("ridge", Ridge::new()).add("tree", DecisionTreeRegressor::new().max_depth(4));
    pipeline_regressor: scaled(Ridge::new());
    grid_search_regressor: GridSearchCV::new(Ridge::new()).param_grid("alpha", [0.1, 10.0]);
}

// The tree models take missing values as they are; the boosters also split a text column as
// categories. Saving and loading then has to keep the side missing values go to and the
// category lists behind the codes.
regressors! { Mix::Nulls;
    decision_tree_regressor_with_nulls: DecisionTreeRegressor::new();
    random_forest_regressor_with_nulls: RandomForestRegressor::new().n_estimators(10);
    extra_trees_regressor_with_nulls: ExtraTreesRegressor::new().n_estimators(10);
    bagging_regressor_with_nulls: BaggingRegressor::new(DecisionTreeRegressor::new()).n_estimators(5);
}

regressors! { Mix::Text;
    hist_gradient_boosting_regressor_with_text: HistGradientBoostingRegressor::new().max_iter(30);
    xgb_regressor_with_text: XGBRegressor::new().n_estimators(30);
    lgbm_regressor_with_text: LGBMRegressor::new().n_estimators(30);
    catboost_regressor_with_text: CatBoostRegressor::new().iterations(30);
}

classifiers! { Mix::Plain;
    logistic_regression: LogisticRegression::new();
    logistic_regression_cv: LogisticRegressionCV::new();
    ridge_classifier: RidgeClassifier::new();
    decision_tree_classifier: DecisionTreeClassifier::new();
    random_forest_classifier: RandomForestClassifier::new().n_estimators(10);
    extra_trees_classifier: ExtraTreesClassifier::new().n_estimators(10);
    bagging_classifier: BaggingClassifier::new(DecisionTreeClassifier::new()).n_estimators(5);
    hist_gradient_boosting_classifier: HistGradientBoostingClassifier::new().max_iter(30);
    ada_boost_classifier: AdaBoostClassifier::new();
    xgb_classifier: XGBClassifier::new().n_estimators(30);
    lgbm_classifier: LGBMClassifier::new().n_estimators(30);
    catboost_classifier: CatBoostClassifier::new().iterations(30);
    stacking_classifier: StackingClassifier::new().add("logistic", LogisticRegression::new()).add("tree", DecisionTreeClassifier::new().max_depth(4));
    pipeline_classifier: scaled(LogisticRegression::new());
    grid_search_classifier: GridSearchCV::new(DecisionTreeClassifier::new()).param_grid("max_depth", [2, 6]);
}

classifiers! { Mix::Nulls;
    decision_tree_classifier_with_nulls: DecisionTreeClassifier::new();
    random_forest_classifier_with_nulls: RandomForestClassifier::new().n_estimators(10);
    extra_trees_classifier_with_nulls: ExtraTreesClassifier::new().n_estimators(10);
    bagging_classifier_with_nulls: BaggingClassifier::new(DecisionTreeClassifier::new()).n_estimators(5);
    ada_boost_classifier_with_nulls: AdaBoostClassifier::new();
}

classifiers! { Mix::Text;
    hist_gradient_boosting_classifier_with_text: HistGradientBoostingClassifier::new().max_iter(30);
    xgb_classifier_with_text: XGBClassifier::new().n_estimators(30);
    lgbm_classifier_with_text: LGBMClassifier::new().n_estimators(30);
    catboost_classifier_with_text: CatBoostClassifier::new().iterations(30);
}

/// A second fit of the same model on the same CSV loads the first run from the model cache:
/// no new fit line in `models.jsonl`, and the same predictions.
#[test]
fn a_second_fit_on_the_same_csv_is_a_cache_hit() {
    let csv: PathBuf = common::scratch_csv("models-cache");
    // One student has no cgpa: a target with a null does not fit.
    let ds: Dataset = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let fits = || {
        let index: PathBuf = csv.parent().unwrap().join("metadata/students.models.jsonl");
        fs::read_to_string(index)
            .unwrap_or_default()
            .lines()
            .filter(|l| l.contains(r#""kind":"fit""#))
            .count()
    };
    let mut first: LinearRegression = LinearRegression::new();
    first.fit(&ds, "cgpa");
    assert_eq!(fits(), 1);
    let mut second: LinearRegression = LinearRegression::new();
    second.fit(&ds, "cgpa");
    assert_eq!(fits(), 1, "the second fit trained again");
    assert_eq!(numbers(&second.predict(&ds)), numbers(&first.predict(&ds)));
    assert_eq!(second.coef_, first.coef_);
}

/// A cache record whose learned values do not fit the model (a tampered or broken file) is
/// skipped: the next fit trains and learns the same as the first.
#[test]
fn a_tampered_cache_record_is_skipped_and_the_model_trains() {
    let csv: PathBuf = common::scratch_csv("models-tampered");
    let ds: Dataset = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let mut first: LinearRegression = LinearRegression::new();
    first.fit(&ds, "cgpa");
    let runs: PathBuf = csv.parent().unwrap().join("metadata/models");
    let records: Vec<PathBuf> = fs::read_dir(&runs)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    assert_eq!(records.len(), 1, "{records:?}");
    fs::write(
        &records[0],
        r#"{"coef_": "not numbers", "intercept_": [1, 2, 3]}"#,
    )
    .unwrap();
    let mut second: LinearRegression = LinearRegression::new();
    second.fit(&ds, "cgpa");
    assert_eq!(second.coef_, first.coef_);
    assert_eq!(second.intercept_, first.intercept_);
}

/// Each booster's `feature_importances_` is its library's default, on rows where the trees
/// match: XGBoost 3.4.1's mean gain as shares, CatBoost 1.2.10's PredictionValuesChange,
/// LightGBM 4.7.0's split count (a split between two features of equal gain may go to the
/// other one, so only the total is checked).
#[test]
fn booster_importances_are_their_librarys() {
    let n: usize = 300;
    let a: Vec<f64> = (0..n).map(|i| (i * 37 % 50) as f64).collect();
    let b: Vec<f64> = (0..n).map(|i| (i * 53 % 17) as f64).collect();
    let c: Vec<f64> = (0..n).map(|i| (i * 11 % 7) as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| a[i] * 0.2 + b[i] - 3.0 * c[i] + (i * 29 % 13) as f64 * 0.1)
        .collect();
    let ds = Dataset::new(df!("a" => a, "b" => b, "c" => c, "y" => y).unwrap(), "");
    let close = |got: &[f64], want: &[f64], eps: f64| {
        got.iter().zip(want).all(|(g, w)| (g - w).abs() < eps)
    };
    let mut xgb = XGBRegressor::new().n_estimators(10);
    xgb.fit(&ds, "y");
    assert!(
        close(
            &xgb.feature_importances_,
            &[0.06893295, 0.25232798, 0.6787391],
            1e-6
        ),
        "{:?}",
        xgb.feature_importances_
    );
    let mut cat = CatBoostRegressor::new()
        .iterations(8)
        .depth(3)
        .random_strength(0.0)
        .bootstrap_type("No");
    cat.fit(&ds, "y");
    let want: [f64; 3] = [14.0365488508967, 37.40836428172635, 48.55508686737697];
    assert!(
        close(&cat.feature_importances_, &want, 1e-5),
        "{:?}",
        cat.feature_importances_
    );
    let mut lgbm = LGBMRegressor::new().n_estimators(10).min_child_samples(5);
    lgbm.fit(&ds, "y");
    assert_eq!(
        lgbm.feature_importances_.iter().sum::<f64>(),
        300.0,
        "10 trees of 30 splits"
    );
}
