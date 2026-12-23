//! `Model::save_skops`: a fitted model as the scikit-learn object of the same name, in the
//! skops format that Python's `skops.io.load` reads.
//!
//! A skops file is a zip of `schema.json`, a tree of nodes that says which class each object is
//! and what its attributes are, and one `.npy` file per number array. It holds no code, unlike
//! a pickle. The attributes are those of the scikit-learn release [`SKLEARN`] names.
//!
//! Everything comes from what `Model::save` writes too (`params`, `learned`, the tree bytes and
//! the preprocessing), so a model needs no code of its own here, only its attribute names.

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{Cursor, Write};
use std::path::Path;

use indexmap::{IndexMap, IndexSet};
use polars::prelude::DataType;
use serde_json::{Map, Value, json};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

use crate::{
    dataset::Dataset,
    metadata::utils::{at_path, print_saved, replace_file},
    models::{
        CatBoostRegressor, Holds, LGBMRegressor, Model, ModelError, XGBRegressor,
        boosting::Learned,
        catboost::CatBoostParams,
        export::{
            CatBoostModel, LgbmModel, XgbModel, catboost_binary, lightgbm_model, xgboost_state,
        },
        hist::Categories,
        lightgbm::LgbmParams,
        stacking::Stack,
        tree::{Tree, read_trees},
    },
    preprocess::{ColumnTransformer, Transform, column_transformer::Part},
};

/// The scikit-learn release whose attributes the files hold.
const SKLEARN: &str = "1.9.1";
/// The skops release whose layout the files follow.
const SKOPS: &str = "0.16.0";

type Fields = Map<String, Value>;

/// What scikit-learn can't hold, or what this writer does not write yet.
fn unsupported(what: impl Into<String>, expected: &'static str) -> ModelError {
    ModelError::InvalidSetting {
        setting: "save_skops",
        value: what.into(),
        expected,
    }
}

pub(crate) fn try_save<M: Model + ?Sized>(model: &M, path: &Path) -> Result<(), ModelError> {
    model.target().ok_or(ModelError::NotFitted {
        model: model.name(),
    })?;
    let mut file: File = File::default();
    let (_, mut root) = file.any(model, None, true, None, false)?;
    root["protocol"] = json!(2);
    root["_skops_version"] = json!(SKOPS);
    let zipped: Vec<u8> = file
        .zip(&root)
        .map_err(|e| at_path(std::io::Error::other(e), "write", path))?;
    let target: std::path::PathBuf =
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    replace_file(&target, |out| {
        out.write_all(&zipped)?;
        out.sync_all()
    })
    .map_err(|e| at_path(e, "write", path))?;
    print_saved(path);
    Ok(())
}

// ---------------------------------------------------------------- nodes

fn node(path: &str, loader: &str) -> Value {
    let (module, class) = path.rsplit_once('.').unwrap_or(("builtins", path));
    json!({"__class__": class, "__module__": module, "__loader__": loader})
}

/// A plain Python value, from its JSON text (Python's reader also takes `NaN` and `Infinity`).
fn literal(text: String) -> Value {
    let mut out: Value = node("str", "JsonNode");
    out["content"] = json!(text);
    out["is_json"] = json!(true);
    out
}

fn plain(value: impl Into<Value>) -> Value {
    literal(value.into().to_string())
}

fn float(value: f64) -> Value {
    literal(match value {
        v if v.is_nan() => "NaN".into(),
        v if v.is_infinite() => {
            if v > 0.0 {
                "Infinity".into()
            } else {
                "-Infinity".into()
            }
        }
        v => json!(v).to_string(),
    })
}

fn sequence(class: &str, loader: &str, items: Vec<Value>) -> Value {
    let mut out: Value = node(class, loader);
    out["content"] = Value::Array(items);
    out
}

fn list(items: impl IntoIterator<Item = Value>) -> Value {
    sequence("list", "ListNode", items.into_iter().collect())
}

fn tuple(items: impl IntoIterator<Item = Value>) -> Value {
    sequence("tuple", "TupleNode", items.into_iter().collect())
}

/// A dict whose keys Python reads with `key` (`"str"`, `"int"` or `"float"`).
fn dict(key: &str, fields: Fields) -> Value {
    let mut out: Value = node("dict", "DictNode");
    out["key_types"] = list(fields.iter().map(|_| node(key, "TypeNode")));
    out["content"] = Value::Object(fields);
    out
}

/// An object of a scikit-learn class with these attributes.
fn object(path: &str, fields: Fields) -> Value {
    let mut out: Value = node(path, "ObjectNode");
    out["content"] = match fields.is_empty() {
        true => Value::Null,
        false => dict("str", fields),
    };
    out
}

/// [`object`] of an estimator, which says the scikit-learn release it is of.
fn estimator(path: &str, mut fields: Fields) -> Value {
    fields.insert("_sklearn_version".into(), plain(SKLEARN));
    object(path, fields)
}

/// An estimator before and after `fit`: its settings, then what it learned too.
fn both(path: &str, set: Fields, learned: Fields) -> (Value, Value) {
    let mut fitted: Fields = set.clone();
    fitted.extend(learned);
    (estimator(path, set), estimator(path, fitted))
}

fn label_encoder(classes: Value) -> Value {
    estimator(
        "sklearn.preprocessing._label.LabelEncoder",
        Fields::from_iter([("classes_".into(), classes)]),
    )
}

/// numpy's object array.
fn objects(items: Vec<Value>) -> Value {
    let mut out: Value = node("numpy.ndarray", "NdArrayNode");
    out["type"] = json!("json");
    out["shape"] = tuple([plain(items.len())]);
    out["content"] = Value::Array(items);
    out
}

fn strings(names: &[String]) -> Value {
    objects(names.iter().map(|n| plain(n.as_str())).collect())
}

/// JSON as Python has it: numbers, text, lists and dicts.
fn python(value: &Value) -> Value {
    match value {
        Value::Array(items) => list(items.iter().map(python)),
        Value::Object(fields) => dict(
            "str",
            fields.iter().map(|(k, v)| (k.clone(), python(v))).collect(),
        ),
        value => plain(value.clone()),
    }
}

fn pipeline(steps: Value) -> Value {
    let mut fields: Fields = Fields::new();
    fields.insert("steps".into(), steps);
    for (name, value) in [
        ("transform_input", Value::Null),
        ("memory", Value::Null),
        ("verbose", json!(false)),
    ] {
        fields.insert(name.into(), plain(value));
    }
    estimator("sklearn.pipeline.Pipeline", fields)
}

/// A number that serde wrote, or the text that stands for NaN and ±inf.
fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .unwrap_or(f64::NAN)
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().into_iter().flatten().map(number).collect()
}

fn texts(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(String::from)
        .collect()
}

/// The numbers of columns `names` in a map a step learned.
fn by_name(learned: &Value, names: &[String]) -> Vec<f64> {
    names.iter().map(|name| number(&learned[name])).collect()
}

// ---------------------------------------------------------------- arrays

/// The file's number arrays, as `.npy` files.
#[derive(Default)]
struct File {
    arrays: Vec<Vec<u8>>,
}

impl File {
    /// A numpy array of type `descr` (numpy's text for it) whose items are `bytes`, or a numpy
    /// number (`numpy.float64`) for no shape.
    fn array(
        &mut self,
        class: &str,
        descr: &str,
        shape: &[usize],
        bytes: impl IntoIterator<Item = u8>,
    ) -> Value {
        let shape: String = match shape {
            [] => "()".into(),
            [n] => format!("({n},)"),
            many => format!(
                "({})",
                many.iter()
                    .map(usize::to_string)
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
        };
        let mut header: String =
            format!("{{'descr': {descr}, 'fortran_order': False, 'shape': {shape}, }}");
        // Magic, version, length and header fill whole blocks of 64 bytes, ending in a newline.
        header.push_str(&" ".repeat((64 - (header.len() + 11) % 64) % 64));
        header.push('\n');
        let mut out: Vec<u8> = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.bytes());
        out.extend(bytes);
        let mut item: Value = node(&format!("numpy.{class}"), "NdArrayNode");
        item["type"] = json!("numpy");
        item["file"] = json!(format!("{}.npy", self.arrays.len()));
        self.arrays.push(out);
        item
    }

    /// Plain bytes, as Python's `class`.
    fn bytes(&mut self, class: &str, loader: &str, bytes: Vec<u8>) -> Value {
        let mut item: Value = node(class, loader);
        item["file"] = json!(format!("{}.npy", self.arrays.len()));
        self.arrays.push(bytes);
        item
    }

    fn floats(&mut self, values: &[f64], shape: &[usize]) -> Value {
        self.array(
            "ndarray",
            "'<f8'",
            shape,
            values.iter().flat_map(|v| v.to_le_bytes()),
        )
    }

    fn row(&mut self, values: &[f64]) -> Value {
        self.floats(values, &[values.len()])
    }

    fn integers(&mut self, values: &[i64]) -> Value {
        self.array(
            "ndarray",
            "'<i8'",
            &[values.len()],
            values.iter().flat_map(|v| v.to_le_bytes()),
        )
    }

    fn scalar(&mut self, value: f64) -> Value {
        self.array("float64", "'<f8'", &[], value.to_le_bytes())
    }

    fn zip(&self, schema: &Value) -> zip::result::ZipResult<Vec<u8>> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        for (i, array) in self.arrays.iter().enumerate() {
            // A booster's own bytes are no numpy array, but go by a number too.
            zip.start_file(format!("{i}.npy"), options)?;
            zip.write_all(array)?;
        }
        zip.start_file("schema.json", options)?;
        zip.write_all(&serde_json::to_vec(schema).map_err(std::io::Error::from)?)?;
        Ok(zip.finish()?.into_inner())
    }

    /// Labels or categories as the array Python has: whole numbers, floats, booleans or text.
    /// `missing` puts a NaN after them.
    fn labels(&mut self, names: &[String], kind: Kind, missing: bool) -> Value {
        let nan = || missing.then_some(f64::NAN);
        match kind {
            Kind::Integer if !missing => self.integers(
                &names
                    .iter()
                    .filter_map(|n| n.parse().ok())
                    .collect::<Vec<i64>>(),
            ),
            Kind::Integer | Kind::Float => self.row(
                &names
                    .iter()
                    .filter_map(|n| n.parse().ok())
                    .chain(nan())
                    .collect::<Vec<f64>>(),
            ),
            Kind::Boolean if !missing => self.array(
                "ndarray",
                "'|b1'",
                &[names.len()],
                names.iter().map(|n| u8::from(n == "true")),
            ),
            Kind::Boolean => objects(
                names
                    .iter()
                    .map(|n| plain(n == "true"))
                    .chain(nan().map(float))
                    .collect(),
            ),
            Kind::Text => objects(
                names
                    .iter()
                    .map(|n| plain(n.as_str()))
                    .chain(nan().map(float))
                    .collect(),
            ),
        }
    }
}

/// The type of a column's labels or categories in Python.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Integer,
    Float,
    Boolean,
    Text,
}

impl Kind {
    /// The type of a target's classes. An integer past `i64` stays text, as in the other files.
    fn of_classes(classes: &[String], dtype: &Value) -> Self {
        match serde_json::from_value::<DataType>(dtype.clone()) {
            Ok(t) if t.is_integer() && classes.iter().all(|c| c.parse::<i64>().is_ok()) => {
                Self::Integer
            }
            Ok(t) if t.is_float() => Self::Float,
            Ok(t) if t.is_bool() => Self::Boolean,
            _ => Self::Text,
        }
    }

    /// The type an encoder's categories have in pandas. The encoder keeps them as text, so a
    /// text column whose every category is a whole number counts as whole numbers, as it does
    /// once pandas reads the CSV.
    fn of_categories(names: &[String]) -> Self {
        let float = |n: &String| {
            n.parse::<f64>()
                .is_ok_and(|v| v.is_finite() && (format!("{v:?}") == *n || v.to_string() == *n))
        };
        match names {
            [] => Self::Text,
            _ if names
                .iter()
                .all(|n| n.parse::<i64>().is_ok_and(|v| v.to_string() == *n)) =>
            {
                Self::Integer
            }
            _ if names.iter().all(float) => Self::Float,
            _ if names.iter().all(|n| n == "true" || n == "false") => Self::Boolean,
            _ => Self::Text,
        }
    }
}

// ---------------------------------------------------------------- models

/// What a fitted model gives to be written.
struct Fitted<'a> {
    name: &'a str,
    params: Value,
    learned: Value,
    weights: Cow<'a, [u8]>,
    /// Trained on rows drawn with repeats: a tree then counts a row once, however often it came.
    drawn: bool,
    /// The classes of the bag or the stack that holds it: scikit-learn's know them by number.
    numbered: Option<&'a [String]>,
    holds: Holds<'a>,
}

impl Fitted<'_> {
    /// The columns of its table (or of the array it gets) that the model reads.
    fn reads(&self) -> Result<Vec<String>, ModelError> {
        own_reads(&self.holds, || self.learned.clone())
    }

    /// A class's name, or its number inside a bag or a stack.
    fn class(&self, name: &str) -> Option<String> {
        match self.numbered {
            Some(all) => all.iter().position(|c| c == name).map(|i| i.to_string()),
            None => Some(name.into()),
        }
    }
}

/// The columns a model reads after its own preprocessing, if it has some.
fn own_reads(holds: &Holds, learned: impl FnOnce() -> Value) -> Result<Vec<String>, ModelError> {
    match holds {
        Holds::Nothing => reads(&learned()),
        Holds::Stack(stack) => stack_reads(stack),
        Holds::Best(best, ..) => table_reads(*best),
        Holds::Copies(copies) => {
            let mut all: IndexSet<String> = IndexSet::new();
            for copy in copies {
                all.extend(table_reads(*copy)?);
            }
            Ok(all.into_iter().collect())
        }
    }
}

/// The columns of the table that a model reads.
fn table_reads<M: Model + ?Sized>(model: &M) -> Result<Vec<String>, ModelError> {
    let own: Vec<String> = own_reads(&model.holds(), || model.learned())?;
    model
        .prep_state()?
        .map_or(Ok(own.clone()), |prep| Ok(route(&prep_of(&prep)?, &own)?.0))
}

/// The features a model read, wherever its `learned` keeps them.
fn reads(learned: &Value) -> Result<Vec<String>, ModelError> {
    let mut all: IndexSet<String> = texts(&learned["feature_names_in_"]).into_iter().collect();
    for inner in [&learned["ridge"], &learned["model"]]
        .into_iter()
        .filter(|v| v.is_object())
    {
        all.extend(reads(inner)?);
    }
    Ok(all.into_iter().collect())
}

/// The columns of the table a stack reads, in the table's order: its `Pipeline`s get those that
/// its other models leave out too.
fn stack_reads(stack: &Stack) -> Result<Vec<String>, ModelError> {
    let (mut order, mut read): (IndexSet<String>, HashSet<String>) = Default::default();
    for model in &stack.estimators_ {
        if let Some(prep) = model.prep_state()? {
            order.extend(prep_of(&prep)?.layout().0.iter().cloned());
        }
        read.extend(table_reads(model.as_ref())?);
    }
    order.extend(stack.feature_names_in_.iter().cloned());
    Ok(order
        .into_iter()
        .filter(|c| read.contains(c) || stack.feature_names_in_.contains(c))
        .collect())
}

/// The preprocessing a `Pipeline` saved.
fn prep_of(state: &Value) -> Result<ColumnTransformer, ModelError> {
    match state {
        Value::Array(_) => Err(unsupported(
            "a Pipeline inside a Pipeline",
            "one Pipeline: put every step in its ColumnTransformer",
        )),
        state => Ok(serde_json::from_value(state.clone())?),
    }
}

/// The columns a `Pipeline` reads and the ones it gives its model, which reads `own` of them. A
/// passed-through column that the model left out is in neither: Python could not turn an
/// identifier's text into numbers.
fn route(
    prep: &ColumnTransformer,
    own: &[String],
) -> Result<(Vec<String>, Vec<String>), ModelError> {
    let (inputs, passthrough, _) = prep.layout();
    let taken: HashSet<String> = prep
        .parts()?
        .into_iter()
        .flat_map(|part| part.columns)
        .collect();
    let rest: Vec<&String> = inputs
        .iter()
        .filter(|c| passthrough && !taken.contains(*c))
        .collect();
    let mut outputs: Vec<String> = prep.get_feature_names_out();
    let tail: Vec<String> = outputs.split_off(outputs.len().saturating_sub(rest.len()));
    let (passed, tail): (HashSet<&String>, Vec<String>) = rest
        .into_iter()
        .zip(tail)
        .filter(|(_, name)| own.contains(name))
        .unzip();
    outputs.extend(tail);
    Ok((
        inputs
            .iter()
            .filter(|c| taken.contains(*c) || passed.contains(c))
            .cloned()
            .collect(),
        outputs,
    ))
}

/// The module of a scikit-learn model and the settings its constructor takes, with their
/// defaults.
fn settings_of(name: &str) -> Option<(&'static str, Value)> {
    let tree = json!({"criterion": "squared_error", "splitter": "best", "max_depth": null, "min_samples_split": 2, "min_samples_leaf": 1,
        "min_weight_fraction_leaf": 0.0, "max_features": null, "random_state": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0,
        "ccp_alpha": 0.0, "monotonic_cst": null, "class_weight": null});
    let boosting = json!({"loss": "squared_error", "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "max_depth": null,
        "min_samples_leaf": 20, "l2_regularization": 0.0, "max_features": 1.0, "max_bins": 255, "categorical_features": "from_dtype",
        "monotonic_cst": null, "interaction_cst": null, "warm_start": false, "early_stopping": "auto", "scoring": "loss",
        "validation_fraction": 0.1, "n_iter_no_change": 10, "tol": 1e-7, "verbose": 0, "random_state": null});
    let with = |mut base: Value, more: Value| {
        for (key, value) in more.as_object().into_iter().flatten() {
            base[key] = value.clone();
        }
        base
    };
    let mut forest: Value = with(
        tree.clone(),
        json!({"n_estimators": 100, "bootstrap": true, "oob_score": false, "n_jobs": null,
        "verbose": 0, "warm_start": false, "max_samples": null}),
    );
    forest.as_object_mut().map(|all| all.remove("splitter"));
    let weighted = json!({"class_weight": null});
    let descent = json!({"alpha": 1.0, "l1_ratio": 1.0, "fit_intercept": true, "precompute": false, "max_iter": 1000, "copy_X": true, "tol": 1e-4,
        "warm_start": false, "positive": false, "random_state": null, "selection": "cyclic"});
    let ridge = json!({"alpha": 1.0, "fit_intercept": true, "copy_X": true, "max_iter": null, "tol": 1e-4, "solver": "auto", "positive": false,
        "random_state": null});
    Some(match name {
        "LinearRegression" => (
            "sklearn.linear_model._base",
            json!({"fit_intercept": true, "copy_X": true, "tol": 1e-6, "n_jobs": null, "positive": false}),
        ),
        "Ridge" => ("sklearn.linear_model._ridge", ridge),
        "RidgeClassifier" => ("sklearn.linear_model._ridge", with(ridge, weighted)),
        "RidgeCV" => (
            "sklearn.linear_model._ridge",
            json!({"alphas": [0.1, 1.0, 10.0], "fit_intercept": true, "scoring": null, "cv": null,
            "gcv_mode": null, "store_cv_results": false, "alpha_per_target": false}),
        ),
        "Lasso" | "ElasticNet" => ("sklearn.linear_model._coordinate_descent", descent),
        "LogisticRegression" => (
            "sklearn.linear_model._logistic",
            json!({"penalty": "deprecated", "C": 1.0, "l1_ratio": 0.0, "dual": false,
            "tol": 1e-4, "fit_intercept": true, "intercept_scaling": 1, "class_weight": null, "random_state": null, "solver": "lbfgs",
            "max_iter": 100, "verbose": 0, "warm_start": false, "n_jobs": null}),
        ),
        "LogisticRegressionCV" => (
            "sklearn.linear_model._logistic",
            json!({"Cs": 10, "l1_ratios": "warn", "fit_intercept": true, "cv": null,
            "dual": false, "penalty": "deprecated", "scoring": "warn", "solver": "lbfgs", "tol": 1e-4, "max_iter": 100, "class_weight": null,
            "n_jobs": null, "verbose": 0, "refit": true, "intercept_scaling": 1.0, "random_state": null, "use_legacy_attributes": "warn"}),
        ),
        "DecisionTreeRegressor" => ("sklearn.tree._classes", tree),
        "DecisionTreeClassifier" => (
            "sklearn.tree._classes",
            with(tree, json!({"criterion": "gini"})),
        ),
        "ExtraTreeRegressor" => (
            "sklearn.tree._classes",
            with(tree, json!({"splitter": "random", "max_features": 1.0})),
        ),
        "ExtraTreeClassifier" => (
            "sklearn.tree._classes",
            with(
                tree,
                json!({"criterion": "gini", "splitter": "random", "max_features": "sqrt"}),
            ),
        ),
        "RandomForestRegressor" => (
            "sklearn.ensemble._forest",
            with(forest, json!({"max_features": 1.0})),
        ),
        "ExtraTreesRegressor" => (
            "sklearn.ensemble._forest",
            with(forest, json!({"max_features": 1.0, "bootstrap": false})),
        ),
        "RandomForestClassifier" => (
            "sklearn.ensemble._forest",
            with(forest, json!({"criterion": "gini", "max_features": "sqrt"})),
        ),
        "ExtraTreesClassifier" => (
            "sklearn.ensemble._forest",
            with(
                forest,
                json!({"criterion": "gini", "max_features": "sqrt", "bootstrap": false}),
            ),
        ),
        "AdaBoostClassifier" => (
            "sklearn.ensemble._weight_boosting",
            json!({"n_estimators": 50, "learning_rate": 1.0, "random_state": null}),
        ),
        "HistGradientBoostingRegressor" => (
            "sklearn.ensemble._hist_gradient_boosting.gradient_boosting",
            with(boosting, json!({"quantile": null})),
        ),
        "HistGradientBoostingClassifier" => (
            "sklearn.ensemble._hist_gradient_boosting.gradient_boosting",
            with(boosting, json!({"loss": "log_loss", "class_weight": null})),
        ),
        "BaggingRegressor" | "BaggingClassifier" => (
            "sklearn.ensemble._bagging",
            json!({"estimator": null, "n_estimators": 10,
            "max_samples": null, "max_features": 1.0, "bootstrap": true, "bootstrap_features": false, "oob_score": false,
            "warm_start": false, "n_jobs": null, "random_state": null, "verbose": 0}),
        ),
        "StackingRegressor" | "StackingClassifier" => (
            "sklearn.ensemble._stacking",
            json!({"cv": null, "stack_method": "auto", "n_jobs": null,
            "verbose": 0, "passthrough": false}),
        ),
        "GridSearchCV" | "RandomizedSearchCV" => {
            let mut all: Value = json!({"scoring": null, "n_jobs": null, "refit": true, "cv": null, "verbose": 0, "pre_dispatch": "2*n_jobs",
                "error_score": null, "return_train_score": false});
            if name == "RandomizedSearchCV" {
                all = with(all, json!({"n_iter": 10, "random_state": null}));
            }
            ("sklearn.model_selection._search", all)
        }
        "GaussianNB" => (
            "sklearn.naive_bayes",
            json!({"priors": null, "var_smoothing": 1e-9}),
        ),
        "CategoricalNB" => (
            "sklearn.naive_bayes",
            json!({"alpha": 1.0, "force_alpha": true, "fit_prior": true, "class_prior": null, "min_categories": null}),
        ),
        "DummyRegressor" => (
            "sklearn.dummy",
            json!({"strategy": "mean", "constant": null, "quantile": null}),
        ),
        "XGBRegressor" | "XGBClassifier" | "XGBRanker" => (
            "xgboost.sklearn",
            json!({"max_depth": null, "max_leaves": null, "max_bin": null, "grow_policy": null,
            "learning_rate": null, "n_estimators": null, "verbosity": null, "objective": null, "booster": null, "tree_method": null, "n_jobs": null,
            "gamma": null, "min_child_weight": null, "max_delta_step": null, "subsample": null, "sampling_method": null, "colsample_bytree": null,
            "colsample_bylevel": null, "colsample_bynode": null, "reg_alpha": null, "reg_lambda": null, "scale_pos_weight": null, "base_score": null,
            "random_state": null, "missing": null, "num_parallel_tree": null, "monotone_constraints": null, "interaction_constraints": null,
            "importance_type": null, "device": null, "validate_parameters": null, "enable_categorical": true, "feature_types": null,
            "feature_weights": null, "max_cat_to_onehot": null, "max_cat_threshold": null, "multi_strategy": null, "eval_metric": null,
            "early_stopping_rounds": null, "callbacks": null}),
        ),
        "CatBoostRegressor" | "CatBoostClassifier" => {
            ("catboost.core", json!({"class_weights": null}))
        }
        "LGBMRegressor" | "LGBMClassifier" | "LGBMRanker" => (
            "lightgbm.sklearn",
            json!({"boosting_type": "gbdt", "num_leaves": 31, "max_depth": -1,
            "learning_rate": 0.1, "n_estimators": 100, "subsample_for_bin": 200_000, "objective": null, "class_weight": null, "min_split_gain": 0.0,
            "min_child_weight": 1e-3, "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0, "reg_alpha": 0.0,
            "reg_lambda": 0.0, "random_state": null, "n_jobs": null, "importance_type": "split"}),
        ),
        _ => return None,
    })
}

/// scikit-learn's path of the setting `name` of `model`: a `Pipeline` calls its model `model`.
fn python_name(model: &dyn Model, name: &str) -> String {
    let step: &str = if matches!(model.prep_state(), Ok(Some(_))) {
        "model__"
    } else {
        ""
    };
    match (model.holds(), name.strip_prefix("estimator__")) {
        (Holds::Copies(copies), Some(rest)) if !copies.is_empty() => {
            format!("{step}estimator__{}", python_name(copies[0], rest))
        }
        _ => format!("{step}{name}"),
    }
}

/// What scikit-learn's `get_scorer(name)` gives.
fn scorer(name: &str) -> Result<Value, ModelError> {
    let (short, average): (&str, Option<&str>) = ["precision", "recall", "f1"]
        .iter()
        .find_map(|kind| Some((*kind, name.strip_prefix(kind)?.strip_prefix('_'))))
        .unwrap_or((name, None));
    let (function, method): (&str, Value) = match short {
        "accuracy" => ("_classification.accuracy_score", json!("predict")),
        "balanced_accuracy" => ("_classification.balanced_accuracy_score", json!("predict")),
        "precision" => ("_classification.precision_score", json!("predict")),
        "recall" => ("_classification.recall_score", json!("predict")),
        "f1" => ("_classification.f1_score", json!("predict")),
        "neg_log_loss" => ("_classification.log_loss", json!("predict_proba")),
        "roc_auc" => (
            "_ranking.roc_auc_score",
            json!(["decision_function", "predict_proba"]),
        ),
        "average_precision" => (
            "_ranking.average_precision_score",
            json!(["decision_function", "predict_proba"]),
        ),
        "r2" => ("_regression.r2_score", json!("predict")),
        "neg_mean_squared_error" => ("_regression.mean_squared_error", json!("predict")),
        "neg_root_mean_squared_error" => ("_regression.root_mean_squared_error", json!("predict")),
        "neg_mean_absolute_error" => ("_regression.mean_absolute_error", json!("predict")),
        "neg_median_absolute_error" => ("_regression.median_absolute_error", json!("predict")),
        _ => {
            return Err(unsupported(
                format!("a search that scores by {name}"),
                "a scorer that scikit-learn has",
            ));
        }
    };
    let given: Value = match (short, average) {
        ("precision" | "recall" | "f1", None) => json!({"average": "binary"}),
        (_, Some(average)) => json!({"pos_label": null, "average": average}),
        _ => json!({}),
    };
    let method: Value = match &method {
        Value::Array(names) => tuple(names.iter().map(python)),
        name => python(name),
    };
    Ok(object(
        "sklearn.metrics._scorer._Scorer",
        Fields::from_iter([
            (
                "_score_func".into(),
                node(&format!("sklearn.metrics.{function}"), "FunctionNode"),
            ),
            (
                "_sign".into(),
                plain(if name.starts_with("neg_") { -1 } else { 1 }),
            ),
            ("_kwargs".into(), python(&given)),
            ("_response_method".into(), method),
        ]),
    ))
}

/// The features a model reads, among the columns it gets.
struct Features {
    /// The column of each feature.
    place: Vec<usize>,
    /// The columns the model gets.
    width: usize,
}

impl Features {
    /// A number per feature as a number per column: 0 for a column the model left out.
    fn wide(&self, values: &[f64]) -> Vec<f64> {
        self.wide_or(values, 0.0)
    }

    /// [`Features::wide`] with `fill` for a column the model left out.
    fn wide_or(&self, values: &[f64], fill: f64) -> Vec<f64> {
        let mut out: Vec<f64> = vec![fill; self.width];
        self.place
            .iter()
            .zip(values)
            .for_each(|(column, value)| out[*column] = *value);
        out
    }

    /// The column of the feature `name`, one of `own`.
    fn column(&self, own: &[String], name: &str) -> Option<usize> {
        own.iter().position(|n| n == name).map(|i| self.place[i])
    }

    /// A sign per column.
    fn signs(&self, own: &[String], signs: &Fields) -> Vec<i64> {
        let mut all: Vec<i64> = vec![0; self.width];
        for (name, sign) in signs {
            if let Some(i) = self.column(own, name) {
                all[i] = sign.as_i64().unwrap_or(0);
            }
        }
        all
    }

    /// Groups of features by their columns.
    fn groups(&self, own: &[String], groups: &[Value]) -> Value {
        groups
            .iter()
            .map(|group| {
                texts(group)
                    .iter()
                    .filter_map(|name| self.column(own, name))
                    .collect::<Value>()
            })
            .collect()
    }
}

/// The settings of a model in Python's types. `own` are the features it reads, `kind` the type
/// of its classes.
fn settings(name: &str, params: &Value, own: &[String], features: &Features, kind: Kind) -> Fields {
    let defaults: Value = settings_of(name).map(|(_, all)| all).unwrap_or_default();
    let mut f: Fields = Fields::new();
    for (key, default) in defaults.as_object().into_iter().flatten() {
        let value: &Value = params.get(key).unwrap_or(default);
        let node: Value = match (key.as_str(), value) {
            ("C", value) => float(number(value)),
            ("missing", _) | ("error_score", Value::Null) => float(f64::NAN),
            // The folds are a splitter of rusmlai's own unless they are a count, and an empty
            // scorer is the model's own.
            ("cv", Value::Object(_)) => python(default),
            ("scoring", Value::String(name)) if name.is_empty() => python(default),
            ("early_stopping", Value::Null) => python(default),
            // rusmlai's empty list of names is scikit-learn's default.
            (_, Value::Array(names)) if names.is_empty() => python(default),
            ("class_weight" | "class_weights", Value::Object(weights)) => {
                let (key, name): (&str, fn(&String) -> String) = match kind {
                    Kind::Integer => ("int", String::clone),
                    Kind::Float => ("float", String::clone),
                    // `bool("false")` is True in Python; False and 0 are one key.
                    Kind::Boolean => ("int", |n| u8::from(n == "true").to_string()),
                    Kind::Text => ("str", String::clone),
                };
                dict(
                    key,
                    weights
                        .iter()
                        .map(|(class, w)| (name(class), python(w)))
                        .collect(),
                )
            }
            // A least count per column, by place.
            ("min_categories", Value::Object(least)) => {
                let mut all: Vec<Value> = vec![json!(0); features.width];
                for (name, n) in least {
                    if let Some(i) = features.column(own, name) {
                        all[i] = n.clone();
                    }
                }
                list(all.into_iter().map(plain))
            }
            ("monotonic_cst", Value::Object(signs)) => python(&json!(features.signs(own, signs))),
            ("interaction_cst", Value::Array(groups)) => python(&features.groups(own, groups)),
            ("monotone_constraints", Value::Object(signs)) => {
                tuple(features.signs(own, signs).into_iter().map(plain))
            }
            ("interaction_constraints", Value::Array(groups)) => {
                plain(features.groups(own, groups).to_string())
            }
            (_, value) => python(value),
        };
        f.insert(key.clone(), node);
    }
    f
}

impl File {
    /// A model as its scikit-learn object, before and after `fit`, in its `Pipeline` if it has
    /// one. `columns` are those it gets, `None` for the ones it reads. A `named` model gets them
    /// as a table, whose names scikit-learn keeps, another one as an array.
    fn any<M: Model + ?Sized>(
        &mut self,
        model: &M,
        columns: Option<&[String]>,
        named: bool,
        numbered: Option<&[String]>,
        drawn: bool,
    ) -> Result<(Value, Value), ModelError> {
        let mut weights: Vec<u8> = Vec::new();
        model.write_weights(&mut weights)?;
        let (params, learned) = (model.params(), model.learned());
        let m = Fitted {
            name: model.name(),
            params,
            learned,
            weights: weights.into(),
            drawn,
            numbered,
            holds: model.holds(),
        };
        match model.prep_state()? {
            None => self.model(&m, columns, named),
            Some(prep) => self.piped(&m, &prep, columns, named),
        }
    }

    /// [`File::any`] of a `Pipeline`: its model and its fitted preprocessing.
    fn piped(
        &mut self,
        m: &Fitted,
        prep: &Value,
        columns: Option<&[String]>,
        named: bool,
    ) -> Result<(Value, Value), ModelError> {
        if prep.get("sampler").is_some() {
            crate::error::warn(
                "save_skops leaves the pipeline's sampler out: scikit-learn's Pipeline has no such step. The file predicts the same; a new fit in Python would train on every row",
            );
        }
        let prep: ColumnTransformer = prep_of(prep)?;
        let (read, outputs) = route(&prep, &m.reads()?)?;
        let before_after = [
            self.column_transformer(&prep, &read, columns.filter(|_| !named))?,
            self.model(m, Some(&outputs), false)?,
        ];
        let [(prep, fitted_prep), (model, fitted)] = before_after;
        let whole = |prep, model| {
            pipeline(list([
                tuple([plain("prep"), prep]),
                tuple([plain("model"), model]),
            ]))
        };
        Ok((whole(prep, model), whole(fitted_prep, fitted)))
    }

    /// [`File::any`] of a model alone. Its coefficient is 0 for a constant or identifier column
    /// among `columns`, which it left out.
    fn model(
        &mut self,
        m: &Fitted,
        columns: Option<&[String]>,
        named: bool,
    ) -> Result<(Value, Value), ModelError> {
        let Some((module, _)) = settings_of(m.name) else {
            return Err(unsupported(
                m.name,
                "a linear or logistic model, naive Bayes, a tree, a forest, a bag, AdaBoost, histogram boosting, XGB*, LGBM*, CatBoost*, a stack, a search or a DummyRegressor, \
                 alone or in a Pipeline",
            ));
        };
        let path: String = format!("{module}.{}", m.name);
        let own: Vec<String> = m.reads()?;
        let columns: &[String] = columns.unwrap_or(&own);
        match &m.holds {
            Holds::Stack(stack) => return self.stack(m, stack, columns, named, &path),
            Holds::Best(best, results, splits) => {
                return self.search(m, (*best, results, *splits), columns, named, &path);
            }
            _ => {}
        }
        let learned: &Value = match m.name {
            "RidgeCV" => &m.learned["ridge"],
            "LogisticRegressionCV" => &m.learned["model"],
            _ => &m.learned,
        };
        let place: Option<Vec<usize>> = own
            .iter()
            .map(|name| columns.iter().position(|c| c == name))
            .collect();
        let features = Features {
            place: place.ok_or_else(|| {
                unsupported(m.name, "a model fit on the columns its preprocessing gives")
            })?,
            width: columns.len(),
        };
        let names: Vec<String> = texts(&learned["classes_"]);
        let classes: Vec<String> = names.iter().filter_map(|c| m.class(c)).collect();
        let kind: Kind = if m.numbered.is_some() {
            Kind::Integer
        } else {
            Kind::of_classes(&classes, &learned["dtype"])
        };
        let mut params: Value = m.params.clone();
        for key in ["class_weight", "class_weights"] {
            if let Some(weights) = m.params[key].as_object() {
                params[key] = weights
                    .iter()
                    .filter_map(|(class, w)| Some((m.class(class)?, w.clone())))
                    .collect::<Fields>()
                    .into();
            }
        }

        let mut set: Fields = settings(m.name, &params, &own, &features, kind);
        if ["XGB", "LGBM", "CatBoost"]
            .iter()
            .any(|library| m.name.starts_with(library))
        {
            return self.booster(m, set, &features, &own, (columns, named), (&classes, kind));
        }
        let mut f: Fields = Fields::new();
        if m.name == "DummyRegressor" {
            f.insert(
                "constant_".into(),
                self.floats(&[number(&m.learned["constant_"])], &[1, 1]),
            );
            f.insert("n_outputs_".into(), plain(1));
            return Ok(both(&path, set, f));
        }
        f.insert("n_features_in_".into(), plain(features.width));
        if named {
            f.insert("feature_names_in_".into(), strings(columns));
        }
        if !classes.is_empty() {
            f.insert("classes_".into(), self.labels(&classes, kind, false));
        }
        match m.name {
            "LinearRegression" | "Ridge" | "RidgeCV" | "Lasso" | "ElasticNet" => {
                f.insert(
                    "coef_".into(),
                    self.row(&features.wide(&numbers(&learned["coef_"]))),
                );
                f.insert(
                    "intercept_".into(),
                    self.scalar(number(&learned["intercept_"])),
                );
                match m.name {
                    "LinearRegression" => {
                        f.insert("rank_".into(), python(&learned["rank_"]));
                        f.insert(
                            "singular_".into(),
                            self.row(&numbers(&learned["singular_"])),
                        );
                    }
                    "RidgeCV" => {
                        f.insert("alpha_".into(), float(number(&m.learned["alpha_"])));
                        f.insert(
                            "best_score_".into(),
                            self.scalar(number(&m.learned["best_score_"])),
                        );
                    }
                    "Ridge" => {
                        f.insert("n_iter_".into(), python(&learned["n_iter_"]));
                        f.insert("solver_".into(), plain("cholesky"));
                    }
                    _ => {
                        f.insert("n_iter_".into(), python(&learned["n_iter_"]));
                        f.insert(
                            "dual_gap_".into(),
                            self.scalar(number(&learned["dual_gap_"])),
                        );
                    }
                }
            }
            "RidgeClassifier" | "LogisticRegression" | "LogisticRegressionCV" => {
                let rows: Vec<Vec<f64>> = learned["coef_"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|row| features.wide(&numbers(row)))
                    .collect();
                let ridge: bool = m.name == "RidgeClassifier";
                f.insert(
                    "coef_".into(),
                    match ridge && rows.len() == 1 {
                        true => self.row(&rows[0]),
                        false => self.floats(&rows.concat(), &[rows.len(), features.width]),
                    },
                );
                f.insert(
                    "intercept_".into(),
                    self.row(&numbers(&learned["intercept_"])),
                );
                if ridge {
                    let mut binarizer: Fields = Fields::new();
                    binarizer.insert("classes_".into(), f["classes_"].clone());
                    let kind: &str = if classes.len() == 2 {
                        "binary"
                    } else {
                        "multiclass"
                    };
                    for (key, value) in [
                        ("neg_label", json!(-1)),
                        ("pos_label", json!(1)),
                        ("sparse_output", json!(false)),
                        ("sparse_input_", json!(false)),
                        ("y_type_", json!(kind)),
                    ] {
                        binarizer.insert(key.into(), plain(value));
                    }
                    f.insert(
                        "_label_binarizer".into(),
                        estimator("sklearn.preprocessing._label.LabelBinarizer", binarizer),
                    );
                    f.insert("n_iter_".into(), plain(Value::Null));
                    f.insert("solver_".into(), plain("cholesky"));
                } else if m.name == "LogisticRegressionCV" {
                    f.insert("Cs_".into(), self.row(&numbers(&m.learned["Cs_"])));
                    f.insert("C_".into(), self.row(&[number(&m.learned["C_"])]));
                } else {
                    let rounds: i32 = learned["n_iter_"].as_i64().unwrap_or(0) as i32;
                    f.insert(
                        "n_iter_".into(),
                        self.array("ndarray", "'<i4'", &[1], rounds.to_le_bytes()),
                    );
                }
            }
            "GaussianNB" => {
                // The same normal distribution in every class for a column the model left out:
                // it changes no probability.
                for (key, fill) in [("theta_", 0.0), ("var_", 1.0)] {
                    let rows: Vec<Vec<f64>> = learned[key]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|row| features.wide_or(&numbers(row), fill))
                        .collect();
                    f.insert(
                        key.into(),
                        self.floats(&rows.concat(), &[rows.len(), features.width]),
                    );
                }
                f.insert(
                    "class_count_".into(),
                    self.row(&numbers(&learned["class_count_"])),
                );
                f.insert(
                    "class_prior_".into(),
                    self.row(&numbers(&learned["class_prior_"])),
                );
                f.insert("epsilon_".into(), self.scalar(number(&learned["epsilon_"])));
            }
            "CategoricalNB" => self.categories(&mut f, learned, &features)?,
            "HistGradientBoostingRegressor" | "HistGradientBoostingClassifier" => {
                let known: Vec<(usize, Categories)> =
                    self.boosting(&mut f, m, &features, &classes)?;
                if !known.is_empty() {
                    // Its "from_dtype" reads pandas' category type, which text columns lack.
                    let which = known.iter().map(|(at, _)| {
                        if named {
                            plain(columns[*at].as_str())
                        } else {
                            plain(*at)
                        }
                    });
                    set.insert("categorical_features".into(), list(which));
                    self.coded(&mut f, &known, columns, named);
                }
            }
            "BaggingRegressor" | "BaggingClassifier" => self.bag(&mut f, m, columns)?,
            _ => self.trees(&mut f, m, &features, &classes, kind)?,
        }
        // The model a bag or AdaBoost copies is a setting too.
        for key in ["estimator", "estimator_params"] {
            f.get(key)
                .map(|value| set.insert(key.into(), value.clone()));
        }
        Ok(both(&path, set, f))
    }

    /// XGBoost's, LightGBM's or CatBoost's object: its settings `set`, and a booster in its own file
    /// format. Unlike `save_model`'s, the trees know the features by the columns they get.
    fn booster(
        &mut self,
        m: &Fitted,
        mut set: Fields,
        features: &Features,
        own: &[String],
        (columns, named): (&[String], bool),
        (classes, kind): (&[String], Kind),
    ) -> Result<(Value, Value), ModelError> {
        let (xgboost, catboost): (bool, bool) =
            (m.name.starts_with("XGB"), m.name.starts_with("CatBoost"));
        let path: String = format!(
            "{}.{}",
            if xgboost {
                "xgboost.sklearn"
            } else if catboost {
                "catboost.core"
            } else {
                "lightgbm.sklearn"
            },
            m.name
        );
        // XGBoost gives a class's number, and takes no other labels in Python either.
        if xgboost
            && !classes.iter().enumerate().all(|(i, c)| {
                c.parse() == Ok(i as f64) || (kind == Kind::Boolean && *c == (i == 1).to_string())
            })
        {
            return Err(unsupported(
                format!("an {} of classes {}", m.name, classes.join(", ")),
                "classes 0, 1, 2, ... as XGBoost takes them in Python, or an LGBMClassifier",
            ));
        }
        let (learned, trees): (Learned, Vec<Tree>) =
            Learned::checked(m.learned.clone(), &m.weights)?;
        let trees: Vec<Tree> = trees
            .into_iter()
            .map(|tree| tree.moved(&features.place))
            .collect();
        let mut categories: Vec<Option<Categories>> = vec![None; features.width];
        features
            .place
            .iter()
            .zip(learned.categories_)
            .for_each(|(column, known)| categories[*column] = known);
        if catboost && categories.iter().any(Option::is_some) {
            return Err(unsupported(
                format!("a {} that splits on categories", m.name),
                "one that splits on numbers, or save_model, which writes the splits on categories in CatBoost's own file",
            ));
        }
        if !named && categories.iter().any(Option::is_some) {
            return Err(unsupported(
                format!("an {} that splits on text after other steps", m.name),
                "numbers there, from an OrdinalEncoder or a OneHotEncoder: scikit-learn's steps give an array, which holds no categories",
            ));
        }

        // The settings its constructor does not name. A ranker's `qid` goes to `fit` in Python.
        let defaults: Value = if xgboost {
            XGBRegressor::new().params()
        } else if catboost {
            CatBoostRegressor::new().params()
        } else {
            LGBMRegressor::new().params()
        };
        let mut more: Fields = Fields::new();
        for (key, value) in m
            .params
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(key, value)| {
                !set.contains_key(*key) && defaults[*key] != **value && *key != "qid"
            })
        {
            more.insert(
                key.clone(),
                match value {
                    Value::Object(signs) => json!(features.signs(own, signs)),
                    Value::Array(groups) => features.groups(own, groups),
                    value => value.clone(),
                },
            );
        }
        // What the library calls the columns of an array.
        let numbered: Vec<String> = (0..columns.len())
            .map(|i| format!("{}{i}", if catboost { "" } else { "Column_" }))
            .collect();
        let names: &[String] = if named { columns } else { &numbered };
        let mut f: Fields = Fields::new();
        if catboost {
            // It keeps the settings a user gave, no `None`, and says the loss of its own accord.
            let given: CatBoostParams = serde_json::from_value(m.params.clone())?;
            let loss: &str = given.loss(classes.len());
            set.retain(|_, value| *value != plain(Value::Null));
            if m.params["class_weights"] == "balanced" {
                set.remove("class_weights");
                set.insert("auto_class_weights".into(), plain("Balanced"));
            }
            more.iter()
                .for_each(|(key, value)| drop(set.insert(key.clone(), python(value))));
            set.insert("loss_function".into(), plain(loss));
            let label_type: DataType = match kind {
                Kind::Integer => DataType::Int64,
                Kind::Float => DataType::Float64,
                Kind::Boolean => DataType::Boolean,
                Kind::Text => DataType::String,
            };
            let model = CatBoostModel {
                trees: &trees,
                baseline: &learned.baseline_,
                names,
                categories: &categories,
                loss,
                classes,
                label_type: Some(&label_type),
                nan_max: m.params["nan_mode"] == "Max",
            };
            f.extend(set.clone());
            f.insert(
                "__model".into(),
                self.bytes("builtins.bytes", "BytesNode", catboost_binary(&model)?),
            );
            return Ok((object(&path, set), object(&path, f)));
        }
        if xgboost {
            let objective: &str = match m.params["objective"].as_str().unwrap_or_default() {
                "binary:logistic" if classes.len() > 2 => "multi:softprob",
                name => name,
            };
            set.insert("objective".into(), plain(objective));
            if more.contains_key("rate_drop") {
                set.insert("booster".into(), plain("dart"));
            }
            if !more.is_empty() {
                set.insert("kwargs".into(), python(&more.into()));
            }
            let model = XgbModel {
                trees: &trees,
                baseline: &learned.baseline_,
                names: columns,
                named,
                categories: &categories,
                objective,
                settings: m.params.clone(),
            };
            let handle: Value = self.bytes("bytearray", "BytearrayNode", xgboost_state(&model)?);
            f.insert(
                "_Booster".into(),
                object(
                    "xgboost.core.Booster",
                    Fields::from_iter([("handle".into(), handle)]),
                ),
            );
            if !classes.is_empty() {
                f.insert("n_classes_".into(), plain(classes.len()));
            }
            let mut fitted: Fields = set.clone();
            fitted.extend(f);
            return Ok((object(&path, set), object(&path, fitted)));
        }
        more.iter()
            .for_each(|(key, value)| drop(set.insert(key.clone(), python(value))));
        let settings: LgbmParams = serde_json::from_value(m.params.clone())?;
        let objective: String = settings.objective_line(classes.len());
        let short: &str = objective.split(' ').next().unwrap_or_default();
        let known: Vec<&Vec<String>> = categories
            .iter()
            .flatten()
            .filter_map(|c| {
                if let Categories::Text(names) = c {
                    Some(names)
                } else {
                    None
                }
            })
            .collect();
        let text: String = lightgbm_model(&LgbmModel {
            trees: &trees,
            baseline: &learned.baseline_,
            names,
            categories: &categories,
            objective: objective.clone(),
        })?;
        let mut booster: Fields = Fields::new();
        for (key, value) in [
            ("_handle", json!(text)),
            ("_network", json!(false)),
            ("_Booster__need_reload_eval_info", json!(true)),
            ("_train_data_name", json!("training")),
            ("_Booster__set_objective_to_none", json!(false)),
            ("best_iteration", json!(0)),
            ("best_score", json!({})),
            ("name_valid_sets", json!([])),
            ("_Booster__num_dataset", json!(0)),
            ("_Booster__init_predictor", Value::Null),
            ("_Booster__num_class", json!(learned.baseline_.len())),
            ("_Booster__inner_predict_buffer", json!([])),
            ("_Booster__is_predicted_cur_iter", json!([])),
            ("_Booster__num_inner_eval", json!(0)),
            ("_Booster__name_inner_eval", json!([])),
            ("_Booster__higher_better_inner_eval", json!([])),
            ("train_set_version", json!(1)),
            (
                "pandas_categorical",
                if named { json!(known) } else { Value::Null },
            ),
            ("params", json!({"objective": short})),
        ] {
            booster.insert(key.into(), python(&value));
        }
        f.insert("_Booster".into(), object("lightgbm.basic.Booster", booster));
        for (key, value) in [
            ("_evals_result", json!({})),
            ("_best_score", json!({})),
            ("_best_iteration", json!(0)),
            ("_other_params", more.into()),
            ("_objective", json!(short)),
            ("_class_weight", Value::Null),
            ("_class_map", Value::Null),
            ("_fitted_with_feature_names", json!(named)),
            ("_n_features", json!(features.width)),
            ("_n_features_in", json!(features.width)),
            ("_classes", Value::Null),
            ("_n_classes", json!(-1)),
            ("fitted_", json!(true)),
        ] {
            f.insert(key.into(), python(&value));
        }
        // What the constructor sets, before `fit`.
        let mut fresh: Fields = set.clone();
        fresh.extend(
            f.iter()
                .filter(|(key, _)| key.as_str() != "fitted_")
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        for (key, value) in [
            ("_Booster", Value::Null),
            ("_best_iteration", json!(-1)),
            ("_objective", m.params["objective"].clone()),
            ("_fitted_with_feature_names", json!(false)),
            ("_n_features", json!(-1)),
            ("_n_features_in", json!(-1)),
        ] {
            fresh.insert(key.into(), python(&value));
        }
        if !classes.is_empty() {
            let labels: Value = self.labels(classes, kind, false);
            f.insert("_le".into(), label_encoder(labels.clone()));
            f.insert("_classes".into(), labels);
            f.insert("_n_classes".into(), plain(classes.len()));
        }
        if m.name == "LGBMRanker" {
            f.insert("_eval_at".into(), tuple((1..=5).map(|k| python(&json!(k)))));
        }
        set.extend(f);
        Ok((object(&path, fresh), object(&path, set)))
    }

    /// The learned part of a `CategoricalNB`: a table of classes by categories per column.
    fn categories(
        &mut self,
        f: &mut Fields,
        learned: &Value,
        features: &Features,
    ) -> Result<(), ModelError> {
        let all = |value: &Value| value.as_array().cloned().unwrap_or_default();
        if all(&learned["text"]).iter().any(|c| !c.is_null()) {
            return Err(unsupported(
                "a CategoricalNB that reads text",
                "whole numbers: put an OrdinalEncoder before it in a Pipeline",
            ));
        }
        if features.place.len() < features.width {
            return Err(unsupported(
                "a CategoricalNB that left a column out",
                "a CategoricalNB that reads every column its preprocessing gives: leave the constant ones out of it",
            ));
        }
        let alpha: f64 = number(&learned["alpha"]);
        let (mut counts, mut logs): (Vec<Value>, Vec<Value>) = (
            vec![Value::Null; features.width],
            vec![Value::Null; features.width],
        );
        let mut sizes: Vec<i64> = vec![0; features.width];
        for (table, &place) in all(&learned["category_count_"]).iter().zip(&features.place) {
            let rows: Vec<Vec<f64>> = all(table).iter().map(numbers).collect();
            let shape: [usize; 2] = [rows.len(), rows.first().map_or(0, Vec::len)];
            let share = |row: &Vec<f64>| -> Vec<f64> {
                let sum: f64 = row.iter().map(|n| n + alpha).sum();
                row.iter().map(|n| (n + alpha).ln() - sum.ln()).collect()
            };
            logs[place] = self.floats(&rows.iter().map(share).collect::<Vec<_>>().concat(), &shape);
            counts[place] = self.floats(&rows.concat(), &shape);
            sizes[place] = shape[1] as i64;
        }
        f.insert("category_count_".into(), list(counts));
        f.insert("feature_log_prob_".into(), list(logs));
        f.insert("n_categories_".into(), self.integers(&sizes));
        f.insert(
            "class_count_".into(),
            self.row(&numbers(&learned["class_count_"])),
        );
        let priors: Vec<f64> = all(&learned["class_log_prior_"])
            .iter()
            .map(|p| p.as_f64().unwrap_or(f64::NEG_INFINITY))
            .collect();
        f.insert("class_log_prior_".into(), self.row(&priors));
        Ok(())
    }

    /// The learned part of a bag. scikit-learn's copies get bare arrays and the classes by
    /// number, so each is a model of its own without names.
    fn bag(&mut self, f: &mut Fields, m: &Fitted, columns: &[String]) -> Result<(), ModelError> {
        if columns.is_empty() {
            return Err(unsupported(
                format!("a {} of models that read no column", m.name),
                "a bag of models that learn from the columns",
            ));
        }
        let Holds::Copies(models) = &m.holds else {
            return Err(ModelError::NotFitted { model: "bag" });
        };
        let classes: Vec<String> = texts(&m.learned["classes_"]);
        let share: f64 = number(&m.params["max_features"]);
        let (mut copies, mut places): (Vec<Value>, Vec<Value>) = Default::default();
        let mut fresh: Option<Value> = None;
        for copy in models {
            let prep: Option<Value> = copy.prep_state()?;
            // With `max_features` a copy sees its own columns only.
            let seen: Vec<String> = match &prep {
                _ if share >= 1.0 => columns.to_vec(),
                None => table_reads(*copy)?,
                Some(prep) => prep_of(prep)?
                    .layout()
                    .0
                    .iter()
                    .filter(|c| columns.contains(c))
                    .cloned()
                    .collect(),
            };
            let place: Vec<i64> = seen
                .iter()
                .filter_map(|name| columns.iter().position(|c| c == name))
                .map(|i| i as i64)
                .collect();
            places.push(self.integers(&place));
            // A `Pipeline`'s copy gets the drawn rows themselves, a model its weights.
            let drawn: bool = m.params["bootstrap"] == json!(true) && prep.is_none();
            let (before, after): (Value, Value) = self.any(
                *copy,
                Some(&seen),
                false,
                (!classes.is_empty()).then_some(&classes[..]),
                drawn,
            )?;
            copies.push(after);
            fresh.get_or_insert(before);
        }
        let base: Value = fresh.unwrap_or_default();
        f.insert("estimator".into(), base.clone());
        f.insert("estimator_".into(), base);
        f.insert("estimator_params".into(), tuple([]));
        f.insert("estimators_".into(), list(copies));
        f.insert("estimators_features_".into(), list(places));
        f.insert(
            "_max_features".into(),
            plain(((share * columns.len() as f64) as usize).max(1)),
        );
        if !classes.is_empty() {
            f.insert("n_classes_".into(), plain(classes.len()));
        }
        Ok(())
    }

    /// A search: its best model, which answers for it, and what it tried. Its own model is written
    /// with the best settings: a new search sets them anyway.
    fn search(
        &mut self,
        m: &Fitted,
        (best, results, splits): (&dyn Model, &Dataset, usize),
        columns: &[String],
        named: bool,
        path: &str,
    ) -> Result<(Value, Value), ModelError> {
        let (before, after): (Value, Value) =
            self.any(best, Some(columns), named, m.numbered, false)?;
        // A grid keeps C = inf as text.
        let one = |name: &str, value: &Value| {
            if name.rsplit("__").next() == Some("C") {
                float(number(value))
            } else {
                python(value)
            }
        };
        let own = |params: &Value| {
            dict(
                "str",
                params
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(name, value)| (python_name(best, name), one(name, value)))
                    .collect(),
            )
        };
        let tried: Vec<Value> = results
            .column("params")?
            .str()?
            .iter()
            .map(|text| serde_json::from_str(text.unwrap_or("null")))
            .collect::<Result<_, _>>()?;
        let mut set: Fields = settings(
            m.name,
            &m.params,
            &[],
            &Features {
                place: Vec::new(),
                width: 0,
            },
            Kind::Text,
        );
        let space: &str = if m.name == "GridSearchCV" {
            "param_grid"
        } else {
            "param_distributions"
        };
        let mut ranges: bool = false;
        // A range is one of scipy's objects: the values it gave stand for it.
        let mut listed = |space: &Value| -> Value {
            let mut all: Fields = Fields::new();
            for (name, values) in space.as_object().into_iter().flatten() {
                let drawn: Vec<Value> = match values {
                    Value::Array(values) => values.clone(),
                    _ => {
                        ranges = true;
                        tried.iter().map(|params| params[name].clone()).collect()
                    }
                };
                all.insert(
                    python_name(best, name),
                    list(drawn.iter().map(|value| one(name, value))),
                );
            }
            dict("str", all)
        };
        let spaces: Value = match &m.params[space] {
            Value::Array(several) => list(several.iter().map(&mut listed)),
            one => listed(one),
        };
        if ranges {
            crate::error::warn(
                "save_skops writes a search's ranges as the values it drew from them. The file predicts the same; a new fit in Python would try those values again",
            );
        }
        set.insert(space.into(), spaces);
        set.insert("estimator".into(), before.clone());

        let mut f: Fields = Fields::new();
        let several: Vec<String> = texts(&m.params["scoring"]);
        f.insert(
            "scorer_".into(),
            match m.params["scoring"].as_str() {
                Some("") => object(
                    "sklearn.metrics._scorer._PassthroughScorer",
                    Fields::from_iter([("_estimator".into(), before)]),
                ),
                Some(name) => scorer(name)?,
                None => dict(
                    "str",
                    several
                        .iter()
                        .map(|name| Ok((name.clone(), scorer(name)?)))
                        .collect::<Result<_, ModelError>>()?,
                ),
            },
        );
        f.insert("multimetric_".into(), plain(!several.is_empty()));
        f.insert("n_splits_".into(), plain(splits));
        f.insert(
            "best_index_".into(),
            self.array(
                "int64",
                "'<i8'",
                &[],
                (m.learned["best_index_"].as_i64().unwrap_or(0)).to_le_bytes(),
            ),
        );
        f.insert(
            "best_score_".into(),
            self.scalar(number(&m.learned["best_score_"])),
        );
        f.insert("best_params_".into(), own(&m.learned["best_params_"]));
        f.insert("best_estimator_".into(), after);
        // It takes them from the best model, and CatBoost's has other words for them.
        if named && (!best.name().starts_with("CatBoost") || best.prep_state()?.is_some()) {
            f.insert("feature_names_in_".into(), strings(columns));
        }
        let mut table: Fields = Fields::new();
        for name in results.columns() {
            let column: &polars::prelude::Column = results.column(&name)?;
            if name == "params" {
                table.insert(name, list(tried.iter().map(own)));
            } else if let Some(setting) = name.strip_prefix("param_") {
                // The type of the values there are, as numpy finds it: another grid may lack the setting.
                let values: Vec<Option<&Value>> =
                    tried.iter().map(|params| params.get(setting)).collect();
                let all = |test: fn(&Value) -> bool| values.iter().flatten().all(|v| test(v));
                let c: bool = setting.rsplit("__").next() == Some("C");
                let data: Value = if all(Value::is_i64) {
                    self.integers(
                        &values
                            .iter()
                            .map(|v| v.and_then(Value::as_i64).unwrap_or(0))
                            .collect::<Vec<i64>>(),
                    )
                } else if c || all(Value::is_number) {
                    self.row(
                        &values
                            .iter()
                            .map(|v| v.map_or(0.0, number))
                            .collect::<Vec<f64>>(),
                    )
                } else if all(Value::is_boolean) {
                    self.array(
                        "ndarray",
                        "'|b1'",
                        &[values.len()],
                        values.iter().map(|v| u8::from(*v == Some(&json!(true)))),
                    )
                } else {
                    objects(
                        values
                            .iter()
                            .map(|v| v.map_or(Value::Null, python))
                            .collect(),
                    )
                };
                let mut masked: Value = node("numpy.ma.MaskedArray", "MaskedArrayNode");
                let mask: Value = self.array(
                    "ndarray",
                    "'|b1'",
                    &[values.len()],
                    values.iter().map(|v| u8::from(v.is_none())),
                );
                masked["content"] = json!({"data": data, "mask": mask});
                table.insert(format!("param_{}", python_name(best, setting)), masked);
            } else {
                let values: Vec<f64> = column
                    .cast(&DataType::Float64)?
                    .f64()?
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect();
                let node: Value = match name.starts_with("rank_") {
                    true => self.array(
                        "ndarray",
                        "'<i4'",
                        &[values.len()],
                        values.iter().flat_map(|v| (*v as i32).to_le_bytes()),
                    ),
                    false => self.row(&values),
                };
                table.insert(name, node);
            }
        }
        f.insert("cv_results_".into(), dict("str", table));
        Ok(both(path, set, f))
    }

    /// A stack: its models, which know the classes by number, and the final one, which reads
    /// an array of their predictions (then of the features, with `passthrough`).
    fn stack(
        &mut self,
        m: &Fitted,
        stack: &Stack,
        columns: &[String],
        named: bool,
        path: &str,
    ) -> Result<(Value, Value), ModelError> {
        if named
            && columns.len() > stack.feature_names_in_.len()
            && stack.estimators_.iter().any(|model| !model.picks_columns())
        {
            return Err(unsupported(
                "a stack with a Pipeline that reads a constant or identifier column, which its other models leave out",
                "models that read the same columns: drop that one, or put every model in a Pipeline",
            ));
        }
        let last = stack
            .final_estimator_
            .as_deref()
            .ok_or(ModelError::NotFitted { model: "Stacking" })?;
        let numbered: Option<&[String]> = stack.classifier.then_some(&stack.classes[..]);
        let method: &str = if stack.classifier {
            &stack.stack_method
        } else {
            "predict"
        };
        let given: Value =
            json!({"cv": stack.cv, "passthrough": stack.passthrough, "stack_method": method});
        let mut set: Fields = settings(
            m.name,
            &given,
            &[],
            &Features {
                place: Vec::new(),
                width: 0,
            },
            Kind::Text,
        );
        let (mut models, mut fitted, mut by_name): (Vec<Value>, Vec<Value>, Fields) =
            Default::default();
        for ((name, _), model) in stack.estimators.iter().zip(&stack.estimators_) {
            let (before, after): (Value, Value) =
                self.any(model.as_ref(), Some(columns), named, numbered, false)?;
            models.push(tuple([plain(name.as_str()), before]));
            by_name.insert(name.clone(), after.clone());
            fitted.push(after);
        }
        let passed: &[String] = if stack.passthrough { columns } else { &[] };
        let read: Vec<String> = stack
            .outputs_
            .iter()
            .flatten()
            .chain(passed)
            .cloned()
            .collect();
        let (before, after): (Value, Value) =
            self.any(last, Some(&read), false, numbered, false)?;
        set.insert("estimators".into(), list(models));
        set.insert("final_estimator".into(), before);
        let mut f: Fields = Fields::new();
        f.insert("estimators_".into(), list(fitted));
        let mut bunch: Value = dict("str", by_name);
        (bunch["__class__"], bunch["__module__"]) = (json!("Bunch"), json!("sklearn.utils._bunch"));
        f.insert("named_estimators_".into(), bunch);
        f.insert("final_estimator_".into(), after);
        f.insert(
            "stack_method_".into(),
            list(
                stack
                    .stack_method_
                    .iter()
                    .map(|method| plain(method.as_str())),
            ),
        );
        f.insert(
            "_n_feature_outs".into(),
            list(stack.outputs_.iter().map(|names| plain(names.len()))),
        );
        if named {
            f.insert("feature_names_in_".into(), strings(columns));
        }
        if stack.classifier {
            let classes: Vec<String> = stack.classes.iter().filter_map(|c| m.class(c)).collect();
            let kind: Kind = if m.numbered.is_some() {
                Kind::Integer
            } else {
                Kind::of_classes(&classes, &m.learned["dtype"])
            };
            let labels: Value = self.labels(&classes, kind, false);
            f.insert("_label_encoder".into(), label_encoder(labels.clone()));
            f.insert("classes_".into(), labels);
        }
        Ok(both(path, set, f))
    }

    /// The learned part of a tree, a forest or AdaBoost.
    fn trees(
        &mut self,
        f: &mut Fields,
        m: &Fitted,
        features: &Features,
        classes: &[String],
        kind: Kind,
    ) -> Result<(), ModelError> {
        let trees: Vec<Tree> = read_trees(&m.weights, features.place.len(), classes.len().max(1))?;
        let class: String = m
            .name
            .replace("RandomForest", "DecisionTree")
            .replace("ExtraTrees", "ExtraTree")
            .replace("AdaBoost", "DecisionTree");
        // The settings of the trees a forest grows, or of AdaBoost's own tree.
        let params: &Value = match m.name {
            "AdaBoostClassifier" => &m.params["estimator"]["params"],
            _ => &m.params,
        };
        let signs: bool = params["monotonic_cst"]
            .as_object()
            .is_some_and(|signs| !signs.is_empty());
        let drawn: bool = m.drawn
            || m.name == "RandomForestRegressor" && params["bootstrap"] != json!(false)
            || m.name == "ExtraTreesRegressor" && params["bootstrap"] == json!(true);
        let criterion: &str = params["criterion"].as_str().unwrap_or("gini");
        // Its tree as `new` makes it, and with the forest's settings.
        let (mut fresh, mut settings): (Fields, Fields) = Default::default();
        for (key, default) in settings_of(&class)
            .map(|(_, all)| all)
            .unwrap_or_default()
            .as_object()
            .into_iter()
            .flatten()
        {
            let value: &Value = match key.as_str() {
                "splitter" | "class_weight" | "monotonic_cst" | "random_state" => default,
                _ => params.get(key).unwrap_or(default),
            };
            fresh.insert(key.clone(), python(default));
            settings.insert(key.clone(), python(value));
        }
        let outputs: usize = classes.len();
        let learned = |file: &mut Self, f: &mut Fields, tree: &Tree| {
            f.insert("n_outputs_".into(), plain(1));
            if outputs > 0 {
                let n: Value = file.array("int64", "'<i8'", &[], (outputs as i64).to_le_bytes());
                f.insert("n_classes_".into(), n);
            }
            let drawn_per_node: usize = tree_features(&params["max_features"], features.width);
            f.insert("max_features_".into(), plain(drawn_per_node));
            let tree: Value = file.tree(tree, features, outputs, criterion, (signs, drawn));
            f.insert("tree_".into(), tree);
        };
        if m.name.starts_with("DecisionTree") {
            learned(self, f, &trees[0]); // `read_trees` gives one at least
            return Ok(());
        }
        let path: String = format!("sklearn.tree._classes.{class}");
        // A forest's trees know their classes by number, AdaBoost's by name.
        let ada: bool = m.name == "AdaBoostClassifier";
        let inner: Option<Value> = (outputs > 0).then(|| match ada {
            true => self.labels(classes, kind, false),
            false => self.row(&(0..outputs).map(|c| c as f64).collect::<Vec<f64>>()),
        });
        let mut grown: Vec<Value> = Vec::with_capacity(trees.len());
        for tree in &trees {
            let mut own: Fields = settings.clone();
            own.insert("n_features_in_".into(), plain(features.width));
            if let Some(classes) = &inner {
                own.insert("classes_".into(), classes.clone());
            }
            learned(self, &mut own, tree);
            grown.push(estimator(&path, own));
        }
        f.insert("estimators_".into(), list(grown));
        if ada {
            f.insert("estimator_".into(), estimator(&path, settings.clone()));
            f.insert("estimator".into(), estimator(&path, settings));
            f.insert("estimator_params".into(), tuple([]));
            f.insert("n_classes_".into(), plain(outputs));
            for name in ["estimator_weights_", "estimator_errors_"] {
                f.insert(name.into(), self.row(&numbers(&m.learned[name])));
            }
            return Ok(());
        }
        f.insert("estimator_".into(), estimator(&path, fresh.clone()));
        f.insert("estimator".into(), estimator(&path, fresh));
        let names = [
            "criterion",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "min_weight_fraction_leaf",
            "max_features",
            "max_leaf_nodes",
            "min_impurity_decrease",
            "random_state",
            "ccp_alpha",
            "monotonic_cst",
        ];
        f.insert("estimator_params".into(), tuple(names.map(plain)));
        f.insert("n_outputs_".into(), plain(1));
        if outputs > 0 {
            f.insert("n_classes_".into(), plain(outputs));
        }
        if !m.learned["oob_score_"].is_null() {
            f.insert("oob_score_".into(), float(number(&m.learned["oob_score_"])));
        }
        Ok(())
    }

    /// One `sklearn.tree._tree.Tree`. rusmlai keeps no impurity per node: a classifier's comes
    /// from its class shares, and a regressor's starts at 0 in the leaves and grows by what each
    /// split gained, so `feature_importances_` (which reads the differences only) is right.
    /// With `monotonic_cst` the node values are clipped, so the impurity is NaN there.
    fn tree(
        &mut self,
        tree: &Tree,
        features: &Features,
        classes: usize,
        criterion: &str,
        (signs, drawn): (bool, bool),
    ) -> Value {
        let n: usize = tree.node_count();
        let (feature, threshold, right, missing) = (
            tree.feature(),
            tree.threshold(),
            tree.children_right(),
            tree.missing_go_to_left(),
        );
        let outputs: usize = classes.max(1);
        let mut values: Vec<f64> = tree.value().to_vec();
        let mut weight: Vec<f64> = tree
            .n_node_samples()
            .iter()
            .map(|rows| f64::from(*rows))
            .collect();
        let mut impurity: Vec<f64> = vec![0.0; n];
        let mut depth: Vec<usize> = vec![0; n];
        for i in (0..n).filter(|i| feature[*i] >= 0) {
            let (l, r): (usize, usize) = (i + 1, right[i] as usize);
            (depth[l], depth[r]) = (depth[i] + 1, depth[i] + 1);
            // A bootstrap tree counts each row once, not as often as it was drawn: the means of
            // a node and its children give the share of the weight that went left.
            if drawn && !signs && values[l] != values[r] {
                let share: f64 =
                    ((values[i] - values[r]) / (values[l] - values[r])).clamp(0.0, 1.0);
                (weight[l], weight[r]) = (weight[i] * share, weight[i] * (1.0 - share));
            }
        }
        if classes > 0 {
            for (i, shares) in values.chunks_mut(classes).enumerate() {
                weight[i] = shares.iter().sum();
                shares.iter_mut().for_each(|v| *v /= weight[i]);
                impurity[i] = match criterion {
                    "gini" => 1.0 - shares.iter().map(|p| p * p).sum::<f64>(),
                    _ => -shares
                        .iter()
                        .filter(|p| **p > 0.0)
                        .map(|p| p * p.log2())
                        .sum::<f64>(),
                };
            }
        } else {
            for i in (0..n).rev().filter(|i| feature[*i] >= 0) {
                let (l, r): (usize, usize) = (i + 1, right[i] as usize);
                let (a, b): (f64, f64) = (weight[l] / weight[i], weight[r] / weight[i]);
                impurity[i] =
                    a * impurity[l] + b * impurity[r] + a * b * (values[l] - values[r]).powi(2);
            }
        }
        if signs {
            impurity.fill(f64::NAN);
        }
        let mut bytes: Vec<u8> = Vec::with_capacity(n * 64);
        for i in 0..n {
            let leaf: bool = feature[i] < 0;
            let (l, r): (i64, i64) = if leaf {
                (-1, -1)
            } else {
                (i as i64 + 1, right[i] as i64)
            };
            let read: i64 = if leaf {
                -2
            } else {
                features.place[feature[i] as usize] as i64
            };
            bytes.extend([l, r, read].iter().flat_map(|v| v.to_le_bytes()));
            bytes.extend(
                [if leaf { -2.0 } else { threshold[i] }, impurity[i]]
                    .iter()
                    .flat_map(|v| v.to_le_bytes()),
            );
            bytes.extend(i64::from(tree.n_node_samples()[i]).to_le_bytes());
            bytes.extend(weight[i].to_le_bytes());
            bytes.extend([missing[i], 0, 0, 0, 0, 0, 0, 0]);
        }
        const NODE: &str = "[('left_child', '<i8'), ('right_child', '<i8'), ('feature', '<i8'), ('threshold', '<f8'), ('impurity', '<f8'), \
                            ('n_node_samples', '<i8'), ('weighted_n_node_samples', '<f8'), ('missing_go_to_left', '|u1'), ('', '|V7')]";
        let mut state: Fields = Fields::new();
        state.insert(
            "max_depth".into(),
            plain(depth.iter().max().copied().unwrap_or(0)),
        );
        state.insert("node_count".into(), plain(n));
        state.insert("nodes".into(), self.array("ndarray", NODE, &[n], bytes));
        state.insert("values".into(), self.floats(&values, &[n, 1, outputs]));
        let mut out: Value = node("sklearn.tree._tree.Tree", "TreeNode");
        out["__reduce__"] = json!({"args": tuple([plain(features.width), self.integers(&[outputs as i64]), plain(1)])});
        out["content"] = dict("str", state);
        out
    }

    /// The learned part of histogram boosting, and its categorical columns with their
    /// categories as scikit-learn sorts them.
    fn boosting(
        &mut self,
        f: &mut Fields,
        m: &Fitted,
        features: &Features,
        classes: &[String],
    ) -> Result<Vec<(usize, Categories)>, ModelError> {
        let trees: Vec<Tree> = read_trees(&m.weights, features.place.len(), 1)?;
        let learned: Vec<Option<Categories>> =
            serde_json::from_value(m.learned["categories_"].clone()).unwrap_or_default();
        // The code scikit-learn gives each category: text that pandas reads as numbers is in the
        // order of the numbers there.
        let mut codes: Vec<Vec<u32>> = vec![Vec::new(); features.place.len()];
        let mut known: Vec<(usize, Categories)> = Vec::new();
        for (i, categories) in learned.into_iter().enumerate() {
            let Some(mut categories) = categories else {
                continue;
            };
            codes[i] = (0..256).collect();
            if let Categories::Text(names) = &mut categories
                && matches!(Kind::of_categories(names), Kind::Integer | Kind::Float)
            {
                let mut order: Vec<usize> = (0..names.len()).collect();
                order.sort_by(|a, b| {
                    number(&json!(names[*a])).total_cmp(&number(&json!(names[*b])))
                });
                order
                    .iter()
                    .enumerate()
                    .for_each(|(code, own)| codes[i][*own] = code as u32);
                *names = order.iter().map(|own| names[*own].clone()).collect();
            }
            known.push((features.place[i], categories));
        }
        known.sort_by_key(|(column, _)| *column);
        // The trees read the categorical columns first, then the others.
        let first: Vec<usize> = known.iter().map(|(column, _)| *column).collect();
        let order: Vec<usize> = first
            .iter()
            .copied()
            .chain((0..features.width).filter(|c| !first.contains(c)))
            .collect();
        let place = features
            .place
            .iter()
            .map(|c| order.iter().position(|o| o == c).unwrap_or(0))
            .collect();
        let features = &Features {
            place,
            width: features.width,
        };
        let baseline: Vec<f64> = numbers(&m.learned["baseline_"]);
        let per_round: usize = baseline.len().max(1);
        let rounds: Vec<Value> = trees
            .chunks(per_round)
            .map(|round| {
                list(
                    round
                        .iter()
                        .map(|tree| self.predictor(tree, features, &codes)),
                )
            })
            .collect();
        f.insert("_predictors".into(), list(rounds));
        f.insert(
            "_baseline_prediction".into(),
            self.floats(&baseline, &[1, per_round]),
        );
        f.insert("n_trees_per_iteration_".into(), plain(per_round));
        f.insert("_n_features".into(), plain(features.width));
        for name in [
            "is_categorical_",
            "_preprocessor",
            "_is_categorical_remapped",
            "_scorer",
        ] {
            f.insert(name.into(), plain(Value::Null));
        }
        for name in ["train_score_", "validation_score_"] {
            f.insert(name.into(), self.row(&numbers(&m.learned[name])));
        }
        let stops: bool = !numbers(&m.learned["validation_score_"]).is_empty();
        f.insert("do_early_stopping_".into(), plain(stops));
        if m.drawn {
            f.insert("_fitted_with_sw".into(), plain(true)); // scikit-learn's bag draws rows as weights
        }
        f.insert("_use_validation_data".into(), plain(true)); // `validation_fraction` is never None here

        // Its buckets: only the categorical ones matter once fitted ([`File::coded`]).
        let bins: usize = m.params["max_bins"].as_u64().unwrap_or(255) as usize;
        let mut mapper: Fields = Fields::new();
        for (key, value) in [
            ("n_bins", json!(bins + 1)),
            ("subsample", json!(200_000)),
            ("is_categorical", Value::Null),
            ("known_categories", Value::Null),
            ("random_state", Value::Null),
            ("n_threads", json!(1)),
            ("missing_values_bin_idx_", json!(bins)),
        ] {
            mapper.insert(key.into(), plain(value));
        }
        mapper.insert(
            "is_categorical_".into(),
            self.array(
                "ndarray",
                "'|u1'",
                &[features.width],
                vec![0u8; features.width],
            ),
        );
        let none: Value = self.row(&[]);
        mapper.insert("bin_thresholds_".into(), list(vec![none; features.width]));
        f.insert(
            "_bin_mapper".into(),
            estimator(
                "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
                mapper,
            ),
        );

        // The loss turns scores into predictions through its link.
        let quantile: f64 = number(&m.params["quantile"]);
        let (loss, link, n, args): (&str, &str, Value, Option<f64>) = match (
            m.params["loss"].as_str().unwrap_or("squared_error"),
            classes.len(),
        ) {
            (_, 2) => ("HalfBinomialLoss", "LogitLink", json!(2), None),
            (_, k) if k > 2 => ("HalfMultinomialLoss", "MultinomialLogit", json!(k), None),
            ("absolute_error", _) => ("AbsoluteError", "IdentityLink", Value::Null, None),
            ("gamma", _) => ("HalfGammaLoss", "LogLink", Value::Null, None),
            ("poisson", _) => ("HalfPoissonLoss", "LogLink", Value::Null, None),
            ("quantile", _) => ("PinballLoss", "IdentityLink", Value::Null, Some(quantile)),
            _ => ("HalfSquaredError", "IdentityLink", Value::Null, None),
        };
        let mut kernel: Value = node(&format!("sklearn._loss._loss.Cy{loss}"), "LossNode");
        kernel["__reduce__"] = json!({"args": tuple(args.map(float))});
        kernel["content"] = dict("str", Fields::new());
        let mut inner: Fields = Fields::new();
        inner.insert("closs".into(), kernel);
        inner.insert(
            "link".into(),
            object(&format!("sklearn._loss.link.{link}"), Fields::new()),
        );
        inner.insert("n_classes".into(), plain(n));
        for name in ["xp", "device"] {
            inner.insert(name.into(), plain(Value::Null));
        }
        f.insert(
            "_loss".into(),
            object(&format!("sklearn._loss.loss.{loss}"), inner),
        );
        if let Some(labels) = f.get("classes_").cloned() {
            f.insert("_label_encoder".into(), label_encoder(labels));
        }
        Ok(known)
    }

    /// What histogram boosting on the categorical columns `known` holds besides its trees: a
    /// `ColumnTransformer` of its own, which codes their categories.
    fn coded(
        &mut self,
        f: &mut Fields,
        known: &[(usize, Categories)],
        columns: &[String],
        named: bool,
    ) {
        let width: usize = columns.len();
        let is_hot = |i: usize| known.iter().any(|(column, _)| *column == i);
        let mut flags = |all: Vec<bool>| {
            self.array("ndarray", "'|b1'", &[width], all.into_iter().map(u8::from))
        };
        let hot: Value = flags((0..width).map(is_hot).collect());
        let cold: Value = flags((0..width).map(|i| !is_hot(i)).collect());
        let moved: Value = flags((0..width).map(|i| i < known.len()).collect());
        let config = || python(&json!({"transform": "default"}));
        let names = |hot: bool| -> Vec<String> {
            (0..width)
                .filter(|i| is_hot(*i) == hot)
                .map(|i| columns[i].clone())
                .collect()
        };

        let mut encoder: Fields = Fields::new();
        for (key, value) in [
            ("categories", json!("auto")),
            ("handle_unknown", json!("use_encoded_value")),
            ("min_frequency", Value::Null),
            ("max_categories", Value::Null),
        ] {
            encoder.insert(key.into(), plain(value));
        }
        encoder.insert("dtype".into(), node("numpy.float64", "TypeNode"));
        encoder.insert("unknown_value".into(), float(f64::NAN));
        encoder.insert("encoded_missing_value".into(), float(f64::NAN));
        encoder.insert("_sklearn_output_config".into(), config());
        let sorted: Vec<Value> = known
            .iter()
            .map(|(_, categories)| match categories {
                Categories::Text(names) => self.labels(names, Kind::of_categories(names), false),
                Categories::Numbers(all)
                    if all.iter().all(|v| v.fract() == 0.0 && v.abs() < 1e15) =>
                {
                    self.integers(&all.iter().map(|v| *v as i64).collect::<Vec<i64>>())
                }
                Categories::Numbers(all) => self.row(all),
            })
            .collect();
        let mut learned: Fields = Fields::new();
        learned.insert("categories_".into(), list(sorted));
        learned.insert("_infrequent_enabled".into(), plain(false));
        learned.insert("_missing_indices".into(), dict("int", Fields::new()));
        learned.insert("n_features_in_".into(), plain(known.len()));

        // The numbers go through `check_array`, which turns them into floats.
        let mut check: Value = node("functools.partial", "PartialNode");
        let kinds: Fields = Fields::from_iter([
            ("dtype".into(), list([node("numpy.float64", "TypeNode")])),
            ("ensure_all_finite".into(), plain(false)),
        ]);
        check["content"] = json!({"func": node("sklearn.utils.validation.check_array", "FunctionNode"), "args": tuple([]), "kwds": dict("str", kinds), "namespace": plain(Value::Null)});
        let mut numbers: Fields = Fields::new();
        for (key, value) in [
            ("inverse_func", Value::Null),
            ("validate", json!(false)),
            ("accept_sparse", json!(false)),
            ("check_inverse", json!(true)),
            ("feature_names_out", Value::Null),
            ("kw_args", Value::Null),
            ("inv_kw_args", Value::Null),
        ] {
            numbers.insert(key.into(), plain(value));
        }
        numbers.insert("func".into(), check);
        numbers.insert("_sklearn_output_config".into(), config());
        let mut passed: Fields =
            Fields::from_iter([("n_features_in_".into(), plain(width - known.len()))]);
        if named {
            learned.insert("feature_names_in_".into(), strings(&names(true)));
            passed.insert("feature_names_in_".into(), strings(&names(false)));
        }
        let (encoder, coded): (Value, Value) = both(
            "sklearn.preprocessing._encoders.OrdinalEncoder",
            encoder,
            learned,
        );
        let (check, checked): (Value, Value) = both(
            "sklearn.preprocessing._function_transformer.FunctionTransformer",
            numbers,
            passed,
        );
        // scikit-learn leaves a part with no column as it was.
        let checked: Value = if width == known.len() {
            check.clone()
        } else {
            checked
        };

        let parts = |encoder: Value, numbers: Value| {
            [
                tuple([plain("encoder"), encoder, hot.clone()]),
                tuple([plain("numerical"), numbers, cold.clone()]),
            ]
        };
        let remainder: Value = tuple([
            plain("remainder"),
            plain("drop"),
            list((0..width).map(|_| plain(false))),
        ]);
        let places = |hot: bool| list((0..width).filter(|i| is_hot(*i) == hot).map(plain));
        let mut prep: Fields = Fields::new();
        for (key, value) in [
            ("remainder", json!("drop")),
            ("sparse_threshold", json!(0.3)),
            ("n_jobs", Value::Null),
            ("transformer_weights", Value::Null),
            ("verbose", json!(false)),
            ("verbose_feature_names_out", json!(true)),
            ("n_features_in_", json!(width)),
            ("sparse_output_", json!(false)),
        ] {
            prep.insert(key.into(), plain(value));
        }
        prep.insert("transformers".into(), list(parts(encoder, check)));
        prep.insert(
            "transformers_".into(),
            list(parts(coded, checked).into_iter().chain([remainder.clone()])),
        );
        prep.insert("_columns".into(), list([hot.clone(), cold.clone()]));
        prep.insert("_remainder".into(), remainder);
        prep.insert(
            "_transformer_to_input_indices".into(),
            dict(
                "str",
                Fields::from_iter([
                    ("encoder".into(), places(true)),
                    ("numerical".into(), places(false)),
                    ("remainder".into(), list([])),
                ]),
            ),
        );
        let rest: Value = if width == known.len() {
            slice(0, 0)
        } else {
            slice(known.len(), width)
        };
        prep.insert(
            "output_indices_".into(),
            dict(
                "str",
                Fields::from_iter([
                    ("encoder".into(), slice(0, known.len())),
                    ("numerical".into(), rest),
                    ("remainder".into(), slice(0, 0)),
                ]),
            ),
        );
        prep.insert("_sklearn_output_config".into(), config());
        if named {
            prep.insert("feature_names_in_".into(), strings(columns));
        }
        f.insert(
            "_preprocessor".into(),
            estimator(
                "sklearn.compose._column_transformer.ColumnTransformer",
                prep,
            ),
        );
        f.insert("is_categorical_".into(), hot.clone());
        f.insert("_is_categorical_remapped".into(), moved.clone());

        // The bucket of a category is its code, and the tables of known ones come from here.
        let mut codes: Vec<Value> = known
            .iter()
            .map(|(_, categories)| {
                let n: usize = match categories {
                    Categories::Text(names) => names.len(),
                    Categories::Numbers(all) => all.len(),
                };
                self.row(&(0..n).map(|code| code as f64).collect::<Vec<f64>>())
            })
            .collect();
        let bytes: Vec<u8> = (0..width).map(|i| u8::from(i < known.len())).collect();
        let is_categorical: Value = self.array("ndarray", "'|u1'", &[width], bytes);
        let mapper: &mut Value = &mut f["_bin_mapper"]["content"]["content"];
        mapper["is_categorical"] = moved;
        mapper["is_categorical_"] = is_categorical;
        mapper["known_categories"] = list(
            codes
                .iter()
                .cloned()
                .chain((known.len()..width).map(|_| plain(Value::Null))),
        );
        if let Some(Value::Array(edges)) = mapper["bin_thresholds_"].get_mut("content") {
            edges.splice(..known.len(), codes.drain(..));
        }
    }

    /// One tree of histogram boosting. `codes` are scikit-learn's codes of each categorical
    /// feature's categories.
    fn predictor(&mut self, tree: &Tree, features: &Features, codes: &[Vec<u32>]) -> Value {
        let n: usize = tree.node_count();
        let (feature, threshold, right, missing) = (
            tree.feature(),
            tree.threshold(),
            tree.children_right(),
            tree.missing_go_to_left(),
        );
        let mut depth: Vec<u32> = vec![0; n];
        let mut bytes: Vec<u8> = Vec::with_capacity(n * 56);
        // The categories that go left, a table of 256 bits per split on categories.
        let mut sets: Vec<[u32; 8]> = Vec::new();
        for i in 0..n {
            let left: Option<Vec<u32>> = tree.left_categories(i);
            let leaf: bool = feature[i] < 0;
            let (l, r): (usize, usize) = if leaf {
                (0, 0)
            } else {
                (i + 1, right[i] as usize)
            };
            if !leaf {
                (depth[l], depth[r]) = (depth[i] + 1, depth[i] + 1);
            }
            bytes.extend(tree.value()[i].to_le_bytes());
            bytes.extend(tree.n_node_samples()[i].to_le_bytes());
            bytes.extend(
                (if leaf {
                    0
                } else {
                    features.place[feature[i] as usize] as i64
                })
                .to_le_bytes(),
            );
            bytes.extend(
                (if leaf || left.is_some() {
                    0.0
                } else {
                    threshold[i]
                })
                .to_le_bytes(),
            );
            bytes.push(missing[i]);
            bytes.extend((l as u32).to_le_bytes());
            bytes.extend((r as u32).to_le_bytes());
            bytes.extend((-1.0f64).to_le_bytes()); // the gain, which is not kept
            bytes.extend(depth[i].to_le_bytes());
            bytes.extend([u8::from(leaf), 0, u8::from(left.is_some())]);
            bytes.extend((if left.is_some() { sets.len() as u32 } else { 0 }).to_le_bytes());
            if let Some(left) = left {
                let mut set: [u32; 8] = [0; 8];
                for own in left {
                    let code: u32 = codes[feature[i] as usize]
                        .get(own as usize)
                        .copied()
                        .unwrap_or(own);
                    set[code as usize / 32] |= 1 << (code % 32);
                }
                sets.push(set);
            }
        }
        const NODE: &str = "[('value', '<f8'), ('count', '<u4'), ('feature_idx', '<i8'), ('num_threshold', '<f8'), ('missing_go_to_left', '|u1'), \
                            ('left', '<u4'), ('right', '<u4'), ('gain', '<f8'), ('depth', '<u4'), ('is_leaf', '|u1'), ('bin_threshold', '|u1'), \
                            ('is_categorical', '|u1'), ('bitset_idx', '<u4')]";
        let mut state: Fields = Fields::new();
        state.insert("nodes".into(), self.array("ndarray", NODE, &[n], bytes));
        for name in ["binned_left_cat_bitsets", "raw_left_cat_bitsets"] {
            state.insert(
                name.into(),
                self.array(
                    "ndarray",
                    "'<u4'",
                    &[sets.len(), 8],
                    sets.iter().flatten().flat_map(|word| word.to_le_bytes()),
                ),
            );
        }
        object(
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            state,
        )
    }
}

/// scikit-learn's `max_features_`: how many features a node looks at.
fn tree_features(max_features: &Value, features: usize) -> usize {
    let n: f64 = features as f64;
    let count: f64 = match max_features {
        Value::String(name) if name == "sqrt" => n.sqrt(),
        Value::String(name) if name == "log2" => n.log2(),
        Value::Number(count) if count.is_u64() => number(max_features),
        Value::Number(_) => n * number(max_features),
        _ => n,
    };
    (count as usize).clamp(1, features.max(1))
}

// ---------------------------------------------------------------- preprocessing

impl File {
    /// The preprocessing before and after `fit`. It passes on those of its other columns that
    /// are in `read`. `given` are the columns of the array it gets, which it then knows by place.
    fn column_transformer(
        &mut self,
        prep: &ColumnTransformer,
        read: &[String],
        given: Option<&[String]>,
    ) -> Result<(Value, Value), ModelError> {
        let (inputs, passthrough, plain_names) = prep.layout();
        let all: &[String] = given.unwrap_or(inputs);
        let place = |name: &String| all.iter().position(|i| i == name);
        let names = |columns: &[String]| {
            list(columns.iter().map(|c| {
                if given.is_some() {
                    plain(place(c))
                } else {
                    plain(c.as_str())
                }
            }))
        };
        let (mut unfitted, mut fitted, mut columns): (Vec<Value>, Vec<Value>, Vec<Value>) =
            Default::default();
        let (mut slices, mut reads): (Fields, Fields) = Default::default();
        let mut used: Vec<&String> = Vec::new();
        let mut start: usize = 0;
        let parts: Vec<Part> = prep.parts()?;
        for part in &parts {
            // scikit-learn's adds all read the input table, side by side.
            let Some(places) = part
                .columns
                .iter()
                .map(place)
                .collect::<Option<Vec<usize>>>()
            else {
                return Err(unsupported(
                    format!("add '{}', which reads an earlier add's output", part.name),
                    "adds that read the input columns, as scikit-learn's do: chain the steps in one add (steps![a, b])",
                ));
            };
            let (before, after): (Value, Value) = self.steps(part, given.is_none())?;
            unfitted.push(tuple([plain(part.name), before, names(&part.columns)]));
            fitted.push(tuple([plain(part.name), after, names(&part.columns)]));
            columns.push(names(&part.columns));
            reads.insert(part.name.into(), list(places.into_iter().map(plain)));
            slices.insert(part.name.into(), slice(start, start + part.width));
            start += part.width;
            used.extend(&part.columns);
        }
        let rest: Vec<String> = inputs
            .iter()
            .filter(|name| {
                !used.contains(name)
                    && place(name).is_some()
                    && (!passthrough || read.contains(name))
            })
            .cloned()
            .collect();
        let kept: usize = if passthrough { rest.len() } else { 0 };
        let mode: Value = plain(if passthrough { "passthrough" } else { "drop" });
        reads.insert(
            "remainder".into(),
            list(rest.iter().filter_map(place).map(plain)),
        );
        slices.insert(
            "remainder".into(),
            if kept > 0 {
                slice(start, start + kept)
            } else {
                slice(0, 0)
            },
        );
        if !rest.is_empty() {
            let last: Value = if passthrough {
                identity(&rest, given.is_none())
            } else {
                mode.clone()
            };
            fitted.push(tuple([plain("remainder"), last, names(&rest)]));
        }
        let mut set: Fields = Fields::from_iter([
            ("transformers".into(), list(unfitted)),
            ("remainder".into(), mode.clone()),
        ]);
        for (key, value) in [
            ("sparse_threshold", json!(0.3)),
            ("n_jobs", Value::Null),
            ("transformer_weights", Value::Null),
            ("verbose", json!(false)),
            ("verbose_feature_names_out", json!(!plain_names)),
        ] {
            set.insert(key.into(), plain(value));
        }
        let mut f: Fields = Fields::new();
        f.insert("transformers_".into(), list(fitted));
        f.insert(
            "_remainder".into(),
            tuple([plain("remainder"), mode, names(&rest)]),
        );
        f.insert("_columns".into(), list(columns));
        f.insert("_transformer_to_input_indices".into(), dict("str", reads));
        f.insert("output_indices_".into(), dict("str", slices));
        f.insert("n_features_in_".into(), plain(all.len()));
        f.insert("sparse_output_".into(), plain(false));
        if given.is_none() {
            f.insert("feature_names_in_".into(), strings(inputs));
        }
        Ok(both(
            "sklearn.compose._column_transformer.ColumnTransformer",
            set,
            f,
        ))
    }

    /// The steps of one add, before and after `fit`: the step itself, or a `Pipeline` of several.
    fn steps(&mut self, part: &Part, named: bool) -> Result<(Value, Value), ModelError> {
        let (mut before, mut after): (Vec<Value>, Vec<Value>) = Default::default();
        let mut taken: IndexMap<String, usize> = IndexMap::new();
        for (i, (step, names)) in part.steps.iter().zip(&part.reads).enumerate() {
            let (path, settings, mut learned): (&str, Fields, Fields) =
                self.step(step.as_ref(), names)?;
            learned.insert("n_features_in_".into(), plain(names.len()));
            if i == 0 && named {
                learned.insert("feature_names_in_".into(), strings(names));
            }
            learned.extend(settings.clone());
            // `make_pipeline`'s names: the class in lower case, numbered when it comes twice.
            let class: String = step.kind().to_lowercase();
            let count: &mut usize = taken.entry(class.clone()).or_default();
            *count += 1;
            let name: String = if *count == 1 {
                class
            } else {
                format!("{class}-{count}")
            };
            before.push(tuple([plain(name.as_str()), estimator(path, settings)]));
            after.push(tuple([plain(name), estimator(path, learned)]));
        }
        Ok(match before.len() {
            0 => (plain("passthrough"), identity(&part.columns, named)),
            1 => (
                before.remove(0)["content"][1].take(),
                after.remove(0)["content"][1].take(),
            ),
            _ => (pipeline(list(before)), pipeline(list(after))),
        })
    }

    /// One fitted step: its scikit-learn class, its settings and what it learned from columns
    /// `names`.
    fn step(
        &mut self,
        step: &dyn Transform,
        names: &[String],
    ) -> Result<(&'static str, Fields, Fields), ModelError> {
        let s: Value = step.state()?;
        let (mut set, mut f): (Fields, Fields) = Default::default();
        let mut settings = |all: &[(&str, Value)]| {
            all.iter()
                .for_each(|(k, v)| drop(set.insert((*k).into(), python(v))))
        };
        let pair = |value: &Value| tuple(numbers(value).into_iter().map(float));
        let filled = |value: &Value| value.as_object().is_some_and(|m| !m.is_empty());
        if filled(&s["halves"]) || filled(&s["divided"]) {
            return Err(unsupported(
                step.kind(),
                "columns whose range fits in a float64: scikit-learn's scaler overflows on these",
            ));
        }
        let path: &'static str = match step.kind() {
            "StandardScaler" => {
                settings(&[
                    ("with_mean", s["with_mean"].clone()),
                    ("with_std", s["with_std"].clone()),
                    ("copy", json!(true)),
                ]);
                f.insert("mean_".into(), self.row(&by_name(&s["mean_"], names)));
                f.insert(
                    "scale_".into(),
                    if s["with_std"] == json!(true) {
                        self.row(&by_name(&s["scale_"], names))
                    } else {
                        plain(Value::Null)
                    },
                );
                "sklearn.preprocessing._data.StandardScaler"
            }
            "MinMaxScaler" => {
                settings(&[("clip", s["clip"].clone()), ("copy", json!(true))]);
                set.insert("feature_range".into(), pair(&s["range"]));
                f.insert("min_".into(), self.row(&by_name(&s["min_"], names)));
                f.insert("scale_".into(), self.row(&by_name(&s["scale_"], names)));
                "sklearn.preprocessing._data.MinMaxScaler"
            }
            "MaxAbsScaler" => {
                settings(&[("clip", json!(false)), ("copy", json!(true))]);
                f.insert("max_abs_".into(), self.row(&by_name(&s["max_abs_"], names)));
                f.insert("scale_".into(), self.row(&by_name(&s["scale_"], names)));
                "sklearn.preprocessing._data.MaxAbsScaler"
            }
            "RobustScaler" => {
                settings(&[
                    ("with_centering", s["with_centering"].clone()),
                    ("with_scaling", s["with_scaling"].clone()),
                    ("unit_variance", s["unit_variance"].clone()),
                    ("copy", json!(true)),
                ]);
                set.insert("quantile_range".into(), pair(&s["quantile_range"]));
                let (center, scale): (Vec<f64>, Vec<f64>) =
                    (by_name(&s["center_"], names), by_name(&s["scale_"], names));
                f.insert(
                    "center_".into(),
                    if s["with_centering"] == json!(true) {
                        self.row(&center)
                    } else {
                        plain(Value::Null)
                    },
                );
                f.insert(
                    "scale_".into(),
                    if s["with_scaling"] == json!(true) {
                        self.row(&scale)
                    } else {
                        plain(Value::Null)
                    },
                );
                "sklearn.preprocessing._data.RobustScaler"
            }
            "SimpleImputer" => {
                settings(&[
                    ("strategy", s["strategy"].clone()),
                    ("add_indicator", s["add_indicator"].clone()),
                    ("keep_empty_features", s["keep_empty_features"].clone()),
                    ("copy", json!(true)),
                ]);
                let missing: Value = if s["missing_values"].is_null() {
                    float(f64::NAN)
                } else {
                    fill(&s["missing_values"])?
                };
                set.insert("missing_values".into(), missing.clone());
                set.insert(
                    "fill_value".into(),
                    if s["fill_value"].is_null() {
                        plain(Value::Null)
                    } else {
                        fill(&s["fill_value"])?
                    },
                );
                self.imputer(&mut f, &s, names, missing)?;
                "sklearn.impute._base.SimpleImputer"
            }
            kind @ ("OneHotEncoder" | "OrdinalEncoder") => {
                let hot: bool = kind == "OneHotEncoder";
                settings(&[
                    ("handle_unknown", s["handle_unknown"].clone()),
                    ("min_frequency", s["rare"]["min_frequency"].clone()),
                    ("max_categories", s["rare"]["max_categories"].clone()),
                ]);
                set.insert("dtype".into(), node("numpy.float64", "TypeNode"));
                self.encoder(&mut set, &mut f, &s, names, hot)?;
                match hot {
                    true => "sklearn.preprocessing._encoders.OneHotEncoder",
                    false => "sklearn.preprocessing._encoders.OrdinalEncoder",
                }
            }
            "KBinsDiscretizer" => {
                settings(
                    &[
                        "n_bins",
                        "strategy",
                        "quantile_method",
                        "subsample",
                        "random_state",
                    ]
                    .map(|k| (k, s[k].clone())),
                );
                set.insert("dtype".into(), plain(Value::Null));
                // Dense, as a OneHotEncoder's columns are here.
                let hot: bool = s["encode"] != json!("ordinal");
                set.insert(
                    "encode".into(),
                    plain(if hot { "onehot-dense" } else { "ordinal" }),
                );
                let bins: Vec<i64> = names
                    .iter()
                    .map(|n| s["n_bins_"][n].as_i64().unwrap_or(0))
                    .collect();
                let edges = names.iter().map(|n| {
                    // JSON has no infinity: the open ends of a constant column's one bin.
                    let mut edges: Vec<f64> = numbers(&s["bin_edges_"][n]);
                    let last: usize = edges.len().saturating_sub(1);
                    edges
                        .iter_mut()
                        .enumerate()
                        .filter(|(_, e)| e.is_nan())
                        .for_each(|(i, e)| {
                            *e = if i == last {
                                f64::INFINITY
                            } else {
                                f64::NEG_INFINITY
                            }
                        });
                    self.row(&edges)
                });
                f.insert("bin_edges_".into(), objects(edges.collect()));
                f.insert("n_bins_".into(), self.integers(&bins));
                if hot {
                    f.insert("_encoder".into(), self.bins_encoder(&bins));
                }
                "sklearn.preprocessing._discretization.KBinsDiscretizer"
            }
            "QuantileTransformer" => {
                settings(
                    &[
                        "n_quantiles",
                        "output_distribution",
                        "subsample",
                        "random_state",
                    ]
                    .map(|k| (k, s[k].clone())),
                );
                settings(&[
                    ("ignore_implicit_zeros", json!(false)),
                    ("copy", json!(true)),
                ]);
                let references: Vec<f64> = numbers(&s["references_"]);
                // One column per feature; one that had no number is NaN.
                let columns: Vec<Vec<f64>> =
                    names.iter().map(|n| numbers(&s["quantiles_"][n])).collect();
                let rows = (0..references.len()).flat_map(|i| {
                    columns
                        .iter()
                        .map(move |c| c.get(i).copied().unwrap_or(f64::NAN))
                });
                let table: Vec<f64> = rows.collect();
                f.insert(
                    "quantiles_".into(),
                    self.floats(&table, &[references.len(), names.len()]),
                );
                f.insert("references_".into(), self.row(&references));
                f.insert("n_quantiles_".into(), python(&s["n_quantiles_"]));
                "sklearn.preprocessing._data.QuantileTransformer"
            }
            "PCA" => {
                let power: Value = if s["iterated_power"].is_null() {
                    json!("auto")
                } else {
                    s["iterated_power"].clone()
                };
                settings(&[
                    ("n_components", s["n_components"].clone()),
                    ("whiten", s["whiten"].clone()),
                    ("copy", json!(true)),
                    ("svd_solver", s["svd_solver"].clone()),
                    ("tol", json!(0.0)),
                    ("iterated_power", power),
                    ("n_oversamples", s["n_oversamples"].clone()),
                    ("power_iteration_normalizer", json!("auto")),
                    ("random_state", s["random_state"].clone()),
                ]);
                let variance: Vec<f64> = numbers(&s["explained_variance_"]);
                // Whitened, scikit-learn divides a direction of no variance by 2e-16: weights of
                // 0 keep it 0, as here.
                let flat = |k: usize| s["whiten"] == json!(true) && variance[k] == 0.0;
                let rows: Vec<Vec<f64>> = s["components_"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(numbers)
                    .collect();
                let table: Vec<f64> = rows
                    .iter()
                    .enumerate()
                    .flat_map(|(k, row)| row.iter().map(move |w| if flat(k) { 0.0 } else { *w }))
                    .collect();
                f.insert(
                    "components_".into(),
                    self.floats(&table, &[rows.len(), names.len()]),
                );
                for key in [
                    "mean_",
                    "explained_variance_",
                    "explained_variance_ratio_",
                    "singular_values_",
                ] {
                    f.insert(key.into(), self.row(&numbers(&s[key])));
                }
                f.insert(
                    "noise_variance_".into(),
                    self.scalar(number(&s["noise_variance_"])),
                );
                f.insert("n_components_".into(), python(&s["n_components_"]));
                f.insert("n_samples_".into(), python(&s["n_samples_"]));
                f.insert("_fit_svd_solver".into(), python(&s["solver"]));
                "sklearn.decomposition._pca.PCA"
            }
            "TargetEncoder" => {
                self.target_encoder(&mut set, &mut f, &s, names)?;
                "sklearn.preprocessing._target_encoder.TargetEncoder"
            }
            // scikit-learn has no count encoder. Its TargetEncoder looks a number up per category
            // and gives an unknown one the "target mean": the counts and 0 here.
            "CountEncoder" => {
                crate::error::warn(
                    "save_skops writes a CountEncoder as a scikit-learn TargetEncoder that holds the counts. The file predicts the same; a new fit in Python would learn target means",
                );
                let (mut known, mut counts): (Fields, Fields) = Default::default();
                for name in names {
                    let pairs: Vec<(String, f64)> =
                        serde_json::from_value(s["counts_"][name].clone())?;
                    // A missing value stays missing.
                    known.insert(
                        name.clone(),
                        pairs
                            .iter()
                            .map(|(category, _)| json!(category))
                            .chain([Value::Null])
                            .collect(),
                    );
                    counts.insert(
                        name.clone(),
                        json!([pairs
                            .iter()
                            .map(|(_, count)| json!(count))
                            .chain([Value::Null])
                            .collect::<Vec<Value>>()]),
                    );
                }
                let as_target: Value = json!({"feature_names_in_": names, "target_type": "continuous", "target_type_": "continuous", "cv": 5, "shuffle": true,
                    "categories_": known, "encodings_": counts, "target_mean_": [0.0]});
                self.target_encoder(&mut set, &mut f, &as_target, names)?;
                "sklearn.preprocessing._target_encoder.TargetEncoder"
            }
            other => {
                return Err(unsupported(
                    other,
                    "steps among StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, SimpleImputer, OneHotEncoder, OrdinalEncoder, \
                     TargetEncoder, CountEncoder, KBinsDiscretizer, QuantileTransformer and PCA",
                ));
            }
        };
        Ok((path, set, f))
    }

    /// The encoder scikit-learn's `KBinsDiscretizer` keeps, which turns bin numbers into 0 / 1.
    fn bins_encoder(&mut self, bins: &[i64]) -> Value {
        let mut f: Fields = Fields::new();
        for (key, value) in [
            ("sparse_output", json!(false)),
            ("handle_unknown", json!("error")),
            ("drop", Value::Null),
            ("min_frequency", Value::Null),
            ("max_categories", Value::Null),
            ("feature_name_combiner", json!("concat")),
            ("_infrequent_enabled", json!(false)),
            ("n_features_in_", json!(bins.len())),
            ("_drop_idx_after_grouping", Value::Null),
            ("drop_idx_", Value::Null),
        ] {
            f.insert(key.into(), plain(value));
        }
        let given: Vec<Value> = bins
            .iter()
            .map(|n| self.integers(&(0..*n).collect::<Vec<i64>>()))
            .collect();
        let known: Vec<Value> = bins
            .iter()
            .map(|n| self.row(&(0..*n).map(|k| k as f64).collect::<Vec<f64>>()))
            .collect();
        f.insert("categories".into(), list(given));
        f.insert("categories_".into(), list(known));
        f.insert(
            "_n_features_outs".into(),
            list(bins.iter().map(|n| plain(*n))),
        );
        let mut dtype: Value = node("numpy.dtype", "DTypeNode");
        dtype["content"] = self.row(&[]);
        f.insert("dtype".into(), dtype);
        estimator("sklearn.preprocessing._encoders.OneHotEncoder", f)
    }

    fn target_encoder(
        &mut self,
        set: &mut Fields,
        f: &mut Fields,
        s: &Value,
        names: &[String],
    ) -> Result<(), ModelError> {
        let encoded: Vec<String> = texts(&s["feature_names_in_"]);
        if names.iter().any(|name| !encoded.contains(name)) {
            return Err(unsupported(
                "a TargetEncoder that leaves columns of its add alone",
                "an add of the encoded columns only: scikit-learn's encodes them all",
            ));
        }
        let kind: &str = s["target_type_"].as_str().unwrap_or_default();
        // scikit-learn 1.9 warns in `fit` about any other value; it shuffles by default, and only a
        // new fit draws folds.
        let shuffle: Value = if s["shuffle"] == json!(true) {
            json!("deprecated")
        } else {
            json!(false)
        };
        for (key, value) in [
            ("categories", json!("auto")),
            ("target_type", s["target_type"].clone()),
            ("cv", s["cv"].clone()),
            ("shuffle", shuffle),
            ("random_state", json!("deprecated")),
        ] {
            set.insert(key.into(), plain(value));
        }
        set.insert(
            "smooth".into(),
            if s["smooth"].is_null() {
                plain("auto")
            } else {
                float(number(&s["smooth"]))
            },
        );
        let (mut categories, mut encodings): (Vec<Value>, Vec<Value>) = Default::default();
        for name in names {
            let known: Vec<String> = texts(&s["categories_"][name]);
            let missing: bool = s["categories_"][name]
                .as_array()
                .is_some_and(|all| all.iter().any(Value::is_null));
            let kind: Kind = Kind::of_categories(&known);
            // rusmlai sorts them as text, scikit-learn numbers as numbers (it looks them up by
            // bisection); a missing value is last in both.
            let mut order: Vec<usize> = (0..known.len()).collect();
            if matches!(kind, Kind::Integer | Kind::Float) {
                order.sort_by(|a, b| {
                    known[*a]
                        .parse::<f64>()
                        .unwrap_or(f64::NAN)
                        .total_cmp(&known[*b].parse().unwrap_or(f64::NAN))
                });
            }
            let sorted: Vec<String> = order.iter().map(|i| known[*i].clone()).collect();
            categories.push(self.labels(&sorted, kind, missing));
            order.extend(missing.then_some(known.len()));
            for class in s["encodings_"][name].as_array().into_iter().flatten() {
                let values: Vec<f64> = numbers(class);
                encodings.push(self.row(&order.iter().map(|i| values[*i]).collect::<Vec<f64>>()));
            }
        }
        f.insert("categories_".into(), list(categories));
        f.insert("encodings_".into(), list(encodings));
        f.insert("_infrequent_enabled".into(), plain(false));
        f.insert("target_type_".into(), plain(kind));
        let classes: Vec<String> = texts(&s["classes_"]);
        let means: Vec<f64> = numbers(&s["target_mean_"]);
        f.insert(
            "classes_".into(),
            if classes.is_empty() {
                plain(Value::Null)
            } else {
                self.labels(&classes, Kind::of_categories(&classes), false)
            },
        );
        f.insert(
            "target_mean_".into(),
            match means[..] {
                [mean] => self.scalar(mean),
                _ => self.row(&means),
            },
        );
        Ok(())
    }

    fn imputer(
        &mut self,
        f: &mut Fields,
        s: &Value,
        names: &[String],
        missing: Value,
    ) -> Result<(), ModelError> {
        // A column with no value to learn from is dropped: scikit-learn's statistic is NaN.
        let fills: Vec<Value> = names
            .iter()
            .map(|n| s["statistics_"].get(n).map_or(Ok(float(f64::NAN)), fill))
            .collect::<Result<_, _>>()?;
        let values: Option<Vec<f64>> = names
            .iter()
            .map(|n| match s["statistics_"].get(n) {
                None => Some(f64::NAN),
                Some(v) => v.get("Float").or(v.get("Int"))?.as_f64(),
            })
            .collect();
        let empty: Value = match &values {
            Some(values) => {
                f.insert("statistics_".into(), self.row(values));
                self.row(&[])
            }
            None => {
                f.insert("statistics_".into(), objects(fills));
                objects(Vec::new())
            }
        };
        for name in ["_fit_dtype", "_fill_dtype"] {
            let mut dtype: Value = node("numpy.dtype", "DTypeNode");
            dtype["content"] = empty.clone();
            f.insert(name.into(), dtype);
        }
        let marked: Vec<String> = texts(&s["indicator_features_"]);
        let indicator: Value = match s["add_indicator"] == json!(true) {
            false => plain(Value::Null),
            true => {
                let places: Vec<i64> = (0..names.len())
                    .filter(|i| marked.contains(&names[*i]))
                    .map(|i| i as i64)
                    .collect();
                let mut own: Fields = Fields::new();
                own.insert("missing_values".into(), missing);
                own.insert("features_".into(), self.integers(&places));
                for (key, value) in [
                    ("features", json!("missing-only")),
                    ("sparse", json!("auto")),
                    ("error_on_new", json!(false)),
                    ("_precomputed", json!(true)),
                    ("n_features_in_", json!(names.len())),
                    ("_n_features", json!(names.len())),
                ] {
                    own.insert(key.into(), plain(value));
                }
                estimator("sklearn.impute._base.MissingIndicator", own)
            }
        };
        f.insert("indicator_".into(), indicator);
        Ok(())
    }

    fn encoder(
        &mut self,
        set: &mut Fields,
        f: &mut Fields,
        s: &Value,
        names: &[String],
        hot: bool,
    ) -> Result<(), ModelError> {
        if names.iter().any(|n| {
            s["infrequent_categories_"][n]
                .as_array()
                .is_some_and(|rare| !rare.is_empty())
        }) {
            return Err(unsupported(
                "an encoder that groups rare categories",
                "min_frequency and max_categories that group no category",
            ));
        }
        let known: Vec<Vec<String>> = names.iter().map(|n| texts(&s["categories_"][n])).collect();
        let kinds: Vec<Kind> = known.iter().map(|k| Kind::of_categories(k)).collect();
        let ascending =
            |k: &Vec<String>| k.is_sorted_by_key(|n| n.parse::<f64>().unwrap_or(f64::NAN));
        if known
            .iter()
            .zip(&kinds)
            .any(|(k, kind)| matches!(kind, Kind::Integer | Kind::Float) && !ascending(k))
        {
            return Err(unsupported(
                "an encoder whose number categories are not in ascending order",
                "sorted numbers, as scikit-learn takes them",
            ));
        }
        let given: bool = s["order"].as_array().is_some_and(|order| !order.is_empty());
        // OrdinalEncoder keeps a missing value or gives it a code of its own; scikit-learn finds
        // it as one more category. To OneHotEncoder it is unknown.
        let lists: Vec<Value> = known
            .iter()
            .zip(&kinds)
            .map(|(k, kind)| self.labels(k, *kind, !hot))
            .collect();
        set.insert(
            "categories".into(),
            if given {
                list(lists.clone())
            } else {
                plain("auto")
            },
        );
        f.insert("_infrequent_enabled".into(), plain(false));
        f.insert("categories_".into(), list(lists));
        if !hot {
            let places: Fields = known
                .iter()
                .enumerate()
                .map(|(i, k)| (i.to_string(), plain(k.len())))
                .collect();
            f.insert("_missing_indices".into(), dict("int", places));
            // scikit-learn takes a whole number for the code of an unknown value.
            let code = |v: f64| {
                if v.fract() == 0.0 && v.abs() < 1e15 {
                    plain(v as i64)
                } else {
                    float(v)
                }
            };
            set.insert(
                "unknown_value".into(),
                if s["unknown_value"].is_null() {
                    plain(Value::Null)
                } else {
                    code(number(&s["unknown_value"]))
                },
            );
            set.insert(
                "encoded_missing_value".into(),
                code(number(&s["encoded_missing_value"])),
            );
            return Ok(());
        }
        let drop: &str = s["drop"].as_str().unwrap_or_default();
        set.insert(
            "drop".into(),
            if drop.is_empty() {
                plain(Value::Null)
            } else {
                plain(drop)
            },
        );
        set.insert("sparse_output".into(), plain(false));
        set.insert("feature_name_combiner".into(), plain("concat"));
        let dropped: Vec<Value> = names.iter().map(|n| s["drop_idx_"][n].clone()).collect();
        let places: Value = match dropped.iter().all(Value::is_null) {
            true => plain(Value::Null),
            false => objects(dropped.iter().map(python).collect()),
        };
        f.insert("drop_idx_".into(), places.clone());
        f.insert("_drop_idx_after_grouping".into(), places);
        f.insert(
            "_n_features_outs".into(),
            list(
                known
                    .iter()
                    .zip(&dropped)
                    .map(|(k, d)| plain(k.len() - usize::from(!d.is_null()))),
            ),
        );
        Ok(())
    }
}

/// A slice of the output columns.
fn slice(start: usize, stop: usize) -> Value {
    let mut out: Value = node("slice", "SliceNode");
    out["content"] = json!({"start": start, "stop": stop, "step": null});
    out
}

/// What scikit-learn puts for `"passthrough"`: a function transformer without a function.
fn identity(names: &[String], named: bool) -> Value {
    let mut f: Fields = Fields::new();
    for (key, value) in [
        ("func", Value::Null),
        ("inverse_func", Value::Null),
        ("validate", json!(false)),
        ("accept_sparse", json!(true)),
        ("check_inverse", json!(false)),
        ("feature_names_out", json!("one-to-one")),
        ("kw_args", Value::Null),
        ("inv_kw_args", Value::Null),
        ("n_features_in_", json!(names.len())),
    ] {
        f.insert(key.into(), plain(value));
    }
    if named {
        f.insert("feature_names_in_".into(), strings(names));
    }
    f.insert(
        "_sklearn_output_config".into(),
        python(&json!({"transform": "default"})),
    );
    estimator(
        "sklearn.preprocessing._function_transformer.FunctionTransformer",
        f,
    )
}

/// A fill value of an imputer, from the text its state keeps it in.
fn fill(value: &Value) -> Result<Value, ModelError> {
    if let Some(v) = ["Float", "Int", "Text", "Bool"]
        .iter()
        .find_map(|kind| value.get(kind))
    {
        return Ok(plain(v.clone()));
    }
    Ok(match value.as_str() {
        Some("Nan" | "Null") => float(f64::NAN),
        Some("Inf") => float(f64::INFINITY),
        Some("NegInf") => float(f64::NEG_INFINITY),
        _ => {
            return Err(unsupported(
                "a SimpleImputer that fills with a date or a time",
                "fill values that are numbers, text or booleans",
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, process::Command};

    use polars::prelude::*;
    use serde_json::json;

    use crate::{
        dataset::Dataset,
        models::{
            AdaBoostClassifier, BaggingClassifier, BaggingRegressor, CatBoostClassifier,
            CatBoostRegressor, CategoricalNB, DecisionTreeClassifier, DecisionTreeRegressor,
            Distribution, DummyRegressor, ElasticNet, ExtraTreesClassifier, ExtraTreesRegressor,
            GaussianNB, GridSearchCV, HistGradientBoostingClassifier,
            HistGradientBoostingRegressor, LGBMClassifier, LGBMRanker, LGBMRegressor, Lasso,
            LinearRegression, LogisticRegression, LogisticRegressionCV, Model,
            RandomForestClassifier, RandomForestRegressor, RandomizedSearchCV, Ridge, RidgeCV,
            RidgeClassifier, StackingClassifier, StackingRegressor, XGBClassifier, XGBRanker,
            XGBRegressor,
        },
        pipeline::Pipeline,
        preprocess::{
            ColumnTransformer, CountEncoder, KBinsDiscretizer, MaxAbsScaler, MinMaxScaler,
            OneHotEncoder, OrdinalEncoder, PCA, QuantileTransformer, RandomOverSampler,
            RobustScaler, SimpleImputer, StandardScaler, TargetEncoder,
        },
        steps,
    };

    /// 304 rows: numbers (`gap` with missing values), text, whole-number and boolean codes, a
    /// constant, a number target and classes of three types. The last four, which no model
    /// trains on, have a text and a code the others don't.
    fn data() -> Dataset {
        let i = || 0..304usize;
        let a: Vec<f64> = i().map(|i| (i * 37 % 101) as f64).collect();
        let b: Vec<f64> = i().map(|i| (i * 53 % 17) as f64 / 4.0).collect();
        let gap: Vec<Option<f64>> = i()
            .map(|i| (i % 11 != 0).then_some((i * 29 % 23) as f64 / 4.0))
            .collect();
        let text: Vec<&str> = i()
            .map(|i| {
                if i < 300 {
                    ["red", "gr\u{fc}n", "blue"][i * i % 3]
                } else {
                    "violet"
                }
            })
            .collect();
        let holes: Vec<Option<&str>> = i()
            .map(|i| (i % 7 != 0).then_some(["low", "mid", "top"][i * 5 % 3]))
            .collect();
        let code: Vec<i64> = i()
            .map(|i| if i < 300 { [30, 4, 100][i * 7 % 3] } else { 7 })
            .collect();
        let flag: Vec<bool> = i().map(|i| i * i % 5 < 2).collect();
        let y: Vec<f64> = i()
            .map(|i| a[i] * 0.2 + b[i] * 1.5 - code[i] as f64 / 40.0 + ((i * 7) as f64).sin())
            .collect();
        let pos: Vec<f64> = y.iter().map(|v| v.abs() + 0.5).collect();
        let class: Vec<&str> = y
            .iter()
            .map(|v| ["ann", "bob", "cy"][(*v as i64).clamp(0, 20) as usize / 7])
            .collect();
        let hit: Vec<i64> = y.iter().map(|v| i64::from(*v > 12.0)).collect();
        let yes: Vec<bool> = hit.iter().map(|h| *h == 1).collect();
        Dataset::new(
            df!("a" => a, "b" => b, "gap" => gap, "text" => text, "holes" => holes, "code" => code, "flag" => flag, "one" => vec![1.0; 304],
                "who" => i().map(|i| format!("row {i}")).collect::<Vec<String>>(), "size" => i().map(|i| ["10", "9", "100", "7"][i * i % 7 % 4]).collect::<Vec<&str>>(),
                "y" => y, "pos" => pos, "class" => class, "hit" => hit, "yes" => yes)
            .unwrap(),
            "",
        )
    }

    /// Loads every file, with warnings as errors: the predictions and importances are the ones
    /// next to it, it prints and clones, and its attributes are, name by name and type by type,
    /// those scikit-learn itself sets when it fits a clone on the same rows.
    const CHECK: &str = r#"
import glob, json, os, sys, warnings
import numpy as np, pandas as pd, skops.io as sio
from sklearn.base import BaseEstimator, clone
d, bad = sys.argv[1], []
os.chdir(d)  # CatBoost's `fit` writes a folder where it runs
# What rusmlai does not keep, or keeps in other words.
LEFT = {"var_", "n_samples_seen_", "data_min_", "data_max_", "data_range_", "_n_samples", "_n_samples_bootstrap", "_sample_weight",
        "_estimator_type", "_le", "_class_map", "_class_weight", "_other_params", "_checked_cv_orig", "refit_time_", "best_score", "_best_score", "_best_iteration", "evals_result_", "scores_", "coefs_paths_", "l1_ratio_", "l1_ratios_", "n_iter_", "_seeds", "_max_samples", "_random_seed", "_feature_subsample_rng", "random_state", "oob_prediction_", "n_bins_non_missing_"}
BOOSTERS = ["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor", "xgboost.sklearn.XGBClassifier", "xgboost.sklearn.XGBRanker",
            "catboost.core.CatBoostRegressor", "catboost.core.CatBoostClassifier",
            "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMRegressor", "lightgbm.sklearn.LGBMClassifier", "lightgbm.sklearn.LGBMRanker"]
SCORERS = ["sklearn.metrics._scorer._Scorer", "sklearn.metrics._scorer._PassthroughScorer", "sklearn.metrics._ranking.roc_auc_score",
           "sklearn.metrics._classification.f1_score", "sklearn.metrics._classification.log_loss", "sklearn.metrics._classification.accuracy_score",
           "sklearn.metrics._regression.r2_score", "sklearn.metrics._regression.root_mean_squared_error", "sklearn.metrics._regression.mean_absolute_error"]
def same(ours, theirs, at, out):
    if isinstance(theirs, BaseEstimator):
        if type(ours) is not type(theirs): out.append(f"{at}: {type(ours).__name__}, not {type(theirs).__name__}"); return
        a, b = vars(ours), vars(theirs)
        gone, more = set(b) - set(a) - LEFT, set(a) - set(b)
        if type(theirs).__name__ == "DummyRegressor": gone -= {"feature_names_in_", "n_features_in_"}  # rusmlai's reads no feature
        if gone or more: out.append(f"{at}: without {sorted(gone)}, with {sorted(more)}")
        for k in set(a) & set(b) - LEFT: same(a[k], b[k], f"{at}.{k}", out)
    elif isinstance(theirs, (list, tuple)) and not isinstance(theirs, str):
        if type(ours) is not type(theirs): out.append(f"{at}: {type(ours).__name__}, not {type(theirs).__name__}")
        elif at.endswith(("estimators_", "_predictors", "bin_thresholds_")): same(ours[0], theirs[0], at + "[0]", out) if len(theirs) else None
        elif len(ours) != len(theirs): out.append(f"{at}: {len(ours)} items, not {len(theirs)}")
        else: [same(x, y, f"{at}[{i}]", out) for i, (x, y) in enumerate(zip(ours, theirs))]
    elif isinstance(theirs, dict):
        if set(ours) != set(theirs): out.append(f"{at}: keys {sorted(ours)}, not {sorted(theirs)}")
        else: [same(ours[k], theirs[k], f"{at}[{k}]", out) for k in theirs]
    elif isinstance(theirs, np.ndarray):
        if not isinstance(ours, np.ndarray) or (ours.dtype.kind.replace("U", "O"), ours.ndim) != (theirs.dtype.kind.replace("U", "O"), theirs.ndim):
            out.append(f"{at}: {getattr(ours, 'dtype', type(ours))} {getattr(ours, 'shape', '')}, not {theirs.dtype} {theirs.shape}")
    elif isinstance(theirs, (int, float, np.number)) and not isinstance(theirs, bool):
        if not isinstance(ours, (int, float, np.number)): out.append(f"{at}: {ours!r}, not {theirs!r}")
    elif type(ours) is not type(theirs) or (isinstance(theirs, (str, bool, slice)) and ours != theirs): out.append(f"{at}: {ours!r}, not {theirs!r}")
for path in sorted(glob.glob(os.path.join(d, "*.skops"))):
    name = os.path.basename(path)[:-6]
    t = pd.read_csv(path[:-6] + ".csv")
    note = json.load(open(path[:-6] + ".json"))
    want, y, X = t[[c for c in t if c.startswith("__want_")]], t["__y"], t[note["columns"]]
    out, ranks = [], "rank" in name
    # A ranker's queries go to `fit`.
    if ranks: X = X.drop(columns="code")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sio.load(path, trusted=["sklearn.tree._tree.Tree", "numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                                    "functools.partial", "sklearn.utils.validation.check_array", "sklearn.utils._bunch.Bunch", *BOOSTERS, *SCORERS])
        repr(m)
        # Its own scorer, on rows it learned from.
        if hasattr(m, "best_estimator_") and not ranks: m.score(X, y)
        # A model alone wants the columns it names; a Pipeline takes what it needs.
        if hasattr(m, "feature_names_in_") and not hasattr(m, "steps"): X = X[list(m.feature_names_in_)]
        got = m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X)
        got = np.asarray(got).reshape(len(t), -1)
        if got.dtype.kind in "fiub" and not want.dtypes.eq(object).any() and want.iloc[:, 0].dtype.kind in "fiub":
            gap = np.abs(got.astype(float) - want.to_numpy(float)).max() / max(1.0, np.abs(want.to_numpy(float)).max())
            # XGBoost adds float32 numbers.
            if not gap < (1e-6 if "xgb" in name else 1e-9): out.append(f"gap {gap}")
        else:
            gap = float((got.astype(str) != want.to_numpy().astype(str)).mean())
            if gap: out.append(f"{gap:.0%} other labels")
        if hasattr(m, "predict_proba") and list(map(str, m.classes_)) != note["classes"]: out.append(f"classes {m.classes_}")
        if hasattr(m, "predict_proba") and m.predict(X).dtype.kind.replace("U", "O") != y.to_numpy().dtype.kind: out.append("another label type")
        if note["importances"] is not None:
            shares = m.feature_importances_ if hasattr(m, "feature_importances_") else np.mean([e.feature_importances_ for e in m.estimators_], axis=0)
            if not np.allclose(shares, note["importances"], atol=1e-9): out.append(f"importances {shares}, not {note['importances']}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # scikit-learn itself can't learn from an identifier's text.
        rows, more = t[:300], {}
        if ranks:
            rows = rows.sort_values("code", kind="stable")
            more = {"qid": rows["code"]} if "xgb" in name else {"group": rows.groupby("code").size()}
            more = {("model__" if hasattr(m, "steps") else "") + key: value for key, value in more.items()}
        # scikit-learn can't clone a CatBoost model with a list or a dict among its settings.
        new = (lambda m: type(m)(**m.get_params())) if name.startswith("cat") else clone
        own = m if "who" in X or name == "grid-rank" else new(m).fit(rows[X.columns], rows["__y"], **more)
        same(m, own, type(m).__name__, out)
        # An OrdinalEncoder here knows the missing value even where `fit` saw none.
        if name == "pipe-scalers": out = [o for o in out if not any(w in o for w in ("_missing_indices", "categories_[1]", "[3][1].statistics_"))]
        # The same for a CountEncoder and for boosting's own encoder, which does not know whether
        # `fit` saw one; an array of numbers and text has objects for numbers.
        if name in ("pipe-counts", "hgb-text", "hgb-text-2", "pipe-hgb-text", "bag-hgb-text", "bag-pipe", "stack-pipes", "bag-pipe-xgb", "bag-stack-pipes", "grid-bag-pipe"):
            out = [o for o in out if not any(w in o for w in ("_missing_indices", ".categories_["))]
        # A constant column goes no further than the preprocessing that passes it through.
        if name == "pipe-stack": out = [o for o in out if not any(w in o for w in ("remainder", ".transformers_[1][2]"))]
        if hasattr(m, "steps") and list(m[:-1].get_feature_names_out()) != list(own[:-1].get_feature_names_out()): out.append("other output names")
    print(f"{name}: {gap:.1e} {'; '.join(out)}")
    bad += [name] if out else []
sys.exit(1 if bad else 0)
"#;

    struct Files(PathBuf);

    impl Files {
        /// Saves the model, the rows with its answers, and what else Python compares.
        fn add(
            &self,
            name: &str,
            model: &impl Model,
            rows: &Dataset,
            columns: &[&str],
            target: &str,
            importances: Option<&[f64]>,
        ) {
            let path = self.0.join(format!("{name}.skops"));
            model
                .try_save_skops(&path)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let x: Dataset = rows.select(columns);
            let mut frame: DataFrame = x.dataframe().clone();
            frame
                .with_column(
                    rows.dataframe()
                        .column(target)
                        .unwrap()
                        .clone()
                        .with_name("__y".into()),
                )
                .unwrap();
            let answers: Dataset = (model.try_predict_method(&x, "predict_proba"))
                .or_else(|_| model.try_predict_method(&x, "predict"))
                .unwrap();
            for (k, column) in answers.dataframe().columns().iter().enumerate() {
                frame
                    .with_column(column.clone().with_name(format!("__want_{k}").into()))
                    .unwrap();
            }
            CsvWriter::new(std::fs::File::create(path.with_extension("csv")).unwrap())
                .finish(&mut frame)
                .unwrap();
            let classes: Vec<String> = match answers.columns() {
                names if names.len() > 1 => names
                    .iter()
                    .map(|n| match n.as_str() {
                        "true" => "True".into(),
                        "false" => "False".into(),
                        n => n.into(),
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let note = json!({"columns": columns, "classes": classes, "importances": importances});
            std::fs::write(path.with_extension("json"), note.to_string()).unwrap();
        }

        /// Trains `model` on the first 300 rows and saves it with its answers.
        fn fit(
            &self,
            name: &str,
            mut model: impl Model,
            rows: &Dataset,
            columns: &[&str],
            target: &str,
        ) {
            model
                .try_train(
                    &rows.select(&[columns, &[target]].concat()).iloc(0..300),
                    target,
                )
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            self.add(name, &model, rows, columns, target, None);
        }

        /// A folder of its own for the test `name`, or `None` without Python and `libraries`.
        fn new(name: &str, libraries: &str) -> Option<Self> {
            let has = Command::new("python3")
                .args(["-c", &format!("import {libraries}")])
                .output()
                .is_ok_and(|o| o.status.success());
            if !has {
                eprintln!("skipped: python3 with {libraries} is not installed");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("rusmlai-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Some(Self(dir))
        }

        /// Runs `CHECK` on the files, and deletes them when it finds nothing.
        fn check(self) {
            let out = Command::new("python3")
                .args(["-c", CHECK, self.0.to_str().unwrap()])
                .output()
                .unwrap();
            let report: String = String::from_utf8_lossy(&out.stdout).to_string()
                + &String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "{report} (files kept in {})",
                self.0.display()
            );
            std::fs::remove_dir_all(&self.0).unwrap();
            eprintln!("{report}");
        }
    }

    /// XGBoost and LightGBM: alone, and where a constant column reaches them, so that their trees
    /// count other columns than the ones they learned from.
    #[test]
    fn python_loads_the_boosters() {
        let Some(files) = Files::new(
            "skops-boosters",
            "skops, sklearn, pandas, xgboost, lightgbm",
        ) else {
            return;
        };
        let ds: Dataset = data();
        const GAPS: &[&str] = &["a", "gap", "b"];
        const ALL: &[&str] = &["one", "a", "b", "gap", "text", "code"];
        let prep = || {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["one", "gap", "a"],
                    steps![SimpleImputer::new(), StandardScaler::new()],
                )
                .add(
                    "cat",
                    &["text", "code"],
                    steps![OneHotEncoder::new().handle_unknown("ignore")],
                )
                .remainder("passthrough")
        };
        let (xr, xc) = (
            || XGBRegressor::new().n_estimators(6).max_depth(3),
            || XGBClassifier::new().n_estimators(5).max_depth(3),
        );
        let (lr, lc) = (
            || LGBMRegressor::new().n_estimators(6),
            || LGBMClassifier::new().n_estimators(5),
        );
        // Whole numbers of a class for XGBoost, any labels for LightGBM.
        let three: Vec<i64> = ds
            .to_list("a")
            .iter()
            .zip(ds.to_list("b"))
            .map(|(a, b)| (*a as i64 + b as i64) % 3)
            .collect();
        let mut frame: DataFrame = ds.dataframe().clone();
        frame
            .with_column(Column::new("three".into(), three))
            .unwrap();
        let ds: Dataset = Dataset::new(frame, "");

        files.fit("xgb", xr(), &ds, GAPS, "y");
        files.fit(
            "xgb-poisson",
            xr().objective("count:poisson"),
            &ds,
            GAPS,
            "pos",
        );
        files.fit(
            "xgb-quantile",
            xr().objective("reg:quantileerror").quantile_alpha(0.7),
            &ds,
            GAPS,
            "pos",
        );
        files.fit(
            "xgb-signs",
            xr().monotone_constraints(&[("b", 1)])
                .interaction_constraints(vec![vec!["a", "b"], vec!["gap"]]),
            &ds,
            GAPS,
            "y",
        );
        files.fit("xgb-dart", xr().rate_drop(0.4), &ds, GAPS, "y");
        files.fit("xgb-2", xc(), &ds, GAPS, "hit");
        files.fit("xgb-3", xc(), &ds, GAPS, "three");
        files.fit("lgbm", lr(), &ds, GAPS, "y");
        files.fit("lgbm-gamma", lr().objective("gamma"), &ds, GAPS, "pos");
        files.fit(
            "lgbm-signs",
            lr().monotone_constraints(&[("b", 1)])
                .interaction_constraints(vec![vec!["a", "b"], vec!["gap"]]),
            &ds,
            GAPS,
            "y",
        );
        files.fit(
            "lgbm-rf",
            lr().boosting_type("rf").subsample(0.6).subsample_freq(1),
            &ds,
            GAPS,
            "y",
        );
        files.fit("lgbm-2", lc(), &ds, GAPS, "yes");
        files.fit(
            "lgbm-3",
            lc().class_weight([("ann", 1.0), ("bob", 2.0), ("cy", 1.5)]),
            &ds,
            GAPS,
            "class",
        );

        // Rankers: `code` names the query, and Python's `fit` takes it beside the table.
        const RANKED: &[&str] = &["a", "gap", "b", "code"];
        let (xq, lq) = (
            || XGBRanker::new("code").n_estimators(5).max_depth(3),
            || LGBMRanker::new("code").n_estimators(5),
        );
        let numbers = || {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["gap", "a"],
                    steps![SimpleImputer::new(), StandardScaler::new()],
                )
                .remainder("passthrough")
        };
        files.fit("xgb-rank", xq(), &ds, RANKED, "three");
        files.fit(
            "xgb-rank-pairs",
            xq().objective("rank:pairwise")
                .lambdarank_num_pair_per_sample(4)
                .lambdarank_normalization(false),
            &ds,
            RANKED,
            "three",
        );
        files.fit(
            "lgbm-rank",
            lq().lambdarank_truncation_level(4).sigmoid(2.0),
            &ds,
            RANKED,
            "three",
        );
        files.fit(
            "pipe-xgb-rank",
            Pipeline::new(numbers(), xq()),
            &ds,
            RANKED,
            "three",
        );
        files.fit(
            "pipe-lgbm-rank",
            Pipeline::new(numbers(), lq()),
            &ds,
            RANKED,
            "three",
        );
        files.fit(
            "grid-rank",
            GridSearchCV::new(lq())
                .param_grid("num_leaves", [4, 8])
                .cv(3),
            &ds,
            RANKED,
            "three",
        );

        files.fit("pipe-xgb", Pipeline::new(prep(), xr()), &ds, ALL, "y");
        files.fit("pipe-xgb-3", Pipeline::new(prep(), xc()), &ds, ALL, "three");
        files.fit("pipe-xgb-2", Pipeline::new(prep(), xc()), &ds, ALL, "hit");
        files.fit("pipe-lgbm", Pipeline::new(prep(), lr()), &ds, ALL, "y");
        files.fit(
            "pipe-lgbm-3",
            Pipeline::new(prep(), lc()),
            &ds,
            ALL,
            "class",
        );
        files.fit(
            "bag-xgb",
            BaggingRegressor::new(xr()).n_estimators(2),
            &ds,
            GAPS,
            "y",
        );
        files.fit(
            "bag-xgb-3",
            BaggingClassifier::new(xc())
                .n_estimators(2)
                .max_features(0.7),
            &ds,
            GAPS,
            "class",
        );
        files.fit(
            "bag-lgbm-3",
            BaggingClassifier::new(lc())
                .n_estimators(2)
                .max_features(0.7),
            &ds,
            GAPS,
            "class",
        );
        files.fit(
            "bag-pipe-xgb",
            BaggingRegressor::new(Pipeline::new(prep(), xr())).n_estimators(2),
            &ds,
            ALL,
            "y",
        );
        files.fit(
            "stack-xgb",
            StackingRegressor::new()
                .add("xgb", xr())
                .add("lgbm", lr())
                .cv(3),
            &ds,
            GAPS,
            "y",
        );
        files.fit(
            "stack-xgb-3",
            StackingClassifier::new()
                .add("xgb", xc())
                .add("lgbm", lc())
                .final_estimator(lc())
                .passthrough(true)
                .cv(3),
            &ds,
            GAPS,
            "class",
        );
        files.fit(
            "stack-xgb-pipe",
            StackingClassifier::new()
                .add("pipe", Pipeline::new(prep(), xc()))
                .add(
                    "bayes",
                    Pipeline::new(prep().remainder("drop"), GaussianNB::new()),
                )
                .cv(3),
            &ds,
            ALL,
            "class",
        );
        files.check();
    }

    /// CatBoost holds its binary model, which rusmlai writes itself.
    #[test]
    fn python_loads_catboost() {
        let Some(files) = Files::new("skops-catboost", "skops, sklearn, pandas, catboost") else {
            return;
        };
        let ds: Dataset = data();
        const GAPS: &[&str] = &["a", "gap", "b"];
        const ALL: &[&str] = &["one", "a", "b", "gap", "text"];
        let prep = || {
            ColumnTransformer::new()
                .add("num", &["one", "gap", "a"], steps![StandardScaler::new()])
                .add(
                    "cat",
                    &["text"],
                    steps![OneHotEncoder::new().handle_unknown("ignore")],
                )
                .remainder("passthrough")
        };
        let (cr, cc) = (
            || CatBoostRegressor::new().iterations(6).depth(3),
            || CatBoostClassifier::new().iterations(5).depth(3),
        );
        files.fit("cat", cr(), &ds, GAPS, "y");
        files.fit(
            "cat-max",
            cr().nan_mode("Max").learning_rate(0.3).l2_leaf_reg(1.5),
            &ds,
            GAPS,
            "y",
        );
        files.fit(
            "cat-signs",
            cr().monotone_constraints(&[("b", 1)]),
            &ds,
            GAPS,
            "y",
        );
        files.fit("cat-2", cc(), &ds, GAPS, "hit");
        files.fit(
            "cat-2-text",
            cc().auto_class_weights("Balanced"),
            &ds,
            GAPS,
            "yes",
        );
        files.fit(
            "cat-3",
            cc().class_weights([("ann", 1.0), ("bob", 2.0), ("cy", 1.5)]),
            &ds,
            GAPS,
            "class",
        );
        files.fit("pipe-cat", Pipeline::new(prep(), cr()), &ds, ALL, "y");
        files.fit("pipe-cat-3", Pipeline::new(prep(), cc()), &ds, ALL, "class");
        files.fit(
            "bag-cat",
            BaggingRegressor::new(cr()).n_estimators(2),
            &ds,
            GAPS,
            "y",
        );
        files.fit(
            "bag-cat-3",
            BaggingClassifier::new(cc())
                .n_estimators(2)
                .max_features(0.7),
            &ds,
            GAPS,
            "class",
        );
        files.fit(
            "stack-cat",
            StackingRegressor::new()
                .add("cat", cr())
                .add("ridge", Ridge::new())
                .cv(3),
            &ds,
            &["a", "b"],
            "y",
        );
        files.fit(
            "stack-cat-3",
            StackingClassifier::new()
                .add("cat", cc())
                .add("bayes", GaussianNB::new())
                .cv(3),
            &ds,
            &["a", "b"],
            "class",
        );
        files.fit(
            "grid-cat",
            GridSearchCV::new(cr()).param_grid("depth", [2, 3]).cv(2),
            &ds,
            GAPS,
            "y",
        );
        files.check();
    }

    #[test]
    fn python_loads_scikit_learn_objects() {
        let Some(files) = Files::new("skops", "skops, sklearn, pandas") else {
            return;
        };
        let ds: Dataset = data();
        let table =
            |columns: &[&str], target: &str| ds.select(&[columns, &[target]].concat()).iloc(0..300);
        const X: &[&str] = &["a", "b", "code"];
        const GAPS: &[&str] = &["a", "gap", "b"];

        // `file` trains one model and saves it with its answers.
        macro_rules! file {
            ($name:literal, $model:expr, $x:expr, $y:literal) => {
                file!($name, $model, $x, $y, |_| None)
            };
            ($name:literal, $model:expr, $x:expr, $y:literal, $importances:expr) => {{
                let mut model = $model;
                model.try_train(&table($x, $y), $y).unwrap();
                let importances: Option<Vec<f64>> = $importances(&model);
                files.add($name, &model, &ds, $x, $y, importances.as_deref());
            }};
        }
        file!("linear", LinearRegression::new(), X, "y");
        file!("ridge", Ridge::new().alpha(2.0), X, "y");
        file!("lasso", Lasso::new().alpha(0.1), X, "y");
        file!("elastic", ElasticNet::new().alpha(0.1), X, "y");
        file!("ridge-cv", RidgeCV::new(), X, "y");
        file!("ridge-classifier", RidgeClassifier::new(), X, "hit");
        file!("ridge-classifier-3", RidgeClassifier::new(), X, "class");
        file!(
            "logistic",
            LogisticRegression::new().class_weight([("0", 1.0), ("1", 2.0)]),
            X,
            "hit"
        );
        file!("logistic-3", LogisticRegression::new(), X, "class");
        file!(
            "logistic-cv",
            LogisticRegressionCV::new().Cs([0.1, 1.0]).cv(3),
            X,
            "yes"
        );
        file!("dummy", DummyRegressor::new(), X, "y");
        file!("bayes", GaussianNB::new(), X, "class");
        file!(
            "bayes-priors",
            GaussianNB::new().priors([0.3, 0.7]).var_smoothing(1e-3),
            X,
            "yes"
        );
        file!(
            "bayes-codes",
            CategoricalNB::new()
                .alpha(0.5)
                .min_categories([("code", 120)]),
            &["code", "flag"],
            "class"
        );
        file!(
            "tree",
            DecisionTreeRegressor::new().max_depth(4),
            GAPS,
            "y",
            |m: &DecisionTreeRegressor| Some(m.feature_importances_.clone())
        );
        file!(
            "tree-3",
            DecisionTreeClassifier::new()
                .criterion("entropy")
                .min_samples_leaf(5),
            GAPS,
            "class",
            |m: &DecisionTreeClassifier| Some(m.feature_importances_.clone())
        );
        file!(
            "tree-weights",
            DecisionTreeClassifier::new()
                .max_depth(3)
                .class_weight("balanced"),
            X,
            "yes",
            |m: &DecisionTreeClassifier| Some(m.feature_importances_.clone())
        );
        file!(
            "tree-signs",
            DecisionTreeRegressor::new()
                .max_depth(4)
                .monotonic_cst(&[("a", 1)]),
            X,
            "y"
        );
        file!(
            "forest",
            RandomForestRegressor::new()
                .n_estimators(8)
                .oob_score(true)
                .max_features("sqrt"),
            GAPS,
            "y",
            |m: &RandomForestRegressor| Some(m.feature_importances_.clone())
        );
        file!(
            "forest-3",
            RandomForestClassifier::new().n_estimators(8),
            GAPS,
            "class",
            |m: &RandomForestClassifier| Some(m.feature_importances_.clone())
        );
        file!(
            "extra",
            ExtraTreesRegressor::new().n_estimators(5).max_depth(5),
            X,
            "y",
            |m: &ExtraTreesRegressor| Some(m.feature_importances_.clone())
        );
        file!(
            "extra-2",
            ExtraTreesClassifier::new().n_estimators(5).max_depth(5),
            X,
            "hit",
            |m: &ExtraTreesClassifier| Some(m.feature_importances_.clone())
        );
        file!(
            "ada",
            AdaBoostClassifier::new().n_estimators(6),
            X,
            "class",
            |m: &AdaBoostClassifier| Some(m.feature_importances_.clone())
        );
        for (name, loss) in [
            ("hgb-squared", "squared_error"),
            ("hgb-absolute", "absolute_error"),
            ("hgb-gamma", "gamma"),
            ("hgb-poisson", "poisson"),
            ("hgb-quantile", "quantile"),
        ] {
            let mut model = HistGradientBoostingRegressor::new().loss(loss).max_iter(10);
            if loss == "quantile" {
                model = model.quantile(0.7);
            }
            model.try_train(&table(GAPS, "pos"), "pos").unwrap();
            files.add(name, &model, &ds, GAPS, "pos", None);
        }
        file!(
            "hgb-2",
            HistGradientBoostingClassifier::new()
                .max_iter(10)
                .monotonic_cst(&[("b", 1)]),
            GAPS,
            "hit"
        );
        file!(
            "hgb-3",
            HistGradientBoostingClassifier::new()
                .max_iter(10)
                .interaction_cst(vec![vec!["a", "b"], vec!["gap"]]),
            GAPS,
            "class"
        );

        // Bags: every kind of model, the classes by number inside, some of the columns per copy.
        let mean = |all: Vec<&Vec<f64>>| -> Option<Vec<f64>> {
            Some(
                (0..all[0].len())
                    .map(|i| all.iter().map(|v| v[i]).sum::<f64>() / all.len() as f64)
                    .collect(),
            )
        };
        file!(
            "bag-tree",
            BaggingRegressor::new(DecisionTreeRegressor::new().max_depth(5)).n_estimators(4),
            GAPS,
            "y",
            |m: &BaggingRegressor<DecisionTreeRegressor>| mean(
                m.estimators_
                    .iter()
                    .map(|e| &e.feature_importances_)
                    .collect()
            )
        );
        file!(
            "bag-tree-3",
            BaggingClassifier::new(DecisionTreeClassifier::new().class_weight([
                ("ann", 1.0),
                ("bob", 2.0),
                ("cy", 1.5)
            ]))
            .n_estimators(4)
            .max_features(0.7),
            GAPS,
            "class"
        );
        file!(
            "bag-ridge",
            BaggingRegressor::new(Ridge::new())
                .n_estimators(3)
                .bootstrap(false)
                .max_samples(0.5),
            X,
            "y"
        );
        file!(
            "bag-logistic",
            BaggingClassifier::new(LogisticRegressionCV::new().Cs([0.1, 1.0]).cv(3))
                .n_estimators(3),
            X,
            "yes"
        );
        file!(
            "bag-votes",
            BaggingClassifier::new(RidgeClassifier::new()).n_estimators(5),
            X,
            "class"
        );
        file!(
            "bag-hgb",
            BaggingClassifier::new(HistGradientBoostingClassifier::new().max_iter(4))
                .n_estimators(3),
            GAPS,
            "class"
        );

        // Pipelines: `one` is constant, so the model leaves its column out.
        const ALL: &[&str] = &["one", "a", "b", "gap", "text", "holes", "code", "flag"];
        const ALL_TEXT: &[&str] = &["text", "holes", "code", "flag", "size"];
        let prep = || {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["one", "gap", "a"],
                    steps![
                        SimpleImputer::new().add_indicator(true),
                        StandardScaler::new()
                    ],
                )
                .add(
                    "cat",
                    &["text", "code", "flag"],
                    steps![OneHotEncoder::new().handle_unknown("ignore")],
                )
                .add(
                    "holes",
                    &["holes"],
                    steps![
                        SimpleImputer::new().strategy("most_frequent"),
                        OneHotEncoder::new().drop("first")
                    ],
                )
        };
        // Not scaled: whole numbers a step apart then land on a tree's thresholds, where
        // scikit-learn's float32 decides.
        let unscaled = ColumnTransformer::new()
            .add(
                "num",
                &["one", "gap", "a"],
                steps![SimpleImputer::new().strategy("median")],
            )
            .add(
                "cat",
                &["text", "code", "flag"],
                steps![OneHotEncoder::new().handle_unknown("ignore")],
            );
        // More directions than the columns span: the last one has no variance.
        let turned = |pca: PCA| {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["one", "gap", "a", "b"],
                    steps![SimpleImputer::new(), StandardScaler::new(), pca],
                )
                .add("a", &["a"], steps![])
        };
        file!(
            "pipe-pca",
            Pipeline::new(turned(PCA::new().n_components(2)), Ridge::new()),
            ALL,
            "y"
        );
        file!(
            "pipe-pca-random",
            Pipeline::new(
                turned(
                    PCA::new()
                        .n_components(2)
                        .svd_solver("randomized")
                        .iterated_power(3)
                ),
                Ridge::new()
            ),
            ALL,
            "y"
        );
        file!(
            "pipe-pca-white",
            Pipeline::new(turned(PCA::new().whiten(true)), GaussianNB::new())
                .sampler(RandomOverSampler::new()),
            ALL,
            "yes"
        );
        file!("pipe-ridge", Pipeline::new(prep(), Ridge::new()), ALL, "y");
        file!(
            "pipe-logistic",
            Pipeline::new(
                prep()
                    .remainder("passthrough")
                    .verbose_feature_names_out(false),
                LogisticRegression::new()
            ),
            ALL,
            "class"
        );
        file!(
            "pipe-forest",
            Pipeline::new(unscaled, RandomForestClassifier::new().n_estimators(5)),
            ALL,
            "yes"
        );
        file!(
            "pipe-hgb",
            Pipeline::new(prep(), HistGradientBoostingRegressor::new().max_iter(8)),
            ALL,
            "y"
        );
        let scalers = ColumnTransformer::new()
            .add(
                "range",
                &["a"],
                steps![MinMaxScaler::new().feature_range(-1.0, 1.0)],
            )
            .add("abs", &["b"], steps![MaxAbsScaler::new()])
            .add("robust", &["a", "b"], steps![RobustScaler::new()])
            .add(
                "fill",
                &["gap"],
                steps![SimpleImputer::new().strategy("constant").fill_value(-1.0)],
            )
            .add(
                "ordinal",
                &["text", "code"],
                steps![
                    OrdinalEncoder::new()
                        .handle_unknown("use_encoded_value")
                        .unknown_value(-1.0)
                ],
            )
            .add(
                "own",
                &["holes"],
                steps![
                    OrdinalEncoder::new()
                        .categories(&[&["top", "mid", "low"]])
                        .encoded_missing_value(-1.0)
                ],
            )
            .add("same", &["flag"], steps![]);
        file!(
            "pipe-scalers",
            Pipeline::new(scalers, LinearRegression::new()),
            ALL,
            "y"
        );
        // `code` has 4, 30, 100: as text 100 comes first. `text` and `code` of the last rows are new.
        let learned = |target: TargetEncoder| {
            ColumnTransformer::new()
                .add(
                    "bins",
                    &["a", "b"],
                    steps![KBinsDiscretizer::new().n_bins(4)],
                )
                .add(
                    "width",
                    &["a", "one"],
                    steps![
                        KBinsDiscretizer::new()
                            .strategy("uniform")
                            .encode("ordinal")
                    ],
                )
                .add(
                    "ranks",
                    &["a", "b"],
                    steps![QuantileTransformer::new().n_quantiles(50)],
                )
                .add(
                    "normal",
                    &["gap"],
                    steps![
                        SimpleImputer::new(),
                        QuantileTransformer::new()
                            .n_quantiles(20)
                            .output_distribution("normal")
                    ],
                )
                .add("target", &["text", "holes", "code", "flag"], steps![target])
        };
        file!(
            "pipe-learned",
            Pipeline::new(learned(TargetEncoder::new()), Ridge::new()),
            ALL,
            "y"
        );
        file!(
            "pipe-learned-2",
            Pipeline::new(
                learned(TargetEncoder::new().smooth(5.0).shuffle(false)),
                LogisticRegression::new()
            ),
            ALL,
            "yes"
        );
        file!(
            "pipe-learned-3",
            Pipeline::new(
                learned(TargetEncoder::new()),
                BaggingClassifier::new(DecisionTreeClassifier::new().max_depth(3)).n_estimators(3)
            ),
            ALL,
            "class"
        );

        file!(
            "pipe-counts",
            Pipeline::new(
                ColumnTransformer::new()
                    .add(
                        "n",
                        &["text", "holes", "code", "flag"],
                        steps![CountEncoder::new()]
                    )
                    .add(
                        "share",
                        &["size"],
                        steps![CountEncoder::new().normalize(true), StandardScaler::new()]
                    ),
                HistGradientBoostingRegressor::new().max_iter(5)
            ),
            ALL_TEXT,
            "y"
        );
        // An identifier passes through the preprocessing and the model leaves it out.
        file!(
            "pipe-id",
            Pipeline::new(
                ColumnTransformer::new()
                    .add("a", &["a"], steps![StandardScaler::new()])
                    .remainder("passthrough"),
                Ridge::new()
            ),
            &["a", "who", "b"],
            "y"
        );

        // Splits on categories: text, whole numbers, and digits that pandas reads as numbers.
        const TEXTS: &[&str] = &["gap", "text", "a", "size", "holes"];
        let boost = || HistGradientBoostingRegressor::new().max_iter(6);
        file!("hgb-text", boost(), TEXTS, "y");
        file!(
            "hgb-codes",
            boost()
                .categorical_features(&["code"])
                .monotonic_cst(&[("a", 1)]),
            &["a", "code", "b"],
            "pos"
        );
        file!(
            "hgb-only-text",
            HistGradientBoostingClassifier::new().max_iter(6),
            &["text", "size"],
            "class"
        );
        file!(
            "hgb-text-2",
            HistGradientBoostingClassifier::new().max_iter(6),
            TEXTS,
            "yes"
        );
        let some = || {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["gap", "a"],
                    steps![SimpleImputer::new(), StandardScaler::new()],
                )
                .add(
                    "cat",
                    &["text"],
                    steps![OneHotEncoder::new().handle_unknown("ignore")],
                )
        };
        file!(
            "pipe-hgb-text",
            Pipeline::new(
                some().remainder("passthrough"),
                HistGradientBoostingClassifier::new().max_iter(6)
            ),
            TEXTS,
            "class"
        );

        // Bags of pipelines, of text and of bags: each copy gets an array.
        file!(
            "bag-pipe",
            BaggingRegressor::new(Pipeline::new(prep(), Ridge::new())).n_estimators(3),
            ALL,
            "y"
        );
        file!(
            "bag-pipe-3",
            BaggingClassifier::new(Pipeline::new(
                some().remainder("passthrough"),
                DecisionTreeClassifier::new().max_depth(4)
            ))
            .n_estimators(3),
            &["b", "who", "gap", "text", "a"],
            "class"
        );
        file!(
            "bag-hgb-text",
            BaggingClassifier::new(HistGradientBoostingClassifier::new().max_iter(3))
                .n_estimators(3),
            TEXTS,
            "yes"
        );
        file!(
            "bag-bag",
            BaggingClassifier::new(
                BaggingClassifier::new(LogisticRegression::new()).n_estimators(2)
            )
            .n_estimators(2),
            X,
            "class"
        );
        file!(
            "bag-stack",
            BaggingClassifier::new(
                StackingClassifier::new()
                    .add("one", LogisticRegression::new())
                    .add("two", GaussianNB::new())
                    .cv(3)
            )
            .n_estimators(2)
            .max_features(0.7),
            X,
            "class"
        );
        file!(
            "bag-stack-pipes",
            BaggingRegressor::new(
                StackingRegressor::new()
                    .add("pipe", Pipeline::new(prep(), Ridge::new()))
                    .add("lasso", Pipeline::new(prep(), Lasso::new().alpha(0.1)))
                    .cv(3)
            )
            .n_estimators(2),
            ALL,
            "y"
        );
        file!(
            "bag-ada",
            BaggingClassifier::new(AdaBoostClassifier::new().n_estimators(3)).n_estimators(2),
            X,
            "class"
        );

        // Stacks: the classes by number inside, tables for the models and an array for the last.
        file!(
            "stack",
            StackingRegressor::new()
                .add("ridge", Ridge::new())
                .add("tree", DecisionTreeRegressor::new().max_depth(4)),
            X,
            "y"
        );
        file!(
            "stack-2",
            StackingClassifier::new()
                .add(
                    "one",
                    LogisticRegression::new().class_weight([("false", 1.0), ("true", 2.0)])
                )
                .add("votes", RidgeClassifier::new())
                .passthrough(true)
                .cv(3),
            X,
            "yes"
        );
        file!(
            "stack-3",
            StackingClassifier::new()
                .add(
                    "forest",
                    RandomForestClassifier::new().n_estimators(4).max_depth(4)
                )
                .add(
                    "bag",
                    BaggingClassifier::new(GaussianNB::new()).n_estimators(2)
                )
                .final_estimator(DecisionTreeClassifier::new().max_depth(3)),
            X,
            "class"
        );
        let mut labels = StackingClassifier::new()
            .add("one", LogisticRegression::new())
            .add("two", GaussianNB::new());
        labels
            .try_set_params(json!({"stack_method": "predict"}))
            .unwrap();
        file!("stack-labels", labels, X, "class");
        // `one` and `who` reach the pipelines only.
        const WIDE: &[&str] = &["one", "a", "who", "gap", "text"];
        file!(
            "stack-pipes",
            StackingClassifier::new()
                .add(
                    "pipe",
                    Pipeline::new(some().remainder("passthrough"), LogisticRegression::new())
                )
                .add("text", HistGradientBoostingClassifier::new().max_iter(4))
                .passthrough(true)
                .final_estimator(Pipeline::new(
                    ColumnTransformer::new()
                        .add("gap", &["gap"], steps![SimpleImputer::new()])
                        .add(
                            "text",
                            &["text"],
                            steps![
                                OrdinalEncoder::new()
                                    .handle_unknown("use_encoded_value")
                                    .unknown_value(-1.0)
                            ]
                        )
                        .remainder("passthrough"),
                    LogisticRegression::new()
                )),
            WIDE,
            "class"
        );
        file!(
            "stack-stack",
            StackingRegressor::new()
                .add(
                    "inner",
                    StackingRegressor::new()
                        .add("a", Ridge::new())
                        .add("b", Lasso::new().alpha(0.1))
                        .cv(3)
                )
                .add("bag", BaggingRegressor::new(Ridge::new()).n_estimators(2)),
            X,
            "y"
        );
        file!(
            "pipe-stack",
            Pipeline::new(
                prep(),
                StackingClassifier::new()
                    .add(
                        "pipe",
                        Pipeline::new(
                            ColumnTransformer::new()
                                .add("s", &["num__a"], steps![MinMaxScaler::new()])
                                .remainder("passthrough"),
                            LogisticRegression::new()
                        )
                    )
                    .add("bayes", GaussianNB::new())
            ),
            ALL,
            "class"
        );

        files.check();
    }

    /// Searches: over a model, a pipeline, a bag and a booster, inside a stack and a bag, with one
    /// scorer or several, a list of grids, a grid with an unset setting, and ranges.
    #[test]
    fn python_loads_the_searches() {
        let Some(files) = Files::new(
            "skops-searches",
            "skops, sklearn, pandas, xgboost, lightgbm",
        ) else {
            return;
        };
        let ds: Dataset = data();
        const X: &[&str] = &["a", "b"];
        const ALL: &[&str] = &["one", "a", "b", "gap", "text", "code"];
        let prep = || {
            ColumnTransformer::new()
                .add(
                    "num",
                    &["one", "gap", "a"],
                    steps![SimpleImputer::new(), StandardScaler::new()],
                )
                .add(
                    "cat",
                    &["text", "code"],
                    steps![OneHotEncoder::new().handle_unknown("ignore")],
                )
                .remainder("passthrough")
        };
        let ridge = || GridSearchCV::new(Ridge::new()).param_grid("alpha", [0.1, 1.0, 10.0]);
        files.fit("grid", ridge(), &ds, X, "y");
        files.fit(
            "grid-rmse",
            ridge().scoring("neg_root_mean_squared_error").cv(3),
            &ds,
            X,
            "y",
        );
        files.fit(
            "grid-many",
            ridge()
                .scoring(["r2", "neg_mean_absolute_error"])
                .refit("r2")
                .return_train_score(true)
                .cv(3),
            &ds,
            X,
            "y",
        );
        files.fit(
            "grid-two",
            GridSearchCV::new(DecisionTreeRegressor::new().max_depth(3))
                .param_grid("max_depth", [1, 2])
                .next_grid()
                .param_grid("min_samples_leaf", [4, 8])
                .cv(3),
            &ds,
            X,
            "y",
        );
        files.fit(
            "grid-pipe",
            GridSearchCV::new(Pipeline::new(prep(), LogisticRegression::new()))
                .param_grid("C", [0.1, f64::INFINITY])
                .param_grid("fit_intercept", [true, false])
                .scoring("roc_auc")
                .cv(3),
            &ds,
            ALL,
            "yes",
        );
        files.fit(
            "grid-bag",
            GridSearchCV::new(BaggingRegressor::new(DecisionTreeRegressor::new()).n_estimators(2))
                .param_grid("estimator__max_depth", [Some(2), None])
                .cv(2),
            &ds,
            X,
            "y",
        );
        files.fit(
            "grid-bag-pipe",
            GridSearchCV::new(
                BaggingRegressor::new(Pipeline::new(prep(), Ridge::new())).n_estimators(2),
            )
            .param_grid("estimator__alpha", [0.5, 2.0])
            .cv(2),
            &ds,
            ALL,
            "y",
        );
        files.fit(
            "grid-xgb",
            GridSearchCV::new(XGBRegressor::new().max_depth(3))
                .param_grid("n_estimators", [3, 6])
                .cv(2),
            &ds,
            X,
            "y",
        );
        files.fit(
            "grid-lgbm",
            GridSearchCV::new(Pipeline::new(prep(), LGBMClassifier::new().n_estimators(4)))
                .param_grid("num_leaves", [4, 8])
                .scoring("neg_log_loss")
                .cv(2),
            &ds,
            ALL,
            "class",
        );
        files.fit(
            "random",
            RandomizedSearchCV::new(LogisticRegression::new())
                .param_distributions("C", [0.1, 1.0, 10.0])
                .n_iter(2)
                .scoring("f1_macro")
                .cv(3),
            &ds,
            X,
            "class",
        );
        files.fit(
            "random-range",
            RandomizedSearchCV::new(Ridge::new())
                .param_distributions("alpha", Distribution::loguniform(0.01, 10.0))
                .n_iter(3)
                .cv(3),
            &ds,
            X,
            "y",
        );
        files.fit(
            "stack-grid",
            StackingClassifier::new()
                .add(
                    "grid",
                    GridSearchCV::new(LogisticRegression::new())
                        .param_grid("C", [0.1, 1.0])
                        .cv(2),
                )
                .add("bayes", GaussianNB::new())
                .cv(2),
            &ds,
            X,
            "class",
        );
        files.fit(
            "bag-grid",
            BaggingRegressor::new(ridge().cv(2)).n_estimators(2),
            &ds,
            X,
            "y",
        );
        files.check();
    }

    #[test]
    fn what_scikit_learn_cant_hold_is_refused() {
        let ds: Dataset = data();
        let path =
            std::env::temp_dir().join(format!("rusmlai-skops-no-{}.skops", std::process::id()));
        let refused = |model: &mut dyn FnMut() -> String, reason: &str| {
            let error: String = model();
            assert!(error.contains(reason), "{error}");
        };
        let pipe = |prep: ColumnTransformer| {
            let mut model = Pipeline::new(prep, Ridge::new());
            model
                .try_train(&ds.select(&["a", "b", "text", "y"]), "y")
                .unwrap();
            model.try_save_skops(&path).unwrap_err().to_string()
        };
        let chained = || {
            ColumnTransformer::new()
                .add("x", &["a", "b"], steps![StandardScaler::new()])
                .add("again", &["x__a"], steps![MinMaxScaler::new()])
        };
        refused(&mut || pipe(chained()), "earlier add");
        refused(
            &mut || {
                pipe(ColumnTransformer::new().add(
                    "c",
                    &["text"],
                    steps![OneHotEncoder::new().max_categories(2)],
                ))
            },
            "rare categories",
        );
        let some = || {
            ColumnTransformer::new().add(
                "t",
                &["a", "text"],
                steps![TargetEncoder::new().columns(&["text"])],
            )
        };
        refused(&mut || pipe(some()), "encoded columns only");
        let ridge = |column: &str| {
            Pipeline::new(
                ColumnTransformer::new()
                    .add("x", &[column], steps![OrdinalEncoder::new()])
                    .add("a", &["a"], steps![]),
                Ridge::new(),
            )
        };
        let mut stack = StackingRegressor::new()
            .add("own", ridge("one"))
            .add("plain", Ridge::new());
        stack
            .try_train(&ds.select(&["a", "one", "y"]), "y")
            .unwrap();
        refused(
            &mut || stack.try_save_skops(&path).unwrap_err().to_string(),
            "reads a constant or identifier column",
        );
        let mut search = GridSearchCV::new(Ridge::new())
            .param_grid("alpha", [1.0, 2.0])
            .cv(2)
            .refit(false);
        search.try_train(&ds.select(&["a", "b", "y"]), "y").unwrap();
        refused(
            &mut || search.try_save_skops(&path).unwrap_err().to_string(),
            "fit",
        );
        let mut bag = BaggingRegressor::new(DummyRegressor::new()).n_estimators(2);
        bag.try_train(&ds.select(&["a", "b", "y"]), "y").unwrap();
        refused(
            &mut || bag.try_save_skops(&path).unwrap_err().to_string(),
            "read no column",
        );
        let mut booster = CatBoostRegressor::new().iterations(2);
        booster
            .try_train(&ds.select(&["a", "text", "y"]), "y")
            .unwrap();
        refused(
            &mut || booster.try_save_skops(&path).unwrap_err().to_string(),
            "save_model",
        );
        let mut named = XGBClassifier::new().n_estimators(2);
        named
            .try_train(&ds.select(&["a", "b", "class"]), "class")
            .unwrap();
        refused(
            &mut || named.try_save_skops(&path).unwrap_err().to_string(),
            "classes 0, 1, 2",
        );
        let mut text = Pipeline::new(
            ColumnTransformer::new()
                .add("a", &["a"], steps![StandardScaler::new()])
                .remainder("passthrough"),
            LGBMRegressor::new().n_estimators(2),
        );
        text.try_train(&ds.select(&["a", "text", "y"]), "y")
            .unwrap();
        refused(
            &mut || text.try_save_skops(&path).unwrap_err().to_string(),
            "holds no categories",
        );
        assert!(!path.exists(), "a refused model writes nothing");
    }
}
