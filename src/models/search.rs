//! [`GridSearchCV`] and [`cross_val_score`]: scores of a model on folds of the rows, and the
//! search for the settings that score best.
//!
//! The folds are scikit-learn's: with an integer `cv`, `StratifiedKFold` for a classifier and
//! `KFold` for a regressor, not shuffled; or the splitter given ([`Cv`]). So a search on the same rows sees the same folds as
//! scikit-learn's. Each fold is taken once; every candidate trains on the same copies, and a
//! tree model makes the buckets of a fold once for all candidates.

use std::time::Instant;

use indexmap::IndexMap;
use polars::prelude::{Column, DataFrame, NamedFrom, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::{
    dataset::Dataset,
    error::OrFatal,
    metadata::models::CachedRun,
    models::{Classifier, Model, ModelError, Regressor, bad_learned, check, folds::Cv},
};

/// Every scorer name a search takes, besides the precision, recall and F1 scorers
/// (`metrics::score_scorer`).
const SCORERS: [&str; 9] = [
    "",
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "neg_log_loss",
    "r2",
    "neg_mean_squared_error",
    "neg_root_mean_squared_error",
    "neg_mean_absolute_error",
];

/// `f(0)` to `f(n - 1)`, in that order: all at once on the Polars pool, or with `limit` at most
/// that many at once, each on the pool (so its own parallel work spreads over every thread).
/// The first error stops the jobs not yet started. The `limit` workers are tasks of the pool's
/// own scope, never threads that wait on it: a search run by a pool thread (in
/// `cross_val_score`) once waited forever there for a pool it held.
fn run_jobs<T: Send>(
    n: usize,
    limit: Option<usize>,
    f: impl Fn(usize) -> Result<T, ModelError> + Sync,
) -> Result<Vec<T>, ModelError> {
    let Some(limit) = limit.filter(|l| *l < n) else {
        return THREAD_POOL.install(|| (0..n).into_par_iter().map(&f).collect());
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let done: Vec<std::sync::Mutex<Option<Result<T, ModelError>>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    THREAD_POOL.scope(|scope| {
        for _ in 0..limit {
            scope.spawn(|_| {
                loop {
                    let i: usize = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n || failed.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let result: Result<T, ModelError> = f(i);
                    if result.is_err() {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    *done[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                }
            });
        }
    });
    // A job not started (`None`) only follows a failure, so an error is among the slots.
    let results: Vec<Result<T, ModelError>> = (done.into_iter())
        .filter_map(|slot| slot.into_inner().unwrap_or_else(|e| e.into_inner()))
        .collect();
    results.into_iter().collect()
}

/// What one fit of one candidate on one fold gave.
struct Trial {
    score: f64,
    fit_seconds: f64,
    score_seconds: f64,
}

/// Trains a fresh copy of `model` with `params` on the train rows of `fold`, and scores it
/// on the test rows. Nothing goes into the model cache.
fn trial<M: Model + Clone>(
    model: &M,
    params: &Value,
    (train, test): &(Dataset, Dataset),
    target: &str,
    scoring: &str,
) -> Result<Trial, ModelError> {
    let mut copy: M = crate::models::fresh(model);
    copy.try_set_params(params.clone())?;
    let start: Instant = Instant::now();
    copy.try_train(train, target)?;
    let fit_seconds: f64 = start.elapsed().as_secs_f64();
    let start: Instant = Instant::now();
    let score: f64 = copy.try_evaluate(test, target, scoring)?;
    Ok(Trial {
        score,
        fit_seconds,
        score_seconds: start.elapsed().as_secs_f64(),
    })
}

/// The score of `model` on each of `cv` folds of `dataset`, like scikit-learn's
/// `cross_val_score`: for each fold, a fresh copy of the model trains on the other folds and
/// is scored on that one.
///
/// The folds are scikit-learn's: for a classifier each fold has the same share of each class
/// (`StratifiedKFold`), for a regressor the folds are runs of rows in order (`KFold`); neither
/// shuffles, so sort or shuffle the rows first if their order means something. `scoring` is a
/// scorer name ([`Model::try_evaluate`]); `""` is the model's own score. The fits run on the
/// Polars pool and record nothing in the model cache.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///         "y" => [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1],
///     )
///     .unwrap(),
///     "",
/// );
/// let scores: Vec<f64> = cross_val_score(&LinearRegression::new(), &ds, "y", 4, "r2");
/// assert_eq!(scores.len(), 4);
/// assert!(scores.iter().all(|r2| *r2 > 0.9));
/// let errors = cross_val_score(&LinearRegression::new(), &ds, "y", 4, "neg_mean_absolute_error");
/// assert!(errors.iter().all(|e| *e < 0.0 && *e > -0.5)); // negated, so higher is better
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.linear_model import LinearRegression
/// from sklearn.model_selection import cross_val_score
/// ds = pd.DataFrame({
///     "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///     "y": [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1],
/// })
/// scores = cross_val_score(LinearRegression(), ds[["x"]], ds["y"], cv=4, scoring="r2")
/// assert len(scores) == 4
/// assert (scores > 0.9).all()
/// errors = cross_val_score(LinearRegression(), ds[["x"]], ds["y"], cv=4, scoring="neg_mean_absolute_error")
/// assert ((errors < 0.0) & (errors > -0.5)).all()
/// ```
#[track_caller]
pub fn cross_val_score<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    cv: impl Into<Cv>,
    scoring: &str,
) -> Vec<f64> {
    try_cross_val_score(model, dataset, target, cv, scoring).or_fatal()
}

/// [`cross_val_score`] that returns the error.
pub fn try_cross_val_score<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    cv: impl Into<Cv>,
    scoring: &str,
) -> Result<Vec<f64>, ModelError> {
    check_scoring(scoring)?;
    let cv: Cv = cv.into();
    let reduced: Option<Dataset> = crate::models::trainable_for(model, dataset, target)?;
    let dataset: &Dataset = reduced.as_ref().unwrap_or(dataset);
    let folds: Vec<(Dataset, Dataset)> = cv.datasets(dataset, target, model.is_classifier())?;
    let params: Value = model.params();
    THREAD_POOL.install(|| {
        folds
            .par_iter()
            .map(|fold| Ok(trial(model, &params, fold, target, scoring)?.score))
            .collect()
    })
}

pub(crate) fn check_scoring(scoring: &str) -> Result<(), ModelError> {
    if SCORERS.contains(&scoring) || crate::metrics::score_scorer(scoring).is_some() {
        return Ok(());
    }
    Err(ModelError::InvalidSetting {
        setting: "scoring",
        value: scoring.into(),
        expected: "\"\" (the model's own score), \"accuracy\", \"balanced_accuracy\", \
                   \"roc_auc\", \"neg_log_loss\", \"precision\", \"recall\", \"f1\" \
                   (each also with \"_micro\", \"_macro\" or \"_weighted\"), \"r2\", \
                   \"neg_mean_squared_error\", \"neg_root_mean_squared_error\" or \
                   \"neg_mean_absolute_error\"",
    })
}

/// Where setting `name` is in `params`: a name of the model's settings, or
/// `estimator__name` for a setting of the model inside a bag or AdaBoost, like scikit-learn's
/// paths. A JSON pointer.
fn pointer(name: &str) -> String {
    // `a__b__c`: setting `c` of model `b` inside model `a`, at any depth. A name may hold
    // "/" or "~" (a stack's models are named by the user), which a JSON pointer escapes.
    let parts: Vec<String> = name.split("__").map(|part| part.replace('~', "~0").replace('/', "~1")).collect();
    format!("/{}", parts.join("/params/"))
}

/// Sets the setting `name` of `params` to `value`, adding it when `params()` left it out;
/// `false` when its model is not there.
fn set(params: &mut Value, name: &str, value: Value) -> bool {
    let path: String = pointer(name);
    let (parent, key): (&str, &str) = path.rsplit_once('/').unwrap_or_default();
    match params.pointer_mut(parent).and_then(Value::as_object_mut) {
        Some(object) => {
            // The pointer's escapes, undone: the object holds the name as the user wrote it.
            object.insert(key.replace("~1", "/").replace("~0", "~"), value);
            true
        }
        None => false,
    }
}

/// Refuses `name` unless it is a setting of `estimator`. `params()` can leave a setting at its
/// default out (scikit-learn's own default there), so a name it lacks is one when a copy given
/// one of `values` shows it, or when the model takes it but refuses a made-up name in the same
/// place (`splitter: ["best"]`, the default alone). A path through no model (`oops__alpha`) is
/// never one.
fn setting<M: Model + Clone>(estimator: &M, name: &str, values: &[Value]) -> Result<(), ModelError> {
    let params: Value = estimator.params();
    let known = |params: &Value| params.pointer(&pointer(name)).is_some();
    let takes = |name: &str, value: &Value| -> Option<M> {
        let (mut tried, mut copy): (Value, M) = (params.clone(), estimator.clone());
        (set(&mut tried, name, value.clone()) && copy.try_set_params(tried).is_ok()).then_some(copy)
    };
    let probe: String = match name.rsplit_once("__") {
        Some((path, _)) => format!("{path}__\u{1}unknown"),
        None => "\u{1}unknown".into(),
    };
    let strict: bool = takes(&probe, &Value::Null).is_none();
    let valid: bool = known(&params)
        || values.iter().any(|value| takes(name, value).is_some_and(|copy| known(&copy.params()) || strict));
    if !valid {
        return Err(ModelError::InvalidSetting {
            setting: "param_grid",
            value: format!("{name} (the settings of {} are {})", estimator.name(), names(&params).join(", ")),
            expected: "a setting of the model",
        });
    }
    match values.iter().find(|value| matches!(value.as_str(), Some("nan" | "inf" | "-inf")) && takes(name, value).is_none()) {
        Some(value) => Err(ModelError::InvalidSetting {
            setting: "param_grid",
            value: format!("{name} = {value}"),
            expected: "a value the setting takes (of NaN and ±inf, only C = inf)",
        }),
        None => Ok(()),
    }
}

/// A grid value as JSON. serde_json writes NaN and ±inf as null, which a setting read as its
/// default (`None`) or C as inf: they go in as "nan", "inf" and "-inf", which only a setting
/// that takes them accepts.
fn grid_value<V: Into<Value> + 'static>(value: V) -> Value {
    let any: &dyn std::any::Any = &value;
    let float: Option<f64> = (any.downcast_ref::<f64>().copied())
        .or_else(|| any.downcast_ref::<f32>().map(|f| f64::from(*f)))
        .or_else(|| any.downcast_ref::<Option<f64>>().copied().flatten())
        .or_else(|| any.downcast_ref::<Option<f32>>().copied().flatten().map(f64::from));
    match float {
        Some(f) if f.is_nan() => Value::from("nan"),
        Some(f) if f.is_infinite() => Value::from(if f > 0.0 { "inf" } else { "-inf" }),
        _ => value.into(),
    }
}

/// The names `params` takes, for an error message.
fn names(params: &Value) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (name, value) in params.as_object().into_iter().flatten() {
        match value.get("params").and_then(Value::as_object) {
            Some(inner) => names.extend(inner.keys().map(|key| format!("{name}__{key}"))),
            None => names.push(name.clone()),
        }
    }
    names
}

/// Tries every combination of the settings in a grid, each one on the folds of the rows, and
/// keeps the one with the best mean score, like scikit-learn's `GridSearchCV`.
///
/// `new` takes the model with its other settings; each [`GridSearchCV::param_grid`] call adds
/// one setting and the values to try, by its scikit-learn name (an entry of scikit-learn's
/// `param_grid`). A setting of the model inside a bag or AdaBoost is `estimator__max_depth`;
/// a `Pipeline`'s model settings keep their own names. The combinations come in
/// scikit-learn's order: the settings sorted by name, the last one changing fastest.
///
/// `fit` trains a fresh copy of the model for each combination on each fold (scikit-learn's
/// `clone`), on the Polars pool, and scores it on the fold's test rows: `cv_results_` has one
/// row per combination. The best one, by the mean test score, is `best_params_`. Then the
/// model with those settings trains on all the rows (`refit`), through the model cache, and
/// `predict` and `score` use it.
///
/// The folds are those of [`cross_val_score`]: stratified for a classifier, in row order, not
/// shuffled. Each fold is copied once for all combinations, so a tree model makes the
/// buckets of a fold once.
///
/// A value goes into the model as it is: a search does not run the setters' checks, so a value
/// a setter refuses can give an odd model rather than an error.
///
/// [`n_jobs`](Self::n_jobs) caps how many fits run at once (each one still uses the whole
/// Polars pool for its own work, such as a forest's trees): a big model times every fit at once
/// can be more than the memory.
///
/// scikit-learn settings with no setter: `verbose`, `pre_dispatch`. Not yet: a list of grids, several scorers,
/// `return_train_score`, `error_score` (a fit that fails stops the search).
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "hours" => [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
///         "sleep" => [4.0, 5.0, 4.5, 5.5, 4.0, 8.0, 7.0, 4.0, 7.5, 8.5, 7.0, 8.0],
///         "passed" => ["no", "no", "no", "no", "no", "yes", "yes", "no", "yes", "yes", "yes", "yes"],
///     )
///     .unwrap(),
///     "",
/// );
/// let mut search = GridSearchCV::new(DecisionTreeClassifier::new())
///     .param_grid("max_depth", [1, 2, 3])
///     .param_grid("criterion", ["gini", "entropy"])
///     .cv(3);
/// search.fit(&ds, "passed");
/// assert_eq!(search.cv_results_.height(), 6); // 2 criteria × 3 depths
/// let ranks: Vec<f64> = search.cv_results_.to_list("rank_test_score");
/// assert!(ranks.contains(&1.0));
/// assert!(search.best_score_ > 0.5);
/// let best: &DecisionTreeClassifier = search.best_estimator_.as_ref().unwrap();
/// assert_eq!(best.params()["max_depth"], search.best_params_["max_depth"]);
/// assert_eq!(search.predict(&ds).len(), 12); // the best model, trained on every row
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.model_selection import GridSearchCV
/// from sklearn.tree import DecisionTreeClassifier
/// ds = pd.DataFrame({
///     "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
///     "sleep": [4.0, 5.0, 4.5, 5.5, 4.0, 8.0, 7.0, 4.0, 7.5, 8.5, 7.0, 8.0],
///     "passed": ["no", "no", "no", "no", "no", "yes", "yes", "no", "yes", "yes", "yes", "yes"],
/// })
/// x, y = ds[["hours", "sleep"]], ds["passed"]
/// search = GridSearchCV(
///     DecisionTreeClassifier(random_state=42),
///     {"max_depth": [1, 2, 3], "criterion": ["gini", "entropy"]},
///     cv=3,
/// ).fit(x, y)
/// assert len(search.cv_results_["params"]) == 6
/// assert 1 in search.cv_results_["rank_test_score"]
/// assert search.best_score_ > 0.5
/// assert search.best_estimator_.get_params()["max_depth"] == search.best_params_["max_depth"]
/// assert len(search.predict(x)) == 12
/// ```
#[derive(Debug)]
pub struct GridSearchCV<M> {
    estimator: M,
    grid: Vec<(String, Vec<Value>)>,
    cv: Cv,
    scoring: String,
    refit: bool,
    n_jobs: Option<usize>,
    /// One row per combination, in scikit-learn's columns: `mean_fit_time`, `std_fit_time`,
    /// `mean_score_time`, `std_score_time`, `param_{name}` for each setting, `params` (the
    /// combination as JSON), `split{i}_test_score` for each fold, `mean_test_score`,
    /// `std_test_score` and `rank_test_score` (1 is the best; ties share the best rank).
    /// Empty before `fit`.
    pub cv_results_: Dataset,
    /// The settings of the best combination, by name.
    pub best_params_: Value,
    /// The mean test score of the best combination.
    pub best_score_: f64,
    /// The row of the best combination in `cv_results_`.
    pub best_index_: usize,
    /// The model with the best settings, trained on all the rows; `None` before `fit` or
    /// with `refit(false)`.
    pub best_estimator_: Option<M>,
    /// The folds each combination was scored on.
    pub n_splits_: usize,
}

impl<M: Model + Clone + Send + Sync> GridSearchCV<M> {
    /// A search over the settings of `estimator`, with 5 folds and the model's own score.
    pub fn new(estimator: M) -> Self {
        Self {
            estimator,
            grid: Vec::new(),
            cv: Cv::Folds(5),
            scoring: String::new(),
            refit: true,
            n_jobs: None,
            cv_results_: Dataset::new(DataFrame::empty(), ""),
            best_params_: Value::Null,
            best_score_: f64::NAN,
            best_index_: 0,
            best_estimator_: None,
            n_splits_: 0,
        }
    }

    /// The values to try for the setting `name`, a name of the model's settings:
    /// `.param_grid("max_depth", [2, 4, 8])`, `.param_grid("max_features", ["sqrt", "log2"])`,
    /// `.param_grid("max_depth", [Some(4), None])`. A setting given twice keeps the last
    /// values.
    #[track_caller]
    pub fn param_grid<V: Into<Value> + 'static>(
        mut self,
        name: &str,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values: Vec<Value> = values.into_iter().map(grid_value).collect();
        check(!values.is_empty(), "param_grid", name, "one value or more for each setting");
        setting(&self.estimator, name, &values).or_fatal();
        self.grid.retain(|(kept, _)| kept != name);
        self.grid.push((name.into(), values));
        self.grid.sort_by(|a, b| a.0.cmp(&b.0));
        self
    }

    /// The folds: a count, 2 or more (default 5), or a splitter such as
    /// `KFold::new().shuffle(true)` ([`Cv`]).
    #[track_caller]
    pub fn cv(mut self, cv: impl Into<Cv>) -> Self {
        let cv: Cv = cv.into();
        cv.check().or_fatal();
        self.cv = cv;
        self
    }

    /// The score that ranks the combinations, a scikit-learn scorer name: `"accuracy"`,
    /// `"balanced_accuracy"`, `"roc_auc"` (a binary target), `"neg_log_loss"`, `"precision"`,
    /// `"recall"`, `"f1"` (each also with `_micro`, `_macro` or `_weighted`), `"r2"`,
    /// `"neg_mean_squared_error"`, `"neg_root_mean_squared_error"` or `"neg_mean_absolute_error"`. Higher is always better, hence the `neg_` errors.
    /// Default `""`: the model's own score, R² or the accuracy.
    #[track_caller]
    pub fn scoring(mut self, scoring: &str) -> Self {
        check_scoring(scoring).or_fatal();
        self.scoring = scoring.into();
        self
    }

    /// `true` (the default) trains the best combination on all the rows after the search.
    pub fn refit(mut self, refit: bool) -> Self {
        self.refit = refit;
        self
    }

    /// At most this many fits at once, 1 or more. Default: as many as the Polars pool runs (one
    /// per thread). Each fit still spreads its own work over every thread, so `n_jobs(1)` is
    /// scikit-learn's search with `n_jobs=1` around a forest with `n_jobs=-1`: one model in
    /// memory at a time, every core busy. Lower it when the models are big (forests of many deep
    /// trees): the memory of a search is about that many models.
    #[track_caller]
    pub fn n_jobs(mut self, n_jobs: usize) -> Self {
        check(n_jobs >= 1, "n_jobs", n_jobs, "1 fit or more");
        self.n_jobs = Some(n_jobs);
        self
    }

    /// Every combination of the grid, as the model's whole settings, in scikit-learn's order.
    /// A setting with no place in the model is an error, never a row that names a value the
    /// model did not get.
    fn candidates(&self) -> Result<Vec<(Value, Value)>, ModelError> {
        let base: Value = self.estimator.params();
        let mut out: Vec<(Value, Value)> = vec![(base, json!({}))];
        for (name, values) in &self.grid {
            setting(&self.estimator, name, values)?;
            out = out
                .into_iter()
                .flat_map(|(params, chosen)| {
                    values.iter().map(move |value| {
                        let (mut params, mut chosen) = (params.clone(), chosen.clone());
                        set(&mut params, name, value.clone());
                        chosen[name] = value.clone();
                        (params, chosen)
                    })
                })
                .collect();
        }
        Ok(out)
    }

    /// The fitted model, or the error of a search that was not refit.
    fn best(&self) -> Result<&M, ModelError> {
        self.best_estimator_.as_ref().ok_or(ModelError::NotFitted {
            model: "GridSearchCV (with refit)",
        })
    }
}

/// The mean and the population standard deviation, like numpy's.
fn mean_std(values: &[f64]) -> (f64, f64) {
    let n: f64 = values.len() as f64;
    let sum: f64 = values.iter().sum::<f64>();
    // A sum past f64::MAX: divide each value first (two folds of -1e308 and -9.8e307 tied at -inf).
    let mean: f64 = if sum.is_finite() { sum / n } else { values.iter().map(|v| v / n).sum::<f64>() };
    let var: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    // The deviations can overflow too: the std from deviations over the largest one.
    let std: f64 = match var.is_finite() {
        true => var.sqrt(),
        false => {
            let top: f64 = values.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max);
            (values.iter().map(|v| ((v - mean) / top).powi(2)).sum::<f64>() / n).sqrt() * top
        }
    };
    (mean, std)
}

/// The column `param_{name}` of `cv_results_`: whole numbers, numbers, booleans or text, as
/// the values allow; JSON text for anything else.
fn param_column(name: &str, values: Vec<&Value>) -> Column {
    let name: String = format!("param_{name}");
    if values.iter().all(|v| v.is_i64()) {
        let ints: Vec<i64> = values.iter().filter_map(|v| v.as_i64()).collect();
        return Series::new(name.into(), ints).into();
    }
    if values.iter().all(|v| v.is_number()) {
        let floats: Vec<f64> = values.iter().filter_map(|v| v.as_f64()).collect();
        return Series::new(name.into(), floats).into();
    }
    if values.iter().all(|v| v.is_boolean()) {
        let bools: Vec<bool> = values.iter().filter_map(|v| v.as_bool()).collect();
        return Series::new(name.into(), bools).into();
    }
    let text: Vec<Option<String>> = (values.iter())
        .map(|v| match v {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            other => Some(other.to_string()),
        })
        .collect();
    Series::new(name.into(), text).into()
}

/// A copy, as `cross_val_score` and the other fold helpers make of a model (nested
/// cross-validation). `Dataset` is not `Clone`, so the results table is made again from its rows.
impl<M: Clone> Clone for GridSearchCV<M> {
    fn clone(&self) -> Self {
        Self {
            estimator: self.estimator.clone(),
            grid: self.grid.clone(),
            cv: self.cv,
            scoring: self.scoring.clone(),
            refit: self.refit,
            n_jobs: self.n_jobs,
            cv_results_: Dataset::new(self.cv_results_.dataframe().clone(), ""),
            best_params_: self.best_params_.clone(),
            best_score_: self.best_score_,
            best_index_: self.best_index_,
            best_estimator_: self.best_estimator_.clone(),
            n_splits_: self.n_splits_,
        }
    }
}

/// A search over the default `M`, so that it has [`Model::load`] like every model (which
/// refuses a search for now: a search is not kept in the model cache).
impl<M: Model + Clone + Send + Sync + Default> Default for GridSearchCV<M> {
    fn default() -> Self {
        Self::new(M::default())
    }
}

impl<M: Model + Clone + Send + Sync> GridSearchCV<M> {
    /// [`Model::try_train`], whose refit goes through the model cache when `cached`.
    fn search(&mut self, dataset: &Dataset, target: &str, cached: bool) -> Result<(), ModelError> {
        self.cv.check()?;
        check_scoring(&self.scoring)?;
        // Left out once here, so the folds and the refit train on the same columns.
        let reduced: Option<Dataset> = crate::models::trainable_for(&self.estimator, dataset, target)?;
        let dataset: &Dataset = reduced.as_ref().unwrap_or(dataset);
        let folds: Vec<(Dataset, Dataset)> =
            self.cv.datasets(dataset, target, self.estimator.is_classifier())?;
        let candidates: Vec<(Value, Value)> = self.candidates()?;
        let jobs: Vec<(usize, usize)> = (0..candidates.len())
            .flat_map(|c| (0..folds.len()).map(move |f| (c, f)))
            .collect();
        let (estimator, scoring) = (&self.estimator, self.scoring.as_str());
        let trials: Vec<Trial> = run_jobs(jobs.len(), self.n_jobs, |i| {
            let (c, f) = jobs[i];
            trial(estimator, &candidates[c].0, &folds[f], target, scoring)
        })?;
        let k: usize = folds.len();
        let by_candidate: Vec<&[Trial]> = trials.chunks(k).collect();
        let pick = |get: fn(&Trial) -> f64| -> Vec<(f64, f64)> {
            (by_candidate.iter())
                .map(|trials| mean_std(&trials.iter().map(get).collect::<Vec<f64>>()))
                .collect()
        };
        let (scores, fits, times) = (pick(|t| t.score), pick(|t| t.fit_seconds), pick(|t| t.score_seconds));
        let ranks: Vec<i64> = ranks(&scores.iter().map(|(mean, _)| *mean).collect::<Vec<f64>>());
        let best: usize = (0..ranks.len()).find(|c| ranks[*c] == 1).unwrap_or(0);

        let mut columns: Vec<Column> = Vec::new();
        let mut number = |name: &str, values: Vec<f64>| {
            columns.push(Series::new(name.into(), values).into());
        };
        number("mean_fit_time", fits.iter().map(|f| f.0).collect());
        number("std_fit_time", fits.iter().map(|f| f.1).collect());
        number("mean_score_time", times.iter().map(|t| t.0).collect());
        number("std_score_time", times.iter().map(|t| t.1).collect());
        for (name, _) in &self.grid {
            let values: Vec<&Value> = candidates.iter().map(|(_, chosen)| &chosen[name]).collect();
            columns.push(param_column(name, values));
        }
        let params: Vec<String> = candidates.iter().map(|(_, chosen)| chosen.to_string()).collect();
        columns.push(Series::new("params".into(), params).into());
        for split in 0..k {
            let fold: Vec<f64> = by_candidate.iter().map(|trials| trials[split].score).collect();
            columns.push(Series::new(format!("split{split}_test_score").into(), fold).into());
        }
        let mut number = |name: &str, values: Vec<f64>| {
            columns.push(Series::new(name.into(), values).into());
        };
        number("mean_test_score", scores.iter().map(|s| s.0).collect());
        number("std_test_score", scores.iter().map(|s| s.1).collect());
        columns.push(Series::new("rank_test_score".into(), ranks).into());
        let cv_results: Dataset = Dataset::new(DataFrame::new_infer_height(columns)?, "");
        // The refit first: one that fails leaves the last search's results whole.
        let refit: Option<M> = match self.refit {
            false => None,
            true => {
                let mut model: M = crate::models::fresh(&self.estimator);
                model.try_set_params(candidates[best].0.clone())?;
                match cached {
                    true => model.try_fit(dataset, target)?,
                    false => model.try_train(dataset, target)?,
                }
                Some(model)
            }
        };
        self.cv_results_ = cv_results;
        (self.best_index_, self.best_score_, self.n_splits_) = (best, scores[best].0, k);
        self.best_params_ = candidates[best].1.clone();
        self.best_estimator_ = refit;
        Ok(())
    }
}

impl<M: Model + Clone + Send + Sync> Model for GridSearchCV<M> {
    fn target(&self) -> Option<&str> {
        self.best_estimator_.as_ref().and_then(Model::target)
    }

    /// Runs the search, then (with `refit`) trains the best combination on every row. A
    /// search that trains inside folds (`cross_val_score`, a bag, a stack) refits there too,
    /// out of the model cache, as every fold's model does.
    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        self.search(dataset, target, false)
    }

    /// The search itself is not kept in the model cache: it only trains. Its best model, the
    /// refit, goes through the cache and into the journal.
    fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        self.search(dataset, target, true)
    }

    fn params(&self) -> Value {
        let grid: Map<String, Value> = (self.grid.iter())
            .map(|(name, values)| (name.clone(), Value::from(values.clone())))
            .collect();
        json!({
            "estimator": { "model": self.estimator.name(), "params": self.estimator.params() },
            "param_grid": grid,
            "cv": self.cv,
            "scoring": self.scoring,
            "refit": self.refit,
            "n_jobs": self.n_jobs,
        })
    }

    fn learned(&self) -> Value {
        let mut learned: Value = json!({
            "best_params_": self.best_params_,
            "best_score_": self.best_score_,
            "best_index_": self.best_index_,
        });
        // The best model's classes, which the model charts read (scikit-learn: `classes_`).
        if let Some(classes) = self.best_estimator_.as_ref().map(|m| m.learned()["classes_"].clone()).filter(|c| !c.is_null()) {
            learned["classes_"] = classes;
        }
        learned
    }

    fn try_load(&mut self, _: Value, _: &[u8], _: &str) -> Result<(), ModelError> {
        Err(bad_learned(
            "a search is not kept in the model cache; load its best model's run".into(),
        ))
    }

    /// A search is not saved: save its best model, `best_estimator_`.
    fn picks_columns(&self) -> bool {
        self.estimator.picks_columns()
    }

    fn cant_save(&self) -> Option<ModelError> {
        Some(ModelError::CantSave { model: self.name(), hint: "save its best model, best_estimator_" })
    }

    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        // `params()`'s keys only, and the settings of this search's own model.
        let known: [&str; 6] = ["estimator", "param_grid", "cv", "scoring", "refit", "n_jobs"];
        let unknown: Option<&String> = params.as_object().and_then(|o| o.keys().find(|key| !known.contains(&key.as_str())));
        crate::models::rule(unknown.is_none(), "params", unknown.cloned().unwrap_or_default(), "estimator, param_grid, cv, scoring, refit or n_jobs")?;
        let model: &str = params["estimator"]["model"].as_str().unwrap_or_default();
        crate::models::rule(model == self.estimator.name(), "estimator", model, "the settings of the search's own model, with its name")?;
        let grid: IndexMap<String, Vec<Value>> =
            serde_json::from_value(params["param_grid"].clone())?;
        let cv: Cv = serde_json::from_value(params["cv"].clone())?;
        let scoring: String = serde_json::from_value(params["scoring"].clone())?;
        let refit: bool = serde_json::from_value(params["refit"].clone())?;
        check_scoring(&scoring)?;
        cv.check()?;
        // The setters' checks: a value for each setting, one fit or more at a time.
        let n_jobs: Option<usize> = serde_json::from_value(params.get("n_jobs").cloned().unwrap_or_default())?;
        let empty: Option<&String> = grid.iter().find(|(_, values)| values.is_empty()).map(|(name, _)| name);
        crate::models::rule(empty.is_none(), "param_grid", empty.cloned().unwrap_or_default(), "one value or more for each setting")?;
        crate::models::rule(n_jobs != Some(0), "n_jobs", 0, "1 fit or more")?;
        let mut estimator: M = self.estimator.clone();
        estimator.try_set_params(params["estimator"]["params"].clone())?;
        for (name, values) in &grid {
            setting(&estimator, name, values)?;
        }
        self.estimator = estimator;
        self.grid = grid.into_iter().collect();
        self.grid.sort_by(|a, b| a.0.cmp(&b.0));
        (self.cv, self.scoring, self.refit, self.n_jobs) = (cv, scoring, refit, n_jobs);
        Ok(())
    }

    /// `""` is the search's own `scoring`, as `score` uses it (scikit-learn's search scores by
    /// its scorer), not the best model's R² or accuracy.
    fn try_evaluate(&self, dataset: &Dataset, target: &str, scoring: &str) -> Result<f64, ModelError> {
        let scoring: &str = if scoring.is_empty() { &self.scoring } else { scoring };
        self.best()?.try_evaluate(dataset, target, scoring)
    }

    /// A fresh copy is unfitted, as scikit-learn's `clone`: no results, no best model.
    fn forget(&mut self) {
        self.estimator.forget();
        (self.cv_results_, self.best_params_, self.best_score_) = (Dataset::new(DataFrame::empty(), ""), Value::Null, f64::NAN);
        (self.best_index_, self.best_estimator_, self.n_splits_) = (0, None, 0);
    }

    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        self.best()?.try_predict_method(dataset, method)
    }

    fn is_classifier(&self) -> bool {
        self.estimator.is_classifier()
    }

    fn has_predict_proba(&self) -> bool {
        self.estimator.has_predict_proba()
    }

    fn run(&self) -> Option<&CachedRun> {
        self.best_estimator_.as_ref().and_then(Model::run)
    }

    fn set_run(&mut self, run: Option<CachedRun>) {
        if let Some(best) = &mut self.best_estimator_ {
            best.set_run(run);
        }
    }

    fn name(&self) -> &'static str {
        "GridSearchCV"
    }
}

impl<M: Regressor + Clone + Send + Sync> Regressor for GridSearchCV<M> {
    /// The best model's predictions.
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        self.best()?.try_predict(dataset)
    }

    /// The best model's score by `scoring`, like scikit-learn's: its own `score` (R², recorded
    /// in the cache) when `scoring` is `""`.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        match self.scoring.as_str() {
            "" => self.best()?.try_score(dataset, target),
            scoring => self.best()?.try_evaluate(dataset, target, scoring),
        }
    }
}

impl<M: Classifier + Clone + Send + Sync> Classifier for GridSearchCV<M> {
    /// The best model's classes.
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        self.best()?.try_predict(dataset)
    }

    /// The best model's probabilities.
    fn try_predict_proba(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        self.best()?.try_predict_proba(dataset)
    }

    /// The best model's score by `scoring`, like scikit-learn's: its own `score` (the
    /// accuracy, recorded in the cache) when `scoring` is `""`.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        match self.scoring.as_str() {
            "" => self.best()?.try_score(dataset, target),
            scoring => self.best()?.try_evaluate(dataset, target, scoring),
        }
    }
}

/// scikit-learn's rank of each mean score: 1 for the best, ties share the best rank of their run,
/// and a NaN mean (a model that predicts NaN) ranks below every number, -inf too. scikit-learn
/// puts NaN at the lowest mean minus 1, which is that mean itself from -2^53 down.
fn ranks(means: &[f64]) -> Vec<i64> {
    let better = |other: f64, m: f64| !other.is_nan() && (m.is_nan() || other > m);
    means.iter().map(|m| 1 + means.iter().filter(|other| better(**other, *m)).count() as i64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{DecisionTreeClassifier, DecisionTreeRegressor, ElasticNet, tree::tests::table};
    use crate::models::tree::tests::assert_close;

    #[test]
    fn a_limited_search_on_every_pool_thread_finishes() {
        // `cross_val_score` of a search with `n_jobs(1)` on a pool of one thread, on any pool:
        // every pool thread runs a limited search, whose fits then need a pool thread too.
        let jobs: usize = 2 * THREAD_POOL.current_num_threads();
        let (sent, got) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runs: Result<Vec<Vec<usize>>, ModelError> = THREAD_POOL.install(|| {
                (0..jobs)
                    .into_par_iter()
                    .map(|_| run_jobs(3, Some(1), |i| Ok((0..100usize).into_par_iter().map(|k| k * i).sum())))
                    .collect()
            });
            let _ = sent.send(runs.map(|runs| runs.len()));
        });
        let done = got.recv_timeout(std::time::Duration::from_secs(60)).expect("the searches waited forever");
        assert_eq!(done.unwrap(), jobs);
    }

    #[test]
    fn a_setting_path_nests_at_any_depth() {
        assert_eq!(pointer("max_depth"), "/max_depth");
        assert_eq!(pointer("estimator__estimator__max_depth"), "/estimator/params/estimator/params/max_depth");
    }

    #[test]
    fn a_setting_name_with_a_slash_or_tilde_is_set_as_written() {
        // A stack's models are named by the user; `pointer` escapes them, `set` must undo it.
        let mut params: Value = serde_json::json!({ "lr/v2": 1, "a~b": 1, "plain": 1 });
        for name in ["lr/v2", "a~b", "plain", "new/one"] {
            assert!(set(&mut params, name, serde_json::json!(7)));
        }
        assert_eq!(params, serde_json::json!({ "lr/v2": 7, "a~b": 7, "plain": 7, "new/one": 7 }));
    }

    #[test]
    fn fold_means_past_f64_max_still_rank() {
        let (a, b) = (mean_std(&[-1e308, -1e308]), mean_std(&[-9.801e307, -9.801e307]));
        assert!(a.0 < b.0 && a.0.is_finite() && b.0.is_finite() && a.1 == 0.0);
        assert_eq!(ranks(&[a.0, b.0]), [2, 1]);
    }

    #[test]
    fn a_nan_mean_ranks_with_the_worst() {
        // scikit-learn's _store: NaN becomes nanmin - 1, then rankdata(-means, "min").
        assert_eq!(ranks(&[f64::NAN, 0.5, 0.9, 0.5, f64::NAN]), [4, 2, 1, 2, 4]);
        assert_eq!(ranks(&[f64::NAN, f64::NAN]), [1, 1]);
        // Below -2^53, the lowest mean minus 1 is that mean: NaN still ranks last.
        assert_eq!(ranks(&[f64::NAN, -1e17]), [2, 1]);
        assert_eq!(ranks(&[f64::NAN, f64::NEG_INFINITY]), [2, 1]);
    }


    #[test]
    fn a_fitted_warm_model_scores_as_a_fresh_one() {
        // scikit-learn clones: no fold starts from coefficients learned on its own rows.
        let ds: Dataset = table();
        let lasso = || crate::models::Lasso::new().alpha(0.01).max_iter(1).warm_start(true);
        let cold: Vec<f64> = cross_val_score(&lasso(), &ds, "y", 3, "");
        let mut fitted = lasso();
        fitted.fit(&ds, "y");
        let first: Vec<f64> = fitted.coef_.clone();
        assert_eq!(cross_val_score(&fitted, &ds, "y", 3, ""), cold);
        let oof = |m: &crate::models::Lasso| crate::models::cross_val_predict(m, &ds, "y", 3, "predict").to_list("y");
        assert_eq!(oof(&fitted), oof(&lasso()));
        let pipe = |m| crate::pipeline::Pipeline::new(crate::preprocess::ColumnTransformer::new().remainder("passthrough"), m);
        let mut fitted_pipe = pipe(lasso());
        fitted_pipe.fit(&ds, "y");
        assert_eq!(cross_val_score(&fitted_pipe, &ds, "y", 3, ""), cold);
        let mut search = GridSearchCV::new(fitted.clone()).param_grid("alpha", [0.01]).cv(3);
        search.fit(&ds, "y");
        assert_eq!(search.cv_results_.to_list("mean_test_score")[0], cold.iter().sum::<f64>() / 3.0);
        // The user's own second fit still goes on from the first.
        fitted.fit(&ds, "y");
        assert_ne!(fitted.coef_, first);
    }

    #[test]
    fn a_search_refuses_what_a_setter_refuses() {
        let ds: Dataset = table();
        let bad = GridSearchCV::new(crate::models::Ridge::new()).param_grid("alpha", [-1.0]).try_fit(&ds, "y");
        assert!(matches!(bad, Err(ModelError::InvalidSetting { setting: "alpha", .. })), "{bad:?}");
        let mut zero = GridSearchCV::new(crate::models::Ridge::new()).param_grid("alpha", [0.0, 1.0]);
        zero.try_fit(&ds, "y").unwrap();
        // A loaded file or a search goes through `try_set_params`, which checks too.
        let mut tree: DecisionTreeClassifier = DecisionTreeClassifier::new();
        let mut params: Value = tree.params();
        params["min_samples_leaf"] = json!(0);
        assert!(tree.try_set_params(params).is_err());
    }

    #[test]
    fn a_setting_left_out_at_its_default_is_still_searched() {
        // `splitter` is not in `params()` while it is "best".
        let grid = |m: DecisionTreeClassifier| GridSearchCV::new(m).param_grid("splitter", ["best", "random"]);
        let plain = grid(DecisionTreeClassifier::new());
        let random = grid(DecisionTreeClassifier::new().splitter("random"));
        let picked = |s: &GridSearchCV<DecisionTreeClassifier>| -> Vec<Value> {
            s.candidates().unwrap().iter().map(|(p, _)| p.get("splitter").cloned().unwrap_or(json!("best"))).collect()
        };
        assert_eq!(picked(&plain), [json!("best"), json!("random")]);
        assert_eq!(picked(&plain), picked(&random));
        let unknown = std::panic::catch_unwind(|| grid(DecisionTreeClassifier::new()).param_grid("splittr", ["random"]));
        assert!(unknown.is_err());
    }

    #[test]
    fn the_folds_are_scikit_learn_s() {
        let ds: Dataset = table();
        // KFold(4) of 10 rows: 3, 3, 2, 2.
        let small: Dataset = Dataset::new(ds.dataframe().slice(0, 10), "");
        let plain: Vec<Vec<polars::prelude::IdxSize>> = Cv::from(4).test_rows(&small, "y", false).unwrap();
        assert_eq!(plain, [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7], vec![8, 9]]);
        // StratifiedKFold(5): each fold has 1/5 of each class, and the classes keep their
        // order of rows.
        let folds: Vec<Vec<polars::prelude::IdxSize>> = Cv::from(5).test_rows(&ds, "class", true).unwrap();
        let class: Vec<f64> = ds.to_list("class");
        for fold in &folds {
            let counts: Vec<usize> = (0..3)
                .map(|c| fold.iter().filter(|r| class[**r as usize] == f64::from(c)).count())
                .collect();
            assert!(counts.iter().zip([114, 159, 127]).all(|(n, all)| n * 5 >= all - 4 && n * 5 <= all + 4), "{counts:?}");
            assert!(fold.windows(2).all(|w| w[0] < w[1]));
        }
        let all: usize = folds.iter().map(Vec::len).sum();
        assert_eq!(all, 400);
    }

    #[test]
    fn cross_val_score_matches_scikit_learn() {
        // scikit-learn 1.9.1 (analysis/2026-11-17/boosting/parity.py).
        let ds: Dataset = table();
        let tree = DecisionTreeClassifier::new().max_depth(3);
        let scores: Vec<f64> = cross_val_score(&tree, &ds.drop(&["y"]), "class", 5, "");
        assert_close(&scores, &[0.675, 0.675, 0.7125, 0.675, 0.7125], 1e-12);
        let tree = DecisionTreeRegressor::new().max_depth(3);
        let scores: Vec<f64> = cross_val_score(&tree, &ds.drop(&["class"]), "y", 4, "r2");
        let want = [0.799044245944894, 0.7920710902940862, 0.7543263436561034, 0.8071541539866278];
        assert_close(&scores, &want, 1e-9);
    }

    #[test]
    fn a_grid_search_ranks_like_scikit_learn() {
        let ds: Dataset = table().drop(&["class"]);
        let mut search = GridSearchCV::new(ElasticNet::new())
            .param_grid("l1_ratio", [0.2, 0.8])
            .param_grid("alpha", [0.01, 0.1, 1.0]);
        search.fit(&ds, "y");
        let results: &Dataset = &search.cv_results_;
        // The settings by name, the last one changing fastest: alpha, then l1_ratio.
        assert_eq!(results.to_list("param_alpha"), [0.01, 0.01, 0.1, 0.1, 1.0, 1.0]);
        assert_eq!(results.to_list("param_l1_ratio"), [0.2, 0.8, 0.2, 0.8, 0.2, 0.8]);
        let want = [
            0.9879443332933526, 0.9879443714862834, 0.9878985553471263, 0.9879062440977485,
            0.9842764387290763, 0.9841011489902453,
        ];
        assert_close(&results.to_list("mean_test_score"), &want, 1e-9);
        assert_eq!(results.to_list("rank_test_score"), [2.0, 1.0, 4.0, 3.0, 5.0, 6.0]);
        assert_eq!((search.best_index_, search.n_splits_), (1, 5));
        assert_eq!(search.best_params_, json!({"alpha": 0.01, "l1_ratio": 0.8}));
        assert!((search.best_score_ - 0.9879443714862834).abs() < 1e-9);
        let best: &ElasticNet = search.best_estimator_.as_ref().unwrap();
        let mut by_hand: ElasticNet = ElasticNet::new().alpha(0.01).l1_ratio(0.8);
        by_hand.fit(&ds, "y");
        assert_eq!(best.coef_, by_hand.coef_, "the refit trains on every row");
        assert_eq!(search.predict(&ds), by_hand.predict(&ds));

        // Another scorer, another fold count.
        let mut rmse = GridSearchCV::new(ElasticNet::new())
            .param_grid("alpha", [0.01, 1.0])
            .cv(3)
            .scoring("neg_root_mean_squared_error");
        rmse.fit(&ds, "y");
        assert_close(
            &rmse.cv_results_.to_list("mean_test_score"),
            &[-0.9459890855313616, -1.0851047046863698],
            1e-9,
        );
        assert_eq!(rmse.best_params_["alpha"], 0.01);
        assert!(rmse.score(&ds, "y") < 0.0, "score uses the scorer: a negated error");
    }

    #[test]
    fn a_search_reaches_the_settings_of_a_model_inside_another() {
        let ds: Dataset = table().drop(&["y"]);
        let mut search = GridSearchCV::new(crate::models::AdaBoostClassifier::new().n_estimators(3))
            .param_grid("estimator__max_depth", [1, 3])
            .cv(3)
            .scoring("neg_log_loss");
        search.fit(&ds, "class");
        assert_eq!(search.cv_results_.to_list("param_estimator__max_depth"), [1.0, 3.0]);
        let best = search.best_estimator_.as_ref().unwrap();
        let depth = &search.best_params_["estimator__max_depth"];
        assert_eq!(&best.params()["estimator"]["params"]["max_depth"], depth);
        assert!(search.best_score_ < 0.0);
    }

    #[test]
    fn a_setting_the_model_does_not_have_is_named_with_the_ones_it_has() {
        let err = std::panic::catch_unwind(|| {
            GridSearchCV::new(DecisionTreeClassifier::new()).param_grid("max_dept", [2, 3])
        })
        .unwrap_err();
        let message: &String = err.downcast_ref::<String>().unwrap();
        let listed: &str = "max_dept (the settings of DecisionTreeClassifier are criterion, max_bins, max_depth";
        assert!(message.contains(listed), "{message}");
        let ds: Dataset = table().drop(&["class"]);
        let wrong = GridSearchCV::new(DecisionTreeRegressor::new()).scoring("accuracy");
        let mut wrong = wrong;
        let err: String = wrong.try_fit(&ds, "y").unwrap_err().to_string();
        assert!(err.contains("scoring = accuracy is not valid"), "{err}");
    }
    #[test]
    fn a_cap_on_the_fits_at_once_changes_nothing_but_the_memory() {
        let ds: Dataset = table().drop(&["y"]);
        let scores = |search: GridSearchCV<DecisionTreeClassifier>| {
            let mut search = search.param_grid("max_depth", [1, 2, 3, 4]).param_grid("criterion", ["gini", "entropy"]);
            search.try_train(&ds, "class").unwrap();
            (search.cv_results_.to_list("mean_test_score"), search.best_params_)
        };
        let all = scores(GridSearchCV::new(DecisionTreeClassifier::new()));
        assert_eq!(scores(GridSearchCV::new(DecisionTreeClassifier::new()).n_jobs(1)), all);
        assert_eq!(scores(GridSearchCV::new(DecisionTreeClassifier::new()).n_jobs(2)), all);
        let params: Value = GridSearchCV::new(DecisionTreeClassifier::new()).n_jobs(2).params();
        assert_eq!(params["n_jobs"], 2);
    }

}
