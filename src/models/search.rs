//! [`GridSearchCV`], [`RandomizedSearchCV`], [`cross_val_score`] and [`learning_curve`]: scores
//! of a model on folds of the rows, and the search for the settings that score best.
//!
//! The folds are scikit-learn's: with an integer `cv`, `StratifiedKFold` for a classifier and
//! `KFold` for a regressor, not shuffled; or the splitter given ([`Cv`]). So a search on the same rows sees the same folds as
//! scikit-learn's. Each fold is taken once; every candidate trains on the same copies, and a
//! tree model makes the buckets of a fold once for all candidates.

use std::{collections::HashSet, time::Instant};

use indexmap::IndexMap;
use polars::prelude::{Column, DataFrame, NamedFrom, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    dataset::Dataset,
    error::{OrFatal, warn},
    metadata::models::CachedRun,
    models::{
        Classifier, Evaluate, Model, ModelError, Regressor, bad_learned, check,
        folds::{Cv, Fold, Mt19937, seed_rule, sides},
        rule,
        shap::Explanation,
    },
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

/// `f(0)` to `f(n - 1)`, started in that order: one per thread of the Polars pool at once, or with
/// `limit` at most that many, each on the pool (so its own parallel work spreads over every
/// thread). The first error stops the jobs not yet started. The `limit` workers are tasks of the
/// pool's own scope, never threads that wait on it: a search run by a pool thread (in
/// `cross_val_score`) once waited forever there for a pool it held.
fn run_jobs<T: Send>(
    n: usize,
    limit: Option<usize>,
    f: impl Fn(usize) -> Result<T, ModelError> + Sync,
) -> Result<Vec<T>, ModelError> {
    let limit: usize = limit
        .unwrap_or_else(|| THREAD_POOL.current_num_threads())
        .min(n);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let done: Vec<std::sync::Mutex<Option<Result<T, ModelError>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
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

/// What a fold scores when its fit or its scorer fails (`error_score`): a number, NaN by
/// default, as in scikit-learn, or `"raise"`, where the first failure stops the search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ErrorScore {
    /// The failure is the search's error.
    Raise,
    /// This score, with a warning. When every fit fails, that is still the error.
    Score(f64),
}

impl From<f64> for ErrorScore {
    fn from(score: f64) -> Self {
        Self::Score(score)
    }
}

// `FromStr` would be the idiomatic trait, but `TryFrom<&str>` is public since 1.0.0.
#[allow(clippy::try_from_instead_of_from_str)]
impl TryFrom<&str> for ErrorScore {
    type Error = ModelError;

    /// `"raise"`, or a number as `params()` writes it (JSON has no NaN).
    fn try_from(text: &str) -> Result<Self, ModelError> {
        match (text, text.parse::<f64>()) {
            ("raise", _) => Ok(Self::Raise),
            (_, Ok(score)) => Ok(Self::Score(score)),
            _ => Err(ModelError::InvalidSetting {
                setting: "error_score",
                value: format!("{text:?}"),
                expected: "\"raise\" or a number",
            }),
        }
    }
}

impl ErrorScore {
    /// The score that stands in for what failed with `error`, or that error.
    fn or(self, error: ModelError) -> Result<(f64, ModelError), ModelError> {
        match self {
            Self::Raise => Err(error),
            Self::Score(score) => Ok((score, error)),
        }
    }
}

/// What one fit of one candidate on one fold gave: a score per scorer.
struct Trial {
    scores: Vec<f64>,
    /// The scores on the rows it trained on; empty unless asked for.
    train_scores: Vec<f64>,
    fit_seconds: f64,
    score_seconds: f64,
    /// Why the fit failed, when it did.
    fit_error: Option<ModelError>,
    /// The scorers that failed on a model that did fit, by their place.
    score_errors: Vec<(usize, ModelError)>,
}

/// How a [`trial`] is scored: by each of `scorers` on the test rows, and on the training rows too
/// with `on_train`. A fit or a scorer that fails scores `on_error`; [`settle`] then says so.
#[derive(Clone, Copy)]
struct How<'a> {
    target: &'a str,
    scorers: &'a [&'a str],
    on_train: bool,
    on_error: ErrorScore,
}

/// Trains a fresh copy of `model` with `params` on `train`, and scores it on `test`. Nothing goes
/// into the model cache.
fn trial<M: Model + Clone>(
    model: &M,
    params: &Value,
    (train, test): (&Dataset, &Dataset),
    how: How,
) -> Result<Trial, ModelError> {
    let How {
        target,
        scorers,
        on_train,
        on_error,
    } = how;
    let mut copy: M = crate::models::fresh(model);
    copy.try_set_params(params.clone())?;
    let start: Instant = Instant::now();
    let fitted: Result<(), ModelError> = copy.try_train(train, target);
    let fit_seconds: f64 = start.elapsed().as_secs_f64();
    if let Err(error) = fitted {
        let (score, error): (f64, ModelError) = on_error.or(error)?;
        let scores: Vec<f64> = vec![score; scorers.len()];
        let train_scores: Vec<f64> = if on_train { scores.clone() } else { Vec::new() };
        return Ok(Trial {
            scores,
            train_scores,
            fit_seconds,
            score_seconds: 0.0,
            fit_error: Some(error),
            score_errors: Vec::new(),
        });
    }
    scored(
        &|rows, scorer| copy.try_evaluate(rows, target, scorer),
        (train, test),
        how,
        fit_seconds,
    )
}

/// The scores of a model that took `fit_seconds` to train.
fn scored(
    evaluate: &Evaluate,
    (train, test): (&Dataset, &Dataset),
    how: How,
    fit_seconds: f64,
) -> Result<Trial, ModelError> {
    let How {
        scorers,
        on_train,
        on_error,
        ..
    } = how;
    let mut score_errors: Vec<(usize, ModelError)> = Vec::new();
    let mut score = |rows: &Dataset| -> Result<Vec<f64>, ModelError> {
        (scorers.iter().enumerate())
            .map(|(i, scorer)| {
                evaluate(rows, scorer).or_else(|error| {
                    let (score, error): (f64, ModelError) = on_error.or(error)?;
                    score_errors.push((i, error));
                    Ok(score)
                })
            })
            .collect()
    };
    let start: Instant = Instant::now();
    let scores: Vec<f64> = score(test)?;
    let score_seconds: f64 = start.elapsed().as_secs_f64();
    let train_scores: Vec<f64> = if on_train { score(train)? } else { Vec::new() };
    Ok(Trial {
        scores,
        train_scores,
        fit_seconds,
        score_seconds,
        fit_error: None,
        score_errors,
    })
}

/// A [`trial`] of each of `group`, settings that one training serves ([`Model::shared_setting`]),
/// with that training's time as the time of each. When it fails, each trains alone, so an error
/// is that of its own settings.
fn shared_trials<M: Model + Clone>(
    model: &M,
    group: &[Value],
    fold: (&Dataset, &Dataset),
    how: How,
) -> Result<Vec<Trial>, ModelError> {
    if group.len() > 1 {
        let mut trials: Vec<Option<Trial>> = group.iter().map(|_| None).collect();
        let (start, mut scoring): (Instant, f64) = (Instant::now(), 0.0);
        let mut copy: M = crate::models::fresh(model);
        let trained: Result<(), ModelError> =
            copy.try_train_each(group, fold.0, how.target, &mut |i, evaluate| {
                let trained: f64 = start.elapsed().as_secs_f64();
                trials[i] = scored(evaluate, fold, how, trained - scoring).ok();
                scoring += start.elapsed().as_secs_f64() - trained;
            });
        if trained.is_ok()
            && let Some(trials) = trials.into_iter().collect()
        {
            return Ok(trials);
        }
    }
    group
        .iter()
        .map(|params| trial(model, params, fold, how))
        .collect()
}

/// How long a fit with `params` takes next to the others of its search, roughly: its rounds
/// times the levels of its trees.
// ponytail: the settings by name. A wrong guess only starts the fits in another order.
fn work(params: &Value) -> f64 {
    let number = |name: &str| {
        params
            .get(name)
            .and_then(Value::as_f64)
            .filter(|n| *n > 0.0)
    };
    let rounds: f64 = ["n_estimators", "iterations", "max_iter"]
        .into_iter()
        .filter_map(number)
        .product();
    let depth: f64 = ["max_depth", "depth"]
        .into_iter()
        .find_map(number)
        .unwrap_or(20.0);
    let leaves: f64 = ["max_leaf_nodes", "max_leaves", "num_leaves"]
        .into_iter()
        .find_map(number)
        .map_or(20.0, f64::log2);
    rounds * depth.min(leaves) * params.pointer("/estimator/params").map_or(1.0, work)
}

/// Candidates that one training serves: their places and their settings.
type Candidates = (Vec<usize>, Vec<Value>);

/// A [`trial`] of each of `candidates` on each of `folds`, candidate after candidate, at most
/// `limit` trainings at once. Candidates that one training serves share it, and the longest
/// trainings start first, so none is left to run alone at the end.
fn run_trials<M: Model + Clone + Send + Sync>(
    model: &M,
    candidates: &[Value],
    folds: &[(Dataset, Dataset)],
    limit: Option<usize>,
    how: How,
) -> Result<Vec<Trial>, ModelError> {
    let rows: usize = folds
        .iter()
        .map(|(train, _)| train.height())
        .max()
        .unwrap_or(0);
    let mut groups: IndexMap<String, Candidates> = IndexMap::new();
    let mut probe: M = crate::models::fresh(model);
    for (c, params) in candidates.iter().enumerate() {
        let shared: Option<&str> = probe
            .try_set_params(params.clone())
            .ok()
            .and_then(|()| probe.shared_setting(rows));
        let mut rest: Value = params.clone();
        let key: String = match shared.and_then(|name| rest.as_object_mut()?.remove(name)) {
            Some(_) => rest.to_string(),
            None => c.to_string(),
        };
        let group: &mut Candidates = groups.entry(key).or_default();
        group.0.push(c);
        group.1.push(params.clone());
    }
    let mut jobs: Vec<(&Candidates, usize)> = groups
        .values()
        .flat_map(|group| (0..folds.len()).map(move |f| (group, f)))
        .collect();
    let cost = |(group, f): &(&Candidates, usize)| {
        folds[*f].0.height() as f64 * group.1.iter().map(work).fold(0.0, f64::max)
    };
    jobs.sort_by(|a, b| cost(b).total_cmp(&cost(a)));
    let done: Vec<Vec<Trial>> = run_jobs(jobs.len(), limit, |j| {
        let (group, f) = jobs[j];
        shared_trials(model, &group.1, (&folds[f].0, &folds[f].1), how)
    })?;
    let mut trials: Vec<(usize, Trial)> = (jobs.iter().zip(done))
        .flat_map(|((group, f), done)| group.0.iter().map(move |c| c * folds.len() + f).zip(done))
        .collect();
    trials.sort_by_key(|(place, _)| *place);
    Ok(trials.into_iter().map(|(_, trial)| trial).collect())
}

/// Warns of the fits and the scorers that failed among `trials` of `what`. When every fit
/// failed, or a scorer failed on every fit, that is the error, not a table of NaN.
/// (scikit-learn raises for the fits alone; a scorer that suits no fold gives it all NaN.)
fn settle(what: &str, trials: &mut [Trial], scorers: &[&str]) -> Result<(), ModelError> {
    let all: usize = trials.len();
    let errors: Vec<ModelError> = trials
        .iter_mut()
        .filter_map(|t| t.fit_error.take())
        .collect();
    let failed: usize = errors.len();
    if let Some(first) = errors.into_iter().next() {
        if failed == all {
            return Err(first);
        }
        warn(format_args!(
            "{what}: {failed} of {all} fits failed, and each scores error_score (NaN unless set); the first: {first}"
        ));
    }
    for (s, scorer) in scorers.iter().enumerate() {
        let mut errors: Vec<ModelError> = Vec::new();
        let mut folds: usize = 0;
        for trial in trials.iter_mut() {
            let (of_this, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut trial.score_errors)
                .into_iter()
                .partition(|(i, _)| *i == s);
            trial.score_errors = rest;
            folds += usize::from(!of_this.is_empty());
            errors.extend(of_this.into_iter().map(|(_, error)| error));
        }
        if let Some(first) = errors.into_iter().next() {
            if folds + failed == all {
                return Err(first);
            }
            warn(format_args!(
                "{what}: the scorer {scorer:?} failed on {folds} of {all} fits, where it scores error_score (NaN unless set); the first: {first}"
            ));
        }
    }
    Ok(())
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
/// A fold whose fit or scorer fails (training rows of one class) scores NaN with a warning,
/// scikit-learn's default `error_score`; when every fold fails, that is the error.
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
    let (folds, reduced): (Vec<Fold>, Option<Dataset>) = cv.prepare(model, dataset, target)?;
    let folds: Vec<(Dataset, Dataset)> = sides(reduced.as_ref().unwrap_or(dataset), folds)?;
    let how: How = How {
        target,
        scorers: &[scoring],
        on_train: false,
        on_error: ErrorScore::Score(f64::NAN),
    };
    let mut trials: Vec<Trial> = run_trials(model, &[model.params()], &folds, None, how)?;
    settle("cross_val_score", &mut trials, &[scoring])?;
    Ok(trials.iter().map(|t| t.scores[0]).collect())
}

/// How many training rows each point of a [`learning_curve`] trains on: shares of a training
/// fold (`[0.1, 0.5, 1.0]`) or counts of rows (`[100, 1000]`). The default is scikit-learn's,
/// `np.linspace(0.1, 1.0, 5)`: `TrainSizes::default()`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TrainSizes {
    /// Shares of the training rows of a fold, above 0 and at most 1.
    Shares(Vec<f64>),
    /// Counts of rows.
    Counts(Vec<usize>),
}

impl Default for TrainSizes {
    fn default() -> Self {
        Self::Shares(vec![0.1, 0.325, 0.55, 0.775, 1.0])
    }
}

impl<const N: usize> From<[f64; N]> for TrainSizes {
    fn from(shares: [f64; N]) -> Self {
        Self::Shares(shares.to_vec())
    }
}

impl From<Vec<f64>> for TrainSizes {
    fn from(shares: Vec<f64>) -> Self {
        Self::Shares(shares)
    }
}

impl<const N: usize> From<[usize; N]> for TrainSizes {
    fn from(counts: [usize; N]) -> Self {
        Self::Counts(counts.to_vec())
    }
}

/// So that literals such as `[100, 1000]` are counts: Rust reads an untyped integer as `i32`.
impl<const N: usize> From<[i32; N]> for TrainSizes {
    fn from(counts: [i32; N]) -> Self {
        Self::Counts(
            counts
                .iter()
                .map(|n| usize::try_from(*n).unwrap_or(0))
                .collect(),
        )
    }
}

impl From<Vec<usize>> for TrainSizes {
    fn from(counts: Vec<usize>) -> Self {
        Self::Counts(counts)
    }
}

impl TrainSizes {
    /// The counts of rows of a training fold of `most` rows, ascending, each once.
    fn rows(&self, most: usize) -> Result<Vec<usize>, ModelError> {
        let mut rows: Vec<usize> = match self {
            Self::Shares(shares) => {
                let ok: bool = !shares.is_empty() && shares.iter().all(|s| *s > 0.0 && *s <= 1.0);
                rule(
                    ok,
                    "train_sizes",
                    format!("{shares:?}"),
                    "shares of the training rows above 0 and at most 1, or counts of rows",
                )?;
                shares
                    .iter()
                    .map(|s| ((s * most as f64) as usize).clamp(1, most))
                    .collect()
            }
            Self::Counts(counts) => {
                let ok: bool = !counts.is_empty() && counts.iter().all(|n| (1..=most).contains(n));
                let value: String = format!("{counts:?} of {most} training rows in a fold");
                rule(
                    ok,
                    "train_sizes",
                    value,
                    "counts from 1 to the training rows of a fold",
                )?;
                counts.clone()
            }
        };
        rows.sort_unstable();
        rows.dedup();
        Ok(rows)
    }
}

/// What [`learning_curve`] gives: the counts of training rows, the train scores and the test
/// scores, one row per count and one column per fold.
pub type LearningCurve = (Vec<usize>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The scores of `model` trained on more and more rows, like scikit-learn's `learning_curve`:
/// for each fold, a fresh copy trains on the first n rows of the training fold, for each n of
/// `train_sizes`, and is scored on those n rows and on the held-out fold.
///
/// It tells whether more rows would help: a test score that still climbs at the last point says
/// yes; train and test scores that met say the model is too simple for the data.
/// [`LearningCurveDisplay`](crate::plot::model::LearningCurveDisplay) draws it. `cv` and `scoring` are
/// those of [`cross_val_score`]. A fit that fails (a few rows of one class) scores NaN with a
/// warning, as in scikit-learn; when every fit fails, that is the error.
///
/// The first n rows are taken as they lie (scikit-learn's `shuffle=False`): shuffle a sorted
/// table first, with `ds.sample(ds.height(), 42)` or a splitter with `shuffle(true)`.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..40).map(|i| f64::from(i * 7 % 40)).collect();
/// let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| 2.0 * x + (i % 3) as f64).collect();
/// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
/// let (sizes, train, test) = learning_curve(&LinearRegression::new(), &ds, "y", [0.25, 1.0], 4, "r2");
/// assert_eq!(sizes, [7, 30]); // of the 30 training rows of a fold
/// assert_eq!((train.len(), train[0].len()), (2, 4)); // sizes by folds
/// assert!(test[1].iter().all(|r2| *r2 > 0.99));
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.linear_model import LinearRegression
/// from sklearn.model_selection import learning_curve
/// x = np.array([i * 7 % 40 for i in range(40)], dtype=float)
/// X, y = pd.DataFrame({"x": x}), 2 * x + np.arange(40) % 3
/// sizes, train, test = learning_curve(LinearRegression(), X, y, train_sizes=[0.25, 1.0], cv=4, scoring="r2")
/// assert sizes.tolist() == [7, 30]
/// assert train.shape == (2, 4)
/// assert (test[1] > 0.99).all()
/// ```
#[track_caller]
pub fn learning_curve<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    train_sizes: impl Into<TrainSizes>,
    cv: impl Into<Cv>,
    scoring: &str,
) -> LearningCurve {
    try_learning_curve(model, dataset, target, train_sizes, cv, scoring).or_fatal()
}

/// [`learning_curve`] that returns the error.
///
/// # Errors
///
/// [`ModelError::InvalidSetting`] for a bad `train_sizes`, `cv` or `scoring`, and the first
/// fit's error when every fit fails.
pub fn try_learning_curve<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    train_sizes: impl Into<TrainSizes>,
    cv: impl Into<Cv>,
    scoring: &str,
) -> Result<LearningCurve, ModelError> {
    check_scoring(scoring)?;
    let cv: Cv = cv.into();
    let (folds, reduced): (Vec<Fold>, Option<Dataset>) = cv.prepare(model, dataset, target)?;
    let folds: Vec<(Dataset, Dataset)> = sides(reduced.as_ref().unwrap_or(dataset), folds)?;
    // scikit-learn's limit is the first training fold.
    let sizes: Vec<usize> = train_sizes.into().rows(folds[0].0.height())?;
    let params: Value = model.params();
    let jobs: Vec<(usize, usize)> = sizes
        .iter()
        .flat_map(|n| (0..folds.len()).map(move |f| (*n, f)))
        .collect();
    let how: How = How {
        target,
        scorers: &[scoring],
        on_train: true,
        on_error: ErrorScore::Score(f64::NAN),
    };
    let mut trials: Vec<Trial> = THREAD_POOL.install(|| {
        (jobs.par_iter())
            .map(|&(n, f)| {
                let (train, test) = &folds[f];
                trial(model, &params, (&train.iloc(0..n), test), how)
            })
            .collect::<Result<_, ModelError>>()
    })?;
    settle("learning_curve", &mut trials, &[scoring])?;
    let grid = |get: fn(&Trial) -> f64| {
        trials
            .chunks(folds.len())
            .map(|row| row.iter().map(get).collect())
            .collect()
    };
    Ok((sizes, grid(|t| t.train_scores[0]), grid(|t| t.scores[0])))
}

/// Scores of a curve: a row per point, a column per fold.
type Scores = Vec<Vec<f64>>;

/// The scores of `model` for each value of one setting, like scikit-learn's `validation_curve`:
/// for each value of `param_range`, a fresh copy with that value trains on each training fold and
/// is scored on it and on the held-out fold. It gives the train scores and the test scores, one
/// row per value and one column per fold.
///
/// Where both scores are low the model is too simple; where the train score climbs and the test
/// score falls it learns the noise. `param_name` is a name [`GridSearchCV::param_grid`] takes
/// (`estimator__max_depth` for a setting of the model inside a bag); `cv` and `scoring` are those
/// of [`cross_val_score`]. A fit that fails scores NaN with a warning; when every fit fails, that
/// is the error.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 60)).collect();
/// let y: Vec<f64> = x.iter().map(|x| 2.0 * x + (x * 13.0) % 7.0).collect();
/// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
/// let model = DecisionTreeRegressor::new();
/// let (train, test) = validation_curve(&model, &ds, "y", "max_depth", [1, 3, 10], 4, "r2");
/// assert_eq!((test.len(), test[0].len()), (3, 4)); // values by folds
/// assert!(train[2].iter().all(|r2| *r2 == 1.0)); // depth 10 learns every row
/// assert!(test[1][0] > test[0][0]); // depth 1 is too simple
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.model_selection import validation_curve
/// from sklearn.tree import DecisionTreeRegressor
/// x = np.array([i * 7 % 60 for i in range(60)], dtype=float)
/// X, y = pd.DataFrame({"x": x}), 2 * x + (x * 13) % 7
/// model = DecisionTreeRegressor(random_state=42)
/// train, test = validation_curve(model, X, y, param_name="max_depth", param_range=[1, 3, 10], cv=4, scoring="r2")
/// assert test.shape == (3, 4)
/// assert (train[2] == 1.0).all()
/// assert test[1][0] > test[0][0]
/// ```
#[track_caller]
pub fn validation_curve<M: Model + Clone + Send + Sync, V: Into<Value> + 'static>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    param_name: &str,
    param_range: impl IntoIterator<Item = V>,
    cv: impl Into<Cv>,
    scoring: &str,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    try_validation_curve(model, dataset, target, param_name, param_range, cv, scoring).or_fatal()
}

/// [`validation_curve`] that returns the error.
///
/// # Errors
///
/// [`ModelError::InvalidSetting`] for a `param_name` that is no setting of the model, an empty
/// `param_range`, a value the setting does not take, or a bad `cv` or `scoring`, and the first
/// fit's error when every fit fails.
pub fn try_validation_curve<M: Model + Clone + Send + Sync, V: Into<Value> + 'static>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    param_name: &str,
    param_range: impl IntoIterator<Item = V>,
    cv: impl Into<Cv>,
    scoring: &str,
) -> Result<(Scores, Scores), ModelError> {
    check_scoring(scoring)?;
    let values: Vec<Value> = param_range.into_iter().map(grid_value).collect();
    rule(
        !values.is_empty(),
        "param_range",
        "no values",
        "one value or more",
    )?;
    setting(model, param_name, &values).map_err(|error| match error {
        ModelError::InvalidSetting {
            value, expected, ..
        } => ModelError::InvalidSetting {
            setting: "param_name",
            value,
            expected,
        },
        other => other,
    })?;
    let candidates: Vec<Value> = (values.into_iter())
        .map(|value| {
            let mut params: Value = model.params();
            set(&mut params, param_name, value);
            params
        })
        .collect();
    let (folds, reduced): (Vec<Fold>, Option<Dataset>) =
        cv.into().prepare(model, dataset, target)?;
    let folds: Vec<(Dataset, Dataset)> = sides(reduced.as_ref().unwrap_or(dataset), folds)?;
    let how: How = How {
        target,
        scorers: &[scoring],
        on_train: true,
        on_error: ErrorScore::Score(f64::NAN),
    };
    let mut trials: Vec<Trial> = run_trials(model, &candidates, &folds, None, how)?;
    settle("validation_curve", &mut trials, &[scoring])?;
    let grid = |get: fn(&Trial) -> f64| {
        trials
            .chunks(folds.len())
            .map(|row| row.iter().map(get).collect())
            .collect()
    };
    Ok((grid(|t| t.train_scores[0]), grid(|t| t.scores[0])))
}

pub(crate) fn check_scoring(scoring: &str) -> Result<(), ModelError> {
    if SCORERS.contains(&scoring)
        || crate::metrics::score_scorer(scoring).is_some()
        || crate::metrics::ndcg_at(scoring).is_some()
    {
        return Ok(());
    }
    Err(ModelError::InvalidSetting {
        setting: "scoring",
        value: scoring.into(),
        expected: "\"\" (the model's own score), \"accuracy\", \"balanced_accuracy\", \
                   \"roc_auc\", \"neg_log_loss\", \"precision\", \"recall\", \"f1\" \
                   (each also with \"_micro\", \"_macro\" or \"_weighted\"), \"r2\", \
                   \"neg_mean_squared_error\", \"neg_root_mean_squared_error\", \
                   \"neg_mean_absolute_error\", or \"ndcg\" (also \"ndcg@10\") for a ranker",
    })
}

/// Where setting `name` is in `params`: a name of the model's settings, or
/// `estimator__name` for a setting of the model inside a bag or AdaBoost, like scikit-learn's
/// paths. A JSON pointer.
fn pointer(name: &str) -> String {
    // `a__b__c`: setting `c` of model `b` inside model `a`, at any depth. A name may hold
    // "/" or "~" (a stack's models are named by the user), which a JSON pointer escapes.
    let parts: Vec<String> = name
        .split("__")
        .map(|part| part.replace('~', "~0").replace('/', "~1"))
        .collect();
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
fn setting<M: Model + Clone>(
    estimator: &M,
    name: &str,
    values: &[Value],
) -> Result<(), ModelError> {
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
        || values
            .iter()
            .any(|value| takes(name, value).is_some_and(|copy| known(&copy.params()) || strict));
    if !valid {
        return Err(ModelError::InvalidSetting {
            setting: "param_grid",
            value: format!(
                "{name} (the settings of {} are {})",
                estimator.name(),
                names(&params).join(", ")
            ),
            expected: "a setting of the model",
        });
    }
    match values.iter().find(|value| {
        matches!(value.as_str(), Some("nan" | "inf" | "-inf")) && takes(name, value).is_none()
    }) {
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
        .or_else(|| {
            any.downcast_ref::<Option<f32>>()
                .copied()
                .flatten()
                .map(f64::from)
        });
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

/// The scorers of a search: one name, or several, `["accuracy", "roc_auc"]`, whose results
/// stand side by side in `cv_results_` (scikit-learn's multi-metric search).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Scoring {
    /// One scorer name; `""` is the model's own score.
    One(String),
    /// Several scorer names.
    Several(Vec<String>),
}

impl From<&str> for Scoring {
    fn from(name: &str) -> Self {
        Self::One(name.into())
    }
}

impl<const N: usize> From<[&str; N]> for Scoring {
    fn from(names: [&str; N]) -> Self {
        Self::Several(names.iter().map(|name| name.to_string()).collect())
    }
}

impl From<Vec<String>> for Scoring {
    fn from(names: Vec<String>) -> Self {
        Self::Several(names)
    }
}

impl Scoring {
    fn names(&self) -> Vec<&str> {
        match self {
            Self::One(name) => vec![name],
            Self::Several(names) => names.iter().map(String::as_str).collect(),
        }
    }

    fn check(&self) -> Result<(), ModelError> {
        let names: Vec<&str> = self.names();
        names.iter().try_for_each(|name| check_scoring(name))?;
        if let Self::Several(_) = self {
            let once: bool =
                (0..names.len()).all(|i| !names[i].is_empty() && !names[..i].contains(&names[i]));
            rule(
                once && !names.is_empty(),
                "scoring",
                format!("{names:?}"),
                "one scorer name or more, each once",
            )?;
        }
        Ok(())
    }
}

/// Whether a search trains the best combination on every row at the end, and which scorer says
/// what is best: `true`, `false`, or with several scorers the name of one, as in scikit-learn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Refit {
    /// `true` refits the best by the one scorer; `false` refits nothing.
    Best(bool),
    /// Refits the best by this scorer.
    By(String),
}

impl From<bool> for Refit {
    fn from(refit: bool) -> Self {
        Self::Best(refit)
    }
}

impl From<&str> for Refit {
    fn from(scorer: &str) -> Self {
        Self::By(scorer.into())
    }
}

/// What a [`RandomizedSearchCV`] draws the values of one setting from: a list
/// (`["gini", "entropy"]`), or a range of numbers, scipy's `uniform`, `loguniform` and `randint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Distribution {
    /// Any float from `loc` to `loc + scale`, each as likely: `(loc, scale)`.
    Uniform(f64, f64),
    /// Any float from `low` to `high`, each power of ten as likely: `(low, high)`.
    LogUniform(f64, f64),
    /// Any whole number from `low` to `high − 1`: `(low, high)`.
    RandInt(i64, i64),
    /// One of these values.
    #[serde(untagged)]
    Values(Vec<Value>),
}

impl<V: Into<Value> + 'static, const N: usize> From<[V; N]> for Distribution {
    fn from(values: [V; N]) -> Self {
        Self::Values(values.into_iter().map(grid_value).collect())
    }
}

impl<V: Into<Value> + 'static> From<Vec<V>> for Distribution {
    fn from(values: Vec<V>) -> Self {
        Self::Values(values.into_iter().map(grid_value).collect())
    }
}

impl Distribution {
    /// Floats from `loc` to `loc + scale`, each as likely: `scipy.stats.uniform(loc, scale)`.
    /// The second number is the width, not the end, as in scipy.
    #[track_caller]
    pub fn uniform(loc: f64, scale: f64) -> Self {
        Self::Uniform(loc, scale).checked()
    }

    /// Floats from `low` to `high`, where each power of ten is as likely as the next:
    /// `scipy.stats.loguniform(low, high)`. For a setting whose size is unknown, such as
    /// `learning_rate`, `alpha` or `C`.
    #[track_caller]
    pub fn loguniform(low: f64, high: f64) -> Self {
        Self::LogUniform(low, high).checked()
    }

    /// Whole numbers from `low` to `high − 1`: `scipy.stats.randint(low, high)`.
    #[track_caller]
    pub fn randint(low: i64, high: i64) -> Self {
        Self::RandInt(low, high).checked()
    }

    #[track_caller]
    fn checked(self) -> Self {
        self.check("").or_fatal();
        self
    }

    /// The rules of the constructors, for a value made by hand or read from a file.
    fn check(&self, name: &str) -> Result<(), ModelError> {
        let (ok, expected): (bool, &'static str) = match self {
            Self::Uniform(loc, scale) => (
                (loc + scale).is_finite() && loc.is_finite() && *scale > 0.0,
                "uniform(loc, scale): finite, scale above 0",
            ),
            Self::LogUniform(low, high) => (
                *low > 0.0 && high > low && high.is_finite(),
                "loguniform(low, high): 0 < low < high",
            ),
            Self::RandInt(low, high) => (low < high, "randint(low, high): low below high"),
            Self::Values(values) => (!values.is_empty(), "one value or more for each setting"),
        };
        rule(
            ok,
            "param_distributions",
            format!("{name} {self:?}").trim(),
            expected,
        )
    }

    /// Values that stand for all of them, to check that the model has the setting.
    fn samples(&self) -> Vec<Value> {
        match self {
            Self::Uniform(loc, _) => vec![json!(loc)],
            Self::LogUniform(low, _) => vec![json!(low)],
            Self::RandInt(low, _) => vec![json!(low)],
            Self::Values(values) => values.clone(),
        }
    }

    /// One value, with the draws scipy and numpy make.
    fn draw(&self, rng: &mut Mt19937) -> Value {
        match self {
            Self::Uniform(loc, scale) => json!(loc + scale * rng.uniform()),
            Self::LogUniform(low, high) => {
                json!((low.ln() + rng.uniform() * (high.ln() - low.ln())).exp())
            }
            Self::RandInt(low, high) => {
                json!(low.wrapping_add(rng.interval(high.wrapping_sub(*low) as u64 - 1) as i64))
            }
            Self::Values(values) => values[rng.interval(values.len() as u64 - 1) as usize].clone(),
        }
    }
}

/// One grid: each setting with the values to try, sorted by name.
type Space = Vec<(String, Distribution)>;

/// What [`GridSearchCV`] and [`RandomizedSearchCV`] share: every setting but the model.
#[derive(Debug, Clone)]
struct Search {
    /// The grids, one or more; the setters fill the last one.
    spaces: Vec<Space>,
    cv: Cv,
    scoring: Scoring,
    refit: Refit,
    n_jobs: Option<usize>,
    return_train_score: bool,
    error_score: ErrorScore,
}

impl Default for Search {
    fn default() -> Self {
        Self {
            spaces: vec![Vec::new()],
            cv: Cv::Folds(5),
            scoring: Scoring::One(String::new()),
            refit: Refit::Best(true),
            n_jobs: None,
            return_train_score: false,
            error_score: ErrorScore::Score(f64::NAN),
        }
    }
}

/// What a search found.
struct Found<M> {
    cv_results: Dataset,
    index: usize,
    score: f64,
    params: Value,
    estimator: Option<M>,
    splits: usize,
}

impl Search {
    /// Sets the values of `name` in the last grid, in place of any it had.
    fn insert(&mut self, name: &str, values: Distribution) {
        if self.spaces.is_empty() {
            self.spaces.push(Vec::new());
        }
        if let Some(space) = self.spaces.last_mut() {
            space.retain(|(kept, _)| kept != name);
            space.push((name.into(), values));
            space.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }

    /// The place among the scorers of the one that ranks the combinations; `None` when several
    /// scorers rank and none refits.
    fn ranking(&self) -> Result<Option<usize>, ModelError> {
        let names: Vec<&str> = self.scoring.names();
        match (&self.scoring, &self.refit) {
            (_, Refit::By(name)) => match names.iter().position(|n| n == name) {
                Some(i) => Ok(Some(i)),
                None => Err(ModelError::InvalidSetting {
                    setting: "refit",
                    value: format!("{name:?} with the scorers {names:?}"),
                    expected: "true, false, or the name of one of the search's scorers",
                }),
            },
            (Scoring::One(_), _) => Ok(Some(0)),
            (Scoring::Several(_), Refit::Best(false)) => Ok(None),
            (Scoring::Several(_), Refit::Best(true)) => Err(ModelError::InvalidSetting {
                setting: "refit",
                value: format!("true with the scorers {names:?}"),
                expected: "with several scorers, the name of the one that picks the best model, or false",
            }),
        }
    }

    /// The scorer `score` uses: the one that ranks.
    fn scorer(&self) -> &str {
        let names: Vec<&str> = self.scoring.names();
        self.ranking()
            .ok()
            .flatten()
            .and_then(|i| names.get(i).copied())
            .unwrap_or_default()
    }

    /// Every combination of the grids as the settings it changes, in scikit-learn's order: grid
    /// after grid, the settings by name, the last one changing fastest. Lists only.
    fn combinations(&self) -> Vec<Value> {
        (self.spaces.iter())
            .flat_map(|space| {
                space
                    .iter()
                    .fold(vec![json!({})], |out: Vec<Value>, (name, values)| {
                        let values: Vec<Value> = values.samples();
                        out.iter()
                            .flat_map(|chosen| {
                                values.iter().map(move |value| {
                                    let mut chosen: Value = chosen.clone();
                                    chosen[name] = value.clone();
                                    chosen
                                })
                            })
                            .collect()
                    })
            })
            .collect()
    }

    /// Combination `index` of [`Search::combinations`], without making the others.
    fn combination(&self, mut index: u64) -> Value {
        let mut chosen: Value = json!({});
        for space in &self.spaces {
            let total: u64 = size(space);
            if index >= total {
                index -= total;
                continue;
            }
            for (name, values) in space.iter().rev() {
                if let Distribution::Values(values) = values {
                    chosen[name] = values[(index % values.len() as u64) as usize].clone();
                    index /= values.len() as u64;
                }
            }
            break;
        }
        chosen
    }

    /// `n_iter` random combinations, scikit-learn's `ParameterSampler` draw for draw: lists
    /// alone are drawn without repeats, and with a range among them every draw is its own.
    fn sampled(&self, n_iter: usize, random_state: u64) -> Vec<Value> {
        let mut rng: Mt19937 = Mt19937::new(random_state);
        let lists: bool = self
            .spaces
            .iter()
            .flatten()
            .all(|(_, d)| matches!(d, Distribution::Values(_)));
        if !lists {
            return (0..n_iter)
                .map(|_| {
                    let space: &Space =
                        &self.spaces[rng.interval(self.spaces.len() as u64 - 1) as usize];
                    space
                        .iter()
                        .map(|(name, d)| (name.clone(), d.draw(&mut rng)))
                        .collect::<Map<String, Value>>()
                        .into()
                })
                .collect();
        }
        let total: u64 = self.spaces.iter().map(size).fold(0, u64::saturating_add);
        if total < n_iter as u64 {
            let s: &str = if total == 1 { "" } else { "s" };
            warn(format_args!(
                "the grid has {total} combination{s}, fewer than n_iter = {n_iter}: all of them run, as GridSearchCV would"
            ));
        }
        let picks: Vec<u64> = without_replacement(total, total.min(n_iter as u64), &mut rng);
        picks.into_iter().map(|i| self.combination(i)).collect()
    }

    /// Each of `chosen` with the model's whole settings. A setting with no place in the model is
    /// an error, never a row that names a value the model did not get.
    fn candidates<M: Model + Clone>(
        &self,
        estimator: &M,
        chosen: Vec<Value>,
    ) -> Result<Vec<(Value, Value)>, ModelError> {
        for (name, values) in self.spaces.iter().flatten() {
            values.check(name)?;
            setting(estimator, name, &values.samples())?;
        }
        let base: Value = estimator.params();
        Ok(chosen
            .into_iter()
            .map(|chosen| {
                let mut params: Value = base.clone();
                for (name, value) in chosen.as_object().into_iter().flatten() {
                    set(&mut params, name, value.clone());
                }
                (params, chosen)
            })
            .collect())
    }

    /// Scores `candidates` on the folds and refits the best one, through the model cache when
    /// `cached`.
    fn run<M: Model + Clone + Send + Sync>(
        &self,
        estimator: &M,
        candidates: Vec<(Value, Value)>,
        dataset: &Dataset,
        target: &str,
        cached: bool,
    ) -> Result<Found<M>, ModelError> {
        // Left out once here, so the folds and the refit train on the same columns.
        let (folds, reduced): (Vec<Fold>, Option<Dataset>) =
            self.cv.prepare(estimator, dataset, target)?;
        let dataset: &Dataset = reduced.as_ref().unwrap_or(dataset);
        let folds: Vec<(Dataset, Dataset)> = sides(dataset, folds)?;
        let scorers: Vec<&str> = self.scoring.names();
        let settings: Vec<Value> = candidates
            .iter()
            .map(|(params, _)| params.clone())
            .collect();
        let how: How = How {
            target,
            scorers: &scorers,
            on_train: self.return_train_score,
            on_error: self.error_score,
        };
        let mut trials: Vec<Trial> = run_trials(estimator, &settings, &folds, self.n_jobs, how)?;
        settle("the search", &mut trials, &scorers)?;
        let k: usize = folds.len();
        let by_candidate: Vec<&[Trial]> = trials.chunks(k).collect();
        let pick = |get: &dyn Fn(&Trial) -> f64| -> Vec<(f64, f64)> {
            (by_candidate.iter())
                .map(|trials| mean_std(&trials.iter().map(get).collect::<Vec<f64>>()))
                .collect()
        };
        let mut columns: Vec<Column> = Vec::new();
        let mut number =
            |name: String, values: Vec<f64>| columns.push(Series::new(name.into(), values).into());
        for (what, pairs) in [
            ("fit_time", pick(&|t| t.fit_seconds)),
            ("score_time", pick(&|t| t.score_seconds)),
        ] {
            number(format!("mean_{what}"), pairs.iter().map(|p| p.0).collect());
            number(format!("std_{what}"), pairs.iter().map(|p| p.1).collect());
        }
        // The settings in the order the combinations name them; one grid may lack another's.
        let mut names: Vec<&String> = Vec::new();
        for name in self.spaces.iter().flatten().map(|(name, _)| name) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        for name in names {
            let values: Vec<&Value> = candidates.iter().map(|(_, chosen)| &chosen[name]).collect();
            columns.push(param_column(name, values));
        }
        let params: Vec<String> = candidates
            .iter()
            .map(|(_, chosen)| chosen.to_string())
            .collect();
        columns.push(Series::new("params".into(), params).into());
        let ranking: Option<usize> = self.ranking()?;
        let mut best: (usize, f64) = (0, f64::NAN);
        for (s, scorer) in scorers.iter().enumerate() {
            // One scorer's columns end in "score", several scorers' in their names.
            let suffix: &str = if matches!(self.scoring, Scoring::One(_)) {
                "score"
            } else {
                scorer
            };
            type Get = fn(&Trial) -> &[f64];
            let sides: [(&str, Get, bool); 2] = [
                ("test", |t| &t.scores, true),
                ("train", |t| &t.train_scores, self.return_train_score),
            ];
            for (side, get, _) in sides.into_iter().filter(|side| side.2) {
                let mut number = |name: String, values: Vec<f64>| {
                    columns.push(Series::new(name.into(), values).into())
                };
                for split in 0..k {
                    let fold: Vec<f64> = by_candidate
                        .iter()
                        .map(|trials| get(&trials[split])[s])
                        .collect();
                    number(format!("split{split}_{side}_{suffix}"), fold);
                }
                let scores: Vec<(f64, f64)> = pick(&|t| get(t)[s]);
                let means: Vec<f64> = scores.iter().map(|p| p.0).collect();
                number(format!("mean_{side}_{suffix}"), means.clone());
                number(
                    format!("std_{side}_{suffix}"),
                    scores.iter().map(|p| p.1).collect(),
                );
                if side == "test" {
                    let ranks: Vec<i64> = ranks(&means);
                    if ranking == Some(s) {
                        let first: usize = ranks.iter().position(|r| *r == 1).unwrap_or(0);
                        best = (first, means[first]);
                        // Rank 1 is NaN only when every mean is.
                        if means[first].is_nan() {
                            warn(format_args!(
                                "the search: every combination's mean score is NaN, so best_params_ is the first, not a winner"
                            ));
                        }
                    }
                    columns.push(Series::new(format!("rank_test_{suffix}").into(), ranks).into());
                }
            }
        }
        let cv_results: Dataset = Dataset::new(DataFrame::new_infer_height(columns)?, "");
        // The refit before anything is kept: one that fails leaves the last search's results whole.
        let refit: Option<M> = match (&self.refit, ranking) {
            (Refit::Best(false), _) | (_, None) => None,
            _ => {
                let mut model: M = crate::models::fresh(estimator);
                model.try_set_params(candidates[best.0].0.clone())?;
                match cached {
                    true => model.try_fit(dataset, target)?,
                    false => model.try_train(dataset, target)?,
                }
                Some(model)
            }
        };
        // Several scorers and no refit: no combination is the best one, as in scikit-learn.
        let params: Value = ranking.map_or(Value::Null, |_| candidates[best.0].1.clone());
        Ok(Found {
            cv_results,
            index: best.0,
            score: best.1,
            params,
            estimator: refit,
            splits: k,
        })
    }

    /// The settings as JSON, those of the grids under `space`. One grid, one scorer and no train
    /// scores read as they did before a search could have more.
    fn params<M: Model>(&self, estimator: &M, space: &str) -> Value {
        let grid = |space: &Space| -> Value {
            space
                .iter()
                .map(|(name, d)| (name.clone(), json!(d)))
                .collect::<Map<String, Value>>()
                .into()
        };
        let mut params: Value = json!({
            "estimator": { "model": estimator.name(), "params": estimator.params() },
            "cv": self.cv,
            "scoring": self.scoring,
            "refit": self.refit,
            "n_jobs": self.n_jobs,
        });
        params[space] = match self.spaces.as_slice() {
            [one] => grid(one),
            several => several.iter().map(grid).collect::<Vec<Value>>().into(),
        };
        if self.return_train_score {
            params["return_train_score"] = true.into();
        }
        match self.error_score {
            ErrorScore::Raise => params["error_score"] = "raise".into(),
            ErrorScore::Score(score) if score.is_nan() => {}
            // As text: JSON has no inf.
            ErrorScore::Score(score) => params["error_score"] = score.to_string().into(),
        }
        params
    }

    /// The search and the model that `params` ([`Search::params`]) describe; `extra` are the keys
    /// the caller reads itself.
    fn from_params<M: Model + Clone>(
        estimator: &M,
        space: &str,
        extra: &[&str],
        params: &Value,
    ) -> Result<(Self, M), ModelError> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Spaces {
            One(IndexMap<String, Distribution>),
            Several(Vec<IndexMap<String, Distribution>>),
        }
        // `params()`'s keys only, and the settings of this search's own model.
        let known = |key: &str| {
            [
                "estimator",
                space,
                "cv",
                "scoring",
                "refit",
                "n_jobs",
                "return_train_score",
                "error_score",
            ]
            .contains(&key)
                || extra.contains(&key)
        };
        let unknown: Option<&String> = params
            .as_object()
            .and_then(|o| o.keys().find(|key| !known(key)));
        rule(
            unknown.is_none(),
            "params",
            unknown.cloned().unwrap_or_default(),
            "a setting of the search, as its params() names them",
        )?;
        let model: &str = params["estimator"]["model"].as_str().unwrap_or_default();
        rule(
            model == estimator.name(),
            "estimator",
            model,
            "the settings of the search's own model, with its name",
        )?;
        let spaces: Vec<IndexMap<String, Distribution>> =
            match serde_json::from_value(params[space].clone())? {
                Spaces::One(one) => vec![one],
                Spaces::Several(several) => several,
            };
        rule(!spaces.is_empty(), "param_grid", "[]", "one grid or more")?;
        let search: Self = Self {
            spaces: (spaces.into_iter())
                .map(|space| {
                    let mut space: Space = space.into_iter().collect();
                    space.sort_by(|a, b| a.0.cmp(&b.0));
                    space
                })
                .collect(),
            cv: serde_json::from_value(params["cv"].clone())?,
            scoring: serde_json::from_value(params["scoring"].clone())?,
            refit: serde_json::from_value(params["refit"].clone())?,
            n_jobs: serde_json::from_value(params.get("n_jobs").cloned().unwrap_or_default())?,
            return_train_score: serde_json::from_value(
                params
                    .get("return_train_score")
                    .cloned()
                    .unwrap_or(false.into()),
            )?,
            error_score: match params.get("error_score") {
                None | Some(Value::Null) => ErrorScore::Score(f64::NAN),
                Some(Value::String(text)) => ErrorScore::try_from(text.as_str())?,
                Some(other) => ErrorScore::Score(serde_json::from_value(other.clone())?),
            },
        };
        // The setters' checks: a value for each setting, one fit or more at a time.
        search.scoring.check()?;
        search.cv.check()?;
        rule(search.n_jobs != Some(0), "n_jobs", 0, "1 fit or more")?;
        let mut estimator: M = estimator.clone();
        estimator.try_set_params(params["estimator"]["params"].clone())?;
        for (name, values) in search.spaces.iter().flatten() {
            values.check(name)?;
            setting(&estimator, name, &values.samples())?;
        }
        Ok((search, estimator))
    }
}

/// How many combinations the lists of `space` make, `u64::MAX` at most.
fn size(space: &Space) -> u64 {
    let len = |d: &Distribution| {
        if let Distribution::Values(values) = d {
            values.len() as u64
        } else {
            1
        }
    };
    space
        .iter()
        .fold(1, |n: u64, (_, d)| n.saturating_mul(len(d)))
}

/// `n` numbers below `total`, each once: scikit-learn's `sample_without_replacement` with
/// `method="auto"`, draw for draw.
pub(crate) fn without_replacement(total: u64, n: u64, rng: &mut Mt19937) -> Vec<u64> {
    let share: f64 = if total == 0 {
        1.0
    } else {
        n as f64 / total as f64
    };
    if share > 0.01 && share < 0.99 {
        let mut all: Vec<u64> = (0..total).collect();
        rng.shuffle(&mut all);
        all.truncate(n as usize);
        return all;
    }
    if share < 0.2 {
        let (mut seen, mut out): (HashSet<u64>, Vec<u64>) = (HashSet::new(), Vec::new());
        while (out.len() as u64) < n {
            let pick: u64 = rng.interval(total - 1);
            if seen.insert(pick) {
                out.push(pick);
            }
        }
        return out;
    }
    let mut out: Vec<u64> = (0..n).collect();
    for i in n..total {
        let j: u64 = rng.interval(i);
        if j < n {
            out[j as usize] = i;
        }
    }
    out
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
/// Combinations that differ only in the number of trees or rounds (`n_estimators`, `max_iter`,
/// `iterations`) train once per fold, the largest number, and its first trees score the smaller
/// ones; those that differ only in a linear model's `alpha` share one pass over the rows. The
/// scores are those of separate fits (Ridge's to rounding), and `mean_fit_time` is then the time of the shared one. A
/// model whose rounds depend on their number trains each alone: DART, `boosting_type("rf")`,
/// early stopping, and CatBoost with its automatic learning rate or monotone constraints.
///
/// A value goes into the model as it is: a search does not run the setters' checks, so a value
/// a setter refuses can give an odd model rather than an error.
///
/// [`n_jobs`](Self::n_jobs) caps how many fits run at once (each one still uses the whole
/// Polars pool for its own work, such as a forest's trees): a big model times every fit at once
/// can be more than the memory.
///
/// [`next_grid`](Self::next_grid) starts another grid (scikit-learn's list of grids), and
/// [`scoring`](Self::scoring) takes several scorers at once. [`RandomizedSearchCV`] tries a
/// random part of the combinations.
///
/// scikit-learn settings with no setter: `verbose`, `pre_dispatch`.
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
    search: Search,
    /// One row per combination, in scikit-learn's columns: `mean_fit_time`, `std_fit_time`,
    /// `mean_score_time`, `std_score_time`, `param_{name}` for each setting, `params` (the
    /// combination as JSON), `split{i}_test_score` for each fold, `mean_test_score`,
    /// `std_test_score` and `rank_test_score` (1 is the best; ties share the best rank). With
    /// several scorers, their names stand in place of `score`; with
    /// [`return_train_score`](Self::return_train_score), the same columns of the train scores
    /// follow. Empty before `fit`.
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
        Self::over(estimator, Search::default())
    }

    fn over(estimator: M, search: Search) -> Self {
        Self {
            estimator,
            search,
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
        check(
            !values.is_empty(),
            "param_grid",
            name,
            "one value or more for each setting",
        );
        setting(&self.estimator, name, &values).or_fatal();
        self.search.insert(name, Distribution::Values(values));
        self
    }

    /// Starts another grid: the [`param_grid`](Self::param_grid) calls after it fill that one,
    /// and the search tries the combinations of each grid (scikit-learn's list of grids). For
    /// settings that only make sense together:
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let x: Vec<f64> = (0..30).map(f64::from).collect();
    /// let y: Vec<f64> = x.iter().map(|x| 3.0 * x + (x * 7.0) % 5.0).collect();
    /// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
    /// let mut search = GridSearchCV::new(DecisionTreeRegressor::new())
    ///     .param_grid("max_depth", [1, 2, 3])
    ///     .next_grid()
    ///     .param_grid("max_leaf_nodes", [4, 8])
    ///     .cv(KFold::new().n_splits(3).shuffle(true));
    /// search.fit(&ds, "y");
    /// assert_eq!(search.cv_results_.height(), 5); // 3 + 2, not 3 × 2
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import numpy as np
    /// from sklearn.model_selection import GridSearchCV, KFold
    /// from sklearn.tree import DecisionTreeRegressor
    /// x = np.arange(30.0)
    /// y = 3 * x + (x * 7) % 5
    /// grids = [{"max_depth": [1, 2, 3]}, {"max_leaf_nodes": [4, 8]}]
    /// cv = KFold(3, shuffle=True, random_state=42)
    /// search = GridSearchCV(DecisionTreeRegressor(random_state=42), grids, cv=cv).fit(x[:, None], y)
    /// assert len(search.cv_results_["params"]) == 5
    /// ```
    pub fn next_grid(mut self) -> Self {
        self.search.spaces.push(Vec::new());
        self
    }

    /// Every combination of the grids, with the model's whole settings.
    fn candidates(&self) -> Result<Vec<(Value, Value)>, ModelError> {
        self.search
            .candidates(&self.estimator, self.search.combinations())
    }
}

/// Tries random combinations of settings, each one on the folds of the rows, and keeps the one
/// with the best mean score, like scikit-learn's `RandomizedSearchCV`. With many settings it
/// finds a good combination in far fewer fits than [`GridSearchCV`], whose grid grows with every
/// setting.
///
/// Each [`param_distributions`](Self::param_distributions) call gives one setting and what to
/// draw it from: a list, or a range of numbers ([`Distribution`]: scipy's `uniform`,
/// `loguniform` and `randint`). [`n_iter`](Self::n_iter) combinations are drawn. With lists
/// alone no combination comes twice, and a grid smaller than `n_iter` runs whole. For the same
/// `random_state` the combinations are scikit-learn's own (a float to about 1e-15).
///
/// Everything else is as in [`GridSearchCV`]: the folds, `scoring`, `refit`, `cv_results_`.
///
/// scikit-learn settings with no setter: `verbose`, `pre_dispatch`.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 60)).collect();
/// let y: Vec<f64> = x.iter().map(|x| 3.0 * x + (x * 7.0) % 5.0).collect();
/// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
/// let mut search = RandomizedSearchCV::new(HistGradientBoostingRegressor::new().max_iter(10))
///     .param_distributions("learning_rate", Distribution::loguniform(0.01, 1.0))
///     .param_distributions("min_samples_leaf", Distribution::randint(2, 10))
///     .param_distributions("max_leaf_nodes", [7, 15, 31])
///     .n_iter(4)
///     .cv(3);
/// search.fit(&ds, "y");
/// assert_eq!(search.cv_results_.height(), 4);
/// let rates: Vec<f64> = search.cv_results_.to_list("param_learning_rate");
/// assert!((rates[0] - 0.056_115_164_153_345).abs() < 1e-12); // scikit-learn's first draw
/// assert_eq!(search.predict(&ds).len(), 60);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from scipy.stats import loguniform, randint
/// from sklearn.ensemble import HistGradientBoostingRegressor
/// from sklearn.model_selection import RandomizedSearchCV
/// x = np.array([i * 7 % 60 for i in range(60)], dtype=float)
/// y = 3 * x + (x * 7) % 5
/// settings = {"learning_rate": loguniform(0.01, 1.0), "min_samples_leaf": randint(2, 10), "max_leaf_nodes": [7, 15, 31]}
/// model = HistGradientBoostingRegressor(max_iter=10)
/// search = RandomizedSearchCV(model, settings, n_iter=4, cv=3, random_state=42).fit(x[:, None], y)
/// assert len(search.cv_results_["params"]) == 4
/// assert abs(search.cv_results_["param_learning_rate"][0] - 0.056115164153345) < 1e-12
/// assert len(search.predict(x[:, None])) == 60
/// ```
#[derive(Debug)]
pub struct RandomizedSearchCV<M> {
    estimator: M,
    search: Search,
    n_iter: usize,
    random_state: u64,
    /// One row per combination drawn, in the columns of [`GridSearchCV::cv_results_`].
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

impl<M: Model + Clone + Send + Sync> RandomizedSearchCV<M> {
    /// A search over the settings of `estimator`: 10 combinations, 5 folds and the model's own
    /// score.
    pub fn new(estimator: M) -> Self {
        Self::over(estimator, Search::default())
    }

    fn over(estimator: M, search: Search) -> Self {
        Self {
            estimator,
            search,
            n_iter: 10,
            random_state: 42,
            cv_results_: Dataset::new(DataFrame::empty(), ""),
            best_params_: Value::Null,
            best_score_: f64::NAN,
            best_index_: 0,
            best_estimator_: None,
            n_splits_: 0,
        }
    }

    /// What to draw the setting `name` from: a list such as `[2, 4, 8]`, or a range such as
    /// `Distribution::loguniform(0.01, 1.0)`. A setting given twice keeps the last.
    #[track_caller]
    pub fn param_distributions(mut self, name: &str, values: impl Into<Distribution>) -> Self {
        let values: Distribution = values.into();
        values.check(name).or_fatal();
        setting(&self.estimator, name, &values.samples()).or_fatal();
        self.search.insert(name, values);
        self
    }

    /// Starts another set of settings, as [`GridSearchCV::next_grid`]: each combination comes
    /// from one of the sets.
    pub fn next_grid(mut self) -> Self {
        self.search.spaces.push(Vec::new());
        self
    }

    /// How many combinations to draw, 1 or more. Default 10.
    #[track_caller]
    pub fn n_iter(mut self, n_iter: usize) -> Self {
        check(n_iter >= 1, "n_iter", n_iter, "1 combination or more");
        self.n_iter = n_iter;
        self
    }

    /// The seed of the draws, 0 to 2^32 − 1. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        seed_rule(random_state).or_fatal();
        self.random_state = random_state;
        self
    }

    /// The combinations drawn, with the model's whole settings.
    fn candidates(&self) -> Result<Vec<(Value, Value)>, ModelError> {
        // Checked first: a draw from an empty list or range has nothing to take.
        self.search
            .spaces
            .iter()
            .flatten()
            .try_for_each(|(name, values)| values.check(name))?;
        self.search.candidates(
            &self.estimator,
            self.search.sampled(self.n_iter, self.random_state),
        )
    }
}

/// The mean and the population standard deviation, like numpy's.
pub(crate) fn mean_std(values: &[f64]) -> (f64, f64) {
    let n: f64 = values.len() as f64;
    let sum: f64 = values.iter().sum::<f64>();
    // A sum past f64::MAX: divide each value first (two folds of -1e308 and -9.8e307 tied at -inf).
    let mean: f64 = if sum.is_finite() {
        sum / n
    } else {
        values.iter().map(|v| v / n).sum::<f64>()
    };
    let var: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    // The deviations can overflow too: the std from deviations over the largest one.
    let std: f64 = match var.is_finite() {
        true => var.sqrt(),
        false => {
            let top: f64 = values.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max);
            (values
                .iter()
                .map(|v| ((v - mean) / top).powi(2))
                .sum::<f64>()
                / n)
                .sqrt()
                * top
        }
    };
    (mean, std)
}

/// The column `param_{name}` of `cv_results_`: whole numbers, numbers, booleans or text, as
/// the values allow; JSON text for anything else.
fn param_column(name: &str, values: Vec<&Value>) -> Column {
    let name: String = format!("param_{name}");
    // A null is no value: `None`, or a setting of another grid.
    let all = |is: fn(&Value) -> bool| {
        values.iter().any(|v| is(v)) && values.iter().all(|v| v.is_null() || is(v))
    };
    if all(Value::is_i64) {
        let ints: Vec<Option<i64>> = values.iter().map(|v| v.as_i64()).collect();
        return Series::new(name.into(), ints).into();
    }
    if all(Value::is_number) {
        let floats: Vec<Option<f64>> = values.iter().map(|v| v.as_f64()).collect();
        return Series::new(name.into(), floats).into();
    }
    if all(Value::is_boolean) {
        let bools: Vec<Option<bool>> = values.iter().map(|v| v.as_bool()).collect();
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

/// What the two searches share: the setters of [`Search`], `Clone`, `Default` and the model
/// traits, which hand everything after `fit` to the best model. `$space` is the key of the grids
/// in `params()`; `$extra` are the settings only this search has.
macro_rules! search_model {
    ($name:ident, $text:literal, $space:literal, [$($extra:ident),*]) => {
        impl<M: Model + Clone + Send + Sync> $name<M> {
            /// The folds: a count, 2 or more (default 5), or a splitter such as
            /// `KFold::new().shuffle(true)` ([`Cv`]).
            #[track_caller]
            pub fn cv(mut self, cv: impl Into<Cv>) -> Self {
                let cv: Cv = cv.into();
                cv.check().or_fatal();
                self.search.cv = cv;
                self
            }

            /// The score that ranks the combinations, a scikit-learn scorer name: `"accuracy"`,
            /// `"balanced_accuracy"`, `"roc_auc"` (a binary target), `"neg_log_loss"`,
            /// `"precision"`, `"recall"`, `"f1"` (each also with `_micro`, `_macro` or
            /// `_weighted`), `"r2"`, `"neg_mean_squared_error"`, `"neg_root_mean_squared_error"`
            /// or `"neg_mean_absolute_error"`. Higher is always better, hence the `neg_` errors.
            /// Default `""`: the model's own score, R² or the accuracy.
            ///
            /// Several scorers, `["accuracy", "roc_auc"]`, each get their columns in
            /// `cv_results_`; `refit("roc_auc")` then says which one picks the best model.
            #[track_caller]
            pub fn scoring(mut self, scoring: impl Into<Scoring>) -> Self {
                let scoring: Scoring = scoring.into();
                scoring.check().or_fatal();
                self.search.scoring = scoring;
                self
            }

            /// `true` (the default) trains the best combination on all the rows after the
            /// search. With several scorers, the name of the one that picks the best, or `false`.
            pub fn refit(mut self, refit: impl Into<Refit>) -> Self {
                self.search.refit = refit.into();
                self
            }

            /// `true` also scores each fit on its own training rows (`mean_train_score`, ...),
            /// which shows how much a combination overfits, at the cost of those predictions.
            /// Default `false`.
            pub fn return_train_score(mut self, return_train_score: bool) -> Self {
                self.search.return_train_score = return_train_score;
                self
            }

            /// What a fold scores when its fit or its scorer fails: a number (default NaN, which
            /// ranks its combination last, with a warning), or `"raise"`, where the first
            /// failure stops the search. When every fit fails, that is the error either way.
            #[track_caller]
            pub fn error_score<E: TryInto<ErrorScore, Error: Into<ModelError>>>(mut self, error_score: E) -> Self {
                self.search.error_score = error_score.try_into().map_err(Into::into).or_fatal();
                self
            }

            /// At most this many fits at once, 1 or more. Default: as many as the Polars pool
            /// runs (one per thread). Each fit still spreads its own work over every thread, so
            /// `n_jobs(1)` is scikit-learn's search with `n_jobs=1` around a forest with
            /// `n_jobs=-1`: one model in memory at a time, every core busy. Lower it when the
            /// models are big (forests of many deep trees): the memory of a search is about that
            /// many models.
            #[track_caller]
            pub fn n_jobs(mut self, n_jobs: usize) -> Self {
                check(n_jobs >= 1, "n_jobs", n_jobs, "1 fit or more");
                self.search.n_jobs = Some(n_jobs);
                self
            }

            /// The fitted model, or the error of a search that was not refit.
            fn best(&self) -> Result<&M, ModelError> {
                self.best_estimator_.as_ref().ok_or(ModelError::NotFitted {
                    model: concat!($text, " (with refit)"),
                })
            }

            /// [`Model::try_train`], whose refit goes through the model cache when `cached`.
            fn search(&mut self, dataset: &Dataset, target: &str, cached: bool) -> Result<(), ModelError> {
                self.search.cv.check()?;
                self.search.scoring.check()?;
                self.search.ranking()?;
                let candidates: Vec<(Value, Value)> = self.candidates()?;
                let found: Found<M> = self.search.run(&self.estimator, candidates, dataset, target, cached)?;
                (self.cv_results_, self.n_splits_) = (found.cv_results, found.splits);
                (self.best_index_, self.best_score_) = (found.index, found.score);
                (self.best_params_, self.best_estimator_) = (found.params, found.estimator);
                Ok(())
            }
        }

        /// A copy, as `cross_val_score` and the other fold helpers make of a model (nested
        /// cross-validation). `Dataset` is not `Clone`, so the results table is made again from
        /// its rows.
        impl<M: Clone> Clone for $name<M> {
            fn clone(&self) -> Self {
                Self {
                    estimator: self.estimator.clone(),
                    search: self.search.clone(),
                    $($extra: self.$extra,)*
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
        impl<M: Model + Clone + Send + Sync + Default> Default for $name<M> {
            fn default() -> Self {
                Self::new(M::default())
            }
        }

        impl<M: Model + Clone + Send + Sync> Model for $name<M> {
            fn target(&self) -> Option<&str> {
                self.best_estimator_.as_ref().and_then(Model::target)
            }

            /// Runs the search, then (with `refit`) trains the best combination on every row. A
            /// search that trains inside folds (`cross_val_score`, a bag, a stack) refits there
            /// too, out of the model cache, as every fold's model does.
            fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                self.search(dataset, target, false)
            }

            /// The search itself is not kept in the model cache: it only trains. Its best model,
            /// the refit, goes through the cache and into the journal.
            fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                self.search(dataset, target, true)
            }

            fn params(&self) -> Value {
                #[allow(unused_mut)]
                let mut params: Value = self.search.params(&self.estimator, $space);
                $(params[stringify!($extra)] = self.$extra.into();)*
                params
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

            fn picks_columns(&self) -> bool {
                self.estimator.picks_columns()
            }

            fn query(&self) -> Option<&str> {
                self.estimator.query()
            }

            /// A search is not saved: save its best model, `best_estimator_`.
            fn cant_save(&self) -> Option<ModelError> {
                Some(ModelError::CantSave { model: self.name(), hint: "save its best model, best_estimator_" })
            }

            fn holds(&self) -> crate::models::Holds<'_> {
                match &self.best_estimator_ {
                    Some(best) => crate::models::Holds::Best(best, &self.cv_results_, self.n_splits_),
                    None => crate::models::Holds::Nothing,
                }
            }

            fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
                let (search, estimator): (Search, M) =
                    Search::from_params(&self.estimator, $space, &[$(stringify!($extra)),*], &params)?;
                #[allow(unused_mut)]
                let mut next: Self = Self { estimator, search, ..self.clone() };
                next.set_extra(&params)?;
                *self = next;
                Ok(())
            }

            /// `""` is the search's own `scoring`, as `score` uses it (scikit-learn's search
            /// scores by its scorer), not the best model's R² or accuracy.
            fn try_evaluate(&self, dataset: &Dataset, target: &str, scoring: &str) -> Result<f64, ModelError> {
                let scoring: &str = if scoring.is_empty() { self.search.scorer() } else { scoring };
                self.best()?.try_evaluate(dataset, target, scoring)
            }

            /// A fresh copy is unfitted, as scikit-learn's `clone`: no results, no best model.
            fn forget(&mut self) {
                self.estimator.forget();
                (self.cv_results_, self.best_params_, self.best_score_) = (Dataset::new(DataFrame::empty(), ""), Value::Null, f64::NAN);
                (self.best_index_, self.best_estimator_, self.n_splits_) = (0, None, 0);
            }

            fn try_explain(&self, dataset: &Dataset, background: Option<&Dataset>) -> Result<Explanation, ModelError> {
                self.best()?.try_explain(dataset, background)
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
                $text
            }
        }

        impl<M: Regressor + Clone + Send + Sync> Regressor for $name<M> {
            /// The best model's predictions.
            fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
                self.best()?.try_predict(dataset)
            }

            /// The best model's score by `scoring`, like scikit-learn's: its own `score` (R²,
            /// recorded in the cache) when `scoring` is `""`.
            fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
                match self.search.scorer() {
                    "" => self.best()?.try_score(dataset, target),
                    scoring => self.best()?.try_evaluate(dataset, target, scoring),
                }
            }
        }

        impl<M: Classifier + Clone + Send + Sync> Classifier for $name<M> {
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
                match self.search.scorer() {
                    "" => self.best()?.try_score(dataset, target),
                    scoring => self.best()?.try_evaluate(dataset, target, scoring),
                }
            }
        }
    };
}

search_model!(GridSearchCV, "GridSearchCV", "param_grid", []);
search_model!(
    RandomizedSearchCV,
    "RandomizedSearchCV",
    "param_distributions",
    [n_iter, random_state]
);

impl<M> GridSearchCV<M> {
    /// Its grids are lists: a range has no combinations to try one by one.
    fn set_extra(&mut self, _: &Value) -> Result<(), ModelError> {
        let range = self
            .search
            .spaces
            .iter()
            .flatten()
            .find(|(_, d)| !matches!(d, Distribution::Values(_)));
        rule(
            range.is_none(),
            "param_grid",
            format!("{range:?}"),
            "a list of values for each setting (a range is for RandomizedSearchCV)",
        )
    }
}

impl<M> RandomizedSearchCV<M> {
    fn set_extra(&mut self, params: &Value) -> Result<(), ModelError> {
        let n_iter: usize = serde_json::from_value(params["n_iter"].clone())?;
        let random_state: u64 = serde_json::from_value(params["random_state"].clone())?;
        rule(n_iter >= 1, "n_iter", n_iter, "1 combination or more")?;
        seed_rule(random_state)?;
        (self.n_iter, self.random_state) = (n_iter, random_state);
        Ok(())
    }
}

/// scikit-learn's rank of each mean score: 1 for the best, ties share the best rank of their run,
/// and a NaN mean (a model that predicts NaN) ranks below every number, -inf too. scikit-learn
/// puts NaN at the lowest mean minus 1, which is that mean itself from -2^53 down.
fn ranks(means: &[f64]) -> Vec<i64> {
    let better = |other: f64, m: f64| !other.is_nan() && (m.is_nan() || other > m);
    means
        .iter()
        .map(|m| 1 + means.iter().filter(|other| better(**other, *m)).count() as i64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::tree::tests::assert_close;
    use crate::models::{
        DecisionTreeClassifier, DecisionTreeRegressor, ElasticNet, tree::tests::table,
    };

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
                    .map(|_| {
                        run_jobs(3, Some(1), |i| {
                            Ok((0..100usize).into_par_iter().map(|k| k * i).sum())
                        })
                    })
                    .collect()
            });
            let _ = sent.send(runs.map(|runs| runs.len()));
        });
        let done = got
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the searches waited forever");
        assert_eq!(done.unwrap(), jobs);
    }

    /// The candidates `values` of the setting `name`, whole.
    fn candidates<M: Model>(model: &M, name: &str, values: &[Value]) -> Vec<Value> {
        let with = |value: &Value| {
            let mut params: Value = model.params();
            assert!(set(&mut params, name, value.clone()));
            params
        };
        values.iter().map(with).collect()
    }

    /// A search over `name` gives each candidate the scores of fits of its own, within `off`
    /// (0: to the bit), and one training serves them all when `shares`.
    fn searched_as_alone<M: Model + Clone + Send + Sync>(
        model: M,
        target: &str,
        name: &str,
        values: &[Value],
        (shares, off): (bool, f64),
    ) {
        let ds: Dataset = table().drop(&[if target == "y" { "class" } else { "y" }]);
        let what: String = format!("{} {}", model.name(), model.params());
        let settings: Vec<Value> = candidates(&model, name, values);
        let scoring: &str = if target == "y" { "r2" } else { "neg_log_loss" };
        let mut search = GridSearchCV::new(model.clone())
            .param_grid(name, values.to_vec())
            .cv(3)
            .scoring(scoring)
            .refit(false);
        search.fit(&ds, target);
        for (c, params) in settings.iter().enumerate() {
            let mut alone: M = model.clone();
            alone.try_set_params(params.clone()).unwrap();
            let want: Vec<f64> = cross_val_score(&alone, &ds, target, 3, scoring);
            let got: Vec<f64> = (0..3)
                .map(|f| search.cv_results_.to_list(&format!("split{f}_test_score"))[c])
                .collect();
            let near: bool = got
                .iter()
                .zip(&want)
                .all(|(a, b)| a == b || (a - b).abs() <= off * b.abs());
            assert!(
                near,
                "{what}: {name} = {}: {got:?}, alone {want:?}",
                values[c]
            );
        }
        assert_eq!(
            model.shared_setting(ds.height()),
            shares.then_some(name),
            "{what}"
        );
        // Rounds train once: the most first, then fewer and fewer.
        if shares && name != "alpha" {
            let mut order: Vec<usize> = Vec::new();
            crate::models::fresh(&model)
                .try_train_each(&settings, &ds, target, &mut |i, _| order.push(i))
                .unwrap();
            assert_eq!(order, [1, 2, 0], "{what}");
        }
    }

    #[test]
    fn one_training_serves_every_number_of_rounds() {
        use crate::models::*;
        let rounds = [json!(3), json!(12), json!(7)];
        let (once, alone) = ((true, 0.0), (false, 0.0));
        let n: &str = "n_estimators";
        searched_as_alone(RandomForestRegressor::new(), "y", n, &rounds, once);
        searched_as_alone(
            RandomForestClassifier::new().max_depth(4),
            "class",
            n,
            &rounds,
            once,
        );
        searched_as_alone(ExtraTreesRegressor::new(), "y", n, &rounds, once);
        searched_as_alone(
            ExtraTreesClassifier::new().max_depth(4),
            "class",
            n,
            &rounds,
            once,
        );
        searched_as_alone(
            BaggingRegressor::new(DecisionTreeRegressor::new()),
            "y",
            n,
            &rounds,
            once,
        );
        searched_as_alone(
            BaggingClassifier::new(LogisticRegression::new()),
            "class",
            n,
            &rounds,
            once,
        );
        searched_as_alone(AdaBoostClassifier::new(), "class", n, &rounds, once);
        searched_as_alone(
            HistGradientBoostingRegressor::new().max_features(0.5),
            "y",
            "max_iter",
            &rounds,
            once,
        );
        searched_as_alone(
            HistGradientBoostingClassifier::new().subsample(0.7),
            "class",
            "max_iter",
            &rounds,
            once,
        );
        searched_as_alone(
            HistGradientBoostingRegressor::new().early_stopping(true),
            "y",
            "max_iter",
            &rounds,
            alone,
        );
        searched_as_alone(XGBRegressor::new().subsample(0.7), "y", n, &rounds, once);
        searched_as_alone(
            XGBClassifier::new().colsample_bytree(0.7),
            "class",
            n,
            &rounds,
            once,
        );
        searched_as_alone(XGBRegressor::new().rate_drop(0.5), "y", n, &rounds, alone);
        searched_as_alone(
            LGBMRegressor::new().subsample(0.7).subsample_freq(2),
            "y",
            n,
            &rounds,
            once,
        );
        searched_as_alone(
            LGBMClassifier::new()
                .data_sample_strategy("goss")
                .learning_rate(0.3),
            "class",
            n,
            &rounds,
            once,
        );
        searched_as_alone(
            LGBMRegressor::new().boosting_type("dart"),
            "y",
            n,
            &rounds,
            alone,
        );
        searched_as_alone(
            LGBMRegressor::new()
                .boosting_type("rf")
                .subsample(0.7)
                .subsample_freq(1),
            "y",
            n,
            &rounds,
            alone,
        );
        searched_as_alone(
            CatBoostRegressor::new().learning_rate(0.2),
            "y",
            "iterations",
            &rounds,
            once,
        );
        searched_as_alone(
            CatBoostClassifier::new().learning_rate(0.2),
            "class",
            "iterations",
            &rounds,
            once,
        );
        // The automatic learning rate is capped at 0.5 for fewer rounds than these.
        searched_as_alone(
            CatBoostRegressor::new().depth(2),
            "y",
            "iterations",
            &[json!(150), json!(400), json!(250)],
            alone,
        );
        searched_as_alone(
            CatBoostRegressor::new()
                .learning_rate(0.2)
                .monotone_constraints(&[("a", 1)]),
            "y",
            "iterations",
            &rounds,
            alone,
        );
        let boxed: Box<dyn stacking::AnyModel> = Box::new(RandomForestRegressor::new());
        searched_as_alone(boxed, "y", n, &rounds, once);
        let prep = || {
            crate::preprocess::ColumnTransformer::new().add(
                "num",
                &["a", "b", "c"],
                crate::steps![crate::preprocess::StandardScaler::new()],
            )
        };
        searched_as_alone(
            crate::pipeline::Pipeline::new(prep(), XGBRegressor::new()),
            "y",
            n,
            &rounds,
            once,
        );
        let sampled =
            crate::pipeline::Pipeline::new(prep(), RandomForestClassifier::new().max_depth(4))
                .sampler(crate::preprocess::RandomOverSampler::new());
        searched_as_alone(sampled, "class", n, &rounds, once);
    }

    /// Every row of a search over two settings has the scores of a fit with that row's settings.
    fn grid_as_alone<M: Model + Clone + Send + Sync>(
        model: M,
        (ds, target): (&Dataset, &str),
        grid: [(&str, Vec<Value>); 2],
    ) {
        let mut search = GridSearchCV::new(model.clone()).cv(3).refit(false);
        for (name, values) in grid {
            search = search.param_grid(name, values);
        }
        search.fit(ds, target);
        let chosen = search
            .cv_results_
            .column("params")
            .unwrap()
            .str()
            .unwrap()
            .clone();
        for (c, chosen) in chosen.iter().enumerate() {
            let (mut params, chosen): (Value, Value) = (
                model.params(),
                serde_json::from_str(chosen.unwrap()).unwrap(),
            );
            chosen
                .as_object()
                .unwrap()
                .iter()
                .for_each(|(name, value)| assert!(set(&mut params, name, value.clone())));
            let mut alone: M = model.clone();
            alone.try_set_params(params).unwrap();
            let got: Vec<f64> = (0..3)
                .map(|f| search.cv_results_.to_list(&format!("split{f}_test_score"))[c])
                .collect();
            assert_eq!(
                got,
                cross_val_score(&alone, ds, target, 3, ""),
                "{} {chosen}",
                model.name()
            );
        }
    }

    /// The model given to the search shares no training, but its candidates do: another setting
    /// of the grid decides it, or a sampler that makes more rows of the fold.
    #[test]
    fn a_grid_may_change_whether_a_training_is_shared() {
        use crate::models::*;
        let rounds = || vec![json!(3), json!(12), json!(7)];
        let ds: Dataset = table().drop(&["class"]);
        grid_as_alone(
            CatBoostRegressor::new(),
            (&ds, "y"),
            [
                ("learning_rate", vec![json!(0.1), json!(0.3)]),
                ("iterations", rounds()),
            ],
        );
        grid_as_alone(
            LGBMRegressor::new().boosting_type("dart"),
            (&ds, "y"),
            [
                ("boosting_type", vec![json!("gbdt"), json!("dart")]),
                ("n_estimators", rounds()),
            ],
        );
        grid_as_alone(
            HistGradientBoostingRegressor::new().early_stopping(true),
            (&ds, "y"),
            [
                ("early_stopping", vec![json!(true), json!(false)]),
                ("max_iter", rounds()),
            ],
        );
        // 8,000 training rows of a fold, 14,400 once sampled: early stopping starts above 10,000.
        let x: Vec<f64> = (0..12_000).map(|i| f64::from(i * 37 % 101)).collect();
        let rare: Vec<i64> = x
            .iter()
            .enumerate()
            .map(|(i, x)| i64::from(i % 10 == 0 || (*x > 97.0 && i % 7 == 0)))
            .collect();
        let many = Dataset::new(polars::df!("x" => x, "rare" => rare).unwrap(), "");
        let prep = crate::preprocess::ColumnTransformer::new().add(
            "num",
            &["x"],
            crate::steps![crate::preprocess::StandardScaler::new()],
        );
        let pipe = crate::pipeline::Pipeline::new(prep, HistGradientBoostingClassifier::new())
            .sampler(crate::preprocess::RandomOverSampler::new());
        grid_as_alone(
            pipe,
            (&many, "rare"),
            [
                ("learning_rate", vec![json!(0.1), json!(0.3)]),
                ("max_iter", rounds()),
            ],
        );
    }

    #[test]
    fn one_pass_serves_every_alpha() {
        use crate::models::*;
        let alphas = [json!(0.0), json!(1e-14), json!(0.1), json!(1.0), json!(1e4)];
        // Ridge's one eigendecomposition agrees to rounding; the others solve as alone.
        searched_as_alone(Ridge::new(), "y", "alpha", &alphas, (true, 1e-13));
        searched_as_alone(
            Ridge::new().fit_intercept(false),
            "y",
            "alpha",
            &alphas,
            (true, 1e-13),
        );
        searched_as_alone(
            Ridge::new().positive(true),
            "y",
            "alpha",
            &alphas,
            (true, 0.0),
        );
        searched_as_alone(Lasso::new(), "y", "alpha", &alphas[1..], (true, 0.0));
        searched_as_alone(
            Lasso::new().warm_start(true),
            "y",
            "alpha",
            &alphas[1..],
            (true, 0.0),
        );
        searched_as_alone(ElasticNet::new(), "y", "alpha", &alphas[1..], (true, 0.0));
        let prep = crate::preprocess::ColumnTransformer::new().add(
            "num",
            &["a", "b", "c"],
            crate::steps![crate::preprocess::StandardScaler::new()],
        );
        searched_as_alone(
            crate::pipeline::Pipeline::new(prep, Ridge::new()),
            "y",
            "alpha",
            &alphas,
            (true, 1e-13),
        );
        assert_eq!(LinearRegression::new().shared_setting(400), None);
    }

    /// Equal columns, and sizes 1e10 apart: where one eigendecomposition is not enough, the
    /// alpha is solved alone, so the coefficients stay those of a fit.
    #[test]
    fn a_shared_ridge_keeps_the_answers_on_hard_columns() {
        use crate::models::Ridge;
        let ds: Dataset = table().drop(&["class"]);
        let (a, b): (Vec<f64>, Vec<f64>) = (ds.to_list("a"), ds.to_list("b"));
        let of = |v: &[f64], by: f64| v.iter().map(|v| v * by).collect::<Vec<f64>>();
        let c: Vec<f64> = ds.to_list("c");
        let sized = |by: f64| {
            Dataset::new(polars::df!("s" => of(&a, 1e-1), "t" => of(&b, by), "u" => of(&c, by.sqrt()), "y" => ds.to_list("y")).unwrap(), "")
        };
        let twice = Dataset::new(
            polars::df!("s" => &a, "t" => &a, "u" => &b, "y" => ds.to_list("y")).unwrap(),
            "",
        );
        let alphas = [
            json!(0.0),
            json!(1e-12),
            json!(1e-3),
            json!(1.0),
            json!(1e3),
            json!(1e6),
            json!(1e9),
        ];
        for rows in [sized(1e9), sized(1e7), sized(1e5), sized(1e3), twice] {
            let settings: Vec<Value> = candidates(&Ridge::new(), "alpha", &alphas);
            let mut scores: Vec<f64> = Vec::new();
            Ridge::new()
                .try_train_each(&settings, &rows, "y", &mut |_, evaluate| {
                    scores.push(evaluate(&rows, "neg_mean_squared_error").unwrap())
                })
                .unwrap();
            for (params, got) in settings.iter().zip(scores) {
                let mut alone = Ridge::new();
                alone.try_set_params(params.clone()).unwrap();
                alone.try_train(&rows, "y").unwrap();
                let want: f64 = alone
                    .try_evaluate(&rows, "y", "neg_mean_squared_error")
                    .unwrap();
                assert!(
                    (got - want).abs() <= 1e-10 * want.abs(),
                    "{params}: {got} against {want}"
                );
            }
        }
    }

    #[test]
    fn a_shared_training_that_fails_leaves_each_candidate_its_own() {
        use crate::models::AdaBoostClassifier;
        // Votes past f64::MAX add up to inf from the second round on: one round alone fits.
        let ds: Dataset = table().drop(&["y"]);
        let model = AdaBoostClassifier::new().learning_rate(1e308);
        let mut search = GridSearchCV::new(model.clone())
            .param_grid("n_estimators", [1, 5])
            .cv(3);
        search.fit(&ds, "class");
        for (c, n) in [1, 5].into_iter().enumerate() {
            let alone: Vec<f64> =
                try_cross_val_score(&model.clone().n_estimators(n), &ds, "class", 3, "")
                    .unwrap_or(vec![f64::NAN; 3]);
            for (f, want) in alone.iter().enumerate() {
                let got: f64 = search.cv_results_.to_list(&format!("split{f}_test_score"))[c];
                assert!(
                    got == *want || (got.is_nan() && want.is_nan()),
                    "{n} rounds, fold {f}: {got} against {want}"
                );
            }
        }
    }

    #[test]
    fn the_longest_fits_start_first() {
        let leaves = |rounds: usize, leaves: Value| json!({ "n_estimators": rounds, "max_leaf_nodes": leaves });
        assert!(work(&leaves(500, Value::Null)) > work(&leaves(100, Value::Null)));
        assert!(work(&leaves(100, Value::Null)) > work(&leaves(100, json!(8))));
        assert!(work(&json!({ "max_depth": 9 })) > work(&json!({ "max_depth": 2 })));
        let bag = |rounds: usize| json!({ "n_estimators": 10, "estimator": { "params": leaves(rounds, Value::Null) } });
        assert!(work(&bag(500)) > work(&bag(100)));
        // One worker starts the jobs in the order it is given.
        let started = std::sync::Mutex::new(Vec::new());
        run_jobs(5, Some(1), |i| {
            started.lock().unwrap().push(i);
            Ok(())
        })
        .unwrap();
        assert_eq!(started.into_inner().unwrap(), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_setting_path_nests_at_any_depth() {
        assert_eq!(pointer("max_depth"), "/max_depth");
        assert_eq!(
            pointer("estimator__estimator__max_depth"),
            "/estimator/params/estimator/params/max_depth"
        );
    }

    #[test]
    fn a_setting_name_with_a_slash_or_tilde_is_set_as_written() {
        // A stack's models are named by the user; `pointer` escapes them, `set` must undo it.
        let mut params: Value = serde_json::json!({ "lr/v2": 1, "a~b": 1, "plain": 1 });
        for name in ["lr/v2", "a~b", "plain", "new/one"] {
            assert!(set(&mut params, name, serde_json::json!(7)));
        }
        assert_eq!(
            params,
            serde_json::json!({ "lr/v2": 7, "a~b": 7, "plain": 7, "new/one": 7 })
        );
    }

    #[test]
    fn fold_means_past_f64_max_still_rank() {
        let (a, b) = (
            mean_std(&[-1e308, -1e308]),
            mean_std(&[-9.801e307, -9.801e307]),
        );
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
        let lasso = || {
            crate::models::Lasso::new()
                .alpha(0.01)
                .max_iter(1)
                .warm_start(true)
        };
        let cold: Vec<f64> = cross_val_score(&lasso(), &ds, "y", 3, "");
        let mut fitted = lasso();
        fitted.fit(&ds, "y");
        let first: Vec<f64> = fitted.coef_.clone();
        assert_eq!(cross_val_score(&fitted, &ds, "y", 3, ""), cold);
        let oof = |m: &crate::models::Lasso| {
            crate::models::cross_val_predict(m, &ds, "y", 3, "predict").to_list("y")
        };
        assert_eq!(oof(&fitted), oof(&lasso()));
        let pipe = |m| {
            crate::pipeline::Pipeline::new(
                crate::preprocess::ColumnTransformer::new().remainder("passthrough"),
                m,
            )
        };
        let mut fitted_pipe = pipe(lasso());
        fitted_pipe.fit(&ds, "y");
        assert_eq!(cross_val_score(&fitted_pipe, &ds, "y", 3, ""), cold);
        let mut search = GridSearchCV::new(fitted.clone())
            .param_grid("alpha", [0.01])
            .cv(3);
        search.fit(&ds, "y");
        assert_eq!(
            search.cv_results_.to_list("mean_test_score")[0],
            cold.iter().sum::<f64>() / 3.0
        );
        // The user's own second fit still goes on from the first.
        fitted.fit(&ds, "y");
        assert_ne!(fitted.coef_, first);
    }

    #[test]
    fn a_search_refuses_what_a_setter_refuses() {
        let ds: Dataset = table();
        let bad = GridSearchCV::new(crate::models::Ridge::new())
            .param_grid("alpha", [-1.0])
            .try_fit(&ds, "y");
        assert!(
            matches!(
                bad,
                Err(ModelError::InvalidSetting {
                    setting: "alpha",
                    ..
                })
            ),
            "{bad:?}"
        );
        let mut zero =
            GridSearchCV::new(crate::models::Ridge::new()).param_grid("alpha", [0.0, 1.0]);
        zero.try_fit(&ds, "y").unwrap();
        // A loaded file or a search goes through `try_set_params`, which checks too.
        let mut tree: DecisionTreeClassifier = DecisionTreeClassifier::new();
        let mut params: Value = tree.params();
        params["min_samples_leaf"] = json!(0);
        assert!(tree.try_set_params(params).is_err_and(|e| {
            format!("{e:?}").starts_with(r#"InvalidSetting { setting: "min_samples_leaf""#)
        }));
    }

    #[test]
    fn a_setting_left_out_at_its_default_is_still_searched() {
        // `splitter` is not in `params()` while it is "best".
        let grid = |m: DecisionTreeClassifier| {
            GridSearchCV::new(m).param_grid("splitter", ["best", "random"])
        };
        let plain = grid(DecisionTreeClassifier::new());
        let random = grid(DecisionTreeClassifier::new().splitter("random"));
        let picked = |s: &GridSearchCV<DecisionTreeClassifier>| -> Vec<Value> {
            s.candidates()
                .unwrap()
                .iter()
                .map(|(p, _)| p.get("splitter").cloned().unwrap_or(json!("best")))
                .collect()
        };
        assert_eq!(picked(&plain), [json!("best"), json!("random")]);
        assert_eq!(picked(&plain), picked(&random));
        let unknown = std::panic::catch_unwind(|| {
            grid(DecisionTreeClassifier::new()).param_grid("splittr", ["random"])
        });
        assert!(
            unknown
                .err()
                .unwrap()
                .downcast_ref::<String>()
                .is_some_and(|m| m.contains("splittr"))
        );
    }

    #[test]
    fn every_setting_left_out_of_params_can_be_searched() {
        use crate::models::{
            BaggingRegressor, CatBoostRegressor, HistGradientBoostingRegressor, LGBMRegressor,
            LogisticRegression, XGBRegressor,
        };
        /// Searches `name` over `values` on a default model, and checks that each value, set as
        /// a grid sets it, comes back from `params()`, or is left out as the default.
        fn searched<M: Model + Clone + Send + Sync>(
            model: M,
            target: &str,
            name: &str,
            values: [Value; 2],
        ) {
            let ds: Dataset = table().drop(&[if target == "y" { "class" } else { "y" }]);
            assert!(
                model.params().pointer(&pointer(name)).is_none(),
                "{name} is in params(): nothing to check"
            );
            let mut grid = GridSearchCV::new(model.clone())
                .param_grid(name, values.clone())
                .cv(2);
            grid.try_fit(&ds, target)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                grid.cv_results_
                    .to_list("mean_test_score")
                    .iter()
                    .all(|s| s.is_finite()),
                "{name}"
            );
            let [a, b]: [Value; 2] = std::array::from_fn(|i| {
                let (mut params, mut copy): (Value, M) = (model.params(), model.clone());
                assert!(set(&mut params, name, values[i].clone()));
                copy.try_set_params(params).unwrap();
                copy.params()
            });
            assert_ne!(a, b, "{name}: both values gave one model");
            let mut random = RandomizedSearchCV::new(model)
                .param_distributions(name, values)
                .n_iter(2)
                .cv(2);
            random
                .try_fit(&ds, target)
                .unwrap_or_else(|e| panic!("{name}, random: {e}"));
        }
        let three = || HistGradientBoostingRegressor::new().max_iter(3);
        searched(
            LogisticRegression::new(),
            "class",
            "class_weight",
            [Value::Null, json!("balanced")],
        );
        searched(
            DecisionTreeRegressor::new(),
            "y",
            "monotonic_cst",
            [json!({}), json!({"a": 1})],
        );
        searched(three(), "y", "monotonic_cst", [json!({}), json!({"a": 1})]);
        searched(
            three(),
            "y",
            "interaction_cst",
            [Value::Null, json!([["a", "b"], ["c"]])],
        );
        searched(
            BaggingRegressor::new(DecisionTreeRegressor::new()).n_estimators(2),
            "y",
            "estimator__monotonic_cst",
            [json!({}), json!({"a": 1})],
        );
        searched(
            XGBRegressor::new().n_estimators(5),
            "y",
            "rate_drop",
            [json!(0.0), json!(0.5)],
        );
        searched(
            LGBMRegressor::new().n_estimators(5),
            "y",
            "boosting_type",
            [json!("gbdt"), json!("dart")],
        );
        searched(
            LGBMRegressor::new().n_estimators(5).boosting_type("dart"),
            "y",
            "drop_rate",
            [json!(0.1), json!(0.9)],
        );
        searched(
            LGBMRegressor::new().n_estimators(12),
            "y",
            "data_sample_strategy",
            [json!("bagging"), json!("goss")],
        );
        searched(
            CatBoostRegressor::new().iterations(3),
            "y",
            "monotone_constraints",
            [json!({}), json!({"a": 1})],
        );
    }

    #[test]
    fn the_folds_are_scikit_learn_s() {
        let ds: Dataset = table();
        // KFold(4) of 10 rows: 3, 3, 2, 2.
        let small: Dataset = Dataset::new(ds.dataframe().slice(0, 10), "");
        let tests = |folds: Vec<Fold>| -> Vec<Vec<polars::prelude::IdxSize>> {
            folds.into_iter().map(|(_, test)| test).collect()
        };
        let plain: Vec<Vec<polars::prelude::IdxSize>> =
            tests(Cv::from(4).folds(&small, "y", false).unwrap());
        assert_eq!(
            plain,
            [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7], vec![8, 9]]
        );
        // StratifiedKFold(5): each fold has 1/5 of each class, and the classes keep their
        // order of rows.
        let folds: Vec<Vec<polars::prelude::IdxSize>> =
            tests(Cv::from(5).folds(&ds, "class", true).unwrap());
        let class: Vec<f64> = ds.to_list("class");
        for fold in &folds {
            let counts: Vec<usize> = (0..3)
                .map(|c| {
                    fold.iter()
                        .filter(|r| class[**r as usize] == f64::from(c))
                        .count()
                })
                .collect();
            assert!(
                counts
                    .iter()
                    .zip([114, 159, 127])
                    .all(|(n, all)| n * 5 >= all - 4 && n * 5 <= all + 4),
                "{counts:?}"
            );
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
        let want = [
            0.799044245944894,
            0.7920710902940862,
            0.7543263436561034,
            0.8071541539866278,
        ];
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
        assert_eq!(
            results.to_list("param_alpha"),
            [0.01, 0.01, 0.1, 0.1, 1.0, 1.0]
        );
        assert_eq!(
            results.to_list("param_l1_ratio"),
            [0.2, 0.8, 0.2, 0.8, 0.2, 0.8]
        );
        let want = [
            0.9879443332933526,
            0.9879443714862834,
            0.9878985553471263,
            0.9879062440977485,
            0.9842764387290763,
            0.9841011489902453,
        ];
        assert_close(&results.to_list("mean_test_score"), &want, 1e-9);
        assert_eq!(
            results.to_list("rank_test_score"),
            [2.0, 1.0, 4.0, 3.0, 5.0, 6.0]
        );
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
        assert!(
            rmse.score(&ds, "y") < 0.0,
            "score uses the scorer: a negated error"
        );
    }

    #[test]
    fn a_search_reaches_the_settings_of_a_model_inside_another() {
        let ds: Dataset = table().drop(&["y"]);
        let mut search =
            GridSearchCV::new(crate::models::AdaBoostClassifier::new().n_estimators(3))
                .param_grid("estimator__max_depth", [1, 3])
                .cv(3)
                .scoring("neg_log_loss");
        search.fit(&ds, "class");
        assert_eq!(
            search.cv_results_.to_list("param_estimator__max_depth"),
            [1.0, 3.0]
        );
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
        let listed: &str =
            "max_dept (the settings of DecisionTreeClassifier are criterion, max_bins, max_depth";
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
            let mut search = search
                .param_grid("max_depth", [1, 2, 3, 4])
                .param_grid("criterion", ["gini", "entropy"]);
            search.try_train(&ds, "class").unwrap();
            (
                search.cv_results_.to_list("mean_test_score"),
                search.best_params_,
            )
        };
        let all = scores(GridSearchCV::new(DecisionTreeClassifier::new()));
        assert_eq!(
            scores(GridSearchCV::new(DecisionTreeClassifier::new()).n_jobs(1)),
            all
        );
        assert_eq!(
            scores(GridSearchCV::new(DecisionTreeClassifier::new()).n_jobs(2)),
            all
        );
        let params: Value = GridSearchCV::new(DecisionTreeClassifier::new())
            .n_jobs(2)
            .params();
        assert_eq!(params["n_jobs"], 2);
    }

    /// `table()` without `class`, whose `y` the regressors below learn.
    fn numbers() -> Dataset {
        table().drop(&["class"])
    }

    #[test]
    fn several_scorers_and_train_scores_match_scikit_learn() {
        // GridSearchCV(ElasticNet(), {"alpha": [.01, 1.]}, cv=3, scoring=["r2",
        // "neg_mean_absolute_error"], refit="neg_mean_absolute_error", return_train_score=True)
        let ds: Dataset = numbers();
        let mut search = GridSearchCV::new(ElasticNet::new())
            .param_grid("alpha", [0.01, 1.0])
            .cv(3)
            .scoring(["r2", "neg_mean_absolute_error"])
            .refit("neg_mean_absolute_error")
            .return_train_score(true);
        search.fit(&ds, "y");
        let got = |name: &str| search.cv_results_.to_list(name);
        for (name, want) in [
            ("mean_test_r2", [0.9879333982983658, 0.9841259580821194]),
            ("mean_train_r2", [0.9882252216528973, 0.9844511641942016]),
            (
                "mean_test_neg_mean_absolute_error",
                [-0.8201106141411841, -0.9021605121923973],
            ),
            (
                "mean_train_neg_mean_absolute_error",
                [-0.807650010090056, -0.8915400349435991],
            ),
            (
                "std_train_r2",
                [6.302177797455508e-05, 0.00013736703857976091],
            ),
            ("split2_train_r2", [0.9882925863186166, 0.9845801214990241]),
            ("rank_test_r2", [1.0, 2.0]),
        ] {
            assert_close(&got(name), &want, 1e-6);
        }
        assert_eq!(search.best_index_, 0);
        assert_close(
            &[search.best_score_, search.score(&ds, "y")],
            &[-0.8201106141411841, -0.8103638795419101],
            1e-6,
        );
        assert!(
            !search
                .cv_results_
                .columns()
                .contains(&"mean_test_score".to_string())
        );
        // Its settings read back whole.
        let mut again = GridSearchCV::new(ElasticNet::new());
        again.try_set_params(search.params()).unwrap();
        assert_eq!(again.params(), search.params());
    }

    #[test]
    fn several_scorers_need_to_know_which_one_picks_the_best() {
        let ds: Dataset = numbers();
        let search = || {
            GridSearchCV::new(ElasticNet::new())
                .param_grid("alpha", [0.01, 1.0])
                .cv(3)
                .scoring(["r2", "neg_mean_squared_error"])
        };
        assert!(matches!(
            search().try_fit(&ds, "y"),
            Err(ModelError::InvalidSetting {
                setting: "refit",
                ..
            })
        ));
        assert!(matches!(
            search().refit("neg_log_loss").try_fit(&ds, "y"),
            Err(ModelError::InvalidSetting {
                setting: "refit",
                ..
            })
        ));
        let mut none = search().refit(false);
        none.fit(&ds, "y");
        // scikit-learn: no best_params_, best_score_ or best_index_ then.
        assert!(
            none.best_estimator_.is_none()
                && none.best_params_.is_null()
                && none.best_score_.is_nan()
        );
        assert!(
            Scoring::from(["r2", "r2"]).check().is_err()
                && Scoring::Several(vec![]).check().is_err()
        );
    }

    #[test]
    fn a_list_of_grids_matches_scikit_learn() {
        // GridSearchCV(ElasticNet(), [{"alpha": [.01, 1.]}, {"l1_ratio": [.2, .8], "alpha": [.1]}], cv=3)
        let ds: Dataset = numbers();
        let mut search = GridSearchCV::new(ElasticNet::new())
            .param_grid("alpha", [0.01, 1.0])
            .next_grid()
            .param_grid("l1_ratio", [0.2, 0.8])
            .param_grid("alpha", [0.1])
            .cv(3);
        search.fit(&ds, "y");
        let want: [f64; 4] = [
            0.9879333982983658,
            0.9841259580821194,
            0.9878805588338716,
            0.9878889422259984,
        ];
        assert_close(&search.cv_results_.to_list("mean_test_score"), &want, 1e-6);
        assert_eq!(
            search.cv_results_.isna().to_list("param_l1_ratio"),
            [1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            (search.best_index_, &search.best_params_),
            (0, &json!({ "alpha": 0.01 }))
        );
        let mut again = GridSearchCV::new(ElasticNet::new());
        again.try_set_params(search.params()).unwrap();
        assert_eq!(again.params(), search.params());
    }

    #[test]
    fn a_plain_search_keeps_the_params_it_had() {
        // The run ids and saved searches of before a search could have several scorers or grids.
        let search = GridSearchCV::new(DecisionTreeRegressor::new())
            .param_grid("max_depth", [1, 2])
            .scoring("r2");
        let params: Value = search.params();
        let keys: Vec<&String> = params.as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            [
                "cv",
                "estimator",
                "n_jobs",
                "param_grid",
                "refit",
                "scoring"
            ]
        );
        assert_eq!(
            (&params["param_grid"], &params["refit"], &params["scoring"]),
            (&json!({ "max_depth": [1, 2] }), &json!(true), &json!("r2"))
        );
    }

    #[test]
    fn a_random_search_draws_and_scores_as_scikit_learn() {
        // RandomizedSearchCV(ElasticNet(), {"alpha": loguniform(1e-3, 1e1), "l1_ratio":
        // uniform(0.1, 0.8), "max_iter": randint(50, 500)}, n_iter=5, cv=3, random_state=7)
        let ds: Dataset = numbers();
        let mut search = RandomizedSearchCV::new(ElasticNet::new())
            .param_distributions("max_iter", Distribution::randint(50, 500))
            .param_distributions("alpha", Distribution::loguniform(1e-3, 1e1))
            .param_distributions("l1_ratio", Distribution::uniform(0.1, 0.8))
            .n_iter(5)
            .random_state(7)
            .cv(3);
        search.fit(&ds, "y");
        let got = |name: &str| search.cv_results_.to_list(name);
        let alphas: [f64; 5] = [
            0.0020194502448102293,
            8.182605026162982,
            0.142555337175474,
            0.04758705642828485,
            2.9867978692224564,
        ];
        let ratios: [f64; 5] = [
            0.7239350337920917,
            0.46446793066256953,
            0.5008963709279504,
            0.11272828876902158,
            0.3646713994797536,
        ];
        let scores: [f64; 5] = [
            0.9879341356337376,
            0.901441526740435,
            0.9878370749458599,
            0.9879205800158846,
            0.9662788094872695,
        ];
        assert_close(&got("param_alpha"), &alphas, 1e-13);
        assert_close(&got("param_l1_ratio"), &ratios, 1e-15);
        assert_eq!(got("param_max_iter"), [117.0, 235.0, 416.0, 118.0, 50.0]);
        assert_close(&got("mean_test_score"), &scores, 1e-6);
        assert_eq!(search.best_index_, 0);
        let mut again = RandomizedSearchCV::new(ElasticNet::new());
        again.try_set_params(search.params()).unwrap();
        assert_eq!(again.params(), search.params());
        again.fit(&ds, "y");
        assert_eq!(
            again.cv_results_.to_list("param_alpha"),
            search.cv_results_.to_list("param_alpha")
        );
    }

    #[test]
    fn a_random_search_over_lists_repeats_nothing() {
        // {"max_depth": [1..6], "min_samples_leaf": [1, 5, 10]}, n_iter=6, random_state=42
        let search = || {
            RandomizedSearchCV::new(DecisionTreeRegressor::new())
                .param_distributions("max_depth", [1, 2, 3, 4, 5, 6])
                .param_distributions("min_samples_leaf", [1, 5, 10])
        };
        let drawn = |search: RandomizedSearchCV<DecisionTreeRegressor>| -> Vec<(i64, i64)> {
            let chosen = search
                .candidates()
                .unwrap()
                .into_iter()
                .map(|(_, chosen)| chosen);
            chosen
                .map(|c| {
                    (
                        c["max_depth"].as_i64().unwrap(),
                        c["min_samples_leaf"].as_i64().unwrap(),
                    )
                })
                .collect()
        };
        assert_eq!(
            drawn(search().n_iter(6)),
            [(1, 1), (1, 5), (3, 10), (2, 10), (2, 1), (5, 5)]
        );
        // More than the grid holds: all of it, each combination once.
        let mut all: Vec<(i64, i64)> = drawn(search().n_iter(100));
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 18);
    }

    #[test]
    fn a_random_search_over_several_sets_draws_as_scikit_learn() {
        // [{"max_depth": randint(1, 9)}, {"max_leaf_nodes": [3, 5, 9]}], n_iter=6, random_state=3
        let search = RandomizedSearchCV::new(DecisionTreeRegressor::new())
            .param_distributions("max_depth", Distribution::randint(1, 9))
            .next_grid()
            .param_distributions("max_leaf_nodes", [3, 5, 9])
            .n_iter(6)
            .random_state(3);
        let chosen: Vec<Value> = search
            .candidates()
            .unwrap()
            .into_iter()
            .map(|(_, chosen)| chosen)
            .collect();
        let (depth, leaves) = (
            |d: i64| json!({ "max_depth": d }),
            |n: i64| json!({ "max_leaf_nodes": n }),
        );
        assert_eq!(
            chosen,
            [
                depth(1),
                leaves(3),
                depth(1),
                leaves(5),
                leaves(9),
                leaves(5)
            ]
        );
    }

    #[test]
    fn index_samples_are_scikit_learns_by_each_method() {
        // sklearn.utils.random.sample_without_replacement(n, k, random_state=42)
        let draw = |total: u64, n: u64| without_replacement(total, n, &mut Mt19937::new(42));
        for (total, n) in [
            (1u64, 1u64),
            (5, 5),
            (100, 100),
            (1_000_000, 10),
            (200, 199),
            (50, 20),
        ] {
            let mut picks: Vec<u64> = draw(total, n);
            assert!(picks.iter().all(|i| *i < total));
            picks.sort_unstable();
            picks.dedup();
            assert_eq!(picks.len() as u64, n, "{n} of {total}");
        }
        assert_eq!(draw(1_000_000, 4), [121958, 671155, 131932, 365838]);
        assert_eq!(draw(5, 5), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_range_that_holds_nothing_is_refused() {
        for bad in [
            Distribution::Uniform(0.0, 0.0),
            Distribution::LogUniform(0.0, 1.0),
            Distribution::LogUniform(2.0, 1.0),
            Distribution::RandInt(3, 3),
            Distribution::Values(vec![]),
        ] {
            assert!(bad.check("alpha").is_err(), "{bad:?}");
        }
        // A grid takes lists: a range there comes from a file written by hand.
        let mut params: Value = GridSearchCV::new(ElasticNet::new())
            .param_grid("alpha", [1.0])
            .params();
        params["param_grid"]["alpha"] = json!({ "uniform": [0.0, 1.0] });
        assert!(
            GridSearchCV::new(ElasticNet::new())
                .try_set_params(params)
                .is_err()
        );
        // The widest range of whole numbers does not overflow.
        let wide: Distribution = Distribution::randint(i64::MIN, i64::MAX);
        assert!(wide.draw(&mut Mt19937::new(1)).is_i64());
    }

    #[test]
    fn a_fold_that_fails_scores_error_score_as_in_scikit_learn() {
        // x = (i * 7) % 40, less 15 in the first 10 rows, which are all of class a: KFold(4) trains
        // the first fold on b alone. LogisticRegression(tol=1e-10), KFold(4), scoring="accuracy".
        let x: Vec<f64> = (0..40)
            .map(|i| f64::from(i * 7 % 40) - if i < 10 { 15.0 } else { 0.0 })
            .collect();
        let y: Vec<&str> = (0..40).map(|i| if i < 10 { "a" } else { "b" }).collect();
        let ds: Dataset = Dataset::new(polars::df!("x" => x, "y" => y).unwrap(), "");
        let model = crate::models::LogisticRegression::new().tol(1e-10);
        let folds = || crate::models::KFold::new().n_splits(4);
        let scores: Vec<f64> = cross_val_score(&model, &ds, "y", folds(), "accuracy");
        assert!(scores[0].is_nan());
        assert_eq!(scores[1..], [0.9, 0.8, 0.9]);

        let search = || {
            GridSearchCV::new(model.clone())
                .param_grid("C", [0.01, 1.0])
                .cv(folds())
                .scoring(["accuracy", "balanced_accuracy"])
                .refit("accuracy")
                .return_train_score(true)
        };
        let mut nan = search();
        nan.fit(&ds, "y");
        let column = |s: &GridSearchCV<crate::models::LogisticRegression>, name: &str| {
            s.cv_results_.to_list(name)
        };
        assert!(
            column(&nan, "mean_test_accuracy")
                .iter()
                .chain(&column(&nan, "split0_train_accuracy"))
                .all(|v| v.is_nan())
        );
        assert_eq!(column(&nan, "split3_test_accuracy"), [1.0, 0.9]);
        assert_eq!(
            (column(&nan, "rank_test_accuracy"), nan.best_index_),
            (vec![1.0, 1.0], 0)
        );
        assert!(nan.best_score_.is_nan());
        let warnings: Vec<String> = crate::error::take_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("the first, not a winner")),
            "{warnings:?}"
        );

        let mut zero = search().error_score(0.0);
        zero.fit(&ds, "y");
        assert_close(&column(&zero, "mean_test_accuracy"), &[0.675, 0.65], 1e-15);
        assert_close(
            &column(&zero, "std_test_accuracy"),
            &[0.3960744879438715, 0.3774917217635375],
            1e-15,
        );
        assert_close(
            &column(&zero, "mean_train_accuracy"),
            &[0.5916666666666667, 0.5833333333333334],
            1e-15,
        );
        assert_close(
            &column(&zero, "mean_train_balanced_accuracy"),
            &[0.55625, 0.55625],
            1e-15,
        );
        assert_eq!(
            (column(&zero, "rank_test_accuracy"), zero.best_index_),
            (vec![1.0, 2.0], 0)
        );

        // "raise": the first failure, also with a cap on the fits at once.
        assert!(search().error_score("raise").try_fit(&ds, "y").is_err());
        assert!(
            search()
                .error_score("raise")
                .n_jobs(1)
                .try_fit(&ds, "y")
                .is_err()
        );
        // The settings survive their JSON, and the default adds no key.
        for (set, text) in [
            (search(), None),
            (search().error_score(f64::NEG_INFINITY), Some("-inf")),
            (search().error_score("raise"), Some("raise")),
        ] {
            let params: Value = set.params();
            assert_eq!(params.get("error_score").and_then(Value::as_str), text);
            let mut back = search();
            back.try_set_params(params.clone()).unwrap();
            assert_eq!(back.params(), params);
        }
        assert!(ErrorScore::try_from("rais").is_err());
        // A scorer that fits no fold is an error, not a table of NaN.
        assert!(try_cross_val_score(&model, &ds, "y", folds(), "r2").is_err());
    }

    /// scikit-learn 1.9.1: analysis/2026-12-22/new-features/folds_parity.py.
    #[test]
    fn a_validation_curve_is_scikit_learn_s() {
        use crate::models::{LinearRegression, RepeatedKFold, ShuffleSplit, TimeSeriesSplit};
        let i: Vec<i64> = (0..60).collect();
        let a: Vec<f64> = i.iter().map(|i| (i * 7 % 11) as f64).collect();
        let b: Vec<f64> = i.iter().map(|i| (i * 5 % 13) as f64).collect();
        let y: Vec<f64> = i
            .iter()
            .map(|i| (2 * (i * 7 % 11) - i * 5 % 13 + i % 4) as f64)
            .collect();
        let class: Vec<&str> = y
            .iter()
            .map(|y| if *y > 6.0 { "hi" } else { "lo" })
            .collect();
        let ds: Dataset = Dataset::new(
            polars::df!("a" => a, "b" => b, "y" => y, "class" => class).unwrap(),
            "",
        );
        let close = |got: &[Vec<f64>], want: &[&[f64]]| {
            assert_eq!(got.len(), want.len());
            got.iter()
                .zip(want)
                .for_each(|(got, want)| assert_close(got, want, 1e-12));
        };
        let numbers: Dataset = ds.drop(&["class"]);
        let curve = |cv: Cv| {
            validation_curve(
                &LinearRegression::new(),
                &numbers,
                "y",
                "fit_intercept",
                [true, false],
                cv,
                "r2",
            )
        };
        let (train, test) = curve(5.into());
        close(
            &train,
            &[
                &[
                    0.9781714435521947,
                    0.9811977180781692,
                    0.9800071257728011,
                    0.9739289649000761,
                    0.979050238475869,
                ],
                &[
                    0.9719402449583445,
                    0.9767516693843616,
                    0.9758790276436855,
                    0.968085986375547,
                    0.973842719716401,
                ],
            ],
        );
        close(
            &test,
            &[
                &[
                    0.9794349825492342,
                    0.9530670178349722,
                    0.9702036941160624,
                    0.9850253127456924,
                    0.9764420860099604,
                ],
                &[
                    0.9790035678344893,
                    0.9421975812640935,
                    0.9598055157109332,
                    0.9813574991743215,
                    0.9719151113685374,
                ],
            ],
        );
        let (_, test) = curve(ShuffleSplit::new().n_splits(3).test_size(0.25).into());
        close(
            &test,
            &[
                &[0.9791904857686097, 0.9711503956977035, 0.9870988243008363],
                &[0.9816307423005419, 0.9640412572148211, 0.9833752186208913],
            ],
        );
        let (_, test) = curve(TimeSeriesSplit::new().n_splits(3).into());
        close(
            &test,
            &[
                &[0.9397516198889873, 0.9812832645513175, 0.9817816784023214],
                &[0.9219263256941239, 0.977967345022505, 0.9782822265032519],
            ],
        );
        let cv = RepeatedKFold::new().n_splits(3).n_repeats(2);
        let (train, test) = validation_curve(
            &DecisionTreeClassifier::new(),
            &ds.drop(&["y"]),
            "class",
            "max_depth",
            [1, 2],
            cv,
            "accuracy",
        );
        close(
            &train,
            &[
                &[0.875, 0.9, 0.875, 0.9, 0.925, 0.85],
                &[0.95, 0.9, 0.875, 0.9, 0.925, 0.85],
            ],
        );
        close(
            &test,
            &[
                &[0.9, 0.75, 0.9, 0.75, 0.8, 0.85],
                &[0.7, 0.6, 0.9, 0.7, 0.75, 0.85],
            ],
        );
        // One value whose fits all fail scores NaN; a name or a value the model can't take is an error.
        let bad = |name: &str| {
            try_validation_curve(&LinearRegression::new(), &numbers, "y", name, [true], 3, "")
        };
        assert!(matches!(
            bad("alpha"),
            Err(ModelError::InvalidSetting { .. })
        ));
        let none = try_validation_curve(
            &LinearRegression::new(),
            &numbers,
            "y",
            "fit_intercept",
            Vec::<bool>::new(),
            3,
            "",
        );
        assert!(matches!(
            none,
            Err(ModelError::InvalidSetting {
                setting: "param_range",
                ..
            })
        ));
    }

    #[test]
    fn a_learning_curve_matches_scikit_learn() {
        // learning_curve(Ridge(), X, y, cv=4, scoring="r2")
        let (sizes, train, test) = learning_curve(
            &crate::models::Ridge::new(),
            &numbers(),
            "y",
            TrainSizes::default(),
            4,
            "r2",
        );
        assert_eq!(sizes, [30, 97, 165, 232, 300]);
        assert_close(
            &train[0],
            &[
                0.986883345291812,
                0.9904544676332471,
                0.9904544676332471,
                0.9904544676332471,
            ],
            1e-12,
        );
        assert_close(
            &train[4],
            &[
                0.9879824222301876,
                0.9884907085383775,
                0.9882820922938551,
                0.9880618821995192,
            ],
            1e-12,
        );
        assert_close(
            &test[0],
            &[
                0.9868811843870772,
                0.9846579013138,
                0.9877124533249504,
                0.9855078506652055,
            ],
            1e-12,
        );
        assert_close(
            &test[4],
            &[
                0.9886862071903524,
                0.9870295068332191,
                0.9876518293593444,
                0.9883997095374929,
            ],
            1e-12,
        );
        // Stratified folds: LogisticRegression, cv=3, train_sizes=[50, 200], scoring="neg_log_loss"
        let ds: Dataset = table().drop(&["y"]);
        let model = crate::models::LogisticRegression::new().tol(1e-10);
        let (sizes, train, test) =
            learning_curve(&model, &ds, "class", [50, 200], 3, "neg_log_loss");
        assert_eq!(sizes, [50, 200]);
        assert_close(
            &train[0],
            &[
                -0.9096736603379658,
                -0.8858202743398707,
                -0.8858202743398707,
            ],
            1e-8,
        );
        assert_close(
            &test[1],
            &[
                -0.9060846781595058,
                -0.9052379458568345,
                -0.9124723509886149,
            ],
            1e-8,
        );
    }

    #[test]
    fn a_learning_curve_scores_nan_where_the_first_rows_hold_one_class() {
        let y: Vec<&str> = (0..40).map(|i| if i < 20 { "a" } else { "b" }).collect();
        let ds: Dataset = Dataset::new(
            polars::df!("x" => (0..40).map(f64::from).collect::<Vec<f64>>(), "y" => y).unwrap(),
            "",
        );
        let model = crate::models::LogisticRegression::new();
        let (_, train, test) = learning_curve(&model, &ds, "y", [4, 30], 4, "accuracy");
        assert!(train[0].iter().chain(&test[0]).all(|s| s.is_nan()));
        assert!(train[1].iter().chain(&test[1]).all(|s| s.is_finite()));
        // Every fit fails: that is the error, not a table of NaN.
        assert!(try_learning_curve(&model, &ds, "y", [4], 4, "accuracy").is_err());
        for bad in [
            TrainSizes::from([0.0]),
            [1.5].into(),
            [31].into(),
            [-1].into(),
            TrainSizes::Counts(vec![]),
        ] {
            assert!(matches!(
                try_learning_curve(&model, &ds, "y", bad, 4, ""),
                Err(ModelError::InvalidSetting {
                    setting: "train_sizes",
                    ..
                })
            ));
        }
    }
}
