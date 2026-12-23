//! [`GaussianNB`] and [`CategoricalNB`]: naive Bayes, one pass over the rows and no settings
//! that need a search. Each feature adds its own log probability to a class's score, as if the
//! features had nothing to do with each other within a class.

use indexmap::IndexMap;
use polars::prelude::{
    ChunkUnique, Column, DataFrame, DataType, IdxCa, IdxSize, NamedFrom, Series,
};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    dataset::Dataset,
    error::OrFatal,
    metadata::models::CachedRun,
    models::{
        Classifier, Model, ModelError, bad_learned, class_labels,
        design::{CHUNK, column, prepared},
        fitted_column,
        hist::{Categories, is_text},
        label_target,
        logistic::softmax,
        rule,
    },
};

/// The most categories of one feature: a year or a code is far below, a row number is not.
const MOST: f64 = 1_000_000.0;

/// Prior probabilities, one per class in sorted order: finite, 0 or more, not all 0.
fn check_priors(setting: &'static str, priors: &[f64], sum: bool) -> Result<(), ModelError> {
    let total: f64 = priors.iter().sum();
    let ok: bool = priors.iter().all(|p| *p >= 0.0)
        && total.is_finite()
        && total > 0.0
        && (!sum || (total - 1.0).abs() <= 1e-5);
    let expected: &str = if sum {
        "a probability for each class, in sorted order, that add up to 1"
    } else {
        "a weight of 0 or more for each class, in sorted order, not all 0"
    };
    rule(ok, setting, format!("{priors:?}"), expected)
}

fn one_per_class(
    setting: &'static str,
    priors: &[f64],
    classes: &[String],
) -> Result<(), ModelError> {
    rule(
        priors.len() == classes.len(),
        setting,
        format!("{} values for the classes {classes:?}", priors.len()),
        "one value per class",
    )
}

/// The score of each row for each class, a row after the other: `add(start, len, sums)` adds the
/// features to the `len` scores of each class of one chunk of rows, a class after the other,
/// which start at the class's log prior. A chunk is a task and writes its own rows.
fn joint(
    rows: usize,
    log_prior: &[f64],
    add: impl Fn(usize, usize, &mut [f64]) + Sync,
) -> Vec<f64> {
    let k: usize = log_prior.len();
    let mut out: Vec<f64> = vec![0.0; rows * k];
    THREAD_POOL.install(|| {
        out.par_chunks_mut(k * CHUNK)
            .enumerate()
            .for_each(|(c, block)| {
                let len: usize = block.len() / k;
                let mut sums: Vec<f64> = log_prior
                    .iter()
                    .flat_map(|p| std::iter::repeat_n(*p, len))
                    .collect();
                add(c * CHUNK, len, &mut sums);
                for (r, row) in block.chunks_mut(k).enumerate() {
                    row.iter_mut()
                        .enumerate()
                        .for_each(|(class, out)| *out = sums[class * len + r]);
                }
            });
    });
    out
}

/// `Classifier` and the parts of `Model` that both types write alike, from `joint_log_proba`.
macro_rules! naive_bayes {
    ($name:ident, $text:literal) => {
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Model for $name {
            fn target(&self) -> Option<&str> {
                self.target.as_deref()
            }

            fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                self.params.check()?;
                self.train(dataset, target)?;
                self.target = Some(target.into());
                Ok(())
            }

            fn params(&self) -> Value {
                serde_json::to_value(&self.params).unwrap_or_default()
            }

            fn learned(&self) -> Value {
                serde_json::to_value(self.to_learned()).unwrap_or_default()
            }

            fn try_load(
                &mut self,
                learned: Value,
                _: &[u8],
                target: &str,
            ) -> Result<(), ModelError> {
                self.set_learned(serde_json::from_value(learned)?)?;
                self.target = Some(target.into());
                Ok(())
            }

            fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
                let next: Self = Self {
                    params: serde_json::from_value(params)?,
                    ..Self::new()
                };
                next.params.check()?;
                self.params = next.params;
                Ok(())
            }

            fn try_evaluate(
                &self,
                dataset: &Dataset,
                target: &str,
                scoring: &str,
            ) -> Result<f64, ModelError> {
                crate::models::evaluate_classifier(self, dataset, target, scoring)
            }

            fn try_predict_method(
                &self,
                dataset: &Dataset,
                method: &str,
            ) -> Result<Dataset, ModelError> {
                crate::models::predict_classifier(self, dataset, method)
            }

            fn is_classifier(&self) -> bool {
                true
            }

            fn run(&self) -> Option<&CachedRun> {
                self.run.as_ref()
            }

            fn set_run(&mut self, run: Option<CachedRun>) {
                self.run = run;
            }

            fn name(&self) -> &'static str {
                $text
            }
        }

        impl $name {
            /// The class with the highest score of each row (the first one on a tie).
            fn labels(&self, joint: &[f64]) -> Result<Series, ModelError> {
                let picks: Vec<IdxSize> = THREAD_POOL.install(|| {
                    joint
                        .par_chunks(self.classes_.len())
                        .map(|row| {
                            (1..row.len())
                                .fold(0, |best, k| if row[k] > row[best] { k } else { best })
                                as IdxSize
                        })
                        .collect()
                });
                let dtype: &DataType = self.dtype.as_ref().unwrap_or(&DataType::String);
                let labels: Series = class_labels(
                    self.target.as_deref().unwrap_or_default(),
                    &self.classes_,
                    dtype,
                )?;
                Ok(labels.take(&IdxCa::from_vec("".into(), picks))?)
            }

            fn proba(&self, dataset: &Dataset, joint: &[f64]) -> Result<Dataset, ModelError> {
                let k: usize = self.classes_.len();
                let mut rows: Vec<f64> = vec![0.0; joint.len()];
                THREAD_POOL.install(|| {
                    rows.par_chunks_mut(k)
                        .zip(joint.par_chunks(k))
                        .with_min_len(CHUNK)
                        .for_each(|(out, z)| {
                            softmax(z, out);
                        });
                });
                let columns: Vec<Column> = (self.classes_.iter().enumerate())
                    .map(|(c, class)| {
                        Series::new(
                            class.into(),
                            rows.iter()
                                .skip(c)
                                .step_by(k)
                                .copied()
                                .collect::<Vec<f64>>(),
                        )
                        .into()
                    })
                    .collect();
                Ok(dataset.reshaped(DataFrame::new(dataset.height(), columns)?, |_| false))
            }

            fn fitted(&self) -> Result<(), ModelError> {
                match self.target {
                    None => Err(ModelError::NotFitted { model: $text }),
                    Some(_) => Ok(()),
                }
            }
        }

        impl Classifier for $name {
            fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
                self.labels(&self.joint_log_proba(dataset)?)
            }

            fn try_predict_proba(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
                self.proba(dataset, &self.joint_log_proba(dataset)?)
            }

            fn try_predict_both(
                &self,
                dataset: &Dataset,
            ) -> Result<(Series, Result<Dataset, ModelError>), ModelError> {
                let joint: Vec<f64> = self.joint_log_proba(dataset)?;
                Ok((self.labels(&joint)?, self.proba(dataset, &joint)))
            }
        }
    };
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GaussianParams {
    priors: Option<Vec<f64>>,
    var_smoothing: f64,
}

impl GaussianParams {
    fn check(&self) -> Result<(), ModelError> {
        self.priors
            .as_ref()
            .map_or(Ok(()), |priors| check_priors("priors", priors, true))?;
        rule(
            self.var_smoothing >= 0.0 && self.var_smoothing.is_finite(),
            "var_smoothing",
            self.var_smoothing,
            "a finite number of 0 or more",
        )
    }
}

/// Naive Bayes on numbers, like scikit-learn's `GaussianNB`: within each class every feature is
/// a normal distribution of its own, and a row goes to the class under which its values are the
/// most likely.
///
/// `fit` learns a mean and a variance per class and feature, so it is about the fastest
/// classifier there is, and a fair baseline. Its probabilities tend to sit near 0 and 1 when
/// features say the same thing twice; its ranking (`"roc_auc"`) is often better than they are.
/// Missing values need a `SimpleImputer` first, text a `OneHotEncoder` or [`CategoricalNB`].
///
/// scikit-learn's `partial_fit` and `sample_weight` are not here yet.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "x1" => [-1.0, -2.0, -3.0, 1.0, 2.0, 3.0],
///         "x2" => [-1.0, -1.0, -2.0, 1.0, 1.0, 2.0],
///         "y" => ["low", "low", "low", "high", "high", "high"],
///     )
///     .unwrap(),
///     "",
/// );
/// let mut model = GaussianNB::new();
/// model.fit(&ds, "y");
/// assert_eq!(model.classes_, ["high", "low"]);
/// assert_eq!(model.theta_[1][0], -2.0); // the mean of x1 in "low"
/// assert!((model.var_[1][0] - 0.666_666_671_333_333_3).abs() < 1e-12);
/// assert_eq!(model.score(&ds, "y"), 1.0);
///
/// // Classes that are rarer in the real world than in this table:
/// let mut rare = GaussianNB::new().priors([0.1, 0.9]);
/// rare.fit(&ds, "y");
/// let new = Dataset::new(df!("x1" => [0.0], "x2" => [0.0]).unwrap(), "");
/// assert!((rare.predict_proba(&new).to_list("low")[0] - 0.9).abs() < 1e-12);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.naive_bayes import GaussianNB
/// X = pd.DataFrame({"x1": [-1.0, -2.0, -3.0, 1.0, 2.0, 3.0], "x2": [-1.0, -1.0, -2.0, 1.0, 1.0, 2.0]})
/// y = ["low", "low", "low", "high", "high", "high"]
/// model = GaussianNB().fit(X, y)
/// assert model.classes_.tolist() == ["high", "low"]
/// assert model.theta_[1][0] == -2.0
/// assert abs(model.var_[1][0] - 0.6666666713333333) < 1e-12
/// assert model.score(X, y) == 1.0
///
/// rare = GaussianNB(priors=[0.1, 0.9]).fit(X, y)
/// new = pd.DataFrame({"x1": [0.0], "x2": [0.0]})
/// assert abs(rare.predict_proba(new)[0][1] - 0.9) < 1e-12
/// ```
#[derive(Debug, Clone)]
pub struct GaussianNB {
    params: GaussianParams,
    /// The classes `fit` saw, sorted.
    pub classes_: Vec<String>,
    /// The rows of each class.
    pub class_count_: Vec<f64>,
    /// The prior probability of each class: `priors`, or its share of the rows.
    pub class_prior_: Vec<f64>,
    /// The mean of each feature (column) in each class (row).
    pub theta_: Vec<Vec<f64>>,
    /// The variance of each feature (column) in each class (row), `epsilon_` included.
    pub var_: Vec<Vec<f64>>,
    /// What was added to every variance: `var_smoothing` times the largest feature variance.
    pub epsilon_: f64,
    /// The feature columns `fit` saw.
    pub feature_names_in_: Vec<String>,
    /// How many features `fit` saw.
    pub n_features_in_: usize,
    dtype: Option<DataType>,
    target: Option<String>,
    run: Option<CachedRun>,
}

#[derive(Serialize, Deserialize)]
struct GaussianLearned {
    classes_: Vec<String>,
    class_count_: Vec<f64>,
    class_prior_: Vec<f64>,
    theta_: Vec<Vec<f64>>,
    var_: Vec<Vec<f64>>,
    epsilon_: f64,
    feature_names_in_: Vec<String>,
    dtype: DataType,
}

impl GaussianNB {
    /// The priors from the rows, `var_smoothing` 1e-9.
    pub fn new() -> Self {
        Self {
            params: GaussianParams {
                priors: None,
                var_smoothing: 1e-9,
            },
            classes_: Vec::new(),
            class_count_: Vec::new(),
            class_prior_: Vec::new(),
            theta_: Vec::new(),
            var_: Vec::new(),
            epsilon_: 0.0,
            feature_names_in_: Vec::new(),
            n_features_in_: 0,
            dtype: None,
            target: None,
            run: None,
        }
    }

    /// The prior probability of each class, in sorted order; they add up to 1. Default: each
    /// class's share of the training rows.
    #[track_caller]
    pub fn priors(mut self, priors: impl Into<Vec<f64>>) -> Self {
        self.params.priors = Some(priors.into());
        self.params.check().or_fatal();
        self
    }

    /// The share of the largest feature variance that is added to every variance, so that a
    /// feature with one value in a class does not decide alone. Default 1e-9.
    #[track_caller]
    pub fn var_smoothing(mut self, var_smoothing: f64) -> Self {
        self.params.var_smoothing = var_smoothing;
        self.params.check().or_fatal();
        self
    }

    fn train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let (classes, codes): (Vec<String>, Series) = label_target(dataset, target)?;
        if let Some(priors) = &self.params.priors {
            one_per_class("priors", priors, &classes)?;
        }
        let k: usize = classes.len();
        let codes: Vec<u32> = codes.f64()?.into_no_null_iter().map(|c| c as u32).collect();
        let mut counts: Vec<f64> = vec![0.0; k];
        codes.iter().for_each(|c| counts[*c as usize] += 1.0);
        let names: Vec<String> = dataset
            .columns()
            .into_iter()
            .filter(|name| name != target)
            .collect();
        if names.is_empty() {
            return Err(ModelError::NoFeatures {
                target: target.into(),
            });
        }
        // Each feature is a task: the mean of each class, then the variance around it, and the
        // variance of all rows put together from the classes'.
        type Moments = (Vec<f64>, Vec<f64>, f64);
        let moments = |name: &String| -> Result<Moments, ModelError> {
            let (series, _): (Series, f64) = prepared(dataset, name)?;
            let x: &[f64] = column(&series);
            let mut means: Vec<f64> = vec![0.0; k];
            x.iter()
                .zip(&codes)
                .for_each(|(x, c)| means[*c as usize] += x);
            means.iter_mut().zip(&counts).for_each(|(sum, n)| *sum /= n);
            let mut vars: Vec<f64> = vec![0.0; k];
            x.iter()
                .zip(&codes)
                .for_each(|(x, c)| vars[*c as usize] += (x - means[*c as usize]).powi(2));
            vars.iter_mut().zip(&counts).for_each(|(sum, n)| *sum /= n);
            let n: f64 = x.len() as f64;
            let mean: f64 = means.iter().zip(&counts).map(|(m, c)| m * (c / n)).sum();
            let var: f64 = (means.iter().zip(&vars).zip(&counts))
                .map(|((m, v), c)| (v + (m - mean).powi(2)) * (c / n))
                .sum();
            let expected: &str =
                "values within 1e150 of each other: scale the feature with StandardScaler";
            rule(
                var.is_finite(),
                "fit",
                format!("feature '{name}', whose variance passes f64"),
                expected,
            )?;
            Ok((means, vars, var))
        };
        let moments: Vec<Moments> = THREAD_POOL.install(|| {
            names
                .par_iter()
                .map(moments)
                .collect::<Result<_, ModelError>>()
        })?;
        let epsilon: f64 =
            self.params.var_smoothing * moments.iter().map(|m| m.2).fold(0.0, f64::max);
        for ((_, vars, _), name) in moments.iter().zip(&names) {
            // scikit-learn divides by it: every probability NaN.
            let ok: bool = vars.iter().all(|v| v + epsilon > 0.0);
            rule(
                ok,
                "var_smoothing",
                format!(
                    "{} with feature '{name}' of one value in a class",
                    self.params.var_smoothing
                ),
                "a value above 0, and features that vary",
            )?;
        }
        let rows = |of: fn(&Moments) -> &Vec<f64>, plus: f64| -> Vec<Vec<f64>> {
            (0..k)
                .map(|c| moments.iter().map(|m| of(m)[c] + plus).collect())
                .collect()
        };
        let total: f64 = codes.len() as f64;
        self.set_learned(GaussianLearned {
            class_prior_: self
                .params
                .priors
                .clone()
                .unwrap_or_else(|| counts.iter().map(|c| c / total).collect()),
            theta_: rows(|m| &m.0, 0.0),
            var_: rows(|m| &m.1, epsilon),
            classes_: classes,
            class_count_: counts,
            epsilon_: epsilon,
            feature_names_in_: names,
            dtype: dataset.column(target)?.dtype().clone(),
        })
    }

    fn to_learned(&self) -> GaussianLearned {
        GaussianLearned {
            classes_: self.classes_.clone(),
            class_count_: self.class_count_.clone(),
            class_prior_: self.class_prior_.clone(),
            theta_: self.theta_.clone(),
            var_: self.var_.clone(),
            epsilon_: self.epsilon_,
            feature_names_in_: self.feature_names_in_.clone(),
            dtype: self.dtype.clone().unwrap_or(DataType::String),
        }
    }

    fn set_learned(&mut self, l: GaussianLearned) -> Result<(), ModelError> {
        let (k, p): (usize, usize) = (l.classes_.len(), l.feature_names_in_.len());
        let table = |rows: &[Vec<f64>]| rows.len() == k && rows.iter().all(|row| row.len() == p);
        if k == 0
            || p == 0
            || l.class_count_.len() != k
            || l.class_prior_.len() != k
            || !table(&l.theta_)
            || !table(&l.var_)
            || l.var_.iter().flatten().any(|v| *v <= 0.0)
        {
            return Err(bad_learned(format!(
                "means and variances that are not {k} classes by {p} features"
            )));
        }
        (self.classes_, self.class_count_, self.class_prior_) =
            (l.classes_, l.class_count_, l.class_prior_);
        (self.theta_, self.var_, self.epsilon_) = (l.theta_, l.var_, l.epsilon_);
        (self.feature_names_in_, self.n_features_in_, self.dtype) =
            (l.feature_names_in_, p, Some(l.dtype));
        Ok(())
    }

    /// The log of each class's prior times the density of each row's values in it.
    fn joint_log_proba(&self, dataset: &Dataset) -> Result<Vec<f64>, ModelError> {
        self.fitted()?;
        let features: Vec<Series> = THREAD_POOL.install(|| {
            (self.feature_names_in_.par_iter())
                .map(|name| prepared(dataset, name).map(|x| x.0))
                .collect::<Result<_, ModelError>>()
        })?;
        let log_prior: Vec<f64> = (self.class_prior_.iter().zip(&self.var_))
            .map(|(prior, vars)| {
                prior.ln()
                    - 0.5
                        * vars
                            .iter()
                            .map(|v| (2.0 * std::f64::consts::PI * v).ln())
                            .sum::<f64>()
            })
            .collect();
        Ok(joint(dataset.height(), &log_prior, |start, len, sums| {
            for (j, series) in features.iter().enumerate() {
                let x: &[f64] = &column(series)[start..start + len];
                for ((sums, theta), var) in sums.chunks_mut(len).zip(&self.theta_).zip(&self.var_) {
                    let (theta, var): (f64, f64) = (theta[j], var[j]);
                    sums.iter_mut()
                        .zip(x)
                        .for_each(|(sum, x)| *sum -= 0.5 * ((x - theta) * (x - theta) / var));
                }
            }
        }))
    }
}

naive_bayes!(GaussianNB, "GaussianNB");

/// The least number of categories [`CategoricalNB::min_categories`] gives a feature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum MinCategories {
    /// The same for every feature.
    All(usize),
    /// For each named feature; the others keep what `fit` sees.
    Each(IndexMap<String, usize>),
}

impl From<usize> for MinCategories {
    fn from(least: usize) -> Self {
        Self::All(least)
    }
}

/// So that a literal such as `4` works: Rust reads an untyped integer as `i32`.
impl From<i32> for MinCategories {
    fn from(least: i32) -> Self {
        Self::All(usize::try_from(least).unwrap_or(0))
    }
}

impl<const N: usize> From<[(&str, usize); N]> for MinCategories {
    fn from(least: [(&str, usize); N]) -> Self {
        Self::Each(
            least
                .iter()
                .map(|(name, least)| (name.to_string(), *least))
                .collect(),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CategoricalParams {
    alpha: f64,
    force_alpha: bool,
    fit_prior: bool,
    class_prior: Option<Vec<f64>>,
    min_categories: Option<MinCategories>,
}

impl CategoricalParams {
    fn check(&self) -> Result<(), ModelError> {
        rule(
            self.alpha >= 0.0 && self.alpha.is_finite(),
            "alpha",
            self.alpha,
            "a finite number of 0 or more",
        )?;
        self.class_prior
            .as_ref()
            .map_or(Ok(()), |priors| check_priors("class_prior", priors, false))?;
        let least = |ok: bool| {
            rule(
                ok,
                "min_categories",
                format!("{:?}", self.min_categories),
                "1 to 1,000,000 categories",
            )
        };
        match &self.min_categories {
            Some(MinCategories::All(n)) => least((1..=MOST as usize).contains(n)),
            Some(MinCategories::Each(each)) => {
                least(each.values().all(|n| (1..=MOST as usize).contains(n)))
            }
            None => Ok(()),
        }
    }
}

/// Naive Bayes on categories, like scikit-learn's `CategoricalNB`: `fit` counts how often each
/// category of each feature comes with each class, and a row goes to the class whose counts fit
/// its categories best.
///
/// Every column but the target is a category column:
/// - whole numbers (integers, booleans, or floats such as an [`OrdinalEncoder`]'s output) are
///   the categories 0, 1, 2, ... up to the largest one, as in scikit-learn;
/// - text is used as it is, its categories sorted (scikit-learn needs an `OrdinalEncoder`).
///
/// Cut a column of measurements into bins first ([`KBinsDiscretizer`]), or use [`GaussianNB`].
/// A category that `fit` never saw is an error at predict, as in scikit-learn;
/// [`min_categories`](Self::min_categories) makes room for one.
///
/// scikit-learn's `partial_fit` and `sample_weight` are not here yet.
///
/// [`OrdinalEncoder`]: crate::preprocess::OrdinalEncoder
/// [`KBinsDiscretizer`]: crate::preprocess::KBinsDiscretizer
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "sky" => ["sun", "sun", "rain", "rain", "cloud", "rain"],
///         "wind" => [0, 1, 2, 2, 1, 0],
///         "play" => ["yes", "yes", "no", "no", "yes", "no"],
///     )
///     .unwrap(),
///     "",
/// );
/// let mut model = CategoricalNB::new();
/// model.fit(&ds, "play");
/// assert_eq!(model.n_categories_, [3, 3]);
/// assert_eq!(model.category_count_[0][0], [0.0, 3.0, 0.0]); // "no": cloud, rain, sun
/// let new = Dataset::new(df!("sky" => ["sun"], "wind" => [2]).unwrap(), "");
/// assert!((model.predict_proba(&new).to_list("yes")[0] - 0.5).abs() < 1e-12);
///
/// // Room for one category more than the 3 of the training rows:
/// let mut open = CategoricalNB::new().min_categories(4);
/// open.fit(&ds, "play");
/// let snow = Dataset::new(df!("sky" => ["snow"], "wind" => [0]).unwrap(), "");
/// assert_eq!(open.predict(&snow).len(), 1);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.naive_bayes import CategoricalNB
/// from sklearn.preprocessing import OrdinalEncoder
/// ds = pd.DataFrame({
///     "sky": ["sun", "sun", "rain", "rain", "cloud", "rain"],
///     "wind": [0, 1, 2, 2, 1, 0],
///     "play": ["yes", "yes", "no", "no", "yes", "no"],
/// })
/// encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=3)
/// X = encoder.fit_transform(ds[["sky", "wind"]])
/// model = CategoricalNB().fit(X, ds["play"])
/// assert model.n_categories_.tolist() == [3, 3]
/// assert model.category_count_[0][0].tolist() == [0.0, 3.0, 0.0]
/// new = encoder.transform(pd.DataFrame({"sky": ["sun"], "wind": [2]}))
/// assert abs(model.predict_proba(new)[0][1] - 0.5) < 1e-12
///
/// open = CategoricalNB(min_categories=4).fit(X, ds["play"])
/// snow = encoder.transform(pd.DataFrame({"sky": ["snow"], "wind": [0]}))
/// assert len(open.predict(snow)) == 1
/// ```
#[derive(Debug, Clone)]
pub struct CategoricalNB {
    params: CategoricalParams,
    /// The classes `fit` saw, sorted.
    pub classes_: Vec<String>,
    /// The rows of each class.
    pub class_count_: Vec<f64>,
    /// The log of each class's prior probability.
    pub class_log_prior_: Vec<f64>,
    /// For each feature, the rows of each class (row) with each category (column).
    pub category_count_: Vec<Vec<Vec<f64>>>,
    /// For each feature, the log of the smoothed share of each category in each class.
    pub feature_log_prob_: Vec<Vec<Vec<f64>>>,
    /// How many categories each feature has.
    pub n_categories_: Vec<usize>,
    /// The feature columns `fit` saw.
    pub feature_names_in_: Vec<String>,
    /// How many features `fit` saw.
    pub n_features_in_: usize,
    /// The sorted categories of a text feature; `None` for one of numbers.
    text: Vec<Option<Categories>>,
    alpha: f64,
    dtype: Option<DataType>,
    target: Option<String>,
    run: Option<CachedRun>,
}

#[derive(Serialize, Deserialize)]
struct CategoricalLearned {
    classes_: Vec<String>,
    class_count_: Vec<f64>,
    /// `None` is −∞, a class whose `class_prior` is 0 (JSON has no infinity).
    class_log_prior_: Vec<Option<f64>>,
    category_count_: Vec<Vec<Vec<f64>>>,
    text: Vec<Option<Categories>>,
    /// The smoothing the shares were made with.
    alpha: f64,
    feature_names_in_: Vec<String>,
    dtype: DataType,
}

impl CategoricalNB {
    /// `alpha` 1, the priors from the rows.
    pub fn new() -> Self {
        Self {
            params: CategoricalParams {
                alpha: 1.0,
                force_alpha: true,
                fit_prior: true,
                class_prior: None,
                min_categories: None,
            },
            classes_: Vec::new(),
            class_count_: Vec::new(),
            class_log_prior_: Vec::new(),
            category_count_: Vec::new(),
            feature_log_prob_: Vec::new(),
            n_categories_: Vec::new(),
            feature_names_in_: Vec::new(),
            n_features_in_: 0,
            text: Vec::new(),
            alpha: 1.0,
            dtype: None,
            target: None,
            run: None,
        }
    }

    /// What is added to every count (Laplace smoothing), so that a category a class never had
    /// does not rule the class out. 0 adds nothing. Default 1.
    #[track_caller]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.params.alpha = alpha;
        self.params.check().or_fatal();
        self
    }

    /// `false` raises an `alpha` below 1e-10 to 1e-10. Default `true`: `alpha` as it is.
    pub fn force_alpha(mut self, force_alpha: bool) -> Self {
        self.params.force_alpha = force_alpha;
        self
    }

    /// `false` gives every class the same prior probability. Default `true`: its share of the
    /// training rows.
    pub fn fit_prior(mut self, fit_prior: bool) -> Self {
        self.params.fit_prior = fit_prior;
        self
    }

    /// The prior probability of each class, in sorted order, in place of the rows'.
    #[track_caller]
    pub fn class_prior(mut self, class_prior: impl Into<Vec<f64>>) -> Self {
        self.params.class_prior = Some(class_prior.into());
        self.params.check().or_fatal();
        self
    }

    /// The least number of categories of every feature (`4`), or of some, by name
    /// (`[("sky", 4)]`): room for categories that the training rows lack. An unseen text
    /// category takes the first free place.
    #[track_caller]
    pub fn min_categories(mut self, min_categories: impl Into<MinCategories>) -> Self {
        self.params.min_categories = Some(min_categories.into());
        self.params.check().or_fatal();
        self
    }

    fn train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let (classes, codes): (Vec<String>, Series) = label_target(dataset, target)?;
        let p: &CategoricalParams = &self.params;
        if let Some(priors) = &p.class_prior {
            one_per_class("class_prior", priors, &classes)?;
        }
        let k: usize = classes.len();
        let codes: Vec<u32> = codes.f64()?.into_no_null_iter().map(|c| c as u32).collect();
        let mut counts: Vec<f64> = vec![0.0; k];
        codes.iter().for_each(|c| counts[*c as usize] += 1.0);
        let names: Vec<String> = dataset
            .columns()
            .into_iter()
            .filter(|name| name != target)
            .collect();
        if names.is_empty() {
            return Err(ModelError::NoFeatures {
                target: target.into(),
            });
        }
        if let Some(MinCategories::Each(each)) = &p.min_categories {
            let unknown: Option<&String> = each.keys().find(|name| !names.contains(name));
            rule(
                unknown.is_none(),
                "min_categories",
                format!("{unknown:?}"),
                "names of feature columns",
            )?;
        }
        type Counted = (Option<Categories>, Vec<Vec<f64>>);
        let count = |name: &String| -> Result<Counted, ModelError> {
            let text: Option<Categories> = text_categories(dataset, name)?;
            let places: Vec<u32> = category_places(dataset, name, text.as_ref(), None)?;
            let seen: usize = match &text {
                Some(Categories::Text(names)) => names.len(),
                _ => places.iter().max().map_or(0, |top| *top as usize + 1),
            };
            let least: usize = match &p.min_categories {
                Some(MinCategories::All(n)) => *n,
                Some(MinCategories::Each(each)) => each.get(name).copied().unwrap_or(0),
                None => 0,
            };
            let mut table: Vec<Vec<f64>> = vec![vec![0.0; seen.max(least)]; k];
            places
                .iter()
                .zip(&codes)
                .for_each(|(place, code)| table[*code as usize][*place as usize] += 1.0);
            Ok((text, table))
        };
        let counted: Vec<Counted> = THREAD_POOL.install(|| {
            names
                .par_iter()
                .map(count)
                .collect::<Result<_, ModelError>>()
        })?;
        let (text, category_count_): (Vec<_>, Vec<_>) = counted.into_iter().unzip();
        let alpha: f64 = if p.alpha < 1e-10 && !p.force_alpha {
            crate::error::warn(
                "alpha too small will result in numeric errors, setting alpha = 1.0e-10. Use `force_alpha(true)` to keep alpha unchanged.",
            );
            1e-10
        } else {
            p.alpha
        };
        let total: f64 = codes.len() as f64;
        let log_prior: Vec<f64> = match &p.class_prior {
            Some(priors) => priors.iter().map(|p| p.ln()).collect(),
            None if p.fit_prior => counts.iter().map(|c| c.ln() - total.ln()).collect(),
            None => vec![-(k as f64).ln(); k],
        };
        self.set_learned(CategoricalLearned {
            classes_: classes,
            class_count_: counts,
            class_log_prior_: log_prior
                .into_iter()
                .map(|p| p.is_finite().then_some(p))
                .collect(),
            category_count_,
            text,
            alpha,
            feature_names_in_: names,
            dtype: dataset.column(target)?.dtype().clone(),
        })
    }

    fn to_learned(&self) -> CategoricalLearned {
        CategoricalLearned {
            classes_: self.classes_.clone(),
            class_count_: self.class_count_.clone(),
            class_log_prior_: self
                .class_log_prior_
                .iter()
                .map(|p| p.is_finite().then_some(*p))
                .collect(),
            category_count_: self.category_count_.clone(),
            text: self.text.clone(),
            alpha: self.alpha,
            feature_names_in_: self.feature_names_in_.clone(),
            dtype: self.dtype.clone().unwrap_or(DataType::String),
        }
    }

    fn set_learned(&mut self, l: CategoricalLearned) -> Result<(), ModelError> {
        let (k, p): (usize, usize) = (l.classes_.len(), l.feature_names_in_.len());
        let table = |rows: &Vec<Vec<f64>>| {
            rows.len() == k
                && !rows[0].is_empty()
                && rows.iter().all(|row| row.len() == rows[0].len())
        };
        let text = |(text, rows): (&Option<Categories>, &Vec<Vec<f64>>)| match text {
            None => true,
            Some(Categories::Text(names)) => names.len() <= rows[0].len(),
            Some(_) => false,
        };
        let ok: bool = k > 0 && p > 0 && l.class_count_.len() == k && l.class_log_prior_.len() == k;
        let ok: bool = ok
            && l.category_count_.len() == p
            && l.text.len() == p
            && l.category_count_.iter().all(table);
        if !ok || !l.text.iter().zip(&l.category_count_).all(text) {
            return Err(bad_learned(format!(
                "category counts that are not {p} features by {k} classes"
            )));
        }
        let shares = |row: &Vec<f64>| -> Vec<f64> {
            let total: f64 = row.iter().map(|count| count + l.alpha).sum();
            row.iter()
                .map(|count| (count + l.alpha).ln() - total.ln())
                .collect()
        };
        self.feature_log_prob_ = l
            .category_count_
            .iter()
            .map(|rows| rows.iter().map(shares).collect())
            .collect();
        self.n_categories_ = l.category_count_.iter().map(|rows| rows[0].len()).collect();
        self.class_log_prior_ = l
            .class_log_prior_
            .into_iter()
            .map(|p| p.unwrap_or(f64::NEG_INFINITY))
            .collect();
        (self.classes_, self.class_count_, self.category_count_) =
            (l.classes_, l.class_count_, l.category_count_);
        (self.text, self.alpha, self.dtype) = (l.text, l.alpha, Some(l.dtype));
        (self.feature_names_in_, self.n_features_in_) = (l.feature_names_in_, p);
        Ok(())
    }

    /// The log of each class's prior times the share of each row's categories in it.
    fn joint_log_proba(&self, dataset: &Dataset) -> Result<Vec<f64>, ModelError> {
        self.fitted()?;
        let places: Vec<Vec<u32>> = THREAD_POOL.install(|| {
            (self
                .feature_names_in_
                .par_iter()
                .zip(&self.text)
                .zip(&self.n_categories_))
            .map(|((name, text), n)| category_places(dataset, name, text.as_ref(), Some(*n)))
            .collect::<Result<_, ModelError>>()
        })?;
        Ok(joint(
            dataset.height(),
            &self.class_log_prior_,
            |start, len, sums| {
                for (places, shares) in places.iter().zip(&self.feature_log_prob_) {
                    for (sums, shares) in sums.chunks_mut(len).zip(shares) {
                        sums.iter_mut()
                            .zip(&places[start..start + len])
                            .for_each(|(sum, place)| *sum += shares[*place as usize]);
                    }
                }
            },
        ))
    }
}

naive_bayes!(CategoricalNB, "CategoricalNB");

/// The sorted categories of a text column, `None` for one of numbers.
fn text_categories(dataset: &Dataset, name: &str) -> Result<Option<Categories>, ModelError> {
    let column: &Column = fitted_column(dataset, name)?;
    if !is_text(column.dtype()) {
        return Ok(None);
    }
    let text: Column = crate::utils::as_text(column)?;
    let mut names: Vec<String> = text
        .str()?
        .unique()?
        .iter()
        .flatten()
        .map(String::from)
        .collect();
    names.sort_unstable();
    Ok(Some(Categories::Text(names)))
}

/// The category of each row of column `name` as its place in the counts: the value itself for
/// numbers, the place among the sorted categories for text. `n` is how many places the counts
/// have at predict; a category past them is an error, but for unseen text while a place is free.
fn category_places(
    dataset: &Dataset,
    name: &str,
    text: Option<&Categories>,
    n: Option<usize>,
) -> Result<Vec<u32>, ModelError> {
    let source: &Column = fitted_column(dataset, name)?;
    let bad = |value: String, hint: &'static str| ModelError::BadCategory {
        column: name.into(),
        value,
        hint,
    };
    let nulls: usize = source.null_count();
    if nulls > 0 {
        return Err(ModelError::FeatureNulls {
            column: name.into(),
            nulls,
        });
    }
    if let Some(categories) = text {
        let Categories::Text(names) = categories else {
            return Err(bad_learned(format!("the categories of '{name}'")));
        };
        let codes: Vec<f64> = categories.codes(dataset, name, false)?;
        if let Some(row) = codes
            .iter()
            .position(|code| code.is_nan())
            .filter(|_| n.is_none_or(|n| n <= names.len()))
        {
            let value: String = crate::utils::as_text(source)?
                .str()?
                .get(row)
                .unwrap_or_default()
                .to_string();
            return Err(bad(
                format!("the category '{value}'"),
                "fit never saw it: make room with .min_categories(..), or group rare categories first",
            ));
        }
        return Ok(codes
            .into_iter()
            .map(|code| {
                if code.is_nan() {
                    names.len() as u32
                } else {
                    code as u32
                }
            })
            .collect());
    }
    if is_text(source.dtype()) {
        return Err(ModelError::CategoryType {
            column: name.into(),
            dtype: source.dtype().to_string(),
            was: "numbers",
        });
    }
    let (series, _): (Series, f64) = prepared(dataset, name)?;
    let values: &[f64] = column(&series);
    let most: f64 = n.map_or(MOST, |n| n as f64);
    match values
        .iter()
        .find(|v| !(**v >= 0.0 && **v < most && v.fract() == 0.0))
    {
        None => Ok(values.iter().map(|v| *v as u32).collect()),
        Some(v) if *v < 0.0 || v.fract() != 0.0 => Err(bad(
            v.to_string(),
            "its categories are the whole numbers from 0: cut a measurement into bins with KBinsDiscretizer, encode other numbers with OrdinalEncoder, or use GaussianNB",
        )),
        Some(v) if n.is_some() => Err(bad(
            format!("the category {v}"),
            "fit saw smaller ones only: make room with .min_categories(..)",
        )),
        Some(v) => Err(bad(
            v.to_string(),
            "it counts every number from 0 to the largest one, a million at most: encode the column with OrdinalEncoder",
        )),
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::{
        models::{GridSearchCV, cross_val_score, tree::tests::assert_close},
        pipeline::Pipeline,
        preprocess::{ColumnTransformer, KBinsDiscretizer},
        steps,
    };

    fn target() -> Vec<&'static str> {
        (0..120)
            .map(|i| ["x", "y", "z"][(i * i + i / 7) % 3])
            .collect()
    }

    fn numbers() -> Dataset {
        let i: Vec<i64> = (0..120).collect();
        let a: Vec<f64> = i
            .iter()
            .map(|i| (i * 7 % 11) as f64 + (i % 3) as f64 * 2.5)
            .collect();
        let b: Vec<f64> = i
            .iter()
            .map(|i| 1000.0 + (i * 5 % 13) as f64 * 0.25)
            .collect();
        let c: Vec<f64> = i.iter().map(|i| ((i * 3 % 17) as f64).powi(2)).collect();
        Dataset::new(
            df!("a" => a, "b" => b, "c" => c, "y" => target()).unwrap(),
            "",
        )
    }

    fn categories() -> Dataset {
        let i: Vec<i64> = (0..120).collect();
        let a: Vec<i64> = i.iter().map(|i| i * 7 % 5).collect();
        let b: Vec<i64> = i.iter().map(|i| i * i % 7).collect();
        let c: Vec<bool> = i.iter().map(|i| i % 4 == 0).collect();
        Dataset::new(
            df!("a" => a, "b" => b, "c" => c, "y" => target()).unwrap(),
            "",
        )
    }

    /// The first row's probabilities, and Σ p² over the rows for each class.
    fn assert_proba<M: Classifier>(model: &M, ds: &Dataset, first: [f64; 3], squares: [f64; 3]) {
        let columns: Vec<Vec<f64>> = {
            let p = model.predict_proba(ds);
            ["x", "y", "z"].iter().map(|c| p.to_list(c)).collect()
        };
        assert_close(
            &columns.iter().map(|c| c[0]).collect::<Vec<f64>>(),
            &first,
            1e-12,
        );
        assert_close(
            &columns
                .iter()
                .map(|c| c.iter().map(|p| p * p).sum())
                .collect::<Vec<f64>>(),
            &squares,
            1e-10,
        );
    }

    /// scikit-learn 1.9.1: analysis/2026-12-22/new-features/bayes_parity.py.
    #[test]
    fn gaussian_nb_is_scikit_learn_s() {
        let ds: Dataset = numbers();
        let fit = |mut model: GaussianNB| {
            model.try_train(&ds, "y").unwrap();
            model
        };
        let model: GaussianNB = fit(GaussianNB::new());
        assert_close(&[model.epsilon_], &[6.608995555555557e-06], 1e-18);
        assert_close(
            &model.theta_[1],
            &[7.0, 1001.8125, 84.33333333333333],
            1e-12,
        );
        assert_close(
            &model.var_[1],
            &[12.888895497884445, 0.9145031367733334, 6185.222228831218],
            1e-11,
        );
        assert_proba(
            &model,
            &ds,
            [0.27387396375750245, 0.2577505166590541, 0.468375519583444],
            [16.267891725552825, 12.557570035303034, 15.081125599517074],
        );
        assert_eq!(model.score(&ds, "y"), 0.5416666666666666);
        assert_proba(
            &fit(GaussianNB::new().var_smoothing(1e-2)),
            &ds,
            [0.36076276414563646, 0.3228256917306932, 0.3164115441236707],
            [15.96240511520434, 10.899194496519605, 13.47729745112443],
        );
        assert_proba(
            &fit(GaussianNB::new().priors([0.2, 0.3, 0.5])),
            &ds,
            [0.13461823286289745, 0.2322705333486277, 0.633111233788475],
            [5.081486034273843, 12.865661682930451, 31.28401392533374],
        );
        let scores: Vec<f64> = cross_val_score(&GaussianNB::new(), &ds, "y", 4, "neg_log_loss");
        assert_close(
            &scores,
            &[
                -1.3424152344078162,
                -1.0969293195266245,
                -1.1323607652789387,
                -1.1952420084950215,
            ],
            1e-9,
        );
    }

    #[test]
    fn categorical_nb_is_scikit_learn_s() {
        let ds: Dataset = categories();
        let fit = |mut model: CategoricalNB| {
            model.try_train(&ds, "y").unwrap();
            model
        };
        let model: CategoricalNB = fit(CategoricalNB::new());
        assert_eq!(model.n_categories_, [5, 5, 2]);
        assert_eq!(model.category_count_[1][0], [12.0, 11.0, 11.0, 0.0, 10.0]);
        assert_close(
            &model.feature_log_prob_[1][2],
            &[
                -1.8607523407150064,
                -0.9162907318741551,
                -0.9162907318741551,
                -3.8066624897703196,
                -3.8066624897703196,
            ],
            1e-14,
        );
        let plain = (
            [
                0.6475162269390823,
                0.039025183534229554,
                0.31345858952668787,
            ],
            [17.384762827602604, 17.870321309859197, 18.140104792138725],
        );
        assert_proba(&model, &ds, plain.0, plain.1);
        assert_eq!(model.score(&ds, "y"), 0.5833333333333334);
        for (model, first, squares) in [
            (
                CategoricalNB::new().alpha(0.1),
                [
                    0.6856788475423929,
                    0.004394908148366626,
                    0.30992624430924004,
                ],
                [18.081195999427365, 19.030102228284257, 18.975037666488902],
            ),
            (
                CategoricalNB::new().fit_prior(false),
                [0.6226009078751564, 0.04586213022128283, 0.3315369619035609],
                [14.905755665243383, 20.407170366629224, 18.65732730572938],
            ),
            (
                CategoricalNB::new().class_prior([0.2, 0.3, 0.5]),
                [0.4095421367746076, 0.045251640104319604, 0.5452062231210728],
                [5.708285996837104, 22.069691204860945, 36.001216878734844],
            ),
            (
                CategoricalNB::new().min_categories(9),
                [0.6541597267282044, 0.037253706345773484, 0.3085865669260218],
                [18.127862230992704, 17.166849640957977, 17.98836475417111],
            ),
            (
                CategoricalNB::new().min_categories([("b", 10)]),
                [
                    0.6496284258598987,
                    0.038457674802966996,
                    0.31191389933713454,
                ],
                [17.617216568600234, 17.647191823980002, 18.092942976918888],
            ),
            (
                CategoricalNB::new().alpha(0.0),
                [0.6905370843989771, 0.0, 0.30946291560102335],
                [18.180180948027363, 19.179439254801256, 19.081198088029065],
            ),
            (
                CategoricalNB::new().alpha(0.0).force_alpha(false),
                [
                    0.6905370843940478,
                    4.457284792544078e-12,
                    0.30946291560149475,
                ],
                [18.180180947925706, 19.17943925464953, 19.08119808792137],
            ),
        ] {
            let mut model: CategoricalNB = fit(model);
            assert_proba(&model, &ds, first, squares);
            // What it learned reads back the same, the log of a count of 0 too.
            let learned: Value = serde_json::from_str(&model.learned().to_string()).unwrap();
            let before: Vec<Vec<Vec<f64>>> = model.feature_log_prob_.clone();
            model.try_load(learned, &[], "y").unwrap();
            assert_eq!(model.feature_log_prob_, before);
        }
        // The same categories as text and as floats.
        let text: Vec<String> = ds.to_list("a").iter().map(|v| format!("c{v}")).collect();
        let same = |a: Series| {
            Dataset::new(
                DataFrame::new(
                    120,
                    vec![
                        a.into(),
                        ds.column("b").unwrap().clone(),
                        ds.column("c").unwrap().clone(),
                        ds.column("y").unwrap().clone(),
                    ],
                )
                .unwrap(),
                "",
            )
        };
        for other in [
            same(Series::new("a".into(), text)),
            same(Series::new("a".into(), ds.to_list("a"))),
        ] {
            let mut model: CategoricalNB = CategoricalNB::new();
            model.try_train(&other, "y").unwrap();
            assert_proba(&model, &other, plain.0, plain.1);
        }
    }

    #[test]
    fn a_value_that_is_no_category_is_named() {
        let fit = |ds: &Dataset, mut model: CategoricalNB| model.try_train(ds, "y").map(|()| model);
        let one = |x: Series| {
            Dataset::new(
                DataFrame::new(
                    4,
                    vec![
                        x.with_name("x".into()).into(),
                        Series::new("y".into(), ["a", "b", "a", "b"]).into(),
                    ],
                )
                .unwrap(),
                "",
            )
        };
        for (x, value) in [
            (vec![0.0, 1.5, 2.0, 1.0], "1.5"),
            (vec![0.0, -1.0, 2.0, 1.0], "-1"),
            (vec![0.0, 1.0, 2e9, 1.0], "2000000000"),
        ] {
            let error: ModelError =
                fit(&one(Series::new("x".into(), x)), CategoricalNB::new()).unwrap_err();
            assert!(
                matches!(&error, ModelError::BadCategory { value: v, .. } if v == value),
                "{error}"
            );
        }
        assert!(matches!(
            fit(
                &one(Series::new("x".into(), [Some(1), None, Some(0), Some(0)])),
                CategoricalNB::new()
            ),
            Err(ModelError::FeatureNulls { .. })
        ));
        assert!(matches!(
            fit(
                &one(Series::new(
                    "x".into(),
                    [Some("p"), None, Some("q"), Some("q")]
                )),
                CategoricalNB::new()
            ),
            Err(ModelError::FeatureNulls { .. })
        ));
        let (text, number): (Dataset, Dataset) = (
            one(Series::new("x".into(), ["p", "q", "p", "p"])),
            one(Series::new("x".into(), [0, 1, 0, 0])),
        );
        let (on_text, on_number) = (
            fit(&text, CategoricalNB::new()).unwrap(),
            fit(&number, CategoricalNB::new()).unwrap(),
        );
        let (new_text, new_number) = (
            one(Series::new("x".into(), ["p", "r", "p", "p"])),
            one(Series::new("x".into(), [0, 2, 0, 0])),
        );
        assert!(
            matches!(on_text.try_predict(&new_text), Err(ModelError::BadCategory { value, .. }) if value.contains("'r'"))
        );
        assert!(
            matches!(on_number.try_predict(&new_number), Err(ModelError::BadCategory { value, .. }) if value.contains('2'))
        );
        assert!(matches!(
            on_text.try_predict(&number),
            Err(ModelError::CategoryType { was: "text", .. })
        ));
        assert!(matches!(
            on_number.try_predict(&text),
            Err(ModelError::CategoryType { was: "numbers", .. })
        ));
        // Room for one more category: the unseen one counts 0 in both classes.
        assert_eq!(
            fit(&text, CategoricalNB::new().min_categories(3))
                .unwrap()
                .predict(&new_text)
                .len(),
            4
        );
        assert_eq!(
            fit(&number, CategoricalNB::new().min_categories(3))
                .unwrap()
                .predict(&new_number)
                .len(),
            4
        );
        assert!(matches!(
            fit(&text, CategoricalNB::new().min_categories([("z", 3)])),
            Err(ModelError::InvalidSetting {
                setting: "min_categories",
                ..
            })
        ));
        assert!(matches!(
            fit(&text, CategoricalNB::new().class_prior([1.0])),
            Err(ModelError::InvalidSetting {
                setting: "class_prior",
                ..
            })
        ));
        assert!(matches!(on_text.clone().try_set_params(serde_json::json!({"alpha": -1.0, "force_alpha": true, "fit_prior": true, "class_prior": null, "min_categories": null})), Err(ModelError::InvalidSetting { setting: "alpha", .. })));
    }

    #[test]
    fn a_density_that_is_no_number_is_refused() {
        let fit = |x: [f64; 4], mut model: GaussianNB| {
            model
                .try_train(
                    &Dataset::new(df!("x" => x, "y" => ["a", "a", "b", "b"]).unwrap(), ""),
                    "y",
                )
                .map(|()| model)
        };
        // One value in a class: scikit-learn's probabilities are NaN with var_smoothing=0.
        assert!(matches!(
            fit([1.0, 1.0, 2.0, 3.0], GaussianNB::new().var_smoothing(0.0)),
            Err(ModelError::InvalidSetting {
                setting: "var_smoothing",
                ..
            })
        ));
        assert!(fit([1.0, 1.0, 2.0, 3.0], GaussianNB::new()).is_ok());
        assert!(matches!(
            fit([1.0; 4], GaussianNB::new()),
            Err(ModelError::InvalidSetting {
                setting: "var_smoothing",
                ..
            })
        ));
        assert!(matches!(
            fit([1e200, -1e200, 2.0, 3.0], GaussianNB::new()),
            Err(ModelError::InvalidSetting { setting: "fit", .. })
        ));
        assert!(matches!(
            fit([1.0, 2.0, f64::NAN, 3.0], GaussianNB::new()),
            Err(ModelError::NotFinite { .. })
        ));
        assert!(matches!(
            fit(
                [1.0, 2.0, 2.5, 3.0],
                GaussianNB::new().priors([0.2, 0.3, 0.5])
            ),
            Err(ModelError::InvalidSetting {
                setting: "priors",
                ..
            })
        ));
        assert!(std::panic::catch_unwind(|| GaussianNB::new().priors([0.2, 0.3])).is_err());
        assert!(matches!(
            GaussianNB::new().try_predict(&numbers()),
            Err(ModelError::NotFitted {
                model: "GaussianNB"
            })
        ));
        // A table of one class: every row is in it, as in scikit-learn.
        let mut one: GaussianNB = GaussianNB::new();
        let ds: Dataset = Dataset::new(df!("x" => [1.0, 2.0], "y" => [true, true]).unwrap(), "");
        one.try_train(&ds, "y").unwrap();
        assert_eq!(one.score(&ds, "y"), 1.0);
    }

    #[test]
    fn they_work_in_a_pipeline_a_search_and_a_file() {
        let ds: Dataset = numbers();
        let prep: ColumnTransformer = ColumnTransformer::new().add(
            "bins",
            &[],
            steps![KBinsDiscretizer::new().n_bins(4).encode("ordinal")],
        );
        let mut pipe = Pipeline::new(prep, CategoricalNB::new());
        pipe.try_train(&ds, "y").unwrap();
        let file: std::path::PathBuf =
            std::env::temp_dir().join(format!("rusmlai-bayes-{}.model", std::process::id()));
        pipe.try_save(&file).unwrap();
        let loaded: Pipeline<CategoricalNB> = Pipeline::try_load_from(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(
            loaded.predict_proba(&ds).dataframe(),
            pipe.predict_proba(&ds).dataframe()
        );
        let mut search = GridSearchCV::new(GaussianNB::new())
            .param_grid("var_smoothing", [1e-9, 1e-2])
            .cv(3);
        search.try_train(&ds, "y").unwrap();
        assert_eq!(search.cv_results_.height(), 2);
        // A record with a row missing is skipped, not half loaded.
        let mut model: GaussianNB = GaussianNB::new();
        model.try_train(&ds, "y").unwrap();
        let mut cut: Value = model.learned();
        cut["var_"].as_array_mut().unwrap().pop();
        assert!(model.try_load(cut, &[], "y").is_err());
        assert_eq!(model.var_.len(), 3);
    }
}
