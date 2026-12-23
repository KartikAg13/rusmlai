//! [`TargetEncoder`]: each category becomes the mean of the target over its rows, shrunk
//! toward the overall mean, like scikit-learn's `TargetEncoder`.

use indexmap::IndexMap;
use polars::prelude::{
    ChunkApply, Column, DataFrame, DataType, IdxSize, NamedFrom, PlHashMap, Series,
};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;

use polars::prelude::{Expr, IntoColumn, lit, when};

use crate::models::at_least_zero;
use crate::{
    dataset::Dataset,
    error::OrFatal,
    models::{
        ModelError, check,
        folds::{KFold, StratifiedKFold},
        label_codes, label_target, numeric_target,
    },
    preprocess::{
        Exprs, PreprocessError, Transform, apply,
        encoder::{lookup, nan_as_null, nan_to_null},
        finite, identity, no_infinity,
    },
};

/// Encodes categories by the target, scikit-learn's `TargetEncoder`: each category of a
/// column becomes the mean of the target over its rows, pulled toward the mean of all rows
/// when the category has few rows or a noisy target. A binary target is encoded as the share
/// of its second class (one column per feature), a target with more classes as one column per
/// class (`{column}_{class}`), a continuous target as its mean.
///
/// `smooth` sets the pull. By default (scikit-learn's `"auto"`) it is the empirical Bayes
/// weight λ = n·σ² / (n·σ² + σ²ᶜ) of a category with n rows, target variance σ²ᶜ inside
/// it and σ² over all rows: encoding = λ·(mean of the category) + (1 − λ)·(mean of all rows). A
/// number m gives (Σy + m·mean) / (n + m).
///
/// [`fit_transform`](Self::fit_transform) is not `fit` then `transform`: to keep a row's own
/// target out of its encoding, it cuts the rows into `cv` folds (shuffled, stratified for
/// classes) and encodes each fold with what the other folds learned ("cross fitting"). The
/// folds are scikit-learn's, so with the same `random_state` the output is scikit-learn's.
/// [`transform`](Self::transform) of new rows uses what `fit` learned on every row. Missing
/// values are a category of their own; a category `fit` never saw gets the mean of all rows.
///
/// It encodes the text and boolean columns, or the ones given to [`columns`](Self::columns);
/// the other columns, the target among them, pass through unchanged.
///
/// In a [`ColumnTransformer`](crate::preprocess::ColumnTransformer) inside a
/// [`Pipeline`](crate::pipeline::Pipeline), it is a step like the others: the pipeline passes
/// it the target, its training rows get the cross-fitted encodings and new rows `transform`'s,
/// as in scikit-learn. It must be the last step of its add, because the steps after it would
/// learn from the training rows' encodings.
///
/// Not yet: a `categories` list of your own; `cv` as a splitter.
///
/// ```
/// use rusmlai::{prelude::*, steps};
/// let ds = Dataset::new(
///     df!(
///         "city" => ["a", "a", "a", "b", "b", "c", "c", "c", "c", "a"],
///         "y" => [1.0, 2.0, 3.0, 10.0, 12.0, 5.0, 6.0, 7.0, 6.0, 2.0],
///     )
///     .unwrap(),
///     "",
/// );
/// // Whole numbers count as classes, so say the target is continuous.
/// let mut encoder = TargetEncoder::new().target_type("continuous").smooth(0.0);
/// encoder.fit(&ds, "y");
/// assert_eq!(encoder.encodings_["city"][0], [2.0, 11.0, 6.0]); // a, b and c
/// let new = Dataset::new(df!("city" => ["b", "z"]).unwrap(), "");
/// assert_eq!(encoder.transform(&new).to_list("city"), [11.0, 5.4]); // z: the mean of all rows
///
/// let crossed = TargetEncoder::new().target_type("continuous").cv(2).fit_transform(&ds, "y");
/// assert_eq!(crossed.columns(), ["city", "y"]);
///
/// // In a pipeline: the training rows get cross-fitted encodings, new rows fit's.
/// let prep = ColumnTransformer::new()
///     .add("te", &["city"], steps![TargetEncoder::new().target_type("continuous").cv(2)]);
/// let mut pipe = Pipeline::new(prep, LinearRegression::new());
/// pipe.fit(&ds, "y");
/// assert_eq!(pipe.predict(&new).len(), 2);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.compose import ColumnTransformer
/// from sklearn.linear_model import LinearRegression
/// from sklearn.pipeline import Pipeline
/// from sklearn.preprocessing import TargetEncoder
/// ds = pd.DataFrame({
///     "city": ["a", "a", "a", "b", "b", "c", "c", "c", "c", "a"],
///     "y": [1.0, 2.0, 3.0, 10.0, 12.0, 5.0, 6.0, 7.0, 6.0, 2.0],
/// })
/// encoder = TargetEncoder(smooth=0.0, target_type="continuous").fit(ds[["city"]], ds["y"])
/// assert encoder.encodings_[0].tolist() == [2.0, 11.0, 6.0]
/// new = pd.DataFrame({"city": ["b", "z"]})
/// assert np.allclose(encoder.transform(new)[:, 0], [11.0, 5.4])
/// crossed = TargetEncoder(target_type="continuous", cv=2, random_state=42).fit_transform(ds[["city"]], ds["y"])
/// assert crossed.shape == (10, 1)
///
/// prep = ColumnTransformer([("te", TargetEncoder(target_type="continuous", cv=2, random_state=42), ["city"])])
/// pipe = Pipeline([("prep", prep), ("model", LinearRegression())]).fit(ds[["city"]], ds["y"])
/// assert len(pipe.predict(new)) == 2
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TargetEncoder {
    target_type: String,
    smooth: Option<f64>,
    cv: usize,
    shuffle: bool,
    random_state: u64,
    columns: Vec<String>,
    /// The encoded columns, learned by `fit`.
    pub feature_names_in_: Vec<String>,
    /// Each encoded column's categories, sorted as text; a missing value is last, as `None`.
    pub categories_: IndexMap<String, Vec<Option<String>>>,
    /// Each column's encoding per class (one list for a binary or continuous target), in the
    /// order of `categories_`, learned on every row.
    pub encodings_: IndexMap<String, Vec<Vec<f64>>>,
    /// `"binary"`, `"multiclass"` or `"continuous"`.
    pub target_type_: String,
    /// The target's classes, sorted; empty for a continuous target.
    pub classes_: Vec<String>,
    /// The mean of the (encoded) target over every row, per class.
    pub target_mean_: Vec<f64>,
}

impl Default for TargetEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// A target as one f64 column per encoded output: the value, or each class's 0 / 1.
struct Target {
    kind: &'static str,
    classes: Vec<String>,
    columns: Vec<Vec<f64>>,
    /// The class code of each row, for the stratified folds.
    labels: Option<Series>,
}

/// The categories of a column and each row's place in them.
struct Codes {
    categories: Vec<Option<String>>,
    codes: Vec<u32>,
}

impl TargetEncoder {
    /// `smooth` "auto", 5 shuffled folds, `random_state` 42.
    pub fn new() -> Self {
        Self {
            target_type: "auto".into(),
            smooth: None,
            cv: 5,
            shuffle: true,
            random_state: 42,
            columns: Vec::new(),
            feature_names_in_: Vec::new(),
            categories_: IndexMap::new(),
            encodings_: IndexMap::new(),
            target_type_: String::new(),
            classes_: Vec::new(),
            target_mean_: Vec::new(),
        }
    }

    /// What the target is: `"auto"` (the default: scikit-learn's `type_of_target`, where whole
    /// numbers, even as floats, are classes), `"continuous"`, `"binary"` or `"multiclass"`.
    #[track_caller]
    pub fn target_type(mut self, target_type: &str) -> Self {
        let allowed = ["auto", "continuous", "binary", "multiclass"];
        self.target_type =
            crate::preprocess::one_of("target_type", target_type, &allowed).or_fatal();
        self
    }

    /// The pull toward the overall mean, a number of 0 or more (0: the plain category mean).
    /// Default: scikit-learn's `"auto"`, the empirical Bayes weight.
    #[track_caller]
    pub fn smooth(mut self, smooth: f64) -> Self {
        at_least_zero("smooth", smooth).or_fatal();
        self.smooth = Some(smooth);
        self
    }

    /// The folds of `fit_transform`, 2 or more. Default 5.
    #[track_caller]
    pub fn cv(mut self, cv: usize) -> Self {
        check(cv >= 2, "cv", cv, "2 folds or more");
        self.cv = cv;
        self
    }

    /// Shuffle the rows before the folds of `fit_transform`. Default `true`, as in
    /// scikit-learn.
    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// The seed of the shuffle, 0 to 2^32 − 1 as in numpy. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        crate::error::OrFatal::or_fatal(crate::models::folds::seed_rule(random_state));
        self.random_state = random_state;
        self
    }

    /// The columns to encode, of any type. Default: every text and boolean column.
    pub fn columns(mut self, columns: &[&str]) -> Self {
        self.columns = columns.iter().map(|c| c.to_string()).collect();
        self
    }

    /// Learns every category's encoding from all the rows.
    #[track_caller]
    pub fn fit(&mut self, dataset: &Dataset, target: &str) {
        self.try_fit(dataset, target).or_fatal()
    }

    /// [`Self::fit`] that returns the error: a missing column, or a target with nulls or one
    /// class.
    pub fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let (y, codes) = self.prepare(dataset, target)?;
        self.fit_prepared(dataset.height(), &y, &codes);
        Ok(())
    }

    /// What `fit` learns from the target and codes that `prepare` made.
    fn fit_prepared(&mut self, rows: usize, y: &Target, codes: &[Codes]) {
        let all: Vec<u32> = (0..rows as u32).collect();
        self.target_mean_ = y.columns.iter().map(|c| mean(c, &all)).collect();
        self.encodings_ = (self.feature_names_in_.iter().zip(codes))
            .map(|(name, c)| {
                let per_class: Vec<Vec<f64>> = (y.columns.iter().zip(&self.target_mean_))
                    .map(|(column, m)| self.encode(&c.codes, c.categories.len(), column, &all, *m))
                    .collect();
                (name.clone(), per_class)
            })
            .collect();
        self.categories_ = (self.feature_names_in_.iter().zip(codes))
            .map(|(name, c)| (name.clone(), c.categories.clone()))
            .collect();
        (self.target_type_, self.classes_) = (y.kind.into(), y.classes.clone());
    }

    /// The encoded columns of new rows, from what `fit` learned; the other columns pass
    /// through.
    #[track_caller]
    pub fn transform(&self, dataset: &Dataset) -> Dataset {
        self.try_transform(dataset).or_fatal()
    }

    /// [`Self::transform`] that returns the error: not fitted, or a column `fit` saw is
    /// missing.
    pub fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        if self.encodings_.is_empty() {
            return Err(ModelError::NotFitted {
                model: "TargetEncoder",
            });
        }
        // The lookup a `ColumnTransformer` runs, so a number matches its category whatever
        // its type (the integer 1 is the float 1.0). Only the encoded columns must be finite.
        let outputs: Exprs = self.exprs(&identity(dataset))?;
        no_infinity(dataset, &outputs, "TargetEncoder", false)?;
        Ok(apply(dataset, &outputs)?)
    }

    /// Cross-fitted encodings of the training rows: each fold encoded by the other folds,
    /// with scikit-learn's folds. `fit` runs too, so `transform` then encodes new rows.
    #[track_caller]
    pub fn fit_transform(&mut self, dataset: &Dataset, target: &str) -> Dataset {
        self.try_fit_transform(dataset, target).or_fatal()
    }

    /// [`Self::fit_transform`] that returns the error.
    pub fn try_fit_transform(
        &mut self,
        dataset: &Dataset,
        target: &str,
    ) -> Result<Dataset, ModelError> {
        crate::preprocess::all_or_nothing(self, |this| {
            crate::models::folds::seed_rule(this.random_state)?; // before the setters below, which panic
            // Only from a loaded file: the `cv` setter refuses it.
            crate::models::rule(this.cv >= 2, "cv", this.cv, "2 folds or more")?;
            let (y, codes) = this.prepare(dataset, target)?;
            let n: usize = dataset.height();
            this.fit_prepared(n, &y, &codes);
            let tests: Vec<Vec<IdxSize>> = match &y.labels {
                Some(labels) => {
                    let frame: DataFrame = DataFrame::new(n, vec![Column::from(labels.clone())])?;
                    let splitter = StratifiedKFold::new()
                        .n_splits(this.cv)
                        .shuffle(this.shuffle)
                        .random_state(this.random_state);
                    splitter
                        .try_split(&Dataset::new(frame, ""), labels.name())?
                        .into_iter()
                        .map(|f| f.1)
                        .collect()
                }
                None => KFold::new()
                    .n_splits(this.cv)
                    .shuffle(this.shuffle)
                    .random_state(this.random_state)
                    .test_rows(n)?,
            };
            let mut fold_of: Vec<usize> = vec![0; n];
            for (i, rows) in tests.iter().enumerate() {
                rows.iter().for_each(|r| fold_of[*r as usize] = i);
            }
            let trains: Vec<Vec<u32>> = (0..tests.len())
                .map(|i| {
                    (0..n as u32)
                        .filter(|r| fold_of[*r as usize] != i)
                        .collect()
                })
                .collect();
            let encoded: Vec<Vec<Vec<f64>>> = THREAD_POOL.install(|| {
                codes
                    .par_iter()
                    .map(|c| {
                        y.columns
                            .iter()
                            .map(|column| {
                                let mut out: Vec<f64> = vec![0.0; n];
                                for (train, test) in trains.iter().zip(&tests) {
                                    let m: f64 = mean(column, train);
                                    let encoding: Vec<f64> =
                                        this.encode(&c.codes, c.categories.len(), column, train, m);
                                    for row in test {
                                        out[*row as usize] =
                                            encoding[c.codes[*row as usize] as usize];
                                    }
                                }
                                out
                            })
                            .collect()
                    })
                    .collect()
            });
            this.output(dataset, encoded)
        })
    }

    /// The encoded target and every encoded column's codes; sets `feature_names_in_`.
    fn prepare(
        &mut self,
        dataset: &Dataset,
        target: &str,
    ) -> Result<(Target, Vec<Codes>), ModelError> {
        let names: Vec<String> = if self.columns.is_empty() {
            (dataset.columns().into_iter())
                .filter(|c| c != target)
                .filter(|c| {
                    dataset.column(c).is_ok_and(|s| {
                        matches!(
                            s.dtype(),
                            DataType::String
                                | DataType::Boolean
                                | DataType::Categorical(..)
                                | DataType::Enum(..)
                        )
                    })
                })
                .collect()
        } else {
            self.columns.clone()
        };
        if names.is_empty() {
            return Err(ModelError::NoFeatures {
                target: target.into(),
            });
        }
        if let Some(name) = names
            .iter()
            .enumerate()
            .find(|(i, n)| names[..*i].contains(n))
            .map(|(_, n)| n)
        {
            return Err(crate::models::rule(
                false,
                "columns",
                format!("'{name}' twice"),
                "each column once",
            )
            .unwrap_err());
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        finite(&dataset.try_select(&refs)?, "TargetEncoder")?; // scikit-learn: "Input X contains infinity"
        let y: Target = target_columns(dataset, target, &self.target_type)?;
        // The sums of a category must stay in range.
        let largest: f64 = y
            .columns
            .iter()
            .flatten()
            .fold(0.0, |a, v| f64::max(a, v.abs()));
        crate::models::rule(
            largest <= 1e300,
            "target",
            format!("{largest:e}"),
            "values within 1e300, whose sums stay in range: scale the target",
        )?;
        let codes: Vec<Codes> = THREAD_POOL.install(|| {
            names
                .par_iter()
                .map(|name| codes(dataset, name))
                .collect::<Result<_, ModelError>>()
        })?;
        self.feature_names_in_ = names;
        Ok((y, codes))
    }

    /// The encoding of each category from the rows `rows`, scikit-learn's
    /// `_fit_encoding_fast` and `_fit_encoding_fast_auto_smooth`.
    fn encode(&self, codes: &[u32], k: usize, y: &[f64], rows: &[u32], mean: f64) -> Vec<f64> {
        let (mut sums, mut counts): (Vec<f64>, Vec<f64>) = (vec![0.0; k], vec![0.0; k]);
        for row in rows {
            let (c, v) = (codes[*row as usize] as usize, y[*row as usize]);
            sums[c] += v;
            counts[c] += 1.0;
        }
        match self.smooth {
            // A category these rows never hold gets the prior, as in scikit-learn: with
            // `smooth(0.0)` its 0 / 0 would be NaN.
            Some(m) => (0..k)
                .map(|c| match counts[c] == 0.0 {
                    true => mean,
                    false => match (sums[c] + m * mean) / (counts[c] + m) {
                        // m · mean past f64 (smooth 1e308): the same blend as a weight.
                        blend if blend.is_finite() => blend,
                        _ => {
                            let weight: f64 = counts[c] / (counts[c] + m);
                            weight * (sums[c] / counts[c]) + (1.0 - weight) * mean
                        }
                    },
                })
                .collect(),
            None => {
                let means: Vec<f64> = (0..k).map(|c| sums[c] / counts[c]).collect();
                // The squared deviations, in units of `scale`.
                let spread = |scale: f64| -> (Vec<f64>, f64) {
                    let mut squares: Vec<f64> = vec![0.0; k];
                    let mut variance: f64 = 0.0;
                    for row in rows {
                        let (c, v) = (codes[*row as usize] as usize, y[*row as usize]);
                        squares[c] += ((v - means[c]) / scale) * ((v - means[c]) / scale);
                        variance += ((v - mean) / scale) * ((v - mean) / scale);
                    }
                    (squares, variance / rows.len() as f64)
                };
                let (mut squares, mut variance): (Vec<f64>, f64) = spread(1.0);
                // Squares past f64's range (y near 1e160) would make every lambda 0 / 0 and every
                // category the prior. lambda is the same in any unit, so measure in the target's
                // own size, only then: the usual case keeps scikit-learn's arithmetic.
                if !variance.is_finite() || squares.iter().any(|s| !s.is_finite()) {
                    let size: f64 = rows
                        .iter()
                        .map(|r| (y[*r as usize] - mean).abs())
                        .fold(0.0, f64::max);
                    if size.is_finite() && size > 0.0 {
                        (squares, variance) = spread(size);
                    }
                }
                (0..k)
                    .map(|c| {
                        let lambda: f64 =
                            variance * counts[c] / (variance * counts[c] + squares[c] / counts[c]);
                        if lambda.is_nan() {
                            mean
                        } else {
                            lambda * means[c] + (1.0 - lambda) * mean
                        }
                    })
                    .collect()
            }
        }
    }

    /// `dataset` with each encoded column replaced by its output columns, in place.
    fn output(
        &self,
        dataset: &Dataset,
        encoded: Vec<Vec<Vec<f64>>>,
    ) -> Result<Dataset, ModelError> {
        let mut by_name: IndexMap<&str, Vec<Vec<f64>>> = self
            .feature_names_in_
            .iter()
            .map(String::as_str)
            .zip(encoded)
            .collect();
        let mut columns: Vec<Column> = Vec::new();
        for column in dataset.dataframe().columns() {
            match by_name.swap_remove(column.name().as_str()) {
                Some(outputs) if outputs.len() == 1 => {
                    let values: Vec<f64> = outputs.into_iter().next().unwrap_or_default();
                    columns.push(Series::new(column.name().clone(), values).into());
                }
                Some(outputs) => {
                    for (class, values) in self.classes_.iter().zip(outputs) {
                        columns.push(
                            Series::new(format!("{}_{class}", column.name()).into(), values).into(),
                        );
                    }
                }
                None => columns.push(column.clone()),
            }
        }
        if let Some(name) = by_name.keys().next() {
            return Err(crate::preprocess::PreprocessError::MissingColumn {
                column: name.to_string(),
            }
            .into());
        }
        let mut seen: Exprs = Exprs::new();
        for column in &columns {
            clash(&seen, column.name())?;
            seen.insert(column.name().to_string(), lit(0));
        }
        let frame: DataFrame = DataFrame::new(dataset.height(), columns)?;
        // A column the encoder leaves alone keeps its stats and role (an id set by hand stays an
        // id, so no model fits on it).
        Ok(dataset.reshaped(frame, |name| {
            !self.feature_names_in_.iter().any(|f| f == name)
        }))
    }
}

/// The name the target takes next to the features while a pipeline fits the encoder.
const TARGET: &str = "__rusmlai_target__";

/// A step of a `ColumnTransformer`: it fits only with the target, which a `Pipeline` passes.
impl Transform for TargetEncoder {
    fn reads_stats(&self) -> bool {
        false
    }

    fn try_fit(&mut self, _dataset: &Dataset) -> Result<(), PreprocessError> {
        Err(PreprocessError::NeedsTarget {
            step: "TargetEncoder",
        })
    }

    /// Fits on every row, and gives the cross-fitted encodings of the training rows.
    fn try_fit_with_target(
        &mut self,
        dataset: &Dataset,
        y: &Series,
    ) -> Result<Option<Dataset>, PreprocessError> {
        // One value per row: Polars would spread a lone value over every row (scikit-learn
        // refuses any other length).
        if y.len() != dataset.height() {
            return Err(PreprocessError::InvalidOption {
                option: "y",
                value: format!("{} values", y.len()),
                expected: format!("one target value per row ({} rows)", dataset.height()),
            });
        }
        // A name no feature has, so a feature named like it keeps its values.
        let mut target: String = TARGET.into();
        while dataset.columns().contains(&target) {
            target.push('_');
        }
        let mut frame: DataFrame = dataset.dataframe().clone();
        frame.with_column(y.clone().with_name(target.as_str().into()).into_column())?;
        // Every column the step is given is encoded, numbers too, as in scikit-learn; the
        // setting stays as it was.
        let all: Vec<String> = if self.columns.is_empty() {
            dataset.columns()
        } else {
            self.columns.clone()
        };
        let columns: Vec<String> = std::mem::replace(&mut self.columns, all);
        let encoded =
            TargetEncoder::try_fit_transform(self, &dataset.reshaped(frame, |_| true), &target);
        self.columns = columns;
        let encoded: Dataset = encoded.map_err(|e| PreprocessError::Step(e.to_string()))?;
        Ok(Some(encoded.try_drop(&[target.as_str()])?))
    }

    /// Each encoded column as a lookup of its categories (an unknown one: the mean of all
    /// rows; a missing value: its own encoding, if `fit` saw one); the others unchanged.
    fn exprs(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        if self.encodings_.is_empty() {
            let column: String = inputs.keys().next().cloned().unwrap_or_default();
            return Err(PreprocessError::NotFitted {
                transformer: "TargetEncoder",
                column,
            });
        }
        if let Some(column) = self
            .feature_names_in_
            .iter()
            .find(|name| !inputs.contains_key(*name))
        {
            return Err(PreprocessError::MissingColumn {
                column: column.clone(),
            });
        }
        let mut out: Exprs = Exprs::new();
        for (name, expr) in inputs {
            let Some(per_class) = self.encodings_.get(name) else {
                clash(&out, name)?;
                out.insert(name.clone(), expr.clone());
                continue;
            };
            let broken = |what: &str| {
                PreprocessError::Step(format!(
                    "TargetEncoder's learned values for column '{name}' are broken: {what}"
                ))
            };
            let categories: &[Option<String>] = self
                .categories_
                .get(name)
                .ok_or_else(|| broken("no categories_"))?;
            // The categories are sorted with a missing value last.
            let known: Vec<String> = categories.iter().flatten().cloned().collect();
            let classes: usize = if per_class.len() == 1 {
                1
            } else {
                self.classes_.len()
            };
            if per_class.len() != classes
                || self.target_mean_.len() < per_class.len()
                || per_class.iter().any(|e| e.len() < known.len())
            {
                return Err(broken(
                    "encodings_, classes_ and target_mean_ of other lengths",
                ));
            }
            let expr: Expr = nan_as_null(expr.clone());
            for (i, (encoding, mean)) in per_class.iter().zip(&self.target_mean_).enumerate() {
                let missing: f64 = encoding.get(known.len()).copied().unwrap_or(*mean);
                let mapped: Expr = lookup(
                    expr.clone(),
                    &known,
                    encoding[..known.len()].to_vec(),
                    Some(*mean),
                );
                let named: String = match per_class.len() {
                    1 => name.clone(),
                    _ => format!("{name}_{}", self.classes_[i]),
                };
                clash(&out, &named)?;
                out.insert(
                    named,
                    when(expr.clone().is_null())
                        .then(lit(missing))
                        .otherwise(mapped),
                );
            }
        }
        Ok(out)
    }
}

/// A class column `{column}_{class}` named like another output (a column "a_x" beside "a"
/// with class "x") would overwrite it.
fn clash(out: &Exprs, name: &str) -> Result<(), PreprocessError> {
    match out.contains_key(name) {
        true => Err(PreprocessError::InvalidOption {
            option: "TargetEncoder",
            value: format!("column '{name}' comes out twice"),
            expected: "columns and classes whose names join into new names: rename a column".into(),
        }),
        false => Ok(()),
    }
}

/// The mean of `y` over `rows`.
fn mean(y: &[f64], rows: &[u32]) -> f64 {
    rows.iter().map(|r| y[*r as usize]).sum::<f64>() / rows.len() as f64
}

/// The target as scikit-learn's `type_of_target` sees it: whole numbers, text or booleans with
/// one or two classes are binary (one class encodes as 0), with more multiclass; a float with a
/// fraction is continuous.
fn target_columns(
    dataset: &Dataset,
    target: &str,
    target_type: &str,
) -> Result<Target, ModelError> {
    let labels = match target_type {
        "continuous" => Err(ModelError::ContinuousTarget {
            column: target.into(),
            value: f64::NAN,
        }),
        // Told the target holds classes, scikit-learn label-encodes it, fractions too.
        "binary" | "multiclass" => match label_target(dataset, target) {
            Err(ModelError::ContinuousTarget { .. }) => label_codes(dataset, target),
            labels => labels,
        },
        _ => label_target(dataset, target),
    };
    if let Ok((classes, _)) = &labels {
        let two: bool = classes.len() <= 2;
        if (target_type == "binary" && !two) || (target_type == "multiclass" && two) {
            return Err(ModelError::InvalidSetting {
                setting: "target_type",
                value: format!("{target_type} with {} classes", classes.len()),
                expected: "\"binary\" for 2 classes, \"multiclass\" for more",
            });
        }
    }
    match labels {
        Ok((classes, codes)) => {
            let codes: Vec<f64> = codes.f64()?.into_no_null_iter().collect();
            let labels: Series = Series::new(
                "\0class".into(),
                codes.iter().map(|c| *c as i64).collect::<Vec<i64>>(),
            );
            let one = |k: f64| {
                codes
                    .iter()
                    .map(|c| f64::from(u8::from(*c == k)))
                    .collect::<Vec<f64>>()
            };
            let (kind, columns) = if classes.len() <= 2 {
                ("binary", vec![one(1.0)])
            } else {
                (
                    "multiclass",
                    (0..classes.len()).map(|k| one(k as f64)).collect(),
                )
            };
            Ok(Target {
                kind,
                classes,
                columns,
                labels: Some(labels),
            })
        }
        Err(ModelError::ContinuousTarget { .. }) => {
            numeric_target(dataset, target)?; // no nulls, NaN or infinity, as for a regressor
            let y: Series = dataset
                .column(target)?
                .cast(&DataType::Float64)?
                .as_materialized_series()
                .clone();
            Ok(Target {
                kind: "continuous",
                classes: Vec::new(),
                columns: vec![y.f64()?.into_no_null_iter().collect()],
                labels: None,
            })
        }
        Err(error) => Err(error),
    }
}

/// A column's categories, sorted as text with a missing value (null or NaN) last, and each
/// row's code.
fn codes(dataset: &Dataset, name: &str) -> Result<Codes, ModelError> {
    let column: Column = nan_to_null(dataset.column(name)?.clone())?;
    // -0.0 and 0.0 are one category, as in scikit-learn and in `transform`'s lookup.
    let column: Column = match column.dtype().is_float() {
        true => {
            let floats: Column = column.cast(&DataType::Float64)?;
            let zeroed = floats
                .f64()?
                .apply_values(|v| if v == 0.0 { 0.0 } else { v });
            zeroed.into_column().cast(column.dtype())?
        }
        false => column,
    };
    let text = crate::utils::as_text(&column)?;
    let text = text.str()?;
    let mut seen: PlHashMap<Option<&str>, u32> = PlHashMap::default();
    let first: Vec<u32> = text
        .iter()
        .map(|v| {
            let next: u32 = seen.len() as u32;
            *seen.entry(v).or_insert(next)
        })
        .collect();
    let mut categories: Vec<Option<&str>> = seen.keys().copied().collect();
    categories.sort_by(|a, b| match (a, b) {
        (None, None) => std::cmp::Ordering::Equal,
        (None, _) => std::cmp::Ordering::Greater,
        (_, None) => std::cmp::Ordering::Less,
        (Some(a), Some(b)) => a.cmp(b),
    });
    let mut sorted: Vec<u32> = vec![0; categories.len()];
    for (place, category) in categories.iter().enumerate() {
        sorted[seen[category] as usize] = place as u32;
    }
    Ok(Codes {
        categories: categories
            .into_iter()
            .map(|c| c.map(str::to_string))
            .collect(),
        codes: first.into_iter().map(|c| sorted[c as usize]).collect(),
    })
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;

    /// The rows of `analysis/2026-11-18/new-features/target-encoder-parity.py`.
    fn rows() -> Dataset {
        let n: usize = 300;
        let city: Vec<Option<String>> = (0..n)
            .map(|k| (k % 31 != 0).then(|| format!("c{}", k * 7 % 9)))
            .collect();
        let tier: Vec<String> = (0..n).map(|k| format!("t{}", k * 5 % 4)).collect();
        let cont: Vec<f64> = (0..n)
            .map(|k| (k * 13 % 17) as f64 + 0.5 * (k * 7 % 9) as f64 + 0.25)
            .collect();
        let bin: Vec<&str> = (0..n)
            .map(|k| {
                if (k * 11 % 7) + (k * 7 % 9) > 7 {
                    "yes"
                } else {
                    "no"
                }
            })
            .collect();
        let multi: Vec<&str> = (0..n)
            .map(|k| ["a", "b", "c"][(k * 13 % 17 + k * 7 % 9) % 3])
            .collect();
        Dataset::new(
            df!("city" => city, "tier" => tier, "cont" => cont, "bin" => bin, "multi" => multi)
                .unwrap(),
            "",
        )
    }

    #[test]
    fn a_seed_read_from_a_file_is_an_error_not_a_panic() {
        let mut json: serde_json::Value = serde_json::to_value(TargetEncoder::new()).unwrap();
        json["random_state"] = (1u64 << 32).into();
        let mut encoder: TargetEncoder = serde_json::from_value(json).unwrap();
        let ds: Dataset = rows().select(&["city", "bin"]);
        assert!(
            encoder
                .try_fit_transform(&ds, "bin")
                .unwrap_err()
                .to_string()
                .contains("4294967295")
        );
    }

    fn close(got: &[f64], want: &[f64]) {
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-10),
            "{got:?}\nwant {want:?}"
        );
    }

    fn check(
        target: &str,
        encoder: TargetEncoder,
        encodings: &[&[f64]],
        first: &[f64],
        sums: &[f64],
    ) {
        let ds: Dataset = rows().select(&["city", "tier", target]);
        let mut encoder = encoder;
        let out: Dataset = encoder.try_fit_transform(&ds, target).unwrap();
        let names: Vec<String> = out.columns().into_iter().filter(|c| c != target).collect();
        let firsts: Vec<f64> = names.iter().map(|c| out.to_list(c)[0]).collect();
        let totals: Vec<f64> = names.iter().map(|c| out.to_list(c).iter().sum()).collect();
        close(&firsts, first);
        assert!(
            totals.iter().zip(sums).all(|(g, w)| (g - w).abs() < 1e-8),
            "{totals:?}\nwant {sums:?}"
        );
        let learned: Vec<&Vec<f64>> = encoder.encodings_.values().flatten().collect();
        for (got, want) in learned.iter().zip(encodings) {
            close(&got[..4], want);
        }
    }

    #[test]
    fn cross_fitted_encodings_are_scikit_learn_s() {
        check(
            "cont",
            TargetEncoder::new(),
            &[
                &[
                    8.609061746517781,
                    8.823341242812491,
                    9.431049967869521,
                    9.97667961708376,
                ],
                &[
                    9.730265603407542,
                    10.335224660483275,
                    10.65798989864421,
                    10.24992743136355,
                ],
            ],
            &[12.118493071840197, 9.71293350836293],
            &[3072.966048649826, 3079.7200675223103],
        );
        check(
            "bin",
            TargetEncoder::new(),
            &[
                &[0.0, 0.0, 0.16101162672975225, 0.316048190921367],
                &[
                    0.4269271623372987,
                    0.4532453805464398,
                    0.4532453805464398,
                    0.4532453805464398,
                ],
            ],
            &[0.44458325622772554, 0.3843143403006731],
            &[132.68199919855613, 134.03339010111574],
        );
        check(
            "multi",
            TargetEncoder::new(),
            &[
                &[
                    0.31291961159709397,
                    0.31291961159709397,
                    0.31291961159709397,
                    0.3734424311079521,
                ],
                &[
                    0.37367052706216025,
                    0.3131109662894721,
                    0.3131109662894721,
                    0.3434297123419359,
                ],
            ],
            &[
                0.29078221696478995,
                0.2912371134020618,
                0.41624958379798216,
                0.3215626940645338,
                0.35671154448271236,
                0.32170373240578876,
            ],
            &[
                97.75855822468031,
                99.41702012474659,
                102.64440895644647,
                97.71775439019356,
                100.41343254820217,
                101.85916090769216,
            ],
        );
        check(
            "cont",
            TargetEncoder::new().smooth(3.0).random_state(7).cv(3),
            &[
                &[
                    8.70657142857143,
                    8.906571428571429,
                    9.478,
                    9.992285714285714,
                ],
                &[
                    9.743333333333334,
                    10.333076923076923,
                    10.647179487179487,
                    10.24974358974359,
                ],
            ],
            &[11.7365625, 10.094086538461537],
            &[3062.349150257548, 3062.9474695615054],
        );
    }

    #[test]
    fn new_rows_take_the_full_fit_and_unknowns_the_mean() {
        let ds: Dataset = rows().select(&["city", "tier", "bin"]);
        let mut encoder = TargetEncoder::new();
        encoder.try_fit(&ds, "bin").unwrap();
        assert_eq!(encoder.target_type_, "binary");
        let new: Dataset = Dataset::new(
            df!("city" => [Some("c1"), Some("zz"), None], "tier" => ["t0", "t1", "t9"]).unwrap(),
            "",
        );
        let out: Dataset = encoder.try_transform(&new).unwrap();
        close(
            &out.to_list("city"),
            &[0.0, 0.44666666666666666, 0.40413047041468614],
        );
        close(
            &out.to_list("tier"),
            &[0.4269271623372987, 0.4532453805464398, 0.44666666666666666],
        );
        assert!(
            TargetEncoder::new().try_transform(&new).is_err_and(
                |e| format!("{e:?}").starts_with(r#"NotFitted { model: "TargetEncoder""#)
            )
        );
    }

    /// Against `analysis/2026-11-20/target-pipeline/parity.py`: the coefficients come from the
    /// cross-fitted encodings of the training rows, the predictions of new rows from `fit`'s.
    #[test]
    fn a_pipeline_passes_the_target_and_matches_scikit_learn() {
        use crate::{
            models::{LinearRegression, Model, Regressor},
            pipeline::Pipeline,
            preprocess::ColumnTransformer,
            steps,
        };
        let n: usize = 60;
        let city: Vec<&str> = (0..n).map(|i| ["a", "b", "c", "d"][i * 7 % 4]).collect();
        let shop: Vec<&str> = (0..n).map(|i| ["x", "y", "z"][i * 5 % 3]).collect();
        let hours: Vec<f64> = (0..n).map(|i| (i * 13 % 17) as f64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let c: f64 = match city[i] {
                    "a" => 3.0,
                    "b" => -2.0,
                    "c" => 1.0,
                    _ => 0.5,
                };
                hours[i] * 0.5
                    + c
                    + (i * 11 % 7) as f64 * 0.3
                    + if shop[i] == "y" { 1.5 } else { 0.0 }
            })
            .collect();
        let ds = Dataset::new(
            polars::df!("city" => city, "shop" => shop, "hours" => hours, "y" => y).unwrap(),
            "",
        );
        let prep = ColumnTransformer::new()
            .add(
                "te",
                &["city", "shop"],
                steps![TargetEncoder::new().target_type("continuous")],
            )
            .remainder("passthrough");
        let mut pipe = Pipeline::new(prep, LinearRegression::new());
        pipe.fit(&ds, "y");
        let close =
            |got: &[f64], want: &[f64]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9);
        let coef: Vec<f64> = pipe.model.coef_.clone();
        assert!(
            close(
                &coef,
                &[1.1647879279007598, 0.7398228159441206, 0.5762015579359514]
            ),
            "{coef:?}"
        );
        assert!((pipe.model.intercept_ - -9.745049009831849).abs() < 1e-9);
        let train: Vec<f64> = pipe
            .predict(&ds)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .take(4)
            .collect();
        assert!(
            close(
                &train,
                &[
                    3.2474099098117044,
                    8.381789109018158,
                    8.041315238251858,
                    1.5771277714674081
                ]
            ),
            "{train:?}"
        );
        let new = Dataset::new(polars::df!("city" => ["a", "d", "q"], "shop" => ["z", "y", "x"], "hours" => [1.0, 5.0, 2.0]).unwrap(), "");
        let predicted: Vec<f64> = pipe
            .predict(&new)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert!(
            close(
                &predicted,
                &[3.8709633658787297, 4.955593602702381, 2.2493783225432473]
            ),
            "{predicted:?}"
        );
    }

    #[test]
    fn without_the_target_or_before_another_step_it_says_why() {
        use crate::{
            preprocess::{ColumnTransformer, StandardScaler, Transform},
            steps,
        };
        let ds = Dataset::new(
            polars::df!("city" => ["a", "b", "a", "b"], "y" => [1.0, 2.0, 3.0, 4.0]).unwrap(),
            "",
        );
        let mut alone = ColumnTransformer::new().add("te", &["city"], steps![TargetEncoder::new()]);
        let error: String = alone.try_fit(&ds).unwrap_err().to_string();
        assert!(error.contains("learns from the target"), "{error}");
        let mut before = ColumnTransformer::new().add(
            "te",
            &["city"],
            steps![
                TargetEncoder::new().target_type("continuous").cv(2),
                StandardScaler::new()
            ],
        );
        let y: Series = ds
            .dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series()
            .clone();
        let error: String = before
            .try_fit_with_target(&ds.drop(&["y"]), &y)
            .unwrap_err()
            .to_string();
        assert!(error.contains("last step of its add"), "{error}");
    }

    #[test]
    fn a_target_of_another_length_is_refused_and_untouched_columns_keep_their_roles() {
        use crate::{metadata::dataset::role::ColumnRole, preprocess::Transform};
        let mut ds = Dataset::new(df!("city" => ["a", "b", "a", "b", "a", "b"], "code" => [7i64, 3, 9, 1, 5, 2], "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(), "");
        ds.set_role("code", ColumnRole::Identifier);
        let out: Dataset = TargetEncoder::new()
            .columns(&["city"])
            .target_type("continuous")
            .cv(2)
            .fit_transform(&ds, "y");
        assert_eq!(out.role("code"), ColumnRole::Identifier);
        let (x, mut te): (Dataset, TargetEncoder) = (
            ds.drop(&["y"]),
            TargetEncoder::new().target_type("continuous").cv(2),
        );
        // One value for six rows: Polars would spread it over every row.
        let one: Series = Series::new("y".into(), [1.0]);
        assert!(
            te.try_fit_with_target(&x.select(&["city"]), &one)
                .unwrap_err()
                .to_string()
                .contains("one target value per row")
        );
        let y: Series = ds
            .dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series()
            .clone();
        let mut ct = crate::preprocess::ColumnTransformer::new()
            .add("te", &["city"], crate::steps![te])
            .remainder("passthrough");
        let out: Dataset = ct.try_fit_with_target(&x, &y).unwrap().unwrap();
        assert_eq!(out.role("code"), ColumnRole::Identifier);
    }

    #[test]
    fn minus_zero_and_zero_are_one_category() {
        // scikit-learn, smooth=0: x = [-0.0, 0.0, 1.0, 1.0], y = [0, 4, 10, 10] learns two
        // categories and gives [2, 2, 10, 10]; the same with the zeros' signs swapped.
        for zeros in [[-0.0, 0.0], [0.0, -0.0]] {
            let ds: Dataset = Dataset::new(
                df!("x" => [zeros[0], zeros[1], 1.0, 1.0], "y" => [0.0, 4.0, 10.0, 10.0]).unwrap(),
                "",
            );
            let mut te: TargetEncoder = TargetEncoder::new()
                .columns(&["x"])
                .target_type("continuous")
                .smooth(0.0);
            te.fit(&ds, "y");
            assert_eq!(te.categories_["x"].len(), 2);
            assert_eq!(te.transform(&ds).to_list("x"), [2.0, 2.0, 10.0, 10.0]);
        }
    }

    #[test]
    fn a_target_of_one_class_fits_and_encodes_as_zero() {
        // scikit-learn: y = [0, 0, 0, 0] is binary, every encoding 0, an unseen "z" too; the
        // same for y = [1, 1, 1, 1] (its one class is code 0).
        for class in [0i64, 1] {
            let ds: Dataset = Dataset::new(
                df!("x" => ["a", "b", "a", "b"], "y" => [class; 4]).unwrap(),
                "",
            );
            let mut te: TargetEncoder = TargetEncoder::new().columns(&["x"]);
            te.try_fit(&ds, "y").unwrap();
            assert_eq!(te.target_type_, "binary");
            assert_eq!(
                te.transform(&Dataset::new(df!("x" => ["a", "z"]).unwrap(), ""))
                    .to_list("x"),
                [0.0, 0.0]
            );
        }
    }

    #[test]
    fn numbers_match_their_category_whatever_their_type() {
        // TargetEncoder(target_type="continuous", smooth=0.0).fit([[0], [0], [1], [1]], y)
        // .transform([[0.0], [1.0]]) == [[0.0], [10.0]], and the same for [-0.0, 1.0].
        let fit: Dataset = Dataset::new(
            df!("c" => [0i64, 0, 1, 1], "y" => [0.0, 0.0, 10.0, 10.0]).unwrap(),
            "",
        );
        let mut te: TargetEncoder = TargetEncoder::new()
            .target_type("continuous")
            .smooth(0.0)
            .columns(&["c"]);
        te.fit(&fit, "y");
        for c in [[0.0, 1.0], [-0.0, 1.0]] {
            assert_eq!(
                te.transform(&Dataset::new(df!("c" => c).unwrap(), ""))
                    .to_list("c"),
                [0.0, 10.0]
            );
        }
        // In a ColumnTransformer every column given is encoded, numbers too.
        let x: Dataset = fit.drop(&["y"]);
        let mut ct = crate::preprocess::ColumnTransformer::new().add(
            "te",
            &["c"],
            crate::steps![
                TargetEncoder::new()
                    .target_type("continuous")
                    .smooth(0.0)
                    .cv(2)
            ],
        );
        let y: Series = fit
            .dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series()
            .clone();
        ct.try_fit_with_target(&x, &y).unwrap();
        let out: Dataset = ct.transform(&x);
        assert_eq!(out.to_list(&out.columns()[0]), [0.0, 0.0, 10.0, 10.0]);
        // Infinity is refused, as in scikit-learn ("Input X contains infinity").
        let inf: Dataset = Dataset::new(
            df!("c" => [0.0, f64::INFINITY], "y" => [0.0, 1.0]).unwrap(),
            "",
        );
        let error = TargetEncoder::new()
            .target_type("continuous")
            .columns(&["c"])
            .try_fit(&inf, "y")
            .unwrap_err();
        assert!(error.to_string().contains("infinity"), "{error}");
        let error = te.try_transform(&inf).unwrap_err();
        assert!(error.to_string().contains("infinity"), "{error}");
    }

    #[test]
    fn nan_is_the_missing_category_as_a_null_is() {
        // scikit-learn sees NaN and None as one missing category:
        // TargetEncoder(target_type="continuous", smooth=0.0).fit(c, y).transform(c)
        // == [0, 15, 15, 0, 15, 15] for c = [1, nan, None, 1, nan, None].
        let both: Dataset = Dataset::new(
            df!("c" => [Some(1.0), Some(f64::NAN), None, Some(1.0), Some(-f64::NAN), None], "y" => [0.0, 10.0, 20.0, 0.0, 10.0, 20.0]).unwrap(),
            "",
        );
        let mut te: TargetEncoder = TargetEncoder::new()
            .target_type("continuous")
            .smooth(0.0)
            .columns(&["c"]);
        te.fit(&both, "y");
        assert_eq!(
            te.transform(&both).to_list("c"),
            [0.0, 15.0, 15.0, 0.0, 15.0, 15.0]
        );
        // Fit with nulls, transform NaN: the missing category's 30, not the mean.
        let fit: Dataset = Dataset::new(
            df!("c" => [Some(1.0), Some(1.0), None, None, Some(2.0), Some(2.0)], "y" => [0.0, 0.0, 30.0, 30.0, 20.0, 20.0]).unwrap(),
            "",
        );
        te.fit(&fit, "y");
        assert_eq!(
            te.transform(&Dataset::new(df!("c" => [f64::NAN, 1.0]).unwrap(), ""))
                .to_list("c"),
            [30.0, 0.0]
        );
        // Cross fitting with NaN: TargetEncoder(.., cv=2, shuffle=False) and
        // (.., shuffle=True, random_state=42).fit_transform.
        let nan: Dataset = Dataset::new(
            df!("c" => [1.0, 1.0, f64::NAN, f64::NAN, 2.0, 2.0], "y" => [0.0, 0.0, 10.0, 10.0, 20.0, 20.0]).unwrap(),
            "",
        );
        for (shuffle, want) in [
            (
                false,
                [50.0 / 3.0, 50.0 / 3.0, 10.0, 10.0, 10.0 / 3.0, 10.0 / 3.0],
            ),
            (
                true,
                [40.0 / 3.0, 40.0 / 3.0, 20.0 / 3.0, 20.0 / 3.0, 20.0, 20.0],
            ),
        ] {
            let mut te: TargetEncoder = TargetEncoder::new()
                .target_type("continuous")
                .smooth(0.0)
                .cv(2)
                .shuffle(shuffle)
                .columns(&["c"]);
            let got: Vec<f64> = te.fit_transform(&nan, "y").to_list("c");
            assert!(
                got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12),
                "shuffle {shuffle}: {got:?}"
            );
        }
    }
}
