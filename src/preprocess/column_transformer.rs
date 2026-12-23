//! [`ColumnTransformer`]: all preprocessing, built with `.add` only.

use std::collections::HashSet;

use indexmap::IndexMap;
use polars::prelude::{DataFrame, Expr, Series};

use crate::utils::col;
use crate::{
    dataset::Dataset,
    error::OrFatal,
    preprocess::{Exprs, PreprocessError, Transform, apply, identity, no_infinity, one_of},
};

/// Runs a list of steps on chosen columns, joins the outputs, and can run more steps on them.
///
/// - `.add(name, columns, steps![..])` runs `steps` in order on `columns`. Outputs are named
///   `{name}__{column}`, like scikit-learn's `get_feature_names_out`.
///   `verbose_feature_names_out(false)` keeps the plain names, which must then be unique, and
///   an add can't name a column that is both an input and an earlier output.
/// - An add can read input columns or the outputs of earlier adds. `&[]` means every input
///   column in the first add, and the joined outputs of every earlier add after that.
/// - An add uses up what it reads. The result is every output that no later add reads, plus the
///   unread input columns when `remainder("passthrough")` is set (the default is `"drop"`).
/// - `fit` reads the cached stats wherever it can. `transform` is one lazy `select`, so adds that
///   don't depend on each other run in parallel inside Polars.
///
/// ```
/// use rusmlai::{prelude::*, steps};
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// let mut prep = ColumnTransformer::new()
///     .add("num", &["age", "cgpa"], steps![SimpleImputer::new().strategy("median"), StandardScaler::new()])
///     .add("cat", &["batch"], steps![OneHotEncoder::new()]);
/// let out = prep.fit_transform(&ds);
/// assert_eq!(
///     out.columns(),
///     ["num__age", "num__cgpa", "cat__batch_B13", "cat__batch_B14", "cat__batch_B15"],
/// );
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.compose import ColumnTransformer
/// from sklearn.impute import SimpleImputer
/// from sklearn.pipeline import make_pipeline
/// from sklearn.preprocessing import OneHotEncoder, StandardScaler
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// prep = ColumnTransformer([
///     ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age", "cgpa"]),
///     ("cat", OneHotEncoder(), ["batch"]),
/// ])
/// prep.fit(ds)
/// assert prep.get_feature_names_out().tolist() == [
///     "num__age", "num__cgpa", "cat__batch_B13", "cat__batch_B14", "cat__batch_B15",
/// ]
/// ```
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct ColumnTransformer {
    adds: Vec<Add>,
    passthrough: bool,
    plain_names: bool,
    input_columns: Vec<String>,
    /// The hash of the rows a step trained its own (cross-fitted) output on, for a `Pipeline`'s
    /// journal to know them again.
    #[serde(default)]
    crossfit: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Add {
    name: String,
    columns: Vec<String>,
    steps: Vec<Box<dyn Transform>>,
}

/// One fitted add, for a file that writes it on its own.
pub(crate) struct Part<'a> {
    pub name: &'a str,
    /// The columns the add reads.
    pub columns: Vec<String>,
    pub steps: &'a [Box<dyn Transform>],
    /// The columns each step reads.
    pub reads: Vec<Vec<String>>,
    /// How many columns the add gives.
    pub width: usize,
}

impl ColumnTransformer {
    pub(crate) fn crossfit(&self) -> Option<&str> {
        self.crossfit.as_deref()
    }

    pub(crate) fn set_crossfit(&mut self, hash: Option<String>) {
        self.crossfit = hash;
    }

    /// An empty column transformer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `steps` in order on `columns`; see [`ColumnTransformer`] for the rules.
    pub fn add(mut self, name: &str, columns: &[&str], steps: Vec<Box<dyn Transform>>) -> Self {
        self.adds.push(Add {
            name: name.into(),
            columns: columns.iter().map(|c| c.to_string()).collect(),
            steps,
        });
        self
    }

    /// `"drop"` (the default) or `"passthrough"`: what happens to input columns no add reads.
    #[track_caller]
    pub fn remainder(mut self, remainder: &str) -> Self {
        self.passthrough =
            one_of("remainder", remainder, &["drop", "passthrough"]).or_fatal() == "passthrough";
        self
    }

    /// `true` (the default) names outputs `{add}__{column}`; `false` keeps `{column}`, and a
    /// name that comes out twice fails `fit`. Later adds read outputs by the same names.
    pub fn verbose_feature_names_out(mut self, verbose: bool) -> Self {
        self.plain_names = !verbose;
        self
    }

    /// The output column names, in order. Empty before `fit`.
    pub fn get_feature_names_out(&self) -> Vec<String> {
        let inputs: Exprs = self
            .input_columns
            .iter()
            .map(|c| (c.clone(), col(c.as_str())))
            .collect();
        self.plan(&inputs)
            .map(|outputs| outputs.into_keys().collect())
            .unwrap_or_default()
    }

    /// The expression of every output column, built from the `inputs` expressions.
    /// The input columns `fit` saw, whether the rest passes through, and whether names stay
    /// without their add's name.
    pub(crate) fn layout(&self) -> (&[String], bool, bool) {
        (&self.input_columns, self.passthrough, self.plain_names)
    }

    /// Each fitted add alone, as [`Part`].
    pub(crate) fn parts(&self) -> Result<Vec<Part<'_>>, PreprocessError> {
        let inputs: Exprs = self
            .input_columns
            .iter()
            .map(|c| (c.clone(), col(c.as_str())))
            .collect();
        let (mut produced, mut taken): (Exprs, HashSet<String>) = (IndexMap::new(), HashSet::new());
        let mut parts: Vec<Part> = Vec::with_capacity(self.adds.len());
        for (i, add) in self.adds.iter().enumerate() {
            let x: Exprs = reads(add, i == 0, &inputs, &produced, &taken)?;
            taken_by(&x, &produced, &mut taken);
            let (mut each, mut now): (Vec<Vec<String>>, Exprs) = (Vec::new(), x.clone());
            for step in &add.steps {
                each.push(now.keys().cloned().collect());
                now = step.exprs(&now)?;
            }
            let outputs: Exprs = run(add, x.clone(), self.plain_names, None)?;
            parts.push(Part {
                name: &add.name,
                columns: x.into_keys().collect(),
                steps: &add.steps,
                reads: each,
                width: outputs.len(),
            });
            produced.extend(outputs);
        }
        Ok(parts)
    }

    fn plan(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        self.plan_with(inputs, &[], None)
    }

    /// [`Self::plan`], with each output `(add, name)` of `fitted` read from its [`hidden`]
    /// column instead.
    fn plan_with(
        &self,
        inputs: &Exprs,
        fitted: &[(usize, String)],
        data: Option<&Dataset>,
    ) -> Result<Exprs, PreprocessError> {
        let mut produced: Exprs = IndexMap::new();
        // What later adds read: earlier outputs leave the result, inputs leave the remainder.
        let (mut read_outputs, mut read_inputs): (HashSet<String>, HashSet<String>) =
            (HashSet::new(), HashSet::new());
        for (i, add) in self.adds.iter().enumerate() {
            let x: Exprs = reads(add, i == 0, inputs, &produced, &read_outputs)?;
            taken_by(&x, &produced, &mut read_outputs);
            read_inputs.extend(
                x.keys()
                    .filter(|name| !produced.contains_key(*name))
                    .cloned(),
            );
            for (name, mut expr) in run(add, x, self.plain_names, data)? {
                if fitted.iter().any(|(a, n)| *a == i && *n == name) {
                    expr = col(hidden(|h| inputs.contains_key(h), i, &name));
                }
                // With plain names, a step that rewrites an earlier output keeps its name.
                if read_outputs.remove(&name) {
                    produced.shift_remove(&name);
                }
                self.unique(&produced, &name)?;
                produced.insert(name, expr);
            }
        }
        let mut outputs: Exprs = produced
            .into_iter()
            .filter(|(name, _)| !read_outputs.contains(name))
            .collect();
        if self.passthrough {
            for (name, expr) in inputs {
                if !read_inputs.contains(name) {
                    self.unique(&outputs, name)?;
                    outputs.insert(name.clone(), expr.clone());
                }
            }
        }
        Ok(outputs)
    }

    /// Two outputs of one name, which scikit-learn refuses too: with plain names, or with
    /// prefixed ones from two adds of one name, or a passed-through column named like an output
    /// ("a" + "x" and a column "a__x").
    fn unique(&self, outputs: &Exprs, name: &str) -> Result<(), PreprocessError> {
        if !outputs.contains_key(name) {
            return Ok(());
        }
        Err(match self.plain_names {
            true => PreprocessError::InvalidOption {
                option: "verbose_feature_names_out",
                value: "false".into(),
                expected: format!(
                    "true, or adds whose outputs have unique names: '{name}' comes out twice"
                ),
            },
            false => PreprocessError::InvalidOption {
                option: "add",
                value: name.into(),
                expected: format!(
                    "adds and columns whose names give unique outputs: '{name}' comes out twice (rename an add or a column)"
                ),
            },
        })
    }
}

impl ColumnTransformer {
    /// Fits every add in order, each step with the target `y` when there is one. An add whose
    /// last step makes its own training output (a `TargetEncoder`'s cross fitting) gives that
    /// output, not `transform`'s, to the adds that read it, as a scikit-learn `Pipeline` gives
    /// `fit_transform`'s output to its next step. Returns `dataset` with those outputs as
    /// [`hidden`] columns, and which outputs they are; `None` when no step made its own.
    /// A fit that fails leaves every add as it was: a refit whose second add refuses its data
    /// must not keep the first add's new scale.
    fn fit_adds(
        &mut self,
        dataset: &Dataset,
        y: Option<&Series>,
    ) -> Result<(Option<Dataset>, Fitted), PreprocessError> {
        let before: ColumnTransformer = self.clone();
        let fitted = self.fit_adds_in_place(dataset, y);
        if fitted.is_err() {
            *self = before;
        }
        fitted
    }

    fn fit_adds_in_place(
        &mut self,
        dataset: &Dataset,
        y: Option<&Series>,
    ) -> Result<(Option<Dataset>, Fitted), PreprocessError> {
        let inputs: Exprs = identity(dataset);
        let mut produced: Exprs = IndexMap::new();
        let mut work: Option<Dataset> = None;
        let mut fitted: Fitted = Vec::new();
        let mut taken: HashSet<String> = HashSet::new();
        for (i, add) in self.adds.iter_mut().enumerate() {
            let x: Exprs = reads(add, i == 0, &inputs, &produced, &taken)?;
            taken_by(&x, &produced, &mut taken);
            let base: &Dataset = work.as_ref().unwrap_or(dataset);
            let mut data: Dataset = if x.keys().any(|name| produced.contains_key(name)) {
                // Earlier outputs: computed here, their stats on first use.
                apply(base, &x)?
            } else {
                // Input columns only: `select` shares the cached stats, so no pass over the data.
                base.try_select(&x.keys().map(String::as_str).collect::<Vec<&str>>())?
            };
            let last: usize = add.steps.len().saturating_sub(1);
            let mut trained: Option<Dataset> = None;
            for (j, step) in add.steps.iter_mut().enumerate() {
                // Columns the step before changed have no stats yet: one pass for all of them,
                // not one pass per column as each `try_*_stats` call would make. A step that
                // reads only the mean and the spread needs no pass (no sorts).
                if step.reads_stats() {
                    data.try_fill_stats()?;
                }
                match y {
                    Some(y) => trained = step.try_fit_with_target(&data, y)?,
                    None => step.try_fit(&data)?,
                }
                if trained.is_some() && j < last {
                    return Err(PreprocessError::InvalidOption {
                        option: "add",
                        value: add.name.clone(),
                        expected: "a step that learns from the target (TargetEncoder) as the last step of its add".into(),
                    });
                }
                if j < last {
                    // The next step learns from this step's output.
                    data = step.try_transform(&data)?;
                }
            }
            let mut outputs: Exprs = run(add, x, self.plain_names, None)?;
            if let Some(trained) = trained {
                let base: &Dataset = work.as_ref().unwrap_or(dataset);
                let mut frame: DataFrame = base.dataframe().clone();
                for ((name, expr), column) in outputs.iter_mut().zip(trained.dataframe().columns())
                {
                    let hidden: String = hidden(|h| inputs.contains_key(h), i, name);
                    frame.with_column(column.clone().with_name(hidden.as_str().into()))?;
                    *expr = col(hidden);
                    fitted.push((i, name.clone()));
                }
                // `reshaped` keeps the CSV's path, so a `Pipeline`'s model still finds the model cache.
                work = Some(base.reshaped(frame, |_| true));
            }
            // With plain names, a step that rewrites an earlier output gives a new one.
            for name in outputs.keys() {
                taken.remove(name);
            }
            produced.extend(outputs);
        }
        self.input_columns = dataset.columns();
        self.plan(&inputs)?; // names that clash fail here, not at transform
        Ok((work, fitted))
    }
}

/// Marks the earlier outputs (`produced`) that an add reads (`x`) as `taken`.
fn taken_by(x: &Exprs, produced: &Exprs, taken: &mut HashSet<String>) {
    taken.extend(
        x.keys()
            .filter(|name| produced.contains_key(*name))
            .cloned(),
    );
}

/// The outputs `(add, name)` whose training rows' values a step made itself.
type Fitted = Vec<(usize, String)>;

/// The column that holds the training rows' own output `name` of add `add` while fitting.
/// Never one of the input columns (`taken`): a column of that very name passes through as itself.
fn hidden(taken: impl Fn(&str) -> bool, add: usize, name: &str) -> String {
    let mut hidden: String = format!("\0fitted{add}\0{name}");
    while taken(&hidden) {
        hidden.insert(0, '\0');
    }
    hidden
}

impl Transform for ColumnTransformer {
    /// Its own fit fills the stats its steps read.
    fn reads_stats(&self) -> bool {
        false
    }

    fn try_fit(&mut self, dataset: &Dataset) -> Result<(), PreprocessError> {
        self.fit_adds(dataset, None).map(|_| ())
    }

    /// Fits every step with the target, and gives the training rows' output when a step made
    /// its own (a `TargetEncoder`'s cross-fitted encodings in place of `transform`'s), carried
    /// through every later add that reads it.
    fn try_fit_with_target(
        &mut self,
        dataset: &Dataset,
        y: &Series,
    ) -> Result<Option<Dataset>, PreprocessError> {
        let (work, fitted): (Option<Dataset>, Fitted) = self.fit_adds(dataset, Some(y))?;
        let Some(work) = work else {
            return Ok(None);
        };
        Ok(Some(apply(
            &work,
            &self.plan_with(&identity(dataset), &fitted, None)?,
        )?))
    }

    /// Every step's own input checks too, which `exprs` skips, each on what it reads: text
    /// "inf" for a scaler, NaN for a `SimpleImputer` of another missing value, after a scaler
    /// too.
    fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, PreprocessError> {
        let outputs: Exprs = self.known_plan(&identity(dataset), Some(dataset))?;
        no_infinity(dataset, &outputs, "ColumnTransformer", false)?;
        apply(dataset, &outputs)
    }

    fn exprs(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        self.known_plan(inputs, None)
    }

    /// Inside another `ColumnTransformer`: the checks of every step, as `try_transform` runs
    /// them, on what this one reads.
    fn check_input(&self, dataset: &Dataset, _: &[String]) -> Result<(), PreprocessError> {
        let outputs: Exprs = self.known_plan(&identity(dataset), Some(dataset))?;
        no_infinity(dataset, &outputs, "ColumnTransformer", false)
    }
}

impl ColumnTransformer {
    /// [`Transform::exprs`], with `data` to check each step's input against ([`run`]).
    fn known_plan(&self, inputs: &Exprs, data: Option<&Dataset>) -> Result<Exprs, PreprocessError> {
        // Not fitted (fit learns at least one column): a step says so, naming itself; with no
        // step, or steps![], nothing did, and the data passed through.
        if self.input_columns.is_empty() {
            self.plan_with(inputs, &[], data)?;
            let column: String = inputs.keys().next().cloned().unwrap_or_default();
            return Err(PreprocessError::NotFitted {
                transformer: "ColumnTransformer",
                column,
            });
        }
        // The columns fit saw, like scikit-learn: `&[]` and the remainder never pick up a column
        // that only the new data has, for example the target in a test set. A column fit saw
        // may be missing only if nothing reads it.
        let all_inputs: bool =
            self.passthrough || self.adds.first().is_some_and(|a| a.columns.is_empty());
        let mut known: Exprs = IndexMap::new();
        for name in &self.input_columns {
            match inputs.get(name) {
                Some(expr) => {
                    known.insert(name.clone(), expr.clone());
                }
                None if all_inputs || self.adds.iter().any(|a| a.columns.contains(name)) => {
                    return Err(PreprocessError::MissingColumn {
                        column: name.clone(),
                    });
                }
                None => {}
            }
        }
        self.plan_with(&known, &[], data)
    }
}

/// The columns `add` reads, each as an input column or an earlier output. `taken` are the
/// earlier outputs that a later add read, which leave the result ([`taken_by`]).
fn reads(
    add: &Add,
    first: bool,
    inputs: &Exprs,
    produced: &Exprs,
    taken: &HashSet<String>,
) -> Result<Exprs, PreprocessError> {
    // `&[]` is every input for the first add, and after it the earlier outputs still in the
    // result (none, when the adds before made no column), never the inputs again.
    if add.columns.is_empty() {
        let all: Exprs = match first {
            true => inputs.clone(),
            false => produced
                .iter()
                .filter(|(name, _)| !taken.contains(*name))
                .map(|(n, x)| (n.clone(), x.clone()))
                .collect(),
        };
        if all.is_empty() {
            return Err(PreprocessError::InvalidOption {
                option: "add",
                value: add.name.clone(),
                expected: "an add with a column to read: `&[]` reads the earlier outputs that no add took, and there are none".into(),
            });
        }
        return Ok(all);
    }
    // scikit-learn: "Expected unique column names".
    if let Some(name) = add
        .columns
        .iter()
        .enumerate()
        .find(|(i, n)| add.columns[..*i].contains(n))
        .map(|(_, n)| n)
    {
        return Err(PreprocessError::InvalidOption {
            option: "add",
            value: format!("{} reads column '{name}' twice", add.name),
            expected: "each column once".into(),
        });
    }
    add.columns
        .iter()
        .map(|name| {
            // With plain names, "x" can be an input and an earlier output: scikit-learn would
            // read the input, so refuse rather than pick one.
            if produced.contains_key(name) && inputs.contains_key(name) {
                return Err(PreprocessError::InvalidOption {
                    option: "add",
                    value: add.name.clone(),
                    expected: format!(
                        "an add whose column '{name}' is not both an input column and an earlier add's output: \
                         chain those steps in one add (steps![a, b]), or keep verbose_feature_names_out(true)"
                    ),
                });
            }
            let expr: &Expr = produced
                .get(name)
                .or_else(|| inputs.get(name))
                .ok_or_else(|| PreprocessError::UnknownColumn {
                    add: add.name.clone(),
                    column: name.clone(),
                    available: inputs
                        .keys()
                        .chain(produced.keys())
                        .cloned()
                        .collect::<Vec<String>>()
                        .join(", "),
                })?;
            Ok((name.clone(), expr.clone()))
        })
        .collect()
}

/// Chains the steps of `add` on `x` and prefixes the outputs with the add's name, unless
/// `plain_names`.
/// With `data` (a transform), each step first runs its own input checks on what it reads: the
/// input columns themselves, or what the steps before made of them, computed here.
// ponytail: a later step's input is computed once more for its check; check expressions in
// place of a dataset if a long chain on a large table shows it.
fn run(
    add: &Add,
    x: Exprs,
    plain_names: bool,
    data: Option<&Dataset>,
) -> Result<Exprs, PreprocessError> {
    let mut out: Exprs = x;
    for step in &add.steps {
        let Some(data) = data else {
            out = step.exprs(&out)?;
            continue;
        };
        let names: Vec<String> = out.keys().cloned().collect();
        let made: Option<Dataset> = match out.iter().all(|(name, expr)| *expr == col(name.as_str()))
        {
            true => None,
            false => Some(apply(data, &out)?),
        };
        let seen: &Dataset = made.as_ref().unwrap_or(data);
        step.check_input(seen, &names)?;
        if made.is_some() {
            // ±inf an earlier step made is refused as the step alone refuses it (the
            // transformer's own check reads only the input columns).
            no_infinity(
                seen,
                &step.exprs(&identity(seen))?,
                "ColumnTransformer",
                false,
            )?;
        }
        out = step.exprs_on(seen, &out)?;
    }
    if plain_names {
        return Ok(out);
    }
    Ok(out
        .into_iter()
        .map(|(name, expr)| (format!("{}__{name}", add.name), expr))
        .collect())
}

#[cfg(test)]
mod tests {
    use polars::prelude::{Column, DataFrame, NamedFrom};

    use super::*;
    use crate::{
        dataset::read_csv,
        preprocess::{MinMaxScaler, OneHotEncoder, SimpleImputer, StandardScaler, TargetEncoder},
        steps,
    };

    #[test]
    fn a_scaler_and_the_roles_sort_no_float_column() {
        // Every kind of float column: its role without the stats is the role with them.
        let nan: f64 = f64::NAN;
        let frame: DataFrame = polars::df!(
            "x" => [1.0, 2.0, 4.0, 8.0],
            "same" => [3.0, 3.0, 3.0, 3.0],
            "gap" => [Some(3.0), None, Some(3.0), Some(3.0)],
            "nan" => [3.0, nan, 3.0, 3.0],
            "none" => [nan, nan, nan, nan],
            "inf" => [f64::INFINITY; 4],
        )
        .unwrap();
        let whole: Dataset = Dataset::new(frame.clone(), "");
        let bare: Dataset = whole
            .columns()
            .iter()
            .fold(Dataset::new(frame, ""), |ds, c| ds.without_stats(c));
        let sorted = |ds: &Dataset| {
            ds.metadata
                .dataset_cache
                .columns
                .values()
                .filter(|c| c.stats.get().is_some())
                .count()
        };
        bare.try_fill_roles().unwrap();
        for column in whole.columns() {
            assert_eq!(bare.role(&column), whole.role(&column), "{column}");
        }
        let mut prep: ColumnTransformer = ColumnTransformer::new().add(
            "sc",
            &["x", "same", "gap"],
            steps![SimpleImputer::new().strategy("mean"), StandardScaler::new()],
        );
        prep.fit(&bare);
        assert_eq!(sorted(&bare), 0);
        assert_eq!(sorted(&whole), 6);
    }

    #[test]
    fn an_add_after_a_target_encoder_fits_on_its_cross_fitted_output() {
        // scikit-learn: Pipeline([("te", TargetEncoder(target_type="continuous", cv=2,
        // smooth=0.0, random_state=42)), ("sc", StandardScaler())]).fit_transform(X, y)
        let ds: Dataset = Dataset::new(
            polars::df!("c" => ["a", "a", "a", "b", "b", "b", "c", "c", "c", "c"]).unwrap(),
            "",
        );
        let y: Series = Series::new(
            "y".into(),
            [1.0, 2.0, 3.0, 10.0, 12.0, 14.0, 5.0, 6.0, 7.0, 8.0],
        );
        let mut prep: ColumnTransformer = ColumnTransformer::new()
            .add(
                "te",
                &["c"],
                steps![
                    TargetEncoder::new()
                        .target_type("continuous")
                        .cv(2)
                        .smooth(0.0)
                ],
            )
            .add("sc", &["te__c"], steps![StandardScaler::new()]);
        let out: Dataset = prep.try_fit_with_target(&ds, &y).unwrap().unwrap();
        assert_eq!(out.columns(), ["sc__te__c"]);
        let (a, b, c, d) = (
            -1.0112600311850204,
            1.6061188730585616,
            0.892288262810312,
            -0.17845765256206242,
        );
        let want: [f64; 10] = [a, a, -1.3681753363091451, b, b, c, d, d, d, d];
        let got: Vec<Option<f64>> = values(&out.dataframe, "sc__te__c");
        assert!(
            got.iter()
                .zip(want)
                .all(|(g, w)| (g.unwrap() - w).abs() < 1e-12),
            "{got:?}"
        );
    }

    fn values(frame: &DataFrame, name: &str) -> Vec<Option<f64>> {
        let column: &Column = frame.column(name).unwrap();
        column.f64().unwrap().iter().collect()
    }

    #[test]
    fn branches_impute_scale_and_encode_from_the_cached_stats() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer = ColumnTransformer::new()
            .add(
                "num",
                &["cgpa"],
                steps![
                    SimpleImputer::new().strategy("median"),
                    StandardScaler::new()
                ],
            )
            .add("cat", &["batch"], steps![OneHotEncoder::new()]);
        let out: Dataset = prep.fit_transform(&ds);

        let cgpa: Vec<f64> = values(&out.dataframe, "num__cgpa")
            .into_iter()
            .map(Option::unwrap)
            .collect();
        let n: f64 = cgpa.len() as f64;
        let mean: f64 = cgpa.iter().sum::<f64>() / n;
        let std: f64 = (cgpa.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!(
            mean.abs() < 1e-12 && (std - 1.0).abs() < 1e-12,
            "mean {mean}, std {std}"
        );

        assert_eq!(
            values(&out.dataframe, "cat__batch_B13")[..3],
            [Some(1.0), Some(0.0), Some(0.0)],
        );
        assert_eq!(prep.get_feature_names_out(), out.columns());
    }

    #[test]
    fn a_later_add_reads_and_uses_up_an_earlier_output() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer = ColumnTransformer::new()
            .add("num", &["cgpa"], steps![SimpleImputer::new()])
            .add("cat", &["batch"], steps![OneHotEncoder::new()])
            .add("scale", &["num__cgpa"], steps![StandardScaler::new()])
            .remainder("passthrough");
        let out: Dataset = prep.fit_transform(&ds);
        assert_eq!(
            out.columns(),
            [
                "cat__batch_B13",
                "cat__batch_B14",
                "cat__batch_B15",
                "scale__num__cgpa",
                "id",
                "name",
                "age",
                "passed"
            ],
        );
        // The passthrough columns share the parent's stats.
        assert!(std::sync::Arc::ptr_eq(
            &ds.metadata.dataset_cache.columns["age"],
            &out.metadata.dataset_cache.columns["age"],
        ));
    }

    #[test]
    fn transform_uses_only_what_fit_learned() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &["age"], steps![StandardScaler::new()]);
        prep.fit(&ds);
        let (mean, scale): (f64, f64) = {
            let stats = ds.try_numeric_stats("age").unwrap();
            let n: f64 =
                (ds.metadata.height - ds.try_column_info("age").unwrap().null_count) as f64;
            (stats.mean, (stats.variance * (n - 1.0) / n).sqrt())
        };
        let test: Dataset = ds.try_select(&["age"]).unwrap();
        let out: Dataset = prep.transform(&test);
        let first: f64 = values(&out.dataframe, "num__age")[0].unwrap();
        assert!((first - (19.0 - mean) / scale).abs() < 1e-12);
    }

    #[test]
    fn transform_reads_only_the_columns_fit_saw() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer = ColumnTransformer::new()
            .add("num", &["age"], steps![StandardScaler::new()])
            .remainder("passthrough");
        prep.fit(&ds.drop(&["passed"]));
        // `passed` is only in the new data, so the remainder leaves it out.
        let out: Dataset = prep.transform(&ds);
        assert!(!out.columns().contains(&"passed".to_string()));
        assert_eq!(out.columns(), prep.get_feature_names_out());

        let err: String = prep
            .try_transform(&ds.drop(&["name"])) // the remainder passes `name` through
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("transform needs column 'name'"), "{err}");
    }

    #[test]
    fn plain_names_drop_the_prefix_and_must_be_unique() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer = ColumnTransformer::new()
            .add("num", &["age"], steps![StandardScaler::new()])
            .add("cat", &["batch"], steps![OneHotEncoder::new()])
            .verbose_feature_names_out(false);
        assert_eq!(
            prep.fit_transform(&ds).columns(),
            ["age", "batch_B13", "batch_B14", "batch_B15"]
        );
        // "age" is an input and the first add's output: scikit-learn would scale the input
        // twice, so it is refused, not read from the first add.
        let mut twice: ColumnTransformer = ColumnTransformer::new()
            .add("a", &["age"], steps![StandardScaler::new()])
            .add("b", &["age"], steps![MinMaxScaler::new()])
            .verbose_feature_names_out(false);
        let err: String = twice.try_fit(&ds).unwrap_err().to_string();
        assert!(
            err.contains("column 'age' is not both an input column"),
            "{err}"
        );
        // A rewrite of the earlier outputs through `&[]` keeps the names and replaces them.
        let mut chained: ColumnTransformer = ColumnTransformer::new()
            .add("a", &["age"], steps![StandardScaler::new()])
            .add("b", &[], steps![MinMaxScaler::new()])
            .verbose_feature_names_out(false);
        assert_eq!(chained.fit_transform(&ds).columns(), ["age"]);
        // An encoder output and a passed-through input with one name clash.
        let two: Dataset = Dataset::new(
            polars::df!("c" => ["x", "y"], "c_x" => [1.0, 2.0]).unwrap(),
            "",
        );
        let mut twice: ColumnTransformer = ColumnTransformer::new()
            .add("cat", &["c"], steps![OneHotEncoder::new()])
            .remainder("passthrough")
            .verbose_feature_names_out(false);
        let err: String = twice.try_fit(&two).unwrap_err().to_string();
        assert!(err.contains("'c_x' comes out twice"), "{err}");
    }

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        let mut prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &["grade"], steps![StandardScaler::new()]);
        let err: String = prep.try_fit(&ds).unwrap_err().to_string();
        assert!(err.starts_with("add 'num' reads column 'grade'"), "{err}");

        let mut prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &["batch"], steps![StandardScaler::new()]);
        assert!(prep.try_fit(&ds).is_err_and(|e| {
            format!("{e:?}").starts_with(r#"Dataset(ColumnNotNumeric { column: "batch""#)
        }));

        let prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &["age"], steps![StandardScaler::new()]);
        let err: String = prep.try_transform(&ds).map(|_| ()).unwrap_err().to_string();
        assert!(
            err.starts_with("StandardScaler was not fitted on column 'age'"),
            "{err}"
        );
    }
}
