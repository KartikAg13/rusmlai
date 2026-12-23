//! [`SimpleImputer`].

use indexmap::IndexMap;
use polars::prelude::{
    AnyValue, Column, DataFrame, DataType, Expr, IntoLazy, Literal, NULL, PolarsResult, Scalar,
    SortMultipleOptions, len, lit, when,
};

use crate::utils::col;
use crate::{
    dataset::{Dataset, error::DatasetError},
    error::{OrFatal, warn},
    metadata::dataset::info::ColumnInfo,
    preprocess::{
        Exprs, PreprocessError, Transform, all_fitted, apply, finite, identity, no_infinity, one_of,
    },
};

/// Fills nulls and NaN with a value learned from the column, like scikit-learn's `SimpleImputer`.
///
/// `strategy` is one of:
/// - `"mean"` (the default) or `"median"`, for numeric columns;
/// - `"most_frequent"`, for any column. A tie goes to the smallest value, as in scikit-learn;
/// - `"constant"`, which fills with `fill_value`: by default 0 for numeric columns and
///   `"missing_value"` for text columns (`false` for true/false ones, which keep their type).
///
/// `fit` reads the cached stats (`"most_frequent"` on a numeric column makes one pass over it) and
/// learns a fill for every column, so `transform` also fills a column that had no nulls in the
/// data `fit` saw. A column with no nulls in the data it transforms passes through unchanged, so
/// a step after the imputer still reads its cached stats.
///
/// - `missing_values(v)`: the value that counts as missing besides null. The default is NaN,
///   as in scikit-learn (Polars keeps NaN apart from null); another value replaces it, and a
///   float column that holds NaN then does not fit, as in scikit-learn. When a column may
///   hold the value, `fit` makes one pass for the stats.
/// - `add_indicator(true)`: adds a 0/1 column `missingindicator_{column}` for each column that
///   had missing values in `fit`, after the filled columns (`missingindicator_{column}.1` when
///   a column already has that name, as pandas names a repeated column).
/// - A column with no value at all in `fit` is dropped with a warning, as in scikit-learn
///   (`"constant"` too, as in scikit-learn 1.9), unless `keep_empty_features(true)`, which
///   fills it with 0 (with `"constant"`, its fill).
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [Some(1.0), None, Some(5.0), Some(9.0)]).unwrap(), "");
/// let out = SimpleImputer::new().strategy("median").fit_transform(&ds);
/// assert_eq!(out.to_list("x"), [1.0, 5.0, 5.0, 9.0]);
///
/// let ds = Dataset::new(df!("n" => [Some(3), Some(1), Some(3), Some(1), None]).unwrap(), "");
/// let out = SimpleImputer::new().strategy("most_frequent").fit_transform(&ds);
/// assert_eq!(out.to_list("n")[4], 1.0);
///
/// let ds = Dataset::new(df!("c" => [Some("a"), None]).unwrap(), "");
/// let out = SimpleImputer::new().strategy("constant").fit_transform(&ds);
/// assert_eq!(out.dataframe().column("c").unwrap().str().unwrap().get(1), Some("missing_value"));
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.impute import SimpleImputer
/// ds = pd.DataFrame({"x": [1.0, np.nan, 5.0, 9.0]})
/// out = SimpleImputer(strategy="median").set_output(transform="pandas").fit_transform(ds)
/// assert out["x"].tolist() == [1.0, 5.0, 5.0, 9.0]
///
/// ds = pd.DataFrame({"n": [3, 1, 3, 1, np.nan]})
/// out = SimpleImputer(strategy="most_frequent").set_output(transform="pandas").fit_transform(ds)
/// assert out["n"][4] == 1.0
///
/// ds = pd.DataFrame({"c": ["a", np.nan]})
/// out = SimpleImputer(strategy="constant").set_output(transform="pandas").fit_transform(ds)
/// assert out["c"][1] == "missing_value"
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SimpleImputer {
    strategy: String,
    #[serde(with = "crate::preprocess::literal::option")]
    fill_value: Option<Expr>,
    #[serde(with = "crate::preprocess::literal::option")]
    missing_values: Option<Expr>,
    add_indicator: bool,
    keep_empty_features: bool,
    /// Column to its fill value, learned by `fit` (scikit-learn's `statistics_`).
    #[serde(with = "crate::preprocess::literal::map")]
    pub statistics_: IndexMap<String, Expr>,
    /// The columns that get a `missingindicator_{column}` column, learned by `fit` with
    /// `add_indicator(true)` (scikit-learn's `indicator_.features_`).
    pub indicator_features_: Vec<String>,
    /// Columns with no value in `fit`, which `transform` drops.
    dropped: Vec<String>,
    /// Columns whose type can hold `missing_values`, learned by `fit`.
    marked_columns: Vec<String>,
}

impl Default for SimpleImputer {
    fn default() -> Self {
        Self {
            strategy: "mean".into(),
            fill_value: None,
            missing_values: Some(lit(f64::NAN)),
            add_indicator: false,
            keep_empty_features: false,
            statistics_: IndexMap::new(),
            indicator_features_: Vec::new(),
            dropped: Vec::new(),
            marked_columns: Vec::new(),
        }
    }
}

impl SimpleImputer {
    /// An imputer with `strategy = "mean"`.
    pub fn new() -> Self {
        Self::default()
    }

    /// `"mean"`, `"median"`, `"most_frequent"` or `"constant"`.
    #[track_caller]
    pub fn strategy(mut self, strategy: &str) -> Self {
        let allowed: [&str; 4] = ["mean", "median", "most_frequent", "constant"];
        self.strategy = one_of("strategy", strategy, &allowed).or_fatal();
        self
    }

    /// The value that `strategy("constant")` fills with, for example `0`, `-1.0` or `"none"`.
    pub fn fill_value<L: Literal>(mut self, value: L) -> Self {
        self.fill_value = Some(lit(value));
        self
    }

    /// The value that counts as missing besides null, for example `-1` or `"?"`. Default NaN.
    pub fn missing_values<L: Literal>(mut self, value: L) -> Self {
        self.missing_values = Some(lit(value));
        self
    }

    /// `true` adds a 0/1 column per column that had missing values in `fit`. Default `false`.
    pub fn add_indicator(mut self, add_indicator: bool) -> Self {
        self.add_indicator = add_indicator;
        self
    }

    /// `true` keeps a column with no value in `fit` and fills it with 0 (with `"constant"`,
    /// its fill). Default `false`.
    pub fn keep_empty_features(mut self, keep: bool) -> Self {
        self.keep_empty_features = keep;
        self
    }

    /// Column `name` (`x`) with `missing_values` turned into null, when its type can hold that
    /// value. A float NaN is never equal to itself, so it is tested with `is_nan`.
    fn marked(&self, name: &str, x: Expr) -> Expr {
        match &self.missing_values {
            Some(v) if self.marked_columns.iter().any(|c| c == name) => {
                // Through float64: a column whole in `fit` may hold NaN in `transform`.
                let missing: Expr = if is_nan(v) {
                    // Text is never read as a number here: "NaN" in a text column is a word, and
                    // only a number column holds a NaN (scikit-learn: an object array keeps it).
                    x.clone().map(
                        |c: Column| {
                            let flags: Vec<bool> = match c.dtype() {
                                DataType::String => vec![false; c.len()],
                                _ => c
                                    .cast(&DataType::Float64)?
                                    .f64()?
                                    .iter()
                                    .map(|v| v.is_some_and(f64::is_nan))
                                    .collect(),
                            };
                            Ok(Column::new(c.name().clone(), flags))
                        },
                        |_, field| {
                            Ok(polars::prelude::Field::new(
                                field.name().clone(),
                                DataType::Boolean,
                            ))
                        },
                    )
                } else {
                    // A number marker is compared in the column's own type, as numpy does: an
                    // integer column as integers (in float64, 2^53 would be 2^53 + 1 too, and
                    // 2^63 would be i64::MAX), a float32 column in float32 (0.1f32 is 0.1).
                    let marker: Option<Marker> = match v {
                        Expr::Literal(l) => l.to_any_value().and_then(|a| Marker::of(&a)),
                        _ => None,
                    };
                    match marker {
                        Some(marker) => x.clone().map(
                            move |c: Column| Ok(Column::new(c.name().clone(), marker.matches(&c)?)),
                            |_, field| {
                                Ok(polars::prelude::Field::new(
                                    field.name().clone(),
                                    DataType::Boolean,
                                ))
                            },
                        ),
                        None => x.clone().eq(v.clone()),
                    }
                };
                when(missing).then(lit(NULL)).otherwise(x)
            }
            _ => x,
        }
    }

    /// Whether column `name` may hold `missing_values`: a value other than NaN always may; NaN
    /// when the column's missing count is above its null count.
    fn may_hold(&self, name: &str, info: &ColumnInfo) -> bool {
        self.marked_columns.iter().any(|c| c == name)
            && match &self.missing_values {
                Some(v) if is_nan(v) => info.missing_count > info.null_count,
                _ => true,
            }
    }
}

/// Whether a column of `dtype` can hold `value`: NaN only in a float column, a number in a
/// numeric column, text in a text column, true or false in a boolean column. scikit-learn
/// compares like with like the same way, so `"?"` never matches a number.
fn can_hold(value: &Expr, dtype: &DataType) -> bool {
    let Expr::Literal(v) = value else {
        return false;
    };
    match v.to_any_value() {
        Some(AnyValue::String(_) | AnyValue::StringOwned(_)) => dtype.is_string(),
        Some(AnyValue::Boolean(_)) => dtype.is_bool(),
        Some(a) if a.extract::<f64>().is_some_and(f64::is_nan) => dtype.is_float(),
        Some(a) if a.extract::<f64>().is_some() => dtype.is_primitive_numeric(),
        _ => false,
    }
}

/// Whether every value of text column `name` reads as a number.
fn all_numbers(dataset: &Dataset, name: &str) -> bool {
    let read = |column: &Column| {
        Some(column.cast(&DataType::Float64).ok()?.null_count() == column.null_count())
    };
    dataset.column(name).ok().and_then(read).unwrap_or(false)
}

impl SimpleImputer {
    /// [`Transform::try_fit`] in place: an error can leave it half refit.
    fn fit_in_place(&mut self, dataset: &Dataset) -> Result<(), PreprocessError> {
        finite(dataset, "SimpleImputer")?;
        // With another missing value a NaN is refused, as scikit-learn does ("Input X contains
        // NaN"): it would stay in the output.
        if self.missing_values.as_ref().is_some_and(|v| !is_nan(v)) {
            for column in dataset.columns() {
                let info = dataset.try_column_info(&column)?;
                if info.missing_count > info.null_count {
                    return Err(PreprocessError::Nan {
                        transformer: "SimpleImputer",
                        column,
                    });
                }
            }
        }
        self.statistics_.clear();
        self.indicator_features_.clear();
        self.dropped.clear();
        // With `missing_values`, the stats must leave those values out: one pass on a copy
        // where they are null.
        self.marked_columns = match &self.missing_values {
            Some(v) => dataset
                .columns()
                .into_iter()
                .filter(|c| {
                    dataset
                        .try_column_info(c)
                        // A whole-number column, or text of numbers, too for NaN: scikit-learn
                        // imputes a NaN that comes in `transform` (the column is float there).
                        // Text of words is never parsed on transform.
                        .is_ok_and(|info| {
                            can_hold(v, &info.dtype)
                                || (is_nan(v)
                                    && (info.dtype.is_primitive_numeric()
                                        || info.dtype.is_null()
                                        || info.dtype.is_string() && all_numbers(dataset, c)))
                        })
                })
                .collect(),
            None => Vec::new(),
        };
        let marked: Dataset;
        let mut may_hold: bool = false;
        for c in &self.marked_columns {
            may_hold |= self.may_hold(c, dataset.try_column_info(c)?);
        }
        let dataset: &Dataset = if may_hold {
            let exprs: Exprs = identity(dataset)
                .into_iter()
                .map(|(name, x)| {
                    let x: Expr = self.marked(&name, x);
                    (name, x)
                })
                .collect();
            marked = apply(dataset, &exprs)?;
            // One pass for the stats "median" and "most_frequent" read; "mean" computes its
            // five numbers alone (`try_spread`), and "constant" reads none.
            if self.reads_stats() {
                marked.try_fill_stats()?;
            }
            &marked
        } else {
            dataset
        };
        for column in dataset.columns() {
            let info = dataset.try_column_info(&column)?;
            let dtype: &DataType = &info.dtype;
            let nulls: usize = info.null_count;
            if self.add_indicator && nulls > 0 {
                self.indicator_features_.push(column.clone());
            }
            let empty: bool = nulls == dataset.height();
            if empty && !self.keep_empty_features {
                self.dropped.push(column);
                continue;
            }
            // 0 of a true/false column is false, so it stays true/false; a number column's 0 is
            // of its own type (lit(0) beside u64 made the column float64, and u64::MAX moved).
            let zero: Expr = match dtype {
                _ if dtype.is_bool() => lit(false),
                _ if dtype.is_primitive_numeric() || matches!(dtype, DataType::Duration(_)) => {
                    lit(0).cast(dtype.clone())
                }
                _ => lit(0),
            };
            let fill: Expr = match self.strategy.as_str() {
                // scikit-learn: "Cannot use mean strategy with non-numeric data", values or not.
                "mean" | "median"
                    if dtype.is_string()
                        || (empty && !dtype.is_primitive_numeric() && !dtype.is_null()) =>
                {
                    return Err(DatasetError::ColumnNotNumeric {
                        column,
                        actual_dtype: dtype.to_string(),
                    }
                    .into());
                }
                "constant" => match &self.fill_value {
                    Some(value) => value.clone(),
                    None if dtype.is_primitive_numeric()
                        || dtype.is_bool()
                        || matches!(dtype, DataType::Duration(_)) =>
                    {
                        zero
                    }
                    None => lit("missing_value"),
                },
                // scikit-learn: 0 for an all-missing number column; a text column stays missing.
                _ if empty && dtype.is_string() => {
                    lit(polars::prelude::NULL).cast(DataType::String)
                }
                _ if empty => zero,
                "mean" => lit(dataset.try_spread(&column)?.mean),
                "median" => lit(dataset.try_numeric_stats(&column)?.median),
                // Only text reads the cached mode: any other column's stats would be computed
                // here for nothing (a number column's in full, then refused).
                "most_frequent" if !dtype.is_string() => mode(dataset, &column)?,
                "most_frequent" => match dataset.try_categorical_stats(&column) {
                    // The cache names categories as text, which is the value itself only in a
                    // text column: a true/false, date or numeric column needs its own dtype.
                    Ok(stats) if dtype.is_string() && stats.unique_count > 0 => {
                        lit(stats.mode.clone())
                    }
                    Ok(_) | Err(DatasetError::ColumnNotCategorical { .. }) => {
                        mode(dataset, &column)?
                    }
                    Err(error) => return Err(error.into()),
                },
                // Only from a hand-edited file or a set_params: the setter takes known values.
                other => {
                    return Err(PreprocessError::InvalidOption {
                        option: "strategy",
                        value: other.into(),
                        expected: "\"mean\", \"median\", \"most_frequent\" or \"constant\"".into(),
                    });
                }
            };
            self.statistics_.insert(column, fill);
        }
        if !self.dropped.is_empty() {
            warn(format_args!(
                "SimpleImputer skips columns with no value: {}; keep_empty_features(true) keeps them",
                self.dropped.join(", ")
            ));
        }
        Ok(())
    }
}

/// Whether `value` is a NaN literal.
fn is_nan(value: &Expr) -> bool {
    matches!(value, Expr::Literal(v) if v.to_any_value().and_then(|a| a.extract::<f64>()).is_some_and(f64::is_nan))
}

impl Transform for SimpleImputer {
    fn reads_stats(&self) -> bool {
        !matches!(self.strategy.as_str(), "mean" | "constant")
    }

    fn try_fit(&mut self, dataset: &Dataset) -> Result<(), PreprocessError> {
        // A refit that fails partway (a text column for "mean") leaves the imputer as it was.
        let before: SimpleImputer = self.clone();
        let fitted: Result<(), PreprocessError> = self.fit_in_place(dataset);
        if fitted.is_err() {
            *self = before;
        }
        fitted
    }

    fn exprs(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        let mut out: Exprs = IndexMap::new();
        for (name, expr) in inputs {
            if self.dropped.contains(name) {
                continue;
            }
            let fill: &Expr =
                self.statistics_
                    .get(name)
                    .ok_or_else(|| PreprocessError::NotFitted {
                        transformer: "SimpleImputer",
                        column: name.clone(),
                    })?;
            out.insert(
                name.clone(),
                self.marked(name, expr.clone()).fill_null(fill.clone()),
            );
        }
        for name in &self.indicator_features_ {
            if let Some(expr) = inputs.get(name) {
                // scikit-learn keeps a feature that has the indicator's name and adds the
                // indicator too; a table can't hold two columns of one name, so the indicator
                // takes pandas' name for the second one: `.1`, `.2`, ...
                let base: String = format!("missingindicator_{name}");
                let mut indicator: String = base.clone();
                let taken = |n: &String| inputs.contains_key(n) || out.contains_key(n);
                for k in 1.. {
                    if !taken(&indicator) {
                        break;
                    }
                    indicator = format!("{base}.{k}");
                }
                if indicator != base {
                    warn(format_args!(
                        "SimpleImputer: a column is named '{base}', so the indicator of '{name}' is '{indicator}'"
                    ));
                }
                let missing: Expr = self
                    .marked(name, expr.clone())
                    .is_null()
                    .cast(DataType::Float64);
                out.insert(indicator, missing);
            }
        }
        Ok(out)
    }

    fn fitted_columns(&self) -> Vec<String> {
        self.statistics_
            .keys()
            .chain(&self.dropped)
            .cloned()
            .collect()
    }

    /// With another missing value a NaN is refused, as in `fit` (scikit-learn: "Input X
    /// contains NaN"): it would pass through unimputed.
    fn check_input(&self, dataset: &Dataset, columns: &[String]) -> Result<(), PreprocessError> {
        if self.missing_values.as_ref().is_some_and(|v| !is_nan(v)) {
            for name in self
                .statistics_
                .keys()
                .filter(|name| columns.contains(name))
            {
                let info = dataset.try_column_info(name)?;
                if info.missing_count > info.null_count {
                    return Err(PreprocessError::Nan {
                        transformer: "SimpleImputer",
                        column: name.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// A column with no nulls in `dataset` is left as it is (an integer past 2^53 is not
    /// rounded through a float fill).
    fn exprs_on(&self, dataset: &Dataset, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        let mut outputs: Exprs = self.exprs(inputs)?;
        for (name, expr) in &mut outputs {
            if let (true, Some(input)) = (self.statistics_.contains_key(name), inputs.get(name)) {
                let info = dataset.try_column_info(name)?;
                if info.null_count == 0 && !self.may_hold(name, info) {
                    *expr = input.clone();
                }
            }
        }
        Ok(outputs)
    }

    /// A column with no nulls in `dataset` is left as it is, so it keeps its cached stats.
    fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, PreprocessError> {
        all_fitted(dataset, &self.fitted_columns())?;
        // Infinity is refused as in `fit` (scikit-learn: "Input X contains infinity").
        no_infinity(
            dataset,
            &self.exprs(&identity(dataset))?,
            "SimpleImputer",
            false,
        )?;
        self.check_input(
            dataset,
            &self.statistics_.keys().cloned().collect::<Vec<String>>(),
        )?;
        apply(dataset, &self.exprs_on(dataset, &identity(dataset))?)
    }
}

/// The most common value of a column, in the column's own dtype. A tie goes to the smallest
/// value, and a column with no values gives null (nothing to fill with).
// ponytail: one group_by pass, since the cache keeps counts only as text.
fn mode(dataset: &Dataset, column: &str) -> Result<Expr, PreprocessError> {
    let (integers, back): (Vec<Expr>, Vec<Expr>) = dataset.time_keys(&[column])?;
    let counts: DataFrame = dataset
        .dataframe
        .clone()
        .lazy()
        .select([col(column).drop_nulls()])
        .with_columns(integers)
        .group_by([col(column)])
        .agg([len().alias(crate::utils::count_name(column))])
        .with_columns(back)
        .sort_by_exprs(
            [col(crate::utils::count_name(column)), col(column)],
            SortMultipleOptions::default().with_order_descending_multi([true, false]),
        )
        .limit(1)
        .collect()?;
    let top: &Column = counts.column(column)?;
    let dtype: DataType = top.dtype().clone();
    Ok(lit(match top.get(0) {
        Ok(value) => Scalar::new(dtype, value.into_static()),
        Err(_) => Scalar::null(dtype),
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_nan_default_survives_json() {
        let json: String = serde_json::to_string(&SimpleImputer::new()).unwrap();
        let back: SimpleImputer = serde_json::from_str(&json).unwrap();
        assert!(back.missing_values.as_ref().is_some_and(is_nan), "{json}");
    }

    use polars::df;

    use super::*;

    /// `frame` with dtypes and null counts but no stats, as a transform's output.
    fn stats_free(frame: polars::prelude::DataFrame) -> Dataset {
        use std::sync::Arc;
        let columns: indexmap::IndexMap<String, Arc<crate::metadata::dataset::info::ColumnInfo>> =
            (frame.columns().iter())
                .map(|c| {
                    (
                        c.name().to_string(),
                        Arc::new(crate::metadata::dataset::info::ColumnInfo::new(c)),
                    )
                })
                .collect();
        let metadata = crate::metadata::Metadata {
            filepath: None,
            height: frame.height(),
            width: frame.width(),
            dataset_cache: crate::metadata::dataset::DatasetCache::new(columns),
            plot_cache: crate::metadata::plot::PlotCache::default(),
        };
        Dataset::from_parts(frame, metadata)
    }

    #[test]
    fn most_frequent_of_numbers_computes_no_stats_and_learns_the_same() {
        let frame: polars::prelude::DataFrame = df!(
            "x" => [Some(2.0), Some(2.0), None, Some(5.0)],
            "n" => [Some(7i64), None, Some(1), Some(1)],
            "b" => [Some(true), Some(false), None, Some(false)],
            "s" => [Some("u"), Some("v"), Some("v"), None]
        )
        .unwrap();
        let fit = |ds: &Dataset| {
            let mut imputer: SimpleImputer = SimpleImputer::new().strategy("most_frequent");
            imputer.try_fit(ds).unwrap();
            format!("{:?}", imputer.statistics_)
        };
        let free: Dataset = stats_free(frame.clone());
        assert_eq!(fit(&free), fit(&Dataset::new(frame, "")));
        for c in ["x", "n", "b"] {
            assert!(
                free.try_column_info(c).unwrap().stats.get().is_none(),
                "{c}"
            );
        }
    }

    #[test]
    fn a_missing_value_marks_only_the_columns_that_can_hold_it() {
        let ds: Dataset = Dataset::new(
            df!("x" => [1.0, f64::NAN, 3.0, 1.0], "s" => ["a", "?", "a", "b"]).unwrap(),
            "",
        );
        let mut nan: SimpleImputer = SimpleImputer::new()
            .strategy("most_frequent")
            .missing_values(f64::NAN);
        let out: Dataset = nan.fit_transform(&ds);
        assert_eq!(
            floats(&out, "x"),
            [Some(1.0), Some(1.0), Some(3.0), Some(1.0)]
        );
        let mut text: SimpleImputer = SimpleImputer::new()
            .strategy("most_frequent")
            .missing_values("?");
        // Another missing value refuses a column with NaN, as scikit-learn does.
        assert!(
            text.try_fit(&ds).is_err_and(
                |e| format!("{e:?}").starts_with(r#"Nan { transformer: "SimpleImputer""#)
            )
        );
        let ds: Dataset = Dataset::new(
            df!("x" => [1.0, 2.0, 3.0, 1.0], "s" => ["a", "?", "a", "b"]).unwrap(),
            "",
        );
        let out: Dataset = text.fit_transform(&ds);
        let s: Vec<Option<&str>> = out
            .dataframe
            .column("s")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(s, [Some("a"), Some("a"), Some("a"), Some("b")]);
        assert_eq!(
            floats(&out, "x"),
            [Some(1.0), Some(2.0), Some(3.0), Some(1.0)],
            "\"?\" never matches a number"
        );
    }

    fn floats(dataset: &Dataset, name: &str) -> Vec<Option<f64>> {
        let column: &Column = dataset.dataframe.column(name).unwrap();
        column.f64().unwrap().iter().collect()
    }

    #[test]
    fn transform_fills_a_column_that_had_no_nulls_in_fit() {
        // scikit-learn learns `statistics_` for every column; a test set can have the first null.
        let train: Dataset = Dataset::new(df!("x" => [1.0, 2.0, 6.0]).unwrap(), "");
        let test: Dataset = Dataset::new(df!("x" => [Some(4.0), None]).unwrap(), "");
        let mut imputer: SimpleImputer = SimpleImputer::new();
        imputer.fit(&train);
        assert_eq!(
            floats(&imputer.transform(&test), "x"),
            [Some(4.0), Some(3.0)]
        );
        // Inside a ColumnTransformer the fill is part of the plan, so it must be there too.
        let mut prep = crate::preprocess::ColumnTransformer::new().add(
            "num",
            &["x"],
            crate::steps![SimpleImputer::new().strategy("median")],
        );
        prep.fit(&train);
        assert_eq!(
            floats(&prep.transform(&test), "num__x"),
            [Some(4.0), Some(2.0)]
        );
    }

    #[test]
    fn a_column_without_nulls_keeps_its_cached_stats() {
        let ds: Dataset = Dataset::new(
            df!("full" => [1.0, 2.0], "holes" => [Some(1.0), None]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new().fit_transform(&ds);
        let (before, after) = (
            &ds.metadata.dataset_cache.columns,
            &out.metadata.dataset_cache.columns,
        );
        assert!(std::sync::Arc::ptr_eq(&before["full"], &after["full"]));
        assert!(!std::sync::Arc::ptr_eq(&before["holes"], &after["holes"]));
        assert_eq!(floats(&out, "holes"), [Some(1.0), Some(1.0)]);
    }

    #[test]
    fn most_frequent_keeps_the_dtype_and_breaks_ties_by_the_smallest_value() {
        let ds: Dataset = Dataset::new(
            df!(
                "flag" => [Some(true), Some(true), Some(false), None],
                "city" => [Some("b"), Some("a"), Some("b"), None],
                "code" => [Some(7), Some(3), Some(7), None],
                "tie" => [Some(2.5), Some(1.5), None, None]
            )
            .unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new()
            .strategy("most_frequent")
            .fit_transform(&ds);
        assert_eq!(out.dtypes(), ds.dtypes());
        let frame: &DataFrame = &out.dataframe;
        assert!(frame.columns().iter().all(|c| c.null_count() == 0));
        assert_eq!(
            frame.column("flag").unwrap().bool().unwrap().get(3),
            Some(true)
        );
        assert_eq!(
            frame.column("city").unwrap().str().unwrap().get(3),
            Some("b")
        );
        assert_eq!(frame.column("code").unwrap().i32().unwrap().get(3), Some(7));
        assert_eq!(floats(&out, "tie")[2..], [Some(1.5), Some(1.5)]);
    }

    #[test]
    fn constant_fills_by_dtype_or_with_the_given_value() {
        let ds: Dataset = Dataset::new(
            df!("n" => [Some(4), None], "s" => [Some("a"), None]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new().strategy("constant").fit_transform(&ds);
        assert_eq!(
            out.dataframe.column("n").unwrap().i32().unwrap().get(1),
            Some(0)
        );
        assert_eq!(
            out.dataframe.column("s").unwrap().str().unwrap().get(1),
            Some("missing_value")
        );
        let numbers: Dataset = ds.select(&["n"]);
        let out: Dataset = SimpleImputer::new()
            .strategy("constant")
            .fill_value(-1)
            .fit_transform(&numbers);
        assert_eq!(
            out.dataframe.column("n").unwrap().i32().unwrap().get(1),
            Some(-1)
        );
    }

    /// Against scikit-learn 1.9.1: `SimpleImputer(missing_values=-1, add_indicator=True)`, and
    /// an all-missing column dropped or kept.
    #[test]
    fn missing_values_indicator_and_empty_columns_match_scikit_learn() {
        let ds: Dataset = Dataset::new(
            df!("x" => [1.0, -1.0, 5.0, -1.0], "full" => [1.0, 2.0, 3.0, 4.0]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new()
            .missing_values(-1.0)
            .add_indicator(true)
            .fit_transform(&ds);
        assert_eq!(out.columns(), ["x", "full", "missingindicator_x"]);
        assert_eq!(
            floats(&out, "x"),
            [Some(1.0), Some(3.0), Some(5.0), Some(3.0)]
        );
        assert_eq!(
            floats(&out, "missingindicator_x"),
            [Some(0.0), Some(1.0), Some(0.0), Some(1.0)]
        );

        let nan: Dataset = Dataset::new(df!("x" => [1.0, f64::NAN, 3.0]).unwrap(), "");
        let out: Dataset = SimpleImputer::new()
            .missing_values(f64::NAN)
            .fit_transform(&nan);
        assert_eq!(floats(&out, "x"), [Some(1.0), Some(2.0), Some(3.0)]);

        let empty: Dataset = Dataset::new(
            df!("none" => [None::<f64>, None], "x" => [Some(1.0), None]).unwrap(),
            "",
        );
        assert_eq!(SimpleImputer::new().fit_transform(&empty).columns(), ["x"]);
        let kept: Dataset = SimpleImputer::new()
            .keep_empty_features(true)
            .fit_transform(&empty);
        assert_eq!(floats(&kept, "none"), [Some(0.0), Some(0.0)]);
    }

    #[test]
    fn an_indicator_name_already_in_use_takes_the_next_free_name() {
        // scikit-learn's array is [[2, 90, 0], [2, 91, 1]], two columns named
        // missingindicator_x; the indicator here is missingindicator_x.1, as pandas names a repeat.
        let ds: Dataset = Dataset::new(
            df!("x" => [Some(2.0), None], "missingindicator_x" => [90.0, 91.0]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new().add_indicator(true).fit_transform(&ds);
        assert_eq!(
            out.columns(),
            ["x", "missingindicator_x", "missingindicator_x.1"]
        );
        assert_eq!(floats(&out, "x"), [Some(2.0), Some(2.0)]);
        assert_eq!(floats(&out, "missingindicator_x"), [Some(90.0), Some(91.0)]);
        assert_eq!(floats(&out, "missingindicator_x.1"), [Some(0.0), Some(1.0)]);
        let ds: Dataset = Dataset::new(
            df!("x" => [Some(2.0), None], "z" => [90.0, 91.0]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new().add_indicator(true).fit_transform(&ds);
        assert_eq!(out.columns(), ["x", "z", "missingindicator_x"]);
        assert_eq!(floats(&out, "missingindicator_x"), [Some(0.0), Some(1.0)]);
    }

    #[test]
    fn an_empty_column_is_dropped_for_every_strategy_unless_kept() {
        // scikit-learn 1.9.1 on a = [nan, nan], b = [1, 2], fill_value = -2: a is dropped by
        // "constant" and "mean"; keep_empty_features fills it with -2 and 0.
        let ds: Dataset = Dataset::new(
            df!("a" => [f64::NAN, f64::NAN], "b" => [1.0, 2.0]).unwrap(),
            "",
        );
        for strategy in ["constant", "mean"] {
            for keep in [false, true] {
                let mut imputer: SimpleImputer = SimpleImputer::new()
                    .strategy(strategy)
                    .fill_value(-2.0)
                    .keep_empty_features(keep);
                let out: Dataset = imputer.fit_transform(&ds);
                let fill: f64 = if strategy == "constant" { -2.0 } else { 0.0 };
                match keep {
                    false => assert_eq!(out.columns(), ["b"], "{strategy}"),
                    true => assert_eq!(
                        (out.columns(), out.to_list("a")),
                        (vec!["a".to_string(), "b".into()], vec![fill, fill])
                    ),
                }
                assert_eq!(out.to_list("b"), [1.0, 2.0]);
            }
        }
        // A text column kept by "constant": "missing_value", as in scikit-learn.
        let text: Dataset = Dataset::new(
            df!("c" => [None::<&str>, None], "b" => ["x", "y"]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new()
            .strategy("constant")
            .keep_empty_features(true)
            .fit_transform(&text);
        assert_eq!(
            out.dataframe.column("c").unwrap().str().unwrap().get(0),
            Some("missing_value")
        );
    }

    #[test]
    fn transform_refuses_infinity_and_a_missing_column() {
        // scikit-learn: "Input X contains infinity", for +inf and -inf; NaN is filled with 2.
        let mut imputer: SimpleImputer = SimpleImputer::new();
        imputer.fit(&Dataset::new(df!("x" => [1.0, 3.0]).unwrap(), ""));
        for v in [f64::INFINITY, f64::NEG_INFINITY] {
            let error = imputer
                .try_transform(&Dataset::new(df!("x" => [v]).unwrap(), ""))
                .unwrap_err();
            assert!(error.to_string().contains("infinity"), "{error}");
        }
        assert_eq!(
            imputer
                .transform(&Dataset::new(df!("x" => [f64::NAN]).unwrap(), ""))
                .to_list("x"),
            [2.0]
        );
        let error = imputer
            .try_transform(&Dataset::new(df!("y" => [1.0]).unwrap(), ""))
            .unwrap_err();
        assert!(
            matches!(error, PreprocessError::MissingColumn { .. }),
            "{error}"
        );
    }

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = Dataset::new(df!("s" => [Some("a"), None]).unwrap(), "");
        let err: String = SimpleImputer::new().try_fit(&ds).unwrap_err().to_string();
        assert_eq!(err, "column 's' is not numeric (found str)");
        let unfitted: String = SimpleImputer::new()
            .try_transform(&ds)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            unfitted.starts_with("SimpleImputer was not fitted on column 's'"),
            "{unfitted}"
        );
    }

    #[test]
    fn another_missing_value_refuses_a_column_with_nan() {
        // scikit-learn: SimpleImputer(missing_values=0.0) on [0, 2, nan, 4] raises "Input X
        // contains NaN"; the mean would be NaN and fill the zeros with it.
        let ds = Dataset::new(
            df!("x" => [0.0, 2.0, f64::NAN, 4.0], "y" => [0.0, 1.0, 2.0, 3.0]).unwrap(),
            "",
        );
        for strategy in ["mean", "median", "most_frequent"] {
            let error = SimpleImputer::new()
                .missing_values(0.0)
                .strategy(strategy)
                .try_fit(&ds)
                .unwrap_err();
            assert!(
                matches!(&error, PreprocessError::Nan { column, .. } if column == "x"),
                "{error}"
            );
        }
        let fitted = SimpleImputer::new()
            .missing_values(0.0)
            .fit_transform(&ds.select(&["y"]));
        assert_eq!(fitted.to_list("y"), [2.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_column_named_count_gets_its_mode() {
        let ds: Dataset = Dataset::new(
            df!("count" => [Some(2.0), Some(2.0), Some(1.0), None]).unwrap(),
            "",
        );
        let out: Dataset = SimpleImputer::new()
            .strategy("most_frequent")
            .fit_transform(&ds);
        assert_eq!(
            floats(&out, "count"),
            [Some(2.0), Some(2.0), Some(1.0), Some(2.0)]
        );
    }
}

/// A number `missing_values`, compared with a column in the column's own type.
#[derive(Clone, Copy)]
enum Marker {
    Whole(i128),
    Float(f64),
}

impl Marker {
    fn of(value: &AnyValue) -> Option<Self> {
        Some(match value {
            AnyValue::Float64(f) => Self::Float(*f),
            AnyValue::Float32(f) => Self::Float(f64::from(*f)),
            other if other.dtype().is_integer() => Self::Whole(other.extract::<i128>()?),
            _ => return None,
        })
    }

    /// Which values of `c` are the marker; a null is not.
    fn matches(self, c: &Column) -> PolarsResult<Vec<bool>> {
        let dtype: &DataType = c.dtype();
        Ok(if dtype.is_integer() {
            let whole: Option<i128> = match self {
                Self::Whole(i) => Some(i),
                // Exactly that integer, or none: 2^63 is past i64 and below u64::MAX.
                Self::Float(f) if f.fract() == 0.0 && f.abs() < 2f64.powi(127) => Some(f as i128),
                Self::Float(_) => None,
            };
            let unsigned: bool = dtype.is_unsigned_integer();
            let values: Column = c.cast(if unsigned {
                &DataType::UInt64
            } else {
                &DataType::Int64
            })?;
            match unsigned {
                true => values
                    .u64()?
                    .iter()
                    .map(|v| v.is_some_and(|v| Some(i128::from(v)) == whole))
                    .collect(),
                false => values
                    .i64()?
                    .iter()
                    .map(|v| v.is_some_and(|v| Some(i128::from(v)) == whole))
                    .collect(),
            }
        } else if *dtype == DataType::Float32 {
            let marker: f32 = match self {
                Self::Whole(i) => i as f32,
                Self::Float(f) => f as f32,
            };
            c.f32()?.iter().map(|v| v == Some(marker)).collect()
        } else if dtype.is_float() {
            let marker: f64 = match self {
                Self::Whole(i) => i as f64,
                Self::Float(f) => f,
            };
            c.cast(&DataType::Float64)?
                .f64()?
                .iter()
                .map(|v| v == Some(marker))
                .collect()
        } else {
            vec![false; c.len()]
        })
    }
}
