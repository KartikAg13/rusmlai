//! Transformers that clean and encode a [`Dataset`], and the [`ColumnTransformer`] that combines
//! them. A transformer learns in `fit` by reading the cached stats, and gives Polars expressions,
//! so a whole [`ColumnTransformer`] runs as one lazy `select`.

use std::{collections::HashSet, fmt::Debug, sync::Arc};

use indexmap::IndexMap;
use polars::prelude::{DataFrame, DataType, Expr, IntoLazy, Series};

use crate::utils::col;
use crate::{
    dataset::Dataset,
    error::OrFatal,
    metadata::{
        Metadata,
        dataset::{DatasetCache, info::ColumnInfo},
        plot::PlotCache,
    },
};

pub mod binning;
pub mod column_transformer;
pub mod encoder;
pub mod error;
pub mod imputer;
pub mod pca;
pub mod sampler;
pub mod scaler;
pub mod target_encoder;

pub use binning::{KBinsDiscretizer, QuantileTransformer};
pub use column_transformer::ColumnTransformer;
pub use encoder::{CountEncoder, LabelEncoder, OneHotEncoder, OrdinalEncoder};
pub use error::PreprocessError;
pub use imputer::SimpleImputer;
pub use pca::{NComponents, PCA};
pub use sampler::{RandomOverSampler, RandomUnderSampler, Sampler, SamplingStrategy};
pub use scaler::{MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler};
pub use target_encoder::TargetEncoder;

/// Output column name to the expression that computes it.
pub type Exprs = IndexMap<String, Expr>;

/// [`PreprocessError::Empty`] for a dataset with no rows, which a `fit` can learn nothing from.
pub(crate) fn not_empty(
    dataset: &Dataset,
    transformer: &'static str,
) -> Result<(), PreprocessError> {
    match dataset.height() {
        0 => Err(PreprocessError::Empty { transformer }),
        _ => Ok(()),
    }
}

/// [`not_empty`], and [`PreprocessError::Infinite`] for a float column that holds ±inf, which
/// would turn what the fit learns into NaN (scikit-learn: "Input X contains infinity"). Polars'
/// cached min and max skip NaN and keep ±inf.
pub(crate) fn finite(dataset: &Dataset, transformer: &'static str) -> Result<(), PreprocessError> {
    not_empty(dataset, transformer)?;
    // A float column without stats is checked by one query for all of them, not by computing
    // its stats (the sorts of the median and quartiles), which the check doesn't need.
    let mut unstated: Vec<String> = Vec::new();
    for column in dataset.columns() {
        let info = dataset.try_column_info(&column)?;
        if info.dtype.is_float() && info.stats.get().is_none() {
            unstated.push(column);
        }
    }
    let checks: Vec<Expr> = (unstated.iter().enumerate())
        .map(|(i, c)| col(c).is_infinite().any(true).alias(format!("{i}")))
        .collect();
    let any: DataFrame = match checks.is_empty() {
        true => DataFrame::empty(),
        false => dataset
            .dataframe()
            .clone()
            .lazy()
            .select(checks)
            .collect()?,
    };
    for column in dataset.columns() {
        if dataset.try_column_info(&column)?.dtype.is_float() {
            let infinite: bool = match unstated.iter().position(|c| *c == column) {
                Some(i) => any.columns()[i]
                    .bool()
                    .is_ok_and(|b| b.get(0) == Some(true)),
                None => {
                    let stats = dataset.try_numeric_stats(&column)?;
                    stats.min.is_infinite() || stats.max.is_infinite()
                }
            };
            if infinite {
                return Err(PreprocessError::Infinite {
                    transformer,
                    column,
                });
            }
        }
    }
    Ok(())
}

/// [`finite`], and a text column that holds "inf": a number transformer reads text as numbers,
/// as scikit-learn does, so "inf" is infinity there (an encoder's "inf" is a category).
pub(crate) fn numbers_finite(
    dataset: &Dataset,
    transformer: &'static str,
) -> Result<(), PreprocessError> {
    finite(dataset, transformer)?;
    let texts: Vec<String> = (dataset.dataframe().columns().iter())
        .filter(|c| c.dtype().is_string())
        .map(|c| c.name().to_string())
        .collect();
    infinite_in(dataset, texts, transformer)
}

/// [`PreprocessError::Infinite`] for the first of `columns` (float, or text read as numbers)
/// that holds ±inf, in one pass; and text that is no number ("bad"), which the cast would
/// make a silent null: `ColumnNotNumeric` (scikit-learn: "could not convert string to float").
fn infinite_in(
    dataset: &Dataset,
    columns: Vec<String>,
    transformer: &'static str,
) -> Result<(), PreprocessError> {
    if columns.is_empty() {
        return Ok(());
    }
    let checks: Vec<Expr> = (columns.iter().enumerate())
        .flat_map(|(i, c)| {
            let number: Expr = col(c).cast(DataType::Float64);
            [
                number
                    .clone()
                    .is_infinite()
                    .any(true)
                    .alias(format!("{i}:inf")),
                number
                    .is_null()
                    .and(col(c).is_not_null())
                    .any(true)
                    .alias(format!("{i}:word")),
            ]
        })
        .collect();
    let any: DataFrame = dataset
        .dataframe()
        .clone()
        .lazy()
        .select(checks)
        .collect()?;
    let hit = |k: usize| {
        any.columns()[k]
            .bool()
            .is_ok_and(|b| b.get(0) == Some(true))
    };
    for (i, column) in columns.into_iter().enumerate() {
        if hit(2 * i) {
            return Err(PreprocessError::Infinite {
                transformer,
                column,
            });
        }
        if hit(2 * i + 1) {
            let actual_dtype: String = "text that is no number".into();
            return Err(crate::dataset::error::DatasetError::ColumnNotNumeric {
                column,
                actual_dtype,
            }
            .into());
        }
    }
    Ok(())
}

/// Refuses a dataset without one of the columns `fit` saw, as scikit-learn does.
pub(crate) fn all_fitted(dataset: &Dataset, fitted: &[String]) -> Result<(), PreprocessError> {
    let have: Vec<String> = dataset.columns();
    match fitted.iter().find(|c| !have.contains(c)) {
        Some(column) => Err(PreprocessError::MissingColumn {
            column: column.clone(),
        }),
        None => Ok(()),
    }
}

/// [`PreprocessError::Infinite`] for a float column of `dataset` that one of `outputs` reads
/// and changes (a text column too with `numbers`, as [`numbers_finite`]), in one pass, without
/// stats (a transform's input often has none yet). A column that passes through unchanged or
/// that no output reads may hold ±inf, as scikit-learn's `ColumnTransformer` lets its
/// remainder hold it.
pub(crate) fn no_infinity(
    dataset: &Dataset,
    outputs: &Exprs,
    transformer: &'static str,
    numbers: bool,
) -> Result<(), PreprocessError> {
    let read: HashSet<&str> = (outputs.iter())
        .filter(|(name, expr)| **expr != col(name.as_str()))
        .flat_map(|(_, expr)| expr.into_iter())
        .filter_map(|e| match e {
            Expr::Column(name) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let read: Vec<String> = (dataset.dataframe().columns().iter())
        .filter(|c| {
            (c.dtype().is_float() || (numbers && c.dtype().is_string()))
                && read.contains(c.name().as_str())
        })
        .map(|c| c.name().to_string())
        .collect();
    infinite_in(dataset, read, transformer)
}

/// A step that learns from a dataset and then rewrites it, like a scikit-learn transformer.
pub trait Transform: Debug + CloneTransform + SaveTransform + Send + Sync {
    /// Learns from every column of `dataset`, normally by reading its cached stats. A fit that
    /// fails changes nothing.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::Dataset`] for a column of the wrong type (a scaler on text).
    /// - [`PreprocessError::Empty`] for a dataset with no rows.
    /// - [`PreprocessError::Infinite`] for a float column that holds ±inf.
    /// - [`PreprocessError::Nan`] for NaN in a `SimpleImputer` whose missing value is not NaN.
    /// - [`PreprocessError::InvalidOption`] for settings that don't fit the data.
    /// - [`PreprocessError::UnknownCategory`] for a value outside the categories you gave.
    /// - [`PreprocessError::UnknownColumn`] for a `ColumnTransformer` add that reads a column
    ///   the dataset does not have.
    /// - [`PreprocessError::NeedsTarget`] for a step that learns from the target (`TargetEncoder`)
    ///   fit without it: use [`Transform::try_fit_with_target`].
    ///
    /// ```
    /// use rusmlai::{prelude::*, steps};
    /// let text = Dataset::new(df!("c" => ["a", "b"]).unwrap(), "");
    /// let error = StandardScaler::new().try_fit(&text).unwrap_err();
    /// assert!(matches!(error, PreprocessError::Dataset(DatasetError::ColumnNotNumeric { .. })));
    /// let x = Dataset::new(df!("x" => [1.0, f64::INFINITY, 2.0]).unwrap(), "");
    /// assert!(matches!(StandardScaler::new().try_fit(&x), Err(PreprocessError::Infinite { .. })));
    /// assert!(matches!(StandardScaler::new().try_fit(&x.iloc(0..0)), Err(PreprocessError::Empty { .. })));
    /// let nan = Dataset::new(df!("x" => [1.0, f64::NAN, -1.0]).unwrap(), "");
    /// let error = SimpleImputer::new().missing_values(-1.0).try_fit(&nan).unwrap_err();
    /// assert!(matches!(error, PreprocessError::Nan { .. }));
    ///
    /// let error = OneHotEncoder::new().categories(&[&["a"], &["b"]]).try_fit(&text).unwrap_err();
    /// assert!(matches!(error, PreprocessError::InvalidOption { option: "categories", .. }));
    /// let error = OrdinalEncoder::new().categories(&[&["a"]]).try_fit(&text).unwrap_err();
    /// assert!(matches!(&error, PreprocessError::UnknownCategory { categories, .. } if categories == "b"));
    ///
    /// let mut prep = ColumnTransformer::new().add("num", &["cgpaa"], steps![StandardScaler::new()]);
    /// assert!(matches!(prep.try_fit(&text), Err(PreprocessError::UnknownColumn { .. })));
    /// let mut prep = ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]);
    /// assert!(matches!(prep.try_fit(&text), Err(PreprocessError::NeedsTarget { .. })));
    /// ```
    fn try_fit(&mut self, dataset: &Dataset) -> Result<(), PreprocessError>;

    /// The output columns, as expressions of the `inputs` expressions. No data is touched, so
    /// steps compose: the output of one step is the input of the next.
    fn exprs(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError>;

    /// The columns `fit` learned from (scikit-learn's `feature_names_in_`): `transform`
    /// refuses a dataset without one of them. Empty (the default) checks nothing.
    fn fitted_columns(&self) -> Vec<String> {
        Vec::new()
    }

    /// Learns from `dataset` and the target `y`. A step that needs the target
    /// ([`TargetEncoder`]) overrides it, and gives the training rows' output when that is not
    /// `transform` of them (cross fitting); `None` means it is. The default ignores `y`, so
    /// every other step fits as without it. [`ColumnTransformer`] passes the target to each of
    /// its steps, and [`Pipeline`](crate::pipeline::Pipeline) to its `ColumnTransformer`, as
    /// scikit-learn's do.
    ///
    /// # Errors
    ///
    /// Those of [`Transform::try_fit`], and [`PreprocessError::Step`] for a step inside a
    /// [`ColumnTransformer`] whose own fit with the target failed (its message says why).
    ///
    /// ```
    /// use rusmlai::{prelude::*, steps};
    /// // A target with a null fails inside the encoder's fit, and comes out as one step error.
    /// let ds = Dataset::new(df!("c" => ["a", "b", "a", "b"], "y" => [Some(1.0), None, Some(0.0), Some(1.0)]).unwrap(), "");
    /// let y = ds.dataframe().column("y").unwrap().as_materialized_series().clone();
    /// let mut prep = ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]);
    /// let error = prep.try_fit_with_target(&ds.select(&["c"]), &y).unwrap_err();
    /// assert!(matches!(error, PreprocessError::Step(_)));
    /// ```
    fn try_fit_with_target(
        &mut self,
        dataset: &Dataset,
        y: &Series,
    ) -> Result<Option<Dataset>, PreprocessError> {
        let _ = y;
        self.try_fit(dataset)?;
        Ok(None)
    }

    /// Applies the fitted step to `dataset` in one lazy `select`. A float column that holds
    /// ±inf is refused, as scikit-learn's transformers refuse it ("Input X contains infinity").
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::NotFitted`] before `fit`.
    /// - [`PreprocessError::MissingColumn`] when a column `fit` learned from is not in `dataset`.
    /// - [`PreprocessError::UnknownAtTransform`] for a category `fit` never saw, with
    ///   `handle_unknown("error")`, the encoders' default.
    /// - [`PreprocessError::Infinite`] for a float column that holds ±inf.
    ///
    /// ```
    /// use rusmlai::{prelude::*, steps};
    /// let ab = Dataset::new(df!("c" => ["a", "b"]).unwrap(), "");
    /// let mut encoder = OneHotEncoder::new();
    /// assert!(matches!(encoder.try_transform(&ab), Err(PreprocessError::NotFitted { .. })));
    /// encoder.fit(&ab);
    /// let az = Dataset::new(df!("c" => ["a", "z"]).unwrap(), "");
    /// let error = encoder.try_transform(&az).unwrap_err();
    /// assert!(matches!(&error, PreprocessError::UnknownAtTransform { category: Some(c), .. } if c == "z"));
    ///
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0], "c" => ["a", "b"]).unwrap(), "");
    /// let mut prep = ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]);
    /// prep.fit(&ds);
    /// let error = prep.try_transform(&ds.select(&["c"])).unwrap_err();
    /// assert!(matches!(&error, PreprocessError::MissingColumn { column } if column == "x"));
    /// ```
    fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, PreprocessError> {
        let name: &'static str = std::any::type_name::<Self>()
            .rsplit("::")
            .next()
            .unwrap_or("Transform");
        all_fitted(dataset, &self.fitted_columns())?;
        let outputs: Exprs = self.exprs(&identity(dataset))?;
        no_infinity(dataset, &outputs, name, self.reads_numbers())?;
        apply(dataset, &outputs)
    }

    /// Whether the step reads its columns as numbers (a scaler, a binning step), so text "inf"
    /// is infinity, refused as ±inf is; an encoder's "inf" is a category.
    #[doc(hidden)]
    fn reads_numbers(&self) -> bool {
        false
    }

    /// Whether the fit reads a column's whole stats (the median and quartiles, the category
    /// counts). [`ColumnTransformer`] then computes the missing ones in one pass first; a fit
    /// that reads less computes only that. `true` costs time, a wrong `false` one pass per column.
    #[doc(hidden)]
    fn reads_stats(&self) -> bool {
        true
    }

    /// The checks `try_transform` makes on the input `columns` of `dataset`, for a
    /// [`ColumnTransformer`], which calls only `exprs`: text "inf" for a step that reads
    /// numbers. A step with checks of its own (`SimpleImputer`'s NaN) adds them.
    #[doc(hidden)]
    fn check_input(&self, dataset: &Dataset, columns: &[String]) -> Result<(), PreprocessError> {
        if !self.reads_numbers() {
            return Ok(());
        }
        let name: &'static str = std::any::type_name::<Self>()
            .rsplit("::")
            .next()
            .unwrap_or("Transform");
        let texts: Vec<String> = (columns.iter())
            .filter(|c| dataset.column(c).is_ok_and(|c| c.dtype().is_string()))
            .cloned()
            .collect();
        infinite_in(dataset, texts, name)
    }

    /// [`Transform::exprs`] when the data is known (a [`ColumnTransformer`]'s transform):
    /// `dataset` holds each of `inputs` as a column of its name. A step that leaves some columns
    /// as they are on this data (`SimpleImputer` with nothing to fill) says so here, so a
    /// composed step gives what the step alone gives.
    #[doc(hidden)]
    fn exprs_on(&self, dataset: &Dataset, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        let _ = dataset;
        self.exprs(inputs)
    }

    /// [`Transform::try_fit`], then [`Transform::try_transform`] on the same data.
    fn try_fit_transform(&mut self, dataset: &Dataset) -> Result<Dataset, PreprocessError> {
        self.try_fit(dataset)?;
        self.try_transform(dataset)
    }

    /// Learns from `dataset`. Panics with the error's message at your line.
    #[track_caller]
    fn fit(&mut self, dataset: &Dataset) {
        self.try_fit(dataset).or_fatal()
    }

    /// Applies what [`Transform::fit`] learned. Panics with the error's message at your line.
    #[track_caller]
    fn transform(&self, dataset: &Dataset) -> Dataset {
        self.try_transform(dataset).or_fatal()
    }

    /// `fit`, then `transform`. Panics with the error's message at your line.
    #[track_caller]
    fn fit_transform(&mut self, dataset: &Dataset) -> Dataset {
        self.try_fit_transform(dataset).or_fatal()
    }
}

/// A list of transformers for one [`ColumnTransformer::add`]; they run in order.
///
/// ```
/// use rusmlai::{preprocess::{SimpleImputer, StandardScaler}, steps};
/// let steps = steps![SimpleImputer::new(), StandardScaler::new()];
/// assert_eq!(steps.len(), 2);
/// ```
///
/// Python:
///
/// ```python
/// from sklearn.impute import SimpleImputer
/// from sklearn.pipeline import make_pipeline
/// from sklearn.preprocessing import StandardScaler
/// steps = make_pipeline(SimpleImputer(), StandardScaler())
/// assert len(steps.steps) == 2
/// ```
#[macro_export]
macro_rules! steps {
    ($($step:expr),* $(,)?) => {
        vec![$(Box::new($step) as Box<dyn $crate::preprocess::Transform>),*]
    };
}

/// Copies a boxed step, so that a `ColumnTransformer` and a `Pipeline` can be copied: a search
/// fits a copy for each candidate, like scikit-learn's `clone`. Every `Transform + Clone` has
/// it; nothing else needs to.
#[doc(hidden)]
pub trait CloneTransform {
    /// A copy of the step, boxed.
    fn clone_box(&self) -> Box<dyn Transform>;
}

impl<T: Transform + Clone + 'static> CloneTransform for T {
    fn clone_box(&self) -> Box<dyn Transform> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn Transform> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// What a saved `Pipeline` writes of a boxed step: its type's name and its settings and
/// learned values. Every `Transform + Serialize` has it.
#[doc(hidden)]
pub trait SaveTransform {
    /// The step's type name, which [`restore_transform`] reads back.
    fn kind(&self) -> &'static str;
    /// The step's settings and learned values.
    fn state(&self) -> Result<serde_json::Value, serde_json::Error>;
}

impl<T: Transform + serde::Serialize + 'static> SaveTransform for T {
    fn kind(&self) -> &'static str {
        let full: &'static str = std::any::type_name::<T>();
        full.rsplit("::").next().unwrap_or(full)
    }

    fn state(&self) -> Result<serde_json::Value, serde_json::Error> {
        serde_json::to_value(self)
    }
}

/// The step of type `kind` from its saved `state`.
fn restore_transform(
    kind: &str,
    state: serde_json::Value,
) -> Result<Box<dyn Transform>, serde_json::Error> {
    use serde::de::Error;
    fn boxed<T: Transform + serde::de::DeserializeOwned + 'static>(
        state: serde_json::Value,
    ) -> Result<Box<dyn Transform>, serde_json::Error> {
        Ok(Box::new(serde_json::from_value::<T>(state)?))
    }
    match kind {
        "StandardScaler" => boxed::<StandardScaler>(state),
        "MinMaxScaler" => boxed::<MinMaxScaler>(state),
        "MaxAbsScaler" => boxed::<MaxAbsScaler>(state),
        "RobustScaler" => boxed::<RobustScaler>(state),
        "SimpleImputer" => boxed::<SimpleImputer>(state),
        "OneHotEncoder" => boxed::<OneHotEncoder>(state),
        "OrdinalEncoder" => boxed::<OrdinalEncoder>(state),
        "LabelEncoder" => boxed::<LabelEncoder>(state),
        "CountEncoder" => boxed::<CountEncoder>(state),
        "TargetEncoder" => boxed::<TargetEncoder>(state),
        "KBinsDiscretizer" => boxed::<KBinsDiscretizer>(state),
        "QuantileTransformer" => boxed::<QuantileTransformer>(state),
        "PCA" => boxed::<PCA>(state),
        "ColumnTransformer" => boxed::<ColumnTransformer>(state),
        other => Err(serde_json::Error::custom(format!(
            "'{other}' is not a step rusmlai can load"
        ))),
    }
}

impl serde::Serialize for Box<dyn Transform> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeStruct};
        let mut out = serializer.serialize_struct("Step", 2)?;
        out.serialize_field("kind", self.kind())?;
        out.serialize_field("state", &self.state().map_err(S::Error::custom)?)?;
        out.end()
    }
}

impl<'de> serde::Deserialize<'de> for Box<dyn Transform> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        struct Step {
            kind: String,
            state: serde_json::Value,
        }
        let step: Step = Step::deserialize(deserializer)?;
        restore_transform(&step.kind, step.state).map_err(D::Error::custom)
    }
}

/// Runs `fit` on `this`, and puts `this` back as it was when it fails: a refit that refuses
/// its data partway keeps the last fit whole, not one column's new categories beside the
/// next one's old ones.
pub(crate) fn all_or_nothing<T: Clone, R, E>(
    this: &mut T,
    fit: impl FnOnce(&mut T) -> Result<R, E>,
) -> Result<R, E> {
    let before: T = this.clone();
    let done: Result<R, E> = fit(this);
    if done.is_err() {
        *this = before;
    }
    done
}

/// serde for the literal `Expr`s a `SimpleImputer` keeps (a fill value, a statistic): a
/// number, a whole number, text, true / false or null.
pub(crate) mod literal {
    use indexmap::IndexMap;
    use polars::prelude::{AnyValue, Expr, NULL, Scalar, lit};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    enum Literal {
        Float(f64),
        Int(i64),
        Text(String),
        Bool(bool),
        Null,
        /// JSON has no NaN (serde_json writes `null`, which an `f64` refuses).
        Nan,
        /// Nor ±inf.
        Inf,
        NegInf,
        /// Any other value with its dtype (a `u8`, a `u64` past 2^53, a date), so it comes
        /// back as it was, not as a float.
        Scalar(Scalar),
    }

    fn to(expr: &Expr) -> Literal {
        // A cast literal keeps its type: a null of a type (an all-null text column's fill), and
        // a 0 of the column's own type (a u64 column's), which came back as null.
        if let Expr::Cast {
            expr: inner, dtype, ..
        } = expr
            && let Expr::Literal(v) = inner.as_ref()
            && let Some(dtype) = dtype.as_literal()
        {
            let value: AnyValue = v.to_any_value().unwrap_or(AnyValue::Null);
            let value: AnyValue = if value == AnyValue::Null {
                value
            } else {
                value.strict_cast(dtype).unwrap_or(AnyValue::Null)
            };
            return Literal::Scalar(Scalar::new(dtype.clone(), value.into_static()));
        }
        let Expr::Literal(v) = expr else {
            return Literal::Null;
        };
        // A typed null that came back as a `Scalar` stays typed on its second trip.
        let dtype: polars::prelude::DataType = v.get_datatype();
        if matches!(v.to_any_value(), Some(AnyValue::Null))
            && !dtype.is_null()
            && !dtype.is_unknown()
        {
            return Literal::Scalar(Scalar::new(dtype, AnyValue::Null));
        }
        match v.to_any_value() {
            Some(a) if a.extract::<f64>().is_some_and(f64::is_nan) => Literal::Nan,
            Some(a) if a.extract::<f64>().is_some_and(f64::is_infinite) => match a.extract::<f64>()
            {
                Some(x) if x > 0.0 => Literal::Inf,
                _ => Literal::NegInf,
            },
            Some(AnyValue::Float64(x)) => Literal::Float(x),
            Some(AnyValue::Int64(x)) => Literal::Int(x),
            Some(AnyValue::Boolean(x)) => Literal::Bool(x),
            Some(AnyValue::String(x)) => Literal::Text(x.into()),
            Some(AnyValue::StringOwned(x)) => Literal::Text(x.to_string()),
            Some(AnyValue::Null) | None => Literal::Null,
            Some(other) => Literal::Scalar(Scalar::new(other.dtype(), other.into_static())),
        }
    }

    fn from(l: Literal) -> Expr {
        match l {
            Literal::Float(x) => lit(x),
            Literal::Int(x) => lit(x),
            Literal::Text(x) => lit(x),
            Literal::Bool(x) => lit(x),
            Literal::Null => lit(NULL),
            Literal::Nan => lit(f64::NAN),
            Literal::Inf => lit(f64::INFINITY),
            Literal::NegInf => lit(f64::NEG_INFINITY),
            Literal::Scalar(x) => lit(x),
        }
    }

    pub(crate) mod option {
        use super::*;
        pub(crate) fn serialize<S: Serializer>(v: &Option<Expr>, s: S) -> Result<S::Ok, S::Error> {
            v.as_ref().map(to).serialize(s)
        }
        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Option<Expr>, D::Error> {
            Ok(Option::<Literal>::deserialize(d)?.map(from))
        }
    }

    pub(crate) mod map {
        use super::*;
        pub(crate) fn serialize<S: Serializer>(
            v: &IndexMap<String, Expr>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            v.iter()
                .map(|(k, e)| (k.clone(), to(e)))
                .collect::<IndexMap<String, Literal>>()
                .serialize(s)
        }
        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<IndexMap<String, Expr>, D::Error> {
            Ok(IndexMap::<String, Literal>::deserialize(d)?
                .into_iter()
                .map(|(k, l)| (k, from(l)))
                .collect())
        }
    }
}

/// `value` if it is one of `allowed`, else an error that lists them.
pub(crate) fn one_of(
    option: &'static str,
    value: &str,
    allowed: &[&str],
) -> Result<String, PreprocessError> {
    if allowed.contains(&value) {
        return Ok(value.into());
    }
    Err(PreprocessError::InvalidOption {
        option,
        value: value.into(),
        expected: allowed
            .iter()
            .map(|a| format!("\"{a}\""))
            .collect::<Vec<String>>()
            .join(", "),
    })
}

/// Every column of `dataset` as itself.
pub(crate) fn identity(dataset: &Dataset) -> Exprs {
    dataset
        .columns()
        .into_iter()
        .map(|name| {
            let expr: Expr = col(name.as_str());
            (name, expr)
        })
        .collect()
}

/// Runs `outputs` on `parent` and builds the new dataset's metadata without computing anything:
/// a column that passes through unchanged shares its parent's stats, and every other column
/// gets empty stats that are computed on first use.
pub(crate) fn apply(parent: &Dataset, outputs: &Exprs) -> Result<Dataset, PreprocessError> {
    let selected: Vec<Expr> = outputs
        .iter()
        .map(|(name, expr)| expr.clone().alias(name.as_str()))
        .collect();
    let dataframe: DataFrame = match parent.dataframe.clone().lazy().select(selected).collect() {
        // No output column: the rows stay (Polars' empty select has none).
        Ok(_) if outputs.is_empty() => DataFrame::empty_with_height(parent.height()),
        Ok(dataframe) => dataframe,
        // `replace_strict` (the encoders) names neither the column, the value nor the option,
        // so find the output that fails, its input column, and the first value that fails it.
        // This runs only on the error path.
        Err(error) if error.to_string().contains("replace_strict") => {
            let fails = |frame: &DataFrame, expr: &Expr| {
                frame
                    .clone()
                    .lazy()
                    .select([expr.clone()])
                    .collect()
                    .is_err()
            };
            let Some(expr) = outputs.values().find(|expr| fails(&parent.dataframe, expr)) else {
                return Err(error.into());
            };
            let column: String = expr
                .into_iter()
                .find_map(|e| match e {
                    Expr::Column(name) => Some(name.to_string()),
                    _ => None,
                })
                .unwrap_or_default();
            let distinct: DataFrame = parent
                .dataframe
                .clone()
                .lazy()
                .select([col(column.as_str()).unique_stable()])
                .collect()?;
            let category: Option<String> = (0..distinct.height().min(10_000)).find_map(|i| {
                let one: DataFrame = distinct.slice(i as i64, 1);
                let text = one.columns()[0].cast(&DataType::String).ok()?;
                fails(&one, expr).then(|| text.str().ok()?.get(0).map(str::to_string))?
            });
            return Err(PreprocessError::UnknownAtTransform { column, category });
        }
        Err(error) => return Err(error.into()),
    };
    let columns: IndexMap<String, Arc<ColumnInfo>> = dataframe
        .columns()
        .iter()
        .map(|column| {
            let name: String = column.name().to_string();
            let unchanged: bool = outputs[&name] == col(name.as_str());
            let info: Arc<ColumnInfo> = match parent.metadata.dataset_cache.columns.get(&name) {
                Some(info) if unchanged => Arc::clone(info),
                _ => Arc::new(ColumnInfo::new(column)),
            };
            (name, info)
        })
        .collect();
    // The CSV's path stays, so charts auto-save next to it and models find its model cache.
    // The stats and chart caches have no file here, so nothing writes into them.
    let metadata: Metadata = Metadata {
        filepath: parent.metadata.filepath.clone(),
        height: dataframe.height(),
        width: dataframe.width(),
        dataset_cache: DatasetCache::new(columns),
        plot_cache: PlotCache::default(),
    };
    Ok(Dataset {
        dataframe,
        metadata,
    })
}
