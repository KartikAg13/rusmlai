//! [`PreprocessError`].

use polars::error::PolarsError;
use thiserror::Error;

use crate::dataset::error::DatasetError;

/// What can fail while fitting or applying a transformer.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PreprocessError {
    /// A stats lookup failed, for example a text column given to a scaler.
    #[error(transparent)]
    Dataset(#[from] DatasetError),

    /// A Polars query failed.
    #[error("{}", crate::utils::polars_message(.0))]
    Polars(#[from] PolarsError),

    /// `transform` saw a column that `fit` never learned.
    #[error(
        "{transformer} was not fitted on column '{column}': call fit first, on data that has this column"
    )]
    NotFitted {
        /// The transformer's name.
        transformer: &'static str,
        /// The column it doesn't know.
        column: String,
    },

    /// A [`ColumnTransformer::add`](crate::preprocess::ColumnTransformer::add) names a column
    /// that is neither an input column nor the output of an earlier add.
    #[error(
        "add '{add}' reads column '{column}', which is not an input column or an earlier add's output.{} Available: {available}",
        crate::utils::did_you_mean(.column, .available)
    )]
    UnknownColumn {
        /// The add's name.
        add: String,
        /// The missing column.
        column: String,
        /// The columns it could read.
        available: String,
    },

    /// An option got a value it doesn't take.
    #[error("{option} = '{value}' is not valid; use {expected}")]
    InvalidOption {
        /// The option's name.
        option: &'static str,
        /// The value given.
        value: String,
        /// What it takes.
        expected: String,
    },

    /// A step that learns from the target was fitted without one.
    #[error(
        "{step} learns from the target: use it in a Pipeline, which passes the target, or call its own fit(dataset, target)"
    )]
    NeedsTarget {
        /// The step's name.
        step: &'static str,
    },

    /// A transformer fit or applied on a column that holds infinity (scikit-learn: "Input X
    /// contains infinity").
    #[error(
        "{transformer} can't use column '{column}': it holds infinity. Clip it or make those values null first"
    )]
    Infinite {
        /// The transformer's name.
        transformer: &'static str,
        /// The column.
        column: String,
    },

    /// A `SimpleImputer` whose `missing_values` is not NaN fit on a column that holds NaN
    /// (scikit-learn: "Input X contains NaN").
    #[error(
        "{transformer} can't fit column '{column}': it holds NaN, and missing_values is another value. Make the NaN null first, or fill them with a second SimpleImputer"
    )]
    Nan {
        /// The transformer's name.
        transformer: &'static str,
        /// The column.
        column: String,
    },

    /// A step that reads no missing values ([`PCA`](crate::preprocess::PCA)) got a column with
    /// nulls or NaN (scikit-learn: "Input X contains NaN").
    #[error(
        "{transformer} can't use column '{column}': it has missing values. Put a SimpleImputer before it"
    )]
    Missing {
        /// The transformer's name.
        transformer: &'static str,
        /// The column.
        column: String,
    },

    /// `fit` got no rows (scikit-learn: "Found array with 0 sample(s)").
    #[error("{transformer} can't fit on a dataset with no rows")]
    Empty {
        /// The transformer's name.
        transformer: &'static str,
    },

    /// A step failed for a reason of its own, as text (the target of a `TargetEncoder`, values
    /// too large for a `PCA`).
    #[error("{0}")]
    Step(String),

    /// `transform` got data without a column that `fit` saw.
    #[error("transform needs column '{column}', which fit saw but this dataset doesn't have")]
    MissingColumn {
        /// The missing column.
        column: String,
    },

    /// `transform` gave an encoder a value that its `fit` never saw.
    #[error(
        "column '{column}' has {}, which fit never saw. To allow it, use .handle_unknown(\"ignore\") on a OneHotEncoder, or .handle_unknown(\"use_encoded_value\").unknown_value(..) on an OrdinalEncoder",
        .category.as_ref().map_or("a category".to_string(), |c| format!("the category '{c}'"))
    )]
    UnknownAtTransform {
        /// The input column with the unknown category.
        column: String,
        /// The first unknown category, when one of the first 10,000 distinct values is it.
        category: Option<String>,
    },

    /// An encoder found categories it was not told about.
    #[error("{transformer} found unknown categories [{categories}] in column '{column}'. {hint}")]
    UnknownCategory {
        /// The encoder's name.
        transformer: &'static str,
        /// The column.
        column: String,
        /// The unknown categories.
        categories: String,
        /// How to fix it.
        hint: &'static str,
    },
}
