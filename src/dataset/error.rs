//! [`DatasetError`]: why reading or changing a [`Dataset`](crate::dataset::Dataset) failed.

use polars::error::PolarsError;
use thiserror::Error;

use crate::metadata::error::MetadataError;

/// Why reading or changing a [`Dataset`](crate::dataset::Dataset) failed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DatasetError {
    /// The file to read does not exist.
    #[error("file not found at '{absolute}' (given '{path}', relative to '{cwd}')")]
    FileNotFound {
        /// The path as given.
        path: String,
        /// The path made absolute.
        absolute: String,
        /// The working folder the path was read from.
        cwd: String,
    },

    /// No column has this name. The message suggests the closest name.
    #[error(
        "column '{requested}' not found in dataset.{} Available columns: {available}",
        crate::utils::did_you_mean(.requested, .available)
    )]
    ColumnNotFound {
        /// The name asked for.
        requested: String,
        /// The dataset's column names, joined by ", ".
        available: String,
    },

    /// A select or a drop left no column.
    #[error("no columns left: Dataset::select got none, or Dataset::drop dropped them all")]
    EmptySelect,

    /// A number column was needed.
    #[error("column '{column}' is not numeric (found {actual_dtype})")]
    ColumnNotNumeric {
        /// The column's name.
        column: String,
        /// The column's dtype.
        actual_dtype: String,
    },

    /// A text, bool or other category column was needed.
    #[error("column '{column}' is not categorical (found {actual_dtype})")]
    ColumnNotCategorical {
        /// The column's name.
        column: String,
        /// The column's dtype.
        actual_dtype: String,
    },

    /// `read_excel` got a sheet name the workbook does not have.
    #[error("sheet '{sheet}' not found. Sheets: {available}")]
    SheetNotFound {
        /// The sheet asked for.
        sheet: String,
        /// The workbook's sheets, joined by ", ".
        available: String,
    },

    /// A file or a database could not be read.
    #[error("could not read {what}: {reason}")]
    Read {
        /// What was read: a path, or a server URL without its password.
        what: String,
        /// The reader's own message.
        reason: String,
    },

    /// A file could not be written. An old file at the path stays whole.
    #[error("could not write {path}: {reason}")]
    Write {
        /// The file's path.
        path: String,
        /// The system's message.
        reason: String,
    },

    /// An option got a value it doesn't take.
    #[error("{option} = '{value}' is not valid; use {expected}")]
    InvalidOption {
        /// The option's name.
        option: &'static str,
        /// The value given.
        value: String,
        /// The values it takes.
        expected: &'static str,
    },

    /// The stats or their cache failed.
    #[error(transparent)]
    Metadata(#[from] MetadataError),

    /// Polars failed.
    #[error("{}", crate::utils::polars_message(.0))]
    Polars(#[from] PolarsError),
}
