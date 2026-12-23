//! [`PlotError`]: why a chart or a chart option failed.

use polars::error::PolarsError;
use thiserror::Error;

use crate::{dataset::error::DatasetError, models::ModelError};

/// Why a chart or a chart option failed. The `try_*` chart methods return it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PlotError {
    /// The estimator is not one of the names the chart takes.
    #[error("unknown estimator '{0}'. Use one of: mean, median, sum, min, max, std, count")]
    UnknownEstimator(String),

    /// The chart needs an x column and got `""`.
    #[error("x must name a column")]
    EmptyX,

    /// An estimator other than a count needs a y column.
    #[error(
        "estimator '{0}' needs a column of values to aggregate: pass one, or count rows instead"
    )]
    EstimatorNeedsY(String),

    /// No row has a value to draw in these columns. An empty name: there is no numeric column
    /// to draw.
    #[error("nothing to plot: {}", why_empty(.0))]
    EmptyResult(String),

    /// The chart has nothing to show for this data (the message says why).
    #[error("nothing to plot: {0}")]
    Undefined(String),

    /// A shape chart (a density, a violin) got a column with one value.
    #[error("{0} has a single value, so it has no shape to draw")]
    NoSpread(String),

    /// `bins` is 0 or above 1000.
    #[error("bins must be between 1 and 1000, got {0}")]
    InvalidBins(usize),

    /// A hue was given without an x column.
    #[error("hue needs an x column: pass x, or use the hue column as x")]
    HueNeedsX,

    /// A chart option got a value it doesn't take.
    #[error("{option}(): {reason}")]
    InvalidOption {
        /// The option's name.
        option: &'static str,
        /// What is wrong with the value.
        reason: String,
    },

    /// The chart does not support this option.
    #[error("{option}() does not work on a {chart} chart")]
    OptionNotAllowed {
        /// The option's name.
        option: &'static str,
        /// The chart's name.
        chart: &'static str,
    },

    /// Reading the dataset failed.
    #[error(transparent)]
    Dataset(#[from] DatasetError),

    /// Polars failed.
    #[error("{}", crate::utils::polars_message(.0))]
    Polars(#[from] PolarsError),

    /// A metric or a model behind a model chart failed.
    #[error(transparent)]
    Model(#[from] ModelError),
}

fn why_empty(columns: &str) -> String {
    match columns {
        "" => "there is no numeric column (identifier columns are left out)".into(),
        _ => format!("no rows of {columns} have values (nulls, NaN and infinities are left out)"),
    }
}
