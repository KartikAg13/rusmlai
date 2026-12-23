//! [`PlotResult`]: the numbers a chart caches (never its SVG).

use serde::{Deserialize, Deserializer, Serialize};

/// The cached numbers of a chart, not its SVG. A missing group is NaN, never 0.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PlotResult {
    /// One value per group: a bar chart without hue, a pie, `missing`.
    Series {
        /// The group names, in drawing order.
        labels: Vec<String>,
        /// One value per label.
        #[serde(deserialize_with = "nan_vec")]
        values: Vec<f64>,
        /// The finite values of the groups the cap left out, so `.percent` divides by the whole.
        #[serde(default)]
        rest: f64,
    },
    /// One value per x group and hue group: a bar chart with hue.
    Clustered {
        /// The x groups.
        x_labels: Vec<String>,
        /// The hue groups.
        hue_labels: Vec<String>,
        /// `grid[x][hue]`.
        #[serde(deserialize_with = "nan_grid")]
        grid: Vec<Vec<f64>>,
        /// As in `Series`.
        #[serde(default)]
        rest: f64,
    },
    /// A heatmap, a correlation matrix or a missing-value matrix.
    Matrix {
        /// The column names.
        x_labels: Vec<String>,
        /// The row names.
        y_labels: Vec<String>,
        /// `grid[y][x]`.
        #[serde(deserialize_with = "nan_grid")]
        grid: Vec<Vec<f64>>,
    },
    /// Counts in fine bins of equal width, from `lo` to `hi`.
    Hist {
        /// The left edge of the first bin.
        lo: f64,
        /// The right edge of the last bin.
        hi: f64,
        /// One name per series: the column, or each hue group.
        names: Vec<String>,
        /// `counts[series][bin]`.
        counts: Vec<Vec<f64>>,
    },
    /// `boxes[x][hue]` = lower fence, q25, median, q75, upper fence (a missing group is all
    /// NaN); `outliers[x][hue]` = the values past the fences, at most 100.
    Boxes {
        /// The x groups.
        x_labels: Vec<String>,
        /// The hue groups.
        hue_labels: Vec<String>,
        /// `boxes[x][hue]`.
        #[serde(deserialize_with = "nan_boxes")]
        boxes: Vec<Vec<[f64; 5]>>,
        /// `outliers[x][hue]`.
        outliers: Vec<Vec<Vec<f64>>>,
    },
}

impl PlotResult {
    /// True when there is nothing to draw: every value is NaN (or every count 0).
    pub(crate) fn is_empty(&self) -> bool {
        let finite = |v: &f64| v.is_finite();
        !match self {
            PlotResult::Series { values, .. } => values.iter().any(finite),
            PlotResult::Clustered { grid, .. } | PlotResult::Matrix { grid, .. } => {
                grid.iter().flatten().any(finite)
            }
            PlotResult::Hist { counts, .. } => counts.iter().flatten().any(|&n| n > 0.0),
            PlotResult::Boxes { boxes, .. } => {
                boxes.iter().flatten().any(|five| five[2].is_finite())
            }
        }
    }
}

pub(crate) fn nan_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    let values: Vec<Option<f64>> = Vec::deserialize(d)?;
    Ok(values.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

fn nan_boxes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<[f64; 5]>>, D::Error> {
    let rows: Vec<Vec<[Option<f64>; 5]>> = Vec::deserialize(d)?;
    Ok(rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|five| five.map(|v| v.unwrap_or(f64::NAN)))
                .collect()
        })
        .collect())
}

pub(crate) fn nan_grid<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> {
    let rows: Vec<Vec<Option<f64>>> = Vec::deserialize(d)?;
    Ok(rows
        .into_iter()
        .map(|row| row.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
        .collect())
}
