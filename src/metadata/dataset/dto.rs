//! The serde shape of the stats cache file. NaN stats are written as `null`.

use std::sync::OnceLock;

use indexmap::IndexMap;
use polars::datatypes::DataType;
use serde::{Deserialize, Serialize};

use crate::metadata::dataset::{info::ColumnInfo, role::ColumnRole, stats::ColumnStats};

/// The layout of the `{stem}.json` file. A file of another version is stale and computed again:
/// version 1 (2026-11-18) adds the column roles and the distinct count of integer columns;
/// version 2 (2026-12-04) reads pandas' missing values ("NA", "NULL", ...) as null, which
/// can change a column's type; version 3 (2026-12-08) leaves NaN out of the stats and adds
/// `missing_count`, as pandas counts NaN as missing; version 4 (2026-12-09) computes the
/// variance on the values minus their minimum, which is exact for close large values;
/// version 5 (2026-12-09) keeps ±inf stats as "inf" / "-inf" (they read back as NaN before);
/// version 6 (2026-12-10) scales the std and variance of very wide or very narrow columns;
/// version 7 (2026-12-14) reads blank-then-number and signed (`+2`) columns as numbers, and takes
/// the mean of values whose sum overflows from a running mean; version 8 (2026-12-16) skips
/// blank and whitespace-only lines, as pandas does (a row of nulls before, and text for "   ");
/// version 9 (2026-12-17) takes the median of [inf, inf] as inf, and the std of [0, 5e-324] as
/// more than 0 (x − min is halved only past 1e300); version 10 (2026-12-18) takes a quantile
/// between an infinite and a finite value as the infinite one ([-inf, 0] has the median -inf),
/// and reads a CSV that starts with a byte order mark, or a quote after spaces, as pandas does;
/// version 11 (2026-12-18) reads a quote inside an unquoted field as text, and a CSV column of
/// missing values only as float64, as pandas does; version 12 (2026-12-20) ends a CSV line at a
/// lone `\r` and reads `"a"b` as `ab`, as pandas does; version 13 (2026-12-20, later) skips a
/// blank line after a byte order mark, and `to_csv` writes no stats for a lone blank header;
/// version 14 (2026-12-22) reads `Infinity` and `INF` as inf, as pandas does.
pub const STATS_VERSION: u32 = 14;

/// The `{stem}.json` file.
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct DatasetCacheDTO {
    /// [`STATS_VERSION`] when the file was written; 0 in a file from before versions.
    #[serde(default)]
    pub version: u32,
    /// The CSV's `(size, mtime)` when the file was written; a mismatch makes the file stale.
    pub fingerprint: (u64, u64),
    /// One entry per column, in column order.
    pub columns: IndexMap<String, ColumnInfoDTO>,
}

impl DatasetCacheDTO {
    /// The file for a CSV of `fingerprint` whose columns are `columns`, at this version.
    pub fn new(
        fingerprint: (u64, u64),
        columns: &IndexMap<String, std::sync::Arc<ColumnInfo>>,
    ) -> Self {
        Self {
            version: STATS_VERSION,
            fingerprint,
            columns: (columns.iter())
                .map(|(name, info)| (name.clone(), ColumnInfoDTO::from(info.as_ref())))
                .collect(),
        }
    }
}

/// [`ColumnInfo`] as stored on disk.
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct ColumnInfoDTO {
    /// The Polars dtype, stored through serde so every dtype round-trips.
    pub dtype: DataType,
    /// Null values in the column.
    pub null_count: usize,
    /// Nulls plus NaN.
    pub missing_count: usize,
    /// `None` when the stats were not computed.
    pub stats: Option<ColumnStats>,
    /// What the column is for; `None` when not known yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<ColumnRole>,
    /// The role was set by hand (`set_role`), so a rename keeps it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub chosen: bool,
}

impl From<ColumnInfoDTO> for ColumnInfo {
    fn from(dto: ColumnInfoDTO) -> Self {
        Self {
            dtype: dto.dtype,
            null_count: dto.null_count,
            missing_count: dto.missing_count,
            stats: dto.stats.map_or_else(OnceLock::new, OnceLock::from),
            role: dto.role.map_or_else(OnceLock::new, OnceLock::from),
            chosen: dto.chosen,
            bins: Default::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use polars::prelude::*;

    use super::*;

    #[test]
    fn column_info_round_trips_through_json() {
        let frame: DataFrame = df!(
            "i" => [1i64, 2],
            "f" => [1.5, f64::NAN],
            "s" => ["a", "b"],
            "b" => [true, false]
        )
        .unwrap();
        let mut columns: Vec<Column> = frame.columns().to_vec();
        columns.push(
            Column::new("d".into(), [0i32, 1])
                .cast(&DataType::Date)
                .unwrap(),
        );
        let frame: DataFrame = DataFrame::new(2, columns).unwrap();
        let stats: Vec<ColumnStats> = ColumnStats::compute_stats(&frame).unwrap();
        for (column, stats) in frame.columns().iter().zip(stats) {
            let info: ColumnInfo = ColumnInfo::with_stats(column, stats);
            let json: String = serde_json::to_string(&ColumnInfoDTO::from(&info)).unwrap();
            let back: ColumnInfo = serde_json::from_str::<ColumnInfoDTO>(&json).unwrap().into();
            assert_eq!(back.dtype, info.dtype, "{json}");
            assert_eq!(back.null_count, info.null_count);
            assert_eq!(
                format!("{:?}", back.stats.get()),
                format!("{:?}", info.stats.get())
            );
        }
    }

    #[test]
    fn nan_stats_are_written_as_null_and_read_back_as_nan() {
        let column: Column = Column::new("x".into(), [None::<f64>]);
        let stats: ColumnStats =
            ColumnStats::compute_stats(&DataFrame::new(1, vec![column.clone()]).unwrap())
                .unwrap()
                .remove(0);
        let json: String = serde_json::to_string(&ColumnInfoDTO::from(&ColumnInfo::with_stats(
            &column, stats,
        )))
        .unwrap();
        assert!(json.contains("\"mean\":null"), "{json}");
        let back: ColumnInfo = serde_json::from_str::<ColumnInfoDTO>(&json).unwrap().into();
        assert!(matches!(back.stats.get(), Some(ColumnStats::Numeric(s)) if s.mean.is_nan()));
    }
}
