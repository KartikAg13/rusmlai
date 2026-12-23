//! Column stats and the one-plan computation behind them.

use std::borrow::Cow;

use polars::datatypes::DataType;
use polars::frame::{DataFrame, column::Column};
use polars::lazy::dsl::Expr;
use polars::lazy::frame::{IntoLazy, LazyFrame};
use polars::prelude::{
    ChunkAgg, ChunkVar, DslPlan, Engine, Field, Float64Chunked, NewChunkedArray, PlSmallStr,
    Schema, apply_multiple, len, lit, when,
};
use serde::{Deserialize, Serialize};

use crate::metadata::error::MetadataError;
use crate::metadata::utils::unwrap_f64;
use crate::utils::col;

/// Stats of a numeric column, with nulls skipped. NaN when the column has no values.
/// `std` and `variance` use `ddof = 1`, like pandas; the quartiles interpolate linearly.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// let cgpa = ds.try_numeric_stats("cgpa").unwrap();
/// assert_eq!((cgpa.min, cgpa.median, cgpa.max), (5.1, 7.4, 9.0));
/// assert!((cgpa.variance - cgpa.std * cgpa.std).abs() < 1e-12);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// cgpa = ds["cgpa"]
/// assert (cgpa.min(), cgpa.median(), cgpa.max()) == (5.1, 7.4, 9.0)
/// assert abs(cgpa.var() - cgpa.std() ** 2) < 1e-12  # both with ddof = 1, like rusmlai
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NumericStats {
    #[serde(with = "stat")]
    /// Arithmetic mean.
    pub mean: f64,
    #[serde(with = "stat")]
    /// The 50% quantile.
    pub median: f64,
    #[serde(with = "stat")]
    /// Sample standard deviation.
    pub std: f64,
    #[serde(with = "stat")]
    /// Sample variance.
    pub variance: f64,
    #[serde(with = "stat")]
    /// Smallest value.
    pub min: f64,
    #[serde(with = "stat")]
    /// Largest value.
    pub max: f64,
    #[serde(with = "stat")]
    /// The 25% quantile.
    pub quantile_25: f64,
    #[serde(with = "stat")]
    /// The 75% quantile.
    pub quantile_75: f64,
    /// Distinct non-null values, for an integer column only: what tells a row number or an
    /// id from a count ([`ColumnRole`](super::role::ColumnRole)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unique_count: Option<usize>,
}

/// Stats of a text, boolean or other non-numeric column, with nulls skipped. A column with a
/// distinct value in nearly every row (an id, a name) keeps only its 1,000 most frequent
/// categories, so a 630,000-name column does not fill the cache: `unique_count` stays exact.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// let passed = ds.try_categorical_stats("passed").unwrap();
/// assert_eq!(passed.categories, [("true".to_string(), 8), ("false".to_string(), 4)]);
/// assert_eq!(passed.mode, "true");
/// ```
///
/// Ties sort by name, so the mode is always the same:
///
/// ```
/// use rusmlai::prelude::*;
/// let batch = read_csv("tests/fixtures/data/students.csv").try_categorical_stats("batch").unwrap().clone();
/// assert_eq!(batch.unique_count, 3);
/// assert_eq!(batch.mode, "B13"); // B13, B14 and B15 have 4 rows each
/// assert!((batch.entropy - 3f64.ln()).abs() < 1e-12);
/// ```
///
/// Python:
///
/// ```python
/// import math
/// import pandas as pd
/// from scipy.stats import entropy
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// assert ds["passed"].value_counts().to_dict() == {True: 8, False: 4}
/// assert ds["passed"].mode()[0] == True
///
/// batch = ds["batch"]
/// assert (batch.nunique(), batch.mode()[0]) == (3, "B13")  # pandas also breaks ties by name
/// assert abs(entropy(batch.value_counts()) - math.log(3)) < 1e-12  # nats, like rusmlai
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CategoricalStats {
    /// Distinct non-null values.
    pub unique_count: usize,
    /// `(value, count)`, most frequent first, ties by name.
    pub categories: Vec<(String, u64)>,
    /// The most frequent value; empty if the column has no values.
    pub mode: String,
    /// Shannon entropy of the counts, in nats.
    pub entropy: f64,
}

/// The stats of one column: numeric dtypes get [`NumericStats`], all others [`CategoricalStats`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ColumnStats {
    /// An integer or float column.
    Numeric(NumericStats),
    /// Any other column.
    Categorical(CategoricalStats),
}

/// Categories a near-unique text column keeps (charts show at most 30, and cache at most 1,000).
const KEPT_CATEGORIES: usize = 1000;

pub(crate) fn nan_if_null<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
}

/// A stat in JSON: ±inf as "inf" / "-inf" (serde_json writes it as `null`, which reads back
/// as NaN: the variance of [0, 1e200] is inf), NaN as `null`.
mod stat {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Stat {
        Number(Option<f64>),
        Text(String),
    }

    pub(super) fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        match *v {
            f64::INFINITY => Stat::Text("inf".into()),
            f64::NEG_INFINITY => Stat::Text("-inf".into()),
            v => Stat::Number(Some(v)),
        }
        .serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        match Stat::deserialize(d)? {
            Stat::Number(v) => Ok(v.unwrap_or(f64::NAN)),
            Stat::Text(t) => t.parse::<f64>().map_err(serde::de::Error::custom),
        }
    }
}

impl ColumnStats {
    /// The std (`power` 1) or variance (2) of `x` from `f`, on x − min, halved past 1e300
    /// (exact: the spread is the same, and [-1e308, 1e308] spans 1e308, not inf). Where the std lands past
    /// 1e100 or below 1e-100 its squares would overflow or lose digits first ([0, 1e200] gave
    /// inf, [0, 1e-200] gave 0): there the values are divided by their range first, and the
    /// result scaled back.
    /// The mean of `x` as the cached stats give it: where the sum overflows (1e308 and
    /// 1e308) and the values are finite, the sum of each one's share, (x − min) / 2n, then back.
    /// Polars sums in pairs, so 128 of 1e308 and 128 of −1e308 overflow to inf − inf = NaN.
    pub(crate) fn mean_of(x: &Expr) -> Expr {
        let plain: Expr = x.clone().mean();
        let min: Expr = x.clone().min();
        let n: Expr = x.clone().count().cast(DataType::Float64);
        let wide: Expr = (((x.clone() * lit(0.5) - min.clone() * lit(0.5)) / n).sum()
            + min.clone() * lit(0.5))
            * lit(2.0);
        let overflowed: Expr = plain
            .clone()
            .is_finite()
            .not()
            .and(min.is_finite())
            .and(x.clone().max().is_finite());
        when(overflowed).then(wide).otherwise(plain)
    }

    /// The linear quantile `q` of a float `x` (the median at 0.5) in each group, by the code of
    /// the column stats: Polars' own gives NaN between -inf and a finite value, and inf for
    /// [-1e308, 1e308]. One Vec per group, so only for a column that holds such values.
    pub(crate) fn quantile_of(x: &Expr, q: f64) -> Expr {
        let kept = |dtype: &DataType| match dtype {
            DataType::Float32 => DataType::Float32,
            _ => DataType::Float64,
        };
        let of = move |c: &mut [Column]| {
            let mut values: Vec<f64> = present_values(&c[0])?;
            let v: Option<f64> =
                (!values.is_empty()).then(|| NumericStats::quantile(&mut values, q));
            Column::new(c[0].name().clone(), [v]).cast(&kept(c[0].dtype()))
        };
        apply_multiple(
            of,
            [x.clone()],
            move |_: &Schema, f: &[Field]| Ok(Field::new(f[0].name().clone(), kept(f[0].dtype()))),
            true,
        )
    }

    /// [`ColumnStats::mean_of`] over values without null or NaN: the expression reads min and
    /// max inside each branch, which Polars computes again for each (`Dataset::mean` was 5×
    /// slower than pandas).
    pub(crate) fn mean_of_values(values: &[f64]) -> f64 {
        let plain: f64 = Float64Chunked::from_slice(PlSmallStr::EMPTY, values)
            .mean()
            .unwrap_or(f64::NAN);
        let (min, max): (f64, f64) = extent(values);
        if plain.is_finite() || !min.is_finite() || !max.is_finite() {
            return plain;
        }
        let n: f64 = values.len() as f64;
        let shares = values.iter().map(|&x| (x * 0.5 - min * 0.5) / n);
        let sum: f64 = Float64Chunked::from_iter_values(PlSmallStr::EMPTY, shares)
            .sum()
            .unwrap_or(0.0);
        (sum + min * 0.5) * 2.0
    }

    /// [`ColumnStats::spread`] over values without null or NaN, as `[std, variance]`: the same
    /// rules in two passes, where the expression made Polars find min and max dozens of times
    /// (the stats of one column were 5× slower than pandas).
    pub(crate) fn spreads(values: &[f64]) -> [f64; 2] {
        let (min, max): (f64, f64) = extent(values);
        Self::spreads_within(values, min, max)
    }

    /// [`ColumnStats::spreads`] of values whose [`extent`] is `(min, max)`, already known.
    pub(crate) fn spreads_within(values: &[f64], min: f64, max: f64) -> [f64; 2] {
        let var = |v: Vec<f64>| {
            Float64Chunked::from_vec(PlSmallStr::EMPTY, v)
                .var(1)
                .unwrap_or(f64::NAN)
        };
        let big: bool = max.abs() > 1e300 || min.abs() > 1e300;
        let (h, grow): (f64, f64) = if big { (0.5, 2.0) } else { (1.0, 1.0) };
        let half: Vec<f64> = values.iter().map(|&x| x * h - min * h).collect();
        let range: f64 = max * h - min * h;
        let unit: f64 = if range > 0.0 { range } else { 1.0 };
        // `half` moves into the variance; the rare branch below makes it again, the same way.
        let plain: f64 = var(half);
        let std: f64 = plain.sqrt() * grow;
        if std > 1e-100 && std < 1e100 {
            return [plain.sqrt() * grow, plain * grow * grow];
        }
        let up: f64 = if unit < 1e-250 { 2f64.powi(600) } else { 1.0 };
        let scaled: f64 = var(values
            .iter()
            .map(|&x| x * h - min * h)
            .map(|x| (x * up) / (unit * up))
            .collect());
        [
            scaled.sqrt() * grow * unit,
            scaled * grow * grow * unit * unit,
        ]
    }

    pub(crate) fn spread(x: &Expr, f: impl Fn(Expr) -> Expr, power: i32) -> Expr {
        // Halved only where x − min may overflow: a half of 5e-324 rounds to 0, and the std
        // of [0, 5e-324] came out 0.
        let big: Expr = x.clone().max().abs().gt(lit(1e300)).or(x
            .clone()
            .min()
            .abs()
            .gt(lit(1e300)));
        let h: Expr = when(big.clone()).then(lit(0.5)).otherwise(lit(1.0));
        let grow: Expr = when(big).then(lit(2.0)).otherwise(lit(1.0));
        let back: Expr = (0..power).fold(lit(1.0), |b, _| b * grow.clone());
        let half: Expr = x.clone() * h.clone() - x.clone().min() * h.clone();
        let range: Expr = x.clone().max() * h.clone() - x.clone().min() * h;
        let unit: Expr = when(range.clone().gt(lit(0.0)))
            .then(range)
            .otherwise(lit(1.0));
        let std: Expr = half.clone().std(1) * grow;
        let tame: Expr = std.clone().gt(lit(1e-100)).and(std.lt(lit(1e100)));
        // The 2^power first: [0, 3e-162] has the variance 4.5e-324, a subnormal that
        // 0.5 · unit · unit (1e-324) would round to 0 before the 4.
        // Polars divides by a scalar as a product with its inverse, which is inf for a subnormal
        // range (0 / 5e-324 gave NaN): both sides go up by 2^600 first.
        let up: Expr = when(unit.clone().lt(lit(1e-250)))
            .then(lit(2f64.powi(600)))
            .otherwise(lit(1.0));
        let mut scaled: Expr = f((half.clone() * up.clone()) / (unit.clone() * up)) * back.clone();
        for _ in 0..power {
            scaled = scaled * unit.clone(); // one factor at a time: unit² alone may overflow
        }
        when(tame).then(f(half) * back).otherwise(scaled)
    }

    /// The stats of every column of `dataframe`, in column order, from one Polars plan.
    ///
    /// ```
    /// use rusmlai::polars::df;
    /// use rusmlai::metadata::dataset::stats::ColumnStats;
    /// let frame = df!("x" => [1.0, 2.0, 4.0], "s" => ["a", "b", "a"]).unwrap();
    /// let stats = ColumnStats::compute_stats(&frame).unwrap();
    /// assert!(matches!(&stats[0], ColumnStats::Numeric(n) if n.median == 2.0));
    /// assert!(matches!(&stats[1], ColumnStats::Categorical(c) if c.mode == "a"));
    /// ```
    pub fn compute_stats(dataframe: &DataFrame) -> Result<Vec<ColumnStats>, MetadataError> {
        let columns: &[Column] = dataframe.columns();
        let lazy: LazyFrame = dataframe.clone().lazy();
        let mut aggregates: Vec<Expr> = Vec::new();
        let mut plans: Vec<DslPlan> = Vec::new();
        for (i, column) in columns.iter().enumerate() {
            let name: &str = column.name().as_str();
            if column.dtype().is_numeric() {
                // Mean, std, variance, min and max come from the values in Rust (`moments`).
                if column.dtype().is_integer() {
                    let distinct: Expr = col(name).drop_nulls().n_unique().cast(DataType::Float64);
                    aggregates.push(distinct.alias(format!("{i}:unique")));
                }
            } else {
                // A time groups by its integer: Polars' streaming group_by on a duration of 40
                // rows or more panics ("entered unreachable code", hot_groups/row_encoded.rs).
                let temporal: bool = column.dtype().is_temporal();
                let key: Expr = if temporal {
                    col(name).to_physical()
                } else {
                    col(name)
                };
                let mut counts: LazyFrame = lazy
                    .clone()
                    .select([key])
                    .drop_nulls(None)
                    .group_by([col(name)])
                    .agg([len().alias(crate::utils::count_name(name))]);
                if temporal {
                    counts = counts.with_columns([col(name).cast(column.dtype().clone())]);
                }
                plans.push(counts.logical_plan);
            }
        }
        plans.push(lazy.clone().select(aggregates).logical_plan);

        let numeric: Vec<&Column> = columns.iter().filter(|c| c.dtype().is_numeric()).collect();
        let threads: usize = std::thread::available_parallelism().map_or(4, |n| n.get());
        let (mut outs, quartiles): (Vec<DataFrame>, Vec<NumericStats>) = std::thread::scope(|s| {
            let handles: Vec<_> = numeric
                .chunks(numeric.len().div_ceil(threads).max(1))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|c| NumericStats::moments(c))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let outs = LazyFrame::collect_all_with_engine(
                plans,
                Engine::Auto,
                lazy.get_current_optimizations(),
            );
            let quartiles: Result<Vec<NumericStats>, MetadataError> = handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect();
            Ok::<_, MetadataError>((outs?, quartiles?))
        })?;

        let aggregated: DataFrame = outs.pop().unwrap();
        let mut counts = outs.into_iter();
        let mut quartiles = quartiles.into_iter();
        columns
            .iter()
            .enumerate()
            .map(|(i, column)| {
                if column.dtype().is_numeric() {
                    Ok(ColumnStats::Numeric(NumericStats {
                        unique_count: match column.dtype().is_integer() {
                            true => Some(unwrap_f64(&aggregated, &format!("{i}:unique"))? as usize),
                            false => None,
                        },
                        ..quartiles.next().unwrap()
                    }))
                } else {
                    CategoricalStats::categorical(&counts.next().unwrap(), column.name().as_str())
                        .map(ColumnStats::Categorical)
                }
            })
            .collect()
    }
}

/// The values of a numeric column as float64, without null and NaN (missing, as in pandas).
pub(crate) fn present_values(column: &Column) -> Result<Vec<f64>, polars::prelude::PolarsError> {
    let column: Column = column.cast(&DataType::Float64)?;
    let ca = column.f64()?;
    Ok(if ca.null_count() == 0 {
        ca.into_no_null_iter().filter(|v| !v.is_nan()).collect()
    } else {
        ca.iter().flatten().filter(|v| !v.is_nan()).collect()
    })
}

/// [`present_values`], borrowed from a float64 column of one chunk with no null and no NaN
/// (`read_csv` gives one chunk per column), else copied. The chunked array comes too when it
/// has no validity mask, so its own `mean` takes the very path a copy of its values would.
fn present(
    column: &Column,
) -> Result<(Cow<'_, [f64]>, Option<&Float64Chunked>), polars::prelude::PolarsError> {
    if let Ok(ca) = column.f64()
        && ca.chunks().len() == 1
        && let Ok(slice) = ca.cont_slice()
        && !slice.iter().any(|v| v.is_nan())
    {
        let whole: Option<&Float64Chunked> = ca.chunks()[0].validity().is_none().then_some(ca);
        return Ok((Cow::Borrowed(slice), whole));
    }
    Ok((Cow::Owned(present_values(column)?), None))
}

/// The smallest and largest of values without NaN; NaN for none.
pub(crate) fn extent(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::NAN, f64::NAN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

impl NumericStats {
    /// The mean of a column whose sum overflows: a running mean of the halves, taken from
    /// `min` (each step stays within the range of the values).
    fn wide_mean(values: &[f64], min: f64) -> f64 {
        let mut mean: f64 = 0.0;
        let mut seen: f64 = 0.0;
        for &v in values {
            seen += 1.0;
            mean += ((v * 0.5 - min * 0.5) - mean) / seen;
        }
        2.0 * (mean + min * 0.5)
    }

    /// Every stat of a numeric column but its distinct count, from its values in Rust.
    fn moments(column: &Column) -> Result<NumericStats, MetadataError> {
        let (present, whole) = present(column)?;
        // The spread first: the quantiles reorder the values, and the sums would then add in
        // another order. The quantiles sort a copy of their own.
        let spread: NumericStats = Self::spread_of(&present, whole);
        let mut values: Vec<f64> = present.into_owned();
        let median: f64 = Self::quantile(&mut values, 0.5);
        let n: usize = values.len();
        let (quantile_25, quantile_75): (f64, f64) = if n >= 16 {
            // The median's select left the m smallest values before place m and the largest
            // after it, so each quartile selects within its own half: an order statistic is
            // one value whichever way it is found.
            let m: usize = ((n - 1) as f64 * 0.5) as usize;
            let (head, tail): (&mut [f64], &mut [f64]) = values.split_at_mut(m + 1);
            let (q25, q75): (f64, f64) = (
                Self::quantile_of(&mut head[..m], 0.25, n),
                Self::quantile_of(tail, 0.75, n),
            );
            (q25, q75)
        } else {
            (
                Self::quantile(&mut values, 0.25),
                Self::quantile(&mut values, 0.75),
            )
        };
        Ok(NumericStats {
            median,
            quantile_25,
            quantile_75,
            ..spread
        })
    }

    /// [`NumericStats::quantile`] of `q` among `n` values, of which `part` is the first `m` (if
    /// `q` is low) or the last (if high) after a select at the middle: only the place changes.
    fn quantile_of(part: &mut [f64], q: f64, n: usize) -> f64 {
        let pos: f64 = q * (n - 1) as f64;
        let lower: usize = pos as usize;
        // The place of `lower` in `part`: the last values of the sorted order start after the median.
        let first: usize = if q < 0.5 { 0 } else { n - part.len() };
        Self::at(part, lower - first, pos - lower as f64, q)
    }

    /// Mean, std, variance, min and max of a numeric column, by the code [`ColumnStats`] uses,
    /// with the median and quartiles NaN: the numbers a scaler fits from, without the sorts.
    /// Never stored, so a column's cached stats stay whole.
    pub(crate) fn moments_only(column: &Column) -> Result<NumericStats, MetadataError> {
        let (present, whole) = present(column)?;
        Ok(Self::spread_of(&present, whole))
    }

    /// Min and max of a numeric column alone: what the role of a float column needs. Never
    /// stored.
    pub(crate) fn extent_only(column: &Column) -> Result<NumericStats, MetadataError> {
        let (min, max): (f64, f64) = extent(&present(column)?.0);
        Ok(NumericStats {
            min,
            max,
            ..NumericStats::default()
        })
    }

    /// [`NumericStats::moments_only`] of values without null and NaN; `whole` is the chunked
    /// array they were borrowed from, when it has no validity mask (its mean needs no copy).
    fn spread_of(values: &[f64], whole: Option<&Float64Chunked>) -> NumericStats {
        let (min, max): (f64, f64) = extent(values);
        let mean: Option<f64> = match whole {
            Some(ca) => ca.mean(),
            None => Float64Chunked::from_slice(PlSmallStr::EMPTY, values).mean(),
        };
        let mut mean: f64 = mean.unwrap_or(f64::NAN);
        // The sum of 1e308 and 1e308 is inf, but their mean is not: between two finite
        // values the mean is finite, so the sum is redone as a running mean.
        if !mean.is_finite() && min.is_finite() && max.is_finite() {
            mean = Self::wide_mean(values, min);
        }
        // On x − min: the spread is the same, and [b, b, b + 1] at b = 7e14 is then
        // [0, 0, 1], exact, where Polars' variance of the raw values was 1% off.
        // Halved first, which is exact, so [-1e308, 1e308] spans 1e308, not inf.
        let [std, variance]: [f64; 2] = ColumnStats::spreads_within(values, min, max);
        NumericStats {
            mean,
            std,
            variance,
            min,
            max,
            median: f64::NAN,
            quantile_25: f64::NAN,
            quantile_75: f64::NAN,
            unique_count: None,
        }
    }

    pub(crate) fn quantile(values: &mut [f64], q: f64) -> f64 {
        if values.is_empty() {
            return f64::NAN;
        }
        let pos: f64 = q * (values.len() - 1) as f64;
        let lower: usize = pos as usize;
        Self::at(values, lower, pos - lower as f64, q)
    }

    /// The value `frac` of the way from the `lower`-th smallest of `values` to the next one.
    fn at(values: &mut [f64], lower: usize, frac: f64, q: f64) -> f64 {
        let (_, low, above) = values.select_nth_unstable_by(lower, f64::total_cmp);
        let low: f64 = *low;
        if frac == 0.0 {
            return low;
        }
        let high: f64 = above.iter().copied().min_by(f64::total_cmp).unwrap_or(low);
        if high == low {
            return low; // [inf, inf]: inf − inf would be NaN (pandas: inf)
        }
        match high - low {
            // [-1e308, 1e308]: the gap overflows, the weighted sum does not (pandas: 0).
            gap if gap.is_infinite() && low.is_finite() && high.is_finite() => {
                low * (1.0 - frac) + high * frac
            }
            // One end infinite, as pandas: its median is the mean of the two, that end ([-inf, 0]
            // gave -inf + inf · 0.5 = NaN), and a quartile numpy's two-sided lerp ([-inf, 0]:
            // q25 NaN, q75 -inf).
            _ if low.is_infinite() != high.is_infinite() && q == 0.5 => {
                if low.is_infinite() {
                    low
                } else {
                    high
                }
            }
            gap if low.is_infinite() != high.is_infinite() && frac >= 0.5 => {
                high - gap * (1.0 - frac)
            }
            gap => low + gap * frac,
        }
    }
}

impl CategoricalStats {
    /// Shannon entropy in nats of a list of counts. Zero counts are skipped.
    ///
    /// ```
    /// use rusmlai::metadata::dataset::stats::CategoricalStats;
    /// assert_eq!(CategoricalStats::entropy([5.0].into_iter()), 0.0);
    /// assert!((CategoricalStats::entropy([1.0, 1.0, 0.0].into_iter()) - 2f64.ln()).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import math
    /// from scipy.stats import entropy
    /// assert entropy([5.0]) == 0.0
    /// assert abs(entropy([1.0, 1.0, 0.0]) - math.log(2)) < 1e-12
    /// ```
    pub fn entropy(counts: impl Iterator<Item = f64> + Clone) -> f64 {
        let n: f64 = counts.clone().sum();
        counts
            .map(|count| count / n)
            .filter(|p| *p > 0.0)
            .fold(0.0, |h: f64, p: f64| h + p * (1.0 / p).ln())
    }

    fn categorical(counts: &DataFrame, name: &str) -> Result<CategoricalStats, MetadataError> {
        let labels: Column = crate::utils::as_text(counts.column(name)?)?;
        let n: Column = counts
            .column(crate::utils::count_name(name))?
            .cast(&DataType::UInt64)?;
        let mut categories: Vec<(String, u64)> = labels
            .str()?
            .iter()
            .zip(n.u64()?.iter())
            .filter_map(|(label, c)| Some((label?.to_string(), c?)))
            .collect();
        categories.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let unique_count: usize = categories.len();
        let values: u64 = categories.iter().map(|(_, count)| count).sum();
        let mode: String = categories
            .first()
            .map(|(s, _)| s.clone())
            .unwrap_or_default();
        let entropy: f64 =
            CategoricalStats::entropy(categories.iter().map(|&(_, count)| count as f64));
        // A value in nearly every row: an id or a name. Keep the most frequent only.
        if unique_count > KEPT_CATEGORIES && unique_count as f64 >= 0.95 * values as f64 {
            categories.truncate(KEPT_CATEGORIES);
        }
        Ok(CategoricalStats {
            unique_count,
            mode,
            entropy,
            categories,
        })
    }
}

#[cfg(test)]
mod tests {
    use polars::df;
    use polars::prelude::{QuantileMethod, lit};

    use super::*;

    /// The quartiles selected within the median's halves are the ones a select of the whole
    /// slice finds, to the bit, with ties, ±0, infinities and every size around the cutoff.
    #[test]
    fn quartiles_from_halves_equal_quartiles_from_the_whole() {
        let mut seed: u64 = 7;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };
        for n in (1..70).chain([127, 128, 1000, 4097]) {
            for kind in 0..4 {
                let values: Vec<f64> = (0..n)
                    .map(|_| match (kind, next() % 11) {
                        (0, _) => next() as f64 / 1000.0,
                        (1, r) => (r % 3) as f64, // many ties
                        (2, 0) => f64::INFINITY,
                        (2, 1) => f64::NEG_INFINITY,
                        (2, 2) => -0.0,
                        (2, r) => r as f64 * 0.5 - 2.0,
                        (_, r) => {
                            if r % 2 == 0 {
                                0.0
                            } else {
                                -0.0
                            }
                        }
                    })
                    .collect();
                let column: Column = Column::new("v".into(), values.clone());
                let got: NumericStats = NumericStats::moments(&column).unwrap();
                let mut whole: Vec<f64> = values;
                let want: [f64; 3] =
                    [0.5, 0.25, 0.75].map(|q| NumericStats::quantile(&mut whole, q));
                let bits = |x: f64| x.to_bits();
                assert_eq!(
                    [got.median, got.quantile_25, got.quantile_75].map(bits),
                    want.map(bits),
                    "n {n}, kind {kind}"
                );
            }
        }
    }

    fn numeric(frame: &DataFrame) -> NumericStats {
        match ColumnStats::compute_stats(frame).unwrap().remove(0) {
            ColumnStats::Numeric(s) => s,
            other => panic!("expected numeric stats, got {other:?}"),
        }
    }

    fn categorical(frame: &DataFrame) -> CategoricalStats {
        match ColumnStats::compute_stats(frame).unwrap().remove(0) {
            ColumnStats::Categorical(s) => s,
            other => panic!("expected categorical stats, got {other:?}"),
        }
    }

    #[test]
    fn quantile_edge_cases() {
        let q = |v: &[f64], q: f64| NumericStats::quantile(&mut v.to_vec(), q);
        assert!(q(&[], 0.5).is_nan());
        assert_eq!(q(&[7.0], 0.25), 7.0);
        assert_eq!(q(&[1.0, 2.0], 0.5), 1.5);
        assert_eq!(q(&[3.0, 1.0, 2.0], 0.5), 2.0); // odd length
        assert_eq!(q(&[4.0, 1.0, 3.0, 2.0], 0.5), 2.5); // even length
        assert_eq!(q(&[5.0, 5.0, 5.0, 1.0], 0.5), 5.0); // duplicates
        assert_eq!(q(&[-3.0, -1.0, -2.0], 0.25), -2.5); // negatives
        assert_eq!(q(&[3.0, 1.0, 2.0], 0.0), 1.0);
        assert_eq!(q(&[3.0, 1.0, 2.0], 1.0), 3.0);
        assert!(q(&[1.0, f64::NAN], 1.0).is_nan()); // NaN sorts last, like Polars
    }

    #[test]
    fn nan_is_left_out_of_every_stat() {
        // pandas skips NaN, any NaN (0.0 / 0.0 on x86 has the sign bit set): describe() of
        // [-nan, 3, 1, 2] gives mean 2, 25% 1.5, 50% 2, 75% 2.5.
        let s: NumericStats = numeric(&df!("x" => [-f64::NAN, 3.0, 1.0, 2.0]).unwrap());
        assert_eq!(
            (s.mean, s.quantile_25, s.median, s.quantile_75),
            (2.0, 1.5, 2.0, 2.5)
        );
        assert_eq!((s.min, s.max, s.std), (1.0, 3.0, 1.0));
    }

    #[test]
    fn the_rust_moments_are_the_expressions() {
        let tiny: f64 = 5e-324;
        let cases: [Vec<f64>; 8] = [
            vec![1.0, 2.0, 4.0],
            vec![7e14, 7e14, 7e14 + 1.0],
            vec![-1e308, 1e308],
            vec![0.0, 1e200],
            vec![0.0, 1e-200, 3e-200],
            vec![0.0, tiny],
            vec![1e308; 300],
            vec![5.0],
        ];
        for v in cases {
            let frame: DataFrame = df!("x" => &v).unwrap();
            let x: Expr = col("x");
            let out: DataFrame = frame
                .lazy()
                .select([
                    ColumnStats::mean_of(&x).alias("mean"),
                    ColumnStats::spread(&x, |e| e.std(1), 1).alias("std"),
                    ColumnStats::spread(&x, |e| e.var(1), 2).alias("var"),
                ])
                .collect()
                .unwrap();
            let [std, var]: [f64; 2] = ColumnStats::spreads(&v);
            for (name, got) in [
                ("mean", ColumnStats::mean_of_values(&v)),
                ("std", std),
                ("var", var),
            ] {
                let want: f64 = unwrap_f64(&out, name).unwrap();
                assert!(
                    want.is_nan() && got.is_nan()
                        || want == got
                        || (want - got).abs() <= 1e-15 * want.abs(),
                    "{name} of {v:?}: {want} vs {got}"
                );
            }
        }
    }

    #[test]
    fn quartiles_match_polars_linear() {
        let values: Vec<f64> = (0..101)
            .map(|i| ((i * 37) % 101) as f64 * 0.5 - 7.0)
            .collect();
        let frame: DataFrame = df!("x" => &values).unwrap();
        let polars: DataFrame = frame
            .clone()
            .lazy()
            .select([0.25, 0.5, 0.75].map(|q| {
                col("x")
                    .quantile(lit(q), QuantileMethod::Linear)
                    .alias(format!("{q}"))
            }))
            .collect()
            .unwrap();
        let ours: NumericStats = numeric(&frame);
        assert_eq!(ours.quantile_25, unwrap_f64(&polars, "0.25").unwrap());
        assert_eq!(ours.median, unwrap_f64(&polars, "0.5").unwrap());
        assert_eq!(ours.quantile_75, unwrap_f64(&polars, "0.75").unwrap());
    }

    #[test]
    fn numeric_stats_skip_nulls_and_use_ddof_1() {
        let frame: DataFrame =
            df!("x" => [Some(1.0), None, Some(2.0), Some(3.0), Some(4.0)]).unwrap();
        let s: NumericStats = numeric(&frame);
        assert_eq!((s.mean, s.median, s.min, s.max), (2.5, 2.5, 1.0, 4.0));
        assert!((s.variance - 5.0 / 3.0).abs() < 1e-12);
        assert!((s.std - (5.0f64 / 3.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn all_null_columns_give_nan_and_no_categories() {
        let s: NumericStats = numeric(&df!("x" => [None::<f64>, None]).unwrap());
        assert!(s.mean.is_nan() && s.median.is_nan() && s.min.is_nan());
        let c: CategoricalStats = categorical(&df!("s" => [None::<&str>, None]).unwrap());
        assert_eq!((c.unique_count, c.mode.as_str(), c.entropy), (0, "", 0.0));
    }

    #[test]
    fn categories_sort_by_count_then_name() {
        let frame: DataFrame = df!("s" => ["b", "c", "a", "c", "b", "d"]).unwrap();
        let c: CategoricalStats = categorical(&frame);
        let names: Vec<&str> = c.categories.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["b", "c", "a", "d"]);
        assert_eq!(c.mode, "b");
    }

    #[test]
    fn bool_columns_are_categorical() {
        let c: CategoricalStats = categorical(&df!("p" => [true, false, true]).unwrap());
        assert_eq!(
            c.categories,
            [("true".to_string(), 2), ("false".to_string(), 1)]
        );
    }

    #[test]
    fn entropy_is_in_nats() {
        assert_eq!(CategoricalStats::entropy([5.0].into_iter()), 0.0);
        assert!((CategoricalStats::entropy([1.0, 1.0].into_iter()) - 2f64.ln()).abs() < 1e-15);
        // scipy.stats.entropy([3, 1])
        assert!(
            (CategoricalStats::entropy([3.0, 1.0].into_iter()) - 0.562_335_144_618_808_3).abs()
                < 1e-15
        );
        assert_eq!(CategoricalStats::entropy([0.0, 4.0].into_iter()), 0.0); // 0 ln 0 = 0
    }

    #[test]
    fn zero_rows_and_zero_columns_do_not_fail() {
        let empty: DataFrame = df!("x" => Vec::<f64>::new(), "s" => Vec::<&str>::new()).unwrap();
        let stats: Vec<ColumnStats> = ColumnStats::compute_stats(&empty).unwrap();
        assert!(matches!(&stats[0], ColumnStats::Numeric(s) if s.mean.is_nan()));
        assert!(matches!(&stats[1], ColumnStats::Categorical(c) if c.unique_count == 0));
        assert!(
            ColumnStats::compute_stats(&DataFrame::empty())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn text_only_frames_need_no_numeric_select() {
        let c: CategoricalStats = categorical(&df!("s" => ["x", "y", "x"]).unwrap());
        assert_eq!((c.mode.as_str(), c.unique_count), ("x", 2));
    }

    /// The textbook linear quantile on a sorted copy (numpy's default).
    fn reference(values: &[f64], q: f64) -> f64 {
        let mut sorted: Vec<f64> = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let pos: f64 = q * (sorted.len() - 1) as f64;
        let (lo, hi): (usize, usize) = (pos.floor() as usize, pos.ceil() as usize);
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    }

    proptest::proptest! {
        #[test]
        fn quantile_matches_a_sort(
            values in proptest::collection::vec(-1e6f64..1e6, 1..200),
            dups in proptest::collection::vec(0usize..200, 0..50),
            q in 0.0f64..=1.0,
        ) {
            let mut values: Vec<f64> = values;
            let extra: Vec<f64> = dups.iter().map(|i| values[i % values.len()]).collect();
            values.extend(extra);
            let expected: f64 = reference(&values, q);
            let got: f64 = NumericStats::quantile(&mut values.clone(), q);
            proptest::prop_assert!((got - expected).abs() <= 1e-9 * expected.abs().max(1.0), "{got} vs {expected}");
        }
    }

    /// A float64 column of one chunk is read in place; split in two chunks it is copied, as
    /// every column was before. Both give the same bits, the rare branch of tiny spreads too.
    #[test]
    fn borrowed_and_copied_values_give_the_same_bits() {
        use polars::prelude::{NamedFrom, Series};
        let sets: [Vec<f64>; 4] = [
            (0..10_001)
                .map(|i| ((i * 7919) % 10_007) as f64 * 0.37 - 1234.5)
                .collect(),
            (0..5_000).map(|i| 7e14 + (i % 3) as f64).collect(),
            (0..4_000).map(|i| (i % 5) as f64 * 1e-200).collect(),
            vec![-1e308, 1e308, 0.0, 5e307],
        ];
        let bits = |n: &NumericStats| {
            [
                n.mean,
                n.std,
                n.variance,
                n.min,
                n.max,
                n.median,
                n.quantile_25,
                n.quantile_75,
            ]
            .map(f64::to_bits)
        };
        for values in sets {
            let one: Column = Series::new("x".into(), values.clone()).into();
            let mut two: Series = Series::new("x".into(), values[..values.len() / 2].to_vec());
            two.append(&Series::new(
                "x".into(),
                values[values.len() / 2..].to_vec(),
            ))
            .unwrap();
            let two: Column = two.into();
            assert!(matches!(
                present(&one).unwrap(),
                (Cow::Borrowed(_), Some(_))
            ));
            assert!(matches!(present(&two).unwrap(), (Cow::Owned(_), None)));
            assert_eq!(
                bits(&NumericStats::moments(&one).unwrap()),
                bits(&NumericStats::moments(&two).unwrap())
            );
            assert_eq!(
                bits(&NumericStats::moments_only(&one).unwrap()),
                bits(&NumericStats::moments_only(&two).unwrap())
            );
        }
    }
}
