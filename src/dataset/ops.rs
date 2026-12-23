//! More of pandas' everyday `DataFrame` methods on a [`Dataset`]: combining (`merge`,
//! `concat`), grouping and reshaping (`groupby`, `pivot_table`, `melt`, `get_dummies`),
//! missing values (`isna`, `notna`, `ffill`, `bfill`), reductions over the columns (`sum`,
//! `mean`, `median`, `min`, `max`, `std`, `var`, `quantile`, `count`, `nunique`, `corr`) and
//! picks and changes (`unique`, `nlargest`, `nsmallest`, `iloc`, `select_dtypes`, `assign`,
//! `replace`, `clip`, `round`, `shift`, `diff`). Missing values follow pandas: NaN counts as
//! missing, and a reduction skips it. Each gives a new dataset; pandas' index has no
//! counterpart, so a reduction gives one row, and `corr` names its rows in a first column.

use std::ops::Range;

use polars::prelude::{
    ChunkApply, Column, DataFrame, DataType, Expr, Field, FillNullStrategy, Float64Chunked, IdxCa,
    IntoColumn, JoinArgs, JoinCoalesce, JoinType, LazyFrame, MaintainOrderJoin, NULL, NamedFrom,
    PlHashSet, PlSmallStr, PolarsResult, QuantileMethod, RankMethod, RankOptions, Series,
    SortMultipleOptions, SortOptions, UnionArgs, lit, when,
};

use crate::{
    dataset::{Dataset, clean::Value, error::DatasetError},
    error::OrFatal,
    plot::heat::{centered, pearson_centered, pearson_of},
    utils::{col, exact_in_f64},
};

/// The integer type that holds every key of `int` and of `float`, when every float key is a
/// whole number (NaN is a missing key): `None` when there is no such type.
fn whole_keys(int: &Column, float: &Column) -> Result<Option<DataType>, DatasetError> {
    let floats: Series = float.as_materialized_series().cast(&DataType::Float64)?;
    let floats: Vec<f64> = floats
        .f64()?
        .iter()
        .flatten()
        .filter(|v| !v.is_nan())
        .collect();
    if !floats.iter().all(|v| v.fract() == 0.0) {
        return Ok(None); // a fraction, or ±inf (whose fraction is NaN)
    }
    let two63: f64 = 2f64.powi(63);
    let ranges: [(DataType, f64, f64); 2] = [
        (DataType::Int64, -two63, two63),
        (DataType::UInt64, 0.0, 2.0 * two63),
    ];
    Ok(ranges
        .into_iter()
        .find(|(to, low, high)| {
            int.strict_cast(to).is_ok() && floats.iter().all(|v| (*low..*high).contains(v))
        })
        .map(|(to, _, _)| to))
}

/// The type that keeps every whole number of `columns` exact where Polars would join them as
/// float64 (an i64 column with a u64 one: 2^63 and 2^63 + 1 became one number): Int64, else
/// UInt64, else exact text. `None` while float64 holds every value, as pandas joins them.
fn exact_whole(columns: &[&Column]) -> Result<Option<DataType>, DatasetError> {
    let columns: Vec<&Column> = columns
        .iter()
        .copied()
        .filter(|c| !c.dtype().is_null())
        .collect();
    if columns.len() < 2 || !columns.iter().all(|c| c.dtype().is_integer()) {
        return Ok(None);
    }
    let mut joined: DataType = columns[0].dtype().clone();
    for column in &columns[1..] {
        joined = polars_core::utils::try_get_supertype(&joined, column.dtype())?;
    }
    if !joined.is_float()
        || columns
            .iter()
            .all(|c| exact_in_f64(c.as_materialized_series()))
    {
        return Ok(None);
    }
    let fits = |to: &DataType| columns.iter().all(|c| c.strict_cast(to).is_ok());
    Ok(Some(
        [DataType::Int64, DataType::UInt64]
            .into_iter()
            .find(fits)
            .unwrap_or(DataType::String),
    ))
}

/// pandas' aggregation of `v`, a column of type `dtype`, one value per group (or per column).
/// An error when two of the output columns `names` have one name (Polars' own `Duplicate`
/// names nothing the user wrote).
fn distinct_names(
    option: &'static str,
    names: impl IntoIterator<Item = String>,
) -> Result<(), DatasetError> {
    let mut seen: PlHashSet<String> = PlHashSet::default();
    match names.into_iter().find(|name| !seen.insert(name.clone())) {
        Some(value) => Err(DatasetError::InvalidOption {
            option,
            value,
            expected: "output columns of different names: rename the column, or aggregate it once",
        }),
        None => Ok(()),
    }
}

/// `func` of `v`; `wild`: a float column whose median or mean Polars can get wrong
/// ([`Dataset::wild`]).
fn agg(v: Expr, dtype: &DataType, func: &str, wild: bool) -> Result<Expr, DatasetError> {
    Ok(match func {
        // numpy sums whole numbers in 64 bits (Polars keeps Int32 and wraps); pandas joins text.
        "sum" if dtype.is_string() => v.str().join("", true),
        "sum" if dtype.is_unsigned_integer() => v.cast(DataType::UInt64).sum(),
        "sum" if dtype.is_signed_integer() => v.cast(DataType::Int64).sum(),
        "sum" => v.sum(),
        // As the cached stats: finite where the sum (1e308 + 1e308) or the gap overflows.
        "mean" if wild || !(dtype.is_primitive_numeric() || dtype.is_bool()) => {
            crate::metadata::dataset::stats::ColumnStats::mean_of(&v)
        }
        // One pass per group, in the type the guarded mean has.
        "mean" => v.mean().cast(DataType::Float64),
        "median" if wild => crate::metadata::dataset::stats::ColumnStats::quantile_of(&v, 0.5),
        "median" => v.median(),
        "min" => v.min(),
        "max" => v.max(),
        // As the cached stats: on the distance from the minimum, where 7e14 beside 7e14 + 1
        // is 0, 0, 1 and not 1% off.
        "std" => crate::metadata::dataset::stats::ColumnStats::spread(
            &v.cast(DataType::Float64),
            |e| e.std(1),
            1,
        ),
        "var" => crate::metadata::dataset::stats::ColumnStats::spread(
            &v.cast(DataType::Float64),
            |e| e.var(1),
            2,
        ),
        "count" => v.count(),
        "nunique" => v.drop_nulls().n_unique(),
        "first" => v.drop_nulls().first(),
        "last" => v.drop_nulls().last(),
        "size" => v.len(),
        _ => {
            return Err(DatasetError::InvalidOption {
                option: "aggfunc",
                value: func.into(),
                expected: "\"sum\", \"mean\", \"median\", \"min\", \"max\", \"std\", \"var\", \"count\", \"nunique\", \"first\", \"last\" or \"size\"",
            });
        }
    })
}

impl Dataset {
    /// The number and true / false columns, which pandas' `numeric_only=True` keeps.
    fn numeric(&self) -> Vec<String> {
        (self.dataframe.columns().iter())
            .filter(|c| c.dtype().is_primitive_numeric() || c.dtype().is_bool())
            .map(|c| c.name().to_string())
            .collect()
    }

    /// The number columns, without true / false (pandas' `select_dtypes("number")`).
    fn numbers(&self) -> Vec<String> {
        (self.dataframe.columns().iter())
            .filter(|c| c.dtype().is_primitive_numeric())
            .map(|c| c.name().to_string())
            .collect()
    }

    /// `name` as [`agg`] reads it for `func`: true / false stays itself for min, max, first and
    /// last (pandas keeps bool), else is 1 / 0; text has no mean, median, std or var (pandas
    /// refuses it). An unknown `func` fails here too, before any row is read.
    fn agg_input(&self, name: &str, func: &str) -> Result<Expr, DatasetError> {
        let dtype: &DataType = self.column(name)?.dtype();
        let _: Expr = agg(lit(NULL), dtype, func, false)?; // an unknown func fails first
        // A category (`cut`) has no number either: a cast made every std null.
        if (dtype.is_string() || dtype.is_categorical() || dtype.is_enum())
            && matches!(func, "mean" | "median" | "std" | "var")
        {
            return Err(DatasetError::ColumnNotNumeric {
                column: name.into(),
                actual_dtype: dtype.to_string(),
            });
        }
        match func {
            "min" | "max" | "first" | "last" => self.value(name),
            _ => self.number(name),
        }
    }

    /// Whether a float column holds an infinity or a value past 1e300, where Polars' quantile
    /// is wrong (NaN between -inf and a finite value, inf for [-1e308, 1e308]), or one whose sum
    /// over every row may overflow, and a mean with it.
    fn wild(&self, name: &str) -> Result<bool, DatasetError> {
        if !self.column(name)?.dtype().is_float() {
            return Ok(false);
        }
        let stats = self.try_spread(name)?;
        let most: f64 = (f64::MAX / self.height().max(1) as f64).min(1e300);
        Ok(stats.min < -most || stats.max > most)
    }

    /// [`Dataset::value`], with true / false as 1 / 0 so it sums and averages.
    fn number(&self, name: &str) -> Result<Expr, DatasetError> {
        let v: Expr = self.value(name)?;
        Ok(match self.column(name)?.dtype().is_bool() {
            true => v.cast(DataType::Int64),
            false => v,
        })
    }

    /// `f` of each of `columns`, under its own name: one row for an aggregation, else every row.
    /// With no column, `rows` rows of none (Polars would give none: pandas keeps the rows).
    fn try_each(
        &self,
        columns: &[String],
        rows: usize,
        f: impl Fn(&str) -> Result<Expr, DatasetError>,
    ) -> Result<Dataset, DatasetError> {
        if columns.is_empty() {
            return Ok(self.reshaped(DataFrame::empty_with_height(rows), |_| false));
        }
        let exprs: Vec<Expr> = columns
            .iter()
            .map(|c| Ok(f(c)?.alias(c)))
            .collect::<Result<_, DatasetError>>()?;
        Ok(self.reshaped(self.lazy().select(exprs).collect()?, |_| false))
    }

    /// `ffill` / `bfill`: only a column with a missing value is rebuilt; the others go through
    /// as they are, with their stats and role.
    fn try_fill(&self, strategy: FillNullStrategy) -> Result<Dataset, DatasetError> {
        let columns: Vec<String> = self.columns();
        if columns.is_empty() {
            return self.try_each(&columns, self.height(), |_| unreachable!());
        }
        let holes: Vec<String> = (columns.iter())
            .filter_map(|c| {
                self.try_column_info(c)
                    .map(|i| (i.missing_count > 0).then(|| c.clone()))
                    .transpose()
            })
            .collect::<Result<_, DatasetError>>()?;
        let exprs: Vec<Expr> = (columns.iter())
            .map(|c| {
                Ok(if holes.contains(c) {
                    self.value(c)?.fill_null_with_strategy(strategy)
                } else {
                    col(c)
                }
                .alias(c))
            })
            .collect::<Result<_, DatasetError>>()?;
        Ok(self.reshaped(self.lazy().select(exprs).collect()?, |c| {
            !holes.iter().any(|h| h == c)
        }))
    }

    fn reduce(&self, func: &str) -> Dataset {
        match func {
            "mean" | "std" | "var" => self.try_moments(func),
            "median" => self.try_quantiles(0.5, |v| v.median()),
            _ => self.try_each(&self.numeric(), 1, |c| {
                agg(
                    self.agg_input(c, func)?,
                    self.column(c)?.dtype(),
                    func,
                    false,
                )
            }),
        }
        .or_fatal()
    }

    /// `mean`, `std` or `var` as [`agg`] gives them, in Rust over each column's values: `agg`'s
    /// expressions read min and max inside every branch, which Polars computes again for each
    /// (`std` was 12× slower than pandas). The column types are the expressions'.
    fn try_moments(&self, func: &str) -> Result<Dataset, DatasetError> {
        use crate::metadata::dataset::stats::{ColumnStats, NumericStats, present_values};
        let names: Vec<String> = self.numeric();
        if names.is_empty() {
            return self.try_each(&names, 1, |_| unreachable!());
        }
        // The output types: a std or var reads float64 and gives float64 (pinned by
        // `std_and_var_are_float64_as_their_expressions_give`), so only a mean asks Polars; the
        // spread expressions took 3 ms to type-check.
        let schema: polars::prelude::Schema = match func {
            "std" | "var" => names
                .iter()
                .map(|c| (c.as_str().into(), DataType::Float64))
                .collect(),
            _ => {
                let exprs: Vec<Expr> = (names.iter())
                    .map(|c| {
                        Ok(agg(
                            self.agg_input(c, func)?,
                            self.column(c)?.dtype(),
                            func,
                            true,
                        )?
                        .alias(c))
                    })
                    .collect::<Result<_, DatasetError>>()?;
                (*self.lazy().select(exprs).collect_schema()?).clone()
            }
        };
        let columns: Vec<Column> = (names.iter())
            .map(|c| {
                let dtype: DataType = schema.get(c).cloned().unwrap_or(DataType::Float64);
                let info = self.try_column_info(c)?;
                // A number column reads its cached stats (or the five numbers alone): the same
                // values by the same code. Not true / false (no number stats), nor a mean whose
                // sum may overflow: there the cache keeps a running mean, this the shares' sum.
                let present: usize = self.height() - info.missing_count;
                if info.dtype.is_primitive_numeric() {
                    let s: NumericStats = self.try_spread(c)?;
                    let safe: bool =
                        s.min.abs().max(s.max.abs()) <= f64::MAX / (2.0 * present.max(1) as f64);
                    if func != "mean" || safe {
                        let (v, least): (f64, usize) = match func {
                            "mean" => (s.mean, 1),
                            "std" => (s.std, 2),
                            _ => (s.variance, 2),
                        };
                        let v: Option<f64> = (present >= least).then_some(v);
                        return Ok(Column::new(c.into(), [v]).cast(&dtype)?);
                    }
                }
                let values: Vec<f64> = present_values(self.column(c)?)?;
                // Polars' null: no value for a mean, fewer than two for a std or var.
                let (v, least): (f64, usize) = match func {
                    "mean" => (ColumnStats::mean_of_values(&values), 1),
                    "std" => (ColumnStats::spreads(&values)[0], 2),
                    _ => (ColumnStats::spreads(&values)[1], 2),
                };
                let v: Option<f64> = (values.len() >= least).then_some(v);
                Ok(Column::new(c.into(), [v])
                    .cast(&schema.get(c).cloned().unwrap_or(DataType::Float64))?)
            })
            .collect::<Result<_, DatasetError>>()?;
        Ok(self.reshaped(DataFrame::new_infer_height(columns)?, |_| false))
    }

    /// The sorted values of `column`, without missing ones: each as text, pandas' name of the
    /// column that `pivot_table` or `get_dummies` makes of it (a float as its float64 text, the
    /// first of -0.0 and 0.0 seen), and the test that a row holds it. Floats are compared as
    /// numbers, so -0.0 and 0.0 are one value and a Float32 row matches its float64 name.
    fn levels(&self, column: &str) -> Result<Vec<(String, Expr)>, DatasetError> {
        let float: bool = self.column(column)?.dtype().is_float();
        let v: Expr = if float {
            self.value(column)?.cast(DataType::Float64)
        } else {
            self.value(column)?
        };
        let sorted: Expr = v.drop_nulls().unique_stable().sort(SortOptions::default());
        let frame: DataFrame = self.lazy().select([sorted.alias("v")]).collect()?;
        // `as_text`: Polars casts no duration to text.
        let names: Vec<String> = crate::utils::as_text(frame.column("v")?)?
            .str()?
            .iter()
            .flatten()
            .map(String::from)
            .collect();
        let duration: bool = matches!(frame.column("v")?.dtype(), DataType::Duration(_));
        Ok(match (float, duration) {
            (true, _) => names
                .into_iter()
                .zip(frame.column("v")?.f64()?.iter().flatten())
                .map(|(name, v)| (name, col(column).cast(DataType::Float64).eq(lit(v))))
                .collect(),
            // A duration compares by its count of time units.
            (_, true) => {
                let units: Series = frame
                    .column("v")?
                    .as_materialized_series()
                    .to_physical_repr()
                    .into_owned();
                names
                    .into_iter()
                    .zip(units.i64()?.iter().flatten())
                    .map(|(name, u)| (name, col(column).to_physical().eq(lit(u))))
                    .collect()
            }
            _ => names
                .into_iter()
                .map(|name| {
                    (
                        name.clone(),
                        col(column).cast(DataType::String).eq(lit(name)),
                    )
                })
                .collect(),
        })
    }

    /// The rows of `self` and `other` joined on the columns `on` (`&[]`: the columns they
    /// share), pandas' way: `how` is `"inner"`, `"left"`, `"right"` or `"outer"`; the keys
    /// appear once; another column in both gets `_x` and `_y`; missing keys (null or NaN)
    /// match each other;
    /// inner and left joins keep the left rows' order, a right join the right's, and an outer
    /// join sorts the keys. (pandas: `df.merge(other, on="batch", how="left")`) Unlike pandas,
    /// integer keys past 2^53 never match a float key they only round to (2^53 + 1 and 2^53.0).
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let tutors = Dataset::new(df!("batch" => ["B13", "B14", "B16"], "tutor" => ["Ng", "Ito", "Roy"]).unwrap(), "");
    /// let inner = ds.merge(&tutors, &["batch"], "inner");
    /// assert_eq!(inner.to_list("id"), [0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0]);
    /// assert_eq!(ds.merge(&tutors, &["batch"], "left").shape(), (12, 7));
    /// let outer = ds.merge(&tutors, &["batch"], "outer");
    /// assert_eq!(outer.to_list("id")[..5], [0.0, 3.0, 6.0, 9.0, 1.0]);
    /// assert!(outer.to_list("id")[12].is_nan()); // B16 has no student
    /// let twice = ds.merge(&ds.select(&["id", "age"]), &["id"], "inner");
    /// assert_eq!(twice.columns(), ["id", "name", "age_x", "cgpa", "batch", "passed", "age_y"]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// tutors = pd.DataFrame({"batch": ["B13", "B14", "B16"], "tutor": ["Ng", "Ito", "Roy"]})
    /// inner = ds.merge(tutors, on="batch", how="inner")
    /// assert inner["id"].tolist() == [0, 1, 3, 4, 6, 7, 9, 10]
    /// assert ds.merge(tutors, on="batch", how="left").shape == (12, 7)
    /// outer = ds.merge(tutors, on="batch", how="outer")
    /// assert outer["id"].tolist()[:5] == [0, 3, 6, 9, 1]
    /// assert pd.isna(outer["id"].tolist()[12])
    /// twice = ds.merge(ds[["id", "age"]], on="id")
    /// assert twice.columns.tolist() == ["id", "name", "age_x", "cgpa", "batch", "passed", "age_y"]
    /// ```
    #[track_caller]
    pub fn merge(&self, other: &Dataset, on: &[&str], how: &str) -> Dataset {
        self.try_merge(other, on, how).or_fatal()
    }

    /// [`Dataset::merge`], or an unknown column or `how`, suffixes that name a column twice, or
    /// integer keys past 2^53 against float keys that are not all whole numbers (pandas
    /// rounds them alike).
    pub fn try_merge(
        &self,
        other: &Dataset,
        on: &[&str],
        how: &str,
    ) -> Result<Dataset, DatasetError> {
        let (join, order): (JoinType, MaintainOrderJoin) = match how {
            "inner" => (JoinType::Inner, MaintainOrderJoin::Left),
            "left" => (JoinType::Left, MaintainOrderJoin::Left),
            "right" => (JoinType::Right, MaintainOrderJoin::Right),
            "outer" => (JoinType::Full, MaintainOrderJoin::LeftRight),
            _ => {
                return Err(DatasetError::InvalidOption {
                    option: "how",
                    value: how.into(),
                    expected: "\"inner\", \"left\", \"right\" or \"outer\"",
                });
            }
        };
        let theirs: Vec<String> = other.columns();
        let mut keys: Vec<String> = match on.is_empty() {
            true => self
                .columns()
                .into_iter()
                .filter(|c| theirs.contains(c))
                .collect(),
            false => on
                .iter()
                .map(|c| other.column(c).and(self.column(c)).map(|_| c.to_string()))
                .collect::<Result<_, _>>()?,
        };
        let mut seen: PlHashSet<String> = PlHashSet::default();
        keys.retain(|k| seen.insert(k.clone())); // a key named twice joins once
        if keys.is_empty() {
            // pandas: MergeError "No common columns to perform merge on".
            return Err(DatasetError::InvalidOption {
                option: "on",
                value: "[]".into(),
                expected: "a column both tables have (they share no column name)",
            });
        }
        let both: Vec<String> = (self.columns().into_iter())
            .filter(|c| theirs.contains(c) && !keys.contains(c))
            .collect();
        let suffixed = |end: &str| {
            both.iter()
                .map(|c| format!("{c}{end}"))
                .collect::<Vec<String>>()
        };
        // pandas' MergeError: two output columns of one name ("v" on both sides, and a "v_x" on
        // one side only). A "v_x" on both sides is renamed too: v_x_x and v_x_y.
        let named = |c: &String, end: &str| {
            if both.contains(c) {
                format!("{c}{end}")
            } else {
                c.clone()
            }
        };
        let outputs: Vec<String> = (self.columns().iter().map(|c| named(c, "_x")))
            .chain(
                theirs
                    .iter()
                    .filter(|c| !keys.contains(c))
                    .map(|c| named(c, "_y")),
            )
            .collect();
        let mut taken: PlHashSet<&String> = PlHashSet::default();
        if let Some(clash) = outputs.iter().find(|c| !taken.insert(*c)).cloned() {
            return Err(DatasetError::InvalidOption {
                option: "merge",
                value: clash,
                expected: "suffixes that make no column twice: rename the column first",
            });
        }
        // Number keys of two types (i64 and f64) join as the type both fit, as in pandas.
        // Whole numbers stay whole (Int64, else UInt64, else exact text): as float64 the ids
        // 2^53 and 2^53 + 1 would be one key.
        let mut types: Vec<Option<DataType>> = Vec::new();
        for k in &keys {
            let (a, b): (&Column, &Column) = (self.column(k)?, other.column(k)?);
            let (ta, tb): (&DataType, &DataType) = (a.dtype(), b.dtype());
            // True is 1 and false is 0, as in pandas: a boolean key joins as the number's type.
            if ta.is_bool() != tb.is_bool()
                && (ta.is_primitive_numeric() || tb.is_primitive_numeric())
            {
                types.push(Some(if ta.is_bool() { tb.clone() } else { ta.clone() }));
                continue;
            }
            types.push(match ta != tb && ta.is_primitive_numeric() && tb.is_primitive_numeric() {
                false => None,
                true if ta.is_integer() && tb.is_integer() => Some(
                    [DataType::Int64, DataType::UInt64]
                        .into_iter()
                        .find(|to| a.strict_cast(to).is_ok() && b.strict_cast(to).is_ok())
                        .unwrap_or(DataType::String),
                ),
                // Integers against floats: the type both fit keeps keys apart while float64
                // holds every integer; else the floats, all whole, join as integers.
                true if ta.is_integer() != tb.is_integer() => {
                    let (int, float): (&Column, &Column) = if ta.is_integer() { (a, b) } else { (b, a) };
                    match exact_in_f64(int.as_materialized_series()) {
                        true => Some(polars_core::utils::try_get_supertype(ta, tb)?),
                        false => Some(whole_keys(int, float)?.ok_or_else(|| DatasetError::InvalidOption {
                            option: "merge",
                            value: k.clone(),
                            expected: "whole-number float keys against integer keys past 2^53 (as float64, 2^53 and 2^53 + 1 are one key): cast the keys to one type first",
                        })?),
                    }
                }
                true => Some(polars_core::utils::try_get_supertype(ta, tb)?),
            });
        }
        let mut args: JoinArgs = JoinArgs::new(join).with_coalesce(JoinCoalesce::CoalesceColumns);
        args.maintain_order = order;
        args.nulls_equal = true;
        let on: Vec<Expr> = keys.iter().map(col).collect();
        // NaN keys become null on both sides, so a NaN matches a null, as in pandas.
        let missing = |ds: &Dataset| -> Result<LazyFrame, DatasetError> {
            let keyed: Vec<Expr> = (keys.iter().zip(&types))
                .map(|(k, to)| {
                    ds.value(k).map(|e| {
                        to.clone()
                            .map_or(e.clone(), |to| e.cast(to))
                            .alias(k.as_str())
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(ds.lazy().with_columns(keyed))
        };
        let mut joined: LazyFrame = (missing(self)?.rename(&both, suffixed("_x"), true)).join(
            missing(other)?.rename(&both, suffixed("_y"), true),
            &on,
            &on,
            args,
        );
        if how == "outer" {
            // Text keys of whole numbers (i64 against u64 past i64) sort as numbers, not as
            // text ("10" before "2"): the negatives by i64, then the rest by u64.
            let (mut by, mut nulls_last): (Vec<Expr>, Vec<bool>) = (Vec::new(), Vec::new());
            for (k, to) in keys.iter().zip(&types) {
                match to {
                    Some(DataType::String) => {
                        by.extend([
                            col(k).is_null(),
                            col(k).cast(DataType::UInt64),
                            col(k).cast(DataType::Int64),
                        ]);
                        nulls_last.extend([true, false, true]); // a negative is no u64: first
                    }
                    _ => (by.push(col(k)), nulls_last.push(true)).0,
                }
            }
            let descending: Vec<bool> = vec![false; by.len()];
            let sort: SortMultipleOptions = SortMultipleOptions {
                descending,
                nulls_last,
                maintain_order: true,
                ..Default::default()
            };
            joined = joined.sort_by_exprs(by, sort);
        }
        // pandas' order whatever the join: the left columns where they were, then the right's others
        // (Polars puts a right join's columns the other way round).
        let order: Vec<Expr> = outputs.iter().map(|c| col(c.as_str())).collect();
        Ok(self.reshaped(joined.select(order).collect()?, |_| false))
    }

    /// The rows of every dataset, one after the other (pandas: `pd.concat([a, b])`). Columns
    /// line up by name, in the order they first appear; a dataset without a column gets
    /// missing values there, and a column of another type becomes the type both fit, as in
    /// pandas.
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let both = Dataset::concat(&[&ds, &ds.iloc(0..2)]);
    /// assert_eq!(both.shape(), (14, 6));
    /// assert_eq!(both.to_list("id")[11..], [11.0, 0.0, 1.0]);
    /// ```
    ///
    /// Edge case: other columns line up, and the missing ones are null:
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let union = Dataset::concat(&[&ds.select(&["id"]), &ds.select(&["age", "id"])]);
    /// assert_eq!(union.columns(), ["id", "age"]);
    /// assert_eq!(union.shape(), (24, 2));
    /// assert_eq!(union.isna().sum().to_list("age"), [13.0]); // 12 rows without it, 1 missing age
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// both = pd.concat([ds, ds.iloc[0:2]])
    /// assert both.shape == (14, 6)
    /// assert both["id"].tolist()[11:] == [11, 0, 1]
    /// union = pd.concat([ds[["id"]], ds[["age", "id"]]])
    /// assert union.columns.tolist() == ["id", "age"]
    /// assert union.shape == (24, 2)
    /// assert union.isna().sum()["age"] == 13
    /// ```
    #[track_caller]
    pub fn concat(datasets: &[&Dataset]) -> Dataset {
        Dataset::try_concat(datasets).or_fatal()
    }

    /// [`Dataset::concat`], or no dataset.
    pub fn try_concat(datasets: &[&Dataset]) -> Result<Dataset, DatasetError> {
        let first: &Dataset = datasets.first().ok_or(DatasetError::InvalidOption {
            option: "datasets",
            value: "[]".into(),
            expected: "one dataset or more",
        })?;
        // A dataset with rows and no column (get_dummies of an all-null column) keeps its rows,
        // as pandas does: each part holds a column of no values while they line up.
        let empty: bool = datasets.iter().any(|ds| ds.width() == 0 && ds.height() > 0);
        let mut rows: String = "__rusmlai_rows__".into();
        while datasets.iter().any(|ds| ds.columns().contains(&rows)) {
            rows.push('_');
        }
        // Whole numbers that float64 would merge keep a type that holds them all.
        let mut names: Vec<String> = Vec::new();
        for name in datasets.iter().flat_map(|ds| ds.columns()) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let mut casts: Vec<(String, DataType)> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        for name in names {
            let columns: Vec<&Column> = datasets
                .iter()
                .filter_map(|ds| ds.column(&name).ok())
                .collect();
            if let Some(to) = exact_whole(&columns)? {
                casts.push((name.clone(), to));
            }
            // A duration beside text is text, as `melt` makes it (Polars casts no duration).
            if columns.iter().any(|c| c.dtype().is_string())
                && columns
                    .iter()
                    .any(|c| matches!(c.dtype(), DataType::Duration(_)))
            {
                texts.push(name);
            }
        }
        let parts: Vec<LazyFrame> = (datasets.iter())
            .map(|ds| {
                let own: Vec<Expr> = (casts.iter())
                    .filter(|(name, _)| ds.column(name).is_ok())
                    .map(|(name, to)| col(name).cast(to.clone()))
                    .collect();
                let mut frame: DataFrame = ds.dataframe.clone();
                for name in &texts {
                    if let Ok(column) = ds.column(name)
                        && matches!(column.dtype(), DataType::Duration(_))
                    {
                        frame.with_column(crate::utils::as_text(column)?)?;
                    }
                }
                let lazy: LazyFrame = polars::prelude::IntoLazy::lazy(frame).with_columns(own);
                Ok(match empty {
                    true => lazy.with_column(lit(NULL).alias(rows.as_str())),
                    false => lazy,
                })
            })
            .collect::<Result<_, DatasetError>>()?;
        let args: UnionArgs = UnionArgs {
            to_supertypes: true,
            diagonal: true,
            ..Default::default()
        };
        let mut frame: DataFrame = polars::prelude::concat(parts, args)?.collect()?;
        if empty {
            let height: usize = frame.height();
            frame = frame.drop(&rows)?;
            if frame.width() == 0 {
                frame = DataFrame::empty_with_height(height);
            }
        }
        Ok(first.reshaped(frame, |_| false))
    }

    /// One row per group of the columns `by`, with an aggregation of other columns: `agg`
    /// pairs a column with `"sum"`, `"mean"`, `"median"`, `"min"`, `"max"`, `"std"`, `"var"`,
    /// `"count"`, `"nunique"`, `"first"`, `"last"` or `"size"`. Each result keeps its column's
    /// name (`{column}_{agg}` for a column aggregated twice). The groups sort by their keys,
    /// and rows with a missing key are left out, as in pandas.
    /// (pandas: `df.groupby("batch").agg({"cgpa": "mean"}).reset_index()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let per_batch = ds.groupby(&["batch"], &[("cgpa", "mean"), ("age", "max"), ("id", "count")]);
    /// assert_eq!(per_batch.columns(), ["batch", "cgpa", "age", "id"]);
    /// assert_eq!(per_batch.round(6).to_list("cgpa"), [7.925, 6.375, 7.866667]);
    /// assert_eq!(per_batch.to_list("age"), [22.0, 23.0, 24.0]);
    /// let both = ds.groupby(&["batch", "passed"], &[("cgpa", "min"), ("cgpa", "max")]);
    /// assert_eq!(both.to_list("cgpa_min")[..2], [6.7, 7.9]); // B13 failed, B13 passed
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// per_batch = ds.groupby("batch").agg({"cgpa": "mean", "age": "max", "id": "count"}).reset_index()
    /// assert per_batch.columns.tolist() == ["batch", "cgpa", "age", "id"]
    /// assert per_batch["cgpa"].round(6).tolist() == [7.925, 6.375, 7.866667]
    /// assert per_batch["age"].tolist() == [22, 23, 24]
    /// both = ds.groupby(["batch", "passed"])["cgpa"].agg(["min", "max"]).reset_index()
    /// assert both["min"].tolist()[:2] == [6.7, 7.9]
    /// ```
    #[track_caller]
    pub fn groupby(&self, by: &[&str], agg: &[(&str, &str)]) -> Dataset {
        self.try_groupby(by, agg).or_fatal()
    }

    /// [`Dataset::groupby`], or an unknown column or aggregation, or no key.
    pub fn try_groupby(&self, by: &[&str], aggs: &[(&str, &str)]) -> Result<Dataset, DatasetError> {
        if by.is_empty() {
            return Err(DatasetError::InvalidOption {
                option: "by",
                value: "[]".into(),
                expected: "one column or more",
            });
        }
        let mut keyed: Expr = lit(true);
        for key in by {
            keyed = keyed.and(self.present(key)?);
        }
        let mut exprs: Vec<Expr> = Vec::new();
        let mut outputs: Vec<String> = by.iter().map(|k| k.to_string()).collect();
        for (column, func) in aggs {
            let twice: bool = aggs.iter().filter(|(c, _)| c == column).count() > 1;
            let name: String = if twice {
                format!("{column}_{func}")
            } else {
                column.to_string()
            };
            outputs.push(name.clone());
            let wild: bool = matches!(*func, "median" | "mean") && self.wild(column)?;
            exprs.push(
                agg(
                    self.agg_input(column, func)?,
                    self.column(column)?.dtype(),
                    func,
                    wild,
                )?
                .alias(name),
            );
        }
        distinct_names("aggs", outputs)?;
        let keys: Vec<Expr> = by.iter().map(|k| col(*k)).collect();
        // A time key groups by its integers (`time_keys`) as a key expression, so an aggregation
        // of the key column itself (`d` first and last) still reads the times.
        let (_, back): (Vec<Expr>, Vec<Expr>) = self.time_keys(by)?;
        let groups: Vec<Expr> = by
            .iter()
            .map(|k| {
                Ok(match self.column(k)?.dtype().is_temporal() {
                    true => col(*k).to_physical(),
                    false => col(*k),
                })
            })
            .collect::<Result<_, DatasetError>>()?;
        let frame: DataFrame = self
            .lazy()
            .filter(keyed)
            .group_by(groups)
            .agg(exprs)
            .with_columns(back)
            .sort_by_exprs(keys, SortMultipleOptions::default())
            .collect()?;
        Ok(self.reshaped(frame, |_| false))
    }

    /// A table of `aggfunc` (see [`Dataset::groupby`]) of `values`: one row per value of
    /// `index`, one column per value of `columns`, named by the value as text (`"true"` and
    /// `"false"` where pandas has `True` and `False`). Both sort, missing keys are left out, and
    /// so is a row or column whose cells are all missing. (pandas: `df.pivot_table(values="cgpa", index="batch", columns="passed",
    /// aggfunc="mean").reset_index()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let table = ds.pivot_table("cgpa", "batch", "passed", "mean");
    /// assert_eq!(table.columns(), ["batch", "false", "true"]);
    /// assert_eq!(table.round(6).to_list("false"), [6.7, 5.45, 6.2]);
    /// assert_eq!(table.round(6).to_list("true"), [8.333333, 7.3, 8.7]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// table = ds.pivot_table(values="cgpa", index="batch", columns="passed", aggfunc="mean").reset_index()
    /// assert table.columns.tolist() == ["batch", False, True]
    /// assert table[False].round(6).tolist() == [6.7, 5.45, 6.2]
    /// assert table[True].round(6).tolist() == [8.333333, 7.3, 8.7]
    /// ```
    #[track_caller]
    pub fn pivot_table(&self, values: &str, index: &str, columns: &str, aggfunc: &str) -> Dataset {
        self.try_pivot_table(values, index, columns, aggfunc)
            .or_fatal()
    }

    /// [`Dataset::pivot_table`], or an unknown column or aggregation.
    pub fn try_pivot_table(
        &self,
        values: &str,
        index: &str,
        columns: &str,
        aggfunc: &str,
    ) -> Result<Dataset, DatasetError> {
        let value: Expr = self.agg_input(values, aggfunc)?;
        let mut cells: Vec<Expr> = Vec::new();
        let levels: Vec<(String, Expr)> = self.levels(columns)?;
        distinct_names(
            "columns",
            std::iter::once(index.to_string()).chain(levels.iter().map(|(level, _)| level.clone())),
        )?;
        let wild: bool = matches!(aggfunc, "median" | "mean") && self.wild(values)?;
        for (level, here) in &levels {
            // A cell with no rows is missing, as in pandas, not a sum or count of 0.
            let cell: Expr = agg(
                value.clone().filter(here.clone()),
                self.column(values)?.dtype(),
                aggfunc,
                wild,
            )?;
            cells.push(
                when(here.clone().any(true))
                    .then(cell)
                    .otherwise(lit(NULL))
                    .alias(level.as_str()),
            );
        }
        // A time index groups by its integers, as `groupby` does (Polars' streaming group_by
        // panics on a time key; with no level, here, it is the only key).
        let (_, back): (Vec<Expr>, Vec<Expr>) = self.time_keys(&[index])?;
        let key: Expr = if back.is_empty() {
            col(index)
        } else {
            col(index).to_physical()
        };
        let plan: LazyFrame = (self.lazy().filter(self.present(index)?))
            .group_by([key])
            .agg(cells)
            .with_columns(back)
            .sort_by_exprs([col(index)], SortMultipleOptions::default());
        // pandas' `dropna`: no row, then no column, whose cells are all missing, NaN (a mean of
        // +inf and -inf) as null. With no level at all, every row is all missing.
        let frame: DataFrame = plan.collect()?;
        let present = |c: &Column| -> Result<Vec<bool>, DatasetError> {
            Ok(match c.dtype().is_float() {
                true => c
                    .cast(&DataType::Float64)?
                    .f64()?
                    .iter()
                    .map(|v| v.is_some_and(|x| !x.is_nan()))
                    .collect(),
                false => c
                    .as_materialized_series()
                    .is_not_null()
                    .iter()
                    .map(|v| v == Some(true))
                    .collect(),
            })
        };
        let mut rows: Vec<bool> = vec![false; frame.height()];
        for (level, _) in &levels {
            for (row, here) in rows.iter_mut().zip(present(frame.column(level.as_str())?)?) {
                *row |= here;
            }
        }
        let mask: polars::prelude::BooleanChunked =
            polars::prelude::BooleanChunked::new("rows".into(), &rows);
        let frame: DataFrame = frame.filter(&mask)?;
        let mut kept: Vec<Column> = Vec::new();
        for c in frame.columns() {
            if c.name() == index || present(c)?.contains(&true) {
                kept.push(c.clone());
            }
        }
        Ok(self.reshaped(DataFrame::new(frame.height(), kept)?, |_| false))
    }

    /// Wide to long: the columns `id_vars`, then `variable` (a column's name) and `value`, one
    /// row per row and column of `value_vars` (`&[]`: every other column), column by column.
    /// The values keep the type every column fits (two integer columns stay integers, an
    /// integer and a float column give floats), and become text when numbers and text (or
    /// booleans) mix. (pandas:
    /// `df.melt(id_vars=["id"], value_vars=["age", "cgpa"])`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let long = ds.melt(&["id"], &["age", "cgpa"]);
    /// assert_eq!(long.columns(), ["id", "variable", "value"]);
    /// assert_eq!(long.shape(), (24, 3));
    /// assert_eq!([long.to_list("value")[0], long.to_list("value")[12]], [19.0, 8.1]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// long = ds.melt(id_vars=["id"], value_vars=["age", "cgpa"])
    /// assert long.columns.tolist() == ["id", "variable", "value"]
    /// assert long.shape == (24, 3)
    /// assert [long["value"][0], long["value"][12]] == [19.0, 8.1]
    /// ```
    #[track_caller]
    pub fn melt(&self, id_vars: &[&str], value_vars: &[&str]) -> Dataset {
        self.try_melt(id_vars, value_vars).or_fatal()
    }

    /// [`Dataset::melt`], or an unknown column.
    pub fn try_melt(&self, id_vars: &[&str], value_vars: &[&str]) -> Result<Dataset, DatasetError> {
        for c in id_vars {
            self.column(c)?;
        }
        // The two new columns' names: pandas refuses an id column of either.
        distinct_names(
            "id_vars",
            id_vars
                .iter()
                .map(|c| c.to_string())
                .chain(["variable".to_string(), "value".to_string()]),
        )?;
        // An id column is never a value, as in pandas, even when `value_vars` names it.
        let vars: Vec<String> = match value_vars.is_empty() {
            true => self.columns(),
            false => self.names(value_vars)?,
        };
        // A repeated name melts once, as in pandas.
        let mut vars: Vec<String> = vars
            .into_iter()
            .filter(|c| !id_vars.contains(&c.as_str()))
            .collect();
        let mut seen: PlHashSet<String> = PlHashSet::default();
        vars.retain(|v| seen.insert(v.clone()));
        if vars.is_empty() {
            // pandas: no rows, the same columns.
            let mut picked: Vec<Expr> = id_vars.iter().map(|c| col(*c)).collect();
            picked.extend([
                lit("").alias("variable"),
                lit(NULL).cast(DataType::String).alias("value"),
            ]);
            return Ok(self.reshaped(self.lazy().select(picked).limit(0).collect()?, |_| false));
        }
        // One kind (numbers, or booleans, or text): the type they all fit, as pandas keeps it.
        let dtypes: Vec<DataType> = (vars.iter())
            .map(|v| Ok(self.column(v)?.dtype().clone()))
            .collect::<Result<_, DatasetError>>()?;
        // A column of nulls only (`lit(NULL)`) fits any kind.
        let kinds: Vec<&DataType> = dtypes.iter().filter(|t| !t.is_null()).collect();
        let one_kind: bool = kinds.iter().all(|t| t.is_primitive_numeric())
            || kinds.iter().all(|t| t.is_bool())
            || kinds.iter().all(|t| t.is_string())
            || kinds.iter().all(|t| matches!(t, DataType::Duration(_)))
            // Dates, datetimes or times of one type stay so, as pandas keeps datetime64.
            || kinds.first().is_some_and(|k| k.is_temporal() && kinds.iter().all(|t| t == k));
        let columns: Vec<&Column> = vars
            .iter()
            .map(|v| self.column(v))
            .collect::<Result<_, DatasetError>>()?;
        let whole: Option<DataType> = exact_whole(&columns)?;
        let parts: Vec<LazyFrame> = (vars.iter())
            .map(|v| {
                let mut picked: Vec<Expr> = id_vars.iter().map(|c| col(*c)).collect();
                let value: Expr = match (one_kind, self.column(v)?.dtype()) {
                    (true, _) => whole.clone().map_or(col(v), |to| col(v).cast(to)),
                    // Polars casts no duration to text: the texts `as_text` prints.
                    (false, DataType::Duration(_)) => lit(crate::utils::as_text(self.column(v)?)?
                        .as_materialized_series()
                        .clone()),
                    (false, _) => col(v).cast(DataType::String),
                };
                picked.extend([lit(v.as_str()).alias("variable"), value.alias("value")]);
                Ok(self.lazy().select(picked))
            })
            .collect::<Result<_, DatasetError>>()?;
        let args: UnionArgs = UnionArgs {
            to_supertypes: true,
            ..Default::default()
        };
        Ok(self.reshaped(polars::prelude::concat(parts, args)?.collect()?, |_| false))
    }

    /// Each of `columns` (`&[]`: the text columns) as one true / false column per value,
    /// named `{column}_{value}` and put last, in value order; a missing value is false in all.
    /// (pandas: `pd.get_dummies(df, columns=["batch"])`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let wide = ds.get_dummies(&["batch"]);
    /// assert_eq!(wide.columns()[5..], ["batch_B13", "batch_B14", "batch_B15"]);
    /// assert_eq!(wide.to_list("batch_B13")[..4], [1.0, 0.0, 0.0, 1.0]);
    /// assert_eq!(ds.get_dummies(&[]).width(), 4 + 11 + 3); // name (11 values) and batch
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// wide = pd.get_dummies(ds, columns=["batch"])
    /// assert wide.columns.tolist()[5:] == ["batch_B13", "batch_B14", "batch_B15"]
    /// assert wide["batch_B13"].tolist()[:4] == [True, False, False, True]
    /// assert pd.get_dummies(ds).shape[1] == 4 + 11 + 3
    /// ```
    #[track_caller]
    pub fn get_dummies(&self, columns: &[&str]) -> Dataset {
        self.try_get_dummies(columns).or_fatal()
    }

    /// [`Dataset::get_dummies`], or an unknown column.
    pub fn try_get_dummies(&self, columns: &[&str]) -> Result<Dataset, DatasetError> {
        let encoded: Vec<String> = match columns.is_empty() {
            // pandas' default: text and categories (a `cut` column is Polars' Categorical).
            true => (self.dataframe.columns().iter())
                .filter(|c| {
                    c.dtype().is_string() || c.dtype().is_categorical() || c.dtype().is_enum()
                })
                .map(|c| c.name().to_string())
                .collect(),
            false => self.names(columns)?,
        };
        let mut names: Vec<String> = (self.columns().into_iter())
            .filter(|c| !encoded.contains(c))
            .collect();
        let mut picked: Vec<Expr> = names.iter().map(|c| col(c.as_str())).collect();
        for c in &encoded {
            for (level, hit) in self.levels(c)? {
                let hit: Expr = hit.fill_null(lit(false));
                let name: String = format!("{c}_{level}");
                picked.push(hit.alias(name.as_str()));
                names.push(name);
            }
        }
        // A level named like a column that stays, or a column named twice in `columns`.
        distinct_names("columns", names)?;
        let frame: DataFrame = match picked.is_empty() {
            // No column left, but the rows are (pandas' shape (n, 0)).
            true => DataFrame::empty_with_height(self.height()),
            false => self.lazy().select(picked).collect()?,
        };
        // Only the columns passed through keep their stats: a new column may take an encoded one's name.
        Ok(self.reshaped(frame, |c| !encoded.iter().any(|e| e == c)))
    }

    /// Every column as true where a value is missing (null, or NaN in a float column).
    /// `ds.isna().sum()` counts them. (pandas: `df.isna()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let missing = ds.isna().sum();
    /// assert_eq!(missing.columns(), ds.columns());
    /// assert_eq!(["id", "name", "age", "cgpa"].map(|c| missing.to_list(c)[0]), [0.0, 1.0, 1.0, 1.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// missing = ds.isna().sum()
    /// assert missing.index.tolist() == ds.columns.tolist()
    /// assert [missing[c] for c in ["id", "name", "age", "cgpa"]] == [0, 1, 1, 1]
    /// ```
    pub fn isna(&self) -> Dataset {
        self.try_each(&self.columns(), self.height(), |c| {
            Ok(self.present(c)?.not())
        })
        .or_fatal()
    }

    /// Every column as true where a value is there: [`Dataset::isna`] flipped. (pandas:
    /// `df.notna()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.notna().to_list("age")[5..8], [1.0, 0.0, 1.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.notna()["age"].tolist()[5:8] == [True, False, True]
    /// ```
    pub fn notna(&self) -> Dataset {
        self.try_each(&self.columns(), self.height(), |c| self.present(c))
            .or_fatal()
    }

    /// Every missing value filled with the last value above it; a column that starts missing
    /// stays missing there. (pandas: `df.ffill()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.ffill().to_list("age")[5..8], [20.0, 20.0, 23.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.ffill()["age"].tolist()[5:8] == [20, 20, 23]
    /// ```
    pub fn ffill(&self) -> Dataset {
        self.try_fill(FillNullStrategy::Forward(None)).or_fatal()
    }

    /// Every missing value filled with the next value below it. (pandas: `df.bfill()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.bfill().to_list("cgpa")[4..7], [5.8, 7.9, 7.9]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.bfill()["cgpa"].tolist()[4:7] == [5.8, 7.9, 7.9]
    /// ```
    pub fn bfill(&self) -> Dataset {
        self.try_fill(FillNullStrategy::Backward(None)).or_fatal()
    }

    /// The sum of each number and true / false column (true counts 1), missing values
    /// skipped, as one row. (pandas: `df.sum(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let total = ds.sum();
    /// assert_eq!(total.columns(), ["id", "age", "cgpa", "passed"]);
    /// assert_eq!(["id", "age", "passed"].map(|c| total.to_list(c)[0]), [66.0, 230.0, 8.0]);
    /// assert!((total.to_list("cgpa")[0] - 80.8).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// total = ds.sum(numeric_only=True)
    /// assert total.index.tolist() == ["id", "age", "cgpa", "passed"]
    /// assert [total[c] for c in ["id", "age", "passed"]] == [66, 230, 8]
    /// assert abs(total["cgpa"] - 80.8) < 1e-12
    /// ```
    pub fn sum(&self) -> Dataset {
        self.reduce("sum")
    }

    /// The mean of each number and true / false column, missing values skipped, as one row.
    /// (pandas: `df.mean(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let mean = ds.mean();
    /// assert_eq!(["id", "passed"].map(|c| mean.to_list(c)[0]), [5.5, 8.0 / 12.0]);
    /// assert!((mean.to_list("age")[0] - 230.0 / 11.0).abs() < 1e-12); // 11 ages
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// mean = ds.mean(numeric_only=True)
    /// assert [mean["id"], mean["passed"]] == [5.5, 8 / 12]
    /// assert abs(mean["age"] - 230 / 11) < 1e-12
    /// ```
    pub fn mean(&self) -> Dataset {
        self.reduce("mean")
    }

    /// The median of each number and true / false column, missing values skipped, as one
    /// row. (pandas: `df.median(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let median = ds.median();
    /// assert_eq!(["id", "age", "cgpa"].map(|c| median.to_list(c)[0]), [5.5, 21.0, 7.4]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// median = ds.median(numeric_only=True)
    /// assert [median[c] for c in ["id", "age", "cgpa"]] == [5.5, 21.0, 7.4]
    /// ```
    pub fn median(&self) -> Dataset {
        self.reduce("median")
    }

    /// The smallest value of each number and true / false column, as one row. (pandas:
    /// `df.min(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let low = ds.min();
    /// assert_eq!(["id", "age", "cgpa", "passed"].map(|c| low.to_list(c)[0]), [0.0, 19.0, 5.1, 0.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// low = ds.min(numeric_only=True)
    /// assert [low[c] for c in ["id", "age", "cgpa", "passed"]] == [0, 19, 5.1, False]
    /// ```
    pub fn min(&self) -> Dataset {
        self.reduce("min")
    }

    /// The largest value of each number and true / false column, as one row. (pandas:
    /// `df.max(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let high = ds.max();
    /// assert_eq!(["id", "age", "cgpa", "passed"].map(|c| high.to_list(c)[0]), [11.0, 24.0, 9.0, 1.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// high = ds.max(numeric_only=True)
    /// assert [high[c] for c in ["id", "age", "cgpa", "passed"]] == [11, 24, 9.0, True]
    /// ```
    pub fn max(&self) -> Dataset {
        self.reduce("max")
    }

    /// The sample standard deviation (`ddof = 1`) of each number and true / false column,
    /// missing values skipped, as one row. (pandas: `df.std(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let std = ds.std();
    /// assert!((std.to_list("age")[0] - 1.7002673586554236).abs() < 1e-12);
    /// assert!((std.to_list("cgpa")[0] - 1.2840277538773346).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// std = ds.std(numeric_only=True)
    /// assert abs(std["age"] - 1.7002673586554236) < 1e-12
    /// assert abs(std["cgpa"] - 1.2840277538773346) < 1e-12
    /// ```
    pub fn std(&self) -> Dataset {
        self.reduce("std")
    }

    /// The sample variance (`ddof = 1`) of each number and true / false column, missing
    /// values skipped, as one row. (pandas: `df.var(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!((ds.var().to_list("age")[0] - 2.890909090909091).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert abs(ds.var(numeric_only=True)["age"] - 2.890909090909091) < 1e-12
    /// ```
    pub fn var(&self) -> Dataset {
        self.reduce("var")
    }

    /// The `q` quantile (0 to 1) of each number and true / false column, interpolated
    /// linearly between two values as pandas does, missing values skipped, as one row.
    /// (pandas: `df.quantile(0.25, numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let q = ds.quantile(0.25);
    /// assert_eq!(["id", "age"].map(|c| q.to_list(c)[0]), [2.75, 19.5]);
    /// assert!((q.to_list("cgpa")[0] - 6.45).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// q = ds.select_dtypes("number").quantile(0.25)  # pandas 3 fails on the bool column
    /// assert [q["id"], q["age"]] == [2.75, 19.5]
    /// assert abs(q["cgpa"] - 6.45) < 1e-12
    /// ```
    #[track_caller]
    pub fn quantile(&self, q: f64) -> Dataset {
        self.try_quantile(q).or_fatal()
    }

    /// [`Dataset::quantile`], or `q` outside 0 to 1.
    pub fn try_quantile(&self, q: f64) -> Result<Dataset, DatasetError> {
        if !(0.0..=1.0).contains(&q) {
            return Err(DatasetError::InvalidOption {
                option: "q",
                value: q.to_string(),
                expected: "a number from 0 to 1",
            });
        }
        self.try_quantiles(q, |v| v.quantile(lit(q), QuantileMethod::Linear))
    }

    /// `polars`, its median or quantile `q`, of each numeric column as one row. Beside an
    /// infinity or past 1e300 it can be wrong, and then it is NaN or infinite: only such a
    /// column is computed again, by the code of the column stats.
    fn try_quantiles(
        &self,
        q: f64,
        polars: impl Fn(Expr) -> Expr,
    ) -> Result<Dataset, DatasetError> {
        let columns: Vec<String> = self.numeric();
        let fast: Dataset = self.try_each(&columns, 1, |c| Ok(polars(self.number(c)?)))?;
        let again: Vec<&String> = (columns.iter().zip(fast.dataframe.columns()))
            .filter(|(_, v)| {
                v.get(0)
                    .ok()
                    .and_then(|v| v.extract::<f64>())
                    .is_some_and(|v| !v.is_finite())
            })
            .map(|(name, _)| name)
            .collect();
        if again.is_empty() {
            return Ok(fast);
        }
        self.try_each(&columns, 1, |c| {
            let v: Expr = self.number(c)?;
            Ok(match again.iter().any(|name| *name == c) {
                true => crate::metadata::dataset::stats::ColumnStats::quantile_of(&v, q),
                false => polars(v),
            })
        })
    }

    /// How many values each column has (missing ones left out), as one row. (pandas:
    /// `df.count()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let count = ds.count();
    /// assert_eq!(ds.columns().iter().map(|c| count.to_list(c)[0]).collect::<Vec<f64>>(), [12.0, 11.0, 11.0, 11.0, 12.0, 12.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.count().tolist() == [12, 11, 11, 11, 12, 12]
    /// ```
    pub fn count(&self) -> Dataset {
        self.try_each(&self.columns(), 1, |c| {
            agg(self.value(c)?, &DataType::Null, "count", false)
        })
        .or_fatal()
    }

    /// How many different values each column has (missing ones left out), as one row.
    /// (pandas: `df.nunique()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let distinct = ds.nunique();
    /// assert_eq!(ds.columns().iter().map(|c| distinct.to_list(c)[0]).collect::<Vec<f64>>(), [12.0, 11.0, 6.0, 11.0, 3.0, 2.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.nunique().tolist() == [12, 11, 6, 11, 3, 2]
    /// ```
    pub fn nunique(&self) -> Dataset {
        self.try_each(&self.columns(), 1, |c| {
            agg(self.value(c)?, &DataType::Null, "nunique", false)
        })
        .or_fatal()
    }

    /// The Pearson correlation of each pair of number and true / false columns, on the rows
    /// where both have a value: a first column `column` names the rows (`column_` when a
    /// column is already called `column`, and so on), then one column per column. (pandas:
    /// `df.corr(numeric_only=True)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let corr = ds.corr();
    /// assert_eq!(corr.columns(), ["column", "id", "age", "cgpa", "passed"]);
    /// assert_eq!(corr.to_list("cgpa")[2], 1.0);
    /// assert_eq!(corr.round(6).to_list("cgpa")[3], 0.861626); // passed students have a higher cgpa
    /// assert_eq!(corr.to_list("age")[0], corr.to_list("id")[1]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// corr = ds.corr(numeric_only=True)
    /// assert corr.columns.tolist() == ["id", "age", "cgpa", "passed"]
    /// assert corr["cgpa"]["cgpa"] == 1.0
    /// assert round(corr["cgpa"]["passed"], 6) == 0.861626
    /// assert corr["age"]["id"] == corr["id"]["age"]
    /// ```
    pub fn corr(&self) -> Dataset {
        self.try_corr().or_fatal()
    }

    /// [`Dataset::corr`] that returns an error instead of panicking.
    pub fn try_corr(&self) -> Result<Dataset, DatasetError> {
        use polars_core::runtime::THREAD_POOL;
        use rayon::prelude::*;
        let names: Vec<String> = self.numeric();
        let n: usize = names.len();
        // Each column as float64, a missing or infinite value NaN: `pearson` keeps the rows
        // where both are finite. A column finite in every row is centered once for all pairs.
        let values: Vec<Vec<f64>> = THREAD_POOL.install(|| {
            (names.par_iter())
                .map(|c| {
                    let v: Column = self.column(c)?.cast(&DataType::Float64)?;
                    Ok(v.f64()?
                        .iter()
                        .map(|v| v.filter(|v| v.is_finite()).unwrap_or(f64::NAN))
                        .collect())
                })
                .collect::<Result<_, DatasetError>>()
        })?;
        let whole: Vec<Option<(Vec<f64>, bool)>> = THREAD_POOL.install(|| {
            values
                .par_iter()
                .map(|v| v.iter().all(|v| v.is_finite()).then(|| centered(v)))
                .collect()
        });
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
        let rs: Vec<f64> = THREAD_POOL.install(|| {
            (pairs.par_iter())
                .map(|&(i, j)| match (&whole[i], &whole[j]) {
                    (Some(a), Some(b)) => pearson_centered(a, b),
                    _ => {
                        let (a, b): (Vec<f64>, Vec<f64>) = (values[i].iter().zip(&values[j]))
                            .filter(|(a, b)| a.is_finite() && b.is_finite())
                            .map(|(a, b)| (*a, *b))
                            .unzip();
                        pearson_of(&a, &b)
                    }
                })
                .collect()
        });
        let r = |i: usize, j: usize| -> Result<f64, DatasetError> {
            let (i, j): (usize, usize) = (i.min(j), i.max(j));
            // Rounding can leave 1.0000000000000002.
            Ok(rs[pairs.binary_search(&(i, j)).unwrap_or(0)].clamp(-1.0, 1.0))
        };
        let mut label: String = "column".into();
        while self.columns().contains(&label) {
            label.push('_');
        }
        let mut columns: Vec<Column> = vec![Column::new(label.into(), names.as_slice())];
        for (j, name) in names.iter().enumerate() {
            let values: Vec<f64> = (0..n).map(|i| r(i, j)).collect::<Result<_, _>>()?;
            columns.push(Column::new(name.into(), values));
        }
        Ok(self.reshaped(DataFrame::new_infer_height(columns)?, |_| false))
    }

    /// The values of `column` in the order they first appear, a missing value once, as a
    /// dataset of that column. (pandas: `df["batch"].unique()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.unique("batch").height(), 3);
    /// assert_eq!(ds.unique("age").to_list("age")[..4], [19.0, 20.0, 21.0, 22.0]);
    /// assert!(ds.unique("age").to_list("age")[4].is_nan()); // the missing age
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert len(ds["batch"].unique()) == 3
    /// assert ds["age"].unique().tolist()[:4] == [19, 20, 21, 22]
    /// assert pd.isna(ds["age"].unique()[4])
    /// ```
    #[track_caller]
    pub fn unique(&self, column: &str) -> Dataset {
        self.try_unique(column).or_fatal()
    }

    /// [`Dataset::unique`], or the unknown column.
    pub fn try_unique(&self, column: &str) -> Result<Dataset, DatasetError> {
        let frame: DataFrame = self
            .lazy()
            .select([self.value(column)?.unique_stable()])
            .collect()?;
        Ok(self.reshaped(frame, |_| false))
    }

    /// The `n` rows with the largest values of `column`, largest first; ties keep their order.
    /// When fewer than `n` rows have a value, the rows with none follow, in row order, as in
    /// pandas. (pandas: `df.nlargest(3, "cgpa")`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.nlargest(3, "cgpa").to_list("id"), [3.0, 11.0, 8.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.nlargest(3, "cgpa")["id"].tolist() == [3, 11, 8]
    /// ```
    #[track_caller]
    pub fn nlargest(&self, n: usize, column: &str) -> Dataset {
        self.try_nlargest(n, column).or_fatal()
    }

    /// [`Dataset::nlargest`], or the unknown column, or a column of text or booleans (pandas' TypeError).
    pub fn try_nlargest(&self, n: usize, column: &str) -> Result<Dataset, DatasetError> {
        self.try_top(n, column, false)
    }

    /// The first `n` rows with a value in `column`, sorted by it, then the rows without one.
    fn try_top(&self, n: usize, column: &str, ascending: bool) -> Result<Dataset, DatasetError> {
        // pandas refuses text (and booleans): "10" < "2" as text is not the order meant.
        let dtype: &DataType = self.column(column)?.dtype();
        if !(dtype.is_primitive_numeric() || dtype.is_temporal()) {
            return Err(DatasetError::ColumnNotNumeric {
                column: column.into(),
                actual_dtype: dtype.to_string(),
            });
        }
        // Only the key column is sorted (the rows with a value first, then the rows without one in
        // their order, the stable order of a sort); the table is read once, for the first `n`.
        let key: DataFrame = self
            .lazy()
            .select([self.key(column)?.alias("k")])
            .collect()?;
        let order = SortOptions::default()
            .with_order_descending(!ascending)
            .with_nulls_last(true)
            .with_maintain_order(true);
        let ranked: IdxCa = key.columns()[0].as_materialized_series().arg_sort(order);
        Ok(self.subset(self.dataframe.take(&ranked.slice(0, n))?))
    }

    /// The `n` rows with the smallest values of `column`, smallest first; ties keep their
    /// order, and missing values come last as in [`Dataset::nlargest`]. (pandas:
    /// `df.nsmallest(3, "age")`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.nsmallest(3, "age").to_list("id"), [0.0, 3.0, 10.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.nsmallest(3, "age")["id"].tolist() == [0, 3, 10]
    /// ```
    #[track_caller]
    pub fn nsmallest(&self, n: usize, column: &str) -> Dataset {
        self.try_nsmallest(n, column).or_fatal()
    }

    /// [`Dataset::nsmallest`], or the unknown column, or a column of text or booleans (pandas' TypeError).
    pub fn try_nsmallest(&self, n: usize, column: &str) -> Result<Dataset, DatasetError> {
        self.try_top(n, column, true)
    }

    /// The rows at the places `rows` (a range past the end stops at the end). (pandas:
    /// `df.iloc[2:5]`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.iloc(2..5).to_list("id"), [2.0, 3.0, 4.0]);
    /// assert_eq!(ds.iloc(10..20).height(), 2);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.iloc[2:5]["id"].tolist() == [2, 3, 4]
    /// assert len(ds.iloc[10:20]) == 2
    /// ```
    pub fn iloc(&self, rows: Range<usize>) -> Dataset {
        // Past the last row is no row, as in pandas (an `as i64` past i64::MAX would count from the end).
        let start: usize = rows.start.min(self.height());
        let frame: DataFrame = self.dataframe.slice(
            start as i64,
            rows.end.min(self.height()).saturating_sub(start),
        );
        self.subset(frame)
    }

    /// The columns of one kind: `"number"` (whole numbers and floats), `"bool"` or `"str"`
    /// (text; pandas 3's name, `"string"` and `"object"` too). They keep their stats. (pandas:
    /// `df.select_dtypes("number")`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.select_dtypes("number").columns(), ["id", "age", "cgpa"]);
    /// assert_eq!(ds.select_dtypes("str").columns(), ["name", "batch"]);
    /// assert_eq!(ds.select_dtypes("bool").columns(), ["passed"]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.select_dtypes("number").columns.tolist() == ["id", "age", "cgpa"]
    /// assert ds.select_dtypes("str").columns.tolist() == ["name", "batch"]
    /// assert ds.select_dtypes("bool").columns.tolist() == ["passed"]
    /// ```
    #[track_caller]
    pub fn select_dtypes(&self, include: &str) -> Dataset {
        self.try_select_dtypes(include).or_fatal()
    }

    /// [`Dataset::select_dtypes`], or an unknown kind.
    pub fn try_select_dtypes(&self, include: &str) -> Result<Dataset, DatasetError> {
        let kind: fn(&DataType) -> bool = match include {
            "number" => DataType::is_primitive_numeric,
            "bool" => DataType::is_bool,
            "object" | "str" | "string" => DataType::is_string,
            _ => {
                return Err(DatasetError::InvalidOption {
                    option: "include",
                    value: include.into(),
                    expected: "\"number\", \"bool\" or \"str\"",
                });
            }
        };
        let picked: Vec<Column> = (self.dataframe.columns().iter())
            .filter(|c| kind(c.dtype()))
            .cloned()
            .collect();
        Ok(self.reshaped(DataFrame::new(self.height(), picked)?, |_| true))
    }

    /// New or replaced columns, each from a Polars expression that sees the columns assigned
    /// before it, as in pandas; the other columns keep their stats. (pandas:
    /// `df.assign(older=df["age"] + 1)`)
    ///
    /// ```
    /// use rusmlai::polars::prelude::{col, lit};
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let more = ds.assign(&[("older", col("age") + lit(1))]);
    /// assert_eq!(more.to_list("older")[..3], [20.0, 21.0, 22.0]);
    /// ```
    ///
    /// The features of Kaggle notebooks: text columns joined, a log, a rank, a set test, a
    /// range test, bins and a group mean on every row (pandas' `groupby(..).transform`).
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let average = RankOptions { method: RankMethod::Average, descending: false };
    /// let early: Expr = lit(Series::new("".into(), ["B13", "B14"])).implode(false);
    /// let more = ds.assign(&[
    ///     ("id_batch", concat_str([col("id").cast(DataType::String), col("batch")], "_", false)),
    ///     ("log_cgpa", col("cgpa").log1p()),
    ///     ("cgpa_rank", col("cgpa").rank(average, None)),
    ///     ("early", col("batch").is_in(early, false)),
    ///     ("twenties", col("age").is_between(lit(20), lit(29), ClosedInterval::Both)),
    ///     ("age_bin", col("age").cut(vec![20.0, 22.0], Some(["young", "mid", "old"]), false, false)),
    ///     ("batch_cgpa", col("cgpa").mean().over([col("batch")]).unwrap()),
    /// ]);
    /// assert_eq!(more.query(col("id_batch").eq(lit("0_B13"))).height(), 1);
    /// assert_eq!(more.to_list("log_cgpa")[0], 8.1_f64.ln_1p());
    /// assert_eq!(more.to_list("cgpa_rank")[..4], [8.0, 6.0, 3.0, 11.0]);
    /// assert_eq!(more.to_list("early")[..3], [1.0, 1.0, 0.0]);
    /// assert_eq!(more.to_list("twenties")[..2], [0.0, 1.0]);
    /// let _ = more.describe();
    /// assert_eq!(more.query(col("age_bin").eq(lit("young"))).height(), 5);
    /// assert!((more.to_list("batch_cgpa")[0] - 7.925).abs() < 1e-12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import numpy as np
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// more = ds.assign(older=ds["age"] + 1)
    /// assert more["older"].tolist()[:3] == [20, 21, 22]
    /// more = ds.assign(
    ///     id_batch=ds["id"].astype(str) + "_" + ds["batch"],
    ///     log_cgpa=np.log1p(ds["cgpa"]),
    ///     cgpa_rank=ds["cgpa"].rank(),
    ///     early=ds["batch"].isin(["B13", "B14"]),
    ///     twenties=ds["age"].between(20, 29),
    ///     age_bin=pd.cut(ds["age"], [-np.inf, 20, 22, np.inf], labels=["young", "mid", "old"]),
    ///     batch_cgpa=ds.groupby("batch")["cgpa"].transform("mean"),
    /// )
    /// assert (more["id_batch"] == "0_B13").sum() == 1
    /// assert more["log_cgpa"][0] == np.log1p(8.1)
    /// assert more["cgpa_rank"].tolist()[:4] == [8.0, 6.0, 3.0, 11.0]
    /// assert more["early"].tolist()[:3] == [True, True, False]
    /// assert more["twenties"].tolist()[:2] == [False, True]
    /// assert (more["age_bin"] == "young").sum() == 5
    /// assert abs(more["batch_cgpa"][0] - 7.925) < 1e-12
    /// ```
    #[track_caller]
    pub fn assign(&self, columns: &[(&str, Expr)]) -> Dataset {
        self.try_assign(columns).or_fatal()
    }

    /// [`Dataset::assign`], or why Polars could not run an expression.
    pub fn try_assign(&self, columns: &[(&str, Expr)]) -> Result<Dataset, DatasetError> {
        // One after another, as pandas assigns: each expression sees the columns before it.
        let plan: LazyFrame = (columns.iter()).fold(self.lazy(), |plan, (name, e)| {
            plan.with_columns([e.clone().alias(*name)])
        });
        let frame: DataFrame = plan.collect()?;
        Ok(self.reshaped(frame, |c| !columns.iter().any(|(name, _)| *name == c)))
    }

    /// The values of `column` changed, old to new, all at once (a new value is not replaced
    /// again). (pandas: `df.replace({"batch": {"B13": "first"}})`)
    ///
    /// ```
    /// use rusmlai::polars::prelude::{col, lit};
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let named = ds.replace("batch", &[("B13".into(), "first".into()), ("first".into(), "x".into())]);
    /// assert_eq!(named.query(col("batch").eq(lit("first"))).height(), 4);
    /// assert_eq!(ds.replace("age", &[(19.into(), 18.into())]).to_list("age")[0], 18.0);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// named = ds.replace({"batch": {"B13": "first", "first": "x"}})
    /// assert (named["batch"] == "first").sum() == 4
    /// assert ds.replace({"age": {19: 18}})["age"][0] == 18
    /// ```
    #[track_caller]
    pub fn replace(&self, column: &str, pairs: &[(Value, Value)]) -> Dataset {
        self.try_replace(column, pairs).or_fatal()
    }

    /// [`Dataset::replace`], or the unknown column, or values Polars can't compare with it.
    pub fn try_replace(
        &self,
        column: &str,
        pairs: &[(Value, Value)],
    ) -> Result<Dataset, DatasetError> {
        let missing: Expr = self.present(column)?.not();
        let dtype: DataType = self.column(column)?.dtype().clone();
        // Built inside out, so the first pair that matches wins and every test reads the old value.
        // NaN stands for every missing value, null too, as in pandas. In the column's type:
        // 0.1 finds the float32 0.1, as numpy 2 compares.
        let numeric: bool = dtype.is_primitive_numeric() || dtype.is_bool();
        let text: bool = dtype.is_string() || dtype.is_categorical() || dtype.is_enum();
        let hit = |old: &Value| match old {
            Value::Float(v) if v.is_nan() => missing.clone(),
            // A text against numbers (or a number against text) is equal to nothing, as in
            // pandas; Polars would refuse the comparison.
            Value::Text(_) if numeric => lit(false),
            // True / false against numbers (and numbers against true / false) are equal to
            // nothing, as in pandas; Polars would read true as 1.
            Value::Bool(_) if dtype.is_primitive_numeric() => lit(false),
            Value::Int(_) | Value::Float(_) if dtype.is_bool() => lit(false),
            Value::Int(_) | Value::Float(_) | Value::Bool(_) if text => lit(false),
            // A whole float against whole numbers compares as one: in float64, 2^53 found
            // 2^53 + 1 too.
            Value::Float(v)
                if dtype.is_integer()
                    && v.fract() == 0.0
                    && Series::new(PlSmallStr::EMPTY, [*v])
                        .strict_cast(&dtype)
                        .is_ok() =>
            {
                col(column).eq(lit(*v).cast(dtype.clone()))
            }
            // A whole float past the integer type (2^63 against i64::MAX) is equal to none of
            // them; in float64 it would round onto the largest.
            Value::Float(v) if dtype.is_integer() && v.is_finite() && v.fract() == 0.0 => {
                lit(false)
            }
            _ => col(column).eq(old.lit_for(&dtype)),
        };
        // Only the pairs that find a row: one that finds none (-1 → 0.5) changes no value, so
        // it must not turn the column to float either (2^53 + 1 would become 2^53).
        let found: Vec<Expr> = (pairs.iter().enumerate())
            .map(|(i, (old, _))| hit(old).any(true).alias(format!("{i}")))
            .collect();
        let found: DataFrame = self.lazy().select(found).collect()?;
        let used: Vec<&(Value, Value)> = (pairs.iter().zip(found.columns()))
            .filter(|(_, any)| any.bool().is_ok_and(|b| b.get(0) == Some(true)))
            .map(|(pair, _)| pair)
            .collect();
        if used.is_empty() {
            return Ok(self.reshaped(self.dataframe.clone(), |_| true));
        }
        let mut changed: Expr = col(column);
        for (old, new) in used.into_iter().rev() {
            changed = when(hit(old)).then(new.lit_for(&dtype)).otherwise(changed);
        }
        self.try_assign(&[(column, changed)])
    }

    /// Every number column held between `lower` and `upper` (`f64::NEG_INFINITY` or
    /// `f64::INFINITY` for no bound); a missing value stays missing. A column keeps its type,
    /// as in pandas, unless a whole-number column has a value moved to a bound it can't hold
    /// (like 1.5): then it becomes float. (pandas:
    /// `df.select_dtypes("number").clip(6, 8.5)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let held = ds.clip(6.0, 8.5);
    /// assert_eq!(held.to_list("cgpa")[..5], [8.1, 7.4, 6.2, 8.5, 6.0]);
    /// assert_eq!(ds.clip(20.0, f64::INFINITY).to_list("age")[..3], [20.0, 20.0, 21.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// held = ds.select_dtypes("number").clip(6, 8.5)
    /// assert held["cgpa"].tolist()[:5] == [8.1, 7.4, 6.2, 8.5, 6.0]
    /// assert ds["age"].clip(lower=20).tolist()[:3] == [20, 20, 21]
    /// ```
    #[track_caller]
    pub fn clip(&self, lower: f64, upper: f64) -> Dataset {
        // pandas swaps bounds given the wrong way round, and a NaN bound is no bound.
        let lower: f64 = if lower.is_nan() {
            f64::NEG_INFINITY
        } else {
            lower
        };
        let upper: f64 = if upper.is_nan() { f64::INFINITY } else { upper };
        let (lower, upper): (f64, f64) = if lower > upper {
            (upper, lower)
        } else {
            (lower, upper)
        };
        let names: Vec<String> = self.numbers();
        let dtype = |c: &str| -> DataType {
            self.column(c)
                .map_or(DataType::Float64, |c| c.dtype().clone())
        };
        // A bound in the column's own type; `None` when the type can't hold it (1.5, or -1 for
        // unsigned), so comparing with a bound the type holds stays exact past 2^53.
        let own = |c: &str, b: f64| -> Option<Expr> {
            let dtype: DataType = dtype(c);
            // Past float32's range, float64 (1e50 is its inf); cast, or Polars narrows a plain
            // literal to the column's type.
            if dtype == DataType::Float32 && (b as f32).is_infinite() && b.is_finite() {
                return Some(lit(b).cast(DataType::Float64));
            }
            let back: Option<f64> = match dtype.is_float() {
                true => Some(b),
                false => Series::new(PlSmallStr::EMPTY, [b])
                    .cast(&dtype)
                    .ok()?
                    .cast(&DataType::Float64)
                    .ok()?
                    .f64()
                    .ok()?
                    .get(0),
            };
            (back == Some(b)).then(|| lit(b).cast(dtype))
        };
        let bound = |c: &str, b: f64| own(c, b).unwrap_or_else(|| lit(b));
        let tests = |c: &str| -> (Expr, Expr) {
            let over: Expr = col(c).gt(bound(c, upper));
            // Polars orders NaN above every number, so `NaN > upper` holds: keep NaN as NaN.
            let over: Expr = if dtype(c).is_float() {
                over.and(col(c).is_not_nan())
            } else {
                over
            };
            (col(c).lt(bound(c, lower)), over)
        };
        let flags: Vec<Expr> = (names.iter().enumerate())
            .flat_map(|(i, c)| {
                let (under, over) = tests(c);
                [
                    under.any(true).alias(format!("{i}<")),
                    over.any(true).alias(format!("{i}>")),
                ]
            })
            .collect();
        let past: DataFrame = self.lazy().select(flags).collect().or_fatal();
        let crossed = |name: String| {
            past.column(&name)
                .ok()
                .and_then(|c| c.bool().ok()?.get(0))
                .unwrap_or(false)
        };
        let columns: Vec<(&str, Expr)> = (names.iter().enumerate())
            .map(|(i, c)| {
                let (below, above): (bool, bool) =
                    (crossed(format!("{i}<")), crossed(format!("{i}>")));
                // An integer column keeps its type, as in pandas, unless a value moves to a bound it can't hold.
                let float: bool =
                    (below && own(c, lower).is_none()) || (above && own(c, upper).is_none());
                let (under, over) = tests(c);
                let mut e: Expr = if float {
                    col(c).cast(DataType::Float64)
                } else {
                    col(c)
                };
                if below {
                    e = when(under).then(bound(c, lower)).otherwise(e);
                }
                if above {
                    e = when(over).then(bound(c, upper)).otherwise(e);
                }
                (c.as_str(), e)
            })
            .collect();
        self.try_assign(&columns).or_fatal()
    }

    /// Every float column rounded to `decimals` places, half to even, as numpy does. A negative
    /// `decimals` rounds to tens (-1), hundreds (-2) and so on, integer columns too, as pandas
    /// does; integers round exactly (numpy goes through floats, which lose digits past 2^53),
    /// and one that no longer fits its type becomes missing. (pandas: `df.round(1)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.round(0).to_list("cgpa")[..5], [8.0, 7.0, 6.0, 9.0, 6.0]);
    /// assert_eq!(ds.round(0).to_list("age")[..3], [19.0, 20.0, 21.0]); // whole numbers stay
    /// assert_eq!(ds.round(-1).to_list("age")[..3], [20.0, 20.0, 20.0]); // 19, 20, 21 to tens
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.round(0)["cgpa"].tolist()[:5] == [8.0, 7.0, 6.0, 9.0, 6.0]
    /// assert ds.round(0)["age"].tolist()[:3] == [19, 20, 21]
    /// assert ds.round(-1)["age"].tolist()[:3] == [20, 20, 20]
    /// ```
    pub fn round(&self, decimals: i32) -> Dataset {
        self.try_round(decimals).or_fatal()
    }

    fn try_round(&self, decimals: i32) -> Result<Dataset, DatasetError> {
        // numpy's: x · 10^d, rounded, / 10^d; for d < 0, x / 10^-d, rounded, · 10^-d.
        let scale: f64 = 10f64.powi(decimals.saturating_abs());
        let float = |v: f64| match decimals >= 0 {
            true => (v * scale).round_ties_even() / scale,
            false => (v / scale).round_ties_even() * scale,
        };
        // Half to even in whole numbers; past 10^38 every i64 and u64 rounds to 0.
        let step: Option<i128> = 10i128.checked_pow(decimals.unsigned_abs());
        let whole = |v: i128| -> i128 {
            let Some(s) = step else { return 0 };
            let (q, r) = (v.div_euclid(s), v.rem_euclid(s));
            // r against s - r, not 2r against s: 2r overflows i128 at s = 10^38.
            (q + i128::from(r > s - r || (r == s - r && q % 2 != 0))) * s
        };
        // numpy rounds a float32 in float32: 2.675f32 · 100 is 267.5 there, 267.49999... in f64.
        let scale32: f32 = 10f32.powi(decimals.saturating_abs());
        let float32 = |v: f32| match decimals >= 0 {
            true => (v * scale32).round_ties_even() / scale32,
            false => (v / scale32).round_ties_even() * scale32,
        };
        let changed = |c: &Column| c.dtype().is_float() || (decimals < 0 && c.dtype().is_integer());
        let round = |c: &Column| -> Result<Column, DatasetError> {
            let rounded: Column = match c.dtype() {
                DataType::Float32 => c.f32()?.apply_values(float32).into_column(),
                t if t.is_float() => c
                    .cast(&DataType::Float64)?
                    .f64()?
                    .apply_values(float)
                    .into_column(),
                _ if !changed(c) => return Ok(c.clone()),
                DataType::UInt64 => c
                    .u64()?
                    .apply(|v| v.and_then(|v| u64::try_from(whole(v.into())).ok()))
                    .into_column(),
                // ponytail: a result past the column's type is missing (numpy wraps it).
                _ => c
                    .cast(&DataType::Int64)?
                    .i64()?
                    .apply(|v| v.and_then(|v| i64::try_from(whole(v.into())).ok()))
                    .into_column(),
            };
            Ok(if rounded.dtype() == c.dtype() {
                rounded
            } else {
                rounded.cast(c.dtype())?
            })
        };
        // One column per task: each is rounded on its own, so the values are the same.
        let columns: Vec<Column> = polars_core::runtime::THREAD_POOL.install(|| {
            use rayon::prelude::*;
            self.dataframe
                .columns()
                .par_iter()
                .map(round)
                .collect::<Result<_, _>>()
        })?;
        let floats: Vec<&str> = (self.dataframe.columns().iter())
            .filter(|c| changed(c))
            .map(|c| c.name().as_str())
            .collect();
        Ok(self.reshaped(DataFrame::new(self.height(), columns)?, |c| {
            !floats.contains(&c)
        }))
    }

    /// `periods` within ± the rows: a shift past them is all missing either way, and Polars
    /// overflows on `i64::MIN` (`abs`).
    fn within(&self, periods: i64) -> i64 {
        let rows: i64 = self.height() as i64;
        periods.clamp(-rows, rows)
    }

    /// Every column moved down `periods` rows (up when negative), missing values coming in.
    /// (pandas: `df.shift(1)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let before = ds.shift(1).to_list("id");
    /// assert!(before[0].is_nan());
    /// assert_eq!(before[1..3], [0.0, 1.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// before = ds.shift(1)["id"].tolist()
    /// assert pd.isna(before[0])
    /// assert before[1:3] == [0, 1]
    /// ```
    pub fn shift(&self, periods: i64) -> Dataset {
        let periods: i64 = self.within(periods);
        self.try_each(&self.columns(), self.height(), |c| {
            Ok(col(c).shift(lit(periods)))
        })
        .or_fatal()
    }

    /// Each value of every number column minus the one `periods` rows above it, as floats;
    /// the other columns are left out. Integers subtract as integers first, so 2^53 + 1 minus
    /// 2^53 is 1; every integer column gives the true step (5 then 3 in `uint8`: −2), where
    /// pandas wraps a step past the column's type (254). (pandas: `df.select_dtypes("number").diff()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let steps = ds.diff(1);
    /// assert_eq!(steps.columns(), ["id", "age", "cgpa"]);
    /// assert_eq!(steps.to_list("age")[1..4], [1.0, 1.0, -2.0]);
    /// assert!(steps.to_list("cgpa")[5].is_nan() && steps.to_list("cgpa")[6].is_nan());
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// steps = ds.select_dtypes("number").diff()
    /// assert steps.columns.tolist() == ["id", "age", "cgpa"]
    /// assert steps["age"].tolist()[1:4] == [1, 1, -2]
    /// assert pd.isna(steps["cgpa"][5]) and pd.isna(steps["cgpa"][6])
    /// ```
    pub fn diff(&self, periods: i64) -> Dataset {
        let periods: i64 = self.within(periods);
        let step = |c: &str| {
            // Integers subtract in i128, then turn into floats: as floats, 2^53 and 2^53 + 1
            // are one value, and as i64 a UInt64 past i64::MAX is lost.
            if self.column(c)?.dtype().is_integer() {
                let exact = move |c: Column| {
                    // No nulls and one chunk (the usual column): subtract in place, no copies.
                    let n: usize = c.len();
                    let direct = |at: &dyn Fn(usize) -> i128| -> Float64Chunked {
                        (0..n)
                            .map(|i| {
                                let j: i64 = i as i64 - periods;
                                (0..n as i64)
                                    .contains(&j)
                                    .then(|| (at(i) - at(j as usize)) as f64)
                            })
                            .collect()
                    };
                    let whole: Column = if c.dtype() == &DataType::UInt64 {
                        c.clone()
                    } else {
                        c.cast(&DataType::Int64)?
                    };
                    let fast: Option<Float64Chunked> = match whole.dtype() {
                        DataType::UInt64 => whole
                            .u64()?
                            .cont_slice()
                            .ok()
                            .map(|s| direct(&|i| i128::from(s[i]))),
                        _ => whole
                            .i64()?
                            .cont_slice()
                            .ok()
                            .map(|s| direct(&|i| i128::from(s[i]))),
                    };
                    if let Some(steps) = fast {
                        return Ok(steps.with_name(c.name().clone()).into_column());
                    }
                    let wide = |c: &Column| -> PolarsResult<Vec<Option<i128>>> {
                        Ok(match c.dtype() {
                            DataType::UInt64 => {
                                c.u64()?.iter().map(|v| v.map(i128::from)).collect()
                            }
                            _ => c
                                .cast(&DataType::Int64)?
                                .i64()?
                                .iter()
                                .map(|v| v.map(i128::from))
                                .collect(),
                        })
                    };
                    let (now, before) = (wide(&c)?, wide(&c.shift(periods))?);
                    let steps: Float64Chunked = now
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| Some((a.as_ref()? - b.as_ref()?) as f64))
                        .collect();
                    Ok(steps.with_name(c.name().clone()).into_column())
                };
                return Ok(col(c).map(exact, |_, f| {
                    Ok(Field::new(f.name().clone(), DataType::Float64))
                }));
            }
            let v: Expr = self.value(c)?.cast(DataType::Float64);
            Ok(v.clone() - v.shift(lit(periods)))
        };
        self.try_each(&self.numbers(), self.height(), step)
            .or_fatal()
    }

    /// The rank of each value of every number column within its column, as floats, smallest
    /// first (`ascending`) from 1; the other columns are left out and a missing value stays
    /// missing. Ties take `method`: `"average"` (their mean rank), `"min"`, `"max"`, `"first"`
    /// (in row order) or `"dense"` (no gaps). `pct` divides by the values present (by the
    /// greatest rank for `"dense"`). The step before averaging the predictions of several
    /// models whose scores are on different scales. (pandas:
    /// `df.select_dtypes("number").rank(method, ascending=, pct=)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// // ages 19, 20, 21, 19, 22, 20, missing, 23
    /// assert_eq!(ds.rank("average", true, false).to_list("age")[..6], [2.0, 4.5, 6.5, 2.0, 8.5, 4.5]);
    /// assert_eq!(ds.rank("first", true, false).to_list("age")[..6], [1.0, 4.0, 6.0, 2.0, 8.0, 5.0]);
    /// assert_eq!(ds.rank("dense", true, false).to_list("age")[..6], [1.0, 2.0, 3.0, 1.0, 4.0, 2.0]);
    /// assert_eq!(ds.rank("average", false, false).to_list("age")[..2], [10.0, 7.5]);
    /// assert_eq!(ds.rank("average", true, true).to_list("age")[0], 2.0 / 11.0);
    /// assert!(ds.rank("min", true, false).to_list("age")[6].is_nan());
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").select_dtypes("number")
    /// assert ds.rank()["age"].tolist()[:6] == [2.0, 4.5, 6.5, 2.0, 8.5, 4.5]
    /// assert ds.rank(method="first")["age"].tolist()[:6] == [1.0, 4.0, 6.0, 2.0, 8.0, 5.0]
    /// assert ds.rank(method="dense")["age"].tolist()[:6] == [1.0, 2.0, 3.0, 1.0, 4.0, 2.0]
    /// assert ds.rank(ascending=False)["age"].tolist()[:2] == [10.0, 7.5]
    /// assert ds.rank(pct=True)["age"][0] == 2 / 11
    /// assert pd.isna(ds.rank(method="min")["age"][6])
    /// ```
    #[track_caller]
    pub fn rank(&self, method: &str, ascending: bool, pct: bool) -> Dataset {
        self.try_rank(method, ascending, pct).or_fatal()
    }

    /// [`Dataset::rank`], or [`DatasetError::InvalidOption`] for another `method`.
    pub fn try_rank(
        &self,
        method: &str,
        ascending: bool,
        pct: bool,
    ) -> Result<Dataset, DatasetError> {
        let method: RankMethod = match method {
            "average" => RankMethod::Average,
            "min" => RankMethod::Min,
            "max" => RankMethod::Max,
            "first" => RankMethod::Ordinal,
            "dense" => RankMethod::Dense,
            _ => {
                return Err(DatasetError::InvalidOption {
                    option: "method",
                    value: method.into(),
                    expected: "\"average\", \"min\", \"max\", \"first\" or \"dense\"",
                });
            }
        };
        let options: RankOptions = RankOptions {
            method,
            descending: !ascending,
        };
        let dense: bool = matches!(method, RankMethod::Dense);
        self.try_each(&self.numbers(), self.height(), |c| {
            let rank: Expr = self.key(c)?.rank(options, None).cast(DataType::Float64);
            Ok(match (pct, dense) {
                (false, _) => rank,
                (true, true) => rank.clone() / rank.max(),
                // `value` made every NaN null, so `count` counts the values present.
                (true, false) => rank / self.value(c)?.count().cast(DataType::Float64),
            })
        })
    }
}

#[cfg(test)]
mod tests {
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
    fn std_and_var_are_float64_as_their_expressions_give() {
        // `try_moments` types a std or var as float64 without asking Polars: what the
        // expressions give for every number type and true / false.
        let ds: Dataset = Dataset::new(
            polars::df!(
                "i8" => [1i8, 2], "i16" => [1i16, 2], "i32" => [1i32, 2], "i64" => [1i64, 2],
                "u8" => [1u8, 2], "u16" => [1u16, 2], "u32" => [1u32, 2], "u64" => [1u64, 2],
                "f32" => [1f32, 2.0], "f64" => [1f64, 2.0], "b" => [true, false]
            )
            .unwrap(),
            "",
        );
        for func in ["std", "var"] {
            let exprs: Vec<Expr> = (ds.numeric().iter())
                .map(|c| {
                    agg(
                        ds.agg_input(c, func).unwrap(),
                        ds.column(c).unwrap().dtype(),
                        func,
                        false,
                    )
                    .unwrap()
                    .alias(c)
                })
                .collect();
            let schema = ds.lazy().select(exprs).collect_schema().unwrap();
            assert!(
                schema.iter().all(|(_, t)| *t == DataType::Float64),
                "{func}: {schema:?}"
            );
            let out: Dataset = ds.try_moments(func).unwrap();
            assert!(
                out.dataframe
                    .columns()
                    .iter()
                    .all(|c| c.dtype() == &DataType::Float64)
            );
        }
    }

    #[test]
    fn mean_std_and_var_from_the_cache_are_the_bits_of_the_values() {
        use crate::metadata::dataset::stats::{ColumnStats, present_values};
        let frame: DataFrame = df!(
            "f" => [Some(1.5), None, Some(f64::NAN), Some(7e14), Some(2.25)],
            "i" => [Some(3i64), Some(-8), None, Some(41), Some(5)],
            "wide" => [7e14, 7e14 + 1.0, 7e14, 7e14 + 3.0, 7e14],
            "near" => [1e307, 1e307, -3e306, 1e307, 2e307],
            "over" => [1e308, 1e308, 1e308, 1e308, 1e308],
            "tiny" => [0.0, 5e-324, 1e-320, 0.0, 5e-324],
            "b" => [true, false, true, true, false],
            "t" => ["a", "b", "c", "d", "e"]
        )
        .unwrap();
        // The code before the cache was read: a copy of each column's values.
        let want = |func: &str, ds: &Dataset, c: &str| -> Option<f64> {
            let values: Vec<f64> = present_values(ds.column(c).unwrap()).unwrap();
            let (v, least) = match func {
                "mean" => (ColumnStats::mean_of_values(&values), 1),
                "std" => (ColumnStats::spreads(&values)[0], 2),
                _ => (ColumnStats::spreads(&values)[1], 2),
            };
            (values.len() >= least).then_some(v)
        };
        let cached: Dataset = Dataset::new(frame.clone(), "");
        let free: Dataset = stats_free(frame);
        for func in ["mean", "std", "var"] {
            let (a, b): (Dataset, Dataset) = (cached.reduce(func), free.reduce(func));
            assert_eq!(a.columns(), ["f", "i", "wide", "near", "over", "tiny", "b"]);
            for c in a.columns() {
                let bits = |ds: &Dataset| {
                    ds.to_list(&c)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<u64>>()
                };
                let expected: Vec<u64> =
                    vec![want(func, &cached, &c).unwrap_or(f64::NAN).to_bits()];
                assert_eq!(bits(&a), expected, "{func} of {c}, cached");
                assert_eq!(bits(&b), expected, "{func} of {c}, no stats");
            }
        }
        // Nothing is stored: a column's stats stay all or nothing.
        assert!(
            free.metadata
                .dataset_cache
                .columns
                .values()
                .all(|info| info.stats.get().is_none())
        );
    }

    #[test]
    fn corr_names_its_label_column_apart_from_the_data() {
        // pandas: pd.DataFrame({"column": [1, 2], "y": [3, 5]}).corr() is a 2 × 2 of ones.
        let ds: Dataset = Dataset::new(df!("column" => [1.0, 2.0], "y" => [3.0, 5.0]).unwrap(), "");
        let corr: Dataset = ds.try_corr().unwrap();
        assert_eq!(corr.columns(), ["column_", "column", "y"]);
        assert_eq!(corr.to_list("y"), [1.0, 1.0]);
    }

    #[test]
    fn missing_keys_match_whether_null_or_nan() {
        // pandas: each side's NaN and None key match both of the other side's, 4 rows.
        let left: Dataset = Dataset::new(
            df!("k" => [Some(f64::NAN), None], "a" => [1.0, 2.0]).unwrap(),
            "",
        );
        let right: Dataset = Dataset::new(
            df!("k" => [None, Some(f64::NAN)], "b" => [3.0, 4.0]).unwrap(),
            "",
        );
        let both: Dataset = left.merge(&right, &["k"], "inner");
        assert_eq!(
            (both.to_list("a"), both.to_list("b")),
            (vec![1.0, 1.0, 2.0, 2.0], vec![3.0, 4.0, 3.0, 4.0])
        );
        let one: Dataset = left.iloc(0..1).merge(&right.iloc(0..1), &["k"], "left");
        assert_eq!(one.to_list("b"), [3.0]);
    }

    #[test]
    fn integer_steps_keep_their_precision() {
        // pandas: pd.Series([2**53, 2**53 + 1]).diff(1) is [nan, 1.0], .diff(-1) [-1.0, nan].
        let n: i64 = 1 << 53;
        let ds: Dataset = Dataset::new(df!("x" => [n, n + 1], "u" => [5u8, 3]).unwrap(), "");
        assert_eq!(ds.diff(1).to_list("x")[1], 1.0);
        assert_eq!(ds.diff(-1).to_list("x")[0], -1.0);
        assert_eq!(ds.diff(1).to_list("u")[1], -2.0);
        // pandas on uint64: [2^64 - 2, 2^64 - 1] and [2^63 - 1, 2^63 + 1] step 1.0 and 2.0.
        let top: u64 = 1 << 63;
        let ds: Dataset = Dataset::new(
            df!("a" => [u64::MAX - 1, u64::MAX], "b" => [top - 1, top + 1]).unwrap(),
            "",
        );
        let (a, b): (Vec<f64>, Vec<f64>) = (ds.diff(1).to_list("a"), ds.diff(1).to_list("b"));
        assert!(a[0].is_nan() && a[1] == 1.0 && b[1] == 2.0, "{a:?} {b:?}");
        // The true step of i64::MIN to i64::MAX, where pandas wraps to -1.
        let ds: Dataset = Dataset::new(df!("x" => [i64::MIN, i64::MAX]).unwrap(), "");
        assert_eq!(ds.diff(1).to_list("x")[1], u64::MAX as f64);
    }

    #[test]
    fn each_assignment_sees_the_ones_before_it() {
        // pandas: df.assign(x=lambda d: d.x + 1, y=lambda d: d.x * 10) gives y = [20, 30];
        // df.assign(z=lambda d: d.x + 1, w=lambda d: d.z * 2) gives w = [4, 6].
        let ds: Dataset = Dataset::new(df!("x" => [1i64, 2]).unwrap(), "");
        let x = || crate::utils::col("x");
        let more: Dataset = ds.assign(&[("x", x() + lit(1)), ("y", x() * lit(10))]);
        assert_eq!(
            (more.to_list("x"), more.to_list("y")),
            (vec![2.0, 3.0], vec![20.0, 30.0])
        );
        let fresh: Dataset =
            ds.assign(&[("z", x() + lit(1)), ("w", crate::utils::col("z") * lit(2))]);
        assert_eq!(fresh.to_list("w"), [4.0, 6.0]);
    }

    #[test]
    fn a_group_mean_is_the_guarded_one() {
        // The mean in one pass, or the guarded one where a sum may overflow (4e307 five times).
        let ds: Dataset = Dataset::new(
            df!(
                "g" => ["a", "a", "a", "b", "b"],
                "f" => [Some(1.5), None, Some(f64::NAN), Some(7e14), Some(2.25)],
                "s" => [0.1f32, 0.7, 2.5, 1e30, 3.0],
                "i" => [Some(3i64), Some(-8), None, None, None],
                "b" => [true, false, true, true, false],
                "huge" => [1e308, 1e308, 1e308, -1e308, 1e308],
                "wide" => [3e38f32, 3e38, 3e38, -3e38, 3e38],
                "whole" => [i64::MAX, i64::MAX - 1, i64::MAX, i64::MIN, i64::MAX],
                "inf" => [f64::INFINITY, 1.0, 2.0, f64::INFINITY, f64::NEG_INFINITY]
            )
            .unwrap(),
            "",
        );
        assert!(ds.wild("huge").unwrap() && ds.wild("inf").unwrap() && !ds.wild("f").unwrap());
        // Sums that pass float32's or int64's end: group a is its value, group b half way.
        for (c, a) in [("wide", f64::from(3e38f32)), ("whole", i64::MAX as f64)] {
            let got: Vec<f64> = ds.groupby(&["g"], &[(c, "mean")]).to_list(c);
            assert!(
                (got[0] - a).abs() <= a * 1e-15 && got[1].abs() <= 1.0,
                "{c}: {got:?}"
            );
        }
        for c in ["f", "s", "i", "b", "huge", "inf", "wide", "whole"] {
            let guarded: Expr = agg(
                ds.agg_input(c, "mean").unwrap(),
                ds.column(c).unwrap().dtype(),
                "mean",
                true,
            )
            .unwrap()
            .alias(c);
            let want: DataFrame = ds
                .lazy()
                .group_by([crate::utils::col("g")])
                .agg([guarded])
                .sort(["g"], Default::default())
                .collect()
                .unwrap();
            let got: Dataset = ds.groupby(&["g"], &[(c, "mean")]);
            assert_eq!(
                got.dataframe().column(c).unwrap().dtype(),
                want.column(c).unwrap().dtype(),
                "{c}"
            );
            let bits =
                |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<u64>>();
            let want: Vec<f64> = Dataset::new(want, "").to_list(c);
            assert_eq!(bits(got.to_list(c)), bits(want.clone()), "{c}");
            let pivot: Dataset = ds
                .assign(&[("k", lit("x"))])
                .pivot_table(c, "g", "k", "mean");
            assert_eq!(
                bits(pivot.to_list("x")),
                bits(want.into_iter().filter(|v| !v.is_nan()).collect()),
                "{c}, pivot"
            );
        }
    }

    #[test]
    fn a_pivot_leaves_out_rows_and_columns_with_no_value() {
        // pandas: pivot_table("v", "i", "k", "mean").reset_index() is i = [A], x = [1.0];
        // with "sum", a group of only nulls is 0: i = [A, B], x = [1, nan], y = [nan, 0], z = [0, nan].
        let ds: Dataset = Dataset::new(
            df!("i" => ["A", "B", "A"], "k" => ["x", "y", "z"], "v" => [Some(1.0), None, None])
                .unwrap(),
            "",
        );
        let mean: Dataset = ds.pivot_table("v", "i", "k", "mean");
        assert_eq!(
            (mean.columns(), mean.to_list("x")),
            (vec!["i".to_string(), "x".into()], vec![1.0])
        );
        let sum: Dataset = ds.pivot_table("v", "i", "k", "sum");
        assert_eq!(sum.columns(), ["i", "x", "y", "z"]);
        let z: Vec<f64> = sum.to_list("z");
        assert_eq!((sum.to_list("y")[1], z[0]), (0.0, 0.0));
        assert!(sum.to_list("x")[1].is_nan() && z[1].is_nan());
        // pandas: a column key that is always missing leaves no row and the field i alone.
        let ds: Dataset = Dataset::new(
            df!("i" => ["A", "B"], "j" => [None::<&str>, None], "v" => [1.0, 2.0]).unwrap(),
            "",
        );
        let none: Dataset = ds.pivot_table("v", "i", "j", "mean");
        assert_eq!((none.columns(), none.height()), (vec!["i".to_string()], 0));
    }

    #[test]
    fn corr_does_not_change_with_the_scale() {
        // numpy: corrcoef([-1, 0, 1], [0, -1, 1]) is 0.5 at every scale, and -0.5 with b negated.
        for scale in [1.0, 1e100, 1e-100, 1e200, 1e-200] {
            let (a, b): (Vec<f64>, Vec<f64>) = (vec![-scale, 0.0, scale], vec![0.0, -scale, scale]);
            let corr: Dataset = Dataset::new(df!("a" => &a, "b" => &b).unwrap(), "").corr();
            let r: Vec<f64> = corr.to_list("b");
            assert!(
                (r[0] - 0.5).abs() < 1e-15 && r[1] == 1.0 && corr.to_list("a")[0] == 1.0,
                "{scale:e}: {r:?}"
            );
            let minus: Vec<f64> = b.iter().map(|v| -v).collect();
            let corr: Dataset = Dataset::new(df!("a" => &a, "b" => &minus).unwrap(), "").corr();
            assert!((corr.to_list("b")[0] + 0.5).abs() < 1e-15, "{scale:e}");
        }
    }

    #[test]
    fn top_rows_put_missing_values_last() {
        // pandas: pd.DataFrame({"x": [2.0, None, 1.0, np.nan]}).nlargest(4, "x").index == [0, 2, 1, 3]
        let ds: Dataset = Dataset::new(
            df!("id" => [0, 1, 2, 3], "x" => [Some(2.0), None, Some(1.0), Some(f64::NAN)]).unwrap(),
            "",
        );
        assert_eq!(ds.nlargest(4, "x").to_list("id"), [0.0, 2.0, 1.0, 3.0]);
        assert_eq!(ds.nsmallest(3, "x").to_list("id"), [2.0, 0.0, 1.0]);
        assert_eq!(ds.nlargest(2, "x").to_list("id"), [0.0, 2.0]);
        assert_eq!(ds.nlargest(0, "x").height(), 0);
    }

    /// A NaN, a null and a true / false column, which students.csv does not have.
    fn messy() -> Dataset {
        Dataset::new(
            df!(
                "x" => [Some(1.0), Some(f64::NAN), None, Some(4.0), Some(2.5)],
                "b" => [true, false, true, true, false],
                "k" => [Some("a"), Some("b"), None, Some("a"), Some("b")],
            )
            .unwrap(),
            "",
        )
    }

    #[test]
    fn nan_is_missing_everywhere_like_pandas() {
        let ds: Dataset = messy();
        // pandas: x.sum() 7.5, x.mean() 2.5, x.count() 3, x.nunique() 3, b.sum() 3
        assert_eq!(ds.sum().to_list("x"), [7.5]);
        assert_eq!(ds.mean().to_list("x"), [2.5]);
        assert_eq!(ds.median().to_list("x"), [2.5]);
        assert_eq!(ds.sum().to_list("b"), [3.0]);
        assert_eq!(ds.count().to_list("x"), [3.0]);
        assert_eq!(ds.nunique().to_list("x"), [3.0]);
        assert_eq!(ds.isna().to_list("x"), [0.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(ds.ffill().to_list("x"), [1.0, 1.0, 1.0, 4.0, 2.5]);
        // groupby drops the missing key and sorts; pivot_table names columns by value.
        let g: Dataset = ds.groupby(&["k"], &[("x", "sum"), ("b", "size")]);
        assert_eq!(
            (g.to_list("x"), g.to_list("b")),
            (vec![5.0, 2.5], vec![2.0, 2.0])
        );
        assert_eq!(
            ds.pivot_table("x", "k", "b", "mean").columns(),
            ["k", "false", "true"]
        );
        // pandas: a: false NaN, true 2; b: false 2, true NaN (size counts the NaN row).
        let sizes: Dataset = ds.pivot_table("x", "k", "b", "size");
        assert!(sizes.to_list("false")[0].is_nan() && sizes.to_list("true")[1].is_nan());
        assert_eq!(
            (sizes.to_list("false")[1], sizes.to_list("true")[0]),
            (2.0, 2.0)
        );
    }

    #[test]
    fn a_right_join_keeps_pandas_columns_and_the_right_order() {
        let ds: Dataset = messy();
        let other: Dataset =
            Dataset::new(df!("k" => ["b", "z", "a"], "t" => [1, 2, 3]).unwrap(), "");
        // pandas: ds.merge(other, on="k", how="right") gives x, b, k, t and the keys b, b, z, a, a.
        let right: Dataset = ds.merge(&other, &["k"], "right");
        assert_eq!(right.columns(), ["x", "b", "k", "t"]);
        assert_eq!(right.to_list("t"), [1.0, 1.0, 2.0, 3.0, 3.0]);
        // Missing keys match each other, as in pandas.
        assert_eq!(
            ds.merge(&ds.select(&["k"]), &["k"], "inner").height(),
            1 + 4 + 4
        );
    }

    #[test]
    fn round_is_half_to_even_like_numpy() {
        let ds: Dataset = Dataset::new(df!("v" => [0.5, 1.5, 2.5, -0.5, 0.125]).unwrap(), "");
        assert_eq!(ds.round(0).to_list("v"), [0.0, 2.0, 2.0, -0.0, 0.0]);
        assert_eq!(ds.round(2).to_list("v")[4], 0.12);
        // pandas' round(-1): 1234.5 -> 1230, 15 -> 20, 25 -> 20, -35 -> -40, ints too.
        let tens = Dataset::new(
            df!("x" => [1234.5, 15.0, 25.0, -35.0], "i" => [1234i64, 15, 25, -35]).unwrap(),
            "",
        );
        let tens: Dataset = tens.round(-1);
        assert_eq!(tens.to_list("x"), [1230.0, 20.0, 20.0, -40.0]);
        assert_eq!(
            tens.dataframe
                .column("i")
                .unwrap()
                .i64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(1230), Some(20), Some(20), Some(-40)]
        );
        // Exact past 2^53 (numpy gives 2^62 here), and 0 far below the digits.
        let big = Dataset::new(df!("i" => [(1i64 << 62) + 5, 7]).unwrap(), "");
        let first = |d: Dataset| d.dataframe.column("i").unwrap().i64().unwrap().get(0);
        assert_eq!(first(big.round(-1)), Some(4_611_686_018_427_387_910)); // 2^62 + 5 is ...909
        assert_eq!(first(big.round(-40)), Some(0));
        // A result past the type is missing: 255 to tens is 260, past u8.
        let small = Dataset::new(
            DataFrame::new(1, vec![Column::new("i".into(), [255u8])]).unwrap(),
            "",
        );
        assert_eq!(
            small.round(-1).dataframe.column("i").unwrap().null_count(),
            1
        );
        // The nearest multiple of 10^38 to -1, 0 and 1 is 0.
        let ones = Dataset::new(df!("i" => [-1i64, 0, 1]).unwrap(), "");
        assert_eq!(ones.round(-38).to_list("i"), [0.0, 0.0, 0.0]);
        // numpy on float32: [2.675, 1.225] -> [2.68, 1.22]; on float64 -> [2.68, 1.23].
        let narrow = Dataset::new(
            DataFrame::new(2, vec![Column::new("v".into(), [2.675f32, 1.225])]).unwrap(),
            "",
        );
        assert_eq!(
            narrow.round(2).to_list("v"),
            [f64::from(2.68f32), f64::from(1.22f32)]
        );
        let wide = Dataset::new(df!("v" => [2.675, 1.225]).unwrap(), "");
        assert_eq!(wide.round(2).to_list("v"), [2.68, 1.23]);
    }

    #[test]
    fn melt_keeps_the_type_the_values_fit() {
        // pandas: two int64 columns melt to int64 (2^53 + 1 stays exact), int and float to
        // float64, booleans to bool, numbers and text to text.
        let n: i64 = (1 << 53) + 1;
        let ds = Dataset::new(
            df!("id" => [0, 1], "a" => [n, 2], "b" => [3, 4]).unwrap(),
            "",
        );
        let long: Dataset = ds.melt(&["id"], &[]);
        let value = |d: &Dataset| d.dataframe.column("value").unwrap().clone();
        assert_eq!(value(&long).i64().unwrap().get(0), Some(n));
        let mixed = Dataset::new(df!("id" => [0], "a" => [1], "b" => [2.5]).unwrap(), "");
        assert_eq!(value(&mixed.melt(&["id"], &[])).dtype(), &DataType::Float64);
        let flags = Dataset::new(df!("id" => [0], "a" => [true], "b" => [false]).unwrap(), "");
        assert_eq!(value(&flags.melt(&["id"], &[])).dtype(), &DataType::Boolean);
        let text = Dataset::new(df!("id" => [0], "a" => [1], "b" => ["x"]).unwrap(), "");
        let text: Dataset = text.melt(&["id"], &[]);
        assert_eq!(
            value(&text).str().unwrap().iter().collect::<Vec<_>>(),
            [Some("1"), Some("x")]
        );
        // pandas: melt(id_vars=["id"], value_vars=["id", "x"]) melts x alone: (1, x, 3), (2, x, 4).
        let ds = Dataset::new(df!("id" => [1, 2], "x" => [3, 4]).unwrap(), "");
        let long: Dataset = ds.melt(&["id"], &["id", "x"]);
        assert_eq!(
            (long.to_list("id"), long.to_list("value")),
            (vec![1.0, 2.0], vec![3.0, 4.0])
        );
        assert_eq!(long.dataframe, ds.melt(&["id"], &["x"]).dataframe);
        assert_eq!(ds.melt(&["id"], &["id"]).shape(), (0, 3)); // pandas: no rows, same columns
    }

    #[test]
    fn concat_lines_up_columns_by_name_like_pandas() {
        // pd.concat([x, y]): columns a, b, c in order of first appearance, missing as NaN.
        let x = Dataset::new(df!("a" => [1], "b" => [2]).unwrap(), "");
        let y = Dataset::new(df!("b" => [3], "c" => [4.5]).unwrap(), "");
        let both: Dataset = Dataset::concat(&[&x, &y]);
        assert_eq!(both.columns(), ["a", "b", "c"]);
        assert_eq!(both.dataframe.column("a").unwrap().null_count(), 1);
        assert_eq!(both.to_list("b"), [2.0, 3.0]);
        assert_eq!(Dataset::concat(&[&y, &x]).columns(), ["b", "c", "a"]);
    }

    #[test]
    fn bad_input_says_what_is_wrong() {
        let ds: Dataset = messy();
        let error = |e: DatasetError| e.to_string();
        assert!(
            error(ds.try_groupby(&["k"], &[("x", "mode")]).unwrap_err())
                .contains("aggfunc = 'mode'")
        );
        assert!(error(ds.try_groupby(&[], &[("x", "sum")]).unwrap_err()).contains("by"));
        assert!(error(ds.try_merge(&ds, &["x"], "cross").unwrap_err()).contains("how = 'cross'"));
        assert!(error(ds.try_merge(&ds, &["q"], "inner").unwrap_err()).contains("'q' not found"));
        assert!(error(Dataset::try_concat(&[]).unwrap_err()).contains("one dataset or more"));
        assert!(error(ds.try_quantile(2.0).unwrap_err()).contains("q = '2'"));
        assert!(error(ds.try_select_dtypes("category").unwrap_err()).contains("include"));
    }

    #[test]
    fn narrow_integer_sums_do_not_wrap() {
        // pd.DataFrame({"x": pd.Series([2_000_000_000] * 2, dtype="int32")}).sum() is int64 4_000_000_000.
        let ds: Dataset = Dataset::new(
            df!("g" => [1i64, 1], "x" => [2_000_000_000i32; 2], "u" => [4_000_000_000u32; 2])
                .unwrap(),
            "",
        );
        let total: Dataset = ds.sum();
        let x: &Column = total.dataframe.column("x").unwrap();
        assert_eq!(x.dtype(), &DataType::Int64);
        assert_eq!(x.i64().unwrap().get(0), Some(4_000_000_000));
        assert_eq!(
            total.dataframe.column("u").unwrap().u64().unwrap().get(0),
            Some(8_000_000_000)
        );
        let grouped: Dataset = ds.groupby(&["g"], &[("x", "sum")]);
        assert_eq!(
            grouped.dataframe.column("x").unwrap().i64().unwrap().get(0),
            Some(4_000_000_000)
        );
    }

    #[test]
    fn a_text_sum_joins_in_row_order() {
        // df.groupby("g")["x"].sum(): "abcd" (and "cdab" for the rows reversed); a group of nulls is "".
        let text = |d: &Dataset| -> Vec<Option<String>> {
            d.dataframe
                .column("x")
                .unwrap()
                .str()
                .unwrap()
                .iter()
                .map(|v| v.map(String::from))
                .collect()
        };
        let ds: Dataset = Dataset::new(
            df!("g" => [1, 1, 2], "x" => [Some("ab"), Some("cd"), None]).unwrap(),
            "",
        );
        assert_eq!(
            text(&ds.groupby(&["g"], &[("x", "sum")])),
            [Some("abcd".into()), Some("".into())]
        );
        let reversed: Dataset = Dataset::new(df!("g" => [1, 1], "x" => ["cd", "ab"]).unwrap(), "");
        assert_eq!(
            text(&reversed.groupby(&["g"], &[("x", "sum")])),
            [Some("cdab".into())]
        );
    }

    #[test]
    fn clip_keeps_whole_numbers_whole() {
        // pd.Series([-1, 2**53 + 3]).clip(lower=0.0) is int64 [0, 2**53 + 3]; [1, 5].clip(lower=1.5)
        // is float64 [1.5, 5.0], but [3, 5].clip(lower=1.5) stays int64: no value moves.
        let big: i64 = 9_007_199_254_740_993;
        let ds: Dataset = Dataset::new(
            df!("x" => [big, big + 2], "y" => [-1, big + 2], "z" => [1i64, 5], "w" => [3i64, 5])
                .unwrap(),
            "",
        );
        let ints = |d: &Dataset, c: &str| -> Vec<i64> {
            d.dataframe
                .column(c)
                .unwrap()
                .i64()
                .unwrap()
                .into_no_null_iter()
                .collect()
        };
        let held: Dataset = ds.clip(0.0, f64::INFINITY);
        assert_eq!(ints(&held, "x"), [big, big + 2]);
        assert_eq!(ints(&held, "y"), [0, big + 2]);
        let half: Dataset = ds.clip(1.5, f64::INFINITY);
        assert_eq!(
            half.dataframe.column("z").unwrap().dtype(),
            &DataType::Float64
        );
        assert_eq!(half.to_list("z"), [1.5, 5.0]);
        assert_eq!(ints(&half, "w"), [3, 5]);
        // pd.Series([1, 5]).clip(lower=np.nan, upper=3) is int64 [1, 3]: a NaN bound is no bound.
        assert_eq!(ints(&ds.clip(f64::NAN, 3.0), "z"), [1, 3]);
        // pd.Series([3, 5], dtype="uint32").clip(-1.0, 4.0) is uint32 [3, 4]; float32 stays float32.
        let small: Dataset =
            Dataset::new(df!("u" => [3u32, 5], "f" => [0.05f32, 5.0]).unwrap(), "");
        let held: Dataset = small.clip(-1.0, 4.0);
        assert_eq!(
            held.dataframe
                .column("u")
                .unwrap()
                .u32()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<u32>>(),
            [3, 4]
        );
        assert_eq!(
            held.dataframe.column("f").unwrap().dtype(),
            &DataType::Float32
        );
    }

    #[test]
    fn dummies_never_take_the_stats_of_a_column_they_replace() {
        // pd.get_dummies(df, columns=["x", "x_y"]): x_y, x_z, x_y_cat and x_y_dog, all bool.
        let ds: Dataset =
            Dataset::new(df!("x" => ["y", "z"], "x_y" => ["cat", "dog"]).unwrap(), "");
        let wide: Dataset = ds.get_dummies(&["x", "x_y"]);
        assert_eq!(wide.columns(), ["x_y", "x_z", "x_y_cat", "x_y_dog"]);
        for c in wide.columns() {
            assert_eq!(
                wide.try_column_info(&c).unwrap().dtype,
                DataType::Boolean,
                "{c}"
            );
        }
    }

    #[test]
    fn dummies_of_an_empty_column_keep_the_rows() {
        // pd.get_dummies(pd.DataFrame({"x": [None, None]}, dtype="str"), columns=["x"]).shape == (2, 0)
        let ds: Dataset = Dataset::new(df!("x" => [None::<&str>, None]).unwrap(), "");
        assert_eq!(ds.get_dummies(&["x"]).shape(), (2, 0));
    }

    #[test]
    fn replacing_nan_replaces_every_missing_value() {
        // pd.Series([np.nan, None, 1.0]).replace(np.nan, 9) == [9, 9, 1]
        let ds: Dataset = Dataset::new(df!("x" => [Some(f64::NAN), None, Some(1.0)]).unwrap(), "");
        let out: Dataset = ds.replace("x", &[(f64::NAN.into(), 9.0.into())]);
        assert_eq!(out.dataframe.column("x").unwrap().null_count(), 0);
        assert_eq!(out.to_list("x"), [9.0, 9.0, 1.0]);
    }

    #[test]
    fn iloc_past_the_end_is_empty() {
        // df.iloc[2**64 - 2 : 2**64 - 1].shape == (0, 3); df.iloc[5:9] too; df.iloc[2:9].shape == (1, 3)
        let ds: Dataset = Dataset::new(
            df!("a" => [1, 2, 3], "b" => [1, 2, 3], "c" => [1, 2, 3]).unwrap(),
            "",
        );
        assert_eq!(ds.iloc(usize::MAX - 1..usize::MAX).shape(), (0, 3));
        assert_eq!(ds.iloc(5..9).shape(), (0, 3));
        assert_eq!(ds.iloc(2..9).shape(), (1, 3));
    }
}
