//! pandas' everyday cleaning on a [`Dataset`]: `dropna`, `fillna`, `astype`, `rename`,
//! `query`, `drop_duplicates`, `sample`, `sort_values` and `value_counts`. Each gives a new
//! dataset; a column the step leaves unchanged keeps its cached stats, a changed one computes
//! them on first use.

use std::sync::Arc;

use indexmap::IndexMap;
use polars::prelude::{
    Column, DataFrame, DataType, Expr, IdxCa, IdxSize, IntoLazy, LazyFrame, NULL, NamedFrom,
    Series, SortMultipleOptions, UniqueKeepStrategy, len, lit, when,
};

use crate::{
    dataset::{Dataset, error::DatasetError},
    error::OrFatal,
    metadata::{
        Metadata,
        dataset::{DatasetCache, info::ColumnInfo, role::detect},
        plot::PlotCache,
    },
    models::folds::Mt19937,
    utils::col,
};

/// One value to fill with: a number, a whole number, text or true / false.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// A number.
    Float(f64),
    /// A whole number.
    Int(i64),
    /// Text.
    Text(String),
    /// True or false.
    Bool(bool),
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Int(i64::from(v))
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Text(v.into())
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}

impl Value {
    pub(super) fn lit(&self) -> Expr {
        match self {
            Value::Float(v) => lit(*v),
            Value::Int(v) => lit(*v),
            Value::Text(v) => lit(v.clone()),
            Value::Bool(v) => lit(*v),
        }
    }

    /// The value in the type of a column of `dtype` when it fits there, so the column keeps its
    /// type as in pandas: 0 into an int32 column stays int32, 0.1 into a float32 one float32.
    /// Else (1.5 into whole numbers, text into numbers) the plain value, and Polars widens.
    pub(super) fn lit_for(&self, dtype: &DataType) -> Expr {
        match (self, dtype) {
            // A whole float that fits keeps the column whole: 0.0 in an integer column, as
            // pandas' nullable Int64 does, where float64 would round values past 2^53.
            (Value::Float(v), d)
                if d.is_integer()
                    && v.is_finite()
                    && v.fract() == 0.0
                    && Series::new("".into(), [*v]).strict_cast(d).is_ok() =>
            {
                self.lit().cast(d.clone())
            }
            (Value::Int(v), d)
                if d.is_integer() && Series::new("".into(), [*v]).strict_cast(d).is_ok() =>
            {
                self.lit().cast(d.clone())
            }
            // Past float32's range, float64 (1e50 is inf in float32, and found the inf rows); cast,
            // or Polars narrows a plain literal to the column's type all the same.
            (Value::Float(v), DataType::Float32) if (*v as f32).is_infinite() && v.is_finite() => {
                self.lit().cast(DataType::Float64)
            }
            (Value::Int(_) | Value::Float(_), d) if d.is_float() => self.lit().cast(d.clone()),
            _ => self.lit(),
        }
    }
}

/// The Polars type of a pandas `astype` name.
fn dtype_of(name: &str) -> Result<DataType, DatasetError> {
    Ok(match name {
        "int64" | "int" | "Int64" => DataType::Int64,
        "int32" | "Int32" => DataType::Int32,
        "float64" | "float" | "Float64" => DataType::Float64,
        "float32" | "Float32" => DataType::Float32,
        "str" | "string" | "object" => DataType::String,
        "bool" | "boolean" => DataType::Boolean,
        _ => {
            return Err(DatasetError::InvalidOption {
                option: "astype",
                value: name.into(),
                expected: "\"int64\", \"int32\", \"float64\", \"float32\", \"str\" or \"bool\"",
            });
        }
    })
}

/// `equals_missing`, a slice at a time: Polars compares every value even when the first differs.
fn same_values(a: &Series, b: &Series) -> bool {
    const ROWS: usize = 4096;
    a.len() == b.len()
        && (0..a.len()).step_by(ROWS).all(|at| {
            a.slice(at as i64, ROWS)
                .equals_missing(&b.slice(at as i64, ROWS))
        })
}

impl Dataset {
    /// `frame` as a dataset with this one's path (a step's result, or a model's output like
    /// `predict_proba`); the columns `kept` says are unchanged keep their stats and role, the
    /// others compute both on first use (an overwritten id column is no id).
    pub(crate) fn reshaped(&self, frame: DataFrame, kept: impl Fn(&str) -> bool) -> Dataset {
        self.rebuilt(frame, kept, false)
    }

    /// `frame`, some of this dataset's rows (a filter, a sort, a draw): new stats, and each
    /// column keeps its role (set by hand too), as a split does.
    pub(crate) fn subset(&self, frame: DataFrame) -> Dataset {
        self.rebuilt(frame, |_| false, true)
    }

    fn rebuilt(&self, frame: DataFrame, kept: impl Fn(&str) -> bool, roles: bool) -> Dataset {
        // The roles to carry, found now if no one asked yet (as `split::take` does).
        if roles && let Err(e) = self.try_fill_roles() {
            crate::error::warn(format_args!("the columns' roles could not be found: {e}"));
        }
        let columns: IndexMap<String, Arc<ColumnInfo>> = (frame.columns().iter())
            .map(|c| {
                let name: &str = c.name().as_str();
                // A rewrite that changed nothing (`clip` inside the bounds, `ffill` with nothing
                // to fill) keeps the stats and the role, set by hand too. A subset has new stats
                // anyway, so it compares no column.
                let same = || {
                    !roles
                        && self.column(name).is_ok_and(|old| {
                            old.dtype() == c.dtype()
                                && same_values(
                                    old.as_materialized_series(),
                                    c.as_materialized_series(),
                                )
                        })
                };
                let info: Arc<ColumnInfo> = match (
                    kept(name) || same(),
                    self.metadata.dataset_cache.columns.get(name),
                ) {
                    (true, Some(info)) if info.dtype == *c.dtype() => Arc::clone(info),
                    (false, Some(info)) if roles && info.dtype == *c.dtype() => {
                        Arc::new(ColumnInfo::new(c).with_role_of(info))
                    }
                    _ => Arc::new(ColumnInfo::new(c)),
                };
                (name.to_string(), info)
            })
            .collect();
        let metadata: Metadata = Metadata {
            filepath: self.metadata.filepath.clone(),
            height: frame.height(),
            width: frame.width(),
            dataset_cache: DatasetCache::new(columns),
            plot_cache: PlotCache::default(),
        };
        Dataset::from_parts(frame, metadata)
    }

    /// Every named column exists; `&[]` is every column.
    pub(super) fn names(&self, columns: &[&str]) -> Result<Vec<String>, DatasetError> {
        match columns.is_empty() {
            true => Ok(self.columns()),
            false => columns
                .iter()
                .map(|c| self.column(c).map(|_| c.to_string()))
                .collect(),
        }
    }

    pub(super) fn lazy(&self) -> LazyFrame {
        self.dataframe.clone().lazy()
    }

    /// For the time columns among `keys`: each as its integer, and the cast back. Polars'
    /// streaming group_by on a duration key of 40 rows or more panics ("entered unreachable
    /// code", hot_groups/row_encoded.rs), so a group_by takes the integers.
    pub(crate) fn time_keys(&self, keys: &[&str]) -> Result<(Vec<Expr>, Vec<Expr>), DatasetError> {
        let (mut integers, mut back): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
        for key in keys {
            let dtype: &DataType = self.column(key)?.dtype();
            if dtype.is_temporal() {
                integers.push(col(*key).to_physical());
                back.push(col(*key).cast(dtype.clone()));
            }
        }
        Ok((integers, back))
    }

    /// Whether a value of `name` is there: not null, and not NaN in a float column (pandas'
    /// `notna`).
    pub(crate) fn present(&self, name: &str) -> Result<Expr, DatasetError> {
        let there: Expr = col(name).is_not_null();
        Ok(match self.column(name)?.dtype().is_float() {
            true => there.and(col(name).is_not_nan()),
            false => there,
        })
    }

    /// How many values of each of `columns` are missing: nulls, and NaN in a float column (pandas'
    /// `isna().sum()`). Read from the column infos, which count the NaN too.
    pub(crate) fn missing_counts(&self, columns: &[String]) -> Result<Vec<usize>, DatasetError> {
        columns
            .iter()
            .map(|c| Ok(self.try_column_info(c)?.missing_count))
            .collect()
    }

    /// `name` with NaN as null, so Polars skips it where pandas skips NaN.
    pub(super) fn value(&self, name: &str) -> Result<Expr, DatasetError> {
        // The null in the column's own type, so a Float32 column stays Float32.
        let dtype: &DataType = self.column(name)?.dtype();
        Ok(match dtype.is_float() {
            true => col(name).fill_nan(lit(NULL).cast(dtype.clone())),
            false => col(name),
        })
    }

    /// [`Dataset::value`] to order or rank by: -0.0 is 0.0, one value as in pandas (Polars'
    /// sort puts -0.0 first). Polars drops a `+ 0.0`, so the zero is written out.
    pub(super) fn key(&self, name: &str) -> Result<Expr, DatasetError> {
        let v: Expr = self.value(name)?;
        let dtype: &DataType = self.column(name)?.dtype();
        Ok(match dtype.is_float() {
            true => when(v.clone().eq(lit(0.0)))
                .then(lit(0.0).cast(dtype.clone()))
                .otherwise(v),
            false => v,
        })
    }

    /// The rows without a missing value (null, or NaN in a float column) in any of `subset`;
    /// `&[]` checks every column. (pandas: `df.dropna(subset=[...])`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.dropna(&[]).height(), 9); // a name, an age and a cgpa are missing
    /// assert_eq!(ds.dropna(&["age"]).height(), 11);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert len(ds.dropna()) == 9
    /// assert len(ds.dropna(subset=["age"])) == 11
    /// ```
    #[track_caller]
    pub fn dropna(&self, subset: &[&str]) -> Dataset {
        self.try_dropna(subset).or_fatal()
    }

    /// [`Dataset::dropna`], or the unknown column.
    pub fn try_dropna(&self, subset: &[&str]) -> Result<Dataset, DatasetError> {
        let mut keep: Expr = lit(true);
        for name in self.names(subset)? {
            keep = keep.and(self.present(&name)?);
        }
        let frame: DataFrame = self.lazy().filter(keep).collect()?;
        Ok(self.subset(frame))
    }

    /// Missing values (null, or NaN in a float column) filled, one value per column. A whole
    /// number column filled with a fraction becomes a float column, as in pandas. (pandas:
    /// `df.fillna({"age": 0, "name": "unknown"})`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let filled = ds.fillna(&[("age", 0.into()), ("name", "unknown".into())]);
    /// assert_eq!(filled.to_list("age")[6], 0.0);
    /// assert_eq!(filled.value_counts("name", false).height(), 12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// filled = ds.fillna({"age": 0, "name": "unknown"})
    /// assert filled["age"].tolist()[6] == 0.0
    /// assert len(filled["name"].value_counts()) == 12
    /// ```
    #[track_caller]
    pub fn fillna(&self, values: &[(&str, Value)]) -> Dataset {
        self.try_fillna(values).or_fatal()
    }

    /// [`Dataset::fillna`], or the unknown column, or a value of the wrong kind.
    pub fn try_fillna(&self, values: &[(&str, Value)]) -> Result<Dataset, DatasetError> {
        let (mut filled, mut changed): (Vec<Expr>, Vec<&str>) = (Vec::new(), Vec::new());
        for (name, value) in values {
            // Only the passes with something to fill: Polars keeps the null count, and a NaN
            // test reads the column without writing it.
            let column: &Column = self.column(name)?;
            let float: bool = matches!(column.dtype(), DataType::Float32 | DataType::Float64);
            let nans: bool = float
                && column
                    .as_materialized_series()
                    .is_nan()
                    .is_ok_and(|nan| nan.any());
            let mut expr: Expr = col(*name);
            // NaN first becomes null, so one fill takes any value: Polars' `fill_nan` takes no
            // text or boolean, which pandas' fillna("missing") puts in a float column.
            if nans {
                expr = expr.fill_nan(lit(NULL).cast(column.dtype().clone()));
            }
            if column.null_count() == 0 && !nans {
                continue; // nothing to fill: the column keeps its stats and role
            }
            filled.push(expr.fill_null(value.lit_for(column.dtype())).alias(*name));
            changed.push(name);
        }
        let frame: DataFrame = self.lazy().with_columns(filled).collect()?;
        Ok(self.reshaped(frame, |c| !changed.contains(&c)))
    }

    /// Columns changed to another type: `"int64"`, `"int32"`, `"float64"`, `"float32"`,
    /// `"str"` or `"bool"` (pandas' names). A value that does not convert fails, as in pandas.
    /// pandas' rules per name: `"bool"` is Python's truth (empty text and 0 are false, a
    /// missing value is true); `"int64"` and `"int32"` refuse missing values, which pandas'
    /// nullable `"Int64"`, `"Int32"` and `"boolean"` keep (NaN becomes missing).
    /// (pandas: `df.astype({"age": "float64"})`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let coded = ds.astype(&[("passed", "int64"), ("age", "float64")]);
    /// assert_eq!(coded.to_list("passed").iter().sum::<f64>(), 8.0);
    /// assert_eq!(coded.dtypes()[2], "f64");
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// coded = ds.astype({"passed": "int64", "age": "float64"})
    /// assert coded["passed"].sum() == 8
    /// assert str(coded["age"].dtype) == "float64"
    /// ```
    #[track_caller]
    pub fn astype(&self, types: &[(&str, &str)]) -> Dataset {
        self.try_astype(types).or_fatal()
    }

    /// [`Dataset::astype`], or the unknown column or type, or a value that does not convert.
    pub fn try_astype(&self, types: &[(&str, &str)]) -> Result<Dataset, DatasetError> {
        let any = |test: Expr| -> Result<bool, DatasetError> {
            Ok(self.lazy().select([test.any(true)]).collect()?.columns()[0]
                .bool()?
                .get(0)
                == Some(true))
        };
        let mut cast: Vec<Expr> = Vec::new();
        for (name, dtype) in types {
            let source: DataType = self.column(name)?.dtype().clone();
            let to: DataType = dtype_of(dtype)?;
            let refuse = |expected: &'static str| DatasetError::InvalidOption {
                option: "astype",
                value: format!("{name}: {dtype}"),
                expected,
            };
            let v: Expr = self.value(name)?;
            cast.push(match *dtype {
                // numpy's bool is Python's truth: empty text and 0 are false, a missing value (NaN) true.
                "bool" => {
                    // A category (`cut`) is its text, as pandas reads a Categorical of strings.
                    let truth: Expr = match source.is_string() || source.is_categorical() || source.is_enum() {
                        true => col(*name).cast(DataType::String).str().len_bytes().gt(lit(0)),
                        false => col(*name).strict_cast(DataType::Boolean),
                    };
                    when(self.present(name)?).then(truth).otherwise(lit(true))
                }
                "int64" | "int" | "int32" if self.missing_counts(&[name.to_string()])?[0] > 0 => {
                    return Err(refuse("\"Int64\" or \"Int32\" for a column with missing values (numpy's int64 holds none)"));
                }
                // pandas' nullable types: NaN is missing, and a number must fit exactly.
                "Int64" | "Int32" if source.is_float() && any((v.clone() % lit(1.0)).neq(lit(0.0)))? => {
                    return Err(refuse("\"float64\", or round first (pandas' \"Int64\" takes whole numbers only)"));
                }
                "boolean" if source.is_primitive_numeric() && any(v.clone().neq(lit(0)).and(v.clone().neq(lit(1))))? => {
                    return Err(refuse("\"bool\" (pandas' \"boolean\" takes the numbers 0 and 1 only)"));
                }
                "Int64" | "Int32" | "boolean" => v.strict_cast(to),
                // Polars casts no duration to text: `as_text` below, on the result.
                _ if to.is_string() && matches!(source, DataType::Duration(_)) => col(*name),
                _ => col(*name).strict_cast(to),
            }
            .alias(*name));
        }
        let mut frame: DataFrame = self.lazy().with_columns(cast).collect()?;
        for (name, dtype) in types {
            if dtype_of(dtype)?.is_string()
                && matches!(self.column(name)?.dtype(), DataType::Duration(_))
            {
                let text: Column = crate::utils::as_text(self.column(name)?)?;
                frame.with_column(text)?;
            }
        }
        Ok(self.reshaped(frame, |c| !types.iter().any(|(name, _)| *name == c)))
    }

    /// Columns renamed, old name to new; every column keeps its stats. (pandas:
    /// `df.rename(columns={"cgpa": "gpa"})`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let renamed = ds.rename(&[("cgpa", "gpa")]);
    /// assert_eq!(renamed.columns()[3], "gpa");
    /// assert_eq!(renamed.try_numeric_stats("gpa").unwrap().max, 9.0);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// renamed = ds.rename(columns={"cgpa": "gpa"})
    /// assert renamed.columns[3] == "gpa"
    /// assert renamed["gpa"].max() == 9.0
    /// ```
    #[track_caller]
    pub fn rename(&self, names: &[(&str, &str)]) -> Dataset {
        self.try_rename(names).or_fatal()
    }

    /// [`Dataset::rename`], or the unknown column.
    pub fn try_rename(&self, names: &[(&str, &str)]) -> Result<Dataset, DatasetError> {
        let mut frame: DataFrame = self.dataframe.clone();
        for (old, _) in names {
            self.column(old)?;
        }
        // Every name at once, as pandas: a swap of two names never meets itself half done.
        let renamed = |name: &str| {
            names
                .iter()
                .find(|(old, _)| *old == name)
                .map_or(name, |(_, new)| *new)
                .to_string()
        };
        frame.set_column_names(
            &self
                .columns()
                .iter()
                .map(|c| renamed(c))
                .collect::<Vec<String>>(),
        )?;
        let mut columns: IndexMap<String, Arc<ColumnInfo>> = IndexMap::new();
        for (name, info) in &self.metadata.dataset_cache.columns {
            // A role not found yet depends on the name: the copy finds its own, so inspecting one
            // table never decides the other's role.
            let new: String = renamed(name);
            let info: Arc<ColumnInfo> = match (new != *name, info.role.get()) {
                (true, None) => Arc::new(info.with_role(None)),
                // A role that detection gives (not one set by hand) was read from the old name:
                // the copy gets the one its new name gives, whether or not it was read before.
                // A subset carries its parent's role without stats: they are computed here.
                (true, Some(_)) if info.chosen => Arc::clone(info),
                (true, Some(role)) => {
                    let stats: &crate::metadata::dataset::stats::ColumnStats =
                        info.ensure_stats(self.column(name)?)?;
                    let (dtype, nulls, rows): (&DataType, usize, usize) =
                        (&info.dtype, info.missing_count, self.metadata.height);
                    let renamed_role = detect(&new, dtype, nulls, rows, stats);
                    match *role == detect(name, dtype, nulls, rows, stats) && renamed_role != *role
                    {
                        true => Arc::new(info.with_role(Some(renamed_role))),
                        false => Arc::clone(info),
                    }
                }
                _ => Arc::clone(info),
            };
            columns.insert(new, info);
        }
        let mut metadata: Metadata = self.metadata.clone();
        metadata.dataset_cache = DatasetCache::new(columns);
        metadata.plot_cache = PlotCache::default();
        Ok(Dataset::from_parts(frame, metadata))
    }

    /// The rows where `condition`, a Polars expression, is true (a null counts as false, but in
    /// `!=` on a float column, where it differs as NaN does).
    /// (pandas: `df[df["age"] > 21]`, or `df.query("age > 21")`)
    ///
    /// ```
    /// use rusmlai::polars::prelude::{col, lit};
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let older = ds.query(col("age").gt(lit(21)));
    /// assert_eq!(older.height(), 4);
    /// let both = ds.query(col("age").gt(lit(21)).and(col("passed")));
    /// assert_eq!(both.height(), 1);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert len(ds[ds["age"] > 21]) == 4
    /// assert len(ds.query("age > 21 and passed")) == 1
    /// ```
    #[track_caller]
    pub fn query(&self, condition: Expr) -> Dataset {
        self.try_query(condition).or_fatal()
    }

    /// [`Dataset::query`], or why Polars could not run the condition.
    pub fn try_query(&self, condition: Expr) -> Result<Dataset, DatasetError> {
        let frame: DataFrame = self
            .lazy()
            .filter(self.nan_compares_false(condition)?)
            .collect()?;
        Ok(self.subset(frame))
    }

    /// `condition` with pandas' comparisons of NaN: false, except `!=`, which is true. Polars
    /// orders NaN above every number, so `x > 2.0` kept NaN rows.
    // ponytail: the six comparison operators only; `is_between` and `is_in` keep Polars' order.
    fn nan_compares_false(&self, condition: Expr) -> Result<Expr, DatasetError> {
        use polars::prelude::Operator;
        let lazy: LazyFrame = self.lazy();
        Ok(condition.try_map_expr(|e| {
            let Expr::BinaryExpr { left, op, right } = &e else {
                return Ok(e);
            };
            let compares: bool = matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            );
            if !compares {
                return Ok(e);
            }
            let sides: [Expr; 2] = [left.as_ref().clone(), right.as_ref().clone()];
            // A side that is not one top-level column (a selector, `element()`): Polars' own order.
            let Ok(schema) = lazy
                .clone()
                .select([sides[0].clone().alias("l"), sides[1].clone().alias("r")])
                .collect_schema()
            else {
                return Ok(e);
            };
            let floats: [bool; 2] =
                ["l", "r"].map(|side| schema.get(side).is_some_and(|t| t.is_float()));
            let nan: Option<Expr> = (sides.into_iter().zip(floats))
                .filter(|(_, float)| *float)
                .map(|(side, _)| side.is_nan())
                .reduce(Expr::or);
            Ok(match (nan, op) {
                (None, _) => e,
                // A null in a float column is missing as NaN is, so it differs too: Polars' null
                // would drop the row.
                (Some(nan), Operator::NotEq) => e.or(nan).fill_null(lit(true)),
                // False, never null, so a negation of it keeps the row as pandas does.
                (Some(nan), _) => e.and(nan.not()).fill_null(lit(false)),
            })
        })?)
    }

    /// The rows that are not repeats of an earlier row (`keep = "first"`, pandas' default), of
    /// a later one (`"last"`), or with no repeat at all (`"none"`, pandas' `keep=False`),
    /// comparing the columns of `subset` (`&[]`: all). The rows keep their order.
    /// (pandas: `df.drop_duplicates(subset=[...], keep="first")`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.drop_duplicates(&["batch"], "first").to_list("id"), [0.0, 1.0, 2.0]);
    /// assert_eq!(ds.drop_duplicates(&["batch"], "last").to_list("id"), [9.0, 10.0, 11.0]);
    /// assert_eq!(ds.drop_duplicates(&[], "first").height(), 12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.drop_duplicates(subset=["batch"])["id"].tolist() == [0, 1, 2]
    /// assert ds.drop_duplicates(subset=["batch"], keep="last")["id"].tolist() == [9, 10, 11]
    /// assert len(ds.drop_duplicates()) == 12
    /// ```
    #[track_caller]
    pub fn drop_duplicates(&self, subset: &[&str], keep: &str) -> Dataset {
        self.try_drop_duplicates(subset, keep).or_fatal()
    }

    /// [`Dataset::drop_duplicates`], or the unknown column or `keep`.
    ///
    /// # Errors
    ///
    /// [`DatasetError::ColumnNotFound`] for a name in `subset` that is not a column, and
    /// [`DatasetError::InvalidOption`] for a `keep` other than "first", "last" or "none".
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let error = ds.try_drop_duplicates(&["batch"], "middle").unwrap_err();
    /// assert!(matches!(error, DatasetError::InvalidOption { option: "keep", .. }));
    /// ```
    pub fn try_drop_duplicates(
        &self,
        subset: &[&str],
        keep: &str,
    ) -> Result<Dataset, DatasetError> {
        let strategy: UniqueKeepStrategy = match keep {
            "first" => UniqueKeepStrategy::First,
            "last" => UniqueKeepStrategy::Last,
            "none" => UniqueKeepStrategy::None,
            _ => {
                return Err(DatasetError::InvalidOption {
                    option: "keep",
                    value: keep.into(),
                    expected: "\"first\", \"last\" or \"none\" (pandas' keep=False)",
                });
            }
        };
        // No column: nothing to compare, and Polars' empty select would forget the rows.
        if self.width() == 0 {
            return Ok(self.subset(self.dataframe.clone()));
        }
        let columns: Vec<String> = self.columns();
        // NaN and null are one missing key, as in pandas: a float key is compared with NaN as null.
        let (mut by, mut keys): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
        for (i, name) in self.names(subset)?.iter().enumerate() {
            match self.column(name)?.dtype().is_float() {
                true => {
                    // A name no column has (a column may be called "\0key0" itself).
                    let mut key: String = format!("\0key{i}");
                    while columns.contains(&key) {
                        key.push('\0');
                    }
                    keys.push(self.value(name)?.alias(key.as_str()));
                    by.push(col(key));
                }
                false => by.push(col(name)),
            }
        }
        let frame: DataFrame = (self.lazy().with_columns(keys))
            .unique_stable_generic(Some(by), strategy)
            .select(self.columns().into_iter().map(col).collect::<Vec<Expr>>())
            .collect()?;
        Ok(self.subset(frame))
    }

    /// `n` rows drawn without replacement, in the order drawn: the rows pandas draws with the
    /// same `random_state` (numpy's `RandomState(random_state).permutation`, which rusmlai
    /// reproduces). For a share, pass `(share * rows).round()`. Like numpy's, `random_state` is
    /// 0 to 2^32 − 1. (pandas: `df.sample(n, random_state=42)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.sample(3, 42).to_list("id"), [10.0, 9.0, 0.0]);
    /// assert_eq!(ds.sample(12, 7).height(), 12); // every row, shuffled
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.sample(3, random_state=42)["id"].tolist() == [10, 9, 0]
    /// assert len(ds.sample(12, random_state=7)) == 12
    /// ```
    #[track_caller]
    pub fn sample(&self, n: usize, random_state: u64) -> Dataset {
        self.try_sample(n, random_state).or_fatal()
    }

    /// [`Dataset::sample`], or more rows asked than there are.
    pub fn try_sample(&self, n: usize, random_state: u64) -> Result<Dataset, DatasetError> {
        if n > self.height() {
            return Err(DatasetError::InvalidOption {
                option: "n",
                value: n.to_string(),
                expected: "at most the number of rows (sample draws without replacement)",
            });
        }
        if random_state > u64::from(u32::MAX) {
            let value: String = random_state.to_string();
            return Err(DatasetError::InvalidOption {
                option: "random_state",
                value,
                expected: crate::models::folds::SEEDS,
            });
        }
        let mut order: Vec<IdxSize> = (0..self.height() as IdxSize).collect();
        Mt19937::new(random_state).shuffle(&mut order);
        let picked: IdxCa = IdxCa::new("".into(), &order[..n]);
        let frame: DataFrame = self.dataframe.take(&picked)?;
        Ok(self.subset(frame))
    }

    /// The rows sorted by the columns `by`, each ascending or not (`ascending`: one value for
    /// every column, one per column, or `&[]` for ascending). Missing values go last and ties
    /// keep their order. (pandas: `df.sort_values(by, ascending=False)`; pandas' default sort
    /// of one column does not keep the order of ties.)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let best = ds.sort_values(&["cgpa"], &[false]);
    /// assert_eq!(best.to_list("id")[..3], [3.0, 11.0, 8.0]);
    /// assert_eq!(best.to_list("id")[11], 5.0); // the missing cgpa, last
    /// let grouped = ds.sort_values(&["batch", "cgpa"], &[true, false]);
    /// assert_eq!(grouped.to_list("id")[..4], [3.0, 0.0, 6.0, 9.0]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// best = ds.sort_values("cgpa", ascending=False)
    /// assert best["id"].tolist()[:3] == [3, 11, 8]
    /// assert best["id"].tolist()[11] == 5
    /// grouped = ds.sort_values(["batch", "cgpa"], ascending=[True, False])
    /// assert grouped["id"].tolist()[:4] == [3, 0, 6, 9]
    /// ```
    #[track_caller]
    pub fn sort_values(&self, by: &[&str], ascending: &[bool]) -> Dataset {
        self.try_sort_values(by, ascending).or_fatal()
    }

    /// [`Dataset::sort_values`], or an unknown column, or `ascending` of another length.
    pub fn try_sort_values(
        &self,
        by: &[&str],
        ascending: &[bool],
    ) -> Result<Dataset, DatasetError> {
        let names: Vec<String> = if by.is_empty() {
            Vec::new()
        } else {
            self.names(by)?
        };
        let descending: Vec<bool> = match ascending.len() {
            0 => vec![false; names.len()],
            1 => vec![!ascending[0]; names.len()],
            n if n == names.len() => ascending.iter().map(|a| !a).collect(),
            n => {
                return Err(DatasetError::InvalidOption {
                    option: "ascending",
                    value: format!("{n} values"),
                    expected: "one value, one per column of by, or none",
                });
            }
        };
        if by.is_empty() {
            return Ok(self.reshaped(self.dataframe.clone(), |_| true)); // no column to sort by, as in pandas: the rows as they are
        }
        let options: SortMultipleOptions = SortMultipleOptions {
            nulls_last: vec![true; names.len()],
            descending,
            maintain_order: true,
            ..Default::default()
        };
        // NaN sorts as a missing value, last, as in pandas (Polars puts it above every number).
        let exprs: Vec<Expr> = names
            .iter()
            .map(|name| self.key(name))
            .collect::<Result<_, _>>()?;
        let frame: DataFrame = self.lazy().sort_by_exprs(exprs, options).collect()?;
        Ok(self.subset(frame))
    }

    /// How many rows hold each value of `column`, most first, as a dataset of two columns:
    /// the values and `count` (or `proportion`, each count over the rows with a value, when
    /// `normalize`; `count_` when `column` is itself named `count`). Missing values are left
    /// out; ties keep the order the values first appear in. (pandas:
    /// `df[column].value_counts(normalize=False)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let counts = ds.value_counts("passed", false);
    /// assert_eq!(counts.columns(), ["passed", "count"]);
    /// assert_eq!(counts.to_list("count"), [8.0, 4.0]);
    /// let shares = ds.value_counts("batch", true);
    /// assert_eq!(shares.to_list("proportion"), [1.0 / 3.0; 3]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// counts = ds["passed"].value_counts()
    /// assert counts.tolist() == [8, 4]
    /// shares = ds["batch"].value_counts(normalize=True)
    /// assert shares.index.tolist() == ["B13", "B14", "B15"]
    /// assert shares.tolist() == [1 / 3] * 3
    /// ```
    #[track_caller]
    pub fn value_counts(&self, column: &str, normalize: bool) -> Dataset {
        self.try_value_counts(column, normalize).or_fatal()
    }

    /// [`Dataset::value_counts`], or the unknown column.
    pub fn try_value_counts(&self, column: &str, normalize: bool) -> Result<Dataset, DatasetError> {
        // NaN is missing, as everywhere here: pandas leaves it out (dropna=True).
        let present: Expr = self.present(column)?;
        // pandas' name, with "_" added while it is the counted column's own name.
        let mut name: String = if normalize { "proportion" } else { "count" }.to_string();
        while name == column {
            name.push('_');
        }
        let count: &str = crate::utils::count_name(column);
        let n: Expr = col(count).cast(DataType::Float64);
        let (integers, back): (Vec<Expr>, Vec<Expr>) = self.time_keys(&[column])?;
        let counted: LazyFrame = (self.lazy())
            .filter(present)
            .with_columns(integers)
            .group_by_stable([col(column)])
            .agg([len().alias(count)])
            .with_columns(back)
            .sort_by_exprs(
                [col(count)],
                SortMultipleOptions {
                    descending: vec![true],
                    maintain_order: true,
                    ..Default::default()
                },
            )
            .select([
                col(column),
                if normalize {
                    n.clone() / n.sum()
                } else {
                    col(count)
                }
                .alias(name),
            ]);
        let frame: DataFrame = counted.collect()?;
        Ok(self.reshaped(frame, |_| false))
    }
}

#[cfg(test)]
mod tests {
    use polars::df;
    use polars::prelude::col as polars_col;

    use super::*;

    #[test]
    fn the_same_values_are_found_in_every_slice() {
        let mut v: Vec<Option<f64>> = (0..9000)
            .map(|i| (i % 7 != 0).then_some(f64::from(i)))
            .collect();
        v[5] = Some(f64::NAN);
        let old = Series::new("a".into(), &v);
        assert!(same_values(&old, &old.clone()));
        assert!(!same_values(&old, &old.slice(0, 8999)));
        for (at, other) in [(0, Some(0.0)), (4096, None), (8999, Some(1.0))] {
            let mut v = v.clone();
            v[at] = other;
            assert!(!same_values(&old, &Series::new("a".into(), &v)), "{at}");
        }
        assert!(same_values(&old.clear(), &old.clear()));
    }

    #[test]
    fn rename_swaps_two_names_as_pandas() {
        // df.rename(columns={"x": "n", "n": "x"})
        let ds: Dataset = messy().rename(&[("x", "n"), ("n", "x")]);
        assert_eq!(ds.columns(), ["n", "s", "x"]);
        assert_eq!(ds.to_list("x"), [1.0, 2.0, 2.0, 3.0, 3.0]);
        assert!(ds.try_numeric_stats("x").is_ok_and(|s| s.max == 3.0));
    }

    fn messy() -> Dataset {
        Dataset::new(
            df!(
                "x" => [Some(1.0), Some(f64::NAN), None, Some(4.0), Some(4.0)],
                "s" => [Some("a"), Some("b"), Some("b"), None, None],
                "n" => [1i64, 2, 2, 3, 3],
            )
            .unwrap(),
            "",
        )
    }

    #[test]
    fn nan_counts_as_missing_like_pandas() {
        let ds: Dataset = messy();
        assert_eq!(ds.dropna(&["x"]).height(), 3);
        assert_eq!(ds.dropna(&[]).height(), 1);
        let filled: Dataset = ds.fillna(&[("x", 0.0.into()), ("s", "?".into())]);
        assert_eq!(filled.to_list("x"), [1.0, 0.0, 0.0, 4.0, 4.0]);
        assert_eq!(filled.dropna(&[]).height(), 5);
    }

    #[test]
    fn unchanged_columns_keep_their_stats_and_changed_ones_compute_new_ones() {
        let ds: Dataset = messy();
        let before = Arc::clone(&ds.metadata.dataset_cache.columns["n"]);
        let filled: Dataset = ds.fillna(&[("x", 9.0.into())]);
        assert!(Arc::ptr_eq(
            &before,
            &filled.metadata.dataset_cache.columns["n"]
        ));
        assert_eq!(filled.try_numeric_stats("x").unwrap().max, 9.0);
        let renamed: Dataset = ds.rename(&[("n", "m")]);
        assert!(Arc::ptr_eq(
            &before,
            &renamed.metadata.dataset_cache.columns["m"]
        ));
        // Fewer rows: stats of the rows left.
        assert_eq!(
            ds.query(polars_col("n").lt(lit(3)))
                .try_numeric_stats("n")
                .unwrap()
                .max,
            2.0
        );
    }

    #[test]
    fn duplicates_counts_and_order_follow_pandas() {
        let ds: Dataset = messy();
        assert_eq!(ds.drop_duplicates(&["n"], "none").to_list("n"), [1.0]);
        // The two (4.0, null) rows are one, and so are (NaN, "b") and (null, "b"): pandas gives 3.
        assert_eq!(ds.drop_duplicates(&["x", "s"], "first").height(), 3);
        let counts: Dataset = ds.value_counts("s", false);
        assert_eq!(counts.to_list("count"), [2.0, 1.0]); // null left out; b before a
        assert_eq!(
            ds.sort_values(&["n", "x"], &[false]).to_list("n"),
            [3.0, 3.0, 2.0, 2.0, 1.0]
        );
        // NaN and null both last, descending too (pandas: [4, 4, 1, nan, nan]).
        let x: Vec<f64> = ds.sort_values(&["x"], &[false]).to_list("x");
        assert_eq!(x[..3], [4.0, 4.0, 1.0]);
        assert!(x[3].is_nan() && x[4].is_nan());
    }

    #[test]
    fn bad_input_says_what_is_wrong() {
        let ds: Dataset = messy();
        let error = |e: DatasetError| e.to_string();
        assert!(error(ds.try_dropna(&["q"]).unwrap_err()).contains("'q' not found"));
        assert!(
            error(ds.try_drop_duplicates(&[], "false").unwrap_err()).contains("keep = 'false'")
        );
        assert!(
            error(ds.try_astype(&[("n", "category")]).unwrap_err()).contains("astype = 'category'")
        );
        assert!(error(ds.try_sample(6, 0).unwrap_err()).contains("at most the number of rows"));
        assert!(
            error(
                ds.try_sort_values(&["n", "x"], &[true, true, true])
                    .unwrap_err()
            )
            .contains("ascending")
        );
        assert!(ds.try_astype(&[("s", "int64")]).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "astype""#))); // "a" is not a number
    }

    #[test]
    fn info_and_describe_skip_nan_as_pandas() {
        // pd.DataFrame({"one": [5, nan, nan], "all": [nan] * 3, "n": [1, 2, 3]}).describe():
        // count 1, 0 and 3; "one" has mean, min, quartiles and max 5.
        let nan: f64 = f64::NAN;
        let ds: Dataset = Dataset::new(
            df!("one" => [5.0, nan, nan], "all" => [nan; 3], "n" => [1.0, 2.0, 3.0]).unwrap(),
            "",
        );
        let cells = |table: String, column: &str| -> Vec<String> {
            let line: &str = table
                .lines()
                .find(|l| l.contains(&format!(" {column} ")))
                .unwrap();
            line.split(['│', '┆'])
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect()
        };
        let described: String = ds.try_describe().unwrap().to_string();
        assert_eq!(
            cells(described.clone(), "one")[1..],
            [
                "1", "5.0000", "NaN", "5.0000", "5.0000", "5.0000", "5.0000", "5.0000"
            ]
        );
        assert_eq!(cells(described.clone(), "all")[1], "0");
        assert_eq!(cells(described, "n")[1..3], ["3", "2.0000"]);
        let info: String = ds.try_info().unwrap().to_string();
        assert_eq!(
            [
                cells(info.clone(), "one")[2].as_str(),
                cells(info, "all")[2].as_str()
            ],
            ["1", "0"]
        );
        // The cached stats skip NaN too, and count it missing (pandas: mean 5, isna().sum() 2).
        assert_eq!(ds.try_numeric_stats("one").unwrap().mean, 5.0);
        let info = ds.try_column_info("one").unwrap();
        assert_eq!((info.null_count, info.missing_count), (0, 2));
    }

    #[test]
    fn a_column_named_count_is_counted() {
        // pd.DataFrame({"count": ["a", "a", "b"]})["count"].value_counts(): a 2, b 1.
        let text: Dataset = Dataset::new(df!("count" => ["a", "a", "b"]).unwrap(), "");
        assert_eq!(text.try_categorical_stats("count").unwrap().mode, "a");
        let counts: Dataset = text.value_counts("count", false);
        assert_eq!(counts.columns(), ["count", "count_"]);
        assert_eq!(counts.to_list("count_"), [2.0, 1.0]);
        let ints: Dataset = Dataset::new(df!("count" => [1i64, 1, 2]).unwrap(), "");
        assert_eq!(
            ints.value_counts("count", false).to_list("count_"),
            [2.0, 1.0]
        );
        assert_eq!(
            ints.value_counts("count", true).to_list("proportion"),
            [2.0 / 3.0, 1.0 / 3.0]
        );
    }

    #[test]
    fn nan_and_null_keys_are_one_duplicate() {
        // pd.DataFrame({"id": [0, 1, 2], "k": [np.nan, None, 1.0]}).drop_duplicates(subset=["k"], keep=...)
        let ds: Dataset = Dataset::new(
            df!("id" => [0i64, 1, 2], "k" => [Some(f64::NAN), None, Some(1.0)]).unwrap(),
            "",
        );
        let first: Dataset = ds.drop_duplicates(&["k"], "first");
        assert_eq!(first.to_list("id"), [0.0, 2.0]);
        assert_eq!(first.dataframe.column("k").unwrap().null_count(), 0); // the kept row keeps its NaN
        assert_eq!(ds.drop_duplicates(&["k"], "last").to_list("id"), [1.0, 2.0]);
        assert_eq!(ds.drop_duplicates(&["k"], "none").to_list("id"), [2.0]);
        assert_eq!(ds.drop_duplicates(&[], "first").columns(), ["id", "k"]);
        // pandas: -0.0 and 0.0 are one key.
        let zeros: Dataset = Dataset::new(
            df!("id" => [0i64, 1, 2], "k" => [-0.0, 0.0, 1.0]).unwrap(),
            "",
        );
        assert_eq!(
            zeros.drop_duplicates(&["k"], "first").to_list("id"),
            [0.0, 2.0]
        );
    }

    #[test]
    fn astype_follows_each_pandas_name() {
        let bools = |d: &Dataset, c: &str| -> Vec<Option<bool>> {
            d.dataframe
                .column(c)
                .unwrap()
                .bool()
                .unwrap()
                .iter()
                .collect()
        };
        // pd.Series(["", "false", "0", None], dtype="str").astype(bool) == [False, True, True, True]
        let ds: Dataset = Dataset::new(
            df!(
                "s" => [Some(""), Some("false"), Some("0"), None],
                "f" => [Some(f64::NAN), Some(0.0), Some(2.0), None],
                "n" => [Some(1i64), None, Some(0), Some(2)],
            )
            .unwrap(),
            "",
        );
        assert_eq!(
            bools(&ds.astype(&[("s", "bool")]), "s"),
            [Some(false), Some(true), Some(true), Some(true)]
        );
        assert_eq!(
            bools(&ds.astype(&[("f", "bool")]), "f"),
            [Some(true), Some(false), Some(true), Some(true)]
        );
        // numpy's int64 holds no missing value; pandas' nullable Int64 keeps it, NaN included.
        assert!(
            ds.try_astype(&[("n", "int64")])
                .unwrap_err()
                .to_string()
                .contains("\"Int64\"")
        );
        assert_eq!(
            ds.astype(&[("n", "Int64")])
                .dataframe
                .column("n")
                .unwrap()
                .null_count(),
            1
        );
        let f: Dataset = Dataset::new(df!("f" => [f64::NAN, 2.0], "i" => [0i64, 2]).unwrap(), "");
        let whole: Dataset = f.astype(&[("f", "Int64")]);
        assert_eq!(
            whole
                .dataframe
                .column("f")
                .unwrap()
                .i64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [None, Some(2)]
        );
        assert!(f.try_astype(&[("f", "int64")]).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "astype""#)));
        assert!(Dataset::new(df!("f" => [1.5]).unwrap(), "").try_astype(&[("f", "Int64")]).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "astype""#)));
        // pd.Series([np.nan, 0.0, 1.0]).astype("boolean") == [<NA>, False, True]; 2 is refused.
        let b: Dataset = Dataset::new(df!("f" => [f64::NAN, 0.0, 1.0]).unwrap(), "");
        assert_eq!(
            bools(&b.astype(&[("f", "boolean")]), "f"),
            [None, Some(false), Some(true)]
        );
        assert!(f.try_astype(&[("i", "boolean")]).is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidOption { option: "astype""#)));
    }
}
