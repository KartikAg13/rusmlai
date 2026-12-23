//! [`Dataset`]: a Polars table and its cached column stats, read with [`read_csv`].
//! Column selection, shape, the pandas-style printouts (`head`, `info`, `describe`) and
//! information gain live here. Charts are in [`crate::plot`].

use std::{fs::File, path::Path, sync::Arc};

use indexmap::IndexMap;
use polars::{
    datatypes::DataType,
    frame::{DataFrame, column::Column},
    io::{
        SerReader, SerWriter,
        csv::{
            read::{CsvParseOptions, CsvReadOptions, NullValues},
            write::CsvWriter,
        },
    },
    lazy::{
        dsl::{DslPlan, Engine, Expr, len, lit, when},
        frame::{IntoLazy, LazyFrame},
    },
};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;

use crate::utils::col;
use crate::{
    dataset::error::DatasetError,
    display::TableView,
    error::OrFatal,
    metadata::{
        Metadata, cache_on,
        constants::{DATASET_CACHE, PLOTS_CACHE},
        dataset::{
            dto::DatasetCacheDTO,
            info::ColumnInfo,
            role::ColumnRole,
            stats::{CategoricalStats, ColumnStats, NumericStats},
        },
        plot::PlotCache,
        utils::{cache_path, file_fingerprint, print_saved, unwrap_f64, write_cache, write_jsonl},
    },
};

pub mod clean;
pub mod error;
pub mod ops;
pub mod read;
pub mod split;

/// Equal-width bins of a numeric column in `information_gain`.
const BINS: i64 = 256;

/// A table plus its cached column stats. (pandas: `DataFrame`)
///
/// [`Dataset::dataframe`] is the Polars table, read-only, so the cached stats always describe
/// it. To change the rows, change a copy with Polars and make a new `Dataset` of it with
/// [`Dataset::new`]. `metadata` holds the stats of every column and the plot cache.
/// [`read_csv`] loads both, and reads the stats from `metadata/` next to the CSV when they are
/// there. `select` and `drop` share the stats with the new `Dataset`, so they copy no numbers.
/// `println!("{ds}")` prints the table like `print(df)` in pandas.
///
/// ```
/// # use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// println!("{ds}"); // shape: (12, 6), then the first and last rows
/// assert!(format!("{ds}").contains("Aarav Shah"));
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// print(ds)
/// assert "Aarav Shah" in str(ds)
/// ```
pub struct Dataset {
    pub(crate) dataframe: DataFrame,
    /// The column stats and the chart cache.
    pub metadata: Metadata,
}

impl std::fmt::Display for Dataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.dataframe, f)
    }
}

impl std::fmt::Debug for Dataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.dataframe, f)
    }
}

impl Dataset {
    /// A `Dataset` from a Polars `DataFrame` you already have. (pandas: `pd.DataFrame(data)`)
    ///
    /// The stats of every column are computed now, and nothing is read from disk. `path` is
    /// the CSV this data belongs to: `metadata()` shows it, charts auto-save in its folder, and
    /// model fits use its model cache. `""` means none, so nothing is written either.
    ///
    /// # Panics
    ///
    /// If Polars cannot compute the stats.
    ///
    /// # Examples
    ///
    /// Basic: a small table built in code:
    /// ```
    /// use rusmlai::prelude::*;
    ///
    /// let frame = df!("x" => [1.0, 2.0, 3.0], "label" => ["a", "b", "a"]).unwrap();
    /// let ds = Dataset::new(frame, "");
    /// assert_eq!(ds.shape(), (3, 2));
    /// ```
    ///
    /// Advanced: the stats are ready at once:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let frame = df!("x" => [1.0, 2.0, 3.0, 10.0]).unwrap();
    /// let ds = Dataset::new(frame, "");
    /// let x = ds.try_numeric_stats("x")?;
    /// assert_eq!((x.mean, x.median), (4.0, 2.5));
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Edge case: a table with no rows gets NaN stats, not a panic:
    /// ```
    /// # use rusmlai::polars::prelude::*;
    /// # use rusmlai::prelude::*;
    /// let frame = df!("x" => Vec::<f64>::new()).unwrap();
    /// let ds = Dataset::new(frame, "");
    /// assert!(ds.try_numeric_stats("x").unwrap().mean.is_nan());
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["a", "b", "a"]})
    /// assert ds.shape == (3, 2)
    /// ```
    #[track_caller]
    pub fn new(dataframe: DataFrame, path: impl AsRef<Path>) -> Self {
        let metadata: Metadata = Metadata::new(&dataframe, path);
        Self {
            dataframe,
            metadata,
        }
    }

    /// [`Dataset::select`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - [`DatasetError::EmptySelect`] when `columns` is empty.
    /// - [`DatasetError::ColumnNotFound`] for an unknown name. The message lists the columns
    ///   that exist.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let scores = ds.try_select(&["cgpa", "passed"])?;
    /// assert_eq!(scores.columns(), ["cgpa", "passed"]);
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: a name from user input, with the error handled:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// match ds.try_select(&["grade"]) {
    ///     Err(DatasetError::ColumnNotFound { available, .. }) => assert!(available.contains("cgpa")),
    ///     _ => unreachable!(),
    /// }
    /// ```
    ///
    /// Edge case: an empty list is an error, not an empty table:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!(matches!(ds.try_select(&[]), Err(DatasetError::EmptySelect)));
    /// ```
    pub fn try_select(&self, columns: &[&str]) -> Result<Dataset, DatasetError> {
        if columns.is_empty() {
            return Err(DatasetError::EmptySelect);
        }
        let picked: Vec<Column> = columns
            .iter()
            .map(|name| self.column(name).cloned())
            .collect::<Result<Vec<Column>, DatasetError>>()?;
        Ok(Self {
            dataframe: DataFrame::new(self.dataframe.height(), picked)?,
            metadata: self.metadata.select(columns),
        })
    }

    /// [`Dataset::drop`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - [`DatasetError::ColumnNotFound`] for an unknown name.
    /// - [`DatasetError::EmptySelect`] when every column is dropped.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let features = ds.try_drop(&["id", "name"])?;
    /// assert_eq!(features.columns(), ["age", "cgpa", "batch", "passed"]);
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: an empty list keeps every column:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.try_drop(&[])?.columns(), ds.columns());
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Edge case: a typo is an error, not a silent no-op (pandas `errors="raise"`):
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!(matches!(ds.try_drop(&["nmae"]), Err(DatasetError::ColumnNotFound { .. })));
    /// ```
    pub fn try_drop(&self, columns: &[&str]) -> Result<Dataset, DatasetError> {
        for column in columns {
            self.try_column_info(column)?;
        }

        let remaining: Vec<&str> = self
            .metadata
            .dataset_cache
            .columns
            .keys()
            .map(String::as_str)
            .filter(|name| !columns.contains(name))
            .collect();

        self.try_select(&remaining)
    }

    /// A column's dtype, null count and stats, as cached.
    ///
    /// # Errors
    ///
    /// [`DatasetError::ColumnNotFound`] for an unknown name.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let age = ds.try_column_info("age")?;
    /// assert_eq!(age.null_count, 1);
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: branch on the dtype:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let numeric: Vec<String> = ds
    ///     .columns()
    ///     .into_iter()
    ///     .filter(|c| ds.try_column_info(c).is_ok_and(|info| info.dtype.is_numeric()))
    ///     .collect();
    /// assert_eq!(numeric, ["id", "age", "cgpa"]);
    /// ```
    ///
    /// Edge case: names are case-sensitive:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!(ds.try_column_info("Age").is_err());
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds["age"].isna().sum() == 1
    /// assert ds.select_dtypes("number").columns.tolist() == ["id", "age", "cgpa"]
    /// ```
    pub fn try_column_info(&self, column_name: &str) -> Result<&ColumnInfo, DatasetError> {
        match self
            .metadata
            .dataset_cache
            .columns
            .get(column_name)
            .map(|c| c.as_ref())
        {
            Some(c) => Ok(c),
            None => Err(DatasetError::ColumnNotFound {
                requested: column_name.to_string(),
                available: self.columns().join(","),
            }),
        }
    }

    /// What `column` is for ([`ColumnRole`]): `fit` leaves out identifiers and constants, with
    /// a warning that names them. `read_csv` decides it from the stats; computes the column's
    /// stats first when they are missing.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.role("id"), ColumnRole::Identifier);
    /// assert_eq!(ds.role("age"), ColumnRole::Feature);
    /// // The two sides of a split keep the roles of the whole table.
    /// let (train, _) = train_test_split(&ds, 0.25, 42, "");
    /// assert_eq!(train.role("id"), ColumnRole::Identifier);
    /// ```
    ///
    /// Python has no column roles: you drop such columns yourself, `ds.drop(columns=["id"])`.
    #[track_caller]
    pub fn role(&self, column: &str) -> ColumnRole {
        self.try_role(column).or_fatal()
    }

    /// [`Dataset::role`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// [`DatasetError::ColumnNotFound`] when there is no such column.
    pub fn try_role(&self, column: &str) -> Result<ColumnRole, DatasetError> {
        let info: &ColumnInfo = self.try_column_info(column)?;
        if info.role.get().is_none() && info.stats.get().is_none() {
            info.ensure_stats(self.column(column)?)?;
        }
        Ok(info.role())
    }

    /// Sets what `column` is for, in place of the role `read_csv` found. Only this dataset
    /// changes (its splits and `to_csv` keep it); the table it came from keeps its own.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let mut ds = read_csv("tests/fixtures/data/students.csv").select(&["id", "age", "cgpa"]);
    /// ds.set_role("id", ColumnRole::Feature); // learn from the id after all
    /// assert_eq!(ds.role("id"), ColumnRole::Feature);
    /// ds.set_role("age", ColumnRole::Identifier); // and leave age out of every fit
    /// assert_eq!(ds.role("age"), ColumnRole::Identifier);
    /// assert_eq!(read_csv("tests/fixtures/data/students.csv").role("id"), ColumnRole::Identifier);
    /// ```
    ///
    /// Python has no column roles: you choose the feature columns yourself, `ds[["id", "cgpa"]]`.
    #[track_caller]
    pub fn set_role(&mut self, column: &str, role: ColumnRole) {
        self.try_set_role(column, role).or_fatal()
    }

    /// [`Dataset::set_role`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// [`DatasetError::ColumnNotFound`] when there is no such column.
    pub fn try_set_role(&mut self, column: &str, role: ColumnRole) -> Result<(), DatasetError> {
        let info: ColumnInfo = ColumnInfo {
            chosen: true,
            ..self.try_column_info(column)?.with_role(Some(role))
        };
        // `insert` on a key that is there keeps its place in the column order.
        self.metadata
            .dataset_cache
            .columns
            .insert(column.to_string(), Arc::new(info));
        Ok(())
    }

    /// Writes the table to a CSV file at `path` (tabs for a `.tsv`) and makes that file this
    /// dataset's: its stats and an empty chart cache are written next to it, in `metadata/`,
    /// so the next `read_csv` of it computes nothing. From then on its charts and models are
    /// cached next to the new file. Roles set with [`Dataset::set_role`] are kept.
    /// (pandas: `df.to_csv(path, index=False)`)
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let dir = std::env::temp_dir().join("rusmlai-doc-to-csv");
    /// std::fs::create_dir_all(&dir).unwrap();
    /// let mut ds = read_csv("tests/fixtures/data/students.csv").drop(&["name"]);
    /// let path = dir.join("students-clean.csv");
    /// ds.to_csv(&path);
    /// assert!(dir.join("metadata/students-clean.json").is_file());
    /// let back = read_csv(&path); // reads the stats back: nothing to compute
    /// assert_eq!(back.shape(), ds.shape());
    /// assert_eq!(back.try_numeric_stats("cgpa").unwrap().median, 7.4);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import os
    /// import tempfile
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").drop(columns=["name"])
    /// path = os.path.join(tempfile.gettempdir(), "rusmlai-doc-to-csv", "students-clean.csv")
    /// os.makedirs(os.path.dirname(path), exist_ok=True)
    /// ds.to_csv(path, index=False)
    /// back = pd.read_csv(path)
    /// assert back.shape == ds.shape
    /// assert back["cgpa"].median() == 7.4
    /// ```
    #[track_caller]
    pub fn to_csv(&mut self, path: impl AsRef<Path>) {
        self.try_to_csv(path).or_fatal()
    }

    /// [`Dataset::to_csv`] that returns an error instead of panicking. A cache file that
    /// can't be written is only a warning.
    ///
    /// # Errors
    ///
    /// [`DatasetError::Write`] when the CSV can't be written, [`DatasetError::Polars`] when
    /// Polars fails.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let mut ds = read_csv("tests/fixtures/data/students.csv");
    /// let path = std::env::temp_dir().join("rusmlai-doc-no-such-folder").join("out.csv");
    /// assert!(matches!(ds.try_to_csv(&path), Err(DatasetError::Write { .. })));
    /// ```
    pub fn try_to_csv(&mut self, path: impl AsRef<Path>) -> Result<(), DatasetError> {
        let path: &Path = path.as_ref();
        let failed = |e: &dyn std::fmt::Display| DatasetError::Write {
            path: path.display().to_string(),
            reason: e.to_string(),
        };
        // No column is a blank line, which reads back as no table: never replace a file with it.
        if self.dataframe.width() == 0 {
            return Err(failed(&"the table has no columns"));
        }
        self.try_fill_stats()?;
        let tab: bool = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("tsv"));
        // Polars writes no date or time type to CSV: they go out as ISO text, like pandas.
        let mut frame: DataFrame = self.dataframe.clone();
        for name in self.columns() {
            // `Dataset::column` compares names (Polars' name index can miss in a notebook).
            let dtype: &DataType = self.column(&name)?.dtype();
            if dtype.is_temporal() {
                let mut text: Column = crate::utils::as_text(self.column(&name)?)?;
                // A zone's time as its UTC instant, marked so pandas reads it back as that time.
                if matches!(dtype, DataType::Datetime(_, Some(_))) {
                    let marked: Vec<Option<String>> = text
                        .str()?
                        .iter()
                        .map(|v| v.map(|v| format!("{v}+00:00")))
                        .collect();
                    text = Column::new(name.as_str().into(), marked);
                }
                frame.with_column(text)?;
            }
        }
        // A temp file renamed over `path`: a write that fails (a Binary column) keeps the old file.
        // A link the user names is followed, as `File::create` would (and `Model::save` does).
        let target: std::path::PathBuf =
            std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        crate::metadata::utils::replace_file(&target, |file: &mut File| {
            // One column: a null would be a blank line, which pandas skips. `""` is a missing value
            // to both readers, and a line of its own.
            let null: &str = if frame.width() == 1 { "\"\"" } else { "" };
            CsvWriter::new(&mut *file)
                .include_header(true)
                .with_separator(if tab { b'\t' } else { b',' })
                .with_null_value(null.into())
                .finish(&mut frame)
                .map_err(std::io::Error::other)?;
            file.sync_all()
        })
        .map_err(|e| failed(&e))?;
        self.metadata.filepath = Some(path.as_os_str().to_os_string());
        self.metadata.plot_cache = PlotCache::default();
        if !cache_on() {
            return Ok(());
        }
        // What `read_csv` will make of the file, all of it: a column it reads back as another
        // type or with other nulls (a date, "NA" text) keeps no stats there, and gets them on
        // first use. A table of plain numbers and booleans reads back as it is, so only another
        // table is read again.
        let columns: IndexMap<String, Arc<ColumnInfo>> = if self.reads_back_as_is() {
            // The name read_csv gives it: a blank header reads back as "Unnamed: 0".
            let named: Vec<String> = (self.columns().into_iter().enumerate())
                .map(|(i, name)| {
                    if name.is_empty() {
                        format!("Unnamed: {i}")
                    } else {
                        name
                    }
                })
                .collect();
            let infos = self.metadata.dataset_cache.columns.values().map(Arc::clone);
            read::unique_names(named).into_iter().zip(infos).collect()
        } else {
            // A file read_csv can't read back (no column at all) gets no cache.
            let Ok(read_back) = csv_frame(path) else {
                return Ok(());
            };
            // A row of only spaces is a blank line to read_csv (and to pandas, which writes it
            // so too): the stats of this table would not be the file's.
            if read_back.height() != self.height() {
                crate::error::warn(format_args!(
                    "{} reads back with {} rows, not {}: a row of only spaces or tabs is a blank line to read_csv",
                    path.display(),
                    read_back.height(),
                    self.height()
                ));
                return Ok(());
            }
            (self.metadata.dataset_cache.columns.iter())
                .zip(read_back.columns())
                .map(|((_, info), back)| {
                    let kept: Arc<ColumnInfo> =
                        match back.dtype() == &info.dtype && back.null_count() == info.null_count {
                            true => Arc::clone(info),
                            false => Arc::new(ColumnInfo::new(back).with_role_of(info)),
                        };
                    (back.name().to_string(), kept)
                })
                .collect()
        };
        let fingerprint: (u64, u64) = file_fingerprint(path).map_err(|e| failed(&e))?;
        let stats_path = cache_path(path, DATASET_CACHE);
        let json: Vec<u8> = serde_json::to_vec_pretty(&DatasetCacheDTO::new(fingerprint, &columns))
            .map_err(|e| failed(&e))?;
        match write_cache(&stats_path, &json) {
            Ok(()) => print_saved(&stats_path),
            Err(e) => crate::error::warn(format_args!(
                "could not write {}: {e}",
                stats_path.display()
            )),
        }
        let plots_path = cache_path(path, PLOTS_CACHE);
        match write_jsonl::<()>(&plots_path, fingerprint, &[]) {
            Ok(()) => {
                (
                    self.metadata.plot_cache.file,
                    self.metadata.plot_cache.fingerprint,
                ) = (Some(plots_path), fingerprint)
            }
            Err(e) => crate::error::warn(format_args!(
                "could not write {}: {e}",
                plots_path.display()
            )),
        }
        Ok(())
    }

    /// Whether `read_csv` reads this table back with each column's own type and nulls, without
    /// reading the file: every column is whole numbers, finite floats or booleans, with a value
    /// in it, and a one-column table has no null (that row would be an empty line).
    fn reads_back_as_is(&self) -> bool {
        let rows: usize = self.height();
        let plain = |info: &ColumnInfo| {
            let kind: bool = match (&info.dtype, info.stats.get()) {
                (DataType::Int64 | DataType::Boolean, _) => true,
                (DataType::Float64, Some(ColumnStats::Numeric(n))) => {
                    n.min.is_finite() && n.max.is_finite()
                }
                _ => false,
            };
            kind && info.null_count < rows
                && info.missing_count == info.null_count
                && (self.width() > 1 || info.null_count == 0)
        };
        // A lone header of spaces is a blank line, which the read skips: the first row
        // becomes the header.
        let blank = |name: &str| self.width() == 1 && name.trim_matches([' ', '\t']).is_empty();
        rows > 0
            && self
                .metadata
                .dataset_cache
                .columns
                .iter()
                .all(|(name, info)| plain(info) && !blank(name))
    }

    /// Mean, median, std, variance, min, max and quartiles of a number column.
    /// (pandas: `df[col].describe()`)
    ///
    /// Read from the cache, so it costs nothing after `read_csv`. Nulls are left out, std and
    /// variance use `ddof = 1` like pandas, and the quartiles are linear like
    /// `np.quantile`.
    ///
    /// # Errors
    ///
    /// - [`DatasetError::ColumnNotFound`] for an unknown name.
    /// - [`DatasetError::ColumnNotNumeric`] for a text or true/false column.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let age = ds.try_numeric_stats("age")?;
    /// assert_eq!((age.min, age.median, age.max), (19.0, 21.0, 24.0));
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: an interquartile-range outlier rule:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let cgpa = ds.try_numeric_stats("cgpa")?;
    /// let iqr: f64 = cgpa.quantile_75 - cgpa.quantile_25;
    /// let (low, high) = (cgpa.quantile_25 - 1.5 * iqr, cgpa.quantile_75 + 1.5 * iqr);
    /// assert!(low < cgpa.min && cgpa.max < high); // no outliers here
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Edge case: a text column is an error that names its dtype:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let err = ds.try_numeric_stats("batch").unwrap_err();
    /// assert_eq!(err.to_string(), "column 'batch' is not numeric (found str)");
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// age = ds["age"]
    /// assert (age.min(), age.median(), age.max()) == (19.0, 21.0, 24.0)
    ///
    /// cgpa = ds["cgpa"]
    /// q25, q75 = cgpa.quantile([0.25, 0.75])
    /// iqr = q75 - q25
    /// assert q25 - 1.5 * iqr < cgpa.min() and cgpa.max() < q75 + 1.5 * iqr  # no outliers here
    /// ```
    pub fn try_numeric_stats(&self, column_name: &str) -> Result<&NumericStats, DatasetError> {
        let (info, stats): (&ColumnInfo, &ColumnStats) = self.try_stats(column_name)?;
        match stats {
            ColumnStats::Categorical(_) => Err(DatasetError::ColumnNotNumeric {
                column: column_name.to_string(),
                actual_dtype: info.dtype.to_string(),
            }),
            ColumnStats::Numeric(n) => Ok(n),
        }
    }

    /// Mean, std, variance, min and max of a number column: its cached stats when it has them,
    /// else only those five, computed now and not stored (median and quartiles NaN), so a fit
    /// that needs no more makes no sorts and the cache stays whole. Errors as
    /// [`Dataset::try_numeric_stats`]: a column that is no number gets its stats, and the error.
    pub(crate) fn try_spread(&self, column_name: &str) -> Result<NumericStats, DatasetError> {
        let info: &ColumnInfo = self.try_column_info(column_name)?;
        match info.stats.get() {
            None if info.dtype.is_numeric() => {
                Ok(NumericStats::moments_only(self.column(column_name)?)?)
            }
            _ => self.try_numeric_stats(column_name).cloned(),
        }
    }

    /// Value counts, unique count, mode and entropy of a text or true/false column.
    /// (pandas: `df[col].value_counts()`)
    ///
    /// Categories are sorted by count, most common first, and ties sort by name, so the mode
    /// is the same on every run. Nulls are not a category. Entropy is in nats, like
    /// `scipy.stats.entropy` of the counts.
    ///
    /// # Errors
    ///
    /// - [`DatasetError::ColumnNotFound`] for an unknown name.
    /// - [`DatasetError::ColumnNotCategorical`] for a number column.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let passed = ds.try_categorical_stats("passed")?;
    /// assert_eq!(passed.categories, [("true".to_string(), 8), ("false".to_string(), 4)]);
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: three batches of four rows: a tie, broken by name, and the largest entropy:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let batch = ds.try_categorical_stats("batch")?;
    /// assert_eq!((batch.mode.as_str(), batch.unique_count), ("B13", 3));
    /// assert!((batch.entropy - 3f64.ln()).abs() < 1e-12);
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Edge case: a null name is left out, so 11 names are counted from 12 rows:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let name = ds.try_categorical_stats("name")?;
    /// assert_eq!(name.unique_count, 11);
    /// assert!(name.categories.iter().any(|(n, _)| n == "Zoë Müller"));
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Error: a number column has no categories:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!(matches!(ds.try_categorical_stats("cgpa"), Err(DatasetError::ColumnNotCategorical { .. })));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds["passed"].value_counts().to_dict() == {True: 8, False: 4}
    /// assert ds["batch"].mode()[0] == "B13"  # pandas also breaks ties by name
    /// assert ds["name"].nunique() == 11  # the null is left out, as in rusmlai
    /// ```
    pub fn try_categorical_stats(
        &self,
        column_name: &str,
    ) -> Result<&CategoricalStats, DatasetError> {
        let (info, stats): (&ColumnInfo, &ColumnStats) = self.try_stats(column_name)?;
        match stats {
            ColumnStats::Numeric(_) => Err(DatasetError::ColumnNotCategorical {
                column: column_name.to_string(),
                actual_dtype: info.dtype.to_string(),
            }),
            ColumnStats::Categorical(c) => Ok(c),
        }
    }

    /// The column's info and stats; stats that aren't there yet are computed now.
    pub fn try_stats(
        &self,
        column_name: &str,
    ) -> Result<(&ColumnInfo, &ColumnStats), DatasetError> {
        let info: &ColumnInfo = self.try_column_info(column_name)?;
        let stats: &ColumnStats = match info.stats.get() {
            Some(stats) => stats,
            None => info.ensure_stats(self.column(column_name)?)?,
        };
        Ok((info, stats))
    }

    /// Computes the stats that are still missing (the columns a transform made), in one pass
    /// for all of them.
    pub(crate) fn try_fill_stats(&self) -> Result<(), DatasetError> {
        self.fill_stats(|_| true)
    }

    /// [`Dataset::try_fill_stats`] for a caller that reads only roles (a fit, a split): a
    /// column that carries one, from a split or a filter, needs no pass. A float column is a
    /// constant or a feature, which its min and max tell: its role is set from those, and its
    /// stats (the sorts of the quartiles) stay for whoever reads them.
    pub(crate) fn try_fill_roles(&self) -> Result<(), DatasetError> {
        let floats = self
            .dataframe
            .columns()
            .par_iter()
            .filter(|c| c.dtype().is_float());
        THREAD_POOL.install(|| {
            floats.try_for_each(|column| -> Result<(), DatasetError> {
                let info: &ColumnInfo = self.try_column_info(column.name().as_str())?;
                if info.role.get().is_none() {
                    info.fill_float_role(column)?;
                }
                Ok(())
            })
        })?;
        self.fill_stats(|info| info.role.get().is_none())
    }

    /// [`Dataset::try_fill_stats`] for the number columns only: a chart of numbers needs no
    /// value counts of the text ones.
    pub(crate) fn try_fill_numeric_stats(&self) -> Result<(), DatasetError> {
        self.fill_stats(|info| info.dtype.is_numeric())
    }

    /// Whether `column` holds numbers, from its dtype: no stats pass, so a text column is not counted.
    pub(crate) fn is_number_column(&self, column: &str) -> bool {
        self.try_column_info(column)
            .is_ok_and(|info| info.dtype.is_numeric())
    }

    fn fill_stats(&self, wanted: impl Fn(&ColumnInfo) -> bool) -> Result<(), DatasetError> {
        let missing: Vec<Column> = self
            .dataframe
            .columns()
            .iter()
            .filter(|column| {
                self.try_column_info(column.name().as_str())
                    .is_ok_and(|info| info.stats.get().is_none() && wanted(info))
            })
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let frame: DataFrame = DataFrame::new(self.dataframe.height(), missing)?;
        let stats: Vec<ColumnStats> = ColumnStats::compute_stats(&frame)?;
        for (column, stats) in frame.columns().iter().zip(stats) {
            self.try_column_info(column.name().as_str())?
                .fill(column, stats);
        }
        Ok(())
    }

    /// A column as a group-by key: text as it is, a number as its bin among `BINS` equal bins
    /// between its finite min and max. NaN and ±inf become null, so they are left out.
    fn try_key(&self, column: &str) -> Result<Expr, DatasetError> {
        let stats: &NumericStats = match self.try_numeric_stats(column) {
            Ok(stats) => stats,
            // A time counts by its integer: Polars' streaming group_by on a duration of 40 rows
            // or more panics (`time_keys`).
            Err(DatasetError::ColumnNotNumeric { .. })
                if self.column(column)?.dtype().is_temporal() =>
            {
                return Ok(col(column).to_physical());
            }
            Err(DatasetError::ColumnNotNumeric { .. }) => return Ok(col(column)),
            Err(e) => return Err(e),
        };
        // The cached min and max keep ±inf; the bins need the finite ones.
        let (lo, hi): (f64, f64) = if stats.min.is_finite() && stats.max.is_finite() {
            (stats.min, stats.max)
        } else {
            let edges: DataFrame = self
                .dataframe
                .clone()
                .lazy()
                .select([col(column).cast(DataType::Float64)])
                .filter(col(column).is_finite())
                .select([col(column).min().alias("lo"), col(column).max().alias("hi")])
                .collect()?;
            (unwrap_f64(&edges, "lo")?, unwrap_f64(&edges, "hi")?)
        };
        // Halved, which is exact, so [-1e308, 1e308] spans 1e308, not inf, and [0, 1e-15]
        // keeps its own span; a constant column: every value in bin 0.
        // A span below 1e-250 ([0, 5e-324], whose half rounds to 0) goes up by 2^600 instead,
        // exact for values that small; Polars divides by a scalar as a product with its inverse.
        let tiny: bool = hi > lo && hi * 0.5 - lo * 0.5 < 1e-250;
        let (scale, offset): (f64, f64) = if tiny {
            (2f64.powi(600), lo * 2f64.powi(600))
        } else {
            (0.5, lo * 0.5)
        };
        let half: f64 = match () {
            _ if tiny => (hi - lo) * 2f64.powi(600),
            _ if hi > lo => hi * 0.5 - lo * 0.5,
            _ => 1.0,
        };
        let bin: Expr = ((col(column).cast(DataType::Float64) * lit(scale) - lit(offset))
            / lit(half)
            * lit(BINS as f64))
        .cast(DataType::Int64);
        Ok(when(bin.clone().gt(lit(BINS - 1)))
            .then(lit(BINS - 1))
            .otherwise(bin))
    }

    /// [`Dataset::information_gain`] that returns an error instead of panicking.
    ///
    /// One Polars run does the counting: for each column, one group-by of (column, target),
    /// then the two single-column counts from that small table.
    /// gain = H(column) + H(target) - H(both). Nothing is cached, so each call counts again.
    ///
    /// # Errors
    ///
    /// [`DatasetError::ColumnNotFound`] when `target` doesn't exist.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let gains = ds.select(&["cgpa", "batch", "passed"]).try_information_gain("passed")?;
    /// assert_eq!(gains[0].0, "cgpa");
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Advanced: keep the columns that carry at least 0.1 nats:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").drop(&["id", "name"]);
    /// let useful: Vec<String> = ds
    ///     .try_information_gain("passed")?
    ///     .into_iter()
    ///     .filter(|(_, gain)| *gain >= 0.1)
    ///     .map(|(column, _)| column)
    ///     .collect();
    /// assert!(useful.contains(&"cgpa".to_string()));
    /// # Ok::<(), DatasetError>(())
    /// ```
    ///
    /// Edge case: a target that doesn't exist:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert!(matches!(
    ///     ds.try_information_gain("grade"),
    ///     Err(DatasetError::ColumnNotFound { .. })
    /// ));
    /// ```
    pub fn try_information_gain(&self, target: &str) -> Result<Vec<(String, f64)>, DatasetError> {
        let y: Expr = self.try_key(target)?;
        let features: Vec<String> = self.columns().into_iter().filter(|c| c != target).collect();
        let lazy: LazyFrame = self.dataframe.clone().lazy();
        let mut plans: Vec<DslPlan> = Vec::with_capacity(features.len() * 3);
        for feature in &features {
            let joint: LazyFrame = lazy
                .clone()
                .select([self.try_key(feature)?.alias("x"), y.clone().alias("y")])
                .drop_nulls(None)
                .group_by([col("x"), col("y")])
                .agg([len().alias("n")])
                .cache();
            for key in ["x", "y"] {
                plans.push(
                    joint
                        .clone()
                        .group_by([col(key)])
                        .agg([col("n").sum()])
                        .logical_plan,
                );
            }
            plans.push(joint.logical_plan);
        }
        let counts: Vec<DataFrame> = LazyFrame::collect_all_with_engine(
            plans,
            Engine::Auto,
            lazy.get_current_optimizations(),
        )?;
        let mut gains: Vec<(String, f64)> = features
            .into_iter()
            .zip(counts.chunks(3))
            .map(|(feature, c)| {
                let gain: f64 = entropy(&c[0])? + entropy(&c[1])? - entropy(&c[2])?;
                Ok((feature, gain.max(0.0))) // rounding can leave -1e-16 for unrelated columns
            })
            .collect::<Result<_, DatasetError>>()?;
        gains.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(gains)
    }

    /// A column found by comparing names, not through Polars' name index. evcxr builds each
    /// notebook cell with its own copy of Polars, and an index made by the cell that read the
    /// table gives wrong answers in later cells ("not found" for a column that exists).
    pub(crate) fn column(&self, name: &str) -> Result<&Column, DatasetError> {
        self.dataframe
            .columns()
            .iter()
            .find(|column| column.name().as_str() == name)
            .ok_or_else(|| DatasetError::ColumnNotFound {
                requested: name.to_string(),
                available: self.columns().join(","),
            })
    }

    /// Prints every cached stat of every column in one table: dtype, nulls, mean / median /
    /// mode, min / max, std / variance, quartiles, and the top 3 categories.
    ///
    /// Prints HTML in an evcxr notebook and text elsewhere. Identifier columns (see
    /// [`ColumnRole`]) are left out; `skip_columns` leaves more out, for example a long
    /// free-text column. The table itself, for tests, is
    /// `ds.metadata.try_metadata(skip)`.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.metadata(&[]);
    /// ```
    ///
    /// Advanced: leave the id and name columns out:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.metadata(&["id", "name"]);
    /// let table: String = ds.metadata.try_metadata(&["id", "name"]).to_string();
    /// assert!(table.contains("cgpa") && !table.contains("Zoë"));
    /// ```
    #[track_caller]
    pub fn metadata(&self, skip_columns: &[&str]) {
        self.try_fill_stats().or_fatal(); // a transformed column has no stats until asked
        self.metadata.try_metadata(skip_columns).show()
    }

    /// Prints each column's position, name, non-null count and dtype. NaN counts as missing,
    /// as in pandas. (pandas: `df.info()`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.info();
    /// assert!(ds.metadata.try_info().to_string().contains("12 rows x 6 columns"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// ds.info()
    /// ```
    #[track_caller]
    pub fn info(&self) {
        self.try_info().or_fatal().show()
    }

    /// The table [`Dataset::info`] prints.
    pub fn try_info(&self) -> Result<TableView, DatasetError> {
        self.try_fill_stats()?; // the roles it shows come with the stats
        Ok(self.metadata.try_info())
    }

    /// Prints count, mean, std, min, quartiles and max of every number column except the
    /// identifiers (see [`ColumnRole`]), skipping NaN as pandas does. (pandas: `df.describe()`,
    /// which keeps them)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.describe();
    /// let table: String = ds.metadata.try_describe().to_string();
    /// assert!(!table.contains("batch")); // text: left out
    /// assert!(!table.contains("id")); // an identifier: left out
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// table = ds.drop(columns=["id"]).describe()  # pandas keeps ids; drop them by hand
    /// assert "batch" not in table.columns  # text: left out
    /// assert "id" not in table.columns
    /// ```
    #[track_caller]
    pub fn describe(&self) {
        self.try_describe().or_fatal().show()
    }

    /// The table [`Dataset::describe`] prints.
    pub fn try_describe(&self) -> Result<TableView, DatasetError> {
        self.try_fill_stats()?; // a transformed column has no stats until asked
        Ok(self.metadata.try_describe())
    }

    /// (rows, columns). (pandas: `df.shape`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// assert_eq!(read_csv("tests/fixtures/data/students.csv").shape(), (12, 6));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.shape == (12, 6)
    /// ```
    pub fn shape(&self) -> (usize, usize) {
        (self.metadata.height, self.metadata.width)
    }

    /// The number of rows. (pandas: `len(df)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// assert_eq!(read_csv("tests/fixtures/data/students.csv").height(), 12);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert len(ds) == 12
    /// ```
    pub fn height(&self) -> usize {
        self.metadata.height
    }

    /// The number of columns. (pandas: `len(df.columns)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// assert_eq!(read_csv("tests/fixtures/data/students.csv").width(), 6);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.shape[1] == 6
    /// ```
    pub fn width(&self) -> usize {
        self.metadata.width
    }

    /// Prints the first `n` rows. (pandas: `df.head(n)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// read_csv("tests/fixtures/data/students.csv").head(5);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// print(ds.head(5))
    /// ```
    pub fn head(&self, n: usize) {
        frame_view(&self.dataframe.head(Some(n))).show()
    }

    /// Prints the last `n` rows. (pandas: `df.tail(n)`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// read_csv("tests/fixtures/data/students.csv").tail(3);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// print(ds.tail(3))
    /// ```
    pub fn tail(&self, n: usize) {
        frame_view(&self.dataframe.tail(Some(n))).show()
    }

    /// The column names, in order. (pandas: `df.columns`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.columns(), ["id", "name", "age", "cgpa", "batch", "passed"]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.columns.tolist() == ["id", "name", "age", "cgpa", "batch", "passed"]
    /// ```
    pub fn columns(&self) -> Vec<String> {
        self.metadata
            .dataset_cache
            .columns
            .keys()
            .cloned()
            .collect()
    }

    /// The Polars dtype of each column, in order. (pandas: `df.dtypes`)
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.dtypes(), ["i64", "str", "i64", "f64", "str", "bool"]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// # pandas makes `age` float64 because it has a null; rusmlai keeps i64 and the null.
    /// assert ds.dtypes.astype(str).tolist() == ["int64", "str", "float64", "float64", "str", "bool"]
    /// ```
    pub fn dtypes(&self) -> Vec<String> {
        self.metadata
            .dataset_cache
            .columns
            .values()
            .map(|info| info.dtype.to_string())
            .collect()
    }

    /// The Polars table, to read or to copy for Polars operations that rusmlai doesn't have.
    /// It is read-only, so the cached stats stay true; make a new `Dataset` of a changed copy.
    ///
    /// ```
    /// use rusmlai::{polars::prelude::*, prelude::*};
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let passed: DataFrame = ds.dataframe().clone().lazy().filter(col("passed")).collect().unwrap();
    /// let ds = Dataset::new(passed, "tests/fixtures/data/students.csv");
    /// assert_eq!(ds.height(), 8);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert len(ds[ds["passed"]]) == 8
    /// ```
    pub fn dataframe(&self) -> &DataFrame {
        &self.dataframe
    }

    /// The Polars table, without the stats.
    pub fn into_dataframe(self) -> DataFrame {
        self.dataframe
    }

    /// A `Dataset` from a table and metadata computed before, for the benches, which time one
    /// step without recomputing the stats. `metadata` must describe `dataframe`.
    #[doc(hidden)]
    pub fn from_parts(dataframe: DataFrame, metadata: Metadata) -> Self {
        Self {
            dataframe,
            metadata,
        }
    }

    /// `self` with no cached stats for `column`, for the benches: a fit then finds that
    /// target's classes (or mean) inside their timing, as scikit-learn's does.
    #[doc(hidden)]
    #[track_caller]
    pub fn without_stats(mut self, column: &str) -> Self {
        let info: ColumnInfo = ColumnInfo::new(self.column(column).or_fatal());
        self.metadata
            .dataset_cache
            .columns
            .insert(column.to_string(), Arc::new(info));
        self
    }

    /// [`Dataset::to_list`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - [`DatasetError::ColumnNotFound`] for an unknown name.
    /// - [`DatasetError::ColumnNotNumeric`] for a text column.
    pub fn try_to_list(&self, column: &str) -> Result<Vec<f64>, DatasetError> {
        let values: &Column = self.column(column)?;
        if !(values.dtype().is_primitive_numeric() || values.dtype() == &DataType::Boolean) {
            return Err(DatasetError::ColumnNotNumeric {
                column: column.into(),
                actual_dtype: values.dtype().to_string(),
            });
        }
        let floats: Column = values.cast(&DataType::Float64)?;
        Ok(floats
            .f64()?
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect())
    }

    /// The values of a number or true/false column as `f64`, in row order. A null becomes NaN,
    /// and `true` / `false` become 1 / 0. (pandas: `df[col].to_list()`)
    ///
    /// # Panics
    ///
    /// For an unknown or text column. [`Dataset::try_to_list`] returns these as errors.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let cgpa: Vec<f64> = ds.to_list("cgpa");
    /// assert_eq!(cgpa[..3], [8.1, 7.4, 6.2]);
    /// assert!(cgpa[5].is_nan()); // the null
    /// ```
    ///
    /// Edge case: a text column has no numbers:
    /// ```should_panic
    /// # use rusmlai::prelude::*;
    /// read_csv("tests/fixtures/data/students.csv").to_list("batch"); // panics: column 'batch' is not numeric (found str)
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import math
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// cgpa = ds["cgpa"].to_list()
    /// assert cgpa[:3] == [8.1, 7.4, 6.2]
    /// assert math.isnan(cgpa[5])
    /// ```
    #[track_caller]
    pub fn to_list(&self, column: &str) -> Vec<f64> {
        self.try_to_list(column).or_fatal()
    }

    /// A new `Dataset` with these columns, in this order. (pandas: `df[["a", "b"]]`)
    ///
    /// The stats and the plot cache are shared with `self`, so nothing is computed again.
    ///
    /// # Panics
    ///
    /// On an empty list or an unknown column. [`Dataset::try_select`] returns these as errors.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.select(&["cgpa", "age"]).columns(), ["cgpa", "age"]);
    /// ```
    ///
    /// Advanced: the stats are the same objects, not copies:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let small = ds.select(&["cgpa"]);
    /// let (a, b) = (&ds.metadata.dataset_cache.columns["cgpa"], &small.metadata.dataset_cache.columns["cgpa"]);
    /// assert!(std::sync::Arc::ptr_eq(a, b));
    /// ```
    ///
    /// Edge case: an unknown column panics and lists the columns that exist:
    /// ```should_panic
    /// # use rusmlai::prelude::*;
    /// read_csv("tests/fixtures/data/students.csv").select(&["grade"]); // panics, listing the columns
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds[["cgpa", "age"]].columns.tolist() == ["cgpa", "age"]
    /// ```
    #[track_caller]
    pub fn select(&self, columns: &[&str]) -> Dataset {
        self.try_select(columns).or_fatal()
    }

    /// A new `Dataset` without these columns. (pandas: `df.drop(columns=[...])`)
    ///
    /// The other columns keep their order and share their stats with `self`.
    ///
    /// # Panics
    ///
    /// On an unknown column, or when nothing would be left. [`Dataset::try_drop`] returns
    /// these as errors.
    ///
    /// # Examples
    ///
    /// Basic:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// assert_eq!(ds.drop(&["id", "name"]).width(), 4);
    /// ```
    ///
    /// Advanced: features and target, sklearn style:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let x = ds.drop(&["id", "name", "passed"]);
    /// let y = ds.select(&["passed"]);
    /// assert_eq!((x.width(), y.width(), x.height()), (3, 1, 12));
    /// ```
    ///
    /// Edge case: dropping every column panics:
    /// ```should_panic
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.drop(&["id", "name", "age", "cgpa", "batch", "passed"]);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// assert ds.drop(columns=["id", "name"]).shape[1] == 4
    ///
    /// X, y = ds.drop(columns=["id", "name", "passed"]), ds["passed"]  # y is a Series in pandas
    /// assert (X.shape[1], X.shape[0]) == (3, 12)
    /// ```
    #[track_caller]
    pub fn drop(&self, columns: &[&str]) -> Dataset {
        self.try_drop(columns).or_fatal()
    }

    /// How much each column tells about `target`, in nats, highest first: how far the
    /// target's entropy drops once the column is known (information gain, also called mutual
    /// information). (scikit-learn: `mutual_info_score`, or `mutual_info_classif` with
    /// `discrete_features=True`)
    ///
    /// Text and true/false columns are counted as they are. Numbers are cut into 256 equal
    /// bins between their lowest and highest finite value. For each column, rows where it or
    /// the target has no value (null, NaN, ±inf) are left out. A column with a different
    /// value in every row, like an id, scores as high as the target's own entropy, so leave
    /// ids out.
    ///
    /// # Panics
    ///
    /// If `target` doesn't exist. [`Dataset::try_information_gain`] returns it as an error.
    ///
    /// # Examples
    ///
    /// Basic: rank the columns that tell the most about `passed`:
    /// ```
    /// use rusmlai::prelude::*;
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// for (column, gain) in ds.drop(&["id", "name"]).information_gain("passed") {
    ///     println!("{column}: {gain:.3}");
    /// }
    /// ```
    ///
    /// Advanced: an id column tops the list with the target's whole entropy, which is why
    /// ids should be dropped first:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let h: f64 = ds.try_categorical_stats("passed").unwrap().entropy;
    /// let gains = ds.information_gain("passed");
    /// let id: f64 = gains.iter().find(|(c, _)| c == "id").unwrap().1;
    /// assert!((id - h).abs() < 1e-12);
    /// ```
    ///
    /// Edge case: a target that doesn't exist:
    /// ```should_panic
    /// # use rusmlai::prelude::*;
    /// read_csv("tests/fixtures/data/students.csv").information_gain("grade"); // panics: column 'grade' not found
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from sklearn.metrics import mutual_info_score
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// gains = {}
    /// for column in ["age", "cgpa", "batch"]:
    ///     rows = ds[[column, "passed"]].dropna()  # rusmlai leaves out each column's missing rows too
    ///     x = rows[column]
    ///     if x.dtype.kind in "if":
    ///         x = pd.cut(x, 256)  # 256 equal bins, like rusmlai; mutual_info_classif would guess instead
    ///     gains[column] = mutual_info_score(x, rows["passed"])
    /// for column, gain in sorted(gains.items(), key=lambda g: -g[1]):
    ///     print(f"{column}: {gain:.3f}")
    /// ```
    #[track_caller]
    pub fn information_gain(&self, target: &str) -> Vec<(String, f64)> {
        self.try_information_gain(target).or_fatal()
    }
}

/// Entropy of the group sizes in column "n".
fn entropy(counts: &DataFrame) -> Result<f64, DatasetError> {
    let n: Vec<f64> = counts
        .column("n")?
        .cast(&DataType::Float64)?
        .f64()?
        .into_no_null_iter()
        .collect();
    Ok(CategoricalStats::entropy(n.iter().copied()))
}

/// Rows of a (small) frame as a table, with Polars' `shape: (rows, cols)` caption.
fn frame_view(frame: &DataFrame) -> TableView {
    let headers: Vec<String> = frame
        .get_column_names()
        .iter()
        .map(|name| name.to_string())
        .collect();
    let rows: Vec<Vec<String>> = (0..frame.height())
        .map(|i| {
            frame
                .columns()
                .iter()
                .map(|c| c.get(i).map_or("?".into(), |v| v.str_value().into_owned()))
                .collect()
        })
        .collect();
    let caption: String = format!("shape: ({}, {})", frame.height(), frame.width());
    TableView::new(&caption, &headers, &rows)
}

/// Reads a CSV file into a [`Dataset`] and loads or computes its column stats.
/// (pandas: `pd.read_csv`)
///
/// The first read computes the stats of every column and writes them to
/// `metadata/{stem}.json` next to the CSV. Later reads load that file in microseconds, as long
/// as the CSV's size and modification time are unchanged. A stale or broken cache file is
/// computed again, never an error. Each saved file prints `[rusmlai] saved <path>`.
///
/// The cache is trusted like code, because only the size and time are checked. For a folder
/// that came from someone else with its `metadata/`, call
/// [`set_cache(false)`](crate::metadata::set_cache) first.
///
/// # Panics
///
/// If the file doesn't exist or Polars cannot parse it. [`try_read_csv`] returns these as
/// errors.
///
/// # Examples
///
/// Basic:
/// ```
/// use rusmlai::prelude::*;
///
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// assert_eq!(ds.shape(), (12, 6));
/// ```
///
/// Advanced: the second read comes from the cache, with the same stats:
/// ```
/// # use rusmlai::prelude::*;
/// let first = read_csv("tests/fixtures/data/students.csv");
/// let again = read_csv("tests/fixtures/data/students.csv");
/// assert_eq!(
///     first.try_numeric_stats("cgpa").unwrap().median,
///     again.try_numeric_stats("cgpa").unwrap().median,
/// );
/// ```
///
/// Advanced: other options (a separator, some columns, no header row) are Polars' own: read
/// the file through `rusmlai::polars` and make a `Dataset` of the table, under the file's path
/// so charts and models still use its folder:
/// ```
/// use rusmlai::{polars::prelude::*, prelude::*};
/// # let dir = std::env::temp_dir().join("rusmlai-read-options-doc");
/// # std::fs::create_dir_all(&dir).unwrap();
/// let path = dir.join("semi.csv");
/// std::fs::write(&path, "a;b\n1;2\n").unwrap();
/// let frame: DataFrame = CsvReadOptions::default()
///     .with_parse_options(CsvParseOptions::default().with_separator(b';'))
///     .try_into_reader_with_file_path(Some(path.clone()))?
///     .finish()?;
/// let ds = Dataset::new(frame, &path);
/// assert_eq!(ds.columns(), ["a", "b"]);
/// # Ok::<(), PolarsError>(())
/// ```
///
/// A `.tsv` file is read with tabs (pandas: `read_csv(path, sep="\t")`):
/// ```
/// # use rusmlai::prelude::*;
/// assert_eq!(read_csv("tests/fixtures/data/students.tsv").shape(), (12, 6));
/// ```
///
/// Edge case: a missing file panics with the path and the working directory:
/// ```should_panic
/// rusmlai::prelude::read_csv("does/not/exist.csv"); // panics: file not found at 'does/not/exist.csv'
/// ```
///
/// Python:
///
/// ```python
/// import os
/// import tempfile
/// import pandas as pd
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// assert ds.shape == (12, 6)
///
/// path = os.path.join(tempfile.mkdtemp(), "semi.csv")
/// with open(path, "w") as f:
///     f.write("a;b\n1;2\n")
/// assert pd.read_csv(path, sep=";").columns.tolist() == ["a", "b"]
/// assert pd.read_csv("tests/fixtures/data/students.tsv", sep="\t").shape == (12, 6)
/// ```
#[track_caller]
pub fn read_csv(path: impl AsRef<Path>) -> Dataset {
    try_read_csv(path).or_fatal()
}

/// `Ok` if `path` is a file, else [`DatasetError::FileNotFound`] with the absolute path that
/// was looked up (`..` folded away) and the working directory, because a relative path starts there.
pub(crate) fn existing(path: &Path) -> Result<(), DatasetError> {
    if path.is_file() {
        return Ok(());
    }
    if path.is_dir() {
        return Err(DatasetError::Read {
            what: path.display().to_string(),
            reason: "it is a folder: give the path of a file in it".into(),
        });
    }
    let cwd: std::path::PathBuf = std::env::current_dir().unwrap_or_default();
    let mut absolute: std::path::PathBuf = std::path::PathBuf::new();
    for part in cwd.join(path).components() {
        match part {
            std::path::Component::ParentDir => {
                absolute.pop();
            }
            std::path::Component::CurDir => {}
            other => absolute.push(other),
        }
    }
    Err(DatasetError::FileNotFound {
        path: path.display().to_string(),
        absolute: absolute.display().to_string(),
        cwd: cwd.display().to_string(),
    })
}

/// [`read_csv`] that returns an error instead of panicking.
///
/// # Errors
///
/// - [`DatasetError::FileNotFound`] when there is no file at `path`. The message gives the
///   absolute path that was looked up and the working directory, because relative paths start there.
/// - [`DatasetError::Read`] when the file can't be parsed: a line with more fields than the
///   header, bytes that are not UTF-8, an empty file, or a folder.
///
/// A cache file that cannot be written is only a warning on stderr.
///
/// # Examples
///
/// A missing file:
/// ```
/// use rusmlai::prelude::*;
/// let error = try_read_csv("tests/fixtures/data/no-such.csv").unwrap_err();
/// assert!(matches!(error, DatasetError::FileNotFound { .. }));
/// ```
///
/// Basic:
/// ```
/// # use rusmlai::prelude::*;
/// let ds = try_read_csv("tests/fixtures/data/students.csv")?;
/// assert_eq!(ds.height(), 12);
/// # Ok::<(), DatasetError>(())
/// ```
///
/// Advanced: fall back to a second path:
/// ```
/// # use rusmlai::prelude::*;
/// let ds = try_read_csv("data/train.csv")
///     .or_else(|_| try_read_csv("tests/fixtures/data/students.csv"))?;
/// assert_eq!(ds.width(), 6);
/// # Ok::<(), DatasetError>(())
/// ```
///
/// Edge case: rows with missing fields at the end are filled with nulls:
/// ```
/// # use rusmlai::prelude::*;
/// let ds = try_read_csv("tests/fixtures/data/ragged.csv")?;
/// assert_eq!(ds.shape(), (5, 3));
/// assert_eq!(ds.try_column_info("temp")?.null_count, 2);
/// # Ok::<(), DatasetError>(())
/// ```
pub fn try_read_csv(path: impl AsRef<Path>) -> Result<Dataset, DatasetError> {
    let path: &Path = path.as_ref();
    existing(path)?;
    let dataframe: DataFrame = csv_frame(path).map_err(|e| match e {
        DatasetError::Polars(error) => read::csv_error(path, error),
        other => other,
    })?;
    let metadata: Metadata = Metadata::try_load(&dataframe, path)?;
    Ok(Dataset {
        dataframe,
        metadata,
    })
}

/// A read of the CSV `csv_frame` reads, from its path or from memory.
type Open<'a> = dyn Fn(CsvReadOptions) -> polars::prelude::PolarsResult<DataFrame> + 'a;

/// The rows of a CSV that Polars refuses and pandas reads, without its header (the caller
/// names the columns from the first line): a repeated name that meets one Polars makes
/// (`a, a, a_duplicated_0`), and whole numbers past `i64` (`u64`, or text beside a negative, as
/// pandas keeps such a column).
fn headless(
    open: &Open<'_>,
    separator: u8,
    na: &[polars::prelude::PlSmallStr],
) -> polars::prelude::PolarsResult<DataFrame> {
    let read = |overwrite: Option<polars::prelude::SchemaRef>| {
        let infer: Option<usize> = if overwrite.is_some() { None } else { Some(0) }; // 0: all text
        let options: CsvReadOptions = CsvReadOptions::default()
            .with_rechunk(true)
            .with_has_header(false)
            .with_skip_rows(1)
            .with_infer_schema_length(infer)
            .with_schema_overwrite(overwrite)
            .with_parse_options(
                CsvParseOptions::default()
                    .with_separator(separator)
                    .with_null_values(Some(NullValues::AllColumns(na.to_vec()))),
            );
        open(options)
    };
    let whole = |v: &str| {
        let digits: &str = v.trim().trim_start_matches(['+', '-']);
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    };
    let mut wide: polars::prelude::Schema = polars::prelude::Schema::default();
    for column in read(None)?.columns() {
        let text = column.str()?;
        if text.iter().flatten().all(whole) && column.strict_cast(&DataType::Int64).is_err() {
            let to: DataType = match column.strict_cast(&DataType::UInt64) {
                Ok(_) => DataType::UInt64,
                Err(_) => DataType::String,
            };
            wide.with_column(column.name().clone(), to);
        }
    }
    read(Some(Arc::new(wide)))
}

/// The table of the CSV (or TSV) at `path`, as `read_csv` reads it.
fn csv_frame(path: &Path) -> Result<DataFrame, DatasetError> {
    let tab: bool = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tsv"));
    let separator: u8 = if tab { b'\t' } else { b',' };
    // One chunk per column: Polars leaves one per read thread (129 for 630,000 rows), and a
    // model would copy every column into one piece on every fit and predict.
    // pandas' missing values ("NA", "NULL", "None", ...) are null, not text.
    let na: Vec<polars::prelude::PlSmallStr> =
        read::NA_VALUES.iter().map(|v| (*v).into()).collect();
    // A file with blank lines or quotes inside unquoted fields is read from memory, cleaned as
    // pandas tokenizes it, by every read below.
    let kept: Option<Vec<u8>> =
        read::cleaned_csv(path, separator).map_err(|e| DatasetError::Read {
            what: path.display().to_string(),
            reason: e.to_string(),
        })?;
    let open = |options: CsvReadOptions| -> polars::prelude::PolarsResult<DataFrame> {
        match &kept {
            Some(bytes) => options
                .into_reader_with_file_handle(std::io::Cursor::new(bytes.as_slice()))
                .finish(),
            None => options
                .try_into_reader_with_file_path(Some(path.to_path_buf()))?
                .finish(),
        }
    };
    let read = |infer: Option<usize>| -> polars::prelude::PolarsResult<DataFrame> {
        open(
            CsvReadOptions::default()
                .with_rechunk(true)
                .with_infer_schema_length(infer)
                .with_parse_options(
                    CsvParseOptions::default()
                        .with_separator(separator)
                        .with_null_values(Some(NullValues::AllColumns(na.clone()))),
                ),
        )
    };
    // The header as written: Polars renames a repeated name `a_duplicated_0` and keeps a
    // blank one blank, so the names come from the first line, read as text.
    let header: DataFrame = open(
        CsvReadOptions::default()
            .with_has_header(false)
            .with_n_rows(Some(1))
            .with_infer_schema_length(Some(0))
            .with_parse_options(CsvParseOptions::default().with_separator(separator)),
    )?;
    let raw: Vec<String> = (header.columns().iter().enumerate())
        .map(
            |(i, c)| match c.str().ok().and_then(|s| s.get(0)).unwrap_or("") {
                "" => format!("Unnamed: {i}"), // as pandas names a blank header
                name => name.to_string(),
            },
        )
        .collect();
    // Polars guesses each type from the first 100 rows; text further down (a last row "end"
    // under numbers) fails the read, where pandas reads the column as text. A second read
    // guesses from every row, so a clean file pays nothing.
    // A text column whose first 100 rows were blank was guessed as text whatever follows
    // (105 blanks, then 42); pandas reads it as numbers, so that file is read again from every row.
    let sparse = |frame: &DataFrame| {
        (frame.columns().iter()).any(|c| {
            c.dtype().is_string()
                && c.null_count() < c.len()
                && c.slice(0, 100).null_count() == 100.min(c.len())
                && c.len() > 100
        })
    };
    // Polars checks every field against the 19 missing values: twice the time of a read without
    // them. A clean file (no text column holds one, no float column a NaN, which is what the
    // number-like ones make) reads the same without them, so it is read that way first.
    let plain: Option<DataFrame> = open(
        CsvReadOptions::default()
            .with_rechunk(true)
            .with_infer_schema_length(Some(100))
            .with_parse_options(CsvParseOptions::default().with_separator(separator)),
    )
    .ok()
    .filter(|frame| !sparse(frame) && !holds_missing_values(frame));
    let mut dataframe: DataFrame = match plain.map_or_else(
        || {
            read(Some(100))
                .and_then(|f| if sparse(&f) { read(None) } else { Ok(f) })
                .or_else(|_| read(None))
        },
        Ok,
    ) {
        Ok(dataframe) => dataframe,
        // Only as wide as the header: a ragged row (`a,b` over `1,2,3`) stays an error, as
        // in pandas, not columns named `column_1` to `column_3`.
        Err(error) => match headless(&open, separator, &na) {
            Ok(frame) if frame.width() == raw.len() => frame,
            // The header alone (pandas: no row of these columns, as text).
            Err(polars::prelude::PolarsError::NoData(_)) => {
                let empty = (0..raw.len())
                    .map(|i| Column::new_empty(format!("{i}").into(), &DataType::String))
                    .collect();
                DataFrame::new(0, empty)?
            }
            _ => return Err(error.into()),
        },
    };
    if raw.len() == dataframe.width() {
        let names: Vec<String> = read::unique_names(raw);
        if names
            .iter()
            .zip(dataframe.get_column_names())
            .any(|(a, b)| a != b.as_str())
        {
            dataframe.set_column_names(&names)?;
        }
    }
    padded_numbers(&mut dataframe)?;
    Ok(dataframe)
}

/// Whether a text column holds one of pandas' missing values (or an empty string), or a float
/// column a NaN: what a read without `read::NA_VALUES` would leave as values.
fn holds_missing_values(frame: &DataFrame) -> bool {
    use rayon::prelude::*;
    // The first byte of every missing value, so a word like "male" is told apart at once.
    let token = |v: &str| match v.as_bytes().first() {
        None => true,
        Some(b'#' | b'-' | b'1' | b'<' | b'N' | b'n') => read::NA_VALUES.contains(&v),
        Some(_) => false,
    };
    polars_core::runtime::THREAD_POOL.install(|| {
        frame.columns().par_iter().any(|c| match c.dtype() {
            DataType::String => c.str().is_ok_and(|text| text.iter().flatten().any(token)),
            d if d.is_float() => c.is_nan().map_or(true, |nan| nan.any()),
            _ => false,
        })
    })
}

/// pandas reads ` 2 ` and `+2` as the number 2 and `Infinity` as inf (and Polars as text, for
/// the whole column): a text column whose values, stripped of spaces, are all whole numbers or
/// all numbers, with some padded, signed or spelled out, becomes that number column. Text that
/// holds any other value stays as it is.
/// A column of missing values only is float64, as pandas reads it (Polars: text).
fn padded_numbers(frame: &mut DataFrame) -> Result<(), DatasetError> {
    use polars::prelude::NamedFrom;
    let mut changes: Vec<Column> = Vec::new();
    for column in frame.columns() {
        let Ok(text) = column.str() else { continue };
        if !column.is_empty() && column.null_count() == column.len() {
            changes.push(column.cast(&DataType::Float64)?);
            continue;
        }
        // A padded value, or a sign Polars does not read (+2): pandas reads both as numbers.
        // `trim` decodes both ends of every value: a value of ASCII ends is judged by its bytes.
        let padded = |v: &str| match (v.as_bytes().first(), v.as_bytes().last()) {
            (Some(&a), Some(&z)) if a < 0x80 && z < 0x80 => {
                a == b'+' || matches!(a, 9..=13 | b' ') || matches!(z, 9..=13 | b' ')
            }
            _ => v.len() != v.trim().len() || v.starts_with('+'),
        };
        // "inf" and "infinity" in any case are numbers to pandas.
        // Judged by the first byte first, as `padded`: a word is told apart at once.
        let infinite = |v: &str| {
            if !matches!(v.as_bytes().first(), Some(b'i' | b'I' | b'+' | b'-')) {
                return false;
            }
            let v: &str = v.trim_start_matches(['+', '-']);
            v.eq_ignore_ascii_case("inf") || v.eq_ignore_ascii_case("infinity")
        };
        if !text.iter().flatten().any(|v| padded(v) || infinite(v)) {
            continue;
        }
        let trimmed: polars::prelude::Series = polars::prelude::Series::new(
            column.name().clone(),
            text.iter()
                .map(|v| v.map(str::trim))
                .collect::<Vec<Option<&str>>>(),
        );
        // Whole numbers go to Int64, else UInt64 (two ids past i64 stay two); beside a negative
        // one that fits neither they stay text, as pandas keeps them. A signed "nan" is a word
        // there, not the missing value Polars' cast makes of it.
        let texts: Vec<&str> = text.iter().flatten().map(str::trim).collect();
        let whole: bool = texts.iter().all(|v| {
            !v.trim_start_matches(['+', '-']).is_empty()
                && v.trim_start_matches(['+', '-'])
                    .bytes()
                    .all(|b| b.is_ascii_digit())
        });
        if texts
            .iter()
            .any(|v| v.trim_start_matches(['+', '-']).eq_ignore_ascii_case("nan"))
        {
            continue;
        }
        let kinds: &[DataType] = if whole {
            &[DataType::Int64, DataType::UInt64]
        } else {
            &[DataType::Float64]
        };
        let number: Option<polars::prelude::Series> = kinds
            .iter()
            .find_map(|to| trimmed.strict_cast(to).ok())
            .filter(|n| n.null_count() == column.null_count());
        if let Some(number) = number {
            changes.push(number.into());
        }
    }
    for column in changes {
        frame.with_column(column)?;
    }
    Ok(())
}

impl Dataset {
    /// This dataset with the column `name` of `source` added. The column keeps its stats from
    /// `source`, so a model's `fit` reads the target's cached stats. The rows must line up, and
    /// no column of this dataset may have the name: it would replace that column (a pipeline's
    /// output `num__x` and a target `num__x`).
    pub(crate) fn try_with_column(
        &self,
        source: &Dataset,
        name: &str,
    ) -> Result<Dataset, DatasetError> {
        if self.columns().iter().any(|c| c == name) {
            return Err(DatasetError::InvalidOption {
                option: "target",
                value: name.into(),
                expected: "a name that no preprocessing output has (the target would replace that feature): rename the target or the add",
            });
        }
        let column: Column = source.column(name)?.clone();
        let info: std::sync::Arc<ColumnInfo> =
            std::sync::Arc::clone(&source.metadata.dataset_cache.columns[name]);
        let mut dataframe: DataFrame = self.dataframe.clone();
        dataframe.with_column(column)?;
        let mut metadata: Metadata = self.metadata.clone();
        metadata
            .dataset_cache
            .columns
            .insert(name.to_string(), info);
        metadata.width = dataframe.width();
        Ok(Dataset {
            dataframe,
            metadata,
        })
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;

    fn small() -> Dataset {
        Dataset::new(df!("x" => [1.0, 2.0], "s" => ["a", "b"]).unwrap(), "")
    }

    /// A value padded with any white space, ASCII or not, or signed with `+`, makes its column a
    /// number; a column with none of these stays text.
    #[test]
    fn without_stats_forgets_one_column_and_computes_it_again_on_use() {
        let ds: Dataset =
            Dataset::new(df!("a" => [1.0, 2.0], "c" => ["x", "y"]).unwrap(), "").without_stats("c");
        assert!(ds.metadata.dataset_cache.columns["c"].stats.get().is_none());
        assert!(ds.metadata.dataset_cache.columns["a"].stats.get().is_some());
        assert_eq!(ds.try_categorical_stats("c").unwrap().unique_count, 2);
    }

    #[test]
    fn a_fit_on_a_split_computes_no_stats_of_its_features() {
        let ds: Dataset = Dataset::new(
            df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.0, 6.0, 8.0]).unwrap(),
            "",
        );
        let (train, _) = crate::dataset::split::train_test_split(&ds, 0.5, 42, "");
        crate::models::Model::fit(
            &mut crate::models::linear::LinearRegression::new(),
            &train,
            "y",
        );
        // The split carries the roles; only the target's stats are read.
        assert!(
            train.metadata.dataset_cache.columns["x"]
                .stats
                .get()
                .is_none()
        );
        assert!(
            train.metadata.dataset_cache.columns["y"]
                .stats
                .get()
                .is_some()
        );
    }

    #[test]
    fn padded_numbers_see_every_kind_of_white_space_and_the_plus_sign() {
        let mut frame: DataFrame = df!(
            "space" => ["1", " 2"],
            "tab" => ["3\t", "4"],
            "vtab" => ["\u{b}5", "6"],
            "form" => ["7", "8\u{c}"],
            "nbsp" => ["\u{a0}9", "10"],
            "ideographic" => ["11", "12\u{3000}"],
            "plus" => ["+13", "14"],
            "plain" => ["15", "16"],
            "word" => [" a", "b"],
            "spelled" => ["Infinity", "-INF"],
        )
        .unwrap();
        padded_numbers(&mut frame).unwrap();
        for name in [
            "space",
            "tab",
            "vtab",
            "form",
            "nbsp",
            "ideographic",
            "plus",
        ] {
            assert!(frame.column(name).unwrap().dtype().is_integer(), "{name}");
        }
        assert_eq!(
            frame.column("spelled").unwrap().f64().unwrap().to_vec(),
            [Some(f64::INFINITY), Some(f64::NEG_INFINITY)]
        );
        assert!(frame.column("plain").unwrap().dtype().is_string()); // no padding: left to Polars
        assert!(frame.column("word").unwrap().dtype().is_string()); // padded, but no number
    }

    #[test]
    fn information_gain_matches_sklearn() {
        // sklearn mutual_info_score: `same` gives ln 2, `noise` gives 0; `num` bins like `same`.
        let frame: DataFrame = df!(
            "same" => ["a", "a", "b", "b"],
            "noise" => ["u", "v", "u", "v"],
            "num" => [0.0, f64::NAN, 1.0, f64::INFINITY],
            "y" => ["yes", "yes", "no", "no"]
        )
        .unwrap();
        let gains: Vec<(String, f64)> = Dataset::new(frame, "").try_information_gain("y").unwrap();
        let gain = |name: &str| gains.iter().find(|g| g.0 == name).unwrap().1;
        assert!((gain("same") - std::f64::consts::LN_2).abs() < 1e-12);
        assert!((gain("num") - std::f64::consts::LN_2).abs() < 1e-12);
        assert!(gain("noise").abs() < 1e-12);
        assert_eq!(gains[2].0, "noise");
    }

    #[test]
    fn information_gain_bins_a_numeric_target_and_a_constant_column() {
        let frame: DataFrame = df!(
            "y" => [0.0, 0.0, 10.0, 10.0],
            "c" => [5.0, 5.0, 5.0, 5.0],
            "s" => ["a", "a", "b", "b"]
        )
        .unwrap();
        let gains: Vec<(String, f64)> = Dataset::new(frame, "").try_information_gain("y").unwrap();
        assert_eq!(gains[0].0, "s");
        assert!((gains[0].1 - std::f64::consts::LN_2).abs() < 1e-12);
        assert_eq!(gains[1], ("c".to_string(), 0.0));
    }

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = small();
        assert!(matches!(ds.try_select(&[]), Err(DatasetError::EmptySelect)));
        match ds.try_select(&["z"]) {
            Err(DatasetError::ColumnNotFound {
                requested,
                available,
            }) => {
                assert_eq!((requested.as_str(), available.as_str()), ("z", "x,s"))
            }
            _ => panic!("expected ColumnNotFound"),
        }
        assert!(matches!(
            ds.try_numeric_stats("s"),
            Err(DatasetError::ColumnNotNumeric { .. })
        ));
        assert!(matches!(
            ds.try_categorical_stats("x"),
            Err(DatasetError::ColumnNotCategorical { .. })
        ));
        assert!(matches!(
            ds.try_drop(&["x", "s"]),
            Err(DatasetError::EmptySelect)
        ));
        let missing: DatasetError = try_read_csv("a/../no/such.csv").unwrap_err();
        let cwd: std::path::PathBuf = std::env::current_dir().unwrap();
        assert!(
            missing
                .to_string()
                .contains(&cwd.join("no/such.csv").display().to_string()),
            "{missing}"
        );
    }

    #[test]
    fn select_keeps_the_order_given() {
        let ds: Dataset = small();
        let picked: Dataset = ds.select(&["s", "x"]);
        assert_eq!(picked.columns(), ["s", "x"]);
        assert_eq!(picked.dataframe.get_column_names(), ["s", "x"]);
        assert_eq!(picked.shape(), (2, 2));
    }

    #[test]
    fn missing_stats_are_computed_on_first_use() {
        let mut ds: Dataset = small();
        let info: ColumnInfo = ColumnInfo::new(ds.dataframe.column("x").unwrap());
        ds.metadata
            .dataset_cache
            .columns
            .insert("x".into(), std::sync::Arc::new(info));
        assert_eq!(ds.try_numeric_stats("x").unwrap().mean, 1.5);
    }

    #[test]
    fn fill_stats_computes_what_a_transform_left_empty() {
        use crate::preprocess::{StandardScaler, Transform};
        let scaled: Dataset = StandardScaler::new().fit_transform(&small().select(&["x"]));
        let empty: String = scaled.metadata.try_describe().to_string();
        assert!(empty.starts_with("No numeric columns"), "{empty}");
        scaled.try_fill_stats().unwrap();
        let table: String = scaled.metadata.try_describe().to_string();
        assert!(
            table.contains("-1.0000") && table.contains("1.0000"),
            "{table}"
        );
        scaled.try_fill_stats().unwrap(); // nothing missing: no work, no error
    }

    #[test]
    fn frame_view_shows_nulls_and_the_shape() {
        let frame: DataFrame = df!("a" => [Some(1), None]).unwrap();
        let text: String = frame_view(&frame).to_string();
        assert!(
            text.starts_with("shape: (2, 1)") && text.contains("null"),
            "{text}"
        );
    }
}
