//! Splitting a [`Dataset`] into train and test rows (scikit-learn keeps these in
//! `sklearn.model_selection`).

use indexmap::IndexMap;
use polars::{
    error::PolarsError,
    prelude::{Column, DataFrame, Expr, IdxCa, IdxSize, PlSmallStr, lit, when},
};
use thiserror::Error;

use crate::{
    dataset::{Dataset, error::DatasetError},
    error::OrFatal,
    metadata::{
        Metadata,
        dataset::{DatasetCache, info::ColumnInfo},
        plot::PlotCache,
    },
    models::folds::Mt19937,
};

/// What can fail while splitting a dataset.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SplitError {
    /// A column lookup failed, for example an unknown `stratify` column.
    #[error(transparent)]
    Dataset(#[from] DatasetError),

    /// A Polars query failed.
    #[error("{}", crate::utils::polars_message(.0))]
    Polars(#[from] PolarsError),

    /// `test_size` is not a fraction between 0 and 1.
    #[error(
        "test_size = {test_size} is not valid; use a fraction between 0 and 1, for example 0.2, or a whole number of rows"
    )]
    TestSize {
        /// The value given.
        test_size: f64,
    },

    /// One side of the split would have no rows.
    #[error(
        "test_size gives {train} train rows and {test} test rows from {rows}; each side needs at least one row"
    )]
    EmptySplit {
        /// Rows in the dataset.
        rows: usize,
        /// Train rows.
        train: usize,
        /// Test rows.
        test: usize,
    },

    /// A class of the `stratify` column has a single row, so it can't be on both sides.
    #[error(
        "class '{class}' of column '{column}' has only 1 row; stratify needs at least 2 rows in each class"
    )]
    ClassTooSmall {
        /// The `stratify` column.
        column: String,
        /// The class.
        class: String,
    },

    /// One side of the split has fewer rows than there are classes.
    #[error(
        "column '{column}' has {classes} classes, but the split has {train} train rows and {test} test rows; each side needs at least one row per class"
    )]
    TooManyClasses {
        /// The `stratify` column.
        column: String,
        /// Distinct classes.
        classes: usize,
        /// Train rows.
        train: usize,
        /// Test rows.
        test: usize,
    },
}

/// Splits `dataset` into `(train, test)` rows, like scikit-learn's `train_test_split`.
///
/// - `test_size` is the share of rows in `test`, between 0 and 1: `test` gets
///   `ceil(test_size × rows)` rows, as in scikit-learn. A whole number of 1 or more is a row
///   count, like scikit-learn's integer `test_size`.
/// - `random_state` seeds numpy's `RandomState`, which scikit-learn draws from, so a seed gives
///   the rows scikit-learn gives, and the same rows on every run. Like numpy's, it is 0 to
///   2^32 − 1.
/// - `stratify` names a column whose classes keep their share in both sides, or is `""` for
///   none. A null is a class of its own, and NaN is in it.
///
/// Each side gets its own metadata, so a `fit` on `train` reads stats of the train rows only.
/// The stats are computed the first time something reads them.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// let (train, test) = train_test_split(&ds, 0.25, 42, "");
/// assert_eq!(train.height() + test.height(), ds.height());
/// assert_eq!(test.height(), (ds.height() as f64 * 0.25).ceil() as usize);
/// assert_eq!(test.to_list("id"), [10.0, 9.0, 0.0]);
/// ```
///
/// Python:
///
/// ```python
/// import math
/// import pandas as pd
/// from sklearn.model_selection import train_test_split
/// ds = pd.read_csv("tests/fixtures/data/students.csv")
/// train, test = train_test_split(ds, test_size=0.25, random_state=42)
/// assert len(train) + len(test) == len(ds)
/// assert len(test) == math.ceil(len(ds) * 0.25)
/// assert test["id"].tolist() == [10, 9, 0]
/// ```
#[track_caller]
pub fn train_test_split(
    dataset: &Dataset,
    test_size: f64,
    random_state: u64,
    stratify: &str,
) -> (Dataset, Dataset) {
    try_train_test_split(dataset, test_size, random_state, stratify).or_fatal()
}

/// [`train_test_split`] that returns an error instead of panicking.
///
/// # Errors
///
/// - [`SplitError::TestSize`] when `test_size` is neither between 0 and 1 nor a whole number.
/// - [`SplitError::EmptySplit`] when one side would have no rows.
/// - [`SplitError::Dataset`] when the `stratify` column doesn't exist, or `random_state` is
///   above 2^32 − 1.
/// - [`SplitError::ClassTooSmall`] and [`SplitError::TooManyClasses`] when
///   the classes of `stratify` can't be on both sides.
///
/// ```
/// use rusmlai::{dataset::split::{SplitError, try_train_test_split}, prelude::*};
/// let ds = read_csv("tests/fixtures/data/students.csv");
/// let result = try_train_test_split(&ds, 1.5, 42, "");
/// assert!(matches!(result, Err(SplitError::TestSize { .. })));
/// let result = try_train_test_split(&ds, 12.0, 42, ""); // 12 test rows of 12
/// assert!(matches!(result, Err(SplitError::EmptySplit { train: 0, .. })));
/// let result = try_train_test_split(&ds, 0.2, 42, "nope");
/// assert!(matches!(result, Err(SplitError::Dataset(DatasetError::ColumnNotFound { .. }))));
/// let result = try_train_test_split(&ds, 2.0, 42, "batch"); // 3 batches, 2 test rows
/// assert!(matches!(result, Err(SplitError::TooManyClasses { .. })));
/// let odd = Dataset::new(df!("c" => ["a", "a", "a", "b"]).unwrap(), "");
/// let result = try_train_test_split(&odd, 0.5, 42, "c");
/// assert!(matches!(&result, Err(SplitError::ClassTooSmall { class, .. }) if class == "b"));
/// ```
pub fn try_train_test_split(
    dataset: &Dataset,
    test_size: f64,
    random_state: u64,
    stratify: &str,
) -> Result<(Dataset, Dataset), SplitError> {
    let rows: usize = dataset.height();
    let test: usize = if test_size > 0.0 && test_size < 1.0 {
        (test_size * rows as f64).ceil() as usize
    } else if test_size >= 1.0 && test_size.fract() == 0.0 && test_size <= rows as f64 {
        // A whole count past the rows (1e30) is a bad size, not a count cut to usize::MAX.
        test_size as usize
    } else {
        return Err(SplitError::TestSize { test_size });
    };
    let train: usize = rows.saturating_sub(test);
    if train == 0 || test == 0 {
        return Err(SplitError::EmptySplit { rows, train, test });
    }
    // numpy's RandomState, as scikit-learn draws: the same seed gives scikit-learn's rows.
    if random_state > u64::from(u32::MAX) {
        let value: String = random_state.to_string();
        let expected: &str = crate::models::folds::SEEDS;
        return Err(DatasetError::InvalidOption {
            option: "random_state",
            value,
            expected,
        }
        .into());
    }
    let mut rng: Mt19937 = Mt19937::new(random_state);
    let (train_rows, test_rows): (Vec<IdxSize>, Vec<IdxSize>) = if stratify.is_empty() {
        let mut order: Vec<IdxSize> = (0..rows as IdxSize).collect();
        rng.shuffle(&mut order);
        let train_rows: Vec<IdxSize> = order.split_off(test);
        (train_rows, order)
    } else {
        stratified(dataset, stratify, test, &mut rng)?
    };
    Ok((take(dataset, train_rows)?, take(dataset, test_rows)?))
}

/// Train and test rows with each class of `column` split in the same proportion, as
/// scikit-learn's `StratifiedShuffleSplit` draws them: the classes in `np.unique`'s order, each
/// side's count per class from [`approximate_mode`], then each class's rows shuffled.
fn stratified(
    dataset: &Dataset,
    column: &str,
    test: usize,
    rng: &mut Mt19937,
) -> Result<(Vec<IdxSize>, Vec<IdxSize>), SplitError> {
    let rows: usize = dataset.height();
    let keys: DataFrame = class_keys(dataset, column)?;
    let mut classes: IndexMap<Option<&str>, Vec<IdxSize>> = IndexMap::new();
    for (row, key) in keys.columns()[0].str()?.iter().enumerate() {
        classes.entry(key).or_default().push(row as IdxSize);
    }
    // np.unique's order: numbers by value (whole numbers as integers, since 2^53 and 2^53 + 1
    // are one float), text by code point; the missing class last.
    let numeric: bool = dataset.column(column)?.dtype().is_primitive_numeric();
    let value = |key: &str| key.parse::<f64>().unwrap_or(f64::NAN);
    let by_value = |a: &str, b: &str| match (a.parse::<i128>(), b.parse::<i128>()) {
        (Ok(a), Ok(b)) => a.cmp(&b),
        _ => value(a).total_cmp(&value(b)),
    };
    classes.sort_by(|a, _, b, _| match (a, b) {
        (Some(a), Some(b)) if numeric => by_value(a, b),
        (Some(a), Some(b)) => a.cmp(b),
        (a, b) => b.is_some().cmp(&a.is_some()),
    });
    if let Some((class, _)) = classes.iter().find(|(_, members)| members.len() < 2) {
        return Err(SplitError::ClassTooSmall {
            column: column.into(),
            class: class.unwrap_or("null").into(),
        });
    }
    let train: usize = rows - test;
    if test < classes.len() || train < classes.len() {
        return Err(SplitError::TooManyClasses {
            column: column.into(),
            classes: classes.len(),
            train,
            test,
        });
    }
    let counts: Vec<usize> = classes.values().map(Vec::len).collect();
    let to_train: Vec<usize> = approximate_mode(&counts, train, rng);
    let left: Vec<usize> = counts.iter().zip(&to_train).map(|(c, t)| c - t).collect();
    let to_test: Vec<usize> = approximate_mode(&left, test, rng);
    let (mut train_rows, mut test_rows): (Vec<IdxSize>, Vec<IdxSize>) = (Vec::new(), Vec::new());
    for ((members, a), b) in classes.into_values().zip(to_train).zip(to_test) {
        let mut members: Vec<IdxSize> = members;
        rng.shuffle(&mut members);
        train_rows.extend_from_slice(&members[..a]);
        test_rows.extend_from_slice(&members[a..a + b]);
    }
    rng.shuffle(&mut train_rows);
    rng.shuffle(&mut test_rows);
    Ok((train_rows, test_rows))
}

/// scikit-learn's `_approximate_mode`: each class's share of `draws` rounded down, then one
/// more for the classes with the largest remainders, ties drawn by `rng` as `rng.choice` does.
fn approximate_mode(counts: &[usize], draws: usize, rng: &mut Mt19937) -> Vec<usize> {
    let total: f64 = counts.iter().sum::<usize>() as f64;
    let continuous: Vec<f64> = counts
        .iter()
        .map(|c| *c as f64 / total * draws as f64)
        .collect();
    let mut floored: Vec<usize> = continuous.iter().map(|c| c.floor() as usize).collect();
    let mut need: usize = draws.saturating_sub(floored.iter().sum());
    let remainder: Vec<f64> = continuous
        .iter()
        .zip(&floored)
        .map(|(c, f)| c - *f as f64)
        .collect();
    let mut values: Vec<f64> = remainder.clone();
    values.sort_by(|a, b| b.total_cmp(a));
    values.dedup();
    for value in values {
        if need == 0 {
            break;
        }
        let tied: Vec<usize> = (0..remainder.len())
            .filter(|i| remainder[*i] == value)
            .collect();
        // `rng.choice(tied, add, replace=False)` is `tied[permutation(len)[:add]]`.
        let mut order: Vec<usize> = (0..tied.len()).collect();
        rng.shuffle(&mut order);
        let add: usize = tied.len().min(need);
        order[..add].iter().for_each(|i| floored[tied[*i]] += 1);
        need -= add;
    }
    floored
}

/// The classes of `column` as text, for stratifying. NaN is missing, so it joins the class of
/// the nulls.
pub(crate) fn class_keys(dataset: &Dataset, column: &str) -> Result<DataFrame, DatasetError> {
    let mut value: Expr = dataset.value(column)?;
    // -0.0 == 0.0: numpy's unique sees one class where the text would show two. (Polars
    // drops a `+ 0.0` as a no-op, so the zero is written out.)
    if dataset.column(column)?.dtype().is_float() {
        value = when(value.clone().eq(lit(0.0)))
            .then(lit(0.0))
            .otherwise(value);
    }
    // `as_text`: Polars casts no duration to text.
    let frame: DataFrame = dataset.lazy().select([value]).collect()?;
    let text: Column = crate::utils::as_text(&frame.columns()[0])?;
    Ok(DataFrame::new(frame.height(), vec![text])?)
}

/// The rows of `dataset` at `rows`, in that order, with metadata of their own. The stats start
/// empty; the plot cache is new and writes no file.
pub(crate) fn take(dataset: &Dataset, rows: Vec<IdxSize>) -> Result<Dataset, SplitError> {
    // The roles of the whole table, found now if no one asked yet: 45 rows of a 60-row id
    // column are too few to look like one, so the split would otherwise depend on that.
    if let Err(e) = dataset.try_fill_roles() {
        crate::error::warn(format_args!("the columns' roles could not be found: {e}"));
    }
    let dataframe: DataFrame = dataset
        .dataframe
        .take(&IdxCa::from_vec(PlSmallStr::EMPTY, rows))?;
    let columns = dataframe
        .columns()
        .iter()
        .map(|column| {
            // The role of the whole table: a sample of an id column is still an id.
            let parent = dataset
                .metadata
                .dataset_cache
                .columns
                .get(column.name().as_str());
            let info: ColumnInfo = match parent {
                Some(parent) => ColumnInfo::new(column).with_role_of(parent),
                None => ColumnInfo::new(column),
            };
            (column.name().to_string(), std::sync::Arc::new(info))
        })
        .collect();
    let metadata: Metadata = Metadata {
        filepath: dataset.metadata.filepath.clone(),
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

/// SplitMix64, a small seeded generator: a `random_state` gives the same rows on every run and
/// machine. `rand` is in the build only through Polars' cloud features, which rusmlai doesn't
/// use, so it is not a dependency here.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z: u64 = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Fisher-Yates. The modulo bias is below 2⁻³² for any slice that fits in memory.
    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j: usize = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use polars::{
        df,
        prelude::{NamedFrom, Series},
    };

    use super::*;

    fn ids(dataset: &Dataset) -> Vec<i32> {
        let mut ids: Vec<i32> = dataset
            .dataframe
            .column("id")
            .unwrap()
            .i32()
            .unwrap()
            .into_no_null_iter()
            .collect();
        ids.sort_unstable();
        ids
    }

    fn twelve() -> Dataset {
        let classes: Vec<&str> = [vec!["a"; 8], vec!["b"; 4]].concat();
        Dataset::new(
            df!("id" => (0..12).collect::<Vec<i32>>(), "y" => classes).unwrap(),
            "",
        )
    }

    #[test]
    fn the_sides_are_disjoint_complete_and_the_same_for_a_seed() {
        let ds: Dataset = twelve();
        let (train, test) = try_train_test_split(&ds, 0.25, 7, "").unwrap();
        assert_eq!((train.height(), test.height()), (9, 3));
        let mut all: Vec<i32> = [ids(&train), ids(&test)].concat();
        all.sort_unstable();
        assert_eq!(all, (0..12).collect::<Vec<i32>>());

        let (_, again) = try_train_test_split(&ds, 0.25, 7, "").unwrap();
        assert_eq!(ids(&again), ids(&test));
        let (_, other) = try_train_test_split(&ds, 0.25, 8, "").unwrap();
        assert_ne!(ids(&other), ids(&test));
    }

    #[test]
    fn the_rows_are_scikit_learn_s() {
        // scikit-learn 1.9.1: train_test_split(np.arange(n), stratify=y, test_size, random_state).
        let split = |y: Option<Vec<i64>>, text: Option<Vec<&str>>, size: f64, seed: u64| {
            let n: usize = y
                .as_ref()
                .map_or(text.as_ref().map_or(10, Vec::len), Vec::len);
            let mut frame: DataFrame = df!("id" => (0..n as i32).collect::<Vec<i32>>()).unwrap();
            let stratify: &str = match (y, text) {
                (Some(y), _) => frame
                    .with_column(Series::new("y".into(), y).into())
                    .map(|_| "y")
                    .unwrap(),
                (_, Some(t)) => frame
                    .with_column(Series::new("y".into(), t).into())
                    .map(|_| "y")
                    .unwrap(),
                _ => "",
            };
            let (train, test) =
                try_train_test_split(&Dataset::new(frame, ""), size, seed, stratify).unwrap();
            let rows = |d: &Dataset| {
                d.dataframe
                    .column("id")
                    .unwrap()
                    .i32()
                    .unwrap()
                    .into_no_null_iter()
                    .collect::<Vec<i32>>()
            };
            (rows(&train), rows(&test))
        };
        assert_eq!(
            split(None, None, 0.3, 42),
            (vec![0, 7, 2, 9, 4, 3, 6], vec![8, 1, 5])
        );
        let y: Vec<i64> = vec![0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2];
        assert_eq!(
            split(Some(y), None, 0.25, 42),
            (vec![1, 3, 10, 4, 5, 9, 7, 8, 0], vec![11, 6, 2])
        );
        // Classes by value (2, 3, 10), not as text.
        let y: Vec<i64> = vec![10, 10, 2, 2, 2, 10, 10, 2, 10, 2, 2, 10, 3, 3];
        assert_eq!(
            split(Some(y), None, 0.5, 3),
            (vec![1, 10, 13, 0, 7, 8, 9], vec![12, 6, 5, 2, 4, 3, 11])
        );
        // 2^53 + 1 and 2^53 as labels: np.unique's order, not the order they first appear in.
        let n: i64 = 1 << 53;
        let y: Vec<i64> = [n + 1, n].repeat(4);
        assert_eq!(split(Some(y), None, 0.5, 42).1, [5, 1, 4, 0]);
        // Three tied remainders: the extra rows go where numpy's draw sends them.
        let y: Vec<&str> = vec!["b", "a", "c", "a", "b", "c", "a", "b", "c"];
        assert_eq!(
            split(None, Some(y), 4.0, 0),
            (vec![0, 6, 7, 8, 2], vec![3, 4, 5, 1])
        );
    }

    #[test]
    fn a_seed_is_one_numpy_takes() {
        // scikit-learn: random_state must be in [0, 4294967295].
        let ds: Dataset = twelve();
        assert!(try_train_test_split(&ds, 0.25, u64::from(u32::MAX), "").is_ok());
        let error = try_train_test_split(&ds, 0.25, 1 << 32, "")
            .unwrap_err()
            .to_string();
        assert!(error.contains("4294967295"), "{error}");
        assert!(ds.try_sample(3, 1 << 32).is_err_and(|e| {
            format!("{e:?}").starts_with(r#"InvalidOption { option: "random_state""#)
        }));
    }

    #[test]
    fn stratify_keeps_each_class_share() {
        let ds: Dataset = twelve();
        let (train, test) = try_train_test_split(&ds, 0.25, 7, "y").unwrap();
        let count = |d: &Dataset, class: &str| {
            d.dataframe
                .column("y")
                .unwrap()
                .str()
                .unwrap()
                .iter()
                .filter(|v| *v == Some(class))
                .count()
        };
        assert_eq!((count(&test, "a"), count(&test, "b")), (2, 1));
        assert_eq!((count(&train, "a"), count(&train, "b")), (6, 3));
    }

    #[test]
    fn each_side_has_stats_of_its_own_rows_computed_on_first_use() {
        let ds: Dataset = twelve();
        let (train, _) = try_train_test_split(&ds, 0.25, 7, "").unwrap();
        assert!(
            train.metadata.dataset_cache.columns["id"]
                .stats
                .get()
                .is_none()
        );
        let ids: Vec<i32> = ids(&train);
        let mean: f64 = ids.iter().map(|&v| v as f64).sum::<f64>() / ids.len() as f64;
        assert_eq!(train.try_numeric_stats("id").unwrap().mean, mean);
    }

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = twelve();
        for bad in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                try_train_test_split(&ds, bad, 0, ""),
                Err(SplitError::TestSize { .. })
            ));
        }
        // A whole number is a row count, like scikit-learn's integer `test_size`.
        let (train, test) = try_train_test_split(&ds, 3.0, 0, "").unwrap();
        assert_eq!((train.height(), test.height()), (9, 3));
        assert!(matches!(
            try_train_test_split(&ds, 12.0, 0, ""),
            Err(SplitError::EmptySplit { .. })
        ));
        let one: Dataset = Dataset::new(df!("id" => [1]).unwrap(), "");
        assert!(matches!(
            try_train_test_split(&one, 0.5, 0, ""),
            Err(SplitError::EmptySplit { .. })
        ));
        let lonely: Dataset =
            Dataset::new(df!("id" => [1, 2, 3], "y" => ["a", "a", "b"]).unwrap(), "");
        let err: String = try_train_test_split(&lonely, 0.5, 0, "y")
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("class 'b' of column 'y' has only 1 row"),
            "{err}"
        );
        assert!(matches!(
            try_train_test_split(&ds, 0.05, 0, "y"),
            Err(SplitError::TooManyClasses { .. })
        ));
        assert!(matches!(
            try_train_test_split(&ds, 0.25, 0, "nope"),
            Err(SplitError::Dataset(DatasetError::ColumnNotFound { .. }))
        ));
    }
}
