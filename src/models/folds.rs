//! [`KFold`], [`StratifiedKFold`], [`GroupKFold`], [`ShuffleSplit`], [`TimeSeriesSplit`],
//! [`RepeatedKFold`] and [`cross_val_predict`]: scikit-learn's splitters, and the out-of-fold
//! predictions that stacking is built on.
//!
//! With `shuffle(true)` the rows are shuffled by numpy's own generator (`RandomState`, the
//! Mersenne Twister), as scikit-learn does, so `KFold::new().shuffle(true)` with the default
//! `random_state` 42 gives the folds of scikit-learn's `KFold(5, shuffle=True, random_state=42)`
//! row for row. Out-of-fold files made in Python and here then line up.

use indexmap::IndexMap;
use polars::prelude::{Column, DataFrame, DataType, IdxCa, IdxSize, PlSmallStr};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    dataset::{
        Dataset,
        split::{class_keys, take},
    },
    error::{OrFatal, warn},
    models::{Model, ModelError, check},
};

/// What a seed of numpy's generator may be: numpy's legacy seeding takes 0 to 2^32 − 1, and
/// scikit-learn refuses a larger `random_state`, so rusmlai does too instead of dropping the
/// top bits (42 and 2^32 + 42 would give one split).
pub(crate) const SEEDS: &str =
    "0 to 4294967295 (2^32 − 1), the seeds numpy's generator takes, as in scikit-learn";

/// [`SEEDS`] as a rule.
pub(crate) fn seed_rule(random_state: u64) -> Result<(), ModelError> {
    crate::models::rule(
        random_state <= u64::from(u32::MAX),
        "random_state",
        random_state,
        SEEDS,
    )
}

/// numpy's `RandomState`: MT19937 with its legacy integer seeding, and its `shuffle`.
#[derive(Clone)]
pub(crate) struct Mt19937 {
    state: [u32; 624],
    next: usize,
}

impl Mt19937 {
    /// `np.random.RandomState(seed)` for a seed up to 2^32 − 1 (callers refuse a larger one,
    /// [`seed_rule`]); only the low 32 bits are read.
    pub(crate) fn new(seed: u64) -> Self {
        let mut state: [u32; 624] = [0; 624];
        state[0] = seed as u32;
        for i in 1..624 {
            let last: u32 = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(last ^ (last >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, next: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.next == 624 {
            for k in 0..624 {
                let y: u32 =
                    (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let odd: u32 = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[k] = self.state[(k + 397) % 624] ^ (y >> 1) ^ odd;
            }
            self.next = 0;
        }
        let mut y: u32 = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A uniform float in [0, 1), numpy's `random_sample`: 53 bits from two draws.
    pub(crate) fn uniform(&mut self) -> f64 {
        let (a, b): (u32, u32) = (self.next_u32() >> 5, self.next_u32() >> 6);
        (f64::from(a) * 67_108_864.0 + f64::from(b)) / 9_007_199_254_740_992.0
    }

    /// `n` draws of the standard normal, numpy's `RandomState.normal` (Marsaglia's polar method:
    /// two numbers per accepted pair, the second one first).
    pub(crate) fn normals(&mut self, n: usize) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(n + 1);
        while out.len() < n {
            let (x, y): (f64, f64) = (2.0 * self.uniform() - 1.0, 2.0 * self.uniform() - 1.0);
            let r2: f64 = x * x + y * y;
            if r2 < 1.0 && r2 != 0.0 {
                let f: f64 = (-2.0 * r2.ln() / r2).sqrt();
                out.extend([f * y, f * x]);
            }
        }
        out.truncate(n);
        out
    }

    /// A uniform float in [0, 1) as the C++ library draws it (`uniform_real_distribution` on
    /// `std::mt19937`): all 64 bits of two draws, the low one first.
    pub(crate) fn uniform64(&mut self) -> f64 {
        let (low, high): (u32, u32) = (self.next_u32(), self.next_u32());
        ((f64::from(low) + f64::from(high) * 4_294_967_296.0) / 18_446_744_073_709_551_616.0)
            .min(1.0f64.next_down())
    }

    /// A uniform integer below `n`, C++'s `uniform_int_distribution`: the high half of a draw
    /// times `n`, redrawn where the low half would favour some numbers.
    pub(crate) fn below(&mut self, n: u32) -> u32 {
        loop {
            let product: u64 = u64::from(self.next_u32()) * u64::from(n);
            if product as u32 >= n.wrapping_neg() % n {
                return (product >> 32) as u32;
            }
        }
    }

    /// A uniform integer in `0..=max`, numpy's `random_interval`: masked draws, redrawn while
    /// above `max`.
    pub(crate) fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mask: u64 = u64::MAX >> max.leading_zeros();
        loop {
            let value: u64 = if max <= u64::from(u32::MAX) {
                u64::from(self.next_u32()) & mask
            } else {
                ((u64::from(self.next_u32()) << 32) | u64::from(self.next_u32())) & mask
            };
            if value <= max {
                return value;
            }
        }
    }

    /// `RandomState.shuffle` of a 1-d array: Fisher-Yates from the end.
    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j: usize = self.interval(i as u64) as usize;
            items.swap(i, j);
        }
    }
}

/// What [`KFold`] and [`StratifiedKFold`] share: `new`, `Default` and the settings. `$shuffle` documents the one
/// setter whose meaning differs.
macro_rules! splitter {
    ($name:ident, $shuffle:literal) => {
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// 5 folds, not shuffled, `random_state` 42 (used only with `shuffle(true)`).
            pub fn new() -> Self {
                Self {
                    n_splits: 5,
                    shuffle: false,
                    random_state: 42,
                }
            }

            /// The number of folds, 2 or more. Default 5.
            #[track_caller]
            pub fn n_splits(mut self, n_splits: usize) -> Self {
                check(n_splits >= 2, "n_splits", n_splits, "2 folds or more");
                self.n_splits = n_splits;
                self
            }

            #[doc = $shuffle]
            pub fn shuffle(mut self, shuffle: bool) -> Self {
                self.shuffle = shuffle;
                self
            }

            /// The seed of the shuffle, 0 to 2^32 − 1 as in numpy. Default 42.
            #[track_caller]
            pub fn random_state(mut self, random_state: u64) -> Self {
                seed_rule(random_state).or_fatal();
                self.random_state = random_state;
                self
            }

            /// The number of folds.
            pub fn get_n_splits(&self) -> usize {
                self.n_splits
            }
        }
    };
}

splitter!(
    KFold,
    "Shuffle the rows before they are cut into folds. Default `false`."
);
splitter!(
    StratifiedKFold,
    "Deal each class's rows to the folds at random. Default `false`."
);

/// Splits the rows into `n_splits` folds of consecutive rows, like scikit-learn's `KFold`:
/// each fold is the test rows once, and the other folds train. The first `rows % n_splits`
/// folds have one row more. With `shuffle(true)` the rows are shuffled first, by numpy's
/// generator seeded with `random_state`, so the folds are scikit-learn's.
///
/// Give it to [`cross_val_predict`], [`cross_val_score`](crate::models::cross_val_score) or
/// [`GridSearchCV::cv`](crate::models::GridSearchCV::cv) in place of a fold count.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap(), "");
/// let folds = KFold::new().n_splits(3).split(&ds);
/// assert_eq!(folds[0].1, [0, 1, 2, 3]); // (train rows, test rows)
/// assert_eq!(folds[2].0, [0, 1, 2, 3, 4, 5, 6]);
/// let shuffled = KFold::new().n_splits(5).shuffle(true).split(&ds);
/// assert_eq!(shuffled[0].1, [1, 8]); // scikit-learn's, with random_state 42
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.model_selection import KFold
/// x = np.arange(10).reshape(-1, 1)
/// folds = list(KFold(n_splits=3).split(x))
/// assert folds[0][1].tolist() == [0, 1, 2, 3]
/// assert folds[2][0].tolist() == [0, 1, 2, 3, 4, 5, 6]
/// shuffled = list(KFold(n_splits=5, shuffle=True, random_state=42).split(x))
/// assert shuffled[0][1].tolist() == [1, 8]
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KFold {
    n_splits: usize,
    shuffle: bool,
    random_state: u64,
}

/// One fold: the train rows and the test rows, each in row order.
pub type Fold = (Vec<IdxSize>, Vec<IdxSize>);

impl KFold {
    /// The train and test rows of each fold.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset) -> Vec<Fold> {
        self.try_split(dataset).or_fatal()
    }

    /// [`KFold::split`] that returns the error: more folds than rows.
    pub fn try_split(&self, dataset: &Dataset) -> Result<Vec<Fold>, ModelError> {
        Ok(train_and_test(
            self.test_rows(dataset.height())?,
            dataset.height(),
        ))
    }

    pub(crate) fn test_rows(&self, n: usize) -> Result<Vec<Vec<IdxSize>>, ModelError> {
        seed_rule(self.random_state)?; // again: a splitter read from a file ran no setter
        Self::cut(
            self.n_splits,
            n,
            self.shuffle
                .then(|| Mt19937::new(self.random_state))
                .as_mut(),
        )
    }

    /// `n` rows in `k` folds, shuffled first by the generator, if any.
    fn cut(k: usize, n: usize, rng: Option<&mut Mt19937>) -> Result<Vec<Vec<IdxSize>>, ModelError> {
        too_many_folds(k, n)?;
        let mut order: Vec<IdxSize> = (0..n as IdxSize).collect();
        if let Some(rng) = rng {
            rng.shuffle(&mut order);
        }
        let mut folds: Vec<Vec<IdxSize>> = Vec::with_capacity(k);
        let mut start: usize = 0;
        for i in 0..k {
            let size: usize = n / k + usize::from(i < n % k);
            let mut fold: Vec<IdxSize> = order[start..start + size].to_vec();
            fold.sort_unstable();
            folds.push(fold);
            start += size;
        }
        Ok(folds)
    }
}

/// Splits the rows into `n_splits` folds that each hold about the same share of each class of
/// the target, like scikit-learn's `StratifiedKFold`. Without shuffle a class's rows fill the
/// folds in row order; with `shuffle(true)` they are dealt to the folds by numpy's generator
/// seeded with `random_state`, so the folds are scikit-learn's. Missing values (null and NaN)
/// are one class of their own.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!("y" => ["a", "a", "a", "a", "b", "b", "a", "a", "b", "a"]).unwrap(),
///     "",
/// );
/// let folds = StratifiedKFold::new().n_splits(2).split(&ds, "y");
/// assert_eq!(folds[0].1, [0, 1, 2, 3, 4]); // 4 of the 7 "a" rows, 1 of the 3 "b" rows
/// let shuffled = StratifiedKFold::new().n_splits(2).shuffle(true).split(&ds, "y");
/// assert_eq!(shuffled[0].1, [0, 1, 3, 7, 8]); // scikit-learn's, with random_state 42
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.model_selection import StratifiedKFold
/// y = np.array(["a", "a", "a", "a", "b", "b", "a", "a", "b", "a"])
/// x = np.zeros((10, 1))
/// folds = list(StratifiedKFold(n_splits=2).split(x, y))
/// assert folds[0][1].tolist() == [0, 1, 2, 3, 4]
/// shuffled = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=42).split(x, y))
/// assert shuffled[0][1].tolist() == [0, 1, 3, 7, 8]
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratifiedKFold {
    n_splits: usize,
    shuffle: bool,
    random_state: u64,
}

impl StratifiedKFold {
    /// The train and test rows of each fold, stratified on the column `target`.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset, target: &str) -> Vec<Fold> {
        self.try_split(dataset, target).or_fatal()
    }

    /// [`StratifiedKFold::split`] that returns the error: a missing target, more folds than
    /// rows, or more folds than the rows of the largest class.
    pub fn try_split(&self, dataset: &Dataset, target: &str) -> Result<Vec<Fold>, ModelError> {
        Ok(train_and_test(
            self.test_rows(dataset, target)?,
            dataset.height(),
        ))
    }

    /// scikit-learn's `_make_test_folds`.
    fn test_rows(&self, dataset: &Dataset, target: &str) -> Result<Vec<Vec<IdxSize>>, ModelError> {
        seed_rule(self.random_state)?;
        let (n, k): (usize, usize) = (dataset.height(), self.n_splits);
        too_many_folds(k, n)?;
        // A float with a fraction is a regression target, which scikit-learn refuses here.
        crate::metrics::labels_only(dataset.column(target)?.as_materialized_series())?;
        // Each class in the order it first appears.
        let keys: DataFrame = class_keys(dataset, target)?;
        let mut classes: IndexMap<Option<String>, usize> = IndexMap::new();
        let codes: Vec<usize> = (keys.columns()[0].str()?.iter())
            .map(|key| {
                let next: usize = classes.len();
                *classes.entry(key.map(str::to_string)).or_insert(next)
            })
            .collect();
        let mut counts: Vec<usize> = vec![0; classes.len()];
        codes.iter().for_each(|code| counts[*code] += 1);
        if counts.iter().all(|count| k > *count) {
            return Err(ModelError::InvalidSetting {
                setting: "n_splits",
                value: k.to_string(),
                expected: "at most the rows of the largest class: each fold needs a row of it",
            });
        }
        if let Some(least) = counts.iter().min().filter(|least| k > **least) {
            warn(format_args!(
                "the smallest class of '{target}' has {least} rows, fewer than the {k} folds"
            ));
        }
        // How many rows of each class each fold gets: deal the rows, sorted by class, to the
        // folds in turn.
        let mut share: Vec<Vec<usize>> = vec![vec![0; classes.len()]; k];
        let mut place: usize = 0;
        for (code, count) in counts.iter().enumerate() {
            for _ in 0..*count {
                share[place % k][code] += 1;
                place += 1;
            }
        }
        // Each class's fold labels in fold order, shuffled one class after the other from one
        // generator, then given to its rows in row order.
        let mut rng: Mt19937 = Mt19937::new(self.random_state);
        let mut labels: Vec<std::vec::IntoIter<usize>> = (0..classes.len())
            .map(|code| {
                let mut folds: Vec<usize> = (0..k)
                    .flat_map(|fold| std::iter::repeat_n(fold, share[fold][code]))
                    .collect();
                if self.shuffle {
                    rng.shuffle(&mut folds);
                }
                folds.into_iter()
            })
            .collect();
        let mut folds: Vec<Vec<IdxSize>> = vec![Vec::new(); k];
        for (row, code) in codes.iter().enumerate() {
            let fold: usize = labels[*code].next().unwrap_or(0);
            folds[fold].push(row as IdxSize);
        }
        Ok(folds)
    }
}

/// Splits the rows into `n_splits` folds that keep each group whole, like scikit-learn's
/// `GroupKFold`: no group (a patient, a shop, a user) has rows in both the train and the test
/// side, so the score says how the model does on a group it never saw.
///
/// `new` takes the column that names each row's group, scikit-learn's `groups` argument. The
/// column only makes the folds: [`cross_val_score`](crate::models::cross_val_score),
/// [`cross_val_predict`], the curves and the searches leave it out of the features. Copy it under
/// another name to learn from it too.
///
/// The largest groups go to the folds first, each to the fold with the fewest rows. With
/// `shuffle(true)` the groups are shuffled and dealt in equal numbers instead, by numpy's
/// generator seeded with `random_state`. Both give scikit-learn's folds.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "patient" => ["a", "a", "a", "b", "c", "c"],
///         "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
///         "y" => [1.1, 1.9, 3.2, 3.9, 5.1, 6.0],
///     )
///     .unwrap(),
///     "",
/// );
/// let folds = GroupKFold::new("patient").n_splits(2).split(&ds);
/// assert_eq!(folds[0].1, [0, 1, 2]); // the 3 rows of a
/// assert_eq!(folds[1].1, [3, 4, 5]); // b and c together
/// let scores = cross_val_score(&LinearRegression::new(), &ds, "y", GroupKFold::new("patient").n_splits(2), "");
/// assert_eq!(scores.len(), 2);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.linear_model import LinearRegression
/// from sklearn.model_selection import GroupKFold, cross_val_score
/// ds = pd.DataFrame({
///     "patient": ["a", "a", "a", "b", "c", "c"],
///     "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
///     "y": [1.1, 1.9, 3.2, 3.9, 5.1, 6.0],
/// })
/// folds = list(GroupKFold(n_splits=2).split(ds, groups=ds["patient"]))
/// assert folds[0][1].tolist() == [0, 1, 2]
/// assert folds[1][1].tolist() == [3, 4, 5]
/// scores = cross_val_score(LinearRegression(), ds[["x"]], ds["y"], groups=ds["patient"], cv=GroupKFold(n_splits=2))
/// assert len(scores) == 2
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupKFold {
    groups: String,
    n_splits: usize,
    shuffle: bool,
    random_state: u64,
}

impl GroupKFold {
    /// 5 folds over the groups that the column `groups` names, not shuffled, `random_state` 42
    /// (used only with `shuffle(true)`).
    pub fn new(groups: &str) -> Self {
        Self {
            groups: groups.into(),
            n_splits: 5,
            shuffle: false,
            random_state: 42,
        }
    }

    /// The number of folds, 2 or more, and at most the number of groups. Default 5.
    #[track_caller]
    pub fn n_splits(mut self, n_splits: usize) -> Self {
        check(n_splits >= 2, "n_splits", n_splits, "2 folds or more");
        self.n_splits = n_splits;
        self
    }

    /// Deal the groups to the folds at random, the same number to each. Default `false`.
    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// The seed of the shuffle, 0 to 2^32 − 1 as in numpy. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        seed_rule(random_state).or_fatal();
        self.random_state = random_state;
        self
    }

    /// The number of folds.
    pub fn get_n_splits(&self) -> usize {
        self.n_splits
    }

    /// The train and test rows of each fold.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset) -> Vec<Fold> {
        self.try_split(dataset).or_fatal()
    }

    /// [`GroupKFold::split`] that returns the error: a missing groups column, a row with no
    /// group, or more folds than groups.
    pub fn try_split(&self, dataset: &Dataset) -> Result<Vec<Fold>, ModelError> {
        seed_rule(self.random_state)?;
        let (n, k): (usize, usize) = (dataset.height(), self.n_splits);
        let missing: usize = dataset.try_column_info(&self.groups)?.missing_count;
        crate::models::rule(
            missing == 0,
            "groups",
            format!("'{}' with {missing} missing values", self.groups),
            "a column with a group in every row",
        )?;
        // The groups sorted, as numpy's unique, and the place of each row's.
        let (names, codes) = crate::models::label_codes(dataset, &self.groups)?;
        let codes: Vec<usize> = codes
            .f64()?
            .into_no_null_iter()
            .map(|c| c as usize)
            .collect();
        let groups: usize = names.len();
        crate::models::rule(
            (2..=groups).contains(&k),
            "n_splits",
            format!("{k} folds of {groups} groups"),
            "2 folds or more, and at most one fold per group",
        )?;
        let mut fold_of: Vec<usize> = vec![0; groups];
        if self.shuffle {
            let mut order: Vec<usize> = (0..groups).collect();
            Mt19937::new(self.random_state).shuffle(&mut order);
            // numpy's array_split: the first `groups % k` parts have one more.
            let mut order = order.into_iter();
            for fold in 0..k {
                let size: usize = groups / k + usize::from(fold < groups % k);
                order
                    .by_ref()
                    .take(size)
                    .for_each(|group| fold_of[group] = fold);
            }
        } else {
            let mut rows: Vec<usize> = vec![0; groups];
            codes.iter().for_each(|code| rows[*code] += 1);
            // A stable sort, then reversed: of two groups of one size the later name first.
            let mut order: Vec<usize> = (0..groups).collect();
            order.sort_by_key(|group| rows[*group]);
            let mut load: Vec<usize> = vec![0; k];
            for group in order.into_iter().rev() {
                let lightest: usize =
                    (1..k).fold(
                        0,
                        |best, fold| if load[fold] < load[best] { fold } else { best },
                    );
                load[lightest] += rows[group];
                fold_of[group] = lightest;
            }
        }
        let mut tests: Vec<Vec<IdxSize>> = vec![Vec::new(); k];
        codes
            .iter()
            .enumerate()
            .for_each(|(row, code)| tests[fold_of[*code]].push(row as IdxSize));
        Ok(train_and_test(tests, n))
    }
}

/// Draws `n_splits` random train and test sides, each from all the rows, like scikit-learn's
/// `ShuffleSplit`: the sizes and the number of splits are free of each other, and a row can be
/// in several test sides or in none. The rows are scikit-learn's for the same `random_state`.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap(), "");
/// let folds = ShuffleSplit::new().n_splits(3).test_size(0.2).split(&ds);
/// assert_eq!(folds.len(), 3);
/// assert_eq!(folds[0].1, [8, 1]); // as drawn, with random_state 42
/// assert_eq!(folds[0].0.len(), 8);
/// let small = ShuffleSplit::new().train_size(0.5).test_size(0.25).split(&ds);
/// assert_eq!((small[0].0.len(), small[0].1.len()), (5, 3)); // the rest of the rows is left out
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.model_selection import ShuffleSplit
/// x = np.arange(10).reshape(-1, 1)
/// folds = list(ShuffleSplit(n_splits=3, test_size=0.2, random_state=42).split(x))
/// assert len(folds) == 3
/// assert folds[0][1].tolist() == [8, 1]
/// assert len(folds[0][0]) == 8
/// small = list(ShuffleSplit(train_size=0.5, test_size=0.25, random_state=42).split(x))
/// assert (len(small[0][0]), len(small[0][1])) == (5, 3)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShuffleSplit {
    n_splits: usize,
    test_size: Option<f64>,
    train_size: Option<f64>,
    random_state: u64,
}

impl Default for ShuffleSplit {
    fn default() -> Self {
        Self::new()
    }
}

/// What a side of a [`ShuffleSplit`] may be.
const SIDE: &str = "a share between 0 and 1, or a whole number of rows from 1 to one fewer than the table's, and both sides together at most the table";

impl ShuffleSplit {
    /// 10 splits with a tenth of the rows on the test side, `random_state` 42.
    pub fn new() -> Self {
        Self {
            n_splits: 10,
            test_size: None,
            train_size: None,
            random_state: 42,
        }
    }

    /// The number of splits, 1 or more. Default 10.
    #[track_caller]
    pub fn n_splits(mut self, n_splits: usize) -> Self {
        check(n_splits >= 1, "n_splits", n_splits, "1 split or more");
        self.n_splits = n_splits;
        self
    }

    /// The test side: a share of the rows between 0 and 1, or a count such as `100.0`. Default:
    /// the rows that `train_size` leaves, or 0.1 without one.
    #[track_caller]
    pub fn test_size(mut self, test_size: f64) -> Self {
        check(Self::side(test_size), "test_size", test_size, SIDE);
        self.test_size = Some(test_size);
        self
    }

    /// The train side: a share of the rows between 0 and 1, or a count. Default: the rows that
    /// `test_size` leaves.
    #[track_caller]
    pub fn train_size(mut self, train_size: f64) -> Self {
        check(Self::side(train_size), "train_size", train_size, SIDE);
        self.train_size = Some(train_size);
        self
    }

    /// The seed of the draws, 0 to 2^32 − 1 as in numpy. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        seed_rule(random_state).or_fatal();
        self.random_state = random_state;
        self
    }

    /// The number of splits.
    pub fn get_n_splits(&self) -> usize {
        self.n_splits
    }

    fn side(size: f64) -> bool {
        (size > 0.0 && size < 1.0) || (size >= 1.0 && size.fract() == 0.0)
    }

    /// The train and test rows of `n`, scikit-learn's `_validate_shuffle_split`.
    fn sizes(&self, n: usize) -> Result<(usize, usize), ModelError> {
        let count = |name: &'static str,
                     size: Option<f64>,
                     round: fn(f64) -> f64|
         -> Result<Option<usize>, ModelError> {
            let Some(size) = size else { return Ok(None) };
            crate::models::rule(
                Self::side(size) && size < (n as f64).max(1.0),
                name,
                format!("{size} of {n} rows"),
                SIDE,
            )?;
            Ok(Some(if size < 1.0 {
                round(size * n as f64) as usize
            } else {
                size as usize
            }))
        };
        let shares: bool = [self.test_size, self.train_size]
            .iter()
            .all(|s| s.is_some_and(|s| s < 1.0));
        let both: f64 = self.test_size.unwrap_or(0.0) + self.train_size.unwrap_or(0.0);
        crate::models::rule(
            !shares || both <= 1.0,
            "test_size",
            format!("a test and a train side of {both} together"),
            SIDE,
        )?;
        let test: Option<usize> = count(
            "test_size",
            self.test_size.or(self.train_size.is_none().then_some(0.1)),
            f64::ceil,
        )?;
        let train: Option<usize> = count("train_size", self.train_size, f64::floor)?;
        let test: usize = test.unwrap_or_else(|| n - train.unwrap_or(0));
        let train: usize = train.unwrap_or_else(|| n.saturating_sub(test));
        let fits: bool = train > 0 && test > 0 && train.saturating_add(test) <= n;
        crate::models::rule(
            fits,
            "test_size",
            format!("{test} test rows and {train} train rows of {n}"),
            SIDE,
        )?;
        Ok((train, test))
    }

    /// The train and test rows of each split, in the order they were drawn, as scikit-learn
    /// gives them.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset) -> Vec<Fold> {
        self.try_split(dataset).or_fatal()
    }

    /// [`ShuffleSplit::split`] that returns the error: sides that don't fit the rows.
    pub fn try_split(&self, dataset: &Dataset) -> Result<Vec<Fold>, ModelError> {
        seed_rule(self.random_state)?;
        let n: usize = dataset.height();
        let (train, test): (usize, usize) = self.sizes(n)?;
        let mut rng: Mt19937 = Mt19937::new(self.random_state);
        Ok((0..self.n_splits)
            .map(|_| {
                let mut order: Vec<IdxSize> = (0..n as IdxSize).collect();
                rng.shuffle(&mut order);
                (order[test..test + train].to_vec(), order[..test].to_vec())
            })
            .collect())
    }
}

/// Splits rows that lie in time order, like scikit-learn's `TimeSeriesSplit`: each test side is
/// the next run of rows, and the model trains only on the rows before it, so it never learns
/// from the future. Sort the table by its date first ([`Dataset::sort_values`]).
///
/// The first training side is the shortest and each one after it holds the earlier test rows
/// too, up to `max_train_size` rows. `gap` rows between the two sides are left out.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("day" => [0, 1, 2, 3, 4, 5]).unwrap(), "");
/// let folds = TimeSeriesSplit::new().n_splits(3).split(&ds);
/// assert_eq!(folds[0], (vec![0, 1, 2], vec![3]));
/// assert_eq!(folds[2], (vec![0, 1, 2, 3, 4], vec![5]));
/// let last = TimeSeriesSplit::new().n_splits(2).test_size(2).gap(1).max_train_size(2).split(&ds);
/// assert_eq!(last[1], (vec![1, 2], vec![4, 5])); // row 3 is the gap
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.model_selection import TimeSeriesSplit
/// x = np.arange(6).reshape(-1, 1)
/// folds = [(a.tolist(), b.tolist()) for a, b in TimeSeriesSplit(n_splits=3).split(x)]
/// assert folds[0] == ([0, 1, 2], [3])
/// assert folds[2] == ([0, 1, 2, 3, 4], [5])
/// cv = TimeSeriesSplit(n_splits=2, test_size=2, gap=1, max_train_size=2)
/// last = [(a.tolist(), b.tolist()) for a, b in cv.split(x)]
/// assert last[1] == ([1, 2], [4, 5])
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeSeriesSplit {
    n_splits: usize,
    max_train_size: Option<usize>,
    test_size: Option<usize>,
    gap: usize,
}

impl Default for TimeSeriesSplit {
    fn default() -> Self {
        Self::new()
    }
}

impl TimeSeriesSplit {
    /// 5 splits, no limit on the training rows, no gap.
    pub fn new() -> Self {
        Self {
            n_splits: 5,
            max_train_size: None,
            test_size: None,
            gap: 0,
        }
    }

    /// The number of splits, 2 or more. Default 5.
    #[track_caller]
    pub fn n_splits(mut self, n_splits: usize) -> Self {
        check(n_splits >= 2, "n_splits", n_splits, "2 splits or more");
        self.n_splits = n_splits;
        self
    }

    /// The most rows a training side holds, the ones nearest the test side. Default: all.
    #[track_caller]
    pub fn max_train_size(mut self, max_train_size: usize) -> Self {
        check(
            max_train_size >= 1,
            "max_train_size",
            max_train_size,
            "1 row or more",
        );
        self.max_train_size = Some(max_train_size);
        self
    }

    /// The rows of each test side. Default: the rows ÷ (`n_splits` + 1), rounded down.
    #[track_caller]
    pub fn test_size(mut self, test_size: usize) -> Self {
        check(test_size >= 1, "test_size", test_size, "1 row or more");
        self.test_size = Some(test_size);
        self
    }

    /// The rows left out between a training side and its test side, for a target that looks some
    /// days ahead. Default 0.
    pub fn gap(mut self, gap: usize) -> Self {
        self.gap = gap;
        self
    }

    /// The number of splits.
    pub fn get_n_splits(&self) -> usize {
        self.n_splits
    }

    /// The train and test rows of each split.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset) -> Vec<Fold> {
        self.try_split(dataset).or_fatal()
    }

    /// [`TimeSeriesSplit::split`] that returns the error: too few rows for the splits.
    pub fn try_split(&self, dataset: &Dataset) -> Result<Vec<Fold>, ModelError> {
        let (n, k): (usize, usize) = (dataset.height(), self.n_splits);
        let expected: &str =
            "fewer splits, a smaller test_size or a smaller gap: each training side needs a row";
        crate::models::rule(
            k >= 2 && k < n,
            "n_splits",
            format!("{k} splits of {n} rows"),
            expected,
        )?;
        let test: usize = self.test_size.unwrap_or(n / (k + 1));
        let used: Option<usize> = test
            .checked_mul(k)
            .and_then(|tests| tests.checked_add(self.gap))
            .filter(|used| test > 0 && *used < n);
        crate::models::rule(
            used.is_some(),
            "n_splits",
            format!(
                "{k} splits of {n} rows with test_size {test} and gap {}",
                self.gap
            ),
            expected,
        )?;
        Ok((0..k)
            .map(|i| {
                let start: usize = n - (k - i) * test;
                let end: usize = start - self.gap;
                let from: usize = self
                    .max_train_size
                    .map_or(0, |most| end.saturating_sub(most));
                let rows = |range: std::ops::Range<usize>| {
                    range.map(|row| row as IdxSize).collect::<Vec<IdxSize>>()
                };
                (rows(from..end), rows(start..start + test))
            })
            .collect())
    }
}

/// A shuffled [`KFold`] run `n_repeats` times, each time shuffled anew, like scikit-learn's
/// `RepeatedKFold`: `n_splits × n_repeats` scores, whose mean moves less with the luck of one
/// split. The folds are scikit-learn's for the same `random_state`. As there, the folds are not
/// stratified, for a classifier too.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [0, 1, 2, 3, 4, 5]).unwrap(), "");
/// let folds = RepeatedKFold::new().n_splits(2).n_repeats(3).split(&ds);
/// assert_eq!(folds.len(), 6);
/// assert_eq!(folds[0].1, [0, 1, 5]); // scikit-learn's, with random_state 42
/// assert_ne!(folds[0].1, folds[2].1); // the second time is another shuffle
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.model_selection import RepeatedKFold
/// x = np.arange(6).reshape(-1, 1)
/// folds = list(RepeatedKFold(n_splits=2, n_repeats=3, random_state=42).split(x))
/// assert len(folds) == 6
/// assert folds[0][1].tolist() == [0, 1, 5]
/// assert folds[0][1].tolist() != folds[2][1].tolist()
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepeatedKFold {
    n_splits: usize,
    n_repeats: usize,
    random_state: u64,
}

impl Default for RepeatedKFold {
    fn default() -> Self {
        Self::new()
    }
}

impl RepeatedKFold {
    /// 5 folds, 10 times, `random_state` 42.
    pub fn new() -> Self {
        Self {
            n_splits: 5,
            n_repeats: 10,
            random_state: 42,
        }
    }

    /// The number of folds of each repeat, 2 or more. Default 5.
    #[track_caller]
    pub fn n_splits(mut self, n_splits: usize) -> Self {
        check(n_splits >= 2, "n_splits", n_splits, "2 folds or more");
        self.n_splits = n_splits;
        self
    }

    /// How many times the folds are made, 1 or more. Default 10.
    #[track_caller]
    pub fn n_repeats(mut self, n_repeats: usize) -> Self {
        check(n_repeats >= 1, "n_repeats", n_repeats, "1 repeat or more");
        self.n_repeats = n_repeats;
        self
    }

    /// The seed of the shuffles, 0 to 2^32 − 1 as in numpy. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        seed_rule(random_state).or_fatal();
        self.random_state = random_state;
        self
    }

    /// The number of folds in all: `n_splits × n_repeats`.
    pub fn get_n_splits(&self) -> usize {
        self.n_splits.saturating_mul(self.n_repeats)
    }

    /// The train and test rows of each fold, one repeat after the other.
    #[track_caller]
    pub fn split(&self, dataset: &Dataset) -> Vec<Fold> {
        self.try_split(dataset).or_fatal()
    }

    /// [`RepeatedKFold::split`] that returns the error: more folds than rows.
    pub fn try_split(&self, dataset: &Dataset) -> Result<Vec<Fold>, ModelError> {
        seed_rule(self.random_state)?;
        let n: usize = dataset.height();
        // One generator for every repeat, as scikit-learn's.
        let mut rng: Mt19937 = Mt19937::new(self.random_state);
        let mut folds: Vec<Fold> = Vec::new();
        for _ in 0..self.n_repeats {
            folds.extend(train_and_test(
                KFold::cut(self.n_splits, n, Some(&mut rng))?,
                n,
            ));
        }
        Ok(folds)
    }
}

fn too_many_folds(k: usize, n: usize) -> Result<(), ModelError> {
    // Below 2 too: a splitter read from a file ran no setter, and 0 folds divide by 0.
    if k < 2 || k > n {
        return Err(ModelError::InvalidSetting {
            setting: "n_splits",
            value: format!("{k} folds of {n} rows"),
            expected: "2 folds or more, and at most one fold per row",
        });
    }
    Ok(())
}

/// The train rows of each fold: every row not in its test rows.
fn train_and_test(tests: Vec<Vec<IdxSize>>, n: usize) -> Vec<Fold> {
    let mut fold_of: Vec<usize> = vec![0; n];
    for (i, rows) in tests.iter().enumerate() {
        rows.iter().for_each(|row| fold_of[*row as usize] = i);
    }
    tests
        .into_iter()
        .enumerate()
        .map(|(i, test)| {
            let train: Vec<IdxSize> = (0..n as IdxSize)
                .filter(|row| fold_of[*row as usize] != i)
                .collect();
            (train, test)
        })
        .collect()
}

/// How the rows are cut into folds: a number of folds, or a splitter. An integer `cv` is
/// scikit-learn's: `StratifiedKFold(cv)` for a classifier, `KFold(cv)` for a regressor, not
/// shuffled. Every function that takes `cv` takes any of them:
/// `cross_val_score(&model, &ds, "y", 5, "")` or
/// `cross_val_score(&model, &ds, "y", KFold::new().shuffle(true), "")`.
///
/// [`cross_val_predict`] and the stacks need each row in one test side, so they refuse
/// [`ShuffleSplit`], [`TimeSeriesSplit`] and [`RepeatedKFold`], as scikit-learn does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Cv {
    /// A number of folds, 2 or more.
    Folds(usize),
    /// A splitter.
    Splitter(Splitter),
}

impl From<usize> for Cv {
    fn from(folds: usize) -> Self {
        Cv::Folds(folds)
    }
}

/// So that a literal such as `5` is a `Cv`: Rust reads an untyped integer as `i32`. A negative
/// count is refused where the folds are made.
impl From<i32> for Cv {
    fn from(folds: i32) -> Self {
        Cv::Folds(usize::try_from(folds).unwrap_or(0))
    }
}

/// [`Splitter`] and a `From` for each splitter, so that every function with a `cv` takes it.
macro_rules! splitters {
    ($($name:ident),*) => {
        /// A splitter that [`Cv`] holds.
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        #[non_exhaustive]
        pub enum Splitter {
            $(#[doc = concat!("[`", stringify!($name), "`].")] $name($name),)*
        }

        $(impl From<$name> for Cv {
            fn from(splitter: $name) -> Self {
                Cv::Splitter(Splitter::$name(splitter))
            }
        })*

        impl Cv {
            /// The number of folds.
            pub fn n_splits(&self) -> usize {
                match self {
                    Cv::Folds(k) => *k,
                    $(Cv::Splitter(Splitter::$name(s)) => s.get_n_splits(),)*
                }
            }
        }
    };
}

splitters!(
    KFold,
    StratifiedKFold,
    GroupKFold,
    ShuffleSplit,
    TimeSeriesSplit,
    RepeatedKFold
);

impl Cv {
    pub(crate) fn check(&self) -> Result<(), ModelError> {
        let seed: u64 = match self {
            Cv::Splitter(Splitter::KFold(s)) => s.random_state,
            Cv::Splitter(Splitter::StratifiedKFold(s)) => s.random_state,
            Cv::Splitter(Splitter::GroupKFold(s)) => s.random_state,
            Cv::Splitter(Splitter::ShuffleSplit(s)) => s.random_state,
            Cv::Splitter(Splitter::RepeatedKFold(s)) => s.random_state,
            Cv::Splitter(Splitter::TimeSeriesSplit(_)) | Cv::Folds(_) => 0,
        };
        seed_rule(seed)?;
        let least: usize = if matches!(self, Cv::Splitter(Splitter::ShuffleSplit(_))) {
            1
        } else {
            2
        };
        crate::models::rule(
            self.n_splits() >= least,
            "cv",
            self.n_splits(),
            "2 folds or more",
        )
    }

    /// The column that names each row's group, for a [`GroupKFold`].
    fn groups(&self) -> Option<&str> {
        match self {
            Cv::Splitter(Splitter::GroupKFold(s)) => Some(&s.groups),
            _ => None,
        }
    }

    /// [`Cv::check`] for a model that makes folds inside its own `fit`, which has only its
    /// features: scikit-learn's have no `groups` there either.
    pub(crate) fn check_without_groups(&self) -> Result<(), ModelError> {
        let expected: &str = "a splitter without groups inside a model; GroupKFold goes to cross_val_score, cross_val_predict, the curves and the searches";
        crate::models::rule(self.groups().is_none(), "cv", "GroupKFold", expected)?;
        self.check()
    }

    /// The train and test rows of each fold.
    pub(crate) fn folds(
        &self,
        dataset: &Dataset,
        target: &str,
        classifier: bool,
    ) -> Result<Vec<Fold>, ModelError> {
        self.check()?;
        match self {
            Cv::Folds(k) if classifier => StratifiedKFold::new()
                .n_splits(*k)
                .try_split(dataset, target),
            Cv::Folds(k) => KFold::new().n_splits(*k).try_split(dataset),
            Cv::Splitter(Splitter::KFold(s)) => s.try_split(dataset),
            Cv::Splitter(Splitter::StratifiedKFold(s)) => s.try_split(dataset, target),
            Cv::Splitter(Splitter::GroupKFold(s)) => s.try_split(dataset),
            Cv::Splitter(Splitter::ShuffleSplit(s)) => s.try_split(dataset),
            Cv::Splitter(Splitter::TimeSeriesSplit(s)) => s.try_split(dataset),
            Cv::Splitter(Splitter::RepeatedKFold(s)) => s.try_split(dataset),
        }
    }

    /// The folds of `dataset`, and the table `model` trains on when that is not `dataset`: without
    /// the groups column, which only makes the folds, and without the columns that
    /// [`trainable_for`](crate::models::trainable_for) leaves out. The folds come first: a column
    /// of many groups looks like an identifier, which would be left out before them.
    pub(crate) fn prepare<M: Model + ?Sized>(
        &self,
        model: &M,
        dataset: &Dataset,
        target: &str,
    ) -> Result<(Vec<Fold>, Option<Dataset>), ModelError> {
        if dataset.height() == 0 {
            return Err(ModelError::NoRows);
        }
        // A ranker learns from whole queries: a number of folds deals them out, not the rows.
        let folds: Vec<Fold> = match (model.query(), self) {
            (Some(query), Cv::Folds(k)) => {
                self.check()?;
                Cv::from(GroupKFold {
                    n_splits: *k,
                    ..GroupKFold::new(query)
                })
                .folds(dataset, target, false)?
            }
            (query, _) => {
                let whole: bool = query.is_none() || self.groups() == query;
                crate::models::rule(
                    whole,
                    "cv",
                    "a splitter of rows",
                    "a number of folds, or GroupKFold on the query column: a ranker learns from whole queries",
                )?;
                self.folds(dataset, target, model.is_classifier())?
            }
        };
        let without: Option<Dataset> = self
            .groups()
            .filter(|g| *g != target && Some(*g) != model.query())
            .map(|g| dataset.try_drop(&[g]))
            .transpose()?;
        let reduced: Option<Dataset> =
            crate::models::trainable_for(model, without.as_ref().unwrap_or(dataset), target)?;
        Ok((folds, reduced.or(without)))
    }
}

/// The train and test rows of each fold, as datasets of their own.
pub(crate) fn sides(
    dataset: &Dataset,
    folds: Vec<Fold>,
) -> Result<Vec<(Dataset, Dataset)>, ModelError> {
    (folds.into_iter())
        .map(|(train, test)| Ok((take(dataset, train)?, take(dataset, test)?)))
        .collect()
}

/// The out-of-fold predictions of `model`: each row is predicted by a copy of the model that
/// trained on the other folds, like scikit-learn's `cross_val_predict`. These are the columns
/// a stacking model learns from, and what Kaggle solutions save as "OOF" files.
///
/// `method` is `"predict"` (one column, named after the target) or, for a classifier,
/// `"predict_proba"` (one column per class). `cv` is a fold count or a splitter ([`Cv`]) that
/// tests every row once. The
/// rows come back in the order of `dataset`. The folds train in parallel on the Polars pool,
/// outside the model cache.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///         "y" => [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
///     )
///     .unwrap(),
///     "",
/// );
/// let oof = cross_val_predict(&LinearRegression::new(), &ds, "y", 4, "predict");
/// let predicted: Vec<f64> = oof.to_list("y");
/// assert!(predicted.iter().zip(1..).all(|(p, i)| (p - 2.0 * i as f64).abs() < 1e-9));
///
/// let labels = Dataset::new(
///     df!(
///         "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///         "y" => ["a", "a", "b", "a", "b", "b", "a", "b"],
///     )
///     .unwrap(),
///     "",
/// );
/// let cv = StratifiedKFold::new().n_splits(2).shuffle(true);
/// let proba = cross_val_predict(&LogisticRegression::new(), &labels, "y", cv, "predict_proba");
/// assert_eq!(proba.columns(), ["a", "b"]);
/// assert_eq!(proba.height(), 8);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.linear_model import LinearRegression, LogisticRegression
/// from sklearn.model_selection import StratifiedKFold, cross_val_predict
/// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
/// ds["y"] = 2 * ds["x"]
/// oof = cross_val_predict(LinearRegression(), ds[["x"]], ds["y"], cv=4)
/// assert np.allclose(oof, ds["y"])
/// labels = ds.assign(y=["a", "a", "b", "a", "b", "b", "a", "b"])
/// cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
/// proba = cross_val_predict(LogisticRegression(), labels[["x"]], labels["y"], cv=cv, method="predict_proba")
/// assert proba.shape == (8, 2)
/// ```
#[track_caller]
pub fn cross_val_predict<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    cv: impl Into<Cv>,
    method: &str,
) -> Dataset {
    try_cross_val_predict(model, dataset, target, cv, method).or_fatal()
}

/// [`cross_val_predict`] that returns the error.
///
/// # Errors
///
/// A bad `cv` or `method`, and any error of the model's fit or predict.
pub fn try_cross_val_predict<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    cv: impl Into<Cv>,
    method: &str,
) -> Result<Dataset, ModelError> {
    let (folds, reduced): (Vec<Fold>, Option<Dataset>) =
        cv.into().prepare(model, dataset, target)?;
    oof(
        model,
        reduced.as_ref().unwrap_or(dataset),
        target,
        &folds,
        method,
    )
}

/// [`try_cross_val_predict`] on columns already chosen by `trainable`.
pub(crate) fn oof<M: Model + Clone + Send + Sync>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    folds: &[Fold],
    method: &str,
) -> Result<Dataset, ModelError> {
    let n: usize = dataset.height();
    let mut times: Vec<u32> = vec![0; n];
    folds
        .iter()
        .flat_map(|(_, test)| test)
        .for_each(|row| times[*row as usize] += 1);
    let expected: &str = "folds that test every row once (a count, KFold, StratifiedKFold or GroupKFold): each row gets one out-of-fold prediction";
    crate::models::rule(
        times.iter().all(|t| *t == 1),
        "cv",
        "a splitter that tests some rows more than once, or never",
        expected,
    )?;
    // The columns of every class in the order of the whole target's classes (2 before 10), as
    // scikit-learn's: a fold that lacks a class would put it last. `codes`: each row's class.
    let (classes, codes): (Vec<String>, Vec<usize>) = match model.is_classifier() {
        true => {
            let (classes, codes) = crate::models::label_target(dataset, target)?;
            let codes: Vec<usize> = codes
                .f64()?
                .into_no_null_iter()
                .map(|c| c as usize)
                .collect();
            (classes, codes)
        }
        false => (Vec::new(), Vec::new()),
    };
    let params: Value = model.params();
    // How many classes each training fold holds (none for a regressor).
    let seen: Vec<usize> = (folds.iter())
        .filter(|_| !classes.is_empty())
        .map(|(train, _)| {
            let mut hit: Vec<bool> = vec![false; classes.len()];
            train.iter().for_each(|r| hit[codes[*r as usize]] = true);
            hit.iter().filter(|h| **h).count()
        })
        .collect();
    let decision: bool = method == "decision_function";
    if (decision || method == "predict_proba") && seen.iter().any(|k| *k < classes.len()) {
        // scikit-learn's `_enforce_prediction_order`: one or two classes give one margin,
        // whose classes change from fold to fold.
        if let Some(k) = seen
            .iter()
            .find(|k| decision && **k < classes.len() && **k <= 2)
        {
            return Err(ModelError::InvalidSetting {
                setting: "cv",
                value: format!("a training fold with {k} of the {} classes", classes.len()),
                expected: "folds whose training rows hold every class (StratifiedKFold) for decision_function",
            });
        }
        warn(format_args!(
            "a training fold lacks a class of the {}: its column is filled in",
            classes.len()
        ));
    }
    let parts: Vec<(Vec<IdxSize>, DataFrame)> = THREAD_POOL.install(|| {
        folds
            .par_iter()
            .map(|(train, test)| {
                let mut copy: M = crate::models::fresh(model);
                copy.try_set_params(params.clone())?;
                copy.try_train(&take(dataset, train.clone())?, target)?;
                let predicted: Dataset =
                    copy.try_predict_method(&take(dataset, test.clone())?, method)?;
                Ok((test.clone(), predicted.into_dataframe()))
            })
            .collect::<Result<_, ModelError>>()
    })?;
    oof_frame(parts, n, &classes, method)
}

/// Puts the predictions of each fold back in row order, a class's column in the order of
/// `classes`. A class that a fold never saw in training has no column there: it gets 0, or the
/// lowest float in a decision function, as scikit-learn fills it (`_enforce_prediction_order`;
/// `oof` warns, and refuses the folds it can't fill).
fn oof_frame(
    parts: Vec<(Vec<IdxSize>, DataFrame)>,
    n: usize,
    classes: &[String],
    method: &str,
) -> Result<Dataset, ModelError> {
    let fill: f64 = if method == "decision_function" {
        f64::MIN
    } else {
        0.0
    };
    let mut names: Vec<PlSmallStr> = Vec::new();
    for (_, frame) in &parts {
        for name in frame.get_column_names() {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
    }
    names.sort_by_key(|name| {
        classes
            .iter()
            .position(|class| class == name.as_str())
            .unwrap_or(usize::MAX)
    });
    let float: bool = parts.iter().all(|(_, frame)| {
        frame
            .columns()
            .iter()
            .all(|c| c.dtype().is_primitive_numeric() || c.dtype().is_bool())
    }) && names.len() > 1;
    let mut stacked: Vec<DataFrame> = Vec::with_capacity(parts.len());
    let mut rows: Vec<IdxSize> = Vec::with_capacity(n);
    for (test, frame) in parts {
        let height: usize = frame.height();
        let columns: Vec<Column> = names
            .iter()
            .map(|name| match frame.column(name) {
                Ok(column) if float => column.cast(&DataType::Float64),
                Ok(column) => Ok(column.clone()),
                Err(_) => Ok(Column::new(name.clone(), vec![fill; height])),
            })
            .collect::<Result<_, _>>()?;
        stacked.push(DataFrame::new(height, columns)?);
        rows.extend(test);
    }
    let mut all: DataFrame = stacked.remove(0);
    for frame in &stacked {
        all.vstack_mut(frame)?;
    }
    // `rows[i]` is the dataset row of stacked row i; invert it.
    let mut place: Vec<IdxSize> = vec![0; n];
    for (i, row) in rows.iter().enumerate() {
        place[*row as usize] = i as IdxSize;
    }
    let mut ordered: DataFrame = all.take(&IdxCa::from_vec(PlSmallStr::EMPTY, place))?;
    ordered.rechunk_mut_par();
    Ok(Dataset::new(ordered, ""))
}

#[cfg(test)]
mod tests {
    /// `np.random.RandomState(42).normal(size=5)`.
    #[test]
    fn the_normals_are_numpy_s() {
        let want = [
            0.4967141530112327,
            -0.13826430117118466,
            0.6476885381006925,
            1.5230298564080254,
            -0.23415337472333597,
        ];
        assert_eq!(super::Mt19937::new(42).normals(5), want);
    }

    use polars::df;

    use super::*;

    #[test]
    fn a_decision_function_of_two_classes_in_a_three_class_target_is_refused() {
        // scikit-learn: "Only 2 class/es in training fold, but 3 in overall dataset. This is
        // not supported for decision_function with imbalanced folds."; StratifiedKFold works.
        let x: Vec<f64> = (0..9).map(f64::from).collect();
        let ds: Dataset = Dataset::new(
            df!("x" => &x, "y" => ["a", "a", "a", "b", "b", "b", "c", "c", "c"]).unwrap(),
            "",
        );
        let ridge = crate::models::RidgeClassifier::new();
        let error = try_cross_val_predict(
            &ridge,
            &ds,
            "y",
            KFold::new().n_splits(3),
            "decision_function",
        )
        .unwrap_err();
        assert!(
            matches!(error, ModelError::InvalidSetting { setting: "cv", .. }),
            "{error}"
        );
        // Two classes, a training fold of one: "Only 1 class/es in training fold, but 2".
        let x: Vec<f64> = (0..6).map(f64::from).collect();
        let pair: Dataset = Dataset::new(
            df!("x" => &x, "y" => ["a", "a", "a", "b", "b", "b"]).unwrap(),
            "",
        );
        let result = try_cross_val_predict(
            &ridge,
            &pair,
            "y",
            KFold::new().n_splits(2),
            "decision_function",
        );
        assert!(
            matches!(
                result,
                Err(ModelError::InvalidSetting { setting: "cv", .. })
            ),
            "{result:?}"
        );
        let oof: Dataset = try_cross_val_predict(
            &ridge,
            &ds,
            "y",
            StratifiedKFold::new().n_splits(3),
            "decision_function",
        )
        .unwrap();
        assert_eq!(
            (oof.columns(), oof.height()),
            (vec!["a".to_string(), "b".into(), "c".into()], 9)
        );
        // cross_val_predict(RidgeClassifier(), x, y, cv=StratifiedKFold(3), method="decision_function")[0]
        let first: Vec<f64> = oof.columns().iter().map(|c| oof.to_list(c)[0]).collect();
        assert!(
            first
                .iter()
                .zip([1.0693, -0.3333, -1.7359])
                .all(|(g, w)| (g - w).abs() < 1e-4),
            "{first:?}"
        );
    }

    #[test]
    fn stratified_folds_refuse_a_continuous_target() {
        // scikit-learn: "Supported target types are: ('binary', 'multiclass'). Got 'continuous'".
        let x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
        let ds: Dataset = Dataset::new(df!("x" => &x, "y" => [0.1, 0.1, 0.2, 0.2]).unwrap(), "");
        let error = StratifiedKFold::new()
            .n_splits(2)
            .try_split(&ds, "y")
            .unwrap_err();
        assert!(
            matches!(error, ModelError::ContinuousTarget { .. }),
            "{error}"
        );
        let ds: Dataset = Dataset::new(df!("x" => &x, "y" => [0.0, 0.0, 1.0, 1.0]).unwrap(), "");
        let tests: Vec<Vec<IdxSize>> = StratifiedKFold::new()
            .n_splits(2)
            .try_split(&ds, "y")
            .unwrap()
            .into_iter()
            .map(|(_, test)| test)
            .collect();
        assert_eq!(tests, [vec![0, 2], vec![1, 3]]);
    }

    #[test]
    #[should_panic(expected = "4294967295")]
    fn a_seed_numpy_refuses_is_refused() {
        // scikit-learn: random_state must be in [0, 4294967295].
        let _ = KFold::new().shuffle(true).random_state(1 << 32);
    }

    #[test]
    fn oof_columns_follow_the_whole_target_s_classes() {
        // The first training fold lacks `a` (2): scikit-learn still gives a, b, c (2, 5, 10),
        // with 0 for the class a fold never saw.
        let x: Vec<f64> = (0..9).map(f64::from).collect();
        let want_a: [[f64; 3]; 9] = [
            [0., 1., 0.],
            [0., 1., 0.],
            [0., 1., 0.],
            [1., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 1., 0.],
            [0., 1., 0.],
            [0., 1., 0.],
        ];
        let want_2: [[f64; 3]; 9] = [
            [0., 0., 1.],
            [0., 0., 1.],
            [0., 0., 1.],
            [1., 0., 0.],
            [1., 0., 0.],
            [0., 0., 1.],
            [0., 0., 1.],
            [0., 0., 1.],
            [0., 0., 1.],
        ];
        let text: Dataset = Dataset::new(
            df!("x" => &x, "y" => ["a", "a", "a", "b", "c", "b", "b", "c", "c"]).unwrap(),
            "",
        );
        let numbers: Dataset = Dataset::new(
            df!("x" => &x, "y" => [2, 2, 2, 10, 5, 10, 10, 5, 5]).unwrap(),
            "",
        );
        for (ds, names, want) in [
            (text, ["a", "b", "c"], want_a),
            (numbers, ["2", "5", "10"], want_2),
        ] {
            let tree = crate::models::DecisionTreeClassifier::new();
            let oof: Dataset =
                cross_val_predict(&tree, &ds, "y", KFold::new().n_splits(3), "predict_proba");
            assert_eq!(oof.columns(), names);
            for (c, name) in names.iter().enumerate() {
                assert_eq!(
                    oof.to_list(name),
                    want.iter().map(|row| row[c]).collect::<Vec<f64>>(),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn nan_is_missing_in_a_class_target() {
        let y = [
            Some(0.0),
            Some(0.0),
            None,
            None,
            Some(f64::NAN),
            Some(f64::NAN),
        ];
        let ds: Dataset = Dataset::new(
            df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y" => y).unwrap(),
            "",
        );
        // Stratifiers: null and NaN are one class, so 2 classes and no class of 2 rows.
        let folds: Vec<Fold> = StratifiedKFold::new()
            .n_splits(4)
            .try_split(&ds, "y")
            .unwrap();
        assert_eq!(folds.len(), 4);
        // Two classes fit in a test side of 2 rows; three would not.
        let (_, test) = crate::dataset::split::try_train_test_split(&ds, 2.0, 0, "y").unwrap();
        assert_eq!(test.to_list("y").iter().filter(|v| **v == 0.0).count(), 1);
        // A classifier refuses it, as scikit-learn does ("Input y contains NaN").
        let nan: Dataset = Dataset::new(
            df!("x" => [1.0, 2.0, 3.0], "y" => [0.0, 1.0, f64::NAN]).unwrap(),
            "",
        );
        let error = crate::models::label_target(&nan, "y").unwrap_err();
        assert!(matches!(error, ModelError::NotFinite { .. }), "{error}");
    }

    #[test]
    fn the_generator_is_numpys() {
        // np.random.RandomState(42).shuffle(np.arange(10))
        let mut items: Vec<u32> = (0..10).collect();
        Mt19937::new(42).shuffle(&mut items);
        assert_eq!(items, [8, 1, 5, 0, 7, 2, 9, 4, 3, 6]);
    }

    #[test]
    fn bad_folds_are_refused() {
        let ds: Dataset = Dataset::new(df!("y" => [1, 1, 2]).unwrap(), "");
        assert!(KFold::new().n_splits(4).try_split(&ds).is_err_and(|e| {
            format!("{e:?}").starts_with(r#"InvalidSetting { setting: "n_splits""#)
        }));
        assert!(
            StratifiedKFold::new()
                .n_splits(3)
                .try_split(&ds, "y")
                .is_err_and(
                    |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "n_splits""#)
                )
        );
        assert!(
            Cv::from(1)
                .check()
                .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "cv""#))
        );
        assert!(
            Cv::from(-3)
                .check()
                .is_err_and(|e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "cv""#))
        );
    }

    #[test]
    fn cv_keeps_a_plain_count_as_a_number_in_json() {
        assert_eq!(
            serde_json::to_value(Cv::from(5)).unwrap(),
            serde_json::json!(5)
        );
        let shuffled: Cv = KFold::new().shuffle(true).into();
        let back: Cv = serde_json::from_value(serde_json::to_value(&shuffled).unwrap()).unwrap();
        assert_eq!(back, shuffled);
    }

    /// scikit-learn 1.9.1's folds of 57 rows, both sides of every split in order, as one number
    /// (`digest` of analysis/2026-12-22/new-features/folds_parity.py).
    #[test]
    fn the_newer_splitters_give_scikit_learn_s_rows() {
        let digest = |folds: Vec<Fold>| -> u64 {
            let sides = folds.into_iter().flat_map(|(train, test)| [train, test]);
            sides.fold(0, |h, side| {
                std::iter::once(side.len() as IdxSize)
                    .chain(side)
                    .fold(h, |h: u64, v| {
                        h.wrapping_mul(1_000_003).wrapping_add(u64::from(v) + 1)
                    })
            })
        };
        // 12 groups of 3 to 5 rows: numbers past 10, so their order is not the text's.
        let groups: Vec<i64> = (0..57).map(|i| i * i * 7 % 23).collect();
        let text: Vec<String> = groups.iter().map(|g| format!("g{g}")).collect();
        let ds: Dataset = Dataset::new(df!("g" => groups, "t" => text).unwrap(), "");
        let group = |column: &str, k: usize| GroupKFold::new(column).n_splits(k);
        for (k, plain, text, seed_0, seed_42) in [
            (
                2,
                3687739785287969754,
                3687739785287969754,
                15597173028218795080,
                18076680917984739338,
            ),
            (
                5,
                5693485890698718004,
                2440250361032915744,
                15433437156648349758,
                7835376070974382396,
            ),
            (
                12,
                12740859173666933774,
                1046360531223066830,
                9734102927758906522,
                2905946914714475770_u64,
            ),
        ] {
            assert_eq!(digest(group("g", k).split(&ds)), plain, "{k}");
            assert_eq!(digest(group("t", k).split(&ds)), text, "{k} text");
            assert_eq!(
                digest(group("g", k).shuffle(true).random_state(0).split(&ds)),
                seed_0,
                "{k}"
            );
            assert_eq!(
                digest(group("g", k).shuffle(true).split(&ds)),
                seed_42,
                "{k}"
            );
        }
        let shuffled: ShuffleSplit = ShuffleSplit::new().n_splits(4);
        for (splitter, want) in [
            (shuffled, 3690945208293987744),
            (shuffled.test_size(0.25), 16796894902611216416),
            (shuffled.train_size(0.7), 12754911275053660552),
            (
                shuffled.test_size(0.2).train_size(0.5),
                17301997115217646454,
            ),
            (shuffled.test_size(7.0), 6093979478083879664),
            (shuffled.train_size(30.0), 11134041027657471680),
            (
                shuffled.test_size(7.0).train_size(0.5),
                12727270780389095404,
            ),
            (
                shuffled.test_size(0.3).train_size(0.7),
                12754911275053660552,
            ),
            (
                shuffled.test_size(1.0).train_size(1.0),
                3321749164079071540_u64,
            ),
        ] {
            assert_eq!(digest(splitter.split(&ds)), want, "{splitter:?}");
        }
        let time: TimeSeriesSplit = TimeSeriesSplit::new();
        for (splitter, want) in [
            (time, 8259978625444105334),
            (time.n_splits(3), 613500161043310165),
            (time.max_train_size(10), 3182978912914110381),
            (time.test_size(4).gap(3), 12973356892861554119),
            (
                time.n_splits(2).test_size(25).max_train_size(3).gap(2),
                16052112719233357370_u64,
            ),
        ] {
            assert_eq!(digest(splitter.split(&ds)), want, "{splitter:?}");
        }
        for (k, repeats, seed, want) in [
            (5, 10, 42, 3513910372851913142),
            (2, 3, 0, 14559243283318348126),
            (57, 2, 7, 5168894081416141328_u64),
        ] {
            let splitter = RepeatedKFold::new()
                .n_splits(k)
                .n_repeats(repeats)
                .random_state(seed);
            let folds: Vec<Fold> = splitter.split(&ds);
            assert_eq!(folds.len(), splitter.get_n_splits());
            assert_eq!(digest(folds), want, "{splitter:?}");
        }
    }

    #[test]
    fn a_splitter_that_can_t_cut_the_rows_says_so() {
        let ds: Dataset = Dataset::new(df!("g" => [Some("a"), Some("a"), Some("b"), Some("b"), None], "y" => [1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(), "");
        let setting = |result: Result<Vec<Fold>, ModelError>| match result {
            Err(ModelError::InvalidSetting { setting, .. }) => setting,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            setting(GroupKFold::new("g").n_splits(2).try_split(&ds)),
            "groups"
        );
        assert_eq!(
            setting(GroupKFold::new("g").n_splits(3).try_split(&ds.iloc(0..4))),
            "n_splits"
        );
        assert!(matches!(
            GroupKFold::new("G").try_split(&ds),
            Err(ModelError::Dataset(_))
        ));
        assert_eq!(
            setting(ShuffleSplit::new().test_size(5.0).try_split(&ds)),
            "test_size"
        );
        assert_eq!(
            setting(
                ShuffleSplit::new()
                    .test_size(0.6)
                    .train_size(0.6)
                    .try_split(&ds)
            ),
            "test_size"
        );
        assert_eq!(
            setting(
                ShuffleSplit::new()
                    .test_size(3.0)
                    .train_size(3.0)
                    .try_split(&ds)
            ),
            "test_size"
        );
        assert_eq!(
            setting(ShuffleSplit::new().train_size(0.1).try_split(&ds)),
            "test_size"
        ); // no train row
        assert_eq!(
            setting(ShuffleSplit::new().try_split(&ds.iloc(0..0))),
            "test_size"
        );
        assert_eq!(setting(TimeSeriesSplit::new().try_split(&ds)), "n_splits"); // 5 splits of 5 rows
        assert_eq!(
            setting(TimeSeriesSplit::new().n_splits(2).gap(3).try_split(&ds)),
            "n_splits"
        );
        assert_eq!(
            setting(
                TimeSeriesSplit::new()
                    .n_splits(2)
                    .test_size(usize::MAX)
                    .try_split(&ds)
            ),
            "n_splits"
        );
        assert_eq!(
            setting(RepeatedKFold::new().n_splits(6).try_split(&ds)),
            "n_splits"
        );
        // A row tested twice, or never, has no one out-of-fold prediction.
        let xy: Dataset = Dataset::new(df!("x" => (0..12).map(f64::from).collect::<Vec<f64>>(), "y" => (0..12).map(|i| f64::from(i % 5)).collect::<Vec<f64>>()).unwrap(), "");
        let model = crate::models::LinearRegression::new();
        for cv in [
            Cv::from(ShuffleSplit::new()),
            TimeSeriesSplit::new().into(),
            RepeatedKFold::new().into(),
        ] {
            let json: serde_json::Value = serde_json::to_value(&cv).unwrap();
            assert_eq!(serde_json::from_value::<Cv>(json).unwrap(), cv);
            assert!(matches!(
                try_cross_val_predict(&model, &xy, "y", cv, "predict"),
                Err(ModelError::InvalidSetting { setting: "cv", .. })
            ));
        }
    }

    /// The groups column makes the folds and is no feature, even when it reads as an identifier
    /// (which `fit` leaves out) or as a number (which would train).
    #[test]
    fn the_groups_column_only_makes_the_folds() {
        use crate::models::{GridSearchCV, LinearRegression, Model, cross_val_score};
        let i: Vec<i64> = (0..60).collect();
        let a: Vec<f64> = i.iter().map(|i| (i * 7 % 11) as f64).collect();
        let b: Vec<f64> = i.iter().map(|i| (i * 5 % 13) as f64).collect();
        let y: Vec<f64> = i
            .iter()
            .map(|i| (2 * (i * 7 % 11) - i * 5 % 13 + i % 4) as f64)
            .collect();
        let g: Vec<i64> = i.iter().map(|i| i * i % 9).collect();
        let ds: Dataset = Dataset::new(
            df!("a" => a, "g" => g, "b" => b, "y" => y, "id" => i).unwrap(),
            "",
        );
        let cv: GroupKFold = GroupKFold::new("g").n_splits(3);
        let model: LinearRegression = LinearRegression::new();
        let scores: Vec<f64> = cross_val_score(&model, &ds, "y", cv.clone(), "r2");
        let want: [f64; 3] = [0.979900115859463, 0.9825747211988034, 0.9666016848892501];
        assert!(
            scores
                .iter()
                .zip(want)
                .all(|(got, want)| (got - want).abs() < 1e-12),
            "{scores:?}"
        );
        let oof: Dataset = cross_val_predict(&model, &ds, "y", cv.clone(), "predict");
        assert_eq!(oof.height(), 60);
        // One group a row: 60 groups, an identifier.
        assert_eq!(
            cross_val_score(&model, &ds, "y", GroupKFold::new("id").n_splits(4), "").len(),
            4
        );
        let mut search = GridSearchCV::new(model.clone())
            .param_grid("fit_intercept", [true, false])
            .cv(cv.clone());
        search.fit(&ds, "y");
        assert_eq!(
            search.best_estimator_.as_ref().unwrap().feature_names_in_,
            ["a", "b"]
        );
        // Inside a model there is no groups column to read.
        let stack = std::panic::catch_unwind(|| crate::models::StackingRegressor::new().cv(cv));
        assert!(stack.is_err());
    }

    /// scikit-learn 1.9 on `table()`: analysis/2026-11-18/new-features/folds-parity.py.
    #[test]
    fn shuffled_folds_and_oof_predictions_are_scikit_learn_s() {
        use crate::models::{LinearRegression, LogisticRegression, tree::tests::table};
        let ds: Dataset = table();
        let firsts = |folds: Vec<Fold>| -> Vec<Vec<IdxSize>> {
            folds
                .into_iter()
                .map(|(_, test)| test[..6].to_vec())
                .collect()
        };
        let kf: KFold = KFold::new().shuffle(true);
        assert_eq!(
            firsts(kf.split(&ds)),
            [
                [0, 5, 9, 15, 22, 25],
                [3, 6, 7, 10, 16, 17],
                [2, 11, 23, 26, 37, 38],
                [4, 8, 12, 14, 27, 28],
                [1, 13, 20, 21, 34, 43]
            ]
        );
        let skf: StratifiedKFold = StratifiedKFold::new().shuffle(true).random_state(7);
        assert_eq!(
            firsts(skf.split(&ds, "class")),
            [
                [6, 8, 13, 16, 20, 24],
                [12, 19, 23, 39, 45, 49],
                [7, 9, 10, 15, 21, 22],
                [0, 1, 2, 3, 4, 5],
                [18, 33, 34, 35, 37, 38]
            ]
        );
        let oof: Vec<f64> = cross_val_predict(
            &LinearRegression::new(),
            &ds.drop(&["class"]),
            "y",
            kf,
            "predict",
        )
        .to_list("y");
        let want = [
            1.4818751429223305,
            7.270430606855839,
            21.69133582532276,
            2.2164355483609572,
        ];
        assert!(
            oof.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{oof:?}"
        );
        assert!((oof.iter().sum::<f64>() - 6492.040540994298).abs() < 1e-7);
        let cv: StratifiedKFold = StratifiedKFold::new().shuffle(true);
        let proba: Dataset = cross_val_predict(
            &LogisticRegression::new(),
            &ds.drop(&["y"]),
            "class",
            cv,
            "predict_proba",
        );
        assert_eq!(proba.columns(), ["0", "1", "2"]);
        let first: Vec<f64> = proba.to_list("0");
        assert!((first[0] - 0.6713291198876534).abs() < 1e-6, "{}", first[0]);
        assert!((first.iter().sum::<f64>() - 114.581955820067).abs() < 1e-4);
    }
}
