//! [`RandomOverSampler`] and [`RandomUnderSampler`]: more rows of the rare classes, or fewer of
//! the frequent ones, for a model to train on (imbalanced-learn's samplers).

use indexmap::IndexMap;
use polars::prelude::IdxSize;
use serde::{Deserialize, Serialize};

use crate::{
    dataset::{Dataset, split::take},
    error::OrFatal,
    models::{
        ModelError,
        folds::{Mt19937, seed_rule},
        label_target, rule,
    },
};

/// Which classes a sampler resamples and to how many rows, imbalanced-learn's
/// `sampling_strategy`: a name, the ratio of the smaller to the larger of two classes after it
/// (`0.5`), or the rows of each class (`[("yes", 500)]`; the classes left out keep theirs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum SamplingStrategy {
    /// `"auto"`, `"minority"`, `"majority"`, `"not minority"`, `"not majority"` or `"all"`.
    Name(String),
    /// Rows of the smaller class ÷ rows of the larger one, above 0 and up to 1.
    Ratio(f64),
    /// The rows of each class after it.
    Rows(IndexMap<String, usize>),
}

impl From<&str> for SamplingStrategy {
    fn from(name: &str) -> Self {
        Self::Name(name.into())
    }
}

impl From<f64> for SamplingStrategy {
    fn from(ratio: f64) -> Self {
        Self::Ratio(ratio)
    }
}

impl<const N: usize> From<[(&str, usize); N]> for SamplingStrategy {
    fn from(rows: [(&str, usize); N]) -> Self {
        Self::Rows(
            rows.iter()
                .map(|(class, rows)| (class.to_string(), *rows))
                .collect(),
        )
    }
}

impl SamplingStrategy {
    fn check(&self, over: bool) -> Result<(), ModelError> {
        let ok: bool = match self {
            Self::Name(name) => matches!(
                (name.as_str(), over),
                ("auto" | "not minority" | "not majority" | "all", _)
                    | ("minority", true)
                    | ("majority", false)
            ),
            Self::Ratio(ratio) => *ratio > 0.0 && *ratio <= 1.0,
            Self::Rows(_) => true,
        };
        let expected: &str = match over {
            true => {
                "\"auto\", \"minority\", \"not minority\", \"not majority\", \"all\", a ratio above 0 and up to 1, or the rows of each class"
            }
            false => {
                "\"auto\", \"majority\", \"not minority\", \"not majority\", \"all\", a ratio above 0 and up to 1, or the rows of each class"
            }
        };
        rule(ok, "sampling_strategy", format!("{self:?}"), expected)
    }

    /// The rows each class has after the sampler, `None` for a class it does not touch.
    /// `counts` are the rows of `classes`, both sorted by class.
    fn wanted(
        &self,
        classes: &[String],
        counts: &[usize],
        over: bool,
    ) -> Result<Vec<Option<usize>>, ModelError> {
        // Of classes with the same count the first one is the largest, and the smallest.
        let first = |better: fn(usize, usize) -> bool| {
            (1..counts.len()).fold(0, |best, c| {
                if better(counts[c], counts[best]) {
                    c
                } else {
                    best
                }
            })
        };
        let (largest, smallest): (usize, usize) = (first(|a, b| a > b), first(|a, b| a < b));
        let goal: usize = if over {
            counts[largest]
        } else {
            counts[smallest]
        };
        let of = |takes: &dyn Fn(usize) -> bool, rows: usize| {
            (0..counts.len())
                .map(|c| takes(c).then_some(rows))
                .collect()
        };
        let wanted: Vec<Option<usize>> = match self {
            Self::Name(name) => match (name.as_str(), over) {
                ("all", _) => of(&|_| true, goal),
                ("minority", _) => of(&|c| c == smallest, goal),
                ("majority", _) => of(&|c| c == largest, goal),
                ("not majority", _) | ("auto", true) => of(&|c| c != largest, goal),
                _ => of(&|c| c != smallest, goal),
            },
            Self::Ratio(ratio) => {
                rule(
                    classes.len() == 2,
                    "sampling_strategy",
                    format!("{ratio} for the classes {classes:?}"),
                    "a ratio for two classes; for more, the rows of each class",
                )?;
                match over {
                    true => of(&|c| c != largest, (goal as f64 * ratio) as usize),
                    false => of(&|c| c != smallest, (goal as f64 / ratio) as usize),
                }
            }
            Self::Rows(rows) => {
                if let Some(class) = rows.keys().find(|class| !classes.contains(class)) {
                    return Err(ModelError::UnknownClass {
                        class: class.clone(),
                        classes: classes.to_vec(),
                    });
                }
                classes
                    .iter()
                    .map(|class| rows.get(class).copied())
                    .collect()
            }
        };
        // A ratio the classes already pass gives imbalanced-learn nothing to add either.
        let ratio: bool = matches!(self, Self::Ratio(_));
        let wrong = |(want, have): (&Option<usize>, &usize)| {
            want.is_some_and(|want| {
                if over {
                    want < *have || (ratio && want == *have)
                } else {
                    want > *have
                }
            })
        };
        if let Some(c) = wanted.iter().zip(counts).position(wrong) {
            let value: String = format!(
                "{} rows of the class '{}', which has {}",
                wanted[c].unwrap_or(0),
                classes[c],
                counts[c]
            );
            let expected: &str = if over {
                "more rows than each class has: this sampler only adds rows"
            } else {
                "fewer rows than each class has: this sampler only takes rows away"
            };
            return Err(ModelError::InvalidSetting {
                setting: "sampling_strategy",
                value,
                expected,
            });
        }
        Ok(wanted)
    }
}

/// The rows of each class of the target, sorted by class, and what a sampler makes of them.
type Classes = (Vec<Vec<IdxSize>>, Vec<Option<usize>>);

fn classes(
    dataset: &Dataset,
    target: &str,
    strategy: &SamplingStrategy,
    over: bool,
) -> Result<Classes, ModelError> {
    strategy.check(over)?;
    let (names, codes) = label_target(dataset, target)?;
    crate::models::two_classes(&names, target)?;
    let mut rows: Vec<Vec<IdxSize>> = vec![Vec::new(); names.len()];
    codes
        .f64()?
        .into_no_null_iter()
        .enumerate()
        .for_each(|(row, code)| rows[code as usize].push(row as IdxSize));
    let counts: Vec<usize> = rows.iter().map(Vec::len).collect();
    let wanted: Vec<Option<usize>> = strategy.wanted(&names, &counts, over)?;
    Ok((rows, wanted))
}

/// The setters and `fit_resample`, which both samplers have.
macro_rules! sampler {
    ($name:ident) => {
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Which classes to resample and to how many rows ([`SamplingStrategy`]). Default
            /// `"auto"`.
            #[track_caller]
            pub fn sampling_strategy(
                mut self,
                sampling_strategy: impl Into<SamplingStrategy>,
            ) -> Self {
                self.sampling_strategy = sampling_strategy.into();
                self.sampling_strategy.check(Self::OVER).or_fatal();
                self
            }

            /// The seed of the draws, 0 to 2^32 − 1 as in numpy. Default 42.
            #[track_caller]
            pub fn random_state(mut self, random_state: u64) -> Self {
                seed_rule(random_state).or_fatal();
                self.random_state = random_state;
                self
            }

            /// The resampled rows of `dataset`, whose column `target` holds the classes. Their
            /// places in `dataset` are then in `sample_indices_`.
            #[track_caller]
            pub fn fit_resample(&mut self, dataset: &Dataset, target: &str) -> Dataset {
                self.try_fit_resample(dataset, target).or_fatal()
            }

            /// `fit_resample` that returns an error instead of panicking.
            ///
            /// # Errors
            ///
            /// The checks of a classifier's target (no nulls, two classes or more),
            /// [`ModelError::UnknownClass`] for a class that is not in the target, and
            /// [`ModelError::InvalidSetting`] for a `sampling_strategy` that the counts don't
            /// allow.
            pub fn try_fit_resample(
                &mut self,
                dataset: &Dataset,
                target: &str,
            ) -> Result<Dataset, ModelError> {
                let rows: Vec<IdxSize> = self.rows(dataset, target)?;
                self.sample_indices_ = rows.clone();
                Ok(take(dataset, rows)?)
            }
        }
    };
}

/// Adds rows of the rarer classes, drawn at random from the ones they have, until every class
/// has as many as the largest one: imbalanced-learn's `RandomOverSampler`.
///
/// Give it to a [`Pipeline`](crate::pipeline::Pipeline::sampler), which resamples the training
/// rows only: `predict` and `score` see every row once, and in a cross-validation no copy of a
/// row lands in both the train and the test side. For the same effect without the extra rows,
/// use `class_weight("balanced")` on a model that has it.
///
/// The rows are imbalanced-learn's for the same `random_state`: the table as it is, then the
/// drawn rows, a class after the other. Its `shrinkage` (noise on the drawn rows) is not here.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0], "y" => ["no", "no", "no", "no", "yes"]).unwrap(),
///     "",
/// );
/// let mut sampler = RandomOverSampler::new();
/// let more = sampler.fit_resample(&ds, "y");
/// assert_eq!(more.height(), 8); // 4 of each
/// assert_eq!(sampler.sample_indices_, [0, 1, 2, 3, 4, 4, 4, 4]);
///
/// // Half as many "yes" as "no":
/// let half = RandomOverSampler::new().sampling_strategy(0.5).fit_resample(&ds, "y");
/// assert_eq!(half.height(), 6);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from imblearn.over_sampling import RandomOverSampler
/// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": ["no", "no", "no", "no", "yes"]})
/// sampler = RandomOverSampler(random_state=42)
/// X, y = sampler.fit_resample(ds[["x"]], ds["y"])
/// assert len(X) == 8
/// assert sampler.sample_indices_.tolist() == [0, 1, 2, 3, 4, 4, 4, 4]
///
/// X, y = RandomOverSampler(sampling_strategy=0.5, random_state=42).fit_resample(ds[["x"]], ds["y"])
/// assert len(X) == 6
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomOverSampler {
    sampling_strategy: SamplingStrategy,
    random_state: u64,
    /// The place in the table of each row that the last `fit_resample` gave.
    #[serde(skip)]
    pub sample_indices_: Vec<IdxSize>,
}

sampler!(RandomOverSampler);

impl RandomOverSampler {
    const OVER: bool = true;

    /// Every class but the largest is raised to its count, `random_state` 42.
    pub fn new() -> Self {
        Self {
            sampling_strategy: "auto".into(),
            random_state: 42,
            sample_indices_: Vec::new(),
        }
    }

    fn rows(&self, dataset: &Dataset, target: &str) -> Result<Vec<IdxSize>, ModelError> {
        seed_rule(self.random_state)?;
        let (classes, wanted): Classes =
            classes(dataset, target, &self.sampling_strategy, Self::OVER)?;
        let mut rng: Mt19937 = Mt19937::new(self.random_state);
        let mut rows: Vec<IdxSize> = (0..dataset.height() as IdxSize).collect();
        for (class, want) in classes.iter().zip(wanted) {
            let more: usize = want.map_or(0, |want| want - class.len());
            rows.extend((0..more).map(|_| class[rng.interval(class.len() as u64 - 1) as usize]));
        }
        Ok(rows)
    }
}

/// Keeps a random part of the more frequent classes, as many rows of each as the smallest one
/// has: imbalanced-learn's `RandomUnderSampler`.
///
/// Give it to a [`Pipeline`](crate::pipeline::Pipeline::sampler), which resamples the training
/// rows only, so `predict` and `score` see every row. It makes a fit on a large, very uneven
/// table fast, at the cost of the rows it drops. The probabilities of the model then follow the
/// new shares of the classes, not the real ones; the ranking (`"roc_auc"`) does not suffer.
///
/// The rows are imbalanced-learn's for the same `random_state`, a class after the other.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0], "y" => ["no", "no", "no", "no", "yes"]).unwrap(),
///     "",
/// );
/// let mut sampler = RandomUnderSampler::new();
/// let fewer = sampler.fit_resample(&ds, "y");
/// assert_eq!(fewer.height(), 2); // 1 of each
/// assert_eq!(sampler.sample_indices_, [1, 4]);
///
/// // In a pipeline, for the training rows alone:
/// let prep = ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]);
/// let mut pipe = Pipeline::new(prep, GaussianNB::new()).sampler(RandomUnderSampler::new().sampling_strategy([("no", 3)]));
/// # let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y" => ["no", "no", "no", "no", "yes", "yes"]).unwrap(), "");
/// pipe.fit(&ds, "y");
/// assert_eq!(pipe.model.class_count_, [3.0, 2.0]);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from imblearn.pipeline import Pipeline
/// from imblearn.under_sampling import RandomUnderSampler
/// from sklearn.naive_bayes import GaussianNB
/// from sklearn.preprocessing import StandardScaler
/// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": ["no", "no", "no", "no", "yes"]})
/// sampler = RandomUnderSampler(random_state=42)
/// X, y = sampler.fit_resample(ds[["x"]], ds["y"])
/// assert len(X) == 2
/// assert sampler.sample_indices_.tolist() == [1, 4]
///
/// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": ["no", "no", "no", "no", "yes", "yes"]})
/// under = RandomUnderSampler(sampling_strategy={"no": 3}, random_state=42)
/// pipe = Pipeline([("prep", StandardScaler()), ("sampler", under), ("model", GaussianNB())])
/// pipe.fit(ds[["x"]], ds["y"])
/// assert pipe["model"].class_count_.tolist() == [3.0, 2.0]
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomUnderSampler {
    sampling_strategy: SamplingStrategy,
    replacement: bool,
    random_state: u64,
    /// The place in the table of each row that the last `fit_resample` gave.
    #[serde(skip)]
    pub sample_indices_: Vec<IdxSize>,
}

sampler!(RandomUnderSampler);

impl RandomUnderSampler {
    const OVER: bool = false;

    /// Every class but the smallest is cut to its count, no row twice, `random_state` 42.
    pub fn new() -> Self {
        Self {
            sampling_strategy: "auto".into(),
            replacement: false,
            random_state: 42,
            sample_indices_: Vec::new(),
        }
    }

    /// `true` may keep a row more than once. Default `false`.
    pub fn replacement(mut self, replacement: bool) -> Self {
        self.replacement = replacement;
        self
    }

    fn rows(&self, dataset: &Dataset, target: &str) -> Result<Vec<IdxSize>, ModelError> {
        seed_rule(self.random_state)?;
        let (classes, wanted): Classes =
            classes(dataset, target, &self.sampling_strategy, Self::OVER)?;
        let mut rng: Mt19937 = Mt19937::new(self.random_state);
        let mut rows: Vec<IdxSize> = Vec::new();
        for (class, want) in classes.into_iter().zip(wanted) {
            match want {
                None => rows.extend(class),
                Some(want) if self.replacement => rows.extend(
                    (0..want).map(|_| class[rng.interval(class.len() as u64 - 1) as usize]),
                ),
                Some(want) => {
                    let mut class: Vec<IdxSize> = class;
                    rng.shuffle(&mut class);
                    rows.extend_from_slice(&class[..want]);
                }
            }
        }
        rule(
            !rows.is_empty(),
            "sampling_strategy",
            "no rows of any class",
            "a row or more",
        )?;
        Ok(rows)
    }
}

/// The sampler of a [`Pipeline`](crate::pipeline::Pipeline::sampler).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Sampler {
    /// [`RandomOverSampler`].
    RandomOverSampler(RandomOverSampler),
    /// [`RandomUnderSampler`].
    RandomUnderSampler(RandomUnderSampler),
}

impl From<RandomOverSampler> for Sampler {
    fn from(sampler: RandomOverSampler) -> Self {
        Self::RandomOverSampler(sampler)
    }
}

impl From<RandomUnderSampler> for Sampler {
    fn from(sampler: RandomUnderSampler) -> Self {
        Self::RandomUnderSampler(sampler)
    }
}

impl Sampler {
    /// The rows the model trains on. They carry the roles of the whole table, so no draw
    /// changes which columns train.
    pub(crate) fn resample(&self, dataset: &Dataset, target: &str) -> Result<Dataset, ModelError> {
        let rows: Vec<IdxSize> = match self {
            Self::RandomOverSampler(sampler) => sampler.rows(dataset, target)?,
            Self::RandomUnderSampler(sampler) => sampler.rows(dataset, target)?,
        };
        Ok(take(dataset, rows)?)
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;

    /// 200 rows whose classes a, b, c have 60, 130 and 10 rows; p, q, r, s 34, 34, 66 and 66;
    /// and 0, 1 150 and 50.
    fn data() -> Dataset {
        let i: Vec<i64> = (0..200).collect();
        let r: Vec<i64> = i.iter().map(|i| i * i % 40).collect();
        let three: Vec<&str> = r
            .iter()
            .map(|r| match r {
                0 => "c",
                1..=8 => "a",
                _ => "b",
            })
            .collect();
        let tied: Vec<&str> = i
            .iter()
            .map(|i| ["p", "q", "r", "r", "s", "s"][*i as usize % 6])
            .collect();
        let two: Vec<i64> = r.iter().map(|r| i64::from(*r < 4)).collect();
        Dataset::new(
            df!("three" => three, "tied" => tied, "two" => two).unwrap(),
            "",
        )
    }

    /// imbalanced-learn 0.14.2: the count of rows and one number for their places, in order
    /// (`digest` of analysis/2026-12-22/new-features/sampler_parity.py).
    #[test]
    fn the_rows_are_imbalanced_learn_s() {
        let digest = |rows: &[IdxSize]| {
            rows.iter().fold(0, |h: u64, v| {
                h.wrapping_mul(1_000_003).wrapping_add(u64::from(*v) + 1)
            })
        };
        let ds: Dataset = data();
        let over = |target: &str, sampler: RandomOverSampler, rows: usize, want: u64| {
            let mut sampler = sampler;
            assert_eq!(
                sampler.fit_resample(&ds, target).height(),
                rows,
                "{target} {sampler:?}"
            );
            assert_eq!(digest(&sampler.sample_indices_), want, "{target}");
        };
        let under = |target: &str, sampler: RandomUnderSampler, rows: usize, want: u64| {
            let mut sampler = sampler;
            assert_eq!(sampler.fit_resample(&ds, target).height(), rows, "{target}");
            assert_eq!(digest(&sampler.sample_indices_), want, "{target}");
        };
        for (target, name, rows, want) in [
            ("three", "auto", 390, 8724474011368530330),
            ("three", "minority", 320, 16592947718656612028),
            ("three", "not minority", 270, 14088840959137154538),
            ("three", "all", 390, 8724474011368530330),
            ("tied", "auto", 264, 11767875215680228588),
            ("tied", "minority", 232, 15800428249200013236),
            ("tied", "not minority", 232, 12155210591714554612),
            ("two", "auto", 300, 1708390615978798932),
            ("two", "not minority", 200, 6230157959095591188_u64),
        ] {
            over(
                target,
                RandomOverSampler::new().sampling_strategy(name),
                rows,
                want,
            );
        }
        for (target, name, rows, want) in [
            ("three", "auto", 30, 3206404204877208613),
            ("three", "majority", 80, 14542222373620409833),
            ("three", "not majority", 150, 301636586023189375),
            ("three", "all", 30, 17440726800878206381),
            ("tied", "auto", 136, 10924139419506586927),
            ("tied", "majority", 168, 3928278594099241398),
            ("tied", "not majority", 168, 12453738209867416336),
            ("tied", "all", 136, 748298922831795365),
            ("two", "auto", 100, 15822518966762990077),
            ("two", "not majority", 200, 5570170615807675400_u64),
        ] {
            under(
                target,
                RandomUnderSampler::new().sampling_strategy(name),
                rows,
                want,
            );
        }
        let with = RandomUnderSampler::new().replacement(true).random_state(7);
        under("three", with.clone(), 30, 4070644999485391724);
        under("tied", with.clone(), 136, 2237904685819206987);
        under("two", with, 100, 11205372312294106758);
        over(
            "two",
            RandomOverSampler::new().sampling_strategy(0.5),
            225,
            12834521804632605497,
        );
        over(
            "two",
            RandomOverSampler::new().sampling_strategy(1.0),
            300,
            1708390615978798932,
        );
        under(
            "two",
            RandomUnderSampler::new().sampling_strategy(0.4),
            175,
            15624762133485857613,
        );
        over(
            "three",
            RandomOverSampler::new()
                .sampling_strategy([("c", 50), ("a", 60)])
                .random_state(0),
            240,
            6004984491341019040,
        );
        under(
            "three",
            RandomUnderSampler::new()
                .sampling_strategy([("b", 60), ("a", 20)])
                .random_state(0),
            90,
            4921312435014353138,
        );
    }

    #[test]
    fn a_strategy_the_counts_don_t_allow_is_an_error() {
        let ds: Dataset = data();
        let over = |target: &str, strategy: SamplingStrategy| {
            RandomOverSampler {
                sampling_strategy: strategy,
                ..RandomOverSampler::new()
            }
            .try_fit_resample(&ds, target)
            .unwrap_err()
        };
        let under = |target: &str, strategy: SamplingStrategy| {
            RandomUnderSampler {
                sampling_strategy: strategy,
                ..RandomUnderSampler::new()
            }
            .try_fit_resample(&ds, target)
            .unwrap_err()
        };
        for error in [
            over("three", "majority".into()),
            under("three", "minority".into()),
            over("three", 0.5.into()),          // three classes
            over("two", 0.2.into()),            // already 1 to 3
            over("two", (50.0 / 150.0).into()), // nothing to add
            under("two", 0.3.into()),           // would need more rows of 0
            over("two", 0.0.into()),
            over("two", f64::NAN.into()),
            over("three", [("c", 9)].into()),
            under("three", [("c", 11)].into()),
            under("two", [("0", 0), ("1", 0)].into()),
        ] {
            assert!(
                matches!(
                    error,
                    ModelError::InvalidSetting {
                        setting: "sampling_strategy",
                        ..
                    }
                ),
                "{error}"
            );
        }
        assert!(matches!(
            over("three", [("d", 9)].into()),
            ModelError::UnknownClass { .. }
        ));
        let one: Dataset = Dataset::new(df!("y" => ["a", "a"]).unwrap(), "");
        assert!(matches!(
            RandomOverSampler::new().try_fit_resample(&one, "y"),
            Err(ModelError::OneClass { .. })
        ));
        let numbers: Dataset = Dataset::new(df!("y" => [0.5, 1.5]).unwrap(), "");
        assert!(matches!(
            RandomOverSampler::new().try_fit_resample(&numbers, "y"),
            Err(ModelError::ContinuousTarget { .. })
        ));
        assert!(
            std::panic::catch_unwind(|| RandomOverSampler::new().sampling_strategy("some"))
                .is_err()
        );
    }
}
