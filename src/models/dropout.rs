//! DART and GOSS, the two ways XGBoost and LightGBM have to boost on less than everything:
//! DART leaves earlier trees out of the scores while a round grows its own, GOSS leaves rows
//! with small gradients out of the trees.
//!
//! Every draw is the library's own, from its own generator and seed, so the same trees and
//! rows go and the models match the libraries' instead of only scoring like them.

use crate::models::folds::Mt19937;

/// Which earlier trees a round leaves out, and how the trees share the weight then.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Dart {
    /// XGBoost's `rate_drop`, `skip_drop`, `one_drop`, `sample_type="weighted"` and
    /// `normalize_type="forest"`. It drops tree by tree.
    Xgboost {
        rate: f32,
        skip: f32,
        one: bool,
        weighted: bool,
        forest: bool,
        seed: u64,
    },
    /// LightGBM's `drop_rate`, `skip_drop`, `max_drop`, `uniform_drop` and
    /// `xgboost_dart_mode`. It drops whole rounds.
    Lightgbm {
        rate: f64,
        skip: f64,
        most: i64,
        uniform: bool,
        xgboost_mode: bool,
        seed: u32,
    },
}

/// LightGBM's `Random`: a linear congruential generator that gives 15 bits a draw.
#[derive(Debug, Clone)]
pub(crate) struct LightRandom(u32);

impl LightRandom {
    fn bits(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
        (self.0 >> 16) & 0x7FFF
    }

    /// A uniform number in [0, 1).
    fn uniform(&mut self) -> f64 {
        f64::from(self.bits()) / 32_768.0
    }

    /// LightGBM's seeds of its row draws and of its dropout: 3 and 4, or drawn from
    /// `random_state` (after the seed of the data).
    pub(crate) fn seeds(random_state: Option<u64>) -> (u32, u32) {
        let Some(seed) = random_state else {
            return (3, 4);
        };
        let mut rng = Self(seed as u32);
        let [_, bagging, drop] = std::array::from_fn(|_| rng.bits() % 32_767);
        (bagging, drop)
    }
}

/// The draws of a [`Dart`] and the weight of every tree (XGBoost) or round (LightGBM) so far.
pub(crate) struct Dropout {
    dart: Dart,
    twister: Mt19937,
    light: LightRandom,
    weights: Vec<f64>,
    /// LightGBM keeps the sum of its weights as it goes.
    sum: f64,
}

impl Dropout {
    pub(crate) fn new(dart: &Dart) -> Self {
        let (a, b): (u64, u32) = match dart {
            Dart::Xgboost { seed, .. } => (*seed, 0),
            Dart::Lightgbm { seed, .. } => (0, *seed),
        };
        Self {
            dart: dart.clone(),
            twister: Mt19937::new(a),
            light: LightRandom(b),
            weights: Vec::new(),
            sum: 0.0,
        }
    }

    /// Whether the first round's trees carry the start of the scores, as LightGBM's do: it is
    /// then dropped and scaled with them.
    pub(crate) fn carries_start(&self) -> bool {
        matches!(self.dart, Dart::Lightgbm { .. })
    }

    /// The trees this round leaves out, by place: `k` trees to a round.
    pub(crate) fn draw(&mut self, k: usize) -> Vec<usize> {
        let n: usize = self.weights.len();
        match self.dart {
            Dart::Xgboost {
                rate,
                skip,
                one,
                weighted,
                ..
            } => {
                let rng: &mut Mt19937 = &mut self.twister;
                if n == 0 || (skip > 0.0 && rng.uniform64() < f64::from(skip)) {
                    return Vec::new();
                }
                let sum: f32 = self.weights.iter().fold(0.0, |sum, w| sum + *w as f32);
                let share = |w: f64| {
                    if weighted {
                        rate * n as f32 * w as f32 / sum
                    } else {
                        rate
                    }
                };
                let dropped: Vec<usize> = (0..n)
                    .filter(|i| rng.uniform64() < f64::from(share(self.weights[*i])))
                    .collect();
                if !one || !dropped.is_empty() {
                    return dropped;
                }
                vec![match weighted {
                    true if n == 1 => 0, // C++'s discrete_distribution draws nothing for one choice
                    true => {
                        let all: f64 = self.weights.iter().sum();
                        let u: f64 = rng.uniform64();
                        let mut below: f64 = 0.0;
                        let place = self.weights.iter().position(|w| {
                            below += w / all;
                            u <= below
                        });
                        place.unwrap_or(n - 1)
                    }
                    false => rng.below(n as u32) as usize,
                }]
            }
            Dart::Lightgbm {
                rate,
                skip,
                most,
                uniform,
                ..
            } => {
                if self.light.uniform() < skip {
                    return Vec::new();
                }
                let mut rate: f64 = rate;
                let inverse: f64 = n as f64 / self.sum;
                if most > 0 {
                    rate = rate.min(if uniform {
                        most as f64 / n as f64
                    } else {
                        most as f64 * inverse / self.sum
                    });
                }
                let mut dropped: Vec<usize> = Vec::new();
                for (round, weight) in self.weights.iter().enumerate() {
                    if self.light.uniform()
                        < if uniform {
                            rate
                        } else {
                            rate * weight * inverse
                        }
                    {
                        dropped.extend(round * k..(round + 1) * k);
                        // 0 stops after one round, as in LightGBM; below 0 is no limit.
                        if most >= 0 && dropped.len() / k >= most as usize {
                            break;
                        }
                    }
                }
                dropped
            }
        }
    }

    /// What the trees left out and the round's new ones are multiplied by, so that together
    /// they weigh what the ones left out did.
    pub(crate) fn settle(&mut self, dropped: &[usize], k: usize, learning_rate: f64) -> (f64, f64) {
        match self.dart {
            Dart::Xgboost { forest, .. } => {
                let (n, rate): (f32, f32) = (dropped.len() as f32, learning_rate as f32);
                let (kept, new): (f64, f64) = match (dropped.is_empty(), forest) {
                    (true, _) => (1.0, 1.0),
                    (_, true) => (1.0 / f64::from(1.0 + rate), 1.0 / f64::from(1.0 + rate)),
                    (_, false) => (
                        f64::from(n) / f64::from(n + rate),
                        1.0 / f64::from(n + rate),
                    ),
                };
                dropped.iter().for_each(|i| {
                    self.weights[*i] = f64::from(self.weights[*i] as f32 * kept as f32)
                });
                self.weights.extend(vec![f64::from(new as f32); k]);
                (kept, new)
            }
            Dart::Lightgbm {
                uniform: _,
                xgboost_mode,
                ..
            } => {
                let n: f64 = (dropped.len() / k) as f64;
                let part: f64 = if xgboost_mode { learning_rate } else { 1.0 };
                let kept: f64 = n / (n + part);
                let new: f64 = if xgboost_mode && dropped.is_empty() {
                    1.0
                } else {
                    1.0 / (n + part)
                };
                for tree in dropped.iter().step_by(k) {
                    // LightGBM takes this off its sum in both modes, though in XGBoost's mode
                    // the weight itself falls by less.
                    self.sum -= self.weights[tree / k] / (n + part);
                    self.weights[tree / k] *= kept;
                }
                self.weights.push(new * learning_rate);
                self.sum += new * learning_rate;
                (kept, new)
            }
        }
    }
}

/// LightGBM's bagging: every row is in with the same chance.
// ponytail: only the "rf" mode draws with it, the other modes keep `boosting::subsample`: using it
// there too makes `subsample` LightGBM's row for row, and changes the models it gives today.
#[derive(Debug, Clone)]
pub(crate) struct Bagging {
    share: f64,
    seed: u32,
    random: Vec<LightRandom>,
    /// A draw took every row: LightGBM draws no more then (it happens on a few rows only).
    full: bool,
}

impl Bagging {
    pub(crate) fn new(share: f64, seed: u32) -> Self {
        Self {
            share,
            seed,
            random: Vec::new(),
            full: false,
        }
    }

    /// The rows of `train` that are in and the rest, both in rising order.
    pub(crate) fn draw(&mut self, train: &[u32]) -> (Vec<u32>, Vec<u32>) {
        seeded(&mut self.random, train.len(), self.seed);
        let mut at = 0..train.len();
        let (drawn, rest): (Vec<u32>, Vec<u32>) = train.iter().partition(|_| {
            at.next()
                .is_some_and(|i| self.full || self.random[i / 1024].uniform() < self.share)
        });
        self.full = rest.is_empty();
        (drawn, rest)
    }
}

/// A generator per 1,024 rows, each with a seed of its own.
fn seeded(random: &mut Vec<LightRandom>, rows: usize, seed: u32) {
    random.extend(
        (random.len()..rows.div_ceil(1024)).map(|b| LightRandom(seed.wrapping_add(b as u32))),
    );
}

/// GOSS: each tree grows on the `top` share of the rows with the largest gradients and on an
/// `other` share drawn from the rest, which counts for all of the rest.
#[derive(Debug, Clone)]
pub(crate) struct Goss {
    top: f64,
    other: f64,
    /// The first round that draws: LightGBM waits 1 / learning_rate rounds.
    pub(crate) first: usize,
    seed: u32,
    /// One generator per 1,024 rows, which goes on from round to round.
    random: Vec<LightRandom>,
}

impl Goss {
    pub(crate) fn new(top: f64, other: f64, learning_rate: f64, seed: u32) -> Self {
        // In float32, as LightGBM divides.
        Self {
            top,
            other,
            first: (1.0 / learning_rate as f32) as usize,
            seed,
            random: Vec::new(),
        }
    }

    /// The rows of `train` that this round's trees grow on and the rest, both in rising order.
    /// The gradients and hessians of the drawn rows are scaled up to stand for all of the rest.
    // ponytail: one pass on one thread, as LightGBM draws with n_jobs=1; its other thread counts
    // pick the top rows block by block, so they give other models.
    pub(crate) fn draw(
        &mut self,
        train: &[u32],
        g: &mut [Vec<f32>],
        h: &mut [Vec<f32>],
    ) -> (Vec<u32>, Vec<u32>) {
        let n: usize = train.len();
        seeded(&mut self.random, n, self.seed);
        let size: Vec<f32> = (train.iter())
            .map(|row| {
                g.iter().zip(h.iter()).fold(0.0, |sum, (g, h)| {
                    sum + (g[*row as usize] * h[*row as usize]).abs()
                })
            })
            .collect();
        let top: usize = ((n as f64 * self.top) as usize).max(1);
        let other: usize = (n as f64 * self.other) as usize;
        let threshold: f32 = *size
            .clone()
            .select_nth_unstable_by(top - 1, |a, b| b.total_cmp(a))
            .1;
        let scale: f32 = (n - top) as f32 / other as f32;
        let (mut large, mut small): (i64, i64) = (0, 0);
        let (mut kept, mut rest): (Vec<u32>, Vec<u32>) =
            (Vec::with_capacity(top + other), Vec::with_capacity(n));
        for (i, row) in train.iter().enumerate() {
            if size[i] >= threshold {
                large += 1;
                kept.push(*row);
                continue;
            }
            // Of the small rows still to come, the share still wanted.
            let (want, left): (i64, i64) =
                (other as i64 - small, (n - i) as i64 - (top as i64 - large));
            if self.random[i / 1024].uniform() < want as f64 / left as f64 {
                small += 1;
                kept.push(*row);
                g.iter_mut()
                    .chain(h.iter_mut())
                    .for_each(|all| all[*row as usize] *= scale);
            } else {
                rest.push(*row);
            }
        }
        (kept, rest)
    }
}
