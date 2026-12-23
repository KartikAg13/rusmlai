//! [`CatBoostRegressor`] and [`CatBoostClassifier`]: gradient boosting with CatBoost's names,
//! defaults and trees.
//!
//! CatBoost grows symmetric (oblivious) trees: every node of one depth splits on the same
//! feature and border, so a tree of depth 6 is 6 splits and 64 leaves, and a row's leaf is the
//! 6 bits of its answers. A split is chosen for the whole level by CatBoost's `Cosine` score
//! over all the leaves. Leaves take one Newton step (the full hessian of the softmax for more
//! than two classes), with `l2_leaf_reg` added to the hessian. The buckets are the engine's
//! (`models/hist.rs`), the borders between them CatBoost's: the midpoint of two neighbouring
//! values, as a 32-bit float. A text column becomes CatBoost's ordered target statistics, or
//! one-hot splits when it has at most `one_hot_max_size` categories.
//!
//! A fitted tree is stored as an ordinary [`Tree`] (each level's split repeated in every node
//! of the level), so the cache, `predict` and the journal treat it as any other tree. A split
//! on a target statistic becomes a split on a set of categories: the ones whose statistic on
//! all the rows is at most the border go left.

use std::io::{self, Write};

use polars::prelude::{DataType, NamedFrom, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::{above_zero, at_least_zero, share};
use crate::{
    dataset::{Dataset, split::Rng},
    metadata::models::CachedRun,
    models::{
        Classifier, Model, ModelError, Regressor, bad_learned,
        boosting::{
            Boosted, Fitted, Learned, Library, Loss, Plan, boosted_model, categorical_columns,
            class_shares, fit_classifier, fit_regressor, mixed, scores_of,
        },
        constraints::{Interactions, Signs, check_signs, signs_of},
        hist::{Bins, Categories, Code, Codes, Rules, Step},
        rule,
        tree::{
            CATEGORICAL, ClassWeight, LEAF, Left, Node, Tree, labels_and_shares, pick_classes,
            share_columns,
        },
    },
};

/// Rows of one task of a histogram or a gradient pass. Fixed blocks, added in block order, so
/// a fit is the same on any number of threads.
const BLOCK: usize = 1 << 15;

/// Columns whose histograms fill in one pass over the rows: each row's leaf and sums are read
/// once for all of them.
const GROUP: usize = 4;

/// The orders of the rows that a target statistic is taken in, as CatBoost's
/// `permutation_count`: each tree picks its splits in one of the others, and the leaves read
/// the first. With one order for both, a split is chosen for the noise of its own order and the
/// leaves then learn that noise.
const ORDERS: usize = 4;

/// The buckets of a target statistic, 0 to 15: CatBoost's 15 borders on 0 to 1.
const CTR_LEVELS: usize = 16;

/// The bucket of a target statistic: 15 times its value, rounded down, in float32 as CatBoost's
/// (`"scale": 15` in its model files).
fn ctr_bucket(value: f64) -> Code {
    (value as f32 * (CTR_LEVELS - 1) as f32) as Code
}

/// How rows are weighted for a tree (CatBoost's `bootstrap_type`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum Bootstrap {
    /// Every row once.
    No,
    /// Each row weighted (−ln u)^t, `bagging_temperature` t.
    Bayesian(f64),
    /// Each row kept with chance `subsample`.
    Bernoulli(f64),
    /// Minimal variance sampling: rows with larger gradients are kept more often, and weigh
    /// one over their chance, so that `subsample` of the rows are kept on average.
    Mvs(f64),
}

/// What CatBoost's trees need beyond a [`Plan`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Symmetric {
    pub depth: usize,
    pub l2: f64,
    pub random_strength: f64,
    pub bootstrap: Bootstrap,
    pub one_hot_max_size: usize,
    /// The share of the features each level draws (CatBoost's `rsm`).
    pub rsm: f64,
    /// `nan_mode="Max"`: a missing value is above every value, else below.
    pub nan_max: bool,
    /// `score_function="Cosine"` (the default), else `"L2"`.
    pub cosine: bool,
}

/// What a column of the tree's own view of the data is.
#[derive(Debug, Clone)]
enum Kind {
    /// A number's buckets.
    Number,
    /// A category against the rest: one-hot.
    OneHot(Code),
    /// An ordered target statistic: its value on all the rows per category code, and for a
    /// missing or unknown category.
    Ctr { all: Vec<f64>, unknown: f64 },
}

/// One column a level can split: a bucket per row, ordered, so that a border `t` sends the
/// rows above `t` right.
struct Column {
    /// The feature of the data it comes from.
    feature: usize,
    /// The buckets: one list, or for a target statistic one per order of the rows ([`ORDERS`]).
    orders: Vec<Vec<Code>>,
    levels: usize,
    kind: Kind,
}

impl Column {
    /// The buckets of version `v`: a column with one list has it in every version.
    fn order(&self, v: usize) -> &[Code] {
        self.orders.get(v).unwrap_or(&self.orders[0])
    }
}

/// The split of one level.
#[derive(Debug, Clone, Copy)]
struct Chosen {
    column: usize,
    border: Code,
    score: f64,
}

/// Σ `term(row)` over `n` rows, in fixed blocks added in order: the same on any number of
/// threads (a plain parallel sum is not).
fn fixed_sum(n: usize, term: impl Fn(usize) -> f64 + Sync) -> f64 {
    let blocks: Vec<f64> = (0..n.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| (b * BLOCK..((b + 1) * BLOCK).min(n)).map(&term).sum())
        .collect();
    blocks.iter().sum()
}

/// A uniform number in [0, 1).
fn uniform(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// A standard normal number (Box-Muller).
fn normal(rng: &mut Rng) -> f64 {
    let u: f64 = uniform(rng).max(f64::MIN_POSITIVE);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * uniform(rng)).cos()
}

/// CatBoost's border between two neighbouring values: their midpoint, as a 32-bit float. Kept
/// when it still parts the two values (CatBoost reads float32 values, so two values within one
/// float32 step, or past f32::MAX, are one there); else the float64 midpoint, as the trees do.
fn midpoint(below: f64, above: f64) -> f64 {
    let middle: f64 = below / 2.0 + above / 2.0;
    let border: f64 = middle as f32 as f64;
    // Two neighbouring float32 values (CatBoost reads float32): the left one is a border
    // that parts them and that a float32 file holds.
    let exact: bool = below as f32 as f64 == below;
    match (below <= border && border < above, exact, middle == above) {
        (true, _, _) => border,
        (false, true, _) | (false, false, true) => below,
        (false, false, false) => middle,
    }
}

/// The ordered target statistics of a categorical feature with codes `codes` (`missing` for
/// a missing value) and `categories` categories: for each 0/1 target in `goods` and each
/// prior, (good rows before + prior) / (rows before + 1), the rows in the order of each of
/// `permutations`; then the share of the rows in the category (CatBoost's `Counter`). Gives
/// each statistic's column and its value on all the rows per category.
fn target_statistics(
    feature: usize,
    codes: &[Code],
    categories: usize,
    goods: &[Vec<bool>],
    permutations: &[Vec<u32>],
) -> Vec<Column> {
    let mut columns: Vec<Column> = Vec::new();
    let mut counts: Vec<f64> = vec![0.0; categories + 1];
    codes.iter().for_each(|code| counts[*code as usize] += 1.0);
    for good in goods {
        let mut good_all: Vec<f64> = vec![0.0; categories + 1];
        codes
            .iter()
            .zip(good)
            .for_each(|(code, g)| good_all[*code as usize] += f64::from(u8::from(*g)));
        for prior in [0.0, 0.5, 1.0] {
            let in_order = |permutation: &Vec<u32>| -> Vec<Code> {
                let mut order: Vec<Code> = vec![0; codes.len()];
                let (mut seen, mut seen_good): (Vec<f64>, Vec<f64>) =
                    (vec![0.0; categories + 1], vec![0.0; categories + 1]);
                for row in permutation {
                    let (row, code): (usize, usize) =
                        (*row as usize, codes[*row as usize] as usize);
                    // A missing value (code `categories`) is an unknown category, in training as
                    // in predict: the prior alone.
                    if code == categories {
                        order[row] = ctr_bucket(prior);
                        continue;
                    }
                    order[row] = ctr_bucket((seen_good[code] + prior) / (seen[code] + 1.0));
                    seen[code] += 1.0;
                    seen_good[code] += f64::from(u8::from(good[row]));
                }
                order
            };
            let orders: Vec<Vec<Code>> = permutations.par_iter().map(in_order).collect();
            let all: Vec<f64> = (0..categories)
                .map(|c| (good_all[c] + prior) / (counts[c] + 1.0))
                .collect();
            columns.push(Column {
                feature,
                orders,
                levels: CTR_LEVELS,
                kind: Kind::Ctr {
                    all,
                    unknown: prior,
                },
            });
        }
    }
    let most: f64 = counts[..categories].iter().cloned().fold(1.0, f64::max);
    let all: Vec<f64> = counts[..categories]
        .iter()
        .map(|c| c / (most + 1.0))
        .collect();
    let order: Vec<Code> = codes
        .iter()
        .map(|code| ctr_bucket(*all.get(*code as usize).unwrap_or(&0.0)))
        .collect();
    columns.push(Column {
        feature,
        orders: vec![order],
        levels: CTR_LEVELS,
        kind: Kind::Ctr { all, unknown: 0.0 },
    });
    columns
}

/// The columns the trees split: each number's buckets, and for each categorical feature its
/// one-hot columns or its target statistics.
fn columns(bins: &Bins, loss: &Loss, s: &Symmetric, seed: u64) -> Vec<Column> {
    let n: usize = bins_rows(bins);
    // The 0/1 targets of the statistics: class 1 of two, each class but the first of more,
    // or for a number, above the median (CatBoost's one border of the target).
    let goods: Vec<Vec<bool>> = match loss {
        Loss::Binary(y, _) => vec![y.iter().map(|c| *c == 1).collect()],
        Loss::Classes(y, k, _) => (1..*k as u32)
            .map(|class| y.iter().map(|c| *c == class).collect())
            .collect(),
        _ => {
            let y: &[f64] = match loss {
                Loss::Squared(y) => y,
                _ => &[],
            };
            let mut sorted: Vec<f64> = y.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            let median: f64 = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            vec![y.iter().map(|v| *v > median).collect()]
        }
    };
    let mut rng: Rng = Rng::new(seed ^ 0xC7B0_057A_7157_1C5D);
    // Drawn when the first feature needs them.
    let permutations: std::cell::LazyCell<Vec<Vec<u32>>, _> = std::cell::LazyCell::new(move || {
        (0..ORDERS)
            .map(|_| {
                let mut permutation: Vec<u32> = (0..n as u32).collect();
                rng.shuffle(&mut permutation);
                permutation
            })
            .collect()
    });
    let mut out: Vec<Column> = Vec::new();
    for f in 0..bins.names.len() {
        let (codes, edges, missing): (&Codes, &[(f64, f64)], bool) = bins.binned(f);
        let codes: &[Code] = &codes.wide();
        let values: usize = edges.len();
        if bins.categories(f).is_some() {
            if values <= s.one_hot_max_size {
                for c in 0..values as Code {
                    let order: Vec<Code> =
                        codes.iter().map(|code| Code::from(*code == c)).collect();
                    out.push(Column {
                        feature: f,
                        orders: vec![order],
                        levels: 2,
                        kind: Kind::OneHot(c),
                    });
                }
            } else {
                out.extend(target_statistics(f, codes, values, &goods, &permutations));
            }
            continue;
        }
        let missing_code: Code = values as Code;
        let order: Vec<Code> = match (missing, s.nan_max) {
            (false, _) | (true, true) => codes.to_vec(),
            (true, false) => codes
                .iter()
                .map(|code| if *code == missing_code { 0 } else { code + 1 })
                .collect(),
        };
        out.push(Column {
            feature: f,
            orders: vec![order],
            levels: values + usize::from(missing),
            kind: Kind::Number,
        });
    }
    out
}

/// The rows the buckets were made from.
fn bins_rows(bins: &Bins) -> usize {
    bins.binned(0).0.len()
}

/// The tree's node for split `chosen`: a threshold on a number, or a set of categories that
/// go left. A missing value goes where CatBoost sends it.
fn node_of(
    bins: &Bins,
    column: &Column,
    border: Code,
    s: &Symmetric,
    sets: &mut Vec<Left>,
) -> Node {
    let f: usize = column.feature;
    let t: usize = border as usize;
    let set_node = |left: Left, missing_left: bool, sets: &mut Vec<Left>| {
        sets.push(left);
        let split: u32 = (f as u32) << 1 | u32::from(missing_left) | CATEGORICAL;
        Node {
            threshold: (sets.len() - 1) as f64,
            split,
            right: 0,
        }
    };
    let mut left: Left = [0; 4];
    match &column.kind {
        Kind::Number => {
            let (_, edges, missing): (&Codes, &[(f64, f64)], bool) = bins.binned(f);
            let (threshold, missing_left): (f64, bool) = match (missing, s.nan_max) {
                // Below every value: border 0 parts the missing values from the rest.
                (true, false) if t == 0 => (f64::NEG_INFINITY, true),
                (true, false) => (midpoint(edges[t - 1].1, edges[t].0), true),
                (true, true) if t + 1 == edges.len() => (f64::INFINITY, false),
                (_, nan_max) => (midpoint(edges[t].1, edges[t + 1].0), !nan_max),
            };
            Node {
                threshold,
                split: (f as u32) << 1 | u32::from(missing_left),
                right: 0,
            }
        }
        Kind::OneHot(c) => {
            let categories: usize = bins.binned(f).1.len();
            (0..categories)
                .filter(|code| *code != *c as usize)
                .for_each(|code| left[code >> 6] |= 1 << (code & 63));
            set_node(left, true, sets)
        }
        Kind::Ctr { all, unknown } => {
            for (code, v) in all.iter().enumerate() {
                if ctr_bucket(*v) <= border {
                    left[code >> 6] |= 1 << (code & 63);
                }
            }
            set_node(left, ctr_bucket(*unknown) <= border, sets)
        }
    }
}

/// The score of parting each leaf's rows into the sums `parts` (per leaf and side: Σwg per
/// output, then Σw): CatBoost's `Cosine` (Σ avg·Σwg over √Σ avg²·Σw) or `L2` (Σ avg·Σwg),
/// with avg = Σwg / (Σw + λ).
fn score(parts: &[f64], k: usize, l2: f64, cosine: bool) -> f64 {
    let (mut num, mut den): (f64, f64) = (0.0, 0.0);
    for part in parts.chunks(k + 1) {
        let w: f64 = part[k];
        if w <= 0.0 {
            continue;
        }
        for g in &part[..k] {
            let avg: f64 = g / (w + l2);
            num += avg * g;
            den += avg * avg * w;
        }
    }
    match cosine {
        true if den > 0.0 => num / den.sqrt(),
        true => 0.0,
        false => num,
    }
}

/// The leaves (or the sides of a split: leaf | side << level) that a monotone constraint puts
/// in order, smallest value first: one run for each way through the levels whose feature is
/// free. `signs` is the sign of each level's feature. Several constrained levels make one line,
/// the first level counting most, as in CatBoost: stricter than each feature needs alone.
fn monotone_runs(signs: &[i8]) -> Vec<Vec<usize>> {
    let mut runs: Vec<Vec<usize>> = vec![vec![0]];
    for (level, sign) in signs.iter().enumerate() {
        let bit: usize = 1 << level;
        match sign {
            0 => runs.extend(
                runs.clone()
                    .into_iter()
                    .map(|run| run.into_iter().map(|at| at | bit).collect()),
            ),
            _ => {
                let sides = |at: usize| {
                    if *sign > 0 {
                        [at, at | bit]
                    } else {
                        [at | bit, at]
                    }
                };
                runs.iter_mut()
                    .for_each(|run| *run = run.iter().flat_map(|at| sides(*at)).collect());
            }
        }
    }
    runs
}

/// The nearest `values` (in squares weighed by `weights`) that never fall along `run`: pooled
/// neighbours, isotonic regression.
fn never_falling(values: &mut [f64], weights: &[f64], run: &[usize]) {
    // Each pool: its mean, its weight and how many of the run it holds.
    let mut pools: Vec<(f64, f64, usize)> = Vec::with_capacity(run.len());
    for at in run {
        let mut pool: (f64, f64, usize) = (values[*at], weights[*at], 1);
        while let Some((mean, weight, len)) = pools.pop_if(|below| below.0 > pool.0) {
            let both: f64 = weight + pool.1;
            let share: f64 = if both > 0.0 { weight / both } else { 0.5 };
            pool = (mean * share + pool.0 * (1.0 - share), both, len + pool.2);
        }
        pools.push(pool);
    }
    let means = pools
        .iter()
        .flat_map(|(mean, _, len)| std::iter::repeat_n(*mean, *len));
    run.iter()
        .zip(means)
        .for_each(|(at, mean)| values[*at] = mean);
}

/// [`score`] of one output where the values of the sides must follow `runs`.
fn monotone_score(parts: &[f64], l2: f64, cosine: bool, runs: &[Vec<usize>]) -> f64 {
    let n: usize = parts.len() / 2;
    // The sides as `runs` counts them: every left side, then every right one.
    let sums = |at: usize| -> (f64, f64) {
        let part: usize = 2 * (at % (n / 2)) + at / (n / 2);
        (parts[2 * part], parts[2 * part + 1].max(0.0))
    };
    let mut values: Vec<f64> = (0..n)
        .map(sums)
        .map(|(g, w)| if w > 0.0 { g / (w + l2) } else { 0.0 })
        .collect();
    let weights: Vec<f64> = (0..n).map(|at| sums(at).1 + l2).collect();
    runs.iter()
        .for_each(|run| never_falling(&mut values, &weights, run));
    let (num, den): (f64, f64) = (values.iter().enumerate())
        .map(|(at, v)| (sums(at), v))
        .fold((0.0, 0.0), |(num, den), ((g, w), v)| {
            (num + v * g, den + v * v * w)
        });
    match cosine {
        true if den > 0.0 => num / den.sqrt(),
        true => 0.0,
        false => num,
    }
}

/// One tree's view of the rows: each row's leaf so far, and its Σwg per output then its weight
/// (`k + 1` numbers a row).
struct Rows<'a> {
    leaf: &'a [u32],
    stats: &'a [f64],
    k: usize,
}

/// The histograms of `columns` over `rows`, filled in one pass: per leaf (`leaf[row] & mask`)
/// and bucket, Σwg per output and Σw. A row's leaf and sums are read once for every column.
/// Blocks of rows, one task each, added in block order.
fn histograms(
    columns: &[(&[Code], usize)],
    rows: &[u32],
    of: &Rows,
    mask: u32,
    leaves: usize,
) -> Vec<Vec<f64>> {
    let Rows { leaf, stats, k } = *of;
    let s: usize = k + 1;
    let widths: Vec<usize> = columns.iter().map(|(_, levels)| levels * s).collect();
    let empty = || -> Vec<Vec<f64>> { widths.iter().map(|w| vec![0.0; leaves * w]).collect() };
    let blocks: Vec<Vec<Vec<f64>>> = rows
        .par_chunks(BLOCK)
        .map(|rows| {
            let mut hists: Vec<Vec<f64>> = empty();
            let mut cells: Vec<(&[Code], usize, &mut [f64])> = columns
                .iter()
                .zip(&widths)
                .zip(hists.iter_mut())
                .map(|(((order, _), w), h)| (*order, *w, h.as_mut_slice()))
                .collect();
            // One output (regression, two classes) is two numbers a row: a constant the
            // compiler unrolls.
            match s {
                2 => fill(&mut cells, rows, leaf, mask, stats, 2),
                _ => fill(&mut cells, rows, leaf, mask, stats, s),
            }
            hists
        })
        .collect();
    let mut sums: Vec<Vec<f64>> = empty();
    for block in blocks {
        for (sum, hist) in sums.iter_mut().zip(block) {
            sum.iter_mut().zip(hist).for_each(|(a, b)| *a += b);
        }
    }
    sums
}

/// Adds each row's `s` sums into the cell of its leaf and bucket in every column's histogram.
#[inline(always)]
fn fill(
    cells: &mut [(&[Code], usize, &mut [f64])],
    rows: &[u32],
    leaf: &[u32],
    mask: u32,
    stats: &[f64],
    s: usize,
) {
    for row in rows {
        let row: usize = *row as usize;
        let l: usize = (leaf[row] & mask) as usize;
        let add: &[f64] = &stats[row * s..row * s + s];
        for (order, width, hist) in cells.iter_mut() {
            let at: usize = l * *width + order[row] as usize * s;
            hist[at..at + s]
                .iter_mut()
                .zip(add)
                .for_each(|(cell, v)| *cell += v);
        }
    }
}

/// The histogram of a level of `leaves` leaves from the parents' (`leaves / 2` leaves) and that
/// of the children on the side with fewer rows (`few`, indexed by parent; `left`: the left
/// ones): the other child is its parent minus that. The left children are the first half.
fn children(parent: &[f64], few: &[f64], left: bool, width: usize, leaves: usize) -> Vec<f64> {
    let half: usize = leaves / 2 * width;
    let mut hist: Vec<f64> = vec![0.0; 2 * half];
    let (lefts, rights) = hist.split_at_mut(half);
    let (few_side, other) = if left {
        (lefts, rights)
    } else {
        (rights, lefts)
    };
    few_side.copy_from_slice(&few[..half]);
    other
        .iter_mut()
        .zip(parent)
        .zip(few)
        .for_each(|((cell, parent), few)| *cell = parent - few);
    hist
}

/// The sums of each leaf (Σwg per output, then Σw) from a column's histogram.
fn leaf_totals(hist: &[f64], column: &Column, k: usize, leaves: usize) -> Vec<f64> {
    let (s, width): (usize, usize) = (k + 1, column.levels * (k + 1));
    let mut totals: Vec<f64> = vec![0.0; leaves * s];
    for leaf in 0..leaves {
        for level in 0..column.levels {
            for i in 0..s {
                totals[leaf * s + i] += hist[leaf * width + level * s + i];
            }
        }
    }
    totals
}

/// The best border of column `c` for the leaves in `hist`, with its score: every border
/// parts every leaf into its buckets up to the border and the rest. `runs`: the sides in the
/// order their values must rise ([`monotone_runs`]).
fn best_border(
    hist: &[f64],
    column: &Column,
    k: usize,
    leaves: usize,
    l2: f64,
    cosine: bool,
    runs: Option<&[Vec<usize>]>,
) -> Option<(Code, f64)> {
    let (s, width): (usize, usize) = (k + 1, column.levels * (k + 1));
    let totals: Vec<f64> = leaf_totals(hist, column, k, leaves);
    let mut below: Vec<f64> = vec![0.0; leaves * s];
    let mut parts: Vec<f64> = vec![0.0; leaves * 2 * s];
    let mut best: Option<(Code, f64)> = None;
    for border in 0..column.levels.saturating_sub(1) {
        for leaf in 0..leaves {
            let at: usize = leaf * width + border * s;
            for i in 0..s {
                below[leaf * s + i] += hist[at + i];
                parts[leaf * 2 * s + i] = below[leaf * s + i];
                parts[leaf * 2 * s + s + i] = totals[leaf * s + i] - below[leaf * s + i];
            }
        }
        // A border that leaves every leaf whole still counts, as in CatBoost: under `"L2"`
        // it can score above every real split.
        let v: f64 = match runs {
            Some(runs) => monotone_score(&parts, l2, cosine, runs),
            None => score(&parts, k, l2, cosine),
        };
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((border as Code, v));
        }
    }
    best
}

/// Each row's weight for one tree: the caller's weight times the bootstrap's.
fn bootstrap(base: &[f64], g: &[f64], k: usize, how: Bootstrap, seed: u64) -> Vec<f64> {
    let n: usize = base.len();
    let draw = |f: &(dyn Fn(usize, &mut Rng) -> f64 + Sync)| -> Vec<f64> {
        (0..n.div_ceil(BLOCK))
            .into_par_iter()
            .flat_map_iter(|b| {
                let mut rng: Rng = Rng::new(mixed(seed, b as u64));
                (b * BLOCK..((b + 1) * BLOCK).min(n))
                    .map(|row| f(row, &mut rng))
                    .collect::<Vec<f64>>()
            })
            .collect()
    };
    match how {
        Bootstrap::No => base.to_vec(),
        Bootstrap::Bayesian(t) => {
            let draws: Vec<f64> = draw(&|_, rng| -uniform(rng).max(f64::MIN_POSITIVE).ln());
            // (−ln u)^t passes f64::MAX at t = 1000 (inf, then inf − inf = NaN in the sums): in
            // units of the largest draw then, which keeps every ratio.
            let top: f64 = draws.iter().copied().fold(0.0, f64::max);
            let unit: f64 = if top.powf(t).is_finite() { 1.0 } else { top };
            draws
                .iter()
                .zip(base)
                .map(|(d, b)| b * (d / unit).powf(t))
                .collect()
        }
        Bootstrap::Bernoulli(share) => {
            draw(&|row, rng| if uniform(rng) < share { base[row] } else { 0.0 })
        }
        Bootstrap::Mvs(share) => {
            // Each row's gradient size; the cut μ where Σ min(1, size / μ) is share × rows.
            let size: Vec<f64> = (0..n)
                .map(|r| {
                    g[r * k..r * k + k]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let want: f64 = share * n as f64;
            let top: f64 = size.iter().cloned().fold(0.0, f64::max);
            // Too few rows with a gradient to reach `want`: keep all. (Σ size / top ≥ want only
            // means μ ≥ top, every row drawn with chance size / μ, which `mvs_cut` gives.)
            if top <= 0.0 || size.iter().filter(|s| **s > 0.0).count() as f64 <= want {
                return base.to_vec();
            }
            let mu: f64 = mvs_cut(size.clone(), want);
            draw(&|row, rng| {
                let p: f64 = (size[row] / mu).min(1.0);
                if p > 0.0 && uniform(rng) < p {
                    base[row] / p
                } else {
                    0.0
                }
            })
        }
    }
}

/// The μ where Σ min(1, size / μ) = `want`, exactly, in time linear in the rows (as CatBoost
/// finds it): halve the undecided sizes around their median; sizes at or above μ count 1, the
/// rest size / μ.
fn mvs_cut(mut v: Vec<f64>, want: f64) -> f64 {
    let n: usize = v.len();
    // v[..lo] are below μ (their sum `small`), v[hi..] at or above it.
    let (mut lo, mut hi, mut small): (usize, usize, f64) = (0, n, 0.0);
    while hi - lo > 1 {
        let mid: usize = (lo + hi) / 2;
        v[lo..hi].select_nth_unstable_by(mid - lo, f64::total_cmp);
        let p: f64 = v[mid];
        let below: f64 = small + v[lo..mid].iter().sum::<f64>();
        match p <= 0.0 || (n - mid) as f64 + below / p > want {
            true => (lo, small) = (mid, below), // μ above p
            false => hi = mid,                  // μ at or below p
        }
    }
    // One size may be left undecided: below μ if it fits under the μ it gives.
    let mu: f64 = (small + v[lo..hi].iter().sum::<f64>()) / (want - (n - hi) as f64);
    let mu: f64 = match v[lo..hi].first() {
        Some(last) if *last > mu => small / (want - (n - lo) as f64),
        _ => mu,
    };
    // Never above a size that counts 1 (a zero divisor when exactly `want` sizes do). Fewer
    // than `want` rows with a gradient: every one of them counts 1.
    let mu: f64 = v[hi..].iter().fold(mu, |m, s| m.min(*s));
    match mu > 0.0 {
        true => mu,
        false => v
            .iter()
            .filter(|s| **s > 0.0)
            .fold(f64::INFINITY, |m, s| m.min(*s)),
    }
}

/// Solves (a + l2 I) x = b for a small symmetric matrix a (k × k), by Cholesky.
fn solve(mut a: Vec<f64>, b: &[f64], l2: f64) -> Vec<f64> {
    let k: usize = b.len();
    (0..k).for_each(|i| a[i * k + i] += l2);
    // The softmax hessian is singular (H 1 = 0): with l2 0 the last pivot is rounding noise. A
    // floor relative to the diagonal keeps the step along 1 small, and softmax ignores it.
    let floor: f64 =
        ((0..k).map(|i| a[i * k + i]).fold(0.0, f64::max) * 1e-12).max(f64::MIN_POSITIVE);
    for j in 0..k {
        let d: f64 = (a[j * k + j] - (0..j).map(|p| a[j * k + p] * a[j * k + p]).sum::<f64>())
            .max(floor)
            .sqrt();
        a[j * k + j] = d;
        for i in j + 1..k {
            a[i * k + j] =
                (a[i * k + j] - (0..j).map(|p| a[i * k + p] * a[j * k + p]).sum::<f64>()) / d;
        }
    }
    let mut y: Vec<f64> = vec![0.0; k];
    for i in 0..k {
        y[i] = (b[i] - (0..i).map(|p| a[i * k + p] * y[p]).sum::<f64>()) / a[i * k + i];
    }
    for i in (0..k).rev() {
        y[i] = (y[i] - (i + 1..k).map(|p| a[p * k + i] * y[p]).sum::<f64>()) / a[i * k + i];
    }
    y
}

/// The gradients (der1, toward a lower loss) per row and output at scores `f`, and for the
/// leaves the probabilities (classes).
fn gradients(loss: &Loss, f: &[f64], k: usize, g: &mut [f64], p: &mut [f64]) {
    g.par_chunks_mut(BLOCK * k)
        .zip(p.par_chunks_mut(BLOCK * k))
        .enumerate()
        .for_each(|(b, (g, p))| {
            for (i, (g, p)) in g.chunks_mut(k).zip(p.chunks_mut(k)).enumerate() {
                let row: usize = b * BLOCK + i;
                match loss {
                    Loss::Squared(y) => g[0] = y[row] - f[row],
                    Loss::Binary(y, _) => {
                        p[0] = 1.0 / (1.0 + (-f[row]).exp());
                        g[0] = f64::from(y[row]) - p[0];
                    }
                    Loss::Classes(y, _, _) => {
                        let z: &[f64] = &f[row * k..row * k + k];
                        crate::models::logistic::softmax(z, p);
                        for c in 0..k {
                            g[c] = f64::from(u8::from(y[row] as usize == c)) - p[c];
                        }
                    }
                    _ => unreachable!("CatBoost's losses are checked at fit"),
                }
            }
        });
}

/// A symmetric tree of `splits` (one per level, level 0 at the root) as a [`Tree`] of
/// `outputs` trees' worth of leaf values: the tree for output `c` holds `values[leaf * k + c]`.
fn oblivious(
    splits: &[Node],
    sets: &[Left],
    values: &[f64],
    counts: &[u32],
    k: usize,
    c: usize,
) -> Tree {
    let depth: usize = splits.len();
    let (mut nodes, mut value, mut samples): (Vec<Node>, Vec<f64>, Vec<u32>) =
        (Vec::new(), Vec::new(), Vec::new());
    // Depth first, left first: (level, the leaf bits so far, the parent waiting for its right
    // child's place).
    let mut stack: Vec<(usize, usize, Option<usize>)> = vec![(0, 0, None)];
    while let Some((level, at, parent)) = stack.pop() {
        if let Some(parent) = parent {
            nodes[parent].right = nodes.len() as u32;
        }
        if level == depth {
            nodes.push(Node {
                threshold: 0.0,
                split: LEAF,
                right: 0,
            });
            value.push(values[at * k + c]);
            samples.push(counts[at]);
            continue;
        }
        let me: usize = nodes.len();
        nodes.push(splits[level]);
        value.push(0.0);
        // The rows below: every leaf whose first `level` bits are `at`'s.
        samples.push(
            (0..1usize << (depth - level))
                .map(|rest| counts[at | rest << level])
                .sum(),
        );
        stack.push((level + 1, at | 1 << level, Some(me)));
        stack.push((level + 1, at, None));
    }
    Tree::from_parts(nodes, value, samples).with_sets(sets.to_vec())
}

/// CatBoost's boosting (`boosting_type="Plain"`): `p.rounds` symmetric trees of depth
/// `s.depth` on the buckets. `weights` is a weight per row (`None`: each counts once).
pub(crate) fn boost_symmetric(
    bins: &Bins,
    loss: &Loss,
    p: &Plan,
    s: &Symmetric,
    weights: Option<&[f64]>,
) -> Boosted {
    THREAD_POOL.install(|| boost_on(bins, loss, p, s, weights))
}

fn boost_on(bins: &Bins, loss: &Loss, p: &Plan, s: &Symmetric, weights: Option<&[f64]>) -> Boosted {
    let n: usize = bins_rows(bins);
    let k: usize = loss.outputs();
    let features: usize = bins.names.len();
    // A class's weight (`scale_pos_weight`) weighs its rows, in the start too.
    let mut base: Vec<f64> = weights.map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if let Loss::Binary(y, labels) = loss {
        base.iter_mut()
            .zip(y.iter())
            .for_each(|(w, c)| *w *= labels[*c as usize]);
    }
    let all: Vec<u32> = (0..n as u32).collect();
    let baseline: Vec<f64> = match p.base_score {
        Some(score) => vec![score; k],
        None => loss.baseline(&all, Some(&base), Rules::Sklearn),
    };
    let cols: Vec<Column> = columns(bins, loss, s, p.seed);
    let base_total: f64 = fixed_sum(n, |r| base[r]);
    let mut f: Vec<f64> = (0..n * k).map(|i| baseline[i % k]).collect();
    let (mut g, mut probs): (Vec<f64>, Vec<f64>) = (vec![0.0; n * k], vec![0.0; n * k]);
    let mut boosted: Boosted = Boosted {
        trees: Vec::new(),
        baseline,
        train_score: Vec::new(),
        validation_score: Vec::new(),
        n_iter: 0,
        importances: vec![0.0; features],
    };
    let mut rng: Rng = Rng::new(mixed(p.seed, 0x5EED));
    let ordered: bool = cols.iter().any(|c| c.orders.len() > 1);
    // One output wherever a sign is set: more than two classes were refused.
    let bounded: bool = !p.constraints.signs.is_empty();
    let sign = |feature: usize| p.constraints.signs.get(feature).copied().unwrap_or(0);
    // With a constraint, CatBoost shrinks the model so far before each new tree
    // (`model_shrink_rate` 0.01, a float32), its start too.
    let keep: f64 = if bounded {
        1.0 - f64::from(0.01f32) * p.step.rate
    } else {
        1.0
    };
    for round in 0..p.rounds {
        if bounded && round > 0 {
            f.par_iter_mut().for_each(|f| *f *= keep);
        }
        gradients(loss, &f, k, &mut g, &mut probs);
        let w: Vec<f64> = bootstrap(&base, &g, k, s.bootstrap, mixed(p.seed, round as u64 + 1));
        let total: f64 = fixed_sum(n, |r| w[r]);
        // λ scaled by the mean weight: the bootstrap's for the scores, the rows' own for the
        // leaves.
        let l2: f64 = s.l2 * total / n as f64;
        let leaf_l2: f64 = s.l2 * base_total / n as f64;
        // CatBoost's noise on the scores: its size follows the gradients, and it fades as the
        // model grows, measured in trees times the learning rate, past ln(rows).
        let noise: f64 = match s.random_strength > 0.0 {
            true => {
                let spread: f64 = (fixed_sum(n, |r| {
                    g[r * k..r * k + k].iter().map(|v| v * v).sum::<f64>()
                }) / n as f64)
                    .sqrt();
                let left: f64 = ((n as f64).ln() - round as f64 * p.step.rate).exp();
                s.random_strength * spread * left / (1.0 + left)
            }
            false => 0.0,
        };
        // Σwg per row, and the rows with a weight: the only ones the histograms read.
        let stats: Vec<f64> = w
            .par_iter()
            .enumerate()
            .flat_map_iter(|(r, w)| g[r * k..r * k + k].iter().map(move |v| w * v).chain([*w]))
            .collect();
        let active: Vec<u32> = (0..n as u32)
            .into_par_iter()
            .filter(|r| w[*r as usize] > 0.0)
            .collect();
        // The order of the rows that this tree reads its target statistics in.
        let v: usize = if ordered {
            1 + (rng.next_u64() % (ORDERS as u64 - 1)) as usize
        } else {
            0
        };
        let mut leaf: Vec<u32> = vec![0; n];
        let mut splits: Vec<Node> = Vec::new();
        let mut picked: Vec<(usize, Code)> = Vec::new();
        // The feature of each level, for the importances.
        let mut levels: Vec<usize> = Vec::new();
        let mut sets: Vec<Left> = Vec::new();
        // The last level's histogram of each column, for the next by subtraction.
        let mut hists: Vec<Option<Vec<f64>>> = vec![None; cols.len()];
        // The rows on the side of the last split with fewer of them, and whether that is the left.
        let (mut few, mut left_few): (Vec<u32>, bool) = (Vec::new(), false);
        for d in 0..s.depth {
            let leaves: usize = 1 << d;
            let pool: Vec<usize> = match s.rsm < 1.0 {
                true => {
                    let mut picked: Vec<usize> = (0..cols.len()).collect();
                    rng.shuffle(&mut picked);
                    picked.truncate(((s.rsm * cols.len() as f64).ceil() as usize).max(1));
                    picked.sort_unstable();
                    picked
                }
                false => (0..cols.len()).collect(),
            };
            let of: Rows = Rows {
                leaf: &leaf,
                stats: &stats,
                k,
            };
            let above: Vec<i8> = levels.iter().map(|feature| sign(*feature)).collect();
            let runs = |c: usize| -> Option<Vec<Vec<usize>>> {
                let signs: Vec<i8> = above
                    .iter()
                    .copied()
                    .chain([sign(cols[c].feature)])
                    .collect();
                signs
                    .iter()
                    .any(|sign| *sign != 0)
                    .then(|| monotone_runs(&signs))
            };
            // Each column's histogram and its best border; columns in groups of `GROUP`, each
            // group's histograms in one pass over the rows: from all the rows, or from the rows of
            // the side with fewer of them and the last level's histograms.
            type Made = (Vec<f64>, Option<(Code, f64)>);
            let made: Vec<Made> = pool
                .par_chunks(GROUP)
                .flat_map_iter(|group| {
                    let (old, new): (Vec<usize>, Vec<usize>) =
                        group.iter().partition(|c| d > 0 && hists[**c].is_some());
                    let refs = |cs: &[usize]| -> Vec<(&[Code], usize)> {
                        cs.iter()
                            .map(|c| (cols[*c].order(v), cols[*c].levels))
                            .collect()
                    };
                    let mut hist: Vec<(usize, Vec<f64>)> = Vec::new();
                    if !new.is_empty() {
                        hist.extend(new.iter().copied().zip(histograms(
                            &refs(&new),
                            &active,
                            &of,
                            u32::MAX,
                            leaves,
                        )));
                    }
                    if !old.is_empty() {
                        let half: u32 = (leaves / 2) as u32;
                        let of_few: Vec<Vec<f64>> =
                            histograms(&refs(&old), &few, &of, half - 1, leaves / 2);
                        hist.extend(old.iter().zip(of_few).map(|(c, r)| {
                            let parent: &[f64] = hists[*c].as_deref().unwrap_or_default();
                            (
                                *c,
                                children(parent, &r, left_few, cols[*c].levels * (k + 1), leaves),
                            )
                        }));
                    }
                    hist.sort_unstable_by_key(|(c, _)| *c);
                    hist.into_iter().map(|(c, hist)| {
                        let best: Option<(Code, f64)> = best_border(
                            &hist,
                            &cols[c],
                            k,
                            leaves,
                            l2,
                            s.cosine,
                            runs(c).as_deref(),
                        );
                        (hist, best)
                    })
                })
                .collect();
            hists.iter_mut().for_each(|h| *h = None);
            let mut chosen: Option<(Chosen, f64)> = None;
            for (c, (hist, found)) in pool.iter().zip(made) {
                if let Some((border, raw)) = found {
                    let v: f64 = if noise > 0.0 {
                        raw + noise * normal(&mut rng)
                    } else {
                        raw
                    };
                    if chosen.is_none_or(|(best, _)| v > best.score) {
                        chosen = Some((
                            Chosen {
                                column: *c,
                                border,
                                score: v,
                            },
                            raw,
                        ));
                    }
                }
                hists[*c] = Some(hist);
            }
            let Some((chosen, _)) = chosen else { break };
            let column: &Column = &cols[chosen.column];
            levels.push(column.feature);
            let (border, order): (Code, &[Code]) = (chosen.border, column.order(v));
            picked.push((chosen.column, border));
            leaf.par_iter_mut()
                .zip(order.par_iter())
                .for_each(|(l, o)| *l |= u32::from(*o > border) << d);
            // As CatBoost: one side for the whole level.
            let right: usize = active
                .par_iter()
                .filter(|r| order[**r as usize] > border)
                .count();
            left_few = 2 * right > active.len();
            few = active
                .par_iter()
                .copied()
                .filter(|r| (order[*r as usize] > border) != left_few)
                .collect();
            splits.push(node_of(bins, column, border, s, &mut sets));
        }
        // The leaves read the first order: the splits on a target statistic part the rows again.
        for (d, (column, border)) in picked
            .iter()
            .enumerate()
            .filter(|(_, (c, _))| cols[*c].orders.len() > 1)
        {
            let order: &[Code] = cols[*column].order(0);
            leaf.par_iter_mut()
                .zip(order.par_iter())
                .for_each(|(l, o)| *l = *l & !(1 << d) | u32::from(o > border) << d);
        }
        // The leaves: one Newton step each, on every row at its own weight (the bootstrap only
        // chooses the splits, as in CatBoost), from blocks of rows added in order.
        let leaves: usize = 1 << splits.len();
        let all_rows: Vec<u32> = (0..n as u32).collect();
        let sums: Vec<(Vec<f64>, Vec<f64>)> = all_rows
            .par_chunks(BLOCK)
            .map(|rows| {
                let (mut sum_g, mut sum_h): (Vec<f64>, Vec<f64>) =
                    (vec![0.0; leaves * k], vec![0.0; leaves * k * k]);
                for row in rows {
                    let (row, at): (usize, usize) = (*row as usize, leaf[*row as usize] as usize);
                    let weight: f64 = base[row];
                    if weight == 0.0 {
                        continue;
                    }
                    for c in 0..k {
                        sum_g[at * k + c] += weight * g[row * k + c];
                    }
                    match loss {
                        Loss::Squared(_) => sum_h[at] += weight,
                        Loss::Binary(..) => sum_h[at] += weight * probs[row] * (1.0 - probs[row]),
                        _ => {
                            let pr: &[f64] = &probs[row * k..row * k + k];
                            for a in 0..k {
                                for b in 0..k {
                                    // p(1 − p) as p times the others' sum: at p = 1 − 1e-17,
                                    // p − p² rounds to 0 beside off-diagonals of −1e-17, an
                                    // indefinite matrix whose solve blew the step up to 1e71.
                                    let h: f64 = match a == b {
                                        true => {
                                            pr[a]
                                                * (0..k)
                                                    .filter(|c| *c != a)
                                                    .map(|c| pr[c])
                                                    .sum::<f64>()
                                        }
                                        false => -pr[a] * pr[b],
                                    };
                                    sum_h[at * k * k + a * k + b] += weight * h;
                                }
                            }
                        }
                    }
                }
                (sum_g, sum_h)
            })
            .collect();
        let (mut sum_g, mut sum_h): (Vec<f64>, Vec<f64>) =
            (vec![0.0; leaves * k], vec![0.0; leaves * k * k]);
        for (bg, bh) in sums {
            sum_g.iter_mut().zip(bg).for_each(|(s, b)| *s += b);
            sum_h.iter_mut().zip(bh).for_each(|(s, b)| *s += b);
        }
        let (mut counts, mut weights): (Vec<u32>, Vec<f64>) = (vec![0; leaves], vec![0.0; leaves]);
        leaf.iter().zip(&base).for_each(|(l, w)| {
            counts[*l as usize] += 1;
            weights[*l as usize] += w;
        });
        let mut steps: Vec<Vec<f64>> = (0..leaves)
            .map(|at| match k {
                1 if sum_h[at] > 0.0 || sum_g[at] != 0.0 => vec![sum_g[at] / (sum_h[at] + leaf_l2)],
                1 => vec![0.0],
                _ => solve(
                    sum_h[at * k * k..(at + 1) * k * k].to_vec(),
                    &sum_g[at * k..(at + 1) * k],
                    leaf_l2,
                ),
            })
            .collect();
        if bounded {
            // A leaf with no curvature takes no step (below), so it has none to put in order.
            let mut one: Vec<f64> = steps
                .iter()
                .map(|step| if step[0].abs() <= 1e150 { step[0] } else { 0.0 })
                .collect();
            let weights: Vec<f64> = sum_h.iter().map(|h| h + leaf_l2).collect();
            let signs: Vec<i8> = levels.iter().map(|feature| sign(*feature)).collect();
            monotone_runs(&signs)
                .iter()
                .for_each(|run| never_falling(&mut one, &weights, run));
            steps = one.into_iter().map(|v| vec![v]).collect();
        }
        let mut values: Vec<f64> = vec![0.0; leaves * k];
        for (at, step) in steps.iter().enumerate() {
            // With `l2_leaf_reg(0.0)` a saturated leaf has no curvature (p(1 − p) is 0): no step,
            // as a leaf with no rows, never ±inf, which would make every later score NaN. The
            // softmax solve's floor turned a hessian of 0 into a step of 4e307, inf times the
            // rate: a leaf past 1e150 (no score of a class comes near) is that case, and its
            // squares in the importances would overflow too.
            let step: Vec<f64> = step.iter().map(|v| p.step.rate * v).collect();
            let step: Vec<f64> = if step.iter().all(|v| v.abs() <= 1e150) {
                step
            } else {
                vec![0.0; k]
            };
            values[at * k..(at + 1) * k].copy_from_slice(&step);
        }
        f.par_chunks_mut(k).zip(leaf.par_iter()).for_each(|(f, l)| {
            for c in 0..k {
                f[c] += values[*l as usize * k + c];
            }
        });
        // What the shrinks after this tree leave of it.
        let left: f64 = keep.powi((p.rounds - 1 - round) as i32);
        if bounded {
            values.iter_mut().for_each(|v| *v *= left);
        }
        // CatBoost's PredictionValuesChange: on each level, how far the two leaves that differ
        // only there are from their weighted mean, weighted by their rows' weights.
        for (d, feature) in levels.iter().enumerate() {
            for a in (0..leaves).filter(|a| a >> d & 1 == 0) {
                let b: usize = a | 1 << d;
                let both: f64 = weights[a] + weights[b];
                if both == 0.0 {
                    continue;
                }
                for c in 0..k {
                    let (va, vb): (f64, f64) = (values[a * k + c], values[b * k + c]);
                    let mean: f64 = (va * weights[a] + vb * weights[b]) / both;
                    boosted.importances[*feature] +=
                        (va - mean).powi(2) * weights[a] + (vb - mean).powi(2) * weights[b];
                }
            }
        }
        for c in 0..k {
            boosted
                .trees
                .push(oblivious(&splits, &sets, &values, &counts, k, c));
        }
        boosted.n_iter += 1;
    }
    if bounded {
        boosted
            .baseline
            .iter_mut()
            .for_each(|start| *start *= keep.powi(p.rounds as i32 - 1));
    }
    let sum: f64 = boosted.importances.iter().sum();
    if sum > 0.0 {
        boosted
            .importances
            .iter_mut()
            .for_each(|share| *share *= 100.0 / sum);
    }
    boosted
}

/// CatBoost's automatic learning rate for `rows` rows and `iterations` rounds: exp(a ln rows +
/// b ln iterations + c), at most 0.5, rounded to 6 digits as CatBoost rounds it. The constants
/// were fitted to CatBoost 1.2's choices (`analysis/2026-11-20/catboost/lr.py`), which they
/// reproduce on every probe.
fn auto_learning_rate(loss: &str, rows: usize, iterations: usize) -> f64 {
    let (a, b, c): (f64, f64, f64) = match loss {
        "Logloss" => (0.427, -0.917, -1.1905895),
        "MultiClass" => (0.051, -0.845, 2.948052),
        _ => (0.158, -0.813, 1.329005),
    };
    let lr: f64 = (a * (rows as f64).ln() + b * (iterations as f64).ln() + c)
        .exp()
        .min(0.5);
    ((lr * 1e6).round() / 1e6) as f32 as f64
}

/// CatBoost's settings, with its names and defaults (catboost 1.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CatBoostParams {
    /// `None`: `"RMSE"`, `"Logloss"` or `"MultiClass"`, by the model and the classes.
    loss_function: Option<String>,
    iterations: usize,
    /// `None`: CatBoost's automatic rate.
    learning_rate: Option<f64>,
    depth: usize,
    l2_leaf_reg: f64,
    border_count: usize,
    random_strength: f64,
    /// `None`: `"MVS"`, or `"Bayesian"` for more than two classes.
    bootstrap_type: Option<String>,
    bagging_temperature: f64,
    subsample: f64,
    random_seed: u64,
    one_hot_max_size: usize,
    /// `None`: `true` for `"RMSE"`, `false` for the classifiers.
    boost_from_average: Option<bool>,
    rsm: f64,
    nan_mode: String,
    score_function: String,
    scale_pos_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    class_weights: Option<ClassWeight>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cat_features: Vec<String>,
    /// Written only when set.
    #[serde(default, skip_serializing_if = "Signs::is_empty")]
    monotone_constraints: Signs,
}

impl Default for CatBoostParams {
    fn default() -> Self {
        Self {
            loss_function: None,
            iterations: 1000,
            learning_rate: None,
            depth: 6,
            l2_leaf_reg: 3.0,
            border_count: 254,
            random_strength: 1.0,
            bootstrap_type: None,
            bagging_temperature: 1.0,
            subsample: 0.8,
            random_seed: 0,
            one_hot_max_size: 2,
            boost_from_average: None,
            rsm: 1.0,
            nan_mode: "Min".into(),
            score_function: "Cosine".into(),
            scale_pos_weight: 1.0,
            class_weights: None,
            cat_features: Vec::new(),
            monotone_constraints: Signs::new(),
        }
    }
}

const REGRESSION: &str = "\"RMSE\"";
const CLASSIFICATION: &str = "\"Logloss\" (two classes) or \"MultiClass\"";

impl CatBoostParams {
    /// The loss's name, for `classes` classes (0 for a regressor).
    pub(crate) fn loss(&self, classes: usize) -> &str {
        match (self.loss_function.as_deref(), classes) {
            (Some(name), _) => name,
            (None, 0) => "RMSE",
            (None, 2) => "Logloss",
            (None, _) => "MultiClass",
        }
    }

    fn bootstrap(&self, classes: usize) -> Bootstrap {
        match self.bootstrap_type.as_deref() {
            Some("No") => Bootstrap::No,
            Some("Bayesian") => Bootstrap::Bayesian(self.bagging_temperature),
            Some("Bernoulli") => Bootstrap::Bernoulli(self.subsample),
            Some(_) => Bootstrap::Mvs(self.subsample),
            None if classes > 2 => Bootstrap::Bayesian(self.bagging_temperature),
            None => Bootstrap::Mvs(self.subsample),
        }
    }

    /// The plan for `rows` rows and `classes` classes (0 for a regressor).
    fn plan_for(&self, rows: usize, classes: usize) -> Plan {
        let loss: &str = self.loss(classes);
        // CatBoost keeps the rate as a 32-bit float.
        let rate: f64 = self.learning_rate.map_or_else(
            || auto_learning_rate(loss, rows, self.iterations),
            |r| r as f32 as f64,
        );
        let from_average: bool = self.boost_from_average.unwrap_or(loss == "RMSE");
        Plan {
            dart: None,
            goss: None,
            forest: false,
            bagging: None,
            rounds: self.iterations,
            step: Step::new(self.l2_leaf_reg, rate),
            max_depth: Some(self.depth),
            max_leaf_nodes: None,
            depth_wise: false,
            min_samples_leaf: 1,
            max_features: 1.0,
            by_tree: 1.0,
            by_level: 1.0,
            by_node: 1.0,
            subsample: 1.0,
            subsample_freq: 0,
            rules: Rules::Sklearn,
            seed: self.random_seed,
            early_stopping: false,
            validation_fraction: 0.1,
            n_iter_no_change: 10,
            tol: 0.0,
            keep_best: false,
            base_score: (!from_average).then_some(0.0),
            constraints: std::sync::Arc::default(),
            symmetric: Some(Symmetric {
                depth: self.depth,
                l2: self.l2_leaf_reg,
                random_strength: self.random_strength,
                bootstrap: self.bootstrap(classes),
                one_hot_max_size: self.one_hot_max_size,
                rsm: self.rsm,
                nan_max: self.nan_mode == "Max",
                cosine: self.score_function == "Cosine",
            }),
        }
    }
}

impl Library for CatBoostParams {
    fn explains_last_level_first(&self) -> bool {
        true
    }

    fn check(&self, classifier: bool) -> Result<(), ModelError> {
        let loss: Option<&str> = self.loss_function.as_deref();
        let given: &str = loss.unwrap_or_default();
        match classifier {
            true => {
                rule(
                    matches!(loss, None | Some("Logloss" | "MultiClass")),
                    "loss_function",
                    given,
                    CLASSIFICATION,
                )?;
                self.class_weights
                    .as_ref()
                    .map_or(Ok(()), |w| w.check(false))?;
            }
            false => {
                rule(
                    matches!(loss, None | Some("RMSE")),
                    "loss_function",
                    given,
                    REGRESSION,
                )?;
                rule(
                    self.class_weights.is_none(),
                    "class_weights",
                    "set",
                    "none: a regressor has no classes",
                )?;
            }
        }
        rule(
            self.iterations > 0,
            "iterations",
            self.iterations,
            "1 or more",
        )?;
        // CatBoost keeps the rate as float32: 1e50 was inf there, 1e-50 was 0.
        let float32 =
            |rate: f64| (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&rate);
        self.learning_rate.map_or(Ok(()), |rate| {
            rule(
                float32(rate),
                "learning_rate",
                rate,
                "a number from 1.2e-38 to 3.4e38 (float32's), as CatBoost keeps it",
            )
        })?;
        rule(
            (1..=16).contains(&self.depth),
            "depth",
            self.depth,
            "1 to 16",
        )?;
        at_least_zero("l2_leaf_reg", self.l2_leaf_reg)?;
        rule(
            (1..=65_534).contains(&self.border_count),
            "border_count",
            self.border_count,
            "1 to 65,534",
        )?;
        at_least_zero("random_strength", self.random_strength)?;
        let kind: Option<&str> = self.bootstrap_type.as_deref();
        let ok: bool = matches!(kind, None | Some("MVS" | "Bayesian" | "Bernoulli" | "No"));
        rule(
            ok,
            "bootstrap_type",
            kind.unwrap_or_default(),
            "\"MVS\", \"Bayesian\", \"Bernoulli\" or \"No\"",
        )?;
        at_least_zero("bagging_temperature", self.bagging_temperature)?;
        share("subsample", self.subsample)?;
        share("rsm", self.rsm)?;
        rule(
            matches!(self.nan_mode.as_str(), "Min" | "Max"),
            "nan_mode",
            &self.nan_mode,
            "\"Min\" or \"Max\"",
        )?;
        let ok: bool = matches!(self.score_function.as_str(), "Cosine" | "L2");
        rule(
            ok,
            "score_function",
            &self.score_function,
            "\"Cosine\" or \"L2\"",
        )?;
        above_zero("scale_pos_weight", self.scale_pos_weight)?;
        check_signs("monotone_constraints", &self.monotone_constraints)?;
        rule(
            self.scale_pos_weight == 1.0 || self.class_weights.is_none(),
            "scale_pos_weight",
            self.scale_pos_weight,
            "1 with class_weights (CatBoost takes only one of them)",
        )
    }

    fn constraints(&self) -> (Option<&Signs>, Option<&Interactions>) {
        (Some(&self.monotone_constraints), None)
    }

    fn plan(&self, rows: usize) -> Plan {
        self.plan_for(rows, 0)
    }

    fn classifier_plan(&self, rows: usize, classes: usize) -> Plan {
        self.plan_for(rows, classes)
    }

    /// The library reads every feature as float32.
    fn float32(&self) -> bool {
        true
    }

    /// The automatic learning rate reads the rounds, and so does the shrinking of a model with
    /// monotone constraints.
    fn rounds_setting(&self) -> Option<&'static str> {
        (self.learning_rate.is_some() && self.monotone_constraints.is_empty())
            .then_some("iterations")
    }

    fn max_bins(&self) -> usize {
        self.border_count + 1
    }

    fn categorical(&self, dataset: &Dataset, target: &str) -> Result<Vec<String>, ModelError> {
        let names: Option<&[String]> =
            (!self.cat_features.is_empty()).then_some(&self.cat_features[..]);
        categorical_columns(dataset, target, names)
    }

    fn regression<'a>(&self, y: &'a [f64]) -> Result<Loss<'a>, ModelError> {
        match self.loss(0) {
            "RMSE" => {
                // The split scores and the importances square the residuals: their sum must stay finite.
                let (low, high): (f64, f64) = y
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                        (l.min(*v), h.max(*v))
                    });
                // Without the average as the start, the residuals are the values themselves.
                let range: f64 = match (y.is_empty(), self.boost_from_average.unwrap_or(true)) {
                    (true, _) => 0.0,
                    (false, true) => high - low,
                    (false, false) => low.abs().max(high.abs()),
                };
                rule(
                    range <= 1e150,
                    "target",
                    format!("a range of {range:e}"),
                    "a range of at most 1e150 (values within it without boost_from_average), whose squares add up: scale the target",
                )?;
                Ok(Loss::Squared(y))
            }
            other => Err(ModelError::InvalidSetting {
                setting: "loss_function",
                value: other.into(),
                expected: REGRESSION,
            }),
        }
    }

    fn classification<'a>(
        &self,
        y: &'a [u32],
        classes: usize,
        _train: usize,
    ) -> Result<Loss<'a>, ModelError> {
        match (self.loss(classes), classes) {
            ("Logloss", 2) => Ok(Loss::Binary(y, [1.0, self.scale_pos_weight])),
            ("MultiClass", k) if k > 2 => Ok(Loss::Classes(y, k, 1.0)),
            (other, _) => Err(ModelError::InvalidSetting {
                setting: "loss_function",
                value: other.into(),
                expected: CLASSIFICATION,
            }),
        }
    }

    fn class_weight(&self) -> Option<&ClassWeight> {
        self.class_weights.as_ref()
    }

    fn log_link(&self) -> bool {
        false
    }
}

macro_rules! catboost_settings {
    ($model:ident) => {
        impl $model {
            /// The rounds of trees. Default 1000. `n_estimators` is the same.
            #[track_caller]
            pub fn iterations(mut self, iterations: usize) -> Self {
                self.params.iterations = iterations;
                self.checked()
            }

            /// [`Self::iterations`], by scikit-learn's name.
            #[track_caller]
            pub fn n_estimators(self, n_estimators: usize) -> Self {
                self.iterations(n_estimators)
            }

            /// How much of each tree's step is taken, above 0. Default: CatBoost's choice
            /// from the rows and the rounds (`learning_rate_` after `fit`).
            #[track_caller]
            pub fn learning_rate(mut self, learning_rate: f64) -> Self {
                self.params.learning_rate = Some(learning_rate);
                self.checked()
            }

            /// The splits of every tree, 1 to 16: a tree has 2^depth leaves. Default 6.
            #[track_caller]
            pub fn depth(mut self, depth: usize) -> Self {
                self.params.depth = depth;
                self.checked()
            }

            /// [`Self::depth`], by scikit-learn's name.
            #[track_caller]
            pub fn max_depth(self, max_depth: usize) -> Self {
                self.depth(max_depth)
            }

            /// The L2 penalty on the leaf values, added to each leaf's hessian. Default 3.
            #[track_caller]
            pub fn l2_leaf_reg(mut self, l2_leaf_reg: f64) -> Self {
                self.params.l2_leaf_reg = l2_leaf_reg;
                self.checked()
            }

            /// [`Self::l2_leaf_reg`], by XGBoost's name.
            #[track_caller]
            pub fn reg_lambda(self, reg_lambda: f64) -> Self {
                self.l2_leaf_reg(reg_lambda)
            }

            /// The most borders of a number, 1 to 65,534. Default 254. A feature with more
            /// distinct values gets quantile buckets (CatBoost's are `GreedyLogSum`).
            #[track_caller]
            pub fn border_count(mut self, border_count: usize) -> Self {
                self.params.border_count = border_count;
                self.checked()
            }

            /// How much random noise is added to the split scores, 0 for none. Default 1.
            /// The noise follows the gradients' size and fades as the model grows.
            #[track_caller]
            pub fn random_strength(mut self, random_strength: f64) -> Self {
                self.params.random_strength = random_strength;
                self.checked()
            }

            /// How each tree weighs the rows: `"MVS"` (the default for a regressor and two
            /// classes: rows with larger gradients kept more often), `"Bayesian"` (the
            /// default for more classes: each row weighted (−ln u)^`bagging_temperature`),
            /// `"Bernoulli"` (each row kept with chance `subsample`) or `"No"`.
            #[track_caller]
            pub fn bootstrap_type(mut self, bootstrap_type: &str) -> Self {
                self.params.bootstrap_type = Some(bootstrap_type.into());
                self.checked()
            }

            /// The power of `"Bayesian"`'s weights: 0 weighs every row once. Default 1.
            #[track_caller]
            pub fn bagging_temperature(mut self, bagging_temperature: f64) -> Self {
                self.params.bagging_temperature = bagging_temperature;
                self.checked()
            }

            /// The share of the rows `"MVS"` and `"Bernoulli"` keep. Default 0.8.
            #[track_caller]
            pub fn subsample(mut self, subsample: f64) -> Self {
                self.params.subsample = subsample;
                self.checked()
            }

            /// The seed of the bootstrap, the noise and the order of the target statistics.
            /// Default 0, CatBoost's.
            pub fn random_seed(mut self, random_seed: u64) -> Self {
                self.params.random_seed = random_seed;
                self
            }

            /// [`Self::random_seed`], by scikit-learn's name.
            pub fn random_state(self, random_state: u64) -> Self {
                self.random_seed(random_state)
            }

            /// A text column of at most this many categories is split one category against
            /// the rest; one of more becomes target statistics. Default 2.
            pub fn one_hot_max_size(mut self, one_hot_max_size: usize) -> Self {
                self.params.one_hot_max_size = one_hot_max_size;
                self
            }

            /// The columns to treat as categories. Default (and `&[]`): every text column, as
            /// CatBoost would need them listed to read text at all.
            pub fn cat_features(mut self, cat_features: &[&str]) -> Self {
                self.params.cat_features =
                    cat_features.iter().map(|name| name.to_string()).collect();
                self
            }

            /// How the prediction must follow a number: 1, it never falls as the feature rises;
            /// -1, it never rises; a feature left out is free:
            /// `.monotone_constraints(&[("area", 1), ("age", -1)])`. For a number target or two
            /// classes. As in CatBoost, the model then also shrinks by 1% of the learning rate
            /// before each tree (`model_shrink_rate`).
            #[track_caller]
            pub fn monotone_constraints(mut self, signs: &[(&str, i32)]) -> Self {
                self.params.monotone_constraints = signs_of(signs);
                self.checked()
            }

            /// `true` starts every prediction from the constant with the lowest loss, `false`
            /// from 0. Default: `true` for `"RMSE"`, `false` for the classifiers.
            pub fn boost_from_average(mut self, boost_from_average: bool) -> Self {
                self.params.boost_from_average = Some(boost_from_average);
                self
            }

            /// The share of the features each level of a tree draws. Default 1.
            #[track_caller]
            pub fn rsm(mut self, rsm: f64) -> Self {
                self.params.rsm = rsm;
                self.checked()
            }

            /// [`Self::rsm`], by XGBoost's and LightGBM's name.
            #[track_caller]
            pub fn colsample_bylevel(self, colsample_bylevel: f64) -> Self {
                self.rsm(colsample_bylevel)
            }

            /// Where a missing number goes: `"Min"` (the default: below every value) or
            /// `"Max"` (above every value).
            #[track_caller]
            pub fn nan_mode(mut self, nan_mode: &str) -> Self {
                self.params.nan_mode = nan_mode.into();
                self.checked()
            }

            /// How a split is scored: `"Cosine"` (the default) or `"L2"`.
            #[track_caller]
            pub fn score_function(mut self, score_function: &str) -> Self {
                self.params.score_function = score_function.into();
                self.checked()
            }

            /// The learning rate of the fit: the one set, or CatBoost's choice for the rows
            /// and rounds `fit` saw. 0 before `fit`.
            pub fn learning_rate_(&self) -> f64 {
                let rows: usize = self
                    .estimators_
                    .first()
                    .map_or(0, |tree| tree.n_node_samples()[0] as usize);
                match (self.params.learning_rate, rows) {
                    (_, 0) => 0.0, // not fitted
                    (Some(rate), _) => rate,
                    (None, rows) => auto_learning_rate(
                        self.params.loss(self.class_count()),
                        rows,
                        self.params.iterations,
                    ),
                }
            }
        }
    };
}

boosted_model! {
    regressor
    /// Gradient boosting with CatBoost's names, defaults and trees: `catboost.CatBoostRegressor`.
    ///
    /// 1000 symmetric trees of depth 6 on the squared error (`"RMSE"`), from the mean, with
    /// CatBoost's automatic learning rate. Each tree weighs the rows by minimal variance
    /// sampling (`"MVS"`, 0.8 of them) and adds noise to the split scores
    /// (`random_strength`). With `random_strength(0.0)` and `bootstrap_type("No")`, at most
    /// 254 distinct values per feature and no text column of more than `one_hot_max_size`
    /// categories, the trees are CatBoost's, split for split, and the predictions agree to
    /// 1e-6. The bootstrap and the noise draw from rusmlai's own generator, so with them the
    /// trees differ from CatBoost's as two seeds of CatBoost do.
    ///
    /// Text columns (or `cat_features`) become CatBoost's ordered target statistics
    /// (`Borders` with priors 0, 0.5 and 1 on the target above its median, and `Counter`),
    /// or one-hot splits up to `one_hot_max_size` categories. Each statistic is taken in four
    /// orders of the rows, as in CatBoost: a tree picks its splits in one of three, and its
    /// leaves read the fourth. rusmlai's generator draws the orders, not CatBoost's, so the
    /// statistics and the trees that split on them differ from CatBoost's as two seeds of
    /// CatBoost do. An unseen
    /// category is valued as one with no rows (the prior, a count of 0), as in CatBoost; so is
    /// a missing value, which CatBoost refuses. A split on a statistic is stored as a split on a set of categories, so a
    /// column holds at most 255 categories.
    ///
    /// CatBoost settings with no setter: `thread_count`, `verbose`, `logging_level`,
    /// `train_dir`, `allow_writing_files`, `task_type`, `used_ram_limit` and the other
    /// system settings. Not yet: losses other than `"RMSE"`, `grow_policy` (`"Depthwise"`,
    /// `"Lossguide"`), `boosting_type="Ordered"`, combinations of categories
    /// (`max_ctr_complexity` is 1), `GreedyLogSum` borders for a feature with more than 254
    /// values, `fit_eval_set` and early stopping, `leaf_estimation_iterations` above 1,
    /// `model_shrink_rate`, text and embedding features.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!(
    ///         "area" => [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    ///         "rooms" => [1, 2, 2, 3, 3, 3, 4, 4],
    ///         "price" => [150.0, 180.0, 200.0, 260.0, 270.0, 310.0, 400.0, 420.0],
    ///     )
    ///     .unwrap(),
    ///     "",
    /// );
    /// let mut model = CatBoostRegressor::new().iterations(200).depth(2);
    /// model.fit(&ds, "price");
    /// assert_eq!(model.n_iter_, 200);
    /// assert!(model.score(&ds, "price") > 0.95);
    ///
    /// // CatBoost's trees, split for split: no noise and no bootstrap.
    /// let mut exact = CatBoostRegressor::new()
    ///     .iterations(50)
    ///     .learning_rate(0.3)
    ///     .random_strength(0.0)
    ///     .bootstrap_type("No");
    /// exact.fit(&ds, "price");
    /// assert_eq!(exact.learning_rate_(), 0.3);
    /// assert!(exact.score(&ds, "price") > 0.99);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from catboost import CatBoostRegressor
    /// ds = pd.DataFrame({
    ///     "area": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    ///     "rooms": [1, 2, 2, 3, 3, 3, 4, 4],
    ///     "price": [150.0, 180.0, 200.0, 260.0, 270.0, 310.0, 400.0, 420.0],
    /// })
    /// x, y = ds[["area", "rooms"]], ds["price"]
    /// model = CatBoostRegressor(iterations=200, depth=2, verbose=0, allow_writing_files=False).fit(x, y)
    /// assert model.tree_count_ == 200
    /// assert model.score(x, y) > 0.95
    ///
    /// exact = CatBoostRegressor(iterations=50, learning_rate=0.3, random_strength=0, bootstrap_type="No",
    ///                           verbose=0, allow_writing_files=False).fit(x, y)
    /// assert abs(exact.learning_rate_ - 0.3) < 1e-7
    /// assert exact.score(x, y) > 0.99
    /// ```
    pub struct CatBoostRegressor(CatBoostParams = CatBoostParams::default());
}

catboost_settings!(CatBoostRegressor);

impl CatBoostRegressor {
    fn class_count(&self) -> usize {
        0
    }

    /// 1000 symmetric trees of depth 6 on the squared error, with CatBoost's learning rate.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the trees lower: `"RMSE"`, the only loss so far.
    #[track_caller]
    pub fn loss_function(mut self, loss_function: &str) -> Self {
        self.params.loss_function = Some(loss_function.into());
        self.checked()
    }
}

boosted_model! {
    classifier
    /// Gradient boosting with CatBoost's names, defaults and trees: `catboost.CatBoostClassifier`.
    ///
    /// Two classes boost the log loss (`"Logloss"`, from 0, rows weighed by `"MVS"`); more
    /// classes boost the softmax (`"MultiClass"`, rows weighed by `"Bayesian"`): one
    /// symmetric tree per round whose leaves hold a value per class, each leaf one Newton
    /// step with the full hessian of the softmax, as CatBoost's. The trees are
    /// [`CatBoostRegressor`]'s; `estimators_` holds one tree per class and round, the
    /// classes' trees of a round alike but for their values. `class_weights` weighs each
    /// row by its class (`"Balanced"` is CatBoost's `auto_class_weights`), and
    /// `scale_pos_weight` the rows of the second of two classes.
    ///
    /// CatBoost settings with no setter: those of [`CatBoostRegressor`]. Not yet: the same,
    /// and the losses other than `"Logloss"` and `"MultiClass"`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!(
    ///         "hours" => [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    ///         "passed" => [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    ///     )
    ///     .unwrap(),
    ///     "",
    /// );
    /// let mut model = CatBoostClassifier::new().iterations(100);
    /// model.fit(&ds, "passed");
    /// assert_eq!(model.classes_, ["0", "1"]);
    /// assert_eq!(model.score(&ds, "passed"), 1.0);
    /// // 16 rows: CatBoost's learning rate is small (0.0146), so 100 rounds stay cautious.
    /// assert!(model.predict_proba(&ds).to_list("1")[15] > 0.6);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from catboost import CatBoostClassifier
    /// ds = pd.DataFrame({
    ///     "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    ///     "passed": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    /// })
    /// x, y = ds[["hours"]], ds["passed"]
    /// model = CatBoostClassifier(iterations=100, verbose=0, allow_writing_files=False).fit(x, y)
    /// assert model.classes_.tolist() == [0, 1]
    /// assert model.score(x, y) == 1.0
    /// assert model.predict_proba(x)[15, 1] > 0.6
    /// ```
    pub struct CatBoostClassifier(CatBoostParams = CatBoostParams::default());
}

catboost_settings!(CatBoostClassifier);

impl CatBoostClassifier {
    fn class_count(&self) -> usize {
        self.classes_.len()
    }

    /// 1000 symmetric trees of depth 6 on the log loss, with CatBoost's learning rate.
    pub fn new() -> Self {
        Self::default()
    }

    /// `"Logloss"` (two classes) or `"MultiClass"`. Default: by the classes.
    #[track_caller]
    pub fn loss_function(mut self, loss_function: &str) -> Self {
        self.params.loss_function = Some(loss_function.into());
        self.checked()
    }

    /// How much each class counts: your own weights, `[("yes", 5.0), ("no", 1.0)]`.
    #[track_caller]
    pub fn class_weights(mut self, class_weights: impl Into<ClassWeight>) -> Self {
        self.params.class_weights = Some(class_weights.into());
        self.checked()
    }

    /// `"Balanced"`: every class counts as much in total (scikit-learn's `"balanced"`).
    #[track_caller]
    pub fn auto_class_weights(mut self, auto_class_weights: &str) -> Self {
        crate::models::check(
            auto_class_weights == "Balanced",
            "auto_class_weights",
            auto_class_weights,
            "\"Balanced\"",
        );
        self.params.class_weights = Some(ClassWeight::from("balanced"));
        self
    }

    /// How much more a row of the second of two classes counts, above 0. Default 1.
    #[track_caller]
    pub fn scale_pos_weight(mut self, scale_pos_weight: f64) -> Self {
        self.params.scale_pos_weight = scale_pos_weight;
        self.checked()
    }
}

/// `save_model` / `try_save_model` on a CatBoost-named model.
macro_rules! catboost_export {
    ($model:ident, $columns:literal, $target:literal) => {
        impl $model {
            /// Writes the fitted model as CatBoost's own JSON model, which Python reads with
            /// `CatBoostRegressor().load_model(path, format="json")` (or `CatBoostClassifier`)
            /// and which predicts what this model predicts. (catboost:
            /// `model.save_model("model.json", format="json")`) Text columns go in as categories:
            /// there, give a missing one as any text the model does not know. Panics with the
            /// error's message at your line.
            ///
            /// ```
            /// use rusmlai::prelude::*;
            #[doc = concat!("let ds = read_csv(\"tests/fixtures/data/students.csv\").select(&", $columns, ").dropna(&[]);")]
            #[doc = concat!("let mut model = ", stringify!($model), "::new().iterations(5);")]
            #[doc = concat!("model.fit(&ds, \"", $target, "\");")]
            #[doc = concat!("let path = std::env::temp_dir().join(\"rusmlai-doc-", stringify!($model), ".json\");")]
            /// model.save_model(&path);
            /// assert!(std::fs::read_to_string(&path).unwrap().contains("oblivious_trees"));
            /// ```
            ///
            /// Edge case: a model that was never fitted has nothing to write:
            /// ```
            /// use rusmlai::prelude::*;
            #[doc = concat!("let model = ", stringify!($model), "::new();")]
            /// let path = std::env::temp_dir().join("rusmlai-doc-unfitted");
            /// assert!(matches!(model.try_save_model(&path), Err(ModelError::NotFitted { .. })));
            /// ```
            ///
            /// Python:
            ///
            /// ```python
            /// import tempfile
            /// import pandas as pd
            /// from catboost import CatBoostClassifier, CatBoostRegressor
            /// ds = pd.read_csv("tests/fixtures/data/students.csv")[["age", "cgpa", "passed"]].dropna()
            /// kw = dict(iterations=5, verbose=0, allow_writing_files=False)
            /// for model, y in [(CatBoostRegressor(**kw), "cgpa"), (CatBoostClassifier(**kw), "passed")]:
            ///     x = ds.drop(columns=[y] if y == "passed" else [y, "passed"])
            ///     model.fit(x, ds[y].astype(int) if y == "passed" else ds[y])
            ///     path = tempfile.mkdtemp() + "/model.json"
            ///     model.save_model(path, format="json")
            ///     assert "oblivious_trees" in open(path).read()
            /// ```
            #[track_caller]
            pub fn save_model(&self, path: impl AsRef<std::path::Path>) {
                crate::error::OrFatal::or_fatal(self.try_save_model(path))
            }

            /// [`Self::save_model`] that returns the error.
            pub fn try_save_model(&self, path: impl AsRef<std::path::Path>) -> Result<(), ModelError> {
                if self.target.is_none() {
                    return Err(ModelError::NotFitted { model: stringify!($model) });
                }
                let (classes, label_type): (&[String], Option<&DataType>) = self.export_classes();
                let model = crate::models::export::CatBoostModel {
                    trees: &self.estimators_,
                    baseline: &self.baseline,
                    names: &self.feature_names_in_,
                    categories: &self.categories,
                    loss: self.params.loss(classes.len()),
                    classes,
                    label_type,
                    nan_max: self.params.nan_mode == "Max",
                };
                crate::models::export::catboost_json(&model, path.as_ref())
            }
        }
    };
}

impl CatBoostRegressor {
    fn export_classes(&self) -> (&[String], Option<&DataType>) {
        (&[], None)
    }
}

impl CatBoostClassifier {
    fn export_classes(&self) -> (&[String], Option<&DataType>) {
        (&self.classes_, self.dtype.as_ref())
    }
}

catboost_export!(CatBoostRegressor, r#"["age", "cgpa"]"#, "cgpa");
catboost_export!(CatBoostClassifier, r#"["age", "cgpa", "passed"]"#, "passed");

#[cfg(test)]
mod tests {
    use polars::prelude::{DataFrame, IntoColumn, df};

    use super::*;
    use crate::models::xgboost::tests::{Want, assert_like, data, features};

    /// Every 7th `a` missing, and `side`: "left" in every 3rd row, else "right".
    fn extended(ds: &Dataset) -> (Dataset, Dataset) {
        let mut a: Vec<Option<f64>> = ds.to_list("a").into_iter().map(Some).collect();
        a.iter_mut().step_by(7).for_each(|v| *v = None);
        let side: Vec<&str> = (0..ds.height())
            .map(|i| if i % 3 == 0 { "left" } else { "right" })
            .collect();
        let mut nan: DataFrame = ds.dataframe().clone();
        nan.with_column(Series::new("a".into(), a).into_column())
            .unwrap();
        let mut sided: DataFrame = ds.dataframe().clone();
        sided
            .with_column(Series::new("side".into(), side).into_column())
            .unwrap();
        (
            Dataset::new(nan, ""),
            Dataset::new(sided.drop("c").unwrap(), ""),
        )
    }

    /// Against CatBoost's, from `analysis/2026-11-20/catboost/parity.py`.
    #[test]
    fn regressors_match_catboost() {
        let ds: Dataset = data();
        let (nan, sided): (Dataset, Dataset) = extended(&ds);
        let r = || {
            CatBoostRegressor::new()
                .iterations(20)
                .random_strength(0.0)
                .bootstrap_type("No")
        };
        const DOWN: [(&str, i32); 2] = [("a", -1), ("b", 1)];
        let cases: [(&str, CatBoostRegressor, &Dataset, Want); 11] = [
            (
                "monotone",
                r().learning_rate(0.3).monotone_constraints(&DOWN),
                &ds,
                (
                    0,
                    16.089760360025302,
                    [
                        11.592575147158737,
                        11.303034748722647,
                        16.66888412013731,
                        11.514577033080208,
                    ],
                ),
            ),
            (
                "monotone l2 score",
                r().learning_rate(0.3)
                    .depth(4)
                    .score_function("L2")
                    .monotone_constraints(&DOWN),
                &ds,
                (
                    0,
                    16.11265035128854,
                    [
                        12.076164092934091,
                        11.027350097529673,
                        16.487801031481904,
                        11.435233973103326,
                    ],
                ),
            ),
            (
                "monotone nan",
                r().learning_rate(0.3).monotone_constraints(&DOWN),
                &nan,
                (
                    0,
                    16.09697799932259,
                    [
                        11.666528222278352,
                        11.342538829126825,
                        16.713736851668944,
                        11.706712729789375,
                    ],
                ),
            ),
            (
                "monotone one hot",
                r().learning_rate(0.3).monotone_constraints(&DOWN),
                &sided,
                (
                    0,
                    16.097745409410464,
                    [
                        7.946090752015572,
                        11.08947059958788,
                        12.976848770884246,
                        14.606557257467548,
                    ],
                ),
            ),
            (
                "rmse",
                r().learning_rate(0.3),
                &ds,
                (
                    0,
                    16.237824742516842,
                    [
                        1.5643377630986457,
                        6.988282346103343,
                        21.434259408821895,
                        2.2793158962483577,
                    ],
                ),
            ),
            (
                "shallow",
                r().learning_rate(0.5).depth(3).l2_leaf_reg(1.0),
                &ds,
                (
                    0,
                    16.234549047380494,
                    [
                        1.129271096355465,
                        7.609426690376068,
                        21.591934786975944,
                        1.6725759475446313,
                    ],
                ),
            ),
            (
                "l2 score",
                r().learning_rate(0.3).score_function("L2"),
                &ds,
                (
                    0,
                    16.231724208891148,
                    [
                        1.6501305935134134,
                        7.043612195546302,
                        21.313333397837372,
                        2.0835460610402645,
                    ],
                ),
            ),
            (
                "auto rate",
                r(),
                &ds,
                (
                    0,
                    16.231983969972326,
                    [
                        0.8080542977157297,
                        6.737860735802009,
                        21.730517298845133,
                        2.1450519410453825,
                    ],
                ),
            ),
            (
                "nan min",
                r().learning_rate(0.3),
                &nan,
                (
                    0,
                    16.229062517656303,
                    [
                        11.811531838834316,
                        6.430475099726932,
                        21.048432653974707,
                        1.7975081922685607,
                    ],
                ),
            ),
            (
                "nan max",
                r().learning_rate(0.3).nan_mode("Max"),
                &nan,
                (
                    0,
                    16.236374836823735,
                    [
                        12.029211880574156,
                        7.056987849312501,
                        21.649711463336665,
                        2.0039093793567826,
                    ],
                ),
            ),
            (
                "one hot",
                r().learning_rate(0.3),
                &sided,
                (
                    0,
                    16.23260731744268,
                    [
                        -0.8569853958819067,
                        7.916902619214433,
                        19.039669425912223,
                        4.674728105340087,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        for (name, mut model, ds, want) in cases {
            let x: Dataset = features(ds, "y");
            model.fit(&x, "y");
            let preds: Vec<f64> = model
                .predict(&x)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            if let Err(e) = std::panic::catch_unwind(|| assert_like(name, 0, &preds, want, 1e-5)) {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Two classes, to 1e-4: CatBoost shrinks exp(score) through a logarithm that is only right
    /// to 1e-4 (with that logarithm the leaves agree to 5e-8). Few and shallow trees, because
    /// borders that part one pool of leaves score the same to the last bit, and rounding picks.
    #[test]
    fn constrained_classifiers_match_catboost() {
        let c = || {
            CatBoostClassifier::new()
                .iterations(5)
                .depth(4)
                .learning_rate(0.3)
                .random_strength(0.0)
                .bootstrap_type("No")
        };
        let cases: [(&str, CatBoostClassifier, Want); 2] = [
            (
                "monotone logloss",
                c().monotone_constraints(&[("a", 1), ("c", -1)]),
                (
                    0,
                    0.44117162759758705,
                    [
                        0.2575366849351651,
                        0.4596558827501487,
                        0.5153746459950402,
                        0.23645855030197785,
                    ],
                ),
            ),
            (
                "monotone weighted",
                c().scale_pos_weight(3.0)
                    .boost_from_average(true)
                    .monotone_constraints(&[("a", -1), ("b", 1)]),
                (
                    0,
                    0.6401543058726764,
                    [
                        0.7311251859364016,
                        0.7127045018865503,
                        0.49169916170000905,
                        0.6922390935565575,
                    ],
                ),
            ),
        ];
        let x: Dataset = features(&data(), "hit");
        for (name, mut model, want) in cases {
            model.fit(&x, "hit");
            assert_like(name, 0, &model.predict_proba(&x).to_list("1"), want, 1e-4);
        }
    }

    #[test]
    fn a_constrained_model_never_goes_the_other_way() {
        let x: Dataset = features(&data(), "y");
        // Every default: noise, the bootstrap, depth 6.
        let mut model = CatBoostRegressor::new()
            .iterations(30)
            .monotone_constraints(&[("a", -1), ("b", 1)]);
        model.fit(&x, "y");
        let line = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
            let c: Vec<f64> = vec![3.0; a.len()];
            let rows: Dataset =
                Dataset::new(polars::df!("a" => a, "b" => b, "c" => c).unwrap(), "");
            model
                .predict(&rows)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect()
        };
        for fixed in [0.0, 5.0, 11.0, 16.0] {
            assert!(
                line((0..=100).map(f64::from).collect(), vec![fixed; 101])
                    .windows(2)
                    .all(|w| w[1] <= w[0] + 1e-9)
            );
            assert!(
                line(vec![fixed * 6.0; 17], (0..17).map(f64::from).collect())
                    .windows(2)
                    .all(|w| w[1] >= w[0] - 1e-9)
            );
        }
        // The settings and the trees survive their record.
        let mut back = CatBoostRegressor::new();
        back.try_set_params(model.params()).unwrap();
        assert_eq!(back.params(), model.params());
        assert!(
            CatBoostRegressor::new()
                .params()
                .get("monotone_constraints")
                .is_none()
        );
        // Refused as in CatBoost: a category, and more than two classes; and a name that is no column.
        let sided: Dataset = features(&extended(&data()).1, "y");
        assert!(
            CatBoostRegressor::new()
                .monotone_constraints(&[("side", 1)])
                .try_fit(&sided, "y")
                .is_err()
        );
        assert!(
            CatBoostRegressor::new()
                .monotone_constraints(&[("nope", 1)])
                .try_fit(&x, "y")
                .is_err()
        );
        let error = CatBoostClassifier::new()
            .monotone_constraints(&[("a", 1)])
            .try_fit(&features(&data(), "class"), "class")
            .unwrap_err();
        assert!(
            error.to_string().contains("monotone_constraints"),
            "{error}"
        );
    }

    #[test]
    fn classifiers_match_catboost() {
        let ds: Dataset = data();
        let c = || {
            CatBoostClassifier::new()
                .iterations(20)
                .random_strength(0.0)
                .bootstrap_type("No")
        };
        let cases: [(&str, CatBoostClassifier, &str, Want); 5] = [
            (
                "logloss",
                c().learning_rate(0.3),
                "hit",
                (
                    0,
                    0.40838883122100283,
                    [
                        0.06667798624952358,
                        0.16477980170319198,
                        0.2760616644895883,
                        0.03744673412848724,
                    ],
                ),
            ),
            (
                "logloss auto",
                c(),
                "hit",
                (
                    0,
                    0.40888912479423195,
                    [
                        0.08672549206395073,
                        0.22141849671033093,
                        0.2723244918005648,
                        0.0479178160637963,
                    ],
                ),
            ),
            (
                "from average",
                c().learning_rate(0.3).boost_from_average(true),
                "hit",
                (
                    0,
                    0.40511426367525305,
                    [
                        0.048833279919030886,
                        0.15641779150537788,
                        0.2492514598447607,
                        0.034703404124250097,
                    ],
                ),
            ),
            (
                "scale_pos_weight",
                c().learning_rate(0.3).scale_pos_weight(3.0),
                "hit",
                (
                    0,
                    0.4966611244370101,
                    [
                        0.0799759195135493,
                        0.2765918883216167,
                        0.5332104688951703,
                        0.04363211858789076,
                    ],
                ),
            ),
            (
                "multiclass",
                c().learning_rate(0.3),
                "class",
                (
                    0,
                    0.3333333333333333,
                    [
                        0.9146621353470988,
                        0.043281162652601485,
                        0.042056702000299616,
                        0.871636513446626,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        for (name, mut model, target, want) in cases {
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            let proba: Dataset = model.predict_proba(&x);
            let preds: Vec<f64> = match target {
                "hit" => proba.to_list("1"),
                _ => {
                    let columns: Vec<Vec<f64>> =
                        model.classes_.iter().map(|c| proba.to_list(c)).collect();
                    (0..x.height())
                        .flat_map(|r| columns.iter().map(move |c| c[r]))
                        .collect()
                }
            };
            if let Err(e) = std::panic::catch_unwind(|| assert_like(name, 0, &preds, want, 1e-5)) {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    #[test]
    fn the_defaults_draw_from_the_seed_and_a_fit_round_trips_through_the_cache_record() {
        let ds: Dataset = data();
        let (_, sided): (Dataset, Dataset) = extended(&ds);
        let x: Dataset = features(&sided, "y");
        let fit = |seed: u64| {
            let mut model = CatBoostRegressor::new().iterations(30).random_seed(seed);
            model.fit(&x, "y");
            model
        };
        let (a, b, other): (CatBoostRegressor, CatBoostRegressor, CatBoostRegressor) =
            (fit(7), fit(7), fit(8));
        let preds = |m: &CatBoostRegressor| -> Vec<f64> {
            m.predict(&x).f64().unwrap().into_no_null_iter().collect()
        };
        assert_eq!(preds(&a), preds(&b));
        assert_ne!(preds(&a), preds(&other));
        assert!(a.score(&x, "y") > 0.9, "{}", a.score(&x, "y"));
        assert_eq!(a.learning_rate_(), 0.5);

        let mut weights: Vec<u8> = Vec::new();
        a.write_weights(&mut weights).unwrap();
        let mut loaded: CatBoostRegressor = CatBoostRegressor::new().iterations(30).random_seed(7);
        loaded.try_load(a.learned(), &weights, "y").unwrap();
        assert_eq!(preds(&loaded), preds(&a));
        assert!(
            loaded
                .try_load(a.learned(), &weights[..weights.len() - 3], "y")
                .is_err_and(|e| format!("{e:?}")
                    .starts_with(r#"Learned(Error("the weights file is cut short"#))
        );
    }

    #[test]
    fn the_mvs_cut_is_the_one_bisection_finds() {
        let mut rng: Rng = Rng::new(7);
        for (n, share) in [
            (1usize, 0.5),
            (2, 0.5),
            (10, 0.8),
            (1000, 0.8),
            (1000, 0.1),
            (5000, 0.99),
        ] {
            // Ties and zeros too: sizes from a few values.
            let size: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        (rng.next_u64() % 5) as f64
                    } else {
                        uniform(&mut rng)
                    }
                })
                .collect();
            let want: f64 = share * n as f64;
            let kept = |mu: f64| -> f64 { size.iter().map(|s| (s / mu).min(1.0)).sum() };
            let top: f64 = size.iter().cloned().fold(0.0, f64::max);
            if kept(top) >= want {
                continue;
            }
            let mu: f64 = super::mvs_cut(size.clone(), want);
            if size.iter().filter(|s| **s > 0.0).count() as f64 <= want {
                assert!(
                    size.iter().all(|s| *s == 0.0 || *s >= mu),
                    "n {n}: a row with a gradient is not kept"
                );
                continue;
            }
            assert!(
                (kept(mu) - want).abs() < 1e-9 * n as f64,
                "n {n}: kept {} want {want}",
                kept(mu)
            );
        }
    }

    /// Text beside numbers on a small table scores as CatBoost 1.2.10 does: 0.9749 is its mean
    /// error over 12 seeds (0.944 to 1.018). With one order of the rows for the splits and the
    /// leaves the mean was 1.003.
    #[test]
    fn target_statistics_score_like_catboost() {
        let mut state: u64 = 1;
        let mut draw = || {
            state = state * 48271 % 2147483647;
            state as f64 / 2147483647.0
        };
        let u: Vec<[f64; 7]> = (0..1200).map(|_| std::array::from_fn(|_| draw())).collect();
        let code = |r: &[f64; 7], c: usize| (r[c + 2] * [4.0, 6.0, 8.0, 12.0][c]) as usize;
        let text = |c: usize| {
            u.iter()
                .map(|r| format!("c{}", code(r, c)))
                .collect::<Vec<String>>()
        };
        let y = |r: &[f64; 7]| {
            let of_text: f64 = 0.4 * (code(r, 0) % 3) as f64
                + 0.3 * (code(r, 1) % 2) as f64
                + 0.25 * (code(r, 2) % 4) as f64;
            3.0 * r[0] + 2.0 * r[1] * r[1] + of_text + 3.2 * (r[6] - 0.5)
        };
        let frame: DataFrame = df!(
            "a" => u.iter().map(|r| r[0]).collect::<Vec<f64>>(),
            "b" => u.iter().map(|r| r[1]).collect::<Vec<f64>>(),
            "p" => text(0), "q" => text(1), "r" => text(2), "s" => text(3),
            "y" => u.iter().map(y).collect::<Vec<f64>>(),
        )
        .unwrap();
        let (train, test) = (
            Dataset::new(frame.slice(0, 800), ""),
            Dataset::new(frame.slice(800, 400), ""),
        );
        let truth: Series = test
            .dataframe()
            .column("y")
            .unwrap()
            .as_materialized_series()
            .clone();
        let errors: Vec<f64> = (0..6)
            .map(|seed| {
                let mut model = CatBoostRegressor::new().iterations(150).random_seed(seed);
                model.fit(&train, "y");
                crate::metrics::root_mean_squared_error(&truth, &model.predict(&test))
            })
            .collect();
        let mean: f64 = errors.iter().sum::<f64>() / 6.0;
        assert!((mean - 0.9749).abs() < 0.015, "{mean}: {errors:?}");
    }

    /// CatBoost's file: `"scale": 15` and borders at a whole number + 0.999999.
    #[test]
    fn a_target_statistic_falls_in_catboosts_bucket() {
        assert_eq!(
            [0.0, 0.0666, 0.0667, 0.5, 0.9999, 1.0].map(ctr_bucket),
            [0, 0, 1, 7, 14, 15]
        );
    }

    #[test]
    fn many_categories_become_target_statistics_split_as_sets() {
        let ds: Dataset = data();
        // `grade`: 10 categories that follow the target, so a split on their statistic wins.
        let y: Vec<f64> = ds.to_list("y");
        let grade: Vec<String> = y
            .iter()
            .map(|v| format!("g{}", (*v / 4.0) as i64 % 10))
            .collect();
        let mut frame: DataFrame = features(&ds, "y").dataframe().clone();
        frame
            .with_column(Series::new("grade".into(), grade).into_column())
            .unwrap();
        let x: Dataset = Dataset::new(frame.select(["grade", "y"]).unwrap(), "");
        let mut model = CatBoostRegressor::new()
            .iterations(50)
            .random_strength(0.0)
            .bootstrap_type("No");
        model.fit(&x, "y");
        assert_eq!(model.is_categorical_, [true]);
        assert!(
            model
                .estimators_
                .iter()
                .any(|t| t.is_categorical().contains(&1))
        );
        assert!(model.score(&x, "y") > 0.5, "{}", model.score(&x, "y"));
    }

    #[test]
    fn a_symmetric_tree_walked_level_by_level_lands_in_the_same_leaves() {
        let (nan, _): (Dataset, Dataset) = extended(&data());
        let mut model = CatBoostRegressor::new().iterations(20);
        model.fit(&nan, "y");
        let columns: Vec<Vec<f64>> = model
            .feature_names_in_
            .iter()
            .map(|f| nan.to_list(f))
            .collect();
        assert!(columns.iter().any(|c| c.iter().any(|v| v.is_nan())));
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        for tree in &model.estimators_ {
            let shape = tree.symmetric().expect("CatBoost's trees are symmetric");
            let (mut walked, mut by_levels): (Vec<u32>, Vec<u32>) =
                (vec![0; nan.height()], vec![0; nan.height()]);
            tree.walk(&refs, 0, &mut walked);
            tree.walk_symmetric(&shape, &refs, 0, &mut by_levels);
            assert_eq!(walked, by_levels);
        }
        // Through bytes (`tree::Quantized`), as `predict` reads them: the same sums.
        let trees: &[Tree] = &model.estimators_;
        let shapes: Vec<_> = trees.iter().map(Tree::symmetric).collect();
        assert!(crate::models::tree::Quantized::new(trees, &shapes, refs.len()).is_some());
        let sums: Vec<f64> =
            crate::models::tree::sum_leaves_on(trees, &refs, nan.height(), 1, |_, v, out| {
                out[0] += v[0]
            });
        let mut want: Vec<f64> = vec![0.0; nan.height()];
        for tree in trees {
            let mut leaves: Vec<u32> = vec![0; nan.height()];
            tree.walk(&refs, 0, &mut leaves);
            want.iter_mut()
                .zip(&leaves)
                .for_each(|(w, leaf)| *w += tree.value()[*leaf as usize]);
        }
        assert_eq!(sums, want);
    }

    #[test]
    #[should_panic(expected = "loss_function")]
    fn an_unknown_loss_panics_at_the_setter() {
        let _ = CatBoostRegressor::new().loss_function("MAE");
    }
}
