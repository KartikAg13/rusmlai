//! Learning to rank, for `XGBRanker` and `LGBMRanker`: LambdaMART's gradients over the rows of
//! each query, operation for operation as the two libraries compute them (XGBoost's
//! `lambdarank_obj`, LightGBM's `rank_objective`), and NDCG.
//!
//! The trees are the engine's own. Only the gradients know the queries: each pair of rows of one
//! query with different labels pushes its better row up and its worse one down, by how much
//! NDCG would change if the two swapped places.

use polars::prelude::Series;
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;

use crate::{
    dataset::Dataset,
    models::{ModelError, rule},
};

/// How a library makes the gradients of a query.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RankRule {
    /// XGBoost's arithmetic (scores and the sigmoid in float32), or LightGBM's.
    pub xgboost: bool,
    /// A pair holds one of the `top` best-scored rows, and the ideal DCG counts as many.
    pub top: usize,
    /// A label counts as 2^label − 1, or as itself.
    pub exp_gain: bool,
    /// Whether every pair counts 1 instead of the change in NDCG (`"rank:pairwise"`).
    pub pairwise: bool,
    /// Divide a query's gradients by their size.
    pub norm: bool,
    /// Divide a pair's by the distance of its scores.
    pub by_distance: bool,
    /// LightGBM's `sigmoid`.
    pub sigmoid: f64,
    /// The rows of a query that the loss on an eval set looks at.
    pub eval_at: usize,
}

/// The rows of each query with their labels, for a [`Loss::Rank`](super::boosting::Loss).
pub(crate) struct Ranking<'a> {
    y: &'a [f64],
    /// The training queries, then those of the eval set: a query in both is two.
    queries: Vec<Vec<u32>>,
    train: usize,
    rule: RankRule,
    /// 1 / log2(place + 2) of each place.
    discount: Vec<f64>,
}

/// The rows of each distinct value of the column `query`, among `rows`.
pub(crate) fn queries_of(
    dataset: &Dataset,
    query: &str,
    rows: std::ops::Range<usize>,
) -> Result<Vec<Vec<u32>>, ModelError> {
    rule(
        !query.is_empty(),
        "qid",
        "\"\"",
        "the column that names each row's query: XGBRanker::new(\"query\")",
    )?;
    let missing: usize = dataset.try_column_info(query)?.missing_count;
    rule(
        missing == 0,
        "qid",
        format!("'{query}' with {missing} missing values"),
        "a column with a query in every row",
    )?;
    let (names, codes): (Vec<String>, Series) = crate::models::label_codes(dataset, query)?;
    let mut queries: Vec<Vec<u32>> = vec![Vec::new(); names.len()];
    for (row, code) in codes
        .f64()?
        .into_no_null_iter()
        .enumerate()
        .skip(rows.start)
        .take(rows.len())
    {
        queries[code as usize].push(row as u32);
    }
    queries.retain(|rows| !rows.is_empty());
    Ok(queries)
}

/// The places of `scores` from the highest score down; equal scores keep their order.
fn best_first(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    order
}

impl<'a> Ranking<'a> {
    /// The queries of `dataset`, whose last `eval_rows` rows are an eval set's, with labels `y`.
    pub(crate) fn new(
        dataset: &Dataset,
        query: &str,
        y: &'a [f64],
        eval_rows: usize,
        mut rule_: RankRule,
    ) -> Result<Self, ModelError> {
        let split: usize = dataset.height() - eval_rows;
        let mut queries: Vec<Vec<u32>> = queries_of(dataset, query, 0..split)?;
        let train: usize = queries.len();
        queries.extend(queries_of(dataset, query, split..dataset.height())?);
        // 2^31 is past LightGBM's table of gains (and its int), 2^32 past XGBoost's.
        let most: f64 = if rule_.xgboost { 31.0 } else { 30.0 };
        let odd = |v: &f64| v.fract() != 0.0 || *v > most;
        // Pairs that all count 1 need no gain, so any label goes; the loss then takes it as it is.
        if rule_.pairwise && y.iter().any(odd) {
            rule_.exp_gain = false;
        }
        if let Some(bad) = y.iter().find(|v| **v < 0.0 || (rule_.exp_gain && odd(v))) {
            let expected: &str = match (rule_.exp_gain, rule_.xgboost) {
                (true, true) => {
                    "how well the row fits its query, a whole number from 0 to 31 (or ndcg_exp_gain(false))"
                }
                (true, false) => "how well the row fits its query, a whole number from 0 to 30",
                (false, _) => "how well the row fits its query, 0 or more",
            };
            return Err(ModelError::InvalidSetting {
                setting: "target",
                value: bad.to_string(),
                expected,
            });
        }
        let longest: usize = queries.iter().map(Vec::len).max().unwrap_or(0);
        let discount: Vec<f64> = (0..longest)
            .map(|i| 1.0 / (i as f64 + 2.0).log2())
            .collect();
        Ok(Self {
            y,
            queries,
            train,
            rule: rule_,
            discount,
        })
    }

    fn gain(&self, label: f64) -> f64 {
        if self.rule.exp_gain {
            label.exp2() - 1.0
        } else {
            label
        }
    }

    /// The DCG of the `top` first rows of `order`, whose labels are `y`.
    fn dcg(&self, y: &[f64], order: &[usize], top: usize) -> f64 {
        order
            .iter()
            .take(top)
            .zip(&self.discount)
            .map(|(i, discount)| discount * self.gain(y[*i]))
            .sum()
    }

    /// Fills the gradient and hessian of every row. With `measure`, the loss of the training
    /// queries and of the eval set's: 1 − NDCG, whose mean over the queries is a row's share of
    /// what this returns.
    pub(crate) fn gradients(
        &self,
        scores: &[f64],
        g: &mut [f32],
        h: &mut [f32],
        measure: bool,
    ) -> (f64, f64) {
        let each: Vec<(Vec<[f32; 2]>, f64)> = THREAD_POOL.install(|| {
            self.queries
                .par_iter()
                .map(|rows| {
                    let y: Vec<f64> = rows.iter().map(|r| self.y[*r as usize]).collect();
                    let s: Vec<f64> = (rows.iter().map(|r| scores[*r as usize]))
                        .map(|s| {
                            if self.rule.xgboost {
                                f64::from(s as f32)
                            } else {
                                s
                            }
                        })
                        .collect();
                    let order: Vec<usize> = best_first(&s);
                    (
                        self.pairs(&y, &s, &order),
                        if measure {
                            1.0 - self.ndcg(&y, &order)
                        } else {
                            0.0
                        },
                    )
                })
                .collect()
        });
        let mut sums: [(f64, usize, usize); 2] = [(0.0, 0, 0); 2];
        for (q, (rows, (values, loss))) in self.queries.iter().zip(each).enumerate() {
            let side: &mut (f64, usize, usize) = &mut sums[usize::from(q >= self.train)];
            *side = (side.0 + loss, side.1 + 1, side.2 + rows.len());
            for (row, [gradient, hessian]) in rows.iter().zip(values) {
                (g[*row as usize], h[*row as usize]) = (gradient, hessian);
            }
        }
        let [train, held] = sums.map(|(loss, queries, rows)| {
            if queries > 0 {
                loss / queries as f64 * rows as f64
            } else {
                0.0
            }
        });
        (train, held)
    }

    /// NDCG as the libraries' metric has it: 1 for a query whose labels are all 0.
    fn ndcg(&self, y: &[f64], order: &[usize]) -> f64 {
        let ideal: f64 = self.dcg(y, &best_first(y), self.rule.eval_at);
        if ideal > 0.0 {
            self.dcg(y, order, self.rule.eval_at) / ideal
        } else {
            1.0
        }
    }

    /// The gradient and hessian of each row of one query.
    fn pairs(&self, y: &[f64], s: &[f64], order: &[usize]) -> Vec<[f32; 2]> {
        let rule: RankRule = self.rule;
        let mut out: Vec<[f32; 2]> = vec![[0.0; 2]; y.len()];
        let ideal: f64 = self.dcg(y, &best_first(y), rule.top);
        let inverse: f64 = if ideal > 0.0 { 1.0 / ideal } else { 0.0 };
        let spread: bool = rule.by_distance && s[order[0]] != s[order[order.len() - 1]];
        let mut size: f64 = 0.0;
        for i in 0..order.len().min(rule.top) {
            for j in i + 1..order.len() {
                if y[order[i]] == y[order[j]] {
                    continue;
                }
                // The places of the better row and of the worse one.
                let (high, low): (usize, usize) = if y[order[i]] > y[order[j]] {
                    (i, j)
                } else {
                    (j, i)
                };
                let (better, worse): (usize, usize) = (order[high], order[low]);
                let (gain_high, gain_low): (f64, f64) = (self.gain(y[better]), self.gain(y[worse]));
                let (at_high, at_low): (f64, f64) = (self.discount[high], self.discount[low]);
                let (gradient, hessian): (f64, f64) = if rule.xgboost {
                    let apart: f32 = s[better] as f32 - s[worse] as f32;
                    let mut delta: f64 = match rule.pairwise {
                        true => 1.0,
                        false => (((gain_high * at_high + gain_low * at_low)
                            - (gain_low * at_high + gain_high * at_low))
                            * inverse)
                            .abs(),
                    };
                    if spread {
                        delta /= f64::from(apart.abs()) + 0.01;
                    }
                    let p: f64 = f64::from(1.0 / ((-apart).min(88.7).exp() + 1.0 + 1e-16));
                    ((p - 1.0) * delta, (p * (1.0 - p)).max(1e-16) * delta * 2.0)
                } else {
                    let apart: f64 = s[better] - s[worse];
                    let mut delta: f64 =
                        (gain_high - gain_low) * (at_high - at_low).abs() * inverse;
                    if spread {
                        delta /= f64::from(0.01_f32) + apart.abs();
                    }
                    let p: f64 = light_sigmoid(apart, rule.sigmoid);
                    (
                        p * (-rule.sigmoid * delta),
                        p * (1.0 - p) * (rule.sigmoid * rule.sigmoid * delta),
                    )
                };
                let (small_g, small_h): (f32, f32) = (gradient as f32, hessian as f32);
                out[better] = [out[better][0] + small_g, out[better][1] + small_h];
                out[worse] = [out[worse][0] - small_g, out[worse][1] + small_h];
                size -= 2.0
                    * if rule.xgboost {
                        f64::from(small_g)
                    } else {
                        gradient
                    };
            }
        }
        if rule.norm && size > 0.0 {
            let by: f64 = (1.0 + size).log2() / size;
            for value in out.iter_mut().flatten() {
                *value = if rule.xgboost {
                    *value * by as f32
                } else {
                    (f64::from(*value) * by) as f32
                };
            }
        }
        out
    }
}

/// LightGBM's sigmoid 1 / (1 + exp(x·σ)): it reads a table of 2^20 steps over ±25 / σ, whose
/// steps its gradients show, so the same step is computed here.
fn light_sigmoid(x: f64, sigmoid: f64) -> f64 {
    const STEPS: f64 = 1_048_576.0;
    let low: f64 = -50.0 / sigmoid / 2.0;
    let factor: f64 = STEPS / (-low - low);
    let step: f64 = if x <= low {
        0.0
    } else if x >= -low {
        STEPS - 1.0
    } else {
        ((x - low) * factor).floor()
    };
    1.0 / (1.0 + ((step / factor + low) * sigmoid).exp())
}

/// scikit-learn's `ndcg_score` of one query: a label counts as itself, rows of equal scores share
/// their places, and a query of zeros scores 0.
pub(crate) fn ndcg_of(y: &[f64], s: &[f64], k: usize) -> f64 {
    let discount = |i: usize| {
        if i < k {
            1.0 / (i as f64 + 2.0).log2()
        } else {
            0.0
        }
    };
    let ideal: f64 = best_first(y)
        .into_iter()
        .enumerate()
        .map(|(i, row)| discount(i) * y[row])
        .sum();
    if ideal == 0.0 {
        return 0.0;
    }
    let order: Vec<usize> = best_first(s);
    let mut at: usize = 0;
    let gain: f64 = (order.chunk_by(|a, b| s[*a] == s[*b]))
        .map(|tied| {
            let places: f64 = (at..at + tied.len()).map(discount).sum();
            at += tied.len();
            tied.iter().map(|row| y[*row]).sum::<f64>() / tied.len() as f64 * places
        })
        .sum();
    gain / ideal
}

#[cfg(test)]
mod tests {
    use polars::{df, prelude::NamedFrom};

    use super::*;
    use crate::{
        dataset::split::take,
        metrics::{ndcg_score, try_ndcg_score},
        models::{
            BaggingRegressor, GridSearchCV, GroupKFold, KFold, LGBMRanker, Model, Regressor, Ridge,
            StackingRegressor, XGBRanker, XGBRegressor, cross_val_predict, cross_val_score,
            permutation_importance, try_cross_val_score,
        },
        pipeline::Pipeline,
        preprocess::{ColumnTransformer, StandardScaler},
        steps,
    };

    /// `table()` of analysis/2026-12-23/ranking/parity.py: 240 rows in 35 queries of 1 to 13 rows,
    /// one of equal labels, one of zeros. Every number of these tests comes from that script.
    pub(crate) fn queries() -> Dataset {
        let i: Vec<i64> = (0..240).collect();
        let of = |by: i64, m: i64| -> Vec<f64> { i.iter().map(|i| (i * by % m) as f64).collect() };
        let (a, b, c): (Vec<f64>, Vec<f64>, Vec<f64>) = (of(7, 11), of(5, 13), of(3, 17));
        let query: Vec<i64> = (0..240)
            .flat_map(|q| std::iter::repeat_n(q, 1 + (q * 5 % 13) as usize))
            .take(240)
            .collect();
        let y: Vec<i64> = (0..240)
            .map(|r| match query[r] {
                3 => 2,
                5 => 0,
                _ => (a[r] as i64 + b[r] as i64 + (r * r % 7) as i64) / 6,
            })
            .collect();
        Dataset::new(
            df!("a" => a, "query" => query, "b" => b, "c" => c, "y" => y).unwrap(),
            "",
        )
    }

    fn scores(model: &impl Regressor, ds: &Dataset) -> Vec<f64> {
        model
            .predict(ds)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect()
    }

    /// The first predictions, the sum of their sizes and the NDCG.
    fn check(name: &str, mut model: impl Regressor, first: [f64; 6], size: f64, ndcg: f64) {
        let ds: Dataset = queries();
        model.try_train(&ds, "y").unwrap();
        let s: Vec<f64> = scores(&model, &ds);
        let sum: f64 = s.iter().map(|s| s.abs()).sum();
        let gap: f64 = s
            .iter()
            .zip(first)
            .map(|(s, want)| (s - want).abs())
            .fold(0.0, f64::max);
        assert!(
            gap < 1e-6 && (sum - size).abs() < 1e-4,
            "{name}: {:?} sum {sum}, not {first:?} sum {size}",
            &s[..6]
        );
        assert!(
            (model.score(&ds, "y") - ndcg).abs() < 1e-9,
            "{name}: {}",
            model.score(&ds, "y")
        );
    }

    #[test]
    fn xgb_ranker_matches_xgboost() {
        let model = || {
            XGBRanker::new("query")
                .max_depth(3)
                .min_child_weight(0.1)
                .n_estimators(10)
        };
        check(
            "1 round",
            model().n_estimators(1),
            [
                -0.225217894,
                -0.225217894,
                0.014011612,
                0.07286419,
                0.229343921,
                0.014011612,
            ],
            37.932891846,
            0.943889320694,
        );
        check(
            "20 rounds",
            model().n_estimators(20),
            [
                -1.92423141,
                -0.260155201,
                0.004100143,
                0.14359878,
                -0.249739394,
                0.905765831,
            ],
            272.779541016,
            0.965191978464,
        );
        check(
            "pairwise",
            model().n_estimators(20).objective("rank:pairwise"),
            [
                -2.771627903,
                0.777587116,
                0.385809839,
                0.226931125,
                0.356168061,
                1.378849506,
            ],
            245.188171387,
            0.967741935484,
        );
        check(
            "top 3",
            model().lambdarank_num_pair_per_sample(3),
            [
                -1.15084219,
                -0.949730217,
                -0.169579595,
                0.035336196,
                -0.239866763,
                0.657908916,
            ],
            211.015777588,
            0.963021640015,
        );
        check(
            "linear gain",
            model().ndcg_exp_gain(false),
            [
                -1.076289058,
                -0.384519249,
                0.066427827,
                0.060661159,
                0.149122939,
                0.492952168,
            ],
            174.179458618,
            0.963647259310,
        );
        check(
            "no norms",
            model()
                .lambdarank_normalization(false)
                .lambdarank_score_normalization(false),
            [
                -1.480373502,
                -1.019564986,
                0.428450167,
                0.413019061,
                1.009073734,
                0.342853725,
            ],
            265.962921143,
            0.950839532457,
        );
    }

    #[test]
    fn lgbm_ranker_matches_lightgbm() {
        let model = || LGBMRanker::new("query").num_leaves(6).n_estimators(10);
        check(
            "1 round",
            model().n_estimators(1),
            [
                -0.172553367,
                -0.018229758,
                0.014819012,
                -0.018229758,
                0.114590677,
                0.014819012,
            ],
            27.651503498,
            0.940319011278,
        );
        check(
            "20 rounds",
            model().n_estimators(20),
            [
                -1.946589487,
                -0.344937941,
                -0.173332689,
                -0.481972368,
                -0.416932641,
                0.180623528,
            ],
            234.567184036,
            0.964430238563,
        );
        check(
            "level 3",
            model().lambdarank_truncation_level(3),
            [
                -1.342121777,
                -0.628580431,
                0.091626651,
                0.101865551,
                -0.510023796,
                -0.232739342,
            ],
            173.595541016,
            0.957754857640,
        );
        check(
            "no norm",
            model().lambdarank_norm(false),
            [
                -1.273219737,
                -0.816738594,
                -0.577870506,
                0.039768482,
                -0.550460134,
                -0.577870506,
            ],
            209.333061421,
            0.942731973760,
        );
        check(
            "sigmoid 2",
            model().sigmoid(2.0),
            [
                -0.576139314,
                -0.145438223,
                -0.109131917,
                -0.071927392,
                0.021596021,
                0.082590438,
            ],
            75.936182068,
            0.962332708774,
        );
    }

    /// An eval set of whole queries: the libraries' NDCG after each round, and the round they keep.
    #[test]
    fn an_eval_set_stops_the_rounds_where_the_libraries_stop() {
        let ds: Dataset = queries();
        let from: usize = ds.to_list("query").iter().position(|q| *q >= 29.0).unwrap();
        let (train, eval): (Dataset, Dataset) = (ds.iloc(0..from), ds.iloc(from..240));
        let curve = |scores: &[f64], want: &[f64]| {
            assert_eq!(scores.len(), want.len() + 1);
            scores[1..]
                .iter()
                .zip(want)
                .for_each(|(s, w)| assert!((s + 1.0 - w).abs() < 1e-7, "{s} + 1, not {w}"));
        };
        let mut model = XGBRanker::new("query")
            .max_depth(3)
            .min_child_weight(0.1)
            .n_estimators(60)
            .early_stopping_rounds(5);
        model.fit_eval_set(&train, "y", &eval);
        curve(
            &model.validation_score_,
            &[
                0.9291273720684893,
                0.9610099999981787,
                0.9634369153674928,
                0.9255868239969846,
                0.9220584248362224,
                0.9134089737095453,
                0.9134012892602691,
                0.9134012892602691,
            ],
        );
        assert_eq!(model.n_iter_, 3);
        let mut model = LGBMRanker::new("query")
            .num_leaves(6)
            .n_estimators(60)
            .early_stopping_rounds(5);
        model.fit_eval_set(&train, "y", &eval);
        curve(
            &model.validation_score_,
            &[
                0.9108674610371295,
                0.9079178319358504,
                0.9609319230468912,
                0.9363108188196899,
                0.9126360550214437,
                0.9563351171601902,
                0.9531686635364233,
                0.898057713075628,
            ],
        );
        assert_eq!(model.n_iter_, 3);
    }

    #[test]
    fn ndcg_score_is_the_mean_of_scikit_learns() {
        let ds: Dataset = queries();
        let of = |name: &str| ds.column(name).unwrap().as_materialized_series().clone();
        let tied: Series = Series::new(
            "s".into(),
            ds.to_list("a")
                .iter()
                .map(|a| (a / 3.0).floor())
                .collect::<Vec<f64>>(),
        );
        assert!(
            (ndcg_score(&of("y"), &tied, &of("query"), None) - 0.9388196128452345).abs() < 1e-12
        );
        assert!(
            (ndcg_score(&of("y"), &tied, &of("query"), Some(3)) - 0.8963245740143787).abs() < 1e-12
        );
        let alone: Series = Series::new("q".into(), (0..240).collect::<Vec<i64>>());
        assert!(
            try_ndcg_score(&of("y"), &tied, &alone, None)
                .unwrap_err()
                .to_string()
                .contains("two rows")
        );
        assert!(try_ndcg_score(&of("y"), &tied, &of("query"), Some(0)).is_err());
    }

    /// The rows of a query can lie anywhere, and a query can have any name. (Rows whose scores
    /// tie, all of them in the first round, keep their order, as in the libraries: `"rank:ndcg"`
    /// gets its queries dealt out row by row, `"rank:pairwise"`, which counts every pair alike,
    /// any order.)
    #[test]
    fn where_the_rows_lie_and_the_names_of_the_queries_change_nothing() {
        let ds: Dataset = queries();
        let query: Vec<f64> = ds.to_list("query");
        let mut dealt: Vec<polars::prelude::IdxSize> = (0..240).collect();
        dealt.sort_by_key(|row| {
            query[..*row as usize]
                .iter()
                .filter(|q| **q == query[*row as usize])
                .count()
        });
        let shuffled: Vec<polars::prelude::IdxSize> = (0..240).map(|i| i * 77 % 240).collect();
        for (objective, order) in [("rank:ndcg", dealt), ("rank:pairwise", shuffled)] {
            let mixed: Dataset = take(&ds, order.clone()).unwrap();
            let names: Vec<String> = mixed
                .to_list("query")
                .iter()
                .map(|q| format!("q{q}"))
                .collect();
            let mut frame = mixed.dataframe().clone();
            frame
                .with_column(Series::new("query".into(), names).into())
                .unwrap();
            let mixed: Dataset = Dataset::new(frame, "");
            let model = || {
                XGBRanker::new("query")
                    .n_estimators(5)
                    .max_depth(3)
                    .objective(objective)
            };
            let (mut one, mut two) = (model(), model());
            one.try_train(&ds, "y").unwrap();
            two.try_train(&mixed, "y").unwrap();
            let (one, two): (Vec<f64>, Vec<f64>) = (scores(&one, &ds), scores(&two, &mixed));
            assert!(
                order
                    .iter()
                    .zip(two)
                    .all(|(row, s)| (one[*row as usize] - s).abs() < 1e-6)
            );
        }
    }

    /// The query column reaches the model through a pipeline, folds and a search, is no feature,
    /// and no fold cuts a query.
    #[test]
    fn a_ranker_keeps_its_queries_whole_everywhere() {
        let ds: Dataset = queries();
        let prep = || ColumnTransformer::new().add("all", &[], steps![StandardScaler::new()]);
        let ranker = || {
            XGBRanker::new("query")
                .n_estimators(5)
                .max_depth(3)
                .min_child_weight(0.1)
        };
        let mut pipe = Pipeline::new(prep(), ranker());
        pipe.fit(&ds, "y");
        assert_eq!(pipe.model.feature_names_in_, ["all__a", "all__b", "all__c"]);
        let mut plain = ranker();
        plain.fit(&ds, "y");
        assert_eq!(plain.feature_names_in_, ["a", "b", "c"]);
        assert!((pipe.score(&ds, "y") - plain.score(&ds, "y")).abs() < 1e-12);
        // `predict` needs no query.
        assert_eq!(scores(&pipe, &ds.drop(&["query", "y"])).len(), 240);

        let by_query: Vec<f64> = cross_val_score(
            &ranker(),
            &ds,
            "y",
            GroupKFold::new("query").n_splits(4),
            "ndcg",
        );
        assert_eq!(cross_val_score(&ranker(), &ds, "y", 4, ""), by_query);
        assert_eq!(
            cross_val_score(&Pipeline::new(prep(), ranker()), &ds, "y", 4, "ndcg").len(),
            4
        );
        assert_eq!(
            cross_val_predict(&ranker(), &ds, "y", 4, "predict").height(),
            240
        );
        assert_ne!(cross_val_score(&ranker(), &ds, "y", 4, "ndcg@2"), by_query);
        let cut: String = try_cross_val_score(&ranker(), &ds, "y", KFold::new(), "")
            .unwrap_err()
            .to_string();
        assert!(cut.contains("whole queries"), "{cut}");
        assert!(
            try_cross_val_score(&ranker(), &ds, "y", 4, "r2")
                .unwrap_err()
                .to_string()
                .contains("ndcg@10")
        );
        assert!(try_cross_val_score(&XGBRegressor::new(), &ds, "y", 4, "ndcg").is_err());

        // The rounds share one training per fold; the scores are those of fits alone.
        let mut search = GridSearchCV::new(Pipeline::new(prep(), ranker()))
            .param_grid("n_estimators", [2, 5])
            .cv(4);
        search.fit(&ds, "y");
        let means: Vec<f64> = search.cv_results_.to_list("mean_test_score");
        let alone: Vec<f64> = cross_val_score(&Pipeline::new(prep(), ranker()), &ds, "y", 4, "");
        assert!((means[1] - alone.iter().sum::<f64>() / 4.0).abs() < 1e-12);
        assert!(search.score(&ds, "y") > 0.9);
        assert_eq!(
            permutation_importance(&plain, &ds, "y", "", 2, 0, 1.0).height(),
            3
        );
    }

    #[test]
    fn what_would_cut_a_query_or_is_no_label_is_refused() {
        let ds: Dataset = queries();
        let said = |error: ModelError, reason: &str| {
            assert!(error.to_string().contains(reason), "{error}")
        };
        said(
            BaggingRegressor::new(XGBRanker::new("query"))
                .try_fit(&ds, "y")
                .unwrap_err(),
            "single rows",
        );
        said(
            StackingRegressor::new()
                .add("a", Ridge::new())
                .add("r", LGBMRanker::new("query"))
                .try_fit(&ds, "y")
                .unwrap_err(),
            "the ranker 'r'",
        );
        said(
            XGBRanker::default().try_fit(&ds, "y").unwrap_err(),
            "XGBRanker::new",
        );
        said(
            XGBRanker::new("nope").try_fit(&ds, "y").unwrap_err(),
            "nope",
        );
        said(
            XGBRanker::new("y").try_fit(&ds, "y").unwrap_err(),
            "another column than the target",
        );
        said(
            XGBRanker::new("query")
                .try_train_weighted(&ds, "y", &[1.0; 240])
                .unwrap()
                .unwrap_err(),
            "whole queries",
        );
        let labels = |y: [f64; 4]| {
            Dataset::new(
                df!("q" => [1, 1, 2, 2], "x" => [1.0, 2.0, 3.0, 4.0], "y" => y).unwrap(),
                "",
            )
        };
        said(
            LGBMRanker::new("q")
                .try_fit(&labels([0.0, 31.0, 0.0, 1.0]), "y")
                .unwrap_err(),
            "0 to 30",
        );
        said(
            XGBRanker::new("q")
                .try_fit(&labels([0.0, -1.0, 0.0, 1.0]), "y")
                .unwrap_err(),
            "0 to 31",
        );
        // XGBoost's `"rank:pairwise"` reads only which label is greater.
        let pairs = |y: [f64; 4]| {
            let mut model = XGBRanker::new("q")
                .objective("rank:pairwise")
                .n_estimators(3)
                .min_child_weight(0.0);
            model.fit(&labels(y), "y");
            assert!(
                model.train_score_.iter().all(|s| s.is_finite()),
                "{:?}",
                model.train_score_
            );
            scores(&model, &labels(y))
        };
        assert_eq!(pairs([0.0, 1.0, 0.0, 1.0]), pairs([0.5, 2000.0, 0.5, 1.5]));
        let hole: Dataset = Dataset::new(df!("q" => [Some(1), None, Some(2), Some(2)], "x" => [1.0, 2.0, 3.0, 4.0], "y" => [0, 1, 0, 1]).unwrap(), "");
        said(
            XGBRanker::new("q").try_fit(&hole, "y").unwrap_err(),
            "missing values",
        );
        // Queries of one row, or of equal labels, teach nothing and break nothing.
        let alone: Dataset = Dataset::new(
            df!("q" => [1, 2, 3, 3], "x" => [1.0, 2.0, 3.0, 4.0], "y" => [0, 1, 2, 2]).unwrap(),
            "",
        );
        let mut model = LGBMRanker::new("q").min_child_samples(1);
        model.fit(&alone, "y");
        assert_eq!(scores(&model, &alone), [0.0; 4]);
    }

    /// A saved ranker is the ranker: its settings hold the query. (The cache: tests/journal.rs.)
    #[test]
    fn a_ranker_is_saved_whole() {
        let ds: Dataset = queries();
        let mut model = LGBMRanker::new("query")
            .n_estimators(3)
            .lambdarank_truncation_level(5);
        model.fit(&ds, "y");
        let path = std::env::temp_dir().join(format!("rusmlai-ranker-{}", std::process::id()));
        model.save(&path);
        let back: LGBMRanker = LGBMRanker::load(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            (scores(&back, &ds), back.params()),
            (scores(&model, &ds), model.params())
        );
        assert_eq!(back.score(&ds, "y"), model.score(&ds, "y"));
    }
}
