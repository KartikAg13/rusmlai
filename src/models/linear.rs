//! [`LinearRegression`], [`Ridge`], [`Lasso`] and [`ElasticNet`]: scikit-learn's four linear
//! regressors, each a type with scikit-learn's settings and defaults, over one solve; [`RidgeCV`]
//! and [`RidgeClassifier`] on the same solve.
//!
//! One pass computes XᵀX and Xᵀy of the centered data, read in chunks of rows. Every solve then
//! works on that small p × p matrix:
//!
//! - no L1 part and no sign limit: the eigendecomposition of XᵀX + alpha·I (Ridge's alpha). It also gives
//!   scikit-learn's answer when the features are collinear: one-hot columns of every category
//!   add up to 1, so with an intercept XᵀX is singular, and the solve returns the minimum-norm
//!   coefficients, as scikit-learn's `lstsq` does.
//! - an L1 part ([`Lasso`], [`ElasticNet`]) or `positive`: coordinate descent on XᵀX ("covariance
//!   updates"), the same steps and the same stopping rule (duality gap) as scikit-learn's
//!   `enet_coordinate_descent_gram`. Each step costs O(p), not O(rows).

use faer::{
    Accum, Mat, MatRef, Par, Side,
    linalg::matmul::{
        matmul,
        triangular::{self, BlockStructure},
    },
};
use indexmap::IndexMap;
use polars::prelude::{Column, DataFrame, DataType, IdxCa, IdxSize, NamedFrom, Series};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::{
    dataset::{Dataset, split::Rng},
    error::{OrFatal, warn},
    metadata::models::CachedRun,
    models::{
        ClassWeight, Classifier, Each, Model, ModelError, Regressor, at_least_zero, bad_learned,
        class_labels,
        design::{DesignMatrix, col, scores},
        label_target, rule,
        shap::{Explanation, of_lines},
    },
};

/// The directions of the eigendecomposition of a Gram matrix `g` (eigenvectors `u`,
/// eigenvalues `s`) that are more than rounding. Forming XᵀX rounds its entry (i, j) by about
/// the number of rows times f64's epsilon times √(G_ii · G_jj), so a direction's noise is that
/// share of uᵀ·diag(G)·u, the scale of the features it mixes: not of the largest eigenvalue, or
/// a 0/1 flag beside an income in dollars (eigenvalues 7.5e-11 apart, 630,000 rows) is lost. The
/// eigensolver's own error, a few ε of the largest, is the floor. `tol` drops more: a singular
/// value of X at most `tol` times the largest, which is scikit-learn's `lstsq(X, y, cond=tol)`
/// (an eigenvalue is a singular value squared).
// ponytail: the solve works on XᵀX, which squares the condition number. Features that are
// nearly collinear (condition above about 1e5 at 630,000 rows) lose those directions, and a
// `tol` below about √(rows · ε), 1e-7 at a few rows, can't keep what lstsq keeps; a QR of X
// itself (faer) keeps them, add it when a dataset needs it.
pub(crate) fn kept(
    g: &Mat<f64>,
    u: MatRef<'_, f64>,
    s: &[f64],
    rows: usize,
    tol: f64,
) -> Vec<usize> {
    let p: usize = s.len();
    let largest: f64 = s.iter().fold(0.0, |a, b| a.max(b.abs()));
    let floor: f64 = largest * (4 * p) as f64 * f64::EPSILON;
    let noise: f64 = rows.max(1) as f64 * f64::EPSILON;
    (0..p)
        .filter(|&k| {
            let scale: f64 = (0..p)
                .map(|i| u[(i, k)] * u[(i, k)] * g[(i, i)].abs())
                .sum();
            s[k] > (noise * scale).max(floor).max(tol * tol * largest)
        })
        .collect()
}

/// What one solve gives, besides the intercept.
#[derive(Debug, Default)]
pub(crate) struct Solved {
    pub coef: Vec<f64>,
    n_iter: Option<usize>,
    dual_gap: Option<f64>,
    rank: Option<usize>,
    singular: Option<Vec<f64>>,
    losses: Option<Vec<f64>>,
}

/// The minimum-norm solution w of (G + l2·I) w = v, without the directions [`kept`] drops.
/// With `l2 = 0` it also gives the rank and the singular values of the centered X, like
/// scikit-learn's `rank_` and `singular_`. `LogisticRegression` solves its Newton steps with
/// it too.
pub(crate) fn solve(
    g: Mat<f64>,
    v: &Mat<f64>,
    l2: f64,
    rows: usize,
    tol: f64,
) -> Result<Solved, ModelError> {
    solve_with(g, v, l2, rows, tol, l2 > 0.0)
}

/// [`solve`], with `scaled` to solve the unit-diagonal form D⁻¹(G + l2·I)D⁻¹ (D the square
/// roots of its diagonal): a feature of 1e-1 beside one of 1e9 keeps its direction, where
/// the eigensolver's error, ε times the largest eigenvalue, would drop it. The rank and the
/// singular values are those of G itself, so only a penalised or Newton solve takes it.
pub(crate) fn solve_with(
    mut g: Mat<f64>,
    v: &Mat<f64>,
    l2: f64,
    rows: usize,
    tol: f64,
    scaled: bool,
) -> Result<Solved, ModelError> {
    let p: usize = g.nrows();
    for i in 0..p {
        g[(i, i)] += l2;
    }
    let d: Vec<f64> = (0..p)
        .map(|i| {
            if scaled && g[(i, i)] > 0.0 && g[(i, i)].is_finite() {
                g[(i, i)].sqrt()
            } else {
                1.0
            }
        })
        .collect();
    if scaled {
        g = Mat::from_fn(p, p, |i, j| g[(i, j)] / (d[i] * d[j]));
    }
    let v: &Mat<f64> = &Mat::from_fn(p, 1, |i, _| v[(i, 0)] / d[i]);
    let eigen = g
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| ModelError::Solve)?;
    let (u, s) = (eigen.U(), eigen.S().column_vector());
    let mut coef: Vec<f64> = vec![0.0; p];
    let kept: Vec<usize> = kept(
        &g,
        u,
        &(0..p).map(|k| s[k]).collect::<Vec<f64>>(),
        rows,
        tol,
    );
    for &k in &kept {
        let projection: f64 = (0..p).map(|i| u[(i, k)] * v[(i, 0)]).sum::<f64>() / s[k];
        for (i, wi) in coef.iter_mut().enumerate() {
            *wi += projection * u[(i, k)];
        }
    }
    coef.iter_mut().zip(&d).for_each(|(w, d)| *w /= d);
    let plain: bool = l2 == 0.0 && !scaled;
    Ok(Solved {
        coef,
        rank: plain.then_some(kept.len()),
        // scikit-learn's lstsq gives min(rows, features) of them; a direction the rank left
        // out is 0 here, not the square root of its rounding (2e-8 for a rounding of 4e-16).
        singular: plain.then(|| {
            (0..p)
                .rev()
                .take(rows.min(p))
                .map(|k| {
                    if kept.contains(&k) {
                        s[k].max(0.0).sqrt()
                    } else {
                        0.0
                    }
                })
                .collect()
        }),
        ..Solved::default()
    })
}

/// Penalties on the n-times-larger scale that the Gram solves use: the ElasticNet objective
/// times 2n is ‖y − Xw‖² + 2·l1·‖w‖₁ + l2·‖w‖², with these `l1` and `l2`.
struct Penalty {
    l1: f64,
    l2: f64,
    positive: bool,
}

impl Penalty {
    /// ‖y − Xw‖² + 2·l1·‖w‖₁ + l2·‖w‖², from G·w: O(p).
    fn objective(&self, w: &[f64], gw: &[f64], v: &Mat<f64>, y_norm2: f64) -> f64 {
        let dot = |a: &[f64]| a.iter().zip(w).map(|(x, y)| x * y).sum::<f64>();
        let v_dot_w: f64 = (0..w.len()).map(|j| v[(j, 0)] * w[j]).sum();
        let l1_norm: f64 = w.iter().map(|x| x.abs()).sum();
        y_norm2 + dot(gw) - 2.0 * v_dot_w + 2.0 * self.l1 * l1_norm + self.l2 * dot(w)
    }

    /// How far `w` is from the best answer: scikit-learn's duality gap (its "formulation A")
    /// when there is an L1 part. Without one, only `positive` brings coordinate descent here,
    /// and the gap has no closed form under a sign limit, so it is what one exact step on
    /// each coefficient would still take off the objective, Σ g² / (G_jj + l2), with the
    /// parts that push a zero coefficient below zero left out. That is in the units of y²,
    /// like the tolerance, however small the features are (Σ g² alone stopped at once on
    /// features of 1e-8).
    fn gap(&self, w: &[f64], gw: &[f64], g: &Mat<f64>, v: &Mat<f64>, y_norm2: f64) -> f64 {
        let grad = |j: usize| v[(j, 0)] - gw[j] - self.l2 * w[j];
        if self.l1 == 0.0 {
            return (0..w.len())
                .map(|j| {
                    let step: f64 = if self.positive && w[j] == 0.0 {
                        grad(j).max(0.0)
                    } else {
                        grad(j)
                    };
                    let curve: f64 = g[(j, j)] + self.l2;
                    if curve > 0.0 {
                        step * step / curve
                    } else {
                        0.0
                    }
                })
                .sum();
        }
        let dot = |a: &[f64]| a.iter().zip(w).map(|(x, y)| x * y).sum::<f64>();
        let v_dot_w: f64 = (0..w.len()).map(|j| v[(j, 0)] * w[j]).sum();
        let r_norm2: f64 = y_norm2 + dot(gw) - 2.0 * v_dot_w;
        let ry: f64 = y_norm2 - v_dot_w;
        let l2_part: f64 = self.l2 * dot(w);
        let dual_norm: f64 = (0..w.len())
            .map(|j| {
                if self.positive {
                    grad(j)
                } else {
                    grad(j).abs()
                }
            })
            .fold(f64::NEG_INFINITY, f64::max);
        let primal: f64 =
            0.5 * (r_norm2 + l2_part) + self.l1 * w.iter().map(|x| x.abs()).sum::<f64>();
        let scale: f64 = if dual_norm > self.l1 {
            self.l1 / dual_norm
        } else {
            1.0
        };
        primal - (-0.5 * scale * scale * (r_norm2 + l2_part) + scale * ry)
    }
}

/// The exact minimum of ‖y − Xw‖² + l2·‖w‖² with w ≥ 0 (Ridge's `positive`, l2 > 0), by
/// Lawson and Hanson's active set on A = G + l2·I, which is positive definite: coordinate
/// descent crawls on correlated features ([0.9903, 0.9863] on two equal columns, where the
/// answer is [0.9882, 0.9882], as scikit-learn's L-BFGS-B finds), and its stopping test can't
/// see that. Returns the coefficients and the changes of the active set; `None` when a
/// Cholesky fails (A not positive definite in floats) or a solve leaves the floats (inf, or a
/// NaN that left no coefficient to drop, so the loop never ended), for coordinate descent to
/// take over.
fn nonnegative(g: &Mat<f64>, v: &Mat<f64>, l2: f64) -> Option<(Vec<f64>, usize)> {
    use faer::linalg::solvers::Solve;
    let p: usize = v.nrows();
    let a = |i: usize, k: usize| g[(i, k)] + if i == k { l2 } else { 0.0 };
    let (mut w, mut free, mut changes): (Vec<f64>, Vec<bool>, usize) =
        (vec![0.0; p], vec![false; p], 0);
    // Coefficients whose gradient proved rounding at this w: not tried again until w moves.
    let mut rejected: Vec<bool> = vec![false; p];
    let solve = |free: &[bool]| -> Option<Vec<f64>> {
        let on: Vec<usize> = (0..p).filter(|j| free[*j]).collect();
        let sub: Mat<f64> = Mat::from_fn(on.len(), on.len(), |i, k| a(on[i], on[k]));
        let mut z: Mat<f64> = Mat::from_fn(on.len(), 1, |i, _| v[(on[i], 0)]);
        sub.llt(Side::Lower).ok()?.solve_in_place(z.as_mut());
        let mut full: Vec<f64> = vec![0.0; p];
        on.iter()
            .enumerate()
            .for_each(|(i, j)| full[*j] = z[(i, 0)]);
        full.iter().all(|z| z.is_finite()).then_some(full)
    };
    // Each change adds or drops one coefficient; 3p + 30 bounds a solve that cycles in floats.
    for _ in 0..3 * p + 30 {
        // A gradient below the rounding of its own terms is 0: one floor per feature, so a
        // feature of 1 beside one of 1e13 still enters.
        let gradient = |j: usize| {
            let (sum, size): (f64, f64) = (0..p).fold((0.0, v[(j, 0)].abs()), |(s, m), k| {
                (s + a(j, k) * w[k], m + (a(j, k) * w[k]).abs())
            });
            (v[(j, 0)] - sum, size * 1e-12)
        };
        let Some((enter, _)) = (0..p)
            .filter(|j| !free[*j])
            .filter(|j| !rejected[*j])
            .map(|j| (j, gradient(j)))
            .filter(|(_, (d, floor))| *d > *floor)
            .max_by(|x, y| x.1.0.total_cmp(&y.1.0))
        else {
            return Some((w, changes));
        };
        free[enter] = true;
        changes += 1;
        let mut first: bool = true;
        loop {
            let z: Vec<f64> = solve(&free)?;
            if (0..p).all(|j| !free[j] || z[j] > 0.0) {
                (w, rejected) = (z, vec![false; p]);
                break;
            }
            // The coefficient that just entered does not grow: its gradient was rounding, and
            // another may still enter.
            if first && z[enter] <= 0.0 {
                (free[enter], rejected[enter]) = (false, true);
                break;
            }
            first = false;
            // Walk from w toward z until the first coefficient reaches 0, and drop it (by
            // name, so a step rounded short still drops one and the loop ends).
            let (block, step): (usize, f64) = (0..p)
                .filter(|j| free[*j] && z[*j] <= 0.0)
                .map(|j| {
                    (
                        j,
                        if w[j] > 0.0 {
                            w[j] / (w[j] - z[j])
                        } else {
                            0.0
                        },
                    )
                })
                .fold((p, f64::INFINITY), |m, x| if x.1 < m.1 { x } else { m });
            if block == p {
                return None; // nothing to drop: the walk would not move
            }
            rejected = vec![false; p];
            for j in 0..p {
                w[j] += step * (z[j] - w[j]);
                if free[j] && (j == block || w[j] <= 0.0) {
                    (free[j], w[j]) = (false, 0.0);
                    changes += 1;
                }
            }
        }
    }
    None
}

/// Coordinate descent on G = XᵀX and v = Xᵀy, from `w`, as scikit-learn's
/// `enet_coordinate_descent_gram` (without its screening, which only skips work). Returns the
/// coefficients, the number of rounds, the duality gap and the objective after each round
/// (times 2n, the scale of the Gram solves).
fn coordinate_descent(
    g: &Mat<f64>,
    v: &Mat<f64>,
    y_norm2: f64,
    penalty: &Penalty,
    params: &Engine,
    mut w: Vec<f64>,
) -> (Vec<f64>, usize, f64, Vec<f64>) {
    let p: usize = w.len();
    let mut gw: Vec<f64> = (0..p)
        .map(|i| (0..p).map(|k| g[(i, k)] * w[k]).sum())
        .collect();
    let tol: f64 = params.tol * y_norm2;
    let mut gap: f64 = penalty.gap(&w, &gw, g, v, y_norm2);
    if (0.0..=tol).contains(&gap) {
        return (w, 0, gap, Vec::new());
    }
    let mut losses: Vec<f64> = Vec::new();
    let mut rng: Rng = Rng::new(params.random_state);
    let random: bool = params.selection == "random";
    let mut rounds: usize = 0;
    let mut converged: bool = false;
    for round in 0..params.max_iter {
        rounds = round + 1;
        let (mut w_max, mut step_max): (f64, f64) = (0.0, 0.0);
        for f in 0..p {
            let j: usize = if random {
                (rng.next_u64() % p as u64) as usize
            } else {
                f
            };
            let gjj: f64 = g[(j, j)];
            let old: f64 = w[j];
            let tmp: f64 = v[(j, 0)] - gw[j] + old * gjj;
            // A column with no spread weighs 0, as in scikit-learn: a warm start's old weight too.
            w[j] = if gjj == 0.0 || (penalty.positive && tmp < 0.0) {
                0.0
            } else {
                tmp.signum() * (tmp.abs() - penalty.l1).max(0.0) / (gjj + penalty.l2)
            };
            if w[j] != old {
                let step: f64 = w[j] - old;
                for (k, gwk) in gw.iter_mut().enumerate() {
                    *gwk += step * g[(k, j)];
                }
            }
            step_max = step_max.max((w[j] - old).abs());
            w_max = w_max.max(w[j].abs());
        }
        losses.push(penalty.objective(&w, &gw, v, y_norm2));
        if w_max == 0.0 || step_max / w_max <= params.tol || round + 1 == params.max_iter {
            gap = penalty.gap(&w, &gw, g, v, y_norm2);
            if gap <= tol {
                converged = true;
                break;
            }
        }
    }
    if !converged {
        warn(format_args!(
            "{} did not converge in max_iter = {} rounds (duality gap {gap:.3e}, tolerance \
             {tol:.3e}); raise max_iter or tol, or scale the features",
            params.model, params.max_iter
        ));
    }
    (w, rounds, gap, losses)
}

/// What one solve runs with: every linear model's settings, the penalty on scikit-learn's
/// ElasticNet scale.
#[derive(Debug, Clone)]
struct Engine {
    /// The model's name, for the convergence warning.
    model: &'static str,
    fit_intercept: bool,
    /// The penalty's strength. With `ridge_scale` it is Ridge's (‖y − Xw‖² + α‖w‖²), divided
    /// by the rows before the solve; otherwise ElasticNet's.
    alpha: f64,
    ridge_scale: bool,
    l1_ratio: f64,
    positive: bool,
    max_iter: usize,
    tol: f64,
    selection: String,
    random_state: u64,
    warm_start: bool,
    /// [`kept`]'s `tol`: `LinearRegression`'s; 0 elsewhere.
    rank_tol: f64,
}

impl Engine {
    /// No penalty, an intercept, coordinate descent run to its end: what `LinearRegression`
    /// solves (it only needs coordinate descent for `positive`, where scikit-learn's `nnls`
    /// is exact).
    fn exact(model: &'static str, fit_intercept: bool, positive: bool) -> Self {
        Self {
            model,
            fit_intercept,
            alpha: 0.0,
            ridge_scale: false,
            l1_ratio: 0.0,
            positive,
            max_iter: 100_000,
            tol: 1e-12,
            selection: "cyclic".into(),
            random_state: 42,
            warm_start: false,
            rank_tol: 0.0,
        }
    }

    /// Coordinate descent is needed for an L1 part or a sign limit.
    fn descent(&self) -> bool {
        self.positive || (self.alpha > 0.0 && self.l1_ratio > 0.0)
    }
}

/// The settings of one linear model under scikit-learn's names: what they make of the solve.
trait Settings: Clone + std::fmt::Debug + PartialEq + Serialize + DeserializeOwned {
    fn engine(&self) -> Engine;

    /// The rules of every setter, for a search or a loaded file.
    fn check(&self) -> Result<(), ModelError> {
        Ok(())
    }
}

/// `LinearRegression`'s settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OlsParams {
    fit_intercept: bool,
    positive: bool,
    #[serde(default = "lstsq_tol")]
    tol: f64,
}

/// scikit-learn's default `LinearRegression(tol=1e-6)`.
fn lstsq_tol() -> f64 {
    1e-6
}

impl Settings for OlsParams {
    fn check(&self) -> Result<(), ModelError> {
        at_least_zero("tol", self.tol)
    }

    fn engine(&self) -> Engine {
        Engine {
            rank_tol: self.tol,
            ..Engine::exact("LinearRegression", self.fit_intercept, self.positive)
        }
    }
}

/// `Ridge`'s settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RidgeParams {
    alpha: f64,
    fit_intercept: bool,
    positive: bool,
    /// `None`: until converged, at most 1,000 rounds (only `positive` iterates).
    max_iter: Option<usize>,
    tol: f64,
}

impl Settings for RidgeParams {
    fn check(&self) -> Result<(), ModelError> {
        at_least_zero("alpha", self.alpha)?;
        at_least_zero("tol", self.tol)?;
        let rounds: usize = self.max_iter.unwrap_or(1);
        rule(rounds > 0, "max_iter", rounds, "1 or more")
    }

    fn engine(&self) -> Engine {
        Engine {
            alpha: self.alpha,
            ridge_scale: true,
            max_iter: self.max_iter.unwrap_or(1000),
            tol: self.tol,
            ..Engine::exact("Ridge", self.fit_intercept, self.positive)
        }
    }
}

/// The settings of `Lasso` (`l1_ratio` always 1) and `ElasticNet`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DescentParams {
    alpha: f64,
    /// `ElasticNet`'s only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    l1_ratio: Option<f64>,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    warm_start: bool,
    positive: bool,
    random_state: u64,
    selection: String,
}

impl DescentParams {
    fn new(l1_ratio: Option<f64>) -> Self {
        Self {
            alpha: 1.0,
            l1_ratio,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            warm_start: false,
            positive: false,
            random_state: 42,
            selection: "cyclic".into(),
        }
    }
}

impl Settings for DescentParams {
    fn check(&self) -> Result<(), ModelError> {
        at_least_zero("alpha", self.alpha)?;
        at_least_zero("tol", self.tol)?;
        rule(self.max_iter > 0, "max_iter", self.max_iter, "1 or more")?;
        let l1_ratio: f64 = self.l1_ratio.unwrap_or(1.0);
        rule(
            (0.0..=1.0).contains(&l1_ratio),
            "l1_ratio",
            l1_ratio,
            "a number from 0 to 1",
        )?;
        let ok: bool = matches!(self.selection.as_str(), "cyclic" | "random");
        rule(ok, "selection", &self.selection, "\"cyclic\" or \"random\"")
    }

    fn engine(&self) -> Engine {
        Engine {
            model: if self.l1_ratio.is_some() {
                "ElasticNet"
            } else {
                "Lasso"
            },
            fit_intercept: self.fit_intercept,
            alpha: self.alpha,
            ridge_scale: false,
            l1_ratio: self.l1_ratio.unwrap_or(1.0),
            positive: self.positive,
            max_iter: self.max_iter,
            tol: self.tol,
            selection: self.selection.clone(),
            random_state: self.random_state,
            warm_start: self.warm_start,
            rank_tol: 0.0,
        }
    }
}

/// The learned values, as the model cache stores them.
#[derive(Serialize, Deserialize)]
struct Learned {
    coef_: Vec<f64>,
    intercept_: f64,
    feature_names_in_: Vec<String>,
    n_iter_: Option<usize>,
    dual_gap_: Option<f64>,
    rank_: Option<usize>,
    #[serde(deserialize_with = "crate::metadata::models::nan_curve")]
    singular_: Option<Vec<f64>>,
    // ‖y − ȳ‖² of [0, 1e200] is inf, written as null.
    #[serde(default, deserialize_with = "crate::metadata::models::nan_curve")]
    loss_curve_: Option<Vec<f64>>,
}

/// What a solve reads of the rows, whatever the penalty: a search over `alpha` makes it once.
struct Sums {
    names: Vec<String>,
    rows: usize,
    x_means: Vec<f64>,
    y_mean: f64,
    /// XᵀX and Xᵀy of the centered columns, and ‖y − ȳ‖².
    g: Mat<f64>,
    v: Mat<f64>,
    y_norm2: f64,
}

impl Sums {
    fn try_new(fit_intercept: bool, dataset: &Dataset, target: &str) -> Result<Self, ModelError> {
        let matrix: DesignMatrix = DesignMatrix::try_new(dataset, target)?;
        let (x_means, y_mean): (Vec<f64>, f64) = if fit_intercept {
            matrix.means()
        } else {
            (vec![0.0; matrix.names.len()], 0.0)
        };
        let (g, v) = matrix.gram(&x_means, y_mean);
        Ok(Self {
            rows: matrix.rows(),
            y_norm2: matrix.y_norm2(y_mean),
            names: matrix.names,
            x_means,
            y_mean,
            g,
            v,
        })
    }
}

/// (G + l2·I)⁻¹v from the one eigendecomposition of G (vectors `u`, values `s`) that every alpha
/// of a search shares, as `RidgeCV` does. `None`, for a solve of its own, when `l2` leaves a
/// direction within rounding ([`kept`]), or when the answer misses an equation by more than
/// rounding: features of sizes far apart, which [`solve_with`] scales first.
fn shifted(sums: &Sums, u: MatRef<'_, f64>, s: &[f64], l2: f64) -> Option<Vec<f64>> {
    let (g, v, p): (&Mat<f64>, &Mat<f64>, usize) = (&sums.g, &sums.v, s.len());
    let largest: f64 = s.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
    let widest: f64 = (0..p).fold(0.0, |a: f64, i| a.max(g[(i, i)]));
    let noise: f64 = f64::EPSILON * (sums.rows as f64 * widest).max((4 * p) as f64 * largest);
    if s.iter().any(|s| s + l2 <= noise) {
        return None;
    }
    let mut coef: Vec<f64> = vec![0.0; p];
    for (k, s) in s.iter().enumerate() {
        let along: f64 = (0..p).map(|i| u[(i, k)] * v[(i, 0)]).sum::<f64>() / (s + l2);
        coef.iter_mut()
            .enumerate()
            .for_each(|(i, w)| *w += along * u[(i, k)]);
    }
    let exact: bool = (0..p).all(|i| {
        let start: (f64, f64) = (
            l2 * coef[i] - v[(i, 0)],
            (l2 * coef[i]).abs() + v[(i, 0)].abs(),
        );
        let (miss, size) = (0..p)
            .map(|j| g[(j, i)] * coef[j])
            .fold(start, |(miss, size), x| (miss + x, size + x.abs()));
        miss.abs() <= 1e-11 * size
    });
    exact.then_some(coef)
}

/// Solves `e` on `sums`: the answer and the intercept. `start` and `seen` are the coefficients
/// and features of the last fit, for a warm start; `shared` is G's eigendecomposition, when a
/// search made one.
fn solve_linear(
    e: &Engine,
    sums: &Sums,
    (start, seen): (&[f64], &[String]),
    shared: Option<(MatRef<'_, f64>, &[f64])>,
) -> Result<(Solved, f64), ModelError> {
    let Sums {
        names,
        x_means,
        y_mean,
        g,
        v,
        y_norm2,
        ..
    } = sums;
    let (y_mean, y_norm2): (f64, f64) = (*y_mean, *y_norm2);
    let rows: f64 = sums.rows as f64;
    // Ridge's alpha is ElasticNet's times the rows.
    let alpha: f64 = if e.ridge_scale {
        e.alpha / rows
    } else {
        e.alpha
    };
    let penalty: Penalty = Penalty {
        l1: alpha * e.l1_ratio * rows,
        l2: alpha * (1.0 - e.l1_ratio) * rows,
        positive: e.positive,
    };
    let exact: Option<(Vec<f64>, usize)> =
        match penalty.positive && penalty.l1 == 0.0 && penalty.l2 > 0.0 {
            true => nonnegative(g, v, penalty.l2),
            false => None,
        };
    let solved: Solved = if let Some((coef, changes)) = exact {
        let gw: Vec<f64> = (0..coef.len())
            .map(|i| coef.iter().enumerate().map(|(k, wk)| g[(i, k)] * wk).sum())
            .collect();
        let loss: f64 = penalty.objective(&coef, &gw, v, y_norm2);
        Solved {
            coef,
            n_iter: Some(changes),
            losses: Some(vec![loss / (2.0 * rows)]),
            ..Solved::default()
        }
    } else if e.descent() {
        let start: Vec<f64> = if e.warm_start && seen == names {
            // A start from before `positive(true)` may hold negative weights, which the gap
            // test of round 0 then kept.
            start
                .iter()
                .map(|w| if penalty.positive { w.max(0.0) } else { *w })
                .collect()
        } else {
            vec![0.0; names.len()]
        };
        let (coef, rounds, gap, losses) = coordinate_descent(g, v, y_norm2, &penalty, e, start);
        Solved {
            coef,
            n_iter: Some(rounds),
            dual_gap: Some(gap / rows),
            // On scikit-learn's ElasticNet scale: 1 / (2 · rows) of the Gram scale.
            losses: Some(losses.into_iter().map(|l| l / (2.0 * rows)).collect()),
            ..Solved::default()
        }
    } else {
        let mut solved: Solved = match shared.and_then(|(u, s)| shifted(sums, u, s, penalty.l2)) {
            Some(coef) => Solved {
                coef,
                ..Solved::default()
            },
            None => solve(g.clone(), v, penalty.l2, sums.rows, e.rank_tol)?,
        };
        // One point, the loss of the answer: G·w is p × p work, ‖y − ȳ‖² one column.
        let w: &[f64] = &solved.coef;
        let gw: Vec<f64> = (0..w.len())
            .map(|i| w.iter().enumerate().map(|(k, wk)| g[(i, k)] * wk).sum())
            .collect();
        let loss: f64 = penalty.objective(w, &gw, v, y_norm2);
        solved.losses = Some(vec![loss / (2.0 * rows)]);
        solved
    };
    let intercept: f64 = y_mean
        - x_means
            .iter()
            .zip(&solved.coef)
            .map(|(m, w)| m * w)
            .sum::<f64>();
    Ok((solved, intercept))
}

/// The struct, `Model` impl and `Regressor` impl of a linear model whose settings are
/// `$params` (a [`Settings`]): each scikit-learn class is a type of its own over one solve.
macro_rules! linear_model {
    ($(#[$meta:meta])* pub struct $name:ident($params:ty = $default:expr);) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name {
            params: $params,
            /// One coefficient per feature, in the order of `feature_names_in_`, learned by
            /// `fit`.
            pub coef_: Vec<f64>,
            /// The constant term, learned by `fit` (0 with `fit_intercept(false)`).
            pub intercept_: f64,
            /// The feature columns `fit` saw.
            pub feature_names_in_: Vec<String>,
            /// How many features `fit` saw.
            pub n_features_in_: usize,
            /// Rounds of coordinate descent; `None` when the exact solve ran.
            pub n_iter_: Option<usize>,
            /// The duality gap at the end of coordinate descent, on ElasticNet's scale;
            /// `None` when the exact solve ran.
            pub dual_gap_: Option<f64>,
            /// The rank of the centered features; only for a solve with no penalty.
            pub rank_: Option<usize>,
            /// The singular values of the centered features, largest first; only when
            /// `rank_` is set.
            pub singular_: Option<Vec<f64>>,
            /// ElasticNet's objective after each round of coordinate descent, or one value
            /// (that of the answer) when the exact solve ran. The journal draws it.
            pub loss_curve_: Option<Vec<f64>>,
            target: Option<String>,
            run: Option<CachedRun>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    params: $default,
                    coef_: Vec::new(),
                    intercept_: 0.0,
                    feature_names_in_: Vec::new(),
                    n_features_in_: 0,
                    n_iter_: None,
                    dual_gap_: None,
                    rank_: None,
                    singular_: None,
                    loss_curve_: None,
                    target: None,
                    run: None,
                }
            }
        }

        impl Model for $name {
            fn target(&self) -> Option<&str> {
                self.target.as_deref()
            }

            fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                let e: Engine = self.params.engine();
                let sums: Sums = Sums::try_new(e.fit_intercept, dataset, target)?;
                let solved = solve_linear(&e, &sums, (&self.coef_, &self.feature_names_in_), None)?;
                self.take(solved, &sums.names, target);
                Ok(())
            }

            fn shared_setting(&self, _: usize) -> Option<&'static str> {
                (self.params.engine().model != "LinearRegression").then_some("alpha")
            }

            /// One pass over the rows for every `alpha`, and for Ridge one eigendecomposition.
            fn try_train_each(&mut self, candidates: &[Value], dataset: &Dataset, target: &str, each: &mut Each) -> Result<(), ModelError> {
                let mut made: Option<(Sums, Option<(Mat<f64>, Vec<f64>)>)> = None;
                for (i, params) in candidates.iter().enumerate() {
                    self.try_set_params(params.clone())?;
                    let e: Engine = self.params.engine();
                    if made.is_none() {
                        let sums: Sums = Sums::try_new(e.fit_intercept, dataset, target)?;
                        let eigen = (!e.descent()).then(|| sums.g.self_adjoint_eigen(Side::Lower).ok()).flatten();
                        let eigen = eigen.map(|eigen| (eigen.U().to_owned(), eigen.S().column_vector().iter().copied().collect()));
                        made = Some((sums, eigen));
                    }
                    let Some((sums, eigen)) = &made else { continue };
                    let shared = eigen.as_ref().map(|(u, s): &(Mat<f64>, Vec<f64>)| (u.as_ref(), s.as_slice()));
                    let solved = solve_linear(&e, sums, (&[], &[]), shared)?;
                    self.take(solved, &sums.names, target);
                    each(i, &|rows, scoring| self.try_evaluate(rows, target, scoring));
                }
                Ok(())
            }

            fn params(&self) -> Value {
                serde_json::to_value(&self.params).unwrap_or_default()
            }

            fn learned(&self) -> Value {
                serde_json::to_value(Learned {
                    coef_: self.coef_.clone(),
                    intercept_: self.intercept_,
                    feature_names_in_: self.feature_names_in_.clone(),
                    n_iter_: self.n_iter_,
                    dual_gap_: self.dual_gap_,
                    rank_: self.rank_,
                    singular_: self.singular_.clone(),
                    loss_curve_: self.loss_curve_.clone(),
                })
                .unwrap_or_default()
            }

            fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
                let params: $params = serde_json::from_value(params)?;
                params.check()?;
                // Lasso and ElasticNet share one settings struct: `l1_ratio` tells them apart, so
                // Lasso refuses it and ElasticNet needs it.
                let (got, model): (&str, &str) = (params.engine().model, self.params.engine().model);
                if got != model {
                    return Err(ModelError::InvalidSetting {
                        setting: "params",
                        value: format!("the settings of {got}"),
                        expected: "the model's own settings: l1_ratio is ElasticNet's only",
                    });
                }
                self.params = params;
                Ok(())
            }

            fn forget(&mut self) {
                *self = Self { params: self.params.clone(), ..Self::default() };
            }

            fn try_evaluate(&self, dataset: &Dataset, target: &str, scoring: &str) -> Result<f64, ModelError> {
                crate::models::evaluate_regressor(self, dataset, target, scoring)
            }

            fn try_explain(&self, dataset: &Dataset, background: Option<&Dataset>) -> Result<Explanation, ModelError> {
                of_lines(self.name(), &self.feature_names_in_, (&[&self.coef_], &[self.intercept_]), &[], dataset, background)
            }

            fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
                crate::models::predict_regressor(self, dataset, method)
            }

            fn try_load(&mut self, learned: Value, _: &[u8], target: &str) -> Result<(), ModelError> {
                let l: Learned = serde_json::from_value(learned)?;
                // A fit has at least one feature: two empty arrays agree, and predict a constant.
                if l.coef_.len() != l.feature_names_in_.len() || l.feature_names_in_.is_empty() {
                    return Err(bad_learned(format!(
                        "{} coefficients for {} features",
                        l.coef_.len(),
                        l.feature_names_in_.len()
                    )));
                }
                self.n_features_in_ = l.feature_names_in_.len();
                (self.coef_, self.intercept_, self.feature_names_in_) = (l.coef_, l.intercept_, l.feature_names_in_);
                (self.n_iter_, self.dual_gap_, self.rank_, self.singular_) = (l.n_iter_, l.dual_gap_, l.rank_, l.singular_);
                self.loss_curve_ = l.loss_curve_;
                self.target = Some(target.into());
                Ok(())
            }

            fn run(&self) -> Option<&CachedRun> {
                self.run.as_ref()
            }

            fn loss_curve(&self) -> Option<Vec<f64>> {
                self.loss_curve_.clone()
            }

            fn set_run(&mut self, run: Option<CachedRun>) {
                self.run = run;
            }
        }

        impl Regressor for $name {
            fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
                let target: &String = self.target.as_ref().ok_or(ModelError::NotFitted { model: stringify!($name) })?;
                let mut out: Vec<Vec<f64>> = scores(dataset, &self.feature_names_in_, &[&self.coef_], &[self.intercept_])?;
                Ok(Series::new(target.into(), out.pop().unwrap_or_default()))
            }
        }

        impl $name {
            fn take(&mut self, (solved, intercept): (Solved, f64), names: &[String], target: &str) {
                self.n_features_in_ = names.len();
                self.feature_names_in_ = names.to_vec();
                (self.coef_, self.intercept_) = (solved.coef, intercept);
                (self.n_iter_, self.dual_gap_) = (solved.n_iter, solved.dual_gap);
                (self.rank_, self.singular_) = (solved.rank, solved.singular);
                self.loss_curve_ = solved.losses;
                self.target = Some(target.into());
            }

            /// `true` (the default) learns a constant term; `false` fits through the origin.
            /// The intercept is never penalized.
            pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
                self.params.fit_intercept = fit_intercept;
                self
            }

            /// `true` keeps every coefficient at 0 or more. Default `false`.
            pub fn positive(mut self, positive: bool) -> Self {
                self.params.positive = positive;
                self
            }
        }
    };
}

/// The setters every penalized model shares.
macro_rules! penalty_settings {
    ($model:ident, $alpha_doc:literal) => {
        impl $model {
            #[doc = $alpha_doc]
            #[track_caller]
            pub fn alpha(mut self, alpha: f64) -> Self {
                self.params.alpha = alpha;
                self.params.check().or_fatal();
                self
            }

            /// Coordinate descent stops when the duality gap is below `tol` times ‖y − ȳ‖².
            /// Default 1e-4.
            #[track_caller]
            pub fn tol(mut self, tol: f64) -> Self {
                self.params.tol = tol;
                self.params.check().or_fatal();
                self
            }
        }
    };
}

/// The setters of coordinate descent: `Lasso`'s and `ElasticNet`'s.
macro_rules! descent_settings {
    ($model:ident) => {
        impl $model {
            /// The most rounds of coordinate descent. Default 1000.
            #[track_caller]
            pub fn max_iter(mut self, max_iter: usize) -> Self {
                self.params.max_iter = max_iter;
                self.params.check().or_fatal();
                self
            }

            /// `"cyclic"` (the default) updates the coefficients in order; `"random"` picks
            /// one at random each step, seeded by `random_state`, which can converge faster
            /// when `tol` is above 1e-4.
            #[track_caller]
            pub fn selection(mut self, selection: &str) -> Self {
                self.params.selection = selection.into();
                self.params.check().or_fatal();
                self
            }

            /// The seed of `selection("random")`. Default 42.
            pub fn random_state(mut self, random_state: u64) -> Self {
                self.params.random_state = random_state;
                self
            }

            /// `true` starts coordinate descent from the coefficients of the last `fit` when
            /// it saw the same features. Default `false`.
            pub fn warm_start(mut self, warm_start: bool) -> Self {
                self.params.warm_start = warm_start;
                self
            }
        }
    };
}

linear_model! {
    /// Ordinary least squares: predicts a number as a weighted sum of the features plus a
    /// constant, with the weights that make the squared error on the training rows smallest.
    /// scikit-learn's `LinearRegression`.
    ///
    /// `fit` makes one pass over the data for XᵀX and Xᵀy and solves that p × p system
    /// exactly. When features are collinear (for example one-hot columns of every category,
    /// next to the intercept), it returns the minimum-norm coefficients, the same as
    /// scikit-learn's `lstsq`; `rank_` and `singular_` tell. With `positive(true)` it runs
    /// coordinate descent to the exact answer, as scikit-learn's `nnls`.
    ///
    /// A penalty is another model: [`Ridge`] (L2), [`Lasso`] (L1) and [`ElasticNet`] (both).
    ///
    /// scikit-learn settings with no setter: `copy_X` (nothing is copied), `n_jobs` (the
    /// threads come from the Polars pool, `POLARS_MAX_THREADS`).
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [3.0, 5.0, 7.0, 9.0]).unwrap(),
    ///     "",
    /// );
    /// let mut model = LinearRegression::new();
    /// model.fit(&ds, "y");
    /// assert!((model.coef_[0] - 2.0).abs() < 1e-12 && (model.intercept_ - 1.0).abs() < 1e-12);
    /// assert!((model.score(&ds, "y") - 1.0).abs() < 1e-12);
    /// assert_eq!(model.rank_, Some(1));
    ///
    /// // `down` wants a negative weight; `positive` holds it at 0.
    /// let ds = Dataset::new(
    ///     df!("x" => [1.0, 2.0, 3.0, 4.0], "down" => [0.5, 2.5, 1.0, 3.0],
    ///         "y" => [3.1, 4.9, 7.2, 8.8]).unwrap(),
    ///     "",
    /// );
    /// let mut free = LinearRegression::new();
    /// free.fit(&ds, "y");
    /// assert!(free.coef_[1] < 0.0);
    /// let mut positive = LinearRegression::new().positive(true);
    /// positive.fit(&ds, "y");
    /// assert_eq!(positive.coef_[1], 0.0);
    /// assert!((positive.coef_[0] - 1.94).abs() < 1e-9);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from sklearn.linear_model import LinearRegression
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [3.0, 5.0, 7.0, 9.0]})
    /// model = LinearRegression().fit(ds[["x"]], ds["y"])
    /// assert abs(model.coef_[0] - 2.0) < 1e-12 and abs(model.intercept_ - 1.0) < 1e-12
    /// assert abs(model.score(ds[["x"]], ds["y"]) - 1.0) < 1e-12
    /// assert model.rank_ == 1
    ///
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "down": [0.5, 2.5, 1.0, 3.0], "y": [3.1, 4.9, 7.2, 8.8]})
    /// free = LinearRegression().fit(ds[["x", "down"]], ds["y"])
    /// assert free.coef_[1] < 0.0
    /// positive = LinearRegression(positive=True).fit(ds[["x", "down"]], ds["y"])
    /// assert positive.coef_[1] == 0.0
    /// assert abs(positive.coef_[0] - 1.94) < 1e-9
    /// ```
    pub struct LinearRegression(OlsParams = OlsParams { fit_intercept: true, positive: false, tol: lstsq_tol() });
}

impl LinearRegression {
    /// Whether the model fits an intercept (for `summary`).
    pub(crate) fn fits_intercept(&self) -> bool {
        self.params.fit_intercept
    }

    /// The rank cutoff the fit used, for the summary.
    pub(crate) fn rank_tol(&self) -> f64 {
        self.params.tol
    }

    /// Least squares with an intercept.
    pub fn new() -> Self {
        Self::default()
    }

    /// The rank cutoff: a direction of the centered features whose singular value is at most
    /// `tol` times the largest counts as zero, so its coefficient is 0, as in scikit-learn
    /// 1.9's `lstsq(X, y, cond=tol)`. 0 or more. Default 1e-6. `positive(true)` ignores it.
    #[track_caller]
    pub fn tol(mut self, tol: f64) -> Self {
        self.params.tol = tol;
        self.params.check().or_fatal();
        self
    }
}

linear_model! {
    /// Least squares with an L2 penalty, scikit-learn's `Ridge`: it minimizes
    ///
    /// ```text
    /// ‖y − Xw‖² + alpha · ‖w‖²
    /// ```
    ///
    /// The penalty pulls every coefficient toward 0, and more so for features that say little;
    /// none becomes exactly 0 ([`Lasso`] does that). `alpha` is 1 by default, as in
    /// scikit-learn, on Ridge's own scale: the squared error is summed over the rows, so the
    /// same `alpha` weighs less on more rows. The intercept is never penalized.
    ///
    /// `fit` makes one pass for XᵀX and Xᵀy and solves XᵀX + alpha·I exactly, which is what
    /// every scikit-learn solver converges to. With `positive(true)` it runs coordinate
    /// descent, where `tol` and `max_iter` apply (scikit-learn runs L-BFGS there).
    ///
    /// scikit-learn settings with no setter: `copy_X`, `solver` (the exact solve gives what
    /// each solver converges to), `random_state` (only the `sag` and `saga` solvers draw).
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [3.0, 5.0, 7.0, 9.0]).unwrap(),
    ///     "",
    /// );
    /// let mut model = Ridge::new(); // alpha = 1
    /// model.fit(&ds, "y");
    /// assert!((model.coef_[0] - 2.0 * 5.0 / 6.0).abs() < 1e-12);
    ///
    /// let mut strong = Ridge::new().alpha(5.0);
    /// strong.fit(&ds, "y");
    /// assert!((strong.coef_[0] - 1.0).abs() < 1e-12); // pulled halfway to 0 from 2
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from sklearn.linear_model import Ridge
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [3.0, 5.0, 7.0, 9.0]})
    /// model = Ridge().fit(ds[["x"]], ds["y"])
    /// assert abs(model.coef_[0] - 2.0 * 5.0 / 6.0) < 1e-12
    ///
    /// strong = Ridge(alpha=5.0).fit(ds[["x"]], ds["y"])
    /// assert abs(strong.coef_[0] - 1.0) < 1e-12
    /// ```
    pub struct Ridge(RidgeParams = RidgeParams { alpha: 1.0, fit_intercept: true, positive: false, max_iter: None, tol: 1e-4 });
}

penalty_settings!(
    Ridge,
    "The strength of the penalty, 0 or more. Default 1.0. On Ridge's scale: the squared error is summed, not averaged, over the rows."
);

impl Ridge {
    /// Least squares with an L2 penalty of 1.
    pub fn new() -> Self {
        Self::default()
    }

    /// The most rounds of coordinate descent with `positive(true)`. Default: until
    /// converged (at most 1,000).
    #[track_caller]
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.params.max_iter = Some(max_iter);
        self.params.check().or_fatal();
        self
    }
}

linear_model! {
    /// Least squares with an L1 penalty, scikit-learn's `Lasso`: it minimizes
    ///
    /// ```text
    /// 1 / (2 · rows) · ‖y − Xw‖² + alpha · ‖w‖₁
    /// ```
    ///
    /// The L1 penalty sets the coefficients of features that say too little to exactly 0, so
    /// it also picks features. `alpha` is 1 by default, as in scikit-learn; the squared error
    /// is averaged over the rows. The intercept is never penalized.
    ///
    /// `fit` makes one pass for XᵀX and Xᵀy, then runs coordinate descent on that p × p
    /// matrix with scikit-learn's steps and stopping rule (the duality gap below
    /// `tol · ‖y − ȳ‖²`): the same coefficients, `n_iter_` and `dual_gap_`. Each step costs
    /// O(features), not O(rows).
    ///
    /// scikit-learn settings with no setter: `copy_X`, `precompute` (the Gram matrix is always
    /// used).
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!("x" => [1.0, 2.0, 3.0, 4.0], "noise" => [0.3, -0.1, 0.2, -0.4],
    ///         "y" => [3.0, 5.0, 7.0, 9.0]).unwrap(),
    ///     "",
    /// );
    /// let mut lasso = Lasso::new().alpha(0.5);
    /// lasso.fit(&ds, "y");
    /// assert_eq!(lasso.coef_[1], 0.0); // L1 sets the useless feature to exactly 0
    /// assert!(lasso.n_iter_.unwrap() > 0);
    ///
    /// // alpha = 1 (the default) on 4 rows takes the slope from 2 to 1.2.
    /// let mut model = Lasso::new();
    /// model.fit(&ds, "y");
    /// assert!((model.coef_[0] - 1.2).abs() < 1e-3);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from sklearn.linear_model import Lasso
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "noise": [0.3, -0.1, 0.2, -0.4], "y": [3.0, 5.0, 7.0, 9.0]})
    /// x, y = ds[["x", "noise"]], ds["y"]
    /// lasso = Lasso(alpha=0.5).fit(x, y)
    /// assert lasso.coef_[1] == 0.0
    /// assert lasso.n_iter_ > 0
    ///
    /// model = Lasso().fit(x, y)
    /// assert abs(model.coef_[0] - 1.2) < 1e-3
    /// ```
    pub struct Lasso(DescentParams = DescentParams::new(None));
}

penalty_settings!(
    Lasso,
    "The strength of the L1 penalty, 0 or more. Default 1.0. With 0 the model is least squares, which `LinearRegression` solves better."
);
descent_settings!(Lasso);

impl Lasso {
    /// Least squares with an L1 penalty of 1.
    pub fn new() -> Self {
        Self::default()
    }
}

linear_model! {
    /// Least squares with both an L1 and an L2 penalty, scikit-learn's `ElasticNet`: it
    /// minimizes
    ///
    /// ```text
    /// 1 / (2 · rows) · ‖y − Xw‖² + alpha · l1_ratio · ‖w‖₁ + alpha · (1 − l1_ratio) / 2 · ‖w‖²
    /// ```
    ///
    /// The L1 part sets some coefficients to 0, like [`Lasso`]; the L2 part shares the weight
    /// among correlated features, like [`Ridge`]. `alpha` is 1 and `l1_ratio` 0.5 by default,
    /// as in scikit-learn. `l1_ratio = 1` is [`Lasso`]. The intercept is never penalized.
    ///
    /// `fit` runs coordinate descent on XᵀX, as [`Lasso`] does, with scikit-learn's steps and
    /// stopping rule.
    ///
    /// scikit-learn settings with no setter: `copy_X`, `precompute` (the Gram matrix is always
    /// used).
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!("x" => [1.0, 2.0, 3.0, 4.0], "noise" => [0.3, -0.1, 0.2, -0.4],
    ///         "y" => [3.0, 5.0, 7.0, 9.0]).unwrap(),
    ///     "",
    /// );
    /// let mut model = ElasticNet::new(); // alpha = 1, l1_ratio = 0.5
    /// model.fit(&ds, "y");
    /// assert_eq!(model.coef_[1], 0.0);
    /// assert!(model.coef_[0] > 0.0 && model.coef_[0] < 2.0);
    ///
    /// // Mostly L2: the noise keeps a small weight.
    /// let mut ridge_like = ElasticNet::new().alpha(0.1).l1_ratio(0.1);
    /// ridge_like.fit(&ds, "y");
    /// assert!(ridge_like.coef_[1] != 0.0);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from sklearn.linear_model import ElasticNet
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "noise": [0.3, -0.1, 0.2, -0.4], "y": [3.0, 5.0, 7.0, 9.0]})
    /// x, y = ds[["x", "noise"]], ds["y"]
    /// model = ElasticNet().fit(x, y)
    /// assert model.coef_[1] == 0.0
    /// assert 0.0 < model.coef_[0] < 2.0
    ///
    /// ridge_like = ElasticNet(alpha=0.1, l1_ratio=0.1).fit(x, y)
    /// assert ridge_like.coef_[1] != 0.0
    /// ```
    pub struct ElasticNet(DescentParams = DescentParams::new(Some(0.5)));
}

penalty_settings!(
    ElasticNet,
    "The strength of the penalty, 0 or more. Default 1.0."
);
descent_settings!(ElasticNet);

impl ElasticNet {
    /// Least squares with a penalty of 1, half L1 and half L2.
    pub fn new() -> Self {
        Self::default()
    }

    /// The L1 share of the penalty, from 0 (all L2) to 1 (all L1: [`Lasso`]). Default 0.5.
    #[track_caller]
    pub fn l1_ratio(mut self, l1_ratio: f64) -> Self {
        self.params.l1_ratio = Some(l1_ratio);
        self.params.check().or_fatal();
        self
    }
}

/// The mean squared leave-one-out error of Ridge at each alpha, scikit-learn's `_RidgeGCV`:
/// with XᵀX = U Λ Uᵀ of the centered features, row i's hat value is
/// 1/n + Σₖ zᵢₖ² / (λₖ + α) and its leave-one-out residual (yᵢ − ŷᵢ) / (1 − hᵢᵢ), where
/// zᵢ = Uᵀ xᵢ. One pass over the rows gives every alpha.
fn gcv_errors(
    dataset: &Dataset,
    target: &str,
    alphas: &[f64],
    fit_intercept: bool,
) -> Result<Vec<f64>, ModelError> {
    let matrix: DesignMatrix = DesignMatrix::try_new(dataset, target)?;
    let p: usize = matrix.names.len();
    let (x_means, y_mean): (Vec<f64>, f64) = if fit_intercept {
        matrix.means()
    } else {
        (vec![0.0; p], 0.0)
    };
    if matrix.rows() <= p {
        return gram_gcv_errors(&matrix, &x_means, y_mean, alphas, fit_intercept);
    }
    let (g, v) = matrix.gram(&x_means, y_mean);
    let eigen = g
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| ModelError::Solve)?;
    let u: Mat<f64> = eigen.U().to_owned();
    let lambda: Vec<f64> = (0..p)
        .map(|k| eigen.S().column_vector()[k].max(0.0))
        .collect();
    let uv: Vec<f64> = (0..p)
        .map(|k| (0..p).map(|i| u[(i, k)] * v[(i, 0)]).sum())
        .collect();
    let n: usize = matrix.rows();
    let base: f64 = if fit_intercept { 1.0 / n as f64 } else { 0.0 };
    let y: &[f64] = matrix.y();
    // Per alpha: 1 / (λₖ + α) and Uᵀv / (λₖ + α).
    let inverse: Vec<Vec<f64>> = alphas
        .iter()
        .map(|a| lambda.iter().map(|l| 1.0 / (l + a)).collect())
        .collect();
    let size: usize = crate::models::design::CHUNK.min(n.max(1));
    let mut total: Vec<f64> = vec![0.0; alphas.len()];
    matrix.fold_each(
        &x_means,
        false,
        || (vec![0.0; alphas.len()], Mat::<f64>::zeros(size, p)),
        |(errors, z), start, part| {
            let len: usize = part.nrows();
            let mut z = z.as_mut().subrows_mut(0, len);
            faer::linalg::matmul::matmul(
                z.as_mut(),
                faer::Accum::Replace,
                part,
                u.as_ref(),
                1.0,
                faer::Par::Seq,
            );
            for i in 0..len {
                let yc: f64 = y[start + i] - y_mean;
                for (error, inv) in errors.iter_mut().zip(&inverse) {
                    let (mut h, mut fit): (f64, f64) = (base, 0.0);
                    for k in 0..p {
                        let zk: f64 = z[(i, k)];
                        h += zk * zk * inv[k];
                        fit += zk * uv[k] * inv[k];
                    }
                    let e: f64 = (yc - fit) / (1.0 - h);
                    *error += e * e;
                }
            }
        },
        |(errors, _)| total.iter_mut().zip(errors).for_each(|(t, e)| *t += e),
    );
    Ok(total.into_iter().map(|t| t / n as f64).collect())
}

/// [`gcv_errors`] with no more rows than features, scikit-learn's "gram" mode: with
/// K = Xc Xcᵀ = Q Λ Qᵀ, row i's leave-one-out error is cᵢ / dᵢ, where c = (K + α)⁻¹ y and
/// d = diag((K + α)⁻¹), without the direction of the ones. The features' 1 − h was all rounding there
/// (every hat value 1), and each error 0 / 0.
fn gram_gcv_errors(
    matrix: &DesignMatrix,
    x_means: &[f64],
    y_mean: f64,
    alphas: &[f64],
    fit_intercept: bool,
) -> Result<Vec<f64>, ModelError> {
    let (n, p): (usize, usize) = (matrix.rows(), matrix.names.len());
    let mut x: Mat<f64> = Mat::zeros(n, p);
    for parts in matrix.fold(
        x_means,
        false,
        Vec::new,
        |rows: &mut Vec<(usize, Mat<f64>)>, start, part| rows.push((start, part.to_owned())),
    ) {
        for (start, part) in parts {
            for i in 0..part.nrows() {
                (0..p).for_each(|j| x[(start + i, j)] = part[(i, j)]);
            }
        }
    }
    // scikit-learn's `_eigen_decompose_gram` takes K + 11ᵀ and finds the ones' direction as
    // the eigenvector nearest it, which fails where K also has the eigenvalue n (the two mix)
    // or where 1 is below K's rounding. The centered rows are orthogonal to the ones, so here
    // P (a reflection of e1 onto 1/√n) splits that direction off exactly: column 0 of Q is
    // 1/√n, which no alpha shrinks (w = 0 there), and the rest are the eigenvectors of K on
    // the other n − 1 directions.
    let mut k: Mat<f64> = Mat::zeros(n, n);
    matmul(
        k.as_mut(),
        Accum::Replace,
        x.as_ref(),
        x.transpose(),
        1.0,
        Par::Seq,
    );
    let (q, lambda, ones): (Mat<f64>, Vec<f64>, Option<usize>) = if fit_intercept && n == 1 {
        (Mat::from_fn(1, 1, |_, _| 1.0), vec![0.0], Some(0)) // the ones alone
    } else if fit_intercept {
        let root: f64 = (n as f64).sqrt();
        let u: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(i == 0)) - 1.0 / root)
            .collect();
        let uu: f64 = u.iter().map(|v| v * v).sum();
        let reflect: Mat<f64> = Mat::from_fn(n, n, |i, j| {
            f64::from(u8::from(i == j)) - 2.0 * u[i] * u[j] / uu
        });
        let mut half: Mat<f64> = Mat::zeros(n, n);
        matmul(
            half.as_mut(),
            Accum::Replace,
            k.as_ref(),
            reflect.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut b: Mat<f64> = Mat::zeros(n, n);
        matmul(
            b.as_mut(),
            Accum::Replace,
            reflect.as_ref(),
            half.as_ref(),
            1.0,
            Par::Seq,
        );
        let eigen = b
            .as_ref()
            .submatrix(1, 1, n - 1, n - 1)
            .to_owned()
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| ModelError::Solve)?;
        let mut q: Mat<f64> = Mat::zeros(n, n);
        (0..n).for_each(|i| q[(i, 0)] = reflect[(i, 0)]);
        matmul(
            q.as_mut().submatrix_mut(0, 1, n, n - 1),
            Accum::Replace,
            reflect.as_ref().submatrix(0, 1, n, n - 1),
            eigen.U(),
            1.0,
            Par::Seq,
        );
        let lambda: Vec<f64> = std::iter::once(0.0)
            .chain((0..n - 1).map(|m| eigen.S().column_vector()[m]))
            .collect();
        (q, lambda, Some(0))
    } else {
        let eigen = k
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| ModelError::Solve)?;
        let lambda: Vec<f64> = (0..n).map(|m| eigen.S().column_vector()[m]).collect();
        (eigen.U().to_owned(), lambda, None)
    };
    let y: Vec<f64> = matrix.y().iter().map(|v| v - y_mean).collect();
    let qty: Vec<f64> = (0..n)
        .map(|m| (0..n).map(|i| q[(i, m)] * y[i]).sum())
        .collect();
    Ok(alphas
        .iter()
        .map(|a| {
            let d: Vec<f64> = (0..n)
                .map(|m| {
                    if Some(m) == ones {
                        0.0
                    } else {
                        1.0 / (lambda[m].max(0.0) + a)
                    }
                })
                .collect();
            let errors: f64 = (0..n)
                .map(|i| {
                    let c: f64 = (0..n).map(|m| q[(i, m)] * d[m] * qty[m]).sum();
                    let g: f64 = (0..n).map(|m| q[(i, m)] * q[(i, m)] * d[m]).sum();
                    (c / g).powi(2)
                })
                .sum();
            errors / n as f64
        })
        .collect())
}

/// `RidgeCV`'s settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RidgeCvParams {
    alphas: Vec<f64>,
    fit_intercept: bool,
}

impl RidgeCvParams {
    /// The rules of every setter, for a search or a loaded file.
    fn check(&self) -> Result<(), ModelError> {
        let ok: bool =
            !self.alphas.is_empty() && self.alphas.iter().all(|a| a.is_finite() && *a > 0.0);
        rule(
            ok,
            "alphas",
            format!("{:?}", self.alphas),
            "one or more finite numbers above 0",
        )
    }
}

/// [`Ridge`] that picks its `alpha` from a list by the leave-one-out error, scikit-learn's
/// `RidgeCV` with its default `cv=None` (generalized cross-validation). Each alpha is scored by
/// the mean squared error of predicting every row from a fit on all the others, which a
/// closed form gives without refitting; the best one is `alpha_`, and the model is then
/// `Ridge::new().alpha(alpha_)` on all the rows. It is the default final model of
/// [`StackingRegressor`](crate::models::StackingRegressor).
///
/// `fit` costs one pass for XᵀX, one eigendecomposition of it, and one more pass that scores
/// every alpha at once. Ties go to the first alpha, as in scikit-learn.
///
/// scikit-learn settings with no setter yet: `scoring` (the squared error only), `cv` (a fold
/// count or splitter: use [`GridSearchCV`](crate::models::GridSearchCV) over `Ridge`),
/// `gcv_mode` (one exact way here), `store_cv_results`, `alpha_per_target`.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
/// let y: Vec<f64> = x.iter().map(|x| 3.0 * x + ((x * 7.0) % 5.0)).collect();
/// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
/// let mut model = RidgeCV::new(); // alphas 0.1, 1 and 10
/// model.fit(&ds, "y");
/// assert_eq!(model.alpha_, 0.1);
/// assert!((model.best_score_ + 2.437_092_965_815_825_4).abs() < 1e-9);
/// assert!((model.coef_()[0] - 3.029_619_606_074_274).abs() < 1e-9);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// from sklearn.linear_model import RidgeCV
/// x = np.arange(20.0).reshape(-1, 1)
/// y = 3 * x[:, 0] + (x[:, 0] * 7) % 5
/// model = RidgeCV().fit(x, y)
/// assert model.alpha_ == 0.1
/// assert abs(model.best_score_ + 2.4370929658158254) < 1e-9
/// assert abs(model.coef_[0] - 3.029619606074274) < 1e-9
/// ```
#[derive(Debug, Clone)]
pub struct RidgeCV {
    params: RidgeCvParams,
    /// The alpha that scored best, learned by `fit`.
    pub alpha_: f64,
    /// Minus the mean squared leave-one-out error at `alpha_` (higher is better), learned by
    /// `fit`.
    pub best_score_: f64,
    ridge: Ridge,
}

impl Default for RidgeCV {
    fn default() -> Self {
        Self::new()
    }
}

/// What `RidgeCV` learns besides its ridge.
#[derive(Serialize, Deserialize)]
struct RidgeCvLearned {
    alpha_: f64,
    /// NaN with one row (no leave-one-out error), written as `null`.
    #[serde(deserialize_with = "crate::metadata::dataset::stats::nan_if_null")]
    best_score_: f64,
    ridge: Value,
}

impl RidgeCV {
    /// The alphas 0.1, 1 and 10, with an intercept.
    pub fn new() -> Self {
        Self {
            params: RidgeCvParams {
                alphas: vec![0.1, 1.0, 10.0],
                fit_intercept: true,
            },
            alpha_: f64::NAN,
            best_score_: f64::NAN,
            ridge: Ridge::new(),
        }
    }

    /// The alphas to try, each above 0. Default `[0.1, 1.0, 10.0]`.
    #[track_caller]
    pub fn alphas(mut self, alphas: impl IntoIterator<Item = f64>) -> Self {
        self.params.alphas = alphas.into_iter().collect();
        self.params.check().or_fatal();
        self
    }

    /// `true` (the default) learns a constant term, never penalized.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.params.fit_intercept = fit_intercept;
        self
    }

    /// The coefficients of the ridge at `alpha_`, in the order of `feature_names_in_()`.
    pub fn coef_(&self) -> &[f64] {
        &self.ridge.coef_
    }

    /// The constant term of the ridge at `alpha_`.
    pub fn intercept_(&self) -> f64 {
        self.ridge.intercept_
    }

    /// The feature columns `fit` saw.
    pub fn feature_names_in_(&self) -> &[String] {
        &self.ridge.feature_names_in_
    }
}

impl Model for RidgeCV {
    fn target(&self) -> Option<&str> {
        self.ridge.target()
    }

    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let errors: Vec<f64> = gcv_errors(
            dataset,
            target,
            &self.params.alphas,
            self.params.fit_intercept,
        )?;
        // The first of the lowest, as scikit-learn keeps a score only when it is higher.
        let scores: Vec<f64> = errors.iter().map(|e| -e).collect();
        let best: usize = crate::models::first_best(&scores);
        (self.alpha_, self.best_score_) = (self.params.alphas[best], -errors[best]);
        self.ridge = Ridge::new()
            .alpha(self.alpha_)
            .fit_intercept(self.params.fit_intercept);
        self.ridge.try_train(dataset, target)
    }

    fn params(&self) -> Value {
        serde_json::to_value(&self.params).unwrap_or_default()
    }

    fn learned(&self) -> Value {
        serde_json::to_value(RidgeCvLearned {
            alpha_: self.alpha_,
            best_score_: self.best_score_,
            ridge: self.ridge.learned(),
        })
        .unwrap_or_default()
    }

    fn try_load(&mut self, learned: Value, weights: &[u8], target: &str) -> Result<(), ModelError> {
        let l: RidgeCvLearned = serde_json::from_value(learned)?;
        if !(l.alpha_.is_finite() && l.alpha_ > 0.0) {
            return Err(crate::models::bad_learned(format!(
                "alpha_ {} is not a number above 0",
                l.alpha_
            )));
        }
        let mut ridge: Ridge = Ridge::new().fit_intercept(self.params.fit_intercept);
        ridge.params.alpha = l.alpha_;
        ridge.try_load(l.ridge, weights, target)?;
        (self.alpha_, self.best_score_, self.ridge) = (l.alpha_, l.best_score_, ridge);
        Ok(())
    }

    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        let params: RidgeCvParams = serde_json::from_value(params)?;
        params.check()?;
        self.params = params;
        Ok(())
    }

    fn try_evaluate(
        &self,
        dataset: &Dataset,
        target: &str,
        scoring: &str,
    ) -> Result<f64, ModelError> {
        crate::models::evaluate_regressor(self, dataset, target, scoring)
    }

    fn try_explain(
        &self,
        dataset: &Dataset,
        background: Option<&Dataset>,
    ) -> Result<Explanation, ModelError> {
        self.ridge.try_explain(dataset, background)
    }

    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        crate::models::predict_regressor(self, dataset, method)
    }

    fn run(&self) -> Option<&CachedRun> {
        self.ridge.run()
    }

    fn set_run(&mut self, run: Option<CachedRun>) {
        self.ridge.set_run(run);
    }

    fn loss_curve(&self) -> Option<Vec<f64>> {
        self.ridge.loss_curve()
    }
}

impl Regressor for RidgeCV {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        if self.ridge.target.is_none() {
            return Err(ModelError::NotFitted { model: "RidgeCV" });
        }
        self.ridge.try_predict(dataset)
    }
}

/// `RidgeClassifier`'s settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RidgeClassifierParams {
    alpha: f64,
    fit_intercept: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    class_weight: Option<ClassWeight>,
}

impl RidgeClassifierParams {
    /// The rules of every setter, for a search or a loaded file.
    fn check(&self) -> Result<(), ModelError> {
        at_least_zero("alpha", self.alpha)?;
        self.class_weight
            .as_ref()
            .map_or(Ok(()), |w| w.check(false))
    }
}

/// What `RidgeClassifier` learns, as the model cache stores it.
#[derive(Serialize, Deserialize)]
struct RidgeClassifierLearned {
    classes_: Vec<String>,
    coef_: Vec<Vec<f64>>,
    intercept_: Vec<f64>,
    feature_names_in_: Vec<String>,
    /// The target's type, so `predict` gives labels of that type.
    dtype: DataType,
}

/// The weighted sums of one pass over the rows, each feature minus its weighted mean: Σw, Σw·x,
/// Σw·xxᵀ, and for each class Σw and Σw·x.
struct ClassSums {
    total: f64,
    x: Vec<f64>,
    gram: Mat<f64>,
    class_total: Vec<f64>,
    class_x: Vec<Vec<f64>>,
}

/// Fits a [`RidgeClassifier`]: the target as +1 for a class and −1 for the others (one column
/// for `classes_[1]` with two classes), and one Ridge per column over one weighted XᵀX.
fn fit_ridge_classifier(
    params: &RidgeClassifierParams,
    dataset: &Dataset,
    target: &str,
    sample_weight: Option<&[f32]>,
) -> Result<RidgeClassifierLearned, ModelError> {
    let (classes, codes): (Vec<String>, Series) = label_target(dataset, target)?;
    let y: Vec<u32> = codes.f64()?.into_no_null_iter().map(|c| c as u32).collect();
    let code_sum: f64 = y.iter().map(|&c| f64::from(c)).sum();
    let matrix: DesignMatrix = DesignMatrix::try_with_target(dataset, target, codes, code_sum)?;
    let of_class: Vec<f64> = match &params.class_weight {
        Some(class_weight) => class_weight.exact(&classes, &y, None)?,
        None => vec![1.0; classes.len()],
    };
    let weight =
        |i: usize| of_class[y[i] as usize] * sample_weight.map_or(1.0, |w| f64::from(w[i]));
    let (p, k): (usize, usize) = (matrix.names.len(), classes.len());
    let weighted: bool = params.class_weight.is_some() || sample_weight.is_some();
    let offset: Vec<f64> = match (params.fit_intercept, weighted) {
        (false, _) => vec![0.0; p],
        (true, false) => matrix.means().0,
        // The weighted means: centered on the plain ones, rows of weight 0 far away (1e10)
        // left Σw·xxᵀ − (Σw·x)(Σw·x)ᵀ / Σw to cancel to 0. One more pass.
        // Twice: a row of weight 0 at 1e27 puts the plain mean at 2.5e26, where the rows near
        // 1e10 lose their digits, so the first pass only lands near the weighted rows.
        (true, true) => {
            let mut center: Vec<f64> = matrix.means().0;
            for _ in 0..2 {
                let parts = matrix.fold(
                    &center,
                    false,
                    || (0.0, vec![0.0; p]),
                    |(total, x), start, part| {
                        for i in 0..part.nrows() {
                            *total += weight(start + i);
                        }
                        for (j, sum) in x.iter_mut().enumerate() {
                            *sum += col(part, j)
                                .iter()
                                .enumerate()
                                .map(|(i, v)| weight(start + i) * v)
                                .sum::<f64>();
                        }
                    },
                );
                let (mut total, mut x): (f64, Vec<f64>) = (0.0, vec![0.0; p]);
                for (t, part) in parts {
                    total += t;
                    x.iter_mut().zip(part).for_each(|(a, b)| *a += b);
                }
                let shift = |j: usize| if total > 0.0 { x[j] / total } else { 0.0 };
                center = (0..p).map(|j| center[j] + shift(j)).collect();
            }
            center
        }
    };
    let size: usize = crate::models::design::CHUNK.min(matrix.rows().max(1));
    let zero = || {
        let sums = ClassSums {
            total: 0.0,
            x: vec![0.0; p],
            gram: Mat::zeros(p, p),
            // Two at least: one class is the first of two, all −1, as in scikit-learn.
            class_total: vec![0.0; k.max(2)],
            class_x: vec![vec![0.0; p]; k.max(2)],
        };
        (sums, Mat::<f64>::zeros(size, p))
    };
    let mut all: ClassSums = zero().0;
    let block =
        |(sums, scaled): &mut (ClassSums, Mat<f64>), start: usize, part: MatRef<'_, f64>| {
            let len: usize = part.nrows();
            let w: Vec<f64> = (start..start + len).map(weight).collect();
            for (i, wi) in w.iter().enumerate() {
                sums.total += wi;
                sums.class_total[y[start + i] as usize] += wi;
            }
            for j in 0..p {
                let (values, out) = (col(part, j), &mut scaled.col_as_slice_mut(j)[..len]);
                for i in 0..len {
                    let wx: f64 = w[i] * values[i];
                    if weighted {
                        out[i] = w[i].sqrt() * values[i];
                    }
                    sums.x[j] += wx;
                    sums.class_x[y[start + i] as usize][j] += wx;
                }
            }
            // Every weight 1: √1 · x is x, so the block itself, not a copy (the same bits).
            let rows = if weighted {
                scaled.as_ref().subrows(0, len)
            } else {
                part
            };
            // The lower half: the Gram is symmetric, and its mirror below is one small copy.
            let full: BlockStructure = BlockStructure::Rectangular;
            triangular::matmul(
                sums.gram.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Add,
                rows.transpose(),
                full,
                rows,
                full,
                1.0,
                Par::Seq,
            );
        };
    matrix.fold_each(&offset, false, zero, block, |(part, _)| {
        all.total += part.total;
        all.gram += part.gram;
        all.x.iter_mut().zip(&part.x).for_each(|(a, b)| *a += b);
        all.class_total
            .iter_mut()
            .zip(&part.class_total)
            .for_each(|(a, b)| *a += b);
        for (a, b) in all.class_x.iter_mut().zip(&part.class_x) {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
    });
    for j in 0..p {
        for i in 0..j {
            all.gram[(i, j)] = all.gram[(j, i)];
        }
    }
    if all.total <= 0.0 {
        return Err(ModelError::InvalidSetting {
            setting: "sample_weight",
            value: "a total of 0".into(),
            expected: "weights whose total is above 0",
        });
    }
    // Centered on the weighted means: Σw(x − x̄)(x − x̄)ᵀ = Σw·xxᵀ − (Σw·x)(Σw·x)ᵀ / Σw.
    let shift: Vec<f64> = all.x.iter().map(|s| s / all.total).collect();
    if params.fit_intercept {
        for a in 0..p {
            for b in 0..p {
                all.gram[(a, b)] -= all.x[a] * shift[b];
            }
        }
    }
    let outputs: Vec<usize> = if k <= 2 { vec![1] } else { (0..k).collect() };
    let (mut coef_, mut intercept_): (Vec<Vec<f64>>, Vec<f64>) = (Vec::new(), Vec::new());
    for c in outputs {
        // Σw(x − x̄)(y − ȳ) with y = ±1: 2·Σ_c w·x − (1 + ȳ)·Σw·x, and 1 + ȳ = 2·Σ_c w / Σw.
        let share: f64 = if params.fit_intercept {
            2.0 * all.class_total[c] / all.total
        } else {
            1.0
        };
        let v: Mat<f64> = Mat::from_fn(p, 1, |j, _| 2.0 * all.class_x[c][j] - share * all.x[j]);
        let w: Vec<f64> = solve(all.gram.clone(), &v, params.alpha, matrix.rows(), 0.0)?.coef;
        intercept_.push(if params.fit_intercept {
            let x_mean = |j: usize| offset[j] + shift[j];
            share - 1.0 - (0..p).map(|j| x_mean(j) * w[j]).sum::<f64>()
        } else {
            0.0
        });
        coef_.push(w);
    }
    Ok(RidgeClassifierLearned {
        classes_: classes,
        coef_,
        intercept_,
        feature_names_in_: matrix.names,
        dtype: dataset.column(target)?.dtype().clone(),
    })
}

/// A classifier from Ridge regression: scikit-learn's `RidgeClassifier`. Each class becomes a
/// target of +1 for its rows and −1 for the others, a [`Ridge`] fits each target (one for
/// `classes_[1]` with two classes), and a row goes to the class with the highest score. Fast
/// and steady with many correlated features; a common stacking and baseline model.
///
/// Like scikit-learn it gives scores, not probabilities: [`RidgeClassifier::decision_function`]
/// gives them, and `predict_proba` returns [`ModelError::NoProbabilities`]. The `"roc_auc"`
/// scorer uses the scores, as scikit-learn's does.
///
/// `fit` costs one pass over the rows for a weighted XᵀX and every class's Xᵀy, then one small
/// solve per class (scikit-learn's `solver="cholesky"`, its default on dense data). `fit` with
/// row weights (scikit-learn's `sample_weight`) is [`Model::try_train_weighted`], as for the
/// trees.
///
/// scikit-learn settings with no setter: `solver`, `max_iter`, `tol` and `random_state` (one
/// exact solve here; they only change the iterative solvers), `copy_X`. Not yet: `positive`.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!(
///         "x1" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
///         "x2" => [2.5, 1.0, 3.5, 2.0, 6.0, 4.5, 7.5, 5.0, 9.0, 8.5],
///         "y" => ["a", "a", "b", "a", "b", "c", "b", "c", "c", "c"],
///     )
///     .unwrap(),
///     "",
/// );
/// let mut model = RidgeClassifier::new().alpha(0.5);
/// model.fit(&ds, "y");
/// assert_eq!(model.classes_, ["a", "b", "c"]);
/// assert!((model.coef_[1][1] - 0.397_428_676_161_610_8).abs() < 1e-12);
/// assert!((model.intercept_[2] + 1.552_780_981_501_846_3).abs() < 1e-12);
/// assert_eq!(model.score(&ds, "y"), 0.9);
/// assert_eq!(model.decision_function(&ds).columns(), ["a", "b", "c"]);
///
/// // A rare class that counts as much as a frequent one:
/// let mut balanced = RidgeClassifier::new().class_weight("balanced");
/// balanced.fit(&ds, "y");
/// assert!((balanced.intercept_[0] - 1.033_218_525_030_272_6).abs() < 1e-12);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.linear_model import RidgeClassifier
/// ds = pd.DataFrame({
///     "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
///     "x2": [2.5, 1.0, 3.5, 2.0, 6.0, 4.5, 7.5, 5.0, 9.0, 8.5],
///     "y": ["a", "a", "b", "a", "b", "c", "b", "c", "c", "c"],
/// })
/// X = ds[["x1", "x2"]]
/// model = RidgeClassifier(alpha=0.5).fit(X, ds["y"])
/// assert model.classes_.tolist() == ["a", "b", "c"]
/// assert abs(model.coef_[1][1] - 0.3974286761616108) < 1e-12
/// assert abs(model.intercept_[2] + 1.5527809815018463) < 1e-12
/// assert model.score(X, ds["y"]) == 0.9
/// assert model.decision_function(X).shape == (10, 3)
///
/// balanced = RidgeClassifier(class_weight="balanced").fit(X, ds["y"])
/// assert abs(balanced.intercept_[0] - 1.0332185250302726) < 1e-12
/// ```
#[derive(Debug, Clone)]
pub struct RidgeClassifier {
    params: RidgeClassifierParams,
    /// The classes `fit` saw, sorted.
    pub classes_: Vec<String>,
    /// The coefficients, in the order of `feature_names_in_`: one row for `classes_[1]` with
    /// two classes, one row per class with more.
    pub coef_: Vec<Vec<f64>>,
    /// The constant term of each row of `coef_` (0 with `fit_intercept(false)`).
    pub intercept_: Vec<f64>,
    /// The feature columns `fit` saw.
    pub feature_names_in_: Vec<String>,
    /// How many features `fit` saw.
    pub n_features_in_: usize,
    dtype: Option<DataType>,
    target: Option<String>,
    run: Option<CachedRun>,
}

impl Default for RidgeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl RidgeClassifier {
    /// `alpha = 1`, an intercept, every class weighing the same.
    pub fn new() -> Self {
        Self {
            params: RidgeClassifierParams {
                alpha: 1.0,
                fit_intercept: true,
                class_weight: None,
            },
            classes_: Vec::new(),
            coef_: Vec::new(),
            intercept_: Vec::new(),
            feature_names_in_: Vec::new(),
            n_features_in_: 0,
            dtype: None,
            target: None,
            run: None,
        }
    }

    /// The strength of the L2 penalty, on [`Ridge`]'s scale: 0 or more, larger is stronger.
    /// Default 1.
    #[track_caller]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.params.alpha = alpha;
        self.params.check().or_fatal();
        self
    }

    /// `true` (the default) learns a constant term, never penalized.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.params.fit_intercept = fit_intercept;
        self
    }

    /// How much each class counts ([`ClassWeight`]): `"balanced"`, or pairs such as
    /// `[("yes", 5.0)]`. Default: every class the same.
    #[track_caller]
    pub fn class_weight(mut self, class_weight: impl Into<ClassWeight>) -> Self {
        self.params.class_weight = Some(class_weight.into().checked(false));
        self
    }

    /// The score of each row for each row of `coef_`, one column each, named after its class
    /// (one column, `classes_[1]`, with two classes): scikit-learn's `decision_function`. A
    /// row goes to the class with the highest score (with two classes: to `classes_[1]` above
    /// 0).
    #[track_caller]
    pub fn decision_function(&self, dataset: &Dataset) -> Dataset {
        self.try_decision_function(dataset).or_fatal()
    }

    /// [`RidgeClassifier::decision_function`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// [`ModelError::NotFitted`] before `fit`, and a missing or non-number feature column.
    pub fn try_decision_function(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        let z: Vec<Vec<f64>> = self.decision(dataset)?;
        // One column: the last class (`classes_[1]`, or the only class of a one-class fit).
        let names: &[String] = if z.len() == 1 {
            &self.classes_[self.classes_.len().saturating_sub(1)..]
        } else {
            &self.classes_
        };
        let columns: Vec<Column> = names
            .iter()
            .zip(z)
            .map(|(class, scores)| Series::new(class.into(), scores).into())
            .collect();
        Ok(dataset.reshaped(DataFrame::new_infer_height(columns)?, |_| false))
    }

    fn decision(&self, dataset: &Dataset) -> Result<Vec<Vec<f64>>, ModelError> {
        if self.target.is_none() {
            return Err(ModelError::NotFitted {
                model: "RidgeClassifier",
            });
        }
        let coef: Vec<&[f64]> = self.coef_.iter().map(Vec::as_slice).collect();
        scores(dataset, &self.feature_names_in_, &coef, &self.intercept_)
    }

    fn set_learned(&mut self, l: RidgeClassifierLearned, target: &str) {
        self.n_features_in_ = l.feature_names_in_.len();
        (self.classes_, self.coef_, self.intercept_) = (l.classes_, l.coef_, l.intercept_);
        (self.feature_names_in_, self.dtype) = (l.feature_names_in_, Some(l.dtype));
        self.target = Some(target.into());
    }
}

impl Model for RidgeClassifier {
    fn target(&self) -> Option<&str> {
        self.target.as_deref()
    }

    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let learned: RidgeClassifierLearned =
            fit_ridge_classifier(&self.params, dataset, target, None)?;
        self.set_learned(learned, target);
        Ok(())
    }

    fn try_train_weighted(
        &mut self,
        dataset: &Dataset,
        target: &str,
        weights: &[f32],
    ) -> Option<Result<(), ModelError>> {
        if let Err(error) = crate::models::check_weights(dataset, weights) {
            return Some(Err(error));
        }
        let fitted = fit_ridge_classifier(&self.params, dataset, target, Some(weights));
        Some(fitted.map(|learned| self.set_learned(learned, target)))
    }

    fn params(&self) -> Value {
        serde_json::to_value(&self.params).unwrap_or_default()
    }

    fn learned(&self) -> Value {
        serde_json::to_value(RidgeClassifierLearned {
            classes_: self.classes_.clone(),
            coef_: self.coef_.clone(),
            intercept_: self.intercept_.clone(),
            feature_names_in_: self.feature_names_in_.clone(),
            dtype: self.dtype.clone().unwrap_or(DataType::String),
        })
        .unwrap_or_default()
    }

    fn try_load(&mut self, learned: Value, _: &[u8], target: &str) -> Result<(), ModelError> {
        let l: RidgeClassifierLearned = serde_json::from_value(learned)?;
        let outputs: usize = if l.classes_.len() <= 2 {
            1
        } else {
            l.classes_.len()
        };
        let features: usize = l.feature_names_in_.len();
        if l.classes_.is_empty()
            || features == 0
            || l.coef_.len() != outputs
            || l.intercept_.len() != outputs
            || l.coef_.iter().any(|row| row.len() != features)
        {
            return Err(bad_learned(format!(
                "{} classes, {} coefficient rows and {} intercepts for {features} features",
                l.classes_.len(),
                l.coef_.len(),
                l.intercept_.len()
            )));
        }
        self.set_learned(l, target);
        Ok(())
    }

    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        let params: RidgeClassifierParams = serde_json::from_value(params)?;
        params.check()?;
        self.params = params;
        Ok(())
    }

    fn try_evaluate(
        &self,
        dataset: &Dataset,
        target: &str,
        scoring: &str,
    ) -> Result<f64, ModelError> {
        crate::models::evaluate_classifier(self, dataset, target, scoring)
    }

    fn try_explain(
        &self,
        dataset: &Dataset,
        background: Option<&Dataset>,
    ) -> Result<Explanation, ModelError> {
        let coef: Vec<&[f64]> = self.coef_.iter().map(Vec::as_slice).collect();
        of_lines(
            self.name(),
            &self.feature_names_in_,
            (&coef, &self.intercept_),
            &self.classes_,
            dataset,
            background,
        )
    }

    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        match method {
            "decision_function" => self.try_decision_function(dataset),
            _ => crate::models::predict_classifier(self, dataset, method),
        }
    }

    fn is_classifier(&self) -> bool {
        true
    }

    fn has_predict_proba(&self) -> bool {
        false
    }

    fn run(&self) -> Option<&CachedRun> {
        self.run.as_ref()
    }

    fn set_run(&mut self, run: Option<CachedRun>) {
        self.run = run;
    }
}

impl Classifier for RidgeClassifier {
    /// `classes_[1]` where the score is above 0 with two classes, else the class with the
    /// highest score (the first one on a tie), like scikit-learn.
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        let z: Vec<Vec<f64>> = self.decision(dataset)?;
        // A one-class fit predicts its class, as scikit-learn does.
        let last: IdxSize = self.classes_.len().saturating_sub(1) as IdxSize;
        let picks: Vec<IdxSize> = (0..dataset.height())
            .map(|i| match z.as_slice() {
                [only] => IdxSize::from(only[i] > 0.0).min(last),
                _ => (1..z.len()).fold(0, |best, k| if z[k][i] > z[best][i] { k } else { best })
                    as IdxSize,
            })
            .collect();
        let dtype: &DataType = self.dtype.as_ref().unwrap_or(&DataType::String);
        let labels: Series = class_labels(
            self.target.as_deref().unwrap_or_default(),
            &self.classes_,
            dtype,
        )?;
        Ok(labels.take(&IdxCa::from_vec("".into(), picks))?)
    }

    fn try_predict_proba(&self, _: &Dataset) -> Result<Dataset, ModelError> {
        Err(ModelError::NoProbabilities {
            model: "RidgeClassifier",
        })
    }

    /// The accuracy, which the cache records alone: there is no probability for a log loss.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        let y: &Series = dataset.column(target)?.as_materialized_series();
        let accuracy: f64 = crate::metrics::try_accuracy_score(y, &self.try_predict(dataset)?)?;
        crate::metadata::models::score(
            self,
            dataset,
            target,
            IndexMap::from([("accuracy".to_string(), accuracy)]),
        );
        Ok(accuracy)
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;

    #[test]
    fn a_nonnegative_solve_past_the_floats_gives_way_to_coordinate_descent() {
        // A Cholesky of 1e-300 works, but 1e300 over it is inf: no coefficient of inf.
        let (g, v): (Mat<f64>, Mat<f64>) = (
            Mat::from_fn(1, 1, |_, _| 1e-300),
            Mat::from_fn(1, 1, |_, _| 1e300),
        );
        assert!(nonnegative(&g, &v, 1e-308).is_none());
        // Two such features, one of them pushed below 0: the solve still leaves the floats.
        let g: Mat<f64> = Mat::from_fn(2, 2, |i, k| if i == k { 1e-300 } else { 0.0 });
        let v: Mat<f64> = Mat::from_fn(2, 1, |i, _| if i == 0 { -1e300 } else { 1e300 });
        assert!(nonnegative(&g, &v, 1e-308).is_none());
    }

    /// 8 rows; `a` and `b` are one-hot columns of one category column, so a + b = 1.
    fn data() -> Dataset {
        Dataset::new(
            df!(
                "x1" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "x2" => [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 9.5],
                "a" => [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                "b" => [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
                "y" => [3.1, 4.2, 7.9, 8.1, 12.2, 12.8, 15.9, 19.3],
            )
            .unwrap(),
            "",
        )
    }

    /// `x1`, `x2` and `y` only.
    fn plain() -> Dataset {
        data().drop(&["a", "b"])
    }

    fn fitted<M: Model>(mut model: M, ds: &Dataset) -> M {
        model.fit(ds, "y");
        model
    }

    /// `coef` and `intercept` against scikit-learn 1.9.1 on the same data.
    fn assert_fit(
        coef: &[f64],
        intercept: f64,
        expected: &[f64],
        expected_intercept: f64,
        eps: f64,
    ) {
        for (got, want) in coef.iter().zip(expected) {
            assert!((got - want).abs() < eps, "coef {coef:?}, want {expected:?}");
        }
        assert!(
            (intercept - expected_intercept).abs() < eps,
            "intercept {intercept}"
        );
    }

    #[test]
    fn the_rank_cutoff_is_scikit_learn_s_tol() {
        // A tiny z predicts y exactly; its singular value is 5e-7 of x's, below the default
        // tol of 1e-6, so scikit-learn 1.9 drops it (rank 1, coefficient 0) and keeps it at
        // tol 1e-12 (rank 2, coefficient 2e6).
        let rows = |v: [f64; 4]| v.repeat(4);
        let ds: Dataset = Dataset::new(
            df!(
                "x" => rows([1.0, -1.0, 1.0, -1.0]),
                "z" => rows([5e-7, 5e-7, -5e-7, -5e-7]),
                "y" => rows([1.0, 1.0, -1.0, -1.0]),
            )
            .unwrap(),
            "",
        );
        let mut plain: LinearRegression = LinearRegression::new();
        plain.fit(&ds, "y");
        assert_eq!((plain.rank_, plain.coef_[1]), (Some(1), 0.0));
        let mut fine: LinearRegression = LinearRegression::new().tol(1e-12);
        fine.fit(&ds, "y");
        assert_eq!(fine.rank_, Some(2));
        assert!(
            (fine.coef_[1] / 2e6 - 1.0).abs() < 1e-3,
            "{}",
            fine.coef_[1]
        );
        let tried = std::panic::catch_unwind(|| LinearRegression::new().tol(-1.0));
        assert!(
            tried
                .unwrap_err()
                .downcast_ref::<String>()
                .is_some_and(|m| m.contains("tol"))
        );
    }

    #[test]
    fn least_squares_and_ridge_match_scikit_learn() {
        let x: Dataset = plain();
        let ols: LinearRegression = fitted(LinearRegression::new(), &x);
        assert_fit(
            &ols.coef_,
            ols.intercept_,
            &[1.4180206378986875, 0.7656285178236396],
            0.3718198874296412,
            1e-9,
        );
        assert!((ols.score(&x, "y") - 0.9972840488307306).abs() < 1e-12);
        assert_eq!(ols.rank_, Some(2));
        let singular: Vec<f64> = ols.singular_.clone().unwrap();
        assert!((singular[0] - 9.929242295586475).abs() < 1e-9);
        assert!((singular[1] - 1.8381777486240647).abs() < 1e-9);
        assert_eq!((ols.n_iter_, ols.dual_gap_), (None, None));

        // Ridge() has alpha = 1, on Ridge's own scale.
        let ridge: Ridge = fitted(Ridge::new(), &x);
        assert_fit(
            &ridge.coef_,
            ridge.intercept_,
            &[1.3018487997133628, 0.8421497671085648],
            0.5263346470798993,
            1e-9,
        );
        assert_eq!(ridge.rank_, None);
        // Ridge(positive=True) runs L-BFGS in scikit-learn, coordinate descent here.
        let positive: Ridge = fitted(Ridge::new().positive(true).tol(1e-10), &x);
        assert_fit(
            &positive.coef_,
            positive.intercept_,
            &[1.3018491888733943, 0.8421500546440217],
            0.5263315120953713,
            1e-5,
        );

        let origin: LinearRegression = fitted(LinearRegression::new().fit_intercept(false), &x);
        assert_fit(
            &origin.coef_,
            origin.intercept_,
            &[1.4998620478234215, 0.7505824647455558],
            0.0,
            1e-9,
        );
    }

    #[test]
    fn lasso_elastic_net_and_positive_match_scikit_learn() {
        let x: Dataset = plain();
        // The defaults: alpha = 1, and l1_ratio = 0.5 for ElasticNet, with the same rounds.
        let lasso: Lasso = fitted(Lasso::new(), &x);
        assert_fit(
            &lasso.coef_,
            lasso.intercept_,
            &[1.1012780672523725, 0.8791495629965872],
            1.250841425443248,
            1e-9,
        );
        assert_eq!(lasso.n_iter_, Some(52));
        assert!((lasso.dual_gap_.unwrap() - 0.0005397494157759475).abs() < 1e-9);
        let enet: ElasticNet = fitted(ElasticNet::new(), &x);
        assert_fit(
            &enet.coef_,
            enet.intercept_,
            &[1.037089606366662, 0.9336169755131772],
            1.2775650766928557,
            1e-9,
        );
        assert_eq!(enet.n_iter_, Some(29));
        let tight: ElasticNet = fitted(ElasticNet::new().tol(1e-12), &x);
        assert_fit(
            &tight.coef_,
            tight.intercept_,
            &[1.0368601387076686, 0.9337846763523829],
            1.2777906208696486,
            1e-9,
        );

        let small: Lasso = fitted(Lasso::new().alpha(0.5).tol(1e-12), &x);
        assert_fit(
            &small.coef_,
            small.intercept_,
            &[1.2592964352794886, 0.8226641650973867],
            0.811594746711128,
            1e-9,
        );
        // The default tol stops where scikit-learn stops, after the same 51 rounds.
        let early: Lasso = fitted(Lasso::new().alpha(0.5), &x);
        assert_fit(
            &early.coef_,
            early.intercept_,
            &[1.2600571154247946, 0.8220711596271534],
            0.8110255248827478,
            1e-9,
        );
        assert_eq!(early.n_iter_, Some(51));
        assert!((early.dual_gap_.unwrap() - 0.0006655559327843896).abs() < 1e-9);

        let mixed: ElasticNet = fitted(ElasticNet::new().alpha(0.5).l1_ratio(0.3).tol(1e-12), &x);
        assert_fit(
            &mixed.coef_,
            mixed.intercept_,
            &[1.1494995829897572, 0.9123512017561103],
            0.8740617180948114,
            1e-9,
        );
        let origin: Lasso = fitted(Lasso::new().alpha(0.5).tol(1e-12).fit_intercept(false), &x);
        assert_fit(
            &origin.coef_,
            origin.intercept_,
            &[1.4379368486012722, 0.7898221949346386],
            0.0,
            1e-9,
        );

        // `-x2` wants a negative coefficient; `positive` holds it at 0.
        let flipped: Dataset = Dataset::new(
            df!(
                "x1" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "neg" => [-2.0, -1.0, -4.0, -3.0, -6.0, -5.0, -8.0, -9.5],
                "y" => [3.1, 4.2, 7.9, 8.1, 12.2, 12.8, 15.9, 19.3],
            )
            .unwrap(),
            "",
        );
        let nnls: LinearRegression = fitted(LinearRegression::new().positive(true), &flipped);
        assert_fit(
            &nnls.coef_,
            nnls.intercept_,
            &[2.270238095238096, 0.0],
            0.22142857142856798,
            1e-9,
        );
        // Tiny features: scikit-learn's nnls gives coef_ [1e8]. The stop test once stopped
        // at 0 rounds here, with coef_ [0].
        let tiny: Dataset = Dataset::new(
            df!("x" => [1e-8, 2e-8, 3e-8, 4e-8], "y" => [1.0, 2.0, 3.0, 4.0]).unwrap(),
            "",
        );
        let tiny: LinearRegression = fitted(LinearRegression::new().positive(true), &tiny);
        assert!(
            (tiny.coef_[0] / 1e8 - 1.0).abs() < 1e-9 && tiny.intercept_.abs() < 1e-6,
            "{:?} {}",
            tiny.coef_,
            tiny.intercept_
        );
        let positive_enet: ElasticNet = fitted(
            ElasticNet::new()
                .alpha(0.5)
                .l1_ratio(0.3)
                .tol(1e-12)
                .positive(true),
            &flipped,
        );
        assert_fit(
            &positive_enet.coef_,
            positive_enet.intercept_,
            &[2.1015625, 0.0],
            0.98046875,
            1e-9,
        );
    }

    #[test]
    fn random_selection_and_warm_start_reach_the_same_answer() {
        let x: Dataset = plain();
        let random: Lasso = fitted(Lasso::new().alpha(0.5).tol(1e-12).selection("random"), &x);
        assert_fit(
            &random.coef_,
            random.intercept_,
            &[1.2592964352794886, 0.8226641650973867],
            0.811594746711128,
            1e-8,
        );

        let mut warm: Lasso = Lasso::new().alpha(0.5).tol(1e-12).warm_start(true);
        warm.fit(&x, "y");
        let cold_rounds: usize = warm.n_iter_.unwrap();
        warm.fit(&x, "y");
        assert!(
            warm.n_iter_.unwrap() < cold_rounds,
            "a warm start begins at the answer"
        );
    }

    #[test]
    fn collinear_one_hot_columns_get_the_minimum_norm_answer() {
        let ds: Dataset = data().drop(&["x2"]);
        let ols: LinearRegression = fitted(LinearRegression::new(), &ds);
        assert_eq!(ols.feature_names_in_, ["x1", "a", "b"]);
        assert_eq!((ols.n_features_in_, ols.rank_), (3, Some(2)));
        assert_fit(
            &ols.coef_,
            ols.intercept_,
            &[2.3126666666666673, 0.29700000000000004, -0.2970000000000001],
            0.03049999999999642,
            1e-9,
        );
        let ridge: Ridge = fitted(Ridge::new(), &ds);
        assert_fit(
            &ridge.coef_,
            ridge.intercept_,
            &[2.24492385786802, 0.1969543147208121, -0.1969543147208121],
            0.3353426395939092,
            1e-9,
        );
    }

    #[test]
    fn errors_name_the_problem() {
        let fit = |ds: Dataset| {
            LinearRegression::new()
                .try_train(&ds, "y")
                .unwrap_err()
                .to_string()
        };
        let text: Dataset = Dataset::new(df!("s" => ["a", "b"], "y" => [1.0, 2.0]).unwrap(), "");
        assert!(fit(text).starts_with("feature 's' is str, not a number"));
        let nulls: Dataset = Dataset::new(
            df!("x" => [Some(1.0), None], "y" => [1.0, 2.0]).unwrap(),
            "",
        );
        assert!(fit(nulls).starts_with("feature 'x' has 1 null:"));
        let nan: Dataset =
            Dataset::new(df!("x" => [1.0, f64::NAN], "y" => [1.0, 2.0]).unwrap(), "");
        assert!(fit(nan).starts_with("column 'x' has NaN"));
        let alone: Dataset = Dataset::new(df!("y" => [1.0, 2.0]).unwrap(), "");
        assert!(fit(alone).starts_with("the dataset has no feature columns"));

        let ds: Dataset = data();
        assert!(matches!(
            LinearRegression::new().try_predict(&ds),
            Err(ModelError::NotFitted {
                model: "LinearRegression"
            })
        ));
        assert!(matches!(
            Ridge::new().try_predict(&ds),
            Err(ModelError::NotFitted { model: "Ridge" })
        ));
        let model: LinearRegression = fitted(LinearRegression::new(), &ds);
        assert!(model.try_predict(&ds.drop(&["x1"])).is_err_and(
            |e| matches!(e, ModelError::MissingFeature { column, .. } if column == "x1")
        ));

        // `predict` checks its features through its output: a 0 coefficient still shows them.
        let frame = |noise: f64| {
            Dataset::new(
                df!("x" => [1.0, 2.0, 3.0, 4.0], "noise" => [0.3, -0.1, 0.2, noise], "y" => [3.0, 5.0, 7.0, 9.0]).unwrap(),
                "",
            )
        };
        let lasso: Lasso = fitted(Lasso::new().alpha(0.5), &frame(-0.4));
        assert_eq!(lasso.coef_[1], 0.0);
        for bad in [f64::INFINITY, f64::NAN] {
            let error: String = lasso.try_predict(&frame(bad)).unwrap_err().to_string();
            assert!(error.starts_with("column 'noise' has NaN"), "{error}");
        }
    }

    #[test]
    #[should_panic(expected = "l1_ratio = 2 is not valid")]
    fn a_bad_setting_panics_at_the_setter() {
        let _ = ElasticNet::new().l1_ratio(2.0);
    }

    /// Each model takes its own settings by name only, as scikit-learn's `set_params` does:
    /// a grid search can't give Ridge an `l1_ratio`.
    #[test]
    fn each_model_takes_only_its_own_settings() {
        let mut ridge: Ridge = Ridge::new();
        assert_eq!(
            ridge.params(),
            serde_json::json!({"alpha": 1.0, "fit_intercept": true, "positive": false, "max_iter": null, "tol": 1e-4})
        );
        let mut with_l1 = ridge.params();
        with_l1["l1_ratio"] = serde_json::json!(0.5);
        assert!(ridge.try_set_params(with_l1).is_err_and(|e| {
            format!("{e:?}")
                .starts_with(r#"Learned(Error("unknown field `l1_ratio`, expected one o"#)
        }));
        assert_eq!(
            LinearRegression::new().params(),
            serde_json::json!({"fit_intercept": true, "positive": false, "tol": 1e-6})
        );
        assert!(Lasso::new().params().get("l1_ratio").is_none());
        assert_eq!(ElasticNet::new().params()["l1_ratio"], 0.5);
        assert_eq!(
            (Lasso::new().name(), ElasticNet::new().name()),
            ("Lasso", "ElasticNet")
        );
    }

    #[test]
    fn a_cached_record_of_the_wrong_shape_is_refused_and_changes_nothing() {
        let mut model: LinearRegression = LinearRegression::new();
        let learned: Value = serde_json::json!({
            "coef_": [1.0, 2.0, 3.0],
            "intercept_": 0.0,
            "feature_names_in_": ["a", "b"],
            "n_iter_": null, "dual_gap_": null, "rank_": null, "singular_": null,
        });
        let err: String = model.try_load(learned, &[], "y").unwrap_err().to_string();
        assert!(err.contains("3 coefficients for 2 features"), "{err}");
        assert!(model.coef_.is_empty());
    }
    /// scikit-learn 1.9 on `tree::tests::table()`
    /// (analysis/2026-11-18/new-features/folds-parity.py).
    #[test]
    fn ridge_cv_picks_scikit_learn_s_alpha() {
        let ds: Dataset = crate::models::tree::tests::table().drop(&["class"]);
        let cases = [
            (
                true,
                -0.8947672190197857,
                [0.25068602476592156, 0.7436144398584034, -1.24878125821263],
                1.511322900266924,
            ),
            (
                false,
                -1.1562229233804586,
                [0.26063238312672676, 0.8008715765243966, -1.1208461938537542],
                0.0,
            ),
        ];
        for (intercept, score, coef, b) in cases {
            let mut model = RidgeCV::new()
                .alphas([0.01, 1.0, 100.0, 1e4, 1e6])
                .fit_intercept(intercept);
            model.try_train(&ds, "y").unwrap();
            assert_eq!(model.alpha_, 1.0);
            assert!(
                (model.best_score_ - score).abs() < 1e-10,
                "{}",
                model.best_score_
            );
            assert!(
                model
                    .coef_()
                    .iter()
                    .zip(coef)
                    .all(|(g, w)| (g - w).abs() < 1e-10),
                "{:?}",
                model.coef_()
            );
            assert!((model.intercept_() - b).abs() < 1e-9);
        }
    }

    /// 10 rows, three classes; scikit-learn 1.9.1's `RidgeClassifier` on the same rows.
    fn classes() -> Dataset {
        Dataset::new(
            df!(
                "x1" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "x2" => [2.5, 1.0, 3.5, 2.0, 6.0, 4.5, 7.5, 5.0, 9.0, 8.5],
                "y" => ["a", "a", "b", "a", "b", "c", "b", "c", "c", "c"],
                "two" => ["no", "no", "no", "yes", "no", "yes", "no", "yes", "yes", "yes"],
            )
            .unwrap(),
            "",
        )
    }

    fn assert_rows(got: &[Vec<f64>], want: &[&[f64]]) {
        for (g, w) in got.iter().zip(want) {
            for (a, b) in g.iter().zip(*w) {
                assert!((a - b).abs() < 1e-12, "{got:?}, want {want:?}");
            }
        }
    }

    #[test]
    fn ridge_classifier_without_weights_skips_the_copy_and_keeps_the_bits() {
        // 5,000 rows: two chunks of the Gram fold. Without an intercept the weights of 1 take the
        // copy (√1 · x) and no weights the block itself: the same Gram, so the same bits.
        let n: usize = 5000;
        let x1: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 37.0).collect();
        let x2: Vec<f64> = (0..n)
            .map(|i| ((i * 104_729) % 997) as f64 / 11.0 - 40.0)
            .collect();
        let y: Vec<&str> = (0..n)
            .map(|i| ["a", "b", "c"][(i * 31 + i / 7) % 3])
            .collect();
        let ds: Dataset = Dataset::new(df!("x1" => x1, "x2" => x2, "y" => y).unwrap(), "");
        let (mut plain, mut ones) = (
            RidgeClassifier::new().fit_intercept(false),
            RidgeClassifier::new().fit_intercept(false),
        );
        plain.try_train(&ds, "y").unwrap();
        ones.try_train_weighted(&ds, "y", &vec![1.0; n])
            .unwrap()
            .unwrap();
        let bits = |m: &RidgeClassifier| {
            m.coef_
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<u64>>()
        };
        assert_eq!(bits(&plain), bits(&ones));
    }

    #[test]
    fn ridge_classifier_matches_scikit_learn() {
        let ds: Dataset = classes();
        let (three, two): (Dataset, Dataset) = (ds.drop(&["two"]), ds.drop(&["y"]));
        let mut binary = RidgeClassifier::new();
        binary.fit(&two, "two");
        assert_rows(
            &binary.coef_,
            &[&[0.522_911_051_212_937_8, -0.372_272_796_623_099]],
        );
        assert!((binary.intercept_[0] + 1.033_260_438_386_818).abs() < 1e-12);
        let scores: Dataset = binary.decision_function(&two);
        assert_eq!(scores.columns(), ["yes"]);
        assert!((scores.to_list("yes")[1] + 0.359_711_132_584_041_4).abs() < 1e-12);
        assert_eq!(binary.score(&two, "two"), 1.0);
        assert_eq!(binary.try_evaluate(&two, "two", "roc_auc").unwrap(), 1.0);
        let proba = binary.try_predict_proba(&two);
        assert!(matches!(
            proba,
            Err(ModelError::NoProbabilities {
                model: "RidgeClassifier"
            })
        ));

        let mut balanced = RidgeClassifier::new().class_weight("balanced");
        balanced.fit(&three, "y");
        assert_rows(
            &balanced.coef_,
            &[
                &[-0.046_460_745_949_303_04, -0.236_887_177_827_895_56],
                &[-0.338_100_706_959_517_66, 0.403_013_566_319_102_35],
                &[0.384_561_452_908_821, -0.166_126_388_491_207_06],
            ],
        );
        let weights: [f32; 10] = [1.0, 2.0, 1.0, 0.5, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];
        balanced
            .try_train_weighted(&three, "y", &weights)
            .unwrap()
            .unwrap();
        assert_rows(
            &balanced.coef_,
            &[
                &[-0.045_495_540_391_967_95, -0.225_674_601_522_865_4],
                &[-0.430_364_123_771_518_34, 0.526_185_236_461_254_8],
                &[0.475_859_664_163_486_13, -0.300_510_634_938_389_25],
            ],
        );
        assert!((balanced.intercept_[1] + 0.540_349_129_850_762_2).abs() < 1e-12);

        let mut plain = RidgeClassifier::new()
            .fit_intercept(false)
            .class_weight([("c", 2.0)]);
        plain.fit(&three, "y");
        assert_rows(
            &plain.coef_,
            &[
                &[-0.036_381_468_335_512_826, -0.087_022_853_228_719_04],
                &[-0.343_031_944_703_906, 0.298_866_679_120_744_16],
                &[0.286_614_982_252_943_74, -0.257_519_148_141_230_84],
            ],
        );
        assert_eq!(plain.intercept_, [0.0; 3]);

        // Through a Pipeline, as the S6E4 notebook uses it: the scores and roc_auc reach the model.
        let prep = crate::preprocess::ColumnTransformer::new().add(
            "num",
            &["x1", "x2"],
            crate::steps![crate::preprocess::StandardScaler::new()],
        );
        let mut pipe =
            crate::pipeline::Pipeline::new(prep, RidgeClassifier::new().class_weight("balanced"));
        pipe.try_train(&two, "two").unwrap();
        assert_eq!(
            pipe.try_predict_method(&two, "decision_function")
                .unwrap()
                .columns(),
            ["yes"]
        );
        assert_eq!(pipe.try_evaluate(&two, "two", "roc_auc").unwrap(), 1.0);
    }
}
