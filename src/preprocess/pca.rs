//! [`PCA`]: the directions along which the columns vary most, as new columns.

use faer::{Mat, MatRef, Side};
use polars::prelude::{Column, DataType, Expr, Field, PolarsResult, map_multiple, polars_err};
use serde::{Deserialize, Serialize};

use crate::{
    dataset::{Dataset, error::DatasetError},
    display::Figure,
    error::OrFatal,
    models::{
        ModelError,
        design::{CHUNK, DesignMatrix},
        folds::Mt19937,
        summary::ln_gamma,
    },
    preprocess::{
        Exprs, PreprocessError, Transform, all_fitted, all_or_nothing, apply, identity, no_infinity,
    },
};

/// How many components a [`PCA`] keeps: a count (`3`), a number with a point the share of the
/// variance they must pass (`0.95`), or `"mle"`, Minka's estimate from the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum NComponents {
    /// This many, 1 or more.
    Count(usize),
    /// As few as pass this share of the variance, between 0 and 1.
    Share(f64),
    /// `"mle"`.
    Name(String),
}

impl From<usize> for NComponents {
    fn from(count: usize) -> Self {
        Self::Count(count)
    }
}

/// So that a literal such as `2` works: Rust reads an untyped integer as `i32`.
impl From<i32> for NComponents {
    fn from(count: i32) -> Self {
        Self::Count(usize::try_from(count).unwrap_or(0))
    }
}

impl From<f64> for NComponents {
    fn from(share: f64) -> Self {
        Self::Share(share)
    }
}

impl From<&str> for NComponents {
    fn from(name: &str) -> Self {
        Self::Name(name.into())
    }
}

fn invalid(value: String, expected: String) -> PreprocessError {
    PreprocessError::InvalidOption {
        option: "n_components",
        value,
        expected,
    }
}

impl NComponents {
    fn check(&self) -> Result<(), PreprocessError> {
        let (ok, shown): (bool, String) = match self {
            Self::Count(count) => (*count >= 1, count.to_string()),
            Self::Share(share) => (*share > 0.0 && *share < 1.0, share.to_string()),
            Self::Name(name) => (name == "mle", name.clone()),
        };
        if ok {
            Ok(())
        } else {
            Err(invalid(
                shown,
                "a count of 1 or more, a share of the variance between 0 and 1 (0.95), or \"mle\""
                    .into(),
            ))
        }
    }

    /// How many of the components with these variances, largest first, to keep.
    fn count(
        &self,
        variance: &[f64],
        ratio: &[f64],
        rows: usize,
        columns: usize,
    ) -> Result<usize, PreprocessError> {
        match self {
            Self::Count(count) if *count > variance.len() => Err(invalid(
                count.to_string(),
                format!(
                    "1 to {}, the smaller of {rows} rows and {columns} columns",
                    variance.len()
                ),
            )),
            Self::Count(count) => Ok(*count),
            // numpy's `searchsorted(cumsum(ratio), share, side="right") + 1`.
            Self::Share(share) => {
                let passed = ratio.iter().scan(0.0, |sum, r| {
                    *sum += r;
                    Some(*sum)
                });
                Ok((passed.take_while(|sum| sum <= share).count() + 1).min(variance.len()))
            }
            Self::Name(_) if rows < columns => Err(invalid(
                "mle".into(),
                format!(
                    "a count or a share: \"mle\" needs as many rows as columns, and there are {rows} rows and {columns} columns"
                ),
            )),
            Self::Name(_) => {
                let mut best: (usize, f64) = (1, f64::NEG_INFINITY);
                for rank in 1..columns {
                    let likelihood: f64 = likelihood(variance, rank, rows as f64)?;
                    if likelihood > best.1 {
                        best = (rank, likelihood);
                    }
                }
                Ok(best.0)
            }
        }
    }
}

/// How likely it is that `rank` components made data with these variances (Minka, "Automatic
/// Choice of Dimensionality for PCA"), scikit-learn's `_assess_dimension`.
fn likelihood(variance: &[f64], rank: usize, rows: f64) -> Result<f64, PreprocessError> {
    const LEAST: f64 = 1e-15;
    if variance[rank - 1] < LEAST {
        return Ok(f64::NEG_INFINITY);
    }
    let (p, k, pi): (f64, f64, f64) = (variance.len() as f64, rank as f64, std::f64::consts::PI);
    let spheres: f64 = (0..rank)
        .map(|i| (p - i as f64) / 2.0)
        .map(|half| ln_gamma(half) - pi.ln() * half)
        .sum::<f64>()
        - k * 2f64.ln();
    let kept: f64 = -variance[..rank].iter().map(|v| v.ln()).sum::<f64>() * rows / 2.0;
    let noise: f64 = (variance[rank..].iter().sum::<f64>() / (p - k)).max(LEAST);
    let dropped: f64 = -noise.ln() * rows * (p - k) / 2.0;
    let free: f64 = p * k - k * (k + 1.0) / 2.0;
    let mut gaps: f64 = 0.0;
    for i in 0..rank {
        for j in i + 1..variance.len() {
            let gap: f64 = variance[i] - variance[j];
            if gap <= 0.0 {
                return Err(invalid("mle".into(), "a count or a share: two components have the same variance here, which \"mle\" can't rank".into()));
            }
            let other: f64 = if j < rank { variance[j] } else { noise };
            gaps += (gap * (1.0 / other - 1.0 / variance[i])).ln() + rows.ln();
        }
    }
    Ok(
        spheres + kept + dropped + (2.0 * pi).ln() * (free + k) / 2.0
            - gaps / 2.0
            - k * rows.ln() / 2.0,
    )
}

/// Turns the columns into fewer ones that keep most of their variance (principal component
/// analysis): `pca0` is the direction along which the rows differ most, `pca1` the next one at
/// a right angle to it, and so on.
///
/// Scale the columns first (`steps![StandardScaler::new(), PCA::new()]`): a column in large
/// units has a large variance, and is all that the first component shows otherwise. Missing
/// values are an error, as in scikit-learn: put a `SimpleImputer` before it.
///
/// - `n_components`: how many to keep ([`NComponents`]). The default is all of them.
/// - `whiten(true)` divides each component by its standard deviation, so all have variance 1.
///
/// [`svd_solver`](Self::svd_solver) picks how, as in scikit-learn: its `"auto"` takes the
/// covariance of tall data, and of a wide or large table with `n_components` a small count a
/// faster, approximate solver that starts from random numbers. `"full"` is always exact.
///
/// The numbers are scikit-learn's, those of the random solver too for the same `random_state`
/// (42 here, none in scikit-learn). One thing differs: a direction with no variance at all gets
/// a variance of 0, and 0 when whitened, not its rounding noise. `tol` (of scikit-learn's
/// `"arpack"`) and `power_iteration_normalizer` (it changes rounding alone) have no setter.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(
///     df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0], "y" => [2.1, 3.9, 6.2, 7.8, 10.1], "z" => [1.0, 0.0, 1.0, 0.0, 1.0]).unwrap(),
///     "",
/// );
/// let mut pca = PCA::new().n_components(2);
/// let out = pca.fit_transform(&ds);
/// assert_eq!(out.columns(), ["pca0", "pca1"]);
/// // y is about 2x, so one direction holds nearly all of the variance:
/// assert!(pca.explained_variance_ratio_[0] > 0.97);
/// assert!((pca.components_[0][1] / pca.components_[0][0] - 2.0).abs() < 0.02);
///
/// // As many as it takes to pass 95% of the variance:
/// let mut most = PCA::new().n_components(0.95);
/// most.fit(&ds);
/// assert_eq!(most.n_components_, 1);
/// ```
///
/// In a [`Pipeline`](crate::pipeline::Pipeline):
///
/// ```
/// use rusmlai::prelude::*;
/// let i: Vec<f64> = (0..50).map(f64::from).collect();
/// let ds = Dataset::new(
///     df!(
///         "a" => i.iter().map(|i| i * 7.0 % 11.0).collect::<Vec<f64>>(),
///         "b" => i.iter().map(|i| i * 5.0 % 13.0).collect::<Vec<f64>>(),
///         "y" => i.iter().map(|i| i * 7.0 % 11.0 + 2.0 * (i * 5.0 % 13.0)).collect::<Vec<f64>>(),
///     )
///     .unwrap(),
///     "",
/// );
/// let prep = ColumnTransformer::new().add("num", &["a", "b"], steps![StandardScaler::new(), PCA::new()]);
/// let mut pipe = Pipeline::new(prep, LinearRegression::new());
/// pipe.fit(&ds, "y");
/// assert_eq!(pipe.model.feature_names_in_, ["num__pca0", "num__pca1"]);
/// assert!(pipe.score(&ds, "y") > 0.999_999);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.decomposition import PCA
/// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.1, 3.9, 6.2, 7.8, 10.1], "z": [1.0, 0.0, 1.0, 0.0, 1.0]})
/// pca = PCA(n_components=2).set_output(transform="pandas")
/// out = pca.fit_transform(ds)
/// assert list(out.columns) == ["pca0", "pca1"]
/// assert pca.explained_variance_ratio_[0] > 0.97
/// assert abs(pca.components_[0, 1] / pca.components_[0, 0] - 2.0) < 0.02
///
/// most = PCA(n_components=0.95).fit(ds)
/// assert most.n_components_ == 1
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PCA {
    n_components: Option<NComponents>,
    whiten: bool,
    svd_solver: String,
    n_oversamples: usize,
    /// `None` is scikit-learn's `"auto"`.
    iterated_power: Option<usize>,
    random_state: u64,
    /// The solver `fit` took.
    solver: String,
    /// A row per component, the largest variance first: its weight for each column. The
    /// largest weight of a row is positive, as in scikit-learn (the first of equal ones).
    pub components_: Vec<Vec<f64>>,
    /// The variance of each component kept.
    pub explained_variance_: Vec<f64>,
    /// Its share of the variance of all the columns (0 when no column varies).
    pub explained_variance_ratio_: Vec<f64>,
    /// The singular value of each: √(variance × (rows − 1)).
    pub singular_values_: Vec<f64>,
    /// The mean of each column, which `transform` takes off first.
    pub mean_: Vec<f64>,
    /// The columns of the fit, in the order of `mean_` and of each row of `components_` (a
    /// list: a map would come back from a saved file sorted by name).
    pub feature_names_in_: Vec<String>,
    /// How many components `fit` kept.
    pub n_components_: usize,
    /// The rows of the fit.
    pub n_samples_: usize,
    /// The mean variance of the components left out; 0 when all are kept.
    pub noise_variance_: f64,
}

impl Default for PCA {
    fn default() -> Self {
        Self {
            n_components: None,
            whiten: false,
            svd_solver: "auto".into(),
            n_oversamples: 10,
            iterated_power: None,
            random_state: 42,
            solver: String::new(),
            components_: Vec::new(),
            explained_variance_: Vec::new(),
            explained_variance_ratio_: Vec::new(),
            singular_values_: Vec::new(),
            mean_: Vec::new(),
            feature_names_in_: Vec::new(),
            n_components_: 0,
            n_samples_: 0,
            noise_variance_: 0.0,
        }
    }
}

/// The names [`PCA::svd_solver`] takes.
const SOLVERS: [&str; 4] = ["auto", "full", "covariance_eigh", "randomized"];

impl PCA {
    /// Keeps every component, without whitening.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many components to keep: `2`, `0.95` or `"mle"` ([`NComponents`]). Default: all, the
    /// smaller of the counts of rows and columns.
    #[track_caller]
    pub fn n_components(mut self, n_components: impl Into<NComponents>) -> Self {
        let n_components: NComponents = n_components.into();
        n_components.check().or_fatal();
        self.n_components = Some(n_components);
        self
    }

    /// `true` divides each component by its standard deviation. Default `false`.
    pub fn whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }

    /// How `fit` finds the components. Default `"auto"`, scikit-learn's rule:
    ///
    /// - `"covariance_eigh"`, from the covariance: at most 1,000 columns and 10 rows or more
    ///   per column.
    /// - `"full"`, all the singular values, exactly: other tables of at most 500 rows and
    ///   columns, and any `n_components` that is no count below 80% of the smaller of the two.
    /// - `"randomized"`, only the components kept, from random numbers (Halko, Martinsson and
    ///   Tropp): the rest. The first components are close to exact; choose `"full"` where the
    ///   last digits matter.
    ///
    /// scikit-learn's `"arpack"` gives the numbers of `"full"`, so it is not here.
    ///
    /// ```
    /// use rusmlai::{polars::prelude::*, prelude::*};
    /// let values = |j: i32| (0..600).map(|i| f64::from(i * (j + 3) % 17 + i * j % 7)).collect::<Vec<f64>>();
    /// let columns: Vec<Column> = (0..80).map(|j| Column::new(format!("x{j}").into(), values(j))).collect();
    /// let ds = Dataset::new(DataFrame::new_infer_height(columns).unwrap(), "");
    /// let share = |pca: PCA| -> f64 {
    ///     let mut pca = pca.n_components(3);
    ///     pca.fit(&ds);
    ///     pca.explained_variance_ratio_[0]
    /// };
    /// let (quick, exact) = (share(PCA::new()), share(PCA::new().svd_solver("full")));
    /// assert!((quick / exact - 1.0).abs() < 1e-3);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import numpy as np
    /// import pandas as pd
    /// from sklearn.decomposition import PCA
    /// i = np.arange(600)
    /// ds = pd.DataFrame({f"x{j}": (i * (j + 3) % 17 + i * j % 7).astype(float) for j in range(80)})
    /// quick = PCA(3, random_state=42).fit(ds).explained_variance_ratio_[0]
    /// exact = PCA(3, svd_solver="full").fit(ds).explained_variance_ratio_[0]
    /// assert abs(quick / exact - 1) < 1e-3
    /// ```
    #[track_caller]
    pub fn svd_solver(mut self, svd_solver: &str) -> Self {
        self.svd_solver = svd_solver.into();
        self.check().or_fatal();
        self
    }

    /// The seed of the `"randomized"` solver. Default 42.
    #[track_caller]
    pub fn random_state(mut self, random_state: u64) -> Self {
        self.random_state = random_state;
        self.check().or_fatal();
        self
    }

    /// How many directions the `"randomized"` solver follows beyond those it keeps: more are
    /// closer to exact and slower. Default 10.
    pub fn n_oversamples(mut self, n_oversamples: usize) -> Self {
        self.n_oversamples = n_oversamples;
        self
    }

    /// How many times the `"randomized"` solver goes over the data to sharpen its directions.
    /// Not set, it is scikit-learn's `"auto"`: 7 for fewer components than 10% of the smaller
    /// of rows and columns, else 4.
    pub fn iterated_power(mut self, iterated_power: usize) -> Self {
        self.iterated_power = Some(iterated_power);
        self
    }

    /// The rules of every setter, for a saved file too.
    fn check(&self) -> Result<(), PreprocessError> {
        self.n_components
            .as_ref()
            .map_or(Ok(()), NComponents::check)?;
        if !SOLVERS.contains(&self.svd_solver.as_str()) {
            return Err(PreprocessError::InvalidOption {
                option: "svd_solver",
                value: self.svd_solver.clone(),
                expected: "\"auto\", \"full\", \"covariance_eigh\" or \"randomized\"".into(),
            });
        }
        if self.random_state > u64::from(u32::MAX) {
            return Err(PreprocessError::InvalidOption {
                option: "random_state",
                value: self.random_state.to_string(),
                expected: "0 to 4294967295, as numpy's RandomState takes".into(),
            });
        }
        Ok(())
    }

    /// The solver for `rows` rows of `p` columns: the one set, or scikit-learn's `"auto"` rule.
    fn solver_for(&self, rows: usize, p: usize) -> &str {
        match (self.svd_solver.as_str(), &self.n_components) {
            ("auto", _) if p <= 1000 && rows >= 10 * p => "covariance_eigh",
            ("auto", Some(NComponents::Count(k)))
                if rows.max(p) > 500 && (*k as f64) < 0.8 * rows.min(p) as f64 =>
            {
                "randomized"
            }
            ("auto", _) => "full",
            (set, _) => set,
        }
    }

    /// scikit-learn's `randomized_svd` (Halko, Martinsson and Tropp): the first `k` singular
    /// values of the centred columns `x`, largest first, and the direction of each as a column.
    /// The same random start gives scikit-learn's numbers, whatever keeps the steps from
    /// overflowing: LU there, QR here, since both keep the space the columns span.
    fn randomized(&self, x: &Mat<f64>, k: usize) -> Option<(Vec<f64>, Mat<f64>)> {
        let least: usize = x.nrows().min(x.ncols());
        let rounds: usize = self
            .iterated_power
            .unwrap_or(if (k as f64) < 0.1 * least as f64 {
                7
            } else {
                4
            });
        // The smaller side holds the random directions.
        let wide: bool = x.nrows() < x.ncols();
        let m: MatRef<'_, f64> = if wide { x.transpose() } else { x.as_ref() };
        let size: usize = k + self.n_oversamples;
        let draws: Vec<f64> = Mt19937::new(self.random_state).normals(m.ncols() * size);
        let mut q: Mat<f64> = Mat::from_fn(m.ncols(), size, |i, j| draws[i * size + j]);
        let basis = |a: Mat<f64>| a.qr().compute_thin_Q();
        for _ in 0..rounds {
            q = basis(m * &q);
            q = basis(m.transpose() * &q);
        }
        q = basis(m * &q);
        let small: Mat<f64> = q.transpose() * m;
        let svd = small.thin_svd().ok()?;
        let values: Vec<f64> = (0..k).map(|i| svd.S().column_vector()[i]).collect();
        let vectors: Mat<f64> = if wide {
            &q * svd.U()
        } else {
            svd.V().to_owned()
        };
        Some((values, vectors))
    }

    /// A bar per component with its share of the variance (the first 30): where the bars get
    /// flat, more components add little.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 1.0, 4.0, 3.0]).unwrap(), "");
    /// let mut pca = PCA::new();
    /// pca.fit(&ds);
    /// assert!(pca.scree_plot().title("Variance per component").svg().contains("pca1"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.decomposition import PCA
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 1.0, 4.0, 3.0]})
    /// pca = PCA().fit(ds)
    /// names = pca.get_feature_names_out()
    /// plt.bar(names, pca.explained_variance_ratio_)
    /// plt.title("Variance per component")
    /// assert names.tolist() == ["pca0", "pca1"]
    /// ```
    #[track_caller]
    pub fn scree_plot(&self) -> Figure {
        self.try_scree_plot().or_fatal()
    }

    /// [`PCA::scree_plot`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::NotFitted`] before `fit`.
    pub fn try_scree_plot(&self) -> Result<Figure, PreprocessError> {
        self.fitted("")?;
        let shown: usize = self.n_components_.min(30);
        let bars = polars::df!("component" => names(shown), "share of the variance" => &self.explained_variance_ratio_[..shown])?;
        // Largest first is the order of the components; equal ones keep theirs.
        Ok(Dataset::new(bars, "")
            .try_bar("component", "share of the variance", "", "mean")
            .map_err(|e| PreprocessError::Step(e.to_string()))?
            .sort("value"))
    }

    fn fitted(&self, column: &str) -> Result<(), PreprocessError> {
        match self.components_.is_empty() {
            true => Err(PreprocessError::NotFitted {
                transformer: "PCA",
                column: column.into(),
            }),
            false => Ok(()),
        }
    }

    fn learn(&mut self, dataset: &Dataset) -> Result<(), PreprocessError> {
        self.check()?;
        let (rows, p): (usize, usize) = (dataset.height(), dataset.columns().len());
        if rows == 0 {
            return Err(PreprocessError::Empty { transformer: "PCA" });
        }
        complete(dataset, &dataset.columns())?;
        let refuse = |why: &str| PreprocessError::Step(format!("PCA can't fit: {why}"));
        if rows < 2 || p == 0 {
            return Err(refuse("it needs 2 rows and a column, or more"));
        }
        let design: DesignMatrix =
            DesignMatrix::try_features(dataset).map_err(|error| match error {
                // NaN is refused above.
                ModelError::NotFinite { column, .. } => PreprocessError::Infinite {
                    transformer: "PCA",
                    column,
                },
                other => PreprocessError::Step(other.to_string()),
            })?;
        let (means, _) = design.means();
        let too_large = || {
            refuse(
                "the squares of the values pass the largest float64. Scale the columns first (StandardScaler)",
            )
        };
        let freedom: f64 = rows as f64 - 1.0;
        let solver: String = self.solver_for(rows, p).into();
        let noise: f64 = rows.max(p) as f64 * f64::EPSILON;
        // The random solver finds the variances it keeps and no others: the variance of all the
        // columns is a sum of its own.
        let mut whole: Option<f64> = None;
        let (mut variance, vectors, noise): (Vec<f64>, Mat<f64>, f64) =
            if solver == "covariance_eigh" {
                let (gram, _) = design.gram(&means, 0.0);
                if (0..p).any(|i| !gram[(i, i)].is_finite()) {
                    return Err(too_large());
                }
                let eigen = gram
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|_| refuse("the eigenvalues did not converge"))?;
                // faer gives the smallest first.
                let (u, s) = (eigen.U(), eigen.S().column_vector());
                (
                    (0..p).rev().map(|k| s[k].max(0.0) / freedom).collect(),
                    Mat::from_fn(p, p, |i, k| u[(i, p - 1 - k)]),
                    p as f64 * f64::EPSILON,
                )
            } else if solver == "randomized" {
                let k: usize = match self
                    .n_components
                    .as_ref()
                    .unwrap_or(&NComponents::Count(rows.min(p)))
                {
                    NComponents::Count(k) if *k <= rows.min(p) => *k,
                    other => {
                        return Err(invalid(
                            format!("{other:?}"),
                            format!(
                                "a count of 1 to {} for svd_solver \"randomized\"",
                                rows.min(p)
                            ),
                        ));
                    }
                };
                let x: Mat<f64> = design.centred(&means);
                let squares: f64 = x
                    .col_iter()
                    .map(|c| c.iter().map(|x| x * x).sum::<f64>())
                    .sum();
                if !squares.is_finite() {
                    return Err(too_large());
                }
                whole = Some(squares / freedom);
                let (s, v) = self
                    .randomized(&x, k)
                    .ok_or_else(|| refuse("the singular values did not converge"))?;
                (
                    s.iter().map(|s| s * s / freedom).collect(),
                    v,
                    noise * noise,
                )
            } else {
                let svd = design
                    .centred(&means)
                    .thin_svd()
                    .map_err(|_| refuse("the singular values did not converge"))?;
                let (v, s) = (svd.V(), svd.S().column_vector());
                (
                    (0..rows.min(p)).map(|k| s[k] * s[k] / freedom).collect(),
                    v.to_owned(),
                    noise * noise,
                )
            };
        if !variance.iter().sum::<f64>().is_finite() {
            return Err(too_large());
        }
        let least: f64 = variance[0] * noise;
        variance
            .iter_mut()
            .filter(|v| **v <= least)
            .for_each(|v| *v = 0.0);
        let total: f64 = whole.unwrap_or_else(|| variance.iter().sum());
        let ratio: Vec<f64> = variance
            .iter()
            .map(|v| if total > 0.0 { v / total } else { 0.0 })
            .collect();
        let kept: usize = match (whole, &self.n_components) {
            (None, Some(n)) => n.count(&variance, &ratio, rows, p)?,
            _ => variance.len(),
        };
        self.components_ = (0..kept)
            .map(|k| {
                let weights: Vec<f64> = (0..p).map(|i| vectors[(i, k)]).collect();
                // scikit-learn's `svd_flip` takes the largest weight; the first of those that
                // are equal but for their rounding, so the sign does not hang on the last bit.
                let largest: f64 = weights.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
                let flip: bool = weights
                    .iter()
                    .find(|w| w.abs() >= largest * (1.0 - 1e-10))
                    .is_some_and(|w| *w < 0.0);
                weights
                    .into_iter()
                    .map(|w| if flip { -w } else { w })
                    .collect()
            })
            .collect();
        let left: usize = rows.min(p) - kept;
        let rest: f64 = whole.map_or_else(
            || variance[kept..].iter().sum(),
            |whole| (whole - variance.iter().sum::<f64>()).max(0.0),
        );
        self.noise_variance_ = if left > 0 { rest / left as f64 } else { 0.0 };
        self.solver = solver;
        self.singular_values_ = variance[..kept]
            .iter()
            .map(|v| (v * freedom).sqrt())
            .collect();
        self.explained_variance_ = variance[..kept].to_vec();
        self.explained_variance_ratio_ = ratio[..kept].to_vec();
        (self.mean_, self.feature_names_in_) = (means, design.names);
        (self.n_components_, self.n_samples_) = (kept, rows);
        Ok(())
    }
}

/// The names of the first `count` components, scikit-learn's `get_feature_names_out`.
fn names(count: usize) -> Vec<String> {
    (0..count).map(|k| format!("pca{k}")).collect()
}

/// Refuses a column that is no number or has missing values, as scikit-learn's PCA does.
fn complete(dataset: &Dataset, columns: &[String]) -> Result<(), PreprocessError> {
    for name in columns {
        let column: &Column = dataset.column(name)?;
        let dtype: &DataType = column.dtype();
        if !(dtype.is_primitive_numeric() || dtype.is_bool()) {
            return Err(DatasetError::ColumnNotNumeric {
                column: name.clone(),
                actual_dtype: dtype.to_string(),
            }
            .into());
        }
        if column.null_count() > 0 || (dtype.is_float() && column.is_nan()?.any()) {
            return Err(PreprocessError::Missing {
                transformer: "PCA",
                column: name.clone(),
            });
        }
    }
    Ok(())
}

/// Σ weight × (column − mean) of each row, in one pass over chunks that stay in the CPU cache.
fn project(columns: &mut [Column], weights: &[f64], means: &[f64]) -> PolarsResult<Column> {
    let rows: usize = columns.iter().map(Column::len).max().unwrap_or(0);
    let mut out: Vec<f64> = vec![0.0; rows];
    for ((column, weight), mean) in columns.iter().zip(weights).zip(means) {
        // A literal (a column that an earlier step made constant) comes as one value.
        let column: Column = if column.len() == rows {
            column.clone()
        } else {
            column.new_from_index(0, rows)
        };
        let values = column.as_materialized_series().f64()?.rechunk();
        let values: &[f64] = values.cont_slice().map_err(|_| polars_err!(ComputeError: "PCA can't read missing values: put a SimpleImputer before it"))?;
        for (out, values) in out.chunks_mut(CHUNK).zip(values.chunks(CHUNK)) {
            out.iter_mut()
                .zip(values)
                .for_each(|(out, x)| *out += weight * (x - mean));
        }
    }
    Ok(Column::new("pca".into(), out))
}

impl Transform for PCA {
    fn reads_stats(&self) -> bool {
        false
    }

    fn fitted_columns(&self) -> Vec<String> {
        self.feature_names_in_.clone()
    }

    fn try_fit(&mut self, dataset: &Dataset) -> Result<(), PreprocessError> {
        all_or_nothing(self, |pca| pca.learn(dataset))
    }

    fn check_input(&self, dataset: &Dataset, columns: &[String]) -> Result<(), PreprocessError> {
        complete(dataset, columns)
    }

    fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, PreprocessError> {
        all_fitted(dataset, &self.fitted_columns())?;
        let outputs: Exprs = self.exprs(&identity(dataset))?;
        complete(dataset, &dataset.columns())?;
        no_infinity(dataset, &outputs, "PCA", false)?;
        apply(dataset, &outputs)
    }

    fn exprs(&self, inputs: &Exprs) -> Result<Exprs, PreprocessError> {
        self.fitted(inputs.keys().next().map_or("", String::as_str))?;
        // A column that `fit` never saw has no weight: dropping it here would lose it silently.
        if let Some(column) = inputs
            .keys()
            .find(|name| !self.feature_names_in_.contains(name))
        {
            return Err(PreprocessError::NotFitted {
                transformer: "PCA",
                column: column.clone(),
            });
        }
        let read = |name: &String| {
            inputs
                .get(name)
                .ok_or_else(|| PreprocessError::MissingColumn {
                    column: name.clone(),
                })
        };
        let inputs: Vec<Expr> = self
            .feature_names_in_
            .iter()
            .map(|name| Ok(read(name)?.clone().cast(DataType::Float64)))
            .collect::<Result<_, PreprocessError>>()?;
        let component = |(k, name): (usize, String)| {
            let scale: f64 = match (self.whiten, self.explained_variance_[k]) {
                (false, _) => 1.0,
                (true, 0.0) => 0.0,
                (true, variance) => 1.0 / variance.sqrt(),
            };
            let (weights, means): (Vec<f64>, Vec<f64>) = (
                self.components_[k].iter().map(|w| w * scale).collect(),
                self.mean_.clone(),
            );
            let kind = |_: &_, _: &[Field]| Ok(Field::new("pca".into(), DataType::Float64));
            (
                name,
                map_multiple(
                    move |columns| project(columns, &weights, &means),
                    &inputs,
                    kind,
                ),
            )
        };
        Ok(names(self.n_components_)
            .into_iter()
            .enumerate()
            .map(component)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::{
        models::{LinearRegression, Model, tree::tests::assert_close},
        pipeline::Pipeline,
        preprocess::{ColumnTransformer, MinMaxScaler, SimpleImputer, StandardScaler},
        steps,
    };

    /// `table` of analysis/2026-12-22/new-features/pca_parity.py, its columns not in
    /// alphabetical order.
    fn table(n: i64) -> Dataset {
        let of = |f: fn(f64) -> f64| -> Vec<f64> { (0..n).map(|i| f(i as f64)).collect() };
        let a = |i: f64| i * 7.0 % 11.0 + 0.5 * (i * 3.0 % 7.0);
        let c = |i: f64| 2.0 * (i * 7.0 % 11.0) - (i * 5.0 % 17.0) * 0.25;
        let d = |i: f64| 0.1 * (i * i % 5.0) + i * 0.01;
        Dataset::new(
            df!("z" => of(a), "b" => of(|i| i * i % 13.0), "c" => of(c), "a" => of(d)).unwrap(),
            "",
        )
    }

    fn fit(pca: PCA, ds: &Dataset) -> (PCA, Dataset) {
        let mut pca: PCA = pca;
        let out: Dataset = pca.fit_transform(ds);
        (pca, out)
    }

    fn row(out: &Dataset, i: usize) -> Vec<f64> {
        out.columns().iter().map(|c| out.to_list(c)[i]).collect()
    }

    /// scikit-learn 1.9.1, analysis/2026-12-22/new-features/pca_parity.py: 200 rows take the
    /// covariance there and here, 25 rows the singular values.
    #[test]
    fn the_components_are_scikit_learn_s() {
        let (pca, out) = fit(PCA::new(), &table(200));
        let components: [[f64; 4]; 4] = [
            [
                0.44398381445106744,
                -0.009990801794517216,
                0.8959789517678585,
                -0.0005238071709256126,
            ],
            [
                0.00415004046584202,
                0.9999492148054268,
                0.009092923403797554,
                -0.0012898519740123283,
            ],
            [
                0.8959589674258395,
                0.00033469640735146,
                -0.4439629164453043,
                0.012423585992719166,
            ],
            [
                -0.010893959740873649,
                0.0012804951495008047,
                0.005997128839869431,
                0.999921855156199,
            ],
        ];
        pca.components_
            .iter()
            .zip(components)
            .for_each(|(got, want)| assert_close(got, &want, 1e-12));
        assert_close(
            &pca.explained_variance_,
            &[
                51.20448932039022,
                18.047751461076718,
                1.1456287913392424,
                0.36498689704305937,
            ],
            1e-11,
        );
        assert_close(
            &pca.explained_variance_ratio_,
            &[
                0.7236068733631114,
                0.2550455473595323,
                0.016189691152834876,
                0.005157888124521564,
            ],
            1e-13,
        );
        assert_close(
            &pca.singular_values_,
            &[
                100.9440110891065,
                59.929146003879175,
                15.099010877422044,
                8.522463992975787,
            ],
            1e-11,
        );
        assert_close(&pca.mean_, &[6.4825, 5.935, 7.97375, 1.195], 1e-13);
        assert_eq!(
            (pca.noise_variance_, pca.n_components_, pca.n_samples_),
            (0.0, 4, 200)
        );
        assert_close(
            &row(&out, 0),
            &[
                -9.96251588561829,
                -6.032564552072114,
                -2.28483730977119,
                -1.1797058676906407,
            ],
            1e-11,
        );
        assert_close(
            &row(&out, 7),
            &[
                0.8930437590581608,
                4.075727571070604,
                -2.124494858493617,
                -0.6929354367878604,
            ],
            1e-11,
        );

        let (pca, out) = fit(PCA::new().n_components(2).whiten(true), &table(200));
        assert!((pca.noise_variance_ - 0.7553078441911509).abs() < 1e-12);
        assert_close(
            &row(&out, 0),
            &[-1.3922428856882512, -1.420006809555809],
            1e-12,
        );
        assert_close(
            &row(&out, 7),
            &[0.12480118821711207, 0.9593864856077925],
            1e-12,
        );

        let (pca, out) = fit(PCA::new(), &table(25));
        assert_close(
            &pca.components_[2],
            &[
                0.889893983394383,
                -0.04062389177184669,
                -0.45404883855403966,
                0.016674829639740714,
            ],
            1e-12,
        );
        assert_close(
            &pca.explained_variance_,
            &[
                51.41191560995936,
                18.095122891912965,
                1.6062009705285651,
                0.03592719426572854,
            ],
            1e-12,
        );
        assert_close(
            &row(&out, 0),
            &[
                -9.010201925325802,
                -7.2419299967562765,
                -1.8503664637354276,
                -0.25249779567368025,
            ],
            1e-12,
        );
        let (_, out) = fit(PCA::new().n_components(2).whiten(true), &table(25));
        assert_close(
            &row(&out, 7),
            &[0.12086500094055552, 0.8984729393973746],
            1e-12,
        );
    }

    /// `big` of analysis/2026-12-22/new-features/pca_parity.py.
    fn big(n: i64, p: i64) -> Dataset {
        let cell = |i: i64, j: i64| {
            (i * (3 * j + 7) % 23) as f64 + 0.5 * (i * j % 11) as f64 + (i * i * (j + 1) % 5) as f64
        };
        let columns: Vec<Column> = (0..p)
            .map(|j| {
                Column::new(
                    format!("x{j}").into(),
                    (0..n).map(|i| cell(i, j)).collect::<Vec<f64>>(),
                )
            })
            .collect();
        Dataset::new(
            polars::prelude::DataFrame::new_infer_height(columns).unwrap(),
            "",
        )
    }

    /// scikit-learn 1.9.1 with the same `random_state`: tall, wide, and with so little work that
    /// the answer is far from the exact one (188.97 against 196.87), so the draws must be numpy's.
    #[test]
    fn the_random_solver_gives_scikit_learn_s_numbers() {
        let (pca, out) = fit(PCA::new().n_components(3), &big(600, 70));
        assert_eq!(pca.solver, "randomized");
        assert_close(
            &pca.explained_variance_,
            &[633.5681690572642, 482.5655226854268, 464.5602617547338],
            1e-9,
        );
        assert_close(
            &pca.explained_variance_ratio_,
            &[0.1956838335735438, 0.1490451636325345, 0.14348405962591654],
            1e-12,
        );
        assert_close(
            &pca.components_[2][..5],
            &[
                -0.014596494983698064,
                -0.11618749395262722,
                0.18503887174977088,
                0.0849773099016979,
                0.1581526578212408,
            ],
            1e-10,
        );
        assert!((pca.noise_variance_ - 24.731633448493152).abs() < 1e-10);
        assert_close(
            &row(&out, 7)[1..],
            &[13.890988963607313, 29.55144491974444],
            1e-9,
        );

        let (pca, out) = fit(PCA::new().n_components(12), &big(80, 600));
        assert_close(
            &pca.explained_variance_[9..],
            &[779.2641944452197, 556.6584852134442, 492.54776490552496],
            1e-9,
        );
        assert_close(
            &pca.components_[11][..5],
            &[
                -0.0285961165645186,
                -0.03113627714244835,
                -0.008278048238733666,
                0.027010988279337917,
                -0.057630312164464945,
            ],
            1e-10,
        );
        assert!((pca.noise_variance_ - 20.785532277481252).abs() < 1e-10);
        assert_close(
            &row(&out, 7)[10..],
            &[-22.385509996189384, -26.159846236179153],
            1e-9,
        );

        let rough = PCA::new()
            .n_components(5)
            .n_oversamples(2)
            .iterated_power(1)
            .random_state(7);
        let (pca, out) = fit(rough.clone(), &big(600, 70));
        assert_close(
            &pca.explained_variance_,
            &[
                622.4051020695724,
                481.17903648980416,
                460.3867134178054,
                453.5710717450227,
                188.96524081093634,
            ],
            1e-9,
        );
        assert_close(
            &pca.components_[4][..5],
            &[
                -0.07368012554832076,
                0.04422125814415361,
                -0.04224002318142826,
                0.08303941762231247,
                0.04698033080658829,
            ],
            1e-10,
        );
        assert_close(
            &row(&out, 7)[3..],
            &[-4.391243702262628, 14.683518178613332],
            1e-9,
        );
        let (exact, _) = fit(rough.svd_solver("full"), &big(600, 70));
        assert!((exact.explained_variance_[4] - 196.86600962692177).abs() < 1e-9);
    }

    #[test]
    fn the_solver_is_the_one_scikit_learn_takes() {
        for (rows, p, n, solver) in [
            (500, 60, Some(3.into()), "full"),
            (501, 60, Some(3.into()), "randomized"),
            (501, 60, Some(48.into()), "full"),
            (501, 60, Some(47.into()), "randomized"),
            (501, 60, Some(0.5.into()), "full"),
            (501, 60, None, "full"),
            (600, 60, Some(3.into()), "covariance_eigh"),
            (10, 501, Some(3.into()), "randomized"),
            // The rule alone: at most 1,000 columns for the covariance.
            (10_010, 1001, Some(3.into()), "randomized"),
            (10_010, 1001, Some("mle".into()), "full"),
        ] {
            let pca = PCA {
                n_components: n.clone(),
                ..PCA::new()
            };
            assert_eq!(pca.solver_for(rows, p), solver, "{rows} x {p}, {n:?}");
        }
        // Set by name, each finds the same components; the random one only a count of them.
        let of = |solver: &str| fit(PCA::new().n_components(2).svd_solver(solver), &table(200)).0;
        for solver in ["full", "covariance_eigh", "randomized"] {
            assert_eq!(of(solver).solver, solver);
            assert_close(
                &of(solver).components_.concat(),
                &of("auto").components_.concat(),
                1e-11,
            );
            assert!((of(solver).noise_variance_ - of("auto").noise_variance_).abs() < 1e-11);
        }
        let random = |n: NComponents| {
            PCA {
                n_components: Some(n),
                svd_solver: "randomized".into(),
                ..PCA::new()
            }
            .try_fit(&table(200))
        };
        assert!(random(5.into()).unwrap_err().to_string().contains("1 to 4"));
        assert!(matches!(
            random(0.5.into()),
            Err(PreprocessError::InvalidOption { .. })
        ));
        let bad = |pca: PCA| matches!(pca.check(), Err(PreprocessError::InvalidOption { .. }));
        assert!(
            bad(PCA {
                svd_solver: "arpack".into(),
                ..PCA::new()
            }) && bad(PCA {
                random_state: 1 << 32,
                ..PCA::new()
            })
        );
    }

    #[test]
    fn a_share_and_mle_keep_as_many_as_scikit_learn() {
        for (rows, n, kept, noise) in [
            (200, NComponents::Share(0.5), 1, 6.51945571648634),
            (200, NComponents::Share(0.95), 2, 0.7553078441911509),
            (200, NComponents::Share(0.999), 4, 0.0),
            (200, "mle".into(), 3, 0.36498689704305937),
            (25, NComponents::Share(0.5), 1, 6.579083685569086),
            (25, NComponents::Share(0.999), 3, 0.03592719426572854),
            (25, "mle".into(), 3, 0.03592719426572854),
        ] {
            let pca: PCA = fit(
                PCA {
                    n_components: Some(n.clone()),
                    ..PCA::new()
                },
                &table(rows),
            )
            .0;
            assert_eq!(pca.n_components_, kept, "{n:?} of {rows}");
            assert!(
                (pca.noise_variance_ - noise).abs() < 1e-11,
                "{n:?} of {rows}: {}",
                pca.noise_variance_
            );
        }
    }

    /// 4 rows of 6 columns, one of them constant (scikit-learn's `svd_solver="full"`).
    #[test]
    fn more_columns_than_rows() {
        let wide = |j: i64| -> Vec<i64> { (0..4).map(|i| (i * (j + 2) + j * j) % 7).collect() };
        let ds: Dataset = Dataset::new(df!("w0" => wide(0), "w1" => wide(1), "w2" => wide(2), "w3" => wide(3), "w4" => wide(4), "w5" => wide(5)).unwrap(), "");
        let (pca, out) = fit(PCA::new().n_components(3), &ds);
        assert_close(
            &pca.components_[2],
            &[
                -0.5631491478008265,
                -0.2730484577297315,
                0.27304845772973163,
                -0.008526116170681424,
                0.7305336557182542,
                0.0,
            ],
            1e-12,
        );
        assert_close(
            &pca.explained_variance_,
            &[11.995097939142093, 9.991223264258494, 2.5970121299327458],
            1e-12,
        );
        assert_close(
            &row(&out, 3),
            &[4.605353571116678, 1.9630396326216548, 0.4996937919961695],
            1e-12,
        );
        assert!(
            PCA::new()
                .n_components(5)
                .try_fit(&ds)
                .unwrap_err()
                .to_string()
                .contains("1 to 4")
        );
        assert!(
            PCA::new()
                .n_components("mle")
                .try_fit(&ds)
                .unwrap_err()
                .to_string()
                .contains("as many rows as columns")
        );
    }

    /// scikit-learn's numbers from the same script. Steps before and after PCA, two of them,
    /// and an input column that has the name of an output.
    #[test]
    fn it_is_a_step_like_any_other() {
        let ds: Dataset = table(200);
        let i = || (0..200).map(f64::from);
        let y: Vec<f64> = i()
            .map(|i| {
                2.0 * (i * 7.0 % 11.0 + 0.5 * (i * 3.0 % 7.0))
                    - (2.0 * (i * 7.0 % 11.0) - (i * 5.0 % 17.0) * 0.25)
                    + i % 3.0
            })
            .collect();
        let full: Dataset = ds
            .try_with_column(&Dataset::new(df!("y" => y).unwrap(), ""), "y")
            .unwrap();
        let prep = ColumnTransformer::new().add(
            "num",
            &["z", "b", "c", "a"],
            steps![StandardScaler::new(), PCA::new().n_components(2)],
        );
        let mut pipe = Pipeline::new(prep, LinearRegression::new());
        pipe.fit(&full, "y");
        assert_close(
            &pipe.model.coef_,
            &[0.15370840129948019, 0.029271503040882683],
            1e-11,
        );
        assert_eq!(pipe.model.feature_names_in_, ["num__pca0", "num__pca1"]);

        // A step after it, and two of them in a chain: each is what the steps give one by one.
        let mut chain = ColumnTransformer::new().add(
            "x",
            &[],
            steps![
                StandardScaler::new(),
                PCA::new().n_components(3),
                MinMaxScaler::new(),
                PCA::new()
            ],
        );
        let out: Dataset = chain.fit_transform(&ds);
        let mut alone: Dataset = StandardScaler::new().fit_transform(&ds);
        alone = PCA::new().n_components(3).fit_transform(&alone);
        alone = PCA::new().fit_transform(&MinMaxScaler::new().fit_transform(&alone));
        assert_eq!(out.columns(), ["x__pca0", "x__pca1", "x__pca2"]);
        assert_close(&row(&out, 7), &row(&alone, 7), 1e-12);

        // Two adds, and a column "pca0" of the table's own.
        let mut two = ColumnTransformer::new()
            .add("p", &["z", "c"], steps![PCA::new().n_components(1)])
            .add("q", &["b", "a"], steps![PCA::new()]);
        assert_eq!(
            two.fit_transform(&ds).columns(),
            ["p__pca0", "q__pca0", "q__pca1"]
        );
        let named: Dataset = ds.rename(&[("b", "pca0")]);
        let (_, out) = fit(PCA::new(), &named);
        assert_close(&row(&out, 7), &row(&fit(PCA::new(), &ds).1, 7), 1e-12);
        let mut clash = ColumnTransformer::new()
            .add("p", &["z", "c"], steps![PCA::new()])
            .remainder("passthrough")
            .verbose_feature_names_out(false);
        assert!(
            clash
                .try_fit(&named)
                .unwrap_err()
                .to_string()
                .contains("'pca0' comes out twice")
        );

        // Whole numbers and booleans count; a filled gap goes through the chain.
        let gaps: Dataset = Dataset::new(
            df!("n" => [Some(1_i64), None, Some(5), Some(2)], "f" => [true, false, true, true])
                .unwrap(),
            "",
        );
        let mut filled = ColumnTransformer::new()
            .add("x", &["n"], steps![SimpleImputer::new(), PCA::new()])
            .add("f", &["f"], steps![PCA::new()]);
        assert_eq!(
            filled.fit_transform(&gaps).to_list("f__pca0"),
            [0.25, -0.75, 0.25, 0.25]
        );
    }

    #[test]
    fn a_fit_is_the_same_after_json_and_on_the_covariance_or_the_matrix() {
        let ds: Dataset = table(200);
        let (pca, out) = fit(PCA::new().n_components(0.9).whiten(true), &ds);
        let back: PCA = serde_json::from_value(serde_json::to_value(&pca).unwrap()).unwrap();
        assert_eq!(back.transform(&ds).dataframe(), out.dataframe());
        assert_eq!(
            (back.n_components, back.mean_),
            (pca.n_components, pca.mean_)
        );
        // A direction without variance, tall (covariance) and short (singular values): 0, not
        // its rounding, whitened or not.
        for rows in [200, 25] {
            let double: Vec<f64> = table(rows)
                .to_list("c")
                .iter()
                .map(|c| c * 2.0 + 1.0)
                .collect();
            let ds: Dataset = table(rows)
                .try_with_column(
                    &Dataset::new(df!("double" => double).unwrap(), ""),
                    "double",
                )
                .unwrap();
            let (pca, out) = fit(PCA::new().whiten(true), &ds);
            assert_eq!(
                (pca.explained_variance_[4], pca.singular_values_[4]),
                (0.0, 0.0)
            );
            assert!(out.to_list("pca4").iter().all(|v| *v == 0.0));
            let spread: f64 =
                out.to_list("pca3").iter().map(|v| v * v).sum::<f64>() / (rows as f64 - 1.0);
            assert!((spread - 1.0).abs() < 1e-9, "{spread}");
        }
        // Two scaled columns: equal weights, whose first one is positive on any machine.
        let pair: Dataset = StandardScaler::new().fit_transform(&ds.select(&["z", "c"]));
        let half: f64 = 0.5f64.sqrt();
        let (pca, _) = fit(PCA::new(), &pair);
        assert_close(&pca.components_.concat(), &[half, half, half, -half], 1e-12);
        // Nothing varies.
        let (pca, out) = fit(
            PCA::new().n_components(0.9),
            &Dataset::new(df!("x" => [2.0, 2.0], "y" => [3, 3]).unwrap(), ""),
        );
        assert_eq!(
            (pca.explained_variance_ratio_, out.to_list("pca0")),
            (vec![0.0, 0.0], vec![0.0, 0.0])
        );
    }

    #[test]
    fn what_it_refuses() {
        let ds: Dataset = table(30);
        let (fitted, _) = fit(PCA::new(), &ds);
        let hole: Dataset = Dataset::new(df!("x" => [Some(1.0), None, Some(2.0)], "n" => [1.0, f64::NAN, 2.0], "i" => [1.0, f64::INFINITY, 2.0], "t" => ["1", "2", "3"], "big" => [1e200, -1e200, 1e199]).unwrap(), "");
        let error = |column: &str| PCA::new().try_fit(&hole.select(&[column])).unwrap_err();
        assert!(matches!(error("x"), PreprocessError::Missing { .. }));
        assert!(matches!(error("n"), PreprocessError::Missing { .. }));
        assert!(matches!(error("i"), PreprocessError::Infinite { .. }));
        assert!(matches!(
            error("t"),
            PreprocessError::Dataset(DatasetError::ColumnNotNumeric { .. })
        ));
        assert!(
            error("big").to_string().contains("Scale the columns first"),
            "{}",
            error("big")
        );
        assert!(matches!(
            PCA::new().try_fit(&ds.iloc(0..0)),
            Err(PreprocessError::Empty { .. })
        ));
        assert!(
            PCA::new()
                .try_fit(&ds.iloc(0..1))
                .unwrap_err()
                .to_string()
                .contains("2 rows")
        );
        assert!(matches!(
            PCA::new().try_transform(&ds),
            Err(PreprocessError::NotFitted { .. })
        ));
        assert!(matches!(
            PCA::new().try_scree_plot(),
            Err(PreprocessError::NotFitted { .. })
        ));
        assert!(matches!(
            fitted.try_transform(&ds.select(&["z", "b", "c"])),
            Err(PreprocessError::MissingColumn { .. })
        ));
        assert!(matches!(
            fitted.try_transform(&ds.assign(&[("more", crate::utils::col("z"))])),
            Err(PreprocessError::NotFitted { .. })
        ));
        for bad in [
            NComponents::Count(0),
            NComponents::Share(1.0),
            NComponents::Share(f64::NAN),
            "all".into(),
            (-1).into(),
        ] {
            assert!(
                matches!(bad.check(), Err(PreprocessError::InvalidOption { .. })),
                "{bad:?}"
            );
        }
        // Missing values that only the new rows have, alone and inside a chain; and a failed
        // refit keeps the last fit.
        let gap: Dataset = Dataset::new(
            df!("a" => [Some(1.0), None], "b" => [2.0, 3.0]).unwrap(),
            "",
        );
        let whole: Dataset = Dataset::new(
            df!("a" => [1.0, 4.0, 2.0], "b" => [2.0, 3.0, 9.0]).unwrap(),
            "",
        );
        let mut prep = ColumnTransformer::new().add(
            "x",
            &["a", "b"],
            steps![StandardScaler::new(), PCA::new()],
        );
        prep.fit(&whole);
        assert!(matches!(
            prep.try_transform(&gap),
            Err(PreprocessError::Missing { .. })
        ));
        let (mut pca, out) = fit(PCA::new(), &whole);
        assert!(matches!(
            pca.try_transform(&gap),
            Err(PreprocessError::Missing { .. })
        ));
        pca.try_fit(&gap).unwrap_err();
        assert_eq!(pca.transform(&whole).dataframe(), out.dataframe());
    }
}
