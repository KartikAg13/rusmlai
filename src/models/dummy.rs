//! [`DummyRegressor`], the baseline every model should beat (scikit-learn's `sklearn.dummy`).

use polars::prelude::{ChunkFull, DataType, Float64Chunked, IntoLazy, IntoSeries, Series};
use serde_json::{Value, json};

use crate::{
    dataset::Dataset,
    error::OrFatal,
    metadata::models::CachedRun,
    models::{Model, ModelError, Regressor, check, numeric_target, rule},
    preprocess::one_of,
    utils::col,
};

/// Predicts one number for every row, learned from the target alone, like scikit-learn's
/// `DummyRegressor`.
///
/// `strategy` is `"mean"` (the default), `"median"`, `"quantile"`, which predicts the
/// [`DummyRegressor::quantile`] of the target, or `"constant"`, which predicts the value set by
/// [`DummyRegressor::constant`]. `fit` reads the target's cached stats (a quantile other than
/// the median makes one pass over the target). Its R² on new data is close to 0: a real model
/// should score above it.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [1, 2, 3, 4], "y" => [1.0, 2.0, 3.0, 10.0]).unwrap(), "");
/// let mut model = DummyRegressor::new();
/// model.fit(&ds, "y");
/// let predicted: Vec<f64> = model.predict(&ds).f64().unwrap().into_no_null_iter().collect();
/// assert_eq!(predicted, [4.0; 4]);
///
/// let mut median = DummyRegressor::new().strategy("median");
/// median.fit(&ds, "y");
/// assert_eq!(median.predict(&ds).f64().unwrap().get(0), Some(2.5));
///
/// let mut q = DummyRegressor::new().strategy("quantile").quantile(0.9);
/// q.fit(&ds, "y");
/// assert!((q.constant_.unwrap() - 7.9).abs() < 1e-12);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.dummy import DummyRegressor
/// ds = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1.0, 2.0, 3.0, 10.0]})
/// model = DummyRegressor().fit(ds[["x"]], ds["y"])
/// assert model.predict(ds[["x"]]).tolist() == [4.0] * 4
///
/// median = DummyRegressor(strategy="median").fit(ds[["x"]], ds["y"])
/// assert median.predict(ds[["x"]])[0] == 2.5
///
/// q = DummyRegressor(strategy="quantile", quantile=0.9).fit(ds[["x"]], ds["y"])
/// assert abs(q.constant_[0][0] - 7.9) < 1e-12
/// ```
#[derive(Debug, Clone)]
pub struct DummyRegressor {
    strategy: String,
    constant: Option<f64>,
    quantile: Option<f64>,
    /// The value predicted for every row, learned by `fit`.
    pub constant_: Option<f64>,
    target: Option<String>,
    run: Option<CachedRun>,
    /// ½ · mean squared error on the training rows, for the journal.
    loss: Option<f64>,
}

impl Default for DummyRegressor {
    fn default() -> Self {
        Self {
            strategy: "mean".into(),
            constant: None,
            quantile: None,
            constant_: None,
            target: None,
            run: None,
            loss: None,
        }
    }
}

impl DummyRegressor {
    /// A baseline with `strategy = "mean"`.
    pub fn new() -> Self {
        Self::default()
    }

    /// `"mean"`, `"median"`, `"quantile"` or `"constant"`.
    #[track_caller]
    pub fn strategy(mut self, strategy: &str) -> Self {
        let allowed: [&str; 4] = ["mean", "median", "quantile", "constant"];
        self.strategy = one_of("strategy", strategy, &allowed).or_fatal();
        self
    }

    /// The quantile that `strategy("quantile")` predicts, from 0 (the min) to 1 (the max).
    #[track_caller]
    pub fn quantile(mut self, quantile: f64) -> Self {
        check(
            (0.0..=1.0).contains(&quantile),
            "quantile",
            quantile,
            "a number from 0 to 1",
        );
        self.quantile = Some(quantile);
        self
    }

    /// The value `strategy("constant")` predicts: a finite number, as in scikit-learn.
    #[track_caller]
    pub fn constant(mut self, value: f64) -> Self {
        check(value.is_finite(), "constant", value, "a finite number");
        self.constant = Some(value);
        self
    }
}

impl Model for DummyRegressor {
    fn target(&self) -> Option<&str> {
        self.target.as_deref()
    }

    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        let stats = numeric_target(dataset, target)?;
        let value: f64 = match self.strategy.as_str() {
            "mean" => stats.mean,
            "median" => stats.median,
            "quantile" => {
                let q: f64 = self.quantile.ok_or(ModelError::MissingSetting {
                    setting: "quantile",
                    reason: "strategy(\"quantile\") predicts it",
                })?;
                let x = col(target).cast(DataType::Float64);
                let frame = (dataset.dataframe.clone().lazy())
                    // Of the halves past 1e300: [-1e308, 1e308] gave inf.
                    .select([crate::metadata::dataset::stats::ColumnStats::quantile_of(
                        &x, q,
                    )])
                    .collect()?;
                frame.columns()[0].f64()?.get(0).unwrap_or(f64::NAN)
            }
            _ => self.constant.ok_or(ModelError::MissingSetting {
                setting: "constant",
                reason: "strategy(\"constant\") predicts it",
            })?,
        };
        self.constant_ = Some(value);
        // mean((y - c)²) = population variance + (mean - c)², from the cached stats.
        let n: f64 = dataset.height() as f64;
        // One row has no sample variance (NaN) and a population variance of 0.
        let variance: f64 = if n > 1.0 {
            stats.variance * ((n - 1.0) / n)
        } else {
            0.0
        };
        self.loss = Some(0.5 * (variance + (stats.mean - value).powi(2)));
        self.target = Some(target.into());
        Ok(())
    }

    fn params(&self) -> Value {
        json!({"strategy": self.strategy, "constant": self.constant, "quantile": self.quantile})
    }

    fn learned(&self) -> Value {
        // serde_json writes inf and NaN as `null`, which reads back as no loss: as text instead.
        let loss: Option<Value> = self.loss.map(|l| {
            if l.is_finite() {
                json!(l)
            } else {
                json!(l.to_string())
            }
        });
        json!({ "constant_": self.constant_, "loss_": loss })
    }

    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Params {
            strategy: String,
            constant: Option<f64>,
            quantile: Option<f64>,
        }
        let p: Params = serde_json::from_value(params)?;
        // The setters' checks, as errors.
        one_of(
            "strategy",
            &p.strategy,
            &["mean", "median", "quantile", "constant"],
        )?;
        let (q, c): (f64, f64) = (p.quantile.unwrap_or(0.5), p.constant.unwrap_or(0.0));
        rule(
            (0.0..=1.0).contains(&q),
            "quantile",
            q,
            "a number from 0 to 1",
        )?;
        rule(c.is_finite(), "constant", c, "a finite number")?;
        (self.strategy, self.constant, self.quantile) = (p.strategy, p.constant, p.quantile);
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

    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        crate::models::predict_regressor(self, dataset, method)
    }

    fn try_load(&mut self, learned: Value, _: &[u8], target: &str) -> Result<(), ModelError> {
        #[derive(serde::Deserialize)]
        struct Learned {
            constant_: Option<f64>,
            // A record from before 2026-12-09 has none: no loss, never the last fit's.
            #[serde(default)]
            loss_: Option<Value>,
        }
        let learned: Learned = serde_json::from_value(learned)?;
        let constant: f64 = learned
            .constant_
            .ok_or_else(|| crate::models::bad_learned("constant_ is null".into()))?;
        let loss: Option<f64> = learned
            .loss_
            .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse().ok()));
        (self.constant_, self.loss) = (Some(constant), loss);
        self.target = Some(target.into());
        Ok(())
    }

    fn run(&self) -> Option<&CachedRun> {
        self.run.as_ref()
    }

    fn loss_curve(&self) -> Option<Vec<f64>> {
        self.loss.map(|l| vec![l])
    }

    fn set_run(&mut self, run: Option<CachedRun>) {
        self.run = run;
    }
}

impl Regressor for DummyRegressor {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        let value: f64 = self.constant_.ok_or(ModelError::NotFitted {
            model: "DummyRegressor",
        })?;
        let target: &str = self.target.as_deref().unwrap_or_default();
        Ok(Float64Chunked::full(target.into(), value, dataset.height()).into_series())
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = Dataset::new(
            df!("y" => [Some(1.0), None], "s" => ["a", "b"], "z" => [1.0, 2.0]).unwrap(),
            "",
        );
        let fit =
            |mut m: DummyRegressor, target: &str| m.try_train(&ds, target).unwrap_err().to_string();
        assert!(fit(DummyRegressor::new(), "y").starts_with("target 'y' has 1 null;"));
        assert!(
            fit(DummyRegressor::new(), "s")
                .starts_with("target 's' is str, not a number: for classes use a classifier")
        );
        assert_eq!(
            fit(DummyRegressor::new().strategy("constant"), "z"),
            "constant must be set: strategy(\"constant\") predicts it"
        );
        assert!(matches!(
            DummyRegressor::new().try_predict(&ds),
            Err(ModelError::NotFitted { .. })
        ));
        // scikit-learn: "Input y contains NaN".
        let nan: Dataset = Dataset::new(df!("y" => [1.0, f64::NAN]).unwrap(), "");
        let err: String = DummyRegressor::new()
            .try_train(&nan, "y")
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("column 'y' has NaN or infinite values"),
            "{err}"
        );
    }

    #[test]
    #[should_panic(expected = "constant = NaN is not valid; use a finite number")]
    fn a_nan_constant_panics_at_the_setter() {
        // scikit-learn: "The 'constant' parameter of DummyRegressor must be a float in the
        // range (-inf, inf)".
        let _ = DummyRegressor::new().constant(f64::NAN);
    }

    #[test]
    fn one_row_has_a_loss_and_a_null_constant_is_not_loaded() {
        let ds: Dataset = Dataset::new(df!("y" => [5.0]).unwrap(), "");
        let mut mean: DummyRegressor = DummyRegressor::new();
        mean.try_train(&ds, "y").unwrap();
        assert_eq!(mean.loss_curve(), Some(vec![0.0]));
        let mut off: DummyRegressor = DummyRegressor::new().strategy("constant").constant(7.0);
        off.try_train(&ds, "y").unwrap();
        assert_eq!(off.loss_curve(), Some(vec![2.0])); // ½ (5 - 7)²
        let err = DummyRegressor::new().try_load(json!({"constant_": null}), &[], "y");
        assert!(matches!(err, Err(ModelError::Learned(_))), "{err:?}");
    }
}
