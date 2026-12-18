//! [`Pipeline`]: preprocessing and a model, fitted and applied together.

use polars::prelude::Series;
use serde_json::Value;

use crate::{
    dataset::Dataset,
    metadata::models::{self, CachedRun},
    models::{Classifier, Model, ModelError, Regressor},
    preprocess::{ColumnTransformer, Transform},
};

/// A [`ColumnTransformer`] and a model, like scikit-learn's `Pipeline`.
///
/// - `fit(&train, target)` fits the preprocessing on every column but the target, then fits
///   the model on the features and the target.
/// - `predict(&test)` transforms `test` with what `fit` learned, then predicts. A target column
///   in `test` is ignored, and so is any other column that `fit` didn't see.
/// - `score(&test, target)` is R² for a regressor.
///
/// A `Pipeline` is the same kind of model as its model, so it is a [`Regressor`] or a
/// [`Classifier`] when the model is one.
///
/// ```
/// use rusmlai::{prelude::*, steps};
/// let ds = Dataset::new(
///     df!(
///         "hours" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///         "course" => ["a", "b", "a", "b", "a", "b", "a", "b"],
///         "score" => [50.0, 55.0, 60.0, 62.0, 70.0, 71.0, 80.0, 85.0],
///     )
///     .unwrap(),
///     "",
/// );
/// let (train, test) = train_test_split(&ds, 0.25, 42, "");
/// let prep = ColumnTransformer::new()
///     .add("num", &["hours"], steps![StandardScaler::new()])
///     .add("cat", &["course"], steps![OneHotEncoder::new()]);
/// let mut pipe = Pipeline::new(prep, DummyRegressor::new());
/// pipe.fit(&train, "score");
/// assert_eq!(pipe.predict(&test).len(), 2);
/// let r2: f64 = pipe.score(&test, "score"); // one number for every row scores at most 0
/// assert!(r2 <= 0.0);
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// from sklearn.compose import ColumnTransformer
/// from sklearn.dummy import DummyRegressor
/// from sklearn.model_selection import train_test_split
/// from sklearn.pipeline import Pipeline
/// from sklearn.preprocessing import OneHotEncoder, StandardScaler
/// ds = pd.DataFrame({
///     "hours": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
///     "course": ["a", "b", "a", "b", "a", "b", "a", "b"],
///     "score": [50.0, 55.0, 60.0, 62.0, 70.0, 71.0, 80.0, 85.0],
/// })
/// train, test = train_test_split(ds, test_size=0.25, random_state=42)
/// prep = ColumnTransformer([("num", StandardScaler(), ["hours"]), ("cat", OneHotEncoder(), ["course"])])
/// pipe = Pipeline([("prep", prep), ("model", DummyRegressor())])
/// pipe.fit(train.drop(columns="score"), train["score"])
/// assert len(pipe.predict(test.drop(columns="score"))) == 2
/// assert pipe.score(test.drop(columns="score"), test["score"]) <= 0.0
/// ```
#[derive(Debug, Clone)]
pub struct Pipeline<M> {
    /// The preprocessing, `named_steps["prep"]` in scikit-learn.
    pub prep: ColumnTransformer,
    /// The model, `named_steps["model"]` in scikit-learn.
    pub model: M,
}

impl<M> Pipeline<M> {
    /// Preprocessing, then the model.
    pub fn new(prep: ColumnTransformer, model: M) -> Self {
        Self { prep, model }
    }
}

/// An empty pipeline of a default model: what [`Model::load`] fills from a file.
impl<M: Default> Default for Pipeline<M> {
    fn default() -> Self {
        Self::new(ColumnTransformer::new(), M::default())
    }
}

impl<M: Model> Pipeline<M> {
    /// Fits the preprocessing on every column but the target, and gives the model's input: the
    /// features and the target.
    /// Runs `step`, which refits the preprocessing first, and puts the old preprocessing back
    /// when it fails: a failed fit or load keeps the last good one, whose preprocessing and
    /// model learned from the same rows.
    fn keeping_prep<T>(&mut self, step: impl FnOnce(&mut Self) -> Result<T, ModelError>) -> Result<T, ModelError> {
        let before: ColumnTransformer = self.prep.clone();
        let result: Result<T, ModelError> = step(self);
        if result.is_err() {
            self.prep = before;
        }
        result
    }

    /// [`Model::try_load_run`] without the put-back: refits the preprocessing on `dataset`,
    /// checks that it gives the run's rows and learned what the run's fit did, then loads the
    /// model.
    fn load_run_after_prep(&mut self, dataset: &Dataset, run: &str) -> Result<(), ModelError> {
        let record = models::find_run(dataset, run)?;

        let input: Dataset = self.fit_prep(dataset, &record.target)?;
        // The fit hashed its data after leaving out identifier and constant columns (unless the
        // model picks its own, as an inner pipeline does): so here.
        // A pipeline inside this one hashed its own preprocessed rows, and checks them itself.
        if !self.model.checks_own_rows() {
            let reduced: Option<Dataset> = crate::models::trainable_for(&self.model, &input, &record.target)?;
            if models::data_hash(reduced.as_ref().unwrap_or(&input))? != record.data {
                return Err(ModelError::RunMismatch {
                    run: run.into(),
                    reason: format!(
                        "its preprocessing trained on other rows ({} rows; this dataset has {}): \
                         pass the dataset that run trained on, such as the train split",
                        record.rows,
                        dataset.height()
                    ),
                });
            }
        }
        // The same rows after the steps can come from other raw rows (x and x + 8 scale alike),
        // whose refit scaler would read new rows otherwise.
        let saved: Option<Vec<Value>> = (models::ModelCache::of(dataset).and_then(|cache| cache.prep_path(&record.id)))
            .and_then(|path| saved_preps(&path));
        let reason: Option<&str> = match saved {
            None => Some("its fitted preprocessing was not saved (a run from before rusmlai saved it): fit the pipeline again"),
            Some(saved) if !saved.contains(&serde_json::to_value(&self.prep)?) => {
                Some("its preprocessing learned other values from its rows: pass the dataset that run trained on, or fit again")
            }
            Some(_) => None,
        };
        if let Some(reason) = reason {
            return Err(ModelError::RunMismatch { run: run.into(), reason: reason.into() });
        }
        self.model.try_load_run(&input, run)
    }

    /// Adds the fitted preprocessing to those of the run the model's fit went to, for
    /// [`Model::try_load_run`]: x and x + 8 scale to the same rows, so both fits are that run
    /// and either loads. A failure is only a warning.
    fn save_prep(&self) {
        let Some(run) = self.model.run() else { return };
        let Some(path) = run.cache.prep_path(&run.id) else { return };
        let mut states: Vec<Value> = saved_preps(&path).unwrap_or_default();
        let written = serde_json::to_value(&self.prep)
            .map_err(std::io::Error::from)
            .and_then(|state| match states.contains(&state) {
                true => Ok(()),
                false => {
                    states.push(state);
                    let bytes: Vec<u8> = serde_json::to_vec(&states)?;
                    crate::metadata::utils::write_cache(&path, &bytes)
                }
            });
        if let Err(e) = written {
            crate::error::warn(format_args!("could not write {}, so load_run will refuse this run: {e}", path.display()));
        }
    }

    fn fit_prep(&mut self, dataset: &Dataset, target: &str) -> Result<Dataset, ModelError> {
        // The target never goes into the preprocessing, so `&[]` never selects it.
        let x: Dataset = dataset.try_drop(&[target])?;
        let y: Series = dataset.column(target)?.as_materialized_series().clone();
        // A step that learns from the target (`TargetEncoder`) gives its own output for these
        // rows; every other step's is `transform`'s.
        let (features, crossfit): (Dataset, bool) = match self.prep.try_fit_with_target(&x, &y)? {
            Some(features) => (features, true),
            None => (self.prep.try_transform(&x)?, false),
        };
        self.prep.set_crossfit(if crossfit { Some(models::data_hash(dataset)?) } else { None });
        Ok(features.try_with_column(dataset, target)?)
    }

    /// The data hash a score of `dataset` records when it is the rows the preprocessing
    /// cross-fitted on (a `TargetEncoder`): the fit's, so the journal calls it a train score.
    fn trained_as(&self, dataset: &Dataset, target: &str) -> Option<String> {
        if self.model.target() != Some(target) {
            return None; // these rows with another target are other rows
        }
        let crossfit: &str = self.prep.crossfit()?;
        let run = self.model.run()?;
        // The rows and their target: the same features with another target are other rows.
        (models::data_hash(dataset).ok()? == crossfit).then(|| crate::metadata::models::fit_data(run)).flatten()
    }

    /// The model's input for `score`: the preprocessed rows and the target.
    fn scored(&self, dataset: &Dataset, target: &str) -> Result<Dataset, ModelError> {
        let features: Dataset = self.prep.try_transform(dataset)?;
        Ok(features.try_with_column(dataset, target)?)
    }
}

/// The fitted preprocessings saved for a run: a list, or one (a file of 2026-12-09).
fn saved_preps(path: &std::path::Path) -> Option<Vec<Value>> {
    match serde_json::from_slice::<Value>(&std::fs::read(path).ok()?).ok()? {
        Value::Array(states) => Some(states),
        state => Some(vec![state]),
    }
}

impl<M: Model> Model for Pipeline<M> {
    fn target(&self) -> Option<&str> {
        self.model.target()
    }

    fn cant_save(&self) -> Option<ModelError> {
        self.model.cant_save()
    }

    fn picks_columns(&self) -> bool {
        true
    }

    fn checks_own_rows(&self) -> bool {
        true
    }

    /// The fitted preprocessing, every step with its settings and learned values; with a
    /// pipeline inside, both, this one's first (a `ColumnTransformer` is an object, so a list
    /// is never one).
    fn prep_state(&self) -> Result<Option<Value>, ModelError> {
        let own: Value = serde_json::to_value(&self.prep)?;
        Ok(Some(match self.model.prep_state()? {
            Some(inner) => Value::Array(vec![own, inner]),
            None => own,
        }))
    }

    fn try_restore_prep(&mut self, state: Value) -> Result<(), ModelError> {
        let (own, inner): (Value, Option<Value>) = match state {
            Value::Array(both) if both.len() == 2 => {
                let [own, inner]: [Value; 2] = both.try_into().unwrap_or_default();
                (own, Some(inner))
            }
            own => (own, None),
        };
        let prep: ColumnTransformer = serde_json::from_value(own)?;
        // A file of one Pipeline loaded as two, or of two as one: the levels must agree, or a
        // level's preprocessing is dropped or left unfitted.
        if inner.is_some() != self.model.prep_state()?.is_some() {
            return Err(crate::models::bad_learned(format!(
                "its preprocessing has {} level(s) of Pipeline, this model has {}",
                if inner.is_some() { "two or more" } else { "one" },
                if inner.is_some() { "one" } else { "two or more" }
            )));
        }
        if let Some(inner) = inner {
            self.model.try_restore_prep(inner)?;
        }
        self.prep = prep;
        Ok(())
    }

    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        self.keeping_prep(|pipe| {
            let input: Dataset = pipe.fit_prep(dataset, target)?;
            // As `fit` does after the preprocessing: the folds and searches train through here.
            let reduced: Option<Dataset> = crate::models::trainable_for(&pipe.model, &input, target)?;
            pipe.model.try_train(reduced.as_ref().unwrap_or(&input), target)
        })
    }

    /// The model's fit goes through the cache with the preprocessed data, so the same
    /// preprocessing and model on the same rows load instead of training.
    fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        self.keeping_prep(|pipe| {
            let input: Dataset = pipe.fit_prep(dataset, target)?;
            pipe.model.try_fit(&input, target)?;
            pipe.save_prep();
            Ok(())
        })
    }

    /// Fits the preprocessing on `dataset` (from the cached stats, so it costs little), then
    /// loads the run's model, which trained on the preprocessed columns. `dataset` must be the
    /// rows the run trained on: on other rows the refit scaler or imputer would learn other
    /// values than the weights expect, so that is a [`ModelError::RunMismatch`], and so is a
    /// refit that learned other values than the run's fit saved.
    fn try_load_run(&mut self, dataset: &Dataset, run: &str) -> Result<(), ModelError> {
        self.keeping_prep(|pipe| pipe.load_run_after_prep(dataset, run))
    }

    fn params(&self) -> Value {
        self.model.params()
    }

    fn learned(&self) -> Value {
        self.model.learned()
    }

    fn write_weights(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.model.write_weights(out)
    }

    fn try_load(&mut self, learned: Value, weights: &[u8], target: &str) -> Result<(), ModelError> {
        self.model.try_load(learned, weights, target)
    }

    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        self.model.try_set_params(params)
    }

    /// Scores the model on the preprocessed rows, like `score`.
    fn try_evaluate(&self, dataset: &Dataset, target: &str, scoring: &str) -> Result<f64, ModelError> {
        self.model.try_evaluate(&self.scored(dataset, target)?, target, scoring)
    }

    /// Predicts from the preprocessed rows, like `predict`.
    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        self.model.try_predict_method(&self.prep.try_transform(dataset)?, method)
    }

    fn is_classifier(&self) -> bool {
        self.model.is_classifier()
    }

    fn has_predict_proba(&self) -> bool {
        self.model.has_predict_proba()
    }

    fn run(&self) -> Option<&CachedRun> {
        self.model.run()
    }

    fn set_run(&mut self, run: Option<CachedRun>) {
        self.model.set_run(run)
    }

    fn forget(&mut self) {
        self.model.forget()
    }

    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn loss_curve(&self) -> Option<Vec<f64>> {
        self.model.loss_curve()
    }

    fn validation_curve(&self) -> Option<Vec<f64>> {
        self.model.validation_curve()
    }
}

impl<M: Regressor> Regressor for Pipeline<M> {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        let features: Dataset = self.prep.try_transform(dataset)?;
        self.model.try_predict(&features)
    }

    /// Scores the model on the preprocessed rows, so a score on the training rows is recorded
    /// as one.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        let scored: Dataset = self.scored(dataset, target)?;
        crate::metadata::models::scoring_as(self.trained_as(dataset, target), || self.model.try_score(&scored, target))
    }
}

impl<M: Classifier> Classifier for Pipeline<M> {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        let features: Dataset = self.prep.try_transform(dataset)?;
        self.model.try_predict(&features)
    }

    fn try_predict_proba(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        let features: Dataset = self.prep.try_transform(dataset)?;
        self.model.try_predict_proba(&features)
    }

    /// Scores the model on the preprocessed rows, like the regressor's `score`.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        let scored: Dataset = self.scored(dataset, target)?;
        crate::metadata::models::scoring_as(self.trained_as(dataset, target), || self.model.try_score(&scored, target))
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::{metrics::try_r2_score, models::DummyRegressor, preprocess::StandardScaler, steps};

    #[test]
    fn fit_learns_from_train_rows_and_predict_ignores_the_target() {
        let train: Dataset = Dataset::new(
            df!("x" => [1.0, 2.0, 3.0], "y" => [1.0, 2.0, 6.0]).unwrap(),
            "",
        );
        let test: Dataset = Dataset::new(df!("x" => [4.0, 5.0], "y" => [3.0, 7.0]).unwrap(), "");
        let prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &[], steps![StandardScaler::new()]);
        let mut pipe = Pipeline::new(prep, DummyRegressor::new());
        pipe.fit(&train, "y");
        // `&[]` read `x` only, at fit and at predict, though `test` has `y` too.
        assert_eq!(pipe.prep.get_feature_names_out(), ["num__x"]);
        let predicted: Series = pipe.predict(&test);
        assert_eq!(predicted.name().as_str(), "y");
        assert_eq!(
            predicted
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<f64>>(),
            [3.0, 3.0]
        );
        let y: &Series = test.dataframe.column("y").unwrap().as_materialized_series();
        assert_eq!(pipe.score(&test, "y"), try_r2_score(y, &predicted).unwrap());
    }

    #[test]
    fn errors_name_the_problem() {
        let ds: Dataset = Dataset::new(df!("x" => [1.0, 2.0], "y" => [1.0, 2.0]).unwrap(), "");
        let prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &[], steps![StandardScaler::new()]);
        let mut pipe = Pipeline::new(prep, DummyRegressor::new());
        assert!(pipe.try_predict(&ds).is_err());
        assert!(matches!(
            pipe.try_fit(&ds, "nope"),
            Err(ModelError::Dataset(_))
        ));
    }
}
