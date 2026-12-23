//! [`StackingClassifier`] and [`StackingRegressor`]: models that learn from the out-of-fold
//! predictions of other models, like scikit-learn's.
//!
//! `fit` gets, for each model, its out-of-fold predictions ([`cross_val_predict`]) and a copy
//! trained on all the rows; the final model then trains on the out-of-fold columns. `predict`
//! runs every model on the new rows and gives their predictions to the final model. The
//! models can be of different kinds, so they are held as `Box<dyn AnyModel>`.
//!
//! [`cross_val_predict`]: crate::models::cross_val_predict

use polars::prelude::{Column, DataFrame, DataType, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::{
    dataset::Dataset,
    error::OrFatal,
    metadata::models::CachedRun,
    models::{
        Classifier, Holds, LogisticRegression, Model, ModelError, Regressor, RidgeCV, bad_learned,
        check,
        folds::{Cv, Fold, oof},
        label_target,
        shap::Explanation,
        trainable,
    },
};

/// A model of any kind that a stack can hold and copy: every rusmlai model is one.
pub trait AnyModel: Model + Send + Sync {
    /// A copy in a box.
    fn clone_box(&self) -> Box<dyn AnyModel>;
}

impl<T: Model + Clone + Send + Sync + 'static> AnyModel for T {
    fn clone_box(&self) -> Box<dyn AnyModel> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn AnyModel> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

impl Model for Box<dyn AnyModel> {
    fn target(&self) -> Option<&str> {
        (**self).target()
    }

    fn cant_save(&self) -> Option<ModelError> {
        (**self).cant_save()
    }

    fn holds(&self) -> Holds<'_> {
        (**self).holds()
    }

    fn picks_columns(&self) -> bool {
        (**self).picks_columns()
    }

    fn query(&self) -> Option<&str> {
        (**self).query()
    }

    fn shared_setting(&self, rows: usize) -> Option<&'static str> {
        (**self).shared_setting(rows)
    }

    fn try_train_each(
        &mut self,
        candidates: &[Value],
        dataset: &Dataset,
        target: &str,
        each: &mut crate::models::Each,
    ) -> Result<(), ModelError> {
        (**self).try_train_each(candidates, dataset, target, each)
    }

    fn checks_own_rows(&self) -> bool {
        (**self).checks_own_rows()
    }

    fn prep_state(&self) -> Result<Option<Value>, ModelError> {
        (**self).prep_state()
    }

    fn try_restore_prep(&mut self, state: Value) -> Result<(), ModelError> {
        (**self).try_restore_prep(state)
    }

    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        (**self).try_train(dataset, target)
    }
    fn try_train_weighted(
        &mut self,
        dataset: &Dataset,
        target: &str,
        weights: &[f32],
    ) -> Option<Result<(), ModelError>> {
        (**self).try_train_weighted(dataset, target, weights)
    }
    fn params(&self) -> Value {
        (**self).params()
    }
    fn learned(&self) -> Value {
        (**self).learned()
    }
    fn write_weights(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        (**self).write_weights(out)
    }
    fn try_load(&mut self, learned: Value, weights: &[u8], target: &str) -> Result<(), ModelError> {
        (**self).try_load(learned, weights, target)
    }
    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
        (**self).try_set_params(params)
    }
    fn try_evaluate(
        &self,
        dataset: &Dataset,
        target: &str,
        scoring: &str,
    ) -> Result<f64, ModelError> {
        (**self).try_evaluate(dataset, target, scoring)
    }
    fn try_explain(
        &self,
        dataset: &Dataset,
        background: Option<&Dataset>,
    ) -> Result<Explanation, ModelError> {
        (**self).try_explain(dataset, background)
    }

    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        (**self).try_predict_method(dataset, method)
    }
    fn is_classifier(&self) -> bool {
        (**self).is_classifier()
    }
    fn has_predict_proba(&self) -> bool {
        (**self).has_predict_proba()
    }
    fn run(&self) -> Option<&CachedRun> {
        (**self).run()
    }
    fn set_run(&mut self, run: Option<CachedRun>) {
        (**self).set_run(run)
    }
    fn forget(&mut self) {
        (**self).forget()
    }
    fn name(&self) -> &'static str {
        (**self).name()
    }
    fn loss_curve(&self) -> Option<Vec<f64>> {
        (**self).loss_curve()
    }
    fn validation_curve(&self) -> Option<Vec<f64>> {
        (**self).validation_curve()
    }
    fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        (**self).try_fit(dataset, target)
    }
    fn try_load_run(&mut self, dataset: &Dataset, run: &str) -> Result<(), ModelError> {
        (**self).try_load_run(dataset, run)
    }
}

/// Names a stack's settings use, which a model can't take.
const RESERVED: [&str; 4] = ["final_estimator", "cv", "stack_method", "passthrough"];

/// What both stacks hold.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Stack {
    pub(crate) estimators: Vec<(String, Box<dyn AnyModel>)>,
    final_estimator: Box<dyn AnyModel>,
    pub(crate) cv: Cv,
    pub(crate) stack_method: String,
    pub(crate) passthrough: bool,
    pub(crate) estimators_: Vec<Box<dyn AnyModel>>,
    pub(crate) final_estimator_: Option<Box<dyn AnyModel>>,
    pub(crate) stack_method_: Vec<String>,
    /// The names of the columns each model gives the final one.
    pub(crate) outputs_: Vec<Vec<String>>,
    /// The target's classes, sorted: the numbers `"predict"` of a text target becomes.
    pub(crate) classes: Vec<String>,
    /// The target's type, for Python's copy of the classes.
    dtype: DataType,
    pub(crate) feature_names_in_: Vec<String>,
    target: Option<String>,
    /// A `StackingClassifier`: a regressor has no classes and no class-only `stack_method`.
    pub(crate) classifier: bool,
}

/// The columns of a model's output that the final model reads, under their names there: one for
/// a prediction or the second class of two, else one per class.
fn kept(name: &str, columns: &[Column]) -> Vec<(String, Column)> {
    match columns {
        [one] | [_, one] => vec![(name.into(), one.clone())],
        many => many
            .iter()
            .map(|column| (format!("{name}_{}", column.name()), column.clone()))
            .collect(),
    }
}

impl Stack {
    fn new(final_estimator: Box<dyn AnyModel>, classifier: bool) -> Self {
        Self {
            estimators: Vec::new(),
            final_estimator,
            cv: Cv::Folds(5),
            stack_method: "auto".into(),
            passthrough: false,
            estimators_: Vec::new(),
            final_estimator_: None,
            stack_method_: Vec::new(),
            outputs_: Vec::new(),
            classes: Vec::new(),
            dtype: DataType::String,
            feature_names_in_: Vec::new(),
            target: None,
            classifier,
        }
    }

    #[track_caller]
    fn add(&mut self, name: &str, model: Box<dyn AnyModel>) {
        let free: bool = !name.is_empty()
            && !name.contains("__")
            && !RESERVED.contains(&name)
            && self.estimators.iter().all(|(other, _)| other != name);
        check(
            free,
            "name",
            name,
            "a new name, not empty, without \"__\", and not a setting of the stack",
        );
        self.estimators.push((name.into(), model));
    }

    /// The method each model's columns come from: `stack_method`, or with `"auto"` the first
    /// the model has of `predict_proba`, `decision_function` (a classifier without
    /// probabilities, `RidgeClassifier`) and `predict`, as scikit-learn.
    fn method(&self, model: &dyn AnyModel) -> String {
        match self.stack_method.as_str() {
            "auto" if model.has_predict_proba() => "predict_proba".into(),
            "auto" if model.is_classifier() => "decision_function".into(),
            "auto" => "predict".into(),
            other => other.into(),
        }
    }

    fn train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        if self.estimators.is_empty() {
            return Err(ModelError::MissingSetting {
                setting: "estimators",
                reason: "add one model or more with .add(name, model)",
            });
        }
        self.cv.check_without_groups()?;
        let ranker: Option<&str> = self
            .estimators
            .iter()
            .find(|(_, model)| model.query().is_some())
            .map(|(name, _)| name.as_str());
        crate::models::rule(
            ranker.is_none(),
            "estimators",
            format!("the ranker '{}'", ranker.unwrap_or_default()),
            "models that learn from single rows: the folds of a stack would cut its queries",
        )?;
        // A `Pipeline` picks its own columns after its steps; the others train without the
        // identifier and constant ones.
        let whole: &Dataset = dataset;
        let reduced: Option<Dataset> = trainable(dataset, target)?;
        let dataset: &Dataset = reduced.as_ref().unwrap_or(dataset);
        let methods: Vec<String> = self
            .estimators
            .iter()
            .map(|(_, m)| self.method(m.as_ref()))
            .collect();
        // The same folds for every model, as scikit-learn makes them once for the stack.
        let folds: Vec<Fold> = self.cv.folds(dataset, target, self.classifier)?;
        // Each model's out-of-fold columns and its copy trained on every row, all in parallel.
        let trained: Vec<(Dataset, Box<dyn AnyModel>)> = THREAD_POOL.install(|| {
            (self.estimators.par_iter().zip(&methods))
                .map(|((_, model), method)| {
                    let dataset: &Dataset = if model.picks_columns() {
                        whole
                    } else {
                        dataset
                    };
                    let (columns, full) = rayon::join(
                        || oof(model, dataset, target, &folds, method),
                        || {
                            let mut full: Box<dyn AnyModel> = crate::models::fresh(model);
                            full.try_train(dataset, target).map(|()| full)
                        },
                    );
                    Ok((columns?, full?))
                })
                .collect::<Result<_, ModelError>>()
        })?;
        let (columns, fitted): (Vec<Dataset>, Vec<Box<dyn AnyModel>>) = trained.into_iter().unzip();
        // The frame `meta` reads passthrough columns from, so a left-out column is not one.
        let feature_names_in_: Vec<String> = dataset
            .columns()
            .into_iter()
            .filter(|c| c != target)
            .collect();
        let classes: Vec<String> = match self.classifier {
            true => label_target(dataset, target)
                .map(|l| l.0)
                .unwrap_or_default(),
            false => Vec::new(), // an integer target of a regressor has values, not classes
        };
        let named = self
            .estimators
            .iter()
            .zip(&columns)
            .map(|((name, _), out)| {
                kept(name, out.dataframe().columns())
                    .into_iter()
                    .map(|(label, _)| label)
                    .collect()
            });
        let outputs_: Vec<Vec<String>> = named.collect();
        let mut meta: DataFrame =
            self.meta(columns, &methods, dataset, &feature_names_in_, &classes)?;
        // The target under a name no column has, so a model named like the target keeps its
        // column (scikit-learn passes y apart).
        let mut inner: String = target.to_string();
        while meta
            .get_column_names()
            .iter()
            .any(|name| name.as_str() == inner)
        {
            inner.push('_');
        }
        meta.with_column(
            dataset
                .column(target)?
                .clone()
                .with_name(inner.as_str().into()),
        )?;
        let mut last: Box<dyn AnyModel> = crate::models::fresh(&self.final_estimator);
        last.try_train(&Dataset::new(meta, ""), &inner)?;
        (self.estimators_, self.final_estimator_, self.stack_method_) =
            (fitted, Some(last), methods);
        (self.outputs_, self.classes, self.dtype) =
            (outputs_, classes, dataset.column(target)?.dtype().clone());
        self.feature_names_in_ = feature_names_in_;
        self.target = Some(target.into());
        Ok(())
    }

    /// The final model's input: each model's columns (one for a prediction or the second
    /// class of two, else one per class, named `{model}_{class}`), then with `passthrough`
    /// the features themselves.
    fn meta(
        &self,
        outputs: Vec<Dataset>,
        methods: &[String],
        dataset: &Dataset,
        features: &[String],
        classes: &[String],
    ) -> Result<DataFrame, ModelError> {
        let height: usize = dataset.height();
        let mut columns: Vec<Column> = Vec::new();
        for (((name, model), output), method) in self.estimators.iter().zip(outputs).zip(methods) {
            for (label, column) in kept(name, output.dataframe().columns()) {
                let taken: bool = columns.iter().any(|c| c.name() == label.as_str());
                let expected: &str =
                    "model names that don't run into another model's name and class";
                crate::models::rule(
                    !taken,
                    "add",
                    format!("models whose outputs are both named '{label}'"),
                    expected,
                )?;
                // A classifier's predicted label goes to the final model as its class's place,
                // as scikit-learn's label encoding does: text or numbers, so renaming the classes
                // 0, 1 to 10, 100 changes nothing.
                let column: Column =
                    match method == "predict" && model.is_classifier() && !classes.is_empty() {
                        true => {
                            let text: Column = crate::utils::as_text(&column)?;
                            let places: Vec<Option<f64>> = text
                                .str()?
                                .iter()
                                .map(|v| {
                                    v.and_then(|v| classes.iter().position(|c| c == v))
                                        .map(|i| i as f64)
                                })
                                .collect();
                            Column::new(column.name().clone(), places)
                        }
                        false => column,
                    };
                columns.push(column.with_name(label.into()));
            }
        }
        if self.passthrough {
            for feature in features {
                let taken: bool = columns.iter().any(|c| c.name() == feature);
                let value: String =
                    format!("a model whose columns are named like the feature '{feature}'");
                crate::models::rule(
                    !taken,
                    "passthrough",
                    value,
                    "model names that are not feature names, with passthrough(true)",
                )?;
                columns.push(crate::models::fitted_column(dataset, feature)?.clone());
            }
        }
        Ok(DataFrame::new(height, columns)?)
    }

    fn transform(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        if self.final_estimator_.is_none() {
            return Err(ModelError::NotFitted { model: "Stacking" });
        }
        let outputs: Vec<Dataset> = THREAD_POOL.install(|| {
            (self.estimators_.par_iter().zip(&self.stack_method_))
                .map(|(model, method)| model.try_predict_method(dataset, method))
                .collect::<Result<_, ModelError>>()
        })?;
        Ok(Dataset::new(
            self.meta(
                outputs,
                &self.stack_method_,
                dataset,
                &self.feature_names_in_,
                &self.classes,
            )?,
            "",
        ))
    }

    fn final_output(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
        let meta: Dataset = self.transform(dataset)?;
        let last: &dyn AnyModel = self
            .final_estimator_
            .as_deref()
            .ok_or(ModelError::NotFitted { model: "Stacking" })?;
        last.try_predict_method(&meta, method)
    }

    fn params(&self) -> Value {
        let mut params: Map<String, Value> = Map::new();
        for (name, model) in &self.estimators {
            params.insert(
                name.clone(),
                json!({ "model": model.name(), "params": model.params() }),
            );
        }
        let last: &dyn AnyModel = self.final_estimator.as_ref();
        params.insert(
            "final_estimator".into(),
            json!({ "model": last.name(), "params": last.params() }),
        );
        params.insert(
            "cv".into(),
            serde_json::to_value(&self.cv).unwrap_or_default(),
        );
        params.insert("stack_method".into(), self.stack_method.clone().into());
        params.insert("passthrough".into(), self.passthrough.into());
        Value::Object(params)
    }

    /// Sets what `params()` gave back, on a copy, so an error changes nothing: every key is a
    /// model of the stack (its settings under its own name) or a setting of the stack.
    fn set_params(&mut self, params: Value) -> Result<(), ModelError> {
        let given: &Map<String, Value> = params
            .as_object()
            .ok_or_else(|| bad_learned("a stack's settings are not a JSON object".into()))?;
        let mut next: Stack = self.clone();
        for (key, value) in given {
            match key.as_str() {
                "cv" => {
                    let cv: Cv = serde_json::from_value(value.clone())?;
                    cv.check_without_groups()?;
                    next.cv = cv;
                }
                "stack_method" => {
                    let method: String = serde_json::from_value(value.clone())?;
                    // scikit-learn's StackingRegressor always predicts.
                    let methods: &[&str] = if next.classifier {
                        &["auto", "predict_proba", "decision_function", "predict"]
                    } else {
                        &["auto", "predict"]
                    };
                    let expected: &str = match next.classifier {
                        true => "\"auto\", \"predict_proba\", \"decision_function\" or \"predict\"",
                        false => "\"auto\" or \"predict\" (a regressor's models predict)",
                    };
                    crate::models::rule(
                        methods.contains(&method.as_str()),
                        "stack_method",
                        &method,
                        expected,
                    )?;
                    next.stack_method = method;
                }
                "passthrough" => next.passthrough = serde_json::from_value(value.clone())?,
                "final_estimator" => set_named(&mut next.final_estimator, value)?,
                name => match next.estimators.iter_mut().find(|(own, _)| own == name) {
                    Some((_, model)) => set_named(model, value)?,
                    None => crate::models::rule(
                        false,
                        "params",
                        name,
                        "a model of the stack, final_estimator, cv, stack_method or passthrough",
                    )?,
                },
            }
        }
        *self = next;
        Ok(())
    }

    /// Unfitted, as scikit-learn's `clone`: the models it holds are the settings, not fits.
    fn forget(&mut self) {
        (self.estimators_, self.final_estimator_, self.stack_method_) =
            (Vec::new(), None, Vec::new());
        (self.feature_names_in_, self.target, self.classes) = (Vec::new(), None, Vec::new());
    }

    /// scikit-learn's rule: a classifier stack holds classifiers, a regressor stack regressors.
    fn check_kinds(&self, classifier: bool) -> Result<(), ModelError> {
        match self
            .estimators
            .iter()
            .find(|(_, model)| model.is_classifier() != classifier)
        {
            Some((name, model)) => Err(ModelError::InvalidSetting {
                setting: "add",
                value: format!("'{name}', a {}", model.name()),
                expected: if classifier {
                    "classifiers in a StackingClassifier"
                } else {
                    "regressors in a StackingRegressor"
                },
            }),
            None => Ok(()),
        }
    }
}

/// Sets `model` from `{"model": name, "params": ...}`, refusing another model's name.
fn set_named(model: &mut Box<dyn AnyModel>, value: &Value) -> Result<(), ModelError> {
    let name: &str = value["model"].as_str().unwrap_or_default();
    crate::models::rule(
        name == model.name(),
        "model",
        name,
        "the name of the model whose settings these are",
    )?;
    model.try_set_params(value["params"].clone())
}

/// The builder methods, `Model` impl and fitted values both stacks share.
macro_rules! stacking_model {
    ($name:ident, $kind:ident, $final_doc:literal) => {
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Adds a model under `name`, like an entry of scikit-learn's `estimators`. The
            /// name labels its columns and its settings (`name__max_depth` in a search).
            #[track_caller]
            pub fn add<M: Model + Clone + Send + Sync + 'static>(mut self, name: &str, model: M) -> Self {
                self.stack.add(name, Box::new(model));
                self
            }

            #[doc = $final_doc]
            pub fn final_estimator<M: Model + Clone + Send + Sync + 'static>(mut self, model: M) -> Self {
                self.stack.final_estimator = Box::new(model);
                self
            }

            /// The folds of the out-of-fold predictions: a count (default 5) or a splitter
            /// such as `KFold::new().shuffle(true)`.
            #[track_caller]
            pub fn cv(mut self, cv: impl Into<Cv>) -> Self {
                let cv: Cv = cv.into();
                cv.check_without_groups().or_fatal();
                self.stack.cv = cv;
                self
            }

            /// `true` also gives the final model the features themselves. Default `false`.
            pub fn passthrough(mut self, passthrough: bool) -> Self {
                self.stack.passthrough = passthrough;
                self
            }

            /// The models trained on all the rows, in the order they were added; empty before
            /// `fit`.
            pub fn estimators_(&self) -> &[Box<dyn AnyModel>] {
                &self.stack.estimators_
            }

            /// The final model, trained on the out-of-fold columns; `None` before `fit`.
            pub fn final_estimator_(&self) -> Option<&dyn AnyModel> {
                self.stack.final_estimator_.as_deref()
            }

            /// The method each model's columns came from.
            pub fn stack_method_(&self) -> &[String] {
                &self.stack.stack_method_
            }

            /// The feature columns `fit` saw.
            pub fn feature_names_in_(&self) -> &[String] {
                &self.stack.feature_names_in_
            }

            /// What the final model reads for `dataset`: each model's predictions, as columns
            /// named after it, like scikit-learn's `transform`.
            #[track_caller]
            pub fn transform(&self, dataset: &Dataset) -> Dataset {
                self.try_transform(dataset).or_fatal()
            }

            /// [`Self::transform`] that returns the error.
            pub fn try_transform(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
                self.stack.transform(dataset)
            }

            /// The final model's prediction, named after the target.
            fn predicted(&self, dataset: &Dataset) -> Result<Series, ModelError> {
                let out: Dataset = self.stack.final_output(dataset, "predict")?;
                let target: &str = self.stack.target.as_deref().unwrap_or("");
                Ok(out.into_dataframe().columns()[0].as_materialized_series().clone().with_name(target.into()))
            }
        }

        impl Model for $name {
            fn target(&self) -> Option<&str> {
                self.stack.target.as_deref()
            }

            /// Every model's out-of-fold predictions and its copy on all the rows, then the
            /// final model on the out-of-fold columns.
            fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                // Nothing changes until the whole stack trained: a failed fit keeps the old one.
                let classes: Vec<String> = self.check_target(dataset, target)?;
                self.stack.train(dataset, target)?;
                self.keep_classes(classes);
                Ok(())
            }

            /// A stack is not kept in the model cache: it only trains.
            fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
                self.try_train(dataset, target)
            }

            /// A stack holding a `Pipeline` gets every column: it leaves out the identifier
            /// and constant ones for its other models itself.
            fn picks_columns(&self) -> bool {
                self.stack.estimators.iter().any(|(_, model)| model.picks_columns())
            }

            fn forget(&mut self) {
                self.stack.forget();
                self.keep_classes(Vec::new());
            }

            fn params(&self) -> Value {
                self.stack.params()
            }

            fn learned(&self) -> Value {
                let mut learned: Value = json!({ "feature_names_in_": self.stack.feature_names_in_, "stack_method_": self.stack.stack_method_ });
                // The classes of a classifier, which the model charts read.
                if !self.stack.classes.is_empty() {
                    learned["classes_"] = json!(self.stack.classes);
                    learned["dtype"] = json!(self.stack.dtype);
                }
                learned
            }

            fn try_load(&mut self, _: Value, _: &[u8], _: &str) -> Result<(), ModelError> {
                Err(bad_learned("a stack is not kept in the model cache".into()))
            }

            fn holds(&self) -> Holds<'_> {
                Holds::Stack(&self.stack)
            }

            /// A stack is not saved: `load` could not rebuild its boxed models.
            fn cant_save(&self) -> Option<ModelError> {
                Some(ModelError::CantSave { model: self.name(), hint: "save each of its models, then build it again" })
            }

            fn try_set_params(&mut self, params: Value) -> Result<(), ModelError> {
                self.stack.set_params(params)
            }

            fn try_evaluate(&self, dataset: &Dataset, target: &str, scoring: &str) -> Result<f64, ModelError> {
                paste_kind!($kind, evaluate)(self, dataset, target, scoring)
            }

            fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError> {
                // scikit-learn's stack has its final model's decision function too.
                if method == "decision_function" && self.is_classifier() {
                    return self.stack.final_output(dataset, method);
                }
                paste_kind!($kind, predict)(self, dataset, method)
            }

            fn is_classifier(&self) -> bool {
                stringify!($kind) == "classifier"
            }

            /// Probabilities only when the final model gives them (scikit-learn's `available_if`).
            fn has_predict_proba(&self) -> bool {
                self.is_classifier() && self.stack.final_estimator.has_predict_proba()
            }

            fn run(&self) -> Option<&CachedRun> {
                None
            }

            fn set_run(&mut self, _: Option<CachedRun>) {}

            fn name(&self) -> &'static str {
                stringify!($name)
            }
        }
    };
}

/// `crate::models::{evaluate,predict}_{classifier,regressor}`.
macro_rules! paste_kind {
    (classifier, evaluate) => {
        crate::models::evaluate_classifier
    };
    (regressor, evaluate) => {
        crate::models::evaluate_regressor
    };
    (classifier, predict) => {
        crate::models::predict_classifier
    };
    (regressor, predict) => {
        crate::models::predict_regressor
    };
}

/// A classifier that learns from the class probabilities of other models, scikit-learn's
/// `StackingClassifier`: the method behind most Kaggle Playground wins (a logistic regression
/// on many models' out-of-fold predictions).
///
/// Each model added with [`add`](Self::add) gives its out-of-fold `predict_proba` on the
/// training rows ([`cross_val_predict`](crate::models::cross_val_predict) with `cv`, stratified
/// by default); with two classes only the second class's column is kept, as in scikit-learn.
/// The final model ([`LogisticRegression`] by default) trains on those columns. Each model
/// also trains on all the rows, and `predict` uses those copies. Every fold of every model
/// trains in parallel on the Polars pool.
///
/// scikit-learn settings with no setter yet: `stack_method` other than `"auto"` (rusmlai's
/// classifiers have no `decision_function`), `n_jobs` (the Polars pool), `verbose`. A stack is
/// not kept in the model cache.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..60).map(|i| i as f64).collect();
/// let z: Vec<f64> = (0..60).map(|i| ((i * 7) % 11) as f64).collect();
/// let y: Vec<&str> = (0..60).map(|i| if i % 3 == 0 || i > 40 { "yes" } else { "no" }).collect();
/// let ds = Dataset::new(df!("x" => x, "z" => z, "y" => y).unwrap(), "");
/// let mut stack = StackingClassifier::new()
///     .add("tree", DecisionTreeClassifier::new().max_depth(3))
///     .add("logistic", LogisticRegression::new())
///     .cv(StratifiedKFold::new().shuffle(true));
/// stack.fit(&ds, "y");
/// assert_eq!(stack.transform(&ds).columns(), ["tree", "logistic"]); // P(yes) of each
/// assert_eq!(stack.classes_, ["no", "yes"]);
/// assert!(stack.score(&ds, "y") > 0.7); // scikit-learn's stack scores 0.733 here too
/// assert_eq!(stack.predict_proba(&ds).columns(), ["no", "yes"]);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.ensemble import StackingClassifier
/// from sklearn.linear_model import LogisticRegression
/// from sklearn.model_selection import StratifiedKFold
/// from sklearn.tree import DecisionTreeClassifier
/// i = np.arange(60)
/// ds = pd.DataFrame({"x": i * 1.0, "z": (i * 7 % 11) * 1.0, "y": np.where((i % 3 == 0) | (i > 40), "yes", "no")})
/// stack = StackingClassifier(
///     [("tree", DecisionTreeClassifier(max_depth=3, random_state=42)), ("logistic", LogisticRegression())],
///     cv=StratifiedKFold(5, shuffle=True, random_state=42),
/// ).fit(ds[["x", "z"]], ds["y"])
/// assert stack.transform(ds[["x", "z"]]).shape == (60, 2)
/// assert stack.classes_.tolist() == ["no", "yes"]
/// assert stack.score(ds[["x", "z"]], ds["y"]) > 0.7
/// ```
#[derive(Debug, Clone)]
pub struct StackingClassifier {
    stack: Stack,
    /// The classes of the target, sorted, learned by `fit`.
    pub classes_: Vec<String>,
}

stacking_model!(
    StackingClassifier,
    classifier,
    "The model that learns from the other models' columns, a classifier. Default `LogisticRegression::new()`, as in scikit-learn."
);

impl StackingClassifier {
    /// A stack with no models yet and a `LogisticRegression` on top, 5 stratified folds.
    pub fn new() -> Self {
        Self {
            stack: Stack::new(Box::new(LogisticRegression::new()), true),
            classes_: Vec::new(),
        }
    }

    fn keep_classes(&mut self, classes: Vec<String>) {
        self.classes_ = classes;
    }

    /// The target's classes, when the final model is a classifier and there are two or more.
    fn check_target(&self, dataset: &Dataset, target: &str) -> Result<Vec<String>, ModelError> {
        self.stack.check_kinds(true)?;
        if !self.stack.final_estimator.is_classifier() {
            return Err(ModelError::InvalidSetting {
                setting: "final_estimator",
                value: self.stack.final_estimator.name().into(),
                expected: "a classifier",
            });
        }
        let classes: Vec<String> = label_target(dataset, target)?.0;
        crate::models::two_classes(&classes, target)?;
        Ok(classes)
    }
}

impl Classifier for StackingClassifier {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        self.predicted(dataset)
    }

    fn try_predict_proba(&self, dataset: &Dataset) -> Result<Dataset, ModelError> {
        self.stack.final_output(dataset, "predict_proba")
    }
}

/// A regressor that learns from the predictions of other models, scikit-learn's
/// `StackingRegressor`.
///
/// Each model added with [`add`](Self::add) gives its out-of-fold predictions on the training
/// rows ([`cross_val_predict`](crate::models::cross_val_predict) with `cv`, 5 folds in row
/// order by default); the final model ([`RidgeCV`] by default, as in scikit-learn) trains on
/// those columns. Each model also trains on all the rows, and `predict` uses those copies.
///
/// scikit-learn settings with no setter yet: `n_jobs` (the Polars pool), `verbose`. A stack
/// is not kept in the model cache.
///
/// ```
/// use rusmlai::prelude::*;
/// let x: Vec<f64> = (0..50).map(|i| i as f64).collect();
/// let y: Vec<f64> = x.iter().map(|x| if *x < 25.0 { 2.0 * x } else { 80.0 - x }).collect();
/// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
/// let mut stack = StackingRegressor::new()
///     .add("linear", LinearRegression::new())
///     .add("tree", DecisionTreeRegressor::new().max_depth(4))
///     .cv(KFold::new().shuffle(true));
/// stack.fit(&ds, "y");
/// assert_eq!(stack.transform(&ds).columns(), ["linear", "tree"]);
/// assert!(stack.score(&ds, "y") > 0.95);
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.ensemble import StackingRegressor
/// from sklearn.linear_model import LinearRegression
/// from sklearn.model_selection import KFold
/// from sklearn.tree import DecisionTreeRegressor
/// x = np.arange(50.0)
/// ds = pd.DataFrame({"x": x, "y": np.where(x < 25, 2 * x, 80 - x)})
/// stack = StackingRegressor(
///     [("linear", LinearRegression()), ("tree", DecisionTreeRegressor(max_depth=4, random_state=42))],
///     cv=KFold(5, shuffle=True, random_state=42),
/// ).fit(ds[["x"]], ds["y"])
/// assert stack.transform(ds[["x"]]).shape == (50, 2)
/// assert stack.score(ds[["x"]], ds["y"]) > 0.95
/// ```
#[derive(Debug, Clone)]
pub struct StackingRegressor {
    stack: Stack,
}

stacking_model!(
    StackingRegressor,
    regressor,
    "The model that learns from the other models' columns, a regressor. Default `RidgeCV::new()`, as in scikit-learn."
);

impl StackingRegressor {
    /// A stack with no models yet and a `RidgeCV` on top, 5 folds.
    pub fn new() -> Self {
        Self {
            stack: Stack::new(Box::new(RidgeCV::new()), false),
        }
    }

    fn keep_classes(&mut self, _: Vec<String>) {}

    fn check_target(&self, _: &Dataset, _: &str) -> Result<Vec<String>, ModelError> {
        self.stack.check_kinds(false)?;
        if self.stack.final_estimator.is_classifier() {
            return Err(ModelError::InvalidSetting {
                setting: "final_estimator",
                value: self.stack.final_estimator.name().into(),
                expected: "a regressor",
            });
        }
        Ok(Vec::new())
    }
}

impl Regressor for StackingRegressor {
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError> {
        self.predicted(dataset)
    }
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::models::{DecisionTreeClassifier, StratifiedKFold};

    fn toy() -> Dataset {
        let x: Vec<f64> = (0..60).map(|i| i as f64).collect();
        let z: Vec<f64> = (0..60).map(|i| ((i * 7) % 11) as f64).collect();
        let y: Vec<&str> = (0..60)
            .map(|i| if i % 3 == 0 || i > 40 { "yes" } else { "no" })
            .collect();
        Dataset::new(df!("x" => x, "z" => z, "y" => y).unwrap(), "")
    }

    /// StackingClassifier([("ridge", RidgeClassifier()), ("tree", DecisionTreeClassifier(max_depth=3))],
    /// cv=StratifiedKFold(shuffle=True, random_state=42)): RidgeClassifier has no predict_proba,
    /// so "auto" reads its decision function.
    #[test]
    fn auto_reads_the_decision_function_of_a_classifier_without_probabilities() {
        let ds: Dataset = toy();
        let mut stack = StackingClassifier::new()
            .add("ridge", crate::models::RidgeClassifier::new())
            .add("tree", DecisionTreeClassifier::new().max_depth(3))
            .cv(StratifiedKFold::new().shuffle(true));
        stack.try_train(&ds, "y").unwrap();
        assert_eq!(
            stack.stack_method_(),
            ["decision_function", "predict_proba"]
        );
        assert!((stack.try_score(&ds, "y").unwrap() - 0.6833333333333333).abs() < 1e-12);
        let want = [
            -0.7354914310477875,
            -0.6825544994719664,
            -0.6692616834797086,
            -0.6163247519038876,
        ];
        let got: Vec<f64> = stack.transform(&ds).to_list("ridge");
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{got:?}"
        );
        // A model named like a feature would give two columns one name.
        let mut clash = StackingClassifier::new()
            .add("x", DecisionTreeClassifier::new())
            .passthrough(true);
        assert!(matches!(
            clash.try_train(&ds, "y"),
            Err(ModelError::InvalidSetting {
                setting: "passthrough",
                ..
            })
        ));
        // `load` can't rebuild a stack, so `save` writes nothing; a search is the same.
        let path = std::env::temp_dir().join(format!("rusmlai-stack-{}.bin", std::process::id()));
        assert!(matches!(
            stack.try_save(&path),
            Err(ModelError::CantSave { .. })
        ));
        let search = crate::models::GridSearchCV::new(DecisionTreeClassifier::new());
        assert!(matches!(
            search.try_save(&path),
            Err(ModelError::CantSave {
                model: "GridSearchCV",
                ..
            })
        ));
        assert!(!path.exists());
    }

    #[test]
    fn a_classifier_stack_matches_scikit_learn() {
        let ds: Dataset = toy();
        let mut stack = StackingClassifier::new()
            .add("tree", DecisionTreeClassifier::new().max_depth(3))
            .add("logistic", LogisticRegression::new())
            .cv(StratifiedKFold::new().shuffle(true));
        stack.try_train(&ds, "y").unwrap();
        assert!((stack.try_score(&ds, "y").unwrap() - 0.7333333333333333).abs() < 1e-12);
        let last: Value = stack.final_estimator_().unwrap().learned();
        let coef: Vec<f64> = serde_json::from_value(last["coef_"][0].clone()).unwrap();
        assert!(
            (coef[0] - 1.22099503).abs() < 1e-3 && (coef[1] - 1.0920786).abs() < 1e-3,
            "{coef:?}"
        );
        let meta: Dataset = stack.transform(&ds);
        let want = [
            (1.0, 0.14822042),
            (0.28125, 0.1673451),
            (0.28125, 0.1704119),
            (0.5, 0.1917553),
        ];
        for (i, (tree, logistic)) in want.iter().enumerate() {
            assert!((meta.to_list("tree")[i] - tree).abs() < 1e-12);
            assert!((meta.to_list("logistic")[i] - logistic).abs() < 1e-6);
        }
    }

    #[test]
    fn a_regressor_stack_matches_scikit_learn() {
        use crate::models::{DecisionTreeRegressor, KFold, LinearRegression};
        let x: Vec<f64> = (0..50).map(f64::from).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| if *x < 25.0 { 2.0 * x } else { 80.0 - x })
            .collect();
        let ds: Dataset = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
        let mut stack = StackingRegressor::new()
            .add("linear", LinearRegression::new())
            .add("tree", DecisionTreeRegressor::new().max_depth(4))
            .cv(KFold::new().shuffle(true));
        stack.try_train(&ds, "y").unwrap();
        assert!((stack.try_score(&ds, "y").unwrap() - 0.9662124199003568).abs() < 1e-9);
        let last: Value = stack.final_estimator_().unwrap().learned();
        assert_eq!(last["alpha_"], 10.0);
        let coef: Vec<f64> = serde_json::from_value(last["ridge"]["coef_"].clone()).unwrap();
        assert!(
            (coef[0] + 0.1804999511779109).abs() < 1e-9
                && (coef[1] - 1.0521494471724318).abs() < 1e-9
        );
    }

    #[test]
    fn a_model_named_like_the_target_keeps_its_column() {
        use crate::models::{DummyRegressor, LinearRegression};
        // scikit-learn: a 2-fold stack of LinearRegression on x = 0..7, y = 2x + 1 predicts 17
        // at x = 8, whatever the model's name.
        let x: Vec<f64> = (0..8).map(f64::from).collect();
        let y: Vec<f64> = x.iter().map(|x| 2.0 * x + 1.0).collect();
        let ds: Dataset = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
        let new: Dataset = Dataset::new(df!("x" => [8.0]).unwrap(), "");
        for name in ["base", "y"] {
            let mut stack = StackingRegressor::new()
                .add(name, LinearRegression::new())
                .add("dummy", DummyRegressor::new())
                .cv(2usize)
                .final_estimator(LinearRegression::new());
            stack.try_train(&ds, "y").unwrap();
            let predicted: f64 = stack
                .try_predict(&new)
                .unwrap()
                .f64()
                .unwrap()
                .get(0)
                .unwrap();
            assert!((predicted - 17.0).abs() < 1e-9, "{name}: {predicted}");
            let mut alone = StackingRegressor::new()
                .add(name, LinearRegression::new())
                .cv(2usize);
            alone.try_train(&ds, "y").unwrap();
        }
    }

    #[test]
    fn a_stack_reaches_its_models_settings_and_refuses_bad_ones() {
        let stack = StackingClassifier::new().add("tree", DecisionTreeClassifier::new());
        let mut search = crate::models::GridSearchCV::new(stack)
            .param_grid("tree__max_depth", [1, 3])
            .param_grid("final_estimator__C", [0.1, 1.0])
            .cv(3);
        search.try_train(&toy(), "y").unwrap();
        assert_eq!(search.cv_results_.height(), 4);
        let empty = StackingClassifier::new();
        assert!(matches!(
            empty.clone().try_train(&toy(), "y"),
            Err(ModelError::MissingSetting { .. })
        ));
        let wrong = StackingClassifier::new()
            .add("t", DecisionTreeClassifier::new())
            .final_estimator(RidgeCV::new());
        assert!(matches!(
            wrong.clone().try_train(&toy(), "y"),
            Err(ModelError::InvalidSetting { .. })
        ));
    }
}
