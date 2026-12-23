//! Every model: [`Model`], the trait they share, [`Regressor`] and [`Classifier`] on top of it,
//! [`ModelError`], and one file per model family ([`dummy`], [`linear`], [`logistic`], [`tree`], [`forest`], [`bagging`]).

use std::fmt::Debug;

pub mod adaboost;
pub mod bagging;
pub mod bayes;
pub mod boosting;
pub mod catboost;
pub(crate) mod constraints;
pub(crate) mod design;
pub(crate) mod dropout;
pub mod dummy;
pub(crate) mod export;
pub mod folds;
pub mod forest;
pub mod hill;
pub(crate) mod hist;
pub mod importance;
pub mod lightgbm;
pub mod linear;
pub mod logistic;
pub mod persist;
pub(crate) mod rank;
pub mod search;
pub mod shap;
pub(crate) mod skops;
pub mod stacking;
pub mod summary;
pub mod tree;
pub mod xgboost;

pub use adaboost::AdaBoostClassifier;
pub use bagging::{BaggingClassifier, BaggingRegressor};
pub use bayes::{CategoricalNB, GaussianNB, MinCategories};
pub use boosting::{HistGradientBoostingClassifier, HistGradientBoostingRegressor};
pub use catboost::{CatBoostClassifier, CatBoostRegressor};
pub use constraints::Interactions;
pub use dummy::DummyRegressor;
pub use folds::{
    Cv, GroupKFold, KFold, RepeatedKFold, ShuffleSplit, StratifiedKFold, TimeSeriesSplit,
    cross_val_predict, try_cross_val_predict,
};
pub use forest::{
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
};
pub use hill::HillClimbing;
pub use importance::{permutation_importance, try_permutation_importance};
pub use lightgbm::{LGBMClassifier, LGBMRanker, LGBMRegressor};
pub use linear::{ElasticNet, Lasso, LinearRegression, Ridge, RidgeCV, RidgeClassifier};
pub use logistic::{Cs, LogisticRegression, LogisticRegressionCV};
pub use search::{
    Distribution, ErrorScore, GridSearchCV, LearningCurve, RandomizedSearchCV, Refit, Scoring,
    TrainSizes, cross_val_score, learning_curve, try_cross_val_score, try_learning_curve,
    try_validation_curve, validation_curve,
};
pub use shap::{Explanation, LinearExplainer, TreeExplainer};
pub use stacking::{AnyModel, StackingClassifier, StackingRegressor};
pub use summary::OlsSummary;
pub use tree::{
    ClassWeight, DecisionTreeClassifier, DecisionTreeRegressor, compute_sample_weight,
    try_compute_sample_weight,
};
pub use xgboost::{XGBClassifier, XGBRanker, XGBRegressor};

use indexmap::IndexMap;
use polars::{
    error::PolarsError,
    prelude::{DataFrame, DataType, IntoLazy, NamedFrom, Series, lit},
};
use serde_json::Value;
use thiserror::Error;

use crate::{
    dataset::{Dataset, error::DatasetError},
    error::{OrFatal, warn},
    metadata::{
        dataset::stats::NumericStats,
        models::{self, CachedRun},
    },
    metrics::{
        score_scorer, try_accuracy_score, try_balanced_accuracy_score, try_log_loss, try_r2_score,
        try_regression_scores, try_roc_auc_score,
    },
    preprocess::{LabelEncoder, Transform, error::PreprocessError},
    utils::col,
};

/// What can fail while fitting, predicting or scoring a model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ModelError {
    /// A column lookup failed, for example a text target.
    #[error(transparent)]
    Dataset(#[from] DatasetError),

    /// The preprocessing of a [`Pipeline`](crate::pipeline::Pipeline) failed.
    #[error(transparent)]
    Preprocess(#[from] PreprocessError),

    /// The rows of a fold could not be taken.
    #[error(transparent)]
    Split(#[from] crate::dataset::split::SplitError),

    /// A Polars query failed.
    #[error("{}", crate::utils::polars_message(.0))]
    Polars(#[from] PolarsError),

    /// `predict` or `score` ran before `fit`.
    #[error("{model} is not fitted: call fit first")]
    NotFitted {
        /// The model's name.
        model: &'static str,
    },

    /// The model gives scores, not probabilities, like scikit-learn's (which has no
    /// `predict_proba` for it).
    #[error(
        "{model} has no predict_proba, like scikit-learn's: use its decision_function, or a model with probabilities such as LogisticRegression"
    )]
    NoProbabilities {
        /// The model's name.
        model: &'static str,
    },

    /// The target has nulls, so a model can't learn from those rows.
    #[error(
        "target '{column}' has {nulls} {}; drop those rows or fill them before fit, like scikit-learn",
        nulls_word(*.nulls)
    )]
    TargetNulls {
        /// The target column.
        column: String,
        /// How many nulls.
        nulls: usize,
    },

    /// A setting that another setting needs is missing.
    #[error("{setting} must be set: {reason}")]
    MissingSetting {
        /// The setting.
        setting: &'static str,
        /// Why it is needed.
        reason: &'static str,
    },

    /// The model got no feature column.
    #[error("the dataset has no feature columns besides the target '{target}'")]
    NoFeatures {
        /// The target column.
        target: String,
    },

    /// `predict` or `score` got data without a feature that `fit` saw.
    #[error(
        "the model needs column '{column}', which fit saw but this dataset doesn't have.{} Its columns: {available}",
        crate::utils::did_you_mean(.column, .available)
    )]
    MissingFeature {
        /// The missing column.
        column: String,
        /// The dataset's column names, joined by ", ".
        available: String,
    },

    /// A feature is text (or another type that is not a number).
    #[error(
        "feature '{column}' is {dtype}, not a number: encode it with OneHotEncoder or OrdinalEncoder in the ColumnTransformer"
    )]
    NotNumeric {
        /// The column.
        column: String,
        /// Its dtype.
        dtype: String,
    },

    /// A feature has nulls.
    #[error(
        "feature '{column}' has {nulls} {}: fill them with SimpleImputer in the ColumnTransformer",
        nulls_word(*.nulls)
    )]
    FeatureNulls {
        /// The column.
        column: String,
        /// How many nulls.
        nulls: usize,
    },

    /// A column has NaN or infinite values.
    #[error("column '{column}' has NaN or infinite values; models and metrics need finite numbers")]
    NotFinite {
        /// The column.
        column: String,
    },

    /// A categorical feature has more categories than a split can tell apart.
    #[error(
        "categorical feature '{column}' has {categories} categories; at most max_bins ({max_bins}) fit: group the rare ones, or leave the column out of categorical_features"
    )]
    TooManyCategories {
        /// The column.
        column: String,
        /// Its categories (at least).
        categories: usize,
        /// The most it may have.
        max_bins: usize,
    },

    /// A categorical feature was text at `fit` and is not now, or the other way around.
    #[error("categorical feature '{column}' is {dtype} now and was {was} at fit")]
    CategoryType {
        /// The column.
        column: String,
        /// Its dtype now.
        dtype: String,
        /// "text" or "numbers".
        was: &'static str,
    },

    /// A feature of [`CategoricalNB`] holds what is no category: a fraction, a negative number,
    /// or a category `fit` never saw.
    #[error("feature '{column}' holds {value}, which CategoricalNB can't count: {hint}")]
    BadCategory {
        /// The column.
        column: String,
        /// The first such value.
        value: String,
        /// Why, and what to do.
        hint: &'static str,
    },

    /// A setting got a value it doesn't take.
    #[error("{setting} = {value} is not valid; use {expected}")]
    InvalidSetting {
        /// The setting.
        setting: &'static str,
        /// The value given.
        value: String,
        /// What it takes.
        expected: &'static str,
    },

    /// A classifier got a target of fractions, not classes.
    #[error(
        "target '{column}' has continuous values (like {value}), not classes: use a regressor such as LinearRegression, or cut it into classes first, like scikit-learn"
    )]
    ContinuousTarget {
        /// The target column.
        column: String,
        /// The first value that is not a whole number.
        value: f64,
    },

    /// A classifier that needs two classes (logistic regression, the CatBoost type, a stack)
    /// got a target of one class only.
    #[error("target '{column}' has one class only ({class}); this model needs two or more")]
    OneClass {
        /// The target column.
        column: String,
        /// The class.
        class: String,
    },

    /// A label that is not one of the classes, for example in `log_loss`.
    #[error("'{class}' is not one of the classes {classes:?}")]
    UnknownClass {
        /// The label.
        class: String,
        /// The classes.
        classes: Vec<String>,
    },

    /// A regressor's target is not a number.
    #[error(
        "target '{column}' is {dtype}, not a number: for classes use a classifier such as LogisticRegression, or make it numbers with Dataset::astype"
    )]
    TargetNotNumeric {
        /// The target column.
        column: String,
        /// Its type.
        dtype: String,
    },

    /// The linear solve failed.
    #[error(
        "the eigendecomposition of XᵀX did not converge: look for extreme feature values, or add StandardScaler to the ColumnTransformer"
    )]
    Solve,

    /// A metric got true values and predictions of different lengths.
    #[error("y_true has {y_true} values and y_pred has {y_pred}; they must have the same length")]
    LengthMismatch {
        /// Values in `y_true`.
        y_true: usize,
        /// Values in `y_pred`.
        y_pred: usize,
    },

    /// A metric got nulls, which have no error to measure.
    #[error("{input} has {nulls} {}; a metric needs a value in every row", nulls_word(*.nulls))]
    MetricNulls {
        /// `y_true` or `y_pred`.
        input: &'static str,
        /// How many nulls.
        nulls: usize,
    },

    /// A metric got no values.
    #[error("y_true and y_pred are empty")]
    Empty,

    /// A model was given a dataset of no rows to learn from (scikit-learn: "Found array with
    /// 0 sample(s)").
    #[error("the dataset has no rows to train on")]
    NoRows,

    /// The dataset was made in memory, so it has no CSV next to which a model cache or a
    /// journal could live.
    #[error(
        "there is no model cache: this dataset has no CSV (load it with read_csv), or the cache is off (set_cache)"
    )]
    NoCache,

    /// A file of the model cache or the journal couldn't be written.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// `load_run` got a run that the model cache doesn't have.
    #[error(
        "run '{run}' is not in the model cache, which has {}",
        runs_listed(*.runs)
    )]
    RunNotFound {
        /// The run asked for.
        run: String,
        /// How many runs the cache has.
        runs: usize,
    },

    /// `load_run` got a run that this model or this data can't take.
    #[error("could not load '{run}': {reason}")]
    RunMismatch {
        /// The run asked for.
        run: String,
        /// Why not.
        reason: String,
    },

    /// Learned values that don't fit this model, for example from a cache line of an older
    /// version.
    #[error("these learned values don't fit the model: {0}")]
    Learned(#[from] serde_json::Error),

    /// SHAP values of a model that the explainer can't explain.
    #[error("no SHAP values for {model}: {hint}")]
    NoExplanation {
        /// The model's name.
        model: &'static str,
        /// What explains what.
        hint: &'static str,
    },

    /// `save` on a model that `load` could not read back.
    #[error("{model} can't be saved: {hint}")]
    CantSave {
        /// The model's name.
        model: &'static str,
        /// What to save instead.
        hint: &'static str,
    },
}

/// For a setter whose value may need reading (`error_score(0.0)`, `error_score("raise")`).
impl From<std::convert::Infallible> for ModelError {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

/// The column of a feature `fit` learned from.
pub(crate) fn fitted_column<'a>(
    dataset: &'a Dataset,
    name: &str,
) -> Result<&'a polars::prelude::Column, ModelError> {
    dataset
        .column(name)
        .map_err(|_| ModelError::MissingFeature {
            column: name.into(),
            available: dataset.columns().join(", "),
        })
}

/// The fitted models inside a model ([`Model::holds`]).
#[doc(hidden)]
#[derive(Clone)]
pub enum Holds<'a> {
    Nothing,
    Stack(&'a stacking::Stack),
    /// A bag's copies.
    Copies(Vec<&'a dyn Model>),
    /// A search's best model, its results and its number of folds.
    Best(&'a dyn Model, &'a Dataset, usize),
}

/// What every model shares: training, the settings and learned values that the model cache
/// ([`ModelCache`]) stores, and `fit` / `load_run` through that cache. [`Regressor`] and
/// [`Classifier`] add `predict` and `score`.
///
/// On a dataset that came from a CSV, `fit` goes through the model cache: a fit with the same
/// model, settings, features, target and data loads what it learned instead of training, and
/// every fit and score is a line of the journal (`Dataset::journal`).
///
/// A model implements `try_train` (its own training) and the methods the cache needs:
/// `params`, `learned`, `try_load`, `try_set_params`, and `run` / `set_run`; a tree model also
/// `write_weights`.
///
/// [`ModelCache`]: crate::metadata::models::ModelCache
pub trait Model: Debug {
    /// Trains on `dataset`, where `target` is the column to predict, without the cache.
    fn try_train(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError>;

    /// [`Model::try_train`] where row `i` counts `weights[i]` times (0 leaves it out), like
    /// scikit-learn's `sample_weight`; `None` when the model takes no weights, which is the
    /// default. One finite weight of 0 or more per row, not all 0, else
    /// an error and the model is unchanged. `Bagging*` gives a bootstrap sample this way to
    /// the models that take it, the trees, and copies the rows for the others.
    fn try_train_weighted(
        &mut self,
        _dataset: &Dataset,
        _target: &str,
        _weights: &[f32],
    ) -> Option<Result<(), ModelError>> {
        None
    }

    /// The model's settings, by scikit-learn name: part of the cache key, and the journal's
    /// hyperparameter columns.
    fn params(&self) -> Value;

    /// What `fit` learned, by scikit-learn name (`coef_`, `intercept_`, ...).
    fn learned(&self) -> Value;

    /// Writes what `fit` learned that is too large for JSON, as bytes: the nodes of a tree
    /// model. The cache keeps them in a binary file next to [`Model::learned`]. Most models
    /// write nothing.
    fn write_weights(&self, _out: &mut dyn std::io::Write) -> std::io::Result<()> {
        Ok(())
    }

    /// Puts back what [`Model::learned`] gave and the bytes [`Model::write_weights`] wrote
    /// (empty for most models), as if `fit` had run on `target`.
    fn try_load(&mut self, learned: Value, weights: &[u8], target: &str) -> Result<(), ModelError>;

    /// Puts back settings that [`Model::params`] gave.
    fn try_set_params(&mut self, params: Value) -> Result<(), ModelError>;

    /// The score of the fitted model on `dataset` by scikit-learn's scorer `scoring`: higher
    /// is better. `""` is the model's own score, R² or the accuracy. A regressor takes
    /// `"r2"`, `"neg_mean_squared_error"`, `"neg_root_mean_squared_error"` and
    /// `"neg_mean_absolute_error"`, a classifier `"accuracy"`, `"balanced_accuracy"`,
    /// `"roc_auc"` (a binary target), `"neg_log_loss"`, `"precision"`, `"recall"` and `"f1"`
    /// (1 positive, else the greater label), the last three also with `_micro`, `_macro` or
    /// `_weighted`. Unlike
    /// `score`, it records nothing in the model cache: a search scores many models that are
    /// never kept.
    fn try_evaluate(
        &self,
        dataset: &Dataset,
        target: &str,
        scoring: &str,
    ) -> Result<f64, ModelError>;

    /// The fitted model's predictions by scikit-learn's method name, as a table: `"predict"`
    /// gives one column (named after the target), and a classifier's `"predict_proba"` one
    /// column per class. What `cross_val_predict` and the stacking models call, since they
    /// hold models of any kind.
    fn try_predict_method(&self, dataset: &Dataset, method: &str) -> Result<Dataset, ModelError>;

    /// The SHAP values of the rows, as [`TreeExplainer`] (no `background`) and
    /// [`LinearExplainer`] give them. A model that wraps one hands it the rows it reads.
    #[doc(hidden)]
    fn try_explain(
        &self,
        _dataset: &Dataset,
        _background: Option<&Dataset>,
    ) -> Result<Explanation, ModelError> {
        Err(ModelError::NoExplanation {
            model: self.name(),
            hint: "TreeExplainer takes trees, forests and boosting, LinearExplainer the linear models",
        })
    }

    /// Whether the model predicts classes. A search then gives each fold the same share of
    /// each class, like scikit-learn's `StratifiedKFold`.
    fn is_classifier(&self) -> bool {
        false
    }

    /// Whether `predict_proba` gives probabilities: every classifier but `RidgeClassifier`.
    /// Without them, `StackingClassifier` reads the decision function and `BaggingClassifier`
    /// counts votes, as scikit-learn does.
    fn has_predict_proba(&self) -> bool {
        self.is_classifier()
    }

    /// The cache record of the last fit (its id and the cache that holds it); `None` before
    /// `fit` or without a cache.
    fn run(&self) -> Option<&CachedRun>;

    /// Sets the cache record of the last fit.
    fn set_run(&mut self, run: Option<CachedRun>);

    /// Drops what a fit learned, so that the next fit starts cold even with `warm_start`. The
    /// copies that folds, bags, stacks and searches train go through it, as scikit-learn's
    /// `clone` does: a copy of a fitted model never starts from rows it will score. Only a model
    /// whose fit reads what it learned before, or that holds one in place, needs more than this.
    fn forget(&mut self) {}

    /// Why `save` refuses this model (a stack, a search), or `None`. A model that holds
    /// another (`Pipeline`, a bag) asks it, so it never writes a file `load` can't read.
    #[doc(hidden)]
    fn cant_save(&self) -> Option<ModelError> {
        None
    }

    /// The fitted models this one holds, for `save_skops`.
    #[doc(hidden)]
    fn holds(&self) -> Holds<'_> {
        Holds::Nothing
    }

    /// The setting whose values one training on `rows` rows can serve, every other setting
    /// alike: the rounds of a model whose first k rounds are the model of k rounds, or a linear
    /// model's `alpha`. `None`: each value is a training of its own.
    #[doc(hidden)]
    fn shared_setting(&self, _rows: usize) -> Option<&'static str> {
        None
    }

    /// Trains for each of `candidates`, whole settings that differ in [`Model::shared_setting`]
    /// alone, sharing what their trainings have in common. Calls `each` with a candidate's place
    /// and a scorer of the model a fit of its own gives, in any order. On an error the caller
    /// trains each alone: another candidate may fit.
    #[doc(hidden)]
    fn try_train_each(
        &mut self,
        candidates: &[Value],
        dataset: &Dataset,
        target: &str,
        each: &mut Each,
    ) -> Result<(), ModelError> {
        train_each_alone(self, candidates, dataset, target, each)
    }

    /// Whether the model leaves out identifier and constant columns itself, after steps of its
    /// own (`Pipeline`: its `ColumnTransformer` may select such a column), so the folds, a
    /// search and a stack give it every column.
    #[doc(hidden)]
    fn picks_columns(&self) -> bool {
        false
    }

    /// For a ranker, the column that names each row's query: `fit` and `score` read it, and it is
    /// no feature.
    #[doc(hidden)]
    fn query(&self) -> Option<&str> {
        None
    }

    /// Whether `try_load_run` checks the rows against the run itself (`Pipeline`: the run's data
    /// hash is of its own preprocessed rows), so a `Pipeline` around it leaves that check to it.
    #[doc(hidden)]
    fn checks_own_rows(&self) -> bool {
        false
    }

    /// The model's name, scikit-learn's class name.
    fn name(&self) -> &'static str {
        let full: &'static str = std::any::type_name::<Self>();
        full.rsplit("::").next().unwrap_or(full)
    }

    /// The training loss per round, for models that train in rounds.
    fn loss_curve(&self) -> Option<Vec<f64>> {
        None
    }

    /// The loss per round on the rows the model held out of training, for models that stop
    /// early on them (gradient boosting). The journal draws it next to the training loss.
    fn validation_curve(&self) -> Option<Vec<f64>> {
        None
    }

    /// Learns from `dataset`, where `target` is the column to predict, through the model cache.
    ///
    /// # Errors
    ///
    /// Each model adds checks of its own. These come from every model:
    /// - [`ModelError::Dataset`] when `target` is not a column.
    /// - [`ModelError::NoRows`] when `dataset` has no rows.
    /// - [`ModelError::TargetNulls`] for a target with nulls, [`ModelError::NotFinite`] for one
    ///   with NaN or infinities.
    /// - [`ModelError::NoFeatures`] when no column is left besides the target.
    /// - [`ModelError::NotNumeric`] and [`ModelError::FeatureNulls`] for a feature that a model
    ///   of numbers can't read: text, or nulls.
    /// - [`ModelError::ContinuousTarget`] and [`ModelError::OneClass`] for a classifier's target
    ///   of fractions, or of one class.
    /// - [`ModelError::TooManyCategories`] for a text feature of more than 255 categories in a
    ///   tree model.
    /// - [`ModelError::MissingSetting`] and [`ModelError::InvalidSetting`] for settings that
    ///   can't work, alone or together.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let xy = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0.5, 1.5, 0.5, 1.5]).unwrap(), "");
    /// let error = LinearRegression::new().try_fit(&xy, "z").unwrap_err();
    /// assert!(matches!(error, ModelError::Dataset(DatasetError::ColumnNotFound { .. })));
    /// let error = LinearRegression::new().try_fit(&xy.iloc(0..0), "y").unwrap_err();
    /// assert!(matches!(error, ModelError::NoRows));
    /// let error = LinearRegression::new().try_fit(&xy.select(&["y"]), "y").unwrap_err();
    /// assert!(matches!(error, ModelError::NoFeatures { .. }));
    /// let error = LogisticRegression::new().try_fit(&xy, "y").unwrap_err();
    /// assert!(matches!(error, ModelError::ContinuousTarget { .. }));
    ///
    /// let one = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => ["a", "a", "a"]).unwrap(), "");
    /// assert!(matches!(LogisticRegression::new().try_fit(&one, "y"), Err(ModelError::OneClass { .. })));
    /// let nulls = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => [Some(1.0), None, Some(3.0)]).unwrap(), "");
    /// assert!(matches!(LinearRegression::new().try_fit(&nulls, "y"), Err(ModelError::TargetNulls { .. })));
    /// let nan = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => [0.0, f64::NAN, 1.0]).unwrap(), "");
    /// assert!(matches!(DecisionTreeClassifier::new().try_fit(&nan, "y"), Err(ModelError::NotFinite { .. })));
    ///
    /// let text = Dataset::new(df!("c" => ["a", "b", "c"], "y" => [1.0, 2.0, 3.0]).unwrap(), "");
    /// assert!(matches!(LinearRegression::new().try_fit(&text, "y"), Err(ModelError::NotNumeric { .. })));
    /// let gaps = Dataset::new(df!("x" => [Some(1.0), None, Some(3.0)], "y" => [1.0, 2.0, 3.0]).unwrap(), "");
    /// assert!(matches!(LinearRegression::new().try_fit(&gaps, "y"), Err(ModelError::FeatureNulls { .. })));
    /// // Each name twice: 300 unique names would be an identifier, which fit leaves out.
    /// let names: Vec<String> = (0..600).map(|i| format!("c{}", i % 300)).collect();
    /// let wide = Dataset::new(df!("c" => &names, "y" => (0..600).map(f64::from).collect::<Vec<f64>>()).unwrap(), "");
    /// let error = HistGradientBoostingRegressor::new().try_fit(&wide, "y").unwrap_err();
    /// assert!(matches!(error, ModelError::TooManyCategories { .. }));
    ///
    /// let error = HistGradientBoostingRegressor::new().loss("quantile").try_fit(&xy, "y").unwrap_err();
    /// assert!(matches!(error, ModelError::MissingSetting { setting: "quantile", .. })); // no .quantile(q)
    /// let negative = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => [-1.0, 2.0, 3.0]).unwrap(), "");
    /// let error = HistGradientBoostingRegressor::new().loss("poisson").try_fit(&negative, "y").unwrap_err();
    /// assert!(matches!(error, ModelError::InvalidSetting { setting: "loss", .. }));
    ///
    /// // A Pipeline's preprocessing error comes out wrapped.
    /// let prep = ColumnTransformer::new().add("num", &["nope"], rusmlai::steps![StandardScaler::new()]);
    /// let error = Pipeline::new(prep, LinearRegression::new()).try_fit(&xy, "y").unwrap_err();
    /// assert!(matches!(error, ModelError::Preprocess(PreprocessError::UnknownColumn { .. })));
    /// ```
    fn try_fit(&mut self, dataset: &Dataset, target: &str) -> Result<(), ModelError> {
        models::fit(self, dataset, target)
    }

    /// Makes this model the one of an earlier run of the journal: its settings and what it
    /// learned, read from the model cache of `dataset`'s CSV. `run` is the journal's label
    /// (`"r03"`) or the run's id. `dataset` must have the features the run trained on.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NoCache`] when `dataset` has no CSV (or the cache is off).
    /// - [`ModelError::RunNotFound`] when the journal has no such run.
    /// - [`ModelError::RunMismatch`] when the run is of another model, or a `Pipeline` run's
    ///   preprocessing does not match `dataset`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let memory = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => [2.0, 4.1, 6.0]).unwrap(), "");
    /// assert!(matches!(LinearRegression::new().try_load_run(&memory, "r01"), Err(ModelError::NoCache)));
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "cgpa"]).dropna(&[]);
    /// assert!(matches!(LinearRegression::new().try_load_run(&ds, "r999"), Err(ModelError::RunNotFound { .. })));
    /// ```
    fn try_load_run(&mut self, dataset: &Dataset, run: &str) -> Result<(), ModelError> {
        models::load_run(self, dataset, run)
    }

    /// [`Model::try_load_run`] that panics with the error's message at your line.
    ///
    /// ```no_run
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/s6e1/train.csv").drop(&["id"]);
    /// let (train, test) = train_test_split(&ds, 0.2, 42, "");
    /// let mut model = LinearRegression::new();
    /// model.load_run(&train, "r03"); // the settings and weights of run r03 in ds.journal()
    /// let predicted = model.predict(&test);
    /// ```
    ///
    /// Python has no model journal. The closest is to save each model yourself with `joblib.dump`
    /// and read it back with `joblib.load`.
    #[track_caller]
    fn load_run(&mut self, dataset: &Dataset, run: &str) {
        self.try_load_run(dataset, run).or_fatal()
    }

    /// Learns from `dataset`. Panics with the error's message at your line.
    #[track_caller]
    fn fit(&mut self, dataset: &Dataset, target: &str) {
        self.try_fit(dataset, target).or_fatal()
    }

    /// The target column `fit` saw; `None` before `fit`.
    fn target(&self) -> Option<&str> {
        None
    }

    /// What a saved file holds besides the model: a `Pipeline`'s fitted preprocessing.
    fn prep_state(&self) -> Result<Option<Value>, ModelError> {
        Ok(None)
    }

    /// Puts back what [`Model::prep_state`] gave.
    fn try_restore_prep(&mut self, _state: Value) -> Result<(), ModelError> {
        Ok(())
    }

    /// Saves the fitted model to one file at `path`: its settings, what it learned and its
    /// target, and for a `Pipeline` its fitted preprocessing. Read it back with
    /// [`Model::load`]. The file holds numbers and names, never code. Panics with the error's
    /// message at your line: not fitted, or the file can't be written.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap(), "");
    /// let mut model = LinearRegression::new();
    /// model.fit(&ds, "y");
    /// let path = std::env::temp_dir().join("rusmlai-doc-linear.model");
    /// model.save(&path);
    /// let loaded = LinearRegression::load(&path);
    /// assert_eq!(loaded.coef_, model.coef_);
    /// assert_eq!(loaded.predict(&ds), model.predict(&ds));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import os, tempfile
    /// import joblib
    /// import pandas as pd
    /// from sklearn.linear_model import LinearRegression
    /// ds = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.1, 5.9, 8.0]})
    /// model = LinearRegression().fit(ds[["x"]], ds["y"])
    /// path = os.path.join(tempfile.gettempdir(), "rusmlai-doc-linear.joblib")
    /// joblib.dump(model, path)
    /// loaded = joblib.load(path)  # a pickle: it can run code, so load only your own files
    /// assert (loaded.coef_ == model.coef_).all()
    /// ```
    #[track_caller]
    fn save(&self, path: impl AsRef<std::path::Path>)
    where
        Self: Sized,
    {
        self.try_save(path).or_fatal()
    }

    /// [`Model::save`] that returns the error.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NotFitted`] before `fit`.
    /// - [`ModelError::CantSave`] for a model that `load` could not rebuild (a search, a stack).
    /// - [`ModelError::Io`] when the file can't be written.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let path = std::env::temp_dir().join("rusmlai-doc-try-save.model");
    /// assert!(matches!(LinearRegression::new().try_save(&path), Err(ModelError::NotFitted { .. })));
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap(), "");
    /// let mut search = GridSearchCV::new(Ridge::new()).param_grid("alpha", [0.1, 1.0]).cv(2);
    /// search.fit(&ds, "y");
    /// assert!(matches!(search.try_save(&path), Err(ModelError::CantSave { .. })));
    /// ```
    fn try_save(&self, path: impl AsRef<std::path::Path>) -> Result<(), ModelError>
    where
        Self: Sized,
    {
        persist::try_save(self, path.as_ref())
    }

    /// Writes the fitted model to `path` as the scikit-learn object of the same name, which
    /// Python's `skops.io.load` reads: `predict`, `coef_`, `feature_importances_` and the rest
    /// work there as if scikit-learn had trained it. A [`Pipeline`](crate::pipeline::Pipeline)
    /// becomes a scikit-learn `Pipeline` around a `ColumnTransformer`.
    ///
    /// The file is in the [skops](https://skops.readthedocs.io) format: it holds no code, unlike a
    /// pickle. It has the attributes of scikit-learn 1.9.1 (another release warns). skops asks the
    /// reader to trust some types by name, because it can't check what is inside them:
    /// scikit-learn's `Tree` (trees, forests, AdaBoost), histogram boosting's `TreePredictor`,
    /// `numpy.dtype` (`SimpleImputer`, `KBinsDiscretizer`), a stack's `Bunch`, a search's scorer,
    /// and the classes of XGBoost, LightGBM and CatBoost.
    ///
    /// - Models: the linear and logistic models, naive Bayes (`CategoricalNB` on whole numbers),
    ///   trees, forests, `AdaBoostClassifier`, histogram boosting (with its splits on
    ///   categories), `XGB*`, `LGBM*` and `CatBoost*` as their own libraries' objects,
    ///   `DummyRegressor`, and bags, stacks and searches of these or of `Pipeline`s. A `CatBoost*`
    ///   that splits on text columns has `save_model`, CatBoost's own file.
    /// - XGBoost's Python class takes the classes 0, 1, 2, ... only, so an `XGBClassifier` of
    ///   others is refused, except inside a bag or a stack, which number them. A booster behind a
    ///   preprocessing step splits on numbers only: encode text first.
    /// - A search's file predicts with the best model and holds `cv_results_`. A range it drew
    ///   from ([`Distribution`]) is written as the values drawn, with a warning, and a splitter
    ///   given as `cv` as scikit-learn's default. Both matter only to a new fit in Python.
    /// - Steps: the four scalers, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`,
    ///   `TargetEncoder`, `CountEncoder`, `KBinsDiscretizer`, `QuantileTransformer` and `PCA`, in
    ///   adds that read the input columns. scikit-learn has no count encoder: the file holds a
    ///   `TargetEncoder` with the counts, which predicts the same but learns target means in a
    ///   new fit. A pipeline's sampler is left out: scikit-learn's `Pipeline` has no such step,
    ///   and it changes no prediction. Both warn.
    /// - scikit-learn's trees read features as float32, so a value within float32's rounding of a
    ///   threshold can go the other way. A missing value that reaches `OneHotEncoder` or
    ///   `KBinsDiscretizer` is an error or a row of zeros there (here it stays missing): fill it
    ///   first.
    /// - What rusmlai does not keep is left out (`var_`, `n_samples_seen_`), and a tree with
    ///   `monotonic_cst` has NaN for its impurities.
    ///
    /// ```
    /// use rusmlai::{prelude::*, steps};
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "c" => ["a", "b", "a", "b"], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap(), "");
    /// let prep = ColumnTransformer::new()
    ///     .add("num", &["x"], steps![StandardScaler::new()])
    ///     .add("cat", &["c"], steps![OneHotEncoder::new()]);
    /// let mut model = Pipeline::new(prep, Ridge::new());
    /// model.fit(&ds, "y");
    /// model.save_skops(std::env::temp_dir().join("rusmlai-doc.skops"));
    /// ```
    ///
    /// In Python, `skops.io.load("rusmlai-doc.skops").predict(X)` then gives the same numbers
    /// (`skops.io.dump(model, path)` is what writes such a file there). skops loads some types
    /// only when you name them: `skops.io.load(path, trusted=["sklearn.tree._tree.Tree"])` for a
    /// tree or a forest, `"numpy.dtype"` for an imputer, `"sklearn.utils._bunch.Bunch"` for a
    /// stack, `"sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"` for histogram
    /// boosting, and with categorical features `"functools.partial"` and
    /// `"sklearn.utils.validation.check_array"` too. For XGBoost they are `"xgboost.core.Booster"`
    /// and `"xgboost.sklearn.XGBRegressor"`, for LightGBM `"lightgbm.basic.Booster"` and
    /// `"lightgbm.sklearn.LGBMRegressor"` (or the classifier or the ranker), for CatBoost
    /// `"catboost.core.CatBoostRegressor"`.
    /// `skops.io.get_untrusted_types(file=path)` lists a file's.
    #[track_caller]
    fn save_skops(&self, path: impl AsRef<std::path::Path>)
    where
        Self: Sized,
    {
        self.try_save_skops(path).or_fatal()
    }

    /// [`Model::save_skops`] that returns the error.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NotFitted`] before `fit`.
    /// - [`ModelError::InvalidSetting`] for a model or a step this file can't hold.
    /// - [`ModelError::Io`] when the file can't be written.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let path = std::env::temp_dir().join("rusmlai-doc-try.skops");
    /// assert!(matches!(Ridge::new().try_save_skops(&path), Err(ModelError::NotFitted { .. })));
    /// // CatBoost's own file holds its splits on text, this one does not.
    /// let ds = Dataset::new(df!("c" => ["a", "b", "a", "b"], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap(), "");
    /// let mut model = CatBoostRegressor::new().iterations(2);
    /// model.fit(&ds, "y");
    /// let error = model.try_save_skops(&path).unwrap_err();
    /// assert!(error.to_string().contains("save_model"));
    /// ```
    fn try_save_skops(&self, path: impl AsRef<std::path::Path>) -> Result<(), ModelError>
    where
        Self: Sized,
    {
        skops::try_save(self, path.as_ref())
    }

    /// The model that [`Model::save`] wrote to `path`, as it was. Panics with the error's
    /// message at your line: no such file, not a saved model, or a model of another kind.
    #[track_caller]
    fn load(path: impl AsRef<std::path::Path>) -> Self
    where
        Self: Sized + Default,
    {
        persist::try_load(path.as_ref()).or_fatal()
    }

    /// [`Model::load`] that returns the error.
    ///
    /// # Errors
    ///
    /// - [`ModelError::Io`] when the file can't be read.
    /// - [`ModelError::RunMismatch`] when the file holds another kind of model.
    /// - [`ModelError::Learned`] when the file is not a saved model, or was changed.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let dir = std::env::temp_dir();
    /// let error = LinearRegression::try_load_from(dir.join("rusmlai-doc-no-such.model")).unwrap_err();
    /// assert!(matches!(error, ModelError::Io(_)));
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap(), "");
    /// let mut model = LinearRegression::new();
    /// model.fit(&ds, "y");
    /// model.save(dir.join("rusmlai-doc-try-load.model"));
    /// let error = Ridge::try_load_from(dir.join("rusmlai-doc-try-load.model")).unwrap_err();
    /// assert!(matches!(error, ModelError::RunMismatch { .. }));
    /// // The header of a saved file, then 9 bytes that are not the JSON they should be.
    /// let mut bytes: Vec<u8> = b"RUSMLAI\0".to_vec();
    /// bytes.extend(1u32.to_le_bytes());
    /// bytes.extend(9u64.to_le_bytes());
    /// bytes.extend(b"{not json");
    /// std::fs::write(dir.join("rusmlai-doc-tampered.model"), bytes).unwrap();
    /// let error = LinearRegression::try_load_from(dir.join("rusmlai-doc-tampered.model")).unwrap_err();
    /// assert!(matches!(error, ModelError::Learned(_)));
    /// ```
    fn try_load_from(path: impl AsRef<std::path::Path>) -> Result<Self, ModelError>
    where
        Self: Sized + Default,
    {
        persist::try_load(path.as_ref())
    }
}

/// A model that predicts a number, like scikit-learn's regressors.
///
/// `fit` takes the whole dataset and the name of the target column: every other column is a
/// feature. `predict` gives one value per row, and `score` is R² ([`r2_score`]). The cache
/// records each score with MSE, RMSE and MAE.
///
/// [`r2_score`]: crate::metrics::r2_score
pub trait Regressor: Model {
    /// One prediction per row of `dataset`, as a `Float64` series named after the target.
    /// Features are read by name: their order doesn't matter, and a column `fit` never saw (an
    /// id, the target) is ignored, where scikit-learn refuses it.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NotFitted`] before `fit`.
    /// - [`ModelError::MissingFeature`] when a feature `fit` saw is not a column of `dataset`.
    /// - [`ModelError::CategoryType`] when a category feature comes back as another type.
    /// - The feature checks of [`Model::try_fit`].
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("c" => ["a", "b", "a", "b"], "y" => [1.0, 2.0, 1.0, 2.0]).unwrap(), "");
    /// let mut model = HistGradientBoostingRegressor::new().max_iter(2);
    /// assert!(matches!(model.try_predict(&ds), Err(ModelError::NotFitted { .. })));
    /// model.fit(&ds, "y");
    /// let numbers = Dataset::new(df!("c" => [1.0, 2.0]).unwrap(), "");
    /// assert!(matches!(model.try_predict(&numbers), Err(ModelError::CategoryType { .. })));
    /// let other = Dataset::new(df!("d" => ["a"]).unwrap(), "");
    /// assert!(matches!(model.try_predict(&other), Err(ModelError::MissingFeature { .. })));
    /// ```
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError>;

    /// R² of the predictions against the `target` column of `dataset`. The cache records it
    /// with MSE, RMSE and MAE, for the journal. A ranker's score is its NDCG
    /// ([`ndcg_score`](crate::metrics::ndcg_score)).
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        if self.query().is_some() {
            let ndcg: f64 = self.try_evaluate(dataset, target, "")?;
            models::score(
                self,
                dataset,
                target,
                IndexMap::from([("ndcg".to_string(), ndcg)]),
            );
            return Ok(ndcg);
        }
        let predicted: Series = self.try_predict(dataset)?;
        let y: &Series = dataset.column(target)?.as_materialized_series();
        // The other metrics are for the journal only, as the classifier's log loss.
        if self.run().is_none() || !crate::metadata::cache_on() {
            return try_r2_score(y, &predicted);
        }
        let (r2, mse, rmse, mae): (f64, f64, f64, f64) = try_regression_scores(y, &predicted)?;
        let metrics: IndexMap<String, f64> = IndexMap::from([
            ("r2".to_string(), r2),
            ("mse".to_string(), mse),
            ("rmse".to_string(), rmse),
            ("mae".to_string(), mae),
        ]);
        models::score(self, dataset, target, metrics);
        Ok(r2)
    }

    /// One prediction per row. Panics with the error's message at your line.
    #[track_caller]
    fn predict(&self, dataset: &Dataset) -> Series {
        self.try_predict(dataset).or_fatal()
    }

    /// R² on `dataset`. Panics with the error's message at your line.
    #[track_caller]
    fn score(&self, dataset: &Dataset, target: &str) -> f64 {
        self.try_score(dataset, target).or_fatal()
    }
}

/// A model that predicts a class, like scikit-learn's classifiers.
///
/// `fit` takes the target column as it is: text, integers or booleans. The classes are its
/// distinct values, sorted like [`LabelEncoder`] sorts them
/// (`classes_`). `predict` gives one class per row, in the target's own type, `predict_proba`
/// one probability column per class, named after the class, and `score` is the accuracy
/// ([`accuracy_score`]). The cache records each score with the log loss ([`log_loss`]).
///
/// [`accuracy_score`]: crate::metrics::accuracy_score
/// [`log_loss`]: crate::metrics::log_loss
pub trait Classifier: Model {
    /// One class per row of `dataset`, as a series of the target's type, named after it.
    fn try_predict(&self, dataset: &Dataset) -> Result<Series, ModelError>;

    /// The probability of each class for each row: one `Float64` column per class, named after
    /// the class, in `classes_` order. Each row sums to 1.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NoProbabilities`] for a classifier that has none (`RidgeClassifier`).
    /// - The errors of [`Classifier::try_predict`].
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [0, 0, 1, 1]).unwrap(), "");
    /// let mut model = RidgeClassifier::new();
    /// model.fit(&ds, "y");
    /// assert!(matches!(model.try_predict_proba(&ds), Err(ModelError::NoProbabilities { .. })));
    /// ```
    fn try_predict_proba(&self, dataset: &Dataset) -> Result<Dataset, ModelError>;

    /// [`Classifier::try_predict`] and [`Classifier::try_predict_proba`] of the same rows, for
    /// `score`. The models whose two answers come from one pass over their trees or copies
    /// override it.
    #[doc(hidden)]
    fn try_predict_both(
        &self,
        dataset: &Dataset,
    ) -> Result<(Series, Result<Dataset, ModelError>), ModelError> {
        let labels: Series = self.try_predict(dataset)?;
        Ok((labels, self.try_predict_proba(dataset)))
    }

    /// The share of rows whose `target` the model predicts. The cache records it with the log
    /// loss, for the journal. A label the model never saw in `fit` has no probability, so then
    /// the log loss is left out with a warning, and the accuracy still counts, like
    /// scikit-learn's `score`.
    fn try_score(&self, dataset: &Dataset, target: &str) -> Result<f64, ModelError> {
        score_classifier(self, dataset, target)
    }

    /// One class per row. Panics with the error's message at your line.
    #[track_caller]
    fn predict(&self, dataset: &Dataset) -> Series {
        self.try_predict(dataset).or_fatal()
    }

    /// One probability column per class. Panics with the error's message at your line.
    #[track_caller]
    fn predict_proba(&self, dataset: &Dataset) -> Dataset {
        self.try_predict_proba(dataset).or_fatal()
    }

    /// The accuracy on `dataset`. Panics with the error's message at your line.
    #[track_caller]
    fn score(&self, dataset: &Dataset, target: &str) -> f64 {
        self.try_score(dataset, target).or_fatal()
    }
}

/// [`Classifier::try_score`]: the accuracy, recorded in the cache with the log loss. A model
/// whose `score` is another scorer (`LogisticRegressionCV`) records the same and returns its own.
pub(crate) fn score_classifier<C: Classifier + ?Sized>(
    model: &C,
    dataset: &Dataset,
    target: &str,
) -> Result<f64, ModelError> {
    let y: &Series = dataset.column(target)?.as_materialized_series();
    // The log loss is for the journal only: with no cached fit nothing records it, so
    // no probabilities are computed.
    let record: bool = model.run().is_some() && crate::metadata::cache_on();
    let (predicted, proba): (Series, Option<Result<Dataset, ModelError>>) =
        if record && model.has_predict_proba() {
            let (predicted, proba) = model.try_predict_both(dataset)?;
            (predicted, Some(proba))
        } else {
            (model.try_predict(dataset)?, None)
        };
    let accuracy: f64 = try_accuracy_score(y, &predicted)?;
    if !record {
        return Ok(accuracy);
    }
    let mut metrics: IndexMap<String, f64> = IndexMap::from([("accuracy".to_string(), accuracy)]);
    if let Some(proba) = proba {
        match proba.and_then(|proba| try_log_loss(y, &proba)) {
            Ok(loss) => {
                metrics.insert("log_loss".to_string(), loss);
            }
            Err(e) => warn(format_args!("the log loss was not recorded: {e}")),
        }
    }
    models::score(model, dataset, target, metrics);
    Ok(accuracy)
}

/// The scorer names a regressor takes in [`Model::try_evaluate`].
const REGRESSION_SCORERS: &str = "\"r2\", \"neg_mean_squared_error\", \"neg_root_mean_squared_error\" or \"neg_mean_absolute_error\" for a regressor";

/// The scorer names a classifier takes in [`Model::try_evaluate`].
const CLASSIFICATION_SCORERS: &str = "\"accuracy\", \"balanced_accuracy\", \"roc_auc\", \"neg_log_loss\", \"precision\", \"recall\" or \"f1\" (each also with \"_micro\", \"_macro\" or \"_weighted\") for a classifier";

/// [`Model::try_evaluate`] of a regressor.
pub(crate) fn evaluate_regressor<R: Regressor + ?Sized>(
    model: &R,
    dataset: &Dataset,
    target: &str,
    scoring: &str,
) -> Result<f64, ModelError> {
    if let Some(query) = model.query() {
        let k: Option<usize> = match (scoring, crate::metrics::ndcg_at(scoring)) {
            ("", _) => None,
            (_, Some(k)) => k,
            _ => {
                return Err(ModelError::InvalidSetting {
                    setting: "scoring",
                    value: scoring.into(),
                    expected: "\"ndcg\", or \"ndcg@10\" for the first 10 rows of each query, for a ranker",
                });
            }
        };
        let y: &Series = dataset.column(target)?.as_materialized_series();
        return crate::metrics::try_ndcg_score(
            y,
            &model.try_predict(dataset)?,
            dataset.column(query)?.as_materialized_series(),
            k,
        );
    }
    let invalid = || ModelError::InvalidSetting {
        setting: "scoring",
        value: scoring.into(),
        expected: REGRESSION_SCORERS,
    };
    if !matches!(
        scoring,
        "" | "r2"
            | "neg_mean_squared_error"
            | "neg_root_mean_squared_error"
            | "neg_mean_absolute_error"
    ) {
        return Err(invalid());
    }
    let predicted: Series = model.try_predict(dataset)?;
    let y: &Series = dataset.column(target)?.as_materialized_series();
    let (r2, mse, rmse, mae): (f64, f64, f64, f64) = try_regression_scores(y, &predicted)?;
    Ok(match scoring {
        "neg_mean_squared_error" => -mse,
        "neg_root_mean_squared_error" => -rmse,
        "neg_mean_absolute_error" => -mae,
        _ => r2,
    })
}

/// [`Model::try_evaluate`] of a classifier.
pub(crate) fn evaluate_classifier<C: Classifier + ?Sized>(
    model: &C,
    dataset: &Dataset,
    target: &str,
    scoring: &str,
) -> Result<f64, ModelError> {
    let y: &Series = dataset.column(target)?.as_materialized_series();
    match scoring {
        "" | "accuracy" => try_accuracy_score(y, &model.try_predict(dataset)?),
        "neg_log_loss" => Ok(-try_log_loss(y, &model.try_predict_proba(dataset)?)?),
        "balanced_accuracy" => try_balanced_accuracy_score(y, &model.try_predict(dataset)?),
        "roc_auc" => {
            // scikit-learn's scorer: the decision_function when the model has one (it keeps an
            // order that probabilities round away: margins 100 and 200 are both 1), else the
            // probability of the greater class (predict_proba's columns are the sorted classes).
            let (scores, last): (Dataset, usize) =
                match model.try_predict_method(dataset, "decision_function") {
                    Ok(decision) => (decision, 0),
                    Err(ModelError::InvalidSetting {
                        setting: "method", ..
                    }) => (model.try_predict_proba(dataset)?, 1),
                    Err(e) => return Err(e),
                };
            if scores.width() != last + 1 {
                return Err(ModelError::InvalidSetting {
                    setting: "scoring",
                    value: match scores.width() {
                        1 => "roc_auc with 1 class".to_string(),
                        k => format!("roc_auc with {k} classes"),
                    },
                    expected: "a binary target for \"roc_auc\"",
                });
            }
            let name: String = scores.columns()[last].clone();
            try_roc_auc_score(y, scores.column(&name)?.as_materialized_series())
        }
        _ => match score_scorer(scoring) {
            Some((metric, average)) => metric(y, &model.try_predict(dataset)?, "", average),
            None => Err(ModelError::InvalidSetting {
                setting: "scoring",
                value: scoring.into(),
                expected: CLASSIFICATION_SCORERS,
            }),
        },
    }
}

/// [`Model::try_predict_method`] of a regressor.
pub(crate) fn predict_regressor<R: Regressor + ?Sized>(
    model: &R,
    dataset: &Dataset,
    method: &str,
) -> Result<Dataset, ModelError> {
    match method {
        "predict" => one_column(model.try_predict(dataset)?),
        _ => Err(ModelError::InvalidSetting {
            setting: "method",
            value: method.into(),
            expected: "\"predict\" for a regressor",
        }),
    }
}

/// [`Model::try_predict_method`] of a classifier.
pub(crate) fn predict_classifier<C: Classifier + ?Sized>(
    model: &C,
    dataset: &Dataset,
    method: &str,
) -> Result<Dataset, ModelError> {
    match method {
        "predict" => one_column(model.try_predict(dataset)?),
        "predict_proba" => model.try_predict_proba(dataset),
        _ => Err(ModelError::InvalidSetting {
            setting: "method",
            value: method.into(),
            expected: "\"predict\" or \"predict_proba\" for a classifier",
        }),
    }
}

/// A prediction as a table of one column.
fn one_column(predicted: Series) -> Result<Dataset, ModelError> {
    let frame: DataFrame = DataFrame::new(predicted.len(), vec![predicted.into()])?;
    Ok(Dataset::new(frame, ""))
}

/// The cached stats of a numeric target with no nulls, NaN or infinity, the check every
/// regressor's `fit` makes (scikit-learn: "Input y contains NaN"). A sum is finite only when
/// every value is, so the cached mean is the check.
pub(crate) fn numeric_target<'a>(
    dataset: &'a Dataset,
    target: &str,
) -> Result<&'a NumericStats, ModelError> {
    if dataset.height() == 0 {
        return Err(ModelError::NoRows);
    }
    let info = dataset.try_column_info(target)?;
    if info.null_count > 0 {
        return Err(ModelError::TargetNulls {
            column: target.into(),
            nulls: info.null_count,
        });
    }
    // scikit-learn: "Input y contains NaN" (the stats skip NaN, so the mean can't tell).
    if info.missing_count > info.null_count {
        return Err(ModelError::NotFinite {
            column: target.into(),
        });
    }
    let stats: &NumericStats = dataset.try_numeric_stats(target).map_err(|e| match e {
        DatasetError::ColumnNotNumeric {
            column,
            actual_dtype,
        } => ModelError::TargetNotNumeric {
            column,
            dtype: actual_dtype,
        },
        other => other.into(),
    })?;
    if !stats.mean.is_finite() {
        return Err(ModelError::NotFinite {
            column: target.into(),
        });
    }
    Ok(stats)
}

/// Refuses `weights` unless there is one per row of `dataset`, each finite and 0 or more, and
/// not all 0: what every [`Model::try_train_weighted`] checks before it trains.
pub(crate) fn check_weights(dataset: &Dataset, weights: &[f32]) -> Result<(), ModelError> {
    let expected: &str = "one finite weight of 0 or more per row, not all 0";
    let rows: usize = dataset.height();
    rule(
        weights.len() == rows,
        "sample_weight",
        format!("{} weights for {rows} rows", weights.len()),
        expected,
    )?;
    if let Some(row) = weights.iter().position(|w| !w.is_finite() || *w < 0.0) {
        return rule(
            false,
            "sample_weight",
            format!("{} at row {row}", weights[row]),
            expected,
        );
    }
    rule(
        weights.iter().any(|w| *w > 0.0),
        "sample_weight",
        "all 0",
        expected,
    )
}

/// The score of a fitted model on some rows by a scorer's name.
#[doc(hidden)]
pub type Evaluate<'a> = dyn Fn(&Dataset, &str) -> Result<f64, ModelError> + 'a;

/// What [`Model::try_train_each`] calls for each candidate.
#[doc(hidden)]
pub type Each<'a> = dyn FnMut(usize, &Evaluate) + 'a;

/// [`Model::try_train_each`] with a training per candidate.
pub(crate) fn train_each_alone<M: Model + ?Sized>(
    model: &mut M,
    candidates: &[Value],
    dataset: &Dataset,
    target: &str,
    each: &mut Each,
) -> Result<(), ModelError> {
    for (i, params) in candidates.iter().enumerate() {
        model.try_set_params(params.clone())?;
        model.forget();
        model.try_train(dataset, target)?;
        each(i, &|rows, scoring| {
            model.try_evaluate(rows, target, scoring)
        });
    }
    Ok(())
}

/// [`Model::shared_setting`] and [`Model::try_train_each`] of a model that trains in rounds: the
/// most rounds train once, and `$cut` then drops the last ones for each smaller candidate.
/// `$setting` is the setting that counts them, `None` where fewer rounds are another model.
macro_rules! shares_rounds {
    ($setting:expr, $cut:expr) => {
        fn shared_setting(&self, rows: usize) -> Option<&'static str> {
            let setting: fn(&Self, usize) -> Option<&'static str> = $setting;
            setting(self, rows)
        }

        fn try_train_each(
            &mut self,
            candidates: &[Value],
            dataset: &Dataset,
            target: &str,
            each: &mut crate::models::Each,
        ) -> Result<(), ModelError> {
            let cut: fn(&mut Self, usize) -> Result<(), ModelError> = $cut;
            // The candidates' own settings decide, not those the model came with; and these rows,
            // which a sampler may have made more than the caller knew of.
            if let Some(first) = candidates.first() {
                self.try_set_params(first.clone())?;
            }
            let Some(name) = self.shared_setting(dataset.height()) else {
                return crate::models::train_each_alone(self, candidates, dataset, target, each);
            };
            let mut order: Vec<(usize, usize)> = (candidates.iter().enumerate())
                .map(|(i, params)| Ok((serde_json::from_value::<usize>(params[name].clone())?, i)))
                .collect::<Result<_, ModelError>>()?;
            order.sort_by_key(|(rounds, _)| std::cmp::Reverse(*rounds));
            for (place, (rounds, i)) in order.into_iter().enumerate() {
                self.try_set_params(candidates[i].clone())?;
                if place == 0 {
                    self.forget();
                    self.try_train(dataset, target)?;
                }
                cut(self, rounds)?;
                each(i, &|rows, scoring| self.try_evaluate(rows, target, scoring));
            }
            Ok(())
        }
    };
}
pub(crate) use shares_rounds;

/// A copy of `model` with its settings and nothing learned, as scikit-learn's `clone`.
pub(crate) fn fresh<M: Model + Clone>(model: &M) -> M {
    let mut copy: M = model.clone();
    copy.set_run(None);
    copy.forget();
    copy
}

/// [`trainable`], unless `model` picks its columns itself ([`Model::picks_columns`]).
pub(crate) fn trainable_for<M: Model + ?Sized>(
    model: &M,
    dataset: &Dataset,
    target: &str,
) -> Result<Option<Dataset>, ModelError> {
    trainable_by(model, dataset, target, true)
}

/// [`trainable_for`] without the warning: a score finds the columns the fit hashed, and the
/// fit already said which it left out.
pub(crate) fn quiet_trainable_for<M: Model + ?Sized>(
    model: &M,
    dataset: &Dataset,
    target: &str,
) -> Result<Option<Dataset>, ModelError> {
    trainable_by(model, dataset, target, false)
}

fn trainable_by<M: Model + ?Sized>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    loud: bool,
) -> Result<Option<Dataset>, ModelError> {
    match model.picks_columns() {
        true if dataset.height() == 0 => Err(ModelError::NoRows),
        true => Ok(None),
        false => reduce(dataset, target, loud, model.query()),
    }
}

/// `dataset` without its identifier and constant columns ([`ColumnRole::left_out`]), and one
/// warning that names them, or `None` when it has none. The target always stays. `fit`,
/// [`GridSearchCV`] and [`cross_val_score`] train on what this keeps.
///
/// [`ColumnRole::left_out`]: crate::metadata::dataset::role::ColumnRole::left_out
pub(crate) fn trainable(dataset: &Dataset, target: &str) -> Result<Option<Dataset>, ModelError> {
    reduce(dataset, target, true, None)
}

/// [`trainable`], and the warning only when `loud`; the column `query` stays too.
fn reduce(
    dataset: &Dataset,
    target: &str,
    loud: bool,
    query: Option<&str>,
) -> Result<Option<Dataset>, ModelError> {
    if dataset.height() == 0 {
        return Err(ModelError::NoRows);
    }
    // A role comes with the stats. A column without one yet (a preprocessed one, in a
    // `Pipeline`) would read as a feature, so the same rows could train on other columns
    // depending on what ran before: find the missing ones first, in one pass.
    dataset.try_fill_roles()?;
    let (mut kept, mut out): (Vec<String>, Vec<(String, &'static str)>) = (Vec::new(), Vec::new());
    for name in dataset.columns() {
        let role = dataset.try_column_info(&name)?.role();
        match name != target && Some(name.as_str()) != query && role.left_out() {
            true => out.push((name, role.as_str())),
            false => kept.push(name),
        }
    }
    let Some((first, _)) = out.first() else {
        return Ok(None);
    };
    if loud {
        let named: Vec<String> = out
            .iter()
            .map(|(name, role)| format!("{name} ({role})"))
            .collect();
        warn(format_args!(
            "fit leaves out {}: such columns teach a model nothing about new rows. To learn from \
             one anyway: ds.set_role(\"{first}\", ColumnRole::Feature)",
            named.join(", ")
        ));
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    Ok(Some(dataset.try_select(&kept)?))
}

/// The rules of a warm start that keeps the `have` trees of a model now set to `want` of them,
/// scikit-learn's: no fewer than it has, on the `same` features and classes. With as many there
/// is nothing to train, which it says.
pub(crate) fn kept(
    have: usize,
    want: usize,
    setting: &'static str,
    same: bool,
) -> Result<(), ModelError> {
    rule(
        same,
        "warm_start",
        true,
        "the features, classes and categories of the last fit, or a model not fitted yet",
    )?;
    rule(
        want >= have,
        setting,
        format!("{want}, after a fit of {have}"),
        "with warm_start(true), as many as the model has or more",
    )?;
    if want == have {
        crate::error::warn(format_args!(
            "warm_start: the model has {have} already, so this fit trains nothing; raise {setting}"
        ));
    }
    Ok(())
}

/// [`ModelError::InvalidSetting`] unless `ok`. Each settings struct's `check` is made of
/// these, so a setter, a search and a loaded file refuse the same values.
pub(crate) fn rule(
    ok: bool,
    setting: &'static str,
    value: impl ToString,
    expected: &'static str,
) -> Result<(), ModelError> {
    match ok {
        true => Ok(()),
        false => Err(ModelError::InvalidSetting {
            setting,
            value: value.to_string(),
            expected,
        }),
    }
}

/// Panics at the caller's line with [`ModelError::InvalidSetting`] unless `ok`.
#[track_caller]
pub(crate) fn check(ok: bool, setting: &'static str, value: impl ToString, expected: &'static str) {
    rule(ok, setting, value, expected).or_fatal();
}

/// [`rule`] that `value` is a finite number above 0.
pub(crate) fn above_zero(name: &'static str, value: f64) -> Result<(), ModelError> {
    rule(
        value.is_finite() && value > 0.0,
        name,
        value,
        "a finite number above 0",
    )
}

/// [`rule`] that `value` is a finite number of 0 or more.
pub(crate) fn at_least_zero(name: &'static str, value: f64) -> Result<(), ModelError> {
    rule(
        value.is_finite() && value >= 0.0,
        name,
        value,
        "a finite number of 0 or more",
    )
}

/// [`rule`] that `value` is a share above 0 up to 1.
pub(crate) fn share(name: &'static str, value: f64) -> Result<(), ModelError> {
    rule(
        value > 0.0 && value <= 1.0,
        name,
        value,
        "a share above 0.0 up to 1.0",
    )
}

/// [`rule`] that `value` is a chance, 0 to 1.
pub(crate) fn unit(name: &'static str, value: f64) -> Result<(), ModelError> {
    rule(
        (0.0..=1.0).contains(&value),
        name,
        value,
        "a chance from 0.0 to 1.0",
    )
}

/// "null" or "nulls", for the error messages.
fn runs_listed(runs: usize) -> String {
    match runs {
        0 => "no runs yet: fit a model on this CSV first".into(),
        1 => "one run, r01".into(),
        _ => format!("{runs} runs (r01 to r{runs:02}); open ds.journal() to see them"),
    }
}

fn nulls_word(n: usize) -> &'static str {
    if n == 1 { "null" } else { "nulls" }
}

/// The error of learned values from the cache that don't fit together, like 3 coefficients for
/// 2 features: such a record is skipped and the model trains instead.
pub(crate) fn bad_learned(why: String) -> ModelError {
    ModelError::Learned(<serde_json::Error as serde::de::Error>::custom(why))
}

/// The classes of a classifier's target with no nulls, sorted like [`LabelEncoder`], and the
/// target as their codes 0, 1, 2, ... in `Float64`: the check every classifier's `fit` makes.
pub(crate) fn label_target(
    dataset: &Dataset,
    target: &str,
) -> Result<(Vec<String>, Series), ModelError> {
    if dataset.height() == 0 {
        return Err(ModelError::NoRows);
    }
    let info = dataset.try_column_info(target)?;
    if info.null_count > 0 {
        return Err(ModelError::TargetNulls {
            column: target.into(),
            nulls: info.null_count,
        });
    }
    // scikit-learn: "Input y contains NaN" (the stats skip NaN, so the mean can't tell).
    if info.missing_count > info.null_count {
        return Err(ModelError::NotFinite {
            column: target.into(),
        });
    }
    // A float target with a fraction is a regression target, as in scikit-learn's
    // `type_of_target`; whole numbers like 0.0 / 1.0 are classes.
    if dataset.column(target)?.dtype().is_float() {
        // Float32 too, as Float64.
        let t = col(target).cast(DataType::Float64);
        let fraction: DataFrame = dataset
            .dataframe
            .clone()
            .lazy()
            // Names of their own: a target named "nan" once clashed with the second.
            .select([
                t.clone()
                    .filter(
                        (t.clone() % lit(1.0))
                            .neq(lit(0.0))
                            .and(t.clone().is_finite()),
                    )
                    .first()
                    .alias("\0fraction"),
                t.is_finite().not().any(true).alias("\0nan"),
            ])
            .collect()?;
        // NaN is missing, as a null is, not a class (scikit-learn: "Input y contains NaN"), and
        // an infinity is no class either.
        if fraction.columns()[1].bool()?.get(0) == Some(true) {
            return Err(ModelError::NotFinite {
                column: target.into(),
            });
        }
        if let Some(value) = fraction.columns()[0].f64()?.get(0) {
            return Err(ModelError::ContinuousTarget {
                column: target.into(),
                value,
            });
        }
    }
    label_codes(dataset, target)
}

/// The classes of `target` and each row's code, a float with a fraction a class too: what
/// [`label_target`] gives once its checks pass.
pub(crate) fn label_codes(
    dataset: &Dataset,
    target: &str,
) -> Result<(Vec<String>, Series), ModelError> {
    let y: Dataset = dataset.try_select(&[target])?;
    let mut encoder: LabelEncoder = LabelEncoder::new();
    encoder.try_fit(&y)?;
    let codes: Series = encoder
        .try_transform(&y)?
        .column(target)?
        .as_materialized_series()
        .cast(&DataType::Float64)?
        .rechunk();
    Ok((encoder.classes_, codes))
}

/// The place of the first highest value, as numpy's `argmax` gives it on numbers. A NaN (a
/// candidate whose score failed) is never chosen while another value is a number, where
/// `argmax` would take the first NaN. The CV models pick their best setting with it.
pub(crate) fn first_best(values: &[f64]) -> usize {
    (1..values.len()).fold(0, |best, i| {
        let better: bool =
            values[i] > values[best] || (values[best].is_nan() && !values[i].is_nan());
        if better { i } else { best }
    })
}

/// Refuses a target of one class, for the classifiers that need two (scikit-learn's
/// `LogisticRegression`; a tree or a forest learns one class).
pub(crate) fn two_classes(classes: &[String], target: &str) -> Result<(), ModelError> {
    if classes.len() < 2 {
        return Err(ModelError::OneClass {
            column: target.into(),
            class: classes.first().cloned().unwrap_or_default(),
        });
    }
    Ok(())
}

/// `classes` as a series of the target's type `dtype`: what a classifier's `predict` returns.
/// Polars can't cast text to `Boolean`, so booleans are read by hand.
pub(crate) fn class_labels(
    name: &str,
    classes: &[String],
    dtype: &DataType,
) -> Result<Series, ModelError> {
    if dtype.is_bool() {
        let values: Vec<bool> = classes.iter().map(|c| c == "true").collect();
        return Ok(Series::new(name.into(), values));
    }
    // Polars reads no text as a duration: the way back from `as_text`, `1m 30s`.
    if let DataType::Duration(unit) = dtype {
        let values: Vec<Option<i64>> = classes
            .iter()
            .map(|c| crate::utils::duration_from_text(c, *unit))
            .collect();
        if let Some(at) = values.iter().position(Option::is_none) {
            return Err(bad_learned(format!(
                "the class '{}' is no duration",
                classes[at]
            )));
        }
        return Ok(Series::new(name.into(), values).cast(dtype)?);
    }
    Ok(Series::new(name.into(), classes).cast(dtype)?)
}
