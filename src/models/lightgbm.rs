//! [`LGBMRegressor`] and [`LGBMClassifier`]: gradient boosting with LightGBM's names,
//! defaults and split rules, on rusmlai's histogram tree engine (`models/hist.rs`).
//!
//! The engine is the one of [`HistGradientBoostingRegressor`](crate::models::HistGradientBoostingRegressor);
//! these types only map LightGBM's settings onto it (`Library`): leaf-wise trees of 31
//! leaves, a learning rate of 0.1, leaves of at least 20 rows (`min_child_samples`), counted as
//! LightGBM counts them, from each side's share of the hessian.

use std::io::{self, Write};

use polars::prelude::{DataType, NamedFrom, Series};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::{
    above_zero, at_least_zero,
    dropout::{Bagging, Dart, Goss, LightRandom},
    rank::RankRule,
    share,
};
use crate::{
    dataset::Dataset,
    metadata::models::CachedRun,
    models::{
        Classifier, Model, ModelError, Regressor, bad_learned,
        boosting::{
            Fitted, Learned, Library, Loss, Plan, boosted_model, categorical_columns, class_shares,
            fit_classifier, fit_regressor, scores_of,
        },
        constraints::{Interactions, Signs, check_interactions, check_signs, signs_of},
        hist::{Categories, Rules, Step},
        rule,
        tree::{ClassWeight, Tree, labels_and_shares, pick_classes, share_columns},
    },
};

/// LightGBM's settings, with its names and defaults (lightgbm 4.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)] // a misspelled setting is an error, never ignored
pub(crate) struct LgbmParams {
    /// `None`: `"regression"` for a regressor, `"binary"` or `"multiclass"` for a classifier.
    objective: Option<String>,
    n_estimators: usize,
    learning_rate: f64,
    num_leaves: usize,
    /// 0 or less is no limit.
    max_depth: i64,
    min_child_samples: usize,
    min_child_weight: f64,
    min_split_gain: f64,
    subsample: f64,
    subsample_freq: usize,
    colsample_bytree: f64,
    feature_fraction_bynode: f64,
    reg_alpha: f64,
    reg_lambda: f64,
    max_delta_step: f64,
    random_state: Option<u64>,
    max_bin: usize,
    min_data_in_bin: usize,
    boost_from_average: bool,
    alpha: f64,
    fair_c: f64,
    poisson_max_delta_step: f64,
    tweedie_variance_power: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    class_weight: Option<ClassWeight>,
    is_unbalance: bool,
    scale_pos_weight: f64,
    /// `None`: no early stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    early_stopping_rounds: Option<usize>,
    /// Written only when set, as the two below.
    #[serde(default, skip_serializing_if = "Signs::is_empty")]
    monotone_constraints: Signs,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    interaction_constraints: Option<Interactions>,
    /// Dropout and GOSS, written only when set. `None` is LightGBM's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boosting_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data_sample_strategy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drop_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skip_drop: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_drop: Option<i64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    uniform_drop: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    xgboost_dart_mode: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    top_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    other_rate: Option<f64>,
    /// A ranker's query column, and its settings.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    qid: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lambdarank_truncation_level: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lambdarank_norm: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sigmoid: Option<f64>,
}

impl Default for LgbmParams {
    fn default() -> Self {
        Self {
            objective: None,
            n_estimators: 100,
            learning_rate: 0.1,
            num_leaves: 31,
            max_depth: -1,
            min_child_samples: 20,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
            subsample: 1.0,
            subsample_freq: 0,
            colsample_bytree: 1.0,
            feature_fraction_bynode: 1.0,
            reg_alpha: 0.0,
            reg_lambda: 0.0,
            max_delta_step: 0.0,
            random_state: None,
            max_bin: 255,
            min_data_in_bin: 3,
            boost_from_average: true,
            alpha: 0.9,
            fair_c: 1.0,
            poisson_max_delta_step: 0.7,
            tweedie_variance_power: 1.5,
            class_weight: None,
            is_unbalance: false,
            scale_pos_weight: 1.0,
            early_stopping_rounds: None,
            monotone_constraints: Signs::new(),
            interaction_constraints: None,
            boosting_type: None,
            data_sample_strategy: None,
            drop_rate: None,
            skip_drop: None,
            max_drop: None,
            uniform_drop: false,
            xgboost_dart_mode: false,
            top_rate: None,
            other_rate: None,
            qid: String::new(),
            lambdarank_truncation_level: None,
            lambdarank_norm: None,
            sigmoid: None,
        }
    }
}

impl LgbmParams {
    fn dart(&self) -> bool {
        self.boosting_type.as_deref() == Some("dart")
    }

    fn forest(&self) -> bool {
        matches!(self.boosting_type.as_deref(), Some("rf" | "random_forest"))
    }

    /// LightGBM reads the older `boosting_type="goss"` as this strategy.
    fn goss(&self) -> bool {
        self.boosting_type.as_deref() == Some("goss")
            || self.data_sample_strategy.as_deref() == Some("goss")
    }

    /// The objective's main name, from LightGBM's own aliases.
    fn objective(&self, classifier: bool, classes: usize) -> &str {
        match self.objective.as_deref() {
            Some(
                "regression"
                | "regression_l2"
                | "l2"
                | "mean_squared_error"
                | "mse"
                | "l2_root"
                | "root_mean_squared_error"
                | "rmse",
            ) => "regression",
            Some("regression_l1" | "l1" | "mean_absolute_error" | "mae") => "regression_l1",
            Some("mean_absolute_percentage_error" | "mape") => "mape",
            Some("softmax" | "multiclass") => "multiclass",
            Some(other) => other,
            None if !classifier => "regression",
            None if classes > 2 => "multiclass",
            None => "binary",
        }
    }

    /// The objective as LightGBM's model file has it, for `classes` classes (0 for a regressor).
    pub(crate) fn objective_line(&self, classes: usize) -> String {
        match self.objective(classes > 0, classes) {
            "binary" => "binary sigmoid:1".into(),
            "multiclass" => format!("multiclass num_class:{classes}"),
            other => other.into(),
        }
    }
}

const REGRESSION: &str = "\"regression\", \"regression_l1\", \"huber\", \"fair\", \"poisson\", \
                          \"quantile\", \"mape\", \"gamma\" or \"tweedie\" (or one of their aliases)";
const CLASSIFICATION: &str = "\"binary\" (two classes) or \"multiclass\"";

const REGRESSION_OBJECTIVES: [&str; 9] = [
    "regression",
    "regression_l1",
    "huber",
    "fair",
    "quantile",
    "mape",
    "poisson",
    "gamma",
    "tweedie",
];

impl Library for LgbmParams {
    fn check(&self, classifier: bool) -> Result<(), ModelError> {
        let given: &str = self.objective.as_deref().unwrap_or_default();
        match classifier {
            true => {
                let ok: bool = matches!(
                    self.objective.as_deref(),
                    None | Some("binary" | "multiclass" | "softmax")
                );
                rule(ok, "objective", given, CLASSIFICATION)?;
                self.class_weight
                    .as_ref()
                    .map_or(Ok(()), |w| w.check(false))?;
            }
            false if given == "lambdarank" || !self.qid.is_empty() => {
                rule(
                    given == "lambdarank",
                    "objective",
                    given,
                    "\"lambdarank\" for a ranker",
                )?;
                rule(
                    !self.qid.is_empty(),
                    "qid",
                    "\"\"",
                    "the column that names each row's query: LGBMRanker::new(\"query\")",
                )?;
                let level: usize = self.lambdarank_truncation_level.unwrap_or(30);
                rule(level > 0, "lambdarank_truncation_level", level, "1 or more")?;
                above_zero("sigmoid", self.sigmoid.unwrap_or(1.0))?;
            }
            false => {
                let ok: bool = REGRESSION_OBJECTIVES.contains(&self.objective(false, 0));
                rule(ok, "objective", given, REGRESSION)?;
                rule(
                    self.class_weight.is_none(),
                    "class_weight",
                    "set",
                    "none: a regressor has no classes",
                )?;
            }
        }
        let rounds: usize = self.early_stopping_rounds.unwrap_or(1);
        rule(rounds > 0, "early_stopping_rounds", rounds, "1 or more")?;
        rule(
            self.n_estimators > 0,
            "n_estimators",
            self.n_estimators,
            "1 or more",
        )?;
        above_zero("learning_rate", self.learning_rate)?;
        rule(
            self.num_leaves >= 2,
            "num_leaves",
            self.num_leaves,
            "2 or more",
        )?;
        at_least_zero("min_child_weight", self.min_child_weight)?;
        at_least_zero("min_split_gain", self.min_split_gain)?;
        share("subsample", self.subsample)?;
        share("colsample_bytree", self.colsample_bytree)?;
        share("feature_fraction_bynode", self.feature_fraction_bynode)?;
        at_least_zero("reg_alpha", self.reg_alpha)?;
        at_least_zero("reg_lambda", self.reg_lambda)?;
        at_least_zero("max_delta_step", self.max_delta_step)?;
        rule(
            (2..=65_535).contains(&self.max_bin),
            "max_bin",
            self.max_bin,
            "2 to 65,535",
        )?;
        rule(
            self.min_data_in_bin >= 1,
            "min_data_in_bin",
            self.min_data_in_bin,
            "1 or more",
        )?;
        above_zero("alpha", self.alpha)?;
        above_zero("fair_c", self.fair_c)?;
        above_zero("poisson_max_delta_step", self.poisson_max_delta_step)?;
        let power: f64 = self.tweedie_variance_power;
        rule(
            (1.0..2.0).contains(&power),
            "tweedie_variance_power",
            power,
            "1.0 up to below 2.0",
        )?;
        above_zero("scale_pos_weight", self.scale_pos_weight)?;
        // LightGBM: "Cannot set is_unbalance and scale_pos_weight at the same time".
        rule(
            !self.is_unbalance || self.scale_pos_weight == 1.0,
            "scale_pos_weight",
            self.scale_pos_weight,
            "1.0 while is_unbalance is on, as in LightGBM",
        )?;
        let boosting: &str = self.boosting_type.as_deref().unwrap_or("gbdt");
        rule(
            matches!(boosting, "gbdt" | "dart" | "goss" | "rf" | "random_forest"),
            "boosting_type",
            boosting,
            "\"gbdt\", \"dart\", \"goss\" or \"rf\"",
        )?;
        let strategy: &str = self.data_sample_strategy.as_deref().unwrap_or("bagging");
        rule(
            matches!(strategy, "bagging" | "goss"),
            "data_sample_strategy",
            strategy,
            "\"bagging\" or \"goss\"",
        )?;
        crate::models::unit("drop_rate", self.drop_rate.unwrap_or(0.1))?;
        crate::models::unit("skip_drop", self.skip_drop.unwrap_or(0.5))?;
        let (top, other): (f64, f64) =
            (self.top_rate.unwrap_or(0.2), self.other_rate.unwrap_or(0.1));
        share("top_rate", top)?;
        share("other_rate", other)?;
        rule(
            !self.goss() || top + other <= 1.0,
            "top_rate",
            format!("{top} beside an other_rate of {other}"),
            "two shares that add up to 1 at most",
        )?;
        // LightGBM: "Cannot use bagging in GOSS".
        let bagging: bool = self.subsample < 1.0 && self.subsample_freq > 0;
        rule(
            !self.goss() || !bagging,
            "subsample",
            self.subsample,
            "1.0 with GOSS, which draws the rows itself, as in LightGBM",
        )?;
        // LightGBM warns ("Early stopping is not available in dart mode") and trains every round.
        rule(
            !self.dart() || self.early_stopping_rounds.is_none(),
            "early_stopping_rounds",
            rounds,
            "off with \"dart\": later rounds change the earlier trees, so no round is the best one",
        )?;
        check_signs("monotone_constraints", &self.monotone_constraints)?;
        self.interaction_constraints
            .as_ref()
            .map_or(Ok(()), |groups| {
                check_interactions("interaction_constraints", groups, false)
            })
    }

    fn constraints(&self) -> (Option<&Signs>, Option<&Interactions>) {
        (
            Some(&self.monotone_constraints),
            self.interaction_constraints.as_ref(),
        )
    }

    fn plan(&self, _rows: usize) -> Plan {
        let (bagging_seed, drop_seed): (u32, u32) = LightRandom::seeds(self.random_state);
        Plan {
            rounds: self.n_estimators,
            step: Step {
                l1: self.reg_alpha,
                min_gain: self.min_split_gain,
                min_hessian: self.min_child_weight,
                max_delta: self.max_delta_step,
                // LightGBM's forest takes each tree whole.
                ..Step::new(
                    self.reg_lambda,
                    if self.forest() {
                        1.0
                    } else {
                        self.learning_rate
                    },
                )
            },
            max_depth: (self.max_depth > 0).then_some(self.max_depth as usize),
            max_leaf_nodes: Some(self.num_leaves),
            depth_wise: false,
            min_samples_leaf: self.min_child_samples,
            max_features: 1.0,
            by_tree: self.colsample_bytree,
            by_level: 1.0,
            by_node: self.feature_fraction_bynode,
            subsample: self.subsample,
            subsample_freq: self.subsample_freq,
            rules: Rules::Lightgbm,
            seed: self.random_state.unwrap_or(0),
            early_stopping: self.early_stopping_rounds.is_some(),
            validation_fraction: 0.1,
            n_iter_no_change: self.early_stopping_rounds.unwrap_or(10),
            tol: 0.0,
            keep_best: true,
            base_score: (!self.boost_from_average).then_some(0.0),
            symmetric: None,
            dart: self.dart().then(|| Dart::Lightgbm {
                rate: self.drop_rate.unwrap_or(0.1),
                skip: self.skip_drop.unwrap_or(0.5),
                most: self.max_drop.unwrap_or(50),
                uniform: self.uniform_drop,
                xgboost_mode: self.xgboost_dart_mode,
                seed: drop_seed,
            }),
            goss: self.goss().then(|| {
                Goss::new(
                    self.top_rate.unwrap_or(0.2),
                    self.other_rate.unwrap_or(0.1),
                    self.learning_rate,
                    bagging_seed,
                )
            }),
            forest: self.forest(),
            bagging: self
                .forest()
                .then(|| Bagging::new(self.subsample, bagging_seed)),
            constraints: std::sync::Arc::default(),
        }
    }

    fn rounds_setting(&self) -> Option<&'static str> {
        Some("n_estimators")
    }

    fn max_bins(&self) -> usize {
        self.max_bin
    }

    fn min_data_in_bin(&self) -> usize {
        self.min_data_in_bin
    }

    fn categorical(&self, dataset: &Dataset, target: &str) -> Result<Vec<String>, ModelError> {
        categorical_columns(dataset, target, None)
    }

    fn ranks(&self) -> Option<(&str, RankRule)> {
        let norm: bool = self.lambdarank_norm.unwrap_or(true);
        let rule: RankRule = RankRule {
            xgboost: false,
            top: self.lambdarank_truncation_level.unwrap_or(30),
            exp_gain: true,
            pairwise: false,
            norm,
            by_distance: norm,
            sigmoid: self.sigmoid.unwrap_or(1.0),
            eval_at: 5,
        };
        (self.objective.as_deref() == Some("lambdarank")).then_some((self.qid.as_str(), rule))
    }

    fn regression<'a>(&self, y: &'a [f64]) -> Result<Loss<'a>, ModelError> {
        let name: &str = self.objective(false, 0);
        let refuse = |expected: &'static str| ModelError::InvalidSetting {
            setting: "objective",
            value: name.into(),
            expected,
        };
        let at_least_zero: bool = y.iter().all(|v| *v >= 0.0);
        Ok(match name {
            "regression" => Loss::Squared(y),
            "regression_l1" => Loss::Absolute(y),
            "huber" => Loss::Huber(y, self.alpha),
            "fair" => Loss::Fair(y, self.fair_c),
            "quantile" if self.alpha < 1.0 => Loss::Quantile(y, self.alpha),
            // LightGBM's own check: a quantile is between 0 and 1 (the setter checks above 0).
            "quantile" => {
                return Err(ModelError::InvalidSetting {
                    setting: "alpha",
                    value: self.alpha.to_string(),
                    expected: "a number between 0 and 1 for \"quantile\"",
                });
            }
            "mape" => Loss::Mape(y),
            "poisson" if at_least_zero => Loss::Poisson(y, self.poisson_max_delta_step),
            "gamma" if y.iter().all(|v| *v > 0.0) => Loss::Gamma(y),
            "tweedie" if at_least_zero => Loss::Tweedie(y, self.tweedie_variance_power),
            "poisson" | "tweedie" => {
                return Err(refuse(
                    "a target of 0 or more for \"poisson\" and \"tweedie\"",
                ));
            }
            "gamma" => return Err(refuse("a target above 0 in every row for \"gamma\"")),
            _ => return Err(refuse(REGRESSION)),
        })
    }

    fn classification<'a>(
        &self,
        y: &'a [u32],
        classes: usize,
        train: usize,
    ) -> Result<Loss<'a>, ModelError> {
        match (self.objective(true, classes), classes) {
            // One class boosts as two, as LightGBM's wrapper does.
            ("binary", 1 | 2) => {
                // LightGBM's `is_unbalance`: the rarer class counts as much as the other, counted
                // on the training rows (the eval_set's follow them in `y`).
                let positives: f64 = y[..train].iter().filter(|c| **c == 1).count() as f64;
                let negatives: f64 = train as f64 - positives;
                let mut labels: [f64; 2] = [1.0, 1.0];
                if self.is_unbalance && positives > 0.0 && negatives > 0.0 {
                    match positives > negatives {
                        true => labels[0] = positives / negatives,
                        false => labels[1] = negatives / positives,
                    }
                }
                labels[1] *= self.scale_pos_weight;
                Ok(Loss::Binary(y, labels))
            }
            ("multiclass", k) if k > 2 => Ok(Loss::Classes(y, k, k as f64 / (k as f64 - 1.0))),
            _ => Err(ModelError::InvalidSetting {
                setting: "objective",
                value: self.objective(true, classes).into(),
                expected: CLASSIFICATION,
            }),
        }
    }

    fn class_weight(&self) -> Option<&ClassWeight> {
        self.class_weight.as_ref()
    }

    fn one_class(&self) -> bool {
        true
    }

    fn log_link(&self) -> bool {
        matches!(self.objective(false, 0), "poisson" | "gamma" | "tweedie")
    }
}

macro_rules! lgbm_settings {
    ($model:ident) => {
        impl $model {
            /// How the prediction must follow a feature: 1, it never falls as the feature
            /// rises; -1, it never rises; a feature left out is free:
            /// `.monotone_constraints(&[("area", 1), ("age", -1)])`.
            #[track_caller]
            pub fn monotone_constraints(mut self, signs: &[(&str, i32)]) -> Self {
                self.params.monotone_constraints = signs_of(signs);
                self.checked()
            }

            /// Which features may act together: a branch splits only on features of one group,
            /// `vec![vec!["age", "income"], vec!["city"]]`. A feature that no group names
            /// is never split on, as in LightGBM.
            /// Default: any features.
            #[track_caller]
            pub fn interaction_constraints(mut self, groups: Vec<Vec<&str>>) -> Self {
                self.params.interaction_constraints = Some(groups.into());
                self.checked()
            }

            /// Stop when the loss on the eval set has not got better for this many rounds,
            /// then keep the trees up to the best round, as LightGBM does (predict then uses the
            /// best round). Needs [`Self::fit_eval_set`]. Default: off, every round trains.
            #[track_caller]
            pub fn early_stopping_rounds(mut self, early_stopping_rounds: usize) -> Self {
                self.params.early_stopping_rounds = Some(early_stopping_rounds);
                self.checked()
            }

            /// `"gbdt"` (the default), or `"dart"`: dropout. While a round grows its trees, each
            /// earlier round is left out of the scores with chance `drop_rate`, so the first
            /// trees stop carrying the model alone. A round takes longer, as every row walks the
            /// trees left out. `"rf"`: a random forest. Every tree grows on the gradients of the start
            /// and on rows of its own, and the model is the mean of the trees, not a sum with
            /// a `learning_rate`. It needs `subsample` below 1.0 with `subsample_freq` 1 or more,
            /// `colsample_bytree` below 1.0, or `"goss"` rows. A tree with no split is one
            /// leaf with the value of its rows (LightGBM counts it as 0). `"goss"` is LightGBM's older name for
            /// `data_sample_strategy("goss")`. The trees and the draws of the rows are LightGBM's.
            #[track_caller]
            pub fn boosting_type(mut self, boosting_type: &str) -> Self {
                self.params.boosting_type = Some(boosting_type.into());
                self.checked()
            }

            /// With `"dart"`: the chance that a round leaves an earlier one out, 0 to 1. Default 0.1.
            #[track_caller]
            pub fn drop_rate(mut self, drop_rate: f64) -> Self {
                self.params.drop_rate = Some(drop_rate);
                self.checked()
            }

            /// With `"dart"`: the chance that a round leaves none out, 0 to 1. Default 0.5.
            #[track_caller]
            pub fn skip_drop(mut self, skip_drop: f64) -> Self {
                self.params.skip_drop = Some(skip_drop);
                self.checked()
            }

            /// With `"dart"`: the most rounds left out at once. Default 50; below 0 is no limit
            /// (0 is one, as in LightGBM 4.7).
            pub fn max_drop(mut self, max_drop: i64) -> Self {
                self.params.max_drop = Some(max_drop);
                self
            }

            /// With `"dart"`: draw every earlier round alike, not by its weight. Default `false`.
            pub fn uniform_drop(mut self, uniform_drop: bool) -> Self {
                self.params.uniform_drop = uniform_drop;
                self
            }

            /// With `"dart"`: weigh the trees as XGBoost's dropout does. Default `false`.
            pub fn xgboost_dart_mode(mut self, xgboost_dart_mode: bool) -> Self {
                self.params.xgboost_dart_mode = xgboost_dart_mode;
                self
            }

            /// `"bagging"` (the default: `subsample` and `subsample_freq`), or `"goss"`: after
            /// the first 1 / `learning_rate` rounds, each round grows on the `top_rate` rows with
            /// the largest gradients and on `other_rate` rows drawn from the rest, which count
            /// for all of the rest. The rows are those LightGBM draws with `n_jobs=1`.
            #[track_caller]
            pub fn data_sample_strategy(mut self, data_sample_strategy: &str) -> Self {
                self.params.data_sample_strategy = Some(data_sample_strategy.into());
                self.checked()
            }

            /// With `"goss"`: the share of the rows kept for their large gradients. Default 0.2.
            #[track_caller]
            pub fn top_rate(mut self, top_rate: f64) -> Self {
                self.params.top_rate = Some(top_rate);
                self.checked()
            }

            /// With `"goss"`: the share of the rows drawn from the others. Default 0.1.
            #[track_caller]
            pub fn other_rate(mut self, other_rate: f64) -> Self {
                self.params.other_rate = Some(other_rate);
                self.checked()
            }

            /// The rounds of trees. Default 100.
            #[track_caller]
            pub fn n_estimators(mut self, n_estimators: usize) -> Self {
                self.params.n_estimators = n_estimators;
                self.checked()
            }

            /// How much of each tree's step is taken, above 0. Default 0.1.
            #[track_caller]
            pub fn learning_rate(mut self, learning_rate: f64) -> Self {
                self.params.learning_rate = learning_rate;
                self.checked()
            }

            /// The most leaves of a tree, 2 or more. Default 31. A tree splits its best leaf
            /// first.
            #[track_caller]
            pub fn num_leaves(mut self, num_leaves: usize) -> Self {
                self.params.num_leaves = num_leaves;
                self.checked()
            }

            /// The most splits between the root and a leaf; 0 or less (the default, -1) is no
            /// limit.
            pub fn max_depth(mut self, max_depth: i64) -> Self {
                self.params.max_depth = max_depth;
                self
            }

            /// The fewest rows in a leaf. Default 20. Like LightGBM, a side's rows are its
            /// share of the hessian times the node's rows, rounded.
            pub fn min_child_samples(mut self, min_child_samples: usize) -> Self {
                self.params.min_child_samples = min_child_samples;
                self
            }

            /// The least sum of hessians in a leaf. Default 1e-3.
            #[track_caller]
            pub fn min_child_weight(mut self, min_child_weight: f64) -> Self {
                self.params.min_child_weight = min_child_weight;
                self.checked()
            }

            /// The least a split must take off the loss. Default 0.
            #[track_caller]
            pub fn min_split_gain(mut self, min_split_gain: f64) -> Self {
                self.params.min_split_gain = min_split_gain;
                self.checked()
            }

            /// The share of the rows the trees grow on, drawn anew every `subsample_freq`
            /// rounds. Default 1. Like LightGBM, it does nothing while `subsample_freq` is 0.
            #[track_caller]
            pub fn subsample(mut self, subsample: f64) -> Self {
                self.params.subsample = subsample;
                self.checked()
            }

            /// How many rounds a draw of `subsample` lasts; 0 (the default) draws none.
            pub fn subsample_freq(mut self, subsample_freq: usize) -> Self {
                self.params.subsample_freq = subsample_freq;
                self
            }

            /// The share of the features each tree draws (LightGBM's `feature_fraction`), at
            /// least 2 of them. Default 1.
            #[track_caller]
            pub fn colsample_bytree(mut self, colsample_bytree: f64) -> Self {
                self.params.colsample_bytree = colsample_bytree;
                self.checked()
            }

            /// The share of the tree's features each node draws. Default 1.
            #[track_caller]
            pub fn feature_fraction_bynode(mut self, feature_fraction_bynode: f64) -> Self {
                self.params.feature_fraction_bynode = feature_fraction_bynode;
                self.checked()
            }

            /// The L1 penalty on the leaf values. Default 0.
            #[track_caller]
            pub fn reg_alpha(mut self, reg_alpha: f64) -> Self {
                self.params.reg_alpha = reg_alpha;
                self.checked()
            }

            /// The L2 penalty on the leaf values. Default 0.
            #[track_caller]
            pub fn reg_lambda(mut self, reg_lambda: f64) -> Self {
                self.params.reg_lambda = reg_lambda;
                self.checked()
            }

            /// The most a leaf value moves before the learning rate, 0 (the default) for no
            /// limit.
            #[track_caller]
            pub fn max_delta_step(mut self, max_delta_step: f64) -> Self {
                self.params.max_delta_step = max_delta_step;
                self.checked()
            }

            /// The seed of `subsample` and the feature draws. Default: LightGBM's fixed seeds.
            pub fn random_state(mut self, random_state: u64) -> Self {
                self.params.random_state = Some(random_state);
                self
            }

            /// The most buckets per feature, 2 to 65,535. Default 255. More buckets split a
            /// feature of many values more finely, at the cost of larger histograms.
            #[track_caller]
            pub fn max_bin(mut self, max_bin: usize) -> Self {
                self.params.max_bin = max_bin;
                self.checked()
            }

            /// The fewest rows of a bucket: a value of fewer rows shares its bucket with the
            /// values above it. Default 3. Only a feature with at most `max_bin` distinct
            /// values is bucketed this way; one with more gets quantile buckets.
            #[track_caller]
            pub fn min_data_in_bin(mut self, min_data_in_bin: usize) -> Self {
                self.params.min_data_in_bin = min_data_in_bin;
                self.checked()
            }

            /// `true` (the default) starts every prediction from the constant with the lowest
            /// loss (the mean, the median, the log-odds of the second class, ...); `false`
            /// from 0.
            pub fn boost_from_average(mut self, boost_from_average: bool) -> Self {
                self.params.boost_from_average = boost_from_average;
                self
            }
        }
    };
}

boosted_model! {
    regressor
    /// Gradient boosting with LightGBM's names, defaults and split rules: `lightgbm.LGBMRegressor`.
    ///
    /// Each round grows a tree leaf by leaf, up to `num_leaves` (31), with a learning rate of
    /// 0.1 and leaves of at least `min_child_samples` (20) rows. The predictions start from
    /// the constant with the lowest loss (`boost_from_average`). A split's threshold lies
    /// halfway between the smallest value on its right and the value before it, as in
    /// LightGBM, and of two splits with the same gain the first feature wins, or on one
    /// feature the highest threshold. With at most 255 distinct values per feature, each with
    /// 3 rows or more, LightGBM's buckets hold one value each, like rusmlai's, and the trees
    /// are LightGBM's, node for node: the predictions agree to 1e-6 for every objective but
    /// `"quantile"`. LightGBM also splits a node whose rows all have one gradient, on
    /// rounding noise; rusmlai does not. Such a split changes no prediction, except with the
    /// losses whose leaves take a quantile of their rows (`"quantile"`, rarely
    /// `"regression_l1"` and `"mape"`).
    ///
    /// Objectives: `"regression"` (the default), `"regression_l1"`, `"huber"` (`alpha`),
    /// `"fair"` (`fair_c`), `"quantile"` (`alpha`), `"mape"`, `"poisson"`
    /// (`poisson_max_delta_step`), `"gamma"` and `"tweedie"` (`tweedie_variance_power`), and
    /// their LightGBM aliases (`"l2"`, `"mse"`, `"l1"`, `"mae"`, ...).
    ///
    /// LightGBM settings with no setter: `n_jobs` (`num_threads`), `verbose`, `device_type`,
    /// `importance_type`, `subsample_for_bin` (rusmlai bins from 200,000 rows too),
    /// `deterministic`, `force_col_wise`, `force_row_wise`, `histogram_pool_size`, the file,
    /// network and GPU settings. Not yet: `extra_trees`, `path_smooth`,
    /// LightGBM's own settings for categories (`cat_smooth`, `cat_l2`, `max_cat_threshold`,
    /// `max_cat_to_onehot`, `min_data_per_group`: a text column is split as scikit-learn
    /// splits it), and LightGBM's bucket for 0 and
    /// its buckets of a feature with more than `max_bin` values (rusmlai's are quantiles of
    /// the rows).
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
    /// // 8 rows: leaves of 20 rows, the default, could never split.
    /// let mut model = LGBMRegressor::new().min_child_samples(1);
    /// model.fit(&ds, "price");
    /// assert_eq!(model.n_iter_, 100);
    /// // Buckets hold at least 3 rows, so not every pair of areas can be told apart.
    /// assert!(model.score(&ds, "price") > 0.95);
    ///
    /// // A bucket per value: every split is open.
    /// let mut fine = LGBMRegressor::new().min_child_samples(1).min_data_in_bin(1);
    /// fine.fit(&ds, "price");
    /// assert!(fine.score(&ds, "price") > 0.999);
    ///
    /// // The default leaves keep the mean of all rows: no split has 20 rows on each side.
    /// let mut flat = LGBMRegressor::new();
    /// flat.fit(&ds, "price");
    /// let first: f64 = flat.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 273.75).abs() < 1e-9);
    ///
    /// // Dropout: each round leaves out some earlier trees, LightGBM's own draws of them.
    /// let mut dart = fine.clone().boosting_type("dart").drop_rate(0.3);
    /// dart.fit(&ds, "price");
    /// let first: f64 = dart.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 126.80846835).abs() < 1e-6);
    ///
    /// // A random forest: the mean of trees that each grow on a draw of the rows.
    /// let mut forest = fine.clone().boosting_type("rf").subsample(0.7).subsample_freq(1);
    /// forest.fit(&ds, "price");
    /// let first: f64 = forest.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 151.70000000).abs() < 1e-6);
    ///
    /// // GOSS: grow on the rows with large gradients and a draw of the others.
    /// let mut goss = fine.clone().data_sample_strategy("goss").top_rate(0.4).other_rate(0.3);
    /// goss.fit(&ds, "price");
    /// let first: f64 = goss.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 150.05513669).abs() < 1e-6);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from lightgbm import LGBMRegressor
    /// ds = pd.DataFrame({
    ///     "area": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    ///     "rooms": [1, 2, 2, 3, 3, 3, 4, 4],
    ///     "price": [150.0, 180.0, 200.0, 260.0, 270.0, 310.0, 400.0, 420.0],
    /// })
    /// x, y = ds[["area", "rooms"]], ds["price"]
    /// model = LGBMRegressor(min_child_samples=1, verbose=-1).fit(x, y)
    /// assert model.n_estimators_ == 100
    /// assert model.score(x, y) > 0.95
    ///
    /// fine = LGBMRegressor(min_child_samples=1, min_data_in_bin=1, verbose=-1).fit(x, y)
    /// assert fine.score(x, y) > 0.999
    ///
    /// flat = LGBMRegressor(verbose=-1).fit(x, y)
    /// assert abs(flat.predict(x)[0] - 273.75) < 1e-9
    ///
    /// fine = dict(min_child_samples=1, min_data_in_bin=1, verbose=-1)
    /// dart = LGBMRegressor(boosting_type="dart", drop_rate=0.3, **fine).fit(x, y)
    /// assert abs(dart.predict(x)[0] - 126.80846835) < 1e-6
    /// forest = LGBMRegressor(boosting_type="rf", subsample=0.7, subsample_freq=1, n_jobs=1, **fine)
    /// assert abs(forest.fit(x, y).predict(x)[0] - 151.70000000) < 1e-6
    /// goss = LGBMRegressor(data_sample_strategy="goss", top_rate=0.4, other_rate=0.3, n_jobs=1, **fine)
    /// assert abs(goss.fit(x, y).predict(x)[0] - 150.05513669) < 1e-6
    /// ```
    pub struct LGBMRegressor(LgbmParams = LgbmParams::default());
}

lgbm_settings!(LGBMRegressor);

impl LGBMRegressor {
    /// 100 rounds of trees of 31 leaves on the squared error, with a learning rate of 0.1.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the trees lower, LightGBM's names: `"regression"` (the default),
    /// `"regression_l1"`, `"huber"`, `"fair"`, `"quantile"`, `"mape"`, `"poisson"`, `"gamma"`
    /// or `"tweedie"`, or an alias of one. The last three predict through a log link.
    #[track_caller]
    pub fn objective(mut self, objective: &str) -> Self {
        self.params.objective = Some(objective.into());
        self.checked()
    }

    /// The α of `"huber"` (where the loss turns from squared to absolute) and of
    /// `"quantile"` (the quantile it predicts). Default 0.9.
    #[track_caller]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.params.alpha = alpha;
        self.checked()
    }

    /// The `c` of `"fair"`, above 0. Default 1.
    #[track_caller]
    pub fn fair_c(mut self, fair_c: f64) -> Self {
        self.params.fair_c = fair_c;
        self.checked()
    }

    /// What `"poisson"` adds to the log of its hessian, so that a leaf moves less. Default
    /// 0.7.
    #[track_caller]
    pub fn poisson_max_delta_step(mut self, poisson_max_delta_step: f64) -> Self {
        self.params.poisson_max_delta_step = poisson_max_delta_step;
        self.checked()
    }

    /// The variance power ρ of `"tweedie"`, from 1 to 2. Default 1.5.
    #[track_caller]
    pub fn tweedie_variance_power(mut self, tweedie_variance_power: f64) -> Self {
        self.params.tweedie_variance_power = tweedie_variance_power;
        self.checked()
    }
}

boosted_model! {
    classifier
    /// Gradient boosting with LightGBM's names, defaults and split rules: `lightgbm.LGBMClassifier`.
    ///
    /// Two classes boost the log loss (`"binary"`): one tree per round, on the log-odds of the
    /// second class. More classes boost the softmax (`"multiclass"`): one tree per class and
    /// round, with LightGBM's hessian k / (k − 1) p (1 − p). The trees are [`LGBMRegressor`]'s.
    /// `class_weight` weighs each row by its class (scikit-learn's way, also in the start);
    /// `is_unbalance` and `scale_pos_weight` weigh the gradients of two classes only
    /// (LightGBM's way).
    ///
    /// LightGBM settings with no setter: those of [`LGBMRegressor`]. Not yet: the same, and
    /// `"multiclassova"`.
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
    /// // 16 rows: small leaves, and a bucket per value.
    /// let mut model = LGBMClassifier::new().min_child_samples(2).min_data_in_bin(1);
    /// model.fit(&ds, "passed");
    /// assert_eq!(model.classes_, ["0", "1"]);
    /// assert_eq!(model.score(&ds, "passed"), 1.0);
    /// assert!(model.predict_proba(&ds).to_list("1")[15] > 0.99);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from lightgbm import LGBMClassifier
    /// ds = pd.DataFrame({
    ///     "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    ///     "passed": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    /// })
    /// x, y = ds[["hours"]], ds["passed"]
    /// model = LGBMClassifier(min_child_samples=2, min_data_in_bin=1, verbose=-1).fit(x, y)
    /// assert model.classes_.tolist() == [0, 1]
    /// assert model.score(x, y) == 1.0
    /// assert model.predict_proba(x)[15, 1] > 0.99
    /// ```
    pub struct LGBMClassifier(LgbmParams = LgbmParams::default());
}

lgbm_settings!(LGBMClassifier);

impl LGBMClassifier {
    /// 100 rounds of trees of 31 leaves on the log loss, with a learning rate of 0.1.
    pub fn new() -> Self {
        Self::default()
    }

    /// `"binary"` (two classes) or `"multiclass"` (`"softmax"`). Default: by the classes.
    #[track_caller]
    pub fn objective(mut self, objective: &str) -> Self {
        self.params.objective = Some(objective.into());
        self.checked()
    }

    /// How much each class counts: `"balanced"`, or your own weights,
    /// `[("yes", 5.0), ("no", 1.0)]`. A class weight multiplies each row's weight, so the
    /// start moves too. Default: every class counts once.
    #[track_caller]
    pub fn class_weight(mut self, class_weight: impl Into<ClassWeight>) -> Self {
        self.params.class_weight = Some(class_weight.into());
        self.checked()
    }

    /// `true` makes the rarer of two classes count as much as the other in the gradients
    /// (not in the start); not with a `scale_pos_weight` other than 1, as in LightGBM. Default
    /// `false`.
    #[track_caller]
    pub fn is_unbalance(mut self, is_unbalance: bool) -> Self {
        self.params.is_unbalance = is_unbalance;
        self.checked()
    }

    /// How much more a row of the second class counts in the gradients, above 0. Default 1.
    #[track_caller]
    pub fn scale_pos_weight(mut self, scale_pos_weight: f64) -> Self {
        self.params.scale_pos_weight = scale_pos_weight;
        self.checked()
    }
}

boosted_model! {
    regressor
    /// Learning to rank with LightGBM's names, defaults and trees: `lightgbm.LGBMRanker`
    /// (its `"lambdarank"`).
    ///
    /// For rows whose order inside a query matters, not their numbers; [`XGBRanker`] says when to
    /// use one, what the table looks like and how a ranker is scored. [`new`](Self::new) takes the
    /// name of the query column, whose rows can be in any order. (LightGBM wants them query by
    /// query, and the sizes: `fit(X, y, group=[4, 4, 4])`.)
    ///
    /// Labels are whole numbers from 0 to 30 and count as 2^label − 1. With an eval set the loss
    /// is 1 − NDCG of the first 5 rows of each query, LightGBM's `eval_at=[5]`. (LightGBM's default
    /// watches the first 1, 2, 3, 4 and 5 rows and stops early when any of the five stalls, so it
    /// can stop sooner.) A query has at most 10,000 rows in LightGBM; rusmlai has no limit.
    ///
    /// LightGBM settings with no setter: those of [`LGBMRegressor`]. Not yet: `"rank_xendcg"`,
    /// `label_gain`, `bagging_by_query`, the position bias and row weights.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!(
    ///         "query" => ["cat", "cat", "cat", "cat", "dog", "dog", "dog", "dog", "fox", "fox", "fox", "fox"],
    ///         "words" => [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    ///         "fits" => [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    ///     )
    ///     .unwrap(),
    ///     "",
    /// );
    /// let mut model = LGBMRanker::new("query").n_estimators(20).min_child_samples(1);
    /// model.fit(&ds, "fits");
    /// assert_eq!(model.feature_names_in_, ["words"]);
    /// assert_eq!(model.score(&ds, "fits"), 1.0); // every query in the right order
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import numpy as np
    /// import pandas as pd
    /// from lightgbm import LGBMRanker
    /// from sklearn.metrics import ndcg_score
    /// words = [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1]
    /// ds = pd.DataFrame({"words": words, "fits": words})
    /// model = LGBMRanker(n_estimators=20, min_child_samples=1, min_data_in_bin=1, verbose=-1)
    /// model.fit(ds[["words"]], ds["fits"], group=[4, 4, 4])
    /// scores = model.predict(ds[["words"]])
    /// assert ndcg_score(ds["fits"].to_numpy().reshape(3, 4), scores.reshape(3, 4)) == 1.0
    /// ```
    ///
    /// [`XGBRanker`]: crate::models::XGBRanker
    pub struct LGBMRanker(LgbmParams = LgbmParams { objective: Some("lambdarank".into()), ..LgbmParams::default() });
}

lgbm_settings!(LGBMRanker);

impl LGBMRanker {
    /// 100 rounds of trees of 31 leaves on `"lambdarank"`. `qid` is the column that names each
    /// row's query.
    pub fn new(qid: &str) -> Self {
        let mut model: Self = Self::default();
        model.params.qid = qid.into();
        model
    }

    /// Only pairs that hold one of this many best-scored rows of a query count, 1 or more.
    /// Default 30. Fewer looks harder at the top of the list.
    #[track_caller]
    pub fn lambdarank_truncation_level(mut self, lambdarank_truncation_level: usize) -> Self {
        self.params.lambdarank_truncation_level = Some(lambdarank_truncation_level);
        self.checked()
    }

    /// Whether to divide each query's gradients by their size, and each pair's by the distance of
    /// its two scores. Default `true`.
    pub fn lambdarank_norm(mut self, lambdarank_norm: bool) -> Self {
        self.params.lambdarank_norm = Some(lambdarank_norm);
        self
    }

    /// How steeply the chance that a row beats another rises with the distance of their scores,
    /// above 0. Default 1.
    #[track_caller]
    pub fn sigmoid(mut self, sigmoid: f64) -> Self {
        self.params.sigmoid = Some(sigmoid);
        self.checked()
    }
}

/// `save_model` / `try_save_model` on a LightGBM-named model.
macro_rules! lgbm_export {
    ($model:ident, $qid:literal, $classes:expr, $columns:literal, $target:literal) => {
        impl $model {
            /// Writes the fitted model as LightGBM's own text model, which Python reads with
            /// `lightgbm.Booster(model_file=path)` and which predicts what this model
            /// predicts. (lightgbm: `model.booster_.save_model("model.txt")`) Splits on
            /// text columns go in too: there, give such a column as a pandas `category`. Panics
            /// with the error's message at your line.
            ///
            /// ```
            /// use rusmlai::prelude::*;
            #[doc = concat!("let ds = read_csv(\"tests/fixtures/data/students.csv\").select(&", $columns, ").dropna(&[]);")]
            #[doc = concat!("let mut model = ", stringify!($model), "::new(", $qid, ").n_estimators(5);")]
            #[doc = concat!("model.fit(&ds, \"", $target, "\");")]
            #[doc = concat!("let path = std::env::temp_dir().join(\"rusmlai-doc-", stringify!($model), ".txt\");")]
            /// model.save_model(&path);
            /// assert!(std::fs::read_to_string(&path).unwrap().contains("tree"));
            /// ```
            ///
            /// Edge case: a model that was never fitted has nothing to write:
            /// ```
            /// use rusmlai::prelude::*;
            #[doc = concat!("let model = ", stringify!($model), "::new(", $qid, ");")]
            /// let path = std::env::temp_dir().join("rusmlai-doc-unfitted");
            /// assert!(matches!(model.try_save_model(&path), Err(ModelError::NotFitted { .. })));
            /// ```
            ///
            /// Python:
            ///
            /// ```python
            /// import tempfile
            /// import pandas as pd
            /// from lightgbm import LGBMClassifier, LGBMRegressor
            /// ds = pd.read_csv("tests/fixtures/data/students.csv")[["age", "cgpa", "passed"]].dropna()
            /// for model, y in [(LGBMRegressor(n_estimators=5), "cgpa"), (LGBMClassifier(n_estimators=5), "passed")]:
            ///     x = ds.drop(columns=[y] if y == "passed" else [y, "passed"])
            ///     model.fit(x, ds[y].astype(int) if y == "passed" else ds[y])
            ///     path = tempfile.mkdtemp() + "/model.txt"
            ///     model.booster_.save_model(path)
            ///     assert "tree" in open(path).read()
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
                let classes: usize = $classes(self);
                let model = crate::models::export::LgbmModel {
                    trees: &self.estimators_,
                    baseline: &self.baseline,
                    names: &self.feature_names_in_,
                    categories: &self.categories,
                    objective: self.params.objective_line(classes),
                };
                crate::models::export::lightgbm_text(&model, path.as_ref())
            }
        }
    };
}

lgbm_export!(
    LGBMRegressor,
    "",
    |_: &LGBMRegressor| 0,
    r#"["age", "cgpa"]"#,
    "cgpa"
);
lgbm_export!(
    LGBMClassifier,
    "",
    |m: &LGBMClassifier| m.classes_.len(),
    r#"["age", "cgpa", "passed"]"#,
    "passed"
);
lgbm_export!(
    LGBMRanker,
    r#""batch""#,
    |_: &LGBMRanker| 0,
    r#"["age", "cgpa", "batch", "passed"]).astype(&[("passed", "int64")]"#,
    "passed"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        tree::tests::table_of,
        xgboost::tests::{Want, assert_like, data, features, with_targets},
    };

    fn predictions(
        model: &impl Classifier,
        x: &Dataset,
        classes: &[String],
        two: bool,
    ) -> Vec<f64> {
        let proba: Dataset = model.predict_proba(x);
        if two {
            return proba.to_list("1");
        }
        // Row after row, class after class, as numpy's ravel.
        let columns: Vec<Vec<f64>> = classes.iter().map(|c| proba.to_list(c)).collect();
        (0..x.height())
            .flat_map(|r| columns.iter().map(move |c| c[r]))
            .collect()
    }

    /// Against LightGBM's, from `analysis/2026-11-17/gbm-params/lgbm-parity.py`.
    #[test]
    fn regressors_match_lightgbm() {
        let ds: Dataset = data();
        let cases: [(&str, LGBMRegressor, &str, Want); 11] = [
            (
                "default",
                LGBMRegressor::new(),
                "y",
                (
                    77,
                    16.235000004874657,
                    [
                        11.082056886561618,
                        12.463979637225467,
                        17.402013980204003,
                        10.429170009422187,
                    ],
                ),
            ),
            (
                "small leaves",
                LGBMRegressor::new()
                    .num_leaves(8)
                    .min_child_samples(5)
                    .max_depth(3),
                "y",
                (
                    40,
                    16.235000008448722,
                    [
                        11.233792077158602,
                        12.992496725138174,
                        16.636637802844316,
                        10.797206064469615,
                    ],
                ),
            ),
            (
                "l1",
                LGBMRegressor::new().objective("regression_l1"),
                "y",
                (
                    51,
                    16.249441906640627,
                    [12.739838749999999, 12.78504625, 18.58999546875, 11.90617125],
                ),
            ),
            (
                "huber",
                LGBMRegressor::new().objective("huber").alpha(2.0),
                "y",
                (
                    63,
                    16.23873890288477,
                    [
                        15.239916192745342,
                        15.318782556254346,
                        17.113514344651875,
                        15.235000000000003,
                    ],
                ),
            ),
            (
                "fair",
                LGBMRegressor::new().objective("fair").fair_c(2.0),
                "y",
                (
                    73,
                    16.179329513022005,
                    [
                        5.272310589701548,
                        11.16379409085482,
                        18.84893969510715,
                        1.1138364729777224,
                    ],
                ),
            ),
            (
                "mape",
                LGBMRegressor::new().objective("mape"),
                "pos",
                (
                    83,
                    18.2905862125,
                    [
                        10.8239925,
                        14.0545925,
                        19.958077499999998,
                        15.115369999999999,
                    ],
                ),
            ),
            (
                "poisson",
                LGBMRegressor::new().objective("poisson"),
                "pos",
                (
                    78,
                    22.248550048740103,
                    [
                        19.406361985348532,
                        20.129796751346433,
                        22.859059236454026,
                        19.031758044342634,
                    ],
                ),
            ),
            (
                "gamma",
                LGBMRegressor::new().objective("gamma"),
                "pos",
                (
                    70,
                    21.337879902895256,
                    [
                        13.037060833249486,
                        16.154800639651025,
                        23.722415657662747,
                        14.452749760052845,
                    ],
                ),
            ),
            (
                "tweedie",
                LGBMRegressor::new().objective("tweedie"),
                "pos",
                (
                    75,
                    21.84044503789031,
                    [
                        14.93904846434766,
                        17.83930309887154,
                        23.230877228706174,
                        15.593253030930143,
                    ],
                ),
            ),
            (
                "penalties",
                LGBMRegressor::new()
                    .reg_alpha(5.0)
                    .reg_lambda(3.0)
                    .min_split_gain(2.0)
                    .max_delta_step(1.0),
                "y",
                (
                    12,
                    16.237484628216617,
                    [
                        15.734999999999998,
                        15.734999999999998,
                        16.735000000000007,
                        15.734999999999998,
                    ],
                ),
            ),
            (
                "no average",
                LGBMRegressor::new().boost_from_average(false),
                "y",
                (
                    77,
                    6.648394852051512,
                    [
                        1.4954517100383735,
                        2.877374495978809,
                        7.8154088683149,
                        0.8425648518723737,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        for (name, model, target, want) in cases {
            let mut model: LGBMRegressor = model.n_estimators(5);
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            let leaves: usize = model.estimators_.iter().map(Tree::n_leaves).sum();
            let preds: Vec<f64> = model
                .predict(&x)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            if let Err(e) =
                std::panic::catch_unwind(|| assert_like(name, leaves, &preds, want, 1e-6))
            {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// LightGBM splits a node whose rows all have one gradient on rounding noise (the gains
    /// of its splits are its own gain to the last bit), which rusmlai does not copy. With the
    /// quantile loss each leaf then takes the quantile of fewer rows; the trees agree
    /// elsewhere, and the predictions still sit at the quantile.
    #[test]
    fn quantile_fits_its_quantile() {
        let ds: Dataset = data();
        let x: Dataset = features(&ds, "y");
        let y: Vec<f64> = ds.to_list("y");
        let mut model: LGBMRegressor = LGBMRegressor::new().objective("quantile").alpha(0.8);
        model.fit(&x, "y");
        let preds: Vec<f64> = model
            .predict(&x)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let below: f64 =
            y.iter().zip(&preds).filter(|(y, p)| y <= p).count() as f64 / y.len() as f64;
        assert!(
            (below - 0.8).abs() < 0.05,
            "{below} of the rows at or below"
        );
    }

    #[test]
    fn classifiers_match_lightgbm() {
        let ds: Dataset = data();
        let cases: [(&str, LGBMClassifier, &str, Want); 4] = [
            (
                "binary",
                LGBMClassifier::new(),
                "hit",
                (
                    75,
                    0.3988519517141624,
                    [
                        0.2381889760995229,
                        0.31926594239401257,
                        0.48038012283559683,
                        0.2381889760995229,
                    ],
                ),
            ),
            (
                "unbalance",
                LGBMClassifier::new().is_unbalance(true),
                "hit",
                (
                    76,
                    0.4204280005485059,
                    [
                        0.241743110324076,
                        0.36366733473332274,
                        0.5167289783430324,
                        0.241743110324076,
                    ],
                ),
            ),
            (
                "scale_pos_weight",
                LGBMClassifier::new().scale_pos_weight(3.0),
                "hit",
                (
                    74,
                    0.455163044734898,
                    [
                        0.29397853681459113,
                        0.4574719690391561,
                        0.5995727655757972,
                        0.25081308297521765,
                    ],
                ),
            ),
            // LightGBM splits two nodes whose rows all have one gradient, on rounding noise:
            // their leaves get the same value, so only the count differs.
            (
                "classes",
                LGBMClassifier::new(),
                "class",
                (
                    0,
                    0.3333333333333333,
                    [
                        0.4673657606990974,
                        0.24980303879167495,
                        0.28283120050922766,
                        0.39989562022977854,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        for (name, model, target, want) in cases {
            let mut model: LGBMClassifier = model.n_estimators(5);
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            let leaves: usize = model.estimators_.iter().map(Tree::n_leaves).sum();
            let preds: Vec<f64> = predictions(&model, &x, &model.classes_, target == "hit");
            if let Err(e) =
                std::panic::catch_unwind(|| assert_like(name, leaves, &preds, want, 1e-6))
            {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Dropout and GOSS: the same rounds left out and the same rows drawn as LightGBM, so the
    /// same models.
    #[test]
    fn dropout_and_goss_match_lightgbm() {
        let ds: Dataset = data();
        let r = |rounds: usize| LGBMRegressor::new().n_estimators(rounds);
        let c = |rounds: usize| LGBMClassifier::new().n_estimators(rounds);
        let regressors: [(&str, LGBMRegressor, &str, Want); 7] = [
            (
                "dart",
                r(20).boosting_type("dart").drop_rate(0.3),
                "y",
                (
                    302,
                    16.235000001002476,
                    [
                        5.651702098296269,
                        8.82045134073052,
                        19.872327469908925,
                        6.108678742343913,
                    ],
                ),
            ),
            // Six rounds: in the seventh two splits gain 833/54 both, and rounding picks.
            (
                "dart l1",
                r(6).boosting_type("dart")
                    .skip_drop(0.0)
                    .max_drop(3)
                    .objective("regression_l1")
                    .random_state(7),
                "y",
                (
                    63,
                    16.24387964658203,
                    [13.2917653125, 14.428655, 17.836998359375, 13.2917653125],
                ),
            ),
            (
                "dart uniform",
                r(20)
                    .boosting_type("dart")
                    .drop_rate(0.3)
                    .uniform_drop(true)
                    .boost_from_average(false)
                    .random_state(0),
                "y",
                (
                    299,
                    8.458582083619454,
                    [
                        1.568849827639284,
                        3.4910927480165372,
                        10.712868848257688,
                        1.2367651235352137,
                    ],
                ),
            ),
            (
                "dart as xgboost",
                r(20)
                    .boosting_type("dart")
                    .drop_rate(0.3)
                    .xgboost_dart_mode(true),
                "y",
                (
                    310,
                    16.235000000687815,
                    [
                        5.049421189924571,
                        8.433764703095637,
                        20.16261084306324,
                        4.381681014116313,
                    ],
                ),
            ),
            (
                "goss",
                r(12).data_sample_strategy("goss").learning_rate(0.5),
                "y",
                (
                    77,
                    16.230996681466305,
                    [
                        3.5070105723491967,
                        6.364237576077209,
                        20.728859708682773,
                        2.299882115024019,
                    ],
                ),
            ),
            (
                "goss gamma",
                r(12)
                    .boosting_type("goss")
                    .top_rate(0.3)
                    .other_rate(0.3)
                    .learning_rate(0.5)
                    .objective("gamma")
                    .random_state(42),
                "pos",
                (
                    116,
                    22.220555426045152,
                    [
                        7.071844607700141,
                        12.270138264474975,
                        28.315652164844288,
                        10.056869180596788,
                    ],
                ),
            ),
            (
                "dart goss",
                r(12)
                    .boosting_type("dart")
                    .data_sample_strategy("goss")
                    .learning_rate(0.5)
                    .drop_rate(0.5),
                "y",
                (
                    73,
                    14.919929425402565,
                    [
                        3.0185105170003643,
                        6.24160580153025,
                        19.321239691943045,
                        2.9099747778414846,
                    ],
                ),
            ),
        ];
        let classifiers: [(&str, LGBMClassifier, &str, Want); 4] = [
            (
                "dart binary",
                c(20).boosting_type("dart").drop_rate(0.3),
                "hit",
                (
                    302,
                    0.3976854010671027,
                    [
                        0.13579355143950272,
                        0.2654495422717624,
                        0.47891610451550864,
                        0.09797743963052465,
                    ],
                ),
            ),
            // The leaf count of three classes is not compared: see `classifiers_match_lightgbm`.
            (
                "dart classes",
                c(8).boosting_type("dart").drop_rate(0.5).skip_drop(0.2),
                "class",
                (
                    0,
                    0.3333333333333333,
                    [
                        0.4464738841366729,
                        0.25808457032952087,
                        0.2954415455338061,
                        0.3617701262189416,
                    ],
                ),
            ),
            (
                "goss binary",
                c(12).data_sample_strategy("goss").learning_rate(0.5),
                "hit",
                (
                    78,
                    0.40611810768113527,
                    [
                        0.08751499828489336,
                        0.052332250102074186,
                        0.535401134723003,
                        0.017232727264110233,
                    ],
                ),
            ),
            (
                "goss classes",
                c(8).data_sample_strategy("goss")
                    .learning_rate(0.5)
                    .random_state(3),
                "class",
                (
                    0,
                    0.3333333333333333,
                    [
                        0.850372772496896,
                        0.06402742543163568,
                        0.08559980207146833,
                        0.9195163096353836,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        let mut like = |name: &str, trees: &[Tree], preds: Vec<f64>, want: Want| {
            let leaves: usize = trees.iter().map(Tree::n_leaves).sum();
            if let Err(e) =
                std::panic::catch_unwind(|| assert_like(name, leaves, &preds, want, 1e-6))
            {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        };
        for (name, mut model, target, want) in regressors {
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            like(
                name,
                &model.estimators_,
                model
                    .predict(&x)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
                want,
            );
        }
        for (name, mut model, target, want) in classifiers {
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            like(
                name,
                &model.estimators_,
                predictions(&model, &x, &model.classes_, target == "hit"),
                want,
            );
        }
        // 3,000 rows: GOSS has a generator per 1,024 rows, and 400 rows only use the first.
        let big: Dataset = with_targets(&table_of(3000));
        let mut model = r(12).data_sample_strategy("goss").learning_rate(0.5);
        let x: Dataset = features(&big, "y");
        model.fit(&x, "y");
        let want: Want = (
            372,
            16.255234252425918,
            [
                2.0988598455470147,
                6.815551728364967,
                20.900049254195228,
                2.626075688244811,
            ],
        );
        like(
            "goss, 3,000 rows",
            &model.estimators_,
            model
                .predict(&x)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect(),
            want,
        );
        let mut model = c(12)
            .data_sample_strategy("goss")
            .learning_rate(0.5)
            .random_state(5);
        let x: Dataset = features(&big, "hit");
        model.fit(&x, "hit");
        let want: Want = (
            372,
            0.3887928682069842,
            [
                0.007951816102940901,
                0.011110918714977118,
                0.024758382204190757,
                0.0020226110933361215,
            ],
        );
        like(
            "goss binary, 3,000 rows",
            &model.estimators_,
            predictions(&model, &x, &model.classes_, true),
            want,
        );
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// `boosting_type("rf")`: LightGBM's own bags, every tree on the gradients of the start and
    /// the mean of the trees (`analysis/2026-12-22/new-features/rf_parity.py`).
    #[test]
    fn the_forest_matches_lightgbm() {
        let (ds, big): (Dataset, Dataset) = (data(), with_targets(&table_of(3000)));
        let r = |rounds: usize, share: f64| {
            LGBMRegressor::new()
                .n_estimators(rounds)
                .subsample(share)
                .subsample_freq(1)
                .boosting_type("rf")
        };
        let c = |rounds: usize, share: f64| {
            LGBMClassifier::new()
                .n_estimators(rounds)
                .subsample(share)
                .subsample_freq(1)
                .boosting_type("rf")
        };
        let regressors: [(&str, LGBMRegressor, &Dataset, &str, Want); 8] = [
            // The columns alone may differ: 0.99 of 3 is all 3 in both libraries, so one tree 4 times.
            (
                "rf columns",
                LGBMRegressor::new()
                    .n_estimators(4)
                    .colsample_bytree(0.99)
                    .boosting_type("rf"),
                &ds,
                "y",
                (
                    64,
                    16.235000063877088,
                    [
                        6.119565374125605,
                        7.287500128746032,
                        18.383333339827757,
                        1.7666667715708417,
                    ],
                ),
            ),
            (
                "rf",
                r(10, 0.7),
                &ds,
                "y",
                (
                    97,
                    16.252608612055816,
                    [
                        2.229649359317296,
                        8.717835540460849,
                        18.0212739781636,
                        2.93628861534359,
                    ],
                ),
            ),
            (
                "rf every third",
                r(10, 0.4).subsample_freq(3).random_state(7),
                &ds,
                "y",
                (
                    58,
                    16.086965668478115,
                    [
                        4.010009537962145,
                        10.48101236639307,
                        20.141175787091875,
                        4.010009537962145,
                    ],
                ),
            ),
            (
                "rf l1",
                r(10, 0.7).objective("regression_l1"),
                &ds,
                "y",
                (77, 16.281218749999997, [7.0125, 11.3875, 22.425, 6.225]),
            ),
            (
                "rf gamma",
                r(10, 0.7).objective("gamma").reg_lambda(1.0),
                &ds,
                "pos",
                (
                    104,
                    20.842163744703058,
                    [
                        5.478640715298275,
                        12.319158144878218,
                        25.671063984136435,
                        6.6394069689728035,
                    ],
                ),
            ),
            (
                "rf from 0",
                r(10, 0.7).boost_from_average(false),
                &ds,
                "y",
                (
                    97,
                    16.252608547025833,
                    [
                        2.229649235974198,
                        8.717835451753327,
                        18.021273944876885,
                        2.9362884839177945,
                    ],
                ),
            ),
            (
                "rf goss",
                LGBMRegressor::new()
                    .n_estimators(12)
                    .data_sample_strategy("goss")
                    .boosting_type("rf")
                    .learning_rate(0.5),
                &ds,
                "y",
                (
                    81,
                    15.876336292211835,
                    [
                        6.465573191429726,
                        10.070327792189905,
                        19.956808541962705,
                        5.936309233325086,
                    ],
                ),
            ),
            (
                "rf 3,000 rows",
                r(10, 0.6),
                &big,
                "y",
                (
                    310,
                    16.242987565591193,
                    [
                        4.59191860589616,
                        7.168435983278295,
                        19.686279883896468,
                        1.5740374742210541,
                    ],
                ),
            ),
        ];
        let classifiers: [(&str, LGBMClassifier, &str, Want); 2] = [
            // The leaves are not compared: LightGBM splits nodes of one gradient on rounding noise.
            // Three rounds: in the fourth two splits gain the same, and rounding picks.
            (
                "rf binary",
                c(3, 0.7),
                "hit",
                (
                    0,
                    0.4211230503182209,
                    [
                        0.11822300388091937,
                        0.45875920898887407,
                        0.33919603061783676,
                        0.11148674560734691,
                    ],
                ),
            ),
            (
                "rf classes",
                c(8, 0.7).random_state(3),
                "class",
                (
                    0,
                    0.3333333333333333,
                    [
                        0.7844313745538113,
                        0.09561029474312245,
                        0.1199583307030663,
                        0.449615040570403,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        let mut like = |name: &str, trees: &[Tree], preds: Vec<f64>, want: Want| {
            let leaves: usize = trees.iter().map(Tree::n_leaves).sum();
            if let Err(e) =
                std::panic::catch_unwind(|| assert_like(name, leaves, &preds, want, 1e-6))
            {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        };
        for (name, mut model, ds, target, want) in regressors {
            let x: Dataset = features(ds, target);
            model.fit(&x, target);
            like(
                name,
                &model.estimators_,
                model
                    .predict(&x)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
                want,
            );
        }
        for (name, mut model, target, want) in classifiers {
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            like(
                name,
                &model.estimators_,
                predictions(&model, &x, &model.classes_, target == "hit"),
                want,
            );
        }
        // Early stopping reads the mean of the trees so far, and the best round's mean is kept.
        let x: Dataset = features(&ds, "y");
        let mut model: LGBMRegressor = r(60, 0.3).random_state(1).early_stopping_rounds(4);
        model.fit_eval_set(&x.iloc(0..300), "y", &x.iloc(300..400));
        assert_eq!(model.n_iter_, 4);
        for (score, want) in model.validation_score_[1..].iter().zip([
            32.76844677634467,
            20.18182293634603,
            18.863467767735816,
            17.685930391980804,
            18.537080894452203,
        ]) {
            assert!((2.0 * score.abs() - want).abs() < 1e-5, "{score} {want}");
        }
        like(
            "rf early",
            &model.estimators_,
            model
                .predict(&x)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect(),
            (
                14,
                16.010207256591166,
                [
                    7.059660458627018,
                    9.875731910614556,
                    20.017162608014683,
                    7.059660458627018,
                ],
            ),
        );
        // Three classes (rf_early_parity.py): the mean is taken per class.
        let x: Dataset = features(&ds, "class");
        let mut model: LGBMClassifier = c(60, 0.7).random_state(3).early_stopping_rounds(3);
        model.fit_eval_set(&x.iloc(0..300), "class", &x.iloc(300..400));
        assert_eq!(model.n_iter_, 3);
        for (score, want) in model.validation_score_[1..].iter().zip([
            0.7903504403350067,
            0.7004464295893239,
            0.6980323990905895,
            0.7029017366467201,
            0.7167365082308175,
            0.7179960125313767,
        ]) {
            assert!((score.abs() - want).abs() < 1e-6, "{score} {want}");
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// A bag too small to split, or with no row at all, is a round like any other: its tree is
    /// one leaf with the value of its rows (LightGBM counts it as 0), or the start of the scores.
    #[test]
    fn a_forest_goes_on_after_a_tree_with_no_split() {
        let x: Dataset = features(&data(), "y");
        for (rows, share) in [(45, 0.9), (5, 0.05)] {
            let some: Dataset = x.iloc(0..rows);
            let y: Vec<f64> = some.to_list("y");
            let mut model = LGBMRegressor::new()
                .n_estimators(40)
                .subsample(share)
                .subsample_freq(1)
                .boosting_type("rf");
            model.fit(&some, "y");
            assert_eq!((model.n_iter_, model.estimators_.len()), (40, 40));
            let leaves: Vec<usize> = model.estimators_.iter().map(Tree::n_leaves).collect();
            assert!(leaves.contains(&1), "{rows} rows: {leaves:?}");
            assert_eq!(
                leaves.iter().any(|n| *n > 1),
                rows == 45,
                "{rows} rows: {leaves:?}"
            );
            let preds: Vec<f64> = model
                .predict(&some)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            let (low, high) = y
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), y| {
                    (l.min(*y), h.max(*y))
                });
            assert!(
                preds.iter().all(|p| (low..=high).contains(p)),
                "{rows} rows: {preds:?}"
            );
            if rows == 5 {
                assert!(preds.iter().all(|p| *p == preds[0]), "{preds:?}");
            }
            let path = std::env::temp_dir().join(format!(
                "rusmlai-forest-{}-{rows}.model",
                std::process::id()
            ));
            model.save(&path);
            let same: Vec<f64> = LGBMRegressor::load(&path)
                .predict(&some)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            std::fs::remove_file(&path).unwrap();
            assert_eq!(same, preds);
        }
    }

    #[test]
    fn dropout_and_goss_refuse_what_lightgbm_refuses() {
        let ds: Dataset = features(&data(), "y");
        let error = |mut model: LGBMRegressor| model.try_fit(&ds, "y").unwrap_err().to_string();
        let bad = |params: serde_json::Value| {
            let mut all: serde_json::Value = LGBMRegressor::new().params();
            params
                .as_object()
                .unwrap()
                .iter()
                .for_each(|(k, v)| all[k] = v.clone());
            let mut model = LGBMRegressor::new();
            match model.try_set_params(all) {
                Err(e) => e.to_string(),
                Ok(()) => error(model),
            }
        };
        assert!(bad(serde_json::json!({"boosting_type": "rf"})).contains("trees that differ"));
        assert!(bad(serde_json::json!({"boosting_type": "plain"})).contains("boosting_type"));
        assert!(
            bad(serde_json::json!({"boosting_type": "dart", "early_stopping_rounds": 5}))
                .contains("later rounds change the earlier trees")
        );
        assert!(bad(serde_json::json!({"data_sample_strategy": "goss", "subsample": 0.5, "subsample_freq": 1})).contains("draws the rows itself"));
        assert!(bad(serde_json::json!({"data_sample_strategy": "goss", "top_rate": 0.7, "other_rate": 0.4})).contains("add up to 1"));
        assert!(bad(serde_json::json!({"drop_rate": 1.5})).contains("0.0 to 1.0"));
        // Off, they leave the settings of an older run as they were.
        assert!(LGBMRegressor::new().params().get("boosting_type").is_none());
    }

    /// Above 255 buckets the codes are two bytes (`hist::Codes::Wide`): on data with fewer
    /// distinct values the buckets are the same, and so is every tree.
    #[test]
    fn two_byte_codes_grow_the_same_trees() {
        let ds: Dataset = features(&data(), "y");
        let predict = |max_bin: usize| -> Vec<f64> {
            let mut model: LGBMRegressor = LGBMRegressor::new().n_estimators(20).max_bin(max_bin);
            model.fit(&ds, "y");
            model
                .predict(&ds)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect()
        };
        assert_eq!(predict(255), predict(1000));
    }
}
