//! [`XGBRegressor`] and [`XGBClassifier`]: gradient boosting with XGBoost's names, defaults
//! and split rules, on rusmlai's histogram tree engine (`models/hist.rs`).
//!
//! The engine is the one of [`HistGradientBoostingRegressor`](crate::models::HistGradientBoostingRegressor);
//! these types only map XGBoost's settings onto it (`Library`), so code ported from
//! `xgboost.XGBRegressor` keeps its settings and gets XGBoost's trees: depth-wise trees of
//! depth 6, a learning rate of 0.3, `reg_lambda` 1 and `min_child_weight` 1. A row goes left
//! when its value is below the split's value, as in XGBoost, and a node without missing
//! values sends them right.

use std::io::{self, Write};

use polars::prelude::{DataType, NamedFrom, Series};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::{above_zero, at_least_zero, dropout::Dart, rank::RankRule, share};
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
        tree::{Tree, labels_and_shares, pick_classes, share_columns},
    },
};

/// XGBoost's settings, with its names and defaults (xgboost 3.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)] // a misspelled setting is an error, never ignored
pub(crate) struct XgbParams {
    objective: String,
    n_estimators: usize,
    /// 0 is no limit.
    max_depth: usize,
    /// 0 is no limit.
    max_leaves: usize,
    grow_policy: String,
    learning_rate: f64,
    min_child_weight: f64,
    gamma: f64,
    reg_alpha: f64,
    reg_lambda: f64,
    /// `None` is XGBoost's unset: 0 for the trees, and 0.7 in `count:poisson`'s hessian.
    max_delta_step: Option<f64>,
    subsample: f64,
    colsample_bytree: f64,
    colsample_bylevel: f64,
    colsample_bynode: f64,
    /// `None`: XGBoost's estimate, the constant with the lowest loss.
    base_score: Option<f64>,
    scale_pos_weight: f64,
    random_state: u64,
    max_bin: usize,
    huber_slope: f64,
    quantile_alpha: f64,
    tweedie_variance_power: f64,
    /// `None`: no early stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    early_stopping_rounds: Option<usize>,
    /// Written only when set, as the two below.
    #[serde(default, skip_serializing_if = "Signs::is_empty")]
    monotone_constraints: Signs,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    interaction_constraints: Option<Interactions>,
    /// Dropout, written only when set. `None` is XGBoost's 0, `"uniform"` and `"tree"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rate_drop: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skip_drop: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    one_drop: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sample_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    normalize_type: Option<String>,
    /// A ranker's query column, and its settings.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    qid: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lambdarank_num_pair_per_sample: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lambdarank_normalization: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lambdarank_score_normalization: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ndcg_exp_gain: Option<bool>,
}

impl XgbParams {
    fn new(objective: &str) -> Self {
        Self {
            objective: objective.into(),
            n_estimators: 100,
            max_depth: 6,
            max_leaves: 0,
            grow_policy: "depthwise".into(),
            learning_rate: 0.3,
            min_child_weight: 1.0,
            gamma: 0.0,
            reg_alpha: 0.0,
            reg_lambda: 1.0,
            max_delta_step: None,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bylevel: 1.0,
            colsample_bynode: 1.0,
            base_score: None,
            scale_pos_weight: 1.0,
            random_state: 0,
            max_bin: 256,
            huber_slope: 1.0,
            quantile_alpha: 0.5,
            tweedie_variance_power: 1.5,
            early_stopping_rounds: None,
            monotone_constraints: Signs::new(),
            interaction_constraints: None,
            rate_drop: None,
            skip_drop: None,
            one_drop: false,
            sample_type: None,
            normalize_type: None,
            qid: String::new(),
            lambdarank_num_pair_per_sample: None,
            lambdarank_normalization: None,
            lambdarank_score_normalization: None,
            ndcg_exp_gain: None,
        }
    }

    /// `base_score` as a score: through the objective's link.
    fn base_margin(&self) -> Option<f64> {
        let score: f64 = self.base_score?;
        Some(match self.objective.as_str() {
            // XGBoost clamps it into [1e-6, 1 - 1e-6] (`kRtEps`), so 0 and 1 stay finite.
            "binary:logistic" => {
                let p: f64 = score.clamp(1e-6, 1.0 - 1e-6);
                (p / (1.0 - p)).ln()
            }
            "count:poisson" | "reg:gamma" | "reg:tweedie" => score.ln(),
            _ => score,
        })
    }
}

impl Library for XgbParams {
    fn check(&self, classifier: bool) -> Result<(), ModelError> {
        let objective: &str = self.objective.as_str();
        match classifier {
            true => rule(
                CLASSIFICATION_OBJECTIVES.contains(&objective),
                "objective",
                objective,
                CLASSIFICATION,
            )?,
            false if objective.starts_with("rank:") || !self.qid.is_empty() => {
                rule(
                    matches!(objective, "rank:ndcg" | "rank:pairwise"),
                    "objective",
                    objective,
                    "\"rank:ndcg\" or \"rank:pairwise\" for a ranker",
                )?;
                rule(
                    !self.qid.is_empty(),
                    "qid",
                    "\"\"",
                    "the column that names each row's query: XGBRanker::new(\"query\")",
                )?;
                let pairs: usize = self.lambdarank_num_pair_per_sample.unwrap_or(32);
                rule(
                    pairs > 0,
                    "lambdarank_num_pair_per_sample",
                    pairs,
                    "1 or more",
                )?;
            }
            false => rule(
                REGRESSION_OBJECTIVES.contains(&objective),
                "objective",
                objective,
                REGRESSION,
            )?,
        }
        let rounds: usize = self.early_stopping_rounds.unwrap_or(1);
        rule(rounds > 0, "early_stopping_rounds", rounds, "1 or more")?;
        rule(
            self.n_estimators > 0,
            "n_estimators",
            self.n_estimators,
            "1 or more",
        )?;
        rule(
            self.max_leaves != 1,
            "max_leaves",
            self.max_leaves,
            "2 or more, or 0 for no limit",
        )?;
        let ok: bool = matches!(self.grow_policy.as_str(), "depthwise" | "lossguide");
        rule(
            ok,
            "grow_policy",
            &self.grow_policy,
            "\"depthwise\" or \"lossguide\"",
        )?;
        above_zero("learning_rate", self.learning_rate)?;
        at_least_zero("min_child_weight", self.min_child_weight)?;
        at_least_zero("gamma", self.gamma)?;
        at_least_zero("reg_alpha", self.reg_alpha)?;
        at_least_zero("reg_lambda", self.reg_lambda)?;
        at_least_zero("max_delta_step", self.max_delta_step.unwrap_or(0.0))?;
        share("subsample", self.subsample)?;
        share("colsample_bytree", self.colsample_bytree)?;
        share("colsample_bylevel", self.colsample_bylevel)?;
        share("colsample_bynode", self.colsample_bynode)?;
        let base: f64 = self.base_score.unwrap_or(0.0);
        rule(base.is_finite(), "base_score", base, "a finite number")?;
        let float32: bool =
            (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&self.scale_pos_weight);
        rule(
            float32,
            "scale_pos_weight",
            self.scale_pos_weight,
            "a number from 1.2e-38 to 3.4e38 (float32's), as XGBoost reads it",
        )?;
        rule(
            (2..=65_536).contains(&self.max_bin),
            "max_bin",
            self.max_bin,
            "2 to 65,536",
        )?;
        // XGBoost parses its float settings as float32 and refuses one past its normal range
        // ("Out of range value for huber_slope"): a slope of 1e-200 made every hessian 0.
        let slope: f64 = self.huber_slope;
        rule(
            (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&slope),
            "huber_slope",
            slope,
            "a number from 1.2e-38 to 3.4e38 (float32's), as XGBoost reads it",
        )?;
        let alpha: f64 = self.quantile_alpha;
        rule(
            alpha > 0.0 && alpha < 1.0,
            "quantile_alpha",
            alpha,
            "a number above 0 and below 1",
        )?;
        let power: f64 = self.tweedie_variance_power;
        rule(
            (1.0..2.0).contains(&power),
            "tweedie_variance_power",
            power,
            "1.0 up to below 2.0",
        )?;
        for (name, value) in [("rate_drop", self.rate_drop), ("skip_drop", self.skip_drop)] {
            crate::models::unit(name, value.unwrap_or(0.0))?;
        }
        let sample: &str = self.sample_type.as_deref().unwrap_or("uniform");
        rule(
            matches!(sample, "uniform" | "weighted"),
            "sample_type",
            sample,
            "\"uniform\" or \"weighted\"",
        )?;
        let normalize: &str = self.normalize_type.as_deref().unwrap_or("tree");
        rule(
            matches!(normalize, "tree" | "forest"),
            "normalize_type",
            normalize,
            "\"tree\" or \"forest\"",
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
        let leaves: Option<usize> = (self.max_leaves > 0).then_some(self.max_leaves);
        Plan {
            rounds: self.n_estimators,
            step: Step {
                l1: self.reg_alpha,
                // XGBoost keeps a split whose gain is above 1e-6 (`kRtEps`) and at least `gamma`.
                min_gain: self.gamma.max(1e-6),
                min_hessian: self.min_child_weight,
                max_delta: self.max_delta_step.unwrap_or(0.0),
                ..Step::new(self.reg_lambda, self.learning_rate)
            },
            max_depth: (self.max_depth > 0).then_some(self.max_depth),
            // "depthwise" with a leaf limit splits the shallowest leaf first, as XGBoost does.
            max_leaf_nodes: leaves,
            depth_wise: self.grow_policy == "depthwise",
            min_samples_leaf: 1,
            max_features: 1.0,
            by_tree: self.colsample_bytree,
            by_level: self.colsample_bylevel,
            by_node: self.colsample_bynode,
            subsample: self.subsample,
            subsample_freq: 1,
            rules: Rules::Xgboost,
            seed: self.random_state,
            early_stopping: self.early_stopping_rounds.is_some(),
            validation_fraction: 0.1,
            n_iter_no_change: self.early_stopping_rounds.unwrap_or(10),
            tol: 0.0,
            keep_best: true,
            base_score: self.base_margin(),
            symmetric: None,
            dart: (self.one_drop || self.rate_drop.unwrap_or(0.0) > 0.0).then(|| Dart::Xgboost {
                rate: self.rate_drop.unwrap_or(0.0) as f32,
                skip: self.skip_drop.unwrap_or(0.0) as f32,
                one: self.one_drop,
                weighted: self.sample_type.as_deref() == Some("weighted"),
                forest: self.normalize_type.as_deref() == Some("forest"),
                seed: self.random_state,
            }),
            goss: None,
            forest: false,
            bagging: None,
            constraints: std::sync::Arc::default(),
        }
    }

    /// The library reads every feature as float32.
    fn float32(&self) -> bool {
        true
    }

    fn rounds_setting(&self) -> Option<&'static str> {
        Some("n_estimators")
    }

    fn max_bins(&self) -> usize {
        // XGBoost's `max_bin` value bins, missing values aside (max_bin 2: one split point);
        // two-byte codes hold 65,535 and the missing code.
        self.max_bin.min(65_535)
    }

    fn categorical(&self, dataset: &Dataset, target: &str) -> Result<Vec<String>, ModelError> {
        categorical_columns(dataset, target, None)
    }

    fn ranks(&self) -> Option<(&str, RankRule)> {
        let top: usize = self.lambdarank_num_pair_per_sample.unwrap_or(32);
        let rule: RankRule = RankRule {
            xgboost: true,
            top,
            exp_gain: self.ndcg_exp_gain.unwrap_or(true),
            pairwise: self.objective == "rank:pairwise",
            norm: self.lambdarank_normalization.unwrap_or(true),
            by_distance: self.lambdarank_score_normalization.unwrap_or(true),
            sigmoid: 1.0,
            eval_at: top,
        };
        self.objective
            .starts_with("rank:")
            .then_some((self.qid.as_str(), rule))
    }

    fn regression<'a>(&self, y: &'a [f64]) -> Result<Loss<'a>, ModelError> {
        let refuse = |expected: &'static str| ModelError::InvalidSetting {
            setting: "objective",
            value: self.objective.clone(),
            expected,
        };
        // XGBoost reads the target as float32: "Label contains NaN, infinity or a value too large".
        if let Some(v) = y.iter().find(|v| !(**v as f32).is_finite()) {
            return Err(ModelError::InvalidSetting {
                setting: "target",
                value: v.to_string(),
                expected: "values within ±3.4e38, which XGBoost's float32 holds",
            });
        }
        Ok(match self.objective.as_str() {
            "reg:squarederror" => Loss::Squared(y),
            "reg:absoluteerror" => Loss::XgbAbsolute(y),
            "reg:quantileerror" => Loss::XgbQuantile(y, self.quantile_alpha),
            "reg:pseudohubererror" => Loss::PseudoHuber(y, self.huber_slope),
            "count:poisson" if y.iter().all(|v| *v >= 0.0) => {
                Loss::Poisson(y, self.max_delta_step.unwrap_or(0.7))
            }
            "count:poisson" => {
                return Err(refuse("\"count:poisson\" only with a target of 0 or more"));
            }
            // XGBoost refuses this one ("`base_score` must be greater than 0 for gamma
            // regression"); with poisson and tweedie it predicts 0 or NaN, as here.
            "reg:gamma" if self.base_score.is_some_and(|p| p <= 0.0) => {
                return Err(ModelError::InvalidSetting {
                    setting: "base_score",
                    value: self.base_score.unwrap_or_default().to_string(),
                    expected: "a number above 0 for \"reg:gamma\", as in XGBoost",
                });
            }
            // Above 0 as float32: 1e-50 is 0 there, and XGBoost refuses its start.
            "reg:gamma" if y.iter().all(|v| *v as f32 > 0.0) => Loss::Gamma(y),
            "reg:gamma" => {
                return Err(refuse(
                    "\"reg:gamma\" only with a target above 0 in every row (as float32: from 1e-45)",
                ));
            }
            "reg:tweedie" if y.iter().all(|v| *v >= 0.0) => {
                Loss::Tweedie(y, self.tweedie_variance_power)
            }
            "reg:tweedie" => return Err(refuse("\"reg:tweedie\" only with a target of 0 or more")),
            _ => return Err(refuse(REGRESSION)),
        })
    }

    fn classification<'a>(
        &self,
        y: &'a [u32],
        classes: usize,
        _train: usize,
    ) -> Result<Loss<'a>, ModelError> {
        // Past two classes the objective is the softmax, whose probabilities no `base_score` moves.
        if self.objective == "binary:logistic"
            && classes <= 2
            && self.base_score.is_some_and(|p| !(0.0..=1.0).contains(&p))
        {
            return Err(ModelError::InvalidSetting {
                setting: "base_score",
                value: self.base_score.unwrap_or_default().to_string(),
                expected: "a probability from 0 to 1 for the logistic loss, as in XGBoost",
            });
        }
        match (self.objective.as_str(), classes) {
            // One class boosts as two, as XGBoost's wrapper does.
            ("binary:logistic", 1 | 2) => Ok(Loss::Binary(y, [1.0, self.scale_pos_weight])),
            // XGBoost refuses a softmax over fewer than three classes.
            ("multi:softprob" | "multi:softmax", 1 | 2) => Err(ModelError::InvalidSetting {
                setting: "objective",
                value: format!("{} with {classes} classes", self.objective),
                expected: "\"binary:logistic\" for one or two classes, as in XGBoost",
            }),
            // Like XGBoost's scikit-learn wrapper: more than two classes take softprob.
            ("binary:logistic" | "multi:softprob" | "multi:softmax", k) => {
                Ok(Loss::Classes(y, k, 2.0))
            }
            _ => Err(ModelError::InvalidSetting {
                setting: "objective",
                value: self.objective.clone(),
                expected: CLASSIFICATION,
            }),
        }
    }

    fn log_link(&self) -> bool {
        matches!(
            self.objective.as_str(),
            "count:poisson" | "reg:gamma" | "reg:tweedie"
        )
    }

    fn one_class(&self) -> bool {
        true
    }
}

const REGRESSION: &str = "\"reg:squarederror\", \"reg:absoluteerror\", \"reg:quantileerror\", \
                          \"reg:pseudohubererror\", \"count:poisson\", \"reg:gamma\" or \"reg:tweedie\"";
const CLASSIFICATION: &str = "\"binary:logistic\", \"multi:softprob\" or \"multi:softmax\"";
const REGRESSION_OBJECTIVES: [&str; 7] = [
    "reg:squarederror",
    "reg:absoluteerror",
    "reg:quantileerror",
    "reg:pseudohubererror",
    "count:poisson",
    "reg:gamma",
    "reg:tweedie",
];
const CLASSIFICATION_OBJECTIVES: [&str; 3] = ["binary:logistic", "multi:softprob", "multi:softmax"];

macro_rules! xgb_settings {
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
            /// can only stand alone on a branch, as in XGBoost.
            /// Default: any features.
            #[track_caller]
            pub fn interaction_constraints(mut self, groups: Vec<Vec<&str>>) -> Self {
                self.params.interaction_constraints = Some(groups.into());
                self.checked()
            }

            /// Stop when the loss on the eval set has not got better for this many rounds,
            /// then keep the trees up to the best round, as XGBoost does (predict then uses the
            /// best round). Needs [`Self::fit_eval_set`]. Default: off, every round trains.
            #[track_caller]
            pub fn early_stopping_rounds(mut self, early_stopping_rounds: usize) -> Self {
                self.params.early_stopping_rounds = Some(early_stopping_rounds);
                self.checked()
            }

            /// The rounds of trees. Default 100.
            #[track_caller]
            pub fn n_estimators(mut self, n_estimators: usize) -> Self {
                self.params.n_estimators = n_estimators;
                self.checked()
            }

            /// The most splits between the root and a leaf. Default 6; 0 is no limit.
            pub fn max_depth(mut self, max_depth: usize) -> Self {
                self.params.max_depth = max_depth;
                self
            }

            /// The most leaves of a tree, 0 for no limit (the default). With a limit, a tree
            /// splits its best leaf first.
            #[track_caller]
            pub fn max_leaves(mut self, max_leaves: usize) -> Self {
                self.params.max_leaves = max_leaves;
                self.checked()
            }

            /// `"depthwise"` (the default) or `"lossguide"`: with `max_leaves`, split the
            /// leaf whose split takes most off first.
            #[track_caller]
            pub fn grow_policy(mut self, grow_policy: &str) -> Self {
                self.params.grow_policy = grow_policy.into();
                self.checked()
            }

            /// How much of each tree's step is taken, above 0. Default 0.3 (XGBoost's `eta`).
            #[track_caller]
            pub fn learning_rate(mut self, learning_rate: f64) -> Self {
                self.params.learning_rate = learning_rate;
                self.checked()
            }

            /// The least sum of hessians in a child. Default 1: with the squared error, one
            /// row; with the log loss, about 4 rows where the model is unsure.
            #[track_caller]
            pub fn min_child_weight(mut self, min_child_weight: f64) -> Self {
                self.params.min_child_weight = min_child_weight;
                self.checked()
            }

            /// The least a split must take off the loss. Default 0 (XGBoost's
            /// `min_split_loss`).
            #[track_caller]
            pub fn gamma(mut self, gamma: f64) -> Self {
                self.params.gamma = gamma;
                self.checked()
            }

            /// The L1 penalty on the leaf values. Default 0.
            #[track_caller]
            pub fn reg_alpha(mut self, reg_alpha: f64) -> Self {
                self.params.reg_alpha = reg_alpha;
                self.checked()
            }

            /// The L2 penalty on the leaf values. Default 1.
            #[track_caller]
            pub fn reg_lambda(mut self, reg_lambda: f64) -> Self {
                self.params.reg_lambda = reg_lambda;
                self.checked()
            }

            /// The most a leaf value moves before the learning rate, 0 for no limit (the
            /// default). With `count:poisson` it also replaces the 0.7 that XGBoost adds to
            /// the log of the hessian.
            #[track_caller]
            pub fn max_delta_step(mut self, max_delta_step: f64) -> Self {
                self.params.max_delta_step = Some(max_delta_step);
                self.checked()
            }

            /// The share of the rows each tree grows on, drawn anew for each round. Default 1.
            #[track_caller]
            pub fn subsample(mut self, subsample: f64) -> Self {
                self.params.subsample = subsample;
                self.checked()
            }

            /// The share of the features each tree draws. Default 1.
            #[track_caller]
            pub fn colsample_bytree(mut self, colsample_bytree: f64) -> Self {
                self.params.colsample_bytree = colsample_bytree;
                self.checked()
            }

            /// The share of the tree's features each depth draws. Default 1.
            #[track_caller]
            pub fn colsample_bylevel(mut self, colsample_bylevel: f64) -> Self {
                self.params.colsample_bylevel = colsample_bylevel;
                self.checked()
            }

            /// The share of the depth's features each node draws. Default 1.
            #[track_caller]
            pub fn colsample_bynode(mut self, colsample_bynode: f64) -> Self {
                self.params.colsample_bynode = colsample_bynode;
                self.checked()
            }

            /// Where every prediction starts. Default: the constant with the lowest loss (the
            /// mean, the median, the share of class 1, ...), as XGBoost estimates it.
            #[track_caller]
            pub fn base_score(mut self, base_score: f64) -> Self {
                self.params.base_score = Some(base_score);
                self.checked()
            }

            /// Dropout (DART): while a round grows its trees, each earlier tree is left out of
            /// the scores with this chance, so the first trees stop carrying the model alone.
            /// From 0 (the default: off) to 1. A round takes longer, as every row walks the
            /// trees left out. The trees and the draws are XGBoost's (its former
            /// `booster="dart"`).
            #[track_caller]
            pub fn rate_drop(mut self, rate_drop: f64) -> Self {
                self.params.rate_drop = Some(rate_drop);
                self.checked()
            }

            /// The chance that a round leaves no tree out, 0 (the default) to 1. Read with
            /// `rate_drop` or `one_drop`.
            #[track_caller]
            pub fn skip_drop(mut self, skip_drop: f64) -> Self {
                self.params.skip_drop = Some(skip_drop);
                self.checked()
            }

            /// Leave at least one tree out in every round that is not skipped. Default `false`.
            pub fn one_drop(mut self, one_drop: bool) -> Self {
                self.params.one_drop = one_drop;
                self
            }

            /// How the trees left out are drawn: `"uniform"` (the default), each alike, or
            /// `"weighted"`, by the weight they have by now.
            #[track_caller]
            pub fn sample_type(mut self, sample_type: &str) -> Self {
                self.params.sample_type = Some(sample_type.into());
                self.checked()
            }

            /// What the new trees weigh beside the ones left out: `"tree"` (the default), as
            /// much as one of them, or `"forest"`, as much as all of them.
            #[track_caller]
            pub fn normalize_type(mut self, normalize_type: &str) -> Self {
                self.params.normalize_type = Some(normalize_type.into());
                self.checked()
            }

            /// The seed of `subsample`, the `colsample_*` draws and `rate_drop`. Default 0.
            pub fn random_state(mut self, random_state: u64) -> Self {
                self.params.random_state = random_state;
                self
            }

            /// The most buckets of values per feature, 2 to 65,536, as XGBoost's (missing
            /// values have their own). Default 256. Past 65,535, 65,535.
            #[track_caller]
            pub fn max_bin(mut self, max_bin: usize) -> Self {
                self.params.max_bin = max_bin;
                self.checked()
            }
        }
    };
}

boosted_model! {
    regressor
    /// Gradient boosting with XGBoost's names, defaults and split rules: `xgboost.XGBRegressor`.
    ///
    /// Each round grows a depth-wise tree of depth 6 on the gradients of the objective, with
    /// a learning rate of 0.3, an L2 penalty `reg_lambda` of 1, and children of at least
    /// `min_child_weight` (1) of hessian. The predictions start from the constant with the
    /// lowest loss, as XGBoost estimates `base_score`. With at most 255 distinct values per
    /// feature, the buckets hold one value each, like XGBoost's, and the trees are XGBoost's,
    /// node for node: the predictions agree to 1e-3 or better (XGBoost keeps scores in f32,
    /// rusmlai in f64). Like XGBoost, two splits whose gains are equal as f32 go to the first
    /// feature.
    ///
    /// Objectives: `"reg:squarederror"` (the default), `"reg:absoluteerror"`,
    /// `"reg:quantileerror"` (`quantile_alpha`), `"reg:pseudohubererror"` (`huber_slope`),
    /// `"count:poisson"`, `"reg:gamma"` and `"reg:tweedie"` (`tweedie_variance_power`).
    ///
    /// XGBoost settings with no setter: `n_jobs`, `device`, `tree_method` (always `"hist"`),
    /// `verbosity`, `validate_parameters`, `callbacks`, `importance_type`, `missing` (NaN and
    /// nulls are missing), `eval_metric`, `booster` (always trees; `"dart"` is
    /// `rate_drop` or `one_drop`, as XGBoost 3.4 names it). Not yet: XGBoost's own split of
    /// categories (a text column is split as LightGBM splits it).
    /// `"reg:absoluteerror"` and `"reg:quantileerror"` are
    /// XGBoost 3's smooth surrogates, whose hessian falls as the residual grows, with Newton
    /// leaves (XGBoost 2 took the median or the quantile of each leaf's residuals).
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
    /// let mut model = XGBRegressor::new();
    /// model.fit(&ds, "price");
    /// assert_eq!(model.n_iter_, 100);
    /// assert!(model.score(&ds, "price") > 0.999);
    ///
    /// // Stumps: trees of one split each, as XGBoost grows them.
    /// let mut stumps = XGBRegressor::new().max_depth(1).n_estimators(50);
    /// stumps.fit(&ds, "price");
    /// assert!(stumps.score(&ds, "price") > 0.9999);
    /// let first: f64 = stumps.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 150.74615).abs() < 1e-3);
    ///
    /// // Dropout: each round leaves out some earlier trees, XGBoost's own draws of them.
    /// let mut dart = XGBRegressor::new().n_estimators(50).rate_drop(0.1);
    /// dart.fit(&ds, "price");
    /// let first: f64 = dart.predict(&ds).f64().unwrap().get(0).unwrap();
    /// assert!((first - 159.77193).abs() < 1e-3);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from xgboost import XGBRegressor
    /// ds = pd.DataFrame({
    ///     "area": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    ///     "rooms": [1, 2, 2, 3, 3, 3, 4, 4],
    ///     "price": [150.0, 180.0, 200.0, 260.0, 270.0, 310.0, 400.0, 420.0],
    /// })
    /// x, y = ds[["area", "rooms"]], ds["price"]
    /// model = XGBRegressor().fit(x, y)
    /// assert model.get_booster().num_boosted_rounds() == 100
    /// assert model.score(x, y) > 0.999
    ///
    /// stumps = XGBRegressor(max_depth=1, n_estimators=50).fit(x, y)
    /// assert stumps.score(x, y) > 0.9999
    /// assert abs(stumps.predict(x)[0] - 150.74615) < 1e-3
    ///
    /// dart = XGBRegressor(n_estimators=50, rate_drop=0.1).fit(x, y)
    /// assert abs(dart.predict(x)[0] - 159.77193) < 1e-3
    /// ```
    pub struct XGBRegressor(XgbParams = XgbParams::new("reg:squarederror"));
}

xgb_settings!(XGBRegressor);

impl XGBRegressor {
    /// 100 rounds of trees of depth 6 on the squared error, with a learning rate of 0.3.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the trees lower, XGBoost's names: `"reg:squarederror"` (the default),
    /// `"reg:absoluteerror"`, `"reg:quantileerror"`, `"reg:pseudohubererror"`,
    /// `"count:poisson"`, `"reg:gamma"` or `"reg:tweedie"`. The last three predict through a
    /// log link.
    #[track_caller]
    pub fn objective(mut self, objective: &str) -> Self {
        self.params.objective = objective.into();
        self.checked()
    }

    /// The slope δ of `"reg:pseudohubererror"`, above 0. Default 1.
    #[track_caller]
    pub fn huber_slope(mut self, huber_slope: f64) -> Self {
        self.params.huber_slope = huber_slope;
        self.checked()
    }

    /// The quantile `"reg:quantileerror"` predicts, above 0 and below 1. Default 0.5.
    #[track_caller]
    pub fn quantile_alpha(mut self, quantile_alpha: f64) -> Self {
        self.params.quantile_alpha = quantile_alpha;
        self.checked()
    }

    /// The variance power ρ of `"reg:tweedie"`, from 1 to 2. Default 1.5.
    #[track_caller]
    pub fn tweedie_variance_power(mut self, tweedie_variance_power: f64) -> Self {
        self.params.tweedie_variance_power = tweedie_variance_power;
        self.checked()
    }
}

boosted_model! {
    classifier
    /// Gradient boosting with XGBoost's names, defaults and split rules: `xgboost.XGBClassifier`.
    ///
    /// Two classes boost the log loss (`"binary:logistic"`): one tree per round, on the
    /// log-odds of the second class. More classes boost the softmax (`"multi:softprob"`):
    /// one tree per class and round, with XGBoost's hessian 2 p (1 − p). The trees are
    /// [`XGBRegressor`]'s: depth 6, a learning rate of 0.3, `reg_lambda` 1 and
    /// `min_child_weight` 1. `scale_pos_weight` weighs the rows of the second class.
    ///
    /// XGBoost settings with no setter: those of [`XGBRegressor`]. Not yet: the same.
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
    /// let mut model = XGBClassifier::new();
    /// model.fit(&ds, "passed");
    /// assert_eq!(model.classes_, ["0", "1"]);
    /// assert_eq!(model.score(&ds, "passed"), 1.0);
    /// // 0.866, as in XGBoost: few rows, and a learning rate of 0.3 over trees of one split.
    /// assert!(model.predict_proba(&ds).to_list("1")[15] > 0.85);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import pandas as pd
    /// from xgboost import XGBClassifier
    /// ds = pd.DataFrame({
    ///     "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    ///     "passed": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    /// })
    /// x, y = ds[["hours"]], ds["passed"]
    /// model = XGBClassifier().fit(x, y)
    /// assert model.classes_.tolist() == [0, 1]
    /// assert model.score(x, y) == 1.0
    /// assert model.predict_proba(x)[15, 1] > 0.85
    /// ```
    pub struct XGBClassifier(XgbParams = XgbParams::new("binary:logistic"));
}

xgb_settings!(XGBClassifier);

impl XGBClassifier {
    /// 100 rounds of trees of depth 6 on the log loss, with a learning rate of 0.3.
    pub fn new() -> Self {
        Self::default()
    }

    /// `"binary:logistic"` (the default; with more than two classes it is
    /// `"multi:softprob"`, as in XGBoost's scikit-learn wrapper), `"multi:softprob"` or
    /// `"multi:softmax"` (the same trees; `predict` is the same).
    #[track_caller]
    pub fn objective(mut self, objective: &str) -> Self {
        self.params.objective = objective.into();
        self.checked()
    }

    /// How much more a row of the second class counts, above 0: its gradient and hessian
    /// are multiplied by this. Default 1. XGBoost suggests (rows of class 0) / (rows of
    /// class 1) for unbalanced classes.
    #[track_caller]
    pub fn scale_pos_weight(mut self, scale_pos_weight: f64) -> Self {
        self.params.scale_pos_weight = scale_pos_weight;
        self.checked()
    }
}

boosted_model! {
    regressor
    /// Learning to rank with XGBoost's names, defaults and trees: `xgboost.XGBRanker`.
    ///
    /// Use it when each row is one candidate for a question and what matters is the order of the
    /// candidates of one question, not the numbers: search results for a query, products for a
    /// shopper, horses in a race. The table has one row per candidate, a column that names its
    /// question (its query), and a target that says how well the candidate fits: 0 for not at
    /// all, then 1, 2, 3 and so on.
    ///
    /// [`new`](Self::new) takes the name of the query column, as [`GroupKFold`] takes its groups
    /// (XGBoost takes the values, `fit(X, y, qid=...)`, sorted). It is no feature, the rows of a
    /// query can lie anywhere in the table, and `predict` does without it. `predict` gives a score per row: sort the rows of a query
    /// by it, highest first. Scores of different queries don't compare.
    ///
    /// [`score`](Regressor::score) is the mean [NDCG](crate::metrics::ndcg_score) of the queries, 1
    /// for a perfect order. The scorers of a search are `"ndcg"` and `"ndcg@10"` (the first 10
    /// rows of each query), and a number of folds deals out whole queries. A bag or a stack
    /// refuses a ranker, whose queries it would cut. To hold rows out for a last test, take whole
    /// queries too, a fold of `GroupKFold::new("query")`: `train_test_split` deals out single
    /// rows, so half a query would train and half would test.
    ///
    /// Objectives: `"rank:ndcg"` (the default) weighs each pair of rows by what NDCG would gain
    /// from swapping them, and takes whole labels up to 31; `"rank:pairwise"` counts every pair
    /// the same and takes any label of 0 or more. With an eval set the loss is 1 − NDCG of the
    /// first `lambdarank_num_pair_per_sample` rows, with XGBoost's gain of 2^label − 1.
    /// The trees and predictions are XGBoost's, as [`XGBRegressor`]'s are.
    ///
    /// XGBoost settings with no setter: those of [`XGBRegressor`]. Not yet: `"rank:map"`,
    /// `lambdarank_pair_method="mean"`, `lambdarank_unbiased` and a weight per query.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// // Three searches with four results each: how many words match, and the page's age.
    /// let ds = Dataset::new(
    ///     df!(
    ///         "query" => ["cat", "cat", "cat", "cat", "dog", "dog", "dog", "dog", "fox", "fox", "fox", "fox"],
    ///         "words" => [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    ///         "age" => [5.0, 1.0, 9.0, 2.0, 7.0, 3.0, 8.0, 1.0, 4.0, 6.0, 2.0, 9.0],
    ///         "fits" => [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    ///     )
    ///     .unwrap(),
    ///     "",
    /// );
    /// let mut model = XGBRanker::new("query").n_estimators(20).min_child_weight(0.0);
    /// model.fit(&ds, "fits");
    /// assert_eq!(model.feature_names_in_, ["words", "age"]);
    /// assert_eq!(model.score(&ds, "fits"), 1.0); // every query in the right order
    ///
    /// // New results for one search, the best first.
    /// let new = Dataset::new(df!("page" => ["x", "y", "z"], "words" => [0, 3, 1], "age" => [4.0, 4.0, 4.0]).unwrap(), "");
    /// let scores: Vec<f64> = model.predict(&new).f64().unwrap().into_no_null_iter().collect();
    /// assert!(scores[1] > scores[2] && scores[2] > scores[0]);
    /// ```
    ///
    /// Edge case: labels are 0 or more, and whole for `"rank:ndcg"`:
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("q" => [1, 1, 2, 2], "x" => [1.0, 2.0, 3.0, 4.0], "y" => [0.5, 1.0, 0.0, 1.0]).unwrap(), "");
    /// assert!(XGBRanker::new("q").try_fit(&ds, "y").unwrap_err().to_string().contains("whole number"));
    /// XGBRanker::new("q").ndcg_exp_gain(false).fit(&ds, "y");
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import numpy as np
    /// import pandas as pd
    /// from sklearn.metrics import ndcg_score
    /// from xgboost import XGBRanker
    /// ds = pd.DataFrame({
    ///     "query": np.repeat([0, 1, 2], 4),
    ///     "words": [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    ///     "age": [5.0, 1.0, 9.0, 2.0, 7.0, 3.0, 8.0, 1.0, 4.0, 6.0, 2.0, 9.0],
    ///     "fits": [3, 1, 2, 0, 1, 3, 0, 2, 0, 2, 3, 1],
    /// })
    /// x = ds[["words", "age"]]
    /// model = XGBRanker(n_estimators=20, min_child_weight=0).fit(x, ds["fits"], qid=ds["query"])
    /// scores = model.predict(x)
    /// assert ndcg_score(ds["fits"].to_numpy().reshape(3, 4), scores.reshape(3, 4)) == 1.0
    /// new = pd.DataFrame({"words": [0, 3, 1], "age": [4.0, 4.0, 4.0]})
    /// assert model.predict(new).argsort()[::-1].tolist() == [1, 2, 0]
    /// ```
    ///
    /// [`GroupKFold`]: crate::models::GroupKFold
    pub struct XGBRanker(XgbParams = XgbParams::new("rank:ndcg"));
}

xgb_settings!(XGBRanker);

impl XGBRanker {
    /// 100 rounds of trees of depth 6 on `"rank:ndcg"`. `qid` is the column that names each row's
    /// query.
    pub fn new(qid: &str) -> Self {
        let mut model: Self = Self::default();
        model.params.qid = qid.into();
        model
    }

    /// What the trees raise: `"rank:ndcg"` (the default) or `"rank:pairwise"`.
    #[track_caller]
    pub fn objective(mut self, objective: &str) -> Self {
        self.params.objective = objective.into();
        self.checked()
    }

    /// Only pairs that hold one of this many best-scored rows of a query count, 1 or more.
    /// Default 32. Fewer looks harder at the top of the list.
    #[track_caller]
    pub fn lambdarank_num_pair_per_sample(mut self, lambdarank_num_pair_per_sample: usize) -> Self {
        self.params.lambdarank_num_pair_per_sample = Some(lambdarank_num_pair_per_sample);
        self.checked()
    }

    /// Whether to divide each query's gradients by their size, so that no query outweighs the
    /// others. Default `true`.
    pub fn lambdarank_normalization(mut self, lambdarank_normalization: bool) -> Self {
        self.params.lambdarank_normalization = Some(lambdarank_normalization);
        self
    }

    /// Whether to divide each pair's gradient by the distance of its two scores. Default `true`.
    pub fn lambdarank_score_normalization(mut self, lambdarank_score_normalization: bool) -> Self {
        self.params.lambdarank_score_normalization = Some(lambdarank_score_normalization);
        self
    }

    /// Whether a label counts as 2^label − 1 in NDCG (`true`, the default) or as itself, which
    /// also takes labels that are not whole.
    pub fn ndcg_exp_gain(mut self, ndcg_exp_gain: bool) -> Self {
        self.params.ndcg_exp_gain = Some(ndcg_exp_gain);
        self
    }
}

/// `save_model` / `try_save_model` on an XGBoost-named model.
macro_rules! xgb_export {
    ($model:ident, $qid:literal, $columns:literal, $target:literal) => {
        impl $model {
            /// Writes the fitted model as XGBoost's own JSON model, which Python reads with
            /// `xgboost.XGBRegressor().load_model(path)` (or `XGBClassifier`, `XGBRanker`, or
            /// `xgboost.Booster(model_file=path)`) and which predicts what this model
            /// predicts. (xgboost: `model.save_model("model.json")`) Splits on text columns go in
            /// too: there, give such a column as a pandas `category` and `enable_categorical`.
            /// Panics with the error's message at your line.
            ///
            /// ```
            /// use rusmlai::prelude::*;
            #[doc = concat!("let ds = read_csv(\"tests/fixtures/data/students.csv\").select(&", $columns, ").dropna(&[]);")]
            #[doc = concat!("let mut model = ", stringify!($model), "::new(", $qid, ").n_estimators(5);")]
            #[doc = concat!("model.fit(&ds, \"", $target, "\");")]
            #[doc = concat!("let path = std::env::temp_dir().join(\"rusmlai-doc-", stringify!($model), ".json\");")]
            /// model.save_model(&path);
            /// assert!(std::fs::read_to_string(&path).unwrap().contains("learner"));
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
            /// from xgboost import XGBClassifier, XGBRegressor
            /// ds = pd.read_csv("tests/fixtures/data/students.csv")[["age", "cgpa", "passed"]].dropna()
            /// for model, y in [(XGBRegressor(n_estimators=5), "cgpa"), (XGBClassifier(n_estimators=5), "passed")]:
            ///     x = ds.drop(columns=[y] if y == "passed" else [y, "passed"])
            ///     model.fit(x, ds[y].astype(int) if y == "passed" else ds[y])
            ///     path = tempfile.mkdtemp() + "/model.json"
            ///     model.save_model(path)
            ///     assert "learner" in open(path).read()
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
                let model = crate::models::export::XgbModel {
                    trees: &self.estimators_,
                    baseline: &self.baseline,
                    names: &self.feature_names_in_,
                    named: true,
                    categories: &self.categories,
                    objective: &self.params.objective,
                    settings: serde_json::to_value(&self.params)?,
                };
                crate::models::export::xgboost_json(&model, path.as_ref())
            }
        }
    };
}

xgb_export!(XGBRegressor, "", r#"["age", "cgpa"]"#, "cgpa");
xgb_export!(XGBClassifier, "", r#"["age", "cgpa", "passed"]"#, "passed");
xgb_export!(
    XGBRanker,
    r#""batch""#,
    r#"["age", "cgpa", "batch", "passed"]).astype(&[("passed", "int64")]"#,
    "passed"
);

#[cfg(test)]
pub(crate) mod tests {
    use polars::prelude::{DataFrame, IntoLazy, lit};

    use super::*;
    use crate::{models::tree::tests::table, utils::col};

    /// `table()` with `pos` (`y` moved above 0) and `hit` (1 where the class is 1).
    pub(crate) fn data() -> Dataset {
        with_targets(&table())
    }

    pub(crate) fn with_targets(ds: &Dataset) -> Dataset {
        let low: f64 = ds.to_list("y").into_iter().fold(f64::INFINITY, f64::min);
        let frame: DataFrame = (ds.dataframe().clone().lazy())
            .with_column((col("y") - lit(low) + lit(1.0)).alias("pos"))
            .with_column(col("class").eq(lit(1)).cast(DataType::Int64).alias("hit"))
            .collect()
            .unwrap();
        Dataset::new(frame, "")
    }

    pub(crate) fn features(ds: &Dataset, keep: &str) -> Dataset {
        let drop: Vec<&str> = ["y", "pos", "hit", "class"]
            .into_iter()
            .filter(|c| *c != keep)
            .collect();
        ds.drop(&drop)
    }

    /// Leaves, the mean prediction and the first four.
    pub(crate) type Want = (usize, f64, [f64; 4]);

    /// (leaves, mean prediction, the first four) against XGBoost's, from
    /// `analysis/2026-11-17/gbm-params/xgb-parity.py`.
    pub(crate) fn assert_like(name: &str, leaves: usize, preds: &[f64], want: Want, eps: f64) {
        let mean: f64 = preds.iter().sum::<f64>() / preds.len() as f64;
        // 0 leaves: the count is not compared.
        let ok: bool = (want.0 == 0 || leaves == want.0)
            && (mean - want.1).abs() < eps
            && preds[..4]
                .iter()
                .zip(want.2)
                .all(|(p, w)| (p - w).abs() < eps);
        assert!(
            ok,
            "{name}: {leaves} leaves, mean {mean}, {:?}; want {want:?}",
            &preds[..4]
        );
    }

    #[test]
    fn regressors_match_xgboost() {
        let ds: Dataset = data();
        let cases: [(&str, XGBRegressor, &str, Want); 11] = [
            (
                "default",
                XGBRegressor::new(),
                "y",
                (
                    227,
                    16.237516403198242,
                    [
                        4.879846572875977,
                        8.267618179321289,
                        19.68661880493164,
                        4.830348491668701,
                    ],
                ),
            ),
            (
                "shallow",
                XGBRegressor::new()
                    .max_depth(3)
                    .reg_lambda(0.0)
                    .min_child_weight(0.0),
                "y",
                (
                    40,
                    16.235000610351562,
                    [
                        4.36831521987915,
                        8.202165603637695,
                        18.886581420898438,
                        6.421261310577393,
                    ],
                ),
            ),
            (
                "absolute",
                XGBRegressor::new().objective("reg:absoluteerror"),
                "y",
                (
                    207,
                    16.226184844970703,
                    [
                        7.554290294647217,
                        8.468043327331543,
                        20.038061141967773,
                        5.202460765838623,
                    ],
                ),
            ),
            (
                "quantile",
                XGBRegressor::new()
                    .objective("reg:quantileerror")
                    .quantile_alpha(0.8),
                "y",
                (
                    165,
                    21.263498306274414,
                    [
                        16.629318237304688,
                        18.37600326538086,
                        22.842317581176758,
                        16.054224014282227,
                    ],
                ),
            ),
            (
                "pseudohuber",
                XGBRegressor::new()
                    .objective("reg:pseudohubererror")
                    .huber_slope(2.0),
                "y",
                (5, -158.1951904296875, [-158.1951904296875; 4]),
            ),
            (
                "poisson",
                XGBRegressor::new().objective("count:poisson"),
                "pos",
                (
                    315,
                    22.310043334960938,
                    [
                        14.123397827148438,
                        16.813804626464844,
                        24.75596809387207,
                        14.896202087402344,
                    ],
                ),
            ),
            (
                "gamma",
                XGBRegressor::new().objective("reg:gamma"),
                "pos",
                (
                    221,
                    21.652259826660156,
                    [
                        7.480661392211914,
                        14.052299499511719,
                        26.649232864379883,
                        11.628669738769531,
                    ],
                ),
            ),
            (
                "tweedie",
                XGBRegressor::new().objective("reg:tweedie"),
                "pos",
                (
                    284,
                    22.001188278198242,
                    [
                        9.070501327514648,
                        13.827332496643066,
                        26.71017837524414,
                        9.854898452758789,
                    ],
                ),
            ),
            (
                "penalties",
                XGBRegressor::new()
                    .gamma(50.0)
                    .reg_alpha(5.0)
                    .max_delta_step(1.0),
                "y",
                (
                    12,
                    16.23499870300293,
                    [
                        14.734999656677246,
                        14.734999656677246,
                        17.734996795654297,
                        14.734999656677246,
                    ],
                ),
            ),
            (
                "lossguide",
                XGBRegressor::new()
                    .grow_policy("lossguide")
                    .max_leaves(8)
                    .max_depth(0),
                "y",
                (
                    40,
                    16.234424591064453,
                    [
                        5.508053779602051,
                        9.841612815856934,
                        18.70755958557129,
                        5.98470401763916,
                    ],
                ),
            ),
            (
                "base_score",
                XGBRegressor::new().base_score(10.0),
                "y",
                (
                    218,
                    15.075361251831055,
                    [
                        3.217115879058838,
                        6.974523067474365,
                        18.69886589050293,
                        4.110015869140625,
                    ],
                ),
            ),
        ];
        for (name, model, target, want) in cases {
            let mut model: XGBRegressor = model.n_estimators(5);
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            let leaves: usize = model.estimators_.iter().map(Tree::n_leaves).sum();
            let preds: Vec<f64> = model
                .predict(&x)
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            assert_like(name, leaves, &preds, want, 1e-3);
        }
    }

    #[test]
    fn classifiers_match_xgboost() {
        let ds: Dataset = data();
        let cases: [(&str, XGBClassifier, &str, Want); 3] = [
            (
                "binary",
                XGBClassifier::new(),
                "hit",
                (
                    109,
                    0.4020863473415375,
                    [
                        0.13216190040111542,
                        0.15577323734760284,
                        0.39467838406562805,
                        0.0959174707531929,
                    ],
                ),
            ),
            (
                "scale_pos_weight",
                XGBClassifier::new().scale_pos_weight(3.0),
                "hit",
                (
                    116,
                    0.5134506821632385,
                    [
                        0.18782536685466766,
                        0.41244855523109436,
                        0.4601089060306549,
                        0.16392506659030914,
                    ],
                ),
            ),
            (
                "classes",
                XGBClassifier::new(),
                "class",
                (
                    402,
                    0.3333333432674408,
                    [
                        0.6605177521705627,
                        0.10582298040390015,
                        0.23365925252437592,
                        0.6881757974624634,
                    ],
                ),
            ),
        ];
        for (name, model, target, want) in cases {
            let mut model: XGBClassifier = model.n_estimators(5);
            let x: Dataset = features(&ds, target);
            model.fit(&x, target);
            let leaves: usize = model.estimators_.iter().map(Tree::n_leaves).sum();
            let proba: Dataset = model.predict_proba(&x);
            let preds: Vec<f64> = match target {
                "hit" => proba.to_list("1"),
                // Row after row, class after class, as numpy's ravel.
                _ => {
                    let columns: Vec<Vec<f64>> =
                        model.classes_.iter().map(|c| proba.to_list(c)).collect();
                    (0..x.height())
                        .flat_map(|r| columns.iter().map(move |c| c[r]))
                        .collect()
                }
            };
            assert_like(name, leaves, &preds, want, 1e-5);
        }
    }
    /// Trained on rows 0-299 of `data()` and watching rows 300-399: the rounds kept and the
    /// predictions on the watched rows, against XGBoost's, LightGBM's and scikit-learn's
    /// (`analysis/2026-11-27/eval-set/parity.py`).
    #[test]
    fn eval_set_stops_where_the_libraries_stop() {
        use crate::models::boosting::{
            HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        };
        use crate::models::lightgbm::{LGBMClassifier, LGBMRegressor};
        let ds: Dataset = data();
        let flat = |proba: Dataset, classes: &[String], rows: usize| -> Vec<f64> {
            let columns: Vec<Vec<f64>> = classes.iter().map(|c| proba.to_list(c)).collect();
            match classes.len() {
                2 => columns[1].clone(),
                _ => (0..rows)
                    .flat_map(|r| columns.iter().map(move |c| c[r]))
                    .collect(),
            }
        };
        let failed: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
        /// One fit on (train, eval) rows: the rounds it kept and its predictions.
        type Fit<'a> = dyn FnMut(&Dataset, &Dataset) -> (usize, Vec<f64>) + 'a;
        let check = |name: &str, target: &str, fit: &mut Fit<'_>, want: Want| {
            let x: Dataset = features(&ds, target);
            let (train, eval): (Dataset, Dataset) = (x.iloc(0..300), x.iloc(300..400));
            let (n_iter, preds): (usize, Vec<f64>) = fit(&train, &eval);
            if let Err(error) =
                std::panic::catch_unwind(|| assert_like(name, n_iter, &preds, want, 1e-4))
            {
                failed
                    .borrow_mut()
                    .push(error.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        };
        // The eval rows never reach the trees: stopped at round 28, the model predicts what a
        // plain fit of 28 rounds predicts. Against XGBoost, 3 of the 100 rows land in other
        // leaves after about 20 rounds, as a plain fit's do (XGBoost sums its gains in f32), so
        // this case compares to 5e-3.
        let x: Dataset = features(&ds, "y");
        let (train, eval): (Dataset, Dataset) = (x.iloc(0..300), x.iloc(300..400));
        let mut stopped = XGBRegressor::new()
            .n_estimators(200)
            .learning_rate(0.3)
            .early_stopping_rounds(5);
        stopped.fit_eval_set(&train, "y", &eval);
        assert_eq!((stopped.n_iter_, stopped.estimators_.len()), (28, 28));
        let mut plain = XGBRegressor::new().n_estimators(28).learning_rate(0.3);
        plain.fit(&train, "y");
        assert_eq!(stopped.predict(&eval), plain.predict(&eval));
        let preds: Vec<f64> = stopped
            .predict(&eval)
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let want: Want = (
            28,
            16.506368956565858,
            [
                24.109243392944336,
                12.800749778747559,
                18.989744186401367,
                10.708602905273438,
            ],
        );
        assert_like("xgb_reg", stopped.n_iter_, &preds, want, 5e-3);
        // With dropout the trees kept hold the weight that the later rounds, now gone, left them.
        for (name, target, want) in [
            (
                "xgb_dart_bin",
                "hit",
                (
                    34,
                    0.40336036682128906,
                    [
                        0.025861496105790138,
                        0.8672019839286804,
                        0.5935283303260803,
                        0.7636218070983887,
                    ],
                ),
            ),
            (
                "xgb_dart_multi",
                "class",
                (
                    66,
                    0.3333333432674408,
                    [
                        0.026448452845215797,
                        0.01801196113228798,
                        0.9555396437644958,
                        0.10560251027345657,
                    ],
                ),
            ),
        ] {
            check(
                name,
                target,
                &mut |train, eval| {
                    let mut model: XGBClassifier = XGBClassifier::new()
                        .n_estimators(200)
                        .rate_drop(0.2)
                        .skip_drop(0.3)
                        .early_stopping_rounds(5);
                    model.fit_eval_set(train, target, eval);
                    (
                        model.n_iter_,
                        flat(model.predict_proba(eval), &model.classes_, eval.height()),
                    )
                },
                want,
            );
        }
        for (name, target, want) in [
            (
                "xgb_bin",
                "hit",
                (
                    31,
                    0.40615829984424634,
                    [
                        0.007248811889439821,
                        0.9042564630508423,
                        0.9043094515800476,
                        0.7399921417236328,
                    ],
                ),
            ),
            (
                "xgb_multi",
                "class",
                (
                    24,
                    0.3333333335603432,
                    [
                        0.017019886523485184,
                        0.013146349228918552,
                        0.9698337316513062,
                        0.07593340426683426,
                    ],
                ),
            ),
        ] {
            check(
                name,
                target,
                &mut |train, eval| {
                    let mut model: XGBClassifier = XGBClassifier::new()
                        .n_estimators(200)
                        .learning_rate(0.3)
                        .early_stopping_rounds(5);
                    model.fit_eval_set(train, target, eval);
                    (
                        model.n_iter_,
                        flat(model.predict_proba(eval), &model.classes_, eval.height()),
                    )
                },
                want,
            );
        }
        check(
            "lgbm_reg",
            "y",
            &mut |train, eval| {
                let mut model: LGBMRegressor = LGBMRegressor::new()
                    .n_estimators(200)
                    .learning_rate(0.3)
                    .early_stopping_rounds(5);
                model.fit_eval_set(train, "y", eval);
                (
                    model.n_iter_,
                    model
                        .predict(eval)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                )
            },
            (
                72,
                16.328954224721894,
                [
                    24.57345059520948,
                    11.787945586882588,
                    19.561521866403545,
                    9.472056982523483,
                ],
            ),
        );
        for (name, target, want) in [
            (
                "lgbm_bin",
                "hit",
                (
                    23,
                    0.4041993419676062,
                    [
                        0.01956032842647962,
                        0.7921785105015734,
                        0.9032555075240889,
                        0.7188359943941872,
                    ],
                ),
            ),
            (
                "lgbm_multi",
                "class",
                (
                    19,
                    0.3333333333333333,
                    [
                        0.03147880476064558,
                        0.02877588315920942,
                        0.9397453120801451,
                        0.24542086276148495,
                    ],
                ),
            ),
        ] {
            check(
                name,
                target,
                &mut |train, eval| {
                    let mut model: LGBMClassifier = LGBMClassifier::new()
                        .n_estimators(200)
                        .learning_rate(0.3)
                        .early_stopping_rounds(5);
                    model.fit_eval_set(train, target, eval);
                    (
                        model.n_iter_,
                        flat(model.predict_proba(eval), &model.classes_, eval.height()),
                    )
                },
                want,
            );
        }
        check(
            "hgb_reg",
            "y",
            &mut |train, eval| {
                let mut model = HistGradientBoostingRegressor::new()
                    .max_iter(200)
                    .learning_rate(0.3)
                    .early_stopping(true)
                    .n_iter_no_change(5);
                model.fit_eval_set(train, "y", eval);
                (
                    model.n_iter_,
                    model
                        .predict(eval)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                )
            },
            (
                77,
                16.32094716234711,
                [
                    24.778135931609715,
                    11.898254623446718,
                    19.407510366651863,
                    9.598454461333494,
                ],
            ),
        );
        check(
            "hgb_multi",
            "class",
            &mut |train, eval| {
                let mut model = HistGradientBoostingClassifier::new()
                    .max_iter(200)
                    .learning_rate(0.3)
                    .early_stopping(true)
                    .n_iter_no_change(5);
                model.fit_eval_set(train, "class", eval);
                (
                    model.n_iter_,
                    flat(model.predict_proba(eval), &model.classes_, eval.height()),
                )
            },
            (
                27,
                0.3333333333333333,
                [
                    0.002710406593326063,
                    0.015686259377799577,
                    0.9816033340288743,
                    0.16983040429319313,
                ],
            ),
        );
        let failed: Vec<String> = failed.into_inner();
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Dropout: the same trees left out as XGBoost, draw for draw, so the same models.
    #[test]
    fn dropout_matches_xgboost() {
        let ds: Dataset = data();
        let r = |rounds: usize| XGBRegressor::new().n_estimators(rounds);
        let cases: [(&str, XGBRegressor, &str, Want); 3] = [
            (
                "rate_drop",
                r(12).rate_drop(0.3).random_state(7),
                "y",
                (
                    541,
                    16.23267364501953,
                    [
                        3.668419122695923,
                        7.072678565979004,
                        20.592405319213867,
                        3.611501932144165,
                    ],
                ),
            ),
            (
                "skip one weighted forest",
                r(12)
                    .rate_drop(0.1)
                    .skip_drop(0.3)
                    .one_drop(true)
                    .sample_type("weighted")
                    .normalize_type("forest"),
                "y",
                (
                    571,
                    16.23764419555664,
                    [
                        2.400078058242798,
                        6.617624282836914,
                        21.075103759765625,
                        3.640281915664673,
                    ],
                ),
            ),
            (
                "one_drop",
                r(12).one_drop(true).objective("reg:gamma"),
                "pos",
                (
                    513,
                    21.970273971557617,
                    [
                        6.208262920379639,
                        12.551136016845703,
                        27.029417037963867,
                        10.018102645874023,
                    ],
                ),
            ),
        ];
        let mut failed: Vec<String> = Vec::new();
        let mut like = |name: &str, trees: &[Tree], preds: Vec<f64>, want: Want| {
            let leaves: usize = trees.iter().map(Tree::n_leaves).sum();
            if let Err(e) =
                std::panic::catch_unwind(|| assert_like(name, leaves, &preds, want, 1e-5))
            {
                failed.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
            }
        };
        for (name, mut model, target, want) in cases {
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
        let mut two = XGBClassifier::new()
            .n_estimators(12)
            .rate_drop(0.4)
            .sample_type("weighted");
        let x: Dataset = features(&ds, "hit");
        two.fit(&x, "hit");
        like(
            "dart binary",
            &two.estimators_,
            two.predict_proba(&x).to_list("1"),
            (
                245,
                0.4061070680618286,
                [
                    0.1308317929506302,
                    0.1936463862657547,
                    0.40411269664764404,
                    0.0799875408411026,
                ],
            ),
        );
        let mut three = XGBClassifier::new()
            .n_estimators(8)
            .rate_drop(0.2)
            .one_drop(true);
        let x: Dataset = features(&ds, "class");
        three.fit(&x, "class");
        let columns: Vec<Vec<f64>> = three
            .classes_
            .iter()
            .map(|c| three.predict_proba(&x).to_list(c))
            .collect();
        let rows: Vec<f64> = (0..x.height())
            .flat_map(|r| columns.iter().map(move |c| c[r]))
            .collect();
        like(
            "dart classes",
            &three.estimators_,
            rows,
            (
                654,
                0.3333333432674408,
                [
                    0.6792057752609253,
                    0.10775703191757202,
                    0.21303723752498627,
                    0.6756511926651001,
                ],
            ),
        );
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    #[test]
    fn early_stopping_rounds_needs_an_eval_set() {
        let x: Dataset = features(&data(), "y");
        let error: ModelError = XGBRegressor::new()
            .early_stopping_rounds(5)
            .try_fit(&x, "y")
            .unwrap_err();
        assert!(error.to_string().contains("fit_eval_set"), "{error}");
    }
}
