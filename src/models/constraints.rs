//! What a user tells a tree model about its features: how the prediction must follow each one
//! (monotonic constraints) and which may act together (interaction constraints), by name. The
//! engine keeps to them by place ([`Constraints`]).

use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::models::{
    ModelError,
    hist::{Constraints, Rules},
    rule,
};

/// 1, -1 or 0 for each named feature; a feature left out is free.
pub(crate) type Signs = IndexMap<String, i8>;

/// Which features may act together in the trees of a boosted model, scikit-learn's
/// `interaction_cst`: groups of names, `vec![vec!["age", "income"], vec!["city"]]`, or
/// `"no_interactions"` (every feature alone) or `"pairwise"` (two at most on a branch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Interactions {
    /// `"no_interactions"` or `"pairwise"`.
    Named(String),
    /// Groups of feature names.
    Groups(Vec<Vec<String>>),
}

impl From<&str> for Interactions {
    fn from(name: &str) -> Self {
        Self::Named(name.into())
    }
}

impl From<Vec<Vec<&str>>> for Interactions {
    fn from(groups: Vec<Vec<&str>>) -> Self {
        Self::Groups(
            groups
                .into_iter()
                .map(|group| group.into_iter().map(String::from).collect())
                .collect(),
        )
    }
}

/// Pairs of a setter as [`Signs`]; a value the engine has no sign for is kept for
/// [`check_signs`] to refuse.
pub(crate) fn signs_of(pairs: &[(&str, i32)]) -> Signs {
    pairs
        .iter()
        .map(|(name, sign)| (name.to_string(), i8::try_from(*sign).unwrap_or(i8::MAX)))
        .collect()
}

pub(crate) fn check_signs(setting: &'static str, signs: &Signs) -> Result<(), ModelError> {
    let ok: bool = signs.values().all(|sign| (-1..=1).contains(sign));
    rule(
        ok,
        setting,
        format!("{signs:?}"),
        "1 (never falls), -1 (never rises) or 0 for each feature",
    )
}

/// The rules of an interaction setting; `names`: whether scikit-learn's two names are taken.
pub(crate) fn check_interactions(
    setting: &'static str,
    groups: &Interactions,
    names: bool,
) -> Result<(), ModelError> {
    let ok: bool = match groups {
        Interactions::Named(name) => {
            names && matches!(name.as_str(), "no_interactions" | "pairwise")
        }
        Interactions::Groups(groups) => {
            !groups.is_empty() && groups.iter().all(|group| !group.is_empty())
        }
    };
    let expected: &str = match names {
        true => "\"no_interactions\", \"pairwise\", or groups of feature names",
        false => "groups of feature names",
    };
    rule(ok, setting, format!("{groups:?}"), expected)
}

/// The constraints by the place of each feature among `names`, the features of a fit. A name
/// that is no feature is an error, and so is a sign for a categorical feature, whose values
/// have no order.
pub(crate) fn constraints(
    names: &[String],
    categorical: &[bool],
    rules: Rules,
    signs: &Signs,
    interactions: Option<&Interactions>,
) -> Result<Arc<Constraints>, ModelError> {
    let (monotone, together): (&str, &str) = match rules {
        Rules::Sklearn => ("monotonic_cst", "interaction_cst"),
        _ => ("monotone_constraints", "interaction_constraints"),
    };
    let place = |setting: &'static str, name: &String| -> Result<u32, ModelError> {
        if let Some(f) = names.iter().position(|n| n == name) {
            return Ok(f as u32);
        }
        // Not "column not found": it may be a column of the table that `fit` leaves out.
        Err(ModelError::InvalidSetting {
            setting,
            value: format!("{name} (the features are {})", names.join(", ")),
            expected: "names of feature columns; fit leaves out identifier and constant columns (ds.set_role makes one a feature)",
        })
    };
    let mut out: Constraints = Constraints::default();
    let mut placed: Vec<i8> = vec![0; names.len()];
    for (name, sign) in signs {
        let f: usize = place(monotone, name)? as usize;
        rule(
            *sign == 0 || !categorical[f],
            monotone,
            name,
            "features that are numbers: categories have no order",
        )?;
        placed[f] = *sign;
    }
    if signs.values().any(|sign| *sign != 0) {
        out.signs = placed;
    }
    let all = 0..names.len() as u32;
    match interactions {
        None => {}
        Some(Interactions::Named(name)) if name == "pairwise" => {
            out.groups = all
                .clone()
                .flat_map(|a| (a + 1..names.len() as u32).map(move |b| vec![a, b]))
                .collect();
        }
        Some(Interactions::Named(_)) => out.groups = all.map(|f| vec![f]).collect(),
        Some(Interactions::Groups(groups)) => {
            let places =
                |group: &Vec<String>| group.iter().map(|name| place(together, name)).collect();
            out.groups = groups.iter().map(places).collect::<Result<_, _>>()?;
            // scikit-learn: the features no group names are one more group. XGBoost lets such a
            // feature stand alone, and LightGBM never splits on it.
            let rest: Vec<u32> = all
                .filter(|f| !out.groups.iter().any(|group| group.contains(f)))
                .collect();
            if rules == Rules::Sklearn && !rest.is_empty() {
                out.groups.push(rest);
            }
        }
    }
    Ok(Arc::new(out))
}

#[cfg(test)]
mod tests {
    use polars::prelude::{DataFrame, NamedFrom, Series};

    use super::*;
    use crate::dataset::Dataset;
    use crate::models::{
        BaggingRegressor, Classifier, DecisionTreeClassifier, DecisionTreeRegressor,
        ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        LGBMClassifier, LGBMRegressor, Model, RandomForestClassifier, RandomForestRegressor,
        Regressor, XGBClassifier, XGBRegressor,
        tree::tests::{assert_close, table},
    };

    /// `table()`'s features with a target `w` that rises and falls in `a`, so that a constraint
    /// on it binds, and the class `k`: 1 where `class` is 1, else 0.
    fn wave() -> Dataset {
        let ds: Dataset = table();
        let [a, b, c, class] = ["a", "b", "c", "class"].map(|name| ds.to_list(name));
        let w: Vec<f64> = (0..400)
            .map(|i| (a[i] / 12.0).sin() * 8.0 + b[i] * 0.7 - c[i] + (i * 29 % 13) as f64 * 0.3)
            .collect();
        let k: Vec<i64> = class.iter().map(|class| i64::from(*class == 1.0)).collect();
        Dataset::new(
            polars::df!("a" => a, "b" => b, "c" => c, "w" => w, "k" => k).unwrap(),
            "",
        )
    }

    /// The features and the target `w`; `with_missing`: every third `a` is missing.
    fn numbers(with_missing: bool) -> Dataset {
        let ds: Dataset = wave().drop(&["k"]);
        if !with_missing {
            return ds;
        }
        let a: Vec<Option<f64>> = ds
            .to_list("a")
            .into_iter()
            .enumerate()
            .map(|(i, a)| (i % 3 != 0).then_some(a))
            .collect();
        let mut frame: DataFrame = ds.dataframe.clone();
        frame
            .with_column(Series::new("a".into(), a).into())
            .unwrap();
        Dataset::new(frame, "")
    }

    fn classes() -> Dataset {
        wave().drop(&["w"])
    }

    const ROWS: [usize; 6] = [0, 1, 2, 57, 133, 399];

    /// The library's predictions for [`ROWS`] (analysis: DecisionTree*, HistGradientBoosting*,
    /// XGBoost 3.4.1 and LightGBM 4.7 on the same rows).
    #[track_caller]
    fn agrees(mut model: impl Regressor, ds: &Dataset, want: [f64; 6], eps: f64) {
        model.fit(ds, "w");
        let got: Series = model.predict(ds);
        assert_close(
            &ROWS.map(|row| got.f64().unwrap().get(row).unwrap()),
            &want,
            eps,
        );
    }

    #[track_caller]
    fn agrees_on_shares(mut model: impl Classifier, want: [f64; 6], eps: f64) {
        let ds: Dataset = classes();
        model.fit(&ds, "k");
        let got: Vec<f64> = model.predict_proba(&ds).to_list("1");
        assert_close(&ROWS.map(|row| got[row]), &want, eps);
    }

    const MONO: [(&str, i32); 2] = [("a", 1), ("c", -1)];

    #[test]
    fn monotonic_trees_match_scikit_learn() {
        let (ds, tree) = (numbers(false), || {
            DecisionTreeRegressor::new().min_samples_leaf(5)
        });
        agrees(
            tree().max_depth(4).monotonic_cst(&MONO),
            &ds,
            [
                1.6523250172865298,
                -1.3834103991213693,
                1.6523250172865298,
                11.284095866108357,
                9.326057895582894,
                11.284095866108357,
            ],
            1e-12,
        );
        agrees(
            tree().max_depth(4).monotonic_cst(&[("a", -1), ("b", 1)]),
            &ds,
            [
                6.0253096919798415,
                4.024575646810474,
                3.407090606451505,
                6.035929165589748,
                9.91275028455619,
                15.133549092999479,
            ],
            1e-12,
        );
        agrees(
            tree().monotonic_cst(&MONO),
            &ds,
            [
                1.4419640055383354,
                -0.5176109574703073,
                2.3705364201593677,
                11.284095866108357,
                9.858430304843958,
                11.284095866108357,
            ],
            1e-12,
        );
        agrees(
            tree().monotonic_cst(&[("a", -1), ("b", 1)]),
            &ds,
            [
                6.0253096919798415,
                3.475995591242388,
                3.407090606451505,
                6.0253096919798415,
                9.91275028455619,
                17.075897121316267,
            ],
            1e-12,
        );
        agrees(
            tree().max_leaf_nodes(12).monotonic_cst(&MONO),
            &ds,
            [
                1.65232501728653,
                -1.3834103991213693,
                1.65232501728653,
                12.410856900670911,
                9.326057895582894,
                11.284095866108357,
            ],
            1e-12,
        );
        agrees(
            tree().max_depth(5).monotonic_cst(&MONO),
            &numbers(true),
            [
                1.9564558957913876,
                0.645745200261077,
                3.594795125619477,
                8.02021221329334,
                9.255233906983019,
                12.225885029912924,
            ],
            1e-12,
        );
        let tree = |criterion: &str| {
            DecisionTreeClassifier::new()
                .criterion(criterion)
                .max_depth(5)
                .min_samples_leaf(5)
                .monotonic_cst(&[("a", 1), ("b", -1)])
        };
        agrees_on_shares(
            tree("gini"),
            [
                0.25,
                0.40431769722814503,
                0.4387939958592133,
                0.4390243902439024,
                0.4387939958592133,
                0.2978219696969697,
            ],
            1e-12,
        );
        agrees_on_shares(
            tree("entropy"),
            [
                0.25,
                0.5697674418604651,
                0.43352618945036014,
                0.4571428571428572,
                0.43352618945036014,
                0.2978219696969697,
            ],
            1e-12,
        );
    }

    #[test]
    fn constrained_boosting_matches_scikit_learn() {
        let boost = || {
            HistGradientBoostingRegressor::new()
                .max_iter(20)
                .early_stopping(false)
        };
        let ds: Dataset = numbers(false);
        agrees(
            boost().monotonic_cst(&MONO),
            &ds,
            [
                2.891844506598492,
                -0.05237643061826333,
                3.912202050928779,
                11.858556423861847,
                8.811394695622754,
                11.01566165447416,
            ],
            1e-6,
        );
        agrees(
            boost()
                .monotonic_cst(&[("a", -1), ("b", 1)])
                .l2_regularization(1.5),
            &ds,
            [
                6.857090180242832,
                -0.10050040153405014,
                3.119440478183926,
                5.178658651886277,
                7.813238162547143,
                14.872143626418671,
            ],
            1e-6,
        );
        agrees(
            boost().monotonic_cst(&MONO),
            &numbers(true),
            [
                2.752748990770911,
                0.46411195120824905,
                4.805905406294838,
                8.029620152141732,
                9.135014937682978,
                11.827452630140243,
            ],
            1e-6,
        );
        agrees(
            boost().interaction_cst(vec![vec!["a", "b"]]),
            &ds,
            [
                5.375288222208686,
                1.192102247868024,
                1.2668368655539597,
                11.297219532904524,
                7.174949403488155,
                14.798990168173257,
            ],
            1e-6,
        );
        agrees(
            boost().interaction_cst("no_interactions"),
            &ds,
            [
                3.9151687850328467,
                2.2431920534359175,
                3.15282833569806,
                10.427409657659958,
                6.270954140309051,
                14.003993037026286,
            ],
            1e-6,
        );
        agrees(
            boost().interaction_cst("pairwise"),
            &ds,
            [
                4.456875769243947,
                0.38028279695866624,
                1.9440361866869176,
                11.80078031800455,
                7.132382922353657,
                15.783524966455191,
            ],
            1e-6,
        );
        agrees(
            boost()
                .interaction_cst(vec![vec!["a", "b"], vec!["b", "c"]])
                .monotonic_cst(&MONO),
            &ds,
            [
                1.7527613292268525,
                0.8961033172971675,
                3.4307995955688364,
                11.737203187720352,
                8.590443528087613,
                10.847852532200045,
            ],
            1e-6,
        );
        let model = HistGradientBoostingClassifier::new()
            .max_iter(20)
            .early_stopping(false);
        agrees_on_shares(
            model.monotonic_cst(&[("a", 1), ("b", -1)]),
            [
                0.22829175432777984,
                0.38167639502771694,
                0.4587956420133356,
                0.37970766883932944,
                0.37546337622827763,
                0.3196600637031804,
            ],
            1e-6,
        );
        // A categorical feature beside a constrained one: its sides stay inside the bounds.
        let c: Vec<&str> = ds
            .to_list("c")
            .into_iter()
            .map(|c| ["p", "q", "r", "s", "t", "u", "v"][c as usize])
            .collect();
        let mut frame: DataFrame = ds.dataframe.clone();
        frame
            .with_column(Series::new("c".into(), c).into())
            .unwrap();
        agrees(
            boost().monotonic_cst(&[("a", 1)]),
            &Dataset::new(frame, ""),
            [
                2.927947350841648,
                0.30501551235073776,
                4.19771688558466,
                12.361461659401261,
                8.82769112784288,
                10.899209680106395,
            ],
            1e-6,
        );
    }

    #[test]
    fn constrained_boosting_matches_xgboost() {
        let boost = || XGBRegressor::new().n_estimators(20).max_depth(4);
        let ds: Dataset = numbers(false);
        agrees(
            boost().monotone_constraints(&MONO),
            &ds,
            [
                0.9096425175666809,
                -0.985531210899353,
                3.588670015335083,
                12.559623718261719,
                10.693744659423828,
                13.788744926452637,
            ],
            1e-5,
        );
        let leaves = boost()
            .max_leaves(8)
            .grow_policy("lossguide")
            .reg_alpha(0.5);
        agrees(
            leaves.monotone_constraints(&[("a", -1), ("b", 1)]),
            &ds,
            [
                6.763541221618652,
                -0.6059463024139404,
                2.622586250305176,
                5.344974994659424,
                8.829355239868164,
                19.402677536010742,
            ],
            1e-5,
        );
        agrees(
            boost().monotone_constraints(&MONO),
            &numbers(true),
            [
                1.9615305662155151,
                -0.30060428380966187,
                3.916938304901123,
                8.832586288452148,
                10.215463638305664,
                15.025460243225098,
            ],
            1e-5,
        );
        agrees(
            boost().interaction_constraints(vec![vec!["a", "b"]]),
            &ds,
            [
                1.6203076839447021,
                -0.3389316201210022,
                1.3652669191360474,
                12.71252727508545,
                6.538337230682373,
                19.080581665039062,
            ],
            1e-5,
        );
        let both = boost().interaction_constraints(vec![vec!["a", "b"], vec!["b", "c"]]);
        agrees(
            both.monotone_constraints(&[("a", 1)]),
            &ds,
            [
                1.149035096168518,
                -0.42167040705680847,
                3.8951117992401123,
                12.271366119384766,
                10.136874198913574,
                12.680743217468262,
            ],
            1e-5,
        );
        let model = XGBClassifier::new().n_estimators(20).max_depth(3);
        agrees_on_shares(
            model.monotone_constraints(&[("a", 1), ("b", -1)]),
            [
                0.2121172994375229,
                0.4578791558742523,
                0.4495798647403717,
                0.4578791558742523,
                0.4598101079463959,
                0.2670094668865204,
            ],
            1e-6,
        );
    }

    #[test]
    fn constrained_boosting_matches_lightgbm() {
        let boost = || {
            LGBMRegressor::new()
                .n_estimators(20)
                .min_child_samples(5)
                .num_leaves(12)
                .min_data_in_bin(1)
        };
        let ds: Dataset = numbers(false);
        agrees(
            boost().monotone_constraints(&MONO),
            &ds,
            [
                3.073472286355924,
                0.01302693423504167,
                3.949814612966488,
                12.101373508352353,
                9.087186140845626,
                11.302138408998923,
            ],
            1e-6,
        );
        agrees(
            boost()
                .monotone_constraints(&[("a", -1), ("b", 1)])
                .reg_alpha(0.5)
                .reg_lambda(1.0),
            &ds,
            [
                6.364189868180701,
                0.25325051461883846,
                2.8749738581957174,
                5.574931224458419,
                7.701615352035888,
                15.191622322255725,
            ],
            1e-6,
        );
        agrees(
            boost().monotone_constraints(&MONO),
            &numbers(true),
            [
                2.7666187746607176,
                0.917928357046661,
                4.130538111245514,
                8.075585107816885,
                8.88423020796855,
                12.48857654562748,
            ],
            1e-6,
        );
        // LightGBM never splits on `c`, which no group names.
        agrees(
            boost().interaction_constraints(vec![vec!["a", "b"]]),
            &ds,
            [
                1.6229733932417005,
                0.08205984993387042,
                -0.2201500443663137,
                12.929685365887083,
                5.839656930542567,
                14.309033067385114,
            ],
            1e-6,
        );
        let both = boost().interaction_constraints(vec![vec!["a", "b"], vec!["b", "c"]]);
        agrees(
            both.monotone_constraints(&MONO),
            &ds,
            [
                1.959344296035912,
                0.7829113746396167,
                3.6579080952315213,
                10.501540931998134,
                8.896336626800718,
                11.333983348503676,
            ],
            1e-6,
        );
        let model = LGBMClassifier::new()
            .n_estimators(20)
            .min_child_samples(5)
            .num_leaves(8)
            .min_data_in_bin(1);
        agrees_on_shares(
            model.monotone_constraints(&[("a", 1), ("b", -1)]),
            [
                0.17471552931564532,
                0.4365792099693623,
                0.44066620377331445,
                0.4375341068955685,
                0.4389818839142232,
                0.3644760474467313,
            ],
            1e-6,
        );
    }

    /// `values` rows of the features with `a` from 0 to 100, the others fixed.
    fn sweep(b: f64, c: f64) -> Dataset {
        let a: Vec<f64> = (0..=400).map(|i| f64::from(i) / 4.0).collect();
        Dataset::new(
            polars::df!("a" => &a, "b" => vec![b; a.len()], "c" => vec![c; a.len()]).unwrap(),
            "",
        )
    }

    #[test]
    fn a_constrained_prediction_never_turns() {
        let ds: Dataset = numbers(false);
        let rises = |mut model: Box<dyn Regressor>, sign: f64| {
            model.fit(&ds, "w");
            for (b, c) in [(0.0, 0.0), (8.0, 3.0), (16.0, 6.0)] {
                let out: Series = model.predict(&sweep(b, c));
                let out: Vec<f64> = out.f64().unwrap().into_no_null_iter().collect();
                // A sum of leaves rounds: 1e-9 is no turn.
                assert!(
                    out.windows(2).all(|w| (w[1] - w[0]) * sign >= -1e-9),
                    "{} at b={b} c={c}",
                    model.name()
                );
            }
        };
        for (sign, up) in [(1.0, 1), (-1.0, -1)] {
            let signs: [(&str, i32); 1] = [("a", up)];
            rises(
                Box::new(DecisionTreeRegressor::new().monotonic_cst(&signs)),
                sign,
            );
            rises(
                Box::new(
                    RandomForestRegressor::new()
                        .n_estimators(8)
                        .monotonic_cst(&signs),
                ),
                sign,
            );
            rises(
                Box::new(
                    ExtraTreesRegressor::new()
                        .n_estimators(8)
                        .monotonic_cst(&signs),
                ),
                sign,
            );
            rises(
                Box::new(HistGradientBoostingRegressor::new().monotonic_cst(&signs)),
                sign,
            );
            rises(
                Box::new(XGBRegressor::new().monotone_constraints(&signs)),
                sign,
            );
            rises(
                Box::new(LGBMRegressor::new().monotone_constraints(&signs)),
                sign,
            );
        }
    }

    #[test]
    fn a_constraint_that_cannot_hold_is_refused() {
        let ds: Dataset = numbers(false);
        let fails = |mut model: Box<dyn Model>, ds: &Dataset, target: &str, part: &str| {
            let error: String = model.try_fit(ds, target).unwrap_err().to_string();
            assert!(error.contains(part), "{error}");
        };
        let boost = HistGradientBoostingRegressor::new;
        fails(
            Box::new(boost().monotonic_cst(&[("aa", 1)])),
            &ds,
            "w",
            "aa",
        );
        // A sign of 0 names a feature too (every sign 0 skipped the names, typos and all).
        fails(
            Box::new(boost().monotonic_cst(&[("aa", 0)])),
            &ds,
            "w",
            "aa",
        );
        fails(
            Box::new(boost().monotonic_cst(&[("w", 1)])),
            &ds,
            "w",
            "monotonic_cst",
        );
        fails(
            Box::new(
                boost()
                    .monotonic_cst(&[("a", 1)])
                    .categorical_features(&["a"]),
            ),
            &ds,
            "w",
            "no order",
        );
        fails(
            Box::new(boost().interaction_cst(vec![vec!["a", "zz"]])),
            &ds,
            "w",
            "zz",
        );
        // A column `fit` leaves out was reported as not found.
        let ids: Vec<i64> = (0..ds.height() as i64).collect();
        let keyed: Dataset = Dataset::new(
            polars::df!("id" => ids, "a" => ds.to_list("a"), "w" => ds.to_list("w")).unwrap(),
            "",
        );
        fails(
            Box::new(boost().monotonic_cst(&[("id", 1)])),
            &keyed,
            "w",
            "id (the features are a) is not valid",
        );
        fails(
            Box::new(boost().monotonic_cst(&[("id", 1)])),
            &keyed,
            "w",
            "set_role",
        );
        fails(
            Box::new(
                LGBMRegressor::new()
                    .objective("regression_l1")
                    .monotone_constraints(&[("a", 1)]),
            ),
            &ds,
            "w",
            "LightGBM refuses",
        );
        let three: Dataset = table().drop(&["y"]);
        fails(
            Box::new(HistGradientBoostingClassifier::new().monotonic_cst(&[("a", 1)])),
            &three,
            "class",
            "two classes",
        );
        fails(
            Box::new(DecisionTreeClassifier::new().monotonic_cst(&[("a", 1)])),
            &three,
            "class",
            "two classes",
        );
        // XGBoost and LightGBM constrain each class's score, so they take three classes.
        LGBMClassifier::new()
            .n_estimators(2)
            .monotone_constraints(&[("a", 1)])
            .try_fit(&three, "class")
            .unwrap();
        for bad in [2, -2, 300] {
            assert!(check_signs("monotonic_cst", &signs_of(&[("a", bad)])).is_err());
        }
        assert!(check_interactions("interaction_cst", &"pair".into(), true).is_err());
        assert!(check_interactions("interaction_constraints", &"pairwise".into(), false).is_err());
        // The settings read back, and stay out of the JSON while they are not set.
        let model = boost()
            .monotonic_cst(&MONO)
            .interaction_cst(vec![vec!["a", "b"]]);
        let mut again = boost();
        again.try_set_params(model.params()).unwrap();
        assert_eq!(again.params(), model.params());
        for plain in [
            boost().params(),
            DecisionTreeRegressor::new().params(),
            XGBRegressor::new().params(),
        ] {
            assert!(
                !plain.to_string().contains("mono") && !plain.to_string().contains("interaction")
            );
        }
    }

    #[test]
    fn a_warm_start_ends_where_a_cold_fit_does() {
        let (ds, kinds) = (numbers(false), classes());
        macro_rules! same {
            ($cold:expr, $count:ident, $ds:expr, $target:literal, $small:literal, $large:literal) => {{
                let mut cold = $cold.$count($large);
                cold.fit($ds, $target);
                let mut warm = $cold.warm_start(true).$count($small);
                warm.fit($ds, $target);
                let first = warm.estimators_.len();
                warm = warm.$count($large);
                warm.fit($ds, $target);
                assert!(first < warm.estimators_.len());
                let mut bytes: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
                cold.write_weights(&mut bytes[0]).unwrap();
                warm.write_weights(&mut bytes[1]).unwrap();
                assert!(bytes[0] == bytes[1], "{}: other trees", cold.name());
                // Fewer than it has is an error, and a copy for a fold starts cold.
                assert!(warm.clone().$count($small).try_fit($ds, $target).is_err());
                warm.forget();
                assert!(warm.estimators_.is_empty());
            }};
        }
        same!(
            RandomForestRegressor::new().oob_score(true),
            n_estimators,
            &ds,
            "w",
            20,
            30
        );
        same!(
            RandomForestClassifier::new(),
            n_estimators,
            &kinds,
            "k",
            3,
            9
        );
        same!(ExtraTreesRegressor::new(), n_estimators, &ds, "w", 3, 9);
        same!(
            BaggingRegressor::new(DecisionTreeRegressor::new()),
            n_estimators,
            &ds,
            "w",
            3,
            9
        );
        same!(
            HistGradientBoostingRegressor::new(),
            max_iter,
            &ds,
            "w",
            7,
            30
        );
        same!(
            HistGradientBoostingRegressor::new()
                .subsample(0.5)
                .max_features(0.7),
            max_iter,
            &ds,
            "w",
            7,
            30
        );
        same!(
            HistGradientBoostingRegressor::new()
                .early_stopping(true)
                .n_iter_no_change(100),
            max_iter,
            &ds,
            "w",
            7,
            30
        );
        same!(
            HistGradientBoostingClassifier::new(),
            max_iter,
            &table().drop(&["y"]),
            "class",
            4,
            12
        );
        // What the cache keeps beside the trees is the same too.
        let fit = |rounds: &[usize]| {
            let mut model = HistGradientBoostingRegressor::new()
                .early_stopping(true)
                .warm_start(true);
            for n in rounds {
                model = model.max_iter(*n);
                model.fit(&ds, "w");
            }
            model
        };
        let (cold, warm) = (fit(&[15]), fit(&[5, 15]));
        assert_eq!(
            (&cold.train_score_, &cold.validation_score_, cold.n_iter_),
            (&warm.train_score_, &warm.validation_score_, warm.n_iter_)
        );
        assert_close(
            &warm.feature_importances_,
            &cold.feature_importances_,
            1e-12,
        );
        // Other features are no start.
        assert!(
            fit(&[5])
                .max_iter(9)
                .try_fit(&ds.drop(&["c"]), "w")
                .is_err()
        );
    }
}
