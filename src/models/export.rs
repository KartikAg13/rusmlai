//! Boosted models in their library's own file formats, which Python reads: XGBoost's JSON
//! model (`xgboost.Booster().load_model`, `XGBRegressor().load_model`) and LightGBM's text
//! model (`lightgbm.Booster(model_file=...)`). Each tree is written as it is, its leaves
//! already scaled by the learning rate, so the library predicts what rusmlai predicts.

use std::{collections::HashSet, fmt::Write as _, fs, path::Path};

use indexmap::IndexSet;
use polars::prelude::DataType;
use serde_json::{Value, json};

use crate::{
    metadata::utils::{at_path, print_saved},
    models::{ModelError, hist::Categories, tree::Tree},
};

/// The error of a model the file format can't hold.
fn unsupported(format: &str, reason: &'static str) -> ModelError {
    ModelError::InvalidSetting {
        setting: "save_model",
        value: format.into(),
        expected: reason,
    }
}

/// The categories of each feature, `None` for a number. (These models take text columns alone as
/// categories; one with no value in `fit` has none.)
fn categories_of(categories: &[Option<Categories>], features: usize) -> Vec<Option<&[String]>> {
    let of = |f: usize| match categories.get(f)?.as_ref()? {
        Categories::Text(names) => Some(names.as_slice()),
        Categories::Numbers(_) => Some(&[][..]),
    };
    (0..features).map(of).collect()
}

/// The codes, among `count` categories, that go to one side of a categorical split.
fn side(tree: &Tree, node: usize, count: usize, left: bool) -> Vec<u32> {
    let set: Vec<u32> = tree.left_categories(node).unwrap_or_default();
    (0..count as u32)
        .filter(|code| set.contains(code) == left)
        .collect()
}

/// What XGBoost needs to know of a fitted model.
pub(crate) struct XgbModel<'a> {
    pub trees: &'a [Tree],
    /// The start of every score, in margin space: one per class for more than two classes.
    pub baseline: &'a [f64],
    pub names: &'a [String],
    /// Whether Python gives the model a table with these names, not an array.
    pub named: bool,
    pub categories: &'a [Option<Categories>],
    pub objective: &'a str,
    /// The model's settings as `params()` gives them, for the objective's own settings.
    pub settings: Value,
}

/// XGBoost's JSON model file (format of xgboost 3.x).
pub(crate) fn xgboost_json(m: &XgbModel, path: &Path) -> Result<(), ModelError> {
    // JSON has no infinity, but XGBoost's reader (and Python's) takes the word.
    let text: String =
        serde_json::to_string(&xgboost_model(m)?)?.replace("\"\\u0001Infinity\"", "Infinity");
    fs::write(path, text).map_err(|e| at_path(e, "write", path))?;
    print_saved(path);
    Ok(())
}

/// The bytes of a pickled `xgboost.Booster`: the model and a configuration in UBJSON. The
/// configuration holds the training settings, which a loaded model does not read; without one, or
/// without a version in it, XGBoost warns of a file of an older release.
pub(crate) fn xgboost_state(m: &XgbModel) -> Result<Vec<u8>, ModelError> {
    let model: Value = xgboost_model(m)?;
    let config: Value = json!({"version": model["version"], "learner": {
        "generic_param": {"rng_state": "0"}, "learner_train_param": {}, "metrics": [], "objective": model["learner"]["objective"],
        "gradient_booster": {"name": "gbtree", "gbtree_train_param": {}, "tree_train_param": {}, "specified_updater": false, "updater": []},
    }});
    let mut out: Vec<u8> = Vec::new();
    ubjson(&json!({"Config": config, "Model": model}), &mut out);
    Ok(out)
}

/// `value` in UBJSON, as XGBoost reads it: whole numbers of 64 bits and float32.
fn ubjson(value: &Value, out: &mut Vec<u8>) {
    let text = |s: &str, out: &mut Vec<u8>| {
        out.push(b'L');
        out.extend((s.len() as i64).to_be_bytes());
        out.extend(s.bytes());
    };
    match value {
        Value::Null => out.push(b'Z'),
        Value::Bool(yes) => out.push(if *yes { b'T' } else { b'F' }),
        Value::Number(n) => match n.as_i64() {
            Some(n) => {
                out.push(b'L');
                out.extend(n.to_be_bytes());
            }
            None => {
                out.push(b'd');
                out.extend((n.as_f64().unwrap_or(f64::NAN) as f32).to_be_bytes());
            }
        },
        Value::String(s) if s == "\u{1}Infinity" => {
            out.push(b'd');
            out.extend(f32::INFINITY.to_be_bytes());
        }
        Value::String(s) => {
            out.push(b'S');
            text(s, out);
        }
        Value::Array(items) => {
            out.push(b'[');
            items.iter().for_each(|item| ubjson(item, out));
            out.push(b']');
        }
        Value::Object(fields) => {
            out.push(b'{');
            for (key, value) in fields {
                text(key, out);
                ubjson(value, out);
            }
            out.push(b'}');
        }
    }
}

/// XGBoost's model as JSON. `base_score` is written in XGBoost's output space: a probability for
/// `binary:logistic`, exp of the margin for the log links.
fn xgboost_model(m: &XgbModel) -> Result<Value, ModelError> {
    let k: usize = m.baseline.len();
    let known: Vec<Option<&[String]>> = categories_of(m.categories, m.names.len());
    // XGBoost's own encoding of the categories, so its Python side finds the code of a pandas
    // category by its name, in any order. Text is its bytes, one after the other.
    let (mut encoded, mut segments, mut sorted): (Vec<Value>, Vec<usize>, Vec<usize>) =
        (Vec::new(), vec![0], Vec::new());
    for names in &known {
        let names: &[String] = names.unwrap_or_default();
        segments.push(sorted.len() + names.len());
        sorted.extend(0..names.len());
        let ends = names.iter().scan(0, |end, name| {
            *end += name.len();
            Some(*end)
        });
        let offsets: Vec<usize> = if names.is_empty() {
            Vec::new()
        } else {
            [0].into_iter().chain(ends).collect()
        };
        encoded.push(json!({"offsets": offsets, "values": names.concat().bytes().map(|b| b as i8).collect::<Vec<i8>>()}));
    }
    let counts: Vec<usize> = known
        .iter()
        .map(|names| names.map_or(0, <[String]>::len))
        .collect();
    let objective: &str = match (m.objective, k) {
        // A softmax model says so, as XGBoost's own file does: its `predict` gives class ids.
        ("multi:softmax", _) => "multi:softmax",
        ("multi:softprob", _) | (_, 3..) => "multi:softprob",
        (name, _) => name,
    };
    let output = |margin: f64| -> f64 {
        match objective {
            "binary:logistic" => 1.0 / (1.0 + (-margin).exp()),
            "count:poisson" | "reg:gamma" | "reg:tweedie" => margin.exp(),
            _ => margin,
        }
    };
    // XGBoost reads its start as float32: 1e39 was written "[inf]", which it can't parse; and a
    // log link's start must stay above 0 there (1e-50 was written "[0E0]", which it refuses).
    let log_link: bool = matches!(objective, "count:poisson" | "reg:gamma" | "reg:tweedie");
    if let Some(start) = m
        .baseline
        .iter()
        .map(|b| output(*b))
        .find(|v| !(*v as f32).is_finite() || (log_link && *v as f32 <= 0.0))
    {
        return Err(ModelError::InvalidSetting {
            setting: "base_score",
            value: start.to_string(),
            expected: "a start XGBoost's float32 holds, within ±3.4e38 (above 1e-45 for a log link)",
        });
    }
    // Its leaves are float32 too: a past-range value would be written "null".
    if let Some(leaf) = m
        .trees
        .iter()
        .flat_map(|t| t.value().iter())
        .find(|v| !(**v as f32).is_finite())
    {
        return Err(ModelError::InvalidSetting {
            setting: "target",
            value: leaf.to_string(),
            expected: "leaf values XGBoost's float32 holds, within ±3.4e38",
        });
    }
    let base: Vec<String> = m
        .baseline
        .iter()
        .map(|b| format!("{:E}", output(*b) as f32))
        .collect();
    let trees: Vec<Value> = m
        .trees
        .iter()
        .enumerate()
        .map(|(id, tree)| xgb_tree(tree, id, &counts))
        .collect();
    // The model's own value of a setting, or XGBoost's default when it has none.
    let setting =
        |name: &str, default: f64| m.settings[name].as_f64().unwrap_or(default).to_string();
    let objective_json: Value = match objective {
        "multi:softprob" | "multi:softmax" => {
            json!({"name": objective, "softmax_multiclass_param": {"num_class": k.to_string()}})
        }
        "count:poisson" => {
            json!({"name": objective, "poisson_regression_param": {"max_delta_step": setting("max_delta_step", 0.7)}})
        }
        "reg:tweedie" => {
            json!({"name": objective, "tweedie_regression_param": {"tweedie_variance_power": setting("tweedie_variance_power", 1.5)}})
        }
        "reg:pseudohubererror" => {
            json!({"name": objective, "pseudo_huber_param": {"huber_slope": setting("huber_slope", 1.0)}})
        }
        "reg:quantileerror" => {
            json!({"name": objective, "quantile_loss_param": {"quantile_alpha": format!("[{}]", setting("quantile_alpha", 0.5))}})
        }
        "rank:ndcg" | "rank:pairwise" => {
            let on = |name: &str| {
                if m.settings[name] == json!(false) {
                    "0"
                } else {
                    "1"
                }
            };
            json!({"name": objective, "lambdarank_param": {
                "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": setting("lambdarank_num_pair_per_sample", 32.0),
                "lambdarank_normalization": on("lambdarank_normalization"), "lambdarank_score_normalization": on("lambdarank_score_normalization"),
                "ndcg_exp_gain": on("ndcg_exp_gain"), "lambdarank_unbiased": "0", "lambdarank_bias_norm": "1",
            }})
        }
        _ => {
            json!({"name": objective, "reg_loss_param": {"scale_pos_weight": setting("scale_pos_weight", 1.0)}})
        }
    };
    Ok(json!({
        "learner": {
            "attributes": {},
            "feature_names": if m.named { m.names } else { &[] },
            "feature_types": known.iter().filter(|_| m.named).map(|names| if names.is_some() { "c" } else { "float" }).collect::<Vec<&str>>(),
            "gradient_booster": {
                "model": {
                    "cats": match sorted.is_empty() {
                        true => json!({"enc": [], "feature_segments": [], "sorted_idx": []}),
                        false => json!({"enc": encoded, "feature_segments": segments, "sorted_idx": sorted}),
                    },
                    "gbtree_model_param": {"num_parallel_tree": "1", "num_trees": m.trees.len().to_string()},
                    "iteration_indptr": (0..=m.trees.len() / k).map(|r| r * k).collect::<Vec<usize>>(),
                    "tree_info": (0..m.trees.len()).map(|t| if k > 1 { t % k } else { 0 }).collect::<Vec<usize>>(),
                    "trees": trees,
                },
                "name": "gbtree",
            },
            "learner_model_param": {
                "base_score": format!("[{}]", base.join(",")),
                "boost_from_average": "1",
                "num_class": if k > 1 { k.to_string() } else { "0".into() },
                "num_feature": m.names.len().to_string(),
                "num_target": "1",
            },
            "objective": objective_json,
        },
        "version": [3, 4, 1],
    }))
}

/// One tree as XGBoost's parallel arrays, in rusmlai's node order (XGBoost reads any order
/// whose parents and children agree). A row goes left in XGBoost when its value is below
/// `split_conditions`: rusmlai's "at most the threshold" is "below the next float up". At a
/// categorical split the categories listed go right. `counts` is the categories per feature.
fn xgb_tree(tree: &Tree, id: usize, counts: &[usize]) -> Value {
    let (mut listed, mut nodes, mut starts, mut sizes): (
        Vec<u32>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    ) = Default::default();
    let n: usize = tree.node_count();
    let (feature, threshold, right, missing_left) = (
        tree.feature(),
        tree.threshold(),
        tree.children_right(),
        tree.missing_go_to_left(),
    );
    let mut left_children: Vec<i64> = vec![-1; n];
    let mut right_children: Vec<i64> = vec![-1; n];
    let mut parents: Vec<i64> = vec![2_147_483_647; n];
    let mut conditions: Vec<Value> = vec![json!(0.0f32); n];
    let mut weights: Vec<f32> = vec![0.0; n];
    let mut split_indices: Vec<i64> = vec![0; n];
    let mut default_left: Vec<u8> = vec![0; n];
    for i in 0..n {
        if feature[i] < 0 {
            conditions[i] = json!(tree.value()[i] as f32);
            weights[i] = tree.value()[i] as f32;
            continue;
        }
        let (l, r): (usize, usize) = (i + 1, right[i] as usize);
        (left_children[i], right_children[i]) = (l as i64, r as i64);
        (parents[l], parents[r]) = (i as i64, i as i64);
        // A split that sends every value left (threshold f64::MAX) would be "below +inf",
        // which JSON can't hold: below f32::MAX routes every value the same way.
        // An XGBoost threshold is one float64 below the right side's smallest value, so its
        // next float is that value: `x < condition` in float32 parts the rows the same way.
        // Past f32::MAX: `x < Infinity`, so f32::MAX itself goes left, as in rusmlai (a clamp
        // to f32::MAX sent it right, with the missing values).
        conditions[i] = match threshold[i].next_up() as f32 {
            _ if tree.is_categorical_at(i) => {
                let goes_right: Vec<u32> = side(tree, i, counts[feature[i] as usize], false);
                nodes.push(i);
                starts.push(listed.len());
                sizes.push(goes_right.len());
                listed.extend(goes_right);
                json!(0.0f32)
            }
            c if c == f32::INFINITY => json!("\u{1}Infinity"),
            c => json!(c.max(f32::MIN)),
        };
        split_indices[i] = i64::from(feature[i]);
        default_left[i] = missing_left[i];
    }
    json!({
        "base_weights": weights,
        "categories": listed, "categories_nodes": nodes, "categories_segments": starts, "categories_sizes": sizes,
        "default_left": default_left,
        "id": id,
        "left_children": left_children,
        "loss_changes": vec![0.0; n],
        "parents": parents,
        "right_children": right_children,
        "split_conditions": conditions,
        "split_indices": split_indices,
        "split_type": tree.is_categorical(),
        "sum_hessian": tree.n_node_samples().iter().map(|c| f64::from(*c)).collect::<Vec<f64>>(),
        "tree_param": {"num_deleted": "0", "num_feature": counts.len().to_string(), "num_nodes": n.to_string(), "size_leaf_vector": "1"},
    })
}

/// What LightGBM needs to know of a fitted model.
pub(crate) struct LgbmModel<'a> {
    pub trees: &'a [Tree],
    pub baseline: &'a [f64],
    pub names: &'a [String],
    pub categories: &'a [Option<Categories>],
    /// LightGBM's objective line: `regression`, `binary sigmoid:1`, `multiclass num_class:3`, ...
    pub objective: String,
}

/// LightGBM's text model file.
pub(crate) fn lightgbm_text(m: &LgbmModel, path: &Path) -> Result<(), ModelError> {
    fs::write(path, lightgbm_model(m)?).map_err(|e| at_path(e, "write", path))?;
    print_saved(path);
    Ok(())
}

/// LightGBM's text model (version v4). LightGBM keeps no separate start: it is added to the
/// leaves of each class's first tree, as LightGBM itself does with `boost_from_average`.
pub(crate) fn lightgbm_model(m: &LgbmModel) -> Result<String, ModelError> {
    let k: usize = m.baseline.len();
    let known: Vec<Option<&[String]>> = categories_of(m.categories, m.names.len());
    let counts: Vec<usize> = known
        .iter()
        .map(|names| names.map_or(0, <[String]>::len))
        .collect();
    let mut out: String = String::new();
    // LightGBM's own rules: a space becomes `_`, special JSON characters are refused, and a
    // line break would end the header line.
    let names: Vec<String> = m.names.iter().map(|n| n.replace(' ', "_")).collect();
    let bad =
        |n: &String| n.is_empty() || n.contains(['"', ',', ':', '[', ']', '{', '}', '\n', '\r']);
    let repeated = |i: usize| names[..i].contains(&names[i]);
    if names.iter().any(bad) || (0..names.len()).any(repeated) {
        return Err(unsupported(
            "LightGBM text",
            "feature names without \", , : [ ] { } or line breaks, unique once spaces become _",
        ));
    }
    let _ = write!(
        out,
        "tree\nversion=v4\nnum_class={k}\nnum_tree_per_iteration={k}\nlabel_index=0\nmax_feature_idx={}\nobjective={}\nfeature_names={}\nfeature_infos={}\n\n",
        m.names.len().saturating_sub(1),
        m.objective,
        names.join(" "),
        vec!["none"; m.names.len()].join(" "),
    );
    for (t, tree) in m.trees.iter().enumerate() {
        let start: f64 = if t < k { m.baseline[t % k] } else { 0.0 };
        lgbm_tree(&mut out, t, tree, start, &counts);
    }
    // The categories of each pandas `category` column, in the order of the columns.
    let categories: Vec<&[String]> = known.into_iter().flatten().collect();
    let categories: Value = if categories.is_empty() {
        Value::Null
    } else {
        json!(categories)
    };
    let _ = write!(out, "end of trees\n\npandas_categorical:{categories}\n");
    Ok(out)
}

/// One tree in LightGBM's layout: split nodes numbered 0.. and leaves numbered 0.., both in
/// rusmlai's (depth-first) order, a child written as its split number or as `~leaf`. A
/// missing value goes where rusmlai sends it (`decision_type` 8: NaN is missing, + 2: left).
/// A categorical split (+ 1) lists the categories that go left as bits, and LightGBM sends a
/// missing value right there: a split that keeps it left is written with its sides changed.
fn lgbm_tree(out: &mut String, t: usize, tree: &Tree, start: f64, counts: &[usize]) {
    let n: usize = tree.node_count();
    let (feature, threshold, right, missing_left) = (
        tree.feature(),
        tree.threshold(),
        tree.children_right(),
        tree.missing_go_to_left(),
    );
    let mut place: Vec<i64> = vec![0; n];
    let (mut splits, mut leaves): (i64, i64) = (0, 0);
    for i in 0..n {
        if feature[i] < 0 {
            place[i] = !leaves;
            leaves += 1;
        } else {
            place[i] = splits;
            splits += 1;
        }
    }
    let join = |v: Vec<String>| v.join(" ");
    let split_nodes: Vec<usize> = (0..n).filter(|i| feature[*i] >= 0).collect();
    let categorical: Vec<bool> = (0..n).map(|i| tree.is_categorical_at(i)).collect();
    let changed = |i: usize| categorical[i] && missing_left[i] == 1;
    let (mut ends, mut bits): (Vec<usize>, Vec<u32>) = (vec![0], Vec::new());
    let mut conditions: Vec<String> = Vec::with_capacity(split_nodes.len());
    for i in &split_nodes {
        if !categorical[*i] {
            conditions.push(format!("{:?}", threshold[*i]));
            continue;
        }
        conditions.push((ends.len() - 1).to_string());
        let codes: Vec<u32> = side(tree, *i, counts[feature[*i] as usize], !changed(*i));
        let mut words: Vec<u32> = vec![0; codes.last().map_or(1, |last| *last as usize / 32 + 1)];
        codes
            .iter()
            .for_each(|code| words[*code as usize / 32] |= 1 << (code % 32));
        bits.extend(words);
        ends.push(bits.len());
    }
    let sets: String = match bits.is_empty() {
        true => String::new(),
        false => format!(
            "cat_boundaries={}\ncat_threshold={}\n",
            join(ends.iter().map(usize::to_string).collect()),
            join(bits.iter().map(u32::to_string).collect())
        ),
    };
    let child = |i: usize, left: bool| {
        place[if left != changed(i) {
            i + 1
        } else {
            right[i] as usize
        }]
        .to_string()
    };
    let leaf_nodes: Vec<usize> = (0..n).filter(|i| feature[*i] < 0).collect();
    let counts = |nodes: &[usize]| {
        join(
            nodes
                .iter()
                .map(|i| tree.n_node_samples()[*i].to_string())
                .collect(),
        )
    };
    if split_nodes.is_empty() {
        // A tree of one leaf: LightGBM writes it with num_leaves=1 and its value.
        let _ = write!(
            out,
            "Tree={t}\nnum_leaves=1\nnum_cat=0\nsplit_feature=\nsplit_gain=\nthreshold=\ndecision_type=\nleft_child=\nright_child=\nleaf_value={:?}\nleaf_weight=\nleaf_count=\ninternal_value=\ninternal_weight=\ninternal_count=\nis_linear=0\nshrinkage=1\n\n\n",
            tree.value()[0] + start
        );
        return;
    }
    let _ = write!(
        out,
        "Tree={t}\nnum_leaves={}\nnum_cat={}\nsplit_feature={}\nsplit_gain={}\nthreshold={}\ndecision_type={}\nleft_child={}\nright_child={}\nleaf_value={}\nleaf_weight={}\nleaf_count={}\ninternal_value={}\ninternal_weight={}\ninternal_count={}\n{sets}is_linear=0\nshrinkage=1\n\n\n",
        leaf_nodes.len(),
        ends.len() - 1,
        join(
            split_nodes
                .iter()
                .map(|i| feature[*i].to_string())
                .collect()
        ),
        join(split_nodes.iter().map(|_| "0".to_string()).collect()),
        join(conditions),
        join(
            split_nodes
                .iter()
                .map(|i| if categorical[*i] {
                    "9".into()
                } else {
                    (8 + 2 * u32::from(missing_left[*i])).to_string()
                })
                .collect()
        ),
        join(split_nodes.iter().map(|i| child(*i, true)).collect()),
        join(split_nodes.iter().map(|i| child(*i, false)).collect()),
        join(
            leaf_nodes
                .iter()
                .map(|i| format!("{:?}", tree.value()[*i] + start))
                .collect()
        ),
        counts(&leaf_nodes),
        counts(&leaf_nodes),
        join(split_nodes.iter().map(|_| "0".to_string()).collect()),
        counts(&split_nodes),
        counts(&split_nodes),
    );
}

/// What CatBoost needs to know of a fitted model.
pub(crate) struct CatBoostModel<'a> {
    /// One tree per class and round, the classes' trees of a round alike but for values.
    pub trees: &'a [Tree],
    pub baseline: &'a [f64],
    pub names: &'a [String],
    pub categories: &'a [Option<Categories>],
    /// `"RMSE"`, `"Logloss"` or `"MultiClass"`.
    pub loss: &'a str,
    pub classes: &'a [String],
    /// The type of the labels `fit` saw, so a reload in Python gives them back as that type.
    pub label_type: Option<&'a DataType>,
    /// `nan_mode="Max"`: a missing value counts as above every border.
    pub nan_max: bool,
}

/// CatBoost's JSON model, which `CatBoostRegressor().load_model(path, format="json")` (or
/// `CatBoostClassifier`) reads.
pub(crate) fn catboost_json(m: &CatBoostModel, path: &Path) -> Result<(), ModelError> {
    fs::write(path, serde_json::to_vec(&catboost_model(m)?)?)
        .map_err(|e| at_path(e, "write", path))?;
    print_saved(path);
    Ok(())
}

/// CatBoost's binary model, the bytes a pickled `CatBoostRegressor` holds: what
/// [`catboost_model`] says, as a flatbuffer of its `TModelCore` (catboost/libs/model/flatbuffers).
/// For trees that split on numbers only.
pub(crate) fn catboost_binary(m: &CatBoostModel) -> Result<Vec<u8>, ModelError> {
    let model: Value = catboost_model(m)?;
    let items = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let trees: Vec<Value> = items(&model["oblivious_trees"]);
    // The numbers under `key` of every tree.
    let all = |key: &str| -> Vec<f64> {
        trees
            .iter()
            .flat_map(|tree| items(&tree[key]))
            .filter_map(|v| v.as_f64())
            .collect()
    };
    let int = |value: &Value| value.as_i64().unwrap_or(-1) as i32;
    let sizes: Vec<i32> = trees
        .iter()
        .map(|tree| items(&tree["splits"]).len() as i32)
        .collect();
    let starts: Vec<i32> = sizes
        .iter()
        .scan(0, |next, size| {
            *next += size;
            Some(*next - size)
        })
        .collect();
    let features: Vec<Flat> = (items(&model["features_info"]["float_features"]).iter())
        .map(|f| {
            let borders: Vec<f32> = items(&f["borders"])
                .iter()
                .filter_map(|b| b.as_f64())
                .map(|b| b as f32)
                .collect();
            Flat::Table(vec![
                Some(Flat::Small(1)), // has_nans
                Some(Flat::Small(int(&f["feature_index"]))),
                Some(Flat::Small(int(&f["flat_feature_index"]))),
                Some(Flat::numbers(&borders, f32::to_le_bytes)),
                Some(Flat::text(f["feature_id"].as_str().unwrap_or_default())),
                Some(Flat::Small(if m.nan_max { 2 } else { 1 })), // AsTrue, AsFalse
            ])
        })
        .collect();
    let mut table: Vec<Option<Flat>> = (0..17).map(|_| None).collect();
    table[0] = Some(Flat::Small(m.baseline.len() as i32));
    table[1] = Some(Flat::numbers(
        &trees
            .iter()
            .flat_map(|tree| items(&tree["splits"]))
            .map(|s| int(&s["split_index"]))
            .collect::<Vec<i32>>(),
        i32::to_le_bytes,
    ));
    table[2] = Some(Flat::numbers(&sizes, i32::to_le_bytes));
    table[3] = Some(Flat::numbers(&starts, i32::to_le_bytes));
    table[5] = Some(Flat::List(features));
    table[8] = Some(Flat::numbers(&all("leaf_values"), f64::to_le_bytes));
    table[9] = Some(Flat::numbers(&all("leaf_weights"), f64::to_le_bytes));
    table[16] = Some(Flat::numbers(m.baseline, f64::to_le_bytes));
    let info: Vec<Flat> = (model["model_info"].as_object().into_iter().flatten())
        .map(|(key, value)| {
            Flat::Table(vec![
                Some(Flat::text(key)),
                Some(Flat::text(&value.to_string())),
            ])
        })
        .collect();
    let mut core: Vec<u8> = vec![0; 4];
    let root: usize = Flat::Table(vec![
        Some(Flat::text("FlabuffersModel_v1")),
        Some(Flat::Table(table)),
        Some(Flat::List(info)),
    ])
    .put(&mut core);
    core[..4].copy_from_slice(&(root as u32).to_le_bytes());
    let size: u32 = u32::try_from(core.len())
        .map_err(|_| unsupported("CatBoost's binary format", "a model of less than 4 GB"))?;
    Ok([b"CBM1".as_slice(), &size.to_le_bytes(), &core].concat())
}

/// A value of a [flatbuffer](https://flatbuffers.dev/internals): whole numbers of 4 bytes stand in
/// their table, everything else is pointed at.
enum Flat {
    /// An int, or an enum or bool, whose one byte comes first.
    Small(i32),
    /// Numbers of so many bytes each, or text.
    Numbers(Vec<u8>, usize),
    List(Vec<Flat>),
    /// The fields in the schema's order, `None` for one left at its default.
    Table(Vec<Option<Flat>>),
}

impl Flat {
    fn numbers<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Self {
        Flat::Numbers(values.iter().flat_map(|v| bytes(*v)).collect(), N)
    }

    fn text(text: &str) -> Self {
        Flat::Numbers(text.into(), 1)
    }

    /// Appends the value, then what it points at, and gives its place.
    fn put(self, out: &mut Vec<u8>) -> usize {
        // Zeros until `extra` bytes more end at a multiple of `by`.
        let pad = |out: &mut Vec<u8>, extra: usize, by: usize| {
            out.resize((out.len() + extra).next_multiple_of(by) - extra, 0)
        };
        let (at, slots): (usize, Vec<Option<Flat>>) = match self {
            Flat::Small(value) => {
                out.extend(value.to_le_bytes());
                return out.len() - 4;
            }
            Flat::Numbers(bytes, width) => {
                pad(out, 4, width.max(4));
                let at: usize = out.len();
                out.extend(((bytes.len() / width) as u32).to_le_bytes());
                out.extend(bytes);
                out.push(0); // text ends in one
                return at;
            }
            Flat::List(items) => {
                pad(out, 0, 4);
                out.extend((items.len() as u32).to_le_bytes());
                (out.len() - 4, items.into_iter().map(Some).collect())
            }
            Flat::Table(fields) => {
                // First where each field stands in the table, which starts with the way back here.
                let size: usize = 4 + 2 * fields.len();
                pad(out, size, 4);
                out.extend((size as u16).to_le_bytes());
                out.extend((4 + 4 * fields.len() as u16).to_le_bytes());
                for (i, field) in fields.iter().enumerate() {
                    let place: u16 = if field.is_some() { 4 + 4 * i as u16 } else { 0 };
                    out.extend(place.to_le_bytes());
                }
                out.extend((size as i32).to_le_bytes());
                (out.len() - 4, fields)
            }
        };
        out.resize(at + 4 + 4 * slots.len(), 0);
        for (i, slot) in slots.into_iter().enumerate() {
            let place: usize = at + 4 + 4 * i;
            let bytes: [u8; 4] = match slot {
                None => continue,
                Some(Flat::Small(value)) => value.to_le_bytes(),
                Some(value) => ((value.put(out) - place) as u32).to_le_bytes(),
            };
            out[place..place + 4].copy_from_slice(&bytes);
        }
        at
    }
}

/// CatBoost's JSON model. Each round's trees, alike in their splits, become one symmetric tree
/// with a value per class in each leaf.
fn catboost_model(m: &CatBoostModel) -> Result<Value, ModelError> {
    let k: usize = m.baseline.len();
    // The names of each categorical feature's categories, as Python gives them to CatBoost: text,
    // or a whole number as text.
    let mut categories: Vec<Option<Vec<String>>> = vec![None; m.names.len()];
    for (names, known) in categories.iter_mut().zip(m.categories) {
        *names = match known {
            None => None,
            Some(Categories::Text(names)) => Some(names.clone()),
            Some(Categories::Numbers(values))
                if values.iter().all(|v| v.fract() == 0.0 && v.abs() < 9e15) =>
            {
                Some(values.iter().map(|v| (*v as i64).to_string()).collect())
            }
            Some(Categories::Numbers(_)) => {
                return Err(unsupported(
                    "CatBoost JSON",
                    "categories that are text or whole numbers: CatBoost refuses fractions as categories",
                ));
            }
        };
    }
    // Every round's levels, from the root down the left side.
    let levels = |tree: &Tree| -> Vec<(usize, Cut)> {
        let (feature, threshold, missing_left) =
            (tree.feature(), tree.threshold(), tree.missing_go_to_left());
        let mut out: Vec<(usize, Cut)> = Vec::new();
        let mut at: usize = 0;
        while feature[at] >= 0 {
            // A threshold of ±inf parts the missing values from the rest: a border beyond
            // every value does the same.
            out.push((
                feature[at] as usize,
                match tree.left_categories(at) {
                    None => Cut::Border((threshold[at] as f32).clamp(f32::MIN, f32::MAX)),
                    Some(left) => Cut::Set(left, missing_left[at] == 1),
                },
            ));
            at += 1;
        }
        out
    };
    // A loaded record can hold any tree: each round's must be symmetric with one shape (a
    // deeper right side indexed past the leaves).
    if m.trees.chunks(k).any(|round| {
        round
            .iter()
            .any(|t| t.symmetric().is_none() || levels(t) != levels(&round[0]))
    }) {
        return Err(unsupported(
            "CatBoost JSON",
            "symmetric trees, alike within a round",
        ));
    }
    let mut borders: Vec<Vec<f32>> = vec![Vec::new(); m.names.len()];
    // The different sets each categorical feature is split by, and their places.
    let mut sets: Vec<IndexSet<(Vec<u32>, bool)>> = vec![IndexSet::new(); m.names.len()];
    let rounds: Vec<Vec<(usize, Cut)>> = m.trees.chunks(k).map(|round| levels(&round[0])).collect();
    for (f, cut) in rounds.iter().flatten() {
        match cut {
            Cut::Border(border) if categories[*f].is_none() => {
                if !borders[*f].contains(border) {
                    borders[*f].push(*border);
                }
            }
            Cut::Set(left, missing_left) if categories[*f].is_some() => {
                sets[*f].insert((left.clone(), *missing_left));
            }
            _ => {
                return Err(unsupported(
                    "CatBoost JSON",
                    "trees that split a feature as what it is, a number or categories",
                ));
            }
        }
    }
    borders.iter_mut().for_each(|b| b.sort_by(f32::total_cmp));
    // CatBoost numbers the splits of all the numbers first, then those on categories.
    let mut next: usize = 0;
    let mut place = |count: usize| {
        next += count;
        next - count
    };
    let numbers_at: Vec<usize> = borders.iter().map(|b| place(b.len())).collect();
    let sets_at: Vec<usize> = sets.iter().map(|s| place(s.len())).collect();
    // A feature's place among the features of its kind.
    let (mut numbers, mut texts): (usize, usize) = (0, 0);
    let kind_at: Vec<usize> = categories
        .iter()
        .map(|c| {
            let count: &mut usize = if c.is_some() {
                &mut texts
            } else {
                &mut numbers
            };
            *count += 1;
            *count - 1
        })
        .collect();
    let trees: Vec<Value> = m.trees.chunks(k).zip(&rounds).map(|(round, splits)| {
        let depth: usize = splits.len();
        let mut values: Vec<f64> = vec![0.0; (1 << depth) * k];
        let mut weights: Vec<u32> = vec![0; 1 << depth];
        for (c, tree) in round.iter().enumerate() {
            // Depth first, left first: a leaf's CatBoost index has bit `level` set when the
            // row went right at that level.
            let mut stack: Vec<(usize, usize, usize)> = vec![(0, 0, 0)];
            while let Some((node, level, index)) = stack.pop() {
                if tree.feature()[node] < 0 {
                    values[index * k + c] = tree.value()[node];
                    weights[index] = tree.n_node_samples()[node];
                    continue;
                }
                stack.push((tree.children_right()[node] as usize, level + 1, index | 1 << level));
                stack.push((node + 1, level + 1, index));
            }
        }
        let splits: Vec<Value> = splits.iter().map(|(f, cut)| match cut {
            Cut::Border(border) => {
                let place: usize = borders[*f].iter().position(|b| b == border).unwrap_or(0);
                json!({"border": border, "float_feature_index": kind_at[*f], "split_index": numbers_at[*f] + place, "split_type": "FloatFeature"})
            }
            Cut::Set(left, missing_left) => {
                let place: usize = sets[*f].get_index_of(&(left.clone(), *missing_left)).unwrap_or(0);
                json!({"border": set_border(sets[*f].len()), "ctr_target_border_idx": place, "split_index": sets_at[*f] + place, "split_type": "OnlineCtr"})
            }
        }).collect();
        json!({"leaf_values": values, "leaf_weights": weights, "splits": splits})
    }).collect();
    let features: Vec<Value> = (0..m.names.len()).filter(|f| categories[*f].is_none()).map(|f| json!({
        "borders": borders[f], "feature_id": m.names[f], "feature_index": kind_at[f], "flat_feature_index": f,
        "has_nans": true, "nan_value_treatment": if m.nan_max { "AsTrue" } else { "AsFalse" },
    })).collect();
    let mut features_info: Value = json!({"float_features": features});
    let mut tables: Value = json!({});
    if texts > 0 {
        let (mut listed, mut hashes, mut ctrs): (Vec<Value>, Vec<Value>, Vec<Value>) =
            Default::default();
        for (f, names) in categories.iter().enumerate() {
            let Some(names) = names else { continue };
            listed.push(json!({"feature_id": m.names[f], "feature_index": kind_at[f], "flat_feature_index": f}));
            // CatBoost knows a category by the low 32 bits of its hash.
            let ids: Vec<u32> = names
                .iter()
                .map(|name| city_hash(name.as_bytes()) as u32)
                .collect();
            if ids.iter().collect::<HashSet<&u32>>().len() < ids.len() {
                return Err(unsupported(
                    "CatBoost JSON",
                    "categories CatBoost can tell apart: two of them have one hash there, so rename one",
                ));
            }
            hashes.extend(
                names
                    .iter()
                    .zip(&ids)
                    .map(|(name, id)| json!({"hash": id, "value": name})),
            );
            let sets: &IndexSet<(Vec<u32>, bool)> = &sets[f];
            if sets.is_empty() {
                continue;
            }
            // Its own table of target statistics gives a category's share of each class. Here a
            // "class" is a set of the splits, and a category has rows in the ones that send it
            // right: a share above 0 is right. The last class, no split's, keeps the total above
            // 0 for a category that always goes left. A category the table lacks (unseen, or
            // missing) gets the prior: 0 is left, 1 is right.
            let elements: Value = json!([{"cat_feature_index": kind_at[f], "combination_element": "cat_feature_value"}]);
            let identifier: String = json!({"identifier": elements, "type": "Buckets"}).to_string();
            ctrs.extend(sets.iter().enumerate().map(|(place, (_, missing_left))| json!({
                "borders": [set_border(sets.len())], "ctr_type": "Buckets", "elements": elements, "identifier": identifier,
                "prior_denomerator": 1, "prior_numerator": u8::from(!missing_left), "scale": 1, "shift": 0, "target_border_idx": place,
            })));
            let count: usize = 4 * (sets.len() + 1);
            let mut table: Vec<Value> = Vec::with_capacity(ids.len() * (sets.len() + 2));
            for (code, id) in ids.iter().enumerate() {
                table.push(json!(category_key(*id).to_string()));
                table.extend(sets.iter().map(|(left, _)| {
                    json!(if left.contains(&(code as u32)) {
                        0
                    } else {
                        count
                    })
                }));
                table.push(json!(count));
            }
            tables[identifier] =
                json!({"counter_denominator": 0, "hash_map": table, "hash_stride": sets.len() + 2});
        }
        features_info["categorical_features"] = json!(listed);
        features_info["cat_features_hash"] = json!(hashes);
        features_info["ctrs"] = json!(ctrs);
    }
    let mut info: Value = json!({"params": {"loss_function": {"params": {}, "type": m.loss}}});
    if !m.classes.is_empty() {
        // CatBoost's own label types: 0 and 1 stay integers in Python, not "0" and "1".
        let typed = |kind: &str, label: &String| -> Option<Value> {
            match kind {
                // Past i64::MAX: CatBoost 1.2.10 refuses a label past i64 ("bad class label
                // type: UInteger"), so those labels go as text.
                "Integer" => label.parse::<i64>().map(Value::from).ok(),
                "Float" => label.parse::<f64>().ok().map(Value::from),
                "Boolean" => label.parse::<bool>().ok().map(Value::from),
                _ => Some(Value::from(label.as_str())),
            }
        };
        let kind: &str = match m.label_type {
            Some(t) if t.is_integer() => "Integer",
            Some(t) if t.is_float() => "Float",
            Some(t) if t.is_bool() => "Boolean",
            _ => "String",
        };
        let (kind, names): (&str, Vec<Value>) = match m
            .classes
            .iter()
            .map(|c| typed(kind, c))
            .collect::<Option<Vec<Value>>>()
        {
            Some(names) => (kind, names),
            None => (
                "String",
                m.classes.iter().map(|c| Value::from(c.as_str())).collect(),
            ),
        };
        info["class_params"] = json!({
            "class_label_type": kind, "class_names": names,
            "class_to_label": (0..m.classes.len()).collect::<Vec<usize>>(), "classes_count": 0,
        });
    }
    Ok(json!({
        "ctr_data": tables,
        "features_info": features_info,
        "model_info": info,
        "oblivious_trees": trees,
        "scale_and_bias": [1, m.baseline],
    }))
}

/// How a level of a symmetric tree parts the rows.
#[derive(Clone, PartialEq)]
enum Cut {
    /// Above the border: right.
    Border(f32),
    /// These categories go left, and a missing one too when `true`.
    Set(Vec<u32>, bool),
}

/// Between the share of a category that goes left (1 / count at most) and of one that goes
/// right (count of at most `sets + 1` times it), for the counts of [`catboost_json`].
fn set_border(sets: usize) -> f32 {
    0.5 / (sets + 1) as f32
}

/// The key of a category in a table of target statistics: CatBoost's `CalcHash(0, id)`, with the
/// id read as a signed number.
fn category_key(id: u32) -> u64 {
    const MAGIC: u64 = 0x4906_ba49_4954_cb65;
    MAGIC.wrapping_mul(MAGIC.wrapping_mul(id as i32 as u64))
}

/// CityHash64, version 1, by Geoff Pike and Jyrki Alakuijala (copyright 2011 Google, MIT
/// license): the hash CatBoost knows a category by. Later versions give other numbers.
fn city_hash(s: &[u8]) -> u64 {
    const K0: u64 = 0xc3a5_c85c_97cb_3127;
    const K1: u64 = 0xb492_b66f_be98_f273;
    const K2: u64 = 0x9ae1_6a3b_2f90_404f;
    const K3: u64 = 0xc949_d7c7_509e_6557;
    /// Numbers that wrap around, as C's do.
    type W = std::num::Wrapping<u64>;
    let w = std::num::Wrapping::<u64>;
    let (k0, k1, k2, k3): (W, W, W, W) = (w(K0), w(K1), w(K2), w(K3));
    let n: usize = s.len();
    let word = |at: usize| w(u64::from_le_bytes(std::array::from_fn(|i| s[at + i])));
    let half = |at: usize| {
        w(u64::from(u32::from_le_bytes(std::array::from_fn(|i| {
            s[at + i]
        }))))
    };
    let turn = |v: W, by: u32| w(v.0.rotate_right(by));
    let mix = |v: W| v ^ (v >> 47);
    let pair = |u: W, v: W| {
        let m: W = w(0x9ddf_ea08_eb38_2d69);
        let a: W = mix((u ^ v) * m);
        mix((v ^ a) * m) * m
    };
    let len: W = w(n as u64);
    match n {
        0 => return K2,
        1..=3 => {
            let y: W = w(u64::from(s[0]) + (u64::from(s[n >> 1]) << 8));
            let z: W = w(n as u64 + (u64::from(s[n - 1]) << 2));
            return (mix((y * k2) ^ (z * k3)) * k2).0;
        }
        4..=8 => return pair(len + (half(0) << 3), half(n - 4)).0,
        9..=16 => {
            let (a, b): (W, W) = (word(0), word(n - 8));
            return (pair(a, turn(b + len, n as u32)) ^ b).0;
        }
        17..=32 => {
            let (a, b, c, d): (W, W, W, W) =
                (word(0) * k1, word(8), word(n - 8) * k2, word(n - 16) * k0);
            return pair(
                turn(a - b, 43) + turn(c, 30) + d,
                a + turn(b ^ k3, 20) - c + len,
            )
            .0;
        }
        33..=64 => {
            let half_of = |mut a: W, z: W, one: W, two: W| {
                let (b, mut c): (W, W) = (turn(a + z, 52), turn(a, 37));
                a += one;
                c += turn(a, 7);
                a += two;
                (a + z, b + turn(a, 31) + c)
            };
            let (vf, vs): (W, W) = half_of(
                word(0) + (len + word(n - 16)) * k0,
                word(24),
                word(8),
                word(16),
            );
            let (wf, ws): (W, W) = half_of(
                word(16) + word(n - 32),
                word(n - 8),
                word(n - 24),
                word(n - 16),
            );
            let r: W = mix((vf + ws) * k2 + (wf + vs) * k0);
            return (mix(r * k0 + vs) * k2).0;
        }
        _ => {}
    }
    let weak = |at: usize, mut a: W, mut b: W| {
        let z: W = word(at + 24);
        a += word(at);
        b = turn(b + a + z, 21);
        let c: W = a;
        a += word(at + 8) + word(at + 16);
        b += turn(a, 44);
        (a + z, b + c)
    };
    let (mut x, mut y, mut z): (W, W, W) = (word(0), word(n - 16) ^ k1, word(n - 56) ^ k0);
    let (mut v, mut u): ((W, W), (W, W)) = (weak(n - 64, len, y), weak(n - 32, len * k1, k0));
    z += mix(v.1) * k1;
    x = turn(z + x, 39) * k1;
    y = turn(y, 33) * k1;
    for at in (0..(n - 1) / 64 * 64).step_by(64) {
        x = turn(x + y + v.0 + word(at + 16), 37) * k1;
        y = turn(y + v.1 + word(at + 48), 42) * k1;
        x ^= u.1;
        y ^= v.0;
        z = turn(z ^ u.0, 33);
        v = weak(at, v.1 * k1, x + u.0);
        u = weak(at + 32, z + u.1, y);
        (x, z) = (z, x);
    }
    pair(pair(v.0, u.0) + mix(y) * k1 + z, pair(v.1, u.1) + x).0
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use polars::prelude::*;

    use crate::{
        dataset::Dataset,
        models::{
            CatBoostClassifier, CatBoostRegressor, Classifier, LGBMClassifier, LGBMRanker,
            LGBMRegressor, Model, Regressor, XGBClassifier, XGBRanker, XGBRegressor,
        },
    };

    /// 300 rows: three features (one with missing values), a number, a positive number and
    /// classes.
    fn data() -> Dataset {
        let n: usize = 300;
        let a: Vec<Option<f64>> = (0..n)
            .map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some((i * 37 % 101) as f64)
                }
            })
            .collect();
        let b: Vec<f64> = (0..n).map(|i| (i * 53 % 17) as f64 / 3.0).collect();
        let c: Vec<f64> = (0..n).map(|i| ((i * 7) as f64).sin()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| a[i].unwrap_or(50.0) * 0.2 + b[i] - 3.0 * c[i])
            .collect();
        let pos: Vec<f64> = y.iter().map(|v| v.abs() + 1.0).collect();
        let class: Vec<i64> = y
            .iter()
            .map(|v| (*v / 8.0).floor().rem_euclid(3.0) as i64)
            .collect();
        let hit: Vec<i64> = class.iter().map(|c| i64::from(*c == 1)).collect();
        Dataset::new(df!("a" => a, "b" => b, "c" => c, "y" => y, "pos" => pos, "class" => class, "hit" => hit).unwrap(), "")
    }

    /// Writes `x` and rusmlai's predictions (one column per output) next to the model file,
    /// for the Python check.
    fn expect(dir: &std::path::Path, name: &str, x: &Dataset, outputs: Vec<Vec<f64>>) {
        let mut frame: DataFrame = x.dataframe().clone();
        for (k, values) in outputs.into_iter().enumerate() {
            frame
                .with_column(Column::new(format!("__want_{k}").into(), values))
                .unwrap();
        }
        CsvWriter::new(std::fs::File::create(dir.join(format!("{name}.csv"))).unwrap())
            .finish(&mut frame)
            .unwrap();
    }

    const CHECK: &str = r#"
import glob, os, sys
import numpy as np, pandas as pd
d = sys.argv[1]
bad = []
for csv in sorted(glob.glob(os.path.join(d, "*.csv"))):
    name = os.path.basename(csv)[:-4]
    t = pd.read_csv(csv)
    cols = [c for c in t if c.startswith("__want_")]
    # The categories in another order than the model's: they must match by name.
    if "k" in t: t["k"] = pd.Categorical(t["k"], categories=sorted(t["k"].dropna().unique(), reverse=True))
    want = t[cols].to_numpy()
    t = t.drop(columns=cols)
    # CatBoost takes no missing category: any text the model does not know stands for one.
    if "few" in t: t[["few", "k"]] = t[["few", "k"]].astype(object).fillna("(missing)")
    if name.startswith("cb-reg"):
        import catboost as cb
        m = cb.CatBoostRegressor(); m.load_model(os.path.join(d, name + ".json"), format="json")
        got = m.predict(t)
    elif name.startswith("cb"):
        import catboost as cb
        m = cb.CatBoostClassifier(); m.load_model(os.path.join(d, name + ".json"), format="json")
        got = m.predict_proba(t)
        got = got[:, 1] if got.shape[1] == 2 else got
    elif name.startswith("xgb"):
        import xgboost as xgb
        b = xgb.Booster(model_file=os.path.join(d, name + ".json"))
        got = b.predict(xgb.DMatrix(t, missing=np.nan, enable_categorical=True))
    else:
        import lightgbm as lgb
        b = lgb.Booster(model_file=os.path.join(d, name + ".txt"))
        got = b.predict(t)
    got = np.asarray(got).reshape(len(t), -1)
    err = np.abs(got - want).max() / max(1.0, np.abs(want).max())
    print(f"{name}: largest gap {err:.2e}")
    if err > 1e-5:
        bad.append(name)
sys.exit(1 if bad else 0)
"#;

    #[test]
    fn python_loads_the_files_and_predicts_the_same() {
        let has = |module: &str| {
            Command::new("python3")
                .args(["-c", &format!("import {module}")])
                .output()
                .is_ok_and(|o| o.status.success())
        };
        if !has("xgboost") || !has("lightgbm") || !has("catboost") || !has("pandas") {
            eprintln!(
                "skipped: python3 with xgboost, lightgbm, catboost and pandas is not installed"
            );
            return;
        }
        let dir = std::env::temp_dir().join(format!("rusmlai-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ds: Dataset = data();
        let x = |target: &str| ds.select(&["a", "b", "c", target]);
        let features: Dataset = ds.select(&["a", "b", "c"]);
        for (name, objective, target) in [
            ("xgb-squared", "reg:squarederror", "y"),
            ("xgb-poisson", "count:poisson", "pos"),
            ("xgb-gamma", "reg:gamma", "pos"),
        ] {
            let mut m = XGBRegressor::new().objective(objective).n_estimators(20);
            m.try_train(&x(target), target).unwrap();
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            expect(
                &dir,
                name,
                &features,
                vec![
                    m.predict(&features)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                ],
            );
        }
        for (name, target) in [("xgb-binary", "hit"), ("xgb-classes", "class")] {
            let mut m = XGBClassifier::new().n_estimators(20);
            m.try_train(&x(target), target).unwrap();
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            let proba: Dataset = m.predict_proba(&features);
            let want: Vec<Vec<f64>> = match m.classes_.len() {
                2 => vec![proba.to_list(&m.classes_[1])],
                _ => m.classes_.iter().map(|c| proba.to_list(c)).collect(),
            };
            expect(&dir, name, &features, want);
        }
        // A softmax model's file says multi:softmax, so XGBoost's predict gives class ids.
        let mut m = XGBClassifier::new()
            .objective("multi:softmax")
            .n_estimators(20);
        m.try_train(&x("class"), "class").unwrap();
        m.try_save_model(dir.join("xgb-softmax.json")).unwrap();
        let labels: Series = m.predict(&features).cast(&DataType::String).unwrap();
        let ids: Vec<f64> = (labels.str().unwrap().iter())
            .map(|l| {
                m.classes_
                    .iter()
                    .position(|c| Some(c.as_str()) == l)
                    .unwrap() as f64
            })
            .collect();
        expect(&dir, "xgb-softmax", &features, vec![ids]);
        for (name, objective, target) in [
            ("lgbm-regression", "regression", "y"),
            ("lgbm-l1", "regression_l1", "y"),
            ("lgbm-poisson", "poisson", "pos"),
            ("lgbm-tweedie", "tweedie", "pos"),
        ] {
            let mut m = LGBMRegressor::new()
                .objective(objective)
                .n_estimators(20)
                .min_child_samples(5);
            m.try_train(&x(target), target).unwrap();
            m.try_save_model(dir.join(format!("{name}.txt"))).unwrap();
            expect(
                &dir,
                name,
                &features,
                vec![
                    m.predict(&features)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                ],
            );
        }
        let mut m = LGBMClassifier::new().n_estimators(20).min_child_samples(5);
        m.try_train(&x("hit"), "hit").unwrap();
        m.try_save_model(dir.join("lgbm-binary.txt")).unwrap();
        expect(
            &dir,
            "lgbm-binary",
            &features,
            vec![m.predict_proba(&features).to_list("1")],
        );
        let mut m = LGBMClassifier::new().n_estimators(20).min_child_samples(5);
        m.try_train(&x("class"), "class").unwrap();
        m.try_save_model(dir.join("lgbm-classes.txt")).unwrap();
        let proba: Dataset = m.predict_proba(&features);
        expect(
            &dir,
            "lgbm-classes",
            &features,
            m.classes_.iter().map(|c| proba.to_list(c)).collect(),
        );

        // Rankers: `b` names the query, `class` is the label.
        let (rows, features): (Dataset, Dataset) =
            (ds.select(&["a", "c", "b", "class"]), ds.select(&["a", "c"]));
        for (name, objective) in [
            ("xgb-rank", "rank:ndcg"),
            ("xgb-rank-pairs", "rank:pairwise"),
        ] {
            let mut m = XGBRanker::new("b")
                .objective(objective)
                .lambdarank_num_pair_per_sample(8)
                .ndcg_exp_gain(false)
                .n_estimators(20);
            m.try_train(&rows, "class").unwrap();
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            expect(
                &dir,
                name,
                &features,
                vec![
                    m.predict(&features)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                ],
            );
        }
        let mut m = LGBMRanker::new("b").n_estimators(20);
        m.try_train(&rows, "class").unwrap();
        m.try_save_model(dir.join("lgbm-rank.txt")).unwrap();
        expect(
            &dir,
            "lgbm-rank",
            &features,
            vec![
                m.predict(&features)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            ],
        );
        let features: Dataset = ds.select(&["a", "b", "c"]);

        // Dropout: the file holds the trees at their last weight, LightGBM's start scaled too.
        let mut m = XGBRegressor::new().n_estimators(20).rate_drop(0.3);
        m.try_train(&x("y"), "y").unwrap();
        m.try_save_model(dir.join("xgb-dart.json")).unwrap();
        expect(
            &dir,
            "xgb-dart",
            &features,
            vec![
                m.predict(&features)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            ],
        );
        let mut m = LGBMRegressor::new()
            .n_estimators(20)
            .boosting_type("rf")
            .subsample(0.6)
            .subsample_freq(1);
        m.try_train(&ds.select(&["a", "b", "c", "y"]), "y").unwrap();
        m.try_save_model(dir.join("lgbm-forest.txt")).unwrap();
        expect(
            &dir,
            "lgbm-forest",
            &features,
            vec![
                m.predict(&features)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            ],
        );
        let mut m = LGBMClassifier::new()
            .n_estimators(20)
            .min_child_samples(5)
            .boosting_type("dart")
            .drop_rate(0.5);
        m.try_train(&x("class"), "class").unwrap();
        m.try_save_model(dir.join("lgbm-dart.txt")).unwrap();
        let proba: Dataset = m.predict_proba(&features);
        expect(
            &dir,
            "lgbm-dart",
            &features,
            m.classes_.iter().map(|c| proba.to_list(c)).collect(),
        );

        for (name, nan_mode) in [("cb-reg-min", "Min"), ("cb-reg-max", "Max")] {
            let mut m = CatBoostRegressor::new().iterations(30).nan_mode(nan_mode);
            m.try_train(&x("y"), "y").unwrap();
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            expect(
                &dir,
                name,
                &features,
                vec![
                    m.predict(&features)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                ],
            );
        }
        for (name, target) in [("cb-binary", "hit"), ("cb-classes", "class")] {
            let mut m = CatBoostClassifier::new().iterations(30);
            m.try_train(&x(target), target).unwrap();
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            let proba: Dataset = m.predict_proba(&features);
            let want: Vec<Vec<f64>> = match m.classes_.len() {
                2 => vec![proba.to_list(&m.classes_[1])],
                _ => m.classes_.iter().map(|c| proba.to_list(c)).collect(),
            };
            expect(&dir, name, &features, want);
        }

        // Text as categories, some missing: more than 32 of them, in bytes past ASCII.
        let i = || 0..900usize;
        let k: Vec<Option<String>> = i()
            .map(|i| (i % 13 != 0).then(|| format!("k\u{e9}{}", i * 7 % 40)))
            .collect();
        let y: Vec<f64> = i()
            .map(|i| {
                (i * 7 % 40 % 5) as f64 * 3.0
                    + if i % 13 == 0 { 4.0 } else { 0.0 }
                    + (i % 17) as f64 * 0.1
            })
            .collect();
        let class: Vec<i64> = y.iter().map(|y| (*y / 5.0) as i64).collect();
        let (a, b): (Vec<f64>, Vec<f64>) = i()
            .map(|i| ((i * 37 % 101) as f64, (i % 17) as f64))
            .unzip();
        let text: Dataset = Dataset::new(
            df!("a" => a, "k" => k, "b" => b, "y" => y, "class" => class).unwrap(),
            "",
        );
        let features: Dataset = text.select(&["a", "k", "b"]);
        let (rows, kinds) = (
            text.select(&["a", "k", "b", "y"]),
            text.select(&["a", "k", "b", "class"]),
        );
        let mut m = XGBRegressor::new().n_estimators(20);
        m.try_train(&rows, "y").unwrap();
        assert!(
            m.estimators_
                .iter()
                .any(|t| t.is_categorical().contains(&1))
        );
        m.try_save_model(dir.join("xgb-text.json")).unwrap();
        expect(
            &dir,
            "xgb-text",
            &features,
            vec![
                m.predict(&features)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            ],
        );
        let mut m = LGBMRegressor::new().n_estimators(20).min_child_samples(5);
        m.try_train(&rows, "y").unwrap();
        // Both forms of a category split: a missing value on its left, and on its right.
        let left = |side: u8| {
            m.estimators_.iter().any(|t| {
                t.is_categorical()
                    .iter()
                    .zip(t.missing_go_to_left())
                    .any(|(c, l)| *c == 1 && l == side)
            })
        };
        assert!(left(0) && left(1));
        m.try_save_model(dir.join("lgbm-text.txt")).unwrap();
        expect(
            &dir,
            "lgbm-text",
            &features,
            vec![
                m.predict(&features)
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            ],
        );
        let mut m = LGBMClassifier::new().n_estimators(10).min_child_samples(5);
        m.try_train(&kinds, "class").unwrap();
        m.try_save_model(dir.join("lgbm-text-classes.txt")).unwrap();
        let proba: Dataset = m.predict_proba(&features);
        expect(
            &dir,
            "lgbm-text-classes",
            &features,
            m.classes_.iter().map(|c| proba.to_list(c)).collect(),
        );

        // CatBoost: one-hot splits (`few`) and splits on statistics, a whole number as a category,
        // beside numbers with missing values, unseen categories and missing ones.
        let few: Vec<Option<&str>> = i()
            .map(|i| (i % 19 != 0).then_some(["no", "yes"][i % 2]))
            .collect();
        let year: Vec<i64> = i().map(|i| 2000 + (i * 11 % 23) as i64).collect();
        let gap: Vec<Option<f64>> = i()
            .map(|i| (i % 11 != 0).then_some((i * 29 % 31) as f64))
            .collect();
        let more = df!("few" => few, "year" => year, "gap" => gap).unwrap();
        let mixed: Dataset = Dataset::new(text.dataframe().hstack(more.columns()).unwrap(), "");
        let features: Dataset = mixed.select(&["few", "gap", "k", "b", "year"]);
        let unseen: Dataset = Dataset::new(
            df!("few" => ["maybe", "yes", "no"], "gap" => [Some(1.0), None, Some(30.0)], "k" => [Some("other"), None, Some("k\u{e9}7")], "b" => [1.0, 2.0, 16.0], "year" => [1999_i64, 2005, 2100]).unwrap(),
            "",
        );
        let features: Dataset = Dataset::concat(&[&features, &unseen]);
        let rows = |target: &str| mixed.select(&["few", "gap", "k", "b", "year", target]);
        for (name, nan_mode) in [("cb-reg-text-min", "Min"), ("cb-reg-text-max", "Max")] {
            let mut m = CatBoostRegressor::new()
                .iterations(40)
                .depth(4)
                .nan_mode(nan_mode)
                .cat_features(&["few", "k", "year"]);
            m.try_train(&rows("y"), "y").unwrap();
            assert!(
                m.estimators_
                    .iter()
                    .any(|t| t.is_categorical().contains(&1))
                    && m.estimators_
                        .iter()
                        .any(|t| t.is_categorical().contains(&0))
            );
            m.try_save_model(dir.join(format!("{name}.json"))).unwrap();
            expect(
                &dir,
                name,
                &features,
                vec![
                    m.predict(&features)
                        .f64()
                        .unwrap()
                        .into_no_null_iter()
                        .collect(),
                ],
            );
        }
        let mut m = CatBoostClassifier::new().iterations(20).depth(4);
        m.try_train(&rows("class"), "class").unwrap();
        m.try_save_model(dir.join("cb-text-classes.json")).unwrap();
        let proba: Dataset = m.predict_proba(&features);
        expect(
            &dir,
            "cb-text-classes",
            &features,
            m.classes_.iter().map(|c| proba.to_list(c)).collect(),
        );

        let out = Command::new("python3")
            .args(["-c", CHECK, dir.to_str().unwrap()])
            .output()
            .unwrap();
        let report: String = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        if out.status.success() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        assert!(
            out.status.success(),
            "{report} (files kept in {})",
            dir.display()
        );
        eprintln!("{report}");
    }

    /// The low 32 bits of each hash as CatBoost 1.2.10 writes them (`cat_features_hash`), for
    /// names of every length the function treats in its own way.
    #[test]
    fn a_category_has_catboost_s_hash() {
        for (n, want) in [
            (1, 2482223482),
            (2, 4058933672),
            (3, 1929629539),
            (5, 3036044297),
            (8, 1551415931),
            (9, 2662756060),
            (12, 1468622525),
            (16, 3308496309),
            (17, 1958975818),
            (25, 1903548521),
            (32, 716110397),
            (33, 846590895),
            (50, 759642059),
            (64, 2044042429),
            (65, 4142975504),
            (100, 4237001906),
            (128, 3252595265),
            (129, 2653490398),
            (200, 3511068291_u32),
        ] {
            let letters = (0..n).map(|i| char::from(b'a' + ((i * 7 + n) % 26) as u8));
            let name: String = (n % 2 == 1)
                .then_some('\u{e9}')
                .into_iter()
                .chain(letters)
                .collect();
            assert_eq!(super::city_hash(name.as_bytes()) as u32, want, "{n}");
        }
    }

    #[test]
    fn the_objective_settings_are_the_models_own() {
        let ds: Dataset = data().select(&["a", "b", "c", "pos"]);
        let file = std::env::temp_dir().join(format!(
            "rusmlai-export-settings-{}.json",
            std::process::id()
        ));
        let mut tweedie = XGBRegressor::new()
            .objective("reg:tweedie")
            .tweedie_variance_power(1.2)
            .n_estimators(2);
        tweedie.try_train(&ds, "pos").unwrap();
        tweedie.try_save_model(&file).unwrap();
        assert!(
            std::fs::read_to_string(&file)
                .unwrap()
                .contains(r#""tweedie_variance_power":"1.2""#)
        );
        let mut quantile = XGBRegressor::new()
            .objective("reg:quantileerror")
            .quantile_alpha(0.8)
            .n_estimators(2);
        quantile.try_train(&ds, "pos").unwrap();
        quantile.try_save_model(&file).unwrap();
        assert!(
            std::fs::read_to_string(&file)
                .unwrap()
                .contains(r#""quantile_alpha":"[0.8]""#)
        );
        std::fs::remove_file(file).unwrap();
    }
}
