//! SHAP values: what each feature adds to each prediction, as the Python library `shap` computes
//! them. [`TreeExplainer`] explains trees, forests and boosting, [`LinearExplainer`] the linear
//! models; both give an [`Explanation`], which [`Explanation::beeswarm`] draws.

use polars::prelude::{Column, DataFrame, NamedFrom, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;

use crate::{
    dataset::Dataset,
    error::OrFatal,
    models::{
        Model, ModelError,
        design::{column, prepared},
        tree::Tree,
    },
};

/// What each feature adds to each prediction, from [`TreeExplainer`] or [`LinearExplainer`]:
/// shap's `Explanation`. For every row, the base value plus the values of its features is what
/// the model predicts.
///
/// A regressor's output is its prediction; for a loss with a log link (`"poisson"`, ...) it is
/// the score before the exponential. A classifier of the boosting and linear families is
/// explained on its score (log-odds): one output for two classes, one per class for more. A
/// tree or a forest classifier is explained on its probabilities, one output per class.
/// With more than two classes, a boosted model's scores have the mean 0 at the start, where
/// LightGBM's have the log shares of the classes: `base_values` differ from LightGBM's by one
/// number, the same for every class, which the probabilities don't see.
#[derive(Debug)]
#[non_exhaustive]
pub struct Explanation {
    /// One table per output, with a column per feature and a row per row explained.
    pub values: Vec<Dataset>,
    /// What each output is with no feature known: the mean prediction.
    pub base_values: Vec<f64>,
    /// The features explained.
    pub data: Dataset,
    /// The class of each output; `""` for a model with one output.
    pub output_names: Vec<String>,
}

impl Explanation {
    /// The output of one class alone, which [`beeswarm`](Self::beeswarm) then draws: shap's
    /// `explanation[:, :, 1]`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "cgpa", "batch"]);
    /// let mut model = RandomForestClassifier::new().n_estimators(5);
    /// model.fit(&ds, "batch");
    /// let explained = TreeExplainer::new(&model).shap_values(&ds);
    /// assert_eq!(explained.output_names, model.classes_);
    /// assert_eq!(explained.output("B13").values.len(), 1);
    /// ```
    #[track_caller]
    pub fn output(self, class: &str) -> Explanation {
        self.try_output(class).or_fatal()
    }

    /// Same as [`Self::output`], but returns the error instead of panicking.
    pub fn try_output(mut self, class: &str) -> Result<Explanation, ModelError> {
        let Some(k) = self.output_names.iter().position(|name| name == class) else {
            return Err(ModelError::UnknownClass {
                class: class.into(),
                classes: self.output_names,
            });
        };
        Ok(Self {
            values: vec![self.values.swap_remove(k)],
            base_values: vec![self.base_values[k]],
            data: self.data,
            output_names: vec![class.into()],
        })
    }

    /// `values` holds a row's numbers together: per feature, one per output.
    fn new(
        values: &[f64],
        base_values: Vec<f64>,
        data: Dataset,
        outputs: &[String],
    ) -> Result<Self, ModelError> {
        let (k, names): (usize, Vec<String>) = (base_values.len(), data.columns());
        let table = |output: usize| -> Result<Dataset, ModelError> {
            let columns = names.iter().enumerate().map(|(f, name)| {
                let of_feature: Vec<f64> = values
                    .iter()
                    .skip(f * k + output)
                    .step_by(names.len() * k)
                    .copied()
                    .collect();
                Column::from(Series::new(name.as_str().into(), of_feature))
            });
            let mut table: Dataset =
                Dataset::new(DataFrame::new(data.height(), columns.collect())?, "");
            table.metadata.filepath = data.metadata.filepath.clone();
            Ok(table)
        };
        let output_names: Vec<String> = if k == 1 {
            vec![outputs.last().cloned().unwrap_or_default()]
        } else {
            outputs.to_vec()
        };
        Ok(Self {
            values: (0..k).map(table).collect::<Result<_, _>>()?,
            base_values,
            data,
            output_names,
        })
    }
}

/// Exact SHAP values of a tree, a forest, Extra Trees or a boosted model (`HistGradientBoosting*`,
/// `XGB*`, `LGBM*`, `CatBoost*`), also as the model of a fitted `Pipeline` or search:
/// `shap.TreeExplainer(model)`.
///
/// It is the TreeSHAP algorithm (Lundberg and others, 2020) in its `"tree_path_dependent"` form:
/// where a feature is not known, a row goes down both sides of a split, weighed by the rows of
/// `fit` on each side. For a model with an unweighted squared loss that is what XGBoost's
/// `pred_contribs` and LightGBM's `pred_contrib` give; XGBoost weighs the sides by their
/// hessian, so for its other losses the two differ a little, and both add up to the prediction.
/// A CatBoost model is read from the last split of each tree, as CatBoost's own `ShapValues` are.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "batch", "cgpa"]).dropna(&[]);
/// let mut model = LGBMRegressor::new().n_estimators(10).min_child_samples(2);
/// model.fit(&ds, "cgpa");
/// let explained = TreeExplainer::new(&model).shap_values(&ds);
/// // The base value plus what each feature adds is the prediction.
/// let (age, batch) = (explained.values[0].to_list("age"), explained.values[0].to_list("batch"));
/// let predicted = model.predict(&ds).f64().unwrap().get(0).unwrap();
/// assert!((explained.base_values[0] + age[0] + batch[0] - predicted).abs() < 1e-9);
/// ```
///
/// The columns of a preprocessed table explain a pipeline's model:
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "batch", "cgpa"]).dropna(&[]);
/// let prep = ColumnTransformer::new().add("num", &["age"], steps![StandardScaler::new()]);
/// let mut pipe = Pipeline::new(prep, RandomForestRegressor::new().n_estimators(5));
/// pipe.fit(&ds, "cgpa");
/// assert_eq!(TreeExplainer::new(&pipe).shap_values(&ds).data.columns(), ["num__age"]);
/// ```
#[derive(Debug)]
pub struct TreeExplainer<'a, M: Model + ?Sized> {
    model: &'a M,
}

impl<'a, M: Model + ?Sized> TreeExplainer<'a, M> {
    /// An explainer of a fitted model.
    pub fn new(model: &'a M) -> Self {
        Self { model }
    }

    /// The SHAP values of the rows of `dataset`. A model of another family is an error.
    #[track_caller]
    pub fn shap_values(&self, dataset: &Dataset) -> Explanation {
        self.try_shap_values(dataset).or_fatal()
    }

    /// Same as [`Self::shap_values`], but returns the error instead of panicking.
    pub fn try_shap_values(&self, dataset: &Dataset) -> Result<Explanation, ModelError> {
        self.model.try_explain(dataset, None)
    }
}

/// SHAP values of a linear model (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `RidgeCV`,
/// `LogisticRegression`, `LogisticRegressionCV`, `RidgeClassifier`), also as the model of a
/// fitted `Pipeline` or search: `shap.LinearExplainer(model, background)`.
///
/// A feature adds its coefficient times how far its value is from its mean in `background`,
/// the training rows as a rule. As `predict`, it refuses a missing, NaN or infinite value, in
/// `background` and in the rows explained.
///
/// ```
/// use rusmlai::prelude::*;
/// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0], "y" => [3.0, 5.0, 7.0]).unwrap(), "");
/// let mut model = LinearRegression::new();
/// model.fit(&ds, "y");
/// let explained = LinearExplainer::new(&model, &ds).shap_values(&ds);
/// let x = explained.values[0].to_list("x");
/// assert!((x[0] + 2.0).abs() < 1e-9 && (x[2] - 2.0).abs() < 1e-9); // 2 · (x − 2)
/// assert!((explained.base_values[0] - 5.0).abs() < 1e-9);
/// ```
#[derive(Debug)]
pub struct LinearExplainer<'a, M: Model + ?Sized> {
    model: &'a M,
    background: &'a Dataset,
}

impl<'a, M: Model + ?Sized> LinearExplainer<'a, M> {
    /// An explainer of a fitted model against the feature means of `background`.
    pub fn new(model: &'a M, background: &'a Dataset) -> Self {
        Self { model, background }
    }

    /// The SHAP values of the rows of `dataset`. A model of another family is an error.
    #[track_caller]
    pub fn shap_values(&self, dataset: &Dataset) -> Explanation {
        self.try_shap_values(dataset).or_fatal()
    }

    /// Same as [`Self::shap_values`], but returns the error instead of panicking.
    pub fn try_shap_values(&self, dataset: &Dataset) -> Result<Explanation, ModelError> {
        self.model.try_explain(dataset, Some(self.background))
    }
}

/// The features of `names` as the tables of an explanation hold them.
fn features(dataset: &Dataset, names: &[String]) -> Result<Dataset, ModelError> {
    Ok(dataset.try_select(&names.iter().map(String::as_str).collect::<Vec<&str>>())?)
}

/// The explanation of `coef` (a row of coefficients per output) and `intercept`.
pub(crate) fn of_lines(
    model: &'static str,
    names: &[String],
    (coef, intercept): (&[&[f64]], &[f64]),
    outputs: &[String],
    dataset: &Dataset,
    background: Option<&Dataset>,
) -> Result<Explanation, ModelError> {
    if names.is_empty() {
        return Err(ModelError::NotFitted { model });
    }
    let Some(background) = background else {
        return Err(ModelError::NoExplanation {
            model,
            hint: "it has no trees; LinearExplainer explains it",
        });
    };
    if background.height() == 0 {
        return Err(ModelError::InvalidSetting {
            setting: "background",
            value: "0 rows".into(),
            expected: "the rows whose feature means the values are against, such as the training rows",
        });
    }
    let k: usize = coef.len();
    let mut values: Vec<f64> = vec![0.0; dataset.height() * names.len() * k];
    let mut base: Vec<f64> = intercept.to_vec();
    for (f, name) in names.iter().enumerate() {
        let mean: f64 = prepared(background, name)?.0.mean().unwrap_or(f64::NAN);
        let x: Series = prepared(dataset, name)?.0;
        for (row, x) in column(&x).iter().enumerate() {
            for (output, coef) in coef.iter().enumerate() {
                values[(row * names.len() + f) * k + output] = coef[f] * (x - mean);
            }
        }
        base.iter_mut()
            .zip(coef)
            .for_each(|(base, coef)| *base += coef[f] * mean);
    }
    Explanation::new(&values, base, features(dataset, names)?, outputs)
}

/// The explanation of `trees` on `columns`, one per feature in the order of `fit`. `add` is that
/// of [`sum_leaves`](crate::models::tree::sum_leaves): what a leaf adds to the outputs, which
/// start at `base`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn of_trees(
    model: &'static str,
    trees: &[Tree],
    names: &[String],
    columns: &[Series],
    (mut base, outputs): (Vec<f64>, &[String]),
    dataset: &Dataset,
    background: Option<&Dataset>,
    add: impl Fn(usize, &[f64], &mut [f64]),
) -> Result<Explanation, ModelError> {
    if background.is_some() {
        return Err(ModelError::NoExplanation {
            model,
            hint: "it is no line; TreeExplainer explains it",
        });
    }
    let (k, p): (usize, usize) = (base.len(), names.len());
    let columns: Vec<&[f64]> = columns.iter().map(column).collect();
    // What each node adds to each output, and the share of a node's rows on its left side.
    let mut shapes: Vec<(&Tree, Vec<f64>, Vec<f64>)> = Vec::with_capacity(trees.len());
    for (t, tree) in trees.iter().enumerate() {
        let (n, width): (usize, usize) = (tree.node_count(), tree.outputs());
        let mut adds: Vec<f64> = vec![0.0; n * k];
        for (value, out) in tree.value().chunks(width).zip(adds.chunks_mut(k)) {
            add(t, value, out);
        }
        let rows: &[u32] = tree.n_node_samples();
        let right: Vec<u32> = tree.children_right();
        let left: Vec<f64> = (0..n)
            .map(|i| match f64::from(rows[i]) {
                _ if tree.is_leaf(i) => 0.0,
                0.0 => 0.5, // a symmetric tree's empty node
                all => f64::from(rows[i + 1]) / all,
            })
            .collect();
        let mut reach: Vec<f64> = vec![1.0; n];
        for i in 0..n {
            if tree.is_leaf(i) {
                base.iter_mut()
                    .zip(&adds[i * k..])
                    .for_each(|(base, add)| *base += reach[i] * add);
            } else {
                (reach[i + 1], reach[right[i] as usize]) =
                    (reach[i] * left[i], reach[i] * (1.0 - left[i]));
            }
        }
        shapes.push((tree, adds, left));
    }
    let mut values: Vec<f64> = vec![0.0; dataset.height() * p * k];
    if p > 0 {
        THREAD_POOL.install(|| {
            values.par_chunks_mut(p * k).enumerate().for_each_init(
                Paths::default,
                |paths, (row, out)| {
                    let x = |f: usize| columns[f][row];
                    shapes.iter().for_each(|(tree, adds, left)| {
                        paths.explain(tree, (adds, left), x, k, out)
                    });
                },
            );
        });
    }
    Explanation::new(&values, base, features(dataset, names)?, outputs)
}

/// A split above a node: the share of the rows that pass it with its feature unknown, and with
/// it known (0 or 1); and the weight of the feature sets of its place's size.
#[derive(Clone, Copy, Default)]
struct Step {
    feature: usize,
    zero: f64,
    one: f64,
    weight: f64,
}

/// The place before the first split, which is no feature.
const ROOT: usize = usize::MAX;

/// One row's walk of a tree. The nodes wait on a stack, not the call stack, since a tree can be
/// thousands of levels deep. Each waiting node names its parent's steps in `steps`, which stay
/// until both children are done.
#[derive(Default)]
struct Paths {
    steps: Vec<Step>,
    /// Node, where the parent's steps start and end, and the step into the node.
    waiting: Vec<(usize, usize, usize, Step)>,
}

impl Paths {
    /// Adds the SHAP values of a row to `out`, `k` outputs per feature.
    fn explain(
        &mut self,
        tree: &Tree,
        (adds, left): (&[f64], &[f64]),
        x: impl Fn(usize) -> f64,
        k: usize,
        out: &mut [f64],
    ) {
        self.waiting.push((
            0,
            0,
            0,
            Step {
                feature: ROOT,
                zero: 1.0,
                one: 1.0,
                weight: 0.0,
            },
        ));
        while let Some((node, from, end, step)) = self.waiting.pop() {
            self.steps.truncate(end);
            self.steps.extend_from_within(from..end);
            extend(&mut self.steps, end, step);
            let Some((feature, goes_left, right)) = tree.side(node, &x) else {
                let path: &[Step] = &self.steps[end..];
                for (i, step) in path.iter().enumerate().skip(1) {
                    let share: f64 = without(path, i) * (step.one - step.zero);
                    let of_feature: &mut [f64] = &mut out[step.feature * k..][..k];
                    of_feature
                        .iter_mut()
                        .zip(&adds[node * k..])
                        .for_each(|(out, add)| *out += share * add);
                }
                continue;
            };
            // A feature split on again: its two steps are one.
            let mut before: Step = Step {
                zero: 1.0,
                one: 1.0,
                ..step
            };
            if let Some(i) = self.steps[end..]
                .iter()
                .position(|step| step.feature == feature)
            {
                before = self.steps[end + i];
                unwind(&mut self.steps, end, i);
            }
            let to: usize = self.steps.len();
            for (child, share, taken) in [
                (node + 1, left[node], goes_left),
                (right, 1.0 - left[node], !goes_left),
            ] {
                let one: f64 = if taken { before.one } else { 0.0 };
                self.waiting.push((
                    child,
                    end,
                    to,
                    Step {
                        feature,
                        zero: before.zero * share,
                        one,
                        weight: 0.0,
                    },
                ));
            }
        }
        self.steps.clear();
    }
}

/// Adds `step` to the path that starts at `from`: each set of the features before it grows by
/// the new one or not.
fn extend(steps: &mut Vec<Step>, from: usize, step: Step) {
    let d: usize = steps.len() - from;
    steps.push(Step {
        weight: if d == 0 { 1.0 } else { 0.0 },
        ..step
    });
    let path: &mut [Step] = &mut steps[from..];
    let all: f64 = (d + 1) as f64;
    for i in (0..d).rev() {
        path[i + 1].weight += step.one * path[i].weight * (i + 1) as f64 / all;
        path[i].weight *= step.zero * (d - i) as f64 / all;
    }
}

/// Takes the step at `at` out of the path that starts at `from`, as if it was never added.
fn unwind(steps: &mut Vec<Step>, from: usize, at: usize) {
    let path: &mut [Step] = &mut steps[from..];
    let (d, Step { zero, one, .. }) = (path.len() - 1, path[at]);
    let (all, mut next): (f64, f64) = ((d + 1) as f64, path[d].weight);
    for i in (0..d).rev() {
        if one != 0.0 {
            let weight: f64 = path[i].weight;
            path[i].weight = next * all / ((i + 1) as f64 * one);
            next = weight - path[i].weight * zero * (d - i) as f64 / all;
        } else if zero != 0.0 {
            path[i].weight *= all / (zero * (d - i) as f64);
        }
    }
    for i in at..d {
        path[i] = Step {
            weight: path[i].weight,
            ..path[i + 1]
        };
    }
    steps.pop();
}

/// The sum of the weights of `path` with the step at `at` taken out.
fn without(path: &[Step], at: usize) -> f64 {
    let (d, Step { zero, one, .. }) = (path.len() - 1, path[at]);
    let (all, mut next, mut sum): (f64, f64, f64) = ((d + 1) as f64, path[d].weight, 0.0);
    for i in (0..d).rev() {
        if one != 0.0 {
            let weight: f64 = next * all / ((i + 1) as f64 * one);
            sum += weight;
            next = path[i].weight - weight * zero * (d - i) as f64 / all;
        } else if zero != 0.0 {
            sum += path[i].weight * all / (zero * (d - i) as f64);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        AdaBoostClassifier, CatBoostClassifier, CatBoostRegressor, Classifier,
        DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreesRegressor, GridSearchCV,
        HistGradientBoostingClassifier, HistGradientBoostingRegressor, LGBMClassifier,
        LGBMRegressor, LogisticRegression, RandomForestClassifier, RandomForestRegressor,
        Regressor, RidgeCV, XGBRegressor,
        tree::tests::{assert_close, table},
    };

    /// `table()` with the target `y`, and every third `a` missing if asked.
    fn numbers(with_missing: bool) -> Dataset {
        let ds: Dataset = table().drop(&["class"]);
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

    /// The values of `a`, `b` and `c` and the base value, for rows 0, 57 and 399.
    fn shown(explained: &Explanation, output: usize) -> Vec<f64> {
        let columns: [Vec<f64>; 3] =
            ["a", "b", "c"].map(|name| explained.values[output].to_list(name));
        let row = |row: usize| {
            [
                columns[0][row],
                columns[1][row],
                columns[2][row],
                explained.base_values[output],
            ]
        };
        [0, 57, 399].into_iter().flat_map(row).collect()
    }

    #[test]
    fn tree_values_match_shapley_s_formula_and_the_libraries() {
        // The first two: Shapley's formula over every set of features, on scikit-learn's tree.
        let missing: Dataset = numbers(true);
        let mut tree = DecisionTreeRegressor::new()
            .max_depth(6)
            .min_samples_leaf(5);
        tree.fit(&missing, "y");
        assert_close(
            &shown(&TreeExplainer::new(&tree).shap_values(&missing), 0),
            &[
                -0.739683228478,
                -5.722943154641,
                2.602626383119,
                16.235,
                0.598139602551,
                3.586371914275,
                -1.596594850159,
                16.235,
                0.090821966673,
                4.328995603797,
                2.066336275684,
                16.235,
            ],
            1e-9,
        );
        let classes: Dataset = table().drop(&["y"]);
        let mut tree = DecisionTreeClassifier::new()
            .max_depth(5)
            .min_samples_leaf(5);
        tree.fit(&classes, "class");
        assert_close(
            &shown(&TreeExplainer::new(&tree).shap_values(&classes), 2),
            &[
                -0.223348051002,
                -0.010309526105,
                -0.052592422893,
                0.3175,
                0.506497512444,
                0.07576569593,
                0.021289423204,
                0.3175,
                -0.393206409012,
                0.048175785207,
                0.027530623805,
                0.3175,
            ],
            1e-9,
        );
        // XGBoost's `pred_contribs`, LightGBM's `pred_contrib` and CatBoost's `ShapValues`.
        let mut model = XGBRegressor::new().n_estimators(20).max_depth(4);
        model.fit(&missing, "y");
        assert_close(
            &shown(&TreeExplainer::new(&model).shap_values(&missing), 0),
            &[
                -0.952778279781,
                -6.852135658264,
                2.871247529984,
                16.236721038818,
                0.520800173283,
                3.698077440262,
                -1.265581727028,
                16.236721038818,
                -0.622992217541,
                3.93928027153,
                2.083721399307,
                16.236721038818,
            ],
            2e-5,
        );
        let ds: Dataset = numbers(false);
        let mut model = LGBMRegressor::new()
            .n_estimators(20)
            .min_child_samples(5)
            .num_leaves(12)
            .min_data_in_bin(1);
        model.fit(&ds, "y");
        assert_close(
            &shown(&TreeExplainer::new(&model).shap_values(&ds), 0),
            &[
                -9.626568798903,
                -4.41032630082,
                1.720032723817,
                16.234999999868,
                8.502079068876,
                2.324670136016,
                -0.814992920799,
                16.234999999868,
                -7.492835923444,
                4.040354334466,
                2.007456646406,
                16.234999999868,
            ],
            1e-6,
        );
        let mut model = LGBMClassifier::new()
            .n_estimators(10)
            .min_child_samples(5)
            .num_leaves(8)
            .min_data_in_bin(1);
        model.fit(&classes, "class");
        // The mean log share of the classes, which LightGBM's scores start with.
        const LOGS: f64 = 1.1083679680835425;
        assert_close(
            &shown(&TreeExplainer::new(&model).shap_values(&classes), 2),
            &[
                -0.205391919168,
                0.206310294283,
                0.036337267826,
                -1.236528281313 + LOGS,
                0.851838938082,
                0.021014161799,
                0.029858603638,
                -1.236528281313 + LOGS,
                -0.555168756627,
                0.104199704239,
                0.008594528032,
                -1.236528281313 + LOGS,
            ],
            1e-6,
        );
        let mut model = CatBoostRegressor::new()
            .iterations(10)
            .depth(4)
            .learning_rate(0.3)
            .random_strength(0.0)
            .bootstrap_type("No");
        model.fit(&ds, "y");
        assert_close(
            &shown(&TreeExplainer::new(&model).shap_values(&ds), 0),
            &[
                -10.11966911834,
                -4.519487469924,
                2.588599074141,
                16.236624637014,
                9.318738725927,
                3.044815606978,
                -1.005036472602,
                16.236624637014,
                -7.430674229421,
                4.356387725197,
                2.676956052266,
                16.236624637014,
            ],
            1e-5,
        );
    }

    /// The base value plus the values of each row, per output.
    fn sums(explained: &Explanation, output: usize) -> Vec<f64> {
        let mut sums: Vec<f64> = vec![explained.base_values[output]; explained.data.height()];
        for name in explained.data.columns() {
            sums.iter_mut()
                .zip(explained.values[output].to_list(&name))
                .for_each(|(sum, value)| *sum += value);
        }
        sums
    }

    #[test]
    fn the_values_add_up_to_the_prediction() {
        // Text, missing values, a forest and a search: what each model reads is what it explains.
        let mut frame: DataFrame = numbers(true).dataframe.clone();
        let c: Vec<&str> = numbers(false)
            .to_list("c")
            .iter()
            .map(|c| ["p", "q", "r", "s", "t", "u", "v"][*c as usize])
            .collect();
        frame
            .with_column(Series::new("c".into(), c).into())
            .unwrap();
        let text: Dataset = Dataset::new(frame, "");
        let number: Dataset = numbers(true);
        let regressors: [(Box<dyn Regressor>, &Dataset); 7] = [
            (Box::new(HistGradientBoostingRegressor::new()), &text),
            (Box::new(LGBMRegressor::new()), &text),
            (Box::new(CatBoostRegressor::new().iterations(50)), &text),
            (
                Box::new(RandomForestRegressor::new().n_estimators(10)),
                &number,
            ),
            (
                Box::new(ExtraTreesRegressor::new().n_estimators(10)),
                &number,
            ),
            (
                Box::new(
                    GridSearchCV::new(RandomForestRegressor::new().n_estimators(4))
                        .param_grid("max_depth", vec![3, 5]),
                ),
                &number,
            ),
            (Box::new(DecisionTreeRegressor::new()), &number),
        ];
        for (mut model, ds) in regressors {
            model.fit(ds, "y");
            let predicted: Series = model.predict(ds);
            let predicted: Vec<f64> = predicted.f64().unwrap().into_no_null_iter().collect();
            assert_close(
                &sums(&model.try_explain(ds, None).unwrap(), 0),
                &predicted,
                1e-8,
            );
        }
        // A forest's shares, and the log-odds of two and three classes.
        let classes: Dataset = table().drop(&["y"]);
        let mut forest = RandomForestClassifier::new().n_estimators(10);
        forest.fit(&classes, "class");
        let explained: Explanation = TreeExplainer::new(&forest).shap_values(&classes);
        assert_eq!(explained.output_names, ["0", "1", "2"]);
        assert_close(
            &sums(&explained, 1),
            &forest.predict_proba(&classes).to_list("1"),
            1e-9,
        );
        assert_close(
            &sums(&explained.output("1"), 0),
            &forest.predict_proba(&classes).to_list("1"),
            1e-9,
        );
        let two: Dataset = classes.query(crate::utils::col("class").lt(2));
        let models: [Box<dyn Classifier>; 2] = [
            Box::new(HistGradientBoostingClassifier::new()),
            Box::new(CatBoostClassifier::new().iterations(30)),
        ];
        for mut model in models {
            model.fit(&two, "class");
            let explained: Explanation = model.try_explain(&two, None).unwrap();
            assert_eq!(explained.output_names, ["1"]);
            let share: Vec<f64> = sums(&explained, 0)
                .iter()
                .map(|score| 1.0 / (1.0 + (-score).exp()))
                .collect();
            assert_close(&share, &model.predict_proba(&two).to_list("1"), 1e-9);
        }
        // Linear models: a regressor's prediction, a classifier's score, both around the means.
        let ds: Dataset = numbers(false);
        let mut ridge = RidgeCV::new();
        ridge.fit(&ds, "y");
        let predicted: Series = ridge.predict(&ds);
        let explained: Explanation = LinearExplainer::new(&ridge, &ds).shap_values(&ds);
        assert_close(
            &sums(&explained, 0),
            &predicted
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<f64>>(),
            1e-9,
        );
        assert!((explained.base_values[0] - predicted.mean().unwrap()).abs() < 1e-9);
        let mut logistic = LogisticRegression::new();
        logistic.fit(&classes, "class");
        let scores: Dataset = logistic
            .try_predict_method(&classes, "decision_function")
            .unwrap();
        assert_close(
            &sums(
                &LinearExplainer::new(&logistic, &classes).shap_values(&classes),
                2,
            ),
            &scores.to_list("2"),
            1e-9,
        );
    }

    #[test]
    fn the_linear_explainer_refuses_what_predict_refuses() {
        let ds: Dataset = numbers(false);
        let mut ridge = RidgeCV::new();
        ridge.fit(&ds, "y");
        // One missing value in the background made every value NaN, with no error.
        let holes: Dataset = numbers(true);
        for (rows, background) in [(&ds, &holes), (&holes, &ds)] {
            let error: ModelError = LinearExplainer::new(&ridge, background)
                .try_shap_values(rows)
                .unwrap_err();
            assert!(
                matches!(&error, ModelError::FeatureNulls { column, .. } if column == "a"),
                "{error}"
            );
        }
        let error: ModelError = LinearExplainer::new(&ridge, &ds.iloc(0..0))
            .try_shap_values(&ds)
            .unwrap_err();
        assert!(error.to_string().contains("background = 0 rows"), "{error}");
        assert_eq!(
            LinearExplainer::new(&ridge, &ds)
                .shap_values(&ds.iloc(0..0))
                .data
                .height(),
            0
        );
    }

    #[test]
    fn a_model_of_another_family_is_an_error() {
        let ds: Dataset = numbers(false);
        let mut ridge = RidgeCV::new();
        assert!(matches!(
            LinearExplainer::new(&ridge, &ds).try_shap_values(&ds),
            Err(ModelError::NotFitted { .. })
        ));
        ridge.fit(&ds, "y");
        assert!(
            TreeExplainer::new(&ridge)
                .try_shap_values(&ds)
                .unwrap_err()
                .to_string()
                .contains("LinearExplainer")
        );
        let mut tree = DecisionTreeRegressor::new();
        assert!(matches!(
            TreeExplainer::new(&tree).try_shap_values(&ds),
            Err(ModelError::NotFitted { .. })
        ));
        tree.fit(&ds, "y");
        assert!(
            LinearExplainer::new(&tree, &ds)
                .try_shap_values(&ds)
                .unwrap_err()
                .to_string()
                .contains("TreeExplainer")
        );
        let classes: Dataset = table().drop(&["y"]);
        let mut ada = AdaBoostClassifier::new().n_estimators(3);
        ada.fit(&classes, "class");
        assert!(matches!(
            TreeExplainer::new(&ada).try_shap_values(&classes),
            Err(ModelError::NoExplanation { .. })
        ));
    }
}
