//! [`permutation_importance`]: how much each column matters to a fitted model.

use polars::prelude::{Column, DataFrame, IdxSize, NamedFrom, Series};
use polars_core::runtime::THREAD_POOL;
use rayon::prelude::*;

use crate::{
    dataset::{Dataset, split::take},
    error::OrFatal,
    models::{
        Model, ModelError,
        folds::{Mt19937, seed_rule},
        rule,
        search::{check_scoring, mean_std, without_replacement},
    },
};

/// How much the score of a fitted model drops when the values of one column are shuffled, for
/// each column of `dataset` but the target, like scikit-learn's `permutation_importance`.
///
/// It works for every model, a `Pipeline` too (whose raw columns it shuffles), and on rows the
/// model never saw, where a column that only helped to learn the noise scores 0 or less. Two
/// columns that say the same thing can both look unimportant: the model still reads the other.
///
/// - `scoring`: a scorer name, or `""` for the model's own score ([`Model::try_evaluate`]).
/// - `n_repeats`: how many times each column is shuffled (scikit-learn's default: 5).
/// - `random_state`: the seed of the shuffles, which are scikit-learn's.
/// - `max_samples`: the share of the rows to score, or a count of 2 or more; `1.0` is every row.
///
/// The table has a row per column, in the order of `dataset`: `feature`, `importances_mean`,
/// `importances_std` and the drop of each shuffle, `repeat0`, `repeat1`, ... (scikit-learn's
/// `importances`). Nothing goes into the model cache.
///
/// ```
/// use rusmlai::prelude::*;
/// let i: Vec<i32> = (0..40).collect();
/// let ds = Dataset::new(
///     df!(
///         "big" => i.iter().map(|i| f64::from(i * 7 % 40)).collect::<Vec<f64>>(),
///         "small" => i.iter().map(|i| f64::from(i * 3 % 5)).collect::<Vec<f64>>(),
///         "noise" => i.iter().map(|i| f64::from(i * 11 % 13)).collect::<Vec<f64>>(),
///         "y" => i.iter().map(|i| f64::from(2 * (i * 7 % 40) + i * 3 % 5)).collect::<Vec<f64>>(),
///     )
///     .unwrap(),
///     "",
/// );
/// let mut model = LinearRegression::new();
/// model.fit(&ds, "y");
/// let result = permutation_importance(&model, &ds, "y", "r2", 5, 42, 1.0);
/// let mean = result.to_list("importances_mean");
/// assert!(mean[0] > 1.5); // R² falls from 1 to below -0.5
/// assert!(mean[1] > 0.0 && mean[1] < 0.02);
/// assert!(mean[2].abs() < 1e-12);
/// let ranked = result.sort_values(&["importances_mean"], &[false]);
/// println!("{ranked}");
/// ```
///
/// Python:
///
/// ```python
/// import numpy as np
/// import pandas as pd
/// from sklearn.inspection import permutation_importance
/// from sklearn.linear_model import LinearRegression
/// i = np.arange(40)
/// X = pd.DataFrame({"big": i * 7 % 40, "small": i * 3 % 5, "noise": i * 11 % 13}, dtype=float)
/// y = 2.0 * X["big"] + X["small"]
/// model = LinearRegression().fit(X, y)
/// result = permutation_importance(model, X, y, scoring="r2", n_repeats=5, random_state=42)
/// mean = result.importances_mean
/// assert mean[0] > 1.5
/// assert 0.0 < mean[1] < 0.02
/// assert abs(mean[2]) < 1e-12
/// ranked = pd.DataFrame({"feature": X.columns, "importances_mean": mean}).sort_values("importances_mean", ascending=False)
/// print(ranked)
/// ```
#[track_caller]
pub fn permutation_importance<M: Model + Sync + ?Sized>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    scoring: &str,
    n_repeats: usize,
    random_state: u64,
    max_samples: f64,
) -> Dataset {
    try_permutation_importance(
        model,
        dataset,
        target,
        scoring,
        n_repeats,
        random_state,
        max_samples,
    )
    .or_fatal()
}

/// [`permutation_importance`] that returns the error.
///
/// # Errors
///
/// [`ModelError::InvalidSetting`] for a bad `scoring`, `n_repeats`, `random_state` or
/// `max_samples`, [`ModelError::NotFitted`] for a model that is not fitted, and what the scorer
/// refuses.
pub fn try_permutation_importance<M: Model + Sync + ?Sized>(
    model: &M,
    dataset: &Dataset,
    target: &str,
    scoring: &str,
    n_repeats: usize,
    random_state: u64,
    max_samples: f64,
) -> Result<Dataset, ModelError> {
    check_scoring(scoring)?;
    seed_rule(random_state)?;
    rule(
        n_repeats >= 1,
        "n_repeats",
        n_repeats,
        "1 shuffle of each column or more",
    )?;
    let n: usize = dataset.height();
    if n == 0 {
        return Err(ModelError::NoRows);
    }
    let size: usize = if max_samples <= 1.0 {
        (max_samples * n as f64) as usize
    } else {
        max_samples as usize
    };
    let fits: bool = (1..=n).contains(&size) && (max_samples <= 1.0 || max_samples.fract() == 0.0);
    rule(
        fits,
        "max_samples",
        format!("{max_samples} of {n} rows"),
        "a share above 0 and up to 1 that keeps a row, or a count of rows up to the table's",
    )?;
    let baseline: f64 = model.try_evaluate(dataset, target, scoring)?;
    // One seed for every column, as scikit-learn: each starts at the same rows and shuffles.
    let mut start: Mt19937 = Mt19937::new(Mt19937::new(random_state).interval((1 << 31) - 1));
    let sample: Option<Dataset> = match size < n {
        true => {
            let rows: Vec<IdxSize> = without_replacement(n as u64, size as u64, &mut start)
                .into_iter()
                .map(|row| row as IdxSize)
                .collect();
            Some(take(dataset, rows)?)
        }
        false => None,
    };
    let rows: &Dataset = sample.as_ref().unwrap_or(dataset);
    let features: Vec<String> = dataset
        .columns()
        .into_iter()
        .filter(|name| name != target && Some(name.as_str()) != model.query())
        .collect();
    let drops = |feature: &String| -> Result<Vec<f64>, ModelError> {
        let mut rng: Mt19937 = start.clone();
        let (column, others): (Dataset, Dataset) =
            (rows.try_select(&[feature])?, rows.try_drop(&[feature])?);
        let mut order: Vec<usize> = (0..size).collect();
        // Each shuffle works on the column the last one left, as in scikit-learn.
        let mut at: Vec<IdxSize> = (0..size as IdxSize).collect();
        (0..n_repeats)
            .map(|_| {
                rng.shuffle(&mut order);
                at = order.iter().map(|i| at[*i]).collect();
                let shuffled: Dataset =
                    others.try_with_column(&take(&column, at.clone())?, feature)?;
                Ok(baseline - model.try_evaluate(&shuffled, target, scoring)?)
            })
            .collect()
    };
    let importances: Vec<Vec<f64>> = THREAD_POOL.install(|| {
        features
            .par_iter()
            .map(drops)
            .collect::<Result<_, ModelError>>()
    })?;
    let (means, stds): (Vec<f64>, Vec<f64>) =
        importances.iter().map(|drops| mean_std(drops)).unzip();
    let height: usize = features.len();
    let mut columns: Vec<Column> = vec![
        Series::new("feature".into(), features).into(),
        Series::new("importances_mean".into(), means).into(),
        Series::new("importances_std".into(), stds).into(),
    ];
    for repeat in 0..n_repeats {
        let drops: Vec<f64> = importances.iter().map(|drops| drops[repeat]).collect();
        columns.push(Series::new(format!("repeat{repeat}").into(), drops).into());
    }
    Ok(Dataset::new(DataFrame::new(height, columns)?, ""))
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::{
        models::{LinearRegression, LogisticRegression, tree::tests::assert_close},
        pipeline::Pipeline,
        preprocess::{ColumnTransformer, StandardScaler},
        steps,
    };

    fn data() -> Dataset {
        let i: Vec<i64> = (0..300).collect();
        let part =
            |by: i64, of: i64| -> Vec<f64> { i.iter().map(|i| (i * by % of) as f64).collect() };
        let y: Vec<f64> = i
            .iter()
            .map(|i| (2 * (i * 7 % 11) - i * 5 % 13 + i % 4) as f64)
            .collect();
        let class: Vec<&str> = y
            .iter()
            .map(|y| if *y > 6.0 { "hi" } else { "lo" })
            .collect();
        Dataset::new(df!("a" => part(7, 11), "b" => part(5, 13), "c" => part(3, 17), "y" => y, "class" => class).unwrap(), "")
    }

    /// scikit-learn 1.9.1: analysis/2026-12-22/new-features/importance_parity.py.
    #[test]
    fn importances_are_scikit_learn_s() {
        let ds: Dataset = data().drop(&["class"]);
        let mut model: LinearRegression = LinearRegression::new();
        model.try_train(&ds, "y").unwrap();
        let close = |result: Dataset, means: [f64; 3], stds: [f64; 3], last: (&str, [f64; 3])| {
            assert_eq!(
                result
                    .dataframe()
                    .column("feature")
                    .unwrap()
                    .str()
                    .unwrap()
                    .iter()
                    .flatten()
                    .collect::<Vec<&str>>(),
                ["a", "b", "c"]
            );
            assert_close(&result.to_list("importances_mean"), &means, 1e-12);
            assert_close(&result.to_list("importances_std"), &stds, 1e-12);
            assert_close(&result.to_list(last.0), &last.1, 1e-12);
        };
        close(
            permutation_importance(&model, &ds, "y", "r2", 5, 42, 1.0),
            [
                1.4353526165688735,
                0.5178951393397421,
                8.526049376800238e-06,
            ],
            [
                0.07981157418138998,
                0.026088013427011867,
                2.2335185586831583e-05,
            ],
            (
                "repeat4",
                [1.3839832452489804, 0.5422532440354308, 4.59041829484752e-05],
            ),
        );
        close(
            permutation_importance(&model, &ds, "y", "neg_mean_absolute_error", 3, 7, 1.0),
            [6.494051107372183, 3.2550984189845864, 0.000204306169683847],
            [
                0.2656818712475426,
                0.09804343075093133,
                0.0005682333523446196,
            ],
            (
                "repeat2",
                [6.455130522684871, 3.3637400661376198, 0.0004271856275208652],
            ),
        );
        // A share and a count of the rows, each drawn another way.
        close(
            permutation_importance(&model, &ds, "y", "", 5, 42, 0.4),
            [
                1.5453992218481911,
                0.4329279705201188,
                0.0011121209409457266,
            ],
            [
                0.09419960245248572,
                0.04500987458026406,
                3.3428855081866674e-05,
            ],
            (
                "repeat4",
                [
                    1.4638643386509722,
                    0.47599126788630963,
                    0.0010885029476498387,
                ],
            ),
        );
        close(
            permutation_importance(&model, &ds, "y", "", 2, 42, 299.0),
            [
                1.3518659409483422,
                0.5021309947240403,
                0.00020064118299112366,
            ],
            [
                0.02335740621169813,
                0.017001635009776028,
                9.145530823762016e-06,
            ],
            (
                "repeat1",
                [
                    1.328508534736644,
                    0.5191326297338164,
                    0.00019149565216736164,
                ],
            ),
        );
        let ds: Dataset = data().drop(&["y"]);
        let prep: ColumnTransformer =
            ColumnTransformer::new().add("num", &[], steps![StandardScaler::new()]);
        let mut pipe = Pipeline::new(prep, LogisticRegression::new().tol(1e-10));
        pipe.try_train(&ds, "class").unwrap();
        let result: Dataset = permutation_importance(&pipe, &ds, "class", "roc_auc", 4, 42, 1.0);
        assert_close(
            &result.to_list("importances_mean"),
            &[
                0.41745840581649485,
                0.09386569427717562,
                0.00013381506757662032,
            ],
            1e-9,
        );
        assert_close(
            &result.to_list("importances_std"),
            &[
                0.010210568530155058,
                0.002920580697018658,
                0.00031619266869076473,
            ],
            1e-9,
        );
    }

    #[test]
    fn what_it_can_t_score_is_an_error() {
        let ds: Dataset = data().drop(&["class"]);
        let mut model: LinearRegression = LinearRegression::new();
        let run = |model: &LinearRegression,
                   ds: &Dataset,
                   scoring: &str,
                   repeats: usize,
                   seed: u64,
                   samples: f64| {
            try_permutation_importance(model, ds, "y", scoring, repeats, seed, samples).unwrap_err()
        };
        assert!(matches!(
            run(&model, &ds, "", 5, 42, 1.0),
            ModelError::NotFitted { .. }
        ));
        model.try_train(&ds, "y").unwrap();
        assert!(matches!(
            run(&model, &ds.iloc(0..0), "", 5, 42, 1.0),
            ModelError::NoRows
        ));
        for (scoring, repeats, seed, samples, name) in [
            ("nope", 5, 42, 1.0, "scoring"),
            ("", 0, 42, 1.0, "n_repeats"),
            ("", 5, 1 << 32, 1.0, "random_state"),
            ("", 5, 42, 0.0, "max_samples"),
            ("", 5, 42, 0.001, "max_samples"),
            ("", 5, 42, 301.0, "max_samples"),
            ("", 5, 42, 2.5, "max_samples"),
            ("", 5, 42, f64::NAN, "max_samples"),
        ] {
            let error: ModelError = run(&model, &ds, scoring, repeats, seed, samples);
            assert!(
                matches!(&error, ModelError::InvalidSetting { setting, .. } if *setting == name),
                "{error}"
            );
        }
    }
}
