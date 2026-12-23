//! Property tests: stats against Polars' own expressions, category invariants, the JSONL cache
//! format, and `select` / `drop` on random column subsets.

use std::{fs, path::PathBuf};

use polars::prelude::*;
use proptest::{collection::vec, option, prelude::*, sample::subsequence};
use rusmlai::{
    metadata::{
        dataset::stats::{CategoricalStats, ColumnStats, NumericStats},
        utils::{read_jsonl, unwrap_f64, write_jsonl},
    },
    prelude::*,
};

fn close(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn numeric(values: &[Option<f64>]) -> NumericStats {
    let frame: DataFrame = df!("x" => values).unwrap();
    match ColumnStats::compute_stats(&frame).unwrap().remove(0) {
        ColumnStats::Numeric(s) => s,
        other => panic!("{other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn numeric_stats_match_polars(values in vec(option::of(-1e6f64..1e6), 0..300)) {
        let ours: NumericStats = numeric(&values);
        let frame: DataFrame = df!("x" => &values).unwrap();
        let q = |p: f64| col("x").quantile(lit(p), QuantileMethod::Linear);
        let polars: DataFrame = frame
            .lazy()
            .select([
                col("x").mean().alias("mean"),
                col("x").min().alias("min"),
                col("x").max().alias("max"),
                col("x").std(1).alias("std"),
                q(0.5).alias("median"),
                q(0.25).alias("q25"),
                q(0.75).alias("q75"),
            ])
            .collect()
            .unwrap();
        let theirs = |name: &str| unwrap_f64(&polars, name).unwrap();
        for (name, value) in [
            ("mean", ours.mean),
            ("min", ours.min),
            ("max", ours.max),
            ("std", ours.std),
            ("median", ours.median),
            ("q25", ours.quantile_25),
            ("q75", ours.quantile_75),
        ] {
            prop_assert!(close(value, theirs(name)), "{name}: {value} vs {}", theirs(name));
        }
    }

    #[test]
    fn categories_add_up_and_sort_with_the_mode_first(
        values in vec(option::of(prop::sample::select(vec!["a", "b", "c", "d", "ë"])), 0..200),
    ) {
        let frame: DataFrame = df!("s" => &values).unwrap();
        let c: CategoricalStats = match ColumnStats::compute_stats(&frame).unwrap().remove(0) {
            ColumnStats::Categorical(c) => c,
            other => panic!("{other:?}"),
        };
        let total: u64 = c.categories.iter().map(|(_, n)| n).sum();
        prop_assert_eq!(total as usize, values.iter().flatten().count());
        prop_assert_eq!(c.unique_count, c.categories.len());
        for pair in c.categories.windows(2) {
            prop_assert!(pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 < pair[1].0));
        }
        prop_assert_eq!(&c.mode, &c.categories.first().map(|(n, _)| n.clone()).unwrap_or_default());
    }

    #[test]
    fn select_and_drop_split_the_columns(
        picked in subsequence(vec!["id", "name", "age", "cgpa", "batch", "passed"], 1..6),
    ) {
        let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
        prop_assert_eq!(ds.select(&picked).columns(), picked.clone());
        let rest: Vec<String> = ds.columns().into_iter().filter(|c| !picked.contains(&c.as_str())).collect();
        prop_assert_eq!(ds.drop(&picked).columns(), rest); // the others, in their order
    }
}

proptest! {
    #[test]
    fn jsonl_round_trips_and_a_cut_keeps_earlier_lines(
        entries in vec(vec(any::<u16>(), 0..5), 0..10),
        cut in any::<prop::sample::Index>(),
    ) {
        let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("properties");
        fs::create_dir_all(&dir).unwrap();
        let path: PathBuf = dir.join("cache.jsonl");
        write_jsonl(&path, (7, 8), &entries).unwrap();
        prop_assert_eq!(read_jsonl::<Vec<u16>>(&path, (7, 8)), Some(entries.clone()));

        // A crash mid-write leaves a prefix of the file: every whole line before the cut survives.
        let text: String = fs::read_to_string(&path).unwrap();
        let header: usize = text.find('\n').unwrap() + 1;
        let at: usize = header + cut.index(text.len() - header + 1);
        fs::write(&path, &text[..at]).unwrap();
        let kept: Vec<Vec<u16>> = read_jsonl(&path, (7, 8)).unwrap();
        let whole: usize = text[header..at].matches('\n').count();
        prop_assert!(kept.len() == whole || kept.len() == whole + 1); // + a last line cut before its "\n"
        prop_assert_eq!(&kept[..whole], &entries[..whole]);
    }
}

/// The rows of each fold as plain numbers.
fn rows(fold: &[IdxSize]) -> Vec<usize> {
    fold.iter().map(|&i| i as usize).collect()
}

/// `folds` cut `0..n` into test sets that do not overlap and together hold every row once;
/// each fold trains on exactly the other rows.
fn partitions(folds: &[(Vec<IdxSize>, Vec<IdxSize>)], n: usize) -> Result<(), TestCaseError> {
    let mut seen: Vec<usize> = vec![0; n];
    for (train, test) in folds {
        let (train, test): (Vec<usize>, Vec<usize>) = (rows(train), rows(test));
        test.iter().for_each(|&i| seen[i] += 1);
        let mut rest: Vec<usize> = (0..n).filter(|i| !test.contains(i)).collect();
        let mut sorted: Vec<usize> = train.clone();
        sorted.sort_unstable();
        rest.sort_unstable();
        prop_assert_eq!(sorted, rest, "a fold trains on the rows it does not test");
    }
    prop_assert!(
        seen.iter().all(|&k| k == 1),
        "every row is tested once: {:?}",
        seen
    );
    Ok(())
}

fn numbers(values: &[f64]) -> Series {
    Series::new("y".into(), values)
}

/// Scores with ties (rounded to a step of 0.5) and binary labels holding both classes.
fn scored() -> impl Strategy<Value = (Vec<f64>, Vec<i64>)> {
    (2usize..120).prop_flat_map(|n| {
        (
            vec((-10i32..10).prop_map(|s| f64::from(s) / 2.0), n),
            vec(0i64..2, n),
        )
            .prop_filter("both classes", |(_, y)| y.contains(&0) && y.contains(&1))
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn kfold_cuts_every_row_into_one_test_set(
        n in 2usize..200,
        k in 2usize..10,
        shuffle in any::<bool>(),
        seed in any::<u32>(),
    ) {
        prop_assume!(k <= n);
        let ds: Dataset = Dataset::new(df!("x" => vec![0.0; n]).unwrap(), "");
        let folds = KFold::new().n_splits(k).shuffle(shuffle).random_state(u64::from(seed)).split(&ds);
        prop_assert_eq!(folds.len(), k);
        partitions(&folds, n)?;
        let sizes: Vec<usize> = folds.iter().map(|(_, test)| test.len()).collect();
        prop_assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1, "{:?}", sizes);
    }

    #[test]
    fn stratified_kfold_spreads_each_class_evenly(
        counts in vec(5usize..40, 2..4),
        k in 2usize..6,
        shuffle in any::<bool>(),
        seed in any::<u32>(),
    ) {
        // Every class has at least k rows, so every fold can take some of each.
        let labels: Vec<i64> = counts.iter().enumerate().flat_map(|(c, &m)| vec![c as i64; m.max(k)]).collect();
        let n: usize = labels.len();
        let ds: Dataset = Dataset::new(df!("y" => &labels).unwrap(), "");
        let folds = StratifiedKFold::new().n_splits(k).shuffle(shuffle).random_state(u64::from(seed)).split(&ds, "y");
        partitions(&folds, n)?;
        for class in 0..counts.len() as i64 {
            let per_fold: Vec<usize> = folds.iter().map(|(_, test)| rows(test).iter().filter(|&&i| labels[i] == class).count()).collect();
            prop_assert!(per_fold.iter().max().unwrap() - per_fold.iter().min().unwrap() <= 1, "class {}: {:?}", class, per_fold);
        }
    }

    #[test]
    fn train_test_split_is_an_exact_partition(n in 10usize..300, share in 0.1f64..0.9, seed in any::<u32>()) {
        let ids: Vec<i64> = (0..n as i64).collect();
        let ds: Dataset = Dataset::new(df!("id" => &ids).unwrap(), "");
        let (train, test): (Dataset, Dataset) = train_test_split(&ds, share, u64::from(seed), "");
        prop_assert_eq!(test.height(), (n as f64 * share).ceil() as usize, "scikit-learn rounds the test side up");
        let mut all: Vec<f64> = train.to_list("id");
        all.extend(test.to_list("id"));
        all.sort_by(f64::total_cmp);
        prop_assert_eq!(all, (0..n).map(|i| i as f64).collect::<Vec<f64>>());
    }

    #[test]
    fn roc_auc_of_the_flipped_scores_is_one_minus_it((scores, y) in scored()) {
        let flipped: Vec<f64> = scores.iter().map(|s| -s).collect();
        let labels: Series = Series::new("y".into(), &y);
        let auc: f64 = roc_auc_score(&labels, &numbers(&scores));
        // The AUC is the share of (positive, negative) pairs in the right order, a tie as half.
        let (mut right, mut pairs): (f64, f64) = (0.0, 0.0);
        for (s1, _) in scores.iter().zip(&y).filter(|(_, y)| **y == 1) {
            for (s0, _) in scores.iter().zip(&y).filter(|(_, y)| **y == 0) {
                right += if s1 > s0 { 1.0 } else if s1 == s0 { 0.5 } else { 0.0 };
                pairs += 1.0;
            }
        }
        prop_assert!((auc - right / pairs).abs() < 1e-12, "{} against {} of {} pairs", auc, right, pairs);
        prop_assert!((auc + roc_auc_score(&labels, &numbers(&flipped)) - 1.0).abs() < 1e-12);
        // Only the order counts: a strictly increasing transform changes nothing.
        let stretched: Vec<f64> = scores.iter().map(|s| s * s * s + s).collect();
        prop_assert!((auc - roc_auc_score(&labels, &numbers(&stretched))).abs() < 1e-12);
    }

    #[test]
    fn regression_metrics_are_exact_on_a_perfect_fit(
        y in vec(-1e3f64..1e3, 2..100),
        shift in vec(-1.0f64..1.0, 2..100),
    ) {
        let off: Vec<f64> = y.iter().zip(shift.iter().cycle()).map(|(a, b)| a + b).collect();
        prop_assert_eq!(mean_squared_error(&numbers(&y), &numbers(&y)), 0.0);
        // The mean of the squared residuals, summed directly.
        let direct: f64 = y.iter().zip(&off).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / y.len() as f64;
        let mse: f64 = mean_squared_error(&numbers(&y), &numbers(&off));
        prop_assert!((mse - direct).abs() <= 1e-12 * direct.max(1.0), "{} against {}", mse, direct);
        if y.iter().any(|v| *v != y[0]) {
            prop_assert_eq!(r2_score(&numbers(&y), &numbers(&y)), 1.0);
        }
    }

    #[test]
    fn a_confusion_matrix_counts_every_row(y in vec(0i64..4, 1..100), p in vec(0i64..4, 1..100)) {
        let n: usize = y.len().min(p.len());
        let (y, p): (Series, Series) = (Series::new("y".into(), &y[..n]), Series::new("p".into(), &p[..n]));
        let cells: f64 = confusion_matrix(&y, &p, "").iter().flatten().sum();
        prop_assert_eq!(cells, n as f64);
        let accuracy: f64 = accuracy_score(&y, &p);
        prop_assert!((0.0..=1.0).contains(&accuracy));
    }

    #[test]
    fn scalers_center_and_bound_every_column(values in vec(-1e4f64..1e4, 2..200), constant in any::<bool>()) {
        let values: Vec<f64> = if constant { vec![values[0]; values.len()] } else { values };
        let ds: Dataset = Dataset::new(df!("x" => &values).unwrap(), "");
        let standard: Vec<f64> = StandardScaler::new().fit_transform(&ds).to_list("x");
        let minmax: Vec<f64> = MinMaxScaler::new().fit_transform(&ds).to_list("x");
        let n: f64 = values.len() as f64;
        let mean: f64 = standard.iter().sum::<f64>() / n;
        let std: f64 = (standard.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        prop_assert!(minmax.iter().all(|v| (-1e-12..=1.0 + 1e-12).contains(v)), "{:?}", minmax);
        prop_assert!(mean.abs() < 1e-9, "mean {}", mean);
        if values.iter().all(|v| *v == values[0]) {
            // scikit-learn's rule: a constant column becomes 0 (up to the mean's rounding), not
            // NaN, and not ±1 from dividing that rounding by itself.
            prop_assert!(standard.iter().chain(&minmax).all(|v| v.abs() < 1e-9), "{:?} {:?}", standard, minmax);
        } else {
            prop_assert!((std - 1.0).abs() < 1e-9, "std {}", std);
        }
    }

    #[test]
    fn tree_regressors_predict_inside_the_training_range(
        x in vec(-100f64..100.0, 5..120),
        y in vec(-50f64..50.0, 5..120),
    ) {
        let n: usize = x.len().min(y.len());
        let ds: Dataset = Dataset::new(df!("x" => &x[..n], "y" => &y[..n]).unwrap(), "");
        let (lo, hi): (f64, f64) = y[..n].iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        let probe: Dataset = Dataset::new(df!("x" => [-1e6, -100.0, 0.0, 37.5, 100.0, 1e6]).unwrap(), "");
        let mut tree: DecisionTreeRegressor = DecisionTreeRegressor::new();
        tree.fit(&ds, "y");
        let mut forest: RandomForestRegressor = RandomForestRegressor::new().n_estimators(5);
        forest.fit(&ds, "y");
        for (name, predicted) in [("tree", tree.predict(&probe)), ("forest", forest.predict(&probe))] {
            let predicted: Vec<f64> = predicted.f64().unwrap().into_no_null_iter().collect();
            prop_assert!(predicted.iter().all(|v| (lo - 1e-9..=hi + 1e-9).contains(v)), "{}: {:?} outside [{}, {}]", name, predicted, lo, hi);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Every correlation is in [-1, 1] or NaN, the matrix is symmetric, and a column of one
    /// value (any value, including ones whose mean rounds) has no correlation, as in pandas.
    #[test]
    fn corr_is_bounded_symmetric_and_nan_for_a_constant_column(
        x in vec(-1e4f64..1e4, 3..60),
        value in -1e4f64..1e4,
    ) {
        let y: Vec<f64> = x.iter().enumerate().map(|(i, v)| v * 0.5 + (i % 5) as f64).collect();
        let c: Vec<f64> = vec![value; x.len()];
        let corr: Dataset = Dataset::new(df!("x" => &x, "y" => &y, "c" => &c).unwrap(), "").corr();
        let grid: Vec<Vec<f64>> = ["x", "y", "c"].iter().map(|name| corr.to_list(name)).collect();
        for i in 0..3 {
            for j in 0..3 {
                let r: f64 = grid[i][j];
                prop_assert!(r.is_nan() || (-1.0..=1.0).contains(&r), "{} {} {}", i, j, r);
                prop_assert!(r.to_bits() == grid[j][i].to_bits(), "not symmetric at {} {}", i, j);
            }
        }
        prop_assert!(grid[2].iter().all(|r| r.is_nan()), "constant column: {:?}", grid[2]);
    }
}
