//! The training journal (`Dataset::journal`), the model cache it reads and `load_run`.

mod common;

use rusmlai::metadata::models::{Entry, ModelCache};
use rusmlai::{
    polars::prelude::{col, lit},
    prelude::*,
    steps,
};

fn fit_ids(cache: &ModelCache) -> Vec<String> {
    (cache.entries().into_iter())
        .filter_map(|e| match e {
            Entry::Fit(fit) => Some(fit.id),
            _ => None,
        })
        .collect()
}

#[test]
fn a_run_whose_weights_file_is_gone_trains_again_without_a_second_card() {
    let csv = common::scratch_csv("journal-lost-weights");
    let ds = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let cache = ModelCache::of(&ds).unwrap();
    let mut model = LinearRegression::new();
    model.fit(&ds, "cgpa");
    let ids: Vec<String> = fit_ids(&cache);
    assert_eq!(ids.len(), 1);
    std::fs::remove_file(cache.learned_path(&ids[0])).unwrap();
    let mut again = LinearRegression::new();
    again.fit(&ds, "cgpa");
    assert_eq!(again.coef_, model.coef_);
    // The run trained again and its file is back, under the one index line it had.
    assert!(cache.learned_path(&ids[0]).exists());
    assert_eq!(fit_ids(&cache), ids);
    again.load_run(&ds, "r01");
}

#[test]
fn load_run_restores_settings_and_weights_and_refuses_what_does_not_match() {
    let csv = common::scratch_csv("journal-load-run");
    let ds = read_csv(&csv).select(&["age", "cgpa"]).dropna(&[]);
    let mut model = Ridge::new().alpha(0.5);
    model.fit(&ds, "cgpa");
    let mut back = Ridge::new();
    back.load_run(&ds, "r01");
    assert_eq!(
        (back.coef_.clone(), back.params()["alpha"].clone()),
        (model.coef_.clone(), model.params()["alpha"].clone())
    );
    // Another model's run, a dataset without the run's features, and a broken weights file:
    // each is refused, and the model keeps its own settings.
    let error = LinearRegression::new()
        .try_load_run(&ds, "r01")
        .unwrap_err();
    assert!(
        matches!(&error, ModelError::RunMismatch { reason, .. } if reason.contains("run of Ridge")),
        "{error}"
    );
    let mut other = Ridge::new().alpha(3.0);
    let error = other
        .try_load_run(&ds.select(&["cgpa"]), "r01")
        .unwrap_err();
    assert!(
        matches!(&error, ModelError::RunMismatch { reason, .. } if reason.contains("age")),
        "{error}"
    );
    let cache = ModelCache::of(&ds).unwrap();
    std::fs::write(
        cache.learned_path(&fit_ids(&cache)[0]),
        b"{\"coef_\": \"broken\"}",
    )
    .unwrap();
    assert!(other.try_load_run(&ds, "r01").is_err_and(|e| {
        format!("{e:?}").starts_with(r#"Learned(Error("invalid type: string \"broken\", expected"#)
    }));
    assert_eq!(other.params()["alpha"], 3.0);
}

/// Fits, scores, and compares what the score recorded with `predict` and `predict_proba`.
fn records_what_it_predicts<M: Classifier>(mut model: M, ds: &Dataset, cache: &ModelCache) {
    let scores = || {
        cache.entries().into_iter().filter_map(|e| match e {
            Entry::Score(score) => Some(score.metrics),
            _ => None,
        })
    };
    model.fit(ds, "y");
    let before: usize = scores().count();
    let accuracy: f64 = model.score(ds, "y");
    assert_eq!(scores().count(), before + 1, "{}", model.name());
    let recorded = scores().next_back().unwrap();
    let y = ds.dataframe().column("y").unwrap().as_materialized_series();
    assert_eq!(
        accuracy,
        accuracy_score(y, &model.predict(ds)),
        "{}",
        model.name()
    );
    assert_eq!(recorded["accuracy"], accuracy, "{}", model.name());
    assert_eq!(
        recorded["log_loss"],
        log_loss(y, &model.predict_proba(ds)),
        "{}",
        model.name()
    );
}

#[test]
fn score_records_what_predict_and_predict_proba_give() {
    // The tree models and the bags compute both in one pass for `score`.
    let csv = common::scratch_csv("journal-score");
    let x: Vec<f64> = (0..90).map(|i| (i % 30) as f64).collect();
    let z: Vec<f64> = (0..90).map(|i| (i * 7 % 11) as f64).collect();
    // Three classes with some rows in the wrong one, so the probabilities differ from 0 and 1.
    let y: Vec<&str> = (0..90)
        .map(|i| ["a", "b", "c"][(i % 30 / 10 + usize::from(i % 7 == 0)) % 3])
        .collect();
    let mut ds = Dataset::new(df!("x" => x, "z" => z, "y" => y).unwrap(), "");
    ds.to_csv(&csv);
    let cache = ModelCache::of(&ds).unwrap();
    let tree = || DecisionTreeClassifier::new().max_depth(2);
    records_what_it_predicts(tree(), &ds, &cache);
    records_what_it_predicts(
        RandomForestClassifier::new().n_estimators(5).max_depth(2),
        &ds,
        &cache,
    );
    records_what_it_predicts(
        ExtraTreesClassifier::new().n_estimators(5).max_depth(2),
        &ds,
        &cache,
    );
    records_what_it_predicts(BaggingClassifier::new(tree()).n_estimators(5), &ds, &cache);
    records_what_it_predicts(
        HistGradientBoostingClassifier::new().max_iter(3),
        &ds,
        &cache,
    );
    records_what_it_predicts(XGBClassifier::new().n_estimators(3), &ds, &cache);
    records_what_it_predicts(LGBMClassifier::new().n_estimators(3), &ds, &cache);
    records_what_it_predicts(CatBoostClassifier::new().iterations(3), &ds, &cache);
    records_what_it_predicts(AdaBoostClassifier::new().n_estimators(5), &ds, &cache);
}

/// A ranker's default path: a CSV, a fit, a score. The column of the queries is no feature, but
/// it is part of what the model learned from.
#[test]
fn a_ranker_is_cached_by_its_queries_too() {
    let csv = common::scratch_csv("journal-ranker");
    let rows = 0..60_i64;
    let mut ds = Dataset::new(
        df!(
            "query" => rows.clone().map(|i| i / 6).collect::<Vec<i64>>(),
            "a" => rows.clone().map(|i| (i * 7 % 11) as f64).collect::<Vec<f64>>(),
            "b" => rows.clone().map(|i| (i * 5 % 13) as f64).collect::<Vec<f64>>(),
            "fits" => rows.map(|i| (i * 7 % 11 + i * i % 7) / 5).collect::<Vec<i64>>(),
        )
        .unwrap(),
        "",
    );
    ds.to_csv(&csv);
    let ds = read_csv(&csv);
    let cache = ModelCache::of(&ds).unwrap();
    let others = ds.assign(&[("query", col("query") % lit(7))]);
    check(&ds, &others, &cache, || {
        XGBRanker::new("query")
            .n_estimators(5)
            .min_child_weight(0.0)
    });
    let prep = || ColumnTransformer::new().add("num", &["a", "b"], steps![StandardScaler::new()]);
    check(&ds, &others, &cache, || {
        Pipeline::new(
            prep(),
            LGBMRanker::new("query")
                .n_estimators(5)
                .min_child_samples(2),
        )
    });

    fn check<M: Regressor>(
        ds: &Dataset,
        others: &Dataset,
        cache: &ModelCache,
        model: impl Fn() -> M,
    ) {
        let before: usize = fit_ids(cache).len();
        let answers = |m: &M| m.predict(ds).f64().unwrap().to_vec();
        let (mut one, mut again, mut other): (M, M, M) = (model(), model(), model());
        one.fit(ds, "fits");
        again.fit(ds, "fits");
        assert_eq!(
            fit_ids(cache).len(),
            before + 1,
            "the second fit is the first one's run"
        );
        assert_eq!(answers(&again), answers(&one));
        // The same rows in other queries are another fit.
        other.fit(others, "fits");
        assert_eq!(fit_ids(cache).len(), before + 2);
        assert_ne!(answers(&other), answers(&one));

        let ndcg: f64 = one.score(ds, "fits");
        let (fit, score) =
            (cache.entries().into_iter()).fold((None, None), |(fit, score), e| match e {
                Entry::Fit(f) if f.id == fit_ids(cache)[before] => (Some(f), score),
                Entry::Score(s) => (fit, Some(s)),
                _ => (fit, score),
            });
        let (fit, score) = (fit.unwrap(), score.unwrap());
        assert_eq!(
            (score.id, score.data, score.metrics["ndcg"]),
            (fit.id, fit.data, ndcg),
            "a train score of this run"
        );
        assert_eq!(score.metrics.len(), 1);

        let mut back: M = model();
        back.load_run(ds, &format!("r{:02}", before + 1));
        assert_eq!(answers(&back), answers(&one));
        // An identifier column is left out of the features, but never the queries.
        let mut marked: Dataset = ds.select(&["query", "a", "b", "fits"]);
        marked.set_role("query", ColumnRole::Identifier);
        model().fit(&marked, "fits");
    }
    assert!(
        std::fs::read_to_string(common::cache_file(&csv, ".journal.html"))
            .unwrap()
            .contains("ndcg")
    );
}
