//! The training journal (`Dataset::journal`), the model cache it reads and `load_run`.

mod common;

use rusmlai::metadata::models::{Entry, ModelCache};
use rusmlai::prelude::*;

fn fit_ids(cache: &ModelCache) -> Vec<String> {
    (cache.entries().into_iter())
        .filter_map(|e| match e {
            Entry::Fit(fit) => Some(fit.id),
            Entry::Score(_) => None,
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
    assert_eq!((back.coef_.clone(), back.params()["alpha"].clone()), (model.coef_.clone(), model.params()["alpha"].clone()));
    // Another model's run, a dataset without the run's features, and a broken weights file:
    // each is refused, and the model keeps its own settings.
    let error = LinearRegression::new().try_load_run(&ds, "r01").unwrap_err();
    assert!(matches!(&error, ModelError::RunMismatch { reason, .. } if reason.contains("run of Ridge")), "{error}");
    let mut other = Ridge::new().alpha(3.0);
    let error = other.try_load_run(&ds.select(&["cgpa"]), "r01").unwrap_err();
    assert!(matches!(&error, ModelError::RunMismatch { reason, .. } if reason.contains("age")), "{error}");
    let cache = ModelCache::of(&ds).unwrap();
    std::fs::write(cache.learned_path(&fit_ids(&cache)[0]), b"{\"coef_\": \"broken\"}").unwrap();
    assert!(other.try_load_run(&ds, "r01").is_err());
    assert_eq!(other.params()["alpha"], 3.0);
}
