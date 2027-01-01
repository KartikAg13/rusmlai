//! Audit checks: persistence.

use super::*;

#[test]
fn a_one_class_tree_saves_and_loads() {
    // scikit-learn fits and predicts a target of one class.
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => ["a", "a", "a"]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let path = std::env::temp_dir().join(format!(
        "rusmlai-audit-one-class-{}.model",
        std::process::id()
    ));
    tree.save(&path);
    let loaded = DecisionTreeClassifier::load(&path);
    assert_eq!(loaded.predict(&data), tree.predict(&data));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_pipeline_of_a_stack_is_not_saved() {
    let data = ds(
        df!("x" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y" => [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
    );
    let stack = StackingRegressor::new()
        .add("lr", LinearRegression::new())
        .cv(2);
    let mut pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        stack,
    );
    pipe.fit(&data, "y");
    let path =
        std::env::temp_dir().join(format!("rusmlai-audit-stack-{}.model", std::process::id()));
    assert!(matches!(
        pipe.try_save(&path),
        Err(ModelError::CantSave { .. })
    ));
    assert!(!path.exists());
}

#[test]
fn infinite_settings_survive_params() {
    let imputer = SimpleImputer::new()
        .strategy("constant")
        .fill_value(f64::INFINITY);
    let json: String = serde_json::to_string(&imputer).unwrap();
    let mut back: SimpleImputer = serde_json::from_str(&json).unwrap();
    let data = ds(df!("x" => [None, Some(1.0)]).unwrap());
    assert_eq!(back.fit_transform(&data).to_list("x"), [f64::INFINITY, 1.0]);
}

#[test]
fn a_bag_of_pipelines_reloads_each_copys_preprocessing() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13) * 100.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.02 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        Ridge::new(),
    );
    let mut bag = BaggingRegressor::new(pipe.clone());
    bag.fit(&data, "y");
    let mut weights: Vec<u8> = Vec::new();
    bag.write_weights(&mut weights).unwrap();
    let mut back = BaggingRegressor::new(pipe.clone());
    back.try_load(bag.learned(), &weights, "y").unwrap();
    assert_eq!(back.predict(&data), bag.predict(&data));
    // A record without the copies' preprocessing (an older cache line) trains again.
    let mut old = bag.learned();
    old.as_object_mut().unwrap().remove("preps_");
    assert!(
        BaggingRegressor::new(pipe)
            .try_load(old, &weights, "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("a bag of pipelines without each copy's p"#))
    );
}

#[test]
fn two_bags_of_pipelines_on_other_columns_are_two_fits() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("bag_prep_key");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    let mut text: String = "x,z,y\n".into();
    for i in 0..40 {
        text += &format!("{},{},{}\n", i * 7 % 13, i * 5 % 11, 2 * (i * 7 % 13) + 1);
    }
    std::fs::write(&csv, text).unwrap();
    let data: Dataset = read_csv(&csv);
    let on = |column: &str| {
        Pipeline::new(
            ColumnTransformer::new().add(column, &[column], steps![StandardScaler::new()]),
            Ridge::new(),
        )
    };
    let mut by_x = BaggingRegressor::new(on("x"));
    by_x.fit(&data, "y");
    let mut by_z = BaggingRegressor::new(on("z"));
    by_z.fit(&data, "y");
    // A bag of z trained on z: the x bag's run (same Ridge, same rows) is another fit.
    let mut alone = BaggingRegressor::new(on("z"));
    alone.try_train(&data, "y").unwrap();
    assert_eq!(by_z.predict(&data), alone.predict(&data));
    assert_ne!(by_z.predict(&data), by_x.predict(&data));
}

#[test]
fn a_dummy_regressor_loads_the_loss_of_the_run_it_loads() {
    let mut a = DummyRegressor::new();
    a.fit(&ds(df!("x" => [0.0, 0.0], "y" => [1.0, 3.0]).unwrap()), "y");
    let mut b = DummyRegressor::new();
    b.fit(&ds(df!("x" => [0.0, 0.0], "y" => [1.0, 9.0]).unwrap()), "y");
    a.try_load(b.learned(), &[], "y").unwrap();
    assert_eq!(a.loss_curve(), b.loss_curve());
    assert_eq!(a.loss_curve(), Some(vec![8.0])); // ½ (4² + 4²) / 2
}

#[test]
fn a_saved_bag_of_pipelines_loads() {
    let x: Vec<f64> = (0..40).map(|i| f64::from(i * 7 % 13)).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("num", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let mut bag = BaggingRegressor::new(pipe).n_estimators(3);
    bag.fit(&data, "y");
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("audit-bag-of-pipelines.model");
    bag.save(&path);
    let loaded = BaggingRegressor::<Pipeline<LinearRegression>>::load(&path);
    assert_eq!(loaded.predict(&data), bag.predict(&data));
    // A bag of plain models refuses it: its copies hold preprocessing.
    assert!(
        BaggingRegressor::<LinearRegression>::try_load_from(&path).is_err_and(
            |e| format!("{e:?}").starts_with(r#"InvalidSetting { setting: "estimator""#)
        )
    );
}

/// A CSV of `y = 2x + 1` on 40 rows, read with its cache.
fn line_csv(name: &str) -> Dataset {
    let dir = scratch(name);
    let mut text: String = "x,y\n".into();
    for i in 0..40 {
        text += &format!("{},{}\n", i * 7 % 13, 2 * (i * 7 % 13) + 1);
    }
    std::fs::write(dir.join("data.csv"), text).unwrap();
    read_csv(dir.join("data.csv"))
}

#[test]
fn a_cache_hit_still_refuses_a_feature_of_another_type() {
    let data: Dataset = line_csv("audit-cache-dtype");
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    // The same counts as a duration hash alike; a fresh fit refuses the column.
    let durations: Dataset = data.assign(&[(
        "x",
        col("x").cast(DataType::Duration(TimeUnit::Microseconds)),
    )]);
    assert!(
        model
            .try_fit(&durations, "y")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"NotNumeric { column: "x""#))
    );
}

#[test]
fn a_failed_csv_export_keeps_the_old_file() {
    let path =
        std::env::temp_dir().join(format!("rusmlai-audit-binary-{}.csv", std::process::id()));
    std::fs::write(&path, "a\n1\n").unwrap();
    let mut data = ds(df!("b" => [&b"x"[..]]).unwrap());
    assert!(
        data.try_to_csv(&path)
            .is_err_and(|e| format!("{e:?}").starts_with("Write {"))
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\n1\n");
    // Through a link: the file it points to changes, the link stays a link.
    #[cfg(unix)]
    {
        let link = path.with_extension("link.csv");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&path, &link).unwrap();
        ds(df!("c" => [2i64]).unwrap()).to_csv(&link);
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "c\n2\n");
        let _ = std::fs::remove_file(&link);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_saved_model_without_its_target_is_refused() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0], "y" => [2.0, 4.0, 6.0]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let path = scratch("no-target").join("model.rusmlai");
    model.save(&path);
    let bytes: Vec<u8> = std::fs::read(&path).unwrap();
    let len: usize = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    let mut head: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    head.as_object_mut().unwrap().remove("target");
    let head: Vec<u8> = serde_json::to_vec(&head).unwrap();
    let mut out: Vec<u8> = bytes[..12].to_vec();
    out.extend((head.len() as u64).to_le_bytes());
    out.extend(head);
    out.extend(&bytes[20 + len..]);
    std::fs::write(&path, out).unwrap();
    assert!(
        LinearRegression::try_load_from(&path)
            .is_err_and(|e| e.to_string().contains("it names no target"))
    );
}

#[test]
fn scoring_a_cached_model_does_not_repeat_the_fit_warning() {
    let dir = scratch("audit-score-quiet");
    let rows: Vec<String> = (0..60)
        .map(|i| format!("{i},{},{}", i % 7, (i % 7) * 2))
        .collect();
    std::fs::write(
        dir.join("t.csv"),
        format!("zq_id,x,y\n{}\n", rows.join("\n")),
    )
    .unwrap();
    let data: Dataset = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let _ = take_warnings();
    model.score(&data, "y");
    let again: Vec<String> = take_warnings()
        .into_iter()
        .filter(|w| w.contains("zq_id"))
        .collect();
    assert!(again.is_empty(), "{again:?}");
}

#[test]
fn a_loaded_cv_model_checks_what_it_reads() {
    let x: Vec<f64> = (0..40)
        .map(|i| f64::from(i % 10) + f64::from(i) * 0.01)
        .collect();
    let y: Vec<i64> = (0..40)
        .map(|i| i64::from(i % 10 > 4 || i % 7 == 0))
        .collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let mut logistic = LogisticRegressionCV::new().cv(2).Cs([0.5, 1.0]);
    logistic.fit(&data, "y");
    let mut learned = logistic.learned();
    // A fold that scored nothing is written as null, and reads back as NaN.
    learned["scores_"][0][0] = serde_json::Value::Null;
    let mut back = LogisticRegressionCV::new().cv(2).Cs([0.5, 1.0]);
    let weights: Vec<u8> = Vec::new();
    back.try_load(learned.clone(), &weights, "y").unwrap();
    assert!(back.scores_[0][0].is_nan());
    // An iteration row of another length than Cs_ is refused.
    learned["n_iter_"][0] = serde_json::json!([1]);
    assert!(
        LogisticRegressionCV::new()
            .try_load(learned, &weights, "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("2 values of C and a score grid of 2 fold"#))
    );

    let mut ridge = RidgeCV::new();
    ridge.fit(&data, "y");
    for alpha in [0.0, -1.0] {
        let mut learned = ridge.learned();
        learned["alpha_"] = serde_json::json!(alpha);
        assert!(
            RidgeCV::new()
                .try_load(learned, &[], "y")
                .is_err_and(|e| format!("{e:?}").starts_with(r#"Learned(Error("alpha_"#)),
            "{alpha}"
        );
    }
}

#[test]
fn the_journal_calls_the_training_rows_train_with_a_target_encoder_or_an_unused_column() {
    use rusmlai::metadata::models::{Entry, ModelCache};
    let dir = scratch("audit-journal-train");
    let path = dir.join("t.csv");
    let c: Vec<&str> = (0..60).map(|i| ["u", "v", "w"][i % 3]).collect();
    let y: Vec<f64> = (0..60)
        .map(|i| [1.0, 5.0, 9.0][i % 3] + (i % 5) as f64 * 0.1)
        .collect();
    let x: Vec<f64> = (0..60).map(f64::from).collect();
    let mut frame = df!("c" => c, "x" => x.clone(), "y" => y).unwrap();
    let mut file = std::fs::File::create(&path).unwrap();
    CsvWriter::new(&mut file).finish(&mut frame).unwrap();
    let data = read_csv(&path);
    let mut pipe = Pipeline::new(
        ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new()]),
        LinearRegression::new(),
    );
    pipe.fit(&data, "y");
    pipe.score(&data, "y");
    let last = |data: &Dataset| {
        let entries = ModelCache::of(data).unwrap().entries();
        let fit = entries
            .iter()
            .find_map(|e| {
                if let Entry::Fit(f) = e {
                    Some(f.data.clone())
                } else {
                    None
                }
            })
            .unwrap();
        let score = entries
            .iter()
            .rev()
            .find_map(|e| {
                if let Entry::Score(s) = e {
                    Some(s.data.clone())
                } else {
                    None
                }
            })
            .unwrap();
        (fit, score)
    };
    let (fit, score) = last(&data);
    assert_eq!(
        fit, score,
        "a target-encoded training score is a train score"
    );
    // The same features with another target are other rows: a test score.
    let path3 = dir.join("w.csv");
    let mut frame3 = df!("c" => (0..60).map(|i| ["u", "v", "w"][i % 3]).collect::<Vec<&str>>(), "x" => x.clone(), "y" => x.iter().map(|v| -v).collect::<Vec<f64>>()).unwrap();
    CsvWriter::new(&mut std::fs::File::create(&path3).unwrap())
        .finish(&mut frame3)
        .unwrap();
    pipe.score(&read_csv(&path3), "y");
    let (fit, score) = last(&data);
    assert_ne!(fit, score, "a replaced target is not the training rows");
    // A column the model never read.
    let path2 = dir.join("u.csv");
    let mut frame2 = df!("x" => x.clone(), "y" => x.iter().map(|v| 2.0 * v + 1.0).collect::<Vec<f64>>(), "extra" => x.iter().map(|v| v * v).collect::<Vec<f64>>()).unwrap();
    CsvWriter::new(&mut std::fs::File::create(&path2).unwrap())
        .finish(&mut frame2)
        .unwrap();
    let wide = read_csv(&path2);
    let mut model = LinearRegression::new();
    model.fit(&wide.select(&["x", "y"]), "y");
    model.score(&wide, "y");
    let (fit, score) = last(&wide);
    assert_eq!(
        fit, score,
        "an unused column does not make the training rows test rows"
    );
}

#[test]
fn a_cached_model_with_no_features_is_not_a_fit() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.0, 6.0, 8.0]).unwrap());
    let mut linear = LinearRegression::new();
    linear.fit(&data, "y");
    let mut learned = linear.learned();
    learned["feature_names_in_"] = serde_json::json!([]);
    learned["coef_"] = serde_json::json!([]);
    assert!(
        LinearRegression::new()
            .try_load(learned, &[], "y")
            .is_err_and(
                |e| format!("{e:?}").starts_with(r#"Learned(Error("0 coefficients for 0 features"#)
            )
    );
    let labelled = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => ["a", "b", "a", "b"]).unwrap());
    let mut logistic = LogisticRegression::new();
    logistic.fit(&labelled, "y");
    let mut learned = logistic.learned();
    learned["feature_names_in_"] = serde_json::json!([]);
    learned["coef_"] = serde_json::json!([[]]);
    assert!(
        LogisticRegression::new()
            .try_load(learned, &[], "y")
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("2 classes, 1 coefficient rows and 1 inte"#))
    );
}

#[test]
fn a_file_of_one_pipeline_does_not_load_as_two_or_the_other_way_round() {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i * 7 % 13) * 100.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.02 * v + 1.0).collect();
    let data = ds(df!("x" => x, "y" => y).unwrap());
    let one = || {
        Pipeline::new(
            ColumnTransformer::new()
                .add("s", &["x"], steps![StandardScaler::new()])
                .verbose_feature_names_out(false),
            Ridge::new(),
        )
    };
    let mut single = one();
    single.fit(&data, "y");
    let mut double = Pipeline::new(
        ColumnTransformer::new()
            .add("m", &["x"], steps![MinMaxScaler::new()])
            .verbose_feature_names_out(false),
        one(),
    );
    double.fit(&data, "y");
    let dir = scratch("audit-pipeline-levels");
    single.save(dir.join("one.rusmlai"));
    double.save(dir.join("two.rusmlai"));
    assert!(
        Pipeline::<Pipeline<Ridge>>::try_load_from(dir.join("one.rusmlai"))
            .is_err_and(|e| format!("{e:?}")
                .starts_with(r#"Learned(Error("its preprocessing has one level(s) of Pi"#))
    );
    assert!(
        Pipeline::<Ridge>::try_load_from(dir.join("two.rusmlai")).is_err_and(|e| format!("{e:?}")
            .starts_with(r#"Learned(Error("its preprocessing has two or more level("#))
    );
    assert!(Pipeline::<Ridge>::try_load_from(dir.join("one.rusmlai")).is_ok());
    assert!(Pipeline::<Pipeline<Ridge>>::try_load_from(dir.join("two.rusmlai")).is_ok());
}

#[test]
fn a_linear_fit_with_an_infinite_loss_loads_again() {
    // ‖y − ȳ‖² of [0, 1e200] is inf: written as null, which `loss_curve_` refused on load.
    let data = ds(df!("x" => [1.0, 2.0], "y" => [0.0, 1e200]).unwrap());
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    let mut loaded = LinearRegression::new();
    let learned = serde_json::from_str(&serde_json::to_string(&model.learned()).unwrap()).unwrap();
    loaded.try_load(learned, &[], "y").unwrap();
    assert_eq!(loaded.predict(&data), model.predict(&data));
}

#[test]
fn a_boxed_pipeline_saves_its_preprocessing() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [2.0, 4.1, 5.9, 8.0]).unwrap());
    let pipe = Pipeline::new(
        ColumnTransformer::new().add("x", &["x"], steps![StandardScaler::new()]),
        LinearRegression::new(),
    );
    let mut boxed: Box<dyn rusmlai::models::AnyModel> = Box::new(pipe.clone());
    boxed.fit(&data, "y");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("audit-boxed-pipeline.model");
    boxed.save(&path);
    let mut fitted = pipe;
    fitted.fit(&data, "y");
    assert_eq!(
        Pipeline::<LinearRegression>::load(&path).predict(&data),
        fitted.predict(&data)
    );
}

#[test]
fn a_score_against_another_target_is_no_train_score() {
    let dir = scratch("audit-other-target");
    std::fs::write(
        dir.join("t.csv"),
        "x,y,y2\n1,2,5\n2,4,1\n3,6,7\n4,8,2\n5,10,9\n",
    )
    .unwrap();
    let data = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data.drop(&["y2"]), "y");
    // The rows of the fit with another target: their metrics are of y2, so not a train score.
    let _ = model.score(&data, "y2");
    let _ = model.score(&data.drop(&["y2"]), "y");
    let lines: Vec<serde_json::Value> =
        std::fs::read_to_string(dir.join("metadata/t.models.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    let fit = lines.iter().find(|l| l["kind"] == "fit").unwrap()["data"].clone();
    let scores: Vec<bool> = lines
        .iter()
        .filter(|l| l["kind"] == "score")
        .map(|l| l["data"] == fit)
        .collect();
    assert_eq!(scores, [false, true]);
}

#[test]
fn the_journal_and_run_handle_follow_the_index() {
    let dir = scratch("audit-journal-index");
    std::fs::write(
        dir.join("t.csv"),
        "a,b,y\n1,5,2\n2,3,4\n3,8,6\n4,1,8\n5,2,11\n",
    )
    .unwrap();
    let data = read_csv(dir.join("t.csv"));
    let mut model = LinearRegression::new();
    model.fit(&data, "y");
    // Columns in another order are the same rows: a train score.
    let _ = model.score(&data, "y");
    let _ = model.score(&data.select(&["b", "a", "y"]), "y");
    let lines: Vec<serde_json::Value> =
        std::fs::read_to_string(dir.join("metadata/t.models.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    let fit = lines.iter().find(|l| l["kind"] == "fit").unwrap()["data"].clone();
    assert!(
        lines
            .iter()
            .filter(|l| l["kind"] == "score")
            .all(|l| l["data"] == fit)
    );
    // Its weights and journal deleted, a refit writes both again.
    std::fs::remove_dir_all(dir.join("metadata/models")).unwrap();
    std::fs::remove_file(dir.join("metadata/t.journal.html")).unwrap();
    LinearRegression::new().fit(&data, "y");
    assert!(dir.join("metadata/t.journal.html").exists());
    // An index that can't be written: the model fits, with no run that points at nothing.
    let dir = scratch("audit-journal-unwritable");
    std::fs::write(
        dir.join("t.csv"),
        "a,b,y\n1,5,2\n2,3,4\n3,8,6\n4,1,8\n5,2,11\n",
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("metadata/t.models.jsonl")).unwrap();
    let mut model = LinearRegression::new();
    model.fit(&read_csv(dir.join("t.csv")), "y");
    assert!(model.run().is_none());
}

#[test]
fn append_after_incomplete_record_spares_the_new_record() {
    use rusmlai::metadata::utils::{append_jsonl, read_jsonl, write_jsonl};
    use std::{fs::File, io::Write};
    let dir = std::env::temp_dir().join(format!("rusmlai-scoped-journal-{}", std::process::id()));
    let path = dir.join("plots.jsonl");
    write_jsonl(&path, (21, 31), &[7u32]).unwrap();
    File::options()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"{\"truncated\":")
        .unwrap();
    assert_eq!(read_jsonl::<u32>(&path, (21, 31)).unwrap(), [7]);
    append_jsonl(&path, &11u32).unwrap();
    let records = read_jsonl::<u32>(&path, (21, 31)).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(records, [7, 11]);
}
