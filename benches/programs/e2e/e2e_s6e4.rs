//! End to end on Kaggle S6E4 (3 classes: `Irrigation_Need`, 630,000 rows, local only): load,
//! EDA, charts, preprocessing, every classifier, cross-validation, a grid search, a soft-vote
//! blend, metrics and a submission. `benches/python/e2e_s6e4.py` is the same steps with pandas
//! and scikit-learn; run this one first, and the Python one compares the scores and the times.
//!
//!     cargo run --release --example e2e_s6e4                    # with the journal
//!     RUSMLAI_CACHE=off cargo run --release --example e2e_s6e4  # the time to set beside Python's
//!     E2E_ROWS=5000 cargo run --example e2e_s6e4                # a quick check on the first rows
//!
//! Everything is written to `target/e2e/s6e4-{rows}/`, the cache-off run to `...-nocache/`. rusmlai computes the column stats in
//! `read_csv`, so compare totals rather than the "load" and "eda" sections one by one.

#[path = "mod.rs"]
mod e2e;

use e2e::{Report, column, table};
use rusmlai::polars::prelude::{NamedFrom, Series, col};
use rusmlai::prelude::*;
use rusmlai::steps;

const TARGET: &str = "Irrigation_Need";
const NUMERIC: &[&str] = &[
    "Soil_pH",
    "Soil_Moisture",
    "Organic_Carbon",
    "Electrical_Conductivity",
    "Temperature_C",
    "Humidity",
    "Rainfall_mm",
    "Sunlight_Hours",
    "Wind_Speed_kmh",
    "Field_Area_hectare",
    "Previous_Irrigation_mm",
    "rain_per_degree",
];
const TEXT: &[&str] = &[
    "Soil_Type",
    "Crop_Type",
    "Crop_Growth_Stage",
    "Season",
    "Irrigation_Type",
    "Water_Source",
    "Mulching_Used",
    "Region",
];

/// One more feature, on train and test rows alike; the id is not a feature.
fn engineer(ds: &Dataset) -> Dataset {
    ds.drop(&["id"])
        .assign(&[("rain_per_degree", col("Rainfall_mm") / col("Temperature_C"))])
}

/// The linear models' input: numbers median-filled and scaled, text one-hot.
fn onehot() -> ColumnTransformer {
    ColumnTransformer::new()
        .add(
            "num",
            NUMERIC,
            steps![
                SimpleImputer::new().strategy("median"),
                StandardScaler::new()
            ],
        )
        .add("cat", TEXT, steps![OneHotEncoder::new()])
}

/// The tree models' input: text as category codes, numbers as they are.
fn codes() -> ColumnTransformer {
    ColumnTransformer::new()
        .add("cat", TEXT, steps![OrdinalEncoder::new()])
        .remainder("passthrough")
}

/// Fits `model` on the train rows, scores it on the held-out rows and, given a sample,
/// 5-fold cross-validates it there. Gives the fitted model and its held-out probabilities.
fn compete<M: Classifier + Clone + Send + Sync>(
    report: &mut Report,
    name: &str,
    mut model: M,
    train: &Dataset,
    test: &Dataset,
    sample: Option<&Dataset>,
) -> (M, Option<Dataset>) {
    report.time("training", &format!("{name} fit"), || {
        model.fit(train, TARGET)
    });
    let predicted: Series = report.time("training", &format!("{name} predict"), || {
        model.predict(test)
    });
    // Scored by the model too: the journal shows the metrics that `score` records.
    report.time("training", &format!("{name} score"), || {
        model.score(test, TARGET)
    });
    let truth: Series = column(test, TARGET);
    report.score(
        name,
        "balanced_accuracy",
        balanced_accuracy_score(&truth, &predicted),
    );
    report.score(name, "accuracy", accuracy_score(&truth, &predicted));
    let probabilities: Option<Dataset> = model.has_predict_proba().then(|| {
        report.time("training", &format!("{name} predict_proba"), || {
            model.predict_proba(test)
        })
    });
    if let Some(probabilities) = &probabilities {
        report.score(name, "log_loss", log_loss(&truth, probabilities));
    }
    if let Some(sample) = sample {
        let folds: StratifiedKFold = StratifiedKFold::new().n_splits(5).shuffle(true);
        let scores: Vec<f64> = report.time("cross_validation", name, || {
            cross_val_score(&model, sample, TARGET, folds, "balanced_accuracy")
        });
        report.score(
            name,
            "cv_balanced_accuracy",
            scores.iter().sum::<f64>() / scores.len() as f64,
        );
    }
    (model, probabilities)
}

/// The class whose probability, summed over the models, is the largest.
fn soft_vote(models: &[&Dataset]) -> Series {
    let classes: Vec<String> = models[0].columns();
    let columns: Vec<Vec<Vec<f64>>> = models
        .iter()
        .map(|m| classes.iter().map(|class| m.to_list(class)).collect())
        .collect();
    let picked: Vec<&str> = (0..models[0].shape().0)
        .map(|row| {
            let total = |class: usize| columns.iter().map(|m| m[class][row]).sum::<f64>();
            let best: usize = (0..classes.len())
                .max_by(|&a, &b| total(a).total_cmp(&total(b)))
                .unwrap();
            classes[best].as_str()
        })
        .collect();
    Series::new(TARGET.into(), picked)
}

fn main() {
    let mut report: Report = Report::new("s6e4");
    let dir = report.dir.clone();
    let plots = dir.join("plots");

    // Load.
    let raw: Dataset = report.time("load", "train.csv", || read_csv(dir.join("train.csv")));
    let submit: Dataset = report.time("load", "test.csv", || read_csv(dir.join("test.csv")));

    // Exploring the table.
    report.time("eda", "head, info, describe", || {
        raw.head(5);
        raw.info();
        raw.describe();
    });
    report.time("eda", "value_counts, nunique, unique, isna", || {
        println!("{}", raw.value_counts(TARGET, true));
        println!("{}", raw.nunique());
        println!("{}", raw.unique("Crop_Type"));
        println!("{}", raw.isna().sum());
    });
    report.time("eda", "groupby, pivot_table, melt, get_dummies", || {
        println!(
            "{}",
            raw.groupby(
                &["Crop_Type"],
                &[("Soil_Moisture", "mean"), ("Rainfall_mm", "mean")]
            )
        );
        println!(
            "{}",
            raw.pivot_table("Soil_Moisture", "Crop_Type", "Season", "mean")
        );
        raw.melt(&[TARGET], &["Temperature_C", "Humidity", "Rainfall_mm"])
            .head(5);
        raw.get_dummies(&["Season"]).head(5);
    });
    report.time(
        "eda",
        "tail, nsmallest, max, missing values, shift, diff, round",
        || {
            raw.tail(3);
            println!("{}", raw.nsmallest(5, "Soil_Moisture"));
            println!("{}", raw.select_dtypes("number").max());
            println!("{}", raw.notna().sum());
            let rain: Dataset = raw.select(&["Rainfall_mm"]);
            rain.shift(1).head(3);
            rain.diff(1).head(3);
            rain.dropna(&[]).ffill().bfill().round(1).head(3);
        },
    );
    report.time("eda", "merge, concat", || {
        let means: Dataset = raw
            .groupby(&["Crop_Type"], &[("Soil_Moisture", "mean")])
            .rename(&[("Soil_Moisture", "crop_mean_moisture")]);
        raw.merge(&means, &["Crop_Type"], "left").head(5);
        let both: Dataset = Dataset::concat(&[&raw.select(TEXT), &submit.select(TEXT)]);
        println!("{}", both.nunique());
    });
    report.time("eda", "information_gain", || {
        for (name, gain) in raw.drop(&["id"]).information_gain(TARGET).iter().take(8) {
            println!("{name}: {gain:.4}");
        }
    });

    // Charts, each saved to plots/.
    set_theme("light");
    set_palette("deep");
    report.time("charts", "countplot", || {
        raw.countplot(TARGET, "")
            .title("Irrigation need")
            .save(plots.join("countplot.png"));
    });
    report.time("charts", "pie", || {
        raw.pie("Crop_Type")
            .title("Crops")
            .save(plots.join("pie.png"));
    });
    report.time("charts", "bar", || {
        raw.bar("Crop_Type", "Soil_Moisture", TARGET, "mean")
            .title("Soil moisture by crop and need")
            .save(plots.join("bar.png"));
    });
    report.time("charts", "heatmap", || {
        raw.heatmap("Crop_Type", "Season", "Soil_Moisture", "mean")
            .title("Soil moisture by crop and season")
            .save(plots.join("heatmap.png"));
    });
    report.time("charts", "stripplot", || {
        raw.stripplot(TARGET, "Soil_Moisture", "")
            .title("Soil moisture by need")
            .save(plots.join("stripplot.png"));
    });
    report.time("charts", "missing", || {
        raw.missing()
            .title("Missing values")
            .save(plots.join("missing.png"));
    });

    // Preprocessing: the features, the stratified 80/20 split (scikit-learn's rows) and a
    // sample for cross-validation. Each model's own transforms run inside its pipeline.
    let data: Dataset = report.time("preprocessing", "features", || engineer(&raw));
    let (train, test) = report.time("preprocessing", "train_test_split", || {
        train_test_split(&data, 0.2, 42, TARGET)
    });
    let sample: Dataset = report.time("preprocessing", "cv sample", || {
        train.sample(train.shape().0.min(100_000), 42)
    });
    report.time("preprocessing", "one-hot fit_transform", || {
        let mut prep: ColumnTransformer = onehot();
        prep.fit_transform(&train.drop(&[TARGET])).head(3);
        println!("{:?}", prep.get_feature_names_out());
    });
    report.time("preprocessing", "other encoders and weights", || {
        LabelEncoder::new()
            .fit_transform(&train.select(&[TARGET]))
            .head(3);
        CountEncoder::new()
            .fit_transform(&train.select(TEXT))
            .head(3);
        MaxAbsScaler::new()
            .fit_transform(&train.select(&["Soil_pH", "Soil_Moisture", "Temperature_C"]))
            .head(3);
        let weights: Vec<f64> = compute_sample_weight("balanced", &column(&train, TARGET));
        println!("balanced weights of the first rows: {:?}", &weights[..5]);
    });

    // Every classifier. Boosting goes first: its fit is run r01 of the journal.
    let cv: Option<&Dataset> = Some(&sample);
    let (hgb, hgb_proba) = compete(
        &mut report,
        "HistGradientBoostingClassifier",
        HistGradientBoostingClassifier::new().early_stopping(false),
        &train,
        &test,
        cv,
    );
    let (_, logistic_proba) = compete(
        &mut report,
        "LogisticRegression",
        Pipeline::new(onehot(), LogisticRegression::new()),
        &train,
        &test,
        cv,
    );
    // Cross-validates inside, so it gets no cross-validation of its own.
    compete(
        &mut report,
        "LogisticRegressionCV",
        Pipeline::new(onehot(), LogisticRegressionCV::new()),
        &train,
        &test,
        None,
    );
    compete(
        &mut report,
        "RidgeClassifier",
        Pipeline::new(onehot(), RidgeClassifier::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "DecisionTreeClassifier",
        Pipeline::new(codes(), DecisionTreeClassifier::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "RandomForestClassifier",
        Pipeline::new(codes(), RandomForestClassifier::new().n_estimators(10)),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "ExtraTreesClassifier",
        Pipeline::new(codes(), ExtraTreesClassifier::new().n_estimators(10)),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "BaggingClassifier",
        Pipeline::new(
            codes(),
            BaggingClassifier::new(DecisionTreeClassifier::new()),
        ),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "AdaBoostClassifier",
        Pipeline::new(codes(), AdaBoostClassifier::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "StackingClassifier",
        Pipeline::new(
            codes(),
            StackingClassifier::new()
                .add("logistic", LogisticRegression::new())
                .add(
                    "hgb",
                    HistGradientBoostingClassifier::new().early_stopping(false),
                ),
        ),
        &train,
        &test,
        None,
    );
    compete(
        &mut report,
        "XGBClassifier",
        XGBClassifier::new(),
        &train,
        &test,
        cv,
    );
    let (_, lgbm_proba) = compete(
        &mut report,
        "LGBMClassifier",
        LGBMClassifier::new(),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "CatBoostClassifier",
        CatBoostClassifier::new().iterations(200),
        &train,
        &test,
        cv,
    );

    // A grid search and a soft-vote blend, on the sample.
    let mut search = GridSearchCV::new(HistGradientBoostingClassifier::new().early_stopping(false))
        .param_grid("learning_rate", [0.05, 0.1])
        .param_grid("max_leaf_nodes", [31, 63])
        .cv(3)
        .scoring("balanced_accuracy");
    report.time("search_and_blend", "GridSearchCV", || {
        search.fit(&sample, TARGET)
    });
    println!("best settings: {}", search.best_params_);
    report.score("GridSearchCV", "cv_balanced_accuracy", search.best_score_);

    let voted: Series = report.time("search_and_blend", "cross_val_predict, soft vote", || {
        let folds = || StratifiedKFold::new().n_splits(5).shuffle(true);
        let logistic: Dataset = cross_val_predict(
            &Pipeline::new(onehot(), LogisticRegression::new()),
            &sample,
            TARGET,
            folds(),
            "predict_proba",
        );
        let boosted: Dataset = cross_val_predict(
            &HistGradientBoostingClassifier::new().early_stopping(false),
            &sample,
            TARGET,
            folds(),
            "predict_proba",
        );
        let lightgbm: Dataset = cross_val_predict(
            &LGBMClassifier::new(),
            &sample,
            TARGET,
            folds(),
            "predict_proba",
        );
        soft_vote(&[&logistic, &boosted, &lightgbm])
    });
    report.score(
        "blend",
        "cv_balanced_accuracy",
        balanced_accuracy_score(&column(&sample, TARGET), &voted),
    );

    // Metrics of the blend and of boosting on the held-out rows.
    let truth: Series = column(&test, TARGET);
    let blended: Series = report.time("metrics", "soft vote of the held-out probabilities", || {
        let all = [&logistic_proba, &hgb_proba, &lgbm_proba].map(|p| p.as_ref().unwrap());
        soft_vote(&all)
    });
    report.score(
        "blend",
        "balanced_accuracy",
        balanced_accuracy_score(&truth, &blended),
    );
    report.score("blend", "accuracy", accuracy_score(&truth, &blended));
    report.time(
        "metrics",
        "report, confusion matrix, precision, recall, f1",
        || {
            let predicted: Series = hgb.predict(&test);
            println!("{}", classification_report(&truth, &predicted));
            println!("{:?}", confusion_matrix(&truth, &predicted, ""));
            println!(
                "precision {:.4}",
                precision_score(&truth, &predicted, "", "macro")
            );
            println!(
                "recall {:.4}",
                recall_score(&truth, &predicted, "", "macro")
            );
            println!("f1 {:.4}", f1_score(&truth, &predicted, "", "macro"));
        },
    );
    report.time("charts", "ConfusionMatrixDisplay", || {
        ConfusionMatrixDisplay::from_estimator(&hgb, &test, TARGET, "")
            .save(plots.join("confusion_matrix.png"));
    });
    report.leaderboard(
        &[
            "balanced_accuracy",
            "accuracy",
            "log_loss",
            "cv_balanced_accuracy",
        ],
        false,
    );

    // The submission: boosting on every train row, then test.csv.
    let unseen: Dataset = report.time("predict_and_submit", "features of test.csv", || {
        engineer(&submit)
    });
    let mut last: HistGradientBoostingClassifier =
        HistGradientBoostingClassifier::new().early_stopping(false);
    report.time("predict_and_submit", "fit on all rows", || {
        last.fit(&data, TARGET)
    });
    let predicted: Series = report.time("predict_and_submit", "predict test.csv", || {
        last.predict(&unseen)
    });
    report.time("predict_and_submit", "submission.csv", || {
        table(&[("id", &column(&submit, "id")), (TARGET, &predicted)])
            .to_csv(dir.join("submission.csv"));
    });
    report.time("predict_and_submit", "save, load", || {
        last.save(dir.join("model.rusmlai"));
        let loaded: HistGradientBoostingClassifier =
            HistGradientBoostingClassifier::load(dir.join("model.rusmlai"));
        assert!(loaded.predict(&unseen).equals(&predicted));
    });
    // The libraries' own file formats take number columns only: a booster on those.
    report.time(
        "predict_and_submit",
        "numbers-only LGBMClassifier, save_model",
        || {
            let mut columns: Vec<&str> = NUMERIC.to_vec();
            columns.push(TARGET);
            let mut numbers: LGBMClassifier = LGBMClassifier::new();
            numbers.fit(&data.select(&columns), TARGET);
            numbers.save_model(dir.join("lightgbm.txt"));
        },
    );

    // The journal (rusmlai only): every fit and score above, and a run loaded again.
    report.time("journal", "load_run, journal", || {
        match HistGradientBoostingClassifier::new().try_load_run(&train, "r01") {
            Ok(()) => println!("loaded run r01"),
            Err(e) => println!("load_run: {e}"),
        }
        match train.try_journal() {
            Ok(path) => println!("journal: {}", path.display()),
            Err(e) => println!("journal: {e}"),
        }
    });
    report.finish();
}
