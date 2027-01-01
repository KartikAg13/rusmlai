//! End to end on Kaggle S6E12 (binary: `attrition`, 699,689 rows, local only): load, EDA,
//! charts, preprocessing, every classifier, cross-validation, a grid search, a hill-climbed
//! blend, metrics and a submission. `benches/python/e2e_s6e12.py` is the same steps with pandas
//! and scikit-learn; run this one first, and the Python one compares the scores and the times.
//!
//!     cargo run --release --example e2e_s6e12                    # with the journal
//!     RUSMLAI_CACHE=off cargo run --release --example e2e_s6e12  # the time to set beside Python's
//!     E2E_ROWS=5000 cargo run --example e2e_s6e12                # a quick check on the first rows
//!
//! Everything is written to `target/e2e/s6e12-{rows}/`, the cache-off run to `...-nocache/`. rusmlai computes the column stats in
//! `read_csv`, so compare totals rather than the "load" and "eda" sections one by one.

#[path = "mod.rs"]
mod e2e;

use e2e::{Report, column, table};
use rusmlai::polars::prelude::{Series, col, lit};
use rusmlai::prelude::*;
use rusmlai::steps;

const TARGET: &str = "attrition";
/// The class the scores and curves are about.
const YES: &str = "Yes";
const NUMERIC: &[&str] = &[
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
    "uses_ai_tools_at_work",
    "income_per_level",
    "promotion_wait_share",
];
const TEXT: &[&str] = &[
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
];

/// Two more features, on train and test rows alike; true / false becomes 1 / 0, and the id
/// is not a feature.
fn engineer(ds: &Dataset) -> Dataset {
    ds.drop(&["id"])
        .astype(&[("uses_ai_tools_at_work", "int64")])
        .assign(&[
            ("income_per_level", col("monthly_income") / col("job_level")),
            (
                "promotion_wait_share",
                col("years_since_promotion") / (col("years_at_company") + lit(1.0)),
            ),
        ])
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
/// 5-fold cross-validates it there. Gives the fitted model and its held-out scores for "Yes":
/// the probability, or the decision function of a model without one.
fn compete<M: Classifier + Clone + Send + Sync>(
    report: &mut Report,
    name: &str,
    mut model: M,
    train: &Dataset,
    test: &Dataset,
    sample: Option<&Dataset>,
) -> (M, Series) {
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
    report.score(name, "accuracy", accuracy_score(&truth, &predicted));
    report.score(
        name,
        "balanced_accuracy",
        balanced_accuracy_score(&truth, &predicted),
    );
    let yes: Series = if model.has_predict_proba() {
        let probabilities: Dataset =
            report.time("training", &format!("{name} predict_proba"), || {
                model.predict_proba(test)
            });
        report.score(name, "log_loss", log_loss(&truth, &probabilities));
        column(&probabilities, YES)
    } else {
        let decision: Dataset =
            report.time("training", &format!("{name} decision_function"), || {
                model.try_predict_method(test, "decision_function").unwrap()
            });
        column(&decision, &decision.columns()[0])
    };
    report.score(name, "roc_auc", roc_auc_score(&truth, &yes));
    if let Some(sample) = sample {
        let folds: StratifiedKFold = StratifiedKFold::new().n_splits(5).shuffle(true);
        let scores: Vec<f64> = report.time("cross_validation", name, || {
            cross_val_score(&model, sample, TARGET, folds, "roc_auc")
        });
        report.score(
            name,
            "cv_roc_auc",
            scores.iter().sum::<f64>() / scores.len() as f64,
        );
    }
    (model, yes)
}

#[allow(unused_must_use)] // only the blended models' predictions are kept
fn main() {
    let mut report: Report = Report::new("s6e12");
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
    report.time("eda", "value_counts, isna, dtypes, quantile", || {
        println!("{}", raw.value_counts(TARGET, true));
        println!("{}", raw.isna().sum());
        println!("{:?}", raw.dtypes());
        println!("{}", raw.select_dtypes("number").quantile(0.25));
    });
    report.time("eda", "corr, groupby", || {
        println!("{}", raw.select_dtypes("number").corr());
        println!(
            "{}",
            raw.groupby(
                &[TARGET],
                &[("monthly_income", "median"), ("burnout_score", "mean")]
            )
        );
    });
    report.time("eda", "fillna, clip, replace, rename", || {
        let filled: Dataset = raw.fillna(&[("last_review_score", 0.0.into())]);
        filled.select(&["commute_minutes"]).clip(0.0, 60.0).head(5);
        filled
            .replace("work_mode", &[("Onsite".into(), "Office".into())])
            .rename(&[("work_mode", "workplace")])
            .select(&["workplace"])
            .head(5);
    });
    report.time("eda", "information_gain", || {
        for (name, gain) in raw.drop(&["id"]).information_gain(TARGET).iter().take(8) {
            println!("{name}: {gain:.4}");
        }
    });

    // Charts, each saved to plots/.
    report.time("charts", "describe_bar", || {
        raw.describe_bar("monthly_income", "")
            .title("monthly_income at a glance")
            .save(plots.join("describe_bar.png"));
    });
    report.time("charts", "corrplot", || {
        raw.drop(&["id"])
            .corrplot()
            .title("Correlation of the numbers")
            .save(plots.join("corrplot.png"));
    });
    report.time("charts", "pairplot", || {
        raw.pairplot(
            &["age", "monthly_income", "engagement_score", "burnout_score"],
            TARGET,
        )
        .title("Who leaves")
        .save(plots.join("pairplot.png"));
    });
    report.time("charts", "missing_matrix", || {
        raw.missing_matrix()
            .title("Missing values by row")
            .save(plots.join("missing_matrix.png"));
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
    report.time("preprocessing", "target encoding", || {
        TargetEncoder::new()
            .fit_transform(&train.select(&["department", "job_role", TARGET]), TARGET)
            .head(3);
    });

    // Every classifier. Boosting goes first: its fit is run r01 of the journal.
    let cv: Option<&Dataset> = Some(&sample);
    let (hgb, hgb_yes) = compete(
        &mut report,
        "HistGradientBoostingClassifier",
        HistGradientBoostingClassifier::new().early_stopping(false),
        &train,
        &test,
        cv,
    );
    let (_, logistic_yes) = compete(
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
    let (_, lgbm_yes) = compete(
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

    // A grid search and a hill-climbed blend, on the sample.
    let mut search = GridSearchCV::new(HistGradientBoostingClassifier::new().early_stopping(false))
        .param_grid("learning_rate", [0.05, 0.1])
        .param_grid("max_leaf_nodes", [31, 63])
        .cv(3)
        .scoring("roc_auc");
    report.time("search_and_blend", "GridSearchCV", || {
        search.fit(&sample, TARGET)
    });
    println!("best settings: {}", search.best_params_);
    report.score("GridSearchCV", "cv_roc_auc", search.best_score_);

    let out_of_fold: Dataset = report.time("search_and_blend", "cross_val_predict", || {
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
        table(&[
            ("logistic", &column(&logistic, YES)),
            ("hgb", &column(&boosted, YES)),
            ("lgbm", &column(&lightgbm, YES)),
            (TARGET, &column(&sample, TARGET)),
        ])
    });
    let mut hill: HillClimbing = HillClimbing::new().scoring("roc_auc");
    report.time("search_and_blend", "HillClimbing", || {
        hill.fit(&out_of_fold, TARGET);
    });
    println!("blend weights: {:?}", hill.weights_);
    report.score("HillClimbing", "cv_roc_auc", hill.score_);

    // Metrics of the blend and of boosting on the held-out rows.
    let truth: Series = column(&test, TARGET);
    let blended: Series = report.time("metrics", "blend the held-out probabilities", || {
        hill.predict(&table(&[
            ("logistic", &logistic_yes),
            ("hgb", &hgb_yes),
            ("lgbm", &lgbm_yes),
        ]))
    });
    report.score("blend", "roc_auc", roc_auc_score(&truth, &blended));
    report.time(
        "metrics",
        "report, confusion matrix, precision, recall, f1",
        || {
            let predicted: Series = hgb.predict(&test);
            println!("{}", classification_report(&truth, &predicted));
            println!("{:?}", confusion_matrix(&truth, &predicted, ""));
            println!(
                "precision {:.4}",
                precision_score(&truth, &predicted, YES, "binary")
            );
            println!(
                "recall {:.4}",
                recall_score(&truth, &predicted, YES, "binary")
            );
            println!("f1 {:.4}", f1_score(&truth, &predicted, YES, "binary"));
        },
    );
    report.time("metrics", "curves", || {
        println!(
            "average precision {:.4}",
            average_precision_score(&truth, &hgb_yes, YES)
        );
        let (fpr, _, _) = roc_curve(&truth, &hgb_yes, YES);
        let (precision, _, _) = precision_recall_curve(&truth, &hgb_yes, YES);
        let (observed, _) = calibration_curve(&truth, &hgb_yes, 10, "uniform", YES);
        println!(
            "{} ROC points, {} PR points, observed {observed:.3?}",
            fpr.len(),
            precision.len()
        );
    });
    report.time("charts", "RocCurveDisplay", || {
        RocCurveDisplay::from_estimator(&hgb, &test, TARGET, YES).save(plots.join("roc.png"));
    });
    report.time("charts", "PrecisionRecallDisplay", || {
        PrecisionRecallDisplay::from_estimator(&hgb, &test, TARGET, YES)
            .save(plots.join("precision_recall.png"));
    });
    report.time("charts", "CalibrationDisplay", || {
        CalibrationDisplay::from_estimator(&hgb, &test, TARGET, 10, "uniform", YES)
            .save(plots.join("calibration.png"));
    });
    report.time("charts", "ConfusionMatrixDisplay", || {
        ConfusionMatrixDisplay::from_estimator(&hgb, &test, TARGET, "")
            .save(plots.join("confusion_matrix.png"));
    });
    report.leaderboard(
        &[
            "roc_auc",
            "accuracy",
            "balanced_accuracy",
            "log_loss",
            "cv_roc_auc",
        ],
        false,
    );

    // The submission: the probability of "Yes" from boosting on every train row.
    let unseen: Dataset = report.time("predict_and_submit", "features of test.csv", || {
        engineer(&submit)
    });
    let mut last: HistGradientBoostingClassifier =
        HistGradientBoostingClassifier::new().early_stopping(false);
    report.time("predict_and_submit", "fit on all rows", || {
        last.fit(&data, TARGET)
    });
    let probability: Series = report.time("predict_and_submit", "predict test.csv", || {
        column(&last.predict_proba(&unseen), YES)
    });
    report.time("predict_and_submit", "submission.csv", || {
        table(&[("id", &column(&submit, "id")), (TARGET, &probability)])
            .to_csv(dir.join("submission.csv"));
    });
    report.time("predict_and_submit", "save, load", || {
        last.save(dir.join("model.rusmlai"));
        let loaded: HistGradientBoostingClassifier =
            HistGradientBoostingClassifier::load(dir.join("model.rusmlai"));
        assert!(column(&loaded.predict_proba(&unseen), YES).equals(&probability));
    });
    // The libraries' own file formats take number columns only: a booster on those.
    report.time(
        "predict_and_submit",
        "numbers-only CatBoostClassifier, save_model",
        || {
            let mut columns: Vec<&str> = NUMERIC.to_vec();
            columns.push(TARGET);
            let mut numbers: CatBoostClassifier = CatBoostClassifier::new().iterations(200);
            numbers.fit(&data.select(&columns), TARGET);
            numbers.save_model(dir.join("catboost.json"));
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
