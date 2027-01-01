//! End to end on Kaggle S6E1 (regression: `exam_score`, 630,000 rows, local only): load, EDA,
//! charts, preprocessing, every regressor, cross-validation, a grid search, a blend, metrics
//! and a submission. `benches/python/e2e_s6e1.py` is the same steps with pandas and
//! scikit-learn; run this one first, and the Python one compares the scores and the times.
//!
//!     cargo run --release --example e2e_s6e1                    # with the journal
//!     RUSMLAI_CACHE=off cargo run --release --example e2e_s6e1  # the time to set beside Python's
//!     E2E_ROWS=5000 cargo run --example e2e_s6e1                # a quick check on the first rows
//!
//! Everything is written to `target/e2e/s6e1-{rows}/`, the cache-off run to `...-nocache/`. rusmlai computes the column stats in
//! `read_csv`, so compare totals rather than the "load" and "eda" sections one by one.

#[path = "mod.rs"]
mod e2e;

use e2e::{Report, column, table};
use rusmlai::polars::prelude::{Series, col, lit};
use rusmlai::prelude::*;
use rusmlai::steps;

const TARGET: &str = "exam_score";
const NUMERIC: &[&str] = &[
    "age",
    "study_hours",
    "class_attendance",
    "sleep_hours",
    "study_attendance",
];
const TEXT: &[&str] = &[
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
];

/// One more feature, on train and test rows alike; the id is not a feature.
fn engineer(ds: &Dataset) -> Dataset {
    ds.drop(&["id"]).assign(&[(
        "study_attendance",
        col("study_hours") * col("class_attendance"),
    )])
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
/// 5-fold cross-validates it there. Gives the fitted model and its held-out predictions.
fn compete<M: Regressor + Clone + Send + Sync>(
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
    report.score(name, "rmse", root_mean_squared_error(&truth, &predicted));
    report.score(name, "r2", r2_score(&truth, &predicted));
    if let Some(sample) = sample {
        let folds: KFold = KFold::new().n_splits(5).shuffle(true);
        let scores: Vec<f64> = report.time("cross_validation", name, || {
            cross_val_score(&model, sample, TARGET, folds, "neg_root_mean_squared_error")
        });
        report.score(
            name,
            "cv_rmse",
            -scores.iter().sum::<f64>() / scores.len() as f64,
        );
    }
    (model, predicted)
}

#[allow(unused_must_use)] // only the blended models' predictions are kept
fn main() {
    let mut report: Report = Report::new("s6e1");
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
    report.time("eda", "value_counts, nunique, isna", || {
        println!("{}", raw.value_counts("course", true));
        println!("{}", raw.nunique());
        println!("{}", raw.isna().sum());
    });
    report.time("eda", "groupby, pivot_table, corr", || {
        println!(
            "{}",
            raw.groupby(
                &["study_method"],
                &[("exam_score", "mean"), ("study_hours", "median")]
            )
        );
        println!(
            "{}",
            raw.pivot_table(TARGET, "study_method", "course", "mean")
        );
        println!("{}", raw.select_dtypes("number").corr());
    });
    report.time(
        "eda",
        "query, sort, nlargest, rank, sample, drop_duplicates",
        || {
            println!(
                "{} rows study over 6 hours",
                raw.query(col("study_hours").gt(lit(6.0))).shape().0
            );
            println!(
                "{}",
                raw.sort_values(&["exam_score", "age"], &[false, true])
                    .iloc(0..5)
            );
            println!("{}", raw.nlargest(10, TARGET));
            println!(
                "{}",
                raw.select(&["exam_score", "study_hours"])
                    .rank("average", true, false)
                    .iloc(0..5)
            );
            println!("{}", raw.sample(10, 42));
            println!(
                "{}",
                raw.drop_duplicates(&["course", "study_method"], "first")
            );
        },
    );

    // Charts, each saved to plots/.
    report.time("charts", "hist", || {
        raw.hist(TARGET, "", 40)
            .title("Exam scores")
            .save(plots.join("hist.png"));
    });
    report.time("charts", "kdeplot", || {
        raw.kdeplot(TARGET, "sleep_quality")
            .title("Score density by sleep quality")
            .save(plots.join("kdeplot.png"));
    });
    report.time("charts", "boxplot", || {
        raw.boxplot("course", TARGET, "")
            .title("Scores per course")
            .save(plots.join("boxplot.png"));
    });
    report.time("charts", "violinplot", || {
        raw.violinplot("sleep_quality", TARGET, "")
            .title("Score shapes by sleep quality")
            .save(plots.join("violinplot.png"));
    });
    report.time("charts", "scatter", || {
        raw.scatter("study_hours", TARGET, "exam_difficulty")
            .title("Study hours against score")
            .save(plots.join("scatter.png"));
    });
    report.time("charts", "regplot", || {
        raw.regplot("class_attendance", TARGET, "")
            .title("Attendance pays off")
            .save(plots.join("regplot.png"));
    });
    report.time("charts", "plot", || {
        raw.plot("sleep_hours", TARGET, "")
            .title("Mean score by hours of sleep")
            .save(plots.join("plot.png"));
    });
    report.time("charts", "qqplot", || {
        raw.qqplot(TARGET)
            .title("Are exam scores normal?")
            .save(plots.join("qqplot.png"));
    });

    // Preprocessing: the features, the 80/20 split (scikit-learn's rows) and a sample for
    // cross-validation. Each model's own transforms run inside its pipeline, so no fold leaks.
    let data: Dataset = report.time("preprocessing", "features", || engineer(&raw));
    let (train, test) = report.time("preprocessing", "train_test_split", || {
        train_test_split(&data, 0.2, 42, "")
    });
    let sample: Dataset = report.time("preprocessing", "cv sample", || {
        train.sample(train.shape().0.min(100_000), 42)
    });
    report.time("preprocessing", "one-hot fit_transform", || {
        let mut prep: ColumnTransformer = onehot();
        prep.fit_transform(&train.drop(&[TARGET])).head(3);
        println!("{:?}", prep.get_feature_names_out());
    });
    report.time("preprocessing", "other scalers and binning", || {
        let numbers: Dataset =
            train.select(&["age", "study_hours", "class_attendance", "sleep_hours"]);
        MinMaxScaler::new().fit_transform(&numbers).head(3);
        RobustScaler::new().fit_transform(&numbers).head(3);
        KBinsDiscretizer::new()
            .encode("ordinal")
            .fit_transform(&numbers)
            .head(3);
        QuantileTransformer::new().fit_transform(&numbers).head(3);
    });

    // Every regressor. Boosting goes first: its fit is run r01 of the journal.
    let cv: Option<&Dataset> = Some(&sample);
    let (hgb, hgb_predicted) = compete(
        &mut report,
        "HistGradientBoostingRegressor",
        HistGradientBoostingRegressor::new().early_stopping(false),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "DummyRegressor",
        DummyRegressor::new(),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "LinearRegression",
        Pipeline::new(onehot(), LinearRegression::new()),
        &train,
        &test,
        cv,
    );
    let (_, ridge_predicted) = compete(
        &mut report,
        "Ridge",
        Pipeline::new(onehot(), Ridge::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "Lasso",
        Pipeline::new(onehot(), Lasso::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "ElasticNet",
        Pipeline::new(onehot(), ElasticNet::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "RidgeCV",
        Pipeline::new(onehot(), RidgeCV::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "DecisionTreeRegressor",
        Pipeline::new(codes(), DecisionTreeRegressor::new()),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "RandomForestRegressor",
        Pipeline::new(codes(), RandomForestRegressor::new().n_estimators(10)),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "ExtraTreesRegressor",
        Pipeline::new(codes(), ExtraTreesRegressor::new().n_estimators(10)),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "BaggingRegressor",
        Pipeline::new(codes(), BaggingRegressor::new(DecisionTreeRegressor::new())),
        &train,
        &test,
        cv,
    );
    // Stacking cross-validates inside, so it gets no cross-validation of its own.
    compete(
        &mut report,
        "StackingRegressor",
        Pipeline::new(
            codes(),
            StackingRegressor::new().add("ridge", Ridge::new()).add(
                "hgb",
                HistGradientBoostingRegressor::new().early_stopping(false),
            ),
        ),
        &train,
        &test,
        None,
    );
    compete(
        &mut report,
        "XGBRegressor",
        XGBRegressor::new(),
        &train,
        &test,
        cv,
    );
    let (_, lgbm_predicted) = compete(
        &mut report,
        "LGBMRegressor",
        LGBMRegressor::new(),
        &train,
        &test,
        cv,
    );
    compete(
        &mut report,
        "CatBoostRegressor",
        CatBoostRegressor::new().iterations(200),
        &train,
        &test,
        cv,
    );

    // A grid search and a hill-climbed blend, on the sample.
    let mut search = GridSearchCV::new(HistGradientBoostingRegressor::new().early_stopping(false))
        .param_grid("learning_rate", [0.05, 0.1])
        .param_grid("max_leaf_nodes", [31, 63])
        .cv(3)
        .scoring("neg_root_mean_squared_error");
    report.time("search_and_blend", "GridSearchCV", || {
        search.fit(&sample, TARGET)
    });
    println!("best settings: {}", search.best_params_);
    report.score("GridSearchCV", "cv_rmse", -search.best_score_);

    let out_of_fold: Dataset = report.time("search_and_blend", "cross_val_predict", || {
        let folds = || KFold::new().n_splits(5).shuffle(true);
        let ridge: Dataset = cross_val_predict(
            &Pipeline::new(onehot(), Ridge::new()),
            &sample,
            TARGET,
            folds(),
            "predict",
        );
        let boosted: Dataset = cross_val_predict(
            &HistGradientBoostingRegressor::new().early_stopping(false),
            &sample,
            TARGET,
            folds(),
            "predict",
        );
        let lgbm: Dataset =
            cross_val_predict(&LGBMRegressor::new(), &sample, TARGET, folds(), "predict");
        table(&[
            ("ridge", &column(&ridge, TARGET)),
            ("hgb", &column(&boosted, TARGET)),
            ("lgbm", &column(&lgbm, TARGET)),
            (TARGET, &column(&sample, TARGET)),
        ])
    });
    let mut hill: HillClimbing = HillClimbing::new();
    report.time("search_and_blend", "HillClimbing", || {
        hill.fit(&out_of_fold, TARGET);
    });
    println!("blend weights: {:?}", hill.weights_);
    report.score("HillClimbing", "cv_rmse", -hill.score_);

    // Metrics of the blend and of boosting on the held-out rows.
    let truth: Series = column(&test, TARGET);
    let blended: Series = report.time("metrics", "blend the held-out predictions", || {
        hill.predict(&table(&[
            ("ridge", &ridge_predicted),
            ("hgb", &hgb_predicted),
            ("lgbm", &lgbm_predicted),
        ]))
    });
    report.score("blend", "rmse", root_mean_squared_error(&truth, &blended));
    report.score("blend", "r2", r2_score(&truth, &blended));
    report.time("metrics", "mae, mse", || {
        println!(
            "boosting MAE {:.4}",
            mean_absolute_error(&truth, &hgb_predicted)
        );
        println!(
            "boosting MSE {:.4}",
            mean_squared_error(&truth, &hgb_predicted)
        );
    });
    report.time("metrics", "OLS summary", || {
        let mut columns: Vec<&str> = NUMERIC.to_vec();
        columns.push(TARGET);
        let numbers: Dataset = train.select(&columns);
        let mut ols: LinearRegression = LinearRegression::new();
        ols.fit(&numbers, TARGET);
        ols.summary(&numbers, TARGET);
    });
    report.time("charts", "PredictionErrorDisplay", || {
        PredictionErrorDisplay::from_estimator(&hgb, &test, TARGET, "residual_vs_predicted")
            .save(plots.join("prediction_error.png"));
    });
    report.leaderboard(&["rmse", "r2", "cv_rmse"], true);

    // The submission: boosting on every train row, then test.csv.
    let unseen: Dataset = report.time("predict_and_submit", "features of test.csv", || {
        engineer(&submit)
    });
    let mut last: HistGradientBoostingRegressor =
        HistGradientBoostingRegressor::new().early_stopping(false);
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
        let loaded: HistGradientBoostingRegressor =
            HistGradientBoostingRegressor::load(dir.join("model.rusmlai"));
        assert!(loaded.predict(&unseen).equals(&predicted));
    });
    // The libraries' own file formats take number columns only: a booster on those.
    report.time(
        "predict_and_submit",
        "numbers-only XGBRegressor, save_model",
        || {
            let mut columns: Vec<&str> = NUMERIC.to_vec();
            columns.push(TARGET);
            let mut numbers: XGBRegressor = XGBRegressor::new();
            numbers.fit(&data.select(&columns), TARGET);
            numbers.save_model(dir.join("xgboost.json"));
        },
    );

    // The journal (rusmlai only): every fit and score above, and a run loaded again.
    report.time("journal", "load_run, journal", || {
        match HistGradientBoostingRegressor::new().try_load_run(&train, "r01") {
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
