//! Draws every chart of the docs site's Charts page as SVG, into `site/img/charts/`.
//! The code between `// site:start` and `// site:end` is what the page shows, so keep each
//! chart's code here and on the page the same.
//!
//! `cargo run --example site_charts` (needs the local Kaggle S6E1 file).

use rusmlai::polars::prelude::{col, lit};
use rusmlai::prelude::*;
use rusmlai::steps;

const TRAIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/s6e1/train.csv");
const STUDENTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/data/students.csv"
);
const OUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/site/img/charts");

fn countplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.countplot("course", "")
    // site:end
}

fn countplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.countplot("exam_difficulty", "sleep_quality")
        .title("Share of students by difficulty and sleep")
        .order(&["easy", "moderate", "hard"])
        .hue_order(&["poor", "average", "good"])
        .stacked()
        .percent()
        .colors(&["#B7410E", "#E06A35", "#F3B08F"])
        .legend("bottom")
    // site:end
}

fn bar_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.bar("course", "exam_score", "", "mean")
    // site:end
}

fn bar_full(ds: &Dataset) -> Figure {
    // site:start
    ds.bar("course", "exam_score", "exam_difficulty", "mean")
        .title("Mean score by course and exam difficulty")
        .subtitle("S6E1 training set")
        .hue_order(&["easy", "moderate", "hard"])
        .palette("rusmlai")
        .ylim(40.0, 75.0)
        .hline(62.51, "overall mean")
    // site:end
}

fn pie_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.pie("study_method")
    // site:end
}

fn pie_full(ds: &Dataset) -> Figure {
    // site:start
    ds.pie("course")
        .title("The four biggest courses")
        .top(4)
        .colors(&["#9A6618", "#C0851F", "#DDA94F", "#F0D199", "#F8E8C8"])
    // site:end
}

fn describe_bar_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.describe_bar("exam_score", "")
    // site:end
}

fn describe_bar_full(ds: &Dataset) -> Figure {
    // site:start
    ds.describe_bar("exam_score", "")
        .title("exam_score at a glance")
        .color("#864C7A")
        .theme("light")
    // site:end
}

fn hist_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.hist("exam_score", "", 30)
    // site:end
}

fn hist_full(ds: &Dataset) -> Figure {
    // site:start
    ds.hist("exam_score", "exam_difficulty", 20)
        .title("Scores stacked by difficulty")
        .hue_order(&["easy", "moderate", "hard"])
        .stacked()
        .vline(62.51, "mean")
    // site:end
}

fn kdeplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.kdeplot("exam_score", "")
    // site:end
}

fn kdeplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.kdeplot("exam_score", "sleep_quality")
        .title("Score density by sleep quality")
        .hue_order(&["poor", "average", "good"])
        .colors(&["#436DA6", "#7FA3D6", "#C2D5EF"])
        .xlim(0.0, 100.0)
        .vline(62.51, "mean")
    // site:end
}

fn boxplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.boxplot("course", "exam_score", "")
    // site:end
}

fn boxplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.boxplot("sleep_quality", "exam_score", "gender")
        .title("Scores by sleep quality and gender")
        .order(&["poor", "average", "good"])
        .colors(&["#1C83AF", "#39A9DB", "#9AD6F0"])
        .hline(62.51, "mean")
    // site:end
}

fn violinplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.violinplot("course", "exam_score", "")
    // site:end
}

fn violinplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.violinplot("exam_difficulty", "exam_score", "")
        .title("Score shapes by exam difficulty")
        .order(&["easy", "moderate", "hard"])
        .color_map(&[
            ("easy", "#D7B5CF"),
            ("moderate", "#B783AB"),
            ("hard", "#955A89"),
        ])
        .ylim(0.0, 100.0)
    // site:end
}

fn stripplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.stripplot("exam_difficulty", "exam_score", "")
    // site:end
}

fn stripplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.stripplot("exam_difficulty", "exam_score", "sleep_quality")
        .title("Every dot is a student")
        .order(&["easy", "moderate", "hard"])
        .hue_order(&["poor", "average", "good"])
        .colors(&["#B7410E", "#E06A35", "#F3B08F"])
        .sample(1500)
    // site:end
}

fn missing_simple(students: &Dataset) -> Figure {
    // site:start
    students.missing()
    // site:end
}

fn missing_full(students: &Dataset) -> Figure {
    // site:start
    students
        .missing()
        .title("Empty cells per column")
        .horizontal()
        .color("#BB3402")
    // site:end
}

fn missing_matrix_simple(students: &Dataset) -> Figure {
    // site:start
    students.missing_matrix()
    // site:end
}

fn missing_matrix_full(students: &Dataset) -> Figure {
    // site:start
    students
        .missing_matrix()
        .title("Where the empty cells are")
        .theme("light")
    // site:end
}

fn scatter_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.scatter("study_hours", "exam_score", "")
    // site:end
}

fn scatter_full(ds: &Dataset) -> Figure {
    // site:start
    ds.scatter("study_hours", "exam_score", "exam_difficulty")
        .title("Study hours against score")
        .hue_order(&["easy", "moderate", "hard"])
        .palette("rusmlai")
        .sample(4000)
        .hline(62.51, "mean score")
        .vline(4.0, "4 hours")
    // site:end
}

fn regplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.regplot("class_attendance", "exam_score", "")
    // site:end
}

fn regplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.regplot("class_attendance", "exam_score", "")
        .title("Attendance pays off")
        .sample(4000)
        .color("#3AAADB")
        .xlim(40.0, 100.0)
        .ylim(0.0, 100.0)
    // site:end
}

fn plot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.plot("sleep_hours", "exam_score", "")
    // site:end
}

fn plot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.plot("sleep_hours", "exam_score", "sleep_quality")
        .title("Mean score by hours of sleep")
        .hue_order(&["poor", "average", "good"])
        .colors(&["#1F487E", "#436DA6", "#8FB0DA"])
        .theme("light")
        .xlabel("sleep (hours)")
        .ylabel("mean exam score")
    // site:end
}

fn heatmap_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.heatmap("course", "study_method", "exam_score", "mean")
    // site:end
}

fn heatmap_full(ds: &Dataset) -> Figure {
    // site:start
    ds.heatmap("sleep_quality", "facility_rating", "", "")
        .title("Students by sleep and facilities")
        .cmap("blues")
        .theme("light")
        .xlabel("sleep quality")
        .ylabel("facility rating")
    // site:end
}

fn corrplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.drop(&["id"]).corrplot()
    // site:end
}

fn corrplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.select(&[
        "age",
        "study_hours",
        "class_attendance",
        "sleep_hours",
        "exam_score",
    ])
    .corrplot()
    .title("What correlates with the score")
    .cmap("coolwarm")
    // site:end
}

fn pairplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.pairplot(&["study_hours", "sleep_hours", "exam_score"], "")
    // site:end
}

fn pairplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.pairplot(
        &[
            "study_hours",
            "class_attendance",
            "sleep_hours",
            "exam_score",
        ],
        "exam_difficulty",
    )
    .title("Four columns, two by two")
    .hue_order(&["easy", "moderate", "hard"])
    .palette("rusmlai")
    // site:end
}

fn qqplot_simple(ds: &Dataset) -> Figure {
    // site:start
    ds.qqplot("exam_score")
    // site:end
}

fn qqplot_full(ds: &Dataset) -> Figure {
    // site:start
    ds.qqplot("exam_score")
        .title("Are exam scores normal?")
        .color("#BD710F")
        .theme("light")
    // site:end
}

fn main() {
    std::fs::create_dir_all(OUT).unwrap();
    // site:start palette
    set_palette("rusmlai"); // the default
    // site:end palette
    let ds: Dataset = read_csv(TRAIN);
    let students: Dataset = read_csv(STUDENTS);
    let save = |name: &str, figure: Figure| figure.save(format!("{OUT}/{name}.svg"));

    save("countplot-simple", countplot_simple(&ds));
    save("countplot-full", countplot_full(&ds));
    // Getting started shows this one
    save(
        "students-per-course",
        ds.countplot("course", "").title("Students per course"),
    );
    save("bar-simple", bar_simple(&ds));
    save("bar-full", bar_full(&ds));
    save("pie-simple", pie_simple(&ds));
    save("pie-full", pie_full(&ds));
    save("describe_bar-simple", describe_bar_simple(&ds));
    save("describe_bar-full", describe_bar_full(&ds));
    save("hist-simple", hist_simple(&ds));
    save("hist-full", hist_full(&ds));
    save("kdeplot-simple", kdeplot_simple(&ds));
    save("kdeplot-full", kdeplot_full(&ds));
    save("boxplot-simple", boxplot_simple(&ds));
    save("boxplot-full", boxplot_full(&ds));
    save("violinplot-simple", violinplot_simple(&ds));
    save("violinplot-full", violinplot_full(&ds));
    save("stripplot-simple", stripplot_simple(&ds));
    save("stripplot-full", stripplot_full(&ds));
    save("missing-simple", missing_simple(&students));
    save("missing-full", missing_full(&students));
    save("missing_matrix-simple", missing_matrix_simple(&students));
    save("missing_matrix-full", missing_matrix_full(&students));
    save("scatter-simple", scatter_simple(&ds));
    save("scatter-full", scatter_full(&ds));
    save("regplot-simple", regplot_simple(&ds));
    save("regplot-full", regplot_full(&ds));
    save("plot-simple", plot_simple(&ds));
    save("plot-full", plot_full(&ds));
    save("heatmap-simple", heatmap_simple(&ds));
    save("heatmap-full", heatmap_full(&ds));
    save("corrplot-simple", corrplot_simple(&ds));
    save("corrplot-full", corrplot_full(&ds));
    save("pairplot-simple", pairplot_simple(&ds));
    save("pairplot-full", pairplot_full(&ds));
    save("qqplot-simple", qqplot_simple(&ds));
    save("qqplot-full", qqplot_full(&ds));

    // The model charts: a classifier for "passed" and a regressor for the score, on 20,000 rows.
    // site:start setup
    let rows: Dataset = ds.drop(&["id"]).sample(20_000, 42);
    let prep = || {
        ColumnTransformer::new()
            .add(
                "num",
                &["age", "study_hours", "class_attendance", "sleep_hours"],
                steps![StandardScaler::new()],
            )
            .add(
                "cat",
                &[
                    "gender",
                    "course",
                    "internet_access",
                    "sleep_quality",
                    "study_method",
                    "facility_rating",
                    "exam_difficulty",
                ],
                steps![OneHotEncoder::new()],
            )
    };

    let labelled: Dataset = rows
        .assign(&[("passed", col("exam_score").gt_eq(lit(60.0)))])
        .drop(&["exam_score"]);
    let (train, test) = train_test_split(&labelled, 0.25, 42, "passed");
    let mut clf = Pipeline::new(prep(), LogisticRegression::new());
    clf.fit(&train, "passed");

    let (train_r, test_r) = train_test_split(&rows, 0.25, 42, "");
    let mut reg = Pipeline::new(prep(), LinearRegression::new());
    reg.fit(&train_r, "exam_score");
    // site:end setup

    save("confusion-simple", {
        // site:start
        ConfusionMatrixDisplay::from_estimator(&clf, &test, "passed", "")
        // site:end
    });
    save("confusion-full", {
        // site:start
        ConfusionMatrixDisplay::from_estimator(&clf, &test, "passed", "true")
            .title("Share of each true label")
            .cmap("blues")
        // site:end
    });
    save("roc-simple", {
        // site:start
        RocCurveDisplay::from_estimator(&clf, &test, "passed", "")
        // site:end
    });
    save("roc-full", {
        // site:start
        RocCurveDisplay::from_estimator(&clf, &test, "passed", "true")
            .title("ROC curve of LogisticRegression")
            .color("#069BD2")
            .theme("light")
        // site:end
    });
    save("precision_recall-simple", {
        // site:start
        PrecisionRecallDisplay::from_estimator(&clf, &test, "passed", "")
        // site:end
    });
    save("precision_recall-full", {
        // site:start
        PrecisionRecallDisplay::from_estimator(&clf, &test, "passed", "true")
            .title("Precision against recall")
            .color("#D79B3F")
        // site:end
    });
    save("prediction_error-simple", {
        // site:start
        PredictionErrorDisplay::from_estimator(&reg, &test_r, "exam_score", "residual_vs_predicted")
        // site:end
    });
    save("prediction_error-full", {
        // site:start
        PredictionErrorDisplay::from_estimator(&reg, &test_r, "exam_score", "actual_vs_predicted")
            .title("Actual against predicted score")
            .sample(2000)
            .color("#3AAADB")
        // site:end
    });
    save("calibration-simple", {
        // site:start
        CalibrationDisplay::from_estimator(&clf, &test, "passed", 10, "uniform", "")
        // site:end
    });
    save("calibration-full", {
        // site:start
        CalibrationDisplay::from_estimator(&clf, &test, "passed", 8, "quantile", "true")
            .title("Do the probabilities mean what they say?")
            .theme("light")
        // site:end
    });
}
