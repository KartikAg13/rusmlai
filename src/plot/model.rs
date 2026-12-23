//! Charts of a model's predictions, named after scikit-learn's display classes:
//! [`ConfusionMatrixDisplay`], [`RocCurveDisplay`], [`PrecisionRecallDisplay`],
//! [`PredictionErrorDisplay`], [`CalibrationDisplay`], [`LearningCurveDisplay`] and
//! [`DecisionBoundaryDisplay`]. The first five have `from_predictions` (the
//! true and the predicted values) and `from_estimator` (a fitted model, the rows and the
//! target column), and draws with the renderers of the data charts: the confusion matrix is a
//! heatmap, the curves are line charts and the prediction errors a scatter chart. Options
//! chain on the [`Figure`] as on any chart. A figure from predictions has no CSV, so a
//! program saves it to `metadata/plots/` in the current folder; one from an estimator saves it
//! next to the rows' CSV.

use std::ffi::OsStr;

use polars::prelude::{DataFrame, DataType, IntoSeries, NamedFrom, Series};

use crate::{
    dataset::Dataset,
    display::Figure,
    error::OrFatal,
    metrics::{
        average_precision, labeled_confusion_matrix, precision_recall, roc, try_calibration_curve,
        unique_labels,
    },
    models::{
        Classifier, Cv, LearningCurve, Model, ModelError, Regressor, TrainSizes, search::mean_std,
        try_learning_curve,
    },
    plot::{
        self,
        chart::{Body, Chart, Regions, Texts, Under},
        error::PlotError,
        f64s,
        result::PlotResult,
        sample,
        xy::thin_line,
    },
    utils::col,
};

/// The most classes [`ConfusionMatrixDisplay`] draws.
const MAX_CLASSES: usize = 100;

/// The target column of `dataset`.
fn target(dataset: &Dataset, target: &str) -> Result<Series, PlotError> {
    Ok(dataset.column(target)?.as_materialized_series().clone())
}

/// The CSV a chart of `dataset` saves next to.
fn csv(dataset: &Dataset) -> Option<&OsStr> {
    dataset.metadata.filepath.as_deref()
}

/// The score of the positive class from `predict_proba`: the column of `pos_label`, or of
/// the greater of two classes (the last column) for `""`. With `rank`, a model with no
/// probabilities ranks by its decision function, as scikit-learn's ROC and precision-recall
/// displays do: with two classes it is one column, the greater class's, so the other class
/// ranks by its negative.
fn positive_score(
    model: &impl Classifier,
    dataset: &Dataset,
    y_true: &Series,
    pos_label: &str,
    rank: bool,
) -> Result<Series, PlotError> {
    // A number label finds its class by value, as scikit-learn compares numbers: "1" is "1.0".
    // Text labels compare as text: "01" and "1" are two classes.
    let numbers: bool = y_true.dtype().is_primitive_numeric();
    // A true / false class is also "True" or "1", as in the metrics.
    let truth = |l: &str| match l {
        "true" | "True" | "1" | "1.0" => Some(true),
        "false" | "False" | "0" | "0.0" => Some(false),
        _ => None,
    };
    let bools: bool = y_true.dtype().is_bool();
    let whole = crate::metrics::whole;
    let same = |name: &str, label: &str| {
        name == label
            // Whole numbers as integers: 2^53 and 2^53 + 1 are one f64.
            // A whole float ("9007199254740992.0") is that integer too, not every integer it
            // rounds from: in f64 it matched 2^53 + 1 as well.
            || numbers && match (whole(name), whole(label)) {
                (Some(a), Some(b)) => a == b,
                _ => matches!((name.parse::<f64>(), label.parse::<f64>()), (Ok(a), Ok(b)) if a == b),
            }
            || bools && truth(name).is_some() && truth(name) == truth(label)
    };
    let unknown = |classes: Vec<String>| {
        PlotError::from(ModelError::UnknownClass {
            class: pos_label.into(),
            classes,
        })
    };
    let (scores, two): (Dataset, usize) = match model.try_predict_proba(dataset) {
        Ok(proba) => (proba, 2),
        Err(ModelError::NoProbabilities { .. }) if rank => {
            (model.try_predict_method(dataset, "decision_function")?, 1)
        }
        Err(error) => return Err(error.into()),
    };
    let columns = scores.dataframe().columns();
    let column = match pos_label {
        "" if columns.len() == two => &columns[two - 1],
        "" => {
            return Err(PlotError::from(ModelError::InvalidSetting {
                setting: "pos_label",
                value: format!("\"\" with {} classes", columns.len()),
                expected: "a class: the curve is of one class against the rest",
            }));
        }
        label if two == 1 && columns.len() == 1 && !same(columns[0].name(), label) => {
            // The other class of two ranks by the negative; a label of neither is an error.
            // The model's classes, not y_true's: the rows may hold one of them, or a third.
            // A wrapper that keeps none (a search) falls back to y_true's.
            let mut labels: Vec<String> =
                serde_json::from_value(model.learned()["classes_"].clone()).unwrap_or_default();
            if labels.is_empty() {
                let present: Series = crate::utils::series_as_text(&y_true.drop_nulls().unique()?)?;
                labels = present
                    .str()?
                    .iter()
                    .flatten()
                    .map(str::to_string)
                    .collect();
            }
            if !labels.iter().any(|l| same(l, label)) {
                return Err(unknown(labels));
            }
            let decision: Series = columns[0]
                .as_materialized_series()
                .cast(&DataType::Float64)?;
            return Ok((decision.f64()? * -1.0)
                .into_series()
                .with_name(label.into()));
        }
        label => match columns
            .iter()
            .find(|c| c.name() == label)
            .or_else(|| columns.iter().find(|c| same(c.name(), label)))
        {
            Some(column) => column,
            None => {
                return Err(unknown(
                    columns.iter().map(|c| c.name().to_string()).collect(),
                ));
            }
        },
    };
    Ok(column.as_materialized_series().clone())
}

/// The label of the class `score` is of: `""` is the model's greater class, the column
/// [`positive_score`] took (scikit-learn's `classes_[1]`), not the rule of the metric, which
/// reads 1 or the greater label of `y_true` (one class in a slice: another class).
fn scored<'a>(score: &'a Series, pos_label: &'a str) -> &'a str {
    if pos_label.is_empty() {
        score.name().as_str()
    } else {
        pos_label
    }
}

/// A line chart of `points` (x ascending), with a reference line y = a + b·x when `fit` is set.
fn line(
    name: &'static str,
    texts: Texts,
    points: &[(f64, f64)],
    fit: Option<(f64, f64)>,
    csv: Option<&OsStr>,
) -> Figure {
    let points: Vec<(f64, f64, usize)> = thin_line(points)
        .into_iter()
        .map(|(x, y)| (x, y, 0))
        .collect();
    let body: Body = Body::Xy {
        hue_labels: Vec::new(),
        points,
        rows: 0,
        fit: fit.map(|(a, b)| (0.0, a, b)),
        under: Under::Nothing,
    };
    Figure::new(Chart { name, texts, body }, csv)
}

/// The area under a curve of points in x order, by trapezoids (scikit-learn's `auc`).
fn area(xs: &[f64], ys: &[f64]) -> f64 {
    let pairs = xs.windows(2).zip(ys.windows(2));
    pairs
        .map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0)
        .sum()
}

/// The confusion matrix as a heatmap with the count (or share) in each cell: true labels down,
/// predicted labels across (scikit-learn's `ConfusionMatrixDisplay`).
pub struct ConfusionMatrixDisplay;

impl ConfusionMatrixDisplay {
    /// The confusion matrix of `y_pred` against `y_true`. `normalize` is that of
    /// [`confusion_matrix`](crate::metrics::confusion_matrix): `""`, `"true"`, `"pred"` or
    /// `"all"`. `.values(false)` hides the numbers in the cells.
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y_true = Series::new("y".into(), ["cat", "dog", "cat", "bird"]);
    /// let y_pred = Series::new("p".into(), ["cat", "cat", "cat", "bird"]);
    /// let svg = ConfusionMatrixDisplay::from_predictions(&y_true, &y_pred, "").svg();
    /// assert!(svg.contains("True label = dog"));
    /// ```
    ///
    /// Normalized over the true labels, each row sums to 1:
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y_true = Series::new("y".into(), [0, 0, 1, 1]);
    /// let y_pred = Series::new("p".into(), [0, 1, 1, 1]);
    /// let svg = ConfusionMatrixDisplay::from_predictions(&y_true, &y_pred, "true").title("Shares").svg();
    /// assert!(svg.contains("Shares"));
    /// ```
    ///
    /// Edge case: an unknown `normalize` panics:
    /// ```should_panic
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y = Series::new("y".into(), [0, 1]);
    /// ConfusionMatrixDisplay::from_predictions(&y, &y, "rows"); // panics: normalize
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// from sklearn.metrics import ConfusionMatrixDisplay
    /// y_true, y_pred = ["cat", "dog", "cat", "bird"], ["cat", "cat", "cat", "bird"]
    /// display = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    /// assert display.confusion_matrix.tolist() == [[1, 0, 0], [0, 2, 0], [0, 1, 0]]
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_predictions(y_true: &Series, y_pred: &Series, normalize: &str) -> Figure {
        Self::try_from_predictions(y_true, y_pred, normalize).or_fatal()
    }

    /// [`ConfusionMatrixDisplay::from_predictions`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_confusion_matrix`](crate::metrics::try_confusion_matrix), as
    /// `PlotError::Model`.
    ///
    /// ```
    /// use rusmlai::plot::error::PlotError;
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y_true = Series::new("y".into(), ["cat", "dog", "cat"]);
    /// let y_pred = Series::new("p".into(), ["cat", "dog"]);
    /// let result = ConfusionMatrixDisplay::try_from_predictions(&y_true, &y_pred, "");
    /// assert!(matches!(result, Err(PlotError::Model(ModelError::LengthMismatch { .. }))));
    /// ```
    pub fn try_from_predictions(
        y_true: &Series,
        y_pred: &Series,
        normalize: &str,
    ) -> Result<Figure, PlotError> {
        Self::figure(y_true, y_pred, normalize, None)
    }

    /// [`ConfusionMatrixDisplay::from_predictions`] of `model`'s predictions on `dataset`
    /// against its column `target`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").drop(&["id", "name", "batch"]).dropna(&[]);
    /// let mut model = DecisionTreeClassifier::new().max_depth(2);
    /// model.fit(&ds, "passed");
    /// let svg = ConfusionMatrixDisplay::from_estimator(&model, &ds, "passed", "").svg();
    /// assert!(svg.contains("Predicted label = true"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.metrics import ConfusionMatrixDisplay
    /// from sklearn.tree import DecisionTreeClassifier
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").drop(columns=["id", "name", "batch"]).dropna()
    /// x, y = ds.drop(columns=["passed"]), ds["passed"]
    /// model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(x, y)
    /// ConfusionMatrixDisplay.from_estimator(model, x, y)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        normalize: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, normalize).or_fatal()
    }

    /// [`ConfusionMatrixDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict` and of [`ConfusionMatrixDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` is not a column.
    pub fn try_from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        normalize: &str,
    ) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        Self::figure(
            &y_true,
            &model.try_predict(dataset)?,
            normalize,
            csv(dataset),
        )
    }

    fn figure(
        y_true: &Series,
        y_pred: &Series,
        normalize: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        // Counted before the matrix: 5,000 labels would be 25 million cells.
        let classes: usize = unique_labels(y_true, y_pred)?.0.len();
        if classes > MAX_CLASSES {
            return Err(PlotError::Undefined(format!(
                "{classes} classes; a confusion matrix draws at most {MAX_CLASSES} (confusion_matrix has no limit)"
            )));
        }
        let (labels, grid): (Vec<String>, Vec<Vec<f64>>) =
            labeled_confusion_matrix(y_true, y_pred, normalize)?;
        let texts: Texts = Texts {
            title: "Confusion Matrix".to_string(),
            x: "Predicted label".to_string(),
            y: "True label".to_string(),
            value: if normalize.is_empty() {
                "count"
            } else {
                "share"
            }
            .to_string(),
            ..Texts::default()
        };
        let result: PlotResult = PlotResult::Matrix {
            x_labels: labels.clone(),
            y_labels: labels,
            grid,
        };
        let fixed: Option<(f64, f64)> = (!normalize.is_empty()).then_some((0.0, 1.0));
        let chart: Chart = Chart {
            name: "ConfusionMatrixDisplay",
            texts,
            body: Body::Matrix { result, fixed },
        };
        Ok(Figure::new(chart, csv).values(true))
    }
}

/// The ROC curve: the true positive rate against the false positive rate, with the area under
/// it in the subtitle (scikit-learn's `RocCurveDisplay`).
pub struct RocCurveDisplay;

impl RocCurveDisplay {
    /// The ROC curve of `y_score`, the positive class's score, against `y_true`, from
    /// [`roc_curve`](crate::metrics::roc_curve); `pos_label` is that of `roc_curve`.
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y = Series::new("y".into(), [0, 0, 1, 1]);
    /// let score = Series::new("s".into(), [0.1, 0.4, 0.35, 0.8]);
    /// let svg = RocCurveDisplay::from_predictions(&y, &score, "").svg();
    /// assert!(svg.contains("AUC = 0.75"));
    /// ```
    ///
    /// Edge case: three classes have no ROC curve without a positive class:
    /// ```should_panic
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y = Series::new("y".into(), [0, 1, 2]);
    /// let score = Series::new("s".into(), [0.1, 0.5, 0.9]);
    /// RocCurveDisplay::from_predictions(&y, &score, ""); // panics: two classes
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// from sklearn.metrics import RocCurveDisplay
    /// display = RocCurveDisplay.from_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    /// assert display.roc_auc == 0.75
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_predictions(y_true: &Series, y_score: &Series, pos_label: &str) -> Figure {
        Self::try_from_predictions(y_true, y_score, pos_label).or_fatal()
    }

    /// [`RocCurveDisplay::from_predictions`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_roc_curve`](crate::metrics::try_roc_curve), as `PlotError::Model`.
    pub fn try_from_predictions(
        y_true: &Series,
        y_score: &Series,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        Self::figure(y_true, y_score, pos_label, None)
    }

    /// [`RocCurveDisplay::from_predictions`] of `model`'s `predict_proba` on `dataset`: the
    /// column of `pos_label`, or of the greater class for `""` with two classes.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").drop(&["id", "name", "batch"]).dropna(&[]);
    /// let mut model = LogisticRegression::new();
    /// model.fit(&ds, "passed");
    /// let svg = RocCurveDisplay::from_estimator(&model, &ds, "passed", "").svg();
    /// assert!(svg.contains("AUC = "));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.linear_model import LogisticRegression
    /// from sklearn.metrics import RocCurveDisplay
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").drop(columns=["id", "name", "batch"]).dropna()
    /// x, y = ds.drop(columns=["passed"]), ds["passed"]
    /// RocCurveDisplay.from_estimator(LogisticRegression().fit(x, y), x, y)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        pos_label: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, pos_label).or_fatal()
    }

    /// [`RocCurveDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict_proba` (or its decision function, for a model without
    /// probabilities) and of [`RocCurveDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` or `pos_label` is not a column.
    pub fn try_from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        let score: Series = positive_score(model, dataset, &y_true, pos_label, true)?;
        Self::figure(&y_true, &score, scored(&score, pos_label), csv(dataset))
    }

    fn figure(
        y_true: &Series,
        y_score: &Series,
        pos_label: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        let (fpr, tpr, _) = roc(y_true, y_score, pos_label)?;
        let texts: Texts = Texts {
            title: "ROC Curve".to_string(),
            subtitle: format!("AUC = {}", crate::plot::svg::format_value(area(&fpr, &tpr))),
            x: "False Positive Rate".to_string(),
            y: "True Positive Rate".to_string(),
            value: "True Positive Rate".to_string(),
            ..Texts::default()
        };
        let points: Vec<(f64, f64)> = fpr.into_iter().zip(tpr).collect();
        Ok(line("RocCurveDisplay", texts, &points, None, csv))
    }
}

/// The precision against the recall at each threshold, with the average precision in the
/// subtitle (scikit-learn's `PrecisionRecallDisplay`). The points are joined by straight
/// lines; scikit-learn draws steps.
pub struct PrecisionRecallDisplay;

impl PrecisionRecallDisplay {
    /// The curve of [`precision_recall_curve`](crate::metrics::precision_recall_curve);
    /// `pos_label` is that of `roc_curve`.
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y = Series::new("y".into(), [0, 0, 1, 1]);
    /// let score = Series::new("s".into(), [0.1, 0.4, 0.35, 0.8]);
    /// let svg = PrecisionRecallDisplay::from_predictions(&y, &score, "").svg();
    /// assert!(svg.contains("AP = 0.83"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// from sklearn.metrics import PrecisionRecallDisplay
    /// display = PrecisionRecallDisplay.from_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    /// assert abs(display.average_precision - 5 / 6) < 1e-15
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_predictions(y_true: &Series, y_score: &Series, pos_label: &str) -> Figure {
        Self::try_from_predictions(y_true, y_score, pos_label).or_fatal()
    }

    /// [`PrecisionRecallDisplay::from_predictions`] that returns an error instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_precision_recall_curve`](crate::metrics::try_precision_recall_curve),
    /// as `PlotError::Model`.
    pub fn try_from_predictions(
        y_true: &Series,
        y_score: &Series,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        Self::figure(y_true, y_score, pos_label, None)
    }

    /// [`PrecisionRecallDisplay::from_predictions`] of `model`'s `predict_proba` on
    /// `dataset`, as [`RocCurveDisplay::from_estimator`] takes it.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").drop(&["id", "name", "batch"]).dropna(&[]);
    /// let mut model = LogisticRegression::new();
    /// model.fit(&ds, "passed");
    /// let svg = PrecisionRecallDisplay::from_estimator(&model, &ds, "passed", "").svg();
    /// assert!(svg.contains("AP = "));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.linear_model import LogisticRegression
    /// from sklearn.metrics import PrecisionRecallDisplay
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").drop(columns=["id", "name", "batch"]).dropna()
    /// x, y = ds.drop(columns=["passed"]), ds["passed"]
    /// PrecisionRecallDisplay.from_estimator(LogisticRegression().fit(x, y), x, y)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        pos_label: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, pos_label).or_fatal()
    }

    /// [`PrecisionRecallDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`RocCurveDisplay::try_from_estimator`].
    pub fn try_from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        let score: Series = positive_score(model, dataset, &y_true, pos_label, true)?;
        Self::figure(&y_true, &score, scored(&score, pos_label), csv(dataset))
    }

    fn figure(
        y_true: &Series,
        y_score: &Series,
        pos_label: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        // `""` is the curve's label, the greater one, as the docs say (with labels 1 and 2,
        // `average_precision_score`'s 1 scored the other class; scikit-learn's display refuses).
        let (precision, recall, _) = precision_recall(y_true, y_score, pos_label)?;
        let ap: f64 = average_precision(&precision, &recall);
        let texts: Texts = Texts {
            title: "Precision-Recall Curve".to_string(),
            subtitle: format!("AP = {}", crate::plot::svg::format_value(ap)),
            x: "Recall".to_string(),
            y: "Precision".to_string(),
            value: "Precision".to_string(),
            ..Texts::default()
        };
        let points: Vec<(f64, f64)> = recall.into_iter().zip(precision).rev().collect();
        Ok(line("PrecisionRecallDisplay", texts, &points, None, csv))
    }
}

/// A regressor's errors: each row's residual (true − predicted) against its prediction, or
/// the true value against the prediction with the line y = x (scikit-learn's
/// `PredictionErrorDisplay`). It draws 2,500 sampled rows, like `scatter`; `.sample(n)`
/// changes it (scikit-learn: 1,000).
pub struct PredictionErrorDisplay;

impl PredictionErrorDisplay {
    /// The errors of `y_pred` against `y_true`. `kind` is `"residual_vs_predicted"` or
    /// `"actual_vs_predicted"`.
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y_true = Series::new("y".into(), [1.0, 2.0, 3.0, 4.0]);
    /// let y_pred = Series::new("p".into(), [1.5, 1.5, 3.5, 3.5]);
    /// let svg = PredictionErrorDisplay::from_predictions(&y_true, &y_pred, "residual_vs_predicted").svg();
    /// assert!(svg.contains("Residuals (actual - predicted) = -0.5"));
    /// ```
    ///
    /// The true values with the line of a perfect model:
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y_true = Series::new("y".into(), [1.0, 2.0, 3.0]);
    /// let y_pred = Series::new("p".into(), [1.0, 2.5, 2.5]);
    /// let svg = PredictionErrorDisplay::from_predictions(&y_true, &y_pred, "actual_vs_predicted").svg();
    /// assert!(svg.contains("Actual values"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import numpy as np
    /// from sklearn.metrics import PredictionErrorDisplay
    /// y_true, y_pred = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 1.5, 3.5, 3.5])
    /// display = PredictionErrorDisplay.from_predictions(y_true, y_pred)
    /// assert display.y_true.tolist() == [1.0, 2.0, 3.0, 4.0]
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_predictions(y_true: &Series, y_pred: &Series, kind: &str) -> Figure {
        Self::try_from_predictions(y_true, y_pred, kind).or_fatal()
    }

    /// [`PredictionErrorDisplay::from_predictions`] that returns an error instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// `PlotError::Model` for inputs of different lengths, nulls, or another `kind`.
    pub fn try_from_predictions(
        y_true: &Series,
        y_pred: &Series,
        kind: &str,
    ) -> Result<Figure, PlotError> {
        Self::figure(y_true, y_pred, kind, None)
    }

    /// [`PredictionErrorDisplay::from_predictions`] of `model`'s predictions on `dataset`
    /// against its column `target`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "cgpa"]).dropna(&[]);
    /// let mut model = LinearRegression::new();
    /// model.fit(&ds, "cgpa");
    /// let svg = PredictionErrorDisplay::from_estimator(&model, &ds, "cgpa", "residual_vs_predicted").svg();
    /// assert!(svg.contains("Predicted values"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.linear_model import LinearRegression
    /// from sklearn.metrics import PredictionErrorDisplay
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")[["age", "cgpa"]].dropna()
    /// x, y = ds[["age"]], ds["cgpa"]
    /// PredictionErrorDisplay.from_estimator(LinearRegression().fit(x, y), x, y)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Regressor,
        dataset: &Dataset,
        target: &str,
        kind: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, kind).or_fatal()
    }

    /// [`PredictionErrorDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict` and of [`PredictionErrorDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` is not a column.
    pub fn try_from_estimator(
        model: &impl Regressor,
        dataset: &Dataset,
        target: &str,
        kind: &str,
    ) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        Self::figure(&y_true, &model.try_predict(dataset)?, kind, csv(dataset))
    }

    fn figure(
        y_true: &Series,
        y_pred: &Series,
        kind: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        let residuals: bool = match kind {
            "residual_vs_predicted" => true,
            "actual_vs_predicted" => false,
            _ => {
                return Err(PlotError::from(ModelError::InvalidSetting {
                    setting: "kind",
                    value: kind.into(),
                    expected: "\"residual_vs_predicted\" or \"actual_vs_predicted\"",
                }));
            }
        };
        if y_true.len() != y_pred.len() {
            return Err(PlotError::from(ModelError::LengthMismatch {
                y_true: y_true.len(),
                y_pred: y_pred.len(),
            }));
        }
        // NaN, inf and nulls are skipped, as matplotlib skips them in scikit-learn's display;
        // text that is no number ("bad") is an error, not a dropped row.
        let read = |s: &Series| match s.dtype().is_string() {
            true => s.strict_cast(&DataType::Float64),
            false => s.cast(&DataType::Float64),
        };
        let (t, p): (Series, Series) = (read(y_true)?, read(y_pred)?);
        // Integers subtract exactly before they become f64: 2^53 + 1 and 2^53 are one f64, but
        // their residual is 1, as numpy's int64 subtraction gives it.
        // UInt64 past i64::MAX too.
        let integers = |s: &Series| -> Option<Vec<Option<i128>>> {
            match s.dtype().is_integer() {
                false => None,
                true => match s.strict_cast(&DataType::Int64) {
                    Ok(i) => Some(i.i64().ok()?.iter().map(|v| v.map(i128::from)).collect()),
                    Err(_) => Some(
                        s.strict_cast(&DataType::UInt64)
                            .ok()?
                            .u64()
                            .ok()?
                            .iter()
                            .map(|v| v.map(i128::from))
                            .collect(),
                    ),
                },
            }
        };
        // A whole float beside an integer too (2^53 + 1 against 2^53.0): a float holds its value
        // exactly, so the difference does. Any other pair subtracts as floats.
        let whole_floats = |s: &Series| -> Option<Vec<Option<i128>>> {
            let floats: Series = s.cast(&DataType::Float64).ok()?;
            Some(
                floats
                    .f64()
                    .ok()?
                    .iter()
                    .map(|v| {
                        v.filter(|v| v.is_finite() && v.fract() == 0.0 && v.abs() < 1e30)
                            .map(|v| v as i128)
                    })
                    .collect(),
            )
        };
        let exact: Option<Vec<Option<f64>>> = match (residuals, integers(y_true), integers(y_pred))
        {
            (true, Some(a), Some(b)) => Some(
                a.iter()
                    .zip(&b)
                    .map(|(a, b)| Some((a.as_ref()? - b.as_ref()?) as f64))
                    .collect(),
            ),
            (true, Some(a), None) if !y_pred.dtype().is_string() => whole_floats(y_pred).map(|b| {
                a.iter()
                    .zip(&b)
                    .zip(
                        p.f64()
                            .into_iter()
                            .flat_map(|p| p.iter())
                            .zip(t.f64().into_iter().flat_map(|t| t.iter())),
                    )
                    .map(|((a, b), (p, t))| match (a, b) {
                        (Some(a), Some(b)) => Some((a - b) as f64),
                        _ => Some(t? - p?),
                    })
                    .collect()
            }),
            (true, None, Some(b)) if !y_true.dtype().is_string() => whole_floats(y_true).map(|a| {
                a.iter()
                    .zip(&b)
                    .zip(
                        p.f64()
                            .into_iter()
                            .flat_map(|p| p.iter())
                            .zip(t.f64().into_iter().flat_map(|t| t.iter())),
                    )
                    .map(|((a, b), (p, t))| match (a, b) {
                        (Some(a), Some(b)) => Some((a - b) as f64),
                        _ => Some(t? - p?),
                    })
                    .collect()
            }),
            _ => None,
        };
        let points: Vec<(f64, f64, usize)> = t
            .f64()?
            .iter()
            .zip(p.f64()?.iter())
            .enumerate()
            .filter_map(|(i, (t, p))| {
                let y: f64 = match (&exact, residuals) {
                    (Some(exact), _) => exact[i]?,
                    (None, true) => t? - p?,
                    (None, false) => t?,
                };
                Some((p?, y, 0))
            })
            .filter(|(x, y, _)| x.abs() <= crate::plot::BOUND && y.abs() <= crate::plot::BOUND) // as `plot::rows`: past it the axes cannot hold a point
            .collect();
        if points.is_empty() {
            return Err(PlotError::EmptyResult("y_true and y_pred".to_string()));
        }
        let y: &str = if residuals {
            "Residuals (actual - predicted)"
        } else {
            "Actual values"
        };
        let texts: Texts = Texts {
            title: "Prediction Errors".to_string(),
            x: "Predicted values".to_string(),
            y: y.to_string(),
            value: y.to_string(),
            ..Texts::default()
        };
        let rows: usize = points.len();
        // The line of a perfect model: y = 0 for residuals, y = x for actual values.
        let fit: (f64, f64) = if residuals { (0.0, 0.0) } else { (0.0, 1.0) };
        let body: Body = Body::Xy {
            hue_labels: Vec::new(),
            points,
            rows,
            fit: Some((0.0, fit.0, fit.1)),
            under: Under::Nothing,
        };
        Ok(Figure::new(
            Chart {
                name: "PredictionErrorDisplay",
                texts,
                body,
            },
            csv,
        ))
    }
}

/// The share of positive rows against the mean predicted probability, per bin of the
/// probability, with the line of a perfectly calibrated model (scikit-learn's
/// `CalibrationDisplay`).
pub struct CalibrationDisplay;

impl CalibrationDisplay {
    /// The curve of [`calibration_curve`](crate::metrics::calibration_curve) with its
    /// `n_bins` (scikit-learn: 5), `strategy` (`"uniform"` or `"quantile"`) and `pos_label`.
    ///
    /// ```
    /// use rusmlai::polars::prelude::*;
    /// use rusmlai::prelude::*;
    /// let y = Series::new("y".into(), [0, 0, 1, 1, 1]);
    /// let p = Series::new("p".into(), [0.1, 0.3, 0.6, 0.7, 0.9]);
    /// let svg = CalibrationDisplay::from_predictions(&y, &p, 3, "uniform", "").svg();
    /// assert!(svg.contains("Mean predicted probability = 0.6"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// from sklearn.calibration import CalibrationDisplay
    /// display = CalibrationDisplay.from_predictions([0, 0, 1, 1, 1], [0.1, 0.3, 0.6, 0.7, 0.9], n_bins=3)
    /// assert display.prob_true.tolist() == [0.0, 1.0, 1.0]
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_predictions(
        y_true: &Series,
        y_prob: &Series,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
    ) -> Figure {
        Self::try_from_predictions(y_true, y_prob, n_bins, strategy, pos_label).or_fatal()
    }

    /// [`CalibrationDisplay::from_predictions`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_calibration_curve`], as
    /// `PlotError::Model`.
    pub fn try_from_predictions(
        y_true: &Series,
        y_prob: &Series,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        Self::figure(y_true, y_prob, n_bins, strategy, pos_label, None)
    }

    /// [`CalibrationDisplay::from_predictions`] of `model`'s `predict_proba` on `dataset`, as
    /// [`RocCurveDisplay::from_estimator`] takes it.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").drop(&["id", "name", "batch"]).dropna(&[]);
    /// let mut model = LogisticRegression::new();
    /// model.fit(&ds, "passed");
    /// let svg = CalibrationDisplay::from_estimator(&model, &ds, "passed", 5, "uniform", "").svg();
    /// assert!(svg.contains("Fraction of positives"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.calibration import CalibrationDisplay
    /// from sklearn.linear_model import LogisticRegression
    /// ds = pd.read_csv("tests/fixtures/data/students.csv").drop(columns=["id", "name", "batch"]).dropna()
    /// x, y = ds.drop(columns=["passed"]), ds["passed"]
    /// CalibrationDisplay.from_estimator(LogisticRegression().fit(x, y), x, y, n_bins=5)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, n_bins, strategy, pos_label).or_fatal()
    }

    /// [`CalibrationDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`RocCurveDisplay::try_from_estimator`] and of
    /// [`CalibrationDisplay::try_from_predictions`].
    pub fn try_from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
    ) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        let score: Series = positive_score(model, dataset, &y_true, pos_label, false)?;
        Self::figure(
            &y_true,
            &score,
            n_bins,
            strategy,
            scored(&score, pos_label),
            csv(dataset),
        )
    }

    fn figure(
        y_true: &Series,
        y_prob: &Series,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        let (prob_true, prob_pred) =
            try_calibration_curve(y_true, y_prob, n_bins, strategy, pos_label)?;
        let texts: Texts = Texts {
            title: "Calibration Curve".to_string(),
            subtitle: "the line is a perfectly calibrated model".to_string(),
            x: "Mean predicted probability".to_string(),
            y: "Fraction of positives".to_string(),
            value: "Fraction of positives".to_string(),
            ..Texts::default()
        };
        let points: Vec<(f64, f64)> = prob_pred.into_iter().zip(prob_true).collect();
        Ok(line(
            "CalibrationDisplay",
            texts,
            &points,
            Some((0.0, 1.0)),
            csv,
        ))
    }
}

/// The scores of a model against how many rows it trained on: one line for the training rows and
/// one for the held-out ones, each the mean over the folds with a band of one standard deviation
/// (scikit-learn's `LearningCurveDisplay`). `.hue_order(&["Test"])` draws one of them alone.
pub struct LearningCurveDisplay;

impl LearningCurveDisplay {
    /// The [`learning_curve`](crate::models::learning_curve) of `model` on `dataset`: it trains a
    /// copy per size and fold, so save the curve and use
    /// [`from_scores`](LearningCurveDisplay::from_scores) to draw it again.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let x: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 60)).collect();
    /// let y: Vec<f64> = x.iter().map(|x| 2.0 * x + (x * 13.0) % 7.0).collect();
    /// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
    /// let model = DecisionTreeRegressor::new();
    /// let svg = LearningCurveDisplay::from_estimator(&model, &ds, "y", TrainSizes::default(), 5, "").svg();
    /// assert!(svg.contains("Number of samples in the training set"));
    /// ```
    ///
    /// The axis is named after the scorer, and the sizes can be counts of rows:
    /// ```
    /// use rusmlai::prelude::*;
    /// let x: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 60)).collect();
    /// let y: Vec<f64> = x.iter().map(|x| 2.0 * x + (x * 13.0) % 7.0).collect();
    /// let ds = Dataset::new(df!("x" => x, "y" => y).unwrap(), "");
    /// let svg = LearningCurveDisplay::from_estimator(&Ridge::new(), &ds, "y", [10, 20, 40], 3, "neg_mean_absolute_error").svg();
    /// assert!(svg.contains("Negative mean absolute error"));
    /// ```
    ///
    /// Edge case: more rows than a training fold holds panics:
    /// ```should_panic
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [1.0, 2.0, 3.0, 4.0]).unwrap(), "");
    /// LearningCurveDisplay::from_estimator(&Ridge::new(), &ds, "y", [100], 2, ""); // panics: train_sizes
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import numpy as np
    /// from sklearn.model_selection import LearningCurveDisplay
    /// from sklearn.tree import DecisionTreeRegressor
    /// x = np.array([i * 7 % 60 for i in range(60)], dtype=float)
    /// y = 2 * x + (x * 13) % 7
    /// display = LearningCurveDisplay.from_estimator(DecisionTreeRegressor(random_state=42), x[:, None], y, cv=5)
    /// assert display.train_sizes.tolist() == [4, 15, 26, 37, 48]
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator<M: Model + Clone + Send + Sync>(
        model: &M,
        dataset: &Dataset,
        target: &str,
        train_sizes: impl Into<TrainSizes>,
        cv: impl Into<Cv>,
        scoring: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, train_sizes, cv, scoring).or_fatal()
    }

    /// [`LearningCurveDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_learning_curve`], as `PlotError::Model`.
    pub fn try_from_estimator<M: Model + Clone + Send + Sync>(
        model: &M,
        dataset: &Dataset,
        target: &str,
        train_sizes: impl Into<TrainSizes>,
        cv: impl Into<Cv>,
        scoring: &str,
    ) -> Result<Figure, PlotError> {
        let curve: LearningCurve =
            try_learning_curve(model, dataset, target, train_sizes, cv, scoring)?;
        // scikit-learn's axis name: "neg_mean_squared_error" is "Negative mean squared error".
        let name: String = match scoring.strip_prefix("neg_") {
            Some(error) => format!("Negative {error}"),
            None if scoring.is_empty() => "Score".to_string(),
            None => scoring[..1].to_uppercase() + &scoring[1..],
        };
        Self::figure(&curve, &name.replace('_', " "), csv(dataset))
    }

    /// The chart of a curve that [`learning_curve`](crate::models::learning_curve) gave;
    /// `score_name` names the y axis (`""`: `Score`).
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let curve: LearningCurve = (vec![10, 20], vec![vec![0.9, 1.0], vec![0.9, 0.9]], vec![vec![0.5, 0.7], vec![0.8, 0.8]]);
    /// let svg = LearningCurveDisplay::from_scores(&curve, "R²").svg();
    /// assert!(svg.contains("R²"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import numpy as np
    /// from sklearn.model_selection import LearningCurveDisplay
    /// train, test = np.array([[0.9, 1.0], [0.9, 0.9]]), np.array([[0.5, 0.7], [0.8, 0.8]])
    /// display = LearningCurveDisplay(train_sizes=np.array([10, 20]), train_scores=train, test_scores=test, score_name="R2")
    /// display.plot()
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_scores(curve: &LearningCurve, score_name: &str) -> Figure {
        Self::try_from_scores(curve, score_name).or_fatal()
    }

    /// [`LearningCurveDisplay::from_scores`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// `PlotError::Undefined` unless the curve has a row of scores per size, and
    /// `PlotError::EmptyResult` when no score is a number.
    pub fn try_from_scores(curve: &LearningCurve, score_name: &str) -> Result<Figure, PlotError> {
        Self::figure(
            curve,
            if score_name.is_empty() {
                "Score"
            } else {
                score_name
            },
            None,
        )
    }

    fn figure(
        (sizes, train, test): &LearningCurve,
        score_name: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        if train.len() != sizes.len() || test.len() != sizes.len() {
            let (n, a, b): (usize, usize, usize) = (sizes.len(), train.len(), test.len());
            return Err(PlotError::Undefined(format!(
                "{n} sizes with {a} rows of train scores and {b} of test scores"
            )));
        }
        let mut points: Vec<(f64, f64, usize)> = Vec::new();
        let mut bands: Vec<(f64, f64, f64, usize)> = Vec::new();
        for (hue, scores) in [train, test].into_iter().enumerate() {
            for (n, folds) in sizes.iter().zip(scores) {
                let (x, (mean, std)): (f64, (f64, f64)) = (*n as f64, mean_std(folds));
                points.push((x, mean, hue));
                bands.push((x, mean - std, mean + std, hue));
            }
        }
        if !points.iter().any(|p| p.1.is_finite()) {
            return Err(PlotError::EmptyResult("the scores".into())); // every one is NaN
        }
        let folds: usize = train.iter().chain(test).map(Vec::len).max().unwrap_or(0);
        let texts: Texts = Texts {
            title: "Learning Curve".to_string(),
            subtitle: format!("mean of {folds} folds; the band is one standard deviation"),
            x: "Number of samples in the training set".to_string(),
            y: score_name.to_string(),
            value: score_name.to_string(),
            hue: "Rows".to_string(),
        };
        let hue_labels: Vec<String> = vec!["Train".to_string(), "Test".to_string()];
        let body: Body = Body::Xy {
            hue_labels,
            points,
            rows: 0,
            fit: None,
            under: Under::Bands(bands),
        };
        Ok(Figure::new(
            Chart {
                name: "LearningCurveDisplay",
                texts,
                body,
            },
            csv,
        ))
    }
}

/// Which class a model picks at each point of a plane of two features: colored regions with the
/// rows on top (scikit-learn's `DecisionBoundaryDisplay` with its scatter plot).
pub struct DecisionBoundaryDisplay;

/// Grid points per side, scikit-learn's `grid_resolution`.
const GRID: usize = 100;

impl DecisionBoundaryDisplay {
    /// The regions of `model`, a classifier fitted on two number columns, over the range of
    /// `dataset`'s two features plus 1 on every side (scikit-learn's `eps`). `dataset` holds
    /// those two columns and `target`, whose classes color the dots; pick them with
    /// [`Dataset::select`] first.
    ///
    /// `response_method` is `"predict"` (each region in the color of its class),
    /// `"predict_proba"` (the surer the model, the stronger the color), or `""`:
    /// `"predict_proba"` where the model has it, else `"predict"`.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(
    ///     df!(
    ///         "x1" => [1.0, 1.5, 2.0, 4.0, 4.5, 5.0],
    ///         "x2" => [2.0, 1.0, 1.5, 4.0, 5.0, 4.5],
    ///         "kind" => ["a", "a", "a", "b", "b", "b"],
    ///     )
    ///     .unwrap(),
    ///     "",
    /// );
    /// let mut model = LogisticRegression::new();
    /// model.fit(&ds, "kind");
    /// let svg = DecisionBoundaryDisplay::from_estimator(&model, &ds, "kind", "").svg();
    /// assert!(svg.contains("kind = b"));
    /// ```
    ///
    /// Three classes, flat regions, on a file:
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "cgpa", "batch"]).dropna(&[]);
    /// let mut model = DecisionTreeClassifier::new().max_depth(3);
    /// model.fit(&ds, "batch");
    /// let svg = DecisionBoundaryDisplay::from_estimator(&model, &ds, "batch", "predict").title("Batches").svg();
    /// assert!(svg.contains("Batches"));
    /// ```
    ///
    /// Edge case: more than two features panics:
    /// ```should_panic
    /// use rusmlai::prelude::*;
    /// let ds = Dataset::new(df!("a" => [1.0, 2.0], "b" => [1.0, 0.0], "c" => [0.0, 1.0], "y" => ["n", "p"]).unwrap(), "");
    /// let mut model = LogisticRegression::new();
    /// model.fit(&ds, "y");
    /// DecisionBoundaryDisplay::from_estimator(&model, &ds, "y", ""); // panics: two features
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// from sklearn.inspection import DecisionBoundaryDisplay
    /// from sklearn.linear_model import LogisticRegression
    /// x = pd.DataFrame({"x1": [1.0, 1.5, 2.0, 4.0, 4.5, 5.0], "x2": [2.0, 1.0, 1.5, 4.0, 5.0, 4.5]})
    /// kind = ["a", "a", "a", "b", "b", "b"]
    /// model = LogisticRegression().fit(x, kind)
    /// display = DecisionBoundaryDisplay.from_estimator(model, x, response_method="predict_proba")
    /// display.ax_.scatter(x["x1"], x["x2"], c=[0, 0, 0, 1, 1, 1], edgecolor="k")
    /// assert display.response.shape == (100, 100)
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        response_method: &str,
    ) -> Figure {
        Self::try_from_estimator(model, dataset, target, response_method).or_fatal()
    }

    /// [`DecisionBoundaryDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// `PlotError::Undefined` unless `dataset` has two features besides `target`,
    /// `PlotError::Dataset` for one that is no number, [`ModelError::InvalidSetting`] for an
    /// unknown `response_method`, and the errors of the model's predictions.
    pub fn try_from_estimator(
        model: &impl Classifier,
        dataset: &Dataset,
        target: &str,
        response_method: &str,
    ) -> Result<Figure, PlotError> {
        dataset.column(target)?;
        let features: Vec<String> = dataset
            .columns()
            .into_iter()
            .filter(|c| c != target)
            .collect();
        let [x, y]: &[String; 2] = features.as_slice().try_into().map_err(|_| {
            PlotError::Undefined(format!(
                "{} features ({}); a decision boundary needs two: ds.select(&[\"x1\", \"x2\", \"{target}\"])",
                features.len(),
                features.join(", ")
            ))
        })?;
        let shaded: bool = match response_method {
            "" => model.has_predict_proba(),
            "predict_proba" => true,
            "predict" => false,
            other => {
                return Err(PlotError::from(ModelError::InvalidSetting {
                    setting: "response_method",
                    value: other.into(),
                    expected: "\"\", \"predict\" or \"predict_proba\"",
                }));
            }
        };
        let (drawn, rows): (DataFrame, usize) = sample(dataset, &[x, y, target])?;
        let limits = |c: &str| -> Result<(f64, f64), PlotError> {
            dataset.try_numeric_stats(c)?;
            let ends: DataFrame = plot::rows(dataset, &[x, y, target])
                .select([
                    col(c).cast(DataType::Float64).min().alias("lo"),
                    col(c).cast(DataType::Float64).max().alias("hi"),
                ])
                .collect()?;
            let (lo, hi): (Vec<f64>, Vec<f64>) = (f64s(&ends, "lo")?, f64s(&ends, "hi")?);
            match (lo[0], hi[0]) {
                (lo, hi) if lo.is_finite() && hi.is_finite() => Ok((lo - 1.0, hi + 1.0)),
                _ => Err(PlotError::EmptyResult(format!("{x}, {y}, {target}"))),
            }
        };
        let (xs, ys): ((f64, f64), (f64, f64)) = (limits(x)?, limits(y)?);
        let at = |i: usize, (lo, hi): (f64, f64)| lo + (hi - lo) * i as f64 / (GRID - 1) as f64;
        let grid: Dataset = Dataset::new(
            DataFrame::new_infer_height(vec![
                Series::new(
                    x.as_str().into(),
                    (0..GRID * GRID)
                        .map(|i| at(i % GRID, xs))
                        .collect::<Vec<f64>>(),
                )
                .into(),
                Series::new(
                    y.as_str().into(),
                    (0..GRID * GRID)
                        .map(|i| at(i / GRID, ys))
                        .collect::<Vec<f64>>(),
                )
                .into(),
            ])?,
            "",
        );
        let text = |labels: &Series| -> Result<Vec<String>, PlotError> {
            Ok(crate::utils::series_as_text(labels)?
                .str()?
                .iter()
                .map(|l| l.unwrap_or_default().to_string())
                .collect())
        };
        // The model's classes, then any of the rows it never saw.
        let mut classes: Vec<String>;
        let place = |classes: &mut Vec<String>, label: &str| {
            classes.iter().position(|c| c == label).unwrap_or_else(|| {
                classes.push(label.to_string());
                classes.len() - 1
            })
        };
        let cells: Vec<(usize, f64)> = if shaded {
            let proba: Dataset = model.try_predict_proba(&grid)?;
            classes = proba.columns();
            let columns: Vec<Vec<f64>> = classes
                .iter()
                .map(|c| proba.try_to_list(c))
                .collect::<Result<_, _>>()?;
            // From an even guess (0) to certain (1).
            let even: f64 = 1.0 / classes.len().max(2) as f64;
            (0..GRID * GRID)
                .map(|i| {
                    let best: usize = (1..columns.len())
                        .fold(0, |b, k| if columns[k][i] > columns[b][i] { k } else { b });
                    (best, (columns[best][i] - even) / (1.0 - even))
                })
                .collect()
        } else {
            classes =
                serde_json::from_value(model.learned()["classes_"].clone()).unwrap_or_default();
            let predicted: Vec<String> = text(&model.try_predict(&grid)?)?;
            predicted
                .iter()
                .map(|label| (place(&mut classes, label), 0.6))
                .collect()
        };
        let labels: Vec<String> = text(drawn.column(target)?.as_materialized_series())?;
        let points: Vec<(f64, f64, usize)> = (f64s(&drawn, x)?
            .into_iter()
            .zip(f64s(&drawn, y)?)
            .zip(&labels))
        .map(|((x, y), label)| (x, y, place(&mut classes, label)))
        .collect();
        let texts: Texts = Texts {
            title: "Decision Boundary".to_string(),
            subtitle: if shaded {
                "the stronger the color, the surer the model"
            } else {
                "the class the model predicts"
            }
            .to_string(),
            x: x.clone(),
            y: y.clone(),
            value: target.to_string(),
            hue: target.to_string(),
        };
        let under: Under = Under::Regions(Regions {
            x: xs,
            y: ys,
            size: GRID,
            cells,
        });
        let body: Body = Body::Xy {
            hue_labels: classes,
            points,
            rows,
            fit: None,
            under,
        };
        Ok(Figure::new(
            Chart {
                name: "DecisionBoundaryDisplay",
                texts,
                body,
            },
            csv(dataset),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{metrics::roc_auc_score, plot::result::PlotResult};

    /// `figure`, drawn once: `svg` turns off the save a dropped figure does.
    fn quiet(figure: Figure) -> Figure {
        let _ = figure.svg();
        figure
    }

    fn points(figure: &Figure) -> Vec<(f64, f64)> {
        match &figure.chart.body {
            Body::Xy { points, .. } => points.iter().map(|&(x, y, _)| (x, y)).collect(),
            _ => panic!("not this chart's body"),
        }
    }

    #[test]
    fn a_model_without_probabilities_draws_its_curves_from_its_decision_function() {
        // scikit-learn: RocCurveDisplay.from_estimator(RidgeClassifier().fit(x, y), x, y) has AUC 1.
        let ds: Dataset = Dataset::new(polars::df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y" => ["a", "a", "b", "a", "b", "b"]).unwrap(), "");
        let mut ridge = crate::models::RidgeClassifier::new();
        crate::models::Model::fit(&mut ridge, &ds, "y");
        let auc = |pos_label: &str| {
            quiet(RocCurveDisplay::try_from_estimator(&ridge, &ds, "y", pos_label).unwrap())
                .chart
                .texts
                .subtitle
                .clone()
        };
        // Rows 3 and 4 swap: 8 of 9 pairs ranked right, for either class.
        assert_eq!(auc(""), "AUC = 0.89");
        assert_eq!(auc("a"), auc("b"));
        PrecisionRecallDisplay::try_from_estimator(&ridge, &ds, "y", "")
            .unwrap()
            .svg();
        let calibration =
            CalibrationDisplay::try_from_estimator(&ridge, &ds, "y", 5, "uniform", "");
        assert!(matches!(
            calibration,
            Err(PlotError::Model(ModelError::NoProbabilities { .. }))
        ));
    }

    #[test]
    fn the_confusion_matrix_holds_the_counts_and_normalized_rows_sum_to_one() {
        let y_true = Series::new("y".into(), ["a", "a", "a", "b", "b"]);
        let y_pred = Series::new("p".into(), ["a", "b", "a", "b", "b"]);
        let grid = |normalize: &str| match &quiet(ConfusionMatrixDisplay::from_predictions(
            &y_true, &y_pred, normalize,
        ))
        .chart
        .body
        {
            Body::Matrix {
                result: PlotResult::Matrix { grid, .. },
                ..
            } => grid.clone(),
            _ => panic!("not this chart's body"),
        };
        assert_eq!(grid(""), [[2.0, 1.0], [0.0, 2.0]]); // rows are true labels, as in scikit-learn
        for row in grid("true") {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{row:?}");
        }
    }

    #[test]
    fn the_roc_curve_runs_from_the_origin_to_one_one_and_its_area_is_the_auc() {
        let y = Series::new("y".into(), [0, 0, 1, 1, 0, 1]);
        let score = Series::new("s".into(), [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]);
        let figure: Figure = quiet(RocCurveDisplay::from_predictions(&y, &score, ""));
        let line: Vec<(f64, f64)> = points(&figure);
        assert_eq!((line[0], *line.last().unwrap()), ((0.0, 0.0), (1.0, 1.0)));
        assert!(
            line.windows(2)
                .all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1),
            "{line:?}"
        );
        let auc: f64 = roc_auc_score(&y, &score);
        assert_eq!(
            figure.chart.texts.subtitle,
            format!("AUC = {}", crate::plot::svg::format_value(auc))
        );
    }

    #[test]
    fn the_precision_recall_curve_walks_recall_from_zero_to_one() {
        let y = Series::new("y".into(), [0, 0, 1, 1, 0, 1]);
        let score = Series::new("s".into(), [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]);
        let line: Vec<(f64, f64)> = points(&quiet(PrecisionRecallDisplay::from_predictions(
            &y, &score, "",
        )));
        assert_eq!((line[0].0, line.last().unwrap().0), (0.0, 1.0));
        assert!(line.windows(2).all(|w| w[0].0 <= w[1].0), "{line:?}");
        assert!(line.iter().all(|&(_, p)| (0.0..=1.0).contains(&p)));
    }

    fn under(figure: &Figure) -> &Under {
        match &figure.chart.body {
            Body::Xy { under, .. } => under,
            _ => panic!("not this chart's body"),
        }
    }

    #[test]
    fn a_learning_curve_draws_the_means_and_a_band_of_one_std() {
        // LearningCurveDisplay: train_scores.mean(axis=1) ± train_scores.std(axis=1)
        let nan: f64 = f64::NAN;
        let curve: LearningCurve = (
            vec![10, 20],
            vec![vec![nan, nan], vec![1.0, 1.0]],
            vec![vec![0.5, 0.7], vec![0.8, 0.8]],
        );
        let figure: Figure = quiet(LearningCurveDisplay::from_scores(&curve, ""));
        let points: Vec<(f64, f64)> = points(&figure);
        assert!(points[0].1.is_nan() && (points[2].1 - 0.6).abs() < 1e-12);
        let Under::Bands(bands) = under(&figure) else {
            panic!("no band")
        };
        let (x, low, high, hue) = bands[2];
        assert!((x, hue) == (10.0, 1) && (low - 0.5).abs() < 1e-12 && (high - 0.7).abs() < 1e-12);
        let svg: String = LearningCurveDisplay::from_scores(&curve, "").svg();
        assert!(
            !svg.contains("NaN"),
            "a size whose fits failed leaves no mark"
        );
        // One line alone keeps its own band only.
        assert_eq!(svg.matches("<polygon").count(), 1); // Train has one size left, no band
        assert_eq!(
            LearningCurveDisplay::from_scores(&curve, "")
                .hue_order(&["Train"])
                .svg()
                .matches("<polygon")
                .count(),
            0
        );
        let short: LearningCurve = (vec![10], vec![], vec![vec![1.0]]);
        assert!(LearningCurveDisplay::try_from_scores(&short, "").is_err());
        let empty: LearningCurve = (vec![10], vec![vec![nan]], vec![vec![nan]]);
        let none = LearningCurveDisplay::try_from_scores(&empty, "");
        let message: String = none
            .as_ref()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(matches!(none, Err(PlotError::EmptyResult(_))));
        assert!(
            message.contains("no rows of the scores have values"),
            "{message}"
        );
    }

    #[test]
    fn a_decision_boundary_asks_the_model_at_scikit_learns_grid_points() {
        // DecisionBoundaryDisplay: linspace(min - eps, max + eps, 100), eps = 1.
        let ds: Dataset = Dataset::new(
            polars::df!("a" => [0.0, 1.0, 2.0, 3.0], "b" => [5.0, 6.0, 5.0, 6.0], "y" => ["l", "l", "r", "r"]).unwrap(),
            "",
        );
        let mut tree = crate::models::DecisionTreeClassifier::new();
        tree.fit(&ds, "y");
        let regions = |figure: &Figure| match under(figure) {
            Under::Regions(r) => (r.x, r.y, r.size, r.cells.clone()),
            _ => panic!("no regions"),
        };
        for method in ["", "predict", "predict_proba"] {
            let figure: Figure = quiet(DecisionBoundaryDisplay::from_estimator(
                &tree, &ds, "y", method,
            ));
            let (x, y, size, cells) = regions(&figure);
            assert_eq!(
                (x, y, size, cells.len()),
                ((-1.0, 4.0), (4.0, 7.0), 100, 10_000)
            );
            // The split is a <= 1.5, in every row of the grid.
            for (i, (class, _)) in cells.iter().enumerate() {
                let a: f64 = -1.0 + 5.0 * (i % 100) as f64 / 99.0;
                assert_eq!(*class, usize::from(a > 1.5), "{method} at {a}");
            }
        }
        // Two regions, each one rectangle per row: runs are merged.
        let svg: String = DecisionBoundaryDisplay::from_estimator(&tree, &ds, "y", "predict").svg();
        assert_eq!(svg.matches("crispEdges").count(), 200);
        let few =
            DecisionBoundaryDisplay::try_from_estimator(&tree, &ds.select(&["a", "y"]), "y", "");
        assert!(matches!(few, Err(PlotError::Undefined(_))));
        let bad = DecisionBoundaryDisplay::try_from_estimator(&tree, &ds, "y", "decision_function");
        assert!(matches!(
            bad,
            Err(PlotError::Model(ModelError::InvalidSetting { .. }))
        ));
        // No probabilities: the classes themselves.
        let mut ridge = crate::models::RidgeClassifier::new();
        ridge.fit(&ds, "y");
        assert!(
            !quiet(DecisionBoundaryDisplay::from_estimator(
                &ridge, &ds, "y", ""
            ))
            .chart
            .texts
            .subtitle
            .contains("surer")
        );
    }
}
