//! Charts of a model's predictions, named after scikit-learn's display classes:
//! [`ConfusionMatrixDisplay`], [`RocCurveDisplay`], [`PrecisionRecallDisplay`],
//! [`PredictionErrorDisplay`] and [`CalibrationDisplay`]. Each has `from_predictions` (the
//! true and the predicted values) and `from_estimator` (a fitted model, the rows and the
//! target column), and draws with the renderers of the data charts: the confusion matrix is a
//! heatmap, the curves are line charts and the prediction errors a scatter chart. Options
//! chain on the [`Figure`] as on any chart. A figure from predictions has no CSV, so a
//! program saves it to `metadata/plots/` in the current folder; one from an estimator saves it
//! next to the rows' CSV.

use std::ffi::OsStr;

use polars::prelude::{DataType, IntoSeries, Series};

use crate::{
    dataset::Dataset,
    display::Figure,
    error::OrFatal,
    metrics::{average_precision, labeled_confusion_matrix, precision_recall, roc, try_calibration_curve, unique_labels},
    models::{Classifier, ModelError, Regressor},
    plot::{
        chart::{Body, Chart, Texts},
        error::PlotError,
        result::PlotResult,
        xy::thin_line,
    },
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
fn positive_score(model: &impl Classifier, dataset: &Dataset, y_true: &Series, pos_label: &str, rank: bool) -> Result<Series, PlotError> {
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
    let unknown = |classes: Vec<String>| PlotError::from(ModelError::UnknownClass { class: pos_label.into(), classes });
    let (scores, two): (Dataset, usize) = match model.try_predict_proba(dataset) {
        Ok(proba) => (proba, 2),
        Err(ModelError::NoProbabilities { .. }) if rank => (model.try_predict_method(dataset, "decision_function")?, 1),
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
            let mut labels: Vec<String> = serde_json::from_value(model.learned()["classes_"].clone()).unwrap_or_default();
            if labels.is_empty() {
                let present: Series = crate::utils::series_as_text(&y_true.drop_nulls().unique()?)?;
                labels = present.str()?.iter().flatten().map(str::to_string).collect();
            }
            if !labels.iter().any(|l| same(l, label)) {
                return Err(unknown(labels));
            }
            let decision: Series = columns[0].as_materialized_series().cast(&DataType::Float64)?;
            return Ok((decision.f64()? * -1.0).into_series().with_name(label.into()));
        }
        label => match columns.iter().find(|c| c.name() == label).or_else(|| columns.iter().find(|c| same(c.name(), label))) {
            Some(column) => column,
            None => return Err(unknown(columns.iter().map(|c| c.name().to_string()).collect())),
        },
    };
    Ok(column.as_materialized_series().clone())
}

/// The label of the class `score` is of: `""` is the model's greater class, the column
/// [`positive_score`] took (scikit-learn's `classes_[1]`), not the rule of the metric, which
/// reads 1 or the greater label of `y_true` (one class in a slice: another class).
fn scored<'a>(score: &'a Series, pos_label: &'a str) -> &'a str {
    if pos_label.is_empty() { score.name().as_str() } else { pos_label }
}

/// A line chart of `points` (x ascending), with a reference line y = a + b·x when `fit` is set.
fn line(name: &'static str, texts: Texts, points: &[(f64, f64)], fit: Option<(f64, f64)>, csv: Option<&OsStr>) -> Figure {
    let points: Vec<(f64, f64, usize)> = thin_line(points).into_iter().map(|(x, y)| (x, y, 0)).collect();
    let body: Body = Body::Xy { hue_labels: Vec::new(), points, rows: 0, fit: fit.map(|(a, b)| (0.0, a, b)) };
    Figure::new(Chart { name, texts, body }, csv)
}

/// The area under a curve of points in x order, by trapezoids (scikit-learn's `auc`).
fn area(xs: &[f64], ys: &[f64]) -> f64 {
    let pairs = xs.windows(2).zip(ys.windows(2));
    pairs.map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0).sum()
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
    pub fn try_from_predictions(y_true: &Series, y_pred: &Series, normalize: &str) -> Result<Figure, PlotError> {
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
    pub fn from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, normalize: &str) -> Figure {
        Self::try_from_estimator(model, dataset, target, normalize).or_fatal()
    }

    /// [`ConfusionMatrixDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict` and of [`ConfusionMatrixDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` is not a column.
    pub fn try_from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, normalize: &str) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        Self::figure(&y_true, &model.try_predict(dataset)?, normalize, csv(dataset))
    }

    fn figure(y_true: &Series, y_pred: &Series, normalize: &str, csv: Option<&OsStr>) -> Result<Figure, PlotError> {
        // Counted before the matrix: 5,000 labels would be 25 million cells.
        let classes: usize = unique_labels(y_true, y_pred)?.0.len();
        if classes > MAX_CLASSES {
            return Err(PlotError::Undefined(format!(
                "{classes} classes; a confusion matrix draws at most {MAX_CLASSES} (confusion_matrix has no limit)"
            )));
        }
        let (labels, grid): (Vec<String>, Vec<Vec<f64>>) = labeled_confusion_matrix(y_true, y_pred, normalize)?;
        let texts: Texts = Texts {
            title: "Confusion Matrix".to_string(),
            x: "Predicted label".to_string(),
            y: "True label".to_string(),
            value: if normalize.is_empty() { "count" } else { "share" }.to_string(),
            ..Texts::default()
        };
        let result: PlotResult = PlotResult::Matrix { x_labels: labels.clone(), y_labels: labels, grid };
        let fixed: Option<(f64, f64)> = (!normalize.is_empty()).then_some((0.0, 1.0));
        let chart: Chart = Chart { name: "ConfusionMatrixDisplay", texts, body: Body::Matrix { result, fixed } };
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
    pub fn try_from_predictions(y_true: &Series, y_score: &Series, pos_label: &str) -> Result<Figure, PlotError> {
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
    pub fn from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, pos_label: &str) -> Figure {
        Self::try_from_estimator(model, dataset, target, pos_label).or_fatal()
    }

    /// [`RocCurveDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict_proba` (or its decision function, for a model without
    /// probabilities) and of [`RocCurveDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` or `pos_label` is not a column.
    pub fn try_from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, pos_label: &str) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        let score: Series = positive_score(model, dataset, &y_true, pos_label, true)?;
        Self::figure(&y_true, &score, scored(&score, pos_label), csv(dataset))
    }

    fn figure(y_true: &Series, y_score: &Series, pos_label: &str, csv: Option<&OsStr>) -> Result<Figure, PlotError> {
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
    pub fn try_from_predictions(y_true: &Series, y_score: &Series, pos_label: &str) -> Result<Figure, PlotError> {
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
    pub fn from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, pos_label: &str) -> Figure {
        Self::try_from_estimator(model, dataset, target, pos_label).or_fatal()
    }

    /// [`PrecisionRecallDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`RocCurveDisplay::try_from_estimator`].
    pub fn try_from_estimator(model: &impl Classifier, dataset: &Dataset, target: &str, pos_label: &str) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        let score: Series = positive_score(model, dataset, &y_true, pos_label, true)?;
        Self::figure(&y_true, &score, scored(&score, pos_label), csv(dataset))
    }

    fn figure(y_true: &Series, y_score: &Series, pos_label: &str, csv: Option<&OsStr>) -> Result<Figure, PlotError> {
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
    pub fn try_from_predictions(y_true: &Series, y_pred: &Series, kind: &str) -> Result<Figure, PlotError> {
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
    pub fn from_estimator(model: &impl Regressor, dataset: &Dataset, target: &str, kind: &str) -> Figure {
        Self::try_from_estimator(model, dataset, target, kind).or_fatal()
    }

    /// [`PredictionErrorDisplay::from_estimator`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of `model.try_predict` and of [`PredictionErrorDisplay::try_from_predictions`];
    /// `PlotError::Dataset` when `target` is not a column.
    pub fn try_from_estimator(model: &impl Regressor, dataset: &Dataset, target: &str, kind: &str) -> Result<Figure, PlotError> {
        let y_true: Series = self::target(dataset, target)?;
        Self::figure(&y_true, &model.try_predict(dataset)?, kind, csv(dataset))
    }

    fn figure(y_true: &Series, y_pred: &Series, kind: &str, csv: Option<&OsStr>) -> Result<Figure, PlotError> {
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
            return Err(PlotError::from(ModelError::LengthMismatch { y_true: y_true.len(), y_pred: y_pred.len() }));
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
                    Err(_) => Some(s.strict_cast(&DataType::UInt64).ok()?.u64().ok()?.iter().map(|v| v.map(i128::from)).collect()),
                },
            }
        };
        // A whole float beside an integer too (2^53 + 1 against 2^53.0): a float holds its value
        // exactly, so the difference does. Any other pair subtracts as floats.
        let whole_floats = |s: &Series| -> Option<Vec<Option<i128>>> {
            let floats: Series = s.cast(&DataType::Float64).ok()?;
            Some(floats.f64().ok()?.iter().map(|v| v.filter(|v| v.is_finite() && v.fract() == 0.0 && v.abs() < 1e30).map(|v| v as i128)).collect())
        };
        let exact: Option<Vec<Option<f64>>> = match (residuals, integers(y_true), integers(y_pred)) {
            (true, Some(a), Some(b)) => Some(a.iter().zip(&b).map(|(a, b)| Some((a.as_ref()? - b.as_ref()?) as f64)).collect()),
            (true, Some(a), None) if !y_pred.dtype().is_string() => whole_floats(y_pred).map(|b| {
                a.iter().zip(&b).zip(p.f64().into_iter().flat_map(|p| p.iter()).zip(t.f64().into_iter().flat_map(|t| t.iter())))
                    .map(|((a, b), (p, t))| match (a, b) {
                        (Some(a), Some(b)) => Some((a - b) as f64),
                        _ => Some(t? - p?),
                    })
                    .collect()
            }),
            (true, None, Some(b)) if !y_true.dtype().is_string() => whole_floats(y_true).map(|a| {
                a.iter().zip(&b).zip(p.f64().into_iter().flat_map(|p| p.iter()).zip(t.f64().into_iter().flat_map(|t| t.iter())))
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
        let y: &str = if residuals { "Residuals (actual - predicted)" } else { "Actual values" };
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
        let body: Body = Body::Xy { hue_labels: Vec::new(), points, rows, fit: Some((0.0, fit.0, fit.1)) };
        Ok(Figure::new(Chart { name: "PredictionErrorDisplay", texts, body }, csv))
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
    pub fn from_predictions(y_true: &Series, y_prob: &Series, n_bins: usize, strategy: &str, pos_label: &str) -> Figure {
        Self::try_from_predictions(y_true, y_prob, n_bins, strategy, pos_label).or_fatal()
    }

    /// [`CalibrationDisplay::from_predictions`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// Those of [`try_calibration_curve`], as
    /// `PlotError::Model`.
    pub fn try_from_predictions(y_true: &Series, y_prob: &Series, n_bins: usize, strategy: &str, pos_label: &str) -> Result<Figure, PlotError> {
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
        Self::figure(&y_true, &score, n_bins, strategy, scored(&score, pos_label), csv(dataset))
    }

    fn figure(
        y_true: &Series,
        y_prob: &Series,
        n_bins: usize,
        strategy: &str,
        pos_label: &str,
        csv: Option<&OsStr>,
    ) -> Result<Figure, PlotError> {
        let (prob_true, prob_pred) = try_calibration_curve(y_true, y_prob, n_bins, strategy, pos_label)?;
        let texts: Texts = Texts {
            title: "Calibration Curve".to_string(),
            subtitle: "the line is a perfectly calibrated model".to_string(),
            x: "Mean predicted probability".to_string(),
            y: "Fraction of positives".to_string(),
            value: "Fraction of positives".to_string(),
            ..Texts::default()
        };
        let points: Vec<(f64, f64)> = prob_pred.into_iter().zip(prob_true).collect();
        Ok(line("CalibrationDisplay", texts, &points, Some((0.0, 1.0)), csv))
    }
}

#[cfg(test)]
mod tests {
    use polars::prelude::NamedFrom;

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
        let auc = |pos_label: &str| quiet(RocCurveDisplay::try_from_estimator(&ridge, &ds, "y", pos_label).unwrap()).chart.texts.subtitle.clone();
        // Rows 3 and 4 swap: 8 of 9 pairs ranked right, for either class.
        assert_eq!(auc(""), "AUC = 0.89");
        assert_eq!(auc("a"), auc("b"));
        PrecisionRecallDisplay::try_from_estimator(&ridge, &ds, "y", "").unwrap().svg();
        let calibration = CalibrationDisplay::try_from_estimator(&ridge, &ds, "y", 5, "uniform", "");
        assert!(matches!(calibration, Err(PlotError::Model(ModelError::NoProbabilities { .. }))));
    }

    #[test]
    fn the_confusion_matrix_holds_the_counts_and_normalized_rows_sum_to_one() {
        let y_true = Series::new("y".into(), ["a", "a", "a", "b", "b"]);
        let y_pred = Series::new("p".into(), ["a", "b", "a", "b", "b"]);
        let grid = |normalize: &str| match &quiet(ConfusionMatrixDisplay::from_predictions(&y_true, &y_pred, normalize)).chart.body {
            Body::Matrix { result: PlotResult::Matrix { grid, .. }, .. } => grid.clone(),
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
        assert!(line.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1), "{line:?}");
        let auc: f64 = roc_auc_score(&y, &score);
        assert_eq!(figure.chart.texts.subtitle, format!("AUC = {}", crate::plot::svg::format_value(auc)));
    }

    #[test]
    fn the_precision_recall_curve_walks_recall_from_zero_to_one() {
        let y = Series::new("y".into(), [0, 0, 1, 1, 0, 1]);
        let score = Series::new("s".into(), [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]);
        let line: Vec<(f64, f64)> = points(&quiet(PrecisionRecallDisplay::from_predictions(&y, &score, "")));
        assert_eq!((line[0].0, line.last().unwrap().0), (0.0, 1.0));
        assert!(line.windows(2).all(|w| w[0].0 <= w[1].0), "{line:?}");
        assert!(line.iter().all(|&(_, p)| (0.0..=1.0).contains(&p)));
    }
}
