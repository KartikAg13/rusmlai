//! `scatter`, `line` and `regplot`: one numeric column against another.

use std::ffi::OsStr;

use polars::prelude::{DataFrame, DataType, Expr, SortMultipleOptions};

use crate::utils::col;
use crate::{
    dataset::Dataset,
    display::{Figure, escape},
    error::OrFatal,
    plot::{
        SAMPLE, VALUE,
        chart::{Body, Chart, Regions, Texts, Under},
        check_columns,
        error::PlotError,
        f64s, labels, optional, own, rows, sample, sample_subtitle, slots,
        style::{Style, Theme},
        svg::{self, Layout, XScale, YScale, extent, finish, hlines, layout, ordered, range},
        thin, unique,
    },
};

const MAX_LINE_POINTS: usize = 2000;

impl Dataset {
    /// One dot per row: `y` against `x`, colored by `hue`. (seaborn: `scatterplot`)
    ///
    /// It draws 2,500 sampled rows by default, from up to 50,000 kept (one random row from each
    /// run of rows). The seed is fixed, so the same data draws the same picture. Rows with a
    /// null in any of the columns are left out. Raw rows aren't cached.
    ///
    /// Options: `.title`, `.subtitle`, `.xlabel`, `.ylabel`, `.theme`, `.size`, `.palette`,
    /// `.colors`, `.color`, `.color_map`, `.hue_order`, `.xlim`, `.ylim`, `.sample`, `.hline`,
    /// `.vline` and `.legend`.
    ///
    /// # Panics
    ///
    /// If a column doesn't exist, `x` or `y` isn't numeric, or no row has values.
    /// [`Dataset::try_scatter`] returns these as errors.
    ///
    /// # Examples
    ///
    /// CGPA against age:
    /// ```
    /// use rusmlai::prelude::*;
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.scatter("age", "cgpa", ""); // saves metadata/plots/Scatter age vs cgpa.png
    /// ```
    ///
    /// Colored by `passed`, with 8 sampled dots and most options:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds
    ///     .scatter("age", "cgpa", "passed")
    ///     .sample(8)
    ///     .title("Age and CGPA")
    ///     .subtitle("8 of 10 students")
    ///     .xlabel("age (years)")
    ///     .ylabel("CGPA")
    ///     .theme("light")
    ///     .size(700.0, 450.0)
    ///     .palette("bright")
    ///     .color_map(&[("false", "tomato")])
    ///     .hue_order(&["true", "false"])
    ///     .xlim(18.0, 25.0)
    ///     .ylim(4.0, 10.0)
    ///     .hline(6.0, "pass mark")
    ///     .vline(21.0, "")
    ///     .legend("bottom")
    ///     .svg(); // the SVG text, and no auto-save
    /// assert!(svg.contains("Age and CGPA"));
    /// assert!(svg.contains("#FF6347")); // tomato
    /// ```
    ///
    /// Edge case: one row has no age and another no CGPA, so 10 of the 12 rows get a dot:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.scatter("age", "cgpa", "").svg();
    /// assert_eq!(svg.matches("<circle").count(), 10);
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// import seaborn as sns
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// sns.scatterplot(data=ds, x="age", y="cgpa")
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn scatter(&self, x: &str, y: &str, hue: &str) -> Figure {
        self.try_scatter(x, y, hue).or_fatal()
    }

    /// [`Dataset::scatter`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - `PlotError::Dataset` when a column doesn't exist, or `x` or `y` isn't numeric.
    /// - `PlotError::EmptyResult` when no row has values.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// # use rusmlai::plot::error::PlotError;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.try_scatter("id", "cgpa", "batch")?.svg();
    /// assert!(svg.contains("Scatter: id vs cgpa"));
    /// # Ok::<(), PlotError>(())
    /// ```
    ///
    /// A column that doesn't exist:
    /// ```
    /// # use rusmlai::prelude::*;
    /// use rusmlai::{dataset::error::DatasetError, plot::error::PlotError};
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let result = ds.try_scatter("age", "gpa", "");
    /// assert!(matches!(
    ///     result,
    ///     Err(PlotError::Dataset(DatasetError::ColumnNotFound { .. }))
    /// ));
    /// ```
    pub fn try_scatter(&self, x: &str, y: &str, hue: &str) -> Result<Figure, PlotError> {
        try_sampled(self, "scatter", x, y, hue)
    }

    /// A scatter plus a least-squares line. (seaborn: `regplot`)
    ///
    /// The line is fitted on all rows with both values, not only the sampled ones. With a `hue`,
    /// the dots get the group colors and the one line still fits every row. The dots are
    /// sampled like [`Dataset::scatter`].
    ///
    /// Options: the ones of [`Dataset::scatter`].
    ///
    /// # Panics
    ///
    /// If a column doesn't exist, `x` or `y` isn't numeric, or no row has values.
    /// [`Dataset::try_regplot`] returns these as errors.
    ///
    /// # Examples
    ///
    /// CGPA against age, with the fitted line:
    /// ```
    /// use rusmlai::prelude::*;
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.regplot("age", "cgpa", ""); // saves metadata/plots/Regplot age vs cgpa.png
    /// ```
    ///
    /// With most options:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds
    ///     .regplot("age", "cgpa", "batch")
    ///     .sample(10)
    ///     .title("Does age predict CGPA?")
    ///     .subtitle("least squares on all rows")
    ///     .xlabel("age")
    ///     .ylabel("CGPA")
    ///     .theme("light")
    ///     .size(700.0, 450.0)
    ///     .colors(&["#1F77B4", "tab:orange", "C2"])
    ///     .hue_order(&["B13", "B14", "B15"])
    ///     .xlim(18.0, 25.0)
    ///     .ylim(4.0, 10.0)
    ///     .hline(6.0, "pass mark")
    ///     .vline(21.0, "")
    ///     .legend("right")
    ///     .svg(); // the SVG text, and no auto-save
    /// assert!(svg.contains("Does age predict CGPA?"));
    /// assert!(svg.contains("#FF7F0E")); // tab:orange
    /// ```
    ///
    /// Edge case: a column against itself fits the line y = x:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.regplot("age", "age", "").svg();
    /// assert!(svg.contains("Regplot: age vs age"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// import seaborn as sns
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// sns.regplot(data=ds, x="age", y="cgpa")
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn regplot(&self, x: &str, y: &str, hue: &str) -> Figure {
        self.try_regplot(x, y, hue).or_fatal()
    }

    /// [`Dataset::regplot`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - `PlotError::Dataset` when a column doesn't exist, or `x` or `y` isn't numeric.
    /// - `PlotError::EmptyResult` when no row has values.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// # use rusmlai::plot::error::PlotError;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.try_regplot("id", "age", "")?.svg();
    /// assert!(svg.contains("Regplot: id vs age"));
    /// # Ok::<(), PlotError>(())
    /// ```
    ///
    /// A text column:
    /// ```
    /// # use rusmlai::prelude::*;
    /// use rusmlai::{dataset::error::DatasetError, plot::error::PlotError};
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let result = ds.try_regplot("batch", "cgpa", "");
    /// assert!(matches!(
    ///     result,
    ///     Err(PlotError::Dataset(DatasetError::ColumnNotNumeric { .. }))
    /// ));
    /// ```
    pub fn try_regplot(&self, x: &str, y: &str, hue: &str) -> Result<Figure, PlotError> {
        try_sampled(self, "regplot", x, y, hue)
    }

    /// The mean of `y` at each `x`, as a line sorted by `x`, one line per `hue` group.
    /// (seaborn: `lineplot`)
    ///
    /// Past 2,000 points a line keeps the lowest and highest `y` of each run of points, so
    /// spikes stay visible. Nothing is sampled, so `.sample` doesn't apply.
    ///
    /// Options: `.title`, `.subtitle`, `.xlabel`, `.ylabel`, `.theme`, `.size`, `.palette`,
    /// `.colors`, `.color`, `.color_map`, `.hue_order`, `.xlim`, `.ylim`, `.hline`, `.vline`
    /// and `.legend`.
    ///
    /// # Panics
    ///
    /// If a column doesn't exist, `x` or `y` isn't numeric, or no row has values.
    /// [`Dataset::try_plot`] returns these as errors.
    ///
    /// # Examples
    ///
    /// The mean CGPA at each age:
    /// ```
    /// use rusmlai::prelude::*;
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// ds.plot("age", "cgpa", ""); // saves metadata/plots/Line mean cgpa vs age.png
    /// ```
    ///
    /// One line for passed and one for failed, with most options:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds
    ///     .plot("age", "cgpa", "passed")
    ///     .title("CGPA by age")
    ///     .subtitle("mean at each age")
    ///     .xlabel("age")
    ///     .ylabel("mean CGPA")
    ///     .theme("light")
    ///     .size(700.0, 450.0)
    ///     .colors(&["seagreen", "tomato"])
    ///     .hue_order(&["true", "false"])
    ///     .xlim(18.0, 25.0)
    ///     .ylim(4.0, 10.0)
    ///     .hline(6.0, "pass mark")
    ///     .vline(21.0, "")
    ///     .legend("bottom")
    ///     .svg(); // the SVG text, and no auto-save
    /// assert!(svg.contains("CGPA by age"));
    /// assert!(svg.contains("#FF6347")); // tomato
    /// ```
    ///
    /// Edge case: three students are 19, so the line passes through their mean, 8.1:
    /// ```
    /// # use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.plot("age", "cgpa", "").svg();
    /// assert!(svg.contains("age = 19\ncgpa = 8.10"));
    /// ```
    ///
    /// Python:
    ///
    /// ```python
    /// import matplotlib.pyplot as plt
    /// import pandas as pd
    /// import seaborn as sns
    /// ds = pd.read_csv("tests/fixtures/data/students.csv")
    /// sns.lineplot(data=ds, x="age", y="cgpa", errorbar=None)  # the mean cgpa at each age
    /// plt.show()
    /// ```
    #[track_caller]
    pub fn plot(&self, x: &str, y: &str, hue: &str) -> Figure {
        self.try_plot(x, y, hue).or_fatal()
    }

    /// [`Dataset::plot`] that returns an error instead of panicking.
    ///
    /// # Errors
    ///
    /// - `PlotError::Dataset` when a column doesn't exist, or `x` or `y` isn't numeric.
    /// - `PlotError::EmptyResult` when no row has values.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rusmlai::prelude::*;
    /// # use rusmlai::plot::error::PlotError;
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let svg = ds.try_plot("id", "cgpa", "")?.svg();
    /// assert!(svg.contains("Line: mean cgpa vs id"));
    /// # Ok::<(), PlotError>(())
    /// ```
    ///
    /// A text column:
    /// ```
    /// # use rusmlai::prelude::*;
    /// use rusmlai::{dataset::error::DatasetError, plot::error::PlotError};
    ///
    /// let ds = read_csv("tests/fixtures/data/students.csv");
    /// let result = ds.try_plot("age", "name", "");
    /// assert!(matches!(
    ///     result,
    ///     Err(PlotError::Dataset(DatasetError::ColumnNotNumeric { .. }))
    /// ));
    /// ```
    pub fn try_plot(&self, x: &str, y: &str, hue: &str) -> Result<Figure, PlotError> {
        self.try_numeric_stats(x)?;
        self.try_numeric_stats(y)?;
        let hue: Option<String> = optional(hue);
        check_columns(self, Some(x), hue.as_deref())?;
        let keys: Vec<Expr> = unique([Some(x), hue.as_deref()].into_iter().flatten())
            .into_iter()
            .map(col)
            .collect();
        let columns: Vec<&str> = [Some(x), Some(y), hue.as_deref()]
            .into_iter()
            .flatten()
            .collect();
        let value: String = own(self, VALUE);
        let grouped: DataFrame = rows(self, &columns)
            .group_by(keys)
            .agg([col(y).cast(DataType::Float64).mean().alias(value.as_str())])
            .sort_by_exprs([col(x)], SortMultipleOptions::default())
            .collect()?;
        let hue_labels: Vec<String> = match &hue {
            Some(hue) => labels(self, &grouped, hue)?,
            None => Vec::new(),
        };
        let mut lines: Vec<Vec<(f64, f64)>> = vec![Vec::new(); hue_labels.len().max(1)];
        let rows = slots(&grouped, hue.as_deref(), &hue_labels)?
            .into_iter()
            .zip(f64s(&grouped, x)?.into_iter().zip(f64s(&grouped, &value)?));
        for (j, point) in rows {
            if let Some(j) = j {
                lines[j].push(point);
            }
        }
        line_figure(
            x,
            y,
            hue,
            hue_labels,
            &lines,
            self.metadata.filepath.as_deref(),
        )
    }
}

/// The line chart of `lines`, each one sorted by x: one line per name in `hue_labels`, or one
/// line and no names. It is what [`Dataset::try_plot`] draws after its query; the journal
/// draws its loss curves with it, which need no query. `csv` is where the chart auto-saves.
pub(crate) fn line_figure(
    x: &str,
    y: &str,
    hue: Option<String>,
    hue_labels: Vec<String>,
    lines: &[Vec<(f64, f64)>],
    csv: Option<&OsStr>,
) -> Result<Figure, PlotError> {
    let mut points: Vec<(f64, f64, usize)> = Vec::new();
    for (j, line) in lines.iter().enumerate() {
        points.extend(thin_line(line).into_iter().map(|(px, py)| (px, py, j)));
    }
    if points.is_empty() {
        return Err(PlotError::EmptyResult(format!("{x}, {y}")));
    }
    let texts: Texts = Texts {
        title: format!("Line: mean {y} vs {x}"),
        subtitle: "each point is the mean of y at that x".to_string(),
        ..xy_texts(x, y, hue)
    };
    let body: Body = Body::Xy {
        hue_labels,
        points,
        rows: 0,
        fit: None,
        under: Under::Nothing,
    };
    let chart: Chart = Chart {
        name: "plot",
        texts,
        body,
    };
    Ok(Figure::new(chart, csv))
}

/// About `MAX_LINE_POINTS` (two more at most, the line's ends): past that, the lowest and highest y of each run of k points, in x
/// order, so spikes survive. At the default size the 1,000 runs outnumber the plot's pixel
/// columns, so this draws the same picture as every point (the M4 idea); LTTB keeps one point
/// per run and can drop a peak.
pub(crate) fn thin_line(line: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if line.len() <= MAX_LINE_POINTS {
        return line.to_vec();
    }
    let k: usize = line.len().div_ceil(MAX_LINE_POINTS / 2);
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for run in line.chunks(k) {
        // The two kept in the line's own order: by x alone, two points of one x (a
        // precision-recall step) could swap and draw the step backwards.
        let at = |by: fn(f64, f64) -> bool| {
            (0..run.len())
                .reduce(|best, i| if by(run[i].1, run[best].1) { i } else { best })
                .unwrap()
        };
        let (low, high): (usize, usize) = (at(|a, b| a < b), at(|a, b| a > b));
        kept.push(run[low.min(high)]);
        if low != high {
            kept.push(run[low.max(high)]);
        }
    }
    // The line's own ends too: a flat run keeps one point, and the line stopped before its last
    // x (a zoom into the last segment drew nothing).
    if let (Some(first), Some(last)) = (line.first(), line.last()) {
        if kept.first() != Some(first) {
            kept.insert(0, *first);
        }
        if kept.last() != Some(last) {
            kept.push(*last);
        }
    }
    kept
}

/// The path data of a line through `ends`, each segment cut to `window` (x0, x1, y0, y1) as
/// matplotlib clips: clamping its ends to `.xlim` / `.ylim` changed the slope, and a curve past
/// `.ylim` ran flat along the edge. `px` maps a point to the page.
pub(crate) fn clipped_path(
    ends: &[(f64, f64)],
    window: (f64, f64, f64, f64),
    px: impl Fn((f64, f64)) -> (f64, f64),
) -> String {
    let mut d: String = String::new();
    let mut at: Option<(f64, f64)> = None;
    for pair in ends.windows(2) {
        let Some((from, to)) = clip(pair[0], pair[1], window) else {
            continue;
        };
        if at != Some(from) {
            let (x, y): (f64, f64) = px(from);
            d += &format!("M {x:.2} {y:.2} ");
        }
        let (x, y): (f64, f64) = px(to);
        d += &format!("L {x:.2} {y:.2} ");
        at = Some(to);
    }
    d
}

/// The part of the segment a → b inside [x0, x1] × [y0, y1] (Liang–Barsky), or `None`.
fn clip(
    a: (f64, f64),
    b: (f64, f64),
    (x0, x1, y0, y1): (f64, f64, f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
    // A NaN end passed every test below (1.0.min(NaN) is 1.0) and wrote "MNaN" into the path.
    if ![a.0, a.1, b.0, b.1].iter().all(|v| v.is_finite()) {
        return None;
    }
    let (dx, dy): (f64, f64) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1): (f64, f64) = (0.0, 1.0);
    for (p, q) in [
        (-dx, a.0 - x0),
        (dx, x1 - a.0),
        (-dy, a.1 - y0),
        (dy, y1 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    let at = |t: f64| {
        if t == 0.0 {
            a
        } else if t == 1.0 {
            b
        } else {
            (a.0 + t * dx, a.1 + t * dy)
        }
    };
    (t0 <= t1).then(|| (at(t0), at(t1)))
}

/// `scatter` or `regplot`: sampled rows, plus the fit line for `regplot`.
fn try_sampled(
    dataset: &Dataset,
    name: &'static str,
    x: &str,
    y: &str,
    hue: &str,
) -> Result<Figure, PlotError> {
    dataset.try_numeric_stats(x)?;
    dataset.try_numeric_stats(y)?;
    let hue: Option<String> = optional(hue);
    check_columns(dataset, Some(x), hue.as_deref())?;
    let columns: Vec<&str> = [Some(x), Some(y), hue.as_deref()]
        .into_iter()
        .flatten()
        .collect();
    let (picked, rows): (DataFrame, usize) = sample(dataset, &columns)?;
    let hue_labels: Vec<String> = match &hue {
        Some(hue) => labels(dataset, &picked, hue)?,
        None => Vec::new(),
    };
    let xys = f64s(&picked, x)?.into_iter().zip(f64s(&picked, y)?);
    let points: Vec<(f64, f64, usize)> = slots(&picked, hue.as_deref(), &hue_labels)?
        .into_iter()
        .zip(xys)
        .filter_map(|(j, (px, py))| Some((px, py, j?)))
        .collect();
    if points.is_empty() {
        return Err(PlotError::EmptyResult(format!("{x}, {y}")));
    }
    let (fit, kind): (Option<(f64, f64, f64)>, &str) = if name == "regplot" {
        (least_squares(dataset, x, y, &columns)?, "Regplot")
    } else {
        (None, "Scatter")
    };
    let texts: Texts = Texts {
        title: format!("{kind}: {x} vs {y}"),
        ..xy_texts(x, y, hue)
    };
    let body: Body = Body::Xy {
        hue_labels,
        points,
        rows,
        fit,
        under: Under::Nothing,
    };
    Ok(dataset.figure(name, texts, body))
}

fn xy_texts(x: &str, y: &str, hue: Option<String>) -> Texts {
    Texts {
        x: x.to_string(),
        y: y.to_string(),
        value: y.to_string(),
        hue: hue.unwrap_or_default(),
        ..Texts::default()
    }
}

/// Intercept and slope of y = a + b·x over all rows with a value in every one of `columns`
/// (x, y and the hue: the rows the points come from).
fn least_squares(
    dataset: &Dataset,
    x: &str,
    y: &str,
    columns: &[&str],
) -> Result<Option<(f64, f64, f64)>, PlotError> {
    // Cast inside each expression: a select of col(x) and col(y) fails with x = y (same name).
    let (fx, fy): (Expr, Expr) = (
        col(x).cast(DataType::Float64),
        col(y).cast(DataType::Float64),
    );
    // Each deviation over the largest one, so the products stay in [-1, 1] at any scale (x of
    // 1e155 squared overflowed, 1e-170 squared was 0); the slope takes the scales back.
    // From the minimum first, as `heat::pearson` does: the mean of 1e16 and 1e16 + 2 is off by
    // one, the mean of their distances from the smaller is not. Halved, which is exact.
    // Halved only past 1e300, where x − min may overflow: half of 5e-324 rounds to 0.
    // In Rust over the two columns (`heat::near_of`, `unit_of`): the expressions read min and
    // max inside every branch, which Polars computes again for each (507 ms on S6E1).
    let picked: DataFrame = rows(dataset, columns)
        .select([fx.alias("x"), fy.alias("y")])
        .collect()?;
    let (xs, ys): (Vec<f64>, Vec<f64>) = (f64s(&picked, "x")?, f64s(&picked, "y")?);
    let (x0, y0): (f64, f64) = (
        crate::metadata::dataset::stats::extent(&xs).0,
        crate::metadata::dataset::stats::extent(&ys).0,
    );
    let ((hx, nx, mx), (hy, ny, my)) = (
        crate::plot::heat::near_of(&xs),
        crate::plot::heat::near_of(&ys),
    );
    let rx: f64 = crate::metadata::dataset::stats::extent(&nx).1; // 0 for one x value, which rounding must not turn into a slope
    let (mut ux, mut uy): (Vec<f64>, Vec<f64>) = (
        nx.iter().map(|v| v - mx).collect(),
        ny.iter().map(|v| v - my).collect(),
    );
    let (sx, sy): (f64, f64) = (
        crate::plot::heat::unit_of(&mut ux),
        crate::plot::heat::unit_of(&mut uy),
    );
    let (sxy, sxx): (f64, f64) = (
        crate::plot::heat::dot(&ux, &uy),
        crate::plot::heat::dot(&ux, &ux),
    );
    if !(rx > 0.0 && sx > 0.0 && sxx > 0.0) {
        return Ok(None); // one x value: no line
    }
    // A constant y (sy = 0, its scaled sums NaN) is the flat line through it. The halves (h)
    // come back out of the slope and the means.
    let slope: f64 = if sy > 0.0 {
        sxy / sxx * (sy / sx) * (hx / hy)
    } else {
        0.0
    };
    // Through the means, from the smallest x: x̄ − x0 and ȳ − y0.
    let at_x0: f64 = y0 + (my / hy - slope * (mx / hx));
    Ok((slope.is_finite() && at_x0.is_finite()).then_some((x0, at_x0, slope)))
}

/// Points (scatter, regplot) or lines with markers (line), plus the fit line for regplot.
/// `rows > 0` marks sampled points: `.sample(n)` draws n of them.
/// Whether chart `name` draws lines (`plot` and the curves of `plot::model`), not dots.
pub(crate) fn is_line(name: &str) -> bool {
    matches!(
        name,
        "plot"
            | "RocCurveDisplay"
            | "PrecisionRecallDisplay"
            | "CalibrationDisplay"
            | "LearningCurveDisplay"
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_xy(
    name: &str,
    texts: &Texts,
    hue_labels: &[String],
    points: &[(f64, f64, usize)],
    rows: usize,
    fit: Option<(f64, f64, f64)>,
    under: &Under,
    style: &Style,
) -> String {
    let theme: Theme = style.theme();
    let grouped: bool = !hue_labels.is_empty();
    let cols: Vec<usize> = if grouped {
        ordered(hue_labels, style.hue_order.as_deref())
    } else {
        vec![0]
    };
    // The groups `.hue_order` leaves out are not drawn, so they take no place in the sample.
    let hidden = |p: &(f64, f64, usize)| grouped && !cols.contains(&p.2);
    let mut rows: usize = rows;
    let points: Vec<(f64, f64, usize)> = if rows > 0 {
        let visible: Vec<(f64, f64, usize)> =
            points.iter().filter(|p| !hidden(p)).copied().collect();
        rows -= points.len() - visible.len(); // a hidden group is no part of "sampled from"
        thin(&visible, style.sample.unwrap_or(SAMPLE))
    } else {
        points.to_vec()
    };
    // A NaN point (a ROC curve with no positive row) is not drawn, as matplotlib skips it: in
    // the SVG it would be cy="NaN", which no renderer reads.
    let points: Vec<(f64, f64, usize)> = points
        .into_iter()
        .filter(|p| p.0.is_finite() && p.1.is_finite())
        .collect();
    let mut color_of: Vec<Option<String>> = vec![None; hue_labels.len().max(1)];
    for (s, &j) in cols.iter().enumerate() {
        color_of[j] = Some(if grouped {
            style.group_color(s, &hue_labels[j])
        } else {
            style.single_color(&texts.y)
        });
    }
    let shown = || points.iter().filter(|p| color_of[p.2].is_some());
    // scikit-learn draws the perfectly calibrated line from (0, 0) to (1, 1), so its axes
    // always hold it (a slice of negative rows only had none in view).
    let unit: &[f64] = if name == "CalibrationDisplay" {
        &[0.0, 1.0]
    } else {
        &[]
    };
    let regions: Option<&Regions> = if let Under::Regions(regions) = under {
        Some(regions)
    } else {
        None
    };
    let (x_lo, x_hi): (f64, f64) = style.xlim.or(regions.map(|r| r.x)).unwrap_or_else(|| {
        extent(
            shown()
                .map(|p| p.0)
                .chain(style.vlines.iter().map(|line| line.0))
                .chain(unit.iter().copied()),
        )
    });
    let subtitle: String = sample_subtitle(style, &texts.subtitle, points.len(), rows);
    let subtitle: &str = &subtitle;
    let mut items: Vec<(String, String)> = if grouped {
        cols.iter()
            .filter_map(|&j| Some((hue_labels[j].clone(), color_of[j].clone()?)))
            .collect()
    } else {
        Vec::new()
    };
    if grouped && fit.is_some() {
        items.push(("fit".to_string(), theme.fit.to_string()));
    }
    let l: Layout = layout(style, subtitle, 1, 0.0, &items);
    // Lines use the data range like seaborn; points keep the old axis from 0.
    let bands: &[(f64, f64, f64, usize)] = if let Under::Bands(bands) = under {
        bands
    } else {
        &[]
    };
    let bands = || {
        bands
            .iter()
            .filter(|b| color_of[b.3].is_some() && b.1.is_finite() && b.2.is_finite())
    };
    let (y_lo, y_hi): (f64, f64) = match (name, style.ylim.or(regions.map(|r| r.y))) {
        (_, Some(limits)) => limits,
        (name, None) if is_line(name) => extent(
            shown()
                .map(|p| p.1)
                .chain(bands().flat_map(|b| [b.1, b.2]))
                .chain(style.hlines.iter().map(|line| line.0))
                .chain(unit.iter().copied()),
        ),
        _ => range(style, shown().map(|p| p.1)),
    };
    let scale: YScale = YScale::new(y_lo, y_hi, l.top, l.plot_h);
    let xscale: XScale = XScale::new(x_lo, x_hi, l.left, l.plot_w);
    let window: (f64, f64, f64, f64) = (x_lo, x_hi, y_lo, y_hi);

    let mut out: String = svg::card(&theme, &texts.title(style), subtitle, l.width, l.height);
    if let Some(regions) = regions {
        let named = |k: usize| {
            color_of[k]
                .as_deref()
                .map(|color| (color, format!("{} = {}", texts.hue, hue_labels[k])))
        };
        draw_regions(&mut out, regions, window, (&xscale, &scale), named);
    }
    scale.draw(&mut out, &theme, l.left, l.width - l.right);
    xscale.draw(&mut out, &theme, scale.bottom() + 22.0);
    // The band of each line: its upper edge forward, its lower edge back, inside the plot.
    for (j, color) in color_of.iter().enumerate() {
        let Some(color) = color else { continue };
        let band: Vec<(f64, f64, f64)> = (bands()
            .filter(|b| b.3 == j && (x_lo..=x_hi).contains(&b.0)))
        .map(|b| (b.0, b.1.clamp(y_lo, y_hi), b.2.clamp(y_lo, y_hi)))
        .collect();
        if band.len() > 1 {
            let edge = band
                .iter()
                .map(|b| (b.0, b.2))
                .chain(band.iter().rev().map(|b| (b.0, b.1)));
            let points: Vec<String> = edge
                .map(|(x, y)| format!("{:.2},{:.2}", xscale.x(x), scale.y(y)))
                .collect();
            out.push_str(&format!(
                r##"<polygon points="{}" fill="{color}" fill-opacity="0.2"/>"##,
                points.join(" ")
            ));
        }
    }
    if is_line(name) {
        for (j, color) in color_of.iter().enumerate() {
            let Some(color) = color else { continue };
            let ends: Vec<(f64, f64)> = points
                .iter()
                .filter(|p| p.2 == j)
                .map(|p| (p.0, p.1))
                .collect();
            let d: String = clipped_path(&ends, window, |(x, y)| (xscale.x(x), scale.y(y)));
            out.push_str(&format!(
                r##"<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>"##
            ));
        }
    }
    // A line chart draws the line only, like seaborn's lineplot; each point stays as an
    // invisible hover target (a painted fill of opacity 0 still takes the pointer) that shows
    // while the pointer is on it.
    let (radius, opacity): (&str, &str) = if is_line(name) {
        out.push_str("<style>.pt:hover{fill-opacity:1}</style>");
        ("5", "0\" class=\"pt")
    } else {
        ("3.5", "0.6")
    };
    // A dot on a region of its own color shows by its edge.
    let edge: String = match regions {
        Some(_) => format!(r##" stroke="{}" stroke-width="1""##, theme.background),
        None => String::new(),
    };
    // A line of one point draws nothing: its point shows instead (one calibration bin).
    let mut per_group: Vec<usize> = vec![0; color_of.len()];
    points.iter().for_each(|p| per_group[p.2] += 1);
    for &(px, py, j) in &points {
        let Some(color) = &color_of[j] else { continue };
        let opacity: &str = match is_line(name) && per_group[j] == 1 {
            true => "1",
            false if regions.is_some() => "0.95",
            false => opacity,
        };
        // A point outside `.xlim` / `.ylim` is not drawn, as in matplotlib (not stuck to the edge).
        if !(x_lo..=x_hi).contains(&px) || !(y_lo..=y_hi).contains(&py) {
            continue;
        }
        let mut hover: String = format!(
            "{} = {}\n{} = {}",
            texts.x,
            svg::format_value(px),
            texts.y,
            svg::format_value(py)
        );
        if grouped {
            hover += &format!("\n{} = {}", texts.hue, hue_labels[j]);
        }
        out.push_str(&format!(
            r##"<circle cx="{:.2}" cy="{:.2}" r="{radius}" fill="{color}" fill-opacity="{opacity}"{edge}><title>{}</title></circle>"##,
            xscale.x(px),
            scale.y(py),
            escape(&hover)
        ));
    }
    // The part of the line inside the plot, as `qqplot` draws its line: clamping each end to
    // `.ylim` would bend its slope. No line when none of it is inside.
    let visible = |(x0, c, b): (f64, f64, f64)| -> Option<(f64, f64)> {
        let (from, to): (f64, f64) = match b {
            0.0 => ((y_lo..=y_hi).contains(&c)).then_some((x_lo, x_hi))?,
            _ => {
                let (p, q): (f64, f64) = (x0 + (y_lo - c) / b, x0 + (y_hi - c) / b);
                (x_lo.max(p.min(q)), x_hi.min(p.max(q)))
            }
        };
        (from <= to).then_some((from, to))
    };
    if let Some(((x0, c, b), (from, to))) = fit.and_then(|line| Some((line, visible(line)?))) {
        out.push_str(&format!(
            r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="2.5"><title>{} = {} + {} × {}</title></line>"##,
            xscale.x(from),
            scale.y(c + b * (from - x0)),
            xscale.x(to),
            scale.y(c + b * (to - x0)),
            theme.fit,
            escape(&texts.y),
            svg::format_value(c - b * x0),
            svg::format_value(b),
            escape(&texts.x)
        ));
    }
    hlines(&mut out, &theme, style, &scale, &l);
    for (v, label) in style.vlines.iter().filter(|(v, _)| xscale.holds(*v)) {
        let x: f64 = xscale.x(*v);
        svg::ref_line(&mut out, &theme, false, x, l.top, scale.bottom(), label, *v);
    }
    finish(&mut out, &theme, style, texts.names(style), &items, &l);
    out
}

/// The regions of `DecisionBoundaryDisplay` under the axes: a rectangle per run of grid points
/// with one class and one strength in a row, not 10,000 squares. `named` gives a class its color
/// and hover text (`None`: hidden by `.hue_order`).
fn draw_regions<'a>(
    out: &mut String,
    regions: &Regions,
    (x_lo, x_hi, y_lo, y_hi): (f64, f64, f64, f64),
    (xscale, scale): (&XScale, &YScale),
    named: impl Fn(usize) -> Option<(&'a str, String)>,
) {
    const LEVELS: f64 = 12.0;
    let n: usize = regions.size;
    // Point i stands for the span halfway to its neighbours, cut to the plot.
    let span = |i: usize, (lo, hi): (f64, f64), (from, to): (f64, f64)| {
        let at = |i: f64| lo + (hi - lo) * (i / (n - 1) as f64).clamp(0.0, 1.0);
        (
            at(i as f64 - 0.5).clamp(from, to),
            at(i as f64 + 0.5).clamp(from, to),
        )
    };
    let level = |sure: f64| (sure.clamp(0.0, 1.0) * LEVELS).round();
    // Whole pixels of the PNG (drawn at 2×): neighbours meet, where rounded sizes left a seam.
    let snap = |v: f64| (v * 2.0).round() / 2.0;
    for (r, row) in regions.cells.chunks(n).enumerate() {
        let (low, high): (f64, f64) = span(r, regions.y, (y_lo, y_hi));
        let mut start: usize = 0;
        while start < n {
            let (class, sure): (usize, f64) = (row[start].0, level(row[start].1));
            let len: usize = row[start..]
                .iter()
                .take_while(|c| c.0 == class && level(c.1) == sure)
                .count();
            let (left, right): (f64, f64) = (
                span(start, regions.x, (x_lo, x_hi)).0,
                span(start + len - 1, regions.x, (x_lo, x_hi)).1,
            );
            start += len;
            let Some((color, hover)) = named(class).filter(|_| right > left && high > low) else {
                continue;
            };
            let (x, y): (f64, f64) = (snap(xscale.x(left)), snap(scale.y(high)));
            out.push_str(&format!(
                r##"<rect x="{x}" y="{y}" width="{}" height="{}" fill="{color}" fill-opacity="{:.2}" shape-rendering="crispEdges"><title>{}</title></rect>"##,
                snap(xscale.x(right)) - x,
                snap(scale.y(low)) - y,
                0.08 + 0.42 * sure / LEVELS,
                escape(&hover)
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_keeps_spikes() {
        let mut line: Vec<(f64, f64)> = (0..10_000).map(|i| (f64::from(i), 0.0)).collect();
        line[5_001].1 = 100.0;
        let kept: Vec<(f64, f64)> = thin_line(&line);
        assert!(kept.len() <= MAX_LINE_POINTS);
        assert!(kept.contains(&(5_001.0, 100.0)));
        assert!(kept.windows(2).all(|w| w[0].0 < w[1].0));
    }

    #[test]
    fn thin_keeps_the_order_of_points_with_one_x() {
        // Below the cap every point stays; above it the kept points are a subsequence.
        let step: Vec<(f64, f64)> = (0..1_001)
            .map(|i| (f64::from(i / 2), f64::from(1_001 - i)))
            .collect();
        assert_eq!(thin_line(&step), step);
        let long: Vec<(f64, f64)> = (0..10_000)
            .map(|i| (f64::from(i / 2), f64::from(10_000 - i)))
            .collect();
        let kept: Vec<(f64, f64)> = thin_line(&long);
        let mut rest = long.iter();
        assert!(kept.iter().all(|k| rest.any(|p| p == k)));
    }
}
