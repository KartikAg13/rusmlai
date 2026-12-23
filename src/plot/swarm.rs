//! [`Explanation::beeswarm`]: every SHAP value as a dot, a row per feature (shap's
//! `plots.beeswarm`, the summary plot).

use polars::prelude::Series;

use crate::{
    display::{Figure, escape},
    error::OrFatal,
    models::{ModelError, hist::feature, shap::Explanation},
    plot::{
        MAX_SAMPLE,
        chart::{Body, Chart, Texts},
        error::PlotError,
        sample_subtitle,
        style::{Style, Theme},
        svg::{self, SMALL, TEXT, XScale},
        thin,
    },
};

/// The rows drawn without `.sample`.
const ROWS: usize = 500;

/// The rows of dots without `.top`, shap's `max_display`.
const SHOWN: usize = 10;

/// shap's blue for a feature's low values and red for its high ones, on every theme.
const COLORS: [&str; 2] = ["#008BFB", "#FF0051"];

/// One feature of a beeswarm: its name, and for each row its SHAP value, its own value (NaN for
/// a missing one, or for text) and, for text, its value to show.
pub struct Swarm {
    name: String,
    shap: Vec<f64>,
    value: Vec<f64>,
    text: Option<Vec<String>>,
}

impl Explanation {
    /// Every SHAP value as a dot: a row per feature, the one with the largest mean |SHAP value|
    /// first, and the dot's color from the feature's low to its high values. A row of dots that
    /// goes from one color on the left to the other on the right is a feature that pushes the
    /// prediction one way. (shap: `shap.plots.beeswarm(explanation)`)
    ///
    /// It draws 500 rows (`.sample(n)` changes it) and 10 rows of dots, the last of them the
    /// sum of the features left (`.top(n)`, shap's `max_display`). Text, and a missing value,
    /// has no low or high: its dots are gray. For a model with an output per class, take one
    /// with [`output`](Self::output) first.
    ///
    /// ```
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "id", "cgpa"]).dropna(&[]);
    /// let mut model = RandomForestRegressor::new().n_estimators(10);
    /// model.fit(&ds, "cgpa");
    /// let svg = TreeExplainer::new(&model).shap_values(&ds).beeswarm().svg();
    /// assert!(svg.contains("SHAP value"));
    /// ```
    ///
    /// ```should_panic
    /// use rusmlai::prelude::*;
    /// let ds = read_csv("tests/fixtures/data/students.csv").select(&["age", "cgpa", "batch"]);
    /// let mut model = RandomForestClassifier::new().n_estimators(5);
    /// model.fit(&ds, "batch");
    /// TreeExplainer::new(&model).shap_values(&ds).beeswarm(); // panics: pick a class first
    /// ```
    #[track_caller]
    pub fn beeswarm(&self) -> Figure {
        self.try_beeswarm().or_fatal()
    }

    /// Same as [`Self::beeswarm`], but returns the error instead of panicking.
    pub fn try_beeswarm(&self) -> Result<Figure, PlotError> {
        let [values] = &self.values[..] else {
            return Err(PlotError::from(ModelError::InvalidSetting {
                setting: "output",
                value: format!("{} outputs", self.values.len()),
                expected: "one: .output(\"the class\") before .beeswarm()",
            }));
        };
        let rows: usize = self.data.height();
        let picks: Vec<usize> = thin(&(0..rows).collect::<Vec<usize>>(), MAX_SAMPLE);
        let mut swarms: Vec<(f64, Swarm)> = Vec::new();
        for name in self.data.columns() {
            let shap: Vec<f64> = values.to_list(&name);
            let size: f64 = shap.iter().map(|v| v.abs()).filter(|v| v.is_finite()).sum();
            let (value, text): (Vec<f64>, Option<Vec<String>>) = match feature(&self.data, &name) {
                Ok(numbers) => {
                    let numbers: Vec<f64> = numbers
                        .f64()?
                        .iter()
                        .map(|v| v.unwrap_or(f64::NAN))
                        .collect();
                    (picks.iter().map(|row| numbers[*row]).collect(), None)
                }
                Err(_) => {
                    let column: &Series = self.data.column(&name)?.as_materialized_series();
                    let texts: Series = crate::utils::series_as_text(column)?;
                    let texts = texts.str()?;
                    let shown = |row: &usize| texts.get(*row).unwrap_or("missing").to_string();
                    (
                        vec![f64::NAN; picks.len()],
                        Some(picks.iter().map(shown).collect()),
                    )
                }
            };
            let shap: Vec<f64> = picks.iter().map(|row| shap[*row]).collect();
            swarms.push((
                size,
                Swarm {
                    name,
                    shap,
                    value,
                    text,
                },
            ));
        }
        // The first of two equal features stays first.
        swarms.sort_by(|a, b| b.0.total_cmp(&a.0));
        let class: &str = &self.output_names[0];
        let texts: Texts = Texts {
            title: if class.is_empty() {
                "SHAP values".into()
            } else {
                format!("SHAP values of {class}")
            },
            subtitle: String::new(),
            x: "SHAP value (impact on model output)".into(),
            y: String::new(),
            value: "SHAP value".into(),
            hue: "Feature value".into(),
        };
        let body: Body = Body::Beeswarm {
            swarms: swarms.into_iter().map(|(_, swarm)| swarm).collect(),
            rows,
        };
        Ok(Figure::new(
            Chart {
                name: "beeswarm",
                texts,
                body,
            },
            self.data.metadata.filepath.as_deref(),
        ))
    }
}

/// Where each value lies between the feature's low and high end, 0 to 1 (`None`: missing). The
/// ends are shap's: the 5th and the 95th percentile, else the 1st and the 99th, else the least
/// and the greatest, so an outlier doesn't take the whole scale.
fn shares(values: &[f64]) -> Vec<Option<f64>> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| -> f64 {
        let place: f64 = share * (sorted.len() - 1) as f64;
        let (low, high): (f64, f64) = (
            sorted[place.floor() as usize],
            sorted[place.ceil() as usize],
        );
        low + (high - low) * place.fract()
    };
    let ends: Option<(f64, f64)> = match sorted.is_empty() {
        true => None,
        false => [0.05, 0.01, 0.0]
            .into_iter()
            .map(|p| (at(p), at(1.0 - p)))
            .find(|(low, high)| high > low),
    };
    let share = |v: &f64| match ends {
        _ if v.is_nan() => None,
        // `/ 2`: the span of ±1e308 overflows.
        Some((low, high)) => {
            Some(((v / 2.0 - low / 2.0) / (high / 2.0 - low / 2.0)).clamp(0.0, 1.0))
        }
        None => Some(0.5),
    };
    values.iter().map(share).collect()
}

/// How far each value's dot lies from the middle of its row, in -1 to 1: the values fall into
/// 100 bins, and the dots of a bin pile up on both sides in turn, as shap's do.
fn heaps(values: &[f64]) -> Vec<f64> {
    let (low, high): (f64, f64) = svg::extent(values.iter().copied());
    let bin =
        |v: f64| (100.0 * (v / 2.0 - low / 2.0) / (high / 2.0 - low / 2.0 + 1e-300)).round() as i64;
    let mut heights: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    let places: Vec<f64> = (values.iter())
        .map(|v| {
            let layer: &mut usize = heights.entry(bin(*v)).or_default();
            let side: f64 = if *layer % 2 == 1 { 1.0 } else { -1.0 };
            let place: f64 = layer.div_ceil(2) as f64 * side;
            *layer += 1;
            place
        })
        .collect();
    let most: f64 = places
        .iter()
        .fold(0.0, |most: f64, place| most.max(place.abs()));
    places.iter().map(|place| place / (most + 1.0)).collect()
}

pub(crate) fn render(texts: &Texts, swarms: &[Swarm], rows: usize, style: &Style) -> String {
    let theme: Theme = style.theme();
    let kept: usize = swarms.first().map_or(0, |swarm| swarm.shap.len());
    let picks: Vec<usize> = thin(
        &(0..kept).collect::<Vec<usize>>(),
        style.sample.unwrap_or(ROWS),
    );
    let subtitle: String = sample_subtitle(style, &texts.subtitle, picks.len(), rows);
    let shown: usize = style.top.unwrap_or(SHOWN).min(swarms.len());
    let whole: usize = if shown < swarms.len() {
        shown - 1
    } else {
        shown
    };
    let mut names: Vec<String> = swarms[..whole]
        .iter()
        .map(|swarm| swarm.name.clone())
        .collect();
    if whole < shown {
        names.push(format!("Sum of {} other features", swarms.len() - whole));
    }
    let of_row = |r: usize| -> Vec<f64> {
        match swarms.get(r).filter(|_| r < whole) {
            Some(swarm) => picks.iter().map(|row| swarm.shap[*row]).collect(),
            None => picks
                .iter()
                .map(|row| swarms[whole..].iter().map(|swarm| swarm.shap[*row]).sum())
                .collect(),
        }
    };
    let values: Vec<Vec<f64>> = (0..shown).map(of_row).collect();

    let longest: f64 = names
        .iter()
        .map(|name| svg::text_px(name))
        .fold(0.0, f64::max)
        .min(svg::MAX_LABEL);
    let (left, right, top, bottom): (f64, f64, f64, f64) = (longest + 40.0, 110.0, 92.0, 70.0);
    let (width, card_h): (f64, f64) = style.size.unwrap_or((svg::WIDTH, 0.0));
    let height: f64 = card_h.max(top + bottom + 38.0 * shown as f64);
    let (plot_w, plot_h): (f64, f64) = ((width - left - right).max(100.0), height - top - bottom);
    let (lo, hi): (f64, f64) = style.xlim.unwrap_or_else(|| {
        let (lo, hi): (f64, f64) = svg::extent(values.iter().flatten().copied().chain([0.0]));
        let pad: f64 = (hi / 2.0 - lo / 2.0) * 0.06;
        (lo - pad, hi + pad)
    });
    let scale: XScale = XScale::new(lo, hi, left, plot_w);

    let mut out: String = svg::card(&theme, &texts.title(style), &subtitle, width, height);
    scale.grid(&mut out, &theme, top, top + plot_h);
    scale.draw(&mut out, &theme, top + plot_h + 20.0);
    let stops: &[&str] = style.cmap.map_or(&COLORS, |cmap| cmap.stops);
    let row_h: f64 = plot_h / shown.max(1) as f64;
    for (r, name) in names.iter().enumerate() {
        let middle: f64 = top + (r as f64 + 0.5) * row_h;
        svg::y_tick(
            &mut out,
            &theme,
            name,
            left - 10.0,
            middle + 4.0,
            left - 16.0,
        );
        let swarm: Option<&Swarm> = swarms.get(r).filter(|_| r < whole);
        let colors: Vec<Option<f64>> =
            swarm.map_or_else(|| vec![None; kept], |swarm| shares(&swarm.value));
        for ((row, v), place) in picks.iter().zip(&values[r]).zip(heaps(&values[r])) {
            if !v.is_finite() || !scale.holds(*v) {
                continue; // outside `.xlim`: not drawn, as in matplotlib
            }
            let fill: String =
                colors[*row].map_or_else(|| theme.tick.to_string(), |share| svg::mix(stops, share));
            let own: String = match swarm {
                Some(Swarm {
                    text: Some(text), ..
                }) => format!("{name} = {}\n", text[*row]),
                Some(swarm) => format!("{name} = {}\n", svg::format_value(swarm.value[*row])),
                None => format!("{name}\n"),
            };
            out.push_str(&format!(
                r##"<circle cx="{:.2}" cy="{:.2}" r="2.6" fill="{fill}"><title>{}</title></circle>"##,
                scale.x(*v),
                middle - place * row_h * 0.45,
                escape(&format!("{own}{} = {}", texts.value, svg::format_value(*v)))
            ));
        }
    }
    // The color scale has no numbers: each feature has its own.
    let (x, bar_h): (f64, f64) = (width - right + 34.0, plot_h.min(240.0));
    let bar_top: f64 = top + (plot_h - bar_h) / 2.0;
    svg::color_slices(&mut out, stops, x, bar_top, bar_h);
    for (word, y) in [("High", bar_top + 4.0), ("Low", bar_top + bar_h + 4.0)] {
        out.push_str(&format!(
            r##"<text x="{}" y="{y:.2}" font-family="sans-serif" font-size="{SMALL}" fill="{}">{word}</text>"##,
            x + 20.0,
            theme.tick
        ));
    }
    let (at, middle): (f64, f64) = (x + 32.0, bar_top + bar_h / 2.0);
    out.push_str(&format!(
        r##"<text x="{at}" y="{middle:.2}" font-family="sans-serif" font-size="{TEXT}" fill="{}" text-anchor="middle" transform="rotate(-90 {at} {middle:.2})">{}</text>"##,
        theme.tick,
        escape(&texts.hue)
    ));
    let (x_name, y_name): (&str, &str) = texts.names(style);
    svg::axis_names(
        &mut out,
        &theme,
        x_name,
        y_name,
        left + plot_w / 2.0,
        top + plot_h / 2.0,
        height,
    );
    out + "</svg>"
}

#[cfg(test)]
mod tests {
    use polars::df;

    use super::*;
    use crate::{
        dataset::Dataset,
        models::{LGBMRegressor, LinearExplainer, LinearRegression, Model, TreeExplainer},
    };

    #[test]
    fn dots_pile_up_and_take_the_color_of_their_value() {
        // shap's layers: 0, then 1 up, 1 down, 2 up, scaled by the highest plus one.
        assert_eq!(
            heaps(&[5.0, 5.0, 5.0, 5.0, 0.0]),
            [0.0, 1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0, 0.0].map(|v: f64| v)
        );
        // np.percentile([0 .. 100], [5, 95]) = 5, 95.
        let values: Vec<f64> = (0..=100).map(f64::from).chain([f64::NAN]).collect();
        let shares: Vec<Option<f64>> = shares(&values);
        assert_eq!(
            (shares[0], shares[5], shares[50], shares[100], shares[101]),
            (Some(0.0), Some(0.0), Some(0.5), Some(1.0), None)
        );
        assert_eq!(super::shares(&[2.0, 2.0]), [Some(0.5); 2]);
        assert_eq!(super::shares(&[f64::NAN]), [None]);
    }

    #[test]
    fn a_beeswarm_orders_the_features_and_sums_the_rest() {
        let n = 0..60;
        let column = |k: usize| n.clone().map(|i| (i * k % 7) as f64).collect::<Vec<f64>>();
        let frame = df!("small" => column(3), "large" => column(5), "mid" => column(2)).unwrap();
        let mut ds: Dataset = Dataset::new(frame, "");
        let y = crate::utils::col("small") * polars::prelude::lit(0.1)
            + crate::utils::col("large") * polars::prelude::lit(9.0)
            + crate::utils::col("mid");
        ds = ds.assign(&[("y", y)]);
        let mut model = LinearRegression::new();
        model.fit(&ds, "y");
        let explained: Explanation = LinearExplainer::new(&model, &ds).shap_values(&ds);
        let svg: String = explained.beeswarm().svg();
        let place = |name: &str| svg.find(&format!("<title>{name}</title>")).unwrap();
        assert!(place("large") < place("mid") && place("mid") < place("small"));
        assert_eq!(svg.matches("<circle").count(), 180);
        let top: String = explained.beeswarm().top(2).sample(20).svg();
        assert!(top.contains("Sum of 2 other features") && !top.contains("<title>small</title>"));
        assert_eq!(top.matches("<circle").count(), 40);
    }

    #[test]
    fn text_and_missing_values_have_no_color() {
        let text: Vec<Option<&str>> = (0..40)
            .map(|i| [Some("p"), Some("q"), None][i % 3])
            .collect();
        let y: Vec<f64> = (0..40).map(|i| [1.0, 5.0, 9.0][i % 3]).collect();
        let ds: Dataset = Dataset::new(df!("kind" => text, "y" => y).unwrap(), "");
        let mut model = LGBMRegressor::new().min_child_samples(2).n_estimators(5);
        model.fit(&ds, "y");
        let svg: String = TreeExplainer::new(&model).shap_values(&ds).beeswarm().svg();
        assert!(svg.contains("kind = p") && svg.contains("kind = missing"));
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
    }
}
