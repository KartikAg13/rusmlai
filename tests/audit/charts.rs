//! Audit checks: charts.

use super::*;

#[test]
fn estimator_displays_score_the_models_greater_class_on_a_one_class_slice() {
    // scikit-learn: pos_label = classes_[1] = 2; on rows that are all class 1 no row is
    // positive, so every fraction of positives is 0, and ROC draws (with a warning).
    let data = ds(df!("x" => [0.0, 0.0, 1.0, 1.0], "y" => [1i64, 1, 2, 2]).unwrap());
    let mut tree = DecisionTreeClassifier::new();
    tree.fit(&data, "y");
    let ones = ds(df!("x" => [0.0, 0.0, 1.0], "y" => [1i64, 1, 1]).unwrap());
    let calibration =
        CalibrationDisplay::try_from_estimator(&tree, &ones, "y", 2, "uniform", "").unwrap();
    let svg = calibration.svg();
    assert!(!svg.contains("Fraction of positives = 1"));
    assert!(RocCurveDisplay::try_from_estimator(&tree, &ones, "y", "").is_ok());
}

#[test]
fn a_constant_column_draws_its_histogram_bar() {
    let data = ds(df!("x" => [3.0, 3.0, 3.0]).unwrap());
    assert!(!data.hist("x", "", 10).svg().contains("outside the range"));
}

#[test]
fn a_roc_curve_with_no_positive_row_draws_no_nan() {
    let y = Series::new("y".into(), [0i64, 0, 0]);
    let s = Series::new("s".into(), [0.1, 0.5, 0.9]);
    let svg = RocCurveDisplay::try_from_predictions(&y, &s, "1")
        .unwrap()
        .svg();
    assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
}

#[test]
fn a_hue_whose_rows_are_all_dropped_gets_no_legend_entry() {
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0], "y" => [Some(1.0), Some(2.0), None, None], "h" => ["a", "a", "ghost", "ghost"]).unwrap());
    assert!(!data.scatter("x", "y", "h").svg().contains("ghost"));
}

#[test]
fn h89_a_row_the_chart_cannot_show_does_not_move_its_line() {
    let with = ds(df!("x" => [-1.0, 0.0, 1.0, 2.0], "y" => [-1.0, 0.0, 1.0, -2.0], "g" => [Some("g"), Some("g"), Some("g"), None]).unwrap());
    let without =
        ds(df!("x" => [-1.0, 0.0, 1.0], "y" => [-1.0, 0.0, 1.0], "g" => ["g", "g", "g"]).unwrap());
    assert_eq!(
        with.regplot("x", "y", "g").svg(),
        without.regplot("x", "y", "g").svg()
    );
}

#[test]
fn h91_one_value_and_a_narrow_range_bin_as_numpy() {
    // numpy.histogram([2, 2, 2], 2): counts [0, 3]; ([0, 1e-12, 2e-12, 3e-12], 2): [2, 2].
    let one = ds(df!("x" => [2.0, 2.0, 2.0]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert!(
        !one.contains("outside the range") && one.contains("count = 3"),
        "{one}"
    );
    let narrow = ds(df!("x" => [0.0, 1e-12, 2e-12, 3e-12]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert_eq!(narrow.matches("count = 2").count(), 2, "{narrow}");
}

#[test]
fn h92_a_whisker_with_no_value_ends_at_the_box() {
    // matplotlib.cbook.boxplot_stats([0, 0, 0, 100]): whishi 25 (= q3), flier 100.
    let up = ds(df!("x" => [0.0, 0.0, 0.0, 100.0]).unwrap())
        .boxplot("", "x", "")
        .svg();
    assert!(up.contains("upper fence = 25"), "{up}");
    let down = ds(df!("x" => [0.0, 0.0, 0.0, -100.0]).unwrap())
        .boxplot("", "x", "")
        .svg();
    assert!(down.contains("lower fence = -25"), "{down}");
}

#[test]
fn h93_an_integer_residual_is_exact() {
    let n: i64 = 1 << 53;
    let t = Series::new("t".into(), [n + 1, n + 1]);
    let p = Series::new("p".into(), [n, n]);
    let svg = PredictionErrorDisplay::try_from_predictions(&t, &p, "residual_vs_predicted")
        .unwrap()
        .svg();
    assert_eq!(svg.matches(" = 1</title>").count(), 2); // both points' hover: the residual
}

#[test]
fn h94_a_fit_line_keeps_its_slope_at_any_scale() {
    for a in [1.0, 1e155, 1e-170] {
        let svg = ds(df!("x" => [-a, 0.0, a], "y" => [-1.0, 0.0, 1.0]).unwrap())
            .regplot("x", "y", "")
            .svg();
        let fit = svg
            .split("<line ")
            .find(|t| t.contains("stroke-width=\"2.5\""))
            .unwrap_or_else(|| panic!("a = {a}: no fit line"));
        let get = |k: &str| {
            fit.split(&format!("{k}=\""))
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert!(get("y1") > get("y2") + 100.0, "a = {a}: {fit}"); // rises from left to right
    }
}

#[test]
fn h95_a_narrow_axis_keeps_its_points_apart() {
    let data = ds(df!("x" => [0.0, 1.0, 2.0], "y" => [0.0, 1e-11, 2e-11]).unwrap());
    let svg = data.scatter("x", "y", "").ylim(0.0, 2e-11).svg();
    let cy: Vec<f64> = attrs(&svg, "circle", "cy")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(cy.len(), 3);
    assert!(cy[0] > cy[1] + 50.0 && cy[1] > cy[2] + 50.0, "{cy:?}");
    assert!((cy[0] + cy[2] - 2.0 * cy[1]).abs() < 0.02, "{cy:?}"); // the middle one halfway
    assert!(
        svg.contains("= 1.00e-11</title>"),
        "the hover shows the value, not 0"
    );
    let wide = ds(df!("x" => [-1e-11, 0.0, 1e-11], "y" => [0.0, 1.0, 2.0]).unwrap())
        .scatter("x", "y", "")
        .svg();
    let cx: Vec<f64> = attrs(&wide, "circle", "cx")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(cx[0] + 50.0 < cx[1] && cx[1] + 50.0 < cx[2], "{cx:?}");
}

#[test]
fn h96_a_zoomed_line_keeps_its_slope_and_hides_points_outside() {
    let data = ds(df!("x" => [-1.0, 2.0], "y" => [0.0, 3.0]).unwrap());
    let svg = data.plot("x", "y", "").xlim(0.0, 1.0).ylim(0.0, 3.0).svg();
    assert!(
        svg.contains("d=\"M 82.00 310.00 L 684.00 221.00 \""),
        "{svg}"
    );
    assert!(
        attrs(
            &data.scatter("x", "y", "").xlim(0.0, 1.0).svg(),
            "circle",
            "cx"
        )
        .is_empty()
    );
}

#[test]
fn h97_ticks_and_hovers_tell_values_apart() {
    let data = ds(df!("x" => [-1.0, 2.0], "y" => [0.0, 3.0]).unwrap());
    let svg = data.scatter("x", "y", "").xlim(100.0, 100.01).svg();
    let labels: Vec<&str> = svg
        .split("text-anchor=\"middle\">")
        .skip(1)
        .map(|t| t.split('<').next().unwrap())
        .filter(|t| t.starts_with("100"))
        .collect();
    assert!(labels.len() >= 3, "{labels:?}");
    let mut unique = labels.clone();
    unique.dedup();
    assert_eq!(unique, labels, "two ticks print alike");
}

#[test]
fn a_prediction_error_display_refuses_text_that_is_no_number() {
    // scikit-learn: np.subtract of "bad" fails; NaN and inf are drawn around (matplotlib skips them).
    let t = Series::new("t".into(), ["1", "bad", "3"]);
    let p = Series::new("p".into(), [1.0, 2.0, 3.0]);
    assert!(
        PredictionErrorDisplay::try_from_predictions(&t, &p, "residual_vs_predicted")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(InvalidOperation(ErrString"#))
    );
}

#[test]
fn a_chart_takes_columns_named_like_its_own_query_columns() {
    let data = ds(df!(
        "__rusmlai_value" => [1.0, 2.0, 2.0, 3.0],
        "__rusmlai_bin" => [1.0, 2.0, 3.0, 4.0],
        "__rusmlai_min" => [4.0, 3.0, 2.0, 1.0],
        "__rusmlai_all" => [1.0, 1.0, 2.0, 2.0],
        "__rusmlai_row" => [Some(1.0), None, Some(2.0), Some(3.0)],
        "__rusmlai_band" => [1.0, 2.0, 3.0, 4.0],
        "g" => ["a", "b", "a", "b"],
        "y" => [1.0, 2.0, 3.0, 4.0]
    )
    .unwrap());
    data.try_plot("__rusmlai_value", "y", "").unwrap().svg();
    data.try_hist("__rusmlai_bin", "", 10).unwrap().svg();
    data.try_boxplot("", "__rusmlai_min", "").unwrap().svg();
    data.try_boxplot("", "__rusmlai_all", "").unwrap().svg();
    data.try_bar("__rusmlai_value", "y", "", "mean")
        .unwrap()
        .svg();
    data.try_heatmap("__rusmlai_value", "g", "", "")
        .unwrap()
        .svg();
    data.try_missing_matrix().unwrap().svg();
}

#[test]
fn axis_limits_cut_curves_and_drop_points_instead_of_pinning_them_to_the_edge() {
    // matplotlib clips to the axes: no point at the edge, no flat run along it.
    let data = ds(df!("x" => [1.0, 2.0, 3.0, 4.0, 100.0]).unwrap());
    let qq: String = data.qqplot("x").ylim(1.0, 4.0).svg();
    assert_eq!(qq.matches("<circle").count(), 4);
    assert_eq!(
        data.stripplot("", "x", "")
            .ylim(1.0, 4.0)
            .svg()
            .matches("<circle")
            .count(),
        4
    );
    let rings = |svg: String| svg.matches("r=\"2.5\" fill=\"none\"").count(); // outliers
    assert_eq!(rings(data.boxplot("", "x", "").svg()), 1);
    assert_eq!(
        rings(data.boxplot("", "x", "").ylim(1.0, 4.0).svg()),
        0,
        "the outlier 100 is past .ylim"
    );
    let peaked = ds(df!("x" => [1.0, 2.0, 2.0, 3.0]).unwrap());
    let kde: String = peaked.kdeplot("x", "").ylim(0.0, 0.1).svg();
    let paths: Vec<&str> = kde
        .split("d=\"M")
        .skip(1)
        .map(|rest| rest.split('"').next().unwrap_or(""))
        .collect();
    assert!(
        !paths.is_empty() && paths.iter().all(|d| d.matches('M').count() == 1),
        "the curve leaves the top and comes back: two pieces"
    );
}

#[test]
fn hist_hue_groups_overlap_in_each_bin() {
    // seaborn's histplot(multiple="layer"): the same bars of two groups at the same place.
    let data = ds(df!("x" => [1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 2.0, 3.0], "g" => ["a", "a", "a", "a", "b", "b", "b", "b"]).unwrap());
    let svg: String = data.hist("x", "g", 3).svg();
    let starts: Vec<&str> = svg
        .split("<path d=\"M ")
        .skip(1)
        .filter_map(|rest| rest.split(',').next())
        .collect();
    assert_eq!(starts.len(), 6);
    let places: std::collections::BTreeSet<&str> = starts.into_iter().collect();
    assert_eq!(places.len(), 3, "{places:?}");
}

/// The `cy` of every dot of `svg`.
fn dots(svg: &str) -> Vec<String> {
    svg.split("<circle")
        .skip(1)
        .filter_map(|c| c.split("cy=\"").nth(1)?.split('"').next().map(String::from))
        .collect()
}

#[test]
fn hidden_hue_groups_leave_strip_and_violin_scales_alone() {
    let both = ds(df!("x" => ["p", "p", "p", "p"], "y" => [1.0, 1.5, 10_000.0, 10_000.0], "g" => ["a", "a", "b", "b"]).unwrap());
    let alone = ds(df!("x" => ["p", "p"], "y" => [1.0, 1.5], "g" => ["a", "a"]).unwrap());
    let strip = |data: &Dataset| dots(&data.stripplot("x", "y", "g").hue_order(&["a"]).svg());
    assert_eq!(strip(&both), strip(&alone));
    // A narrow hidden violin (a tall density) no longer shrinks the shown one.
    let narrow = ds(df!("x" => ["p"; 6], "y" => [1.0, 4.0, 7.0, 4.9, 5.0, 5.1], "g" => ["a", "a", "a", "b", "b", "b"]).unwrap());
    let wide = ds(df!("x" => ["p"; 3], "y" => [1.0, 4.0, 7.0], "g" => ["a"; 3]).unwrap());
    let body = |data: &Dataset| {
        let svg: String = data
            .violinplot("x", "y", "g")
            .hue_order(&["a"])
            .ylim(0.0, 8.0)
            .svg();
        svg.split("<path d=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(body(&narrow), body(&wide));
    // seaborn fits one KDE per group: a far hidden group leaves the shown one as it is alone.
    let far = ds(df!("x" => ["p"; 6], "y" => [1.0, 2.0, 1.5, 2.5, 10_000.0, 12_000.0], "g" => ["a", "a", "a", "a", "b", "b"]).unwrap());
    let near = ds(df!("x" => ["p"; 4], "y" => [1.0, 2.0, 1.5, 2.5], "g" => ["a"; 4]).unwrap());
    let shape = |data: &Dataset| {
        data.violinplot("x", "y", "g")
            .hue_order(&["a"])
            .svg()
            .split("fill-opacity=\"0.7\"")
            .count()
    };
    assert_eq!((shape(&far), shape(&near)), (2, 2), "one body each");
}

#[test]
fn a_violin_of_tiny_values_keeps_its_body() {
    let tiny = ds(df!("y" => [0.0, 1e-16, 2e-16]).unwrap());
    let ones = ds(df!("y" => [0.0, 1.0, 2.0]).unwrap());
    for data in [tiny, ones] {
        assert!(
            data.violinplot("", "y", "")
                .svg()
                .contains("fill-opacity=\"0.7\"")
        );
    }
}

#[test]
fn a_hist_zoomed_inside_one_fine_bin_keeps_its_rows() {
    let data = ds(df!("x" => [0.0, 1.0]).unwrap());
    let svg: String = data.hist("x", "", 10).xlim(0.0, 0.0001).svg();
    assert!(
        svg.contains("1 rows outside the range"),
        "only 1.0 is outside"
    );
}

#[test]
fn a_pie_shows_the_largest_slices_and_counts_every_other_row() {
    let data = ds(df!("x" => [0i64, 1, 1, 1, 1, 1, 1, 1, 1, 1]).unwrap());
    let svg: String = data.pie("x").top(1).svg();
    assert!(svg.contains("x = 1") && !svg.contains("x = 0"), "{svg}");
    // An inf the chart leaves out is no "Other" slice.
    assert!(
        !ds(df!("x" => [1.0, 1.0, f64::INFINITY]).unwrap())
            .pie("x")
            .svg()
            .contains("Other")
    );
    // 2,000 names, one row each: the cache keeps 1,000, the rest still count.
    let names: Vec<String> = (0..2000).map(|i| format!("n{i:04}")).collect();
    let svg: String = ds(df!("x" => names).unwrap()).pie("x").svg();
    assert!(
        svg.contains("Other\ncount = 1992") || svg.contains("Other&#10;count = 1992"),
        "{}",
        &svg[svg.find("Other").unwrap() - 20..][..80]
    );
}

#[test]
fn a_hidden_hue_group_never_picks_the_bars() {
    let data =
        ds(df!("x" => ["a", "b", "a"], "h" => ["s", "s", "t"], "v" => [1.0, 5.0, 100.0]).unwrap());
    let svg: String = data
        .bar("x", "v", "h", "sum")
        .hue_order(&["s"])
        .sort("value")
        .top(1)
        .svg();
    assert!(svg.contains("x = b") && !svg.contains("x = a"), "{svg}");
}

#[test]
fn a_heatmap_colors_its_ends_apart_however_close() {
    let data = ds(df!("x" => ["a", "b"], "y" => ["r", "r"], "v" => [0.0, 1e-15]).unwrap());
    let svg: String = data.heatmap("x", "y", "v", "mean").svg();
    let fills: Vec<&str> = svg
        .split(r#"rx="6" fill=""#)
        .skip(1)
        .map(|s| &s[..s.find('"').unwrap()])
        .collect();
    assert_eq!(fills.len(), 2, "{svg}");
    assert_ne!(fills[0], fills[1]);
    // The color bar names its top too, beside the cell's own label.
    assert_eq!(svg.matches(">1.00e-15</text>").count(), 2, "{svg}");
    // Spans below any tick step: a subnormal one, and one ulp.
    for (lo, hi) in [(0.0, 5e-324), (1.0, 1.0 + f64::EPSILON)] {
        let svg: String = ds(df!("x" => ["a", "b"], "y" => ["r", "r"], "v" => [lo, hi]).unwrap())
            .heatmap("x", "y", "v", "mean")
            .svg();
        let fills: Vec<&str> = svg
            .split(r#"rx="6" fill=""#)
            .skip(1)
            .map(|s| &s[..s.find('"').unwrap()])
            .collect();
        assert_ne!(fills[0], fills[1], "{lo} {hi}");
    }
}

#[test]
fn a_kde_group_narrower_than_a_shared_bin_still_draws() {
    let alone: String = ds(df!("x" => [0.0, 1.0], "g" => ["a", "a"]).unwrap())
        .kdeplot("x", "g")
        .svg();
    assert!(alone.contains(">a</text>"));
    let both: String =
        ds(df!("x" => [0.0, 1.0, 10000.0, 10020.0], "g" => ["a", "a", "b", "b"]).unwrap())
            .kdeplot("x", "g")
            .svg();
    assert!(
        both.contains(">a</text>") && both.contains(">b</text>"),
        "{both}"
    );
    let b: String = ds(df!("x" => [10000.0, 10020.0], "g" => ["b", "b"]).unwrap())
        .kdeplot("x", "g")
        .svg();
    assert!(
        both.matches("<path").count() > b.matches("<path").count(),
        "a draws its curve"
    );
}

#[test]
fn a_calibration_chart_always_shows_its_point_and_the_diagonal() {
    // One occupied bin: its point is visible, not an invisible hover target.
    let svg: String = CalibrationDisplay::from_predictions(
        &Series::new("y".into(), [0, 1]),
        &Series::new("p".into(), [0.5, 0.5]),
        5,
        "uniform",
        "",
    )
    .svg();
    assert!(svg.contains(r#"fill-opacity="1""#), "{svg}");
    // Negative rows only: the line of a perfect model is still in view.
    let svg: String = CalibrationDisplay::from_predictions(
        &Series::new("y".into(), [0, 0]),
        &Series::new("p".into(), [0.1, 0.5]),
        2,
        "uniform",
        "",
    )
    .svg();
    assert!(svg.contains("= 0 + 1 ×"), "{svg}");
}

#[test]
fn a_violin_or_box_wholly_outside_ylim_draws_nothing() {
    let data = ds(
        df!("x" => ["a", "a", "a", "b", "b", "b"], "y" => [1.0, 2.0, 3.0, 10.0, 11.0, 12.5])
            .unwrap(),
    );
    let svg: String = data.violinplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(!svg.contains(r#"d=" Z""#), "an empty path");
    assert!(!svg.contains("x = a\n"), "a's inner box sat on the edge");
    let svg: String = data.boxplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(!svg.contains("x = a\n"), "a's box sat on the edge");
    // An outlier of a hidden box that lies inside `.ylim` still shows, as in matplotlib.
    let y: Vec<f64> = [1.0, 2.0, 2.0, 2.0, 3.0, 9.0]
        .into_iter()
        .chain([10.0, 11.0, 12.5])
        .collect();
    let data = ds(df!("x" => ["a", "a", "a", "a", "a", "a", "b", "b", "b"], "y" => y).unwrap());
    let svg: String = data.boxplot("x", "y", "").ylim(5.0, 20.0).svg();
    assert!(
        !svg.contains("x = a\n") && svg.contains("<title>y = 9</title>"),
        "{svg}"
    );
}

#[test]
fn hue_groups_left_out_do_not_sort_or_pick() {
    // Shown group p: b (2) above a (1). The hidden q's 100 made a the top.
    let data = ds(df!("x" => ["a", "a", "b", "b"], "h" => ["p", "q", "p", "q"], "y" => [1.0, 100.0, 2.0, 3.0]).unwrap());
    for svg in [
        data.boxplot("x", "y", "h")
            .hue_order(&["p"])
            .sort("value")
            .top(1)
            .svg(),
        data.stripplot("x", "y", "h")
            .hue_order(&["p"])
            .sort("value")
            .top(1)
            .svg(),
    ] {
        assert!(svg.contains("x = b\n") && !svg.contains("x = a\n"), "{svg}");
    }
}

#[test]
fn model_charts_keep_integer_labels_and_residuals_exact() {
    use rusmlai::plot::model::{PredictionErrorDisplay, RocCurveDisplay};
    let big: i64 = 1 << 53;
    let data = ds(df!("x" => [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0], "y" => [big, big, big, big, big + 1, big + 1, big + 1, big + 1]).unwrap());
    let mut model = RidgeClassifier::new();
    model.fit(&data, "y");
    // The smaller class ranks by the negative of the greater one's decision function.
    let svg: String = RocCurveDisplay::from_estimator(&model, &data, "y", &big.to_string()).svg();
    assert!(svg.contains(">AUC = 1<"), "{svg}");
    // Residuals of ±1 past i64::MAX.
    let t = Series::new("t".into(), [u64::MAX, u64::MAX - 1]);
    let p = Series::new("p".into(), [u64::MAX - 1, u64::MAX]);
    let svg: String =
        PredictionErrorDisplay::from_predictions(&t, &p, "residual_vs_predicted").svg();
    assert!(svg.contains("(actual - predicted) = -1<"), "{svg}");
}

#[test]
fn a_constant_qq_line_outside_ylim_is_not_drawn() {
    let data = ds(df!("y" => [5.0, 5.0, 5.0, 5.0]).unwrap());
    assert!(!data.qqplot("y").ylim(10.0, 20.0).svg().contains("normal: "));
}

#[test]
fn pairplot_of_no_complete_row_is_an_empty_result_and_draws_narrow_groups() {
    let data = ds(df!("x" => [Some(1.0), None], "z" => [None, Some(2.0)]).unwrap());
    assert!(matches!(
        data.try_pairplot(&[], ""),
        Err(rusmlai::plot::error::PlotError::EmptyResult(_))
    ));
    // q lies in one of the 256 bins of the shared range [0, 1000].
    let x: Vec<f64> = (0..20)
        .map(|i| f64::from(i) * 50.0)
        .chain([500.0, 500.001, 500.002])
        .collect();
    let h: Vec<&str> = (0..23).map(|i| if i < 20 { "p" } else { "q" }).collect();
    let z: Vec<f64> = (0..23).map(f64::from).collect();
    let data = ds(df!("x" => x, "z" => z, "h" => h).unwrap());
    let svg: String = data.pairplot(&["x", "z"], "h").svg();
    // Its curve, not a flat line on the panel's floor.
    let at: usize = svg.find("density of x\nh = q").expect("q's curve");
    let start: usize = at + svg[at..].find("d=\"").unwrap() + 3;
    let path: &str = &svg[start..start + svg[start..].find('"').unwrap()];
    let ys: Vec<f64> = path
        .split(['L', 'M'])
        .skip(1)
        .filter_map(|p| p.trim().split(',').nth(1)?.trim().parse().ok())
        .collect();
    let (low, high) = ys
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &y| (a.min(y), b.max(y)));
    assert!(high - low > 50.0, "{path}");
}

#[test]
fn hist_bins_the_rows_it_draws_and_ticks_apart() {
    // The 1e6 row has no hue, so it is not drawn: it set the range all the same.
    let x: Vec<f64> = (0..11)
        .map(|i| 1.0 + f64::from(i) / 10.0)
        .chain([1e6])
        .collect();
    let h: Vec<Option<&str>> = (0..12).map(|i| (i < 11).then_some("p")).collect();
    let data = ds(df!("x" => x, "h" => h).unwrap());
    assert!(data.hist("x", "h", 10).svg().contains("x = 1.10 to 1.20"));
    let data = ds(df!("x" => [100.0, 100.0005, 100.001]).unwrap());
    assert!(data.hist("x", "", 10).svg().contains(">100.0010</text>"));
    // `.xlim(0, f64::MAX)` drew a tick "inf".
    let data = ds(df!("x" => [1.0, 2.0], "y" => [1.0, 2.0]).unwrap());
    assert!(
        !data
            .scatter("x", "y", "")
            .xlim(0.0, f64::MAX)
            .svg()
            .contains(">inf<")
    );
}

#[test]
fn a_duration_column_charts_and_encodes() {
    // An Excel duration column: Polars casts none to text, so charts and encoders must not.
    let micros = Series::new("lap".into(), [90_000_000i64, 120_000_000, 90_000_000])
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let data = ds(DataFrame::new(
        3,
        vec![micros.into(), Column::new("t".into(), [1.0, 2.0, 3.0])],
    )
    .unwrap());
    assert!(data.countplot("lap", "").svg().contains("<svg"));
    assert!(data.bar("lap", "t", "", "").svg().contains("<svg"));
    let mut encoder = OrdinalEncoder::new();
    let coded: Dataset = encoder.fit_transform(&data.select(&["lap"]));
    assert_eq!(coded.to_list("lap"), [0.0, 1.0, 0.0]);
    let mut hot = OneHotEncoder::new();
    assert_eq!(hot.fit_transform(&data.select(&["lap"])).width(), 2);
}

#[test]
fn pivot_table_and_charts_group_by_a_long_duration_column() {
    let data = laps();
    let table = data.pivot_table("v", "lap", "g", "mean");
    assert_eq!(table.height(), 3);
    assert_eq!(table.dtypes()[0], "duration[μs]");
    assert!(data.heatmap("lap", "g", "v", "mean").svg().contains("<svg"));
    assert!(data.bar("lap", "v", "g", "mean").svg().contains("<svg"));
    assert!(data.countplot("lap", "g").svg().contains("<svg"));
    assert!(data.pie("lap").svg().contains("<svg"));
}

#[test]
fn a_sample_draws_the_shown_hue_groups_and_the_last_partial_run() {
    let data = ds(df!("x" => [1.0, 2.0], "y" => [1.0, 2.0], "g" => ["a", "b"]).unwrap());
    let drawn = |svg: String| svg.matches("<circle").count();
    assert_eq!(
        drawn(
            data.scatter("x", "y", "g")
                .hue_order(&["a"])
                .sample(1)
                .svg()
        ),
        1
    );
    assert_eq!(
        drawn(
            data.stripplot("g", "y", "g")
                .hue_order(&["a"])
                .sample(1)
                .svg()
        ),
        1
    );
    // 50,001 rows: the last, alone in its group, is drawn too.
    let n = 50_001;
    let g: Vec<&str> = (0..n)
        .map(|i| if i == n - 1 { "last" } else { "rest" })
        .collect();
    let big = ds(
        df!("x" => (0..n).map(|i| i as f64).collect::<Vec<_>>(), "y" => vec![1.0; n], "g" => g)
            .unwrap(),
    );
    let svg: String = big.regplot("x", "y", "g").svg();
    assert!(svg.contains("last"));
}

#[test]
fn a_residual_chart_subtracts_an_integer_and_a_float_exactly() {
    let truth = Series::new("t".into(), [(1i64 << 53) + 1, 5]);
    let pred = Series::new("p".into(), [(1i64 << 53) as f64, 5.0]);
    let svg: String =
        PredictionErrorDisplay::from_predictions(&truth, &pred, "residual_vs_predicted").svg();
    assert!(svg.contains("= 1\n") || svg.contains("= 1<"), "{svg}");
}

#[test]
fn plots_take_the_edges_of_float32_and_the_squares_of_big_values() {
    let inf32 = ds(df!("x" => [f32::INFINITY], "y" => [1.0f32]).unwrap());
    assert!(
        inf32
            .try_scatter("x", "y", "")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    let tiny = ds(df!("x" => [0.0, 5e-324]).unwrap());
    let svg = tiny.hist("x", "", 10).svg();
    assert!(svg.contains("<title>"), "{svg}");
    let wide = ds(df!("x" => [-1e155, 0.0, 1e155]).unwrap());
    assert!(wide.qqplot("x").svg().matches("<line").count() >= 6);
}

#[test]
fn a_percent_count_divides_by_every_row_not_the_groups_the_cap_kept() {
    // 2,000 values of one row each: each is 0.05%, the chart keeps 1,000 of them.
    let data =
        ds(df!("v" => (0..2000).map(|i| format!("v{i:04}")).collect::<Vec<String>>()).unwrap());
    let svg = data.countplot("v", "").percent().svg();
    assert!(svg.contains("0.05%") && !svg.contains("0.1%"), "{svg}");
}

#[test]
fn a_flat_long_line_keeps_its_last_point_and_a_narrow_violin_zoom_keeps_its_body() {
    let n = 2003;
    let flat = ds(
        df!("x" => (0..n).map(f64::from).collect::<Vec<f64>>(), "y" => vec![1.0; n as usize])
            .unwrap(),
    );
    let svg = flat.plot("x", "y", "").xlim(2000.0, 2002.0).svg();
    assert!(svg.contains("<path d=\"M"), "{svg}");
    let data = ds(df!("g" => ["a", "a", "a"], "v" => [0.0, 1.0, 2.0]).unwrap());
    let body = |svg: &str| svg.matches("fill-opacity=\"0.7\"").count();
    assert_eq!(body(&data.violinplot("g", "v", "").ylim(0.5, 1.5).svg()), 1);
    assert_eq!(
        body(&data.violinplot("g", "v", "").ylim(0.501, 0.502).svg()),
        1
    );
}

#[test]
fn axis_limits_of_1e307_draw_finite_points() {
    let data = ds(df!("x" => [-1e3, 0.0, 1e3], "y" => [1.0, 2.0, 3.0]).unwrap());
    let svg = data
        .scatter("x", "y", "")
        .xlim(-1e307, 1e307)
        .ylim(-1e307, 1e307)
        .svg();
    assert!(!svg.contains("inf") && !svg.contains("NaN"), "{svg}");
}

#[test]
fn a_regression_line_ignores_the_origin_and_a_constant_x() {
    // x = [1e16, 1e16 + 2], y = [0, 2]: the slope is 1, not the 0.5 of a rounded mean.
    let far = ds(df!("x" => [1e16, 1e16 + 2.0], "y" => [0.0, 2.0]).unwrap());
    let svg = far.regplot("x", "y", "").svg();
    assert!(svg.contains("+ 1 × x"), "{svg}");
    // One x value 18 times, whose mean rounds: no line at all.
    let flat = ds(df!("x" => vec![2903.9257737729326; 18], "y" => (0..18).map(f64::from).collect::<Vec<f64>>()).unwrap());
    assert!(
        !flat.regplot("x", "y", "").svg().contains(" × x"),
        "no fit line"
    );
}

#[test]
fn a_pair_plot_reports_the_correlation_the_correlation_matrix_does() {
    let data = ds(
        df!("a" => [1e16, 1e16 + 2.0, 1e16 + 2.0, 1e16 + 2.0], "b" => [0.0, 1.0, 2.0, 3.0])
            .unwrap(),
    );
    let svg = data.pairplot(&[], "").svg();
    assert!(svg.contains("r = 0.77"), "{svg}");
}

#[test]
fn a_qq_line_of_tiny_values_has_the_slope_of_their_std() {
    let data = ds(df!("x" => [1e-200, 2e-200, 3e-200]).unwrap());
    let svg = data.qqplot("x").svg();
    // scipy's probplot: slope 1e-200 (np.std(ddof=1)), not the flat line of a std that underflowed.
    assert!(
        svg.contains("+ 1.00e-200 ×"),
        "{}",
        svg.split("normal:").nth(1).unwrap_or("")
    );
}

#[test]
fn charts_with_wide_or_subnormal_ranges_draw_numbers() {
    let wide = ds(df!("x" => [0.0, 1.0, 2.0]).unwrap());
    for svg in [
        wide.hist("x", "", 10).xlim(-1e307, 1e307).svg(),
        wide.hist("x", "", 10).xlim(-1e307, 1e307).kde().svg(),
        wide.hist("x", "", 10).xlim(1e308, 1.5e308).svg(),
        wide.kdeplot("x", "").xlim(0.0, 1e307).svg(),
    ] {
        assert!(!svg.contains("inf") && !svg.contains("NaN"), "{svg}");
    }
    let tiny = ds(df!("x" => [0.0, 1e-310, 5e-324], "y" => [0.0, 5e-324, 1e-310]).unwrap());
    for svg in [
        tiny.hist("x", "", 10).svg(),
        tiny.scatter("x", "y", "").svg(),
    ] {
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
    }
    // The bars of [0, 1e-310] are told apart: not all in the first bin.
    let two = ds(df!("x" => [0.0, 1e-310]).unwrap());
    let svg = two.hist("x", "", 2).svg();
    assert!(svg.matches("<path d=\"M").count() >= 2, "{svg}");
}

#[test]
fn a_prediction_error_chart_past_the_axis_bound_is_empty_not_blank() {
    let y = Series::new("y".into(), [1e305, 2e305]);
    let p = Series::new("p".into(), [1e305, 2e305]);
    assert!(
        PredictionErrorDisplay::try_from_predictions(&y, &p, "residual_vs_predicted")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
}

#[test]
fn a_chart_with_a_long_title_saves() {
    let title: String = "t".repeat(300);
    let data = ds(df!("x" => [1.0, 2.0]).unwrap());
    data.hist("x", "", 2)
        .title(&title)
        .save(std::env::temp_dir().join("rusmlai-long-title.svg"));
    drop(data.hist("x", "", 2).title(&title)); // auto-saved to the temp folder
}

#[test]
fn a_regplot_line_near_1e16_and_a_whole_float_pos_label() {
    // x̄ of 1e16 and 1e16 + 2 rounds by one: the line through (x̄, ȳ) had no length.
    let svg = ds(df!("x" => [1e16, 1e16 + 2.0], "y" => [10.0, 12.0]).unwrap())
        .regplot("x", "y", "")
        .svg();
    let line: &str = svg
        .split("<line ")
        .find(|l| l.contains("stroke-width=\"2.5\""))
        .expect("a fit line");
    let attr = |name: &str| -> f64 {
        line.split(&format!("{name}=\""))
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    assert!((attr("y1") - attr("y2")).abs() > 10.0, "{line}");
}

#[test]
fn a_histogram_of_zero_and_the_least_subnormal() {
    // Two bars of one row each: half of 5e-324 rounds to 0, which put both rows in one bar.
    let svg = ds(df!("x" => [0.0, 5e-324]).unwrap())
        .hist("x", "", 2)
        .svg();
    assert!(!svg.contains(">2<"), "a bar of 2 rows");
}

#[test]
fn describe_bar_leaves_out_bars_past_the_axis() {
    assert!(
        ds(df!("x" => [1e308, 1e308]).unwrap())
            .try_describe_bar("x", "sum")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    assert!(
        ds(df!("x" => [1.0]).unwrap())
            .try_describe_bar("x", "std")
            .is_err_and(|e| format!("{e:?}").starts_with(r#"EmptyResult"#))
    );
    let svg = ds(df!("x" => [-1e308, 1e308]).unwrap())
        .describe_bar("x", "")
        .svg();
    assert!(!svg.contains(">Min<") && svg.contains(">Median<"));
}

#[test]
fn a_form_feed_in_a_label_draws_a_readable_chart() {
    let data = ds(df!("c" => ["a\u{c}b", "a\u{c}b", "c"]).unwrap());
    let path = scratch("audit-form-feed").join("c.png");
    data.countplot("c", "").save(&path);
    assert!(std::fs::metadata(&path).unwrap().len() > 0);
}

#[test]
fn box_and_violin_marks_past_ylim_are_not_drawn() {
    // A window on the top whisker only: no box, no median (matplotlib clips them).
    let y: Vec<f64> = (0..=10).map(f64::from).collect();
    let data = ds(df!("g" => ["a"; 11], "y" => y).unwrap());
    let boxes = data.boxplot("g", "y", "").ylim(9.0, 11.0).svg();
    assert!(
        !boxes.contains("fill-opacity=\"0.35\""),
        "a box past the window"
    );
    let violin = data.violinplot("g", "y", "").ylim(9.0, 11.0).svg();
    assert!(
        !violin.contains("r=\"2.6\"") && !violin.contains("stroke-width=\"5\""),
        "an inner box past the window"
    );
}
