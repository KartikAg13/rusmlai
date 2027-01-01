"""seaborn's and matplotlib's side of `benches/plot.rs`: python3 benches/python/plot.py [repeats]

Each of the 26 charts of the Rust bench (21, and 5 chart modes) on S6E1 (630,000 rows), drawn the way a Python user
would, with the same columns, estimators and rows: where rusmlai samples, both sides read S6E1's
first rows up to its sample size (strip, scatter and regplot 2,500, pairplot 1,000, violin
50,000), so every row is drawn on both. Seaborn's error bars are off, as ours have none; violin
and KDE curves have 200 points, as ours; the missing-value matrix counts nulls in 250 bands of
rows, as ours (missingno's matrix draws every row). `plot/cold/{name}` is the whole chart to a
finished SVG in memory, like rusmlai's `cold/{name}` (no stats, no chart cache, `.svg()`). `plot/render/{name}` encodes an existing figure as an SVG in memory,
and `plot/png/{name}` saves an existing figure to a 2x PNG on disk. The median of `repeats`
runs (10 by default) follows a warm-up. An optional list of chart names selects cases.
"""

import io
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import missingno as msno  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402
import seaborn as sns  # noqa: E402

from common import DPI, ROOT, SIZE, median_ms, wanted  # noqa: E402

NUMBERS = ["age", "study_hours", "class_attendance", "sleep_hours", "exam_score"]


def charts(ds: pd.DataFrame) -> dict:
    """name -> a function that draws on new axes (or makes its own figure)."""
    strip, few, violin = ds.head(2500), ds.head(1000), ds.head(50_000)

    def missing_matrix(ax):
        size = -(-len(ds) // 250)  # rusmlai's bands: ceil(rows / 250) rows each
        grid = ds.isna().groupby(np.arange(len(ds)) // size).sum()
        ax.imshow(grid.to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
        ax.set_xticks(range(ds.shape[1]), ds.columns, rotation=45)
    def describe_bar(ax):
        means = ds[NUMBERS].describe().loc["mean"]  # rusmlai fills every stat of every number column in one pass; describe() does the same work
        ax.bar(means.index, means.values)

    def pie(ax):
        counts = ds["course"].value_counts()
        if len(counts) > 8:
            counts = pd.concat([counts.iloc[:8], pd.Series({"Other": counts.iloc[8:].sum()})])
        ax.pie(counts, labels=counts.index, autopct="%.1f%%")

    def heatmap(ax):
        grid = ds.pivot_table(index="study_method", columns="course", values="exam_score", aggfunc="mean")
        sns.heatmap(grid, annot=True, fmt=".1f", ax=ax)

    def corrplot(ax):
        sns.heatmap(ds.drop(columns=["id"]).corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)

    def qqplot(ax):
        values = np.sort(ds["exam_score"].dropna().to_numpy())
        rows = len(values)
        # Match the rank sample and reference line in Dataset::qqplot.
        count = min(50_000, rows)
        ranks = np.arange(count) * (rows - 1) // (count - 1)
        probabilities = (ranks + 1.0 - 0.3175) / (rows + 0.365)
        probabilities[-1] = 0.5 ** (1 / rows)
        probabilities[0] = 1 - probabilities[-1]
        expected = scipy.stats.norm.ppf(probabilities)
        drawn = min(1_000, count)
        points = np.arange(drawn) * (count - 1) // (drawn - 1)
        ax.plot(expected[points], values[ranks[points]], "o", markersize=3)
        ends = expected[[0, -1]]
        ax.plot(ends, values.mean() + ends * values.std(ddof=1))

    return {
        "bar": lambda ax: sns.barplot(data=ds, x="course", y="exam_score", errorbar=None, ax=ax),
        "bar_hue": lambda ax: sns.barplot(data=ds, x="course", y="exam_score", hue="gender", errorbar=None, ax=ax),
        "count": lambda ax: sns.countplot(data=ds, x="course", ax=ax),
        "count_hue": lambda ax: sns.countplot(data=ds, x="course", hue="gender", ax=ax),
        "describe_bar": describe_bar,
        "missing": lambda ax: msno.bar(ds, ax=ax),
        "pie": pie,
        "hist": lambda ax: sns.histplot(data=ds, x="exam_score", bins=30, ax=ax),
        "hist_hue": lambda ax: sns.histplot(data=ds, x="exam_score", hue="gender", bins=30, ax=ax),
        "boxplot": lambda ax: sns.boxplot(data=ds, x="course", y="exam_score", ax=ax),
        "stripplot": lambda ax: sns.stripplot(data=strip, x="course", y="exam_score", ax=ax),
        "kdeplot": lambda ax: sns.kdeplot(data=ds, x="exam_score", hue="gender", ax=ax),
        "violinplot": lambda ax: sns.violinplot(data=violin, x="course", y="exam_score", gridsize=200, ax=ax),
        "qqplot": qqplot,
        "heatmap": heatmap,
        "missing_matrix": missing_matrix,
        "corrplot": corrplot,
        "scatter": lambda ax: sns.scatterplot(data=strip, x="study_hours", y="exam_score", ax=ax),
        "regplot": lambda ax: sns.regplot(data=strip, x="study_hours", y="exam_score", ci=None, ax=ax),
        "line": lambda ax: sns.lineplot(data=ds, x="study_hours", y="exam_score", errorbar=None, ax=ax),
        "pairplot": lambda ax: sns.pairplot(few, vars=["age", "study_hours", "sleep_hours", "exam_score"], hue="gender"),
        "bar_horizontal": lambda ax: sns.barplot(data=ds, x="exam_score", y="course", orient="h", errorbar=None, ax=ax),
        "count_hue_stacked": lambda ax: sns.histplot(data=ds, x="course", hue="gender", multiple="stack", discrete=True, shrink=0.8, ax=ax),
        "count_percent": lambda ax: sns.countplot(data=ds, x="course", stat="percent", ax=ax),
        "hist_kde": lambda ax: sns.histplot(data=ds, x="exam_score", bins=30, kde=True, ax=ax),
        "describe_bar_column": lambda ax: ds["exam_score"].describe().drop("count").plot.bar(ax=ax),
    }


def figure(name: str, chart):
    if name == "pairplot":
        chart(None)
        return plt.gcf()
    fig, ax = plt.subplots(figsize=SIZE)
    chart(ax)
    return fig


def svg(fig) -> bytes:
    out = io.BytesIO()
    fig.savefig(out, format="svg", dpi=DPI)
    return out.getvalue()


def draw(name: str, chart) -> bytes:
    fig = figure(name, chart)
    try:
        return svg(fig)
    finally:
        plt.close(fig)


def main() -> None:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    selected = set(sys.argv[2:])
    ds = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv")
    every = charts(ds)
    if unknown := selected - every.keys():
        raise SystemExit(f"Unknown plot benchmarks: {', '.join(sorted(unknown))}")
    path = Path(ROOT, "target", "bench-python", "plot-bench.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"median of {repeats} runs", file=sys.stderr)
    for name, chart in every.items():
        if selected and name not in selected or not any(wanted(f"plot/{way}/{name}") for way in ["cold", "render", "png"]):
            continue
        print(f"{'plot/cold/' + name:<40} {median_ms(lambda: draw(name, chart), repeats):>10.2f}ms", file=sys.stderr)
        fig = figure(name, chart)
        try:
            print(f"{'plot/render/' + name:<40} {median_ms(lambda: svg(fig), repeats):>10.2f}ms", file=sys.stderr)
            print(f"{'plot/png/' + name:<40} {median_ms(lambda: fig.savefig(path, dpi=DPI), repeats):>10.2f}ms", file=sys.stderr)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
