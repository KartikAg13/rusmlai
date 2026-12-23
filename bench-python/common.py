"""What the Python scripts share: paths, S6E1's columns and design matrices, timed stages and
charts.

Import this module first: it picks matplotlib's file-only backend before anything draws.
"""

import os
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, like a Rust program: no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT: Path = Path(__file__).resolve().parent.parent
# S6E1's feature columns, for the model scripts.
NUMERIC: list[str] = ["age", "study_hours", "class_attendance", "sleep_hours"]
TEXT: list[str] = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]
# Our charts are 720 x 469 px and save as PNG at 2x: 1440 x 938 px.
SIZE: tuple[float, float] = (7.2, 4.69)
DPI: int = 200

# (group, name, start, seconds) for every timed stage.
TIMES: list[tuple[str, str, float, float]] = []


# BENCH_ONLY="NAME NAME ..." times only those benches (criterion's names): benches/run.sh repeats
# the rows that varied too much this way.
ONLY: list[str] = os.environ.get("BENCH_ONLY", "").split()


def wanted(name: str) -> bool:
    return not ONLY or any(only == name or only.endswith(f"/{name}") for only in ONLY)


def median_ms(work, repeats: int, warm_up: bool = True) -> float:
    """The median of `repeats` runs after a warm-up. Prints the lowest, the median
    and the highest on a line above the bench's own, for benches/summary.py."""
    if warm_up:
        work()
    times: list[float] = []
    for _ in range(repeats):
        t: float = time.perf_counter()
        work()
        times.append((time.perf_counter() - t) * 1000)
    median: float = statistics.median(times)
    print(f"    range {min(times):.6f} {median:.6f} {max(times):.6f}", file=sys.stderr)
    return median


def load() -> dict:
    """The design matrices of S6E1 and S6E2, the way `benches/models.rs` makes them."""
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    s6e1: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e1/train.csv")
    prep = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(sparse_output=False), TEXT)]
    )
    codes = OrdinalEncoder().fit_transform(s6e1[TEXT])
    raw = np.hstack([s6e1[NUMERIC].to_numpy(dtype=np.float64), codes])
    s6e2: pd.DataFrame = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv")
    features: pd.DataFrame = s6e2.drop(columns=["id", "Heart Disease"])
    return {
        "s6e1_x": np.ascontiguousarray(prep.fit_transform(s6e1)),
        "s6e1_y": s6e1["exam_score"].to_numpy(dtype=np.float64),
        "s6e1_raw": np.ascontiguousarray(raw),
        "s6e2_x": np.ascontiguousarray(StandardScaler().fit_transform(features)),
        "s6e2_y": (s6e2["Heart Disease"] == "Presence").to_numpy(dtype=np.float64),
    }


@contextmanager
def stage(group: str, name: str):
    """Times the body of the `with` block."""
    t: float = time.perf_counter()
    yield
    TIMES.append((group, name, t, time.perf_counter() - t))


@contextmanager
def chart(kind: str, title: str, out: Path, path: Path | None = None):
    """Times one chart: a new figure, the drawing, the title and the PNG (or `path`).

    Yields the axes. A figure-level chart (pairplot, missingno's matrix) makes its own figure,
    which is then the current one, so that one is saved.
    """
    t: float = time.perf_counter()
    fig, ax = plt.subplots(figsize=SIZE)
    yield ax
    current = plt.gcf()
    if current is fig:
        ax.set_title(title)
    else:
        current.suptitle(title)
    current.savefig(path or out / f"{title.replace('/', '')}.png", dpi=DPI)  # "mg/dl" is no folder
    plt.close("all")
    TIMES.append(("charts", f"{kind}: {title}", t, time.perf_counter() - t))


def top_with_other(counts: pd.Series, top: int) -> pd.Series:
    """The `top` biggest counts and one "Other" for the rest, like our pie charts."""
    if len(counts) <= top:
        return counts
    return pd.concat([counts.iloc[:top], pd.Series({"Other": counts.iloc[top:].sum()})])


def thin_line(x, y, limit: int = 2000):
    """rusmlai's `plot::xy::thin_line`: past `limit` points, the lowest and highest y of each of
    `limit / 2` runs (the first of equals, in the line's order), and the line's own ends."""
    import numpy as np

    x, y = np.asarray(x), np.asarray(y)
    if len(x) <= limit:
        return x, y
    k = -(-len(x) // (limit // 2))
    keep: list[int] = []
    for start in range(0, len(x), k):
        run = y[start:start + k]
        low, high = start + int(np.argmin(run)), start + int(np.argmax(run))
        keep.append(min(low, high))
        if low != high:
            keep.append(max(low, high))
    if (x[keep[0]], y[keep[0]]) != (x[0], y[0]):
        keep.insert(0, 0)
    if (x[keep[-1]], y[keep[-1]]) != (x[-1], y[-1]):
        keep.append(len(x) - 1)
    return x[keep], y[keep]


def roc_display(y_true, score, pos_label):
    """scikit-learn's ROC display of the curve rusmlai draws: every threshold, thinned as ours."""
    from sklearn.metrics import RocCurveDisplay, auc, roc_curve

    fpr, tpr, _ = roc_curve(y_true, score, pos_label=pos_label)
    area = auc(fpr, tpr)
    fpr, tpr = thin_line(fpr, tpr)
    return RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=area).plot()


def pr_display(y_true, score, pos_label):
    """scikit-learn's precision-recall display, recall ascending and thinned as ours."""
    from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, score, pos_label=pos_label)
    ap = average_precision_score(y_true, score, pos_label=pos_label)
    recall, precision = thin_line(recall[::-1], precision[::-1])
    return PrecisionRecallDisplay(precision=precision, recall=recall, average_precision=ap).plot()
