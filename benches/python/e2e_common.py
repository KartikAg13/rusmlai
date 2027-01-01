"""Shared by the `e2e_*.py` twins of benches/programs/e2e/e2e_*.rs: the clock of each step (common.py's
TIMES), the peak memory, the scores, and the comparison with the Rust run's report.

Peak memory is the resident memory of the process and of joblib's workers, sampled 10 times a
second: pages they share count once per process, so it reads high when `n_jobs=-1` is busy.
"""

from common import ROOT, TIMES  # first: common.py picks a matplotlib backend with no window

import json
import os
import resource
import threading
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import mutual_info_score

ROWS: int | None = int(os.environ["E2E_ROWS"]) if os.environ.get("E2E_ROWS") else None
# Scores that rest on random draws, on another library's own buckets or on ties: 2% apart is
# agreement. The rest must agree to 1e-4.
LOOSE = ("Forest", "ExtraTrees", "Bagging", "CatBoost", "XGB", "LGBM", "DecisionTree",
         "AdaBoost", "Stacking", "GridSearchCV", "HillClimbing", "blend")


def resident_kb(pid: int) -> int:
    """VmRSS of `pid` and of every process below it."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        children = [int(c) for task in Path(f"/proc/{pid}/task").iterdir()
                    for c in (task / "children").read_text().split()]
    except OSError:  # a worker that just ended
        return 0
    own = next((int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0)
    return own + sum(resident_kb(c) for c in children)


def information_gain(table: pd.DataFrame, target: str) -> list[tuple[str, float]]:
    """rusmlai's `information_gain`: each column's mutual information with the target, the
    numbers in 256 equal bins, largest first."""
    gains: dict[str, float] = {}
    for column in table.columns.drop(target):
        x = table[column]
        if x.dtype.kind in "if":
            x = pd.cut(x, 256)
        gains[column] = mutual_info_score(x, table[target])
    return sorted(gains.items(), key=lambda g: -g[1])


class Report:
    def __init__(self, episode: str):
        size = str(ROWS or "full")
        self.data = ROOT / "tests" / "fixtures" / episode
        self.dir = ROOT / "target" / "e2e" / f"{episode}-{size}-python"
        self.plots = self.dir / "plots"
        self.plots.mkdir(parents=True, exist_ok=True)
        # rusmlai's two runs: without its cache (the times to compare) and with it (the journal).
        self.rust = ROOT / "target" / "e2e" / f"{episode}-{size}-nocache" / "rusmlai.json"
        self.cached = ROOT / "target" / "e2e" / f"{episode}-{size}" / "rusmlai.json"
        self.scores: dict[str, float] = {}
        self.peak_kb = 0
        threading.Thread(target=self._watch, daemon=True).start()
        self.start = time.perf_counter()

    def _watch(self) -> None:
        while True:
            self.peak_kb = max(self.peak_kb, resident_kb(os.getpid()))
            time.sleep(0.1)

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.data / name, nrows=ROWS)

    def score(self, model: str, metric: str, value: float) -> None:
        print(f"{model} {metric}: {value:.6f}")
        self.scores[f"{model}/{metric}"] = float(value)

    def leaderboard(self, metrics: list[str], ascending: bool) -> None:
        """Every model that has `metrics[0]`, one row each, best first."""
        suffix = "/" + metrics[0]
        models = [k.removesuffix(suffix) for k in self.scores if k.endswith(suffix)]
        table = pd.DataFrame({"model": models} | {
            m: [self.scores.get(f"{model}/{m}", float("nan")) for model in models] for m in metrics
        }).sort_values(metrics[0], ascending=ascending)
        print(table.to_string(index=False))
        table.to_csv(self.dir / "leaderboard.csv", index=False)

    def finish(self) -> None:
        """Writes python.json and prints the sections and scores beside rusmlai's."""
        total = time.perf_counter() - self.start
        sections: dict[str, float] = {}
        for group, _, _, seconds in TIMES:
            sections[group] = sections.get(group, 0.0) + seconds
        peak_mb = max(self.peak_kb, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024
        report = {"sections": sections, "total": total, "peak_mb": peak_mb, "scores": self.scores,
                  "steps": [(group, name, seconds) for group, name, _, seconds in TIMES]}
        (self.dir / "python.json").write_text(json.dumps(report, indent=2))

        rust, cached = (json.loads(p.read_text()) if p.exists() else {} for p in (self.rust, self.cached))
        columns = {"python": dict(sections, total=total, **{"peak memory, MB": peak_mb})}
        for label, run in [("rusmlai", rust), ("rusmlai cache", cached)]:
            if run:
                columns[label] = dict(run["sections"], total=run["total"], **{"peak memory, MB": run["peak_mb"]})
        rows = dict.fromkeys(name for column in columns.values() for name in column)
        print(f"\n{'seconds':<20}" + "".join(f"{label:>15}" for label in columns))
        for name in sorted(rows, key=lambda n: (n == "total") + 2 * (n == "peak memory, MB")):
            values = [column.get(name) for column in columns.values()]
            print(f"{name:<20}" + "".join(f"{'-' if v is None else format(v, '.2f'):>15}" for v in values))

        run = rust or cached
        if not run:
            print(f"no {self.rust}: run the Rust example first to compare")
            return
        if not rust:
            print("only the run with the cache and journal was found: RUSMLAI_CACHE=off gives the times to compare")
        differ: list[str] = []
        shared = [k for k in self.scores if run["scores"].get(k) is not None]
        for key in shared:
            a, b = self.scores[key], run["scores"][key]
            tolerance = 0.02 if any(word in key for word in LOOSE) else 1e-4
            if abs(a - b) > tolerance * max(abs(a), abs(b), 1e-12):
                differ.append(f"  {key}: python {a:.6f}, rusmlai {b:.6f}")
        print(f"\n{len(shared)} scores compared, {len(differ)} differ" + "".join("\n" + d for d in differ))
