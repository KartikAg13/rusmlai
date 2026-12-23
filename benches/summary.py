"""Turns a folder of benches/run.sh into results.md and results.json: python3 benches/summary.py FOLDER

Every number is a median, with the lowest and highest run behind it. Ratio = Python ÷ rusmlai: above 1,
rusmlai is faster. A row whose range is wider than LIMIT on either side is noisy (~).
`summary.py FOLDER noisy` prints the noisy rows for run.sh's section `again`, worst first; a row run
again has its second numbers here, on both sides. `summary.py check` tests this file on made-up logs.
"""

import json
import re
import statistics
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

LIMIT = {"1": 0.05, "all": 0.10}  # (highest - lowest) / median
CORES = {"1": "one core", "all": "all cores"}
SUITES = {  # benches/NAME.rs: title, and the suites whose Python logs hold its twins
    "dataset": ("Reading, tables and splits", ["dataset"]),
    "metadata": ("Column stats", ["dataset", "metadata"]),
    "preprocess": ("Transformers", ["preprocess"]),
    "plot": ("Charts", ["plot"]),
    "clean": ("pandas methods", ["clean"]),
    "extras": ("Metrics, curves, model charts, splitters, encoders", ["extras"]),
    "coverage": ("Settings, pipelines, losses, save and load", ["coverage"]),
    "features": ("Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers", ["features"]),
    "models": ("Smaller model benches, the model cache and the journal", ["models"]),
    "catboost": ("CatBoost", ["catboost"]),
    "hill": ("Hill climbing", ["hill"]),
    "persist": ("Save, load and export", ["persist"]),
    "cache": ("The stats and chart cache (rusmlai only)", []),
}
KINDS = {
    "regression": "Regression on S6E1",
    "binary": "Two classes, S6E12",
    "multiclass": "Three classes, S6E4",
    "race": "AdaBoost with 100 rounds, S6E12",
}


class Time(NamedTuple):
    """Milliseconds."""
    median: float
    low: float
    high: float
    runs: int

    @property
    def spread(self) -> float:
        return (self.high - self.low) / self.median if self.median else 0.0


def timed(ms: list[float]) -> Time:
    return Time(statistics.median(ms), min(ms), max(ms), len(ms))


def criterion(out: Path, folder: str) -> dict[str, Time]:
    """bench id -> time per iteration, from criterion's samples."""
    found: dict[str, Time] = {}
    for path in sorted((out / "criterion" / folder).glob("**/new/sample.json")):
        sample = json.loads(path.read_text())
        name = json.loads(path.with_name("benchmark.json").read_text())["full_id"]
        found[name] = timed([t / n / 1e6 for t, n in zip(sample["times"], sample["iters"])])
    return found


def python(out: Path, suites: list[str], tag: str) -> dict[tuple[str, str], Time]:
    """(mode, name) -> time. A twin prints `range LOW MEDIAN HIGH` above the row it belongs to,
    one per mode, and the row, rounded, as `name 1.2ms 3.4ms` (one thread, all cores) or `name 1.2ms`."""
    found: dict[tuple[str, str], Time] = {}
    for path in [p for s in suites for p in sorted((out / "logs").glob(f"python-{s}-*{tag}.log"))]:
        if not (named := re.fullmatch(rf"python-[a-z]+-[a-z]+-(1|all){tag}", path.stem)):
            continue
        ranges: list[Time] = []
        for line in path.read_text(errors="replace").splitlines():
            if m := re.fullmatch(r"    range ([\d.]+) ([\d.]+) ([\d.]+)", line):
                ranges.append(Time(float(m[2]), float(m[1]), float(m[3]), 0))
            elif m := re.fullmatch(r"(\S+)\s+([\d.]+)ms(?:\s+([\d.]+)ms)?\s*", line):
                modes = ["1", "all"] if m[3] else [named[1]]
                found |= {(mode, m[1]): time for mode, time in zip(modes, ranges[-len(modes):])}
                ranges = []
    return found


def suite_rows(out: Path) -> list[dict]:
    rows: list[dict] = []
    ours = {mode: criterion(out, mode) for mode in CORES}
    second = {mode: criterion(out, f"{mode}-again") for mode in CORES}
    for suite, (_, twins) in SUITES.items():
        theirs, theirs_second = python(out, twins, ""), python(out, twins, "-again")
        for mode in CORES:
            for name, time in ours[mode].items():
                if owner(out, mode, name) != suite:
                    continue
                # A twin may leave the group out of its name.
                of = lambda d: next((d[mode, n] for n in [name, name.split("/", 1)[-1]] if (mode, n) in d), None)
                twin, again = of(theirs), (second[mode].get(name), of(theirs_second))
                if again[0] and (again[1] or not twin):  # run again: both sides, or neither
                    time, twin = again
                rows.append({"suite": suite, "name": name, "mode": mode, "rusmlai": time, "python": twin})
    return rows


def owner(out: Path, mode: str, name: str, cache: dict = {}) -> str | None:
    """The suite that ran a bench: criterion's log names every id."""
    if (out, mode) not in cache:
        cache[out, mode] = {
            line.split()[0]: suite
            for suite in SUITES if (log := out / "logs" / f"rust-{suite}-{mode}.log").exists()
            for line in log.read_text(errors="replace").splitlines() if line and not line[0].isspace()
        }
    return cache[out, mode].get(name)


def model_rows(out: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((out / "models").glob("rusmlai-*.json"), key=lambda p: p.stat().st_mtime):
        if path.stem.endswith("-again"):
            continue
        _, mode, kind, model = path.stem.split("-")
        sides: dict[str, dict] = {}
        for side in ["rusmlai", "python"]:
            stem = f"{side}-{mode}-{kind}-{model}"
            both = all((out / "models" / f"{s}-{mode}-{kind}-{model}-again.json").exists() for s in ["rusmlai", "python"])
            stem += "-again" if both else ""
            if (file := out / "models" / f"{stem}.json").exists():
                sides[side] = json.loads(file.read_text())
                log = (out / "logs" / f"{stem}.log").read_text(errors="replace") if (out / "logs" / f"{stem}.log").exists() else ""
                peak = re.search(r"Maximum resident set size \(kbytes\): (\d+)", log)
                sides[side]["peak_mb"] = int(peak[1]) / 1024 if peak else None
        for what in ["fit", "predict"]:
            row = {"suite": kind, "name": f"{model} {what}", "model": model, "mode": mode, "python": None}
            for side, d in sides.items():
                seconds = d[f"{what}s"]
                # The first run also warms up; it counts only where it is the only one.
                row[side] = timed([s * 1000 for s in (seconds[1:] or seconds)])
            row["sides"] = sides
            rows.append(row)
    return rows


def noisy(row: dict) -> bool:
    return any(t and t.spread > LIMIT[row["mode"]] for t in [row["rusmlai"], row["python"]])


def worst(row: dict) -> float:
    return max(t.spread for t in [row["rusmlai"], row["python"]] if t) / LIMIT[row["mode"]]


def ms(v: float) -> str:
    return f"{v * 1000:.3g} µs" if v < 1 else f"{v:.3g} ms" if v < 1000 else f"{v / 1000:.2f} s"


def cell(t: Time | None) -> str:
    if t is None:
        return ""
    return ms(t.median) + ("" if t.runs == 1 else f" ({ms(t.low)} to {ms(t.high)})")


def ratio(row: dict) -> float | None:
    return row["python"].median / row["rusmlai"].median if row["python"] else None


def times(row: dict) -> str:
    found = ratio(row)
    return f"{cell(row['rusmlai'])} | {cell(row['python'])} | {f'{found:.2f}×' if found else ''}{' ~' if noisy(row) else ''}"


def report(out: Path) -> str:
    models, suites = model_rows(out), suite_rows(out)
    controls = [r for r in models if r["suite"] not in KINDS]
    models = [r for r in models if r["suite"] in KINDS]
    rows = models + suites
    state = (out / "state.log").read_text().splitlines() if (out / "state.log").exists() else []
    ends = {m[1]: m[2] for line in state if (m := re.match(r"== (\S+) after .*exit=(\d+)$", line))}  # the last try
    failed = [f"{name} (exit {code})" for name, code in ends.items() if code != "0"]
    lines = ["# rusmlai against Python", "", "```", *state[1:5], "```", "",
             "Each time is a median (lowest to highest run). Ratio = Python ÷ rusmlai: above 1, rusmlai is faster. "
             "~ marks a range wider than 5% of the median on one core or 10% on all cores, on either side. "
             "A time with no range is a single run: the model takes over 2 minutes to fit.", "",
             "| | one core | all cores |", "|---|---|---|"]
    count = lambda test: " | ".join(str(sum(test(r) for r in rows if r["mode"] == mode)) for mode in CORES)
    lines += [f"| rusmlai rows | {count(lambda r: True)} |", f"| with a Python twin | {count(lambda r: r['python'] is not None)} |",
              f"| rusmlai faster | {count(lambda r: (ratio(r) or 0) > 1)} |", f"| noisy | {count(noisy)} |", "",
              f"Steps that failed: {', '.join(failed) or 'none'}.", ""]
    if controls:
        lines += ["## The same models at the start, in the middle and at the end", "", "| | side | start | middle | end |", "|---|---|---|---|---|"]
        for name, mode in dict.fromkeys((r["name"], r["mode"]) for r in controls):
            for side in ["rusmlai", "python"]:
                at = {r["suite"]: r[side] for r in controls if (r["name"], r["mode"]) == (name, mode)}
                lines.append(f"| {name}, {CORES[mode]} | {side} | {' | '.join(cell(at.get(w)) for w in ['start', 'middle', 'end'])} |")
        lines.append("")
    for kind, title in KINDS.items():
        for mode, label in CORES.items():
            if not (here := [r for r in models if (r["suite"], r["mode"]) == (kind, mode)]):
                continue
            score = "r2" if kind == "regression" else "accuracy"
            lines += [f"## {title}, {label}", "", f"| | rusmlai | Python | ratio | {score}, rusmlai / Python | peak memory, rusmlai / Python |", "|---|---|---|---|---|---|"]
            for row in here:
                both = [row["sides"].get(side, {}) for side in ["rusmlai", "python"]]
                scores = " / ".join(f"{d[score]:.4f}" if score in d else "?" for d in both)
                peaks = " / ".join(f"{d['peak_mb']:,.0f} MB" if d.get("peak_mb") else "?" for d in both)
                lines.append(f"| {row['name']} | {times(row)} | {scores} | {peaks} |")
            lines.append("")
    for suite, (title, _) in SUITES.items():
        here = {(r["name"], r["mode"]): r for r in suites if r["suite"] == suite}
        if here:
            lines += [f"## {title} (`benches/{suite}.rs`)", "",
                      "| | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |", "|---|---|---|---|---|---|---|"]
            for name in dict.fromkeys(name for name, _ in here):
                lines.append(f"| {name} | {' | '.join(times(here[name, mode]) if (name, mode) in here else ' | | ' for mode in CORES)} |")
            lines.append("")
    slower = sorted((r for r in rows if ratio(r) and ratio(r) < 1), key=ratio)
    lines += ["## Where rusmlai is slower, worst first", "", "| ratio | | |", "|---|---|---|",
              *(f"| {ratio(r):.2f}× | {r['suite']}: {r['name']} | {CORES[r['mode']]} |" for r in slower), ""]
    (out / "results.md").write_text("\n".join(lines))
    keep = ["suite", "name", "mode"]
    (out / "results.json").write_text(json.dumps(
        [{k: r[k] for k in keep} | {side: r[side]._asdict() if r[side] else None for side in ["rusmlai", "python"]}
         | {"ratio": ratio(r), "noisy": noisy(r)} for r in rows], indent=1))
    return f"wrote {out / 'results.md'}: {len(rows)} rows, {sum(map(noisy, rows))} noisy, {len(failed)} steps failed"


def again(out: Path) -> list[str]:
    """What to run again: a model at a time, a suite's noisy rows together."""
    models = [r for r in model_rows(out) if r["suite"] in KINDS and r["python"] and noisy(r)]
    found = {(r["suite"], r["model"], r["mode"]): 0.0 for r in models}
    for r in models:
        key = (r["suite"], r["model"], r["mode"])
        found[key] = max(found[key], worst(r))
    lines = [("model", *key) for key, _ in sorted(found.items(), key=lambda kv: -kv[1])]
    suites: dict[str, list[dict]] = {}
    for r in filter(noisy, suite_rows(out)):
        suites.setdefault(r["suite"], []).append(r)
    for suite, rows in sorted(suites.items(), key=lambda kv: -max(map(worst, kv[1]))):
        names = list(dict.fromkeys(r["name"] for r in rows))
        lines.append(("suite", suite, f"^({'|'.join(map(re.escape, names))})$", " ".join(names)))
    return ["\t".join(line) for line in lines]


def check() -> None:
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        for sub in ["logs", "models", "criterion"]:
            (out / sub).mkdir()

        def bench(where: str, i: int, name: str, per_run: list[float]) -> None:
            new = out / "criterion" / where / str(i) / "new"
            new.mkdir(parents=True)
            (new / "sample.json").write_text(json.dumps({"iters": [2.0] * len(per_run), "times": [2e6 * v for v in per_run]}))
            (new / "benchmark.json").write_text(json.dumps({"full_id": name}))

        for mode in CORES:
            bench(mode, 0, "extras/fit/A(b)", [10.0, 10.1, 10.2])
            bench(mode, 1, "clean/x", [1.0, 1.5, 2.0])
            bench(mode, 2, "stats/numeric/age", [3.0, 3.0, 3.0])
            for suite, name in [("extras", "extras/fit/A(b)"), ("clean", "clean/x"), ("metadata", "stats/numeric/age")]:
                (out / "logs" / f"rust-{suite}-{mode}.log").write_text(f"{name}\n   time: [1 ms 2 ms 3 ms]\n")
            (out / "logs" / f"python-clean-clean-{mode}.log").write_text("    range 4.0 4.05 4.1\nclean/x    4.05ms\n")
            (out / "logs" / f"python-dataset-dataset-{mode}.log").write_text("    range 6.0 6.05 6.1\nstats/numeric/age    6.05ms\n")
        (out / "logs" / "python-extras-extras-all.log").write_text(
            "bench 1 thread all cores\n    range 30.0 30.1 30.3\n    range 20.0 20.0 20.1\nfit/A(b)      30.1ms     20.0ms\n")
        for side, fits in [("rusmlai", [9.0, 2.0, 2.0, 2.4]), ("python", [9.0, 6.0, 6.0, 6.0])]:
            (out / "models" / f"{side}-1-binary-XGBClassifier.json").write_text(json.dumps({"fits": fits, "predicts": [1.0], "accuracy": 0.9}))
        (out / "state.log").write_text("== a after 1 exit=1\n== a after 2 exit=0\n== b after 3 exit=124\n")

        rows = {(r["name"], r["mode"]): r for r in suite_rows(out)}
        assert len(rows) == 6
        assert [round(ratio(rows["extras/fit/A(b)", m]), 2) for m in CORES] == [2.98, 1.98]
        assert round(ratio(rows["clean/x", "1"]), 2) == 2.7 and noisy(rows["clean/x", "all"]) and not noisy(rows["extras/fit/A(b)", "1"])
        assert round(ratio(rows["stats/numeric/age", "all"]), 3) == 2.017
        fit, predict = model_rows(out)
        assert round(ratio(fit), 6) == 3.0 and noisy(fit) and predict["rusmlai"].runs == 1
        assert again(out) == ["model\tbinary\tXGBClassifier\t1", "suite\tclean\t^(clean/x)$\tclean/x"]
        # A second run of the noisy row replaces both sides.
        bench("1-again", 0, "clean/x", [1.0, 1.0, 1.0])
        assert next(r for r in suite_rows(out) if r["name"] == "clean/x")["rusmlai"].median == 1.5  # Python's second run is missing
        (out / "logs" / "python-clean-clean-1-again.log").write_text("    range 5.0 5.0 5.0\nclean/x    5.00ms\n")
        row = next(r for r in suite_rows(out) if (r["name"], r["mode"]) == ("clean/x", "1"))
        assert ratio(row) == 5.0 and not noisy(row)
        assert "1 steps failed" in report(out)
        text = (out / "results.md").read_text()
        assert "b (exit 124)" in text and "a (exit" not in text and "5.00×" in text
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[2:] == ["noisy"]:
        print("\n".join(again(Path(sys.argv[1]))))
    elif len(sys.argv) == 2:
        print(report(Path(sys.argv[1]).resolve()))
    else:
        raise SystemExit(__doc__)
