#!/usr/bin/env bash
# Every rusmlai bench against its Python twin, each on one core and on all cores: 8 to 9 hours.
#
#   benches/run.sh [SECTION...]             # default: every section, in the order below
#   BENCH_OUT=FOLDER benches/run.sh         # results in FOLDER (default benches/results/DATE); given a
#                                           # folder of a run that stopped, it goes on from there
#   DRY=1 benches/run.sh                    # prints the steps and runs nothing
#
# Sections:
#   launch           README.md's speed table, and 100 rounds of AdaBoost (1.5 to 2 h)
#   regression       15 regressors on S6E1              (benches/programs/bench_regression.rs, regression.py)
#   classification   13 classifiers on S6E12 (two classes) and on S6E4 (three)
#   data             readers, tables, splits, column stats, transformers, charts, pandas methods
#   extras           metrics, curves, splitters, encoders, and what coverage.rs and features.rs add
#   models           smaller model fits and predictions, the model cache, the journal, searches
#   rest             hill climbing, save / load / export, the stats cache
#   again            the rows that varied most, both sides, worst first, for 30 minutes
#
# How the numbers stay comparable:
#   - The build is a plain release build, and its programs are copied once: a later edit changes nothing.
#   - A step starts on a cool, idle machine on mains power, alone, and rusmlai and Python follow each other.
#   - One core is one core: the process is pinned to it (taskset), whatever threads a library starts. Only
#     the Python twins that time both modes in one process are held to one thread by their settings instead.
#   - Every row is a median with its lowest and highest time. A row that varied more than 5% on one core
#     or 10% on all cores is noisy: `again` runs it once more on both sides, and the second run replaces
#     the first, better or worse. What is still noisy, or was not reached, carries a ~ in results.md.
#   - The same two models run at the start, in the middle and at the end, to show a drift of the machine.
#   - The commit, the machine and every version are in state.log.
#
# Needs: Linux, Rust, mold, GNU time, 12 GB of disk, and
#   uv venv -p 3.14 .venv && uv pip install -p .venv -r benches/python/requirements.txt
# and train.csv + test.csv of Kaggle's Playground Series S6E1, S6E2, S6E4 and S6E12 in
# tests/fixtures/s6e1/ and so on (Kaggle's rules don't let us share them).
cd "$(dirname "$0")/.." || exit 1
AWAKE=(systemd-inhibit --what=idle:sleep:handle-lid-switch --why="rusmlai benches")
if [ -z "$DRY$INHIBITED" ] && "${AWAKE[@]}" true 2> /dev/null; then # no sleep in the middle
    INHIBITED=1 exec "${AWAKE[@]}" "$PWD/benches/run.sh" "$@"
fi
OUT=$(realpath -ms "${BENCH_OUT:-benches/results/$(date +%F)}")
BIN=$OUT/bin
CODE=(src benches examples Cargo.toml Cargo.lock .cargo)
export PATH="$PWD/.venv/bin:$PATH"
SECTIONS=("$@")
[ ${#SECTIONS[@]} -gt 0 ] || SECTIONS=(launch regression classification data extras models rest again)
ONE=(taskset -c "$(($(nproc) - 1))" env POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1)
TAG= # "-again" in the section `again`
declare -A SEEN

say() { if [ -n "$DRY" ]; then echo "$*"; else echo "$*" | tee -a "$OUT/state.log"; fi; }
temp() { sensors 2>/dev/null | awk '/Package id 0/ {gsub(/[+°C]/,"",$4); print int($4)}'; }
mains() { cat /sys/class/power_supply/A*/online 2>/dev/null | head -1; }
used() { # percent of all the CPU time over 2 seconds that went to work
    local a b
    a=$(awk '/^cpu / {print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat); sleep 2
    b=$(awk '/^cpu / {print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat)
    echo "$a $b" | awk '{print int(100 * ($3 - $1) / ($4 - $2))}'
}
other() { pgrep -xa 'cargo|rustc|python3|python|python3.14|ffmpeg' | grep -v 'http\.server' | head -1; } # not a preview server
idle() { # what this machine can't tell (no sensors, no battery) is not waited for
    local waited=0 t
    while true; do
        t=$(temp)
        [ "${t:-0}" -le 55 ] && [ "$(mains || true)" != 0 ] && [ -z "$(other)" ] && [ "$(used)" -lt 8 ] && return
        sleep 3; waited=$((waited + 5))
        [ $((waited % 300)) = 0 ] && say "   waited ${waited}s: temp=${t}C mains=$(mains) cpu=$(used)% other=$(other | cut -c1-60)"
    done
}
capped() { # at most 12 GB and no swap, where systemd can hold it to that
    if systemctl --user is-system-running > /dev/null 2>&1 || systemctl --user show-environment > /dev/null 2>&1; then
        systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$@"
    else
        "$@"
    fi
}
run() { # name, command...: one step, unless it finished in this folder before
    local name=$1; shift
    [ -n "$DRY" ] && { [ -n "${SEEN[$name]}" ] || echo "$name: $*"; SEEN[$name]=1; return; }
    grep -q "^== $name after .*exit=0$" "$OUT/state.log" && return
    idle
    say "== $name before $(date +%T) temp=$(temp)C"
    capped /usr/bin/time -v timeout 2h "$@" > "$OUT/logs/$name.log" 2>&1
    local rc=$?
    say "== $name after $(date +%T) temp=$(temp)C exit=$rc"
    return $rc
}

pair() { # kind, model, mode: rusmlai's driver, then Python's
    local kind=$1 m=$2 mode=$3 data=$1 pin=() rounds=50
    [ "$mode" = 1 ] && pin=("${ONE[@]}")
    [ "$kind" = race ] && data=binary rounds=100
    local r=("$BIN/bench_classification" "$data") p=(python benches/python/classification.py run "$data")
    case $kind in regression|start|middle|end) r=("$BIN/bench_regression") p=(python benches/python/regression.py run) ;; esac
    run "rusmlai-$mode-$kind-$m$TAG" "${pin[@]}" env RUSMLAI_CACHE=off BENCH_ADABOOST_ROUNDS=$rounds "${r[@]}" "$m" "$OUT/models/rusmlai-$mode-$kind-$m$TAG.json"
    run "python-$mode-$kind-$m$TAG" "${pin[@]}" env BENCH_ADABOOST_ROUNDS=$rounds "${p[@]}" "$m" "$mode" "$OUT/models/python-$mode-$kind-$m$TAG.json"
}
model() { pair "$1" "$2" 1; pair "$1" "$2" all; }
control() { model "$1" LinearRegression; model "$1" DecisionTreeRegressor; }

# A criterion suite on one core and on all cores, then its Python twins. Most twins time one thread
# and all cores themselves; those in PINNED time the call as it is, so they run twice as well.
declare -A TWINS=(
    [dataset]="dataset.py 10" [preprocess]="preprocess.py 10" [plot]="plot.py 10" [clean]="clean.py 10"
    [extras]="extras.py 10" [coverage]="coverage.py 10" [features]="features.py 10"
    [models]="linear.py 10;trees.py 10;forests.py 10;boosting.py 10;gbm.py 10" [catboost]="catboosting.py 10"
    [hill]="hill.py 10" [persist]="persist.py 10;persist.py native 10"
) # metadata's rows are in dataset.py, and the stats cache has no twin
PINNED=" dataset metadata preprocess plot clean hill persist "
suite() { # name, criterion filter
    local s=$1 filter=() pin mode twin args
    [ -n "$2" ] && filter=("$2")
    for mode in 1 all; do
        pin=(); [ $mode = 1 ] && pin=("${ONE[@]}")
        run "rust-$s-$mode$TAG" "${pin[@]}" env RUSMLAI_BENCH_SECONDS=2 CRITERION_HOME="$OUT/criterion/$mode$TAG" \
            "$BIN/$s" --bench --noplot --warm-up-time 1 --measurement-time 2 --sample-size 10 "${filter[@]}"
    done
    [ "$s$TAG" = metadata-again ] && local -A TWINS=([metadata]="dataset.py 10")
    IFS=';' read -ra twin <<< "${TWINS[$s]}"
    for args in "${twin[@]}"; do
        local file=${args%%.py*}; [[ $args == *native* ]] && file=native
        if [[ $PINNED == *" $s "* ]]; then
            # shellcheck disable=SC2086
            run "python-$s-$file-1$TAG" "${ONE[@]}" python benches/python/$args
        fi
        # shellcheck disable=SC2086
        run "python-$s-$file-all$TAG" python benches/python/$args
    done
}

if [ -z "$DRY" ]; then
    code=$(git status --porcelain -- "${CODE[@]}")
    [ -n "$code$ALLOW_DIRTY" ] && [ -z "$ALLOW_DIRTY" ] && { echo "commit first (the numbers name a commit), or set ALLOW_DIRTY=1"; exit 1; }
    [ "$(df --output=avail -BG . | tail -1 | tr -dc 0-9)" -lt 12 ] && { echo "less than 12 GB of disk left"; exit 1; }
    [ -s "$BIN/commit" ] && ! git diff --quiet "$(cat "$BIN/commit")" HEAD -- "${CODE[@]}" && { echo "the code changed since $OUT was built"; exit 1; }
    mkdir -p "$OUT/logs" "$OUT/models" "$BIN"
    {
        echo "== start $(date -Is) sections=${SECTIONS[*]}"
        echo "git $(git rev-parse HEAD)${code:+ (with changes that are not committed)}"
        rustc -V
        python - <<'PY'
import importlib, sys
libs = ["numpy", "pandas", "sklearn", "xgboost", "lightgbm", "catboost", "imblearn", "skops", "seaborn", "matplotlib", "statsmodels"]
print("python", sys.version.split()[0], *(f"{lib} {importlib.import_module(lib).__version__}" for lib in libs))
PY
        echo "$(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, $(free -g | awk '/Mem:/ {print $2}') GB, $(uname -sr), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
    } | tee -a "$OUT/state.log"
    if [ ! -s "$BIN/commit" ]; then
        idle
        { capped cargo bench --no-run --profile release --bench '*' -j 4 \
            && capped cargo build --release --example bench_regression --example bench_classification -j 4; } 2>&1 | tee "$OUT/logs/build.log" | tail -2
        while read -r bench program; do cp "$program" "$BIN/$bench"; done \
            < <(sed -nE 's|.*Executable benches/(.+)\.rs \((.+)\)|\1 \2|p' "$OUT/logs/build.log")
        cp target/release/examples/bench_{regression,classification} "$BIN/" && [ "$(command ls "$BIN" | wc -l)" = 15 ] \
            || { say "the build failed: $OUT/logs/build.log"; exit 1; }
        git rev-parse HEAD > "$BIN/commit"
    fi
    [ -s target/bench-regression/text_test.parquet ] || python benches/python/regression.py prep > "$OUT/logs/prep.log" 2>&1
    [ -s target/bench-classification/multiclass/text_test.parquet ] || python benches/python/classification.py prep >> "$OUT/logs/prep.log" 2>&1
    [ -s target/bench-io/train.xlsx ] || python benches/python/dataset.py prep >> "$OUT/logs/prep.log" 2>&1
    # The newest benches once, before hours of work: a broken one stops the run here.
    run try-rusmlai "$BIN/features" --test && run try-python env BENCH_ROWS=5000 python benches/python/features.py 1 \
        || { say "a new bench failed: $OUT/logs/try-*.log"; exit 1; }
    say "== ready $(date +%T) disk=$(df -h --output=avail . | tail -1)"
fi

control start
for section in "${SECTIONS[@]}"; do
    say "== section $section $(date +%T)"
    case $section in
        launch)
            model regression LinearRegression
            for m in LogisticRegression RandomForestClassifier AdaBoostClassifier HistGradientBoostingClassifier XGBClassifier LGBMClassifier CatBoostClassifier; do
                model binary $m
            done
            suite dataset
            model race AdaBoostClassifier ;;
        regression)
            for m in DummyRegressor LinearRegression Ridge Lasso ElasticNet RidgeCV DecisionTreeRegressor RandomForestRegressor ExtraTreesRegressor \
                BaggingRegressor HistGradientBoostingRegressor XGBRegressor LGBMRegressor CatBoostRegressor StackingRegressor; do
                model regression $m
            done ;;
        classification)
            for d in binary multiclass; do
                for m in LogisticRegression LogisticRegressionCV RidgeClassifier DecisionTreeClassifier RandomForestClassifier ExtraTreesClassifier \
                    BaggingClassifier AdaBoostClassifier HistGradientBoostingClassifier XGBClassifier LGBMClassifier CatBoostClassifier StackingClassifier; do
                    model $d $m
                done
            done
            control middle ;;
        data) for s in dataset metadata preprocess plot clean; do suite $s; done ;;
        extras) for s in extras coverage features; do suite $s; done ;;
        models) for s in models catboost; do suite $s; done ;;
        rest) for s in hill persist cache; do suite $s; done ;;
        again)
            [ -n "$DRY" ] && { echo "again: the noisy rows of benches/summary.py"; continue; }
            began=$SECONDS TAG=-again
            while IFS=$'\t' read -r what a b c <&3; do
                [ $((SECONDS - began)) -gt 1800 ] && { say "   30 minutes are over: not run again from $what $a $b $c"; break; }
                if [ "$what" = model ]; then pair "$a" "$b" "$c"; else BENCH_ONLY=$c suite "$a" "$b"; fi
            done 3< <(python benches/summary.py "$OUT" noisy)
            TAG= ;;
        *) echo "no section $section"; exit 1 ;;
    esac
    [ -n "$DRY" ] || python benches/summary.py "$OUT" | tee -a "$OUT/state.log" # results.md so far
done
control end
[ -n "$DRY" ] || { say "== done $(date -Is)"; python benches/summary.py "$OUT" | tee -a "$OUT/state.log"; }
