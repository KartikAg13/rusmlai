#!/usr/bin/env bash
# CPU cycles of one fit, which a hot CPU does not change: benches/cycles.sh NAME [N] [THREADS]
# The bench name filter matches nothing, so only the setup of each group and the N fits run.
# Builds the bench, then counts user cycles of N fits (default 5) minus the same run with 0 fits.
cd "$(dirname "$0")/.." || exit 1
systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 cargo bench --bench models --no-run -j 4 2>&1 | grep -E "^error" -A8
BIN=$(find target/release/build/rusmlai -name 'models-*' -type f -perm -u+x -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)
N=${2:-5}
export POLARS_MAX_THREADS=${3:-1}
count() { RUSMLAI_FIXED="$1:$2" perf stat -x, -e cycles:u,instructions:u "$BIN" --bench '^none$' 2>&1 >/dev/null | awk -F, '/cycles|instructions/ {printf "%s ", $1}'; }
read -r c0 i0 <<< "$(count "$1" 0)"
read -r c1 i1 <<< "$(count "$1" "$N")"
echo "$1 on $POLARS_MAX_THREADS thread(s): $(( (c1 - c0) / N / 1000000 )) M cycles, $(( (i1 - i0) / N / 1000000 )) M instructions per fit"
