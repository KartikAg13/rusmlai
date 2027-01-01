#!/usr/bin/env bash
# Downloads train.csv and test.csv of every Kaggle Playground Series Season 6 episode into
# tests/fixtures/s6eN/. A file that is already there is kept (its metadata cache stays valid).
#
#   tests/download-s6.sh
#
# Needs a Kaggle API token: KAGGLE_API_TOKEN in the environment, ~/.kaggle/access_token, or
# ~/.config/kaggle/kaggle.json ({"username": ..., "key": ...}). Kaggle refuses (403) a competition whose rules you have
# not accepted on its page (Join Competition, then I Understand and Accept).
set -euo pipefail
cd "$(dirname "$0")/.."

auth=()
json="${KAGGLE_CONFIG_DIR:-$HOME/.config/kaggle}/kaggle.json"
[ -f "$json" ] || json="$HOME/.kaggle/kaggle.json"
# Kaggle's newer tokens (KGAT_...) live in ~/.kaggle/access_token.
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -s "$HOME/.kaggle/access_token" ]; then
    KAGGLE_API_TOKEN=$(tr -d '[:space:]' < "$HOME/.kaggle/access_token")
fi
if [ -n "${KAGGLE_API_TOKEN:-}" ]; then
    auth=(-H "Authorization: Bearer $KAGGLE_API_TOKEN")
elif [ -f "$json" ]; then
    user=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['username'])" "$json")
    key=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['key'])" "$json")
    auth=(-u "$user:$key")
else
    echo "No Kaggle token: create one at https://www.kaggle.com/settings (API, Create New Token)" >&2
    echo "and save it as ~/.config/kaggle/kaggle.json (chmod 600)." >&2
    exit 1
fi

refused=()
for n in $(seq 1 12); do
    dir="tests/fixtures/s6e$n"
    mkdir -p "$dir"
    for file in train.csv test.csv; do
        if [ -s "$dir/$file" ]; then
            echo "s6e$n/$file: already here"
            continue
        fi
        url="https://www.kaggle.com/api/v1/competitions/data/download/playground-series-s6e$n/$file"
        part="$dir/$file.download"
        code=$(curl -sSL "${auth[@]}" -o "$part" -w '%{http_code}' "$url" || true)
        if [ "$code" != 200 ]; then
            rm -f "$part"
            echo "s6e$n/$file: HTTP $code" >&2
            refused+=("s6e$n")
            continue
        fi
        # Kaggle sends a large file zipped.
        if [ "$(head -c 2 "$part")" = "PK" ]; then
            unzip -p "$part" "$file" > "$dir/$file"
            rm "$part"
        else
            mv "$part" "$dir/$file"
        fi
        echo "s6e$n/$file: $(du -h "$dir/$file" | cut -f1), $(($(wc -l < "$dir/$file") - 1)) rows"
    done
done
if [ ${#refused[@]} -gt 0 ]; then
    echo "Not downloaded; accept the rules of each, then run this again:" >&2
    printf '%s\n' "${refused[@]}" | sort -u | sed 's|^|  https://www.kaggle.com/competitions/playground-series-|; s|$|/rules|' >&2
    exit 1
fi
