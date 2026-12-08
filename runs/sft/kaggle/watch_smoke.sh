#!/usr/bin/env bash
set -euo pipefail

kernel=${1:?Kaggle notebook slug}
output=${2:?Local directory for logs and artifacts}
mkdir -p "$output"
previous=
while true; do
    state=$(kaggle kernels status "$kernel" 2>"$output/status.stderr" || true)
    if [[ "$state" != "$previous" ]]; then
        printf '%s %s\n' "$(date -Iseconds)" "$state"
        previous=$state
    fi
    if [[ "$state" == *COMPLETE* || "$state" == *ERROR* || "$state" == *CANCEL* ]]; then
        kaggle kernels logs "$kernel" >"$output/log.json"
        if [[ "$state" == *COMPLETE* ]]; then
            kaggle kernels output "$kernel" -p "$output" -q
            exit 0
        fi
        exit 1
    fi
    sleep 25
done
