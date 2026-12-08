#!/usr/bin/env bash
set -euo pipefail

root=${1:?directory containing the staged Kaggle inputs}
here=$(cd "$(dirname "$0")" && pwd)
smoke=kdcyberdude/halo-sft-offline-smoke
pilot=kdcyberdude/halo-sft-synthetic-pilot
dev=kdcyberdude/halo-sft-dev-eval

ready_dataset() {
    local slug=$1
    local tries=0
    until [[ "$(kaggle datasets status "$slug" 2>/dev/null || true)" == *ready* ]]; do
        tries=$((tries + 1))
        if (( tries >= 40 )); then
            printf 'Dataset did not become ready: %s\n' "$slug" >&2
            return 1
        fi
        sleep 15
    done
}

test -f "$root/corpus-pilot/validated"
if [[ "${2:-}" != --resume-dev ]]; then
    "$here/watch_smoke.sh" "$smoke" "$root/final-smoke-output"
    test -f "$root/final-smoke-output/adapter/checkpoint-1/adapter_model.safetensors"
    test -s "$root/final-smoke-output/base-likelihood.jsonl"
    ready_dataset kdcyberdude/halo-sft-three-seed-inputs
    launch=$(kaggle kernels push -p "$root/kaggle-train" --accelerator NvidiaRtxPro6000 --timeout 28800 2>&1)
    printf '%s\n' "$launch"
    [[ "$launch" == *"successfully pushed"* ]]
    "$here/watch_smoke.sh" "$pilot" "$root/pilot-output"
fi

mapfile -t checkpoints < <(
    find "$root/pilot-output/adapter" -name adapter_model.safetensors -size +0c -printf '%h\n' |
    sed 's|.*/||' | grep -Ex 'checkpoint-[0-9]+' | sort -V
)
if (( ${#checkpoints[@]} != 2 )); then
    printf 'Expected one valid checkpoint per epoch, found %d\n' "${#checkpoints[@]}" >&2
    exit 1
fi
"$here/watch_smoke.sh" kdcyberdude/halo-sft-browser-probe "$root/browser-probe-output"
ready_dataset kdcyberdude/halo-sft-sglang-runtime
printf '%s\n' "${checkpoints[@]}" | jq -Rs 'split("\n")|map(select(length>0))' > "$root/eval-checkpoints.json"
jq -n --slurpfile templates "$root/dev-templates.json" --slurpfile checks "$root/eval-checkpoints.json" \
    '{split:"train",seeds:[7400,7401],templates:$templates[0],checkpoints:$checks[0]}' > "$root/kaggle-dev-plan/halo-eval.json"
kaggle datasets create -p "$root/kaggle-dev-plan" --keep-tabular --quiet
ready_dataset kdcyberdude/halo-sft-dev-eval-plan
launch=$(kaggle kernels push -p "$root/kaggle-dev-eval" --accelerator NvidiaRtxPro6000 --timeout 32400 2>&1)
printf '%s\n' "$launch"
[[ "$launch" == *"successfully pushed"* ]]
"$here/watch_smoke.sh" "$dev" "$root/dev-eval-output"
