#!/usr/bin/env bash
set -euo pipefail

root=${1:?directory containing the staged Kaggle inputs}
here=$(cd "$(dirname "$0")" && pwd)
dev="$root/dev-eval-output/eval-summary.json"
until [[ -s "$dev" ]]; do
    if [[ "$(systemctl --user show halo-sft-pilot.service -p ActiveState --value)" != active ]]; then
        printf 'Pilot watcher stopped before the paired dev results became available.\n' >&2
        exit 1
    fi
    sleep 30
done

checkpoint=$(jq -er --argjson expected "$(jq length "$root/dev-templates.json")" '
    [.paired | to_entries[] | select(
        ([.value[].seed] | sort) == [7400,7401] and
        ([.value[] | select(.paired != $expected or .infra_pairs_excluded != 0 or .base_only_instances != 0 or .adapter_only_instances != 0)] | length) == 0
    ) | {name:.key,delta:(.value|map(.gains-.losses)|add),step:(.key|ltrimstr("checkpoint-")|tonumber)}]
    | if length == 2 then sort_by(-.delta,.step) | .[0].name
      else error("Both epoch checkpoints require every paired task for each dev seed") end' "$dev")
printf 'Selected %s from the two paired dev seeds\n' "$checkpoint"

for seed in 1001 1002 1003; do
    plan="$root/kaggle-final-plan-$seed"
    kernel="$root/kaggle-final-eval-$seed"
    mkdir -p "$plan" "$kernel"
    jq -n --arg checkpoint "$checkpoint" --argjson seed "$seed" --slurpfile templates "$root/final-templates.json" \
        '{split:"test",seeds:[$seed],final_seed_plan:[1001,1002,1003],templates:$templates[0],checkpoints:[$checkpoint]}' \
        > "$plan/halo-eval.json"
    jq -n --arg seed "$seed" '{title:("Halo SFT final eval plan "+$seed),id:("kdcyberdude/halo-sft-final-plan-"+$seed),licenses:[{name:"other"}]}' \
        > "$plan/dataset-metadata.json"
    kaggle datasets create -p "$plan" --keep-tabular --quiet
    ready=0
    for attempt in {1..40}; do
        if [[ "$(kaggle datasets status "kdcyberdude/halo-sft-final-plan-$seed" 2>/dev/null || true)" == *ready* ]]; then
            ready=1
            break
        fi
        sleep 15
    done
    test "$ready" = 1
    cp "$here/eval_suite.py" "$kernel/"
    jq --arg seed "$seed" '.id=("kdcyberdude/halo-sft-final-eval-"+$seed) | .title=("Halo SFT Final Eval "+$seed)
        | .dataset_sources[0]=("kdcyberdude/halo-sft-final-plan-"+$seed)' "$root/kaggle-dev-eval/kernel-metadata.json" \
        > "$kernel/kernel-metadata.json"
    started=0
    for attempt in {1..40}; do
        launch=$(kaggle kernels push -p "$kernel" --accelerator NvidiaRtxPro6000 --timeout 32400 2>&1)
        printf '%s\n' "$launch"
        if [[ "$launch" == *"successfully pushed"* ]]; then
            started=1
            break
        fi
        [[ "$launch" == *"Maximum batch GPU session count"* ]] || exit 1
        sleep 30
    done
    test "$started" = 1
    "$here/watch_smoke.sh" "kdcyberdude/halo-sft-final-eval-$seed" "$root/final-eval-$seed"
done
jq -s '{runs:map(.runs)|add, paired:(map(.paired|to_entries[])|group_by(.key)|map({key:.[0].key,value:(map(.value)|add)})|from_entries)}' \
    "$root"/final-eval-{1001,1002,1003}/eval-summary.json > "$root/heldout-summary.json"
