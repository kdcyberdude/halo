#!/usr/bin/env bash
# One pass of the exchange between a cloud run (the rollout job's /root/run) and the GPU box, which adds rollouts and
# the hourly eval to it. The same script runs in one of two places (RELAY_ON):
#
#   RELAY_ON=mac (default)   box_relay.sh COPY BOX_RUN_DIR
#       On the Mac, after every backup pass (hf_backup_loop.sh AFTER=...). COPY is the backed-up copy of the cloud
#       run (runs/long/<run>/rollout); the box is reached over ssh (BOX_HOST, default kd@gpus).
#         1 new adapters of COPY -> BOX_RUN_DIR/policies (policy files first, the manifest last)
#         2 the box's scalars (tb/eval, the box actor's tb/loop as tb/box) -> COPY/tb, for the local TensorBoard
#         3 the box actor's episodes -> STAGE (COPY/../box), then its complete groups -> the cloud job
#       While the marker file COPY/../relay_on_box exists (the box-side relay is the one in charge), steps 1 and 3 are
#       skipped here: adapters and episodes then travel only between the job and the box, never twice.
#   RELAY_ON=box             box_relay.sh JOB_ID|FILE [BOX_RUN_DIR]     (FILE: a file holding the job id, read every pass)
#       On the box itself, straight to the job with the box's own key (BOX_KEY, default ~/.ssh/id_hf_jobs, no
#       passphrase, on the owner's HF account). BOX_RUN_DIR defaults to /alex/halo/long-1/run. This is the mode in
#       use since 2026-12-07: start it with /alex/halo/long-1/START_RELAY.sh.
#         1 adapters the job has and the box lacks -> BOX_RUN_DIR/policies (newest first, the manifest last)
#         3 the box actor's complete groups -> the cloud job
#
# Step 3 runs only when the switch file exists (STAGE/DELIVER on the Mac, <actor dir>/DELIVER on the box) and sends
# at most DELIVER_MAX groups per pass (default 4). The actor directory is <BOX_RUN_DIR>/../boxrun (BOX_ACTOR_DIR).
# A step that fails (the link to the box drops for a minute now and then) is reported and the others still run; the
# next pass repeats it. Nothing here is fatal for the cloud run: it never waits for the box.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
on=${RELAY_ON:-mac}; max=${DELIVER_MAX:-4}; failed=0
say() { echo "$(date '+%H:%M:%S') relay[$on] $*"; }
step() { local name=$1; shift; "$@" || { failed=$((failed + 1)); say "$name FAILED (rc $?)"; }; }
job_ssh_opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30)
cursor() {  # <dir> <job>: a replacement job may lack what the old one was given: offer everything again (the
  # receiver skips every episode its index already has, so nothing is appended twice)
  local dir=$1 job=$2 was
  was=$(cat "$dir/delivered.job" 2> /dev/null || true)
  if [ -n "$was" ] && [ "$was" != "$job" ] && [ -f "$dir/delivered.jsonl" ]; then
    mv "$dir/delivered.jsonl" "$dir/delivered.$was.jsonl" && say "job changed ($was -> $job): cursor reset"
  fi
  echo "$job" > "$dir/delivered.job"
}

if [ "$on" = mac ]; then
  copy=${1:?COPY} box=${2:?BOX_RUN_DIR}; host=${BOX_HOST:-kd@gpus}
  actor=${BOX_ACTOR_DIR:-$(dirname "$box")/boxrun}; stage=${STAGE:-$(dirname "$copy")/box}
  job=${JOB:-$(cat "$(dirname "$copy")/rollout_job.txt" 2> /dev/null || true)}   # read on every pass: the job can be replaced
  rs="ssh -o BatchMode=yes -o ConnectTimeout=15"
  policies() {
    [ -f "$copy/policies/manifest.jsonl" ] || return 0
    # the box folds and evaluates the adapter: it needs neither the optimizer state nor the tokenizer copy (88 of 115 MB)
    rsync -a -e "$rs" --exclude manifest.jsonl --exclude optimizer.pt --exclude tokenizer.json "$copy/policies/" "$host:$box/policies/" &&
      rsync -a -e "$rs" "$copy/policies/manifest.jsonl" "$host:$box/policies/manifest.jsonl"
  }
  scalars() {
    rsync -a -e "$rs" "$host:$box/tb/eval" "$copy/tb/" 2> /dev/null
    mkdir -p "$copy/tb/box" && rsync -a -e "$rs" "$host:$actor/tb/loop/" "$copy/tb/box/" 2> /dev/null
    return 0
  }
  episodes() {
    mkdir -p "$stage/episodes"
    rsync -a -e "$rs" "$host:$actor/episodes/" "$stage/episodes/" && rsync -a -e "$rs" "$host:$actor/episodes.jsonl" "$stage/episodes.jsonl" || return 1
    [ -f "$stage/DELIVER" ] && [ -n "$job" ] && [ "$max" -gt 0 ] || return 0
    cursor "$stage" "$job"
    python3 "$here/box_episodes.py" deliver "$stage" --ssh "$job@ssh.hf.jobs" --max-groups "$max" \
      --cloud-index "$copy/episodes.jsonl" --manifest "$copy/policies/manifest.jsonl"
  }
  jobid() { [ -z "$job" ] || rsync -a -e "$rs" "$(dirname "$copy")/rollout_job.txt" "$host:$(dirname "$box")/rollout_job.txt"; }
  step jobid jobid   # the box-side relay (START_RELAY.sh) reads the job id from that file
  if [ -f "$(dirname "$copy")/relay_on_box" ]; then
    step scalars scalars
    say "the box-side relay is in charge ($(dirname "$copy")/relay_on_box): adapters and episodes skipped here"
    [ "$failed" -eq 0 ]; exit
  fi
  step policies policies
  step scalars scalars
  if ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$host" "[ -f '$actor/episodes.jsonl' ]" 2> /dev/null; then step episodes episodes; fi
  say "done: $(cat "$copy/policies/manifest.jsonl" 2> /dev/null | wc -l | tr -d ' ') policies, $(cat "$stage/delivered.jsonl" 2> /dev/null | wc -l | tr -d ' ') box episodes delivered, $failed failed steps"
else
  job=${1:?JOB_ID or a file that holds it}; [ -f "$job" ] && job=$(cat "$job")
  box=${2:-/alex/halo/long-1/run}; actor=${BOX_ACTOR_DIR:-$(dirname "$box")/boxrun}
  key=${BOX_KEY:-$HOME/.ssh/id_hf_jobs}; target=$job@ssh.hf.jobs
  jrun=${JOB_RUN:-/root/run}  # the run directory in the job: /root/halo-job/runs/<run> when the job is the TRAINER (Dec 7)
  jssh() { ssh -n "${job_ssh_opts[@]}" -o IdentitiesOnly=yes -i "$key" "$target" "$@"; }
  policies() {
    local pol=$box/policies tmp=$box/policies/.in name
    mkdir -p "$pol" && rm -rf "$tmp" && mkdir -p "$tmp" || return 1
    jssh "cat $jrun/policies/manifest.jsonl 2> /dev/null" > "$tmp/manifest.jsonl" || return 1
    [ -s "$tmp/manifest.jsonl" ] || return 0
    for name in $(python3 -c 'import json, sys
names = {json.loads(l)["path"].split("/")[-1] for l in open(sys.argv[1]).read().splitlines() if l.strip().endswith("}")}
print(" ".join(sorted((n for n in names if n.startswith("v") and n[1:].isdigit()), reverse=True)))' "$tmp/manifest.jsonl"); do
      [ -f "$pol/$name/adapter_model.safetensors" ] && continue
      jssh "tar cf - -C $jrun/policies --exclude optimizer.pt --exclude tokenizer.json '$name'" | tar xf - -C "$tmp" && [ -f "$tmp/$name/adapter_model.safetensors" ] \
        && rm -rf "$pol/$name" && mv "$tmp/$name" "$pol/$name" || return 1
    done
    # the manifest names only what is here, whole lines only, and appears in one rename
    python3 -c 'import json, os, sys
pol, src = sys.argv[1], sys.argv[2]
keep = [l for l in open(src).read().splitlines() if l.strip().endswith("}")
        and os.path.isfile(os.path.join(pol, json.loads(l)["path"].split("/")[-1], "adapter_model.safetensors"))]
open(src + ".out", "w").write("".join(l + "\n" for l in keep))
os.replace(src + ".out", os.path.join(pol, "manifest.jsonl"))' "$pol" "$tmp/manifest.jsonl" && rm -rf "$tmp"
  }
  episodes() {
    [ -f "$actor/DELIVER" ] && [ -f "$actor/episodes.jsonl" ] && [ "$max" -gt 0 ] || return 0
    cursor "$actor" "$job"
    python3 "$here/box_episodes.py" deliver "$actor" --ssh "$target" --identity "$key" --max-groups "$max" \
      --manifest "$box/policies/manifest.jsonl" --dest "$jrun" --seeds "${SEEDS:-40000-43999}"
  }
  step policies policies
  step episodes episodes
  say "done: $(cat "$box/policies/manifest.jsonl" 2> /dev/null | wc -l | tr -d ' ') policies, $(cat "$actor/delivered.jsonl" 2> /dev/null | wc -l | tr -d ' ') box episodes delivered, $failed failed steps"
fi
[ "$failed" -eq 0 ]
