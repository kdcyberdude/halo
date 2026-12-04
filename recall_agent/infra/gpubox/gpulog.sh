#!/usr/bin/env bash
# Runs on the GPU box: every 10 s, one CSV row per GPU with utilisation, power, memory, and the SGLang server's load
# (running/queued requests, generation tok/s, KV use, prefix-cache hit rate, speculative accept length).
#   nohup /alex/halo/gpubox/gpulog.sh >/dev/null 2>&1 &      -> /alex/halo/gpubox/gpu.csv (rotated at ~50 MB)
out=/alex/halo/gpubox/gpu.csv
[ -f "$out" ] || echo "ts,gpu,util,power_w,mem_mib,running,queued,gen_tok_s,kv_use,cache_hit,accept_len" > "$out"
m() { echo "$1" | awk -v k="sglang:$2" 'index($0,k"{")==1 {print $NF; exit}'; }
while true; do
  ts=$(date -u +%FT%TZ)
  nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r i u p mem; do
    met=$(curl -s -m 2 "localhost:$((30000 + i))/metrics" 2>/dev/null)
    echo "$ts,$i,$u,$p,$mem,$(m "$met" num_running_reqs),$(m "$met" num_queue_reqs),$(m "$met" gen_throughput),$(m "$met" token_usage),$(m "$met" cache_hit_rate),$(m "$met" spec_accept_length)"
  done >> "$out"
  [ "$(stat -c %s "$out")" -gt 50000000 ] && mv "$out" "$out.1" && echo "ts,gpu,util,power_w,mem_mib,running,queued,gen_tok_s,kv_use,cache_hit,accept_len" > "$out"
  sleep 10
done
