DéjàWeb, offline GRPO v2, checkpoint 56
========================================

report.txt contains the paired results and limitations. Rebuild with
python report.py from this directory using pandas, matplotlib and numpy.
transfer.csv contains paired grades and performance counters. The reference
experiment uses temperature zero. Its zero seed field is a placeholder.
repeatability.csv counts passes per case over the four vLLM seeds.
checks.csv contains the separate calibration and handoff comparisons.

frontier.csv includes complete single passes only. frontier-cases.csv gives
the case measurements. frontier-intervals.csv subtracts each model from
epoch 2, using the same workflow bootstrap for solve rate in percentage
points, average elapsed seconds and average tool calls. These comparisons
reflect different hardware, provider latency and reasoning settings.
Qwen4 uses RadixArk/Qwen4-35B-A3B-NVFP4 with its default high reasoning.
Its initial case includes server compilation overhead. A Haiku worker
stopped after 27 grades. We retained all 27 and resumed only missing
grades. Three partial attempts (39 requests) are excluded from Haiku
usage and timing. Counting interruptions as failures gives 16/31.
Treat Haiku speed comparisons as incomplete.

base.json and epoch2.json hold all 40 general checks on each served model.
These are small local prompts. Both models passed all items. The checks
shared endpoints with browser runs, which can affect observed timing.
Use python ../eval_general_capabilities.py --help for the endpoint options.

audit.json summarizes the train/transfer overlap and weight checks.
sample.csv checks 100 segments sampled without replacement with Python
Random(2042), spanning 82 episodes and 42 workflows. For each, we checked
the source hash, task and split, outcome, cost-based reward and turn order.
This is an automated provenance check. raw-rebuild.json gives the
byte-matched original dataset digests before local metadata normalization.

shop-demo.json records the two consecutive extension tasks in an earlier
synthetic shop recording. Its second task had access to the first request pattern. These
are illustrative examples excluded from every benchmark.

historical.csv contains the original 31 distinct workflows in each of two
archived comparisons. Base and epoch 2 solved 20 and 23 cases on 7400,
and 17 and 15 on 7401 with another harness revision. Both comparisons
predate the targeted transfer study and informed case selection.
