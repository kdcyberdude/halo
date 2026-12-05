# RecallBench: the one-command eval

`infra/run_recallbench.sh` scores one model on the frozen RecallBench test split:

- 13 held-out chore types;
- difficulty levels 1, 2 and 3;
- seeds 1001, 1002 and 1003;
- each item run twice: cold (empty recall store) and warm (the store holds a recording of a sibling item);
- the pi agent harness, against a vLLM server that the script installs and starts itself.

Run it once per model, then compare the two output folders.

```bash
# from the repo root, on one GPU, with HF_TOKEN set (the Inkling-2-Mini release is gated)
bash recall_agent/infra/run_recallbench.sh --model-path thinkingmachines/Inkling-2-Mini --name base
bash recall_agent/infra/run_recallbench.sh --model-path <our released checkpoint> --name ours

bash recall_agent/infra/run_recallbench.sh --dry-run --name base     # every command, nothing run
bash recall_agent/infra/run_recallbench.sh --setup-only              # installs + weights only (the 30-min part)
```

Flags (`--help` lists them all):

| Flag | Default | Meaning |
|---|---|---|
| `--model-path` | `thinkingmachines/Inkling-2-Mini` | HF repo id or local dir, release format (see "Serving our model") |
| `--name` | `base` | run label; outputs go to `runs/recallbench/<name>/` |
| `--concurrency` | 4 | episodes in flight (RTX 5090: 4; H100/H200/B200: 8) |
| `--dry-run` | off | print every command without running it |
| `--seeds`, `--tiers` | `1001,1002,1003`, `1,2,3` | the judges change `--seeds` for fresh items |
| `--n-per-template` | 2 | items per type, seed and level |
| `--temperature` | 1.0 | as in the tier baselines and training rollouts |
| `--episode-timeout` | 600 s | an episode past it is scored as failed |
| `--timeout-min` | 115 | global deadline for the whole command |
| `--no-spec` | off | no DSpark speculative decoding |
| `-- ARGS` | | passed to `python -m recall_agent.eval` |

`VLLM_SERVER_URL=http://host:port/v1` skips the vLLM install and launch and uses that server. The served model name must be `mini`, or set `SERVED_MODEL_NAME`.

## Hardware and setup assumptions

- One NVIDIA GPU with at least 32 GB:
  - measured: RTX 5090, RTX PRO 6000 and B200;
  - expected to work but not yet run: H100 and H200.
- x86_64 Linux, driver R580 or newer (CUDA 13).
- Internet for downloads, about 20 GB of disk for the weights and about 10 GB for the vLLM venv.
- Tools: `python3`, `git` and `curl`.
- The script fetches what is missing:
  - `uv` 0.11.4;
  - Node 22.21.1 (pinned tarball with a sha256 check);
  - Chromium (Playwright);
  - the pi harness (`npm ci` in `pi-harness/`);
  - browser-recall at commit `0d24bb2`;
  - the vLLM wheel.
- vLLM gets its own venv under `--workdir`, by default `~/.cache/recallbench`. The image's own Python env is not touched.
- Setup is idempotent. A second run skips everything already installed.

**Setup time (estimate, to be measured in the rehearsal):**

| Step | Time |
|---|---|
| vLLM wheel (213 MB), torch and CUDA wheels (a few GB) | 3–8 min |
| Weights | 3–5 min at 100 MB/s |
| Chromium, Node, npm | about 2 min |
| vLLM startup with CUDA-graph capture | 2–5 min |

The total stays under the 30-minute setup limit if downloads run at 50 MB/s or faster.

## The pinned vLLM and how it was chosen

The pin is `vllm==0.35.0rc1.dev208+g9bf392079`, from vLLM's per-commit wheel index `https://wheels.vllm.ai/9bf3920799299413edbed2e23ad1f216dc5e0e91`. Torch comes from `https://download.pytorch.org/whl/cu132`, at the version the wheel's metadata pins.

**Why not the Halo image's vLLM.** Halo 1.3.0's Inkling image (`halo:vllm-0.1.dev25249-1.3.0`) refuses Inkling-2-Mini with "model type `inkling2_loop` unknown" (`ops/decisions.md`, 2026-12-04 R3). The FAQ allows a pinned `pip install` at the start of the command, so the script installs a newer vLLM.

**Why this build.** It is the one that worked for us:

- On 2026-12-04, `vllm/vllm-openai:nightly` served Mini with the inkling tool and reasoning parsers and DSpark:
  - on RTX PRO 6000 (SM120, the RTX 5090's architecture): `runs/_speed_n6000*.log`;
  - on B200: `runs/_speed_b200*.log`.
- The `inkling-2-mini` image was about 2x slower on SM120, and its DSpark crashed there ("no kernel image").

**How the build was identified.** The `nightly` tag moves, so the build had to be matched by its layers:

1. The B200 probe log records the 37 layer blobs Modal pulled for `vllm/vllm-openai:nightly`.
2. All 37 match the amd64 manifest of `nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91`. The previous nightlies share only 7.
3. The RTX PRO 6000 probes ran later from the same cached Modal image (no rebuild in their logs).
4. That manifest's config has `VLLM_BUILD_COMMIT=9bf3920…` and CUDA 13.2.1. The image builds with Python 3.14.
5. The wheel index for that commit lists `vllm-0.35.0rc1.dev208+g9bf392079` (x86_64, 213 MB, cu132 default variant).

**Not verified yet:**

- that the pip install resolves the same torch as the image (the image's `torch_lib_versions.txt` was not read);
- the wheel's sha256.

Both get recorded in the GPU rehearsal. If the pip install fails on the judges' image, a fallback serves the same build from Docker: `vllm/vllm-openai@sha256:3eda7c28327d0369112ed76ff537b528b03c10d6a67f42a91bd2023a794ff52c`, the amd64 manifest of the same tag.

Serve flags are the ones from `infra/local_gpu.sh` that worked on the nightly: `--max-model-len 32768 --tool-call-parser inkling --reasoning-parser inkling --enable-auto-tool-choice --enable-prefix-caching`, plus DSpark (`--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`). If the server does not come up with DSpark, the script restarts it once without it and records `"dspark": "0"` in `run.json`. Base and ours must then be compared on the same setting.

## Serving our model

Halo cannot serve Mini's LoRA adapters on vLLM: `agent-docs/models/inkling2.md` says no engine serves Mini's adapters. So there is no `--enable-lora` path. Our model is the adapter folded into the release-format checkpoint with `infra/fold_lora_release.py`, which keeps the NVFP4 experts and `mtp.safetensors`, the DSpark draft. Its HF repo id or a local copy is passed as `--model-path`.

## Runtime budget

**Episode count.** Each seed and level has 13 types × 2 items × 2 conditions = 52 episodes. That makes 156 per seed and 468 per model. Seed 1003 at level 2 has one shortfall (`forge.wa354.star_top` has only one distinct item), so the true total is 466.

**Episode times measured so far.** All on one RTX 5090 serving SGLang with DSpark, concurrency 4, temperature 1.0 (read from `/alex/halo/runs` on the box):

| Run | Cold mean / p90 / max (s) | Warm mean / p90 / max (s) |
|---|---|---|
| pi, level 1, test types, seed 7000 (10 episodes) | 27.5 / 38.7 / 60.9 | 17.9 / 17.4 / 46.7 |
| pi, level 1, train types, seed 7000 (32 episodes) | 14.5 / 23.8 / 38.2 | 11.9 / 15.0 / 25.1 |
| pi smoke runs, default levels (5 runs, 8+8 each) | 10.5–41.6 mean, max 85 | 5.0–34.3 mean, max 105 |

There is no pi data yet for levels 2 and 3 or for vLLM. Level 1 pooled averages about 16 s per episode. The levels 2 and 3 figures below assume about 25 s and 35 s, which is a guess. A per-episode wall time t measured at concurrency C gives a throughput of C / t.

**Formula.** eval minutes ≈ 468 × t / C / 60 + about 2 min per run (9 runs, one after another) + server start (about 5 min). The 2 min per run are the fixed start (task generation for the level, Chromium, recall daemon), measured at about 65 s on a Mac with a stub model, plus the end-of-run tail. The script prints this up front for t = 12, 25 (or `EST_EP_S`) and 40 s.

| GPU | C | t (s) assumed at that C | Eval time | With 40 s/episode |
|---|---|---|---|---|
| RTX 5090 (32 GB) | 4 | 25 (L1 16, L2 25, L3 35) | ≈ 72 min | ≈ 102 min |
| H100 / H200 (80–141 GB) | 8 | 30 (queueing grows with C) | ≈ 52 min | ≈ 62 min |
| B200 | 8 | 20 | ≈ 43 min | ≈ 62 min |

**Recommendation.**

- Keep `--n-per-template 2` on every GPU, so every model gets the same items.
- RTX 5090-class: use `--concurrency 4`. Throughput was flat beyond 4 on the 5090 (`ops/audit/sglang-tuning.md`), and its KV cache is small. The 25 s case leaves about 40 min of margin; the 40 s case leaves about 10 min, too thin. If the rehearsal shows more than 30 s per episode, use `--n-per-template 1` for level 1 or run on a bigger GPU.
- H100-class: use `--concurrency 8`. There is ample KV room and the margin is about 50–60 min.
- Declare an H100 or B200 in `run.hardware` rather than a 5090, which is not a judges' GPU type.
- If the rehearsal on the declared GPU takes more than 80 min, cut level 1 to one item before cutting levels, and document it. This matches `research/training-plan.md` risk 9.

**Timing metrics.** Episode wall time at C = 4 is inflated about 1.7x by queueing (`ops/audit/sglang-tuning.md`). Use `model_time_s` and token counts for base-versus-ours cost comparisons, and a separate concurrency-1 subset for absolute times.

## Outputs

`runs/recallbench/<name>/`:

- `s<seed>_t<tier>/results.jsonl` and `summary.json`: one row per episode, with success, tool calls, tokens including reasoning, model and tool time, and how the episode ended;
- `s<seed>_t<tier>.log`: the eval's own log;
- `summary_tier{1,2,3}.json/.txt` (mean ± std over seeds, per condition and site) and `summary_all.json/.txt`, which pools all levels and is the headline;
- `vllm.log`;
- `run.json`: pins, DSpark on or off, setup, eval and total seconds, finished runs, and whether the deadline cut the eval (the script then exits with code 3).
- The report, if `recall_agent.report` is present: `python -m recall_agent.report <out dir>`. This is assumed. That module is being written by another agent, and the call must be matched to its CLI once it lands.

A rerun resumes: runs with a `summary.json` are skipped.

## Comparing models

Run the command for base and for ours on the same GPU, with the same flags and the same DSpark state (check `run.json`). Then compare:

- `summary_all.json` of both: success rate, tool calls, total tokens and wall/model time per condition, mean ± std over the 3 seeds;
- the per-level files for the level curve.

To pool or diff by hand:

```bash
cd recall_agent
uv run python -m recall_agent.eval summarize ../runs/recallbench/base/s*_t*/results.jsonl
uv run python -m recall_agent.eval summarize ../runs/recallbench/ours/s*_t*/results.jsonl
```

Items are paired: the same seed, level and template index give the same task in both runs. So per-item wins and losses can be read off `task_id` and `condition`.

## Proposed change to the eval CLI (not applied; `recall_agent/eval.py` belongs to another agent)

The script runs 9 eval processes one after another, because the level is only an environment variable. Each run pays a fixed start (task generation, Chromium, recall daemon: about 65 s measured) and ends with a tail where fewer than C episodes are in flight, so about 2 min per run and up to 18 min in total. A `--tiers` flag would let one process run every level of a seed under one semaphore:

```diff
--- a/recall_agent/recall_agent/eval.py
+++ b/recall_agent/recall_agent/eval.py
@@ async def run(args) -> dict:
-    tasks, shortfalls = generate_with_shortfalls(args.split, args.seed, args.n_per_template,
-                                                 version=None if version < 0 else version)
+    tiers = [t for t in getattr(args, "tiers", "").split(",") if t] or [None]
+    tasks, shortfalls = [], {}
+    for tier in tiers:  # tasks.v2 reads RECALLBENCH_TIER when it generates each instance
+        if tier is not None:
+            os.environ["RECALLBENCH_TIER"] = tier
+        t, s = generate_with_shortfalls(args.split, args.seed, args.n_per_template,
+                                        version=None if version < 0 else version)
+        tasks += t
+        shortfalls.update({f"{k}@t{tier}" if tier else k: v for k, v in s.items()})
@@ def main(argv=None):
     p.add_argument("--n-per-template", type=int, default=5, help="task instances per template (fresh items per seed)")
+    p.add_argument("--tiers", default="", help="comma-separated difficulty levels to run in one process (e.g. 1,2,3); "
+                   "default: RECALLBENCH_TIER or each template's default level")
```

This is only safe if nothing reads `RECALLBENCH_TIER` after generation, for example when the warm sibling recording is generated or when grading. The owner of `eval.py` and `tasks/v2.py` must confirm that, because `params["tier"]` is recorded on the task. With it, the script would run 3 processes, one per seed covering every level. `summarize` already reports a `tierN` row next to the site rows, so the per-level split needs no further change.
