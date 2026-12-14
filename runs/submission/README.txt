RecallBench v3.1 transfer evaluation
===================================

Score one served model, one seed
--------------------------------

Run from the competition checkout root. Point VLLM_SERVER_URL at the
separately running vLLM server described below. For a server on this host:

    export VLLM_SERVER_URL=http://127.0.0.1:8000
    bash runs/submission/eval.sh --model mini --seeds 41001

The URL can include /v1. The --base-url argument overrides VLLM_SERVER_URL.
Use the model name advertised by the server. Both launch commands below use
mini. The server accepts requests without authentication. No partner keys
are needed. The client uses an EMPTY placeholder for its API key.

Run the same command once per model, changing which weights are served.
For the three-seed reviewer check use --seeds 41001 41002 41003 or supply
three other distinct sampling seeds. Omit --seeds to repeat our original
four-seed protocol (41001 through 41004). Seeds affect sampling, not the
31 fixed cases in transfer-31.txt. The cases span 12 workflows and five
synthetic worlds selected to emphasize historical Base failures.

For a separate test on fresh cases, append --cases /path/to/cases.txt.
Supply distinct lines of the form workflow_id:world_seed:instance_index.
Use v3.1 test workflows and nonnegative integers. For example, select a
workflow from transfer-31.txt and change the world seed. The generator in
recall_agent/recall_agent/tasks/generate.py builds the task for that world.
Use the identical file for both models. summary.json includes the file's
SHA-256. Keep fresh results separate from the original 31-case estimates.

Every attempt starts with zero cards. The harness uses Pi, Playwright MCP,
a live Browser Recall daemon and the benchmark's database grader. Sampling
uses temperature 1, reasoning disabled, a 65,536-token context and up to
8,192 output tokens per call. The scorer checks every request's model,
seed, temperature and reasoning setting. An infrastructure failure stops
scoring. Incorrect model answers count as failed cases.

The script prints the private output directory to stderr and the JSON
report to stdout. Use --out PATH to create a new directory explicitly.
summary.json gives pass counts by seed. mean_tasks and sample_std_tasks
use tasks out of 31. mean and sample_std use fractions. Standard deviations
are null with one seed. Raw traces and results.jsonl stay local. Our four
reported Base counts were 15, 11, 16, 16 and epoch 2 counts were 19, 17,
15, 20. The mean difference was 3.25 tasks, or 10.5 percentage points.

Evaluation environment
----------------------

Use a dedicated Linux x86-64 host with a writable checkout, Bash, curl,
Git, xz, make, a C++ compiler, Python 3.12, uv and Chromium system libraries.
On the Halo training image keep its Python environment for training. The
eval command runs setup_eval.sh on first use. It installs a separate
environment under .cache/recall-eval-* without modifying Halo's packages.
The first run needs internet access for public dependency downloads.

The setup uses checksum-verified Node 22.21.1, npm ci for both JS lockfiles,
recall_agent/uv.lock, Playwright's matching Chromium headless shell and
https://github.com/kdcyberdude/browser-recall.git at
0d24bb2016ff540e73b07a04df03a187d325241a plus browser-recall.patch.
To preinstall and run the CPU tests before starting the server:

    (source runs/submission/setup_eval.sh && python -m pytest -q -c /dev/null runs/submission/test_transfer.py)

If the Linux image lacks browser libraries, install them as root on that
dedicated image, then repeat the check:

    (source runs/submission/setup_eval.sh && python -m playwright install-deps chromium)

Check pi-harness/bin/sandbox --probe. Use Landlock where available. On a
dedicated root container without Landlock, the uid-drop fallback requires a
private checkout and home, writable /opt for public Node and Playwright
files, and an isolated network. The dropped user can reach local TCP ports.
Do not use a shared host for this fallback. The scorer rejects mode none.

Prepare the model directories
-----------------------------

Use the unmodified thinkingmachines/Inkling-2-Mini release at revision
ed40e7da625f594fc9c4990f5f66be24873c22d7. Place ordinary files in the model
directory so they are readable inside a standalone Docker mount. With the
Hugging Face CLI and the submitted checkpoint-56 adapter downloaded to
./adapter, run from the checkout in the training environment:

    hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir ./Inkling-2-Mini
    hf download kdcyberdude/dejaweb-inkling-2-mini-grpo-ep2 --local-dir ./adapter
    echo 'ebf6f8c3e2f2ed9a2553db96d1ba68c1f9071624a738b0836f75243da891634e  ./adapter/adapter_model.safetensors' | sha256sum -c -
    OPENBLAS_NUM_THREADS=2 python recall_agent/recall_agent/train/fold.py ./Inkling-2-Mini ./adapter ./folded-step56

Choose a fresh output directory on the same filesystem. The CPU fold uses
NumPy, rewrites 120 tensors and hard-links unmodified files where possible.
Allow space for the modified shard and keep both directories read-only.

External vLLM server
--------------------

Run the server separately on a Docker host with the NVIDIA runtime. The
evaluation-only image pinned in serve.sh is

    vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d

Run one launch command at a time, stopping the server between models.

    # Single GPU with >=32 GB VRAM (H100, H200, B200, RTX 6000 PRO, or RTX 5090):
    bash runs/submission/serve.sh ./Inkling-2-Mini 0
    bash runs/submission/serve.sh ./folded-step56 0

    # Two GPUs (e.g. 2x RTX 4090 or 2x H100 with tensor parallelism 2):
    bash runs/submission/serve.sh ./Inkling-2-Mini 0,1
    bash runs/submission/serve.sh ./folded-step56 0,1

Passing a single GPU index (`0`) selects tensor parallelism 1, at most 4 sequences,
and 0.94 GPU memory utilization — this is the recommended mode on any single H100
(80 GB), H200 (141 GB), B200 (180 GB), RTX 6000 PRO (96 GB), or RTX 5090 (32 GB).
Passing two indices (`0,1`) selects tensor parallelism 2 and at most 8 sequences.
Both modes use the model's default chat template, the Inkling tool and reasoning
parsers, prefix caching, 2,048 batched tokens, no images, and probabilistic DSpark
with seven speculative tokens.

The default Docker binding is 127.0.0.1:8000. To serve across two hosts on a
private network, set BIND_IP to the server's private interface address and
PORT to the desired host port before running serve.sh. Set VLLM_SERVER_URL
on the client accordingly. Keep this unauthenticated endpoint isolated.
Wait for curl -fsS "$VLLM_SERVER_URL/v1/models" to list mini, using the URL
without /v1 for that check. Confirm at least 65,536 KV tokens in server
logs. Use --workers 3 if the KV cache is below 100,000 tokens. The default
is four parallel cases. Hardware and batch scheduling can affect samples
and elapsed time. See evidence/transfer.csv for the original placements.

Training and limits
-------------------

See recipe/README.txt for the full training dataset layout, CPU checks and
training command. The private package passed a clean file-snapshot test
using freshly installed evaluation dependencies and a scripted local HTTP
server across all 31 cases. That test checks the scoring pipeline only.
We have not verified a full clean GPU retrain or the uid-drop fallback on
the judges' image. See evidence/README.txt for measured experiments.
