# DéjàWeb

**Track** ft-inkling · **Model** thinkingmachines/Inkling-2-Mini
**Team lead** @kdcyberdude · **Submission branch** work

## Public artifacts

- **Writeup & interactive study:** https://huggingface.co/spaces/kdcyberdude/dejaweb
- **Live product film (01:54):** https://huggingface.co/spaces/kdcyberdude/dejaweb/resolve/main/BrowserRecall-Live-Film.mp4
- **Case-study film (02:52):** https://huggingface.co/spaces/kdcyberdude/dejaweb/resolve/main/DejaWeb.mp4
- **Adapter checkpoint:** https://huggingface.co/kdcyberdude/dejaweb-inkling-2-mini-grpo-ep2
- **Full training dataset:** https://huggingface.co/datasets/kdcyberdude/dejaweb-recallbench-grpo-v2
- **Evaluation suite & traces:** https://huggingface.co/datasets/kdcyberdude/dejaweb-recallbench-eval
- **Coding-agent trajectories:** https://huggingface.co/datasets/kdcyberdude/dejaweb-trajectories
- **Browser Recall repository:** https://github.com/kdcyberdude/browser-recall
- **X launch thread:** https://x.com/kdcyberdude/status/2132377960565166498

## What changed and why

A model updated six project roles correctly in 31 calls. It also changed an expiry date, so the attempt earned zero. We built DéjàWeb, a browser extension and local bridge powered by our Browser Recall project. We used Halo offline GRPO to train an attention adapter. The browser agent can interact with the page or inspect requests made in its own session. The grader checks both the requested outcome and unrelated writes. Successful episodes earned more for using fewer tool calls, turns and completion tokens. The selected checkpoint is epoch 2, step 56. The 284 training episodes include 11 final-answer format interventions.

## Result

Mean clean solves per 31 cases went from 14.5 to 17.75. In seed order (41001–41004), Base and epoch 2 scored 15 vs 19, 11 vs 17, 16 vs 15, 16 vs 20. Across all attempts, the difference was +10.5 percentage points. Across the four seeds the paired 95% t interval for the mean difference was -4.8 to +25.8 points.

The comparison uses RecallBench v3.1 Transfer-31, worlds 7441–7445, temperature 1, reasoning off and a 65536-token context. We used three RTX 5090s and four RTX 4090s. The training seed was 2042.

## How to reproduce

1. Download the pinned base model and submitted adapter, then fold the LoRA weights into a standalone vLLM directory:

```bash
hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir ./Inkling-2-Mini
hf download kdcyberdude/dejaweb-inkling-2-mini-grpo-ep2 --local-dir ./adapter
OPENBLAS_NUM_THREADS=2 python recall_agent/recall_agent/train/fold.py ./Inkling-2-Mini ./adapter ./folded-step56
```

2. Serve Base (`./Inkling-2-Mini`) or the folded adapter (`./folded-step56`) on any single GPU with >=32 GB VRAM (e.g. H100, H200, B200, RTX 6000 PRO, or RTX 5090) using GPU index `0` (or `0,1` for two GPUs):

```bash
bash runs/submission/serve.sh ./folded-step56 0
```

3. Run the evaluation command against the served model (`eval.sh` installs its isolated evaluation environment automatically on first run; pass `--seeds 41001 41002 41003 41004` to reproduce all four runs):

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000
bash runs/submission/eval.sh --model mini --seeds 41001
```

For full training reproduction, download the training dataset to `./dataset` and run from the repository root (see [training recipe](../runs/submission/recipe/README.txt) for single-GPU and multi-GPU H100/H200/B200/RTX 6000 PRO settings):

```bash
hf download --repo-type dataset kdcyberdude/dejaweb-recallbench-grpo-v2 --local-dir ./dataset
PYTHONPATH=.:recall_agent python runs/submission/recipe/grpo_local_7gpu_train.py runs/submission/recipe/train.yaml --stop-after-step 56
```

## What it builds on

We used [Pi 1.8.0](https://www.npmjs.com/package/@earendil-works/pi-coding-agent/v/1.8.0) as the evaluation harness. The extension and Browser Recall are our own work. The setup guide lists the model and runtime dependencies.

## What changed in the browser

Mean browser actions fell from 20.6 to 10.0. Mean tool calls fell from 56.4 to 49.3 while direct fetch attempts rose from 223.7 to 250.4. On the 47 pairs both solved, the adapter used more tools. This comparison estimates the effect of the checkpoint with Recall available in both arms.

## Limits

Historical base failures influenced selection of the 12 held-out workflows. We revised the run plan while earlier results were visible. In 21 of 124 pairs, GPU configurations differed. See the [paired analysis](../runs/submission/evidence/report.txt) for full details.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kdcyberdude, 2026-12-04 (extended cutoff Dec 13, 2026, 11:59 PM PT. Lead confirmed on 2026-12-12 that the halo-competition App is installed on both repositories under “Only select repositories”)
