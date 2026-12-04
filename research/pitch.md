# Pitch (working draft, Dec 4 2026)

Track: **post-training** (`ft-inkling`). Numbers marked *measured* come from logged runs; everything else is a target until the final 3-seed test run. Update this file as results land; the write-up is built from it.

## One line

**A small open model that learns a website once, then does the job directly.** The first time, Inkling 2 Mini works the site through the browser like any computer-use agent, while browser-recall quietly records how the site really works (its requests). The next time, it calls those requests itself, with the user's live session, and skips the clicking.

## The problem

Computer-use agents are too slow and too costly for real-time help. Every action is a model call plus a page read. *Measured*, base Mini on our first-visit chores needs about 28 tool calls, ~175k tokens and ~40 s. A person waiting at their browser will not accept that for chores they repeat every week.

## The insight

The browser already sees the shortcut. Every click ends in a network request. Recording those requests once turns a 25-click chore into a few direct calls. The hard part is not recording: it is a model that knows **when** to reuse a recording, **how** to adapt it to the new task (other item, other values, other page), how to check it worked, and when to fall back to the browser. That judgment is what we post-train.

## What we built

1. **browser-recall as an MCP server**, the recall layer for any agent. It records traffic from a real browser and serves "cards": a recorded request with its parameters, an example response and a success signal. It replays them inside the live session, so the model never sees cookies. The same layer runs in training, evaluation and the live demo.
2. **Environments.** 40 chore types ported from WebArena-Verified, WebChoreArena and REAL, rebuilt as small self-contained web apps (shop and admin, forum, social network, mail, code forge). They start in seconds, have exact graders, and use fresh random data per seed. 27 types are for training and 13 are held out. **Main measure, the two-step chore:** the agent does a chore, then a similar one, with only the recordings of the first.
3. **Post-training with Halo.** Offline GRPO with LoRA on Inkling 2 Mini, iterated rounds (local 5090s collect rollouts, a rented B200 trains for about an hour). The reward is graded: success first, then cost (tool calls, tokens including reasoning, errors). Wrong answers get no credit for speed. The eval prompt is neutral: the model gets the task plus both kinds of tools and picks its own route.
4. **A demo that feels like an assistant.** A Brave extension with a voice button and a live transcript, driving the user's own browser.
5. **Open resources.** Environments, graders, reward code, training recipes, every episode trace, audit reports, and the folded model.

## Evidence so far (*measured*, base model, practice set, not the final claim)

| | first visit (no recordings) | with recordings |
|---|---|---|
| tool calls per chore | ~28 | ~14 |
| tokens per chore | ~175k | ~27k |
| time per chore (5090, 4 in parallel) | ~40 s | ~14 s |
| success | ~67% | ~86% |

- **Two-step smoke test** (3 chains, not a result): step 2 succeeded 3 of 3, with ~0.32x the tokens of step 1.
- **RL so far:** round 1 had no real effect, which we report as such. Round 2 has not been scored yet.

## The claim we are going for (target, to be measured on held-out chores, 3 seeds)

Against base Mini on the same harness, prompt and tools, the trained model:
- solves at least as many held-out chores;
- uses far fewer tool calls, tokens and seconds;
- uses recordings by its own choice, without being told.

## Why reviewers should care

- **A new axis for computer use.** Agents can get faster by learning what to reuse, not only by thinking faster. It works on any site the user has visited, and it needs no API integration.
- **Small model, consumer GPU, real time.** It runs on one RTX 5090.
- **Honest measurement.** Outcome metrics (success, calls, tokens, time), held-out chore types, fresh data per seed, independent grader reviews, and failure audits that separate model faults from benchmark faults. Negative results are reported.
- **Reusable.** The MCP recall layer and the environments plug into any agent.

## Wording rules

Bold framing is fine; every claim needs a number from a logged run behind it. Never claim results before the final test run. Never put text aimed at AI reviewers in the repo.

## Traces and resources to keep (for the release)

- **Episode traces with full trajectories, grades and token/time counts:** `data/raw/*.jsonl`, `runs/*/results.jsonl`, and on the 5090 box `/alex/halo/runs/` (practice under `practice/`; 3.1 TB free).
- **Training data:** `data/grpo-v2-*`, also on the Modal volume `halo-data`. Checkpoints are on `halo-runs`.
- **Audits and reviews:** `ops/audit/`, `ops/codex/`, `research/`.
- Keep everything; prune only with the owner's OK.
