# Chore-type audit brief (shared by all 10 audit agents)

Goal: every RecallBench v2 chore type (template) is correct, unambiguous, fairly graded and of useful difficulty. This is the owner's top priority. Ten agents each audit a slice of templates in parallel.

## Context
- Code: /Users/kd/Desktop/proj/halo/recall_agent (Python; `uv run`; tests `uv run pytest -q tests/<file>`). Templates, generators, graders: recall_agent/tasks/v2.py (+ generate.py, templates.py). Site apps: recall_agent/sites/<site>/. Harness: recall_agent/harness/ (do not edit). Notes: /Users/kd/Desktop/proj/halo/research/recallbench-v2.md. Earlier audits: ops/audit/{failures-dev4.md,behaviour.md,speed-par.md}; Codex reviews ops/codex/*.result.md.
- Traces (JSONL rows with full `trajectory`, `answer`, `grade_detail`, `end`, token/tool counts, `bench_rev`, `condition`: cold = no recordings, warm = with recordings), on the GPU box via `ssh -o BatchMode=yes kd@gpus`, under /alex/halo/runs/practice/: `base_s4000..` (train templates; base Inkling 2 Mini, temp 1.0; bench_rev "2026-12-04.3" rows use the newest graders, ".2" rows predate the latest grader fixes) and `base_test_s6000..` (test templates on non-frozen seeds, growing every few minutes). Also /alex/halo/runs/audit/ (other agents' reruns) and local /Users/kd/Desktop/proj/halo/data/raw/mini_v2-r2.jsonl (older harness). Copy what you need to your scratchpad with scp; never modify files on the box. Never `pkill`/`pgrep -f` a pattern that also appears in your own ssh command line.
- Extra runs on the box's 5090s (free): `ssh kd@gpus "python3 /alex/halo/gpubox/gq.py add --prio 5 --gpu any audit-<slice>-N 'cd /alex/halo/recall_agent && OPENAI_API_KEY=x ~/.local/bin/uv run python -m recall_agent.eval --base-url \$BASE_URL --model mini --seed S --split train|test --version 2 --templates T1,T2 --n-per-template 1 --condition both --temperature 1.0 --concurrency 4 --out /alex/halo/runs/audit/<slice>_<label>'"`; check with `gq.py ls` / `gq.py log ID`. The box runs code synced from this machine; don't rsync yourself, ask for a re-sync in your report. Seeds: train >= 4000, test >= 6000. NEVER use seeds 1001-1003 (frozen final-test seeds); never change which templates are train vs test.

## Per template, check
1. Task text: realistic, unambiguous, says exactly what counts as done; infeasible variants truly infeasible and answerable.
2. Grader: accepts every correct answer/end state (paraphrases, formats, orderings), rejects wrong ones and collateral damage. Test it against real answers from traces.
3. Generator: valid across many non-frozen seeds (no degenerate/duplicate/impossible instances); sibling/library instances sensible for the warm condition; no leaks from sibling to target.
4. Site: supports the task as described; nothing hidden or broken.
5. Failures: label every failed episode model / grader / task-text / site / harness fault, one line + trace id. Sample successes for false passes.
6. Difficulty: success, tool calls, tokens per template per condition, and spread across seeds. Owner wants base success around 50%; the eval prompt will soon become neutral (strategy hints removed), likely lowering success. Flag too-easy (>=85% both conditions) and broken-hard (<=15%); propose concrete, natural changes (more targets, filters, pagination, dependencies).

## What you may change
- Clear correctness bugs in YOUR templates' own code in tasks/v2.py and in sites/<site>/. Other agents edit the same files: re-read right before every edit, keep edits minimal and local. Do NOT edit shared grader helpers (used by several templates), harness/, chain.py, eval.py, datagen/: put exact proposed diffs in your report.
- Tests: a new file tests/test_audit_<slice>.py only.
- Difficulty: propose with a concrete design; implement only if small and clearly safe, and say so.
- If task text or grading meaning changes, say so (the benchmark revision is bumped centrally).

## Deliverable
ops/audit/tasks/<slice>.md: one table row per template (id, split, n cold/warm, success cold/warm, mean tool calls, mean tokens, failure classes, verdict ok/fixed/needs change), per-template notes (issues with trace ids, fixes with file:line, proposals), proposed shared-code changes. Run your tests plus `uv run pytest -q tests/test_tasks_v2_grading.py tests/test_tasks_v2.py`. Report back in <=15 lines.

## Scratch files
All agents share one scratchpad. Use ONLY your own subfolder: /private/tmp/claude-501/s/381429368473/scratchpad/<slice>/ . Never delete or overwrite anything outside it.
