Task: independent re-review of a fix pass on a web-agent benchmark and its agent harness. Read-only: do not edit any
file. Your final message is the report.

Repository: /Users/kd/Desktop/proj/halo/recall_agent. Earlier you (Codex) reviewed task generation and grading and
reported 12 defects: /Users/kd/Desktop/proj/halo/ops/codex/review-grading.result.md. Three trace audits found more:
/Users/kd/Desktop/proj/halo/ops/audit/failures-dev4.md, speed-par.md, behaviour.md. Two agents then changed:
- recall_agent/tasks/v2.py, tasks/generate.py, tasks/grade.py, eval.py (graders, sibling choice, dedup by goal, par,
  episode end classes), new tests tests/test_tasks_v2_grading.py; record_library now records on another seed.
- recall_agent/harness/browser.py, replay.py, recorder.py, agent.py, tools.py and recall_agent/sites/* (flash
  notices in snapshots and replays, aria-pressed vote state, dropdown options up to 60, row/field structure in text,
  compaction never digests unseen tool results, reasoning_content kept in history, select-value validation in
  replay, prompt rules 1 and 4), new tests tests/test_harness_audit.py.
- recall_agent/datagen/build_grpo.py (flat failure reward, fast bonus, par from eval.par_turns).

Check:
1. Is each of your 12 findings actually fixed? Re-run your original repros where possible; say fixed / partly / not.
2. Did the fixes introduce new defects: graders now too lenient or too strict (try adversarial answers: hedged,
   negated, multiple numbers, lists with extra or near-miss names, success claims on infeasible tasks), changed
   v0/v1 behaviour, broken determinism, train/test leakage via siblings or the library, harness regressions (e.g.
   notice lines leaking hidden info the user would not see in a real browser, compaction no longer bounding context,
   reasoning sent back in a format the model's chat template or vLLM does not accept)?
3. Anything in the agent's observations or tools that differs from what a real browser shows a person, i.e. hints
   the agent gets in our environment but would not get on a real site.
For each finding: file:line, concrete failing example, severity, minimal fix. Verify claims with read-only Python
(cd recall_agent && uv run python -c ...) where you can. Under ~1,200 words.
