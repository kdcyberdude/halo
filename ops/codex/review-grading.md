Task: independent correctness review of a web-agent benchmark's task generators and graders. Read-only: do not edit
any file. Your final message is the report.

Repository: /Users/kd/Desktop/proj/halo/recall_agent (Python). Key files:
- recall_agent/tasks/v2.py — RecallBench v2: 40 templates (26 train / 14 test) on 5 local Flask sites (shop, forge,
  forum, network, mail). Each template generates a task (intent text + params) from a seed, a feasible or infeasible
  instance, a distractor, and grades by diffing the site's SQLite DB after the episode (wanted writes done, no
  collateral writes) plus checking the agent's final answer for retrieve tasks / "impossible" reports.
- recall_agent/tasks/generate.py, recall_agent/tasks/__init__.py — generation, make_episode, grade, sibling.
- recall_agent/sites/*/ (app.py, seed.py, templates) — the sites the agent works on.
- tests/test_tasks_v2.py, tests/test_tasks_v2_chore.py, tests/test_sites_v2_chore.py — existing tests.
- runs/modal_dev4-base_train_s900/results.jsonl (one level up, ../runs/) — 208 real episodes with grade_detail,
  answer and trajectory, if you want to check graders against real agent behaviour.

Find real defects, ranked by impact on benchmark validity. Look especially for:
1. Grader false negatives: a correct agent outcome graded as failure (answer-format strictness, order, case,
   whitespace, numbers written as words, extra polite text, equivalent DB states such as a toggled-off-then-on row,
   writes the UI itself makes as a side effect e.g. timestamps, read markers, sessions, view counters).
2. Grader false positives: an incorrect outcome passing (substring matches that accept wrong answers, "impossible"
   detection triggered by ordinary text, collateral check missing tables).
3. Intent text that is ambiguous or does not determine the expected DB state, or that leaks the answer.
4. Infeasible instances that are actually feasible (or vice versa), and distractors that the intent arguably covers.
5. Train/test leakage: test templates sharing generators, data or exact intents with train ones.
6. Non-determinism: the same seed producing different tasks or DB states.
For each finding give: file:line, a concrete failing example (template id, seed, what the agent does, what the grader
says), severity (high/medium/low), and the minimal fix. Say plainly when something looked suspicious but you
verified it is fine. You may run read-only Python (cd recall_agent && uv run python -c ...) and pytest to verify
claims; prefer verified findings over speculation. Keep the report under ~1,500 words.
