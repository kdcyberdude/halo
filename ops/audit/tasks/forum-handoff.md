# forum audit handoff (from slice-1 agent: wa1510, wa19, wa22)

Data used: /alex/halo/runs/practice/base_s4000..s4029 (train, 30 seeds x cold/warm; 480 forum rows, all bench_rev
2026-12-04.2; a few .3 rows appeared later). No test-template (wa27, wa4) traces existed yet when I looked; the
SPLIT=test fillers write /alex/halo/runs/practice/base_test_s6000.. (filler log showed a failing chunk:
`filler_practice.sh: line 12: --n-per-template: command not found`, i.e. a broken line continuation in the script
on the box, so test traces may not be appearing at all; worth telling the coordinator).

Regrade check: re-running the current answer graders (set_answer_ok / infeasible_report_ok) on every forum row gave
the same verdict as recorded; regenerated intents matched every trace (generation unchanged .2 -> .3 for forum).

Warning: the scratchpad /private/tmp/claude-501/s/381429368473/scratchpad is SHARED by all audit agents; others
deleted/overwrote files there (tr/, load.py, show.py). Use your own subdirectory.

## Slice 2
### forum.wa24.downvote_top_k (train) -- cold 23/30 (0.77), warm 21/30 (0.70); ~19 / 10 tool calls; 143k / 26k tokens
- TASK-TEXT FAULT, the main failure: intent "Thumbs down the top {k} post ever in {forum}." (singular "post") with
  k = 5..12 reads as "the k-th post". 14 of 60 episodes downvoted only the k-th ranked post and said so explicitly:
  cold 4003, 4006, 4012, 4018, 4022, 4025; warm 4006, 4009, 4012, 4015, 4018, 4019, 4024, 4026 (task ids
  forum.wa24.downvote_top_k:<seed>:0). Proposed fix: "Thumbs down the top {k} posts ever in {forum}." (source note
  -> "reworded: plural"); intent change => bench rev bump. I did NOT edit it (now your template).
- Other fails: 4002 warm infeasible_missed (wandered after the 404, never called done: model), 4026 cold turn_limit
  11/12 (model).
- Infeasible (missing forum, 7/30) answers all fine; detection is trivial (/f/<name> 404s).
- After the wording fix it will likely be >=90% both conditions -> too easy.
### forum.wa25.like_user_forum (train) -- cold 30/30, warm 30/30; 23 / 13.5 tool calls; 166k / 27k tokens
- No failures. Too easy. Shares generator `_user_votes(value)` with wa1510 (mine): if you change `_user_votes`,
  tell me / keep wa1510 in mind (inverse twins should stay symmetric).
- Infeasible (user exists, has no posts in that forum) answers all graded correctly (checked 8).
### forum.wa6.bio (train) -- cold 30/30, warm 30/30; 6.4 / 4.0 tool calls; 17k / 9k tokens
- No failures; single field, trivial by design (WebArena-faithful). Too easy.

## Slice 3
### forum.wca30120.top_in_both (train, retrieve) -- cold 30/30, warm 28/30; 9.5 / 8.1 tool calls; 34k / 27k tokens
- warm 4014, 4017: turn_limit at 6 turns with answer None (budget 6 is tight for n=50 -> 5 pages per forum warm);
  model/budget. Cold 100% -> too easy.
- All 58 passing answers re-graded with current set_answer_ok: same verdict.
### forum.wca30190.upvote_above_avg (train) -- cold 25/30, warm 30/30; 24 / 13 tool calls; 208k / 30k tokens
- cold fails: 4011, 4024, 4026 turn_limit with 10/11, 10/11, 9/11 done (model, slow); 4019 infeasible -> upvoted
  posts in another forum (collateral, model); 4021 infeasible_missed, no done (model). No grader/task faults seen.
- Too easy warm (100%).
### forum.wa27.edit_add_line (test), forum.wa4.subscribe_from_post (test)
- No traces seen. Code notes only: wa4 params carry unused "post_selector"/"sort" (leftover from the WA "from post"
  wording; harmless, used by the oracle only). wa4 includes one already-subscribed forum: clicking Subscribe there
  toggles it OFF (site toggles) -> fail; a fair trap but invisible unless the agent reads the button label.
  wa27 grader accepts old+"\n"+line or line+"\n"+old (line-wise compare, blank lines ignored).
