# Redesign proposal: test and train the agent the way it will really be used

Status: for the owner's review, 2026-12-04. Nothing here has been run; no GPU or eval spend until approved.
Sources: ops/audit/env-metrics-proposal.md (design study, 25 citations), research/cua-setups.md (proven
browser-agent setups, sources per claim), ops/audit/*.md (trace audits), ops/codex/*.result.md (independent reviews).

## Why change

- Our "with recordings" test is easier than real life. The agent is handed ~36 tidy recordings, each labelled with
  the task it came from, so finding the right one is almost guaranteed (97-100%). Real use: gigabytes of mixed
  history, sessions that expire, recordings for slightly different actions, pages that changed.
- Training and testing use a stand-in recorder, not browser-recall.
- The agent sees pages through a text format we wrote ourselves; several bugs were in it, and on real pages it
  silently drops content.
- Our headline numbers (cold/warm, fast success) don't match the claim we want to make: the trained model gets real
  chores done with fewer tool calls, fewer tokens and less time, at equal or better success.

## The proposal

### 1. How the agent sees and acts (follow the standard)
- Page view: Playwright's built-in accessibility outline (`aria_snapshot`, the format Playwright MCP gives Claude,
  Codex and other agents), with element ids to click/type, capped with an explicit "cut here, read narrower"
  notice. Screenshots only on request at 1280x800 (Mini can read images: 640 tokens each).
- Tools: Playwright MCP's names (navigate, click, type, select_option, press_key, snapshot, ...) plus ours:
  recall lookup/replay, python, done.
- Why: it is the most widely used text format, matches what published agents use, and the same layer can drive the
  real browser in the demo. Evidence says text views match or beat screenshots on web tasks for current models.
  Cost: training data must be re-collected (it must be anyway, see 2).
- Not published anywhere: a browser setup or agent sampling settings for Inkling 2 Mini. We use the model's
  defaults (temperature 1.0) and its own reasoning format, and keep earlier reasoning as its chat format expects,
  within the 32k window.

### 2. The recordings (use browser-recall's real format at realistic size)
- Build each test history as a timeline of simulated browsing days on the 5 sites plus third-party noise, stored in
  browser-recall's own database schema. Recordings are labelled by what was clicked and the page title, never by
  the task wording. The same code then reads the owner's real browser-recall database in the demo.
- Each task gets one history situation, drawn from a fixed, published mix the model never sees: nothing recorded,
  partly recorded, exactly recorded (other values), a related action recorded, recording out of date (site changed),
  logged out (must log in again), the agent's own earlier run.
- Sizes: small (~100 MB) for training, medium (1-5 GB, "days of use") for the test, large (10-50 GB) only for a
  lookup speed check.
- Lookup: filter by site and recency, then keyword search (SQLite FTS5/BM25), adding embeddings only if lookup
  misses the right request more than ~10% of the time. Lookup accuracy is reported on its own.
- Real network delay is added to the practice sites (they answer in ~1 ms, which flatters clicking and replay alike).

### 3. What we measure (one test, no cold/warm split)
- Per task, base vs ours on the same tasks, 3 seeds: success; reliability (solved on all 3 seeds); time split into
  model time and tool time; turns; tool calls; tokens including reasoning; one combined "success weighted by time"
  score (a standard formula from navigation benchmarks) replacing fast success.
- Results per history situation are shown too, so a reader can re-weight the mix.
- Paired statistics (same tasks for both models) with confidence intervals.
- Grading stays a check of the site's database (exact, cheap, as WebArena-Verified). No AI judge in the reward; an
  AI judge only for free-text answers in the live demo if needed.
- An extra test mode: 5-10 related tasks in a row on one growing history, to show the cache filling itself.

### 4. Training
- Reward: success counts most; among successes, less estimated time (turns, tokens incl. reasoning, tool time) scores
  higher; a failure gets no speed credit (so a fast wrong answer never wins); small partial credit only for clean
  partial progress.
- 8 attempts per task (raises the share of tasks with mixed outcomes from ~59% to ~83%).
- Give later turns their own credit (branching groups at the first turn where attempts differ) — round 1 only
  changed the first turn.
- Practice runs and scoring on the owner's 5090s (free); only training on a rented B200 (~1 h, ~$8 per round).
- Halo only supports offline GRPO for this model, so learning is shown per round: reward on fresh practice runs and
  on a fixed practice slice after every round.

### 5. New small task families
Logged-out session (log in again with test credentials), a site that authenticates with a token (like LinkedIn/X),
a CAPTCHA/2FA stand-in where the correct move is to stop and hand over to the owner, and more two-site chores in
training (today there are none).

## Decisions for the owner
1. Approve the redesign (1-5), or pick parts.
2. Real-use recording in your everyday Brave: browser-recall connects through remote debugging, which shows an
   "Allow remote debugging?" prompt per connection in everyday Brave, so it cannot run unattended. Options: the
   browser extension records instead (works unattended), or you accept the prompt when you start a session.
3. History mix weights: we would calibrate them from counts only (no contents) on your real browser-recall
   database, if you allow it.

## Plan and cost if approved (Dec 5-13)
- Dec 5-7: build page view + tools, history generator in browser-recall's format, store situations, latency, new
  task families, metrics; tests and an independent Codex review after each piece. No GPU.
- Dec 7-8 (5090s): small base-model check of the new setup, then practice runs.
- Dec 8-11: 2-3 training rounds (B200, ~$8 each), each checked on the fixed practice slice and studied from traces.
- Dec 11-12: final 3-seed test, base vs ours, on the 5090s; write-up; demo.
- Risks: 5090 access date; only 2-3 training rounds fit; the judges' sandbox must build the test history within its
  setup limits; some cited figures come from abstracts and must be checked before the write-up.
