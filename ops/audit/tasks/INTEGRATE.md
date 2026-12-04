# Coordinator integration list (central changes after the 10 audits)
- [ ] Bump BENCH_REV (wa24 wording changed by forum2 → generation fingerprint changed; test_bench_rev_pins_generation fails until bumped). Update runs/recallbench_v2_freeze.json (bench_rev + sites sha) too.
- [ ] Shared `_INFEASIBLE_RE` (forum.md has diff): accept "hasn't posted anything in Y", "never submitted", "has 0 posts", "is not one of the forums". Matters once prompt is neutral.
- [ ] Difficulty proposals (intent changes) — decide centrally after neutral-prompt baseline: wa1510/wa25 "since {date}"; wa22 "newest k with no comments" / larger k; wa19 forums count/budget.
- [ ] Grader edge cases from Codex-fix agent: "(user), ..." bracketed first name passes; list ending with "Done." fails; city-only "Porto does not exist" passes invite_role_city.
- [ ] Difficulty (forum2): wa24 widen k to 8..20 (_ranked lo=8, hi=20) after neutral-prompt baseline; wa25 too easy (100/100), no 2-forum variant possible; wa6 keep as short template.
- [ ] Re-sync box after BENCH_REV bump (wa24 wording "top {k} posts").
- [x] wa298 owner-name false fails: applied forge.md diff (_OWNER_AFTER_RE/_OWNER_BEFORE_RE) in v2.py; xfails removed; BENCH_REV → 2026-12-04.4 (fp 450d74efeb8fba6d); box synced 21:52.
- [ ] Shared set_answer_ok false fails (shop-handoff): wa368 "others" trips hedge check (4011), trailing "Total: 10 SKUs" (4018), bracketed boundary SKUs (4012).
- [ ] DESIGN: free-text answer parsing keeps producing false passes/fails. Proven fix = WebArena-Verified-style structured `done` (status success|infeasible + typed answer: list[str] / number / text). Fold into the tool redesign (needs owner OK on design).
- [ ] shop difficulty: cancel_low_stock cold 0% (3-7 orders needs test_tasks_v2_chore.py:100 bounds change, or category filter); wa257 too easy (exclude grand total > $T); wa284 warm too easy; wa280 rerun queued (seed 4100 x20).
- [ ] forge difficulty proposals (forge.md): staff label/milestone filter; wa293 already-member invitees + re-invite error; wa298 "no open issue assigned" + infeasible; wa328 dedup + typo "respositories"; wa330 more targets.
- [x] shop2 set-grader fix applied (others/total/digits); wa742 tie rounding (shop2); BENCH_REV .5 (grading only); synced.
- [x] Box browser-recall stale (cards.js regex) broke warm library recording on some seeds → resynced 22:10; runs/gpubox/sync.sh now syncs both repos. forge2 warm reruns queued (6701,6702,6705,6707,6708).
- [ ] forge2 difficulty: assign_to_author only Developer/Maintainer openers; star_top 8-15 spanning pages + pre-starred traps.
- [x] _INFEASIBLE_RE: forum + mail phrasings ("hasn't posted", "never submitted", "has 0", "not one of the", "contains no", "0 results", "No Cartwheel emails") applied; network verify notice quoted (mail agent) → BENCH_REV .6 (grading/site only).
- [ ] mail difficulty: delete_brand archived emails; snooze_label unread/date filter; otp.verify lock after 3 wrong codes; otp_batch warm 8-turn limit.
- [ ] DESIGN: warm budget is 1/3 of cold (8 vs 24) — an artificial cold/warm split the owner rejected. In chain mode both steps get the same budget; use equal budgets in single mode too (or drop single-mode warm from headline).
- [ ] Stale "seeds < 2000" comments in eval.py/generate.py.
- [x] shop3: local wa240/wa246 infeasible fixes; shared asserted_number bracket breakdown, _SUCCESS_RE read-quantifiers, _INFEASIBLE_RE "has not X any"/"0"/returns → BENCH_REV .7 (grading only).
- [ ] shop3 difficulty: wa288 count within one category; wa240 open orders still shipping to old city; wa246 two authors; process_returns budget 12 or cap 9 targets.
- [x] network: connect_n/cofounders local fixes; shared "verified" = write only for OTP templates; none exceed/surpass → BENCH_REV .8.
- [ ] network difficulty: follow_companies too easy (follow/unfollow clean-up or threshold on company page); role_outreach pick companies by industry+followers; connect_n warm budget.
- [ ] Harness proposals (network): keep short text excerpt in digests of small pages; show "step k of N" to the model.

## Owner rule (Dec 4, 22:40 IST): fix only grader/rubric/solver correctness and genuine ambiguity; never ease a task
- REVERTED: network verify notice quoting (site change that only helped recall replays). The real defect is the replay success check (recall layer: Python replay.signal_ok + browser-recall recall-replay.js) rejecting a correct "Verified: <other purpose>" — fix it there (e.g. use the flash success/error class, purpose as a variable slot). tests/test_audit_mail.py test is xfail(strict) until then.
- KEPT (grader accepted wrong/rejected right, or task text was genuinely ambiguous): all 11 grader fixes; wa24 "top k posts" (grammar); wa280 "latest order date" (site order numbers don't follow dates, so "most recent" had two readings); forum post line breaks (site rendered saved text wrongly, real Postmill shows them).
- REJECTED (easing proposals): smaller target counts, bigger step budgets, fewer forums, "call done now" nudges.
- NEW per-template requirements: (a) the oracle solver completes every instance within the step budget (solvable); (b) bypass tests fail: done without acting, acting on all candidates, partial work, a confident wrong answer; (c) base success ≤ ~50% under the neutral prompt; (d) difficulty tier per instance (targets/pages/filters) for an RL curriculum.
- [x] Equal step budgets: warm now gets the cold budget (3x budget_turns) in eval.py; chain already did.

## Tiers integration (after all 4 tier agents)
- [ ] netmail tiers done (tiers-netmail.md, 72 tests). Defaults: follow_companies 3, others 2. Override: NETMAIL_TIER_OVERRIDE / RECALLBENCH_TIER env.
- [ ] Unify shop/netmail/forum/forge tier helpers into one (one override mechanism, one env var).
- [ ] eval rows record params.tier; summary breaks down by tier.
- [ ] Bump BENCH_REV + fingerprint after all tier edits; full suite green; sync box.
- [ ] Per-tier budgets proposed (netmail): tier-1 budgets < 2x ideal for some (connect_n 8 vs 5 warm-ideal) — decide with neutral baseline.
- [ ] forge tiers done (tiers-forge.md; 105 tests). Defaults tier 3: wa330, wa298, wa354, assign_to_author; else 2. Tier 1 byte-identical. Open: _leak_keys compare forge issues by (project id, issue number) if the sibling-leak test flakes.
- [ ] shop tiers done (tiers-shop.md; 99+46 tests; tier1 fingerprint pinned). Defaults tier 3: wa257, wa368, wa742, wca10160, wa240, wa246, wa288; else 2. Open: per-tier budget diff in report; _INFEASIBLE_RE none-verbs add ship\w*|go\w*; 2 shared tests need tier-1 pin (diffs in report); wa240/wa287 fewer writes at T2-3 — confirm harder in baseline.
- [x] forum tiers done (tiers-forum.md; 118 tests; oracle 320/320 at T2-3). Defaults tier 3: wa25, wa1510, wa24, wa22, wa4, wa6, wca30120; else 2.
- [x] Tiers integrated: one `_pick_tier` + global `TIER_OVERRIDE` + `tier_of(tid)` in v2.py (site dicts kept for tests); eval rows carry `tier`, summary groups by_condition[cond]["tier1".."tier3"]. BENCH_REV 2026-12-04.10 = d9163b1601b4f307 (same as before the helper refactor: generation unchanged).
- [ ] Open from tier reports: per-tier par/budget (decide from baseline: count end=max_turns per template×tier); forum infeasible "since" reports ignoring the date accepted; wa6 T3 ideal 6 vs budget 4 (inside 12).
- [x] Full suite after tiers: 1796 passed, 2 failed. test_pi_harness CSRF test was order-dependent (shared ORDERS): fixed. test_recall_mcp parity: card forge-24701c "milestone" required true (py) vs false (js) since forge T3 milestone filter → sent to browser-recall agent.
- [x] Baseline queued 19:33 UTC: 18 jobs (tiers 1-3 × train/test × seeds 7000-7002, n=2/template, cold+warm, pi v3, temp 1.0) → /alex/halo/runs/baseline_tiers/.
- [ ] pi: switch from our MCP-wrapping extension to pi's built-in MCP (mcp.json, exposure "direct"; tools named mcp__<server>__<tool>; built-in 20 KB truncation). Keep only `done` + result cap in the extension; move the facts into the MCP tool descriptions / server instructions. Send to the pi agent after its limit resets (21:20 UTC).
- [ ] Box auto-resume: gq.py boot + gpubox/boot.sh written; install `@reboot` crontab when the box is back; first boot run by hand.
- [ ] pi: --pi-screenshots on by default for practice runs, keep only the newest image in context; drop before training if rarely called (research/browser-control-modality.md).
