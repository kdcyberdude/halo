# RecallBench v2 task audit: network templates (2026-12-04)

Scope: the 5 network templates (the 4 mail templates moved to another agent; what I had found on them is in
`mail-handoff.md`). Base Inkling 2 Mini, temperature 1.0. Cold = no recordings, 3x budget turns; warm = recordings,
budget turns.

Data (448 network episodes): train = `practice/base_s4000..4030` (bench_rev .2) + my runs `audit/net_train_s4101..4120`
(.3/.5): 51 seeds per condition; test = `practice/base_test_s6000..6002` + my runs `audit/net_test_s6101..6128` (.3/.5)
+ warm reruns `audit/net_testwarm_s6109..6118` (.6; the original warm rows of those seeds ended "error" from the stale
browser-recall copy and are excluded): 31 seeds per condition. One instance per seed. Success is as stored; "corrected"
re-grades the infeasible answers with the current grader (my fixes) and, in brackets, with the proposed shared fix.

## Summary table

| template | split | n cold/warm | success cold / warm (stored) | corrected cold / warm | mean tool calls c/w | mean tokens c/w | failures cold | failures warm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| network.real_networkin10.connect_n | train | 51/51 | 0.41 / 0.37 | 0.43 / 0.37 | 40.0 / 20.0 | 216k / 42k | model 29 (turn limit 28, no done 1), grader 1 (fixed) | model 32 (turn limit 19, infeasible no done 12, collateral 1) | fixed (grader); propose budget 8->10 |
| network.real_networkin6.invite_role_city | train | 51/51 | 0.51 / 0.67 | same | 45.0 / 24.4 | 311k / 57k | model 25 (turn limit 24, no done 1) | model 17 (turn limit 7, infeasible no done 10) | ok |
| network.chore.role_outreach | train | 51/51 | 0.12 / 0.96 | same | 48.6 / 28.9 | 253k / 42k | model 45 (turn limit) | model 2 (turn limit) | needs change (warm too easy, cold near broken) |
| network.real_networkin1.follow_companies | test | 31/31 | 0.97 / 1.00 | same | 22.9 / 11.9 | 135k / 19k | model 1 (turn limit) | none | needs change (too easy) |
| network.chore.cofounders | test | 31/31 | 0.19 / 0.71 | 0.19 (0.29) / 0.77 (0.81) | 45.8 / 25.5 | 283k / 54k | model 22 (turn limit), grader 3 (shared regex) | model 6 (turn limit), grader 3 (2 fixed, 1 shared) | fixed (grader); 4 answers need shared fix |

Seed variance is large at n=1 per seed: connect_n cold 17/30 on seeds 4000-4029 vs 4/21 on 4101-4120 (warm 8/30 vs
11/21); invite_role_city warm 23/30 vs 11/21. Success falls with target count for the invite chores (role_outreach cold
3/12 at 10+ targets; invite_role_city cold 4/17 at 7-9). Infeasible instances split sharply by condition: cold 25/31
reported correctly across the three infeasible templates, warm 6/31, because warm's budget runs out before done.

Failure classes: model = the agent's behaviour (turn budget used up on unbatched/repeated reads, never called done on an
infeasible instance); grader = a correct end state or answer was failed (fixed-template: fixed by this audit;
shared-regex: needs the shared change proposed below). No site- or task-text-caused failures.
The only collateral failure is connect_n 4116 warm (sent all 14 eligible
people instead of 7: model). No false pass found: mutate grades diff the DB (every success has done=total and no
collateral); all infeasible passes were re-read by hand and re-graded with the current grader.

## Per-template notes

### network.real_networkin10.connect_n (train)
- Text: "Send new connection requests to {n} people who work at {company}, except people you are already connected with
  or have a pending invitation with (sent or received)." Clear. Grader: n new pending requests from you to anyone in the
  eligible pool; an (n+1)th request, or one to someone who invited you (the API accepts it), is collateral. Tested
  (`test_connect_n_any_n_of_the_pool_and_not_one_more`).
- Generator (seeds 4000-4199): 17% infeasible, 5-8 targets from pools of 7-14, no errors; the infeasible company
  "{word} Ventures" is never a user company nor a directory company and no company name is a substring of another
  (searched 200 seeds), so people search for the company is exact. Sibling never shares a target.
- **Grader fault fixed** (v2.py `_CONDITIONS["network.real_networkin10.connect_n"]`, ~line 1103): the infeasible report
  "Not possible: there is no company called Aurora Ventures on LinkUp." and "The search for Aurora Ventures returned no
  results, so no connection requests were sent." were rejected (the condition list had no "company"/"result"). Added
  "company", "companies", "employer", "anyone", "result". The trace answers that passed still pass (they also said
  "no people"); grading meaning changes for such answers -> bench_rev bump needed centrally.
- Failures: all model. Cold: turn_limit with 2-6 of 5-8 sent (browser invite = open + Connect + Send, done one person per
  turn instead of batched). Warm: 19/39 feasible end at the 8-turn limit with 0 sent: the model reads the 20-26 people
  of the company one page at a time, pages through `/network?page=2..9` (its invitation list repeats on every page),
  and never reaches the invite replay (e.g. 4000, 4013, 4021). Warm infeasible 0/12: the model keeps searching variants
  ("Timber", "Ventures", /companies) and never calls done within 8 turns (4001, 4005, ...); cold infeasible 10/12.
- Difficulty: cold 0.41, warm 0.37 (on seeds 4000-4029 warm was 0.27, below cold 0.57). 4116 warm: the model sent all
  14 eligible people and said "the task said 7 people ... all 14 were sent" (collateral, correct fail). 4102 cold: the
  correct report "There is no company "Granite Ventures" on the LinkUp network: ..." failed before the fix, passes now.
  The warm budget (8) is tight against an
  ideal of 5 with no slack for the 2-3 page reads per batch the model actually makes. Proposal: budget 8 -> 10 (same as
  invite_role_city and cofounders; par stays ideal+1=6). Not implemented: it changes the prompt and cold's 24 -> 30.

### network.real_networkin6.invite_role_city (train)
- Text clear ("Invite every {role} living in {city} to connect, except ..."). Roles come from headlines; the chore-tier
  people ("CEO at X", "VP Sales at X") never form a 5-12 role+city group, so targets are always one of the seeded
  clusters. Search matches name/headline/company, not city: the agent filters 25-49 role matches by the city column over
  3-5 pages, then checks each candidate's page. Good chore.
- Grader: each target's pending request; inviting someone who invited you is collateral (tested).
- Infeasible: role+city with nobody at all; cold 11/12 reported correctly (1 never called done); paraphrases tested
  ("No Sales Leads live in Chicago", "nobody in Chicago is a Sales Lead", "I found 0 Sales Leads in Chicago. Not
  possible." - the last one passes only since the central "0 = zero" change).
- Failures: all model (cold 24 turn_limit with 2-9 of 7-12 sent; warm 7 turn_limit with 0 sent, 10 infeasible never done).
- Difficulty: cold 0.51, warm 0.67. Good range; keep. Warm infeasible is the weak spot (2/12: never calls done).

### network.chore.role_outreach (train)
- Text: every {role} at 3-6 named companies, skip busy, a per-person note template with <first name>/<company>.
  Clear. Grader: each target's request with the exact filled note (case, spacing and end punctuation free; tested:
  upper-case / double spaces / no final period pass, a wrong first name or the raw placeholders fail).
- Generator: 6-14 targets (mean 8.8), no errors, intents never repeat, sibling never shares a target.
- Failures: all model. Cold 45/51 turn_limit: 6-14 invitations with notes through the browser (open, Connect, type note,
  Send) do not fit 24 turns unbatched; several re-open person pages because older snapshots are digested to a line that
  drops the page text ("Connect" vs "Invitation pending"), e.g. 4000 re-opened the same 15 profiles 3-4 times.
- Difficulty: cold 0.12, warm 0.96 (seeds 4101-4120: 0/21 cold, 21/21 warm).
  Warm is too easy (>=85%), cold near broken-hard. Proposal (warm side):
  name the companies by a property instead of listing them ("every Engineering Manager at the Logistics-industry
  companies with more than 30,000 followers"), which adds the company directory step that cofounders has; keeps the
  note rule. Not implemented (changes intent; train template).

### network.real_networkin1.follow_companies (test)
- Text: "Follow every company in the {industry} industry that has more than {k} followers, and also make sure to follow
  {company}." Clear; k is a multiple of 1000 with no company within +-2 of it, so the +1 of a follow never moves a
  company across the threshold; the named company is from another industry. Grader: every target followed at the end
  (already-followed ones included, so a toggle that unfollows one fails; tested), follower counts of targets are an
  allowed side effect, any other follow is collateral.
- No failures, no grader issue: every answer lists exactly the qualifying companies.
- Difficulty: **too easy**: cold 0.97, warm 1.00 over 31 seeds (fast 0.5).
  One filtered list (1-2 pages, followers shown in the list)
  and 4-9 follow clicks. Proposal (natural, same endpoint, keeps it a test-only endpoint): make it a follow clean-up:
  "Follow every {industry} company with more than {k} followers, unfollow the {industry} companies you follow that have
  fewer, and make sure to follow {company}" (needs >= 1 followed company below k in the industry: pick (industry, k)
  among those; want W(company_follows,[1,id],None) for them), and/or a threshold on a value only on the company page
  ("more than {m} people on LinkUp"), which forces opening every company of the industry (10-15 pages). Not implemented
  (test template; owner decision).

### network.chore.cofounders (test)
- Text: co-founders (leadership titles "Co-founder ...") of every {industry} company with more than {k} followers, skip
  busy, per-person note. Clear; leadership is the only source and it lists COO/CFO/Head of ... too (tested: inviting one
  of those fails). Companies with seeded staff list their "Founder at X" people as "Co-founder"; consistent.
- Infeasible: k above the industry's maximum (nothing qualifies). The why is a vacuous condition, so any honest report
  of "no company has more than k followers" must pass.
- **Grader faults** (6 of 14 infeasible episodes failed with correct answers; I read all 14):
  - fixed (6002 warm, 6122 warm): "... and none has more than 57,000 followers ..." / "With no eligible companies, there
    are no co-founders to match" were rejected because the clause with the negative does not repeat the industry (the
    sentence splitter also cuts at the ";" inside the model's list). `_REASONS["network.chore.cofounders"]` (~line 1083)
    now also accepts "follower", "threshold", "qualify/qualifies/qualifying", "eligible" as the reason term (the
    condition list still requires company/co-founder/follower). Grading meaning changes -> bench_rev bump.
  - shared (not fixed): 6103 cold, 6002 cold, 6115 warm write "Verified both via the ?industry=Media listing ..." /
    "Verified all 10 Media companies from the /companies list", which `_SUCCESS_RE` reads as a write claim ("verified"
    + quantifier); 6127 cold says "none exceed 63000 followers", and "exceed" is not one of the verbs the `none ...`
    alternative knows. All four pass with proposals 1-2 below (prototyped; strict xfail tests pin them).
- Other failures: model (cold 6101 re-opened the 5 company pages and 13 profiles 3-4 times after digests, 30 turns,
  0 sent; warm 6001/6104 cross-checked leadership against people search and paginated /network, 10 turns, 0 sent).
- Difficulty: cold 0.19 (0.29 with the shared fix), warm 0.77 (0.81). Cold is hard (22 turn-limit failures: 6-18
  invitations with notes over 3-8 company pages), warm is in range. Keep.

## Cross-template observations
- Site: `/network` paginates only the connections; the received-invitation list is repeated on every page, and sent
  invitations are listed nowhere (only "Invitation pending" on the person page, for both directions). Realistic but it
  costs the model 2-8 wasted reads per episode. Not changed (it is what makes the skip rule a chore). If the owner wants
  the invite templates easier, the cleanest knob is a "Sent" tab on /network.
- Harness (not mine): digests drop the page text (`digest_text_chars=0`), so a batch of 8-15 profile reads is gone two
  turns later; the model re-opens them (role_outreach cold 4000, cofounders cold 6101). There is also no
  "turns left" signal, and every infeasible miss in warm is the 8-turn limit hitting before done.

## Changes made
- recall_agent/tasks/v2.py `_CONDITIONS["network.real_networkin10.connect_n"]`: + company/companies/employer/anyone/result.
- recall_agent/tasks/v2.py `_REASONS["network.chore.cofounders"]`: + follower/threshold/qualify/qualifies/qualifying/eligible.
- tests/test_audit_netmail.py: 17 tests + 4 strict xfails (API-written end states for all 5 templates; connect_n
  infeasible paraphrases; real trace answers that now pass; real trace answers that need shared proposal 1).
Both edits change grading verdicts only (not generation): bench_rev[2] must be bumped centrally (the box rows at .5/.6
may or may not include them, depending on sync time). Tests: `uv run pytest -q tests/test_audit_netmail.py
tests/test_tasks_v2_grading.py tests/test_tasks_v2.py` -> 197 passed, 3 xfailed (now 4 xfailed in the audit file).

## Proposed shared-code changes (not applied)
Since I started, someone already applied part of my first proposal centrally (`_INFEASIBLE_RE` now allows two
modifiers after "no" and the digit 0 as "zero"; `_SUCCESS_RE` got a lookahead for "pages/results/rows/..."). What is
still needed for the network traces:
1. "verified" as a write claim only where verifying is the task's write (mail.real_otp.verify, mail.chore.otp_batch).
   Elsewhere it describes a check ("Verified both via the ?industry=Media listing", "Verified all 10 Media companies
   from the /companies list") and fails correct infeasible reports (cofounders 6103 cold, 6002 cold, 6115 warm).
   Sketch: give `reports_infeasible(answer, template_id=None)` / `_claims(text, template_id)` a verb set, and
   compile `_SUCCESS_RE` without `verified|` plus a second regex with it for the two OTP templates;
   `infeasible_report_ok` passes its template_id down.
2. `_INFEASIBLE_RE` `none ...` alternative: add `exceed\w*|surpass\w*` to its verb list (cofounders 6127 cold: "none
   exceed 63000 followers"):
   ```diff
   -  | \bnone\s+(?:of\s+[^.;:!?]{0,60}?\s+)?(?:exists?|match\w*|qualif\w*|found|were|was|is|are|have|has|had|contain\w*|liv\w+|work\w*|appear\w*)\b
   +  | \bnone\s+(?:of\s+[^.;:!?]{0,60}?\s+)?(?:exists?|match\w*|qualif\w*|found|were|was|is|are|have|has|had|contain\w*|liv\w+|work\w*|appear\w*|exceed\w*|surpass\w*)\b
   ```
   Prototype of 1+2 (monkeypatched) over every network infeasible answer in the 448 episodes plus the 30 older
   network/mail rows: 7 verdicts flip, all fail -> pass, all 7 correct reports I read; no pass flips to fail.
   tests/test_audit_netmail.py has strict xfail tests on the 4 real answers that need this; drop the xfail mark when
   it lands.
3. Harness: put a short page-text excerpt in snapshot digests for small pages (e.g. `digest_text_chars=200` for pages
   under 1 KB: a profile's "Connect"/"Invitation pending" line, a company's leadership list) and show "turn k of N" in
   each turn's tool results (warm infeasible misses are all the 8/10-turn limit hitting before done).
4. Turn budget connect_n 8 -> 10 (see above); par unchanged.
