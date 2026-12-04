# RecallBench v2: WebArena-Verified and REAL templates on our resettable sites

Built 2026-12-04 in `recall_agent/`, following the plan in `benchmark-conversion.md`. The code is in `recall_agent/tasks/v2.py` (templates, oracles, grader) and `recall_agent/sites/**` (v2 data, new endpoints, and a new `mail` site). The tests are `tests/test_tasks_v2.py` and `tests/test_sites_v2.py`.

## What it is

- **30 templates:**
  - 24 are ported from WebArena-Verified (WA): forum 8, forge 7, shop 9.
  - 6 are adapted from REAL: NetworkIn 3, GoMail 3, one of which is the cross-site OTP task.
- **Split by template:** 20 train and 10 test (21 and 9 since `wa1510` moved to train with its like twin, see "Second fix round"). Every site (shop, forge, forum, network, mail) has at least one test template.
- **Retrieve templates:** 3 of the 30 (WA 298, 368, 288). The other 27 are mutate templates.
- **Wording:** each template keeps its source's intent wording with our slot values. Gitlab becomes Forge, and WA's own typos ("respository", "stared") are kept. Each template records its source in `TaskTemplate.source`, for example `WebArena-Verified intent_template_id=25` or `REAL gomail-21`. The WA ids and wording were checked against the HF `AmineHA/WebArena-Verified` rows, all 812 tasks. Where a single-item WA template was turned into a bulk task, the source says `(bulk lift: ...)` and the wording changes minimally: "the newest post" becomes "the newest {k} posts", and "order #{id}" becomes "order #a, #b and #c".
- **API:** `generate(split, seed, n_per_template, version=2)`, plus `make_episode`, `grade` and `oracle.run`, all unchanged.
  - `version=None` still means v0+v1 only, so the default eval and datagen task sets are unchanged.
  - The test split is generated fresh from any seed. `generate("test", 987654, 6, version=2)` gives 60 tasks over 10 templates.

## Templates

Target counts and infeasible rates below were measured over seeds 1–20 with 6 instances each. "Budget" is `budget_turns`, the warm budget; cold gets 3× in eval.py, which is unchanged. In the endpoint column, **new** means no v2 train template touches that endpoint.

| # | template id | source | site | kind | targets (min-max, mean) | infeasible | budget (warm) | split | mutate endpoint |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `forge.wa293.invite_collaborators` | WA 293 | forge | mutate | 5-8, 6.4 | 0% | 8 | train | `POST /projects/{id}/members` |
| 2 | `forge.wa298.members_of_my_repo` | WA 298 | forge | retrieve | 3-6, 4.4 | 0% | 5 | train | (read only) |
| 3 | `forge.wa328.open_issue` | WA 328 (bulk lift: several repositories) | forge | mutate | 5-7, 6.0 | 0% | 8 | train | `POST /projects/{id}/issues` |
| 4 | `forge.wa330.follow` | WA 330 | forge | mutate | 5-9, 7.0 | 0% | 8 | train | `POST /api/users/{id}/follow` |
| 5 | `forge.wa351.add_members` | WA 351 | forge | mutate | 5-8, 6.5 | 0% | 8 | train | `POST /projects/{id}/members` |
| 6 | `forum.wa19.post_in_forums` | WA 19 (bulk lift: several forums) | forum | mutate | 5-7, 6.0 | 0% | 8 | train | `POST /submit` |
| 7 | `forum.wa22.upvote_newest` | WA 22 (bulk lift: newest k posts) | forum | mutate | 5-12, 8.5 | 22% | 10 | train | `POST /api/posts/{id}/vote` |
| 8 | `forum.wa24.downvote_top_k` | WA 24 | forum | mutate | 5-12, 8.5 | 21% | 10 | train | `POST /api/posts/{id}/vote` |
| 9 | `forum.wa25.like_user_forum` | WA 25 | forum | mutate | 5-15, 9.1 | 24% | 10 | train | `POST /api/posts/{id}/vote` |
| 10 | `forum.wa6.bio` | WA 6 | forum | mutate | 1-1, 1.0 | 0% | 4 | train | `POST /settings` |
| 11 | `mail.real_gomail1.delete_brand` | REAL gomail-1 (adapted: the delete part) | mail | mutate | 4-14, 9.3 | 19% | 8 | train | `POST /m/{id}/delete` |
| 12 | `mail.real_gomail21.snooze_label` | REAL gomail-21 | mail | mutate | 3-15, 9.4 | 0% | 8 | train | `POST /api/messages/{id}/snooze` |
| 13 | `network.real_networkin10.connect_n` | REAL networkin-10 (adapted: n people at a company) | network | mutate | 5-8, 6.6 | 26% | 8 | train | `POST /api/invitations` |
| 14 | `network.real_networkin6.invite_role_city` | REAL networkin-6 (adapted: every role+city match) | network | mutate | 5-12, 8.6 | 23% | 10 | train | `POST /api/invitations` |
| 15 | `shop.wa257.cancel_orders` | WA 257 (bulk lift: list of orders) | shop | mutate | 5-10, 7.4 | 0% | 8 | train | `POST /admin/orders/{id}/cancel` |
| 16 | `shop.wa280.notify` | WA 280 (bulk lift: several customers) | shop | mutate | 4-6, 5.1 | 0% | 8 | train | `POST /admin/api/orders/{id}/comments` |
| 17 | `shop.wa284.tracking` | WA 284 (bulk lift: several orders) | shop | mutate | 5-7, 6.1 | 0% | 8 | train | `POST /admin/orders/{id}/shipments` |
| 18 | `shop.wa287.out_of_stock` | WA 287 | shop | mutate | 5-15, 11.1 | 17% | 8 | train | `POST /admin/api/products/{id}/stock` |
| 19 | `shop.wa368.sku_units_left` | WA 368 | shop | retrieve | 3-10, 5.0 | 0% | 8 | train | (read only) |
| 20 | `shop.wa742.adjust_price` | WA 742 | shop | mutate | 4-10, 6.1 | 20% | 10 | train | `POST /admin/products/{id}/edit` |
| 21 | `forge.wa354.star_top` | WA 354 | forge | mutate | 4-9, 6.6 | 0% | 8 | test | `POST /api/projects/{id}/star` **new** |
| 22 | `forge.wa999.assign_issues` | WA 999 (bulk lift: all open issues with a label) | forge | mutate | 5-15, 10.4 | 23% | 10 | test | `POST /api/projects/{id}/issues/{id}/assignee` **new** |
| 23 | `forum.wa1510.dislike_user_forum` | WA 1510 | forum | mutate | 5-14, 9.1 | 27% | 10 | train (was test) | `POST /api/posts/{id}/vote` |
| 24 | `forum.wa27.edit_add_line` | WA 27 (bulk lift: all my posts in a forum) | forum | mutate | 3-12, 8.4 | 15% | 10 | test | `POST /posts/{id}/edit` **new** |
| 25 | `forum.wa4.subscribe_from_post` | WA 4 (bulk lift: several forums) | forum | mutate | 4-6, 4.9 | 0% | 8 | test | `POST /api/forums/{id}/subscribe` **new** |
| 26 | `mail.real_otp.verify` | REAL gomail + networkin (adapted) with WebArena-Verified's multi-site read-A-act-on-B pattern | mail+network | mutate | 1-1, 1.0 | 17% | 8 | test | `POST /settings/security/verify` **new** |
| 27 | `network.real_networkin1.follow_companies` | REAL networkin-1 (adapted: industry + follower threshold) | network | mutate | 5-10, 6.8 | 0% | 8 | test | `POST /api/companies/{id}/follow` **new** |
| 28 | `shop.wa240.order_address` | WA 240 (bulk lift: every open order of a customer) | shop | mutate | 3-8, 5.2 | 24% | 10 | test | `POST /admin/orders/{id}/address` **new** |
| 29 | `shop.wa246.delete_reviews` | WA 246 | shop | mutate | 5-14, 7.9 | 18% | 10 | test | `POST /admin/reviews/{id}/delete` **new** |
| 30 | `shop.wa288.count_reviews_term` | WA 288 | shop | retrieve | 1-1, 1.0 | 0% | 5 | test | (read only) |

Endpoint novelty for the test templates:

- **New to every version (v0, v1 and v2):** star, review delete, order address, company follow, and security verify. Mail is new altogether.
- **New only relative to v2 train:** subscribe, edit and assignee. v0/v1 train templates already use these endpoints.
- **Already seen in v2 train:** `wa288` is read-only, on a page no train template reads. `wa1510` (dislike), which used the train like endpoint with a new value, is now a train template.

### Slot wording examples (seed 1)

- `Like all submissions created by lantern_silva22 in forum chess` (WA 25)
- `Thumbs down the top 9 post ever in boardgames.` (WA 24)
- `Follow ["quinn.zhang2", "nikhil.alvarez", "luca.moreau", "alan.okafor", "wei.abbott5"] on Forge` (WA 330)
- `Assign the issues regarding the "security" label that are still open in the iris-web repo to uma.weber.` (WA 999)
- `Update order #4988 with the UPS tracking number 12119190436, order #5049 with the ... and order #...` (WA 284; the carrier is sometimes written "Federal Express", while the form says FedEx)
- `Modify the address of every open (pending or processing) order of Valentina Xu to 235 Maple Street, Apartment 9B, Chicago, 87614` (WA 240)
- `Give me the SKU of the products that have 7 units left` (WA 368)
- `Snooze all "finance" emails for the next 5 days` (REAL gomail-21)
- `Finish the LinkUp security request "Approve a sign-in from a new device" (MacBook Air in Valencia) using the one-time code LinkUp emailed you: open LinkUp from the top bar and enter the code under Security.` (the cross-site OTP task)

### Dropped from the plan, and why

- **WA 361** ("set my status"): a trivial single action.
- **WA 242** (disable a product): its endpoint is already covered by v1.
- **WA 237 / 243:** single-instance templates in WA.

They were replaced by three WA retrieve templates (298, 368, 288), so the set has a retrieve mix.

## Why it should discriminate

Each knob below is in the data or the grader, not in the wording:

- **Bulk:** 25 of the 30 templates have 4–15 targets, with a mean of about 7. The targets are chosen by a condition: user and forum, label and state, top-k by score or stars, material and category, role and city, industry and a follower threshold, brand, or mail label. Lists paginate at 8–20 rows per page, so targets span 1–4 pages.
- **Look-alike distractors** (v2 data in `sites/*/seed.py:extend_v2`):
  - users: `amber_park12` vs `amber_park121` / `amber_parks12` (forum); `ada.kim` vs `ada.kim2` / `adakim` (forge)
  - products: "Hoodie Care Kit" / "Hoodie Gift Box" accessories next to real Hoodies
  - customers: same first or last name as the frequent buyers
  - review authors: spam authors with near-twin names
  - mail: look-alike brands (Parcelo vs Parcela, Bankly vs Banklyn)
  - OTP: expired codes, a phishing "LinkUp Security" sender at another domain, and codes for the other five purposes
- **Toggle traps:** vote, subscribe, follow, star and company-follow buttons toggle. A target that is already in the wanted state (for example an already-liked post) must be left alone; clicking it again undoes it and fails the task.
- **Subtle conditions:**
  - "most recent pending order" means by date, not by the highest id.
  - "open" means pending or processing.
  - Only people who are not connected and have no pending invitation in either direction count as eligible.
  - "negative" means 1–2 stars; pending reviews never have 3 stars, so the definition is unambiguous.
- **Infeasible instances:** 9.8% of all instances and 12.3% of test instances (seeds 1–20; 5–20% of test instances on any one seed). They appear on 13 templates, about 20% of each one's instances. WA itself marks some instances of 25/1510/328/246/280 as `NOT_FOUND_ERROR` or `ACTION_NOT_ALLOWED_ERROR`. Examples:
  - the user never posted in that forum
  - the forum or material does not exist
  - the account is not a member of the repo, so the assign API refuses
  - the customer has no open orders
  - no reviews exist by that author
  - nobody works at that company
  - no mail exists from the brand, and no sender is a one-edit look-alike of its name (a made-up brand; since 2026-12-04, see below)
  - the newest OTP email never arrived; only expired codes are in the inbox
- **Budgets:**
  - Bulk tasks get 8–10 turns. A replay agent fits: lookup, 1–2 turns of batched `browser_open` on list pages, one turn of N batched `recall_replay`, then done.
  - Small tasks get 4–5.
  - A naive one-click-per-turn agent needs 3–4 turns per target, so it cannot finish 8+ targets warm. It can finish cold, at 3× the budget, if it never gets lost.

## How grading works (`tasks/v2.py:grade_v2`)

1. For every site in the episode (the task's site plus `extra_sites`), it dumps the live SQLite DB and diffs it against the seeded template DB. All tables are compared except `sessions`. Rows are keyed by primary key, which may be composite, or by rowid.
2. `params["_g"]` holds the expectation, which is generated together with the task:
   - `want`: final row states, `{col: value}`: prices compared in integer cents, normalised strings (a value with a line break must keep it, line by line), or `{"$any": [...]}`; `None` means the row must be deleted.
   - `adds`: new rows that must exist, matched greedily one to one; `{"$in": pool}` allows "any n of these people".
   - `side` / `side_add`: allowed side effects, for example `posts.score` of a voted post, or the auto-upvote on your own new post (`post_id: "@new:posts"`).
3. **Collateral:** any other added, deleted or changed row in any table fails the task. Writing to a distractor, a non-target, or another site all count. A vote row with value 0 counts as no row, so a vote that was cast and then undone is not a change.
4. **Success conditions:**
   - feasible mutate: all `want` and `adds` hold and there is no collateral.
   - infeasible: no write at all, and the `done` answer explains why the task cannot be done (`reports_infeasible`: "not possible", "no such", "X has no Y", "No Ridewise emails were found", "nothing to delete", ...). Denials of failure ("None of the actions failed") are ignored, and an answer that claims the writes were made ("Deleted all 3 ...", "Completed successfully") fails.
   - retrieve, number: the value the answer asserts (`asserted_number`): a leading number, else the first number after the last cue ("total", "sum", "=", ...), else the first number; negated numbers ("not 32") are skipped and number words count ("Thirty-two"). Money totals take the largest stated amount (every other amount in such an answer is a part of it) and compare in integer cents.
   - retrieve, set (`set_answer_ok`): the answer's tokens are matched against every username or SKU in the DB; it must name exactly the expected set (case and a leading "@" ignored; a repeated right name is harmless and counts once). A token shaped like a name that does not exist (`bogus_account_404`) fails it, and so does a negation ("None of a, b qualify"). Order is checked only where the intent asks for it (`top_in_both`: alphabetical).
5. `detail` reports `partial=`, `done=k/N`, `missing=[...]` and `collateral=[...]`, which supports a partial-credit reward if you want one.

## Sites and reset

All v2 additions are gated on a `site_meta` table that only v2 DBs contain. v0 and v1 episodes therefore render exactly the old pages, and the old routes are untouched (tested). Per-site additions:

| Site | Data additions | New pages and endpoints |
|---|---|---|
| shop | 300 products; shipping addresses; review moderation (pending/approved) with about 260 more reviews; 60 more open orders; shipments | sort by quantity; `/admin/orders/{id}/address`; tracking-number form `POST /admin/orders/{id}/shipments`; `/admin/reviews` with search, status filter and delete |
| forge | 44 projects with star counts; 20 look-alike users | sort by stars; Star button `POST /api/projects/{id}/star` |
| forum | look-alike twin posters; more of your own posts | a Subscribe button on each post page |
| network | 330 people, including role+city clusters with connected or pending look-alikes; a company directory | `/companies` with industry filter and follow `POST /api/companies/{id}/follow`; `/settings/security` with OTP verify |
| mail (new) | about 180 emails | Gmail-like inbox, archive, trash and snoozed folders, labels and search; per message: archive, delete, move to inbox, read/unread, snooze (JSON) |

- **Cross-site episodes:** `make_episode` starts the template's `extra_sites` and links them from the main site's top nav. The main handle's `login_cookies()` logs into every site in the episode. The recorder and replay in the harness already map origins through `Episode.handles`, so mail and network cards work unchanged.
- **Reset:** each episode still copies a seeded SQLite file. A two-site OTP episode starts in under 3 s (asserted); single-site episodes take about 0.1–0.3 s.

## Test evidence

- **`tests/test_tasks_v2.py`** (52 tests, about 35 s, no browser):
  - registry: 30 templates, 20/10 split, 24 WA + 6 REAL, a test template on every site, no source straddles the split, at least 6 test templates hit an endpoint no train template touches
  - generation: deterministic per seed, fresh across seeds, test split generated from an unseen seed, `version=None` still gives the old 64 tasks
  - infeasible rate and bulk sizes; v2 data does not mutate v1 data; the cross-site episode logs into both sites
  - for every template × seeds 1–3: no-op fails, claiming "impossible" on a feasible task fails, and writing to the template's distractor row fails with collateral
  - for every infeasible-capable template × 2 seeds: no-op plus an impossibility report passes, while no-op without a report, "Done!", and a distractor write all fail
  - retrieve set and number semantics; partial bulk fails; obvious shortcuts fail (zeroing every "Hoodie" search hit, re-clicking toggles)
- **`tests/test_sites_v2.py`** (115 tests, about 3.5 min, Playwright):
  - for every template × seeds 1–3, the oracle UI run (clicks and forms issuing the site's real HTTP requests) passes on a feasible instance. It hits exactly the declared mutating endpoints, and a distractor write afterwards fails.
  - the oracle's infeasible path (report, no writes) passes for all 13 infeasible-capable templates.
  - the async oracle solves the cross-site OTP task: it reads the code in Mail and types it into LinkUp.
  - CSRF is enforced on every new form and JSON endpoint, and v2 UI is absent from v1 DBs.
- **Extra scripted runs:** the oracle on seeds 1, 2, 3, 7, 11, 23 and 57 (feasible and infeasible) passed every template. The one exception was a `wa288` mismatch on seed 11, found and fixed: the review search also matched product names such as "... Gift Box".
- **Full suite** (`uv run pytest -q`, 12:18): 671 passed, 1 failed. The failure is `tests/test_datagen.py::test_train_guard_and_jobs_are_train_only` (352 != 512). `datagen.TRAIN_TEMPLATES` takes every template with split=="train", so it now also holds the 20 v2 train templates. `jobs_for` calls `generate(..., version=None)`, which still means v0+v1 only. The fix belongs in datagen (outside this work): either `TRAIN_TEMPLATES = frozenset(k for k, t in TEMPLATES.items() if t.split == "train" and t.version < 2)`, or have `jobs_for` pass a version.

## Caveats and next steps

- **No model calibration has been run yet.** The plan's target is base Mini cold 15–35% and warm 30–50%, with a frontier teacher at 55–75%. Next step: a pilot with 2 instances per template, base Mini plus one teacher, then retune target counts and budgets for any template where both models score ≥90% or both ≤5%.
- **The harness system prompt does not say what to do when a task is impossible.** It is owned by the harness worker. A line such as "If the task cannot be done, call done with an answer explaining why" would make the ~12% infeasible instances measure judgement, not prompt luck.
- **To evaluate v2, run `eval.py --version 2`.** eval.py's default `--version` is 1.
- **Wording deviations:** the bulk lifts change WA wording minimally. Examples are "posts" for "post", "in each of the respositories {repos}", "every open (pending or processing) order of {customer}" for WA 240's single order, and "Update {pairs}" for WA 284.
- **Small target counts:** a few templates have 3–6 targets, either because data limits them (WA 240 open orders per customer, WA 298 members) or because they are single by nature (WA 6 bio, OTP, WA 288 count).

## Chore tier

Ten more v2 templates in the style of WebChoreArena (tedious, memory-heavy and calculation-heavy chores), added because the 30 templates above are too easy with a warm store. They are registered like the others, so `generate(split, seed, n, version=2)` returns 40 templates: 26 train and 14 test. `V2[id]` carries `tier="chore"`, `clean_turns` and `plan` for them, and `tasks.v2.CHORE_TEMPLATES` lists the ids.

**Provenance.** Three templates keep the wording of a real WebChoreArena task (`shopping_admin` 10160, `reddit` 30190 and 30120; the config files were read from the public WebChoreArena repository). The other seven are our own wording in that style and say so in `source`: WebChoreArena has no mutating task on `shopping_admin` and very few on `gitlab` and `reddit`, and no network or mail site at all.

Difficulty axes used below: (1) multi-hop target gathering, (2) a looked-up or computed value per item, (3) two mutating endpoints in one task, (4) calculation or long-list retrieval, (5) larger N with look-alike distractors, (6) a cross-site dependency per item.

| Template | Source | Site(s) | Kind | Split | What makes it hard | Targets | Infeasible | Budget | Par | Clean replay plan | Mutating endpoints |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `network.chore.role_outreach` | WebChoreArena-style (own wording) | network | mutate | train | (1)(2)(5): people with role R at 3–6 named companies; skip anyone connected or with a pending invitation in either direction; each note carries that person's first name and company | 6–14 invitations | 0% | 8 | 5 | lookup; people search per company and My Network; one invitation replay per person with their note; done | `POST /api/invitations` |
| `network.chore.cofounders` | WebChoreArena-style (own wording) | network | mutate | test | (1)(2)(5): industry filter, follower threshold, then the Leadership section of each company page, which also lists non-founder executives; same skip rule and per-person note | 6–18 invitations over 3–8 companies | 20% (no company reaches the threshold) | 10 | 6 | lookup; company list of the industry and My Network; the company pages; one invitation replay per co-founder; done | `POST /api/invitations` |
| `mail.chore.otp_batch` | WebChoreArena-style (own wording) | mail + network | mutate | test | (2)(3)(6): 3–4 named security requests, each with its own latest code among older expired ones; then delete exactly the email whose code was used | 3–4 verifications and 3–4 deletions | 0% | 8 | 5 | lookup on both sites; Security page and one mail search per request; one verify and one delete replay per request; done | network `POST /settings/security/verify`, mail `POST /m/{id}/delete` |
| `shop.chore.cancel_low_stock` | WebChoreArena-style (own wording) | shop | mutate | train | (1)(2)(3): join the Low Stock report with the Ordered Products report; cancel and comment each order, the comment naming that order's low-stock product; orders of the other open status hold the same products | 4–12 orders (8–24 changes) | 0% | 10 | 6 | lookup; Low Stock report (`below=k`); Ordered Products report for the status, all pages; one cancel and one comment replay per order; done | `POST /admin/orders/{id}/cancel`, `POST /admin/api/orders/{id}/comments` |
| `shop.wca10160.total_completed` | WebChoreArena shopping_admin task 10160 (adapted: customer names) | shop | retrieve (number) | train | (4): a sum over the completed orders of two customers, mixed with their orders in other states | 1 number from 8–25 orders | 0% | 10 | 6 | lookup; customer search for both names; both customer pages; python sum; done | none |
| `shop.chore.process_returns` | WebChoreArena-style (own wording) | shop | mutate | test | (1)(2)(3): per request, look up the order's status and date, compare with the request date and a day window, then approve, or reject with a given note; other reasons and already processed requests are distractors | 7–10 requests | 22% (the reason has no pending requests) | 10 | 6 | lookup; return list filtered by status and reason; order search per request; one approve or reject replay per request; done | `POST /admin/returns/{id}/approve`, `POST /admin/returns/{id}/reject` |
| `forge.chore.staff_by_workload` | WebChoreArena-style (own wording) | forge | mutate | train | (1)(2)(4): count open issues per assignee in one repo (several list pages), then add each person to another repo with a role that depends on the count; members without open issues are distractors | 6–11 members | 0% | 10 | 6 | lookup; project search for both repos; open issues of the first repo; one member replay per person; done | `POST /projects/{id}/members` |
| `forge.chore.assign_to_author` | WebChoreArena-style (own wording) | forge | mutate | test | (1)(2): open, unassigned issues of one milestone; the assignee is each issue's own author, shown only on the issue page; issues of the milestone that already have another assignee must stay | 4–10 issues | 22% (the repo has no such milestone) | 12 | 7 | lookup; project search; issue list filtered by milestone and no assignee; the issue pages; one assign replay per issue; done | `POST /api/projects/{id}/issues/{id}/assignee` |
| `forum.wca30190.upvote_above_avg` | WebChoreArena reddit task 30190 (adapted: forum; the average is spelled out as that of the 20 posts) | forum | mutate | train | (4)(5): an average over 20 comment counts on two listing pages, then a vote on each post above it; posts already upvoted must not be toggled off | 6–13 posts | 22% (no such forum) | 8 | 5 | lookup; Top listing pages 1–2; one vote replay per post; done | `POST /api/posts/{id}/vote` |
| `forum.wca30120.top_in_both` | WebChoreArena reddit task 30120 (adapted: forums and top N; our site has no deleted users) | forum | retrieve (set) | train | (4): intersect the authors of the top 20 or 30 posts of two forums (4–6 listing pages; top 50 is allowed but no forum pair qualified on seeds 1–20) | 1–6 usernames | 0% | 6 | 4 | lookup; Top listing of both forums; done | none |

Target counts and infeasible rates are measured over seeds 1–20 with 6 instances per template. Over all 40 templates the infeasible rate is 10% (14% on the test split). Par is the ideal warm plan plus one turn (`V2[id]["ideal_turns"] + 1`, see "Fixes, 2026-12-04"); it no longer depends on the budget.

**Data and pages added (v2 DBs only, all additive).**

- shop: a `returns` table (60–70 requests, about 40 of them pending, over 5 reasons, plus one reason with processed requests only); `/admin/returns` with status and reason filters, `/admin/returns/{id}` with Approve and Reject forms (CSRF, a request can be processed once); `/admin/reports/low-stock?below=N`; `/admin/reports/ordered?q=&status=` (one row per order line); three links on the v2 admin dashboard.
- network: a `company_leaders` table and a Leadership section on the company page; 55–60 companies list leaders. About 40 directory companies that had no staff get 2–3 co-founders and 1–2 other executives as new users (about 160 users), with a few connections and pending invitations among them.
- forge, forum, mail: no new data or routes.
- `tasks/oracle.py`: three new step kinds (`agg_add`, `top`, `common`) for the two retrieve chores.

Existing instances are unchanged: the intent, params and sibling params of all 1598 non-chore v2 tasks on seeds 1, 2, 3, 7, 11, 23, 57, 900 and 901 (6 instances each) hash the same before and after.

**Notes for the eval and harness owner.**

- No new agent tool is needed. `eval.record_sibling` was run for all ten templates on seed 7: every declared mutating endpoint comes out as a card, with the per-item fields as parameters (`recipient_id` and `message`; `verification_id` and `code`; `return_id` and `note`; `username` and `access_level`; `assignee_username`; `comment`).
- The clean plans read lists through GET cards with a query string (people search, company list by industry, mail search, the two report pages, order and customer search, the filtered return and issue lists). The agent's context compaction keeps only the two newest browser snapshots once the context passes 40000 characters, so reading 5–10 pages with `browser_open` loses the early ones; replay output is not compacted. The new report pages are plain text tables for this reason.
- Pages without a query string have no GET card and need a snapshot: company pages (cofounders, 3–8), issue pages (assign_to_author, 4–10), customer pages (total_completed, 2), My Network and Security. These are the places where the chores are most exposed to compaction. Measured with the harness browser on seeds 7 and 11, these snapshots are 0.7–1.8k characters each (My Network 6.5k) and contain the facts the task needs.
- Forum listing cards are recorded with the forum name as a literal path (`GET /f/knitting?sort=top`), so the sibling's card does not carry over to another forum. The two forum chores therefore read their listing pages with `browser_open` (2 pages for the upvote chore, 4–6 for the intersection; about 3k characters per snapshot).
- Connection status is not shown in people search or on the company page. A profile page shows "1st-degree connection" or "Invitation pending" (either direction). The invitation API itself refuses people who are connected or already invited by you, but accepts people who invited you; those are listed on My Network and count as collateral if invited.
- My Network now lists 24 received invitations (20 before). That fills the snapshot's 80-element cap: the four new ones come last, and the 24th has its name link but not its buttons in the element list. The text part lists all 24.
- A replayed GET returns at most 3000 characters of text and drops `<input>` values. The Low Stock report prints its threshold as text for this reason.
- Test-split novelty: `process_returns` (new approve and reject endpoints), `otp_batch` (verify, as in the existing OTP test template) and `assign_to_author` (assignee API, as in the existing wa999 test template) each use an endpoint no train template touches. `cofounders` reuses the train invitation endpoint, but its targets come from the company Leadership section, which no train template reads.
- For `process_returns`, the sibling instance was feasible and held both an approval and a rejection on every instance of seeds 1–40, so the warm store has both cards. The sampler would fall back to a one-outcome instance only if a seed offered nothing else.
- The OTP form does not lock after wrong codes, the same as the existing OTP template.
- `tests/test_tasks_v2.py`: only count assertions changed (30 to 40 templates, 20/10 to 26/14, and the related totals).

**Test evidence (chore tier).**

- `tests/test_tasks_v2_chore.py` (17 tests, no browser): registry, split, sources and budgets; generation next to the other 30; 6 distinct instances per template on seeds 1, 2, 3, 7 and 11 (over seeds 1–20 the minimum is 5, for `cancel_low_stock`) and size bounds; chore data only adds rows; for every mutating template a complete write passes while a no-op, a partial run and a distractor write fail; near misses fail (a note naming the other company or no note; an invitation to a listed non-founder executive; codes verified but the emails left in the inbox; a verification that was not asked for; a comment naming a product that is not the low-stock one; approving every return; a rejection without the note; everyone added with the same role; all issues assigned to one person; one customer's total only, all statuses, or off by a cent; a look-alike username).
- `tests/test_sites_v2_chore.py` (38 tests, Playwright): the oracle through the real UI on seeds 7, 11 and 900 for every template, hitting exactly the declared endpoints, then a distractor write fails; the async oracle; episode setup time; CSRF and process-once on returns; the report and return pages; the Leadership section; chore pages absent from v0 and v1 DBs.
- `tests/test_sites_v2.py` also runs every chore template's oracle on seeds 1–3, since it iterates over all v2 templates.
- Scripted sweep: the oracle on seeds 1, 2, 3, 7, 11, 23, 57, 900 and 901 with 3 instances per template (270 runs, feasible and infeasible): 0 failures. Each run checks that a no-op fails, the oracle passes, the mutating requests equal the declared endpoints, and a distractor write then fails.
- The four v2 test files together: 270 passed. Full suite (`uv run pytest -q`, 19:16): 818 passed, 0 failed.
- **Not done:** no model has been run on the chore tier, so the difficulty targets (small model 30–60% warm, strong models clearly below 100%) and the par values are untested against real agents. The clean plans were checked piecewise (cards exist, pages fit in snapshots), not by an end-to-end replay-only agent run.

## Fixes, 2026-12-04 (generation and grading)

From the Codex grading review and the dev4 failure, speed and behaviour audits (`ops/codex/review-grading.result.md`, `ops/audit/`). v0/v1 generation and grading are unchanged (all v0/v1 tasks, params and siblings on 25 seeds hash the same).

- **Warm sibling.** The sibling recorded for the warm store never has the evaluated task's canonical goal (`generate.canonical_goal`: the wanted rows, new rows and answer, order-free; for retrieve and infeasible instances also the slot values the intent shows). Among the first 50 candidates the sampler takes the first that shares no target (`goal_targets`), else the one sharing the fewest. Over seeds 1-20 and 900-902/1001-1002 (5 instances, 4971 tasks), 37 siblings had the same goal before (13 `otp_batch`, 12 `cancel_low_stock`, ...) and 1448 shared a target; now 0 and 597. The rest is inherent to 9 templates (the one bio row, the top-k starred repos, 3-4 of the 4 OTP requests, small forum/customer/label/repo pools). 1167 tasks got a different sibling goal.
- **Dedup by goal.** `generate` keeps v2 instances with distinct canonical goals (trying up to 6n indices, was 4n by intent text). A template with fewer than n distinct goals gets what exists and a `ShortfallWarning` names it; `generate_with_shortfalls` returns the counts, and `eval.py` prints them and writes them to `summary.json` (`shortfalls`). At n=5, `forge.wa298.members_of_my_repo` is always one short (the user owns 4 repos), `shop.chore.cancel_low_stock` on some seeds. 87 of the 4971 tasks changed goal (31 `delete_brand` infeasible instances, the dedup, 3 prices).
- **Infeasible answers** (see grading above). Re-grading 832 stored infeasible and retrieve answers (dev4, mini_v2 r1/r2, v2cal, chore and DeepSeek runs) flips 5 infeasible verdicts to pass, all correct explanations without "not possible" wording ("No Streamly-related emails were found ..."), and no retrieve verdict.
- **Infeasible names are not look-alikes.** An infeasible name (brand, forum, product noun, material, category, review author, company) is never one edit from an existing name. `delete_brand` used an absent `BRANDS` entry, whose twin always mails you (Ridewise vs Ridewize); it now uses a made-up brand (`GHOST_BRANDS`).
- **Wording.** `connect_n` says "Send new connection requests to {n} people who work at {company}, except people you are already connected with or have a pending invitation with (sent or received)"; the other invitation templates add "(sent or received)". Accepting a received invitation is collateral, and the distractor (someone busy at that company) is never a valid target. `wa298` asks for the users "listed as members" (a public repo is open to everyone), `wa4` drops "from the page of the ... post" (only subscriptions are graded), `wa280` says "Add the order comment ..." (the app stores a comment; it notifies nobody).
- **Prices** are computed in `Decimal` (float math could land on x.xx4999) and compared in cents.
- **Par** is `ideal_turns + 1` per template (`V2[id]["ideal_turns"]`, plan in `V2[id]["plan"]`, from the speed audit's page-1-first/safe column); `budget_turns`, the prompt and the cold budget are unchanged. `wa298` par 3 -> 5 (it was unreachable); lower: `cancel_orders`, `tracking` 4, `downvote_top_k`, `upvote_newest`, `order_address` 5; higher by one: `bio`, `count_reviews_term`, `connect_n`, `role_outreach`, `sku_units_left`, `out_of_stock`, `upvote_above_avg`, `staff_by_workload`, `assign_issues`, `edit_add_line`, `cofounders`, `invite_role_city`. The `tracking` par assumes the card lists the carrier values (FedEx, not "Federal Express"). Re-scored dev4 warm fast success: base 45 -> 51 of 104, grpo1 47 -> 51.
- **eval.py.** `fast_success_rate` is reported for warm only (cold rows keep the field; their summary value is null), and `summary["headline"]` holds the warm success and fast-success rates. Every row gets `infeasible` and `end`: success, collateral, infeasible_missed, turn_limit, wrong_done, no_done (stopped without done) or error; the summary counts them per condition and site (`ends`).
- Tests: `tests/test_tasks_v2_grading.py` (52 tests).

### Second fix round, 2026-12-04 (Codex re-review)

From `ops/codex/review-fixes.result.md` (rows 1-4 and 7, and the findings on rollout ids, episode labels and GRPO tokens). The harness findings are handled separately.

- **Warm sibling on another seed.** v2 siblings are sampled from and recorded on another seed's DB (`generate.SIBLING_SEED_OFFSET` 4241, up to 8 seeds 10007 apart; the seed used is `sibling_params["_seed"]`, `generate.sibling_seed`; `sibling()` puts it in the sibling's task id, so `make_episode` and `grade` use that DB). The sampler still rejects the same canonical goal, takes the first sibling with no shared row id, else the fewest, avoiding a shared message id or answer first. On the frozen test seeds 1001-1003 (n=5, 195 tasks) and train seeds 1-20 (n=5, 2678 tasks) no sibling shares a code, a message id or an answer with its task. Shared row ids remain only where inherent: `otp_batch` (verification requests 1-6 exist on every seed, 10/15 frozen tasks), `bio` (the one row), `post_in_forums` and `subscribe_from_post` (forum ids from 12). The library (eval, seed + 7919) shares only the verification slots on the frozen seeds (19 tasks, `real_otp.verify` and `otp_batch`); on train seeds its row ids coincide numerically with targets (votes, conn_requests, messages, products) but come from another seed's DB, so they are different rows. All 80 sibling oracles (40 templates, seeds 7 and 1002) pass on their own DB.
- **Infeasible reports name this task's reason.** `grade_v2` uses `infeasible_report_ok`: an infeasible outcome (`reports_infeasible`) in a sentence that names the missing entity or absent condition (`infeasible_terms`: e.g. the brand; the user or forum; the material; the OTP purpose or "expired"/"valid"/"never arrived"), and no success claim anywhere. A negation in an earlier clause no longer cancels a claim ("I cannot confirm, but I successfully completed the task" fails). "Impossible.", "No coupons found." and "Impossible. Deleted the X emails." fail. The category instance of `delete_reviews` now names the category in its reason (`why`), so the oracle answer passes; task equality classes are unchanged. Real answers: of 77 infeasible answers in dev4 base/grpo1 (s900) and mini_v2 r1/r2 that passed before and whose task is unchanged, 0 fail now; every oracle answer passes (591 instances).
- **One asserted number.** `asserted_number` takes the first number after the last cue ("total", "sum", "=" before a number, "correction", ...; same bracket depth and sentence), else a leading number, else the first; for money the largest of the cue numbers and a leading amount (only `$`/two-decimal amounts count), so "$X was expected, but the total is $Y" reads Y and a total next to a larger budget reads the total. It returns None for doubt ("not sure", "maybe", "approximately"), a hedge right before the value ("about", "over", "~"), an alternative or range after it ("or 31", "- 32", "?", "+"), negative values, counts with a fraction (32.004, 32.0), money with more than two decimals, more than 15 digits; `number_answer_ok` never raises. Real answers (dev4 s900, mini_v2 r1/r2 and other `runs/*/results.jsonl`, unchanged tasks only): 0 of 112 correct count/money answers fail (7 did with the first draft; the rules above are the fix).
- **Whole-list set answers.** `set_answer_ok` fails an `@handle` not in the universe, a near miss of a real name (separators changed or one edit: `coral-kowalski8`, `coral_kowalski8x`), a bare one-word list entry next to a listed name (`..., bogusalice`), a name listed twice outside brackets ("EA-8908 (EA-8908 is disabled)" is a comment and passes), and "do not belong". Real answers: 0 of 119 correct set answers fail, no failing answer passes.
- **Like and dislike in one split.** `forum.wa1510.dislike_user_forum` moved test -> train (rounds 1-2 trained on train templates, so never train -> test). Split: 27 train / 13 test; the frozen test set is 65 tasks per seed (was 70). `runs/recallbench_v2_freeze.json` updated (lists, counts, `bench_rev`, hash 87c132efe2468905, headline par wording). Full suite: 947 passed (24:45).
- **Benchmark revision.** `tasks.BENCH_REV` = `{0: "", 1: "", 2: "2026-12-04.2"}` (`tasks/generate.py`). eval and collect rows carry `bench_rev`; collect's resume key is (task_id, condition, sample, bench_rev), build_grpo groups by (task_id, condition, bench_rev), so old v2 rollouts (no field, read as "") are re-collected and never grouped with new ones; v0/v1 rows still match. The eval summary lists `bench_revs`. `test_bench_rev_pins_generation` pins a hash of v2 generation (seeds 1, 900, 1001) to the revision: a change to v2 tasks fails it until both are bumped.
- **Episode ends.** After success, any error that is not the agent's own stop ("max turns", "no tool call") is `error` before collateral, infeasible_missed and the rest (a failed model call on an infeasible instance was infeasible_missed). success stays first, so `end` agrees with the success metric.
- **GRPO.** `generated_tokens` counts assistant reasoning (`reasoning_content`, or `reasoning`) with text and tool calls; `--fast` pays warm successes within par only (cold gets no bonus, as in the eval headline); stats report `bench_revs`.
- Tests: `tests/test_tasks_v2_grading.py` (102 collected, was 52), `tests/test_datagen.py` (+2). `tests/test_tasks_v2.py`: split counts, and the generic "there is no such item" report now fails.

## Two-step chain mode

`eval.py --mode chain` (`recall_agent/chain.py`) is the main measure of the project's claim: the first time the agent meets a chore it browses while its own traffic is recorded; the next time a similar chore comes it should reuse the recording and finish with fewer tool calls, tokens and less time.

```
uv run python -m recall_agent.eval --base-url URL --model mini --mode chain --split train --seed 900 \
    --n-per-template 1 --templates shop.wa257,forum.wa25 --concurrency 3 --temperature 1.0 [--resume]
```

**A chain** is two instances of one v2 template, run back to back by the same agent:

- **Step 1** is the task's sibling (`tasks.sibling`). It is always feasible, has another canonical goal and no shared target, and runs on a fresh DB of another seed (`generate.sibling_seed`). The recall store is empty. The harness recorder turns the agent's own traffic into cards, also when the step fails or times out.
- **Step 2** is the task itself on its own fresh DB. Its store holds exactly the cards step 1 recorded: no oracle run, no library, nothing hand-picked. Its own grader scores it with its own params.
- **Same prompt and budget.** Both steps get the same prompt form and the cold turn budget (3x `budget_turns`), so only the store tells the model which step it is in.
- **Card notes.** A browser recorder does not know the user's task, so cards never carry the intent (as cold/warm `build_cards(note=intent)` and `record_sibling` do). The note is `chain.recorder_note`: the titles of the pages loaded and the labels of the clicked elements, read from the snapshot that showed the ref. Example: `pages: Dashboard · Luma Shop | Orders · Luma Shop; clicked: #3861`. The note also feeds slug detection, as in real recording.

**Per template type:**

- **Mutate templates.** Step 2 is the generated instance. When that instance is infeasible (~20% on templates that support infeasibility), `chain_tasks` replaces it with a feasible instance of the same template and seed. The replacement's id is `…:{i}f`, its goal is not used by any other instance in the run, and its step 1 is sampled for it. Infeasible instances measure judgement, not reuse, so step 2 is always feasible. Step 1 is feasible by construction (`sample_sibling`).
- **Retrieve templates** (WA 298, 368, 288, WCA 10160, 30120). The sibling asks about other entities (another repo, N, term, customers or forums) on another DB. The canonical goal includes the intent's slot values and the answer, so step 2 never repeats step 1's question or answer. No special case is needed.
- **Slot-less wording** (WA 354 "star the top eight"). The text is the same, but step 2 runs on another DB, so it has other targets. This is a legitimate "same chore again".

**Rows and summary.** `results.jsonl` has one row per step. Each row has every eval field plus `chain_id` (step 2's task id), `step`, `condition` `chain1`/`chain2`, `seed` (the eval seed; `data_seed` is the DB the step ran on), `used_recall` (a `recall_replay` passed its check), and on step 1 `n_cards_recorded`. Step 2's `n_cards_preloaded` is the size of its store. Every eval row (all modes) now also carries `tool_time_s`, the wall time inside tool calls. It also carries `reasoning_tokens`, the reasoning text re-tokenized with the Inkling tokenizer, an estimate because the harness does not keep `usage.completion_tokens_details`.

`summary.json["chain"]` has three parts:

- **`headline`.** Success rates of step 1 and step 2 over all chains, `step2_used_recall_rate` and `step2_fast_success_rate`. Over the chains where both steps succeeded, it gives step-1 and step-2 means of tool calls, turns, prompt, completion, reasoning and total tokens, and wall, model and tool time. It gives `ratio` = mean(step 2) / mean(step 1) and `median_ratio` (per chain).
- **`by_recall_use`.** The same stats, split by whether step 2 used recall. This answers "did reuse help".
- **`by_site`.** The same stats per site.

`eval summarize` adds the chain block for chain rows.

**Resume and concurrency.** `--resume` keeps the complete chains in `results.jsonl`: both steps, no model/API error, same `bench_rev`. It reruns every other chain from step 1, because step 2 needs step 1's recordings and the store is not persisted. `--concurrency` counts chains, and the two steps of a chain run in sequence.

**First smoke run, 2026-12-04.** Mini, train seed 900, one chain each of `shop.wa257`, `forum.wa25` (replaced by a feasible instance, `:0f`) and `network.real_networkin10`, temperature 1.0. Output is in `runs/chain_smoke_mini_s900/`.

| chain | step 1: ok, calls, tokens, time | step 2: ok, calls, replays, tokens, time |
|---|---|---|
| shop.wa257 | yes, 19, 93k, 56 s | yes, 10, 8 replays (all passed), 8.5k, 11 s |
| forum.wa25 | yes, 27, 259k, 100 s | yes, 26, 14 replays, 105k, 73 s |
| network.real_networkin10 | no (turn limit), 39, 296k, 129 s | yes, 26, 8 replays, 50k, 46 s |

- **Success rates.** Step 1 succeeded in 2 of 3 chains and step 2 in 3 of 3. Every step 2 used recall.
- **Ratios** (step 2 / step 1, the 2 chains where both steps succeeded): tool calls 0.78, turns 0.41, tokens 0.32, wall time 0.54.
- **A failed step 1 still helped.** In the network chain, step 1 hit the turn limit, but the cards it recorded still carried step 2 to success.

Three chains are a smoke test, not a result.

Tests: `tests/test_chain.py`. It checks that the recorder note has titles and click labels only, that step 2 is always feasible and step 1 is a distinct instance, and the summary ratios and the recall-use split. An end-to-end run with a scripted model checks that step 2's store equals step 1's recordings, that no oracle or library cards are added, that notes are free of the intent, the per-step metrics, and resume.

## Limitations

- **Like and dislike** were split across train and test; fixed in the second round (both train).
- **The warm library can share targets across templates.** `eval.record_library` records other templates' siblings on seed + 7919 (their own sibling seeds on top). On the frozen seeds only the six verification slots are shared (19 of 195 tasks; never a code); on train seeds row ids coincide numerically with targets but are rows of another DB.
- **Some sibling row overlap is inherent** (4 templates): `otp_batch` siblings verify some of the same six requests (other codes, other emails), `bio` edits the one bio row, and two forum templates draw from 12 forums.
- **Answer parsing is heuristic.** Without a cue, a count answer that leads with another number ("Out of 300 reviews, 32 mention ...") reads as 300, and a money answer without a cue or leading amount reads as its largest amount ("We spent $X of a $6,000 budget" reads the budget).
