# RecallBench v2: WebArena-Verified and REAL templates on our resettable sites

Built 2026-12-04 in `recall_agent/`, following the plan in `benchmark-conversion.md`. The code is in `recall_agent/tasks/v2.py` (templates, oracles, grader) and `recall_agent/sites/**` (v2 data, new endpoints, and a new `mail` site). The tests are `tests/test_tasks_v2.py` and `tests/test_sites_v2.py`.

## What it is

- **30 templates:**
  - 24 are ported from WebArena-Verified (WA): forum 8, forge 7, shop 9.
  - 6 are adapted from REAL: NetworkIn 3, GoMail 3, one of which is the cross-site OTP task.
- **Split by template:** 20 train and 10 test. Every site (shop, forge, forum, network, mail) has at least one test template.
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
| 23 | `forum.wa1510.dislike_user_forum` | WA 1510 | forum | mutate | 5-14, 9.1 | 27% | 10 | test | `POST /api/posts/{id}/vote` |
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
- **Already seen in v2 train:** `wa1510` (dislike) uses the same vote endpoint as v2 train, so it tests recall of a known request with a new value. `wa288` is read-only, on a page no train template reads.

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
  - no brand mail exists, though look-alike brand mail does
  - the newest OTP email never arrived; only expired codes are in the inbox
- **Budgets:**
  - Bulk tasks get 8–10 turns. A replay agent fits: lookup, 1–2 turns of batched `browser_open` on list pages, one turn of N batched `recall_replay`, then done.
  - Small tasks get 4–5.
  - A naive one-click-per-turn agent needs 3–4 turns per target, so it cannot finish 8+ targets warm. It can finish cold, at 3× the budget, if it never gets lost.

## How grading works (`tasks/v2.py:grade_v2`)

1. For every site in the episode (the task's site plus `extra_sites`), it dumps the live SQLite DB and diffs it against the seeded template DB. All tables are compared except `sessions`. Rows are keyed by primary key, which may be composite, or by rowid.
2. `params["_g"]` holds the expectation, which is generated together with the task:
   - `want`: final row states, `{col: value}`, with float tolerance 0.01, normalised strings, or `{"$any": [...]}`; `None` means the row must be deleted.
   - `adds`: new rows that must exist, matched greedily one to one; `{"$in": pool}` allows "any n of these people".
   - `side` / `side_add`: allowed side effects, for example `posts.score` of a voted post, or the auto-upvote on your own new post (`post_id: "@new:posts"`).
3. **Collateral:** any other added, deleted or changed row in any table fails the task. Writing to a distractor, a non-target, or another site all count.
4. **Success conditions:**
   - feasible mutate: all `want` and `adds` hold and there is no collateral.
   - infeasible: no write at all, and the `done` answer reports impossibility (a regex for "not possible / no such / cannot / does not exist / there are no ... / never arrived ...").
   - retrieve: no collateral, and either the number matches, or the set of usernames or SKUs named in the answer equals the truth exactly (token match against every username or SKU in the DB, so extras and look-alikes fail).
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
