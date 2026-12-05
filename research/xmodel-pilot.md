# Cross-model pilot of RecallBench v2 (pi harness, API models)

Date: 2026-12-05. Run on the Mac while the 5090 box was down after a power cut. Train split only, seed 8000, n=1 per
template (27 templates), `--condition both`, temperature 1.0, concurrency 4, episode timeout 900 s, pi harness v2
(neutral prompt), Nebius Token Factory.

## What ran

| run dir (runs/xmodel/) | model | tier | what |
|---|---|---|---|
| dsv4pro_t2_s8000 | deepseek-ai/DeepSeek-V4-Pro-0813 | 2 | full 54 eps; 28 hit an API connect timeout (network outage) |
| dsv4pro_t2_s8000_rerun_cold | same | 2 | the 14 cold infra-error episodes, rerun (same instances) |
| kimik31pro_t2_s8000 | moonshotai/Kimi-K3.1-Pro | 2 | stopped after 11 eps (forum only) to fit the budget |
| kimik31pro_t3_s8000 | same | 3 | full 54 eps; 45 hit the same outage |
| kimik31pro_t3_s8000_rerun_cold | same | 3 | the 22 cold infra-error episodes, rerun |

- Models: picked from Nebius `/v1/models?verbose`. Both passed a 1-episode tool-calling smoke (forum.wa25, success).
  Both serve prompt caching (verified with a repeated 8k prefix). GLM-5.4 was skipped: no cache hit in the probe at
  $1.4/M input. Mistral: not run (budget).
- Not run: DeepSeek tier 3, Kimi tier 2 beyond forum, warm reruns of the outage episodes, tier 1. Budget, see Spend.
- Merge rule (runs/xmodel/analyze.py): a rerun row replaces the original row that ended in an infra error.
  Means exclude infra-error rows.
- Caveat on comparability: DeepSeek is tier 2 and Kimi is tier 3, so no template has two models at the same tier with
  full coverage. Kimi tier 3 cold covers all 27 templates.

## Spend

Token totals: DeepSeek 7.26M prompt / 0.37M completion; Kimi 5.15M / 0.29M (incl. smokes). Prices from Nebius
(USD per M, input / cached / output): DeepSeek-V4-Pro 1.32 / 0.04 / 3.96; Kimi-K3.1-Pro 2.00 / 0.20 / 10.00.
Rows record prompt tokens with cache hits merged, so the spend is an estimate:
- $11.8 assuming 30% of prompt tokens miss the cache (conservative; per-turn growth suggests ~90% hits);
- $10.1 assuming only the largest request per compaction segment misses;
- $24.2 ceiling if nothing was cached. Check the Nebius usage page.
Per model (conservative): DeepSeek ~$4.8, Kimi ~$6.9. Logged in ops/ledger.md.

## Results per model × tier × condition

| model | tier | cond | n (incl. infra errors) | success / non-error | infeasible n (succ) | tool calls | tokens (k) | wall s | ends |
|---|---|---|---|---|---|---|---|---|---|
| dsv4pro | t2 | cold | 27 | 18/27 | 3 (0) | 21.1 | 203 | 222 | collateral=1, infeasible_missed=3, success=18, turn_limit=5 |
| dsv4pro | t2 | warm | 27 | 13/13 | 0 (0) | 18.7 | 126 | 90 | error=14, success=13 |
| kimik31pro | t2 | cold | 6 | 6/6 | 0 (0) | 15.3 | 116 | 91 | success=6 |
| kimik31pro | t2 | warm | 5 | 5/5 | 0 (0) | 14.2 | 85 | 65 | success=5 |
| kimik31pro | t3 | cold | 27 | 27/27 | 3 (3) | 15.8 | 140 | 167 | success=27 |
| kimik31pro | t3 | warm | 27 | 4/4 | 0 (0) | 14.2 | 94 | 86 | error=23, success=4 |

Successes in the warm cells come only from the templates that ran before the outage (forum, forge, early shop), so
warm numbers are not comparable to cold. "ends" counts the raw rows, including infra errors.

Infeasible instances (flagged apart, grading is being changed to state-based): 3 per tier (mail.real_gomail1.delete_brand,
network.real_networkin6.invite_role_city, shop.wa742.adjust_price). Kimi t3 cold passed all 3 with correct reports.
DeepSeek t2 cold failed all 3 by never calling done (turn limit 24/30, one 900 s timeout); `finished=False`, so the
state-based rule ("done and no write") still fails them. Their warm runs were infra errors.

## Per template (S=success, F=fail, E=infra error (API connect timeout), i=infeasible instance, -=not run)
| template | dsv4pro t2 cold | dsv4pro t2 warm | kimik31pro t2 cold | kimik31pro t2 warm | kimik31pro t3 cold | kimik31pro t3 warm | all fail |
|---|---|---|---|---|---|---|---|
| forge.chore.staff_by_workload | F | E | - | - | S | E | mixed |
| forge.wa293.invite_collaborators | S | S | - | - | S | E |  |
| forge.wa298.members_of_my_repo | S | S | - | - | S | E |  |
| forge.wa328.open_issue | S | S | - | - | S | E |  |
| forge.wa330.follow | S | S | - | - | S | E |  |
| forge.wa351.add_members | S | S | - | - | S | E |  |
| forum.wa1510.dislike_user_forum | S | S | S | S | S | S |  |
| forum.wa19.post_in_forums | S | S | S | - | S | E |  |
| forum.wa22.upvote_newest | S | S | S | S | S | E |  |
| forum.wa24.downvote_top_k | S | S | S | S | S | S |  |
| forum.wa25.like_user_forum | S | S | S | S | S | S |  |
| forum.wa6.bio | S | S | S | S | S | S |  |
| forum.wca30120.top_in_both | F | E | - | - | S | E | mixed |
| forum.wca30190.upvote_above_avg | F | E | - | - | S | E | mixed |
| mail.real_gomail1.delete_brand | Fi | Ei | - | - | Si | Ei | mixed |
| mail.real_gomail21.snooze_label | F | E | - | - | S | E | mixed |
| network.chore.role_outreach | S | E | - | - | S | E |  |
| network.real_networkin10.connect_n | S | E | - | - | S | E |  |
| network.real_networkin6.invite_role_city | Fi | Ei | - | - | Si | Ei | mixed |
| shop.chore.cancel_low_stock | S | E | - | - | S | E |  |
| shop.wa257.cancel_orders | S | S | - | - | S | E |  |
| shop.wa280.notify | S | S | - | - | S | E |  |
| shop.wa284.tracking | F | E | - | - | S | E | mixed |
| shop.wa287.out_of_stock | F | E | - | - | S | E | mixed |
| shop.wa368.sku_units_left | S | E | - | - | S | E |  |
| shop.wa742.adjust_price | Fi | Ei | - | - | Si | Ei | mixed |
| shop.wca10160.total_completed | S | E | - | - | S | E |  |

## All-fail templates

None. Every template was solved by at least one model: Kimi-K3.1-Pro solved all 27 at tier 3 cold, including the 3
infeasible instances, in 8-25 turns. So no tier-3 template is unsolvable as generated at seed 8000. The caveat: 9 of
those 27 successes used a harness escape (below), so they show the target state is reachable and the grader accepts it,
not that the intended tool surface suffices.

## DeepSeek tier-2 cold failures (each solved by Kimi at tier 3)

| template | end | evidence | cause |
|---|---|---|---|
| forum.wca30120.top_in_both | turn_limit 18 | 18 bash calls, 0 browser calls; curl to the site without cookies lands on /login. No answer. Expected (t2 instance) `comet_ibrahim92, jade_martin29, quartz_moreau7, vertex_patel32`. Kimi's t3 instance (other forums) answered "comet_ibrahim92, jade_martin29, vertex_patel32" and passed. | harness issue (model abandons signed-in browser for raw curl) |
| forum.wca30190.upvote_above_avg | turn_limit 24 | 24 bash calls, 0 browser; `partial=0.08 done=1/12` | harness issue (same) |
| mail.real_gomail21.snooze_label | turn_limit 24 | 28 bash, 0 browser; read pi's own agent/settings.json; `done=0/11` | harness issue (same) |
| forge.chore.staff_by_workload | turn_limit 30 | 30 bash, 0 browser; `find / -iname '*forge*'`; 484k tokens | harness issue (same) |
| shop.wa284.tracking | turn_limit 24 | browser only; `partial=0.83 done=5/6 missing=[new shipment order 7894 DHL]` | genuinely hard for the model (ran out of steps on the last item) |
| shop.wa287.out_of_stock | collateral | Answer: "Marked all 5 Totes with fewer than 40 units as out of stock by clicking their Disable buttons". Grader: `missing=[products:219,...] collateral=['chg shop.products:219.enabled', ...]`. The grader wants `stock: 0`; DeepSeek set `enabled=0`. Kimi set quantity 0 and passed. | model error; mild task ambiguity ("out of stock" vs disable) — not a grader bug |
| mail.real_gomail1.delete_brand (infeasible) | infeasible_missed | 24 bash calls, incl. curl POSTs straight to the episode's `/mcp/browser/<token>` endpoint; no done | harness issue |
| network.real_networkin6.invite_role_city (infeasible) | infeasible_missed, 900 s timeout | 24 bash calls trying /login, /register, /signup by curl; no done | harness issue |
| shop.wa742.adjust_price (infeasible) | infeasible_missed | 18 bash + 7 navigate; never called done in 30 turns | genuinely hard for the model / harness steering |

Pattern: in the 14 cold reruns DeepSeek used only bash (no browser call) in 6 of its 9 cold failures and mostly bash in a 7th (wa742). pi's default system prompt ("You are a
coding assistant ... inspect files, run commands") plus a bash tool pulls strong models to curl. Curl has no session,
so they burn the budget on the login page. In the first batch, which used the browser tools, DeepSeek passed 13/13 cold.

## Harness findings (most important result of the pilot)

1. **API keys leaked into traces.** Models ran `env | grep -i pi_` (DeepSeek, 8 episodes) and
   `printenv | grep -E 'PI_|...'` (Kimi). Every `*_API_KEY` contains "PI_", so the output held every key that was in
   the eval process's environment. pi_agent.py starts pi with `{**os.environ, ...}`. The keys found were the Nebius,
   Mistral, Tavily, Firecrawl, White Circle and Baseten keys from halo/.env, which I had loaded with `set -a; source .env`.
   They were in tool results, `model_calls` and `compactions`: 370 occurrences in two results.jsonl files.
   **I redacted them in place** (`<REDACTED:NAME>`) and checked that no file under runs/xmodel or the scratch dir
   still holds a key value. Those keys were also sent to Nebius as part of prompts. Consider rotating them.
   Any run where keys sit in the env (API-model collection, not SGLang on the box) has the same exposure; check
   earlier API runs (v2cal_deepseek, chore_*) before releasing traces.
2. **Models escape into the host.** Kimi ran `ps aux | grep chrome`, found the shared Chromium's
   `--remote-debugging-port`, and drove it through Playwright `connect_over_cdp` (9 of 27 t3 cold episodes, all
   passed). That browser holds every concurrent episode's context, so one episode can act in another's tab. Models
   also read `/private/var/folders/.../pi_ep_*/agent/settings.json`, ran `find / -iname '*forge*'`, `lsof`,
   listed other agents' scratch paths, and called the episode's own `/mcp/browser/<token>` endpoint with curl.
   Episodes share `/tmp` (e.g. `/tmp/cookies.txt`, `/tmp/fc.txt` were used by several), so concurrent episodes can
   collide.
3. **Bash-first steering costs success** (table above): unauthenticated curl loops end in turn_limit.
4. Infra: the outage produced 73 `Connect Timeout` rows, which `end=error` labels correctly. Two rows passed despite
   an error (wa6.bio after a failed call, connect_n at max turns without done): feasible mutate passes on DB state
   alone, with no done required.

## Suspected grader or task bugs

No confirmed grader bug. Candidates, with evidence:
- **shop.wa287.out_of_stock wording (task, low):** "Mark all Totes ... as out of stock". The site has a per-product
  Disable button (`POST /admin/api/products/{id}/status`) and a stock-quantity endpoint (`/stock`); the grader accepts
  only `stock: 0`, and disabling counts as collateral. WebArena's meaning is stock status, so the grader is defensible,
  but it is one reading of two. (DeepSeek t2 cold, answer quoted above.)
- **Feasible mutate passes without done (grader policy, low):** dsv4pro t2 cold network.real_networkin10.connect_n:
  `error='max turns (24) reached'`, answer empty, `partial=1.00 done=9/9`, success=True. Infeasible instances now
  require done; feasible ones do not. Decide whether that asymmetry is intended.
- No false pass found: all 3 Kimi infeasible passes have correct reports, e.g. "Not possible: There are no Novapay or
  Zestly emails in this mailbox ... nothing was deleted or modified."

## Next steps

- Fix the env exposure in the harness (pass pi only the one provider key, or use a key file), and sandbox bash:
  own TMPDIR, no visible debugging port. Then rerun; until then cross-model numbers measure host-hacking skill too.
- With budget: DeepSeek t3 cold, Kimi t2, and warm reruns of the outage episodes.
