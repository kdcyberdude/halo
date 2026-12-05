# Tier baseline: base Inkling 2 Mini, pi harness v3 (Dec 5, 2026)

Setup: pi's default system prompt, temperature 1.0, 2 items per template x 3 non-frozen seeds (7000-7002) per tier, cold and warm. 1,436 episodes, 0 harness errors. Full per-template table: research/tier-baseline-table.txt.

| split | tier | cold | warm | n per condition |
|---|---|---|---|---|
| test | 1 | 0.81 | 0.90 | 78 |
| test | 2 | 0.76 | 0.87 | 76 |
| test | 3 | 0.65 | 0.87 | 78 |
| train | 1 | 0.73 | 0.89 | 162 |
| train | 2 | 0.66 | 0.75 | 162 |
| train | 3 | 0.57 | 0.74 | 162 |

Findings
- Levels are ordered overall (cold drops 0.81 -> 0.65 on test, 0.73 -> 0.57 on train), but many templates are flat.
- Saturated across all tiers (cold >= 0.83 everywhere): forum (9 of 11), forge.wa354.star_top, forum.wa4, shop.wa240, shop.wca10160, mail.real_otp.verify, network follow_companies, snooze_label.
- Warm (recall memory) beats cold at every tier; the gap widens at tier 3 on test (0.65 -> 0.87).
- Step-limit failures ("L") dominate the failures; no format or harness errors.

Action (decisions.md, Dec 5 04:10): tier 3 redesigned for the saturated templates (forum done; non-forum in progress), tiers 1-2 unchanged. Re-measure only changed templates at tier 3, then re-freeze.
