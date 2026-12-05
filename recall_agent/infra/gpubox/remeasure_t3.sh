#!/usr/bin/env bash
# Re-measure the 19 templates whose tier 3 was redesigned (BENCH_REV 2026-12-05.2), base Mini, pi harness, tier 3,
# cold+warm, non-frozen seeds. Same settings as baseline_tiers.sh.
#   python3 gq.py add --gpu any t3new-test-s7000 'SPLIT=test SEED=7000 bash /alex/halo/gpubox/remeasure_t3.sh'
set -uo pipefail
: "${SPLIT:?}" "${SEED:?}"
T_TEST=forge.chore.assign_to_author,forge.wa354.star_top,mail.real_otp.verify,network.real_networkin1.follow_companies,shop.wa240.order_address,shop.wa288.count_reviews_term,forum.wa4.subscribe_from_post
T_TRAIN=mail.real_gomail21.snooze_label,network.real_networkin6.invite_role_city,shop.chore.cancel_low_stock,shop.wca10160.total_completed,forum.wa1510.dislike_user_forum,forum.wa19.post_in_forums,forum.wa22.upvote_newest,forum.wa24.downvote_top_k,forum.wa25.like_user_forum,forum.wa6.bio,forum.wca30120.top_in_both,forum.wca30190.upvote_above_avg
[ "$SPLIT" = test ] && t=$T_TEST || t=$T_TRAIN
out=/alex/halo/runs/t3_remeasure/base_t3new_${SPLIT}_s${SEED}
mkdir -p "$(dirname "$out")"
cd /alex/halo/recall_agent && RECALLBENCH_TIER=3 OPENAI_API_KEY=x ~/.local/bin/uv run python -m recall_agent.eval \
  --base-url "$BASE_URL" --model mini --harness pi --seed "$SEED" --split "$SPLIT" --version 2 --n-per-template 2 \
  --templates "$t" --condition both --episode-timeout 1500 --temperature 1.0 --concurrency 4 --out "$out"
