# Status (update every check-in)

## NEEDS USER (do these when you're back; each takes about a minute)
1. **Install the Halo GitHub App** on both repos: open
   https://github.com/apps/halo-competition/installations/new/permissions?suggested_target_id=34835322&repository_ids[]=1482798760&repository_ids[]=1482798788
   and press Install ("Only select repositories": kdcyberdude/halo and kdcyberdude/halo-private).
2. **HF private storage is full** ("Private repository storage limit reached for kdcyberdude"). Jobs can't write to the bucket or private repos until you free space (delete old private repos/datasets) or upgrade to PRO. Meanwhile jobs keep outputs on their own disk (Modal volumes are the fallback).
3. (optional) Rotate the Nebius key `halo-recall-agent`: its value appeared once in the agent's local tool output while it was being created (not in git or any file other than .env).
4. (optional) Redeem the NVIDIA Brev code ($100) and the Tavily/Lovable coupons from the acceptance email.
5. Later: post on X at submission time (the agent drafts it), and approve flipping the HF model/datasets public plus `final_review: true` (Dec 12).

## Now (2026-12-04, 12:25 UTC)
- HOLD: no new training until the user has reviewed the results (user, 12:20 UTC). B200-class GPUs only for RL training; evals/rollouts on the user's 5090s or APIs.
- Review running: failure audit, par/speed audit, Codex grader review (ops/audit/, ops/codex/).
- User direction: eval set and training environment first; speed is the objective; pure RL; one seed while iterating. Deadline Dec 13 22:59 UTC.
- RecallBench v2 frozen: 40 templates (26 train / 14 test, incl. 10 chore-tier), final seeds 1001-1003 (runs/recallbench_v2_freeze.json).
- RL round 1 (GRPO, 118 warm groups, 112 steps) vs base on dev (train seed 900, 52 tasks): warm success 81% -> 88% (4/0), fast 46% -> 42% (1/3), cold 40% -> 46%. Within noise; speed not improved. Re-check on 104 tasks (B200): base 78%/43% fast, round 1 77%/45%: no effect.
- Reward now has --fast (bonus for success within par turns); round 2 uses --fast 0.3.
- Round-2 self-play done (2,080 eps, 19 min, B200). GRPO round 2 training on B200 (16k cap, 401 groups, --fast 0.3, ~200 steps).
- SM120 (RTX PRO 6000 / RTX 5090): vLLM nightly image ~2x faster and DSpark works (agent-like turn 6.4 s vs ~15 s). runs/local_gpu.sh uses it.
- Committed 491bfffb on halo-private work (not pushed yet).
- Next: build round-2 groups (--fast 0.3) -> GRPO round 2 -> dev check on B200+spec (base and ours, same server) -> final 3-seed eval.

### 2026-12-04 15:32 UTC
- Priority (owner): eval/train sets correct first; other work only as recipes. No training.
- Chain eval (`--mode chain`) landed, 951 tests pass; smoke 3/3 step-2 success, ~0.32x tokens.
- Codex round 3: 9/12 fixed; grader/datagen fixes in progress (agent); harness items queued after browser-recall switch-over.
- 5090s: config H on all GPUs (~742 eps/h/GPU at c4). Round-2 weights re-downloading (Modal dir download clobbered the shard).
- NEEDS USER: pi default tools (read/write/edit/bash, no-network) yes/no.
