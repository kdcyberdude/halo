"""The training loop's parts, one at a time (recall_agent/train; design in ops/training-recipe.md). CPU only."""
import asyncio
import json
import random
import socket
import struct
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from recall_agent.train import buffer, fake, fold, serving, tb
from recall_agent.train.actor import Actor, to_record
from recall_agent.train.config import GPUS, Config, load
from recall_agent.train.curriculum import (HINT_PREFIX, Curriculum, Job, check_seed, hint_for, task_size,
                                           train_templates, with_hint)
from recall_agent.train.gateway import Gateway
from recall_agent.train.reward import episode_reward, group_advantages, partial_credit, z_norm

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ep(success=True, turns=80, calls=120, tokens=15000, errors=0, cond="cold", detail="", par=30, **kw) -> dict:
    return {"success": success, "n_turns": turns, "n_tool_calls": calls, "gen_tokens": tokens, "n_tool_errors": errors,
            "condition": cond, "grade_detail": detail, "par_turns": par, **kw}


# ---------------------------------------------------------------------------------------------- reward
def test_any_success_outranks_any_failure():
    cfg = Config()
    worst_win = episode_reward(ep(turns=400, calls=900, tokens=300000, errors=50), cfg)
    best_fail = episode_reward(ep(False, turns=1, calls=1, tokens=10, detail="partial=1.00 done=9/9 missing=[] collateral=[] "), cfg)
    assert worst_win == 1 - cfg.r_cap and best_fail == cfg.r_partial and worst_win > best_fail


def test_fewer_tool_calls_turns_and_tokens_score_higher_on_success():
    cfg = Config()
    base = episode_reward(ep(), cfg)
    assert episode_reward(ep(calls=60), cfg) > base
    assert episode_reward(ep(turns=40), cfg) > base
    assert episode_reward(ep(tokens=5000), cfg) > base
    assert episode_reward(ep(errors=3), cfg) < base


def test_a_fast_wrong_done_scores_no_better_than_a_slow_failure():
    cfg = Config()
    assert episode_reward(ep(False, turns=2, calls=2, tokens=50), cfg) == episode_reward(ep(False, turns=300, calls=500, tokens=90000), cfg) == 0.0


def test_partial_credit_is_zero_with_collateral_damage():
    assert partial_credit("partial=0.50 done=5/10 missing=[] collateral=[] ") == 0.5
    assert partial_credit("partial=0.50 done=6/10 missing=[] collateral=['order 7'] ") == 0.0
    assert partial_credit("") == 0.0


def test_the_fast_bonus_is_warm_only_and_needs_par():
    cfg = Config()
    assert episode_reward(ep(cond="warm", turns=20, par=30), cfg) - episode_reward(ep(cond="cold", turns=20, par=30), cfg) == pytest.approx(cfg.r_fast)
    assert episode_reward(ep(cond="warm", turns=40, par=30), cfg) == episode_reward(ep(cond="cold", turns=40, par=30), cfg)


def test_the_old_constants_cannot_tell_v3_successes_apart_and_the_new_ones_can():
    from recall_agent.datagen.build_grpo import reward as old

    assert old(True, 60, 9000, 0) == old(True, 160, 30000, 2) == 0.6  # both at the 0.4 cap
    cfg = Config()
    assert episode_reward(ep(turns=60, calls=80, tokens=9000), cfg) > episode_reward(ep(turns=160, calls=260, tokens=30000, errors=2), cfg) + 0.1


def test_z_norm_is_the_sample_std_form():
    adv = z_norm([1.0, 0.0])
    assert adv == pytest.approx([0.5 / (0.5 ** 0.5 + 1e-4), -0.5 / (0.5 ** 0.5 + 1e-4)])
    assert sum(z_norm([0.9, 0.7, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-9)


def test_all_fail_and_all_pass_groups_are_dropped_and_mixed_groups_kept():
    cfg = Config()
    assert group_advantages([ep(False), ep(False), ep(False)], cfg) == (None, "all_fail")
    assert group_advantages([ep(), ep(calls=50)], cfg) == (None, "all_pass")
    adv, why = group_advantages([ep(), ep(False), ep(False), ep(calls=40)], cfg)
    assert why == "ok" and adv[3] > adv[0] > 0 > adv[1] == adv[2]
    assert group_advantages([ep()], cfg) == (None, "too_small")
    kept, why = group_advantages([ep(), ep(calls=50)], Config(keep_all_pass=True))
    assert why == "ok" and kept[1] > 0 > kept[0]  # with the flag: the cheaper success is preferred


def test_an_all_fail_group_with_different_partial_credit_is_a_signal_only_when_partial_credit_is_on():
    eps = [ep(False, detail="partial=0.80 done=8/10 missing=[] collateral=[] "), ep(False, detail="partial=0.00 done=0/10 missing=[] collateral=[] ")]
    adv, why = group_advantages(eps, Config())
    assert why == "ok" and adv[0] > 0 > adv[1]
    assert group_advantages(eps, Config(r_partial=0.0)) == (None, "all_fail")


# ---------------------------------------------------------------------------------------------- config
def test_gpu_profiles_say_which_cards_can_train():
    assert [g for g, p in GPUS.items() if p["trainer"]] == ["rtx6000", "h200", "b200"]
    assert GPUS["h100"]["fit"] == 0.0 and GPUS["rtx6000"]["fit"] > 0.95
    for p in GPUS.values():  # the cap follows from the measured line: 49.2 GiB + 1.27 GiB per 1k tokens, 4 GiB spare
        assert p["row_cap"] <= min(32768, max(0, (p["gib"] - 4.0 - 49.2) / 1.27 * 1000))


def test_config_refuses_unknown_keys_eval_seeds_and_singleton_groups(tmp_path):
    with pytest.raises(ValueError, match="unknown config keys"):
        load(None, rows_per_rond=3)
    with pytest.raises(ValueError, match="forbidden seeds"):
        Config(seed_start=1000, seed_end=1100)
    with pytest.raises(ValueError, match="samples"):
        Config(samples=1)
    p = tmp_path / "c.yaml"
    p.write_text("trainer_gpu: h200\nsamples: 6\n")
    cfg = load(str(p), samples=5)
    assert (cfg.trainer_gpu, cfg.samples, cfg.cap, cfg.round_rows) == ("h200", 5, 32768, 96)


# ---------------------------------------------------------------------------------------------- curriculum
def small_cfg(tmp_path, **kw) -> Config:
    base = dict(run_dir=str(tmp_path), samples=2, conditions=("cold",), window=4, candidates=4, extra={"natural_share": 0.0})
    return Config(**{**base, **kw})


def group_records(jobs, wins: int) -> list[dict]:
    return [{"task_id": j.task.task_id, "template_id": j.task.template_id, "seed": j.task.seed, "condition": j.condition,
             "level": j.level, "hint": j.hint, "success": k < wins, "error": None} for k, j in enumerate(jobs)]


def test_training_templates_are_the_pool_minus_the_test_templates_and_all_train_split():
    from recall_agent.tasks import TEMPLATES

    cfg = Config()
    templates = train_templates(ROOT / cfg.pool_file, ROOT / cfg.test_pool_file)
    test = set((ROOT / cfg.test_pool_file).read_text().split())
    assert len(templates) == 55 and not set(templates) & test
    assert all(TEMPLATES[t].split == "train" and TEMPLATES[t].version == 3 for t in templates)


def test_eval_seeds_and_seeds_whose_sibling_data_is_an_eval_seed_are_refused():
    with pytest.raises(ValueError, match="forbidden"):
        Config(seed_start=900, seed_end=1100)
    cfg = SimpleNamespace(seed_start=1, seed_end=40000, forbidden_seeds=(30001,))
    # the frozen generator derives data seeds from a task seed: seed + 4241 + 10007*j (siblings), seed + 7919 (library)
    for seed in (30001, 30001 - 4241, 30001 - 4241 - 10007, 30001 - 4241 - 2 * 10007, 30001 - 7919):
        with pytest.raises(ValueError, match="forbidden"):
            check_seed(seed, cfg)
    check_seed(30002, cfg)
    with pytest.raises(ValueError, match="outside"):
        check_seed(40001, cfg)
    for seed in (20000, 23999):
        check_seed(seed, Config())


def test_seeds_are_fresh_every_time_also_after_a_restart(tmp_path):
    cfg = small_cfg(tmp_path)
    seen = []

    def make(tid, seed):
        seen.append(seed)
        return fake.make_fake_task(tid, seed)

    cur = Curriculum(cfg, ["shop.v3.a", "mail.v3.b"], make, tmp_path / "cur.json")
    for _ in range(5):
        cur.next_jobs()
    again = Curriculum(cfg, ["shop.v3.a", "mail.v3.b"], make, tmp_path / "cur.json")
    for _ in range(5):
        again.next_jobs()
    assert len(seen) == len(set(seen)) == 40 and min(seen) == cfg.seed_start and max(seen) <= cfg.seed_end


def test_level_zero_takes_the_smallest_candidate_and_the_top_level_any(tmp_path):
    cfg = small_cfg(tmp_path)
    made = []

    def make(tid, seed):
        made.append(fake.make_fake_task(tid, seed))
        return made[-1]

    cur = Curriculum(cfg, ["shop.v3.a"], make, tmp_path / "cur.json")
    for _ in range(6):
        del made[:]
        jobs = cur.next_jobs()
        assert len(made) == 4 and jobs[0].size == min(task_size(t) for t in made)
        assert [j.sample for j in jobs] == [0, 1] and len({j.group for j in jobs}) == 1
    cur.level = len(cfg.levels) - 1
    del made[:]
    cur.next_jobs()
    assert len(made) == 1  # the natural distribution: one instance, no size filter


def test_the_level_rises_with_the_rolling_solve_rate_and_falls_back(tmp_path):
    cur = Curriculum(small_cfg(tmp_path, hints=False), ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur.json")
    for _ in range(4):
        cur.record_group(group_records(cur.next_jobs(), wins=2))
    assert cur.level == 1 and cur.rolling() is None  # promoted; the window starts over at the new level
    for _ in range(4):
        cur.record_group(group_records(cur.next_jobs(), wins=0))
    assert cur.level == 0


def test_a_middling_solve_rate_still_reaches_the_top_level_and_a_failing_one_does_not(tmp_path):
    cfg = small_cfg(tmp_path, hints=False, max_dwell=6)
    cur = Curriculum(cfg, ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur.json")
    for n in range(1, 19):  # one group in four is solved: 0.25 is under promote_at and over demote_at
        cur.record_group(group_records(cur.next_jobs(), wins=n % 2 * 2 if n % 4 < 2 else 0))
        assert cur.level == n // 6
    assert cur.level == len(cfg.levels) - 1
    cur = Curriculum(cfg, ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur2.json")
    for _ in range(20):
        cur.record_group(group_records(cur.next_jobs(), wins=0))
    assert cur.level == 0 and cur.dwell == 20


def test_hints_from_the_start_fade_out_and_the_batch_sentence_joins_later_on_multi_item_tasks(tmp_path):
    from recall_agent.train.curriculum import BATCH_HINT, HINT_PREFIX
    cfg = small_cfg(tmp_path, hints=True, extra={"natural_share": 0.0, "hint_start": 1.0, "hint_fade_groups": 6})
    cur = Curriculum(cfg, ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur.json")
    assert cur.hint_share() == 1.0
    jobs = cur.next_jobs()
    assert jobs[0].hint and BATCH_HINT not in jobs[0].hint and HINT_PREFIX in jobs[0].task.intent
    level = cur.level
    for _ in range(3):
        cur.record_group(group_records(cur.next_jobs(), wins=2))
    assert cur.level == level and cur.hint_share() == 0.5  # every finished group advances the fade
    sized = [j for j in (cur.next_jobs()[0] for _ in range(40)) if j.hint and j.size >= 3]
    assert all(BATCH_HINT in j.hint for j in sized)
    cur.n_groups = 6
    assert cur.hint_share() == 0.0 and not any(cur.next_jobs()[0].hint for _ in range(20))


def test_an_all_fail_group_is_retried_once_with_a_hint_that_never_moves_the_level(tmp_path):
    cfg = small_cfg(tmp_path, hints=True)
    cur = Curriculum(cfg, ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur.json", {"templates": {"shop.v3.a": "use the bulk form"}})
    jobs = cur.next_jobs()
    cur.record_group(group_records(jobs, wins=0))
    retry = cur.next_jobs()
    assert retry[0].hint == "use the bulk form" and retry[0].task.task_id == jobs[0].task.task_id
    assert retry[0].task.intent == jobs[0].task.intent + HINT_PREFIX + "use the bulk form"
    assert retry[0].group != jobs[0].group and retry[0].group.endswith("|hint")
    window = list(cur.window)
    cur.record_group(group_records(retry, wins=2))
    assert list(cur.window) == window and cur.stats["shop.v3.a"] == [0, 2] and not cur.hint_queue
    assert cur.next_jobs()[0].hint == ""  # no second hinted retry of the same task
    assert hint_for("mail.v3.x", {}) and hint_for("mail.v3.x", {"default": "d"}) == "d"


def test_a_test_split_task_is_refused(tmp_path):
    def make(tid, seed):
        return SimpleNamespace(**{**vars(fake.make_fake_task(tid, seed)), "split": "test"})

    cur = Curriculum(small_cfg(tmp_path), ["shop.v3.a"], make, tmp_path / "cur.json")
    with pytest.raises(AssertionError, match="non-train"):
        cur.next_jobs()


def test_a_real_training_task_is_generated_from_the_frozen_generator_and_hinted_without_touching_it():
    from recall_agent.train.actor import make_real_task

    task = make_real_task("cross.v3.crm_import_customers", 20000)
    assert task.task_id == "cross.v3.crm_import_customers:20000:0" and task.split == "train" and task_size(task) > 0
    hinted = with_hint(task, "check the totals")
    assert hinted.intent.endswith(HINT_PREFIX + "check the totals") and hinted.params is task.params and not task.intent.endswith("totals")


# ---------------------------------------------------------------------------------------------- buffer
def payload_of(n_calls: int, version=0, tokens=1000) -> dict:
    """An episode whose history is rewritten every second call, as fake.fake_episodes builds it."""
    system, user = {"role": "system", "content": "sys"}, {"role": "user", "content": "Task: do it" + HINT_PREFIX + "h1"}
    segs = []
    for j in range(n_calls):
        if j % 2 == 0:
            segs.append({"first_call": j, "prompt": [system, user, {"role": "user", "content": f"summary {j}"}],
                         "completion": [], "calls": [], "images": False})
        else:
            segs[-1]["completion"].append({"role": "tool", "tool_call_id": f"c{j - 1}", "content": "ok"})
        segs[-1]["calls"].append(len(segs[-1]["completion"]))
        segs[-1]["completion"].append({"role": "assistant", "content": f"step {j}", "tool_calls": [
            {"id": f"c{j}", "type": "function", "function": {"name": "browser_click", "arguments": json.dumps({"ref": j})}}]})
    versions = version if isinstance(version, list) else [version] * n_calls
    return {"segments": segs, "n_requests": n_calls, "tools": fake.TOOLS,
            "calls": [{"version": v, "prompt_tokens": tokens, "completion_tokens": 10} for v in versions]}


def run_of(counts, versions=None) -> dict:
    """An episode pi never rewrote: one run of calls, each request the one before plus its reply and tool result.
    counts: (prompt_tokens, completion_tokens) of each call, as the gateway records them."""
    seg = {"first_call": 0, "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Task: do it"}],
           "completion": [], "calls": [], "images": False}
    for j in range(len(counts)):
        if j:
            seg["completion"].append({"role": "tool", "tool_call_id": f"c{j - 1}", "content": f"result {j - 1}"})
        seg["calls"].append(len(seg["completion"]))
        seg["completion"].append({"role": "assistant", "content": f"step {j}", "tool_calls": [
            {"id": f"c{j}", "type": "function", "function": {"name": "browser_click", "arguments": json.dumps({"ref": j})}}]})
    return {"segments": [seg], "n_requests": len(counts), "tools": fake.TOOLS,
            "calls": [{"version": v, "prompt_tokens": p, "completion_tokens": q}
                      for v, (p, q) in zip(versions or [0] * len(counts), counts)]}


GROWING = [(1000, 50), (1100, 50), (1300, 50), (1600, 50), (9800, 50), (9900, 50), (10000, 50)]  # prompt, reply tokens


def add_group(store, name: str, outcomes, *, n_calls=8, version=0, hint="", tokens=1000, t=0.0, cond="cold", payload=None):
    for k, success in enumerate(outcomes):
        rec = ep(success, cond=cond, eid=f"{name}-s{k}", group=name, task_id=name, template_id="shop.v3.a", site="shop",
                 seed=20000, sample=k, level=0, size=5, hint=hint, end="success" if success else "wrong_done",
                 n_compactions=0, n_replays=0, loop_stop=False, wall_time_s=1.0, prompt_tokens=0, completion_tokens=0,
                 v_min=version if isinstance(version, int) else min(version), v_max=version if isinstance(version, int) else max(version),
                 n_calls=n_calls, error=None, t=t)
        store.add(rec, payload or payload_of(n_calls, version, tokens))


def round_cfg(tmp_path, **kw) -> Config:
    base = dict(run_dir=str(tmp_path), samples=2, min_rows=1, rows_per_round=1000, rows_per_episode=4, row_cap=5000)
    return Config(**{**base, **kw})


def test_each_call_is_a_row_with_the_prompt_as_sent_and_only_its_own_reply():
    calls = buffer.episode_calls(payload_of(5))
    assert [c["c"] for c in calls] == [0, 1, 2, 3, 4] and [c["request"] for c in calls] == [0, 1, 2, 3, 4]
    assert [m["content"] for m in calls[0]["prompt"]] == ["sys", "Task: do it" + HINT_PREFIX + "h1", "summary 0"]
    # the second call of a segment saw the first reply and its tool result; the next segment starts over
    assert [m["role"] for m in calls[1]["prompt"]] == ["system", "user", "user", "assistant", "tool"]
    assert [m["content"] for m in calls[2]["prompt"]] == ["sys", "Task: do it" + HINT_PREFIX + "h1", "summary 2"]
    for j, c in enumerate(calls):
        assert len(c["completion"]) == 1 and c["completion"][0]["content"] == f"step {j}"
        assert c["completion"][0]["tool_calls"][0]["function"]["arguments"] == {"ref": j}  # a dict for the template
    segments = buffer.episode_calls(payload_of(5), "segment")
    assert [len(s["completion"]) for s in segments] == [3, 3, 1] and [s["request"] for s in segments] == [1, 3, 4]


def test_a_round_carries_the_episodes_advantage_on_every_call_and_weights_that_undo_the_subsampling(tmp_path):
    cfg = round_cfg(tmp_path)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=8)
    rows, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    assert len(rows) == 8 and meta["stats"]["rows"] == 8 and meta["groups"] == ["g1"]
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["meta"]["eid"], []).append(r)
    win, lose = by_ep["g1-s0"], by_ep["g1-s1"]
    assert len({r["advantages"][0] for r in win}) == 1 and win[0]["advantages"][0] == pytest.approx(0.7070, abs=1e-3)
    assert len({r["advantages"][0] for r in lose}) == 1 and lose[0]["advantages"][0] == pytest.approx(-0.7070, abs=1e-3)
    # 4 of 8 eligible calls sampled: each weighs 2/G, i.e. group_size = G / 2 = 1
    assert {r["group_sizes"][0] for r in rows} == {1.0}
    assert all(len(r["completions"]) == 1 and len(r["completions"][0]) == 1 and r["tools"] == fake.TOOLS for r in rows)
    assert len({(r["meta"]["eid"], r["meta"]["c"]) for r in rows}) == 8


def test_later_rounds_take_other_calls_then_retire_the_group(tmp_path):
    cfg = round_cfg(tmp_path)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=8)
    first, _ = buffer.build_round(tmp_path, cfg, 1, 0)
    second, _ = buffer.build_round(tmp_path, cfg, 2, 1)
    ids = lambda rows: {(r["meta"]["eid"], r["meta"]["c"]) for r in rows}  # noqa: E731
    assert len(ids(first) | ids(second)) == 16 and not ids(first) & ids(second)
    assert buffer.build_round(tmp_path, cfg, 3, 2) is None  # max_group_uses = 2
    again, _ = buffer.build_round(tmp_path, cfg, 1, 0)
    assert again == first  # a restarted trainer gets the round it was on, not a new draw


def test_rows_older_than_max_staleness_are_dropped_per_call_and_staleness_is_recorded(tmp_path):
    cfg = round_cfg(tmp_path, max_staleness=2, rows_per_episode=100)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=6, version=[1, 1, 2, 3, 4, 5])
    rows, meta = buffer.build_round(tmp_path, cfg, 6, 5)
    assert sorted({r["meta"]["version"] for r in rows}) == [3, 4, 5] and meta["staleness"] == {"0": 2, "1": 2, "2": 2}
    assert meta["stats"]["call_stale"] == 6
    add_group(store, "old", [True, False], n_calls=6, version=0)
    assert buffer.build_round(tmp_path, cfg, 7, 5) is None  # g1's calls are used, and every call of "old" is stale


def test_stale_rows_can_be_down_weighted(tmp_path):
    cfg = round_cfg(tmp_path, stale_decay=0.5, rows_per_episode=100)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=2, version=[3, 5])
    rows, _ = buffer.build_round(tmp_path, cfg, 6, 5)
    assert {r["meta"]["staleness"]: r["group_sizes"][0] for r in rows} == {0: 2.0, 2: 8.0}  # weight x 0.25


def test_calls_over_the_gpus_row_cap_are_dropped_and_counted_not_truncated(tmp_path):
    cfg = round_cfg(tmp_path, row_cap=900)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=4, tokens=1000)
    assert buffer.build_round(tmp_path, cfg, 1, 0) is None
    add_group(store, "g2", [True, False], n_calls=4, tokens=800)
    rows, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    assert {r["meta"]["group"] for r in rows} == {"g2"} and meta["stats"]["call_over_cap"] == 8 and meta["tokens_max"] == 810


def test_windows_cut_a_run_at_the_completion_cap_and_hold_every_call_exactly_once():
    payload = run_of(GROWING)
    calls = buffer.episode_calls(payload)
    windows = buffer.episode_calls(payload, "segment", 500, 30000)
    assert [(w["c"], w["n_calls"], w["first"], w["request"]) for w in windows] == [(0, 3, 0, 2), (3, 1, 3, 3), (4, 3, 4, 6)]
    for w in windows:
        a, b = w["first"], w["request"]
        assert GROWING[b][0] + GROWING[b][1] - GROWING[a][0] <= 500  # the replies and the tool results between them
        assert w["prompt"] == calls[a]["prompt"]  # the first call's prompt, exactly as sent
        assert [m["role"] for m in w["completion"]] == ["assistant", "tool"] * (b - a) + ["assistant"]
        assert [m for m in w["completion"] if m["role"] == "assistant"] == [calls[j]["completion"][0] for j in range(a, b + 1)]
        assert w["prompt"] + w["completion"] == calls[b]["prompt"] + calls[b]["completion"]  # = the last call, whole
    assert sorted(j for w in windows for j in range(w["c"], w["c"] + w["n_calls"])) == list(range(7))
    assert [w["n_calls"] for w in buffer.episode_calls(payload, "segment", 20000, 30000)] == [7]
    # the row cap cuts too: a call over it is alone (and then dropped by the round builder, as a call row is)
    assert [w["n_calls"] for w in buffer.episode_calls(payload, "segment", 20000, 5000)] == [4, 1, 1, 1]
    # a reply over the completion cap on its own is a window of one
    big = buffer.episode_calls(run_of([(1000, 50), (1100, 600), (1800, 50), (1900, 50)]), "segment", 500, 30000)
    assert [(w["c"], w["n_calls"]) for w in big] == [(0, 1), (1, 1), (2, 2)]


def test_a_window_has_its_first_calls_id_and_a_segment_without_token_counts_stays_one_row_per_call():
    payload = payload_of(5)  # pi rewrote history twice: runs of 2, 2 and 1 calls
    windows = buffer.episode_calls(payload, "segment", 8000, 30000)
    assert [(w["c"], w["n_calls"], w["request"]) for w in windows] == [(0, 2, 1), (2, 2, 3), (4, 1, 4)]
    calls = buffer.episode_calls(payload)
    for broken in ({**payload, "n_requests": 6},  # the gateway's records do not line up with the requests
                   {**payload, "calls": []},
                   {**payload, "calls": [{**c, "prompt_tokens": 0} for c in payload["calls"]]}):  # no count came back
        assert buffer.episode_calls(broken, "segment", 8000, 30000) == calls
    partly = {**payload, "calls": [{**c, "prompt_tokens": 0 if j == 2 else 1000} for j, c in enumerate(payload["calls"])]}
    rows = buffer.episode_calls(partly, "segment", 8000, 30000)  # only the run with the missing count falls back
    assert [(w["c"], w.get("n_calls")) for w in rows] == [(0, 2), (2, None), (3, None), (4, 1)] and rows[1:3] == calls[2:4]


def test_a_round_of_windows_is_as_stale_as_its_first_call_and_weighs_each_call_as_the_call_unit_does(tmp_path):
    versions = [3, 3, 4, 4, 5, 5, 5]

    def build(where, **kw):
        cfg = round_cfg(where, completion_cap=500, row_cap=30000, **kw)
        add_group(buffer.EpisodeStore(where), "g1", [True, False], n_calls=7, version=versions, payload=run_of(GROWING, versions))
        return buffer.build_round(where, cfg, 6, 5)

    rows, meta = build(tmp_path / "all", row_unit="segment", rows_per_episode=3, max_staleness=2)
    assert len(rows) == 6 and meta["stats"]["calls_eligible"] == 6 and meta["staleness"] == {"0": 2, "1": 2, "2": 2}
    for r in rows:
        m = r["meta"]
        a, b = m["requests"]
        assert (m["c"], m["n_calls"]) == (a, b - a + 1) and (a, b) in ((0, 2), (3, 3), (4, 6))
        assert m["version"] == versions[a] and m["staleness"] == 5 - versions[a] and m["versions"] == [versions[a], versions[b]]
        assert m["tokens"] == sum(GROWING[b]) and m["completion_tokens"] == sum(GROWING[b]) - GROWING[a][0]
        assert m["reply_tokens"] == 50 * m["n_calls"]  # what the server generated: the tokens the loss is on
        assert r["group_sizes"] == [2.0] and len(r["completions"]) == 1 and len(r["completions"][0]) == 2 * m["n_calls"] - 1
    # the window (0, 2) holds calls of versions 3, 3, 4: at max_staleness 1 it goes, though its last call is young enough
    rows, meta = build(tmp_path / "stale", row_unit="segment", rows_per_episode=3, max_staleness=1)
    assert sorted(r["meta"]["requests"] for r in rows) == [[3, 3], [3, 3], [4, 6], [4, 6]] and meta["stats"]["call_stale"] == 2

    # weights: 2 of an episode's 3 windows, each 3/2 times heavier, whatever its size (Halo sums a row's reply tokens)
    def weight_of_calls(rows):  # per episode: sum over its rows of (row weight x calls the row trains)
        total = {}
        for r in rows:
            total[r["meta"]["eid"]] = total.get(r["meta"]["eid"], 0.0) + 2 / r["group_sizes"][0] * r["meta"].get("n_calls", 1)
        return list(total.values())

    seen = []
    for seed in range(150):
        rows, _ = build(tmp_path / f"w{seed}", row_unit="segment", rows_per_episode=2, max_staleness=2, seed=seed)
        assert all(r["group_sizes"][0] == pytest.approx(2 / 1.5) for r in rows)
        seen += [round(w, 6) for w in weight_of_calls(rows)]
    assert set(seen) == {6.0, 9.0}  # windows of 3 + 1 calls, or 3 + 3
    calls, _ = build(tmp_path / "calls", row_unit="call", rows_per_episode=2, max_staleness=2)
    assert weight_of_calls(calls) == [7.0, 7.0]  # the call unit: 2 of 7 calls at 7/2 each
    assert sum(seen) / len(seen) == pytest.approx(7.0, abs=0.3)  # the same in expectation: every call weighs 1/G


def test_a_reply_over_the_completion_cap_is_dropped_and_counted_and_no_call_trains_twice(tmp_path):
    counts = [(1000, 50), (1100, 600), (1800, 50), (1900, 50)]  # windows (0, 0), (1, 1): one reply of 600, (2, 3)
    cfg = round_cfg(tmp_path, row_unit="segment", completion_cap=500, rows_per_episode=1)
    add_group(buffer.EpisodeStore(tmp_path), "g1", [True, False], n_calls=4, payload=run_of(counts))
    first, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    assert meta["stats"]["call_over_completion_cap"] == 2 and meta["stats"]["calls_eligible"] == 4
    assert all(tuple(used) in ((0,), (2, 3)) for used in meta["used"].values())  # every call a window holds is used up
    second, _ = buffer.build_round(tmp_path, cfg, 2, 1)
    trained = [(r["meta"]["eid"], j) for r in first + second for j in range(r["meta"]["c"], r["meta"]["c"] + r["meta"]["n_calls"])]
    assert sorted(trained) == [(e, j) for e in ("g1-s0", "g1-s1") for j in (0, 2, 3)]
    # rounds built per call earlier in the run count too: a window holding a call that was trained is not taken
    mixed = tmp_path / "mixed"
    add_group(buffer.EpisodeStore(mixed), "g1", [True, False], n_calls=7, payload=run_of(GROWING))
    per_call, _ = buffer.build_round(mixed, round_cfg(mixed, row_cap=30000, rows_per_episode=1), 1, 0)
    windows, _ = buffer.build_round(
        mixed, round_cfg(mixed, row_cap=30000, row_unit="segment", completion_cap=500, rows_per_episode=3), 2, 1)
    done = {(r["meta"]["eid"], r["meta"]["c"]) for r in per_call}
    assert len(windows) == 4 and not done & {(r["meta"]["eid"], j) for r in windows
                                             for j in range(r["meta"]["c"], r["meta"]["c"] + r["meta"]["n_calls"])}


def test_the_cloud_runs_config_trains_windows_the_trainer_can_hold():
    import yaml

    cfg = load(str(ROOT / "runs/train/configs/hf-rollout.yaml"))
    halo = yaml.safe_load((ROOT / "runs/train/configs/halo-trainer.yaml").read_text())
    assert (cfg.row_unit, cfg.rows_per_episode, cfg.max_staleness) == ("segment", 100000, 8)
    assert cfg.conditions == ("task",) and cfg.live_recall and not cfg.hints
    assert cfg.completion_cap == Config().completion_cap == 8000 < halo["max_completion_length"]  # else the trainer raises
    assert cfg.cap < halo["max_prompt_length"]


def test_all_fail_and_all_pass_groups_never_reach_a_round(tmp_path):
    cfg = round_cfg(tmp_path)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "fail", [False, False])
    add_group(store, "pass", [True, True])
    add_group(store, "mixed", [True, False])
    rows, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    assert {r["meta"]["group"] for r in rows} == {"mixed"}
    assert meta["stats"]["group_all_fail"] == 1 and meta["stats"]["group_all_pass"] == 1


def test_cold_and_warm_rollouts_of_one_task_are_separate_groups(tmp_path):
    cfg = round_cfg(tmp_path)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "t|cold", [True, False], cond="cold")
    add_group(store, "t|warm", [True, True], cond="warm")  # all-pass on its own: dropped, cold is not affected by it
    rows, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    assert {r["meta"]["condition"] for r in rows} == {"cold"} and meta["stats"]["group_all_pass"] == 1


def test_hinted_rows_strip_the_hint_keep_only_winners_and_stay_under_their_share(tmp_path):
    cfg = round_cfg(tmp_path, rows_per_round=24, max_hint_share=0.25, rows_per_episode=8)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "plain", [True, False], n_calls=8, t=2.0)
    add_group(store, "hinted", [True, False], n_calls=8, hint="h1", t=1.0)
    rows, meta = buffer.build_round(tmp_path, cfg, 1, 0)
    hinted = [r for r in rows if r["meta"]["hinted"]]
    assert len(hinted) == 6 == meta["stats"]["hint_rows"] and len(rows) == 22  # a quarter of the round, not the 8 on offer
    assert all(r["advantages"][0] > 0 and r["meta"]["eid"] == "hinted-s0" for r in hinted)
    assert all(HINT_PREFIX not in m["content"] for r in hinted for m in r["prompt"] if isinstance(m.get("content"), str))
    assert all(r["group_sizes"][0] == pytest.approx(2 / (8 / 6 * cfg.hint_weight)) for r in hinted)  # 6 of 8 calls, half weight
    plain = [r for r in rows if not r["meta"]["hinted"]]
    assert any(HINT_PREFIX in m["content"] for r in plain for m in r["prompt"] if isinstance(m.get("content"), str))  # only hinted rows are edited
    kept = round_cfg(tmp_path / "keep", hint_mode="keep", rows_per_episode=8)
    store = buffer.EpisodeStore(tmp_path / "keep")
    add_group(store, "hinted", [True, False], n_calls=4, hint="h1")
    rows, _ = buffer.build_round(tmp_path / "keep", kept, 1, 0)
    assert len(rows) == 8 and {r["advantages"][0] > 0 for r in rows} == {True, False}
    assert all(any(HINT_PREFIX + "h1" in m["content"] for m in r["prompt"] if isinstance(m.get("content"), str)) for r in rows)


def test_an_episode_without_a_usable_record_leaves_the_group_smaller_not_broken(tmp_path):
    cfg = round_cfg(tmp_path, samples=3)
    store = buffer.EpisodeStore(tmp_path)
    add_group(store, "g1", [True, False], n_calls=4)
    store.add(ep(False, eid="g1-s2", group="g1", sample=2, hint="", site="shop", v_min=0, v_max=0, error="model call failed: 502", t=0.0), None)
    rows, _ = buffer.build_round(tmp_path, cfg, 1, 0)
    assert {r["meta"]["eid"] for r in rows} == {"g1-s0", "g1-s1"} and {r["group_sizes"][0] for r in rows} == {2.0}
    with open(tmp_path / "episodes.jsonl", "a") as f:
        f.write('{"eid": "cut-by-a-cra')  # a crash mid-write
    assert len(store.index()) == 3


def test_to_record_keeps_infra_failures_out_of_training_and_counts_tool_errors():
    job = Job(fake.make_fake_task("shop.v3.a", 20000), "cold", 1, "g", 0, 5)
    row = {"success": False, "error": "model call failed: timeout", "n_turns": 3, "model_calls": {"segments": [1], "n_requests": 3}}
    rec, payload = to_record(job, row, [], 4)
    assert payload is None and rec["error"] and rec["v_min"] == rec["v_max"] == 4
    row = {"success": True, "end": "success", "n_turns": 3, "n_tool_calls": 5, "completion_tokens": 77, "error": None,
           "trajectory": [{"role": "tool", "content": "error: unknown card"}, {"role": "tool", "content": "ok"}],
           "model_calls": {"segments": [{"x": 1}], "n_requests": 3, "error": None}, "tools": fake.TOOLS}
    rec, payload = to_record(job, row, [{"version": 2}, {"version": 3}], 3)
    assert (rec["n_tool_errors"], rec["gen_tokens"], rec["v_min"], rec["v_max"], rec["error"]) == (1, 77, 2, 3, None)
    assert payload["calls"] == [{"version": 2}, {"version": 3}] and payload["n_requests"] == 3
    assert set(buffer.INDEX_KEYS) <= set(rec)


def test_the_real_episode_passes_every_argument_the_frozen_harness_reads():
    """eval.run_task reads `args.<name>` directly for some fields; a missing one would fail only on a GPU run."""
    import inspect
    import re

    from recall_agent import eval as ev
    from recall_agent.train import actor

    needed = set(re.findall(r"\bargs\.(\w+)", inspect.getsource(ev.run_task)))
    passed = set(re.findall(r"(\w+)=", inspect.getsource(actor.RealEpisodes.__call__).split("SimpleNamespace(")[1].split("return")[0]))
    assert needed and needed <= passed, needed - passed


# ---------------------------------------------------------------------------------------------- tensorboard writer
def test_event_files_use_tfrecord_framing_with_masked_crc32c(tmp_path):
    assert tb.crc32c(b"123456789") == 0xE3069283  # the standard check value
    s = tb.Scalars(tmp_path)
    s.scalars({"reward/mean": 0.25, "solve/cold": None, "policy/serving": 3}, step=7)
    s.close()
    data = next(tmp_path.glob("events.out.tfevents.*")).read_bytes()
    events, at = [], 0
    while at < len(data):
        (n,) = struct.unpack_from("<Q", data, at)
        assert struct.unpack_from("<I", data, at + 8)[0] == tb._masked(data[at:at + 8])
        body = data[at + 12:at + 12 + n]
        assert struct.unpack_from("<I", data, at + 12 + n)[0] == tb._masked(body)
        events.append(body)
        at += 16 + n
    assert len(events) == 3 and b"brain.Event:2" in events[0] and b"reward/mean" in events[1] and struct.pack("<f", 0.25) in events[1]
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(x["tag"], x["value"], x["step"]) for x in lines] == [("reward/mean", 0.25, 7), ("policy/serving", 3.0, 7)]


# ---------------------------------------------------------------------------------------------- fold
def bf16_reference(x: float) -> int:
    """Round-to-nearest-even of a float32's top 16 bits, the slow way."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    low, high = bits & 0xFFFF, bits >> 16
    if low > 0x8000 or (low == 0x8000 and high & 1):
        high += 1
    return high & 0xFFFF


def test_bf16_rounding_is_to_nearest_even():
    rng = random.Random(0)
    xs = [0.0, 1.0, -1.0, 1.00390625, 1.01171875, 3.1415927, -2.5e-5, 6.02e23] + [rng.uniform(-4, 4) for _ in range(2000)]
    xs = np.array(xs, dtype=np.float32)
    assert fold.f32_to_bf16(xs).tolist() == [bf16_reference(float(x)) for x in xs]
    back = fold.bf16_to_f32(fold.f32_to_bf16(xs))
    assert np.max(np.abs(back - xs) / np.maximum(np.abs(xs), 1e-30)) < 2 ** -8


def read_all(path) -> dict:
    header, base = fold.read_header(path)
    with open(path, "rb") as f:
        return {k: fold.read_tensor(f, header, base, k) for k in header}


def test_the_fold_adds_the_adapter_to_its_attention_tensor_and_touches_nothing_else(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    fake.write_fake_adapter(tmp_path / "ad1", 1)
    fake.write_fake_adapter(tmp_path / "ad2", 2)
    base = read_all(tmp_path / "base" / "model-00001-of-00001.safetensors")
    key = "model.llm.layers.0.attn.wq_du.weight"
    assert fold.release_name(fake.LORA_MODULE) == key

    def expected(adapter):
        ad = read_all(adapter / "adapter_model.safetensors")
        delta = ad[f"{fake.LORA_MODULE}.lora_B.weight"] @ ad[f"{fake.LORA_MODULE}.lora_A.weight"] * 2.0
        return fold.bf16_to_f32(fold.f32_to_bf16(base[key] + delta))

    info = fold.fold(tmp_path / "base", tmp_path / "ad1", tmp_path / "out")
    out = read_all(tmp_path / "out" / "model-00001-of-00001.safetensors")
    assert info["tensors"] == 1 and info["copied"] == 3
    assert np.array_equal(out[key], expected(tmp_path / "ad1")) and not np.array_equal(out[key], base[key])
    assert np.array_equal(out["model.llm.layers.0.mlp.experts"], base["model.llm.layers.0.mlp.experts"])
    # the same directory again with another adapter: base + new delta, not the old fold plus the new one
    info = fold.fold(tmp_path / "base", tmp_path / "ad2", tmp_path / "out")
    out = read_all(tmp_path / "out" / "model-00001-of-00001.safetensors")
    assert info["copied"] == 0 and np.array_equal(out[key], expected(tmp_path / "ad2"))
    assert read_all(tmp_path / "base" / "model-00001-of-00001.safetensors")[key].tolist() == base[key].tolist()  # base untouched


def test_the_fold_refuses_an_adapter_it_cannot_place(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    fake.write_fake_adapter(tmp_path / "wide", 1, dim=6)
    with pytest.raises(ValueError, match="delta"):
        fold.fold(tmp_path / "base", tmp_path / "wide", tmp_path / "out")
    (tmp_path / "other").mkdir()
    module = "base_model.model.model.language_model.layers.9.self_attn.q_proj.linear"
    fold.write_safetensors(tmp_path / "other" / "adapter_model.safetensors", {
        f"{module}.lora_A.weight": ("F32", np.ones((2, 8), np.float32)), f"{module}.lora_B.weight": ("F32", np.ones((8, 2), np.float32))})
    (tmp_path / "other" / "adapter_config.json").write_text('{"r": 2, "lora_alpha": 4}')
    with pytest.raises(ValueError, match="no release tensor"):
        fold.fold(tmp_path / "base", tmp_path / "other", tmp_path / "out")


# ---------------------------------------------------------------------------------------------- gateway
async def with_gateway(body, *, delay_s=0.0, gate_timeout_s=5.0, admin_key=""):
    server = fake.FakeServer(free_port(), admin_key=admin_key, delay_s=delay_s)
    await server.start()
    gw = Gateway(f"http://127.0.0.1:{server.port}", port=free_port(), request_timeout_s=10, gate_timeout_s=gate_timeout_s)
    await gw.start()
    try:
        async with httpx.AsyncClient(timeout=20) as http:
            return await body(server, gw, http)
    finally:
        await gw.stop()
        await server.stop()


CHAT = {"model": "m", "messages": [{"role": "user", "content": "hello there"}], "tools": fake.TOOLS}


def test_the_gateway_passes_bodies_through_and_stamps_each_call_with_the_policy_version():
    async def body(server, gw, http):
        direct = (await http.post(f"http://127.0.0.1:{server.port}/v1/chat/completions", json=CHAT)).json()
        through = (await http.post(f"{gw.url('ep1')}/chat/completions", json=CHAT)).json()
        assert through == direct
        gw.resume(3)
        streamed = await http.post(f"{gw.url('ep1')}/chat/completions", json={**CHAT, "stream": True})
        assert streamed.text.endswith("data: [DONE]\n\n") and '"usage"' in streamed.text
        await http.post(f"{gw.url('ep1')}/chat/completions", json={k: v for k, v in CHAT.items() if k != "tools"})  # a compaction summary
        await http.post(f"{gw.url('ep2')}/chat/completions", json=CHAT)
        assert (await http.get(f"{gw.url('ep2')}/models")).json() == {"data": [{"id": "fake"}]}
        calls = gw.pop("ep1")
        assert [c["version"] for c in calls] == [0, 3] and all(c["prompt_tokens"] > 0 and c["completion_tokens"] == 12 for c in calls)
        assert gw.pop("ep1") == [] and len(gw.pop("ep2")) == 1 and gw.stats["calls"] == 4

    asyncio.run(with_gateway(body))


def test_calls_wait_out_a_weight_swap_and_are_answered_by_the_new_version():
    async def body(server, gw, http):
        slow = asyncio.create_task(http.post(f"{gw.url('a')}/chat/completions", json=CHAT))
        await asyncio.sleep(0.05)
        assert gw.inflight == 1
        assert await gw.pause(drain_timeout_s=5) and gw.inflight == 0  # the call in flight finished first
        held = asyncio.create_task(http.post(f"{gw.url('b')}/chat/completions", json=CHAT))
        await asyncio.sleep(0.2)
        assert not held.done() and server.n_calls == 1  # nothing reaches the server during the swap
        server.version = 7
        gw.resume(7)
        assert (await held).json()["policy_version"] == 7 and (await slow).json()["policy_version"] == 0
        assert gw.pop("a")[0]["version"] == 0 and gw.pop("b")[0]["version"] == 7 and gw.stats["gate_waits"] == 1

    asyncio.run(with_gateway(body, delay_s=0.15))


def test_a_swap_that_never_ends_fails_the_call_instead_of_hanging_it_and_a_dead_server_is_a_502():
    async def body(server, gw, http):
        await gw.pause(drain_timeout_s=1)
        r = await http.post(f"{gw.url('a')}/chat/completions", json=CHAT)
        assert r.status_code == 503 and "weight swap" in r.text
        gw.resume()
        await server.stop()
        r = await http.post(f"{gw.url('a')}/chat/completions", json=CHAT)
        assert r.status_code == 502 and gw.inflight == 0 and gw.stats["upstream_errors"] == 1
        await server.start()
        cut = asyncio.create_task(http.post(f"{gw.url('a')}/chat/completions", json=CHAT))
        await asyncio.sleep(0.1)
        cut.cancel()  # an episode killed mid-call
        await asyncio.sleep(0.5)
        assert gw.inflight == 0 and await gw.pause(drain_timeout_s=1)  # it does not block the next weight swap

    asyncio.run(with_gateway(body, gate_timeout_s=0.3, delay_s=0.3))


def test_with_one_server_per_gpu_an_episode_stays_on_one_server_and_a_reload_reaches_all(tmp_path):
    async def run():
        servers = [fake.FakeServer(free_port()), fake.FakeServer(free_port())]
        for s in servers:
            await s.start()
        upstream = ",".join(f"http://127.0.0.1:{s.port}" for s in servers)
        gw = Gateway(upstream, port=free_port())
        await gw.start()
        try:
            async with httpx.AsyncClient(timeout=10) as http:
                for eid in ("e0", "e1", "e2", "e3", "e4", "e5"):
                    before = [s.n_calls for s in servers]
                    for _ in range(3):
                        await http.post(f"{gw.url(eid)}/chat/completions", json=CHAT)
                    assert sorted(s.n_calls - b for s, b in zip(servers, before)) == [0, 3]  # all three on one server
                assert all(s.n_calls > 0 for s in servers)  # and the episodes are spread over both
                cfg = Config(run_dir=str(tmp_path), reload="fake", upstream=upstream, reload_timeout_s=10, drain_timeout_s=5)
                assert cfg.n_episodes == 2 * GPUS[cfg.inference_gpu]["episodes"]
                watcher = serving.Watcher(cfg, gw, log=lambda *_: None)
                assert await watcher.swap(serving.publish(tmp_path, 4, tmp_path / "v4"))
                assert [s.version for s in servers] == [4, 4] and gw.version == 4
        finally:
            await gw.stop()
            for s in servers:
                await s.stop()

    asyncio.run(run())


def test_a_named_adapter_is_selected_by_rewriting_only_the_model_field():
    async def body(server, gw, http):
        gw.resume(2, "policy-v2")
        await http.post(f"{gw.url('a')}/chat/completions", json=CHAT)
        assert server.last_body == {**CHAT, "model": "policy-v2"}

    asyncio.run(with_gateway(body))


# ---------------------------------------------------------------------------------------------- serving
def test_published_policies_are_read_back_newest_first_and_a_cut_line_is_skipped(tmp_path):
    assert serving.latest(tmp_path) is None
    serving.publish(tmp_path, 1, tmp_path / "policies" / "v00001", round=1)
    serving.publish(tmp_path, 2, tmp_path / "policies" / "v00002", round=2)
    with open(tmp_path / "policies" / "manifest.jsonl", "a") as f:
        f.write('{"version": 3, "pa')
    assert serving.latest(tmp_path)["version"] == 2 and [p["version"] for p in serving.policies(tmp_path)] == [1, 2]
    # the manifest holds paths relative to the run directory, so a copy of it mounted elsewhere still resolves
    assert json.loads((tmp_path / "policies" / "manifest.jsonl").read_text().splitlines()[0])["path"] == "policies/v00001"
    moved = tmp_path.parent / (tmp_path.name + "-copy")
    __import__("shutil").copytree(tmp_path, moved)
    assert serving.latest(moved)["path"] == str(moved / "policies" / "v00002")


def test_the_sglang_disk_reload_folds_into_the_directory_not_being_served_and_needs_the_admin_key(tmp_path, monkeypatch):
    fake.write_fake_release(tmp_path / "base")
    key = "model.llm.layers.0.attn.wq_du.weight"

    async def body(server, gw, http):
        cfg = Config(run_dir=str(tmp_path), reload="sglang_disk", base_release=str(tmp_path / "base"), upstream=gw.upstream,
                     reload_timeout_s=10, drain_timeout_s=5, reload_failures_to_restart=99)
        watcher = serving.Watcher(cfg, gw, log=lambda *_: None)
        entries = []
        for v in (1, 2):
            fake.write_fake_adapter(tmp_path / "policies" / f"v{v}", v)
            entries.append(serving.publish(tmp_path, v, tmp_path / "policies" / f"v{v}"))
        monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
        assert not await watcher.swap(entries[0])  # 403 without the key
        assert gw.version == 0 and watcher.failures == 1 and gw._open.is_set()  # the old policy keeps serving
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "secret")
        assert await watcher.swap(entries[0]) and await watcher.swap(entries[1])
        assert gw.version == server.version == 2
        first, second = server.loaded_paths
        assert first != second and {Path(first).name, Path(second).name} == {"a", "b"}
        folded = read_all(Path(second) / "model-00001-of-00001.safetensors")[key]
        base = read_all(tmp_path / "base" / "model-00001-of-00001.safetensors")[key]
        assert not np.array_equal(folded, base) and watcher.swaps[-1]["drained"] and watcher.swaps[-1]["stall_s"] < 5

    asyncio.run(with_gateway(body, admin_key="secret"))


def test_the_watcher_jumps_to_the_newest_version(tmp_path):
    async def body(server, gw, http):
        cfg = Config(run_dir=str(tmp_path), reload="fake", upstream=gw.upstream, reload_timeout_s=10, drain_timeout_s=5)
        watcher, stop = serving.Watcher(cfg, gw, log=lambda *_: None), asyncio.Event()
        for v in (1, 2, 3):
            serving.publish(tmp_path, v, tmp_path / f"v{v}")
        task = asyncio.create_task(watcher.run(stop, poll_s=0.02))
        for _ in range(200):
            if gw.version == 3:
                break
            await asyncio.sleep(0.01)
        stop.set()
        await task
        assert gw.version == server.version == 3 and [s["version"] for s in watcher.swaps] == [3]

    asyncio.run(with_gateway(body))


# ---------------------------------------------------------------------------------------------- actor
def test_a_hung_episode_is_recorded_as_an_infra_failure_and_the_group_still_completes(tmp_path):
    async def body(server, gw, http):
        cfg = Config(run_dir=str(tmp_path), samples=2, conditions=("cold",), episodes=2, episode_timeout_s=-299.8, upstream=gw.upstream)
        groups = []

        async def episode(job, base_url):
            if job.sample == 1:
                await asyncio.sleep(30)
            return await fake.fake_episodes(http)(job, base_url)

        store = buffer.EpisodeStore(tmp_path)
        cur = Curriculum(cfg, ["shop.v3.a"], fake.make_fake_task, tmp_path / "cur.json")
        actor, stop = Actor(cfg, store, cur, gw, episode, on_group=groups.append, log=lambda *_: None), asyncio.Event()
        task = asyncio.create_task(actor.run(stop))
        for _ in range(300):
            if groups:
                break
            await asyncio.sleep(0.01)
        stop.set()
        await task
        recs = {r["sample"]: r for r in groups[0]}
        assert recs[1]["error"].startswith("actor: TimeoutError") and recs[0]["error"] is None
        index = {r["eid"]: r for r in store.index()}
        assert index[recs[0]["eid"]]["payload"] and not index[recs[1]["eid"]]["payload"]

    asyncio.run(with_gateway(body))


def test_the_speed_bonus_falls_with_the_log_of_turns_over_par_and_only_pays_warm_successes():
    from recall_agent.train.reward import fast_bonus

    cfg = Config(r_fast_span=20)
    warm = lambda turns, **kw: {"condition": "warm", "n_turns": turns, "par_turns": 7, **kw}
    assert fast_bonus(warm(5), cfg) == fast_bonus(warm(7), cfg) == cfg.r_fast
    assert cfg.r_fast > fast_bonus(warm(14), cfg) > fast_bonus(warm(70), cfg) > 0 == fast_bonus(warm(140), cfg) == fast_bonus(warm(400), cfg)
    assert fast_bonus({**warm(7), "condition": "cold"}, cfg) == 0 == fast_bonus(warm(7, par_turns=None), cfg)
    step = Config()  # the default stays the step at par
    assert fast_bonus(warm(7), step) == step.r_fast and fast_bonus(warm(8), step) == 0


def test_the_curriculum_uses_the_same_task_setup_at_every_level():
    from types import SimpleNamespace
    from recall_agent.train.curriculum import Curriculum

    cur = SimpleNamespace(cfg=Config(), n_groups=0)
    assert Curriculum.conditions(cur) == ("task",)
    cur.n_groups = 2
    assert Curriculum.conditions(cur) == ("task",)


def test_hint_stays_until_half_of_top_level_solved(tmp_path):
    from types import SimpleNamespace as NS
    from recall_agent.train.curriculum import Curriculum
    cfg = NS(seed=1, seed_start=24000, seed_end=27999, forbidden_seeds=[1001, 1002, 1003], window=8, samples=6,
             conditions=["cold", "warm"], hints=True, levels=[0.5, 1.0], candidates=1, promote_at=0.5,
             demote_at=0.1, max_dwell=40, extra={"hint_start": 1.0, "hint_until_solve": 0.5, "hint_window": 12})
    make = lambda tid, seed: NS(task_id=f"{tid}:{seed}:0", template_id=tid, intent="do it", split="train", params={})
    cur = Curriculum(cfg, ["shop.v3.a"], make, tmp_path / "c.json", {"default": "GUIDE"})
    assert all(j.hint == "GUIDE" for j in cur.next_jobs()) and cur.hint_share() == 1.0
    ep = lambda ok, level, n=0: {"success": ok, "n_turns": 90, "par_turns": 7, "hint": "GUIDE", "error": None, "level": level,
                                 "template_id": "shop.v3.a", "task_id": f"shop.v3.a:{n}:0", "condition": "warm", "seed": n}
    for n in range(4):                             # easy tasks, all solved: the level rises, the hint stays
        cur.record_group([ep(True, 0, n)] * 6)
    assert cur.level == 1 and not cur.hint_off and not cur.hint_wins
    cur.record_group([ep(False, 1, 9)] * 6)        # top level: 0 of 6
    assert not cur.hint_off and not cur.hint_queue  # a hinted all-fail group is not retried
    cur.record_group([ep(True, 1, 10)] * 6)        # last 12 at the top level: 6 solved, whatever the turns
    assert cur.hint_off and cur.hint_share() == 0.0
    assert all(j.hint == "" for j in cur.next_jobs())
    assert Curriculum(cfg, ["shop.v3.a"], make, tmp_path / "c.json", {"default": "GUIDE"}).hint_off


def test_trajectory_steps_keep_rollouts_whole():
    import importlib.util, random, sys, types
    src = (Path(__file__).parents[2] / "runs/train/halo_offline_stream.py").read_text()
    start = src.index("def trajectory_steps"); end = src.index("def publish_round")
    ns = {}
    exec(src[start:end], ns)
    rows = [{"meta": {"eid": f"e{k}"}} for k in range(20) for _ in range(1 + k % 4)]
    steps = ns["trajectory_steps"](rows, 8, random.Random(3))
    assert len(steps) == 2 and sorted(i for s in steps for i in s) == list(range(len(rows)))
    eids = [{rows[i]["meta"]["eid"] for i in s} for s in steps]
    assert not eids[0] & eids[1] and [len(e) for e in eids] == [10, 10]
    assert len(ns["trajectory_steps"](rows[:5], 8, random.Random(3))) == 1


def test_solved_rollouts_are_never_pushed_down_and_small_spreads_stay_small():
    from dataclasses import replace
    from recall_agent.train import reward
    from recall_agent.train.config import Config as LoopConfig
    base = replace(LoopConfig(), keep_all_pass=True, r_fast_span=20)
    ep = lambda ok, turns: {"success": ok, "n_turns": turns, "par_turns": 7, "condition": "warm", "grade_detail": "",
                            "n_tool_calls": turns, "gen_tokens": 1000 * turns, "wall_time_s": 10 * turns,
                            "n_tool_errors": 0}
    eps = [ep(True, 10), ep(True, 12), ep(True, 14), ep(True, 90), ep(True, 11), ep(False, 60)]
    plain, _ = reward.group_advantages(eps, replace(base, extra={}))
    assert plain[3] < 0                                    # before: the slow solve is pushed down
    floored, _ = reward.group_advantages(eps, replace(base, extra={"solved_never_negative": True, "adv_std_floor": 0.15}))
    assert min(a for a, e in zip(floored, eps) if e["success"]) >= 0 and floored[-1] < 0
    close = [ep(True, 10), ep(True, 10), ep(True, 11), ep(True, 10), ep(True, 11), ep(True, 10)]
    full, _ = reward.group_advantages(close, replace(base, extra={}))
    small, _ = reward.group_advantages(close, replace(base, extra={"adv_std_floor": 0.15}))
    assert small is None or full is None or max(map(abs, small)) < 0.5 * max(map(abs, full))


def test_reuse_retrains_old_rollouts_when_nothing_new_arrives(tmp_path):
    """Owner, Dec 7: the trainer must not sit idle when the rollout side is slow or down."""
    import json
    from recall_agent.train import buffer
    calls = []
    def fake(run_dir, cfg, n, v, count_tokens=None, reuse=False):
        calls.append(reuse)
        return ([{"r": 1}], {"stats": {"reuse": int(reuse)}}) if reuse else None
    orig = buffer.build_round
    buffer.build_round = fake
    try:
        from types import SimpleNamespace
        cfg = SimpleNamespace(wait_rows_s=10**6, extra={"reuse_after_s": 0.0001})
        clock = [0.0]
        def sleep(s):
            clock[0] += s
        got = buffer.wait_round(tmp_path, cfg, 1, 0, sleep=sleep, poll_s=0.001)
        assert got[1]["stats"]["reuse"] == 1 and calls[0] is False and True in calls
        cfg.extra = {}
        calls.clear()
        buffer.build_round = lambda *a, **k: (calls.append(k.get("reuse", False)) or ([1], {})) if len(calls) > 2 else (calls.append(k.get("reuse", False)) or None)
        buffer.wait_round(tmp_path, cfg, 1, 0, sleep=sleep, poll_s=0.001)
        assert not any(calls)  # reuse off unless asked
    finally:
        buffer.build_round = orig
