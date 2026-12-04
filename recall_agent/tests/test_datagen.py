import json

import pytest

from recall_agent.datagen import NUDGE, TEMPLATES, TEST_TEMPLATES, TRAIN_TEMPLATES, assert_train, clean_trajectory
from recall_agent.datagen.build_grpo import build, generated_tokens, reward
from recall_agent.datagen.build_sft import n_redundant, select
from recall_agent.datagen.collect import done_keys, jobs_for, parse_seeds
from recall_agent.harness.agent import SYSTEM_PROMPT


def _tc(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _traj(*steps, text_done=None):
    m = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Site: shop (http://127.0.0.1:5555)"}]
    for i, (name, args) in enumerate(steps):
        m += [{"role": "assistant", "content": "<think>long private plan</think>ok", "tool_calls": [_tc(i, name, args)]},
              {"role": "tool", "tool_call_id": f"c{i}", "content": "episode finished" if name == "done" else "snap"}]
    if text_done:
        m += [{"role": "assistant", "content": "The answer is 3."}, {"role": "user", "content": NUDGE},
              {"role": "assistant", "content": text_done}]
    return m


def _row(traj, tid, cond="cold", success=True, replays=0):
    return {"task_id": f"{tid}:100:0", "template_id": tid, "split": "train", "condition": cond, "success": success,
            "params": {"x": 1}, "n_replays": replays, "trajectory": traj, "sample": 0}


def test_train_guard_and_jobs_are_train_only():
    assert TRAIN_TEMPLATES and TEST_TEMPLATES and not TRAIN_TEMPLATES & TEST_TEMPLATES
    with pytest.raises(AssertionError):
        assert_train(next(iter(TEST_TEMPLATES)))
    with pytest.raises(AssertionError):
        assert_train(next(iter(TRAIN_TEMPLATES)), "test")
    assert parse_seeds("100-102,7") == [100, 101, 102, 7]
    a = type("A", (), dict(condition="both", templates="", seeds="100-101", samples=2, shuffle_seed=0, limit=0))
    jobs = jobs_for(a)
    n_old = sum(TEMPLATES[k].version < 2 for k in TRAIN_TEMPLATES)  # jobs_for without --version: v0 + v1 only
    assert len(jobs) == 2 * n_old * 2 * 2
    assert all(t.template_id in TRAIN_TEMPLATES and t.split == "train" for t, _, _ in jobs)


def test_clean_dict_args_strips_reasoning_and_repairs_text_done():
    m = clean_trajectory(_traj(("browser_click", {"ref": "e1"}), text_done='done {"answer": "3"}'))
    a = [x for x in m if x["role"] == "assistant"]
    assert a[0]["tool_calls"][0]["function"]["arguments"] == {"ref": "e1"} and a[0]["content"] == "ok"
    assert a[-1]["tool_calls"][0]["function"] == {"name": "done", "arguments": {"answer": "3"}}
    assert a[-1]["content"] == "The answer is 3." and not any(x["role"] == "user" and x["content"] == NUDGE for x in m)
    assert m[-1] == {"role": "tool", "tool_call_id": "call_done", "content": "episode finished"}
    assert clean_trajectory(_traj(("browser_click", {"ref": "e1"}))) is None  # never called done
    assert clean_trajectory(_traj(("browser_click", {"ref": "e1"})), repair=False) is not None


def test_inkling_template_renders_clean_row():
    pytest.importorskip("transformers")
    from recall_agent.datagen import n_tokens

    m = clean_trajectory(_traj(("recall_lookup", {"site": "shop", "intent": "x"}), ("done", {"answer": "1"})))
    assert 100 < n_tokens(m) < 3000


def test_sft_select_prefers_efficient_and_replay():
    t = "shop.admin.cancel_order"
    assert t in TRAIN_TEMPLATES
    short = _traj(("recall_replay", {"card_id": "a", "params": {}}), ("done", {}))
    browse = _traj(*[("browser_click", {"ref": f"e{i}"}) for i in range(3)], ("done", {}))
    long = _traj(*[("browser_click", {"ref": f"e{i}"}) for i in range(9)], ("done", {}))
    redundant = _traj(("browser_click", {"ref": "e1"}), ("browser_click", {"ref": "e1"}), ("browser_snapshot", {}), ("done", {}))
    rows = [_row(short, t, "warm", replays=1), _row(browse, t, "warm"), _row(browse, t), _row(long, t),
            _row(redundant, t), _row(short, t, success=False)]
    assert n_redundant(clean_trajectory(redundant)) == 2
    keep, why = select(rows, max_redundant=1, slack=3)
    assert [(r["condition"], len(m)) for r, m in keep] == [("warm", 6), ("cold", 10)]
    assert why == {"warm_no_replay": 1, "inefficient": 1, "redundant_actions": 1, "failed": 1}
    with pytest.raises(AssertionError):
        select([_row(short, next(iter(TEST_TEMPLATES)))], 1, 3)


def test_reward_and_resume_keys(tmp_path):
    # per assistant turn (batched replays cost one turn), per 1k generated tokens, per tool error; capped at 0.4
    assert reward(True, 3, 500, 0) == 0.9 and reward(False, 3, 500, 0) == -0.1
    assert reward(True, 100, 50000, 9) == 0.6 and reward(True, 3, 500, 0) > reward(True, 10, 1000, 0) == 0.68
    assert reward(True, 4, 0, 1) == 0.83 and reward(True, 4, 0, 0, a_turn=0.1, cap=0.3) == 0.7
    p = tmp_path / "raw.jsonl"
    p.write_text(json.dumps({"task_id": "t", "condition": "cold", "sample": 0, "error": None}) + "\n"
                 + json.dumps({"task_id": "t", "condition": "warm", "sample": 0, "error": "model call failed: 500"}) + "\n")
    assert done_keys(p) == {("t", "cold", 0)}


def test_build_grpo_turn_penalty_and_token_stats(tmp_path):
    pytest.importorskip("transformers")
    t = "shop.admin.cancel_order"
    batched = _traj(("recall_lookup", {"site": "shop", "intent": "x"}), ("recall_replay", {"card_id": "a", "params": {}}), ("done", {}))
    m = batched[:4] + [{**batched[4], "tool_calls": batched[4]["tool_calls"] * 3}] + [batched[5]] * 3 + batched[6:]
    serial = _traj(("recall_lookup", {"site": "shop", "intent": "x"}), *[("recall_replay", {"card_id": "a", "params": {}})] * 3,
                   ("done", {}))
    rows = [dict(_row(m, t, "warm"), n_tool_calls=5), dict(_row(serial, t, "warm"), n_tool_calls=5)]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = build([raw], tmp_path / "out")
    (g,) = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert st["groups"] == 1 and st["max_tokens"] == 32768 and st["seq_tokens"]["warm"]["n"] == 2
    assert g["rewards"][0] - g["rewards"][1] >= 0.06  # same calls, two fewer turns
    assert 0 < generated_tokens(g["completions"][0]) < 200
