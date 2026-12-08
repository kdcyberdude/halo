import json

import pytest

from recall_agent.datagen import NUDGE, TEST_TEMPLATES, TRAIN_TEMPLATES, assert_train, clean_trajectory
from recall_agent.datagen.build_grpo import build, episode_generated_tokens, generated_tokens, reward
from recall_agent.datagen.build_sft import n_redundant, select
from recall_agent.datagen.collect import done_keys, job_key, jobs_for, parse_seeds
from recall_agent.eval import harness_rev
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
    from recall_agent.tasks import generate

    a = type("A", (), dict(templates="", seeds="100-101", samples=2, shuffle_seed=0, limit=0))
    jobs = jobs_for(a)
    expected = {t.task_id for s in (100, 101) for t in generate("train", s, version=3)}
    assert len(jobs) == 2 * len(expected)
    assert {(t.task_id, k) for t, _, k in jobs} == {(task_id, k) for task_id in expected for k in range(2)}
    assert all(t.template_id in TRAIN_TEMPLATES and t.split == "train" and mode == "task" for t, mode, _ in jobs)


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
    # failures are flat (no speed term) when fail is set, so a fast wrong `done` does not outrank a slow failure
    assert reward(False, 2, 100, 0, fail=0.0) == reward(False, 30, 9000, 3, fail=0.0) == 0.0
    # fast bonus: success within par
    assert reward(True, 5, 0, 0, fast=0.3, par=5) == 1.15 and reward(True, 6, 0, 0, fast=0.3, par=5) == 0.82
    p = tmp_path / "raw.jsonl"
    p.write_text(json.dumps({"task_id": "t", "condition": "cold", "sample": 0, "error": None}) + "\n"
                 + json.dumps({"task_id": "t", "condition": "warm", "sample": 0, "error": "model call failed: 500"}) + "\n")
    assert done_keys(p) == {("t", "cold", 0, "", "")}  # rows from before benchmark/harness revisions read as ""


def test_resume_keys_include_the_benchmark_revision(tmp_path):
    """Codex re-review: a changed task (delete_brand:306:0 asked for Parcelo, now Lumora) reused its old rollout id."""
    from recall_agent.tasks import BENCH_REV, generate
    v2 = next(t for t in generate("train", 306, 1, version=2) if t.template_id == "mail.real_gomail1.delete_brand")
    v1 = generate("train", 306, 1, version=1)[0]
    p = tmp_path / "raw.jsonl"
    h = {"harness_rev": harness_rev(live_recall=True)}
    p.write_text("".join(json.dumps({"task_id": t.task_id, "condition": "task", "sample": 0, "error": None, **h}) + "\n" for t in (v1, v2)))
    skip = done_keys(p)
    assert job_key(v1, "task", 0) in skip  # These benchmark revisions are frozen.
    assert job_key(v2, "task", 0) not in skip and job_key(v2, "task", 0)[3] == BENCH_REV[2] != ""
    p.write_text(json.dumps({"task_id": v2.task_id, "condition": "task", "sample": 0, "error": None, "bench_rev": BENCH_REV[2], **h}) + "\n")
    assert job_key(v2, "task", 0) in done_keys(p)


def test_resume_keys_include_the_harness_revision(tmp_path, monkeypatch):
    """Codex fixes2: two v1 samples of one task run under different system prompts formed one GRPO group. A row without
    harness_rev (written before it existed) or with another one is not a done job under the current harness."""
    import recall_agent.harness.agent as agent
    from recall_agent.tasks import generate
    v1 = generate("train", 301, 1, version=1)[0]
    p = tmp_path / "raw.jsonl"
    record = {"task_id": v1.task_id, "condition": "task", "sample": 0, "error": None}
    p.write_text(json.dumps(record) + "\n")
    assert job_key(v1, "task", 0) not in done_keys(p)
    p.write_text(json.dumps({**record, "harness_rev": harness_rev()}) + "\n")
    assert job_key(v1, "task", 0) not in done_keys(p)
    rev = harness_rev(live_recall=True)
    p.write_text(json.dumps({**record, "harness_rev": rev}) + "\n")
    assert job_key(v1, "task", 0) in done_keys(p)
    monkeypatch.setattr(agent, "SYSTEM_PROMPT", agent.SYSTEM_PROMPT + "\n9. A new rule.")
    assert harness_rev(live_recall=True) != rev and job_key(v1, "task", 0) not in done_keys(p)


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


def test_build_grpo_groups_by_revision_counts_reasoning_and_fast_is_warm_only(tmp_path):
    pytest.importorskip("transformers")
    t = "shop.admin.cancel_order"
    short = _traj(("recall_replay", {"card_id": "a", "params": {}}), ("done", {}))
    long = _traj(*[("browser_click", {"ref": f"e{i}"}) for i in range(3)], ("done", {}))
    # generated tokens include the reasoning the template renders back (Codex re-review: +10k rendered, +0 counted)
    plain = clean_trajectory(short, repair=False)[2:]
    thought = [dict(m, reasoning_content="step " * 400) if m["role"] == "assistant" else m for m in plain]
    assert generated_tokens(thought) >= generated_tokens(plain) + 300
    assert generated_tokens([dict(m, reasoning="step " * 400) if m["role"] == "assistant" else m for m in plain]) == generated_tokens(thought)
    # old and new revisions of a task are separate groups; --fast pays warm successes within par only
    rows = [dict(_row(short, t, "warm"), sample=0), dict(_row(long, t, "warm"), sample=1),
            dict(_row(short, t, "warm"), sample=0, bench_rev="r2"), dict(_row(long, t, "warm"), sample=1, bench_rev="r2"),
            dict(_row(short, t, "cold"), sample=0), dict(_row(long, t, "cold"), sample=1)]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = build([raw], tmp_path / "out", fast=0.5, min_spread=0.0)
    groups = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert st["candidate_groups"] == 3 and st["bench_revs"] == {"": 2, "r2": 1} and len(groups) == 3
    warm, cold = [g for g in groups if max(g["rewards"]) > 1], [g for g in groups if max(g["rewards"]) <= 1]
    assert len(warm) == 2 and len(cold) == 1  # cold successes within par get no bonus


def test_build_grpo_groups_by_harness_revision(tmp_path):
    """Codex fixes2: two network.contact.bulk_tag:301:0 samples with different system prompts formed one group under the
    first prompt. Rows of different harness revisions (and rows without one) are separate groups."""
    pytest.importorskip("transformers")
    t = "shop.admin.cancel_order"
    short = _traj(("recall_replay", {"card_id": "a", "params": {}}), ("done", {}))
    long = _traj(*[("browser_click", {"ref": f"e{i}"}) for i in range(3)], ("done", {}))
    old = [dict(m, content=m["content"] + " (old prompt)") if m["role"] == "system" else m for m in long]
    rows = [dict(_row(short, t, "warm"), sample=0, harness_rev="h2"), dict(_row(old, t, "warm"), sample=1, harness_rev="h1"),
            dict(_row(short, t, "warm"), sample=2), dict(_row(long, t, "warm"), sample=3, harness_rev="h2")]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = build([raw], tmp_path / "out", min_spread=0.0)
    assert st["candidate_groups"] == 3 and st["harness_revs"] == {"": 1, "h1": 1, "h2": 1} and st["groups"] == 1
    (g,) = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert g["prompt"][0]["content"] == SYSTEM_PROMPT and len(g["completions"]) == 2


def test_build_grpo_charges_tokens_generated_before_compaction(tmp_path):
    """Codex fixes2: a four-turn episode generated 4,120 tokens, but counting after compaction (which drops old
    reasoning) charged 2,120. The reward uses the recorded completion tokens (reasoning included), else the raw
    trajectory."""
    pytest.importorskip("transformers")
    t = "shop.admin.cancel_order"
    traj = _traj(*[("browser_click", {"ref": f"e{i}"}) for i in range(3)], ("done", {}))
    traj = [dict(m, reasoning_content="think " * 500) if m["role"] == "assistant" else m for m in traj]
    raw_count = episode_generated_tokens({"trajectory": traj})
    assert raw_count >= 4 * 500 and episode_generated_tokens({"trajectory": traj, "completion_tokens": 4120}) == 4120
    rows = [dict(_row(traj, t, "warm"), sample=0, completion_tokens=4120),
            dict(_row(traj, t, "warm"), sample=1, completion_tokens=0)]  # no usage recorded: count the raw trajectory
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = build([raw], tmp_path / "out", min_spread=0.0)
    assert st["generated_tokens"]["warm"]["max"] == 4120 and st["generated_tokens"]["warm"]["min"] == raw_count
    (g,) = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert g["rewards"] == [reward(True, 4, 4120, 0), reward(True, 4, raw_count, 0)]
