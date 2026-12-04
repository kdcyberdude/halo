import json

from recall_agent.eval import main, summarize


def _row(seed, cond, site, success, calls):
    return {"task_id": f"t:{seed}", "template_id": "t", "site": site, "split": "test", "condition": cond, "model": "m",
            "seed": seed, "success": success, "n_tool_calls": calls, "n_browser_actions": calls - 1, "n_replays": 0,
            "n_replay_failures": 0, "prompt_tokens": 100, "completion_tokens": 10, "wall_time_s": 2.0,
            "model_time_s": 1.0, "error": None}


def test_summarize_mean_std_over_seeds(tmp_path):
    rows = [_row(0, "cold", "shop", True, 10), _row(0, "cold", "forum", False, 20),
            _row(1, "cold", "shop", True, 4), _row(1, "cold", "forum", True, 6), _row(1, "warm", "shop", True, 2)]
    s = summarize(rows)
    cold = s["by_condition"]["cold"]
    assert s["seeds"] == [0, 1] and cold["all"]["n"] == 4
    assert cold["all"]["success_rate"] == {"mean": 0.75, "std": 0.3536}
    assert cold["all"]["tool_calls"]["mean"] == 10.0 and cold["shop"]["tool_calls"]["mean"] == 7.0
    assert cold["all"]["total_tokens"]["mean"] == 110.0
    assert s["by_condition"]["warm"]["all"]["tool_calls"] == {"mean": 2.0, "std": 0.0}
    for seed in (0, 1):
        (tmp_path / f"r{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["seed"] == seed))
    main(["summarize", str(tmp_path / "r0.jsonl"), str(tmp_path / "r1.jsonl"), "--out", str(tmp_path / "s.json")])
    assert json.loads((tmp_path / "s.json").read_text()) == json.loads(json.dumps(s))
