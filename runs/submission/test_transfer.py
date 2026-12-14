"""The transfer scorer must retain model failures and reject infrastructure failures."""

import json

import pytest
from transfer import TEMPLATES, cases, check_row, check_sampling, parse_args


def test_frozen_cases():
    tasks = cases()
    names = {case.split(":")[0] for case in tasks}
    assert len(tasks) == len(set(tasks)) == 31
    assert len(names) == 12
    assert all(TEMPLATES[name].version == 3 and TEMPLATES[name].split == "test" for name in names)


def test_accepts_valid_failures_only():
    case = cases()[0]
    row = {
        "task_id": case,
        "split": "test",
        "bench_rev": "v3.1",
        "harness_rev": "238e36c2eea1",
        "condition": "task",
        "harness": {"live_recall": True},
        "n_cards_preloaded": 0,
        "grade_detail": "incorrect",
        "end": "wrong_answer",
        "success": False,
        "model_calls": {"error": None},
    }
    check_row(row, case)
    for change in (
        {"task_id": cases()[1]},
        {"n_cards_preloaded": 1},
        {"harness_rev": "old"},
        {"end": "error"},
        {"success": True},
        {"model_calls": {"error": "missing request"}},
    ):
        with pytest.raises(ValueError, match="Invalid or ungraded"):
            check_row(row | change, case)


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_external_server_single_seed(monkeypatch, suffix):
    monkeypatch.setenv("VLLM_SERVER_URL", "http://vllm:8000" + suffix)
    args = parse_args(["--model", "mini", "--seeds", "41001"])
    assert args.base_url == "http://vllm:8000/v1"
    assert args.seeds == [41001]


def test_explicit_url_and_four_repeats(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_URL", "http://unused:8000")
    args = parse_args(["--model", "other", "--base-url", "https://vllm/prefix/v1/"])
    assert args.base_url == "https://vllm/prefix/v1"
    assert args.model == "other"
    assert args.seeds == [41001, 41002, 41003, 41004]


def test_missing_endpoint_and_duplicate_seeds(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    with pytest.raises(SystemExit):
        parse_args(["--model", "mini"])
    with pytest.raises(SystemExit):
        parse_args(["--model", "mini", "--base-url", "http://vllm", "--seeds", "41001", "41001"])


def test_checks_every_request(tmp_path):
    requests = tmp_path / "requests.jsonl"
    request = {"model": "mini", "seed": 41001, "temperature": 1, "reasoning_effort": "none"}
    one = json.dumps({"payload": request}) + "\n"
    requests.write_text("")
    with pytest.raises(ValueError, match="No model requests"):
        check_sampling(requests, 41001, "mini")
    requests.write_text(one * 2)
    check_sampling(requests, 41001, "mini")
    for change in ({"temperature": 0}, {"seed": 3}, {"model": "other"}, {"reasoning_effort": "high"}):
        requests.write_text(one + json.dumps({"payload": request | change}) + "\n")
        with pytest.raises(ValueError, match="Sampling mismatch"):
            check_sampling(requests, 41001, "mini")


def test_separate_manifest(tmp_path):
    path = tmp_path / "cases.txt"
    selected = cases()[:2]
    path.write_text("\n".join(selected))
    assert cases(path) == selected
    train = next(t.id for t in TEMPLATES.values() if t.version == 3 and t.split == "train")
    for bad in ("", f"{train}:7441:0", selected[0] + "\n" + selected[0], selected[0] + "/bad"):
        path.write_text(bad)
        with pytest.raises(ValueError):
            cases(path)
