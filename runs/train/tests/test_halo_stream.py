#!/usr/bin/env python
"""The trainer side of the async loop against Halo's real OfflineGRPOTrainer on a tiny model, CPU only.

Needs Halo's Python environment (torch, transformers, trl, peft), so it does not run under recall_agent's. From
halo-private/, with recall_agent/ and runs/train/ on PYTHONPATH:
    python -m pytest -q <this file>
(in the Halo image: the same command from /workspace)."""
import glob
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import TrainerCallback

import halo_offline_stream as stream
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from recall_agent.train import buffer, fold, reward, serving, tb
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

HALO_ROOT = Path(__file__).resolve().parents[3] / "halo-private"
WIDTH = 8
GROUPS = [
    {"prompt": "question alpha answer", "completions": ["yes", "no bravo maybe"], "rewards": [1.0, -1.0]},
    {
        "prompt": "question charlie answer",
        "completions": ["yes", "no delta", "maybe echo golf", "yes hotel india juliet"],
        "rewards": [1.0, -1.0, 0.5, -0.25],
    },
]


class _StepRecorder(TrainerCallback):
    def __init__(self, model):
        self.model, self.gradients = model, []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.gradients.append(
            {name: p.grad.detach().clone() for name, p in self.model.named_parameters() if p.grad is not None}
        )


def _trainer(tmp_path, dataset: Dataset, *, accumulation: int, learning_rate: float = 0.0, peft: bool = False,
             loss_type: str = "dapo"):
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], tokenizer).float()
    model.config._attn_implementation = "eager"
    args = offline_grpo_config(
        str(tmp_path),
        steps=-1,
        save_steps=1,
        seed=0,
        kl_beta=0.0,
        learning_rate=learning_rate,
        evaluate=False,
        save=False,
        loss_type=loss_type,
        advantage_method="z_norm",
        policy_gradient_formulation="prob_weighted",
        lr_scheduler_type="constant",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=accumulation,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        use_cpu=True,
        bf16=False,
        max_completion_length=WIDTH,
    )
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]) if peft else None,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )
    return trainer, tokenizer


def _singleton_rows(groups: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each completion as its own rendered row, and the stored advantage and group size the buffer would give it."""
    rendered, rows = [], []
    for group in groups:
        advantages = reward.z_norm(group["rewards"])
        for completion, r, advantage in zip(group["completions"], group["rewards"], advantages, strict=True):
            rendered.append({"prompt": group["prompt"], "completions": [completion], "rewards": [r]})
            rows.append({"completions": [None], "advantages": [advantage], "group_sizes": [float(len(group["rewards"]))]})
    return rendered, rows


def _one_step(trainer) -> tuple[dict, float]:
    recorder = _StepRecorder(trainer.model)
    trainer.add_callback(recorder)
    trainer.train()
    assert len(recorder.gradients) == 1
    return recorder.gradients[0], [e["loss"] for e in trainer.state.log_history if "loss" in e][0]


@pytest.mark.parametrize("rewards", [[1.0, 0.0], [0.9, 0.7, 0.0, 0.0], [1.3, 0.62, 0.55, 0.0, 0.2], [0.5, 0.5, 0.1]])
def test_the_loops_z_norm_is_halos(rewards):
    assert reward.z_norm(rewards) == pytest.approx(compute_group_advantages(rewards, "z_norm", 1.0), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
def test_singleton_rows_with_stored_advantages_train_the_step_their_groups_would(tmp_path, loss_type):
    """Halo on shared-prompt groups, and this script's singleton rows carrying the same advantages and group sizes,
    give one optimizer step the same gradient: storing the two columns is all that differs from stock Halo."""
    grouped_trainer, _ = _trainer(tmp_path / "grouped", Dataset.from_list(GROUPS), accumulation=6, loss_type=loss_type)
    grouped, grouped_loss = _one_step(grouped_trainer)

    rendered, rows = _singleton_rows(GROUPS)
    trainer, tokenizer = _trainer(tmp_path / "split", Dataset.from_list(rendered[:2]), accumulation=6, loss_type=loss_type)
    stream.set_round(trainer, stream.tokenize_round(trainer, tokenizer, rendered, rows))
    split, split_loss = _one_step(trainer)

    assert split_loss == pytest.approx(grouped_loss, rel=1e-4, abs=1e-6)
    assert any(g.abs().max() > 0 for g in grouped.values())
    for name, gradient in grouped.items():
        torch.testing.assert_close(split[name], gradient, rtol=1e-4, atol=1e-6, msg=name)


def test_without_the_stored_columns_the_same_singleton_rows_train_nothing(tmp_path):
    """Why the columns are needed: Halo's own advantage for a one-completion group is zero."""
    rendered, _ = _singleton_rows(GROUPS)
    trainer, _ = _trainer(tmp_path, Dataset.from_list(rendered), accumulation=6)
    gradients, _ = _one_step(trainer)
    assert all(g.abs().max() == 0 for g in gradients.values())


def test_a_fractional_group_size_scales_the_rows_weight(tmp_path):
    """Half of an episode's calls sampled: the kept call weighs twice (group size G/2). Against a row at G, the
    numerator doubles; with one row in the step the dapo normalizer doubles too, so compare two-row steps."""
    rendered, rows = _singleton_rows(GROUPS[:1])

    def gradient(sizes, where):
        for row, size in zip(rows, sizes):
            row["group_sizes"] = [size]
        trainer, tokenizer = _trainer(tmp_path / where, Dataset.from_list(rendered), accumulation=2)
        stream.set_round(trainer, stream.tokenize_round(trainer, tokenizer, rendered, rows))
        return _one_step(trainer)[0]

    even, upweighted, halved = gradient([2.0, 2.0], "a"), gradient([1.0, 2.0], "b"), gradient([1.0, 1.0], "c")
    name = max(even, key=lambda k: even[k].abs().max())
    assert not torch.allclose(upweighted[name], even[name], rtol=1e-3, atol=1e-8)  # one row counts for more
    torch.testing.assert_close(halved[name], even[name], rtol=1e-4, atol=1e-7)  # all rows alike: the same step


def test_tokenize_round_refuses_a_truncated_row_and_a_dropped_one(tmp_path):
    rendered, rows = _singleton_rows(GROUPS)
    trainer, tokenizer = _trainer(tmp_path, Dataset.from_list(rendered[:2]), accumulation=2)
    long = [{**rendered[0], "completions": [" ".join(["yes"] * (WIDTH + 3))]}]
    with pytest.raises(ValueError, match="max_completion_length"):
        stream.tokenize_round(trainer, tokenizer, long, rows[:1])
    trainer.args.drop_degenerate_groups = True
    with pytest.raises(ValueError, match="drop_degenerate_groups"):
        stream.tokenize_round(trainer, tokenizer, rendered, rows)
    trainer.args.drop_degenerate_groups = False
    with pytest.raises(ValueError, match="exactly one completion"):
        stream.tokenize_round(trainer, tokenizer, rendered, [{**rows[0], "advantages": [1.0, 2.0]}] + rows[1:])
    with pytest.raises(ValueError, match="positive"):
        stream.tokenize_round(trainer, tokenizer, rendered, [{**rows[0], "group_sizes": [0.0]}] + rows[1:])


def _stub_render(row, tokenizer, tools_field=None, reasoning_effort_field=None):
    def text(messages):
        return " ".join(m["content"] for m in messages)

    return {"prompt": text(row["prompt"]), "completions": [text(c) for c in row["completions"]]}


def _round_rows(n: int) -> tuple[list[dict], dict]:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "golf"]
    rows = []
    for i in range(6):
        win = i % 2 == 0
        rows.append({
            "prompt": [{"role": "user", "content": f"question {words[(i + n) % 6]} answer"}],
            "completions": [[{"role": "assistant", "content": "yes hotel" if win else "no india juliet"}]],
            "rewards": [1.0 if win else 0.0],
            "tools": None,
            "advantages": [0.7 if win else -0.7],
            "group_sizes": [2.0],
            "meta": {"tokens": 6 if win else 7},  # 3 prompt tokens, the reply's 2 or 3 and its end token
        })
    meta = {"groups": ["g1", "g2", "g3"], "stats": {"hint_rows": 0, "group_all_fail": 2, "call_over_cap": 4},
            "staleness": {"0": 4, "1": 2}}
    return rows, meta


def _adapter(trainer) -> dict:
    return {k: v.detach().clone() for k, v in trainer.model.state_dict().items() if "lora_" in k}


def test_rounds_keep_one_model_and_optimizer_publish_each_policy_and_resume(tmp_path):
    run_dir = tmp_path / "run"
    rendered, _ = _singleton_rows(GROUPS)
    trainer, tokenizer = _trainer(tmp_path / "out", Dataset.from_list(rendered[:2]), accumulation=3, learning_rate=1e-2, peft=True)
    asked, optimizers, snapshots = [], [], []

    def wait_round(run, cfg, n, version, sleep=None):
        asked.append((n, version))
        return _round_rows(n)

    def publish(run, version, path, **info):
        optimizers.append(trainer.optimizer)
        snapshots.append(_adapter(trainer))
        return serving.publish(run, version, path, **info)

    cfg = SimpleNamespace(run_dir=str(run_dir), max_rounds=3)
    scalars = tb.Scalars(run_dir / "tb" / "trainer", "trainer")
    done = stream.run_rounds(trainer, tokenizer, _stub_render, cfg, wait_round=wait_round, publish=publish,
                             latest=serving.latest, scalars=scalars)
    scalars.close()

    # round n trains on data requested with the newest published version n-1, and publishes version n
    assert done == 3 and asked == [(1, 0), (2, 1), (3, 2)]
    assert [p["version"] for p in serving.policies(run_dir)] == [1, 2, 3]
    assert [p["rows"] for p in serving.policies(run_dir)] == [6, 6, 6]
    # one optimizer for the whole run, its moments carried across rounds: 2 steps per round
    assert len({id(o) for o in optimizers}) == 1
    assert {int(s["step"]) for s in trainer.optimizer.state_dict()["state"].values()} == {6}
    # each round moved the adapter
    key = next(k for k in snapshots[0] if "lora_B" in k)
    assert not torch.equal(snapshots[0][key], snapshots[1][key]) and not torch.equal(snapshots[1][key], snapshots[2][key])
    for version in (1, 2, 3):
        path = run_dir / "policies" / f"v{version:05d}"
        assert (path / "adapter_model.safetensors").exists() and (path / "adapter_config.json").exists()
        assert (path / stream.OPTIMIZER_FILE).exists()
    # the saved adapter is the live one, and the fold's reader takes Halo's file as written
    saved = load_file(run_dir / "policies" / "v00003" / "adapter_model.safetensors")
    live = {k.replace(".default", ""): v for k, v in _adapter(trainer).items()}
    assert set(saved) == set(live) and all(torch.equal(saved[k], live[k]) for k in saved)
    header, base = fold.read_header(run_dir / "policies" / "v00003" / "adapter_model.safetensors")
    module = next(k for k in saved if k.endswith("lora_A.weight")).removesuffix(".lora_A.weight")
    with open(run_dir / "policies" / "v00003" / "adapter_model.safetensors", "rb") as f:
        a = fold.read_tensor(f, header, base, f"{module}.lora_A.weight")
        b = fold.read_tensor(f, header, base, f"{module}.lora_B.weight")
    expected = (saved[f"{module}.lora_B.weight"] @ saved[f"{module}.lora_A.weight"]).numpy()
    assert np.allclose(b @ a, expected, rtol=1e-6, atol=1e-8) and np.abs(expected).max() > 0

    # dashboards: Halo's step logs on one step axis across rounds, and the round scalars
    lines = [json.loads(x) for x in (run_dir / "tb" / "trainer" / "metrics.jsonl").read_text().splitlines()]
    by_tag = {}
    for line in lines:
        by_tag.setdefault(line["tag"], []).append(line)
    assert {"train/loss", "train/grad_norm", "train/learning_rate", "round/rows", "round/rows_per_hour",
            "round/tokens_max", "round/render_vs_server_tokens_max_abs", "staleness/mean", "staleness/max",
            "round_dropped/group_all_fail", "round_dropped/call_over_cap"} <= set(by_tag)
    assert [x["step"] for x in by_tag["train/loss"]] == [1, 2, 3, 4, 5, 6]
    assert [x["value"] for x in by_tag["staleness/mean"]] == pytest.approx([2 / 6] * 3)
    assert [x["value"] for x in by_tag["round/render_vs_server_tokens_max_abs"]] == [0.0, 0.0, 0.0]
    assert all(x["value"] == pytest.approx(1e-2) for x in by_tag["train/learning_rate"])

    # ---- the process dies; a new one continues from the newest policy
    restarted, tokenizer = _trainer(tmp_path / "out2", Dataset.from_list(rendered[:2]), accumulation=3, learning_rate=1e-2, peft=True)
    assert not torch.equal(_adapter(restarted)[key], _adapter(trainer)[key])
    stream.restore_policy(restarted, serving.latest(run_dir))
    for name, value in _adapter(trainer).items():
        torch.testing.assert_close(_adapter(restarted)[name], value, msg=name)
    assert {int(s["step"]) for s in restarted.optimizer.state_dict()["state"].values()} == {6}
    done = stream.run_rounds(restarted, tokenizer, _stub_render, cfg, wait_round=wait_round, publish=serving.publish,
                             latest=serving.latest, max_rounds=1)
    assert done == 1 and asked[-1] == (4, 3) and serving.latest(run_dir)["version"] == 4
    assert {int(s["step"]) for s in restarted.optimizer.state_dict()["state"].values()} == {8}


def test_window_stats_hold_the_loss_mask_against_the_servers_reply_tokens_and_refuse_a_wrong_mask():
    def collator(features):  # what AssistantSpanCollator leaves for one row: 1 on the tokens the loss reads
        return {"completion_attention_mask": torch.tensor([features[0]["mask"]])}

    # two replies (12 and 8 tokens) around a tool result of 30, one reply, and a call row of an episode without counts
    window, tool = [1] * 12 + [0] * 30 + [1] * 8, [1] * 50
    tokenized = [{"mask": window}, {"mask": [1] * 9}, {"mask": [1] * 4}]
    rows = [{"meta": {"eid": "e1", "c": 0, "n_calls": 2, "reply_tokens": 20}},
            {"meta": {"eid": "e1", "c": 2, "n_calls": 1, "reply_tokens": 10}},
            {"meta": {"eid": "e2", "c": 0}}]
    assert stream.window_stats(collator, tokenized, rows) == {
        "round/calls": 4, "round/calls_per_row_mean": pytest.approx(4 / 3), "round/calls_per_row_max": 2,
        "round/loss_tokens_mean": pytest.approx(11.0), "round/mask_vs_server_tokens_mean_abs": 0.5,
        "round/mask_vs_server_tokens_max_abs": 1, "round_dropped/mask_rows": 0}
    with pytest.raises(ValueError, match="keeps 50 tokens but the server generated 20"):  # the tool result in the loss
        stream.window_stats(collator, [{"mask": tool}, *tokenized[1:]], rows)
    with pytest.raises(ValueError, match="keeps 8 tokens but the server generated 20"):  # only the last reply
        stream.window_stats(collator, [{"mask": [0] * 42 + [1] * 8}, *tokenized[1:]], rows)
    with pytest.raises(ValueError, match="mask is empty"):
        stream.window_stats(collator, [*tokenized[:2], {"mask": [0] * 4}], rows)
    # an unattended run: one wrong row of eight is named for the caller to drop, the round's figures are the others'
    many, bad = [*tokenized, *[{"mask": [1] * 9}] * 5], []
    many_rows = [*rows, *[rows[1]] * 5]
    stats = stream.window_stats(collator, [{"mask": tool}, *many[1:]], many_rows, bad)
    assert bad == [0] and stats["round_dropped/mask_rows"] == 1 and stats["round/calls"] == 7
    with pytest.raises(ValueError, match="2 of 3 window rows have a wrong loss mask"):  # a wrong marker: not an odd row
        stream.window_stats(collator, [{"mask": tool}, {"mask": [0] * 9}, tokenized[2]], rows, [])


def test_a_round_of_window_rows_is_checked_before_it_trains_and_logs_its_calls_per_row(tmp_path):
    run_dir = tmp_path / "run"
    rendered, _ = _singleton_rows(GROUPS)
    trainer, tokenizer = _trainer(tmp_path / "out", Dataset.from_list(rendered[:2]), accumulation=3, learning_rate=1e-2, peft=True)
    served = {"extra": 0}

    def wait_round(run, cfg, n, version, sleep=None):
        rows, meta = _round_rows(n)
        for row in rows:  # one reply per row: this collator's mask is the reply and its end token (tokens - 3 prompt)
            row["meta"].update(n_calls=1, reply_tokens=row["meta"]["tokens"] - 3 + served["extra"])
        return rows, meta

    cfg = SimpleNamespace(run_dir=str(run_dir), max_rounds=1, row_unit="segment")
    scalars = tb.Scalars(run_dir / "tb" / "trainer", "trainer")
    assert stream.run_rounds(trainer, tokenizer, _stub_render, cfg, wait_round=wait_round, publish=serving.publish,
                             latest=serving.latest, scalars=scalars) == 1
    scalars.close()
    lines = [json.loads(x) for x in (run_dir / "tb" / "trainer" / "metrics.jsonl").read_text().splitlines()]
    last = {line["tag"]: line["value"] for line in lines}
    assert last["round/calls"] == 6 and last["round/calls_per_row_mean"] == 1.0 and last["round/calls_per_row_max"] == 1
    assert last["round/mask_vs_server_tokens_max_abs"] == 0 and last["round/loss_tokens_mean"] == pytest.approx(3.5)
    served["extra"] = 40  # the server generated far more than the mask keeps: the round must not train
    with pytest.raises(ValueError, match="the server generated"):
        stream.run_rounds(trainer, tokenizer, _stub_render, cfg, wait_round=wait_round, publish=serving.publish,
                          latest=serving.latest, max_rounds=1)
    assert serving.latest(run_dir)["version"] == 1


def test_the_folds_bf16_rounding_is_torchs():
    torch.manual_seed(0)
    x = torch.cat([torch.randn(20000) * 3, torch.tensor([0.0, 1.0, 1.00390625, 1.01171875, -2.5e-5, 6.02e23, 1e-30])])
    ours = fold.f32_to_bf16(x.numpy())
    theirs = x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(ours, theirs)
    assert np.array_equal(fold.bf16_to_f32(ours), x.to(torch.bfloat16).float().numpy())


def test_tensorboard_reads_the_event_files(tmp_path):
    accumulator = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    scalars = tb.Scalars(tmp_path)
    for step in range(3):
        scalars.scalars({"reward/mean": 0.1 * step, "solve/cold": 0.5}, step)
    scalars.close()
    events = accumulator.EventAccumulator(str(tmp_path))
    events.Reload()
    assert set(events.Tags()["scalars"]) == {"reward/mean", "solve/cold"}
    assert [(e.step, round(e.value, 4)) for e in events.Scalars("reward/mean")] == [(0, 0.0), (1, 0.1), (2, 0.2)]


RECORDED = sorted(glob.glob(str(HALO_ROOT.parent / "recall_agent/runs/calib_luna/_tainted/box_inkling_32k_max_v8/*/*/results.jsonl")))


@pytest.mark.skipif(not RECORDED, reason="no recorded pi episodes on this machine")
def test_recorded_model_calls_render_through_halo_to_the_token_count_the_server_saw():
    """Real pi episodes of Inkling-2-Mini (recorded eval rows, used here only to check rendering): every model call
    renders through Halo's offline renderer (the prefix invariant holds for prompts that end in tool results and hold
    earlier reasoning), and the longest prompt Halo renders has exactly the token count of the longest request the
    server reported for that episode. So a row is the prompt as it was sent."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except OSError:
        pytest.skip("the Inkling-2-Mini tokenizer is not cached here")
    halo_script = stream.load_halo_script(str(HALO_ROOT))
    checked = 0
    for path in RECORDED[:2]:
        with open(path) as f:
            episodes = [json.loads(line) for line in f]
        episode = next(e for e in episodes if (e.get("model_calls") or {}).get("segments") and e.get("max_request_tokens"))
        payload = {"segments": episode["model_calls"]["segments"], "tools": episode.get("tools")}
        lengths = []
        for call in buffer.episode_calls(payload):
            row = {"prompt": call["prompt"], "completions": [call["completion"]], "rewards": [1.0], "tools": payload["tools"]}
            rendered = stream.render_rows([row], tokenizer, halo_script.render_offline_grpo_row)[0]
            assert rendered["completions"][0].strip(), "an empty completion would train nothing"
            lengths.append(len(tokenizer(rendered["prompt"], add_special_tokens=False)["input_ids"]))
        assert max(lengths) == episode["max_request_tokens"]
        checked += len(lengths)
    assert checked >= 40


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
