#!/usr/bin/env python
"""The trainer side of the async loop (design: ops/training-recipe.md). Runs in the Halo image, from Halo's root:

  RUN_DIR=<loop run dir> LOOP_CONFIG=<run dir>/config.json RECALL_AGENT=<dir holding recall_agent/> \
      python <this file> runs/train/configs/halo-trainer.yaml --attn_implementation=sdpa --output_dir=<empty dir>
  ROUNDS_PER_PROCESS=1 ...               # exit with code 75 after that many rounds; the loop starts a new process
  ... --probe 6000,12000,20000,28000     # one step per row length, prints peak GPU memory, publishes nothing

Halo's OfflineGRPOTrainer is built once and stays loaded. Round n: take the round's rows from the buffer
(recall_agent.train.buffer.wait_round; blocks until the rollouts have produced enough), render and tokenize them with
Halo's own functions, put each row's stored advantage and group size in place of the ones Halo computed (a row is one
model call, or with row_unit segment a window of consecutive calls; either way a singleton whose group is the
episode's rollouts, so Halo's own value is 0), run trainer.train() over the round, save the adapter as policy version
n and append it to policies/manifest.jsonl.
  ROW_REASONING_EFFORT=none ...          # render rows with the effort level the rollouts sent (unset: the template's
                                         # default line, "0.9", where thinking-off requests carried "0")

No change to halo/: the loss, the step normalizer, the KL term, the checkpoint writer are Halo's. This file touches
two trainer attributes between rounds (train_dataset and _cached_train_group_ids, what Halo's constructor sets)."""
from __future__ import annotations

import gc
import importlib.util
import json
import random
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits

logger = logging.getLogger("halo_offline_stream")
OPTIMIZER_FILE = "optimizer.pt"
PROBE_FLAG = "--probe"
RESTART_EXIT_CODE = 75  # "start me again, nothing failed": ROUNDS_PER_PROCESS rounds are done (recall_agent.train.run)


def load_halo_script(root: str):
    """Halo's scripts/training/grpo/offline.py as a module: its row renderer and the assistant-span classes."""
    spec = importlib.util.spec_from_file_location("halo_offline_script", os.path.join(root, "scripts/training/grpo/offline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_rows(rows: list[dict], tokenizer, render_row) -> list[dict]:
    """Chat-template each row as Halo's offline script does: prompt text, and each completion as the text that
    follows it. Rendered here, not in a datasets map: tool-call arguments differ per call and do not share a schema."""
    out = []
    for row in rows:
        rendered = render_row(
            {"prompt": row["prompt"], "completions": row["completions"], "tools": row.get("tools")},
            tokenizer,
            tools_field="tools" if row.get("tools") else None,
            reasoning_effort_field=None,
        )
        out.append({"prompt": rendered["prompt"], "completions": rendered["completions"], "rewards": row["rewards"]})
    return out


def tokenize_round(trainer, tokenizer, rendered: list[dict], rows: list[dict]) -> Dataset:
    """Halo's tokenization of the rendered rows, with each row's `advantage` and `group_size` set from the stored
    `advantages` / `group_sizes`. Raises on a row Halo truncated or dropped: a cut prompt is not the prompt that was
    sent, and a dropped row would shift every weight."""
    args = trainer.args
    if args.drop_degenerate_groups:
        raise ValueError("drop_degenerate_groups must be false: every row here is a singleton by construction")
    if any(len(r["completions"]) != 1 or len(r["advantages"]) != 1 or len(r["group_sizes"]) != 1 for r in rows):
        raise ValueError("each row carries exactly one completion with its advantage and group size")
    model = trainer.model
    tokenized, _ = tokenize_offline_splits(
        Dataset.from_list(rendered),
        None,
        args,
        tokenizer,
        getattr(model, "config", None),
        getattr(model, "generation_config", None),
    )
    group_ids = list(tokenized["group_id"])
    if group_ids != list(range(len(rows))):
        raise ValueError(f"tokenization kept {len(group_ids)} of {len(rows)} rows; expected one row per stored row")
    for index, (prompt_ids, completion_ids) in enumerate(
        zip(tokenized["prompt_input_ids"], tokenized["completion_input_ids"], strict=True)
    ):
        if args.max_prompt_length is not None and len(prompt_ids) >= args.max_prompt_length:
            raise ValueError(
                f"row {index}: the prompt fills max_prompt_length={args.max_prompt_length}, so it was cut; raise the "
                f"cap or lower the loop's row_cap"
            )
        if args.max_completion_length is not None and len(completion_ids) >= args.max_completion_length:
            raise ValueError(f"row {index}: the completion fills max_completion_length={args.max_completion_length}")
    advantages = [float(rows[g]["advantages"][0]) for g in group_ids]
    group_sizes = [float(rows[g]["group_sizes"][0]) for g in group_ids]
    if not all(size > 0 for size in group_sizes):
        raise ValueError("group sizes must be positive: the loss divides by them")
    tokenized = tokenized.remove_columns(["advantage", "group_size"])
    return tokenized.add_column("advantage", advantages).add_column("group_size", group_sizes)


def set_round(trainer, tokenized: Dataset) -> None:
    trainer.train_dataset = tokenized
    trainer._cached_train_group_ids = list(tokenized["group_id"])


def token_stats(tokenized: Dataset, rows: list[dict]) -> dict:
    """Row lengths as Halo tokenized them, and how far they are from the server's own count for the same call (0 when
    Halo's rendering reproduces the request; the check that a row is the prompt as sent)."""
    lengths = [len(p) + len(c) for p, c in zip(tokenized["prompt_input_ids"], tokenized["completion_input_ids"])]
    served = [r["meta"]["tokens"] for r in rows if r.get("meta")]
    out = {"round/tokens_max": max(lengths), "round/tokens_mean": sum(lengths) / len(lengths)}
    if len(served) == len(lengths):
        diffs = [abs(a - b) for a, b in zip(lengths, served)]
        out["round/render_vs_server_tokens_mean_abs"] = sum(diffs) / len(diffs)
        out["round/render_vs_server_tokens_max_abs"] = max(diffs)
    return out


def window_stats(collator, tokenized: Dataset, rows: list[dict], bad: list | None = None) -> dict:
    """A round of window rows (row_unit segment): calls per row, and per row the loss tokens the trainer's collator
    keeps against the server's completion_tokens summed over the row's calls. Both count the same tokens, each reply
    from its <|message_model|> through its end-of-sampling token: no per-call constant (936 recorded calls rendered
    and masked by Halo's code: equal on all but two, those one token apart). A row is wrong when its mask is empty,
    the collator refuses it, or the mask is more than 20% (plus a token per call) away: tool results or user text
    inside the loss, or replies outside it. Without `bad` the first wrong row raises. With `bad` (a list) the wrong
    rows' indexes are appended to it for the caller to drop, and only a round with more than a quarter of its rows
    wrong raises: an odd row must not stop an unattended run, a wrong marker or template must. A row without the
    server's count (an episode the gateway has no aligned record of) is only checked for an empty mask."""
    calls, kept, diffs, errors = [], [], [], []
    for index, row in enumerate(rows):
        meta = row.get("meta") or {}
        n_calls, served = meta.get("n_calls", 1), meta.get("reply_tokens")
        where = f"row {index} ({meta.get('eid')}, call {meta.get('c')}, {n_calls} calls)"
        try:
            mask = int(collator([tokenized[index]])["completion_attention_mask"].sum())
        except Exception as error:
            if bad is None:
                raise
            errors.append((index, f"{where}: the collator refused it ({type(error).__name__}: {error})"))
            continue
        if mask == 0:
            errors.append((index, f"{where}: the loss mask is empty, the row would train nothing; is the assistant "
                                  f"marker the chat template's?"))
        elif served is not None and abs(mask - served) > 0.2 * served + n_calls:
            errors.append((index, f"{where}: the loss mask keeps {mask} tokens but the server generated {served} over "
                                  f"these calls; the mask must cover the replies and nothing else (never tool "
                                  f"results or user text)"))
        else:
            calls.append(n_calls)
            kept.append(mask)
            if served is not None:
                diffs.append(abs(mask - served))
            continue
        if bad is None:
            raise ValueError(errors[-1][1])
    if errors:
        if len(errors) > len(rows) / 4:
            raise ValueError(f"{len(errors)} of {len(rows)} window rows have a wrong loss mask; first: {errors[0][1]}")
        for _, text in errors:
            logger.warning(f"window row dropped: {text}")
        bad.extend(index for index, _ in errors)
    out = {"round/calls": sum(calls), "round/calls_per_row_mean": sum(calls) / len(calls),
           "round/calls_per_row_max": max(calls), "round/loss_tokens_mean": sum(kept) / len(kept),
           "round_dropped/mask_rows": len(errors)}
    if diffs:
        out["round/mask_vs_server_tokens_mean_abs"] = sum(diffs) / len(diffs)
        out["round/mask_vs_server_tokens_max_abs"] = max(diffs)
    return out


class RoundLog(TrainerCallback):
    """Halo's step logs (loss, KL, grad norm, learning rate, sign metrics) on one step axis across rounds: HF's
    global_step starts over at every trainer.train()."""

    def __init__(self, scalars):
        self.scalars, self.offset, self.last = scalars, 0, {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = {f"train/{k}": v for k, v in (logs or {}).items() if isinstance(v, (int, float))}
        self.last.update(values)
        if self.scalars is not None:
            self.scalars.scalars(values, self.offset + state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        self.offset += state.global_step


def trajectory_steps(rows: list[dict], per_step: int, rng) -> list[list[int]]:
    """Row indexes per optimizer step: whole rollouts only (all rows of one meta.eid stay together), at least per_step
    rollouts a step, the round's rollouts spread evenly over its steps in a shuffled order. Halo's loss divides by the
    token count of the whole optimizer step, so a rollout's windows inside one step weigh exactly as one row holding
    the rollout would."""
    by_eid: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_eid.setdefault(row["meta"]["eid"], []).append(index)
    eids = list(by_eid)
    rng.shuffle(eids)
    n_steps = max(1, len(eids) // per_step)
    return [[i for eid in eids[k::n_steps] for i in by_eid[eid]] for k in range(n_steps)]


def publish_round(trainer, run_dir: Path, version: int, publish, **info) -> dict:
    """Save the adapter (Halo's save_model) and the optimizer state, then name the directory in the manifest."""
    path = run_dir / "policies" / f"v{version:05d}"
    trainer.save_model(str(path))
    if trainer.optimizer is not None:
        torch.save(trainer.optimizer.state_dict(), path / OPTIMIZER_FILE)
    return publish(run_dir, version, path, **info)


def restore_policy(trainer, entry: dict) -> None:
    """A restarted trainer continues from the newest published policy: the adapter through Halo's restore (key and
    shape checked), the optimizer state when it loads; otherwise the optimizer starts fresh and says so."""
    restored = restore_adapters(entry["path"], trainer.model, is_cp_mode=False)
    if restored is None:
        raise RuntimeError(f"policy v{entry['version']} at {entry['path']} holds no adapter to resume from")
    state = Path(entry["path"]) / OPTIMIZER_FILE
    if not state.exists():
        logger.warning("no optimizer state beside the adapter: the optimizer starts fresh")
        return
    try:
        trainer.create_optimizer()
        trainer.optimizer.load_state_dict(torch.load(state, map_location="cpu"))
        for group in trainer.optimizer.param_groups:  # the saved state carries the old rate: the config's rate wins
            group["lr"] = trainer.args.learning_rate
            group.pop("initial_lr", None)
    except Exception as error:  # a different optimizer build: training goes on with fresh moments
        logger.warning(f"optimizer state not restored ({type(error).__name__}: {error}): the optimizer starts fresh")


def run_rounds(trainer, tokenizer, render_row, loop_cfg, *, wait_round, publish, latest, scalars=None,
               max_rounds: int = 0, sleep=time.sleep) -> int:
    """Train rounds until loop_cfg.max_rounds (or max_rounds) are done. Returns the number of rounds trained."""
    run_dir = Path(loop_cfg.run_dir)
    log = RoundLog(scalars)
    trainer.add_callback(log)
    limit = max_rounds or loop_cfg.max_rounds
    entry = latest(run_dir)
    version = entry["version"] if entry else 0
    log.offset = int((entry or {}).get("steps") or 0)  # a restarted trainer continues the step axis of its policies
    done = 0
    while not limit or done < limit:
        n = version + 1
        waited = time.monotonic()
        rows, meta = wait_round(run_dir, loop_cfg, n, version, sleep=sleep)
        waited = time.monotonic() - waited
        tokenized = tokenize_round(trainer, tokenizer, render_rows(rows, tokenizer, render_row), rows)
        windows = {}
        if getattr(loop_cfg, "row_unit", "") == "segment":
            bad = []
            windows = window_stats(trainer.data_collator, tokenized, rows, bad)
            if bad:  # train the round without them: the same proven path, one row per stored row
                rows = [row for index, row in enumerate(rows) if index not in set(bad)]
                tokenized = tokenize_round(trainer, tokenizer, render_rows(rows, tokenizer, render_row), rows)
        per_step = int(loop_cfg.extra.get("trajectories_per_step", 0))
        steps = trajectory_steps(rows, per_step, random.Random(n)) if per_step else [list(range(len(rows)))]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for step in steps:
            if per_step:  # one optimizer step over these whole rollouts: accumulate over all their rows
                trainer.args.gradient_accumulation_steps = len(step)
                set_round(trainer, tokenized.select(step))
            else:
                set_round(trainer, tokenized)
            trainer.train()
        seconds = time.monotonic() - started
        publish_round(trainer, run_dir, n, publish, round=n, rows=len(rows), steps=log.offset, seconds=round(seconds, 1))
        values = {
            "round/rows": len(rows),
            "round/groups": len(meta["groups"]),
            "round/seconds": seconds,
            "round/rows_per_hour": len(rows) / seconds * 3600,
            "round/trajectories": len({r["meta"]["eid"] for r in rows}),
            "round/optimizer_steps": len(steps),
            "round/trajectories_partial": meta["stats"].get("trajectories_partial", 0),
            "round/waited_for_rows_s": waited,
            "round/hint_rows": meta["stats"].get("hint_rows", 0),
            "staleness/mean": sum(int(k) * v for k, v in meta["staleness"].items()) / len(rows),
            "staleness/max": max(int(k) for k in meta["staleness"]),
            **{f"round_dropped/{k}": v for k, v in meta["stats"].items() if k.startswith(("group_", "call_", "hint_"))},
            **token_stats(tokenized, rows),
            **windows,
        }
        if torch.cuda.is_available():
            values["round/gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        if scalars is not None:
            scalars.scalars(values, n)
        logger.info(f"round {n}: {json.dumps({k: round(v, 3) for k, v in values.items()})}")
        version, done = n, done + 1
    return done


def probe_spec(item) -> tuple[int, int]:
    """"20000" or "20000:2000": total tokens of the row, then its completion tokens (default PROBE_COMPLETION or 64)."""
    length, _, reply = str(item).partition(":")
    return int(length), int(reply or os.environ.get("PROBE_COMPLETION", "64"))


def probe_rows(specs: list, tokenizer) -> tuple[list[dict], list[dict]]:
    """Synthetic rows, already rendered: one per spec (see probe_spec)."""
    word = " the"
    unit = len(tokenizer(word, add_special_tokens=False)["input_ids"])
    rendered, rows = [], []
    for length, reply in map(probe_spec, specs):
        rendered.append({"prompt": word * ((length - reply) // unit), "completions": [word * (reply // unit)], "rewards": [1.0]})
        rows.append({"completions": [None], "advantages": [1.0], "group_sizes": [1.0]})
    return rendered, rows


def run_probe(trainer, tokenizer, lengths: list) -> None:
    """One optimizer step per row length; prints the peak GPU memory of each (and what the training forward leaves
    allocated, the rest of the peak being the backward's working memory). The first thing to run on a new GPU type: it
    replaces the extrapolated row caps in recall_agent/train/config.py with measured ones."""
    gib = 2**30
    print(f"PROBE loaded allocated_gib={torch.cuda.memory_allocated() / gib:.1f} "
          f"total_gib={torch.cuda.get_device_properties(0).total_memory / gib:.1f} gpu={torch.cuda.get_device_name(0)}", flush=True)
    after_forward = {}

    def note_forward(module, args, output):
        if torch.is_grad_enabled():
            after_forward.update(kept=torch.cuda.memory_allocated() / gib, peak=torch.cuda.max_memory_allocated() / gib)

    backbone = next((m for m in trainer.model.modules() if type(m).__name__.endswith("TextModel")), trainer.model)
    hook = backbone.register_forward_hook(note_forward)
    for length in lengths:
        rendered, rows = probe_rows([length], tokenizer)
        set_round(trainer, tokenize_round(trainer, tokenizer, rendered, rows))
        torch.cuda.reset_peak_memory_stats()
        after_forward.clear()
        started = time.monotonic()
        try:
            trainer.train()
            print(f"PROBE tokens={length} peak_gib={torch.cuda.max_memory_allocated() / gib:.1f} "
                  f"reserved_gib={torch.cuda.max_memory_reserved() / gib:.1f} "
                  f"forward_peak_gib={after_forward.get('peak', 0):.1f} forward_kept_gib={after_forward.get('kept', 0):.1f} "
                  f"seconds={time.monotonic() - started:.1f}", flush=True)
        except torch.OutOfMemoryError:
            print(f"PROBE tokens={length} OOM at peak_gib={torch.cuda.max_memory_allocated() / gib:.1f} "
                  f"forward_kept_gib={after_forward.get('kept', 0):.1f}", flush=True)
            if trainer.optimizer is not None:
                trainer.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    hook.remove()
    if os.environ.get("PROBE_GRADCHECK"):
        grad_check(trainer.model, int(os.environ["PROBE_GRADCHECK"]))


def grad_check(model, tokens: int) -> None:
    """The adapters' gradient on one random row with the loop messages built inside the layers and in upstream's
    order. The two must agree as closely as two runs of the same order do."""
    import inkling_messages  # noqa: PLC0415

    model.train()
    checkpointing = sorted({getattr(m, "gradient_checkpointing", None) for m in model.modules()} - {None})
    print(f"GRADCHECK tokens={tokens} gradient_checkpointing={checkpointing}", flush=True)
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 50000, (1, tokens), generator=generator).to(model.device)

    def gradient(deferred: bool) -> tuple[float, torch.Tensor]:
        inkling_messages.set_deferred(model, deferred)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids).logits[:, -257:-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[0, -256:])
        loss.backward()
        flat = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.requires_grad and p.grad is not None])
        return loss.item(), flat

    runs = {name: gradient(deferred) for name, deferred in (("upstream", False), ("upstream_again", False), ("inside", True))}
    model.zero_grad(set_to_none=True)
    reference = runs["upstream"][1]
    for name in ("upstream_again", "inside"):
        loss, flat = runs[name]
        cosine = torch.nn.functional.cosine_similarity(reference, flat, dim=0).item()
        print(f"GRADCHECK {name} vs upstream: loss {loss:.6f} vs {runs['upstream'][0]:.6f} cosine={cosine:.6f} "
              f"norm_ratio={(flat.norm() / reference.norm()).item():.6f} "
              f"relative_error={((flat - reference).norm() / reference.norm()).item():.2e} entries={flat.numel()}", flush=True)


def main() -> None:
    root = os.environ.get("HALO_ROOT", os.getcwd())
    sys.path.insert(0, os.environ.get("RECALL_AGENT", os.path.join(os.path.dirname(__file__), "..", "..", "recall_agent")))
    probe = None
    if PROBE_FLAG in sys.argv:
        at = sys.argv.index(PROBE_FLAG)
        probe = sys.argv[at + 1].split(",")
        del sys.argv[at : at + 2]

    # Imported here: recall_agent's path comes from the environment, and Halo's entry points parse sys.argv.
    from recall_agent.train import buffer, serving  # noqa: PLC0415
    from recall_agent.train.config import load  # noqa: PLC0415
    from recall_agent.train.tb import Scalars  # noqa: PLC0415

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # noqa: PLC0415
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.entrypoints.model_setup import (  # noqa: PLC0415
        apply_prompt_completion_window,
        default_padded_attn_implementation,
        load_export_processor,
        load_model_and_tokenizer,
        log_model_info,
    )
    from halo.entrypoints.script import (  # noqa: PLC0415
        configure_balancing_and_build_callbacks,
        distributed_trainer_kwargs,
        init_training_script,
        parse_script_args,
    )
    from halo.model_loading.parallel.peft_setup import configure_adapter_training  # noqa: PLC0415
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer  # noqa: PLC0415

    halo_script = load_halo_script(root)
    args, grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args, grpo_config, model_config, dist_args, script_prefix="offline-grpo-stream", trainer_cls=OfflineGRPOTrainer
    )
    parallelism_config = context.parallelism_config
    if parallelism_config.data_parallel_size != 1 or parallelism_config.is_cp_mode:
        raise ValueError("the stream trainer runs one process on one GPU (Mini at EP1)")
    if grpo_config.num_train_epochs != 1 or grpo_config.max_steps > 0 or grpo_config.save_strategy != "no":
        raise ValueError("set num_train_epochs: 1, max_steps: -1 and save_strategy: 'no': a round is one pass over "
                         "its rows, and policies are saved by this script")

    requested_attn = default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks, context_parallel=False)
    model, tokenizer = load_model_and_tokenizer(context, grpo_config, model_config, args, attn_default=requested_attn)
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=grpo_config.max_prompt_length,
        max_completion_length=grpo_config.max_completion_length,
    )
    if model.config.model_type == "inkling2_loop" and os.environ.get("INKLING_MESSAGES_IN_LAYERS", "1") != "0":
        import inkling_messages  # noqa: PLC0415  (needs transformers' Inkling classes and Halo, as the lines above)

        inkling_messages.install(model)
        logger.info("Inkling-2-Mini loop messages are built inside each looped layer's checkpoint (inkling_messages.py)")
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    if peft_config is None:
        raise ValueError("the stream trainer publishes adapters: set use_peft: true")
    ref_model = halo_script._load_kl_reference(
        args, context, grpo_config, model_config, policy=model, tokenizer=tokenizer, peft_config=peft_config,
        attn_default=requested_attn,
    )
    log_model_info(model, tokenizer)
    callbacks = configure_balancing_and_build_callbacks(args, grpo_config, model, context, generate_callback=None)

    loop_cfg = load(os.environ.get("LOOP_CONFIG"), run_dir=os.environ.get("RUN_DIR"))  # a probe needs neither
    run_dir = Path(loop_cfg.run_dir)
    entry = serving.latest(run_dir)

    effort = os.environ.get("ROW_REASONING_EFFORT")

    def render_row(row, tokenizer, tools_field, reasoning_effort_field):
        if effort:  # the template's "Thinking effort level" line as the server rendered it for the rollouts
            row, reasoning_effort_field = {**row, "reasoning_effort": effort}, "reasoning_effort"
        return halo_script.render_offline_grpo_row(row, tokenizer, tools_field, reasoning_effort_field)

    def count_tokens(messages, tools):
        row = {"prompt": messages[:-1], "completions": [messages[-1:]], "tools": tools}
        rendered = render_row(row, tokenizer, "tools" if tools else None, None)
        return len(tokenizer(rendered["prompt"] + rendered["completions"][0], add_special_tokens=False)["input_ids"])

    def sync():  # two machines: SYNC_CMD fetches new episodes and pushes published policies
        if os.environ.get("SYNC_CMD"):  # never fatal: since Dec 7 23:30 IST the exchange may be gone (box rollouts)
            try:
                subprocess.run(os.environ["SYNC_CMD"] + " trainer", shell=True, timeout=120, check=False)
            except subprocess.TimeoutExpired:
                logger.warning("sync: SYNC_CMD did not finish in 120 s; going on with the episodes at hand")

    def wait_round(run_dir, cfg, n, version, sleep=time.sleep):
        return buffer.wait_round(run_dir, cfg, n, version, count_tokens, sleep=sleep, before_poll=sync)

    def publish(run_dir, version, path, **info):
        entry = serving.publish(run_dir, version, path, **info)
        sync()
        return entry

    if probe:
        rendered, rows = probe_rows(probe[:1], tokenizer)
    else:
        rows, _ = wait_round(run_dir, loop_cfg, (entry["version"] if entry else 0) + 1, entry["version"] if entry else 0)
        rendered = render_rows(rows[:2], tokenizer, render_row)
    marker = os.environ.get(halo_script.ASSISTANT_MARKER_ENV)
    if loop_cfg.row_unit == "segment" and not marker:
        raise ValueError(f"row_unit: segment trains several replies per row: set {halo_script.ASSISTANT_MARKER_ENV}")
    trainer_cls = halo_script.AssistantSpanOfflineGRPOTrainer if marker else OfflineGRPOTrainer
    trainer = trainer_cls(
        model=model,
        args=grpo_config,
        train_dataset=Dataset.from_list(rendered),  # replaced before the first step; the constructor needs one
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=None,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=False),
    )
    if marker:
        trainer.data_collator = halo_script.AssistantSpanCollator(trainer.padding_value, tokenizer, marker)
    trainer.export_processing_class = load_export_processor(model_config, args, tokenizer)
    if probe:
        run_probe(trainer, tokenizer, probe)
    else:
        if entry:
            restore_policy(trainer, entry)
        per_process = int(os.environ.get("ROUNDS_PER_PROCESS", "0"))
        run_rounds(
            trainer,
            tokenizer,
            render_row,
            loop_cfg,
            wait_round=wait_round,
            publish=publish,
            latest=serving.latest,
            scalars=Scalars(run_dir / "tb" / "trainer", "trainer"),
            max_rounds=per_process,
        )
        if per_process:  # the fallback if a second trainer.train() in one process misbehaves on the GPU
            trainer.cleanup_ep()
            sys.exit(RESTART_EXIT_CODE)
    trainer.cleanup_ep()


if __name__ == "__main__":
    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415

    with_distributed_teardown(main)()
