#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards."""

import os
from functools import partial

import torch
from datasets import Features, List, Value

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels, resolve_span_bounds
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

# Multi-turn completions (agent episodes) hold tool outputs between the policy's turns. With this set to the template's
# assistant marker (Inkling 2: "<|message_model|>"), the loss covers only the assistant spans; tool tokens stay context.
ASSISTANT_MARKER_ENV = "OFFLINE_GRPO_ASSISTANT_MARKER"


class AssistantSpanCollator(OfflineGRPODataCollatorWithPadding):
    """Pads as the base collator, then keeps the full mask as ``completion_full_attention_mask`` (attention) and
    narrows ``completion_attention_mask`` (the loss, token counts and sign metrics) to the assistant spans."""

    def __init__(self, pad_token_id: int, tokenizer, marker: str):
        super().__init__(pad_token_id=pad_token_id)
        self.tokenizer, self.marker = tokenizer, marker
        self.eos_token_ids = resolve_eos_token_ids(tokenizer)
        # A turn written in segments (Inkling 2 closes its text and each tool call but the last with a message end)
        # trains whole only with the template's segment closer.
        self.span_bounds = resolve_span_bounds(tokenizer, marker, self.eos_token_ids)

    def __call__(self, features):
        batch = super().__call__(features)
        attention = batch["completion_attention_mask"]
        labels = build_training_labels(
            batch["completion_input_ids"],
            self.tokenizer,
            self.marker,
            True,
            attention_mask=attention,
            eos_token_ids=self.eos_token_ids,
            span_policy=PADDED_SPAN_POLICY,
            span_bounds=self.span_bounds,
        )
        batch["completion_full_attention_mask"] = attention
        batch["completion_attention_mask"] = (labels != LABEL_IGNORE_INDEX).to(attention.dtype)
        return batch


class AssistantSpanOfflineGRPOTrainer(OfflineGRPOTrainer):
    """Attends over the whole completion while the loss reads the assistant-span mask the collator leaves."""

    @staticmethod
    def _joined_rows(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
        full = batch.get("completion_full_attention_mask")
        return OfflineGRPOTrainer._joined_rows(batch if full is None else {**batch, "completion_attention_mask": full})


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def _rendered_features(features: Features) -> Features:
    features = features.copy()
    features["prompt"] = Value("string")
    features["completions"] = List(Value("string"))
    return features


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=False,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}

    ds_processed = coordinated_map(
        ds,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        # Declared as strings: message lists that load as `Json` (tool calls whose argument keys differ) keep
        # that feature through the map, and the rendered strings would come back as lists of characters.
        features=_rendered_features(ds["train"].features),
        **map_kwargs,
    )

    # Only when the callback will consume it: the prep tokenizes the whole test split.
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )

    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    marker = os.environ.get(ASSISTANT_MARKER_ENV)
    if marker and parallelism_config.is_cp_mode:
        raise ValueError(f"{ASSISTANT_MARKER_ENV} masks the padded (non-CP) layout only; unset it or run without CP.")
    trainer = (AssistantSpanOfflineGRPOTrainer if marker else OfflineGRPOTrainer)(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    if marker:
        trainer.data_collator = AssistantSpanCollator(trainer.padding_value, tokenizer, marker)
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
