"""Measure the base model's likelihood on the same assistant tokens Halo trains on."""
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
try:
    from score_parts import kind, spans
except ModuleNotFoundError as error:
    if error.name != "score_parts":
        raise
    from recall_agent.sft.score import kind, spans


def audit(model, tokenizer, config, rows_path, results_path, limit):
    tokenizer.pad_token = "<|endoftext|>"
    processor = build_chat_row_processor(
        tokenizer,
        config.max_length,
        "messages",
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",
        eos_token_ids=resolve_eos_token_ids(tokenizer, model.config, model.generation_config),
    )
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template="<|message_model|>",
        model_config=model.config,
        generation_config=model.generation_config,
    )
    device = model.get_input_embeddings().weight.device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), Path(rows_path).open() as rows, Path(results_path).open("w") as output:
            for index, line in enumerate(rows):
                if index == limit:
                    break
                row = json.loads(line)
                rendered, turns = spans(tokenizer, row["messages"], row["tools"], row["reasoning_effort"])
                tokenized = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
                example = processor(row)
                batch = collator([example])
                ids = batch["input_ids"][0]
                labels = batch["labels"][0]
                positions = (labels[1:] != -100).nonzero(as_tuple=True)[0] + 1
                if not len(positions) or not torch.equal(ids[positions], labels[positions]):
                    raise ValueError(f"Row {index}: missing or inconsistent assistant labels")
                if ids[:len(tokenized["input_ids"])].tolist() != tokenized["input_ids"]:
                    raise ValueError(f"Row {index}: audit and trainer tokenization differ")
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    logits_to_keep=(positions - 1).to(device),
                    use_cache=False,
                ).logits[0]
                values = []
                for start in range(0, len(positions), 128):
                    keys = positions[start:start + 128]
                    block = logits[start:start + len(keys)].float()
                    chosen = block.gather(1, ids[keys].to(device).unsqueeze(1)).flatten()
                    values.extend((chosen - torch.logsumexp(block, dim=-1)).tolist())
                del logits
                buckets = defaultdict(list)
                offsets = tokenized["offset_mapping"]
                pieces = []
                for position, lp in zip(positions.tolist(), values):
                    if not math.isfinite(lp):
                        raise ValueError(f"Row {index}: nonfinite token log-probability")
                    if position >= len(offsets):
                        bucket, piece = "marker", ""
                    else:
                        left, right = offsets[position]
                        turn = next((t for t in turns if t[0] <= left < t[1]), None)
                        bucket = kind(row["messages"][turn[2]], left, rendered, turn[0]) if turn else "marker"
                        piece = rendered[left:right]
                    buckets[bucket].append(lp)
                    pieces.append((lp, position, bucket, piece))
                data = {
                    "row": index,
                    "tokens": len(values),
                    "mean_logp": sum(values) / len(values),
                    "parts": {
                        name: {"n": len(lps), "mean_logp": sum(lps) / len(lps),
                               "below_half": sum(lp < -math.log(2) for lp in lps) / len(lps)}
                        for name, lps in buckets.items()
                    },
                }
                print(json.dumps({"event": "base_likelihood", **data}), flush=True)
                data["least_likely"] = sorted(pieces)[:20]
                output.write(json.dumps(data) + "\n")
                output.flush()
    finally:
        model.train(was_training)
