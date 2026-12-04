"""CPU check, in the Halo image, that the assistant-span collator in our offline.py keeps only the policy's turns in the
GRPO loss: renders one real group from data/grpo/train.jsonl with Inkling-2-Mini's template, tokenizes it as the trainer
does, and prints the masked-in and masked-out text per completion.

  modal run runs/check_grpo_mask.py
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("halo-check-mask")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
         .dockerfile_commands(["ENTRYPOINT []"]).env({"HF_HOME": "/hf"})
         .add_local_file(os.path.join(HERE, "..", "halo-private", "scripts", "training", "grpo", "offline.py"),
                         "/workspace/scripts/training/grpo/offline_patched.py")
         .add_local_file(os.path.join(HERE, "..", "data", "grpo", "train.jsonl"), "/root/grpo.jsonl")
         .add_local_file("/private/tmp/claude-501/s/381429368473/scratchpad/sft_multi.json", "/root/sft_multi.json"))
vols = {"/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}


@app.function(image=image, volumes=vols, cpu=4, memory=16384, timeout=1800,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def check() -> str:
    import sys
    sys.path.insert(0, "/workspace/scripts/training/grpo")
    from functools import partial

    from transformers import AutoTokenizer

    import offline_patched as op
    from halo.data.pipeline.prompt_completion import _split_jointly

    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    row = json.loads(open("/root/grpo.jsonl").readline())
    r = op.render_offline_grpo_row(dict(row), tok, tools_field="tools", reasoning_effort_field=None)
    p_ids, _, c_ids = _split_jointly(r["prompt"], r["completions"], tok)
    feats = [{"prompt_input_ids": p_ids, "completion_input_ids": c, "advantage": 0.0, "group_size": len(c_ids),
              "group_id": 0} for c in c_ids]
    col = op.AssistantSpanCollator(tok.pad_token_id or 0, tok, "<|message_model|>")
    try:
        batch = col(feats)
    except KeyError:
        batch = col([{k: v for k, v in f.items() if k in ("prompt_input_ids", "completion_input_ids")} for f in feats])
    out = [f"span_bounds: {col.span_bounds}", f"prompt tail: {r['prompt'][-200:]!r}"]
    # SFT path (packing collator: PACKED_SPAN_POLICY + resolve_span_bounds) on a row with multi-call turns
    import torch
    from halo.data.completion_spans import PACKED_SPAN_POLICY, build_training_labels
    from halo.kernels.logprobs import LABEL_IGNORE_INDEX
    srow = json.load(open("/root/sft_multi.json"))
    text = tok.apply_chat_template(srow["messages"], tools=srow["tools"], tokenize=False)
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])
    for name, bounds in (("no bounds", None), ("span_bounds", col.span_bounds)):
        lab = build_training_labels(ids, tok, "<|message_model|>", True, attention_mask=torch.ones_like(ids),
                                    eos_token_ids=col.eos_token_ids, span_policy=PACKED_SPAN_POLICY, span_bounds=bounds)
        m = (lab[0] != LABEL_IGNORE_INDEX).tolist()
        seq = ids[0].tolist()
        out.append(f"=== SFT {name}: {sum(m)}/{len(seq)} in loss")
        out.append("IN LOSS: " + repr(tok.decode([t for t, k in zip(seq, m) if k])[:1500]))
    for i, ids in enumerate(c_ids):
        m = batch["completion_attention_mask"][i][: len(ids)].tolist()
        kept = tok.decode([t for t, k in zip(ids, m) if k])
        dropped = tok.decode([t for t, k in zip(ids, m) if not k])
        out.append(f"--- completion {i}: {len(ids)} tok, {sum(m)} in loss")
        out.append(f"IN LOSS: {kept[:700]!r}")
        out.append(f"MASKED: {dropped[:700]!r}")
    return "\n".join(out)


@app.local_entrypoint()
def main():
    print(check.remote())
