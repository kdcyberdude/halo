"""Which tokens Halo SFT trains on, for rows of an SFT jsonl: the real row processor and collator of
scripts/training/sft.py (train_on_completions_only, assistant_message_template "<|message_model|>", tools and
reasoning_effort fields), CPU only. Prints per row the trained spans (decoded, shortened) and checks that every
assistant turn (thought, tool call or final reply, end markers) is trained and no system, user or tool text is.

  python mask_check.py TRAIN.jsonl TOKENIZER_DIR [--rows 2] [--show]"""
import argparse
import json

from transformers import AutoConfig, AutoTokenizer

from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("tokenizer")
ap.add_argument("--rows", type=int, default=2)
ap.add_argument("--show", action="store_true")
ap.add_argument("--packing", action="store_true")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
tok.pad_token = "<|endoftext|>"
cfg = AutoConfig.from_pretrained(a.tokenizer)
eos = resolve_eos_token_ids(tok, cfg, None)
proc = build_chat_row_processor(tok, 18432, "messages", tools_field="tools", reasoning_effort_field="reasoning_effort",
                                eos_token_ids=eos)
coll = select_data_collator(tok, train_on_completions_only=True, assistant_message_template="<|message_model|>",
                            packing=a.packing, model_config=cfg)
print("eos ids", sorted(eos), [tok.decode([i]) for i in sorted(eos)], "collator", type(coll).__name__)
failed = False
for n, line in enumerate(open(a.data)):
    if n >= a.rows:
        break
    row = json.loads(line)
    enc = proc(row)
    ids = enc["input_ids"]
    batch = coll([{k: v for k, v in enc.items() if isinstance(v, list)}])
    labels = batch["labels"][0].tolist()
    ids_b = batch["input_ids"][0].tolist()
    assert ids_b[: len(ids)] == ids, "collator changed the ids"
    spans, cur = [], None
    for i, l in enumerate(labels[: len(ids)]):
        if l != -100 and cur is None:
            cur = i
        if l == -100 and cur is not None:
            spans.append((cur, i)); cur = None
    if cur is not None:
        spans.append((cur, len(ids)))
    trained = sum(e - s for s, e in spans)
    # One span per assistant message, including the final answer.
    asst = [m for m in row["messages"] if m["role"] == "assistant"]
    print(f"row {n}: {len(ids)} tokens, {trained} trained in {len(spans)} spans, {len(asst)} assistant turns")
    bad = []
    for (s, e), m in zip(spans, asst + [None] * len(spans)):
        text = tok.decode(ids[s:e])
        if a.show:
            print(f"  [{s}:{e}] {text[:160]!r} ... {text[-80:]!r}")
        if m is not None:
            targets = [(m.get("reasoning_content") or "")[:20], (m.get("content") or "")[:20]]
            targets.extend(call["function"]["name"] for call in m.get("tool_calls") or [])
            if any(target and target not in text for target in targets):
                bad.append((s, e))
    for s, e in spans:
        t = tok.decode(ids[s:e])
        if "<|message_tool" in t or "<|message_user" in t or "<|message_system" in t:
            bad.append(("leak", s, e))
    ok = len(spans) == len(asst) and not bad
    failed |= not ok
    print("  OK" if ok else f"  PROBLEM spans {len(spans)} vs turns {len(asst)}, bad {bad[:5]}")
    if spans:
        print("  before each span:", [tok.decode(ids[max(0, s - 3):s]) for s, _ in spans[:3]], "end of first:", repr(tok.decode(ids[spans[0][1] - 4:spans[0][1] + 2])))
raise SystemExit(int(failed))
