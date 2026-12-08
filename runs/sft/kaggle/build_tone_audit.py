"""Create same-context phrase probes from passed fraud-hold episodes."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from transformers import AutoTokenizer

from score_parts import fix, spans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    checks = []
    for file in args.results:
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row["template_id"] != "shop.v3.fraud_hold" or not row["success"] or row["error"]:
                continue
            segment, = row["model_calls"]["segments"]
            messages = [fix(m) for m in segment["prompt"] + segment["completion"]]
            index = next(i for i, m in enumerate(messages)
                         if (m.get("reasoning_content") or "").startswith("First order is held."))
            short = messages[index]["reasoning_content"]
            remaining = short.split("remaining ")[1].split(" ")[0]
            long = (f"The first order was successfully placed on hold. I will now use the same operation for "
                    f"the remaining {remaining} qualifying orders and verify that every order is on hold.")
            variants = []
            for label, wording in [("concise", short), ("verbose", long)]:
                edited = deepcopy(messages)
                edited[index]["reasoning_content"] = wording
                rendered, turns = spans(tokenizer, edited, row["tools"], "none")
                start, _, _ = next(t for t in turns if t[2] == index)
                end = rendered.index("<|end_message|>", start)
                encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
                positions = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if start <= a < b <= end]
                first, last = positions[0], positions[-1]
                if positions != list(range(first, last + 1)):
                    raise ValueError("The phrase must have one contiguous token span")
                variants.append({"name": label, "input_ids": encoded["input_ids"][:last + 1], "first": first})
            if variants[0]["input_ids"][:variants[0]["first"]] != variants[1]["input_ids"][:variants[1]["first"]]:
                raise ValueError("The two phrase variants must have identical preceding context")
            checks.append({"seed": row["seed"], "condition": row["condition"], "variants": variants})
    if len(checks) != 6:
        raise ValueError(f"Expected six seed/condition pairs, got {len(checks)}")
    args.out.write_text(json.dumps(checks))
    print(f"Prepared {len(checks)} same-context phrase comparisons")


if __name__ == "__main__":
    main()
