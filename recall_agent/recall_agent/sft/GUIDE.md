# Writing an expert for synthetic SFT

An expert is a Python generator that acts as the model. It yields a short task-specific thought and tool calls, reads
real tool results, and ends with a plain assistant reply. The server runs the generator through the default Pi,
Playwright, and live Browser Recall environment. The same task grader used for evaluation checks the episode.

## What to demonstrate

- Use the task text and tool results as evidence. Read policies, values, form labels and link patterns before using
  them. An expert may parse intent fields as written in the prompt. Keep task generators, site internals, stored
  answers and grader details outside the conversation.
- Open representative pages in the browser. Use a script for repeated reads and calculations once the observed pages
  show the structure. Write short summaries and keep intermediate data in the episode directory.
- For a batch write, use the page to complete the first eligible item. Check Browser Recall for the request that the
  browser recorded. Replay that card for the remaining items and fill parameters with each item's observed values.
  Verify each change by reading it back. If the card is missing or the write fails verification, use the page for
  the affected items. Never construct a write request from a form action.
- Keep thoughts concise and tied to the evidence. The next action should make sense given the last result. Vary the
  wording naturally with the task. Report the verified outcome to the user in the final assistant reply.
- Make each turn deterministic for the same conversation. Large results should be summarized in the script that
  gathers them. Keep the rendered trace within 18,000 Inkling tokens for the current 18,432-token SFT loader.

`experts/shop.py` has the `fraud_hold` example. `experts/shop2.py` has a form example in `vip_tiers`.
Mark checked experts with `@expert(..., browser_first=True)`.

## Validate and export

Run from the `recall_agent` project directory with the installed Pi harness and Browser Recall daemon available.

```sh
python -m recall_agent.sft.dev shop.v3.fraud_hold --seed 31000 --out /tmp/expert-31000
python -m recall_agent.sft.dev shop.v3.fraud_hold --seed 31001 --out /tmp/expert-31001
python -m recall_agent.sft.dev shop.v3.fraud_hold --seed 31002 --out /tmp/expert-31002
python -m recall_agent.sft.build /tmp/expert-3100*/results.jsonl --tokenizer "$SFT_TOKENIZER" --out /tmp/sft-dataset
```

Inspect the per-task transcripts and `server.log`. Verify the first write in the UI, the card lookup after that
write, per-item parameters, and read-back of the changes. Check the final reply against the observed results. The
builder keeps graded train traces without truncation or continuation prompts from one live harness revision with an empty store at start.
It excludes evaluation seeds 1001–1003 and 7400. `runs/sft/kaggle/mask_check.py` checks that the Inkling collator trains
on the assistant turns, including the final reply, and masks the system, user, and tool turns.
