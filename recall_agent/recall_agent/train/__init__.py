"""Asynchronous offline-GRPO training loop around Halo's offline trainer (design: ops/training-recipe.md).

One process group collects episodes against the served policy (actor.py through gateway.py), another trains on them
(runs/train/halo_offline_stream.py, or fake.py in the dry run). They share a run directory and nothing else:
  episodes.jsonl + episodes/*.json.gz   actor  -> trainer   (buffer.py)
  policies/manifest.jsonl + policies/v* trainer -> actor    (serving.py)
Everything here except actor.real_episode is stdlib (+ numpy for fold.py, starlette/httpx for the gateway), so the
trainer side imports it inside the Halo image.
"""
