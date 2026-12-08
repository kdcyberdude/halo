"""Loop settings and the per-GPU profiles. Numbers marked GUESS were not measured on that GPU (ops/training-recipe.md
says where each comes from and how to check it in the first GPU hour)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# Trainer side (Inkling-2-Mini, EP1, attention LoRA, reentrant gradient checkpointing, batch 1, chunked log-probs,
# runs/train/inkling_messages.py on).
#   row_cap: prompt + completion tokens of the longest row the buffer hands the trainer. Measured on an RTX PRO 6000
#   (HF Jobs, 2026-12-07, halo_offline_stream --probe): peak = 49.2 GiB + 1.27 GiB per 1k tokens, the same for 64-
#   and 8,000-token completions; 32,000 tokens peak at 89.8 of 95.0 GiB. 30,000 leaves ~8 GiB spare there. The larger
#   cards take the context limit (32,768); their figures are that line extrapolated, not measured.
#   fit: share of model calls whose prompt + completion fit row_cap (2,139 calls of the frozen v3.1 harness, max 25.4k).
#   rows_per_hour: from 0.87 s per 1k tokens per step at a 15.6k median row on the RTX PRO 6000; others extrapolated.
# Inference side (SGLang + DSpark, flags as runs/gpus_serve.sh): episodes = concurrent pi episodes, GUESS for all four.
GPUS = {
    # 32 GB: inference only; these three values are the measured ones of runs/gpus_serve.sh (ops/audit/sglang-tuning.md)
    "rtx5090": {"gib": 31.5, "row_cap": 0, "fit": 0.0, "trainer": False, "rows_per_hour": 0, "grad_accum": 16,
                "rows_per_round": 0, "episodes": 8, "max_running": 16, "mem_fraction": 0.81},
    "h100": {"gib": 79.6, "row_cap": 6400, "fit": 0.0, "trainer": False, "rows_per_hour": 0, "grad_accum": 16,
             "rows_per_round": 0, "episodes": 28, "max_running": 48, "mem_fraction": 0.88},
    "rtx6000": {"gib": 95.6, "row_cap": 30000, "fit": 1.0, "trainer": True, "rows_per_hour": 265, "grad_accum": 16,
                "rows_per_round": 64, "episodes": 36, "max_running": 64, "mem_fraction": 0.88},
    "h200": {"gib": 140.4, "row_cap": 32768, "fit": 1.0, "trainer": True, "rows_per_hour": 370, "grad_accum": 16,
             "rows_per_round": 96, "episodes": 56, "max_running": 96, "mem_fraction": 0.90},
    "b200": {"gib": 179.0, "row_cap": 32768, "fit": 1.0, "trainer": True, "rows_per_hour": 545, "grad_accum": 16,
             "rows_per_round": 128, "episodes": 80, "max_running": 128, "mem_fraction": 0.90},
}


@dataclass
class Config:
    run_dir: str = "runs/train/run"
    trainer_gpu: str = "b200"
    inference_gpu: str = "rtx6000"
    # ---- rollouts
    model: str = "mini"               # the served model name pi asks for (runs/gpus_serve.sh, runs/modal_eval.py)
    upstream: str = "http://127.0.0.1:30000"  # inference server root (no /v1); several, comma-separated: one per GPU
    gateway_port: int = 8790
    samples: int = 4                  # G: rollouts per (task instance, condition)
    conditions: tuple = ("task",)
    live_recall: bool = True          # make browser requests searchable in the episode that produced them
    temperature: float = 1.0
    reasoning_effort: str | None = None  # None = the eval row's setting is whatever the server defaults to
    episodes: int = 0                 # concurrent episodes; 0 = the inference GPU profile's value x servers
    episode_timeout_s: float = 3600.0  # the frozen harness's cap
    request_timeout_s: float = 900.0  # one model call through the gateway
    gate_timeout_s: float = 600.0     # how long a call waits for a weight swap before it fails
    # ---- curriculum (curriculum.py)
    pool_file: str = "ops/experiments/pool86.txt"
    test_pool_file: str = "ops/experiments/pool86_test.txt"
    seed_start: int = 20000
    seed_end: int = 23999
    forbidden_seeds: tuple = (1001, 1002, 1003)
    levels: tuple = (0.25, 0.5, 0.75, 1.0)  # share of size-sorted candidates a task is drawn from, per level
    candidates: int = 4               # instances generated per task slot below the top level
    window: int = 16                  # unhinted groups in the rolling solve rate; the level can move after half
    promote_at: float = 0.5
    max_dwell: int = 16               # groups at one level after which it rises anyway, unless at the demotion mark
    demote_at: float = 0.15
    hints: bool = False
    hints_file: str = "runs/train/hints.json"
    hint_mode: str = "strip_positive"  # or "keep"
    hint_weight: float = 0.5
    max_hint_share: float = 0.25      # of a round's rows
    # ---- reward (reward.py); owner decision, see the doc
    r_turn: float = 0.0015
    r_tool_call: float = 0.0008
    r_ktok: float = 0.004
    r_tool_error: float = 0.005
    r_cap: float = 0.5
    r_fast: float = 0.3               # warm success within par turns
    r_fast_span: float = 0.0          # > 1: the bonus falls with log(turns / par) to 0 at span x par; 0 = a step at par
    r_partial: float = 0.2            # times the grader's partial credit, failures only, 0 with collateral
    min_spread: float = 0.02
    keep_all_pass: bool = False       # all-success groups carry only the efficiency signal; dropped unless set
    adv_clip: float = 3.0
    # ---- snapshot (buffer.py)
    row_unit: str = "call"            # or "segment": windows of a prefix-extending run of calls as one row each
    completion_cap: int = 8000        # tokens of a window's completion (replies + tool results between); the trainer's
                                      # max_completion_length must be above it
    row_cap: int = 0                  # tokens; 0 = the trainer GPU profile's value
    rows_per_round: int = 0           # 0 = the trainer GPU profile's value
    rows_per_episode: int = 6         # calls sampled per episode per round (weights compensate)
    max_upweight: float = 32.0        # cap on eligible/sampled per episode
    max_staleness: int = 4            # policy versions; older rows are dropped
    stale_decay: float = 1.0          # row weight *= stale_decay ** staleness (1.0 = off)
    max_group_uses: int = 2           # rounds a group may contribute rows to
    min_rows: int = 32                # a round waits for this many rows
    wait_rows_s: float = 7200.0       # ... at most this long, then the trainer exits non-zero
    # ---- serving (serving.py)
    reload: str = "sglang_disk"       # sglang_disk | restart | vllm_lora | fake
    base_release: str = ""            # release-format base checkpoint dir (fold source)
    served_dir: str = ""              # where folded checkpoints are written; default <run_dir>/served
    admin_key_env: str = "SGLANG_ADMIN_API_KEY"
    serve_cmd: str = "runs/train/serve_sglang.sh"
    reload_timeout_s: float = 600.0
    drain_timeout_s: float = 300.0
    start_timeout_s: float = 1200.0
    reload_failures_to_restart: int = 2
    # ---- trainer process
    trainer_cmd: str = "runs/train/trainer.sh"
    trainer_restarts: int = 20
    # ---- stop conditions (0 = none)
    max_rounds: int = 0
    max_minutes: float = 0.0
    seed: int = 0
    # own_server (the loop starts and restarts the server through serve_cmd), allow_unsandboxed, natural_share,
    # adapter_export_cmd (vllm_lora), sync_cmd + sync_every_s (two machines: push episodes, pull policies),
    # min_swap_interval_s (serve at most one new version per interval)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("conditions", "forbidden_seeds", "levels"):
            setattr(self, name, tuple(getattr(self, name)))
        for gpu in (self.trainer_gpu, self.inference_gpu):
            if gpu not in GPUS:
                raise ValueError(f"unknown GPU profile {gpu!r}; known: {sorted(GPUS)}")
        if self.hint_mode not in ("keep", "strip_positive"):
            raise ValueError(f"hint_mode {self.hint_mode!r}: use keep or strip_positive")
        if self.row_unit not in ("call", "segment"):
            raise ValueError(f"row_unit {self.row_unit!r}: use call or segment")
        if self.samples < 2:
            raise ValueError("samples must be >= 2: an advantage needs a group")
        bad = [s for s in self.forbidden_seeds if self.seed_start <= s <= self.seed_end]
        if bad:
            raise ValueError(f"seed range {self.seed_start}-{self.seed_end} contains forbidden seeds {bad}")

    @property
    def trainer(self) -> dict:
        return GPUS[self.trainer_gpu]

    @property
    def inference(self) -> dict:
        return GPUS[self.inference_gpu]

    @property
    def cap(self) -> int:
        return self.row_cap or self.trainer["row_cap"]

    @property
    def round_rows(self) -> int:
        return self.rows_per_round or self.trainer["rows_per_round"]

    @property
    def upstreams(self) -> list[str]:
        return [u.strip().rstrip("/") for u in self.upstream.split(",") if u.strip()]

    @property
    def n_episodes(self) -> int:
        return self.episodes or self.inference["episodes"] * len(self.upstreams)

    @property
    def run(self) -> Path:
        return Path(self.run_dir)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def load(path: str | None = None, **overrides) -> Config:
    """A YAML (or JSON) file of Config fields, then keyword overrides; unknown keys raise."""
    data = {}
    if path:
        text = Path(path).read_text()
        if str(path).endswith(".json"):
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown config keys {unknown}")
    return Config(**data)
