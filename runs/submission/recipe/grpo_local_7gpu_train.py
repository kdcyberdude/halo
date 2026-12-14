#!/usr/bin/env python3
"""Run synchronous offline GRPO with one CPU coordinator and heterogeneous GPU workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import resource
import shutil
import signal
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

# Ensure CUDA allocator uses expandable segments BEFORE torch initializes CUDA in coordinator & spawned workers!
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.multiprocessing as mp
import yaml
from datasets import load_from_disk
from grpo_local_7gpu_core import (  # noqa: E402
    DeduplicatedCPUOffloadHooks,
    FrozenLMHeadStager,
    PinnedByteArena,
    StepPlan,
    aggregate_split_telemetry,
    assign_heterogeneous_eft_2opt,
    build_group_aligned_schedule,
    chunked_assistant_logprobs_no_grad,
    chunked_official_offline_grpo_loss,
    install_autograd_mlp_chunking,
    install_frozen_residual_and_sconv_chunking,
    install_single_expert_recompute_patch,
    lr_multiplier,
    offload_frozen_embed_tokens,
    project_head_fp32,
    resolve_head_transform,
    row_signature,
    scheduled_min_log_prob,
)
from safetensors.torch import load_file, save_file
from triton_inkling_ops import install_triton_inkling_ops  # noqa: E402
from triton_nvfp4_moe import install_triton_nvfp4_grouped_moe  # noqa: E402

from halo.log import info_logger

# isort: split
from recall_agent.train.fold import adapter_factors

logger = info_logger(__name__)


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_peft_checkpoint(
    ckpt_dir: Path,
    lora_state_fp32: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any],
    trainer_state: dict[str, Any],
) -> None:
    """Atomically write a resumable PEFT checkpoint (fp32 safetensors -> bit-exact resume & fold.py compatible)."""
    tmp_dir = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    save_file(
        {k: v.detach().float().contiguous().cpu() for k, v in lora_state_fp32.items()},
        str(tmp_dir / "adapter_model.safetensors"),
    )
    (tmp_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2))
    opt_sd = optimizer_state.state_dict() if hasattr(optimizer_state, "state_dict") else optimizer_state
    sch_sd = scheduler_state.state_dict() if hasattr(scheduler_state, "state_dict") else scheduler_state
    torch.save(opt_sd, tmp_dir / "optimizer.pt")
    torch.save(sch_sd, tmp_dir / "scheduler.pt")
    (tmp_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2))
    (tmp_dir / ".ready").touch()
    old_dir = ckpt_dir.with_name(ckpt_dir.name + ".old")
    if old_dir.exists():
        shutil.rmtree(old_dir)
    if ckpt_dir.exists():
        ckpt_dir.replace(old_dir)
    tmp_dir.replace(ckpt_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)


def _clone_state_for_async(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_state_for_async(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_for_async(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_for_async(v) for v in obj)
    return obj


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    ckpts: list[tuple[int, int, Path]] = []
    for d in output_dir.glob("checkpoint-*"):
        if d.name.endswith((".tmp", ".old")):
            continue
        if (
            d.is_dir()
            and (d / ".ready").is_file()
            and (d / "adapter_model.safetensors").is_file()
            and (d / "trainer_state.json").is_file()
        ):
            try:
                st = json.loads((d / "trainer_state.json").read_text())
                step = int(st["global_step"])
                # Prefer permanent numbered checkpoint-N over rolling checkpoint-latest on equal step
                is_numbered = 1 if d.name.split("checkpoint-", 1)[1].isdigit() else 0
                ckpts.append((step, is_numbered, d))
            except Exception:
                pass
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: (x[0], x[1]))
    return ckpts[-1][2]


def verify_worker_head_transform(model, head_transform, device: torch.device) -> float:
    """Verify Halo HeadTransform matches full `model.forward()` logits on a 16-token probe."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    probe_ids = torch.arange(1, 17, dtype=torch.long, device=device).unsqueeze(0)
    probe_mask = torch.ones_like(probe_ids)
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        full_out = base(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False)
        bb_out = base.model(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False)
        proj_logits = project_head_fp32(base.lm_head, bb_out.last_hidden_state[0], head_transform)
        full_logits = full_out.logits[0].float()
        if head_transform.vocab_size is not None and full_logits.shape[-1] > head_transform.vocab_size:
            full_logits = full_logits[..., : head_transform.vocab_size]
        max_diff = float((proj_logits - full_logits).abs().max().item())
    if was_training:
        model.train()
    if max_diff > 5e-2:
        raise RuntimeError(
            f"HeadTransform mismatch! max_abs_diff={max_diff:.5f} (head_transform={head_transform}). "
            "Refusing to train on mismatched logits!"
        )
    return max_diff


def claim_next_row(
    is_small_vram: bool,
    large_rows: list[int],
    small_rows: list[int],
    cursor_lock,
    large_cursor,
    small_cursor,
    *,
    allow_large_steal_small: bool = True,
) -> int | None:
    """Race-free atomic row claiming across heterogeneous GPUs.

    - Large-VRAM GPUs (5090s) drain `large_rows` first (LPT order), then help drain `small_rows`
      (unless `allow_large_steal_small=False`, used in `--preflight-vram` so every 4090 gets its probe row).
    - Small-VRAM GPUs (4090s) only ever claim from `small_rows` (<= `max_4090_tokens`).
    """
    with cursor_lock:
        if not is_small_vram:
            if large_cursor.value < len(large_rows):
                idx = large_cursor.value
                large_cursor.value = idx + 1
                return int(large_rows[idx])
            if not allow_large_steal_small:
                return None
        if small_cursor.value < len(small_rows):
            idx = small_cursor.value
            small_cursor.value = idx + 1
            return int(small_rows[idx])
        return None


def _load_worker_model(cfg: dict[str, Any], phys_gpu: int):
    """Load frozen NVFP4/MXFP8 Inkling-2-Mini + PEFT fp32 LoRA + official Halo patches on 1 local GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Load CUDA-specific modules only in the worker, after it selects its physical device.
    import halo.kernels.lowp.dequant_triton as dequant_triton_mod  # noqa: PLC0415
    import halo.kernels.lowp.frozen_bank as frozen_bank_mod  # noqa: PLC0415
    import halo.models.attention.inkling2_relative_flex as flex_mod  # noqa: PLC0415

    # Inkling-2-Mini `down_proj` has K=1152 (9*128, not divisible by 256). Setting BLOCK_K=128 (divides
    # both NVFP4 block=16 and MXFP8 block=32) enables Halo's own fused Triton kernel for BOTH gate_up_proj
    # (K=2304) and down_proj (K=1152) -> bit-exact max_diff=0.0 and 110x-136x faster dequant!
    dequant_triton_mod.FUSED_DEQUANT_BLOCK = 128
    frozen_bank_mod.FUSED_DEQUANT_BLOCK = 128
    from halo.distributed.expert_parallel.config import EPConfig  # noqa: PLC0415
    from halo.model_loading.parallel.ep import load_ep_model_lazy  # noqa: PLC0415
    from halo.models.attention.inkling2_relative_flex import (  # noqa: PLC0415
        INKLING2_RELATIVE_FLEX,
        register_inkling2_relative_flex,
    )
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    # isort: split
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoConfig  # noqa: PLC0415
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: PLC0415
        Inkling2LoopForConditionalGeneration,
    )
    from trl.trainer.utils import disable_dropout_in_model  # noqa: PLC0415
    # isort: split
    import inkling_messages  # noqa: PLC0415

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    vram_gb = props.total_memory / (1024**3)
    is_small_vram = vram_gb < 28.0  # RTX 4090 = 24 GB; RTX 5090 = 32 GB
    cc = torch.cuda.get_device_capability(device)

    # sm_89 (RTX 4090, 100 KiB SMEM): set forward tile sizes AND num_stages=1 for backward SMEM safety!
    if cc < (9, 0):
        flex_mod._KERNEL_OPTIONS.update({"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1})

    register_inkling2_relative_flex()
    apply_inkling2_patches()

    model_dir = Path(cfg["model_name_or_path"])
    mcfg = AutoConfig.from_pretrained(model_dir)
    mcfg._attn_implementation = INKLING2_RELATIVE_FLEX
    if hasattr(mcfg, "text_config"):
        mcfg.text_config._attn_implementation = INKLING2_RELATIVE_FLEX

    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        fp32_router=False,
        fp32_experts=False,
        expert_tp_size=1,
        use_grouped_gemm=True,
        experts_fsdp_managed=False,
    )
    base_model = load_ep_model_lazy(
        model_dir,
        ep_cfg,
        mcfg,
        dtype=torch.bfloat16,
        model_class=Inkling2LoopForConditionalGeneration,
        frozen_quantized_experts=True,
    )
    if hasattr(base_model, "model") and hasattr(base_model.model, "vision_tower"):
        base_model.model.vision_tower.to("cpu")

    torch.manual_seed(int(cfg.get("seed", 42)))
    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        target_modules=str(cfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Coordinator owns fp32 master weights + fp32 AdamW (zero ULP truncation across steps).
    # Workers keep LoRA weights in bfloat16 (matching Halo/AMP bf16 mixed precision) so PEFT's
    # `_cast_input_dtype` never allocates ~5 GiB of redundant fp32 activation copies per layer!
    for _, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
    if cfg.get("disable_dropout", True):
        disable_dropout_in_model(model)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    # Install fused Triton BlockAttnRes, MessageAttnRes, MessageGate, RMSNorm, ScaledL2Clip & ShortConv4
    use_triton_ops = bool(cfg.get("use_triton_inkling_ops", True))
    triton_ops_patched = list(install_triton_inkling_ops(model)) if use_triton_ops else [0, 0, 0, 0, 0]
    res_chunk = int(cfg.get("res_chunk_tokens", 6144))
    n_res_chk, n_sconv_chk = install_frozen_residual_and_sconv_chunking(
        model, chunk_tokens=res_chunk, compile_kernels=False, skip_res_and_gate=use_triton_ops
    )
    inkling_messages.install(model)

    # Install fused Triton NVFP4 grouped-GEMM megakernel on ALL GPUs (both sm_89 4090 & sm_120 5090!)
    triton_moe_patched = 0
    single_expert_patched = 0
    if bool(cfg.get("use_triton_nvfp4_moe", True)):
        triton_moe_patched = install_triton_nvfp4_grouped_moe(model)
    elif cc < (9, 0):
        single_expert_patched = install_single_expert_recompute_patch(model)

    mlp_chunk = int(cfg["mlp_chunk_4090"] if is_small_vram else cfg["mlp_chunk_5090"])
    offload_layers_cfg = cfg.get("offload_layers_4090") if is_small_vram else cfg.get("offload_layers_5090")
    raw_offload = cfg.get("offload_tail_from_layer_4090") if is_small_vram else cfg.get("offload_tail_from_layer_5090")
    offload_from = int(raw_offload) if raw_offload is not None else None
    no_recomp_max = int(
        cfg.get("mlp_no_recompute_max_tokens_4090", 0)
        if is_small_vram
        else cfg.get("mlp_no_recompute_max_tokens_5090", 0)
    )
    use_zero_d2h = bool(cfg.get("use_zero_d2h_staging", True))
    shared_moe_dir = None
    if use_zero_d2h and Path("/dev/shm").is_dir():
        m_hash = hashlib.sha1(str(model_dir.resolve()).encode()).hexdigest()[:12]
        shared_moe_dir = Path(f"/dev/shm/grpo_frozen_moe_{m_hash}")
    install_autograd_mlp_chunking(
        model,
        chunk_tokens=mlp_chunk,
        offload_tail_from_layer=offload_from,
        offload_layers=offload_layers_cfg,
        no_recompute_max_tokens=no_recomp_max,
        use_zero_d2h_staging=use_zero_d2h,
        shared_moe_dir=shared_moe_dir,
    )
    # On small-VRAM GPUs (RTX 4090 24GB), offload frozen embed_tokens (~883 MiB) to CPU so 4090s
    # handle 100% of rows up to 58K-64K tokens with ZERO idle steps!
    embed_offloaded = False
    if is_small_vram and bool(cfg.get("offload_embed_head_4090", True)):
        embed_offloaded = offload_frozen_embed_tokens(model)
    torch.cuda.empty_cache()

    head_transform = resolve_head_transform(model)
    max_head_diff = verify_worker_head_transform(model, head_transform, device)
    return model, head_transform, device, {
        "phys_gpu": phys_gpu,
        "name": props.name,
        "cc": list(cc),
        "vram_gb": round(vram_gb, 2),
        "is_small_vram": is_small_vram,
        "embed_offloaded": embed_offloaded,
        "mlp_chunk": mlp_chunk,
        "offload_layers": list(offload_layers_cfg) if offload_layers_cfg is not None else offload_from,
        "no_recompute_max_tokens": no_recomp_max,
        "triton_moe_patched": triton_moe_patched,
        "triton_ops_patched": triton_ops_patched,
        "single_expert_patched": single_expert_patched,
        "res_sconv_patched": [n_res_chk, n_sconv_chk],
        "head_transform": str(head_transform),
        "head_verify_diff": max_head_diff,
    }


def _peft_key_from_param_name(param_name: str) -> str:
    """Convert live PEFT parameter name (`...lora_A.default.weight`) -> safetensors key (`...lora_A.weight`)."""
    return param_name.replace(".default.", ".")


def _run_worker_protocol(
    worker_id: int,
    phys_gpu: int,
    cfg: dict[str, Any],
    shm_dir_str: str,
    cmd_q: mp.Queue,
    result_q: mp.Queue,
    cursor_lock,
    large_cursor,
    small_cursor,
    model_loader: Callable[[dict[str, Any], int], tuple[Any, Any, torch.device, dict[str, Any]]],
    dataset_loader: Callable[[dict[str, Any]], tuple[Any, dict[str, Any]]],
) -> None:
    """Generic persistent worker loop shared by both production GPU workers and CPU integration tests."""
    try:
        shm_dir = Path(shm_dir_str)
        model, head_transform, device, info = model_loader(cfg, phys_gpu)
        ds, grpo_meta = dataset_loader(cfg)
        meta_by_idx = {int(v["row_idx"]): v for v in grpo_meta.values()}

        trainable_params: list[tuple[str, torch.nn.Parameter]] = [
            (n, p) for n, p in model.named_parameters() if p.requires_grad
        ]
        if not trainable_params:
            raise RuntimeError("No trainable parameters found on worker model!")

        init_payload = None
        if worker_id == 0:
            if hasattr(model, "peft_config") and "default" in model.peft_config:
                tmp_cfg_dir = shm_dir / "init_peft_meta"
                tmp_cfg_dir.mkdir(parents=True, exist_ok=True)
                model.peft_config["default"].save_pretrained(str(tmp_cfg_dir))
                adapter_cfg = json.loads((tmp_cfg_dir / "adapter_config.json").read_text())
            else:
                adapter_cfg = {
                    "peft_type": "LORA",
                    "r": int(cfg["lora_r"]),
                    "lora_alpha": int(cfg["lora_alpha"]),
                    "lora_dropout": float(cfg.get("lora_dropout", 0.0)),
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                }
            init_weights_path = shm_dir / "init_lora_fp32.pt"
            atomic_torch_save({n: p.detach().float().cpu() for n, p in trainable_params}, init_weights_path)
            init_payload = {
                "adapter_config": adapter_cfg,
                "param_names": [n for n, _ in trainable_params],
                "init_weights_path": str(init_weights_path),
            }

        result_q.put({"event": "ready", "worker_id": worker_id, "info": info, "init_payload": init_payload})

        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        is_small_vram = bool(info["is_small_vram"])
        use_cuda = device.type == "cuda"
        pin_mem = bool(cfg.get("save_on_cpu_pin_memory", False)) and use_cuda
        use_cpu_offload = bool(cfg.get("use_save_on_cpu", True)) and use_cuda
        use_pinned_arena = bool(cfg.get("use_pinned_activation_arena", True)) and use_cuda
        act_arena = (
            PinnedByteArena(slab_bytes=1536 * 1024 * 1024, max_pinned_bytes=6 * 1024 * 1024 * 1024)
            if (use_cpu_offload and use_pinned_arena)
            else None
        )
        act_copy_stream = torch.cuda.Stream(device=device) if (use_cpu_offload and use_pinned_arena) else None
        lm_head_stager = (
            FrozenLMHeadStager(base.lm_head, device)
            if (use_cuda and is_small_vram and bool(cfg.get("offload_embed_head_4090", True)) and hasattr(base, "lm_head"))
            else None
        )
        gpu_keep_gb = float(
            cfg.get("gpu_keep_act_gb_4090", 1.5) if is_small_vram else cfg.get("gpu_keep_act_gb_5090", 3.0)
        )
        gpu_keep_bytes = int(gpu_keep_gb * (1024**3)) if use_cuda else 0
        pg_mode = str(cfg.get("policy_gradient_formulation", "prob_weighted"))
        kl_beta = float(cfg.get("kl_beta", 0.0))
        head_chunk = int(cfg.get("head_chunk_size", 1024))

        while True:
            cmd = cmd_q.get()
            if cmd["op"] == "stop":
                break
            if cmd["op"] != "step":
                raise ValueError(f"Unknown worker command: {cmd}")

            step_idx = int(cmd["step_idx"])
            step_normalizer = float(cmd["step_normalizer"])
            min_log_prob = cmd["min_log_prob"]
            weights_path = Path(cmd["weights_path"])
            large_rows: list[int] = cmd["large_rows"]
            small_rows: list[int] = cmd["small_rows"]
            assigned_rows: list[int] | None = cmd.get("assigned_rows")
            allow_steal = bool(cmd.get("allow_large_steal_small", True))
            max_rows_per_worker = cmd.get("max_rows_per_worker")

            # 1. Load updated master fp32 LoRA weights
            w_state = torch.load(weights_path, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for n, p in trainable_params:
                    p.copy_(w_state[n].to(device=device, dtype=p.dtype))
            del w_state

            # 2. Zero local fp32 gradient accumulators
            grad_accum = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in trainable_params}
            row_stats: list[dict[str, Any]] = []
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t_work0 = time.monotonic()

            # 3. Process pre-balanced EFT-LPT+2opt rows (or dynamically claim via atomic cursors)
            assigned_pos = 0
            while True:
                if max_rows_per_worker is not None and len(row_stats) >= int(max_rows_per_worker):
                    break
                if assigned_rows is not None:
                    if assigned_pos >= len(assigned_rows):
                        break
                    row_idx = int(assigned_rows[assigned_pos])
                    assigned_pos += 1
                else:
                    row_idx = claim_next_row(
                        is_small_vram,
                        large_rows,
                        small_rows,
                        cursor_lock,
                        large_cursor,
                        small_cursor,
                        allow_large_steal_small=allow_steal,
                    )
                    if row_idx is None:
                        break

                row = ds[int(row_idx)]
                ids_list = list(row["input_ids"])
                lbl_list = list(row["labels"])
                meta = meta_by_idx[int(row_idx)]
                rk = row_signature(ids_list, lbl_list)
                if rk not in grpo_meta or int(grpo_meta[rk]["row_idx"]) != int(row_idx):
                    raise RuntimeError(f"Row signature mismatch at idx={row_idx}!")

                input_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
                labels = torch.tensor([lbl_list], dtype=torch.long, device=device)
                attn_mask = torch.ones_like(input_ids)

                # Optional live same-GPU reference scoring (ReferenceMode.ADAPTERS_OFF — zero cross-GPU mismatch!)
                ref_lp = None
                if kl_beta != 0.0:
                    model.eval()
                    with model.disable_adapter(), torch.no_grad(), torch.amp.autocast(
                        device.type, dtype=torch.bfloat16, enabled=use_cuda
                    ):
                        out_ref = base.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                        if lm_head_stager is not None:
                            lm_head_stager.stage_in()
                        try:
                            ref_lp = chunked_assistant_logprobs_no_grad(
                                out_ref.last_hidden_state, labels, base.lm_head, head_transform, head_chunk
                            )
                        finally:
                            if lm_head_stager is not None:
                                lm_head_stager.stage_out()
                        del out_ref

                # Policy forward under DeduplicatedCPUOffloadHooks (ONLY forward — NEVER wrap loss.backward()!)
                model.train()
                model.zero_grad(set_to_none=True)
                offload_ctx = (
                    DeduplicatedCPUOffloadHooks(
                        pin_memory=pin_mem,
                        arena=act_arena,
                        copy_stream=act_copy_stream,
                        gpu_keep_budget_bytes=gpu_keep_bytes,
                    )
                    if use_cpu_offload
                    else nullcontext()
                )
                try:
                    with offload_ctx, torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                        out_pol = base.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                        if lm_head_stager is not None:
                            lm_head_stager.stage_in()
                            if out_pol.last_hidden_state.requires_grad:
                                out_pol.last_hidden_state.register_hook(lambda _g, st=lm_head_stager: st.stage_out())
                        loss, stats = chunked_official_offline_grpo_loss(
                            out_pol.last_hidden_state,
                            labels,
                            base.lm_head,
                            head_transform,
                            advantage=float(meta["advantage"]),
                            per_token_weight=float(meta["per_token_weight"]),
                            step_normalizer=step_normalizer,
                            policy_gradient_formulation=pg_mode,
                            min_log_prob=min_log_prob,
                            kl_beta=kl_beta,
                            ref_log_pi=ref_lp,
                            chunk_size=head_chunk,
                        )
                    # Backward runs OUTSIDE offload_ctx so layer recompute, chunked MoE, & chunked head stay on GPU!
                    del offload_ctx
                    loss.backward()
                finally:
                    if lm_head_stager is not None:
                        lm_head_stager.stage_out()
                if act_arena is not None:
                    if act_copy_stream is not None:
                        act_copy_stream.synchronize()
                    act_arena.reset()

                for n, p in trainable_params:
                    if p.grad is not None:
                        grad_accum[n].add_(p.grad.detach().float().cpu())
                model.zero_grad(set_to_none=True)
                del out_pol, loss, ref_lp, input_ids, labels, attn_mask

                stats["row_idx"] = int(row_idx)
                stats["total_tokens"] = len(ids_list)
                stats["worker_id"] = int(worker_id)
                row_stats.append(stats)

            grad_path = shm_dir / f"grad_s{step_idx}_w{worker_id}.pt"
            atomic_torch_save(grad_accum, grad_path)
            peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if use_cuda else 0.0
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
            result_q.put({
                "event": "step_done",
                "worker_id": worker_id,
                "step_idx": step_idx,
                "grad_path": str(grad_path),
                "row_stats": row_stats,
                "peak_gb": round(peak_gb, 2),
                "rss_gb": round(rss_gb, 2),
                "work_s": round(time.monotonic() - t_work0, 1),
            })
    except Exception as exc:
        result_q.put({
            "event": "error",
            "worker_id": worker_id,
            "phys_gpu": phys_gpu,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })


def _load_disk_dataset(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    ds_dir = Path(cfg["dataset_dir"])
    ds = load_from_disk(str(ds_dir / "halo-dataset"))["train"]
    grpo_meta = json.loads((ds_dir / "grpo_meta.json").read_text())
    return ds, grpo_meta


def _gpu_worker_main(
    worker_id: int,
    phys_gpu: int,
    cfg: dict[str, Any],
    shm_dir_str: str,
    cmd_q: mp.Queue,
    result_q: mp.Queue,
    cursor_lock,
    large_cursor,
    small_cursor,
) -> None:
    _run_worker_protocol(
        worker_id=worker_id,
        phys_gpu=phys_gpu,
        cfg=cfg,
        shm_dir_str=shm_dir_str,
        cmd_q=cmd_q,
        result_q=result_q,
        cursor_lock=cursor_lock,
        large_cursor=large_cursor,
        small_cursor=small_cursor,
        model_loader=_load_worker_model,
        dataset_loader=_load_disk_dataset,
    )


def _recv_worker_msg(result_q: mp.Queue, workers: list[mp.Process], poll_s: float = 5.0) -> dict[str, Any]:
    """Wait for the next worker message while detecting silent OS-level crashes (e.g. OOM SIGKILL)."""
    while True:
        try:
            return result_q.get(timeout=poll_s)
        except queue.Empty:
            for w in workers:
                if not w.is_alive() and w.exitcode not in (0, None):
                    raise RuntimeError(
                        f"Worker process {w.name} died unexpectedly with exitcode={w.exitcode} "
                        "(check dmesg / OOM killer)!"
                    ) from None


def run_dry_run_cpu(cfg: dict[str, Any], groups: list[dict[str, Any]], plans: list[StepPlan], prov: list[dict[str, Any]]) -> None:
    max_4090 = int(cfg.get("max_4090_tokens", 36000))
    total_steps = len(plans)
    logger.info(f"=== DRY-RUN CPU VALIDATION ({cfg['dataset_dir']}) ===")
    logger.info(f"  Groups: {len(groups)} | Rows: {len(prov)} | Epochs: {cfg['num_train_epochs']} | Total Steps: {total_steps}")
    logger.info(f"  LR: {cfg['learning_rate']} ({cfg['lr_scheduler_type']}, warmup={cfg['warmup_steps']}, beta2={cfg.get('adam_beta2', 0.999)})")
    logger.info(f"  PG: {cfg['policy_gradient_formulation']} | kl_beta={cfg['kl_beta']} | min_log_prob: {cfg.get('initial_min_log_prob')} -> {cfg.get('min_log_prob')}")
    for s in plans:
        w_sum = sum(prov[r]["row_weight"] for r in s.row_indices)
        adv_bal = sum(prov[r]["row_weight"] * prov[r]["advantage"] for r in s.row_indices)
        assert abs(w_sum - s.step_normalizer) < 1e-6, f"Step {s.step_idx} weight sum {w_sum} != {s.step_normalizer}"
        assert abs(adv_bal) < 1e-5, f"Step {s.step_idx} advantage balance {adv_bal} != 0"
    n_large = sum(1 for p in prov if p["total_tokens"] > max_4090)
    n_small = len(prov) - n_large
    epoch_end_steps = [s.step_idx + 1 for s in plans if s.is_epoch_end]
    logger.info(f"  Routing @ max_4090_tokens={max_4090}: large(>cut)={n_large} rows, small(<=cut)={n_small} rows")
    logger.info(f"  Epoch-end checkpoint steps: {epoch_end_steps}")
    logger.info("  Sample steps 0..2 & final:")
    for s in list(plans[:3]) + ([plans[-1]] if len(plans) > 3 else []):
        mlp_floor = scheduled_min_log_prob(s.step_idx, total_steps, cfg.get("initial_min_log_prob"), cfg.get("min_log_prob"))
        lr_s = float(cfg["learning_rate"]) * lr_multiplier(s.step_idx, total_steps, int(cfg["warmup_steps"]), str(cfg["lr_scheduler_type"]))
        logger.info(f"    step {s.step_idx:2d}: groups={len(s.group_indices)} rows={len(s.row_indices):2d} tasks={s.tasks} lr={lr_s:.2e} min_lp={mlp_floor:.3f} ep_end={s.is_epoch_end}")
    logger.info("DRY_RUN_CPU_PASS: 100% of step-level weight & zero-advantage invariants verified!")


def run_preflight_vram(cfg: dict[str, Any], prov: list[dict[str, Any]], gpus: list[int]) -> None:
    """Worst-case VRAM / RSS / wall-time pre-flight check adapting cleanly to 5090-only, 4090-only, or mixed GPUs."""
    max_4090 = int(cfg.get("max_4090_tokens", 36000))
    longest_5090 = max(prov, key=lambda p: p["total_tokens"])
    longest_4090 = max((p for p in prov if p["total_tokens"] <= max_4090), key=lambda p: p["total_tokens"])
    logger.info(
        f"PREFLIGHT_VRAM: gpus={gpus} | max_5090_candidate=row {longest_5090['row_idx']} ({longest_5090['total_tokens']} tok) "
        f"| max_4090_candidate=row {longest_4090['row_idx']} ({longest_4090['total_tokens']} tok)",
    )
    pf_cfg = dict(cfg, output_dir=str(Path(cfg["output_dir"]).with_name("grpo-preflight-vram")))
    res = run_coordinator(
        pf_cfg,
        plans=[],
        prov=prov,
        gpus=gpus,
        resume=False,
        canary_2task=False,
        disable_checkpoints=True,
        preflight_candidates=(int(longest_5090["row_idx"]), int(longest_4090["row_idx"])),
    )
    logger.info("\n=== PREFLIGHT_VRAM PER-GPU REPORT ===")
    for wid, wt in sorted(res["worker_telemetry"][0].items()):
        logger.info(
            f"  worker={wid} gpu={wt['phys_gpu']} ({wt['name']}): rows={wt['n_rows']} "
            f"max_row_tok={wt['max_row_tokens']} peak_vram={wt['peak_gb']:.2f}GiB "
            f"rss={wt['rss_gb']:.2f}GiB work_s={wt['work_s']:.1f}s",
        )
    logger.info("PREFLIGHT_VRAM_PASS!")


def run_coordinator(
    cfg: dict[str, Any],
    plans: list[StepPlan],
    prov: list[dict[str, Any]],
    gpus: list[int],
    *,
    resume: bool = False,
    init_adapter: Path | None = None,
    init_optimizer: Path | None = None,
    canary_2task: bool = False,
    disable_checkpoints: bool = False,
    preflight_candidates: tuple[int, int] | None = None,
    stop_after_step: int | None = None,
    worker_target: Callable = _gpu_worker_main,
    isolate_cuda_env: bool = True,
    install_signals: bool = True,
) -> dict[str, Any]:
    """Run the production CPU Coordinator + N spawned workers, returning summary records & per-GPU telemetry."""
    out_dir = Path(cfg["output_dir"])
    if canary_2task and out_dir.exists():
        assert "canary" in out_dir.name.lower(), f"Refusing to wipe non-canary output_dir: {out_dir}"
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_requested = [False]
    save_requested = [False]

    if install_signals:
        def _on_term(signum, frame):
            stop_requested[0] = True
            logger.info(f"Signal {signum} received: will save resumable checkpoint after current step and exit cleanly.")

        def _on_usr1(signum, frame):
            save_requested[0] = True
            logger.info(f"Signal {signum} received: will save resumable checkpoint after current step and continue.")

        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGUSR1, _on_usr1)

    shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    shm_dir = Path(tempfile.mkdtemp(prefix="grpo_7gpu_", dir=str(shm_base)))
    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in gpus]
    result_q = ctx.Queue()
    cursor_lock = ctx.Lock()
    large_cursor = ctx.Value("i", 0)
    small_cursor = ctx.Value("i", 0)

    workers: list[mp.Process] = []
    saved_env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "PYTORCH_CUDA_ALLOC_CONF")}
    try:
        for wid, phys_gpu in enumerate(gpus):
            if isolate_cuda_env:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
                os.environ["LOCAL_RANK"] = "0"
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            w = ctx.Process(
                target=worker_target,
                args=(wid, phys_gpu, cfg, str(shm_dir), cmd_qs[wid], result_q, cursor_lock, large_cursor, small_cursor),
                name=f"grpo-gpu{phys_gpu}",
            )
            w.start()
            workers.append(w)
    finally:
        if isolate_cuda_env:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    records: list[dict[str, Any]] = []
    row_worker_assignments: list[list[tuple[int, int]]] = []
    worker_telemetry_history: list[dict[int, dict[str, Any]]] = []
    try:
        worker_infos: dict[int, dict[str, Any]] = {}
        init_payload = None
        for _ in gpus:
            msg = _recv_worker_msg(result_q, workers)
            if msg["event"] == "error":
                raise RuntimeError(f"Worker {msg['worker_id']} (GPU {msg['phys_gpu']}) failed:\n{msg['traceback']}")
            assert msg["event"] == "ready"
            worker_infos[msg["worker_id"]] = msg["info"]
            if msg["init_payload"] is not None:
                init_payload = msg["init_payload"]
            logger.info(f"Worker {msg['worker_id']} READY: {msg['info']}")

        assert init_payload is not None
        adapter_config = init_payload["adapter_config"]
        param_names: list[str] = init_payload["param_names"]
        init_state = torch.load(init_payload["init_weights_path"], map_location="cpu", weights_only=True)

        max_4090 = int(cfg.get("max_4090_tokens", 36000))
        has_large_gpu = any(not info["is_small_vram"] for info in worker_infos.values())

        if preflight_candidates is not None:
            long_5090_idx, long_4090_idx = preflight_candidates
            n_large = sum(1 for info in worker_infos.values() if not info["is_small_vram"])
            n_small = sum(1 for info in worker_infos.values() if info["is_small_vram"])
            probe_rows = [int(long_5090_idx)] * n_large + [int(long_4090_idx)] * n_small
            plans = [
                StepPlan(
                    step_idx=0,
                    epoch=0,
                    is_epoch_end=True,
                    group_indices=(0,),
                    tasks=("preflight_vram",),
                    row_indices=tuple(probe_rows),
                    step_normalizer=1.0,
                )
            ]

        total_steps = len(plans)
        assert total_steps > 0, "Schedule must contain at least 1 step!"
        max_sched_tok = max(prov[r]["total_tokens"] for s in plans for r in s.row_indices)
        if max_sched_tok > max_4090 and not has_large_gpu:
            raise RuntimeError(
                f"Scheduled max row length {max_sched_tok} > max_4090_tokens={max_4090}, "
                f"but NO >=28 GB GPU is in --gpus={gpus}! Include at least one RTX 5090."
            )

        master_params = [torch.nn.Parameter(init_state[n].clone().float()) for n in param_names]
        optimizer = torch.optim.AdamW(
            master_params,
            lr=float(cfg["learning_rate"]),
            betas=(float(cfg.get("adam_beta1", 0.9)), float(cfg.get("adam_beta2", 0.999))),
            eps=float(cfg.get("adam_eps", 1e-8)),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: lr_multiplier(
                s, total_steps, int(cfg.get("warmup_steps", 4)), str(cfg.get("lr_scheduler_type", "cosine"))
            ),
        )

        schedule_sig = {
            "total_steps": total_steps,
            "groups_per_step": int(cfg["groups_per_step"]),
            "num_train_epochs": int(cfg["num_train_epochs"]),
            "seed": int(cfg.get("seed", 42)),
            "dataset_dir": str(cfg["dataset_dir"]),
        }

        start_step = 0
        if resume:
            latest = find_latest_checkpoint(out_dir)
            if latest is not None:
                st_meta = json.loads((latest / "trainer_state.json").read_text())
                saved_sig = st_meta.get("schedule_sig")
                if saved_sig is not None and saved_sig != schedule_sig:
                    raise RuntimeError(
                        f"Refusing to resume from {latest}: schedule mismatch! saved={saved_sig} vs current={schedule_sig}"
                    )
                start_step = int(st_meta["global_step"])
                sf = load_file(str(latest / "adapter_model.safetensors"))
                with torch.no_grad():
                    for n, p in zip(param_names, master_params, strict=False):
                        p.copy_(sf[_peft_key_from_param_name(n)].float())
                optimizer.load_state_dict(torch.load(latest / "optimizer.pt", map_location="cpu", weights_only=False))
                scheduler.load_state_dict(torch.load(latest / "scheduler.pt", map_location="cpu", weights_only=False))
                logger.info(f"RESUMED cleanly from {latest} at global_step={start_step}/{total_steps}")
        elif init_adapter is not None:
            init_sf = init_adapter / "adapter_model.safetensors" if init_adapter.is_dir() else init_adapter
            sf = load_file(str(init_sf))
            with torch.no_grad():
                for n, p in zip(param_names, master_params, strict=False):
                    p.copy_(sf[_peft_key_from_param_name(n)].float())
            opt_loaded = False
            if init_optimizer is not None and init_optimizer.is_file():
                try:
                    opt_sd = torch.load(init_optimizer, map_location="cpu", weights_only=False)
                    optimizer.load_state_dict(opt_sd)
                    for pg in optimizer.param_groups:
                        pg["lr"] = float(cfg["learning_rate"])
                        pg["initial_lr"] = float(cfg["learning_rate"])
                    opt_loaded = True
                except Exception as e:
                    logger.warning(f"Could not load init_optimizer {init_optimizer}: {e}; using fresh AdamW.")
            logger.info(
                f"INITIALIZED LoRA weights from {init_sf} "
                f"({'warm AdamW from ' + str(init_optimizer) if opt_loaded else 'fresh optimizer'} + schedule)",
            )

        metrics_log = out_dir / "train_metrics.jsonl"
        launch_log = out_dir / "launch_local_grpo.log"
        with launch_log.open("a") as f:
            f.write(
                f"GRPO_LOCAL_START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                f"gpus={gpus} steps={start_step}..{total_steps}\n"
            )

        first_margin = None
        last_margin = None
        first_pos_lp = None
        last_pos_lp = None
        last_saved_step = None
        async_ckpt_thread: threading.Thread | None = None
        async_ckpt_err: list[BaseException] = []

        def _join_async_ckpt() -> None:
            nonlocal async_ckpt_thread
            if async_ckpt_thread is not None:
                async_ckpt_thread.join()
                async_ckpt_thread = None
                if async_ckpt_err:
                    err = async_ckpt_err.pop(0)
                    raise RuntimeError(f"Async checkpoint save failed: {err}") from err

        use_eft_2opt = bool(cfg.get("use_eft_2opt_scheduler", True)) and (preflight_candidates is None) and (len(gpus) > 1)
        worker_is_small = [bool(worker_infos[w]["is_small_vram"]) for w in range(len(gpus))]
        worker_speed_scales = [1.0] * len(gpus)
        no_recomp_5090 = int(cfg.get("mlp_no_recompute_max_tokens_5090", 48000))
        no_recomp_4090 = int(cfg.get("mlp_no_recompute_max_tokens_4090", 42000))

        for step_idx in range(start_step, total_steps):
            plan = plans[step_idx]
            t_step0 = time.monotonic()
            cur_min_lp = scheduled_min_log_prob(
                step_idx, total_steps, cfg.get("initial_min_log_prob"), cfg.get("min_log_prob")
            )
            cur_lr = float(optimizer.param_groups[0]["lr"])

            weights_path = shm_dir / f"weights_s{step_idx}.pt"
            atomic_torch_save({n: p.detach().float() for n, p in zip(param_names, master_params, strict=False)}, weights_path)

            large_rows = sorted(
                [int(r) for r in plan.row_indices if prov[r]["total_tokens"] > max_4090],
                key=lambda r: -prov[r]["total_tokens"],
            )
            small_rows = sorted(
                [int(r) for r in plan.row_indices if prov[r]["total_tokens"] <= max_4090],
                key=lambda r: -prov[r]["total_tokens"],
            )
            with cursor_lock:
                large_cursor.value = 0
                small_cursor.value = 0

            eft_bins: list[list[int]] | None = None
            eft_preds: list[float] | None = None
            if use_eft_2opt:
                row_toks = {int(r): int(prov[r]["total_tokens"]) for r in plan.row_indices}
                eft_bins, eft_preds = assign_heterogeneous_eft_2opt(
                    plan.row_indices,
                    row_toks,
                    worker_is_small,
                    max_small_vram_tokens=max_4090,
                    no_recomp_5090=no_recomp_5090,
                    no_recomp_4090=no_recomp_4090,
                    worker_speed_scales=worker_speed_scales,
                )

            for wid in range(len(gpus)):
                step_cmd = {
                    "op": "step",
                    "step_idx": step_idx,
                    "step_normalizer": plan.step_normalizer,
                    "min_log_prob": cur_min_lp,
                    "weights_path": str(weights_path),
                    "large_rows": large_rows,
                    "small_rows": small_rows,
                    "assigned_rows": eft_bins[wid] if eft_bins is not None else None,
                    "allow_large_steal_small": (preflight_candidates is None),
                    "max_rows_per_worker": 1 if preflight_candidates is not None else None,
                }
                cmd_qs[wid].put(step_cmd)

            summed_grads = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in zip(param_names, master_params, strict=False)}
            all_row_stats: list[dict[str, Any]] = []
            step_worker_tel: dict[int, dict[str, Any]] = {}
            for _ in gpus:
                msg = _recv_worker_msg(result_q, workers)
                if msg["event"] == "error":
                    raise RuntimeError(f"Worker {msg['worker_id']} (GPU {msg['phys_gpu']}) failed:\n{msg['traceback']}")
                assert msg["event"] == "step_done" and msg["step_idx"] == step_idx
                g_path = Path(msg["grad_path"])
                g_dict = torch.load(g_path, map_location="cpu", weights_only=True)
                for n in param_names:
                    summed_grads[n].add_(g_dict[n])
                g_path.unlink(missing_ok=True)
                w_rows = msg["row_stats"]
                all_row_stats.extend(w_rows)
                wid_m = int(msg["worker_id"])
                step_worker_tel[wid_m] = {
                    "phys_gpu": worker_infos[wid_m]["phys_gpu"],
                    "name": worker_infos[wid_m]["name"],
                    "is_small_vram": worker_infos[wid_m]["is_small_vram"],
                    "n_rows": len(w_rows),
                    "max_row_tokens": max((int(s["total_tokens"]) for s in w_rows), default=0),
                    "peak_gb": float(msg["peak_gb"]),
                    "rss_gb": float(msg.get("rss_gb", 0.0)),
                    "work_s": float(msg.get("work_s", 0.0)),
                }

            weights_path.unlink(missing_ok=True)
            seen_rows = sorted(s["row_idx"] for s in all_row_stats)
            expected_rows = sorted(int(r) for r in plan.row_indices)
            assert seen_rows == expected_rows, f"Row mismatch at step {step_idx}: seen={seen_rows} expected={expected_rows}"
            row_worker_assignments.append([(int(s["row_idx"]), int(s["worker_id"])) for s in all_row_stats])
            worker_telemetry_history.append(step_worker_tel)
            if eft_preds is not None:
                for w_i in range(len(gpus)):
                    pred_w = float(eft_preds[w_i])
                    act_w = float(step_worker_tel[w_i]["work_s"])
                    if pred_w > 5.0 and act_w > 1.0:
                        ratio = max(0.6, min(1.8, (act_w / pred_w) * worker_speed_scales[w_i]))
                        worker_speed_scales[w_i] = 0.7 * worker_speed_scales[w_i] + 0.3 * ratio

            optimizer.zero_grad(set_to_none=True)
            for n, p in zip(param_names, master_params, strict=False):
                g = summed_grads[n]
                if not torch.isfinite(g).all():
                    raise RuntimeError(f"Non-finite gradient in {n} at step {step_idx + 1}!")
                p.grad = g
            grad_norm = float(torch.nn.utils.clip_grad_norm_(master_params, float(cfg.get("max_grad_norm", 1.0))).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {step_idx + 1}!")
            optimizer.step()
            scheduler.step()

            b_norms = [p.detach().norm().item() for n, p in zip(param_names, master_params, strict=False) if "lora_B" in n]
            tel = aggregate_split_telemetry(all_row_stats)
            step_s = time.monotonic() - t_step0
            global_step = step_idx + 1

            record = {
                "step": global_step,
                "total_steps": total_steps,
                "epoch": plan.epoch + 1,
                "is_epoch_end": plan.is_epoch_end,
                "tasks": list(plan.tasks),
                "rows": len(plan.row_indices),
                "lr": cur_lr,
                "min_log_prob": cur_min_lp,
                "grad_norm": round(grad_norm, 6),
                "lora_B_mean_norm": round(sum(b_norms) / max(1, len(b_norms)), 6),
                "lora_B_max_norm": round(max(b_norms) if b_norms else 0.0, 6),
                "step_s": round(step_s, 2),
                "max_gpu_peak_gb": max((wt["peak_gb"] for wt in step_worker_tel.values()), default=0.0),
                "sum_worker_rss_gb": round(sum(wt["rss_gb"] for wt in step_worker_tel.values()), 2),
                "worker_telemetry": {str(k): v for k, v in sorted(step_worker_tel.items())},
                **{k: round(v, 6) if isinstance(v, float) and math.isfinite(v) else v for k, v in tel.items()},
            }
            records.append(record)
            with metrics_log.open("a") as f:
                f.write(json.dumps(record) + "\n")
            logger.info(
                f"STEP {global_step:3d}/{total_steps} | ep={plan.epoch+1} lr={cur_lr:.2e} gn={grad_norm:.4f} "
                f"B={record['lora_B_mean_norm']:.5f} | pos_lp={tel['positive/logps_unclamped_mean']:.4f} "
                f"neg_lp={tel['negative/logps_unclamped_mean']:.4f} margin={tel['win_minus_fail_logp']:+.5f} "
                f"neg_clamp={100*tel['negative/clamped_frac']:.1f}% | {step_s:.1f}s "
                f"vram={record['max_gpu_peak_gb']:.1f}G rss={record['sum_worker_rss_gb']:.1f}G",
            )

            if first_margin is None and math.isfinite(tel["win_minus_fail_logp"]):
                first_margin = tel["win_minus_fail_logp"]
                first_pos_lp = tel["positive/logps_unclamped_mean"]
            if math.isfinite(tel["win_minus_fail_logp"]):
                last_margin = tel["win_minus_fail_logp"]
                last_pos_lp = tel["positive/logps_unclamped_mean"]

            save_every = int(cfg.get("save_steps", 17))
            save_epoch_end = bool(cfg.get("save_on_epoch_end", True))
            save_latest_every_step = bool(cfg.get("save_latest_every_step", True))
            hit_stop_step = stop_after_step is not None and global_step >= int(stop_after_step)
            should_save_milestone = (not disable_checkpoints) and (
                (save_every > 0 and global_step % save_every == 0)
                or (save_epoch_end and plan.is_epoch_end)
                or (global_step == total_steps)
                or hit_stop_step
                or stop_requested[0]
                or save_requested[0]
            )
            if should_save_milestone or ((not disable_checkpoints) and save_latest_every_step):
                _join_async_ckpt()
                lora_fp32 = {_peft_key_from_param_name(n): p.detach().float().cpu().clone() for n, p in zip(param_names, master_params, strict=False)}
                opt_sd = _clone_state_for_async(optimizer.state_dict())
                sch_sd = _clone_state_for_async(scheduler.state_dict())
                state_payload = {
                    "global_step": global_step,
                    "total_steps": total_steps,
                    "epoch": plan.epoch + 1,
                    "schedule_sig": schedule_sig,
                    "last_record": record,
                }
                if should_save_milestone:
                    save_requested[0] = False
                    ckpt_dir = out_dir / f"checkpoint-{global_step}"
                    save_peft_checkpoint(ckpt_dir, lora_fp32, adapter_config, opt_sd, sch_sd, state_payload)
                    last_saved_step = global_step
                    logger.info(f"SAVED resumable PEFT checkpoint -> {ckpt_dir}")
                else:
                    latest_dir = out_dir / "checkpoint-latest"

                    def _bg_save(d=latest_dir, lf=lora_fp32, ac=adapter_config, osd=opt_sd, ssd=sch_sd, sp=state_payload, gs=global_step):
                        try:
                            save_peft_checkpoint(d, lf, ac, osd, ssd, sp)
                            logger.info(f"SAVED async rolling checkpoint -> {d} (step {gs})")
                        except BaseException as exc:
                            async_ckpt_err.append(exc)

                    async_ckpt_thread = threading.Thread(target=_bg_save, daemon=True)
                    async_ckpt_thread.start()

            if stop_requested[0] or hit_stop_step:
                _join_async_ckpt()
                logger.info(f"Graceful stop complete at step {global_step}/{total_steps}.")
                break

        _join_async_ckpt()

        with launch_log.open("a") as f:
            f.write(f"TRAIN_COMPLETE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")

        if canary_2task:
            assert last_saved_step is not None, "Canary saved no checkpoint!"
            ckpt_final = out_dir / f"checkpoint-{last_saved_step}"
            expected_scale = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
            scale, factors = adapter_factors(ckpt_final)
            non_zero = sum(1 for b, a in factors.values() if float(abs(b @ a).max()) > 0.0)
            assert len(factors) == 120 and abs(scale - expected_scale) < 1e-6 and non_zero == 120, (
                len(factors), scale, expected_scale, non_zero
            )
            assert first_margin is not None and last_margin is not None
            assert first_pos_lp is not None and last_pos_lp is not None
            delta_margin = last_margin - first_margin
            delta_pos_lp = last_pos_lp - first_pos_lp
            logger.info(
                f"CANARY_2TASK_SUMMARY: first_margin={first_margin:+.5f} last_margin={last_margin:+.5f} "
                f"delta_margin={delta_margin:+.5f} delta_pos_lp={delta_pos_lp:+.5f} fold={non_zero}/120 scale={scale}",
            )
            assert delta_margin > 0.05, f"CANARY FAILED: win-fail margin grew only {delta_margin:+.5f} (need > +0.05)!"
            assert delta_pos_lp > -0.10, f"CANARY FAILED: positive logp collapsed by {delta_pos_lp:+.5f}!"
            logger.info("CANARY_2TASK_PASS!")

        return {
            "records": records,
            "first_margin": first_margin,
            "last_margin": last_margin,
            "final_params": {n: p.detach().clone() for n, p in zip(param_names, master_params, strict=False)},
            "worker_infos": worker_infos,
            "row_worker_assignments": row_worker_assignments,
            "worker_telemetry": worker_telemetry_history,
        }
    finally:
        for wid in range(len(gpus)):
            with suppress(Exception):
                cmd_qs[wid].put({"op": "stop"})
        for w in workers:
            w.join(timeout=30)
            if w.is_alive():
                w.terminate()
        shutil.rmtree(shm_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated physical GPU IDs (overrides config.gpus)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override total schedule length")
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        choices=(2, 3),
        help="Save through epoch 2 or 3 of the original 84-step submission schedule.",
    )
    parser.add_argument(
        "--stop-after-step",
        type=int,
        default=None,
        help="Pause & save resumable checkpoint after global_step N while preserving full total_steps schedule.",
    )
    parser.add_argument(
        "--canary-2task",
        action="store_true",
        help="Mandatory local pre-flight gate: 10 steps on 2 tasks asserting win-fail separation > +0.05 & fold.py 120/120.",
    )
    parser.add_argument(
        "--preflight-vram",
        action="store_true",
        help="Run 1 worst-case fwd+bwd on longest 5090 & 4090 rows to verify peak VRAM, RSS, and latency.",
    )
    parser.add_argument("--dry-run-cpu", action="store_true", help="Validate config, dataset, and schedule on CPU only.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint-* in output_dir.")
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Initialize LoRA weights from an existing checkpoint dir/safetensors with a fresh optimizer & LR schedule.",
    )
    parser.add_argument(
        "--init-optimizer",
        type=Path,
        default=None,
        help="Optional warm AdamW optimizer.pt to carry across Online GRPO rounds (LR overridden from config).",
    )
    args = parser.parse_args()
    if args.stop_after_epoch and (
        args.max_steps is not None or args.stop_after_step is not None or args.canary_2task or args.preflight_vram
    ):
        parser.error("--stop-after-epoch requires the original schedule without step overrides or probes")

    cfg = yaml.safe_load(args.config.read_text())
    ds_dir = Path(cfg["dataset_dir"])
    groups = json.loads((ds_dir / "grpo_groups.json").read_text())
    prov = [json.loads(line) for line in (ds_dir / "provenance.jsonl").open() if line.strip()]

    if args.preflight_vram:
        gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else [int(x) for x in cfg["gpus"]]
        run_preflight_vram(cfg, prov, gpus)
        return

    if args.canary_2task:
        eligible = sorted(groups, key=lambda g: g["max_row_tokens"])[:2]
        groups = eligible
        cfg["groups_per_step"] = 2
        cfg["num_train_epochs"] = 10
        cfg["warmup_steps"] = 2
        cfg["lr_scheduler_type"] = "constant_with_warmup"
        cfg["save_steps"] = 10
        cfg["save_on_epoch_end"] = False
        cfg["output_dir"] = str(Path(cfg["output_dir"]).with_name("grpo-canary-2task"))
        logger.info(f"CANARY_2TASK mode: tasks={[g['task'] for g in groups]}, 10 steps, out={cfg['output_dir']}")

    plans = build_group_aligned_schedule(
        groups,
        groups_per_step=int(cfg["groups_per_step"]),
        num_epochs=int(cfg["num_train_epochs"]),
        seed=int(cfg.get("seed", 42)),
        drop_last=bool(cfg.get("drop_last_step", False)),
    )
    if args.max_steps is not None:
        plans = plans[: args.max_steps]

    if args.stop_after_epoch:
        ends = [step.step_idx + 1 for step in plans if step.is_epoch_end]
        if ends != [28, 56, 84] or not cfg.get("save_on_epoch_end", True):
            parser.error("--stop-after-epoch requires the 84-step schedule and epoch checkpoints")
        args.stop_after_step = ends[args.stop_after_epoch - 1]
        latest = find_latest_checkpoint(Path(cfg["output_dir"]))
        if latest and not args.resume and not args.dry_run_cpu:
            parser.error("Existing checkpoint found. Use --resume or a fresh output directory")
        if args.resume:
            if latest is None:
                parser.error("--resume requires an existing checkpoint")
            saved_step = int(json.loads((latest / "trainer_state.json").read_text())["global_step"])
            if saved_step >= args.stop_after_step:
                parser.error("Latest checkpoint has already reached the requested stop")
        logger.info(f"Epoch {args.stop_after_epoch} stop at step {args.stop_after_step}/{len(plans)}")

    if args.dry_run_cpu:
        run_dry_run_cpu(cfg, groups, plans, prov)
        return

    gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else [int(x) for x in cfg["gpus"]]
    run_coordinator(
        cfg,
        plans,
        prov,
        gpus,
        resume=args.resume,
        init_adapter=args.init_adapter,
        init_optimizer=args.init_optimizer,
        canary_2task=args.canary_2task,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
