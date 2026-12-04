"""Fold an attention-only LoRA adapter into the RELEASE-format Inkling-2-Mini checkpoint, so upstream vLLM serves it.

Halo's merge writes a transformers-format checkpoint (bf16 experts, transformers names), which vLLM's Inkling loader
rejects. The adapter touches attention only, so we copy the release (NVFP4 experts untouched) and add B@A*alpha/r to
the matching attention tensors. The release tensor for each LoRA module is found numerically: the one whose value
plus the delta equals the merged checkpoint's weight (merged = base + delta), so no name mapping is guessed.

  modal run runs/fold_lora_release.py --adapter /outputs/sft-v0/checkpoint-128 --merged /outputs/sft-v0/merged \
      --out /outputs/sft-v0/release
"""
import modal

app = modal.App("halo-fold")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "safetensors", "huggingface_hub", "numpy")
vols = {"/outputs": modal.Volume.from_name("halo-runs"), "/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}


@app.function(image=image, volumes=vols, cpu=8, memory=65536, timeout=3 * 3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": __import__("os").environ.get("HF_TOKEN", "")})])
def fold(adapter: str, merged: str, out: str, base: str = "thinkingmachines/Inkling-2-Mini", tol: float = 2e-2) -> dict:
    import json, os, re, shutil
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    rel = snapshot_download(base, cache_dir="/hf/hub")
    cfg = json.load(open(f"{adapter}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = {}
    with safe_open(f"{adapter}/adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            ad[k] = f.get_tensor(k)
    mods = sorted({k.split(".lora_")[0] for k in ad if ".lora_A" in k})
    print(f"{len(mods)} LoRA modules, scale {scale}; e.g. {mods[0]}")

    def index(d):
        idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        return idx

    ridx, midx = index(rel), index(merged)
    rshape = {}
    for shard in sorted(set(ridx.values())):
        with safe_open(f"{rel}/{shard}", "pt") as f:
            for k in f.keys():
                rshape[k] = (tuple(f.get_slice(k).get_shape()), shard)

    def get(d, idx, k):
        with safe_open(f"{d}/{idx[k]}", "pt") as f:
            return f.get_tensor(k)

    names = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "relative_position_bias": "wr_du", "o_proj": "wo_ud"}

    def rename(m):  # PEFT module name (live tree) -> release tensor name; checked numerically below
        k = re.sub(r"^base_model\.model\.", "", m).replace(".language_model.", ".llm.").replace(".self_attn.", ".attn.")
        k = re.sub(r"\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear$", lambda x: "." + names[x.group(1)], k)
        return k + ".weight"

    plan, problems = {}, []
    for m in mods:
        a = ad[f"{m}.lora_A.weight"].float(); b = ad[f"{m}.lora_B.weight"].float()
        delta = (b @ a) * scale
        mk = rename(m)
        if mk not in midx or mk not in rshape:
            problems.append(f"no merged/release key for {m} ({mk})"); continue
        mw = get(merged, midx, mk).float()
        cands = [mk]
        hit = None
        for k in cands:
            rw = get(rel, ridx, k).float()
            err = (rw + delta - mw).abs().max().item() / (mw.abs().max().item() + 1e-6)
            if err < tol:
                hit = (k, err); break
        if not hit:
            problems.append(f"no release tensor matches {mk} (shape {tuple(delta.shape)}, {len(cands)} candidates)"); continue
        plan[hit[0]] = (delta, mk, hit[1])
    print(f"matched {len(plan)}/{len(mods)}; problems: {problems[:5]}")
    if problems:
        return {"ok": False, "matched": len(plan), "problems": problems[:20]}

    os.makedirs(out, exist_ok=True)
    indexed = set(ridx.values())
    for fn in os.listdir(rel):  # configs, tokenizer, and weight files outside the index (mtp.safetensors: the DSpark draft)
        if os.path.isfile(f"{rel}/{fn}") and (not fn.endswith(".safetensors") or fn not in indexed):
            shutil.copy(f"{rel}/{fn}", f"{out}/{fn}")
    by_shard = {}
    for k, v in plan.items():
        by_shard.setdefault(rshape[k][1], {})[k] = v
    for shard in sorted(set(ridx.values())):
        if shard not in by_shard:
            shutil.copy(f"{rel}/{shard}", f"{out}/{shard}"); continue
        with safe_open(f"{rel}/{shard}", "pt") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for k, (delta, _, _) in by_shard[shard].items():
            t = tensors[k]
            tensors[k] = (t.float() + delta).to(t.dtype)
        save_file(tensors, f"{out}/{shard}", metadata=meta)
        print("wrote", shard, len(by_shard[shard]), "tensors changed")
    json.dump({k: {"from": v[1], "rel_err": v[2]} for k, v in plan.items()}, open(f"{out}/lora_fold_map.json", "w"), indent=1)
    vols["/outputs"].commit()
    return {"ok": True, "matched": len(plan), "max_rel_err": max(v[2] for v in plan.values())}


@app.local_entrypoint()
def main(adapter: str, merged: str, out: str):
    print(fold.remote(adapter, merged, out))
