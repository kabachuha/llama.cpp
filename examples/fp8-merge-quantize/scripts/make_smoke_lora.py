#!/usr/bin/env python3
"""Create a small, deterministic PEFT-format LoRA adapter for smoke/parity testing.

The adapter is handcrafted (seeded random A/B matrices saved in bf16) instead of trained:
the parity test only needs a non-zero delta that both pipelines merge identically, and a
fixed-seed random adapter is fully reproducible without a GPU or training data.

Target modules and their shapes are derived from the checkpoint's safetensors headers
(any key ending in .<module>.weight outside the multimodal subtrees), so this works for
plain causal LMs and VLM text stacks alike. The saved files are a standard PEFT adapter
directory (adapter_config.json + adapter_model.safetensors) that both `peft` and
fp8_merge_quantize.py load natively.
"""

from __future__ import annotations

import argparse
import ast
import json
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MULTIMODAL_MARKERS = ("visual.", "vision.", "audio.", "talker.", "projector.", "merger.")


def read_safetensors_headers(model_dir: Path) -> dict[str, dict]:
    """name -> {"dtype": str, "shape": [int]} for every tensor in the checkpoint."""
    index_file = model_dir / "model.safetensors.index.json"
    part_keys: dict[str, list[str] | None]
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        part_keys = {}
        for key, part in weight_map.items():
            part_keys.setdefault(part, []).append(key)
    else:
        parts = sorted(p.name for p in model_dir.glob("model-*.safetensors"))
        if not parts and (model_dir / "model.safetensors").is_file():
            parts = ["model.safetensors"]
        if not parts:
            raise FileNotFoundError(f"no safetensors files in {model_dir}")
        part_keys = {p: None for p in parts}

    headers: dict[str, dict] = {}
    for part, keys in part_keys.items():
        with open(model_dir / part, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        for key in (keys if keys is not None else [k for k in hdr if k != "__metadata__"]):
            headers[key] = hdr[key]
    return headers


def find_target_modules(headers: dict[str, dict], targets: tuple[str, ...]) -> dict[str, list[str]]:
    """module path (checkpoint key without .weight) per target module name, text side only."""
    found: dict[str, list[str]] = {t: [] for t in targets}
    for key in headers:
        if any(m in key for m in MULTIMODAL_MARKERS):
            continue
        for t in targets:
            if key.endswith(f".{t}.weight"):
                found[t].append(key[: -len(".weight")])
                break
    missing = [t for t, paths in found.items() if not paths]
    if missing:
        raise ValueError(f"no checkpoint tensors found for target modules: {missing}")
    counts = {len(p) for p in found.values() if p}
    if len(counts) > 1:
        raise ValueError(f"target modules have inconsistent layer counts: { {t: len(p) for t, p in found.items()} }")
    return {t: p for t, p in found.items() if p}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("model", type=Path, help="base model directory (safetensors headers)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="adapter output directory")
    ap.add_argument("--r", type=int, default=8, help="LoRA rank")
    ap.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (scaling = alpha / r)")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed")
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="adapter weight dtype")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS), help="comma-separated target module names")
    args = ap.parse_args()

    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    headers = read_safetensors_headers(args.model)
    modules = find_target_modules(headers, targets)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    torch.manual_seed(args.seed)

    tensors: dict[str, torch.Tensor] = {}
    for name, paths in modules.items():
        # all layers share the projection shapes; take the first checkpoint tensor as reference
        ref_key = next(k for k in headers if k.endswith(f".{name}.weight") and k[: -len(".weight")] in paths)
        out_dim, in_dim = (int(d) for d in headers[ref_key]["shape"])
        for module in paths:
            A = (torch.randn(args.r, in_dim) * 0.02).to(dtype)
            B = (torch.randn(out_dim, args.r) * 0.02).to(dtype)
            tensors[f"{module}.lora_A.default.weight"] = A
            tensors[f"{module}.lora_B.default.weight"] = B

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "adapter_model.safetensors"))

    from peft import LoraConfig
    cfg = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=sorted(modules),
        task_type="CAUSAL_LM",
        base_model_name_or_path=str(args.model),
    )
    cfg_path = args.out / "adapter_config.json"
    if hasattr(cfg, "to_json_file"):
        cfg.to_json_file(str(cfg_path))
    else:
        cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2, default=str), encoding="utf-8")

    # peft may serialize target_modules as a stringified set; ensure plain list of strings
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    tm = data.get("target_modules")
    if isinstance(tm, str):
        data["target_modules"] = sorted(ast.literal_eval(tm))
    elif isinstance(tm, (set, frozenset)):
        data["target_modules"] = sorted(tm)
    if isinstance(data.get("target_modules"), list):
        cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    n_mod = len(next(iter(modules.values())))
    print(f"wrote adapter to {args.out}: {len(tensors)} tensors, {n_mod} layers x {len(modules)} modules, "
          f"r={args.r} alpha={args.alpha} dtype={args.dtype} seed={args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())