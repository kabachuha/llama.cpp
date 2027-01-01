#!/usr/bin/env python3
"""On-the-fly FP8 + LoRA merge -> quantized GGUF, streamed in a single pass.

Takes an FP8 (or mixed precision) safetensors directory + a LoRA adapter directory,
merges the adapter into the dequantized weights tensor by tensor (never loading the full
model into RAM), requantizes each merged tensor to the target ggml types and writes the
result directly into one quantized GGUF. No fp16/q8 intermediate ever touches disk.

Two adapter formats are supported:
  - vanilla PEFT saves (one lora_A/lora_B pair per targeted module),
  - unsloth saves, which additionally carry fused MoE expert LoRA on the 3-D expert
    parameters (gate_up_proj / down_proj) in peft ParamWrapper layouts (lora_A rows
    grouped per expert, lora_B columns rank_major or grouped per expert). The fused
    delta of each expert is computed one expert at a time and applied to the per-expert
    checkpoint tensors before the conversion package stacks them.

The quantization side mirrors llama-quantize: same ftype/tensor-type resolution (through the
llama-ext.h API via the C++ worker), same imatrix handling, same kernels. The conversion side
(name mapping, metadata, tokenizer, fp8 dequantization) reuses this repo's `conversion` package,
so the output matches `convert_hf_to_gguf.py` + `llama-quantize` for the same inputs.

Parity notes (vs the classic staged pipeline: dequant bf16 + peft merge -> convert_hf_to_gguf
--outtype f16 -> llama-quantize):
  - fp8 dequantization uses the conversion package's own dequant_simple path (with block-wise
    scales reshaped into the pre-shaped layout dequant_simple expects).
  - the merged checkpoint is mirrored tensor for tensor: dequantized f32 weights are cast to
    bf16 (what the staged pipeline would save to disk), the LoRA merge replicates peft's
    LoraLayer.merge/get_delta_weight op for op on CPU, then convert's dtype rules are applied
    (bf16 -> f32 -> f16, lossless for in-range weights).
  - run both sides with the same torch thread count: the merge matmuls are deterministic
    per thread count.

Memory profile: the manifest pass runs before dequantization against metadata-only lazy
tensors and stores no weight data; the streaming pass re-fetches each tensor from its
(post-dequantization) loader one at a time and frees it after writing. Peak RAM is therefore
O(largest single tensor), independent of model size, plus the worker's slab buffers
(--max-buffer-size). Tensors the dequant step consumes (fp8 scales, aux tensors) are skipped
in the manifest because their names cannot be mapped.

Usage:
  fp8_merge_quantize.py MODEL_DIR -o OUT.gguf -t Q4_K_M [-l LORA_DIR] [--imatrix F]
                        [--tensor-type PATTERN=TYPE]... [--tensor-type-file F]...
                        [--prune-layers 0,1,2] [-j N]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "gguf-py")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

import gguf
from gguf import GGMLQuantizationType
from conversion import ModelBase, ModelType, get_model_architecture, get_model_class, logger, LazyTorchTensor

logger = logging.getLogger("fp8-merge-quantize")

# targets that are written as-is (no quantization); everything else goes through the worker
NON_QUANT_TYPES = {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16}
NP_DTYPES = {
    GGMLQuantizationType.F32: np.float32,
    GGMLQuantizationType.F16: np.float16,
    GGMLQuantizationType.BF16: np.uint16,
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def norm_module_name(name: str) -> str:
    """Normalize a module/tensor name for LoRA key matching.

    peft keys carry the full module path of the wrapped model (e.g.
    "model.language_model.layers.0.self_attn.q_proj"), while the conversion package's
    filter_tensors strips "language_model." from tensor names. Removing the segment from
    both sides makes the two match.
    """
    return name.replace("language_model.", "")


def get_pattern_key(pattern_keys: Iterable[str], key_to_match: str) -> str:
    """Port of peft.utils.other.get_pattern_key (suffix match, no escaping)."""
    for key in pattern_keys:
        if re.match(rf"(.*\.)?({key})$", key_to_match):
            return key
    return key_to_match


def remap_layer(orig_name: str, prune: list[int], mapped: dict[int, str], next_id: list[int]) -> str:
    """Port of src/llama-quant.cpp remap_layer(): renumber blk.N. after --prune-layers."""
    if not prune:
        return orig_name
    m = re.search(r"blk\.(\d+)\.", orig_name)
    if not m:
        return orig_name
    blk = int(m.group(1))
    if blk in mapped:
        new = mapped[blk]
    elif blk in prune:
        new = ""
        mapped[blk] = new
    elif blk < prune[0]:
        new = str(blk)
        mapped[blk] = new
        next_id[0] = blk + 1
    else:
        new = str(next_id[0])
        mapped[blk] = new
        next_id[0] += 1
    if not new:
        return ""
    return orig_name[:m.start(1)] + new + orig_name[m.end(1):]


def remap_imatrix(orig_name: str, mapped: dict[int, str]) -> str:
    """Port of src/llama-quant.cpp remap_imatrix(): map a remapped name back to the
    original layer numbering used by the imatrix file."""
    if not mapped:
        return orig_name
    m = re.search(r"blk\.(\d+)\.", orig_name)
    if not m:
        return orig_name
    blk = m.group(1)
    for src, dst in mapped.items():
        if dst == blk:
            return orig_name[:m.start(1)] + str(src) + orig_name[m.end(1):]
    raise RuntimeError(f"imatrix mapping error for {orig_name}")


def weight_name_key(name: str) -> tuple[int, str]:
    """Ordering of llama_model_loader::weights_map (weight_name_comparer): tensors are
    processed by (blk number, name), non-blk tensors first alphabetically. llama-quantize
    writes its output in that order, so the hybrid does too."""
    m = re.match(r"blk\.(\d+)\.", name)
    return (int(m.group(1)) if m else -1, name)


def size_label_for(entries: list["SourceEntry"], with_pruned: bool) -> str | None:
    """Replicates GGUFWriter.get_total_parameter_count over the manifest output set.

    with_pruned=True counts the whole model (what convert_hf_to_gguf saw);
    with_pruned=False counts only the tensors the driver adds to the writer."""
    total_params = shared_params = expert_params = 0
    expert_sum = 0
    n_expert_tensors = 0
    for e in entries:
        for o in e.outputs:
            if o.pruned and not with_pruned:
                continue
            name, shape = o.name, o.shape
            size = int(np.prod(shape))
            if "_exps." in name:
                if len(shape) >= 3:
                    expert_count = shape[-2 if ".bias" in name else -3]
                    expert_params += size // expert_count
                    expert_sum += expert_count
                    n_expert_tensors += 1
                else:
                    shared_params += size
            else:
                shared_params += size
            total_params += size
    if total_params <= 0:
        return None
    expert_count = (expert_sum // n_expert_tensors) if n_expert_tensors > 0 else 0
    return gguf.size_label(total_params, shared_params, expert_params, expert_count)


def expert_count_from_entries(entries: list["SourceEntry"]) -> int:
    """Routed-expert count implied by the stacked _exps tensors in the manifest.

    Fallback for configs whose expert-count key is not in the driver's list (glm5-next
    uses n_routed_experts); the converter stacks exactly this many experts per layer."""
    expert_sum = 0
    n_tensors = 0
    for e in entries:
        for o in e.outputs:
            if "_exps." in o.name and len(o.shape) >= 3:
                expert_sum += o.shape[-2 if ".bias" in o.name else -3]
                n_tensors += 1
    return (expert_sum // n_tensors) if n_tensors > 0 else 0


# ---------------------------------------------------------------------------
# LoRA adapter
# ---------------------------------------------------------------------------

@dataclass
class LoraWeight:
    A: torch.Tensor
    B: torch.Tensor
    scaling: float
    dtype: torch.dtype


@dataclass
class FusedExpertStack:
    """One fused MoE expert parameter (gate_up_proj / down_proj) with its LoRA factors.

    unsloth trains MoE expert LoRA on the fused 3-D expert parameters via peft's
    target_parameters/ParamWrapper. Saved factors:
      A: (num_experts * r, in_features), rows grouped per expert (expert e owns
         contiguous rows [e*r, (e+1)*r))
      B: (out_features, num_experts * r); column packing per the recorded layout:
         rank_major       -> B.reshape(out, r, E), column j = rank j//E, expert j%E
         grouped_by_expert -> B.reshape(out, E, r), column j = expert j//r, rank j%r
    The merge delta of expert e is B_e @ A_e in (out, in) orientation, laid out like
    the base parameter slice; for gate_up_proj the first out//2 rows are gate, the
    rest up (gate first, matching the fused parameter and the GGUF stacking).
    """

    parameter: str            # "gate_up_proj" | "down_proj"
    A: torch.Tensor
    B: torch.Tensor
    b_layout: str
    scaling: float
    dtype: torch.dtype
    num_experts: int
    rank: int
    out_features: int
    in_features: int


@dataclass
class LoraBundle:
    regular: dict[str, LoraWeight]                          # normalized module path -> weight
    fused: dict[str, dict[str, FusedExpertStack]]           # owner module path -> parameter -> stack


# leaf name -> the fused parameter it draws its delta from (gate/up share gate_up_proj)
_EXPERT_LEAF_PARAM = {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "down_proj": "down_proj"}


def _unsloth_fused_record(cfg: dict[str, Any]) -> dict[str, Any]:
    rec = cfg.get("unsloth_fused_expert_lora")
    if not isinstance(rec, dict):
        am = cfg.get("auto_mapping")
        if isinstance(am, dict):
            rec = am.get("unsloth_fused_expert_lora")
    return rec if isinstance(rec, dict) else {}


def _resolve_rank_alpha(rank_pattern: dict[str, Any], alpha_pattern: dict[str, Any],
                        r0: int, alpha0: float, use_rslora: bool, names: list[str]) -> tuple[int, float]:
    """peft rank/alpha pattern resolution; names are tried in order (module path first)."""
    r_key = a_key = None
    for name in names:
        if r_key is None:
            k = get_pattern_key(rank_pattern.keys(), name)
            if k != name:
                r_key = k
        if a_key is None:
            k = get_pattern_key(alpha_pattern.keys(), name)
            if k != name:
                a_key = k
    r = int(rank_pattern.get(r_key, r0)) if r_key is not None else r0
    alpha = float(alpha_pattern.get(a_key, alpha0)) if a_key is not None else alpha0
    return r, (alpha / math.sqrt(r) if use_rslora else alpha / r)


def load_lora_adapter(dir_lora: Path, model_dims: dict[str, int] | None = None) -> LoraBundle:
    """Load a LoRA adapter directory (vanilla PEFT or unsloth format) into a LoraBundle.

    unsloth adapters (markers: unsloth_fused_expert_lora record, lora_B_layout, or
    target_parameters) carry fused MoE expert LoRA on the 3-D expert parameters
    (gate_up_proj / down_proj) in addition to regular per-module LoRA; their keys have
    no adapter-name segment. model_dims (hidden/moe_intermediate/num_experts) is used
    to tell the two fused stacks apart by shape.
    """
    cfg_path = dir_lora / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"no adapter_config.json in {dir_lora}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    if cfg.get("modules_to_save"):
        raise NotImplementedError("adapters with modules_to_save are not supported by this pipeline")
    if cfg.get("lora_bias"):
        raise NotImplementedError("adapters with lora_bias are not supported by this pipeline")
    if cfg.get("fan_in_fan_out"):
        raise NotImplementedError("fan_in_fan_out adapters are not supported by this pipeline")
    if cfg.get("use_dora"):
        raise NotImplementedError("DoRA adapters are not supported by this pipeline")

    r0 = int(cfg["r"])
    alpha0 = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern: dict[str, Any] = cfg.get("rank_pattern") or {}
    alpha_pattern: dict[str, Any] = cfg.get("alpha_pattern") or {}

    record = _unsloth_fused_record(cfg)
    unsloth_mode = bool(record or cfg.get("lora_B_layout") or cfg.get("target_parameters"))

    st_path = dir_lora / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"no adapter_model.safetensors in {dir_lora} (only safetensors adapters are supported)")
    from safetensors.torch import load_file
    tensors = load_file(str(st_path), device="cpu")

    # unsloth saves strip the adapter-name segment ("...lora_A.weight"); peft saves keep it
    key_re = re.compile(r"^(?:base_model\.)?model\.(?P<module>.+)\.lora_(?P<ab>[AB])\.(?:(?P<adapter>[^.]+)\.)?(?:weight|bias)$")
    grouped: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for key, t in tensors.items():
        m = key_re.match(key)
        if not m:
            logger.warning("ignoring unexpected adapter tensor %s", key)
            continue
        if key.endswith(".bias"):
            raise NotImplementedError("lora bias tensors are not supported by this pipeline")
        adapter = m.group("adapter") or "default"
        grouped.setdefault((m.group("module"), adapter), {})[m.group("ab")] = t

    adapters = {a for (_, a) in grouped}
    if len(adapters) > 1:
        raise ValueError(f"adapter directory contains multiple adapters: {sorted(adapters)}; use a single-adapter save")
    if not adapters:
        raise ValueError(f"no LoRA tensors found in {st_path}")
    adapter = "default" if "default" in adapters else next(iter(adapters))

    # split pairs into regular modules and fused expert stacks (unsloth format)
    regular_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    fused_pairs: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}  # owner -> param slot -> (A, B)
    for (module, ad), parts in grouped.items():
        if ad != adapter:
            continue
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"incomplete LoRA pair for module {module}")
        A, B = parts["A"], parts["B"]
        if A.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"adapter dtype {A.dtype} for {module}: expected bf16/fp16 (or fp32)")
        owner = None
        if unsloth_mode and module.endswith(".experts.base_layer"):
            owner = module[: -len(".base_layer")]
        elif unsloth_mode and module.endswith(".experts"):
            owner = module
        if owner is None:
            regular_pairs.append((module, A, B))
            continue
        # peft nests one ParamWrapper per target parameter; the first registered is innermost
        # (reached through ".base_layer"), the last one sits at the owner path. Which fused
        # parameter each slot holds is decided by shape below, the slot only groups the pair.
        slot = "inner" if module.endswith(".base_layer") else "outer"
        fused_pairs.setdefault(owner, {})[slot] = (A, B)

    result: dict[str, LoraWeight] = {}
    for module, A, B in regular_pairs:
        r, scaling = _resolve_rank_alpha(rank_pattern, alpha_pattern, r0, alpha0, use_rslora, [module])
        result[norm_module_name(module)] = LoraWeight(A=A, B=B, scaling=scaling, dtype=A.dtype)

    fused: dict[str, dict[str, FusedExpertStack]] = {}
    for owner, slots in fused_pairs.items():
        dims = model_dims or {}
        hidden = int(dims.get("hidden") or 0)
        moe_inter = int(dims.get("moe_intermediate") or 0)
        parsed: dict[str, tuple[torch.Tensor, torch.Tensor, int, int, int, str | None]] = {}
        for slot, (A, B) in slots.items():
            if A.shape[0] % r0 != 0:
                raise ValueError(f"fused expert LoRA at {owner} ({slot}): A rows {A.shape[0]} not divisible by r={r0}")
            E = A.shape[0] // r0
            if E <= 1:
                raise ValueError(f"fused expert LoRA at {owner} ({slot}): derived num_experts={E}, expected a real expert stack")
            in_f, out_f = int(A.shape[1]), int(B.shape[0])
            if int(B.shape[1]) != A.shape[0]:
                raise ValueError(f"fused expert LoRA at {owner} ({slot}): B cols {B.shape[1]} != A rows {A.shape[0]}")
            param: str | None = None
            if hidden and moe_inter:
                if in_f == hidden and out_f == 2 * moe_inter:
                    param = "gate_up_proj"
                elif in_f == moe_inter and out_f == hidden:
                    param = "down_proj"
                else:
                    raise ValueError(f"fused expert LoRA at {owner} ({slot}): factors ({tuple(A.shape)}, {tuple(B.shape)}) "
                                     f"match neither gate_up_proj ({hidden}, {2 * moe_inter}) nor down_proj ({moe_inter}, {hidden})")
            parsed[slot] = (A, B, E, in_f, out_f, param)
        if len(parsed) == 2 and any(p is None for p in (parsed["inner"][5], parsed["outer"][5])):
            # no model dims: tell the stacks apart by the factor shape relation
            # gate_up (in=hidden, out=2*moe_inter) vs down (in=moe_inter, out=hidden)
            (_, _, E1, in1, out1, _), (_, _, E2, in2, out2, _) = parsed["inner"], parsed["outer"]
            if E1 != E2:
                raise ValueError(f"fused expert LoRA at {owner}: stacks disagree on num_experts ({E1} vs {E2})")
            if in1 == out2 and out1 == 2 * in2:
                param_inner, param_outer = "gate_up_proj", "down_proj"
            elif in2 == out1 and out2 == 2 * in1:
                param_inner, param_outer = "down_proj", "gate_up_proj"
            else:
                raise ValueError(f"fused expert LoRA at {owner}: cannot tell the two stacks apart without model dims "
                                 f"(factors {tuple(parsed['inner'][0].shape)}/{tuple(parsed['inner'][1].shape)} and "
                                 f"{tuple(parsed['outer'][0].shape)}/{tuple(parsed['outer'][1].shape)})")
            parsed["inner"] = (*parsed["inner"][:5], param_inner)
            parsed["outer"] = (*parsed["outer"][:5], param_outer)
        for slot, (A, B, E, in_f, out_f, param) in parsed.items():
            if param is None:
                raise ValueError(f"fused expert LoRA at {owner} ({slot}): a single stack cannot be identified without model dims")
            if param in fused.get(owner, {}):
                raise ValueError(f"fused expert LoRA at {owner}: duplicate {param} stack")
            r, scaling = _resolve_rank_alpha(rank_pattern, alpha_pattern, r0, alpha0, use_rslora,
                                             [owner, f"{owner}.{param}", param])
            b_layout = (
                ((record.get("parameters") or {}).get(param) or {}).get("lora_B_layout")
                or record.get("lora_B_layout")
                or cfg.get("lora_B_layout")
                or "rank_major"
            )
            if b_layout not in ("rank_major", "grouped_by_expert"):
                raise ValueError(f"fused expert LoRA at {owner} ({param}): unknown lora_B_layout {b_layout!r}")
            a_layout = record.get("lora_A_layout", "grouped_by_expert")
            if a_layout != "grouped_by_expert":
                raise ValueError(f"fused expert LoRA at {owner} ({param}): unsupported lora_A_layout {a_layout!r}")
            rec_e = ((record.get("parameters") or {}).get(param) or {}).get("num_experts")
            if rec_e is not None and int(rec_e) != E:
                raise ValueError(f"fused expert LoRA at {owner} ({param}): adapter records num_experts={rec_e}, factors imply {E}")
            fused.setdefault(owner, {})[param] = FusedExpertStack(
                parameter=param, A=A, B=B, b_layout=b_layout, scaling=scaling, dtype=A.dtype,
                num_experts=E, rank=r, out_features=out_f, in_features=in_f)

    if not result and not fused:
        raise ValueError(f"adapter '{adapter}' has no usable modules in {dir_lora}")
    logger.info("loaded LoRA adapter '%s' (%s): %d modules, r=%d alpha=%g rslora=%s dtype=%s",
                adapter, "unsloth" if unsloth_mode else "peft", len(result), r0, alpha0, use_rslora,
                next(iter(result.values())).dtype if result else next(iter(next(iter(fused.values())).values())).dtype)
    for owner, stacks in sorted(fused.items()):
        logger.info("  fused expert LoRA at %s: %s", owner,
                    ", ".join(f"{p} (E={s.num_experts}, r={s.rank}, in={s.in_features}, out={s.out_features}, B={s.b_layout})"
                              for p, s in sorted(stacks.items())))
    return LoraBundle(regular=result, fused=fused)


def merge_lora_weight(w: torch.Tensor, lw: LoraWeight) -> torch.Tensor:
    """Apply one LoRA delta, replicating peft's lora.Linear merge with loaded adapters.

    PeftModel.from_pretrained autocasts (b)float16 adapter factors to float32, so
    get_delta_weight() computes delta = B @ A in float32 and scales it without casting
    back, and merge() adds the float32 delta to the base weight in one step (a single
    rounding). Replicate that exactly: same op, same inputs, same thread count -> same bits.
    """
    A, B = lw.A.float(), lw.B.float()  # fan_in_fan_out adapters are rejected by the loader
    delta = B @ A
    delta.mul_(lw.scaling)
    w += delta
    return w


def match_fused_expert(fused_map: dict[str, dict[str, FusedExpertStack]], key_mod: str):
    """Resolve a per-expert source tensor name against the fused expert LoRA registry.

    key_mod is a normalized checkpoint module path like "model.layers.4.mlp.experts.5.gate_proj"
    (the ".weight" suffix stripped). Returns (stack, leaf, expert_id) or None.
    """
    for owner, stacks in fused_map.items():
        if not key_mod.startswith(owner + "."):
            continue
        rest = key_mod[len(owner) + 1:].split(".")
        if len(rest) != 2 or not rest[0].isdecimal():
            continue
        leaf, expert = rest[1], int(rest[0])
        param = _EXPERT_LEAF_PARAM.get(leaf)
        if param is None:
            return None
        stack = stacks.get(param)
        if stack is None:
            raise ValueError(f"{key_mod}: the adapter has no {param} stack at {owner}")
        if expert >= stack.num_experts:
            raise ValueError(f"{key_mod}: expert id {expert} >= num_experts {stack.num_experts} of the {owner} {param} stack")
        return stack, leaf, expert
    return None


def merge_fused_expert_weight(w: torch.Tensor, stack: FusedExpertStack, leaf: str, expert: int) -> torch.Tensor:
    """Apply one expert's fused LoRA delta, replicating peft's ParamWrapper.merge() op for op.

    PeftModel.from_pretrained autocasts (b)float16 factors to float32, so the delta is
    einsum("o r e, e r i -> e o i") * scaling in float32; get_delta_weight() then casts it
    to the base parameter dtype and merge() adds it in place. On CPU the per-expert slice
    B_e @ A_e (upcast per slice) is bit-identical to the fused einsum's expert slice
    (verified for the GLM-5.3-Flash factor shapes), so the delta can be computed one expert
    at a time without holding the whole (num_experts, out, in) stack. For gate_up_proj the
    fused delta is (2*moe_inter, hidden): rows [0, half) belong to gate_proj, rows
    [half, 2*half) to up_proj.
    """
    A3 = stack.A.reshape(stack.num_experts, stack.rank, stack.in_features)
    A_e = A3[expert].float()
    if stack.b_layout == "rank_major":
        B3 = stack.B.reshape(stack.out_features, stack.rank, stack.num_experts)
        B_e = B3[:, :, expert].float()
    else:  # grouped_by_expert
        B3 = stack.B.reshape(stack.out_features, stack.num_experts, stack.rank)
        B_e = B3[:, expert, :].float()
    delta = B_e @ A_e
    delta.mul_(stack.scaling)
    if stack.parameter == "gate_up_proj":
        half = stack.out_features // 2
        delta = delta[:half] if leaf == "gate_proj" else delta[half:]
    w += delta.to(w.dtype)  # ParamWrapper casts the delta to the base parameter dtype
    return w


# ---------------------------------------------------------------------------
# C++ worker client
# ---------------------------------------------------------------------------

class Worker:
    def __init__(self, binary: Path):
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._in = self.proc.stdin
        self._out = self.proc.stdout

    def _wline(self, line: str) -> None:
        self._in.write(line.encode("utf-8") + b"\n")
        self._in.flush()

    def _readn(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._out.read(n - len(buf))
            if not chunk:
                raise RuntimeError("worker died (unexpected EOF, see its stderr output)")
            buf.extend(chunk)
        return bytes(buf)

    def _rframe_text(self) -> str:
        # every worker response is a length-prefixed frame; init responses carry text only
        (payload_len,) = struct.unpack("<Q", self._readn(8))
        return self._readn(payload_len).decode("utf-8").rstrip("\r\n")

    def _rlline(self) -> str:
        line = self._rframe_text()
        if not line:
            raise RuntimeError("worker died (see its stderr output)")
        return line

    def init(self, manifest: list[str]) -> dict[str, Any]:
        for line in manifest:
            self._wline(line)
        head = self._rframe_text()
        if head.startswith("ERR "):
            raise RuntimeError(head[4:])
        parts = head.split()
        if parts[0] != "OK" or len(parts) < 5:
            raise RuntimeError(f"unexpected worker init response: {head}")
        plan: dict[str, Any] = {
            "ftype_int": int(parts[1]),
            "n_tensors": int(parts[2]),
            "imatrix_entries": int(parts[3]),
            "imatrix_chunks": int(parts[4]),
            "imatrix_dataset": parts[5] if len(parts) > 5 else "",
            "tensors": [],
        }
        while True:
            line = self._rlline()
            if line == "END":
                break
            if line.startswith("ERR "):
                raise RuntimeError(line[4:])
            w = line.split()
            if w[0] != "T" or len(w) != 6:
                raise RuntimeError(f"unexpected worker type line: {line}")
            plan["tensors"].append({
                "idx": int(w[1]), "name": w[2], "target_type": w[3],
                "nbytes": int(w[4]), "row_bytes": int(w[5]),
            })
        return plan

    def quant(self, idx: int, dtype_name: str, data: bytes) -> tuple[str, bytes]:
        # u64 frame length: stacked-expert source tensors exceed 4 GiB on large MoE models
        header = f"QUANT {idx} {dtype_name} {len(data)}\n".encode("utf-8")
        self._in.write(struct.pack("<Q", len(header) + len(data)))
        self._in.write(header)
        self._in.write(data)
        self._in.flush()

        (payload_len,) = struct.unpack("<Q", self._readn(8))
        payload = self._readn(payload_len)
        nl = payload.index(b"\n")
        hdr = payload[:nl].decode("utf-8")
        body = payload[nl + 1:]
        if hdr.startswith("ERR "):
            raise RuntimeError(hdr[4:])
        w = hdr.split()
        if w[0] != "DONE" or len(w) != 4:
            raise RuntimeError(f"unexpected worker response: {hdr}")
        if int(w[3]) != len(body):
            raise RuntimeError(f"worker returned {len(body)} bytes, header says {w[3]}")
        return w[2], body

    def close(self) -> None:
        try:
            self._in.write(struct.pack("<Q", len("QUIT\n")))
            self._in.write(b"QUIT\n")
            self._in.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def find_worker_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"worker binary not found: {p}")
        return p
    candidates = [
        REPO_ROOT / "build" / "bin" / "llama-fp8-merge-quantize",
        REPO_ROOT / "build" / "bin" / "Release" / "llama-fp8-merge-quantize",
        Path(__file__).resolve().parent / "llama-fp8-merge-quantize",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "llama-fp8-merge-quantize worker binary not found; build it with:\n"
        "  cmake -B build && ninja -C build llama-fp8-merge-quantize\n"
        "or pass --worker-bin PATH")


# ---------------------------------------------------------------------------
# manifest entries
# ---------------------------------------------------------------------------

@dataclass
class OutputTensor:
    name: str                      # mapped GGUF name (pre-prune-remap)
    shape: tuple[int, ...]         # torch-order shape
    itype: GGMLQuantizationType    # intermediate type (what convert --outtype would write)
    remapped_name: str = ""        # post-prune-remap output name
    imatrix_name: str = ""         # imatrix lookup name
    pruned: bool = False
    target_type: str = ""
    nbytes: int = 0
    row_bytes: int = 0
    idx: int = -1


@dataclass
class SourceEntry:
    name: str                                  # filtered HF-side name
    bid: int | None
    outputs: list[OutputTensor] = field(default_factory=list)
    eager_fallback: bool = False               # modify_tensors needed real data in the manifest pass
    group: list["SourceEntry"] | None = None   # entries that must be fed to reproduce the outputs


def build_manifest(model: ModelBase, prune_layers: list[int], eager: bool) -> tuple[list[SourceEntry], int]:
    """Phase 1: enumerate tensors and resolve names/shapes/intermediate types.

    Runs AFTER dequant_model(): the quant aux tensors (fp8 scales, gptq weights, ...) are
    already consumed, so modify_tensors() only ever sees mappable weight names. The
    safetensors loaders are still lazy, so nothing but metadata is read: modify_tensors()
    runs against shape-only meta tensors; models whose modify_tensors() needs real data
    fall back to materializing that single tensor.

    Models that buffer tensors inside modify_tensors() (stacked MoE experts) yield their
    merged outputs only from the entry that completes the buffer. The entries that fed the
    buffer yielded nothing, so they are collected into that entry's group: the streaming
    pass feeds the whole group, in order, to reproduce the merged outputs.
    """
    items = list(chain(model.generate_extra_tensors(), model.get_tensors()))
    entries: list[SourceEntry] = []
    pending: list[OutputTensor] = []
    fed: list[SourceEntry] = []  # entries whose modify_tensors() buffered data, awaiting a yield

    for name, data in items:
        if name.endswith((".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq")):
            continue

        bid = None
        for part in name.split("."):
            if part.isdecimal():
                bid = int(part)
                break

        shape = tuple(int(s) for s in data.shape)
        dtype = data.dtype

        entry = SourceEntry(name=name, bid=bid)

        if eager:
            real = LazyTorchTensor.to_eager(data)
            try:
                mapped_tensors = list(model.modify_tensors(real, name, bid))
            except ValueError as e:
                if "can not map tensor" not in str(e).lower():
                    raise
                logger.debug("manifest: skipping unmappable tensor %s", name)
                continue
            entry.eager_fallback = True
            del real
        else:
            proxy = torch.empty(shape, dtype=dtype, device="meta")
            try:
                mapped_tensors = list(model.modify_tensors(proxy, name, bid))
            except ValueError as e:
                if "can not map tensor" not in str(e).lower():
                    raise
                logger.debug("manifest: skipping unmappable tensor %s", name)
                continue
            except Exception as e:  # noqa: BLE001 - any op a meta tensor cannot do
                logger.debug("manifest: modify_tensors(%s) needs real data (%s), materializing", name, e)
                real = LazyTorchTensor.to_eager(data)
                try:
                    mapped_tensors = list(model.modify_tensors(real, name, bid))
                except ValueError as e2:
                    if "can not map tensor" not in str(e2).lower():
                        raise
                    logger.debug("manifest: skipping unmappable tensor %s", name)
                    continue
                entry.eager_fallback = True
                del real

        if mapped_tensors:
            entry.group = fed + [entry]
            fed = []
        else:
            # buffered by modify_tensors() (stacked experts), or dropped (tied lm_head):
            # either way it feeds the next entry that yields
            fed.append(entry)

        for new_name, new_data in mapped_tensors:
            n_dims = len(new_data.shape)
            itype = intermediate_type_for(model, name, new_name, bid, n_dims)

            out = OutputTensor(name=new_name, shape=tuple(int(s) for s in new_data.shape), itype=itype)
            entry.outputs.append(out)
            pending.append(out)

        entries.append(entry)

    # llama-quantize assigns prune remap ids while walking weights_map (blk number, name order);
    # source names are HF-format, so sort the mapped names instead and assign ids in that order
    mapped: dict[int, str] = {}
    next_id = [0]
    pending.sort(key=lambda o: weight_name_key(o.name))
    for out in pending:
        remapped = remap_layer(out.name, prune_layers, mapped, next_id)
        if remapped == "":
            out.pruned = True
            out.remapped_name = ""
        else:
            out.remapped_name = remapped
            out.imatrix_name = remap_imatrix(remapped, mapped)

    return entries, next_id[0]


def intermediate_type_for(model: ModelBase, name: str, new_name: str, bid: int | None, n_dims: int) -> GGMLQuantizationType:
    """Mirror convert_hf_to_gguf's per-tensor dtype selection for the intermediate GGUF."""
    data_qtype: Any = model.tensor_force_quant(name, new_name, bid, n_dims)

    # Most of the codebase that takes in 1D tensors or norms only handles F32 tensors
    if n_dims <= 1 or new_name.endswith("_norm.weight"):
        data_qtype = GGMLQuantizationType.F32

    if data_qtype is False and model._tensor_requires_f32(new_name, bid, n_dims):
        data_qtype = GGMLQuantizationType.F32

    if data_qtype is False and any(
        model.match_model_tensor_name(new_name, key, bid)
        for key in (
            gguf.MODEL_TENSOR.TOKEN_EMBD,
            gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD,
            gguf.MODEL_TENSOR.OUTPUT,
            gguf.MODEL_TENSOR.ALTUP_ROUTER,
            gguf.MODEL_TENSOR.LAUREL_L,
            gguf.MODEL_TENSOR.LAUREL_R,
        )
    ):
        if model.ftype in (gguf.LlamaFileType.MOSTLY_TQ1_0, gguf.LlamaFileType.MOSTLY_TQ2_0):
            data_qtype = GGMLQuantizationType.F16

    if isinstance(data_qtype, bool):
        if model.ftype == gguf.LlamaFileType.ALL_F32:
            data_qtype = GGMLQuantizationType.F32
        elif model.ftype == gguf.LlamaFileType.MOSTLY_F16:
            data_qtype = GGMLQuantizationType.F16
        elif model.ftype == gguf.LlamaFileType.MOSTLY_BF16:
            data_qtype = GGMLQuantizationType.BF16
        elif model.ftype == gguf.LlamaFileType.MOSTLY_Q8_0:
            data_qtype = GGMLQuantizationType.Q8_0
        elif model.ftype == gguf.LlamaFileType.MOSTLY_TQ1_0:
            data_qtype = GGMLQuantizationType.TQ1_0
        elif model.ftype == gguf.LlamaFileType.MOSTLY_TQ2_0:
            data_qtype = GGMLQuantizationType.TQ2_0
        else:
            raise ValueError(f"Unknown file type: {model.ftype.name}")

    return data_qtype


def patch_fp8_block_scales(model: ModelBase) -> None:
    """Reshape block-wise fp8 scales into the layout dequant_simple() expects.

    Qwen-style fp8 checkpoints store weight_scale_inv as [out/bs, in/bs] for 2D weights
    (bs=128) while the quantization config has no weight_block_size, so dequant_simple()
    cannot infer the block layout and the broadcast fails. Wrapping the scale loaders to
    return [S0, 1, S1, 1] makes dequant_simple take its pre-shaped (ModelOpt) path, which
    derives block_size = [out/S0, in/S1] and produces the same f32 values.

    Must run before dequant_model(), which captures the loaders into its lambdas.
    """
    quant_config = model.hparams.get("quantization_config") or {}
    if not isinstance(quant_config, dict):
        return
    if quant_config.get("quant_method") not in ("fp8", "bsgemm-moe", "mxfp8"):
        return
    if quant_config.get("weight_block_size") is not None:
        return  # the conversion package already knows the block layout

    patched = 0
    for scale_name in list(model.model_tensors.keys()):
        if not scale_name.endswith("_scale_inv"):
            continue
        weight_name = scale_name.removesuffix("_scale_inv")
        if weight_name not in model.model_tensors:
            continue
        try:
            w = model.model_tensors[weight_name]()
            s = model.model_tensors[scale_name]()
            wshape = tuple(int(x) for x in w.shape)
            sshape = tuple(int(x) for x in s.shape)
        except Exception:  # noqa: BLE001
            continue
        # only true 2D block scales of 2D weights: both scale dims strictly smaller
        # than the weight dims and divisible (per-tensor/per-channel scales are left alone)
        if len(wshape) != 2 or len(sshape) != 2:
            continue
        if sshape[0] >= wshape[0] or sshape[1] >= wshape[1]:
            continue
        if wshape[0] % sshape[0] != 0 or wshape[1] % sshape[1] != 0:
            continue

        inner = model.model_tensors[scale_name]

        def make_loader(inner=inner):
            def load():
                s = inner()
                sh = tuple(int(x) for x in s.shape)
                if len(sh) == 2:
                    return s.reshape(sh[0], 1, sh[1], 1)
                return s
            return load

        model.model_tensors[scale_name] = make_loader()
        patched += 1

    if patched:
        logger.info("patched %d block-wise fp8 scale tensors into the pre-shaped layout", patched)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stream an FP8 safetensors model + PEFT LoRA adapter into a single quantized GGUF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("model", type=Path, help="directory with the fp8/mixed safetensors checkpoint")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output quantized .gguf path")
    ap.add_argument("-t", "--type", dest="ftype", required=True,
                    help="quantization type (llama-quantize ftype names, e.g. Q4_K_M, IQ4_XS, Q8_0)")
    ap.add_argument("-l", "--lora-dir", type=Path, default=None,
                    help="LoRA adapter directory: vanilla PEFT or unsloth format "
                         "(adapter_config.json + adapter_model.safetensors; unsloth adapters with "
                         "fused MoE expert LoRA are merged per expert on the fly)")
    ap.add_argument("--imatrix", type=Path, default=None, help="importance matrix file (gguf), as llama-quantize --imatrix")
    ap.add_argument("--tensor-type", action="append", default=[], metavar="NAME=TYPE",
                    help="quantize tensors matching NAME (regex) to TYPE; repeatable")
    ap.add_argument("--tensor-type-file", action="append", default=[], metavar="FILE",
                    help="file with NAME=TYPE tokens (space/newline separated); repeatable")
    ap.add_argument("--prune-layers", default=None, metavar="L0,L1,...", help="comma-separated layer indices to prune")
    ap.add_argument("--pure", action="store_true", help="disable k-quant mixtures, quantize all tensors to the same type")
    ap.add_argument("--output-tensor-type", default=None, metavar="TYPE", help="ggml type for output.weight")
    ap.add_argument("--token-embedding-type", default=None, metavar="TYPE", help="ggml type for token embeddings")
    ap.add_argument("--no-quantize-output", action="store_true", help="leave output.weight unquantized")
    ap.add_argument("-j", "--threads", type=int, default=0, help="quantization CPU threads (0 = all cores)")
    ap.add_argument("--max-buffer-size", type=int, default=2048, metavar="MIB",
                    help="max bytes of tensor rows kept in memory while quantizing one tensor "
                         "(memory knob only; the emitted bytes do not depend on it)")
    ap.add_argument("--intermediate", choices=["f16", "bf16"], default="f16",
                    help="intermediate dtype mirroring convert_hf_to_gguf --outtype (f16 = classic default)")
    ap.add_argument("--model-name", default=None, help="general.name override, as convert_hf_to_gguf --model-name")
    ap.add_argument("--worker-bin", default=None, help="path to the llama-fp8-merge-quantize worker binary")
    ap.add_argument("--torch-threads", type=int, default=min(16, os.cpu_count() or 8),
                    help="torch CPU threads for the LoRA merge (must match the classic pipeline for bit parity)")
    ap.add_argument("--eager-manifest", action="store_true",
                    help="materialize every tensor during the manifest pass (for models whose modify_tensors needs data)")
    ap.add_argument("--dry-run", action="store_true", help="resolve types and print the plan, write nothing")
    ap.add_argument("--verbose", action="store_true", help="debug logging")
    return ap.parse_args()


def parse_tensor_type_tokens(tokens: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"malformed tensor type '{tok}', expected NAME=TYPE")
        name, _, typ = tok.partition("=")
        if not name or not typ:
            raise ValueError(f"malformed tensor type '{tok}', expected NAME=TYPE")
        out.append((name.lower(), typ))
    return out


def read_tensor_type_file(path: Path) -> list[tuple[str, str]]:
    return parse_tensor_type_tokens(path.read_text(encoding="utf-8").split())


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(message)s", stream=sys.stderr)

    torch.set_num_threads(args.torch_threads)

    dir_model: Path = args.model
    if not dir_model.is_dir():
        logger.error("model directory not found: %s", dir_model)
        return 1

    # ---- model class + instance (same construction as convert_hf_to_gguf.py, TEXT mode) ----
    hparams = ModelBase.load_hparams(dir_model, False)
    model_architecture = get_model_architecture(hparams, ModelType.TEXT)
    logger.info("model architecture: %s", model_architecture)
    try:
        model_class = get_model_class(model_architecture, mmproj=False)
    except NotImplementedError:
        logger.error("model %s is not supported", model_architecture)
        return 1

    ftype_enum = gguf.LlamaFileType.MOSTLY_BF16 if args.intermediate == "bf16" else gguf.LlamaFileType.MOSTLY_F16
    model = model_class(dir_model, ftype_enum, fname_out=args.output, hparams=hparams, model_name=args.model_name)

    # ---- fp8 block-scale fixup (must run before dequant_model(), which captures the loaders) ----
    patch_fp8_block_scales(model)

    # ---- LoRA ----
    lora_map: dict[str, LoraWeight] = {}
    fused_map: dict[str, dict[str, FusedExpertStack]] = {}
    if args.lora_dir is not None:
        hp_dims = model.hparams
        model_dims = {
            "hidden": int(hp_dims.get("hidden_size") or 0),
            "moe_intermediate": int(hp_dims.get("moe_intermediate_size") or 0),
            "num_experts": int(hp_dims.get("n_routed_experts") or hp_dims.get("num_local_experts") or 0),
        }
        bundle = load_lora_adapter(args.lora_dir, model_dims=model_dims)
        lora_map, fused_map = bundle.regular, bundle.fused
    else:
        logger.info("no --lora-dir given: converting the base model without merging")

    # ---- prune layers ----
    prune_layers: list[int] = []
    if args.prune_layers:
        for tok in args.prune_layers.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                v = int(tok)
            except ValueError:
                logger.error("invalid layer id '%s'", tok)
                return 1
            if v < 0:
                logger.error("invalid layer id '%s'", tok)
                return 1
            prune_layers.append(v)
        prune_layers = sorted(set(prune_layers))

    # ---- tensor-type overrides ----
    tt_tokens = parse_tensor_type_tokens(args.tensor_type)
    for f in args.tensor_type_file:
        tt_tokens += read_tensor_type_file(Path(f))

    # ---- dequantization + fusion setup (same order as ModelBase.prepare_tensors); runs before
    #      the manifest so modify_tensors() only sees post-dequant names: quant aux tensors
    #      (fp8 scales, gptq weights, ...) are consumed here, and models that buffer tensors
    #      inside modify_tensors() (stacked MoE experts) would otherwise see them ----
    if any(n.endswith((".k_scale", ".v_scale")) for n in model.model_tensors):
        logger.error("models with KV cache scales (.k_scale/.v_scale) are not supported by the streaming writer")
        return 1
    model._prepare_fp8_e4m3_tensors()  # no-op unless the fp8 source is preserved
    model.dequant_model()
    model.prepare_gate_up_fusion()
    model.prepare_qkv_fusion()

    # ---- manifest pass: the safetensors loaders are still lazy, so this reads no weight bytes ----
    t0 = time.time()
    entries, n_blk_after_prune = build_manifest(model, prune_layers, args.eager_manifest)
    logger.info("manifest: %d source tensors in %.1fs", len(entries), time.time() - t0)

    # flatten to worker slots, then order them like llama_model_loader::weights_map
    # (blk number, name), which is the order llama-quantize writes its output tensors in
    flat: list[tuple[int, OutputTensor]] = []
    for e_idx, e in enumerate(entries):
        for o in e.outputs:
            if not o.pruned:
                flat.append((e_idx, o))
    if not flat:
        logger.error("no tensors to write after pruning")
        return 1
    flat.sort(key=lambda eo: weight_name_key(eo[1].name))

    # ---- worker init: type resolution ----
    worker_bin = find_worker_binary(args.worker_bin)
    hp = model.hparams
    n_head = int(hp.get("num_attention_heads") or hp.get("num_heads") or 1)
    n_head_kv = int(hp.get("num_key_value_heads") or n_head)
    # the resolver's expert-count rules must see what the converter writes to the GGUF
    # metadata (e.g. glm5-next: add_expert_count(n_routed_experts)); fall back to the
    # stacked expert tensors when the config key is not in this list
    n_expert = int(hp.get("num_experts") or hp.get("num_local_experts") or hp.get("n_routed_experts") or 0)
    if n_expert == 0:
        n_expert = expert_count_from_entries(entries)
    hidden = int(hp.get("hidden_size") or 0)
    head_dim = int(hp.get("head_dim") or (hidden // n_head if n_head else 0))
    arch_name = gguf.MODEL_ARCH_NAMES[model.model_arch]

    manifest: list[str] = ["INIT"]
    manifest.append("MODEL {} {} {} {} {} {} {} {} {}".format(
        arch_name, model.block_count, hidden, int(hp.get("intermediate_size") or hp.get("ffn_dim") or 0),
        n_head, n_head_kv, n_expert, head_dim, head_dim))
    manifest.append("PARAMS ftype={} pure={} output_tensor_type={} token_embedding_type={} "
                    "quantize_output_tensor={} max_buf_size={} nthread={}".format(
        args.ftype,
        1 if args.pure else 0,
        args.output_tensor_type or "-",
        args.token_embedding_type or "-",
        0 if args.no_quantize_output else 1,
        args.max_buffer_size * 1024 * 1024,
        args.threads,
    ))
    if args.imatrix is not None:
        manifest.append("IMATRIX " + str(args.imatrix))
    for name, typ in tt_tokens:
        manifest.append(f"TT {name} {typ}")
    for _, o in flat:
        ne = list(reversed(o.shape))  # torch order -> ggml order
        manifest.append("T {} {} {} {} {}".format(o.remapped_name, o.imatrix_name, o.itype.name, len(ne), " ".join(map(str, ne))))
    manifest.append("END")

    worker = Worker(worker_bin)
    try:
        plan = worker.init(manifest)
    except RuntimeError as e:
        logger.error("worker init failed: %s", e)
        worker.close()
        return 1

    if plan["n_tensors"] != len(flat):
        logger.error("worker resolved %d types, expected %d tensors", plan["n_tensors"], len(flat))
        worker.close()
        return 1
    for i, (_, o) in enumerate(flat):
        p = plan["tensors"][i]
        if p["name"] != o.remapped_name:
            logger.error("worker plan mismatch at %d: %s != %s", i, p["name"], o.remapped_name)
            worker.close()
            return 1
        o.idx = p["idx"]
        o.target_type = p["target_type"]
        o.nbytes = p["nbytes"]
        o.row_bytes = p["row_bytes"]
    total_bytes = sum(o.nbytes for _, o in flat)
    logger.info("worker plan: %d tensors, ftype=%d (%s), imatrix entries=%d chunks=%d, output ~%.2f MiB",
                len(flat), plan["ftype_int"], args.ftype, plan["imatrix_entries"], plan["imatrix_chunks"],
                total_bytes / 1024 / 1024)

    if args.dry_run:
        for _, o in flat:
            logger.info("  %-44s %-6s -> %s  %.2f MiB", o.remapped_name, o.itype.name, o.target_type, o.nbytes / 1024 / 1024)
        worker.close()
        return 0

    # ---- GGUF assembly: tensor infos first (prepare_metadata counts parameters from them) ----
    writer = model.gguf_writer

    def four_dim(shape: tuple[int, ...]) -> tuple[int, ...]:
        # the C gguf writer always stores 4 dimensions; gguf-py stores len(shape),
        # so pad with leading 1s to keep the tensor-info section byte-identical
        return (1,) * (4 - len(shape)) + shape

    for _, o in flat:
        try:
            target = GGMLQuantizationType.__members__[o.target_type.upper()]
        except KeyError:
            raise RuntimeError(f"{o.name}: unknown target type '{o.target_type}' reported by the worker")
        if target in NON_QUANT_TYPES:
            writer.add_tensor_info(o.remapped_name, four_dim(o.shape), NP_DTYPES[target], o.nbytes, raw_dtype=target)
        else:
            # quantized target: the writer turns the packed byte shape back into the
            # logical shape (quant_shape_from_byte_shape), like llama-quantize's ggml tensors
            packed = four_dim(o.shape)[:-1] + (o.row_bytes,)
            writer.add_tensor_info(o.remapped_name, packed, np.uint8, o.nbytes, raw_dtype=target)

    model.prepare_metadata(vocab_only=False)

    # llama-quantize copies the input file's KV verbatim, so general.size_label describes
    # the model convert_hf_to_gguf saw: unpruned. prepare_metadata counted the pruned
    # tensor infos added above. Restore the unpruned label when it was computed here
    # (a label parsed from the model name or overridden stays untouched).
    if prune_layers:
        kv = writer.kv_data[0]
        cur = kv.get(gguf.Keys.General.SIZE_LABEL)
        computed_label = size_label_for(entries, with_pruned=False)
        if cur is not None and computed_label is not None and cur.value == computed_label:
            full_label = size_label_for(entries, with_pruned=True)
            if full_label is not None and full_label != computed_label:
                kv[gguf.Keys.General.SIZE_LABEL] = gguf.GGUFValue(value=full_label, type=gguf.GGUFValueType.STRING)

    # The llama-quantize C writer re-appends general.quantization_version and
    # general.file_type at the end of the KV section (gguf_set_val_* removes the
    # existing entry, then appends), before the imatrix KV overrides and the
    # pruned block count. Reproduce that order: drop the entries prepare_metadata
    # inserted, then re-add them in the C writer's order.
    kv = writer.kv_data[0]
    kv.pop("general.quantization_version", None)
    kv.pop("general.file_type", None)
    if prune_layers:
        kv.pop(f"{writer.arch}.block_count", None)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(plan["ftype_int"])
    if args.imatrix is not None:
        writer.add_string("quantize.imatrix.file", Path(args.imatrix).name)
        if plan["imatrix_dataset"]:
            writer.add_string("quantize.imatrix.dataset", Path(plan["imatrix_dataset"]).name)
        writer.add_uint32("quantize.imatrix.entries_count", plan["imatrix_entries"])
        if plan["imatrix_chunks"] > 0:
            writer.add_uint32("quantize.imatrix.chunks_count", plan["imatrix_chunks"])
    if prune_layers:
        writer.add_block_count(n_blk_after_prune)

    # ---- disk guard (after prepare_metadata: it may templatize fname_out) ----
    out_path = Path(model.fname_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_path.parent if str(out_path.parent) else Path(".")).free
    if free < total_bytes * 1.15 + 512 * 1024 * 1024:
        logger.error("not enough disk space for %s: need ~%.2f GiB, free %.2f GiB. "
                     "Free up space (or write the output to a roomier filesystem) and re-run.",
                     out_path, (total_bytes * 1.15) / 2**30, free / 2**30)
        worker.close()
        return 1

    writer.write_header_to_file(path=out_path)
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # ---- streaming pass: load -> bf16 mirror -> merge -> cast -> quantize -> write ----
    # weights are re-fetched from the (post-dequantization) loaders one source tensor at a
    # time, so only a single weight lives in RAM per group step; the merged outputs a group
    # yields stay cached until written. Tensors that are not in model_tensors
    # (generate_extra_tensors, e.g. rope_freqs) are small by construction and materialized once
    t0 = time.time()
    n_written = 0
    written_bytes = 0
    pending = Counter(e_idx for e_idx, _ in flat)
    cache: dict[int, dict[str, torch.Tensor]] = {}

    needed_extra = {src.name for e_idx, _ in flat for src in (entries[e_idx].group or [entries[e_idx]])
                    if src.name not in model.model_tensors}
    extras: dict[str, torch.Tensor] = {}
    if needed_extra:
        for name, t in model.generate_extra_tensors():
            if name in needed_extra:
                extras[name] = t if isinstance(t, torch.Tensor) else LazyTorchTensor.to_eager(t)

    try:
        for e_idx, o in flat:
            if e_idx not in cache:
                e = entries[e_idx]
                # feed the whole group in order: entries whose modify_tensors() buffered data
                # (stacked experts) yield nothing on their own, their contribution lands in
                # the outputs of the entry that completes the buffer
                merged: dict[str, torch.Tensor] = {}
                for src in (e.group or [e]):
                    loader = model.model_tensors.get(src.name)
                    if loader is not None:
                        t = loader()
                        data = t if isinstance(t, torch.Tensor) else LazyTorchTensor.to_eager(t)
                    else:
                        data = extras[src.name]
                    # mirror the staged pipeline: the on-disk merged checkpoint is bf16
                    data = data.to(torch.bfloat16)
                    key = src.name
                    key_mod = key[:-len(".weight")] if key.endswith(".weight") else (key[:-len(".bias")] if key.endswith(".bias") else key)
                    lw = lora_map.get(key_mod)
                    if lw is not None:
                        data = merge_lora_weight(data, lw)
                    else:
                        fe = match_fused_expert(fused_map, key_mod)
                        if fe is not None:
                            data = merge_fused_expert_weight(data, *fe)
                    # convert_hf_to_gguf: "convert any unsupported data types to float32"
                    if data.dtype not in (torch.float16, torch.float32):
                        data = data.to(torch.float32)
                    for new_name, new_data in model.modify_tensors(data, src.name, src.bid):
                        merged[new_name] = new_data
                cache[e_idx] = merged

            d2 = cache[e_idx][o.name]

            if o.itype == GGMLQuantizationType.F32:
                arr = d2.to(torch.float32)
                raw = arr.numpy().tobytes()
                dtype_name = "F32"
            elif o.itype == GGMLQuantizationType.F16:
                arr = d2.to(torch.float32).to(torch.float16)
                raw = arr.numpy().tobytes()
                dtype_name = "F16"
            elif o.itype == GGMLQuantizationType.BF16:
                arr = d2.to(torch.float32).to(torch.bfloat16)
                # .to() preserves strides and the bit-cast view needs stride(-1) == 1
                raw = arr.contiguous().view(torch.uint8).numpy().tobytes()
                dtype_name = "BF16"
            else:
                raise RuntimeError(f"{o.name}: unexpected intermediate type {o.itype}")

            expect = int(np.prod(o.shape)) * arr.element_size()
            if len(raw) != expect:
                raise RuntimeError(f"{o.name}: produced {len(raw)} bytes, expected {expect}")

            ttype, qbytes = worker.quant(o.idx, dtype_name, raw)
            if ttype != o.target_type:
                raise RuntimeError(f"{o.name}: worker returned type {ttype}, plan says {o.target_type}")
            writer.write_tensor_data(np.frombuffer(qbytes, dtype=np.uint8))

            n_written += 1
            written_bytes += len(qbytes)
            pending[e_idx] -= 1
            if pending[e_idx] == 0:
                del cache[e_idx]
            logger.info("[%4d/%4d] %-44s - [%s], %s -> %s, %.2f MiB -> %.2f MiB",
                        n_written, len(flat), o.remapped_name,
                        ", ".join(map(str, o.shape)), dtype_name, ttype,
                        len(raw) / 1024 / 1024, len(qbytes) / 1024 / 1024)
    finally:
        writer.flush()
        writer.close()
        worker.close()

    dt = time.time() - t0
    logger.info("wrote %d tensors (%.2f MiB) in %.1fs -> %s", n_written, written_bytes / 1024 / 1024, dt, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())