#!/usr/bin/env python3
"""On-the-fly FP8 + LoRA merge -> quantized GGUF, streamed in a single pass.

Takes an FP8 (or mixed precision) safetensors directory + a PEFT LoRA adapter directory,
merges the adapter into the dequantized weights tensor by tensor (never loading the full
model into RAM), requantizes each merged tensor to the target ggml types and writes the
result directly into one quantized GGUF. No fp16/q8 intermediate ever touches disk.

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


class ShapeProxy:
    """Duck-typed tensor stand-in carrying only shape/dtype, for the zero-I/O manifest pass.

    modify_tensors() of most dense models only maps names; a few (packed MoE experts) slice
    or permute the data. This proxy emulates the shape-level ops so the manifest can be
    built without reading weight bytes; anything it cannot emulate raises and the caller
    falls back to materializing the real tensor.
    """

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
        self._shape = tuple(int(s) for s in shape)
        self.dtype = dtype

    @property
    def shape(self) -> torch.Size:
        return torch.Size(self._shape)

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def dim(self) -> int:
        return len(self._shape)

    def numel(self) -> int:
        n = 1
        for s in self._shape:
            n *= s
        return n

    def __len__(self) -> int:
        return self._shape[0] if self._shape else 0

    def contiguous(self) -> "ShapeProxy":
        return self

    def clone(self) -> "ShapeProxy":
        return self

    def detach(self) -> "ShapeProxy":
        return self

    def float(self) -> "ShapeProxy":
        return ShapeProxy(self._shape, torch.float32)

    def half(self) -> "ShapeProxy":
        return ShapeProxy(self._shape, torch.float16)

    def to(self, *args: Any, **kwargs: Any) -> "ShapeProxy":
        dtype = kwargs.get("dtype")
        if dtype is None:
            for a in args:
                if isinstance(a, torch.dtype):
                    dtype = a
        return ShapeProxy(self._shape, dtype if dtype is not None else self.dtype)

    @property
    def T(self) -> "ShapeProxy":
        return ShapeProxy(tuple(reversed(self._shape)), self.dtype)

    def permute(self, *dims: int) -> "ShapeProxy":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        return ShapeProxy(tuple(self._shape[d] for d in dims), self.dtype)

    def transpose(self, d0: int, d1: int) -> "ShapeProxy":
        shape = list(self._shape)
        shape[d0], shape[d1] = shape[d1], shape[d0]
        return ShapeProxy(tuple(shape), self.dtype)

    def unsqueeze(self, dim: int) -> "ShapeProxy":
        shape = list(self._shape)
        shape.insert(dim if dim >= 0 else dim + len(shape) + 1, 1)
        return ShapeProxy(tuple(shape), self.dtype)

    def squeeze(self) -> "ShapeProxy":
        return ShapeProxy(tuple(s for s in self._shape if s != 1), self.dtype)

    def view(self, *shape: Any) -> "ShapeProxy":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return ShapeProxy(tuple(shape), self.dtype)

    reshape = view

    def __getitem__(self, idx: Any) -> "ShapeProxy":
        if not isinstance(idx, tuple):
            idx = (idx,)
        n_ellipsis = sum(1 for i in idx if i is Ellipsis)
        if n_ellipsis > 1:
            raise IndexError("only one Ellipsis allowed")
        if n_ellipsis == 1:
            n_spec = len(idx) - 1
            if n_spec > len(self._shape):
                raise IndexError("too many indices for tensor")
            keep = len(self._shape) - n_spec
            expanded: list[Any] = []
            for i in idx:
                if i is Ellipsis:
                    expanded.extend([slice(None)] * keep)
                else:
                    expanded.append(i)
            idx = tuple(expanded)
        shape: list[int] = []
        for s, ix in zip(self._shape, idx):
            if isinstance(ix, int):
                continue  # indexed dim drops
            if isinstance(ix, slice):
                shape.append(len(range(*ix.indices(s))))
            else:
                raise TypeError(f"unsupported index type {type(ix)}")
        shape.extend(self._shape[len(idx):])  # remaining dims are kept
        return ShapeProxy(tuple(shape), self.dtype)

    def numpy(self) -> np.ndarray:
        raise RuntimeError("ShapeProxy carries no data")


# ---------------------------------------------------------------------------
# LoRA adapter
# ---------------------------------------------------------------------------

@dataclass
class LoraWeight:
    A: torch.Tensor
    B: torch.Tensor
    scaling: float
    dtype: torch.dtype


def load_lora_adapter(dir_lora: Path) -> dict[str, LoraWeight]:
    """Load a PEFT adapter directory into {normalized module path: LoraWeight}."""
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

    st_path = dir_lora / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"no adapter_model.safetensors in {dir_lora} (only safetensors adapters are supported)")
    from safetensors.torch import load_file
    tensors = load_file(str(st_path), device="cpu")

    key_re = re.compile(r"^(?:base_model\.)?model\.(?P<module>.+)\.lora_(?P<ab>[AB])\.(?P<adapter>[^.]+)\.(?:weight|bias)$")
    grouped: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for key, t in tensors.items():
        m = key_re.match(key)
        if not m:
            logger.warning("ignoring unexpected adapter tensor %s", key)
            continue
        if key.endswith(".bias"):
            raise NotImplementedError("lora bias tensors are not supported by this pipeline")
        grouped.setdefault((m.group("module"), m.group("adapter")), {})[m.group("ab")] = t

    adapters = {a for (_, a) in grouped}
    if len(adapters) > 1:
        raise ValueError(f"adapter directory contains multiple adapters: {sorted(adapters)}; use a single-adapter save")
    if not adapters:
        raise ValueError(f"no LoRA tensors found in {st_path}")
    adapter = "default" if "default" in adapters else next(iter(adapters))

    result: dict[str, LoraWeight] = {}
    for (module, ad), parts in grouped.items():
        if ad != adapter:
            continue
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"incomplete LoRA pair for module {module}")
        A, B = parts["A"], parts["B"]
        if A.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"adapter dtype {A.dtype} for {module}: expected bf16/fp16 (or fp32)")
        # per-module rank/alpha, same resolution as peft (tuners/lora/model.py)
        r_key = get_pattern_key(rank_pattern.keys(), module)
        r = int(rank_pattern.get(r_key, r0))
        a_key = get_pattern_key(alpha_pattern.keys(), module)
        alpha = float(alpha_pattern.get(a_key, alpha0))
        scaling = alpha / math.sqrt(r) if use_rslora else alpha / r
        result[norm_module_name(module)] = LoraWeight(A=A, B=B, scaling=scaling, dtype=A.dtype)

    if not result:
        raise ValueError(f"adapter '{adapter}' has no usable modules in {dir_lora}")
    logger.info("loaded LoRA adapter '%s': %d modules, r=%d alpha=%g rslora=%s dtype=%s",
                adapter, len(result), r0, alpha0, use_rslora, next(iter(result.values())).dtype)
    return result


def merge_lora_weight(w: torch.Tensor, lw: LoraWeight) -> torch.Tensor:
    """Apply one LoRA delta, replicating peft's LoraLayer.merge() + get_delta_weight() op for op.

    peft on CPU with (b)float16 adapters: cast A and B to float32, delta = B @ A, scale it
    in place, cast back to the adapter dtype, then base_weight.data += delta. The base weight
    keeps its own dtype; the in-place add mirrors peft exactly (same torch op, same inputs,
    same thread count -> same bits).
    """
    if lw.dtype in (torch.float16, torch.bfloat16):
        A, B = lw.A.float(), lw.B.float()
    else:
        A, B = lw.A, lw.B
    delta = B @ A  # fan_in_fan_out adapters are rejected by the loader
    delta.mul_(lw.scaling)
    if lw.dtype in (torch.float16, torch.bfloat16):
        delta = delta.to(lw.dtype)
    w += delta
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
        (payload_len,) = struct.unpack("<I", self._readn(4))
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
        header = f"QUANT {idx} {dtype_name} {len(data)}\n".encode("utf-8")
        self._in.write(struct.pack("<I", len(header) + len(data)))
        self._in.write(header)
        self._in.write(data)
        self._in.flush()

        (payload_len,) = struct.unpack("<I", self._readn(4))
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
            self._in.write(struct.pack("<I", len("QUIT\n")))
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


def build_manifest(model: ModelBase, prune_layers: list[int], eager: bool) -> tuple[list[SourceEntry], int]:
    """Phase 1: enumerate tensors and resolve names/shapes/intermediate types.

    Runs BEFORE dequant_model(): the safetensors loaders are still lazy meta tensors, so
    nothing but metadata is read. modify_tensors() runs against a ShapeProxy; models whose
    modify_tensors() needs real data fall back to materializing that single tensor.

    Tensors that cannot be name-mapped (fp8 scales, gptq aux tensors, ...) are skipped:
    dequant_model() consumes exactly those, and map_tensor_name() rejects the rest, so the
    manifest ends up with the same source set the streaming phase will write.
    """
    items = list(chain(model.generate_extra_tensors(), model.get_tensors()))
    entries: list[SourceEntry] = []
    pending: list[OutputTensor] = []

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
            proxy = ShapeProxy(shape, dtype)
            try:
                mapped_tensors = list(model.modify_tensors(proxy, name, bid))
            except ValueError as e:
                if "can not map tensor" not in str(e).lower():
                    raise
                logger.debug("manifest: skipping unmappable tensor %s", name)
                continue
            except Exception as e:  # noqa: BLE001 - any op the proxy cannot emulate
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
                    help="PEFT adapter directory (adapter_config.json + adapter_model.safetensors)")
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
    if args.lora_dir is not None:
        lora_map = load_lora_adapter(args.lora_dir)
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

    # ---- manifest pass FIRST: the safetensors loaders are still lazy meta tensors here, so
    #      this reads no weight bytes; dequantization runs after it ----
    t0 = time.time()
    entries, n_blk_after_prune = build_manifest(model, prune_layers, args.eager_manifest)
    logger.info("manifest: %d source tensors in %.1fs", len(entries), time.time() - t0)

    # ---- dequantization + fusion setup (same order as ModelBase.prepare_tensors) ----
    if any(n.endswith((".k_scale", ".v_scale")) for n in model.model_tensors):
        logger.error("models with KV cache scales (.k_scale/.v_scale) are not supported by the streaming writer")
        return 1
    model._prepare_fp8_e4m3_tensors()  # no-op unless the fp8 source is preserved
    model.dequant_model()
    model.prepare_gate_up_fusion()
    model.prepare_qkv_fusion()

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
    n_expert = int(hp.get("num_experts") or hp.get("num_local_experts") or 0)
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
    # weights are re-fetched from the (post-dequantization) loaders one tensor at a time, so
    # only a single weight lives in RAM at any moment; tensors that are not in model_tensors
    # (generate_extra_tensors, e.g. rope_freqs) are small by construction and materialized once
    t0 = time.time()
    n_written = 0
    written_bytes = 0
    pending = Counter(e_idx for e_idx, _ in flat)
    cache: dict[int, dict[str, torch.Tensor]] = {}

    needed_extra = {entries[i].name for i in {e_idx for e_idx, _ in flat}
                    if entries[i].name not in model.model_tensors}
    extras: dict[str, torch.Tensor] = {}
    if needed_extra:
        for name, t in model.generate_extra_tensors():
            if name in needed_extra:
                extras[name] = t if isinstance(t, torch.Tensor) else LazyTorchTensor.to_eager(t)

    try:
        for e_idx, o in flat:
            if e_idx not in cache:
                e = entries[e_idx]
                loader = model.model_tensors.get(e.name)
                if loader is not None:
                    t = loader()
                    data = t if isinstance(t, torch.Tensor) else LazyTorchTensor.to_eager(t)
                else:
                    data = extras[e.name]
                # mirror the staged pipeline: the on-disk merged checkpoint is bf16
                data = data.to(torch.bfloat16)
                key = e.name
                key_mod = key[:-len(".weight")] if key.endswith(".weight") else (key[:-len(".bias")] if key.endswith(".bias") else key)
                lw = lora_map.get(key_mod)
                if lw is not None:
                    data = merge_lora_weight(data, lw)
                # convert_hf_to_gguf: "convert any unsupported data types to float32"
                if data.dtype not in (torch.float16, torch.float32):
                    data = data.to(torch.float32)
                cache[e_idx] = dict(model.modify_tensors(data, e.name, e.bid))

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
                raw = arr.view(torch.uint8).numpy().tobytes()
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