#!/usr/bin/env python3
"""Classic staged pipeline for unsloth-format LoRA adapters, used as the parity reference.

Same four steps as classic_stage.py (dequant bf16 -> merge -> convert_hf_to_gguf f16 ->
llama-quantize), but the merge step cannot use a full transformers model class: unsloth
adapters key their fused expert LoRA on 3-D expert parameters (gate_up_proj / down_proj)
that only the unsloth-packed model exposes, and their target_modules regex is written for
the text-model module names (no `language_model.` segment).

Instead the merge builds a minimal module tree holding exactly the adapter-targeted
modules with the real names and shapes:

  - regular targets as nn.Linear (merged by peft's lora.Linear, the same code path the
    vanilla adapter uses),
  - fused expert owners as a plain module registering gate_up_proj first and down_proj
    second (the transformers registration order), so peft's target_parameters injection
    nests the ParamWrappers exactly like the trained model: down_proj outer at the owner
    path, gate_up_proj inner under `.base_layer`. The base weights are filled from the
    checkpoint by concatenating gate+up per expert (gate rows first, like the fused
    parameter and the GGUF stacking) and stacking the per-expert down tensors.

The merge arithmetic is then real peft (PeftModel.merge_and_unload -> ParamWrapper.merge
einsum / lora.Linear.merge), and the merged fused weights are split back into per-expert
checkpoint tensors before convert + quantize. Everything else streams through unchanged
from the dequantized base dir.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = SCRIPTS_DIR.parent
REPO_ROOT = EXAMPLES_DIR.parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "gguf-py"), str(EXAMPLES_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from classic_stage import (check_disk, check_ram, copy_non_weight_files, human,
                           step_convert, step_dequant, step_quantize)
from fp8_merge_quantize import load_lora_adapter  # noqa: F401  (sys.path above)

log = __import__("logging").getLogger("classic-unsloth")


class TreeModel(nn.Module):
    """Bare module tree holding exactly the adapter-targeted modules.

    prepare_inputs_for_generation is never called; PeftModelForCausalLM.__init__ only
    grabs a reference to it because the saved adapter has task_type CAUSAL_LM.
    """

    def prepare_inputs_for_generation(self, *args, **kwargs):
        raise NotImplementedError("generation is not supported on the merge tree")


class ExpertsModule(nn.Module):
    """Holds the fused expert parameters in the transformers registration order."""

    def __init__(self, gate_up_shape: tuple[int, int, int], down_shape: tuple[int, int, int]):
        super().__init__()
        # gate_up_proj registered first -> peft nests its ParamWrapper innermost
        self.gate_up_proj = nn.Parameter(torch.empty(gate_up_shape, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(down_shape, dtype=torch.bfloat16))


def _setattr_path(root: nn.Module, path: str, leaf: nn.Module) -> None:
    """setattr a module at a dotted path under root, creating nn.Module containers."""
    parts = path.split(".")
    obj = root
    for part in parts[:-1]:
        nxt = getattr(obj, part, None)
        if nxt is None:
            nxt = nn.Module()
            setattr(obj, part, nxt)
        obj = nxt
    setattr(obj, parts[-1], leaf)


def step_merge_tree(base_dir: Path, lora_dir: Path, merged_dir: Path, torch_threads: int) -> None:
    """Minimal-tree real-peft merge of an unsloth adapter -> bf16 merged checkpoint dir."""
    check_ram(4 * 2**30, "tree merge step")
    check_disk(merged_dir.parent, 2 * 2**30, f"merged checkpoint in {merged_dir}")

    torch.set_num_threads(torch_threads)

    from peft import PeftModel

    base_tensors = load_file(str(base_dir / "model.safetensors"), device="cpu")
    hparams = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = hparams.get("text_config", hparams)
    hidden = int(tcfg["hidden_size"])
    moe_inter = int(tcfg["moe_intermediate_size"])
    n_experts = int(tcfg.get("n_routed_experts") or tcfg.get("num_local_experts") or 0)

    bundle = load_lora_adapter(lora_dir, model_dims={
        "hidden": hidden, "moe_intermediate": moe_inter, "num_experts": n_experts})

    # checkpoint name of a text-model module path: norm_module_name strips the
    # "language_model." segment from "model.language_model.layers.N...", so put it back
    def ckpt_name(module_path: str, suffix: str = ".weight") -> str:
        head, sep, rest = module_path.partition(".")
        if not sep or head != "model":
            raise KeyError(f"unexpected adapter module path {module_path}")
        return f"{head}.language_model.{rest}{suffix}"

    root = TreeModel()
    root.model = nn.Module()
    root.model.layers = nn.ModuleList()

    # regular modules: one nn.Linear per adapter-targeted module, base weight from the checkpoint
    linear_refs: dict[str, nn.Linear] = {}
    for module_path in sorted(bundle.regular):
        key = ckpt_name(module_path)
        if key not in base_tensors:
            raise KeyError(f"adapter targets {module_path} but the checkpoint has no {key}")
        w = base_tensors[key].to(torch.bfloat16)
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)  # Linear(in, out), weight (out, in)
        with torch.no_grad():
            lin.weight.copy_(w)
        _setattr_path(root, module_path, lin)
        linear_refs[module_path] = lin

    # fused expert owners: gate_up (E, 2I, H) from cat(gate, up) per expert, down (E, H, I) stacked
    experts_refs: dict[str, ExpertsModule] = {}
    for owner, stacks in sorted(bundle.fused.items()):
        gu, dn = stacks["gate_up_proj"], stacks["down_proj"]
        E = gu.num_experts
        # fused gate_up_proj is (E, 2I, H): per-expert gate (I, H) and up (I, H) concatenated
        # along rows (gate first), like the transformers parameter and the GGUF stacking
        gate_up = torch.stack([
            torch.cat([base_tensors[ckpt_name(f"{owner}.{e}.gate_proj")],
                       base_tensors[ckpt_name(f"{owner}.{e}.up_proj")]], dim=0)
            for e in range(E)
        ], dim=0).to(torch.bfloat16)
        down = torch.stack([base_tensors[ckpt_name(f"{owner}.{e}.down_proj")] for e in range(E)], dim=0).to(torch.bfloat16)
        assert tuple(gate_up.shape) == (E, gu.out_features, gu.in_features), (gate_up.shape, gu)
        assert tuple(down.shape) == (E, dn.out_features, dn.in_features), (down.shape, dn)
        mod = ExpertsModule(tuple(gate_up.shape), tuple(down.shape))
        with torch.no_grad():
            mod.gate_up_proj.copy_(gate_up)
            mod.down_proj.copy_(down)
        _setattr_path(root, owner, mod)
        experts_refs[owner] = mod

    pm = PeftModel.from_pretrained(root, str(lora_dir))
    pm = pm.merge_and_unload()

    # write the merged checkpoint: every base tensor, targeted ones replaced by the merged weights
    out: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    def put(name: str, t: torch.Tensor) -> None:
        ptr = t.data_ptr()
        if ptr in seen:  # safetensors refuses shared storage
            t = t.clone()
        seen.add(ptr)
        out[name] = t.contiguous()

    for module_path, lin in linear_refs.items():
        put(ckpt_name(module_path), lin.weight.detach().to(torch.bfloat16))
    for owner, mod in experts_refs.items():
        gu = mod.gate_up_proj.detach().to(torch.bfloat16)
        dn = mod.down_proj.detach().to(torch.bfloat16)
        half = gu.shape[1] // 2
        for e in range(gu.shape[0]):
            put(ckpt_name(f"{owner}.{e}.gate_proj"), gu[e, :half])
            put(ckpt_name(f"{owner}.{e}.up_proj"), gu[e, half:])
            put(ckpt_name(f"{owner}.{e}.down_proj"), dn[e])
    for name, t in base_tensors.items():
        if name not in out:
            put(name, t.to(torch.bfloat16))

    merged_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(merged_dir / "model.safetensors"))
    copy_non_weight_files(base_dir, merged_dir)
    n_merged = len(linear_refs) + sum(3 * mod.gate_up_proj.shape[0] for mod in experts_refs.values())
    log.info("tree merge done: %d tensors (%d merged) -> %s",
             len(out), n_merged, merged_dir / "model.safetensors")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="fp8/mixed safetensors model directory")
    ap.add_argument("-o", "--output", type=Path, required=True, help="final quantized .gguf path")
    ap.add_argument("-t", "--type", required=True, help="quantization type, as llama-quantize (e.g. Q4_K_M)")
    ap.add_argument("-l", "--lora-dir", type=Path, required=True, help="unsloth-format adapter directory")
    ap.add_argument("--imatrix", type=Path, default=None, help="importance matrix file")
    ap.add_argument("--model-name", default=None, help="general.name override (pass the same value to the hybrid run)")
    ap.add_argument("--workdir", type=Path, default=Path("/dev/shm/fp8-merge-parity-unsloth"),
                    help="scratch dir for the bf16 base and the f16 GGUF")
    ap.add_argument("--merged-dir", type=Path, default=None,
                    help="dir for the merged bf16 checkpoint (default: <output dir>/<model dir name>)")
    ap.add_argument("-j", "--threads", type=int, default=0, help="llama-quantize threads (0 = its default)")
    ap.add_argument("--torch-threads", type=int, default=min(16, __import__("os").cpu_count() or 8),
                    help="torch CPU threads for the peft merge (must match the hybrid run)")
    ap.add_argument("--keep", action="store_true", help="keep intermediates (for debugging)")
    ap.add_argument("--tensor-type", action="append", default=[], metavar="NAME=TYPE")
    ap.add_argument("--tensor-type-file", action="append", default=[], metavar="FILE")
    ap.add_argument("--prune-layers", default=None, metavar="L0,L1,...")
    ap.add_argument("--pure", action="store_true")
    ap.add_argument("--output-tensor-type", default=None, metavar="TYPE")
    ap.add_argument("--token-embedding-type", default=None, metavar="TYPE")
    ap.add_argument("--no-quantize-output", action="store_true")
    ap.add_argument("--max-buffer-size", type=int, default=0, metavar="MIB")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.time()

    # the convert/quantize steps run subprocesses with a fixed cwd; all paths must be absolute
    args.model = args.model.resolve()
    args.lora_dir = args.lora_dir.resolve()
    args.output = args.output.resolve()
    args.workdir = args.workdir.resolve()
    if args.merged_dir is not None:
        args.merged_dir = args.merged_dir.resolve()

    model_dir: Path = args.model
    if not model_dir.is_dir():
        log.error("model directory not found: %s", model_dir)
        return 1
    if not args.lora_dir.is_dir():
        log.error("lora directory not found: %s", args.lora_dir)
        return 1

    workdir: Path = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    base_dir = workdir / "base"
    f16_path = workdir / "model-f16.gguf"
    merged_dir = args.merged_dir if args.merged_dir is not None else args.output.parent / model_dir.name
    if merged_dir.resolve() == model_dir.resolve():
        log.error("merged dir %s is the source model dir; pass --merged-dir somewhere else", merged_dir)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def cleanup(p: Path) -> None:
        if not args.keep and p.exists():
            import shutil
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    try:
        t0 = time.time()
        log.info("step 1/4: dequant -> %s", base_dir)
        step_dequant(model_dir, base_dir, args.torch_threads)
        log.info("step 1 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 2/4: tree peft merge -> %s", merged_dir)
        step_merge_tree(base_dir, args.lora_dir, merged_dir, args.torch_threads)
        cleanup(base_dir)
        log.info("step 2 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 3/4: convert --outtype f16 -> %s", f16_path)
        step_convert(merged_dir, f16_path, args.model_name)
        cleanup(merged_dir)
        log.info("step 3 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 4/4: llama-quantize %s -> %s", args.type, args.output)
        step_quantize(f16_path, args.output, args)
        cleanup(f16_path)
        log.info("step 4 done in %.1fs", time.time() - t0)

        log.info("classic pipeline finished in %.1fs -> %s (%s)", time.time() - t_start,
                 args.output, human(args.output.stat().st_size))
        return 0
    except Exception as e:
        log.error("step failed: %s", e)
        log.error("intermediates kept under %s and %s", base_dir, merged_dir)
        raise


if __name__ == "__main__":
    raise SystemExit(main())