#!/usr/bin/env python3
"""Classic staged pipeline, used as the parity reference for fp8_merge_quantize.py.

Steps (each intermediate is deleted as soon as the next step consumed it, unless --keep):
  1. dequant:  fp8/mixed safetensors -> bf16 base checkpoint dir (in --workdir, default
     /dev/shm so the big intermediate never touches disk). Uses the conversion package's
     own dequant path, including the block-scale reshape from fp8_merge_quantize.py.
  2. merge:    the base dir is loaded with transformers and the PEFT adapter is merged with
     real `peft` (PeftModel.from_pretrained + merge_and_unload), then saved as a plain bf16
     safetensors checkpoint (tied lm_head.weight kept as a separate tensor, like the source
     checkpoint). The merged dir lives on disk under --merged-dir.
  3. convert:  convert_hf_to_gguf.py --outtype f16 on the merged dir -> f16 GGUF (in --workdir).
  4. quantize: build/bin/llama-quantize with the same flags the hybrid run gets.

Resource layout (4B-class model, ~17 GiB free disk, 16 GiB /dev/shm, 31 GiB RAM):
  disk peak  = merged bf16 (~8.5G) + hybrid out + classic out   (base/f16 live in shm)
  shm peak   = base bf16 (~8.5G), then f16 GGUF (~8.6G)         (never both at once)
  ram peak   = base dict during step 1, then the loaded model during step 2, then convert

The script never deletes anything outside its own --workdir/--merged-dir; when disk or RAM
is short it prints a notice and exits with code 2 instead of touching user files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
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
from safetensors.torch import save_file

import gguf
from conversion import ModelBase, ModelType, get_model_architecture, get_model_class, logger, LazyTorchTensor
from fp8_merge_quantize import patch_fp8_block_scales
from make_smoke_lora import read_safetensors_headers

logging = __import__("logging")
logging.basicConfig(level=logging.INFO, format="[classic] %(message)s", stream=sys.stderr)
log = logging.getLogger("classic")

SKIP_FILE_SUFFIXES = (".safetensors", ".bin", ".pth", ".pt", ".h5", ".msgpack")
SKIP_FILE_NAMES = ("model.safetensors.index.json",)


def human(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def check_disk(path: Path, need: int, label: str) -> None:
    path = path if path.exists() else path.parent
    free = shutil.disk_usage(path).free
    if free < need:
        log.error("OUT OF DISK SPACE (%s): need %s, %s has %s free.", label, human(need), path, human(free))
        log.error("Pausing: free up space (or point --workdir/--merged-dir/--output somewhere roomy) and re-run.")
        log.error("Nothing outside this script's own workdirs was touched.")
        sys.exit(2)


def check_ram(need: int, label: str) -> None:
    avail = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    if avail is not None and avail < need:
        log.error("NOT ENOUGH RAM (%s): need %s, %s available.", label, human(need), human(avail))
        log.error("Pausing: close other work (or use a machine with more RAM) and re-run.")
        sys.exit(2)


def copy_non_weight_files(src_dir: Path, dst_dir: Path) -> None:
    """config.json, tokenizer files, README etc. - everything the conversion step reads."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in SKIP_FILE_NAMES or p.name.endswith(SKIP_FILE_SUFFIXES):
            continue
        shutil.copy2(p, dst_dir / p.name)


def step_dequant(model_dir: Path, base_dir: Path, torch_threads: int) -> None:
    """fp8/mixed checkpoint -> bf16 base checkpoint dir (source tensor names)."""
    check_ram(12 * 2**30, "dequant step")
    check_disk(base_dir.parent, 10 * 2**30, f"base checkpoint in {base_dir}")

    torch.set_num_threads(torch_threads)
    hparams = ModelBase.load_hparams(model_dir, False)
    arch = get_model_architecture(hparams, ModelType.TEXT)
    model_class = get_model_class(arch, mmproj=False)
    model = model_class(model_dir, gguf.LlamaFileType.MOSTLY_BF16, fname_out=base_dir / "unused.gguf", hparams=hparams)

    patch_fp8_block_scales(model)
    model._prepare_fp8_e4m3_tensors()  # no-op unless the fp8 source is preserved
    model.dequant_model()

    # save under the original checkpoint names (transformers expects them, not the filtered ones)
    src_by_filtered: dict[str, str] = {}
    for src, filt in model._source_tensor_names.items():
        if filt is not None:
            if filt in src_by_filtered and src_by_filtered[filt] != src:
                log.warning("filtered name collision: %r -> %r and %r", filt, src_by_filtered[filt], src)
            src_by_filtered.setdefault(filt, src)

    base_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, data in model.get_tensors():
        real = data if isinstance(data, torch.Tensor) else LazyTorchTensor.to_eager(data)
        tensors[src_by_filtered[name]] = real.to(torch.bfloat16).contiguous()
        del real
    n_tensors = len(tensors)
    save_file(tensors, str(base_dir / "model.safetensors"))
    del tensors
    copy_non_weight_files(model_dir, base_dir)
    log.info("dequant done: %d tensors -> %s", n_tensors, base_dir / "model.safetensors")


def step_merge(base_dir: Path, lora_dir: Path, merged_dir: Path, model_dir: Path, torch_threads: int) -> None:
    """transformers load + real peft merge_and_unload -> bf16 merged checkpoint dir on disk."""
    check_ram(14 * 2**30, "merge step")
    check_disk(merged_dir.parent, 10 * 2**30, f"merged checkpoint in {merged_dir}")

    torch.set_num_threads(torch_threads)
    # deterministic init for the multimodal weights the text-only base dir does not carry
    # (they are filtered out of the merged save anyway)
    torch.manual_seed(0)

    import transformers
    from peft import PeftModel

    cfg = transformers.AutoConfig.from_pretrained(str(base_dir))
    model_cls = getattr(transformers, cfg.architectures[0])
    model = model_cls.from_pretrained(str(base_dir), dtype=torch.bfloat16)

    model = PeftModel.from_pretrained(model, str(lora_dir))
    model = model.merge_and_unload()

    base_keys = set(read_safetensors_headers(base_dir))
    sd = {k: v for k, v in model.state_dict().items() if k in base_keys}

    # tied embeddings share storage; safetensors refuses shared tensors, so clone the copy
    seen: set[tuple[int, int]] = set()
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        ptr = (v.data_ptr(), v.numel())
        if ptr in seen:
            v = v.clone()
        else:
            seen.add(ptr)
        out[k] = v.contiguous()

    merged_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(merged_dir / "model.safetensors"))
    copy_non_weight_files(base_dir, merged_dir)
    log.info("merge done: %d tensors -> %s", len(out), merged_dir / "model.safetensors")


def step_convert(merged_dir: Path, f16_path: Path, model_name: str | None) -> None:
    check_ram(12 * 2**30, "convert step")
    check_disk(f16_path.parent, 10 * 2**30, f"f16 GGUF in {f16_path}")

    cmd = [sys.executable, str(REPO_ROOT / "convert_hf_to_gguf.py"), str(merged_dir),
           "--outtype", "f16", "--outfile", str(f16_path)]
    if model_name:
        cmd += ["--model-name", model_name]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def step_quantize(f16_path: Path, out_path: Path, args: argparse.Namespace) -> None:
    f16_size = f16_path.stat().st_size
    check_disk(out_path.parent, f16_size // 4 + 2**30, f"quantized output in {out_path}")

    # llama-quantize parses all --flags before the positional args
    cmd = [str(REPO_ROOT / "build" / "bin" / "llama-quantize")]
    if args.imatrix is not None:
        cmd += ["--imatrix", str(args.imatrix)]
    for tt in args.tensor_type:
        cmd += ["--tensor-type", tt]
    for f in args.tensor_type_file:
        cmd += ["--tensor-type-file", f]
    if args.prune_layers:
        cmd += ["--prune-layers", args.prune_layers]
    if args.pure:
        cmd += ["--pure"]
    if args.output_tensor_type:
        cmd += ["--output-tensor-type", args.output_tensor_type]
    if args.token_embedding_type:
        cmd += ["--token-embedding-type", args.token_embedding_type]
    if args.no_quantize_output:
        cmd += ["--leave-output-tensor"]
    if args.max_buffer_size:
        cmd += ["--max-buffer-size", str(args.max_buffer_size)]
    cmd += [str(f16_path), str(out_path), args.type]
    if args.threads:
        cmd += [str(args.threads)]
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="fp8/mixed safetensors model directory")
    ap.add_argument("-o", "--output", type=Path, required=True, help="final quantized .gguf path")
    ap.add_argument("-t", "--type", required=True, help="quantization type, as llama-quantize (e.g. Q4_K_M)")
    ap.add_argument("-l", "--lora-dir", type=Path, required=True, help="PEFT adapter directory")
    ap.add_argument("--imatrix", type=Path, default=None, help="importance matrix file")
    ap.add_argument("--model-name", default=None, help="general.name override (pass the same value to the hybrid run)")
    ap.add_argument("--workdir", type=Path, default=Path("/dev/shm/fp8-merge-parity"),
                    help="scratch dir for the bf16 base and the f16 GGUF (keep it on tmpfs)")
    ap.add_argument("--merged-dir", type=Path, default=None,
                    help="dir for the merged bf16 checkpoint (default: <output dir>/<model dir name>)")
    ap.add_argument("-j", "--threads", type=int, default=0, help="llama-quantize threads (0 = its default)")
    ap.add_argument("--torch-threads", type=int, default=min(16, os.cpu_count() or 8),
                    help="torch CPU threads for the peft merge (must match the hybrid run)")
    ap.add_argument("--keep", action="store_true", help="keep intermediates (for debugging)")
    # llama-quantize flag passthrough
    ap.add_argument("--tensor-type", action="append", default=[], metavar="NAME=TYPE")
    ap.add_argument("--tensor-type-file", action="append", default=[], metavar="FILE")
    ap.add_argument("--prune-layers", default=None, metavar="L0,L1,...")
    ap.add_argument("--pure", action="store_true")
    ap.add_argument("--output-tensor-type", default=None, metavar="TYPE")
    ap.add_argument("--token-embedding-type", default=None, metavar="TYPE")
    ap.add_argument("--no-quantize-output", action="store_true", help="llama-quantize --leave-output-tensor")
    ap.add_argument("--max-buffer-size", type=int, default=0, metavar="MIB", help="llama-quantize --max-buffer-size")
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
    # Named after the source model dir: convert's metadata heuristics parse the dir name
    # (basename/finetune/size_label), so the parity run must show convert the same name
    # the hybrid run sees.
    merged_dir = args.merged_dir if args.merged_dir is not None else args.output.parent / model_dir.name
    if merged_dir.resolve() == model_dir.resolve():
        log.error("merged dir %s is the source model dir; pass --merged-dir somewhere else", merged_dir)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def cleanup(p: Path) -> None:
        if not args.keep and p.exists():
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    try:
        t0 = time.time()
        log.info("step 1/4: dequant -> %s", base_dir)
        step_dequant(model_dir, base_dir, args.torch_threads)
        log.info("step 1 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 2/4: peft merge -> %s", merged_dir)
        step_merge(base_dir, args.lora_dir, merged_dir, model_dir, args.torch_threads)
        cleanup(base_dir)  # the base dir is consumed; free the shm
        log.info("step 2 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 3/4: convert --outtype f16 -> %s", f16_path)
        step_convert(merged_dir, f16_path, args.model_name)
        cleanup(merged_dir)  # free the disk before quantizing
        log.info("step 3 done in %.1fs", time.time() - t0)

        t0 = time.time()
        log.info("step 4/4: llama-quantize %s -> %s", args.type, args.output)
        step_quantize(f16_path, args.output, args)
        cleanup(f16_path)
        log.info("step 4 done in %.1fs", time.time() - t0)

        log.info("classic pipeline finished in %.1fs -> %s (%s)", time.time() - t_start,
                 args.output, human(args.output.stat().st_size))
        return 0
    except subprocess.CalledProcessError as e:
        log.error("step failed with exit code %d; intermediates kept under %s and %s",
                  e.returncode, base_dir, merged_dir)
        return e.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())