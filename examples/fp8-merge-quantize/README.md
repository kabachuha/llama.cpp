# fp8-merge-quantize: on-the-fly FP8 + LoRA merge -> quantized GGUF

Single-pass pipeline that takes an FP8 (or mixed precision) safetensors checkpoint plus a
LoRA adapter (vanilla PEFT or unsloth format, including unsloth's fused MoE expert LoRA)
and writes one quantized GGUF, streaming every tensor through
merge -> requantize -> write without ever materializing an fp16/q8 intermediate on disk
and without holding the full model in RAM.

```
fp8 safetensors dir ─┐
                     ├─> fp8_merge_quantize.py ──> llama-fp8-merge-quantize (worker) ──> out.gguf
LoRA adapter dir ────┘        (merge/cast/write)         (type resolution + quantize)
```

## Components

| file | role |
|---|---|
| `fp8_merge_quantize.py` | python driver: manifest, LoRA merge, GGUF assembly, streaming |
| `fp8_lora_quantize.cpp` | C++ worker: quantization type resolution + kernels over a pipe |
| `CMakeLists.txt` | builds `llama-fp8-merge-quantize` (links llama-common/llama) |
| `scripts/setup_env.sh` | creates the `unsloth` conda env (python 3.12 + torch/transformers/peft/gguf-py) |
| `scripts/make_smoke_lora.py` | deterministic handcrafted PEFT adapter (seeded bf16 A/B) for testing |
| `scripts/make_smoke_unsloth_fixture.py` | tiny GLM-5.3-Flash-style fp8 checkpoint + unsloth-format adapter with fused expert LoRA |
| `scripts/classic_stage.py` | reference pipeline: dequant bf16 + real peft merge + convert_hf_to_gguf f16 + llama-quantize |
| `scripts/classic_stage_unsloth.py` | reference pipeline for unsloth adapters: tree-based real-peft merge (see below) |
| `scripts/parity_check.py` | semantic KV/tensor-info comparison + byte-identical tensor data |
| `scripts/run_parity_test.sh` | end-to-end: smoke LoRA -> hybrid -> classic -> parity check |

## Build

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build llama-fp8-merge-quantize
```

## Usage

```sh
# environment (once)
scripts/setup_env.sh

# hybrid: fp8 model + LoRA -> quantized GGUF in one pass
python examples/fp8-merge-quantize/fp8_merge_quantize.py MODEL_DIR \
    -o out.gguf -t Q4_K_M -l LORA_DIR \
    [--imatrix FILE] [--tensor-type 'PATTERN=TYPE']... [--tensor-type-file FILE]... \
    [--prune-layers 0,1,2] [--pure] [--output-tensor-type T] [--token-embedding-type T] \
    [--no-quantize-output] [-j THREADS] [--max-buffer-size MIB] [--model-name NAME]

# parity test against the classic staged pipeline (4B-class model, ~13G disk / ~18G RAM peak)
scripts/run_parity_test.sh
```

Quantization flags (`-t/--type`, `--imatrix`, `--tensor-type`, `--tensor-type-file`,
`--prune-layers`, `--pure`, `--output-tensor-type`, `--token-embedding-type`,
`--no-quantize-output`, `-j`) mirror `llama-quantize` semantics: type resolution runs
through the same `llama-ext.h` API (`llama_quant_compute_types`) that llama-quantize uses,
the imatrix is normalized exactly like `tools/quantize/quantize.cpp` (basename KV values
included), and the quantization kernels/slab logic are copies of `src/llama-quant.cpp`.

## How parity is achieved

The classic staged pipeline is: dequantize the fp8 checkpoint to bf16, merge the adapter
with real `peft`, save a bf16 checkpoint, run `convert_hf_to_gguf.py --outtype f16`, then
`llama-quantize`. The hybrid reproduces every step's arithmetic in memory:

1. **Dequant**: the conversion package's own `dequant_simple` path. Qwen-style fp8 stores
   `weight_scale_inv` as `[out/bs, in/bs]` without `weight_block_size` in the config, so the
   driver reshapes scales into the pre-shaped `[S0, 1, S1, 1]` layout `dequant_simple`
   already understands (its ModelOpt branch) - identical f32 values by construction.
2. **bf16 mirror**: dequantized f32 weights are cast to bf16, exactly what the staged
   pipeline would save to disk before `convert_hf_to_gguf` reads them back.
3. **Merge**: replicates `peft`'s merge op for op on CPU. `PeftModel.from_pretrained`
   autocasts bf16/fp16 adapter factors to f32, so `lora.Linear` computes the delta in f32,
   scales it, and adds it to the bf16 base weight in one rounding (no cast back); the fused
   expert path (`ParamWrapper`) scales in f32, casts the delta to the base dtype, then adds
   in place. The per-expert fused delta is computed one expert at a time as `B_e @ A_e` in
   f32, which is bit-identical to `ParamWrapper`'s full-stack f32 einsum slice on CPU
   (verified at the GLM-5.3-Flash factor shapes). Run both sides with the same
   `--torch-threads`: CPU matmuls are deterministic per thread count.
4. **Intermediate dtype**: convert's per-tensor rules (`tensor_force_quant`,
   `_tensor_requires_f32`, norm/1D -> F32, else F16 for `--outtype f16`), with the same
   bf16 -> f32 -> f16 cast chain (lossless for in-range weights).
5. **Quantize**: the worker resolves target types via `llama_quant_compute_types` (same
   code llama-quantize runs, imatrix-aware) and quantizes with the same kernels and slab
   logic; `ggml_quantize_chunk` per row makes the result independent of slab boundaries.
6. **GGUF assembly**: tensor infos are added before `prepare_metadata` (so
   `get_total_parameter_count`/size labels match), shapes are padded to 4 dims so the
   tensor-info section encodes identically to llama-quantize's C writer, and quantized KV
   (`general.file_type`, `quantize.imatrix.*` with basename values, pruned `block_count`)
   is appended in the same order llama-quantize appends it.

`scripts/parity_check.py` then compares KV semantically (insertion order may differ
between the gguf-py and C writers), tensor info (type/shape/size) and tensor data
byte-for-byte; `--strict` adds a full file comparison.

For unsloth adapters the classic side cannot load the full model (their fused expert LoRA
targets 3-D parameters only the unsloth-packed model exposes, and the `target_modules`
regex is written for text-model module names), so `scripts/classic_stage_unsloth.py`
merges with real peft on a minimal module tree: regular targets as `nn.Linear` under their
real names, fused expert owners registering `gate_up_proj` before `down_proj` (the
transformers order) so peft's `target_parameters` injection nests the `ParamWrapper`s
exactly like the trained model. Build the fixture with `scripts/make_smoke_unsloth_fixture.py`
and run both pipelines over it; the hybrid output must be byte-identical.

## Memory profile

- The manifest pass runs **before** dequantization against metadata-only lazy tensors and
  stores no weight data; tensors the dequant step consumes (fp8 scales, aux tensors) are
  skipped because their names cannot be mapped.
- The streaming pass re-fetches each tensor from its post-dequantization loader one at a
  time and frees it after writing: peak driver RAM is O(largest single tensor), not
  O(model). Measured on Qwen3-VL-4B-Thinking-FP8 (Q4_K_M + imatrix): ~5.4 GiB peak RSS,
  dominated by the `[151936, 2560]` embedding/output tensors' cast chain.
- The worker caps its row-slab buffers via `--max-buffer-size` (default 2048 MiB; purely a
  memory knob - emitted bytes do not depend on it). Its output buffer holds one quantized
  tensor at a time; a row-chunked wire protocol would bound that too if huge-vocab models
  ever need it.
- Disk usage is just the output GGUF (+ a disk-space guard that pauses with a notice
  instead of deleting anything when space runs low).

## Limitations

- Adapters: single-adapter, safetensors, no `modules_to_save`/`lora_bias`/DoRA/
  `fan_in_fan_out` (rejected with a clear error). Adapter dtypes: bf16/fp16/f32. Both
  vanilla PEFT saves and unsloth saves are supported; unsloth adapters may carry fused MoE
  expert LoRA on the 3-D `gate_up_proj`/`down_proj` parameters (peft `ParamWrapper` layouts,
  `lora_B` columns `rank_major` or `grouped_by_expert`), merged per expert on the fly.
- Source models: fp8 families handled by `dequant_model` (fp8/bsgemm-moe/mxfp8) plus
  plain bf16/fp16 checkpoints. Models with `.k_scale`/`.v_scale` KV cache scales are
  rejected (the streaming writer does not emit them).
- Text-only conversion (VISION tensors are dropped, like `convert_hf_to_gguf.py` TEXT mode).
- `--include-weights`/`--exclude-weights` (imatrix subsets) are not implemented.
- The reference Q4_K_L GGUF in this workspace has 398 tensors (its pipeline dropped the
  tied `output.weight`); this fork's convert + llama-quantize keep it (399), which is the
  parity target.

## Wire protocol (driver <-> worker)

Init (text lines on stdin): `INIT`, `MODEL <arch> <dims...>`,
`PARAMS ftype=... pure=... output_tensor_type=... token_embedding_type=...
quantize_output_tensor=... max_buf_size=... nthread=...`, optional `IMATRIX <path>`,
`TT <pattern> <type>...`, then `T <name> <imatrix_name> <src_type> <n_dims> <ne...>` per
tensor, `END`. The worker answers with length-prefixed frames: an `OK ...` line, one `T`
line per tensor with its resolved target type/size, `END` - or `ERR <message>`.
Per tensor: `[u32 len] "QUANT <idx> <src_dtype> <nbytes>\n" + bytes` in,
`[u32 len] "DONE <idx> <type> <nbytes>\n" + bytes` (or `ERR`) out; `QUIT` shuts down.