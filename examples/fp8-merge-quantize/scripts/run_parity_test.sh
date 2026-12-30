#!/usr/bin/env bash
# End-to-end parity test: the hybrid on-the-fly pipeline (fp8 safetensors + PEFT LoRA ->
# merge -> quantize -> single GGUF) vs the classic staged pipeline (dequant bf16 + peft
# merge -> convert_hf_to_gguf --outtype f16 -> llama-quantize).
#
# Env overrides:
#   MODEL IMATRIX TYPE THREADS TORCH_THREADS OUT_DIR WORK_DIR MODEL_NAME KEEP CONDA_ENV
#   (KEEP=1 keeps intermediates; IMATRIX="" disables the imatrix)
# Extra arguments are forwarded verbatim to BOTH quantization steps, e.g.:
#   ./run_parity_test.sh --tensor-type 'blk\.3\.ffn_down\.weight=Q6_K' --pure
#
# The script never deletes anything outside its own OUT_DIR/WORK_DIR; on low disk/RAM it
# prints a notice and exits with code 2 (pause) instead of touching user files.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLES="$(dirname "$HERE")"
REPO="$(cd "$EXAMPLES/../.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-$HOME/miniconda3/envs/unsloth}"
PY="$CONDA_ENV/bin/python"
MODEL="${MODEL:-$WORKSPACE/Qwen3-VL-4B-Thinking-FP8}"
IMATRIX="${IMATRIX:-$WORKSPACE/Qwen_Qwen3-VL-4B-Thinking-imatrix.gguf}"
TYPE="${TYPE:-Q4_K_M}"
THREADS="${THREADS:-0}"
TORCH_THREADS="${TORCH_THREADS:-16}"
OUT_DIR="${OUT_DIR:-$WORKSPACE/parity_out}"
WORK_DIR="${WORK_DIR:-/dev/shm/fp8-merge-parity}"
MODEL_NAME="${MODEL_NAME:-parity-smoke}"
KEEP="${KEEP:-0}"

IMATRIX_FLAGS=()
if [ -n "$IMATRIX" ] && [ -f "$IMATRIX" ]; then
    IMATRIX_FLAGS=(--imatrix "$IMATRIX")
fi
QUANT_THREADS=()
if [ "$THREADS" -gt 0 ] 2>/dev/null; then
    QUANT_THREADS=(-j "$THREADS")
fi

echo "== fp8+LoRA parity test =="
echo "model:    $MODEL"
echo "type:     $TYPE"
echo "out:      $OUT_DIR"
echo "workdir:  $WORK_DIR"
if [ ${#IMATRIX_FLAGS[@]} -gt 0 ]; then echo "imatrix:  $IMATRIX"; else echo "imatrix:  (none)"; fi
echo

# ---- prerequisites ----
if [ ! -x "$PY" ]; then
    echo "error: $PY not found; run scripts/setup_env.sh first" >&2
    exit 2
fi
if [ ! -x "$REPO/build/bin/llama-fp8-merge-quantize" ] || [ ! -x "$REPO/build/bin/llama-quantize" ]; then
    echo "-- building llama-fp8-merge-quantize + llama-quantize ..."
    cmake -S "$REPO" -B "$REPO/build" -G Ninja > /dev/null
    ninja -C "$REPO/build" llama-fp8-merge-quantize llama-quantize > /dev/null
fi

mkdir -p "$OUT_DIR" "$WORK_DIR" "$OUT_DIR/logs"

# ---- resource guards: notify and pause ----
free_disk=$(df -BG --output=avail "$OUT_DIR" | tail -1 | tr -dc '0-9')
if [ "${free_disk:-0}" -lt 8 ]; then
    echo "NOT ENOUGH DISK: need ~8G free on $OUT_DIR (hybrid + classic + merged bf16), have ${free_disk}G." >&2
    echo "Pausing: free up space (or set OUT_DIR somewhere roomy) and re-run. Nothing was deleted." >&2
    exit 2
fi
free_shm=$(df -BG --output=avail "$WORK_DIR" | tail -1 | tr -dc '0-9')
if [ "${free_shm:-0}" -lt 10 ]; then
    echo "NOT ENOUGH tmpfs: need ~10G free in $WORK_DIR for the bf16 base and the f16 GGUF." >&2
    echo "Pausing: free space or set WORK_DIR to a roomy tmpfs/disk path and re-run." >&2
    exit 2
fi
ram_avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "${ram_avail:-0}" -lt 14 ]; then
    echo "NOT ENOUGH RAM: need ~14G available, have ${ram_avail}G." >&2
    echo "Pausing: close other work and re-run." >&2
    exit 2
fi

KEEP_FLAG=()
if [ "$KEEP" = "1" ]; then KEEP_FLAG=(--keep); fi

# ---- 1. smoke LoRA ----
echo "== 1/4: smoke LoRA adapter =="
"$PY" "$HERE/make_smoke_lora.py" "$MODEL" -o "$OUT_DIR/smoke_lora" 2>&1 | tee "$OUT_DIR/logs/lora.log"

# ---- 2. hybrid ----
echo "== 2/4: hybrid on-the-fly pipeline =="
"$PY" "$EXAMPLES/fp8_merge_quantize.py" "$MODEL" \
    -o "$OUT_DIR/hybrid.gguf" -t "$TYPE" "${IMATRIX_FLAGS[@]}" \
    -l "$OUT_DIR/smoke_lora" --model-name "$MODEL_NAME" --torch-threads "$TORCH_THREADS" \
    "${QUANT_THREADS[@]}" "$@" > "$OUT_DIR/logs/hybrid.log" 2>&1
tail -n 2 "$OUT_DIR/logs/hybrid.log"

# ---- 3. classic staged pipeline ----
echo "== 3/4: classic staged pipeline (peft + convert_hf_to_gguf + llama-quantize) =="
"$PY" "$HERE/classic_stage.py" "$MODEL" \
    -o "$OUT_DIR/classic.gguf" -t "$TYPE" "${IMATRIX_FLAGS[@]}" \
    -l "$OUT_DIR/smoke_lora" --model-name "$MODEL_NAME" --torch-threads "$TORCH_THREADS" \
    --workdir "$WORK_DIR" "${QUANT_THREADS[@]}" "${KEEP_FLAG[@]}" "$@" > "$OUT_DIR/logs/classic.log" 2>&1
tail -n 2 "$OUT_DIR/logs/classic.log"

# ---- 4. parity ----
echo "== 4/4: parity check =="
"$PY" "$HERE/parity_check.py" "$OUT_DIR/hybrid.gguf" "$OUT_DIR/classic.gguf" --strict 2>&1 | tee "$OUT_DIR/logs/parity.log"
status=${PIPESTATUS[0]}

if [ "$KEEP" != "1" ]; then
    rm -rf "$WORK_DIR"
fi

echo
echo "outputs: $OUT_DIR/hybrid.gguf  $OUT_DIR/classic.gguf"
echo "logs:    $OUT_DIR/logs/{lora,hybrid,classic,parity}.log"
exit "$status"