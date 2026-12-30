#!/usr/bin/env bash
# Create (or refresh) the conda environment used by the parity scripts.
#
# The environment needs: torch, transformers, peft, safetensors, numpy and the repo's
# gguf-py. The unsloth/unsloth_zoo clones are installed when present (they pull the heavy
# training stack); gguf-py from this repo is always installed so `import gguf` resolves to
# the matching writer/reader.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"

ENV_NAME="${ENV_NAME:-unsloth}"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "conda env '$ENV_NAME' already exists; refreshing packages"
else
    conda create -n "$ENV_NAME" python=3.12 -y
fi

PKGS=(-e "$REPO/gguf-py")
if [ -d "$WORKSPACE/unsloth_zoo" ]; then PKGS+=(-e "$WORKSPACE/unsloth_zoo"); fi
if [ -d "$WORKSPACE/unsloth" ]; then PKGS+=(-e "$WORKSPACE/unsloth"); fi

PIP_NO_CACHE_DIR=1 conda run -n "$ENV_NAME" pip install "${PKGS[@]}"

echo
echo "env ready: $(conda run -n "$ENV_NAME" which python)"
echo "next:      $HERE/run_parity_test.sh"