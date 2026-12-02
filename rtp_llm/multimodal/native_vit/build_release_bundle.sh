#!/usr/bin/env bash
set -euo pipefail

source "${1:?Bazel release environment file is required}"
model_config=${2:?Bazel model config is required}
destination=${3:?Bazel bundle output directory is required}
release_python=${RTP_VIT_RELEASE_PYTHON:-/opt/conda310/bin/python}

scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
export HOME="$scratch"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD"
# TorchInductor also asks for a login name on numeric-UID build containers.
export LOGNAME="${LOGNAME:-${USER:-$(id -u)}}"
export PATH="$(dirname -- "$release_python"):$PATH"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export TORCH_EXTENSIONS_DIR="$scratch/extensions"

"$release_python" -m rtp_llm.multimodal.native_vit.precompile \
    --model-config "$model_config" --output "$scratch/bundle"

mkdir -p -- "$destination"
cp -p -- "$scratch/bundle/"* "$destination/"
