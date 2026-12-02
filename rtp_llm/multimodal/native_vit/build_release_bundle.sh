#!/usr/bin/env bash
set -euo pipefail

source "${1:?Bazel release environment file is required}"
destination=${2:?Bazel bundle output directory is required}
checkpoint=${RTP_VIT_RELEASE_CHECKPOINT:?Set RTP_VIT_RELEASE_CHECKPOINT to the model checkpoint directory}
release_python=${RTP_VIT_RELEASE_PYTHON:-/opt/conda310/bin/python}
if [[ "$checkpoint" != /* || ! -r "$checkpoint/config.json" ]]; then
    printf 'RTP_VIT_RELEASE_CHECKPOINT must be an absolute path with a readable config.json.\n' >&2
    exit 2
fi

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
    --checkpoint "$checkpoint" --output "$scratch/bundle"

mkdir -p -- "$destination"
cp -p -- "$scratch/bundle/"* "$destination/"
