#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    printf 'Usage: bash build_release_bundle.sh [PYTHON]\n' >&2
    exit 2
fi
release_python=$(command -v -- "${1:-python3}")

scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
export HOME="$scratch"
# TorchInductor also asks for a login name on numeric-UID build containers.
export LOGNAME="${LOGNAME:-${USER:-$(id -u)}}"
export PATH="$(dirname -- "$release_python"):$PATH"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export TORCH_EXTENSIONS_DIR="$scratch/extensions"
export AITER_JIT_DIR="$scratch/aiter"

aiter_jit=$("$release_python" -I -B -c '
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("aiter")
if spec is None:
    raise SystemExit("The ViT release build requires AITER in the installed runtime")
print(Path(spec.origin).parent / "jit")
')
mkdir -p -- "$AITER_JIT_DIR"
for module in "$aiter_jit"/*.so; do
    [[ -f "$module" ]] && ln -s -- "$module" "$AITER_JIT_DIR/"
done

"$release_python" -I -B -m rtp_llm.multimodal.native_vit.precompile --install
