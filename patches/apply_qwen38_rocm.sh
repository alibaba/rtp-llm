#!/usr/bin/env bash
# Install the production ATOM 0.1.12.dev4+geeadcef54 overlays in dependency order.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
python=${1:?usage: apply_qwen38_rocm.sh PYTHON FLYDSL_WHEEL}
wheel=${2:?provide the pinned FlyDSL wheel}
echo "5e9c8b21161d9f1d559c532c71495c8e7af3f97238e768c1c8feb57643d1b8b4  $wheel" | sha256sum --check
site=$("$python" - <<'PYVERS'
import importlib.metadata as m
for package, expected in {
    "amd-aiter": "0.1.30+rocm7.2.0.git1eb00dd",
    "atom": "0.1.12.dev4+geeadcef54",
    "flydsl": "0.5.3",
    "transformers": "5.2.0",
}.items():
    if m.version(package) != expected:
        raise SystemExit(f"Expected {package} {expected}, found {m.version(package)}")
print(m.distribution("atom").locate_file(""))
PYVERS
)
library=$(readlink -f "${ROCM_PATH:-/opt/rocm}/lib/libhipblaslt.so.1")
[[ ${library##*/} == libhipblaslt.so.1.2.70200 ]]
"$python" "$root/atom/main_eeadcef54/apply.py"
# Build the MI308X verifier kernel before runtime graph capture.
route_source="$site/atom/plugin/rtpllm/utils/qwen4_verify_route"
"${ROCM_PATH:-/opt/rocm}/bin/hipcc" --genco -O3 --offload-arch=gfx942 \
    "$route_source.hip" -o "$route_source.hsaco"
# Compile the eight-row verifier separately to preserve the four-row code object.
"${ROCM_PATH:-/opt/rocm}/bin/hipcc" --genco -O3 --offload-arch=gfx942 \
    -DQWEN4_VERIFY_EIGHT_ROWS "$route_source.hip" -o "${route_source}_m8.hsaco"
hc_source="$site/atom/model_ops/qwen4_exp/hc_verify"
"${ROCM_PATH:-/opt/rocm}/bin/hipcc" --genco -O3 --offload-arch=gfx942 \
    "$hc_source.hip" -o "$hc_source.hsaco"
pack_source="$site/aiter/qwen4_pack"
"${ROCM_PATH:-/opt/rocm}/bin/hipcc" --genco -O3 --offload-arch=gfx942 \
    "$pack_source.hip" -o "$pack_source.hsaco"
