#!/usr/bin/env bash
set -euo pipefail
torch_root=${TORCH_ROOT:-$(python3 -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')}
rocm_root=${ROCM_PATH:-/opt/rocm}
here=$(cd -- "$(dirname -- "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -D__HIP_PLATFORM_AMD__ -DUSE_ROCM \
    -I"$torch_root/include" -I"$rocm_root/include" "$here/rtp_encoder.cpp" -o "${1:-rtp_encoder.so}" \
    -L"$torch_root/lib" -L"$rocm_root/lib" -Wl,-rpath,"$torch_root/lib:$rocm_root/lib" \
    -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_hip -lc10 -lc10_hip -lamdhip64 -pthread
