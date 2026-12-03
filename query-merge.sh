#!/usr/bin/env bash
set -uo pipefail
D=/data0/ruixuan.zrx/rtp_llm_dev/m3pro_110
SRC=$D/m3pro_pp_merge_20261203
OUT=$D/pp_merge_bazel_out
EXT=/data0/ruixuan.zrx/.cache/bazel/_bazel_ruixuan.zrx/e43f2171670bf5abd13c7e0555173743/external
NEW=$D/pp_deps_111
declare -A seen=()
overrides=()
add_override() { local name=$1 path=$2; case "$name" in alibaba_rdma|grpc) return 0 ;; esac; if [ -z "${seen[$name]:-}" ] && [ -d "$path" ]; then seen[$name]=1; overrides+=("--override_repository=$name=$path"); fi; }
for p in "$NEW"/*/; do p=${p%/}; add_override "$(basename "$p")" "$p"; done
for p in "$EXT"/pip_gpu_cuda13_torch "$EXT"/pip_gpu_cuda13_torch_* "$EXT"/pip_rtp_llm_deps "$EXT"/internal_impls; do test -d "$p" || continue; add_override "$(basename "$p")" "$p"; done
for r in $(grep -oE "name *= *\"[A-Za-z0-9_.-]+\"" "$SRC/deps/git.bzl" | sed -E "s/.*\"([A-Za-z0-9_.-]+)\"/\1/"); do add_override "$r" "$EXT/$r"; done
docker exec -u 17015900 ruixuan.zrx_m3pro_110_build_1111 bash -lc "
  export HOME=/data0/ruixuan.zrx USER=ruixuan.zrx LOGNAME=ruixuan.zrx
  export USE_BAZEL_VERSION=6.4.0
  cd $SRC
  bazelisk --noworkspace_rc --bazelrc=$SRC/.bazelrc --output_base=$OUT query ${overrides[*]} \"$1\" 2>&1 | tail -40
"
