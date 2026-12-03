#!/usr/bin/env bash
set -uo pipefail
D=/data0/ruixuan.zrx/rtp_llm_dev/m3pro_110
SRC=$D/m3pro_pp_merge_20261203
OUT=$D/pp_merge_bazel_out
EXT=/data0/ruixuan.zrx/.cache/bazel/_bazel_ruixuan.zrx/e43f2171670bf5abd13c7e0555173743/external
NEW=$D/pp_deps_111
LOG=$D/pp_merge_build.log
EXITF=$D/pp_merge_build.exit
rm -f "$EXITF"
declare -A seen=()
overrides=()
add_override() {
  local name=$1 path=$2
  # alibaba_rdma is declared in WORKSPACE with repo_mapping; an override would
  # drop the mapping and duplicate the main repo instance.
  # alibaba_rdma: declared in WORKSPACE with repo_mapping. grpc: the donor
  # checkout is an incomplete clone (only .git), so let Bazel fetch it.
  case "$name" in alibaba_rdma|grpc) return 0 ;; esac
  if [ -z "${seen[$name]:-}" ] && [ -d "$path" ]; then
    seen[$name]=1
    overrides+=("--override_repository=$name=$path")
  fi
}
# Newer 0.7.5 dependency set copied from 111 takes precedence over the
# afe87-era donor cache.
for p in "$NEW"/*/; do
  p=${p%/}
  add_override "$(basename "$p")" "$p"
done
for p in "$EXT"/pip_gpu_cuda13_torch "$EXT"/pip_gpu_cuda13_torch_* "$EXT"/pip_rtp_llm_deps "$EXT"/internal_impls; do
  test -d "$p" || continue
  add_override "$(basename "$p")" "$p"
done
# Git-pinned repos from deps/git.bzl: reuse the warmed donor checkouts instead
# of re-cloning from GitHub inside the fresh output base.
for r in $(grep -oE 'name *= *"[A-Za-z0-9_.-]+"' "$SRC/deps/git.bzl" | sed -E 's/.*"([A-Za-z0-9_.-]+)"/\1/'); do
  add_override "$r" "$EXT/$r"
done
docker exec -u 17015900 ruixuan.zrx_m3pro_110_build_1111 bash -lc "
  export HOME=/data0/ruixuan.zrx USER=ruixuan.zrx LOGNAME=ruixuan.zrx
  export USE_BAZEL_VERSION=6.4.0 BAZELISK_BASE_URL=https://mirrors.huaweicloud.com/bazel/
  export TF_CUDA_COMPUTE_CAPABILITIES=10.3
  cd $SRC
  timeout -k 15 7200 bazelisk --noworkspace_rc --bazelrc=$SRC/.bazelrc --output_base=$OUT \
    build ${TARGETS:-//rtp_llm:rtp_llm_whl} --config=cuda13 --config=rdma --define=use_remote_kv_cache=false \
    ${overrides[*]} \
    --repository_cache=/data0/ruixuan.zrx/.cache/bazel/_bazel_ruixuan.zrx/cache/repos/v1 \
    --remote_cache= --remote_executor= --spawn_strategy=local --genrule_strategy=local --jobs=24 --keep_going
" >"$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ] && [ "${TARGETS:-//rtp_llm:rtp_llm_whl}" = "//rtp_llm:rtp_llm_whl" ]; then
  w=$(ls -t "$OUT"/execroot/rtp_llm/bazel-out/k8-opt/bin/rtp_llm/*.whl 2>/dev/null | head -1)
  if [ -n "$w" ] && [ -s "$w" ]; then
    cp -f "$w" "$SRC/pp_merge_wheel.whl"
    sha256sum "$SRC/pp_merge_wheel.whl" > "$SRC/pp_merge_wheel.sha256"
  else
    rc=77
  fi
fi
echo "$rc" > "$EXITF"
exit $rc