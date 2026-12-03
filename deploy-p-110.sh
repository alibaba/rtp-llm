#!/bin/bash
# Deploy the merged wheel as the CP4xPP2 prefill tree on 110.
set -euo pipefail
B=/data0/ruixuan.zrx/rtp_llm_dev
SRC=$B/m3pro_110/m3pro_pp_merge_20261203
BASE=$B/m3pro-clean-prefill-afe87.D1202
NEW=$B/m3pro-cp4pp2-merge.D1203
WHEEL=$SRC/pp_merge_wheel.whl

test -s "$WHEEL"
test -d "$BASE"
test ! -e "$NEW"

cp -al "$BASE" "$NEW"
rm -rf "$NEW/rtp" "$NEW/wheel" "$NEW/logs" "$NEW/trace" "$NEW/xdg" "$NEW/flashinfer" "$NEW/inductor" "$NEW/deep-gemm" \
       "$NEW/prefill.exit" "$NEW/launch.log" "$NEW/gpu-before.csv" "$NEW/cgroup-before.txt"
mkdir -p "$NEW/rtp"
cd "$NEW"
unzip -q "$WHEEL" -d rtp
cp -p "$WHEEL" "$NEW/wheel-pp2.whl"
cp -p "$SRC/prefill-cp4pp2.sh" "$NEW/prefill-cp4pp2.sh"
chmod +x "$NEW/prefill-cp4pp2.sh"
ls "$NEW/rtp" | head -5
echo "deployed $NEW"