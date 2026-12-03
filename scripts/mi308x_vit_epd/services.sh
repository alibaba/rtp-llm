#!/usr/bin/env bash
set -euo pipefail

source /results/deployment.sh
scope=${1:-all}
case "$scope" in
    all|e|p|d) ;;
    *) printf 'Usage: bash services.sh [all|e|p|d]\n' >&2; exit 2 ;;
esac
export PATH="$PYTHON_DIR:$PATH"
if [[ -d /results/site ]]; then export PYTHONPATH="/results/site${PYTHONPATH:+:$PYTHONPATH}"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY='*' no_proxy='*' NCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=4
export ATOM_LOADER_NUM_THREADS=1 ATOM_QSA_FLYDSL_ATTN=1 ATOM_ENABLE_REPLAYSSM=1 RTP_LLM_STREAM_ASYNC=1
export FRONTEND_SERVER_COUNT=1 VIT_SERVER_COUNT=1
export AITER_JIT_DIR="/results/aiter-jit-$scope" TORCH_EXTENSIONS_DIR="/results/torch-extensions-$scope"
unset ROCR_VISIBLE_DEVICES RTP_BENCH_METRIC_SAMPLES
mkdir -p "$AITER_JIT_DIR"
for module in "$PYTHON_DIR/../lib/python3.10/site-packages/aiter/jit/"*.so; do
    if [[ -f "$module" ]]; then ln -sfn "$module" "$AITER_JIT_DIR/${module##*/}"; fi
done

base=$PORT_BASE
prefill=$((base + 300))
decode=$((base + 400))
proxy=$((base + 200))
export MODEL_SERVICE_CONFIG="{\"service_id\":\"rtp-epd-multimodal-bench\",\"use_local\":true,\"role_endpoints\":[{\"group\":\"local\",\"prefill_endpoint\":{\"type\":\"local\",\"address\":\"127.0.0.1:$prefill\",\"protocol\":\"grpc\",\"path\":\"\"},\"decode_endpoint\":{\"type\":\"local\",\"address\":\"127.0.0.1:$decode\",\"protocol\":\"grpc\",\"path\":\"\"},\"vit_endpoint\":{\"type\":\"local\",\"address\":\"127.0.0.1:$proxy\",\"protocol\":\"grpc\",\"path\":\"\"}}]}"

start_role() (
    local name=$1 role=$2 gpus=$3 port=$4 tp=$5
    shift 5
    export ROLE_TYPE="$role"
    export HIP_VISIBLE_DEVICES="$gpus" CUDA_VISIBLE_DEVICES="$gpus"
    export WORLD_SIZE="$tp" LOCAL_WORLD_SIZE="$tp"
    export LOG_PATH="/results/$name/logs" TRITON_CACHE_DIR="/results/$name/triton"
    export FLYDSL_RUNTIME_CACHE_DIR="/results/$name/flydsl"
    if [[ "$role" == VIT || "$role" == FRONTEND ]]; then
        export RTP_BENCH_METRIC_SAMPLES="/results/$name.metrics.jsonl"
        export PYTHONPATH="/bench/metrics${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ "$role" == FRONTEND ]]; then export RTP_LLM_FRONTEND_METRICS_ENABLE=1; fi
    mkdir -p "$LOG_PATH" "$TRITON_CACHE_DIR" "$FLYDSL_RUNTIME_CACHE_DIR"
    cd "/results/$name"
    exec python -m rtp_llm.start_server "${MODEL_ARGS[@]}" \
        --tp_size "$tp" --ep_size "$tp" --start_port "$port" "$@"
)

pids=()
cleanup() {
    if (( ${#pids[@]} )); then kill -TERM "${pids[@]}" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM

if [[ "$scope" == all || "$scope" == e ]]; then
    proxy_exe=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("rtp_llm").origin).with_name("multimodal") / "native_vit" / "vit_rpc_proxy")')
    if [[ ! -x "$proxy_exe" ]]; then
        printf 'ViT proxy not found at %s. Install the ROCm RTP-LLM wheel.\n' "$proxy_exe" >&2
        exit 1
    fi
    "$proxy_exe" "127.0.0.1:$((proxy + 1))" --pool 2 split_idle \
        "127.0.0.1:$((base + 1))" "127.0.0.1:$((base + 101))" > /results/proxy.stdout 2>&1 &
    pids+=("$!")
    start_role vision0 VIT "${E_GPUS%,*}" "$base" 1 "${E_ARGS[@]}" > /results/vision0.stdout 2>&1 &
    pids+=("$!")
    start_role vision1 VIT "${E_GPUS#*,}" "$((base + 100))" 1 "${E_ARGS[@]}" > /results/vision1.stdout 2>&1 &
    pids+=("$!")
fi
if [[ "$scope" == all || "$scope" == p ]]; then
    start_role prefill PREFILL "$P_GPUS" "$prefill" 2 "${P_ARGS[@]}" > /results/prefill.stdout 2>&1 &
    pids+=("$!")
fi
if [[ "$scope" == all || "$scope" == d ]]; then
    start_role decode DECODE "$D_GPUS" "$decode" 2 "${D_ARGS[@]}" > /results/decode.stdout 2>&1 &
    pids+=("$!")
    start_role frontend FRONTEND "" "$((base + 500))" 1 "${FE_ARGS[@]}" > /results/frontend.stdout 2>&1 &
    pids+=("$!")
fi
wait -n "${pids[@]}"
