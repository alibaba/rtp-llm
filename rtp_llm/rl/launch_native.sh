#!/usr/bin/env bash
# Generic model-agnostic launcher for one native RTP-LLM RL node.
# Recomputes CUDNN and LD_LIBRARY_PATH from RTP_PYTHON so serving libraries stay
# isolated from a separate training Python environment.
set -euo pipefail
ulimit -c 0

export RTP_PYTHON=${RTP_PYTHON:?Set RTP_PYTHON to the serving venv python with rtp_llm installed}
export RTP_MODEL_PATH=${RTP_MODEL_PATH:?Set RTP_MODEL_PATH to the model checkpoint directory}
export RTP_MODEL_TYPE=${RTP_MODEL_TYPE:?Set RTP_MODEL_TYPE to the RTP-LLM model_type}
export RTP_START_PORT=${RTP_START_PORT:-24000}
export RTP_TP_SIZE=${RTP_TP_SIZE:-1}
export RTP_DP_SIZE=${RTP_DP_SIZE:-1}
export RTP_EP_SIZE=${RTP_EP_SIZE:-1}
export RTP_WORLD_SIZE=${RTP_WORLD_SIZE:-$((RTP_TP_SIZE * RTP_DP_SIZE))}
export RTP_WORLD_RANK=${RTP_WORLD_RANK:-0}
export LOCAL_WORLD_SIZE=${RTP_LOCAL_WORLD_SIZE:-$RTP_WORLD_SIZE}
export RLLM_RTP_RANK_PORT_STRIDE=${RLLM_RTP_RANK_PORT_STRIDE:-9}
unset WORLD_RANK PYTHONPATH

export RTP_LLM_RL_MODE=1
export RTP_LLM_RL_RUN_ID=${RTP_LLM_RL_RUN_ID:-$("$RTP_PYTHON" -c 'import uuid; print(uuid.uuid4().hex)')}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export OMP_NUM_THREADS=${RTP_OMP_NUM_THREADS:-4}
export PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$(dirname "$RTP_PYTHON"):$CUDA_HOME/bin:$PATH"

RTP_CUDNN_ROOT="$("$RTP_PYTHON" -c '
import pathlib, sysconfig
root = pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cudnn"
print(root if (root / "lib" / "libcudnn.so.9").is_file() else "")
')"
if [[ -n "$RTP_CUDNN_ROOT" ]]; then
  export CUDNN_HOME="$RTP_CUDNN_ROOT"
  export CUDNN_PATH="$RTP_CUDNN_ROOT"
else
  unset CUDNN_HOME CUDNN_PATH
fi

RTP_SITE_LIBS="$("$RTP_PYTHON" -c '
import pathlib, sysconfig
p = pathlib.Path(sysconfig.get_paths()["purelib"])
dirs = [str(p / "rtp_llm" / "libs"), str(p / "torch" / "lib")]
dirs.extend(str(x) for x in sorted((p / "nvidia").glob("*/lib")))
print(":".join(d for d in dirs if pathlib.Path(d).is_dir()))
')"
export LD_LIBRARY_PATH="$RTP_SITE_LIBS:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CACHE_BASE=${RTP_CACHE_BASE:-${XDG_CACHE_HOME:-$HOME/.cache}/rtp_rl_infer_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$CACHE_BASE/xdg}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE_BASE/triton}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$CACHE_BASE/torch_extensions}
export LOG_PATH=${LOG_PATH:-$CACHE_BASE/logs/replica-${RTP_REPLICA_RANK:-0}}
mkdir -p "$LOG_PATH" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

exec "$RTP_PYTHON" -m rtp_llm.start_server \
  --model_type "$RTP_MODEL_TYPE" \
  --checkpoint_path "$RTP_MODEL_PATH" \
  --start_port "$RTP_START_PORT" \
  --worker_info_port_num "$RLLM_RTP_RANK_PORT_STRIDE" \
  --act_type "${RTP_ACT_TYPE:-BF16}" \
  --world_size "$RTP_WORLD_SIZE" \
  --local_world_size "$LOCAL_WORLD_SIZE" \
  --world_rank "$RTP_WORLD_RANK" \
  --tp_size "$RTP_TP_SIZE" \
  --dp_size "$RTP_DP_SIZE" \
  --ep_size "$RTP_EP_SIZE" \
  --frontend_server_count 0 \
  --frontend_pre_stop_drain_seconds 0 \
  --dash_sc_grpc_pre_stop_drain_seconds 0 \
  --backend_post_frontend_drain_seconds 0 \
  --enable_fp32_lm_head "${RTP_ENABLE_FP32_LM_HEAD:-0}" \
  --max_seq_len "${RTP_MAX_SEQ_LEN:-8192}" \
  --kv_cache_mem_mb "${RTP_KV_CACHE_MEM_MB:--1}" \
  --reserver_runtime_mem_mb "${RTP_RESERVE_RUNTIME_MEM_MB:-32768}" \
  --max_context_batch_size "${RTP_MAX_CONTEXT_BATCH_SIZE:-128}" \
  --max_batch_tokens_size "${RTP_MAX_BATCH_TOKENS_SIZE:-32768}" \
  --concurrency_limit "${RTP_CONCURRENCY_LIMIT:-128}" \
  --reuse_cache "${RTP_REUSE_CACHE:-1}" \
  --enable_device_cache "${RTP_ENABLE_DEVICE_CACHE:-1}" \
  --enable_remote_cache 0 \
  --warm_up 0 \
  --enable_cuda_graph "${RTP_ENABLE_CUDA_GRAPH:-1}" \
  "$@"
