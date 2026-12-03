"""Allowlist subprocess environment builder for isolated RTP-LLM inference processes."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from rtp_llm.rl.topology import BackendTopology

# Exact environment keys safe to inherit into the inference runtime.
_EXACT_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
        "TZ",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CUDA_HOME",
        "CUDA_PATH",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "MOE_STRATEGY",
        "BATCH_INVARIANT",
        "RTP_BATCH_INVARIANT",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
    }
)

# Prefix families safe to inherit (never includes RANK/WORLD_*/MASTER_*/PYTHONPATH/CUDNN_*).
_PREFIX_ALLOWLIST = (
    "NCCL_",
    "NVSHMEM_",
    "UCX_",
    "GLOO_",
    "IBV_",
    "MLX5_",
    "DG_",
    "RTP_",
    "QWEN4_",
)

# Keys stripped from PYTORCH_*ALLOC_CONF for the serving process. The pinned keys
# exist only in newer trainer Torch. expandable_segments backs allocations with
# CUDA VMM, which cudaIpcGetMemHandle cannot export; the frozen MoE weights that
# rollout shares with the co-located trainer must stay plain cudaMalloc memory.
_TRAINER_ONLY_ALLOC_KEYS = frozenset(
    {
        "pinned_max_round_threshold_mb",
        "pinned_max_cached_size_mb",
        "expandable_segments",
    }
)
_ALLOC_CONF_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


def default_launcher_path() -> Path:
    return Path(__file__).resolve().with_name("launch_native.sh")


def _filter_alloc_conf(raw: str) -> str:
    parts = [p for p in raw.split(",") if p.strip()]
    kept = [p for p in parts if p.partition(":")[0].strip() not in _TRAINER_ONLY_ALLOC_KEYS]
    return ",".join(kept)


def build_native_environment(
    base_env: Mapping[str, str],
    topology: BackendTopology,
    node_index: int,
    incarnation: str,
    *,
    model_path: str,
    manifest_dir: str,
    rtp_python: Optional[str] = None,
    log_path: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Construct a clean allowlisted environment for spawning native RTP-LLM workers."""
    env: dict[str, str] = {}
    for key, value in base_env.items():
        if key in _EXACT_ALLOWLIST or key.startswith(_PREFIX_ALLOWLIST):
            env[key] = str(value)

    for alloc_key in _ALLOC_CONF_KEYS:
        if alloc_key in base_env:
            env[alloc_key] = str(base_env[alloc_key])

    # Explicitly strip distributed training variables even if matched by any prefix.
    for forbidden in (
        "RANK",
        "WORLD_RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "DISTRIBUTE_CONFIG_FILE",
        "PYTHONPATH",
        "CUDNN_HOME",
        "CUDNN_PATH",
    ):
        env.pop(forbidden, None)

    env.update(topology.node_environment(node_index, incarnation))
    env["RTP_MODEL_PATH"] = str(model_path)
    env["RTP_WEIGHT_MANIFEST_DIR"] = str(manifest_dir)
    if rtp_python:
        env["RTP_PYTHON"] = str(rtp_python)
    if log_path:
        env["LOG_PATH"] = str(log_path)
    if extra_env:
        for key, value in extra_env.items():
            env[str(key)] = str(value)
    for alloc_key in _ALLOC_CONF_KEYS:
        if alloc_key in env:
            filtered = _filter_alloc_conf(env[alloc_key])
            if filtered:
                env[alloc_key] = filtered
            else:
                del env[alloc_key]
    return env
