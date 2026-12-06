"""Startup topology and strategy profile validation for SM120 MoE workers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from rtp_llm.config.moe_strategy_constants import (
    FP8_FP4_PURE_CP,
    FP8_FP4_PURE_DP,
    SUPPORTED_PEER_SUM_WORLDS,
    normalize_moe_strategy,
)
from rtp_llm.device.device_type import is_cuda
from rtp_llm.ops import RoleType, SpeculativeType

if TYPE_CHECKING:
    from rtp_llm.config.py_config_modules import PyEnvConfigs

SM120_CAPABILITY = (12, 0)

# Speculative types whose fused engine step pads a missing prefill or decode
# phase (NormalEngine::isMTPEagle).
_PHASE_PADDING_SPECULATIVE_TYPES = (
    SpeculativeType.MTP,
    SpeculativeType.EAGLE,
    SpeculativeType.DSPARK,
    SpeculativeType.DFLASH,
)

# Speculative types supported by AgreedDpDecodeCoordinatorFactory.cc.
_AGREED_DECODE_SPECULATIVE_TYPES = (
    SpeculativeType.NONE,
    SpeculativeType.MTP,
    SpeculativeType.DSPARK,
)


def participating_sm120_state(local_world_size: int) -> str:
    """Return ``'all'``, ``'mixed'``, or ``'none'`` for local CUDA GPUs."""
    if not is_cuda() or not torch.cuda.is_available():
        return "none"
    count = torch.cuda.device_count()
    if count <= 0:
        return "none"
    if local_world_size == 1:
        caps = [torch.cuda.get_device_capability(torch.cuda.current_device())]
    else:
        n = min(local_world_size, count) if local_world_size > 0 else count
        caps = [torch.cuda.get_device_capability(i) for i in range(n)]
    sm120 = sum(cap == SM120_CAPABILITY for cap in caps)
    if sm120 == 0:
        return "none"
    return "all" if sm120 == len(caps) else "mixed"


def _match_sm120_dsv4_role(
    role: RoleType, p: Any, *, cp_on: bool
) -> tuple[bool, Optional[str], str]:
    """Return ``(matched, canonical_strategy, required_desc)`` for SM120 DSv4."""
    if role == RoleType.PREFILL:
        matched = (
            p.dp_size == 1
            and cp_on
            and p.local_world_size == p.world_size
            and (
                (
                    p.pp_size == 1
                    and p.tp_size == 4
                    and p.ep_size == 4
                    and p.world_size == 4
                )
                or (
                    p.pp_size == 2
                    and p.tp_size in (2, 4)
                    and p.ep_size == p.tp_size
                    and p.world_size == p.pp_size * p.tp_size
                )
            )
        )
        return (
            matched,
            FP8_FP4_PURE_CP,
            "single-host TP4/CP4/DP1/EP4/world4 (PP1) or PP2 CEP with TP=CP=stage EP in {2, 4}, DP1, world=2*TP PREFILL",
        )
    if role == RoleType.DECODE:
        matched = (
            p.pp_size == 1
            and p.tp_size == 1
            and p.dp_size in (4, 8)
            and p.ep_size == p.dp_size == p.world_size == p.local_world_size
            and not cp_on
        )
        return (
            matched,
            FP8_FP4_PURE_DP,
            "single-host TP1 DECODE with DP=EP=world in {4, 8} (CP off)",
        )
    matched = (
        p.pp_size == 1
        and p.tp_size == 1
        and p.dp_size in (1, *SUPPORTED_PEER_SUM_WORLDS)
        and p.ep_size == p.dp_size == p.world_size == p.local_world_size
        and not cp_on
    )
    canonical = FP8_FP4_PURE_DP if p.dp_size > 1 else None
    return (
        matched,
        canonical,
        "single-host TP1 DP=EP=world in {1, 2, 4, 8} PDFUSION (PP1, no local CP)",
    )


def _resolve_canonical_strategy(
    model_type: str,
    role: RoleType,
    moe: Any,
    canonical: Optional[str],
) -> str:
    current = normalize_moe_strategy(moe)
    if canonical is None:
        if current not in ("auto", "grouped_fp4"):
            raise ValueError(
                f"Unsupported single-GPU {model_type} ({SM120_CAPABILITY}) {role} "
                f"moe_strategy={current}. Required: auto or grouped_fp4."
            )
        return current
    if current == "auto":
        moe.moe_strategy = canonical
        logging.info(
            "Resolved %s (capability=%s) %s moe_strategy to %s",
            model_type,
            SM120_CAPABILITY,
            role,
            canonical,
        )
        return canonical
    if current != canonical:
        raise ValueError(
            f"Unsupported {model_type} (capability={SM120_CAPABILITY}) {role} "
            f"moe_strategy={current}. Required: {canonical}."
        )
    return current


def _has_fp8_kv_cache(py_env_configs: Any) -> bool:
    try:
        kv_cfg = py_env_configs.kv_cache_config
    except AttributeError:
        kv_cfg = None
    if kv_cfg is None:
        return False
    try:
        return bool(kv_cfg.fp8_kv_cache)
    except AttributeError:
        return False


def _validate_cep_prefill_config(
    py_env_configs: Any, p: Any, *, graph_on: bool
) -> None:
    if graph_on:
        raise ValueError("CEP PP2 prefill requires eager execution")
    if not p.prefill_cp_config.kv_cache_sharded:
        raise ValueError("CEP PP2 requires CP-sharded KV cache for PD handoff")
    if py_env_configs.sp_config.type not in (
        SpeculativeType.NONE,
        SpeculativeType.MTP,
        SpeculativeType.DSPARK,
    ):
        raise ValueError("CEP PP2 supports ordinary prefill, MTP and DSpARK")
    try:
        eplb_cfg = py_env_configs.eplb_config
    except AttributeError:
        eplb_cfg = None
    if eplb_cfg is not None and eplb_cfg.enable_eplb():
        raise ValueError("CEP PP2 requires fixed expert ownership")
    try:
        kv_cfg = py_env_configs.kv_cache_config
    except AttributeError:
        kv_cfg = None
    try:
        remote_cache = bool(kv_cfg.enable_remote_cache) if kv_cfg is not None else False
    except AttributeError:
        remote_cache = False
    if remote_cache:
        raise ValueError("CEP PP2 does not support remote prefix cache")
    if not _has_fp8_kv_cache(py_env_configs):
        raise ValueError("CEP PP2 requires fp8_kv_cache=True")


def _validate_agreed_dp_decode_prereqs(
    py_env_configs: Any, spec_type: SpeculativeType
) -> None:
    if not _has_fp8_kv_cache(py_env_configs):
        raise ValueError("SM120 DSv4 agreed decode graphs require fp8_kv_cache=True")
    if spec_type not in _AGREED_DECODE_SPECULATIVE_TYPES:
        raise ValueError(
            f"SM120 DSv4 agreed decode graphs do not support speculative type "
            f"{spec_type}; supported: NONE, MTP, DSPARK"
        )


def validate_moe_worker_profile(py_env_configs: "PyEnvConfigs") -> None:
    """Resolve and validate hardware-qualified SM120 DeepSeek-V4 MoE worker profiles."""
    model_args = py_env_configs.model_args
    model_type = str(model_args.model_type or "") if model_args is not None else ""
    role = py_env_configs.role_config.role_type
    if model_type != "deepseek_v4" or role not in (
        RoleType.PREFILL,
        RoleType.DECODE,
        RoleType.PDFUSION,
    ):
        return

    p = py_env_configs.parallelism_config
    state = participating_sm120_state(p.local_world_size)
    if state == "mixed":
        raise ValueError(
            f"Unsupported mixed GPU capabilities matching {SM120_CAPABILITY} for "
            f"{model_type} worker: local_world_size={p.local_world_size}. "
            "Restrict CUDA_VISIBLE_DEVICES to homogeneous GPUs."
        )
    if state != "all":
        return

    try:
        cp_cfg = p.prefill_cp_config
    except AttributeError:
        cp_cfg = None
    cp_on = bool(cp_cfg and cp_cfg.is_enabled())
    spec_type = py_env_configs.sp_config.type
    pads_phases = spec_type in _PHASE_PADDING_SPECULATIVE_TYPES
    hw_cfg = py_env_configs.py_hw_kernel_config
    graph_on = bool(hw_cfg and hw_cfg.enable_cuda_graph)
    actual = (
        f"role={role}, pp={p.pp_size}, tp={p.tp_size}, dp={p.dp_size}, "
        f"ep={p.ep_size}, world={p.world_size}, local_world={p.local_world_size}, "
        f"prefill_cp={cp_on}, speculative={spec_type != SpeculativeType.NONE}"
    )

    is_cep_pp2 = role == RoleType.PREFILL and p.pp_size == 2
    matched, canonical, required_desc = _match_sm120_dsv4_role(role, p, cp_on=cp_on)
    if not matched:
        required = (
            "pp_size=1 outside the CEP PP2 PREFILL profile"
            if p.pp_size != 1 and not is_cep_pp2
            else required_desc
        )
        raise ValueError(
            f"Unsupported {model_type} (capability={SM120_CAPABILITY}) worker profile: "
            f"{actual}. Required: {required}."
        )

    moe = py_env_configs.moe_config
    deep_ep = py_env_configs.deep_ep_config
    try:
        moe_use_deepep = bool(moe.use_deepep_moe)
    except AttributeError:
        moe_use_deepep = False
    if moe_use_deepep or (deep_ep is not None and deep_ep.use_deepep_moe is True):
        raise ValueError(
            f"DeepEP is unsupported on capability {SM120_CAPABILITY} ({actual}); "
            "remove use_deepep_moe=true"
        )
    try:
        moe_use_mori = bool(moe.use_mori_ep)
    except AttributeError:
        moe_use_mori = False
    if moe_use_mori or (deep_ep is not None and deep_ep.use_mori_ep is True):
        raise ValueError(
            f"MoriEP is unsupported on capability {SM120_CAPABILITY} ({actual}); "
            "remove use_mori_ep=true"
        )

    if is_cep_pp2:
        _validate_cep_prefill_config(py_env_configs, p, graph_on=graph_on)

    strategy = _resolve_canonical_strategy(model_type, role, moe, canonical)
    try:
        raw_phy2log_path = model_args.phy2log_path
    except AttributeError:
        raw_phy2log_path = None
    phy2log_path = str(raw_phy2log_path or "").strip()
    if phy2log_path:
        raise ValueError(
            f"SM120 {model_type} profile (strategy={strategy}) requires identity expert "
            f"placement and does not support phy2log_path={phy2log_path!r}"
        )
    if (
        role == RoleType.PDFUSION
        and strategy == FP8_FP4_PURE_DP
        and not pads_phases
        and p.dp_size > 1
    ):
        raise ValueError(
            f"Unsupported {FP8_FP4_PURE_DP} PDFUSION profile without MTP, EAGLE, "
            f"DSPARK or DFLASH speculation: {actual}. Use one of them or separate "
            "PREFILL/DECODE roles."
        )
    if strategy == FP8_FP4_PURE_DP and graph_on and role != RoleType.DECODE:
        raise ValueError(
            f"{FP8_FP4_PURE_DP} requires eager execution except on dedicated "
            "DeepSeek-V4 DECODE workers with agreed CUDA graphs; "
            "set enable_cuda_graph=false"
        )
    if role == RoleType.DECODE and strategy == FP8_FP4_PURE_DP and graph_on:
        _validate_agreed_dp_decode_prereqs(py_env_configs, spec_type)
        hw_cfg.enable_agreed_dp_decode = True
        logging.info(
            "Enabled agreed DP decode graph execution for %s (capability=%s)",
            model_type,
            SM120_CAPABILITY,
        )
    if cp_on and strategy == FP8_FP4_PURE_CP and graph_on:
        raise ValueError(
            f"{FP8_FP4_PURE_CP} CP{p.tp_size} PREFILL requires eager execution: "
            "CUDA graphs are unsupported for the pure context-parallel MoE "
            f"path ({actual}); set enable_cuda_graph=false"
        )
