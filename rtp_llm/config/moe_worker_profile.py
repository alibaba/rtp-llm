"""Startup topology and strategy profile validation for MoE workers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

from rtp_llm.config.moe_strategy_constants import (
    FP8_FP4_A2A_DECODE,
    FP8_FP4_EP_GATHER_REDUCE,
    normalize_moe_strategy,
)
from rtp_llm.device.cuda_capability import (
    SM120_CAPABILITY,
    participating_capability_state,
    participating_cuda_capabilities,
)
from rtp_llm.ops import RoleType, SpeculativeType

if TYPE_CHECKING:
    from rtp_llm.config.py_config_modules import PyEnvConfigs

# Speculative types whose fused engine step pads a missing prefill or decode
# phase (NormalEngine::isMTPEagle). Keep in sync with the C++ predicate.
_PHASE_PADDING_SPECULATIVE_TYPES = (
    SpeculativeType.MTP,
    SpeculativeType.EAGLE,
    SpeculativeType.DSPARK,
    SpeculativeType.DFLASH,
)


@dataclass(frozen=True)
class _WorkerProfileSpec:
    required: str
    matches: Callable[[Any, bool], bool]
    canonical_strategy: Callable[[Any], Optional[str]]


_DSV4_SM120_PROFILES: dict[RoleType, _WorkerProfileSpec] = {
    RoleType.PREFILL: _WorkerProfileSpec(
        required="TP4/CP4/DP1/EP4/world4 PREFILL",
        matches=lambda p, cp: (
            p.tp_size == 4
            and p.dp_size == 1
            and p.ep_size == 4
            and p.world_size == 4
            and cp
        ),
        canonical_strategy=lambda p: FP8_FP4_EP_GATHER_REDUCE,
    ),
    RoleType.DECODE: _WorkerProfileSpec(
        required="TP1/DP4/EP4/world4 DECODE (CP off)",
        matches=lambda p, cp: (
            p.tp_size == 1
            and p.dp_size == 4
            and p.ep_size == 4
            and p.world_size == 4
            and not cp
        ),
        canonical_strategy=lambda p: FP8_FP4_A2A_DECODE,
    ),
    RoleType.PDFUSION: _WorkerProfileSpec(
        required="TP1 DP=EP=world PDFUSION (PP1, no local CP)",
        matches=lambda p, cp: (
            p.tp_size == 1 and p.dp_size == p.ep_size == p.world_size and not cp
        ),
        canonical_strategy=lambda p: FP8_FP4_A2A_DECODE if p.dp_size > 1 else None,
    ),
}

_WORKER_PROFILE_REGISTRY: dict[
    tuple[str, tuple[int, int]], dict[RoleType, _WorkerProfileSpec]
] = {
    ("deepseek_v4", SM120_CAPABILITY): _DSV4_SM120_PROFILES,
}


def worker_profile_for_model(
    model_type: str,
    capability: Optional[tuple[int, int]] = None,
) -> Optional[dict[RoleType, _WorkerProfileSpec]]:
    """Return registered worker profile rules for ``(model_type, capability)``."""
    if capability is None:
        return _WORKER_PROFILE_REGISTRY.get((model_type, SM120_CAPABILITY))
    return _WORKER_PROFILE_REGISTRY.get((model_type, capability))


def _registered_role_specs(
    model_type: str, role: RoleType
) -> list[tuple[tuple[int, int], _WorkerProfileSpec]]:
    specs: list[tuple[tuple[int, int], _WorkerProfileSpec]] = []
    for registered_model, cap in _WORKER_PROFILE_REGISTRY:
        if registered_model == model_type:
            profiles = worker_profile_for_model(model_type, cap)
            if profiles is not None and role in profiles:
                specs.append((cap, profiles[role]))
    return specs


def _resolve_canonical_strategy(
    model_type: str,
    capability: tuple[int, int],
    role: RoleType,
    p: Any,
    moe: Any,
    spec: _WorkerProfileSpec,
) -> str:
    canonical = spec.canonical_strategy(p)
    current = normalize_moe_strategy(moe)
    if canonical is None:
        if current not in ("auto", "grouped_fp4"):
            raise ValueError(
                f"Unsupported single-GPU {model_type} ({capability}) {role} "
                f"moe_strategy={current}. Required: auto or grouped_fp4."
            )
        return current
    if current == "auto":
        moe.moe_strategy = canonical
        logging.info(
            "Resolved %s (capability=%s) %s moe_strategy to %s",
            model_type,
            capability,
            role,
            canonical,
        )
        return canonical
    if current != canonical:
        raise ValueError(
            f"Unsupported {model_type} (capability={capability}) {role} "
            f"moe_strategy={current}. Required: {canonical}."
        )
    return current


def _is_unpadded_decode_pdfusion(
    role: RoleType,
    p: Any,
    strategy: str,
    *,
    pads_phases: bool,
    cp_on: bool,
) -> bool:
    if role != RoleType.PDFUSION or strategy != FP8_FP4_A2A_DECODE:
        return False
    if pads_phases or cp_on or p.pp_size != 1 or p.tp_size != 1 or p.dp_size <= 1:
        return False
    return p.dp_size == p.ep_size == p.world_size


def _validate_execution_guards(
    role: RoleType,
    p: Any,
    strategy: str,
    *,
    cp_on: bool,
    pads_phases: bool,
    graph_on: bool,
    actual: str,
) -> None:
    if _is_unpadded_decode_pdfusion(
        role, p, strategy, pads_phases=pads_phases, cp_on=cp_on
    ):
        raise ValueError(
            f"Unsupported {FP8_FP4_A2A_DECODE} PDFUSION profile "
            f"without MTP, EAGLE, DSPARK or DFLASH speculation: {actual}. "
            "Only those modes pad a missing prefill/decode phase; use one of "
            "them or separate PREFILL/DECODE roles."
        )
    if strategy == FP8_FP4_A2A_DECODE and graph_on:
        raise ValueError(
            f"{FP8_FP4_A2A_DECODE} requires eager execution: CUDA graphs are "
            "unsupported for the DECODE and PDFUSION(DP>1) collective "
            "protocol; set enable_cuda_graph=false"
        )
    if cp_on and strategy == FP8_FP4_EP_GATHER_REDUCE and graph_on:
        raise ValueError(
            f"{FP8_FP4_EP_GATHER_REDUCE} CP{p.tp_size} PREFILL requires eager execution: "
            "CUDA graphs are unsupported for the pure context-parallel MoE "
            f"path ({actual}); set enable_cuda_graph=false"
        )


def validate_moe_worker_profile(py_env_configs: "PyEnvConfigs") -> None:
    """Validate hardware-qualified MoE worker topologies and strategies.

    Keep in sync with ``rtp_llm/cpp/normal_engine/MoeStrategyPolicy.h`` and
    ``rtp_llm/models_py/modules/factory/fused_moe/impl/cuda/strategy/fp8_fp4.py``.
    """
    model_args = py_env_configs.model_args
    model_type = str(model_args.model_type or "") if model_args is not None else ""
    role = py_env_configs.role_config.role_type
    role_specs = _registered_role_specs(model_type, role)
    if not role_specs:
        return

    p = py_env_configs.parallelism_config
    matched_cap: Optional[tuple[int, int]] = None
    spec: Optional[_WorkerProfileSpec] = None
    for cap, candidate_spec in role_specs:
        state = participating_capability_state(cap, p.local_world_size)
        if state == "mixed":
            caps = participating_cuda_capabilities(p.local_world_size)
            raise ValueError(
                f"Unsupported mixed GPU capabilities matching {cap} for "
                f"{model_type} worker: local_world_size={p.local_world_size}, "
                f"capabilities={caps}. Restrict CUDA_VISIBLE_DEVICES to homogeneous GPUs."
            )
        if state == "all":
            matched_cap = cap
            spec = candidate_spec
            break

    if matched_cap is None or spec is None:
        return

    cp_cfg = getattr(p, "prefill_cp_config", None)
    cp_on = bool(cp_cfg and cp_cfg.is_enabled())
    spec_type = py_env_configs.sp_config.type
    spec_on = spec_type != SpeculativeType.NONE
    pads_phases = spec_type in _PHASE_PADDING_SPECULATIVE_TYPES
    hw_cfg = py_env_configs.py_hw_kernel_config
    graph_on = bool(hw_cfg and hw_cfg.enable_cuda_graph)
    actual = (
        f"role={role}, pp={p.pp_size}, tp={p.tp_size}, dp={p.dp_size}, "
        f"ep={p.ep_size}, world={p.world_size}, prefill_cp={cp_on}, "
        f"speculative={spec_on}"
    )

    if p.pp_size != 1 or not spec.matches(p, cp_on):
        required = "pp_size=1 (non-PP)" if p.pp_size != 1 else spec.required
        raise ValueError(
            f"Unsupported {model_type} (capability={matched_cap}) worker profile: "
            f"{actual}. Required: {required}."
        )

    moe = py_env_configs.moe_config
    deep_ep = py_env_configs.deep_ep_config
    if bool(getattr(moe, "use_deepep_moe", False)) or (
        deep_ep is not None and deep_ep.use_deepep_moe is True
    ):
        raise ValueError(
            f"DeepEP is unsupported on capability {matched_cap} for "
            f"{model_type} workers ({actual}); remove use_deepep_moe=true"
        )
    if bool(getattr(moe, "use_mori_ep", False)) or (
        deep_ep is not None and deep_ep.use_mori_ep is True
    ):
        raise ValueError(
            f"MoriEP is unsupported on capability {matched_cap} for "
            f"{model_type} workers ({actual}); remove use_mori_ep=true"
        )

    strategy = _resolve_canonical_strategy(model_type, matched_cap, role, p, moe, spec)
    _validate_execution_guards(
        role,
        p,
        strategy,
        cp_on=cp_on,
        pads_phases=pads_phases,
        graph_on=graph_on,
        actual=actual,
    )
