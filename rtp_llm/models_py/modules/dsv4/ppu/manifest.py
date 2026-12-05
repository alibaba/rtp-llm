"""Configuration gates for the DeepSeek V4 Flash PPU implementation."""

import os
from typing import NamedTuple

DECODE_ATTN_PROFILES = ("auto", "large_ep_full")


class SupportResult(NamedTuple):
    supported: bool
    reason: str = ""


def _check_execution_options(options, required):
    for key, expected in required.items():
        if key not in options or options[key] != expected:
            return SupportResult(False, f"requires {key}={expected}")
    return SupportResult(True)


def _resolve_decode_attn_profile(options, p):
    for sw in ("DSV4_PPU_WOA_SMALL_TILE", "DSV4_PPU_HCA_SPLIT"):
        if sw in options:
            raise ValueError(
                f"{sw} was removed; set DSV4_PPU_DECODE_ATTN_PROFILE=large_ep_full instead"
            )
    prof = (
        options["DSV4_PPU_DECODE_ATTN_PROFILE"]
        if "DSV4_PPU_DECODE_ATTN_PROFILE" in options
        else "auto"
    )
    if prof not in DECODE_ATTN_PROFILES:
        raise ValueError(
            f"DSV4_PPU_DECODE_ATTN_PROFILE must be one of {DECODE_ATTN_PROFILES}, got {prof!r}"
        )
    if prof != "auto" and not (p.ep_size in (16, 32) and p.tp_size == 1):
        raise ValueError(
            f"DSV4_PPU_DECODE_ATTN_PROFILE=large_ep_full requires EP16/32 with TP1, got EP{p.ep_size}/TP{p.tp_size}"
        )
    return prof


def validate_cache_config(kv_cache_config):
    if (
        kv_cache_config is not None
        and kv_cache_config.reuse_cache
        and os.environ.get("DSV4_PPU_PREFIX_REUSE") != "1"
    ):
        raise ValueError(
            "PPU DSV4 prefix reuse requires experimental DSV4_PPU_PREFIX_REUSE=1"
        )


def build_provider(mc, p, moe_cfg, max_bs):
    from rtp_llm.ops import KvCacheDataType

    role, draft, ac = (
        p.role_type.name,
        mc.model_type == "deepseek_v4_mtp",
        mc.attn_config,
    )
    if (
        mc.hidden_size != 4096
        or mc.num_layers != (1 if draft else 43)
        or mc.model_type not in ("deepseek_v4", "deepseek_v4_mtp")
        or (draft and list(ac.layer_compress_ratios) != [0])
    ):
        raise ValueError("PPU supports DeepSeek V4 Flash and its single SWA MTP layer")
    if role not in ("PREFILL", "DECODE"):
        raise ValueError(
            f"PPU DSV4 requires separate Prefill and Decode roles, got {role}"
        )
    if p.pp_size != 1 or p.prefill_cp_config.is_enabled():
        raise ValueError("PPU DSV4 requires PP1 with CP disabled")
    if p.world_size != p.tp_size * p.dp_size:
        raise ValueError("PPU DSV4 requires world_size=TP*DP")
    if p.ep_size not in (1, p.world_size):
        raise ValueError("PPU DSV4 requires EP1 or EP=world_size")
    if p.ep_size == 1 and p.dp_size != 1:
        raise ValueError("PPU DSV4 EP1 requires DP1")
    if role == "DECODE" and p.ep_size == 1:
        raise ValueError("PPU DSV4 Decode requires EP=world_size>1")
    if ac.kv_cache_dtype != KvCacheDataType.FP8:
        raise ValueError("PPU DSV4 requires FP8 KV and FP4 indexer cache")
    if ac.kernel_tokens_per_block != 256 or ac.tokens_per_block != 256:
        raise ValueError(
            "PPU DSV4 requires matching 256-token physical and kernel blocks"
        )
    if mc.gen_num_per_cycle not in (0, 1, 2, 3):
        raise ValueError("PPU DSV4 supports MTP depths 1 through 3")
    if mc.lora_infos or mc.eplb_config.enable_eplb():
        raise ValueError("PPU DSV4 LoRA and EPLB are not qualified")
    if (p.ep_size > 1 or role == "DECODE") and not (
        moe_cfg.use_deepep_moe
        and moe_cfg.use_deepep_low_latency == (role == "DECODE")
        and not moe_cfg.use_deepep_internode
        and not moe_cfg.use_all_gather
    ):
        raise ValueError(
            "PPU DSV4 requires single-node engine-owned DeepEP for this role"
        )
    if role == "DECODE" and not 0 < max_bs <= 128:
        raise ValueError("PPU DSV4 Decode batch capacity must be in 1..128")
    req = DECODE_EXECUTION_OPTIONS if role == "DECODE" else PREFILL_EXECUTION_OPTIONS
    opts = {**req, **{k: v for k, v in os.environ.items() if k.startswith("DSV4_")}}
    sup = _check_execution_options(opts, req)
    if not sup.supported:
        raise ValueError(sup.reason)
    if role == "DECODE":
        from rtp_llm.models_py.modules.dsv4.ppu.ppu_decode_provider import (
            PpuDecodeProvider,
        )

        prof = _resolve_decode_attn_profile(opts, p)
        return PpuDecodeProvider(
            opts, ep_size=p.ep_size, tp_size=p.tp_size, attn_profile=prof
        )
    from rtp_llm.models_py.modules.dsv4.ppu.ppu_module_provider import PpuModuleProvider

    return PpuModuleProvider(opts)


_COMMON_EXECUTION_OPTIONS = {
    "DSV4_HC_IMPL": "hybrid",
    "DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm_deterministic",
    "DSV4_MHC_POST_BACKEND": "tilelang",
    "DSV4_PPU_SGLANG_MOE": "1",
    "DSV4_PPU_SGLANG_WO_A": "1",
    "DSV4_MOE_SHARED_EXPERT_OVERLAP": "0",
}

PREFILL_EXECUTION_OPTIONS = {
    **_COMMON_EXECUTION_OPTIONS,
    "DSV4_PPU_TP_COMM_WARMUP": "1",
    "DSV4_PPU_SHARED_QKV_QUANT": "0",
    "DSV4_MOE_SCALE_GATHER_FUSED": "1",
}

DECODE_EXECUTION_OPTIONS = {
    **_COMMON_EXECUTION_OPTIONS,
    "DSV4_PPU_TP_COMM_WARMUP": "0",
    "DSV4_PPU_DECODE_HC_REDUCTION": "fused",
    "DSV4_PPU_DECODE_HC_NORM": "fused",
    "DSV4_PPU_DECODE_FP8_QUANT": "v2",
    "DSV4_PPU_DECODE_QKV": "merged",
    "DSV4_PPU_DECODE_INDEXER": "overlap",
    "DSV4_PPU_DECODE_ATTN_MODE": "overlap",
    "DSV4_SHARED_EXPERT_MODE": "overlap",
    "DSV4_PPU_DECODE_SHARED_SCHEDULE": "before_route",
    "DSV4_PPU_DECODE_MOE_OUTPUT": "bf16",
    "DSV4_PPU_DECODE_METADATA": "reference",
    "DSV4_PPU_DECODE_ROPE": "reference",
    "DSV4_PPU_DECODE_MOE_HINT": "capacity",
}
