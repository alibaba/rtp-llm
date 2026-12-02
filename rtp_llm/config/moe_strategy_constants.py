"""Canonical FP8/FP4 MoE strategy names and transport predicates."""

from rtp_llm.config.mega_moe import MEGA_MOE_STRATEGIES

FP8_FP4_EP_GATHER_REDUCE = "fp8_fp4_ep_gather_reduce"
FP8_FP4_A2A_DECODE = "fp8_fp4_a2a_decode"
WORLD_SCOPED_EP_STRATEGIES = frozenset({FP8_FP4_EP_GATHER_REDUCE, FP8_FP4_A2A_DECODE})


def normalize_moe_strategy(moe_config: object) -> str:
    """Return trimmed strategy string, defaulting unset or blank values to 'auto'."""
    raw = getattr(moe_config, "moe_strategy", "auto")
    return (raw.strip() if isinstance(raw, str) else "") or "auto"


def moe_requires_deepep(moe_config: object) -> bool:
    """Whether the configured MoE transport requires DeepEP initialization."""
    if moe_config is None:
        return False
    return (
        bool(getattr(moe_config, "use_deepep_moe", False))
        and not bool(getattr(moe_config, "use_all_gather", False))
        and normalize_moe_strategy(moe_config) not in MEGA_MOE_STRATEGIES
    )
