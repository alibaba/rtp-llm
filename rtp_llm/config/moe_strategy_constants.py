"""Canonical FP8/FP4 MoE strategy names and peer-sum layout constants."""

FP8_FP4_PURE_CP = "fp8_fp4_pure_cp"
FP8_FP4_PURE_DP = "fp8_fp4_pure_dp"
SUPPORTED_PEER_SUM_WORLDS = (2, 4, 8)


def normalize_moe_strategy(moe_config: object) -> str:
    """Return trimmed strategy string, defaulting unset or blank values to 'auto'."""
    raw = getattr(moe_config, "moe_strategy", "auto")
    return (raw.strip() if isinstance(raw, str) else "") or "auto"
