"""Canonical FP8/FP4 MoE strategy names and peer-sum layout constants."""

FP8_FP4_PURE_CP = "fp8_fp4_pure_cp"
FP8_FP4_PURE_DP = "fp8_fp4_pure_dp"
SUPPORTED_PEER_SUM_WORLDS = (2, 4, 8)


def normalize_moe_strategy(moe_config: object) -> str:
    """Return trimmed strategy string, defaulting unset or blank values to 'auto'."""
    try:
        raw = moe_config.moe_strategy  # type: ignore[attr-defined]
    except AttributeError:
        raw = "auto"
    return (raw.strip() if str in type(raw).__mro__ else "") or "auto"
