"""MegaMoE recipes shared by weight preparation and execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MegaMoeExecutionPolicy:
    """Model numerical semantics, independent of the selected kernel family."""

    w1_layout: str = "up_gate"
    activation_clamp: float | None = None
    fast_math: bool = False
    activation: str = "swiglu"
    activation_beta: float | None = None
    activation_linear_beta: float | None = None


# These constants list built-in recipes only. Use the strategy predicates below
# for runtime capability checks so plugin registrations are included.
FP4_MEGA_MOE_STRATEGIES = frozenset({"mega_moe", "mega_moe_se", "mega_moe_fused"})
FP8_MEGA_MOE_STRATEGIES = frozenset({"mega_moe_fp8", "mega_moe_fp8_se"})
MEGA_MOE_STRATEGIES = FP4_MEGA_MOE_STRATEGIES | FP8_MEGA_MOE_STRATEGIES
FUSED_SHARED_STRATEGIES = frozenset(
    {"mega_moe_se", "mega_moe_fp8_se", "mega_moe_fused"}
)

_fp4_strategies = set(FP4_MEGA_MOE_STRATEGIES)
_fused_shared_strategies = set(FUSED_SHARED_STRATEGIES)


def register_prepared_fp4_strategy(name: str, *, fused_shared: bool) -> None:
    """Register an FP4 recipe at startup. Repeated declarations must agree."""
    if name in FP8_MEGA_MOE_STRATEGIES:
        raise ValueError(f"Cannot register FP8 strategy {name!r} as FP4")
    if name in _fp4_strategies:
        registered = name in _fused_shared_strategies
        if registered != fused_shared:
            raise ValueError(
                f"FP4 strategy {name!r} already has fused_shared={registered}, "
                f"requested {fused_shared}"
            )
        return
    _fp4_strategies.add(name)
    if fused_shared:
        _fused_shared_strategies.add(name)


def is_mega_moe_strategy(name: str | None) -> bool:
    return name in _fp4_strategies or name in FP8_MEGA_MOE_STRATEGIES


def is_fp4_mega_moe_strategy(name: str) -> bool:
    return name in _fp4_strategies


def has_fused_shared_experts(name: str) -> bool:
    return name in _fused_shared_strategies
