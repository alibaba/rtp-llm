"""Model-specific reasoning effort validation without JSON type coercion."""

from typing import Any

V41_EFFORT_BUDGETS = {
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}


def normalize_v41_reasoning_effort(value: Any) -> int:
    # The request converter handles `none` as a thinking switch. Explicitly
    # enabled thinking with `none` uses the recipe's default effort.
    if value is None or value == "none":
        return 75
    match value:
        case bool():
            pass
        case int() if 1 <= value <= 100:
            return value
        case str() if value in V41_EFFORT_BUDGETS:
            return V41_EFFORT_BUDGETS[value]
    raise ValueError(
        "reasoning_effort must be an integer in 1..100 or "
        "none/minimal/low/medium/high/xhigh/max"
    )


INKLING2_EFFORT_LEVELS = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}


def normalize_inkling2_reasoning_effort(value: Any) -> float:
    if value is None:
        return 0.9
    match value:
        case bool():
            pass
        case int() | float() if 0.0 <= float(value) <= 0.99:
            return float(value)
        case str() if value in INKLING2_EFFORT_LEVELS:
            return INKLING2_EFFORT_LEVELS[value]
    raise ValueError(
        "reasoning_effort must be a number in [0.0, 0.99] or "
        "none/minimal/low/medium/high/xhigh/max"
    )


HY4_EFFORT_VALUES = {
    "no_think": "no_think",
    "none": "no_think",
    "minimal": "no_think",
    "low": "high",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def normalize_hy4_reasoning_effort(value: Any) -> str:
    """Normalize OpenAI / Mint reasoning_effort values into Hy4's ``no_think|high|max`` enum."""
    if value is None:
        return "high"
    match value:
        case bool():
            pass
        case int() if 1 <= value <= 100:
            return "max" if value >= 90 else "high"
        case str() if value in HY4_EFFORT_VALUES:
            return HY4_EFFORT_VALUES[value]
    raise ValueError(
        "reasoning_effort must be an integer in 1..100 or "
        "no_think/none/minimal/low/medium/high/xhigh/max"
    )


ERNIE55_EFFORT_VALUES = {
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def normalize_ernie55_reasoning_effort(value: Any) -> str:
    """Normalize OpenAI / Mint reasoning_effort values into ERNIE-5.5's ``none|low|medium|high`` enum."""
    if value is None:
        return "high"
    match value:
        case bool():
            pass
        case int() if 1 <= value <= 100:
            if value <= 33:
                return "low"
            if value <= 66:
                return "medium"
            return "high"
        case str() if value in ERNIE55_EFFORT_VALUES:
            return ERNIE55_EFFORT_VALUES[value]
    raise ValueError(
        "reasoning_effort must be an integer in 1..100 or "
        "none/minimal/low/medium/high/xhigh/max"
    )


def validate_reasoning_effort_for_model(value: Any, model_type: str) -> None:
    if model_type in ("deepseek_v41", "deepseek_v41_dspark"):
        normalize_v41_reasoning_effort(value)
    elif model_type in ("inkling2", "inkling2_loop"):
        normalize_inkling2_reasoning_effort(value)
    elif model_type in (
        "hy_v4_flash",
        "hy_v4_flash_dfly",
        "hy_v4",
        "hy_v4_dfly",
        "hy_v4_vl",
    ):
        normalize_hy4_reasoning_effort(value)
    elif model_type in ("ernie5_5", "ernie5_5_moe"):
        normalize_ernie55_reasoning_effort(value)
    elif value is not None:
        match value:
            case str():
                return None
            case _:
                raise ValueError("reasoning_effort must be a string for this model")
