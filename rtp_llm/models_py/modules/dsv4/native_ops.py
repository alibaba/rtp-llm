"""Resolve V4's compute operators on use, not when reading checkpoint weights."""

from functools import lru_cache

_RTP_LLM_OPS = None


def _ops():
    global _RTP_LLM_OPS
    ops = _RTP_LLM_OPS
    if ops is None:
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        _RTP_LLM_OPS = rtp_llm_ops
        ops = rtp_llm_ops
    return ops


@lru_cache(maxsize=1)
def has_topk_v3() -> bool:
    try:
        _ops().topk_v3
    except (AttributeError, ImportError, OSError):
        return False
    return True


@lru_cache(maxsize=1)
def has_fast_prefill_topk() -> bool:
    try:
        _ops().fast_topk_v2_variable
    except (AttributeError, ImportError, OSError):
        return False
    return True


def require_serving_bindings():
    """Fail before staging weights if the serving ABI is missing or incompatible."""
    from rtp_llm.ops.compute_ops import (  # noqa: F401 - validate the actual ABI
        PyModelInputs,
        PyModelOutputs,
        rtp_llm_ops,
    )


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    # Resolve dynamically from the cached rtp_llm_ops module without pinning
    # individual symbols in globals(), so unittest.mock.patch.object on either
    # rtp_llm.ops.compute_ops.rtp_llm_ops or native_ops takes effect.
    ops = vars(_ops())
    if name in ops:
        return ops[name]
    if "__getattr__" in ops:
        return ops["__getattr__"](name)
    raise AttributeError(f"rtp_llm_ops has no attribute {name!r}")
