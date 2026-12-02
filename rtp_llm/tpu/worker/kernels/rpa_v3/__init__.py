# SPDX-License-Identifier: Apache-2.0
"""Ragged paged attention (RPA) v3 facade backed by ``tpu-inference`` wheel."""

from typing import Any, Optional

from .._whl_loader import import_tpu_inference

_K = "kernels.ragged_paged_attention.v3.kernel"
_U = "kernels.ragged_paged_attention.v3.util"
_T = "kernels.ragged_paged_attention.v3.tuned_block_sizes"
_V2 = "kernels.ragged_paged_attention.v2.ragged_kv_cache_update"

_LOADERS = {
    "RpaCase": lambda: import_tpu_inference(_K).RpaCase,
    "get_default_block_sizes": lambda: import_tpu_inference(_K).get_default_block_sizes,
    "get_kv_cache_shape": lambda: import_tpu_inference(_K).get_kv_cache_shape,
    "merge_kv": lambda: import_tpu_inference(_K).merge_kv,
    "kv_cache_update": lambda: import_tpu_inference(_V2).kv_cache_update,
    "align_to": lambda: import_tpu_inference(_U).align_to,
    "cdiv": lambda: import_tpu_inference(_U).cdiv,
    "get_dtype_packing": lambda: import_tpu_inference(_U).get_dtype_packing,
    "get_tpu_version": lambda: import_tpu_inference(_U).get_tpu_version,
    "next_power_of_2": lambda: import_tpu_inference(_U).next_power_of_2,
    "TUNED_BLOCK_SIZES": lambda: import_tpu_inference(_T).TUNED_BLOCK_SIZES,
    "get_lookup_keys": lambda: import_tpu_inference(_T).get_lookup_keys,
    "get_tuned_block_sizes": lambda: import_tpu_inference(_T).get_tuned_block_sizes,
}

__all__ = sorted(tuple(_LOADERS) + ("ragged_paged_attention",))


def ragged_paged_attention(
    queries: Any,
    keys: Any,
    values: Any,
    kv_cache: Any,
    kv_lens: Any,
    page_indices: Any,
    cu_q_lens: Any,
    distribution: Any,
    *,
    skip_kv_update: bool = False,
    update_kv_cache: Optional[bool] = None,
    chunk_prefill_size: Optional[int] = None,
    p_block_sizes: Any = None,
    m_block_sizes: Any = None,
    **kwargs: Any,
) -> Any:
    """Thin adapter over ``tpu_inference`` RPA v3 preserving ``skip_kv_update`` and ``[0, n, n]`` routing."""
    import jax.numpy as jnp

    kernel_mod = import_tpu_inference("kernels.ragged_paged_attention.v3.kernel")
    eff_update = (not skip_kv_update) if update_kv_cache is None else bool(update_kv_cache)
    eff_dist = distribution
    eff_m_block = m_block_sizes
    if chunk_prefill_size is None:
        eff_dist = jnp.stack([distribution[0], distribution[0], distribution[2]])
        if eff_m_block is None and p_block_sizes is not None:
            eff_m_block = p_block_sizes
    return kernel_mod.ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        eff_dist,
        update_kv_cache=eff_update,
        chunk_prefill_size=chunk_prefill_size,
        p_block_sizes=p_block_sizes,
        m_block_sizes=eff_m_block,
        **kwargs,
    )


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
