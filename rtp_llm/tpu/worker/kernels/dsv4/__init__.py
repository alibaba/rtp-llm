# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4 (DSA) TPU Pallas kernels facade backed by ``tokamax`` and ``tpu-inference``."""

import importlib
from typing import Any

from .._whl_loader import import_tokamax, import_tpu_inference


def _load_streamindex_topk() -> Any:
    return importlib.import_module(
        "..glm53.deepseek_v4.streamindex_topk", __name__
    ).streamindex_topk


_LOADERS = {
    "csa_gather": lambda: import_tokamax("_src.ops.csa_gather.pallas_mosaic_tpu_kernel").csa_gather,
    "mla_sliding_window_ragged_paged_attention": (
        lambda: import_tokamax("_src.ops.experimental.mla_swa.pallas_mosaic_tpu_kernel")
        .mla_sliding_window_ragged_paged_attention
    ),
    "get_sparse_kv_cache_shape": (
        lambda: import_tokamax("_src.ops.sparse_mla.pallas_mosaic_tpu_kernel").get_kv_cache_shape
    ),
    "sparse_ragged_paged_attention": (
        lambda: import_tokamax("_src.ops.sparse_mla.pallas_mosaic_tpu_kernel").sparse_ragged_paged_attention
    ),
    "mhc_post": lambda: import_tokamax("_src.ops.mhc.post_kernel").mhc_post,
    "mhc_post_2d": lambda: import_tokamax("_src.ops.mhc.post_kernel").mhc_post_2d,
    "mhc_pre": lambda: import_tokamax("_src.ops.mhc.pre_kernel").mhc_pre,
    "mhc_pre_mixes": lambda: import_tokamax("_src.ops.mhc.pre_kernel").mhc_pre_mixes,
    "mhc_pre_gates": lambda: import_tokamax("_src.ops.mhc.utils").mhc_pre_gates,
    "qnorm_rope": lambda: import_tokamax("_src.ops.deepseek_rope.pallas_mosaic_tpu_kernel").qnorm_rope,
    "rope": lambda: import_tokamax("_src.ops.deepseek_rope.pallas_mosaic_tpu_kernel").rope,
    "rope_quant": lambda: import_tokamax("_src.ops.deepseek_rope.pallas_mosaic_tpu_kernel").rope_quant,
    "mla_ragged_paged_attention": (
        lambda: import_tpu_inference("kernels.experimental.deepseek_v4.core_attention.mla")
        .mla_ragged_paged_attention
    ),
    "fused_reverse_rope_wo_a_projection": (
        lambda: import_tpu_inference("kernels.experimental.deepseek_v4.o_projection")
        .fused_reverse_rope_wo_a_projection
    ),
    "gather_cos_sin": (
        lambda: import_tpu_inference("kernels.experimental.deepseek_v4.o_projection").gather_cos_sin
    ),
    "wo_a_projection": (
        lambda: import_tpu_inference("kernels.experimental.deepseek_v4.o_projection").wo_a_projection
    ),
    "streamindex_topk": _load_streamindex_topk,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
