# SPDX-License-Identifier: Apache-2.0
"""Masked-dense MLA facade backed by ``tokamax._src.ops.masked_dense_mla``."""

from typing import Any

from ...._whl_loader import import_tokamax

_CSA_MASK = "_src.ops.masked_dense_mla.csa_mask"
_KERNEL = "_src.ops.masked_dense_mla.pallas_mosaic_tpu_kernel"

_LOADERS = {
    "csa_mask": lambda: import_tokamax(_CSA_MASK),
    "generate_mask_sc": lambda: import_tokamax(_CSA_MASK).generate_mask_sc,
    "kernel": lambda: import_tokamax(_KERNEL),
    "masked_dense_ragged_paged_attention": lambda: import_tokamax(_KERNEL).masked_dense_ragged_paged_attention,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
