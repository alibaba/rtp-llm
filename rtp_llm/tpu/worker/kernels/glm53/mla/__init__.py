# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 MLA utilities facade backed by ``tokamax._src.ops.masked_dense_mla``."""

from typing import Any

from ..._whl_loader import import_tokamax

_TOKAMAX_SUBMODULES = {
    "kv_cache_utils": "_src.ops.masked_dense_mla.kv_cache_utils",
    "scatter": "_src.ops.masked_dense_mla.scatter",
    "scatter_utils": "_src.ops.masked_dense_mla.scatter_utils",
}

__all__ = sorted(_TOKAMAX_SUBMODULES)


def __getattr__(name: str) -> Any:
    try:
        submod = _TOKAMAX_SUBMODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return import_tokamax(submod)


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
