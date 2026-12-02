# SPDX-License-Identifier: Apache-2.0
"""TPU Pallas kernels for the TPU worker (lazy package facade)."""

import importlib
from typing import Any


def _load_whl_loader() -> Any:
    return importlib.import_module("._whl_loader", __name__)


def _load_rpa_v3() -> Any:
    return importlib.import_module(".rpa_v3", __name__)


_LOADERS = {
    "TPU_HEAD_SIZE_ALIGNMENT": lambda: _load_whl_loader().TPU_HEAD_SIZE_ALIGNMENT,
    "ensure_tpu_inference_loaded": lambda: _load_whl_loader().ensure_tpu_inference_loaded,
    "get_device_name": lambda: _load_whl_loader().get_device_name,
    "get_dtype_packing": lambda: _load_whl_loader().get_dtype_packing,
    "import_tokamax": lambda: _load_whl_loader().import_tokamax,
    "import_tpu_inference": lambda: _load_whl_loader().import_tpu_inference,
    "init_logger": lambda: _load_whl_loader().init_logger,
    "rpa_v3": _load_rpa_v3,
    "RpaCase": lambda: _load_rpa_v3().RpaCase,
    "get_default_block_sizes": lambda: _load_rpa_v3().get_default_block_sizes,
    "get_kv_cache_shape": lambda: _load_rpa_v3().get_kv_cache_shape,
    "get_tpu_version": lambda: _load_rpa_v3().get_tpu_version,
    "kv_cache_update": lambda: _load_rpa_v3().kv_cache_update,
    "merge_kv": lambda: _load_rpa_v3().merge_kv,
    "ragged_paged_attention": lambda: _load_rpa_v3().ragged_paged_attention,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    """Lazy re-export: nothing imports jax or kernel wheels until touched."""
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
