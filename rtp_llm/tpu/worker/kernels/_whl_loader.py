# SPDX-License-Identifier: Apache-2.0
"""Lightweight wheel loaders for ``tokamax`` and ``tpu_inference`` kernels."""

import importlib
import importlib.util
import logging
import sys
import types
from typing import Any, Optional

TPU_HEAD_SIZE_ALIGNMENT = 128

__all__ = [
    "TPU_HEAD_SIZE_ALIGNMENT",
    "ensure_tpu_inference_loaded",
    "get_device_name",
    "get_dtype_packing",
    "get_mesh_shape_product",
    "import_tokamax",
    "import_tpu_inference",
    "init_logger",
]


class _OnceLogger:
    """Stdlib logger facade adding ``*_once`` helpers expected by wheel kernels."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._seen: set = set()

    def _log_once(self, level: int, msg: Any, *args: Any, **kwargs: Any) -> None:
        if msg not in self._seen:
            self._seen.add(msg)
            self._logger.log(level, msg, *args, **kwargs)

    def debug_once(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._log_once(logging.DEBUG, msg, *args, **kwargs)

    def info_once(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._log_once(logging.INFO, msg, *args, **kwargs)

    def warning_once(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._log_once(logging.WARNING, msg, *args, **kwargs)

    def error_once(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._log_once(logging.ERROR, msg, *args, **kwargs)

    def debug(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.debug(msg, *args, **kwargs)

    def info(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def warn(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.error(msg, *args, **kwargs)

    def exception(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.exception(msg, *args, **kwargs)

    def critical(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.critical(msg, *args, **kwargs)

    def log(self, level: int, msg: Any, *args: Any, **kwargs: Any) -> None:
        self._logger.log(level, msg, *args, **kwargs)

    def isEnabledFor(self, level: int) -> bool:
        return self._logger.isEnabledFor(level)

    def getEffectiveLevel(self) -> int:
        return self._logger.getEffectiveLevel()

    def setLevel(self, level: Any) -> None:
        self._logger.setLevel(level)

    def addHandler(self, hdlr: Any) -> None:
        self._logger.addHandler(hdlr)

    def removeHandler(self, hdlr: Any) -> None:
        self._logger.removeHandler(hdlr)

    @property
    def name(self) -> str:
        return self._logger.name

    @property
    def level(self) -> int:
        return self._logger.level

    @property
    def handlers(self) -> Any:
        return self._logger.handlers

    @property
    def propagate(self) -> bool:
        return self._logger.propagate

    @propagate.setter
    def propagate(self, value: bool) -> None:
        self._logger.propagate = value


def init_logger(name: str) -> _OnceLogger:
    """Return a stdlib-backed logger supporting ``*_once`` methods."""
    return _OnceLogger(logging.getLogger(name))


def get_device_name(num_devices: Optional[int] = None) -> str:
    """Return the normalized TPU generation string (e.g. ``'TPU v7'``)."""
    import jax

    kind = jax.devices()[0].device_kind
    if "TPU" not in kind:
        raise RuntimeError("Expected TPU devices")
    suffix = ""
    if kind.endswith(" lite"):
        kind = kind[: -len(" lite")]
        suffix = "e"
    elif kind.endswith(("e", "p", "i")):
        suffix = kind[-1]
        kind = kind[:-1]
    if kind.startswith("TPU7"):
        kind = "TPU v7"
    elif kind.startswith("TPU8"):
        kind = "TPU v8"
    assert kind[:-1] == "TPU v", kind
    kind += suffix
    if num_devices is not None:
        kind += f"-{num_devices}"
    return kind


def get_dtype_packing(dtype: Any) -> int:
    """Return the number of ``dtype`` elements packed into one 32-bit word."""
    from jax._src import dtypes as jax_dtypes

    return 32 // jax_dtypes.itemsize_bits(dtype)


def get_mesh_shape_product(mesh: Any, axes: Any) -> int:
    """Return product of ``mesh.shape`` sizes for ``axes`` (1 when missing/None)."""
    if axes is None:
        return 1
    axis_list = [axes] if type(axes) is str else list(axes)
    prod = 1
    for ax in axis_list:
        if ax is not None and ax in mesh.shape:
            prod *= int(mesh.shape[ax])
    return prod


class _StubShardingAxisName:
    """Lightweight ``tpu_inference.layers.common.sharding.ShardingAxisName`` stub."""

    SEQUENCE = ("data", "attn_dp", "attn_dp_expert")
    ATTN_DATA = ("data", "pcp", "attn_dp", "attn_dp_expert")
    ATTN_DATA_EXPERT = ("attn_dp_expert", "expert")
    MLP_DATA = ("data", "attn_dp", "attn_dp_expert")
    ATTN_HEAD = ("model", "expert", "dcp")
    KV_HEAD = ("model", "expert")
    ATTN_TENSOR = None
    MLP_TENSOR = ("attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")
    MOE_TENSOR = ("attn_dp", "model", "dcp", "pcp")
    EXPERT = ("attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")
    EXPERT_DATA = ("data", "attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")
    VOCAB = ("attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")
    MODEL = "model"
    MODEL_1 = "model"
    MODEL_2 = "expert"
    BATCH = ("data", "attn_dp", "attn_dp_expert")
    KV_CONTEXT = ("pcp", "dcp")
    PREFILL_CONTEXT = "pcp"
    VIT_BATCH = ("data", "attn_dp", "attn_dp_expert")
    VIT_MODEL = "model"


def ensure_tpu_inference_loaded() -> None:
    """Register ``tpu_inference`` wheel search path without running its ``__init__``."""
    if (
        "tpu_inference.utils" in sys.modules
        and "tpu_inference.logger" in sys.modules
        and "tpu_inference.layers.common.sharding" in sys.modules
    ):
        return
    if "tpu_inference" not in sys.modules:
        spec = importlib.util.find_spec("tpu_inference")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(
                "tpu-inference wheel is required for TPU Pallas kernels; "
                "install tpu-inference==0.34.0 (--no-deps)"
            )
        pkg = types.ModuleType("tpu_inference")
        pkg.__path__ = list(spec.submodule_search_locations)
        pkg.__package__ = "tpu_inference"
        pkg.__file__ = spec.origin
        pkg.__spec__ = spec
        sys.modules["tpu_inference"] = pkg

    if "tpu_inference.logger" not in sys.modules:
        logger_mod = types.ModuleType("tpu_inference.logger")
        logger_mod.init_logger = init_logger  # type: ignore[attr-defined]
        sys.modules["tpu_inference.logger"] = logger_mod

    if "tpu_inference.utils" not in sys.modules:
        utils_mod = types.ModuleType("tpu_inference.utils")
        utils_mod.TPU_HEAD_SIZE_ALIGNMENT = TPU_HEAD_SIZE_ALIGNMENT  # type: ignore[attr-defined]
        utils_mod.get_device_name = get_device_name  # type: ignore[attr-defined]
        utils_mod.get_dtype_packing = get_dtype_packing  # type: ignore[attr-defined]
        utils_mod.get_mesh_shape_product = get_mesh_shape_product  # type: ignore[attr-defined]
        sys.modules["tpu_inference.utils"] = utils_mod

    if "tpu_inference.layers" not in sys.modules:
        layers_mod = types.ModuleType("tpu_inference.layers")
        layers_mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules["tpu_inference.layers"] = layers_mod

    if "tpu_inference.layers.common" not in sys.modules:
        common_mod = types.ModuleType("tpu_inference.layers.common")
        common_mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules["tpu_inference.layers.common"] = common_mod

    if "tpu_inference.layers.common.sharding" not in sys.modules:
        shard_mod = types.ModuleType("tpu_inference.layers.common.sharding")
        shard_mod.ShardingAxisName = _StubShardingAxisName  # type: ignore[attr-defined]
        shard_mod.MESH_AXIS_NAMES = ("data", "attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")  # type: ignore[attr-defined]
        shard_mod.MESH_AXIS_NAMES_2D = ("data", "model")  # type: ignore[attr-defined]
        sys.modules["tpu_inference.layers.common.sharding"] = shard_mod


def import_tpu_inference(submodule: str) -> Any:
    """Import ``tpu_inference.<submodule>`` directly from the installed wheel."""
    ensure_tpu_inference_loaded()
    return importlib.import_module(f"tpu_inference.{submodule}")


def import_tokamax(submodule: str) -> Any:
    """Import ``tokamax.<submodule>`` directly from the installed wheel."""
    return importlib.import_module(f"tokamax.{submodule}")
