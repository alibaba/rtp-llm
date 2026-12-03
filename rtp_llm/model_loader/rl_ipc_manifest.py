"""Publish rollout-resident frozen state for the co-located RL trainer.

Two node-local JSON records let a trainer on the same GPUs/host read state the
rollout already holds instead of keeping a second copy:

* ``frozen_moe.rank-<world_rank>.json`` (``rtp.frozen_moe.v1``): CUDA IPC
  handles for each layer's MegaMoE-layout MXFP4 routed experts, written by the
  rank that owns them.
* ``ple_host.json`` (``rtp.ple_host.v1``): the staged host PLE table memfd,
  written by the server process that holds the fd.

Both live in the replica's per-incarnation ``--rl_manifest_dir`` next to the
``rank-<world_rank>.json`` refit manifests, and are written atomically with
mode 0600. The published tensors and the memfd stay valid, unchanged, for the
lifetime of the incarnation.

Handles come from the CUDA driver API through ctypes, so the record carries
no PyTorch IPC state and does not depend on the reader's PyTorch version.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

FROZEN_MOE_SCHEMA = "rtp.frozen_moe.v1"
PLE_HOST_SCHEMA = "rtp.ple_host.v1"
PLE_HOST_FILENAME = "ple_host.json"
_CU_IPC_HANDLE_SIZE = 64
_PLE_SCALE = re.compile(
    r"model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.weight_scale"
)


def frozen_moe_filename(world_rank: int) -> str:
    return f"frozen_moe.rank-{int(world_rank):05d}.json"


def checkpoint_fingerprint(checkpoint: os.PathLike | str) -> str:
    """sha256 over config.json bytes followed by the safetensors index bytes."""
    root = Path(checkpoint)
    digest = hashlib.sha256((root / "config.json").read_bytes())
    index = root / "model.safetensors.index.json"
    if index.is_file():
        digest.update(index.read_bytes())
    return digest.hexdigest()


def write_private_json(path: os.PathLike | str, record: dict) -> Path:
    """Atomically write ``record`` to ``path`` readable only by its owner."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.writing-{os.getpid()}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, target)
    return target


class CudaDriverIpc:
    """Minimal CUDA driver bindings for exporting device allocations."""

    def __init__(self, library: Optional[ctypes.CDLL] = None):
        self._cuda = library if library is not None else ctypes.CDLL("libcuda.so.1")
        self._address_range = self._cuda.cuMemGetAddressRange_v2
        self._address_range.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_uint64,
        ]
        self._address_range.restype = ctypes.c_int
        self._ipc_handle = self._cuda.cuIpcGetMemHandle
        self._ipc_handle.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
        self._ipc_handle.restype = ctypes.c_int

    def _check(self, code: int, what: str) -> None:
        if code == 0:
            return
        name = ctypes.c_char_p()
        getter = getattr(self._cuda, "cuGetErrorName", None)
        if getter is not None and getter(code, ctypes.byref(name)) == 0 and name.value:
            raise RuntimeError(f"{what} failed: {name.value.decode()} ({code})")
        raise RuntimeError(f"{what} failed: CUDA driver error {code}")

    def allocation(self, pointer: int) -> tuple[int, int]:
        """Return ``(base, size)`` of the device allocation containing ``pointer``."""
        base = ctypes.c_uint64()
        size = ctypes.c_size_t()
        self._check(
            self._address_range(ctypes.byref(base), ctypes.byref(size), pointer),
            "cuMemGetAddressRange",
        )
        return int(base.value), int(size.value)

    def ipc_handle(self, base: int) -> bytes:
        handle = ctypes.create_string_buffer(_CU_IPC_HANDLE_SIZE)
        self._check(self._ipc_handle(handle, base), "cuIpcGetMemHandle")
        return handle.raw


def _dtype_name(dtype: Any) -> str:
    return str(dtype).removeprefix("torch.")


def export_cuda_tensor(tensor, driver: CudaDriverIpc) -> dict:
    """Describe ``tensor`` as an IPC handle plus its exact view of the allocation."""
    if not tensor.is_cuda:
        raise ValueError("only CUDA tensors can be exported through CUDA IPC")
    pointer = int(tensor.data_ptr())
    base, alloc_size = driver.allocation(pointer)
    shape = [int(x) for x in tensor.shape]
    stride = [int(x) for x in tensor.stride()]
    if tensor.numel() == 0:
        span = 0
    else:
        span = (
            sum((extent - 1) * step for extent, step in zip(shape, stride)) + 1
        ) * tensor.element_size()
    offset = pointer - base
    if offset < 0 or offset + span > alloc_size:
        raise RuntimeError("tensor view exceeds its CUDA allocation")
    return {
        "ipc_handle_b64": base64.b64encode(driver.ipc_handle(base)).decode(),
        "alloc_size": alloc_size,
        "data_offset_bytes": offset,
        "dtype": _dtype_name(tensor.dtype),
        "shape": shape,
        "stride": stride,
        "nbytes_span": span,
    }


_FROZEN_EXPERT_TENSORS = (
    ("l1_w", "_mega_l1_w"),
    ("l1_sf", "_mega_l1_sf"),
    ("l2_w", "_mega_l2_w"),
    ("l2_sf", "_mega_l2_sf"),
)


def frozen_moe_executors(py_model) -> list[tuple[int, Any]]:
    """``(layer_idx, executor)`` for every MXFP4 MegaMoE layer of ``py_model``."""
    found = []
    for index, layer in enumerate(getattr(py_model, "layers", ()) or ()):
        mlp = getattr(layer, "mlp", None)
        fused_moe = getattr(mlp, "fused_moe", None)
        experts = getattr(fused_moe, "fused_experts", None)
        if getattr(experts, "mma_type", None) == "fp8xfp4" and all(
            getattr(experts, attribute, None) is not None
            for _, attribute in _FROZEN_EXPERT_TENSORS
        ):
            found.append((index, experts))
    return found


def _deep_gemm_version() -> str:
    """Installed wheel version, e.g. ``2.8.2+a688664.cu132``.

    The distribution version carries the source commit that defines the
    MegaMoE weight layout; ``deep_gemm.__version__`` is only ``2.8.2``.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("deep-gemm")
    except PackageNotFoundError:
        return ""


def build_frozen_moe_record(
    executors: Iterable[tuple[int, Any]],
    *,
    incarnation: str,
    world_rank: int,
    gpu_uuid: str,
    checkpoint: os.PathLike | str,
    owns_sleepable: Any = None,
    driver: Optional[CudaDriverIpc] = None,
) -> dict:
    """Build the ``rtp.frozen_moe.v1`` record for one rank.

    ``owns_sleepable(tensor)`` reports RL VMM ownership; such tensors are
    rejected because their backing is released on sleep.
    """
    executors = list(executors)
    if not executors:
        raise ValueError("no MXFP4 MegaMoE layers to export")
    driver = driver or CudaDriverIpc()
    cfg = executors[0][1].cfg
    layers = []
    for layer_idx, executor in executors:
        entry = {"layer_idx": int(layer_idx)}
        for key, attribute in _FROZEN_EXPERT_TENSORS:
            tensor = getattr(executor, attribute)
            if owns_sleepable is not None and owns_sleepable(tensor):
                raise RuntimeError(
                    f"layer {layer_idx} {key} is RL VMM memory; frozen experts must stay resident"
                )
            entry[key] = export_cuda_tensor(tensor, driver)
        layers.append(entry)
    l1_w = executors[0][1]._mega_l1_w
    return {
        "schema": FROZEN_MOE_SCHEMA,
        "incarnation": str(incarnation),
        "producer_pid": os.getpid(),
        "world_rank": int(world_rank),
        "ep_rank": int(cfg.ep_rank),
        "ep_size": int(cfg.ep_size),
        "gpu_uuid": str(gpu_uuid),
        "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
        "deep_gemm_version": _deep_gemm_version(),
        "num_experts": int(cfg.n_routed_experts),
        "expert_range": [int(cfg.local_expert_start), int(cfg.local_expert_end)],
        "hidden": int(cfg.dim),
        "inter": int(l1_w.shape[1]) // 2,
        "source_inter": int(cfg.moe_inter_dim),
        "layout": {
            "producer": "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda."
            "executors.mega_moe.transform_mxfp4_routed_experts",
            "l1_gate_up_interleave_gran": 8,
            "sf": "ue8m0 packed in int32, transform_sf_into_required_layout + UTCCP transpose",
            "fp4_block": 32,
            "moe_w1_layout": str(cfg.moe_w1_layout),
        },
        "layers": layers,
    }


def build_ple_host_record(
    table_path: os.PathLike | str,
    checkpoint: os.PathLike | str,
    *,
    incarnation: str,
) -> dict:
    """Build the ``rtp.ple_host.v1`` record for a staged shared PLE memfd."""
    from rtp_llm.utils.qwen4_ple import resolve_shared_ple_table

    path = str(table_path)
    root = Path(checkpoint)
    table_size, entries = resolve_shared_ple_table(path, root)
    link = os.readlink(path)
    match = re.fullmatch(r"/memfd:(.*) \(deleted\)", link)
    if match is None:
        raise ValueError(f"shared PLE table is not a memfd: {link}")
    status = os.stat(path)
    elements = sum(_numel(shape) for _, _, shape in entries.values())
    item_size = table_size // elements if elements else 0
    dtype = {1: "float8_e4m3fn", 2: "bfloat16"}.get(item_size)
    if dtype is None or elements * item_size != table_size:
        raise ValueError(f"unexpected PLE table element size {item_size}")
    config = json.loads((root / "config.json").read_text())
    text_config = config.get("text_config", config)
    scale_names = []
    index = root / "model.safetensors.index.json"
    if index.is_file():
        scale_names = sorted(
            name
            for name in json.loads(index.read_text())["weight_map"]
            if _PLE_SCALE.fullmatch(name)
        )
    if dtype == "float8_e4m3fn" and len(scale_names) != 1:
        raise ValueError(
            f"FP8 PLE table needs exactly one global scale tensor, found {scale_names}"
        )
    return {
        "schema": PLE_HOST_SCHEMA,
        "incarnation": str(incarnation),
        "producer_pid": os.getpid(),
        "proc_fd_path": path,
        "memfd_name": match.group(1),
        "inode": int(status.st_ino),
        "dev": int(status.st_dev),
        "table_size": int(table_size),
        "checkpoint_fingerprint": checkpoint_fingerprint(root),
        "dtype": dtype,
        "hf_layer_ids": list(text_config.get("ple_layer_ids", [])),
        "global_scale_tensor": scale_names[0] if scale_names else None,
        "entries": {
            name: [int(offset), int(length), [int(x) for x in shape]]
            for name, (offset, length, shape) in entries.items()
        },
    }


def publish_ple_host_manifest(
    directory: os.PathLike | str,
    table_path: Optional[str],
    checkpoint: os.PathLike | str,
    *,
    incarnation: str,
) -> Optional[Path]:
    """Write ``ple_host.json`` when this server staged a shared PLE table."""
    if not table_path or not directory:
        return None
    record = build_ple_host_record(table_path, checkpoint, incarnation=incarnation)
    return write_private_json(Path(directory) / PLE_HOST_FILENAME, record)


def _numel(shape) -> int:
    total = 1
    for extent in shape:
        total *= int(extent)
    return total
