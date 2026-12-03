# -*- coding: utf-8 -*-
"""Zero-numpy L2 engine bridge for spawning/connecting to the TPU JAX ViT worker (``qwen4_vit``)."""

from __future__ import annotations

import logging
import os
import socket
import weakref
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...protocol import (
    INPUT_VIT_GRID_THW,
    INPUT_VIT_PIXELS,
    OUTPUT_VIT_FEATURES,
    OUTPUT_VIT_POSITIONS,
    ProtocolError,
    TensorPayload,
    WorkerClient,
)
from ..config.engine_config import cfg_bool_opt, cfg_int, cfg_str, cfg_value
from ..models.base import read_hf_config_json
from ..runtime.spawn import (
    TpuSpawnError,
    TpuWorkerSpawner,
    TpuWorkerSpec,
    resolve_worker_python,
)
from .multimodal import _tensor_to_wire
from .parallel import decode_wire_tensor_bf16

__all__ = [
    "QWEN4_VIT_RUNNER_ALIAS",
    "TpuVitRunnerClient",
    "is_tpu_vit_enabled",
    "try_create_vit_client",
]

LOGGER = logging.getLogger(__name__)
QWEN4_VIT_RUNNER_ALIAS = "qwen4_vit"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _as_cpu_tensor(val: Any, *, dtype: Any = None):
    import torch

    if type(val) in (list, tuple):
        t = torch.as_tensor(val)
    else:
        t = val.detach()
        if t.device.type != "cpu":
            t = t.cpu()
    return t.to(dtype=dtype) if dtype is not None and t.dtype != dtype else t


def _decode_bf16_wire_to_torch(wire: Any):
    import torch

    if type(wire) not in (tuple, list) or len(wire) != 3:
        return torch.as_tensor(wire, dtype=torch.float32).to(dtype=torch.bfloat16)
    try:
        return decode_wire_tensor_bf16(
            wire, "ViT feature", TensorPayload, allow_cast=True, allow_empty=True, require_2d=False
        )
    except ProtocolError as exc:
        raise ValueError(f"unsupported ViT feature wire payload: {exc}") from exc


def _resolve_spatial_merge_size(ckpt_path: str, explicit: Optional[int] = None) -> int:
    if explicit is not None:
        val = int(explicit)
        if val <= 0:
            raise ValueError(f"spatial_merge_size must be > 0, got {val}")
        return val
    if ckpt_path:
        cfg = read_hf_config_json(ckpt_path)
        if type(cfg) is dict:
            vis = cfg.get("vision_config")
            if type(vis) is dict and vis.get("spatial_merge_size") is not None:
                raw = vis["spatial_merge_size"]
                if type(raw) is int and raw > 0:
                    return raw
                raise ValueError(f"vision_config.spatial_merge_size must be positive int, got {raw!r}")
    return 2


def _vit_separation_is_role(vit_config: Any) -> bool:
    if vit_config is None:
        return False
    vit_sep = vit_config.vit_separation
    if type(vit_sep) is int:
        return vit_sep == 1
    if vit_sep is None:
        return False
    sep_name = vit_sep.rsplit(".", 1)[-1] if type(vit_sep) is str else str(vit_sep.name or "")
    return sep_name == "VIT_SEPARATION_ROLE"


def is_tpu_vit_enabled(model_config: Any = None) -> bool:
    """Return True when TPU JAX ViT (``qwen4_vit``) should handle vision encoding."""
    explicit = cfg_bool_opt(None, "tpu_vit")
    if explicit is False:
        return False
    host = cfg_str(None, "vit_worker_host")
    port = cfg_int(None, "vit_worker_port", 0)
    if host and port > 0:
        return True
    if explicit is True:
        py_path = resolve_worker_python(cfg_str(None, "worker_python"))
        return bool(py_path and os.path.isfile(py_path))
    if _vit_separation_is_role(model_config):
        try:
            py_path = resolve_worker_python(cfg_str(None, "worker_python"))
        except TpuSpawnError:
            return False
        return bool(py_path and os.path.isfile(py_path))
    return False


def _resolve_vit_device_index(vit_config: Any = None, explicit: Optional[int] = None) -> int:
    if explicit is not None:
        idx = int(explicit)
        if idx < 0:
            raise ValueError(f"tpu_vit device_index must be >= 0, got {idx}")
        return idx
    raw_cfg = cfg_value(None, "tpu_vit_device_index")
    if raw_cfg is not None and raw_cfg != "":
        idx = int(raw_cfg)
        if idx < 0:
            raise ValueError(f"tpu_vit_device_index must be >= 0, got {idx}")
        return idx
    if vit_config is not None:
        val = vit_config.vit_server_id
        if val is not None and type(val) is not bool:
            idx = int(val)
            if idx >= 0:
                return idx
    return 0


def _resolve_vit_server_count(vit_config: Any = None, explicit: Optional[int] = None) -> int:
    if explicit is not None:
        return max(1, int(explicit))
    raw_cfg = cfg_value(None, "vit_server_count")
    if raw_cfg is not None and raw_cfg != "" and type(raw_cfg) is not bool:
        return max(1, int(raw_cfg))
    if vit_config is not None:
        val = vit_config.vit_server_count
        if val is not None and type(val) is not bool:
            return max(1, int(val))
    return 1


def _resolve_vit_dev_lock_path(
    spec_log_dir: str,
    device_index: int,
    vit_server_count: int,
    explicit: Optional[str] = None,
) -> str:
    if explicit is not None:
        return str(explicit)
    base = cfg_str(None, "tpu_vit_dev_lock") or cfg_str(None, "dev_lock") or ""
    if int(vit_server_count) > 1:
        if base:
            return f"{base}.chip{int(device_index)}"
        return os.path.join(spec_log_dir or os.getcwd(), f"tpu_vit_dev_lock_chip{int(device_index)}.lock")
    return base


@dataclass
class _VitCleanupResources:
    client: Optional[WorkerClient] = None
    spawner: Optional[TpuWorkerSpawner] = None
    owns_spawner: bool = False


def _cleanup_vit_resources(resources: _VitCleanupResources) -> None:
    client = resources.client
    resources.client = None
    if client is not None:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    owns = bool(resources.owns_spawner)
    spawner = resources.spawner
    resources.spawner = None
    if owns and spawner is not None:
        try:
            spawner.stop()
        except Exception:  # noqa: BLE001
            pass


class TpuVitRunnerClient:
    """Client managing or connecting to a ``qwen4_vit`` TPU worker over RPC."""

    def __init__(
        self,
        ckpt_path: str = "",
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        spawner: Optional[TpuWorkerSpawner] = None,
        client: Optional[WorkerClient] = None,
        spatial_merge_size: Optional[int] = None,
        device_index: Optional[int] = None,
        dev_lock_path: Optional[str] = None,
        vit_server_count: Optional[int] = None,
        extra_init_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.ckpt_path = str(ckpt_path or "")
        self.spatial_merge_size = _resolve_spatial_merge_size(self.ckpt_path, spatial_merge_size)
        self.device_index = _resolve_vit_device_index(None, device_index)
        resolved_vit_count = _resolve_vit_server_count(None, vit_server_count)
        self._spawner = spawner
        self._client = client
        self._owns_spawner = False
        self._cleanup_state = _VitCleanupResources(
            client=self._client,
            spawner=self._spawner,
            owns_spawner=False,
        )
        self._finalizer = weakref.finalize(self, _cleanup_vit_resources, self._cleanup_state)
        if self._client is None:
            cfg_host = cfg_str(None, "vit_worker_host")
            cfg_port = cfg_int(None, "vit_worker_port", 0)
            resolved_host = host or cfg_host or "127.0.0.1"
            resolved_port = int(port if port is not None else cfg_port)
            remote_requested = bool(host) or (port is not None and int(port) > 0) or bool(cfg_host)
            if remote_requested:
                if resolved_port <= 0:
                    raise ValueError(
                        f"remote TPU ViT worker host {resolved_host!r} requires positive port, got {resolved_port}"
                    )
                self._client = WorkerClient(resolved_host, resolved_port)
                self._cleanup_state.client = self._client
            else:
                if self._spawner is None:
                    use_port = resolved_port if resolved_port > 0 else _pick_free_port()
                    extra_env = (
                        {
                            "TPU_VISIBLE_CHIPS": str(self.device_index),
                            "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1",
                            "TPU_HOST_BOUNDS": "1,1,1",
                            "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1",
                            "TPU_PROCESS_BOUNDS": "1,1,1",
                            "CHIPS_PER_HOST_BOUNDS": "1,1,1",
                            "HOST_BOUNDS": "1,1,1",
                        }
                        if resolved_vit_count > 1
                        else {}
                    )
                    spec = TpuWorkerSpec.from_config(
                        host=resolved_host,
                        port=use_port,
                        bind=resolved_host,
                        runner=QWEN4_VIT_RUNNER_ALIAS,
                        device_indices=[self.device_index],
                        extra_env=extra_env,
                    )
                    resolved_lock = _resolve_vit_dev_lock_path(
                        spec.log_dir, self.device_index, resolved_vit_count, dev_lock_path
                    )
                    libtpu_lock = "" if (resolved_vit_count > 1 or self.device_index > 0) else None
                    self._spawner = TpuWorkerSpawner(
                        spec,
                        dev_lock_path=resolved_lock,
                        libtpu_lockfile=libtpu_lock,
                    )
                    self._owns_spawner = True
                    self._cleanup_state.spawner = self._spawner
                    self._cleanup_state.owns_spawner = True
                init_extra = dict(extra_init_config) if extra_init_config is not None else {}
                init_extra.setdefault("device_index", self.device_index)
                init_extra.setdefault("device_indices", [self.device_index])
                if resolved_vit_count > 1:
                    init_extra.setdefault("local_device_index", 0)
                try:
                    handle = self._spawner.ensure_worker(
                        self.ckpt_path,
                        page_size=128,
                        num_blocks=1,
                        device_index=self.device_index,
                        extra_init_config=init_extra,
                    )
                    self._client = WorkerClient(handle.host, int(handle.port))
                    self._cleanup_state.client = self._client
                except Exception:
                    self.close()
                    raise

    def state(self) -> Dict[str, Any]:
        if self._client is None:
            return {}
        info = self._client.state()
        return info.get("state") or info

    def embed_batch(self, data_list: Sequence[Tuple[Any, Any]]) -> List[Tuple[Any, Any]]:
        """Encode ``[(pixel_values, grid_thw), ...]`` via the TPU ViT worker."""
        import torch

        if not data_list:
            return []
        pix_tensors = [_as_cpu_tensor(pix) for pix, _grid in data_list]
        pixels_cat = torch.cat(pix_tensors, dim=0)

        merge_u = self.spatial_merge_size * self.spatial_merge_size
        item_split_sizes: List[int] = []
        grid_rows: List[List[int]] = []
        for _pix, grid in data_list:
            g_rows = _as_cpu_tensor(grid, dtype=torch.int32).reshape(-1, 3).tolist()
            grid_rows.extend(g_rows)
            item_tokens = sum(max(0, int(t) * int(h) * int(w)) // merge_u for t, h, w in g_rows)
            item_split_sizes.append(item_tokens)

        resp = self._client.forward(
            {
                INPUT_VIT_PIXELS: _tensor_to_wire(pixels_cat),
                INPUT_VIT_GRID_THW: grid_rows,
            }
        )
        raw_feats = resp[OUTPUT_VIT_FEATURES] if OUTPUT_VIT_FEATURES in resp else resp["hidden_states"]
        feats_t = _decode_bf16_wire_to_torch(raw_feats)
        pos_t = _as_cpu_tensor(resp[OUTPUT_VIT_POSITIONS], dtype=torch.int32).reshape(-1, 3)
        feat_chunks = torch.split(feats_t, item_split_sizes, dim=0)
        pos_chunks = torch.split(pos_t, item_split_sizes, dim=0)
        return list(zip(feat_chunks, pos_chunks))

    def close(self) -> None:
        self._client = None
        self._spawner = None
        self._finalizer()


def try_create_vit_client(
    ckpt_path: str,
    model_config: Any = None,
    *,
    spatial_merge_size: Optional[int] = None,
    device_index: Optional[int] = None,
    vit_server_count: Optional[int] = None,
) -> Optional[TpuVitRunnerClient]:
    """Create ``TpuVitRunnerClient`` if TPU ViT mode is enabled, else return ``None``."""
    if not is_tpu_vit_enabled(model_config):
        return None
    resolved_dev = _resolve_vit_device_index(model_config, device_index)
    resolved_count = _resolve_vit_server_count(model_config, vit_server_count)
    LOGGER.info(
        "Enabling TPU JAX ViT runner (%s, device_index=%d, vit_server_count=%d) for %s",
        QWEN4_VIT_RUNNER_ALIAS,
        resolved_dev,
        resolved_count,
        ckpt_path,
    )
    return TpuVitRunnerClient(
        ckpt_path,
        spatial_merge_size=spatial_merge_size,
        device_index=resolved_dev,
        vit_server_count=resolved_count,
    )
