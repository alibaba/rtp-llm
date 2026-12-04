# -*- coding: utf-8 -*-
"""Parallelism validation, transport routing, zero-numpy wire codecs, and TP/aux broadcast helpers."""

from __future__ import annotations

import concurrent.futures
import ctypes
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config.parallel_config import (
    TpuParallelConfig,
    resolve_tpu_parallel_config,
    validate_parallelism_topology,
)
from ...protocol import SYNC_DEBUG_LOG_PREFIX, WorkerError


def tensor_to_bytes(tensor: Any) -> bytes:
    import torch

    t = tensor.detach()
    u8 = (t.cpu() if t.device.type != "cpu" else t).contiguous().reshape(-1).view(torch.uint8)
    return ctypes.string_at(u8.data_ptr(), int(u8.numel())) if u8.numel() else b""


def rpa_packed_shape(page_size: int, num_kv_heads: int, head_dim: int, itemsize: int) -> Tuple[int, int, int, int]:
    if itemsize not in (1, 2):
        raise ValueError(f"unsupported MHA KV itemsize={itemsize}")
    pack = 2 if itemsize == 2 else 4
    return (int(page_size), (2 * int(num_kv_heads) + pack - 1) // pack, pack, ((int(head_dim) + 127) // 128) * 128)


def rpa_packed_block_bytes(page_size: int, num_kv_heads: int, head_dim: int, itemsize: int) -> int:
    t, hg, p, d = rpa_packed_shape(page_size, num_kv_heads, head_dim, itemsize)
    return t * hg * p * d * int(itemsize)


def format_wire_tag(
    base_tag: Optional[str], *, tp_rank: int = 0, tp_size: int = 1, scale_block_bytes: int = 0
) -> Optional[str]:
    if tp_size < 1 or not 0 <= tp_rank < tp_size or scale_block_bytes < 0:
        raise ValueError(f"invalid wire tag tp={tp_rank}/{tp_size} scale={scale_block_bytes}")
    if base_tag is None and tp_size == 1 and scale_block_bytes == 0:
        return None
    head = str(base_tag).strip() if base_tag is not None else "default"
    if not head or "@" in head:
        raise ValueError(f"invalid base cache-group tag {base_tag!r}")
    parts = [head]
    if tp_size > 1:
        parts.append(f"tp={tp_rank}/{tp_size}")
    if scale_block_bytes > 0:
        parts.append(f"scale={scale_block_bytes}")
    return "@".join(parts)


def run_units(
    units: Sequence[Any],
    *,
    stream_count: int,
    client_for: Callable[[int], Any],
    handle: Callable[[Any, Any], Any],
) -> List[Any]:
    ulist = list(units)
    if not ulist:
        return []
    count = max(1, min(int(stream_count), len(ulist)))
    if count == 1:
        c = client_for(0)
        return [handle(c, u) for u in ulist]
    pending = list(range(len(ulist)))
    results: List[Any] = [None] * len(ulist)
    lock = threading.Lock()
    errors: List[Tuple[int, Exception]] = []
    abort = threading.Event()

    def _worker(si: int) -> None:
        try:
            c = client_for(si)
            while not abort.is_set():
                with lock:
                    idx = pending.pop(0) if pending else None
                if idx is None:
                    break
                results[idx] = handle(c, ulist[idx])
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append((si, exc))
            abort.set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        for f in [pool.submit(_worker, i) for i in range(count)]:
            f.result()
    if errors:
        raise min(errors, key=lambda item: item[0])[1]
    return results


def decode_wire_tensor_bf16(
    wire: Any,
    name: str,
    tensor_payload_cls: Any,
    *,
    allow_cast: bool = False,
    allow_empty: bool = False,
    require_2d: bool = True,
) -> Any:
    """Decode a wire ``(bytes, dtype, shape)`` tensor payload into a CPU bfloat16 ``torch.Tensor``."""
    import torch

    payload = tensor_payload_cls.from_wire(wire)
    payload.validate()
    dt = str(payload.dtype).lower()
    if allow_cast:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if dt not in dtype_map:
            raise ValueError(f"unsupported {name} wire dtype {dt!r}")
        torch_dt = dtype_map[dt]
    else:
        if dt != "bfloat16" or (require_2d and len(payload.shape) != 2):
            raise RuntimeError(
                f"TPU {name} requires bfloat16 tensor with shape [T, H], got {payload.dtype} {payload.shape}"
            )
        torch_dt = torch.bfloat16
    if require_2d and not allow_cast and len(payload.shape) != 2:
        raise RuntimeError(
            f"TPU {name} requires bfloat16 tensor with shape [T, H], got {payload.dtype} {payload.shape}"
        )
    if any(dim <= 0 for dim in payload.shape):
        if allow_empty:
            return torch.empty(tuple(payload.shape), dtype=torch.bfloat16)
        raise RuntimeError(f"TPU {name} returned empty tensor: {payload.shape}")
    raw = bytearray(payload.data)
    if not raw:
        return torch.empty(tuple(payload.shape), dtype=torch.bfloat16)
    tensor = torch.frombuffer(raw, dtype=torch_dt).reshape(tuple(payload.shape))
    if torch_dt is torch.bfloat16:
        return tensor.clone() if allow_cast else tensor
    return tensor.to(dtype=torch.bfloat16)


def decode_wire_bfloat16(wire: Any, name: str, tensor_payload_cls: Any) -> Any:
    return decode_wire_tensor_bf16(
        wire, name, tensor_payload_cls, allow_cast=False, allow_empty=False, require_2d=True
    )


def decode_wire_tensor(wire: Any, name: str, tensor_payload_cls: Any) -> Any:
    """Decode wire tensor preserving dtype among int32/float32/bfloat16/float16."""
    import torch

    payload = tensor_payload_cls.from_wire(wire)
    payload.validate()
    dt = str(payload.dtype).lower()
    dtype_map = {
        "int32": torch.int32,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dt not in dtype_map:
        raise RuntimeError(f"unsupported {name} wire dtype {dt!r}")
    torch_dt = dtype_map[dt]
    if any(dim <= 0 for dim in payload.shape) or not payload.data:
        return torch.empty(tuple(payload.shape), dtype=torch_dt)
    return torch.frombuffer(bytearray(payload.data), dtype=torch_dt).reshape(tuple(payload.shape)).clone()


def encode_hiddens_wire(hiddens: Any, req_err_cls: type) -> Optional[tuple]:
    if hiddens is None or hiddens.numel() == 0:
        return None
    import torch

    if hiddens.dtype != torch.bfloat16:
        raise req_err_cls(f"input_hiddens must be bfloat16, got {hiddens.dtype}")
    if hiddens.dim() != 2:
        raise req_err_cls(f"input_hiddens must be 2-D [N, hidden], got {list(hiddens.shape)}")
    return (tensor_to_bytes(hiddens), "bfloat16", [int(dim) for dim in hiddens.shape])


def should_use_last_token_only(
    model: Any, inputs: Any, attn: Any, mode: str, q_lens: List[int], total_tokens: int, *, mode_prefill: str
) -> bool:
    from ..config.engine_config import cfg_bool

    return (
        mode == mode_prefill
        and cfg_bool(None, "prefill_last_token_only", False)
        and total_tokens > len(q_lens) > 0
        and all(q > 0 for q in q_lens)
        and not model._capture_aux_hidden
        and not model.is_draft_model
        and not inputs.capture_hidden_states
        and not inputs.need_all_logits
        and not inputs.need_all_hidden_states
        and not attn.is_target_verify
    )


def expand_last_token_result(
    result: Dict[str, Any], q_lens: List[int], cu: List[int], tensor_payload_cls: Any
) -> Dict[str, Any]:
    if ("wire_hidden_skipped" in result and result["wire_hidden_skipped"] is True) or ("hidden_states" not in result or result["hidden_states"] is None):
        return result
    wire = tensor_payload_cls.from_wire(result["hidden_states"])
    wire.validate()
    if len(wire.shape) == 2 and wire.shape[0] == len(q_lens) and cu[-1] > wire.shape[0]:
        rb = wire.shape[1] * (wire.nbytes // max(1, wire.shape[0] * wire.shape[1]))
        exp = bytearray(cu[-1] * rb)
        for r in range(len(q_lens)):
            off = (cu[r + 1] - 1) * rb
            exp[off : off + rb] = wire.data[r * rb : (r + 1) * rb]
        return {**result, "hidden_states": (bytes(exp), wire.dtype, [cu[-1], wire.shape[1]])}
    return result


def resolve_proxy_transport(
    proxy: Any,
    *,
    async_gate: bool,
    transport_v1_direct: str,
    transport_v1_bridge: str,
    transport_async_consumer: str,
    sync_debug: bool = False,
) -> Tuple[str, Optional[str]]:
    bridge = proxy._native_pd_bridge
    if sync_debug:
        if bridge is not None:
            return transport_v1_bridge, f"{SYNC_DEBUG_LOG_PREFIX} sync_debug=True forcing forward transport={transport_v1_bridge}"
        return transport_v1_direct, f"{SYNC_DEBUG_LOG_PREFIX} sync_debug=True forcing forward transport={transport_v1_direct}"
    if bridge is None:
        return (transport_async_consumer if async_gate else transport_v1_direct), None
    if bool(bridge.enabled):
        if async_gate and bool(bridge.supports_async):
            return transport_async_consumer, None
        if async_gate:
            raise WorkerError(
                "TPU full-async mode forbids silent v1_bridge fallback when native PD bridge lacks async support "
                "(pass --tpu_engine_config '{\"sync_debug\": true}' to debug synchronously)"
            )
        return transport_v1_bridge, None
    return (transport_async_consumer if async_gate else transport_v1_bridge), None


def resolve_tp_group(world_size: int, tp_size: int) -> Any:
    if tp_size <= 1 or world_size <= 1:
        return None
    import torch.distributed as dist

    if not dist.is_initialized():
        return None
    try:
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.distributed.rank_layout import Group

        return collective_torch._get_group(Group.TP)
    except Exception as exc:
        if world_size > tp_size:
            raise RuntimeError(
                f"TPU proxy TP broadcast requires initialized Group.TP when "
                f"world_size={world_size} > tp_size={tp_size}: {exc}"
            ) from exc
        return None


def configure_proxy_parallelism(
    proxy: Any, parallelism_config: Any, engine_cfg: Any = None
) -> TpuParallelConfig:
    pcfg = resolve_tpu_parallel_config(parallelism_config, engine_cfg)
    validate_parallelism_topology(pcfg, pd_mode=False)
    proxy._parallel_cfg = pcfg
    proxy._tp_size = pcfg.tp_size
    proxy._ep_size = pcfg.ep_size
    proxy._dp_size = pcfg.dp_size
    proxy._pp_size = pcfg.pp_size
    proxy._cp_size = pcfg.prefill_cp_size
    proxy._world_size = pcfg.world_size
    proxy._world_rank = pcfg.world_rank
    proxy._tp_rank = pcfg.tp_rank
    proxy._tp_root_rank = pcfg.tp_group_root
    proxy._tp_group = resolve_tp_group(pcfg.world_size, pcfg.tp_size)
    return pcfg


def configure_bridge_parallelism(bridge: Any, model: Any, role: Any) -> TpuParallelConfig:
    if model.parallelism_config is None:
        raise ValueError("model.parallelism_config is required for NativePdBridge")
    from ..config.engine_config import active_engine_config

    pcfg = resolve_tpu_parallel_config(model.parallelism_config, active_engine_config())
    validate_parallelism_topology(pcfg, role=str(role).upper() if role else "", pd_mode=True)
    bridge.tp_size = pcfg.tp_size
    bridge.tp_rank = pcfg.tp_rank
    bridge.cp_size = pcfg.prefill_cp_size
    bridge.dp_size = pcfg.dp_size
    bridge.ep_size = pcfg.ep_size
    bridge.pp_size = pcfg.pp_size
    bridge.world_size = pcfg.world_size
    bridge.prefill_parallel_mode = pcfg.prefill_parallel_mode
    bridge.decode_parallel_mode = pcfg.decode_parallel_mode
    return pcfg


def _validate_cache_tier_flags(
    cache: Any, *, allow_pd_prefix: bool, tp_size: int, check_reuse_cache: bool
) -> None:
    unsupported: List[str] = []
    tier_flags: List[Tuple[str, Any]] = []
    if check_reuse_cache:
        tier_flags.append(("reuse_cache", cache.reuse_cache))
    tier_flags.append(("enable_memory_cache", cache.enable_memory_cache))
    tier_flags.append(("enable_disk_cache", cache.enable_disk_cache))
    for opt_name, enabled in tier_flags:
        if bool(enabled):
            if not allow_pd_prefix:
                unsupported.append(opt_name)
            elif tp_size > 1:
                raise ValueError(
                    f"native TPU PD {opt_name} is not supported under TP (tp_size={tp_size} > 1)"
                )
    if bool(cache.enable_remote_cache):
        unsupported.append("enable_remote_cache")
    if unsupported:
        raise ValueError(
            "native TPU PD cache synchronization is not implemented for: " + ", ".join(unsupported)
        )


def configure_bridge(bridge: Any, model: Any, role: Any) -> None:
    if role == "PDFUSION":
        from ..config.engine_config import active_engine_config

        if model.parallelism_config is not None:
            pcfg = resolve_tpu_parallel_config(model.parallelism_config, active_engine_config())
            bridge.tp_size = pcfg.tp_size
            bridge.tp_rank = pcfg.tp_rank
            bridge.cp_size = pcfg.prefill_cp_size
            bridge.dp_size = pcfg.dp_size
            bridge.ep_size = pcfg.ep_size
            bridge.pp_size = pcfg.pp_size
            bridge.world_size = pcfg.world_size
            bridge.prefill_parallel_mode = pcfg.prefill_parallel_mode
            bridge.decode_parallel_mode = pcfg.decode_parallel_mode
        cache = model.kv_cache_config
        if cache is not None:
            py_model = model.py_model
            allow_pd_prefix = bool(py_model.supports_pd_prefix_cache) if py_model is not None else False
            _validate_cache_tier_flags(
                cache,
                allow_pd_prefix=allow_pd_prefix,
                tp_size=int(bridge.tp_size or 1),
                check_reuse_cache=False,
            )
        bridge.role = "PDFUSION"
        return
    if role not in ("PREFILL", "DECODE"):
        return
    from ..config.engine_config import cfg_value

    source = cfg_value(None, "pd_source_worker_addr") or f"{bridge._worker_addr[0]}:{bridge._worker_addr[1]}"
    target = cfg_value(None, "pd_target_worker_addr")
    if target and str(source).strip() == str(target).strip():
        raise ValueError(
            "native TPU PD requires distinct worker KV pools; same-worker allocator sharing is not implemented"
        )
    configure_bridge_parallelism(bridge, model, role)
    py_model = model.py_model
    allow_pd_prefix = bool(py_model.supports_pd_prefix_cache) if py_model is not None else False
    _validate_cache_tier_flags(
        model.kv_cache_config,
        allow_pd_prefix=allow_pd_prefix,
        tp_size=int(bridge.tp_size or 1),
        check_reuse_cache=True,
    )
    if int(bridge.tp_size or 1) > 1:
        raise ValueError(
            f"native TPU PD role={role} is not supported under TP (tp_size={int(bridge.tp_size)} > 1)"
        )
    bridge.role = role
    bridge.enabled = True


def forward_tp_broadcast(
    proxy: Any,
    payload: Dict[str, Any],
    raw_attn: Any,
    mode: str,
    *,
    aux_key: str,
    tensor_payload_cls: Any,
    store_hook: Any,
    req_err_cls: Any,
    remote_err_cls: Any,
) -> Tuple[Any, Optional[Any]]:
    import torch
    import torch.distributed as dist

    tp_rank = int(proxy._tp_rank)
    src_rank = int(proxy._tp_root_rank)
    group = proxy._tp_group
    if group is None and int(proxy._world_size or 1) > int(proxy._tp_size or 1) > 1:
        group = proxy._tp_group = resolve_tp_group(int(proxy._world_size), int(proxy._tp_size))
    meta = torch.zeros(6, dtype=torch.int64)
    buf = None
    aux_buf = None
    err_b = b""
    if tp_rank == 0:
        try:
            res = proxy._client_forward(payload)
            try:
                store_hook(proxy, raw_attn, mode=mode)
            except (TimeoutError, RuntimeError) as exc:
                raise req_err_cls(f"native TPU PD publication failed: {exc}") from exc
            except Exception as exc:
                if any(c.__name__ == "PdSeamError" for c in type(exc).__mro__):
                    raise req_err_cls(f"native TPU PD publication failed: {exc}") from exc
                raise
            buf = proxy._decode_hidden(res).contiguous()
            meta[1], meta[2] = buf.shape
            if type(res) is dict and aux_key in res and res[aux_key] is not None:
                aux_buf = decode_wire_bfloat16(res[aux_key], aux_key, tensor_payload_cls).contiguous()
                meta[4], meta[5] = aux_buf.shape
        except req_err_cls as exc:
            meta[0] = 1
            err_b = (
                f"{type(exc).__name__}: {exc}".encode("utf-8")[:2048]
                .decode("utf-8", errors="ignore")
                .encode("utf-8")
            )
            meta[3] = len(err_b)
        except Exception as exc:
            meta[0] = 2
            err_b = (
                f"{type(exc).__name__}: {exc}".encode("utf-8")[:2048]
                .decode("utf-8", errors="ignore")
                .encode("utf-8")
            )
            meta[3] = len(err_b)
    bkw: Dict[str, Any] = {"src": src_rank}
    if group is not None:
        bkw["group"] = group
    dist.broadcast(meta, **bkw)
    status, tr, hc, esz, ar, ac = (int(v) for v in meta.tolist())
    if status != 0:
        et = torch.tensor(list(err_b), dtype=torch.uint8) if tp_rank == 0 else torch.empty(esz, dtype=torch.uint8)
        dist.broadcast(et, **bkw)
        msg = bytes(et.tolist()).decode("utf-8", errors="replace")
        raise (req_err_cls(msg) if status == 1 else remote_err_cls(msg))
    if tp_rank != 0:
        buf = torch.empty((tr, hc), dtype=torch.bfloat16)
    dist.broadcast(buf.view(torch.uint8), **bkw)
    if ar > 0 and ac > 0:
        if tp_rank != 0:
            aux_buf = torch.empty((ar, ac), dtype=torch.bfloat16)
        dist.broadcast(aux_buf.view(torch.uint8), **bkw)
        return buf.view(tr, hc), aux_buf.view(ar, ac)
    return buf.view(tr, hc), None
