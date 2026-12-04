"""SM120a AOT sparse attention adapter backed by ``rtp_kernel.sa4.sm120``.

Uses the standalone AOT ``rtp_kernel._sa4_sm120`` extension for qualified
Qwen4 FP8 E4M3 paged QSA decode, target-verify, and ragged prefill calls:

* Decode / Target Verify: zero-producer raw-FP8 G1 split-K with native per-token
  FP32 ``kv_scale`` support, optional fused BF16 sigmoid output gate, zero-copy
  strided Q/gate (e.g. ``qkv[:, :3072]``), per-stream eager workspace isolation,
  and per-graph-instance ``DecodeWorkspace`` ownership for safe concurrent CUDA
  Graph replays.
* Ragged Prefill: single-kernel native G2 route builder (up to 64K context) +
  BM=24 4-warp G2 attention (+ optional 1-sub-wave PDL tail-split), native
  per-token FP32 ``kv_scale`` support, zero-copy strided Q, and per-stream
  reusable high-water-mark ``PrefillWorkspace``.

Set QWEN_SM120_QSA_SA4 to 1 (default) to enable SA4 on supported SM120
inputs, or to 0 to use the existing QSA kernels. Enabling SA4 requires a
compatible rtp-kernel wheel on SM120.
"""

from __future__ import annotations

import importlib
import logging
import os
from collections import OrderedDict
from typing import Mapping, Optional, Sequence

import torch

_MAX_STREAM_WORKSPACES = 16
_MAX_DECODE_TOKENS = 128
_MIN_PREFILL_TOKENS = 128
_MAX_PREFILL_SEQ_LEN = 65536
_PREFILL_G2_ENTRY_BYTES = 1026 * 8 + 4  # g2_entries (int64*1026) + g2_lengths (int32)
_DECODE_WORKSPACES: OrderedDict[tuple[int, int], object] = OrderedDict()
_PREFILL_WORKSPACES: OrderedDict[tuple[int, int], object] = OrderedDict()
_LOGGED_ENABLED: set[tuple[int, str]] = set()
_INT32_MAX = (1 << 31) - 1


def _sa4_enabled() -> bool:
    value = os.environ.get("QWEN_SM120_QSA_SA4", "1")
    if value not in ("0", "1"):
        raise ValueError(f"QWEN_SM120_QSA_SA4 must be 0 or 1, got {value!r}")
    return value == "1"


def _is_sm120_cuda(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) == (12, 0)
    )


def _load_sa4_sm120():
    """Require native counted selection and the wrapper's validated prefill offsets."""
    try:
        mod = importlib.import_module("rtp_kernel.sa4.sm120")
        geometry = mod.geometry()
        if not (
            geometry.get("supports_per_token_kv_scale")
            and geometry.get("packed_selection_includes_count")
            and geometry.get("prefill_offsets_from_lengths_host")
        ):
            raise RuntimeError("incompatible SM120 SA4 call conventions")
        return mod
    except (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        TypeError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            "SM120 QSA requires rtp_kernel.sa4.sm120 with per-token kv_scale, "
            "counted selection and host-planned prefill offsets"
        ) from exc


def _as_aligned_hnd_fp8_kv(
    sa4_sm120,
    kv_cache_base: torch.Tensor,
    *,
    device: torch.device,
    kv_head_num: int,
    page_size: int,
    head_dim: int,
    require_matching_strides: bool,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if (
        kv_head_num != 1
        or page_size != 128
        or head_dim != 256
        or kv_cache_base.dtype != torch.float8_e4m3fn
        or kv_cache_base.device != device
    ):
        return None
    try:
        k, v = sa4_sm120.as_hnd_fp8_kv(kv_cache_base)
    except Exception:
        return None
    num_pages = int(k.shape[0])
    if num_pages < 1 or num_pages > _INT32_MAX:
        return None
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        return None
    if any(s % 16 for s in (*k.stride()[:-1], *v.stride()[:-1])):
        return None
    if k.data_ptr() % 16 or v.data_ptr() % 16:
        return None
    if require_matching_strides and k.stride() != v.stride():
        return None
    return k, v


def _validate_tok_kv_scale(
    kv_scale: Optional[torch.Tensor],
    *,
    num_pages: int,
    kv_head_num: int,
    page_size: int,
    device: torch.device,
) -> bool:
    if kv_scale is None:
        return True
    if (
        kv_scale.dtype != torch.float32
        or kv_scale.device != device
        or kv_scale.ndim != 4
        or tuple(kv_scale.shape) != (num_pages, 2, kv_head_num, page_size)
        or kv_scale.stride(3) != 1
        or kv_scale.stride(1) < page_size
        or kv_scale.stride(0) % 4 != 0
        or kv_scale.stride(1) % 4 != 0
        or kv_scale.data_ptr() % 16 != 0
    ):
        return False
    return True


def _stream_key(device: torch.device) -> tuple[int, int]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    return dev_idx, stream_id


def _device_sm_count(device: torch.device) -> int:
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        return 110


def _decode_splits_for_capacity(sa4_sm120, max_tokens: int, sm_count: int) -> int:
    """Minimum max_splits giving full choose_decode_splits(t) for every 1 <= t <= max_tokens."""
    choose_splits = getattr(sa4_sm120, "choose_decode_splits", None)
    if not callable(choose_splits):
        return 32
    cap = max(1, int(max_tokens))
    max_slots = max(t * int(choose_splits(t, sm_count)) for t in range(1, cap + 1))
    return max(1, min(32, (max_slots + cap - 1) // cap))


def _prefill_fixed_bytes(sm_count: int) -> int:
    wave_slots = max(1, int(sm_count)) * 2
    return wave_slots * 24 * (256 + 2) * 4


def _prefill_workspace_bytes(g2_capacity: int, sm_count: int) -> int:
    return (
        _prefill_fixed_bytes(sm_count)
        + max(1, int(g2_capacity)) * _PREFILL_G2_ENTRY_BYTES
    )


def _prefill_workspace_budget(
    free: int, total: int, runtime_mb: int, kv_mb: int
) -> int:
    mib = 1024**2
    runtime = max(int(runtime_mb) * mib, 2048 * mib, total // 20)
    return max(0, min(total // 100, free - runtime - max(0, int(kv_mb)) * mib))


def _affordable_prefill_g2(requested_g2: int, budget: int, sm_count: int) -> int:
    fixed = _prefill_fixed_bytes(sm_count)
    if budget <= fixed:
        return 0
    return min(int(requested_g2), (budget - fixed) // _PREFILL_G2_ENTRY_BYTES)


def _log_enabled_once(dev_idx: int, mode: str, msg: str, *args) -> None:
    if (dev_idx, mode) not in _LOGGED_ENABLED:
        _LOGGED_ENABLED.add((dev_idx, mode))
        logging.info(msg, *args)


def _create_decode_workspace(sa4_sm120, device: torch.device, max_tokens: int):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"SM120 SA4 decode workspace (tokens={max_tokens}) must be warmed "
            "before CUDA Graph capture"
        )
    sm_count = _device_sm_count(device)
    max_splits = _decode_splits_for_capacity(sa4_sm120, max_tokens, sm_count)
    ws = sa4_sm120.DecodeWorkspace(
        device, max_tokens=int(max_tokens), max_splits=max_splits
    )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    _log_enabled_once(
        dev_idx,
        "decode",
        "Qwen4 SM120 SA4 decode enabled: device=%d max_tokens=%d max_splits=%d",
        dev_idx,
        ws.max_tokens,
        ws.max_splits,
    )
    return ws


class Sm120Sa4ModelWorkspaces:
    """Model-owned SM120 SA4 decode and prefill workspaces.

    All serial layers and captured decode/verify CUDA Graphs of one model share
    a single compact DecodeWorkspace, while independent models (e.g. target vs
    MTP draft) keep isolated pools. Eager multi-stream calls outside the primary
    stream stay isolated per (device, stream), and close() releases all scratch.
    """

    def __init__(self) -> None:
        self.graph_decode_ws: Optional[object] = None
        self.primary_stream_key: Optional[tuple[int, int]] = None
        self.decode_workspaces: OrderedDict[tuple[int, int], object] = OrderedDict()
        self.prefill_workspaces: OrderedDict[tuple[int, int], object] = OrderedDict()
        self.prefill_max_g2_capacity: Optional[int] = None

    def get_or_create_graph_decode(self, sa4_sm120, device: torch.device, tokens: int):
        ws = self.graph_decode_ws
        if ws is not None and ws.device == device and ws.max_tokens >= tokens:
            return ws
        cap = min(_MAX_DECODE_TOKENS, max(int(tokens), getattr(ws, "max_tokens", 0)))
        ws = _create_decode_workspace(sa4_sm120, device, cap)
        self.graph_decode_ws = ws
        if self.primary_stream_key is None:
            self.primary_stream_key = _stream_key(device)
        return ws

    def get_or_create_eager_decode(self, sa4_sm120, device: torch.device, tokens: int):
        key = _stream_key(device)
        shared = self.graph_decode_ws
        if (
            shared is not None
            and self.primary_stream_key == key
            and shared.device == device
            and shared.max_tokens >= tokens
        ):
            return shared
        return _get_or_create_stream_decode(
            self.decode_workspaces, sa4_sm120, device, tokens
        )

    def get_or_create_prefill(
        self, sa4_sm120, device: torch.device, *, needed_g2: int
    ) -> Optional[object]:
        if (
            self.prefill_max_g2_capacity is not None
            and needed_g2 > self.prefill_max_g2_capacity
        ):
            return None
        initial_cap = (
            max(needed_g2, min(4096, self.prefill_max_g2_capacity))
            if self.prefill_max_g2_capacity is not None
            else max(needed_g2, 4096)
        )
        return _get_or_create_stream_prefill(
            self.prefill_workspaces,
            sa4_sm120,
            device,
            initial_g2_capacity=max(1, initial_cap),
        )

    def devices(self) -> set[torch.device]:
        devs: set[torch.device] = set()
        if self.graph_decode_ws is not None:
            devs.add(self.graph_decode_ws.device)
        for ws in self.decode_workspaces.values():
            devs.add(ws.device)
        for ws in self.prefill_workspaces.values():
            devs.add(ws.device)
        return devs

    def close(self) -> None:
        self.graph_decode_ws = None
        self.primary_stream_key = None
        self.decode_workspaces.clear()
        self.prefill_workspaces.clear()
        self.prefill_max_g2_capacity = None


def _get_or_create_stream_decode(
    cache: OrderedDict[tuple[int, int], object],
    sa4_sm120,
    device: torch.device,
    tokens: int,
):
    key = _stream_key(device)
    ws = cache.get(key)
    if ws is not None and ws.max_tokens >= tokens:
        cache.move_to_end(key)
        return ws
    ws = _create_decode_workspace(
        sa4_sm120, device, max(_MAX_DECODE_TOKENS, int(tokens))
    )
    cache[key] = ws
    cache.move_to_end(key)
    while len(cache) > _MAX_STREAM_WORKSPACES:
        cache.popitem(last=False)
    return ws


def _get_decode_workspace(
    sa4_sm120,
    device: torch.device,
    tokens: int,
    *,
    workspace_pool: Optional[Sm120Sa4ModelWorkspaces] = None,
):
    if workspace_pool is not None:
        return workspace_pool.get_or_create_eager_decode(sa4_sm120, device, tokens)
    return _get_or_create_stream_decode(_DECODE_WORKSPACES, sa4_sm120, device, tokens)


def get_or_create_graph_decode_workspace(
    owner: object, device: torch.device, tokens: int
):
    """Return a DecodeWorkspace for a captured CUDA Graph.

    Model-bound FMHA instances share one pre-allocated compact DecodeWorkspace
    per model (target and draft stay isolated). Standalone/unbound FMHA
    instances keep per-instance DecodeWorkspaces sized to ``tokens`` so
    concurrent graph replays across streams remain isolated.
    """
    # Large target-verify buckets use the sparse GQA fallback. They cannot
    # use or grow the bounded SA4 workspace while the graph is being captured.
    if not _sa4_enabled() or not 1 <= tokens <= _MAX_DECODE_TOKENS:
        return None
    if not _is_sm120_cuda(device):
        return None
    sa4_sm120 = _load_sa4_sm120()
    pool = getattr(owner, "_sm120_sa4_pool", None)
    if pool is not None:
        ws = pool.get_or_create_graph_decode(sa4_sm120, device, tokens)
        setattr(owner, "_sm120_sa4_decode_ws", ws)
        return ws
    ws = getattr(owner, "_sm120_sa4_decode_ws", None)
    if ws is None or ws.device != device or ws.max_tokens < tokens:
        ws = _create_decode_workspace(sa4_sm120, device, int(tokens))
        setattr(owner, "_sm120_sa4_decode_ws", ws)
    return ws


def _get_or_create_stream_prefill(
    cache: OrderedDict[tuple[int, int], object],
    sa4_sm120,
    device: torch.device,
    *,
    initial_g2_capacity: int = 4096,
):
    key = _stream_key(device)
    dev_idx = key[0]
    ws = cache.get(key)
    if ws is not None:
        cache.move_to_end(key)
        return ws
    ws = sa4_sm120.PrefillWorkspace(
        device, initial_g2_capacity=max(1, int(initial_g2_capacity))
    )
    cache[key] = ws
    cache.move_to_end(key)
    while len(cache) > _MAX_STREAM_WORKSPACES:
        cache.popitem(last=False)
    _log_enabled_once(
        dev_idx,
        "prefill",
        "Qwen4 SM120 SA4 prefill enabled: device=%d wave_slots=%d",
        dev_idx,
        ws.wave_slots,
    )
    return ws


def _get_prefill_workspace(
    sa4_sm120,
    device: torch.device,
    *,
    needed_g2: int = 1,
    workspace_pool: Optional[Sm120Sa4ModelWorkspaces] = None,
):
    if workspace_pool is not None:
        return workspace_pool.get_or_create_prefill(
            sa4_sm120, device, needed_g2=needed_g2
        )
    return _get_or_create_stream_prefill(_PREFILL_WORKSPACES, sa4_sm120, device)


def clear_sa4_workspaces() -> None:
    """Release module-level fallback SA4 workspaces."""
    _DECODE_WORKSPACES.clear()
    _PREFILL_WORKSPACES.clear()


def bind_model_sa4_workspaces(model: object, fmha_impls: object) -> None:
    """Attach the model's SA4 workspace pool to any SparseGqaFmhaImpl returned by prepare_fmha_impl."""
    pool = getattr(model, "_sm120_sa4_workspaces", None)
    if pool is None or fmha_impls is None:
        return
    impls = fmha_impls.values() if isinstance(fmha_impls, Mapping) else (fmha_impls,)
    for impl in impls:
        if hasattr(impl, "_sm120_sa4_pool"):
            impl._sm120_sa4_pool = pool


def _model_sa4_device(model: object, engine_config=None) -> Optional[torch.device]:
    """Return the SM120 CUDA device if ``model`` has SA4-eligible FP8 QSA attention, else None."""
    layers = getattr(model, "layers", None)
    if not layers:
        return None
    qsa_device: Optional[torch.device] = None
    has_qsa = False
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        indexer = getattr(attn, "qsa_indexer", None)
        if indexer is None:
            continue
        has_qsa = True
        for attr in ("qk_projection", "q_norm_gamma", "k_norm_gamma"):
            t = getattr(indexer, attr, None)
            if isinstance(t, torch.Tensor) and t.is_cuda:
                qsa_device = t.device
                break
        if qsa_device is not None:
            break
    if not has_qsa:
        return None

    config = getattr(model, "config", None)
    parallel = getattr(model, "parallelism_config", None)
    if (
        config is not None
        and parallel is not None
        and callable(getattr(config, "getAttentionConfigs", None))
    ):
        attn_cfg = config.getAttentionConfigs(parallel.get_attn_tp_size())
        from rtp_llm.ops import KvCacheDataType

        page_size = getattr(
            attn_cfg,
            "kernel_tokens_per_block",
            getattr(attn_cfg, "tokens_per_block", None),
        )
        if (
            getattr(attn_cfg, "indexer_topk", None) != 512
            or getattr(attn_cfg, "head_num", None) != 12
            or getattr(attn_cfg, "kv_head_num", None) != 1
            or getattr(attn_cfg, "size_per_head", None) != 256
            or page_size != 128
            or getattr(attn_cfg, "kv_cache_dtype", None) != KvCacheDataType.FP8
        ):
            return None

    if qsa_device is None and callable(getattr(model, "parameters", None)):
        for p in model.parameters():
            if p.is_cuda:
                qsa_device = p.device
                break
    if qsa_device is None and engine_config is not None:
        pc = getattr(engine_config, "parallelism_config", None)
        if pc is not None and torch.cuda.is_available():
            qsa_device = torch.device("cuda", int(pc.local_rank))
    if qsa_device is None or not _is_sm120_cuda(qsa_device):
        return None
    return qsa_device


def prepare_model_sa4_workspaces(model: object, engine_config=None) -> None:
    """Pre-allocate bounded SA4 decode/prefill scratch after weight loading and before KV sizing."""
    if not _sa4_enabled():
        return
    device = _model_sa4_device(model, engine_config)
    if device is None:
        return
    pool = getattr(model, "_sm120_sa4_workspaces", None)
    if pool is None:
        pool = Sm120Sa4ModelWorkspaces()
        setattr(model, "_sm120_sa4_workspaces", pool)

    sa4_sm120 = _load_sa4_sm120()
    sm_count = _device_sm_count(device)
    key = _stream_key(device)
    pool.primary_stream_key = key

    need_decode = True
    need_prefill = True
    decode_tokens = _MAX_DECODE_TOKENS
    requested_g2 = 4096
    budget_prefill = False

    if engine_config is not None:
        from rtp_llm.ops import RoleType, SpeculativeType

        role = engine_config.parallelism_config.role_type
        runtime = engine_config.runtime_config
        need_decode = role in (RoleType.DECODE, RoleType.PDFUSION)
        need_prefill = role in (RoleType.PREFILL, RoleType.PDFUSION)
        if need_decode:
            sp = engine_config.sp_config
            verify_width = (
                1 if sp.type == SpeculativeType.NONE else 1 + int(sp.gen_num_per_cycle)
            )
            max_gen = max(1, int(runtime.max_generate_batch_size))
            decode_tokens = min(_MAX_DECODE_TOKENS, max(1, max_gen * verify_width))
        if need_prefill:
            fifo = runtime.fifo_scheduler_config
            model_max_seq = int(
                getattr(getattr(model, "config", None), "max_seq_len", 0)
            )
            rows = max(int(fifo.max_batch_tokens_size), model_max_seq)
            if int(fifo.prefill_chunk_size) > 0:
                rows = min(rows, int(fifo.prefill_chunk_size))
            rows = min(_MAX_PREFILL_SEQ_LEN, max(0, rows))
            max_ctx_bs = max(1, int(fifo.max_context_batch_size))
            requested_g2 = max(1, (rows + max_ctx_bs) // 2)
            budget_prefill = True

    if need_decode:
        pool.get_or_create_graph_decode(sa4_sm120, device, decode_tokens)

    if not need_prefill:
        return

    g2_cap = requested_g2
    if budget_prefill:
        free, total = torch.cuda.mem_get_info(device)
        budget = _prefill_workspace_budget(
            free,
            total,
            engine_config.runtime_config.reserve_runtime_mem_mb,
            engine_config.kv_cache_config.kv_cache_mem_mb,
        )
        g2_cap = _affordable_prefill_g2(requested_g2, budget, sm_count)
        min_g2 = _MIN_PREFILL_TOKENS // 2
        if g2_cap < min_g2:
            logging.warning(
                "SM120 SA4 prefill workspace declined by VRAM budget: requested_g2=%d budget=%d B",
                requested_g2,
                budget,
            )
            pool.prefill_max_g2_capacity = 0
            return
        pool.prefill_max_g2_capacity = g2_cap

    if key not in pool.prefill_workspaces:
        _get_or_create_stream_prefill(
            pool.prefill_workspaces,
            sa4_sm120,
            device,
            initial_g2_capacity=g2_cap,
        )
    else:
        pool.prefill_workspaces[key].ensure_g2_capacity(g2_cap)
    logging.info(
        "SM120 SA4 workspaces prepared: device=%s decode_tokens=%d prefill_g2=%d prefill_bytes=%d",
        device,
        decode_tokens if need_decode else 0,
        g2_cap,
        _prefill_workspace_bytes(g2_cap, sm_count),
    )


def close_model_sa4_workspaces(model: object) -> None:
    """Release all SA4 workspaces owned by ``model``."""
    pool = getattr(model, "_sm120_sa4_workspaces", None)
    if pool is not None:
        pool.close()


def try_sm120_sa4_decode(
    q_flat: torch.Tensor,
    kv_cache_base: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    selected_indices: torch.Tensor,
    *,
    batch: int,
    query_len: int,
    head_num: int,
    kv_head_num: int,
    head_dim: int,
    page_size: int,
    kv_scale: Optional[torch.Tensor] = None,
    output_gate: Optional[torch.Tensor] = None,
    workspace: Optional[object] = None,
    workspace_pool: Optional[Sm120Sa4ModelWorkspaces] = None,
) -> Optional[torch.Tensor]:
    """Run SM120a AOT G1 raw-FP8 decode / target-verify attention, or return None."""
    if not _sa4_enabled():
        return None
    if head_num != 12 or kv_head_num != 1 or head_dim != 256 or page_size != 128:
        return None
    if (
        q_flat.dtype != torch.bfloat16
        or q_flat.requires_grad
        or not _is_sm120_cuda(q_flat.device)
    ):
        return None
    tokens = batch * query_len
    if not 1 <= tokens <= _MAX_DECODE_TOKENS or int(q_flat.shape[0]) != tokens:
        return None
    if (
        selected_indices.dtype != torch.int32
        or selected_indices.device != q_flat.device
    ):
        return None
    sel_width = int(selected_indices.shape[-1])
    if sel_width not in (2051, 2052) or selected_indices.numel() != tokens * sel_width:
        return None
    if (
        block_table.dtype != torch.int32
        or block_table.device != q_flat.device
        or block_table.ndim != 2
        or int(block_table.shape[0]) < batch
    ):
        return None
    if (
        kv_lens.dtype != torch.int32
        or kv_lens.device != q_flat.device
        or kv_lens.numel() != tokens
    ):
        return None
    table_capacity = int(block_table.shape[1]) * page_size
    if table_capacity <= 0:
        return None

    sa4_sm120 = _load_sa4_sm120()

    kv = _as_aligned_hnd_fp8_kv(
        sa4_sm120,
        kv_cache_base,
        device=q_flat.device,
        kv_head_num=kv_head_num,
        page_size=page_size,
        head_dim=head_dim,
        require_matching_strides=True,
    )
    if kv is None:
        return None
    k, v = kv

    if not _validate_tok_kv_scale(
        kv_scale,
        num_pages=int(k.shape[0]),
        kv_head_num=kv_head_num,
        page_size=page_size,
        device=q_flat.device,
    ):
        return None

    q_width = head_num * head_dim
    if (
        q_flat.ndim == 2
        and q_flat.stride(1) == 1
        and q_flat.stride(0) >= q_width
        and int(q_flat.shape[1]) == q_width
    ):
        q_in = q_flat
    else:
        q_in = q_flat.contiguous().view(tokens, q_width)

    gate_in = None
    if output_gate is not None:
        if (
            output_gate.dtype != torch.bfloat16
            or output_gate.device != q_flat.device
            or output_gate.requires_grad
            or output_gate.numel() != tokens * q_width
        ):
            return None
        if (
            output_gate.ndim == 2
            and output_gate.stride(1) == 1
            and output_gate.stride(0) >= q_width
            and int(output_gate.shape[1]) == q_width
            and output_gate.data_ptr() % 8 == 0
            and output_gate.stride(0) % 4 == 0
        ):
            gate_in = output_gate
        else:
            gate_in = output_gate.contiguous().view(tokens, q_width)
            # A contiguous view with a non-multiple-of-4 storage offset stays
            # 2B-aligned after .contiguous(); decline cleanly before launch.
            if gate_in.data_ptr() % 8 != 0 or gate_in.stride(0) % 4 != 0:
                return None

    sel_2d = selected_indices.contiguous().view(tokens, sel_width)
    lens_1d = kv_lens.contiguous().view(tokens)
    table_2d = block_table.contiguous()

    if workspace is not None:
        if workspace.device != q_flat.device or workspace.max_tokens < tokens:
            return None
        ws = workspace
    else:
        ws = _get_decode_workspace(
            sa4_sm120, q_flat.device, tokens, workspace_pool=workspace_pool
        )

    native_limit = int(sa4_sm120.geometry()["decode_max_seq_len"])
    max_seq_len = min(table_capacity, native_limit)
    run_fallback = None
    native_lens = lens_1d
    if table_capacity > native_limit:
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            route_sa4_visible_kv,
        )

        native_lens, run_fallback = route_sa4_visible_kv(lens_1d, native_limit)

    out = sa4_sm120.decode_forward(
        q_in,
        k,
        v,
        table_2d,
        sel_2d,
        native_lens,
        workspace=ws,
        query_len=query_len,
        output_gate=gate_in,
        kv_scale=kv_scale,
        sm_scale=256**-0.5,
        max_seq_len=max_seq_len,
        page0_sentinel=True,
    )
    if run_fallback is not None:
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
            finish_sa4_long_decode,
        )

        # Both supported cache layouts expose K and V in the same packed HND page.
        cache = kv_cache_base
        if cache.ndim == 2:
            cache = cache.as_strided(
                (k.shape[0], 2, kv_head_num, page_size, head_dim),
                (k.stride(0), kv_head_num * page_size * head_dim, *k.stride()[1:]),
            )
        finish_sa4_long_decode(
            q_in.view(batch, query_len, head_num, head_dim).transpose(1, 2),
            cache,
            table_2d,
            lens_1d.view(batch, query_len),
            sel_2d.view(batch, query_len, sel_width),
            out,
            gate_in,
            kv_scale,
            run_fallback,
        )
    return out


def try_sm120_sa4_ragged_prefill(
    q_flat: torch.Tensor,
    kv_cache_base: torch.Tensor,
    block_table: torch.Tensor,
    selected_indices: torch.Tensor,
    lengths_host: Sequence[int],
    prefixes_host: Sequence[Optional[int]],
    cu_seqlens: Optional[torch.Tensor],
    prefixes_device: Optional[torch.Tensor],
    *,
    head_num: int,
    kv_head_num: int,
    head_dim: int,
    page_size: int,
    kv_scale: Optional[torch.Tensor] = None,
    workspace: Optional[object] = None,
    workspace_pool: Optional[Sm120Sa4ModelWorkspaces] = None,
) -> Optional[torch.Tensor]:
    """Run SM120a AOT native-G2 ragged paged prefill attention, or return None."""
    if not _sa4_enabled():
        return None
    if head_num != 12 or kv_head_num != 1 or head_dim != 256 or page_size != 128:
        return None
    if (
        q_flat.dtype != torch.bfloat16
        or q_flat.requires_grad
        or not _is_sm120_cuda(q_flat.device)
    ):
        return None
    tokens = int(q_flat.shape[0])
    # Keep tiny incremental draft commits (<128 tokens) on the short path.
    if (
        tokens < 128
        or not lengths_host
        or any(int(x) < 0 for x in lengths_host)
        or sum(int(x) for x in lengths_host) != tokens
    ):
        return None
    if (
        prefixes_device is None
        or prefixes_device.device != q_flat.device
        or int(prefixes_device.numel()) != len(lengths_host)
    ):
        return None
    if cu_seqlens is not None and (
        cu_seqlens.device != q_flat.device
        or cu_seqlens.dtype != torch.int32
        or int(cu_seqlens.numel()) != len(lengths_host) + 1
    ):
        return None
    if (
        selected_indices.ndim != 2
        or int(selected_indices.shape[0]) != tokens
        or selected_indices.dtype != torch.int32
        or selected_indices.device != q_flat.device
    ):
        return None
    sel_width = int(selected_indices.shape[1])
    if sel_width not in (2051, 2052):
        return None
    if (
        block_table.ndim != 2
        or block_table.dtype != torch.int32
        or block_table.device != q_flat.device
        or int(block_table.shape[0]) != len(lengths_host)
    ):
        return None

    table_cap = int(block_table.shape[1]) * page_size
    if table_cap <= 0:
        return None
    if len(prefixes_host) == len(lengths_host) and all(
        p is not None for p in prefixes_host
    ):
        max_vis = max(int(p) + int(l) for p, l in zip(prefixes_host, lengths_host))
        if max_vis > table_cap:
            return None
        max_seq_len_kv = max(
            page_size, ((max_vis + page_size - 1) // page_size) * page_size
        )
    else:
        max_seq_len_kv = table_cap
    if max_seq_len_kv > 65536:
        return None

    sa4_sm120 = _load_sa4_sm120()

    kv = _as_aligned_hnd_fp8_kv(
        sa4_sm120,
        kv_cache_base,
        device=q_flat.device,
        kv_head_num=kv_head_num,
        page_size=page_size,
        head_dim=head_dim,
        require_matching_strides=False,
    )
    if kv is None:
        return None
    k, v = kv

    if not _validate_tok_kv_scale(
        kv_scale,
        num_pages=int(k.shape[0]),
        kv_head_num=kv_head_num,
        page_size=page_size,
        device=q_flat.device,
    ):
        return None

    q_width = head_num * head_dim
    if (
        q_flat.ndim == 2
        and q_flat.stride(1) == 1
        and q_flat.stride(0) >= q_width
        and int(q_flat.shape[1]) == q_width
    ):
        q_in = q_flat
    else:
        q_in = q_flat.contiguous().view(tokens, q_width)

    if workspace is not None:
        if workspace.device != q_flat.device:
            return None
        ws = workspace
    else:
        needed_g2 = sum((int(x) + 1) // 2 for x in lengths_host)
        ws = _get_prefill_workspace(
            sa4_sm120,
            q_flat.device,
            needed_g2=needed_g2,
            workspace_pool=workspace_pool,
        )
        if ws is None:
            return None

    return sa4_sm120.prefill_forward(
        q_in,
        k,
        v,
        block_table.contiguous(),
        selected_indices.contiguous(),
        None if cu_seqlens is None else cu_seqlens.contiguous(),
        prefixes_device.to(dtype=torch.int32).contiguous(),
        lengths_host,
        workspace=ws,
        kv_scale=kv_scale,
        sm_scale=256**-0.5,
        max_seq_len=max_seq_len_kv,
        page0_sentinel=True,
        use_pdl=True,
    )
