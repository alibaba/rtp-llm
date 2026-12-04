from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

import torch

from rtp_llm.models_py.utils.cuda_graph_warmup import (
    cuda_graph_warmup_forward_enabled,
    stream_is_capturing,
)

# FlashInfer's SM120 split-K decode kernel serves at most this many query
# rows; larger calls always run a prefill kernel, whose shape envelope
# (page-64 primary cache, 64-multiple extra width) callers must then satisfy.
DECODE_MAX_TOKENS = 64

_sm120_sparse_mla = None
_sm120_sparse_mla_load_attempted = False
_SM120_SPARSE_MLA_LOCK = threading.Lock()


def _load_sm120_sparse_mla():
    """Load the FlashInfer SM120 sparse MLA entry point on first SM120 use.

    Device selection can import the adapter without loading the optional
    CUDA wheel. Provider validation happens when SM120 execution is prepared.
    """
    global _sm120_sparse_mla, _sm120_sparse_mla_load_attempted
    if _sm120_sparse_mla_load_attempted:
        return _sm120_sparse_mla
    with _SM120_SPARSE_MLA_LOCK:
        if _sm120_sparse_mla_load_attempted:
            return _sm120_sparse_mla
        loaded = None
        try:
            from flashinfer.decode import trtllm_batch_decode_sparse_mla_dsv4

            loaded = trtllm_batch_decode_sparse_mla_dsv4
        except (ImportError, AttributeError, OSError, RuntimeError) as error:
            logging.info("[dsv4-fp8] SM120 sparse MLA unavailable (%s)", error)
        _sm120_sparse_mla = loaded
        _sm120_sparse_mla_load_attempted = True
        return _sm120_sparse_mla


def sparse_mla_available() -> bool:
    return _load_sm120_sparse_mla() is not None


def prepare_decode(
    device: torch.device,
    n_heads: int,
    *,
    owner: Optional["FlashInferSparseMlaWorkspace"] = None,
) -> None:
    """Validate and warm the provider on the device selected for decode."""
    validate_sm120_head_count(n_heads)
    if _load_sm120_sparse_mla() is None:
        raise RuntimeError(
            "SM120 FP8 sparse decode requires FlashInfer "
            "trtllm_batch_decode_sparse_mla_dsv4; install the CUDA 13 "
            "RTP-LLM dependency set before starting the service"
        )
    workspace(device, owner=owner)


class FlashInferSparseMlaWorkspace:
    """Owner-scoped FlashInfer sparse-MLA scratch.

    Each independent model or runner instance owns one 128 MiB buffer per
    device shared across eager prefill and CUDA graph decode replay (serialized
    on the model's compute stream), avoiding duplicate 256 MiB allocations while
    isolating separate owners. Graph capture requires prior ``warmup()`` or
    graph warmup forward so lazy initialization never occurs inside capture.
    """

    def __init__(self, *, allow_graph: bool = True):
        self._buffers: dict[tuple[str, Optional[int]], torch.Tensor] = {}
        self._packed_buffers: dict[
            tuple[str, Optional[int]], dict[str, tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self._graph_warmed: set[tuple[str, Optional[int]]] = set()
        self._graph_packed_ids: set[int] = set()
        self._retired_packed_buffers: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._lock = threading.Lock()
        self._allow_graph = bool(allow_graph)

    @staticmethod
    def _packed_sizes(slot_count: int, page_size: int) -> tuple[int, int]:
        from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton

        try:
            entry_bytes = int(_swa_dequant_triton.ENTRY_BYTES)
        except AttributeError:
            entry_bytes = 584
        dst_pages = max((slot_count + page_size - 1) // page_size, 1)
        return dst_pages * page_size * entry_bytes, max(slot_count, 1)

    def _require_graph_allowed(self) -> None:
        if not self._allow_graph:
            raise RuntimeError(
                "FlashInfer sparse MLA CUDA graph capture/warmup requires an explicit "
                "FlashInferSparseMlaWorkspace owner; the process-global default workspace "
                "is eager-only to prevent cross-graph scratch aliasing"
            )

    def _retire_if_graph_bound(
        self, existing: Optional[tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        if existing is not None and id(existing) in self._graph_packed_ids:
            self._graph_packed_ids.discard(id(existing))
            self._retired_packed_buffers.append(existing)

    def reserve_packed(
        self,
        device: torch.device,
        *,
        swa_slots: int,
        extra_slots: int = 0,
        page_size: int = 64,
    ) -> int:
        """Pre-reserve packed decode buffers for zero-alloc CUDA graph capture/replay."""
        self._require_graph_allowed()
        key, _, _ = _workspace_key(device, for_graph=True)
        with self._lock:
            packed_map = self._packed_buffers.setdefault(key, {})
            for kind, slot_count in (
                ("swa", int(swa_slots)),
                ("extra", int(extra_slots)),
            ):
                if slot_count <= 0:
                    continue
                need_bytes, need_remap = self._packed_sizes(slot_count, page_size)
                existing = packed_map[kind] if kind in packed_map else None
                if (
                    existing is None
                    or int(existing[0].numel()) < need_bytes
                    or int(existing[1].numel()) < need_remap
                ):
                    self._retire_if_graph_bound(existing)
                    existing = (
                        torch.empty(need_bytes, dtype=torch.uint8, device=device),
                        torch.empty(need_remap, dtype=torch.int32, device=device),
                    )
                    packed_map[kind] = existing
                self._graph_packed_ids.add(id(existing))
            return sum(p.nbytes + r.nbytes for p, r in packed_map.values())

    def packed_scratch(
        self,
        device: torch.device,
        kind: str,
        *,
        slot_count: int,
        page_size: int,
        allow_grow: bool = True,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return preallocated `(packed_out, remapped_out)` for ``pack_slots_to_paged``."""
        key, capturing, use_graph = _workspace_key(device, for_graph=None)
        if use_graph:
            self._require_graph_allowed()
        need_bytes, need_remap = self._packed_sizes(slot_count, page_size)
        with self._lock:
            packed_map = self._packed_buffers.setdefault(key, {})
            existing = packed_map[kind] if kind in packed_map else None
            if (
                existing is not None
                and int(existing[0].numel()) >= need_bytes
                and int(existing[1].numel()) >= need_remap
            ):
                if use_graph:
                    self._graph_packed_ids.add(id(existing))
                return existing
            if capturing:
                raise RuntimeError(
                    "FlashInfer sparse MLA packed scratch must be reserved before "
                    "CUDA graph capture"
                )
            if not allow_grow and not use_graph:
                return None, None
            self._retire_if_graph_bound(existing)
            bufs = (
                torch.empty(need_bytes, dtype=torch.uint8, device=device),
                torch.empty(need_remap, dtype=torch.int32, device=device),
            )
            if use_graph:
                self._graph_packed_ids.add(id(bufs))
            packed_map[kind] = bufs
            return bufs

    def get(
        self, device: torch.device, *, for_graph: Optional[bool] = None
    ) -> torch.Tensor:
        key, capturing, use_graph = _workspace_key(device, for_graph=for_graph)
        if use_graph and not self._allow_graph:
            raise RuntimeError(
                "FlashInfer sparse MLA CUDA graph capture/warmup requires an explicit "
                "FlashInferSparseMlaWorkspace owner; the process-global default workspace "
                "is eager-only to prevent cross-graph scratch aliasing"
            )
        with self._lock:
            result = self._buffers[key] if key in self._buffers else None
            if capturing and key not in self._graph_warmed:
                raise RuntimeError(
                    "FlashInfer sparse MLA workspace must be materialized before "
                    "CUDA graph capture"
                )
            if result is None:
                result = torch.zeros(
                    128 * 1024 * 1024, dtype=torch.uint8, device=device
                )
                self._buffers[key] = result
            if use_graph:
                self._graph_warmed.add(key)
            return result

    def warmup(self, device: torch.device) -> torch.Tensor:
        return self.get(device, for_graph=True)


_DEFAULT_WORKSPACE = FlashInferSparseMlaWorkspace(allow_graph=False)

# Head counts with a native FlashInfer SM120 sparse-MLA instantiation.
SM120_HEAD_COUNTS = (8, 16, 32, 64, 128)


def validate_sm120_head_count(heads: int) -> None:
    if heads not in SM120_HEAD_COUNTS:
        raise ValueError(
            "SM120 sparse MLA requires 8, 16, 32, 64 or 128 local query heads; "
            f"got {heads}. Reduce tensor parallelism or use a supported head count."
        )


# FlashInfer's DSV4 sparse-decode dispatcher specializes on the static index
# width.  HCA compresses one entry per 128 input tokens, so a 1M context needs
# an 8192-wide extra sparse table.  Keep the complete production width set in
# one place so eager and CUDA-graph preparation cannot diverge.
SM120_SWA_TOPK_WIDTHS = (128, 512, 1024)
# Native prefill reads full 64-entry tiles; narrow decode supports width 2.
SM120_PREFILL_EXTRA_TOPK_WIDTHS = (128, 512, 1024, 2048, 4096, 8192)
SM120_EXTRA_TOPK_WIDTHS = (2, *SM120_PREFILL_EXTRA_TOPK_WIDTHS)
_DUAL_PREFILL_SWA_TOPK_WIDTH = 128
SM120_MAX_SEQ_LEN = 1_048_576


def validate_sm120_swa_topk_width(
    requested_width: int,
    *,
    context: str,
) -> int:
    """Return the native SM120 SWA kernel width, rejecting unsupported widths."""
    requested_width = int(requested_width)
    if requested_width <= 0:
        raise ValueError(
            f"{context} requires a positive SWA Top-K width, got {requested_width}"
        )
    kernel_width = next(
        (width for width in SM120_SWA_TOPK_WIDTHS if width >= requested_width),
        None,
    )
    if kernel_width is None:
        raise ValueError(
            f"{context} SWA Top-K width {requested_width} exceeds SM120 native "
            f"limit {SM120_SWA_TOPK_WIDTHS[-1]}"
        )
    return kernel_width


def validate_sm120_sparse_envelope(
    *,
    window_size: int,
    max_seq_len: int,
    compress_ratios: Sequence[int],
    index_topk: int = 0,
    dspark_gamma: int = 0,
    context: str = "DeepSeek-V4",
) -> None:
    """Validate that runtime sparse-MLA shapes stay inside SM120 compiled bounds."""
    window_size = int(window_size)
    max_seq_len = int(max_seq_len)
    index_topk = int(index_topk)
    dspark_gamma = int(dspark_gamma)
    ratios = [int(r) for r in compress_ratios]
    if window_size <= 0:
        raise ValueError(
            f"{context} requires a positive window_size, got {window_size}"
        )
    has_dual = any(r > 0 for r in ratios)
    if has_dual:
        if window_size > _DUAL_PREFILL_SWA_TOPK_WIDTH:
            raise ValueError(
                f"{context} dual-cache SM120 sparse MLA requires window_size <= "
                f"{_DUAL_PREFILL_SWA_TOPK_WIDTH}, got {window_size}"
            )
        if index_topk > SM120_EXTRA_TOPK_WIDTHS[-1]:
            raise ValueError(
                f"{context} SM120 sparse MLA requires index_topk <= "
                f"{SM120_EXTRA_TOPK_WIDTHS[-1]}, got {index_topk}"
            )
        if max_seq_len > SM120_MAX_SEQ_LEN:
            raise ValueError(
                f"{context} SM120 sparse MLA requires max_seq_len <= "
                f"{SM120_MAX_SEQ_LEN}, got {max_seq_len}"
            )
        for ratio in ratios:
            if ratio >= 128:
                compressed_slots = max_seq_len // ratio
                aligned_extra = ((compressed_slots + 63) // 64) * 64
                if aligned_extra > SM120_EXTRA_TOPK_WIDTHS[-1]:
                    raise ValueError(
                        f"{context} compressed KV width {aligned_extra} "
                        f"(max_seq_len={max_seq_len}, ratio={ratio}) exceeds SM120 "
                        f"limit {SM120_EXTRA_TOPK_WIDTHS[-1]}"
                    )
    else:
        validate_sm120_swa_topk_width(window_size, context=context)
    if dspark_gamma > 0:
        aligned_dspark_width = ((window_size + dspark_gamma + 127) // 128) * 128
        validate_sm120_swa_topk_width(
            aligned_dspark_width,
            context=f"{context} DSpARK proposal",
        )


def _workspace_key(
    device: torch.device,
    *,
    for_graph: Optional[bool] = None,
) -> tuple[tuple[str, Optional[int]], bool, bool]:
    capturing = stream_is_capturing(device)
    graph_active = capturing or cuda_graph_warmup_forward_enabled()
    if for_graph is False and graph_active:
        raise RuntimeError(
            "Cannot request an eager FlashInfer sparse MLA workspace during CUDA "
            "graph capture or warmup"
        )
    use_graph = graph_active if for_graph is None else bool(for_graph)
    device_index = (
        (torch.cuda.current_device() if device.index is None else device.index)
        if device.type == "cuda"
        else device.index
    )
    return (device.type, device_index), capturing, use_graph


def workspace(
    device: torch.device,
    *,
    for_graph: Optional[bool] = None,
    owner: Optional[FlashInferSparseMlaWorkspace] = None,
) -> torch.Tensor:
    target = owner if owner is not None else _DEFAULT_WORKSPACE
    return target.get(device, for_graph=for_graph)


def warmup(
    device: torch.device,
    *,
    owner: Optional[FlashInferSparseMlaWorkspace] = None,
) -> torch.Tensor:
    """Materialize the fixed FlashInfer workspace before graph capture."""
    return workspace(device, for_graph=True, owner=owner)


def token_lens(
    lengths: Optional[torch.Tensor],
    rows: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize per-row sparse-index prefix lengths on ``device`` (no host sync)."""
    if rows < 0 or width < 0:
        raise ValueError(f"invalid sparse-index shape rows={rows}, width={width}")

    if lengths is None:
        return torch.full((rows,), width, dtype=torch.int32, device=device)

    result = lengths.to(device=device, dtype=torch.int32).reshape(-1)
    if result.numel() == 0:
        raise ValueError(f"top-k lengths are empty; expected {rows} entries")
    if rows % result.numel() == 0 and result.numel() != rows:
        result = result.repeat_interleave(rows // result.numel())
    if result.numel() != rows:
        raise ValueError(
            f"top-k lengths have {result.numel()} entries; expected {rows}"
        )
    return result.clamp(min=0, max=width).contiguous()


def canonical_topk(
    indices: torch.Tensor,
    lengths: Optional[torch.Tensor],
    supported_widths: Sequence[int],
    *,
    max_slot: Optional[int] = None,
    remap_padding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad and canonicalize sparse indices for the fixed-width kernel.

    Invalid ``-1`` entries are stably packed to the right before counting
    ``effective_lengths``. When ``remap_padding`` is True (for caller-owned
    paged pools whose block 0 may be uninitialized), trailing ``-1`` entries
    point at column 0 while all-invalid rows stay ``-1`` with length 0.
    """
    indices = indices.to(torch.int32).contiguous()
    if indices.dim() != 2:
        raise ValueError(
            f"sparse top-k indices must be 2D [rows, width], got {indices.shape}"
        )
    rows, width = indices.shape
    if not supported_widths or any(int(value) <= 0 for value in supported_widths):
        raise ValueError(
            f"supported top-k widths must be positive, got {supported_widths}"
        )
    if width not in supported_widths:
        padded_width = next(
            (value for value in supported_widths if value >= width), None
        )
        if padded_width is None:
            raise RuntimeError(
                f"SM120 sparse MLA Top-K width {width} exceeds the largest "
                f"FlashInfer instantiation ({supported_widths[-1]})"
            )
        padded = torch.full(
            (rows, padded_width), -1, dtype=torch.int32, device=indices.device
        )
        padded[:, :width] = indices
        indices = padded

    width = indices.shape[-1]
    valid = indices >= 0
    if max_slot is not None:
        valid &= indices < int(max_slot)
    if lengths is not None:
        normalized_lengths = token_lens(lengths, rows, width, indices.device)
        prefix = torch.arange(width, device=indices.device).unsqueeze(0) < (
            normalized_lengths.unsqueeze(1)
        )
        valid &= prefix

    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
    canonical = indices.gather(1, order)
    canonical_valid = valid.gather(1, order)
    canonical.masked_fill_(~canonical_valid, -1)
    effective_lengths = canonical_valid.sum(-1, dtype=torch.int32).contiguous()
    if remap_padding:
        canonical = torch.where(canonical < 0, canonical[:, :1], canonical)
    return canonical, effective_lengths


def run(
    *,
    query: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    sinks: torch.Tensor,
    extra_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_lens: Optional[torch.Tensor] = None,
    is_prefill: bool = False,
    workspace_owner: Optional[FlashInferSparseMlaWorkspace] = None,
) -> None:
    """Run FlashInfer's SM120 DSv4 sparse MLA into ``out``.

    FlashInfer selects the decode or prefill kernel from the row count; it has
    no phase argument. ``is_prefill`` marks a prefill caller, whose shapes are
    held to the prefill envelope at every chunk size so that admission does
    not depend on how many rows a chunk happens to contain.
    """
    validate_sm120_head_count(int(query.shape[-2]))
    sm120_sparse_mla = _load_sm120_sparse_mla()
    if sm120_sparse_mla is None:
        raise RuntimeError(
            "SM120 sparse MLA kernel was unavailable during model initialization"
        )
    if is_prefill or int(query.shape[0]) > DECODE_MAX_TOKENS:
        if swa_cache.ndim >= 2 and int(swa_cache.shape[1]) != 64:
            raise ValueError(
                "Unsupported sparse-MLA prefill configuration: "
                f"page_block_size={int(swa_cache.shape[1])} (expected 64)"
            )
        if extra_indices is not None and int(extra_indices.shape[-1]) % 64 != 0:
            raise ValueError(
                "prefill extra_indices width must be a multiple of 64, "
                f"got {int(extra_indices.shape[-1])}"
            )

    kernel_query = query.contiguous()
    kernel_sinks = sinks.float()
    kernel_out = out
    original_heads = int(query.shape[-2])
    with torch.cuda.device(query.device):
        if original_heads == 8:
            kernel_query = torch.cat(
                (kernel_query, torch.zeros_like(kernel_query)), dim=-2
            )
            kernel_sinks = torch.cat(
                (kernel_sinks, torch.zeros_like(kernel_sinks)), dim=-1
            )
            kernel_out = torch.empty_like(kernel_query)
        sm120_sparse_mla(
            query=kernel_query,
            swa_kv_cache=swa_cache.unsqueeze(-2),
            workspace_buffer=workspace(query.device, owner=workspace_owner),
            sparse_indices=swa_indices,
            compressed_kv_cache=(
                extra_cache.unsqueeze(-2) if extra_cache is not None else None
            ),
            out=kernel_out,
            bmm1_scale=scale,
            sinks=kernel_sinks,
            kv_layout="NHD",
            swa_topk_lens=swa_lens,
            extra_sparse_indices=extra_indices,
            extra_sparse_topk_lens=extra_lens,
        )
        if kernel_out is not out:
            out.copy_(kernel_out[..., :original_heads, :])


def forward_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    topk_length: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_topk_idxs: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    *,
    softmax_scale: float,
    sched_meta: Any = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    workspace_owner: Optional[FlashInferSparseMlaWorkspace] = None,
) -> torch.Tensor:
    from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
        pack_slots_to_paged,
    )

    batch, q_len, heads, dim = q.shape
    rows = batch * q_len
    if rows == 0:
        return torch.empty_like(q)
    swa_indices = topk_idxs.squeeze(2) if topk_idxs.dim() == 4 else topk_idxs
    extra_indices = extra_topk_idxs
    if extra_indices is not None and extra_indices.dim() == 4:
        extra_indices = extra_indices.squeeze(2)
    extra_decode_cache = extra_k_cache if extra_indices is not None else None
    # Packed native decode supplies page-64 SWA and supported head and Top-K
    # shapes, so only the row limit sends these dual-cache calls to prefill.
    is_dual_prefill = rows > DECODE_MAX_TOKENS and extra_decode_cache is not None
    swa_allowed = (
        (_DUAL_PREFILL_SWA_TOPK_WIDTH,) if is_dual_prefill else SM120_SWA_TOPK_WIDTHS
    )
    swa_pool_capacity = int(kv_cache.shape[0] * kv_cache.shape[1])
    swa_indices, swa_topk_lens = canonical_topk(
        swa_indices.reshape(rows, -1),
        topk_length,
        swa_allowed,
        max_slot=swa_pool_capacity,
        remap_padding=True,
    )
    if extra_indices is not None:
        extra_widths = (
            SM120_PREFILL_EXTRA_TOPK_WIDTHS
            if is_dual_prefill
            else SM120_EXTRA_TOPK_WIDTHS
        )
        extra_pool_capacity = (
            int(extra_decode_cache.shape[0] * extra_decode_cache.shape[1])
            if extra_decode_cache is not None
            else None
        )
        extra_indices, extra_topk_lens = canonical_topk(
            extra_indices.reshape(rows, -1),
            extra_topk_length,
            extra_widths,
            max_slot=extra_pool_capacity,
            remap_padding=True,
        )
    else:
        extra_topk_lens = None

    swa_packed_out, swa_remapped_out = (
        workspace_owner.packed_scratch(
            kv_cache.device,
            "swa",
            slot_count=int(swa_indices.numel()),
            page_size=64,
            allow_grow=not is_dual_prefill,
        )
        if workspace_owner is not None
        else (None, None)
    )
    swa_pack_kwargs = (
        {"packed_out": swa_packed_out, "remapped_out": swa_remapped_out}
        if swa_packed_out is not None and swa_remapped_out is not None
        else {}
    )
    swa_decode_cache, swa_indices = pack_slots_to_paged(
        kv_cache,
        swa_indices,
        page_size=64,
        row_lens=swa_topk_lens,
        **swa_pack_kwargs,
    )
    if extra_decode_cache is not None:
        page_size = 2 if int(extra_decode_cache.shape[1]) <= 2 else 64
        extra_packed_out, extra_remapped_out = (
            workspace_owner.packed_scratch(
                extra_decode_cache.device,
                "extra",
                slot_count=int(extra_indices.numel()),
                page_size=page_size,
                allow_grow=not is_dual_prefill,
            )
            if workspace_owner is not None
            else (None, None)
        )
        extra_pack_kwargs = (
            {"packed_out": extra_packed_out, "remapped_out": extra_remapped_out}
            if extra_packed_out is not None and extra_remapped_out is not None
            else {}
        )
        extra_decode_cache, extra_indices = pack_slots_to_paged(
            extra_decode_cache,
            extra_indices,
            page_size=page_size,
            row_lens=extra_topk_lens,
            **extra_pack_kwargs,
        )
    flat_q = q.reshape(batch * q_len, heads, dim).contiguous()
    flat_out = torch.empty_like(flat_q)
    run(
        query=flat_q,
        swa_cache=swa_decode_cache,
        swa_indices=swa_indices,
        swa_lens=swa_topk_lens,
        extra_cache=extra_decode_cache,
        extra_indices=extra_indices,
        extra_lens=extra_topk_lens,
        out=flat_out,
        scale=softmax_scale,
        sinks=attn_sink.float().contiguous(),
        workspace_owner=workspace_owner,
    )
    return flat_out.view_as(q)
