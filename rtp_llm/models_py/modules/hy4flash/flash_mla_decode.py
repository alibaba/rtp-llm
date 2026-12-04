"""Hy4-flash FlashMLA absorbed-MLA decode & DFly speculative attention adapters.

Adapts ``dsv41.flash_mla`` / native ``flash_mla`` (``flash_mla_sparse_fwd`` BF16
and ``flash_mla_with_kvcache`` FP8) to Hy4 absorbed MLA decode, sliding-window
(SWA), indexed top-k, folded-head dense, and DFly speculative-block paths:
  * Query absorption in latent frame ``q_nope @ kc`` + pre-RoPE M-RoPE split pack
    and per-head sigmoid gate + sink softmax normalization in epilogue.
  * Strict gate discipline: unsupported geometry / CPU / grad / missing kernel
    returns ``None`` for eager fallback; kernel/runtime errors chain ``RuntimeError``.
  * Positive-only wheel caching in ``_NATIVE_CACHE`` so test ``sys.modules`` hooks
    and ``_NATIVE_CACHE.clear()`` re-probe cleanly; capture-safe device ops only.
"""

from __future__ import annotations

import operator
import sys
from collections import OrderedDict
from typing import Dict, Optional, Tuple

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False

import functools

import torch

from rtp_llm.models_py.modules.hy4flash import fused_kv_write as _fused_kv_write
from rtp_llm.models_py.modules.hy4flash import nvfp4_kv_kernels as _nvfp4_kv_kernels
from rtp_llm.models_py.modules.hy4flash import paged_kernels as _paged_kernels
from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (
    sigmoid_gate_mul_flash as _sigmoid_gate_mul_flash,
)
from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (
    sigmoid_gate_mul_flash_fp8_ue8m0 as _sigmoid_gate_mul_flash_fp8_ue8m0,
)
from rtp_llm.models_py.utils import flash_mla_legacy as _fmla_legacy
from rtp_llm.models_py.utils.arch import is_sm90 as _is_sm90

_HY_KV_FP8_ENTRY_BYTES = 656
_HY_KV_NVFP4_ENTRY_BYTES = _nvfp4_kv_kernels.HY_KV_ENTRY_BYTES_NVFP4
_HY_KV_FP8_PAGE_SIZE = 64
_FP8_DECODE_MAX_Q_LEN = 16
_FP8_DECODE_MAX_Q_TOKENS = 4096
_FP8_SCHED_META_CACHE: OrderedDict = OrderedDict()
_FP8_SCHED_META_CACHE_MAX = 256
_FP8_SCHED_META_MAX_CACHE_ROWS = 4096

# Decode-arm step bound: plain decode (q_len=1) and target-verify blocks
# (q_len = gen_num_per_cycle + 1, <= 8 at the engine defaults) ride the
# kernel. Longer windows (prefill) keep the eager body — the chunked
# sparse_prefill form is a follow-up. Fail-safe direction: a larger verify
# block falls back to eager, never errors.
DECODE_MAX_Q_LEN = 8

# P7 (glue-elimination plan): the same sparse_fwd kernel serves prefill
# chunk widths (vLLM's HYV4FlashMLASparseImpl runs this exact form for
# prefill; _query_indices is q_len-general). The bound keeps the indices
# workspace <= PREFILL_MAX_Q_LEN x topk(2048) x 4B ~ 4 MiB/layer and
# matches the engine's per-forward chunk granularity; the indexed arm's
# kv_limit <= candidate_topk gate already keeps K in the dense-shortcut
# (indexer-no-op) regime — long-K prefill stays on the eager tail until
# the R4 recall-indices lane lands.
PREFILL_MAX_Q_LEN = 512

# Index-row tile width. The wheel's decode call form pads ``indices``'
# last dim to a 64 multiple and dsv41's triton translator asserts
# ``NUM_TOPK_TOKENS % BLOCK_N == 0``; the sparse_prefill interface itself
# documents only "-1 = invalid". Pad defensively — the -1 fill is skipped
# by the kernel either way.
_KERNEL_TOPK_MULTIPLE = 64
# flash-mla>=1.0.0+49e2000 asserts params.topk >= 128 in sm100 sparse prefill
# while accepting any 64-multiple >= 128 (e.g. 128, 192, 576, 2112).
_KERNEL_TOPK_MIN = 128


def _pad_topk(width: int) -> int:
    """Round topk width up to a 64-multiple of at least 128 for FlashMLA."""
    return max(
        _KERNEL_TOPK_MIN,
        ((int(width) + _KERNEL_TOPK_MULTIPLE - 1) // _KERNEL_TOPK_MULTIPLE)
        * _KERNEL_TOPK_MULTIPLE,
    )


def _pad_topk_128(width: int) -> int:
    """Round topk width up to a 128-multiple of at least 128 for SM100 Head128."""
    return max(128, ((int(width) + 127) // 128) * 128)


@functools.cache
def _get_sm_count_by_idx(dev_idx: int) -> int:
    try:
        return int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    except Exception:
        return 148


def _get_sm_count(device: Optional[torch.device] = None) -> int:
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return _get_sm_count_by_idx(int(idx))
    if torch.cuda.is_available():
        return _get_sm_count_by_idx(int(torch.cuda.current_device()))
    return 148


def _choose_folded_split_kv(
    t_eff: int, max_prefix: int, device: Optional[torch.device] = None
) -> int:
    """Choose Split-KV count NS for Head128 token-folded dense causal decode.

    Head128 pairs CTAs across 2 SMs per tile, so 1 full GPU wave holds
    ``wave_cap = max(1, sm_count // 2)`` tiles (74 on 148-SM Blackwell SM103).
    Choosing ``min(32, wave_cap // t_eff, max_prefix // 256)`` fills 1 wave
    across arbitrary (even, odd, or prime) batch sizes while keeping splits >=
    256 tokens and avoiding 2-wave thrashing (e.g., B=16 picks NS=2 [64 CTAs]
    instead of NS=4 [128 CTAs]; odd/non-pow2 B=3/5/10 pick NS=12/7/3).
    """
    if t_eff <= 0 or max_prefix < 256:
        return 1
    sm_count = _get_sm_count(device)
    wave_cap = max(1, sm_count // 2)
    return max(1, min(32, wave_cap // t_eff, max_prefix // 256))


_L2_PERSIST_CONFIGURED = False


def _ensure_l2_persist_configured() -> None:
    """Disable FlashMLA's per-call persisting-L2 cudaDeviceSetLimit GPU drain
    once via dsv41's existing policy helper (only when the real wheel is loaded,
    never inside sys.modules mocks)."""
    global _L2_PERSIST_CONFIGURED
    if _L2_PERSIST_CONFIGURED:
        return
    try:
        from rtp_llm.models_py.modules.dsv41.fp8.attention import (
            _configure_flash_mla_l2_persist,
        )

        _configure_flash_mla_l2_persist()
        _L2_PERSIST_CONFIGURED = True
    except Exception:
        pass


def _legacy_flash_mla_sparse_fwd(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    heads = q.shape[-2]
    kernel_heads = ((heads + 63) // 64) * 64
    if kernel_heads != heads:
        q = torch.nn.functional.pad(q, (0, 0, 0, kernel_heads - heads))
        if attn_sink is not None:
            attn_sink = torch.nn.functional.pad(
                attn_sink, (0, kernel_heads - heads), value=float("inf")
            )
    output, maximum, lse = _fmla_legacy.flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length
    )
    return output[:, :heads], maximum[:, :heads], lse[:, :heads]


def _probe_native_flash_mla_attrs(*attr_names: str):
    "Return requested legacy ``flash_mla`` callables iff loaded from real wheel."
    try:
        fm_mod = _fmla_legacy.get_legacy_flash_mla()
    except ImportError:
        return None
    try:
        if fm_mod.__file__ is None:
            return None
        objs = tuple(operator.attrgetter(name)(fm_mod) for name in attr_names)
        if not all(
            callable(obj)
            and obj.__module__.startswith(("flash_mla_legacy", "flash_mla"))
            for obj in objs
        ):
            return None
    except AttributeError:
        return None
    _ensure_l2_persist_configured()
    return objs


def _probe_unpatched_native_sparse():
    "Return ``native_sparse`` callable from legacy FlashMLA."
    res = _probe_native_flash_mla_attrs("flash_mla_sparse_fwd")
    return res[0] if res is not None else None


def choose_sparse_padded_topk(T: int, topk: int, *, is_fp8_kv: bool = False) -> int:
    """Return the smallest 64-aligned topk width >= _pad_topk(topk) that
    aligns Split-KV to the SM-wave optimum with zero downstream F.pad."""
    base = _pad_topk(topk)
    ns_pad = (
        _choose_fp8_split_kv(T, base, allow_pad=True)
        if is_fp8_kv
        else _choose_split_kv(T, base, allow_pad=True)
    )
    if ns_pad <= 1:
        return base
    padded = ns_pad * _pad_topk((topk + ns_pad - 1) // ns_pad)
    if is_fp8_kv:
        if T * ns_pad > _FP8_DECODE_MAX_Q_TOKENS:
            return base
        if _choose_fp8_split_kv(T, padded) != ns_pad:
            return base
    elif _choose_split_kv(T, padded) != ns_pad:
        return base
    return padded


def _probe_unpatched_native_fp8_with_kvcache():
    "Return ``(flash_mla_with_kvcache, get_mla_metadata)`` from legacy FlashMLA."
    return _probe_native_flash_mla_attrs("flash_mla_with_kvcache", "get_mla_metadata")


def can_use_fp8_kvcache_direct_paged(kv_3d: torch.Tensor, b: int, q_len: int) -> bool:
    """Gate for zero-conversion ``flash_mla_with_kvcache(is_fp8_kvcache=True)``
    reading native ``[n_blocks * stride_slots, 1, 656]`` uint8 KV pools."""
    if torch.is_grad_enabled():
        return False
    if not kv_3d.is_cuda or torch.version.hip or not kv_3d.is_contiguous():
        return False
    if kv_3d.dtype != torch.uint8 or kv_3d.dim() != 3:
        return False
    if (
        int(kv_3d.shape[1]) != 1
        or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
        or int(kv_3d.shape[0]) <= 0
        or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
    ):
        return False
    if not (1 <= int(q_len) <= _FP8_DECODE_MAX_Q_LEN):
        return False
    if int(b) * int(q_len) > _FP8_DECODE_MAX_Q_TOKENS:
        return False
    if not _sm_ok(kv_3d.device):
        return False
    if not _native_available():
        return False
    return _probe_unpatched_native_fp8_with_kvcache() is not None


def _fp8_sched_meta(
    get_meta_fn,
    t_tokens: int,
    q_heads: int,
    topk: int,
    device: torch.device,
    topk_len: Optional[torch.Tensor],
    step_index_cache: Optional[Dict],
):
    """Build or cache ``FlashMLASchedMeta`` for FP8 ``flash_mla_with_kvcache``.

    When ``topk_len is None`` (static ``M3`` mode: valid vs invalid keys are
    marked purely via ``-1`` padding in ``indices``), SM100/SM103's
    ``FlashMLASchedMeta`` initializes static host-derived buffers once on its
    first eager call (``have_initialized=True``) and can be reused read-only
    across eager steps and CUDA Graph capture/replay without re-running
    ``get_mla_metadata``. When ``topk_len is not None`` (``M1``), the kernel
    mutates ``tile_scheduler_metadata`` per call based on runtime
    ``topk_length``, so it never enters the global cache or crosses CG capture.
    """
    sm90 = _is_sm90(device)
    capturing = torch.cuda.is_current_stream_capturing()
    if topk_len is None and int(t_tokens) <= _FP8_SCHED_META_MAX_CACHE_ROWS:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else int(torch.cuda.current_device())
        )
        key = (
            id(get_meta_fn),
            int(t_tokens),
            int(q_heads),
            int(topk),
            dev_idx,
        )
        meta = _FP8_SCHED_META_CACHE[key] if key in _FP8_SCHED_META_CACHE else None
        if meta is not None:
            try:
                meta_initialized = bool(meta.have_initialized)
            except AttributeError:
                meta_initialized = False
        else:
            meta_initialized = False
        if meta is not None and ((not capturing) or ((not sm90) and meta_initialized)):
            _FP8_SCHED_META_CACHE.move_to_end(key)
            return meta
        meta, _ = get_meta_fn(
            cache_seqlens=None,
            num_q_tokens_per_head_k=int(t_tokens) * int(q_heads),
            topk=int(topk),
            num_heads_q=int(q_heads),
            num_heads_k=1,
            is_fp8_kvcache=True,
        )
        if not capturing:
            _FP8_SCHED_META_CACHE[key] = meta
            if len(_FP8_SCHED_META_CACHE) > _FP8_SCHED_META_CACHE_MAX:
                _FP8_SCHED_META_CACHE.popitem(last=False)
        return meta

    if topk_len is not None and step_index_cache is not None and not capturing:
        sched_cache = step_index_cache.setdefault("_fp8_sched_meta", {})
        key = (
            "fp8_meta",
            id(get_meta_fn),
            int(t_tokens),
            int(q_heads),
            int(topk),
            int(topk_len.data_ptr()),
        )
        meta = sched_cache[key] if key in sched_cache else None
        if meta is None:
            meta, _ = get_meta_fn(
                cache_seqlens=None,
                num_q_tokens_per_head_k=int(t_tokens) * int(q_heads),
                topk=int(topk),
                num_heads_q=int(q_heads),
                num_heads_k=1,
                is_fp8_kvcache=True,
            )
            step_index_cache.setdefault("_keepalive", []).append(topk_len)
            sched_cache[key] = meta
        return meta

    meta, _ = get_meta_fn(
        cache_seqlens=None,
        num_q_tokens_per_head_k=int(t_tokens) * int(q_heads),
        topk=int(topk),
        num_heads_q=int(q_heads),
        num_heads_k=1,
        is_fp8_kvcache=True,
    )
    return meta


def is_nvfp4_kv_3d(kv_3d: Optional[torch.Tensor]) -> bool:
    """Whether ``kv_3d`` is a ``[total_slots, 1, 432]`` uint8 NVFP4 KV pool view."""
    return (
        kv_3d is not None
        and kv_3d.dtype == torch.uint8
        and kv_3d.dim() == 3
        and int(kv_3d.shape[1]) == 1
        and int(kv_3d.shape[2]) == _HY_KV_NVFP4_ENTRY_BYTES
    )


def _upconvert_packed_kv_to_bf16(
    kv_3d: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    table: torch.Tensor,
    k_max: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    entry_bytes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize active packed KV rows into a contiguous BF16 view ``[B * k_max, 1, 576]``."""
    b = int(table.shape[0])
    kv_bf = _paged_kernels.paged_read(
        kv_3d.reshape(-1),
        starts,
        ends,
        table,
        int(k_max),
        int(seq),
        int(stride_slots) * entry_bytes,
        int(table.shape[1]),
        int(n_blocks),
        entry_bytes,
        None,
        validate=False,
    )
    bf_tbl = torch.arange(b, dtype=torch.int32, device=kv_3d.device).unsqueeze(1)
    return kv_bf.view(b * int(k_max), 1, 576), bf_tbl


def _upconvert_fp8_kv_to_bf16(
    kv_3d: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    table: torch.Tensor,
    k_max: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _upconvert_packed_kv_to_bf16(
        kv_3d,
        starts,
        ends,
        table,
        k_max,
        seq,
        stride_slots,
        n_blocks,
        _HY_KV_FP8_ENTRY_BYTES,
    )


def _upconvert_nvfp4_kv_to_bf16(
    kv_3d: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    table: torch.Tensor,
    k_max: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _upconvert_packed_kv_to_bf16(
        kv_3d,
        starts,
        ends,
        table,
        k_max,
        seq,
        stride_slots,
        n_blocks,
        _HY_KV_NVFP4_ENTRY_BYTES,
    )


def _choose_split_kv(T: int, topk: int, *, allow_pad: bool = False) -> int:
    """Choose Split-KV count NS in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32} for SM103
    decode / sp_verify (148 SMs, 1 CTA/SM at 230 KB smem) while keeping every
    split chunk a 64-multiple >= 128.

    * Large dense/DFLY contexts (``topk >= 4096``, e.g. 64K DFLY layers taking
      1087 us/layer at NS=1): minimizes wave cost ``ceil(T * NS / 148) / NS``
      within ``<= 2`` waves (T=6 -> NS=24 [144 CTAs, 1 wave], T=24 -> NS=6
      [144 CTAs, 1 wave], T=48 -> NS=3 [144 CTAs, 1 wave], T=96 -> NS=3
      [288 CTAs, 2 full waves = 97.3% SM util -> ~0.67x vs NS=1]).
    * Medium sparse contexts (``topk >= 1024``, e.g. K=2048 indexed layers):
      splits up to NS=8 inside 1 wave ``T * NS <= 148`` (T=1..16 -> NS=8,
      T=17..36 -> NS=4, T=37..74 -> NS=2, T>74 -> NS=1).
    * Short window contexts (``topk >= 512``, e.g. K=512 sliding layers):
      splits up to NS=4 for T <= 16.
    """
    if T <= 0 or topk < 256:
        return 1
    if topk >= 4096:
        base_waves = (T + 147) // 148
        if base_waves > 2:
            return 1
        best_ns = 1
        best_cost = float(base_waves)
        for ns in (2, 3, 4, 6, 8, 12, 16, 24, 32):
            if not allow_pad:
                if topk % ns != 0:
                    continue
                chunk = topk // ns
                if chunk < _KERNEL_TOPK_MIN or (chunk % _KERNEL_TOPK_MULTIPLE) != 0:
                    continue
            else:
                chunk = _pad_topk((topk + ns - 1) // ns)
                if chunk < _KERNEL_TOPK_MIN:
                    continue
            waves = (T * ns + 147) // 148
            if waves > base_waves * 2:
                continue
            cost = waves / float(ns)
            if cost < best_cost - 1e-6 and cost <= base_waves * 0.85:
                best_cost = cost
                best_ns = ns
        return best_ns
    if topk >= 1024:
        # General wave-packing formula across arbitrary T and splits
        # (e.g. T=24->6, T=48->3, T=96->1, T=192->2 on 148-SM SM103):
        # - Single-wave regime (base_waves == 1, T > 74): NS=1 stays in 1 wave
        #   with zero split/combine tail overhead.
        # - Multi-wave regime (base_waves == 2, e.g. T=192): rank candidates by
        #   wave + tail/combine cost while gating work cost <= 0.94 * base_waves,
        #   so T=192 picks NS=2 (chunk=1024, zero pad waste, 3 waves).
        base_waves = (T + 147) // 148
        if base_waves > 2:
            return 1
        if base_waves == 1 and T > 74:
            return 1
        best_ns = 1
        best_waves = 999
        best_score = float(base_waves) * 1e9
        for ns in (8, 6, 5, 4, 3, 2):
            if not allow_pad:
                if topk % ns != 0:
                    continue
                chunk = topk // ns
                if chunk < _KERNEL_TOPK_MIN or (chunk % _KERNEL_TOPK_MULTIPLE) != 0:
                    continue
            else:
                chunk = _pad_topk((topk + ns - 1) // ns)
                if chunk < _KERNEL_TOPK_MIN:
                    continue
            waves = (T * ns + 147) // 148
            if waves > base_waves * 2:
                continue
            cost = (waves * float(chunk)) / float(topk)
            if cost > base_waves * 0.94:
                continue
            score = (waves * (float(chunk) + 300.0)) / float(topk)
            if score < best_score - 1e-6 or (
                abs(score - best_score) <= 1e-6 and waves < best_waves
            ):
                best_score = score
                best_waves = waves
                best_ns = ns
        return best_ns
    elif topk >= 512:
        if T > 16:
            return 1
        candidates = (4, 2)
        cta_cap = 64
    else:
        if T > 16:
            return 1
        candidates = (2,)
        cta_cap = 32

    for ns in candidates:
        if not allow_pad:
            if topk % ns != 0:
                continue
            chunk = topk // ns
            if chunk < _KERNEL_TOPK_MIN or (chunk % _KERNEL_TOPK_MULTIPLE) != 0:
                continue
        else:
            chunk = _pad_topk((topk + ns - 1) // ns)
            if chunk < _KERNEL_TOPK_MIN:
                continue
        if T * ns <= cta_cap:
            return ns
    return 1


def _choose_fp8_split_kv(T: int, topk: int, *, allow_pad: bool = False) -> int:
    """SM103 Split-KV heuristic tailored for FP8 656B ``flash_mla_with_kvcache``.

    Calibrated on 148-SM SM103 with ``topk_length=None`` (M3) + cached static
    ``FlashMLASchedMeta`` and ``-1``-padded indices:
    * Large contexts (``topk >= 4096``): wave-packed Split-KV bounded by
      ``_FP8_DECODE_MAX_Q_TOKENS``.
    * DFLY reuse contexts (``2049 <= topk < 4096``): ``T<=8 -> 12``
      (2304=12*192), ``T<=32 -> 6`` (2304=6*384), ``T<=48 -> 3`` (2112=3*704).
    * Indexed 2K contexts (``1024 <= topk <= 2048``): ``T<=16 -> 8``
      (2048=8*256), ``T<=32 -> 6`` (2304=6*384 padded, or 4->2048 unpadded).
    * Sliding window contexts (``512 <= topk < 1024``): ``T<=8 -> 4``
      (512=4*128), ``T<=24 -> 3`` (576=3*192).
    """
    if T <= 0 or topk < 512:
        return 1
    if topk >= 4096:
        ns = _choose_split_kv(T, topk, allow_pad=allow_pad)
        return ns if T * ns <= _FP8_DECODE_MAX_Q_TOKENS else 1
    if topk > 2048:
        if T <= 8:
            candidates = (12, 8, 6, 4, 3, 2)
        elif T <= 32:
            candidates = (6, 4, 3, 2)
        elif T <= 48:
            candidates = (3, 2)
        else:
            ns = _choose_split_kv(T, topk, allow_pad=allow_pad)
            return ns if T * ns <= _FP8_DECODE_MAX_Q_TOKENS else 1
    elif topk >= 1024:
        if T <= 16:
            candidates = (8, 6, 4, 3, 2)
        elif T <= 32:
            candidates = (6, 4, 2)
        else:
            ns = _choose_split_kv(T, topk, allow_pad=allow_pad)
            return ns if T * ns <= _FP8_DECODE_MAX_Q_TOKENS else 1
    else:
        if T <= 8:
            candidates = (4, 2)
        elif T <= 24:
            candidates = (3,)
        else:
            return 1

    for ns in candidates:
        if T * ns > _FP8_DECODE_MAX_Q_TOKENS:
            continue
        if not allow_pad:
            if (topk % ns) != 0:
                continue
            chunk = topk // ns
            if chunk < _KERNEL_TOPK_MIN or (chunk % _KERNEL_TOPK_MULTIPLE) != 0:
                continue
        else:
            chunk = _pad_topk((topk + ns - 1) // ns)
            if chunk < _KERNEL_TOPK_MIN:
                continue
        return ns
    return 1


if _HAS_TRITON:

    @triton.jit
    def _hy4_q_rope_split_pack_kernel(
        qn_ptr,  # bf16 [T, H, 512] contiguous (L2-hot output of cuBLAS bmm(q_nope, kc))
        qp_ptr,  # bf16 [B, S, H, 64] (strides qp_sB, qp_sS, qp_sH, 1)
        cos_ptr,  # fp32 [1|B, S, 64] (unused if not APPLY_ROPE)
        sin_ptr,  # fp32 [1|B, S, 64]
        tlen_ptr,  # int32 [T] (unused if not HAS_TLEN)
        qout_ptr,  # bf16 [T * NS, Q_HEADS, 576] contiguous
        slen_ptr,  # int32 [T * NS] (unused if not HAS_TLEN)
        S,
        qn_sT,
        qn_sH,
        qp_sB,
        qp_sS,
        qp_sH,
        c_s0,
        c_s1,
        CHUNK,
        H: tl.constexpr,
        Q_HEADS: tl.constexpr,
        NS: tl.constexpr,
        NS_PAD: tl.constexpr,
        APPLY_ROPE: tl.constexpr,
        PAD_HEADS: tl.constexpr,
        HAS_TLEN: tl.constexpr,
        BH: tl.constexpr,
    ):
        """One-launch Q-RoPE + Split-KV Q broadcast + head zero-pad + split
        topk_length builder right after cuBLAS ``bmm(q_nope, kc)`` (BH-head tiled)."""
        t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        b = t // S
        s = t % S
        offs_h = hb * BH + tl.arange(0, BH)
        h_ok = offs_h < H

        offs_d = tl.arange(0, 512)
        qn = tl.load(
            qn_ptr + t * qn_sT + offs_h[:, None] * qn_sH + offs_d[None, :],
            mask=h_ok[:, None],
            other=0.0,
        )

        offs_r = tl.arange(0, 64)
        qp = tl.load(
            qp_ptr + b * qp_sB + s * qp_sS + offs_h[:, None] * qp_sH + offs_r[None, :],
            mask=h_ok[:, None],
            other=0.0,
        )
        if APPLY_ROPE:
            qe, qo = tl.split(tl.reshape(qp.to(tl.float32), (BH, 32, 2)))
            offs_r2 = tl.arange(0, 32)
            c_off = b * c_s0 + s * c_s1 + offs_r2
            cq = tl.load(cos_ptr + c_off).to(tl.bfloat16).to(tl.float32)
            sq = tl.load(sin_ptr + c_off).to(tl.bfloat16).to(tl.float32)
            oe = qe * cq[None, :] - qo * sq[None, :]
            oo = qo * cq[None, :] + qe * sq[None, :]
            qp_out = tl.reshape(tl.join(oe, oo), (BH, 64)).to(tl.bfloat16)
        else:
            qp_out = qp

        for si in range(NS):
            dst = (t * NS + si) * (Q_HEADS * 576) + offs_h[:, None] * 576
            tl.store(qout_ptr + dst + offs_d[None, :], qn, mask=h_ok[:, None])
            tl.store(qout_ptr + dst + 512 + offs_r[None, :], qp_out, mask=h_ok[:, None])

        if PAD_HEADS:
            z512 = tl.zeros((BH, 512), dtype=tl.bfloat16)
            z64 = tl.zeros((BH, 64), dtype=tl.bfloat16)
            for mult in tl.static_range(1, (Q_HEADS + H - 1) // H):
                hp = mult * H + offs_h
                hp_ok = h_ok & (hp < Q_HEADS)
                for si in range(NS):
                    dst = (t * NS + si) * (Q_HEADS * 576) + hp[:, None] * 576
                    tl.store(
                        qout_ptr + dst + offs_d[None, :], z512, mask=hp_ok[:, None]
                    )
                    tl.store(
                        qout_ptr + dst + 512 + offs_r[None, :], z64, mask=hp_ok[:, None]
                    )

        if HAS_TLEN:
            if hb == 0:
                tlen = tl.load(tlen_ptr + t)
                offs_s = tl.arange(0, NS_PAD)
                smask = offs_s < NS
                slen = tl.minimum(tl.maximum(tlen - offs_s * CHUNK, 0), CHUNK)
                tl.store(slen_ptr + t * NS + offs_s, slen, mask=smask)

    @triton.jit
    def _hy4_splitkv_lse_sink_combine_kernel(
        out_ptr,  # bf16 [T * NS, Q_HEADS, 512] (strides o_sT, o_sH, 1)
        lse_ptr,  # fp32 [T * NS, Q_HEADS] (strides l_sT, l_sH)
        sink_ptr,  # fp32 [H]
        tlen_ptr,  # int32 [T] (unused if not HAS_TLEN)
        out_ht_ptr,  # bf16 [H, T, 512] contiguous head-major for cuBLAS bmm(out_ht, vc^T)
        T,
        o_sT,
        o_sH,
        l_sT,
        l_sH,
        CHUNK,
        H: tl.constexpr,
        NS: tl.constexpr,
        NS_PAD: tl.constexpr,
        HAS_TLEN: tl.constexpr,
        BH: tl.constexpr,
    ):
        """One-pass Split-KV LSE + attn_sink combine kernel writing contiguous
        ``[H, T, 512]`` directly for cuBLAS ``bmm(out_ht, vc.transpose(1, 2))``
        (BH-head tiled).

        Skips empty splits completely (0 HBM reads on empty splits, 0 NaN risk
        even if an empty split had NaN/inf).
        """
        t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        offs_h = hb * BH + tl.arange(0, BH)
        h_ok = offs_h < H

        offs_s = tl.arange(0, NS_PAD)
        s_in = offs_s < NS
        sink_h = tl.load(sink_ptr + offs_h, mask=h_ok, other=float("-inf")).to(
            tl.float32
        )
        lse = tl.load(
            lse_ptr + (t * NS + offs_s[None, :]) * l_sT + offs_h[:, None] * l_sH,
            mask=h_ok[:, None] & s_in[None, :],
            other=float("-inf"),
        ).to(tl.float32)
        if HAS_TLEN:
            tlen = tl.load(tlen_ptr + t)
            s_ok = s_in[None, :] & ((offs_s[None, :] * CHUNK) < tlen)
        else:
            s_ok = s_in[None, :]
        valid = h_ok[:, None] & s_ok & (lse == lse) & (lse > -1e30) & (lse < 1e30)
        lse_safe = tl.where(valid, lse, float("-inf"))
        m = tl.maximum(tl.max(lse_safe, axis=1), sink_h)
        m_ok = (m > -1e30) & (m < 1e30)
        m_safe = tl.where(m_ok, m, 0.0)
        ex = tl.where(valid & m_ok[:, None], tl.exp(lse_safe - m_safe[:, None]), 0.0)
        sink_e = tl.where(h_ok & m_ok, tl.exp(sink_h - m_safe), 0.0)
        denom = tl.sum(ex, axis=1) + sink_e
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        w = ex * inv_denom[:, None]

        offs_d = tl.arange(0, 512)
        acc = tl.zeros((BH, 512), dtype=tl.float32)
        for si in range(NS):
            w_si = tl.sum(tl.where(offs_s[None, :] == si, w, 0.0), axis=1)
            w_pos = h_ok & (w_si > 0.0)
            if tl.sum(w_pos.to(tl.int32), axis=0) > 0:
                o_si = tl.load(
                    out_ptr
                    + (t * NS + si) * o_sT
                    + offs_h[:, None] * o_sH
                    + offs_d[None, :],
                    mask=w_pos[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc += w_si[:, None] * o_si
        tl.store(
            out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :],
            acc.to(tl.bfloat16),
            mask=h_ok[:, None],
        )


def _q_rope_split_pack(
    q_nope_abs: torch.Tensor,  # bf16 [T, H, 512]
    q_pe: torch.Tensor,  # bf16 [B, S, H, 64]
    *,
    q_pe_cos_sin=None,
    q_heads: int,
    ns: int,
    chunk: int,
    topk_length: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not _HAS_TRITON or torch.is_grad_enabled() or not q_nope_abs.is_cuda:
        return None
    B, S, H, rope_d = (int(x) for x in q_pe.shape)
    T = B * S
    if (
        T <= 0
        or ns < 2
        or ns > 32
        or rope_d != 64
        or int(q_nope_abs.shape[0]) != T
        or int(q_nope_abs.shape[1]) != H
        or int(q_nope_abs.shape[2]) != 512
        or q_nope_abs.stride(2) != 1
        or q_pe.stride(3) != 1
        or q_heads < H
    ):
        return None
    apply_rope = q_pe_cos_sin is not None
    if apply_rope:
        cos, sin = q_pe_cos_sin
        if (
            not cos.is_cuda
            or not sin.is_cuda
            or cos.dtype != torch.float32
            or sin.dtype != torch.float32
            or cos.dim() != 3
            or cos.shape[0] not in (1, B)
            or tuple(cos.shape[1:]) != (S, 64)
            or tuple(sin.shape) != tuple(cos.shape)
            or cos.stride() != sin.stride()
            or cos.stride(2) != 1
        ):
            return None
        c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
        c_s1 = int(cos.stride(1))
    else:
        cos = q_nope_abs
        sin = q_nope_abs
        c_s0 = 0
        c_s1 = 0

    q_out = torch.empty(
        (T * ns, q_heads, 576), dtype=torch.bfloat16, device=q_nope_abs.device
    )
    has_tlen = topk_length is not None
    if has_tlen:
        tlen_c = (
            topk_length.reshape(T)
            .to(device=q_nope_abs.device, dtype=torch.int32)
            .contiguous()
        )
        split_len = torch.empty((T * ns,), dtype=torch.int32, device=q_nope_abs.device)
    else:
        tlen_c = q_out
        split_len = None
    ns_pad = triton.next_power_of_2(ns)
    bh = 4
    _hy4_q_rope_split_pack_kernel[(T, triton.cdiv(H, bh))](
        q_nope_abs,
        q_pe,
        cos,
        sin,
        tlen_c,
        q_out,
        split_len if has_tlen else q_out,
        S,
        int(q_nope_abs.stride(0)),
        int(q_nope_abs.stride(1)),
        int(q_pe.stride(0)),
        int(q_pe.stride(1)),
        int(q_pe.stride(2)),
        c_s0,
        c_s1,
        int(chunk),
        H=H,
        Q_HEADS=q_heads,
        NS=ns,
        NS_PAD=ns_pad,
        APPLY_ROPE=apply_rope,
        PAD_HEADS=(q_heads > H),
        HAS_TLEN=has_tlen,
        BH=bh,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q_out, (split_len if has_tlen else topk_length)


def _splitkv_lse_sink_combine(
    attn_latent: torch.Tensor,  # bf16 [T * NS, Q_HEADS, 512]
    lse: torch.Tensor,  # fp32 [T * NS, Q_HEADS]
    sink: torch.Tensor,  # fp32 [H]
    topk_length: Optional[torch.Tensor],  # int32 [T]
    T: int,
    H: int,
    ns: int,
    chunk: int,
) -> Optional[torch.Tensor]:
    """Combine Split-KV outputs + LSE + attn_sink -> contiguous ``[H, T, 512]``."""
    if not _HAS_TRITON or torch.is_grad_enabled() or not attn_latent.is_cuda:
        return None
    if (
        T <= 0
        or ns < 2
        or ns > 32
        or attn_latent.dtype != torch.bfloat16
        or attn_latent.dim() != 3
        or int(attn_latent.shape[0]) != T * ns
        or int(attn_latent.shape[1]) < H
        or int(attn_latent.shape[2]) != 512
        or attn_latent.stride(2) != 1
        or lse.dim() != 2
        or int(lse.shape[0]) != T * ns
        or int(lse.shape[1]) < H
        or int(sink.numel()) != H
    ):
        return None
    has_tlen = topk_length is not None
    tlen_c = (
        topk_length.reshape(T)
        .to(device=attn_latent.device, dtype=torch.int32)
        .contiguous()
        if has_tlen
        else attn_latent
    )
    out_ht = torch.empty((H, T, 512), dtype=torch.bfloat16, device=attn_latent.device)
    ns_pad = triton.next_power_of_2(ns)
    bh = 4
    _hy4_splitkv_lse_sink_combine_kernel[(T, triton.cdiv(H, bh))](
        attn_latent,
        lse,
        sink,
        tlen_c,
        out_ht,
        T,
        int(attn_latent.stride(0)),
        int(attn_latent.stride(1)),
        int(lse.stride(0)),
        int(lse.stride(1)),
        int(chunk),
        H=H,
        NS=ns,
        NS_PAD=ns_pad,
        HAS_TLEN=has_tlen,
        BH=bh,
        num_warps=4,
    )
    return out_ht


# Wheel-availability cache (test seam; positive results only — see the
# module docstring).
_NATIVE_CACHE: Dict[str, bool] = {}

_SM_OK_CACHE: Dict[int, bool] = {}

_SINK_PAD_CACHE: Dict[
    Tuple[int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]
] = {}


def _get_sink_pad(sink: torch.Tensor, h: int, kernel_heads: int) -> torch.Tensor:
    if sink.is_cuda and torch.cuda.is_current_stream_capturing():
        return torch.nn.functional.pad(sink, (0, kernel_heads - h), value=float("inf"))
    try:
        version = int(sink._version)
    except RuntimeError:
        # Inference tensors do not track version counters; skip memoization
        # so in-place rewrites cannot observe stale cached padding.
        return torch.nn.functional.pad(sink, (0, kernel_heads - h), value=float("inf"))
    key = (id(sink), int(sink.data_ptr()), version, int(h), int(kernel_heads))
    hit = _SINK_PAD_CACHE[key] if key in _SINK_PAD_CACHE else None
    if hit is not None and hit[0] is sink:
        return hit[1]
    if len(_SINK_PAD_CACHE) >= 256:
        _SINK_PAD_CACHE.clear()
    padded = torch.nn.functional.pad(sink, (0, kernel_heads - h), value=float("inf"))
    _SINK_PAD_CACHE[key] = (sink, padded)
    return padded


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["T", "H", "Q_HEADS", "D"])
    def _hy4_zero_pad_heads_kernel(
        q_ptr,  # bf16 [T, Q_HEADS, D]
        T,
        H,
        Q_HEADS,
        D,
        BLOCK: tl.constexpr,
    ):
        """Zero only padded tail heads ``q[:, H:Q_HEADS, :]`` in 1 launch
        (0 ``at::native::FillFunctor``)."""
        pid = tl.program_id(0).to(tl.int64)
        pad_h = Q_HEADS - H
        n_per_tok = pad_h * D
        total = T * n_per_tok
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        t = offs // n_per_tok
        rem = offs - t * n_per_tok
        h = H + (rem // D)
        d = rem - (rem // D) * D
        idx = (t * Q_HEADS + h) * D + d
        tl.store(q_ptr + idx, tl.zeros((BLOCK,), dtype=tl.bfloat16), mask=mask)


def _zero_pad_heads(q_abs: torch.Tensor, h: int, q_heads: int) -> None:
    if h >= q_heads:
        return
    if (
        _HAS_TRITON
        and q_abs.is_cuda
        and q_abs.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
    ):
        T = int(q_abs.shape[0])
        D = int(q_abs.shape[2])
        total = T * (q_heads - h) * D
        if total > 0:
            block = 1024
            _hy4_zero_pad_heads_kernel[(triton.cdiv(total, block),)](
                q_abs, T, h, q_heads, D, BLOCK=block, num_warps=4
            )
        return
    q_abs[:, h:, :].zero_()


def _native_available() -> bool:
    "Per-call wheel probe; only positive results are cached."
    if "ok" in _NATIVE_CACHE and _NATIVE_CACHE["ok"]:
        return True
    version = torch.version.cuda
    if not version:
        return False
    try:
        major, minor = map(int, version.split(".")[:2])
    except (AttributeError, ValueError):  # pragma: no cover - odd torch build
        return False
    if (major, minor) < (12, 9):
        return False
    try:
        fm_mod = _fmla_legacy.get_legacy_flash_mla()
        try:
            fm_file = fm_mod.__file__
        except AttributeError:
            fm_file = None
        if fm_file is not None:
            _ensure_l2_persist_configured()
        _NATIVE_CACHE["ok"] = True
        return True
    except ImportError:
        return False


def _sm_ok(device: torch.device) -> bool:
    """Wheel cubin coverage: sm_100-family + sm_90a (the pinned wheel's
    CI-proven lanes). Cached per device index (unlike the wheel probe,
    the device property cannot change under test patching)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SM_OK_CACHE:
        try:
            _SM_OK_CACHE[index] = torch.cuda.get_device_capability(index)[0] >= 9
        except (RuntimeError, ValueError):  # pragma: no cover - device vanished
            _SM_OK_CACHE[index] = False
    return _SM_OK_CACHE[index]


def _gate_miss_reason(
    *,
    q_nope: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    sink: torch.Tensor,
    window: Optional[int],
) -> Optional[str]:
    """Geometry + environment gate. A miss reason means the caller keeps
    its eager body; model-geometry misses (mini/test dims, fp32 tensors)
    and a missing wheel are ordinary fallbacks, not errors. Tensor checks
    run BEFORE the wheel probe so CPU paths never touch the import.
    ``window=None`` (the indexed dense-causal arm) skips the window
    check — that arm has no window by construction."""
    if torch.is_grad_enabled():
        return "grad enabled (no kernel backward)"
    if not q_nope.is_cuda or torch.version.hip:
        return "cpu/hip device"
    for tensor in (q_nope, latent_full, rope_full):
        if tensor.dtype is not torch.bfloat16:
            return f"dtype {tensor.dtype} (kernel lane is bf16)"
    if sink.dtype is not torch.float32:
        return f"sink dtype {sink.dtype} (fp32 contract)"
    kv_lora = int(latent_full.shape[-1])
    rope_d = int(rope_full.shape[-1])
    if kv_lora != 512:
        return f"kv_lora_rank {kv_lora} (wheel d_v contract: 512)"
    if kv_lora + rope_d != 576:
        return f"kv head dim {kv_lora + rope_d} (kernel lane: 576)"
    if q_nope.dim() != 4 or latent_full.dim() != 3 or rope_full.dim() != 3:
        return "unexpected tensor rank"
    if window is not None and int(window) < 1:
        return f"sliding_window {window}"
    if not _native_available():
        return "flash_mla wheel unavailable"
    if not _sm_ok(q_nope.device):
        return "no flash_mla cubins (sm < 90)"
    return None


def can_use_flash_mla(
    q_nope: torch.Tensor,
    sink: torch.Tensor,
    kv_lora: int,
    rope_d: int,
    window: Optional[int] = None,
) -> bool:
    """Cheap pre-read eligibility check matching ``_gate_miss_reason`` so
    ``Hy4GatedMla`` can choose sparse ``read_indices`` without materializing
    the full-history KV tensor first."""
    if torch.is_grad_enabled():
        return False
    if not q_nope.is_cuda or torch.version.hip:
        return False
    if q_nope.dtype is not torch.bfloat16 or sink.dtype is not torch.float32:
        return False
    if int(kv_lora) != 512 or int(kv_lora) + int(rope_d) != 576:
        return False
    if q_nope.dim() != 4:
        return False
    if window is not None and int(window) < 1:
        return False
    return _native_available() and _sm_ok(q_nope.device)


def _fused_window(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """``cat([latent, rope], -1)`` — zero-copy when possible.

    The paged bridge's windowed read returns ``latent``/``rope`` as the
    adjacent last-dim slices ``read[..., :512]`` / ``read[..., 512:]`` of
    one contiguous gather; when the slices are provably adjacent views of
    a parent of exactly the fused width, the PARENT is returned (no copy,
    same storage). Everything else — separate tensors, non-adjacent
    slices, a parent wider than the fused width (row padding) — falls
    back to a plain cat.
    """
    if (
        latent.dim() == 3
        and rope.dim() == 3
        and tuple(latent.shape[:-1]) == tuple(rope.shape[:-1])
        and latent.stride(-1) == 1
        and rope.stride(-1) == 1
        and latent.untyped_storage().data_ptr() == rope.untyped_storage().data_ptr()
        and rope.storage_offset() == latent.storage_offset() + latent.shape[-1]
    ):
        fused_w = int(latent.shape[-1]) + int(rope.shape[-1])
        fused_shape = tuple(latent.shape[:-1]) + (fused_w,)
        base = latent._base
        if (
            base is not None
            and tuple(base.shape) == fused_shape
            and base.is_contiguous()
        ):
            return base
        # Under torch.inference_mode(), _base is None on view tensors; verify
        # exact contiguous stride layout and reconstruct zero-copy view!
        if (
            int(latent.stride(1)) == fused_w
            and int(rope.stride(1)) == fused_w
            and int(latent.stride(0)) == int(latent.shape[1]) * fused_w
            and int(rope.stride(0)) == int(latent.stride(0))
        ):
            return latent.as_strided(fused_shape, (int(latent.stride(0)), fused_w, 1))
    return torch.cat([latent, rope], dim=-1)


def _query_indices(
    kv_lens: torch.Tensor,
    q_len: int,
    window: Optional[int],
    width: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-query index rows for the sparse kernel (both arms).

    The builder is READ-FRAME relative: query s of request b sits at
    position ``kv_lens[b] - q_len + s`` in whatever frame the bridge's
    read serves — the windowed frame for sliding layers (``kv_lens`` =
    windowed widths, the eager ``_sliding_mask`` frame), the ABSOLUTE
    slot frame for indexed layers (``kv_lens`` = absolute ends; the
    indexed read starts at slot 0, so read-frame position == absolute
    position — the eager ``_causal_mask`` frame, ``attention.py``).

    ``window`` selects the index set:
      * int (sliding): rows ``[max(0, pos - window + 1), min(pos,
        width - 1)]``; for ``q_len == 1`` the whole live read ``[0,
        W_b)`` (the bridge's ``W_b <= window`` invariant).
      * None (indexed dense-causal): rows ``[0, pos]`` — ALL live keys
        of the request up to the query's own position (the eager
        ``_causal_mask`` set: per-query causal bound ``pos + 1``, pad
        columns beyond ``kv_lens[b]`` excluded by construction — they
        sit past ``pos``). For ``q_len == 1``, ``count == kv_len_b``
        (the whole live history).

    Rows are left-aligned per query and ``-1`` padded to a
    ``_KERNEL_TOPK_MULTIPLE`` topk width; ``topk_length`` carries each
    query's true count (the dsv41 ``swa_topk_length`` leftmost-bound
    semantics; the interface's -1 skip keeps a shorter row valid inside
    a longer bound, and the bound also saves compute — cost scales with
    count, never with the padded topk width). The topk width is
    ``round_up(width, 64)``: <= 2048 in the gated indexed regime, but
    the indexer-None arm can see large K (indices [T, 1, topk] int32 =
    4 B/row-entry — 1 MB at B=8/K=32k) — still the cheaper lane vs the
    eager per-head expansion; no new cap.

    The -1 TAIL is load-bearing: the wheel's NaN caveat — a VALID index
    in the tail beyond ``topk_length[i]`` pointing at a NaN k row NaNs
    the output — means the tail must be -1, never stale row ids. The
    fresh ``torch.where``/``full_like`` pass guarantees this.

    Every decode query sees at least its own freshly written key, so
    ``count >= 1`` always — no empty-row / +inf-lse edge. The ``hi``
    clamp is defensive only (the read contract guarantees ``W_b <=
    width`` / ``kv_len_b <= K_max``) and mirrors the paged bridge's
    pad-diversion clamp.

    Returns ``(indices [B * q_len, 1, topk] int32, topk_length [B * q_len]
    int32)``; flat row ids are ``b * width + row`` into the flattened
    ``[B * width, 1, kv_dim]`` kv.
    """
    lens = kv_lens.reshape(-1).to(device=device, dtype=torch.long)
    batch = int(lens.shape[0])
    s_range = torch.arange(q_len, device=device)
    q_pos = lens.view(batch, 1) - q_len + s_range.view(1, q_len)  # [B, S]
    hi = q_pos.clamp(min=0, max=width - 1)
    if window is None:
        lo = torch.zeros_like(q_pos)
    else:
        lo = (q_pos - (int(window) - 1)).clamp(min=0)
    count = hi - lo + 1  # [B, S]
    topk = _pad_topk(width)
    j = torch.arange(topk, device=device)
    rows = (
        torch.arange(batch, device=device).view(batch, 1, 1) * width
        + lo.unsqueeze(-1)
        + j.view(1, 1, topk)
    )
    valid = j.view(1, 1, topk) < count.unsqueeze(-1)
    indices = torch.where(valid, rows, torch.full_like(rows, -1)).to(torch.int32)
    return indices.reshape(batch * q_len, 1, topk), count.reshape(-1).to(torch.int32)


def _validate_shapes(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
) -> Tuple[int, int, int, int, int, int, int, int]:
    """Structural wiring check (post-gate): every mismatch raises
    ``HY4_FLASH_MLA_SHAPE`` — a wiring bug, never a fallback. Returns the
    derived dims ``(B, S, H, nope, kv_lora, rope_d, width, v)``."""

    def _shape_error(message: str) -> RuntimeError:
        return RuntimeError(f"HY4_FLASH_MLA_SHAPE: {message}")

    B, S, H, nope = q_nope.shape
    kv_lora = int(latent_full.shape[-1])
    rope_d = int(rope_full.shape[-1])
    width = int(latent_full.shape[1])
    v = int(vc.shape[1])
    if tuple(q_pe.shape) != (B, S, H, rope_d):
        raise _shape_error(f"q_pe {tuple(q_pe.shape)} != {(B, S, H, rope_d)}")
    if tuple(kc.shape) != (H, nope, kv_lora):
        raise _shape_error(f"kc {tuple(kc.shape)} != {(H, nope, kv_lora)}")
    if tuple(vc.shape) != (H, v, kv_lora):
        raise _shape_error(f"vc {tuple(vc.shape)} != {(H, v, kv_lora)}")
    if tuple(gate.shape) != (B, S, H, v):
        raise _shape_error(f"gate {tuple(gate.shape)} != {(B, S, H, v)}")
    if tuple(sink.shape) != (H,):
        raise _shape_error(f"sink {tuple(sink.shape)} != {(H,)}")
    if tuple(rope_full.shape) != (B, width, rope_d):
        raise _shape_error(
            f"rope_full {tuple(rope_full.shape)} != {(B, width, rope_d)}"
        )
    if int(q_len) != S:
        raise _shape_error(f"q_len {q_len} != hidden seq len {S}")
    if kv_lens.numel() != B:
        raise _shape_error(f"kv_lens numel {kv_lens.numel()} != batch {B}")
    if width < 1:
        raise _shape_error("empty window read frame")
    return B, S, H, nope, kv_lora, rope_d, width, v


def _resolve_active_sink(
    sink: torch.Tensor,
    sink_pad: Optional[torch.Tensor],
    use_pre_pad: bool,
    heads: int,
    kernel_heads: int,
) -> torch.Tensor:
    if not use_pre_pad:
        return sink
    if (
        sink_pad is not None
        and sink_pad.device == sink.device
        and sink_pad.dtype == sink.dtype
        and tuple(sink_pad.shape) == (kernel_heads,)
    ):
        return sink_pad
    return _get_sink_pad(sink, heads, kernel_heads)


def _flash_mla_decode(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    window: Optional[int],
    scale: float,
    indices_override=None,
    kv_override=None,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
    tok_is_real: Optional[torch.Tensor] = None,
    indices_neg1_padded: bool = False,
) -> Optional[torch.Tensor]:
    """Shared core of both public entries (the full R1 sequence: gate ->
    shape validation -> absorbed-q bmm -> fused kv view -> indices ->
    kernel -> vc-bmm + sigmoid epilogue). ``window`` is the ONLY
    layer-type-dependent input: an int drives the sliding index set,
    ``None`` the dense-causal one. Everything else (the 576/512 dims,
    the sink, the gate epilogue) is layer-type-agnostic — see the module
    docstring for the semantics pinned to the eager reference."""
    reason = _gate_miss_reason(
        q_nope=q_nope,
        latent_full=latent_full,
        rope_full=rope_full,
        sink=sink,
        window=window,
    )
    if reason is not None:
        return None

    B, S, H, nope, kv_lora, rope_d, width, v = _validate_shapes(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=q_len,
    )

    T = B * S

    # KV: the bridge's read frame, flattened to the kernel's
    # [s_kv, 1, 576] (zero-copy when the bridge returned adjacent slices
    # of one gather — the windowed read for sliding layers, the
    # full-history read for indexed ones).
    if kv_override is not None:
        kv = kv_override
    else:
        kv = _fused_window(latent_full, rope_full).reshape(
            B * width, 1, kv_lora + rope_d
        )

    if indices_override is not None:
        indices, topk_length = indices_override
    else:
        indices, topk_length = _query_indices_memo(
            kv_lens,
            S,
            window,
            width,
            q_nope.device,
            step_index_cache=step_index_cache,
        )

    # Probe native flash_mla wheel vs mocked/patched test seams.
    is_fp8_kv = kv.dtype == torch.uint8
    kernel_heads = ((H + 63) // 64) * 64
    if is_fp8_kv:
        if (
            int(kv.dim()) != 3
            or int(kv.shape[1]) != 1
            or int(kv.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv.shape[0]) <= 0
            or (int(kv.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
            or not (1 <= S <= _FP8_DECODE_MAX_Q_LEN)
            or T > _FP8_DECODE_MAX_Q_TOKENS
        ):
            return None
        native_fp8 = _probe_unpatched_native_fp8_with_kvcache()
        if native_fp8 is None:
            return None
        _native_with_kvcache, _native_get_meta = native_fp8
        flash_mla_sparse_fwd = _legacy_flash_mla_sparse_fwd
        _wrapper_unpatched = True
        _native_sparse = None
        _is_real_native = True
        _use_pre_pad = kernel_heads != H
        q_heads = kernel_heads
    else:
        flash_mla_sparse_fwd = _legacy_flash_mla_sparse_fwd
        _native_with_kvcache = None
        _native_get_meta = None
        _wrapper_unpatched = True
        probed = _probe_native_flash_mla_attrs("flash_mla_sparse_fwd")
        _native_sparse = probed[0] if probed is not None else None
        _is_real_native = _native_sparse is not None
        _use_pre_pad = _wrapper_unpatched and _is_real_native and (kernel_heads != H)
        q_heads = kernel_heads if (_wrapper_unpatched and _is_real_native) else H

    topk_width = int(indices.shape[-1])
    if not _is_real_native or not _HAS_TRITON or torch.is_grad_enabled():
        ns = 1
    elif is_fp8_kv:
        ns = _choose_fp8_split_kv(T, topk_width)
        if ns > 1 and T * ns > _FP8_DECODE_MAX_Q_TOKENS:
            ns = 1
    else:
        ns = _choose_split_kv(T, topk_width)
    chunk = topk_width // ns

    # Absorbed query via cuBLAS bmm(q_nope, kc):
    #   * NS > 1: write [T, H, 512] L2-hot -> 1-launch _q_rope_split_pack
    #     (q_pe M-RoPE + broadcast to [T*NS, q_heads, 576] + head zero-pad +
    #     split_topk_len).
    #   * NS == 1: write straight into [T, q_heads, 576][..., :512] ->
    #     fused_q_rope_into (+ head zero-pad).
    if q_nope.stride(3) == 1 and (B == 1 or q_nope.stride(0) == S * q_nope.stride(1)):
        q_nope_3d = q_nope.view(T, H, nope)
    else:
        q_nope_3d = q_nope.reshape(T, H, nope)

    fused_split_q = None
    if ns > 1:
        q_nope_abs = torch.empty(
            (T, H, kv_lora), dtype=q_nope.dtype, device=q_nope.device
        )
        torch.bmm(q_nope_3d.transpose(0, 1), kc, out=q_nope_abs.transpose(0, 1))
        q_tlen = (
            None
            if (is_fp8_kv and indices_neg1_padded and not _is_sm90(q_nope.device))
            else topk_length
        )
        fused_split_q = _q_rope_split_pack(
            q_nope_abs,
            q_pe,
            q_pe_cos_sin=q_pe_cos_sin,
            q_heads=q_heads,
            ns=ns,
            chunk=chunk,
            topk_length=q_tlen,
        )
    if fused_split_q is not None:
        q_abs, active_topk_len = fused_split_q
    else:
        ns = 1
        chunk = topk_width
        active_topk_len = topk_length
        q_abs = torch.empty(
            (T, q_heads, kv_lora + rope_d), dtype=q_nope.dtype, device=q_nope.device
        )
        q_abs_view = q_abs[:, :H, :] if _use_pre_pad else q_abs
        out_nope = q_abs_view[..., :kv_lora].transpose(0, 1)
        torch.bmm(q_nope_3d.transpose(0, 1), kc, out=out_nope)

        pad_zeroed = not _use_pre_pad
        if q_pe_cos_sin is not None:
            q_cos, q_sin = q_pe_cos_sin
            if _fused_kv_write.fused_q_rope_into(
                q_pe,
                q_cos,
                q_sin,
                q_abs_view[..., kv_lora:],
                zero_pad_tensor=q_abs if _use_pre_pad else None,
            ):
                pad_zeroed = True
            else:
                from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

                q_pe_r, _ = apply_hy4_rope(
                    q_pe, q_pe.new_empty(B, S, 0, rope_d), q_cos, q_sin
                )
                q_abs_view[..., kv_lora:] = q_pe_r.reshape(T, H, rope_d)
        else:
            q_abs_view[..., kv_lora:] = q_pe.reshape(T, H, rope_d)
        if not pad_zeroed:
            _zero_pad_heads(q_abs, H, q_heads)

    active_indices = indices.contiguous().view(T * ns, 1, chunk) if ns > 1 else indices

    # dsv41 production wrapper / direct native FlashMLA (FP8 or BF16 Split-KV).
    try:
        if is_fp8_kv:
            active_sink = _resolve_active_sink(
                sink, sink_pad, _use_pre_pad, H, kernel_heads
            )
            num_pages = int(kv.shape[0]) // _HY_KV_FP8_PAGE_SIZE
            k_cache = kv.view(
                num_pages, _HY_KV_FP8_PAGE_SIZE, 1, _HY_KV_FP8_ENTRY_BYTES
            ).view(torch.float8_e4m3fn)
            fp8_tlen = (
                None
                if (_is_sm90(q_abs.device) or indices_neg1_padded)
                else active_topk_len
            )
            fp8_meta = _fp8_sched_meta(
                _native_get_meta,
                int(q_abs.shape[0]),
                q_heads,
                int(active_indices.shape[-1]),
                q_abs.device,
                fp8_tlen,
                step_index_cache,
            )
            attn_raw_4d, lse_raw = _native_with_kvcache(
                q=q_abs.unsqueeze(1),
                k_cache=k_cache,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=kv_lora,
                tile_scheduler_metadata=fp8_meta,
                num_splits=None,
                softmax_scale=scale,
                causal=False,
                is_fp8_kvcache=True,
                indices=active_indices,
                attn_sink=None if ns > 1 else active_sink,
                topk_length=fp8_tlen,
            )
            attn_latent_raw = attn_raw_4d.squeeze(1)
            lse_raw = lse_raw.squeeze(-1) if lse_raw.dim() == 3 else lse_raw
            _max_logits = None
        elif _wrapper_unpatched and _is_real_native:
            if ns > 1:
                attn_latent_raw, _max_logits, lse_raw = _native_sparse(
                    q_abs,
                    kv,
                    active_indices,
                    scale,
                    d_v=kv_lora,
                    attn_sink=None,
                    topk_length=active_topk_len,
                )
            else:
                active_sink = _resolve_active_sink(
                    sink, sink_pad, _use_pre_pad, H, kernel_heads
                )
                attn_latent_raw, _max_logits, lse_raw = _native_sparse(
                    q_abs,
                    kv,
                    active_indices,
                    scale,
                    d_v=kv_lora,
                    attn_sink=active_sink,
                    topk_length=active_topk_len,
                )
        else:
            attn_latent_raw, _max_logits, lse_raw = flash_mla_sparse_fwd(
                q_abs,
                kv,
                active_indices,
                scale,
                d_v=kv_lora,
                attn_sink=None if ns > 1 else sink,
                topk_length=active_topk_len,
            )
    except RuntimeError as error:
        tl_shape = tuple(active_topk_len.shape) if active_topk_len is not None else None
        raise RuntimeError(
            "HY4_FLASH_MLA_KERNEL: flash_mla failed "
            f"fp8_kv={is_fp8_kv} q={tuple(q_abs.shape)} kv={tuple(kv.shape)} "
            f"indices={tuple(active_indices.shape)} topk_length={tl_shape} "
            f"ns={ns} cause={error}"
        ) from error

    # Epilogue: 1-pass Split-KV LSE+sink combine (when ns > 1 -> contiguous
    # [H, T, 512]) + cuBLAS vc bmm + sigmoid gate (+ UE8M0 FP8 quant).
    if ns > 1:
        attn_ht = _splitkv_lse_sink_combine(
            attn_latent_raw,
            lse_raw,
            sink,
            topk_length,
            T,
            H,
            ns,
            chunk,
        )
        if attn_ht is None:
            raise RuntimeError(
                f"HY4_FLASH_MLA_SPLITKV: combine declined for T={T} H={H} ns={ns}"
            )
    else:
        attn_latent = (
            attn_latent_raw[:, :H, :]
            if int(attn_latent_raw.shape[1]) != H
            else attn_latent_raw
        )
        attn_lat_3d = (
            attn_latent
            if attn_latent.dim() == 3 and tuple(attn_latent.shape) == (T, H, kv_lora)
            else attn_latent.reshape(T, H, kv_lora)
        )
        attn_ht = attn_lat_3d.transpose(0, 1)

    attn_hv = torch.bmm(attn_ht, vc.transpose(1, 2))  # [H, T, v] contiguous
    if tok_is_real is not None:
        real_mask = tok_is_real.reshape(T).to(
            device=attn_hv.device, dtype=attn_hv.dtype
        )
        attn_hv = attn_hv * real_mask.view(1, T, 1)

    if return_fp8_ue8m0:
        fp8_pair = _sigmoid_gate_mul_flash_fp8_ue8m0(
            attn_hv, gate.reshape(B, S, H * v), B, S, allow_large_t=(H >= 16)
        )
        if fp8_pair is not None:
            return fp8_pair

    gated = _sigmoid_gate_mul_flash(attn_hv, gate.reshape(B, S, H * v), B, S)
    if gated is not None:
        return gated
    attn_v = attn_hv.transpose(0, 1).reshape(T, H, v)
    attn_v = attn_v * torch.sigmoid(gate).reshape(T, H, v)
    return attn_v.reshape(B, S, H * v)


def sliding_window_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    window: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
) -> Optional[torch.Tensor]:
    """FlashMLA sliding-window attention for one hy4 sliding layer.

    Args (all values as produced by :class:`Hy4GatedMla.forward` on the
    paged bridge; see the module docstring for the full call template):
      q_nope: ``[B, S, H, 192]`` bf16 — the un-roped nope query slice.
      q_pe: ``[B, S, H, 64]`` bf16 — the ROPED query slice (rope already
        applied by the module; the kernel consumes pre-roped q/KV).
      kc: ``[H, 192, 512]`` bf16 — per-head nope absorption weights (the
        ``W.hy4_kv_kc`` view; ``bmm(q_nope, kc)`` is the absorbed q).
      vc: ``[H, 256, 512]`` bf16 — per-head value expansion (the
        ``W.hy4_kv_vc`` view; the output bmm uses ``vc.transpose(1, 2)``).
      gate: ``[B, S, H, 256]`` bf16 — pre-sigmoid gate logits.
      sink: ``[H]`` fp32 — per-head attention sink.
      latent_full / rope_full: ``[B, W, 512]`` / ``[B, W, 64]`` bf16 — the
        paged bridge's WINDOWED right-padded read frame (rope applied at
        write). ``W`` is the padded width; ``kv_lens[b] = W_b <= W`` is
        the request's true windowed width.
      kv_lens: ``[B]`` int — windowed widths in the read frame (the same
        tensor the eager masks consume: ``ends - read_starts``).
      q_len: S (1 for plain decode; verify block width <= DECODE_MAX_Q_LEN).
      window: ``sliding_window`` (512; includes the query's own position).
      scale: ``(qk_nope + qk_rope) ** -0.5``.

    Returns ``[B, S, H * v]`` bf16 — the gated per-head attention output
    (latent attended, vc-projected, sigmoid-gated), ready for ``o_proj``;
    or ``None`` on gate miss (caller runs its eager body).
    """
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=q_len,
        window=window,
        scale=scale,
        step_index_cache=step_index_cache,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )


def dense_causal_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
) -> Optional[torch.Tensor]:
    """FlashMLA dense-causal attention for one hy4 INDEXED layer (R2).

    Same machinery as :func:`sliding_window_flash_mla` — absorbed q, kv
    view, sink, epilogue, failure discipline — with the dense-causal
    index set: query s of request b (absolute position
    ``kv_lens[b] - q_len + s``) attends to ALL live rows ``[0, pos]`` of
    its request; ``topk = round_up(K_max, 64)``; ``topk_length == pos +
    1`` (the whole live history on plain decode).

    Args: as the sliding entry except:
      latent_full / rope_full: ``[B, K_max, 512]`` / ``[B, K_max, 64]``
        bf16 — the paged bridge's FULL-HISTORY right-padded read (the
        indexed read starts at slot 0, so the read frame IS the absolute
        slot frame). Pad rows are never selected (indices only reach
        ``b * K_max + pos < kv_lens[b]``).
      kv_lens: ``[B]`` int — ABSOLUTE ends in the full-history read
        frame (``write_start + q_len``; the same tensor the eager
        ``_causal_mask`` consumes).
      (no ``window`` — the arm is dense causal by construction.)

    DENSE-REGIME CONTRACT: the entry is CACHE-AGNOSTIC and does NOT
    re-derive the indexer decision — the CALLER
    (:meth:`Hy4GatedMla.forward`) guarantees that this step's reference
    semantics is dense causal: the indexer is absent, or the whole batch
    is in its dense-shortcut regime (``cache.K_max <=
    args.candidate_topk``; see the module docstring's contract
    paragraph). Past that threshold the eager recall mask is NOT all-True
    and this entry would over-attend — the dispatch gate in
    ``attention.py`` owns the decline.

    Returns ``[B, S, H * v]`` bf16 — the gated per-head attention output
    (the 32-head indexed geometry pads through the dsv41 wrapper exactly
    like the sliding tp-split case); or ``None`` on gate miss (caller
    runs its eager body).
    """
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=q_len,
        window=None,
        scale=scale,
        step_index_cache=step_index_cache,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )


# ---------------------------------------------------------------------------
# P6: the per-step index-build memo — 30 sliding layers per decode step
# rebuild IDENTICAL (indices, topk_length) pairs (same kv_lens device
# mirror, same window/width/q_len). Keyed on (kv_lens tensor id + a
# cheap content fingerprint: kv_lens's data_ptr + the tensor's _version
# — the runner REWRITES the mirror in place each step, bumping
# _version). One build per step per (window, width, q_len) class.
# ---------------------------------------------------------------------------

_INDEX_MEMO: Dict = {}
_INDEX_MEMO_MAX = 8


def _query_indices_memo(
    kv_lens: torch.Tensor,
    q_len: int,
    window: Optional[int],
    width: int,
    device: torch.device,
    step_index_cache: Optional[Dict] = None,
):
    # Per-step explicit cache (owned by Hy4Transformer.forward for a single
    # forward pass): safe under BOTH inference_mode() AND CUDA-graph capture
    # because the cache is freshly created per step (captured kernels populate
    # it once on layer 0; layers 1..29 reuse the exact graph-pool tensor).
    if step_index_cache is not None:
        skey = (id(kv_lens), q_len, window, width)
        hit = step_index_cache[skey] if skey in step_index_cache else None
        if hit is not None:
            return hit
        built = _query_indices(kv_lens, q_len, window, width, device)
        step_index_cache.setdefault("_keepalive", []).append(kv_lens)
        step_index_cache[skey] = built
        return built
    # CAPTURE BYPASS: during stream capture a memo hit would bake a
    # PRE-CAPTURE tensor (eager-pool allocation) into the graph — the
    # build kernels never enter the graph and replay uses stale bounds
    # (the capture-replay refresh test's 99.7% corruption). Under capture
    # we build fresh: the build kernels are captured, replay recomputes
    # from the live kv_lens mirror, and the output lands in the graph
    # pool — the same semantics as 30 uncaptured builds, cheaper.
    if torch.cuda.is_current_stream_capturing():
        return _query_indices(kv_lens, q_len, window, width, device)
    # INFERENCE TENSORS carry no version counter (reading _version
    # RAISES RuntimeError, not AttributeError — the engine's
    # inference-mode probe builds caches whose mirrors are inference
    # tensors). Without a version signal the memo cannot detect in-place
    # rewrites: fall back to a fresh build (always safe).
    try:
        version = int(kv_lens._version)
    except RuntimeError:
        return _query_indices(kv_lens, q_len, window, width, device)
    key = (
        id(kv_lens),
        version,
        q_len,
        window,
        width,
    )
    hit = _INDEX_MEMO[key] if key in _INDEX_MEMO else None
    if hit is not None:
        return hit
    built = _query_indices(kv_lens, q_len, window, width, device)
    if len(_INDEX_MEMO) >= _INDEX_MEMO_MAX:
        _INDEX_MEMO.clear()
    _INDEX_MEMO[key] = built
    return built


# ---------------------------------------------------------------------------
# R4: the indexed layer's RECALL-INDEX lane — the [B,1,K] token mask
# compacts to per-request row ids (cumsum stream compaction), feeding
# the flash core with ONLY the recalled rows (kills the full-width eager
# tail: the 268 MB fp32 key materialization, the scores gemv, the
# softmax chain and the probs matmul).
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _hy4_recall_compact_kernel(
        mask_ptr,  # bool [B, K] (uint8 load), True = recalled
        out_ptr,  # int32 [B, TOPK_PAD] flat row ids, -1 tail
        pos_ptr,  # int32 [B, TOPK_PAD] slot positions (0..cnt-1), -1 tail
        len_ptr,  # int32 [B] per-request counts
        q_pos_ptr,  # i64 [B] query positions (kv_lens - 1 at decode)
        K,
        width,
        TOPK_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        q_pos = tl.load(q_pos_ptr + pid)
        cnt = 0
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            ok = offs < K
            m = tl.load(mask_ptr + pid * K + offs, mask=ok, other=0) != 0
            keep = ok & m & (offs <= q_pos)
            ksum = tl.sum(keep.to(tl.int32), axis=0)
            if ksum > 0:
                # stream compaction: the keep positions get consecutive
                # slots at [cnt, cnt+ksum) via an exclusive cumsum.
                # OVERFLOW CLAMP: the production recall set is bounded
                # (topk 511 groups x 4 + own = 2048 = TOPK_PAD by
                # construction); a mask exceeding it is a contract
                # violation — the clamp keeps the write in-bounds (a
                # truncated tail, never OOB corruption).
                pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                dest = cnt + pref
                in_pad = dest < TOPK_PAD
                tl.store(
                    out_ptr + pid * TOPK_PAD + dest,
                    (pid * width + offs).to(tl.int32),
                    mask=keep & in_pad,
                )
                # the SAME destination (with batch offset pid * TOPK_PAD) is
                # the slot position in the flattened [B * TOPK_PAD, 1, 576] kv
                tl.store(
                    pos_ptr + pid * TOPK_PAD + dest,
                    (pid * TOPK_PAD + dest).to(tl.int32),
                    mask=keep & in_pad,
                )
            cnt = tl.minimum(cnt + ksum, TOPK_PAD)
        tl.store(len_ptr + pid, cnt)


def recall_indices_from_mask(
    indexer_mask: torch.Tensor,  # bool [B, S, K] (S==1 lane)
    kv_lens: torch.Tensor,  # i64 [B] device
    width: int,
    topk_pad: int = 2048,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """-> (indices [B, 1, topk_pad] int32, topk_length [B] int32) for the
    flash core, or None on gate miss (the eager tail keeps the mask)."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if indexer_mask.dim() != 3 or int(indexer_mask.shape[1]) != 1:
        return None
    B, _, K = indexer_mask.shape
    if not indexer_mask.is_cuda or indexer_mask.dtype != torch.bool:
        return None
    if not indexer_mask.is_contiguous():
        return None
    topk_pad = _pad_topk(topk_pad)
    flat_mask = indexer_mask.reshape(B, K)
    out = torch.full((B, topk_pad), -1, dtype=torch.int32, device=indexer_mask.device)
    pos = torch.full((B, topk_pad), -1, dtype=torch.int32, device=indexer_mask.device)
    lens = torch.empty((B,), dtype=torch.int32, device=indexer_mask.device)
    q_pos = (kv_lens.reshape(-1).to(indexer_mask.device) - 1).to(torch.int64)
    BLOCK = 1024
    _hy4_recall_compact_kernel[(B,)](
        flat_mask,
        out,
        pos,
        lens,
        q_pos,
        K,
        width,
        TOPK_PAD=topk_pad,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out.view(B, 1, topk_pad), pos.view(B, 1, topk_pad), lens


def indexed_recall_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    kv_lens: torch.Tensor,
    indexer_mask: torch.Tensor,
    width: int,
    scale: float,
) -> Optional[torch.Tensor]:
    """The R4 lane: the indexed layer's attention over ONLY the recalled
    rows (the flash core with the compacted recall indices). None on any
    gate miss — the eager tail runs."""
    built = recall_indices_from_mask(indexer_mask, kv_lens, width)
    if built is None:
        return None
    rows, positions, counts = built
    # R4 v2 (the post-R4 trace's #1 torch item was the FULL-WIDTH kv cat —
    # 75 MB per indexed layer at 64K while the flash reads only the
    # recalled ~2048 rows): gather the recalled rows FIRST, then cat the
    # small selection. The flash indices become the SLOT positions (the
    # compaction emits them); the -1 tail rows gather harmlessly at a
    # clamped id and are never read (the -1 skip).
    flat_lat = latent_full.reshape(-1, latent_full.shape[-1])
    flat_rope = rope_full.reshape(-1, rope_full.shape[-1])
    rows_flat = rows.reshape(-1).clamp(min=0).long()
    lat_sel = flat_lat.index_select(0, rows_flat)
    rope_sel = flat_rope.index_select(0, rows_flat)
    kv = (
        torch.cat([lat_sel, rope_sel.to(lat_sel.dtype)], dim=-1)
        .unsqueeze(1)
        .contiguous()
    )
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=1,
        window=None,
        scale=scale,
        indices_override=(positions, counts),
        kv_override=kv,
    )


def topk_indices_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: Optional[torch.Tensor] = None,
    rope_full: Optional[torch.Tensor] = None,
    kv_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    scale: float,
    topk_length: Optional[torch.Tensor] = None,
    gathered_kv: Optional[torch.Tensor] = None,
    width_limit: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Sparse DSA attention taking ``[B, S, topk]`` int32 indices directly
    for BOTH prefill/verify (``S > 1``) and decode (``S == 1``) via
    ``flash_mla_sparse_fwd`` — zero dense ``[B, S, K]`` bool mask allocation
    or compaction.

    When ``gathered_kv`` (``[B, S * topk, 576]`` bf16 from
    ``PagedHy4Cache.read_indices``) is supplied, attends directly over the
    pre-gathered recalled rows without materializing the full-history KV
    tensor. Otherwise indexes into ``(latent_full, rope_full)``.

    ``topk_indices`` carries per-request local key indices in ``[0, width)``
    with ``-1`` padding for invalid/out-of-causal slots. Returns ``None`` on
    gate miss so the caller falls back to eager attention cleanly.
    """
    if topk_indices.dim() != 3 or not topk_indices.is_cuda:
        return None
    if topk_indices.dtype != torch.int32:
        return None
    B, S, _H, _nope = q_nope.shape
    if int(topk_indices.shape[0]) != B or int(topk_indices.shape[1]) != S:
        return None
    raw_topk = int(topk_indices.shape[2])
    if raw_topk < 1:
        return None

    device = topk_indices.device
    padded_topk = _pad_topk(raw_topk)

    if gathered_kv is not None:
        kv_lora = int(kc.shape[-1])
        rope_d = int(q_pe.shape[-1])
        if (
            gathered_kv.dim() != 3
            or int(gathered_kv.shape[0]) != B
            or int(gathered_kv.shape[1]) != S * raw_topk
            or int(gathered_kv.shape[2]) != kv_lora + rope_d
        ):
            return None
        T = B * S
        lens_bound = kv_lens.reshape(B, 1, 1).to(device=device, dtype=torch.int32)
        valid = (topk_indices >= 0) & (topk_indices < lens_bound)
        if width_limit is not None:
            valid = valid & (topk_indices < int(width_limit))
        t_off = torch.arange(T, device=device, dtype=torch.int32).view(T, 1) * raw_topk
        j_ar = torch.arange(raw_topk, device=device, dtype=torch.int32).view(
            1, raw_topk
        )
        local_pos = t_off + j_ar
        flat_idx = torch.where(
            valid.reshape(T, raw_topk),
            local_pos,
            torch.full_like(local_pos, -1),
        )
        if padded_topk != raw_topk:
            flat_idx = torch.nn.functional.pad(
                flat_idx, (0, padded_topk - raw_topk), value=-1
            )
        indices = flat_idx.reshape(T, 1, padded_topk).contiguous()
        if topk_length is not None:
            topk_length = (
                topk_length.reshape(T).to(device=device, dtype=torch.int32).contiguous()
            )
        kv_override = gathered_kv.reshape(
            T * raw_topk, 1, kv_lora + rope_d
        ).contiguous()
        return _flash_mla_decode(
            q_nope=q_nope,
            q_pe=q_pe,
            kc=kc,
            vc=vc,
            gate=gate,
            sink=sink,
            latent_full=gathered_kv[..., :kv_lora],
            rope_full=gathered_kv[..., kv_lora:],
            kv_lens=kv_lens,
            q_len=S,
            window=None,
            scale=scale,
            indices_override=(indices, topk_length),
            kv_override=kv_override,
        )

    if latent_full is None or rope_full is None:
        return None
    width = int(latent_full.shape[1])
    valid = (topk_indices >= 0) & (topk_indices < width)
    if B == 1:
        flat_idx = torch.where(valid, topk_indices, torch.full_like(topk_indices, -1))
    else:
        b_off = torch.arange(B, device=device, dtype=torch.int32).view(B, 1, 1) * width
        flat_idx = torch.where(
            valid, topk_indices + b_off, torch.full_like(topk_indices, -1)
        )
    if padded_topk != raw_topk:
        flat_idx = torch.nn.functional.pad(
            flat_idx, (0, padded_topk - raw_topk), value=-1
        )
    indices = flat_idx.reshape(B * S, 1, padded_topk).contiguous()
    if topk_length is not None:
        topk_length = (
            topk_length.reshape(B * S).to(device=device, dtype=torch.int32).contiguous()
        )
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=S,
        window=None,
        scale=scale,
        indices_override=(indices, topk_length),
    )


# ---------------------------------------------------------------------------
# Wave C: Direct-paged zero-copy physical-slot index kernels + FlashMLA entries
#
# Eliminates BOTH paged_read (SWA & dense causal) AND paged_read_indices
# (sparse DSA) by passing the paged pool view ``[n_blocks * stride_slots, 1, 576]``
# directly to ``flash_mla_sparse_fwd`` with physical slot indices translated in
# ONE 2us Triton kernel and hoisted in ``step_index_cache`` across all shared
# layers (57/78 on Hy4-FP8) and all sliding layers (30/42 on Hy4-Flash).
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "S",
            "RAW_TOPK",
            "PADDED_TOPK",
            "WIDTH_LIMIT",
            "TABLE_WIDTH",
            "N_BLOCKS",
        ]
    )
    def _hy4_topk_to_phys_slots_kernel(
        topk_ptr,  # int32 [T, RAW_TOPK] logical slots
        lens_ptr,  # i64 [B] absolute kv lengths
        table_ptr,  # int32 [B, WIDTH] block table
        out_idx_ptr,  # int32 [T, PADDED_TOPK] physical pool slot ids, -1 invalid
        out_len_ptr,  # int32 [T] (written when COMPUTE_LEN=True)
        S,
        RAW_TOPK,
        PADDED_TOPK,
        WIDTH_LIMIT,
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        COMPUTE_LEN: tl.constexpr,
        BLOCK_J: tl.constexpr,
        NEG1_TAIL: tl.constexpr = False,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1)
        b = t // S
        s = t % S
        kv_len = tl.load(lens_ptr + b)
        bound = tl.minimum(kv_len, WIDTH_LIMIT)
        if COMPUTE_LEN:
            if NEG1_TAIL or pid_j == 0:
                q_pos = kv_len - S + s
                tlen = tl.minimum(tl.maximum(q_pos + 1, 1), RAW_TOPK).to(tl.int32)
                if pid_j == 0:
                    tl.store(out_len_ptr + t, tlen)
        elif NEG1_TAIL:
            tlen = tl.minimum(tl.maximum(tl.load(out_len_ptr + t), 0), RAW_TOPK).to(
                tl.int32
            )
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_pad = offs_j < PADDED_TOPK
        j_raw = offs_j < RAW_TOPK
        slot = tl.load(topk_ptr + t * RAW_TOPK + offs_j, mask=j_raw, other=-1).to(
            tl.int64
        )
        if NEG1_TAIL:
            slot_ok = j_raw & (offs_j < tlen) & (slot >= 0) & (slot < bound)
        else:
            slot_ok = j_raw & (slot >= 0) & (slot < bound)
        safe_slot = tl.where(slot_ok, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = slot_ok & (page < TABLE_WIDTH)
        bid = tl.load(
            table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
            mask=page_ok,
            other=-1,
        )
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(
            out_idx_ptr + t * PADDED_TOPK + offs_j,
            tl.where(ok, phys, -1),
            mask=j_pad,
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "PADDED_TOPK",
            "WINDOW",
            "TABLE_WIDTH",
            "N_BLOCKS",
        ]
    )
    def _hy4_window_to_phys_slots_kernel(
        ends_ptr,  # i64 [B] absolute request ends
        q_pos_ptr,  # i64 [T] explicit per-query positions (unused when not HAS_Q_POS)
        table_ptr,  # int32 [B, TABLE_WIDTH]
        out_idx_ptr,  # int32 [T, PADDED_TOPK] physical pool slot ids, -1 invalid
        out_len_ptr,  # int32 [T]
        S,
        PADDED_TOPK,
        WINDOW,  # >0 for sliding, 0 for dense causal
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1)
        b = t // S
        s = t % S
        if HAS_Q_POS:
            q_pos = tl.load(q_pos_ptr + t).to(tl.int64)
        else:
            end = tl.load(ends_ptr + b)
            q_pos = end - S + s
        hi = tl.maximum(q_pos, 0)
        if HAS_WINDOW:
            lo = tl.maximum(q_pos - (WINDOW - 1), 0)
        else:
            lo = tl.zeros((), dtype=tl.int64)
        count = tl.minimum(tl.maximum(hi - lo + 1, 1), PADDED_TOPK)
        if pid_j == 0:
            tl.store(out_len_ptr + t, count.to(tl.int32))
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_pad = offs_j < PADDED_TOPK
        valid = j_pad & (offs_j < count)
        slot = lo + offs_j.to(tl.int64)
        safe_slot = tl.where(valid, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = valid & (page < TABLE_WIDTH)
        bid = tl.load(
            table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
            mask=page_ok,
            other=-1,
        )
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(
            out_idx_ptr + t * PADDED_TOPK + offs_j,
            tl.where(ok, phys, -1),
            mask=j_pad,
        )

    @triton.jit(
        do_not_specialize=[
            "PADDED_TOPK",
            "WINDOW",
            "TABLE_WIDTH",
            "N_BLOCKS",
        ]
    )
    def _hy4_ragged_window_to_phys_slots_kernel(
        ends_ptr,  # i64 [B_req] absolute request ends
        tok_req_id_ptr,  # i32 [T] per-token request id
        tok_q_pos_ptr,  # i64 [T] explicit per-token KV position
        tok_is_real_ptr,  # uint8 [T] optional active mask (unused if not HAS_IS_REAL)
        table_ptr,  # int32 [B_req, TABLE_WIDTH]
        out_idx_ptr,  # int32 [T, PADDED_TOPK] physical pool slot ids, -1 invalid
        out_len_ptr,  # int32 [T]
        PADDED_TOPK,
        WINDOW,
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_IS_REAL: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1)
        b = tl.load(tok_req_id_ptr + t).to(tl.int64)
        q_pos = tl.load(tok_q_pos_ptr + t).to(tl.int64)
        end = tl.load(ends_ptr + b).to(tl.int64)
        is_real = True
        if HAS_IS_REAL:
            is_real = tl.load(tok_is_real_ptr + t) != 0
        hi = tl.minimum(tl.maximum(q_pos, 0), tl.maximum(end - 1, 0))
        if HAS_WINDOW:
            lo = tl.maximum(q_pos - (WINDOW - 1), 0)
        else:
            lo = tl.zeros((), dtype=tl.int64)
        count = tl.minimum(tl.maximum(hi - lo + 1, 1), PADDED_TOPK)
        if HAS_IS_REAL:
            count = tl.where(is_real, count, 1)
        if pid_j == 0:
            tl.store(out_len_ptr + t, count.to(tl.int32))
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_pad = offs_j < PADDED_TOPK
        valid = j_pad & (offs_j < count)
        if HAS_IS_REAL:
            valid = valid & is_real
        slot = lo + offs_j.to(tl.int64)
        safe_slot = tl.where(valid, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = valid & (page < TABLE_WIDTH)
        bid = tl.load(
            table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
            mask=page_ok,
            other=-1,
        )
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(
            out_idx_ptr + t * PADDED_TOPK + offs_j,
            tl.where(ok, phys, -1),
            mask=j_pad,
        )


def _translate_topk_to_phys_slots(
    topk_indices: torch.Tensor,  # int32 [B, S, raw_topk]
    kv_lens: torch.Tensor,  # i64 [B]
    table: torch.Tensor,  # int32 [B, width]
    seq: int,
    stride_slots: int,
    n_blocks: int,
    width_limit: int,
    topk_length_in: Optional[torch.Tensor] = None,
    step_index_cache: Optional[Dict] = None,
    is_fp8_kv: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_TRITON or not topk_indices.is_cuda or topk_indices.dtype != torch.int32:
        return None
    B, S, raw_topk = (int(x) for x in topk_indices.shape)
    if raw_topk < 1:
        return None
    padded_topk = (
        choose_sparse_padded_topk(B * S, raw_topk, is_fp8_kv=True)
        if is_fp8_kv
        else _pad_topk(raw_topk)
    )
    topk_cache = (
        step_index_cache.setdefault("_phys_topk", {})
        if step_index_cache is not None
        else None
    )
    if topk_cache is not None:
        ckey = (
            "phys_topk",
            topk_indices.data_ptr(),
            tuple(topk_indices.shape),
            table.data_ptr(),
            tuple(table.shape),
            kv_lens.data_ptr(),
            topk_length_in.data_ptr() if topk_length_in is not None else 0,
            S,
            seq,
            stride_slots,
            n_blocks,
            padded_topk,
            width_limit,
            bool(is_fp8_kv),
        )
        hit = topk_cache[ckey] if ckey in topk_cache else None
        if hit is not None:
            return hit
    T = B * S
    device = topk_indices.device
    tk_c = topk_indices.reshape(T, raw_topk).contiguous()
    lens_c = kv_lens.reshape(B).to(device=device, dtype=torch.long).contiguous()
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    out_idx = torch.empty((T, padded_topk), dtype=torch.int32, device=device)
    compute_len = topk_length_in is None
    if compute_len:
        out_len = torch.empty((T,), dtype=torch.int32, device=device)
    else:
        out_len = (
            topk_length_in.reshape(T).to(device=device, dtype=torch.int32).contiguous()
        )
    BLOCK_J = 256
    _hy4_topk_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](
        tk_c,
        lens_c,
        tbl_c,
        out_idx,
        out_len,
        S,
        raw_topk,
        padded_topk,
        width_limit,
        int(tbl_c.shape[1]),
        n_blocks,
        SEQ=seq,
        STRIDE_SLOTS=stride_slots,
        COMPUTE_LEN=compute_len,
        BLOCK_J=BLOCK_J,
        NEG1_TAIL=bool(is_fp8_kv),
        num_warps=4,
    )
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if topk_cache is not None:
        refs = [topk_indices, table, kv_lens]
        if topk_length_in is not None:
            refs.append(topk_length_in)
        topk_cache.setdefault("_keepalive", []).extend(refs)
        topk_cache[ckey] = res
    return res


def _build_window_phys_slots(
    ends: torch.Tensor,  # i64 [B] absolute request ends
    table: torch.Tensor,  # int32 [B, width]
    q_len: int,
    window: Optional[int],
    max_width: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    step_index_cache: Optional[Dict] = None,
    q_positions: Optional[torch.Tensor] = None,
    is_fp8_kv: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_TRITON or not ends.is_cuda or max_width < 1:
        return None
    B = int(ends.numel())
    T = B * int(q_len)
    if is_fp8_kv:
        padded_topk = choose_sparse_padded_topk(T, max_width, is_fp8_kv=True)
    else:
        padded_topk = _pad_topk(max_width)
        # Align padded_topk to NS * chunk (each chunk a 64-multiple >= 128) right
        # inside the slot builder so arbitrary dense/DFLY widths like 65,566 ride
        # Split-KV zero-copy with zero extra F.pad kernel.
        ns_pad = _choose_split_kv(T, padded_topk, allow_pad=True)
        if ns_pad > 1:
            padded_topk = ns_pad * _pad_topk((max_width + ns_pad - 1) // ns_pad)
    if step_index_cache is not None:
        ckey = (
            "phys_win",
            ends.data_ptr(),
            q_positions.data_ptr() if q_positions is not None else 0,
            table.data_ptr(),
            tuple(table.shape),
            q_len,
            window,
            padded_topk,
            seq,
            stride_slots,
            n_blocks,
            bool(is_fp8_kv),
        )
        hit = step_index_cache[ckey] if ckey in step_index_cache else None
        if hit is not None:
            return hit
    device = ends.device
    ends_c = ends.reshape(B).to(device=device, dtype=torch.long).contiguous()
    has_q_pos = q_positions is not None
    if has_q_pos:
        q_pos_c = (
            q_positions.reshape(T).to(device=device, dtype=torch.long).contiguous()
        )
    else:
        q_pos_c = ends_c
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    out_idx = torch.empty((T, padded_topk), dtype=torch.int32, device=device)
    out_len = torch.empty((T,), dtype=torch.int32, device=device)
    BLOCK_J = 256
    _hy4_window_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](
        ends_c,
        q_pos_c,
        tbl_c,
        out_idx,
        out_len,
        q_len,
        padded_topk,
        int(window) if window is not None else 0,
        int(tbl_c.shape[1]),
        n_blocks,
        SEQ=seq,
        STRIDE_SLOTS=stride_slots,
        HAS_WINDOW=window is not None,
        HAS_Q_POS=has_q_pos,
        BLOCK_J=BLOCK_J,
        num_warps=4,
    )
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if step_index_cache is not None:
        refs = [ends, table]
        if q_positions is not None:
            refs.append(q_positions)
        step_index_cache.setdefault("_keepalive", []).extend(refs)
        step_index_cache[ckey] = res
    return res


def _build_ragged_window_phys_slots(
    ends: torch.Tensor,  # i64 [B_req]
    tok_req_id: torch.Tensor,  # i32 [T]
    tok_q_pos: torch.Tensor,  # i64 [T]
    table: torch.Tensor,  # i32 [B_req, width]
    q_len: int,
    window: Optional[int],
    max_width: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    step_index_cache: Optional[Dict] = None,
    tok_is_real: Optional[torch.Tensor] = None,
    is_fp8_kv: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_TRITON or not ends.is_cuda or not tok_req_id.is_cuda or max_width < 1:
        return None
    T = int(q_len)
    if T <= 0:
        return None
    if is_fp8_kv:
        padded_topk = choose_sparse_padded_topk(T, max_width, is_fp8_kv=True)
    else:
        padded_topk = _pad_topk(max_width)
        ns_pad = _choose_split_kv(T, padded_topk, allow_pad=True)
        if ns_pad > 1:
            padded_topk = ns_pad * _pad_topk((max_width + ns_pad - 1) // ns_pad)
    if step_index_cache is not None:
        ckey = (
            "phys_win_ragged",
            ends.data_ptr(),
            tok_req_id.data_ptr(),
            tok_q_pos.data_ptr(),
            tok_is_real.data_ptr() if tok_is_real is not None else 0,
            table.data_ptr(),
            tuple(table.shape),
            T,
            window,
            padded_topk,
            seq,
            stride_slots,
            n_blocks,
            bool(is_fp8_kv),
        )
        hit = step_index_cache[ckey] if ckey in step_index_cache else None
        if hit is not None:
            return hit
    device = ends.device
    ends_c = ends.reshape(-1).to(device=device, dtype=torch.long).contiguous()
    req_id_c = tok_req_id.reshape(T).to(device=device, dtype=torch.int32).contiguous()
    q_pos_c = tok_q_pos.reshape(T).to(device=device, dtype=torch.long).contiguous()
    has_is_real = tok_is_real is not None
    if has_is_real:
        is_real_c = (
            tok_is_real.reshape(T).to(device=device, dtype=torch.uint8).contiguous()
        )
    else:
        is_real_c = req_id_c
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    out_idx = torch.empty((T, padded_topk), dtype=torch.int32, device=device)
    out_len = torch.empty((T,), dtype=torch.int32, device=device)
    BLOCK_J = 256
    _hy4_ragged_window_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](
        ends_c,
        req_id_c,
        q_pos_c,
        is_real_c,
        tbl_c,
        out_idx,
        out_len,
        padded_topk,
        int(window) if window is not None else 0,
        int(tbl_c.shape[1]),
        n_blocks,
        SEQ=seq,
        STRIDE_SLOTS=stride_slots,
        HAS_WINDOW=window is not None,
        HAS_IS_REAL=has_is_real,
        BLOCK_J=BLOCK_J,
        num_warps=4,
    )
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if step_index_cache is not None:
        refs = [ends, tok_req_id, tok_q_pos, table]
        if tok_is_real is not None:
            refs.append(tok_is_real)
        step_index_cache.setdefault("_keepalive", []).extend(refs)
        step_index_cache[ckey] = res
    return res


def direct_paged_topk_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,  # [n_blocks * stride_slots, 1, 576] zero-copy pool view
    table: torch.Tensor,  # [B, width] int32
    seq: int,
    stride_slots: int,
    n_blocks: int,
    kv_lens: torch.Tensor,
    topk_indices: Optional[torch.Tensor],
    scale: float,
    width_limit: int,
    topk_length: Optional[torch.Tensor] = None,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
    pre_phys_indices: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    tok_is_real: Optional[torch.Tensor] = None,
):
    """Zero-copy direct-paged sparse DSA FlashMLA: reads directly from the
    paged KV pool view with 1-launch physical-slot translation hoisted across
    shared layers via ``step_index_cache`` (or pre-translated directly by
    ``Hy4CompressedIndexer.topk_phys_indices``)."""
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    if (
        kv_3d.dtype not in (torch.bfloat16, torch.uint8)
        or not kv_3d.is_cuda
        or not kv_3d.is_contiguous()
    ):
        return None
    is_nvfp4_kv = is_nvfp4_kv_3d(kv_3d)
    if (
        kv_3d.dtype == torch.uint8
        and not is_nvfp4_kv
        and (
            kv_3d.dim() != 3
            or int(kv_3d.shape[1]) != 1
            or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
        )
    ):
        return None
    B, S = int(q_nope.shape[0]), int(q_nope.shape[1])
    if (
        kv_3d.dtype == torch.uint8
        and not is_nvfp4_kv
        and not can_use_fp8_kvcache_direct_paged(kv_3d, B, S)
    ):
        if topk_indices is None or int(width_limit) < 1:
            return None
        starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
        ends_u = (
            kv_lens.reshape(-1)
            .to(device=kv_3d.device, dtype=torch.long)
            .clamp(min=0, max=int(width_limit))
        )
        kv_bf, bf_tbl = _upconvert_fp8_kv_to_bf16(
            kv_3d,
            starts_u,
            ends_u,
            table,
            int(width_limit),
            seq,
            stride_slots,
            n_blocks,
        )
        return direct_paged_topk_flash_mla(
            q_nope=q_nope,
            q_pe=q_pe,
            kc=kc,
            vc=vc,
            gate=gate,
            sink=sink,
            kv_3d=kv_bf,
            table=bf_tbl,
            seq=int(width_limit),
            stride_slots=int(width_limit),
            n_blocks=B,
            kv_lens=kv_lens,
            topk_indices=topk_indices,
            scale=scale,
            width_limit=width_limit,
            topk_length=topk_length,
            step_index_cache=None,
            q_pe_cos_sin=q_pe_cos_sin,
            return_fp8_ue8m0=return_fp8_ue8m0,
            sink_pad=sink_pad,
            tok_is_real=tok_is_real,
        )
    if (
        is_nvfp4_kv
        and pre_phys_indices is None
        and topk_indices is not None
        and int(topk_indices.shape[2]) >= 1
        and int(width_limit) >= 1
    ):
        padded_topk_nv = _pad_topk(int(topk_indices.shape[2]))
        if (
            int(width_limit) < S * padded_topk_nv
            and int(table.shape[1]) >= 1
            and int(table.shape[0]) >= B
            and int(kv_3d.shape[0]) > 0
            and int(kv_lens.numel()) >= B
        ):
            starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
            ends_u = (
                kv_lens.reshape(-1)[:B]
                .to(device=kv_3d.device, dtype=torch.long)
                .clamp(min=0, max=int(width_limit))
            )
            kv_bf, bf_tbl = _upconvert_nvfp4_kv_to_bf16(
                kv_3d,
                starts_u,
                ends_u,
                table[:B],
                int(width_limit),
                seq,
                stride_slots,
                n_blocks,
            )
            return direct_paged_topk_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_bf,
                table=bf_tbl,
                seq=int(width_limit),
                stride_slots=int(width_limit),
                n_blocks=B,
                kv_lens=kv_lens[:B],
                topk_indices=topk_indices,
                scale=scale,
                width_limit=width_limit,
                topk_length=topk_length,
                step_index_cache=None,
                q_pe_cos_sin=q_pe_cos_sin,
                return_fp8_ue8m0=return_fp8_ue8m0,
                sink_pad=sink_pad,
                tok_is_real=tok_is_real,
            )

    def _chunk_q(padded_topk: int, slice_s_fn, slice_b_fn):
        max_elems = (
            max(1, _DIRECT_PAGED_WINDOW_MAX_ELEMS // 288)
            if is_nvfp4_kv
            else _DIRECT_PAGED_WINDOW_MAX_ELEMS
        )
        if torch.cuda.is_current_stream_capturing():
            if is_nvfp4_kv and B * S * padded_topk > max_elems:
                return _CHUNK_ABORT
            return None
        if B * S * padded_topk <= max_elems:
            return None
        if S > 1:
            chunk_s = max(1, max_elems // (B * padded_topk))
            if chunk_s < S:
                outs = []
                real_2d = tok_is_real.reshape(B, S) if tok_is_real is not None else None
                for s0 in range(0, S, chunk_s):
                    s1 = min(S, s0 + chunk_s)
                    c_cos_sin = (
                        (q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1])
                        if q_pe_cos_sin is not None
                        else None
                    )
                    c_real = (
                        real_2d[:, s0:s1].reshape(-1) if real_2d is not None else None
                    )
                    c_topk, c_len, c_phys = slice_s_fn(s0, s1)
                    part = direct_paged_topk_flash_mla(
                        q_nope=q_nope[:, s0:s1],
                        q_pe=q_pe[:, s0:s1],
                        kc=kc,
                        vc=vc,
                        gate=gate[:, s0:s1],
                        sink=sink,
                        kv_3d=kv_3d,
                        table=table,
                        seq=seq,
                        stride_slots=stride_slots,
                        n_blocks=n_blocks,
                        kv_lens=kv_lens,
                        topk_indices=c_topk,
                        scale=scale,
                        width_limit=width_limit,
                        topk_length=c_len,
                        step_index_cache=None,
                        q_pe_cos_sin=c_cos_sin,
                        return_fp8_ue8m0=False,
                        sink_pad=sink_pad,
                        pre_phys_indices=c_phys,
                        tok_is_real=c_real,
                    )
                    if part is None:
                        return _CHUNK_ABORT
                    outs.append(part)
                return torch.cat(outs, dim=1)
        if B > 1:
            chunk_b = max(1, max_elems // (S * padded_topk))
            if chunk_b < B:
                outs = []
                real_2d = tok_is_real.reshape(B, S) if tok_is_real is not None else None
                lens_flat = kv_lens.reshape(-1)
                for b0 in range(0, B, chunk_b):
                    b1 = min(B, b0 + chunk_b)
                    if q_pe_cos_sin is None:
                        c_cos_sin = None
                    elif int(q_pe_cos_sin[0].shape[0]) == 1:
                        c_cos_sin = q_pe_cos_sin
                    else:
                        c_cos_sin = (q_pe_cos_sin[0][b0:b1], q_pe_cos_sin[1][b0:b1])
                    c_real = real_2d[b0:b1].reshape(-1) if real_2d is not None else None
                    c_topk, c_len, c_phys = slice_b_fn(b0, b1)
                    part = direct_paged_topk_flash_mla(
                        q_nope=q_nope[b0:b1],
                        q_pe=q_pe[b0:b1],
                        kc=kc,
                        vc=vc,
                        gate=gate[b0:b1],
                        sink=sink,
                        kv_3d=kv_3d,
                        table=table[b0:b1],
                        seq=seq,
                        stride_slots=stride_slots,
                        n_blocks=n_blocks,
                        kv_lens=lens_flat[b0:b1],
                        topk_indices=c_topk,
                        scale=scale,
                        width_limit=width_limit,
                        topk_length=c_len,
                        step_index_cache=None,
                        q_pe_cos_sin=c_cos_sin,
                        return_fp8_ue8m0=False,
                        sink_pad=sink_pad,
                        pre_phys_indices=c_phys,
                        tok_is_real=c_real,
                    )
                    if part is None:
                        return _CHUNK_ABORT
                    outs.append(part)
                return torch.cat(outs, dim=0)
        if is_nvfp4_kv:
            return _CHUNK_ABORT
        return None

    _CHUNK_ABORT = object()
    if pre_phys_indices is not None:
        phys_idx_in, phys_len_in = pre_phys_indices
        padded_topk = int(phys_idx_in.shape[-1])
        p_idx_4d = phys_idx_in.view(B, S, 1, padded_topk)
        p_len_2d = phys_len_in.view(B, S)
        chunked = _chunk_q(
            padded_topk,
            lambda s0, s1: (
                None,
                None,
                (
                    p_idx_4d[:, s0:s1].reshape(B * (s1 - s0), 1, padded_topk),
                    p_len_2d[:, s0:s1].reshape(B * (s1 - s0)),
                ),
            ),
            lambda b0, b1: (
                None,
                None,
                (
                    p_idx_4d[b0:b1].reshape((b1 - b0) * S, 1, padded_topk),
                    p_len_2d[b0:b1].reshape((b1 - b0) * S),
                ),
            ),
        )
        if chunked is _CHUNK_ABORT:
            return None
        if chunked is not None:
            return chunked
        built = pre_phys_indices
    else:
        if topk_indices is None:
            return None
        raw_topk = int(topk_indices.shape[2])
        if raw_topk < 1:
            return None
        padded_topk = (
            choose_sparse_padded_topk(B * S, raw_topk, is_fp8_kv=True)
            if (kv_3d.dtype == torch.uint8 and not is_nvfp4_kv)
            else _pad_topk(raw_topk)
        )

        def _slice_topk(s0: int, s1: int):
            if topk_length is not None:
                c_len = topk_length[:, s0:s1]
            else:
                c_q_pos = (
                    kv_lens.reshape(B, 1).to(device=q_nope.device, dtype=torch.long)
                    - S
                    + torch.arange(
                        s0, s1, device=q_nope.device, dtype=torch.long
                    ).unsqueeze(0)
                )
                c_len = (c_q_pos + 1).clamp(min=1, max=raw_topk).to(torch.int32)
            return topk_indices[:, s0:s1], c_len, None

        def _slice_topk_b(b0: int, b1: int):
            c_len = topk_length[b0:b1] if topk_length is not None else None
            return topk_indices[b0:b1], c_len, None

        chunked = _chunk_q(padded_topk, _slice_topk, _slice_topk_b)
        if chunked is _CHUNK_ABORT:
            return None
        if chunked is not None:
            return chunked
        built = _translate_topk_to_phys_slots(
            topk_indices,
            kv_lens,
            table,
            seq,
            stride_slots,
            n_blocks,
            width_limit,
            topk_length_in=topk_length,
            step_index_cache=step_index_cache,
            is_fp8_kv=(kv_3d.dtype == torch.uint8 and not is_nvfp4_kv),
        )
    if built is None:
        return None
    active_kv = kv_3d
    if is_nvfp4_kv:
        phys_idx_b, phys_len_b = built
        p_topk = int(phys_idx_b.shape[-1])
        active_kv = _nvfp4_kv_kernels.gather_nvfp4_phys_slots_to_bf16(
            kv_3d, phys_idx_b.squeeze(1)
        ).view(B * S * p_topk, 1, 576)
        loc_base = torch.arange(
            B * S * p_topk, device=kv_3d.device, dtype=torch.int32
        ).view(B * S, 1, p_topk)
        built = (torch.where(phys_idx_b >= 0, loc_base, -1), phys_len_b)
    # Lightweight shape-satisfying zero-copy dummy views for _validate_shapes
    # (kv_override=active_kv is the actual kernel operand).
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=dummy_lat,
        rope_full=dummy_rope,
        kv_lens=kv_lens[:B],
        q_len=S,
        window=None,
        scale=scale,
        indices_override=built,
        kv_override=active_kv,
        step_index_cache=step_index_cache,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
        sink_pad=sink_pad,
        tok_is_real=tok_is_real,
        indices_neg1_padded=True,
    )


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "S",
            "CHUNK",
            "TABLE_WIDTH",
            "N_BLOCKS",
        ]
    )
    def _hy4_dense_folded_phys_slots_kernel(
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        out_idx_ptr,  # int32 [B * NS * NG, CHUNK] in (b, si, g) L2-coherent order
        out_len_ptr,  # int32 [B * NS * NG]
        S,
        CHUNK,
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        NS: tl.constexpr,
        NG: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """1-launch shared-prefix physical-slot builder for Head128 token-folded
        dense causal decode (DFLY / sp_verify). Emits (b, si, g) row ordering so
        adjacent token groups share KV pages in L2."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_j = tl.program_id(2).to(tl.int64)
        end = tl.load(ends_ptr + pid_b).to(tl.int64)
        prefix_len = tl.maximum(end - S, 0)
        s_start = pid_s * CHUNK
        s_len = tl.minimum(tl.maximum(prefix_len - s_start, 0), CHUNK)
        if pid_j == 0:
            eff_len = tl.maximum(s_len, 1).to(tl.int32)
            for g in tl.static_range(NG):
                row = (pid_b * NS + pid_s) * NG + g
                tl.store(out_len_ptr + row, eff_len)
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_ok = offs_j < CHUNK
        valid = j_ok & (offs_j < s_len)
        slot = s_start + offs_j.to(tl.int64)
        safe_slot = tl.where(valid, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = valid & (page < TABLE_WIDTH)
        bid = tl.load(
            table_ptr + pid_b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
            mask=page_ok,
            other=-1,
        )
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = tl.where(
            ok, (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32), -1
        )
        for g in tl.static_range(NG):
            row = (pid_b * NS + pid_s) * NG + g
            tl.store(out_idx_ptr + row * CHUNK + offs_j, phys, mask=j_ok)

    @triton.jit(
        do_not_specialize=[
            "S",
            "NG",
            "PADDED_CORE",
            "WINDOW",
            "TABLE_WIDTH",
            "N_BLOCKS",
        ]
    )
    def _hy4_swa_folded_phys_slots_kernel(
        ends_ptr,  # int64 [B] (unused; kept for signature alignment)
        q_pos_ptr,  # int64 [B * S] (unused if not HAS_Q_POS)
        tok_req_id_ptr,  # int32 [B * S] (unused if not HAS_REQ_ID)
        table_ptr,  # int32 [B_req, TABLE_WIDTH]
        out_idx_ptr,  # int32 [B * NG, PADDED_CORE]
        out_len_ptr,  # int32 [B * NG]
        S,
        NG,
        PADDED_CORE,
        WINDOW,
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        G: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
        HAS_REQ_ID: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """1-launch shared-core physical-slot builder for Head128 token-folded
        SWA prefill (grid.x = B * NG, 1M-safe). Emits exact common core
        [max(0, p0 + g_eff - WINDOW), p0 - 1] per G consecutive tokens."""
        bg = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1).to(tl.int64)
        b = bg // NG
        g = bg - b * NG
        s0 = g * G
        g_eff = tl.minimum(G, S - s0)
        if HAS_REQ_ID:
            req_b = tl.load(tok_req_id_ptr + b * S + s0).to(tl.int64)
        else:
            req_b = b
        if HAS_Q_POS:
            p0 = tl.load(q_pos_ptr + b * S + s0).to(tl.int64)
        else:
            p0 = tl.load(ends_ptr + req_b).to(tl.int64) - S + s0
        lo_core = tl.maximum(p0 + g_eff - WINDOW, 0)
        hi_core = p0 - 1
        core_len = tl.minimum(tl.maximum(hi_core - lo_core + 1, 0), PADDED_CORE)
        if pid_j == 0:
            tl.store(out_len_ptr + bg, tl.maximum(core_len, 1).to(tl.int32))
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_ok = offs_j < PADDED_CORE
        valid = j_ok & (offs_j < core_len)
        slot = lo_core + offs_j.to(tl.int64)
        safe_slot = tl.where(valid, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = valid & (page >= 0) & (page < TABLE_WIDTH)
        bid = tl.load(
            table_ptr + req_b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
            mask=page_ok,
            other=-1,
        )
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = tl.where(
            ok, (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32), -1
        )
        tl.store(out_idx_ptr + bg * PADDED_CORE + offs_j, phys, mask=j_ok)

    @triton.jit(
        do_not_specialize=[
            "S",
            "NG",
            "qn_sT",
            "qn_sH",
            "qp_sB",
            "qp_sS",
            "qp_sH",
            "c_s0",
            "c_s1",
        ]
    )
    def _hy4_q_rope_fold_split_pack_kernel(
        qn_ptr,  # bf16 [B * S, H, 512]
        qp_ptr,  # bf16 [B, S, H, 64]
        cos_ptr,  # fp32 [1|B, S, 64] (unused if not APPLY_ROPE)
        sin_ptr,  # fp32 [1|B, S, 64]
        qout_ptr,  # bf16 [B * NS * NG, 128, 576] in (b, si, g) order
        S,
        NG,
        qn_sT,
        qn_sH,
        qp_sB,
        qp_sS,
        qp_sH,
        c_s0,
        c_s1,
        H: tl.constexpr,
        G: tl.constexpr,
        NS: tl.constexpr,
        APPLY_ROPE: tl.constexpr,
        BH: tl.constexpr = 4,
    ):
        """1-launch fused Q-RoPE + G-token Head128 packing + Split-KV broadcast
        (grid.x = B * NG, grid.y = 128 // BH; 1M-safe). Works for both NS >= 1
        dense causal decode and NS == 1 SWA prefill."""
        bg = tl.program_id(0).to(tl.int64)
        gb = tl.program_id(1).to(tl.int64)
        b = bg // NG
        g = bg - b * NG
        offs_gh = gb * BH + tl.arange(0, BH)
        r = offs_gh // H
        h = offs_gh - r * H
        s = g * G + r
        s_ok = s < S
        offs_d = tl.arange(0, 512)
        offs_r = tl.arange(0, 64)
        if tl.sum(s_ok.to(tl.int32), axis=0) > 0:
            t = b * S + s
            qn = tl.load(
                qn_ptr + t[:, None] * qn_sT + h[:, None] * qn_sH + offs_d[None, :],
                mask=s_ok[:, None],
                other=0.0,
            )
            qp = tl.load(
                qp_ptr
                + b * qp_sB
                + s[:, None] * qp_sS
                + h[:, None] * qp_sH
                + offs_r[None, :],
                mask=s_ok[:, None],
                other=0.0,
            )
            if APPLY_ROPE:
                qe, qo = tl.split(tl.reshape(qp.to(tl.float32), (BH, 32, 2)))
                offs_r2 = tl.arange(0, 32)
                c_off = b * c_s0 + s[:, None] * c_s1 + offs_r2[None, :]
                cq = (
                    tl.load(cos_ptr + c_off, mask=s_ok[:, None], other=0.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                sq = (
                    tl.load(sin_ptr + c_off, mask=s_ok[:, None], other=0.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                oe = qe * cq - qo * sq
                oo = qo * cq + qe * sq
                qp_out = tl.reshape(tl.join(oe, oo), (BH, 64)).to(tl.bfloat16)
            else:
                qp_out = qp
        else:
            qn = tl.zeros((BH, 512), dtype=tl.bfloat16)
            qp_out = tl.zeros((BH, 64), dtype=tl.bfloat16)
        for si in range(NS):
            row = (b * NS + si) * NG + g
            dst = row * (128 * 576) + offs_gh[:, None] * 576
            tl.store(qout_ptr + dst + offs_d[None, :], qn)
            tl.store(qout_ptr + dst + 512 + offs_r[None, :], qp_out)

    @triton.jit(
        do_not_specialize=[
            "T",
            "S",
            "CHUNK",
            "TABLE_WIDTH",
            "N_BLOCKS",
            "scale",
        ]
    )
    def _hy4_dense_folded_combine_kernel(
        out_ptr,  # bf16 [B * NS * NG, 128, 512]
        lse_ptr,  # fp32 [B * NS * NG, 128]
        qfold_ptr,  # bf16 [B * NS * NG, 128, 576] (row0 carries exact roped q_abs)
        kv_ptr,  # bf16 [n_blocks * stride_slots, 576] (or fp8 view [..., 328])
        kv_u8_ptr,  # uint8 [n_blocks * stride_slots, 656] (for IS_FP8_KV)
        kv_f32_ptr,  # fp32 [n_blocks * stride_slots, 164] (for IS_FP8_KV scales)
        table_ptr,  # int32 [B, TABLE_WIDTH]
        ends_ptr,  # int64 [B]
        prefix_len_ptr,  # int32/int64 [B] (when HAS_PREFIX_LEN_PTR)
        sink_ptr,  # fp32 [H]
        out_ht_ptr,  # bf16 [H, T, 512] contiguous head-major for cuBLAS vc bmm
        T,
        S,
        CHUNK,
        TABLE_WIDTH,
        N_BLOCKS,
        scale,
        H: tl.constexpr,
        G: tl.constexpr,
        NG: tl.constexpr,
        NS: tl.constexpr,
        NS_PAD: tl.constexpr,
        MAX_TAIL: tl.constexpr,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        IS_FP8_KV: tl.constexpr = False,
        KV_BF16_STRIDE: tl.constexpr = 576,
        KV_U8_STRIDE: tl.constexpr = 656,
        KV_F32_STRIDE: tl.constexpr = 164,
        HAS_PREFIX_LEN_PTR: tl.constexpr = False,
        BH: tl.constexpr = 16,
    ):
        """1-launch Split-KV LSE + exact S-token causal tail + attn_sink combine
        (BH-head tiled, sharing tail KV loads across BH heads and specializing
        NS == 1) writing contiguous [H, T, 512] directly for cuBLAS bmm(out_ht, vc^T).
        """
        t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        b = t // S
        s = t - b * S
        g = s // G
        r = s - g * G
        offs_h = hb * BH + tl.arange(0, BH)
        gh = r * H + offs_h

        end = tl.load(ends_ptr + b).to(tl.int64)
        prefix_len = tl.maximum(end - S, 0)
        sp_prefix = (
            tl.load(prefix_len_ptr + b).to(tl.int64)
            if HAS_PREFIX_LEN_PTR
            else prefix_len
        )
        sink_h = tl.load(sink_ptr + offs_h).to(tl.float32)

        offs_d = tl.arange(0, 512)
        offs_r = tl.arange(0, 64)
        row0 = (b * NS) * NG + g
        q_base = row0 * (128 * 576) + gh[:, None] * 576
        q512 = tl.load(qfold_ptr + q_base + offs_d[None, :])
        q64 = tl.load(qfold_ptr + q_base + 512 + offs_r[None, :])

        q_pos = end - S + s
        m_tail = tl.full((BH,), float("-inf"), dtype=tl.float32)
        l_tail = tl.zeros((BH,), dtype=tl.float32)
        o_tail = tl.zeros((BH, 512), dtype=tl.float32)
        tail_lim = tl.minimum(s + 1, MAX_TAIL)
        for j in range(tail_lim):
            pos = prefix_len + j
            if (pos <= q_pos) & (pos >= 0) & (pos < end):
                page = (pos // SEQ).to(tl.int32)
                in_page = pos - (pos // SEQ) * SEQ
                if page < TABLE_WIDTH:
                    bid = tl.load(table_ptr + b * TABLE_WIDTH + page)
                    if (bid >= 0) & (bid < N_BLOCKS):
                        phys = bid.to(tl.int64) * STRIDE_SLOTS + in_page
                        if IS_FP8_KV:
                            offs_sc = offs_d // 128
                            k512_q = (
                                tl.load(kv_u8_ptr + phys * KV_U8_STRIDE + offs_d)
                                .to(tl.float8e4nv, bitcast=True)
                                .to(tl.float32)
                            )
                            k512_sc = tl.load(
                                kv_f32_ptr + phys * KV_F32_STRIDE + 128 + offs_sc
                            ).to(tl.float32)
                            k512 = k512_q * k512_sc
                            k64 = tl.load(
                                kv_ptr + phys * KV_BF16_STRIDE + 264 + offs_r
                            ).to(tl.float32)
                        else:
                            k512 = tl.load(kv_ptr + phys * KV_BF16_STRIDE + offs_d).to(
                                tl.float32
                            )
                            k64 = tl.load(
                                kv_ptr + phys * KV_BF16_STRIDE + 512 + offs_r
                            ).to(tl.float32)
                        sc = (
                            tl.sum(q512.to(tl.float32) * k512[None, :], axis=1)
                            + tl.sum(q64.to(tl.float32) * k64[None, :], axis=1)
                        ) * scale
                        m_new = tl.maximum(m_tail, sc)
                        alpha = tl.where(m_tail > -1e30, tl.exp(m_tail - m_new), 0.0)
                        p = tl.exp(sc - m_new)
                        o_tail = o_tail * alpha[:, None] + p[:, None] * k512[None, :]
                        l_tail = l_tail * alpha + p
                        m_tail = m_new

        if NS == 1:
            lse0 = tl.load(lse_ptr + row0 * 128 + gh).to(tl.float32)
            valid_sp = (sp_prefix > 0) & (lse0 == lse0) & (lse0 > -1e30) & (lse0 < 1e30)
            lse_safe = tl.where(valid_sp, lse0, float("-inf"))
            m = tl.maximum(tl.maximum(lse_safe, m_tail), sink_h)
            m_ok = (m > -1e30) & (m < 1e30)
            m_safe = tl.where(m_ok, m, 0.0)
            ex_sp = tl.where(valid_sp & m_ok, tl.exp(lse_safe - m_safe), 0.0)
            ex_tail = tl.where((l_tail > 0.0) & m_ok, tl.exp(m_tail - m_safe), 0.0)
            ex_sink = tl.where(m_ok, tl.exp(sink_h - m_safe), 0.0)
            denom = ex_sp + ex_tail * l_tail + ex_sink
            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            w_sp = ex_sp * inv_denom
            acc = (ex_tail * inv_denom)[:, None] * o_tail
            w_pos = w_sp > 0.0
            if tl.sum(w_pos.to(tl.int32), axis=0) > 0:
                o0 = tl.load(
                    out_ptr + (row0 * 128 + gh[:, None]) * 512 + offs_d[None, :],
                    mask=w_pos[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc += w_sp[:, None] * o0
            tl.store(
                out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :],
                acc.to(tl.bfloat16),
            )
        else:
            offs_s = tl.arange(0, NS_PAD)
            s_in = offs_s < NS
            rows = (b * NS + offs_s.to(tl.int64)) * NG + g
            lse = tl.load(
                lse_ptr + rows[None, :] * 128 + gh[:, None],
                mask=s_in[None, :],
                other=float("-inf"),
            ).to(tl.float32)
            s_ok = s_in & ((offs_s.to(tl.int64) * CHUNK) < sp_prefix)
            valid_sp = s_ok[None, :] & (lse == lse) & (lse > -1e30) & (lse < 1e30)
            lse_safe = tl.where(valid_sp, lse, float("-inf"))
            m_sp = tl.max(lse_safe, axis=1)
            m = tl.maximum(tl.maximum(m_sp, m_tail), sink_h)
            m_ok = (m > -1e30) & (m < 1e30)
            m_safe = tl.where(m_ok, m, 0.0)
            ex_sp = tl.where(
                valid_sp & m_ok[:, None], tl.exp(lse_safe - m_safe[:, None]), 0.0
            )
            ex_tail = tl.where((l_tail > 0.0) & m_ok, tl.exp(m_tail - m_safe), 0.0)
            ex_sink = tl.where(m_ok, tl.exp(sink_h - m_safe), 0.0)
            denom = tl.sum(ex_sp, axis=1) + ex_tail * l_tail + ex_sink
            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            w_sp = ex_sp * inv_denom[:, None]
            acc = (ex_tail * inv_denom)[:, None] * o_tail
            for si in range(NS):
                w_si = tl.sum(tl.where(offs_s[None, :] == si, w_sp, 0.0), axis=1)
                w_pos = w_si > 0.0
                if tl.sum(w_pos.to(tl.int32), axis=0) > 0:
                    row_si = (b * NS + si) * NG + g
                    o_si = tl.load(
                        out_ptr + (row_si * 128 + gh[:, None]) * 512 + offs_d[None, :],
                        mask=w_pos[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    acc += w_si[:, None] * o_si
            tl.store(
                out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :],
                acc.to(tl.bfloat16),
            )

    @triton.jit(
        do_not_specialize=[
            "T",
            "S",
            "NG",
            "WINDOW",
            "TABLE_WIDTH",
            "N_BLOCKS",
            "scale",
        ]
    )
    def _hy4_swa_folded_inplace_combine_g4_kernel(
        o_ptr,  # bf16 [T, 32, 512] IN-PLACE (zero-copy view of [B*NG, 128, 512])
        lse_ptr,  # fp32 [T, 32] (zero-copy view of [B*NG, 128])
        q_ptr,  # bf16 [T, 32, 576] (zero-copy view of [B*NG, 128, 576])
        kv_ptr,  # bf16 [n_blocks * stride_slots, 576]
        table_ptr,  # int32 [B_req, TABLE_WIDTH]
        ends_ptr,  # int64 [B_req]
        q_pos_ptr,  # int64 [T] (unused if not HAS_Q_POS)
        tok_req_id_ptr,  # int32 [T] (unused if not HAS_REQ_ID)
        sink_ptr,  # fp32 [32]
        T,
        S,
        NG,
        WINDOW,
        TABLE_WIDTH,
        N_BLOCKS,
        scale,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
        HAS_REQ_ID: tl.constexpr,
    ):
        """1-CTA-per-token in-place SWA Head128 (H=32, G=4) combine kernel.

        Grid = (T,) (1M-safe). Loads the 4 edge KV rows ONCE per token across all
        32 heads (32x less KV bandwidth), reads q ONCE in [32, 128] tiles, and
        merges (core, 4 edge tokens, sink) into o_ptr IN-PLACE (zero 536MB copy).
        """
        t = tl.program_id(0).to(tl.int64)
        b = t // S
        s = t - b * S
        g = s // 4
        r = s - g * 4
        s0 = g * 4

        if HAS_REQ_ID:
            req_b = tl.load(tok_req_id_ptr + t).to(tl.int64)
        else:
            req_b = b
        end = tl.load(ends_ptr + req_b).to(tl.int64)
        if HAS_Q_POS:
            p0 = tl.load(q_pos_ptr + b * S + s0).to(tl.int64)
        else:
            p0 = end - S + s0
        pr = p0 + r
        lo_core = tl.maximum(p0 + 4 - WINDOW, 0)
        core_len = tl.maximum(p0 - lo_core, 0)

        # Exact 4 disjoint edge positions for token r in [0..3]:
        #   j <= r: right edge [p0 .. p0 + r]
        #   j >  r: left  edge [pr - W + 1 .. lo_core - 1]
        pos0 = p0
        ok0 = (pos0 >= 0) & (pos0 < end)

        is_r1 = 1 <= r
        pos1 = tl.where(is_r1, p0 + 1, pr - WINDOW + 1 + (1 - r - 1))
        ok1 = tl.where(
            is_r1,
            (pos1 >= 0) & (pos1 < end),
            (pos1 >= 0) & (pos1 < lo_core) & (pos1 < end),
        )

        is_r2 = 2 <= r
        pos2 = tl.where(is_r2, p0 + 2, pr - WINDOW + 1 + (2 - r - 1))
        ok2 = tl.where(
            is_r2,
            (pos2 >= 0) & (pos2 < end),
            (pos2 >= 0) & (pos2 < lo_core) & (pos2 < end),
        )

        is_r3 = 3 <= r
        pos3 = tl.where(is_r3, p0 + 3, pr - WINDOW + 1 + (3 - r - 1))
        ok3 = tl.where(
            is_r3,
            (pos3 >= 0) & (pos3 < end),
            (pos3 >= 0) & (pos3 < lo_core) & (pos3 < end),
        )

        tbl_b = table_ptr + req_b * TABLE_WIDTH
        pg0 = (tl.where(ok0, pos0, 0) // SEQ).to(tl.int32)
        bid0 = tl.load(
            tbl_b + tl.minimum(pg0, TABLE_WIDTH - 1),
            mask=ok0 & (pg0 < TABLE_WIDTH),
            other=-1,
        )
        ok0 = ok0 & (pg0 < TABLE_WIDTH) & (bid0 >= 0) & (bid0 < N_BLOCKS)
        phys0 = tl.where(
            ok0, bid0.to(tl.int64) * STRIDE_SLOTS + (pos0 - (pos0 // SEQ) * SEQ), 0
        )

        pg1 = (tl.where(ok1, pos1, 0) // SEQ).to(tl.int32)
        bid1 = tl.load(
            tbl_b + tl.minimum(pg1, TABLE_WIDTH - 1),
            mask=ok1 & (pg1 < TABLE_WIDTH),
            other=-1,
        )
        ok1 = ok1 & (pg1 < TABLE_WIDTH) & (bid1 >= 0) & (bid1 < N_BLOCKS)
        phys1 = tl.where(
            ok1, bid1.to(tl.int64) * STRIDE_SLOTS + (pos1 - (pos1 // SEQ) * SEQ), 0
        )

        pg2 = (tl.where(ok2, pos2, 0) // SEQ).to(tl.int32)
        bid2 = tl.load(
            tbl_b + tl.minimum(pg2, TABLE_WIDTH - 1),
            mask=ok2 & (pg2 < TABLE_WIDTH),
            other=-1,
        )
        ok2 = ok2 & (pg2 < TABLE_WIDTH) & (bid2 >= 0) & (bid2 < N_BLOCKS)
        phys2 = tl.where(
            ok2, bid2.to(tl.int64) * STRIDE_SLOTS + (pos2 - (pos2 // SEQ) * SEQ), 0
        )

        pg3 = (tl.where(ok3, pos3, 0) // SEQ).to(tl.int32)
        bid3 = tl.load(
            tbl_b + tl.minimum(pg3, TABLE_WIDTH - 1),
            mask=ok3 & (pg3 < TABLE_WIDTH),
            other=-1,
        )
        ok3 = ok3 & (pg3 < TABLE_WIDTH) & (bid3 >= 0) & (bid3 < N_BLOCKS)
        phys3 = tl.where(
            ok3, bid3.to(tl.int64) * STRIDE_SLOTS + (pos3 - (pos3 // SEQ) * SEQ), 0
        )

        offs_h = tl.arange(0, 32)
        offs_128 = tl.arange(0, 128)
        offs_64 = tl.arange(0, 64)
        q_row = q_ptr + t * (32 * 576) + offs_h[:, None] * 576

        sc0 = tl.zeros((32,), dtype=tl.float32)
        sc1 = tl.zeros((32,), dtype=tl.float32)
        sc2 = tl.zeros((32,), dtype=tl.float32)
        sc3 = tl.zeros((32,), dtype=tl.float32)

        for d0 in tl.static_range(0, 512, 128):
            qt = tl.load(q_row + d0 + offs_128[None, :]).to(tl.float32)
            k0 = tl.load(kv_ptr + phys0 * 576 + d0 + offs_128, mask=ok0, other=0.0).to(
                tl.float32
            )
            k1 = tl.load(kv_ptr + phys1 * 576 + d0 + offs_128, mask=ok1, other=0.0).to(
                tl.float32
            )
            k2 = tl.load(kv_ptr + phys2 * 576 + d0 + offs_128, mask=ok2, other=0.0).to(
                tl.float32
            )
            k3 = tl.load(kv_ptr + phys3 * 576 + d0 + offs_128, mask=ok3, other=0.0).to(
                tl.float32
            )
            sc0 += tl.sum(qt * k0[None, :], axis=1)
            sc1 += tl.sum(qt * k1[None, :], axis=1)
            sc2 += tl.sum(qt * k2[None, :], axis=1)
            sc3 += tl.sum(qt * k3[None, :], axis=1)

        qt64 = tl.load(q_row + 512 + offs_64[None, :]).to(tl.float32)
        k0r = tl.load(kv_ptr + phys0 * 576 + 512 + offs_64, mask=ok0, other=0.0).to(
            tl.float32
        )
        k1r = tl.load(kv_ptr + phys1 * 576 + 512 + offs_64, mask=ok1, other=0.0).to(
            tl.float32
        )
        k2r = tl.load(kv_ptr + phys2 * 576 + 512 + offs_64, mask=ok2, other=0.0).to(
            tl.float32
        )
        k3r = tl.load(kv_ptr + phys3 * 576 + 512 + offs_64, mask=ok3, other=0.0).to(
            tl.float32
        )
        sc0 = tl.where(
            ok0, (sc0 + tl.sum(qt64 * k0r[None, :], axis=1)) * scale, float("-inf")
        )
        sc1 = tl.where(
            ok1, (sc1 + tl.sum(qt64 * k1r[None, :], axis=1)) * scale, float("-inf")
        )
        sc2 = tl.where(
            ok2, (sc2 + tl.sum(qt64 * k2r[None, :], axis=1)) * scale, float("-inf")
        )
        sc3 = tl.where(
            ok3, (sc3 + tl.sum(qt64 * k3r[None, :], axis=1)) * scale, float("-inf")
        )

        sink_h = tl.load(sink_ptr + offs_h).to(tl.float32)
        lse_core = tl.load(lse_ptr + t * 32 + offs_h).to(tl.float32)
        valid_core = (
            (core_len > 0)
            & (lse_core == lse_core)
            & (lse_core > -1e30)
            & (lse_core < 1e30)
        )
        lse_safe = tl.where(valid_core, lse_core, float("-inf"))

        m = tl.maximum(
            tl.maximum(tl.maximum(lse_safe, sink_h), tl.maximum(sc0, sc1)),
            tl.maximum(sc2, sc3),
        )
        m_ok = (m > -1e30) & (m < 1e30)
        m_safe = tl.where(m_ok, m, 0.0)
        ex_c = tl.where(valid_core & m_ok, tl.exp(lse_safe - m_safe), 0.0)
        ex0 = tl.where(ok0 & m_ok, tl.exp(sc0 - m_safe), 0.0)
        ex1 = tl.where(ok1 & m_ok, tl.exp(sc1 - m_safe), 0.0)
        ex2 = tl.where(ok2 & m_ok, tl.exp(sc2 - m_safe), 0.0)
        ex3 = tl.where(ok3 & m_ok, tl.exp(sc3 - m_safe), 0.0)
        ex_s = tl.where(m_ok, tl.exp(sink_h - m_safe), 0.0)
        denom = ex_c + ex0 + ex1 + ex2 + ex3 + ex_s
        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        wc = ex_c * inv_d
        w0 = ex0 * inv_d
        w1 = ex1 * inv_d
        w2 = ex2 * inv_d
        w3 = ex3 * inv_d

        o_row = o_ptr + t * (32 * 512) + offs_h[:, None] * 512
        for d0 in tl.static_range(0, 512, 128):
            if core_len > 0:
                ot = (
                    tl.load(o_row + d0 + offs_128[None, :]).to(tl.float32) * wc[:, None]
                )
            else:
                ot = tl.zeros((32, 128), dtype=tl.float32)
            k0 = tl.load(kv_ptr + phys0 * 576 + d0 + offs_128, mask=ok0, other=0.0).to(
                tl.float32
            )
            k1 = tl.load(kv_ptr + phys1 * 576 + d0 + offs_128, mask=ok1, other=0.0).to(
                tl.float32
            )
            k2 = tl.load(kv_ptr + phys2 * 576 + d0 + offs_128, mask=ok2, other=0.0).to(
                tl.float32
            )
            k3 = tl.load(kv_ptr + phys3 * 576 + d0 + offs_128, mask=ok3, other=0.0).to(
                tl.float32
            )
            ot += (
                w0[:, None] * k0[None, :]
                + w1[:, None] * k1[None, :]
                + w2[:, None] * k2[None, :]
                + w3[:, None] * k3[None, :]
            )
            tl.store(o_row + d0 + offs_128[None, :], ot.to(tl.bfloat16))


def _fold_q_cos_sin_params(
    q_pe_cos_sin,
    B: int,
    S: int,
    fallback: torch.Tensor,
):
    if q_pe_cos_sin is None:
        return False, fallback, fallback, 0, 0
    cos, sin = q_pe_cos_sin
    if (
        not cos.is_cuda
        or not sin.is_cuda
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or cos.dim() != 3
        or cos.shape[0] not in (1, B)
        or tuple(cos.shape[1:]) != (S, 64)
        or tuple(sin.shape) != tuple(cos.shape)
        or cos.stride() != sin.stride()
        or cos.stride(2) != 1
    ):
        return None
    c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
    c_s1 = int(cos.stride(1))
    return True, cos, sin, c_s0, c_s1


def _folded_epilogue(
    out_ht: torch.Tensor,  # bf16 [H, T, 512] contiguous
    vc: torch.Tensor,  # bf16 [H, v, 512]
    gate: torch.Tensor,  # bf16 [B, S, H, v]
    B: int,
    S: int,
    H: int,
    v: int,
    return_fp8_ue8m0: bool,
):
    T = B * S
    attn_hv = torch.bmm(out_ht, vc.transpose(1, 2))
    if return_fp8_ue8m0:
        fp8_pair = _sigmoid_gate_mul_flash_fp8_ue8m0(
            attn_hv, gate.reshape(B, S, H * v), B, S, allow_large_t=(H >= 16)
        )
        if fp8_pair is not None:
            return fp8_pair
    gated = _sigmoid_gate_mul_flash(attn_hv, gate.reshape(B, S, H * v), B, S)
    if gated is not None:
        return gated
    attn_v = attn_hv.transpose(0, 1).reshape(T, H, v)
    attn_v = attn_v * torch.sigmoid(gate).reshape(T, H, v)
    return attn_v.reshape(B, S, H * v)


def _run_dense_folded_core(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    tbl_c: torch.Tensor,
    ends_c: torch.Tensor,
    prefix_len_ptr: torch.Tensor,
    has_prefix_len_ptr: bool,
    idx: torch.Tensor,
    slen: torch.Tensor,
    scale: float,
    B: int,
    S: int,
    H: int,
    nope: int,
    v: int,
    G: int,
    NG: int,
    ns: int,
    chunk: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    apply_rope: bool,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    c_s0: int,
    c_s1: int,
    native_fp8,
    native_sparse,
    step_index_cache: Optional[Dict],
    return_fp8_ue8m0: bool,
):
    device = q_nope.device
    T = B * S
    total_q_rows = B * ns * NG
    is_fp8_kv = kv_3d.dtype == torch.uint8
    if is_fp8_kv:
        if (
            int(kv_3d.dim()) != 3
            or int(kv_3d.shape[1]) != 1
            or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv_3d.shape[0]) <= 0
            or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
            or total_q_rows > _FP8_DECODE_MAX_Q_TOKENS
        ):
            return None
        kv_u8 = kv_3d.view(-1, _HY_KV_FP8_ENTRY_BYTES)
        if not kv_u8.is_contiguous() or (kv_u8.data_ptr() % 4) != 0:
            return None
        if native_fp8 is None:
            native_fp8 = _probe_unpatched_native_fp8_with_kvcache()
        if native_fp8 is None:
            return None
        kv_bf16_view = kv_u8.view(torch.bfloat16)
        kv_f32_view = kv_u8.view(torch.float32)
    else:
        if (
            kv_3d.dtype != torch.bfloat16
            or int(kv_3d.shape[-1]) != 576
            or native_sparse is None
        ):
            return None
        kv_u8 = sink.view(torch.uint8)
        kv_bf16_view = kv_3d
        kv_f32_view = sink

    if B == 1 or q_nope.stride(0) == S * q_nope.stride(1):
        q_nope_3d = q_nope.view(T, H, nope)
    else:
        q_nope_3d = q_nope.reshape(T, H, nope)
    qn_abs = torch.empty((T, H, 512), dtype=q_nope.dtype, device=device)
    torch.bmm(q_nope_3d.transpose(0, 1), kc, out=qn_abs.transpose(0, 1))

    qfold = torch.empty((total_q_rows, 128, 576), dtype=q_nope.dtype, device=device)
    _hy4_q_rope_fold_split_pack_kernel[(B * NG, 128 // 4)](
        qn_abs,
        q_pe,
        cos_t,
        sin_t,
        qfold,
        S,
        NG,
        int(qn_abs.stride(0)),
        int(qn_abs.stride(1)),
        int(q_pe.stride(0)),
        int(q_pe.stride(1)),
        int(q_pe.stride(2)),
        c_s0,
        c_s1,
        H=H,
        G=G,
        NS=ns,
        APPLY_ROPE=apply_rope,
        BH=4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if is_fp8_kv:
        _native_with_kvcache, _native_get_meta = native_fp8
        num_pages = int(kv_3d.shape[0]) // _HY_KV_FP8_PAGE_SIZE
        k_cache = kv_u8.view(
            num_pages, _HY_KV_FP8_PAGE_SIZE, 1, _HY_KV_FP8_ENTRY_BYTES
        ).view(torch.float8_e4m3fn)
        fp8_tlen = None
        fp8_meta = _fp8_sched_meta(
            _native_get_meta,
            total_q_rows,
            128,
            chunk,
            device,
            fp8_tlen,
            step_index_cache,
        )
        try:
            attn_raw_4d, lse_raw = _native_with_kvcache(
                q=qfold.unsqueeze(1),
                k_cache=k_cache,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=fp8_meta,
                num_splits=None,
                softmax_scale=scale,
                causal=False,
                is_fp8_kvcache=True,
                indices=idx,
                attn_sink=None,
                topk_length=fp8_tlen,
            )
            o_sp = attn_raw_4d.squeeze(1)
            lse_sp = lse_raw.squeeze(-1)
        except RuntimeError as error:
            raise RuntimeError(
                "HY4_FLASH_MLA_KERNEL: folded Head128 FP8 flash_mla_with_kvcache failed "
                f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} "
                f"indices={tuple(idx.shape)} ns={ns} cause={error}"
            ) from error
    else:
        try:
            o_sp, _max_logits, lse_sp = native_sparse(
                qfold,
                kv_3d,
                idx,
                scale,
                d_v=512,
                attn_sink=None,
                topk_length=slen,
            )
        except RuntimeError as error:
            raise RuntimeError(
                "HY4_FLASH_MLA_KERNEL: folded Head128 flash_mla_sparse_fwd failed "
                f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} "
                f"indices={tuple(idx.shape)} ns={ns} cause={error}"
            ) from error

    out_ht = torch.empty((H, T, 512), dtype=q_nope.dtype, device=device)
    _hy4_dense_folded_combine_kernel[(T, H // 16)](
        o_sp,
        lse_sp,
        qfold,
        kv_bf16_view,
        kv_u8,
        kv_f32_view,
        tbl_c,
        ends_c,
        prefix_len_ptr,
        sink,
        out_ht,
        T,
        S,
        chunk,
        int(tbl_c.shape[1]),
        int(n_blocks),
        scale,
        H=H,
        G=G,
        NG=NG,
        NS=ns,
        NS_PAD=triton.next_power_of_2(ns),
        MAX_TAIL=S,
        SEQ=int(seq),
        STRIDE_SLOTS=int(stride_slots),
        IS_FP8_KV=is_fp8_kv,
        KV_BF16_STRIDE=(328 if is_fp8_kv else int(kv_3d.reshape(-1, 576).stride(0))),
        KV_U8_STRIDE=_HY_KV_FP8_ENTRY_BYTES,
        KV_F32_STRIDE=164,
        HAS_PREFIX_LEN_PTR=has_prefix_len_ptr,
        BH=16,
        num_warps=4,
    )
    return _folded_epilogue(out_ht, vc, gate, B, S, H, v, return_fp8_ue8m0)


def _direct_paged_dense_folded_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    table: torch.Tensor,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: torch.Tensor,
    q_len: int,
    max_width: int,
    scale: float,
    step_index_cache: Optional[Dict],
    q_pe_cos_sin,
    return_fp8_ue8m0: bool,
    native_sparse,
):
    """SM100/SM103 Head128 token-folded dense causal FlashMLA (DFLY / sp_verify).

    Folds G = 128 // H consecutive query tokens of each request into one Head128
    query over the shared causal prefix [0, ends[b] - S), eliminating 3x HBM KV
    re-reads and head-padding waste while evaluating the <=S-token causal tail
    and attn_sink exactly inside the 1-pass Split-KV combine kernel.
    """
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    if kv_3d.dtype == torch.uint8 and B == 1 and int(max_width) <= 4096:
        return None
    if (
        S != int(q_len)
        or H not in (32, 64)
        or int(q_pe.shape[-1]) != 64
        or int(kc.shape[-1]) != 512
        or q_nope.stride(3) != 1
        or q_pe.stride(3) != 1
    ):
        return None
    G = 128 // H
    NG = (S + G - 1) // G
    if NG >= S:
        return None
    cs_info = _fold_q_cos_sin_params(q_pe_cos_sin, B, S, q_nope)
    if cs_info is None:
        return None
    apply_rope, cos_t, sin_t, c_s0, c_s1 = cs_info

    max_prefix = max(int(max_width) - S, 1)
    ns = _choose_folded_split_kv(B * NG, max_prefix, device=q_nope.device)
    chunk = _pad_topk_128((max_prefix + ns - 1) // ns)
    if B * ns * NG * chunk > _DIRECT_PAGED_WINDOW_MAX_ELEMS:
        return None

    device = q_nope.device
    ends_c = ends.reshape(B).to(device=device, dtype=torch.long).contiguous()
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()

    built = None
    if step_index_cache is not None:
        ckey = (
            "phys_dense_fold",
            ends.data_ptr(),
            table.data_ptr(),
            tuple(table.shape),
            S,
            NG,
            ns,
            chunk,
            seq,
            stride_slots,
            n_blocks,
        )
        built = step_index_cache[ckey] if ckey in step_index_cache else None
    if built is None:
        idx = torch.empty((B * ns * NG, 1, chunk), dtype=torch.int32, device=device)
        slen = torch.empty((B * ns * NG,), dtype=torch.int32, device=device)
        _hy4_dense_folded_phys_slots_kernel[(B, ns, triton.cdiv(chunk, 256))](
            ends_c,
            tbl_c,
            idx,
            slen,
            S,
            chunk,
            int(tbl_c.shape[1]),
            n_blocks,
            SEQ=seq,
            STRIDE_SLOTS=stride_slots,
            NS=ns,
            NG=NG,
            BLOCK_J=256,
            num_warps=4,
        )
        built = (idx, slen)
        if step_index_cache is not None:
            step_index_cache.setdefault("_keepalive", []).extend([ends, table])
            step_index_cache[ckey] = built
    idx, slen = built
    return _run_dense_folded_core(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        kv_3d=kv_3d,
        tbl_c=tbl_c,
        ends_c=ends_c,
        prefix_len_ptr=ends_c,
        has_prefix_len_ptr=False,
        idx=idx,
        slen=slen,
        scale=scale,
        B=B,
        S=S,
        H=H,
        nope=nope,
        v=v,
        G=G,
        NG=NG,
        ns=ns,
        chunk=chunk,
        seq=seq,
        stride_slots=stride_slots,
        n_blocks=n_blocks,
        apply_rope=apply_rope,
        cos_t=cos_t,
        sin_t=sin_t,
        c_s0=c_s0,
        c_s1=c_s1,
        native_fp8=None,
        native_sparse=native_sparse,
        step_index_cache=step_index_cache,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )


def _direct_paged_swa_folded_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    table: torch.Tensor,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: torch.Tensor,
    q_len: int,
    window: int,
    max_width: int,
    scale: float,
    step_index_cache: Optional[Dict],
    q_pe_cos_sin,
    return_fp8_ue8m0: bool,
    q_positions: Optional[torch.Tensor],
    native_sparse,
    tok_req_id: Optional[torch.Tensor] = None,
):
    """SM100/SM103 Head128 zero-copy token-folded SWA prefill FlashMLA (H=32, G=4).

    When ``S % 4 == 0``, ``q_abs [T, 32, 576]`` views zero-copy as
    ``[B * (S // 4), 128, 576]`` (zero pack copy, half the Q/O DRAM traffic of
    Head64, 4x fewer index rows, ~1.95x faster FlashMLA), and 1-CTA-per-token
    in-place combine merges the 4 edge KV rows + attn_sink directly into
    ``o_core`` before cuBLAS ``vc`` bmm. Supports both single/homogeneous ``B``
    and ragged packed ``B=1`` via ``tok_req_id``.
    """
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    G = 4
    if (
        S != int(q_len)
        or H != 32
        or (S % G) != 0
        or window < 128 + G
        or int(q_pe.shape[-1]) != 64
        or int(kc.shape[-1]) != 512
        or q_nope.stride(3) != 1
        or q_pe.stride(3) != 1
    ):
        return None
    T = B * S
    has_req_id = tok_req_id is not None
    if has_req_id and (
        B != 1
        or q_positions is None
        or not tok_req_id.is_cuda
        or int(tok_req_id.numel()) != T
    ):
        return None
    NG = S // G
    padded_core = _pad_topk_128(min(int(max_width), int(window)))

    # Keep folded index workspace <= 128-256 MiB (4x larger unchunked S than Head64,
    # fitting full 1M CP4 S=262,144 in one call!).
    if B * NG * padded_core > _DIRECT_PAGED_WINDOW_MAX_ELEMS and S > G:
        chunk_ng = max(1, _DIRECT_PAGED_WINDOW_MAX_ELEMS // (B * padded_core))
        chunk_s = chunk_ng * G
        if chunk_s < S:
            outs = []
            for s0 in range(0, S, chunk_s):
                s1 = min(S, s0 + chunk_s)
                c_len = s1 - s0
                c_ends = (
                    ends
                    if (q_positions is not None or has_req_id)
                    else (ends - (S - s1))
                )
                c_q_pos = q_positions[:, s0:s1] if q_positions is not None else None
                c_req_id = tok_req_id[s0:s1] if has_req_id else None
                c_cos_sin = (
                    (q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1])
                    if q_pe_cos_sin is not None
                    else None
                )
                part = _direct_paged_swa_folded_flash_mla(
                    q_nope=q_nope[:, s0:s1],
                    q_pe=q_pe[:, s0:s1],
                    kc=kc,
                    vc=vc,
                    gate=gate[:, s0:s1],
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=c_ends,
                    q_len=c_len,
                    window=window,
                    max_width=max_width,
                    scale=scale,
                    step_index_cache=None,
                    q_pe_cos_sin=c_cos_sin,
                    return_fp8_ue8m0=False,
                    q_positions=c_q_pos,
                    native_sparse=native_sparse,
                    tok_req_id=c_req_id,
                )
                if part is None:
                    return None
                outs.append(part)
            return torch.cat(outs, dim=1)

    device = q_nope.device
    n_req = int(table.shape[0]) if has_req_id else B
    ends_c = ends.reshape(n_req).to(device=device, dtype=torch.long).contiguous()
    has_q_pos = q_positions is not None
    q_pos_c = (
        q_positions.reshape(T).to(device=device, dtype=torch.long).contiguous()
        if has_q_pos
        else ends_c
    )
    req_id_c = (
        tok_req_id.reshape(T).to(device=device, dtype=torch.int32).contiguous()
        if has_req_id
        else q_pos_c.view(-1)[:1]
    )
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()

    built = None
    if step_index_cache is not None:
        ckey = (
            "phys_swa_fold",
            ends.data_ptr(),
            q_positions.data_ptr() if has_q_pos else 0,
            tok_req_id.data_ptr() if has_req_id else 0,
            table.data_ptr(),
            tuple(table.shape),
            S,
            G,
            window,
            padded_core,
            seq,
            stride_slots,
            n_blocks,
        )
        built = step_index_cache[ckey] if ckey in step_index_cache else None
    if built is None:
        idx = torch.empty((B * NG, 1, padded_core), dtype=torch.int32, device=device)
        slen = torch.empty((B * NG,), dtype=torch.int32, device=device)
        _hy4_swa_folded_phys_slots_kernel[(B * NG, triton.cdiv(padded_core, 256))](
            ends_c,
            q_pos_c,
            req_id_c,
            tbl_c,
            idx,
            slen,
            S,
            NG,
            padded_core,
            int(window),
            int(tbl_c.shape[1]),
            n_blocks,
            SEQ=seq,
            STRIDE_SLOTS=stride_slots,
            G=G,
            HAS_Q_POS=has_q_pos,
            HAS_REQ_ID=has_req_id,
            BLOCK_J=256,
            num_warps=4,
        )
        built = (idx, slen)
        if step_index_cache is not None:
            refs = [ends, table]
            if has_q_pos:
                refs.append(q_positions)
            if has_req_id:
                refs.append(tok_req_id)
            step_index_cache.setdefault("_keepalive", []).extend(refs)
            step_index_cache[ckey] = built
    idx, slen = built

    # Zero-copy q_abs [T, 32, 576] -> views directly as [B*NG, 128, 576] (0 padding!).
    if B == 1 or q_nope.stride(0) == S * q_nope.stride(1):
        q_nope_3d = q_nope.view(T, H, nope)
    else:
        q_nope_3d = q_nope.reshape(T, H, nope)
    q_abs = torch.empty((T, H, 576), dtype=q_nope.dtype, device=device)
    torch.bmm(q_nope_3d.transpose(0, 1), kc, out=q_abs[..., :512].transpose(0, 1))
    if q_pe_cos_sin is not None:
        q_cos, q_sin = q_pe_cos_sin
        if not _fused_kv_write.fused_q_rope_into(
            q_pe, q_cos, q_sin, q_abs[..., 512:], zero_pad_tensor=None
        ):
            from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

            q_pe_r, _ = apply_hy4_rope(q_pe, q_pe.new_empty(B, S, 0, 64), q_cos, q_sin)
            q_abs[..., 512:] = q_pe_r.reshape(T, H, 64)
    else:
        q_abs[..., 512:] = q_pe.reshape(T, H, 64)

    qfold = q_abs.view(B * NG, 128, 576)
    try:
        o_core, _max_logits, lse_core = native_sparse(
            qfold,
            kv_3d,
            idx,
            scale,
            d_v=512,
            attn_sink=None,
            topk_length=slen,
        )
    except RuntimeError as error:
        raise RuntimeError(
            "HY4_FLASH_MLA_KERNEL: SWA folded Head128 flash_mla_sparse_fwd failed "
            f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} "
            f"indices={tuple(idx.shape)} cause={error}"
        ) from error

    o_flat = o_core.view(T, H, 512)
    lse_flat = lse_core.view(T, H)
    _hy4_swa_folded_inplace_combine_g4_kernel[(T,)](
        o_flat,
        lse_flat,
        q_abs,
        kv_3d,
        tbl_c,
        ends_c,
        q_pos_c,
        req_id_c,
        sink,
        T,
        S,
        NG,
        int(window),
        int(tbl_c.shape[1]),
        n_blocks,
        scale,
        SEQ=seq,
        STRIDE_SLOTS=stride_slots,
        HAS_Q_POS=has_q_pos,
        HAS_REQ_ID=has_req_id,
        num_warps=4,
    )
    return _folded_epilogue(
        o_flat.transpose(0, 1), vc, gate, B, S, H, v, return_fp8_ue8m0
    )


_DIRECT_PAGED_WINDOW_MAX_ELEMS = 67_108_864


def direct_paged_window_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,  # [n_blocks * stride_slots, 1, 576] zero-copy pool view
    table: torch.Tensor,  # [B, width] int32
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: torch.Tensor,  # [B] absolute ends
    q_len: int,
    window: Optional[int],
    max_width: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    consecutive_group_align: int = 0,
    tok_req_id: Optional[torch.Tensor] = None,
    tok_is_real: Optional[torch.Tensor] = None,
):
    """Zero-copy direct-paged SWA / dense-causal FlashMLA: reads directly from
    the paged KV pool view with 1-launch window-to-physical translation hoisted
    once per step across all 30 sliding layers via ``step_index_cache``."""
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=window):
        return None
    if (
        kv_3d.dtype not in (torch.bfloat16, torch.uint8)
        or not kv_3d.is_cuda
        or not kv_3d.is_contiguous()
    ):
        return None
    is_nvfp4_kv = is_nvfp4_kv_3d(kv_3d)
    if (
        kv_3d.dtype == torch.uint8
        and not is_nvfp4_kv
        and (
            kv_3d.dim() != 3
            or int(kv_3d.shape[1]) != 1
            or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
        )
    ):
        return None
    B = int(q_nope.shape[0])
    H = int(q_nope.shape[2])
    if is_nvfp4_kv or (
        kv_3d.dtype == torch.uint8
        and not can_use_fp8_kvcache_direct_paged(kv_3d, B, q_len)
    ):
        if int(max_width) < 1 or int(table.shape[1]) < 1:
            return None
        ends_l = ends.reshape(-1).to(device=kv_3d.device, dtype=torch.long).clamp(min=0)
        max_table_toks = int(table.shape[1]) * int(seq)
        if window is not None and q_positions is None:
            eff_win = min(int(window), int(max_width))
            starts_u = (ends_l - int(q_len) - (eff_win - 1)).clamp(min=0)
            k_max = max(1, min(int(q_len) + eff_win - 1, max_table_toks))
            ends_rel = (ends_l - starts_u).clamp(min=0)
        else:
            starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
            span_need = (
                int(ends_l.max().item()) if q_positions is not None else int(max_width)
            )
            k_max = max(1, min(span_need, max_table_toks))
            ends_rel = ends_l
        up_fn = (
            _upconvert_nvfp4_kv_to_bf16 if is_nvfp4_kv else _upconvert_fp8_kv_to_bf16
        )
        kv_bf, bf_tbl = up_fn(
            kv_3d, starts_u, ends_l, table, k_max, seq, stride_slots, n_blocks
        )
        return direct_paged_window_flash_mla(
            q_nope=q_nope,
            q_pe=q_pe,
            kc=kc,
            vc=vc,
            gate=gate,
            sink=sink,
            kv_3d=kv_bf,
            table=bf_tbl,
            seq=k_max,
            stride_slots=k_max,
            n_blocks=B,
            ends=ends_rel,
            q_len=q_len,
            window=window,
            max_width=min(int(max_width), k_max),
            scale=scale,
            step_index_cache=None,
            q_pe_cos_sin=q_pe_cos_sin,
            return_fp8_ue8m0=return_fp8_ue8m0,
            sink_pad=sink_pad,
            q_positions=q_positions,
            consecutive_group_align=consecutive_group_align,
            tok_req_id=tok_req_id,
            tok_is_real=tok_is_real,
        )
    is_folded_kv_ok = (
        kv_3d.dtype == torch.bfloat16 and int(kv_3d.shape[-1]) == 576
    ) or (
        kv_3d.dtype == torch.uint8
        and int(kv_3d.shape[-1]) == _HY_KV_FP8_ENTRY_BYTES
        and int(kv_3d.shape[0]) > 0
        and (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) == 0
    )
    if (
        tok_is_real is None
        and is_folded_kv_ok
        and _HAS_TRITON
        and not torch.is_grad_enabled()
        and H in (32, 64)
        and int(q_len) >= 2
    ):
        native_sparse = (
            _probe_unpatched_native_sparse() if kv_3d.dtype == torch.bfloat16 else None
        )
        if native_sparse is not None or kv_3d.dtype == torch.uint8:
            if (
                tok_req_id is None
                and window is None
                and q_positions is None
                and int(q_len) <= 8
                and int(max_width) >= 1024
            ):
                folded = _direct_paged_dense_folded_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=q_len,
                    max_width=max_width,
                    scale=scale,
                    step_index_cache=step_index_cache,
                    q_pe_cos_sin=q_pe_cos_sin,
                    return_fp8_ue8m0=return_fp8_ue8m0,
                    native_sparse=native_sparse,
                )
                if folded is not None:
                    return folded
            elif (
                native_sparse is not None
                and window is not None
                and int(q_len) >= 64
                and int(window) >= 128 + (128 // H)
                and (
                    (tok_req_id is None and q_positions is None)
                    or (
                        consecutive_group_align >= (128 // H)
                        and (consecutive_group_align % (128 // H)) == 0
                        and (tok_req_id is None or (B == 1 and q_positions is not None))
                    )
                )
            ):
                folded_swa = _direct_paged_swa_folded_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=q_len,
                    window=int(window),
                    max_width=max_width,
                    scale=scale,
                    step_index_cache=step_index_cache,
                    q_pe_cos_sin=q_pe_cos_sin,
                    return_fp8_ue8m0=return_fp8_ue8m0,
                    q_positions=q_positions,
                    native_sparse=native_sparse,
                    tok_req_id=tok_req_id,
                )
                if folded_swa is not None:
                    return folded_swa
    padded_topk = _pad_topk(max_width)
    # Keep index workspace <= 128 MiB by chunking Q along S when B * S * padded_topk is huge.
    # Never cache per-chunk temporary ``c_ends`` tables in ``step_index_cache``:
    # each layer creates fresh ``c_ends`` tensors whose data_ptrs never hit
    # across layers, which otherwise retains tens of GiB across dense layers.
    max_elems = _DIRECT_PAGED_WINDOW_MAX_ELEMS
    if B * int(q_len) * padded_topk > max_elems and q_len > 1:
        chunk_s = max(1, max_elems // (B * padded_topk))
        if chunk_s < q_len:
            outs = []
            for s0 in range(0, q_len, chunk_s):
                s1 = min(q_len, s0 + chunk_s)
                c_len = s1 - s0
                c_ends = (
                    ends
                    if (q_positions is not None or tok_req_id is not None)
                    else (ends - (q_len - s1))
                )
                c_q_pos = q_positions[:, s0:s1] if q_positions is not None else None
                c_req_id = tok_req_id[s0:s1] if tok_req_id is not None else None
                c_is_real = tok_is_real[s0:s1] if tok_is_real is not None else None
                c_cos_sin = (
                    (q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1])
                    if q_pe_cos_sin is not None
                    else None
                )
                part = direct_paged_window_flash_mla(
                    q_nope=q_nope[:, s0:s1],
                    q_pe=q_pe[:, s0:s1],
                    kc=kc,
                    vc=vc,
                    gate=gate[:, s0:s1],
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=c_ends,
                    q_len=c_len,
                    window=window,
                    max_width=(
                        min(max_width, int(c_ends.max()))
                        if (
                            q_positions is None
                            and tok_req_id is None
                            and window is None
                            and not (
                                torch.cuda.is_available()
                                and torch.cuda.is_current_stream_capturing()
                            )
                        )
                        else max_width
                    ),
                    scale=scale,
                    step_index_cache=None,
                    q_pe_cos_sin=c_cos_sin,
                    return_fp8_ue8m0=False,
                    sink_pad=sink_pad,
                    q_positions=c_q_pos,
                    tok_req_id=c_req_id,
                    tok_is_real=c_is_real,
                )
                if part is None:
                    return None
                outs.append(part)
            return torch.cat(outs, dim=1)
    if tok_req_id is not None:
        if q_positions is None or B != 1:
            return None
        built = _build_ragged_window_phys_slots(
            ends,
            tok_req_id,
            q_positions,
            table,
            q_len,
            window,
            max_width,
            seq,
            stride_slots,
            n_blocks,
            step_index_cache=step_index_cache,
            tok_is_real=tok_is_real,
            is_fp8_kv=(kv_3d.dtype == torch.uint8),
        )
    else:
        built = _build_window_phys_slots(
            ends,
            table,
            q_len,
            window,
            max_width,
            seq,
            stride_slots,
            n_blocks,
            step_index_cache=step_index_cache,
            q_positions=q_positions,
            is_fp8_kv=(kv_3d.dtype == torch.uint8),
        )
    if built is None:
        return None
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=dummy_lat,
        rope_full=dummy_rope,
        kv_lens=ends[:B],
        q_len=q_len,
        window=window,
        scale=scale,
        indices_override=built,
        kv_override=kv_3d,
        step_index_cache=step_index_cache,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
        sink_pad=sink_pad,
        tok_is_real=tok_is_real,
        indices_neg1_padded=True,
    )


if _HAS_TRITON:

    @triton.jit
    def _hy4_compact_neg_mask_kernel(
        neg_mask_ptr,  # bool [T, K] (True = masked, False = visible!)
        out_ptr,  # int32 [T, TOPK_PAD] flat row ids (b * K + k), -1 tail
        len_ptr,  # int32 [T] per-row visible count
        S,
        K,
        TOPK_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Compact a [B*S, K] negative bool mask (False = visible) into
        left-aligned deduplicated FlashMLA row indices in ONE launch."""
        t = tl.program_id(0).to(tl.int64)
        b = t // S
        cnt = 0
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            ok = offs < K
            keep = ok & (tl.load(neg_mask_ptr + t * K + offs, mask=ok, other=1) == 0)
            ksum = tl.sum(keep.to(tl.int32), axis=0)
            if ksum > 0:
                pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                dest = cnt + pref
                in_pad = dest < TOPK_PAD
                tl.store(
                    out_ptr + t * TOPK_PAD + dest,
                    (b * K + offs).to(tl.int32),
                    mask=keep & in_pad,
                )
            cnt = tl.minimum(cnt + ksum, TOPK_PAD)
        for j0 in range(0, TOPK_PAD, BLOCK):
            jo = j0 + tl.arange(0, BLOCK)
            tl.store(
                out_ptr + t * TOPK_PAD + jo,
                -1,
                mask=(jo >= cnt) & (jo < TOPK_PAD),
            )
        tl.store(len_ptr + t, tl.maximum(cnt, 1))

    @triton.jit
    def _hy4_dfly_scatter_seen_kernel(
        hist_ptr,  # int32/int64 [B, T_hist]
        seen_ptr,  # bool [B, WIN_START]
        T_hist,
        win_start,
        hist_stride,
        BLOCK_T: tl.constexpr,
    ):
        """Scatter valid history slot ids (< win_start) into [B, win_start] bitset."""
        b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs < T_hist
        idx = tl.load(hist_ptr + b * hist_stride + offs, mask=mask, other=-1).to(
            tl.int64
        )
        valid = mask & (idx >= 0) & (idx < win_start)
        safe = tl.where(valid, idx, 0)
        tl.store(seen_ptr + b * win_start + safe, True, mask=valid)

    @triton.jit
    def _hy4_dfly_compact_reuse_kernel(
        seen_ptr,  # bool [B, win_start]
        out_ptr,  # int32 [T, TOPK_PAD] flat row ids (b * K + k), -1 tail
        len_ptr,  # int32 [T] per-row visible count
        S,
        K,
        win_start,
        block_start,
        TOPK_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Emit compacted deduplicated DFly visible indices [B*S, TOPK_PAD]
        directly from [B, win_start] history flags + contiguous window/causal
        suffix without allocating or scanning a [B, S, K] bool mask."""
        t = tl.program_id(0).to(tl.int64)
        b = t // S
        s = t % S
        cnt = 0
        for k0 in range(0, win_start, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            ok = offs < win_start
            keep = ok & (
                tl.load(seen_ptr + b * win_start + offs, mask=ok, other=0) != 0
            )
            ksum = tl.sum(keep.to(tl.int32), axis=0)
            if ksum > 0:
                pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                dest = cnt + pref
                in_pad = dest < TOPK_PAD
                tl.store(
                    out_ptr + t * TOPK_PAD + dest,
                    (b * K + offs).to(tl.int32),
                    mask=keep & in_pad,
                )
            cnt = tl.minimum(cnt + ksum, TOPK_PAD)
        tail_end = tl.minimum(block_start + s + 1, K)
        tail_len = tl.maximum(tail_end - win_start, 0)
        for t0 in range(0, tail_len, BLOCK):
            offs = t0 + tl.arange(0, BLOCK)
            ok = offs < tail_len
            dest = cnt + offs
            in_pad = dest < TOPK_PAD
            tl.store(
                out_ptr + t * TOPK_PAD + dest,
                (b * K + win_start + offs).to(tl.int32),
                mask=ok & in_pad,
            )
        cnt = tl.minimum(cnt + tail_len, TOPK_PAD)
        for j0 in range(0, TOPK_PAD, BLOCK):
            jo = j0 + tl.arange(0, BLOCK)
            tl.store(
                out_ptr + t * TOPK_PAD + jo,
                -1,
                mask=(jo >= cnt) & (jo < TOPK_PAD),
            )
        tl.store(len_ptr + t, tl.maximum(cnt, 1))


def compact_neg_mask_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    neg_mask: torch.Tensor,  # bool [B, 1, S, K] or [B, S, K] (True = masked)
    max_visible: int,
    scale: float,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
):
    """FlashMLA over an arbitrary deduplicated negative boolean mask (used by
    ``Hy4DflyAttention`` with reuse ``history_indices``): compacts visible keys
    into ``[B*S, 1, topk_pad]`` in ONE Triton launch and runs
    ``flash_mla_sparse_fwd`` — replacing full per-head KV expansion + FP32
    scores + softmax."""
    if not _HAS_TRITON or not neg_mask.is_cuda or neg_mask.dtype != torch.bool:
        return None
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    B, S = int(q_nope.shape[0]), int(q_nope.shape[1])
    K = int(latent_full.shape[1])
    if max_visible < 1 or K < 1:
        return None
    T = B * S
    flat_mask = neg_mask.reshape(T, K).contiguous()
    topk_pad = _pad_topk(min(int(max_visible), K))
    out = torch.empty((T, topk_pad), dtype=torch.int32, device=neg_mask.device)
    lens = torch.empty((T,), dtype=torch.int32, device=neg_mask.device)
    _hy4_compact_neg_mask_kernel[(T,)](
        flat_mask,
        out,
        lens,
        S,
        K,
        TOPK_PAD=topk_pad,
        BLOCK=1024,
        num_warps=4,
    )
    kv_lens = torch.full((B,), K, dtype=torch.long, device=neg_mask.device)
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=S,
        window=None,
        scale=scale,
        indices_override=(out.view(T, 1, topk_pad), lens),
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )


def direct_dfly_reuse_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    latent_full: torch.Tensor,
    rope_full: torch.Tensor,
    history_indices: torch.Tensor,  # int32/int64 [B, T_hist]
    dfly_window: int,
    max_visible: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
):
    """Direct DFly reuse-history FlashMLA: constructs deduplicated compacted
    visible indices [B*S, 1, topk_pad] directly from ``history_indices`` and
    window/causal bounds without allocating or scanning a [B, S, K] bool mask,
    memoizing identical reuse tables across layers via ``step_index_cache``."""
    if not _HAS_TRITON or not history_indices.is_cuda:
        return None
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    B, S = int(q_nope.shape[0]), int(q_nope.shape[1])
    K = int(latent_full.shape[1])
    if max_visible < 1 or K < 1 or S < 1:
        return None
    block_start = K - S
    if block_start < 0:
        return None
    if history_indices.dim() != 2 or int(history_indices.shape[0]) != B:
        return None
    topk_pad = _pad_topk(min(int(max_visible), K))
    device = history_indices.device
    built = None
    if step_index_cache is not None:
        ckey = (
            "dfly_hist_idx",
            history_indices.data_ptr(),
            tuple(history_indices.shape),
            B,
            S,
            K,
            int(dfly_window),
            topk_pad,
        )
        built = (
            step_index_cache[ckey]
            if (step_index_cache is not None and ckey in step_index_cache)
            else None
        )
    if built is None:
        T = B * S
        win_start = max(0, block_start - int(dfly_window))
        out = torch.empty((T, topk_pad), dtype=torch.int32, device=device)
        lens = torch.empty((T,), dtype=torch.int32, device=device)
        if win_start > 0 and int(history_indices.shape[1]) > 0:
            seen = torch.zeros((B, win_start), dtype=torch.bool, device=device)
            hist_c = (
                history_indices
                if history_indices.dtype in (torch.int32, torch.int64)
                and history_indices.stride(1) == 1
                else history_indices.contiguous()
            )
            t_hist = int(hist_c.shape[1])
            _hy4_dfly_scatter_seen_kernel[(B, triton.cdiv(t_hist, 256))](
                hist_c,
                seen,
                t_hist,
                win_start,
                int(hist_c.stride(0)),
                BLOCK_T=256,
                num_warps=4,
            )
        else:
            seen = torch.empty((B, 1), dtype=torch.bool, device=device)
            win_start = 0
        _hy4_dfly_compact_reuse_kernel[(T,)](
            seen,
            out,
            lens,
            S,
            K,
            win_start,
            block_start,
            TOPK_PAD=topk_pad,
            BLOCK=1024,
            num_warps=4,
        )
        # _flash_mla_decode with indices_override only validates kv_lens.numel() == B.
        kv_lens = history_indices[:, 0]
        built = (out.view(T, 1, topk_pad), lens, kv_lens)
        if step_index_cache is not None:
            step_index_cache.setdefault("_keepalive", []).append(history_indices)
            step_index_cache[ckey] = built
    indices_3d, tok_lens, kv_lens = built
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=latent_full,
        rope_full=rope_full,
        kv_lens=kv_lens,
        q_len=S,
        window=None,
        scale=scale,
        indices_override=(indices_3d, tok_lens),
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
        sink_pad=sink_pad,
    )


if _HAS_TRITON:

    @triton.jit
    def _hy4_dfly_reuse_paged_compact_p1_kernel(
        hist_ptr,  # int32/int64 [B, HIST_STRIDE]
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        tmp_phys_ptr,  # int32 [B, K_CHUNKS, BLOCK]
        chunk_cnt_ptr,  # int32 [B, K_CHUNKS]
        T_hist,
        HIST_STRIDE,
        TABLE_WIDTH,
        N_BLOCKS,
        S,
        WIN,
        HIST_MAX,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
        K_CHUNKS: tl.constexpr,
    ):
        """Pass 1 of parallel 2-pass paged compaction: each CTA (b, kc) translates
        and locally compacts one BLOCK-sized slice of history_indices."""
        b = tl.program_id(0).to(tl.int64)
        kc = tl.program_id(1).to(tl.int64)
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        block_start = tl.maximum(end - S, 0)
        win_start = tl.maximum(block_start - WIN, 0)
        h0 = tl.load(hist_ptr + b * HIST_STRIDE) if T_hist > 0 else -2
        offs_local = tl.arange(0, BLOCK)
        offs = kc * BLOCK + offs_local
        if h0 == -2:
            dense_n = tl.minimum(win_start, HIST_MAX)
            ok = offs < dense_n
            page = (offs // SEQ).to(tl.int32)
            in_page = offs - (offs // SEQ) * SEQ
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + page,
                mask=ok & (page < TABLE_WIDTH),
                other=-1,
            ).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(
                tmp_phys_ptr + (b * K_CHUNKS + kc) * BLOCK + offs_local, phys, mask=ok
            )
            ksum = tl.sum(ok.to(tl.int32), axis=0)
            tl.store(chunk_cnt_ptr + b * K_CHUNKS + kc, ksum)
        elif h0 == -3:
            rec_budget = tl.minimum(tl.maximum(T_hist, 1), HIST_MAX)
            rec_n = tl.minimum(win_start, rec_budget)
            rec_base = win_start - rec_n
            ok = offs < rec_n
            pos = rec_base + offs
            page = (pos // SEQ).to(tl.int32)
            in_page = pos - (pos // SEQ) * SEQ
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + page,
                mask=ok & (page < TABLE_WIDTH),
                other=-1,
            ).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(
                tmp_phys_ptr + (b * K_CHUNKS + kc) * BLOCK + offs_local, phys, mask=ok
            )
            ksum = tl.sum(ok.to(tl.int32), axis=0)
            tl.store(chunk_cnt_ptr + b * K_CHUNKS + kc, ksum)
        else:
            ok = offs < T_hist
            idx = tl.load(hist_ptr + b * HIST_STRIDE + offs, mask=ok, other=-1).to(
                tl.int64
            )
            in_range = ok & (idx >= 0) & (idx < win_start)
            page = (tl.where(in_range, idx, 0) // SEQ).to(tl.int32)
            in_page = tl.where(in_range, idx, 0) - page.to(tl.int64) * SEQ
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + page,
                mask=in_range & (page < TABLE_WIDTH),
                other=-1,
            ).to(tl.int64)
            keep = in_range & (bid >= 0) & (bid < N_BLOCKS)
            ksum = tl.sum(keep.to(tl.int32), axis=0)
            if ksum > 0:
                pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                phys = (bid * STRIDE_SLOTS + in_page).to(tl.int32)
                tl.store(
                    tmp_phys_ptr + (b * K_CHUNKS + kc) * BLOCK + pref,
                    phys,
                    mask=keep,
                )
            tl.store(chunk_cnt_ptr + b * K_CHUNKS + kc, ksum)

    @triton.jit
    def _hy4_dfly_reuse_paged_compact_p2_req_kernel(
        tmp_phys_ptr,  # int32 [B, K_CHUNKS, BLOCK]
        chunk_cnt_ptr,  # int32 [B, K_CHUNKS]
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        out_req_phys_ptr,  # int32 [B, REQ_STRIDE]
        out_prefix_len_ptr,  # int32 [B]
        TABLE_WIDTH,
        N_BLOCKS,
        REQ_STRIDE,
        S,
        WIN,
        HIST_MAX,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
        K_CHUNKS: tl.constexpr,
        K_PAD: tl.constexpr,
        HAS_WIN: tl.constexpr = False,
    ):
        """Pass 2 of parallel compaction: scatter compacted chunks into [B, REQ_STRIDE]
        and append optional local window slots."""
        b = tl.program_id(0).to(tl.int64)
        kc = tl.program_id(1).to(tl.int64)
        offs_k = tl.arange(0, K_PAD)
        kmask = offs_k < K_CHUNKS
        cnts = tl.load(chunk_cnt_ptr + b * K_CHUNKS + offs_k, mask=kmask, other=0)
        total_hist = tl.minimum(tl.sum(cnts, axis=0), HIST_MAX)
        prefs = tl.cumsum(cnts, axis=0) - cnts
        base = tl.sum(tl.where(offs_k == kc, prefs, 0), axis=0)
        my_cnt = tl.sum(tl.where(offs_k == kc, cnts, 0), axis=0)

        offs_local = tl.arange(0, BLOCK)
        if (base < HIST_MAX) & (my_cnt > 0):
            ok_copy = (offs_local < my_cnt) & ((base + offs_local) < HIST_MAX)
            val = tl.load(
                tmp_phys_ptr + (b * K_CHUNKS + kc) * BLOCK + offs_local,
                mask=ok_copy,
                other=-1,
            )
            tl.store(
                out_req_phys_ptr + b * REQ_STRIDE + base + offs_local,
                val,
                mask=ok_copy,
            )

        if kc == 0:
            cnt = total_hist
            if HAS_WIN:
                end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
                block_start = tl.maximum(end - S, 0)
                win_start = tl.maximum(block_start - WIN, 0)
                win_len = block_start - win_start
                for w0 in range(0, win_len, BLOCK):
                    offs = w0 + offs_local
                    ok = offs < win_len
                    pos = win_start + offs
                    page = (pos // SEQ).to(tl.int32)
                    in_page = pos - (pos // SEQ) * SEQ
                    bid = tl.load(
                        table_ptr + b * TABLE_WIDTH + page,
                        mask=ok & (page < TABLE_WIDTH),
                        other=-1,
                    ).to(tl.int64)
                    valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                    dest = total_hist + offs
                    in_pad = dest < HIST_MAX
                    phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(
                        tl.int32
                    )
                    tl.store(
                        out_req_phys_ptr + b * REQ_STRIDE + dest,
                        phys,
                        mask=ok & in_pad,
                    )
                cnt = tl.minimum(total_hist + win_len.to(tl.int32), HIST_MAX)
            tl.store(out_prefix_len_ptr + b, cnt)

    @triton.jit
    def _hy4_dfly_reuse_paged_compact_p2_ns1_kernel(
        tmp_phys_ptr,  # int32 [B, K_CHUNKS, BLOCK]
        chunk_cnt_ptr,  # int32 [B, K_CHUNKS]
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        idx_out_ptr,  # int32 [B * NG, CHUNK]
        slen_out_ptr,  # int32 [B * NG]
        prefix_len_ptr,  # int32 [B]
        TABLE_WIDTH,
        N_BLOCKS,
        S,
        WIN,
        HIST_MAX,
        CHUNK,
        NG: tl.constexpr,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
        K_CHUNKS: tl.constexpr,
        K_PAD: tl.constexpr,
        NEG1_WHEN_EMPTY: tl.constexpr = False,
        HAS_WIN: tl.constexpr = False,
    ):
        """Fused Pass 2 compaction + NS=1 split-copy directly into idx_out/slen_out,
        eliminating the intermediate req_phys buffer and separate split kernel."""
        b = tl.program_id(0).to(tl.int64)
        kc = tl.program_id(1).to(tl.int64)
        offs_k = tl.arange(0, K_PAD)
        kmask = offs_k < K_CHUNKS
        cnts = tl.load(chunk_cnt_ptr + b * K_CHUNKS + offs_k, mask=kmask, other=0)
        total_hist = tl.minimum(tl.sum(cnts, axis=0), HIST_MAX)
        prefs = tl.cumsum(cnts, axis=0) - cnts
        base = tl.sum(tl.where(offs_k == kc, prefs, 0), axis=0)
        my_cnt = tl.sum(tl.where(offs_k == kc, cnts, 0), axis=0)

        offs_local = tl.arange(0, BLOCK)
        if (base < HIST_MAX) & (my_cnt > 0):
            ok_copy = (offs_local < my_cnt) & ((base + offs_local) < HIST_MAX)
            val = tl.load(
                tmp_phys_ptr + (b * K_CHUNKS + kc) * BLOCK + offs_local,
                mask=ok_copy,
                other=-1,
            )
            dest = base + offs_local
            for g in tl.static_range(NG):
                row = b * NG + g
                tl.store(idx_out_ptr + row * CHUNK + dest, val, mask=ok_copy)

        if HAS_WIN:
            end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
            block_start = tl.maximum(end - S, 0)
            win_start = tl.maximum(block_start - WIN, 0)
            win_len = block_start - win_start
            cnt = tl.minimum(total_hist + win_len.to(tl.int32), HIST_MAX)
            if kc == 0:
                for w0 in range(0, win_len, BLOCK):
                    offs = w0 + offs_local
                    ok = offs < win_len
                    pos = win_start + offs
                    page = (pos // SEQ).to(tl.int32)
                    in_page = pos - (pos // SEQ) * SEQ
                    bid = tl.load(
                        table_ptr + b * TABLE_WIDTH + page,
                        mask=ok & (page < TABLE_WIDTH),
                        other=-1,
                    ).to(tl.int64)
                    valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                    dest = total_hist + offs
                    in_pad = dest < HIST_MAX
                    phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(
                        tl.int32
                    )
                    for g in tl.static_range(NG):
                        row = b * NG + g
                        tl.store(
                            idx_out_ptr + row * CHUNK + dest,
                            phys,
                            mask=ok & in_pad,
                        )
        else:
            cnt = total_hist

        offs_pad = kc * BLOCK + offs_local
        pad_ok = (offs_pad >= cnt) & (offs_pad < CHUNK)
        if tl.sum(pad_ok.to(tl.int32), axis=0) > 0:
            pad_val = tl.where(
                (offs_pad == 0) & (cnt == 0) & (not NEG1_WHEN_EMPTY), 0, -1
            )
            for g in tl.static_range(NG):
                row = b * NG + g
                tl.store(idx_out_ptr + row * CHUNK + offs_pad, pad_val, mask=pad_ok)

        if kc == 0:
            tl.store(prefix_len_ptr + b, cnt)
            slen_val = tl.maximum(cnt, 1)
            for g in tl.static_range(NG):
                row = b * NG + g
                tl.store(slen_out_ptr + row, slen_val)

    @triton.jit
    def _hy4_dfly_reuse_paged_compact_kernel(
        hist_ptr,  # int32/int64 [B, HIST_STRIDE]
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        out_req_phys_ptr,  # int32 [B, REQ_STRIDE]
        out_prefix_len_ptr,  # int32 [B]
        T_hist,
        HIST_STRIDE,
        TABLE_WIDTH,
        N_BLOCKS,
        REQ_STRIDE,
        S,
        WIN,
        HIST_MAX,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Translate per-request Target history_indices + local window into
        compacted physical KV pool slots [B, REQ_STRIDE] in one launch.

        Sentinels in hist[b, 0]:
          * -2: dense < topk shortcut — attend to all [0, win_start) + window
          * -3: no-snapshot miss — attend to most recent [max(0, win_start - T_hist), win_start) + window
          * >= -1: valid Target topk snapshot (< win_start, -1 padded) + window
        """
        b = tl.program_id(0).to(tl.int64)
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        block_start = tl.maximum(end - S, 0)
        win_start = tl.maximum(block_start - WIN, 0)
        cnt = 0
        h0 = tl.load(hist_ptr + b * HIST_STRIDE) if T_hist > 0 else -2
        if h0 == -2:
            dense_n = tl.minimum(win_start, HIST_MAX)
            for p0 in range(0, dense_n, BLOCK):
                offs = p0 + tl.arange(0, BLOCK)
                ok = offs < dense_n
                page = (offs // SEQ).to(tl.int32)
                in_page = offs - (offs // SEQ) * SEQ
                bid = tl.load(
                    table_ptr + b * TABLE_WIDTH + page,
                    mask=ok & (page < TABLE_WIDTH),
                    other=-1,
                ).to(tl.int64)
                valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(
                    tl.int32
                )
                tl.store(out_req_phys_ptr + b * REQ_STRIDE + offs, phys, mask=ok)
            cnt = dense_n.to(tl.int32)
        elif h0 == -3:
            rec_budget = tl.minimum(tl.maximum(T_hist, 1), HIST_MAX)
            rec_n = tl.minimum(win_start, rec_budget)
            rec_base = win_start - rec_n
            for p0 in range(0, rec_n, BLOCK):
                offs = p0 + tl.arange(0, BLOCK)
                ok = offs < rec_n
                pos = rec_base + offs
                page = (pos // SEQ).to(tl.int32)
                in_page = pos - (pos // SEQ) * SEQ
                bid = tl.load(
                    table_ptr + b * TABLE_WIDTH + page,
                    mask=ok & (page < TABLE_WIDTH),
                    other=-1,
                ).to(tl.int64)
                valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(
                    tl.int32
                )
                tl.store(out_req_phys_ptr + b * REQ_STRIDE + offs, phys, mask=ok)
            cnt = rec_n.to(tl.int32)
        else:
            for k0 in range(0, T_hist, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                ok = offs < T_hist
                idx = tl.load(hist_ptr + b * HIST_STRIDE + offs, mask=ok, other=-1).to(
                    tl.int64
                )
                in_range = ok & (idx >= 0) & (idx < win_start)
                page = (tl.where(in_range, idx, 0) // SEQ).to(tl.int32)
                in_page = tl.where(in_range, idx, 0) - page.to(tl.int64) * SEQ
                bid = tl.load(
                    table_ptr + b * TABLE_WIDTH + page,
                    mask=in_range & (page < TABLE_WIDTH),
                    other=-1,
                ).to(tl.int64)
                keep = in_range & (bid >= 0) & (bid < N_BLOCKS)
                ksum = tl.sum(keep.to(tl.int32), axis=0)
                if ksum > 0:
                    pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                    dest = cnt + pref
                    in_pad = dest < HIST_MAX
                    phys = (bid * STRIDE_SLOTS + in_page).to(tl.int32)
                    tl.store(
                        out_req_phys_ptr + b * REQ_STRIDE + dest,
                        phys,
                        mask=keep & in_pad,
                    )
                cnt = tl.minimum(cnt + ksum, HIST_MAX)
        win_len = block_start - win_start
        for w0 in range(0, win_len, BLOCK):
            offs = w0 + tl.arange(0, BLOCK)
            ok = offs < win_len
            pos = win_start + offs
            page = (pos // SEQ).to(tl.int32)
            in_page = pos - (pos // SEQ) * SEQ
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + page,
                mask=ok & (page < TABLE_WIDTH),
                other=-1,
            ).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            dest = cnt + offs
            in_pad = dest < HIST_MAX
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(
                out_req_phys_ptr + b * REQ_STRIDE + dest,
                phys,
                mask=ok & in_pad,
            )
        cnt = tl.minimum(cnt + win_len.to(tl.int32), HIST_MAX)
        tl.store(out_prefix_len_ptr + b, cnt)

    @triton.jit
    def _hy4_dfly_reuse_paged_split_kernel(
        req_phys_ptr,  # int32 [B, REQ_STRIDE]
        prefix_len_ptr,  # int32 [B]
        idx_out_ptr,  # int32 [B * NS * NG, CHUNK]
        slen_out_ptr,  # int32 [B * NS * NG]
        REQ_STRIDE,
        CHUNK,
        NS: tl.constexpr,
        NG: tl.constexpr,
        BLOCK_J: tl.constexpr,
        NEG1_WHEN_EMPTY: tl.constexpr = False,
    ):
        b = tl.program_id(0).to(tl.int64)
        si = tl.program_id(1).to(tl.int64)
        j0 = tl.program_id(2).to(tl.int64) * BLOCK_J
        prefix_len = tl.load(prefix_len_ptr + b).to(tl.int64)
        sp_start = si * CHUNK
        sp_end = tl.minimum(prefix_len, sp_start + CHUNK)
        sp_len = tl.maximum(sp_end - sp_start, 0)
        offs = j0 + tl.arange(0, BLOCK_J)
        ok = offs < CHUNK
        in_sp = offs < sp_len
        safe_off = tl.where(in_sp, sp_start + offs, 0)
        loaded = tl.load(req_phys_ptr + b * REQ_STRIDE + safe_off, mask=in_sp, other=-1)
        val = tl.where(
            in_sp,
            loaded,
            tl.where((offs == 0) & (sp_len == 0) & (not NEG1_WHEN_EMPTY), 0, -1),
        )
        for g in tl.static_range(NG):
            row = (b * NS + si) * NG + g
            tl.store(idx_out_ptr + row * CHUNK + offs, val, mask=ok)
            if j0 == 0:
                tl.store(
                    slen_out_ptr + row,
                    tl.maximum(sp_len.to(tl.int32), 1),
                )

    @triton.jit
    def _hy4_dfly_reuse_paged_unfolded_kernel(
        req_phys_ptr,  # int32 [B, REQ_STRIDE]
        prefix_len_ptr,  # int32 [B]
        ends_ptr,  # int64 [B]
        table_ptr,  # int32 [B, TABLE_WIDTH]
        out_ptr,  # int32 [B * S, TOPK_PAD]
        len_ptr,  # int32 [B * S]
        REQ_STRIDE,
        TABLE_WIDTH,
        N_BLOCKS,
        S,
        TOPK_PAD: tl.constexpr,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        t = b * S + s
        prefix_len = tl.load(prefix_len_ptr + b).to(tl.int32)
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        block_start = tl.maximum(end - S, 0)
        tail_end = tl.minimum(block_start + s + 1, end)
        tail_len = tl.maximum(tail_end - block_start, 0).to(tl.int32)
        copy_n = tl.minimum(prefix_len, TOPK_PAD)
        for j0 in range(0, copy_n, BLOCK):
            offs = j0 + tl.arange(0, BLOCK)
            ok = offs < copy_n
            val = tl.load(req_phys_ptr + b * REQ_STRIDE + offs, mask=ok, other=-1)
            tl.store(out_ptr + t * TOPK_PAD + offs, val, mask=ok)
        tail_room = tl.maximum(TOPK_PAD - copy_n, 0)
        tail_emit = tl.minimum(tail_len, tail_room)
        for j0 in range(0, tail_emit, BLOCK):
            offs = j0 + tl.arange(0, BLOCK)
            ok = offs < tail_emit
            pos = block_start + offs
            page = (pos // SEQ).to(tl.int32)
            in_page = pos - (pos // SEQ) * SEQ
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + page,
                mask=ok & (page < TABLE_WIDTH),
                other=-1,
            ).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(out_ptr + t * TOPK_PAD + copy_n + offs, phys, mask=ok)
        total_cnt = copy_n + tail_emit
        for j0 in range(total_cnt, TOPK_PAD, BLOCK):
            offs = j0 + tl.arange(0, BLOCK)
            ok = offs < TOPK_PAD
            tl.store(out_ptr + t * TOPK_PAD + offs, -1, mask=ok)
        tl.store(len_ptr + t, tl.maximum(total_cnt, 1))


def _launch_dfly_compact_p1(
    hist_c: torch.Tensor,
    ends_c: torch.Tensor,
    tbl_c: torch.Tensor,
    B: int,
    k_chunks: int,
    t_hist: int,
    n_blocks: int,
    S: int,
    dfly_window: int,
    hist_max: int,
    seq: int,
    stride_slots: int,
    device: torch.device,
):
    tmp_phys = torch.empty((B, k_chunks, 256), dtype=torch.int32, device=device)
    chunk_cnt = torch.empty((B, k_chunks), dtype=torch.int32, device=device)
    _hy4_dfly_reuse_paged_compact_p1_kernel[(B, k_chunks)](
        hist_c,
        ends_c,
        tbl_c,
        tmp_phys,
        chunk_cnt,
        t_hist,
        int(hist_c.stride(0)),
        int(tbl_c.shape[1]),
        int(n_blocks),
        S,
        int(dfly_window),
        hist_max,
        SEQ=int(seq),
        STRIDE_SLOTS=int(stride_slots),
        BLOCK=256,
        K_CHUNKS=k_chunks,
        num_warps=4,
    )
    return tmp_phys, chunk_cnt


def _compact_dfly_reuse_paged(
    hist_c: torch.Tensor,
    ends_c: torch.Tensor,
    tbl_c: torch.Tensor,
    history_indices: torch.Tensor,
    ends: torch.Tensor,
    table: torch.Tensor,
    B: int,
    S: int,
    t_hist: int,
    hist_max: int,
    k_chunks: int,
    has_win: bool,
    dfly_window: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    step_index_cache: Optional[Dict],
    comp_key,
    device: torch.device,
):
    comp = (
        step_index_cache[comp_key]
        if (
            step_index_cache is not None
            and comp_key is not None
            and comp_key in step_index_cache
        )
        else None
    )
    if comp is not None:
        return comp
    req_phys = torch.empty((B, hist_max), dtype=torch.int32, device=device)
    prefix_len = torch.empty((B,), dtype=torch.int32, device=device)
    if 2 <= k_chunks <= 32:
        tmp_phys, chunk_cnt = _launch_dfly_compact_p1(
            hist_c,
            ends_c,
            tbl_c,
            B,
            k_chunks,
            t_hist,
            n_blocks,
            S,
            dfly_window,
            hist_max,
            seq,
            stride_slots,
            device,
        )
        _hy4_dfly_reuse_paged_compact_p2_req_kernel[(B, k_chunks)](
            tmp_phys,
            chunk_cnt,
            ends_c,
            tbl_c,
            req_phys,
            prefix_len,
            int(tbl_c.shape[1]),
            int(n_blocks),
            hist_max,
            S,
            int(dfly_window),
            hist_max,
            SEQ=int(seq),
            STRIDE_SLOTS=int(stride_slots),
            BLOCK=256,
            K_CHUNKS=k_chunks,
            K_PAD=triton.next_power_of_2(k_chunks),
            HAS_WIN=has_win,
            num_warps=4,
        )
    else:
        _hy4_dfly_reuse_paged_compact_kernel[(B,)](
            hist_c,
            ends_c,
            tbl_c,
            req_phys,
            prefix_len,
            t_hist,
            int(hist_c.stride(0)),
            int(tbl_c.shape[1]),
            int(n_blocks),
            hist_max,
            S,
            int(dfly_window),
            hist_max,
            SEQ=int(seq),
            STRIDE_SLOTS=int(stride_slots),
            BLOCK=256,
            num_warps=4,
        )
    comp = (req_phys, prefix_len)
    if step_index_cache is not None and comp_key is not None:
        step_index_cache.setdefault("_keepalive", []).extend(
            [history_indices, ends, table]
        )
        step_index_cache[comp_key] = comp
    return comp


def direct_dfly_reuse_paged_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    table: torch.Tensor,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: torch.Tensor,
    q_len: int,
    history_indices: torch.Tensor,
    dfly_window: int,
    max_visible: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
):
    """Direct-paged DFly reuse FlashMLA over BF16 576 or FP8 656B KV pools."""
    if not _HAS_TRITON or not history_indices.is_cuda or not q_nope.is_cuda:
        return None
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    if (
        S != int(q_len)
        or S < 1
        or B < 1
        or max_visible < 1
        or history_indices.dim() != 2
        or int(history_indices.shape[0]) != B
        or rope_d != 64
        or kv_lora != 512
        or q_nope.stride(3) != 1
        or q_pe.stride(3) != 1
    ):
        return None
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    if is_nvfp4_kv_3d(kv_3d):
        if int(table.shape[1]) < 1 or int(kv_3d.shape[0]) <= 0:
            return None
        ends_l = ends.reshape(B).to(device=kv_3d.device, dtype=torch.long).clamp(min=0)
        max_table_toks = int(table.shape[1]) * int(seq)
        k_max = (
            max(1, max_table_toks)
            if torch.cuda.is_current_stream_capturing()
            else max(1, min(int(ends_l.max().item()), max_table_toks))
        )
        starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
        kv_bf, bf_tbl = _upconvert_nvfp4_kv_to_bf16(
            kv_3d, starts_u, ends_l, table, k_max, seq, stride_slots, n_blocks
        )
        return direct_dfly_reuse_paged_flash_mla(
            q_nope=q_nope,
            q_pe=q_pe,
            kc=kc,
            vc=vc,
            gate=gate,
            sink=sink,
            kv_3d=kv_bf,
            table=bf_tbl,
            seq=k_max,
            stride_slots=k_max,
            n_blocks=B,
            ends=ends_l,
            q_len=q_len,
            history_indices=history_indices,
            dfly_window=dfly_window,
            max_visible=max_visible,
            scale=scale,
            step_index_cache=None,
            q_pe_cos_sin=q_pe_cos_sin,
            return_fp8_ue8m0=return_fp8_ue8m0,
            sink_pad=sink_pad,
        )
    is_fp8_kv = kv_3d.dtype == torch.uint8
    if is_fp8_kv:
        if (
            int(kv_3d.dim()) != 3
            or int(kv_3d.shape[1]) != 1
            or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv_3d.shape[0]) <= 0
            or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
        ):
            return None
    elif kv_3d.dtype != torch.bfloat16 or int(kv_3d.shape[-1]) != 576:
        return None

    device = q_nope.device
    ends_c = ends.reshape(B).to(device=device, dtype=torch.long).contiguous()
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    hist_c = (
        history_indices
        if history_indices.dtype in (torch.int32, torch.int64)
        and history_indices.stride(1) == 1
        else history_indices.contiguous()
    )
    t_hist = int(hist_c.shape[1])
    hist_max = max(1, min(int(max_visible), max(t_hist, 1) + int(dfly_window)))

    comp_key = None
    if step_index_cache is not None:
        comp_key = (
            "dfly_reuse_paged_req",
            int(history_indices.data_ptr()),
            tuple(history_indices.shape),
            int(ends.data_ptr()),
            int(table.data_ptr()),
            tuple(table.shape),
            S,
            int(dfly_window),
            hist_max,
            int(seq),
            int(stride_slots),
            int(n_blocks),
        )

    # Check Head128 token-folded eligibility before compaction so NS=1 can fuse
    # Pass-2 compaction directly into (idx, slen) and bypass req_phys + split.
    fold_params = None
    if (
        not torch.is_grad_enabled()
        and H in (32, 64)
        and S >= 2
        and q_pe_cos_sin is not None
        and not (is_fp8_kv and B <= 4 and (hist_max + S) <= 4096)
    ):
        G = 128 // H
        NG = (S + G - 1) // G
        if NG < S:
            cs_info = _fold_q_cos_sin_params(q_pe_cos_sin, B, S, q_nope)
            native_sparse = _probe_unpatched_native_sparse() if not is_fp8_kv else None
            native_fp8 = (
                _probe_unpatched_native_fp8_with_kvcache() if is_fp8_kv else None
            )
            if cs_info is not None and (
                (is_fp8_kv and native_fp8 is not None)
                or (not is_fp8_kv and native_sparse is not None)
            ):
                ns = _choose_folded_split_kv(B * NG, hist_max, device=device)
                chunk = _pad_topk_128((hist_max + ns - 1) // ns)
                total_q_rows = B * ns * NG
                fp8_ok = (not is_fp8_kv) or (
                    total_q_rows <= _FP8_DECODE_MAX_Q_TOKENS
                    and kv_3d.view(-1, _HY_KV_FP8_ENTRY_BYTES).is_contiguous()
                    and (kv_3d.data_ptr() % 4) == 0
                )
                if total_q_rows * chunk <= _DIRECT_PAGED_WINDOW_MAX_ELEMS and fp8_ok:
                    fold_params = (
                        G,
                        NG,
                        cs_info,
                        native_sparse,
                        native_fp8,
                        ns,
                        chunk,
                        total_q_rows,
                    )

    k_chunks = triton.cdiv(max(t_hist, hist_max), 256)
    has_win = int(dfly_window) > 0

    if fold_params is not None:
        G, NG, cs_info, native_sparse, native_fp8, ns, chunk, total_q_rows = fold_params
        apply_rope, cos_t, sin_t, c_s0, c_s1 = cs_info
        use_fused_ns1 = ns == 1 and 2 <= k_chunks <= 32
        split_key = (
            (
                comp_key,
                "split_ns1" if use_fused_ns1 else "split",
                NG,
                ns,
                chunk,
                bool(is_fp8_kv),
            )
            if comp_key is not None
            else None
        )
        split_built = (
            step_index_cache[split_key]
            if (
                step_index_cache is not None
                and split_key is not None
                and split_key in step_index_cache
            )
            else None
        )
        if split_built is not None:
            if use_fused_ns1:
                idx, slen, prefix_len = split_built
            else:
                idx, slen = split_built
                _, prefix_len = _compact_dfly_reuse_paged(
                    hist_c,
                    ends_c,
                    tbl_c,
                    history_indices,
                    ends,
                    table,
                    B,
                    S,
                    t_hist,
                    hist_max,
                    k_chunks,
                    has_win,
                    dfly_window,
                    seq,
                    stride_slots,
                    n_blocks,
                    step_index_cache,
                    comp_key,
                    device,
                )
        elif use_fused_ns1:
            tmp_phys, chunk_cnt = _launch_dfly_compact_p1(
                hist_c,
                ends_c,
                tbl_c,
                B,
                k_chunks,
                t_hist,
                n_blocks,
                S,
                dfly_window,
                hist_max,
                seq,
                stride_slots,
                device,
            )
            idx = torch.empty(
                (total_q_rows, 1, chunk), dtype=torch.int32, device=device
            )
            slen = torch.empty((total_q_rows,), dtype=torch.int32, device=device)
            prefix_len = torch.empty((B,), dtype=torch.int32, device=device)
            _hy4_dfly_reuse_paged_compact_p2_ns1_kernel[(B, k_chunks)](
                tmp_phys,
                chunk_cnt,
                ends_c,
                tbl_c,
                idx,
                slen,
                prefix_len,
                int(tbl_c.shape[1]),
                int(n_blocks),
                S,
                int(dfly_window),
                hist_max,
                chunk,
                NG=NG,
                SEQ=int(seq),
                STRIDE_SLOTS=int(stride_slots),
                BLOCK=256,
                K_CHUNKS=k_chunks,
                K_PAD=triton.next_power_of_2(k_chunks),
                NEG1_WHEN_EMPTY=is_fp8_kv,
                HAS_WIN=has_win,
                num_warps=4,
            )
            if step_index_cache is not None and split_key is not None:
                step_index_cache.setdefault("_keepalive", []).extend(
                    [history_indices, ends, table]
                )
                step_index_cache[split_key] = (idx, slen, prefix_len)
        else:
            req_phys, prefix_len = _compact_dfly_reuse_paged(
                hist_c,
                ends_c,
                tbl_c,
                history_indices,
                ends,
                table,
                B,
                S,
                t_hist,
                hist_max,
                k_chunks,
                has_win,
                dfly_window,
                seq,
                stride_slots,
                n_blocks,
                step_index_cache,
                comp_key,
                device,
            )
            idx = torch.empty(
                (total_q_rows, 1, chunk), dtype=torch.int32, device=device
            )
            slen = torch.empty((total_q_rows,), dtype=torch.int32, device=device)
            _hy4_dfly_reuse_paged_split_kernel[(B, ns, triton.cdiv(chunk, 256))](
                req_phys,
                prefix_len,
                idx,
                slen,
                hist_max,
                chunk,
                NS=ns,
                NG=NG,
                BLOCK_J=256,
                NEG1_WHEN_EMPTY=is_fp8_kv,
                num_warps=4,
            )
            if step_index_cache is not None and split_key is not None:
                step_index_cache[split_key] = (idx, slen)

        return _run_dense_folded_core(
            q_nope=q_nope,
            q_pe=q_pe,
            kc=kc,
            vc=vc,
            gate=gate,
            sink=sink,
            kv_3d=kv_3d,
            tbl_c=tbl_c,
            ends_c=ends_c,
            prefix_len_ptr=prefix_len,
            has_prefix_len_ptr=True,
            idx=idx,
            slen=slen,
            scale=scale,
            B=B,
            S=S,
            H=H,
            nope=nope,
            v=v,
            G=G,
            NG=NG,
            ns=ns,
            chunk=chunk,
            seq=seq,
            stride_slots=stride_slots,
            n_blocks=n_blocks,
            apply_rope=apply_rope,
            cos_t=cos_t,
            sin_t=sin_t,
            c_s0=c_s0,
            c_s1=c_s1,
            native_fp8=native_fp8,
            native_sparse=native_sparse,
            step_index_cache=step_index_cache,
            return_fp8_ue8m0=return_fp8_ue8m0,
        )

    # Unfolded fallback (S == 1, missing deferred RoPE, or overflow guard).
    req_phys, prefix_len = _compact_dfly_reuse_paged(
        hist_c,
        ends_c,
        tbl_c,
        history_indices,
        ends,
        table,
        B,
        S,
        t_hist,
        hist_max,
        k_chunks,
        has_win,
        dfly_window,
        seq,
        stride_slots,
        n_blocks,
        step_index_cache,
        comp_key,
        device,
    )
    topk_pad = (
        choose_sparse_padded_topk(B * S, hist_max + S, is_fp8_kv=True)
        if is_fp8_kv
        else _pad_topk(hist_max + S)
    )
    T = B * S
    unfold_key = (comp_key, "unfolded", topk_pad) if comp_key is not None else None
    unfold_built = (
        step_index_cache[unfold_key]
        if (
            step_index_cache is not None
            and unfold_key is not None
            and unfold_key in step_index_cache
        )
        else None
    )
    if unfold_built is None:
        out_phys = torch.empty((T, topk_pad), dtype=torch.int32, device=device)
        out_lens = torch.empty((T,), dtype=torch.int32, device=device)
        _hy4_dfly_reuse_paged_unfolded_kernel[(B, S)](
            req_phys,
            prefix_len,
            ends_c,
            tbl_c,
            out_phys,
            out_lens,
            hist_max,
            int(tbl_c.shape[1]),
            int(n_blocks),
            S,
            TOPK_PAD=topk_pad,
            SEQ=int(seq),
            STRIDE_SLOTS=int(stride_slots),
            BLOCK=256,
            num_warps=4,
        )
        unfold_built = (out_phys.view(T, 1, topk_pad), out_lens)
        if step_index_cache is not None and unfold_key is not None:
            step_index_cache[unfold_key] = unfold_built
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        latent_full=dummy_lat,
        rope_full=dummy_rope,
        kv_lens=ends_c,
        q_len=S,
        window=None,
        scale=scale,
        indices_override=unfold_built,
        kv_override=kv_3d,
        step_index_cache=step_index_cache,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
        sink_pad=sink_pad,
        indices_neg1_padded=True,
    )
