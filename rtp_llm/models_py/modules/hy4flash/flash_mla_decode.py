"""Hy4-flash direct-paged FlashMLA absorbed-MLA & DFly adapters."""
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
from rtp_llm.models_py.utils import flash_mla_legacy as _fmla_legacy
from rtp_llm.models_py.modules.hy4flash import fused_kv_write as _fused_kv_write
from rtp_llm.models_py.modules.hy4flash import nvfp4_kv_kernels as _nvfp4_kv_kernels
from rtp_llm.models_py.modules.hy4flash import paged_kernels as _paged_kernels
from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (
    sigmoid_gate_mul_flash as _sigmoid_gate_mul_flash,
    sigmoid_gate_mul_flash_fp8_ue8m0 as _sigmoid_gate_mul_flash_fp8_ue8m0,)
from rtp_llm.models_py.utils.arch import is_sm90 as _is_sm90
_HY_KV_FP8_ENTRY_BYTES = 656
_HY_KV_NVFP4_ENTRY_BYTES = _nvfp4_kv_kernels.HY_KV_ENTRY_BYTES_NVFP4
_HY_KV_FP8_PAGE_SIZE = 64
_FP8_DECODE_MAX_Q_LEN = 16
_FP8_DECODE_MAX_Q_TOKENS = 4096
_FP8_SCHED_META_CACHE: OrderedDict = OrderedDict()
_FP8_SCHED_META_CACHE_MAX = 256
_FP8_SCHED_META_MAX_CACHE_ROWS = 4096
DECODE_MAX_Q_LEN = 8
PREFILL_MAX_Q_LEN = 512
_KERNEL_TOPK_MULTIPLE = 64
_KERNEL_TOPK_MIN = 128
def _pad_topk(width: int) -> int:
    """Round topk width up to a 64-multiple of at least 128 for FlashMLA."""
    return max(_KERNEL_TOPK_MIN, ((int(width) + _KERNEL_TOPK_MULTIPLE - 1) // _KERNEL_TOPK_MULTIPLE)
        * _KERNEL_TOPK_MULTIPLE,)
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
        idx = (device.index if device.index is not None else torch.cuda.current_device())
        return _get_sm_count_by_idx(int(idx))
    if torch.cuda.is_available():
        return _get_sm_count_by_idx(int(torch.cuda.current_device()))
    return 148
def _choose_folded_split_kv(t_eff: int, max_prefix: int, device: Optional[torch.device] = None) -> int:
    'Choose Split-KV count NS for Head128 token-folded dense causal decode.'
    if t_eff <= 0 or max_prefix < 256:
        return 1
    sm_count = _get_sm_count(device)
    wave_cap = max(1, sm_count // 2)
    return max(1, min(32, wave_cap // t_eff, max_prefix // 256))
_L2_PERSIST_CONFIGURED = False
def _ensure_l2_persist_configured() -> None:
    "Disable FlashMLA's per-call persisting-L2 cudaDeviceSetLimit GPU drain"
    global _L2_PERSIST_CONFIGURED
    if _L2_PERSIST_CONFIGURED:
        return
    try:
        from rtp_llm.models_py.modules.dsv41.fp8.attention import (_configure_flash_mla_l2_persist,)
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
            callable(obj) and obj.__module__.startswith(("flash_mla_legacy", "flash_mla"))
            for obj in objs
        ):
            return None
    except AttributeError:
        return None
    _ensure_l2_persist_configured()
    return objs
def _probe_unpatched_native_sparse():
    'Return ``native_sparse`` callable from legacy FlashMLA.'
    res = _probe_native_flash_mla_attrs("flash_mla_sparse_fwd")
    return res[0] if res is not None else None
def choose_sparse_padded_topk(T: int, topk: int, *, is_fp8_kv: bool = False) -> int:
    'Return the smallest 64-aligned topk width >= _pad_topk(topk) that'
    base = _pad_topk(topk)
    ns_pad = (_choose_fp8_split_kv(T, base, allow_pad=True) if is_fp8_kv
        else _choose_split_kv(T, base, allow_pad=True))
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
    'Return ``(flash_mla_with_kvcache, get_mla_metadata)`` from legacy FlashMLA.'
    return _probe_native_flash_mla_attrs("flash_mla_with_kvcache", "get_mla_metadata")
def can_use_fp8_kvcache_direct_paged(kv_3d: torch.Tensor, b: int, q_len: int) -> bool:
    'Gate for zero-conversion ``flash_mla_with_kvcache(is_fp8_kvcache=True)``'
    if torch.is_grad_enabled():
        return False
    if not kv_3d.is_cuda or torch.version.hip or not kv_3d.is_contiguous():
        return False
    if kv_3d.dtype != torch.uint8 or kv_3d.dim() != 3:
        return False
    if (int(kv_3d.shape[1]) != 1 or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES or int(kv_3d.shape[0]) <= 0
        or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0):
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
def _fp8_sched_meta(get_meta_fn, t_tokens: int, q_heads: int, topk: int, device: torch.device,
    topk_len: Optional[torch.Tensor], step_index_cache: Optional[Dict],):
    'Build or cache ``FlashMLASchedMeta`` for FP8 ``flash_mla_with_kvcache``.'
    sm90 = _is_sm90(device)
    capturing = torch.cuda.is_current_stream_capturing()
    if topk_len is None and int(t_tokens) <= _FP8_SCHED_META_MAX_CACHE_ROWS:
        dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
        key = (id(get_meta_fn), int(t_tokens), int(q_heads), int(topk), dev_idx,)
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
        meta, _ = get_meta_fn(cache_seqlens=None, num_q_tokens_per_head_k=int(t_tokens) * int(q_heads),
            topk=int(topk), num_heads_q=int(q_heads), num_heads_k=1, is_fp8_kvcache=True,)
        if not capturing:
            _FP8_SCHED_META_CACHE[key] = meta
            if len(_FP8_SCHED_META_CACHE) > _FP8_SCHED_META_CACHE_MAX:
                _FP8_SCHED_META_CACHE.popitem(last=False)
        return meta
    if topk_len is not None and step_index_cache is not None and not capturing:
        sched_cache = step_index_cache.setdefault("_fp8_sched_meta", {})
        key = ("fp8_meta", id(get_meta_fn), int(t_tokens), int(q_heads), int(topk), int(topk_len.data_ptr()),)
        meta = sched_cache[key] if key in sched_cache else None
        if meta is None:
            meta, _ = get_meta_fn(cache_seqlens=None, num_q_tokens_per_head_k=int(t_tokens) * int(q_heads),
                topk=int(topk), num_heads_q=int(q_heads), num_heads_k=1, is_fp8_kvcache=True,)
            step_index_cache.setdefault("_keepalive", []).append(topk_len)
            sched_cache[key] = meta
        return meta
    meta, _ = get_meta_fn(cache_seqlens=None, num_q_tokens_per_head_k=int(t_tokens) * int(q_heads), topk=int(topk),
        num_heads_q=int(q_heads), num_heads_k=1, is_fp8_kvcache=True,)
    return meta
def is_nvfp4_kv_3d(kv_3d: Optional[torch.Tensor]) -> bool:
    """Whether ``kv_3d`` is a ``[total_slots, 1, 432]`` uint8 NVFP4 KV pool view."""
    return (kv_3d is not None and kv_3d.dtype == torch.uint8 and kv_3d.dim() == 3 and int(kv_3d.shape[1]) == 1
        and int(kv_3d.shape[2]) == _HY_KV_NVFP4_ENTRY_BYTES)
def _upconvert_packed_kv_to_bf16(kv_3d: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, table: torch.Tensor,
    k_max: int, seq: int, stride_slots: int, n_blocks: int, entry_bytes: int,) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize active packed KV rows into a contiguous BF16 view ``[B * k_max, 1, 576]``."""
    b = int(table.shape[0])
    kv_bf = _paged_kernels.paged_read(kv_3d.reshape(-1), starts, ends, table, int(k_max), int(seq),
        int(stride_slots) * entry_bytes, int(table.shape[1]), int(n_blocks), entry_bytes, None, validate=False,)
    bf_tbl = torch.arange(b, dtype=torch.int32, device=kv_3d.device).unsqueeze(1)
    return kv_bf.view(b * int(k_max), 1, 576), bf_tbl
def _upconvert_fp8_kv_to_bf16(kv_3d: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, table: torch.Tensor,
    k_max: int, seq: int, stride_slots: int, n_blocks: int,) -> Tuple[torch.Tensor, torch.Tensor]:
    return _upconvert_packed_kv_to_bf16(
        kv_3d, starts, ends, table, k_max, seq, stride_slots, n_blocks, _HY_KV_FP8_ENTRY_BYTES)
def _upconvert_nvfp4_kv_to_bf16(kv_3d: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, table: torch.Tensor,
    k_max: int, seq: int, stride_slots: int, n_blocks: int,) -> Tuple[torch.Tensor, torch.Tensor]:
    return _upconvert_packed_kv_to_bf16(
        kv_3d, starts, ends, table, k_max, seq, stride_slots, n_blocks, _HY_KV_NVFP4_ENTRY_BYTES)
def _choose_split_kv(T: int, topk: int, *, allow_pad: bool = False) -> int:
    'Choose Split-KV count NS in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32} for SM103'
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
            if score < best_score - 1e-6 or (abs(score - best_score) <= 1e-6 and waves < best_waves):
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
    'SM103 Split-KV heuristic tailored for FP8 656B ``flash_mla_with_kvcache``.'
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
    def _hy4_q_rope_split_pack_kernel(qn_ptr, qp_ptr, cos_ptr, sin_ptr, tlen_ptr, qout_ptr, slen_ptr, S, qn_sT, qn_sH,
        qp_sB, qp_sS, qp_sH, c_s0, c_s1, CHUNK, H: tl.constexpr, Q_HEADS: tl.constexpr, NS: tl.constexpr,
        NS_PAD: tl.constexpr, APPLY_ROPE: tl.constexpr, PAD_HEADS: tl.constexpr, HAS_TLEN: tl.constexpr,
        BH: tl.constexpr,):
        'One-launch Q-RoPE + Split-KV Q broadcast + head zero-pad + split'
        t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        b = t // S
        s = t % S
        offs_h = hb * BH + tl.arange(0, BH)
        h_ok = offs_h < H
        offs_d = tl.arange(0, 512)
        qn = tl.load(qn_ptr + t * qn_sT + offs_h[:, None] * qn_sH + offs_d[None, :], mask=h_ok[:, None], other=0.0,)
        offs_r = tl.arange(0, 64)
        qp = tl.load(qp_ptr + b * qp_sB + s * qp_sS + offs_h[:, None] * qp_sH + offs_r[None, :], mask=h_ok[:, None],
            other=0.0,)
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
                    tl.store(qout_ptr + dst + offs_d[None, :], z512, mask=hp_ok[:, None])
                    tl.store(qout_ptr + dst + 512 + offs_r[None, :], z64, mask=hp_ok[:, None])
        if HAS_TLEN:
            if hb == 0:
                tlen = tl.load(tlen_ptr + t)
                offs_s = tl.arange(0, NS_PAD)
                smask = offs_s < NS
                slen = tl.minimum(tl.maximum(tlen - offs_s * CHUNK, 0), CHUNK)
                tl.store(slen_ptr + t * NS + offs_s, slen, mask=smask)
    @triton.jit
    def _hy4_splitkv_lse_sink_combine_kernel(out_ptr, lse_ptr, sink_ptr, tlen_ptr, out_ht_ptr, T, o_sT, o_sH, l_sT,
        l_sH, CHUNK, H: tl.constexpr, NS: tl.constexpr, NS_PAD: tl.constexpr, HAS_TLEN: tl.constexpr,
        BH: tl.constexpr,):
        'One-pass Split-KV LSE + attn_sink combine kernel writing contiguous'
        t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        offs_h = hb * BH + tl.arange(0, BH)
        h_ok = offs_h < H
        offs_s = tl.arange(0, NS_PAD)
        s_in = offs_s < NS
        sink_h = tl.load(sink_ptr + offs_h, mask=h_ok, other=float("-inf")).to(tl.float32)
        lse = tl.load(lse_ptr + (t * NS + offs_s[None, :]) * l_sT + offs_h[:, None] * l_sH,
            mask=h_ok[:, None] & s_in[None, :], other=float("-inf"),).to(tl.float32)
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
                o_si = tl.load(out_ptr + (t * NS + si) * o_sT + offs_h[:, None] * o_sH + offs_d[None, :],
                    mask=w_pos[:, None], other=0.0,).to(tl.float32)
                acc += w_si[:, None] * o_si
        tl.store(out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :], acc.to(tl.bfloat16),
            mask=h_ok[:, None],)
def _q_rope_split_pack(q_nope_abs: torch.Tensor, q_pe: torch.Tensor, *, q_pe_cos_sin=None, q_heads: int, ns: int,
    chunk: int, topk_length: Optional[torch.Tensor] = None,) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not _HAS_TRITON or torch.is_grad_enabled() or not q_nope_abs.is_cuda:
        return None
    B, S, H, rope_d = (int(x) for x in q_pe.shape)
    T = B * S
    if (T <= 0 or ns < 2 or ns > 32 or rope_d != 64 or int(q_nope_abs.shape[0]) != T or int(q_nope_abs.shape[1]) != H
        or int(q_nope_abs.shape[2]) != 512 or q_nope_abs.stride(2) != 1 or q_pe.stride(3) != 1 or q_heads < H):
        return None
    apply_rope = q_pe_cos_sin is not None
    if apply_rope:
        cos, sin = q_pe_cos_sin
        if (not cos.is_cuda or not sin.is_cuda or cos.dtype != torch.float32 or sin.dtype != torch.float32
            or cos.dim() != 3 or cos.shape[0] not in (1, B) or tuple(cos.shape[1:]) != (S, 64)
            or tuple(sin.shape) != tuple(cos.shape) or cos.stride() != sin.stride() or cos.stride(2) != 1):
            return None
        c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
        c_s1 = int(cos.stride(1))
    else:
        cos = q_nope_abs
        sin = q_nope_abs
        c_s0 = 0
        c_s1 = 0
    q_out = torch.empty((T * ns, q_heads, 576), dtype=torch.bfloat16, device=q_nope_abs.device)
    has_tlen = topk_length is not None
    if has_tlen:
        tlen_c = (topk_length.reshape(T).to(device=q_nope_abs.device, dtype=torch.int32).contiguous())
        split_len = torch.empty((T * ns,), dtype=torch.int32, device=q_nope_abs.device)
    else:
        tlen_c = q_out
        split_len = None
    ns_pad = triton.next_power_of_2(ns)
    bh = 4
    _hy4_q_rope_split_pack_kernel[(T, triton.cdiv(H, bh))](q_nope_abs, q_pe, cos, sin, tlen_c, q_out,
        split_len if has_tlen else q_out, S, int(q_nope_abs.stride(0)), int(q_nope_abs.stride(1)),
        int(q_pe.stride(0)), int(q_pe.stride(1)), int(q_pe.stride(2)), c_s0, c_s1, int(chunk), H=H, Q_HEADS=q_heads,
        NS=ns, NS_PAD=ns_pad, APPLY_ROPE=apply_rope, PAD_HEADS=(q_heads > H), HAS_TLEN=has_tlen, BH=bh, num_warps=4,
        enable_fp_fusion=False,)
    return q_out, (split_len if has_tlen else topk_length)
def _splitkv_lse_sink_combine(attn_latent: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor,
    topk_length: Optional[torch.Tensor], T: int, H: int, ns: int, chunk: int,) -> Optional[torch.Tensor]:
    """Combine Split-KV outputs + LSE + attn_sink -> contiguous ``[H, T, 512]``."""
    if not _HAS_TRITON or torch.is_grad_enabled() or not attn_latent.is_cuda:
        return None
    if (T <= 0 or ns < 2 or ns > 32 or attn_latent.dtype != torch.bfloat16 or attn_latent.dim() != 3
        or int(attn_latent.shape[0]) != T * ns or int(attn_latent.shape[1]) < H or int(attn_latent.shape[2]) != 512
        or attn_latent.stride(2) != 1 or lse.dim() != 2 or int(lse.shape[0]) != T * ns or int(lse.shape[1]) < H
        or int(sink.numel()) != H):
        return None
    has_tlen = topk_length is not None
    tlen_c = (topk_length.reshape(T).to(device=attn_latent.device, dtype=torch.int32).contiguous() if has_tlen
        else attn_latent)
    out_ht = torch.empty((H, T, 512), dtype=torch.bfloat16, device=attn_latent.device)
    ns_pad = triton.next_power_of_2(ns)
    bh = 4
    _hy4_splitkv_lse_sink_combine_kernel[(T, triton.cdiv(H, bh))](attn_latent, lse, sink, tlen_c, out_ht, T,
        int(attn_latent.stride(0)), int(attn_latent.stride(1)), int(lse.stride(0)), int(lse.stride(1)), int(chunk),
        H=H, NS=ns, NS_PAD=ns_pad, HAS_TLEN=has_tlen, BH=bh, num_warps=4,)
    return out_ht
_NATIVE_CACHE: Dict[str, bool] = {}
_SM_OK_CACHE: Dict[int, bool] = {}
_SINK_PAD_CACHE: Dict[Tuple[int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
def _get_sink_pad(sink: torch.Tensor, h: int, kernel_heads: int) -> torch.Tensor:
    if sink.is_cuda and torch.cuda.is_current_stream_capturing():
        return torch.nn.functional.pad(sink, (0, kernel_heads - h), value=float("inf"))
    try:
        version = int(sink._version)
    except RuntimeError:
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
    def _hy4_zero_pad_heads_kernel(q_ptr, T, H, Q_HEADS, D, BLOCK: tl.constexpr,):
        'Zero only padded tail heads ``q[:, H:Q_HEADS, :]`` in 1 launch'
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
    if (_HAS_TRITON and q_abs.is_cuda and q_abs.dtype == torch.bfloat16 and not torch.is_grad_enabled()):
        T = int(q_abs.shape[0])
        D = int(q_abs.shape[2])
        total = T * (q_heads - h) * D
        if total > 0:
            block = 1024
            _hy4_zero_pad_heads_kernel[(triton.cdiv(total, block),)](q_abs, T, h, q_heads, D, BLOCK=block, num_warps=4
                )
        return
    q_abs[:, h:, :].zero_()
def _native_available() -> bool:
    'Per-call wheel probe; only positive results are cached.'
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
    "Wheel cubin coverage: sm_100-family + sm_90a (the pinned wheel's"
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SM_OK_CACHE:
        try:
            _SM_OK_CACHE[index] = torch.cuda.get_device_capability(index)[0] >= 9
        except (RuntimeError, ValueError):  # pragma: no cover - device vanished
            _SM_OK_CACHE[index] = False
    return _SM_OK_CACHE[index]
def _gate_miss_reason(*, q_nope: torch.Tensor, latent_full: torch.Tensor, rope_full: torch.Tensor, sink: torch.Tensor,
    window: Optional[int],) -> Optional[str]:
    'Geometry + environment gate. A miss reason means the caller keeps'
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
def can_use_flash_mla(q_nope: torch.Tensor, sink: torch.Tensor, kv_lora: int, rope_d: int,
    window: Optional[int] = None,) -> bool:
    'Cheap pre-read eligibility check matching ``_gate_miss_reason`` so'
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
def _validate_shapes(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, latent_full: torch.Tensor, rope_full: torch.Tensor, kv_lens: torch.Tensor,
    q_len: int,) -> Tuple[int, int, int, int, int, int, int, int]:
    'Structural wiring check (post-gate): every mismatch raises'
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
        raise _shape_error(f"rope_full {tuple(rope_full.shape)} != {(B, width, rope_d)}")
    if int(q_len) != S:
        raise _shape_error(f"q_len {q_len} != hidden seq len {S}")
    if kv_lens.numel() != B:
        raise _shape_error(f"kv_lens numel {kv_lens.numel()} != batch {B}")
    if width < 1:
        raise _shape_error("empty window read frame")
    return B, S, H, nope, kv_lora, rope_d, width, v
def _resolve_active_sink(sink: torch.Tensor, sink_pad: Optional[torch.Tensor], use_pre_pad: bool, heads: int,
    kernel_heads: int,) -> torch.Tensor:
    if not use_pre_pad:
        return sink
    if (sink_pad is not None and sink_pad.device == sink.device and sink_pad.dtype == sink.dtype
        and tuple(sink_pad.shape) == (kernel_heads,)):
        return sink_pad
    return _get_sink_pad(sink, heads, kernel_heads)
def _flash_mla_decode(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, latent_full: torch.Tensor, rope_full: torch.Tensor, kv_lens: torch.Tensor,
    q_len: int, window: Optional[int], scale: float, indices_override=None, kv_override=None,
    step_index_cache: Optional[Dict] = None, q_pe_cos_sin=None, return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None, tok_is_real: Optional[torch.Tensor] = None,
    indices_neg1_padded: bool = False,) -> Optional[torch.Tensor]:
    'Shared core of both public entries (the full R1 sequence: gate ->'
    reason = _gate_miss_reason(q_nope=q_nope, latent_full=latent_full, rope_full=rope_full, sink=sink, window=window,)
    if reason is not None:
        return None
    B, S, H, nope, kv_lora, rope_d, width, v = _validate_shapes(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate,
        sink=sink, latent_full=latent_full, rope_full=rope_full, kv_lens=kv_lens, q_len=q_len,)
    T = B * S
    if kv_override is None or indices_override is None:
        return None
    kv = kv_override
    indices, topk_length = indices_override
    is_fp8_kv = kv.dtype == torch.uint8
    kernel_heads = ((H + 63) // 64) * 64
    if is_fp8_kv:
        if (int(kv.dim()) != 3 or int(kv.shape[1]) != 1 or int(kv.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv.shape[0]) <= 0 or (int(kv.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
            or not (1 <= S <= _FP8_DECODE_MAX_Q_LEN) or T > _FP8_DECODE_MAX_Q_TOKENS):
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
    if q_nope.stride(3) == 1 and (B == 1 or q_nope.stride(0) == S * q_nope.stride(1)):
        q_nope_3d = q_nope.view(T, H, nope)
    else:
        q_nope_3d = q_nope.reshape(T, H, nope)
    fused_split_q = None
    if ns > 1:
        q_nope_abs = torch.empty((T, H, kv_lora), dtype=q_nope.dtype, device=q_nope.device)
        torch.bmm(q_nope_3d.transpose(0, 1), kc, out=q_nope_abs.transpose(0, 1))
        q_tlen = (None if (is_fp8_kv and indices_neg1_padded and not _is_sm90(q_nope.device)) else topk_length)
        fused_split_q = _q_rope_split_pack(q_nope_abs, q_pe, q_pe_cos_sin=q_pe_cos_sin, q_heads=q_heads, ns=ns,
            chunk=chunk, topk_length=q_tlen,)
    if fused_split_q is not None:
        q_abs, active_topk_len = fused_split_q
    else:
        ns = 1
        chunk = topk_width
        active_topk_len = topk_length
        q_abs = torch.empty((T, q_heads, kv_lora + rope_d), dtype=q_nope.dtype, device=q_nope.device)
        q_abs_view = q_abs[:, :H, :] if _use_pre_pad else q_abs
        out_nope = q_abs_view[..., :kv_lora].transpose(0, 1)
        torch.bmm(q_nope_3d.transpose(0, 1), kc, out=out_nope)
        pad_zeroed = not _use_pre_pad
        if q_pe_cos_sin is not None:
            q_cos, q_sin = q_pe_cos_sin
            if _fused_kv_write.fused_q_rope_into(q_pe, q_cos, q_sin, q_abs_view[..., kv_lora:],
                zero_pad_tensor=q_abs if _use_pre_pad else None,):
                pad_zeroed = True
            else:
                from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope
                q_pe_r, _ = apply_hy4_rope(q_pe, q_pe.new_empty(B, S, 0, rope_d), q_cos, q_sin)
                q_abs_view[..., kv_lora:] = q_pe_r.reshape(T, H, rope_d)
        else:
            q_abs_view[..., kv_lora:] = q_pe.reshape(T, H, rope_d)
        if not pad_zeroed:
            _zero_pad_heads(q_abs, H, q_heads)
    active_indices = (indices.contiguous().view(T * ns, 1, chunk) if ns > 1 else indices)
    try:
        if is_fp8_kv:
            active_sink = _resolve_active_sink(sink, sink_pad, _use_pre_pad, H, kernel_heads)
            num_pages = int(kv.shape[0]) // _HY_KV_FP8_PAGE_SIZE
            k_cache = kv.view(num_pages, _HY_KV_FP8_PAGE_SIZE, 1, _HY_KV_FP8_ENTRY_BYTES).view(torch.float8_e4m3fn)
            fp8_tlen = (None if (_is_sm90(q_abs.device) or indices_neg1_padded) else active_topk_len)
            fp8_meta = _fp8_sched_meta(_native_get_meta, int(q_abs.shape[0]), q_heads, int(active_indices.shape[-1]),
                q_abs.device, fp8_tlen, step_index_cache,)
            attn_raw_4d, lse_raw = _native_with_kvcache(q=q_abs.unsqueeze(1), k_cache=k_cache, block_table=None,
                cache_seqlens=None, head_dim_v=kv_lora, tile_scheduler_metadata=fp8_meta, num_splits=None,
                softmax_scale=scale, causal=False, is_fp8_kvcache=True, indices=active_indices,
                attn_sink=None if ns > 1 else active_sink, topk_length=fp8_tlen,)
            attn_latent_raw = attn_raw_4d.squeeze(1)
            lse_raw = lse_raw.squeeze(-1) if lse_raw.dim() == 3 else lse_raw
            _max_logits = None
        elif _wrapper_unpatched and _is_real_native:
            if ns > 1:
                attn_latent_raw, _max_logits, lse_raw = _native_sparse(q_abs, kv, active_indices, scale, d_v=kv_lora,
                    attn_sink=None, topk_length=active_topk_len,)
            else:
                active_sink = _resolve_active_sink(sink, sink_pad, _use_pre_pad, H, kernel_heads)
                attn_latent_raw, _max_logits, lse_raw = _native_sparse(q_abs, kv, active_indices, scale, d_v=kv_lora,
                    attn_sink=active_sink, topk_length=active_topk_len,)
        else:
            attn_latent_raw, _max_logits, lse_raw = flash_mla_sparse_fwd(q_abs, kv, active_indices, scale,
                d_v=kv_lora, attn_sink=None if ns > 1 else sink, topk_length=active_topk_len,)
    except RuntimeError as error:
        tl_shape = tuple(active_topk_len.shape) if active_topk_len is not None else None
        raise RuntimeError("HY4_FLASH_MLA_KERNEL: flash_mla failed "
            f"fp8_kv={is_fp8_kv} q={tuple(q_abs.shape)} kv={tuple(kv.shape)} "
            f"indices={tuple(active_indices.shape)} topk_length={tl_shape} " f"ns={ns} cause={error}") from error
    if ns > 1:
        attn_ht = _splitkv_lse_sink_combine(attn_latent_raw, lse_raw, sink, topk_length, T, H, ns, chunk,)
        if attn_ht is None:
            raise RuntimeError(f"HY4_FLASH_MLA_SPLITKV: combine declined for T={T} H={H} ns={ns}")
    else:
        attn_latent = (attn_latent_raw[:, :H, :] if int(attn_latent_raw.shape[1]) != H else attn_latent_raw)
        attn_lat_3d = (attn_latent if attn_latent.dim() == 3 and tuple(attn_latent.shape) == (T, H, kv_lora)
            else attn_latent.reshape(T, H, kv_lora))
        attn_ht = attn_lat_3d.transpose(0, 1)
    attn_hv = torch.bmm(attn_ht, vc.transpose(1, 2))
    if tok_is_real is not None:
        real_mask = tok_is_real.reshape(T).to(device=attn_hv.device, dtype=attn_hv.dtype)
        attn_hv = attn_hv * real_mask.view(1, T, 1)
    if return_fp8_ue8m0:
        fp8_pair = _sigmoid_gate_mul_flash_fp8_ue8m0(attn_hv, gate.reshape(B, S, H * v), B, S, allow_large_t=(H >= 16)
            )
        if fp8_pair is not None:
            return fp8_pair
    gated = _sigmoid_gate_mul_flash(attn_hv, gate.reshape(B, S, H * v), B, S)
    if gated is not None:
        return gated
    attn_v = attn_hv.transpose(0, 1).reshape(T, H, v)
    attn_v = attn_v * torch.sigmoid(gate).reshape(T, H, v)
    return attn_v.reshape(B, S, H * v)
if _HAS_TRITON:
    @triton.jit(do_not_specialize=["S", "RAW_TOPK", "PADDED_TOPK", "WIDTH_LIMIT", "TABLE_WIDTH", "N_BLOCKS",])
    def _hy4_topk_to_phys_slots_kernel(topk_ptr, lens_ptr, table_ptr, out_idx_ptr, out_len_ptr, S, RAW_TOPK,
        PADDED_TOPK, WIDTH_LIMIT, TABLE_WIDTH, N_BLOCKS, SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr,
        COMPUTE_LEN: tl.constexpr, BLOCK_J: tl.constexpr, NEG1_TAIL: tl.constexpr = False,):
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
            tlen = tl.minimum(tl.maximum(tl.load(out_len_ptr + t), 0), RAW_TOPK).to(tl.int32)
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        j_pad = offs_j < PADDED_TOPK
        j_raw = offs_j < RAW_TOPK
        slot = tl.load(topk_ptr + t * RAW_TOPK + offs_j, mask=j_raw, other=-1).to(tl.int64)
        if NEG1_TAIL:
            slot_ok = j_raw & (offs_j < tlen) & (slot >= 0) & (slot < bound)
        else:
            slot_ok = j_raw & (slot >= 0) & (slot < bound)
        safe_slot = tl.where(slot_ok, slot, 0)
        page = (safe_slot // SEQ).to(tl.int32)
        in_page = safe_slot - (safe_slot // SEQ) * SEQ
        page_ok = slot_ok & (page < TABLE_WIDTH)
        bid = tl.load(table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1), mask=page_ok, other=-1,)
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(out_idx_ptr + t * PADDED_TOPK + offs_j, tl.where(ok, phys, -1), mask=j_pad,)
    @triton.jit(do_not_specialize=["S", "PADDED_TOPK", "WINDOW", "TABLE_WIDTH", "N_BLOCKS",])
    def _hy4_window_to_phys_slots_kernel(ends_ptr, q_pos_ptr, table_ptr, out_idx_ptr, out_len_ptr, S, PADDED_TOPK,
        WINDOW, TABLE_WIDTH, N_BLOCKS, SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_Q_POS: tl.constexpr, BLOCK_J: tl.constexpr,):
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
        bid = tl.load(table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1), mask=page_ok, other=-1,)
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(out_idx_ptr + t * PADDED_TOPK + offs_j, tl.where(ok, phys, -1), mask=j_pad,)
    @triton.jit(do_not_specialize=["PADDED_TOPK", "WINDOW", "TABLE_WIDTH", "N_BLOCKS",])
    def _hy4_ragged_window_to_phys_slots_kernel(ends_ptr, tok_req_id_ptr, tok_q_pos_ptr, tok_is_real_ptr, table_ptr,
        out_idx_ptr, out_len_ptr, PADDED_TOPK, WINDOW, TABLE_WIDTH, N_BLOCKS, SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr, HAS_WINDOW: tl.constexpr, HAS_IS_REAL: tl.constexpr, BLOCK_J: tl.constexpr,):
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
        bid = tl.load(table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1), mask=page_ok, other=-1,)
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
        tl.store(out_idx_ptr + t * PADDED_TOPK + offs_j, tl.where(ok, phys, -1), mask=j_pad,)
def _translate_topk_to_phys_slots(topk_indices: torch.Tensor, kv_lens: torch.Tensor, table: torch.Tensor, seq: int,
    stride_slots: int, n_blocks: int, width_limit: int, topk_length_in: Optional[torch.Tensor] = None,
    step_index_cache: Optional[Dict] = None, is_fp8_kv: bool = False,) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_TRITON or not topk_indices.is_cuda or topk_indices.dtype != torch.int32:
        return None
    B, S, raw_topk = (int(x) for x in topk_indices.shape)
    if raw_topk < 1:
        return None
    padded_topk = (choose_sparse_padded_topk(B * S, raw_topk, is_fp8_kv=True) if is_fp8_kv else _pad_topk(raw_topk))
    topk_cache = (step_index_cache.setdefault("_phys_topk", {}) if step_index_cache is not None else None)
    if topk_cache is not None:
        ckey = ("phys_topk", topk_indices.data_ptr(), tuple(topk_indices.shape), table.data_ptr(), tuple(table.shape),
            kv_lens.data_ptr(), topk_length_in.data_ptr() if topk_length_in is not None else 0, S, seq, stride_slots,
            n_blocks, padded_topk, width_limit, bool(is_fp8_kv),)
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
        out_len = (topk_length_in.reshape(T).to(device=device, dtype=torch.int32).contiguous())
    BLOCK_J = 256
    _hy4_topk_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](tk_c, lens_c, tbl_c, out_idx, out_len, S,
        raw_topk, padded_topk, width_limit, int(tbl_c.shape[1]), n_blocks, SEQ=seq, STRIDE_SLOTS=stride_slots,
        COMPUTE_LEN=compute_len, BLOCK_J=BLOCK_J, NEG1_TAIL=bool(is_fp8_kv), num_warps=4,)
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if topk_cache is not None:
        refs = [topk_indices, table, kv_lens]
        if topk_length_in is not None:
            refs.append(topk_length_in)
        topk_cache.setdefault("_keepalive", []).extend(refs)
        topk_cache[ckey] = res
    return res
def _build_window_phys_slots(ends: torch.Tensor, table: torch.Tensor, q_len: int, window: Optional[int],
    max_width: int, seq: int, stride_slots: int, n_blocks: int, step_index_cache: Optional[Dict] = None,
    q_positions: Optional[torch.Tensor] = None, is_fp8_kv: bool = False,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_TRITON or not ends.is_cuda or max_width < 1:
        return None
    B = int(ends.numel())
    T = B * int(q_len)
    if is_fp8_kv:
        padded_topk = choose_sparse_padded_topk(T, max_width, is_fp8_kv=True)
    else:
        padded_topk = _pad_topk(max_width)
        ns_pad = _choose_split_kv(T, padded_topk, allow_pad=True)
        if ns_pad > 1:
            padded_topk = ns_pad * _pad_topk((max_width + ns_pad - 1) // ns_pad)
    if step_index_cache is not None:
        ckey = ("phys_win", ends.data_ptr(), q_positions.data_ptr() if q_positions is not None else 0,
            table.data_ptr(), tuple(table.shape), q_len, window, padded_topk, seq, stride_slots, n_blocks,
            bool(is_fp8_kv),)
        hit = step_index_cache[ckey] if ckey in step_index_cache else None
        if hit is not None:
            return hit
    device = ends.device
    ends_c = ends.reshape(B).to(device=device, dtype=torch.long).contiguous()
    has_q_pos = q_positions is not None
    if has_q_pos:
        q_pos_c = q_positions.reshape(T).to(device=device, dtype=torch.long).contiguous()
    else:
        q_pos_c = ends_c
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    out_idx = torch.empty((T, padded_topk), dtype=torch.int32, device=device)
    out_len = torch.empty((T,), dtype=torch.int32, device=device)
    BLOCK_J = 256
    _hy4_window_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](ends_c, q_pos_c, tbl_c, out_idx, out_len,
        q_len, padded_topk, int(window) if window is not None else 0, int(tbl_c.shape[1]), n_blocks, SEQ=seq,
        STRIDE_SLOTS=stride_slots, HAS_WINDOW=window is not None, HAS_Q_POS=has_q_pos, BLOCK_J=BLOCK_J, num_warps=4,)
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if step_index_cache is not None:
        refs = [ends, table]
        if q_positions is not None:
            refs.append(q_positions)
        step_index_cache.setdefault("_keepalive", []).extend(refs)
        step_index_cache[ckey] = res
    return res
def _build_ragged_window_phys_slots(ends: torch.Tensor, tok_req_id: torch.Tensor, tok_q_pos: torch.Tensor,
    table: torch.Tensor, q_len: int, window: Optional[int], max_width: int, seq: int, stride_slots: int,
    n_blocks: int, step_index_cache: Optional[Dict] = None, tok_is_real: Optional[torch.Tensor] = None,
    is_fp8_kv: bool = False,) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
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
        ckey = ("phys_win_ragged", ends.data_ptr(), tok_req_id.data_ptr(), tok_q_pos.data_ptr(),
            tok_is_real.data_ptr() if tok_is_real is not None else 0, table.data_ptr(), tuple(table.shape), T, window,
            padded_topk, seq, stride_slots, n_blocks, bool(is_fp8_kv),)
        hit = step_index_cache[ckey] if ckey in step_index_cache else None
        if hit is not None:
            return hit
    device = ends.device
    ends_c = ends.reshape(-1).to(device=device, dtype=torch.long).contiguous()
    req_id_c = tok_req_id.reshape(T).to(device=device, dtype=torch.int32).contiguous()
    q_pos_c = tok_q_pos.reshape(T).to(device=device, dtype=torch.long).contiguous()
    has_is_real = tok_is_real is not None
    if has_is_real:
        is_real_c = tok_is_real.reshape(T).to(device=device, dtype=torch.uint8).contiguous()
    else:
        is_real_c = req_id_c
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    out_idx = torch.empty((T, padded_topk), dtype=torch.int32, device=device)
    out_len = torch.empty((T,), dtype=torch.int32, device=device)
    BLOCK_J = 256
    _hy4_ragged_window_to_phys_slots_kernel[(T, triton.cdiv(padded_topk, BLOCK_J))](ends_c, req_id_c, q_pos_c,
        is_real_c, tbl_c, out_idx, out_len, padded_topk, int(window) if window is not None else 0,
        int(tbl_c.shape[1]), n_blocks, SEQ=seq, STRIDE_SLOTS=stride_slots, HAS_WINDOW=window is not None,
        HAS_IS_REAL=has_is_real, BLOCK_J=BLOCK_J, num_warps=4,)
    res = (out_idx.view(T, 1, padded_topk), out_len)
    if step_index_cache is not None:
        refs = [ends, tok_req_id, tok_q_pos, table]
        if tok_is_real is not None:
            refs.append(tok_is_real)
        step_index_cache.setdefault("_keepalive", []).extend(refs)
        step_index_cache[ckey] = res
    return res
def direct_paged_topk_flash_mla(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, table: torch.Tensor, seq: int, stride_slots: int,
    n_blocks: int, kv_lens: torch.Tensor, topk_indices: Optional[torch.Tensor], scale: float, width_limit: int,
    topk_length: Optional[torch.Tensor] = None, step_index_cache: Optional[Dict] = None, q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False, sink_pad: Optional[torch.Tensor] = None,
    pre_phys_indices: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, tok_is_real: Optional[torch.Tensor] = None,
    ):
    'Zero-copy direct-paged sparse DSA FlashMLA: reads directly from the'
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    if (kv_3d.dtype not in (torch.bfloat16, torch.uint8) or not kv_3d.is_cuda or not kv_3d.is_contiguous()):
        return None
    is_nvfp4_kv = is_nvfp4_kv_3d(kv_3d)
    if (kv_3d.dtype == torch.uint8 and not is_nvfp4_kv and (kv_3d.dim() != 3 or int(kv_3d.shape[1]) != 1
        or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES)):
        return None
    B, S = int(q_nope.shape[0]), int(q_nope.shape[1])
    if (kv_3d.dtype == torch.uint8 and not is_nvfp4_kv and not can_use_fp8_kvcache_direct_paged(kv_3d, B, S)):
        if topk_indices is None or int(width_limit) < 1:
            return None
        starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
        ends_u = (kv_lens.reshape(-1).to(device=kv_3d.device, dtype=torch.long).clamp(min=0, max=int(width_limit)))
        kv_bf, bf_tbl = _upconvert_fp8_kv_to_bf16(
            kv_3d, starts_u, ends_u, table, int(width_limit), seq, stride_slots, n_blocks)
        return direct_paged_topk_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, kv_3d=kv_bf,
            table=bf_tbl, seq=int(width_limit), stride_slots=int(width_limit), n_blocks=B, kv_lens=kv_lens,
            topk_indices=topk_indices, scale=scale, width_limit=width_limit, topk_length=topk_length,
            step_index_cache=None, q_pe_cos_sin=q_pe_cos_sin, return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad,
            tok_is_real=tok_is_real,)
    if (is_nvfp4_kv and pre_phys_indices is None and topk_indices is not None
        and int(topk_indices.shape[2]) >= 1 and int(width_limit) >= 1):
        padded_topk_nv = _pad_topk(int(topk_indices.shape[2]))
        if (int(width_limit) < S * padded_topk_nv and int(table.shape[1]) >= 1
            and int(table.shape[0]) >= B and int(kv_3d.shape[0]) > 0 and int(kv_lens.numel()) >= B):
            starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
            ends_u = (kv_lens.reshape(-1)[:B].to(device=kv_3d.device, dtype=torch.long)
                .clamp(min=0, max=int(width_limit)))
            kv_bf, bf_tbl = _upconvert_nvfp4_kv_to_bf16(
                kv_3d, starts_u, ends_u, table[:B], int(width_limit), seq, stride_slots, n_blocks)
            return direct_paged_topk_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink,
                kv_3d=kv_bf, table=bf_tbl, seq=int(width_limit), stride_slots=int(width_limit), n_blocks=B,
                kv_lens=kv_lens[:B], topk_indices=topk_indices, scale=scale, width_limit=width_limit,
                topk_length=topk_length, step_index_cache=None, q_pe_cos_sin=q_pe_cos_sin,
                return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad, tok_is_real=tok_is_real,)
    def _chunk_q(padded_topk: int, slice_s_fn, slice_b_fn):
        max_elems = max(1, _DIRECT_PAGED_WINDOW_MAX_ELEMS // 288) if is_nvfp4_kv else _DIRECT_PAGED_WINDOW_MAX_ELEMS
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
                    c_cos_sin = ((q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1])
                        if q_pe_cos_sin is not None else None)
                    c_real = real_2d[:, s0:s1].reshape(-1) if real_2d is not None else None
                    c_topk, c_len, c_phys = slice_s_fn(s0, s1)
                    part = direct_paged_topk_flash_mla(q_nope=q_nope[:, s0:s1], q_pe=q_pe[:, s0:s1], kc=kc, vc=vc,
                        gate=gate[:, s0:s1], sink=sink, kv_3d=kv_3d, table=table, seq=seq, stride_slots=stride_slots,
                        n_blocks=n_blocks, kv_lens=kv_lens, topk_indices=c_topk, scale=scale, width_limit=width_limit,
                        topk_length=c_len, step_index_cache=None, q_pe_cos_sin=c_cos_sin, return_fp8_ue8m0=False,
                        sink_pad=sink_pad, pre_phys_indices=c_phys, tok_is_real=c_real,)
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
                    part = direct_paged_topk_flash_mla(q_nope=q_nope[b0:b1], q_pe=q_pe[b0:b1], kc=kc, vc=vc,
                        gate=gate[b0:b1], sink=sink, kv_3d=kv_3d, table=table[b0:b1], seq=seq,
                        stride_slots=stride_slots, n_blocks=n_blocks, kv_lens=lens_flat[b0:b1], topk_indices=c_topk,
                        scale=scale, width_limit=width_limit, topk_length=c_len, step_index_cache=None,
                        q_pe_cos_sin=c_cos_sin, return_fp8_ue8m0=False, sink_pad=sink_pad, pre_phys_indices=c_phys,
                        tok_is_real=c_real,)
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
        chunked = _chunk_q(padded_topk,
            lambda s0, s1: (None, None, (
                p_idx_4d[:, s0:s1].reshape(B * (s1 - s0), 1, padded_topk), p_len_2d[:, s0:s1].reshape(B * (s1 - s0)),),),
            lambda b0, b1: (None, None, (
                p_idx_4d[b0:b1].reshape((b1 - b0) * S, 1, padded_topk), p_len_2d[b0:b1].reshape((b1 - b0) * S),),),)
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
        padded_topk = (choose_sparse_padded_topk(B * S, raw_topk, is_fp8_kv=True)
            if (kv_3d.dtype == torch.uint8 and not is_nvfp4_kv) else _pad_topk(raw_topk))
        def _slice_topk(s0: int, s1: int):
            if topk_length is not None:
                c_len = topk_length[:, s0:s1]
            else:
                c_q_pos = (kv_lens.reshape(B, 1).to(device=q_nope.device, dtype=torch.long) - S
                    + torch.arange(s0, s1, device=q_nope.device, dtype=torch.long).unsqueeze(0))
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
        built = _translate_topk_to_phys_slots(topk_indices, kv_lens, table, seq, stride_slots, n_blocks, width_limit,
            topk_length_in=topk_length, step_index_cache=step_index_cache,
            is_fp8_kv=(kv_3d.dtype == torch.uint8 and not is_nvfp4_kv),)
    if built is None:
        return None
    active_kv = kv_3d
    if is_nvfp4_kv:
        phys_idx_b, phys_len_b = built
        p_topk = int(phys_idx_b.shape[-1])
        active_kv = _nvfp4_kv_kernels.gather_nvfp4_phys_slots_to_bf16(kv_3d, phys_idx_b.squeeze(1)
            ).view(B * S * p_topk, 1, 576)
        loc_base = torch.arange(B * S * p_topk, device=kv_3d.device, dtype=torch.int32).view(B * S, 1, p_topk)
        built = (torch.where(phys_idx_b >= 0, loc_base, -1), phys_len_b)
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, latent_full=dummy_lat,
        rope_full=dummy_rope, kv_lens=kv_lens[:B], q_len=S, window=None, scale=scale, indices_override=built,
        kv_override=active_kv, step_index_cache=step_index_cache, q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad, tok_is_real=tok_is_real, indices_neg1_padded=True,)
if _HAS_TRITON:
    @triton.jit(do_not_specialize=["S", "CHUNK", "TABLE_WIDTH", "N_BLOCKS",])
    def _hy4_dense_folded_phys_slots_kernel(ends_ptr, table_ptr, out_idx_ptr, out_len_ptr, S, CHUNK, TABLE_WIDTH,
        N_BLOCKS, SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr, NS: tl.constexpr, NG: tl.constexpr,
        BLOCK_J: tl.constexpr,):
        '1-launch shared-prefix physical-slot builder for Head128 token-folded'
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
        bid = tl.load(table_ptr + pid_b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1), mask=page_ok, other=-1,)
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = tl.where(ok, (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32), -1)
        for g in tl.static_range(NG):
            row = (pid_b * NS + pid_s) * NG + g
            tl.store(out_idx_ptr + row * CHUNK + offs_j, phys, mask=j_ok)
    @triton.jit(do_not_specialize=["S", "NG", "PADDED_CORE", "WINDOW", "TABLE_WIDTH", "N_BLOCKS",])
    def _hy4_swa_folded_phys_slots_kernel(ends_ptr, q_pos_ptr, tok_req_id_ptr, table_ptr, out_idx_ptr, out_len_ptr, S,
        NG, PADDED_CORE, WINDOW, TABLE_WIDTH, N_BLOCKS, SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr,
        G: tl.constexpr, HAS_Q_POS: tl.constexpr, HAS_REQ_ID: tl.constexpr, BLOCK_J: tl.constexpr,):
        '1-launch shared-core physical-slot builder for Head128 token-folded'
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
        bid = tl.load(table_ptr + req_b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1), mask=page_ok, other=-1,)
        ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
        phys = tl.where(ok, (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32), -1)
        tl.store(out_idx_ptr + bg * PADDED_CORE + offs_j, phys, mask=j_ok)
    @triton.jit(do_not_specialize=["S", "NG", "qn_sT", "qn_sH", "qp_sB", "qp_sS", "qp_sH", "c_s0", "c_s1"])
    def _hy4_q_rope_fold_split_pack_kernel(qn_ptr, qp_ptr, cos_ptr, sin_ptr, qout_ptr, S, NG, qn_sT, qn_sH, qp_sB,
        qp_sS, qp_sH, c_s0, c_s1, H: tl.constexpr, G: tl.constexpr, NS: tl.constexpr, APPLY_ROPE: tl.constexpr,
        BH: tl.constexpr = 4,):
        '1-launch fused Q-RoPE + G-token Head128 packing + Split-KV broadcast'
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
            qn = tl.load(qn_ptr + t[:, None] * qn_sT + h[:, None] * qn_sH + offs_d[None, :], mask=s_ok[:, None],
                other=0.0,)
            qp = tl.load(qp_ptr + b * qp_sB + s[:, None] * qp_sS + h[:, None] * qp_sH + offs_r[None, :],
                mask=s_ok[:, None], other=0.0,)
            if APPLY_ROPE:
                qe, qo = tl.split(tl.reshape(qp.to(tl.float32), (BH, 32, 2)))
                offs_r2 = tl.arange(0, 32)
                c_off = b * c_s0 + s[:, None] * c_s1 + offs_r2[None, :]
                cq = tl.load(cos_ptr + c_off, mask=s_ok[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                sq = tl.load(sin_ptr + c_off, mask=s_ok[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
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
    @triton.jit(do_not_specialize=["T", "S", "CHUNK", "TABLE_WIDTH", "N_BLOCKS", "scale",])
    def _hy4_dense_folded_combine_kernel(out_ptr, lse_ptr, qfold_ptr, kv_ptr, kv_u8_ptr, kv_f32_ptr, table_ptr,
        ends_ptr, prefix_len_ptr, sink_ptr, out_ht_ptr, T, S, CHUNK, TABLE_WIDTH, N_BLOCKS, scale, H: tl.constexpr,
        G: tl.constexpr, NG: tl.constexpr, NS: tl.constexpr, NS_PAD: tl.constexpr, MAX_TAIL: tl.constexpr,
        SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr, IS_FP8_KV: tl.constexpr = False,
        KV_BF16_STRIDE: tl.constexpr = 576, KV_U8_STRIDE: tl.constexpr = 656, KV_F32_STRIDE: tl.constexpr = 164,
        HAS_PREFIX_LEN_PTR: tl.constexpr = False, BH: tl.constexpr = 16,):
        '1-launch Split-KV LSE + exact S-token causal tail + attn_sink combine'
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
        sp_prefix = (tl.load(prefix_len_ptr + b).to(tl.int64) if HAS_PREFIX_LEN_PTR else prefix_len)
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
                            k512_q = (tl.load(kv_u8_ptr + phys * KV_U8_STRIDE + offs_d)
                                .to(tl.float8e4nv, bitcast=True).to(tl.float32))
                            k512_sc = tl.load(kv_f32_ptr + phys * KV_F32_STRIDE + 128 + offs_sc).to(tl.float32)
                            k512 = k512_q * k512_sc
                            k64 = tl.load(kv_ptr + phys * KV_BF16_STRIDE + 264 + offs_r).to(tl.float32)
                        else:
                            k512 = tl.load(kv_ptr + phys * KV_BF16_STRIDE + offs_d).to(tl.float32)
                            k64 = tl.load(kv_ptr + phys * KV_BF16_STRIDE + 512 + offs_r).to(tl.float32)
                        sc = (tl.sum(q512.to(tl.float32) * k512[None, :], axis=1)
                            + tl.sum(q64.to(tl.float32) * k64[None, :], axis=1)) * scale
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
                o0 = tl.load(out_ptr + (row0 * 128 + gh[:, None]) * 512 + offs_d[None, :], mask=w_pos[:, None],
                    other=0.0,).to(tl.float32)
                acc += w_sp[:, None] * o0
            tl.store(out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :], acc.to(tl.bfloat16),)
        else:
            offs_s = tl.arange(0, NS_PAD)
            s_in = offs_s < NS
            rows = (b * NS + offs_s.to(tl.int64)) * NG + g
            lse = tl.load(lse_ptr + rows[None, :] * 128 + gh[:, None], mask=s_in[None, :], other=float("-inf"),
                ).to(tl.float32)
            s_ok = s_in & ((offs_s.to(tl.int64) * CHUNK) < sp_prefix)
            valid_sp = s_ok[None, :] & (lse == lse) & (lse > -1e30) & (lse < 1e30)
            lse_safe = tl.where(valid_sp, lse, float("-inf"))
            m_sp = tl.max(lse_safe, axis=1)
            m = tl.maximum(tl.maximum(m_sp, m_tail), sink_h)
            m_ok = (m > -1e30) & (m < 1e30)
            m_safe = tl.where(m_ok, m, 0.0)
            ex_sp = tl.where(valid_sp & m_ok[:, None], tl.exp(lse_safe - m_safe[:, None]), 0.0)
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
                    o_si = tl.load(out_ptr + (row_si * 128 + gh[:, None]) * 512 + offs_d[None, :],
                        mask=w_pos[:, None], other=0.0,).to(tl.float32)
                    acc += w_si[:, None] * o_si
            tl.store(out_ht_ptr + (offs_h[:, None] * T + t) * 512 + offs_d[None, :], acc.to(tl.bfloat16),)
    @triton.jit(do_not_specialize=["T", "S", "NG", "WINDOW", "TABLE_WIDTH", "N_BLOCKS", "scale",])
    def _hy4_swa_folded_inplace_combine_g4_kernel(o_ptr, lse_ptr, q_ptr, kv_ptr, table_ptr, ends_ptr, q_pos_ptr,
        tok_req_id_ptr, sink_ptr, T, S, NG, WINDOW, TABLE_WIDTH, N_BLOCKS, scale, SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr, HAS_Q_POS: tl.constexpr, HAS_REQ_ID: tl.constexpr,):
        '1-CTA-per-token in-place SWA Head128 (H=32, G=4) combine kernel.'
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
        pos0 = p0
        ok0 = (pos0 >= 0) & (pos0 < end)
        is_r1 = 1 <= r
        pos1 = tl.where(is_r1, p0 + 1, pr - WINDOW + 1 + (1 - r - 1))
        ok1 = tl.where(is_r1, (pos1 >= 0) & (pos1 < end), (pos1 >= 0) & (pos1 < lo_core) & (pos1 < end))
        is_r2 = 2 <= r
        pos2 = tl.where(is_r2, p0 + 2, pr - WINDOW + 1 + (2 - r - 1))
        ok2 = tl.where(is_r2, (pos2 >= 0) & (pos2 < end), (pos2 >= 0) & (pos2 < lo_core) & (pos2 < end))
        is_r3 = 3 <= r
        pos3 = tl.where(is_r3, p0 + 3, pr - WINDOW + 1 + (3 - r - 1))
        ok3 = tl.where(is_r3, (pos3 >= 0) & (pos3 < end), (pos3 >= 0) & (pos3 < lo_core) & (pos3 < end))
        tbl_b = table_ptr + req_b * TABLE_WIDTH
        pg0 = (tl.where(ok0, pos0, 0) // SEQ).to(tl.int32)
        bid0 = tl.load(tbl_b + tl.minimum(pg0, TABLE_WIDTH - 1), mask=ok0 & (pg0 < TABLE_WIDTH), other=-1)
        ok0 = ok0 & (pg0 < TABLE_WIDTH) & (bid0 >= 0) & (bid0 < N_BLOCKS)
        phys0 = tl.where(ok0, bid0.to(tl.int64) * STRIDE_SLOTS + (pos0 - (pos0 // SEQ) * SEQ), 0)
        pg1 = (tl.where(ok1, pos1, 0) // SEQ).to(tl.int32)
        bid1 = tl.load(tbl_b + tl.minimum(pg1, TABLE_WIDTH - 1), mask=ok1 & (pg1 < TABLE_WIDTH), other=-1)
        ok1 = ok1 & (pg1 < TABLE_WIDTH) & (bid1 >= 0) & (bid1 < N_BLOCKS)
        phys1 = tl.where(ok1, bid1.to(tl.int64) * STRIDE_SLOTS + (pos1 - (pos1 // SEQ) * SEQ), 0)
        pg2 = (tl.where(ok2, pos2, 0) // SEQ).to(tl.int32)
        bid2 = tl.load(tbl_b + tl.minimum(pg2, TABLE_WIDTH - 1), mask=ok2 & (pg2 < TABLE_WIDTH), other=-1)
        ok2 = ok2 & (pg2 < TABLE_WIDTH) & (bid2 >= 0) & (bid2 < N_BLOCKS)
        phys2 = tl.where(ok2, bid2.to(tl.int64) * STRIDE_SLOTS + (pos2 - (pos2 // SEQ) * SEQ), 0)
        pg3 = (tl.where(ok3, pos3, 0) // SEQ).to(tl.int32)
        bid3 = tl.load(tbl_b + tl.minimum(pg3, TABLE_WIDTH - 1), mask=ok3 & (pg3 < TABLE_WIDTH), other=-1)
        ok3 = ok3 & (pg3 < TABLE_WIDTH) & (bid3 >= 0) & (bid3 < N_BLOCKS)
        phys3 = tl.where(ok3, bid3.to(tl.int64) * STRIDE_SLOTS + (pos3 - (pos3 // SEQ) * SEQ), 0)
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
            k0 = tl.load(kv_ptr + phys0 * 576 + d0 + offs_128, mask=ok0, other=0.0).to(tl.float32)
            k1 = tl.load(kv_ptr + phys1 * 576 + d0 + offs_128, mask=ok1, other=0.0).to(tl.float32)
            k2 = tl.load(kv_ptr + phys2 * 576 + d0 + offs_128, mask=ok2, other=0.0).to(tl.float32)
            k3 = tl.load(kv_ptr + phys3 * 576 + d0 + offs_128, mask=ok3, other=0.0).to(tl.float32)
            sc0 += tl.sum(qt * k0[None, :], axis=1)
            sc1 += tl.sum(qt * k1[None, :], axis=1)
            sc2 += tl.sum(qt * k2[None, :], axis=1)
            sc3 += tl.sum(qt * k3[None, :], axis=1)
        qt64 = tl.load(q_row + 512 + offs_64[None, :]).to(tl.float32)
        k0r = tl.load(kv_ptr + phys0 * 576 + 512 + offs_64, mask=ok0, other=0.0).to(tl.float32)
        k1r = tl.load(kv_ptr + phys1 * 576 + 512 + offs_64, mask=ok1, other=0.0).to(tl.float32)
        k2r = tl.load(kv_ptr + phys2 * 576 + 512 + offs_64, mask=ok2, other=0.0).to(tl.float32)
        k3r = tl.load(kv_ptr + phys3 * 576 + 512 + offs_64, mask=ok3, other=0.0).to(tl.float32)
        sc0 = tl.where(ok0, (sc0 + tl.sum(qt64 * k0r[None, :], axis=1)) * scale, float("-inf"))
        sc1 = tl.where(ok1, (sc1 + tl.sum(qt64 * k1r[None, :], axis=1)) * scale, float("-inf"))
        sc2 = tl.where(ok2, (sc2 + tl.sum(qt64 * k2r[None, :], axis=1)) * scale, float("-inf"))
        sc3 = tl.where(ok3, (sc3 + tl.sum(qt64 * k3r[None, :], axis=1)) * scale, float("-inf"))
        sink_h = tl.load(sink_ptr + offs_h).to(tl.float32)
        lse_core = tl.load(lse_ptr + t * 32 + offs_h).to(tl.float32)
        valid_core = ((core_len > 0) & (lse_core == lse_core) & (lse_core > -1e30) & (lse_core < 1e30))
        lse_safe = tl.where(valid_core, lse_core, float("-inf"))
        m = tl.maximum(tl.maximum(tl.maximum(lse_safe, sink_h), tl.maximum(sc0, sc1)), tl.maximum(sc2, sc3),)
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
                ot = tl.load(o_row + d0 + offs_128[None, :]).to(tl.float32) * wc[:, None]
            else:
                ot = tl.zeros((32, 128), dtype=tl.float32)
            k0 = tl.load(kv_ptr + phys0 * 576 + d0 + offs_128, mask=ok0, other=0.0).to(tl.float32)
            k1 = tl.load(kv_ptr + phys1 * 576 + d0 + offs_128, mask=ok1, other=0.0).to(tl.float32)
            k2 = tl.load(kv_ptr + phys2 * 576 + d0 + offs_128, mask=ok2, other=0.0).to(tl.float32)
            k3 = tl.load(kv_ptr + phys3 * 576 + d0 + offs_128, mask=ok3, other=0.0).to(tl.float32)
            ot += (w0[:, None] * k0[None, :] + w1[:, None] * k1[None, :] + w2[:, None] * k2[None, :]
                + w3[:, None] * k3[None, :])
            tl.store(o_row + d0 + offs_128[None, :], ot.to(tl.bfloat16))
def _fold_q_cos_sin_params(q_pe_cos_sin, B: int, S: int, fallback: torch.Tensor,):
    if q_pe_cos_sin is None:
        return False, fallback, fallback, 0, 0
    cos, sin = q_pe_cos_sin
    if (not cos.is_cuda or not sin.is_cuda or cos.dtype != torch.float32 or sin.dtype != torch.float32
        or cos.dim() != 3 or cos.shape[0] not in (1, B) or tuple(cos.shape[1:]) != (S, 64)
        or tuple(sin.shape) != tuple(cos.shape) or cos.stride() != sin.stride() or cos.stride(2) != 1):
        return None
    c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
    c_s1 = int(cos.stride(1))
    return True, cos, sin, c_s0, c_s1
def _folded_epilogue(out_ht: torch.Tensor, vc: torch.Tensor, gate: torch.Tensor, B: int, S: int, H: int, v: int,
    return_fp8_ue8m0: bool,):
    T = B * S
    attn_hv = torch.bmm(out_ht, vc.transpose(1, 2))
    if return_fp8_ue8m0:
        fp8_pair = _sigmoid_gate_mul_flash_fp8_ue8m0(attn_hv, gate.reshape(B, S, H * v), B, S, allow_large_t=(H >= 16)
            )
        if fp8_pair is not None:
            return fp8_pair
    gated = _sigmoid_gate_mul_flash(attn_hv, gate.reshape(B, S, H * v), B, S)
    if gated is not None:
        return gated
    attn_v = attn_hv.transpose(0, 1).reshape(T, H, v)
    attn_v = attn_v * torch.sigmoid(gate).reshape(T, H, v)
    return attn_v.reshape(B, S, H * v)
def _run_dense_folded_core(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, tbl_c: torch.Tensor, ends_c: torch.Tensor,
    prefix_len_ptr: torch.Tensor, has_prefix_len_ptr: bool, idx: torch.Tensor, slen: torch.Tensor, scale: float,
    B: int, S: int, H: int, nope: int, v: int, G: int, NG: int, ns: int, chunk: int, seq: int, stride_slots: int,
    n_blocks: int, apply_rope: bool, cos_t: torch.Tensor, sin_t: torch.Tensor, c_s0: int, c_s1: int, native_fp8,
    native_sparse, step_index_cache: Optional[Dict], return_fp8_ue8m0: bool,):
    device = q_nope.device
    T = B * S
    total_q_rows = B * ns * NG
    is_fp8_kv = kv_3d.dtype == torch.uint8
    if is_fp8_kv:
        if (int(kv_3d.dim()) != 3 or int(kv_3d.shape[1]) != 1 or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv_3d.shape[0]) <= 0 or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0
            or total_q_rows > _FP8_DECODE_MAX_Q_TOKENS):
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
        if kv_3d.dtype != torch.bfloat16 or int(kv_3d.shape[-1]) != 576 or native_sparse is None:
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
    _hy4_q_rope_fold_split_pack_kernel[(B * NG, 128 // 4)](qn_abs, q_pe, cos_t, sin_t, qfold, S, NG,
        int(qn_abs.stride(0)), int(qn_abs.stride(1)), int(q_pe.stride(0)), int(q_pe.stride(1)), int(q_pe.stride(2)),
        c_s0, c_s1, H=H, G=G, NS=ns, APPLY_ROPE=apply_rope, BH=4, num_warps=4, enable_fp_fusion=False,)
    if is_fp8_kv:
        _native_with_kvcache, _native_get_meta = native_fp8
        num_pages = int(kv_3d.shape[0]) // _HY_KV_FP8_PAGE_SIZE
        k_cache = kv_u8.view(num_pages, _HY_KV_FP8_PAGE_SIZE, 1, _HY_KV_FP8_ENTRY_BYTES).view(torch.float8_e4m3fn)
        fp8_tlen = None
        fp8_meta = _fp8_sched_meta(_native_get_meta, total_q_rows, 128, chunk, device, fp8_tlen, step_index_cache,)
        try:
            attn_raw_4d, lse_raw = _native_with_kvcache(q=qfold.unsqueeze(1), k_cache=k_cache, block_table=None,
                cache_seqlens=None, head_dim_v=512, tile_scheduler_metadata=fp8_meta, num_splits=None,
                softmax_scale=scale, causal=False, is_fp8_kvcache=True, indices=idx, attn_sink=None,
                topk_length=fp8_tlen,)
            o_sp = attn_raw_4d.squeeze(1)
            lse_sp = lse_raw.squeeze(-1)
        except RuntimeError as error:
            raise RuntimeError("HY4_FLASH_MLA_KERNEL: folded Head128 FP8 flash_mla_with_kvcache failed "
                f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} " f"indices={tuple(idx.shape)} ns={ns} cause={error}"
                ) from error
    else:
        try:
            o_sp, _max_logits, lse_sp = native_sparse(qfold, kv_3d, idx, scale, d_v=512, attn_sink=None,
                topk_length=slen,)
        except RuntimeError as error:
            raise RuntimeError("HY4_FLASH_MLA_KERNEL: folded Head128 flash_mla_sparse_fwd failed "
                f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} " f"indices={tuple(idx.shape)} ns={ns} cause={error}"
                ) from error
    out_ht = torch.empty((H, T, 512), dtype=q_nope.dtype, device=device)
    _hy4_dense_folded_combine_kernel[(T, H // 16)](o_sp, lse_sp, qfold, kv_bf16_view, kv_u8, kv_f32_view, tbl_c,
        ends_c, prefix_len_ptr, sink, out_ht, T, S, chunk, int(tbl_c.shape[1]), int(n_blocks), scale, H=H, G=G, NG=NG,
        NS=ns, NS_PAD=triton.next_power_of_2(ns), MAX_TAIL=S, SEQ=int(seq), STRIDE_SLOTS=int(stride_slots),
        IS_FP8_KV=is_fp8_kv, KV_BF16_STRIDE=(328 if is_fp8_kv else int(kv_3d.reshape(-1, 576).stride(0))),
        KV_U8_STRIDE=_HY_KV_FP8_ENTRY_BYTES, KV_F32_STRIDE=164, HAS_PREFIX_LEN_PTR=has_prefix_len_ptr, BH=16,
        num_warps=4,)
    return _folded_epilogue(out_ht, vc, gate, B, S, H, v, return_fp8_ue8m0)
def _direct_paged_dense_folded_flash_mla(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor,
    vc: torch.Tensor, gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, table: torch.Tensor, seq: int,
    stride_slots: int, n_blocks: int, ends: torch.Tensor, q_len: int, max_width: int, scale: float,
    step_index_cache: Optional[Dict], q_pe_cos_sin, return_fp8_ue8m0: bool, native_sparse,):
    'SM100/SM103 Head128 token-folded dense causal FlashMLA (DFLY / sp_verify).'
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    if kv_3d.dtype == torch.uint8 and B == 1 and int(max_width) <= 4096:
        return None
    if (S != int(q_len) or H not in (32, 64) or int(q_pe.shape[-1]) != 64 or int(kc.shape[-1]) != 512
        or q_nope.stride(3) != 1 or q_pe.stride(3) != 1):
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
        ckey = ("phys_dense_fold", ends.data_ptr(), table.data_ptr(), tuple(table.shape), S, NG, ns, chunk, seq,
            stride_slots, n_blocks,)
        built = step_index_cache[ckey] if ckey in step_index_cache else None
    if built is None:
        idx = torch.empty((B * ns * NG, 1, chunk), dtype=torch.int32, device=device)
        slen = torch.empty((B * ns * NG,), dtype=torch.int32, device=device)
        _hy4_dense_folded_phys_slots_kernel[(B, ns, triton.cdiv(chunk, 256))](ends_c, tbl_c, idx, slen, S, chunk,
            int(tbl_c.shape[1]), n_blocks, SEQ=seq, STRIDE_SLOTS=stride_slots, NS=ns, NG=NG, BLOCK_J=256, num_warps=4,
            )
        built = (idx, slen)
        if step_index_cache is not None:
            step_index_cache.setdefault("_keepalive", []).extend([ends, table])
            step_index_cache[ckey] = built
    idx, slen = built
    return _run_dense_folded_core(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, kv_3d=kv_3d,
        tbl_c=tbl_c, ends_c=ends_c, prefix_len_ptr=ends_c, has_prefix_len_ptr=False, idx=idx, slen=slen, scale=scale,
        B=B, S=S, H=H, nope=nope, v=v, G=G, NG=NG, ns=ns, chunk=chunk, seq=seq, stride_slots=stride_slots,
        n_blocks=n_blocks, apply_rope=apply_rope, cos_t=cos_t, sin_t=sin_t, c_s0=c_s0, c_s1=c_s1, native_fp8=None,
        native_sparse=native_sparse, step_index_cache=step_index_cache, return_fp8_ue8m0=return_fp8_ue8m0,)
def _direct_paged_swa_folded_flash_mla(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor,
    vc: torch.Tensor, gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, table: torch.Tensor, seq: int,
    stride_slots: int, n_blocks: int, ends: torch.Tensor, q_len: int, window: int, max_width: int, scale: float,
    step_index_cache: Optional[Dict], q_pe_cos_sin, return_fp8_ue8m0: bool, q_positions: Optional[torch.Tensor],
    native_sparse, tok_req_id: Optional[torch.Tensor] = None,):
    'SM100/SM103 Head128 zero-copy token-folded SWA prefill FlashMLA (H=32, G=4).'
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    G = 4
    if (S != int(q_len) or H != 32 or (S % G) != 0 or window < 128 + G or int(q_pe.shape[-1]) != 64
        or int(kc.shape[-1]) != 512 or q_nope.stride(3) != 1 or q_pe.stride(3) != 1):
        return None
    T = B * S
    has_req_id = tok_req_id is not None
    if has_req_id and (B != 1 or q_positions is None or not tok_req_id.is_cuda or int(tok_req_id.numel()) != T):
        return None
    NG = S // G
    padded_core = _pad_topk_128(min(int(max_width), int(window)))
    if B * NG * padded_core > _DIRECT_PAGED_WINDOW_MAX_ELEMS and S > G:
        chunk_ng = max(1, _DIRECT_PAGED_WINDOW_MAX_ELEMS // (B * padded_core))
        chunk_s = chunk_ng * G
        if chunk_s < S:
            outs = []
            for s0 in range(0, S, chunk_s):
                s1 = min(S, s0 + chunk_s)
                c_len = s1 - s0
                c_ends = ends if (q_positions is not None or has_req_id) else (ends - (S - s1))
                c_q_pos = q_positions[:, s0:s1] if q_positions is not None else None
                c_req_id = tok_req_id[s0:s1] if has_req_id else None
                c_cos_sin = ((q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1]) if q_pe_cos_sin is not None
                    else None)
                part = _direct_paged_swa_folded_flash_mla(q_nope=q_nope[:, s0:s1], q_pe=q_pe[:, s0:s1], kc=kc, vc=vc,
                    gate=gate[:, s0:s1], sink=sink, kv_3d=kv_3d, table=table, seq=seq, stride_slots=stride_slots,
                    n_blocks=n_blocks, ends=c_ends, q_len=c_len, window=window, max_width=max_width, scale=scale,
                    step_index_cache=None, q_pe_cos_sin=c_cos_sin, return_fp8_ue8m0=False, q_positions=c_q_pos,
                    native_sparse=native_sparse, tok_req_id=c_req_id,)
                if part is None:
                    return None
                outs.append(part)
            return torch.cat(outs, dim=1)
    device = q_nope.device
    n_req = int(table.shape[0]) if has_req_id else B
    ends_c = ends.reshape(n_req).to(device=device, dtype=torch.long).contiguous()
    has_q_pos = q_positions is not None
    q_pos_c = (q_positions.reshape(T).to(device=device, dtype=torch.long).contiguous() if has_q_pos else ends_c)
    req_id_c = (tok_req_id.reshape(T).to(device=device, dtype=torch.int32).contiguous() if has_req_id
        else q_pos_c.view(-1)[:1])
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    built = None
    if step_index_cache is not None:
        ckey = ("phys_swa_fold", ends.data_ptr(), q_positions.data_ptr() if has_q_pos else 0,
            tok_req_id.data_ptr() if has_req_id else 0, table.data_ptr(), tuple(table.shape), S, G, window,
            padded_core, seq, stride_slots, n_blocks,)
        built = step_index_cache[ckey] if ckey in step_index_cache else None
    if built is None:
        idx = torch.empty((B * NG, 1, padded_core), dtype=torch.int32, device=device)
        slen = torch.empty((B * NG,), dtype=torch.int32, device=device)
        _hy4_swa_folded_phys_slots_kernel[(B * NG, triton.cdiv(padded_core, 256))](ends_c, q_pos_c, req_id_c, tbl_c,
            idx, slen, S, NG, padded_core, int(window), int(tbl_c.shape[1]), n_blocks, SEQ=seq,
            STRIDE_SLOTS=stride_slots, G=G, HAS_Q_POS=has_q_pos, HAS_REQ_ID=has_req_id, BLOCK_J=256, num_warps=4,)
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
    if B == 1 or q_nope.stride(0) == S * q_nope.stride(1):
        q_nope_3d = q_nope.view(T, H, nope)
    else:
        q_nope_3d = q_nope.reshape(T, H, nope)
    q_abs = torch.empty((T, H, 576), dtype=q_nope.dtype, device=device)
    torch.bmm(q_nope_3d.transpose(0, 1), kc, out=q_abs[..., :512].transpose(0, 1))
    if q_pe_cos_sin is not None:
        q_cos, q_sin = q_pe_cos_sin
        if not _fused_kv_write.fused_q_rope_into(q_pe, q_cos, q_sin, q_abs[..., 512:], zero_pad_tensor=None):
            from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope
            q_pe_r, _ = apply_hy4_rope(q_pe, q_pe.new_empty(B, S, 0, 64), q_cos, q_sin)
            q_abs[..., 512:] = q_pe_r.reshape(T, H, 64)
    else:
        q_abs[..., 512:] = q_pe.reshape(T, H, 64)
    qfold = q_abs.view(B * NG, 128, 576)
    try:
        o_core, _max_logits, lse_core = native_sparse(qfold, kv_3d, idx, scale, d_v=512, attn_sink=None,
            topk_length=slen,)
    except RuntimeError as error:
        raise RuntimeError("HY4_FLASH_MLA_KERNEL: SWA folded Head128 flash_mla_sparse_fwd failed "
            f"q={tuple(qfold.shape)} kv={tuple(kv_3d.shape)} " f"indices={tuple(idx.shape)} cause={error}") from error
    o_flat = o_core.view(T, H, 512)
    lse_flat = lse_core.view(T, H)
    _hy4_swa_folded_inplace_combine_g4_kernel[(T,)](o_flat, lse_flat, q_abs, kv_3d, tbl_c, ends_c, q_pos_c, req_id_c,
        sink, T, S, NG, int(window), int(tbl_c.shape[1]), n_blocks, scale, SEQ=seq, STRIDE_SLOTS=stride_slots,
        HAS_Q_POS=has_q_pos, HAS_REQ_ID=has_req_id, num_warps=4,)
    return _folded_epilogue(o_flat.transpose(0, 1), vc, gate, B, S, H, v, return_fp8_ue8m0)
_DIRECT_PAGED_WINDOW_MAX_ELEMS = 67_108_864
def direct_paged_window_flash_mla(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, table: torch.Tensor, seq: int, stride_slots: int,
    n_blocks: int, ends: torch.Tensor, q_len: int, window: Optional[int], max_width: int, scale: float,
    step_index_cache: Optional[Dict] = None, q_pe_cos_sin=None, return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None, q_positions: Optional[torch.Tensor] = None,
    consecutive_group_align: int = 0, tok_req_id: Optional[torch.Tensor] = None,
    tok_is_real: Optional[torch.Tensor] = None,):
    'Zero-copy direct-paged SWA / dense-causal FlashMLA: reads directly from'
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=window):
        return None
    if (kv_3d.dtype not in (torch.bfloat16, torch.uint8) or not kv_3d.is_cuda or not kv_3d.is_contiguous()):
        return None
    is_nvfp4_kv = is_nvfp4_kv_3d(kv_3d)
    if (kv_3d.dtype == torch.uint8 and not is_nvfp4_kv and (kv_3d.dim() != 3 or int(kv_3d.shape[1]) != 1
        or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES)):
        return None
    B = int(q_nope.shape[0])
    H = int(q_nope.shape[2])
    if is_nvfp4_kv or (kv_3d.dtype == torch.uint8 and not can_use_fp8_kvcache_direct_paged(kv_3d, B, q_len)):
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
            span_need = (int(ends_l.max().item()) if q_positions is not None else int(max_width))
            k_max = max(1, min(span_need, max_table_toks))
            ends_rel = ends_l
        up_fn = (_upconvert_nvfp4_kv_to_bf16 if is_nvfp4_kv else _upconvert_fp8_kv_to_bf16)
        kv_bf, bf_tbl = up_fn(kv_3d, starts_u, ends_l, table, k_max, seq, stride_slots, n_blocks)
        return direct_paged_window_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink,
            kv_3d=kv_bf, table=bf_tbl, seq=k_max, stride_slots=k_max, n_blocks=B, ends=ends_rel, q_len=q_len,
            window=window, max_width=min(int(max_width), k_max), scale=scale, step_index_cache=None,
            q_pe_cos_sin=q_pe_cos_sin, return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad, q_positions=q_positions,
            consecutive_group_align=consecutive_group_align, tok_req_id=tok_req_id, tok_is_real=tok_is_real,)
    is_folded_kv_ok = ((kv_3d.dtype == torch.bfloat16 and int(kv_3d.shape[-1]) == 576) or (kv_3d.dtype == torch.uint8
        and int(kv_3d.shape[-1]) == _HY_KV_FP8_ENTRY_BYTES and int(kv_3d.shape[0]) > 0
        and (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) == 0))
    if (tok_is_real is None and is_folded_kv_ok and _HAS_TRITON and not torch.is_grad_enabled() and H in (32, 64)
        and int(q_len) >= 2):
        native_sparse = (_probe_unpatched_native_sparse() if kv_3d.dtype == torch.bfloat16 else None)
        if native_sparse is not None or kv_3d.dtype == torch.uint8:
            if (tok_req_id is None and window is None and q_positions is None and int(q_len) <= 8
                and int(max_width) >= 1024):
                folded = _direct_paged_dense_folded_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate,
                    sink=sink, kv_3d=kv_3d, table=table, seq=seq, stride_slots=stride_slots, n_blocks=n_blocks,
                    ends=ends, q_len=q_len, max_width=max_width, scale=scale, step_index_cache=step_index_cache,
                    q_pe_cos_sin=q_pe_cos_sin, return_fp8_ue8m0=return_fp8_ue8m0, native_sparse=native_sparse,)
                if folded is not None:
                    return folded
            elif (native_sparse is not None and window is not None and int(q_len) >= 64
                and int(window) >= 128 + (128 // H) and ((tok_req_id is None and q_positions is None) or (
                consecutive_group_align >= (128 // H) and (consecutive_group_align % (128 // H)) == 0
                and (tok_req_id is None or (B == 1 and q_positions is not None))))):
                folded_swa = _direct_paged_swa_folded_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate,
                    sink=sink, kv_3d=kv_3d, table=table, seq=seq, stride_slots=stride_slots, n_blocks=n_blocks,
                    ends=ends, q_len=q_len, window=int(window), max_width=max_width, scale=scale,
                    step_index_cache=step_index_cache, q_pe_cos_sin=q_pe_cos_sin, return_fp8_ue8m0=return_fp8_ue8m0,
                    q_positions=q_positions, native_sparse=native_sparse, tok_req_id=tok_req_id,)
                if folded_swa is not None:
                    return folded_swa
    padded_topk = _pad_topk(max_width)
    max_elems = _DIRECT_PAGED_WINDOW_MAX_ELEMS
    if B * int(q_len) * padded_topk > max_elems and q_len > 1:
        chunk_s = max(1, max_elems // (B * padded_topk))
        if chunk_s < q_len:
            outs = []
            for s0 in range(0, q_len, chunk_s):
                s1 = min(q_len, s0 + chunk_s)
                c_len = s1 - s0
                c_ends = (ends if (q_positions is not None or tok_req_id is not None) else (ends - (q_len - s1)))
                c_q_pos = q_positions[:, s0:s1] if q_positions is not None else None
                c_req_id = tok_req_id[s0:s1] if tok_req_id is not None else None
                c_is_real = tok_is_real[s0:s1] if tok_is_real is not None else None
                c_cos_sin = ((q_pe_cos_sin[0][:, s0:s1], q_pe_cos_sin[1][:, s0:s1]) if q_pe_cos_sin is not None
                    else None)
                part = direct_paged_window_flash_mla(q_nope=q_nope[:, s0:s1], q_pe=q_pe[:, s0:s1], kc=kc, vc=vc,
                    gate=gate[:, s0:s1], sink=sink, kv_3d=kv_3d, table=table, seq=seq, stride_slots=stride_slots,
                    n_blocks=n_blocks, ends=c_ends, q_len=c_len, window=window, max_width=(
                    min(max_width, int(c_ends.max())) if (q_positions is None and tok_req_id is None
                    and window is None and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                    )) else max_width), scale=scale, step_index_cache=None, q_pe_cos_sin=c_cos_sin,
                    return_fp8_ue8m0=False, sink_pad=sink_pad, q_positions=c_q_pos, tok_req_id=c_req_id,
                    tok_is_real=c_is_real,)
                if part is None:
                    return None
                outs.append(part)
            return torch.cat(outs, dim=1)
    if tok_req_id is not None:
        if q_positions is None or B != 1:
            return None
        built = _build_ragged_window_phys_slots(ends, tok_req_id, q_positions, table, q_len, window, max_width, seq,
            stride_slots, n_blocks, step_index_cache=step_index_cache, tok_is_real=tok_is_real,
            is_fp8_kv=(kv_3d.dtype == torch.uint8),)
    else:
        built = _build_window_phys_slots(ends, table, q_len, window, max_width, seq, stride_slots, n_blocks,
            step_index_cache=step_index_cache, q_positions=q_positions, is_fp8_kv=(kv_3d.dtype == torch.uint8),)
    if built is None:
        return None
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, latent_full=dummy_lat,
        rope_full=dummy_rope, kv_lens=ends[:B], q_len=q_len, window=window, scale=scale, indices_override=built,
        kv_override=kv_3d, step_index_cache=step_index_cache, q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad, tok_is_real=tok_is_real, indices_neg1_padded=True,)
if _HAS_TRITON:
    @triton.jit
    def _hy4_dfly_reuse_paged_compact_kernel(hist_ptr, ends_ptr, table_ptr, out_req_phys_ptr, out_prefix_len_ptr,
        T_hist, HIST_STRIDE, TABLE_WIDTH, N_BLOCKS, REQ_STRIDE, S, WIN, HIST_MAX, SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr, BLOCK: tl.constexpr,):
        'Translate per-request Target history_indices + local window into'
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
                bid = tl.load(table_ptr + b * TABLE_WIDTH + page, mask=ok & (page < TABLE_WIDTH), other=-1,
                    ).to(tl.int64)
                valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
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
                bid = tl.load(table_ptr + b * TABLE_WIDTH + page, mask=ok & (page < TABLE_WIDTH), other=-1,
                    ).to(tl.int64)
                valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
                phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
                tl.store(out_req_phys_ptr + b * REQ_STRIDE + offs, phys, mask=ok)
            cnt = rec_n.to(tl.int32)
        else:
            for k0 in range(0, T_hist, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                ok = offs < T_hist
                idx = tl.load(hist_ptr + b * HIST_STRIDE + offs, mask=ok, other=-1).to(tl.int64)
                in_range = ok & (idx >= 0) & (idx < win_start)
                page = (tl.where(in_range, idx, 0) // SEQ).to(tl.int32)
                in_page = tl.where(in_range, idx, 0) - page.to(tl.int64) * SEQ
                bid = tl.load(table_ptr + b * TABLE_WIDTH + page, mask=in_range & (page < TABLE_WIDTH), other=-1,
                    ).to(tl.int64)
                keep = in_range & (bid >= 0) & (bid < N_BLOCKS)
                ksum = tl.sum(keep.to(tl.int32), axis=0)
                if ksum > 0:
                    pref = tl.cumsum(keep.to(tl.int32), axis=0) - 1
                    dest = cnt + pref
                    in_pad = dest < HIST_MAX
                    phys = (bid * STRIDE_SLOTS + in_page).to(tl.int32)
                    tl.store(out_req_phys_ptr + b * REQ_STRIDE + dest, phys, mask=keep & in_pad,)
                cnt = tl.minimum(cnt + ksum, HIST_MAX)
        win_len = block_start - win_start
        for w0 in range(0, win_len, BLOCK):
            offs = w0 + tl.arange(0, BLOCK)
            ok = offs < win_len
            pos = win_start + offs
            page = (pos // SEQ).to(tl.int32)
            in_page = pos - (pos // SEQ) * SEQ
            bid = tl.load(table_ptr + b * TABLE_WIDTH + page, mask=ok & (page < TABLE_WIDTH), other=-1,).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            dest = cnt + offs
            in_pad = dest < HIST_MAX
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(out_req_phys_ptr + b * REQ_STRIDE + dest, phys, mask=ok & in_pad,)
        cnt = tl.minimum(cnt + win_len.to(tl.int32), HIST_MAX)
        tl.store(out_prefix_len_ptr + b, cnt)
    @triton.jit
    def _hy4_dfly_reuse_paged_split_kernel(req_phys_ptr, prefix_len_ptr, idx_out_ptr, slen_out_ptr, REQ_STRIDE, CHUNK,
        NS: tl.constexpr, NG: tl.constexpr, BLOCK_J: tl.constexpr, NEG1_WHEN_EMPTY: tl.constexpr = False,):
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
        val = tl.where(in_sp, loaded, tl.where((offs == 0) & (sp_len == 0) & (not NEG1_WHEN_EMPTY), 0, -1),)
        for g in tl.static_range(NG):
            row = (b * NS + si) * NG + g
            tl.store(idx_out_ptr + row * CHUNK + offs, val, mask=ok)
            if j0 == 0:
                tl.store(slen_out_ptr + row, tl.maximum(sp_len.to(tl.int32), 1),)
    @triton.jit
    def _hy4_dfly_reuse_paged_unfolded_kernel(req_phys_ptr, prefix_len_ptr, ends_ptr, table_ptr, out_ptr, len_ptr,
        REQ_STRIDE, TABLE_WIDTH, N_BLOCKS, S, TOPK_PAD: tl.constexpr, SEQ: tl.constexpr, STRIDE_SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,):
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
            bid = tl.load(table_ptr + b * TABLE_WIDTH + page, mask=ok & (page < TABLE_WIDTH), other=-1,).to(tl.int64)
            valid_bid = ok & (bid >= 0) & (bid < N_BLOCKS)
            phys = tl.where(valid_bid, bid * STRIDE_SLOTS + in_page, -1).to(tl.int32)
            tl.store(out_ptr + t * TOPK_PAD + copy_n + offs, phys, mask=ok)
        total_cnt = copy_n + tail_emit
        for j0 in range(total_cnt, TOPK_PAD, BLOCK):
            offs = j0 + tl.arange(0, BLOCK)
            ok = offs < TOPK_PAD
            tl.store(out_ptr + t * TOPK_PAD + offs, -1, mask=ok)
        tl.store(len_ptr + t, tl.maximum(total_cnt, 1))
def _compact_dfly_reuse_paged(hist_c: torch.Tensor, ends_c: torch.Tensor, tbl_c: torch.Tensor,
    history_indices: torch.Tensor, ends: torch.Tensor, table: torch.Tensor, B: int, S: int, t_hist: int,
    hist_max: int, k_chunks: int, has_win: bool, dfly_window: int, seq: int, stride_slots: int, n_blocks: int,
    step_index_cache: Optional[Dict], comp_key, device: torch.device,):
    comp = (
        step_index_cache[comp_key]
        if (step_index_cache is not None and comp_key is not None and comp_key in step_index_cache)
        else None
    )
    if comp is not None:
        return comp
    req_phys = torch.empty((B, hist_max), dtype=torch.int32, device=device)
    prefix_len = torch.empty((B,), dtype=torch.int32, device=device)
    _ = (k_chunks, has_win)
    _hy4_dfly_reuse_paged_compact_kernel[(B,)](hist_c, ends_c, tbl_c, req_phys, prefix_len, t_hist,
        int(hist_c.stride(0)), int(tbl_c.shape[1]), int(n_blocks), hist_max,
        S, int(dfly_window), hist_max, SEQ=int(seq), STRIDE_SLOTS=int(stride_slots), BLOCK=256, num_warps=4,)
    comp = (req_phys, prefix_len)
    if step_index_cache is not None and comp_key is not None:
        step_index_cache.setdefault("_keepalive", []).extend([history_indices, ends, table])
        step_index_cache[comp_key] = comp
    return comp
def direct_dfly_reuse_paged_flash_mla(*, q_nope: torch.Tensor, q_pe: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    gate: torch.Tensor, sink: torch.Tensor, kv_3d: torch.Tensor, table: torch.Tensor, seq: int, stride_slots: int,
    n_blocks: int, ends: torch.Tensor, q_len: int, history_indices: torch.Tensor, dfly_window: int, max_visible: int,
    scale: float, step_index_cache: Optional[Dict] = None, q_pe_cos_sin=None, return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,):
    """Direct-paged DFly reuse FlashMLA over BF16 576 or FP8 656B KV pools."""
    if not _HAS_TRITON or not history_indices.is_cuda or not q_nope.is_cuda:
        return None
    kv_lora = int(kc.shape[-1])
    rope_d = int(q_pe.shape[-1])
    B, S, H, nope = (int(x) for x in q_nope.shape)
    v = int(vc.shape[1])
    if (S != int(q_len) or S < 1 or B < 1 or max_visible < 1 or history_indices.dim() != 2
        or int(history_indices.shape[0]) != B or rope_d != 64 or kv_lora != 512 or q_nope.stride(3) != 1
        or q_pe.stride(3) != 1):
        return None
    if not can_use_flash_mla(q_nope, sink, kv_lora, rope_d, window=None):
        return None
    if is_nvfp4_kv_3d(kv_3d):
        if int(table.shape[1]) < 1 or int(kv_3d.shape[0]) <= 0:
            return None
        ends_l = (ends.reshape(B).to(device=kv_3d.device, dtype=torch.long).clamp(min=0))
        max_table_toks = int(table.shape[1]) * int(seq)
        k_max = (max(1, max_table_toks) if torch.cuda.is_current_stream_capturing()
            else max(1, min(int(ends_l.max().item()), max_table_toks)))
        starts_u = torch.zeros(B, dtype=torch.long, device=kv_3d.device)
        kv_bf, bf_tbl = _upconvert_nvfp4_kv_to_bf16(kv_3d, starts_u, ends_l, table, k_max, seq, stride_slots, n_blocks
            )
        return direct_dfly_reuse_paged_flash_mla(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink,
            kv_3d=kv_bf, table=bf_tbl, seq=k_max, stride_slots=k_max, n_blocks=B, ends=ends_l, q_len=q_len,
            history_indices=history_indices, dfly_window=dfly_window, max_visible=max_visible, scale=scale,
            step_index_cache=None, q_pe_cos_sin=q_pe_cos_sin, return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad,)
    is_fp8_kv = kv_3d.dtype == torch.uint8
    if is_fp8_kv:
        if (int(kv_3d.dim()) != 3 or int(kv_3d.shape[1]) != 1 or int(kv_3d.shape[2]) != _HY_KV_FP8_ENTRY_BYTES
            or int(kv_3d.shape[0]) <= 0 or (int(kv_3d.shape[0]) % _HY_KV_FP8_PAGE_SIZE) != 0):
            return None
    elif kv_3d.dtype != torch.bfloat16 or int(kv_3d.shape[-1]) != 576:
        return None
    device = q_nope.device
    ends_c = ends.reshape(B).to(device=device, dtype=torch.long).contiguous()
    tbl_c = table.to(device=device, dtype=torch.int32).contiguous()
    hist_c = (history_indices if history_indices.dtype in (torch.int32, torch.int64)
        and history_indices.stride(1) == 1 else history_indices.contiguous())
    t_hist = int(hist_c.shape[1])
    hist_max = max(1, min(int(max_visible), max(t_hist, 1) + int(dfly_window)))
    comp_key = None
    if step_index_cache is not None:
        comp_key = ("dfly_reuse_paged_req", int(history_indices.data_ptr()), tuple(history_indices.shape),
            int(ends.data_ptr()), int(table.data_ptr()), tuple(table.shape), S, int(dfly_window), hist_max, int(seq),
            int(stride_slots), int(n_blocks),)
    fold_params = None
    if (not torch.is_grad_enabled() and H in (32, 64) and S >= 2 and q_pe_cos_sin is not None
        and not (is_fp8_kv and B <= 4 and (hist_max + S) <= 4096)):
        G = 128 // H
        NG = (S + G - 1) // G
        if NG < S:
            cs_info = _fold_q_cos_sin_params(q_pe_cos_sin, B, S, q_nope)
            native_sparse = (_probe_unpatched_native_sparse() if not is_fp8_kv else None)
            native_fp8 = (_probe_unpatched_native_fp8_with_kvcache() if is_fp8_kv else None)
            if cs_info is not None and ((is_fp8_kv and native_fp8 is not None)
                or (not is_fp8_kv and native_sparse is not None)):
                ns = _choose_folded_split_kv(B * NG, hist_max, device=device)
                chunk = _pad_topk_128((hist_max + ns - 1) // ns)
                total_q_rows = B * ns * NG
                fp8_ok = (not is_fp8_kv) or (total_q_rows <= _FP8_DECODE_MAX_Q_TOKENS
                    and kv_3d.view(-1, _HY_KV_FP8_ENTRY_BYTES).is_contiguous() and (kv_3d.data_ptr() % 4) == 0)
                if total_q_rows * chunk <= _DIRECT_PAGED_WINDOW_MAX_ELEMS and fp8_ok:
                    fold_params = (G, NG, cs_info, native_sparse, native_fp8, ns, chunk, total_q_rows,)
    k_chunks = triton.cdiv(max(t_hist, hist_max), 256)
    has_win = int(dfly_window) > 0
    if fold_params is not None:
        G, NG, cs_info, native_sparse, native_fp8, ns, chunk, total_q_rows = fold_params
        apply_rope, cos_t, sin_t, c_s0, c_s1 = cs_info
        split_key = (comp_key, "split", NG, ns, chunk, bool(is_fp8_kv)) if comp_key is not None else None
        split_built = (
            step_index_cache[split_key]
            if (step_index_cache is not None and split_key is not None and split_key in step_index_cache)
            else None
        )
        req_phys, prefix_len = _compact_dfly_reuse_paged(hist_c, ends_c, tbl_c, history_indices, ends, table,
            B, S, t_hist, hist_max, k_chunks, has_win, dfly_window,
            seq, stride_slots, n_blocks, step_index_cache, comp_key, device,)
        if split_built is not None:
            idx, slen = split_built
        else:
            idx = torch.empty((total_q_rows, 1, chunk), dtype=torch.int32, device=device)
            slen = torch.empty((total_q_rows,), dtype=torch.int32, device=device)
            _hy4_dfly_reuse_paged_split_kernel[(B, ns, triton.cdiv(chunk, 256))](
                req_phys, prefix_len, idx, slen, hist_max, chunk,
                NS=ns, NG=NG, BLOCK_J=256, NEG1_WHEN_EMPTY=is_fp8_kv, num_warps=4,)
            if step_index_cache is not None and split_key is not None:
                step_index_cache[split_key] = (idx, slen)
        return _run_dense_folded_core(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, kv_3d=kv_3d,
            tbl_c=tbl_c, ends_c=ends_c, prefix_len_ptr=prefix_len, has_prefix_len_ptr=True, idx=idx, slen=slen,
            scale=scale, B=B, S=S, H=H, nope=nope, v=v, G=G, NG=NG, ns=ns, chunk=chunk, seq=seq,
            stride_slots=stride_slots, n_blocks=n_blocks, apply_rope=apply_rope, cos_t=cos_t, sin_t=sin_t, c_s0=c_s0,
            c_s1=c_s1, native_fp8=native_fp8, native_sparse=native_sparse, step_index_cache=step_index_cache,
            return_fp8_ue8m0=return_fp8_ue8m0,)
    req_phys, prefix_len = _compact_dfly_reuse_paged(hist_c, ends_c, tbl_c, history_indices, ends, table,
        B, S, t_hist, hist_max, k_chunks, has_win, dfly_window,
        seq, stride_slots, n_blocks, step_index_cache, comp_key, device,)
    topk_pad = (choose_sparse_padded_topk(B * S, hist_max + S, is_fp8_kv=True) if is_fp8_kv
        else _pad_topk(hist_max + S))
    T = B * S
    unfold_key = (comp_key, "unfolded", topk_pad) if comp_key is not None else None
    unfold_built = (
        step_index_cache[unfold_key]
        if (step_index_cache is not None and unfold_key is not None and unfold_key in step_index_cache)
        else None
    )
    if unfold_built is None:
        out_phys = torch.empty((T, topk_pad), dtype=torch.int32, device=device)
        out_lens = torch.empty((T,), dtype=torch.int32, device=device)
        _hy4_dfly_reuse_paged_unfolded_kernel[(B, S)](req_phys, prefix_len, ends_c, tbl_c, out_phys, out_lens,
            hist_max, int(tbl_c.shape[1]), int(n_blocks), S, TOPK_PAD=topk_pad, SEQ=int(seq),
            STRIDE_SLOTS=int(stride_slots), BLOCK=256, num_warps=4,)
        unfold_built = (out_phys.view(T, 1, topk_pad), out_lens)
        if step_index_cache is not None and unfold_key is not None:
            step_index_cache[unfold_key] = unfold_built
    dummy_lat = q_nope[:, :1, 0, :1].expand(B, 1, kv_lora)
    dummy_rope = q_pe[:, :1, 0, :1].expand(B, 1, rope_d)
    return _flash_mla_decode(q_nope=q_nope, q_pe=q_pe, kc=kc, vc=vc, gate=gate, sink=sink, latent_full=dummy_lat,
        rope_full=dummy_rope, kv_lens=ends_c, q_len=S, window=None, scale=scale, indices_override=unfold_built,
        kv_override=kv_3d, step_index_cache=step_index_cache, q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0, sink_pad=sink_pad, indices_neg1_padded=True,)
