"""Triton fused Over-Embedding N-gram hash and 17-way embedding merge for LongCat-2.5."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_OE_QUANT_MODES = ("none", "int8", "fp8")
_OE_AUTO_QUANT_THRESHOLD_BYTES = 4 * 1024**3
_OE_AUTO_SHARD_MIN_BYTES = 256 * 1024**2
_OE_HIGH_HBM_SHARD_FRAC = 0.15


def normalize_oe_quant_mode(quant_mode: Optional[str] = None) -> str:
    """Normalize Over-Embedding quant mode to ``'none'``, ``'int8'``, or ``'fp8'``."""
    raw = "none" if quant_mode is None else quant_mode
    mode = str(raw).strip().lower()
    if mode in ("", "0", "false", "off", "no"):
        return "none"
    if mode not in _OE_QUANT_MODES:
        raise ValueError(f"Unsupported OE quant mode {raw!r}; expected one of {_OE_QUANT_MODES}")
    return mode


def _is_model_fp8_quantized(model_config: Any) -> bool:
    if model_config is None:
        return False
    qc = model_config.quant_config
    if qc is not None and ("fp8" in str(qc.get_algo() or "").lower() or "fp8" in type(qc).__name__.lower()):
        return True
    qa = model_config.quant_algo
    return bool(qa is not None and (qa.isFp8() or qa.isFp8PTPC()))


def resolve_oe_quant_mode(model_config: Any, est_table_bytes: int, quant_mode: Optional[str] = None) -> str:
    """Resolve OE quantization mode automatically unless explicitly overridden."""
    if quant_mode is not None:
        return normalize_oe_quant_mode(quant_mode)
    return "int8" if (_is_model_fp8_quantized(model_config) or int(est_table_bytes) > _OE_AUTO_QUANT_THRESHOLD_BYTES) else "none"


def _query_device_total_memory(device: Optional[torch.device] = None) -> int:
    try:
        if torch.cuda.is_available():
            dev = device if (device is not None and device.type == "cuda") else torch.cuda.current_device()
            return int(torch.cuda.get_device_properties(dev).total_memory)
    except Exception:
        pass
    return 0


def resolve_oe_placement(
    world_size: int, oe_num: int, est_table_bytes: int, *,
    device_total_mem_bytes: Optional[int] = None, oe_cpu_offload: Optional[bool] = None, oe_gpu_shard: Optional[bool] = None,
) -> Tuple[bool, bool]:
    """Resolve ``(oe_cpu_offload, oe_gpu_shard)`` automatically."""
    ws, n_tables, est_bytes = int(world_size), int(oe_num), int(est_table_bytes)
    total_hbm = int(device_total_mem_bytes) if device_total_mem_bytes is not None else _query_device_total_memory()
    can_shard_evenly = ws > 1 and n_tables > 0 and (n_tables % ws == 0)
    fits_high_hbm = can_shard_evenly and total_hbm > 0 and ((est_bytes / 2.0) / max(ws, 1)) <= _OE_HIGH_HBM_SHARD_FRAC * total_hbm

    if oe_cpu_offload is not None:
        cpu_offload = bool(oe_cpu_offload)
    else:
        cpu_offload = (not fits_high_hbm) if est_bytes > _OE_AUTO_QUANT_THRESHOLD_BYTES else False

    if oe_gpu_shard is not None:
        gpu_shard = bool(oe_gpu_shard) and ws > 1
    elif cpu_offload:
        gpu_shard = False
    elif est_bytes > _OE_AUTO_QUANT_THRESHOLD_BYTES:
        gpu_shard = fits_high_hbm
    else:
        gpu_shard = can_shard_evenly and est_bytes > _OE_AUTO_SHARD_MIN_BYTES
    return cpu_offload, gpu_shard


def resolve_oe_gpu_shard(
    oe_cpu_offload: bool, world_size: int, oe_num: int, est_table_bytes: int, *,
    gpu_shard: Optional[bool] = None, device_total_mem_bytes: Optional[int] = None,
) -> bool:
    """Resolve whether Over-Embedding tables should be sharded across GPUs."""
    _, should_shard = resolve_oe_placement(
        world_size=world_size, oe_num=oe_num, est_table_bytes=est_table_bytes,
        device_total_mem_bytes=device_total_mem_bytes, oe_cpu_offload=oe_cpu_offload, oe_gpu_shard=gpu_shard,
    )
    return should_shard


def build_oe_hash_tables(
    vocab_size: int, oe_vocab_size_ratio: float, oe_n: int = 5, oe_k: int = 4,
    merged_offsets: bool = True, device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute Over-Embedding prime-like moduli, polynomial weights, and table offsets."""
    oe_m, n_grams = int(vocab_size * oe_vocab_size_ratio), (oe_n - 1) * oe_k
    mods = torch.empty((n_grams,), dtype=torch.int64)
    weights = torch.zeros((n_grams, oe_n), dtype=torch.int64)
    table_offsets = torch.zeros((n_grams,), dtype=torch.int64)
    offset_acc = 0
    for n in range(2, oe_n + 1):
        for k in range(oe_k):
            idx = (n - 2) * oe_k + k
            mod_val = oe_m + 2 * idx + 1
            mods[idx] = mod_val
            for delta in range(n):
                weights[idx, delta] = pow(vocab_size, delta, mod_val)
            table_offsets[idx] = offset_acc if merged_offsets else 0
            offset_acc += mod_val
    return mods.to(device=device), weights.to(device=device), table_offsets.to(device=device)


def is_ngram_supported(input_ids: torch.Tensor, mods: torch.Tensor, weights: torch.Tensor) -> bool:
    return (
        input_ids.is_cuda and mods.is_cuda and weights.is_cuda
        and input_ids.dim() == 1 and mods.dim() == 1 and weights.dim() == 2
        and 0 < mods.shape[0] <= 32 and 0 < weights.shape[1] <= 8
    )


def is_partial_mean_supported(word_emb: torch.Tensor, oe_partial_sum: torch.Tensor, input_ids: torch.Tensor) -> bool:
    return (
        word_emb.is_cuda and oe_partial_sum.is_cuda and input_ids.is_cuda
        and word_emb.dim() == 2 and oe_partial_sum.dim() == 2 and input_ids.dim() == 1
        and oe_partial_sum.shape == word_emb.shape and input_ids.shape[0] == word_emb.shape[0] and word_emb.shape[1] > 0
    )


def is_mean_supported(word_emb: torch.Tensor, oe_proj_out: torch.Tensor, input_ids: torch.Tensor) -> bool:
    return (
        word_emb.is_cuda and oe_proj_out.is_cuda and input_ids.is_cuda
        and word_emb.dim() == 2 and oe_proj_out.dim() == 3 and input_ids.dim() == 1
        and word_emb.shape == (oe_proj_out.shape[1], oe_proj_out.shape[2])
        and input_ids.shape[0] == oe_proj_out.shape[1] and oe_proj_out.shape[0] <= 32 and oe_proj_out.shape[2] > 0
    )


@triton.jit
def _oe_find_req(cu_seqlens_ptr, num_reqs: tl.constexpr, tok_idx):
    lo, hi = 0, num_reqs - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if tl.load(cu_seqlens_ptr + mid + 1).to(tl.int64) <= tok_idx:
            lo = mid + 1
        else:
            hi = mid
    return lo


@triton.jit
def _oe_ragged_ngram_hash_kernel(
    input_ids_ptr, cu_seqlens_ptr, mods_ptr, weights_ptr, table_offsets_ptr, out_ids_ptr,
    stride_og: tl.constexpr, stride_wn: tl.constexpr, eos_token_id: tl.constexpr,
    n_grams: tl.constexpr, OE_N: tl.constexpr, BLOCK_G: tl.constexpr, NUM_REQS: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr, HAS_EOS: tl.constexpr,
    IGNORE_MIN: tl.constexpr, IGNORE_MAX: tl.constexpr, HAS_IGNORE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    seq_start = tl.load(cu_seqlens_ptr + _oe_find_req(cu_seqlens_ptr, NUM_REQS, tok_idx)).to(tl.int64) if HAS_CU_SEQLENS else tl.full((), 0, tl.int64)
    head_offs = tl.arange(0, BLOCK_G)
    g_mask = head_offs < n_grams
    mod_v = tl.load(mods_ptr + head_offs, mask=g_mask, other=1).to(tl.int64)
    off_v = tl.load(table_offsets_ptr + head_offs, mask=g_mask, other=0).to(tl.int64)
    t0 = tl.load(input_ids_ptr + tok_idx).to(tl.int64)
    acc = t0 * tl.load(weights_ptr + head_offs * stride_wn, mask=g_mask, other=0).to(tl.int64)
    alive = tl.full((), 1, tl.int32)
    for step in tl.static_range(1, OE_N):
        prev_pos = tok_idx - step
        can_read = (alive != 0) & (prev_pos >= seq_start)
        prev_tok = tl.load(input_ids_ptr + tl.maximum(prev_pos, 0), mask=can_read, other=0).to(tl.int64)
        is_eos = can_read & (prev_tok == eos_token_id) if HAS_EOS else (can_read & False)
        is_ign = can_read & (prev_tok >= IGNORE_MIN) & (prev_tok < IGNORE_MAX) if HAS_IGNORE else (can_read & False)
        keep = can_read & (~is_eos) & (~is_ign)
        alive = tl.where(keep, 1, 0)
        acc += tl.where(keep, prev_tok, 0) * tl.load(weights_ptr + head_offs * stride_wn + step, mask=g_mask, other=0).to(tl.int64)
    tl.store(out_ids_ptr + head_offs * stride_og + tok_idx, (acc % mod_v) + off_v, mask=g_mask)


@triton.jit
def _oe_fused_write_and_paged_ngram_hash_kernel(
    input_ids_ptr, cu_seqlens_ptr, prefix_lens_ptr, oe_token_kv_ptr, block_table_ptr,
    mods_ptr, weights_ptr, table_offsets_ptr, out_ids_ptr,
    stride_kv_b: tl.constexpr, stride_bt_r: tl.constexpr, stride_og: tl.constexpr, stride_wn: tl.constexpr,
    block_size: tl.constexpr, max_num_blocks: tl.constexpr, eos_token_id: tl.constexpr,
    n_grams: tl.constexpr, OE_N: tl.constexpr, BLOCK_G: tl.constexpr, NUM_REQS: tl.constexpr,
    DECODE_1TOK: tl.constexpr, IS_SEQ_LEN_P1: tl.constexpr, HAS_EOS: tl.constexpr,
    IGNORE_MIN: tl.constexpr, IGNORE_MAX: tl.constexpr, HAS_IGNORE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_offs = tl.arange(0, BLOCK_G)
    g_mask = head_offs < n_grams
    mod_v = tl.load(mods_ptr + head_offs, mask=g_mask, other=1).to(tl.int64)
    off_v = tl.load(table_offsets_ptr + head_offs, mask=g_mask, other=0).to(tl.int64)

    if DECODE_1TOK:
        req_idx, seq_start = tok_idx, tok_idx
        raw_pref = tl.load(prefix_lens_ptr + req_idx).to(tl.int64)
        pos = tl.maximum(raw_pref - 1, 0) if IS_SEQ_LEN_P1 else raw_pref
    else:
        if tok_idx >= tl.load(cu_seqlens_ptr + NUM_REQS).to(tl.int64):
            tl.store(out_ids_ptr + head_offs * stride_og + tok_idx, off_v, mask=g_mask)
            return
        req_idx = _oe_find_req(cu_seqlens_ptr, NUM_REQS, tok_idx)
        seq_start = tl.load(cu_seqlens_ptr + req_idx).to(tl.int64)
        pos = tl.load(prefix_lens_ptr + req_idx).to(tl.int64) + (tok_idx - seq_start)

    t0_i32 = tl.load(input_ids_ptr + tok_idx).to(tl.int32)
    cur_blk = pos // block_size
    if (cur_blk >= 0) & (cur_blk < max_num_blocks):
        cur_phys = tl.load(block_table_ptr + req_idx * stride_bt_r + cur_blk).to(tl.int64)
        if cur_phys >= 0:
            store_tok = tl.where((t0_i32 >= IGNORE_MIN) & (t0_i32 < IGNORE_MAX), -t0_i32, t0_i32) if HAS_IGNORE else t0_i32
            tl.store(oe_token_kv_ptr + cur_phys * stride_kv_b + (pos - cur_blk * block_size), store_tok)

    acc = t0_i32.to(tl.int64) * tl.load(weights_ptr + head_offs * stride_wn, mask=g_mask, other=0).to(tl.int64)
    alive = tl.full((), 1, tl.int32)
    for step in tl.static_range(1, OE_N):
        prev_pos, prev_tok_idx = pos - step, tok_idx - step
        if (not DECODE_1TOK) & (prev_tok_idx >= seq_start):
            prev_tok = tl.load(input_ids_ptr + prev_tok_idx).to(tl.int64)
            valid_slot = alive != 0
        else:
            blk_idx = prev_pos // block_size
            in_kv = (alive != 0) & (prev_pos >= 0) & (blk_idx >= 0) & (blk_idx < max_num_blocks)
            phys_blk = tl.load(block_table_ptr + req_idx * stride_bt_r + tl.maximum(tl.minimum(blk_idx, max_num_blocks - 1), 0), mask=in_kv, other=-1).to(tl.int64)
            valid_slot = in_kv & (phys_blk >= 0)
            prev_tok = tl.load(oe_token_kv_ptr + tl.maximum(phys_blk, 0) * stride_kv_b + (tl.maximum(prev_pos, 0) % block_size), mask=valid_slot, other=0).to(tl.int64)
        is_eos = valid_slot & (prev_tok == eos_token_id) if HAS_EOS else (valid_slot & False)
        is_ign = valid_slot & ((prev_tok < 0) | ((prev_tok >= IGNORE_MIN) & (prev_tok < IGNORE_MAX))) if HAS_IGNORE else (valid_slot & False)
        keep = valid_slot & (~is_eos) & (~is_ign)
        alive = tl.where(keep, 1, 0)
        acc += tl.where(keep, prev_tok, 0) * tl.load(weights_ptr + head_offs * stride_wn + step, mask=g_mask, other=0).to(tl.int64)
    tl.store(out_ids_ptr + head_offs * stride_og + tok_idx, (acc % mod_v) + off_v, mask=g_mask)


@triton.jit
def _oe_17way_mean_kernel(
    word_emb_ptr, oe_proj_ptr, input_ids_ptr, ignore_mask_ptr, out_ptr,
    stride_wt: tl.constexpr, stride_pg: tl.constexpr, stride_pt: tl.constexpr, stride_ot: tl.constexpr,
    n_grams: tl.constexpr, hidden_size: tl.constexpr, ignore_min: tl.constexpr, ignore_max: tl.constexpr,
    HAS_IGNORE_MASK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tok_idx, h_block = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size
    w_vec = tl.load(word_emb_ptr + tok_idx * stride_wt + h_offs, mask=h_mask, other=0.0)
    ignored = tl.load(ignore_mask_ptr + tok_idx).to(tl.int1) if HAS_IGNORE_MASK else ((tl.load(input_ids_ptr + tok_idx).to(tl.int64) >= ignore_min) & (tl.load(input_ids_ptr + tok_idx).to(tl.int64) < ignore_max))
    if ignored:
        tl.store(out_ptr + tok_idx * stride_ot + h_offs, w_vec, mask=h_mask)
        return
    acc = w_vec.to(tl.float32)
    base_proj = oe_proj_ptr + tok_idx * stride_pt + h_offs
    for g in tl.static_range(n_grams):
        acc += tl.load(base_proj + g * stride_pg, mask=h_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + tok_idx * stride_ot + h_offs, (acc * (1.0 / (n_grams + 1))).to(w_vec.dtype), mask=h_mask)


@triton.jit
def _oe_partial_mean_kernel(
    word_emb_ptr, partial_sum_ptr, input_ids_ptr, ignore_mask_ptr, out_ptr,
    stride_wt, stride_pt, stride_ot,
    n_grams: tl.constexpr, hidden_size: tl.constexpr, ignore_min: tl.constexpr, ignore_max: tl.constexpr,
    HAS_IGNORE_MASK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tok_idx, h_block = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size
    w_vec = tl.load(word_emb_ptr + tok_idx * stride_wt + h_offs, mask=h_mask, other=0.0)
    ignored = tl.load(ignore_mask_ptr + tok_idx).to(tl.int1) if HAS_IGNORE_MASK else ((tl.load(input_ids_ptr + tok_idx).to(tl.int64) >= ignore_min) & (tl.load(input_ids_ptr + tok_idx).to(tl.int64) < ignore_max))
    if ignored:
        tl.store(out_ptr + tok_idx * stride_ot + h_offs, w_vec, mask=h_mask)
        return
    acc = w_vec.to(tl.float32) + tl.load(partial_sum_ptr + tok_idx * stride_pt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + tok_idx * stride_ot + h_offs, (acc * (1.0 / (n_grams + 1))).to(w_vec.dtype), mask=h_mask)


@triton.jit
def _lookup_quantized_oe_kernel(
    indices_ptr, q_table_ptr, scales_ptr, out_ptr,
    stride_idx, stride_qt, stride_s, stride_ot, oe_dim: tl.constexpr, BLOCK_D: tl.constexpr,
):
    tok_idx, d_block = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    row_id = tl.load(indices_ptr + tok_idx * stride_idx).to(tl.int64)
    scale = tl.load(scales_ptr + row_id * stride_s).to(tl.float32)
    d_offs = (d_block * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
    d_mask = d_offs < oe_dim
    vals = tl.load(q_table_ptr + row_id * stride_qt + d_offs, mask=d_mask).to(tl.float32)
    tl.store(out_ptr + tok_idx * stride_ot + d_offs, (vals * scale).to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["stride_id_k", "stride_id_t", "stride_qt", "stride_s", "stride_ot"])
def _lookup_merged_sharded_oe_kernel(
    ids_ptr, owned_idx_ptr, table_offsets_ptr, q_table_ptr, scales_ptr, out_ptr,
    stride_id_k, stride_id_t, stride_qt, stride_s, stride_ot,
    oe_dim: tl.constexpr, BLOCK_D: tl.constexpr, USE_OWNED_IDX: tl.constexpr, DEQUANT: tl.constexpr,
):
    tok_idx, k_idx, d_block = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    g_idx = tl.load(owned_idx_ptr + k_idx).to(tl.int64) if USE_OWNED_IDX else k_idx
    merged_row = tl.load(table_offsets_ptr + k_idx).to(tl.int64) + tl.load(ids_ptr + g_idx * stride_id_k + tok_idx * stride_id_t).to(tl.int64)
    d_offs = (d_block * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
    d_mask = d_offs < oe_dim
    vals = tl.load(q_table_ptr + merged_row * stride_qt + d_offs, mask=d_mask)
    out_v = (vals.to(tl.float32) * tl.load(scales_ptr + merged_row * stride_s).to(tl.float32)).to(out_ptr.dtype.element_ty) if DEQUANT else vals.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok_idx * stride_ot + k_idx * oe_dim + d_offs, out_v, mask=d_mask)


def compute_oe_ngram_ids_ragged(
    input_ids: torch.Tensor, cu_seqlens: Optional[torch.Tensor], mods: torch.Tensor,
    weights: torch.Tensor, table_offsets: torch.Tensor, eos_token_id: Optional[int] = None,
    ignore_min: Optional[int] = None, ignore_max: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``[n_grams, T]`` Over-Embedding lookup IDs for packed ragged prefill."""
    n_grams, oe_n = weights.shape
    t_tokens = input_ids.shape[0]
    if t_tokens == 0:
        return torch.empty((n_grams, 0), device=input_ids.device, dtype=torch.int64)
    if not is_ngram_supported(input_ids, mods, weights):
        raise ValueError("compute_oe_ngram_ids_ragged requires CUDA tensors with n_grams<=32")
    has_ignore = ignore_min is not None and ignore_max is not None
    out_ids = torch.empty((n_grams, t_tokens), device=input_ids.device, dtype=torch.int64)
    has_cu = cu_seqlens is not None and cu_seqlens.numel() >= 2
    num_reqs = (cu_seqlens.numel() - 1) if has_cu else 1
    _oe_ragged_ngram_hash_kernel[(t_tokens,)](
        input_ids, cu_seqlens.contiguous() if has_cu else input_ids, mods, weights, table_offsets, out_ids,
        out_ids.stride(0), weights.stride(0), eos_token_id=int(eos_token_id) if eos_token_id is not None else -1,
        n_grams=n_grams, OE_N=oe_n, BLOCK_G=triton.next_power_of_2(n_grams), NUM_REQS=max(num_reqs, 1),
        HAS_CU_SEQLENS=has_cu, HAS_EOS=(eos_token_id is not None),
        IGNORE_MIN=int(ignore_min) if has_ignore else 0, IGNORE_MAX=int(ignore_max) if has_ignore else 0, HAS_IGNORE=has_ignore,
    )
    return out_ids


def write_and_compute_oe_ngram_ids_paged(
    input_ids: torch.Tensor, cu_seqlens: Optional[torch.Tensor], prefix_lens: torch.Tensor,
    oe_token_kv: torch.Tensor, block_table: torch.Tensor, mods: torch.Tensor,
    weights: torch.Tensor, table_offsets: torch.Tensor, eos_token_id: Optional[int] = None,
    ignore_min: Optional[int] = None, ignore_max: Optional[int] = None,
    *, decode_single_token: bool = False, is_seq_len_plus_1: bool = False,
) -> torch.Tensor:
    """Update ``oe_token_kv`` in-place and compute ``[n_grams, T]`` N-gram IDs."""
    n_grams, oe_n = weights.shape
    t_tokens = input_ids.shape[0]
    if t_tokens == 0:
        return torch.empty((n_grams, 0), device=input_ids.device, dtype=torch.int64)
    has_ignore = ignore_min is not None and ignore_max is not None
    if not (is_ngram_supported(input_ids, mods, weights) and prefix_lens.is_cuda and oe_token_kv.is_cuda and block_table.is_cuda and (decode_single_token or (cu_seqlens is not None and cu_seqlens.is_cuda))):
        raise ValueError("write_and_compute_oe_ngram_ids_paged requires CUDA tensors")
    is_decode_1tok = bool(decode_single_token and block_table.shape[0] >= t_tokens)
    num_reqs = t_tokens if is_decode_1tok else max((cu_seqlens.numel() - 1) if cu_seqlens is not None else 1, 1)
    cu_arg = prefix_lens if is_decode_1tok else (cu_seqlens if cu_seqlens is not None else prefix_lens)
    out_ids = torch.empty((n_grams, t_tokens), device=input_ids.device, dtype=torch.int64)
    _oe_fused_write_and_paged_ngram_hash_kernel[(t_tokens,)](
        input_ids, cu_arg, prefix_lens, oe_token_kv, block_table, mods, weights, table_offsets, out_ids,
        oe_token_kv.stride(0), block_table.stride(0), out_ids.stride(0), weights.stride(0),
        block_size=oe_token_kv.shape[1], max_num_blocks=block_table.shape[1],
        eos_token_id=int(eos_token_id) if eos_token_id is not None else -1,
        n_grams=n_grams, OE_N=oe_n, BLOCK_G=triton.next_power_of_2(n_grams), NUM_REQS=num_reqs,
        DECODE_1TOK=is_decode_1tok, IS_SEQ_LEN_P1=bool(is_decode_1tok and is_seq_len_plus_1), HAS_EOS=(eos_token_id is not None),
        IGNORE_MIN=int(ignore_min) if has_ignore else 0, IGNORE_MAX=int(ignore_max) if has_ignore else 0, HAS_IGNORE=has_ignore,
    )
    return out_ids


def _apply_oe_ignore_mask(word_emb: torch.Tensor, out: torch.Tensor, input_ids: torch.Tensor, ignore_min: int, ignore_max: int, ignore_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if ignore_mask is not None:
        return torch.where(ignore_mask.bool().unsqueeze(-1), word_emb, out)
    if ignore_max > ignore_min:
        return torch.where(((input_ids >= ignore_min) & (input_ids < ignore_max)).unsqueeze(-1), word_emb, out)
    return out


def fused_oe_17way_mean(
    word_emb: torch.Tensor, oe_proj_out: torch.Tensor, input_ids: torch.Tensor,
    ignore_min: int = 199, ignore_max: int = 224, ignore_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Merge base token embeddings and ``n_grams`` projected Over-Embeddings."""
    t_tokens, hidden_size = word_emb.shape
    if t_tokens == 0:
        return torch.empty_like(word_emb)
    if not is_mean_supported(word_emb, oe_proj_out, input_ids):
        merged = ((word_emb.float() + oe_proj_out.float().sum(dim=0)) / float(oe_proj_out.shape[0] + 1)).to(word_emb.dtype)
        return _apply_oe_ignore_mask(word_emb, merged, input_ids, ignore_min, ignore_max, ignore_mask)
    out = torch.empty_like(word_emb)
    block_h = 256 if hidden_size >= 256 else triton.next_power_of_2(hidden_size)
    has_mask = ignore_mask is not None
    _oe_17way_mean_kernel[(t_tokens, triton.cdiv(hidden_size, block_h))](
        word_emb, oe_proj_out, input_ids, ignore_mask.contiguous() if has_mask else input_ids, out,
        word_emb.stride(0), oe_proj_out.stride(0), oe_proj_out.stride(1), out.stride(0),
        n_grams=oe_proj_out.shape[0], hidden_size=hidden_size, ignore_min=int(ignore_min), ignore_max=int(ignore_max),
        HAS_IGNORE_MASK=has_mask, BLOCK_H=block_h,
    )
    return out


def fused_oe_partial_mean(
    word_emb: torch.Tensor, oe_partial_sum: torch.Tensor, input_ids: torch.Tensor, n_grams: int,
    ignore_min: int = 199, ignore_max: int = 224, ignore_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Merge ``word_emb`` with an already-reduced ``[T, H]`` OE projection sum."""
    t_tokens, hidden_size = word_emb.shape
    if t_tokens == 0:
        return torch.empty_like(word_emb)
    if not is_partial_mean_supported(word_emb, oe_partial_sum, input_ids):
        merged = ((word_emb.float() + oe_partial_sum.float()) / float(n_grams + 1)).to(word_emb.dtype)
        return _apply_oe_ignore_mask(word_emb, merged, input_ids, ignore_min, ignore_max, ignore_mask)
    word_emb = word_emb if word_emb.stride(-1) == 1 else word_emb.contiguous()
    oe_partial_sum = oe_partial_sum if oe_partial_sum.stride(-1) == 1 else oe_partial_sum.contiguous()
    out = torch.empty((t_tokens, hidden_size), device=word_emb.device, dtype=word_emb.dtype)
    block_h = 1024 if (t_tokens > 16 and hidden_size >= 1024) else (256 if hidden_size >= 256 else triton.next_power_of_2(hidden_size))
    has_mask = ignore_mask is not None
    _oe_partial_mean_kernel[(t_tokens, triton.cdiv(hidden_size, block_h))](
        word_emb, oe_partial_sum, input_ids, ignore_mask.contiguous() if has_mask else input_ids, out,
        word_emb.stride(0), oe_partial_sum.stride(0), out.stride(0),
        n_grams=int(n_grams), hidden_size=hidden_size, ignore_min=int(ignore_min), ignore_max=int(ignore_max),
        HAS_IGNORE_MASK=has_mask, BLOCK_H=block_h, num_warps=4,
    )
    return out


def quantize_oe_table(table: torch.Tensor, quant_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row max-abs symmetric quantization of a 2D OE table to INT8 or FP8 E4M3."""
    if table.dim() != 2:
        raise ValueError(f"quantize_oe_table expects 2D tensor, got {table.shape}")
    mode = normalize_oe_quant_mode(quant_mode)
    if mode not in ("int8", "fp8"):
        raise ValueError(f"quantize_oe_table requires quant_mode 'int8' or 'fp8', got {quant_mode!r}")
    q_dtype, q_max = (torch.int8, 127.0) if mode == "int8" else (torch.float8_e4m3fn, 448.0)
    rows, oe_dim = table.shape
    q_table = torch.empty((rows, oe_dim), device=table.device, dtype=q_dtype)
    scales = torch.empty((rows,), device=table.device, dtype=torch.float32)
    if rows == 0 or oe_dim == 0:
        if rows > 0:
            scales.fill_(1e-12)
        return q_table, scales
    for start in range(0, rows, 65536):
        end = min(start + 65536, rows)
        chunk_f32 = table[start:end].float()
        row_scales = (chunk_f32.abs().amax(dim=-1) / q_max).clamp(min=1e-12)
        scales[start:end] = row_scales
        scaled = (chunk_f32 / row_scales.unsqueeze(-1)).clamp(-q_max, q_max)
        q_table[start:end] = scaled.round().to(torch.int8) if mode == "int8" else scaled.to(q_dtype)
    return q_table, scales


def lookup_quantized_oe(indices: torch.Tensor, q_table: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Gather rows from quantized INT8/FP8 OE table and dequantize into ``out_dtype``."""
    if q_table.dim() != 2:
        raise ValueError(f"q_table must be 2D, got {q_table.shape}")
    if scales.dim() != 1 or scales.shape[0] != q_table.shape[0]:
        raise ValueError(f"scales must have shape ({q_table.shape[0]},), got {scales.shape}")
    orig_shape, indices_flat, oe_dim = indices.shape, indices.reshape(-1), q_table.shape[1]
    n_tokens = indices_flat.shape[0]
    if n_tokens == 0 or oe_dim == 0:
        return torch.empty((*orig_shape, oe_dim), device=q_table.device, dtype=out_dtype)
    if indices_flat.is_cuda and q_table.is_cuda and scales.is_cuda and q_table.stride(-1) == 1 and q_table.dtype in (torch.int8, torch.float8_e4m3fn):
        out_flat = torch.empty((n_tokens, oe_dim), device=q_table.device, dtype=out_dtype)
        block_d = min(512, triton.next_power_of_2(oe_dim))
        _lookup_quantized_oe_kernel[(n_tokens, triton.cdiv(oe_dim, block_d))](
            indices_flat, q_table, scales, out_flat, indices_flat.stride(0), q_table.stride(0), scales.stride(0), out_flat.stride(0),
            oe_dim=int(oe_dim), BLOCK_D=block_d,
        )
        return out_flat.reshape(*orig_shape, oe_dim)
    idx_long = indices_flat.long()
    return (F.embedding(idx_long, q_table).float() * scales[idx_long].float().unsqueeze(-1)).to(out_dtype).reshape(*orig_shape, oe_dim)


def lookup_merged_sharded_oe(
    ids: torch.Tensor, table_offsets: torch.Tensor, merged_table: torch.Tensor,
    out_dtype: torch.dtype, scales: Optional[torch.Tensor] = None, owned_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-kernel gather + optional INT8/FP8 dequant from merged sharded OE tables."""
    if ids.dim() != 2 or merged_table.dim() != 2:
        raise ValueError(f"Expected 2D ids & merged_table, got {ids.shape}, {merged_table.shape}")
    k_owned, t_tokens, oe_dim = int(table_offsets.shape[0]), int(ids.shape[1]), int(merged_table.shape[1])
    if t_tokens == 0 or k_owned == 0 or oe_dim == 0:
        return torch.empty((t_tokens, k_owned * oe_dim), device=merged_table.device, dtype=out_dtype)
    dequant, use_owned_idx = scales is not None, owned_indices is not None
    supported_dtypes = (torch.int8, torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn)
    if (ids.is_cuda and table_offsets.is_cuda and merged_table.is_cuda and merged_table.stride(-1) == 1
        and merged_table.dtype in supported_dtypes and (not dequant or scales.is_cuda) and (not use_owned_idx or owned_indices.is_cuda)):
        out = torch.empty((t_tokens, k_owned * oe_dim), device=merged_table.device, dtype=out_dtype)
        block_d = min(512, triton.next_power_of_2(oe_dim))
        _lookup_merged_sharded_oe_kernel[(t_tokens, k_owned, triton.cdiv(oe_dim, block_d))](
            ids, owned_indices.contiguous() if owned_indices is not None else table_offsets,
            table_offsets.contiguous(), merged_table, scales if scales is not None else merged_table, out,
            ids.stride(0), ids.stride(1), merged_table.stride(0), scales.stride(0) if scales is not None else 0, out.stride(0),
            oe_dim=oe_dim, BLOCK_D=block_d, USE_OWNED_IDX=use_owned_idx, DEQUANT=dequant,
        )
        return out
    sel_ids = ids.index_select(0, owned_indices) if owned_indices is not None else ids
    merged_ids = sel_ids.to(torch.int64) + table_offsets.to(torch.int64).unsqueeze(1)
    gathered = F.embedding(merged_ids, merged_table)
    if scales is not None:
        gathered = gathered.float() * scales[merged_ids].float().unsqueeze(-1)
    return gathered.to(out_dtype).transpose(0, 1).contiguous().reshape(t_tokens, k_owned * oe_dim)
