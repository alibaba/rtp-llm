# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Pure Pallas kernel bodies for GLM-5.3 DeepSeek Sparse MLA attention."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tokamax._src.ops.masked_dense_mla import kv_cache_utils

_GATHER_PAGE_CHUNK = 128


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


def _gather_page_ids_kernel(windows_ref, logical_ref, out_ref, *, num_chunks):
    logical = logical_ref[...]
    out = jnp.zeros_like(logical)
    for c in range(num_chunks):
        window_chunk = windows_ref[:, c * _GATHER_PAGE_CHUNK : (c + 1) * _GATHER_PAGE_CHUNK]
        local = logical - c * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1)
        out = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, out)
    out_ref[...] = out


def _floor_divmod_const(x: jax.Array, d: int) -> tuple[jax.Array, jax.Array]:
    """Computes exact integer `(x // d, x % d)` without hardware integer division."""
    if d & (d - 1) == 0:
        shift = d.bit_length() - 1
        return lax.shift_right_arithmetic(x, jnp.int32(shift)), x & jnp.int32(d - 1)

    inv = jnp.float32(1.0 / d)
    q = jnp.floor(x.astype(jnp.float32) * inv).astype(jnp.int32)
    r = x - q * jnp.int32(d)
    q2 = jnp.floor(r.astype(jnp.float32) * inv).astype(jnp.int32)
    q = q + q2
    r = r - q2 * jnp.int32(d)
    lo = r < 0
    q = jnp.where(lo, q - 1, q)
    r = jnp.where(lo, r + jnp.int32(d), r)
    hi = r >= d
    q = jnp.where(hi, q + 1, q)
    r = jnp.where(hi, r - jnp.int32(d), r)
    return q, r


def _capped_window_indices_kernel(
    live_windows_ref, windows_ref, topk_ref, out_ref, *, block_tokens: int, chunk_size: int, topk: int, topk_cap: int,
    page_size: int, pages_per_seq: int, total_num_pages: int,
):
    """Translates logical top-k slots to physical memory rows for one tile."""
    del live_windows_ref
    w = pl.program_id(0)
    c = pl.program_id(1)
    tb = pl.program_id(2)
    idx = topk_ref[...]
    is_padding = idx == -1

    seq_page, token_offset = _floor_divmod_const(idx, page_size)
    logical = jnp.clip(seq_page, 0, pages_per_seq - 1)

    page = jnp.zeros_like(logical)
    for pc in range(windows_ref.shape[1] // _GATHER_PAGE_CHUNK):
        window_chunk = windows_ref[:, pc * _GATHER_PAGE_CHUNK : (pc + 1) * _GATHER_PAGE_CHUNK]
        local = logical - pc * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1)
        page = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, page)

    row = c * chunk_size + tb * block_tokens + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
    col = w * topk_cap + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
    flat_element_index = row * topk + col

    _, scattered_page = _floor_divmod_const(flat_element_index * 104729, total_num_pages)
    _, scattered_offset = _floor_divmod_const(flat_element_index * 15485863, page_size)

    page = jnp.where(is_padding, scattered_page, page)
    token_offset = jnp.where(is_padding, scattered_offset, token_offset)

    out_ref[...] = page * page_size + token_offset


def _attention_kernel(
    kv_lens_ref, start_end_seq_idx_ref, sem_ids_ref, q_hbm_ref, cache_kv_nope_hbm_ref, cache_kv_rope_hbm_ref, *refs,
    sm_scale: float, k_scale: float = 1.0, batch_size: int = 1, preserve_suffix: bool = False,
    return_lse: bool = False, sparsecore_layout: bool = False, capped_windows: int | None = None,
    split_q: bool = False, lse_lane_dense: bool = False,
):
    q_pe_hbm_ref = None
    bq_pe_x2_ref = None
    if split_q:
        q_pe_hbm_ref = refs[0]
        bq_pe_x2_ref = refs[-1]
        refs = refs[1:-1]
    fix_refs = None
    if capped_windows is not None:
        assert sparsecore_layout
        fix_refs = refs[-6:]
        refs = refs[:-6]
    if return_lse:
        (
            _lse_in_hbm_ref, o_hbm_ref, lse_hbm_ref, bkv_nope_x2_ref, bkv_rope_x2_ref, bq_x2_ref, bo_x2_ref,
            blse_x2_ref, sems,
        ) = refs
    else:
        (o_hbm_ref, bkv_nope_x2_ref, bkv_rope_x2_ref, bq_x2_ref, bo_x2_ref, sems) = refs
        lse_hbm_ref = None
        blse_x2_ref = None

    assert q_hbm_ref.shape == o_hbm_ref.shape

    num_tokens, num_q_heads, head_dim = q_hbm_ref.shape
    o_dim = head_dim
    if split_q:
        assert q_pe_hbm_ref is not None
        head_dim = align_to(head_dim + q_pe_hbm_ref.shape[-1], 128)
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert kv_lens_ref.shape[0] == num_tokens
    bkv_sz = (
        cache_kv_nope_hbm_ref.shape[1]
        if sparsecore_layout
        else cache_kv_nope_hbm_ref.shape[1] // kv_cache_utils.WORD_BYTES
    )

    q_dtype = q_hbm_ref.dtype
    q_packing = get_dtype_packing(q_dtype)
    assert o_hbm_ref.dtype == q_dtype

    assert head_dim % 128 == 0
    assert num_q_heads % q_packing == 0

    start_seq_idx = start_end_seq_idx_ref[0]
    end_seq_idx = start_end_seq_idx_ref[1]
    if preserve_suffix:
        prefix_end = start_end_seq_idx_ref[2]

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def attention_step1_qk_softmax(q, kv, kv_len):
        assert len(q.shape) == 2
        assert len(kv.shape) == 2
        assert q.shape[0] % num_q_heads == 0
        assert q.shape[1] == head_dim
        assert kv.shape == (bkv_sz, head_dim)

        s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        s *= sm_scale
        if k_scale != 1.0:
            s *= k_scale

        kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)

        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp(s - m)
        l_sum = jnp.sum(p, axis=1, keepdims=True)

        return p, l_sum, m

    def attention_step2_pv(p, kv, l_sum):
        pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)

        if k_scale != 1.0:
            pv *= k_scale

        out = (
            lax.div(pv, l_sum)
            if q_dtype == jnp.float32
            else (pv * pl.reciprocal(l_sum, approx=True)).astype(q_dtype)
        )
        return out

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False):
        sem_nope = sems.at[0, bkv_sem_idx]
        sem_rope = sems.at[3, bkv_sem_idx]

        bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
        bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx, :]

        page_idx_start = seq_idx_start - start_seq_idx
        if not wait:
            _async_copy(
                cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)], bkv_nope_vmem_ref, sem_nope, wait,
            )
            _async_copy(
                cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)], bkv_rope_vmem_ref, sem_rope, wait,
            )
        else:
            dst_nope = bkv_nope_vmem_ref
            _async_copy(src=dst_nope, dst=dst_nope, sem=sem_nope, wait=True)
            dst_rope = bkv_rope_vmem_ref
            _async_copy(src=dst_rope, dst=dst_rope, sem=sem_rope, wait=True)

    def _fetch_bq_batch(seq_idx_start, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, :]

        if not wait:
            _async_copy(q_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], bq_vmem_ref, sem, wait)
            if split_q:
                _async_copy(
                    q_pe_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], bq_pe_x2_ref.at[bq_sem_idx, :], sem, wait,
                )
        else:
            _async_copy(src=bq_vmem_ref, dst=bq_vmem_ref, sem=sem, wait=True)
            if split_q:
                assert bq_pe_x2_ref is not None
                bq_pe_vmem_ref = bq_pe_x2_ref.at[bq_sem_idx, :]
                _async_copy(src=bq_pe_vmem_ref, dst=bq_pe_vmem_ref, sem=sem, wait=True)

    def _send_bo_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx, :]

        if preserve_suffix:
            rows = jnp.minimum(batch_size, prefix_end - seq_idx_start)
            _async_copy(vmem_ref.at[pl.ds(0, rows)], o_hbm_ref.at[pl.ds(seq_idx_start, rows)], sem, wait)
            return

        if not wait:
            _async_copy(vmem_ref, o_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], sem, wait)
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def _send_blse_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        assert blse_x2_ref is not None and lse_hbm_ref is not None
        sem = sems.at[4, bo_sem_idx]
        vmem_ref = blse_x2_ref.at[bo_sem_idx, :]

        if not wait:
            _async_copy(vmem_ref, lse_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], sem, wait)
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def start_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx)

    def wait_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, wait=True)

    def start_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx)

    def wait_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx, wait=True)

    def start_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx)

    def wait_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx, wait=True)

    def load_bq(bq_sem_idx, batch_idx):
        q = bq_x2_ref.at[bq_sem_idx, batch_idx][...]
        if split_q:
            q = jnp.concatenate([q, bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]], -1)
            if q.shape[-1] < head_dim:
                q = jnp.pad(q, ((0, 0), (0, head_dim - q.shape[-1])))
        return q

    def store_blse(bo_sem_idx, batch_idx, lse_col):
        """Stores one token's f32[num_q_heads, 1] log-sum-exp column."""
        assert blse_x2_ref is not None
        if not lse_lane_dense:
            blse_x2_ref.at[bo_sem_idx, batch_idx][...] = lse_col
            return
        eye_shape = (num_q_heads, num_q_heads)
        eye = lax.broadcasted_iota(jnp.int32, eye_shape, 0) == lax.broadcasted_iota(jnp.int32, eye_shape, 1)
        row = jnp.max(jnp.where(eye, jnp.broadcast_to(lse_col, eye_shape), -jnp.inf), axis=0, keepdims=True)
        tile_ref = blse_x2_ref.at[bo_sem_idx]
        if type(batch_idx) is int:
            tile_ref[pl.ds(batch_idx, 1), :] = row
        else:
            pick = lax.broadcasted_iota(jnp.int32, tile_ref.shape, 0) == batch_idx
            tile_ref[...] = jnp.where(pick, row, tile_ref[...])

    def load_bkv(bkv_sem_idx, batch_idx):
        return unpack_bkv(
            bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx], bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx],
            lambda: kv_lens_ref[batch_start_seq_idx + batch_idx],
        )

    def unpack_bkv(bkv_nope_ref, bkv_rope_ref, get_kv_len):
        bkv_nope = bkv_nope_ref[...]
        if sparsecore_layout:
            bkv_nope = pltpu.bitcast(bkv_nope, jnp.uint8)
        bkv_nope = bkv_nope.reshape(bkv_sz, nope_dim)
        bkv_nope = pltpu.bitcast(bkv_nope, jnp.float8_e4m3fn)

        bkv_rope = bkv_rope_ref[...]
        if sparsecore_layout:
            bkv_rope = pltpu.bitcast(bkv_rope, jnp.uint8)
            bkv_rope = bkv_rope.reshape(bkv_sz, 128)
        bkv_rope = pltpu.bitcast(bkv_rope, jnp.float8_e4m3fn)
        bkv = jnp.concatenate([bkv_nope, bkv_rope], axis=-1)

        if bkv.shape[-1] < head_dim:
            bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))

        kv_len = get_kv_len()
        k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
        bkv = jnp.where(k_span < kv_len, bkv, 0)
        return bkv

    def fixup_capped_overflow(bi_sem_idx, bo_sem_idx):
        """Recompute tokens with more than `bkv_sz` live rows (capped mode)."""
        assert fix_refs is not None and capped_windows is not None
        fix_nope_ref, fix_rope_ref, fix_m_ref, fix_l_ref, fix_acc_ref, fix_sems = fix_refs
        f32_min = jnp.finfo(jnp.float32).min
        chunk_rows = cache_kv_nope_hbm_ref.shape[0] // capped_windows

        def window_copies(local_idx, j, slot):
            row = j * chunk_rows + local_idx
            return (
                pltpu.make_async_copy(cache_kv_nope_hbm_ref.at[row], fix_nope_ref.at[slot], fix_sems.at[0, slot]),
                pltpu.make_async_copy(cache_kv_rope_hbm_ref.at[row], fix_rope_ref.at[slot], fix_sems.at[1, slot]),
            )

        def accumulate(q, kv, rem):
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(kv_span < rem, s, f32_min)
            m_prev = fix_m_ref[...]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            p = jnp.exp(s - m_new)
            alpha = jnp.exp(m_prev - m_new)
            fix_l_ref[...] = alpha * fix_l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
            fix_acc_ref[...] = alpha * fix_acc_ref[...] + jnp.einsum(
                "nm,md->nd", p, kv, preferred_element_type=jnp.float32
            )
            fix_m_ref[...] = m_new

        def fix_token(batch_idx, carry):
            seq_idx = batch_start_seq_idx + batch_idx
            kv_len = kv_lens_ref[seq_idx]

            @pl.when(kv_len > bkv_sz)
            def _fix():
                local_idx = seq_idx - start_seq_idx
                num_windows = cdiv(kv_len, bkv_sz)
                for cp in window_copies(local_idx, 1, 1):
                    cp.start()
                q = load_bq(bi_sem_idx, batch_idx)
                fix_m_ref[...] = jnp.full(fix_m_ref.shape, f32_min, jnp.float32)
                fix_l_ref[...] = jnp.zeros(fix_l_ref.shape, jnp.float32)
                fix_acc_ref[...] = jnp.zeros(fix_acc_ref.shape, jnp.float32)
                accumulate(
                    q,
                    unpack_bkv(
                        bkv_nope_x2_ref.at[bi_sem_idx, batch_idx], bkv_rope_x2_ref.at[bi_sem_idx, batch_idx],
                        lambda: kv_len,
                    ),
                    kv_len,
                )

                def window(j, window_carry):
                    slot = lax.rem(j, 2)

                    @pl.when(j + 1 < num_windows)
                    def _prefetch_next():
                        for cp in window_copies(local_idx, j + 1, 1 - slot):
                            cp.start()

                    for cp in window_copies(local_idx, j, slot):
                        cp.wait()
                    rem = kv_len - j * bkv_sz
                    kv = unpack_bkv(fix_nope_ref.at[slot], fix_rope_ref.at[slot], lambda: rem)
                    accumulate(q, kv, rem)
                    return window_carry

                lax.fori_loop(1, num_windows, window, 0)
                l_sum = fix_l_ref[...]
                pv = fix_acc_ref[...]
                if k_scale != 1.0:
                    pv *= k_scale
                out = (
                    lax.div(pv, l_sum)
                    if q_dtype == jnp.float32
                    else (pv * pl.reciprocal(l_sum, approx=True)).astype(q_dtype)
                )
                bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out[:, :o_dim]
                if return_lse:
                    store_blse(bo_sem_idx, batch_idx, fix_m_ref[...] + jnp.log(l_sum))

            return carry

        lax.fori_loop(0, batch_size, fix_token, 0)

    def process():
        def get_next_seq_ids(seq_idx, bi_sem_idx):
            next_seq_idx = seq_idx + batch_size
            next_bi_sem_idx = lax.select(bi_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bi_sem_idx

        bi_sem_idx = sem_ids_ref[0]
        next_seq_idx, next_bi_sem_idx = get_next_seq_ids(batch_start_seq_idx, bi_sem_idx)

        @pl.when(next_seq_idx < end_seq_idx)
        def prefetch_next_seq():
            sem_ids_ref[0] = next_bi_sem_idx
            start_fetch_bq_batch(next_seq_idx, next_bi_sem_idx)
            start_fetch_bkv_batch(next_seq_idx, next_bi_sem_idx)

        bo_sem_idx = sem_ids_ref[1]
        sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)

        prev_p = None
        prev_bkv = None
        prev_l_sum = None
        prev_m = None
        prev_out = None

        def write_blse(batch_idx, m, l_sum):
            if not return_lse:
                return
            store_blse(bo_sem_idx, batch_idx, m + jnp.log(l_sum))

        wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
        wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)

        @pl.when(pl.program_id(0) >= 2)
        def _wait_send():
            sent_start = batch_start_seq_idx - 2 * batch_size if preserve_suffix else batch_start_seq_idx
            wait_send_bo_batch(sent_start, bo_sem_idx)
            if return_lse:
                _send_blse_batch(batch_start_seq_idx, bo_sem_idx, wait=True)

        for batch_idx in range(batch_size):
            kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
            bkv = load_bkv(bi_sem_idx, batch_idx)
            bq = load_bq(bi_sem_idx, batch_idx)

            if prev_out is not None:
                bq = jnp.where(prev_out == jnp.inf, prev_out, bq)

            p, l_sum, m = attention_step1_qk_softmax(bq, bkv, kv_len)

            if prev_p is not None:
                assert prev_bkv is not None
                assert prev_l_sum is not None
                out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)

                bo_x2_ref.at[bo_sem_idx, batch_idx - 1][...] = out[:, :o_dim]
                write_blse(batch_idx - 1, prev_m, prev_l_sum)
                prev_out = out

            prev_p = p
            prev_bkv = bkv
            prev_l_sum = l_sum
            prev_m = m

        out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)
        bo_x2_ref.at[bo_sem_idx, batch_size - 1][...] = out[:, :o_dim]
        write_blse(batch_size - 1, prev_m, prev_l_sum)
        if capped_windows is not None:
            fixup_capped_overflow(bi_sem_idx, bo_sem_idx)
        start_send_bo_batch(batch_start_seq_idx, bo_sem_idx)
        if return_lse:
            _send_blse_batch(batch_start_seq_idx, bo_sem_idx)

    @pl.when(batch_start_seq_idx == start_seq_idx)
    def prologue():
        start_fetch_bq_batch(batch_start_seq_idx, 0)
        start_fetch_bkv_batch(batch_start_seq_idx, 0)

    process()

    @pl.when(batch_end_seq_idx == end_seq_idx - 1)
    def epilogue():
        last_even = (pl.num_programs(0) - 1) // 2 * 2
        sent_start = start_seq_idx + last_even * batch_size if preserve_suffix else 0
        wait_send_bo_batch(sent_start, 0)
        if return_lse:
            _send_blse_batch(0, 0, wait=True)

        @pl.when(pl.num_programs(0) >= 2)
        def _wait_1():
            last_odd = (pl.num_programs(0) - 2) // 2 * 2 + 1
            sent_start = start_seq_idx + last_odd * batch_size if preserve_suffix else 0
            wait_send_bo_batch(sent_start, 1)
            if return_lse:
                _send_blse_batch(0, 1, wait=True)
