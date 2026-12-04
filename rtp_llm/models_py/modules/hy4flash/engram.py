"""Hy4-flash Engram memory layer (hash n-gram lookup, oracle implementation).

Reference (modular_hy_v4_flash.py:716-851, transformers PR #50903 @ c2ec850):

  * normalized-vocabulary map: ``lookup_table`` int32 [lookup_table_size]
    maps token ids to normalized ids; ids beyond the table read as pad.
  * hash multipliers: per layer, drawn from NumPy's default_rng seeded with
    ``engram_seed + 10007 * layer_id_one_based``, bounded by
    int64max // compressed_vocab_size // 2, forced odd.  (The compressed
    vocab size is the loaded map's max + 1; for the identity map that is the
    table length.)
  * hash: ``mixed = normalized_id * multiplier`` per n-gram slot; the
    n-gram's slots are XOR-combined; each of the 8 heads per order reduces
    the mix modulo its prime.
  * table: ONE embedding per layer, rows = sum of the 16 primes, width 96
    (768 / 8 heads); a head's slice starts at the cumulative offset.
  * fp8 round-trip: looked-up rows are fake-quantized e4m3 with a per-row
    amax scale (training-time contract).
  * per-head RMSNorm (16 of them), concat → [B, S, 1536].
  * output: value_proj (1536→C) main signal under unified_pre_gamma ×
    unweighted-rms; per-hc-channel gate = sigmoid(signed-sqrt(key_c ·
    query_c / √C)); branch = per-hc scale × main; result
    ``gates ⊙ main + branch`` as a [B, S, N, C] residual; masked positions
    zero.

The hash tables and projections are host-staged in production (dsv41
HostEngramEmbedding precedent — they are deliberately NOT loader weights),
so this module takes a string-keyed ``weights`` dict:

  value_proj_w [C, 1536]    value_proj_b [C]
  key_projs   [N][C, 1536]  key_biases [N][C]
  norm_key    [N][C]        norm_query  [N][C]
  head_norms  [16][96]      pre_gamma [C]     per_hc_scales [N][C]
plus ``table`` [sum(primes), 96] and ``lookup_table`` int32.

ROW SHARD (R9, the SGLang srt/layers/engram.py "all_reduce" lookup
design): under module-TP the constructor slices the table to this rank's
contiguous window of the GLOBAL hash-id space (whole per-head subtables
when the head count divides tp_size, else the equal-row split —
``shard_range``); the gather reads only local rows (misses contribute
exact zero and never touch host RAM) and ONE Group.TP all-reduce over the
gathered embedding rows reassembles the full rows on every rank BEFORE
the norms/gates. The lookup output carries the -0 normalization
(``where(out == 0.0, 0.0, out)`` — the bf16 zero sign is the one bit an
exactly-one-owner sum cannot preserve), so the reassembly equals the
direct full-table read bit for bit. At TP8 the host table drops 61.5 ->
7.7 GiB per rank (the full model's 4 engram layers, ~165M rows x
100 B/row: 8 replicated copies ~ 492 GiB node RAM -> the table exactly
once); the tp1 shard is the identity, so every tp1 test and golden is
byte-identical with no flag.
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _engram_per_head_rmsnorm_kernel(
        emb_ptr,  # *[T, N_HEAD, HEAD_DIM] contiguous
        w_ptr,  # *[N_HEAD, HEAD_DIM] contiguous
        out_ptr,  # *[T, N_HEAD, HEAD_DIM] contiguous
        eps,
        N_HEAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fuses all N_HEAD (16) per-head RMSNorms + stack/flatten into ONE launch."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, BLOCK_D)
        dmask = d < HEAD_DIM
        row_off = (pid_t * N_HEAD + pid_h) * HEAD_DIM
        x = tl.load(emb_ptr + row_off + d, mask=dmask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / HEAD_DIM
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + pid_h * HEAD_DIM + d, mask=dmask, other=0.0).to(tl.float32)
        y = x * inv * w
        tl.store(out_ptr + row_off + d, y.to(out_ptr.dtype.element_ty), mask=dmask)

    @triton.jit(do_not_specialize=["eps", "rsqrt_c"])
    def _engram_gate_out_kernel(
        kv_all_ptr,  # *[T, (N+1)*C] contiguous (concatenated key_projs + value_proj GEMM out)
        kv_bias_ptr,  # *[(N+1)*C] contiguous
        streams_ptr,  # *[T, N, C] contiguous
        norm_key_ptr,  # *[N, C] contiguous
        norm_query_ptr,  # *[N, C] contiguous
        pre_gamma_ptr,  # *[C] contiguous
        scales_ptr,  # *[N, C] contiguous
        mask_ptr,  # *bool [T] contiguous
        out_ptr,  # *[T, N, C] contiguous
        eps,
        rsqrt_c,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fuses engram gate + out computation (grid=(T, N), masked early-out)."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, BLOCK_C)
        dmask = d < C
        live = tl.load(mask_ptr + pid_t) != 0
        if not live:
            tl.store(
                out_ptr + (pid_t * N + pid_c) * C + d,
                tl.zeros((BLOCK_C,), dtype=out_ptr.dtype.element_ty),
                mask=dmask,
            )
            return

        kv_off = (pid_t * (N + 1) + pid_c) * C
        b_off = pid_c * C
        k_gemm = tl.load(kv_all_ptr + kv_off + d, mask=dmask, other=0.0).to(tl.float32)
        k_bias = tl.load(kv_bias_ptr + b_off + d, mask=dmask, other=0.0).to(tl.float32)
        k_in = (k_gemm + k_bias).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k_in * k_in, axis=0) / C + eps)
        nk = tl.load(norm_key_ptr + b_off + d, mask=dmask, other=0.0).to(tl.float32)
        key = (k_in * k_inv * nk).to(kv_all_ptr.dtype.element_ty).to(tl.float32)

        q_off = (pid_t * N + pid_c) * C
        q_in = tl.load(streams_ptr + q_off + d, mask=dmask, other=0.0).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_in * q_in, axis=0) / C + eps)
        nq = tl.load(norm_query_ptr + b_off + d, mask=dmask, other=0.0).to(tl.float32)
        query = (q_in * q_inv * nq).to(streams_ptr.dtype.element_ty).to(tl.float32)

        prod = (key * query).to(streams_ptr.dtype.element_ty).to(tl.float32)
        g = (
            (tl.sum(prod, axis=0) * rsqrt_c)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        g_abs = tl.maximum(tl.abs(g), 1e-6)
        g_sgn = tl.where(g > 0.0, 1.0, tl.where(g < 0.0, -1.0, 0.0))
        gc = (
            tl.sigmoid(tl.sqrt(g_abs) * g_sgn)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        v_off = (pid_t * (N + 1) + N) * C
        vb_off = N * C
        m_gemm = tl.load(kv_all_ptr + v_off + d, mask=dmask, other=0.0).to(tl.float32)
        m_bias = tl.load(kv_bias_ptr + vb_off + d, mask=dmask, other=0.0).to(tl.float32)
        m_raw = (m_gemm + m_bias).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
        m_inv = (
            tl.rsqrt(tl.sum(m_raw * m_raw, axis=0) / C + eps)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        pg = tl.load(pre_gamma_ptr + d, mask=dmask, other=0.0).to(tl.float32)
        m_normed = (m_raw * m_inv).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
        main = (pg * m_normed).to(kv_all_ptr.dtype.element_ty).to(tl.float32)

        sc = tl.load(scales_ptr + b_off + d, mask=dmask, other=0.0).to(tl.float32)
        br = (sc * main).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
        o = (gc * main + br).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + (pid_t * N + pid_c) * C + d, o, mask=dmask)

    @triton.jit(do_not_specialize=["eps", "rsqrt_c"])
    def _engram_gate_out_3072_kernel(
        kv_all_ptr,  # *[T, (N+1)*3072] contiguous
        kv_bias_ptr,  # *[(N+1)*3072] contiguous
        streams_ptr,  # *[T, N, 3072] contiguous
        norm_key_ptr,  # *[N, 3072] contiguous
        norm_query_ptr,  # *[N, 3072] contiguous
        pre_gamma_ptr,  # *[3072] contiguous
        scales_ptr,  # *[N, 3072] contiguous
        mask_ptr,  # *bool [T] contiguous
        out_ptr,  # *[T, N, 3072] contiguous
        eps,
        rsqrt_c,
        N: tl.constexpr,
    ):
        """Unmasked 3x1024-tile fused gate+out for C=3072 (1D fast-c grid for L2 value-row reuse)."""
        pid = tl.program_id(0).to(tl.int64)
        pid_t = pid // N
        pid_c = pid % N
        d0 = tl.arange(0, 1024)
        d1 = d0 + 1024
        d2 = d0 + 2048
        out_base = out_ptr + (pid_t * N + pid_c) * 3072
        live = tl.load(mask_ptr + pid_t) != 0
        if not live:
            zeros = tl.zeros((1024,), dtype=out_ptr.dtype.element_ty)
            tl.store(out_base + d0, zeros)
            tl.store(out_base + d1, zeros)
            tl.store(out_base + d2, zeros)
            return

        kv_base = kv_all_ptr + (pid_t * (N + 1) + pid_c) * 3072
        b_base = pid_c * 3072
        k0 = (
            (
                tl.load(kv_base + d0).to(tl.float32)
                + tl.load(kv_bias_ptr + b_base + d0).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        k1 = (
            (
                tl.load(kv_base + d1).to(tl.float32)
                + tl.load(kv_bias_ptr + b_base + d1).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        k2 = (
            (
                tl.load(kv_base + d2).to(tl.float32)
                + tl.load(kv_bias_ptr + b_base + d2).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        k_inv = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1 + k2 * k2, axis=0) / 3072.0 + eps)
        key0 = (
            (k0 * k_inv * tl.load(norm_key_ptr + b_base + d0).to(tl.float32))
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        key1 = (
            (k1 * k_inv * tl.load(norm_key_ptr + b_base + d1).to(tl.float32))
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        key2 = (
            (k2 * k_inv * tl.load(norm_key_ptr + b_base + d2).to(tl.float32))
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        q_base = streams_ptr + (pid_t * N + pid_c) * 3072
        q0 = tl.load(q_base + d0).to(tl.float32)
        q1 = tl.load(q_base + d1).to(tl.float32)
        q2 = tl.load(q_base + d2).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1 + q2 * q2, axis=0) / 3072.0 + eps)
        qry0 = (
            (q0 * q_inv * tl.load(norm_query_ptr + b_base + d0).to(tl.float32))
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        qry1 = (
            (q1 * q_inv * tl.load(norm_query_ptr + b_base + d1).to(tl.float32))
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        qry2 = (
            (q2 * q_inv * tl.load(norm_query_ptr + b_base + d2).to(tl.float32))
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        p0 = (key0 * qry0).to(streams_ptr.dtype.element_ty).to(tl.float32)
        p1 = (key1 * qry1).to(streams_ptr.dtype.element_ty).to(tl.float32)
        p2 = (key2 * qry2).to(streams_ptr.dtype.element_ty).to(tl.float32)
        g = (
            (tl.sum(p0 + p1 + p2, axis=0) * rsqrt_c)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        g_abs = tl.maximum(tl.abs(g), 1e-6)
        g_sgn = tl.where(g > 0.0, 1.0, tl.where(g < 0.0, -1.0, 0.0))
        gc = (
            tl.sigmoid(tl.sqrt(g_abs) * g_sgn)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        v_base = kv_all_ptr + (pid_t * (N + 1) + N) * 3072
        vb_base = N * 3072
        m0 = (
            (
                tl.load(v_base + d0).to(tl.float32)
                + tl.load(kv_bias_ptr + vb_base + d0).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        m1 = (
            (
                tl.load(v_base + d1).to(tl.float32)
                + tl.load(kv_bias_ptr + vb_base + d1).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        m2 = (
            (
                tl.load(v_base + d2).to(tl.float32)
                + tl.load(kv_bias_ptr + vb_base + d2).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        m_inv = (
            tl.rsqrt(tl.sum(m0 * m0 + m1 * m1 + m2 * m2, axis=0) / 3072.0 + eps)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        mn0 = (
            (
                tl.load(pre_gamma_ptr + d0).to(tl.float32)
                * (m0 * m_inv).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        mn1 = (
            (
                tl.load(pre_gamma_ptr + d1).to(tl.float32)
                * (m1 * m_inv).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        mn2 = (
            (
                tl.load(pre_gamma_ptr + d2).to(tl.float32)
                * (m2 * m_inv).to(kv_all_ptr.dtype.element_ty).to(tl.float32)
            )
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        br0 = (
            (tl.load(scales_ptr + b_base + d0).to(tl.float32) * mn0)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        br1 = (
            (tl.load(scales_ptr + b_base + d1).to(tl.float32) * mn1)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        br2 = (
            (tl.load(scales_ptr + b_base + d2).to(tl.float32) * mn2)
            .to(kv_all_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        tl.store(out_base + d0, (gc * mn0 + br0).to(out_ptr.dtype.element_ty))
        tl.store(out_base + d1, (gc * mn1 + br1).to(out_ptr.dtype.element_ty))
        tl.store(out_base + d2, (gc * mn2 + br2).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _engram_hash_ngrams_kernel(
        tok_ptr,  # *i32/i64 [T, MAX_NGRAM] contiguous
        lookup_ptr,  # *i32 [TABLE_SIZE]
        mult_ptr,  # *i64 [MAX_NGRAM]
        mod_ptr,  # *i64 [HEADS]
        off_ptr,  # *i64 [HEADS] (unused if not HAS_OFFSETS)
        pad_ptr,  # *i32/i64 [1]
        out_ptr,  # *i64 [T, HEADS]
        T,
        TABLE_SIZE,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        BT: tl.constexpr,
        HAS_OFFSETS: tl.constexpr,
    ):
        """Fused hash_ngrams + optional shard offsets add in ONE launch."""
        pid_t = tl.program_id(0).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        pad_c = tl.load(pad_ptr).to(tl.int64)
        # First ngram slot (always needed across all orders)
        tok0 = tl.load(tok_ptr + t * MAX_NGRAM, mask=tmask, other=0).to(tl.int64)
        idx0 = tl.where(tok0 < 0, tok0 + TABLE_SIZE, tok0)
        idx0 = tl.where((idx0 >= 0) & (idx0 < TABLE_SIZE), idx0, 0)
        c0 = tl.where(
            tok0 < TABLE_SIZE,
            tl.load(lookup_ptr + idx0, mask=tmask, other=0).to(tl.int64),
            pad_c,
        )
        m0 = tl.load(mult_ptr).to(tl.int64)
        mix = c0 * m0
        offs_p = tl.arange(0, N_HEAD_PER)
        for ngram_size in tl.static_range(2, MAX_NGRAM + 1):
            tok_n = tl.load(
                tok_ptr + t * MAX_NGRAM + (ngram_size - 1), mask=tmask, other=0
            ).to(tl.int64)
            idx_n = tl.where(tok_n < 0, tok_n + TABLE_SIZE, tok_n)
            idx_n = tl.where((idx_n >= 0) & (idx_n < TABLE_SIZE), idx_n, 0)
            c_n = tl.where(
                tok_n < TABLE_SIZE,
                tl.load(lookup_ptr + idx_n, mask=tmask, other=0).to(tl.int64),
                pad_c,
            )
            mn = tl.load(mult_ptr + (ngram_size - 1)).to(tl.int64)
            mix = mix ^ (c_n * mn)
            order_start = (ngram_size - 2) * N_HEAD_PER
            mods = tl.load(mod_ptr + order_start + offs_p).to(tl.int64)
            rem = mix[:, None] % mods[None, :]
            rem = tl.where(
                (rem != 0) & ((rem < 0) != (mods[None, :] < 0)),
                rem + mods[None, :],
                rem,
            )
            if HAS_OFFSETS:
                rem = (
                    rem + tl.load(off_ptr + order_start + offs_p).to(tl.int64)[None, :]
                )
            tl.store(
                out_ptr + t[:, None] * HEADS + order_start + offs_p[None, :],
                rem,
                mask=tmask[:, None],
            )


def _engram_next_pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _launch_engram_gate_out(
    kv_all: torch.Tensor,
    kv_proj_b: torch.Tensor,
    streams_3d: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    pre_gamma: torch.Tensor,
    per_hc_scales_w: torch.Tensor,
    mask_flat: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    T: int,
    N: int,
    C: int,
) -> None:
    rsqrt_c = C**-0.5
    if C == 3072 and T >= 64:
        _engram_gate_out_3072_kernel[(T * N,)](
            kv_all,
            kv_proj_b,
            streams_3d,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            per_hc_scales_w,
            mask_flat,
            out,
            eps,
            rsqrt_c,
            N=N,
            num_warps=4,
        )
        return
    block_c = _engram_next_pow2(max(C, 16))
    n_warps_c = 16 if block_c >= 8192 else (8 if block_c >= 2048 else 4)
    _engram_gate_out_kernel[(T, N)](
        kv_all,
        kv_proj_b,
        streams_3d,
        norm_key_w,
        norm_query_w,
        pre_gamma,
        per_hc_scales_w,
        mask_flat,
        out,
        eps,
        rsqrt_c,
        N=N,
        C=C,
        BLOCK_C=block_c,
        num_warps=n_warps_c,
    )


def draw_hash_multipliers(
    seed: int, layer_id_one_based: int, compressed_vocab_size: int
) -> torch.Tensor:
    """Reference draw (modular:791-797): bounded odd int64 multipliers."""
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    generator = np.random.default_rng(seed + 10007 * layer_id_one_based)
    drawn = generator.integers(0, half_bound, size=3, dtype=np.int64)
    return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Reference fake-quant (modular:846-851): per-vector e4m3 amax scaling."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(
        x.dtype
    ) * scale
    return x + (quantized - x).detach()


def shard_range(
    num_rows: int,
    column_bounds: List[int],
    tp_rank: int,
    tp_size: int,
) -> Tuple[int, int]:
    """This rank's [start, end) rows of the engram table (SGLang
    srt/layers/engram.py ``shard_range`` port).

    ``column_bounds`` are the per-head subtable boundaries (``offsets``
    plus the total row count). When the head count divides tp_size a rank
    owns WHOLE per-head subtables (bounds-aligned windows); otherwise the
    equal-row split ``num_rows * rank // tp_size``. Exactly one rank owns
    each row either way — the shard partitions the GLOBAL hash-id space
    BY ID, never by rehashing — so the zero-fill + all-reduce lookup is
    bitwise independent of the choice. ``tp_size <= 1`` is the identity
    [0, num_rows). Requires ``0 <= tp_rank < tp_size`` (the caller
    validates; a bad rank would index the bounds out of range)."""
    if tp_size <= 1:
        return 0, int(num_rows)
    if column_bounds[-1] != num_rows:
        raise ValueError(
            f"HY4_ENGRAM_SHARD_BOUNDS: the table has {num_rows} rows but the "
            f"head boundaries end at {column_bounds[-1]}"
        )
    columns = len(column_bounds) - 1
    if columns % tp_size == 0:
        per_rank = columns // tp_size
        return int(column_bounds[tp_rank * per_rank]), int(
            column_bounds[(tp_rank + 1) * per_rank]
        )
    return num_rows * tp_rank // tp_size, num_rows * (tp_rank + 1) // tp_size


def _owned_local_ids(
    ids: torch.Tensor, row_start: int, rows_local: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Global table ids -> (safe local index, owned mask) for this rank's
    window [row_start, row_start + rows_local).

    Misses index row 0 and are zeroed by the caller — they must never
    read another rank's rows. At tp1 (row_start 0, rows_local = all rows)
    the mask is all-true and the local ids ARE the global ids, so the
    eager gather runs the degenerate identity."""
    local = ids - row_start
    owned = (local >= 0) & (local < rows_local)
    return local.masked_fill(~owned, 0), owned


def _canonical_zeros(rows: torch.Tensor) -> torch.Tensor:
    """The -0 normalization (SGLang srt/layers/engram.py, the CUDA side of
    its sharded-lookup contract): ``where(out == 0.0, 0.0, out)``.

    Why: the sharded reassembly sums the owner's row with (tp - 1) exact
    +0.0 miss fills, and in round-to-nearest ``(-0.0) + (+0.0) = +0.0``
    — an element that dequantizes to -0.0 would come back +0.0, a
    value-equal but BIT-different result vs the direct full-table read.
    Canonicalizing the sign of zero on the LOOKUP OUTPUT — every path,
    tp1 included (the lookup is one op; the UVA kernel applies the same
    where) — makes zero-fill + all-reduce == direct read bit for bit.
    ``x == 0.0`` is true for both zero signs and false for NaN, so the
    where never touches a nonzero value, and the sign of zero is
    invisible to every value-level consumer downstream (norms, gates,
    golden tolerances)."""
    return torch.where(rows == 0.0, 0.0, rows)


def hash_ngrams(
    ngram_tokens: torch.Tensor,
    lookup_table: torch.Tensor,
    multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    max_ngram_size: int,
    n_head_per_ngram: int,
    pad_compressed: torch.Tensor,
    *,
    offsets: torch.Tensor = None,
) -> torch.Tensor:
    """ngram_tokens [B, S, max_ngram] -> hash ids [B, S, heads].

    ``pad_compressed`` is the lookup table's entry for the engram pad id
    (reference hash_ngrams, modeling_hy_v4_flash.py:761-762: out-of-table
    ids read as ``lookup_table[pad_id]``, NOT literal 0 — the table is a
    normalized-vocabulary map, not the identity).
    """
    n_heads = (max_ngram_size - 1) * n_head_per_ngram
    if (
        _HAS_TRITON
        and not torch.is_grad_enabled()
        and ngram_tokens.is_cuda
        and lookup_table.is_cuda
        and multipliers.is_cuda
        and head_vocab_sizes.is_cuda
        and pad_compressed.is_cuda
        and torch.version.hip is None
        and ngram_tokens.dim() >= 2
        and ngram_tokens.shape[-1] == max_ngram_size
        and max_ngram_size >= 2
        and n_head_per_ngram in (1, 2, 4, 8, 16, 32)
        and int(head_vocab_sizes.numel()) == n_heads
        and int(multipliers.numel()) == max_ngram_size
        and ngram_tokens.dtype in (torch.int32, torch.int64)
        and (
            offsets is None
            or (
                offsets.is_cuda
                and offsets.is_contiguous()
                and int(offsets.numel()) == n_heads
            )
        )
    ):
        flat = ngram_tokens.reshape(-1, max_ngram_size).contiguous()
        T = int(flat.shape[0])
        out = torch.empty((T, n_heads), dtype=torch.long, device=ngram_tokens.device)
        if T > 0:
            bt = 1 if T < 32 else 32
            _engram_hash_ngrams_kernel[(triton.cdiv(T, bt),)](
                flat,
                lookup_table.contiguous(),
                multipliers.contiguous(),
                head_vocab_sizes.contiguous(),
                offsets if offsets is not None else out,
                pad_compressed.reshape(-1),
                out,
                T,
                int(lookup_table.shape[0]),
                MAX_NGRAM=max_ngram_size,
                N_HEAD_PER=n_head_per_ngram,
                HEADS=n_heads,
                BT=bt,
                HAS_OFFSETS=offsets is not None,
                num_warps=1 if bt == 1 else 4,
            )
        return out.view(*ngram_tokens.shape[:-1], n_heads)
    table_size = lookup_table.shape[0]
    compressed = lookup_table[ngram_tokens.clamp(max=table_size - 1).long()]
    compressed = torch.where(ngram_tokens < table_size, compressed, pad_compressed)
    mixed = compressed.long() * multipliers
    hash_ids = []
    for ngram_size in range(2, max_ngram_size + 1):
        mix = mixed[..., 0]
        for offset in range(1, ngram_size):
            mix = torch.bitwise_xor(mix, mixed[..., offset])
        order_start = (ngram_size - 2) * n_head_per_ngram
        moduli = head_vocab_sizes[order_start : order_start + n_head_per_ngram]
        hash_ids.append(mix.unsqueeze(-1) % moduli)
    res = torch.cat(hash_ids, dim=-1)
    if offsets is not None:
        return res + offsets
    return res


class _HashInputs:
    """Immutable hash inputs pinned to one device (lazy, cached).

    ``.to(device)`` on a host tensor whose device already matches returns
    the tensor itself, so a ``cpu`` cache entry is the identity — the
    module oracle path is byte-identical. A ``cuda`` entry is built once
    (the eager datatype-probe forward precedes CUDA graph capture, so the
    one-time pageable H2D of the 41 MiB lookup map never lands inside a
    capture region)."""

    __slots__ = (
        "lookup",
        "multipliers",
        "head_vocab_sizes",
        "pad_compressed",
        "offsets",
    )


def _build_hash_inputs(layer, device) -> _HashInputs:
    state = _HashInputs.__new__(_HashInputs)
    state.lookup = layer.lookup_table.to(device).contiguous()
    state.multipliers = layer.multipliers.to(device).contiguous()
    state.head_vocab_sizes = layer.head_vocab_sizes.to(device).contiguous()
    state.pad_compressed = layer.pad_compressed.to(device).contiguous()
    state.offsets = layer.offsets.to(device).contiguous()
    return state


class _CudaLookupState:
    """UVA-registered LOCAL table shard + device hash inputs for one CUDA
    device (under tp>1 only this rank's rows are pinned; the registered
    window is [row_start, row_end) of the global id space)."""

    __slots__ = ("device", "weight", "scales", "num_sms", "hash_tensors", "_finalizers")

    def __init__(self, device, weight, scales, num_sms, hash_tensors, finalizers):
        self.device = device
        self.weight = weight
        self.scales = scales
        self.num_sms = num_sms
        self.hash_tensors = hash_tensors
        self._finalizers = finalizers


class Hy4EngramLayer:
    def __init__(
        self,
        args,
        layer_id: int,
        weights: Dict[str, object],
        table: Optional[torch.Tensor],
        lookup_table: torch.Tensor,
        *,
        prequant_qs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        self.args = args
        self.layer_id = layer_id
        one_based = layer_id + 1
        self.n = args.hc_mult
        self.c = args.dim
        self.eps = args.norm_eps
        self.primes: List[int] = list(args.engram_head_vocab_flat(layer_id))
        self.head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        self.engram_size = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        self.max_ngram = args.engram_max_ngram
        self.n_head = len(self.primes)
        self.n_head_per_ngram = args.engram_n_head_per_ngram
        self.lookup_table = lookup_table
        # REF configuration validates engram_pad_id < engram_lookup_table_size
        # (configuration_hy_v4_flash.py:290); out-of-table tokens hash as
        # lookup_table[pad_id] (the pad's NORMALIZED id, not literal 0).
        if not 0 <= int(args.engram_pad_id) < int(lookup_table.shape[0]):
            raise ValueError(
                f"engram_pad_id {int(args.engram_pad_id)} outside the lookup "
                f"table of {int(lookup_table.shape[0])} entries"
            )
        self.pad_compressed = lookup_table[int(args.engram_pad_id)]
        self.head_vocab_sizes = torch.tensor(self.primes, dtype=torch.long)
        self.multipliers = draw_hash_multipliers(
            args.engram_seed, one_based, int(lookup_table.max().item()) + 1
        )
        offsets = [0]
        for prime in self.primes[:-1]:
            offsets.append(offsets[-1] + prime)
        self.offsets = torch.tensor(offsets, dtype=torch.long)
        expected_table_shape = (sum(self.primes), self.head_dim)
        # ROW SHARD (R9): slice to this rank's window of the GLOBAL hash-id
        # space [0, sum(primes)). The constructor still VALIDATES the full
        # table (the loader contract — the desc hands every rank the full
        # bf16 table and the slice happens here, where the TP rank is
        # known). The gather then reads local rows only and the embedding
        # all-reduce inside ``_lookup`` reassembles the full rows on every
        # rank — the tp1 window is the identity, so unsharded consumers
        # are byte-identical with no flag.
        self.tp_size = int(args.tp_size or 1)
        self.tp_rank = int(args.tp_rank or 0)
        self.tp_all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        if not 0 <= self.tp_rank < max(self.tp_size, 1):
            raise ValueError(
                f"HY4_ENGRAM_SHARD_RANK: tp_rank {self.tp_rank} outside "
                f"[0, {self.tp_size})"
            )
        if self.tp_size > 1 and int(args.dp_size or 1) > 1:
            raise ValueError(
                "HY4_ENGRAM_SHARD_DP: the sharded engram lookup requires "
                "identical hash ids on every rank (replicated n-gram windows); "
                "dp>1 splits them (SGLang's _dp_* lookup variants are the "
                "reference if a DP lane ever lands)"
            )
        self.fp8 = args.engram_fp8_embedding
        self.table = None
        self.table_q = None
        self.table_s = None
        if prequant_qs is not None:
            if self.tp_size != 1:
                raise ValueError(
                    "HY4_ENGRAM_PREQUANT_TP: shared prequant_qs requires tp_size == 1"
                )
            table_q, table_s = prequant_qs
            if tuple(table_q.shape) != expected_table_shape or tuple(table_s.shape) != (
                expected_table_shape[0],
            ):
                raise ValueError(
                    f"engram prequant_qs shape {(tuple(table_q.shape), tuple(table_s.shape))} "
                    f"!= expected {(expected_table_shape, (expected_table_shape[0],))}"
                )
            self.row_start = 0
            self.row_end = expected_table_shape[0]
            self.rows_local = self.row_end
            self.table_q = table_q
            self.table_s = table_s
            self._table_dtype = torch.bfloat16
            self.fp8 = True
        else:
            if table is None:
                raise ValueError(
                    "Hy4EngramLayer requires table when prequant_qs is None"
                )
            if table.shape != expected_table_shape:
                raise ValueError(
                    f"engram table {tuple(table.shape)} != {expected_table_shape}"
                )
            total_rows = int(table.shape[0])
            self.row_start, self.row_end = shard_range(
                total_rows, offsets + [sum(self.primes)], self.tp_rank, self.tp_size
            )
            self.rows_local = self.row_end - self.row_start
            if (self.row_start, self.row_end) != (0, total_rows):
                # .clone() (NOT .contiguous(): a row slice of a contiguous
                # table already IS contiguous, so that would return the view
                # and pin the full-table storage) — the memory point of the
                # shard: at TP8 this rank keeps ~1/8 of the bf16 bytes (the
                # desc drops its own reference to the full table right after
                # the constructor returns; see ``_load_engram_layers``).
                table = table[self.row_start : self.row_end].clone()
            self.table = table
            self._table_dtype = table.dtype
            if self.fp8:
                info = torch.finfo(torch.float8_e4m3fn)
                rows = int(table.shape[0])
                q = torch.empty(
                    table.shape, dtype=torch.float8_e4m3fn, device=table.device
                )
                s = torch.empty(rows, dtype=torch.float32, device=table.device)
                chunk = 8_388_608  # 2^23 rows -> ~3 GiB fp32 transient
                for begin in range(0, rows, chunk):
                    end = min(begin + chunk, rows)
                    t = table[begin:end].float()
                    cs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
                    q[begin:end] = (
                        (t / cs).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
                    )
                    s[begin:end] = cs.squeeze(-1)
                    del t, cs
                self.table_q = q
                self.table_s = s
                self.table = None  # free the local bf16 slice (halves host memory)

        self.value_proj_w = weights["value_proj_w"]
        self.value_proj_b = weights["value_proj_b"]
        self.key_projs = list(weights["key_projs"])
        self.key_biases = list(weights["key_biases"])
        self.norm_key = list(weights["norm_key"])
        self.norm_query = list(weights["norm_query"])
        self.head_norms = list(weights["head_norms"])
        self.pre_gamma = weights["pre_gamma"]
        self.per_hc_scales = list(weights["per_hc_scales"])
        if len(self.key_projs) != self.n or len(self.head_norms) != self.n_head:
            raise ValueError("engram weights do not match the layer layout")
        # Packed weight views for fused CUDA execution (16x head norms -> 1 kernel,
        # 4x key_projs + value_proj -> 1 concatenated GEMM, 4x gate chains -> 1 kernel).
        self._fused_weights = self._pack_fused_weights()
        # Graph-safety state (lazy): device-cached hash inputs + the
        # UVA-registered big table. Both are built on the FIRST CUDA
        # forward — the engine's eager datatype-probe forward always
        # precedes capture (CudaGraphRunner::initCapture), so the
        # registration and the one-time H2D never run inside a capture.
        self._hash_dev_cache: Dict[torch.device, _HashInputs] = {}
        self._cuda_state: _CudaLookupState | None = None

    def _pack_fused_weights(self):
        """Pack per-head norms and concatenated key+value projections when
        all projection weights live on CUDA with matching dtypes."""
        if not (_HAS_TRITON and self.value_proj_w.is_cuda):
            return None
        dev = self.value_proj_w.device
        proj_dtype = self.value_proj_w.dtype
        all_projs = self.key_projs + [self.value_proj_w]
        all_biases = self.key_biases + [self.value_proj_b]
        if any(p.device != dev or p.dtype != proj_dtype for p in all_projs):
            return None
        if any(b.device != dev or b.dtype != proj_dtype for b in all_biases):
            return None
        if any(
            w.device != dev
            for w in self.head_norms
            + self.norm_key
            + self.norm_query
            + self.per_hc_scales
        ):
            return None
        if self.pre_gamma.device != dev:
            return None
        if self.c > 8192 or self.head_dim > 512:
            return None
        head_norms_w = torch.stack(self.head_norms, dim=0).contiguous()
        kv_proj_w = torch.cat(all_projs, dim=0).contiguous()
        kv_proj_b = torch.cat(all_biases, dim=0).contiguous()
        norm_key_w = torch.stack(self.norm_key, dim=0).contiguous()
        norm_query_w = torch.stack(self.norm_query, dim=0).contiguous()
        per_hc_scales_w = torch.stack(self.per_hc_scales, dim=0).contiguous()
        pre_gamma = self.pre_gamma.contiguous()
        return (
            head_norms_w,
            kv_proj_w,
            kv_proj_b,
            norm_key_w,
            norm_query_w,
            per_hc_scales_w,
            pre_gamma,
        )

    def _hash_tensors(self, device: torch.device) -> _HashInputs:
        if device not in self._hash_dev_cache:
            self._hash_dev_cache[device] = _build_hash_inputs(self, device)
        return self._hash_dev_cache[device]

    def _cuda_lookup_state(self, device: torch.device) -> _CudaLookupState:
        """UVA-registered table for ``device``, built lazily (see
        ``_CudaLookupState``). Fails LOUD on a late init under capture —
        that would mean the eager probe was skipped, and the registration
        (a device-synchronizing call) must never run inside a capture."""
        state = self._cuda_state
        if state is None or state.device != device:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "HY4_ENGRAM_UVA_LATE_INIT: UVA table registration ran inside CUDA graph capture"
                )
            from rtp_llm.models_py.modules.hy4flash import _engram_uva

            if self.table_q.numel() == 0:
                state = _CudaLookupState(
                    device,
                    None,
                    None,
                    torch.cuda.get_device_properties(device).multi_processor_count,
                    self._hash_tensors(device),
                    (),
                )
            else:
                w_view, w_fin = _engram_uva.register_host_tensor(
                    self.table_q.view(torch.uint8), device, "|u1"
                )
                s_view, s_fin = _engram_uva.register_host_tensor(
                    self.table_s, device, "<f4"
                )
                state = _CudaLookupState(
                    device,
                    w_view,
                    s_view,
                    torch.cuda.get_device_properties(device).multi_processor_count,
                    self._hash_tensors(device),
                    (w_fin, s_fin),
                )
            self._cuda_state = state
        return state

    def _prepare_cuda_state(self, device: torch.device) -> None:
        """Ensure the CUDA lookup state exists after the FIRST forward
        with CUDA streams — whichever device the n-gram windows arrive on.

        The engine's eager datatype-probe forward (which always precedes
        CUDA graph capture) runs with CUDA streams but may carry HOST
        n-gram windows (the eager F2 path), so keying the lazy build on
        the ids' device alone would defer the registration into the
        capture region. Keying on the streams' device builds everything
        during the probe; the 41 MiB hash-input H2D and the table
        registration then never run inside a capture."""
        self._cuda_lookup_state(device)

    def _lookup(
        self,
        hash_ids: torch.Tensor,
        out_device=None,
        *,
        pre_offset: bool = False,
    ) -> torch.Tensor:
        """[B, S, heads] -> embeddings [B, S, heads, head_dim].

        CUDA ids take the UVA path: the pre-quant host table is
        cudaHostRegister-ed once (Portable | Mapped) and a Triton kernel
        gathers the rows straight from host RAM with device indices — zero
        tensor copies, zero host round-trips, CUDA-graph capturable (the
        dsv41 production engram-under-graph solution; see
        ``_engram_uva``). Bit-identical to the eager dequant
        ``(q.float() * s).to(bf16)``.

        Otherwise the gather happens on the TABLE's device (host), the
        rows return to ``out_device`` with the fp8 round-trip applied
        there (identical math — the round-trip is per-row local). The
        pre-quant form gathers the e4m3 rows + per-row scales instead of
        the bf16 rows (half the bytes across devices) and dequantizes with
        the same fp32 q*s before the bf16 cast — bit-identical to the
        per-read round-trip.

        ROW SHARD: every path consumes GLOBAL ids (``hash_ids +
        offsets``, the id space the shard partitions) but gathers only
        this rank's window [row_start, row_end): the kernel takes the
        window (SGLang's row_lo/row_hi port), the eager paths localize
        ids and zero the misses. Every path also applies the -0
        normalization (``_canonical_zeros`` — the kernel does its own
        where), so the zero-fill + sum reassembly below equals the direct
        full-table read bit for bit. Under tp>1 the partial embeddings
        are then completed by ONE Group.TP all-reduce at the END of this
        method — the exact reassembly point, see
        ``_tp_shard_all_reduce``. tp1 degenerates to the identity window
        with no collective."""
        if self.rows_local == 0:
            # tp > table rows: this rank owns no rows; the zero fill IS its
            # contribution and the all-reduce reassembles the full rows.
            rows = torch.zeros(
                (*hash_ids.shape, self.head_dim),
                dtype=self._table_dtype,
                device=out_device if out_device is not None else hash_ids.device,
            )
            if self.tp_size > 1:
                rows = self._tp_shard_all_reduce(rows)
            return rows
        if (
            self.table_q is not None
            and self.table_q.device.type == "cpu"
            and self._table_dtype == torch.bfloat16
            and _HAS_TRITON
            and torch.version.hip is None
            and hash_ids.is_cuda
            and (out_device is None or torch.device(out_device).type == "cuda")
        ):
            rows = self._lookup_uva_local(hash_ids, pre_offset=pre_offset)
        elif self.table_q is not None:
            table_device = self.table_q.device
            ids = (
                hash_ids
                if pre_offset
                else (hash_ids + self.offsets.to(hash_ids.device))
            ).reshape(-1)
            if ids.device != table_device:
                ids = ids.to(table_device)
            local, owned = _owned_local_ids(ids, self.row_start, self.rows_local)
            q = self.table_q[local].view(*hash_ids.shape, self.head_dim)
            s = self.table_s[local].view(*hash_ids.shape, 1)
            rows = (q.float() * s).to(self._table_dtype)
            rows = rows.masked_fill(~owned.view(*hash_ids.shape, 1), 0.0)
            rows = _canonical_zeros(rows)
        else:
            table_device = self.table.device
            ids = (
                hash_ids
                if pre_offset
                else (hash_ids + self.offsets.to(hash_ids.device))
            ).reshape(-1)
            if ids.device != table_device:
                ids = ids.to(table_device)
            local, owned = _owned_local_ids(ids, self.row_start, self.rows_local)
            rows = self.table[local].view(*hash_ids.shape, self.head_dim)
            if self.fp8:
                rows = fp8_round_trip(rows.float()).to(rows.dtype)
            rows = rows.masked_fill(~owned.view(*hash_ids.shape, 1), 0.0)
            rows = _canonical_zeros(rows)
        if out_device is not None and rows.device != torch.device(out_device):
            rows = rows.to(out_device, non_blocking=True)
        if self.tp_size > 1:
            rows = self._tp_shard_all_reduce(rows)
        return rows

    def _lookup_uva_local(
        self,
        hash_ids: torch.Tensor,
        *,
        pre_offset: bool = False,
    ) -> torch.Tensor:
        """Gather local UVA host rows without running the TP collective."""
        st = self._cuda_lookup_state(hash_ids.device)
        ids = hash_ids if pre_offset else (hash_ids + st.hash_tensors.offsets)
        from rtp_llm.models_py.modules.hy4flash import _engram_uva

        return _engram_uva.lookup_host_rows(
            st.weight,
            st.scales,
            ids.reshape(-1, ids.shape[-1]),
            st.num_sms,
            self.head_dim,
            row_lo=self.row_start,
            row_hi=self.row_end,
        ).view(*hash_ids.shape, self.head_dim)

    def _tp_shard_all_reduce(self, rows: torch.Tensor) -> torch.Tensor:
        """Complete the sharded embedding rows across the TP group.

        Exactly one rank owns each GLOBAL hash id (the shard partition),
        so every element of the reduced tensor is ``row + 0.0 x (tp - 1)``:
        the owner contributes the dequantized row, every other rank the
        exact +0.0 of the miss fill. fp addition of zeros is exact for
        every finite value, and the lookup output already carries the -0
        normalization (``_canonical_zeros``; the UVA kernel applies the
        same where) — the bf16 zero sign is the ONE bit such a sum cannot
        preserve ((-0.0) + (+0.0) = +0.0 in round-to-nearest) — so the
        reduced embeddings equal the full-table read BIT for bit, with no
        exception. That is SGLang's CUDA contract; its HIP path instead
        all-reduces the int32 VIEW of the contiguous bf16 rows (integer
        addition of (bits, 0, ..., 0) preserves even -0.0), the strict
        closure if a surface ever needs it (our collective fast paths
        decline non-fp dtypes, so it would ride the torch.distributed
        fallback).

        WHERE the partial sums: HERE, on the embedding rows — not the
        engine's TP allreduce and not the block.py:88 residual add. That
        add sits in rank-replicated iHC stream math with no reduction
        behind it (module-TP allreduces run only inside attention — the
        o_proj partial before post-proj norm — and MoE — the EP routed
        partial in latent space), and this module's output is nonlinear in
        the gathered rows (per-head RMSNorm -> biased key projections ->
        sigmoid gates, a full RMSNorm on main), so per-rank partial
        OUTPUTS cannot be reassembled after the fact — only the
        embedding-level sum is exact, which is exactly where SGLang puts
        its reduction. Precondition: identical hash ids on every rank —
        guaranteed by replicated inputs under dp_size == 1 (validated at
        construction). Rank membership is resolved from the process's
        WORLD rank by the collective machinery (RankLayout), never from
        ``self.tp_rank`` — that one only slices the table.
        ``tp_all_reduce`` is the single-process test override
        (generic_moe hook convention; signature: (tensor) -> tensor)."""
        reducer = self.tp_all_reduce
        if reducer is not None:
            return reducer(rows)
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        return all_reduce(rows, Group.TP, inplace=True)

    def can_async_prefetch(
        self,
        device: torch.device,
        streams_is_cuda: bool,
    ) -> bool:
        """Return whether host-UVA lookup can run asynchronously on ``device``."""
        return (
            streams_is_cuda
            and device.type == "cuda"
            and not torch.is_grad_enabled()
            and torch.version.hip is None
            and self.rows_local > 0
            and self.table_q is not None
            and self._table_dtype == torch.bfloat16
        )

    def can_use_fused_prefetch(
        self,
        out_dtype: torch.dtype,
        engram_mask: Optional[torch.Tensor],
        ngram_dtype: torch.dtype,
        hc_mult: int,
        hidden_dim: int,
    ) -> bool:
        """Return whether the fused ``lookup_hash_and_norm`` kernel applies."""
        fw = self._fused_weights
        return (
            fw is not None
            and engram_mask is not None
            and engram_mask.is_cuda
            and engram_mask.dtype == torch.bool
            and out_dtype == fw[1].dtype
            and hc_mult == self.n
            and hidden_dim == self.c
            and self.max_ngram >= 2
            and self.n_head_per_ngram in (1, 2, 4, 8, 16, 32)
            and ngram_dtype in (torch.int32, torch.int64)
        )

    def prefetch_lookup(
        self,
        device: torch.device,
        ngram_tokens: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        use_fused_norm: bool,
        max_ctas: Optional[int] = None,
    ) -> Tuple[str, torch.Tensor]:
        """Run hash + local UVA host gather on the active CUDA stream (no collectives)."""
        st = self._cuda_lookup_state(device)
        ht = st.hash_tensors
        if use_fused_norm:
            from rtp_llm.models_py.modules.hy4flash import _engram_uva

            head_norms_w = self._fused_weights[0]
            if self.tp_size == 1:
                flat = _engram_uva.lookup_hash_and_norm(
                    ngram_tokens,
                    ht.lookup,
                    ht.multipliers,
                    ht.head_vocab_sizes,
                    ht.offsets,
                    ht.pad_compressed,
                    st.weight,
                    st.scales,
                    head_norms_w,
                    max_ngram=self.max_ngram,
                    n_head_per_ngram=self.n_head_per_ngram,
                    head_dim=self.head_dim,
                    eps=self.eps,
                    out_dtype=out_dtype,
                    row_lo=self.row_start,
                    row_hi=self.row_end,
                    apply_norm=True,
                    max_ctas=max_ctas,
                )
                return ("fused_flat", flat)
            rows_flat = _engram_uva.lookup_hash_and_norm(
                ngram_tokens,
                ht.lookup,
                ht.multipliers,
                ht.head_vocab_sizes,
                ht.offsets,
                ht.pad_compressed,
                st.weight,
                st.scales,
                head_norms_w,
                max_ngram=self.max_ngram,
                n_head_per_ngram=self.n_head_per_ngram,
                head_dim=self.head_dim,
                eps=self.eps,
                out_dtype=self._table_dtype,
                row_lo=self.row_start,
                row_hi=self.row_end,
                apply_norm=False,
                max_ctas=max_ctas,
            )
            return ("local_rows_flat", rows_flat)

        hash_ids = hash_ngrams(
            ngram_tokens,
            ht.lookup,
            ht.multipliers,
            ht.head_vocab_sizes,
            self.max_ngram,
            self.n_head_per_ngram,
            ht.pad_compressed,
            offsets=ht.offsets,
        )
        rows = self._lookup_uva_local(hash_ids, pre_offset=True)
        return ("local_rows", rows)

    def _forward_fused_kv_gate(
        self,
        flat: torch.Tensor,
        streams: torch.Tensor,
        engram_mask: torch.Tensor,
        fw,
        B: int,
        S: int,
        N: int,
        C: int,
    ) -> torch.Tensor:
        (
            _,
            kv_proj_w,
            kv_proj_b,
            norm_key_w,
            norm_query_w,
            per_hc_scales_w,
            pre_gamma,
        ) = fw
        T = B * S
        kv_all = F.linear(flat, kv_proj_w)
        out = torch.empty((T, N, C), dtype=streams.dtype, device=streams.device)
        mask_flat = engram_mask.reshape(T).contiguous()
        streams_flat = streams if streams.is_contiguous() else streams.contiguous()
        _launch_engram_gate_out(
            kv_all,
            kv_proj_b,
            streams_flat.view(T, N, C),
            norm_key_w,
            norm_query_w,
            pre_gamma,
            per_hc_scales_w,
            mask_flat,
            out,
            self.eps,
            T,
            N,
            C,
        )
        return out.view(B, S, N, C)

    def _forward_fused_norm_and_tail(
        self,
        embeddings: torch.Tensor,
        streams: torch.Tensor,
        engram_mask: torch.Tensor,
        fw,
        B: int,
        S: int,
        N: int,
        C: int,
    ) -> torch.Tensor:
        head_norms_w = fw[0]
        T = B * S
        flat = torch.empty(
            (T, self.n_head * self.head_dim),
            dtype=embeddings.dtype,
            device=streams.device,
        )
        block_hd = _engram_next_pow2(max(self.head_dim, 16))
        _engram_per_head_rmsnorm_kernel[(T, self.n_head)](
            embeddings.view(T, self.n_head, self.head_dim),
            head_norms_w,
            flat.view(T, self.n_head, self.head_dim),
            self.eps,
            N_HEAD=self.n_head,
            HEAD_DIM=self.head_dim,
            BLOCK_D=block_hd,
            num_warps=1 if block_hd <= 128 else 4,
        )
        return self._forward_fused_kv_gate(flat, streams, engram_mask, fw, B, S, N, C)

    def _forward_eager_tail(
        self,
        embeddings: torch.Tensor,
        streams: torch.Tensor,
        engram_mask: torch.Tensor,
        N: int,
        C: int,
    ) -> torch.Tensor:
        normed = [
            hy4_rmsnorm(embeddings[..., h, :], self.head_norms[h], self.eps)
            for h in range(self.n_head)
        ]
        flat = torch.stack(normed, dim=-2).flatten(start_dim=-2)

        gates = []
        for c in range(N):
            key = hy4_rmsnorm(
                F.linear(flat, self.key_projs[c]) + self.key_biases[c],
                self.norm_key[c],
                self.eps,
            )
            query = hy4_rmsnorm(streams[:, :, c, :], self.norm_query[c], self.eps)
            gate = (key * query).sum(dim=-1) * (C**-0.5)
            gate = gate.abs().clamp(min=1e-6).sqrt() * torch.sign(gate)
            gates.append(torch.sigmoid(gate))
        gates = torch.stack(gates, dim=2).unsqueeze(-1)  # [B, S, N, 1]

        main = F.linear(flat, self.value_proj_w) + self.value_proj_b
        main = self.pre_gamma * (
            main
            * torch.rsqrt(main.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(
                main.dtype
            )
        )
        branch = torch.stack(
            [scale * main for scale in self.per_hc_scales], dim=2
        )  # [B, S, N, C]
        out = (gates.to(main.dtype) * main.unsqueeze(2) + branch).to(streams.dtype)
        return out.masked_fill(~engram_mask[:, :, None, None], 0.0)

    def forward(
        self,
        streams: torch.Tensor,
        ngram_tokens: torch.Tensor,
        engram_mask: torch.Tensor,
        *,
        prefetched: Optional[Tuple[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """streams [B, S, N, C] -> residual [B, S, N, C]."""
        B, S, N, C = streams.shape
        fw = self._fused_weights
        can_fused_tail = (
            fw is not None
            and not torch.is_grad_enabled()
            and streams.is_cuda
            and streams.is_contiguous()
            and engram_mask.is_cuda
            and engram_mask.dtype == torch.bool
            and streams.dtype == fw[1].dtype
            and N == self.n
            and C == self.c
            and B * S > 0
        )
        if prefetched is not None:
            mode, payload = prefetched
            if mode == "fused_flat":
                return self._forward_fused_kv_gate(
                    payload, streams, engram_mask, fw, B, S, N, C
                )
            if mode == "local_rows_flat":
                rows = payload.view(B, S, self.n_head, self.head_dim)
                embeddings = (
                    self._tp_shard_all_reduce(rows) if self.tp_size > 1 else rows
                )
                if embeddings.dtype != streams.dtype:
                    embeddings = embeddings.to(streams.dtype)
                return self._forward_fused_norm_and_tail(
                    embeddings, streams, engram_mask, fw, B, S, N, C
                )
            embeddings = (
                self._tp_shard_all_reduce(payload) if self.tp_size > 1 else payload
            ).to(streams.dtype)
            if can_fused_tail and embeddings.is_contiguous():
                return self._forward_fused_norm_and_tail(
                    embeddings, streams, engram_mask, fw, B, S, N, C
                )
            return self._forward_eager_tail(embeddings, streams, engram_mask, N, C)

        if (
            streams.is_cuda
            and self.table_q is not None
            and self._table_dtype == torch.bfloat16
            and torch.version.hip is None
        ):
            self._prepare_cuda_state(streams.device)
            ht = self._hash_tensors(streams.device)
            if not ngram_tokens.is_cuda:
                ngram_tokens = ngram_tokens.to(streams.device, non_blocking=True)
        else:
            ht = self._hash_tensors(ngram_tokens.device)
        direct_uva = (
            self.rows_local > 0
            and streams.is_cuda
            and self.table_q is not None
            and self._table_dtype == torch.bfloat16
            and ngram_tokens.is_cuda
            and torch.version.hip is None
            and not torch.is_grad_enabled()
        )
        can_hash_lookup = (
            direct_uva
            and can_fused_tail
            and self.max_ngram >= 2
            and self.n_head_per_ngram in (1, 2, 4, 8, 16, 32)
            and ngram_tokens.dtype in (torch.int32, torch.int64)
        )
        if can_hash_lookup and self.tp_size == 1:
            from rtp_llm.models_py.modules.hy4flash import _engram_uva

            st = self._cuda_lookup_state(streams.device)
            flat = _engram_uva.lookup_hash_and_norm(
                ngram_tokens,
                ht.lookup,
                ht.multipliers,
                ht.head_vocab_sizes,
                ht.offsets,
                ht.pad_compressed,
                st.weight,
                st.scales,
                fw[0],
                max_ngram=self.max_ngram,
                n_head_per_ngram=self.n_head_per_ngram,
                head_dim=self.head_dim,
                eps=self.eps,
                out_dtype=streams.dtype,
                row_lo=self.row_start,
                row_hi=self.row_end,
            )
            return self._forward_fused_kv_gate(
                flat, streams, engram_mask, fw, B, S, N, C
            )

        if can_hash_lookup and self.tp_size > 1:
            from rtp_llm.models_py.modules.hy4flash import _engram_uva

            st = self._cuda_lookup_state(streams.device)
            rows_flat = _engram_uva.lookup_hash_and_norm(
                ngram_tokens,
                ht.lookup,
                ht.multipliers,
                ht.head_vocab_sizes,
                ht.offsets,
                ht.pad_compressed,
                st.weight,
                st.scales,
                fw[0],
                max_ngram=self.max_ngram,
                n_head_per_ngram=self.n_head_per_ngram,
                head_dim=self.head_dim,
                eps=self.eps,
                out_dtype=self._table_dtype,
                row_lo=self.row_start,
                row_hi=self.row_end,
                apply_norm=False,
            ).view(B, S, self.n_head, self.head_dim)
            embeddings = self._tp_shard_all_reduce(rows_flat)
            if embeddings.dtype != streams.dtype:
                embeddings = embeddings.to(streams.dtype)
            return self._forward_fused_norm_and_tail(
                embeddings, streams, engram_mask, fw, B, S, N, C
            )

        hash_ids = hash_ngrams(
            ngram_tokens,
            ht.lookup,
            ht.multipliers,
            ht.head_vocab_sizes,
            self.max_ngram,
            self.n_head_per_ngram,
            ht.pad_compressed,
            offsets=ht.offsets if direct_uva else None,
        )
        embeddings = self._lookup(
            hash_ids, out_device=streams.device, pre_offset=direct_uva
        ).to(streams.dtype)
        if can_fused_tail and embeddings.is_contiguous():
            return self._forward_fused_norm_and_tail(
                embeddings, streams, engram_mask, fw, B, S, N, C
            )
        return self._forward_eager_tail(embeddings, streams, engram_mask, N, C)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
