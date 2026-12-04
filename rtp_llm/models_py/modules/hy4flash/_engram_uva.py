"""Hy4-flash engram UVA host-table lookup — CUDA-graph-safe row gather.

Port of the dsv41 ``_engram_triton`` UVA lookup pattern (the production
solution for engram tables under CUDA graph capture) to Hy4's table
format:

  * rows are FP8-E4M3 with **per-row fp32 amax scales** — dsv41's kernel
    hardcodes E8M0 exponent-byte scales (``2**e``), which is a different
    quantization; this kernel loads the fp32 scale directly and
    multiplies, matching the eager dequant ``(q.float() * s)`` bit for
    bit;
  * head_dim is 96 on the real model (768 / 8 heads) — not a power of
    two, so the column axis is padded to the next power of two and
    masked (``BLOCK_D``);
  * ids are pre-clamped valid by ``hash_ngrams`` (out-of-table tokens
    hash as ``lookup_table[pad_id]``) — the kernel still guards, zeroing
    invalid rows defensively;
  * ROW-SHARDED tables (R9, the SGLang ``_engram_gather_kernel``
    row-window port): a rank registers only its slice and the kernel
    gathers GLOBAL ids against the caller's [row_lo, row_hi) window —
    an id outside the window is not read and comes out as a zero row,
    which is what the sharded all-reduce sums (the module-side
    ``_tp_shard_all_reduce`` completes the rows). Defaults keep the
    full-table window, so an unsharded (tp1) caller is unchanged;
  * the -0 NORMALIZATION (SGLang's CUDA-side sharded-lookup contract):
    the stored output maps -0.0 to +0.0 via ``where(out == 0.0, 0.0,
    out)`` — the bf16 zero sign is the one bit an exactly-one-owner
    zero-fill + sum cannot preserve ((-0.0) + (+0.0) = +0.0), so the
    canonical form makes the sharded reassembly equal the direct
    full-table read bit for bit (the eager paths apply the same where;
    see engram.py ``_canonical_zeros``);
  * DP+EP / TP=1 fused ``lookup_hash_and_norm``: fuses ``hash_ngrams`` +
    UVA host lookup + per-head RMSNorm into ONE launch with grid
    ``(T, n_head)`` and ``num_warps=1`` (16x higher host-RAM MLP at decode
    and zero ``hash_ids`` / ``embeddings`` HBM roundtrips), bit-identical
    to the separate TP>1 path.

The big table stays in HOST RAM (2 GiB-class per engram layer);
``cudaHostRegister(Portable | Mapped)`` + ``cudaHostGetDevicePointer``
make the same bytes device-addressable (UVA), so the gather is ONE
Triton kernel reading host memory with device indices — zero tensor
copies, zero host round-trips, CUDA-graph capturable (the dsv41 "no
host transfers during capture" contract). The table bytes are immutable
after init, so replays read correct data with no per-replay host work.

Import safety: NO module-level triton / cuda-bindings import — this
module stays CPU-importable; everything CUDA is resolved lazily at call
time (the dsv41 ``tilelang_kernels`` discipline).
"""

from typing import Optional
import weakref

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False


class _UvaArrayInterface:
    """``__cuda_array_interface__`` shim over a registered host tensor.

    Protocol detail (numpy semantics): ``strides`` are in BYTES, not
    elements. dsv41's ``|u1``-only view could pass element strides
    directly because 1-byte elements make the two identical; the ``<f4``
    scales view must multiply by the element size or torch rejects the
    interface ("strides not a multiple of the element byte size")."""

    def __init__(self, tensor, pointer, typestr, element_size):
        self.__cuda_array_interface__ = {
            "shape": tuple(tensor.shape),
            "strides": tuple(s * element_size for s in tensor.stride()),
            "typestr": typestr,
            "data": (pointer, False),
            "version": 3,
        }


def register_host_tensor(tensor, device, typestr):
    """cudaHostRegister a contiguous host tensor and return a
    device-addressable alias plus a finalizer that unregisters.

    The returned tensor is a VIEW of host memory from the device's
    perspective (UVA): kernels read it directly; no copy ever happens.
    ``typestr`` follows the array-interface protocol — ``|u1`` for raw
    FP8 bytes, ``<f4`` for fp32 scales (the protocol has no FP8 type).
    The caller must keep BOTH the returned tensor and the host tensor
    alive; the finalizer unregisters when the returned view is garbage
    collected.
    """
    from cuda.bindings import runtime

    if tensor.device.type != "cpu":
        raise RuntimeError(
            "HY4_ENGRAM_UVA_HOST_ONLY: register_host_tensor got a "
            f"{tensor.device.type} tensor; the engram table must stay on the host"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(
            "HY4_ENGRAM_UVA_CONTIGUOUS: register_host_tensor requires a "
            f"contiguous tensor, got strides={tuple(tensor.stride())}"
        )
    pointer = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    with torch.cuda.device(device):
        (result,) = runtime.cudaHostRegister(pointer, nbytes, 3)  # Portable | Mapped
        if int(result) != 0:
            raise RuntimeError(
                f"HY4_ENGRAM_UVA_REGISTER: cudaHostRegister({nbytes} bytes) "
                f"failed with {result}"
            )
        (result, device_pointer) = runtime.cudaHostGetDevicePointer(pointer, 0)
        if int(result) != 0:
            _safe_unregister(runtime, pointer)
            raise RuntimeError(
                f"HY4_ENGRAM_UVA_POINTER: cudaHostGetDevicePointer failed with {result}"
            )
    try:
        view = torch.as_tensor(
            _UvaArrayInterface(tensor, device_pointer, typestr, tensor.element_size()),
            device=device,
        )
    except Exception:
        _safe_unregister(runtime, pointer)
        raise

    def _unregister():
        _safe_unregister(runtime, pointer)

    return view, weakref.finalize(view, _unregister)


def _safe_unregister(runtime, pointer):
    try:
        (result,) = runtime.cudaHostUnregister(pointer)
        if int(result) != 0:
            import logging

            logging.getLogger(__name__).warning(
                "HY4_ENGRAM_UVA_UNREGISTER failed with %s", result
            )
    except Exception as e:  # pragma: no cover - teardown paths
        import logging

        logging.getLogger(__name__).warning(
            "HY4_ENGRAM_UVA_UNREGISTER raised %s: %s", type(e).__name__, e
        )


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "rows",
            "row_lo",
            "row_hi",
            "ids_stride_t",
            "ids_stride_h",
        ]
    )
    def _lookup_host_kernel(
        weight,
        scales,
        indices,
        output,
        rows,
        row_lo,
        row_hi,
        ids_stride_t,
        ids_stride_h,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        GRID: tl.constexpr,
    ):
        """Grid-stride row gather: for flat row r = token*HEADS + head, load
        ``indices[token, head]`` (a GLOBAL table id), gather the FP8 row at
        UVA host address ``weight + (index - row_lo) * DIM`` when the id is
        inside this rank's window [row_lo, row_hi), dequant
        ``q * scales[index - row_lo]`` (fp32), store bf16 to
        ``output[token, head, :]`` with -0 normalization."""
        columns = tl.arange(0, BLOCK_D)
        col_ok = columns < DIM
        for base in tl.range(tl.program_id(0) * BLOCK_R, rows, GRID * BLOCK_R):
            row = base + tl.arange(0, BLOCK_R)
            token = row // HEADS
            head = row % HEADS
            index = tl.load(
                indices + token.to(tl.int64) * ids_stride_t + head * ids_stride_h,
                row < rows,
                other=-1,
            ).to(tl.int64)
            owned = (row < rows) & (index >= row_lo) & (index < row_hi)
            local = tl.where(owned, index - row_lo, 0)
            raw = tl.load(
                weight + local[:, None] * DIM + columns[None, :],
                owned[:, None] & col_ok[None, :],
                other=0,
            )
            value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.load(scales + local, owned, other=0.0)
            gathered = (value * scale[:, None]).to(tl.bfloat16)
            gathered = tl.where(owned[:, None], gathered, 0.0)
            gathered = tl.where(gathered == 0.0, 0.0, gathered)
            tl.store(
                output + row.to(tl.int64)[:, None] * DIM + columns[None, :],
                gathered,
                (row < rows)[:, None] & col_ok[None, :],
            )

    @triton.jit
    def _hash_lookup_norm_one(
        pid_t,
        pid_h,
        tok_ptr,  # *i32/i64 [T, MAX_NGRAM] contiguous
        lookup_ptr,  # *i32 [TABLE_SIZE]
        mult_ptr,  # *i64 [MAX_NGRAM]
        mod_ptr,  # *i64 [HEADS]
        off_ptr,  # *i64 [HEADS]
        pad_ptr,  # *i32/i64 [1]
        weight_ptr,  # *u8 UVA host [rows_local, DIM]
        scales_ptr,  # *f32 UVA host [rows_local]
        head_norm_w_ptr,  # *[HEADS, DIM]
        out_ptr,  # *[T, HEADS, DIM] (flat [T, HEADS * DIM])
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
    ):
        """Compute hash, gather one UVA host row, dequantize, and optionally RMSNorm."""
        target_order = (pid_h // N_HEAD_PER) + 2

        pad_c = tl.load(pad_ptr).to(tl.int64)
        tok0 = tl.load(tok_ptr + pid_t * MAX_NGRAM).to(tl.int64)
        idx0 = tl.where(tok0 < 0, tok0 + TABLE_SIZE, tok0)
        idx0 = tl.where((idx0 >= 0) & (idx0 < TABLE_SIZE), idx0, 0)
        c0 = tl.where(
            tok0 < TABLE_SIZE,
            tl.load(lookup_ptr + idx0).to(tl.int64),
            pad_c,
        )
        m0 = tl.load(mult_ptr).to(tl.int64)
        mix = c0 * m0

        for k in tl.static_range(1, MAX_NGRAM):
            if k < target_order:
                tok_k = tl.load(tok_ptr + pid_t * MAX_NGRAM + k).to(tl.int64)
                idx_k = tl.where(tok_k < 0, tok_k + TABLE_SIZE, tok_k)
                idx_k = tl.where((idx_k >= 0) & (idx_k < TABLE_SIZE), idx_k, 0)
                c_k = tl.where(
                    tok_k < TABLE_SIZE,
                    tl.load(lookup_ptr + idx_k).to(tl.int64),
                    pad_c,
                )
                mk = tl.load(mult_ptr + k).to(tl.int64)
                mix = mix ^ (c_k * mk)

        mod = tl.load(mod_ptr + pid_h).to(tl.int64)
        rem = mix % mod
        rem = tl.where((rem != 0) & ((rem < 0) != (mod < 0)), rem + mod, rem)
        global_id = rem + tl.load(off_ptr + pid_h).to(tl.int64)

        owned = (global_id >= row_lo) & (global_id < row_hi)
        local = tl.where(owned, global_id - row_lo, 0)
        cols = tl.arange(0, BLOCK_D)
        col_ok = cols < DIM

        raw = tl.load(
            weight_ptr + local * DIM + cols,
            mask=owned & col_ok,
            other=0,
            eviction_policy="evict_first",
        )
        val = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(
            scales_ptr + local,
            mask=owned,
            other=0.0,
            eviction_policy="evict_first",
        )
        gathered = (val * scale).to(tl.bfloat16)
        gathered = tl.where(owned, gathered, 0.0)
        gathered = tl.where(gathered == 0.0, 0.0, gathered)

        if APPLY_NORM:
            x = tl.where(col_ok, gathered.to(tl.float32), 0.0)
            var = tl.sum(x * x, axis=0) / DIM
            inv = tl.rsqrt(var + eps)
            w = tl.load(
                head_norm_w_ptr + pid_h * DIM + cols, mask=col_ok, other=0.0
            ).to(tl.float32)
            y = x * inv * w
            tl.store(
                out_ptr + (pid_t * HEADS + pid_h) * DIM + cols,
                y.to(out_ptr.dtype.element_ty),
                mask=col_ok,
            )
        else:
            tl.store(
                out_ptr + (pid_t * HEADS + pid_h) * DIM + cols,
                gathered.to(out_ptr.dtype.element_ty),
                mask=col_ok,
            )

    @triton.jit(do_not_specialize=["TABLE_SIZE", "row_lo", "row_hi", "eps"])
    def _hash_lookup_norm_kernel(
        tok_ptr,  # *i32/i64 [T, MAX_NGRAM] contiguous
        lookup_ptr,  # *i32 [TABLE_SIZE]
        mult_ptr,  # *i64 [MAX_NGRAM]
        mod_ptr,  # *i64 [HEADS]
        off_ptr,  # *i64 [HEADS]
        pad_ptr,  # *i32/i64 [1]
        weight_ptr,  # *u8 UVA host [rows_local, DIM]
        scales_ptr,  # *f32 UVA host [rows_local]
        head_norm_w_ptr,  # *[HEADS, DIM]
        out_ptr,  # *[T, HEADS, DIM] (flat [T, HEADS * DIM])
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
    ):
        """Fuses hash_ngrams + UVA host gather + dequant + optional per-head RMSNorm (1 CTA/(tok,head))."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        _hash_lookup_norm_one(
            pid_t,
            pid_h,
            tok_ptr,
            lookup_ptr,
            mult_ptr,
            mod_ptr,
            off_ptr,
            pad_ptr,
            weight_ptr,
            scales_ptr,
            head_norm_w_ptr,
            out_ptr,
            TABLE_SIZE,
            row_lo,
            row_hi,
            eps,
            MAX_NGRAM=MAX_NGRAM,
            N_HEAD_PER=N_HEAD_PER,
            HEADS=HEADS,
            DIM=DIM,
            BLOCK_D=BLOCK_D,
            APPLY_NORM=APPLY_NORM,
        )

    @triton.jit(
        do_not_specialize=["TABLE_SIZE", "row_lo", "row_hi", "eps", "TOTAL_ROWS"]
    )
    def _hash_lookup_norm_grid_kernel(
        tok_ptr,  # *i32/i64 [T, MAX_NGRAM] contiguous
        lookup_ptr,  # *i32 [TABLE_SIZE]
        mult_ptr,  # *i64 [MAX_NGRAM]
        mod_ptr,  # *i64 [HEADS]
        off_ptr,  # *i64 [HEADS]
        pad_ptr,  # *i32/i64 [1]
        weight_ptr,  # *u8 UVA host [rows_local, DIM]
        scales_ptr,  # *f32 UVA host [rows_local]
        head_norm_w_ptr,  # *[HEADS, DIM]
        out_ptr,  # *[T, HEADS, DIM] (flat [T, HEADS * DIM])
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        TOTAL_ROWS,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
        TOKEN_DEDUP: tl.constexpr = False,
    ):
        """SM-capped grid-stride variant of ``_hash_lookup_norm_kernel``.

        When ``TOKEN_DEDUP`` holds (``BLOCK_D == 128``, ``HEADS == 16``,
        ``MAX_NGRAM == 3``), uses ``num_warps=8`` (Triton compiles the
        ``[8, 128]`` ``TOKEN_DEDUP`` path with cross-warp reduction,
        ``warpsPerCTA=[2, 4]``, matching ``_hash_lookup_norm_one`` within
        ``<= 1`` BF16 ULP; ``apply_norm=False`` remains bit-exact), hoists
        hash/norm-weight loads out of the head axis, and issues all 16 UVA
        gathers per token in flight together.
        """
        pid = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        if TOKEN_DEDUP:
            cols = tl.arange(0, BLOCK_D)
            col_ok = cols < DIM
            T = TOTAL_ROWS // 16
            pad_c = tl.load(pad_ptr).to(tl.int64)
            m0 = tl.load(mult_ptr).to(tl.int64)
            m1 = tl.load(mult_ptr + 1).to(tl.int64)
            m2 = tl.load(mult_ptr + 2).to(tl.int64)
            h0 = tl.arange(0, 8)
            h1 = 8 + tl.arange(0, 8)
            mod0 = tl.load(mod_ptr + h0).to(tl.int64)
            off0 = tl.load(off_ptr + h0).to(tl.int64)
            mod1 = tl.load(mod_ptr + h1).to(tl.int64)
            off1 = tl.load(off_ptr + h1).to(tl.int64)
            if APPLY_NORM:
                hw0 = tl.load(
                    head_norm_w_ptr + h0[:, None] * DIM + cols[None, :],
                    mask=col_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                hw1 = tl.load(
                    head_norm_w_ptr + h1[:, None] * DIM + cols[None, :],
                    mask=col_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
            for t in tl.range(pid, T, n_ctas):
                t64 = t.to(tl.int64)
                tok0 = tl.load(tok_ptr + t64 * 3).to(tl.int64)
                tok1 = tl.load(tok_ptr + t64 * 3 + 1).to(tl.int64)
                tok2 = tl.load(tok_ptr + t64 * 3 + 2).to(tl.int64)
                idx0 = tl.where(tok0 < 0, tok0 + TABLE_SIZE, tok0)
                idx0 = tl.where((idx0 >= 0) & (idx0 < TABLE_SIZE), idx0, 0)
                c0 = tl.where(
                    tok0 < TABLE_SIZE,
                    tl.load(lookup_ptr + idx0).to(tl.int64),
                    pad_c,
                )
                idx1 = tl.where(tok1 < 0, tok1 + TABLE_SIZE, tok1)
                idx1 = tl.where((idx1 >= 0) & (idx1 < TABLE_SIZE), idx1, 0)
                c1 = tl.where(
                    tok1 < TABLE_SIZE,
                    tl.load(lookup_ptr + idx1).to(tl.int64),
                    pad_c,
                )
                idx2 = tl.where(tok2 < 0, tok2 + TABLE_SIZE, tok2)
                idx2 = tl.where((idx2 >= 0) & (idx2 < TABLE_SIZE), idx2, 0)
                c2 = tl.where(
                    tok2 < TABLE_SIZE,
                    tl.load(lookup_ptr + idx2).to(tl.int64),
                    pad_c,
                )
                mix2 = (c0 * m0) ^ (c1 * m1)
                mix3 = mix2 ^ (c2 * m2)

                rem0 = mix2 % mod0
                rem0 = tl.where(
                    (rem0 != 0) & ((rem0 < 0) != (mod0 < 0)), rem0 + mod0, rem0
                )
                gid0 = rem0 + off0
                owned0 = (gid0 >= row_lo) & (gid0 < row_hi)
                local0 = tl.where(owned0, gid0 - row_lo, 0)

                rem1 = mix3 % mod1
                rem1 = tl.where(
                    (rem1 != 0) & ((rem1 < 0) != (mod1 < 0)), rem1 + mod1, rem1
                )
                gid1 = rem1 + off1
                owned1 = (gid1 >= row_lo) & (gid1 < row_hi)
                local1 = tl.where(owned1, gid1 - row_lo, 0)

                raw0 = tl.load(
                    weight_ptr + local0[:, None] * DIM + cols[None, :],
                    mask=owned0[:, None] & col_ok[None, :],
                    other=0,
                    cache_modifier=".cg",
                )
                scale0 = tl.load(
                    scales_ptr + local0,
                    mask=owned0,
                    other=0.0,
                    cache_modifier=".cg",
                )
                raw1 = tl.load(
                    weight_ptr + local1[:, None] * DIM + cols[None, :],
                    mask=owned1[:, None] & col_ok[None, :],
                    other=0,
                    cache_modifier=".cg",
                )
                scale1 = tl.load(
                    scales_ptr + local1,
                    mask=owned1,
                    other=0.0,
                    cache_modifier=".cg",
                )

                val0 = raw0.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                g0 = (val0 * scale0[:, None]).to(tl.bfloat16)
                g0 = tl.where(owned0[:, None], g0, 0.0)
                g0 = tl.where(g0 == 0.0, 0.0, g0)

                val1 = raw1.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                g1 = (val1 * scale1[:, None]).to(tl.bfloat16)
                g1 = tl.where(owned1[:, None], g1, 0.0)
                g1 = tl.where(g1 == 0.0, 0.0, g1)

                out_base0 = (t64 * 16 + h0[:, None]) * DIM + cols[None, :]
                out_base1 = (t64 * 16 + h1[:, None]) * DIM + cols[None, :]
                if APPLY_NORM:
                    x0 = tl.where(col_ok[None, :], g0.to(tl.float32), 0.0)
                    var0 = tl.sum(x0 * x0, axis=1) / DIM
                    inv0 = tl.rsqrt(var0 + eps)
                    y0 = x0 * inv0[:, None] * hw0
                    tl.store(
                        out_ptr + out_base0,
                        y0.to(out_ptr.dtype.element_ty),
                        mask=col_ok[None, :],
                    )

                    x1 = tl.where(col_ok[None, :], g1.to(tl.float32), 0.0)
                    var1 = tl.sum(x1 * x1, axis=1) / DIM
                    inv1 = tl.rsqrt(var1 + eps)
                    y1 = x1 * inv1[:, None] * hw1
                    tl.store(
                        out_ptr + out_base1,
                        y1.to(out_ptr.dtype.element_ty),
                        mask=col_ok[None, :],
                    )
                else:
                    tl.store(
                        out_ptr + out_base0,
                        g0.to(out_ptr.dtype.element_ty),
                        mask=col_ok[None, :],
                    )
                    tl.store(
                        out_ptr + out_base1,
                        g1.to(out_ptr.dtype.element_ty),
                        mask=col_ok[None, :],
                    )
        else:
            for row in tl.range(pid, TOTAL_ROWS, n_ctas):
                pid_t = (row // HEADS).to(tl.int64)
                pid_h = (row % HEADS).to(tl.int64)
                _hash_lookup_norm_one(
                    pid_t,
                    pid_h,
                    tok_ptr,
                    lookup_ptr,
                    mult_ptr,
                    mod_ptr,
                    off_ptr,
                    pad_ptr,
                    weight_ptr,
                    scales_ptr,
                    head_norm_w_ptr,
                    out_ptr,
                    TABLE_SIZE,
                    row_lo,
                    row_hi,
                    eps,
                    MAX_NGRAM=MAX_NGRAM,
                    N_HEAD_PER=N_HEAD_PER,
                    HEADS=HEADS,
                    DIM=DIM,
                    BLOCK_D=BLOCK_D,
                    APPLY_NORM=APPLY_NORM,
                )


def _next_power_of_two(n: int) -> int:
    return 1 << max(1, (n - 1)).bit_length()


def lookup_host_rows(
    weight_uva, scales_uva, indices, num_sms, head_dim: int, row_lo=0, row_hi=None
):
    """Gather embedding rows from the UVA-registered HOST table."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_ENGRAM_UVA_TRITON: triton is unavailable; the CUDA engram "
            "lookup requires it"
        )
    local_rows = int(weight_uva.shape[0])
    row_lo = int(row_lo)
    row_hi = local_rows + row_lo if row_hi is None else int(row_hi)
    if not 0 <= row_lo <= row_hi or row_hi - row_lo > local_rows:
        raise RuntimeError(
            f"HY4_ENGRAM_UVA_WINDOW: the row window [{row_lo}, {row_hi}) does "
            f"not fit the registered table of {local_rows} rows"
        )
    tokens, heads = indices.shape
    output = torch.empty(
        (tokens, heads, head_dim), dtype=torch.bfloat16, device=indices.device
    )
    rows = tokens * heads
    if not rows:
        return output
    block_d = _next_power_of_two(head_dim)
    # Maximize host-RAM memory-level parallelism for small decode/verify batches
    # (1 CTA/row instead of 1 CTA/16 rows -> 16x more concurrent PCIe/C2C reads).
    if rows <= num_sms * 2:
        block_r = 1
        grid = min(rows, num_sms)
        num_warps = 1 if block_d <= 128 else 4
    else:
        block_r = 16
        grid = min(triton.cdiv(rows, block_r), num_sms)
        num_warps = 4
    _lookup_host_kernel[(grid,)](
        weight_uva,
        scales_uva,
        indices,
        output,
        rows,
        row_lo,
        row_hi,
        indices.stride(0),
        indices.stride(1),
        HEADS=heads,
        DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        GRID=grid,
        num_warps=num_warps,
    )
    return output


def lookup_hash_and_norm(
    ngram_tokens: torch.Tensor,
    lookup_table: torch.Tensor,
    multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    pad_compressed: torch.Tensor,
    weight_uva: torch.Tensor,
    scales_uva: torch.Tensor,
    head_norms_w: torch.Tensor,
    *,
    max_ngram: int,
    n_head_per_ngram: int,
    head_dim: int,
    eps: float,
    out_dtype: torch.dtype,
    row_lo: int = 0,
    row_hi: int = 0,
    apply_norm: bool = True,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Fused ``hash_ngrams`` + UVA host gather + optional per-head RMSNorm."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_ENGRAM_UVA_TRITON: triton is unavailable; the CUDA engram "
            "lookup requires it"
        )
    flat_tok = ngram_tokens.reshape(-1, max_ngram).contiguous()
    T = int(flat_tok.shape[0])
    n_heads = (max_ngram - 1) * n_head_per_ngram
    out = torch.empty((T, n_heads * head_dim), dtype=out_dtype, device=flat_tok.device)
    if T == 0:
        return out
    block_d = _next_power_of_two(max(head_dim, 16))
    num_warps = 1 if block_d <= 128 else 4
    total_rows = T * n_heads
    if max_ctas is not None and max_ctas > 0 and total_rows > max_ctas:
        token_dedup = (
            block_d == 128
            and n_heads == 16
            and n_head_per_ngram == 8
            and max_ngram == 3
        )
        grid_num_warps = 8 if token_dedup else num_warps
        _hash_lookup_norm_grid_kernel[(max_ctas,)](
            flat_tok,
            lookup_table.contiguous(),
            multipliers.contiguous(),
            head_vocab_sizes.contiguous(),
            offsets.contiguous(),
            pad_compressed.reshape(-1),
            weight_uva,
            scales_uva,
            head_norms_w,
            out,
            int(lookup_table.shape[0]),
            int(row_lo),
            int(row_hi),
            float(eps),
            total_rows,
            MAX_NGRAM=max_ngram,
            N_HEAD_PER=n_head_per_ngram,
            HEADS=n_heads,
            DIM=head_dim,
            BLOCK_D=block_d,
            APPLY_NORM=apply_norm,
            TOKEN_DEDUP=token_dedup,
            num_warps=grid_num_warps,
        )
    else:
        _hash_lookup_norm_kernel[(T, n_heads)](
            flat_tok,
            lookup_table.contiguous(),
            multipliers.contiguous(),
            head_vocab_sizes.contiguous(),
            offsets.contiguous(),
            pad_compressed.reshape(-1),
            weight_uva,
            scales_uva,
            head_norms_w,
            out,
            int(lookup_table.shape[0]),
            int(row_lo),
            int(row_hi),
            float(eps),
            MAX_NGRAM=max_ngram,
            N_HEAD_PER=n_head_per_ngram,
            HEADS=n_heads,
            DIM=head_dim,
            BLOCK_D=block_d,
            APPLY_NORM=apply_norm,
            num_warps=num_warps,
        )
    return out
