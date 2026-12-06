"""Hy4-flash iHC pre-mix Triton kernel (P2 iHC fusion, stage 2).

Fuses the sublayer mixes chain of ``Hy4HyperConnection.__call__`` into ONE
Triton launch — the stage-1 gap: the weighted collapse / combine / head
dispatched to the vendored TileLang mhc kernels, but the mixes GEMM stayed
eager, so every sublayer call still materialized the fp32 flat copy
(``streams.flatten(2).float()`` = 100.7 MB at [4, 512, 4, 3072], plus the
equal-size ``square()`` transient inside ``_inv_rms``) and launched ~8
kernels (cast, square, mean, rsqrt, GEMM, mul, split, two sigmoid tails).
The eager chain runs 2*n_layers times per forward (attn_hc + ffn_hc per
layer; 16 calls on the hack8 config, 84 on the full 42-layer model).

Math contract (the eager transcription this kernel replaces — hc.py:83-108
with ``_inv_rms`` at hc.py:46-52, pinned at rtol=0/atol=0 by HcOracleTest):

  flat  = streams [B, S, N, C] flattened to [B*S, N*C]   # fp32, NEVER
                                                          # materialized here
  mixes = linear(flat, fn[2N, N*C]) * rsqrt(mean(flat^2 over the FULL
                                       N*C elements) + norm_eps)
  pre   = sigmoid(mixes[0:N]  * scale[0] + base[0:N])   + hc_eps
  post  = magnitude * sigmoid(mixes[N:2N] * scale[1] + base[N:2N]) + hc_eps

Semantic details that are silent at the family bf16 tolerance and are
therefore pinned at the mock seam (``_launch_hc_pre``) in the stage-2 tests
(the stage-1 two-eps precedent):

  * TWO EPS, never swapped: ``norm_eps`` (args.norm_eps, 1e-5) is added to
    the square-mean INSIDE the rsqrt; ``hc_eps`` (args.hc_eps, 1e-6) is
    added AFTER the sigmoid on BOTH tails (the whole vendored mhc family
    omits the +eps on the post tail — Hy4-only).
  * ``magnitude`` (args.hc_magnitude, 2.0) multiplies the sigmoid BEFORE
    the +hc_eps add (NOT ``magnitude * (sigmoid + eps)``).
  * fn rows [0, N) are pre logits, rows [N, 2N) post logits; ``base``
    splits 4+4 the same way; ``scale`` is the 2-element [pre, post] vector
    (hc.py unbinds it into two scalars).
  * inv_rms multiplies the GEMM OUTPUT (not the input) and is the
    UNWEIGHTED mean over all N*C elements ("norm as residual").

Kernel: one program per token row of the bf16 [tokens, N*C] view. Each
program streams its row in BLOCK-wide tiles, converting bf16->fp32 on
load, and accumulates in fp32 registers: the square-sum and the 2N fn-row
dot products. The rsqrt / scale / base / sigmoid / eps tail then runs on
the 2N accumulators and stores pre/post [tokens, N] fp32. No fp32 flat
copy, no intermediate buffers — the only writes are 32 B per token.
Accumulation order differs from torch's GEMM/mean reductions in the last
fp32 bits, so the kernel path gets the family tolerance
(rtol=1e-2/atol=1e-2) like every other hy4 iHC kernel — never
bit-exactness.

Discipline (mirrors hc_kernels, the stage-1 adapter):

  * Gate miss — ``_can_use_hc_pre`` = the shared stage-1 predicate
    ``hc_kernels._can_use_ihc`` (bf16 CUDA non-HIP, hc_mult=4, shape[-2]
    == hc_mult, no-grad, numel>0, contiguous, (N*C) % 256 == 0 so the
    BLOCK tiling always divides the row) plus a rank restriction (the
    eager flat contract is defined on 3-D [T, N, C] / 4-D [B, S, N, C]).
    The wrapper returns ``None`` and the caller runs its existing eager
    body verbatim — the CPU oracle contract.
  * Upstream weight bugs (fn/base/scale dtype, shape, contiguity, device)
    raise loudly with HY4_HC_PRE_* tags — never disguised as availability
    misses, never silently mis-indexed (the kernel reads raw flat offsets
    and cannot see strides).
  * Runtime failure (triton import / JIT / launch) re-raises RuntimeError
    chained ``from e`` with the cause inlined in the message (C++ callers
    print what() only) and shape context attached.

CUDA-graph safety: the launch path is capture-safe — no host sync, no
``.item()``, outputs allocated with ``torch.empty`` (graph-private pool
under capture). First-call JIT compilation must precede capture (the
engine's pre-capture warmup iterations do this, the same contract as
every other Triton kernel in the repo, e.g. dsv41 _fused_rmsnorm_rope).

Import safety: NO module-level CUDA work — triton imports under
try/except so this module stays CPU-importable (the _engram_uva
convention).
"""

from __future__ import annotations

import weakref

import torch

from rtp_llm.models_py.modules.hy4flash import norm_kernels
from rtp_llm.models_py.modules.hy4flash._utils import (
    _can_use_ihc,
    _get_ihc_cuda_ops,
    _next_pow2,
    _supports_hy4_ihc_cuda,
    _supports_pdl,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False

try:
    from triton.language.extra.cuda import (
        gdc_launch_dependents as _gdc_launch_dependents,
    )
    from triton.language.extra.cuda import gdc_wait as _gdc_wait

    _HAS_GDC = True
except ImportError:  # pragma: no cover - CPU or older Triton
    _HAS_GDC = False


def _can_use_hc_pre(t: torch.Tensor, hc_mult: int) -> bool:
    """Availability gate: shared ``_can_use_ihc`` plus 3-D/4-D rank restriction."""
    if t.dim() not in (3, 4):
        return False
    return _can_use_ihc(t, hc_mult)


if _HAS_TRITON:

    @triton.jit
    def _fmul_rn(a, b):
        ab, bb = tl.broadcast(a, b)
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [ab, bb],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fadd_rn(a, b):
        ab, bb = tl.broadcast(a, b)
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [ab, bb],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_stage1_stream_split_kernel(
        aux_ptr,  # OP_MODE 1: sublayer_out [T, C]; 2: delta [T, N, C]; 3: hidden [T, C]
        res_ptr,  # *bf16 [tokens, N, C] (in-place updated for OP_MODE 1/2/3)
        post_prev_ptr,  # *fp32 [tokens, N] (used when OP_MODE == 1)
        w_ptr,  # *fp32 [OUT_ROWS, N*C]
        part_ptr,  # *fp32 [tokens, NUM_SPLITS, PART_STRIDE]
        tokens,
        C: tl.constexpr,
        N: tl.constexpr,
        OUT_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STEPS: tl.constexpr,
        SPLITS_C: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        PART_STRIDE: tl.constexpr,
        OP_MODE: tl.constexpr,  # 0: pre-only, 1: combine+pre, 2: add+pre, 3: expand+pre
        USE_GDC: tl.constexpr,
        WAIT_GDC: tl.constexpr,
    ):
        """Unified stream-parallel Stage-1 kernel for all iHC transitions
        (pre-only, combine+pre, engram-add+pre, expand+pre) and final head
        (OUT_ROWS == N vs 2*N). Splits across both stream m in [0..N) and
        hidden chunk c_blk in [0..SPLITS_C), saturating SM103 SMs for small T.
        When WAIT_GDC is enabled (3-stage PDL chain), preloads res/weights
        before _gdc_wait() so HBM fetches overlap upstream combine_norm/embed."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        m = pid_s // SPLITS_C
        c_blk = pid_s % SPLITS_C
        nc: tl.constexpr = N * C
        d_base = c_blk * (STEPS * BLOCK_D)
        j = tl.arange(0, OUT_ROWS)

        if OP_MODE == 1:
            pm = tl.load(post_prev_ptr + pid_t * N + m)
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                res_off = pid_t * nc + col_nc
                res_v = tl.load(res_ptr + res_off).to(tl.float32)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                if WAIT_GDC:
                    _gdc_wait()
                if USE_GDC:
                    _gdc_launch_dependents()
                sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(
                    res_ptr.dtype.element_ty
                )
                tl.store(res_ptr + res_off, y_bf16)
                x = y_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if WAIT_GDC:
                    d0 = d_base + tl.arange(0, BLOCK_D)
                    col_nc0 = m * C + d0
                    res_off0 = pid_t * nc + col_nc0
                    res_v0 = tl.load(res_ptr + res_off0).to(tl.float32)
                    w0 = tl.load(w_ptr + j[:, None] * nc + col_nc0[None, :])
                    _gdc_wait()
                    if USE_GDC:
                        _gdc_launch_dependents()
                    sub_v0 = tl.load(aux_ptr + pid_t * C + d0).to(tl.float32)
                    y0 = _fadd_rn(_fmul_rn(pm, sub_v0), res_v0).to(
                        res_ptr.dtype.element_ty
                    )
                    tl.store(res_ptr + res_off0, y0)
                    x0 = y0.to(tl.float32)
                    acc_sq += x0 * x0
                    acc_d += w0 * x0[None, :]
                    for step in range(1, STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                        res_off = pid_t * nc + col_nc
                        res_v = tl.load(res_ptr + res_off).to(tl.float32)
                        y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(
                            res_ptr.dtype.element_ty
                        )
                        tl.store(res_ptr + res_off, y_bf16)
                        x = y_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                else:
                    if USE_GDC:
                        _gdc_launch_dependents()
                    for step in range(STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                        res_off = pid_t * nc + col_nc
                        res_v = tl.load(res_ptr + res_off).to(tl.float32)
                        y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(
                            res_ptr.dtype.element_ty
                        )
                        tl.store(res_ptr + res_off, y_bf16)
                        x = y_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        elif OP_MODE == 2:
            if USE_GDC:
                _gdc_launch_dependents()
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                off = pid_t * nc + col_nc
                res_v = tl.load(res_ptr + off).to(tl.float32)
                del_v = tl.load(aux_ptr + off).to(tl.float32)
                y_bf16 = _fadd_rn(res_v, del_v).to(res_ptr.dtype.element_ty)
                tl.store(res_ptr + off, y_bf16)
                x = y_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for step in range(STEPS):
                    d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                    col_nc = m * C + d
                    off = pid_t * nc + col_nc
                    res_v = tl.load(res_ptr + off).to(tl.float32)
                    del_v = tl.load(aux_ptr + off).to(tl.float32)
                    y_bf16 = _fadd_rn(res_v, del_v).to(res_ptr.dtype.element_ty)
                    tl.store(res_ptr + off, y_bf16)
                    x = y_bf16.to(tl.float32)
                    acc_sq += x * x
                    w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                    acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        elif OP_MODE == 3:
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                if WAIT_GDC:
                    _gdc_wait()
                if USE_GDC:
                    _gdc_launch_dependents()
                h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                x = h_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if WAIT_GDC:
                    d0 = d_base + tl.arange(0, BLOCK_D)
                    col_nc0 = m * C + d0
                    w0 = tl.load(w_ptr + j[:, None] * nc + col_nc0[None, :])
                    _gdc_wait()
                    if USE_GDC:
                        _gdc_launch_dependents()
                    h0 = tl.load(aux_ptr + pid_t * C + d0)
                    tl.store(res_ptr + pid_t * nc + col_nc0, h0)
                    x0 = h0.to(tl.float32)
                    acc_sq += x0 * x0
                    acc_d += w0 * x0[None, :]
                    for step in range(1, STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                        tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                        x = h_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                else:
                    if USE_GDC:
                        _gdc_launch_dependents()
                    for step in range(STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                        tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                        x = h_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        else:
            if USE_GDC:
                _gdc_launch_dependents()
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                x = tl.load(res_ptr + pid_t * nc + col_nc).to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for step in range(STEPS):
                    d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                    col_nc = m * C + d
                    x = tl.load(res_ptr + pid_t * nc + col_nc).to(tl.float32)
                    acc_sq += x * x
                    w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                    acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)

        pbase = part_ptr + (pid_t * NUM_SPLITS + pid_s) * PART_STRIDE
        tl.store(pbase + j, dots)
        tl.store(pbase + OUT_ROWS, sq)

    @triton.jit
    def _hy4_ihc_quant_1024_tile(
        yb,
        toff,
        qbase,
        q_s_ptr,
        pid,
        aligned_m,
        g2_offset: tl.constexpr,
    ):
        """Quantize one unmasked [8, 128] bf16 tile into DeepGEMM UE8M0 FP8."""
        yf = yb.to(tl.float32)
        am = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
        bits = (am / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        qf = tl.clamp(yf / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(qbase + toff, qf)
        exp4 = tl.reshape(exp, (2, 4))
        sh = tl.arange(0, 4) * 8
        packed = tl.sum((exp4 & 0xFF) << sh[None, :], axis=1)
        g2 = tl.arange(0, 2) + g2_offset
        tl.store(q_s_ptr + g2 * aligned_m + pid, packed)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_stage1_tc_hilo_3072_kernel(
        aux_ptr,  # OP_MODE 1: sub [T, 3072]; 2: delta [T, 4, 3072]; 3: hidden [T, 3072]
        res_ptr,  # *bf16 [T, 4, 3072]
        post_prev_ptr,  # *fp32 [T, 4] (used when OP_MODE == 1)
        w_ptr,  # *fp32 [8, 12288]
        part_ptr,  # *fp32 [T, 24, PART_STRIDE]
        tokens,
        BLOCK_D: tl.constexpr,  # 256
        STEPS: tl.constexpr,  # 2 (SPLITS_C = 6, NUM_SPLITS = 24)
        SPLITS_C: tl.constexpr,  # 6
        NUM_SPLITS: tl.constexpr,  # 24
        PART_STRIDE: tl.constexpr,  # 16
        BT: tl.constexpr,  # 16 (192<=T<1024) or 32 (1024<=T<2048)
        OP_MODE: tl.constexpr,  # 0: pre-only, 1: combine+pre, 2: add+pre, 3: expand+pre
        USE_GDC: tl.constexpr,
        WAIT_GDC: tl.constexpr,
    ):
        """In-register Hi/Lo BF16 Tensor-Core Stage-1 for medium batches
        (192 <= T < 2048, C=3072, N=4): loads each fn slice once across BT
        tokens, splits FP32->(hi, lo) BF16 in registers (zero extra launch,
        <=1.1e-6 post error), and accumulates dots via tl.dot."""
        pid_tb = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        m = pid_s // SPLITS_C
        c_blk = pid_s % SPLITS_C
        d_base = c_blk * (STEPS * BLOCK_D)

        t = pid_tb * BT + tl.arange(0, BT)
        tmask = t < tokens
        j = tl.arange(0, 8)
        j16 = tl.arange(0, 16)
        j_src = j16 % 8
        is_lo = j16 >= 8

        if OP_MODE == 1:
            pm = tl.load(post_prev_ptr + t * 4 + m, mask=tmask, other=0.0)
        if WAIT_GDC:
            _gdc_wait()
        if USE_GDC:
            _gdc_launch_dependents()

        acc_dots = tl.zeros((BT, 16), dtype=tl.float32)
        acc_sq = tl.zeros((BT,), dtype=tl.float32)
        for step in tl.static_range(STEPS):
            d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
            col_nc = m * 3072 + d
            w_f32 = tl.load(w_ptr + j_src[None, :] * 12288 + col_nc[:, None])
            w_hi = w_f32.to(tl.bfloat16)
            w_lo = (w_f32 - w_hi.to(tl.float32)).to(tl.bfloat16)
            w_hilo = tl.where(is_lo[None, :], w_lo, w_hi)

            res_off = t[:, None] * 12288 + col_nc[None, :]
            if OP_MODE == 1:
                res_v = tl.load(res_ptr + res_off, mask=tmask[:, None], other=0.0).to(
                    tl.float32
                )
                sub_v = tl.load(
                    aux_ptr + t[:, None] * 3072 + d[None, :],
                    mask=tmask[:, None],
                    other=0.0,
                ).to(tl.float32)
                y_bf16 = _fadd_rn(_fmul_rn(pm[:, None], sub_v), res_v).to(
                    res_ptr.dtype.element_ty
                )
                tl.store(res_ptr + res_off, y_bf16, mask=tmask[:, None])
            elif OP_MODE == 2:
                res_v = tl.load(res_ptr + res_off, mask=tmask[:, None], other=0.0).to(
                    tl.float32
                )
                del_v = tl.load(aux_ptr + res_off, mask=tmask[:, None], other=0.0).to(
                    tl.float32
                )
                y_bf16 = _fadd_rn(res_v, del_v).to(res_ptr.dtype.element_ty)
                tl.store(res_ptr + res_off, y_bf16, mask=tmask[:, None])
            elif OP_MODE == 3:
                y_bf16 = tl.load(
                    aux_ptr + t[:, None] * 3072 + d[None, :],
                    mask=tmask[:, None],
                    other=0.0,
                )
                tl.store(res_ptr + res_off, y_bf16, mask=tmask[:, None])
            else:
                y_bf16 = tl.load(res_ptr + res_off, mask=tmask[:, None], other=0.0)

            xf = y_bf16.to(tl.float32)
            acc_sq += tl.sum(xf * xf, axis=1)
            acc_dots = tl.dot(y_bf16, w_hilo, acc=acc_dots)

        dots = tl.sum(tl.reshape(acc_dots, (BT, 2, 8)), axis=1)
        pbase = part_ptr + (t[:, None] * NUM_SPLITS + pid_s) * PART_STRIDE
        tl.store(pbase + j[None, :], dots, mask=tmask[:, None])
        tl.store(
            part_ptr + (t * NUM_SPLITS + pid_s) * PART_STRIDE + 8, acc_sq, mask=tmask
        )

    @triton.jit(do_not_specialize=["tokens", "aligned_m"])
    def _hy4_ihc_epilogue_mix_rmsnorm_3072_kernel(
        res_ptr,  # *bf16 [tokens, 4, 3072]
        part_ptr,  # *fp32 [tokens, NUM_SPLITS, PART_STRIDE]
        scale_ptr,  # *fp32 [2]
        base_ptr,  # *fp32 [8]
        gamma_ptr,  # *bf16/fp32 [3072]
        post_out_ptr,  # *fp32 [tokens, 4]
        hidden_out_ptr,  # *bf16 [tokens, 3072]
        q_fp8_ptr,  # *fp8_e4m3 [tokens, 3072] (unused when not QUANT_UE8M0)
        q_s_ptr,  # *int32 [6, aligned_m] (unused when not QUANT_UE8M0)
        tokens,
        aligned_m,
        magnitude,
        norm_eps,
        hc_eps,
        rms_eps,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_P2: tl.constexpr,
        PART_STRIDE: tl.constexpr,
        USE_GDC: tl.constexpr,
        QUANT_UE8M0: tl.constexpr = False,
        PRELOAD_GAMMA: tl.constexpr = False,
        HOIST_RES: tl.constexpr = False,
    ):
        """Unmasked 3x[8, 128] Stage-2 epilogue (+ optional inline UE8M0 FP8
        quant) for Hy4-Flash C=3072, N=4. Eliminates the 25% masked padding and
        16KB shared-memory reshape so 4-warp Stage-2 co-resides with Stage-1
        under SM103 PDL for both BF16 and inline FP8.

        HOIST_RES: issue the 12 res tiles (24KB/CTA — parts-INDEPENDENT) right
        after ``_gdc_wait``, before the parts reduction, holding them in bf16
        registers (half the fp32 footprint; the ``.to(float32)`` at the FMA is
        the same conversion the on-demand loads perform). Measured -9..-13%
        standalone at T=6..96 on SM103 (ihc_exp{4,5}_r1, bf16 + num_warps=8).
        Only enabled for the bf16 split2 decode dispatch: at num_warps=4 with
        the inline UE8M0 quant the hoist measured slower (ihc_exp5_r1), so
        QUANT_UE8M0 launches keep the original on-demand order."""
        pid = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, 4)
        pre_s = tl.load(scale_ptr)
        post_s = tl.load(scale_ptr + 1)
        base_pre = tl.load(base_ptr + j)
        base_post = tl.load(base_ptr + 4 + j)
        # early PDL trigger: the NEXT kernel on the stream may ramp while this
        # one still waits for Stage-1 (its own gdc_wait covers correctness).
        if USE_GDC:
            _gdc_launch_dependents()

        g = tl.arange(0, 8)
        c = tl.arange(0, 128)
        t0 = g[:, None] * 128 + c[None, :]
        t1 = t0 + 1024
        t2 = t0 + 2048
        if PRELOAD_GAMMA:
            gw0 = tl.load(gamma_ptr + t0).to(tl.float32)
            gw1 = tl.load(gamma_ptr + t1).to(tl.float32)
            gw2 = tl.load(gamma_ptr + t2).to(tl.float32)

        if USE_GDC:
            _gdc_wait()

        rbase = res_ptr + pid * 12288
        if HOIST_RES:
            s00 = tl.load(rbase + t0)
            s01 = tl.load(rbase + 3072 + t0)
            s02 = tl.load(rbase + 6144 + t0)
            s03 = tl.load(rbase + 9216 + t0)
            s10 = tl.load(rbase + t1)
            s11 = tl.load(rbase + 3072 + t1)
            s12 = tl.load(rbase + 6144 + t1)
            s13 = tl.load(rbase + 9216 + t1)
            s20 = tl.load(rbase + t2)
            s21 = tl.load(rbase + 3072 + t2)
            s22 = tl.load(rbase + 6144 + t2)
            s23 = tl.load(rbase + 9216 + t2)

        s = tl.arange(0, NUM_SPLITS_P2)
        pbase = part_ptr + (pid * NUM_SPLITS + s[:, None]) * PART_STRIDE
        if NUM_SPLITS == NUM_SPLITS_P2:
            dots_pre = tl.sum(tl.load(pbase + j[None, :]), axis=0)
            dots_post = tl.sum(tl.load(pbase + 4 + j[None, :]), axis=0)
            sq = tl.sum(
                tl.load(part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + 8),
                axis=0,
            )
        else:
            smask = s < NUM_SPLITS
            dots_pre = tl.sum(
                tl.load(pbase + j[None, :], mask=smask[:, None], other=0.0), axis=0
            )
            dots_post = tl.sum(
                tl.load(pbase + 4 + j[None, :], mask=smask[:, None], other=0.0), axis=0
            )
            sq = tl.sum(
                tl.load(
                    part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + 8,
                    mask=smask,
                    other=0.0,
                ),
                axis=0,
            )

        inv_rms = tl.rsqrt(sq / 12288.0 + norm_eps)
        pre = tl.sigmoid(dots_pre * inv_rms * pre_s + base_pre) + hc_eps
        post = magnitude * tl.sigmoid(dots_post * inv_rms * post_s + base_post) + hc_eps
        tl.store(post_out_ptr + pid * 4 + j, post)

        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)

        if HOIST_RES:
            a0 = (
                p0 * s00.to(tl.float32)
                + p1 * s01.to(tl.float32)
                + p2 * s02.to(tl.float32)
                + p3 * s03.to(tl.float32)
            )
            a1 = (
                p0 * s10.to(tl.float32)
                + p1 * s11.to(tl.float32)
                + p2 * s12.to(tl.float32)
                + p3 * s13.to(tl.float32)
            )
            a2 = (
                p0 * s20.to(tl.float32)
                + p1 * s21.to(tl.float32)
                + p2 * s22.to(tl.float32)
                + p3 * s23.to(tl.float32)
            )
        else:
            a0 = (
                p0 * tl.load(rbase + t0).to(tl.float32)
                + p1 * tl.load(rbase + 3072 + t0).to(tl.float32)
                + p2 * tl.load(rbase + 6144 + t0).to(tl.float32)
                + p3 * tl.load(rbase + 9216 + t0).to(tl.float32)
            )
            a1 = (
                p0 * tl.load(rbase + t1).to(tl.float32)
                + p1 * tl.load(rbase + 3072 + t1).to(tl.float32)
                + p2 * tl.load(rbase + 6144 + t1).to(tl.float32)
                + p3 * tl.load(rbase + 9216 + t1).to(tl.float32)
            )
            a2 = (
                p0 * tl.load(rbase + t2).to(tl.float32)
                + p1 * tl.load(rbase + 3072 + t2).to(tl.float32)
                + p2 * tl.load(rbase + 6144 + t2).to(tl.float32)
                + p3 * tl.load(rbase + 9216 + t2).to(tl.float32)
            )
        m0 = a0.to(tl.bfloat16).to(tl.float32)
        m1 = a1.to(tl.bfloat16).to(tl.float32)
        m2 = a2.to(tl.bfloat16).to(tl.float32)
        var = tl.sum(m0 * m0 + m1 * m1 + m2 * m2) / 3072.0
        inv = tl.rsqrt(var + rms_eps)

        if not PRELOAD_GAMMA:
            gw0 = tl.load(gamma_ptr + t0).to(tl.float32)
            gw1 = tl.load(gamma_ptr + t1).to(tl.float32)
            gw2 = tl.load(gamma_ptr + t2).to(tl.float32)

        y0 = (m0 * inv * gw0).to(hidden_out_ptr.dtype.element_ty)
        y1 = (m1 * inv * gw1).to(hidden_out_ptr.dtype.element_ty)
        y2 = (m2 * inv * gw2).to(hidden_out_ptr.dtype.element_ty)
        hbase = hidden_out_ptr + pid * 3072
        tl.store(hbase + t0, y0)
        tl.store(hbase + t1, y1)
        tl.store(hbase + t2, y2)

        if QUANT_UE8M0:
            qbase = q_fp8_ptr + pid * 3072
            _hy4_ihc_quant_1024_tile(y0, t0, qbase, q_s_ptr, pid, aligned_m, 0)
            _hy4_ihc_quant_1024_tile(y1, t1, qbase, q_s_ptr, pid, aligned_m, 2)
            _hy4_ihc_quant_1024_tile(y2, t2, qbase, q_s_ptr, pid, aligned_m, 4)

    @triton.jit(do_not_specialize=["tokens", "aligned_m"])
    def _hy4_ihc_epilogue_mix_rmsnorm_kernel(
        res_ptr,  # *bf16 [tokens, N, C]
        part_ptr,  # *fp32 [tokens, NUM_SPLITS, PART_STRIDE]
        scale_ptr,  # *fp32 [2]
        base_ptr,  # *fp32 [2N]
        gamma_ptr,  # *bf16/fp32 [C]
        post_out_ptr,  # *fp32 [tokens, N]
        hidden_out_ptr,  # *bf16 [tokens, C]
        q_fp8_ptr,  # *fp8_e4m3 [tokens, C] (unused when not QUANT_UE8M0)
        q_s_ptr,  # *int32 [C//512, aligned_m] (unused when not QUANT_UE8M0)
        tokens,
        aligned_m,
        magnitude,
        norm_eps,
        hc_eps,
        rms_eps,
        C: tl.constexpr,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_P2: tl.constexpr,
        PART_STRIDE: tl.constexpr,
        USE_GDC: tl.constexpr,
        QUANT_UE8M0: tl.constexpr = False,
    ):
        """Fused Stage-2 epilogue: reduces split-stream partials, computes
        pre/post (keeping pre in registers with zero HBM traffic), stores post,
        executes weighted stream collapse + RMSNorm into hidden_out, and
        optionally emits zero-reshape 2D [NUM_G, 128] UE8M0 FP8 quantization."""
        pid = tl.program_id(0).to(tl.int64)
        nc: tl.constexpr = N * C
        NUM_G: tl.constexpr = BLOCK_C // 128
        j = tl.arange(0, N)
        # Preload read-only constants BEFORE gdc_wait so they overlap Stage-1.
        pre_s = tl.load(scale_ptr)
        post_s = tl.load(scale_ptr + 1)
        base_pre = tl.load(base_ptr + j)
        base_post = tl.load(base_ptr + N + j)
        g = tl.arange(0, NUM_G)
        c = tl.arange(0, 128)
        d_off = g[:, None] * 128 + c[None, :]
        d_mask = d_off < C
        gw = tl.load(gamma_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)

        if USE_GDC:
            _gdc_wait()

        s = tl.arange(0, NUM_SPLITS_P2)
        smask = s < NUM_SPLITS
        pbase = part_ptr + (pid * NUM_SPLITS + s[:, None]) * PART_STRIDE
        dots_pre = tl.sum(
            tl.load(pbase + j[None, :], mask=smask[:, None], other=0.0), axis=0
        )
        dots_post = tl.sum(
            tl.load(pbase + N + j[None, :], mask=smask[:, None], other=0.0), axis=0
        )
        sq = tl.sum(
            tl.load(
                part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + 2 * N,
                mask=smask,
                other=0.0,
            ),
            axis=0,
        )

        inv_rms = tl.rsqrt(sq / nc + norm_eps)
        pre = tl.sigmoid(dots_pre * inv_rms * pre_s + base_pre) + hc_eps
        post = magnitude * tl.sigmoid(dots_post * inv_rms * post_s + base_post) + hc_eps
        tl.store(post_out_ptr + pid * N + j, post)

        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)

        sbase = res_ptr + pid * nc + d_off
        acc = p0 * tl.load(sbase + 0 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p1 * tl.load(sbase + 1 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p2 * tl.load(sbase + 2 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p3 * tl.load(sbase + 3 * C, mask=d_mask, other=0.0).to(tl.float32)
        mv = acc.to(tl.bfloat16).to(tl.float32)
        var = tl.sum(mv * mv) / C
        inv = tl.rsqrt(var + rms_eps)
        y = mv * inv * gw
        yb = y.to(hidden_out_ptr.dtype.element_ty)
        tl.store(hidden_out_ptr + pid * C + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            NUM_G4: tl.constexpr = C // 512
            PAD_G4: tl.constexpr = BLOCK_C // 512
            yf = yb.to(tl.float32)
            am = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
            bits = (am / 448.0).to(tl.int32, bitcast=True)
            exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            scale_f = (exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(yf / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_fp8_ptr + pid * C + d_off, qf, mask=d_mask)
            exp4 = tl.reshape(exp, (PAD_G4, 4))
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp4 & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_expand_streams_kernel(
        hidden_ptr,  # *bf16 [tokens, C]
        out_ptr,  # *bf16 [tokens, N, C]
        tokens,
        C: tl.constexpr,
        N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-ATen stream replication [T, C] -> [T, N, C]."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < C
        h = tl.load(hidden_ptr + pid_t * C + d, mask=d_mask, other=0.0)
        base = out_ptr + pid_t * (N * C) + d
        for m in tl.static_range(N):
            tl.store(base + m * C, h, mask=d_mask)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_head_epilogue_rmsnorm_kernel(
        res_ptr,  # *bf16 [tokens, N, C]
        part_ptr,  # *fp32 [tokens, NUM_SPLITS, PART_STRIDE]
        scale_ptr,  # *fp32 [1]
        base_ptr,  # *fp32 [N]
        gamma_ptr,  # *bf16/fp32 [C]
        out_ptr,  # *bf16 [tokens, C]
        tokens,
        norm_eps,
        hc_eps,
        rms_eps,
        C: tl.constexpr,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_P2: tl.constexpr,
        PART_STRIDE: tl.constexpr,
        USE_GDC: tl.constexpr,
    ):
        """Stage-2 epilogue for final Hy4HyperHead collapse + final RMSNorm."""
        pid = tl.program_id(0).to(tl.int64)
        nc: tl.constexpr = N * C
        j = tl.arange(0, N)
        sc = tl.load(scale_ptr)
        bp = tl.load(base_ptr + j)
        d_off = tl.arange(0, BLOCK_C)
        d_mask = d_off < C
        gw = tl.load(gamma_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)

        if USE_GDC:
            _gdc_wait()

        s = tl.arange(0, NUM_SPLITS_P2)
        smask = s < NUM_SPLITS
        pbase = part_ptr + (pid * NUM_SPLITS + s[:, None]) * PART_STRIDE
        dots = tl.sum(
            tl.load(pbase + j[None, :], mask=smask[:, None], other=0.0), axis=0
        )
        sq = tl.sum(
            tl.load(
                part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + N,
                mask=smask,
                other=0.0,
            ),
            axis=0,
        )
        inv_rms = tl.rsqrt(sq / nc + norm_eps)
        pre = tl.sigmoid(dots * inv_rms * sc + bp) + hc_eps

        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)

        sbase = res_ptr + pid * nc + d_off
        acc = p0 * tl.load(sbase + 0 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p1 * tl.load(sbase + 1 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p2 * tl.load(sbase + 2 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p3 * tl.load(sbase + 3 * C, mask=d_mask, other=0.0).to(tl.float32)
        mv = acc.to(tl.bfloat16).to(tl.float32)
        var = tl.sum(mv * mv, axis=0) / C
        inv = tl.rsqrt(var + rms_eps)
        y = mv * inv * gw
        tl.store(out_ptr + pid * C + d_off, y.to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_embed_lookup_kernel(
        embed_ptr,  # *bf16 [V, D]
        ids_ptr,  # *int32/int64 [tokens]
        out_ptr,  # *bf16 [tokens, D]
        tokens,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        """Zero-ATen vocab lookup supporting both int32 and int64 token IDs."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        tok_id = tl.load(ids_ptr + pid_t).to(tl.int64)
        if USE_GDC:
            _gdc_launch_dependents()
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < D
        v = tl.load(embed_ptr + tok_id * D + d, mask=d_mask, other=0.0)
        tl.store(out_ptr + pid_t * D + d, v, mask=d_mask)

    @triton.jit(do_not_specialize=["rows"])
    def _hy4_ihc_tp_gather_transpose_kernel(
        in_ptr,  # *bf16 [TP_SIZE, rows, WIDTH]
        out_ptr,  # *bf16 [rows, TP_SIZE, WIDTH]
        rows,
        TP_SIZE: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-ATen [TP, rows, W] -> [rows, TP, W] contiguous transpose."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1).to(tl.int64)
        rows64 = rows.to(tl.int64)
        w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = w < WIDTH
        for tp in tl.static_range(TP_SIZE):
            v = tl.load(
                in_ptr + (tp * rows64 + pid_r) * WIDTH + w,
                mask=w_mask,
                other=0.0,
            )
            tl.store(
                out_ptr + (pid_r * TP_SIZE + tp) * WIDTH + w,
                v,
                mask=w_mask,
            )

    @triton.jit
    def _hy4_fp32_to_bf16_hilo_kernel(
        fn_ptr,  # *fp32 [FN_ROWS, NC]
        out_ptr,  # *bf16 [2 * FN_ROWS, NC] (rows [0..FN_ROWS) hi, [FN_ROWS..2*FN_ROWS) lo)
        FN_ROWS: tl.constexpr,
        NC: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Zero-ATen FP32 -> (hi, lo) BF16 split preserving ~16-bit mantissa
        precision for cuBLAS FP32-output prefill iHC dot products."""
        pid = tl.program_id(0).to(tl.int64)
        n_blks: tl.constexpr = NC // BLOCK
        r = pid // n_blks
        b = pid % n_blks
        offs = b * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(fn_ptr + r * NC + offs)
        hi = v.to(tl.bfloat16)
        lo = (v - hi.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + r * NC + offs, hi)
        tl.store(out_ptr + (r + FN_ROWS) * NC + offs, lo)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_prefill_combine_sq_3072_kernel(
        aux_ptr,  # OP_MODE 1: sub [T, 3072]; 2: delta [T, 4, 3072]; 3: hidden [T, 3072]
        res_ptr,  # *bf16 [T, 4, 3072] (updated in-place for OP_MODE 1/2/3)
        post_prev_ptr,  # *fp32 [T, 4] (used when OP_MODE == 1)
        sq_ptr,  # *fp32 [T] out — unweighted square-sum over 12288 elems
        tokens,
        OP_MODE: tl.constexpr,  # 0: sq-only, 1: combine+sq, 2: add+sq, 3: expand+sq
    ):
        """HBM-roofline unmasked 3x1024 prefill Stage-1 kernel for C=3072, N=4.
        Performs bit-exact residual update (_fmul_rn/_fadd_rn) + unweighted
        square-sum without reloading fn weights per token."""
        pid = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, 1024)
        rbase = res_ptr + pid * 12288
        sq = tl.zeros((1024,), dtype=tl.float32)
        if OP_MODE == 1:
            p0 = tl.load(post_prev_ptr + pid * 4 + 0)
            p1 = tl.load(post_prev_ptr + pid * 4 + 1)
            p2 = tl.load(post_prev_ptr + pid * 4 + 2)
            p3 = tl.load(post_prev_ptr + pid * 4 + 3)
            abase = aux_ptr + pid * 3072
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                sub = tl.load(abase + d).to(tl.float32)
                for m in tl.static_range(4):
                    pm = p0 if m == 0 else (p1 if m == 1 else (p2 if m == 2 else p3))
                    rv = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    yb = _fadd_rn(_fmul_rn(pm, sub), rv).to(res_ptr.dtype.element_ty)
                    tl.store(rbase + m * 3072 + d, yb)
                    xf = yb.to(tl.float32)
                    sq += xf * xf
        elif OP_MODE == 2:
            abase = aux_ptr + pid * 12288
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                for m in tl.static_range(4):
                    rv = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    dv = tl.load(abase + m * 3072 + d).to(tl.float32)
                    yb = _fadd_rn(rv, dv).to(res_ptr.dtype.element_ty)
                    tl.store(rbase + m * 3072 + d, yb)
                    xf = yb.to(tl.float32)
                    sq += xf * xf
        elif OP_MODE == 3:
            abase = aux_ptr + pid * 3072
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                hb = tl.load(abase + d)
                for m in tl.static_range(4):
                    tl.store(rbase + m * 3072 + d, hb)
                xf = hb.to(tl.float32)
                sq += 4.0 * (xf * xf)
        else:
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                for m in tl.static_range(4):
                    xf = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    sq += xf * xf
        tl.store(sq_ptr + pid, tl.sum(sq, axis=0))

    @triton.jit(do_not_specialize=["tokens", "aligned_m"])
    def _hy4_ihc_prefill_mix_rmsnorm_3072_kernel(
        res_ptr,  # *bf16 [T, 4, 3072]
        sq_ptr,  # *fp32 [T]
        dots_hilo_ptr,  # *fp32 [T, 2 * OUT_ROWS] — cuBLAS hi/lo dot products
        scale_ptr,  # *fp32 [2] (OUT_ROWS==8) or [1] (OUT_ROWS==4)
        base_ptr,  # *fp32 [OUT_ROWS]
        gamma_ptr,  # *bf16/fp32 [3072]
        post_out_ptr,  # *fp32 [T, 4] (unused when OUT_ROWS == 4)
        hidden_out_ptr,  # *bf16 [T, 3072]
        q_fp8_ptr,  # *fp8_e4m3 [T, 3072] (unused when not QUANT_UE8M0)
        q_s_ptr,  # *int32 [6, aligned_m] (unused when not QUANT_UE8M0)
        tokens,
        aligned_m,
        magnitude,
        norm_eps,
        hc_eps,
        rms_eps,
        OUT_ROWS: tl.constexpr,  # 8 (sublayer pre+post) or 4 (final head)
        QUANT_UE8M0: tl.constexpr = False,
    ):
        """HBM-roofline unmasked 3x[8, 128] prefill Stage-3 epilogue for
        C=3072, N=4: combines hi+lo cuBLAS FP32 dot products into pre/post,
        applies weighted stream collapse + RMSNorm, and optionally emits
        inline DeepGEMM UE8M0 FP8 quantization."""
        pid = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, 4)
        sq = tl.load(sq_ptr + pid)
        inv_rms = tl.rsqrt(sq / 12288.0 + norm_eps)
        dbase = dots_hilo_ptr + pid * (2 * OUT_ROWS)
        dots_pre = tl.load(dbase + j) + tl.load(dbase + OUT_ROWS + j)
        pre_s = tl.load(scale_ptr)
        base_pre = tl.load(base_ptr + j)
        pre = tl.sigmoid(dots_pre * inv_rms * pre_s + base_pre) + hc_eps
        if OUT_ROWS == 8:
            dots_post = tl.load(dbase + 4 + j) + tl.load(dbase + 12 + j)
            post_s = tl.load(scale_ptr + 1)
            base_post = tl.load(base_ptr + 4 + j)
            post = (
                magnitude * tl.sigmoid(dots_post * inv_rms * post_s + base_post)
                + hc_eps
            )
            tl.store(post_out_ptr + pid * 4 + j, post)

        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)

        g = tl.arange(0, 8)
        c = tl.arange(0, 128)
        t0 = g[:, None] * 128 + c[None, :]
        t1 = t0 + 1024
        t2 = t0 + 2048
        rbase = res_ptr + pid * 12288
        a0 = (
            p0 * tl.load(rbase + t0).to(tl.float32)
            + p1 * tl.load(rbase + 3072 + t0).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t0).to(tl.float32)
            + p3 * tl.load(rbase + 9216 + t0).to(tl.float32)
        )
        a1 = (
            p0 * tl.load(rbase + t1).to(tl.float32)
            + p1 * tl.load(rbase + 3072 + t1).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t1).to(tl.float32)
            + p3 * tl.load(rbase + 9216 + t1).to(tl.float32)
        )
        a2 = (
            p0 * tl.load(rbase + t2).to(tl.float32)
            + p1 * tl.load(rbase + 3072 + t2).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t2).to(tl.float32)
            + p3 * tl.load(rbase + 9216 + t2).to(tl.float32)
        )
        m0 = a0.to(tl.bfloat16).to(tl.float32)
        m1 = a1.to(tl.bfloat16).to(tl.float32)
        m2 = a2.to(tl.bfloat16).to(tl.float32)
        inv = tl.rsqrt(tl.sum(m0 * m0 + m1 * m1 + m2 * m2) / 3072.0 + rms_eps)
        y0 = (m0 * inv * tl.load(gamma_ptr + t0).to(tl.float32)).to(
            hidden_out_ptr.dtype.element_ty
        )
        y1 = (m1 * inv * tl.load(gamma_ptr + t1).to(tl.float32)).to(
            hidden_out_ptr.dtype.element_ty
        )
        y2 = (m2 * inv * tl.load(gamma_ptr + t2).to(tl.float32)).to(
            hidden_out_ptr.dtype.element_ty
        )
        hbase = hidden_out_ptr + pid * 3072
        tl.store(hbase + t0, y0)
        tl.store(hbase + t1, y1)
        tl.store(hbase + t2, y2)
        if QUANT_UE8M0:
            qbase = q_fp8_ptr + pid * 3072
            _hy4_ihc_quant_1024_tile(y0, t0, qbase, q_s_ptr, pid, aligned_m, 0)
            _hy4_ihc_quant_1024_tile(y1, t1, qbase, q_s_ptr, pid, aligned_m, 2)
            _hy4_ihc_quant_1024_tile(y2, t2, qbase, q_s_ptr, pid, aligned_m, 4)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_norm_combine_stage1_3072_kernel(
        raw_ptr,  # *bf16 [T, 3072] — pre-post-norm sublayer output
        post_w_ptr,  # *bf16/fp32 [3072] — sublayer post_norm / combine_norm weight
        res_ptr,  # *bf16 [T, 4, 3072] — residual (updated in-place)
        post_prev_ptr,  # *fp32 [T, 4]
        w_ptr,  # *fp32 [OUT_ROWS, 12288]
        part_ptr,  # *fp32 [T, 4, PART_STRIDE]
        tokens,
        post_eps,
        OUT_ROWS: tl.constexpr,  # 8 (sublayer) or 4 (final head)
        PART_STRIDE: tl.constexpr,  # 16 (OUT_ROWS==8) or 8 (OUT_ROWS==4)
        USE_GDC: tl.constexpr,
    ):
        """Fused post-norm RMSNorm + in-place iHC combine + next-branch pre-mix
        Stage-1 (C=3072, N=4, 32 <= T < 256). Eliminates the standalone
        _hy4_rmsnorm_kernel launch and sublayer_out HBM round-trip, leaving
        NUM_SPLITS=4 (zero masked Stage-2 split loads) with early PDL release."""
        pid_t = tl.program_id(0).to(tl.int64)
        m = tl.program_id(1).to(tl.int64)
        c = tl.arange(0, 1024)
        rb = raw_ptr + pid_t * 3072
        r0 = tl.load(rb + c).to(tl.float32)
        r1 = tl.load(rb + 1024 + c).to(tl.float32)
        r2 = tl.load(rb + 2048 + c).to(tl.float32)
        pw0 = tl.load(post_w_ptr + c).to(tl.float32)
        pw1 = tl.load(post_w_ptr + 1024 + c).to(tl.float32)
        pw2 = tl.load(post_w_ptr + 2048 + c).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        inv = tl.rsqrt(tl.sum(r0 * r0 + r1 * r1 + r2 * r2, axis=0) / 3072.0 + post_eps)
        s0 = (r0 * inv * pw0).to(raw_ptr.dtype.element_ty).to(tl.float32)
        s1 = (r1 * inv * pw1).to(raw_ptr.dtype.element_ty).to(tl.float32)
        s2 = (r2 * inv * pw2).to(raw_ptr.dtype.element_ty).to(tl.float32)

        pm = tl.load(post_prev_ptr + pid_t * 4 + m)
        res_base = res_ptr + pid_t * 12288 + m * 3072
        y0 = _fadd_rn(_fmul_rn(pm, s0), tl.load(res_base + c).to(tl.float32)).to(
            res_ptr.dtype.element_ty
        )
        y1 = _fadd_rn(_fmul_rn(pm, s1), tl.load(res_base + 1024 + c).to(tl.float32)).to(
            res_ptr.dtype.element_ty
        )
        y2 = _fadd_rn(_fmul_rn(pm, s2), tl.load(res_base + 2048 + c).to(tl.float32)).to(
            res_ptr.dtype.element_ty
        )
        tl.store(res_base + c, y0)
        tl.store(res_base + 1024 + c, y1)
        tl.store(res_base + 2048 + c, y2)

        x0, x1, x2 = y0.to(tl.float32), y1.to(tl.float32), y2.to(tl.float32)
        sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2, axis=0)
        j = tl.arange(0, OUT_ROWS)
        wb = w_ptr + j[:, None] * 12288 + m * 3072
        acc = tl.load(wb + c[None, :]) * x0[None, :]
        acc += tl.load(wb + 1024 + c[None, :]) * x1[None, :]
        acc += tl.load(wb + 2048 + c[None, :]) * x2[None, :]
        dots = tl.sum(acc, axis=1)
        pbase = part_ptr + (pid_t * 4 + m) * PART_STRIDE
        tl.store(pbase + j, dots)
        tl.store(pbase + OUT_ROWS, sq)

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_norm_combine_stage1_split2_3072_kernel(
        raw_ptr,  # *bf16 [T, 3072] — pre-post-norm sublayer output
        post_w_ptr,  # *bf16/fp32 [3072] — sublayer post_norm / combine_norm weight
        res_ptr,  # *bf16 [T, 4, 3072] — residual (updated in-place)
        post_prev_ptr,  # *fp32 [T, 4]
        w_ptr,  # *fp32 [OUT_ROWS, 12288]
        part_ptr,  # *fp32 [T, 8, PART_STRIDE]
        tokens,
        post_eps,
        OUT_ROWS: tl.constexpr,  # 8 (sublayer) or 4 (final head)
        PART_STRIDE: tl.constexpr,  # 16 (OUT_ROWS==8) or 8 (OUT_ROWS==4)
        USE_GDC: tl.constexpr,
        WAIT_GDC: tl.constexpr = False,
    ):
        """8-split (4 streams x 2 C-halves, BLOCK_D=512 x 3 steps, num_warps=4)
        fused post-norm + in-place iHC combine + Stage-1 for 1 <= T < 120.
        Eliminates standalone _hy4_rmsnorm_3072_kernel launches across BS=1..16
        decode (-84 CUDA Graph nodes/cyc on BS=1/4), halves register pressure
        vs 4-split, and matches R5's 8-split reduction order bit-for-bit on
        32 <= T < 120.

        WAIT_GDC: leading ``_gdc_wait()`` so the launch can carry
        ``launch_pdl`` (SM90+ Programmatic Dependent Launch): the kernel's
        ramp overlaps the predecessor's drain while raw/res/post_prev loads
        still observe the predecessor's writes. ~5% at T>=24 on SM103
        (ihc_exp{3,4,5}_r1). The head (OUT_ROWS=4) dispatch deliberately does
        NOT use it: its 196KB fn slice fits L1, so the wait's acquire fence
        costs more than the ramp overlap in back-to-back measurement, and the
        head is one transition per step."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        m = pid_s >> 1
        sc = pid_s & 1
        c1 = tl.arange(0, 1024)
        rb = raw_ptr + pid_t * 3072
        if WAIT_GDC:
            _gdc_wait()
        r0 = tl.load(rb + c1).to(tl.float32)
        r1 = tl.load(rb + 1024 + c1).to(tl.float32)
        r2 = tl.load(rb + 2048 + c1).to(tl.float32)
        inv = tl.rsqrt(tl.sum(r0 * r0 + r1 * r1 + r2 * r2, axis=0) / 3072.0 + post_eps)
        pm = tl.load(post_prev_ptr + pid_t * 4 + m)
        if USE_GDC:
            _gdc_launch_dependents()

        j = tl.arange(0, OUT_ROWS)
        d_base = sc * 1536
        d_loc = tl.arange(0, 512)
        acc_sq = tl.zeros((512,), dtype=tl.float32)
        acc_dots = tl.zeros((OUT_ROWS, 512), dtype=tl.float32)
        for st in tl.static_range(3):
            d = d_base + st * 512 + d_loc
            sub = (
                (
                    tl.load(rb + d).to(tl.float32)
                    * inv
                    * tl.load(post_w_ptr + d).to(tl.float32)
                )
                .to(raw_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            roff = pid_t * 12288 + m * 3072 + d
            rv = tl.load(res_ptr + roff).to(tl.float32)
            yb = _fadd_rn(_fmul_rn(pm, sub), rv).to(res_ptr.dtype.element_ty)
            tl.store(res_ptr + roff, yb)
            xf = yb.to(tl.float32)
            acc_sq += xf * xf
            acc_dots += (
                tl.load(w_ptr + j[:, None] * 12288 + m * 3072 + d[None, :])
                * xf[None, :]
            )
        pbase = part_ptr + (pid_t * 8 + pid_s) * PART_STRIDE
        tl.store(pbase + j, tl.sum(acc_dots, axis=1))
        tl.store(pbase + OUT_ROWS, tl.sum(acc_sq, axis=0))

    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_prefill_norm_combine_sq_3072_kernel(
        raw_ptr,  # *bf16 [T, 3072] — pre-post-norm sublayer output
        post_w_ptr,  # *bf16/fp32 [3072]
        res_ptr,  # *bf16 [T, 4, 3072] (updated in-place)
        post_prev_ptr,  # *fp32 [T, 4]
        sq_ptr,  # *fp32 [T] out
        tokens,
        post_eps,
    ):
        """Low-register tile-outer fused prefill post-norm RMSNorm + in-place
        iHC combine + unweighted sq-sum (C=3072, N=4, T >= 1536). Holds the
        normalized tiles in bf16 and processes one 1024-tile across m=0..3 at
        a time (matching _hy4_ihc_prefill_combine_sq_3072_kernel's sq order and
        high SM103 8-warp occupancy)."""
        pid = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, 1024)
        rb = raw_ptr + pid * 3072
        r0 = tl.load(rb + c).to(tl.float32)
        r1 = tl.load(rb + 1024 + c).to(tl.float32)
        r2 = tl.load(rb + 2048 + c).to(tl.float32)
        inv = tl.rsqrt(tl.sum(r0 * r0 + r1 * r1 + r2 * r2, axis=0) / 3072.0 + post_eps)
        s0_b = (r0 * inv * tl.load(post_w_ptr + c).to(tl.float32)).to(
            raw_ptr.dtype.element_ty
        )
        s1_b = (r1 * inv * tl.load(post_w_ptr + 1024 + c).to(tl.float32)).to(
            raw_ptr.dtype.element_ty
        )
        s2_b = (r2 * inv * tl.load(post_w_ptr + 2048 + c).to(tl.float32)).to(
            raw_ptr.dtype.element_ty
        )
        p0 = tl.load(post_prev_ptr + pid * 4 + 0)
        p1 = tl.load(post_prev_ptr + pid * 4 + 1)
        p2 = tl.load(post_prev_ptr + pid * 4 + 2)
        p3 = tl.load(post_prev_ptr + pid * 4 + 3)
        rbase = res_ptr + pid * 12288
        sq = tl.zeros((1024,), dtype=tl.float32)
        for tile in tl.static_range(3):
            d = tile * 1024 + c
            sub = (s0_b if tile == 0 else (s1_b if tile == 1 else s2_b)).to(tl.float32)
            for m in tl.static_range(4):
                pm = p0 if m == 0 else (p1 if m == 1 else (p2 if m == 2 else p3))
                rv = tl.load(rbase + m * 3072 + d).to(tl.float32)
                yb = _fadd_rn(_fmul_rn(pm, sub), rv).to(res_ptr.dtype.element_ty)
                tl.store(rbase + m * 3072 + d, yb)
                xf = yb.to(tl.float32)
                sq += xf * xf
        tl.store(sq_ptr + pid, tl.sum(sq, axis=0))


_PREFILL_GEMM_MIN_TOKENS = 1536
_TC_STAGE1_MIN_TOKENS = 192
_NORM_COMBINE_MIN_TOKENS = 1
_NORM_COMBINE_SPLIT2_MAX_TOKENS = 256
_NORM_COMBINE_SPLIT_W8_MAX_TOKENS = 32
_NORM_COMBINE_MAX_TOKENS = 256

_IHC_CUDA_MAX_TOKENS = 128
_IHC_CUDA_HEAD_MIN_TOKENS = 64
_IHC_CUDA_MIX_MIN_TOKENS = 64
_IHC_CUDA_MIX_MAX_TOKENS = 128


def _select_stream_split(tokens: int, hidden: int) -> tuple[int, int, int, int]:
    """Coarse static split-stream geometry ``(splits_c, block_d, steps, nw1)``
    for SM103 decode/verify/prefill (coarse buckets, never per-T specialized)."""
    if hidden % 256 != 0:
        block_d = 128
        n_chunks = hidden // block_d
        target_c = (
            12 if tokens < 16 else (6 if tokens < 65 else (3 if tokens < 128 else 1))
        )
        limit = min(n_chunks, max(1, target_c))
        splits_c = next((s for s in range(limit, 0, -1) if n_chunks % s == 0), 1)
        return splits_c, block_d, n_chunks // splits_c, 4
    if tokens < 32:
        # 2-warp Stage-1 enables full 3-stage PDL SM co-residency (BS=1 & BS=4).
        block_d, target_c, nw1 = 256, 12, 2
    elif tokens < 192 and hidden % 512 == 0:
        # Power-of-two num_splits=8 (4*2) removes Stage-2 split masking and
        # cuts Stage-1 CTA/parts count 33% on BS=8/16/128.
        block_d, target_c, nw1 = 512, 2, 4
    elif tokens < 65:
        block_d, target_c, nw1 = 256, 6, 4
    elif tokens < 128:
        block_d, target_c, nw1 = 256, 3, 4
    else:
        block_d = 512 if hidden % 512 == 0 else 256
        target_c = 1
        nw1 = 8 if block_d == 512 else 4
    n_chunks = hidden // block_d
    limit = min(n_chunks, max(1, target_c))
    splits_c = next((s for s in range(limit, 0, -1) if n_chunks % s == 0), 1)
    return splits_c, block_d, n_chunks // splits_c, nw1


def _check_gamma_and_hc_weights(
    device: torch.device,
    hidden: int,
    n: int,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    fn_rows: int,
) -> bool:
    nc = n * hidden
    if (
        fn.dtype != torch.float32
        or not fn.is_contiguous()
        or fn.device != device
        or tuple(fn.shape) != (fn_rows, nc)
    ):
        return False
    if (
        base.dtype != torch.float32
        or not base.is_contiguous()
        or base.device != device
        or base.numel() != fn_rows
    ):
        return False
    scale_expected = 2 if fn_rows == 2 * n else 1
    if (
        scale.dtype != torch.float32
        or not scale.is_contiguous()
        or scale.device != device
        or scale.numel() != scale_expected
    ):
        return False
    if (
        gamma.device != device
        or not gamma.is_contiguous()
        or gamma.dim() != 1
        or gamma.numel() != hidden
    ):
        return False
    return True


_FN_HILO_CACHE: dict[tuple, tuple] = {}
_FN_HILO_MAX_ENTRIES = 256


def _get_fn_hilo(fn: torch.Tensor) -> torch.Tensor:
    """Return ``[2 * FN_ROWS, 12288]`` (hi, lo) BF16 weight matrix, cached
    weakref-safely per ``(data_ptr, _version, shape, device)``."""
    fn_rows = int(fn.shape[0])
    dev = fn.device
    capturing = bool(dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ver = -1 if fn.is_inference() else int(fn._version)
    key = (
        int(fn.data_ptr()),
        ver,
        fn_rows,
        int(dev.index if dev.index is not None else torch.cuda.current_device()),
    )
    if not capturing:
        hit = _FN_HILO_CACHE[key] if key in _FN_HILO_CACHE else None
        if hit is not None:
            ref, cached = hit
            if ref() is fn:
                return cached
            _FN_HILO_CACHE.pop(key, None)

    fn_hilo = torch.empty((2 * fn_rows, 12288), dtype=torch.bfloat16, device=dev)
    _hy4_fp32_to_bf16_hilo_kernel[(fn_rows * 12,)](
        fn, fn_hilo, FN_ROWS=fn_rows, NC=12288, BLOCK=1024, num_warps=4
    )
    if not capturing:
        if len(_FN_HILO_CACHE) >= _FN_HILO_MAX_ENTRIES:
            dead_keys = [k for k, (r, _) in _FN_HILO_CACHE.items() if r() is None]
            for dk in dead_keys:
                _FN_HILO_CACHE.pop(dk, None)
            if len(_FN_HILO_CACHE) >= _FN_HILO_MAX_ENTRIES:
                _FN_HILO_CACHE.pop(next(iter(_FN_HILO_CACHE)))
        _FN_HILO_CACHE[key] = (weakref.ref(fn), fn_hilo)
    return fn_hilo


def _launch_prefill_gemm_mix_rmsnorm(
    *,
    op_mode: int,
    aux_flat: torch.Tensor,
    res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor,
    fn: torch.Tensor,
    scale2: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    lead: tuple,
    tokens: int,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    return_fp8_ue8m0: bool,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
):
    """HBM-roofline prefill path (C=3072, N=4, T>=1536): decomposes per-token
    fn reloads into (1) unmasked 3x1024 [norm+]combine+sq, (2) cached hi/lo
    BF16->FP32 cuBLAS GEMM (~16-bit mantissa, max post err < 1e-5), and
    (3) unmasked 3x[8, 128] stream collapse + RMSNorm + optional UE8M0 quant."""
    dev = res_flat.device
    sq = torch.empty((tokens,), dtype=torch.float32, device=dev)
    next_post = torch.empty(lead + (4,), dtype=torch.float32, device=dev)
    hidden_out = torch.empty(lead + (3072,), dtype=torch.bfloat16, device=dev)

    fn_hilo = _get_fn_hilo(fn)
    if post_norm_w is not None and op_mode == 1:
        _hy4_ihc_prefill_norm_combine_sq_3072_kernel[(tokens,)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            sq,
            tokens,
            post_norm_eps,
            num_warps=8,
        )
    else:
        _hy4_ihc_prefill_combine_sq_3072_kernel[(tokens,)](
            aux_flat, res_flat, post_prev_flat, sq, tokens, OP_MODE=op_mode, num_warps=8
        )
    dots_hilo = torch.mm(
        res_flat.view(tokens, 12288), fn_hilo.t(), out_dtype=torch.float32
    )

    if return_fp8_ue8m0:
        aligned_m = ((tokens + 3) // 4) * 4
        q_fp8 = torch.empty((tokens, 3072), dtype=torch.float8_e4m3fn, device=dev)
        q_s_raw = torch.empty((6, aligned_m), dtype=torch.int32, device=dev)
    else:
        aligned_m = 1
        q_fp8 = hidden_out
        q_s_raw = sq

    _hy4_ihc_prefill_mix_rmsnorm_3072_kernel[(tokens,)](
        res_flat,
        sq,
        dots_hilo,
        scale2,
        base,
        gamma,
        next_post.view(tokens, 4),
        hidden_out.view(tokens, 3072),
        q_fp8,
        q_s_raw,
        tokens,
        aligned_m,
        magnitude,
        norm_eps,
        hc_eps,
        rms_eps,
        OUT_ROWS=8,
        QUANT_UE8M0=return_fp8_ue8m0,
        num_warps=4,
    )
    fp8_pair = (
        (q_fp8, q_s_raw.transpose(0, 1)[:tokens, :]) if return_fp8_ue8m0 else None
    )
    return next_post, hidden_out, fp8_pair


def _launch_prefill_gemm_head_rmsnorm(
    *,
    op_mode: int,
    aux_flat: torch.Tensor,
    res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor,
    fn: torch.Tensor,
    scale1: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    lead: tuple,
    tokens: int,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
) -> torch.Tensor:
    """HBM-roofline prefill path (C=3072, N=4, T>=1536) for final head + RMSNorm."""
    dev = res_flat.device
    sq = torch.empty((tokens,), dtype=torch.float32, device=dev)
    out = torch.empty(lead + (3072,), dtype=torch.bfloat16, device=dev)

    fn_hilo = _get_fn_hilo(fn)
    if post_norm_w is not None and op_mode == 1:
        _hy4_ihc_prefill_norm_combine_sq_3072_kernel[(tokens,)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            sq,
            tokens,
            post_norm_eps,
            num_warps=8,
        )
    else:
        _hy4_ihc_prefill_combine_sq_3072_kernel[(tokens,)](
            aux_flat, res_flat, post_prev_flat, sq, tokens, OP_MODE=op_mode, num_warps=8
        )
    dots_hilo = torch.mm(
        res_flat.view(tokens, 12288), fn_hilo.t(), out_dtype=torch.float32
    )
    _hy4_ihc_prefill_mix_rmsnorm_3072_kernel[(tokens,)](
        res_flat,
        sq,
        dots_hilo,
        scale1,
        base,
        gamma,
        sq,
        out.view(tokens, 3072),
        out,
        sq,
        tokens,
        1,
        0.0,
        norm_eps,
        hc_eps,
        rms_eps,
        OUT_ROWS=4,
        QUANT_UE8M0=False,
        num_warps=4,
    )
    return out


def _launch_stage1_stage2_mix_rmsnorm(
    *,
    op_mode: int,
    aux_flat: torch.Tensor,
    res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor,
    fn: torch.Tensor,
    scale2: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    lead: tuple,
    tokens: int,
    hidden: int,
    n: int,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    return_fp8_ue8m0: bool,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
):
    if hidden == 3072 and n == 4 and tokens >= _PREFILL_GEMM_MIN_TOKENS:
        return _launch_prefill_gemm_mix_rmsnorm(
            op_mode=op_mode,
            aux_flat=aux_flat,
            res_flat=res_flat,
            post_prev_flat=post_prev_flat,
            fn=fn,
            scale2=scale2,
            base=base,
            gamma=gamma,
            lead=lead,
            tokens=tokens,
            norm_eps=norm_eps,
            hc_eps=hc_eps,
            rms_eps=rms_eps,
            magnitude=magnitude,
            return_fp8_ue8m0=return_fp8_ue8m0,
            post_norm_w=post_norm_w,
            post_norm_eps=post_norm_eps,
        )
    dev = res_flat.device
    if (
        hidden == 3072
        and n == 4
        and _IHC_CUDA_MIX_MIN_TOKENS
        <= tokens
        <= min(_IHC_CUDA_MIX_MAX_TOKENS, _IHC_CUDA_MAX_TOKENS)
        and aux_flat.is_contiguous()
        and res_flat.is_contiguous()
        and aux_flat.dtype == torch.bfloat16
        and gamma.dtype in (torch.bfloat16, torch.float32)
        and (
            post_norm_w is None
            or (
                post_norm_w.is_contiguous()
                and post_norm_w.dtype in (torch.bfloat16, torch.float32)
            )
        )
        and _supports_hy4_ihc_cuda(dev)
    ):
        ops = _get_ihc_cuda_ops()
        next_post = torch.empty(lead + (n,), dtype=torch.float32, device=dev)
        hidden_out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)
        quant = return_fp8_ue8m0 and (hidden % 512 == 0)
        if quant:
            aligned_m = ((tokens + 3) // 4) * 4
            q_fp8 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=dev)
            q_s_raw = torch.empty(
                (hidden // 512, aligned_m), dtype=torch.int32, device=dev
            )
        else:
            aligned_m = 1
            q_fp8 = None
            q_s_raw = None
        ops.hy4_ihc_combine_pre_mix_rmsnorm(
            op_mode,
            aux_flat,
            res_flat,
            post_prev_flat,
            post_norm_w,
            float(post_norm_eps),
            fn,
            scale2,
            base,
            gamma,
            next_post.view(tokens, n),
            hidden_out.view(tokens, hidden),
            q_fp8,
            q_s_raw,
            aligned_m,
            float(magnitude),
            float(norm_eps),
            float(hc_eps),
            float(rms_eps),
            2 * n,
            0,
        )
        fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:tokens, :]) if quant else None
        return next_post, hidden_out, fp8_pair

    use_norm_combine = (
        post_norm_w is not None
        and op_mode == 1
        and hidden == 3072
        and n == 4
        and _NORM_COMBINE_MIN_TOKENS <= tokens < _NORM_COMBINE_MAX_TOKENS
    )
    use_norm_combine_split2 = (
        use_norm_combine and tokens < _NORM_COMBINE_SPLIT2_MAX_TOKENS
    )
    if post_norm_w is not None and op_mode == 1 and not use_norm_combine:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    use_tc = (
        not use_norm_combine
        and hidden == 3072
        and n == 4
        and _TC_STAGE1_MIN_TOKENS <= tokens < _PREFILL_GEMM_MIN_TOKENS
    )
    if use_norm_combine_split2:
        splits_c, block_d, steps, nw1 = 2, 512, 3, 4
    elif use_norm_combine:
        splits_c, block_d, steps, nw1 = 1, 1024, 3, 8
    elif use_tc:
        splits_c, block_d, steps, nw1 = 6, 256, 2, 4
    else:
        splits_c, block_d, steps, nw1 = _select_stream_split(tokens, hidden)
    num_splits = n * splits_c
    num_splits_p2 = _next_pow2(num_splits)
    part_stride = 16
    block_c = _next_pow2(hidden)
    nw2 = 16 if block_c >= 8192 else (8 if block_c >= 2048 else 4)
    use_pdl = _supports_pdl(dev)
    wait_gdc = use_pdl and (not use_norm_combine) and (op_mode == 1 or op_mode == 3)
    pdl_s1_kw = {"launch_pdl": True} if wait_gdc else {}
    pdl_s2_kw = {"launch_pdl": True} if use_pdl else {}

    parts = torch.empty(
        (tokens, num_splits, part_stride), dtype=torch.float32, device=dev
    )
    next_post = torch.empty(lead + (n,), dtype=torch.float32, device=dev)
    hidden_out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)

    quant = return_fp8_ue8m0 and (hidden % 512 == 0)
    if quant:
        aligned_m = ((tokens + 3) // 4) * 4
        q_fp8 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=dev)
        q_s_raw = torch.empty((hidden // 512, aligned_m), dtype=torch.int32, device=dev)
    else:
        aligned_m = 1
        q_fp8 = hidden_out
        q_s_raw = parts

    if use_norm_combine_split2:
        # PDL launch (SM90+): the kernel's ramp overlaps the predecessor's
        # drain while its leading gdc_wait keeps raw/res/post_prev loads
        # ordered after the predecessor's writes. ~5% at T>=24 on SM103
        # (ihc_exp{3,4,5}_r1). The head wrapper below keeps the plain launch:
        # its 196KB fn slice fits L1, so the wait's acquire fence costs more
        # than the ramp overlap in back-to-back same-weight measurement.
        #
        # Round-2 (NCU, ihc_decode_baseline.json ncu_evidence): at T < 32 the
        # (T, 8) grid leaves >= 78% of the SMs idle and the kernel is
        # latency-bound (DRAM ~0% of peak, ~70% long-scoreboard stalls), so
        # doubling the warps per CTA to 8 halves each thread's load chain
        # (-14%/-11% standalone at T=6/24 on the SM103 pool). At T >= 32 the
        # grid covers the SMs and 8 warps oversubscribes them (+10%/+35% at
        # T=48/96 — the round-1 global sweep result, ihc_exp2_r1), so the
        # bucket keeps num_warps=4 there.
        mix_nw = 8 if tokens < _NORM_COMBINE_SPLIT_W8_MAX_TOKENS else 4
        pdl_split2_kw = {"launch_pdl": True} if use_pdl else {}
        _hy4_ihc_norm_combine_stage1_split2_3072_kernel[(tokens, 8)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            post_norm_eps,
            OUT_ROWS=8,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            WAIT_GDC=use_pdl,
            num_warps=mix_nw,
            **pdl_split2_kw,
        )
    elif use_norm_combine:
        _hy4_ihc_norm_combine_stage1_3072_kernel[(tokens, 4)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            post_norm_eps,
            OUT_ROWS=8,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            num_warps=8,
        )
    elif use_tc:
        bt = 32 if tokens >= 1024 else 16
        _hy4_ihc_stage1_tc_hilo_3072_kernel[(triton.cdiv(tokens, bt), num_splits)](
            aux_flat,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            BLOCK_D=block_d,
            STEPS=steps,
            SPLITS_C=splits_c,
            NUM_SPLITS=num_splits,
            PART_STRIDE=part_stride,
            BT=bt,
            OP_MODE=op_mode,
            USE_GDC=use_pdl,
            WAIT_GDC=wait_gdc,
            num_warps=nw1,
            **pdl_s1_kw,
        )
    else:
        _hy4_ihc_stage1_stream_split_kernel[(tokens, num_splits)](
            aux_flat,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            C=hidden,
            N=n,
            OUT_ROWS=2 * n,
            BLOCK_D=block_d,
            STEPS=steps,
            SPLITS_C=splits_c,
            NUM_SPLITS=num_splits,
            PART_STRIDE=part_stride,
            OP_MODE=op_mode,
            USE_GDC=use_pdl,
            WAIT_GDC=wait_gdc,
            num_warps=nw1,
            **pdl_s1_kw,
        )
    if hidden == 3072 and n == 4:
        _hy4_ihc_epilogue_mix_rmsnorm_3072_kernel[(tokens,)](
            res_flat,
            parts,
            scale2,
            base,
            gamma,
            next_post.view(tokens, n),
            hidden_out.view(tokens, hidden),
            q_fp8,
            q_s_raw,
            tokens,
            aligned_m,
            magnitude,
            norm_eps,
            hc_eps,
            rms_eps,
            NUM_SPLITS=num_splits,
            NUM_SPLITS_P2=num_splits_p2,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            QUANT_UE8M0=quant,
            PRELOAD_GAMMA=(num_splits != num_splits_p2),
            # bf16 split2 decode dispatch: hoist the parts-independent res
            # tiles above the parts reduction and widen to 8 warps (-9..-13%
            # on SM103, ihc_exp{4,5}_r1). The ue8m0 path keeps the original
            # on-demand res-load order (the hoist measured slower there) but
            # MUST match the 8-warp count: the split-axis tl.sum reduction
            # tree depends on the warp layout, and a 4-vs-8 mismatch rounds
            # p0..p3 differently, breaking the bf16 <-> inline-FP8
            # bit-exactness the community round-6 gate asserts on the
            # hidden output.
            HOIST_RES=(use_norm_combine_split2 and not quant),
            num_warps=8 if use_norm_combine_split2 else 4,
            **pdl_s2_kw,
        )
    else:
        _hy4_ihc_epilogue_mix_rmsnorm_kernel[(tokens,)](
            res_flat,
            parts,
            scale2,
            base,
            gamma,
            next_post.view(tokens, n),
            hidden_out.view(tokens, hidden),
            q_fp8,
            q_s_raw,
            tokens,
            aligned_m,
            magnitude,
            norm_eps,
            hc_eps,
            rms_eps,
            C=hidden,
            N=n,
            BLOCK_C=block_c,
            NUM_SPLITS=num_splits,
            NUM_SPLITS_P2=num_splits_p2,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            QUANT_UE8M0=quant,
            num_warps=4 if (quant and tokens >= 16 and block_c <= 4096) else nw2,
            **pdl_s2_kw,
        )
    fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:tokens, :]) if quant else None
    return next_post, hidden_out, fp8_pair


def _validate_hc_streams(
    streams: torch.Tensor,
    hc_mult: int,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    fn_rows: int,
):
    if not _HAS_TRITON or not _can_use_hc_pre(streams, hc_mult):
        return None
    hidden = int(streams.shape[-1])
    if hidden < 128 or hidden > 8192 or hidden % 128 != 0:
        return None
    dev = streams.device
    if not _check_gamma_and_hc_weights(
        dev, hidden, hc_mult, fn, scale, base, gamma, fn_rows=fn_rows
    ):
        return None
    lead = tuple(streams.shape[:-2])
    tokens = streams.numel() // (hc_mult * hidden)
    return lead, tokens, hidden, dev, streams.view(tokens, hc_mult, hidden)


def _validate_hc_combine_args(
    post_prev: torch.Tensor,
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    hc_mult: int,
    *,
    fn_rows: int,
    post_norm_w: torch.Tensor | None = None,
):
    parsed = _validate_hc_streams(
        residual, hc_mult, fn, scale, base, gamma, fn_rows=fn_rows
    )
    if parsed is None:
        return None
    lead, tokens, hidden, dev, res_flat = parsed
    if (
        sublayer_out.dtype != torch.bfloat16
        or not sublayer_out.is_contiguous()
        or sublayer_out.device != dev
        or tuple(sublayer_out.shape) != lead + (hidden,)
    ):
        return None
    if (
        post_prev.dtype != torch.float32
        or not post_prev.is_contiguous()
        or post_prev.device != dev
        or tuple(post_prev.shape) != lead + (hc_mult,)
    ):
        return None
    if post_norm_w is not None and (
        post_norm_w.device != dev
        or not post_norm_w.is_contiguous()
        or post_norm_w.dim() != 1
        or post_norm_w.numel() != hidden
    ):
        return None
    return (
        lead,
        tokens,
        hidden,
        res_flat,
        sublayer_out.view(tokens, hidden),
        post_prev.view(tokens, hc_mult),
    )


def ihc_combine_pre_mix_rmsnorm(
    post_prev: torch.Tensor,
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
):
    """Fused 2-kernel 3-stage PDL/GDC iHC transition: optional sublayer post-norm
    + in-place ``combine`` + next ``hc_pre`` + ``apply_mix`` + ``hy4_rmsnorm``
    (+ optional inline UE8M0 FP8 quant).

    When ``return_fp8_ue8m0=False`` returns ``(residual, next_post, hidden)``;
    when ``True`` returns ``(residual, next_post, hidden, fp8_pair_or_None)``.
    Returns ``None`` on gate miss."""
    n = hc_mult
    parsed = _validate_hc_combine_args(
        post_prev,
        sublayer_out,
        residual,
        fn,
        scale,
        base,
        gamma,
        n,
        fn_rows=2 * n,
        post_norm_w=post_norm_w,
    )
    if parsed is None:
        return None
    lead, tokens, hidden, res_flat, out_flat, post_prev_flat = parsed

    next_post, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(
        op_mode=1,
        aux_flat=out_flat,
        res_flat=res_flat,
        post_prev_flat=post_prev_flat,
        fn=fn,
        scale2=scale.reshape(2),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=hidden,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        magnitude=magnitude,
        return_fp8_ue8m0=return_fp8_ue8m0,
        post_norm_w=post_norm_w,
        post_norm_eps=post_norm_eps,
    )
    if return_fp8_ue8m0:
        return residual, next_post, hidden_out, fp8_pair
    return residual, next_post, hidden_out


def ihc_pre_mix_rmsnorm(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,
):
    """Fused 2-kernel PDL/GDC ``hc_pre`` + ``apply_mix`` + ``hy4_rmsnorm``
    (+ optional inline UE8M0 FP8 quant)."""
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=2 * n)
    if parsed is None:
        return None
    lead, tokens, hidden, _, res_flat = parsed
    post_out, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(
        op_mode=0,
        aux_flat=res_flat,
        res_flat=res_flat,
        post_prev_flat=scale,
        fn=fn,
        scale2=scale.reshape(2),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=hidden,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        magnitude=magnitude,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )
    if return_fp8_ue8m0:
        return post_out, hidden_out, fp8_pair
    return post_out, hidden_out


def ihc_add_pre_mix_rmsnorm(
    streams: torch.Tensor,
    delta: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,
):
    """Fused in-place ``streams += delta`` (Engram) + ``hc_pre`` + ``apply_mix``
    + ``hy4_rmsnorm`` (+ optional inline UE8M0 FP8 quant) in 2 PDL/GDC kernels."""
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=2 * n)
    if parsed is None:
        return None
    lead, tokens, hidden, dev, res_flat = parsed
    if (
        delta.dtype != torch.bfloat16
        or not delta.is_contiguous()
        or delta.device != dev
        or tuple(delta.shape) != tuple(streams.shape)
    ):
        return None
    post_out, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(
        op_mode=2,
        aux_flat=delta.view(tokens, n, hidden),
        res_flat=res_flat,
        post_prev_flat=scale,
        fn=fn,
        scale2=scale.reshape(2),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=hidden,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        magnitude=magnitude,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )
    if return_fp8_ue8m0:
        return streams, post_out, hidden_out, fp8_pair
    return streams, post_out, hidden_out


def ihc_expand_streams(hidden: torch.Tensor, hc_mult: int = 4) -> torch.Tensor | None:
    """Zero-ATen stream replication ``[..., C] -> [..., N, C]``."""
    if (
        not _HAS_TRITON
        or hc_mult != 4
        or not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or not hidden.is_contiguous()
        or hidden.dim() not in (2, 3)
        or hidden.numel() == 0
    ):
        return None
    lead = tuple(hidden.shape[:-1])
    c = int(hidden.shape[-1])
    tokens = hidden.numel() // c
    out = torch.empty(lead + (hc_mult, c), dtype=hidden.dtype, device=hidden.device)
    block_d = 256 if c >= 256 else _next_pow2(max(c, 16))
    _hy4_ihc_expand_streams_kernel[(tokens, triton.cdiv(c, block_d))](
        hidden.view(tokens, c),
        out.view(tokens, hc_mult, c),
        tokens,
        C=c,
        N=hc_mult,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def ihc_expand_pre_mix_rmsnorm(
    hidden: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    magnitude: float,
    hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,
):
    """Fused layer-0 stream expand ``[B, S, C] -> [B, S, N, C]`` + layer-0
    ``attn_hc`` pre-mix + ``apply_mix`` + ``hy4_rmsnorm`` in 2 PDL/GDC kernels."""
    if (
        not _HAS_TRITON
        or hc_mult != 4
        or not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or not hidden.is_contiguous()
        or hidden.dim() not in (2, 3)
        or hidden.numel() == 0
    ):
        return None
    n = hc_mult
    c = int(hidden.shape[-1])
    if c < 128 or c > 8192 or c % 128 != 0 or (n * c) % 256 != 0:
        return None
    dev = hidden.device
    if not _check_gamma_and_hc_weights(
        dev, c, n, fn, scale, base, gamma, fn_rows=2 * n
    ):
        return None

    lead = tuple(hidden.shape[:-1])
    tokens = hidden.numel() // c
    streams = torch.empty(lead + (n, c), dtype=torch.bfloat16, device=dev)
    post_out, norm_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(
        op_mode=3,
        aux_flat=hidden.view(tokens, c),
        res_flat=streams.view(tokens, n, c),
        post_prev_flat=scale,
        fn=fn,
        scale2=scale.reshape(2),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=c,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        magnitude=magnitude,
        return_fp8_ue8m0=return_fp8_ue8m0,
    )
    if return_fp8_ue8m0:
        return streams, post_out, norm_out, fp8_pair
    return streams, post_out, norm_out


def _launch_head_rmsnorm(
    *,
    op_mode: int,
    aux_flat: torch.Tensor,
    res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor,
    fn: torch.Tensor,
    scale1: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    lead: tuple,
    tokens: int,
    hidden: int,
    n: int,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
) -> torch.Tensor:
    if hidden == 3072 and n == 4 and tokens >= _PREFILL_GEMM_MIN_TOKENS:
        return _launch_prefill_gemm_head_rmsnorm(
            op_mode=op_mode,
            aux_flat=aux_flat,
            res_flat=res_flat,
            post_prev_flat=post_prev_flat,
            fn=fn,
            scale1=scale1,
            base=base,
            gamma=gamma,
            lead=lead,
            tokens=tokens,
            norm_eps=norm_eps,
            hc_eps=hc_eps,
            rms_eps=rms_eps,
            post_norm_w=post_norm_w,
            post_norm_eps=post_norm_eps,
        )
    dev = res_flat.device
    if (
        hidden == 3072
        and n == 4
        and _IHC_CUDA_HEAD_MIN_TOKENS <= tokens <= _IHC_CUDA_MAX_TOKENS
        and aux_flat.is_contiguous()
        and res_flat.is_contiguous()
        and aux_flat.dtype == torch.bfloat16
        and gamma.dtype in (torch.bfloat16, torch.float32)
        and (
            post_norm_w is None
            or (
                post_norm_w.is_contiguous()
                and post_norm_w.dtype in (torch.bfloat16, torch.float32)
            )
        )
        and _supports_hy4_ihc_cuda(dev)
    ):
        ops = _get_ihc_cuda_ops()
        out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)
        ops.hy4_ihc_combine_pre_mix_rmsnorm(
            op_mode,
            aux_flat,
            res_flat,
            post_prev_flat,
            post_norm_w,
            float(post_norm_eps),
            fn,
            scale1,
            base,
            gamma,
            out,
            out.view(tokens, hidden),
            None,
            None,
            1,
            0.0,
            float(norm_eps),
            float(hc_eps),
            float(rms_eps),
            n,
            0,
        )
        return out

    use_norm_combine = (
        post_norm_w is not None
        and op_mode == 1
        and hidden == 3072
        and n == 4
        and _NORM_COMBINE_MIN_TOKENS <= tokens < _NORM_COMBINE_MAX_TOKENS
    )
    use_norm_combine_split2 = (
        use_norm_combine and tokens < _NORM_COMBINE_SPLIT2_MAX_TOKENS
    )
    if post_norm_w is not None and op_mode == 1 and not use_norm_combine:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    if use_norm_combine_split2:
        splits_c, block_d, steps, nw1 = 2, 512, 3, 4
    elif use_norm_combine:
        splits_c, block_d, steps, nw1 = 1, 1024, 3, 8
    else:
        splits_c, block_d, steps, nw1 = _select_stream_split(tokens, hidden)
    num_splits = n * splits_c
    num_splits_p2 = _next_pow2(num_splits)
    part_stride = 8
    block_c = _next_pow2(hidden)
    nw2 = 16 if block_c >= 8192 else (8 if block_c >= 2048 else 4)
    use_pdl = _supports_pdl(dev)
    wait_gdc = use_pdl and (not use_norm_combine) and (op_mode == 1)
    pdl_s1_kw = {"launch_pdl": True} if wait_gdc else {}
    pdl_s2_kw = {"launch_pdl": True} if use_pdl else {}

    parts = torch.empty(
        (tokens, num_splits, part_stride), dtype=torch.float32, device=dev
    )
    out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)
    if use_norm_combine_split2:
        _hy4_ihc_norm_combine_stage1_split2_3072_kernel[(tokens, 8)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            post_norm_eps,
            OUT_ROWS=n,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            num_warps=4,
        )
    elif use_norm_combine:
        _hy4_ihc_norm_combine_stage1_3072_kernel[(tokens, 4)](
            aux_flat,
            post_norm_w,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            post_norm_eps,
            OUT_ROWS=n,
            PART_STRIDE=part_stride,
            USE_GDC=use_pdl,
            num_warps=8,
        )
    else:
        _hy4_ihc_stage1_stream_split_kernel[(tokens, num_splits)](
            aux_flat,
            res_flat,
            post_prev_flat,
            fn,
            parts,
            tokens,
            C=hidden,
            N=n,
            OUT_ROWS=n,
            BLOCK_D=block_d,
            STEPS=steps,
            SPLITS_C=splits_c,
            NUM_SPLITS=num_splits,
            PART_STRIDE=part_stride,
            OP_MODE=op_mode,
            USE_GDC=use_pdl,
            WAIT_GDC=wait_gdc,
            num_warps=nw1,
            **pdl_s1_kw,
        )
    _hy4_ihc_head_epilogue_rmsnorm_kernel[(tokens,)](
        res_flat,
        parts,
        scale1,
        base,
        gamma,
        out.view(tokens, hidden),
        tokens,
        norm_eps,
        hc_eps,
        rms_eps,
        C=hidden,
        N=n,
        BLOCK_C=block_c,
        NUM_SPLITS=num_splits,
        NUM_SPLITS_P2=num_splits_p2,
        PART_STRIDE=part_stride,
        USE_GDC=use_pdl,
        num_warps=nw2,
        **pdl_s2_kw,
    )
    return out


def ihc_head_rmsnorm(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    hc_mult: int = 4,
) -> torch.Tensor | None:
    """Fused final ``Hy4HyperHead`` collapse + ``final_ln`` RMSNorm in 2
    PDL/GDC stream-split kernels."""
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=n)
    if parsed is None:
        return None
    lead, tokens, hidden, _, res_flat = parsed
    return _launch_head_rmsnorm(
        op_mode=0,
        aux_flat=res_flat,
        res_flat=res_flat,
        post_prev_flat=scale,
        fn=fn,
        scale1=scale.reshape(1),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=hidden,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
    )


def ihc_combine_head_rmsnorm(
    post_prev: torch.Tensor,
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    rms_eps: float,
    hc_mult: int = 4,
    post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,
) -> torch.Tensor | None:
    """Fused last-layer [post-norm +] in-place ``combine`` + ``Hy4HyperHead``
    collapse + ``final_ln`` RMSNorm in 2 PDL/GDC stream-split kernels."""
    n = hc_mult
    parsed = _validate_hc_combine_args(
        post_prev,
        sublayer_out,
        residual,
        fn,
        scale,
        base,
        gamma,
        n,
        fn_rows=n,
        post_norm_w=post_norm_w,
    )
    if parsed is None:
        return None
    lead, tokens, hidden, res_flat, out_flat, post_prev_flat = parsed
    return _launch_head_rmsnorm(
        op_mode=1,
        aux_flat=out_flat,
        res_flat=res_flat,
        post_prev_flat=post_prev_flat,
        fn=fn,
        scale1=scale.reshape(1),
        base=base,
        gamma=gamma,
        lead=lead,
        tokens=tokens,
        hidden=hidden,
        n=n,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        post_norm_w=post_norm_w,
        post_norm_eps=post_norm_eps,
    )


def ihc_embed_lookup(
    embed: torch.Tensor, input_ids: torch.Tensor
) -> torch.Tensor | None:
    """Zero-ATen vocab lookup for CUDA bf16 embeddings (handles int32 & int64)."""
    if (
        not _HAS_TRITON
        or not embed.is_cuda
        or not input_ids.is_cuda
        or embed.device != input_ids.device
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or embed.dim() != 2
        or embed.dtype != torch.bfloat16
        or not embed.is_contiguous()
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not input_ids.is_contiguous()
        or input_ids.numel() == 0
    ):
        return None
    d = int(embed.shape[1])
    tokens = int(input_ids.numel())
    out = torch.empty(
        tuple(input_ids.shape) + (d,), dtype=embed.dtype, device=embed.device
    )
    block_d = 512 if d >= 512 else _next_pow2(max(d, 16))
    use_pdl = _supports_pdl(embed.device)
    _hy4_ihc_embed_lookup_kernel[(tokens, triton.cdiv(d, block_d))](
        embed,
        input_ids.view(tokens),
        out.view(tokens, d),
        tokens,
        D=d,
        BLOCK_D=block_d,
        USE_GDC=use_pdl,
        num_warps=4,
    )
    return out


def ihc_tp_gather_transpose(
    gathered: torch.Tensor, tp_size: int, rows: int, width: int
) -> torch.Tensor | None:
    """Zero-ATen ``gathered.reshape(tp, rows, w).transpose(0, 1).reshape(rows, tp*w)``."""
    if (
        not _HAS_TRITON
        or tp_size <= 1
        or tp_size > 16
        or rows <= 0
        or width <= 0
        or not gathered.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or gathered.dtype != torch.bfloat16
        or not gathered.is_contiguous()
        or gathered.numel() != tp_size * rows * width
    ):
        return None
    out = torch.empty(
        (rows, tp_size * width), dtype=gathered.dtype, device=gathered.device
    )
    block_w = 256 if width >= 256 else _next_pow2(max(width, 16))
    _hy4_ihc_tp_gather_transpose_kernel[(rows, triton.cdiv(width, block_w))](
        gathered.view(tp_size, rows, width),
        out.view(rows, tp_size, width),
        rows,
        TP_SIZE=tp_size,
        WIDTH=width,
        BLOCK_W=block_w,
        num_warps=4,
    )
    return out
