"""Hy4-flash iHC epilogue Triton kernels (P2 iHC fusion, stage 3 / R6).

The two REMAINING eager epilogues around the stage-1/2 iHC kernels, each
collapsed into ONE Triton launch (both dispatch sites are opt-in via the
``use_ihc_epilogue`` args flag — the FlashMLA ``use_flash_mla_decode``
pattern; gate miss returns ``None`` and the caller runs its eager body
verbatim, the CPU oracle contract):

  * ``ihc_post_merge`` — the ``Hy4HyperConnection.combine`` merge
    ``post[..., None] * sublayer_out[..., None, :] + residual``. Stage 1
    routed this through the vendored TileLang ``mhc_post`` with a
    fabricated identity ``eye(4)`` comb (an eye-fill + expand-copy + the
    full 4x4 comb-matrix machinery: 3 launches + 64 B/token comb traffic
    per call, 2 calls per layer = 84/step on the 42-layer model). The
    Triton kernel is elementwise fp32 with ONE output cast and NO
    reductions; ``enable_fp_fusion=False`` keeps the fp32 mul-round /
    add-round sequence distinct from an FMA contraction, so the result is
    BIT-EXACT vs the eager fp32 oracle on any architecture.
  * ``sigmoid_gate_mul`` — the attention eager-tail gate chain
    (``sigmoid``, ``mul``, ``transpose-copy`` = 3 launches per layer; 42
    layers = the 84 sigmoid+mul kernels/step the R6 survey counts). ONE
    kernel reads the head-major [B, H, S, v] attn and the token-major
    [B, S, H, v] gate and writes token-major [B, S, H*v] directly — the
    transpose+reshape copy disappears (3 launches -> 1).

Provenance — adapted from SGLang (Apache-2.0) and its vLLM diff twin:

  * SGLang ``python/sglang/kernels/ops/layernorm/hy4_ihc.py`` @ 55bf3380
    (PR #36805 "Support Hy4-preview") — ``_hy4_ihc_post_kernel`` /
    ``fused_hy4_ihc_post`` (near-verbatim port; grid, BLOCK_D=1024,
    num_warps=4, the HC_POW2 masking and the per-m static_range body all
    match the reference);
  * SGLang ``python/sglang/kernels/ops/elementwise/elementwise.py`` @
    9fbab1f6 (PR #51080 lineage) — ``_fused_sigmoid_mul_kernel`` /
    ``fused_sigmoid_mul`` (the strided-gate form, the BLOCK_H heuristic
    and the ROUND_SIGMOID machinery; SGLang's optional flag becomes a
    hard constant here — see the rounding pin below);
  * vLLM PR #55059 "[Kernel][HY V4] Add Triton iHC pre/post fallback" @
    798a6682 (``vllm/models/hy_v4/nvidia/triton_ihc.py``) — the diff twin
    of the SGLang post kernel, diffed against the SGLang original before
    the port.
  The SGLang hpc-wheel tier (``_hpc_ihc_op``) is license-unverified and
  is NOT ported.

Semantic deltas vs the references (ours is authoritative everywhere they
differ):

  1. ROUND_SIGMOID: the reference default is ``False`` (single rounding —
     NOT bit-equal to an eager ``attn * torch.sigmoid(gate)`` fallback).
     OURS is hard-set ``True``: the eager oracle attention.py:327-329
     rounds ``sigmoid(gate)`` to bf16 BEFORE the fp32-opmath multiply
     (double rounding — SGLang's mla_output_gate.py documents exactly
     this rounding as the bit-matching choice). The wrapper pins the
     constant at the ``_launch_sigmoid_gate_mul`` seam (a flip is silent
     at family tolerance — the two-eps precedent).
  2. Post output placement: the reference allocates a fresh ``y``; OURS
     writes IN-PLACE into the residual buffer (the block.py stage-1
     lifecycle contract "combine writes INTO the residual buffer" +
     zero allocations under CUDA graphs). Safe because each program owns
     a disjoint (token, d-block) tile and loads its residual elements
     before storing the same elements (the store depends on the load).
  3. Post lead rank: the reference accepts the flat 2-D/3-D form only;
     OURS flattens any ``[..., N, C]`` lead (the (B, S) production form)
     through contiguity-gated metadata-only views.
  4. Sigmoid-mul layout: the reference reads token-major attn and keeps
     the transpose outside; OURS reads head-major [B, H, S, v] attn and
     writes token-major [B, S, H*v] — absorbing the transpose copy.
     ``S`` stays a runtime arg (no per-S recompile).
  5. Dropped reference features: the PDL/``launch_pdl`` launch path
     (sm90+ perf feature, no correctness role), the fp8 QUANT branch
     (Qwen3.5-only; our o_proj input is bf16), the flat/2-D gate form and
     the ``torch.fx`` symbolic-shape guards (our call site has exactly
     one form).
  6. No eps/magnitude exists in either kernel: the post mix was already
     produced upstream (eager or the stage-2 ``ihc_pre_fuse`` Triton
     kernel, which carries the two-eps/magnitude pins).

Failure discipline (mirrors hc_kernels / hc_pre_kernel, the stricter
variant):

  * Gate miss — inputs fail the availability predicate (CPU / non-bf16 /
    non-contiguous / grad enabled / hc_mult != 4 / (N*C) % 256 != 0 /
    HIP / shape mismatch): the wrapper returns ``None`` and the caller
    runs its existing eager body unchanged.
  * Upstream producer bugs (non-bf16 sublayer output, non-fp32 or
    non-contiguous post mix, leading-shape/hidden mismatch, wrong
    device) raise loud ``RuntimeError`` with HY4_IHC_EPI_* tags and
    shape context — never disguised as availability misses (the kernels
    read raw flat offsets and would silently mis-read otherwise).
  * Runtime failure (triton import / JIT / launch) re-raises
    ``RuntimeError`` chained ``from e`` with the cause inlined in the
    message text (C++ callers print what() only).

CUDA-graph safety: no host sync anywhere (``S``/shapes are host metadata
or runtime kernel args, never ``.item()``); ``ihc_post_merge`` performs
zero allocations (in-place); ``sigmoid_gate_mul`` allocates its output
with ``torch.empty`` (the graph-private pool under capture). First-call
JIT compilation must precede capture (the engine's pre-capture warmup,
the same contract as every other Triton kernel in the repo).

Import safety: NO module-level CUDA work — triton imports under
try/except so this module stays CPU-importable (the hc_pre_kernel
convention).
"""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.hy4flash._utils import _can_use_ihc

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _hy4_ihc_post_kernel(
        out_ptr,  # *bf16 [tokens, hidden] — sublayer output (flat view)
        res_ptr,  # *bf16 [tokens, hc_mult, hidden] — residual (flat view)
        post_ptr,  # *fp32 [tokens, hc_mult]
        y_ptr,  # *bf16 [tokens, hc_mult, hidden] — == res_ptr (in-place)
        hidden_size: tl.constexpr,
        HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """y[t, m, d] = post[t, m] * x[t, d] + residual[t, m, d]: fp32
        interior (both casts on load), ONE cast to the y dtype at the
        store — the eager combine oracle, bit-for-bit when FMA is
        disabled at the launch (mul-round / add-round stay distinct)."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        m_idx = tl.arange(0, HC_POW2)
        m_mask = m_idx < HC_MULT
        post = tl.load(post_ptr + pid_t * HC_MULT + m_idx, mask=m_mask, other=0.0)

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < hidden_size
        out_block = tl.load(
            out_ptr + pid_t * hidden_size + d_offs, mask=d_mask, other=0.0
        )
        out_block = out_block.to(tl.float32)

        res_row = res_ptr + pid_t * HC_MULT * hidden_size
        y_row = y_ptr + pid_t * HC_MULT * hidden_size
        for m in tl.static_range(HC_MULT):
            res_block = tl.load(
                res_row + m * hidden_size + d_offs, mask=d_mask, other=0.0
            )
            post_m = tl.sum(tl.where(m_idx == m, post, 0.0), axis=0)
            y_block = post_m * out_block + res_block.to(tl.float32)
            tl.store(
                y_row + m * hidden_size + d_offs,
                y_block.to(y_ptr.dtype.element_ty),
                mask=d_mask,
            )

    @triton.jit(do_not_specialize=["S"])
    def _hy4_sigmoid_gate_mul_kernel(
        out_ptr,  # *bf16 [B*S, H*HEAD_DIM] token-major
        attn_ptr,  # *bf16 [B, H, S, HEAD_DIM] head-major contiguous
        gate_ptr,  # *bf16 [B*S, H*HEAD_DIM] token-major contiguous
        S,  # runtime sequence length (no per-S recompile)
        attn_sB,
        attn_sH,
        attn_sS,  # attn strides (the [B,H,S,v] OR the flash [H,T,v] form)
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        hidden_dim: tl.constexpr,  # H * HEAD_DIM
        BLOCK_H: tl.constexpr,
        ROUND_SIGMOID: tl.constexpr,  # pinned True at the wrapper/seam
    ):
        """out[b, s, h*HEAD_DIM + d] = attn[b, h, s, d] *
        round_bf16(sigmoid(gate[b, s, h, d])) — the double-rounding
        chain of the eager ``attn * torch.sigmoid(gate)`` pair."""
        # int64 BEFORE the row multiplies: B*S*H*v can exceed 2^31 at
        # prefill (the dsv41 _fused_rmsnorm_rope pitfall).
        pid_row = tl.program_id(0).to(tl.int64)
        pid_block = tl.program_id(1)

        offsets = pid_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offsets < hidden_dim
        head = (offsets // HEAD_DIM).to(tl.int64)
        d = offsets.to(tl.int64) - head * HEAD_DIM

        b = pid_row // S
        s = pid_row - b * S
        # attn head-major: either [B,H,S,v] contiguous (sB=H*S*v,
        # sH=S*v, sS=v) or the flash arm's [H, T=B*S, v] (sB=S*v,
        # sH=T*v, sS=v) — the strides ride as runtime params.
        attn_off = b * attn_sB + head * attn_sH + s * attn_sS + d
        attn = tl.load(attn_ptr + attn_off, mask=mask, other=0.0).to(tl.float32)
        # gate [B, S, H, v] token-major: pid_row*hidden + head*v + d (the
        # SGLang strided-gate form with strides (hidden, HEAD_DIM)).
        gate_off = pid_row * hidden_dim + head * HEAD_DIM + d
        g = tl.load(gate_ptr + gate_off, mask=mask, other=0.0)
        sig = tl.sigmoid(g.to(tl.float32))
        if ROUND_SIGMOID:
            # round the sigmoid to the gate dtype BEFORE the multiply —
            # bit-matches the unfused torch.sigmoid + mul pair (our eager
            # oracle; the SGLang hy4 default False is the delta we do NOT
            # take, see the module docstring).
            sig = sig.to(gate_ptr.dtype.element_ty).to(tl.float32)
        result = attn * sig
        tl.store(
            out_ptr + pid_row * hidden_dim + offsets,
            result.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel(
        attn_ptr,  # bf16 [H, T, 256] contiguous
        gate_ptr,  # bf16 [T, H * 256] contiguous
        out_q_ptr,  # fp8_e4m3 [T, H * 256] contiguous
        out_s_ptr,  # int32 [NUM_K4, aligned_m] col-major TMA-aligned UE8M0
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,  # 256
    ):
        """Fused flash-MLA sigmoid gate epilogue + group-128 UE8M0 FP8 quant
        for decode (T < 256): processes all 4 groups (2 heads x 256) in parallel
        across 4 warps (1 warp per 128-element group -> intra-warp reduction,
        coalesced 512B gate/FP8 IO), bit-exact to sigmoid_gate_mul_flash
        followed by sgl_per_token_group_quant_fp8(scale_ue8m0=True)."""
        t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        sub = tl.arange(0, 4)
        offs = tl.arange(0, 128)
        h = g4 * 2 + (sub // 2)
        v_off = (sub % 2) * 128
        a_off = (h[:, None] * T + t) * V + v_off[:, None] + offs[None, :]
        g_off = t * (H * V) + (g4 * 4 + sub[:, None]) * 128 + offs[None, :]
        a = tl.load(attn_ptr + a_off).to(tl.float32)
        gv = tl.load(gate_ptr + g_off).to(tl.float32)
        sig = tl.sigmoid(gv).to(tl.bfloat16).to(tl.float32)
        val = (a * sig).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(val), axis=1), 1e-4)
        raw_s = amax / 448.0
        bits = raw_s.to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        qval = tl.clamp(val / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_q_ptr + g_off, qval)
        packed = tl.sum((exp & 0xFF) << (sub * 8), axis=0)
        tl.store(out_s_ptr + g4 * aligned_m + t, packed)

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel(
        attn_ptr,  # bf16 [H, T, 256] contiguous
        gate_ptr,  # bf16 [T, H * 256] contiguous
        out_q_ptr,  # fp8_e4m3 [T, H * 256] contiguous
        out_s_ptr,  # int32 [NUM_K4, aligned_m] col-major TMA-aligned UE8M0
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,  # 256
        BT: tl.constexpr,
    ):
        """Vectorized 3D [BT, 4, 128] token-tiled fused flash-MLA gate + UE8M0
        FP8 quant for T >= 32: coalesced BT-token attn/gate/FP8 IO, coalesced
        BT int32 scale stores, and parallel 4-group reduction with no loop."""
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        sub = tl.arange(0, 4)
        offs = tl.arange(0, 128)
        h = g4 * 2 + (sub // 2)
        v_off = (sub % 2) * 128
        a_off = (
            (h[None, :, None] * T + t[:, None, None]) * V
            + v_off[None, :, None]
            + offs[None, None, :]
        )
        g_off = (
            t[:, None, None] * (H * V)
            + (g4 * 4 + sub[None, :, None]) * 128
            + offs[None, None, :]
        )
        a = tl.load(attn_ptr + a_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        gv = tl.load(gate_ptr + g_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(gv).to(tl.bfloat16).to(tl.float32)
        val = (a * sig).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(val), axis=2), 1e-4)
        bits = (amax / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        qval = tl.clamp(val / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_q_ptr + g_off, qval, mask=tmask[:, None, None])
        packed = tl.sum((exp & 0xFF) << (sub[None, :] * 8), axis=1)
        tl.store(out_s_ptr + g4 * aligned_m + t, packed, mask=tmask)

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel(
        attn_ptr,  # bf16 [H, T, 256] contiguous
        gate_ptr,  # bf16 [T, H * 256] contiguous
        out_q_ptr,  # fp8_e4m3 [T, H * 256] contiguous
        out_s_ptr,  # int32 [NUM_K4, aligned_m] col-major TMA-aligned UE8M0
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,  # 256
        BT: tl.constexpr,
    ):
        """Split-head prefill (T > 256) fused flash-MLA gate + UE8M0 FP8 quant:
        processes Head 0 then Head 1 sequentially per g4 tile, halving peak
        register pressure so BT=16 runs at full SM103 occupancy with coalesced
        16-token attn/gate IO, bit-exact to _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel.
        """
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        offs = tl.arange(0, 128)
        s2 = tl.arange(0, 2)

        h0 = g4 * 2
        a0_off = (
            (h0 * T + t[:, None, None]) * V
            + s2[None, :, None] * 128
            + offs[None, None, :]
        )
        g0_off = (
            t[:, None, None] * (H * V)
            + (g4 * 4 + s2[None, :, None]) * 128
            + offs[None, None, :]
        )
        a0 = tl.load(attn_ptr + a0_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        gv0 = tl.load(gate_ptr + g0_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        val0 = (
            (a0 * tl.sigmoid(gv0).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        am0 = tl.maximum(tl.max(tl.abs(val0), axis=2), 1e-4)
        b0 = (am0 / 448.0).to(tl.int32, bitcast=True)
        e0 = ((b0 >> 23) & 0xFF) + tl.where((b0 & 0x7FFFFF) != 0, 1, 0)
        sf0 = (e0 << 23).to(tl.float32, bitcast=True)
        tl.store(
            out_q_ptr + g0_off,
            tl.clamp(val0 / sf0[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],
        )

        h1 = g4 * 2 + 1
        a1_off = (
            (h1 * T + t[:, None, None]) * V
            + s2[None, :, None] * 128
            + offs[None, None, :]
        )
        g1_off = (
            t[:, None, None] * (H * V)
            + (g4 * 4 + 2 + s2[None, :, None]) * 128
            + offs[None, None, :]
        )
        a1 = tl.load(attn_ptr + a1_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        gv1 = tl.load(gate_ptr + g1_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        val1 = (
            (a1 * tl.sigmoid(gv1).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        am1 = tl.maximum(tl.max(tl.abs(val1), axis=2), 1e-4)
        b1 = (am1 / 448.0).to(tl.int32, bitcast=True)
        e1 = ((b1 >> 23) & 0xFF) + tl.where((b1 & 0x7FFFFF) != 0, 1, 0)
        sf1 = (e1 << 23).to(tl.float32, bitcast=True)
        tl.store(
            out_q_ptr + g1_off,
            tl.clamp(val1 / sf1[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],
        )

        p0 = tl.sum((e0 & 0xFF) << (s2[None, :] * 8), axis=1)
        p1 = tl.sum((e1 & 0xFF) << ((s2[None, :] + 2) * 8), axis=1)
        tl.store(out_s_ptr + g4 * aligned_m + t, p0 | p1, mask=tmask)


# BLOCK_D of the post kernel (the reference constant; the hidden dim is
# masked per tile so 64..3072 all work).
_POST_BLOCK_D = 1024


def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (
        f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, "
        f"dtype={t.dtype}, device={t.device}"
    )
    return f"{base}, {extra}" if extra else base


def _launch_ihc_post(
    out2d: torch.Tensor,
    res3d: torch.Tensor,
    post2d: torch.Tensor,
    y3d: torch.Tensor,
    *,
    tokens: int,
    hidden: int,
    hc_mult: int,
    block: int,
    enable_fp_fusion: bool,
):
    """The Triton seam for the post-merge kernel (the ``_launch_hc_pre``
    convention): everything that touches triton lives here so the tests
    can pin the wiring at the mock seam — the IN-PLACE ``y`` (same
    storage as the residual), the flat [tokens, ...] views, the
    grid/BLOCK choice, and ``enable_fp_fusion=False`` (LOAD-BEARING for
    bit-exactness: with FMA the fp32 product is not rounded before the
    add, diverging from the eager mul-round/add-round chain in the last
    bits — silent at family tolerance, so it is pinned here, the two-eps
    precedent). Fills ``y3d`` in place."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_TRITON: triton is unavailable; the fused iHC "
            "post-merge kernel requires it. "
            + _shape_ctx(res3d, extra=f"tokens={tokens}, hidden={hidden}")
        )
    _hy4_ihc_post_kernel[(tokens, triton.cdiv(hidden, block))](
        out2d,
        res3d,
        post2d,
        y3d,
        hidden_size=hidden,
        HC_MULT=hc_mult,
        HC_POW2=triton.next_power_of_2(hc_mult),
        BLOCK_D=block,
        num_warps=4,
        # Disable FMA: eager rounds the fp32 product before the add (the
        # upstream comment, kept load-bearing — see the seam docstring).
        enable_fp_fusion=enable_fp_fusion,
    )


def ihc_post_merge(
    post: torch.Tensor,
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    hc_mult: int = 4,
) -> torch.Tensor | None:
    """Fused iHC combine merge ``post * sublayer_out + residual`` in ONE
    Triton launch, IN-PLACE into the residual buffer (which is returned).

    Gate: the shared stage-1 predicate ``hc_kernels._can_use_ihc`` on the
    residual (bf16 CUDA non-HIP, hc_mult == 4, shape[-2] == hc_mult,
    no-grad, numel > 0, contiguous, (N*C) % 256 == 0) — the same gate
    ``ihc_combine`` / ``ihc_pre_fuse`` use, so gate uniformity (and the
    mini-args (4*16)%256 exclusion) is preserved by design.

    Contract (fail-loud, the ``ihc_combine`` discipline): ``sublayer_out``
    bf16 + contiguous with a matching lead and hidden size, ``post`` fp32
    + contiguous with a matching lead and ``hc_mult`` tail, all on the
    residual's device. The kernel reads raw flat offsets — a stray
    dtype/layout would silently mis-read, so these are producer bugs to
    fix at the source, never availability misses.

    Returns the residual buffer itself (the merged streams, shape
    preserved — the write is layout-flat), or ``None`` on gate miss —
    the caller then runs its eager fp32 body verbatim. Bit-exact vs the
    eager oracle: fp32 interior, no reductions, FMA disabled.
    """
    if not _can_use_ihc(residual, hc_mult):
        return None
    lead = tuple(residual.shape[:-2])
    hidden = int(residual.shape[-1])
    n = int(residual.shape[-2])
    if sublayer_out.dtype != torch.bfloat16:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_DTYPE: hy4 ihc_post_merge requires a bfloat16 "
            f"sublayer output; got sublayer_out.dtype={sublayer_out.dtype}, "
            f"sublayer_out.shape={tuple(sublayer_out.shape)}. This is an "
            "upstream dtype bug — fix the producer (attention/MLP/dense all "
            "end in hy4_rmsnorm, which preserves the bf16 input dtype) "
            "rather than treating it as a kernel availability miss. "
            + _shape_ctx(residual)
        )
    if not sublayer_out.is_contiguous():
        raise RuntimeError(
            "HY4_IHC_EPI_POST_CONTIG: hy4 ihc_post_merge requires a "
            "contiguous sublayer output; got "
            f"sublayer_out.shape={tuple(sublayer_out.shape)}, "
            f"stride={tuple(sublayer_out.stride())}. Fix the producer "
            "layout instead of hiding a copy here. " + _shape_ctx(residual)
        )
    if post.dtype != torch.float32:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_MIX_DTYPE: hy4 ihc_post_merge requires an "
            f"fp32 post mix; got post.dtype={post.dtype}, "
            f"post.shape={tuple(post.shape)}. This is an upstream producer "
            "bug — the eager sigmoid tail must stay fp32. " + _shape_ctx(residual)
        )
    if not post.is_contiguous():
        raise RuntimeError(
            "HY4_IHC_EPI_POST_MIX_CONTIG: hy4 ihc_post_merge requires a "
            f"contiguous post mix; got post.shape={tuple(post.shape)}, "
            f"stride={tuple(post.stride())}. The kernel reads raw flat "
            "offsets and would silently mis-read a strided mix. " + _shape_ctx(residual)
        )
    if tuple(sublayer_out.shape) != lead + (hidden,):
        raise RuntimeError(
            "HY4_IHC_EPI_POST_LEAD: hy4 ihc_post_merge shape mismatch: "
            f"residual lead {lead} + hidden {hidden} expects sublayer_out "
            f"{lead + (hidden,)}, got {tuple(sublayer_out.shape)}. "
            + _shape_ctx(residual)
        )
    if tuple(post.shape) != lead + (n,):
        raise RuntimeError(
            "HY4_IHC_EPI_POST_MIX_SHAPE: hy4 ihc_post_merge shape mismatch: "
            f"residual lead {lead} + hc_mult {n} expects post "
            f"{lead + (n,)}, got {tuple(post.shape)}. " + _shape_ctx(residual)
        )
    if sublayer_out.device != residual.device or post.device != residual.device:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_DEVICE: hy4 ihc_post_merge operands live on "
            f"different devices: residual={residual.device}, "
            f"sublayer_out={sublayer_out.device}, post={post.device}. "
            + _shape_ctx(residual)
        )
    # Contiguity is gated, so these are metadata-only views (no copy).
    tokens = residual.numel() // (n * hidden)
    res_flat = residual.view(tokens, n, hidden)
    out_flat = sublayer_out.view(tokens, hidden)
    post_flat = post.view(tokens, n)
    try:
        with torch.inference_mode():
            # y is the residual itself: the in-place stage-1 lifecycle
            # contract (nothing reads residual after combine — see
            # block.py), zero allocations under CUDA graphs.
            _launch_ihc_post(
                out_flat,
                res_flat,
                post_flat,
                res_flat,
                tokens=tokens,
                hidden=hidden,
                hc_mult=n,
                block=_POST_BLOCK_D,
                enable_fp_fusion=False,
            )
    except Exception as e:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_LAUNCH: hy4 ihc_post_merge Triton kernel "
            "failed: "
            + _shape_ctx(
                residual,
                extra=(
                    f"sublayer_out.shape={tuple(sublayer_out.shape)}, "
                    f"post.shape={tuple(post.shape)}, tokens={tokens}, "
                    f"hidden={hidden}, hc_mult={n} "
                    f"cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return residual


def _can_use_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> bool:
    """Availability gate for the attention sigmoid-gate epilogue: bf16
    CUDA non-HIP, no-grad, non-empty, both contiguous, exact ranks
    attn [B, H, S, v] (the matmul output) and gate [B, S, H, v] (the
    F.linear view) with matching B/S/H/v. Any miss keeps the eager
    three-line tail (sigmoid, mul, transpose-copy) verbatim."""
    if not (attn.is_cuda and gate.is_cuda):
        return False
    if torch.version.hip is not None:
        return False
    if torch.is_grad_enabled():
        return False
    if attn.dim() != 4 or gate.dim() != 4:
        return False
    if attn.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        return False
    if attn.numel() == 0 or gate.numel() == 0:
        return False
    if not attn.is_contiguous() or not gate.is_contiguous():
        return False
    b, h, s, v = (int(x) for x in attn.shape)
    if tuple(gate.shape) != (b, s, h, v):
        return False
    return True


def _launch_sigmoid_gate_mul(
    out: torch.Tensor,
    attn: torch.Tensor,
    gate: torch.Tensor,
    *,
    S: int,
    tokens: int,
    heads: int,
    head_dim: int,
    hidden: int,
    block: int,
    round_sigmoid: bool,
    attn_sB: int,
    attn_sH: int,
    attn_sS: int,
):
    """The Triton seam for the sigmoid-gate epilogue (the
    ``_launch_hc_pre`` convention): everything that touches triton lives
    here so the tests can pin the wiring at the mock seam — the
    ROUND_SIGMOID=True constant (bit-contract, silent at family
    tolerance), the grid/BLOCK_H heuristic and the token-major output
    allocation. Fills ``out`` [B, S, H*v]."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_IHC_EPI_GATE_TRITON: triton is unavailable; the fused "
            "sigmoid-gate epilogue kernel requires it. "
            + _shape_ctx(attn, extra=f"S={S}, heads={heads}, head_dim={head_dim}")
        )
    _hy4_sigmoid_gate_mul_kernel[(tokens, triton.cdiv(hidden, block))](
        out,
        attn,
        gate,
        S,
        attn_sB,
        attn_sH,
        attn_sS,
        H=heads,
        HEAD_DIM=head_dim,
        hidden_dim=hidden,
        BLOCK_H=block,
        ROUND_SIGMOID=round_sigmoid,
        num_warps=4,
    )


def sigmoid_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    """Fused attention output gate: ``attn * sigmoid(gate)`` + the
    head-major -> token-major transpose/reshape in ONE Triton launch.

    ``attn``: [B, H, S, v] bf16 contiguous (the eager-tail matmul
    output). ``gate``: [B, S, H, v] bf16 contiguous (the F.linear view).
    Returns [B, S, H*v] bf16 token-major, ready for ``o_proj`` — or
    ``None`` on gate miss, the caller then runs the eager three-line
    tail verbatim.

    Rounding pin (bit-exactness vs the eager oracle
    ``attn * torch.sigmoid(gate)``): the kernel rounds the fp32 sigmoid
    to bf16 BEFORE the fp32-opmath multiply (the double rounding of the
    unfused pair — SGLang's optional ``round_sigmoid`` flag hard-set
    True here). The only possible drift source left is a last-ulp
    ``tl.sigmoid`` vs ``torch.sigmoid`` libdevice difference on a given
    pool (the kernel has no reductions); the wrapper pins the flag at
    the seam and the tests document the relaxation path.
    """
    if not _can_use_gate_mul(attn, gate):
        return None
    b, heads, s, head_dim = (int(x) for x in attn.shape)
    hidden = heads * head_dim
    tokens = b * s
    out = torch.empty((b, s, hidden), dtype=attn.dtype, device=attn.device)
    try:
        with torch.inference_mode():
            _launch_sigmoid_gate_mul(
                out,
                attn,
                gate,
                S=s,
                tokens=tokens,
                heads=heads,
                head_dim=head_dim,
                hidden=hidden,
                # SGLang heuristic: the wide block only pays off from
                # ~1k tokens on (prefill), decode keeps the 1024 tile.
                block=1024 if tokens < 1024 else 2048,
                round_sigmoid=True,
                attn_sB=attn.stride(0),
                attn_sH=attn.stride(1),
                attn_sS=attn.stride(2),
            )
    except Exception as e:
        raise RuntimeError(
            "HY4_IHC_EPI_GATE_LAUNCH: hy4 sigmoid_gate_mul Triton kernel "
            "failed: "
            + _shape_ctx(
                attn,
                extra=(
                    f"gate.shape={tuple(gate.shape)}, S={s}, heads={heads}, "
                    f"head_dim={head_dim}, hidden={hidden} "
                    f"cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return out


def sigmoid_gate_mul_flash(
    attn_htv: torch.Tensor, gate: torch.Tensor, B: int, S: int
) -> torch.Tensor | None:
    """The flash-MLA arm's epilogue form: ``attn_htv`` is the flat-bmm
    output [H, T=B*S, v] bf16 CONTIGUOUS (head-major over flattened
    tokens), ``gate`` [B, S, H, v] token-major as in sigmoid_gate_mul.
    Same math and rounding pin; returns [B, S, H*v] or None on gate
    miss (the flash arm keeps its eager three-line tail).

    Stride mapping: [H, T, v] at (h, b*S+s, d) = h*(T*v) + b*(S*v) +
    s*v + d — the kernel's (sB, sH, sS) triple = (S*v, T*v, v)."""
    if not (attn_htv.is_cuda and gate.is_cuda):
        return None
    if torch.version.hip is not None or torch.is_grad_enabled():
        return None
    if attn_htv.dim() != 3:
        return None
    if attn_htv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        return None
    if not attn_htv.is_contiguous() or not gate.is_contiguous():
        return None
    H, T, v = (int(x) for x in attn_htv.shape)
    if T != B * S:
        return None
    # gate: [B, S, H, v] (the F.linear view) or the flat [B, S, H*v] the
    # flash arm passes — identical contiguous memory, the kernel reads it
    # token-major flat.
    if gate.dim() not in (3, 4) or gate.shape[0] != B or gate.shape[1] != S:
        return None
    if gate.dim() == 4 and tuple(gate.shape[2:]) != (H, v):
        return None
    if gate.dim() == 3 and gate.shape[2] != H * v:
        return None
    hidden = H * v
    out = torch.empty((B, S, hidden), dtype=attn_htv.dtype, device=attn_htv.device)
    try:
        with torch.inference_mode():
            _launch_sigmoid_gate_mul(
                out,
                attn_htv,
                gate,
                S=S,
                tokens=T,
                heads=H,
                head_dim=v,
                hidden=hidden,
                block=1024 if T < 1024 else 2048,
                round_sigmoid=True,
                attn_sB=S * v,
                attn_sH=T * v,
                attn_sS=v,
            )
    except Exception as e:
        raise RuntimeError(
            "HY4_IHC_EPI_GATE_LAUNCH: hy4 sigmoid_gate_mul_flash Triton "
            "kernel failed: "
            + _shape_ctx(
                attn_htv,
                extra=(
                    f"gate.shape={tuple(gate.shape)}, B={B}, S={S}, H={H}, "
                    f"v={v} cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return out


def sigmoid_gate_mul_flash_fp8_ue8m0(
    attn_htv: torch.Tensor,
    gate: torch.Tensor,
    B: int,
    S: int,
    *,
    allow_large_t: bool = False,
):
    """Fused flash-MLA gate epilogue + DeepGEMM group-128 UE8M0 FP8 quant.
    Returns ``(attn_fp8 [T, H*v], scales_ue8m0 [T, H//2])`` or ``None`` on gate miss."""
    if not _HAS_TRITON or not (attn_htv.is_cuda and gate.is_cuda):
        return None
    if torch.version.hip is not None or torch.is_grad_enabled():
        return None
    if (
        attn_htv.dim() != 3
        or attn_htv.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not attn_htv.is_contiguous()
        or not gate.is_contiguous()
    ):
        return None
    H, T, v = (int(x) for x in attn_htv.shape)
    if (
        T != B * S
        or T == 0
        or (T > 64 and not allow_large_t)
        or v != 256
        or (H % 2) != 0
    ):
        return None
    if gate.numel() != T * H * v:
        return None
    aligned_m = ((T + 3) // 4) * 4
    num_k4 = H // 2
    out_q = torch.empty((T, H * v), dtype=torch.float8_e4m3fn, device=attn_htv.device)
    out_s_raw = torch.empty(
        (num_k4, aligned_m), dtype=torch.int32, device=attn_htv.device
    )
    if T > 256:
        bt = 16
        _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel[(triton.cdiv(T, bt), num_k4)](
            attn_htv,
            gate.reshape(T, H * v),
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            BT=bt,
            num_warps=4,
        )
    elif T >= 32:
        bt = 4 if T >= 65 else 2
        _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel[(triton.cdiv(T, bt), num_k4)](
            attn_htv,
            gate.reshape(T, H * v),
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            BT=bt,
            num_warps=4,
        )
    else:
        _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel[(T, num_k4)](
            attn_htv,
            gate.reshape(T, H * v),
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            num_warps=4,
        )
    return out_q, out_s_raw.transpose(0, 1)[:T, :]
