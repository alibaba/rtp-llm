"""Hy4-flash iHC epilogue Triton kernels."""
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
    def _hy4_ihc_post_kernel(out_ptr, res_ptr, post_ptr, y_ptr, hidden_size: tl.constexpr, HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr, BLOCK_D: tl.constexpr,):
        'y[t, m, d] = post[t, m] * x[t, d] + residual[t, m, d]: fp32'
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        m_idx = tl.arange(0, HC_POW2)
        m_mask = m_idx < HC_MULT
        post = tl.load(post_ptr + pid_t * HC_MULT + m_idx, mask=m_mask, other=0.0)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < hidden_size
        out_block = tl.load(out_ptr + pid_t * hidden_size + d_offs, mask=d_mask, other=0.0)
        out_block = out_block.to(tl.float32)
        res_row = res_ptr + pid_t * HC_MULT * hidden_size
        y_row = y_ptr + pid_t * HC_MULT * hidden_size
        for m in tl.static_range(HC_MULT):
            res_block = tl.load(res_row + m * hidden_size + d_offs, mask=d_mask, other=0.0)
            post_m = tl.sum(tl.where(m_idx == m, post, 0.0), axis=0)
            y_block = post_m * out_block + res_block.to(tl.float32)
            tl.store(y_row + m * hidden_size + d_offs, y_block.to(y_ptr.dtype.element_ty), mask=d_mask,)
    @triton.jit(do_not_specialize=["S"])
    def _hy4_sigmoid_gate_mul_kernel(out_ptr, attn_ptr, gate_ptr, S, attn_sB, attn_sH, attn_sS, H: tl.constexpr,
        HEAD_DIM: tl.constexpr, hidden_dim: tl.constexpr, BLOCK_H: tl.constexpr, ROUND_SIGMOID: tl.constexpr,):
        'out[b, s, h*HEAD_DIM + d] = attn[b, h, s, d] *'
        pid_row = tl.program_id(0).to(tl.int64)
        pid_block = tl.program_id(1)
        offsets = pid_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offsets < hidden_dim
        head = (offsets // HEAD_DIM).to(tl.int64)
        d = offsets.to(tl.int64) - head * HEAD_DIM
        b = pid_row // S
        s = pid_row - b * S
        attn_off = b * attn_sB + head * attn_sH + s * attn_sS + d
        attn = tl.load(attn_ptr + attn_off, mask=mask, other=0.0).to(tl.float32)
        gate_off = pid_row * hidden_dim + head * HEAD_DIM + d
        g = tl.load(gate_ptr + gate_off, mask=mask, other=0.0)
        sig = tl.sigmoid(g.to(tl.float32))
        if ROUND_SIGMOID:
            sig = sig.to(gate_ptr.dtype.element_ty).to(tl.float32)
        result = attn * sig
        tl.store(out_ptr + pid_row * hidden_dim + offsets, result.to(out_ptr.dtype.element_ty), mask=mask,)
    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel(attn_ptr, gate_ptr, out_q_ptr, out_s_ptr, T, aligned_m,
        H: tl.constexpr, V: tl.constexpr,):
        'Fused flash-MLA sigmoid gate epilogue + group-128 UE8M0 FP8 quant'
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
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel(attn_ptr, gate_ptr, out_q_ptr, out_s_ptr, T, aligned_m,
        H: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,):
        'Vectorized 3D [BT, 4, 128] token-tiled fused flash-MLA gate + UE8M0'
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        sub = tl.arange(0, 4)
        offs = tl.arange(0, 128)
        h = g4 * 2 + (sub // 2)
        v_off = (sub % 2) * 128
        a_off = ((h[None, :, None] * T + t[:, None, None]) * V + v_off[None, :, None] + offs[None, None, :])
        g_off = (t[:, None, None] * (H * V) + (g4 * 4 + sub[None, :, None]) * 128 + offs[None, None, :])
        a = tl.load(attn_ptr + a_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
        gv = tl.load(gate_ptr + g_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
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
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel(attn_ptr, gate_ptr, out_q_ptr, out_s_ptr, T, aligned_m,
        H: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,):
        'Split-head prefill (T > 256) fused flash-MLA gate + UE8M0 FP8 quant:'
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        offs = tl.arange(0, 128)
        s2 = tl.arange(0, 2)
        h0 = g4 * 2
        a0_off = ((h0 * T + t[:, None, None]) * V + s2[None, :, None] * 128 + offs[None, None, :])
        g0_off = (t[:, None, None] * (H * V) + (g4 * 4 + s2[None, :, None]) * 128 + offs[None, None, :])
        a0 = tl.load(attn_ptr + a0_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
        gv0 = tl.load(gate_ptr + g0_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
        val0 = (a0 * tl.sigmoid(gv0).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        am0 = tl.maximum(tl.max(tl.abs(val0), axis=2), 1e-4)
        b0 = (am0 / 448.0).to(tl.int32, bitcast=True)
        e0 = ((b0 >> 23) & 0xFF) + tl.where((b0 & 0x7FFFFF) != 0, 1, 0)
        sf0 = (e0 << 23).to(tl.float32, bitcast=True)
        tl.store(out_q_ptr + g0_off, tl.clamp(val0 / sf0[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],)
        h1 = g4 * 2 + 1
        a1_off = ((h1 * T + t[:, None, None]) * V + s2[None, :, None] * 128 + offs[None, None, :])
        g1_off = (t[:, None, None] * (H * V) + (g4 * 4 + 2 + s2[None, :, None]) * 128 + offs[None, None, :])
        a1 = tl.load(attn_ptr + a1_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
        gv1 = tl.load(gate_ptr + g1_off, mask=tmask[:, None, None], other=0.0).to(tl.float32)
        val1 = (a1 * tl.sigmoid(gv1).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        am1 = tl.maximum(tl.max(tl.abs(val1), axis=2), 1e-4)
        b1 = (am1 / 448.0).to(tl.int32, bitcast=True)
        e1 = ((b1 >> 23) & 0xFF) + tl.where((b1 & 0x7FFFFF) != 0, 1, 0)
        sf1 = (e1 << 23).to(tl.float32, bitcast=True)
        tl.store(out_q_ptr + g1_off, tl.clamp(val1 / sf1[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],)
        p0 = tl.sum((e0 & 0xFF) << (s2[None, :] * 8), axis=1)
        p1 = tl.sum((e1 & 0xFF) << ((s2[None, :] + 2) * 8), axis=1)
        tl.store(out_s_ptr + g4 * aligned_m + t, p0 | p1, mask=tmask)
_POST_BLOCK_D = 1024
def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, " f"dtype={t.dtype}, device={t.device}")
    return f"{base}, {extra}" if extra else base
def _launch_ihc_post(out2d: torch.Tensor, res3d: torch.Tensor, post2d: torch.Tensor, y3d: torch.Tensor, *,
    tokens: int, hidden: int, hc_mult: int, block: int, enable_fp_fusion: bool,):
    'The Triton seam for the post-merge kernel (the ``_launch_hc_pre``'
    if not _HAS_TRITON:
        raise RuntimeError("HY4_IHC_EPI_POST_TRITON: triton is unavailable; the fused iHC "
            "post-merge kernel requires it. " + _shape_ctx(res3d, extra=f"tokens={tokens}, hidden={hidden}"))
    _hy4_ihc_post_kernel[(tokens, triton.cdiv(hidden, block))](out2d, res3d, post2d, y3d, hidden_size=hidden,
        HC_MULT=hc_mult, HC_POW2=triton.next_power_of_2(hc_mult), BLOCK_D=block, num_warps=4,
        enable_fp_fusion=enable_fp_fusion,)
def ihc_post_merge(post: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor, hc_mult: int = 4,
    ) -> torch.Tensor | None:
    'Fused iHC combine merge ``post * sublayer_out + residual`` in ONE'
    if not _can_use_ihc(residual, hc_mult):
        return None
    lead = tuple(residual.shape[:-2])
    hidden = int(residual.shape[-1])
    n = int(residual.shape[-2])
    if sublayer_out.dtype != torch.bfloat16:
        raise RuntimeError("HY4_IHC_EPI_POST_DTYPE: hy4 ihc_post_merge requires a bfloat16 "
            f"sublayer output; got sublayer_out.dtype={sublayer_out.dtype}, "
            f"sublayer_out.shape={tuple(sublayer_out.shape)}. This is an "
            "upstream dtype bug — fix the producer (attention/MLP/dense all "
            "end in hy4_rmsnorm, which preserves the bf16 input dtype) "
            "rather than treating it as a kernel availability miss. " + _shape_ctx(residual))
    if not sublayer_out.is_contiguous():
        raise RuntimeError("HY4_IHC_EPI_POST_CONTIG: hy4 ihc_post_merge requires a "
            "contiguous sublayer output; got " f"sublayer_out.shape={tuple(sublayer_out.shape)}, "
            f"stride={tuple(sublayer_out.stride())}. Fix the producer "
            "layout instead of hiding a copy here. " + _shape_ctx(residual))
    if post.dtype != torch.float32:
        raise RuntimeError("HY4_IHC_EPI_POST_MIX_DTYPE: hy4 ihc_post_merge requires an "
            f"fp32 post mix; got post.dtype={post.dtype}, "
            f"post.shape={tuple(post.shape)}. This is an upstream producer "
            "bug — the eager sigmoid tail must stay fp32. " + _shape_ctx(residual))
    if not post.is_contiguous():
        raise RuntimeError("HY4_IHC_EPI_POST_MIX_CONTIG: hy4 ihc_post_merge requires a "
            f"contiguous post mix; got post.shape={tuple(post.shape)}, "
            f"stride={tuple(post.stride())}. The kernel reads raw flat "
            "offsets and would silently mis-read a strided mix. " + _shape_ctx(residual))
    if tuple(sublayer_out.shape) != lead + (hidden,):
        raise RuntimeError("HY4_IHC_EPI_POST_LEAD: hy4 ihc_post_merge shape mismatch: "
            f"residual lead {lead} + hidden {hidden} expects sublayer_out "
            f"{lead + (hidden,)}, got {tuple(sublayer_out.shape)}. " + _shape_ctx(residual))
    if tuple(post.shape) != lead + (n,):
        raise RuntimeError("HY4_IHC_EPI_POST_MIX_SHAPE: hy4 ihc_post_merge shape mismatch: "
            f"residual lead {lead} + hc_mult {n} expects post "
            f"{lead + (n,)}, got {tuple(post.shape)}. " + _shape_ctx(residual))
    if sublayer_out.device != residual.device or post.device != residual.device:
        raise RuntimeError("HY4_IHC_EPI_POST_DEVICE: hy4 ihc_post_merge operands live on "
            f"different devices: residual={residual.device}, "
            f"sublayer_out={sublayer_out.device}, post={post.device}. " + _shape_ctx(residual))
    tokens = residual.numel() // (n * hidden)
    res_flat = residual.view(tokens, n, hidden)
    out_flat = sublayer_out.view(tokens, hidden)
    post_flat = post.view(tokens, n)
    try:
        with torch.inference_mode():
            _launch_ihc_post(out_flat, res_flat, post_flat, res_flat, tokens=tokens, hidden=hidden, hc_mult=n,
                block=_POST_BLOCK_D, enable_fp_fusion=False,)
    except Exception as e:
        raise RuntimeError("HY4_IHC_EPI_POST_LAUNCH: hy4 ihc_post_merge Triton kernel " "failed: " + _shape_ctx(
            residual, extra=(f"sublayer_out.shape={tuple(sublayer_out.shape)}, "
            f"post.shape={tuple(post.shape)}, tokens={tokens}, " f"hidden={hidden}, hc_mult={n} "
            f"cause={type(e).__name__}: {e}"),)) from e
    return residual
def _can_use_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> bool:
    'Availability gate for the attention sigmoid-gate epilogue: bf16'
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
def _launch_sigmoid_gate_mul(out: torch.Tensor, attn: torch.Tensor, gate: torch.Tensor, *, S: int, tokens: int,
    heads: int, head_dim: int, hidden: int, block: int, round_sigmoid: bool, attn_sB: int, attn_sH: int, attn_sS: int,
    ):
    'The Triton seam for the sigmoid-gate epilogue (the'
    if not _HAS_TRITON:
        raise RuntimeError("HY4_IHC_EPI_GATE_TRITON: triton is unavailable; the fused "
            "sigmoid-gate epilogue kernel requires it. "
            + _shape_ctx(attn, extra=f"S={S}, heads={heads}, head_dim={head_dim}"))
    _hy4_sigmoid_gate_mul_kernel[(tokens, triton.cdiv(hidden, block))](out, attn, gate, S, attn_sB, attn_sH, attn_sS,
        H=heads, HEAD_DIM=head_dim, hidden_dim=hidden, BLOCK_H=block, ROUND_SIGMOID=round_sigmoid, num_warps=4,)
def sigmoid_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    'Fused attention output gate: ``attn * sigmoid(gate)`` + the'
    if not _can_use_gate_mul(attn, gate):
        return None
    b, heads, s, head_dim = (int(x) for x in attn.shape)
    hidden = heads * head_dim
    tokens = b * s
    out = torch.empty((b, s, hidden), dtype=attn.dtype, device=attn.device)
    try:
        with torch.inference_mode():
            _launch_sigmoid_gate_mul(out, attn, gate, S=s, tokens=tokens, heads=heads, head_dim=head_dim,
                hidden=hidden, block=1024 if tokens < 1024 else 2048, round_sigmoid=True, attn_sB=attn.stride(0),
                attn_sH=attn.stride(1), attn_sS=attn.stride(2),)
    except Exception as e:
        raise RuntimeError("HY4_IHC_EPI_GATE_LAUNCH: hy4 sigmoid_gate_mul Triton kernel " "failed: " + _shape_ctx(
            attn, extra=(f"gate.shape={tuple(gate.shape)}, S={s}, heads={heads}, "
            f"head_dim={head_dim}, hidden={hidden} " f"cause={type(e).__name__}: {e}"),)) from e
    return out
def sigmoid_gate_mul_flash(attn_htv: torch.Tensor, gate: torch.Tensor, B: int, S: int) -> torch.Tensor | None:
    "The flash-MLA arm's epilogue form: ``attn_htv`` is the flat-bmm"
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
            _launch_sigmoid_gate_mul(out, attn_htv, gate, S=S, tokens=T, heads=H, head_dim=v, hidden=hidden,
                block=1024 if T < 1024 else 2048, round_sigmoid=True, attn_sB=S * v, attn_sH=T * v, attn_sS=v,)
    except Exception as e:
        raise RuntimeError("HY4_IHC_EPI_GATE_LAUNCH: hy4 sigmoid_gate_mul_flash Triton " "kernel failed: "
            + _shape_ctx(attn_htv, extra=(f"gate.shape={tuple(gate.shape)}, B={B}, S={S}, H={H}, "
            f"v={v} cause={type(e).__name__}: {e}"),)) from e
    return out
def sigmoid_gate_mul_flash_fp8_ue8m0(attn_htv: torch.Tensor, gate: torch.Tensor, B: int, S: int, *,
    allow_large_t: bool = False,):
    'Fused flash-MLA gate epilogue + DeepGEMM group-128 UE8M0 FP8 quant.'
    if not _HAS_TRITON or not (attn_htv.is_cuda and gate.is_cuda):
        return None
    if torch.version.hip is not None or torch.is_grad_enabled():
        return None
    if (attn_htv.dim() != 3 or attn_htv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16
        or not attn_htv.is_contiguous() or not gate.is_contiguous()):
        return None
    H, T, v = (int(x) for x in attn_htv.shape)
    if (T != B * S or T == 0 or (T > 64 and not allow_large_t) or v != 256 or (H % 2) != 0):
        return None
    if gate.numel() != T * H * v:
        return None
    aligned_m = ((T + 3) // 4) * 4
    num_k4 = H // 2
    out_q = torch.empty((T, H * v), dtype=torch.float8_e4m3fn, device=attn_htv.device)
    out_s_raw = torch.empty((num_k4, aligned_m), dtype=torch.int32, device=attn_htv.device)
    if T > 256:
        bt = 16
        _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel[(triton.cdiv(T, bt), num_k4)](attn_htv,
            gate.reshape(T, H * v), out_q, out_s_raw, T, aligned_m, H=H, V=256, BT=bt, num_warps=4,)
    elif T >= 32:
        bt = 4 if T >= 65 else 2
        _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel[(triton.cdiv(T, bt), num_k4)](attn_htv, gate.reshape(T, H * v),
            out_q, out_s_raw, T, aligned_m, H=H, V=256, BT=bt, num_warps=4,)
    else:
        _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel[(T, num_k4)](attn_htv, gate.reshape(T, H * v), out_q, out_s_raw, T,
            aligned_m, H=H, V=256, num_warps=4,)
    return out_q, out_s_raw.transpose(0, 1)[:T, :]
