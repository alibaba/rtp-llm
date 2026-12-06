"""ERNIE-5.5 fused VHA postmix + inverse RoPE + sigmoid gate kernels.

Provides SM89+ CUDA C++ fast paths (``librtp_compute_ops.rtp_llm_ops``) with
CUDA-graph-safe generic Triton fallbacks across SM80/SM86/SM90/SM100/SM120:
  * ``build_vha_matrix`` / ``is_vha_identity``: module-init helpers for the
    ``I_64 + V @ U^T`` rank-16 head postmix matrix.
  * ``ernie_vha_inv_rope`` / ``ernie_vha_inv_rope_fp8_quant``: single-kernel
    fusion of optional tail-64 adjacent-pair inverse RoPE and ``[64, 64]`` VHA
    head mixing (plus ``1x128`` FP8 quantization into ``[T, G, Dg]`` or SM120
    ``[G, M_buf, Dg]``).
  * ``ernie_sigmoid_gate_mul`` / ``ernie_sigmoid_gate_mul_fp8_quant``:
    single-kernel ``z * sigmoid(gate.float()).to(bf16)`` + ``1x128`` FP8
    quantization supporting strided ``gate_raw`` and SM120 ``z_is_gmr=True``
    ``[G, M_buf, R]`` zero-copy reads.
  * ``ernie_vha_sigmoid_gate_mul_fp8_quant``: fused VHA head mix + sigmoid gate
    + ``1x128`` FP8 quantization.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_contiguous_fp8_scale,
    allocate_masked_fp8_scale,
)

try:
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_sigmoid_gate_mul_bf16 as _CPP_SIGMOID_GATE_MUL_BF16,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_sigmoid_gate_mul_fp8_quant as _CPP_SIGMOID_GATE_MUL_FP8_QUANT,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_vha_inv_rope_bf16 as _CPP_VHA_INV_ROPE_BF16,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_vha_inv_rope_fp8_quant as _CPP_VHA_INV_ROPE_FP8_QUANT,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_vha_sigmoid_gate_mul_fp8_quant as _CPP_VHA_SIGMOID_GATE_MUL_FP8_QUANT,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_VHA_INV_ROPE_FP8_QUANT = None
    _CPP_VHA_INV_ROPE_BF16 = None
    _CPP_VHA_SIGMOID_GATE_MUL_FP8_QUANT = None
    _CPP_SIGMOID_GATE_MUL_FP8_QUANT = None
    _CPP_SIGMOID_GATE_MUL_BF16 = None

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def build_vha_matrix(
    u: torch.Tensor,
    v: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Precompute ``I_H + V @ U^T`` (``[64, 64]``) once at module init.

    Matches :class:`ErnieVhaPostmix` rounding when ``dtype=torch.bfloat16``:
    casts ``u`` and ``v`` to ``dtype`` before ``addmm`` onto ``I_H``.
    """
    if u.ndim != 2 or v.ndim != 2 or u.shape != v.shape:
        raise ValueError(
            f"u and v must be matching 2D [H, R] tensors, got {tuple(u.shape)} vs {tuple(v.shape)}"
        )
    num_heads = int(v.shape[0])
    v_cast = v.to(dtype)
    u_cast = u.to(dtype)
    eye = torch.eye(num_heads, device=v.device, dtype=dtype)
    return torch.addmm(eye, v_cast, u_cast.t()).contiguous()


def is_vha_identity(v: torch.Tensor) -> bool:
    """Init-time check for ``V == 0`` (call once at init, not inside graph capture)."""
    return bool((v == 0).all().item())


def _normalize_freqs(
    freqs_row: Optional[torch.Tensor],
    num_tokens: int,
    rope_dim: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], int, int, int]:
    if freqs_row is None:
        return None, 1, 0, 0
    if freqs_row.dtype != torch.complex64:
        raise ValueError(f"freqs_row must be complex64, got {freqs_row.dtype}")
    if not freqs_row.is_cuda or freqs_row.device != device:
        raise ValueError("freqs_row must reside on the same CUDA device as o")
    freqs_2d = freqs_row.reshape(-1, freqs_row.shape[-1])
    if freqs_2d.shape[-1] * 2 != rope_dim:
        raise ValueError(
            f"freqs_row last dim {freqs_2d.shape[-1]} does not match rope_dim // 2 = {rope_dim // 2}"
        )
    freq_rows = int(freqs_2d.shape[0])
    if num_tokens > 0:
        if freq_rows <= 0 or num_tokens % freq_rows != 0:
            raise ValueError(
                f"num_tokens={num_tokens} must be divisible by freqs_row rows={freq_rows}"
            )
        q_len_per_freq = num_tokens // freq_rows
    else:
        q_len_per_freq = 1
    freqs_ri = torch.view_as_real(freqs_2d)
    return freqs_ri, q_len_per_freq, freqs_ri.stride(0), freqs_ri.stride(1)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_len_per_freq",
        "o_stride_t",
        "out_stride_t",
        "freqs_stride_t",
    ]
)
def _ernie_attn_vha_inv_rope_kernel(
    o_ptr,
    mix_ptr,
    freqs_ri_ptr,
    out_ptr,
    num_tokens,
    q_len_per_freq,
    o_stride_t,
    o_stride_h,
    out_stride_t,
    out_stride_h,
    freqs_stride_t,
    freqs_stride_k,
    NOPE_DIM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_chunk = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    col_base = pid_chunk * 128
    h_offs = tl.arange(0, 64)
    d_local = tl.arange(0, 128)
    d_global = col_base + d_local

    o_token_base = o_ptr + pid_t * o_stride_t
    x = tl.load(o_token_base + h_offs[:, None] * o_stride_h + d_global[None, :])

    if IS_IDENTITY:
        y_f32 = x.to(tl.float32)
    else:
        mix = tl.load(mix_ptr + h_offs[:, None] * 64 + h_offs[None, :]).to(tl.bfloat16)
        y_f32 = tl.dot(mix, x, out_dtype=tl.float32)

    if HAS_ROPE:
        if col_base + 128 > NOPE_DIM:
            p_offs = tl.arange(0, 64)
            col_even = col_base + p_offs * 2
            is_rope_pair = col_even >= NOPE_DIM
            pair_idx = tl.maximum((col_even - NOPE_DIM) >> 1, 0)
            freq_t = pid_t // q_len_per_freq
            freq_base = (
                freqs_ri_ptr + freq_t * freqs_stride_t + pair_idx * freqs_stride_k
            )
            cos_v = tl.load(freq_base, mask=is_rope_pair, other=1.0)
            sin_v = tl.load(freq_base + 1, mask=is_rope_pair, other=0.0)

            even, odd = tl.split(tl.reshape(y_f32, (64, 64, 2)))
            new_even = tl.where(
                is_rope_pair[None, :],
                even * cos_v[None, :] + odd * sin_v[None, :],
                even,
            )
            new_odd = tl.where(
                is_rope_pair[None, :],
                odd * cos_v[None, :] - even * sin_v[None, :],
                odd,
            )
            y_f32 = tl.interleave(new_even, new_odd)

    y = y_f32.to(tl.bfloat16)

    out_token_base = out_ptr + pid_t * out_stride_t
    tl.store(
        out_token_base + h_offs[:, None] * out_stride_h + d_global[None, :],
        y,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "scale_stride_k",
        "q_len_per_freq",
        "o_stride_t",
        "fp8_stride_g",
        "fp8_stride_t",
        "freqs_stride_t",
        "rope_max_len",
    ]
)
def _ernie_attn_vha_inv_rope_fp8_quant_kernel(
    o_ptr,
    mix_ptr,
    freqs_ri_ptr,
    pos_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    q_len_per_freq,
    rope_max_len,
    o_stride_t,
    o_stride_h,
    freqs_stride_t,
    freqs_stride_k,
    fp8_stride_g,
    fp8_stride_t,
    scale_stride_k,
    EPS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PACKS_PER_H: tl.constexpr,
    SF_PER_H: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    USE_POS_TABLE: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    if pid_t >= num_tokens:
        if SCALE_UE8M0:
            pack_offs = pid_h * PACKS_PER_H + tl.arange(0, PACKS_PER_H).to(tl.int64)
            tl.store(
                scale_ptr + pid_t + pack_offs * scale_stride_k,
                tl.zeros((PACKS_PER_H,), dtype=tl.int32),
            )
        else:
            sf_offs = pid_h * SF_PER_H + tl.arange(0, SF_PER_H).to(tl.int64)
            tl.store(
                scale_ptr + pid_t + sf_offs * scale_stride_k,
                tl.zeros((SF_PER_H,), dtype=tl.float32),
            )
        return

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_in = tl.arange(0, 64).to(tl.int64)
    d_local = tl.arange(0, 128)
    g_offs = h_out // HEADS_PER_GROUP
    h_in_g = h_out % HEADS_PER_GROUP

    if not IS_IDENTITY:
        mix = tl.load(mix_ptr + h_out[:, None] * 64 + h_in[None, :]).to(tl.bfloat16)

    o_token_base = o_ptr + pid_t * o_stride_t
    if SCALE_UE8M0:
        packed_scales = tl.zeros((PACKS_PER_H,), dtype=tl.int32)

    for c in tl.static_range(NUM_CHUNKS):
        col_base = c * 128
        d_global = col_base + d_local

        if IS_IDENTITY:
            x = tl.load(o_token_base + h_out[:, None] * o_stride_h + d_global[None, :])
            y_f32 = x.to(tl.float32)
        else:
            x = tl.load(o_token_base + h_in[:, None] * o_stride_h + d_global[None, :])
            y_f32 = tl.dot(mix, x, out_dtype=tl.float32)

        if HAS_ROPE and (col_base + 128 > NOPE_DIM):
            p_offs = tl.arange(0, 64)
            col_even = col_base + p_offs * 2
            is_rope_pair = col_even >= NOPE_DIM
            pair_idx = tl.maximum((col_even - NOPE_DIM) >> 1, 0)
            if USE_POS_TABLE:
                p_tok = tl.load(pos_ptr + pid_t).to(tl.int64)
                freq_t = tl.maximum(0, tl.minimum(p_tok, rope_max_len - 1))
            else:
                freq_t = pid_t // q_len_per_freq
            freq_base = (
                freqs_ri_ptr + freq_t * freqs_stride_t + pair_idx * freqs_stride_k
            )
            cos_v = tl.load(freq_base, mask=is_rope_pair, other=1.0)
            sin_v = tl.load(freq_base + 1, mask=is_rope_pair, other=0.0)

            even, odd = tl.split(tl.reshape(y_f32, (BLOCK_H, 64, 2)))
            new_even = tl.where(
                is_rope_pair[None, :],
                even * cos_v[None, :] + odd * sin_v[None, :],
                even,
            )
            new_odd = tl.where(
                is_rope_pair[None, :],
                odd * cos_v[None, :] - even * sin_v[None, :],
                odd,
            )
            y_f32 = tl.interleave(new_even, new_odd)

        y_bf16 = y_f32.to(tl.bfloat16)
        y_f32 = y_bf16.to(tl.float32)
        absmax = tl.maximum(tl.max(tl.abs(y_f32), axis=1), EPS)
        scale_raw = absmax * (1.0 / FP8_MAX)

        fp8_row_base = (
            fp8_ptr
            + g_offs * fp8_stride_g
            + pid_t * fp8_stride_t
            + h_in_g * HEAD_DIM
            + col_base
        )

        if SCALE_UE8M0:
            scale_raw_bits = scale_raw.to(tl.int32, bitcast=True)
            exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
            exp = tl.minimum(tl.maximum(exp, 1), 254)
            inv_bits = (254 - exp) << 23
            inv_bits = tl.where(exp == 254, 1 << 22, inv_bits)
            inv_scales = inv_bits.to(tl.float32, bitcast=True)
            q = tl.clamp(y_f32 * inv_scales[:, None], -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(fp8_row_base[:, None] + d_local[None, :], q)

            if NUM_CHUNKS == 4:
                packed_scales = packed_scales | (exp << (c * 8))
            elif NUM_CHUNKS == 2:
                exp_pairs = tl.reshape(exp, (PACKS_PER_H, 2))
                shifts = tl.arange(0, 2)[None, :] * 16 + c * 8
                packed_scales = packed_scales | tl.sum(exp_pairs << shifts, axis=1)
            else:
                exp_quads = tl.reshape(exp, (PACKS_PER_H, 4))
                shifts = tl.arange(0, 4)[None, :] * 8
                packed_scales = tl.sum(exp_quads << shifts, axis=1)
        else:
            q = tl.clamp(y_f32 / scale_raw[:, None], -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(fp8_row_base[:, None] + d_local[None, :], q)
            sf_idx = (h_out * NUM_CHUNKS + c).to(tl.int64)
            tl.store(scale_ptr + pid_t + sf_idx * scale_stride_k, scale_raw)

    if SCALE_UE8M0:
        pack_offs = pid_h * PACKS_PER_H + tl.arange(0, PACKS_PER_H).to(tl.int64)
        tl.store(scale_ptr + pid_t + pack_offs * scale_stride_k, packed_scales)


def _prepare_vha_launch(
    o: torch.Tensor,
    u_f32: Optional[torch.Tensor],
    v_f32: Optional[torch.Tensor],
    freqs_row: Optional[torch.Tensor],
    nope_dim: int,
    vha_mix: Optional[torch.Tensor],
    is_identity: bool,
):
    if not o.is_cuda or o.dtype != torch.bfloat16:
        raise ValueError(
            f"o must be CUDA bfloat16, got device={o.device}, dtype={o.dtype}"
        )
    if o.ndim != 3 or o.shape[1] != 64:
        raise ValueError(f"o must have shape [T, 64, D], got {tuple(o.shape)}")
    if o.stride(-1) != 1:
        o = o.contiguous()

    num_tokens, _, head_dim = o.shape
    if head_dim not in (256, 512):
        raise ValueError(f"Supported head_dim values are 256 and 512, got {head_dim}")

    has_rope = freqs_row is not None
    if has_rope:
        if nope_dim < 0 or nope_dim >= head_dim or nope_dim % 2 != 0:
            raise ValueError(f"Invalid nope_dim={nope_dim} for head_dim={head_dim}")
        rope_dim = head_dim - nope_dim
        if (nope_dim // 128) != ((head_dim - 1) // 128):
            raise ValueError(
                f"RoPE tail [{nope_dim}:{head_dim}] must lie within the final 128-channel tile"
            )
    else:
        rope_dim = 0

    if is_identity:
        mix_mat = None
    elif vha_mix is not None:
        if vha_mix.shape != (64, 64) or not vha_mix.is_cuda:
            raise ValueError(
                f"vha_mix must be CUDA [64, 64], got {tuple(vha_mix.shape)}"
            )
        mix_mat = (
            vha_mix
            if (vha_mix.dtype == torch.bfloat16 and vha_mix.is_contiguous())
            else vha_mix.to(torch.bfloat16).contiguous()
        )
    else:
        if u_f32 is None or v_f32 is None:
            raise ValueError(
                "Provide either (u_f32, v_f32), precomputed vha_mix, or is_identity=True"
            )
        if u_f32.shape[0] != 64:
            raise ValueError(f"u_f32 must have 64 heads, got {tuple(u_f32.shape)}")
        mix_mat = build_vha_matrix(u_f32, v_f32, dtype=torch.bfloat16)

    freqs_ri, q_len_per_freq, freqs_stride_t, freqs_stride_k = _normalize_freqs(
        freqs_row, num_tokens, rope_dim, o.device
    )
    return (
        o,
        mix_mat,
        freqs_ri,
        q_len_per_freq,
        freqs_stride_t,
        freqs_stride_k,
        has_rope,
    )


def ernie_vha_inv_rope(
    o: torch.Tensor,
    u_f32: Optional[torch.Tensor] = None,
    v_f32: Optional[torch.Tensor] = None,
    freqs_row: Optional[torch.Tensor] = None,
    nope_dim: int = 448,
    *,
    vha_mix: Optional[torch.Tensor] = None,
    is_identity: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused optional tail-64 inverse RoPE + ``[64, 64]`` VHA head mix in Triton.

    Precompute ``vha_mix = build_vha_matrix(u_f32, v_f32)`` once at module init
    for single-kernel hot-path execution; passing ``(u_f32, v_f32)`` directly
    materializes ``vha_mix`` on device automatically.
    """
    (
        o,
        mix_mat,
        freqs_ri,
        q_len_per_freq,
        freqs_stride_t,
        freqs_stride_k,
        has_rope,
    ) = _prepare_vha_launch(o, u_f32, v_f32, freqs_row, nope_dim, vha_mix, is_identity)

    num_tokens, _, head_dim = o.shape
    if out is not None:
        if (
            out.shape != o.shape
            or out.dtype != torch.bfloat16
            or out.device != o.device
        ):
            raise ValueError("out must match o shape, dtype=bfloat16, and device")
        if out.stride(-1) != 1:
            raise ValueError("out must be contiguous on the last dimension")

    if _CPP_VHA_INV_ROPE_BF16 is not None:
        cpp_res = _CPP_VHA_INV_ROPE_BF16(
            o,
            mix_mat,
            freqs_ri if has_rope else None,
            nope_dim,
            q_len_per_freq,
            is_identity,
            out,
        )
        if cpp_res is not None:
            return cpp_res

    if out is None:
        out = torch.empty_like(o)

    if num_tokens == 0:
        return out

    dummy = o
    grid = (num_tokens, head_dim // 128)
    _ernie_attn_vha_inv_rope_kernel[grid](
        o,
        mix_mat if mix_mat is not None else dummy,
        freqs_ri if freqs_ri is not None else dummy,
        out,
        num_tokens,
        q_len_per_freq,
        o.stride(0),
        o.stride(1),
        out.stride(0),
        out.stride(1),
        freqs_stride_t,
        freqs_stride_k,
        NOPE_DIM=nope_dim,
        HAS_ROPE=has_rope,
        IS_IDENTITY=is_identity,
        num_warps=4,
        num_stages=2,
    )
    return out


def ernie_vha_inv_rope_fp8_quant(
    attn_out: torch.Tensor,
    freqs_ri: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    mix_h: Optional[torch.Tensor] = None,
    nope_dim: int = 448,
    *,
    pos_i32: Optional[torch.Tensor] = None,
    freqs_table_ri: Optional[torch.Tensor] = None,
    freqs_row: Optional[torch.Tensor] = None,
    u_f32: Optional[torch.Tensor] = None,
    v_f32: Optional[torch.Tensor] = None,
    n_groups: Optional[int] = None,
    vha_mix: Optional[torch.Tensor] = None,
    is_identity: Optional[bool] = None,
    eps: float = 1e-4,
    scale_ue8m0: Optional[bool] = None,
    group_major_m_buf: int = 0,
    out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused optional tail-64 inverse RoPE + VHA + ``1x128`` FP8 quantize.

    Supports both:
      * ``ernie_vha_inv_rope_fp8_quant(attn_out, freqs_ri, position_ids, mix_h=None, *, scale_ue8m0=None, group_major_m_buf=0, out_gmk=None)``
      * keyword / ``(o, u_f32, v_f32, freqs_row=...)`` invocation forms.
    """
    # Disambiguate legacy positional (o, u_f32 [64, R], v_f32 [64, R], [freqs_row])
    # from contract positional (attn_out, freqs_ri, position_ids, mix_h=None).
    if (
        freqs_ri is not None
        and position_ids is not None
        and freqs_ri.ndim == 2
        and position_ids.ndim == 2
        and freqs_ri.is_floating_point()
        and position_ids.is_floating_point()
        and freqs_ri.shape == position_ids.shape
        and freqs_ri.shape[0] == 64
    ):
        u_f32 = freqs_ri
        v_f32 = position_ids
        freqs_ri = None
        position_ids = None
        if mix_h is not None and mix_h.is_complex():
            freqs_row = mix_h
            mix_h = None

    if position_ids is not None:
        pos_i32 = position_ids
    if mix_h is not None:
        if mix_h.is_complex():
            freqs_row = mix_h
        else:
            vha_mix = mix_h
    if freqs_ri is not None:
        if freqs_ri.is_complex():
            if pos_i32 is not None:
                freqs_table_ri = torch.view_as_real(
                    freqs_ri.reshape(-1, freqs_ri.shape[-1])
                )
            else:
                freqs_row = freqs_ri
        else:
            freqs_table_ri = freqs_ri

    eff_is_identity = (
        bool(is_identity)
        if is_identity is not None
        else (vha_mix is None and u_f32 is None and v_f32 is None)
    )

    use_pos_table = pos_i32 is not None and freqs_table_ri is not None
    head_dim_in = int(attn_out.shape[-1]) if attn_out.ndim == 3 else 512
    if use_pos_table and freqs_table_ri is not None:
        rope_pairs = int(freqs_table_ri.shape[1])
        if nope_dim >= head_dim_in:
            nope_dim = head_dim_in - rope_pairs * 2

    (
        o,
        mix_mat,
        freqs_ri_norm,
        q_len_per_freq,
        freqs_stride_t,
        freqs_stride_k,
        has_rope_row,
    ) = _prepare_vha_launch(
        attn_out,
        u_f32,
        v_f32,
        None if use_pos_table else freqs_row,
        nope_dim,
        vha_mix,
        eff_is_identity,
    )
    if use_pos_table:
        assert freqs_table_ri is not None and pos_i32 is not None
        if freqs_table_ri.ndim != 3 or freqs_table_ri.shape[-1] != 2:
            raise ValueError(
                f"freqs_table_ri must have shape [max_len, rope_dim//2, 2], got {tuple(freqs_table_ri.shape)}"
            )
        if (
            nope_dim < 0
            or nope_dim >= o.shape[2]
            or (nope_dim // 128) != ((o.shape[2] - 1) // 128)
        ):
            raise ValueError(f"Invalid nope_dim={nope_dim} for head_dim={o.shape[2]}")
        has_rope = True
        freqs_ri_kernel = freqs_table_ri
        freqs_stride_t = int(freqs_table_ri.stride(0))
        freqs_stride_k = int(freqs_table_ri.stride(1))
        rope_max_len = int(freqs_table_ri.shape[0])
        pos_arg = (
            pos_i32.reshape(-1)
            if pos_i32.is_contiguous()
            else pos_i32.contiguous().view(-1)
        )
    else:
        has_rope = has_rope_row
        freqs_ri_kernel = freqs_ri_norm
        rope_max_len = 1
        pos_arg = o

    num_tokens, num_heads, head_dim = o.shape
    if n_groups is None:
        n_groups = 8 if head_dim == 512 else 1
    if n_groups <= 0 or num_heads % n_groups != 0:
        raise ValueError(f"64 heads must be divisible by n_groups={n_groups}")

    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)
    heads_per_group = num_heads // n_groups
    d_per_group = heads_per_group * head_dim
    if d_per_group % 512 != 0:
        raise ValueError(f"Per-group width {d_per_group} must be divisible by 512")
    packed_sf_k = d_per_group // 512
    num_sf_k = d_per_group // 128
    total_scale_packs = n_groups * packed_sf_k
    num_chunks = head_dim // 128
    m_buf = int(group_major_m_buf)

    if m_buf > 0:
        if not use_ue8m0:
            raise ValueError("group_major_m_buf > 0 requires scale_ue8m0=True")
        min_m_buf = max(64, ((num_tokens + 63) // 64) * 64)
        if m_buf < min_m_buf or m_buf % 4 != 0:
            raise ValueError(
                f"group_major_m_buf={m_buf} must be >= {min_m_buf} and divisible by 4 for T={num_tokens}"
            )
        if out_gmk is not None:
            fp8_gmk, scale_gmk = out_gmk
            if (
                fp8_gmk.shape != (n_groups, m_buf, d_per_group)
                or fp8_gmk.dtype != torch.float8_e4m3fn
                or not fp8_gmk.is_contiguous()
            ):
                raise ValueError(
                    f"out_gmk[0] must be contiguous float8_e4m3fn {(n_groups, m_buf, d_per_group)}, "
                    f"got {tuple(fp8_gmk.shape)} {fp8_gmk.dtype}"
                )
            if (
                scale_gmk.shape != (n_groups, m_buf, packed_sf_k)
                or scale_gmk.dtype != torch.int32
                or scale_gmk.stride(1) != 1
                or scale_gmk.stride(2) != m_buf
            ):
                raise ValueError(
                    f"out_gmk[1] must be TMA-aligned int32 {(n_groups, m_buf, packed_sf_k)}, "
                    f"got {tuple(scale_gmk.shape)} stride={scale_gmk.stride()}"
                )
        out_fp8_arg, out_scale_arg = out_gmk if out_gmk is not None else (None, None)
    else:
        out_fp8_arg, out_scale_arg = None, None

    if _CPP_VHA_INV_ROPE_FP8_QUANT is not None:
        cpp_res = _CPP_VHA_INV_ROPE_FP8_QUANT(
            o,
            mix_mat,
            freqs_ri_kernel if has_rope else None,
            pos_arg if (has_rope and use_pos_table) else None,
            nope_dim,
            n_groups,
            q_len_per_freq,
            eps,
            eff_is_identity,
            use_pos_table,
            use_ue8m0,
            m_buf,
            out_fp8_arg,
            out_scale_arg,
        )
        if cpp_res is not None:
            return cpp_res

    dummy = o
    block_h = 16 if num_tokens <= 32 else (32 if num_tokens <= 256 else 64)
    num_h_tiles = num_heads // block_h
    sf_per_h = block_h * num_chunks
    packs_per_h = sf_per_h // 4
    mix_arg = mix_mat if mix_mat is not None else dummy

    if m_buf > 0:
        if out_gmk is None:
            fp8_gmk = torch.empty(
                (n_groups, m_buf, d_per_group),
                dtype=torch.float8_e4m3fn,
                device=o.device,
            )
            scale_gmk = allocate_masked_fp8_scale(
                n_groups, m_buf, d_per_group, device=o.device, scale_ue8m0=True
            )
        else:
            fp8_gmk, scale_gmk = out_gmk
        if num_tokens > 0:
            _ernie_attn_vha_inv_rope_fp8_quant_kernel[(m_buf, num_h_tiles)](
                o,
                mix_arg,
                freqs_ri_kernel if freqs_ri_kernel is not None else dummy,
                pos_arg,
                fp8_gmk,
                scale_gmk,
                num_tokens,
                q_len_per_freq,
                rope_max_len,
                o.stride(0),
                o.stride(1),
                freqs_stride_t,
                freqs_stride_k,
                fp8_gmk.stride(0),
                fp8_gmk.stride(1),
                m_buf,
                EPS=eps,
                FP8_MAX=FP8_E4M3_MAX,
                HEAD_DIM=head_dim,
                NOPE_DIM=nope_dim,
                NUM_CHUNKS=num_chunks,
                HEADS_PER_GROUP=heads_per_group,
                BLOCK_H=block_h,
                PACKS_PER_H=packs_per_h,
                SF_PER_H=sf_per_h,
                HAS_ROPE=has_rope,
                USE_POS_TABLE=use_pos_table,
                IS_IDENTITY=eff_is_identity,
                SCALE_UE8M0=True,
                num_warps=4,
                num_stages=2,
            )
        return fp8_gmk, scale_gmk

    tma_t = ((num_tokens + 3) // 4) * 4
    fp8_work = torch.empty(
        (n_groups, num_tokens, d_per_group),
        dtype=torch.float8_e4m3fn,
        device=o.device,
    )

    if use_ue8m0:
        scale_work = torch.empty(
            total_scale_packs * tma_t,
            dtype=torch.int32,
            device=o.device,
        ).as_strided(
            (n_groups, num_tokens, packed_sf_k),
            (packed_sf_k * tma_t, 1, tma_t),
        )
        scale_ptr_arg = scale_work
    else:
        if num_tokens == 0:
            s_empty = torch.empty(
                (0, n_groups, num_sf_k), dtype=torch.float32, device=o.device
            )
            if n_groups == 1:
                return fp8_work.squeeze(0), s_empty.squeeze(1)
            return fp8_work.transpose(0, 1), s_empty
        scale_storage = torch.empty(
            (n_groups, num_sf_k, tma_t),
            dtype=torch.float32,
            device=o.device,
        )
        scale_ptr_arg = scale_storage

    if num_tokens > 0:
        _ernie_attn_vha_inv_rope_fp8_quant_kernel[(tma_t, num_h_tiles)](
            o,
            mix_arg,
            freqs_ri_kernel if freqs_ri_kernel is not None else dummy,
            pos_arg,
            fp8_work,
            scale_ptr_arg,
            num_tokens,
            q_len_per_freq,
            rope_max_len,
            o.stride(0),
            o.stride(1),
            freqs_stride_t,
            freqs_stride_k,
            fp8_work.stride(0),
            fp8_work.stride(1),
            tma_t,
            EPS=eps,
            FP8_MAX=FP8_E4M3_MAX,
            HEAD_DIM=head_dim,
            NOPE_DIM=nope_dim,
            NUM_CHUNKS=num_chunks,
            HEADS_PER_GROUP=heads_per_group,
            BLOCK_H=block_h,
            PACKS_PER_H=packs_per_h,
            SF_PER_H=sf_per_h,
            HAS_ROPE=has_rope,
            USE_POS_TABLE=use_pos_table,
            IS_IDENTITY=eff_is_identity,
            SCALE_UE8M0=use_ue8m0,
            num_warps=4,
            num_stages=2,
        )

    if use_ue8m0:
        if n_groups == 1:
            return fp8_work.squeeze(0), scale_work.squeeze(0)
        return fp8_work.transpose(0, 1), scale_work.transpose(0, 1)

    scale_out_f32 = scale_storage.permute(2, 0, 1)[:num_tokens, :, :]
    if n_groups == 1:
        return fp8_work.squeeze(0), scale_out_f32.squeeze(1)
    return fp8_work.transpose(0, 1), scale_out_f32


@triton.jit(do_not_specialize=["M", "z_stride_m", "g_stride_m", "out_stride_m"])
def _ernie_attn_sigmoid_gate_mul_kernel(
    z_ptr,
    gate_ptr,
    out_ptr,
    M,
    z_stride_m,
    g_stride_m,
    out_stride_m,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    if pid_m >= M:
        return

    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < K
    z = tl.load(z_ptr + pid_m * z_stride_m + cols, mask=mask, other=0.0)
    g = tl.load(gate_ptr + pid_m * g_stride_m + cols, mask=mask, other=0.0)

    sig_bf16 = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
    y_bf16 = (z.to(tl.float32) * sig_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + pid_m * out_stride_m + cols, y_bf16, mask=mask)


@triton.jit(
    do_not_specialize=[
        "M",
        "z_stride_g",
        "z_stride_m",
        "g_stride_m",
        "fp8_stride_m",
        "scale_stride_k",
    ]
)
def _ernie_attn_sigmoid_gate_mul_fp8_quant_kernel(
    z_ptr,
    gate_ptr,
    fp8_ptr,
    scale_ptr,
    M,
    z_stride_g,
    z_stride_m,
    g_stride_m,
    fp8_stride_m,
    scale_stride_k,
    EPS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    Z_IS_GMR: tl.constexpr,
    PACKS_PER_CTA: tl.constexpr = 1,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_pack = tl.program_id(1).to(tl.int64)

    GROUPS_PER_CTA: tl.constexpr = PACKS_PER_CTA * 4
    g_idx = tl.arange(0, GROUPS_PER_CTA)
    group_ids = pid_pack * GROUPS_PER_CTA + g_idx
    valid_group = group_ids < NUM_GROUPS

    if pid_m >= M:
        if SCALE_UE8M0:
            p_offs = pid_pack * PACKS_PER_CTA + tl.arange(0, PACKS_PER_CTA).to(tl.int64)
            tl.store(
                scale_ptr + pid_m + p_offs * scale_stride_k,
                tl.zeros((PACKS_PER_CTA,), dtype=tl.int32),
            )
        else:
            tl.store(
                scale_ptr + pid_m + group_ids.to(tl.int64) * scale_stride_k,
                tl.zeros((GROUPS_PER_CTA,), dtype=tl.float32),
                mask=valid_group,
            )
        return

    d_idx = tl.arange(0, 128)
    cols = group_ids[:, None] * 128 + d_idx[None, :]
    col_mask = cols < K

    if Z_IS_GMR:
        z_g = (cols // R).to(tl.int64)
        z_r = (cols % R).to(tl.int64)
        z = tl.load(
            z_ptr + z_g * z_stride_g + pid_m * z_stride_m + z_r,
            mask=col_mask,
            other=0.0,
        )
    else:
        z = tl.load(z_ptr + pid_m * z_stride_m + cols, mask=col_mask, other=0.0)
    g = tl.load(gate_ptr + pid_m * g_stride_m + cols, mask=col_mask, other=0.0)

    sig_bf16 = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
    y_bf16 = (z.to(tl.float32) * sig_bf16.to(tl.float32)).to(tl.bfloat16)
    y_f32 = tl.where(col_mask, y_bf16.to(tl.float32), 0.0)

    absmax = tl.maximum(tl.max(tl.abs(y_f32), axis=1), EPS)
    scale_raw = absmax * (1.0 / FP8_MAX)

    if SCALE_UE8M0:
        scale_raw_bits = scale_raw.to(tl.int32, bitcast=True)
        exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        inv_bits = (254 - exp) << 23
        inv_bits = tl.where(exp == 254, 1 << 22, inv_bits)
        inv_scales = inv_bits.to(tl.float32, bitcast=True)

        q = tl.clamp(y_f32 * inv_scales[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(fp8_ptr + pid_m * fp8_stride_m + cols, q, mask=col_mask)

        exp_masked = tl.where(valid_group, exp, 0)
        if PACKS_PER_CTA == 1:
            packed = tl.sum(exp_masked << (g_idx * 8))
            tl.store(scale_ptr + pid_m + pid_pack * scale_stride_k, packed)
        else:
            exp_2d = tl.reshape(exp_masked, (PACKS_PER_CTA, 4))
            packed = tl.sum(exp_2d << (tl.arange(0, 4)[None, :] * 8), axis=1)
            p_offs = pid_pack * PACKS_PER_CTA + tl.arange(0, PACKS_PER_CTA).to(tl.int64)
            tl.store(scale_ptr + pid_m + p_offs * scale_stride_k, packed)
    else:
        scales = tl.where(valid_group, scale_raw, 1.0)
        q = tl.clamp(y_f32 / scales[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(fp8_ptr + pid_m * fp8_stride_m + cols, q, mask=col_mask)
        tl.store(
            scale_ptr + pid_m + group_ids.to(tl.int64) * scale_stride_k,
            scale_raw,
            mask=valid_group,
        )


def ernie_sigmoid_gate_mul(
    z_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ``z * sigmoid(gate.float()).to(bf16)`` in one Triton kernel."""
    if z_bf16.shape != gate_bf16.shape:
        raise ValueError(
            f"Shape mismatch: z={tuple(z_bf16.shape)} vs gate={tuple(gate_bf16.shape)}"
        )
    if z_bf16.dtype != torch.bfloat16 or gate_bf16.dtype != torch.bfloat16:
        raise ValueError(
            f"z and gate must be bfloat16, got {z_bf16.dtype} and {gate_bf16.dtype}"
        )
    if not z_bf16.is_cuda or gate_bf16.device != z_bf16.device:
        raise ValueError("z and gate must reside on the same CUDA device")
    if z_bf16.ndim < 1:
        raise ValueError("z_bf16 must be at least 1D")

    orig_shape = z_bf16.shape
    k_dim = int(orig_shape[-1])
    z_2d = (
        z_bf16
        if (z_bf16.ndim == 2 and z_bf16.stride(1) == 1)
        else z_bf16.contiguous().view(-1, k_dim)
    )
    g_2d = (
        gate_bf16
        if (gate_bf16.ndim == 2 and gate_bf16.stride(1) == 1)
        else gate_bf16.contiguous().view(-1, k_dim)
    )
    m_rows = int(z_2d.shape[0])

    if out is not None:
        if (
            out.shape != orig_shape
            or out.dtype != torch.bfloat16
            or out.device != z_bf16.device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous bfloat16 matching z_bf16")

    if _CPP_SIGMOID_GATE_MUL_BF16 is not None and m_rows > 0 and k_dim > 0:
        out_2d_opt = out.view(m_rows, k_dim) if out is not None else None
        cpp_res = _CPP_SIGMOID_GATE_MUL_BF16(z_2d, g_2d, out_2d_opt)
        if cpp_res is not None:
            return out if out is not None else cpp_res.view(orig_shape)

    out_t = (
        torch.empty(orig_shape, dtype=torch.bfloat16, device=z_bf16.device)
        if out is None
        else out
    )

    if m_rows == 0 or k_dim == 0:
        return out_t

    out_2d = out_t.view(m_rows, k_dim)
    block_k = 512
    grid = (m_rows, triton.cdiv(k_dim, block_k))
    _ernie_attn_sigmoid_gate_mul_kernel[grid](
        z_2d,
        g_2d,
        out_2d,
        m_rows,
        z_2d.stride(0),
        g_2d.stride(0),
        out_2d.stride(0),
        K=k_dim,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out_t


def ernie_sigmoid_gate_mul_fp8_quant(
    z_3d: torch.Tensor,
    gate_raw: torch.Tensor,
    eps: float = 1e-4,
    *,
    scale_ue8m0: Optional[bool] = None,
    z_is_gmr: bool = False,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ``z * sigmoid(gate.float()).to(bf16)`` + ``1x128`` FP8 quantize.

    * ``z_is_gmr=False`` (default): ``z_3d`` is ``[T, G, R]`` or ``[T, K]`` (``K = G*R``)
      and ``gate_raw`` is ``[T, K]`` (supports arbitrary row stride ``gate_raw.stride(0)``).
    * ``z_is_gmr=True`` (SM120 zero-copy path): ``z_3d`` is ``[G, M_buf, R]`` and
      ``gate_raw`` is ``[T, G*R]`` (``T <= M_buf``); Triton reads ``z_3d[col // R, row, col % R]``
      directly with zero permute and zero ``cudaMemcpy``.
    """
    if z_3d.dtype != torch.bfloat16 or gate_raw.dtype != torch.bfloat16:
        raise ValueError(
            f"z_3d and gate_raw must be bfloat16, got {z_3d.dtype} and {gate_raw.dtype}"
        )
    if not z_3d.is_cuda or gate_raw.device != z_3d.device:
        raise ValueError("z_3d and gate_raw must reside on the same CUDA device")

    if gate_raw.ndim == 2:
        m_rows, k_dim = int(gate_raw.shape[0]), int(gate_raw.shape[1])
        g_2d = gate_raw if gate_raw.stride(1) == 1 else gate_raw.contiguous()
    elif gate_raw.ndim == 3:
        m_rows = int(gate_raw.shape[0])
        k_dim = int(gate_raw.shape[1]) * int(gate_raw.shape[2])
        if gate_raw.stride(2) == 1 and gate_raw.stride(1) == int(gate_raw.shape[2]):
            g_2d = gate_raw.as_strided(
                (m_rows, k_dim),
                (gate_raw.stride(0) if m_rows > 0 else k_dim, 1),
            )
        else:
            g_2d = gate_raw.contiguous().view(m_rows, k_dim)
    else:
        raise ValueError(
            f"gate_raw must be 2D [T, K] (or 3D [T, G, R]), got shape {tuple(gate_raw.shape)}"
        )

    if k_dim <= 0 or k_dim % 128 != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of 128")

    if z_is_gmr:
        if z_3d.ndim != 3:
            raise ValueError(
                f"z_is_gmr=True requires 3D z_3d [G, M_buf, R], got {tuple(z_3d.shape)}"
            )
        g_dim, m_buf, r_dim = (
            int(z_3d.shape[0]),
            int(z_3d.shape[1]),
            int(z_3d.shape[2]),
        )
        if g_dim * r_dim != k_dim:
            raise ValueError(
                f"z_3d G*R={g_dim * r_dim} ({tuple(z_3d.shape)}) != gate_raw K={k_dim}"
            )
        if m_rows > m_buf:
            raise ValueError(
                f"gate_raw T={m_rows} exceeds z_3d M_buf={m_buf} ({tuple(z_3d.shape)})"
            )
        z_in = z_3d if z_3d.stride(2) == 1 else z_3d.contiguous()
        z_stride_g = int(z_in.stride(0))
        z_stride_m = int(z_in.stride(1))
    else:
        r_dim = k_dim
        z_stride_g = 0
        if z_3d.ndim == 2:
            if z_3d.shape != (m_rows, k_dim):
                raise ValueError(
                    f"Shape mismatch: z_3d={tuple(z_3d.shape)} vs gate_raw={(m_rows, k_dim)}"
                )
            z_in = z_3d if z_3d.stride(1) == 1 else z_3d.contiguous()
            z_stride_m = int(z_in.stride(0))
        elif z_3d.ndim == 3:
            t_z, g_z, r_z = (
                int(z_3d.shape[0]),
                int(z_3d.shape[1]),
                int(z_3d.shape[2]),
            )
            if t_z != m_rows or g_z * r_z != k_dim:
                raise ValueError(
                    f"Shape mismatch: z_3d={tuple(z_3d.shape)} vs gate_raw={(m_rows, k_dim)}"
                )
            if z_3d.stride(2) == 1 and z_3d.stride(1) == r_z:
                z_in = z_3d.as_strided(
                    (m_rows, k_dim),
                    (z_3d.stride(0) if m_rows > 0 else k_dim, 1),
                )
            else:
                z_in = z_3d.contiguous().view(m_rows, k_dim)
            z_stride_m = int(z_in.stride(0))
        else:
            raise ValueError(
                f"z_3d must be 2D [T, K] or 3D [T, G, R], got {tuple(z_3d.shape)}"
            )

    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)

    if out_fp8 is not None and (
        out_fp8.shape != (m_rows, k_dim)
        or out_fp8.dtype != torch.float8_e4m3fn
        or out_fp8.stride(1) != 1
    ):
        raise ValueError(
            f"out_fp8 must be float8_e4m3fn {(m_rows, k_dim)} with unit inner stride"
        )

    if _CPP_SIGMOID_GATE_MUL_FP8_QUANT is not None:
        cpp_res = _CPP_SIGMOID_GATE_MUL_FP8_QUANT(
            z_in,
            g_2d,
            k_dim,
            r_dim,
            eps,
            use_ue8m0,
            z_is_gmr,
            out_fp8,
            out_scale,
        )
        if cpp_res is not None:
            return cpp_res

    y_fp8 = (
        torch.empty((m_rows, k_dim), dtype=torch.float8_e4m3fn, device=z_3d.device)
        if out_fp8 is None
        else out_fp8
    )
    y_scale = (
        allocate_contiguous_fp8_scale(
            m_rows, k_dim, device=z_3d.device, group_size=128, scale_ue8m0=use_ue8m0
        )
        if out_scale is None
        else out_scale
    )

    if m_rows == 0:
        return y_fp8, y_scale

    num_groups = k_dim // 128
    scale_packs = (num_groups + 3) // 4
    aligned_m = ((m_rows + 3) // 4) * 4
    scale_stride_k = int(y_scale.stride(1)) if y_scale.shape[1] > 0 else aligned_m
    packs_per_cta = (
        4
        if (m_rows > 128 and use_ue8m0 and not z_is_gmr and scale_packs % 4 == 0)
        else 1
    )
    _ernie_attn_sigmoid_gate_mul_fp8_quant_kernel[
        (aligned_m, scale_packs // packs_per_cta)
    ](
        z_in,
        g_2d,
        y_fp8,
        y_scale,
        m_rows,
        z_stride_g,
        z_stride_m,
        g_2d.stride(0),
        y_fp8.stride(0),
        scale_stride_k,
        EPS=eps,
        FP8_MAX=FP8_E4M3_MAX,
        K=k_dim,
        R=r_dim,
        NUM_GROUPS=num_groups,
        SCALE_UE8M0=use_ue8m0,
        Z_IS_GMR=bool(z_is_gmr),
        PACKS_PER_CTA=packs_per_cta,
        num_warps=4,
    )
    return y_fp8, y_scale


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "o_stride_t",
        "o_stride_h",
        "g_stride_t",
        "fp8_stride_t",
        "scale_stride_k",
    ]
)
def _ernie_attn_vha_sigmoid_gate_mul_fp8_quant_kernel(
    o_ptr,
    mix_ptr,
    gate_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    o_stride_t,
    o_stride_h,
    g_stride_t,
    fp8_stride_t,
    scale_stride_k,
    EPS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PACKS_PER_H: tl.constexpr,
    SF_PER_H: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    """Fused D-layer VHA head mix + sigmoid gate multiply + 1x128 FP8 quantize.

    Tiles across ``BLOCK_H=16`` output heads (4 CTAs per token) to eliminate
    register spilling and saturate SMs at small decode/verify batch sizes while
    avoiding the intermediate ``v_mixed`` HBM round-trip at large prefill T.
    """
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    if pid_t >= num_tokens:
        if SCALE_UE8M0:
            pack_offs = pid_h * PACKS_PER_H + tl.arange(0, PACKS_PER_H).to(tl.int64)
            tl.store(
                scale_ptr + pid_t + pack_offs * scale_stride_k,
                tl.zeros((PACKS_PER_H,), dtype=tl.int32),
            )
        else:
            sf_offs = pid_h * SF_PER_H + tl.arange(0, SF_PER_H).to(tl.int64)
            tl.store(
                scale_ptr + pid_t + sf_offs * scale_stride_k,
                tl.zeros((SF_PER_H,), dtype=tl.float32),
            )
        return

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_in = tl.arange(0, 64).to(tl.int64)
    d_local = tl.arange(0, 128)

    if not IS_IDENTITY:
        mix = tl.load(mix_ptr + h_out[:, None] * 64 + h_in[None, :]).to(tl.bfloat16)

    o_token_base = o_ptr + pid_t * o_stride_t
    g_token_base = gate_ptr + pid_t * g_stride_t
    fp8_token_base = fp8_ptr + pid_t * fp8_stride_t

    if SCALE_UE8M0:
        packed_scales = tl.zeros((PACKS_PER_H,), dtype=tl.int32)

    for c in tl.static_range(NUM_CHUNKS):
        col_base = c * 128
        d_global = col_base + d_local

        flat_cols = h_out[:, None] * HEAD_DIM + d_global[None, :]
        g = tl.load(g_token_base + flat_cols)

        if IS_IDENTITY:
            x = tl.load(o_token_base + h_out[:, None] * o_stride_h + d_global[None, :])
            v_bf16 = x.to(tl.bfloat16)
        else:
            x = tl.load(o_token_base + h_in[:, None] * o_stride_h + d_global[None, :])
            v_bf16 = tl.dot(mix, x, out_dtype=tl.float32).to(tl.bfloat16)
        sig_bf16 = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        y_bf16 = (v_bf16.to(tl.float32) * sig_bf16.to(tl.float32)).to(tl.bfloat16)
        y_f32 = y_bf16.to(tl.float32)

        absmax = tl.maximum(tl.max(tl.abs(y_f32), axis=1), EPS)
        scale_raw = absmax * (1.0 / FP8_MAX)

        if SCALE_UE8M0:
            scale_raw_bits = scale_raw.to(tl.int32, bitcast=True)
            exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
            exp = tl.minimum(tl.maximum(exp, 1), 254)
            inv_bits = (254 - exp) << 23
            inv_bits = tl.where(exp == 254, 1 << 22, inv_bits)
            inv_scales = inv_bits.to(tl.float32, bitcast=True)
            q = tl.clamp(y_f32 * inv_scales[:, None], -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(fp8_token_base + flat_cols, q)

            if NUM_CHUNKS == 4:
                packed_scales = packed_scales | (exp << (c * 8))
            elif NUM_CHUNKS == 2:
                exp_pairs = tl.reshape(exp, (PACKS_PER_H, 2))
                shifts = tl.arange(0, 2)[None, :] * 16 + c * 8
                packed_scales = packed_scales | tl.sum(exp_pairs << shifts, axis=1)
            else:
                exp_quads = tl.reshape(exp, (PACKS_PER_H, 4))
                shifts = tl.arange(0, 4)[None, :] * 8
                packed_scales = tl.sum(exp_quads << shifts, axis=1)
        else:
            q = tl.clamp(y_f32 / scale_raw[:, None], -FP8_MAX, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(fp8_token_base + flat_cols, q)
            sf_idx = (h_out * NUM_CHUNKS + c) * scale_stride_k
            tl.store(scale_ptr + pid_t + sf_idx, scale_raw)

    if SCALE_UE8M0:
        pack_offs = pid_h * PACKS_PER_H + tl.arange(0, PACKS_PER_H).to(tl.int64)
        tl.store(scale_ptr + pid_t + pack_offs * scale_stride_k, packed_scales)


def ernie_vha_sigmoid_gate_mul_fp8_quant(
    o: torch.Tensor,
    gate_raw: torch.Tensor,
    *,
    vha_mix: Optional[torch.Tensor] = None,
    is_identity: bool = False,
    eps: float = 1e-4,
    scale_ue8m0: Optional[bool] = None,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused VHA head mix (no inverse RoPE) + sigmoid gate multiply + 1x128 FP8 quantize.

    Consumes ``o`` ``[T, 64, D]`` (``D in {128, 256, 512}``, arbitrary ``stride(0)``
    and ``stride(1)``, unit inner stride) and ``gate_raw`` ``[T, 64*D]`` BF16,
    returning ``(y_fp8 [T, 64*D], y_scale)`` with zero intermediate ``v_mixed`` tensor.
    """
    if o.ndim != 3 or int(o.shape[1]) != 64:
        raise ValueError(f"o must have shape [T, 64, D], got {tuple(o.shape)}")
    head_dim = int(o.shape[2])
    if head_dim not in (128, 256, 512):
        raise ValueError(f"head_dim must be in (128, 256, 512), got {head_dim}")
    if o.dtype != torch.bfloat16 or gate_raw.dtype != torch.bfloat16:
        raise ValueError(
            f"o and gate_raw must be bfloat16, got {o.dtype} and {gate_raw.dtype}"
        )
    if not o.is_cuda or gate_raw.device != o.device:
        raise ValueError("o and gate_raw must reside on the same CUDA device")
    if not is_identity and (
        vha_mix is None or vha_mix.shape != (64, 64) or not vha_mix.is_cuda
    ):
        raise ValueError("vha_mix must be CUDA [64, 64] when is_identity=False")

    num_tokens = int(o.shape[0])
    k_dim = 64 * head_dim
    if gate_raw.ndim == 2:
        if gate_raw.shape != (num_tokens, k_dim):
            raise ValueError(
                f"gate_raw shape {tuple(gate_raw.shape)} != {(num_tokens, k_dim)}"
            )
        g_2d = gate_raw if gate_raw.stride(1) == 1 else gate_raw.contiguous()
    else:
        raise ValueError(
            f"gate_raw must be 2D [T, {k_dim}], got {tuple(gate_raw.shape)}"
        )

    o_in = o if o.stride(2) == 1 else o.contiguous()
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)

    if _CPP_VHA_SIGMOID_GATE_MUL_FP8_QUANT is not None:
        cpp_res = _CPP_VHA_SIGMOID_GATE_MUL_FP8_QUANT(
            o_in,
            vha_mix,
            g_2d,
            eps,
            bool(is_identity),
            use_ue8m0,
            out_fp8,
            out_scale,
        )
        if cpp_res is not None:
            return cpp_res

    y_fp8 = (
        torch.empty((num_tokens, k_dim), dtype=torch.float8_e4m3fn, device=o.device)
        if out_fp8 is None
        else out_fp8
    )
    y_scale = (
        allocate_contiguous_fp8_scale(
            num_tokens, k_dim, device=o.device, group_size=128, scale_ue8m0=use_ue8m0
        )
        if out_scale is None
        else out_scale
    )

    if num_tokens == 0:
        return y_fp8, y_scale

    num_chunks = head_dim // 128
    block_h = (
        16 if is_identity or num_tokens <= 64 else (32 if num_tokens <= 256 else 64)
    )
    num_h_tiles = 64 // block_h
    sf_per_h = block_h * num_chunks
    packs_per_h = sf_per_h // 4
    aligned_m = ((num_tokens + 3) // 4) * 4
    scale_stride_k = int(y_scale.stride(1)) if y_scale.shape[1] > 0 else aligned_m
    mix_arg = vha_mix if (not is_identity and vha_mix is not None) else o_in

    _ernie_attn_vha_sigmoid_gate_mul_fp8_quant_kernel[(aligned_m, num_h_tiles)](
        o_in,
        mix_arg,
        g_2d,
        y_fp8,
        y_scale,
        num_tokens,
        o_in.stride(0),
        o_in.stride(1),
        g_2d.stride(0),
        y_fp8.stride(0),
        scale_stride_k,
        EPS=eps,
        FP8_MAX=FP8_E4M3_MAX,
        HEAD_DIM=head_dim,
        NUM_CHUNKS=num_chunks,
        BLOCK_H=block_h,
        PACKS_PER_H=packs_per_h,
        SF_PER_H=sf_per_h,
        IS_IDENTITY=bool(is_identity),
        SCALE_UE8M0=use_ue8m0,
        num_warps=4,
        num_stages=2,
    )
    return y_fp8, y_scale
