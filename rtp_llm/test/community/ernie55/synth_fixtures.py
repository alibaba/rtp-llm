"""Shared synthetic model fixtures, weight builders, and reference oracles for ERNIE-5.5 tests."""

from __future__ import annotations

import math
import socket
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from rtp_llm.utils.model_weight import W


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().reshape(-1).to(torch.float64)
    bf = b.detach().reshape(-1).to(torch.float64)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0
    return float((torch.dot(af, bf) / denom).item())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().reshape(-1).to(torch.float64)
    bf = b.detach().reshape(-1).to(torch.float64)
    return float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bf16_ordered_int(t: torch.Tensor) -> torch.Tensor:
    bits = t.contiguous().view(torch.uint16).to(torch.int32)
    return torch.where(bits >= 0x8000, 0x8000 - bits, bits)


def triton_cache_size(kernel_fn) -> int:
    total = 0
    for kernel_cache, *_ in kernel_fn.device_caches.values():
        total += len(kernel_cache)
    return total


def quant_fp8(
    w_f32: torch.Tensor, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-128x128 FP8 e4m3 + UE8M0 float32 scale quantization (2D or 3D)."""
    target_device = w_f32.device if device is None else device
    shape = w_f32.shape
    n, k = int(shape[-2]), int(shape[-1])
    nb, kb = math.ceil(n / 128), math.ceil(k / 128)
    batch = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
    w = w_f32.to(device=target_device, dtype=torch.float32).reshape(batch, n, k)
    if nb * 128 != n or kb * 128 != k:
        w = F.pad(w, (0, kb * 128 - k, 0, nb * 128 - n))
    wv = w.reshape(batch, nb, 128, kb, 128)
    sf = torch.exp2(
        torch.ceil(torch.log2(wv.abs().amax(dim=(2, 4)).clamp_min(1e-4) / 448.0))
    )
    wq = (
        (wv / sf[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(batch, nb * 128, kb * 128)[:, :n, :k]
        .reshape(shape)
        .contiguous()
    )
    return wq, sf.float().reshape((*shape[:-2], nb, kb)).contiguous()


def mk_fp8(
    out_dim: int,
    in_dim: int,
    seed: int,
    device: torch.device,
    std: Optional[float] = None,
    *,
    low_rank: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = (1.0 / math.sqrt(in_dim)) if std is None else std
    if low_rank:
        rank = min(64, out_dim, in_dim)
        u = torch.randn(out_dim, rank, generator=g, dtype=torch.float32)
        v = torch.randn(rank, in_dim, generator=g, dtype=torch.float32)
        w = (
            0.5 * torch.randn(out_dim, in_dim, generator=g)
            + (0.866 / math.sqrt(rank)) * (u @ v)
        ) * s
    else:
        w = torch.randn(out_dim, in_dim, generator=g, dtype=torch.float32) * s
    return quant_fp8(w, device)


def mk_fp8_ue8m0(
    shape: Tuple[int, ...],
    seed: int,
    device: Union[torch.device, str] = "cuda",
    scale_std: float = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    batch = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
    n, k = int(shape[-2]), int(shape[-1])
    w_f32 = (
        torch.randn((batch, n, k), device=device, dtype=torch.float32, generator=g)
        * scale_std
    )
    wq, sf = quant_fp8(w_f32, torch.device(device))
    return (
        wq.reshape(shape).contiguous(),
        sf.reshape((*shape[:-2], sf.shape[-2], sf.shape[-1])).contiguous(),
    )


def mk_fp8_pair(
    out_dim: int, in_dim: int, seed: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(out_dim, in_dim, generator=g) * 0.06).to(torch.float8_e4m3fn)
    exp = torch.randint(
        -3,
        1,
        (math.ceil(out_dim / 128), math.ceil(in_dim / 128)),
        generator=g,
    )
    scale = 2.0 ** exp.float()
    return w.to(device), scale.to(device)


def mk_expert_stack(
    e_num: int, out_dim: int, in_dim: int, seed: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    ws, ss = [], []
    for e in range(e_num):
        w, s = mk_fp8_pair(out_dim, in_dim, seed + e * 7, device)
        ws.append(w)
        ss.append(s)
    return torch.stack(ws, dim=0), torch.stack(ss, dim=0)


def mk_mxfp4_expert_stack(
    e_num: int,
    out_dim: int,
    in_dim: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from rtp_llm.models_py.kernels.cuda.quant_layouts import (
        quantize_moe_weight_to_fp4_ue8m0,
    )

    g = torch.Generator(device="cpu").manual_seed(seed)
    w_bf16 = (torch.randn(e_num, out_dim, in_dim, generator=g) / math.sqrt(in_dim)).to(
        dtype=torch.bfloat16, device=device
    )
    packed, sf_f32 = quantize_moe_weight_to_fp4_ue8m0(w_bf16, block_size=32)
    return packed.contiguous(), sf_f32.to(torch.float8_e8m0fnu).contiguous()


def dequant_experts(
    w: torch.Tensor, s: Optional[torch.Tensor], dtype: torch.dtype
) -> torch.Tensor:
    """[E, N, K] fp8/mxfp4 + scales -> [E, N, K] in the activation dtype."""
    if w.dtype == torch.int8 and s is not None:
        from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp4_weight

        return torch.stack(
            [dequantize_fp4_weight(w[e], s[e]).to(dtype) for e in range(w.shape[0])],
            dim=0,
        )
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and s is not None:
        _e, n, k = w.shape
        wf = w.to(torch.float32)
        scale_rows = s.repeat_interleave(128, dim=1)[:, :n, :]
        scale_cols = scale_rows.repeat_interleave(128, dim=2)[:, :, :k]
        return (wf * scale_cols).to(dtype)
    return w.to(dtype)


# ---------------------------------------------------------------------------
# Reference Hadamard / DSA Indexer Oracles (test-only helpers)
# ---------------------------------------------------------------------------


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _sparse_indices_pad_align(
    device: Optional[Union[int, torch.device]] = None,
) -> int:
    from rtp_llm.models_py.utils.arch import is_sm90

    if device is not None:
        try:
            int(device)
        except TypeError:
            if device.type != "cuda":
                return 64
    return 128 if is_sm90(device) else 64


def _align_sparse_k(
    value: int,
    device: Optional[Union[int, torch.device]] = None,
) -> int:
    gran = _sparse_indices_pad_align(device)
    return max(gran, _align_up(int(value), gran))


def fwht_fp32(x: torch.Tensor) -> torch.Tensor:
    """Exact FP32 normalized Sylvester-Hadamard transform along the last power-of-two dim."""
    dim = int(x.shape[-1])
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    num_bits = int(math.log2(dim))
    y = x.to(torch.float32)
    orig_shape = y.shape
    y = y.reshape(-1, *([2] * num_bits))
    for bit in range(num_bits):
        axis = bit + 1
        a = y.select(axis, 0)
        b = y.select(axis, 1)
        y = torch.stack((a + b, a - b), dim=axis)
    return (y.reshape(orig_shape) * (dim**-0.5)).contiguous()


def _half_split_rope_fp32_ref(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    round_to_input_dtype: bool = True,
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    first = xf[..., :32]
    second = xf[..., 32:64]
    rest = xf[..., 64:]
    freqs_ri = torch.view_as_real(freqs_cis)
    cos = freqs_ri[..., 0]
    sin = freqs_ri[..., 1]
    if xf.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out = torch.cat(
        [first * cos - second * sin, second * cos + first * sin, rest], dim=-1
    )
    if round_to_input_dtype and orig_dtype in (torch.bfloat16, torch.float16):
        out = out.to(orig_dtype).to(torch.float32)
    return out


def d_indexer_hadamard_fp32_ref(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    q_freqs_cis: Optional[torch.Tensor] = None,
    k_freqs_cis: Optional[torch.Tensor] = None,
    *,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    window_size: int = 128,
    topk: int = 2048,
    score_scale: float = 128.0**-0.5,
    return_scores: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Exact FP32 DSA indexer reference with explicit Sylvester-Hadamard transform."""
    num_q = int(q_idx.shape[0])
    num_k = int(k_idx.shape[0])
    num_docs = int(cu_seqlens_q.numel()) - 1
    device = q_idx.device
    k_pad64 = _align_sparse_k(int(topk) + int(window_size), device)

    out_indices = torch.full((num_q, 1, k_pad64), -1, dtype=torch.int32, device=device)
    topk_length = torch.zeros((num_q,), dtype=torch.int32, device=device)
    if num_q == 0 or num_docs == 0 or num_k == 0:
        if return_scores:
            return (
                out_indices,
                topk_length,
                torch.empty((num_q, num_k), dtype=torch.float32, device=device),
            )
        return out_indices, topk_length

    q_f32 = (
        _half_split_rope_fp32_ref(q_idx, q_freqs_cis)
        if q_freqs_cis is not None
        else q_idx.to(torch.float32)
    )
    k_f32 = (
        _half_split_rope_fp32_ref(k_idx, k_freqs_cis)
        if k_freqs_cis is not None
        else k_idx.to(torch.float32)
    )

    q_had = fwht_fp32(q_f32)
    k_had = fwht_fp32(k_f32)
    w_f32 = head_weights.to(torch.float32)

    dots = torch.einsum("thd,sd->ths", q_had, k_had)
    raw_scores = torch.einsum("th,ths->ts", w_f32, torch.relu(dots)) * float(
        score_scale
    )

    cu_q = cu_seqlens_q.to(torch.long)
    cu_kv = cu_seqlens_kv.to(torch.long) if cu_seqlens_kv is not None else cu_q
    pos = positions.to(torch.long)

    win = int(window_size)
    k_top = int(topk)

    q_vec = torch.arange(num_q, dtype=torch.long, device=device)
    doc_id = torch.searchsorted(cu_q[1:], q_vec, right=True).clamp(0, num_docs - 1)
    active_q = (q_vec >= cu_q[0]) & (q_vec < cu_q[-1])

    kv_lo = cu_kv[doc_id]
    kv_hi = cu_kv[doc_id + 1]
    doc_kv_len = (kv_hi - kv_lo).clamp_min(0)

    rem_cutoff = (pos - win + 1).clamp_min(0)
    rem_len = torch.where(
        active_q,
        torch.minimum(rem_cutoff, doc_kv_len),
        torch.zeros_like(doc_kv_len),
    )

    k_vec = torch.arange(num_k, dtype=torch.long, device=device).unsqueeze(0)
    rem_mask = (
        active_q.unsqueeze(1)
        & (k_vec >= kv_lo.unsqueeze(1))
        & (k_vec < (kv_lo + rem_len).unsqueeze(1))
    )
    masked_remote = torch.where(
        rem_mask,
        raw_scores,
        torch.full_like(raw_scores, float("-inf")),
    )

    win_rel_lo = rem_cutoff
    win_rel_hi = torch.minimum(pos, doc_kv_len - 1)
    win_len = torch.where(
        active_q,
        (win_rel_hi - win_rel_lo + 1).clamp_min(0),
        torch.zeros_like(doc_kv_len),
    )

    rem_kept = rem_len.clamp(min=0, max=max(k_top, 0))
    valid_cnt_l = (rem_kept + win_len).clamp_max(k_pad64)

    j = torch.arange(k_pad64, dtype=torch.long, device=device).unsqueeze(0)
    is_rem = j < rem_kept.unsqueeze(1)
    is_win = (~is_rem) & (j < valid_cnt_l.unsqueeze(1))

    win_vals = ((kv_lo + win_rel_lo).unsqueeze(1) + (j - rem_kept.unsqueeze(1))).to(
        torch.int32
    )
    packed = torch.where(is_win, win_vals, out_indices[:, 0, :])

    if k_top > 0:
        seq_rem = (
            kv_lo.unsqueeze(1)
            + torch.arange(k_top, dtype=torch.long, device=device).unsqueeze(0)
        ).to(torch.int32)
        if num_k > k_top:
            _, top_global = torch.topk(masked_remote, k=k_top, dim=-1)
            rem_block = torch.where(
                (rem_len > k_top).unsqueeze(1),
                top_global.to(torch.int32),
                seq_rem,
            )
        else:
            rem_block = seq_rem
        j_rem = j.clamp_max(k_top - 1).expand(num_q, k_pad64)
        rem_vals = rem_block.gather(1, j_rem)
        packed = torch.where(is_rem, rem_vals, packed)

    out_indices[:, 0, :] = packed
    topk_length.copy_(valid_cnt_l.to(torch.int32))

    if return_scores:
        return out_indices, topk_length, masked_remote
    return out_indices, topk_length


# ---------------------------------------------------------------------------
# Synthetic Args, ModelConfig, and Model Weight Builders
# ---------------------------------------------------------------------------


def full_args(
    is_mtp: bool = False,
    max_seq_len: int = 4096,
    vocab_size: int = 2048,
):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    return Ernie55Args(
        vocab_size=vocab_size,
        dim=4096,
        n_layers=1 if is_mtp else 2,
        n_mtp_layers=1,
        h_heads=64,
        h_head_dim=512,
        h_q_lora_rank=1024,
        h_rope_head_dim=64,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        compress_ratio=128,
        d_heads=64,
        d_q_lora_rank=1024,
        d_kv_lora_rank=512,
        d_qk_nope_head_dim=192,
        d_qk_rope_head_dim=64,
        d_v_head_dim=256,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
        rope_theta=8.0e6,
        compress_rope_theta=160000.0,
        rope_factor=16.0,
        beta_fast=32,
        beta_slow=1,
        original_seq_len=65536,
        max_position_embeddings=131072,
        moe_inter_dim=2048,
        moe_latent_size=2048,
        n_routed_experts=16,
        n_activated_experts=4,
        n_shared_experts=1,
        route_scale=3.0,
        norm_topk_prob=True,
        inter_dim=4096,
        first_k_dense=0 if is_mtp else 1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        vha_rank=16,
        norm_eps=1e-6,
        max_seq_len=max_seq_len,
        is_mtp=is_mtp,
        compress_ratios=[-2] if is_mtp else [128, -2],
    )


def synth_args(is_mtp: bool = False):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    return Ernie55Args(
        vocab_size=256,
        dim=64,
        n_layers=1 if is_mtp else 2,
        n_mtp_layers=1,
        h_heads=4,
        h_head_dim=16,
        h_q_lora_rank=32,
        h_rope_head_dim=8,
        o_groups=2,
        o_lora_rank=16,
        window_size=128,
        compress_ratio=128,
        d_heads=4,
        d_q_lora_rank=32,
        d_kv_lora_rank=16,
        d_qk_nope_head_dim=8,
        d_qk_rope_head_dim=8,
        d_v_head_dim=8,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=8,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_factor=16.0,
        beta_fast=32,
        beta_slow=1,
        original_seq_len=0,
        max_position_embeddings=4096,
        moe_inter_dim=32,
        moe_latent_size=32,
        n_routed_experts=8,
        n_activated_experts=2,
        n_shared_experts=1,
        route_scale=3.0,
        norm_topk_prob=True,
        inter_dim=64,
        first_k_dense=0 if is_mtp else 1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        vha_rank=4,
        norm_eps=1e-6,
        max_seq_len=4096,
        is_mtp=is_mtp,
        compress_ratios=[-2] if is_mtp else [128, -2],
    )


def preview_args(
    *,
    n_layers: int = 2,
    compress_ratios: Optional[Sequence[int]] = None,
    has_compressor: bool = True,
    has_flashindexer: bool = False,
    use_plain_rope: bool = False,
    expert_weight_dtype: str = "mxfp4",
    is_mtp: bool = False,
    n_routed_experts: int = 8,
    n_activated_experts: int = 2,
):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    ratios = (
        list(compress_ratios)
        if compress_ratios is not None
        else [128 if i % 2 == 0 else -2 for i in range(n_layers)]
    )
    return Ernie55Args(
        vocab_size=2048,
        dim=4096,
        n_layers=n_layers,
        n_mtp_layers=0,
        h_heads=64,
        h_head_dim=512,
        h_q_lora_rank=1024,
        h_rope_head_dim=64,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        compress_ratio=128,
        d_heads=64,
        d_q_lora_rank=1024,
        d_kv_lora_rank=512,
        d_qk_nope_head_dim=192,
        d_qk_rope_head_dim=64,
        d_v_head_dim=256,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
        rope_theta=8.0e6,
        compress_rope_theta=8.0e6 if use_plain_rope else 160000.0,
        rope_factor=1.0 if use_plain_rope else 16.0,
        beta_fast=32,
        beta_slow=1,
        original_seq_len=65536,
        max_position_embeddings=131072,
        moe_inter_dim=2048,
        moe_latent_size=2048,
        n_routed_experts=n_routed_experts,
        n_activated_experts=n_activated_experts,
        n_shared_experts=1,
        route_scale=3.0,
        norm_topk_prob=True,
        inter_dim=4096,
        first_k_dense=0 if is_mtp else 1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        vha_rank=16,
        norm_eps=1e-6,
        max_seq_len=4096,
        is_mtp=is_mtp,
        compress_ratios=ratios,
        expert_weight_dtype=expert_weight_dtype,
        has_compressor=has_compressor,
        has_flashindexer=has_flashindexer,
        flashindexer_topk_heads=8,
        use_plain_rope=use_plain_rope,
    )


def model_config_from_args(args):
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.models.ernie55.kv_cache import build_ernie55_kv_cache_spec_descs
    from rtp_llm.ops import HybridAttentionType
    from rtp_llm.test.community.ernie55.fake_kv_cache import TPB

    cfg = ModelConfig()
    cfg.vocab_size = args.vocab_size
    cfg.hidden_size = args.dim
    cfg.num_layers = args.n_layers
    cfg.max_seq_len = args.max_seq_len
    cfg.layernorm_eps = args.norm_eps
    cfg.hc_mult = args.hc_mult
    cfg.hc_sinkhorn_iters = args.hc_sinkhorn_iters
    cfg.hc_eps = args.hc_eps
    cfg.expert_num = args.n_routed_experts
    cfg.moe_k = args.n_activated_experts
    cfg.moe_inter_size = args.moe_inter_dim
    cfg.n_shared_experts = args.n_shared_experts
    cfg.routed_scaling_factor = args.route_scale
    cfg.has_moe_norm = args.norm_topk_prob
    cfg.moe_layer_index = list(range(args.first_k_dense, args.n_layers))
    cfg.is_mtp = args.is_mtp
    attn = cfg.attn_config
    attn.head_num = args.h_heads
    attn.kv_head_num = 1
    attn.size_per_head = args.h_head_dim
    attn.nope_head_dim = args.h_head_dim - args.h_rope_head_dim
    attn.rope_head_dim = args.h_rope_head_dim
    attn.v_head_dim = args.h_head_dim
    attn.q_lora_rank = args.h_q_lora_rank
    attn.o_groups = args.o_groups
    attn.o_lora_rank = args.o_lora_rank
    attn.sliding_window = args.window_size
    attn.indexer_head_num = args.index_n_heads
    attn.indexer_head_dim = args.index_head_dim
    attn.indexer_topk = args.index_topk
    attn.compress_rope_theta = args.compress_rope_theta
    attn.layer_compress_ratios = list(args.compress_ratios)
    attn.tokens_per_block = TPB
    attn.kernel_tokens_per_block = TPB
    attn.rope_config.base = int(args.rope_theta)
    attn.rope_config.dim = args.h_rope_head_dim
    attn.rope_config.scale = args.rope_factor
    attn.rope_config.factor1 = args.beta_slow
    attn.rope_config.factor2 = args.beta_fast
    attn.rope_config.max_pos = args.original_seq_len
    cfg.ernie55_config = {
        "num_nextn_predict_layers": args.n_mtp_layers,
        "hybrid_mla_num_attention_heads": args.d_heads,
        "hybrid_mla_q_lora_rank": args.d_q_lora_rank,
        "hybrid_mla_kv_lora_rank": args.d_kv_lora_rank,
        "hybrid_mla_qk_nope_head_dim": args.d_qk_nope_head_dim,
        "hybrid_mla_qk_rope_head_dim": args.d_qk_rope_head_dim,
        "hybrid_mla_v_head_dim": args.d_v_head_dim,
        "moe_latent_size": args.moe_latent_size,
        "intermediate_size": args.inter_dim,
        "first_k_dense_replace": args.first_k_dense,
        "activation_situ_beta": args.activation_situ_beta,
        "activation_situ_linear_beta": args.activation_situ_linear_beta,
        "vha_rank": args.vha_rank,
        "sigmoid_gate_fusion": args.sigmoid_gate_fp32,
        "use_dense_mtp": False,
        "mtp_compress_ratios": [-2],
    }
    cfg.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * args.n_layers
    cfg.kv_cache_spec_descs = build_ernie55_kv_cache_spec_descs(
        layer_num=args.n_layers,
        layer_compress_ratios=list(args.compress_ratios),
        fp8_kv=False,
        h_head_dim=args.h_head_dim,
    )
    return cfg


def preview_model_config_from_args(
    args,
    *,
    capture_aux_hidden_layer_ids: Optional[Sequence[int]] = None,
    dspark_target_layer_ids: Optional[Sequence[int]] = None,
    dspark_gamma: int = 0,
    dspark_noise_token_id: int = 5,
    dspark_markov_rank: int = 64,
):
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.ops import HybridAttentionType
    from rtp_llm.test.community.ernie55.fake_kv_cache import TPB

    cfg = ModelConfig()
    cfg.vocab_size = args.vocab_size
    cfg.hidden_size = args.dim
    cfg.num_layers = args.n_layers
    cfg.max_seq_len = args.max_seq_len
    cfg.layernorm_eps = args.norm_eps
    cfg.hc_mult = args.hc_mult
    cfg.hc_sinkhorn_iters = args.hc_sinkhorn_iters
    cfg.hc_eps = args.hc_eps
    cfg.expert_num = args.n_routed_experts
    cfg.moe_k = args.n_activated_experts
    cfg.moe_inter_size = args.moe_inter_dim
    cfg.n_shared_experts = args.n_shared_experts
    cfg.routed_scaling_factor = args.route_scale
    cfg.has_moe_norm = args.norm_topk_prob
    cfg.moe_layer_index = list(range(args.first_k_dense, args.n_layers))
    cfg.is_mtp = args.is_mtp
    cfg.expert_weight_dtype = args.expert_weight_dtype
    if capture_aux_hidden_layer_ids is not None:
        cfg.capture_aux_hidden_layer_ids = list(capture_aux_hidden_layer_ids)
    if dspark_target_layer_ids is not None:
        cfg.dspark_target_layer_ids = list(dspark_target_layer_ids)
    cfg.dspark_noise_token_id = dspark_noise_token_id
    cfg.dspark_markov_rank = dspark_markov_rank
    if dspark_gamma > 0:
        cfg.gen_num_per_cycle = dspark_gamma

    attn = cfg.attn_config
    attn.head_num = args.h_heads
    attn.kv_head_num = 1
    attn.size_per_head = args.h_head_dim
    attn.nope_head_dim = args.h_head_dim - args.h_rope_head_dim
    attn.rope_head_dim = args.h_rope_head_dim
    attn.v_head_dim = args.h_head_dim
    attn.q_lora_rank = args.h_q_lora_rank
    attn.o_groups = args.o_groups
    attn.o_lora_rank = args.o_lora_rank
    attn.sliding_window = args.window_size
    attn.indexer_head_num = args.index_n_heads
    attn.indexer_head_dim = args.index_head_dim
    attn.indexer_topk = args.index_topk
    attn.compress_rope_theta = args.compress_rope_theta
    attn.layer_compress_ratios = list(args.compress_ratios)
    attn.tokens_per_block = TPB
    attn.kernel_tokens_per_block = TPB
    attn.rope_config.base = int(args.rope_theta)
    attn.rope_config.dim = args.h_rope_head_dim
    attn.rope_config.scale = args.rope_factor
    attn.rope_config.factor1 = args.beta_slow
    attn.rope_config.factor2 = args.beta_fast
    attn.rope_config.max_pos = args.original_seq_len

    cfg.ernie55_config = {
        "num_nextn_predict_layers": args.n_mtp_layers,
        "hybrid_mla_num_attention_heads": args.d_heads,
        "hybrid_mla_q_lora_rank": args.d_q_lora_rank,
        "hybrid_mla_kv_lora_rank": args.d_kv_lora_rank,
        "hybrid_mla_qk_nope_head_dim": args.d_qk_nope_head_dim,
        "hybrid_mla_qk_rope_head_dim": args.d_qk_rope_head_dim,
        "hybrid_mla_v_head_dim": args.d_v_head_dim,
        "moe_latent_size": args.moe_latent_size,
        "intermediate_size": args.inter_dim,
        "first_k_dense_replace": args.first_k_dense,
        "activation_situ_beta": args.activation_situ_beta,
        "activation_situ_linear_beta": args.activation_situ_linear_beta,
        "vha_rank": args.vha_rank,
        "sigmoid_gate_fusion": args.sigmoid_gate_fp32,
        "use_dense_mtp": False,
        "mtp_compress_ratios": [],
        "expert_weight_dtype": args.expert_weight_dtype,
        "has_compressor": args.has_compressor,
        "has_flashindexer": args.has_flashindexer,
        "flashindexer_topk_heads": args.flashindexer_topk_heads,
        "use_plain_rope": args.use_plain_rope,
    }
    cfg.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * args.n_layers
    return cfg


HC_KEYS = {
    "attn": (
        W.ernie_hc_attn_mapping,
        W.ernie_hc_attn_alpha_pre,
        W.ernie_hc_attn_alpha_post,
        W.ernie_hc_attn_alpha_res,
        W.ernie_hc_attn_bias,
    ),
    "ffn": (
        W.ernie_hc_ffn_mapping,
        W.ernie_hc_ffn_alpha_pre,
        W.ernie_hc_ffn_alpha_post,
        W.ernie_hc_ffn_alpha_res,
        W.ernie_hc_ffn_bias,
    ),
}


def build_hc_weights(args, seed: int, device: torch.device) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n, c = args.hc_mult, args.dim
    width, out_dim = n * c, n * n + 2 * n
    lw: Dict[str, torch.Tensor] = {}
    for idx, tag in enumerate(("attn", "ffn")):
        k_map, k_apre, k_apost, k_ares, k_bias = HC_KEYS[tag]
        gt = torch.Generator(device="cpu").manual_seed(seed + 1 + idx * 13)
        lw[k_map] = (torch.randn(width, out_dim, generator=gt) * 0.02).to(device)
        lw[k_apre] = torch.tensor([0.2], device=device)
        lw[k_apost] = torch.tensor([0.1], device=device)
        lw[k_ares] = torch.tensor([0.2], device=device)
        bias = torch.randn(out_dim, generator=g) * 0.05
        bias[n : 2 * n] -= 2.2
        lw[k_bias] = bias.to(device)
    return lw


def build_h_attn_weights(
    args, seed: int, device: torch.device, *, with_compressor: bool
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    c, H, D, ql, go = (
        args.dim,
        args.h_heads,
        args.h_head_dim,
        args.h_q_lora_rank,
        args.o_groups * args.o_lora_rank,
    )
    lw: Dict[str, torch.Tensor] = {}
    specs = [
        (W.ernie_attn_q_down_w, W.ernie_attn_q_down_s, ql, c, None),
        (W.ernie_attn_q_up_w, W.ernie_attn_q_up_s, H * D, ql, None),
        (W.ernie_attn_kv_w, W.ernie_attn_kv_s, D, c, None),
        (W.ernie_attn_gate_w, W.ernie_attn_gate_s, go, ql, 0.12 / math.sqrt(ql)),
        (
            W.ernie_attn_ogroup_w,
            W.ernie_attn_ogroup_s,
            go,
            (H // args.o_groups) * D,
            None,
        ),
        (W.ernie_attn_o_w, W.ernie_attn_o_s, c, go, None),
    ]
    for idx, (wk, sk, o, i, st) in enumerate(specs):
        lw[wk], lw[sk] = mk_fp8(o, i, seed + 10 + idx, device, std=st, low_rank=False)
    lw[W.ernie_attn_q_norm] = torch.ones(ql, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_kv_norm] = torch.full(
        (D,), 0.55, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_attn_sink] = (torch.randn(H, generator=g) * 0.2).to(device)
    lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    if with_compressor:
        lw[W.ernie_compressor_wkv] = (torch.randn(D, c, generator=g) / math.sqrt(c)).to(
            device=device, dtype=torch.bfloat16
        )
        lw[W.ernie_compressor_wgate] = (
            torch.randn(D, c, generator=g) / math.sqrt(c)
        ).to(device=device, dtype=torch.bfloat16)
        lw[W.ernie_compressor_norm] = torch.full(
            (D,), 0.55, dtype=torch.bfloat16, device=device
        )
        lw[W.ernie_compressor_ape] = (torch.randn(128, D, generator=g) * 0.05).to(
            device
        )
    return lw


def build_d_attn_weights(
    args, seed: int, device: torch.device, *, with_flashindexer: bool
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    c, H, nope, rope, v_dim, kv_lora, ql = (
        args.dim,
        args.d_heads,
        args.d_qk_nope_head_dim,
        args.d_qk_rope_head_dim,
        args.d_v_head_dim,
        args.d_kv_lora_rank,
        args.d_q_lora_rank,
    )
    lw: Dict[str, torch.Tensor] = {}
    specs = [
        (W.ernie_attn_q_a_w, W.ernie_attn_q_a_s, ql, c),
        (W.ernie_attn_q_b_w, W.ernie_attn_q_b_s, H * (nope + rope), ql),
        (W.ernie_attn_kv_a_w, W.ernie_attn_kv_a_s, kv_lora + rope, c),
        (W.ernie_attn_kv_b_w, W.ernie_attn_kv_b_s, H * (nope + v_dim), kv_lora),
        (W.ernie_attn_gate_w, W.ernie_attn_gate_s, H * v_dim, ql),
        (W.ernie_attn_o_w, W.ernie_attn_o_s, c, H * v_dim),
        (
            W.ernie_indexer_wq_b_w,
            W.ernie_indexer_wq_b_s,
            args.index_n_heads * args.index_head_dim,
            ql,
        ),
    ]
    for idx, (wk, sk, o, i) in enumerate(specs):
        lw[wk], lw[sk] = mk_fp8(o, i, seed + 100 + idx, device, low_rank=False)
    lw[W.ernie_attn_qa_norm] = torch.ones(ql, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_kva_norm] = torch.ones(kv_lora, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_softmax_offset] = (torch.randn(H, generator=g) * 0.2).to(device)
    lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_wk] = (
        torch.randn(args.index_head_dim, c, generator=g) / math.sqrt(c)
    ).to(device=device, dtype=torch.bfloat16)
    lw[W.ernie_indexer_k_norm_w] = torch.ones(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_k_norm_b] = torch.zeros(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_weights_proj_w] = (
        torch.randn(args.index_n_heads, c, generator=g) / math.sqrt(c)
    ).to(device=device, dtype=torch.bfloat16)
    if with_flashindexer:
        lw[W.ernie_indexer_gate_w] = (
            torch.randn(args.index_n_heads, c, generator=g) / math.sqrt(c)
        ).to(device=device, dtype=torch.bfloat16)
        lw[W.ernie_indexer_gate_bias] = (
            torch.randn(args.index_n_heads, generator=g) * 0.1
        ).to(device=device, dtype=torch.bfloat16)
    return lw


def build_mxfp4_moe_weights(
    args, seed: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    E, dim, latent, inter = (
        args.n_routed_experts,
        args.dim,
        args.moe_latent_size,
        args.moe_inter_dim,
    )
    lw: Dict[str, torch.Tensor] = {}
    lw[W.ernie_router_w] = (torch.randn(E, dim, generator=g) / math.sqrt(dim)).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_router_w1] = (torch.randn(E, dim, generator=g) / math.sqrt(dim)).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_router_bias] = torch.linspace(-0.3, 0.3, E, device=device)
    lw[W.ernie_router_rho] = torch.full((E,), 2.5, dtype=torch.float32, device=device)
    lw[W.ernie_moe_fc1_latent_w], lw[W.ernie_moe_fc1_latent_s] = mk_fp8(
        latent, dim, seed + 30, device, low_rank=False
    )
    lw[W.ernie_moe_fc2_latent_w], lw[W.ernie_moe_fc2_latent_s] = mk_fp8(
        dim, latent, seed + 31, device, low_rank=False
    )
    lw[W.ernie_moe_latent_norm] = torch.ones(
        latent, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_routed_w1_w], lw[W.ernie_routed_w1_s] = mk_mxfp4_expert_stack(
        E, inter, latent, seed + 100, device
    )
    lw[W.ernie_routed_w3_w], lw[W.ernie_routed_w3_s] = mk_mxfp4_expert_stack(
        E, inter, latent, seed + 200, device
    )
    lw[W.ernie_routed_w2_w], lw[W.ernie_routed_w2_s] = mk_mxfp4_expert_stack(
        E, latent, inter, seed + 300, device
    )
    lw[W.ernie_shared_w1_w], lw[W.ernie_shared_w1_s] = mk_fp8(
        inter, dim, seed + 400, device, low_rank=False
    )
    lw[W.ernie_shared_w3_w], lw[W.ernie_shared_w3_s] = mk_fp8(
        inter, dim, seed + 401, device, low_rank=False
    )
    lw[W.ernie_shared_w2_w], lw[W.ernie_shared_w2_s] = mk_fp8(
        dim, inter, seed + 402, device, low_rank=False
    )
    return lw


def build_preview_layer_weights(
    args, *, is_h: bool, is_dense: bool, seed: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    lw = build_hc_weights(args, seed + 1, device)
    lw[W.pre_ln_gamma] = torch.ones(args.dim, dtype=torch.bfloat16, device=device)
    lw[W.post_ln_gamma] = torch.ones(args.dim, dtype=torch.bfloat16, device=device)
    if is_h:
        lw.update(
            build_h_attn_weights(
                args, seed + 10, device, with_compressor=args.has_compressor
            )
        )
    else:
        lw.update(
            build_d_attn_weights(
                args, seed + 10, device, with_flashindexer=args.has_flashindexer
            )
        )
    if is_dense:
        lw[W.ernie_ffn_w1_w], lw[W.ernie_ffn_w1_s] = mk_fp8(
            args.inter_dim, args.dim, seed + 50, device, low_rank=False
        )
        lw[W.ernie_ffn_w3_w], lw[W.ernie_ffn_w3_s] = mk_fp8(
            args.inter_dim, args.dim, seed + 51, device, low_rank=False
        )
        lw[W.ernie_ffn_w2_w], lw[W.ernie_ffn_w2_s] = mk_fp8(
            args.dim, args.inter_dim, seed + 52, device, low_rank=False
        )
    else:
        lw.update(build_mxfp4_moe_weights(args, seed + 60, device))
    return lw


def build_layer_weights(
    args,
    is_h_dense: bool,
    seed: int,
    device: torch.device,
    *,
    jitter_attn_norm: bool = True,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n, c = args.hc_mult, args.dim
    lw = build_hc_weights(args, seed, device)
    # Advance bias randomness consistently with legacy builder ordering.
    for _ in ("attn", "ffn"):
        _ = torch.randn(n * n + 2 * n, generator=g)
    for k in (W.pre_ln_gamma, W.post_ln_gamma):
        lw[k] = (
            torch.full((c,), 1.18, dtype=torch.bfloat16)
            + 0.05 * torch.randn(c, generator=g).to(torch.bfloat16)
        ).to(device)

    if is_h_dense:
        H, D, ql, go = (
            args.h_heads,
            args.h_head_dim,
            args.h_q_lora_rank,
            args.o_groups * args.o_lora_rank,
        )
        fp8_specs = [
            (W.ernie_attn_q_down_w, W.ernie_attn_q_down_s, ql, c, None),
            (W.ernie_attn_q_up_w, W.ernie_attn_q_up_s, H * D, ql, None),
            (W.ernie_attn_kv_w, W.ernie_attn_kv_s, D, c, None),
            (W.ernie_attn_gate_w, W.ernie_attn_gate_s, go, ql, 0.12 / math.sqrt(ql)),
            (
                W.ernie_attn_ogroup_w,
                W.ernie_attn_ogroup_s,
                go,
                (H // args.o_groups) * D,
                None,
            ),
            (W.ernie_attn_o_w, W.ernie_attn_o_s, c, go, None),
            (W.ernie_ffn_w1_w, W.ernie_ffn_w1_s, args.inter_dim, c, None),
            (W.ernie_ffn_w3_w, W.ernie_ffn_w3_s, args.inter_dim, c, None),
            (W.ernie_ffn_w2_w, W.ernie_ffn_w2_s, c, args.inter_dim, None),
        ]
        for idx, (wk, sk, o, i, st) in enumerate(fp8_specs):
            lw[wk], lw[sk] = mk_fp8(o, i, seed + 10 + idx, device, std=st)
        if jitter_attn_norm:
            lw[W.ernie_attn_q_norm] = (
                torch.full((ql,), 1.18, dtype=torch.bfloat16)
                + 0.05 * torch.randn(ql, generator=g).to(torch.bfloat16)
            ).to(device)
            lw[W.ernie_attn_kv_norm] = (
                torch.full((D,), 0.55, dtype=torch.bfloat16)
                + 0.02 * torch.randn(D, generator=g).to(torch.bfloat16)
            ).to(device)
        else:
            lw[W.ernie_attn_q_norm] = torch.full(
                (ql,), 1.18, dtype=torch.bfloat16, device=device
            )
            lw[W.ernie_attn_kv_norm] = torch.full(
                (D,), 0.55, dtype=torch.bfloat16, device=device
            )
        lw[W.ernie_attn_sink] = (torch.randn(H, generator=g) * 0.2).to(device)
        lw[W.ernie_compressor_wkv] = (torch.randn(D, c, generator=g) / math.sqrt(c)).to(
            device=device, dtype=torch.bfloat16
        )
        lw[W.ernie_compressor_wgate] = (
            torch.randn(D, c, generator=g) / math.sqrt(c)
        ).to(device=device, dtype=torch.bfloat16)
        lw[W.ernie_compressor_norm] = torch.full(
            (D,), 0.55, dtype=torch.bfloat16, device=device
        )
        lw[W.ernie_compressor_ape] = (torch.randn(128, D, generator=g) * 0.05).to(
            device
        )
        lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
            device=device, dtype=torch.bfloat16
        )
        lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
            device=device, dtype=torch.bfloat16
        )
        return lw

    H, nope, rope, v = (
        args.d_heads,
        args.d_qk_nope_head_dim,
        args.d_qk_rope_head_dim,
        args.d_v_head_dim,
    )
    C, ql, E = args.d_kv_lora_rank, args.d_q_lora_rank, args.n_routed_experts
    fp8_specs = [
        (W.ernie_attn_q_a_w, W.ernie_attn_q_a_s, ql, c, None),
        (W.ernie_attn_q_b_w, W.ernie_attn_q_b_s, H * (nope + rope), ql, None),
        (W.ernie_attn_kv_a_w, W.ernie_attn_kv_a_s, C + rope, c, None),
        (W.ernie_attn_kv_b_w, W.ernie_attn_kv_b_s, H * (nope + v), C, None),
        (W.ernie_attn_gate_w, W.ernie_attn_gate_s, H * v, ql, 0.12 / math.sqrt(ql)),
        (W.ernie_attn_o_w, W.ernie_attn_o_s, c, H * v, None),
        (
            W.ernie_indexer_wq_b_w,
            W.ernie_indexer_wq_b_s,
            args.index_n_heads * args.index_head_dim,
            ql,
            None,
        ),
        (
            W.ernie_moe_fc1_latent_w,
            W.ernie_moe_fc1_latent_s,
            args.moe_latent_size,
            c,
            None,
        ),
        (
            W.ernie_moe_fc2_latent_w,
            W.ernie_moe_fc2_latent_s,
            c,
            args.moe_latent_size,
            None,
        ),
        (W.ernie_shared_w1_w, W.ernie_shared_w1_s, args.moe_inter_dim, c, None),
        (W.ernie_shared_w3_w, W.ernie_shared_w3_s, args.moe_inter_dim, c, None),
        (W.ernie_shared_w2_w, W.ernie_shared_w2_s, c, args.moe_inter_dim, None),
    ]
    for idx, (wk, sk, o, i, st) in enumerate(fp8_specs):
        lw[wk], lw[sk] = mk_fp8(o, i, seed + 20 + idx, device, std=st)
    for idx, (wk, sk, o, i) in enumerate(
        (
            (
                W.ernie_routed_w1_w,
                W.ernie_routed_w1_s,
                args.moe_inter_dim,
                args.moe_latent_size,
            ),
            (
                W.ernie_routed_w3_w,
                W.ernie_routed_w3_s,
                args.moe_inter_dim,
                args.moe_latent_size,
            ),
            (
                W.ernie_routed_w2_w,
                W.ernie_routed_w2_s,
                args.moe_latent_size,
                args.moe_inter_dim,
            ),
        )
    ):
        ge = torch.Generator(device="cpu").manual_seed(seed + 100 * (idx + 1))
        lw[wk], lw[sk] = quant_fp8(
            torch.randn(E, o, i, generator=ge) / math.sqrt(i), device
        )
    lw[W.ernie_attn_qa_norm] = torch.full(
        (ql,), 1.18, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_attn_kva_norm] = torch.full(
        (C,), 0.55, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_attn_softmax_offset] = (torch.randn(H, generator=g) * 0.2).to(device)
    lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.04).to(
        device=device, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_wk] = (
        torch.randn(args.index_head_dim, c, generator=g) / math.sqrt(c)
    ).to(device=device, dtype=torch.bfloat16)
    lw[W.ernie_indexer_k_norm_w] = torch.ones(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_k_norm_b] = torch.zeros(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_weights_proj_w] = (
        (torch.randn(args.index_n_heads, c, generator=g) + 1.0) * (0.5 / math.sqrt(c))
    ).to(device=device, dtype=torch.bfloat16)
    rstd = 0.05 / math.sqrt(c)
    lw[W.ernie_router_w] = (
        torch.randn(E, c, generator=g).to(torch.bfloat16).float().to(device) * rstd
    )
    lw[W.ernie_router_w1] = (
        torch.randn(E, c, generator=g).to(torch.bfloat16).float().to(device) * rstd
    )
    lw[W.ernie_router_bias] = torch.linspace(-3.0, 3.0, E, device=device)
    lw[W.ernie_router_rho] = torch.full((E,), 2.5, device=device)
    lw[W.ernie_moe_latent_norm] = torch.ones(
        args.moe_latent_size, dtype=torch.bfloat16, device=device
    )
    return lw


def build_full_model_weights(
    device: torch.device, max_seq_len: int = 4096
) -> Tuple[object, SimpleNamespace, object, SimpleNamespace]:
    t_args = full_args(False, max_seq_len)
    m_args = full_args(True, max_seq_len)
    g = torch.Generator(device="cpu").manual_seed(2026)
    n, c = t_args.hc_mult, t_args.dim
    gw_t = {
        W.embedding: (torch.randn(t_args.vocab_size, c, generator=g) * 1.15).to(
            device=device, dtype=torch.bfloat16
        ),
        W.lm_head: (torch.randn(t_args.vocab_size, c, generator=g) * 0.15).to(
            device=device, dtype=torch.bfloat16
        ),
        W.final_ln_gamma: torch.ones(c, dtype=torch.bfloat16, device=device),
        W.ernie_hc_head_fn: (torch.randn(n * c, n, generator=g) * 0.02).to(device),
        W.ernie_hc_head_base: torch.zeros(n, device=device),
        W.ernie_hc_head_scale: torch.tensor([0.5], device=device),
        W.ernie_multimax_ranges: torch.tensor(
            [14.875, 15.8125, 8.75, 0.3046875], dtype=torch.bfloat16, device=device
        ),
        W.ernie_multimax_ts: torch.tensor(
            [-0.095703125, 0.470703125, -0.15625, -0.01531982421875],
            dtype=torch.bfloat16,
            device=device,
        ),
    }
    t_mw = SimpleNamespace(
        global_weights=gw_t,
        weights=[
            build_layer_weights(t_args, True, 500, device),
            build_layer_weights(t_args, False, 900, device),
        ],
    )
    e_w, e_s = mk_fp8(c, c, 1300, device)
    h_w, h_s = mk_fp8(c, c, 1301, device)
    gw_m = {
        **gw_t,
        W.ernie_mtp_enorm: torch.ones(c, dtype=torch.bfloat16, device=device),
        W.ernie_mtp_hnorm: torch.ones(c, dtype=torch.bfloat16, device=device),
        W.ernie_mtp_shared_head_norm: torch.ones(
            c, dtype=torch.bfloat16, device=device
        ),
        W.ernie_mtp_e_proj_w: e_w,
        W.ernie_mtp_e_proj_s: e_s,
        W.ernie_mtp_h_proj_w: h_w,
        W.ernie_mtp_h_proj_s: h_s,
        W.ernie_mtp_hc_head_fn: (torch.randn(n * c, n, generator=g) * 0.02).to(device),
        W.ernie_mtp_hc_head_base: torch.zeros(n, device=device),
        W.ernie_mtp_hc_head_scale: torch.tensor([0.5], device=device),
    }
    m_mw = SimpleNamespace(
        global_weights=gw_m, weights=[build_layer_weights(m_args, False, 1500, device)]
    )
    return t_args, t_mw, m_args, m_mw


def _build_synth_hc_weights(
    args, seed: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n, c = args.hc_mult, args.dim
    width = n * c
    out_dim = n * n + 2 * n
    lw: Dict[str, torch.Tensor] = {}
    for k_map, k_pre, k_post, k_res, k_bias in (
        HC_KEYS["attn"],
        HC_KEYS["ffn"],
    ):
        lw[k_map] = (
            torch.randn(width, out_dim, generator=g, dtype=torch.float32) * 0.05
        ).to(device)
        lw[k_pre] = torch.tensor([0.2], dtype=torch.float32, device=device)
        lw[k_post] = torch.tensor([0.2], dtype=torch.float32, device=device)
        lw[k_res] = torch.tensor([0.2], dtype=torch.float32, device=device)
        lw[k_bias] = (torch.randn(out_dim, generator=g, dtype=torch.float32) * 0.1).to(
            device
        )
    return lw


def _build_synth_h_dense_layer(
    args, seed: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H, D = args.h_heads, args.h_head_dim
    q_lora = args.h_q_lora_rank
    lw = _build_synth_hc_weights(args, seed + 1, device)
    lw[W.pre_ln_gamma] = (
        torch.ones(args.dim, dtype=torch.bfloat16)
        + 0.1 * torch.randn(args.dim, generator=g).to(torch.bfloat16)
    ).to(device)
    lw[W.post_ln_gamma] = (
        torch.ones(args.dim, dtype=torch.bfloat16)
        + 0.1 * torch.randn(args.dim, generator=g).to(torch.bfloat16)
    ).to(device)
    lw[W.ernie_attn_q_down_w], lw[W.ernie_attn_q_down_s] = mk_fp8_pair(
        q_lora, args.dim, seed + 10, device
    )
    lw[W.ernie_attn_q_up_w], lw[W.ernie_attn_q_up_s] = mk_fp8_pair(
        H * D, q_lora, seed + 11, device
    )
    lw[W.ernie_attn_kv_w], lw[W.ernie_attn_kv_s] = mk_fp8_pair(
        D, args.dim, seed + 12, device
    )
    lw[W.ernie_attn_q_norm] = torch.ones(q_lora, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_kv_norm] = torch.ones(D, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_sink] = (torch.randn(H, generator=g, dtype=torch.float32) * 0.2).to(
        device
    )
    lw[W.ernie_compressor_wkv] = (torch.randn(D, args.dim, generator=g) * 0.08).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_compressor_wgate] = (torch.randn(D, args.dim, generator=g) * 0.08).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_compressor_norm] = torch.ones(D, dtype=torch.bfloat16, device=device)
    lw[W.ernie_compressor_ape] = (
        torch.randn(128, D, generator=g, dtype=torch.float32) * 0.05
    ).to(device)
    lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = mk_fp8_pair(
        args.o_groups * args.o_lora_rank, q_lora, seed + 13, device
    )
    lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.05).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.05).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_attn_ogroup_w], lw[W.ernie_attn_ogroup_s] = mk_fp8_pair(
        args.o_groups * args.o_lora_rank, (H // args.o_groups) * D, seed + 14, device
    )
    lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = mk_fp8_pair(
        args.dim, args.o_groups * args.o_lora_rank, seed + 15, device
    )
    lw[W.ernie_ffn_w1_w], lw[W.ernie_ffn_w1_s] = mk_fp8_pair(
        args.inter_dim, args.dim, seed + 16, device
    )
    lw[W.ernie_ffn_w3_w], lw[W.ernie_ffn_w3_s] = mk_fp8_pair(
        args.inter_dim, args.dim, seed + 17, device
    )
    lw[W.ernie_ffn_w2_w], lw[W.ernie_ffn_w2_s] = mk_fp8_pair(
        args.dim, args.inter_dim, seed + 18, device
    )
    return lw


def _build_synth_d_moe_layer(
    args, seed: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H = args.d_heads
    nope = args.d_qk_nope_head_dim
    rope = args.d_qk_rope_head_dim
    v = args.d_v_head_dim
    C = args.d_kv_lora_rank
    q_lora = args.d_q_lora_rank
    E = args.n_routed_experts
    lw = _build_synth_hc_weights(args, seed + 1, device)
    lw[W.pre_ln_gamma] = (
        torch.ones(args.dim, dtype=torch.bfloat16)
        + 0.1 * torch.randn(args.dim, generator=g).to(torch.bfloat16)
    ).to(device)
    lw[W.post_ln_gamma] = (
        torch.ones(args.dim, dtype=torch.bfloat16)
        + 0.1 * torch.randn(args.dim, generator=g).to(torch.bfloat16)
    ).to(device)
    lw[W.ernie_attn_q_a_w], lw[W.ernie_attn_q_a_s] = mk_fp8_pair(
        q_lora, args.dim, seed + 20, device
    )
    lw[W.ernie_attn_q_b_w], lw[W.ernie_attn_q_b_s] = mk_fp8_pair(
        H * (nope + rope), q_lora, seed + 21, device
    )
    lw[W.ernie_attn_qa_norm] = torch.ones(q_lora, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_kv_a_w], lw[W.ernie_attn_kv_a_s] = mk_fp8_pair(
        C + rope, args.dim, seed + 22, device
    )
    lw[W.ernie_attn_kva_norm] = torch.ones(C, dtype=torch.bfloat16, device=device)
    lw[W.ernie_attn_kv_b_w], lw[W.ernie_attn_kv_b_s] = mk_fp8_pair(
        H * (nope + v), C, seed + 23, device
    )
    lw[W.ernie_attn_softmax_offset] = (
        torch.randn(H, generator=g, dtype=torch.float32) * 0.2
    ).to(device)
    lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = mk_fp8_pair(
        H * v, q_lora, seed + 24, device
    )
    lw[W.ernie_vha_u] = (torch.randn(H, args.vha_rank, generator=g) * 0.05).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_vha_v] = (torch.randn(H, args.vha_rank, generator=g) * 0.05).to(
        dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = mk_fp8_pair(
        args.dim, H * v, seed + 25, device
    )
    lw[W.ernie_indexer_wq_b_w], lw[W.ernie_indexer_wq_b_s] = mk_fp8_pair(
        args.index_n_heads * args.index_head_dim, q_lora, seed + 26, device
    )
    lw[W.ernie_indexer_wk] = (
        torch.randn(args.index_head_dim, args.dim, generator=g) * 0.08
    ).to(dtype=torch.bfloat16, device=device)
    lw[W.ernie_indexer_k_norm_w] = torch.ones(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_k_norm_b] = torch.zeros(
        args.index_head_dim, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_indexer_weights_proj_w] = (
        torch.randn(args.index_n_heads, args.dim, generator=g) * 0.08
    ).to(dtype=torch.bfloat16, device=device)

    lw[W.ernie_router_w] = (
        torch.randn(E, args.dim, generator=g).to(torch.bfloat16).float().to(device)
    )
    lw[W.ernie_router_w1] = (
        torch.randn(E, args.dim, generator=g).to(torch.bfloat16).float().to(device)
    )
    lw[W.ernie_router_bias] = torch.linspace(-0.4, 0.4, E, device=device)
    lw[W.ernie_router_rho] = torch.full((E,), 2.5, dtype=torch.float32, device=device)
    lw[W.ernie_moe_fc1_latent_w], lw[W.ernie_moe_fc1_latent_s] = mk_fp8_pair(
        args.moe_latent_size, args.dim, seed + 30, device
    )
    lw[W.ernie_moe_fc2_latent_w], lw[W.ernie_moe_fc2_latent_s] = mk_fp8_pair(
        args.dim, args.moe_latent_size, seed + 31, device
    )
    lw[W.ernie_moe_latent_norm] = torch.ones(
        args.moe_latent_size, dtype=torch.bfloat16, device=device
    )
    lw[W.ernie_routed_w1_w], lw[W.ernie_routed_w1_s] = mk_expert_stack(
        E, args.moe_inter_dim, args.moe_latent_size, seed + 100, device
    )
    lw[W.ernie_routed_w3_w], lw[W.ernie_routed_w3_s] = mk_expert_stack(
        E, args.moe_inter_dim, args.moe_latent_size, seed + 200, device
    )
    lw[W.ernie_routed_w2_w], lw[W.ernie_routed_w2_s] = mk_expert_stack(
        E, args.moe_latent_size, args.moe_inter_dim, seed + 300, device
    )
    lw[W.ernie_shared_w1_w], lw[W.ernie_shared_w1_s] = mk_fp8_pair(
        args.moe_inter_dim, args.dim, seed + 400, device
    )
    lw[W.ernie_shared_w3_w], lw[W.ernie_shared_w3_s] = mk_fp8_pair(
        args.moe_inter_dim, args.dim, seed + 401, device
    )
    lw[W.ernie_shared_w2_w], lw[W.ernie_shared_w2_s] = mk_fp8_pair(
        args.dim, args.moe_inter_dim, seed + 402, device
    )
    return lw


def build_synth_pair(device: torch.device):
    """Build synthetic target + MTP ``(target_args, target_mw, mtp_args, mtp_mw)``."""
    t_args = synth_args(is_mtp=False)
    m_args = synth_args(is_mtp=True)
    g = torch.Generator().manual_seed(77)
    n, c = t_args.hc_mult, t_args.dim
    embed = (torch.randn(t_args.vocab_size, c, generator=g) * 0.2).to(
        dtype=torch.bfloat16, device=device
    )
    lm_head = (torch.randn(t_args.vocab_size, c, generator=g) * 0.25).to(
        dtype=torch.bfloat16, device=device
    )
    ranges = torch.tensor(
        [14.875, 15.8125, 8.75, 0.3046875], dtype=torch.bfloat16, device=device
    )
    ts = torch.tensor(
        [-0.095703125, 0.470703125, -0.15625, -0.01531982421875],
        dtype=torch.bfloat16,
        device=device,
    )
    gw_target = {
        W.embedding: embed,
        W.lm_head: lm_head,
        W.final_ln_gamma: (
            torch.ones(c, dtype=torch.bfloat16)
            + 0.05 * torch.randn(c, generator=g).to(torch.bfloat16)
        ).to(device),
        W.ernie_hc_head_fn: (
            torch.randn(n * c, n, generator=g, dtype=torch.float32) * 0.05
        ).to(device),
        W.ernie_hc_head_base: torch.zeros(n, dtype=torch.float32, device=device),
        W.ernie_hc_head_scale: torch.tensor([0.5], dtype=torch.float32, device=device),
        W.ernie_multimax_ranges: ranges,
        W.ernie_multimax_ts: ts,
    }
    lw0 = _build_synth_h_dense_layer(t_args, 500, device)
    lw1 = _build_synth_d_moe_layer(t_args, 900, device)
    target_mw = SimpleNamespace(global_weights=gw_target, weights=[lw0, lw1])

    e_w, e_s = mk_fp8_pair(c, c, 1300, device)
    h_w, h_s = mk_fp8_pair(c, c, 1301, device)
    gw_mtp = dict(gw_target)
    gw_mtp.update(
        {
            W.ernie_mtp_enorm: (
                torch.ones(c, dtype=torch.bfloat16)
                + 0.08 * torch.randn(c, generator=g).to(torch.bfloat16)
            ).to(device),
            W.ernie_mtp_hnorm: (
                torch.ones(c, dtype=torch.bfloat16)
                + 0.08 * torch.randn(c, generator=g).to(torch.bfloat16)
            ).to(device),
            W.ernie_mtp_shared_head_norm: (
                torch.ones(c, dtype=torch.bfloat16)
                + 0.08 * torch.randn(c, generator=g).to(torch.bfloat16)
            ).to(device),
            W.ernie_mtp_e_proj_w: e_w,
            W.ernie_mtp_e_proj_s: e_s,
            W.ernie_mtp_h_proj_w: h_w,
            W.ernie_mtp_h_proj_s: h_s,
            W.ernie_mtp_hc_head_fn: (
                torch.randn(n * c, n, generator=g, dtype=torch.float32) * 0.05
            ).to(device),
            W.ernie_mtp_hc_head_base: torch.zeros(
                n, dtype=torch.float32, device=device
            ),
            W.ernie_mtp_hc_head_scale: torch.tensor(
                [0.5], dtype=torch.float32, device=device
            ),
        }
    )
    mtp_lw0 = _build_synth_d_moe_layer(m_args, 1500, device)
    mtp_mw = SimpleNamespace(global_weights=gw_mtp, weights=[mtp_lw0])
    return t_args, target_mw, m_args, mtp_mw


def dequant_fp8_2d_to_fp32(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    scale_rows = s.repeat_interleave(128, dim=0)[:n]
    scale_cols = scale_rows.repeat_interleave(128, dim=1)[:, :k]
    return (w.to(torch.float32) * scale_cols).to(torch.bfloat16).to(torch.float32)


FP8_2D_PAIRS = (
    (W.ernie_mtp_e_proj_w, W.ernie_mtp_e_proj_s),
    (W.ernie_mtp_h_proj_w, W.ernie_mtp_h_proj_s),
    (W.ernie_attn_q_down_w, W.ernie_attn_q_down_s),
    (W.ernie_attn_q_up_w, W.ernie_attn_q_up_s),
    (W.ernie_attn_kv_w, W.ernie_attn_kv_s),
    (W.ernie_attn_gate_w, W.ernie_attn_gate_s),
    (W.ernie_attn_ogroup_w, W.ernie_attn_ogroup_s),
    (W.ernie_attn_o_w, W.ernie_attn_o_s),
    (W.ernie_ffn_w1_w, W.ernie_ffn_w1_s),
    (W.ernie_ffn_w3_w, W.ernie_ffn_w3_s),
    (W.ernie_ffn_w2_w, W.ernie_ffn_w2_s),
    (W.ernie_attn_q_a_w, W.ernie_attn_q_a_s),
    (W.ernie_attn_q_b_w, W.ernie_attn_q_b_s),
    (W.ernie_attn_kv_a_w, W.ernie_attn_kv_a_s),
    (W.ernie_attn_kv_b_w, W.ernie_attn_kv_b_s),
    (W.ernie_indexer_wq_b_w, W.ernie_indexer_wq_b_s),
    (W.ernie_moe_fc1_latent_w, W.ernie_moe_fc1_latent_s),
    (W.ernie_moe_fc2_latent_w, W.ernie_moe_fc2_latent_s),
    (W.ernie_shared_w1_w, W.ernie_shared_w1_s),
    (W.ernie_shared_w3_w, W.ernie_shared_w3_s),
    (W.ernie_shared_w2_w, W.ernie_shared_w2_s),
)


# ---------------------------------------------------------------------------
# Spec-Verify Paging & Attention Inputs Device Proxy Helpers
# ---------------------------------------------------------------------------


def ensure_spec_verify(req, seq_len: int, q_len: int) -> None:
    from rtp_llm.test.community.ernie55.fake_kv_cache import ACTIVE_TAIL_BLOCKS, TPB

    seq_slots = (max(seq_len, 1) + TPB - 1) // TPB
    total_slots = (seq_len + q_len + TPB - 1) // TPB
    for tag, row in req.tables.items():
        while len(row) < total_slots:
            row.append(req.cache.alloc(tag))
        tail = ACTIVE_TAIL_BLOCKS[tag] if tag in ACTIVE_TAIL_BLOCKS else None
        if tail is not None:
            keep_from = max(0, seq_slots - tail)
            for k in range(keep_from):
                row[k] = 0
            for k in range(keep_from, total_slots):
                if row[k] == 0:
                    row[k] = req.cache.alloc(tag)


def commit_spec_verify(req, accepted_seq_len: int) -> None:
    from rtp_llm.test.community.ernie55.fake_kv_cache import ACTIVE_TAIL_BLOCKS, TPB

    accepted_slots = (max(accepted_seq_len, 1) + TPB - 1) // TPB
    for tag, row in req.tables.items():
        tail = ACTIVE_TAIL_BLOCKS[tag] if tag in ACTIVE_TAIL_BLOCKS else None
        if tail is not None:
            for k in range(max(0, accepted_slots - tail)):
                row[k] = 0


_UNSET = object()


class PyAttentionInputsDeviceProxy:
    """Wraps C++ ``PyAttentionInputs`` so tests can populate read-only device length properties."""

    def __init__(
        self,
        base,
        *,
        input_lengths_device: Optional[torch.Tensor] = None,
        prefix_lengths_device: Optional[torch.Tensor] = None,
    ) -> None:
        self._base = base
        self._il_dev = input_lengths_device
        self._pl_dev = prefix_lengths_device
        self._cache_store_inputs = _UNSET
        try:
            self.cu_kv_seqlens = base.cu_kv_seqlens
        except AttributeError:
            self.cu_kv_seqlens = None
        try:
            self.decode_cu_seqlens_d = base.decode_cu_seqlens_d
        except AttributeError:
            self.decode_cu_seqlens_d = None

    @property
    def input_lengths_device(self) -> torch.Tensor:
        return (
            self._il_dev
            if self._il_dev is not None
            else self._base.input_lengths_device
        )

    @property
    def prefix_lengths_device(self) -> torch.Tensor:
        return (
            self._pl_dev
            if self._pl_dev is not None
            else self._base.prefix_lengths_device
        )

    @property
    def cache_store_inputs(self):
        if self._cache_store_inputs is not _UNSET:
            return self._cache_store_inputs
        try:
            return self._base.cache_store_inputs
        except AttributeError:
            return None

    @cache_store_inputs.setter
    def cache_store_inputs(self, value) -> None:
        self._cache_store_inputs = value

    @property
    def cache_store_writer(self):
        return self._base.cache_store_writer

    @property
    def combo_position_ids(self) -> torch.Tensor:
        return self._base.combo_position_ids

    @combo_position_ids.setter
    def combo_position_ids(self, value: torch.Tensor) -> None:
        self._base.combo_position_ids = value

    @property
    def context_parallel_info(self):
        try:
            return self._base.context_parallel_info
        except AttributeError:
            return None

    @context_parallel_info.setter
    def context_parallel_info(self, value) -> None:
        self._base.context_parallel_info = value

    @property
    def context_total_kv_length(self) -> int:
        return self._base.context_total_kv_length

    @context_total_kv_length.setter
    def context_total_kv_length(self, value: int) -> None:
        self._base.context_total_kv_length = value

    @property
    def cu_kv_seqlens_device(self) -> torch.Tensor:
        return self._base.cu_kv_seqlens_device

    @cu_kv_seqlens_device.setter
    def cu_kv_seqlens_device(self, value: torch.Tensor) -> None:
        self._base.cu_kv_seqlens_device = value

    @property
    def cu_seqlens_device(self) -> torch.Tensor:
        return self._base.cu_seqlens_device

    @cu_seqlens_device.setter
    def cu_seqlens_device(self, value: torch.Tensor) -> None:
        self._base.cu_seqlens_device = value

    @property
    def cu_seqlens(self) -> torch.Tensor:
        return self._base.cu_seqlens

    @cu_seqlens.setter
    def cu_seqlens(self, value: torch.Tensor) -> None:
        self._base.cu_seqlens = value

    @property
    def decode_cu_seqlens_device(self) -> torch.Tensor:
        return self._base.decode_cu_seqlens_device

    @decode_cu_seqlens_device.setter
    def decode_cu_seqlens_device(self, value: torch.Tensor) -> None:
        self._base.decode_cu_seqlens_device = value

    @property
    def decode_cu_seqlens(self) -> torch.Tensor:
        return self._base.decode_cu_seqlens

    @decode_cu_seqlens.setter
    def decode_cu_seqlens(self, value: torch.Tensor) -> None:
        self._base.decode_cu_seqlens = value

    @property
    def dtype(self):
        return self._base.dtype

    @dtype.setter
    def dtype(self, value) -> None:
        self._base.dtype = value

    @property
    def input_lengths(self) -> torch.Tensor:
        return self._base.input_lengths

    @input_lengths.setter
    def input_lengths(self, value: torch.Tensor) -> None:
        self._base.input_lengths = value

    @property
    def is_cuda_graph(self) -> bool:
        return self._base.is_cuda_graph

    @is_cuda_graph.setter
    def is_cuda_graph(self, value: bool) -> None:
        self._base.is_cuda_graph = value

    @property
    def is_prefill(self) -> bool:
        return self._base.is_prefill

    @is_prefill.setter
    def is_prefill(self, value: bool) -> None:
        self._base.is_prefill = value

    @property
    def is_s_padded(self) -> bool:
        return self._base.is_s_padded

    @is_s_padded.setter
    def is_s_padded(self, value: bool) -> None:
        self._base.is_s_padded = value

    @property
    def is_target_verify(self) -> bool:
        return self._base.is_target_verify

    @is_target_verify.setter
    def is_target_verify(self, value: bool) -> None:
        self._base.is_target_verify = value

    @property
    def is_draft_extend(self) -> bool:
        return self._base.is_draft_extend

    @is_draft_extend.setter
    def is_draft_extend(self, value: bool) -> None:
        self._base.is_draft_extend = value

    @property
    def mtp_indexer_seed_rows(self) -> torch.Tensor:
        return self._base.mtp_indexer_seed_rows

    @mtp_indexer_seed_rows.setter
    def mtp_indexer_seed_rows(self, value: torch.Tensor) -> None:
        self._base.mtp_indexer_seed_rows = value

    @property
    def padding_offset(self) -> torch.Tensor:
        return self._base.padding_offset

    @padding_offset.setter
    def padding_offset(self, value: torch.Tensor) -> None:
        self._base.padding_offset = value

    @property
    def prefill_cuda_graph_copy_params(self):
        return self._base.prefill_cuda_graph_copy_params

    @prefill_cuda_graph_copy_params.setter
    def prefill_cuda_graph_copy_params(self, value) -> None:
        self._base.prefill_cuda_graph_copy_params = value

    @property
    def prefix_lengths(self) -> torch.Tensor:
        return self._base.prefix_lengths

    @prefix_lengths.setter
    def prefix_lengths(self, value: torch.Tensor) -> None:
        self._base.prefix_lengths = value

    @property
    def sequence_lengths(self) -> torch.Tensor:
        return self._base.sequence_lengths

    @sequence_lengths.setter
    def sequence_lengths(self, value: torch.Tensor) -> None:
        self._base.sequence_lengths = value

    @property
    def sequence_lengths_plus_1_device(self) -> torch.Tensor:
        return self._base.sequence_lengths_plus_1_device

    @sequence_lengths_plus_1_device.setter
    def sequence_lengths_plus_1_device(self, value: torch.Tensor) -> None:
        self._base.sequence_lengths_plus_1_device = value

    @property
    def total_tokens(self) -> int:
        return self._base.total_tokens

    @total_tokens.setter
    def total_tokens(self, value: int) -> None:
        self._base.total_tokens = value

    @property
    def headwise_config(self):
        return self._base.headwise_config

    @headwise_config.setter
    def headwise_config(self, value) -> None:
        self._base.headwise_config = value

    @property
    def kv_cache_kernel_block_id(self) -> torch.Tensor:
        return self._base.kv_cache_kernel_block_id

    @kv_cache_kernel_block_id.setter
    def kv_cache_kernel_block_id(self, value: torch.Tensor) -> None:
        self._base.kv_cache_kernel_block_id = value

    @property
    def kv_cache_kernel_block_id_device(self) -> torch.Tensor:
        return self._base.kv_cache_kernel_block_id_device

    @kv_cache_kernel_block_id_device.setter
    def kv_cache_kernel_block_id_device(self, value: torch.Tensor) -> None:
        self._base.kv_cache_kernel_block_id_device = value

    @property
    def kv_cache_block_id(self) -> torch.Tensor:
        return self._base.kv_cache_block_id

    @kv_cache_block_id.setter
    def kv_cache_block_id(self, value: torch.Tensor) -> None:
        self._base.kv_cache_block_id = value

    @property
    def kv_cache_block_id_device(self) -> torch.Tensor:
        return self._base.kv_cache_block_id_device

    @kv_cache_block_id_device.setter
    def kv_cache_block_id_device(self, value: torch.Tensor) -> None:
        self._base.kv_cache_block_id_device = value


def build_model_inputs(
    reqs,
    input_ids: torch.Tensor,
    input_lengths: Sequence[int],
    start_positions: Sequence[int],
    *,
    is_prefill: bool,
    is_target_verify: bool = False,
    is_s_padded: bool = False,
    use_device_length_proxy: bool = False,
    auto_proxy_large_batch: bool = False,
    always_proxy_prefix_dev: bool = False,
    input_hiddens: Optional[torch.Tensor] = None,
    combo_position_ids: Optional[torch.Tensor] = None,
    device: torch.device,
):
    from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

    B = len(reqs)
    tags = reqs[0].cache.group_tags
    max_blocks = max(max((len(r.tables[t]) for r in reqs for t in tags), default=1), 1)
    il_cpu = torch.tensor(list(input_lengths), dtype=torch.int32)
    sp_cpu = torch.tensor(list(start_positions), dtype=torch.int32)
    cu_cpu = torch.zeros(B + 1, dtype=torch.int32)
    cu_cpu[1:] = torch.cumsum(il_cpu, 0)
    il_dev = il_cpu.to(device)
    sp_dev = sp_cpu.to(device)
    seq_p1_dev = (sp_cpu + 1).to(device)
    need_proxy = bool(use_device_length_proxy or (auto_proxy_large_batch and B > 8))
    is_pre = bool(is_prefill or is_target_verify)

    by_tag = {}
    for tag in tags:
        table_cpu = torch.zeros(B, max_blocks, dtype=torch.int32)
        for b, r in enumerate(reqs):
            row = r.tables[tag]
            if row:
                table_cpu[b, : len(row)] = torch.tensor(row, dtype=torch.int32)
        a = PyAttentionInputs()
        a.is_prefill = is_pre
        a.is_target_verify = bool(is_target_verify)
        a.is_s_padded = bool(is_s_padded)
        a.input_lengths = il_cpu
        a.prefix_lengths = sp_cpu if is_pre else torch.zeros(0, dtype=torch.int32)
        a.sequence_lengths = (
            torch.zeros(0, dtype=torch.int32) if is_pre else sp_cpu.clone()
        )
        a.cu_seqlens = cu_cpu
        a.kv_cache_kernel_block_id = table_cpu
        a.kv_cache_kernel_block_id_device = table_cpu.to(device)
        if not is_pre:
            a.sequence_lengths_plus_1_device = seq_p1_dev
        if combo_position_ids is not None:
            a.combo_position_ids = combo_position_ids.to(
                device=device, dtype=torch.int32
            ).clone()
        by_tag[tag] = (
            PyAttentionInputsDeviceProxy(
                a,
                input_lengths_device=il_dev,
                prefix_lengths_device=(
                    sp_dev
                    if (is_pre or always_proxy_prefix_dev)
                    else torch.empty(0, dtype=torch.int32)
                ),
            )
            if need_proxy
            else a
        )

    ids_dev = input_ids.to(device=device, dtype=torch.int32)
    combo_dev = (
        combo_position_ids.to(device=device, dtype=torch.int32).clone()
        if combo_position_ids is not None
        else torch.empty(0, dtype=torch.int32)
    )
    if need_proxy:
        return SimpleNamespace(
            input_ids=ids_dev,
            input_hiddens=input_hiddens,
            combo_position_ids=combo_dev,
            attention_inputs=by_tag,
        )
    kwargs = {"input_ids": ids_dev, "attention_inputs": by_tag}
    if input_hiddens is not None:
        kwargs["input_hiddens"] = input_hiddens
    out = PyModelInputs(**kwargs)
    if combo_position_ids is not None:
        out.combo_position_ids = combo_dev
    return out
