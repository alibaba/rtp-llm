"""ERNIE-5.5 routed MoE NVFP4 (W4A4) execution on Blackwell SM100/SM103 + PyTorch reference."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from rtp_llm.models_py.modules.inkling2.moe import (
    _HAS_FLASHINFER_GROUPED_GEMM,
    _MASKED_GEMM_HAS_NUM_RANKS,
    _NVFP4_GLOBAL_DENOM,
    _assign_ep_slots_kernel,
    _bucket_m_cap,
    _ceil_div,
    _combine_topk_kernel,
    _fake_quant_nvfp4_fouroversix_mae,
    _FastCuteGemmLauncher,
    _get_compiled_masked_gemm,
    _get_cutlass_dtype,
    _get_num_sm,
    _is_blackwell_sm100_sm103,
    _launch_triton_fast,
    _nvfp4_fouroversix_ptx_block16,
    _ptx_tanh_f32,
    _quant_scatter_nvfp4_kernel,
    dequantize_inkling2_nvfp4,
    get_cuda_launch_ctx,
    swizzle_blackwell_block_scale,
)


def dequantize_nvfp4_weight(
    w_u8: torch.Tensor,
    s_e4m3: torch.Tensor,
    s2_f32: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 ``[..., N, K//2]`` uint8 weights -> ``[..., N, K]``."""
    ones = torch.ones((), dtype=torch.float32, device=w_u8.device)
    return dequantize_inkling2_nvfp4(
        w_u8, s_e4m3, s2_f32.to(device=w_u8.device), denom=ones, dtype=dtype
    )


def quantize_dequantize_activation_nvfp4(x: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch per-token NVFP4 block-16 quantize + dequantize reference."""
    if x.numel() == 0:
        return x
    assert (
        x.shape[-1] % 16 == 0
    ), f"NVFP4 activation requires K % 16 == 0, got {x.shape[-1]}"
    return (
        _fake_quant_nvfp4_fouroversix_mae(x.reshape(-1, x.shape[-1]))
        .reshape(x.shape)
        .to(x.dtype)
    )


@triton.jit(do_not_specialize=("m_cap", "rm", "rk", "ep_start"))
def _ernie_situ_glu_quant_nvfp4_kernel(
    gate_up_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a1_amax_ptr,
    g_ratio_ptr,
    u_ratio_ptr,
    a2_q_ptr,
    a2_sf_i32_ptr,
    a2_amax_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    beta,
    beta_lin,
    INTER: tl.constexpr,
    INTER_PAD: tl.constexpr,
    H_POW2: tl.constexpr,
    HAS_BETA_LIN: tl.constexpr,
):
    """ERNIE-5.5 contiguous ``[gate; up]`` SiTU-GLU + SM103 PTX NVFP4 quant."""
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_map_ptr + pid)
    if slot < 0:
        return
    e64, m = (tl.load(topk_idx_ptr + pid) - ep_start).to(tl.int64), slot.to(tl.int64)
    em = e64 * m_cap + m
    a1_amax = tl.load(a1_amax_ptr + em).to(tl.float32)
    g_sc = a1_amax * tl.load(g_ratio_ptr + e64).to(tl.float32)
    u_sc = a1_amax * tl.load(u_ratio_ptr + e64).to(tl.float32)

    gu_row, offs = gate_up_ptr + em * (2 * INTER_PAD), tl.arange(0, H_POW2)
    mask = offs < INTER
    g = (
        tl.load(gu_row + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        * g_sc
    )
    u = (
        tl.load(
            gu_row + INTER_PAD + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        * u_sc
    )
    g_act = (beta * _ptx_tanh_f32(g * (1.0 / beta))) * tl.sigmoid(g)
    u_act = beta_lin * _ptx_tanh_f32(u * (1.0 / beta_lin)) if HAS_BETA_LIN else u
    h = tl.where(mask, g_act * u_act, 0.0)
    h_amax = tl.max(tl.abs(h), axis=0)
    tl.store(a2_amax_ptr + em, h_amax)

    B: tl.constexpr = H_POW2 // 16
    inv = tl.where(h_amax > 0.0, 2688.0 / h_amax, 0.0)
    q_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(tl.reshape(h * inv, (B, 16)))
    b_offs = tl.arange(0, B * 8)
    tl.store(a2_q_ptr + em * (INTER // 2) + b_offs, q_u8, mask=b_offs < (INTER // 2))

    r_m, m_rem = m // 128, m % 128
    sf_base = (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
    sf_u8 = tl.where(
        tl.arange(0, B) < (INTER // 16),
        sf_e4m3.to(tl.uint8, bitcast=True),
        tl.zeros((B,), dtype=tl.uint8),
    )
    I32_CNT: tl.constexpr = B // 4
    p_sf = tl.sum(
        tl.reshape(sf_u8, (I32_CNT, 4)).to(tl.int32) << (tl.arange(0, 4)[None, :] * 8),
        axis=1,
    )
    rk_offs = tl.arange(0, I32_CNT)
    tl.store(a2_sf_i32_ptr + sf_base + rk_offs * 128, p_sf, mask=rk_offs < rk)


def _cat_pad1(a: torch.Tensor, b: torch.Tensor, pad: int) -> torch.Tensor:
    out = torch.zeros(
        (a.shape[0], 2 * pad, *a.shape[2:]), dtype=a.dtype, device=a.device
    )
    cur = int(a.shape[1])
    out[:, :cur].copy_(a)
    out[:, pad : pad + cur].copy_(b)
    return out


class ErnieNvfp4RoutedMoERunner(nn.Module):
    """Routed NVFP4 W4A4 executor for ``ErnieFusedLatentMoe``."""

    def __init__(
        self,
        *,
        w1: torch.Tensor,
        w1_s: torch.Tensor,
        w1_s2: torch.Tensor,
        w3: torch.Tensor,
        w3_s: torch.Tensor,
        w3_s2: torch.Tensor,
        w2: torch.Tensor,
        w2_s: torch.Tensor,
        w2_s2: torch.Tensor,
        latent_dim: int,
        moe_inter_dim: int,
        moe_inter_dim_padded: int,
        num_experts_local: int,
        expert_start_id: int,
        situ_beta: float,
        situ_beta_lin: Optional[float],
    ) -> None:
        super().__init__()
        self.latent_dim, self.moe_inter_dim = int(latent_dim), int(moe_inter_dim)
        self.moe_inter_dim_padded, self.num_experts_local = int(
            moe_inter_dim_padded
        ), int(num_experts_local)
        self.expert_start_id, self.situ_beta = int(expert_start_id), float(situ_beta)
        self.situ_beta_lin = None if situ_beta_lin is None else float(situ_beta_lin)

        w13_w = _cat_pad1(w1, w3, self.moe_inter_dim_padded).contiguous()
        w13_s = (
            _cat_pad1(
                w1_s.view(torch.uint8),
                w3_s.view(torch.uint8),
                self.moe_inter_dim_padded,
            )
            .view(torch.float8_e4m3fn)
            .contiguous()
        )
        w2_w, w2_s_c = w2.contiguous(), w2_s.contiguous()
        w1_f, w3_f, w2_f = (
            t.float().reshape(self.num_experts_local).contiguous()
            for t in (w1_s2, w3_s2, w2_s2)
        )
        base = torch.maximum(w1_f, w3_f)
        bufs = {
            "w13_w": w13_w,
            "w13_s_linear": w13_s,
            "w2_w": w2_w,
            "w2_s_linear": w2_s_c,
            "w1_s2": w1_f,
            "w3_s2": w3_f,
            "w2_s2": w2_f,
            "gate_s2_ratio": torch.where(base > 0.0, w1_f / base, 1.0).contiguous(),
            "up_s2_ratio": torch.where(base > 0.0, w3_f / base, 1.0).contiguous(),
            "w13_alpha": (base / _NVFP4_GLOBAL_DENOM)
            .reshape(1, 1, self.num_experts_local)
            .contiguous(),
            "w2_alpha": (w2_f / _NVFP4_GLOBAL_DENOM)
            .reshape(1, 1, self.num_experts_local)
            .contiguous(),
        }
        on_bw = bool(
            w13_w.is_cuda
            and _is_blackwell_sm100_sm103(w13_w.device)
            and _HAS_FLASHINFER_GROUPED_GEMM
            and self.latent_dim % 64 == 0
            and self.moe_inter_dim_padded % 64 == 0
            and self.moe_inter_dim % 16 == 0
            and self.moe_inter_dim <= 2048
        )
        self.use_blackwell_cutedsl = on_bw
        self._gemm_cache: Dict[Tuple[bool, int], _FastCuteGemmLauncher] = {}
        if on_bw:
            maj, min_ = torch.cuda.get_device_capability(w13_w.device)
            self._sm_version, self._sm_count = f"sm_{maj}{min_}", _get_num_sm(
                w13_w.device
            )
            bufs["w13_scale_swizzled"] = swizzle_blackwell_block_scale(w13_s)
            bufs["w2_scale_swizzled"] = swizzle_blackwell_block_scale(w2_s_c)
        else:
            bufs["w13_scale_swizzled"] = None
            bufs["w2_scale_swizzled"] = None
        for name, t in bufs.items():
            self.register_buffer(name, t, persistent=False)

    def _get_compiled_gemm(self, is_l1: bool, m_cap: int) -> _FastCuteGemmLauncher:
        key = (is_l1, m_cap)
        if key not in self._gemm_cache:
            f4, fp8, f32 = (
                _get_cutlass_dtype("float4_e2m1fn"),
                _get_cutlass_dtype("float8_e4m3fn"),
                _get_cutlass_dtype("float32"),
            )
            kw = {
                "m": m_cap,
                "n": 2 * self.moe_inter_dim_padded if is_l1 else self.latent_dim,
                "k": self.latent_dim if is_l1 else self.moe_inter_dim,
                "l": self.num_experts_local,
                "a_major": "k",
                "b_major": "k",
                "c_major": "n",
                "ab_dtype": f4,
                "sf_dtype": fp8,
                "c_dtype": f32 if is_l1 else _get_cutlass_dtype("bfloat16"),
                "alpha_dtype": f32,
                "sf_vec_size": 16,
                "mma_tiler_mn": (128, 128),
                "cluster_shape_mn": (1, 1),
                "sm_count": self._sm_count,
                "sm_version": self._sm_version,
                "enable_dst_signals": False,
            }
            if _MASKED_GEMM_HAS_NUM_RANKS:
                kw["num_ranks"] = 0
            self._gemm_cache[key] = _FastCuteGemmLauncher(
                _get_compiled_masked_gemm(**kw), has_alpha=True
            )
        return self._gemm_cache[key]

    def _max_chunk_tokens(self) -> int:
        bpr = max(
            1,
            self.num_experts_local
            * (2 * self.moe_inter_dim_padded * 4 + self.latent_dim // 2),
        )
        return max(1, min(128, (256 * 1024 * 1024) // bpr))

    def _run_blackwell_chunk(
        self,
        z_c: torch.Tensor,
        probs_c: torch.Tensor,
        idx_c: torch.Tensor,
        out_c: torch.Tensor,
        *,
        active_tokens: int,
        capturing: bool,
    ) -> None:
        n_tok = int(z_c.shape[0])
        if active_tokens <= 0:
            out_c.zero_()
            return
        topk, dev = int(idx_c.shape[1]), z_c.device
        e_loc, lat, inter, i_pad = (
            self.num_experts_local,
            self.latent_dim,
            self.moe_inter_dim,
            self.moe_inter_dim_padded,
        )
        dev_idx, s_ptr, _ = get_cuda_launch_ctx(dev)
        m_cap = max(1, _bucket_m_cap(n_tok))
        rm, rk1, rk2 = (
            _ceil_div(m_cap, 128),
            _ceil_div(lat // 16, 4),
            _ceil_div(inter // 16, 4),
        )
        u8, i32, f32, bf16, fp8 = (
            torch.uint8,
            torch.int32,
            torch.float32,
            torch.bfloat16,
            torch.float8_e4m3fn,
        )

        slot_map = torch.full((n_tok, topk), -1, dtype=i32, device=dev)
        masked_m = torch.zeros((e_loc,), dtype=i32, device=dev)
        a1_amax, a2_amax = torch.zeros(
            (e_loc, m_cap), dtype=f32, device=dev
        ), torch.zeros((e_loc, m_cap), dtype=f32, device=dev)
        a1_q, a1_sf = torch.empty(
            (e_loc, m_cap, lat // 2), dtype=u8, device=dev
        ), torch.empty((e_loc, rm, rk1, 32, 4, 4), dtype=fp8, device=dev)
        gate_up = torch.empty((e_loc, m_cap, 2 * i_pad), dtype=f32, device=dev)
        a2_q, a2_sf = torch.empty(
            (e_loc, m_cap, inter // 2), dtype=u8, device=dev
        ), torch.empty((e_loc, rm, rk2, 32, 4, 4), dtype=fp8, device=dev)
        down = torch.empty((e_loc, m_cap, lat), dtype=bf16, device=dev)

        def _go(fn, grid, args, meta, nw):
            _launch_triton_fast(
                fn,
                grid,
                args,
                meta,
                num_warps=nw,
                stream_ptr=s_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
            )

        es = self.expert_start_id
        _go(
            _assign_ep_slots_kernel,
            (active_tokens,),
            (idx_c, slot_map, masked_m, es, e_loc),
            {
                "TOP_K": topk,
                "TOP_K_POW2": triton.next_power_of_2(max(topk, 4)),
                "USE_PDL": False,
            },
            1,
        )
        qb = max(4, triton.next_power_of_2(lat // 16))
        _go(
            _quant_scatter_nvfp4_kernel,
            (active_tokens,),
            (z_c, idx_c, slot_map, a1_q, a1_sf.view(i32), a1_amax, m_cap, rm, rk1, es),
            {"H": lat, "TOP_K": topk, "BLOCK_BLOCKS": qb, "USE_PDL": False},
            8 if (qb >= 128 and active_tokens <= 64) else 4,
        )
        self._get_compiled_gemm(True, m_cap)(
            a1_q,
            self.w13_w,
            a1_sf,
            self.w13_scale_swizzled,
            gate_up,
            masked_m,
            self.w13_alpha,
            stream_ptr=s_ptr,
        )

        blin = 1.0 if self.situ_beta_lin is None else self.situ_beta_lin
        sa = (
            gate_up,
            idx_c,
            slot_map,
            a1_amax,
            self.gate_s2_ratio,
            self.up_s2_ratio,
            a2_q,
            a2_sf.view(i32),
            a2_amax,
            m_cap,
            rm,
            rk2,
            es,
            self.situ_beta,
            blin,
        )
        _go(
            _ernie_situ_glu_quant_nvfp4_kernel,
            (active_tokens * topk,),
            sa,
            {
                "INTER": inter,
                "INTER_PAD": i_pad,
                "H_POW2": max(64, triton.next_power_of_2(inter)),
                "HAS_BETA_LIN": self.situ_beta_lin is not None,
            },
            4 if inter <= 1024 else 8,
        )
        self._get_compiled_gemm(False, m_cap)(
            a2_q,
            self.w2_w,
            a2_sf,
            self.w2_scale_swizzled,
            down,
            masked_m,
            self.w2_alpha,
            stream_ptr=s_ptr,
        )

        bh = (
            1024
            if (lat >= 1024 and active_tokens >= 256)
            else (256 if (active_tokens <= 64 or lat < 512) else 512)
        )
        _go(
            _combine_topk_kernel,
            (active_tokens, _ceil_div(lat, bh)),
            (down, idx_c, probs_c, slot_map, a2_amax, out_c, m_cap, es),
            {"H": lat, "TOP_K": topk, "BLOCK_H": bh, "HAS_A2_AMAX": True},
            4 if active_tokens <= 64 else 2,
        )
        if active_tokens < n_tok:
            out_c[active_tokens:].zero_()

    def _forward_reference(
        self,
        z_bf16: torch.Tensor,
        probs: torch.Tensor,
        idx: torch.Tensor,
        *,
        active_tokens: int,
    ) -> torch.Tensor:
        from rtp_llm.models_py.modules.ernie55.moe import situ_glu_cat

        out = torch.zeros(
            (int(z_bf16.shape[0]), self.latent_dim),
            dtype=torch.bfloat16,
            device=z_bf16.device,
        )
        if active_tokens <= 0:
            return out
        z_act = quantize_dequantize_activation_nvfp4(z_bf16[:active_tokens].bfloat16())
        fp, fi = probs[:active_tokens].reshape(-1).float(), idx[:active_tokens].reshape(
            -1
        )
        t_rows = torch.arange(active_tokens, device=z_bf16.device).repeat_interleave(
            int(idx.shape[1])
        )
        inter, i_pad = self.moe_inter_dim, self.moe_inter_dim_padded
        for e in range(self.num_experts_local):
            mask = fi == (self.expert_start_id + e)
            if not bool(mask.any()):
                continue
            toks = t_rows[mask]
            w1 = dequantize_nvfp4_weight(
                self.w13_w[e, :inter],
                self.w13_s_linear[e, :inter],
                self.w1_s2[e],
                dtype=torch.float32,
            )
            w3 = dequantize_nvfp4_weight(
                self.w13_w[e, i_pad : i_pad + inter],
                self.w13_s_linear[e, i_pad : i_pad + inter],
                self.w3_s2[e],
                dtype=torch.float32,
            )
            w2 = dequantize_nvfp4_weight(
                self.w2_w[e], self.w2_s_linear[e], self.w2_s2[e], dtype=torch.float32
            )
            ze = z_act[toks].float()
            hq = quantize_dequantize_activation_nvfp4(
                situ_glu_cat(
                    ze @ w1.t(), ze @ w3.t(), self.situ_beta, self.situ_beta_lin
                ).bfloat16()
            ).float()
            out.index_add_(0, toks, ((hq * fp[mask].unsqueeze(-1)) @ w2.t()).bfloat16())
        return out

    def forward(
        self,
        z_bf16: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        *,
        active_tokens: Optional[int] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        n_tok = int(z_bf16.shape[0])
        eff = n_tok if active_tokens is None else min(max(int(active_tokens), 0), n_tok)
        if n_tok == 0 or eff == 0:
            return torch.zeros(
                (n_tok, self.latent_dim), dtype=out_dtype, device=z_bf16.device
            )
        z_c, p_c, i_c = (
            z_bf16.bfloat16().contiguous(),
            probs.reshape(n_tok, -1).float().contiguous(),
            top_indices.reshape(n_tok, -1).int().contiguous(),
        )
        if not self.use_blackwell_cutedsl:
            res = self._forward_reference(z_c, p_c, i_c, active_tokens=eff)
            return res.to(out_dtype) if out_dtype != res.dtype else res
        cap, step = torch.cuda.is_current_stream_capturing(), self._max_chunk_tokens()
        out = torch.empty(
            (n_tok, self.latent_dim), dtype=torch.bfloat16, device=z_c.device
        )
        if cap or n_tok <= step:
            self._run_blackwell_chunk(
                z_c, p_c, i_c, out, active_tokens=eff, capturing=cap
            )
        else:
            for s in range(0, eff, step):
                e = min(s + step, eff)
                self._run_blackwell_chunk(
                    z_c[s:e],
                    p_c[s:e],
                    i_c[s:e],
                    out[s:e],
                    active_tokens=e - s,
                    capturing=False,
                )
            if eff < n_tok:
                out[eff:].zero_()
        return out.to(out_dtype) if out_dtype != out.dtype else out
