"""SM100/SM103 GPU verification suite for ERNIE-5.5 fused mHC Triton kernels & Ernie55Block.

Covers:
  (a) Tight numerical parity vs ErnieHyperConnection + ErnieRMSNorm,
      ErnieHcHead + ErnieRMSNorm, F.embedding stream expand, and quant.multimax
      across T in [1, 7, 128, 2048] for both FP32 and BF16 streams;
  (b) Zero Triton recompilation across changing T (T=3 -> T=19 -> [1, 7, 128, 2048]);
  (c) CUDA Graph capture + replay with mutated inputs (B == 0 bitwise parity);
  (d) torch.profiler verification of 0 aten:: GPU compute/copy/memset kernels;
  (e) Fused vs eager Ernie55Block (dense MLP & latent MoE, FP32 & BF16 streams) parity.
"""

from __future__ import annotations

import math
import unittest
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.block import Ernie55Block
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead, ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.hc_kernels import (
    ernie_embed_stream_expand,
    ernie_mhc_head_rmsnorm,
    ernie_mhc_post,
    ernie_mhc_pre_rmsnorm,
    ernie_multimax,
)
from rtp_llm.models_py.modules.ernie55.hc_kernels import mhc_triton as _mhc_mod
from rtp_llm.models_py.modules.ernie55.hc_kernels import pack_ernie_hc_alpha
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, multimax
from rtp_llm.test.community.ernie55.synth_fixtures import (
    bf16_ordered_int as _bf16_ordered_int,
)
from rtp_llm.test.community.ernie55.synth_fixtures import cosine_sim as _cosine_sim
from rtp_llm.test.community.ernie55.synth_fixtures import mk_fp8_ue8m0
from rtp_llm.test.community.ernie55.synth_fixtures import (
    triton_cache_size as _triton_cache_size,
)
from rtp_llm.utils.model_weight import W

DEVICE = "cuda"
N_STREAMS = 4
DIM = 4096
WIDTH = N_STREAMS * DIM  # 16384
VOCAB_SIZE = 201216
TP_VOCAB_SHARD = VOCAB_SIZE // 8  # 25152


def _bf16_ulp_step(t: torch.Tensor) -> torch.Tensor:
    return (
        torch.nextafter(t.abs(), torch.full_like(t, float("inf"))).float()
        - t.abs().float()
    )


def _assert_bf16_within_1_ulp(
    cand: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    near_zero_floor: float = 1e-5,
) -> Tuple[int, float]:
    """Verify BF16 output is within <= 1 BF16 ULP of reference.

    For elements above the FP32 cancelling-sum floor (|ref| >= 1e-3), enforces
    strict IEEE-754 integer BF16 distance <= 1 ULP. Near zero (|ref| < 1e-3),
    where 16384-term FP32 dot-product order varies by ~1e-7..1e-6 across
    many BF16 sub-octaves, enforces |cand - ref| <= near_zero_floor (1e-5,
    which is 780x tighter than unit BF16 ULP 2^-7 = 7.8125e-3).
    """
    assert cand.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert cand.shape == ref.shape

    int_ulp = (_bf16_ordered_int(cand) - _bf16_ordered_int(ref)).abs()
    abs_diff = (cand.float() - ref.float()).abs()

    away_mask = ref.float().abs() >= 1e-3
    max_ulp_away = int(int_ulp[away_mask].max().item()) if away_mask.any() else 0
    near_mask = ~away_mask
    max_abs_near = float(abs_diff[near_mask].max().item()) if near_mask.any() else 0.0
    max_abs_all = float(abs_diff.max().item())

    ulp_step = _bf16_ulp_step(ref)
    bound = torch.maximum(ulp_step, torch.full_like(ulp_step, near_zero_floor))
    viol = abs_diff > bound
    if max_ulp_away > 1 or bool(viol.any().item()):
        idx = int(abs_diff.view(-1).argmax().item())
        c_v = float(cand.float().view(-1)[idx].item())
        r_v = float(ref.float().view(-1)[idx].item())
        u_v = int(int_ulp.view(-1)[idx].item())
        raise AssertionError(
            f"{label}: BF16 1-ULP check failed: max_ulp(|ref|>=1e-3)={max_ulp_away}, "
            f"max_abs(|ref|<1e-3)={max_abs_near:.3e}, max_abs_all={max_abs_all:.3e}, "
            f"worst idx={idx} cand={c_v:.6e} ref={r_v:.6e} int_ulp={u_v}"
        )
    return max_ulp_away, max_abs_all


def _assert_norm_tolerance(
    cand: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    max_ulp: int = 2,
    abs_floor: float = 1e-4,
) -> Tuple[int, float]:
    """Hard normed-output bound: abs err <= max(max_ulp * bf16 ulp(ref), abs_floor)."""
    assert cand.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert cand.shape == ref.shape

    int_ulp = (_bf16_ordered_int(cand) - _bf16_ordered_int(ref)).abs()
    abs_diff = (cand.float() - ref.float()).abs()
    away_mask = ref.float().abs() >= 1e-3
    max_ulp_away = int(int_ulp[away_mask].max().item()) if away_mask.any() else 0
    max_abs_all = float(abs_diff.max().item())

    bound = torch.maximum(
        _bf16_ulp_step(ref) * max_ulp, torch.full_like(ref, abs_floor)
    ).float()
    viol = abs_diff > bound
    if bool(viol.any().item()):
        idx = int(abs_diff.view(-1).argmax().item())
        c_v = float(cand.float().view(-1)[idx].item())
        r_v = float(ref.float().view(-1)[idx].item())
        u_v = int(int_ulp.view(-1)[idx].item())
        n_viol = int(viol.sum().item())
        raise AssertionError(
            f"{label}: norm tolerance (<= {max_ulp} ULP / {abs_floor:g} abs) failed: "
            f"violating={n_viol} max_ulp(|ref|>=1e-3)={max_ulp_away}, "
            f"max_abs_all={max_abs_all:.3e}, worst idx={idx} cand={c_v:.6e} "
            f"ref={r_v:.6e} int_ulp={u_v}"
        )
    return max_ulp_away, max_abs_all


def _make_hc_fixtures(
    seed: int = 42, stream_dtype: torch.dtype = torch.float32
) -> Tuple[Ernie55Args, dict, ErnieHyperConnection, ErnieRMSNorm, torch.Tensor]:
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    args = Ernie55Args(
        dim=DIM, hc_mult=N_STREAMS, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6
    )
    m_out = N_STREAMS * N_STREAMS + 2 * N_STREAMS
    mapping = torch.randn(
        (WIDTH, m_out), dtype=torch.float32, device=DEVICE, generator=g
    ) / math.sqrt(WIDTH)
    alpha_pre = torch.tensor([0.85], dtype=torch.float32, device=DEVICE)
    alpha_post = torch.tensor([0.65], dtype=torch.float32, device=DEVICE)
    alpha_res = torch.tensor([1.15], dtype=torch.float32, device=DEVICE)
    bias = torch.randn((m_out,), dtype=torch.float32, device=DEVICE, generator=g) * 0.25
    ln_gamma = (
        torch.randn((DIM,), dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.2
        + 1.0
    ).to(torch.bfloat16)

    lw = {
        W.ernie_hc_attn_mapping: mapping,
        W.ernie_hc_attn_alpha_pre: alpha_pre,
        W.ernie_hc_attn_alpha_post: alpha_post,
        W.ernie_hc_attn_alpha_res: alpha_res,
        W.ernie_hc_attn_bias: bias,
    }
    hc = ErnieHyperConnection(args, lw, "attn", stream_dtype=stream_dtype)
    rms_norm = ErnieRMSNorm(ln_gamma, args.norm_eps)
    alpha_vec = pack_ernie_hc_alpha(alpha_pre, alpha_post, alpha_res, n=N_STREAMS)
    return args, lw, hc, rms_norm, alpha_vec


@triton.jit
def _dummy_attn_scale_kernel(
    x_ptr, out_ptr, stride_t, DIM: tl.constexpr, BLOCK_C: tl.constexpr
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < DIM
    row_off = pid_t * tl.cast(stride_t, tl.int64)
    v = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row_off + offs, (v * 0.375).to(out_ptr.dtype.element_ty), mask=mask
    )


def _dummy_triton_attn(normed_bf16: torch.Tensor) -> torch.Tensor:
    T, dim = normed_bf16.shape
    out = torch.empty_like(normed_bf16)
    if T > 0:
        _dummy_attn_scale_kernel[(T, triton.cdiv(dim, 256))](
            normed_bf16, out, normed_bf16.stride(0), DIM=dim, BLOCK_C=256, num_warps=2
        )
    return out


def _build_block_layer_weights(args: Ernie55Args, is_moe: bool, seed: int) -> Dict:
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    width = args.hc_mult * args.dim
    m_out = args.hc_mult * args.hc_mult + 2 * args.hc_mult
    lw: Dict = {}
    for idx, (k_map, k_pre, k_post, k_res, k_bias) in enumerate(
        (
            (
                W.ernie_hc_attn_mapping,
                W.ernie_hc_attn_alpha_pre,
                W.ernie_hc_attn_alpha_post,
                W.ernie_hc_attn_alpha_res,
                W.ernie_hc_attn_bias,
            ),
            (
                W.ernie_hc_ffn_mapping,
                W.ernie_hc_ffn_alpha_pre,
                W.ernie_hc_ffn_alpha_post,
                W.ernie_hc_ffn_alpha_res,
                W.ernie_hc_ffn_bias,
            ),
        )
    ):
        lw[k_map] = torch.randn(
            (width, m_out), device=DEVICE, dtype=torch.float32, generator=g
        ) / math.sqrt(width)
        lw[k_pre] = torch.tensor(
            [0.85 + 0.05 * idx], device=DEVICE, dtype=torch.float32
        )
        lw[k_post] = torch.tensor(
            [0.65 + 0.05 * idx], device=DEVICE, dtype=torch.float32
        )
        lw[k_res] = torch.tensor(
            [1.10 + 0.05 * idx], device=DEVICE, dtype=torch.float32
        )
        lw[k_bias] = (
            torch.randn((m_out,), device=DEVICE, dtype=torch.float32, generator=g) * 0.2
        )
    for k in (W.pre_ln_gamma, W.post_ln_gamma):
        lw[k] = (
            torch.ones((args.dim,), device=DEVICE, dtype=torch.bfloat16)
            + 0.15
            * torch.randn(
                (args.dim,), device=DEVICE, dtype=torch.float32, generator=g
            ).to(torch.bfloat16)
        ).contiguous()

    if not is_moe:
        H, D, q_lora = args.h_heads, args.h_head_dim, args.h_q_lora_rank
        lw[W.ernie_attn_q_down_w], lw[W.ernie_attn_q_down_s] = mk_fp8_ue8m0(
            (q_lora, args.dim), seed + 1, DEVICE
        )
        lw[W.ernie_attn_q_up_w], lw[W.ernie_attn_q_up_s] = mk_fp8_ue8m0(
            (H * D, q_lora), seed + 2, DEVICE
        )
        lw[W.ernie_attn_kv_w], lw[W.ernie_attn_kv_s] = mk_fp8_ue8m0(
            (D, args.dim), seed + 3, DEVICE
        )
        lw[W.ernie_attn_q_norm] = torch.ones(
            (q_lora,), device=DEVICE, dtype=torch.bfloat16
        )
        lw[W.ernie_attn_kv_norm] = torch.ones((D,), device=DEVICE, dtype=torch.bfloat16)
        lw[W.ernie_attn_sink] = (
            torch.randn((H,), device=DEVICE, dtype=torch.float32, generator=g) * 0.1
        )
        lw[W.ernie_compressor_wkv] = (
            torch.randn((D, args.dim), device=DEVICE, dtype=torch.float32, generator=g)
            * 0.03
        ).to(torch.bfloat16)
        lw[W.ernie_compressor_wgate] = (
            torch.randn((D, args.dim), device=DEVICE, dtype=torch.float32, generator=g)
            * 0.03
        ).to(torch.bfloat16)
        lw[W.ernie_compressor_norm] = torch.ones(
            (D,), device=DEVICE, dtype=torch.bfloat16
        )
        lw[W.ernie_compressor_ape] = (
            torch.randn((128, D), device=DEVICE, dtype=torch.float32, generator=g)
            * 0.02
        )
        lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = mk_fp8_ue8m0(
            (args.o_groups * args.o_lora_rank, q_lora), seed + 4, DEVICE
        )
        lw[W.ernie_vha_u] = (
            torch.randn(
                (H, args.vha_rank), device=DEVICE, dtype=torch.float32, generator=g
            )
            * 0.03
        ).to(torch.bfloat16)
        lw[W.ernie_vha_v] = (
            torch.randn(
                (H, args.vha_rank), device=DEVICE, dtype=torch.float32, generator=g
            )
            * 0.03
        ).to(torch.bfloat16)
        lw[W.ernie_attn_ogroup_w], lw[W.ernie_attn_ogroup_s] = mk_fp8_ue8m0(
            (args.o_groups * args.o_lora_rank, (H // args.o_groups) * D),
            seed + 5,
            DEVICE,
        )
        lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = mk_fp8_ue8m0(
            (args.dim, args.o_groups * args.o_lora_rank), seed + 6, DEVICE
        )
        lw[W.ernie_ffn_w1_w], lw[W.ernie_ffn_w1_s] = mk_fp8_ue8m0(
            (args.inter_dim, args.dim), seed + 30, DEVICE, scale_std=0.015
        )
        lw[W.ernie_ffn_w3_w], lw[W.ernie_ffn_w3_s] = mk_fp8_ue8m0(
            (args.inter_dim, args.dim), seed + 31, DEVICE, scale_std=0.015
        )
        lw[W.ernie_ffn_w2_w], lw[W.ernie_ffn_w2_s] = mk_fp8_ue8m0(
            (args.dim, args.inter_dim), seed + 32, DEVICE, scale_std=0.005
        )
        return lw

    H = args.d_heads
    nope, rope, v = args.d_qk_nope_head_dim, args.d_qk_rope_head_dim, args.d_v_head_dim
    C, q_lora = args.d_kv_lora_rank, args.d_q_lora_rank
    lw[W.ernie_attn_q_a_w], lw[W.ernie_attn_q_a_s] = mk_fp8_ue8m0(
        (q_lora, args.dim), seed + 1, DEVICE
    )
    lw[W.ernie_attn_q_b_w], lw[W.ernie_attn_q_b_s] = mk_fp8_ue8m0(
        (H * (nope + rope), q_lora), seed + 2, DEVICE
    )
    lw[W.ernie_attn_qa_norm] = torch.ones(
        (q_lora,), device=DEVICE, dtype=torch.bfloat16
    )
    w_kva_pad, s_kva_pad = mk_fp8_ue8m0((640, args.dim), seed + 3, DEVICE)
    lw[W.ernie_attn_kv_a_w] = w_kva_pad[: C + rope].contiguous()
    lw[W.ernie_attn_kv_a_s] = s_kva_pad[: math.ceil((C + rope) / 128)].contiguous()
    lw[W.ernie_attn_kva_norm] = torch.ones((C,), device=DEVICE, dtype=torch.bfloat16)
    lw[W.ernie_attn_kv_b_w], lw[W.ernie_attn_kv_b_s] = mk_fp8_ue8m0(
        (H * (nope + v), C), seed + 4, DEVICE
    )
    lw[W.ernie_attn_softmax_offset] = (
        torch.randn((H,), device=DEVICE, dtype=torch.float32, generator=g) * 0.1
    )
    lw[W.ernie_attn_gate_w], lw[W.ernie_attn_gate_s] = mk_fp8_ue8m0(
        (H * v, q_lora), seed + 5, DEVICE
    )
    lw[W.ernie_vha_u] = (
        torch.randn((H, args.vha_rank), device=DEVICE, dtype=torch.float32, generator=g)
        * 0.03
    ).to(torch.bfloat16)
    lw[W.ernie_vha_v] = (
        torch.randn((H, args.vha_rank), device=DEVICE, dtype=torch.float32, generator=g)
        * 0.03
    ).to(torch.bfloat16)
    lw[W.ernie_attn_o_w], lw[W.ernie_attn_o_s] = mk_fp8_ue8m0(
        (args.dim, H * v), seed + 6, DEVICE
    )
    lw[W.ernie_indexer_wq_b_w], lw[W.ernie_indexer_wq_b_s] = mk_fp8_ue8m0(
        (args.index_n_heads * args.index_head_dim, q_lora), seed + 7, DEVICE
    )
    lw[W.ernie_indexer_wk] = (
        torch.randn(
            (args.index_head_dim, args.dim),
            device=DEVICE,
            dtype=torch.float32,
            generator=g,
        )
        * 0.03
    ).to(torch.bfloat16)
    lw[W.ernie_indexer_k_norm_w] = torch.ones(
        (args.index_head_dim,), device=DEVICE, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_k_norm_b] = torch.zeros(
        (args.index_head_dim,), device=DEVICE, dtype=torch.bfloat16
    )
    lw[W.ernie_indexer_weights_proj_w] = (
        torch.randn(
            (args.index_n_heads, args.dim),
            device=DEVICE,
            dtype=torch.float32,
            generator=g,
        )
        * 0.03
    ).to(torch.bfloat16)

    E, shared_inter = args.n_routed_experts, 2048
    lw[W.ernie_router_w] = (
        (
            torch.randn((E, args.dim), device=DEVICE, dtype=torch.float32, generator=g)
            * 0.015
        )
        .to(torch.bfloat16)
        .float()
    )
    lw[W.ernie_router_w1] = (
        (
            torch.randn((E, args.dim), device=DEVICE, dtype=torch.float32, generator=g)
            * 0.015
        )
        .to(torch.bfloat16)
        .float()
    )
    lw[W.ernie_router_bias] = torch.linspace(
        -0.25, 0.25, E, device=DEVICE, dtype=torch.float32
    )
    lw[W.ernie_router_rho] = torch.full(
        (E,), 3.0, device=DEVICE, dtype=torch.float32
    ) + 0.2 * torch.randn((E,), device=DEVICE, dtype=torch.float32, generator=g)
    lw[W.ernie_moe_fc1_latent_w], lw[W.ernie_moe_fc1_latent_s] = mk_fp8_ue8m0(
        (args.moe_latent_size, args.dim), seed + 50, DEVICE, scale_std=0.015
    )
    lw[W.ernie_moe_fc2_latent_w], lw[W.ernie_moe_fc2_latent_s] = mk_fp8_ue8m0(
        (args.dim, args.moe_latent_size), seed + 51, DEVICE, scale_std=0.0008
    )
    lw[W.ernie_moe_latent_norm] = (
        torch.ones((args.moe_latent_size,), device=DEVICE, dtype=torch.bfloat16)
        + 0.2
        * torch.randn(
            (args.moe_latent_size,), device=DEVICE, dtype=torch.float32, generator=g
        ).to(torch.bfloat16)
    ).contiguous()
    lw[W.ernie_routed_w1_w], lw[W.ernie_routed_w1_s] = mk_fp8_ue8m0(
        (E, args.moe_inter_dim, args.moe_latent_size), seed + 60, DEVICE, scale_std=0.02
    )
    lw[W.ernie_routed_w3_w], lw[W.ernie_routed_w3_s] = mk_fp8_ue8m0(
        (E, args.moe_inter_dim, args.moe_latent_size), seed + 61, DEVICE, scale_std=0.02
    )
    lw[W.ernie_routed_w2_w], lw[W.ernie_routed_w2_s] = mk_fp8_ue8m0(
        (E, args.moe_latent_size, args.moe_inter_dim),
        seed + 62,
        DEVICE,
        scale_std=0.015,
    )
    lw[W.ernie_shared_w1_w], lw[W.ernie_shared_w1_s] = mk_fp8_ue8m0(
        (shared_inter, args.dim), seed + 70, DEVICE, scale_std=0.015
    )
    lw[W.ernie_shared_w3_w], lw[W.ernie_shared_w3_s] = mk_fp8_ue8m0(
        (shared_inter, args.dim), seed + 71, DEVICE, scale_std=0.015
    )
    lw[W.ernie_shared_w2_w], lw[W.ernie_shared_w2_s] = mk_fp8_ue8m0(
        (args.dim, shared_inter), seed + 72, DEVICE, scale_std=0.0008
    )
    return lw


class Ernie55MhcKernelsTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device required")
        major, minor = torch.cuda.get_device_capability()
        print(
            f"\n[GPU] {torch.cuda.get_device_name(0)} SM{major}{minor} "
            f"(total_mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
        )

    def test_0_zero_recompilation_across_dynamic_t(self):
        """(b) Cold->warm check: T=3 compiles once; T=19 and [1,7,16,32,128,2048] trigger 0 recompiles."""
        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=505)
        mapping = lw[W.ernie_hc_attn_mapping]
        fn_t = mapping[:, :N_STREAMS].contiguous()
        base = torch.zeros((N_STREAMS,), dtype=torch.float32, device=DEVICE)
        scale = torch.ones((1,), dtype=torch.float32, device=DEVICE)
        embed_w = torch.randn((4096, DIM), dtype=torch.bfloat16, device=DEVICE)
        ranges = torch.tensor(
            [-10.0, 10.0, -20.0, 20.0], dtype=torch.float32, device=DEVICE
        )
        ts = torch.tensor([-0.1, 0.1, -0.01, 0.01], dtype=torch.float32, device=DEVICE)

        tracked_kernels = {
            "proj_sumsq_splitk": _mhc_mod._mhc_proj_sumsq_splitk_kernel,
            "pre_epilogue": _mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel,
            "post_n4": _mhc_mod._ernie_mhc_post_n4_kernel,
            "head_epilogue": _mhc_mod._ernie_mhc_head_epilogue_rmsnorm_kernel,
            "embed_expand": _mhc_mod._ernie_embed_stream_expand_kernel,
            "multimax_1d": _mhc_mod._ernie_multimax_1d_kernel,
        }

        counts_cold = {
            name: _triton_cache_size(k) for name, k in tracked_kernels.items()
        }
        for name, cnt in counts_cold.items():
            self.assertEqual(cnt, 0, f"{name} expected cold cache (0), got {cnt}")

        def _run_all(T: int) -> None:
            ids = torch.randint(0, 4096, (T,), dtype=torch.int64, device=DEVICE)
            x = ernie_embed_stream_expand(
                ids, embed_w, n=N_STREAMS, out_dtype=torch.float32
            )
            normed, h_post, h_res = ernie_mhc_pre_rmsnorm(
                x, mapping, alpha_vec, hc.bias, rms_norm.weight
            )
            ernie_mhc_post(x, h_res, h_post, normed, out=x)
            _ = ernie_mhc_head_rmsnorm(x, fn_t, base, scale, rms_norm.weight)
            logits = torch.randn(
                (T, TP_VOCAB_SHARD), dtype=torch.float32, device=DEVICE
            )
            ernie_multimax(logits, ranges, ts, out=logits)
            torch.cuda.synchronize()

        _run_all(3)
        counts_after_t3 = {
            name: _triton_cache_size(k) for name, k in tracked_kernels.items()
        }
        for name, cnt in counts_after_t3.items():
            self.assertGreater(cnt, 0, f"{name} did not compile at T=3")

        _run_all(19)
        counts_after_t19 = {
            name: _triton_cache_size(k) for name, k in tracked_kernels.items()
        }
        self.assertEqual(
            counts_after_t3,
            counts_after_t19,
            f"Triton recompiled between T=3 and T=19: {counts_after_t3} -> {counts_after_t19}",
        )

        for T in (1, 7, 16, 32, 128, 2048):
            _run_all(T)
        counts_after_all = {
            name: _triton_cache_size(k) for name, k in tracked_kernels.items()
        }
        self.assertEqual(
            counts_after_t3,
            counts_after_all,
            f"Triton recompiled across T sweep: {counts_after_t3} -> {counts_after_all}",
        )
        print(
            f"  [NO-RECOMPILE] cold={counts_cold} -> T=3={counts_after_t3} -> "
            f"T=[19,1,7,16,32,128,2048]={counts_after_all}"
        )

    def test_a1_pre_and_post_parity_fp32_and_bf16(self):
        """(a) Parity of ernie_mhc_pre_rmsnorm and ernie_mhc_post across T and stream dtypes."""
        for stream_dtype in (torch.float32, torch.bfloat16):
            args, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(
                seed=101, stream_dtype=stream_dtype
            )
            mapping = lw[W.ernie_hc_attn_mapping]
            bias = hc.bias
            ln_gamma = rms_norm.weight

            for idx, T in enumerate([1, 7, 128, 2048]):
                g = torch.Generator(device=DEVICE)
                g.manual_seed(1000 + idx)
                x = torch.randn(
                    (T, WIDTH), dtype=torch.float32, device=DEVICE, generator=g
                ).to(stream_dtype)
                sub_out = torch.randn(
                    (T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g
                )

                # Eager reference
                h_pre_ref, h_post_ref, h_res_ref = hc.compute_mappings(x)
                a_ref = hc.aggregate(x, h_pre_ref)
                normed_ref = rms_norm(a_ref)
                post_ref = hc.residual_update(h_res_ref, x, h_post_ref, sub_out)

                # Fused Triton: pre + rmsnorm
                normed_cand, h_post_cand, h_res_cand = ernie_mhc_pre_rmsnorm(
                    x,
                    mapping,
                    alpha_vec,
                    bias,
                    ln_gamma,
                    norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                    sinkhorn_iters=args.hc_sinkhorn_iters,
                    n=N_STREAMS,
                    dim=DIM,
                )

                post_err = float((h_post_cand - h_post_ref).abs().max().item())
                res_err = float((h_res_cand - h_res_ref).abs().max().item())
                self.assertLessEqual(
                    post_err,
                    1e-5,
                    f"h_post err {post_err} > 1e-5 at T={T}, {stream_dtype}",
                )
                self.assertLessEqual(
                    res_err,
                    1e-5,
                    f"h_res err {res_err} > 1e-5 at T={T}, {stream_dtype}",
                )
                # Sinkhorn invariants: non-negative, col-normalized last (sum(dim=-2) == 1),
                # and row sums match ErnieHyperConnection reference within 1e-5.
                self.assertGreaterEqual(float(h_res_cand.min().item()), 0.0)
                self.assertLessEqual(
                    float((h_res_cand.sum(dim=-2) - 1.0).abs().max().item()), 2e-5
                )
                self.assertLessEqual(
                    float(
                        (h_res_cand.sum(dim=-1) - h_res_ref.sum(dim=-1))
                        .abs()
                        .max()
                        .item()
                    ),
                    1e-5,
                )

                max_ulp, max_norm_abs = _assert_bf16_within_1_ulp(
                    normed_cand, normed_ref, f"pre_rmsnorm(T={T}, {stream_dtype})"
                )

                # Fused Triton: post (out-of-place AND in-place)
                post_cand = ernie_mhc_post(x, h_res_ref, h_post_ref, sub_out)
                x_inplace = x.clone()
                post_inplace = ernie_mhc_post(
                    x_inplace, h_res_ref, h_post_ref, sub_out, out=x_inplace
                )
                self.assertEqual(post_inplace.data_ptr(), x_inplace.data_ptr())
                self.assertTrue(torch.equal(post_cand, post_inplace))

                if stream_dtype == torch.float32:
                    post_upd_err = float((post_cand - post_ref).abs().max().item())
                    self.assertLessEqual(
                        post_upd_err, 1e-5, f"mhc_post fp32 err {post_upd_err} > 1e-5"
                    )
                else:
                    _, post_upd_err = _assert_bf16_within_1_ulp(
                        post_cand, post_ref, f"mhc_post_bf16(T={T})"
                    )

                print(
                    f"  [PARITY pre/post] dtype={stream_dtype} T={T:4d} | "
                    f"h_post_max={post_err:.2e} h_res_max={res_err:.2e} "
                    f"norm_ulp={max_ulp} norm_abs={max_norm_abs:.2e} post_abs={post_upd_err:.2e}"
                )

            # Also verify non-contiguous transposed mapping view [16384, 24] works without copy
            x_t = torch.randn((5, WIDTH), dtype=stream_dtype, device=DEVICE)
            n_c, hp_c, hr_c = ernie_mhc_pre_rmsnorm(
                x_t, hc.mapping_weight.t(), alpha_vec, bias, ln_gamma
            )
            n_r, hp_r, hr_r = ernie_mhc_pre_rmsnorm(
                x_t, mapping, alpha_vec, bias, ln_gamma
            )
            self.assertTrue(torch.equal(n_c, n_r))
            self.assertTrue(torch.equal(hp_c, hp_r))
            self.assertTrue(torch.equal(hr_c, hr_r))

    def test_a2_head_rmsnorm_parity_fp32_and_bf16(self):
        """(a) Parity of ernie_mhc_head_rmsnorm vs ErnieHcHead + ErnieRMSNorm."""
        g = torch.Generator(device=DEVICE)
        g.manual_seed(202)
        fn_t = torch.randn(
            (WIDTH, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g
        ) / math.sqrt(WIDTH)
        base = (
            torch.randn((N_STREAMS,), dtype=torch.float32, device=DEVICE, generator=g)
            * 0.2
        )
        scale = torch.tensor([0.9], dtype=torch.float32, device=DEVICE)
        ln_gamma = (
            torch.randn((DIM,), dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.2
            + 1.0
        ).to(torch.bfloat16)

        hc_head = ErnieHcHead(fn_t, base, scale, dim=DIM, n=N_STREAMS)
        final_norm = ErnieRMSNorm(ln_gamma, eps=1e-6)

        for stream_dtype in (torch.float32, torch.bfloat16):
            for idx, T in enumerate([1, 7, 128, 2048]):
                g_in = torch.Generator(device=DEVICE)
                g_in.manual_seed(2000 + idx)
                streams_3d = torch.randn(
                    (T, N_STREAMS, DIM),
                    dtype=torch.float32,
                    device=DEVICE,
                    generator=g_in,
                ).to(stream_dtype)

                xs = streams_3d.to(torch.float32)
                flat = xs.reshape(T, WIDTH)
                inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + hc_head.eps)
                mixes = torch.matmul(flat, hc_head.weight.to(torch.float32).t()) * inv
                pre = torch.sigmoid(mixes * hc_head.scale + hc_head.base) + hc_head.eps
                y_f32 = (xs * pre.unsqueeze(-1)).sum(dim=-2)
                ref_head_eager = y_f32.to(stream_dtype)
                cand_head = hc_head.head(streams_3d)
                if stream_dtype == torch.float32:
                    head_abs = float((cand_head - ref_head_eager).abs().max().item())
                    self.assertLessEqual(head_abs, 1e-5)
                else:
                    _assert_bf16_within_1_ulp(
                        cand_head,
                        ref_head_eager,
                        f"hc_head.head(T={T}, {stream_dtype})",
                    )
                ref = final_norm(ref_head_eager)
                cand_3d = ernie_mhc_head_rmsnorm(
                    streams_3d,
                    fn_t,
                    base,
                    scale,
                    ln_gamma,
                    norm_eps=1e-6,
                    hc_eps=1e-6,
                    n=N_STREAMS,
                    dim=DIM,
                )
                cand_2d = ernie_mhc_head_rmsnorm(
                    streams_3d.view(T, WIDTH),
                    fn_t,
                    base,
                    scale,
                    ln_gamma,
                    norm_eps=1e-6,
                    hc_eps=1e-6,
                    n=N_STREAMS,
                    dim=DIM,
                )
                self.assertTrue(torch.equal(cand_3d, cand_2d))
                if stream_dtype == torch.float32:
                    max_ulp, max_abs = _assert_bf16_within_1_ulp(
                        cand_3d, ref, f"head_rmsnorm(T={T}, {stream_dtype})"
                    )
                    print(
                        f"  [PARITY head]     dtype={stream_dtype} T={T:4d} | "
                        f"norm_ulp={max_ulp} norm_abs={max_abs:.2e}"
                    )
                else:
                    # ErnieHcHead.head(bf16) rounds intermediate y to bf16 before
                    # final_norm; a <=5e-6 FP32 16384-dot reduction tie at a y_bf16
                    # midpoint flips y_bf16 by 1 ULP, which gamma*inv_rms can map across
                    # a binade to 2 ULPs. Qualify against the +-5e-6 pre-cast tie envelope.
                    ref_lo = final_norm((y_f32 - 5e-6).to(torch.bfloat16))
                    ref_hi = final_norm((y_f32 + 5e-6).to(torch.bfloat16))
                    env_min = torch.minimum(torch.minimum(ref, ref_lo), ref_hi)
                    env_max = torch.maximum(torch.maximum(ref, ref_lo), ref_hi)
                    nearest = torch.maximum(env_min, torch.minimum(env_max, cand_3d))
                    qual_ulp, _ = _assert_bf16_within_1_ulp(
                        cand_3d, nearest, f"head_rmsnorm_bf16_tie_qual(T={T})"
                    )
                    raw_int_ulp = int(
                        (_bf16_ordered_int(cand_3d) - _bf16_ordered_int(ref))
                        .abs()[ref.float().abs() >= 1e-3]
                        .max()
                        .item()
                    )
                    max_abs = float((cand_3d.float() - ref.float()).abs().max().item())
                    print(
                        f"  [PARITY head]     dtype={stream_dtype} T={T:4d} | "
                        f"tie_qual_ulp={qual_ulp} raw_ulp={raw_int_ulp} norm_abs={max_abs:.2e}"
                    )

    def test_a3_embed_stream_expand_and_multimax_parity(self):
        """(a) Parity of ernie_embed_stream_expand and ernie_multimax across T in [1, 7, 128, 2048]."""
        g = torch.Generator(device=DEVICE)
        g.manual_seed(303)
        # Use a realistic vocab slice for fast embed weight init, plus full 201216 for multimax
        embed_vocab = 32768
        embed_w = torch.randn(
            (embed_vocab, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g
        )
        ranges = torch.tensor(
            [-12.0, 12.0, -20.0, 20.0], dtype=torch.float32, device=DEVICE
        )
        ts = torch.tensor(
            [-0.15, 0.12, -0.02, 0.03], dtype=torch.float32, device=DEVICE
        )

        for out_dtype in (torch.float32, torch.bfloat16):
            for idx, T in enumerate([1, 7, 128, 2048]):
                ids = torch.randint(
                    0, embed_vocab, (T,), dtype=torch.int64, device=DEVICE
                )
                ref_emb = (
                    F.embedding(ids, embed_w)
                    .to(out_dtype)
                    .unsqueeze(1)
                    .expand(T, N_STREAMS, DIM)
                    .reshape(T, WIDTH)
                    .contiguous()
                )
                cand_emb = ernie_embed_stream_expand(
                    ids, embed_w, n=N_STREAMS, out_dtype=out_dtype
                )
                self.assertTrue(
                    torch.equal(cand_emb, ref_emb),
                    f"embed_stream_expand mismatch at T={T}, {out_dtype}",
                )

                # With mask_pos0_positions (including negative sentinel id at pos==0)
                pos = torch.arange(T, dtype=torch.int64, device=DEVICE) % 4
                ids_masked = ids.clone()
                ids_masked[pos == 0] = -1
                ref_masked = ref_emb.clone()
                ref_masked[pos == 0] = 0
                cand_masked = ernie_embed_stream_expand(
                    ids_masked,
                    embed_w,
                    n=N_STREAMS,
                    out_dtype=out_dtype,
                    mask_pos0_positions=pos,
                )
                self.assertTrue(
                    torch.equal(cand_masked, ref_masked),
                    f"embed_stream_expand mask_pos0 mismatch at T={T}, {out_dtype}",
                )

        # MultiMax across T in [1, 7, 128, 2048] at full V=201216 and TP shard V=25152
        for vocab in (VOCAB_SIZE, TP_VOCAB_SHARD):
            for idx, T in enumerate([1, 7, 128, 2048]):
                g_mm = torch.Generator(device=DEVICE)
                g_mm.manual_seed(4000 + idx)
                logits = (
                    torch.randn(
                        (T, vocab), dtype=torch.float32, device=DEVICE, generator=g_mm
                    )
                    * 15.0
                )
                ref_mm = multimax(logits, ranges, ts)
                cand_mm = ernie_multimax(logits, ranges, ts)
                mm_err = float((cand_mm - ref_mm).abs().max().item())
                self.assertLessEqual(
                    mm_err, 1e-5, f"multimax err {mm_err} > 1e-5 at T={T}, V={vocab}"
                )

                # In-place check
                logits_inplace = logits.clone()
                ret = ernie_multimax(logits_inplace, ranges, ts, out=logits_inplace)
                self.assertEqual(ret.data_ptr(), logits_inplace.data_ptr())
                self.assertTrue(torch.equal(ret, cand_mm))
                print(
                    f"  [PARITY multimax] V={vocab:6d} T={T:4d} | max_abs={mm_err:.2e}"
                )
                del logits, ref_mm, cand_mm, logits_inplace, ret

    def test_c_cuda_graph_capture_and_replay_mutated_inputs(self):
        """(c) CUDA Graph capture + replay with mutated inputs yields B == 0 bitwise parity."""
        for stream_dtype in (torch.float32, torch.bfloat16):
            _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(
                seed=606, stream_dtype=stream_dtype
            )
            mapping = lw[W.ernie_hc_attn_mapping]
            fn_t = torch.randn(
                (WIDTH, N_STREAMS), dtype=torch.float32, device=DEVICE
            ) / math.sqrt(WIDTH)
            base = torch.randn((N_STREAMS,), dtype=torch.float32, device=DEVICE) * 0.1
            scale = torch.tensor([0.8], dtype=torch.float32, device=DEVICE)
            embed_w = torch.randn((8192, DIM), dtype=torch.bfloat16, device=DEVICE)
            ranges = torch.tensor(
                [-10.0, 10.0, -18.0, 18.0], dtype=torch.float32, device=DEVICE
            )
            ts = torch.tensor(
                [-0.12, 0.11, -0.02, 0.02], dtype=torch.float32, device=DEVICE
            )

            T = 8
            static_ids = torch.randint(0, 8192, (T,), dtype=torch.int64, device=DEVICE)
            static_pos = torch.arange(T, dtype=torch.int64, device=DEVICE)
            static_sub = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            static_logits = (
                torch.randn((T, VOCAB_SIZE), dtype=torch.float32, device=DEVICE) * 12.0
            )

            def _pipeline():
                x_s = ernie_embed_stream_expand(
                    static_ids,
                    embed_w,
                    n=N_STREAMS,
                    out_dtype=stream_dtype,
                    mask_pos0_positions=static_pos,
                )
                normed, h_post, h_res = ernie_mhc_pre_rmsnorm(
                    x_s, mapping, alpha_vec, hc.bias, rms_norm.weight
                )
                ernie_mhc_post(x_s, h_res, h_post, static_sub, out=x_s)
                final_h = ernie_mhc_head_rmsnorm(
                    x_s, fn_t, base, scale, rms_norm.weight
                )
                mm_out = ernie_multimax(static_logits, ranges, ts)
                return x_s, normed, h_post, h_res, final_h, mm_out

            # Warmup outside graph
            for _ in range(3):
                _ = _pipeline()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_x, g_normed, g_hpost, g_hres, g_final, g_mm = _pipeline()
            torch.cuda.synchronize()

            # Mutate ALL static inputs after capture
            new_ids = torch.randint(0, 8192, (T,), dtype=torch.int64, device=DEVICE)
            new_pos = torch.tensor(
                [2, 0, 5, 1, 0, 3, 4, 7], dtype=torch.int64, device=DEVICE
            )
            new_sub = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            new_logits = (
                torch.randn((T, VOCAB_SIZE), dtype=torch.float32, device=DEVICE) * 15.0
            )

            static_ids.copy_(new_ids)
            static_pos.copy_(new_pos)
            static_sub.copy_(new_sub)
            static_logits.copy_(new_logits)

            graph.replay()
            torch.cuda.synchronize()

            replay_snap = (
                g_x.clone(),
                g_normed.clone(),
                g_hpost.clone(),
                g_hres.clone(),
                g_final.clone(),
                g_mm.clone(),
            )

            eager_triton = _pipeline()
            torch.cuda.synchronize()

            for name, r_t, e_t in zip(
                ("x_post", "normed", "h_post", "h_res", "final_h", "multimax"),
                replay_snap,
                eager_triton,
            ):
                b_diff = float((r_t.float() - e_t.float()).abs().max().item())
                self.assertEqual(
                    b_diff,
                    0.0,
                    f"CUDA Graph replay drift B={b_diff} != 0 on {name} ({stream_dtype})",
                )
                self.assertTrue(torch.equal(r_t, e_t))
            print(
                f"  [CUDA-GRAPH] dtype={stream_dtype} T={T} mutated replay B == 0.0 across all 6 outputs"
            )

    def test_d_zero_aten_gpu_compute_or_copy_kernels(self):
        """(d) torch.profiler proves 0 aten:: GPU compute/copy/memset kernels in all 5 functions."""
        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=707)
        mapping = lw[W.ernie_hc_attn_mapping]
        fn_t = mapping[:, :N_STREAMS].contiguous()
        base = torch.zeros((N_STREAMS,), dtype=torch.float32, device=DEVICE)
        scale = torch.ones((1,), dtype=torch.float32, device=DEVICE)
        embed_w = torch.randn((8192, DIM), dtype=torch.bfloat16, device=DEVICE)
        ranges = torch.tensor(
            [-10.0, 10.0, -18.0, 18.0], dtype=torch.float32, device=DEVICE
        )
        ts = torch.tensor(
            [-0.12, 0.11, -0.02, 0.02], dtype=torch.float32, device=DEVICE
        )

        T = 32
        ids = torch.randint(0, 8192, (T,), dtype=torch.int64, device=DEVICE)
        pos = torch.arange(T, dtype=torch.int64, device=DEVICE)
        x = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
        sub_out = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
        logits = torch.randn((T, VOCAB_SIZE), dtype=torch.float32, device=DEVICE)

        # Warmup
        _, h_post, h_res = ernie_mhc_pre_rmsnorm(
            x, mapping, alpha_vec, hc.bias, rms_norm.weight
        )
        _ = ernie_mhc_post(x, h_res, h_post, sub_out)
        _ = ernie_mhc_head_rmsnorm(x, fn_t, base, scale, rms_norm.weight)
        _ = ernie_embed_stream_expand(
            ids, embed_w, n=N_STREAMS, out_dtype=torch.float32, mask_pos0_positions=pos
        )
        _ = ernie_multimax(logits, ranges, ts)
        torch.cuda.synchronize()

        cases = [
            (
                "ernie_mhc_pre_rmsnorm",
                2,
                lambda: ernie_mhc_pre_rmsnorm(
                    x, mapping, alpha_vec, hc.bias, rms_norm.weight
                ),
            ),
            ("ernie_mhc_post", 1, lambda: ernie_mhc_post(x, h_res, h_post, sub_out)),
            (
                "ernie_mhc_head_rmsnorm",
                2,
                lambda: ernie_mhc_head_rmsnorm(x, fn_t, base, scale, rms_norm.weight),
            ),
            (
                "ernie_embed_stream_expand",
                1,
                lambda: ernie_embed_stream_expand(
                    ids,
                    embed_w,
                    n=N_STREAMS,
                    out_dtype=torch.float32,
                    mask_pos0_positions=pos,
                ),
            ),
            ("ernie_multimax", 1, lambda: ernie_multimax(logits, ranges, ts)),
        ]

        allowed_cpu_meta_aten = {
            "aten::empty",
            "aten::empty_like",
            "aten::empty_strided",
            "aten::view",
            "aten::as_strided",
            "aten::reshape",
            "aten::_unsafe_view",
            "aten::transpose",
            "aten::t",
        }

        for name, expected_gpu_kernels, fn in cases:
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
            ) as prof:
                _ = fn()
                torch.cuda.synchronize()

            cuda_events = [
                e
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            cuda_names = [e.name for e in cuda_events]
            self.assertEqual(
                len(cuda_events),
                expected_gpu_kernels,
                f"{name}: expected {expected_gpu_kernels} GPU kernels, got {len(cuda_events)}: {cuda_names}",
            )
            for cname in cuda_names:
                lower = cname.lower()
                self.assertTrue(
                    cname.startswith("_mhc_") or cname.startswith("_ernie_"),
                    f"{name}: non-Triton GPU event detected: {cname}",
                )
                for bad in (
                    "at::native",
                    "aten",
                    "memcpy",
                    "memset",
                    "cublas",
                    "cutlass",
                ):
                    self.assertNotIn(bad, lower, f"{name}: forbidden GPU event {cname}")

            cpu_aten = [
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CPU
                and e.name.startswith("aten::")
            ]
            bad_cpu_aten = [op for op in cpu_aten if op not in allowed_cpu_meta_aten]
            self.assertEqual(
                bad_cpu_aten,
                [],
                f"{name}: forbidden aten:: compute/copy ops invoked: {bad_cpu_aten}",
            )
            print(
                f"  [PROFILER] {name:26s} | gpu_kernels={cuda_names} | aten_compute_copy=0"
            )

        # Contrast with eager ErnieHyperConnection + ErnieRMSNorm
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        ) as eager_prof:
            hp_e, hpo_e, hr_e = hc.compute_mappings(x)
            _ = rms_norm(hc.aggregate(x, hp_e))
            _ = hc.residual_update(hr_e, x, hpo_e, sub_out)
            torch.cuda.synchronize()
        eager_gpu_cnt = sum(
            1
            for e in eager_prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        )
        print(
            f"  [PROFILER contrast] eager (1 sublayer mHC pre+norm+post) = {eager_gpu_cnt} GPU kernels "
            f"(x86 sublayers/step = {eager_gpu_cnt * 86} GPU kernels) vs fused Triton = 3 GPU kernels (x86 = 258)"
        )

    def test_f_mhc_pre_rmsnorm_emit_fp8_ue8m0_parity_and_no_recompile(self):
        """(f) Bitwise parity & zero-recompile of fused emit_fp8_ue8m0=True vs fp8_group_quant_1x128 across SM90/SM100/SM120."""
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )

        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=909)
        mapping = lw[W.ernie_hc_attn_mapping]
        major, _ = torch.cuda.get_device_capability()
        expect_fp8 = has_deep_gemm() and major >= 9
        use_e8m0 = is_deep_gemm_e8m0_used()
        expected_scale_dtype = torch.int32 if use_e8m0 else torch.float32

        # T == 0 edge case
        x0 = torch.empty((0, WIDTH), dtype=torch.float32, device=DEVICE)
        n0, hp0, hr0, pq0 = ernie_mhc_pre_rmsnorm(
            x0, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
        )
        self.assertEqual(n0.shape, (0, DIM))
        if expect_fp8:
            self.assertIsNotNone(pq0)
            assert pq0 is not None
            self.assertEqual(pq0[0].shape, (0, DIM))
            self.assertEqual(pq0[1].dtype, expected_scale_dtype)

        # Warm up first T, then assert 0 new Triton compilations across dynamic T
        x_warm = torch.randn((3, WIDTH), dtype=torch.float32, device=DEVICE)
        ernie_mhc_pre_rmsnorm(
            x_warm, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
        )
        cache_before = _triton_cache_size(
            _mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel
        )

        for T in (1, 3, 4, 17, 64):
            x = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
            normed, h_post, h_res, prequant = ernie_mhc_pre_rmsnorm(
                x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
            )
            normed_ref, h_post_ref, h_res_ref = ernie_mhc_pre_rmsnorm(
                x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=False
            )
            _assert_bf16_within_1_ulp(normed, normed_ref, f"emit_fp8 normed T={T}")
            self.assertTrue(torch.equal(h_post, h_post_ref))
            self.assertTrue(torch.equal(h_res, h_res_ref))
            if expect_fp8:
                self.assertIsNotNone(prequant)
                assert prequant is not None
                fp8_cand, scale_cand = prequant
                self.assertEqual(scale_cand.dtype, expected_scale_dtype)
                self.assertEqual(scale_cand.stride(), (1, ((T + 3) // 4) * 4))
                fp8_ref, scale_ref = fp8_group_quant_1x128(normed, scale_ue8m0=use_e8m0)
                self.assertTrue(
                    torch.equal(fp8_cand.view(torch.uint8), fp8_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(scale_cand, scale_ref))
                self.assertEqual(scale_cand.stride(), scale_ref.stride())

        cache_after = _triton_cache_size(
            _mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel
        )
        self.assertEqual(cache_before, cache_after)

    def test_g_large_t4096_l2_epilogue_parity_and_zero_aten(self):
        """Verify T >= 4096 SGEMM + L2-resident 1-pass epilogue parity and zero ATen ops."""
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )

        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=1409)
        mapping = lw[W.ernie_hc_attn_mapping]
        major, _ = torch.cuda.get_device_capability()
        expect_fp8 = has_deep_gemm() and major >= 9
        use_e8m0 = is_deep_gemm_e8m0_used()
        expected_scale_dtype = torch.int32 if use_e8m0 else torch.float32
        T = 4096
        g = torch.Generator(device=DEVICE)
        g.manual_seed(4096)
        x = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE, generator=g)

        h_pre_ref, h_post_ref, h_res_ref = hc.compute_mappings(x)
        normed_ref = rms_norm(hc.aggregate(x, h_pre_ref))

        normed, h_post, h_res, prequant = ernie_mhc_pre_rmsnorm(
            x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
        )
        _assert_bf16_within_1_ulp(normed, normed_ref, "T=4096 normed")
        self.assertLess((h_post - h_post_ref).abs().max().item(), 1e-5)
        self.assertLess((h_res - h_res_ref).abs().max().item(), 1e-5)
        if expect_fp8:
            self.assertIsNotNone(prequant)
            assert prequant is not None
            fp8_cand, scale_cand = prequant
            self.assertEqual(scale_cand.dtype, expected_scale_dtype)
            fp8_ref, scale_ref = fp8_group_quant_1x128(normed, scale_ue8m0=use_e8m0)
            self.assertTrue(
                torch.equal(fp8_cand.view(torch.uint8), fp8_ref.view(torch.uint8))
            )
            self.assertTrue(torch.equal(scale_cand, scale_ref))

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            ernie_mhc_pre_rmsnorm(
                x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
            )
        torch.cuda.synchronize()
        aten_ops = [
            e.key
            for e in prof.key_averages()
            if e.device_time_total > 0 and "at::native" in e.key
        ]
        self.assertEqual(aten_ops, [])

    def test_h_mhc_pre_rmsnorm_dim5120_and_scale_contract(self):
        """Verify dim == 5120 (BLOCK_C=8192 masked) parity, FP8 scale contract, and zero ATen."""
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )

        dim_5120 = 5120
        width_5120 = N_STREAMS * dim_5120
        m_out = N_STREAMS * N_STREAMS + 2 * N_STREAMS
        g = torch.Generator(device=DEVICE)
        g.manual_seed(5120)
        args = Ernie55Args(
            dim=dim_5120,
            hc_mult=N_STREAMS,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            norm_eps=1e-6,
        )
        mapping = torch.randn(
            (width_5120, m_out), dtype=torch.float32, device=DEVICE, generator=g
        ) / math.sqrt(width_5120)
        alpha_pre = torch.tensor([0.85], dtype=torch.float32, device=DEVICE)
        alpha_post = torch.tensor([0.65], dtype=torch.float32, device=DEVICE)
        alpha_res = torch.tensor([1.15], dtype=torch.float32, device=DEVICE)
        bias = (
            torch.randn((m_out,), dtype=torch.float32, device=DEVICE, generator=g)
            * 0.25
        )
        ln_gamma = (
            torch.randn((dim_5120,), dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.2
            + 1.0
        ).to(torch.bfloat16)
        lw = {
            W.ernie_hc_attn_mapping: mapping,
            W.ernie_hc_attn_alpha_pre: alpha_pre,
            W.ernie_hc_attn_alpha_post: alpha_post,
            W.ernie_hc_attn_alpha_res: alpha_res,
            W.ernie_hc_attn_bias: bias,
        }
        hc = ErnieHyperConnection(args, lw, "attn", stream_dtype=torch.float32)
        rms_norm = ErnieRMSNorm(ln_gamma, args.norm_eps)
        alpha_vec = pack_ernie_hc_alpha(alpha_pre, alpha_post, alpha_res, n=N_STREAMS)

        major, _ = torch.cuda.get_device_capability()
        expect_fp8 = has_deep_gemm() and major >= 9
        use_e8m0 = is_deep_gemm_e8m0_used()
        expected_dtype = torch.int32 if use_e8m0 else torch.float32
        expected_scale_cols = 10 if use_e8m0 else 40

        for T in (1, 7, 64):
            x = torch.randn(
                (T, width_5120), dtype=torch.float32, device=DEVICE, generator=g
            )
            h_pre_ref, h_post_ref, h_res_ref = hc.compute_mappings(x)
            normed_ref = rms_norm(hc.aggregate(x, h_pre_ref))

            normed, h_post, h_res, prequant = ernie_mhc_pre_rmsnorm(
                x,
                mapping,
                alpha_vec,
                hc.bias,
                ln_gamma,
                norm_eps=args.norm_eps,
                hc_eps=args.hc_eps,
                sinkhorn_iters=args.hc_sinkhorn_iters,
                n=N_STREAMS,
                dim=dim_5120,
                emit_fp8_ue8m0=True,
            )
            _assert_bf16_within_1_ulp(normed, normed_ref, f"dim5120 T={T}")
            self.assertLessEqual(float((h_post - h_post_ref).abs().max().item()), 1e-5)
            self.assertLessEqual(float((h_res - h_res_ref).abs().max().item()), 1e-5)
            if expect_fp8:
                self.assertIsNotNone(prequant)
                assert prequant is not None
                fp8_cand, scale_cand = prequant
                self.assertEqual(fp8_cand.shape, (T, dim_5120))
                self.assertEqual(scale_cand.dtype, expected_dtype)
                self.assertEqual(scale_cand.shape, (T, expected_scale_cols))
                self.assertEqual(scale_cand.stride(), (1, ((T + 3) // 4) * 4))
                fp8_ref, scale_ref = fp8_group_quant_1x128(normed, scale_ue8m0=use_e8m0)
                self.assertTrue(
                    torch.equal(fp8_cand.view(torch.uint8), fp8_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(scale_cand, scale_ref))

    def test_i_block_dense_and_moe_parity_fp32_and_bf16(self):
        """Fused vs eager Ernie55Block (layer 0 dense & layer 1 MoE, FP32 & BF16) across T in [1,7,128,1024]."""
        if not has_deep_gemm():
            self.skipTest("DeepGEMM required for fused Ernie55Block parity test")
        args = Ernie55Args(
            vocab_size=8192,
            dim=4096,
            n_layers=2,
            n_mtp_layers=1,
            h_heads=8,
            h_head_dim=512,
            h_q_lora_rank=512,
            h_rope_head_dim=64,
            o_groups=4,
            o_lora_rank=256,
            window_size=128,
            compress_ratio=128,
            d_heads=8,
            d_q_lora_rank=512,
            d_kv_lora_rank=512,
            d_qk_nope_head_dim=192,
            d_qk_rope_head_dim=64,
            d_v_head_dim=256,
            index_n_heads=8,
            index_head_dim=128,
            index_topk=64,
            moe_inter_dim=2048,
            moe_latent_size=2048,
            n_routed_experts=32,
            n_activated_experts=10,
            n_shared_experts=1,
            route_scale=3.0,
            norm_topk_prob=True,
            inter_dim=14336,
            first_k_dense=1,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            norm_eps=1e-6,
            compress_ratios=[128, -2],
        )
        width = args.hc_mult * args.dim
        for layer_id, is_moe, label in (
            (0, False, "dense_mlp_l0"),
            (1, True, "latent_moe_l1"),
        ):
            lw = _build_block_layer_weights(
                args, is_moe=is_moe, seed=310 + layer_id * 90
            )
            eager_blk = Ernie55Block(args, lw, layer_id, use_fused=False)
            fused_blk = Ernie55Block(args, lw, layer_id, use_fused=True)
            self.assertFalse(eager_blk.use_fused)
            self.assertTrue(fused_blk.use_fused)
            for stream_dtype in (torch.float32, torch.bfloat16):
                eager_blk.stream_dtype = stream_dtype
                fused_blk.stream_dtype = stream_dtype
                for idx, T in enumerate((1, 7, 128, 1024)):
                    g = torch.Generator(device=DEVICE)
                    g.manual_seed(1100 + layer_id * 100 + idx)
                    x_ref = torch.randn(
                        (T, width), device=DEVICE, dtype=torch.float32, generator=g
                    ).to(stream_dtype)
                    x_cand = x_ref.clone()
                    x_ptr_before = x_cand.data_ptr()

                    out_ref = eager_blk.forward_with_attn(x_ref, _dummy_triton_attn)
                    out_cand = fused_blk.forward_with_attn(x_cand, _dummy_triton_attn)

                    self.assertEqual(out_cand.dtype, stream_dtype)
                    self.assertEqual(out_ref.dtype, stream_dtype)
                    self.assertEqual(out_cand.data_ptr(), x_ptr_before)
                    cos = _cosine_sim(out_cand, out_ref)
                    max_diff = float(
                        (out_cand.float() - out_ref.float()).abs().max().item()
                    )
                    self.assertGreater(
                        cos,
                        0.999,
                        f"{label} {stream_dtype} T={T}: cos={cos:.6f} <= 0.999 (max_diff={max_diff:.4e})",
                    )

    @torch.inference_mode()
    def test_k_fused_mhc_post_pre_rmsnorm_parity_and_cudagraph(self) -> None:
        """Verify fused ernie_mhc_post_pre_rmsnorm matches post + pre_rmsnorm (<=1 BF16 ULP, CG safe)."""
        from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
            ernie_mhc_post_pre_rmsnorm,
        )

        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=919)
        mapping = lw[W.ernie_hc_attn_mapping]
        for stream_dtype in (torch.float32, torch.bfloat16):
            for T in (1, 2, 4, 8, 16, 32, 64):
                g = torch.Generator(device=DEVICE)
                g.manual_seed(919 + T * 17)
                x = torch.randn(
                    (T, WIDTH), dtype=torch.float32, device=DEVICE, generator=g
                ).to(stream_dtype)
                h_res = torch.softmax(
                    torch.randn(
                        (T, N_STREAMS, N_STREAMS),
                        dtype=torch.float32,
                        device=DEVICE,
                        generator=g,
                    ),
                    dim=-1,
                )
                h_post = (
                    torch.rand(
                        (T, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g
                    )
                    * 2.0
                )
                y = torch.randn(
                    (T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g
                )

                x_ref = ernie_mhc_post(x, h_res, h_post, y)
                ref_norm, ref_hp, ref_hr, ref_pq = ernie_mhc_pre_rmsnorm(
                    x_ref,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    emit_fp8_ue8m0=True,
                )

                x_f, f_norm, f_hp, f_hr, f_pq = ernie_mhc_post_pre_rmsnorm(
                    x,
                    h_res,
                    h_post,
                    y,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out_dtype=stream_dtype,
                    emit_fp8_ue8m0=True,
                )
                self.assertTrue(torch.equal(x_f, x_ref))
                _assert_bf16_within_1_ulp(
                    f_norm, ref_norm, f"fused_post_pre {stream_dtype} T={T}"
                )
                self.assertLessEqual(float((f_hp - ref_hp).abs().max().item()), 1e-4)
                self.assertLessEqual(float((f_hr - ref_hr).abs().max().item()), 1e-4)
                if ref_pq is not None and f_pq is not None:
                    self.assertEqual(f_pq[0].shape, ref_pq[0].shape)
                    self.assertEqual(f_pq[1].shape, ref_pq[1].shape)

        # CUDA Graph capture + live replay across T=4 (FMA path) and T=16 (dot path)
        for T in (4, 16):
            x_cg = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
            x_out = torch.empty_like(x_cg)
            h_res_cg = torch.softmax(
                torch.randn(
                    (T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE
                ),
                dim=-1,
            )
            h_post_cg = (
                torch.rand((T, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
            )
            y_cg = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            # Warmup
            _ = ernie_mhc_post_pre_rmsnorm(
                x_cg,
                h_res_cg,
                h_post_cg,
                y_cg,
                mapping,
                alpha_vec,
                hc.bias,
                rms_norm.weight,
                out=x_out,
                emit_fp8_ue8m0=True,
            )
            torch.cuda.synchronize(DEVICE)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_x, cg_norm, cg_hp, cg_hr, _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg,
                    h_res_cg,
                    h_post_cg,
                    y_cg,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out=x_out,
                    emit_fp8_ue8m0=True,
                )
            # Mutate inputs and replay
            x_cg.normal_()
            y_cg.normal_()
            graph.replay()
            torch.cuda.synchronize(DEVICE)
            ref_x = ernie_mhc_post(x_cg, h_res_cg, h_post_cg, y_cg)
            ref_n, ref_hp, ref_hr, _ = ernie_mhc_pre_rmsnorm(
                ref_x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
            )
            self.assertTrue(torch.equal(cg_x, ref_x))
            _assert_bf16_within_1_ulp(cg_norm, ref_n, f"fused_post_pre CG T={T}")

    def test_l_sm103_prefill_parity(self) -> None:
        """SM103 P1 prefill direct fused mHC post+pre+rmsnorm parity and zero-recompile check."""
        if tuple(torch.cuda.get_device_capability()) != (10, 3):
            self.skipTest("SM103-only verification")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )
        from rtp_llm.models_py.modules.ernie55.hc_kernels import (
            ernie_mhc_post_pre_rmsnorm,
        )

        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=1503)
        mapping = lw[W.ernie_hc_attn_mapping]
        expect_fp8 = has_deep_gemm()
        use_e8m0 = is_deep_gemm_e8m0_used()

        # 1. Verify ErnieHcHead.head CUDA path launches 2 Triton kernels & 0 aten compute kernels
        fn_t = mapping[:, :N_STREAMS].contiguous()
        base = torch.zeros((N_STREAMS,), dtype=torch.float32, device=DEVICE)
        scale = torch.ones((1,), dtype=torch.float32, device=DEVICE)
        hc_head = ErnieHcHead(fn_t, base, scale, dim=DIM, n=N_STREAMS)
        x_head = torch.randn((32, N_STREAMS, DIM), dtype=torch.float32, device=DEVICE)
        _ = hc_head.head(x_head)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof_head:
            _ = hc_head.head(x_head)
            torch.cuda.synchronize()
        head_events = [
            e.name
            for e in prof_head.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        self.assertEqual(len(head_events), 2, f"hc_head events: {head_events}")
        self.assertTrue(
            all(n.startswith("_mhc_") or n.startswith("_ernie_") for n in head_events),
            f"hc_head non-Triton event: {head_events}",
        )

        # 2. Strict parity across Prefill T & both FP32/BF16 + FP8 + aux_out
        g = torch.Generator(device=DEVICE)
        g.manual_seed(2026)
        for stream_dtype in (torch.float32, torch.bfloat16):
            for T in (1024, 4096, 16384):
                x = torch.randn(
                    (T, WIDTH), dtype=stream_dtype, device=DEVICE, generator=g
                )
                sub_out = torch.randn(
                    (T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g
                )
                h_res = torch.softmax(
                    torch.randn(
                        (T, N_STREAMS, N_STREAMS),
                        dtype=torch.float32,
                        device=DEVICE,
                        generator=g,
                    ),
                    dim=-1,
                )
                h_post = (
                    torch.rand(
                        (T, N_STREAMS),
                        dtype=torch.float32,
                        device=DEVICE,
                        generator=g,
                    )
                    * 2.0
                )
                aux_cand = torch.empty((T, DIM), dtype=torch.bfloat16, device=DEVICE)
                x_out = torch.empty_like(x)
                f_x, f_norm, f_hp, f_hr, f_pq = ernie_mhc_post_pre_rmsnorm(
                    x,
                    h_res,
                    h_post,
                    sub_out,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out=x_out,
                    emit_fp8_ue8m0=True,
                    aux_out=aux_cand,
                )
                x_ref = ernie_mhc_post(x, h_res, h_post, sub_out)
                self.assertTrue(torch.equal(f_x, x_ref))
                ref_hp_pre, ref_hp, ref_hr = hc.compute_mappings(x_ref)
                ref_norm = rms_norm(hc.aggregate(x_ref, ref_hp_pre))
                _assert_bf16_within_1_ulp(
                    f_norm, ref_norm, f"SM103 prefill {stream_dtype} T={T}"
                )
                self.assertLessEqual(float((f_hp - ref_hp).abs().max().item()), 5e-5)
                self.assertLessEqual(float((f_hr - ref_hr).abs().max().item()), 5e-5)
                if expect_fp8 and f_pq is not None:
                    fp8_ref, sc_ref = fp8_group_quant_1x128(
                        f_norm, scale_ue8m0=use_e8m0
                    )
                    self.assertTrue(
                        torch.equal(
                            f_pq[0].view(torch.uint8), fp8_ref.view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(f_pq[1], sc_ref))
                aux_ref = (
                    x_ref.view(T, N_STREAMS, DIM).float().mean(dim=1).to(torch.bfloat16)
                )
                _assert_bf16_within_1_ulp(
                    aux_cand, aux_ref, f"SM103 prefill aux {stream_dtype} T={T}"
                )

        # 3. Verify 0 Ozaki / BMM / at::native kernels on SM103 prefill & 0 recompile across dynamic T
        x4k = torch.randn((4096, WIDTH), dtype=torch.float32, device=DEVICE)
        s4k = torch.randn((4096, DIM), dtype=torch.bfloat16, device=DEVICE)
        hr4k = torch.softmax(
            torch.randn(
                (4096, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE
            ),
            dim=-1,
        )
        hp4k = torch.rand((4096, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
        _ = ernie_mhc_post_pre_rmsnorm(
            x4k,
            hr4k,
            hp4k,
            s4k,
            mapping,
            alpha_vec,
            hc.bias,
            rms_norm.weight,
            emit_fp8_ue8m0=True,
        )
        torch.cuda.synchronize()
        tc_cache_before = _triton_cache_size(
            _mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel
        )
        epi_cache_before = _triton_cache_size(
            _mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel
        )
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof_p1:
            _ = ernie_mhc_post_pre_rmsnorm(
                x4k,
                hr4k,
                hp4k,
                s4k,
                mapping,
                alpha_vec,
                hc.bias,
                rms_norm.weight,
                emit_fp8_ue8m0=True,
            )
            torch.cuda.synchronize()
        p1_events = [
            e.name
            for e in prof_p1.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        self.assertEqual(
            len(p1_events), 2, f"SM103 P1 expected 2 kernels, got {p1_events}"
        )
        self.assertTrue(
            any(
                "_ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel" in n for n in p1_events
            ),
            f"SM103 P1 missing tc_sm103 kernel: {p1_events}",
        )
        self.assertTrue(
            any("_ernie_mhc_pre_epilogue_rmsnorm_kernel" in n for n in p1_events),
            f"SM103 P1 missing pre_epilogue kernel: {p1_events}",
        )

        for tdyn in (1025, 4097, 8193):
            xd = torch.randn((tdyn, WIDTH), dtype=torch.float32, device=DEVICE)
            sd = torch.randn((tdyn, DIM), dtype=torch.bfloat16, device=DEVICE)
            hrd = hr4k[:tdyn] if tdyn <= 4096 else hr4k.repeat(3, 1, 1)[:tdyn]
            hpd = hp4k[:tdyn] if tdyn <= 4096 else hp4k.repeat(3, 1)[:tdyn]
            _ = ernie_mhc_post_pre_rmsnorm(
                xd,
                hrd,
                hpd,
                sd,
                mapping,
                alpha_vec,
                hc.bias,
                rms_norm.weight,
                emit_fp8_ue8m0=True,
            )
        self.assertEqual(
            tc_cache_before,
            _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel),
        )
        self.assertEqual(
            epi_cache_before,
            _triton_cache_size(_mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel),
        )

    def test_m_sm103_decode_multi_cta_parity(self) -> None:
        """SM103 D5 multi-CTA decode parity, CUDA Graph replay, and zero-recompile."""
        if tuple(torch.cuda.get_device_capability()) != (10, 3):
            self.skipTest("SM103-only verification")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )
        from rtp_llm.models_py.modules.ernie55.hc_kernels import (
            ernie_mhc_post_pre_rmsnorm,
        )

        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=1603)
        mapping = lw[W.ernie_hc_attn_mapping]
        expect_fp8 = has_deep_gemm()
        use_e8m0 = is_deep_gemm_e8m0_used()

        # 1. Parity across all SM103 decode regimes: tiny T<=8 (FMA), medium 8<T<=256 (split-C), T=512
        g = torch.Generator(device=DEVICE)
        g.manual_seed(3031)
        for stream_dtype in (torch.float32, torch.bfloat16):
            for T in (1, 4, 8, 16, 32, 64, 128, 256, 512):
                x = torch.randn(
                    (T, WIDTH), dtype=stream_dtype, device=DEVICE, generator=g
                )
                sub = torch.randn(
                    (T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g
                )
                hr = torch.softmax(
                    torch.randn(
                        (T, N_STREAMS, N_STREAMS),
                        dtype=torch.float32,
                        device=DEVICE,
                        generator=g,
                    ),
                    dim=-1,
                )
                hp = (
                    torch.rand(
                        (T, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g
                    )
                    * 2.0
                )
                aux_c = torch.empty((T, DIM), dtype=torch.bfloat16, device=DEVICE)
                x_out = torch.empty_like(x)
                f_x, f_norm, f_hp, f_hr, f_pq = ernie_mhc_post_pre_rmsnorm(
                    x,
                    hr,
                    hp,
                    sub,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out=x_out,
                    emit_fp8_ue8m0=True,
                    aux_out=aux_c,
                )
                x_ref = ernie_mhc_post(x, hr, hp, sub)
                self.assertTrue(torch.equal(f_x, x_ref))
                ref_pre, ref_hp, ref_hr = hc.compute_mappings(x_ref)
                ref_norm = rms_norm(hc.aggregate(x_ref, ref_pre))
                _assert_bf16_within_1_ulp(
                    f_norm, ref_norm, f"SM103 decode {stream_dtype} T={T}"
                )
                self.assertLessEqual(float((f_hp - ref_hp).abs().max().item()), 5e-5)
                self.assertLessEqual(float((f_hr - ref_hr).abs().max().item()), 5e-5)
                if expect_fp8 and f_pq is not None:
                    fp8_ref, sc_ref = fp8_group_quant_1x128(
                        f_norm, scale_ue8m0=use_e8m0
                    )
                    self.assertTrue(
                        torch.equal(
                            f_pq[0].view(torch.uint8), fp8_ref.view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(f_pq[1], sc_ref))
                aux_ref = (
                    x_ref.view(T, N_STREAMS, DIM).float().mean(dim=1).to(torch.bfloat16)
                )
                _assert_bf16_within_1_ulp(
                    aux_c, aux_ref, f"SM103 decode aux {stream_dtype} T={T}"
                )

        # 2. CUDA Graph capture + mutated replay at T=8 (BS=8 decode) and T=64 (BS=8 MTP decode)
        for T in (8, 64):
            x_cg = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
            x_out = torch.empty_like(x_cg)
            hr_cg = torch.softmax(
                torch.randn(
                    (T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE
                ),
                dim=-1,
            )
            hp_cg = torch.rand((T, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
            y_cg = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3):
                _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg,
                    hr_cg,
                    hp_cg,
                    y_cg,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out=x_out,
                    emit_fp8_ue8m0=True,
                )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_x, cg_norm, cg_hp, cg_hr, _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg,
                    hr_cg,
                    hp_cg,
                    y_cg,
                    mapping,
                    alpha_vec,
                    hc.bias,
                    rms_norm.weight,
                    out=x_out,
                    emit_fp8_ue8m0=True,
                )
            x_cg.normal_()
            y_cg.normal_()
            graph.replay()
            torch.cuda.synchronize()
            e_x, e_norm, e_hp, e_hr, _ = ernie_mhc_post_pre_rmsnorm(
                x_cg,
                hr_cg,
                hp_cg,
                y_cg,
                mapping,
                alpha_vec,
                hc.bias,
                rms_norm.weight,
                emit_fp8_ue8m0=True,
            )
            self.assertTrue(torch.equal(cg_x, e_x))
            self.assertTrue(torch.equal(cg_norm, e_norm))
            self.assertTrue(torch.equal(cg_hp, e_hp))
            self.assertTrue(torch.equal(cg_hr, e_hr))

        # 3. Zero recompilation within T<=8 and T=16..256
        fma_before = _triton_cache_size(
            _mhc_mod._ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel
        )
        tc_before = _triton_cache_size(
            _mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel
        )
        epi_before = _triton_cache_size(_mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel)
        for Td in (2, 5, 7, 17, 33, 65, 129, 255):
            xd = torch.randn((Td, WIDTH), dtype=torch.float32, device=DEVICE)
            sd = torch.randn((Td, DIM), dtype=torch.bfloat16, device=DEVICE)
            hrd = torch.softmax(
                torch.randn(
                    (Td, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE
                ),
                dim=-1,
            )
            hpd = torch.rand((Td, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
            _ = ernie_mhc_post_pre_rmsnorm(
                xd,
                hrd,
                hpd,
                sd,
                mapping,
                alpha_vec,
                hc.bias,
                rms_norm.weight,
                emit_fp8_ue8m0=True,
            )
        self.assertEqual(
            fma_before,
            _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel),
        )
        self.assertEqual(
            tc_before,
            _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel),
        )
        self.assertEqual(
            epi_before,
            _triton_cache_size(_mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel),
        )

    @torch.inference_mode()
    def test_n_sm103_strict_parity_all_regimes(self) -> None:
        """Chained strict oracle parity across dim in (2048, 4096), FP32/BF16, and T=1..16384."""
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
            fp8_group_quant_1x128,
        )
        from rtp_llm.models_py.modules.ernie55.hc_kernels import (
            ernie_mhc_post_pre_rmsnorm,
            pack_ernie_hc_mapping_bmm,
        )

        expect_fp8 = has_deep_gemm() and torch.cuda.get_device_capability()[0] >= 9
        use_e8m0 = is_deep_gemm_e8m0_used()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for dim in (2048, 4096):
                width = N_STREAMS * dim
                m_out = N_STREAMS * N_STREAMS + 2 * N_STREAMS
                for stream_dtype in (torch.float32, torch.bfloat16):
                    g_fix = torch.Generator(device=DEVICE)
                    g_fix.manual_seed(101 + dim)
                    p_args = Ernie55Args(
                        dim=dim,
                        hc_mult=N_STREAMS,
                        hc_sinkhorn_iters=20,
                        hc_eps=1e-6,
                        norm_eps=1e-6,
                    )
                    mapping = torch.randn(
                        (width, m_out),
                        dtype=torch.float32,
                        device=DEVICE,
                        generator=g_fix,
                    ) / math.sqrt(width)
                    alpha_pre = torch.tensor([0.85], dtype=torch.float32, device=DEVICE)
                    alpha_post = torch.tensor(
                        [0.65], dtype=torch.float32, device=DEVICE
                    )
                    alpha_res = torch.tensor([1.15], dtype=torch.float32, device=DEVICE)
                    bias = (
                        torch.randn(
                            (m_out,),
                            dtype=torch.float32,
                            device=DEVICE,
                            generator=g_fix,
                        )
                        * 0.25
                    )
                    ln_gamma = (
                        torch.randn(
                            (dim,), dtype=torch.bfloat16, device=DEVICE, generator=g_fix
                        )
                        * 0.2
                        + 1.0
                    ).to(torch.bfloat16)
                    p_lw = {
                        W.ernie_hc_attn_mapping: mapping,
                        W.ernie_hc_attn_alpha_pre: alpha_pre,
                        W.ernie_hc_attn_alpha_post: alpha_post,
                        W.ernie_hc_attn_alpha_res: alpha_res,
                        W.ernie_hc_attn_bias: bias,
                    }
                    hc = ErnieHyperConnection(
                        p_args, p_lw, "attn", stream_dtype=stream_dtype
                    )
                    rms_norm = ErnieRMSNorm(ln_gamma, p_args.norm_eps)
                    alpha_vec = pack_ernie_hc_alpha(
                        alpha_pre, alpha_post, alpha_res, n=N_STREAMS
                    )
                    mapping_bmm = (
                        pack_ernie_hc_mapping_bmm(mapping) if mapping.is_cuda else None
                    )

                    for emit_fp8 in (False, True):
                        for T in (1, 7, 8, 32, 56, 64, 128, 1024, 8192, 16384):
                            g = torch.Generator(device=DEVICE)
                            g.manual_seed(2026 + T + dim)
                            x = torch.randn(
                                (T, width),
                                dtype=torch.float32,
                                device=DEVICE,
                                generator=g,
                            ).to(stream_dtype)
                            y = torch.randn(
                                (T, dim),
                                dtype=torch.bfloat16,
                                device=DEVICE,
                                generator=g,
                            )
                            h_res = torch.softmax(
                                torch.randn(
                                    (T, N_STREAMS, N_STREAMS),
                                    dtype=torch.float32,
                                    device=DEVICE,
                                    generator=g,
                                ),
                                dim=-1,
                            )
                            h_post = (
                                torch.rand(
                                    (T, N_STREAMS),
                                    dtype=torch.float32,
                                    device=DEVICE,
                                    generator=g,
                                )
                                * 2.0
                            )
                            out_buf = torch.empty_like(x)
                            res = ernie_mhc_post_pre_rmsnorm(
                                x,
                                h_res,
                                h_post,
                                y,
                                mapping,
                                alpha_vec,
                                hc.bias,
                                rms_norm.weight,
                                out=out_buf,
                                out_dtype=stream_dtype,
                                norm_eps=p_args.norm_eps,
                                hc_eps=p_args.hc_eps,
                                sinkhorn_iters=p_args.hc_sinkhorn_iters,
                                n=N_STREAMS,
                                dim=dim,
                                emit_fp8_ue8m0=emit_fp8,
                                next_mapping_bmm=mapping_bmm,
                            )
                            if emit_fp8:
                                f_x, f_norm, f_hp, f_hr, f_pq = res
                            else:
                                f_x, f_norm, f_hp, f_hr = res
                                f_pq = None

                            x_ref = hc.residual_update(h_res, x, h_post, y)
                            if stream_dtype == torch.float32:
                                x_err = float((f_x - x_ref).abs().max().item())
                                self.assertLessEqual(
                                    x_err, 1e-5, f"dim={dim} T={T} post err={x_err}"
                                )
                            else:
                                _assert_bf16_within_1_ulp(
                                    f_x, x_ref, f"post dim={dim} T={T}"
                                )

                            k_pre, k_hp, k_hr = hc.compute_mappings(f_x)
                            ref_norm = rms_norm(hc.aggregate(f_x, k_pre))
                            _assert_norm_tolerance(
                                f_norm,
                                ref_norm,
                                f"norm dim={dim} {stream_dtype} T={T}",
                            )
                            hp_err = float((f_hp - k_hp).abs().max().item())
                            hr_err = float((f_hr - k_hr).abs().max().item())
                            self.assertLessEqual(
                                hp_err,
                                5e-5,
                                f"dim={dim} {stream_dtype} T={T} h_post err={hp_err}",
                            )
                            self.assertLessEqual(
                                hr_err,
                                5e-5,
                                f"dim={dim} {stream_dtype} T={T} h_res err={hr_err}",
                            )

                            if emit_fp8 and expect_fp8:
                                self.assertIsNotNone(f_pq)
                                assert f_pq is not None
                                fp8_ref, sc_ref = fp8_group_quant_1x128(
                                    f_norm, scale_ue8m0=use_e8m0
                                )
                                self.assertTrue(
                                    torch.equal(
                                        f_pq[0].view(torch.uint8),
                                        fp8_ref.view(torch.uint8),
                                    )
                                )
                                self.assertTrue(torch.equal(f_pq[1], sc_ref))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


if __name__ == "__main__":
    unittest.main()
