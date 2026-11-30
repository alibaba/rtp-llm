"""CPU + H20 SM90 GPU unit tests for Wave 3 GDN, MTP, skinny GEMM, and attention opts."""

import unittest
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.model_desc import qwen3_next_mtp
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNet,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel
from rtp_llm.models_py.modules.base import FusedSiluAndMul
from rtp_llm.models_py.modules.base.common.embedding import Embedding
from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
from rtp_llm.models_py.modules.factory.attention.cuda_impl import (
    sm90_fp8_prefill_fmha,
    xqa,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda import (
    f16_linear,
    fp8_gemm_linear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_norm import Qwen4PrefillGatedNorm
from rtp_llm.models_py.triton_kernels.causal_conv1d import causal_conv1d_update
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    RmsNormGated,
    dual_rms_norm_cat_bf16,
)
from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter
from rtp_llm.ops import (
    AttentionConfigs,
    DataType,
    KvCacheDataType,
    LinearAttentionConfig,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops, skinny_bf16_gemm
from rtp_llm.utils.model_weight import W

_CUDA_AVAILABLE = torch.cuda.is_available() and torch.version.hip is None


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _aligned_fake_cuda(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    t = torch.zeros(shape, dtype=dtype)
    if t.data_ptr() % 16 != 0:
        elem_bytes = t.element_size()
        pad_elems = 16 // elem_bytes
        buf = torch.zeros(t.numel() + pad_elems, dtype=dtype)
        offset = ((16 - (buf.data_ptr() % 16)) % 16) // elem_bytes
        t = buf[offset : offset + t.numel()].view(shape)
    return t.as_subclass(_FakeCudaTensor)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32).reshape(-1)
    bf = b.to(torch.float32).reshape(-1)
    if af.numel() == 0 or (torch.all(af == 0) and torch.all(bf == 0)):
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _calc_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    denom = (af * af + bf * bf).sum()
    if denom.item() == 0.0:
        return 0.0
    return float((((af - bf) * (af - bf)).sum() / denom).item())


def _fp8_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ua = a.view(torch.uint8).to(torch.int32)
    ub = b.view(torch.uint8).to(torch.int32)
    ra = torch.where((ua & 0x80) != 0, -(ua & 0x7F), ua & 0x7F)
    rb = torch.where((ub & 0x80) != 0, -(ub & 0x7F), ub & 0x7F)
    return (ra - rb).abs()


def _quant_sm90_fp32_weight(
    w_nk_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weights to SM90 FP8 blockwise (K, N) + (K//128, N//128) FP32 scales."""
    n_dim, k_dim = w_nk_bf16.shape
    assert k_dim % 128 == 0 and n_dim % 128 == 0
    w_f32 = w_nk_bf16.to(torch.float32).reshape(n_dim // 128, 128, k_dim // 128, 128)
    w_scales = w_f32.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / 448.0
    q_w = (
        (w_f32 / w_scales)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(n_dim, k_dim)
        .contiguous()
    )
    q_s = w_scales.squeeze(3).squeeze(1).contiguous()
    return q_w.reshape(k_dim, n_dim), q_s.reshape(k_dim // 128, n_dim // 128)


class TestW3RoutingAndNoSyncCpu(unittest.TestCase):
    def test_mtp_try_fused_draft_embed_fp32_gating_cpu(self) -> None:
        k_dim = 5120
        m_dim = 8

        obj = object.__new__(Qwen3NextMTPModel)
        torch.nn.Module.__init__(obj)

        embed = object.__new__(Embedding)
        torch.nn.Module.__init__(embed)
        embed.tp_size = 1
        embed.weight = SimpleNamespace(
            data=_aligned_fake_cuda((64, k_dim), torch.bfloat16)
        )
        obj.embed_tokens = embed

        e_norm = object.__new__(RMSNorm)
        torch.nn.Module.__init__(e_norm)
        e_norm.weight = SimpleNamespace(
            data=_aligned_fake_cuda((k_dim,), torch.bfloat16)
        )
        e_norm.variance_epsilon = 1e-6
        obj.pre_fc_norm_embedding = e_norm

        h_norm = object.__new__(RMSNorm)
        torch.nn.Module.__init__(h_norm)
        h_norm.weight = SimpleNamespace(
            data=_aligned_fake_cuda((k_dim,), torch.bfloat16)
        )
        h_norm.variance_epsilon = 1e-6
        obj.pre_fc_norm_hidden = h_norm

        ids = _aligned_fake_cuda((m_dim,), torch.int32)
        hid = _aligned_fake_cuda((m_dim, k_dim), torch.bfloat16)
        mock_fused = mock.MagicMock(return_value=("fq", "fs"))

        with mock.patch.object(
            qwen3_next_mtp.rtp_llm_ops,
            "draft_embed_dual_norm_ue8m0_quant",
            mock_fused,
            create=True,
        ):
            obj.fc = SimpleNamespace(
                supports_forward_quantized_ue8m0=lambda m, k: False,
                supports_forward_quantized_fp32=lambda m, k: False,
                forward_quantized=mock.MagicMock(return_value="projected"),
            )
            self.assertIsNone(obj._try_fused_draft_embed_dual_norm_fc(ids, hid, None))
            mock_fused.assert_not_called()

            fc_fp32 = SimpleNamespace(
                supports_forward_quantized_ue8m0=lambda m, k: False,
                supports_forward_quantized_fp32=lambda m, k: m > 0 and k == 2 * k_dim,
                forward_quantized=mock.MagicMock(return_value="projected"),
            )
            obj.fc = fc_fp32
            out = obj._try_fused_draft_embed_dual_norm_fc(ids, hid, None)
            self.assertEqual(out, "projected")
            mock_fused.assert_called_once()
            self.assertEqual(mock_fused.call_args.kwargs.get("scale_ue8m0"), False)
            fc_fp32.forward_quantized.assert_called_once_with("fq", "fs")

            mock_fused.reset_mock()
            fc_ue8m0 = SimpleNamespace(
                supports_forward_quantized_ue8m0=lambda m, k: m > 0 and k == 2 * k_dim,
                supports_forward_quantized_fp32=lambda m, k: True,
                forward_quantized=mock.MagicMock(return_value="projected_ue8m0"),
            )
            obj.fc = fc_ue8m0
            out_ue8m0 = obj._try_fused_draft_embed_dual_norm_fc(ids, hid, None)
            self.assertEqual(out_ue8m0, "projected_ue8m0")
            mock_fused.assert_called_once()
            self.assertNotIn("scale_ue8m0", mock_fused.call_args.kwargs)
            fc_ue8m0.forward_quantized.assert_called_once_with("fq", "fs")

    def test_xqa_sm90_adaptive_splitting_matrix(self) -> None:
        with mock.patch.object(xqa, "get_sm", return_value=(9, 0)):
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 128), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 94), 32)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 93), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 1, 1, 8), 8)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 2, 1, 128), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 4, 1, 128), 16)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 4, 2, 128), 9)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 5, 1, 128), 12)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 6, 1, 128), 12)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 7, 1, 128), 11)
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(78, 8, 1, 128), 8)

        with mock.patch.object(xqa, "get_sm", return_value=(10, 0)):
            self.assertEqual(xqa._compute_xqa_nb_sub_seq(148, 1, 1, 256), 148)

    def test_sm90_fp8_prefill_no_d2h_sync(self) -> None:
        class _CudaNoSyncTensor:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.is_cuda = True
                self._shape = shape

            def numel(self) -> int:
                return self._shape[0]

            def tolist(self):
                raise AssertionError(
                    "D2H sync (.tolist) must not be called on CUDA tensor"
                )

            def item(self):
                raise AssertionError(
                    "D2H sync (.item) must not be called on CUDA tensor"
                )

            def any(self):
                raise AssertionError(
                    "D2H sync (.any) must not be called on CUDA tensor"
                )

        inp_cuda = SimpleNamespace(
            input_lengths=_CudaNoSyncTensor((2,)),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            is_cuda_graph=False,
        )
        self.assertEqual(
            sm90_fp8_prefill_fmha._extract_prefill_seq_stats(inp_cuda), (0, 0, 0)
        )

        cfg = AttentionConfigs()
        cfg.dtype = torch.bfloat16
        cfg.kv_cache_dtype = KvCacheDataType.BASE
        cfg.head_num = 6
        cfg.kv_head_num = 1
        cfg.size_per_head = 256
        cfg.is_causal = True
        cfg.use_mla = False
        cfg.sliding_window = 0
        cfg.use_logn_attn = False
        cfg.rope_config.style = RopeStyle.No

        inp_pfx_cuda = SimpleNamespace(
            input_lengths=torch.tensor([4096], dtype=torch.int32),
            prefix_lengths=_CudaNoSyncTensor((1,)),
            is_cuda_graph=False,
        )
        fmha_on = SimpleNamespace(enable_sm90_fp8_prefill=True)
        with (
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            for fmha_cfg in (None, fmha_on):
                self.assertFalse(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inp_cuda, fmha_config=fmha_cfg
                    )
                )
                self.assertFalse(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inp_pfx_cuda, fmha_config=fmha_cfg
                    )
                )


@unittest.skipUnless(_CUDA_AVAILABLE, "NVIDIA CUDA GPU is required")
class TestW3H20GpuParityAndCudaGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(2026)
        torch.cuda.manual_seed(2026)
        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)

    def tearDown(self) -> None:
        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)

    def test_draft_embed_dual_norm_fp32_scale_parity_and_cuda_graph(self) -> None:
        vocab_size = 4096
        for k_dim in (1024, 5120):
            embed_w = (
                torch.randn(
                    (vocab_size, k_dim), device=self.device, dtype=torch.bfloat16
                )
                * 0.25
            )
            e_norm_w = (
                torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
            )
            h_norm_w = (
                torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
            )
            for m in (0, 1, 4, 8, 16, 32):
                for use_mask, idx_dtype in (
                    (False, torch.int32),
                    (True, torch.int32),
                    (False, torch.int64),
                ):
                    with self.subTest(
                        k=k_dim, m=m, use_mask=use_mask, idx_dtype=idx_dtype
                    ):
                        ids = torch.randint(
                            0, vocab_size, (m,), device=self.device, dtype=idx_dtype
                        )
                        hid = torch.randn(
                            (m, k_dim), device=self.device, dtype=torch.bfloat16
                        )
                        mask = (
                            torch.randint(
                                0, 2, (m,), device=self.device, dtype=torch.int32
                            )
                            if use_mask
                            else None
                        )
                        if mask is not None and (mask == 0).any():
                            ids = torch.where(
                                mask == 0,
                                torch.full_like(ids, vocab_size + 777),
                                ids,
                            )

                        if m > 0:
                            if mask is None:
                                emb = torch.nn.functional.embedding(ids.long(), embed_w)
                            else:
                                safe_ids = torch.where(
                                    mask != 0, ids.long(), torch.zeros_like(ids.long())
                                )
                                emb = torch.nn.functional.embedding(safe_ids, embed_w)
                                emb = torch.where(
                                    (mask != 0).unsqueeze(-1),
                                    emb,
                                    torch.zeros_like(emb),
                                )
                            cat = dual_rms_norm_cat_bf16(
                                emb, hid, e_norm_w, h_norm_w, 1e-6
                            )
                            q_ref, s_ref = sgl_per_token_group_quant_fp8(
                                cat,
                                group_size=128,
                                eps=1e-4,
                                column_major_scales=True,
                                scale_tma_aligned=True,
                                scale_ue8m0=False,
                            )
                        q_fused, s_fused = (
                            rtp_llm_ops.draft_embed_dual_norm_ue8m0_quant(
                                ids,
                                embed_w,
                                hid,
                                e_norm_w,
                                h_norm_w,
                                mask,
                                1e-6,
                                False,
                                False,
                            )
                        )

                        aligned_m = (m + 3) // 4 * 4
                        self.assertEqual(q_fused.dtype, torch.float8_e4m3fn)
                        self.assertEqual(q_fused.shape, (m, 2 * k_dim))
                        self.assertEqual(s_fused.dtype, torch.float32)
                        self.assertEqual(s_fused.shape, (m, (2 * k_dim) // 128))
                        self.assertEqual(
                            s_fused.stride(), (1, aligned_m if m > 0 else 1)
                        )
                        if m > 0:
                            torch.testing.assert_close(
                                s_fused, s_ref, rtol=1e-3, atol=1e-6
                            )
                            self.assertGreater(_cos_sim(q_fused, q_ref), 0.9995)
                            ulp = _fp8_ulp_diff(q_fused, q_ref)
                            self.assertLessEqual(int(ulp.max().item()), 1)

        # CUDA graph capture + replay check on MTP eh_proj integration when SM90 FP32 quant is usable.
        if has_deep_gemm() and not is_deep_gemm_e8m0_used():
            k_dim = 2560
            vocab = 1024
            embed_w = (
                torch.randn((vocab, k_dim), device=self.device, dtype=torch.bfloat16)
                * 0.2
            )
            e_norm_w = (
                torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.3 + 1.0
            )
            h_norm_w = (
                torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.3 + 1.0
            )
            fc_bf16 = (
                torch.randn(
                    (k_dim, 2 * k_dim), device=self.device, dtype=torch.bfloat16
                )
                * 0.03
            )
            fc_w, fc_s = _quant_sm90_fp32_weight(fc_bf16)
            fc_layer = CudaFp8GEMMLinear(
                fc_w,
                weight_scales=fc_s,
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
            )
            mtp = object.__new__(Qwen3NextMTPModel)
            torch.nn.Module.__init__(mtp)
            mtp.embed_tokens = object.__new__(Embedding)
            torch.nn.Module.__init__(mtp.embed_tokens)
            mtp.embed_tokens.weight = torch.nn.Parameter(embed_w, requires_grad=False)
            mtp.embed_tokens.tp_size = 1
            mtp.embed_tokens._replicate_enabled = False
            mtp.embed_tokens._replicated = False
            mtp.pre_fc_norm_embedding = RMSNorm(e_norm_w, eps=1e-6)
            mtp.pre_fc_norm_hidden = RMSNorm(h_norm_w, eps=1e-6)
            mtp.fc = fc_layer

            m_batch = 8
            ids = torch.randint(
                0, vocab, (m_batch,), device=self.device, dtype=torch.int32
            )
            h_in = torch.randn(
                (m_batch, k_dim), device=self.device, dtype=torch.bfloat16
            )
            mask = torch.ones((m_batch,), device=self.device, dtype=torch.int32)

            mtp.fc = torch.nn.Identity()
            self.assertIsNone(mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask))
            mtp.fc = fc_layer

            fused_out = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)
            self.assertIsNotNone(fused_out)
            emb = mtp.embed_tokens(ids, text_tokens_mask=mask)
            cat_ref = dual_rms_norm_cat_bf16(emb, h_in, e_norm_w, h_norm_w, 1e-6)
            ref_out = fc_layer(cat_ref)
            self.assertGreater(_cos_sim(fused_out, ref_out), 0.9999)

            # Verify direct CudaFp8DeepGEMMLinear consumer compatibility too.
            mtp.fc = CudaFp8DeepGEMMLinear(
                fc_w,
                weight_scales=fc_s,
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
            )
            dg_out = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)
            self.assertIsNotNone(dg_out)
            self.assertGreater(_cos_sim(dg_out, ref_out), 0.9999)
            mtp.fc = fc_layer

            # Capture and replay under CUDA graph.
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                _ = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                g_out = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)

            for _ in range(5):
                ids.random_(0, vocab)
                h_in.normal_(0, 0.25)
                expected = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(g_out, expected))
            graph.reset()

    def test_gdn_fused_fp32_quant_and_sm90_split_occupancy(self) -> None:
        dim = 128
        sbp = 64
        norm_eps = 1e-6

        # 1) Reject mutually exclusive quant flags.
        q_small = torch.randn(1, 1, 4, dim, device=self.device, dtype=torch.bfloat16)
        v_small = torch.randn(1, 1, 12, dim, device=self.device, dtype=torch.bfloat16)
        z_small = torch.randn(1, 12 * dim, device=self.device, dtype=torch.bfloat16)
        ab_small = torch.randn(1, 1, 12, device=self.device, dtype=torch.bfloat16)
        vec_small = torch.randn(12, device=self.device, dtype=torch.bfloat16)
        ssm_small = torch.zeros(
            4, 12, dim, dim, device=self.device, dtype=torch.float32
        )
        bm_small = torch.ones(1, 2, device=self.device, dtype=torch.int32)
        sl_small = torch.tensor([10], device=self.device, dtype=torch.int32)
        nw_small = torch.ones(dim, device=self.device, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                q_small,
                q_small,
                v_small,
                z_small,
                ab_small,
                ab_small,
                vec_small.float(),
                vec_small,
                ssm_small,
                bm_small,
                sl_small,
                nw_small,
                sbp,
                0.0,
                norm_eps,
                True,
                True,
                True,
                False,
                output_fp32_scale=True,
            )

        # 2) FP32 scale output + Split-V occupancy across B, T, dtypes, shared/full norm, deferred commit.
        configs = [
            # (B, T, H, HV, ssm_dtype, is_sigmoid, shared_w, defer_commit, pad_zero)
            (1, 1, 4, 12, torch.float32, True, True, False, False),
            (2, 4, 4, 12, torch.float32, True, True, True, False),
            (3, 4, 4, 12, torch.bfloat16, False, False, False, False),
            (4, 4, 4, 12, torch.float32, True, True, True, True),
            (8, 1, 4, 12, torch.float32, True, True, False, False),
            (4, 6, 4, 12, torch.bfloat16, True, True, False, False),
        ]
        for B, T, H, HV, ssm_dtype, is_sig, shared_w, defer, pad_zero in configs:
            with self.subTest(
                B=B,
                T=T,
                HV=HV,
                ssm_dtype=ssm_dtype,
                is_sig=is_sig,
                shared_w=shared_w,
                defer=defer,
                pad_zero=pad_zero,
            ):
                M = B * T
                out_k = HV * dim
                cols = 2 + T
                num_blocks = 1 + B * cols
                q = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                k = (
                    torch.randn(B, T, H, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                v = (
                    torch.randn(B, T, HV, dim, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                z = (
                    torch.randn(M, out_k, device=self.device, dtype=torch.bfloat16)
                    * 0.3
                )
                a = (
                    torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                b = (
                    torch.randn(B, T, HV, device=self.device, dtype=torch.bfloat16)
                    * 0.2
                )
                alog = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
                dt_bias = (
                    torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
                )
                norm_w = (
                    torch.randn(
                        dim if shared_w else out_k,
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                    * 0.3
                    + 1.0
                )
                ssm_seed = (
                    torch.randn(
                        num_blocks, HV, dim, dim, device=self.device, dtype=ssm_dtype
                    )
                    * 0.1
                )
                ssm_seed[0].zero_()
                bm = torch.arange(
                    1, 1 + B * cols, device=self.device, dtype=torch.int32
                ).reshape(B, cols)
                sl = torch.full((B,), 63, device=self.device, dtype=torch.int32)
                if pad_zero and B > 1:
                    sl[1] = 0

                sk_ref = sv_ref = sg_ref = sb_ref = None
                sk_sp = sv_sp = sg_sp = sb_sp = None
                if defer:
                    sk_ref = torch.zeros(
                        B, T, H, dim, device=self.device, dtype=torch.float32
                    )
                    sv_ref = torch.zeros(
                        B, T, HV, dim, device=self.device, dtype=torch.bfloat16
                    )
                    sg_ref = torch.zeros(
                        B, T, HV, device=self.device, dtype=torch.float32
                    )
                    sb_ref = torch.zeros(
                        B, T, HV, device=self.device, dtype=torch.float32
                    )
                    sk_sp = torch.zeros_like(sk_ref)
                    sv_sp = torch.zeros_like(sv_ref)
                    sg_sp = torch.zeros_like(sg_ref)
                    sb_sp = torch.zeros_like(sb_ref)

                # Reference BF16 + sgl FP32 group quant
                ssm_bf16 = ssm_seed.clone()
                _, _, y_bf16 = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    alog,
                    dt_bias,
                    ssm_bf16,
                    bm,
                    sl,
                    norm_w,
                    sbp,
                    0.0,
                    norm_eps,
                    is_sig,
                    False,
                    True,
                    defer,
                    sk_ref,
                    sv_ref,
                    sg_ref,
                    sb_ref,
                    output_fp32_scale=False,
                    sm90_split_occupancy=False,
                )
                q_sgl, s_sgl = sgl_per_token_group_quant_fp8(
                    y_bf16,
                    group_size=dim,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=False,
                )

                # Fused FP32 quant without split occupancy
                ssm_fp32 = ssm_seed.clone()
                q_f32, s_f32, y_none = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    alog,
                    dt_bias,
                    ssm_fp32,
                    bm,
                    sl,
                    norm_w,
                    sbp,
                    0.0,
                    norm_eps,
                    is_sig,
                    False,
                    True,
                    defer,
                    sk_ref.clone() if defer else None,
                    sv_ref.clone() if defer else None,
                    sg_ref.clone() if defer else None,
                    sb_ref.clone() if defer else None,
                    output_fp32_scale=True,
                    sm90_split_occupancy=False,
                )
                self.assertIsNone(y_none)
                aligned_m = (M + 3) // 4 * 4
                self.assertEqual(q_f32.dtype, torch.float8_e4m3fn)
                self.assertEqual(s_f32.dtype, torch.float32)
                self.assertEqual(s_f32.shape, (M, HV))
                self.assertEqual(s_f32.stride(), (1, aligned_m))
                torch.testing.assert_close(s_f32, s_sgl, rtol=1e-3, atol=1e-5)
                self.assertGreater(_cos_sim(q_f32, q_sgl), 0.9995)

                # Split-V occupancy enabled + FP32 scale output
                ssm_sp = ssm_seed.clone()
                q_sp, s_sp, _ = rtp_llm_ops.gdn_fused_recurrent_norm_quant(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    alog,
                    dt_bias,
                    ssm_sp,
                    bm,
                    sl,
                    norm_w,
                    sbp,
                    0.0,
                    norm_eps,
                    is_sig,
                    False,
                    True,
                    defer,
                    sk_sp,
                    sv_sp,
                    sg_sp,
                    sb_sp,
                    output_fp32_scale=True,
                    sm90_split_occupancy=True,
                )
                if T == 1:
                    self.assertTrue(torch.equal(q_sp, q_f32))
                    self.assertTrue(torch.equal(s_sp, s_f32))
                    self.assertTrue(torch.equal(ssm_sp, ssm_fp32))
                else:
                    torch.testing.assert_close(s_sp, s_f32, rtol=1e-4, atol=1e-6)
                    self.assertGreater(_cos_sim(q_sp, q_f32), 0.9999)
                    self.assertGreaterEqual(_cos_sim(ssm_sp, ssm_fp32), 0.99999)
                if defer:
                    torch.testing.assert_close(sk_sp, sk_ref, rtol=1e-5, atol=1e-6)
                    self.assertTrue(torch.equal(sv_sp, sv_ref))
                    torch.testing.assert_close(sg_sp, sg_ref, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(sb_sp, sb_ref, rtol=1e-5, atol=1e-6)

                if pad_zero and B > 1:
                    row1_q = q_sp.view(B, T, -1)[1]
                    self.assertTrue(torch.all(row1_q.view(torch.uint8) == 0))

        # 3) End-to-end Qwen3NextGatedDeltaNet FP32 quant wiring + CUDA graph replay.
        if has_deep_gemm() and not is_deep_gemm_e8m0_used():
            H, HV, hidden = 4, 12, 1024
            qkv_dim = H * dim * 2 + HV * dim
            z_dim = HV * dim
            cfg = LinearAttentionConfig()
            cfg.linear_num_key_heads = H
            cfg.linear_num_value_heads = HV
            cfg.linear_key_head_dim = dim
            cfg.linear_value_head_dim = dim
            cfg.linear_conv_kernel_dim = 4
            cfg.ssm_state_dtype = DataType.TYPE_FP32
            cfg.conv_state_dtype = DataType.TYPE_BF16
            par = ParallelismConfig()
            par.tp_size = 1
            par.tp_rank = 0

            out_w_bf16 = (
                torch.randn(hidden, z_dim, device=self.device, dtype=torch.bfloat16)
                * 0.02
            )
            w_fp8, w_s = _quant_sm90_fp32_weight(out_w_bf16)
            weights = {
                W.linear_attn_conv1d_w: torch.randn(
                    qkv_dim, 1, 4, dtype=torch.bfloat16, device=self.device
                )
                * 0.1,
                W.linear_attn_dt_b: torch.randn(
                    HV, dtype=torch.bfloat16, device=self.device
                )
                * 0.2,
                W.linear_attn_alog: torch.randn(
                    HV, dtype=torch.float32, device=self.device
                )
                * 0.3,
                W.linear_attn_norm_w: torch.randn(
                    dim, dtype=torch.bfloat16, device=self.device
                )
                * 0.3
                + 1.0,
                W.linear_attn_qkvz_w: torch.randn(
                    hidden, qkv_dim + z_dim, dtype=torch.bfloat16, device=self.device
                )
                * 0.02,
                W.linear_attn_qkvz_s: None,
                W.linear_attn_ba_w: torch.randn(
                    hidden, HV * 2, dtype=torch.bfloat16, device=self.device
                )
                * 0.02,
                W.linear_attn_out_w: w_fp8,
                W.linear_attn_out_s: w_s,
            }
            mod = Qwen3NextGatedDeltaNet(
                cfg,
                par,
                weights,
                layernorm_eps=1e-6,
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
                norm_activation="sigmoid",
            ).to(self.device)
            mod.eval()
            converter = LinearCacheConverter(
                local_num_v_heads=HV,
                head_v_dim=dim,
                head_k_dim=dim,
                ssm_state_dtype=torch.float32,
                linear_conv_kernel_dim=4,
                qkv_size=qkv_dim,
                conv_state_dtype=torch.bfloat16,
            )
            B = 2
            block_elems = converter.block_size_bytes // torch.bfloat16.itemsize
            num_blocks = 1 + B * 4
            kv_seed = torch.zeros(
                num_blocks, block_elems, dtype=torch.bfloat16, device=self.device
            )
            mod.decode_gdn._get_ssm_states(kv_seed)[1:].normal_(0, 0.05)
            mod.decode_gdn._get_conv_states(kv_seed)[1:].normal_(0, 0.05)
            bmap = torch.arange(
                1, 1 + B * 4, dtype=torch.int32, device=self.device
            ).reshape(B, 4)
            slens = torch.tensor([63, 129], dtype=torch.int32, device=self.device)
            ai = SimpleNamespace(
                is_cuda_graph=False,
                is_prefill=False,
                is_target_verify=False,
                kv_cache_kernel_block_id_device=bmap,
                sequence_lengths_plus_1_device=slens,
                prefix_lengths=torch.empty(0, dtype=torch.int32),
            )
            am = Qwen3NextMetadata(is_target_verify=False)
            hin = (
                torch.randn(B, hidden, device=self.device, dtype=torch.bfloat16) * 0.25
            )

            orig_op = rtp_llm_ops.gdn_fused_recurrent_norm_quant
            seen_kwargs: list[dict[str, object]] = []

            def spy_op(*a, **kw):
                seen_kwargs.append(dict(kw))
                return orig_op(*a, **kw)

            with (
                torch.inference_mode(),
                mock.patch(
                    "rtp_llm.models_py.model_desc.qwen3_next._get_gdn_fused_recurrent_norm_quant_op",
                    return_value=spy_op,
                ),
            ):
                kv_0 = kv_seed.clone()
                with mock.patch(
                    "rtp_llm.models_py.model_desc.qwen3_next.is_sm90",
                    return_value=False,
                ):
                    out_0 = mod(
                        hin,
                        None,
                        SimpleNamespace(kv_cache_base=kv_0, seq_size_per_block=64),
                        ai,
                        am,
                    )
                self.assertEqual(len(seen_kwargs), 1)
                self.assertTrue(seen_kwargs[-1].get("output_fp32_scale", False))
                self.assertFalse(seen_kwargs[-1].get("sm90_split_occupancy", False))

                kv_1 = kv_seed.clone()
                with mock.patch(
                    "rtp_llm.models_py.model_desc.qwen3_next.is_sm90",
                    return_value=True,
                ):
                    out_1 = mod(
                        hin,
                        None,
                        SimpleNamespace(kv_cache_base=kv_1, seq_size_per_block=64),
                        ai,
                        am,
                    )
                self.assertEqual(len(seen_kwargs), 2)
                self.assertTrue(seen_kwargs[-1].get("output_fp32_scale", False))
                self.assertTrue(seen_kwargs[-1].get("sm90_split_occupancy", False))
                self.assertGreater(_cos_sim(out_1, out_0), 0.9995)

                # Qwen4PrefillGatedNorm wrapper must still keep BF16 boundary.
                orig_norm = mod.norm
                mod.norm = Qwen4PrefillGatedNorm(orig_norm, role="DECODE")
                try:
                    kv_q4 = kv_seed.clone()
                    out_q4 = mod(
                        hin,
                        None,
                        SimpleNamespace(kv_cache_base=kv_q4, seq_size_per_block=64),
                        ai,
                        am,
                    )
                    self.assertFalse(seen_kwargs[-1].get("output_fp32_scale", False))
                    self.assertGreater(_cos_sim(out_q4, out_0), 0.9995)
                finally:
                    mod.norm = orig_norm

                # CUDA graph capture + replay for fused GDN + FP32 scale + SM90 split occupancy.
                kv_g = kv_seed.clone()
                kvc_g = SimpleNamespace(kv_cache_base=kv_g, seq_size_per_block=64)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    kv_g.copy_(kv_seed)
                    _ = mod(hin, None, kvc_g, ai, am)
                stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    g_out = mod(hin, None, kvc_g, ai, am)

                for _ in range(3):
                    hin.normal_(0, 0.25)
                    kv_e = kv_seed.clone()
                    e_out = mod(
                        hin,
                        None,
                        SimpleNamespace(kv_cache_base=kv_e, seq_size_per_block=64),
                        ai,
                        am,
                    )
                    kv_g.copy_(kv_seed)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertGreater(_cos_sim(g_out, e_out), 0.99999)
                graph.reset()

    def test_gdn_deferred_commit_vec_parity_and_cuda_graph(self) -> None:
        H, HV, K, V, conv_width = 4, 12, 128, 128, 4
        conv_dim = 2 * H * K + HV * V
        state_len = conv_width - 1
        sbp = 64

        for ssm_dtype in (torch.float32, torch.bfloat16, torch.float16):
            for write_to_spec in (False, True):
                with self.subTest(ssm_dtype=ssm_dtype, write_to_spec=write_to_spec):
                    B, T = 4, 4
                    seq_list = [62, 64, 127, 0]
                    accept_list = [2, 1, 4, 2]
                    cols = 3 + T + 2
                    num_blocks = 1 + B * cols
                    bmap = torch.zeros(B, cols, dtype=torch.int32, device=self.device)
                    nxt = 1
                    for r in range(len(seq_list)):
                        need = 4 + T
                        bmap[r, :need] = torch.arange(
                            nxt, nxt + need, dtype=torch.int32, device=self.device
                        )
                        nxt += need

                    x_in = (
                        torch.randn(
                            B, T, conv_dim, dtype=torch.bfloat16, device=self.device
                        )
                        * 0.25
                    )
                    conv_w = (
                        torch.randn(
                            conv_dim,
                            conv_width,
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        * 0.2
                    )
                    alog = (
                        torch.randn(HV, dtype=torch.float32, device=self.device) * 0.4
                    )
                    a_in = (
                        torch.randn(B, T, HV, dtype=torch.bfloat16, device=self.device)
                        * 0.2
                    )
                    b_in = (
                        torch.randn(B, T, HV, dtype=torch.bfloat16, device=self.device)
                        * 0.2
                    )
                    dt_b = (
                        torch.randn(HV, dtype=torch.bfloat16, device=self.device) * 0.2
                    )
                    seq_t = torch.tensor(
                        seq_list, dtype=torch.int32, device=self.device
                    )
                    acc_t = torch.tensor(
                        accept_list, dtype=torch.int32, device=self.device
                    )

                    conv_seed = (
                        torch.randn(
                            num_blocks,
                            state_len,
                            conv_dim,
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        * 0.1
                    )
                    ssm_seed = (
                        torch.randn(
                            num_blocks, HV, V, K, dtype=ssm_dtype, device=self.device
                        )
                        * 0.1
                    )
                    conv_seed[0].zero_()
                    ssm_seed[0].zero_()

                    def _run_commit(stochastic: Optional[bool]):
                        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)
                        c_buf = conv_seed.clone()
                        s_buf = ssm_seed.clone()
                        handle, sx, sk, sv, sg, sb = (
                            torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                                -1,
                                s_buf,
                                c_buf,
                                torch.bfloat16,
                                H,
                                HV,
                                K,
                                V,
                                conv_dim,
                                state_len,
                                B,
                                T,
                            )
                        )
                        try:
                            co = causal_conv1d_update(
                                x_in,
                                c_buf,
                                conv_w,
                                bias=None,
                                activation="silu",
                                cache_seqlens=None,
                                block_map=bmap,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_t,
                                channel_last=True,
                                defer_state_commit=True,
                                stash_x=sx,
                            )
                            qc, kc, vc = torch.split(co, [H * K, H * K, HV * V], dim=-1)
                            fused_recurrent_gated_delta_rule(
                                q=qc.view(B, T, H, K),
                                k=kc.view(B, T, H, K),
                                v=vc.view(B, T, HV, V),
                                A_log=alog,
                                a=a_in,
                                b=b_in,
                                dt_bias=dt_b,
                                initial_state=s_buf,
                                inplace_final_state=True,
                                block_map=bmap,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_t,
                                use_qk_l2norm_in_kernel=True,
                                defer_state_commit=True,
                                stash_k=sk,
                                stash_v=sv,
                                stash_exp_g=sg,
                                stash_beta=sb,
                            )
                            if stochastic is None:
                                res = torch.ops.rtp_gdn_deferred.commit_active(
                                    acc_t, seq_t, bmap, sbp, 1, write_to_spec
                                )
                            else:
                                res = torch.ops.rtp_gdn_deferred.commit_active_sr(
                                    acc_t,
                                    seq_t,
                                    bmap,
                                    sbp,
                                    1,
                                    write_to_spec,
                                    bool(stochastic),
                                )
                            self.assertEqual(res, 1)
                            torch.cuda.synchronize()
                            return c_buf, s_buf
                        finally:
                            torch.ops.rtp_gdn_deferred.unregister_layer(handle)

                    c_ref, s_ref = _run_commit(None)
                    c_sr_off, s_sr_off = _run_commit(False)
                    self.assertTrue(torch.equal(c_sr_off, c_ref))
                    self.assertTrue(torch.equal(s_sr_off, s_ref))

                    # Row 3 (seq_list[3] == 0) padding slots must stay untouched.
                    pad_blks = [int(blk) for blk in bmap[3].tolist() if blk > 0]
                    self.assertTrue(torch.equal(c_ref[pad_blks], conv_seed[pad_blks]))
                    self.assertTrue(torch.equal(s_ref[pad_blks], ssm_seed[pad_blks]))

                    # Active rows 0..2 must match sequential eager reference on committed blocks.
                    for row in range(3):
                        sl_p1 = seq_list[row]
                        acc = accept_list[row]
                        conv_row_ref = conv_seed.clone()
                        ssm_row_ref = ssm_seed.clone()
                        base_off = (sl_p1 - 1) // sbp
                        written_blocks: dict[int, int] = {}
                        with torch.inference_mode():
                            x_row = x_in[row : row + 1, :acc].contiguous()
                            seq_row = seq_t[row : row + 1].contiguous()
                            bm_row = bmap[row : row + 1].contiguous()
                            co_row = causal_conv1d_update(
                                x_row,
                                conv_row_ref,
                                conv_w,
                                bias=None,
                                activation="silu",
                                cache_seqlens=None,
                                block_map=bm_row,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_row,
                                channel_last=True,
                            )
                            q_r, k_r, v_r = torch.split(
                                co_row, [H * K, H * K, HV * V], dim=-1
                            )
                            fused_recurrent_gated_delta_rule(
                                q=q_r.view(1, acc, H, K),
                                k=k_r.view(1, acc, H, K),
                                v=v_r.view(1, acc, HV, V),
                                A_log=alog,
                                a=a_in[row : row + 1, :acc].contiguous(),
                                b=b_in[row : row + 1, :acc].contiguous(),
                                dt_bias=dt_b,
                                initial_state=ssm_row_ref,
                                inplace_final_state=True,
                                block_map=bm_row,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_row,
                                use_qk_l2norm_in_kernel=True,
                            )
                        for t in range(acc):
                            is_last = t == acc - 1
                            is_cp = ((sl_p1 + t) % sbp) == 0
                            eager_blk = int(bmap[row, base_off + t].item())
                            def_slot = (
                                base_off + t
                                if write_to_spec
                                else (sl_p1 + t - 1) // sbp
                            )
                            def_blk = int(bmap[row, def_slot].item())
                            if is_last or is_cp:
                                written_blocks[def_blk] = eager_blk

                        for def_blk, eager_blk in written_blocks.items():
                            self.assertTrue(
                                torch.equal(c_ref[def_blk], conv_row_ref[eager_blk])
                            )
                            diff = (
                                (
                                    s_ref[def_blk].float()
                                    - ssm_row_ref[eager_blk].float()
                                )
                                .abs()
                                .max()
                                .item()
                            )
                            tol = 2e-5 if ssm_dtype == torch.float32 else 2e-2
                            self.assertLessEqual(diff, tol)

                    if ssm_dtype == torch.bfloat16:
                        c_sr_on, s_sr_on = _run_commit(True)
                        self.assertTrue(torch.equal(c_sr_on, c_ref))
                        self.assertGreater(_cos_sim(s_sr_on, s_ref), 0.999)

        # CUDA graph capture + replay for vectorized commit_active.
        torch.ops.rtp_gdn_deferred.clear_device(self.device.index or 0)
        B, T = 4, 4
        cols = 6
        num_blocks = 1 + B * cols
        bmap = torch.arange(
            1, 1 + B * cols, dtype=torch.int32, device=self.device
        ).reshape(B, cols)
        seq_t = torch.tensor([62, 64, 127, 130], dtype=torch.int32, device=self.device)
        acc_t = torch.tensor([1, 2, 4, 3], dtype=torch.int32, device=self.device)
        conv_seed = (
            torch.randn(
                num_blocks,
                state_len,
                conv_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.1
        )
        ssm_seed = (
            torch.randn(num_blocks, HV, V, K, dtype=torch.bfloat16, device=self.device)
            * 0.1
        )
        c_g = conv_seed.clone()
        s_g = ssm_seed.clone()
        handle, sx, sk, sv, sg, sb = torch.ops.rtp_gdn_deferred.ensure_layer_slot(
            -1, s_g, c_g, torch.bfloat16, H, HV, K, V, conv_dim, state_len, B, T
        )
        try:
            sx.normal_(0, 0.2)
            sk.normal_(0, 0.1)
            sv.normal_(0, 0.1)
            sg.uniform_(0.5, 0.95)
            sb.uniform_(0.05, 0.5)
            torch.ops.rtp_gdn_deferred.commit_active(acc_t, seq_t, bmap, sbp, 1, True)
            torch.cuda.synchronize()
            c_ref = c_g.clone()
            s_ref = s_g.clone()

            c_g.copy_(conv_seed)
            s_g.copy_(ssm_seed)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                torch.ops.rtp_gdn_deferred.commit_active(
                    acc_t, seq_t, bmap, sbp, 1, True
                )
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                torch.ops.rtp_gdn_deferred.commit_active(
                    acc_t, seq_t, bmap, sbp, 1, True
                )

            for _ in range(5):
                c_g.copy_(conv_seed)
                s_g.copy_(ssm_seed)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(c_g, c_ref))
                self.assertTrue(torch.equal(s_g, s_ref))
            graph.reset()
        finally:
            torch.ops.rtp_gdn_deferred.unregister_layer(handle)

    def test_skinny_bf16_gemm_sm90_opt_parity_and_cuda_graph(self) -> None:
        k_dim = 5120
        for n_dim in (24, 48, 64, 96):
            w_row = (
                torch.randn((n_dim, k_dim), device=self.device, dtype=torch.bfloat16)
                * 0.02
            )
            w_col = w_row.t().contiguous().t()
            for m_dim in (0, 1, 4, 8, 16, 40):
                for w_mat, layout in ((w_row, "row"), (w_col, "col")):
                    with self.subTest(m=m_dim, n=n_dim, layout=layout):
                        x = torch.randn(
                            (m_dim, k_dim), device=self.device, dtype=torch.bfloat16
                        )
                        ref = (
                            torch.matmul(x.float(), w_mat.float().t())
                            .to(torch.bfloat16)
                            .float()
                        )
                        o0 = skinny_bf16_gemm(x, w_mat, 0)
                        for opt_mode in (1, 2):
                            o_opt = skinny_bf16_gemm(x, w_mat, opt_mode)
                            self.assertEqual(o_opt.dtype, torch.bfloat16)
                            self.assertEqual(o_opt.shape, (m_dim, n_dim))
                            if m_dim > 0:
                                self.assertGreater(_cos_sim(o_opt, ref), 0.99999)
                                torch.testing.assert_close(
                                    o_opt.float(), ref, rtol=1e-2, atol=1e-2
                                )
                                torch.testing.assert_close(
                                    o_opt.float(), o0.float(), rtol=1e-2, atol=1e-2
                                )

        # CudaF16Linear env wiring & multi-replay semaphore reset under CUDA Graph.
        for m_dim, n_dim in ((8, 24), (16, 24), (40, 48), (16, 96)):
            with self.subTest(graph_m=m_dim, graph_n=n_dim):
                w_kn = (
                    torch.randn(
                        (k_dim, n_dim), device=self.device, dtype=torch.bfloat16
                    )
                    * 0.02
                )
                lin = CudaF16Linear(w_kn)
                lin.enable_skinny_gemm()
                x = torch.randn(
                    (m_dim, k_dim), device=self.device, dtype=torch.bfloat16
                )

                expected_opt = 1 if f16_linear.is_sm90(lin.weight.device) else 0
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    _ = lin(x)
                stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    g_out = lin(x)

                for _ in range(25):
                    x.normal_(0, 0.5)
                    expected = skinny_bf16_gemm(x, lin.weight, expected_opt)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(g_out, expected))
                graph.reset()

    def test_sm90_fp8_prefill_quant_parity(self) -> None:
        if not sm90_fp8_prefill_fmha.HAS_TRITON:
            self.skipTest("Triton is required")

        num_q_heads, num_kv_heads, head_dim = 6, 1, 256
        for seq_len in (0, 512, 3072, 4096, 8193):
            with self.subTest(seq_len=seq_len):
                qkv = torch.randn(
                    (seq_len, num_q_heads + 2 * num_kv_heads, head_dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                if seq_len > 0:
                    qkv[:, 2, :] = 0.0
                    qkv[:, 4, :] *= 12.0

                q_out, k_out, v_out, sq, sk, sv = (
                    sm90_fp8_prefill_fmha.fused_packed_qkv_dynamic_fp8_quant(
                        qkv, num_q_heads, num_kv_heads, head_dim
                    )
                )

                self.assertEqual(q_out.dtype, torch.float8_e4m3fn)
                self.assertEqual(k_out.dtype, torch.float8_e4m3fn)
                self.assertEqual(v_out.dtype, torch.float8_e4m3fn)
                self.assertEqual(q_out.shape, (seq_len, num_q_heads, head_dim))
                self.assertEqual(k_out.shape, (seq_len, num_kv_heads, head_dim))
                self.assertEqual(v_out.shape, (seq_len, num_kv_heads, head_dim))
                self.assertEqual(sq.dtype, torch.float32)
                self.assertEqual(sq.shape, (num_q_heads,))
                self.assertEqual(sk.shape, (num_kv_heads,))
                self.assertEqual(sv.shape, (num_kv_heads,))

                if seq_len == 0:
                    torch.testing.assert_close(sq, torch.ones_like(sq))
                    torch.testing.assert_close(sk, torch.ones_like(sk))
                    torch.testing.assert_close(sv, torch.ones_like(sv))
                    continue

                q_ref = qkv[:, :num_q_heads, :].float()
                k_ref = qkv[:, num_q_heads : num_q_heads + num_kv_heads, :].float()
                v_ref = qkv[:, num_q_heads + num_kv_heads :, :].float()

                def _ref_scale(t: torch.Tensor) -> torch.Tensor:
                    amax = t.abs().amax(dim=(0, 2))
                    return torch.where(
                        amax > 1e-12, amax / 448.0, torch.ones_like(amax)
                    )

                sq_ref = _ref_scale(q_ref)
                sk_ref = _ref_scale(k_ref)
                sv_ref = _ref_scale(v_ref)
                torch.testing.assert_close(sq, sq_ref, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(sk, sk_ref, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(sv, sv_ref, rtol=1e-5, atol=1e-6)

                deq_q = q_out.float() * sq.view(1, num_q_heads, 1)
                deq_k = k_out.float() * sk.view(1, num_kv_heads, 1)
                deq_v = v_out.float() * sv.view(1, num_kv_heads, 1)
                self.assertTrue(torch.isfinite(deq_q).all())
                self.assertTrue(torch.isfinite(deq_k).all())
                self.assertTrue(torch.isfinite(deq_v).all())
                self.assertGreater(_cos_sim(deq_q, q_ref), 0.999)
                self.assertGreater(_cos_sim(deq_k, k_ref), 0.999)
                self.assertGreater(_cos_sim(deq_v, v_ref), 0.999)
                self.assertEqual(float(sq[2].item()), 1.0)
                self.assertTrue(torch.all(q_out[:, 2, :].view(torch.uint8) == 0))

    def test_flashinfer_fused_silu_quant_parity_and_cuda_graph(self) -> None:
        if not has_deep_gemm() or is_deep_gemm_e8m0_used():
            self.skipTest("SM90 FP32-scale FlashInfer/DeepGEMM required")

        act_fn = FusedSiluAndMul()
        n_dim = 5120
        for k_dim in (4352, 8704):
            w_bf16 = (
                torch.randn((n_dim, k_dim), device=self.device, dtype=torch.bfloat16)
                * 0.02
            )
            w_fp8, w_s = _quant_sm90_fp32_weight(w_bf16)
            lin = CudaFp8GEMMLinear(
                w_fp8,
                weight_scales=w_s,
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
            )
            if lin._flashinfer_linear is None:
                self.skipTest("FlashInfer SM90 FP8 GEMM is required")

            for m_dim in (0, 1, 4, 8, 16, 32, 64):
                with self.subTest(k=k_dim, n=n_dim, m=m_dim):
                    gate_up = (
                        torch.randn(
                            (m_dim, 2 * k_dim),
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                        * 0.5
                    )
                    with mock.patch.object(
                        fp8_gemm_linear, "_fused_silu_mul_quant_fp8_op", None
                    ):
                        self.assertIsNone(lin.forward_silu_and_mul_quantized(gate_up))

                    out_fused = lin.forward_silu_and_mul_quantized(gate_up)
                    self.assertIsNotNone(out_fused)
                    self.assertEqual(out_fused.dtype, torch.bfloat16)
                    self.assertEqual(out_fused.shape, (m_dim, n_dim))
                    if m_dim > 0:
                        act = act_fn(gate_up)
                        out_ref = lin(act)
                        self.assertLess(_calc_diff(out_fused, out_ref), 0.001)

            # CUDA Graph capture + replay verification.
            m_graph = 16
            gate_up_g = (
                torch.randn(
                    (m_graph, 2 * k_dim), device=self.device, dtype=torch.bfloat16
                )
                * 0.5
            )
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                _ = lin.forward_silu_and_mul_quantized(gate_up_g)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                g_out = lin.forward_silu_and_mul_quantized(gate_up_g)

            for _ in range(5):
                gate_up_g.normal_(0, 0.5)
                expected = lin.forward_silu_and_mul_quantized(gate_up_g)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(g_out, expected))
            graph.reset()


if __name__ == "__main__":
    unittest.main()
