import copy
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe import qwen3_5_moe_mixin as qm
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe import qwen3_5_moe_vit as qv
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_mixin import (
    Qwen3_5MoeImageEmbedding,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    Qwen3_5MoeVisionAttention,
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
    Qwen3_5MoeVisionPatchEmbed,
    _fused_vit_qkv_rope_pad,
    _fused_vit_qkv_rope_pad_launch,
    _resolve_vit_attn_backend,
    _VitScaledMmLinear,
    fused_vit_gelu_quant_fp8,
    fused_vit_layernorm_quant_fp8,
    fused_vit_res_layernorm_bf16,
    fused_vit_res_layernorm_quant_fp8,
    fused_vit_unpad_quant_fp8,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


def _cos64(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.detach().cpu().double().flatten(),
            b.detach().cpu().double().flatten(),
            dim=0,
        ).item()
    )


def _make_png_bytes(width: int, height: int, mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(17 + width * 3 + height * 5 + len(mode))
    shape = (height, width) if mode == "L" else (height, width, len(mode))
    arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int, height: int) -> bytes:
    rng = np.random.default_rng(101 + width + height)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _DummyVitConfig:
    download_headers = {}
    mm_image_max_file_size_kb = -1


class _DummyProcessor:
    size = {"shortest_edge": 65536, "longest_edge": 16777216}


def _dequant_fp8_rowwise(
    x_fp8: torch.Tensor, scale_a: torch.Tensor, m: int
) -> torch.Tensor:
    return x_fp8[:m].float() * scale_a[:m].float()


class TestStage3cVitTurbo(unittest.TestCase):
    def test_patch_embed_linear_parity(self):
        torch.manual_seed(0)
        cfg = Qwen3_5MoeVisionConfig(
            hidden_size=64,
            patch_size=16,
            temporal_patch_size=2,
            in_channels=3,
        )
        pe = Qwen3_5MoeVisionPatchEmbed(cfg).to(torch.bfloat16).eval()
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for dev in devices:
            pe_dev = copy.deepcopy(pe).to(dev)
            for seq_len in (64, 100):
                x = torch.randn(
                    seq_len, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device=dev
                )
                with torch.inference_mode():
                    y_conv = pe_dev.proj(x.view(-1, 3, 2, 16, 16)).view(-1, 64)
                    y_lin = pe_dev(x)
                self.assertEqual(tuple(y_lin.shape), tuple(y_conv.shape))
                self.assertEqual(y_lin.dtype, y_conv.dtype)
                self.assertGreater(_cos64(y_lin, y_conv), 0.99999)

    def test_scaled_mm_bias_pad_and_forward_quantized(self):
        torch.manual_seed(1)
        for in_f, out_f, m in ((64, 96, 19), (36, 52, 7)):
            lin = nn.Linear(in_f, out_f, bias=True, dtype=torch.bfloat16)
            smm = _VitScaledMmLinear(lin, per_token=True)
            if smm._pad_out > 0:
                self.assertIsNotNone(smm.bias_pad)
                self.assertEqual(tuple(smm.bias_pad.shape), (smm.out_pad,))
                self.assertEqual(float(smm.bias_pad[-1].item()), 0.0)
            else:
                self.assertIsNone(smm.bias_pad)
            x_orig = torch.randn(m, in_f, dtype=torch.bfloat16)
            x_pad_cols = F.pad(x_orig, (0, smm._pad_in)) if smm._pad_in else x_orig
            m_pad = ((m + 15) // 16) * 16
            x_f32 = F.pad(x_pad_cols, (0, 0, 0, m_pad - m)).float()
            s_a = (x_f32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6)
            x_q = (x_f32 / s_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            y_fq = smm.forward_quantized(x_q, s_a, m, out_dtype=torch.bfloat16)
            y_fw = smm(x_orig)
            self.assertGreater(_cos64(y_fq, y_fw), 0.99999)

        if torch.cuda.is_available():
            for in_f, out_f, m in (
                (1152, 3456, 100),
                (1152, 4304, 100),
                (4304, 1152, 100),
                (36, 52, 19),
            ):
                lin = nn.Linear(
                    in_f, out_f, bias=True, dtype=torch.bfloat16, device="cuda"
                )
                smm = _VitScaledMmLinear(lin, per_token=True).cuda()
                x = torch.randn(m, in_f, dtype=torch.bfloat16, device="cuda")
                with torch.inference_mode():
                    y_ref = lin(x)
                    y_fused = smm(x)
                    self.assertGreater(_cos64(y_fused, y_ref), 0.995)
                    if smm._pad_in == 0:
                        m_pad = ((m + 15) // 16) * 16
                        x_fp8, s_a = qv._triton_per_token_quant_fp8(x, m_pad)
                        y_fq = smm.forward_quantized(
                            x_fp8, s_a, m, out_dtype=torch.bfloat16
                        )
                        self.assertGreater(_cos64(y_fq, y_fused), 0.99999)

            # Fallback check if torch._scaled_mm raises when bias= is passed
            lin = nn.Linear(64, 96, bias=True, dtype=torch.bfloat16, device="cuda")
            smm = _VitScaledMmLinear(lin, per_token=True).cuda()
            x = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
            orig_smm = torch._scaled_mm

            def _reject_bias(*args, **kwargs):
                if "bias" in kwargs:
                    raise RuntimeError("simulated bias unsupported")
                return orig_smm(*args, **kwargs)

            with patch.object(
                torch, "_scaled_mm", side_effect=_reject_bias
            ), torch.inference_mode():
                y_fb = smm(x)
                self.assertFalse(getattr(smm, "_scaled_mm_bias_supported", True))
                self.assertEqual(tuple(y_fb.shape), (32, 96))
                self.assertGreater(_cos64(y_fb, lin(x)), 0.995)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_triton_norm_gelu_unpad_quant_kernels(self):
        torch.manual_seed(2)
        m, m_pad, k = 100, 112, 1152
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        res = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(k, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(k, dtype=torch.bfloat16, device="cuda")

        # 1. LayerNorm + quant FP8
        with torch.inference_mode():
            ln_q, ln_s = fused_vit_layernorm_quant_fp8(x, w, b, 1e-6, m_pad=m_pad)
            ln_ref = F.layer_norm(x, (k,), w, b, 1e-6)
        self.assertEqual(tuple(ln_q.shape), (m_pad, k))
        self.assertEqual(tuple(ln_s.shape), (m_pad, 1))
        self.assertTrue((ln_q[m:].to(torch.uint8) == 0).all())
        self.assertGreater(_cos64(_dequant_fp8_rowwise(ln_q, ln_s, m), ln_ref), 0.9995)

        # 2. Res + LayerNorm + quant FP8
        with torch.inference_mode():
            upd_res, rln_q, rln_s = fused_vit_res_layernorm_quant_fp8(
                res, x, w, b, 1e-6, m_pad=m_pad
            )
            upd_ref = res + x
            rln_ref = F.layer_norm(upd_ref, (k,), w, b, 1e-6)
        self.assertGreater(_cos64(upd_res, upd_ref), 0.999999)
        self.assertGreater(
            _cos64(_dequant_fp8_rowwise(rln_q, rln_s, m), rln_ref), 0.9995
        )

        # 3. Res + LayerNorm BF16
        with torch.inference_mode():
            upd_b, ln_b = fused_vit_res_layernorm_bf16(res, x, w, b, 1e-6)
        self.assertGreater(_cos64(upd_b, upd_ref), 0.999999)
        self.assertGreater(_cos64(ln_b, rln_ref), 0.99999)

        # 4. GeLU tanh + quant FP8 across 1-pass (512), 4304 specialized, and 2-pass (3072)
        for k_gelu in (512, 3072, 4304):
            xg = torch.randn(m, k_gelu, dtype=torch.bfloat16, device="cuda") * 2.0
            with torch.inference_mode():
                gq, gs = fused_vit_gelu_quant_fp8(xg, m_pad=m_pad)
                g_ref = F.gelu(xg, approximate="tanh")
            self.assertEqual(tuple(gq.shape), (m_pad, k_gelu))
            self.assertTrue((gq[m:].to(torch.uint8) == 0).all())
            self.assertGreater(_cos64(_dequant_fp8_rowwise(gq, gs, m), g_ref), 0.9995)

        # 5. Unpad + quant FP8
        attn_pad = torch.randn(m, 16, 80, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            uq, us = fused_vit_unpad_quant_fp8(attn_pad, head_dim=72, m_pad=m_pad)
            u_ref = attn_pad[..., :72].reshape(m, 16 * 72)
        self.assertEqual(tuple(uq.shape), (m_pad, 16 * 72))
        self.assertTrue((uq[m:].to(torch.uint8) == 0).all())
        self.assertGreater(_cos64(_dequant_fp8_rowwise(uq, us, m), u_ref), 0.9995)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_vectorized_qkv_rope_quant_and_async_overlap_parity(self):
        torch.manual_seed(3)
        for seq_len in (300, 8100):
            qkv = torch.randn(seq_len, 3 * 16 * 72, dtype=torch.bfloat16, device="cuda")
            cos = torch.randn(seq_len, 1, 72, dtype=torch.bfloat16, device="cuda")
            sin = torch.randn(seq_len, 1, 72, dtype=torch.bfloat16, device="cuda")

            for quant_fp8 in (True, False):
                with torch.inference_mode():
                    # Exact FP32 reference matching the Triton RoPE+pad+quant kernel math.
                    qkv_f32 = qkv.view(seq_len, 3, 16, 72).float()
                    q_ref, k_ref, v_ref = qkv_f32.unbind(1)
                    q_ref, k_ref = qv.apply_rotary_pos_emb_vision(
                        q_ref, k_ref, cos.float(), sin.float()
                    )
                    o_ref_f32 = F.pad(torch.stack((q_ref, k_ref, v_ref), dim=1), (0, 8))
                    if quant_fp8:
                        amax_3 = (
                            o_ref_f32[..., :72].abs().amax(dim=(0, 2, 3)) / 448.0
                        ).clamp(min=1e-6)
                        sq_ref, sk_ref, sv_ref = [float(x) for x in amax_3.tolist()]
                        inv_ref = torch.tensor(
                            [1.0 / sq_ref, 1.0 / sk_ref, 1.0 / sv_ref],
                            dtype=torch.float32,
                            device=qkv.device,
                        ).view(1, 3, 1, 1)
                        o_ref = (
                            (o_ref_f32 * inv_ref)
                            .clamp(-448.0, 448.0)
                            .to(torch.float8_e4m3fn)
                        )
                    else:
                        sq_ref = sk_ref = sv_ref = 1.0
                        o_ref = o_ref_f32.to(torch.bfloat16)

                    o1, scale_fn = _fused_vit_qkv_rope_pad_launch(
                        qkv, cos, sin, 16, 72, 80, quant_fp8
                    )
                    sq1, sk1, sv1 = scale_fn() if callable(scale_fn) else scale_fn

                    with patch.object(qv, "triton", None):
                        o0, sq0, sk0, sv0 = _fused_vit_qkv_rope_pad(
                            qkv, cos, sin, 16, 72, 80, quant_fp8
                        )

                with torch.no_grad():
                    o1_ng, sq1_ng, sk1_ng, sv1_ng = _fused_vit_qkv_rope_pad(
                        qkv, cos, sin, 16, 72, 80, quant_fp8
                    )

                self.assertEqual(tuple(o1.shape), tuple(o_ref.shape))
                self.assertEqual(o1.dtype, o_ref.dtype)
                self.assertEqual(tuple(o0.shape), tuple(o1.shape))
                self.assertEqual(o0.dtype, o1.dtype)
                if quant_fp8:
                    self.assertAlmostEqual(sq1, sq_ref, delta=sq_ref * 1e-5 + 1e-7)
                    self.assertAlmostEqual(sk1, sk_ref, delta=sk_ref * 1e-5 + 1e-7)
                    self.assertAlmostEqual(sv1, sv_ref, delta=sv_ref * 1e-5 + 1e-7)
                    oref_dq = o_ref[..., :72].float() * torch.tensor(
                        [sq_ref, sk_ref, sv_ref], device=o_ref.device
                    ).view(1, 3, 1, 1)
                    o1_dq = o1[..., :72].float() * torch.tensor(
                        [sq1, sk1, sv1], device=o1.device
                    ).view(1, 3, 1, 1)
                    self.assertGreater(_cos64(o1_dq, oref_dq), 0.9999)
                    self.assertTrue(
                        torch.equal(o1.view(torch.uint8), o1_ng.view(torch.uint8))
                    )
                    self.assertAlmostEqual(sq1, sq1_ng, delta=1e-7)
                    self.assertAlmostEqual(sk1, sk1_ng, delta=1e-7)
                    self.assertAlmostEqual(sv1, sv1_ng, delta=1e-7)
                    # Pure BF16 fallback differs by up to 1 BF16 ULP before quant.
                    self.assertAlmostEqual(sq0, sq1, delta=sq1 * 1e-2 + 1e-5)
                    self.assertAlmostEqual(sk0, sk1, delta=sk1 * 1e-2 + 1e-5)
                    self.assertAlmostEqual(sv0, sv1, delta=sv1 * 1e-2 + 1e-5)
                    o0_dq = o0[..., :72].float() * torch.tensor(
                        [sq0, sk0, sv0], device=o0.device
                    ).view(1, 3, 1, 1)
                    self.assertGreater(_cos64(o0_dq, o1_dq), 0.9995)
                else:
                    self.assertGreater(_cos64(o1[..., :72], o_ref[..., :72]), 0.99999)
                    self.assertTrue(torch.equal(o1, o1_ng))
                    self.assertGreater(_cos64(o0[..., :72], o1[..., :72]), 0.9999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_and_fp16_attention_uniform_ragged_and_fallback(self):
        torch.manual_seed(4)
        cfg = Qwen3_5MoeVisionConfig(
            hidden_size=1152, num_heads=16, enable_vit_fp8=False
        )
        cfg._attn_implementation = "sdpa"
        for dtype in (torch.bfloat16, torch.float16):
            attn = Qwen3_5MoeVisionAttention(cfg).to(dtype=dtype, device="cuda").eval()
            for lens in ([256], [128, 128], [64, 192], [16]):
                s_tot = sum(lens)
                x = torch.randn(s_tot, 1152, dtype=dtype, device="cuda")
                cos = torch.randn(s_tot, 1, 72, dtype=dtype, device="cuda")
                sin = torch.randn(s_tot, 1, 72, dtype=dtype, device="cuda")
                cu = torch.tensor(
                    [0] + list(np.cumsum(lens)), dtype=torch.int32, device="cuda"
                )
                sl = torch.tensor(lens, dtype=torch.int32, device="cuda")
                uniform = (len(lens), lens[0]) if len(set(lens)) == 1 else None
                with torch.inference_mode():
                    with patch.object(qv, "trtllm_fmha_v2_prefill", None), patch.object(
                        qv, "triton", None
                    ):
                        y_ref = attn(
                            x,
                            cu_seqlens=cu,
                            position_embeddings=(cos, sin),
                            max_seqlen=max(lens),
                            uniform_bs_seq=uniform,
                            seq_lens=sl,
                        )
                    y_trt = attn(
                        x,
                        cu_seqlens=cu,
                        position_embeddings=(cos, sin),
                        max_seqlen=max(lens),
                        uniform_bs_seq=uniform,
                        seq_lens=sl,
                    )
                    # Also verify fallback NHD Triton RoPE + SDPA path
                    attn._trtllm_bf16_failed = True
                    y_fb = attn(
                        x,
                        cu_seqlens=cu,
                        position_embeddings=(cos, sin),
                        max_seqlen=max(lens),
                        uniform_bs_seq=uniform,
                        seq_lens=sl,
                    )
                    attn._trtllm_bf16_failed = False
                self.assertGreater(_cos64(y_trt, y_ref), 0.9999)
                self.assertGreater(_cos64(y_fb, y_ref), 0.9999)

    def test_chw_fast_png_and_gpu_preprocess_parity(self):
        cfg = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        cases = [
            (
                "RGB_sq",
                _make_png_bytes(128, 128, "RGB"),
                "__raw_rgb_chw_uint8__",
                (3, 128, 128),
            ),
            (
                "RGBA_rect",
                _make_png_bytes(96, 64, "RGBA"),
                "__raw_rgb_chw_uint8__",
                (3, 64, 96),
            ),
            (
                "L_gray",
                _make_png_bytes(80, 96, "L"),
                "__raw_rgb_chw_uint8__",
                (3, 96, 80),
            ),
            (
                "JPEG_fallback",
                _make_jpeg_bytes(96, 64),
                "__raw_rgb_uint8__",
                (64, 96, 3),
            ),
        ]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fake_emb = object.__new__(Qwen3_5MoeImageEmbedding)
        fake_emb.visual = SimpleNamespace(
            device=dev,
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            patch_size=16,
            spatial_merge_size=2,
            config=SimpleNamespace(temporal_patch_size=2),
        )
        fake_emb.mm_processor = _DummyProcessor()
        fake_emb.mm_processor.image_processor = SimpleNamespace(
            rescale_factor=1.0 / 255.0,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            size=_DummyProcessor.size,
        )

        hwc_items = []
        chw_items = []
        expected_png_tag = (
            "__raw_rgb_chw_uint8__"
            if qm._get_tv_decode_png()[0] is not None
            else "__raw_rgb_uint8__"
        )
        for name, payload, expected_tag, expected_shape in cases:
            mm_in = MultimodalInput("img://test", MMUrlType.IMAGE, torch.empty(0), cfg)
            with patch.object(
                qm,
                "get_bytes_io_from_url",
                side_effect=lambda *a, **kw: io.BytesIO(payload),
            ):
                with patch.object(qm, "_try_fast_decode_png_rgb", return_value=None):
                    item_hwc = qm._preprocess_single_image(
                        mm_in, _DummyVitConfig(), _DummyProcessor(), factor=32
                    )
                item_chw = qm._preprocess_single_image(
                    mm_in, _DummyVitConfig(), _DummyProcessor(), factor=32
                )
            self.assertEqual(item_hwc[0], "__raw_rgb_uint8__", name)
            effective_tag = (
                expected_png_tag
                if expected_tag == "__raw_rgb_chw_uint8__"
                else expected_tag
            )
            effective_shape = (
                expected_shape
                if effective_tag == "__raw_rgb_chw_uint8__"
                else (
                    (expected_shape[1], expected_shape[2], 3)
                    if expected_tag == "__raw_rgb_chw_uint8__"
                    else expected_shape
                )
            )
            self.assertEqual(item_chw[0], effective_tag, name)
            self.assertEqual(tuple(item_chw[1].shape), effective_shape, name)
            self.assertTrue(item_chw[1].is_contiguous(), name)
            if effective_tag == "__raw_rgb_chw_uint8__":
                torch.testing.assert_close(item_chw[1].permute(1, 2, 0), item_hwc[1])
            else:
                torch.testing.assert_close(item_chw[1], item_hwc[1])
            hwc_items.append(item_hwc)
            chw_items.append(item_chw)

        prep_hwc, grid_hwc = fake_emb._gpu_preprocess_images_with_grids(hwc_items)
        prep_chw, grid_chw = fake_emb._gpu_preprocess_images_with_grids(chw_items)
        self.assertEqual(grid_hwc, grid_chw)
        for (px_a, thw_a), (px_b, thw_b) in zip(prep_hwc, prep_chw):
            torch.testing.assert_close(px_a, px_b)
            torch.testing.assert_close(thw_a, thw_b)

    def test_zero_grid_thw_tolist_sync_in_turbo_path(self):
        torch.manual_seed(5)
        cfg = Qwen3_5MoeVisionConfig(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=48,
            num_position_embeddings=16,
            enable_vit_fp8=False,
        )
        cfg._attn_implementation = "sdpa"
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        visual = Qwen3_5MoeVisionModel(cfg).to(device=dev, dtype=dt).eval()

        emb = object.__new__(Qwen3_5MoeImageEmbedding)
        emb.visual = visual
        emb.mm_processor = SimpleNamespace(
            image_processor=SimpleNamespace(
                rescale_factor=1.0 / 255.0,
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
                size=_DummyProcessor.size,
            )
        )

        raw_cfg = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        p1 = _make_png_bytes(64, 64, "RGB")
        p2 = _make_png_bytes(96, 64, "RGB")
        mm1 = MultimodalInput("img://1", MMUrlType.IMAGE, torch.empty(0), raw_cfg)
        mm2 = MultimodalInput("img://2", MMUrlType.IMAGE, torch.empty(0), raw_cfg)

        with patch.object(
            qm, "get_bytes_io_from_url", side_effect=lambda *a, **kw: io.BytesIO(p1)
        ):
            with patch.object(qm, "_try_fast_decode_png_rgb", return_value=None):
                it1_0 = qm._preprocess_single_image(
                    mm1, _DummyVitConfig(), _DummyProcessor(), factor=32
                )
            it1_1 = qm._preprocess_single_image(
                mm1, _DummyVitConfig(), _DummyProcessor(), factor=32
            )
        with patch.object(
            qm, "get_bytes_io_from_url", side_effect=lambda *a, **kw: io.BytesIO(p2)
        ):
            with patch.object(qm, "_try_fast_decode_png_rgb", return_value=None):
                it2_0 = qm._preprocess_single_image(
                    mm2, _DummyVitConfig(), _DummyProcessor(), factor=32
                )
            it2_1 = qm._preprocess_single_image(
                mm2, _DummyVitConfig(), _DummyProcessor(), factor=32
            )

        out0_single, pos0_single = emb.embedding(it1_0)
        out0_batch = emb.batched_embedding(
            [it1_0, it2_0], [MMUrlType.IMAGE, MMUrlType.IMAGE]
        )

        orig_tolist = torch.Tensor.tolist
        thw_tolist_calls = []

        def guarded_tolist(self_t):
            if (
                self_t.dim() == 2
                and self_t.shape[-1] == 3
                and self_t.dtype == torch.int64
            ):
                thw_tolist_calls.append(tuple(self_t.shape))
            return orig_tolist(self_t)

        with patch.object(torch.Tensor, "tolist", new=guarded_tolist):
            out1_single, pos1_single = emb.embedding(it1_1)
            out1_batch = emb.batched_embedding(
                [("__raw_rgb_uint8_batch__", [it1_1, it2_1])], [MMUrlType.IMAGE]
            )

        self.assertEqual(
            thw_tolist_calls,
            [],
            f"grid_thw.tolist() called in default CHW path: {thw_tolist_calls}",
        )
        self.assertGreater(_cos64(out1_single, out0_single), 0.9999)
        torch.testing.assert_close(pos1_single, pos0_single)
        self.assertEqual(len(out1_batch[0][0]), 2)
        for idx in range(2):
            self.assertGreater(
                _cos64(out1_batch[0][0][idx], out0_batch[idx][0]), 0.9999
            )
            torch.testing.assert_close(out1_batch[0][1][idx], out0_batch[idx][1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_synthetic_vit_block_and_ragged_parity(self):
        torch.manual_seed(6)
        cfg = Qwen3_5MoeVisionConfig(
            depth=8,
            hidden_size=1152,
            intermediate_size=4304,
            num_heads=16,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=3584,
            num_position_embeddings=2304,
        )
        cfg._attn_implementation = "sdpa"
        base = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16).eval()

        # Non-square ragged batch + square batch
        shapes = [
            ([[1, 20, 12], [1, 16, 24]], 20 * 12 + 16 * 24),
            ([[1, 32, 32]], 32 * 32),
        ]
        # 1. Pure BF16 parity (fast trtllm+Triton path vs pure PyTorch reference)
        m_bf = copy.deepcopy(base).cuda().eval()
        m_bf.config.enable_vit_fp8 = False
        for gl, seq_len in shapes:
            pv = torch.randn(seq_len, 1536, dtype=torch.bfloat16, device="cuda")
            gt = torch.tensor(gl, dtype=torch.int64, device="cuda")
            with torch.inference_mode():
                with patch.object(qv, "trtllm_fmha_v2_prefill", None), patch.object(
                    qv, "triton", None
                ):
                    y0 = m_bf(pv, grid_thw=gt, return_dict=True).pooler_output
                y1 = m_bf(
                    pv, grid_thw=gt, grid_thw_list=gl, return_dict=True
                ).pooler_output
            self.assertGreater(_cos64(y1, y0), 0.9997)

        # 2. SM90 FP8 end-to-end shallow ViT parity
        major, minor = torch.cuda.get_device_capability(0)
        if major == 9 and minor == 0:
            m_fp8 = copy.deepcopy(base).cuda().eval()
            m_fp8.config.enable_vit_fp8 = True
            m_fp8._apply_vit_runtime_opts()
            self.assertIsInstance(m_fp8.blocks[0].mlp.linear_fc1, nn.Linear)
            self.assertIsInstance(m_fp8.blocks[6].mlp.linear_fc1, _VitScaledMmLinear)
            self.assertIsInstance(m_fp8.merger.linear_fc1, nn.Linear)
            self.assertEqual(
                _resolve_vit_attn_backend(
                    m_fp8.blocks[6].attn, device=torch.device("cuda", 0)
                ),
                "trtllm_fp8",
            )
            for gl, seq_len in shapes:
                pv = torch.randn(seq_len, 1536, dtype=torch.bfloat16, device="cuda")
                gt = torch.tensor(gl, dtype=torch.int64, device="cuda")
                with torch.inference_mode():
                    y_bf = m_bf(pv, grid_thw=gt, return_dict=True).pooler_output
                    y0 = m_fp8(pv, grid_thw=gt, return_dict=True).pooler_output
                    y1 = m_fp8(
                        pv, grid_thw=gt, grid_thw_list=gl, return_dict=True
                    ).pooler_output
                self.assertGreater(_cos64(y1, y0), 0.994)
                self.assertGreater(_cos64(y1, y_bf), 0.985)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_external_cuda_graph_capture_bf16_and_fp8_guard(self):
        torch.manual_seed(23)
        cfg = Qwen3_5MoeVisionConfig(
            depth=8,
            hidden_size=512,
            intermediate_size=1024,
            num_heads=8,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=1024,
            num_position_embeddings=2304,
        )
        cfg._attn_implementation = "sdpa"
        base = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16).eval()

        gl_ext = [[1, 16, 12], [1, 14, 14]]
        s_ext = 16 * 12 + 14 * 14
        pv_ext = torch.randn(s_ext, 1536, dtype=torch.bfloat16, device="cuda")
        gt_ext = torch.tensor(gl_ext, dtype=torch.int64, device="cuda")
        static_pv = pv_ext.clone()

        # 1. BF16 external torch.cuda.graph capture + replay works cleanly
        with torch.inference_mode():
            m_bf = copy.deepcopy(base).cuda().eval()
            m_bf.config.enable_vit_fp8 = False
            m_bf._apply_vit_runtime_opts()
            _ = m_bf(static_pv, grid_thw=gt_ext, grid_thw_list=gl_ext, return_dict=True)
            ext_stream = torch.cuda.Stream()
            ext_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                ext_graph, stream=ext_stream, capture_error_mode="thread_local"
            ):
                ext_out = m_bf(
                    static_pv, grid_thw=gt_ext, grid_thw_list=gl_ext, return_dict=True
                ).pooler_output
            with torch.cuda.stream(ext_stream):
                static_pv.copy_(pv_ext * 2.5)
                ext_graph.replay()
            ext_stream.synchronize()
            eager_out = m_bf(
                pv_ext * 2.5, grid_thw=gt_ext, grid_thw_list=gl_ext, return_dict=True
            ).pooler_output
            ext_graph.reset()
        self.assertGreater(_cos64(ext_out, eager_out), 0.9999)

        # 2. On SM90 with FP8 enabled, trtllm_fp8 (blocks 6, 7) raises inside CG capture
        major, minor = torch.cuda.get_device_capability(0)
        if major == 9 and minor == 0:
            with torch.inference_mode():
                m_fp8 = copy.deepcopy(base).cuda().eval()
                m_fp8.config.enable_vit_fp8 = True
                m_fp8._apply_vit_runtime_opts()
                _ = m_fp8(
                    static_pv, grid_thw=gt_ext, grid_thw_list=gl_ext, return_dict=True
                )
                fp8_stream = torch.cuda.Stream()
                fp8_graph = torch.cuda.CUDAGraph()
                with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                    with torch.cuda.graph(
                        fp8_graph,
                        stream=fp8_stream,
                        capture_error_mode="thread_local",
                    ):
                        _ = m_fp8(
                            static_pv,
                            grid_thw=gt_ext,
                            grid_thw_list=gl_ext,
                            return_dict=True,
                        )
                fp8_graph.reset()

    def test_image_embedding_init_sets_eval_mode_and_runtime_opts(self):
        cfg = Qwen3_5MoeVisionConfig(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=128,
            num_position_embeddings=2304,
        )
        dummy_proc = SimpleNamespace(image_processor=None)
        with (
            patch.object(qm.AutoProcessor, "from_pretrained", return_value=dummy_proc),
            patch.object(
                qm.Qwen2VLImageProcessor,
                "from_pretrained",
                return_value=SimpleNamespace(),
            ),
            patch.object(
                qm.Qwen3_5MoeVisionConfig, "from_pretrained", return_value=cfg
            ),
        ):
            emb = Qwen3_5MoeImageEmbedding(
                SimpleNamespace(config={"ckpt_path": "/unused"})
            )

        self.assertFalse(emb.visual.training)
        self.assertFalse(any(m.training for m in emb.visual.modules()))
        self.assertFalse(any(p.requires_grad for p in emb.visual.parameters()))

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            cfg.enable_vit_fp8 = major == 9 and minor == 0
            emb.visual.cuda()
            emb.visual._apply_vit_runtime_opts()
            self.assertFalse(emb.visual.training)
            self.assertFalse(any(m.training for m in emb.visual.modules()))

    def test_fast_pos_embed_interpolate_vectorized_and_uniform_parity(self):
        torch.manual_seed(25)
        cfg = Qwen3_5MoeVisionConfig(
            depth=1,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=128,
            num_position_embeddings=2304,
        )
        cfg._attn_implementation = "sdpa"
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        m = Qwen3_5MoeVisionModel(cfg).to(device=dev, dtype=dt).eval()

        def ref_fast_pos_embed_interpolate(model, grid_thw_list):
            if not grid_thw_list:
                w = model.pos_embed.weight
                return w.new_empty((0, w.shape[1]))
            num_side = model.num_grid_per_side
            merge_size = model.config.spatial_merge_size
            grid_ts = [row[0] for row in grid_thw_list]
            grid_hs = [row[1] for row in grid_thw_list]
            grid_ws = [row[2] for row in grid_thw_list]
            idx_list = [[] for _ in range(4)]
            weight_list = [[] for _ in range(4)]
            for h, w in zip(grid_hs, grid_ws):
                h_idxs = torch.linspace(0, num_side - 1, h)
                w_idxs = torch.linspace(0, num_side - 1, w)
                h_floor = h_idxs.int()
                w_floor = w_idxs.int()
                h_ceil = (h_floor + 1).clamp(max=num_side - 1)
                w_ceil = (w_floor + 1).clamp(max=num_side - 1)
                dh = h_idxs - h_floor
                dw = w_idxs - w_floor
                base_h = h_floor * num_side
                base_h_ceil = h_ceil * num_side
                indices = [
                    (base_h[None].T + w_floor[None]).flatten(),
                    (base_h[None].T + w_ceil[None]).flatten(),
                    (base_h_ceil[None].T + w_floor[None]).flatten(),
                    (base_h_ceil[None].T + w_ceil[None]).flatten(),
                ]
                weights = [
                    ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                    ((1 - dh)[None].T * dw[None]).flatten(),
                    (dh[None].T * (1 - dw)[None]).flatten(),
                    (dh[None].T * dw[None]).flatten(),
                ]
                for i in range(4):
                    idx_list[i].extend(indices[i].tolist())
                    weight_list[i].extend(weights[i].tolist())
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
            w_t = torch.tensor(weight_list, dtype=m.pos_embed.weight.dtype, device=dev)
            pe = m.pos_embed(idx_t) * w_t[:, :, None]
            pe = pe[0] + pe[1] + pe[2] + pe[3]
            parts = pe.split([h * w for h, w in zip(grid_hs, grid_ws)])
            out = []
            for p, t, h, w in zip(parts, grid_ts, grid_hs, grid_ws):
                p = p.repeat(t, 1)
                p = p.view(
                    t, h // merge_size, merge_size, w // merge_size, merge_size, -1
                )
                out.append(p.permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
            return torch.cat(out, dim=0)

        grids = [
            [],
            [[1, 90, 90]],
            [[1, 90, 90]] * 6,
            [[3, 24, 32], [3, 24, 32]],
            [[1, 20, 12], [2, 16, 24], [1, 32, 32]],
        ]
        orig_tolist = torch.Tensor.tolist
        thw_tolist_calls = []

        def spy_tolist(self_t):
            if (
                self_t.dim() == 2
                and self_t.shape[-1] == 3
                and self_t.dtype == torch.int64
            ):
                thw_tolist_calls.append(tuple(self_t.shape))
            return orig_tolist(self_t)

        with patch.object(
            torch.Tensor, "tolist", new=spy_tolist
        ), torch.inference_mode():
            for gl in grids:
                gt = (
                    torch.empty((0, 3), dtype=torch.int64, device=dev)
                    if not gl
                    else torch.tensor(gl, dtype=torch.int64, device=dev)
                )
                got = m.fast_pos_embed_interpolate(gt, grid_thw_list=gl)
                ref = ref_fast_pos_embed_interpolate(m, gl)
                self.assertEqual(tuple(got.shape), tuple(ref.shape))
                self.assertEqual(got.dtype, ref.dtype)
                if got.numel() > 0:
                    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        self.assertEqual(thw_tolist_calls, [])

        # Also check grid_thw_list=None fallback
        gl_fb = [[1, 20, 12], [2, 16, 24]]
        gt_fb = torch.tensor(gl_fb, dtype=torch.int64, device=dev)
        with torch.inference_mode():
            torch.testing.assert_close(
                m.fast_pos_embed_interpolate(gt_fb),
                m.fast_pos_embed_interpolate(gt_fb, grid_thw_list=gl_fb),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
