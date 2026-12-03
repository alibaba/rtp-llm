import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe import qwen3_5_moe_vit as qv
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    Qwen3_5MoeVisionAttention,
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
    Qwen3_5MoeVisionPatchEmbed,
    _fused_vit_qkv_rope_pad,
    _fused_vit_qkv_rope_pad_launch,
    _VitScaledMmLinear,
    fused_vit_gelu_quant_fp8,
    fused_vit_layernorm_quant_fp8,
    fused_vit_res_layernorm_bf16,
    fused_vit_res_layernorm_quant_fp8,
    fused_vit_unpad_quant_fp8,
)


def _cos64(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().cpu().double().flatten(), b.detach().cpu().double().flatten(), dim=0).item())


def _dequant(x_fp8: torch.Tensor, scale_a: torch.Tensor, m: int) -> torch.Tensor:
    return x_fp8[:m].float() * scale_a[:m].float()


class TestStage3cVitTurbo(unittest.TestCase):
    def test_patch_embed_linear_parity(self):
        torch.manual_seed(0)
        pe = Qwen3_5MoeVisionPatchEmbed(Qwen3_5MoeVisionConfig(hidden_size=64, patch_size=16, temporal_patch_size=2, in_channels=3)).to(torch.bfloat16).eval()
        for dev in ([torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])):
            pe_dev = copy.deepcopy(pe).to(dev)
            x = torch.randn(64, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device=dev)
            with torch.inference_mode():
                self.assertGreater(_cos64(pe_dev.proj(x.view(-1, 3, 2, 16, 16)).view(-1, 64), pe_dev(x)), 0.99999)

    def test_scaled_mm_bias_pad_and_forward_quantized(self):
        if not torch.cuda.is_available():
            return
        torch.manual_seed(1)
        for in_f, out_f, m in ((1152, 3456, 100), (36, 52, 19)):
            lin = nn.Linear(in_f, out_f, bias=True, dtype=torch.bfloat16, device="cuda")
            smm = _VitScaledMmLinear(lin, per_token=True).cuda()
            x = torch.randn(m, in_f, dtype=torch.bfloat16, device="cuda")
            with torch.inference_mode():
                y_fused = smm(x)
                self.assertGreater(_cos64(y_fused, lin(x)), 0.995)
                if smm._pad_in == 0:
                    x_fp8, s_a = qv._triton_per_token_quant_fp8(x, ((m + 15) // 16) * 16)
                    self.assertGreater(_cos64(smm.forward_quantized(x_fp8, s_a, m, out_dtype=torch.bfloat16), y_fused), 0.99999)
        lin = nn.Linear(64, 96, bias=True, dtype=torch.bfloat16, device="cuda")
        smm = _VitScaledMmLinear(lin, per_token=True).cuda()
        x, orig_smm = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda"), torch._scaled_mm
        with patch.object(torch, "_scaled_mm", side_effect=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no bias")) if "bias" in kw else orig_smm(*a, **kw)), torch.inference_mode():
            y_fb = smm(x)
            self.assertFalse(smm._scaled_mm_bias_supported)
            self.assertGreater(_cos64(y_fb, lin(x)), 0.995)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_triton_norm_gelu_unpad_quant_kernels(self):
        torch.manual_seed(2)
        m, m_pad, k = 100, 112, 1152
        x, res = torch.randn(m, k, dtype=torch.bfloat16, device="cuda"), torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w, b = torch.randn(k, dtype=torch.bfloat16, device="cuda"), torch.randn(k, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            ln_q, ln_s = fused_vit_layernorm_quant_fp8(x, w, b, 1e-6, m_pad=m_pad)
            upd_res, rln_q, rln_s = fused_vit_res_layernorm_quant_fp8(res, x, w, b, 1e-6, m_pad=m_pad)
            upd_b, ln_b = fused_vit_res_layernorm_bf16(res, x, w, b, 1e-6)
            gq, gs = fused_vit_gelu_quant_fp8(torch.randn(m, 4304, dtype=torch.bfloat16, device="cuda"), m_pad=m_pad)
            uq, us = fused_vit_unpad_quant_fp8(torch.randn(m, 16, 80, dtype=torch.bfloat16, device="cuda"), head_dim=72, m_pad=m_pad)
        self.assertEqual((tuple(ln_q.shape), tuple(ln_s.shape), tuple(gq.shape), tuple(uq.shape)), ((m_pad, k), (m_pad, 1), (m_pad, 4304), (m_pad, 16 * 72)))
        self.assertGreater(_cos64(_dequant(ln_q, ln_s, m), F.layer_norm(x, (k,), w, b, 1e-6)), 0.9995)
        self.assertGreater(_cos64(_dequant(rln_q, rln_s, m), F.layer_norm(res + x, (k,), w, b, 1e-6)), 0.9995)
        self.assertGreater(_cos64(upd_res, res + x), 0.999999)
        self.assertGreater(_cos64(upd_b, res + x), 0.999999)
        self.assertGreater(_cos64(ln_b, F.layer_norm(res + x, (k,), w, b, 1e-6)), 0.99999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_vectorized_qkv_rope_quant_parity(self):
        torch.manual_seed(3)
        qkv = torch.randn(300, 3 * 16 * 72, dtype=torch.bfloat16, device="cuda")
        cos, sin = torch.randn(300, 1, 72, dtype=torch.bfloat16, device="cuda"), torch.randn(300, 1, 72, dtype=torch.bfloat16, device="cuda")
        for quant_fp8 in (True, False):
            with torch.inference_mode():
                o1, sfn = _fused_vit_qkv_rope_pad_launch(qkv, cos, sin, 16, 72, 80, quant_fp8)
                sq1, sk1, sv1 = sfn() if callable(sfn) else sfn
                with patch.object(qv, "triton", None):
                    o0, sq0, sk0, sv0 = _fused_vit_qkv_rope_pad(qkv, cos, sin, 16, 72, 80, quant_fp8)
            self.assertEqual((tuple(o1.shape), o1.dtype), ((300, 3, 16, 80), torch.float8_e4m3fn if quant_fp8 else torch.bfloat16))
            if quant_fp8:
                o0_dq = o0[..., :72].float() * torch.tensor([sq0, sk0, sv0], device=o0.device).view(1, 3, 1, 1)
                o1_dq = o1[..., :72].float() * torch.tensor([sq1, sk1, sv1], device=o1.device).view(1, 3, 1, 1)
                self.assertGreater(_cos64(o0_dq, o1_dq), 0.9995)
            else:
                self.assertGreater(_cos64(o0[..., :72], o1[..., :72]), 0.9999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_attention_and_external_cuda_graph_capture(self):
        torch.manual_seed(23)
        cfg = Qwen3_5MoeVisionConfig(depth=8, hidden_size=512, intermediate_size=1024, num_heads=8, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=1024, num_position_embeddings=2304)
        cfg._attn_implementation = "sdpa"
        attn = Qwen3_5MoeVisionAttention(cfg).to(dtype=torch.bfloat16, device="cuda").eval()
        x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
        cu = torch.tensor([0, 128, 256], dtype=torch.int32, device="cuda")
        pos = (torch.randn(256, 1, 64, dtype=torch.bfloat16, device="cuda"), torch.randn(256, 1, 64, dtype=torch.bfloat16, device="cuda"))
        with torch.inference_mode():
            self.assertEqual(tuple(attn(x, cu_seqlens=cu, position_embeddings=pos, max_seqlen=128).shape), (256, 512))
            m_bf = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16).cuda().eval()
            m_bf._apply_vit_runtime_opts()
            gl, pv = [[1, 16, 12], [1, 14, 14]], torch.randn(16 * 12 + 14 * 14, 1536, dtype=torch.bfloat16, device="cuda")
            gt, static_pv = torch.tensor(gl, dtype=torch.int64, device="cuda"), pv.clone()
            _ = m_bf(static_pv, grid_thw=gt, grid_thw_list=gl, return_dict=True)
            s, g = torch.cuda.Stream(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                ext_out = m_bf(static_pv, grid_thw=gt, grid_thw_list=gl, return_dict=True).pooler_output
            with torch.cuda.stream(s):
                static_pv.copy_(pv * 2.0)
                g.replay()
            s.synchronize()
            eager = m_bf(pv * 2.0, grid_thw=gt, grid_thw_list=gl, return_dict=True).pooler_output
            g.reset()
        self.assertGreater(_cos64(ext_out, eager), 0.9999)
        if torch.cuda.get_device_capability(0) == (9, 0):
            with torch.inference_mode():
                m_fp8 = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16).cuda().eval()
                m_fp8.config.enable_vit_fp8 = True
                m_fp8._apply_vit_runtime_opts()
                _ = m_fp8(static_pv, grid_thw=gt, grid_thw_list=gl, return_dict=True)
                fg, fs = torch.cuda.CUDAGraph(), torch.cuda.Stream()
                with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                    with torch.cuda.graph(fg, stream=fs, capture_error_mode="thread_local"):
                        _ = m_fp8(static_pv, grid_thw=gt, grid_thw_list=gl, return_dict=True)
                fg.reset()
        prev_impl = attn.config._attn_implementation
        attn.config._attn_implementation = "flash_attention_2"
        try:
            with patch.object(qv, "flash_attn_varlen_func", None), patch.dict(qv.ALL_ATTENTION_FUNCTIONS, {"flash_attention_2": lambda m, q, *a, **kw: (q.transpose(1, 2), None)}), torch.inference_mode():
                self.assertEqual(tuple(attn(x, cu_seqlens=cu, position_embeddings=pos, max_seqlen=128).shape), (256, 512))
        finally:
            attn.config._attn_implementation = prev_impl


if __name__ == "__main__":
    unittest.main()
