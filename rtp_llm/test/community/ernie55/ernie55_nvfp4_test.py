"""ERNIE-5.5 mixed-precision NVFP4 + FP8 + BF16/FP32 weight, kernel, KV cache, and E2E tests."""

from __future__ import annotations
import json
import os
import socket
import tempfile
import unittest
from types import SimpleNamespace
from typing import Dict
from unittest import mock
import torch
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import build_model_config
from rtp_llm.config.py_config_modules import QuantizationConfig as CppQuantConfig
from rtp_llm.config.quant_config import ModelOptFp4Config, QuantizationConfig
from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (quantize_expert_to_nvfp4,)
from rtp_llm.models.ernie55 import Ernie55
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
from rtp_llm.models_py.modules.ernie55 import fused_moe, moe
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.inkling2.moe import _fake_quant_nvfp4_fouroversix_mae
from rtp_llm.ops import ProfilingDebugLoggingConfig
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_KV_KW = {"h_kv_entry_bytes": 288, "d_kv_entry_bytes": 416, "indexer_kv_entry_bytes": 132,}

def _write_cfg(tmpdir: str, n_layers: int, mini: bool = False, **ov) -> str:
    d, h = (128, 4) if mini else (4096, 64)
    k = d if mini else None
    cfg = {
        "model_type": "ernie5_5_moe", "num_hidden_layers": n_layers, "hidden_size": d,
        "intermediate_size": k or 14336, "vocab_size": 201216, "num_attention_heads": h, "head_dim": k or 512,
        "qk_rope_head_dim": 64, "q_lora_rank": k or 1024, "o_groups": 2 if mini else 8,
        "o_lora_rank": (d // 2) if mini else 1024,
        "compress_ratios": ([128, 128, -2] if mini else ([128, -2] * 4)[:n_layers] + [-2]), "index_head_dim": 128,
        "index_n_heads": 4 if mini else 64, "index_topk": 2048, "routed_scaling_factor": 3.0,
        "num_experts_per_tok": 2 if mini else 10, "n_routed_experts": 2 if mini else 512,
        "moe_intermediate_size": k or 2048, "moe_latent_size": k or 2048, "n_shared_experts": 1,
        "first_k_dense_replace": 1, "hybrid_mla_num_attention_heads": h, "hybrid_mla_q_lora_rank": k or 1024,
        "hybrid_mla_kv_lora_rank": k or 512, "hybrid_mla_qk_nope_head_dim": k or 192,
        "hybrid_mla_qk_rope_head_dim": 64, "hybrid_mla_v_head_dim": k or 256, "use_gated_attn": True,
        "gated_attn_use_q_lora": True, "use_vha_attention": True, "use_attn_merger": True,
        "add_full_attention_sink_bias": True, "latent_moe_use_norm": True, "moe_split_feature_routing": True,
        "routed_scaling_factor_learnable": True, "num_nextn_predict_layers": 0 if mini else 1, **ov,
    }
    p = os.path.join(tmpdir, "config.json")
    with open(p, "w") as f:
        json.dump(cfg, f)
    return p

def _build_nvfp4_moe_weights(args: Ernie55Args, seed: int, dev: torch.device, *, distinct_s2: bool = False):
    lw = sf.build_mxfp4_moe_weights(args, seed, dev)
    ref_lw = dict(lw)
    E, lat, inter = args.n_routed_experts, args.moe_latent_size, args.moe_inter_dim
    for t, (o, k, sd) in (("w1", (inter, lat, 100)), ("w3", (inter, lat, 200)), ("w2", (lat, inter, 300)),):
        g = torch.Generator("cpu").manual_seed(seed + sd)
        bf16 = (torch.randn((E, o, k), generator=g) * (0.7 / (k**0.5))).bfloat16()
        ts = [quantize_expert_to_nvfp4(bf16[e], block_size=16) for e in range(E)]
        p, s, s2 = (torch.stack([q[i] for q in ts], 0).to(dev) for i in range(3))
        bf16 = bf16.to(dev)
        if t == "w3" and distinct_s2:
            s2, bf16 = s2 * 2.5, (bf16.float() * 2.5).bfloat16()
        w_k, s_k, s2_k, is_k = {
            "w1": (W.ernie_routed_w1_w, W.ernie_routed_w1_s, W.ernie_routed_w1_s2, W.ernie_routed_w1_i_s),
            "w2": (W.ernie_routed_w2_w, W.ernie_routed_w2_s, W.ernie_routed_w2_s2, W.ernie_routed_w2_i_s),
            "w3": (W.ernie_routed_w3_w, W.ernie_routed_w3_s, W.ernie_routed_w3_s2, W.ernie_routed_w3_i_s),
        }[t]
        lw[w_k], lw[s_k] = (p, s,)
        lw[s2_k] = s2
        lw[is_k] = torch.ones(E, dtype=torch.float32, device=dev)
        ref_lw[w_k] = bf16
    return lw, ref_lw

def _unquantize_idx_wq_b(lw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = dict(lw)
    sc = out.pop(W.ernie_indexer_wq_b_s, None)
    if sc is not None:
        w = out[W.ernie_indexer_wq_b_w]
        out[W.ernie_indexer_wq_b_w] = sf.dequant_fp8_2d_to_fp32(w, sc).bfloat16()
    return out

class Ernie55Nvfp4ConfigAndLoaderTest(unittest.TestCase):
    """(a) Config, KV cache descriptors, and BF16 QAD / offline ModelOpt loader mapping."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_online_and_offline_modelopt_nvfp4_config_and_kv_specs(self):
        eq, kvc, tmp = self.assertEqual, KVCacheConfig(), self._tmp.name

        def _kv(c, lid):
            return {d.tag: d for d in c.kv_cache_spec_descs[lid]}
        _write_cfg(tmp, 3, compress_ratios=[128, 128, -2, -2])
        cfg = Ernie55._create_config(tmp)
        ma = ModelArgs()
        ma.ckpt_path, ma.tokenizer_path, ma.model_type = tmp, tmp, "ernie5_5_moe"
        cfg.quantization = "MODELOPT_NVFP4"
        cpp_q = CppQuantConfig()
        cpp_q.quantization = "MODELOPT_NVFP4"
        build_model_config(
            model_config=cfg, model_args=ma, kv_cache_config=kvc,
            profiling_debug_logging_config=ProfilingDebugLoggingConfig(), quantization_config=cpp_q,
        )
        Ernie55._apply_kv_cache_config(cfg, kvc)
        self.assertIsInstance(cfg.quant_config, ModelOptFp4Config)
        eq(cfg.quant_config.hybrid_attn_quant_method, "FP8_PER_BLOCK")
        eq(cfg.dense_weight_dtype, "fp8")
        eq(cfg.ernie55_config["kv_cache_quant_method"], "nvfp4")
        hm, dm = _kv(cfg, 0), _kv(cfg, 2)
        eq((hm["hca_kv"].entry_elems, hm["swa_kv"].entry_elems), (288, 288))
        eq(hm["hca_state"].entry_elems, 1024)
        eq(dm["d_kv"].entry_elems, 416)
        eq(dm["d_kv"].block_stride_bytes_alignment, 0)
        eq(dm["ernie_indexer_kv"].entry_elems, 132)
        ea = Ernie55Args.from_model_config(cfg)
        self.assertTrue(ea.is_nvfp4_experts and ea.is_nvfp4_kv)
        w4 = {"weights": {"type": "float", "num_bits": 4, "group_size": 16}}
        w8 = {"weights": {"type": "float", "num_bits": 8, "group_size": [128, 128]}}
        qc = {
            "quant_method": "modelopt_nvfp4", "kv_cache_quant_method": "nvfp4",
            "hybrid_attn_quant_method": "FP8_PER_BLOCK", "exclude": [r"\.indexer\."],
            "config_groups": {"group_0": {**w4, "input_activations": w4["weights"]}, "group_1": w8,},
        }
        _write_cfg(tmp, 2, compress_ratios=[128, -2, -2], quantization_config=qc,)
        off_cfg = Ernie55._create_config(tmp)
        Ernie55._apply_kv_cache_config(off_cfg, kvc)
        lq = QuantizationConfig.load_from_ckpt(tmp)
        self.assertTrue(lq.is_modelopt_fp4 and lq.is_quanted())
        eq(lq.hybrid_attn_quant_method, "FP8_PER_BLOCK")
        eq(lq.kv_cache_quant_method, "nvfp4")
        eq(off_cfg.expert_weight_dtype, "nvfp4")
        eq(_kv(off_cfg, 0)["swa_kv"].entry_elems, 288)
        eq(_kv(off_cfg, 1)["d_kv"].entry_elems, 416)

def _routed_46_ref(lw, z, probs, idx, args, blin):
    z46, out, dq = (_fake_quant_nvfp4_fouroversix_mae(z), torch.zeros_like(z), fused_moe.dequantize_nvfp4_weight,)
    for e in range(args.n_routed_experts):
        mask = idx == e
        if bool(mask.any()):
            ti, ki = torch.where(mask)
            routed_keys = {
                "w1": (W.ernie_routed_w1_w, W.ernie_routed_w1_s, W.ernie_routed_w1_s2),
                "w2": (W.ernie_routed_w2_w, W.ernie_routed_w2_s, W.ernie_routed_w2_s2),
                "w3": (W.ernie_routed_w3_w, W.ernie_routed_w3_s, W.ernie_routed_w3_s2),
            }
            w1, w3, w2 = [
                dq(
                    lw[routed_keys[t][0]][e], lw[routed_keys[t][1]][e],
                    lw[routed_keys[t][2]][e], torch.float32,
                )
                for t in ("w1", "w3", "w2")
            ]
            ze = z46[ti].float()
            hq = _fake_quant_nvfp4_fouroversix_mae(
                moe.situ_glu_cat(ze @ w1.t(), ze @ w3.t(), args.activation_situ_beta, blin)
            ).float()
            out.index_add_(0, ti, ((hq @ w2.t()) * probs[ti, ki].unsqueeze(-1)).bfloat16())
    return out

@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU NVFP4 tests")
class Ernie55Nvfp4GpuTest(unittest.TestCase):
    """SM103 GPU parity for NVFP4 MoE, FP8 attention, NVFP4 H/D KV, and mini-layer E2E."""

    @classmethod
    def setUpClass(cls):
        cls.device, cls.cap = torch.device("cuda", 0), torch.cuda.get_device_capability(0)
        print(
            f"[SM103-ENV] host={socket.gethostname()} device={torch.cuda.get_device_name(0)} sm={cls.cap}",
            flush=True,
        )

    def test_nvfp4_moe_prefill_decode_cudagraph_and_ref_parity(self):
        dev, bf16 = self.device, torch.bfloat16
        args = sf.full_args(False, max_seq_len=2048)
        args.n_routed_experts, args.n_activated_experts = 16, 4
        args.expert_weight_dtype = "nvfp4"
        g = torch.Generator("cpu").manual_seed(77)

        def _rnd(r, c, sc):
            return (torch.randn(r, c, generator=g) * sc).to(dev, bf16)
        for blin, ds2 in ((25.0, False), (None, True)):
            args.activation_situ_linear_beta = blin
            lw, ref_lw = _build_nvfp4_moe_weights(args, 4242, dev, distinct_s2=ds2)
            fused = fused_moe.ErnieFusedLatentMoe(args, lw, ep_size=1, ep_rank=0)
            self.assertTrue(fused.is_nvfp4_routed and fused._nvfp4_runner is not None)
            if self.cap[0] == 10:
                self.assertTrue(fused._nvfp4_runner.use_blackwell_cutedsl)
            ref_w4 = moe.ErnieLatentMoe(args, lw)
            ref_bf = moe.ErnieLatentMoe(args, ref_lw)
            for T, dec in ((1, True), (6, True), (40, False)):
                x, z_in = _rnd(T, args.dim, 0.25), _rnd(T, args.moe_latent_size, 0.5)
                with torch.no_grad():
                    yf, yw4, ybf = fused(x, is_decode=dec), ref_w4(x), ref_bf(x)
                    probs, idx = fused.router(x)
                    rc = fused._nvfp4_runner(z_in, probs, idx)
                    r46 = _routed_46_ref(lw, z_in, probs, idx, args, blin)
                c46, cw4, cbf = (sf.cosine_sim(rc, r46), sf.cosine_sim(yf, yw4), sf.cosine_sim(yf, ybf),)
                print(
                    f"[NVFP4-MOE-PARITY] blin={blin} s2={ds2} T={T} d={dec} "
                    f"c46={c46:.4f} cw4={cw4:.4f} cbf={cbf:.4f}",
                    flush=True,
                )
                self.assertTrue(torch.isfinite(yf).all())
                self.assertTrue(c46 > 0.996 and cw4 > 0.978 and cbf > 0.965)
            x_pf = _rnd(48, args.dim, 0.25)
            with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("CUDA .item()")):
                self.assertTrue(torch.isfinite(fused(x_pf, is_decode=False)).all())
            z_f8, z_sc, _, probs, idx = fused.project_input_and_route(x_pf)
            r_ep = fused.forward_routed_experts(z_f8, z_sc, probs, idx, is_decode=False, active_tokens=40)
            self.assertEqual(tuple(r_ep.shape), (48, args.moe_latent_size))
            self.assertEqual(float(r_ep[40:].abs().max()), 0.0)
        x_cg = _rnd(4, args.dim, 0.25)
        _ = fused(x_cg, is_decode=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_cg = fused(x_cg, is_decode=True)
        y_eager = fused(x_cg, is_decode=True)
        graph.replay()
        torch.cuda.synchronize()
        self.assertGreater(sf.cosine_sim(y_cg, y_eager), 0.999)

    def test_e2e_mini_3layer_ernie55_nvfp4_model_prefill_and_decode(self):
        dev, bf16, ti32 = self.device, torch.bfloat16, torch.int32
        args, t_mw, _, _ = sf.build_full_model_weights(dev, max_seq_len=2048)
        args.n_layers, args.compress_ratios, args.first_k_dense = 3, [128, 128, -2], 1
        args.n_routed_experts, args.n_activated_experts = 16, 4
        args.expert_weight_dtype, args.kv_cache_quant_method = "nvfp4", "nvfp4"
        cfg = sf.model_config_from_args(args)
        cfg.expert_weight_dtype, cfg.kv_cache_spec_descs = "nvfp4", []
        cfg.ernie55_config.update({"expert_weight_dtype": "nvfp4", "kv_cache_quant_method": "nvfp4"})
        Ernie55._apply_kv_cache_config(cfg, KVCacheConfig())
        layers = [sf.build_layer_weights(args, True, 100, dev)]
        for is_h, sd in ((True, 200), (False, 300)):
            lw = sf.build_hc_weights(args, sd, dev)
            lw[W.pre_ln_gamma] = torch.ones(args.dim, dtype=bf16, device=dev)
            lw[W.post_ln_gamma] = torch.ones(args.dim, dtype=bf16, device=dev)
            aw = (
                sf.build_h_attn_weights(args, sd + 1, dev, with_compressor=True)
                if is_h
                else _unquantize_idx_wq_b(sf.build_d_attn_weights(args, sd + 1, dev, with_flashindexer=False))
            )
            lw.update(aw)
            lw.update(_build_nvfp4_moe_weights(args, sd + 2, dev)[0])
            layers.append(lw)
        mw = SimpleNamespace(global_weights=t_mw.global_weights, weights=layers)
        model = Ernie55Model(cfg, None, mw, None, max_generate_batch_size=4)
        cache = fk.FakeKVCache([fk.H_TAGS, fk.H_TAGS, fk.D_TAGS], 2, 24, dev, args, **_KV_KW)
        model.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))
        req = fk.FakeRequest(cache)
        toks = torch.arange(1, 33, dtype=ti32, device=dev)
        dec_tok = torch.tensor([42], dtype=ti32, device=dev)
        with torch.no_grad():
            h_pf = fk.prefill(model.transformer, cache, [req], [(toks, 0)], dev)
            h_dec = fk.decode(model.transformer, cache, [req], dec_tok, [32], dev)
        self.assertEqual(tuple(h_pf.shape), (32, args.dim))
        self.assertEqual(tuple(h_dec.shape), (1, args.dim))
        self.assertTrue(torch.isfinite(h_pf).all() and torch.isfinite(h_dec).all())

    def test_mixed_fp8_weight_preserves_scales_with_bf16_compute_dtype(self):
        from rtp_llm.model_loader.ernie55_nvfp4_quant_weight import Ernie55MixedFp8Weight
        from rtp_llm.model_loader.tensor_source import TensorSource
        from rtp_llm.model_loader.weight_module import AtomicWeight
        from rtp_llm.utils.model_weight import CkptWeightInfo, identity

        class _DictTensorSource(TensorSource):
            def __init__(self, tensors: Dict[str, torch.Tensor]):
                self._tensors = tensors

            def has_tensor(self, name: str) -> bool:
                return name in self._tensors

            def load_tensor(self, name: str, data_type=None):
                t = self._tensors[name]
                return [t.to(data_type) if data_type is not None else t]

            def get_database(self):
                return None

        src_w = AtomicWeight(
            name=W.ernie_attn_gate_w,
            weights=[CkptWeightInfo("model.layers.{i}.self_attn.gate_proj.weight", identity)],
            data_type=torch.bfloat16,
        )
        qcfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            kv_cache_quant_method="nvfp4",
        )
        mw = Ernie55MixedFp8Weight(src_w, qcfg, name=src_w.name)
        lc = SimpleNamespace(compute_dtype=torch.bfloat16)

        torch.manual_seed(11)
        fp8_vals = (torch.randn(256, 256, dtype=torch.float32) * 3.0).to(torch.float8_e4m3fn)
        ue8m0_sc = torch.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=torch.float32)
        ts_ue = _DictTensorSource({
            "model.layers.0.self_attn.gate_proj.weight": fp8_vals,
            "model.layers.0.self_attn.gate_proj.weight_scale_inv": ue8m0_sc,
        })
        out_ue = mw._load_raw_tensor(ts_ue, 0, str(self.device), lc)
        self.assertEqual(out_ue[W.ernie_attn_gate_w].dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(out_ue[W.ernie_attn_gate_w].cpu().view(torch.uint8), fp8_vals.view(torch.uint8)))
        torch.testing.assert_close(out_ue[W.ernie_attn_gate_s].cpu(), ue8m0_sc, rtol=0.0, atol=0.0)

        non_ue8m0_sc = torch.tensor([[0.37, 0.19], [0.73, 0.61]], dtype=torch.float32)
        ts_non = _DictTensorSource({
            "model.layers.0.self_attn.gate_proj.weight": fp8_vals,
            "model.layers.0.self_attn.gate_proj.weight_scale_inv": non_ue8m0_sc,
        })
        out_non = mw._load_raw_tensor(ts_non, 0, str(self.device), lc)
        exp_sc = non_ue8m0_sc.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        ref_mat = fp8_vals.float() * exp_sc
        got_sc = out_non[W.ernie_attn_gate_s].cpu().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        got_mat = out_non[W.ernie_attn_gate_w].cpu().float() * got_sc
        self.assertLess(float((got_mat - ref_mat).norm() / ref_mat.norm().clamp_min(1e-12)), 0.08)

if __name__ == "__main__":
    unittest.main()
