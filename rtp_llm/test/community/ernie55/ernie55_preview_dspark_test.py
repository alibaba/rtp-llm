"""GPU and config/weight unit tests for ERNIE-5.5-Flash-Preview and DSpARK."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.models.ernie55 import (
    Ernie55,
    Ernie55DSpark,
    Ernie55DSparkWeight,
    Ernie55Weight,
)
from rtp_llm.models.ernie55.kv_cache import (
    D_KV_TAG,
    HCA_KV_TAG,
    HCA_STATE_TAG,
    INDEXER_KV_TAG,
    SWA_KV_TAG,
    build_ernie55_dspark_kv_cache_spec_descs,
)
from rtp_llm.models_py.model_desc.ernie55 import (
    Ernie55DSparkModel,
    Ernie55Model,
    Ernie55MtpModel,
)
from rtp_llm.models_py.modules.ernie55.decode.decode_fmha_impl import (
    Ernie55DecodeFmhaImpl,
)
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.fused_moe import ErnieFusedLatentMoe
from rtp_llm.models_py.modules.ernie55.moe import ErnieLatentMoe
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    ernie_d_paged_fp8_indexer,
    ernie_h_dspark_commit_kv,
    ernie_h_dspark_scatter_kv,
    flashindexer_select_heads_fused,
    flashindexer_select_heads_ref,
)
from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig, RoleType
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    H_TAGS,
    TPB,
    FakeKVCache,
    FakeRequest,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_model_inputs as _sf_build_model_inputs,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_mxfp4_moe_weights as _build_mxfp4_moe_weights,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_preview_layer_weights as _build_layer_weights,
)
from rtp_llm.test.community.ernie55.synth_fixtures import cosine_sim as _cosine_sim
from rtp_llm.test.community.ernie55.synth_fixtures import mk_fp8 as _sf_mk_fp8
from rtp_llm.test.community.ernie55.synth_fixtures import preview_args as _full_args
from rtp_llm.test.community.ernie55.synth_fixtures import (
    preview_model_config_from_args as _model_config_from_args,
)
from rtp_llm.utils.model_weight import W


def _mk_fp8(
    out_dim: int,
    in_dim: int,
    seed: int,
    device: torch.device,
    std: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _sf_mk_fp8(out_dim, in_dim, seed, device, std=std, low_rank=False)


def _build_inputs(
    reqs: Sequence[FakeRequest],
    input_ids: torch.Tensor,
    input_lengths: Sequence[int],
    start_positions: Sequence[int],
    *,
    is_prefill: bool,
    is_target_verify: bool = False,
    use_device_proxy: bool = False,
    input_hiddens: Optional[torch.Tensor] = None,
    device: torch.device,
):
    return _sf_build_model_inputs(
        reqs,
        input_ids,
        input_lengths,
        start_positions,
        is_prefill=is_prefill,
        is_target_verify=is_target_verify,
        is_s_padded=False,
        use_device_length_proxy=use_device_proxy,
        auto_proxy_large_batch=False,
        always_proxy_prefix_dev=True,
        input_hiddens=input_hiddens,
        device=device,
    )


def _preview_config_dict(num_layers: int = 8) -> dict:
    # Repeat 7 H + 1 D cadence up to num_layers, matching Preview topology.
    ratios = [(128 if (i % 8 != 7) else -2) for i in range(num_layers)]
    return {
        "architectures": ["Ernie5_5_MoeForCausalLM"],
        "model_type": "ernie5_5_moe",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "add_full_attention_sink_bias": True,
        "bos_token_id": 1,
        "compress_ratios": ratios,
        "compress_rope_theta": 160000.0,
        "csa_dense_mode": True,
        "dspark_block_size": 7,
        "dspark_markov_rank": 256,
        "dspark_noise_token_id": 1024,
        "dspark_target_layer_ids": [
            max(0, num_layers - 3),
            max(0, num_layers - 2),
            num_layers - 1,
        ],
        "eos_token_id": [2, 8],
        "first_k_dense_replace": 1,
        "gated_attn_act": "sigmoid",
        "gated_attn_use_q_lora": True,
        "gated_linear_unit": True,
        "hc_eps": 1e-6,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 512,
        "hidden_act": "situ",
        "hidden_size": 4096,
        "hybrid_mla_attention": "mqa_dsa",
        "hybrid_mla_kv_lora_rank": 512,
        "hybrid_mla_num_attention_heads": 64,
        "hybrid_mla_num_key_value_heads": 64,
        "hybrid_mla_q_lora_rank": 1024,
        "hybrid_mla_qk_nope_head_dim": 192,
        "hybrid_mla_qk_rope_head_dim": 64,
        "hybrid_mla_v_head_dim": 256,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 2048,
        "intermediate_size": 14336,
        "kv_lora_rank": 512,
        "latent_moe_use_norm": True,
        "max_position_embeddings": 1048576,
        "moe_group_experts": False,
        "moe_intermediate_size": 2048,
        "moe_latent_size": 2048,
        "moe_layer_freq": 1,
        "moe_shared_expert_gate": False,
        "moe_split_feature_routing": True,
        "moe_token_dispatcher_type": "deepep",
        "mtp_shared_last_layer": True,
        "multimax": "lm_head",
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 10,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 1,
        "num_nextn_predict_layers": 0,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "pad_token_id": 0,
        "q_lora_rank": 1024,
        "qk_nope_head_dim": 448,
        "qk_norm_type": "per_head",
        "qk_pos_emb_head_dim": 64,
        "qk_rope_head_dim": 64,
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "expert_dtype": "mxfp4",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
        "rms_norm_eps": 1e-6,
        "rope_interleave": True,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
        },
        "rope_theta": 8000000,
        "routed_scaling_factor": 3.0,
        "routed_scaling_factor_learnable": True,
        "scoring_func": "sigmoid",
        "sliding_window": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_attn_merger": True,
        "use_gated_attn": True,
        "use_vha_attention": True,
        "vocab_size": 201216,
    }


class Ernie55PreviewConfigAndWeightTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_preview_config_mxfp4_dspark_and_flashindexer_sidecar_loader(self) -> None:
        ckpt_dir = self._tmp.name
        cfg_dict = _preview_config_dict(num_layers=8)
        with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f)

        # Synthetic model shard + FlashIndexer sidecar safetensors
        fi_dir = os.path.join(ckpt_dir, "flashindexer")
        os.makedirs(fi_dir, exist_ok=True)
        main_tensors = {
            "model.embed_tokens.weight": torch.zeros((16, 4096), dtype=torch.bfloat16),
            "model.mtp.0.input_layernorm.weight": torch.ones(
                4096, dtype=torch.bfloat16
            ),
            "model.mtp.1.input_layernorm.weight": torch.ones(
                4096, dtype=torch.bfloat16
            ),
            "model.mtp.2.input_layernorm.weight": torch.ones(
                4096, dtype=torch.bfloat16
            ),
            "model.mtp.confidence_head.projection.weight": torch.zeros(
                (1, 4352), dtype=torch.bfloat16
            ),
        }
        save_file(main_tensors, os.path.join(ckpt_dir, "model.safetensors"))
        with open(
            os.path.join(ckpt_dir, "model.safetensors.index.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump({"weight_map": {k: "model.safetensors" for k in main_tensors}}, f)

        fi_tensors = {
            "model.layers.7.self_attn.core_attention.indexer.linear_gate.weight": torch.randn(
                (64, 4096), dtype=torch.bfloat16
            ),
            "model.layers.7.self_attn.core_attention.indexer.flashindexer_bias": torch.zeros(
                (64,), dtype=torch.bfloat16
            ),
        }
        save_file(fi_tensors, os.path.join(fi_dir, "flashindexer.safetensors"))

        target_cls = ModelFactory.get_model_cls("ernie5_5_moe")
        self.assertIs(target_cls, Ernie55)
        dspark_cls = ModelFactory.get_model_cls("ernie5_5_dspark")
        self.assertIs(dspark_cls, Ernie55DSpark)

        target_cfg = Ernie55.create_config(ckpt_dir)
        self.assertEqual(target_cfg.expert_weight_dtype, "mxfp4")
        self.assertTrue(target_cfg.ernie55_config["has_compressor"])
        self.assertTrue(target_cfg.ernie55_config["has_flashindexer"])
        self.assertEqual(target_cfg.dspark_target_layer_ids, [5, 6, 7])
        self.assertEqual(target_cfg.dspark_markov_rank, 256)
        self.assertEqual(target_cfg.dspark_noise_token_id, 1024)
        self.assertEqual(target_cfg.ernie55_config["dspark_block_size"], 7)
        target_args = Ernie55Args.from_model_config(target_cfg)
        self.assertEqual(target_args.expert_weight_dtype, "mxfp4")
        self.assertTrue(target_args.has_flashindexer)
        self.assertTrue(target_args.has_compressor)

        target_weight = Ernie55Weight(
            target_cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
        )
        target_weight._process_meta({}, set(main_tensors.keys()))
        t_info = target_weight.get_weight_info()
        # D-layer 7 carries MXFP4 int8 + float8_e8m0fnu routed weights and FlashIndexer gate weights
        d_by_name = {w.name: w for w in t_info.layer_weights[7]}
        self.assertIn(W.ernie_indexer_gate_w, d_by_name)
        self.assertIn(W.ernie_indexer_gate_bias, d_by_name)
        self.assertEqual(d_by_name[W.ernie_routed_w1_w].data_type, torch.int8)
        self.assertEqual(d_by_name[W.ernie_routed_w1_s].data_type, torch.float8_e8m0fnu)
        # Ensure MXFP4 experts do NOT raise quant dispatch collisions when FP8 quant runs
        qinfo = t_info.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        d_fp8_names = {
            w.name
            for w in qinfo.layer_weights[7]
            if "Ernie55PerBlockFp8Weight" in repr(w)
        }
        self.assertIn(W.ernie_attn_o_w, d_fp8_names)
        self.assertNotIn(W.ernie_routed_w1_w, d_fp8_names)

        # Verify Ernie55.create_model_loader discovers FlashIndexer sidecar tensors
        target_cfg.ckpt_path = ckpt_dir
        target_cfg.phy2log_path = ""
        fake_engine_model = Ernie55.__new__(Ernie55)
        fake_engine_model.model_config = target_cfg
        fake_engine_model.parallelism_config = ParallelismConfig()
        fake_engine_model.hw_kernel_config = HWKernelConfig()
        fake_engine_model.kv_cache_config = KVCacheConfig()
        fake_engine_model.moe_config = MoeConfig()
        fake_engine_model.merge_lora = False
        fake_engine_model.load_method = LoadMethod.AUTO
        fake_engine_model.force_cpu_load_weights = False
        fake_engine_model.loader_recycle_handles = False
        fake_engine_model.moe_pure_tp_preshard = False
        fake_engine_model.custom_module = None
        loader = fake_engine_model.create_model_loader()
        loaded_gate = loader.get_load_config().database.load_tensor(
            "model.layers.7.self_attn.core_attention.indexer.linear_gate.weight"
        )
        self.assertEqual(len(loaded_gate), 1)
        self.assertEqual(tuple(loaded_gate[0].shape), (64, 4096))

        # Verify Ernie55DSpark config, KV cache specs, and Ernie55DSparkWeight mappings
        dspark_cfg = Ernie55DSpark.create_config(ckpt_dir)
        self.assertEqual(dspark_cfg.num_layers, 3)
        self.assertTrue(dspark_cfg.is_mtp)
        self.assertFalse(dspark_cfg.ernie55_config["has_compressor"])
        self.assertFalse(dspark_cfg.ernie55_config["has_flashindexer"])
        self.assertTrue(dspark_cfg.ernie55_config["use_plain_rope"])
        self.assertTrue(dspark_cfg.ernie55_config["dspark_enable_confidence_head"])
        for layer_descs in dspark_cfg.kv_cache_spec_descs:
            self.assertEqual([d.tag for d in layer_descs], [SWA_KV_TAG])
        self.assertEqual(
            [
                [d.tag for d in l]
                for l in build_ernie55_dspark_kv_cache_spec_descs(2, 512)
            ],
            [[SWA_KV_TAG], [SWA_KV_TAG]],
        )

        dspark_weight = Ernie55DSparkWeight(
            dspark_cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
        )
        dspark_weight._process_meta({}, set(main_tensors.keys()))
        dspark_info = dspark_weight.get_weight_info()
        dspark_global = {w.name: w for w in dspark_info.weights}
        self.assertIn(W.dspark_markov_w1, dspark_global)
        self.assertIn(W.dspark_markov_w2, dspark_global)
        self.assertIn(W.dspark_multimax_ranges, dspark_global)
        self.assertIn(W.dspark_multimax_ts, dspark_global)
        self.assertIn(W.dspark_hidden_norm_gamma, dspark_global)
        self.assertIn(W.ernie_dspark_fc_w, dspark_global)
        self.assertIn(W.ernie_dspark_confidence_w, dspark_global)
        # DSpARK draft layer 0 uses model.mtp.0.*, has MXFP4 routed experts, and omits compressor
        layer0_names = {w.name for w in dspark_info.layer_weights[0]}
        self.assertIn(W.ernie_routed_w1_w, layer0_names)
        self.assertNotIn(W.ernie_compressor_wkv, layer0_names)
        self.assertEqual(
            dspark_info.layer_weights[0][0].weights[0].name.split(".")[1], "mtp"
        )
        # Ensure Base compressor H-layer KV cache layout stays intact when has_compressor=True
        target_tags = [d.tag for d in target_cfg.kv_cache_spec_descs[0]]
        self.assertEqual(target_tags, [HCA_KV_TAG, HCA_STATE_TAG, SWA_KV_TAG])
        d_target_tags = [d.tag for d in target_cfg.kv_cache_spec_descs[7]]
        self.assertEqual(d_target_tags, [D_KV_TAG, INDEXER_KV_TAG])


class Ernie55Mxfp4FusedMoeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for MXFP4 fused MoE test")
        cls.device = torch.device("cuda")

    def test_mxfp4_prefill_decode_cuda_graph_and_ep_parity(self) -> None:
        args = _full_args(n_layers=2, n_routed_experts=8, n_activated_experts=4)
        moe_lw = _build_mxfp4_moe_weights(args, seed=3100, device=self.device)

        eager = ErnieLatentMoe(args, copy.copy(moe_lw)).eval()
        fused = ErnieFusedLatentMoe(
            args, copy.copy(moe_lw), ep_size=1, ep_rank=0
        ).eval()
        self.assertTrue(fused.is_mxfp4_routed)

        # Prefill sizes across edge / multi-token PSUM regimes
        for m in (1, 17, 128):
            g = torch.Generator(device="cpu").manual_seed(4000 + m)
            x = (torch.randn(m, args.dim, generator=g) * 0.4).to(
                dtype=torch.bfloat16, device=self.device
            )
            with torch.inference_mode():
                ref = eager(x)
                out = fused(x, is_decode=False)
            self.assertEqual(tuple(out.shape), (m, args.dim))
            self.assertGreater(_cosine_sim(out, ref), 0.992)

        # Decode + CUDA Graph capture & replay with mutated live activations
        b_dec = 8
        g_dec = torch.Generator(device="cpu").manual_seed(4200)
        x_dec = (torch.randn(b_dec, args.dim, generator=g_dec) * 0.4).to(
            dtype=torch.bfloat16, device=self.device
        )
        with torch.inference_mode():
            ref_dec = eager(x_dec)
            eager_fused_dec = fused(x_dec, is_decode=True)
        self.assertGreater(_cosine_sim(eager_fused_dec, ref_dec), 0.992)

        with torch.inference_mode():
            fused(x_dec, is_decode=True)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_out = fused(x_dec, is_decode=True)

            x_new = (torch.randn(b_dec, args.dim, generator=g_dec) * 0.4).to(
                dtype=torch.bfloat16, device=self.device
            )
            x_dec.copy_(x_new)
            graph.replay()
            torch.cuda.synchronize(self.device)
            ref_new = eager(x_new)
            self.assertGreater(_cosine_sim(cg_out, ref_new), 0.992)
            graph.reset()
            del graph, cg_out

        # EP=2 rank with zero tokens routed locally returns zeros cleanly without failing
        ep_lw = dict(moe_lw)
        for key in (
            W.ernie_routed_w1_w,
            W.ernie_routed_w1_s,
            W.ernie_routed_w2_w,
            W.ernie_routed_w2_s,
            W.ernie_routed_w3_w,
            W.ernie_routed_w3_s,
        ):
            ep_lw[key] = moe_lw[key][:4].contiguous()
        fused_ep0 = ErnieFusedLatentMoe(args, ep_lw, ep_size=2, ep_rank=0).eval()
        with torch.inference_mode():
            zf, zs, _, pr, _ = fused_ep0.project_input_and_route(x_dec)
            remote_only_ids = torch.full(
                (b_dec, args.n_activated_experts),
                5,
                device=self.device,
                dtype=torch.int32,
            )
            routed_zero = fused_ep0.forward_routed_experts(
                zf, zs, pr, remote_only_ids, is_decode=False
            )
            self.assertEqual(float(routed_zero.abs().max().item()), 0.0)


class Ernie55FlashIndexerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for FlashIndexer test")
        cls.device = torch.device("cuda")

    def test_flashindexer_select_heads_fused_and_paged_indexer_parity(self) -> None:
        for num_tokens in (0, 1, 17, 128, 300):
            g = torch.Generator(device="cpu").manual_seed(5100 + num_tokens)
            q = torch.randn(num_tokens, 64, 128, generator=g).to(
                dtype=torch.float8_e4m3fn, device=self.device
            )
            weights = torch.randn(num_tokens, 64, generator=g, dtype=torch.float32).to(
                self.device
            )
            gate_w = (torch.randn(64, 4096, generator=g) * 0.05).to(
                dtype=torch.bfloat16, device=self.device
            )
            bias = torch.linspace(
                -0.2, 0.2, 64, dtype=torch.bfloat16, device=self.device
            )
            hidden = (torch.randn(num_tokens, 4096, generator=g) * 0.2).to(
                dtype=torch.bfloat16, device=self.device
            )

            q_ref, w_ref = flashindexer_select_heads_ref(
                q, weights, gate_w, bias, hidden, topk_heads=8
            )
            q_fus, w_fus = flashindexer_select_heads_fused(
                q, weights, gate_w, bias, hidden, topk_heads=8
            )
            self.assertEqual(tuple(q_fus.shape), (num_tokens, 8, 128))
            self.assertEqual(tuple(w_fus.shape), (num_tokens, 8))
            if num_tokens > 0:
                self.assertTrue(
                    torch.equal(q_fus.to(torch.float32), q_ref.to(torch.float32))
                )
                self.assertLess((w_fus - w_ref).abs().max().item(), 2e-2)

        # End-to-end paged FlashIndexer top-k set parity vs all-heads 8-head slice oracle
        seq_len = 160
        num_blocks = 8
        idx_pool_fp8 = torch.zeros(
            (num_blocks, TPB, 128), dtype=torch.float8_e4m3fn, device=self.device
        )
        idx_pool_f32 = torch.ones(
            (num_blocks, TPB), dtype=torch.float32, device=self.device
        )
        d_pool_bf16 = torch.zeros(
            (num_blocks, TPB, 576), dtype=torch.bfloat16, device=self.device
        )
        g = torch.Generator(device="cpu").manual_seed(5500)
        k_vals = torch.randn(seq_len, 128, generator=g).clamp(-4.0, 4.0)
        idx_pool_fp8[1, :seq_len] = k_vals.to(
            dtype=torch.float8_e4m3fn, device=self.device
        )
        bt = torch.tensor([[1]], dtype=torch.int32, device=self.device)

        q_fp8 = (torch.randn(seq_len, 64, 128, generator=g) * 0.5).to(
            dtype=torch.float8_e4m3fn, device=self.device
        )
        w_fold = torch.ones((seq_len, 64), dtype=torch.float32, device=self.device)
        gate_w = (torch.randn(64, 4096, generator=g) * 0.05).to(
            dtype=torch.bfloat16, device=self.device
        )
        bias = torch.linspace(-1.0, 1.0, 64, dtype=torch.bfloat16, device=self.device)
        hidden = (torch.randn(seq_len, 4096, generator=g) * 0.2).to(
            dtype=torch.bfloat16, device=self.device
        )
        pos_q = torch.arange(seq_len, dtype=torch.int32, device=self.device)
        doc_q = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)
        seq_end = torch.tensor([seq_len], dtype=torch.int32, device=self.device)
        rem_lens = torch.tensor([seq_len], dtype=torch.int32, device=self.device)
        zero_off = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)

        cu_kv = torch.tensor([0, seq_len], dtype=torch.int32, device=self.device)
        ks_i32 = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)
        ke_i32 = torch.arange(1, seq_len + 1, dtype=torch.int32, device=self.device)

        _, phys_fi, len_fi = ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_q,
            doc_q,
            seq_end,
            rem_lens,
            idx_pool_fp8,
            idx_pool_f32,
            bt,
            TPB * 132,
            132,
            TPB,
            TPB,
            d_pool_bf16,
            bt,
            TPB * 576,
            num_blocks,
            TPB,
            TPB,
            is_prefill=True,
            window_size=128,
            topk=16,
            total_d_kv=seq_len,
            max_seqlen_k=seq_len,
            cu_kv_i32=cu_kv,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
            max_ctx_len=seq_len,
            zero_offsets_i32=zero_off,
            flashindexer_gate_w=gate_w,
            flashindexer_bias=bias,
            hidden_2d=hidden,
            flashindexer_topk_heads=8,
        )
        q_sel, w_sel = flashindexer_select_heads_ref(
            q_fp8, w_fold, gate_w, bias, hidden, topk_heads=8
        )
        _, phys_ref, len_ref = ernie_d_paged_fp8_indexer(
            q_sel,
            w_sel,
            pos_q,
            doc_q,
            seq_end,
            rem_lens,
            idx_pool_fp8,
            idx_pool_f32,
            bt,
            TPB * 132,
            132,
            TPB,
            TPB,
            d_pool_bf16,
            bt,
            TPB * 576,
            num_blocks,
            TPB,
            TPB,
            is_prefill=True,
            window_size=128,
            topk=16,
            total_d_kv=seq_len,
            max_seqlen_k=seq_len,
            cu_kv_i32=cu_kv,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
            max_ctx_len=seq_len,
            zero_offsets_i32=zero_off,
        )
        self.assertTrue(torch.equal(len_fi, len_ref))
        self.assertTrue(torch.equal(phys_fi, phys_ref))


class Ernie55PreviewTargetAndDSparkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for target aux & DSpARK test")
        cls.device = torch.device("cuda")

    def tearDown(self) -> None:
        Ernie55Model._reset_mtp_hidden_for_test()

    def _build_global_weights(
        self, args: Ernie55Args, *, seed: int, dspark_target_layers: int = 2
    ) -> dict:
        g = torch.Generator(device="cpu").manual_seed(seed)
        n, c = args.hc_mult, args.dim
        ranges = torch.tensor(
            [14.875, 15.8125, 8.75, 0.3046875], dtype=torch.bfloat16, device=self.device
        )
        ts = torch.tensor(
            [-0.095703125, 0.470703125, -0.15625, -0.01531982421875],
            dtype=torch.bfloat16,
            device=self.device,
        )
        gw = {
            W.embedding: (torch.randn(args.vocab_size, c, generator=g) * 0.2).to(
                dtype=torch.bfloat16, device=self.device
            ),
            W.lm_head: (torch.randn(args.vocab_size, c, generator=g) * 0.25).to(
                dtype=torch.bfloat16, device=self.device
            ),
            W.final_ln_gamma: torch.ones(c, dtype=torch.bfloat16, device=self.device),
            W.ernie_hc_head_fn: (torch.randn(n * c, n, generator=g) * 0.02).to(
                self.device
            ),
            W.ernie_hc_head_base: torch.zeros(
                n, dtype=torch.float32, device=self.device
            ),
            W.ernie_hc_head_scale: torch.tensor(
                [0.5], dtype=torch.float32, device=self.device
            ),
            W.ernie_multimax_ranges: ranges,
            W.ernie_multimax_ts: ts,
        }
        fc_w, fc_s = _mk_fp8(c, dspark_target_layers * c, seed + 50, self.device)
        gw.update(
            {
                W.dspark_hidden_norm_gamma: torch.ones(
                    c, dtype=torch.bfloat16, device=self.device
                ),
                W.ernie_dspark_fc_w: fc_w,
                W.ernie_dspark_fc_s: fc_s,
                W.dspark_markov_w1: torch.zeros(
                    (args.vocab_size, 64), dtype=torch.bfloat16, device=self.device
                ),
                W.dspark_markov_w2: torch.zeros(
                    (args.vocab_size, 64), dtype=torch.bfloat16, device=self.device
                ),
                W.ernie_dspark_confidence_w: torch.zeros(
                    (1, c + 256), dtype=torch.bfloat16, device=self.device
                ),
                W.dspark_multimax_ranges: ranges.float(),
                W.dspark_multimax_ts: ts.float(),
            }
        )
        return gw

    def test_target_aux_hidden_capture_and_cuda_graph_isolation(self) -> None:
        t_args = _full_args(
            n_layers=3,
            compress_ratios=[128, -2, 128],
            has_compressor=True,
            has_flashindexer=True,
            use_plain_rope=False,
        )
        gw = self._build_global_weights(t_args, seed=6100, dspark_target_layers=2)
        t_mw = SimpleNamespace(
            global_weights=gw,
            weights=[
                _build_layer_weights(
                    t_args, is_h=True, is_dense=True, seed=6110, device=self.device
                ),
                _build_layer_weights(
                    t_args, is_h=False, is_dense=False, seed=6210, device=self.device
                ),
                _build_layer_weights(
                    t_args, is_h=True, is_dense=False, seed=6310, device=self.device
                ),
            ],
        )
        t_cfg = _model_config_from_args(
            t_args, capture_aux_hidden_layer_ids=[1, 2], dspark_gamma=4
        )
        target = Ernie55Model(t_cfg, None, t_mw, None, max_generate_batch_size=4)
        cache = FakeKVCache(
            [H_TAGS, D_TAGS, H_TAGS],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=t_args,
            stride_pad=0,
            gen_num_per_cycle=4,
        )
        target.initialize(SimpleNamespace(kv_cache=cache, is_speculative=True))
        self.assertTrue(target.has_mtp_hidden_buffer())

        # Prefill request 0 (L=12) and check [T, 2*dim] captured aux hidden states
        req0 = FakeRequest(cache)
        req0.ensure(12)
        ids_p0 = torch.randint(
            0, t_args.vocab_size, (12,), dtype=torch.int64, device=self.device
        )
        with torch.inference_mode():
            out_pre = target.forward(
                _build_inputs(
                    [req0], ids_p0, [12], [0], is_prefill=True, device=self.device
                )
            )
            aux_pre = target.get_mtp_target_hidden_states(12)
            self.assertIsNotNone(aux_pre)
            assert aux_pre is not None
            self.assertEqual(tuple(aux_pre.shape), (12, 2 * t_args.dim))
            self.assertTrue(bool(torch.isfinite(aux_pre).all().item()))
            aux_pre_snapshot = aux_pre.clone()

            # Capture decode CUDA Graph at B=2 using prepare_fmha_impl
            req1 = FakeRequest(cache)
            req1.ensure(8)
            ids_p1 = torch.randint(
                0, t_args.vocab_size, (8,), dtype=torch.int64, device=self.device
            )
            target.forward(
                _build_inputs(
                    [req1], ids_p1, [8], [0], is_prefill=True, device=self.device
                )
            )

            req0.ensure(13)
            req1.ensure(9)
            dec_ids = torch.tensor([11, 22], dtype=torch.int32, device=self.device)
            dec_inputs = _build_inputs(
                [req0, req1],
                dec_ids,
                [1, 1],
                [12, 8],
                is_prefill=False,
                use_device_proxy=True,
                device=self.device,
            )
            fmha = target.prepare_fmha_impl(dec_inputs, is_cuda_graph=True)
            self.assertTrue(fmha.cuda_graph_uses_device_metadata)
            self.assertTrue(fmha.skip_host_block_table_mirror_d2h)
            # Warmup then capture decode graph
            out_w = target.forward(dec_inputs, fmha_impl=fmha)
            aux_w = target.get_mtp_target_hidden_states(2).clone()
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_out = target.forward(dec_inputs, fmha_impl=fmha)

            # Mutate _aux_eager_buffer via an interleaved eager prefill (should NOT corrupt _aux_cg_buffer!)
            req_other = FakeRequest(cache)
            req_other.ensure(6)
            target.forward(
                _build_inputs(
                    [req_other],
                    torch.randint(
                        0,
                        t_args.vocab_size,
                        (6,),
                        dtype=torch.int64,
                        device=self.device,
                    ),
                    [6],
                    [0],
                    is_prefill=True,
                    device=self.device,
                )
            )
            self.assertFalse(target._last_aux_from_cg)

            # Mutate decode input tokens + sequence lengths and refresh captured fmha metadata
            req0.ensure(14)
            req1.ensure(10)
            dec_ids.copy_(torch.tensor([33, 44], dtype=torch.int32, device=self.device))
            dec_inputs_next = _build_inputs(
                [req0, req1],
                dec_ids,
                [1, 1],
                [13, 9],
                is_prefill=False,
                use_device_proxy=True,
                device=self.device,
            )
            for tag, wrap in dec_inputs.attention_inputs.items():
                next_base = dec_inputs_next.attention_inputs[tag]._base
                wrap._base.sequence_lengths_plus_1_device.copy_(
                    next_base.sequence_lengths_plus_1_device
                )
                cols_n = int(next_base.kv_cache_kernel_block_id_device.shape[1])
                wrap._base.kv_cache_kernel_block_id_device[:, :cols_n].copy_(
                    next_base.kv_cache_kernel_block_id_device
                )
            fmha.prepare_cuda_graph(dec_inputs_next.attention_inputs)
            graph.replay()
            torch.cuda.synchronize(self.device)
            self.assertTrue(target._last_aux_from_cg)
            aux_cg = target.get_mtp_target_hidden_states(2)
            self.assertEqual(tuple(aux_cg.shape), (2, 2 * t_args.dim))
            self.assertFalse(torch.equal(aux_cg, aux_w))
            self.assertTrue(bool(torch.isfinite(cg_out.hidden_states).all().item()))
            self.assertEqual(tuple(aux_pre_snapshot.shape), (12, 2 * t_args.dim))
            eager_next = target.forward(dec_inputs_next)
            self.assertGreater(
                _cosine_sim(cg_out.hidden_states, eager_next.hidden_states), 0.9999
            )
            graph.reset()
            del graph, cg_out, out_w, out_pre, eager_next

    def test_dspark_compressorless_commit_pd_hook_propose_cuda_graph_and_post_layers(
        self,
    ) -> None:
        d_args = _full_args(
            n_layers=2,
            compress_ratios=[128, 128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
            is_mtp=True,
        )
        gw = self._build_global_weights(d_args, seed=7100, dspark_target_layers=2)
        d_mw = SimpleNamespace(
            global_weights=gw,
            weights=[
                _build_layer_weights(
                    d_args, is_h=True, is_dense=False, seed=7110, device=self.device
                ),
                _build_layer_weights(
                    d_args, is_h=True, is_dense=False, seed=7210, device=self.device
                ),
            ],
        )
        gamma = 4
        d_cfg = _model_config_from_args(
            d_args,
            capture_aux_hidden_layer_ids=[0, 1],
            dspark_target_layer_ids=[0, 1],
            dspark_gamma=gamma,
            dspark_noise_token_id=7,
            dspark_markov_rank=64,
        )
        par = ParallelismConfig()
        par.role_type = RoleType.DECODE
        dspark = Ernie55DSparkModel(d_cfg, par, d_mw, None, max_generate_batch_size=4)
        cache = FakeKVCache(
            [(SWA_KV_TAG,), (SWA_KV_TAG,)],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=d_args,
            stride_pad=0,
            gen_num_per_cycle=gamma,
        )
        dspark.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))

        # 1. Verify forward_post_layers skips MultiMax (FP32 GEMM without multimax)
        test_h = (torch.randn(5, d_args.dim, device=self.device) * 0.3).to(
            torch.bfloat16
        )
        with torch.inference_mode():
            dspark_logits = dspark.forward_post_layers(test_h)
            raw_logits = torch.mm(test_h.float(), gw[W.lm_head].float().t())
            multimax_logits = multimax(
                raw_logits, gw[W.ernie_multimax_ranges], gw[W.ernie_multimax_ts]
            )
            self.assertLess((dspark_logits - raw_logits).abs().max().item(), 1e-3)
            self.assertGreater(
                (dspark_logits - multimax_logits).abs().max().item(), 1e-2
            )

        # 2. Commit context rows (with PD cache store hook verified!)
        req = FakeRequest(cache)
        ctx_len = 12
        req.ensure(ctx_len + gamma + 4)
        ctx_features = (
            torch.randn(ctx_len, 2 * d_args.dim, device=self.device) * 0.2
        ).to(torch.bfloat16)
        ctx_ids = torch.randint(
            0, d_args.vocab_size, (ctx_len,), dtype=torch.int32, device=self.device
        )
        commit_inputs = _build_inputs(
            [req],
            ctx_ids,
            [ctx_len],
            [0],
            is_prefill=True,
            use_device_proxy=True,
            input_hiddens=ctx_features,
            device=self.device,
        )
        # Attach a synthetic cache_store_inputs probe onto the primary SWA attention inputs
        store_writes: List[int] = []
        import rtp_llm.models_py.model_desc.ernie55.dspark_model as _ds_mod

        orig_writer = _ds_mod.create_tagged_cache_store_writer

        def _fake_writer(kv_cache_arg, attention_inputs_arg):
            def _write_fn(layer_id):
                store_writes.append(int(layer_id))

            return _write_fn

        _ds_mod.create_tagged_cache_store_writer = _fake_writer
        try:
            commit_inputs.attention_inputs[SWA_KV_TAG].cache_store_inputs = object()
            with torch.inference_mode():
                out_commit = dspark.forward_commit(commit_inputs)
            self.assertEqual(store_writes, [0, 1])
            self.assertEqual(
                tuple(out_commit.hidden_states.shape), (ctx_len, d_args.dim)
            )
        finally:
            _ds_mod.create_tagged_cache_store_writer = orig_writer

        # Verify SWA KV pool now contains finite entries at committed slots 0..ctx_len-1
        k_block0 = cache.pools[(0, SWA_KV_TAG)][req.tables[SWA_KV_TAG][0]].view(
            torch.bfloat16
        )
        committed_slice = k_block0[: ctx_len * d_args.h_head_dim]
        self.assertTrue(bool(torch.isfinite(committed_slice).all().item()))

        # 3. Eager vs CUDA-Graph forward_propose parity
        anchors = torch.tensor(
            [13] + [0] * (gamma - 1), dtype=torch.int32, device=self.device
        )
        propose_inputs = _build_inputs(
            [req],
            anchors,
            [gamma],
            [ctx_len],
            is_prefill=True,
            use_device_proxy=True,
            device=self.device,
        )
        with torch.inference_mode():
            out_eager = dspark.forward_propose(propose_inputs).hidden_states.clone()
            self.assertEqual(tuple(out_eager.shape), (gamma, d_args.dim))
            self.assertTrue(bool(torch.isfinite(out_eager).all().item()))

            fmha = dspark.prepare_fmha_impl(propose_inputs, is_cuda_graph=True)
            self.assertTrue(fmha.cuda_graph_uses_device_metadata)
            self.assertTrue(fmha.skip_host_block_table_mirror_d2h)
            dspark.forward_propose(propose_inputs, fmha_impl=fmha)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_propose = dspark.forward_propose(propose_inputs, fmha_impl=fmha)
            graph.replay()
            torch.cuda.synchronize(self.device)
            self.assertGreater(_cosine_sim(cg_propose.hidden_states, out_eager), 0.9999)

            # Commit 2 extra tokens, advance prefix_lengths, refresh captured fmha metadata & replay
            extra_features = (
                torch.randn(2, 2 * d_args.dim, device=self.device) * 0.2
            ).to(torch.bfloat16)
            extra_ids = torch.tensor([55, 66], dtype=torch.int32, device=self.device)
            extra_commit = _build_inputs(
                [req],
                extra_ids,
                [2],
                [ctx_len],
                is_prefill=True,
                use_device_proxy=True,
                input_hiddens=extra_features,
                device=self.device,
            )
            dspark.forward_commit(extra_commit)
            anchors[0] = 99
            propose_inputs.input_ids[:gamma].copy_(anchors)
            propose_inputs.attention_inputs[SWA_KV_TAG]._pl_dev.fill_(ctx_len + 2)
            fmha.prepare_cuda_graph(propose_inputs.attention_inputs)
            graph.replay()
            torch.cuda.synchronize(self.device)
            propose_inputs_99 = _build_inputs(
                [req],
                anchors,
                [gamma],
                [ctx_len + 2],
                is_prefill=True,
                use_device_proxy=True,
                device=self.device,
            )
            out_eager_99 = dspark.forward_propose(propose_inputs_99).hidden_states
            self.assertGreater(
                _cosine_sim(cg_propose.hidden_states, out_eager_99), 0.9999
            )
            self.assertFalse(torch.equal(cg_propose.hidden_states, out_eager))
            graph.reset()
            del graph, cg_propose

        # 4. PREFILL commit-only role rejects forward_propose cleanly
        par_pre = ParallelismConfig()
        par_pre.role_type = RoleType.PREFILL
        dspark_pre = Ernie55DSparkModel(
            d_cfg, par_pre, d_mw, None, max_generate_batch_size=4
        )
        dspark_pre.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))
        with self.assertRaisesRegex(RuntimeError, "PREFILL"):
            dspark_pre.forward_propose(propose_inputs)

    def test_dspark_commit_long_prefill_ring_filter_b1_and_commit_cg_h6(self) -> None:
        from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis

        d_args = _full_args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
            is_mtp=True,
        )
        gamma = 7
        window = int(d_args.window_size)
        L = 300  # > swa_eb=136 so positions [0..171] alias slots [172..299] mod 136

        # 1) Direct kernel test: ernie_h_dspark_commit_kv & scatter_kv preserve exact tail [L-window, L)
        cache = FakeKVCache(
            [(SWA_KV_TAG,)],
            kv_itemsize=2,
            num_blocks=16,
            device=self.device,
            args=d_args,
            stride_pad=0,
            gen_num_per_cycle=gamma,
        )
        swa_eb = int(cache.eb[SWA_KV_TAG])
        self.assertEqual(swa_eb, window + gamma + 1)
        req = FakeRequest(cache)
        req.ensure(L + gamma + 4)
        bt_row = torch.tensor(
            [req.tables[SWA_KV_TAG]], dtype=torch.int32, device=self.device
        )
        swa_pool = cache.pools[(0, SWA_KV_TAG)].view(torch.bfloat16)
        swa_pool.zero_()
        swa_stride_bf16 = int(swa_pool.stride(0))

        g = torch.Generator(device="cpu").manual_seed(4242)
        kv_raw = (torch.randn(L, 512, generator=g) * 0.25).to(
            device=self.device, dtype=torch.bfloat16
        )
        kv_norm_w = torch.full((512,), 0.75, dtype=torch.bfloat16, device=self.device)
        freqs = precompute_freqs_cis(
            64,
            L + 32,
            d_args.original_seq_len,
            d_args.compress_rope_theta,
            1.0,
            d_args.beta_fast,
            d_args.beta_slow,
            device=self.device,
        )
        freqs_ri = (
            torch.stack([freqs.real, freqs.imag], dim=-1).to(torch.float32).contiguous()
        )
        pos_i32 = torch.arange(L, dtype=torch.int32, device=self.device)
        req_i32 = torch.zeros(L, dtype=torch.int32, device=self.device)
        ends_i32 = torch.tensor([L], dtype=torch.int32, device=self.device)

        kv_rot_ref = ernie_h_dspark_commit_kv(
            kv_raw,
            kv_norm_w,
            freqs_ri,
            pos_i32,
            req_i32,
            d_args.norm_eps,
            emit_kv_rot=True,
        )
        assert kv_rot_ref is not None
        ernie_h_dspark_commit_kv(
            kv_raw,
            kv_norm_w,
            freqs_ri,
            pos_i32,
            req_i32,
            d_args.norm_eps,
            swa_2d=swa_pool,
            swa_bt=bt_row,
            swa_stride_bf16=swa_stride_bf16,
            swa_tpb=TPB,
            swa_eb=swa_eb,
            committed_ends=ends_i32,
            swa_window=window,
            emit_kv_rot=False,
        )
        # Every tail position p in [L - window, L) must match kv_rot_ref[p] without race
        for p in range(L - window, L):
            blk = req.tables[SWA_KV_TAG][p // TPB]
            ent = p % swa_eb
            got_row = swa_pool[blk, ent * 512 : (ent + 1) * 512]
            self.assertTrue(
                torch.equal(got_row, kv_rot_ref[p]),
                f"commit_kv ring collision at p={p} (ent={ent})",
            )

        swa_pool.zero_()
        ernie_h_dspark_scatter_kv(
            kv_rot_ref,
            pos_i32,
            req_i32,
            swa_pool,
            bt_row,
            swa_stride_bf16,
            TPB,
            swa_eb,
            committed_ends=ends_i32,
            swa_window=window,
        )
        for p in range(L - window, L):
            blk = req.tables[SWA_KV_TAG][p // TPB]
            ent = p % swa_eb
            got_row = swa_pool[blk, ent * 512 : (ent + 1) * 512]
            self.assertTrue(
                torch.equal(got_row, kv_rot_ref[p]),
                f"scatter_kv ring collision at p={p} (ent={ent})",
            )

        # 2) Full Ernie55DSparkModel L=300 fused commit -> propose parity vs clean tail-only commit,
        # plus H-6 forward_commit(..., fmha_impl=...) CUDA graph replay with swa_bt_buf refresh.
        gw = self._build_global_weights(d_args, seed=9100, dspark_target_layers=2)
        d_mw = SimpleNamespace(
            global_weights=gw,
            weights=[
                _build_layer_weights(
                    d_args, is_h=True, is_dense=False, seed=9110, device=self.device
                ),
            ],
        )
        d_cfg = _model_config_from_args(
            d_args,
            capture_aux_hidden_layer_ids=[0],
            dspark_target_layer_ids=[0, 1],
            dspark_gamma=gamma,
            dspark_noise_token_id=7,
            dspark_markov_rank=64,
        )
        par = ParallelismConfig()
        par.role_type = RoleType.DECODE
        dspark = Ernie55DSparkModel(d_cfg, par, d_mw, None, max_generate_batch_size=4)
        cache_full = FakeKVCache(
            [(SWA_KV_TAG,)],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=d_args,
            stride_pad=0,
            gen_num_per_cycle=gamma,
        )
        dspark.initialize(SimpleNamespace(kv_cache=cache_full, is_speculative=False))

        req_full = FakeRequest(cache_full)
        req_tail = FakeRequest(cache_full)
        req_cg = FakeRequest(cache_full)
        req_full.ensure(L + gamma + 4)
        req_tail.ensure(L + gamma + 4)
        req_cg.ensure(gamma + 8)
        feat_long = (torch.randn(L, 2 * d_args.dim, device=self.device) * 0.2).to(
            torch.bfloat16
        )
        ids_long = torch.randint(
            0, d_args.vocab_size, (L,), dtype=torch.int32, device=self.device
        )
        anchors = torch.tensor(
            [17] + [0] * (gamma - 1), dtype=torch.int32, device=self.device
        )

        with torch.inference_mode():
            dspark.forward_commit(
                _build_inputs(
                    [req_full],
                    ids_long,
                    [L],
                    [0],
                    is_prefill=True,
                    use_device_proxy=True,
                    input_hiddens=feat_long,
                    device=self.device,
                )
            )
            dspark.forward_commit(
                _build_inputs(
                    [req_tail],
                    ids_long[-window:],
                    [window],
                    [L - window],
                    is_prefill=True,
                    use_device_proxy=True,
                    input_hiddens=feat_long[-window:],
                    device=self.device,
                )
            )
            out_full = dspark.forward_propose(
                _build_inputs(
                    [req_full],
                    anchors,
                    [gamma],
                    [L],
                    is_prefill=True,
                    use_device_proxy=True,
                    device=self.device,
                )
            ).hidden_states
            out_tail = dspark.forward_propose(
                _build_inputs(
                    [req_tail],
                    anchors,
                    [gamma],
                    [L],
                    is_prefill=True,
                    use_device_proxy=True,
                    device=self.device,
                )
            ).hidden_states
            self.assertGreater(_cosine_sim(out_full, out_tail), 0.99999)

            # H-6: CUDA Graph capture + replay of forward_commit(fmha_impl=...) switching target request block table
            feat_step = (
                torch.randn(gamma + 1, 2 * d_args.dim, device=self.device) * 0.2
            ).to(torch.bfloat16)
            ids_step = torch.randint(
                0,
                d_args.vocab_size,
                (gamma + 1,),
                dtype=torch.int32,
                device=self.device,
            )
            cg_commit_in = _build_inputs(
                [req_full],
                ids_step,
                [gamma + 1],
                [L],
                is_prefill=True,
                is_target_verify=True,
                use_device_proxy=True,
                input_hiddens=feat_step,
                device=self.device,
            )
            commit_fmha = dspark.prepare_fmha_impl(cg_commit_in, is_cuda_graph=True)
            commit_fmha.prepare_cuda_graph(cg_commit_in.attention_inputs)
            dspark.forward_commit(cg_commit_in, fmha_impl=commit_fmha)
            torch.cuda.synchronize(self.device)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                dspark.forward_commit(cg_commit_in, fmha_impl=commit_fmha)

            # Replay graph targeting req_cg (new block table, start_pos=0) via prepare_cuda_graph
            cg_commit_in_2 = _build_inputs(
                [req_cg],
                ids_step,
                [gamma + 1],
                [0],
                is_prefill=True,
                is_target_verify=True,
                use_device_proxy=True,
                input_hiddens=feat_step,
                device=self.device,
            )
            cg_commit_in.attention_inputs[SWA_KV_TAG]._pl_dev.zero_()
            commit_fmha.prepare_cuda_graph(cg_commit_in_2.attention_inputs)
            cg.replay()
            torch.cuda.synchronize(self.device)
            cg_blk0 = cache_full.pools[(0, SWA_KV_TAG)][
                req_cg.tables[SWA_KV_TAG][0]
            ].view(torch.bfloat16)
            self.assertGreater(
                float(cg_blk0[: (gamma + 1) * d_args.h_head_dim].abs().max().item()),
                0.0,
            )
            cg.reset()

    def test_dspark_propose_cuda_graph_refreshes_swa_bt_buf_via_prepare_callback(
        self,
    ) -> None:
        window = 128
        gamma = 3
        d_args = _full_args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
            is_mtp=True,
        )
        gw = self._build_global_weights(d_args, seed=9200, dspark_target_layers=2)
        d_mw = SimpleNamespace(
            global_weights=gw,
            weights=[
                _build_layer_weights(
                    d_args, is_h=True, is_dense=False, seed=9210, device=self.device
                )
            ],
        )
        d_cfg = _model_config_from_args(
            d_args,
            capture_aux_hidden_layer_ids=[0],
            dspark_target_layer_ids=[0, 1],
            dspark_gamma=gamma,
            dspark_noise_token_id=7,
            dspark_markov_rank=64,
        )
        par = ParallelismConfig()
        par.role_type = RoleType.DECODE
        dspark = Ernie55DSparkModel(d_cfg, par, d_mw, None, max_generate_batch_size=4)
        cache = FakeKVCache(
            [(SWA_KV_TAG,)],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=d_args,
            stride_pad=0,
            gen_num_per_cycle=gamma,
        )
        dspark.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))

        req_a = FakeRequest(cache)
        req_b = FakeRequest(cache)
        req_a.ensure(window + gamma + 4)
        req_b.ensure(window + gamma + 4)
        # Keep the two block tables disjoint so stale swa_bt_buf fails loudly.
        self.assertNotEqual(req_a.tables[SWA_KV_TAG][0], req_b.tables[SWA_KV_TAG][0])
        feat_a = (torch.randn(window, 2 * d_args.dim, device=self.device) * 0.2).to(
            torch.bfloat16
        )
        feat_b = (torch.randn(window, 2 * d_args.dim, device=self.device) * 0.2).to(
            torch.bfloat16
        )
        ids_a = torch.randint(
            0, d_args.vocab_size, (window,), dtype=torch.int32, device=self.device
        )
        ids_b = torch.randint(
            0, d_args.vocab_size, (window,), dtype=torch.int32, device=self.device
        )
        prop_ids = torch.tensor(
            [11] + [0] * (gamma - 1), dtype=torch.int32, device=self.device
        )

        with torch.inference_mode():
            dspark.forward_commit(
                _build_inputs(
                    [req_a],
                    ids_a,
                    [window],
                    [0],
                    is_prefill=True,
                    use_device_proxy=True,
                    input_hiddens=feat_a,
                    device=self.device,
                )
            )
            dspark.forward_commit(
                _build_inputs(
                    [req_b],
                    ids_b,
                    [window],
                    [0],
                    is_prefill=True,
                    use_device_proxy=True,
                    input_hiddens=feat_b,
                    device=self.device,
                )
            )
            prop_in_a = _build_inputs(
                [req_a],
                prop_ids,
                [gamma],
                [window],
                is_prefill=False,
                use_device_proxy=True,
                device=self.device,
            )
            prop_in_b = _build_inputs(
                [req_b],
                prop_ids,
                [gamma],
                [window],
                is_prefill=False,
                use_device_proxy=True,
                device=self.device,
            )
            fmha = dspark.prepare_fmha_impl(prop_in_a, is_cuda_graph=True)
            self.assertTrue(dspark.needs_prepare_cuda_graph_callback())
            fmha.prepare_cuda_graph(prop_in_a.attention_inputs)
            _ = dspark.forward_propose(prop_in_a, fmha_impl=fmha)
            torch.cuda.synchronize(self.device)
            cg = torch.cuda.CUDAGraph()
            cg_out = torch.empty(
                (gamma, d_args.dim), dtype=torch.bfloat16, device=self.device
            )
            with torch.cuda.graph(cg):
                cg_out.copy_(
                    dspark.forward_propose(prop_in_a, fmha_impl=fmha).hidden_states
                )

            fmha.prepare_cuda_graph(prop_in_b.attention_inputs)
            cg.replay()
            torch.cuda.synchronize(self.device)
            ref_b = dspark.forward_propose(prop_in_b).hidden_states
            torch.testing.assert_close(cg_out, ref_b, rtol=1e-2, atol=1e-2)
            cg.reset()


class TestErnie55OptDRuntimeFlags(unittest.TestCase):
    def test_ernie55_models_advertise_device_only_owned_flags(self) -> None:
        args = _full_args()
        cfg = _model_config_from_args(args)
        par = ParallelismConfig()
        par.role_type = RoleType.DECODE
        target = Ernie55Model(cfg, par, None, None, max_generate_batch_size=4)
        self.assertFalse(target.needs_context_total_kv_length())
        self.assertTrue(target.eager_outputs_owned())
        self.assertFalse(target.needs_host_attention_mirrors())

        d_args = _full_args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
            is_mtp=True,
        )
        d_cfg = _model_config_from_args(
            d_args,
            capture_aux_hidden_layer_ids=[0],
            dspark_target_layer_ids=[0, 1],
            dspark_gamma=3,
            dspark_noise_token_id=7,
            dspark_markov_rank=64,
        )
        dspark = Ernie55DSparkModel(d_cfg, par, None, None, max_generate_batch_size=4)
        self.assertFalse(dspark.needs_context_total_kv_length())
        self.assertTrue(dspark.eager_outputs_owned())
        self.assertFalse(dspark.needs_host_attention_mirrors())
        self.assertFalse(target.needs_prepare_cuda_graph_callback())
        self.assertTrue(dspark.needs_prepare_cuda_graph_callback())
        self.assertTrue(target.supports_native_bf16_lm_head())
        self.assertTrue(dspark.supports_native_bf16_lm_head())
        self.assertTrue(target.supports_device_only_attention_metadata)
        self.assertTrue(
            Ernie55MtpModel.__new__(
                Ernie55MtpModel
            ).supports_device_only_attention_metadata
        )
        self.assertTrue(dspark.supports_device_only_attention_metadata)
        self.assertTrue(Ernie55DecodeFmhaImpl.cuda_graph_uses_device_metadata)
        self.assertTrue(Ernie55DecodeFmhaImpl.skip_host_block_table_mirror_d2h)

    def test_triton_dspark_kernels_match_reference(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Triton DSpARK kernel parity tests")
        from rtp_llm.models_py.model_desc.ernie55.dspark_model import (
            _triton_dspark_commit_meta,
            _triton_dspark_propose_prepare,
            _triton_dspark_rmsnorm,
            _triton_padded_copy_2d,
        )
        from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm
        from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows

        device = torch.device("cuda")
        torch.manual_seed(42)

        # 1. _triton_dspark_rmsnorm parity across empty, non-power-of-2, and 4096 dims.
        for rows, dim in ((0, 4096), (17, 4096), (5, 384)):
            x = torch.randn((rows, dim), device=device, dtype=torch.bfloat16)
            w = torch.randn((dim,), device=device, dtype=torch.bfloat16)
            ref = ErnieRMSNorm(w, 1e-6)(x)
            out = _triton_dspark_rmsnorm(x, w, 1e-6)
            self.assertEqual(out.dtype, w.dtype)
            self.assertEqual(tuple(out.shape), (rows, dim))
            if rows > 0:
                torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)

        # 2. _triton_dspark_commit_meta parity across zero-length entries & padding tails.
        cases = (
            (
                torch.tensor([10], device=device, dtype=torch.int32),
                torch.tensor([5], device=device, dtype=torch.int32),
                5,
            ),
            (
                torch.tensor([10, 20, 30], device=device, dtype=torch.int32),
                torch.tensor([2, 0, 3], device=device, dtype=torch.int32),
                7,
            ),
            (
                torch.arange(1, 65, device=device, dtype=torch.int32) * 3,
                torch.tensor([1, 0, 2, 3] * 16, device=device, dtype=torch.int32),
                110,
            ),
        )
        for prefix, lengths, row_count in cases:
            req, pos, ends = _triton_dspark_commit_meta(prefix, lengths, row_count)
            l64 = lengths.to(torch.long)
            starts = l64.cumsum(0) - l64
            ends_ref = prefix.to(torch.long) + l64
            req_ref, pos_ref = map_context_rows(starts, l64, ends_ref, row_count)
            self.assertTrue(torch.equal(req, req_ref))
            self.assertTrue(torch.equal(pos, pos_ref))
            self.assertTrue(torch.equal(ends, ends_ref.to(torch.int32)))

        # 3. _triton_dspark_propose_prepare parity for empty, int32, and int64 metadata.
        width = 4
        noise_id = 777
        for bs, id_dtype, pref_dtype in (
            (0, torch.int32, torch.int32),
            (1, torch.int32, torch.int32),
            (8, torch.int64, torch.int64),
        ):
            raw_ids = torch.randint(0, 500, (bs, width), device=device, dtype=id_dtype)
            pref = torch.arange(1, bs + 1, device=device, dtype=pref_dtype) * 5
            qids, qpos, pref_i32 = _triton_dspark_propose_prepare(
                raw_ids, pref, noise_id, bs, width
            )
            self.assertEqual(qids.dtype, torch.int32)
            self.assertEqual(qpos.dtype, torch.int32)
            self.assertEqual(pref_i32.dtype, torch.int32)
            if bs > 0:
                expected_qids = torch.full(
                    (bs, width), noise_id, device=device, dtype=torch.int32
                )
                expected_qids[:, 0] = raw_ids[:, 0].to(torch.int32)
                expected_qpos = pref.to(torch.int32).view(bs, 1) + torch.arange(
                    width, device=device, dtype=torch.int32
                ).view(1, width)
                self.assertTrue(torch.equal(qids.view(bs, width), expected_qids))
                self.assertTrue(torch.equal(qpos.view(bs, width), expected_qpos))
                self.assertTrue(torch.equal(pref_i32, pref.to(torch.int32)))

        # 4. _triton_padded_copy_2d parity for copy+zero-pad and reset-to-zero.
        buf = torch.full((9, 300), -7, device=device, dtype=torch.int32)
        src = torch.randint(1, 999, (5, 199), device=device, dtype=torch.int32)
        _triton_padded_copy_2d(buf, src, 5, 199)
        expected = torch.zeros((9, 300), device=device, dtype=torch.int32)
        expected[:5, :199] = src
        self.assertTrue(torch.equal(buf, expected))
        _triton_padded_copy_2d(buf)
        self.assertTrue(torch.equal(buf, torch.zeros_like(buf)))

    def test_eager_decode_fallback_keeps_fixed_dp_ep_pad_after_cg_capture(self) -> None:
        from rtp_llm.models_py.modules.ernie55.transformer import (
            Ernie55MtpTransformer,
            Ernie55Transformer,
        )

        for cls in (Ernie55Transformer, Ernie55MtpTransformer):
            stub = SimpleNamespace(_cg_decode_fixed_pad_by_qlen={})
            stub.record_cg_decode_fixed_pad = (
                lambda q_len, fixed_pad, _s=stub, _c=cls: _c.record_cg_decode_fixed_pad(
                    _s, q_len, fixed_pad
                )
            )
            stub.resolve_eager_decode_fixed_pad = lambda q_len, local_tokens, _s=stub, _c=cls: _c.resolve_eager_decode_fixed_pad(
                _s, q_len, local_tokens
            )

            # (a) Before any CG capture, eager decode resolves to None (dynamic mode).
            self.assertIsNone(
                stub.resolve_eager_decode_fixed_pad(q_len=8, local_tokens=40)
            )

            # (b) After CG capture records fixed_pad=510 for q_len=8, eager fallback retains it.
            stub.record_cg_decode_fixed_pad(q_len=8, fixed_pad=510)
            self.assertEqual(
                stub.resolve_eager_decode_fixed_pad(q_len=8, local_tokens=40),
                510,
            )

            # (c) Exceeding the recorded CG capacity falls back safely to None (untracked).
            self.assertIsNone(
                stub.resolve_eager_decode_fixed_pad(q_len=8, local_tokens=511)
            )
            self.assertIsNone(
                stub.resolve_eager_decode_fixed_pad(q_len=1, local_tokens=1)
            )

    def test_rebalance_branch_agreement_and_non_pow2_triton(self) -> None:
        from unittest import mock

        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.rebalance import (
            MegaMoePrefillRebalancer,
        )

        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")

        device = torch.device("cuda:0")
        latent_dim = 1536
        topk = 6
        cap = 384
        counts = [1100, 145, 146, 146]  # total=1537 -> targets=[385, 384, 384, 384]

        for rank in (0, 1):
            reb = MegaMoePrefillRebalancer(
                ep_rank=rank,
                ep_size=4,
                group=SimpleNamespace(),
                device=device,
                latent_dim=latent_dim,
                topk=topk,
                num_experts=64,
            )
            sym_buf = SimpleNamespace(
                num_max_tokens_per_rank=cap,
                x=torch.zeros((cap, latent_dim), device=device, dtype=torch.float8_e4m3fn),
                x_sf=torch.zeros((cap, reb.scale_k), device=device, dtype=torch.int32),
                topk_weights=torch.zeros((cap, topk), device=device, dtype=torch.float32),
                topk_idx=torch.zeros((cap, topk), device=device, dtype=torch.int64),
            )
            seen_t: List[int] = []

            def _fake_mega(t: int) -> torch.Tensor:
                seen_t.append(int(t))
                return torch.zeros((t, latent_dim), device=device, dtype=torch.bfloat16)

            local_n = counts[rank]
            z = torch.randn((local_n, latent_dim), device=device, dtype=torch.bfloat16)
            w = torch.rand((local_n, topk), device=device, dtype=torch.float32)
            idx = torch.zeros((local_n, topk), device=device, dtype=torch.int64)
            with mock.patch("torch.distributed.all_to_all_single"):
                out = reb.redistribute_forward(
                    z, w, idx, sym_buf=sym_buf, call_mega=_fake_mega, counts=counts
                )
            self.assertEqual(tuple(out.shape), (local_n, latent_dim))
            expected_t = [384, 1] if rank == 0 else [384, 0]
            self.assertEqual(seen_t, expected_t)

        # Non-power-of-2 unpack + copy slice kernel verification on latent_dim=1536 (scale_k=12)
        reb0 = MegaMoePrefillRebalancer(
            ep_rank=0,
            ep_size=2,
            group=SimpleNamespace(),
            device=device,
            latent_dim=latent_dim,
            topk=topk,
            num_experts=64,
        )
        rows = 5
        z_ref = torch.randn((rows, latent_dim), device=device, dtype=torch.bfloat16)
        w_ref = torch.rand((rows, topk), device=device, dtype=torch.float32)
        idx_ref = torch.arange(rows * topk, device=device, dtype=torch.int64).reshape(
            rows, topk
        )
        packed = torch.empty((rows, reb0.row_bytes), device=device, dtype=torch.uint8)
        reb0._pack_suffix(z_ref, w_ref, idx_ref, packed, rows)

        unpacked_x = torch.empty((rows, latent_dim), device=device, dtype=torch.float8_e4m3fn)
        unpacked_sf = torch.empty((rows, reb0.scale_k), device=device, dtype=torch.int32)
        unpacked_w = torch.empty((rows, topk), device=device, dtype=torch.float32)
        unpacked_idx = torch.empty((rows, topk), device=device, dtype=torch.int64)
        reb0._unpack_recv(
            packed, unpacked_x.view(torch.uint8), unpacked_sf, unpacked_w, unpacked_idx, rows
        )

        copied_x = torch.empty_like(unpacked_x)
        copied_sf = torch.empty_like(unpacked_sf)
        copied_w = torch.empty_like(unpacked_w)
        copied_idx = torch.empty_like(unpacked_idx)
        reb0._copy_packed_slice(
            unpacked_x.view(torch.uint8),
            unpacked_sf,
            unpacked_w,
            unpacked_idx,
            copied_x.view(torch.uint8),
            copied_sf,
            copied_w,
            copied_idx,
            rows,
        )
        torch.testing.assert_close(copied_w, w_ref)
        self.assertTrue(torch.equal(copied_idx, idx_ref))
        self.assertTrue(torch.equal(copied_sf, unpacked_sf))
        self.assertTrue(torch.equal(copied_x.view(torch.uint8), unpacked_x.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
