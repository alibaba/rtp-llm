import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, build_model_config, resolve_ssm_state_dtype
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.loader import get_model_loader
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.base_model import _resolve_model_parallelism_config
from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Dense, Qwen35Moe, Qwen3Next
from rtp_llm.models.qwen3_next.qwen3_next_mtp import Qwen35DenseMTP, Qwen35DenseMTPWeight, Qwen35MoeMTP
from rtp_llm.ops import (
    DataType,
    HWKernelConfig,
    HybridAttentionType,
    KVCacheSpecType,
    ParallelismConfig,
    ProfilingDebugLoggingConfig,
    SpeculativeType,
)
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W


class Qwen35DenseMTPTest(unittest.TestCase):
    @staticmethod
    def _config():
        return {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "vocab_size": 248320,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "intermediate_size": 17408,
                "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_value_head_dim": 128,
                "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25},
            },
        }

    def test_ssm_state_dtype_and_history_reclaim(self):
        for model, expected in ((Qwen3Next, False), (Qwen35Moe, True), (Qwen35Dense, True)):
            cfg = ModelConfig()
            model._parse_linear_attention_config(self._config()["text_config"], cfg)
            self.assertEqual(cfg.linear_attention_config.supports_history_state_reclaim, expected)
        self.assertEqual(resolve_ssm_state_dtype("auto", DataType.TYPE_FP32, False), DataType.TYPE_FP32)
        self.assertEqual(resolve_ssm_state_dtype("auto", DataType.TYPE_FP32, True), DataType.TYPE_BF16)
        self.assertEqual(resolve_ssm_state_dtype("fp32", DataType.TYPE_BF16, True), DataType.TYPE_FP32)

    def test_propose_config_pp_partition_and_auto_fp8_per_block_draft(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(json.dumps(self._config()))
            for pp_size in (1, 2):
                counts = [32, 32] if pp_size > 1 else []
                ec = SimpleNamespace(sp_config=SimpleNamespace(type=SpeculativeType.MTP, checkpoint_path=tmpdir, model_type="qwen35_dense_mtp", quantization=None), parallelism_config=SimpleNamespace(pp_size=pp_size, pp_stage_layer_counts=list(counts), tp_size=1), kv_cache_config=KVCacheConfig(), profiling_debug_logging_config=None)
                tc = SimpleNamespace(max_seq_len=4096, lm_head_replicated=False, embedding_replicated=False, shared_expert_replicated=False, quant_algo=None, quantization="", quant_config=None)
                with patch("rtp_llm.model_factory.build_model_config"):
                    cfg = ModelFactory.create_propose_model_config(ec, tc, ModelArgs())
                self.assertTrue(cfg.is_mtp and cfg.hybrid_attention_config.enable_hybrid_attention)
                self.assertEqual((cfg.num_layers, list(cfg.hybrid_attention_config.hybrid_attention_types), cfg.kv_cache_spec_descs[0][0].tag, cfg.kv_cache_spec_descs[0][0].cache_type), (1, [HybridAttentionType.NONE], "full", KVCacheSpecType.MHA))
                self.assertEqual(ec.parallelism_config.pp_stage_layer_counts, counts)

            def _make(tp_size=1):
                return (
                    SimpleNamespace(sp_config=SimpleNamespace(type=SpeculativeType.MTP, model_type="qwen35_dense_mtp", checkpoint_path=tmpdir, quantization=None, gen_num_per_cycle=4), kv_cache_config=KVCacheConfig(), profiling_debug_logging_config=SimpleNamespace(), parallelism_config=SimpleNamespace(tp_size=tp_size, pp_size=1, pp_stage_layer_counts=[64], dp_size=1, world_size=tp_size)),
                    SimpleNamespace(max_seq_len=4096, quantization="FP8_PER_BLOCK", quant_config=None, quant_algo=None, data_type=DataType.TYPE_BF16, lm_head_replicated=False, embedding_replicated=False, shared_expert_replicated=False),
                )

            with patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)), "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper": SimpleNamespace(is_deep_gemm_e8m0_used=lambda: True)}), patch("rtp_llm.model_factory.is_hip", return_value=False), patch("rtp_llm.model_factory.build_model_config"), patch.object(ModelFactory, "_setup_dspark_configs"):
                args = ModelArgs()
                args.act_type = "bf16"
                ec, tc = _make(1)
                self.assertEqual(ModelFactory.create_propose_model_config(ec, tc, args).quantization, "FP8_PER_BLOCK")
                ec.sp_config.quantization = "bf16"
                self.assertEqual(ModelFactory.create_propose_model_config(ec, tc, args).quantization, "")
                ec16, tc16 = _make(16)
                self.assertIsNone(ModelFactory.create_propose_model_config(ec16, tc16, args).quantization)

    def _small_dense_mtp_config(self, vocab_size=96, draft_vocab_size=32):
        return {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "language_model_only": True,
            "torch_dtype": "bfloat16",
            "text_config": {
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "num_hidden_layers": 1,
                "hidden_size": 512, "vocab_size": vocab_size, "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
                "intermediate_size": 256, "full_attention_interval": 1, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 64,
                "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_value_head_dim": 64,
                "draft_vocab_size": draft_vocab_size,
                "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25},
            },
        }

    def _populate_common_mtp_tensors(self, tensors, hidden_size=512, vocab_size=96, inter_size=256):
        torch.manual_seed(123)
        tensors.update({
            "model.language_model.embed_tokens.weight": torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_embedding.weight": torch.randn(hidden_size, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_hidden.weight": torch.randn(hidden_size, dtype=torch.bfloat16),
            "mtp.fc.weight": torch.randn(hidden_size, hidden_size * 2, dtype=torch.bfloat16),
            "mtp.norm.weight": torch.randn(hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.input_layernorm.weight": torch.randn(hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.post_attention_layernorm.weight": torch.randn(hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.q_proj.weight": torch.randn(8 * 64 * 2, hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.k_proj.weight": torch.randn(2 * 64, hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.v_proj.weight": torch.randn(2 * 64, hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.o_proj.weight": torch.randn(hidden_size, 8 * 64, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.q_norm.weight": torch.randn(64, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.k_norm.weight": torch.randn(64, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.gate_proj.weight": torch.randn(inter_size, hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.up_proj.weight": torch.randn(inter_size, hidden_size, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.down_proj.weight": torch.randn(hidden_size, inter_size, dtype=torch.bfloat16),
        })

    def _load_dense_mtp_weights(self, ckpt_dir: str):
        cfg = Qwen35DenseMTP._create_config(ckpt_dir)
        cfg.is_mtp, cfg.max_seq_len = True, 256
        args = ModelArgs()
        args.ckpt_path, args.tokenizer_path, args.model_type, args.act_type = ckpt_dir, ckpt_dir, "qwen35_dense_mtp", "bf16"
        build_model_config(model_config=cfg, model_args=args, kv_cache_config=KVCacheConfig(), profiling_debug_logging_config=ProfilingDebugLoggingConfig())
        wi = Qwen35DenseMTPWeight(model_config=cfg, parallelism_config=ParallelismConfig(), hw_kernel_config=HWKernelConfig(), kv_cache_config=KVCacheConfig())
        return cfg, get_model_loader(model_config=cfg, weights_info=wi, misc_weights_info=None, database=CkptDatabase(ckpt_dir), force_cpu_load_weights=True).load_weights(device="cpu")

    def test_dense_mtp_d2t_offset_and_fp8_per_block_lm_head(self):
        full_vocab, draft_vocab, hidden_size, block = 256, 32, 512, 128
        d2t_abs = torch.arange(0, full_vocab, full_vocab // draft_vocab, dtype=torch.int64)
        d2t_offset = (d2t_abs - torch.arange(draft_vocab, dtype=torch.int64)).to(torch.int32)
        torch.manual_seed(77)
        q_full = (torch.randn(full_vocab, hidden_size) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        s_full = torch.rand(full_vocab // block, hidden_size // block, dtype=torch.float32) * 0.2 + 0.05
        exp_full = (q_full.float() * s_full.repeat_interleave(block, 0).repeat_interleave(block, 1)).to(torch.bfloat16)

        t_full = {"lm_head.weight": q_full, "lm_head.weight_scale_inv": s_full, "d2t": d2t_offset}
        self._populate_common_mtp_tensors(t_full, hidden_size=hidden_size, vocab_size=full_vocab)
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(json.dumps(self._small_dense_mtp_config(full_vocab, draft_vocab)))
            save_file(t_full, str(Path(tmpdir, "model.safetensors")))
            _, weights = self._load_dense_mtp_weights(tmpdir)
        self.assertTrue(torch.equal(weights.global_weights[W.multi_tokens_predict_d2t_map], d2t_abs))
        self.assertTrue(torch.equal(weights.global_weights[W.lm_head], exp_full[d2t_abs]))

        q_sl, s_sl = q_full[:draft_vocab].contiguous(), s_full[:1].contiguous()
        t_pre = {"mtp.lm_head.weight": q_sl, "mtp.lm_head.weight_scale_inv": s_sl, "mtp.d2t_map": d2t_abs.to(torch.int32)}
        self._populate_common_mtp_tensors(t_pre, hidden_size=hidden_size, vocab_size=full_vocab)
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(json.dumps(self._small_dense_mtp_config(full_vocab, draft_vocab)))
            save_file(t_pre, str(Path(tmpdir, "model.safetensors")))
            _, weights2 = self._load_dense_mtp_weights(tmpdir)
        self.assertTrue(torch.equal(weights2.global_weights[W.lm_head], (q_sl.float() * s_sl.repeat_interleave(block, 1)).to(torch.bfloat16)))

    def test_speculative_weight_alias_names_and_shared_expert_replicated(self):
        target = object.__new__(Qwen35Moe)
        target.model_config = SimpleNamespace(is_mtp=False, vocab_size=248320, hidden_size=2048, data_type=DataType.TYPE_BF16, enable_output_vocab_pruning=False, embedding_replicated=False, lm_head_replicated=False, enable_fp32_lm_head=False)
        dc = SimpleNamespace(vocab_size=248320, input_vocab_size=0, hidden_size=2048, data_type=DataType.TYPE_BF16, enable_output_vocab_pruning=False, embedding_replicated=False, lm_head_replicated=False, enable_fp32_lm_head=False, ckpt_path=None)
        wb = ModelWeights(1, "cpu", torch.bfloat16)
        wb.set_global_weight(W.embedding, torch.empty(1))
        wb.set_global_weight(W.lm_head, torch.empty(1))
        target.weight = wb
        self.assertEqual(Qwen35MoeMTP.speculative_weight_alias_names(target, dc), (W.embedding, W.lm_head))
        dc.lm_head_replicated = True
        self.assertEqual(Qwen35MoeMTP.speculative_weight_alias_names(target, dc), (W.embedding,))

        cfg_json = self._config()
        cfg_json["text_config"].pop("intermediate_size", None)
        cfg_json["text_config"].update({"num_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512})
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(json.dumps(cfg_json))
            cfg = Qwen35Moe._create_config(tmpdir)
        cfg.shared_expert_replicated = True
        par = ParallelismConfig()
        par.tp_size, par.dp_size, par.ep_size, par.ffn_tp_size, par.ffn_tp_rank, par.tp_rank, par.local_rank = 2, 4, 8, 2, 1, 1, 5
        res = _resolve_model_parallelism_config(cfg, par)
        self.assertEqual((res.ffn_tp_size, res.ffn_tp_rank, par.ffn_tp_size), (1, 0, 2))
        hybrid = Qwen35Moe._create_config_from_json(tmpdir, cfg_json)
        hybrid.shared_expert_replicated, hybrid.moe_layer_index = True, list(range(0, hybrid.num_layers, 2))
        with self.assertRaisesRegex(ValueError, "all layers to be MoE layers"):
            _resolve_model_parallelism_config(hybrid, par)


if __name__ == "__main__":
    unittest.main()
