import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, resolve_ssm_state_dtype
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import _model_factory
from rtp_llm.model_loader.ffn_weight import FfnWeight, MoeWeight
from rtp_llm.models.qwen3_next.qwen3_next import Qwen3Next, Qwen35Dense, Qwen35Moe
from rtp_llm.models.qwen3_next.qwen3_next_mtp import (
    Qwen35DenseMTP,
    Qwen35DenseMTPWeight,
    Qwen35MoeMTP,
)
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_mixin import (
    Qwen3_5MoeMixin,
)
from rtp_llm.ops import (
    DataType,
    HWKernelConfig,
    HybridAttentionType,
    KVCacheSpecType,
    ParallelismConfig,
    RopeStyle,
    SpeculativeType,
)


class Qwen35DenseMTPTest(unittest.TestCase):
    def test_history_state_reclaim_is_a_qwen35_target_capability(self):
        for model, expected in (
            (Qwen3Next, False),
            (Qwen35Moe, True),
            (Qwen35Dense, True),
        ):
            with self.subTest(model=model.__name__):
                config = ModelConfig()
                model._parse_linear_attention_config(
                    self._config()["text_config"], config
                )
                self.assertEqual(
                    config.linear_attention_config.supports_history_state_reclaim,
                    expected,
                )

    def test_auto_ssm_state_dtype_preserves_model_value_without_remote_cache(self):
        self.assertEqual(
            resolve_ssm_state_dtype("auto", DataType.TYPE_FP32, False),
            DataType.TYPE_FP32,
        )

    def test_auto_ssm_state_dtype_resolves_to_bf16_for_remote_cache(self):
        self.assertEqual(
            resolve_ssm_state_dtype("auto", DataType.TYPE_FP32, True),
            DataType.TYPE_BF16,
        )

    def test_explicit_ssm_state_dtype_remains_authoritative_for_remote_cache(self):
        self.assertEqual(
            resolve_ssm_state_dtype("fp32", DataType.TYPE_BF16, True),
            DataType.TYPE_FP32,
        )

    def test_target_uses_model_ssm_state_dtype_with_independent_hybrid_pools(self):
        config_json = self._config()
        config_json["text_config"]["mamba_ssm_dtype"] = "float32"
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(config_json))
            config = Qwen35Dense.create_config(temp_dir)

        # The model keeps MHA pages and recurrent GDN states in their native
        # per-group physical layouts.
        self.assertTrue(config.hybrid_attention_config.enable_hybrid_attention)
        self.assertEqual(
            list(config.hybrid_attention_config.hybrid_attention_types),
            ([HybridAttentionType.LINEAR] * 3 + [HybridAttentionType.NONE]) * 16,
        )
        self.assertEqual(len(config.kv_cache_spec_descs), config.num_layers)
        self.assertEqual(
            config.linear_attention_config.ssm_state_dtype, DataType.TYPE_FP32
        )

    def test_remote_cache_preserves_hybrid_layout_for_bf16_ssm_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(self._config()))
            config = Qwen35Dense.create_config(temp_dir)

        config.linear_attention_config.ssm_state_dtype = DataType.TYPE_BF16
        kv_cache_config = KVCacheConfig()
        kv_cache_config.reuse_cache = True
        kv_cache_config.enable_remote_cache = True

        expected_types = list(config.hybrid_attention_config.hybrid_attention_types)
        expected_specs = [
            [(spec.tag, spec.cache_type) for spec in layer]
            for layer in config.kv_cache_spec_descs
        ]
        Qwen35Dense._apply_kv_cache_config(config, kv_cache_config)

        self.assertEqual(
            list(config.hybrid_attention_config.hybrid_attention_types), expected_types
        )
        self.assertEqual(
            [
                [(spec.tag, spec.cache_type) for spec in layer]
                for layer in config.kv_cache_spec_descs
            ],
            expected_specs,
        )

    def test_remote_cache_rejects_explicit_fp32_ssm_state(self):
        config_json = self._config()
        config_json["text_config"]["mamba_ssm_dtype"] = "float32"
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(config_json))
            config = Qwen35Dense.create_config(temp_dir)

        kv_cache_config = KVCacheConfig()
        kv_cache_config.reuse_cache = True
        kv_cache_config.enable_remote_cache = True

        with self.assertRaisesRegex(
            ValueError, "remote cache requires BF16 SSM state storage"
        ):
            Qwen35Dense._apply_kv_cache_config(config, kv_cache_config)

    def test_dense_mtp_config_and_registration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(self._config()))

            config = Qwen35DenseMTP.create_config(temp_dir)

        self.assertIs(_model_factory["qwen35_dense_mtp"], Qwen35DenseMTP)
        self.assertEqual(config.num_layers, 1)
        self.assertTrue(config.is_mtp)
        self.assertFalse(
            config.linear_attention_config.supports_history_state_reclaim
        )
        self.assertEqual(config.moe_style, 0)
        self.assertEqual(list(config.moe_layer_index), [])
        self.assertTrue(config.hybrid_attention_config.enable_hybrid_attention)
        self.assertEqual(
            list(config.hybrid_attention_config.hybrid_attention_types),
            [HybridAttentionType.NONE],
        )
        self.assertEqual(config.attn_config.rope_config.style, RopeStyle.Base)
        self.assertEqual(len(config.kv_cache_spec_descs), 1)
        self.assertEqual(config.kv_cache_spec_descs[0][0].tag, "full")
        self.assertEqual(
            config.kv_cache_spec_descs[0][0].cache_type, KVCacheSpecType.MHA
        )
        self.assertEqual(config.attn_config.head_num, 24)
        self.assertEqual(config.attn_config.kv_head_num, 4)

    def test_dense_mtp_uses_dense_ffn_checkpoint_keys(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(self._config()))
            config = Qwen35DenseMTP.create_config(temp_dir)
            weight = Qwen35DenseMTPWeight(
                model_config=config,
                parallelism_config=ParallelismConfig(),
                hw_kernel_config=HWKernelConfig(),
                kv_cache_config=KVCacheConfig(),
            )

        modules = weight._create_ffn_weight()

        self.assertEqual(weight.prefix, "mtp.")
        self.assertEqual(weight.model_prefix, "model.language_model.")
        self.assertEqual(len(modules), 1)
        self.assertIsInstance(modules[0], FfnWeight)
        self.assertNotIsInstance(modules[0], MoeWeight)
        ffn = modules[0]
        checkpoint_keys = {
            info.name
            for atomic_weight in (ffn.origin_w1, ffn.origin_w3, ffn.w2)
            for info in atomic_weight.weights
        }
        self.assertEqual(
            checkpoint_keys,
            {
                "mtp.layers.{i}.mlp.gate_proj.weight",
                "mtp.layers.{i}.mlp.up_proj.weight",
                "mtp.layers.{i}.mlp.down_proj.weight",
            },
        )

    def test_dense_mtp_uses_qwen35_multimodal_mixin(self):
        self.assertIs(get_multimodal_mixin_cls("qwen35_dense_mtp"), Qwen3_5MoeMixin)

    def test_propose_config_keeps_full_tag_and_target_pp_partition(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "config.json").write_text(json.dumps(self._config()))
            engine_config = SimpleNamespace(
                sp_config=SimpleNamespace(
                    type=SpeculativeType.MTP,
                    checkpoint_path=temp_dir,
                    model_type="qwen35_dense_mtp",
                    quantization=None,
                ),
                parallelism_config=SimpleNamespace(pp_size=1, pp_stage_layer_counts=[]),
                kv_cache_config=KVCacheConfig(),
                profiling_debug_logging_config=None,
            )

            for pp_size in (1, 2):
                with self.subTest(pp_size=pp_size):
                    counts = [32, 32] if pp_size > 1 else []
                    engine_config.parallelism_config.pp_size = pp_size
                    engine_config.parallelism_config.pp_stage_layer_counts = list(
                        counts
                    )
                    with patch("rtp_llm.model_factory.build_model_config"):
                        config = ModelFactory.create_propose_model_config(
                            engine_config,
                            SimpleNamespace(max_seq_len=4096),
                            ModelArgs(),
                        )

                    self.assertIsNotNone(config)
                    self.assertEqual(config.num_layers, 1)
                    self.assertTrue(config.is_mtp)
                    self.assertTrue(
                        config.hybrid_attention_config.enable_hybrid_attention
                    )
                    self.assertEqual(
                        list(config.hybrid_attention_config.hybrid_attention_types),
                        [HybridAttentionType.NONE],
                    )
                    self.assertEqual(len(config.kv_cache_spec_descs), 1)
                    self.assertEqual(len(config.kv_cache_spec_descs[0]), 1)
                    self.assertEqual(config.kv_cache_spec_descs[0][0].tag, "full")
                    self.assertEqual(
                        config.kv_cache_spec_descs[0][0].cache_type, KVCacheSpecType.MHA
                    )
                    self.assertEqual(config.attn_config.head_num, 24)
                    self.assertEqual(config.attn_config.kv_head_num, 4)
                    self.assertEqual(
                        engine_config.parallelism_config.pp_stage_layer_counts,
                        counts,
                    )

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
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25,
                },
            },
        }

    def test_propose_config_auto_fp8_per_block_draft_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(Path(tmpdir) / "config.json", "w") as f:
                json.dump(self._config(), f)

            def _make_engine_and_target(tp_size: int = 1):
                engine_config = SimpleNamespace(
                    sp_config=SimpleNamespace(
                        type=SpeculativeType.MTP,
                        model_type="qwen35_dense_mtp",
                        checkpoint_path=tmpdir,
                        quantization=None,
                        gen_num_per_cycle=4,
                    ),
                    kv_cache_config=KVCacheConfig(),
                    profiling_debug_logging_config=SimpleNamespace(),
                    parallelism_config=SimpleNamespace(
                        tp_size=tp_size,
                        pp_size=1,
                        pp_stage_layer_counts=[64],
                        dp_size=1,
                        world_size=tp_size,
                    ),
                )
                target_config = SimpleNamespace(
                    max_seq_len=4096,
                    quantization="FP8_PER_BLOCK",
                    data_type=DataType.TYPE_BF16,
                )
                return engine_config, target_config

            fake_torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: True),
            )
            fake_dg_true = SimpleNamespace(is_deep_gemm_e8m0_used=lambda: True)
            fake_dg_false = SimpleNamespace(is_deep_gemm_e8m0_used=lambda: False)

            with (
                patch.dict(
                    "sys.modules",
                    {
                        "torch": fake_torch,
                        "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper": fake_dg_true,
                    },
                ),
                patch("rtp_llm.model_factory.is_hip", return_value=False),
                patch("rtp_llm.model_factory.build_model_config"),
                patch.object(ModelFactory, "_setup_dspark_configs"),
            ):
                # Default unset sp_quantization auto-enables FP8_PER_BLOCK on SM100+.
                engine_cfg, target_cfg = _make_engine_and_target(tp_size=1)
                args = ModelArgs()
                args.act_type = "bf16"
                propose_cfg = ModelFactory.create_propose_model_config(
                    engine_cfg, target_cfg, args
                )
                self.assertEqual(propose_cfg.quantization, "FP8_PER_BLOCK")
                self.assertEqual(target_cfg.quantization, "FP8_PER_BLOCK")

                # Explicit "bf16" / "none" opts out of draft FP8 quantization cleanly.
                for opt_out in ("bf16", "none", "OFF"):
                    engine_cfg, target_cfg = _make_engine_and_target(tp_size=1)
                    engine_cfg.sp_config.quantization = opt_out
                    propose_cfg = ModelFactory.create_propose_model_config(
                        engine_cfg, target_cfg, args
                    )
                    self.assertEqual(propose_cfg.quantization, "")
                    self.assertEqual(target_cfg.quantization, "FP8_PER_BLOCK")

                # TP sizes splitting kv_dim below 128 alignment must not auto-enable FP8.
                engine_cfg, target_cfg = _make_engine_and_target(tp_size=16)
                propose_cfg = ModelFactory.create_propose_model_config(
                    engine_cfg, target_cfg, args
                )
                self.assertIsNone(propose_cfg.quantization)

                # W4A8_MXFP4 / MODELOPT_FP4 targets whose quantization_config ignores mtp.* still auto-enable FP8 draft.
                for qcfg_method, qcfg_dict in (
                    (
                        "W4A8_MXFP4",
                        {
                            "quant_method": "w4a8_mxfp4",
                            "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                            "ignore": ["lm_head*", "mtp.*"],
                        },
                    ),
                    (
                        "MODELOPT_FP4",
                        {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                            "with_input_scale": True,
                            "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                            "ignore": ["lm_head*", "mtp.*"],
                        },
                    ),
                ):
                    with self.subTest(target_quant=qcfg_method):
                        q_cfg = dict(self._config())
                        q_cfg["quantization_config"] = qcfg_dict
                        with open(Path(tmpdir) / "config.json", "w") as f:
                            json.dump(q_cfg, f)
                        engine_cfg, target_cfg = _make_engine_and_target(tp_size=1)
                        target_cfg.quantization = qcfg_method
                        propose_cfg = ModelFactory.create_propose_model_config(
                            engine_cfg, target_cfg, args
                        )
                        self.assertEqual(propose_cfg.quantization, "FP8_PER_BLOCK")

                # Checkpoint quantization_config that does not ignore mtp.* must not auto-enable FP8 draft.
                for qcfg_method, qcfg_dict in (
                    ("FP8_PER_BLOCK", {"quant_method": "fp8"}),
                    (
                        "MODELOPT_FP4",
                        {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                            "with_input_scale": True,
                        },
                    ),
                ):
                    with self.subTest(unignored_quant=qcfg_method):
                        full_cfg = dict(self._config())
                        full_cfg["quantization_config"] = qcfg_dict
                        with open(Path(tmpdir) / "config.json", "w") as f:
                            json.dump(full_cfg, f)
                        engine_cfg, target_cfg = _make_engine_and_target(tp_size=1)
                        target_cfg.quantization = qcfg_method
                        propose_cfg = ModelFactory.create_propose_model_config(
                            engine_cfg, target_cfg, args
                        )
                        self.assertIsNone(propose_cfg.quantization)

                with open(Path(tmpdir) / "config.json", "w") as f:
                    json.dump(self._config(), f)

            with (
                patch.dict(
                    "sys.modules",
                    {
                        "torch": fake_torch,
                        "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper": fake_dg_false,
                    },
                ),
                patch("rtp_llm.model_factory.is_hip", return_value=False),
                patch("rtp_llm.model_factory.build_model_config"),
                patch.object(ModelFactory, "_setup_dspark_configs"),
            ):
                engine_cfg, target_cfg = _make_engine_and_target(tp_size=1)
                args = ModelArgs()
                args.act_type = "bf16"
                propose_cfg = ModelFactory.create_propose_model_config(
                    engine_cfg, target_cfg, args
                )
                self.assertIsNone(propose_cfg.quantization)

    def test_qwen3_next_mtp_eh_proj_fp8_per_block_quantizes_and_matches_bf16(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA device required for FP8 eh_proj test")
        try:
            from rtp_llm.config.quant_config import init_quant_config
            from rtp_llm.model_loader.model_weight_info import ModelWeights
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
                is_deep_gemm_e8m0_used,
            )
            from rtp_llm.models_py.model_desc.qwen3_next_mtp import (
                _build_eh_proj_linear,
            )
            from rtp_llm.utils.model_weight import W
        except ImportError as exc:
            self.skipTest(f"FP8 DeepGEMM modules unavailable in test env: {exc}")

        if not is_deep_gemm_e8m0_used():
            self.skipTest("SM100+ DeepGEMM UE8M0 required for FP8_PER_BLOCK eh_proj")

        torch.manual_seed(42)
        hidden_size = 256
        w_kn = (
            torch.randn(
                (hidden_size * 2, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        weights = ModelWeights(0, "cuda", torch.bfloat16)
        weights.global_weights[W.multi_tokens_predict_eh_proj] = w_kn
        quant_cfg = init_quant_config("FP8_PER_BLOCK")
        fp8_fc = _build_eh_proj_linear(
            weights, quant_config=quant_cfg, hw_kernel_config=None
        )
        bf16_fc = _build_eh_proj_linear(
            weights, quant_config=None, hw_kernel_config=None
        )
        self.assertEqual(fp8_fc.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(bf16_fc.weight.dtype, torch.bfloat16)

        for rows in (1, 5, 16):
            x = torch.randn(
                (rows, hidden_size * 2), device="cuda", dtype=torch.bfloat16
            )
            ref = bf16_fc(x).float()
            out = fp8_fc(x).float()
            cos = torch.nn.functional.cosine_similarity(out, ref, dim=-1).min()
            self.assertGreater(cos.item(), 0.995)

    def test_propose_config_hybrid_w4a8_init_precision_uses_fp8_per_block_and_skips_mtp_in_hybrid_fp8_support(
        self,
    ):
        from rtp_llm.config.model_config import build_model_config
        from rtp_llm.config.quant_config import (
            Fp8BlockWiseQuantConfig,
            W4a8Mxfp4QuantConfig,
        )
        from rtp_llm.model_loader.attn_weight import AttnAtomicWeight
        from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
        from rtp_llm.ops import ProfilingDebugLoggingConfig
        from rtp_llm.utils.model_weight import CkptWeightInfo, W

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_json = dict(self._config())
            cfg_json["quantization_config"] = {
                "quant_method": "w4a8_mxfp4",
                "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                "ignore": ["lm_head*", "mtp.*"],
            }
            with open(Path(tmpdir) / "config.json", "w") as f:
                json.dump(cfg_json, f)

            propose_cfg = Qwen35DenseMTP._create_config(tmpdir)
            propose_cfg.is_mtp = True
            propose_cfg.max_seq_len = 4096
            propose_cfg.quantization = "FP8_PER_BLOCK"
            propose_args = ModelArgs()
            propose_args.ckpt_path = tmpdir
            propose_args.tokenizer_path = tmpdir
            propose_args.model_type = "qwen35_dense_mtp"
            propose_args.act_type = "bf16"

            kv_cfg = KVCacheConfig()
            kv_cfg.fp8_kv_cache = 1
            build_model_config(
                model_config=propose_cfg,
                model_args=propose_args,
                kv_cache_config=kv_cfg,
                profiling_debug_logging_config=ProfilingDebugLoggingConfig(),
            )
            self.assertIsInstance(propose_cfg.quant_config, Fp8BlockWiseQuantConfig)
            self.assertFalse(propose_cfg.quant_config.is_quanted())

        hybrid_w4a8 = W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules={"lm_head*", "mtp.*"},
        )
        for prefix in ("mtp.layers.0.", "model.mtp.layers.0."):
            mtp_qkv = AttnAtomicWeight(
                W.attn_qkv_w,
                [
                    CkptWeightInfo(
                        prefix + "self_attn.q_proj.weight", lambda ts: ts[0]
                    ),
                    CkptWeightInfo(
                        prefix + "self_attn.k_proj.weight", lambda ts: ts[0]
                    ),
                    CkptWeightInfo(
                        prefix + "self_attn.v_proj.weight", lambda ts: ts[0]
                    ),
                ],
                lambda ts: ts[0],
            )
            self.assertFalse(PerBlockFp8Weight.support(hybrid_w4a8, mtp_qkv))

        target_o = AttnAtomicWeight(
            W.attn_o_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.3.self_attn.o_proj.weight",
                    lambda ts: ts[0],
                )
            ],
            lambda ts: ts[0],
        )
        hybrid_with_o = W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules={"*self_attn.o_proj*", "mtp.*"},
        )
        self.assertTrue(PerBlockFp8Weight.support(hybrid_with_o, target_o))

    def _small_dense_mtp_config(self, vocab_size: int = 96, draft_vocab_size: int = 32):
        cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "language_model_only": True,
            "torch_dtype": "bfloat16",
            "text_config": {
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "num_hidden_layers": 1,
                "hidden_size": 512,
                "vocab_size": vocab_size,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-6,
                "intermediate_size": 256,
                "full_attention_interval": 1,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_value_head_dim": 64,
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25,
                },
            },
        }
        if draft_vocab_size is not None:
            cfg["text_config"]["draft_vocab_size"] = draft_vocab_size
        return cfg

    def _populate_common_mtp_tensors(
        self,
        tensors: dict,
        hidden_size: int = 512,
        vocab_size: int = 96,
        inter_size: int = 256,
    ):
        import torch

        torch.manual_seed(123)
        tensors["model.language_model.embed_tokens.weight"] = torch.randn(
            vocab_size, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.pre_fc_norm_embedding.weight"] = torch.randn(
            hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.pre_fc_norm_hidden.weight"] = torch.randn(
            hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.fc.weight"] = torch.randn(
            hidden_size, hidden_size * 2, dtype=torch.bfloat16
        )
        tensors["mtp.norm.weight"] = torch.randn(hidden_size, dtype=torch.bfloat16)
        tensors["mtp.layers.0.input_layernorm.weight"] = torch.randn(
            hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.post_attention_layernorm.weight"] = torch.randn(
            hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.q_proj.weight"] = torch.randn(
            8 * 64 * 2, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.k_proj.weight"] = torch.randn(
            2 * 64, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.v_proj.weight"] = torch.randn(
            2 * 64, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.o_proj.weight"] = torch.randn(
            hidden_size, 8 * 64, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.q_norm.weight"] = torch.randn(
            64, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.k_norm.weight"] = torch.randn(
            64, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.mlp.gate_proj.weight"] = torch.randn(
            inter_size, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.mlp.up_proj.weight"] = torch.randn(
            inter_size, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.mlp.down_proj.weight"] = torch.randn(
            hidden_size, inter_size, dtype=torch.bfloat16
        )

    def _load_dense_mtp_weights(self, ckpt_dir: str, enable_fp32_lm_head=None):
        from rtp_llm.config.model_config import build_model_config
        from rtp_llm.model_loader.loader import get_model_loader
        from rtp_llm.ops import ProfilingDebugLoggingConfig
        from rtp_llm.utils.database import CkptDatabase

        cfg = Qwen35DenseMTP._create_config(ckpt_dir)
        cfg.is_mtp = True
        cfg.max_seq_len = 256
        args = ModelArgs()
        args.ckpt_path = ckpt_dir
        args.tokenizer_path = ckpt_dir
        args.model_type = "qwen35_dense_mtp"
        args.act_type = "bf16"
        args.enable_fp32_lm_head = enable_fp32_lm_head
        build_model_config(
            model_config=cfg,
            model_args=args,
            kv_cache_config=KVCacheConfig(),
            profiling_debug_logging_config=ProfilingDebugLoggingConfig(),
        )
        weight_info = Qwen35DenseMTPWeight(
            model_config=cfg,
            parallelism_config=ParallelismConfig(),
            hw_kernel_config=HWKernelConfig(),
            kv_cache_config=KVCacheConfig(),
        )
        database = CkptDatabase(ckpt_dir)
        loader = get_model_loader(
            model_config=cfg,
            weights_info=weight_info,
            misc_weights_info=None,
            database=database,
            force_cpu_load_weights=True,
        )
        weights = loader.load_weights(device="cpu")
        return cfg, weights

    def test_dense_mtp_d2t_map_full_vocab_bf16_row_slice(self):
        import torch
        from safetensors.torch import save_file
        from rtp_llm.utils.model_weight import W

        full_vocab = 96
        draft_vocab = 32
        hidden_size = 512
        d2t_ids = torch.tensor(
            sorted(
                [
                    0,
                    3,
                    5,
                    7,
                    11,
                    13,
                    17,
                    19,
                    23,
                    29,
                    31,
                    37,
                    41,
                    43,
                    47,
                    53,
                    59,
                    60,
                    61,
                    63,
                    64,
                    67,
                    71,
                    73,
                    79,
                    80,
                    83,
                    85,
                    89,
                    91,
                    93,
                    95,
                ]
            ),
            dtype=torch.int32,
        )
        tensors = {}
        self._populate_common_mtp_tensors(
            tensors, hidden_size=hidden_size, vocab_size=full_vocab
        )
        full_lm_head = torch.randn(full_vocab, hidden_size, dtype=torch.bfloat16) * 0.1
        tensors["lm_head.weight"] = full_lm_head
        tensors["mtp.d2t_map"] = d2t_ids

        # Test both explicit draft_vocab_size and inferred shape from safetensors header.
        for cfg_draft_vocab in (draft_vocab, None):
            with self.subTest(cfg_draft_vocab=cfg_draft_vocab):
                with tempfile.TemporaryDirectory() as tmpdir:
                    Path(tmpdir, "config.json").write_text(
                        json.dumps(
                            self._small_dense_mtp_config(full_vocab, cfg_draft_vocab)
                        )
                    )
                    save_file(tensors, str(Path(tmpdir, "model.safetensors")))
                    cfg, weights = self._load_dense_mtp_weights(tmpdir)

                self.assertEqual(cfg.input_vocab_size, full_vocab)
                self.assertEqual(cfg.vocab_size, draft_vocab)
                loaded_d2t = weights.global_weights[W.multi_tokens_predict_d2t_map]
                self.assertEqual(loaded_d2t.dtype, torch.int64)
                self.assertTrue(torch.equal(loaded_d2t, d2t_ids.to(torch.int64)))
                loaded_lm = weights.global_weights[W.lm_head]
                self.assertEqual(tuple(loaded_lm.shape), (draft_vocab, hidden_size))
                self.assertEqual(loaded_lm.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(loaded_lm, full_lm_head[d2t_ids.long()]))
                if cfg_draft_vocab == draft_vocab:
                    with tempfile.TemporaryDirectory() as tmpdir_fp32:
                        Path(tmpdir_fp32, "config.json").write_text(
                            json.dumps(
                                self._small_dense_mtp_config(
                                    full_vocab, cfg_draft_vocab
                                )
                            )
                        )
                        save_file(tensors, str(Path(tmpdir_fp32, "model.safetensors")))
                        cfg_fp32, weights_fp32 = self._load_dense_mtp_weights(
                            tmpdir_fp32, enable_fp32_lm_head=True
                        )
                    self.assertTrue(cfg_fp32.enable_fp32_lm_head)
                    self.assertEqual(
                        weights_fp32.global_weights[W.lm_head].dtype, torch.float32
                    )

    def test_dense_mtp_d2t_offset_and_fp8_per_block_lm_head(self):
        import torch
        from safetensors.torch import save_file
        from rtp_llm.utils.model_weight import W

        full_vocab = 256
        draft_vocab = 32
        hidden_size = 512
        block = 128
        d2t_abs = torch.arange(
            0, full_vocab, full_vocab // draft_vocab, dtype=torch.int64
        )
        self.assertEqual(d2t_abs.numel(), draft_vocab)
        d2t_offset = (d2t_abs - torch.arange(draft_vocab, dtype=torch.int64)).to(
            torch.int32
        )

        torch.manual_seed(77)
        q_full = (
            (torch.randn(full_vocab, hidden_size) * 1.5)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        s_full = (
            torch.rand(full_vocab // block, hidden_size // block, dtype=torch.float32)
            * 0.2
            + 0.05
        )
        expected_full_bf16 = (
            q_full.float()
            * s_full.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
        ).to(torch.bfloat16)

        # Case 1: full-vocab FP8_PER_BLOCK + offset "d2t"
        tensors_full = {}
        self._populate_common_mtp_tensors(
            tensors_full, hidden_size=hidden_size, vocab_size=full_vocab
        )
        tensors_full["lm_head.weight"] = q_full
        tensors_full["lm_head.weight_scale_inv"] = s_full
        tensors_full["d2t"] = d2t_offset

        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(
                json.dumps(self._small_dense_mtp_config(full_vocab, draft_vocab))
            )
            save_file(tensors_full, str(Path(tmpdir, "model.safetensors")))
            cfg, weights = self._load_dense_mtp_weights(tmpdir)

        self.assertTrue(
            torch.equal(weights.global_weights[W.multi_tokens_predict_d2t_map], d2t_abs)
        )
        self.assertEqual(weights.global_weights[W.lm_head].dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(weights.global_weights[W.lm_head], expected_full_bf16[d2t_abs])
        )

        # Case 2: pre-sliced FP8_PER_BLOCK ("mtp.lm_head.*" + "mtp.d2t_map")
        q_sliced = q_full[:draft_vocab].contiguous()
        s_sliced = s_full[:1].contiguous()
        expected_sliced_bf16 = (
            q_sliced.float() * s_sliced.repeat_interleave(block, dim=1)
        ).to(torch.bfloat16)
        tensors_pre = {}
        self._populate_common_mtp_tensors(
            tensors_pre, hidden_size=hidden_size, vocab_size=full_vocab
        )
        tensors_pre["mtp.lm_head.weight"] = q_sliced
        tensors_pre["mtp.lm_head.weight_scale_inv"] = s_sliced
        tensors_pre["mtp.d2t_map"] = d2t_abs.to(torch.int32)

        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(
                json.dumps(self._small_dense_mtp_config(full_vocab, draft_vocab))
            )
            save_file(tensors_pre, str(Path(tmpdir, "model.safetensors")))
            _cfg2, weights2 = self._load_dense_mtp_weights(tmpdir)

        self.assertTrue(
            torch.equal(weights2.global_weights[W.lm_head], expected_sliced_bf16)
        )

    def test_dense_mtp_d2t_w4a8_mxfp4_row_slice_and_lossless_parity(self):
        import torch
        from safetensors.torch import save_file
        from rtp_llm.models.qwen3_next.qwen3_next_mtp import _dequantize_mxfp4_to_bf16
        from rtp_llm.utils.model_weight import W

        full_vocab = 96
        draft_vocab = 32
        hidden_size = 512
        d2t_ids = torch.arange(2, 96, 3, dtype=torch.int64)[:draft_vocab]
        self.assertEqual(d2t_ids.numel(), draft_vocab)

        torch.manual_seed(99)
        nib_lo = torch.randint(0, 16, (full_vocab, hidden_size // 2), dtype=torch.uint8)
        nib_hi = torch.randint(0, 16, (full_vocab, hidden_size // 2), dtype=torch.uint8)
        packed_full = ((nib_hi << 4) | nib_lo).to(torch.int8)
        scale_full = torch.randint(
            120, 132, (full_vocab, hidden_size // 32), dtype=torch.uint8
        )
        expected_bf16_rows = _dequantize_mxfp4_to_bf16(
            packed_full[d2t_ids], scale_full[d2t_ids]
        )

        # Verify both pre-sliced and full-vocab MXFP4 checkpoints reconstruct exact BF16 rows.
        for pre_sliced in (False, True):
            with self.subTest(pre_sliced=pre_sliced):
                tensors = {}
                self._populate_common_mtp_tensors(
                    tensors, hidden_size=hidden_size, vocab_size=full_vocab
                )
                tensors["lm_head.weight"] = (
                    packed_full[d2t_ids] if pre_sliced else packed_full
                )
                tensors["lm_head.weight_scale"] = (
                    scale_full[d2t_ids] if pre_sliced else scale_full
                )
                tensors["mtp.d2t_map"] = d2t_ids.to(torch.int32)
                with tempfile.TemporaryDirectory() as tmpdir:
                    Path(tmpdir, "config.json").write_text(
                        json.dumps(
                            self._small_dense_mtp_config(full_vocab, draft_vocab)
                        )
                    )
                    save_file(tensors, str(Path(tmpdir, "model.safetensors")))
                    _cfg, weights = self._load_dense_mtp_weights(tmpdir)
                loaded_lm = weights.global_weights[W.lm_head]
                self.assertEqual(tuple(loaded_lm.shape), (draft_vocab, hidden_size))
                self.assertEqual(loaded_lm.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(loaded_lm, expected_bf16_rows))

        if torch.cuda.is_available():
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
                CudaW4A8Fp4DeepGEMMLinear,
                maybe_quantize_draft_lm_head_w4a8_mxfp4,
            )

            lm_cuda = expected_bf16_rows.cuda()
            quant = maybe_quantize_draft_lm_head_w4a8_mxfp4(lm_cuda)
            if quant is not None:
                lin = CudaW4A8Fp4DeepGEMMLinear.from_prepacked(quant[0], quant[1], None)
                x = torch.randn(2, hidden_size, device="cuda", dtype=torch.bfloat16)
                logits_q = lin.forward(x).float()
                logits_ref = x.float() @ lm_cuda.float().t()
                cos = torch.nn.functional.cosine_similarity(
                    logits_q, logits_ref, dim=-1
                ).min()
                self.assertGreater(cos.item(), 0.985)

    def test_pruned_mtp_lm_head_replicated_across_tp_ranks_and_unpruned_remains_sharded(
        self,
    ):
        import json
        import tempfile
        from pathlib import Path
        import torch
        from safetensors.torch import save_file
        from rtp_llm.config.model_config import build_model_config
        from rtp_llm.model_loader.loader import get_model_loader
        from rtp_llm.models.qwen3_next.qwen3_next_mtp import (
            Qwen35DenseMTP,
            Qwen35DenseMTPWeight,
            _PrunedMtpLmHeadWeight,
        )
        from rtp_llm.ops import (
            HWKernelConfig,
            KVCacheConfig,
            ParallelismConfig,
            ProfilingDebugLoggingConfig,
        )
        from rtp_llm.utils.database import CkptDatabase
        from rtp_llm.utils.model_weight import W

        full_vocab = 96
        draft_vocab = 32
        hidden_size = 512
        d2t_ids = torch.arange(0, draft_vocab * 3, 3, dtype=torch.int32)
        tensors = {}
        self._populate_common_mtp_tensors(
            tensors, hidden_size=hidden_size, vocab_size=full_vocab, inter_size=512
        )
        # Ensure k/v projections have >= 4 KV heads so TP=4 splitting works cleanly.
        tensors["mtp.layers.0.self_attn.k_proj.weight"] = torch.randn(
            4 * 64, hidden_size, dtype=torch.bfloat16
        )
        tensors["mtp.layers.0.self_attn.v_proj.weight"] = torch.randn(
            4 * 64, hidden_size, dtype=torch.bfloat16
        )
        tensors["lm_head.weight"] = (
            torch.arange(full_vocab * hidden_size, dtype=torch.float32)
            .reshape(full_vocab, hidden_size)
            .div_(1024.0)
            .to(torch.bfloat16)
        )
        tensors["mtp.d2t_map"] = d2t_ids

        def _make_cfg_dict(vocab: int, draft_vocab_val):
            cfg_dict = self._small_dense_mtp_config(vocab, draft_vocab_val)
            cfg_dict["text_config"]["num_key_value_heads"] = 4
            cfg_dict["text_config"]["intermediate_size"] = 512
            return cfg_dict

        def _build_runtime_cfg(ckpt_path: str):
            cfg = Qwen35DenseMTP._create_config(ckpt_path)
            cfg.is_mtp = True
            cfg.max_seq_len = 256
            args = ModelArgs()
            args.ckpt_path = ckpt_path
            args.tokenizer_path = ckpt_path
            args.model_type = "qwen35_dense_mtp"
            args.act_type = "bf16"
            args.enable_fp32_lm_head = False
            build_model_config(
                model_config=cfg,
                model_args=args,
                kv_cache_config=KVCacheConfig(),
                profiling_debug_logging_config=ProfilingDebugLoggingConfig(),
            )
            return cfg

        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text(
                json.dumps(_make_cfg_dict(full_vocab, draft_vocab))
            )
            save_file(tensors, str(Path(tmpdir, "model.safetensors")))

            cfg = _build_runtime_cfg(tmpdir)
            self.assertTrue(cfg.lm_head_replicated)
            self.assertEqual(int(cfg.vocab_size), draft_vocab)
            self.assertEqual(int(cfg.input_vocab_size), full_vocab)

            expected = tensors["lm_head.weight"][d2t_ids.to(torch.int64)]
            database = CkptDatabase(tmpdir)

            for tp_size in (2, 4):
                for tp_rank in range(tp_size):
                    rank_p_cfg = ParallelismConfig()
                    rank_p_cfg.tp_size = tp_size
                    rank_p_cfg.tp_rank = tp_rank
                    rank_p_cfg.world_size = tp_size
                    rank_p_cfg.world_rank = tp_rank
                    rank_p_cfg.local_world_size = tp_size
                    rank_info = Qwen35DenseMTPWeight(
                        model_config=cfg,
                        parallelism_config=rank_p_cfg,
                        hw_kernel_config=HWKernelConfig(),
                        kv_cache_config=KVCacheConfig(),
                    )
                    loader = get_model_loader(
                        model_config=cfg,
                        weights_info=rank_info,
                        misc_weights_info=None,
                        database=database,
                        force_cpu_load_weights=True,
                    )
                    lm_head_weight = next(
                        w
                        for w in loader._model_weights_info.weights
                        if w.name == W.lm_head
                    )
                    self.assertIsInstance(lm_head_weight, _PrunedMtpLmHeadWeight)
                    rank_weights = loader.load_weights(device="cpu")
                    loaded_lm = rank_weights.global_weights[W.lm_head]
                    self.assertEqual(tuple(loaded_lm.shape), (draft_vocab, hidden_size))
                    self.assertTrue(torch.equal(loaded_lm, expected))

        # Non-pruned checkpoint (no d2t_map) must remain TP-sharded and keep
        # lm_head_replicated=False so target-style all-gather remains active.
        unpruned_tensors = {k: v for k, v in tensors.items() if k != "mtp.d2t_map"}
        with tempfile.TemporaryDirectory() as tmpdir_unpruned:
            Path(tmpdir_unpruned, "config.json").write_text(
                json.dumps(_make_cfg_dict(full_vocab, None))
            )
            save_file(unpruned_tensors, str(Path(tmpdir_unpruned, "model.safetensors")))

            unpruned_cfg = _build_runtime_cfg(tmpdir_unpruned)
            self.assertFalse(unpruned_cfg.lm_head_replicated)
            unpruned_p_cfg = ParallelismConfig()
            unpruned_p_cfg.tp_size = 2
            unpruned_p_cfg.tp_rank = 1
            unpruned_p_cfg.world_size = 2
            unpruned_p_cfg.world_rank = 1
            unpruned_p_cfg.local_world_size = 2
            unpruned_weight_info = Qwen35DenseMTPWeight(
                model_config=unpruned_cfg,
                parallelism_config=unpruned_p_cfg,
                hw_kernel_config=HWKernelConfig(),
                kv_cache_config=KVCacheConfig(),
            )
            loader = get_model_loader(
                model_config=unpruned_cfg,
                weights_info=unpruned_weight_info,
                misc_weights_info=None,
                database=CkptDatabase(tmpdir_unpruned),
                force_cpu_load_weights=True,
            )
            unpruned_lm_head = next(
                w for w in loader._model_weights_info.weights if w.name == W.lm_head
            )
            self.assertNotIsInstance(unpruned_lm_head, _PrunedMtpLmHeadWeight)
            sharded_weights = loader.load_weights(device="cpu")
            sharded_lm = sharded_weights.global_weights[W.lm_head]
            self.assertEqual(tuple(sharded_lm.shape), (full_vocab // 2, hidden_size))
            self.assertTrue(
                torch.equal(
                    sharded_lm, unpruned_tensors["lm_head.weight"][full_vocab // 2 :]
                )
            )

    def test_speculative_weight_alias_names_respects_target_globals_and_lm_head_replicated(
        self,
    ):
        import torch
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.utils.model_weight import W

        target = object.__new__(Qwen35Moe)
        target.model_config = SimpleNamespace(
            vocab_size=248320,
            hidden_size=2048,
            data_type=DataType.TYPE_BF16,
            enable_output_vocab_pruning=False,
            lm_head_replicated=False,
            enable_fp32_lm_head=False,
        )
        draft_config = SimpleNamespace(
            vocab_size=248320,
            input_vocab_size=0,
            hidden_size=2048,
            data_type=DataType.TYPE_BF16,
            enable_output_vocab_pruning=False,
            lm_head_replicated=False,
            enable_fp32_lm_head=False,
            ckpt_path=None,
        )

        # (a) Both embedding and lm_head present on target (e.g. pp_size=1).
        weights_both = ModelWeights(1, "cpu", torch.bfloat16)
        weights_both.set_global_weight(W.embedding, torch.empty(1))
        weights_both.set_global_weight(W.lm_head, torch.empty(1))
        target.weight = weights_both
        self.assertEqual(
            Qwen35MoeMTP.speculative_weight_alias_names(target, draft_config),
            (W.embedding, W.lm_head),
        )

        # (b) PP stage > 1 last stage lacks W.embedding, keeping only W.lm_head.
        weights_last_stage = ModelWeights(1, "cpu", torch.bfloat16)
        weights_last_stage.set_global_weight(W.lm_head, torch.empty(1))
        target.weight = weights_last_stage
        self.assertEqual(
            Qwen35MoeMTP.speculative_weight_alias_names(target, draft_config),
            (W.lm_head,),
        )

        # (c) Missing both target globals returns empty alias tuple.
        target.weight = ModelWeights(1, "cpu", torch.bfloat16)
        self.assertEqual(
            Qwen35MoeMTP.speculative_weight_alias_names(target, draft_config),
            (),
        )

        # (d) Mismatched lm_head_replicated omits W.lm_head while keeping W.embedding.
        target.weight = weights_both
        draft_config.lm_head_replicated = True
        self.assertEqual(
            Qwen35MoeMTP.speculative_weight_alias_names(target, draft_config),
            (W.embedding,),
        )


if __name__ == "__main__":
    unittest.main()
