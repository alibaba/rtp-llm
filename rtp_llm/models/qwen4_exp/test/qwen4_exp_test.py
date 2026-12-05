import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.quant_config import (
    QWEN4_FP8_NVFP4_RECIPE,
    QWEN4_NVFP4_RECIPE,
    Fp8BlockWiseQuantConfig,
    ModelOptFp4Config,
    init_quant_config,
)
from rtp_llm.config.qwen4_exp_config import Qwen4ModelConfig as ModelConfig
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory_register import (
    _tokenizer_factory,
    ensure_tokenizer_registered,
)
from rtp_llm.model_factory_register import (
    ModelDict,
    _model_factory,
    _model_type_to_module,
    ensure_model_registered,
)
from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe
from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight
from rtp_llm.models.qwen4_exp.test.config_fixture import qwen4_config
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins.qwen4_exp_mixin import Qwen4ExpMixin
from rtp_llm.openai.renderer_factory_register import (
    _renderer_factory,
    ensure_renderer_registered,
)
from rtp_llm.ops import (
    DataType,
    HWKernelConfig,
    HybridAttentionType,
    KvCacheDataType,
    ParallelismConfig,
    RoleType,
    RopeStyle,
    TaskType,
)
from rtp_llm.utils.model_weight import W

_NUM_LAYERS = 48

# Key patterns taken from the real Qwen/Qwen3.8-Flash-Next weight map; see
# docs/design/qwen3.8_flash_next_support_design.md appendix C.
_CKPT_KEYS = (
    [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    + [
        f"model.language_model.layers.{i}.{module}.{suffix}"
        for i in range(_NUM_LAYERS)
        for module in ("attn_hyper_connection", "mlp_hyper_connection")
        for suffix in (
            "hc_norm.weight",
            "input_mix_weight_down.weight",
            "input_mix_weight_up.weight",
            "block_inject_weight.weight",
        )
    ]
    + [
        f"model.language_model.layers.{i}.mlp.experts.{proj}"
        for i in range(_NUM_LAYERS)
        for proj in ("gate_up_proj", "down_proj")
    ]
)


def _ckpt_keys(modules):
    """Collect ckpt tensor names, descending into composite weight modules."""
    keys = set()
    for module in modules:
        sub_weights = getattr(module, "sub_weights", None)
        if sub_weights:
            keys |= _ckpt_keys(sub_weights.values())
        else:
            keys |= {info.name for info in module.weights}
    return keys


class Qwen4ExpTest(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(self._config()))
        self.config = Qwen4Exp.create_config(self._temp_dir.name)

    def test_checkpoint_dtype_and_default_cache_pages(self):
        data = self._config()
        data["text_config"]["dtype"] = "bfloat16"
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(data))
        self.config = Qwen4Exp.create_config(self._temp_dir.name)
        self.assertEqual(self.config.config_dtype, "bfloat16")
        for default in (8, 16, 64):
            self.config.attn_config.tokens_per_block = default
            self.config.attn_config.kernel_tokens_per_block = default
            Qwen4Exp._post_build_model_config(self.config)
            self.assertEqual(self.config.attn_config.tokens_per_block, 128)
            self.assertEqual(self.config.attn_config.kernel_tokens_per_block, 128)
        self.config.attn_config.tokens_per_block = 192
        with self.assertRaisesRegex(ValueError, "128-token"):
            Qwen4Exp._post_build_model_config(self.config)

    def test_split_physical_and_kernel_cache_pages_are_rejected_before_build(self):
        for physical in (256, 512, 32768):
            with self.subTest(physical=physical):
                self.config.attn_config.tokens_per_block = physical
                self.config.attn_config.kernel_tokens_per_block = 128
                with self.assertRaisesRegex(ValueError, "physical and kernel"):
                    Qwen4Exp._post_build_model_config(self.config)

    def test_ple_document_eos_survives_chat_tokenizer_setup(self):
        from rtp_llm.config.qwen4_exp_config import ple_eos_token_id

        data = self._config()
        data["text_config"]["eos_token_id"] = 248044
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(data))
        config = Qwen4Exp.create_config(self._temp_dir.name)
        model = Qwen4Exp.__new__(Qwen4Exp)
        model.model_config = config
        model.tokenizer = SimpleNamespace(eos_token_id=248046)
        model._fill_tokenizer_special_tokens()
        self.assertEqual(config.special_tokens.eos_token_id, 248046)
        self.assertEqual(ple_eos_token_id(config), 248044)
        self.assertEqual(
            ple_eos_token_id(self.config), self.config.special_tokens.eos_token_id
        )
        import torch

        from rtp_llm.models_py.modules.qwen4_exp.ple.ple import Qwen4ExpNGramEmbedding

        embedding = SimpleNamespace(eos_token_id=ple_eos_token_id(config))
        history = torch.tensor([[11, 248046, 12, 248044, 13, 14]])
        shifted = Qwen4ExpNGramEmbedding._shift_right_ignore_eos(embedding, history, 1)
        self.assertEqual(shifted.tolist(), [[248044, 11, 248046, 12, 248044, 13]])

    def test_invalid_ple_document_eos_is_rejected(self):
        for eos in (-1, 248320, True, [248044]):
            data = self._config()
            data["text_config"]["eos_token_id"] = eos
            Path(self._temp_dir.name, "config.json").write_text(json.dumps(data))
            with self.subTest(eos=eos), self.assertRaisesRegex(ValueError, "PLE eos"):
                Qwen4Exp.create_config(self._temp_dir.name)

    def _loaded_model(self, **changes):
        model = Qwen4Exp.__new__(Qwen4Exp)
        config = dict(
            hidden_size=2560,
            hc_mult=4,
            qwen4_ple_prefetch_mb=256,
            _qwen4_ple_layer_ids=(1,),
            _qwen4_indexer_head_dim=128,
            _qwen4_indexer_budget=1024,
            _qwen4_indexer_kv_heads=1,
            enable_qwen4_qsa=True,
            enable_qwen4_ple=True,
            is_mtp=False,
            data_type=DataType.TYPE_BF16,
            quant_config=None,
            gen_num_per_cycle=0,
            _qwen4_indexer_compress_ratio=4,
            _qwen4_split_ngram_parts=128,
            attn_config=SimpleNamespace(
                is_sparse=True,
                use_sparse_gqa_fmha=True,
                kv_cache_dtype=KvCacheDataType.BASE,
            ),
        )
        config.update(changes)
        model.model_config = SimpleNamespace(**config)
        model.parallelism_config = SimpleNamespace(
            local_rank=0,
            role_type=RoleType.PDFUSION,
            get_attn_tp_size=lambda: 1,
            prefill_cp_config=SimpleNamespace(
                is_enabled=lambda: False, is_prefill_enabled=lambda: False
            ),
        )
        return model

    def test_checkpoint_capabilities_are_required_and_read_only(self):
        self.assertTrue(self.config.enable_qwen4_ple)
        self.assertTrue(self.config.enable_qwen4_qsa)
        self.assertTrue(self.config.attn_config.is_sparse)
        self.assertTrue(self.config.attn_config.use_sparse_gqa_fmha)
        for field in ("enable_qwen4_ple", "enable_qwen4_qsa", "qwen4_ple_cpu_offload"):
            with self.assertRaises(AttributeError):
                setattr(self.config, field, False)
        self.assertTrue(self.config.getAttentionConfigs(8).use_sparse_gqa_fmha)

    def test_incomplete_model_is_rejected_before_loading(self):
        for changes in (dict(enable_qwen4_qsa=False), dict(enable_qwen4_ple=False)):
            model = self._loaded_model(**changes)
            with mock.patch.object(Qwen35Moe, "load") as parent:
                with self.assertRaisesRegex(RuntimeError, "complete checkpoint"):
                    model.load()
            parent.assert_not_called()

    def test_complete_model_and_pd_roles_need_no_model_permission(self):
        for role in (RoleType.PDFUSION, RoleType.PREFILL, RoleType.DECODE):
            model = self._loaded_model()
            model.parallelism_config.role_type = role
            with mock.patch.object(Qwen35Moe, "load", return_value="loaded") as parent:
                self.assertEqual(model.load(skip_python_model=True), "loaded")
            parent.assert_called_once_with(skip_python_model=True)

    def test_pp_load_admits_multimodal_decode(self):
        config = Qwen4Exp._create_config_from_json(
            self._temp_dir.name,
            {**self._config(), "language_model_only": False},
        )
        model = self._loaded_model(
            task_type=TaskType.LANGUAGE_MODEL,
            mm_model_config=config.mm_model_config,
        )
        model.parallelism_config.pp_size = 2
        model.parallelism_config.role_type = RoleType.DECODE
        model.hw_kernel_config = SimpleNamespace(enable_cuda_graph=False)
        with (
            mock.patch.object(model, "_init_custom_module", return_value=None),
            mock.patch.object(
                model,
                "create_model_loader",
                side_effect=RuntimeError("reached weight loader"),
            ),
            self.assertRaisesRegex(RuntimeError, "reached weight loader"),
        ):
            model.load()

    def test_full_checkpoint_owns_all_side_regions(self):
        self.assertEqual(len(self.config.kv_cache_spec_descs), self.config.num_layers)
        self.assertTrue(self.config.attn_config.enable_engram_token_windows)
        for idx, regions in enumerate(self.config.kv_cache_spec_descs):
            tags = {r.tag for r in regions}
            self.assertEqual("indexer_kv" in tags, (idx + 1) % 4 == 0)
            self.assertEqual("indexer_state" in tags, (idx + 1) % 4 == 0)
            self.assertEqual("ple_conv_state" in tags, idx == 1)
            self.assertNotIn("ple_ngram_ctx", tags)

    def test_cpu_ple_residency_and_gpu_vocab_are_fixed(self):
        info = self._weight()._get_weight_info()
        for weight in info.weights:
            self.assertIsNone(getattr(weight, "resident_device", None))
        ple = next(
            w for w in info.layer_weights[1] if w.name == W.qwen4_ple_ngram_shards
        )
        self.assertEqual(ple.resident_device, "cpu")
        self.assertGreater(self.config._replicated_extra_weight_bytes, 0)

    def test_indexer_weights_only_belong_to_full_attention(self):
        info = self._weight()._get_weight_info()
        self.assertFalse(
            [k for k in _ckpt_keys(info.layer_weights[0]) if ".indexer." in k]
        )
        self.assertEqual(
            len([k for k in _ckpt_keys(info.layer_weights[3]) if ".indexer." in k]), 3
        )

    def test_scaled_fp8_kv_is_a_common_format_choice(self):
        for kind in (KvCacheDataType.BASE, KvCacheDataType.FP8):
            model = self._loaded_model()
            model.model_config.attn_config.kv_cache_dtype = kind
            with mock.patch.object(Qwen35Moe, "load", return_value="loaded"):
                self.assertEqual(model.load(), "loaded")

    def test_qsa_bounds_and_context_parallelism_still_fail_before_load(self):
        model = self._loaded_model(gen_num_per_cycle=4)
        with mock.patch.object(Qwen35Moe, "load") as parent:
            with self.assertRaisesRegex(RuntimeError, "gen_num_per_cycle"):
                model.load()
        parent.assert_not_called()
        model = self._loaded_model(gen_num_per_cycle=8)
        with mock.patch.object(Qwen35Moe, "load") as parent:
            with self.assertRaisesRegex(RuntimeError, "ring capacity|gen_num_per_cycle"):
                model.load()
        parent.assert_not_called()
        model = self._loaded_model()
        model.parallelism_config.prefill_cp_config.is_enabled = lambda: True
        with mock.patch.object(Qwen35Moe, "load") as parent:
            with self.assertRaisesRegex(RuntimeError, "parallelism"):
                model.load()
        parent.assert_not_called()

    def test_ple_shard_topology_and_activation_dtype_still_fail_before_load(self):
        for changes, pattern in (
            (dict(data_type=DataType.TYPE_FP16), "BF16"),
            (dict(_qwen4_split_ngram_parts=0), "shard split"),
        ):
            model = self._loaded_model(**changes)
            with mock.patch.object(Qwen35Moe, "load") as parent:
                with self.assertRaisesRegex(RuntimeError, pattern):
                    model.load()
            parent.assert_not_called()

    def test_prefetch_budget_override(self):
        self.assertEqual(self.config.qwen4_ple_prefetch_mb, 256)
        self.config.apply_override_args('{"qwen4_ple_prefetch_mb":64}')
        self.assertEqual(self.config.qwen4_ple_prefetch_mb, 64)

    def test_bf16_checkpoint_rejects_partial_quantization_recipes(self):
        for choice in (
            "MODELOPT_FP4",
            "FP8_PER_BLOCK",
            "QWEN4_FP8_NVFP4",
            "QWEN4_NVFP4",
        ):
            self.config.quantization = choice
            with (
                self.subTest(choice=choice),
                self.assertRaisesRegex(ValueError, "recipe"),
            ):
                Qwen4Exp._post_build_model_config(self.config)

    def test_offline_nvfp4_dispatch_survives_common_precision_initialization(self):
        data = self._config()
        data["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                    "quant_algo": "FP8",
                },
            },
            "config_groups": {
                "routed_experts": {
                    "weights": {"type": "float", "num_bits": 4, "group_size": 16},
                    "input_activations": {"num_bits": 4},
                }
            },
        }
        root = Path(self._temp_dir.name)
        (root / "config.json").write_text(json.dumps(data))
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {}})
        )
        with (
            mock.patch(
                "rtp_llm.models.qwen4_exp.moe_nvfp4.validate_moe_nvfp4_checkpoint"
            ) as offline,
            mock.patch(
                "rtp_llm.models.qwen4_exp.moe_fp8.validate_moe_fp8_checkpoint"
            ) as fp8,
        ):
            cfg = Qwen4Exp.create_config(self._temp_dir.name)
            Qwen4Exp._validate_checkpoint(cfg)
        offline.assert_called_once()
        fp8.assert_not_called()
        for choice in ("", "QWEN4_NVFP4"):
            cfg.quantization = choice
            cfg.init_precision_config(KVCacheConfig(), "BF16")
            Qwen4Exp._post_build_model_config(cfg)
            self.assertTrue(cfg._qwen4_nvfp4_source)
            self.assertTrue(cfg._qwen4_ple_fp8)
            self.assertFalse(cfg._qwen4_fp8_source)
            self.assertFalse(cfg._qwen4_full_fp8)
            self.assertFalse(cfg._qwen4_full_fp8_nvfp4)
            self.assertTrue(cfg.quant_config.is_quanted())
            self.assertEqual(cfg.quant_config.model_recipe, QWEN4_NVFP4_RECIPE)
            self.assertIsNone(cfg.quant_config.source_fp8_block_size)
            self.assertIsNone(cfg.quant_config.activation_amax)
            self.assertEqual(cfg.data_type, DataType.TYPE_BF16)
        for choice in ("FP8_PER_BLOCK", "MODELOPT_FP4", "QWEN4_FP8_NVFP4"):
            cfg.quantization = choice
            with self.assertRaisesRegex(ValueError, "offline NVFP4"):
                Qwen4Exp._post_build_model_config(cfg)

    def test_offline_nvfp4_refuses_mtp_before_loading_target_weights(self):
        for overrides in (dict(is_mtp=True), dict(gen_num_per_cycle=1)):
            model = self._loaded_model(
                _qwen4_nvfp4_source=True,
                _qwen4_nvfp4_mixed_source=True,
                quant_config=init_quant_config("QWEN4_NVFP4"),
                **overrides,
            )
            with (
                mock.patch.object(Qwen35Moe, "load") as parent,
                mock.patch(
                    "rtp_llm.models.qwen4_exp.qwen4_exp.resolve_qwen4_parallelism",
                    return_value=model.parallelism_config,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "MTP disabled"):
                    model.load()
            parent.assert_not_called()

    def test_offline_nvfp4_rejects_unsupported_topology_before_loading(self):
        model = self._loaded_model(
            _qwen4_nvfp4_source=True,
            _qwen4_nvfp4_mixed_source=True,
            quant_config=init_quant_config("QWEN4_NVFP4"),
            moe_inter_size=640,
            eplb_config=SimpleNamespace(enable_eplb=lambda: False),
        )
        def make_pc(
            *,
            tp_size=2,
            world_size=2,
            dp_size=1,
            ep_size=1,
            pp_size=1,
            ffn_tp_size=2,
        ):
            cfg = ParallelismConfig()
            cfg.tp_size = tp_size
            cfg.world_size = world_size
            cfg.dp_size = dp_size
            cfg.ep_size = ep_size
            cfg.pp_size = pp_size
            cfg.ffn_tp_size = ffn_tp_size
            return cfg

        from rtp_llm.config.qwen4_exp_config import validate_qwen4_runtime

        pc = make_pc()
        validate_qwen4_runtime(model.model_config, pc)
        for bad_pc in (
            make_pc(tp_size=4),
            make_pc(ep_size=2),
            make_pc(dp_size=2),
            make_pc(pp_size=2),
            make_pc(ffn_tp_size=1),
        ):
            with self.assertRaisesRegex(RuntimeError, "TP1/TP2"):
                validate_qwen4_runtime(model.model_config, bad_pc)
        model.model_config.moe_inter_size = 16
        with self.assertRaisesRegex(RuntimeError, "16-element blocks"):
            validate_qwen4_runtime(model.model_config, pc)

    def test_official_recipe_survives_source_precision_initialization_and_cache_override(
        self,
    ):
        data = self._config()
        data["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(data))
        Path(self._temp_dir.name, "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {}})
        )
        with mock.patch(
            "rtp_llm.models.qwen4_exp.moe_fp8.validate_moe_fp8_checkpoint"
        ) as validate:
            cfg = Qwen4Exp.create_config(self._temp_dir.name)
            validate.assert_not_called()
            Qwen4Exp._validate_checkpoint(cfg)
            validate.assert_called_once()
        cfg.quant_config = Fp8BlockWiseQuantConfig(is_quanted=True)
        cfg.quantization = json.dumps(
            {
                "method": "modelopt_fp4",
                "bits": 4,
                "group_size": 16,
                "is_quanted": False,
                "model_recipe": QWEN4_FP8_NVFP4_RECIPE,
                "online_cache_dir": "/tmp/qwen4-test-cache",
            }
        )
        Qwen4Exp._post_build_model_config(cfg)
        self.assertIsInstance(cfg.quant_config, ModelOptFp4Config)
        self.assertEqual(cfg.quant_config.model_recipe, QWEN4_FP8_NVFP4_RECIPE)
        self.assertEqual(cfg.quant_config.source_fp8_block_size, 128)
        self.assertEqual(cfg.quant_config.online_cache_dir, "/tmp/qwen4-test-cache")
        self.assertEqual(cfg.quant_config.group_size(), 16)
        self.assertTrue(cfg._qwen4_full_fp8_nvfp4)
        self.assertEqual(cfg.dense_weight_dtype, "fp8")
        self.assertEqual(cfg.expert_weight_dtype, "fp4")

    def test_invalid_source_manifest_is_rejected_before_parent_load(self):
        data = self._config()
        data["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(data))
        Path(self._temp_dir.name, "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {}})
        )
        cfg = Qwen4Exp.create_config(self._temp_dir.name)
        model = self._loaded_model()
        model.model_config._qwen4_fp8_source = True
        model.model_config.ckpt_path = cfg.ckpt_path
        with mock.patch.object(Qwen35Moe, "load") as parent:
            with self.assertRaisesRegex(ValueError, "exactly the split MoE experts"):
                model.load()
        parent.assert_not_called()

    def test_official_fp8_defaults_to_native_block_recipe(self):
        from rtp_llm.models.qwen4_exp.native_fp8 import Qwen4NativeFp8WeightInfo

        self.config._qwen4_fp8_source = True
        for choice in ("", "FP8_PER_BLOCK"):
            with self.subTest(choice=choice):
                self.config.quantization = choice
                Qwen4Exp._post_build_model_config(self.config)
                self.assertTrue(self.config._qwen4_full_fp8)
                self.assertFalse(self.config._qwen4_full_fp8_nvfp4)
                self.assertIsInstance(self.config.quant_config, Fp8BlockWiseQuantConfig)
                self.assertTrue(self.config.quant_config.is_quanted())
                self.assertEqual(self.config.quant_config.group_size(), 128)
                self.assertTrue(self.config.enable_qwen4_ple)
                self.assertTrue(self.config.enable_qwen4_qsa)
                weight = Qwen4ExpWeight(
                    self.config, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
                )
                weight._process_meta({}, _CKPT_KEYS)
                self.assertIsInstance(
                    weight._get_weight_info(), Qwen4NativeFp8WeightInfo
                )
                # Exercise model-level transformation, including the composite
                # quant weight constructor used by the actual loader.
                info = weight._get_weight_info().to_quant_weight_info(
                    self.config.quant_config
                )
                self.assertEqual(len(info.layer_weights), self.config.num_layers)

    def test_quantization_preset_carries_the_complete_recipe(self):
        cfg = init_quant_config("QWEN4_FP8_NVFP4")
        self.assertEqual(cfg.model_recipe, QWEN4_FP8_NVFP4_RECIPE)
        self.assertEqual(cfg.activation_amax, 32.0)
        self.assertTrue(cfg.require_contiguous_experts)

    def test_storage_precision_survives_recipe_finalization_and_pricing(self):
        self.config._qwen4_fp8_source = True
        self.config.quantization = json.dumps(
            dict(
                method="modelopt_fp4",
                bits=4,
                group_size=16,
                is_quanted=False,
                model_recipe=QWEN4_FP8_NVFP4_RECIPE,
                dense_storage="source_bf16",
                mtp_dense_storage="source_bf16_shared_vocab",
            )
        )
        for _ in range(2):
            Qwen4Exp._configure_precision_recipe(self.config)
            self.assertEqual(self.config._qwen4_dense_storage, "source_bf16")
            self.assertEqual(self.config.dense_weight_dtype, "bf16")
            self.assertEqual(self.config.expert_weight_dtype, "fp4")
            self.assertEqual(
                self.config.quant_config.mtp_dense_storage, "source_bf16_shared_vocab"
            )

    def tearDown(self):
        self._temp_dir.cleanup()

    def test_full_recipe_rejects_partial_or_incompatible_fields(self):
        self.config._qwen4_fp8_source = True
        base = dict(
            method="modelopt_fp4",
            bits=4,
            group_size=16,
            is_quanted=False,
            model_recipe=QWEN4_FP8_NVFP4_RECIPE,
            activation_amax=32.0,
            source_fp8_block_size=128,
            require_contiguous_experts=True,
        )
        for changes in (
            dict(group_size=32),
            dict(is_quanted=True),
            dict(source_fp8_block_size=64),
            dict(activation_amax=16),
            dict(require_contiguous_experts=False),
            dict(mixed_attention=True),
            dict(dense_storage="bf16_from_fp8"),
            dict(mtp_dense_storage="bf16_from_fp8"),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.config.quantization = json.dumps(dict(base, **changes))
                Qwen4Exp._configure_precision_recipe(self.config)

    def test_quantized_checkpoint_keeps_string_fallback_compatibility(self):
        for quantization in ("not_a_preset", "FP8"):
            config = ModelConfig()
            config.model_type = "qwen3_moe"
            config.quantization = quantization
            quant = Fp8BlockWiseQuantConfig()
            with mock.patch(
                "rtp_llm.config.model_config.QuantizationConfig.load_from_ckpt",
                return_value=quant,
            ):
                config.init_precision_config(None, "BF16")
            self.assertIs(config.quant_config, quant)

    def test_recipe_disables_conflicting_fp32_head_for_both_storage_modes(self):
        for storage in ("fp8", "source_bf16"):
            config = ModelConfig()
            config._qwen4_fp8_source = True
            config.enable_fp32_lm_head = True
            config.quantization = json.dumps(
                dict(
                    method="modelopt_fp4",
                    bits=4,
                    group_size=16,
                    is_quanted=False,
                    model_recipe=QWEN4_FP8_NVFP4_RECIPE,
                    source_fp8_block_size=128,
                    dense_storage=storage,
                )
            )
            with self.assertLogs(level="WARNING"):
                Qwen4Exp._configure_precision_recipe(config)
            self.assertFalse(config.enable_fp32_lm_head)
            self.assertEqual(config._qwen4_dense_storage, storage)

    def test_invalid_checkpoint_gate_activation_fails_before_loading(self):
        with self.assertRaisesRegex(ValueError, "output gate activation"):
            Qwen4Exp._parse_extra_text_config(
                dict(hc_count=4, output_gate_type="gelu"), ModelConfig()
            )

    def test_qwen4_recipe_rejected_for_other_models(self):
        config = ModelConfig()
        config.model_type = "qwen3_moe"
        config.quantization = "QWEN4_FP8_NVFP4"
        with self.assertRaisesRegex(ValueError, "only valid for qwen4_exp"):
            config.init_precision_config(None, "BF16")

    def test_registration(self):
        self.assertIs(_model_factory["qwen4_exp"], Qwen4Exp)
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(
                {"architectures": ["Qwen4ExpForConditionalGeneration"]}
            ),
            "qwen4_exp",
        )
        self.assertIs(Qwen4Exp.get_weight_cls(), Qwen4ExpWeight)
        self.assertIs(get_multimodal_mixin_cls("qwen4_exp"), Qwen4ExpMixin)

    def test_checkpoint_config_mapping(self):
        config = self.config
        self.assertEqual(config.num_layers, _NUM_LAYERS)
        self.assertEqual(config.hidden_size, 2560)
        self.assertEqual(config.vocab_size, 248320)
        self.assertEqual(config.max_seq_len, 262144)
        self.assertFalse(config.tie_word_embeddings)
        self.assertEqual(config.attn_config.head_num, 24)
        self.assertEqual(config.attn_config.kv_head_num, 2)
        self.assertEqual(config.attn_config.size_per_head, 256)
        self.assertEqual(config.layernorm_eps, 1e-6)
        self.assertTrue(config.qk_norm)

        rope_config = self.config.attn_config.rope_config
        self.assertEqual(rope_config.style, RopeStyle.Mrope)
        self.assertEqual(rope_config.base, 10_000_000)
        self.assertEqual(self.config.partial_rotary_factor, 0.25)
        # partial rotary: 256 * 0.25 == 64, so mrope_section must sum to 32 pairs.
        self.assertEqual(rope_config.dim, 64)
        self.assertEqual(rope_config.index_factor, 3)
        self.assertEqual(
            [rope_config.mrope_dim1, rope_config.mrope_dim2, rope_config.mrope_dim3],
            [11, 11, 10],
        )
        self.assertTrue(rope_config.mrope_interleaved)
        self.assertEqual(self.config.mm_model_config.mm_position_ids_style, 2)

        self.assertEqual(config.expert_num, 512)
        self.assertEqual(config.moe_k, 10)
        self.assertEqual(config.moe_inter_size, 640)
        self.assertEqual(config.inter_size, 640)
        self.assertEqual(config.n_shared_experts, 1)
        self.assertEqual(config.moe_style, 2)
        # No decoder_sparse_step in the checkpoint config: every layer is MoE.
        self.assertEqual(list(config.moe_layer_index), list(range(_NUM_LAYERS)))

        linear_config = self.config.linear_attention_config
        self.assertEqual(linear_config.linear_num_key_heads, 16)
        self.assertEqual(linear_config.linear_num_value_heads, 48)
        self.assertEqual(linear_config.linear_key_head_dim, 128)
        self.assertEqual(linear_config.linear_value_head_dim, 128)
        self.assertEqual(linear_config.linear_conv_kernel_dim, 4)

        mm_config = self.config.mm_model_config
        self.assertTrue(mm_config.is_multimodal)
        self.assertTrue(mm_config.include_sep_tokens)
        self.assertEqual(
            [list(pair) for pair in mm_config.mm_sep_tokens], [[248053, 248054]]
        )
        self.assertEqual(
            self.config.mm_related_params.config["ckpt_path"], self._temp_dir.name
        )

        self.assertEqual(self.config.hc_mult, 4)
        self.assertEqual(
            self.config.getMtpInputHiddenSize(),
            self.config.hc_mult * self.config.hidden_size,
        )

    def test_linear_attn_norm_activation(self):
        # Upstream falls back to hidden_act when output_gate_type is unset
        # (this trimmed config has neither -> generic silu default).
        self.assertEqual(self.config.linear_attn_norm_activation, "silu")
        config_json = self._config()
        config_json["text_config"]["output_gate_type"] = "sigmoid"
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(config_json))
        config = Qwen4Exp.create_config(self._temp_dir.name)
        self.assertEqual(config.linear_attn_norm_activation, "sigmoid")

    def test_layer_types_drive_hybrid_topology(self):
        hybrid_config = self.config.hybrid_attention_config
        self.assertTrue(hybrid_config.enable_hybrid_attention)
        layer_types = list(hybrid_config.hybrid_attention_types)
        self.assertEqual(len(layer_types), _NUM_LAYERS)
        self.assertEqual(layer_types.count(HybridAttentionType.NONE), 12)
        self.assertEqual(layer_types.count(HybridAttentionType.LINEAR), 36)
        for idx, layer_type in enumerate(layer_types):
            expected = (
                HybridAttentionType.NONE
                if (idx + 1) % 4 == 0
                else HybridAttentionType.LINEAR
            )
            self.assertEqual(layer_type, expected, f"layer {idx}")

    def _weight(self, parallelism_config=None):
        weight = Qwen4ExpWeight(
            model_config=self.config,
            parallelism_config=parallelism_config or ParallelismConfig(),
            hw_kernel_config=HWKernelConfig(),
            kv_cache_config=KVCacheConfig(),
        )
        weight._process_meta({}, _CKPT_KEYS)
        return weight

    def test_prefix_is_detected_from_gated_residual_anchor(self):
        # The Qwen3.5 anchor (layers.0.input_layernorm.weight) does not exist here.
        self.assertEqual(self._weight().prefix, "model.language_model.")
        self.assertTrue(self._weight()._has_stacked_ckpt)

    def test_prefix_detection_rejects_a_checkpoint_without_the_anchor(self):
        weight = Qwen4ExpWeight(
            model_config=self.config,
            parallelism_config=ParallelismConfig(),
            hw_kernel_config=HWKernelConfig(),
            kv_cache_config=KVCacheConfig(),
        )

        with self.assertRaisesRegex(ValueError, "cannot determine prefix"):
            weight._process_meta({}, ["model.language_model.embed_tokens.weight"])

    def test_gated_residual_weights_cover_every_hc_tensor(self):
        weight = self._weight()

        info = weight._get_weight_info()

        global_keys = _ckpt_keys(info.weights)
        self.assertEqual(
            global_keys,
            {
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                "model.language_model.hyper_connection_mixer."
                "input_mix_weight_down.weight",
                "model.language_model.hyper_connection_mixer."
                "input_mix_weight_up.weight",
            },
        )

        self.assertEqual(len(info.layer_weights), _NUM_LAYERS)
        for layer_id in (0, 3):
            layer_keys = _ckpt_keys(info.layer_weights[layer_id])
            for module_name in ("attn_hyper_connection", "mlp_hyper_connection"):
                prefix = f"model.language_model.layers.{{i}}.{module_name}."
                for suffix in (
                    "hc_norm.weight",
                    "input_mix_weight_down.weight",
                    "input_mix_weight_up.weight",
                    "block_inject_weight.weight",
                ):
                    self.assertIn(prefix + suffix, layer_keys)

        parallelism = ParallelismConfig()
        parallelism.pp_size = parallelism.world_size = 2
        parallelism.pp_stage_layer_counts = [23, 25]
        for pp_rank, expected_keys in (
            (0, {"lm_head.weight", "model.language_model.embed_tokens.weight"}),
            (1, global_keys),
        ):
            with self.subTest(pp_rank=pp_rank):
                parallelism.pp_rank = parallelism.world_rank = pp_rank
                stage_weights = self._weight(parallelism)._create_global_weights()
                self.assertEqual(_ckpt_keys(stage_weights), expected_keys)

    def test_no_layer_norm_keys_are_requested(self):
        info = self._weight()._get_weight_info()

        requested = _ckpt_keys(info.weights)
        for layer in info.layer_weights:
            requested |= _ckpt_keys(layer)

        # These three exist in Qwen3.5 but not in this checkpoint; requesting any
        # of them would fail the load.
        for absent in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "model.language_model.norm.weight",
        ):
            self.assertFalse(
                [key for key in requested if key.endswith(absent)],
                f"mapping must not request {absent}",
            )

    def test_linear_and_full_attention_layers_use_the_right_branch(self):
        info = self._weight()._get_weight_info()

        linear_keys = _ckpt_keys(info.layer_weights[0])
        full_keys = _ckpt_keys(info.layer_weights[3])

        self.assertIn(
            "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",
            linear_keys,
        )
        self.assertNotIn(
            "model.language_model.layers.{i}.self_attn.q_proj.weight", linear_keys
        )
        self.assertIn(
            "model.language_model.layers.{i}.self_attn.q_proj.weight", full_keys
        )
        self.assertNotIn(
            "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", full_keys
        )

    @staticmethod
    def _config():
        config = qwen4_config(_NUM_LAYERS)
        config["text_config"].update(full_attention_interval=4, hc_lowrank=320)
        return config


class Qwen4RegistrationTest(unittest.TestCase):
    def test_qwen4_exp_lazy_renderer_registration(self):
        self.assertTrue(ensure_renderer_registered("qwen4_exp"))
        renderer_type = _renderer_factory["qwen4_exp"]
        self.assertEqual(renderer_type.__name__, "Qwen4Renderer")
        self.assertEqual(
            renderer_type.__module__, "rtp_llm.openai.renderers.qwen35_renderer"
        )

    def test_qwen4_exp_mtp_lazy_registration(self):
        self.assertEqual(
            _model_type_to_module["qwen4_exp_mtp"],
            "rtp_llm.models.qwen4_exp.qwen4_exp_mtp",
        )
        self.assertTrue(ensure_renderer_registered("qwen4_exp_mtp"))
        self.assertEqual(_renderer_factory["qwen4_exp_mtp"].__name__, "Qwen4Renderer")
        self.assertTrue(ensure_model_registered("qwen4_exp_mtp"))
        self.assertEqual(_model_factory["qwen4_exp_mtp"].__name__, "Qwen4ExpMTP")
        self.assertTrue(ensure_tokenizer_registered("qwen4_exp_mtp"))
        self.assertEqual(
            _tokenizer_factory["qwen4_exp_mtp"].__name__, "QWenV2Tokenizer"
        )


if __name__ == "__main__":
    unittest.main()
