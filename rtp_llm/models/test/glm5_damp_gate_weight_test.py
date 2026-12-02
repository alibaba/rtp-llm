import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_loader.attn_weight import MlaConfig
from rtp_llm.model_factory_register import ModelDict
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight, CompositeWeight
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.glm5 import (
    Glm5,
    Glm5Mtp,
    Glm5MtpWeight,
    Glm5Weight,
    Glm54Fp8KvBWeight,
    Glm54KvBAtomicWeight,
    _uses_glm54_fp8_kv_b,
)
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.glm5_layer_repeat import configure_glm5_layer_repeat
from rtp_llm.utils.model_weight import CkptWeightInfo, W, sp_id


class Glm5DampGateWeightTest(TestCase):
    def descriptors(self, loop_range=(26, 54), is_mtp=False):
        loader = Glm5Weight.__new__(Glm5Weight)
        loader.model_config = SimpleNamespace(
            _glm5_loop_layer_range=loop_range, is_mtp=is_mtp
        )
        loader._hidden_size = 4
        base_info = ModelWeightInfo(weights=[], layer_weights=[])
        with patch.object(DeepSeekV2Weight, "_get_weight_info", return_value=base_info):
            return {weight.name: weight for weight in loader._get_weight_info().weights}

    def test_loads_two_independent_gates_in_fp32_on_every_rank(self):
        descriptors = self.descriptors()
        self.assertEqual(
            set(descriptors), {W.glm5_loop_gate_norm, W.glm5_loop_gate_weight}
        )
        for name, key_suffix, shape in (
            (W.glm5_loop_gate_norm, "norm.weight", (4,)),
            (W.glm5_loop_gate_weight, "proj.weight", (1, 4)),
        ):
            with self.subTest(name=name):
                weight = descriptors[name]
                keys = [f"model.loop_damp_gates.{i}.{key_suffix}" for i in range(2)]
                tensors = {
                    key: torch.full(shape, i + 0.123, dtype=torch.float32)
                    for i, key in enumerate(keys)
                }
                source = Mock()
                source.load_tensor.side_effect = lambda key, dtype: [
                    tensors[key].to(dtype)
                ]
                loaded = weight._load_raw_tensor(
                    source, None, "cpu", SimpleNamespace(compute_dtype=torch.bfloat16)
                )[name]
                self.assertEqual(loaded.dtype, torch.float32)
                torch.testing.assert_close(
                    loaded, torch.stack([tensors[k] for k in keys])
                )
                self.assertIs(W.gpt_style_tp_strategy[name], sp_id)

    def test_rejects_missing_or_malformed_gate_weights(self):
        name = W.glm5_loop_gate_weight
        weight = self.descriptors()[name]
        tensors = {weight.weights[0].name: torch.zeros(1, 4)}
        source = Mock()
        source.load_tensor.side_effect = lambda key, dtype: [tensors[key].to(dtype)]
        config = SimpleNamespace(compute_dtype=torch.bfloat16)
        with self.assertLogs(level="ERROR"):
            with self.assertRaises(KeyError):
                weight._load_raw_tensor(source, None, "cpu", config)
        tensors[weight.weights[1].name] = torch.zeros(4)
        with self.assertLogs(level="ERROR"):
            with self.assertRaisesRegex(ValueError, "Damp Gate 2 expects shape"):
                weight._load_raw_tensor(source, None, "cpu", config)

    def test_normal_glm5_and_mtp_do_not_load_loop_gates(self):
        self.assertEqual(self.descriptors(loop_range=None), {})
        self.assertEqual(self.descriptors(is_mtp=True), {})


def _loop_text():
    return {
        "dtype": "bfloat16",
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 78,
        "max_position_embeddings": 1048576,
        "num_attention_heads": 64,
        "n_shared_experts": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 2.5,
        "vocab_size": 154880,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "index_topk_freq": 4,
        "num_nextn_predict_layers": 1,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "rope_scaling": {"rope_type": "default", "mrope_section": [8, 12, 12]},
    }


class Glm54AbsorbedKvBWeightTest(TestCase):
    def test_source_fp32_projection_bypasses_device_repacking_and_derives_kv(self):
        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        quant.glm54_source_fp32_linear = True
        attn = MlaConfig(
            head_num=2, nope_head_dim=192, v_head_dim=256,
            kv_lora_rank=512, use_mla=True,
        )
        config = SimpleNamespace(
            _glm_loop_checkpoint=True, quant_config=quant, attn_config=attn
        )
        self.assertTrue(_uses_glm54_fp8_kv_b(config, 1))
        with self.assertRaisesRegex(ValueError, "aligned TP"):
            _uses_glm54_fp8_kv_b(config, 2)

        descriptor = Glm54KvBAtomicWeight(
            W.mla_kv_b_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.kv_b_proj.weight")],
            config=attn,
        )
        projection = descriptor.create(descriptor, quant)
        values = (torch.arange(896 * 512).reshape(896, 512) % 13 - 6)
        weight = values.to(torch.float8_e4m3fn)
        scales = torch.arange(1, 29, dtype=torch.float32).reshape(7, 4) / 237
        with (
            patch.object(
                CompositeWeight,
                "_postprocess",
                return_value={W.mla_kv_b_w: weight, W.mla_kv_b_s: scales},
            ),
            patch(
                "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                side_effect=AssertionError("source scales must bypass DeepGEMM layout"),
            ),
        ):
            output = projection._postprocess(
                {}, "cpu", SimpleNamespace(compute_dtype=torch.bfloat16)
            )
        self.assertIs(output[W.mla_kv_b_w], weight)
        self.assertIs(output[W.mla_kv_b_s], scales)
        reference = (
            values.float().reshape(7, 128, 4, 128) * scales[:, None, :, None]
        ).reshape(2, 448, 512).bfloat16()
        torch.testing.assert_close(output[W.mla_kc], reference[:, :192], atol=0, rtol=0)
        torch.testing.assert_close(
            output[W.mla_vc], reference[:, 192:].transpose(1, 2), atol=0, rtol=0
        )

    def test_gates_postprocessed_projection_to_aligned_formal_fp8(self):
        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        config = SimpleNamespace(
            _glm_loop_checkpoint=True,
            quant_config=quant,
            attn_config=MlaConfig(
                head_num=64, nope_head_dim=192, v_head_dim=256,
                kv_lora_rank=512, use_mla=True,
            ),
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                return_value=True,
            ),
        ):
            for tp in (1, 4, 8, 32):
                self.assertTrue(_uses_glm54_fp8_kv_b(config, tp))
            self.assertFalse(_uses_glm54_fp8_kv_b(config, 64))
            config._glm_loop_checkpoint = False
            self.assertFalse(_uses_glm54_fp8_kv_b(config, 1))
            config._glm_loop_checkpoint = True
            config.quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
            self.assertFalse(_uses_glm54_fp8_kv_b(config, 1))

    def test_absorbs_local_head_weights_from_already_packed_final_projection(self):
        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        descriptor = Glm54KvBAtomicWeight(
            W.mla_kv_b_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.kv_b_proj.weight")],
            config=MlaConfig(
                head_num=8, nope_head_dim=192, v_head_dim=256,
                kv_lora_rank=512, use_mla=True,
            ),
        )
        projection = descriptor.create(descriptor, quant)
        self.assertIsInstance(projection, Glm54Fp8KvBWeight)
        # One local shard contains two heads. K/V splits cross scale tiles,
        # and the singleton packed scale axis has DeepGEMM's non-unit stride.
        heads, head_width, cols = 2, 448, 512
        row_count = heads * head_width
        values = (torch.arange(row_count * cols).reshape(row_count, cols) % 13 - 6)
        w_fp8 = values.to(torch.float8_e4m3fn)
        exp = torch.arange(28, dtype=torch.int32).reshape(7, 4) % 12 + 116
        packed_tiles = (
            exp[:, 0] | (exp[:, 1] << 8) | (exp[:, 2] << 16) | (exp[:, 3] << 24)
        )
        # Transposing the entire [1, N] storage records stride N on the last axis.
        packed = packed_tiles.repeat_interleave(128)[None].T
        self.assertEqual(packed.stride(), (1, row_count))
        with patch.object(
            PerBlockFp8Weight,
            "_postprocess",
            return_value={W.mla_kv_b_w: w_fp8, W.mla_kv_b_s: packed},
        ):
            output = projection._postprocess(
                {}, "cpu", SimpleNamespace(compute_dtype=torch.bfloat16)
            )
        self.assertIs(output[W.mla_kv_b_w], w_fp8)
        self.assertIs(output[W.mla_kv_b_s], packed)
        reference = values.float().reshape(7, 128, 4, 128)
        reference = (reference * torch.exp2(exp.float() - 127)[:, None, :, None])
        reference = reference.reshape(heads, head_width, cols).bfloat16()
        self.assertTrue(torch.equal(output[W.mla_kc], reference[:, :192]))
        self.assertTrue(torch.equal(output[W.mla_vc], reference[:, 192:].transpose(1, 2)))


class GlmLoopCheckpointTest(TestCase):
    def _config(self, cls, *, wrapper=None, **overrides):
        root = {
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
            "num_hidden_layers": 106,
            "text_config": {**_loop_text(), **overrides},
            **(wrapper or {}),
        }
        with TemporaryDirectory() as path:
            (Path(path) / "config.json").write_text(json.dumps(root))
            return cls._create_config(path)

    def test_wrapper_reads_physical_text_config_and_preserves_draft_offset(self):
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(
                {"architectures": ["GlmLoopForConditionalGeneration"]}
            ),
            "glm_5",
        )
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(
                {"architectures": ["GlmLoopForConditionalGenerationNextN"]}
            ),
            "glm_5_mtp",
        )
        config = self._config(Glm5)
        self.assertEqual(config.num_layers, 78)
        self.assertTrue(config._glm_loop_checkpoint)
        self.assertEqual(config.attn_config.rope_config.index_factor, 3)
        self.assertEqual(config.mm_model_config.mm_position_ids_style, 2)
        self.assertEqual(config.max_seq_len, 1048576)
        self.assertEqual(config.config_dtype, "bfloat16")
        self.assertEqual(config.expert_num, 256)
        self.assertTrue(config.has_moe_norm)
        self.assertEqual(config.scoring_func, 1)
        self.assertFalse(config.attn_config.rope_config.is_neox_style)
        self.assertFalse(config.attn_config.rope_config.indexer_is_neox_style)
        self.assertEqual(config.attn_config.rope_config.base, 1_000_000)
        config.model_type = "glm_5"
        configure_glm5_layer_repeat(config)
        self.assertEqual(config.num_layers, 106)
        self.assertEqual(config._glm5_layer_source_ids[54:82], tuple(range(26, 54)))
        self.assertEqual(config.indexer_types[26], "shared")
        self.assertEqual(config.indexer_types[82], "shared")
        self.assertEqual(config._glm5_loop_topk_snapshots, 8)
        draft = self._config(Glm5Mtp)
        self.assertEqual(draft.attn_config.rope_config.index_factor, 3)
        self.assertEqual(draft.mm_model_config.mm_position_ids_style, 2)
        self.assertEqual(draft.num_layers, 1)
        self.assertEqual(draft.mtp_layer_offset, 78)
        self.assertTrue(draft.is_mtp)
        self.assertFalse(draft._glm_loop_index_share_for_mtp_iteration)
        self.assertTrue(
            self._config(
                Glm5Mtp, index_share_for_mtp_iteration=True
            )._glm_loop_index_share_for_mtp_iteration
        )

    def test_nested_aliases_take_priority_over_wrapper_declarations(self):
        config = self._config(
            Glm5,
            wrapper={
                "torch_dtype": "float16",
                "num_experts": 64,
                "rope_parameters": {"rope_type": "yarn", "rope_theta": 5000},
            },
            num_experts=None,
            n_routed_experts=256,
            rope_scaling={
                "rope_type": "default",
                "rope_theta": 10000,
                "mrope_section": [8, 12, 12],
            },
        )
        self.assertEqual(config.config_dtype, "bfloat16")
        self.assertEqual(config.expert_num, 256)
        self.assertEqual(config.attn_config.rope_config.base, 10000)

    def test_conflicting_nested_and_wrapper_quantization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "quantization declarations disagree"):
            self._config(
                Glm5,
                wrapper={"quantization_config": {"quant_method": "awq"}},
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            )

    def test_rejects_out_of_contract_loop_layouts(self):
        for overrides, expected in (
            ({"loop_cycles": 3}, "loop_cycles=2"),
            ({"num_hidden_layers": 106}, "num_hidden_layers=78"),
            (
                {
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [1, 32],
                    }
                },
                "MXFP8",
            ),
            ({"mlp_layer_types": ["sparse", "dense"] * 39}, "dense prefix"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, expected):
                    self._config(Glm5, **overrides)
        with self.assertRaisesRegex(ValueError, "one physical NextN layer"):
            self._config(Glm5Mtp, num_nextn_predict_layers=2)

    def test_uses_native_gate_and_text_checkpoint_tensor_names(self):
        loader = Glm5Weight.__new__(Glm5Weight)
        loader.model_config = self._config(Glm5)
        loader._hidden_size = 4
        loader._num_layers = 78
        meta = {"model.language_model.layers.0.self_attn.q_a_proj.weight"}
        for cycle in range(2):
            for part in ("weight", "bias"):
                meta.add(f"loop_region_gate_1_{cycle}.{part}")
        loader._process_meta([], meta)
        self.assertTrue(loader.q_use_lora)
        base = ModelWeightInfo(
            weights=[
                AtomicWeight(W.embedding, [CkptWeightInfo("model.embed_tokens.weight")])
            ],
            layer_weights=[
                [
                    AtomicWeight(
                        W.pre_ln_gamma,
                        [CkptWeightInfo("model.layers.{i}.input_layernorm.weight")],
                    )
                ]
            ],
        )
        with patch.object(DeepSeekV2Weight, "_get_weight_info", return_value=base):
            loaded = loader._get_weight_info()
        g = {w.name: [t.name for t in w.weights] for w in loaded.weights}
        self.assertEqual(g[W.embedding], ["model.language_model.embed_tokens.weight"])
        self.assertEqual(
            g[W.glm5_loop_gate_weight],
            [f"loop_region_gate_1_{i}.weight" for i in range(2)],
        )
        self.assertEqual(
            g[W.glm5_loop_gate_bias], [f"loop_region_gate_1_{i}.bias" for i in range(2)]
        )
        self.assertEqual(
            loaded.layer_weights[0][0].weights[0].tensor_name(7),
            "model.language_model.layers.7.input_layernorm.weight",
        )
        with self.assertRaisesRegex(ValueError, "both damp gates"):
            loader._process_meta([], meta - {"loop_region_gate_1_1.bias"})

    def test_mixed_namespaces_keep_flat_gate_and_embedding_keys(self):
        loader = Glm5Weight.__new__(Glm5Weight)
        loader.model_config = self._config(Glm5)
        loader._hidden_size = 4
        loader._num_layers = 78
        meta = {
            "model.language_model.layers.0.self_attn.q_a_proj.weight",
            "model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
        }
        meta.update(
            f"model.loop_damp_gates.{i}.{part}"
            for i in range(2)
            for part in ("weight", "bias")
        )
        loader._process_meta([], meta)
        base = ModelWeightInfo(
            weights=[
                AtomicWeight(
                    W.embedding, [CkptWeightInfo("model.embed_tokens.weight")]
                ),
                AtomicWeight(W.final_ln_gamma, [CkptWeightInfo("model.norm.weight")]),
            ],
            layer_weights=[
                [
                    AtomicWeight(
                        W.pre_ln_gamma,
                        [CkptWeightInfo("model.layers.{i}.input_layernorm.weight")],
                    )
                ]
            ],
        )
        with patch.object(DeepSeekV2Weight, "_get_weight_info", return_value=base):
            info = loader._get_weight_info()
        mapping = {w.name: [t.name for t in w.weights] for w in info.weights}
        self.assertEqual(mapping[W.embedding], ["model.embed_tokens.weight"])
        self.assertEqual(
            mapping[W.final_ln_gamma], ["model.language_model.norm.weight"]
        )
        self.assertEqual(
            mapping[W.glm5_loop_gate_bias],
            [f"model.loop_damp_gates.{i}.bias" for i in range(2)],
        )
        self.assertEqual(
            info.layer_weights[0][0].weights[0].tensor_name(0),
            "model.language_model.layers.0.input_layernorm.weight",
        )

    def test_real_moe_descriptors_preserve_expert_id_placeholders(self):
        config = self._config(Glm5)
        config.model_type = "glm_5"
        configure_glm5_layer_repeat(config)
        parallelism = ParallelismConfig()
        parallelism.local_world_size = 1
        parallelism.world_size = 1
        loader = Glm5Weight(config, parallelism, HWKernelConfig(), KVCacheConfig())
        keys = {"model.language_model.layers.0.self_attn.q_a_proj.weight"}
        keys.update(
            f"loop_region_gate_1_{i}.{kind}"
            for i in range(2)
            for kind in ("weight", "bias")
        )
        loader._process_meta([], keys)
        info = loader._get_weight_info()
        self.assertEqual(len(info.layer_weights), 78)
        names = {
            desc.name
            for weight in info.layer_weights[3]
            for component in weight.get_components()
            for desc in getattr(component, "weights", ())
        }
        self.assertIn(
            "model.language_model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
            names,
        )

    def test_reads_weight_and_bias_from_an_actual_mock_safetensors_shard(self):
        loader = Glm5Weight.__new__(Glm5Weight)
        loader.model_config = self._config(Glm5)
        loader._hidden_size = 4
        loader._num_layers = 78
        payload = {
            "model.language_model.layers.0.self_attn.q_a_proj.weight": torch.ones(4, 4)
        }
        for cycle in range(2):
            payload[f"loop_region_gate_1_{cycle}.weight"] = torch.full(
                (1, 4), cycle + 1.0, dtype=torch.bfloat16
            )
            payload[f"loop_region_gate_1_{cycle}.bias"] = torch.full(
                (1,), -cycle - 0.25, dtype=torch.bfloat16
            )
        with TemporaryDirectory() as path:
            save_file(payload, str(Path(path) / "model.safetensors"))
            database = CkptDatabase(path)
            loader.process_meta_from_ckpt(database.pretrain_file_list)
            base = ModelWeightInfo(weights=[], layer_weights=[])
            with patch.object(DeepSeekV2Weight, "_get_weight_info", return_value=base):
                descriptors = loader._get_weight_info().weights
            source = DatabaseTensorSource(database)
            params = {}
            for descriptor in descriptors:
                params.update(
                    descriptor._load_raw_tensor(
                        source,
                        None,
                        "cpu",
                        SimpleNamespace(compute_dtype=torch.bfloat16),
                    )
                )

        self.assertEqual(set(params), {W.glm5_loop_gate_weight, W.glm5_loop_gate_bias})
        for name, kind in (
            (W.glm5_loop_gate_weight, "weight"),
            (W.glm5_loop_gate_bias, "bias"),
        ):
            torch.testing.assert_close(
                params[name],
                torch.stack(
                    [payload[f"loop_region_gate_1_{i}.{kind}"] for i in range(2)]
                ),
                rtol=0,
                atol=0,
            )

    def test_draft_reads_layer_78_from_the_same_nested_export(self):
        loader = Glm5MtpWeight.__new__(Glm5MtpWeight)
        loader.model_config = self._config(Glm5Mtp)
        loader._num_layers = 1
        loader._hidden_size = 4
        layer = AtomicWeight(
            W.pre_ln_gamma, [CkptWeightInfo("model.layers.{i}.input_layernorm.weight")]
        )
        with patch.object(
            Glm5MtpWeight, "_get_hf_layer_weight_info", return_value=[layer]
        ):
            info = loader._get_weight_info()
        self.assertEqual(
            info.layer_weights[0][0].weights[0].tensor_name(0),
            "model.language_model.layers.78.input_layernorm.weight",
        )
        mapping = {w.name: [t.name for t in w.weights] for w in info.weights}
        self.assertEqual(mapping[W.lm_head], ["lm_head.weight"])
        self.assertEqual(
            mapping[W.multi_tokens_predict_enorm],
            ["model.language_model.layers.78.enorm.weight"],
        )


if __name__ == "__main__":
    main()
