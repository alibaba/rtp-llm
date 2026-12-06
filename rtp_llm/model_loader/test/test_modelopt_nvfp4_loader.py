"""Unit tests for ModelOpt NVFP4 + hybrid Block-128 FP8 config and weight loading."""

import functools
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from typing import Dict, Optional
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import (
    FP8_BLOCK_ALGOS,
    Fp8BlockWiseQuantConfig,
    Fp8MxBlockWiseQuantConfig,
    ModelOptFp4Config,
    QuantizationConfig,
    quant_layer_context,
)
from rtp_llm.device.device_impl import GpuImpl
from rtp_llm.model_loader.attn_weight import (
    AttnAtomicWeight,
    AttnConfig,
    MlaAttnAtomicWeight,
    MlaConfig,
)
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    FfnWeight,
    MoeAtomicWeight,
    MoeConfig,
    MoeWeight,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
    _apply_mega_moe_fp4_wrappers,
)
from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (
    OnlineModelOptFp4HybridFp8AttnWeight,
    OnlineModelOptFp4MoeWeight,
    quantize_expert_to_nvfp4,
)
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.per_group_fp4_quant_weight import PerGroupFp4Weight
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource, TensorCollector
from rtp_llm.ops import HWKernelConfig, KVCacheConfig, ParallelismConfig
from rtp_llm.utils.ckpt_file_info import coerce_safetensor_dtype
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0_tranpose,
    get_sp_tensor_blocked,
    identity,
    merge_block_scale,
    mla_pad_scale,
    pad,
    sp_0_w13,
    stack_,
    stack_moe_w1,
    transpose,
    transpose_pad,
    transpose_slice_k,
    transpose_slice_v,
)


class _TestGpuDevice(GpuImpl):
    """Real GpuImpl subclass that skips CLI argument parsing in unit tests."""

    def __init__(self, forbid_static_fp4_prepare: bool = False):
        self._forbid_static_fp4_prepare = forbid_static_fp4_prepare

    def maybe_prepare_static_weights_for_fp4_moe(
        self,
        kernel_name: str,
        scale_name: str,
        kernel: torch.Tensor,
        scale: torch.Tensor,
        **kwargs,
    ):
        if self._forbid_static_fp4_prepare:
            raise AssertionError("MegaMoE NVFP4 must skip static FP4 MoE shuffle")
        return super().maybe_prepare_static_weights_for_fp4_moe(
            kernel_name, scale_name, kernel, scale, **kwargs
        )


class _DummyDeployWeightInfo(ModelDeployWeightInfo):
    def _get_weight_info(self):
        return ModelWeightInfo(weights=[], layer_weights=[])


class _FlatLayerDeployWeightInfo(ModelDeployWeightInfo):
    def __init__(self, shared_layer_weights, *args, **kwargs):
        self._shared_layer_weights = shared_layer_weights
        super().__init__(*args, **kwargs)

    def _get_weight_info(self):
        return ModelWeightInfo(weights=[], layer_weights=self._shared_layer_weights)


@contextmanager
def _temp_ckpt_database(tensors: Dict[str, torch.Tensor]):
    with tempfile.TemporaryDirectory() as tmpdir:
        save_file(tensors, os.path.join(tmpdir, "model.safetensors"))
        database = CkptDatabase(tmpdir)
        try:
            yield database
        finally:
            for ckpt_file in database.pretrain_file_list:
                ckpt_file.close_safetensor_handle()


class ModelOptNvfp4LoaderTest(unittest.TestCase):
    def _make_load_cfg(
        self,
        database: CkptDatabase,
        *,
        tp_size: int = 4,
        tp_rank: int = 1,
        ep_size: int = 2,
        ep_rank: int = 1,
        ffn_tp_size: int = 1,
        ffn_tp_rank: int = 0,
        phy2log: Optional[list[list[int]]] = None,
        forbid_static_fp4_prepare: bool = False,
    ) -> LoadConfig:
        return LoadConfig(
            database=database,
            num_layers=1,
            hidden_size=512,
            head_num=4,
            head_num_kv=4,
            size_per_head=128,
            moe_pure_tp_mode=False,
            align_size=tp_size * 128,
            moe_align_size=16,
            moe_layer_index=[0],
            moe_n_group=1,
            expert_num=4,
            enable_eplb=phy2log is not None,
            phy_exp_num=4,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            dp_size=1,
            dp_rank=0,
            lm_head_tp_size=tp_size,
            lm_head_tp_rank=tp_rank,
            ffn_tp_size=ffn_tp_size,
            ffn_tp_rank=ffn_tp_rank,
            num_nodes=1,
            bit=4,
            compute_dtype=torch.bfloat16,
            phy2log=phy2log,
            exported_device=_TestGpuDevice(
                forbid_static_fp4_prepare=forbid_static_fp4_prepare
            ),
        )

    def test_hf_quant_config_mixed_precision_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump({"architectures": ["GlmMoeDsaForCausalLM"]}, f)
            with open(os.path.join(ckpt_dir, "hf_quant_config.json"), "w") as f:
                json.dump(
                    {
                        "producer": {"name": "modelopt"},
                        "scale_fmt": "UE8M0",
                        "quantization": {
                            "quant_algo": "MIXED_PRECISION",
                            "scale_fmt": None,
                            "exclude_modules": ["*weights_proj*"],
                            "quantized_layers": {
                                "model.layers.3.self_attn.o_proj": {
                                    "quant_algo": "FP8_PER_BLOCK"
                                },
                                "model.layers.3.mlp.shared_experts.down_proj": {
                                    "quant_algo": "FP8_BLOCK_SCALES"
                                },
                                "model.layers.3.mlp.experts": {"quant_algo": "NVFP4"},
                            },
                        },
                    },
                    f,
                )
            qcfg = QuantizationConfig.load_from_ckpt(ckpt_dir)

        self.assertIsInstance(qcfg, ModelOptFp4Config)
        self.assertTrue(qcfg.is_quanted())
        self.assertEqual(qcfg.hybrid_attn_quant_method, "FP8_PER_BLOCK")
        self.assertEqual(qcfg.scale_fmt, "ue8m0")
        self.assertEqual(qcfg.checkpoint_scale_suffix, ".weight_scale")

        cfg4 = AttnConfig(head_num=4, size_per_head=32)
        attn_w = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.o_proj.weight", identity)],
            identity,
            config=cfg4,
        )
        excluded_w = AttnAtomicWeight(
            W.attn_o_w,
            [
                CkptWeightInfo(
                    "model.layers.{i}.self_attn.indexer.weights_proj.weight", identity
                )
            ],
            identity,
            config=cfg4,
        )
        moe_w = MoeAtomicWeight(
            W.moe_w2,
            [
                CkptWeightInfo(
                    "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                    identity,
                )
            ],
            stack_,
            config=MoeConfig(expert_num=2),
        )

        with quant_layer_context(3):
            self.assertTrue(qcfg.is_module_quantized(attn_w, FP8_BLOCK_ALGOS))
            self.assertFalse(qcfg.is_module_quantized(attn_w, {"NVFP4"}))
            self.assertFalse(qcfg.is_module_quantized(excluded_w, FP8_BLOCK_ALGOS))
            self.assertTrue(qcfg.is_module_quantized(moe_w, {"NVFP4"}))
            self.assertFalse(qcfg.is_module_quantized(moe_w, FP8_BLOCK_ALGOS))
        with quant_layer_context(0):
            self.assertFalse(qcfg.is_module_quantized(attn_w, FP8_BLOCK_ALGOS))

    def test_mixed_precision_rejects_per_tensor_fp8_and_conflicting_scale_fmt(
        self,
    ) -> None:
        # Per-tensor "FP8" must not be misclassified as 128x128 block-wise FP8.
        self.assertNotIn("FP8", FP8_BLOCK_ALGOS)
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quantization": {
                                "quant_algo": "MIXED_PRECISION",
                                "quantized_layers": {
                                    "model.layers.0.self_attn.o_proj": {
                                        "quant_algo": "FP8"
                                    },
                                    "model.layers.0.mlp.experts": {
                                        "quant_algo": "NVFP4"
                                    },
                                },
                            },
                        }
                    },
                    f,
                )
            with self.assertRaisesRegex(ValueError, "FP8"):
                QuantizationConfig.load_from_ckpt(ckpt_dir)

        # Conflicting per-layer scale_fmt values must fail fast.
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quantization": {
                                "quant_algo": "MIXED_PRECISION",
                                "quantized_layers": {
                                    "model.layers.0.self_attn.o_proj": {
                                        "quant_algo": "FP8_PER_BLOCK",
                                        "scale_fmt": "UE8M0",
                                    },
                                    "model.layers.1.self_attn.o_proj": {
                                        "quant_algo": "FP8_PER_BLOCK",
                                        "scale_fmt": "float32",
                                    },
                                    "model.layers.0.mlp.experts": {
                                        "quant_algo": "NVFP4"
                                    },
                                },
                            },
                        }
                    },
                    f,
                )
            with self.assertRaisesRegex(ValueError, "disagree on scale_fmt"):
                QuantizationConfig.load_from_ckpt(ckpt_dir)

        # Routed experts cannot be assigned FP8_PER_BLOCK in MIXED_PRECISION+NVFP4.
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quantization": {
                                "quant_algo": "MIXED_PRECISION",
                                "quantized_layers": {
                                    "model.layers.0.mlp.experts": {
                                        "quant_algo": "FP8_PER_BLOCK"
                                    },
                                    "model.layers.1.mlp.experts": {
                                        "quant_algo": "NVFP4"
                                    },
                                },
                            },
                        }
                    },
                    f,
                )
            with self.assertRaisesRegex(ValueError, "FP8 block-wise on routed expert"):
                QuantizationConfig.load_from_ckpt(ckpt_dir)

        # MXFP8 branch must preserve top-level quant_config ignore and merge with exclude_modules.
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "ignore": ["lm_head"],
                            "quantization": {
                                "quant_algo": "MXFP8",
                                "exclude_modules": ["*weights_proj*"],
                            },
                        }
                    },
                    f,
                )
            qcfg_mx = QuantizationConfig.load_from_ckpt(ckpt_dir)
        self.assertIsInstance(qcfg_mx, Fp8MxBlockWiseQuantConfig)
        self.assertEqual(qcfg_mx.exclude_modules, {"lm_head", "*weights_proj*"})

    def test_config_json_pure_nvfp4_and_legacy_group0_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as ckpt_dir:
            with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "ignore": ["lm_head"],
                            "config_groups": {
                                "group_0": {
                                    "targets": ["Linear"],
                                    "weights": {
                                        "type": "float",
                                        "num_bits": 4,
                                        "group_size": 16,
                                    },
                                    "input_activations": {
                                        "type": "float",
                                        "num_bits": 4,
                                    },
                                },
                            },
                        }
                    },
                    f,
                )
            qcfg_grp = QuantizationConfig.load_from_ckpt(ckpt_dir)

        self.assertIsInstance(qcfg_grp, ModelOptFp4Config)
        self.assertIsNone(qcfg_grp.hybrid_attn_quant_method)
        self.assertEqual(qcfg_grp.exclude_modules, {"lm_head"})

        with tempfile.TemporaryDirectory() as ckpt_dir_bad:
            with open(os.path.join(ckpt_dir_bad, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "config_groups": {
                                "group_0": {
                                    "weights": {
                                        "type": "float",
                                        "num_bits": 8,
                                        "group_size": 128,
                                    },
                                },
                                "group_1": {
                                    "weights": {
                                        "type": "float",
                                        "num_bits": 4,
                                        "group_size": 16,
                                    },
                                    "input_activations": {
                                        "type": "float",
                                        "num_bits": 4,
                                    },
                                },
                            },
                        }
                    },
                    f,
                )
            with self.assertRaisesRegex(ValueError, "Unsupported ModelOpt"):
                QuantizationConfig.load_from_ckpt(ckpt_dir_bad)

        with tempfile.TemporaryDirectory() as ckpt_dir2:
            with open(os.path.join(ckpt_dir2, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                        }
                    },
                    f,
                )
            qcfg_pure = QuantizationConfig.load_from_ckpt(ckpt_dir2)

        self.assertIsInstance(qcfg_pure, ModelOptFp4Config)
        self.assertIsNone(qcfg_pure.hybrid_attn_quant_method)
        self.assertFalse(qcfg_pure.is_hybrid_fp8_per_block())

    def test_safetensor_ue8m0_loading_via_database_and_collector(self) -> None:
        raw_ue8m0 = torch.tensor([[125, 127, 130]], dtype=torch.uint8)
        with _temp_ckpt_database({"scale": raw_ue8m0}) as database:
            source = DatabaseTensorSource(database)
            loaded = source.load_tensor("scale", torch.float8_e8m0fnu)[0]
            self.assertEqual(loaded.dtype, torch.float8_e8m0fnu)
            torch.testing.assert_close(
                loaded.float(), torch.tensor([[0.25, 1.0, 8.0]]), rtol=0, atol=0
            )

            collector = TensorCollector({"scale"}, database=database)
            collector.store_tensor("scale", raw_ue8m0)
            collected = collector.load_tensor("scale", torch.float8_e8m0fnu)[0]
            self.assertEqual(collected.dtype, torch.float8_e8m0fnu)
            torch.testing.assert_close(
                collected.float(), torch.tensor([[0.25, 1.0, 8.0]]), rtol=0, atol=0
            )

        with self.assertRaisesRegex(ValueError, "float8_e8m0fnu"):
            coerce_safetensor_dtype(
                torch.ones((2, 2), dtype=torch.float32), torch.float8_e8m0fnu
            )

    def test_align_size_uses_tp_size_across_quant_configs(self) -> None:
        p_cfg = ParallelismConfig()
        p_cfg.tp_size = 4
        p_cfg.ffn_tp_size = 1

        # Hybrid ModelOptFp4Config uses dense block size 128 * tp_size (512).
        m_hybrid = ModelConfig()
        m_hybrid.quant_config = ModelOptFp4Config(
            bits=4, group_size=16, is_quanted=True, hybrid_attn_quant_method="FP8_PER_BLOCK"
        )
        m_hybrid.quant_algo.setQuantAlgo("modelopt_fp4", 4, 16)
        deploy_hybrid = _DummyDeployWeightInfo(
            m_hybrid, p_cfg, HWKernelConfig(), KVCacheConfig()
        )
        self.assertEqual(deploy_hybrid._align_size, 4 * 128)
        self.assertEqual(deploy_hybrid._moe_align_size, 16)

        # Pure group-16 FP4 keeps tp_size * 16 (64), unaffected by ffn_tp_size=1.
        m_pure = ModelConfig()
        m_pure.quant_config = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        m_pure.quant_algo.setQuantAlgo("modelopt_fp4", 4, 16)
        deploy_pure = _DummyDeployWeightInfo(
            m_pure, p_cfg, HWKernelConfig(), KVCacheConfig()
        )
        self.assertEqual(deploy_pure._align_size, 4 * 16)

    def test_flat_layer_weights_quantize_per_layer_without_mutating_shared_descriptors(
        self,
    ) -> None:
        attn_o = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.o_proj.weight", identity)],
            identity,
            config=AttnConfig(head_num=4, size_per_head=128),
        )
        moe_cfg = MoeConfig(expert_num=4, align_size=16)
        routed_moe = MoeWeight(
            sub_weights=[
                MoeAtomicWeight(
                    W.moe_w1,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight",
                            identity,
                        ),
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                            identity,
                        ),
                    ],
                    stack_moe_w1,
                    config=moe_cfg,
                ),
                MoeAtomicWeight(
                    W.moe_w2,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                ),
            ],
            config=moe_cfg,
        )
        model_cfg = ModelConfig()
        model_cfg.num_layers = 4
        model_cfg.quant_config = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            scale_fmt="ue8m0",
            quantized_layers={
                "model.layers.2.self_attn.o_proj": {"quant_algo": "FP8_PER_BLOCK"},
                "model.layers.2.mlp.experts": {"quant_algo": "NVFP4"},
            },
        )
        model_cfg.quant_algo.setQuantAlgo("modelopt_fp4", 4, 16)
        deploy = _FlatLayerDeployWeightInfo(
            [attn_o, routed_moe],
            model_cfg,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MOE_STRATEGY", None)
            weight_info = deploy.get_weight_info()

        self.assertEqual(len(weight_info.layer_weights), 4)
        for layer_idx in (0, 1, 3):
            layer_attn, layer_moe = weight_info.layer_weights[layer_idx]
            self.assertIs(type(layer_attn), AttnAtomicWeight)
            self.assertIs(type(layer_moe.sub_weights[W.moe_w1]), MoeAtomicWeight)
            self.assertIs(type(layer_moe.sub_weights[W.moe_w2]), MoeAtomicWeight)

        layer2_attn, layer2_moe = weight_info.layer_weights[2]
        self.assertIsInstance(layer2_attn, PerBlockFp8Weight)
        self.assertIsInstance(layer2_moe.sub_weights[W.moe_w1], PerGroupFp4Weight)
        self.assertIsInstance(layer2_moe.sub_weights[W.moe_w2], PerGroupFp4Weight)

        # Shared source descriptors must never be mutated with .layer_id.
        self.assertFalse(hasattr(attn_o, "layer_id"))
        for comp in routed_moe.get_components():
            self.assertFalse(hasattr(comp, "layer_id"))

    def test_mixed_attention_rejects_hybrid_fp8_per_block(self) -> None:
        with self.assertRaisesRegex(ValueError, "mixed_attention"):
            ModelOptFp4Config(
                bits=4,
                group_size=16,
                is_quanted=True,
                mixed_attention=True,
                hybrid_attn_quant_method="FP8_PER_BLOCK",
            )

    def test_partial_fused_weight_quantization_fails_fast(self) -> None:
        mla_cfg = MlaConfig(
            head_num=4,
            nope_head_dim=64,
            rope_head_dim=64,
            kv_lora_rank=256,
            v_head_dim=64,
            use_mla=True,
            q_use_lora=True,
        )
        fused_qk = MlaAttnAtomicWeight(
            W.mla_fusedqkrope_w,
            [
                CkptWeightInfo("model.layers.{i}.self_attn.q_a_proj.weight", identity),
                CkptWeightInfo(
                    "model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight", identity
                ),
            ],
            concat_0_tranpose,
            config=mla_cfg,
        )
        qcfg_partial_mla = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            quantized_layers={
                "model.layers.0.self_attn.q_a_proj": {"quant_algo": "FP8_PER_BLOCK"}
            },
        )
        with self.assertRaisesRegex(ValueError, "Partially quantized fused weight"):
            ModelWeightInfo(weights=[], layer_weights=[[fused_qk]]).to_quant_weight_info(
                qcfg_partial_mla
            )

        ffn_w13 = FfnAtomicWeight(
            W.ffn_w13,
            [
                CkptWeightInfo(
                    "model.layers.{i}.mlp.shared_experts.gate_proj.weight", identity
                ),
                CkptWeightInfo(
                    "model.layers.{i}.mlp.shared_experts.up_proj.weight", identity
                ),
            ],
            identity,
            config=FfnConfig(is_gated_activation=True, align_size=128),
        )
        qcfg_partial_ffn = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            exclude_modules=["*gate_proj*"],
        )
        with self.assertRaisesRegex(ValueError, "Partially quantized fused weight"):
            ModelWeightInfo(weights=[], layer_weights=[[ffn_w13]]).to_quant_weight_info(
                qcfg_partial_ffn
            )

        moe_w1 = MoeAtomicWeight(
            W.moe_w1,
            [
                CkptWeightInfo(
                    "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight", identity
                ),
                CkptWeightInfo(
                    "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                    identity,
                ),
            ],
            stack_moe_w1,
            config=MoeConfig(expert_num=2, align_size=16),
        )
        with self.assertRaisesRegex(ValueError, "Partially quantized fused weight"):
            ModelWeightInfo(weights=[], layer_weights=[[moe_w1]]).to_quant_weight_info(
                qcfg_partial_ffn
            )

    def _build_hybrid_quant_weight_info(self):
        qcfg = ModelOptFp4Config.from_config(
            {
                "bits": 4,
                "method": ModelOptFp4Config.get_method(),
                "group_size": 16,
                "is_quanted": True,
                "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                "scale_fmt": "ue8m0",
                "exclude_modules": ["model.layers.1.self_attn.o_proj*"],
            }
        )
        attn_o = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.o_proj.weight", identity)],
            identity,
            config=AttnConfig(head_num=4, size_per_head=128),
        )
        attn_o_excluded = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.o_proj.weight", identity)],
            identity,
            config=AttnConfig(head_num=4, size_per_head=128),
        )
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=4 * 128)
        shared_ffn = FfnWeight(
            sub_weights=[
                FfnAtomicWeight(
                    W.ffn_w1,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.gate_proj.weight",
                            identity,
                        )
                    ],
                    identity,
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w3,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.up_proj.weight",
                            identity,
                        )
                    ],
                    identity,
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w2,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.down_proj.weight",
                            identity,
                        )
                    ],
                    identity,
                    config=ffn_cfg,
                ),
            ],
            config=ffn_cfg,
        )
        moe_cfg = MoeConfig(expert_num=4, align_size=16)
        routed_moe = MoeWeight(
            sub_weights=[
                MoeAtomicWeight(
                    W.moe_w1,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight",
                            identity,
                        ),
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                            identity,
                        ),
                    ],
                    stack_moe_w1,
                    config=moe_cfg,
                ),
                MoeAtomicWeight(
                    W.moe_w2,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                            identity,
                        )
                    ],
                    stack_,
                    config=moe_cfg,
                ),
            ],
            config=moe_cfg,
        )
        raw_info = ModelWeightInfo(
            weights=[],
            layer_weights=[[attn_o, shared_ffn, routed_moe], [attn_o_excluded]],
        )
        quant_layers = raw_info.to_quant_weight_info(qcfg).layer_weights
        return (
            quant_layers[0][0],
            quant_layers[1][0],
            quant_layers[0][1],
            quant_layers[0][2],
        )

    def test_hybrid_fp8_attn_and_ffn_tp_sharding(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MOE_STRATEGY", None)
            q_attn, q_excluded, q_ffn, _ = self._build_hybrid_quant_weight_info()

        self.assertIsInstance(q_attn, PerBlockFp8Weight)
        self.assertIs(type(q_excluded), AttnAtomicWeight)
        self.assertIsInstance(q_ffn.sub_weights[W.ffn_w13], PerBlockFp8Weight)
        self.assertIsInstance(q_ffn.sub_weights[W.ffn_w2], PerBlockFp8Weight)

        tensors = {
            "model.layers.0.self_attn.o_proj.weight": torch.ones(
                (512, 512), dtype=torch.float8_e4m3fn
            ),
            "model.layers.0.self_attn.o_proj.weight_scale": torch.full(
                (4, 4), 126, dtype=torch.uint8
            ),
            "model.layers.0.mlp.shared_experts.gate_proj.weight": torch.ones(
                (512, 512), dtype=torch.float8_e4m3fn
            ),
            "model.layers.0.mlp.shared_experts.gate_proj.weight_scale": torch.full(
                (4, 4), 125, dtype=torch.uint8
            ),
            "model.layers.0.mlp.shared_experts.up_proj.weight": torch.full(
                (512, 512), 2.0
            ).to(torch.float8_e4m3fn),
            "model.layers.0.mlp.shared_experts.up_proj.weight_scale": torch.full(
                (4, 4), 128, dtype=torch.uint8
            ),
            "model.layers.0.mlp.shared_experts.down_proj.weight": torch.ones(
                (512, 512), dtype=torch.float8_e4m3fn
            ),
            "model.layers.0.mlp.shared_experts.down_proj.weight_scale": torch.full(
                (4, 4), 127, dtype=torch.uint8
            ),
        }
        with _temp_ckpt_database(tensors) as database:
            load_cfg = self._make_load_cfg(database)
            sources = (
                DatabaseTensorSource(database),
                TensorCollector(set(tensors.keys()), database=database),
            )
            for k, v in tensors.items():
                sources[1].store_tensor(k, v)

            with (
                patch(
                    "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                    return_value=True,
                ),
                patch(
                    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel._transform_scale_ue8m0",
                    side_effect=lambda sf, mn: sf.float(),
                ),
                patch(
                    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel.requant_weight_ue8m0",
                    side_effect=AssertionError("UE8M0 scales must not requantize"),
                ),
            ):
                for source in sources:
                    loaded_attn = q_attn.load(source, 0, "cpu", load_cfg)
                    loaded_ffn = q_ffn.load(source, 0, "cpu", load_cfg)

                    # Attention shards by tp_size=4; shared FFN shards by ffn_tp_size=1.
                    self.assertEqual(tuple(loaded_attn[W.attn_o_w].shape), (512, 128))
                    self.assertEqual(tuple(loaded_ffn[W.ffn_w13].shape), (1024, 512))
                    self.assertEqual(tuple(loaded_ffn[W.ffn_w2].shape), (512, 512))
                    torch.testing.assert_close(
                        loaded_ffn[W.ffn_s13][:4],
                        torch.full((4, 4), 0.25, dtype=torch.float32),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        loaded_ffn[W.ffn_s13][4:],
                        torch.full((4, 4), 2.0, dtype=torch.float32),
                        rtol=0,
                        atol=0,
                    )

    def test_hybrid_fp8_mla_kc_vc_ue8m0_safetensors_decoding(self) -> None:
        qcfg = ModelOptFp4Config.from_config(
            {
                "bits": 4,
                "method": ModelOptFp4Config.get_method(),
                "group_size": 16,
                "is_quanted": True,
                "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                "scale_fmt": "ue8m0",
            }
        )
        head_num, nope_dim, v_dim, lora_rank = 4, 64, 64, 256
        mla_cfg = MlaConfig(
            head_num=head_num,
            nope_head_dim=nope_dim,
            rope_head_dim=64,
            kv_lora_rank=lora_rank,
            v_head_dim=v_dim,
            use_mla=True,
            q_use_lora=True,
        )
        ckpt_key = "model.layers.{i}.self_attn.kv_b_proj.weight"
        raw_kc = MlaAttnAtomicWeight(
            W.mla_kc,
            [CkptWeightInfo(ckpt_key, identity)],
            functools.partial(
                transpose_slice_k,
                head_num=head_num,
                nope_head_dim=nope_dim,
                v_head_dim=v_dim,
                lora_rank=lora_rank,
            ),
            config=mla_cfg,
        )
        raw_vc = MlaAttnAtomicWeight(
            W.mla_vc,
            [CkptWeightInfo(ckpt_key, identity)],
            functools.partial(
                transpose_slice_v,
                head_num=head_num,
                nope_head_dim=nope_dim,
                v_head_dim=v_dim,
                lora_rank=lora_rank,
            ),
            config=mla_cfg,
        )
        q_kc, q_vc = (
            ModelWeightInfo(weights=[], layer_weights=[[raw_kc, raw_vc]])
            .to_quant_weight_info(qcfg)
            .layer_weights[0]
        )
        self.assertIsInstance(q_kc, PerBlockFp8Weight)
        self.assertIsInstance(q_vc, PerBlockFp8Weight)

        gen = torch.Generator().manual_seed(2026)
        w_fp8 = torch.randn(
            (head_num * (nope_dim + v_dim), lora_rank), generator=gen
        ).to(torch.float8_e4m3fn)
        # Biased UE8M0 exponents stored as U8 in safetensors (120 -> 2^-7 = 0.0078125).
        exp_u8 = torch.tensor(
            [[120, 125], [121, 126], [128, 129], [124, 130]], dtype=torch.uint8
        )
        scale_f32 = (
            torch.exp2(exp_u8.float() - 127.0)
            .repeat_interleave(128, dim=0)
            .repeat_interleave(128, dim=1)
        )
        dequant_ref = w_fp8.float() * scale_f32
        expected_kc_full = transpose_slice_k(
            [dequant_ref], head_num, nope_dim, v_dim, lora_rank
        ).to(torch.bfloat16)
        expected_vc_full = transpose_slice_v(
            [dequant_ref], head_num, nope_dim, v_dim, lora_rank
        ).to(torch.bfloat16)

        tensors = {
            "model.layers.0.self_attn.kv_b_proj.weight": w_fp8,
            "model.layers.0.self_attn.kv_b_proj.weight_scale": exp_u8,
        }
        with _temp_ckpt_database(tensors) as database:
            load_cfg = self._make_load_cfg(database, tp_rank=0)
            file_source = DatabaseTensorSource(database)
            collector = TensorCollector(set(tensors.keys()), database=database)
            for k, v in tensors.items():
                collector.store_tensor(k, v)

            with patch(
                "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                return_value=True,
            ):
                for source in (file_source, collector):
                    loaded_kc = q_kc.load(source, 0, "cpu", load_cfg)[W.mla_kc]
                    loaded_vc = q_vc.load(source, 0, "cpu", load_cfg)[W.mla_vc]
                    self.assertEqual(loaded_kc.dtype, torch.bfloat16)
                    self.assertEqual(loaded_vc.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(loaded_kc, expected_kc_full[0:1]))
                    self.assertTrue(torch.equal(loaded_vc, expected_vc_full[0:1]))

            # Mismatched float32 scale when scale_fmt="ue8m0" must fail fast on W.mla_kc too.
            bad_collector = TensorCollector(set(tensors.keys()), database=database)
            bad_collector.store_tensor("model.layers.0.self_attn.kv_b_proj.weight", w_fp8)
            bad_collector.store_tensor(
                "model.layers.0.self_attn.kv_b_proj.weight_scale",
                torch.ones((4, 2), dtype=torch.float32),
            )
            with self.assertRaisesRegex(ValueError, "float8_e8m0fnu"):
                q_kc._load_raw_tensor(bad_collector, 0, "cpu", load_cfg)

    def test_nvfp4_routed_expert_dual_global_scales_loading_and_strategy_checks(
        self,
    ) -> None:
        for strategy in ("mega_moe", "mega_moe_se"):
            with (
                self.subTest(strategy=strategy),
                patch.dict(os.environ, {"MOE_STRATEGY": strategy}),
            ):
                _, _, _, q_moe = self._build_hybrid_quant_weight_info()
                self.assertIsInstance(q_moe.sub_weights[W.moe_w1], PerGroupFp4Weight)
                self.assertTrue(q_moe.sub_weights[W.moe_w1]._is_mega_moe)
                self.assertIsNone(q_moe.sub_weights[W.moe_w1].input_scale)

                tensors = {}
                for e in (3, 1):
                    for j, p in enumerate(("up_proj", "gate_proj", "down_proj")):
                        base = f"model.layers.0.mlp.experts.{e}.{p}"
                        tensors[base + ".weight"] = torch.full(
                            (16, 32), 0x20 + e * 4 + j, dtype=torch.uint8
                        )
                        tensors[base + ".weight_scale"] = torch.full(
                            (16, 4), 0.5 + j, dtype=torch.float8_e4m3fn
                        )
                        gsf_val = 0.0125 * (e + 1) * (j + 1)
                        tensors[base + ".weight_scale_2"] = (
                            torch.tensor([gsf_val], dtype=torch.float32)
                            if strategy == "mega_moe_se"
                            else torch.tensor(gsf_val, dtype=torch.float32)
                        )
                with _temp_ckpt_database(tensors) as database:
                    load_cfg = self._make_load_cfg(
                        database,
                        ep_size=2,
                        ep_rank=1,
                        phy2log=[[0, 2, 3, 1]],
                        forbid_static_fp4_prepare=True,
                    )
                    loaded_moe = q_moe.load(
                        DatabaseTensorSource(database), 0, "cpu", load_cfg
                    )

                # Selected experts are [3, 1]; W1 rows stay [up | gate] per expert,
                # matching the [E, 2] global scales below.
                expected_w1 = torch.stack(
                    [
                        torch.cat(
                            [
                                torch.full((16, 32), 0x20 + e * 4 + j, dtype=torch.uint8)
                                for j in (0, 1)
                            ]
                        )
                        for e in (3, 1)
                    ]
                )
                torch.testing.assert_close(
                    loaded_moe[W.moe_w1], expected_w1, rtol=0, atol=0
                )
                expected_s1 = torch.cat(
                    [torch.full((2, 16, 4), 0.5), torch.full((2, 16, 4), 1.5)], dim=1
                )
                torch.testing.assert_close(
                    loaded_moe[W.moe_s1].float(), expected_s1, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    loaded_moe[W.moe_w2],
                    torch.stack(
                        [
                            torch.full((16, 32), 0x20 + e * 4 + 2, dtype=torch.uint8)
                            for e in (3, 1)
                        ]
                    ),
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(loaded_moe[W.moe_s1].dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(loaded_moe[W.moe_w1_s2].shape), (2, 2))
                torch.testing.assert_close(
                    loaded_moe[W.moe_w1_s2],
                    torch.tensor([[0.05, 0.10], [0.025, 0.05]], dtype=torch.float32),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    loaded_moe[W.moe_w2_s2].reshape(-1),
                    torch.tensor([0.15, 0.075], dtype=torch.float32),
                    rtol=0,
                    atol=0,
                )

        # Unsupported MegaMoE/GC-MoE strategies must fail fast on NVFP4.
        for bad_strategy in (
            "mega_moe_fp8",
            "mega_moe_fp8_se",
            "mega_moe_fused",
            "gc_moe",
            "gc_moe_se",
        ):
            with (
                self.subTest(bad_strategy=bad_strategy),
                patch.dict(os.environ, {"MOE_STRATEGY": bad_strategy}),
                self.assertRaisesRegex(ValueError, "MOE_STRATEGY"),
            ):
                self._build_hybrid_quant_weight_info()

        # Pure NVFP4 supports mega_moe, but rejects mega_moe_se (no FP8 shared expert).
        pure_qcfg = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        moe_w2 = MoeAtomicWeight(
            W.moe_w2,
            [
                CkptWeightInfo(
                    "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                    identity,
                )
            ],
            stack_,
            config=MoeConfig(expert_num=4, align_size=16),
        )
        with patch.dict(os.environ, {"MOE_STRATEGY": "mega_moe"}):
            wrapped = moe_w2.create(moe_w2, pure_qcfg)
            self.assertIsInstance(wrapped, PerGroupFp4Weight)
            self.assertTrue(wrapped._is_mega_moe)
            # Pre-quantized ModelOpt NVFP4 skips offline MXFP4 re-wrapping.
            with _temp_ckpt_database(
                {"model.layers.0.mlp.experts.0.down_proj.weight_scale": torch.ones((1,))}
            ) as db:
                wi = ModelWeightInfo(weights=[], layer_weights=[[wrapped]])
                wrapped_after = _apply_mega_moe_fp4_wrappers(
                    wi, database=db, quant_config=pure_qcfg
                )
                self.assertIs(wrapped_after.layer_weights[0][0], wrapped)

        with (
            patch.dict(os.environ, {"MOE_STRATEGY": "mega_moe_se"}),
            self.assertRaisesRegex(ValueError, "hybrid FP8_PER_BLOCK shared experts"),
        ):
            moe_w2.create(moe_w2, pure_qcfg)

        # Online MODELOPT_FP4 (is_quanted=False) allows mega_moe and keeps
        # OnlineModelOptFp4MoeWeight untouched; mega_moe_se requires hybrid FP8.
        online_qcfg = ModelOptFp4Config(bits=4, group_size=16, is_quanted=False)
        with patch.dict(os.environ, {"MOE_STRATEGY": "mega_moe"}):
            online_wrapped = moe_w2.create(moe_w2, online_qcfg)
            self.assertIsInstance(online_wrapped, OnlineModelOptFp4MoeWeight)
            self.assertTrue(online_wrapped._is_mega_moe)
            self.assertIsNone(online_wrapped.input_scale)
            wi = ModelWeightInfo(weights=[], layer_weights=[[online_wrapped]])
            wrapped_after = _apply_mega_moe_fp4_wrappers(
                wi, database=None, quant_config=online_qcfg
            )
            self.assertIs(wrapped_after.layer_weights[0][0], online_wrapped)

        with (
            patch.dict(os.environ, {"MOE_STRATEGY": "mega_moe_se"}),
            self.assertRaisesRegex(ValueError, "hybrid FP8_PER_BLOCK shared experts"),
        ):
            moe_w2.create(moe_w2, online_qcfg)

        for bad_strategy in (
            "mega_moe_fp8",
            "mega_moe_fp8_se",
            "mega_moe_fused",
            "gc_moe",
            "gc_moe_se",
        ):
            with (
                self.subTest(online_bad_strategy=bad_strategy),
                patch.dict(os.environ, {"MOE_STRATEGY": bad_strategy}),
                self.assertRaisesRegex(ValueError, "MOE_STRATEGY"),
            ):
                moe_w2.create(moe_w2, online_qcfg)

    def test_online_modelopt_nvfp4_mega_moe_loading_and_numerics(self) -> None:
        hybrid_online_qcfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=False,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
        )
        moe_cfg = MoeConfig(expert_num=4, align_size=16)

        def _make_moe():
            return MoeWeight(
                sub_weights=[
                    MoeAtomicWeight(
                        W.moe_w1,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight",
                                identity,
                            ),
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                                identity,
                            ),
                        ],
                        stack_moe_w1,
                        config=moe_cfg,
                    ),
                    MoeAtomicWeight(
                        W.moe_w2,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                                identity,
                            )
                        ],
                        stack_,
                        config=moe_cfg,
                    ),
                ],
                config=moe_cfg,
            )

        gen = torch.Generator().manual_seed(202612)
        tensors = {}
        for e in (3, 1):
            base = f"model.layers.0.mlp.experts.{e}"
            # Keep up_proj and gate_proj at distinct scales to verify independent GSF.
            tensors[base + ".up_proj.weight"] = (
                torch.randn((32, 64), generator=gen) * (0.05 * (e + 1))
            ).to(torch.bfloat16)
            tensors[base + ".gate_proj.weight"] = (
                torch.randn((32, 64), generator=gen) * (2.5 * (e + 1))
            ).to(torch.bfloat16)
            tensors[base + ".down_proj.weight"] = (
                torch.zeros((64, 32), dtype=torch.bfloat16)
                if e == 1
                else (torch.randn((64, 32), generator=gen) * 0.4).to(torch.bfloat16)
            )

        with _temp_ckpt_database(tensors) as database:
            load_cfg = self._make_load_cfg(
                database,
                ep_size=2,
                ep_rank=1,
                phy2log=[[0, 2, 3, 1]],
                forbid_static_fp4_prepare=True,
            )
            for strategy in ("mega_moe", "mega_moe_se"):
                with (
                    self.subTest(strategy=strategy),
                    patch.dict(os.environ, {"MOE_STRATEGY": strategy}),
                ):
                    wi = ModelWeightInfo(
                        weights=[], layer_weights=[[_make_moe()]]
                    ).to_quant_weight_info(hybrid_online_qcfg)
                    wi = _apply_mega_moe_fp4_wrappers(
                        wi, database=database, quant_config=hybrid_online_qcfg
                    )
                    q_moe = wi.layer_weights[0][0]
                    self.assertIsInstance(
                        q_moe.sub_weights[W.moe_w1], OnlineModelOptFp4MoeWeight
                    )
                    self.assertIsInstance(
                        q_moe.sub_weights[W.moe_w2], OnlineModelOptFp4MoeWeight
                    )
                    self.assertTrue(q_moe.sub_weights[W.moe_w1]._is_mega_moe)
                    self.assertIsNone(q_moe.sub_weights[W.moe_w1].input_scale)
                    self.assertIsNone(q_moe.sub_weights[W.moe_w2].input_scale)

                    loaded = q_moe.load(
                        DatabaseTensorSource(database), 0, "cpu", load_cfg
                    )
                    self.assertNotIn(W.moe_w1_i_s, loaded)
                    self.assertNotIn(W.moe_w2_i_s, loaded)
                    self.assertEqual(tuple(loaded[W.moe_w1].shape), (2, 64, 32))
                    self.assertEqual(tuple(loaded[W.moe_s1].shape), (2, 64, 4))
                    self.assertEqual(tuple(loaded[W.moe_w1_s2].shape), (2, 2))
                    self.assertEqual(tuple(loaded[W.moe_w2].shape), (2, 64, 16))
                    self.assertEqual(tuple(loaded[W.moe_s2].shape), (2, 64, 2))
                    self.assertEqual(tuple(loaded[W.moe_w2_s2].shape), (2,))

                    # Selected experts are [3, 1]; W1 keeps [up | gate] ordering.
                    for idx, e in enumerate((3, 1)):
                        base = f"model.layers.0.mlp.experts.{e}"
                        p_up, s_up, g_up = quantize_expert_to_nvfp4(
                            tensors[base + ".up_proj.weight"]
                        )
                        p_gate, s_gate, g_gate = quantize_expert_to_nvfp4(
                            tensors[base + ".gate_proj.weight"]
                        )
                        p_dn, s_dn, g_dn = quantize_expert_to_nvfp4(
                            tensors[base + ".down_proj.weight"]
                        )
                        self.assertTrue(
                            torch.equal(
                                loaded[W.moe_w1][idx], torch.cat([p_up, p_gate], dim=0)
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                loaded[W.moe_s1][idx].view(torch.uint8),
                                torch.cat([s_up, s_gate], dim=0).view(torch.uint8),
                            )
                        )
                        torch.testing.assert_close(
                            loaded[W.moe_w1_s2][idx],
                            torch.stack([g_up, g_gate]),
                            rtol=0,
                            atol=0,
                        )
                        self.assertTrue(torch.equal(loaded[W.moe_w2][idx], p_dn))
                        self.assertTrue(
                            torch.equal(
                                loaded[W.moe_s2][idx].view(torch.uint8),
                                s_dn.view(torch.uint8),
                            )
                        )
                        torch.testing.assert_close(
                            loaded[W.moe_w2_s2][idx], g_dn, rtol=0, atol=0
                        )

                    # All-zero expert (idx=1, e=1) must clamp GSF to 1e-30 / 2688 and
                    # UE4M3 block scale to 1/512 without NaN/Inf.
                    torch.testing.assert_close(
                        loaded[W.moe_w2_s2][1],
                        torch.tensor(1e-30 / (448.0 * 6.0), dtype=torch.float32),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        loaded[W.moe_s2][1].float(),
                        torch.full((64, 2), 1.0 / 512.0, dtype=torch.float32),
                        rtol=0,
                        atol=0,
                    )
                    self.assertTrue(
                        torch.equal(
                            loaded[W.moe_w2][1], torch.zeros((64, 16), dtype=torch.uint8)
                        )
                    )

        # Verify DeepGEMM per_block_cast_to_nvfp4 numerics: exact ties-to-even,
        # UE4M3 [1/512, 448] clamp, and -0.0 sign-bit preservation.
        edge = torch.zeros((2, 16), dtype=torch.float32)
        edge[0, 0] = 448.0 * 6.0
        edge[1] = torch.tensor(
            [
                -0.0, 0.25, 0.75, 1.25,
                1.75, 2.5, 3.5, 5.0,
                6.0, -0.25, -0.75, -1.75,
                -2.5, -3.5, -5.0, -6.0,
            ],
            dtype=torch.float32,
        )
        packed, sf, gsf = quantize_expert_to_nvfp4(edge)
        torch.testing.assert_close(
            gsf, torch.tensor(1.0, dtype=torch.float32), rtol=0, atol=0
        )
        torch.testing.assert_close(
            sf.float(), torch.tensor([[448.0], [1.0]], dtype=torch.float32), rtol=0, atol=0
        )
        codes_row1 = torch.stack((packed[1] & 0x0F, packed[1] >> 4), dim=-1).flatten()
        expected_codes = torch.tensor(
            [8, 0, 2, 2, 4, 4, 6, 6, 7, 8, 10, 12, 12, 14, 14, 15], dtype=torch.uint8
        )
        self.assertTrue(torch.equal(codes_row1, expected_codes))

    def test_online_hybrid_fp8_single_pass_ue8m0_and_qdq_mla_kc_vc(self) -> None:
        qcfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=False,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
        )
        head_num, nope_dim, v_dim, lora_rank = 4, 64, 64, 256
        mla_cfg = MlaConfig(
            head_num=head_num,
            nope_head_dim=nope_dim,
            rope_head_dim=64,
            kv_lora_rank=lora_rank,
            v_head_dim=v_dim,
            use_mla=True,
            q_use_lora=True,
        )
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=128)
        attn_o = AttnAtomicWeight(
            W.attn_o_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.o_proj.weight", identity)],
            transpose,
            config=AttnConfig(head_num=4, size_per_head=128),
        )
        fused_qk = MlaAttnAtomicWeight(
            W.mla_fusedqkrope_w,
            [
                CkptWeightInfo("model.layers.{i}.self_attn.q_a_proj.weight", identity),
                CkptWeightInfo(
                    "model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight", identity
                ),
            ],
            concat_0_tranpose,
            config=mla_cfg,
        )
        indexer_qb = MlaAttnAtomicWeight(
            W.mla_indexer_qb_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.indexer.wq_b.weight", identity)],
            transpose,
            config=mla_cfg,
        )
        indexer_wk = MlaAttnAtomicWeight(
            W.mla_indexer_k_w,
            [CkptWeightInfo("model.layers.{i}.self_attn.indexer.wk.weight", identity)],
            transpose,
            config=mla_cfg,
        )
        raw_kc = MlaAttnAtomicWeight(
            W.mla_kc,
            [CkptWeightInfo("model.layers.{i}.self_attn.kv_b_proj.weight", identity)],
            functools.partial(
                transpose_slice_k,
                head_num=head_num,
                nope_head_dim=nope_dim,
                v_head_dim=v_dim,
                lora_rank=lora_rank,
            ),
            config=mla_cfg,
        )
        raw_vc = MlaAttnAtomicWeight(
            W.mla_vc,
            [CkptWeightInfo("model.layers.{i}.self_attn.kv_b_proj.weight", identity)],
            functools.partial(
                transpose_slice_v,
                head_num=head_num,
                nope_head_dim=nope_dim,
                v_head_dim=v_dim,
                lora_rank=lora_rank,
            ),
            config=mla_cfg,
        )
        shared_ffn = FfnWeight(
            sub_weights=[
                FfnAtomicWeight(
                    W.ffn_w1,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.gate_proj.weight",
                            identity,
                        )
                    ],
                    functools.partial(transpose_pad, align_size=128, dim=0),
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w3,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.up_proj.weight",
                            identity,
                        )
                    ],
                    functools.partial(transpose_pad, align_size=128, dim=0),
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w2,
                    [
                        CkptWeightInfo(
                            "model.layers.{i}.mlp.shared_experts.down_proj.weight",
                            identity,
                        )
                    ],
                    functools.partial(transpose_pad, align_size=128, dim=1),
                    config=ffn_cfg,
                ),
            ],
            config=ffn_cfg,
        )

        q_attn, q_fused, q_idx_qb, q_idx_wk, q_kc, q_vc, q_ffn = (
            ModelWeightInfo(
                weights=[],
                layer_weights=[
                    [attn_o, fused_qk, indexer_qb, indexer_wk, raw_kc, raw_vc, shared_ffn]
                ],
            )
            .to_quant_weight_info(qcfg)
            .layer_weights[0]
        )
        self.assertIsInstance(q_attn, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(q_fused, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(q_idx_qb, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(q_idx_wk, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(q_kc, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(q_vc, OnlineModelOptFp4HybridFp8AttnWeight)
        self.assertIsInstance(
            q_ffn.sub_weights[W.ffn_w13], OnlineModelOptFp4HybridFp8AttnWeight
        )
        self.assertIsInstance(
            q_ffn.sub_weights[W.ffn_w2], OnlineModelOptFp4HybridFp8AttnWeight
        )

        def _ref_fp8_block128_ue8m0(w: torch.Tensor):
            rows, cols = w.shape
            pad_r = (-rows) % 128
            pad_c = (-cols) % 128
            padded = torch.nn.functional.pad(w.float(), (0, pad_c, 0, pad_r))
            blocks = padded.view(
                padded.shape[0] // 128, 128, padded.shape[1] // 128, 128
            )
            amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4)
            scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
            q_fp8 = (blocks * scale.reciprocal()).to(torch.float8_e4m3fn)
            return (
                q_fp8.reshape(padded.shape)[:rows, :cols].contiguous(),
                scale.squeeze(3).squeeze(1).contiguous(),
            )

        gen = torch.Generator().manual_seed(202613)
        tensors = {
            "model.layers.0.self_attn.o_proj.weight": (
                torch.randn((512, 512), generator=gen) * 0.25
            ).to(torch.bfloat16),
            "model.layers.0.self_attn.q_a_proj.weight": (
                torch.randn((256, 512), generator=gen) * 0.5
            ).to(torch.bfloat16),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": (
                torch.randn((64, 512), generator=gen) * 1.25
            ).to(torch.bfloat16),
            "model.layers.0.self_attn.indexer.wq_b.weight": (
                torch.randn((256, 256), generator=gen) * 0.3
            ).to(torch.bfloat16),
            "model.layers.0.self_attn.indexer.wk.weight": (
                torch.randn((128, 512), generator=gen) * 0.3
            ).to(torch.bfloat16),
            "model.layers.0.self_attn.kv_b_proj.weight": (
                torch.randn((head_num * (nope_dim + v_dim), lora_rank), generator=gen)
            ).to(torch.bfloat16),
            "model.layers.0.mlp.shared_experts.gate_proj.weight": (
                torch.randn((256, 512), generator=gen) * 0.2
            ).to(torch.bfloat16),
            "model.layers.0.mlp.shared_experts.up_proj.weight": (
                torch.randn((256, 512), generator=gen) * 0.8
            ).to(torch.bfloat16),
            "model.layers.0.mlp.shared_experts.down_proj.weight": (
                torch.randn((512, 256), generator=gen) * 0.4
            ).to(torch.bfloat16),
        }

        ref_o_w, ref_o_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.self_attn.o_proj.weight"]
        )
        ref_qa_w, ref_qa_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.self_attn.q_a_proj.weight"]
        )
        ref_kva_w, ref_kva_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"]
        )
        ref_gate_w, ref_gate_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.mlp.shared_experts.gate_proj.weight"]
        )
        ref_up_w, ref_up_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.mlp.shared_experts.up_proj.weight"]
        )
        ref_dn_w, ref_dn_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.mlp.shared_experts.down_proj.weight"]
        )
        ref_kvb_w, ref_kvb_s = _ref_fp8_block128_ue8m0(
            tensors["model.layers.0.self_attn.kv_b_proj.weight"]
        )
        ref_kvb_dq = ref_kvb_w.float() * (
            ref_kvb_s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        )
        expected_kc = transpose_slice_k(
            [ref_kvb_dq],
            head_num,
            nope_dim,
            v_dim,
            lora_rank,
        ).to(torch.bfloat16)
        expected_vc = transpose_slice_v(
            [ref_kvb_dq],
            head_num,
            nope_dim,
            v_dim,
            lora_rank,
        ).to(torch.bfloat16)

        with _temp_ckpt_database(tensors) as database:
            load_cfg = self._make_load_cfg(database, tp_size=4, tp_rank=1, ffn_tp_size=1)
            collector = TensorCollector(set(tensors.keys()), database=database)
            for k, v in tensors.items():
                collector.store_tensor(k, v)
            sources = (DatabaseTensorSource(database), collector)

            with (
                patch(
                    "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                    return_value=True,
                ),
                patch(
                    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel._transform_scale_ue8m0",
                    side_effect=lambda sf, mn: sf.float(),
                ),
                patch(
                    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel.requant_weight_ue8m0",
                    side_effect=AssertionError("Online UE8M0 FP8 must not double-quantize"),
                ),
            ):
                for source in sources:
                    loaded_o = q_attn.load(source, 0, "cpu", load_cfg)
                    loaded_fused = q_fused.load(source, 0, "cpu", load_cfg)
                    loaded_idx_qb = q_idx_qb.load(source, 0, "cpu", load_cfg)
                    loaded_idx_wk = q_idx_wk.load(source, 0, "cpu", load_cfg)
                    loaded_ffn = q_ffn.load(source, 0, "cpu", load_cfg)
                    loaded_kc = q_kc.load(source, 0, "cpu", load_cfg)[W.mla_kc]
                    loaded_vc = q_vc.load(source, 0, "cpu", load_cfg)[W.mla_vc]

                    self.assertTrue(
                        torch.equal(
                            loaded_o[W.attn_o_w].view(torch.uint8),
                            ref_o_w[:, 128:256].view(torch.uint8),
                        )
                    )
                    torch.testing.assert_close(
                        loaded_o[W.attn_o_s], ref_o_s[:, 1:2], rtol=0, atol=0
                    )
                    self.assertTrue(
                        torch.equal(
                            loaded_fused[W.mla_fusedqkrope_w].view(torch.uint8),
                            torch.cat([ref_qa_w, ref_kva_w], dim=0).view(torch.uint8),
                        )
                    )
                    torch.testing.assert_close(
                        loaded_fused[W.mla_fusedqkrope_s],
                        torch.cat([ref_qa_s, ref_kva_s], dim=0),
                        rtol=0,
                        atol=0,
                    )
                    self.assertEqual(
                        tuple(loaded_idx_qb[W.mla_indexer_qb_w].shape), (256, 256)
                    )
                    self.assertEqual(
                        tuple(loaded_idx_wk[W.mla_indexer_k_w].shape), (128, 512)
                    )
                    self.assertTrue(
                        torch.equal(
                            loaded_ffn[W.ffn_w13].view(torch.uint8),
                            torch.cat([ref_gate_w, ref_up_w], dim=0).view(torch.uint8),
                        )
                    )
                    torch.testing.assert_close(
                        loaded_ffn[W.ffn_s13],
                        torch.cat([ref_gate_s, ref_up_s], dim=0),
                        rtol=0,
                        atol=0,
                    )
                    self.assertTrue(
                        torch.equal(
                            loaded_ffn[W.ffn_w2].view(torch.uint8),
                            ref_dn_w.view(torch.uint8),
                        )
                    )
                    torch.testing.assert_close(
                        loaded_ffn[W.ffn_s2], ref_dn_s, rtol=0, atol=0
                    )
                    self.assertEqual(loaded_kc.dtype, torch.bfloat16)
                    self.assertEqual(loaded_vc.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(loaded_kc, expected_kc[1:2]))
                    self.assertTrue(torch.equal(loaded_vc, expected_vc[1:2]))

            # Verify bit-exact parity with offline PerBlockFp8Weight (UE8M0) and
            # generic online LoadQuantPerBlockFp8Weight on the same kv_b_proj.
            offline_qcfg = ModelOptFp4Config.from_config(
                {
                    "bits": 4,
                    "method": ModelOptFp4Config.get_method(),
                    "group_size": 16,
                    "is_quanted": True,
                    "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                    "scale_fmt": "ue8m0",
                }
            )
            off_kc, off_vc = (
                ModelWeightInfo(weights=[], layer_weights=[[raw_kc, raw_vc]])
                .to_quant_weight_info(offline_qcfg)
                .layer_weights[0]
            )
            ref_kvb_exp_u8 = ((ref_kvb_s.view(torch.int32) >> 23) & 0xFF).to(
                torch.uint8
            )
            off_tensors = {
                "model.layers.0.self_attn.kv_b_proj.weight": ref_kvb_w,
                "model.layers.0.self_attn.kv_b_proj.weight_scale": ref_kvb_exp_u8,
            }
            with _temp_ckpt_database(off_tensors) as off_db:
                off_load_cfg = self._make_load_cfg(
                    off_db, tp_size=4, tp_rank=1, ffn_tp_size=1
                )
                with patch(
                    "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                    return_value=True,
                ):
                    off_src = DatabaseTensorSource(off_db)
                    self.assertTrue(
                        torch.equal(
                            off_kc.load(off_src, 0, "cpu", off_load_cfg)[W.mla_kc],
                            expected_kc[1:2],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            off_vc.load(off_src, 0, "cpu", off_load_cfg)[W.mla_vc],
                            expected_vc[1:2],
                        )
                    )

            fp8_online_qcfg = Fp8BlockWiseQuantConfig(is_quanted=False)
            fp8_kc, fp8_vc = (
                ModelWeightInfo(weights=[], layer_weights=[[raw_kc, raw_vc]])
                .to_quant_weight_info(fp8_online_qcfg)
                .layer_weights[0]
            )
            with patch(
                "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.is_deep_gemm_e8m0_used",
                return_value=True,
            ):
                src0 = DatabaseTensorSource(database)
                self.assertTrue(
                    torch.equal(
                        fp8_kc.load(src0, 0, "cpu", load_cfg)[W.mla_kc],
                        expected_kc[1:2],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        fp8_vc.load(src0, 0, "cpu", load_cfg)[W.mla_vc],
                        expected_vc[1:2],
                    )
                )

    def test_e8m0_scale_helpers(self) -> None:
        raw = torch.tensor([[125, 126], [127, 128]], dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        padded_dim0 = pad([raw], align_size=4, dim=0)
        self.assertEqual(padded_dim0.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(padded_dim0.shape), (4, 2))
        self.assertTrue(
            torch.equal(
                padded_dim0.view(torch.uint8),
                torch.tensor([[125, 126], [127, 128], [0, 0], [0, 0]], dtype=torch.uint8),
            )
        )

        padded_dim1 = pad([raw], align_size=4, dim=1)
        self.assertEqual(padded_dim1.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(padded_dim1.shape), (2, 4))
        self.assertTrue(
            torch.equal(
                padded_dim1.view(torch.uint8),
                torch.tensor([[125, 126, 0, 0], [127, 128, 0, 0]], dtype=torch.uint8),
            )
        )

        w13_scale = torch.arange(120, 128, dtype=torch.uint8).reshape(4, 2).view(
            torch.float8_e8m0fnu
        )
        unsharded = sp_0_w13(
            w13_scale, tp=2, tp_rank=0, ep=1, ep_rank=0, dp=1, dp_rank=0, ffn_tp_rank=0, ffn_tp_size=1
        )
        self.assertIs(unsharded, w13_scale)
        sharded = sp_0_w13(
            w13_scale, tp=2, tp_rank=1, ep=1, ep_rank=0, dp=1, dp_rank=0, ffn_tp_rank=1, ffn_tp_size=2
        )
        self.assertEqual(sharded.dtype, torch.float8_e8m0fnu)
        self.assertTrue(
            torch.equal(
                sharded.view(torch.uint8),
                torch.tensor([[122, 123], [126, 127]], dtype=torch.uint8),
            )
        )

        q_s = torch.full((2, 2), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        k_s = torch.full((2, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        v_s = torch.full((2, 2), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        merged = merge_block_scale([q_s, k_s, v_s])
        self.assertEqual(merged.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(merged.shape), (6, 2))
        self.assertTrue(
            torch.equal(
                merged.view(torch.uint8)[:, 0],
                torch.tensor([124, 124, 125, 125, 126, 126], dtype=torch.uint8),
            )
        )

        # get_sp_tensor_blocked with 2 Q heads, 2 K heads, 2 V heads, head_dim=128.
        blocked = get_sp_tensor_blocked(
            merged.T,
            head_num=2,
            head_num_kv=2,
            size_per_head=128,
            tp=2,
            tp_rank=1,
        )
        self.assertEqual(blocked.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(blocked.shape), (2, 3))
        self.assertTrue(
            torch.equal(
                blocked.view(torch.uint8)[0],
                torch.tensor([124, 125, 126], dtype=torch.uint8),
            )
        )

        # mla_pad_scale with rope_head_dim=0 preserves UE8M0 bytes without padding.
        mla_no_pad = mla_pad_scale(
            [raw], head_num=2, nope_head_dim=128, rope_head_dim=0, group_size=128
        )
        self.assertEqual(mla_no_pad.dtype, torch.float8_e8m0fnu)
        self.assertTrue(torch.equal(mla_no_pad.view(torch.uint8), raw.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
