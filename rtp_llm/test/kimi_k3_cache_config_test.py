"""K3 cache layout, precision, and replay dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from rtp_llm.models.kimi_k3.kimi_k3 import KimiK3, KimiK3ModelConfig, KimiK3Mtp
from rtp_llm.models_py.model_desc import qwen3_next
from rtp_llm.models_py.modules.factory.attention import kda_impl
from rtp_llm.ops import (
    DataType,
    HybridAttentionType,
    KVCacheConfig,
    KvCacheDataType,
    KVCacheSpecType,
    TpCacheTransferMode,
)


class KimiK3MainCacheConfigTest(unittest.TestCase):

    def test_compact_only_model_rejects_disabling_page_rr(self):
        for owner in (KimiK3, KimiK3Mtp):
            with self.subTest(owner=owner.__name__):
                config = KimiK3ModelConfig()
                config.use_page_rr_kv_cache = False
                with self.assertRaisesRegex(
                    ValueError, "requires compact local PageRR"
                ):
                    owner._post_build_model_config(config)

    def test_hybrid_schedule_builds_separate_main_cache_groups(self):
        config = KimiK3ModelConfig()
        config.num_layers = 4
        KimiK3._parse_hybrid_attention_config(
            {"linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4]}},
            config,
        )
        KimiK3._post_build_model_config(config)

        self.assertEqual(
            config.hybrid_attention_config.hybrid_attention_types,
            [
                HybridAttentionType.LINEAR,
                HybridAttentionType.LINEAR,
                HybridAttentionType.LINEAR,
                HybridAttentionType.NONE,
            ],
        )
        self.assertEqual(
            [descs[0].tag for descs in config.kv_cache_spec_descs],
            ["linear", "linear", "linear", "full"],
        )
        self.assertEqual(
            [descs[0].cache_type for descs in config.kv_cache_spec_descs],
            [
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.MLA,
            ],
        )
        self.assertEqual(
            [descs[0].tp_transfer_mode for descs in config.kv_cache_spec_descs],
            [TpCacheTransferMode.LINEAR_QKV] * 3 + [TpCacheTransferMode.LEGACY],
        )

    def test_model_precision_uses_fp8_cache_config_and_preserves_bf16_draft(self):
        for model_type in ("kimi_k3", "kimi_k3_mtp"):
            quantizations = ("", "FP8_PER_BLOCK") if model_type == "kimi_k3" else ("",)
            for enabled in (None, False, True):
                for quantization in quantizations:
                    with self.subTest(
                        model_type=model_type,
                        fp8_kv_cache=enabled,
                        quantization=quantization,
                    ):
                        config = KimiK3ModelConfig()
                        config.model_type = model_type
                        # ModelFactory sets the draft role before precision setup.
                        config.is_mtp = model_type == "kimi_k3_mtp"
                        config.config_dtype = "bfloat16"
                        config.quantization = quantization
                        cache_config = None
                        if enabled is not None:
                            cache_config = KVCacheConfig()
                            cache_config.fp8_kv_cache = int(enabled)
                        config.init_precision_config(cache_config, "BF16")
                        expect_fp8 = bool(enabled) and model_type == "kimi_k3"
                        self.assertEqual(config.attn_config.mla_fp8_compute, expect_fp8)
                        self.assertEqual(
                            config.attn_config.kv_cache_dtype,
                            KvCacheDataType.FP8 if expect_fp8 else KvCacheDataType.BASE,
                        )
                        self.assertEqual(config.data_type, DataType.TYPE_BF16)
                        self.assertEqual(
                            config.attention_projection_quant_config is not None,
                            quantization == "FP8_PER_BLOCK",
                        )

    def test_kda_replay_cache_uses_per_channel_gate(self):
        config = KimiK3ModelConfig()
        KimiK3._parse_attention_config(
            {
                "num_attention_heads": 96,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "kv_lora_rank": 512,
                "v_head_dim": 128,
                "linear_attn_config": {"num_heads": 96, "head_dim": 128},
            },
            config,
        )

        linear = config.linear_attention_config
        self.assertEqual(linear.linear_key_head_dim, 128)
        self.assertEqual(linear.linear_value_head_dim, 128)
        self.assertEqual(linear.linear_num_value_heads, 96)
        # KDA's forget gate has one value per key channel, not per head.
        self.assertTrue(linear.replay_vector_gate)


class KimiK3LinearReplayWiringTest(unittest.TestCase):

    def test_target_verify_forwards_checkpoint_gate_bound(self):
        with FakeTensorMode():

            def tensor(shape):
                return torch.empty(shape, device="cuda:0", dtype=torch.bfloat16)

            decode = kda_impl.KdaDecode.__new__(kda_impl.KdaDecode)
            torch.nn.Module.__init__(decode)
            decode.local_num_k_heads = 1
            decode.local_num_v_heads = 1
            decode.head_k_dim = 128
            decode.head_v_dim = 128
            decode.gate_lower_bound = -5.0
            decode._linear_replay = None
            decode.conv_weights = tensor((384, 4))
            decode.alog = tensor((1,))
            decode.dt_bias = tensor((1,))

            cache_base = tensor((2, 512))
            replay_cache = object()
            replay_inputs = object()
            kv_cache = SimpleNamespace(
                kv_cache_base=cache_base,
                linear_replay=replay_cache,
                group_id=3,
            )
            attn_inputs = SimpleNamespace(linear_replay=replay_inputs)
            metadata = kda_impl.KdaMetadata(is_target_verify=True)
            mixed_qkv = tensor((4, 384))
            forget_gate = tensor((4, 128))
            beta = tensor((4, 1))
            output = tensor((4, 1, 128))
            replay = Mock(return_value=output)

            with (
                patch.object(
                    decode, "_get_ssm_states", return_value=tensor((2, 128, 128))
                ),
                patch.object(
                    decode, "_get_conv_states", return_value=tensor((2, 3, 384))
                ),
                patch.object(
                    kda_impl.LinearReplay, "bind", return_value=replay
                ) as bind,
            ):
                actual = decode.forward(
                    mixed_qkv, forget_gate, beta, attn_inputs, kv_cache, metadata
                )

            self.assertIs(actual, output)
            bind.assert_called_once_with(
                None,
                decode,
                kv_cache,
                vector_gate=True,
                state_v_first=False,
                lower_bound=-5.0,
            )
            replay.assert_called_once_with(mixed_qkv, forget_gate, beta, replay_inputs)


class LinearReplayDispatchTest(unittest.TestCase):

    def test_verification_without_replay_metadata_keeps_existing_decode_path(self):
        for module, decode_cls, metadata_cls in (
            (
                kda_impl,
                kda_impl.KdaDecode,
                kda_impl.KdaMetadata,
            ),
            (
                qwen3_next,
                qwen3_next.Qwen3NextGatedDeltaNetDecode,
                qwen3_next.Qwen3NextMetadata,
            ),
        ):
            with self.subTest(decoder=decode_cls.__name__), FakeTensorMode():

                def tensor(shape):
                    return torch.empty(shape, device="cuda:0", dtype=torch.bfloat16)

                decode = decode_cls.__new__(decode_cls)
                torch.nn.Module.__init__(decode)
                inputs = SimpleNamespace(linear_replay=None)
                cache = SimpleNamespace(
                    kv_cache_base=tensor((2, 512)),
                    seq_size_per_block=128,
                    linear_replay=None,
                )
                metadata = metadata_cls(is_target_verify=True)
                projected = tensor((4, 384))
                gate = tensor((4, 1))
                convolved = tensor((4, 384))
                output = tensor((4, 1, 128))
                with (
                    patch("torch.version.hip", None),
                    patch.object(module.LinearReplay, "bind") as replay,
                    patch.object(decode, "_conv1d", return_value=convolved) as conv,
                    patch.object(decode, "_fla", return_value=output) as fla,
                ):
                    actual = decode.forward(
                        projected, gate, gate, inputs, cache, metadata
                    )
                self.assertIs(actual, output)
                replay.assert_not_called()
                self.assertIs(conv.call_args.args[0], projected)
                self.assertTrue(conv.call_args.args[-1])
                self.assertIs(fla.call_args.args[0], convolved)
                self.assertIs(fla.call_args.args[-2], inputs)
                if module is kda_impl:
                    self.assertIs(fla.call_args.args[-1], True)
                else:
                    self.assertIs(fla.call_args.args[-1], metadata)


if __name__ == "__main__":
    unittest.main()
