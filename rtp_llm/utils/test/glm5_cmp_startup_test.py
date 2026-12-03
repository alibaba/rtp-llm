"""Exercise CMP source with only its native configuration enum substituted."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch


def load_cmp():
    path = Path(__file__).resolve().parents[2] / "models_py/modules/hybrid/glm5_cmp.py"
    spec = importlib.util.spec_from_file_location("glm5_cmp_startup_under_test", path)
    module = importlib.util.module_from_spec(spec)
    # No operator kernels are replaced here. CMP imports one pybind enum; its
    # values are sufficient for CPU-only startup capability and layout tests.
    ops = types.ModuleType("rtp_llm.ops")
    ops.KvCacheDataType = types.SimpleNamespace(FP8=1, BASE=0)
    with mock.patch.dict(sys.modules, {spec.name: module, "rtp_llm.ops": ops}):
        spec.loader.exec_module(module)
    return module


cmp_module = load_cmp()


class Glm5CmpStartupTest(unittest.TestCase):
    def test_phase_constructor_prepares_weights_and_defers_runtime(self):
        with mock.patch.dict("os.environ", DSV4_PHASE_ALLOCATOR="1"), mock.patch.object(
            cmp_module,
            "_load_ops",
            return_value=types.SimpleNamespace(
                pack_head_gate_weight=lambda weight: weight.clone()
            ),
        ):
            cmp = self.make_cmp()
        self.assertTrue(cmp._startup_weights_prepared)
        self.assertIsNotNone(cmp._packed_head_gate_weight)
        self.assertIsNone(cmp._events)

    def make_cmp(self, tp=1):
        def projection():
            return types.SimpleNamespace(
                weight=torch.empty(2, 2, dtype=torch.float8_e4m3fn),
                weight_scales=torch.ones(1, 1),
            )

        attention = types.SimpleNamespace(
            has_indexer=True,
            fused_qkv_a_proj=projection(),
            q_b_proj=projection(),
            o_proj=projection(),
            indexer=types.SimpleNamespace(
                wk=projection(),
                wq_b=projection(),
                weights_proj=types.SimpleNamespace(
                    weight=torch.arange(12).reshape(3, 4).to(torch.bfloat16)
                ),
            ),
        )
        return cmp_module.Glm5Cmp(
            layer_idx=0,
            config=types.SimpleNamespace(
                model_type="glm_5",
                moe_layer_index=[0],
                attn_config=types.SimpleNamespace(
                    use_mla=True, kv_cache_dtype=1, kernel_tokens_per_block=64
                ),
            ),
            parallelism_config=types.SimpleNamespace(
                tp_size=tp, get_attn_tp_size=lambda: tp
            ),
            self_attn=attention,
            input_layernorm=None,
            mlp=types.SimpleNamespace(
                gate=types.SimpleNamespace(
                    weight=torch.ones(6144, 256, dtype=torch.bfloat16).T
                )
            ),
            post_attention_layernorm=None,
        )

    def test_weight_pack_is_once_before_runtime_without_stream_creation(self):
        cmp = self.make_cmp()
        packs, events = [], []

        def pack(weight):
            self.assertEqual(weight.dtype, torch.float32)
            self.assertTrue(weight.is_contiguous())
            packs.append(weight.clone())
            return weight.clone()

        with mock.patch.object(
            cmp_module,
            "_load_ops",
            return_value=types.SimpleNamespace(pack_head_gate_weight=pack),
        ), mock.patch.object(
            cmp, "_side_streams", side_effect=lambda _: events.append("streams")
        ), mock.patch.object(
            cmp,
            "_new_events",
            side_effect=lambda _: events.append("events") or object(),
        ):
            cmp.prepare_startup_weights()
            self.assertEqual(events, [])
            self.assertTrue(cmp._router_weight.is_contiguous())
            pointer = cmp._packed_head_gate_weight.data_ptr()
            cmp.prepare_startup_weights()
            cmp.initialize_startup_runtime()
            cmp.initialize_startup_runtime()
        self.assertEqual(len(packs), 1)
        self.assertEqual(cmp._packed_head_gate_weight.data_ptr(), pointer)
        torch.testing.assert_close(
            cmp._packed_head_gate_weight, torch.arange(12).reshape(3, 4).float()
        )
        self.assertEqual(events, ["streams", "events"])
        self.assertIn("_packed_head_gate_weight", dict(cmp.startup_tensors()))

    def test_static_unsupported_profile_never_imports_provider(self):
        cmp = self.make_cmp(tp=8)
        with mock.patch.object(
            cmp_module, "_load_ops", side_effect=AssertionError("unsupported import")
        ):
            cmp.prepare_startup_weights()
            cmp.initialize_startup_runtime()
        self.assertIsNone(cmp.ops)
        self.assertEqual(dict(cmp.startup_tensors()), {})

    def test_unavailable_provider_preserves_standard_execution_fallback(self):
        cmp = self.make_cmp()
        with mock.patch.object(
            cmp_module, "_load_ops", side_effect=ImportError("missing provider")
        ):
            cmp.prepare_startup_weights()
            cmp.initialize_startup_runtime()
        self.assertIn("unavailable", cmp._disabled_reason)
        self.assertIsNone(cmp.ops)


if __name__ == "__main__":
    unittest.main()
