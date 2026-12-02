"""V4.1 prefill consumes main's real pybind input fields and ragged bounds."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    PyContextParallelParams,
    PyModelInputs,
)


class NativePrefillInputsTest(unittest.TestCase):
    def test_saved_cp_metadata_does_not_retain_request_inputs(self):
        from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer
        from rtp_llm.models_py.modules.dsv41.transformer import (
            V4Transformer as V41Transformer,
        )

        for transformer in (V4Transformer, V41Transformer):
            with self.subTest(transformer=transformer.__module__):
                lengths = torch.tensor([2, 3], dtype=torch.int32)
                metadata = PyContextParallelParams()
                metadata.prefill_actual_input_lengths_cpu = lengths
                attention = PyAttentionInputs()
                attention.context_parallel_info = metadata
                inputs = PyModelInputs()
                inputs.attention_inputs = {"swa_kv": attention}
                inputs_ref = weakref.ref(inputs)
                model = SimpleNamespace()
                transformer.set_cp_info(
                    model,
                    inputs.attention_inputs["swa_kv"].context_parallel_info,
                    2,
                    0,
                    True,
                )
                inputs.attention_inputs["swa_kv"].context_parallel_info.prefill_actual_input_lengths_cpu = torch.tensor([7])
                self.assertEqual(
                    inputs.attention_inputs["swa_kv"].context_parallel_info.prefill_actual_input_lengths_cpu.tolist(),
                    [7],
                )
                del inputs
                gc.collect()
                self.assertIsNone(inputs_ref())
                self.assertEqual(
                    model._cp_info.prefill_actual_input_lengths_cpu.data_ptr(),
                    lengths.data_ptr(),
                )
                self.assertEqual(
                    (model._cp_size, model._cp_rank, model._kv_cache_sharded),
                    (2, 0, True),
                )
                transformer.set_cp_info(model, None, 1, 0)
                self.assertIsNone(model._cp_info)

    @unittest.skipUnless(
        torch.cuda.is_available(), "native attention factory needs CUDA"
    )
    def test_native_positions_and_missing_host_boundaries(self):
        from rtp_llm.models_py.modules.dsv41.prefill import forward

        for explicit in (False, True):
            for empty_host_bounds in (False, True):
                attention = PyAttentionInputs()
                attention.is_prefill = True
                attention.input_lengths = torch.tensor([2, 3], dtype=torch.int32)
                attention.prefix_lengths = torch.tensor([0, 9], dtype=torch.int32)
                attention.cu_seqlens = torch.tensor(
                    [] if empty_host_bounds else [0, 2, 5], dtype=torch.int32
                )
                attention.cu_seqlens_device = torch.tensor(
                    [0, 2, 5], dtype=torch.int32, device="cuda"
                )
                inputs = PyModelInputs()
                inputs.input_ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
                inputs.attention_inputs = {"swa_kv": attention}
                expected = torch.tensor([0, 1, 9, 10, 11])
                if explicit:
                    inputs.combo_position_ids = expected
                model = SimpleNamespace(set_cp_info=Mock())
                with patch.object(
                    forward, "forward_layers", return_value=torch.zeros(5, 4)
                ) as layers:
                    output = forward.forward_prefill(model, None, None, inputs)
                torch.testing.assert_close(layers.call_args.args[3].long(), expected)
                self.assertEqual(layers.call_args.args[4].tolist(), [0, 2, 5])
                self.assertEqual(tuple(output.hidden_states.shape), (5, 4))

    @unittest.skipUnless(torch.cuda.is_available(), "native model imports need CUDA")
    def test_prefill_workspace_reserved_head_count(self):
        from rtp_llm.models_py.model_desc import (
            deepseek_v4_model,
            deepseek_v41_base_model,
        )

        transformer = SimpleNamespace(
            layers=[SimpleNamespace(attn=SimpleNamespace(n_heads=16))],
            _bind_prefill_workspace_dims=Mock(),
        )
        owner = SimpleNamespace(
            v4=transformer,
            _v4_args=SimpleNamespace(n_heads=64, head_dim=512),
            _prefill_cp_size=1,
            _resolve_prefill_q_token_capacity=lambda: 128,
        )
        for module in (deepseek_v4_model, deepseek_v41_base_model):
            for enabled in (False, True):
                owner.batch_invariant = enabled
                transformer._bind_prefill_workspace_dims.reset_mock()
                store = module.Dsv4SharedRuntimeBufferStore
                with (
                    self.subTest(module=module.__name__, enabled=enabled),
                    patch.object(store, "mtp_hidden_requested", return_value=False),
                    patch.object(
                        store, "get_or_create", return_value=SimpleNamespace(bind=Mock())
                    ),
                ):
                    module.DeepSeekV4Model._bind_runtime_buffers(
                        owner, torch.device("cpu")
                    )
                    local = enabled or module is deepseek_v41_base_model
                    width = (16 if local else 64) * 512
                    transformer._bind_prefill_workspace_dims.assert_called_once_with(
                        128, width, 0, 0, 0
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "native model imports need CUDA")
    def test_v41_multimodal_preparation_order(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_model import (
            DeepSeekV4Model,
            DeepSeekV41Model,
        )

        model = DeepSeekV41Model.__new__(DeepSeekV41Model)
        torch.nn.Module.__init__(model)
        model.kv_cache = object()
        layer = SimpleNamespace(engram_hashes=None, engram_token_mask=None)
        model.v4 = SimpleNamespace(layers=[layer])
        model._engram_layers = [(0, 0)]
        calls = []
        model._prepare_engram = lambda _: calls.append("engram")
        prepare_image = model._prepare_image_features

        def image(inputs):
            calls.append("image")
            if model.batch_invariant:
                prepare_image(inputs)

        model._prepare_image_features = image
        mm = SimpleNamespace(multimodal_features=[torch.empty(1)])
        inputs = SimpleNamespace(multimodal_inputs=mm)
        with patch.object(
            DeepSeekV4Model, "forward", side_effect=lambda *_: calls.append("model")
        ):
            model.batch_invariant = False
            model(inputs)
            self.assertEqual(calls, ["engram", "image", "model"])
            calls.clear()
            model.batch_invariant = True
            with self.assertRaisesRegex(ValueError, "text-only"):
                model(inputs)
            self.assertEqual(calls, ["image"])
            calls.clear()
            mm.multimodal_features = []
            model(inputs)
            self.assertEqual(calls, ["image", "engram", "model"])

        def broken_engram(_):
            layer.engram_hashes = layer.engram_token_mask = model._image_plan = object()
            raise RuntimeError("Engram preparation failed")

        model._prepare_engram = broken_engram
        for enabled in (False, True):
            model.batch_invariant = enabled
            with self.assertRaisesRegex(RuntimeError, "Engram preparation failed"):
                model(inputs)
            for actual in (
                layer.engram_hashes, layer.engram_token_mask, model._image_plan
            ):
                self.assertEqual(actual is None, enabled)


if __name__ == "__main__":
    unittest.main()
