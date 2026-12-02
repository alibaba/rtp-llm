from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch

from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.glm5 import Glm5Weight
from rtp_llm.utils.model_weight import W, sp_id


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


if __name__ == "__main__":
    main()
