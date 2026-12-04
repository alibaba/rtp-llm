import unittest
from types import SimpleNamespace

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.model_desc.post_layers import finalize_logits
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.model_weight import W


def _fp8_reference(hidden: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
    rows = hidden.to(torch.bfloat16).contiguous()
    padded_rows = ((rows.shape[0] + 15) // 16) * 16
    act_scale = (rows.float().abs().amax() / 448.0).reshape(1)
    quantized = torch.zeros((padded_rows, rows.shape[1]), device=rows.device, dtype=torch.float8_e4m3fn)
    quantized[: rows.shape[0]].copy_(
        (rows.float() * act_scale.clamp_min(1e-9).reciprocal()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    return torch._scaled_mm(quantized, weight.t(), scale_a=act_scale, scale_b=scale.reshape(1), out_dtype=torch.bfloat16)[: rows.shape[0]].to(torch.float32)


def _make_base_model(kernel: torch.Tensor, scales: torch.Tensor | None = None, *, output_vocab_size: int = 0, output_vocab_padded_size: int = 0) -> GptModelBase:
    config = ModelConfig()
    config.num_layers = 1
    config.vocab_size = int(kernel.shape[0])
    if output_vocab_size > 0:
        config.output_vocab_ids = list(range(output_vocab_size))
        config.output_vocab_padded_size = output_vocab_padded_size

    pc = ParallelismConfig()
    pc.tp_size = 1
    pc.tp_rank = 0

    weights = ModelWeights(1, str(kernel.device), torch.bfloat16)
    weights.global_weights[W.lm_head] = kernel
    if scales is not None:
        weights.global_weights[W.lm_head_s] = scales

    model = GptModelBase(config, pc, weights, max_generate_batch_size=8)
    model.initialize(SimpleNamespace(kv_cache=None))
    return model


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GptModelBaseForwardPostLayersTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_bf16_compute_ops_and_vocab_trim_and_reinit(self) -> None:
        weight = torch.randn(40, 32, device="cuda", dtype=torch.bfloat16)
        hidden = torch.randn(5, 32, device="cuda", dtype=torch.bfloat16)
        model = _make_base_model(
            weight, output_vocab_size=37, output_vocab_padded_size=40
        )

        logits = model.forward_post_layers(hidden)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(tuple(logits.shape), (5, 37))
        expected = hidden.float().mm(weight.float().t())[:, :37]
        torch.testing.assert_close(logits, expected, rtol=1e-2, atol=1e-2)

        # Updating global LM head and re-initializing must refresh cached handle.
        new_weight = torch.randn(40, 32, device="cuda", dtype=torch.bfloat16)
        model.weight.global_weights[W.lm_head] = new_weight
        model.initialize(SimpleNamespace(kv_cache=None))
        new_logits = model.forward_post_layers(hidden)
        new_expected = hidden.float().mm(new_weight.float().t())[:, :37]
        torch.testing.assert_close(new_logits, new_expected, rtol=1e-2, atol=1e-2)

    def test_fp8_compute_ops_quant_and_subclass_override(self) -> None:
        weight = (torch.randn(128, 256, device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scale = torch.tensor([0.025], device="cuda", dtype=torch.float32)
        hidden = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16)

        class ScaledPostLayersModel(GptModelBase):
            def _post_process_local_logits(self, logits: torch.Tensor) -> torch.Tensor:
                return 30.0 * torch.tanh(logits / 30.0)

        base = _make_base_model(weight, scale)
        custom = ScaledPostLayersModel(
            base.config, base.parallelism_config, base.weight, max_generate_batch_size=8
        )
        custom.initialize(SimpleNamespace(kv_cache=None))

        ref = _fp8_reference(hidden, weight, scale)
        torch.testing.assert_close(
            base.forward_post_layers(hidden), ref, rtol=0, atol=0
        )
        torch.testing.assert_close(
            custom.forward_post_layers(hidden),
            30.0 * torch.tanh(ref / 30.0),
            rtol=0,
            atol=0,
        )

    def test_finalize_logits_tp_gather_rank_order_and_trim(self) -> None:
        shard0 = torch.randn(3, 8, device="cuda", dtype=torch.float32)
        shard1 = torch.randn(3, 8, device="cuda", dtype=torch.float32)

        def fake_all_gather(t: torch.Tensor) -> torch.Tensor:
            torch.testing.assert_close(t, shard0, rtol=0, atol=0)
            return torch.cat([shard0, shard1], dim=0)

        gathered = finalize_logits(
            shard0,
            tp_size=2,
            output_vocab_size=13,
            output_vocab_padded_size=16,
            all_gather_fn=fake_all_gather,
        )
        expected = torch.cat([shard0, shard1], dim=1)[:, :13]
        torch.testing.assert_close(gathered, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
