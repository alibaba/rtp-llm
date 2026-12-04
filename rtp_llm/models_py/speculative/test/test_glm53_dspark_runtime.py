"""CPU checks for GLM DSpark runtime boundaries and checkpoint arithmetic."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from rtp_llm.models_py.model_desc.glm_53_dspark.model import (
    Glm53DSparkLayer,
    Glm53DSparkModel,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.hybrid.causal_attention import CausalAttention
from rtp_llm.models_py.modules.hybrid.gated_residual import (
    GatedResidual,
    inject_into_residual,
)
from rtp_llm.utils.model_weight import W
from torch import nn

MODULE = "rtp_llm.models_py.model_desc.glm_53_dspark.model."


class _Linear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, hidden):
        return hidden @ self.weight

    def maybe_cache_quant_scale(self, _):
        pass


class _LinearFactory:
    @staticmethod
    def create_linear_from_weights(weights, name, *args, **kwargs):
        return _Linear(weights[name])


class Glm53DSparkRuntimeTest(unittest.TestCase):
    def test_graph_clone_shares_weights_and_kv_but_isolates_runtime(self):
        for commit_only in (False, True):
            with (
                self.subTest(commit_only=commit_only),
                patch(
                    "rtp_llm.models_py.model_desc.module_base.get_device_type",
                    return_value="cpu",
                ),
            ):
                model = Glm53DSparkModel.__new__(Glm53DSparkModel)
                config = SimpleNamespace(
                    num_layers=2, vocab_size=12, capture_aux_hidden_layer_ids=[0]
                )
                weights = SimpleNamespace(global_weights={"head": torch.ones(2, 3)})
                GptModelBase.__init__(model, config, SimpleNamespace(), weights, 4)
                model.max_generate_batch_size = 4
                model.hc_count = 4
                model.tp_size = 1
                model.tp_rank = 0
                model._commit_only_prefill = commit_only
                model._dspark_commit_cp_enabled = False
                model._dspark_kv_cache_sharded = False
                model._dspark_confidence_enabled = not commit_only
                model.attn_configs = SimpleNamespace(is_causal=False)
                model._stacked_k_norm_gamma = torch.ones(2, 3)
                model.kv_cache = SimpleNamespace(storage=torch.zeros(2, 8, 3))
                model.init_dspark_proposer(
                    width=8,
                    noise_token_id=11,
                    aux_feature_dim=6,
                    hidden_dim=3,
                )
                model.fc = _Linear(torch.ones(6, 3))
                model.hidden_norm = _Linear(torch.ones(3, 3))
                model.context_kv_projection = _Linear(torch.ones(3, 12))
                model.context_k_norms = nn.ModuleList([_Linear(torch.ones(3, 3))])
                model.context_rope = SimpleNamespace(
                    params=object(), cos_sin_cache=torch.ones(16, 3)
                )
                mixer = GatedResidual.__new__(GatedResidual)
                nn.Module.__init__(mixer)
                mixer.mix_down = torch.ones(2, 12)
                mixer._persistent_counters = torch.full((3,), 7, dtype=torch.int32)
                layer = nn.Module()
                layer.attn_mixer = mixer
                layer.self_attn = _Linear(torch.ones(3, 3))
                model.layers = nn.ModuleList([] if commit_only else [layer])
                model.embed_tokens = None if commit_only else _Linear(torch.ones(12, 3))
                model.final_mixer = None if commit_only else mixer
                model._dspark_confidence_hidden_weight = torch.ones(1, 3)
                model._dspark_confidence_bias = torch.ones(1)
                model.params_dict[4] = object()
                model._mtp_target_graph_buffer = torch.ones(4, 3)
                model._mtp_aux_capture_buffer = torch.ones(4, 3)
                model._commit_cache_ptrs = torch.ones(2, dtype=torch.int64)
                model._commit_cache_ptrs_key = (123, 456)
                model.eval()

                clone = model.clone_for_cuda_graph()
                self.assertIs(clone.weight, model.weight)
                self.assertIs(clone.kv_cache, model.kv_cache)
                self.assertIs(clone.fc.weight, model.fc.weight)
                self.assertIsNot(clone.fc, model.fc)
                self.assertIsNot(clone.fc._buffers, model.fc._buffers)
                clone.fc.weight[0, 0] = 9
                self.assertEqual(model.fc.weight[0, 0].item(), 9)
                self.assertEqual(clone.params_dict, {})
                self.assertIsNone(clone._mtp_target_graph_buffer)
                self.assertIsNone(clone._mtp_aux_capture_buffer)
                self.assertIsNone(clone._commit_cache_ptrs)
                self.assertIsNone(clone._commit_cache_ptrs_key)
                self.assertIsNot(clone.context_rope, model.context_rope)
                self.assertIsNone(clone.context_rope.params)
                self.assertIsNotNone(model.context_rope.params)
                self.assertIs(
                    clone.context_rope.cos_sin_cache, model.context_rope.cos_sin_cache
                )
                clone.params_dict[8] = object()
                self.assertEqual(list(model.params_dict), [4])
                self.assertFalse(clone.training)
                self.assertEqual(clone._dspark_query_width, 8)
                if commit_only:
                    self.assertIsNone(clone.embed_tokens)
                    self.assertEqual(len(clone.layers), 0)
                else:
                    self.assertIsNot(clone.layers[0], model.layers[0])
                    cloned_mixer = clone.layers[0].attn_mixer
                    self.assertIs(cloned_mixer.mix_down, mixer.mix_down)
                    self.assertIsNot(
                        cloned_mixer._persistent_counters, mixer._persistent_counters
                    )
                    torch.testing.assert_close(
                        cloned_mixer._persistent_counters,
                        torch.zeros(3, dtype=torch.int32),
                    )
                    cloned_mixer._persistent_counters.fill_(5)
                    torch.testing.assert_close(
                        mixer._persistent_counters,
                        torch.full((3,), 7, dtype=torch.int32),
                    )
                    self.assertIs(
                        clone._dspark_confidence_hidden_weight,
                        model._dspark_confidence_hidden_weight,
                    )

    def test_cp_commit_uses_request_relative_global_positions(self):
        # Two independently zigzag-partitioned requests, with distinct reused prefixes.
        cp_info = SimpleNamespace(
            prefill_qkv_padding_mask=torch.ones(12, dtype=torch.int32),
            prefill_qkv_restore_indice=torch.arange(12),
            prefill_actual_input_lengths_cpu=torch.tensor([8, 4]),
            prefill_cp_chunk_lengths=torch.tensor([4, 2]),
        )
        attention = SimpleNamespace(
            context_parallel_info=cp_info,
            prefix_lengths=torch.tensor([10, 100], dtype=torch.int32),
        )
        expected = ([10, 11, 16, 17, 100, 103], [12, 13, 14, 15, 101, 102])
        for rank in range(2):
            model = SimpleNamespace(
                _dspark_commit_cp_enabled=True,
                _dspark_kv_cache_sharded=True,
                tp_size=2,
                tp_rank=rank,
                dspark_attention_inputs=lambda _: attention,
            )
            request_ids, positions, context = Glm53DSparkModel.map_commit_rows(
                model, None, None, torch.tensor([18, 104]), 6, object()
            )
            torch.testing.assert_close(
                request_ids, torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32)
            )
            torch.testing.assert_close(
                positions, torch.tensor(expected[rank], dtype=torch.int32)
            )
            self.assertTrue(context.kv_cache_sharded)

    def test_confidence_uses_final_hidden_and_bias_including_empty_outputs(self):
        model = Glm53DSparkModel.__new__(Glm53DSparkModel)
        nn.Module.__init__(model)
        model._dspark_confidence_enabled = True
        model._dspark_confidence_hidden_weight = torch.tensor([[2.0, -1.0, 0.5]])
        model._dspark_confidence_bias = torch.tensor([3.0])
        model._dspark_query_width = 8
        model._dspark_hidden_dim = 3
        hidden = torch.tensor([[1, 2, 4], [3, 1, -2]], dtype=torch.bfloat16)
        outputs = model.compute_draft_outputs(hidden)
        torch.testing.assert_close(outputs.hidden_states, hidden)
        torch.testing.assert_close(
            outputs.dspark_confidence_hidden_logits, torch.tensor([[5.0], [7.0]])
        )
        empty = model.dspark_empty_outputs(0, torch.device("cpu"))
        self.assertEqual(empty.dspark_confidence_hidden_logits.shape, (0, 1))
        self.assertEqual(empty.dspark_confidence_hidden_logits.dtype, torch.float32)
        model._dspark_confidence_enabled = False
        self.assertIsNone(
            model.compute_draft_outputs(hidden).dspark_confidence_hidden_logits
        )

    def test_empty_query_skips_embedding_and_attention(self):
        embedding = Mock(weight=torch.empty(5, 6, dtype=torch.bfloat16))
        model = SimpleNamespace(
            embed_tokens=embedding,
            config=SimpleNamespace(hidden_size=6),
            prepare_fmha_impl=Mock(side_effect=AssertionError("empty FMHA")),
        )
        result = Glm53DSparkModel._forward_query_hidden(
            model, None, None, torch.empty(0, 8, dtype=torch.int32)
        )
        self.assertEqual(result.shape, (0, 6))
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(result.device, embedding.weight.device)
        embedding.assert_not_called()
        model.prepare_fmha_impl.assert_not_called()

    def test_commit_preserves_invalid_metadata_for_masked_writer(self):
        rows, layers, heads, dim = 3, 2, 1, 4
        projected = (
            torch.arange(rows * layers * 2 * heads * dim).reshape(rows, -1).float()
        )
        caches = [
            SimpleNamespace(kv_cache_base=torch.empty(2, 2, 1, 8, 4))
            for _ in range(layers)
        ]
        table = torch.tensor([[1, 0]], dtype=torch.int32)
        rope = Mock()
        model = SimpleNamespace(
            _block_table=Mock(return_value=table),
            hidden_norm=nn.Identity(),
            context_kv_projection=Mock(return_value=projected),
            attn_configs=SimpleNamespace(size_per_head=dim, kv_head_num=heads),
            layer_num=layers,
            context_k_norms=[nn.Identity() for _ in range(layers)],
            context_rope=rope,
            kv_cache=SimpleNamespace(
                get_layer_cache=lambda index: caches[index],
            ),
            dspark_attention_inputs=Mock(return_value=object()),
        )
        request_ids = torch.tensor([0, -1, 0], dtype=torch.int32)
        positions = torch.tensor([2, -1, 3], dtype=torch.int32)
        cache_store = Mock()
        with (
            patch(MODULE + "is_hip", return_value=False),
            patch(MODULE + "dflash_write_paged_kv") as write,
            patch(MODULE + "create_write_cache_store_impl", return_value=cache_store),
        ):
            Glm53DSparkModel.commit_feature_rows(
                model, torch.ones(rows, 6), request_ids, positions, None, object()
            )
        self.assertEqual(write.call_count, layers)
        self.assertEqual(rope._apply_rope.call_count, layers)
        for index, (write_call, rope_call) in enumerate(
            zip(write.call_args_list, rope._apply_rope.call_args_list)
        ):
            key, value, cache, actual_table, req, pos = write_call.args
            self.assertIs(cache, caches[index].kv_cache_base)
            self.assertIs(actual_table, table)
            self.assertIs(req, request_ids)
            self.assertIs(pos, positions)
            torch.testing.assert_close(
                rope_call.args[2].positions_d,
                torch.tensor([2, 0, 3], dtype=torch.int32),
            )
            expected = projected.reshape(rows, layers, 2, heads, dim)
            torch.testing.assert_close(key, expected[:, index, 0])
            torch.testing.assert_close(value, expected[:, index, 1])
            self.assertIs(cache_store.call_args_list[index].args[0], caches[index])
        torch.testing.assert_close(
            positions, torch.tensor([2, -1, 3], dtype=torch.int32)
        )

    def test_zero_logits_gated_residual_has_analytic_stream_average(self):
        # Zero mixing/injection logits imply gates=1/2 and injection=1.
        # This checks the trained raw, zero-centered gamma and per-stream norm
        # without reproducing the implementation's matrix-projection path.
        streams, width, rank = 4, 3, 2
        gamma = torch.linspace(-0.3, 0.3, streams * width).to(torch.bfloat16)
        mixer = GatedResidual(
            gamma,
            torch.zeros(rank, streams * width, dtype=torch.bfloat16),
            torch.zeros(streams * width, rank, dtype=torch.bfloat16),
            torch.zeros(streams, streams * width, dtype=torch.bfloat16),
            hc_mult=streams,
            norm_eps=1e-5,
        )
        hidden = torch.arange(1, 25).reshape(2, streams * width).to(torch.bfloat16)
        mixed, residual, injection = mixer(hidden)
        normalized_streams = []
        for stream in range(streams):
            start = stream * width
            values = hidden[:, start : start + width].float()
            gain = 1 + gamma[start : start + width].float()
            rms = torch.sqrt(
                torch.sum(values.square(), dim=-1, keepdim=True) / width + 1e-5
            )
            normalized_streams.append((values / rms * gain).to(torch.bfloat16))
        expected = (torch.stack(normalized_streams, dim=1) * 0.5).mean(1)
        torch.testing.assert_close(mixed, expected, rtol=0, atol=0)
        self.assertIs(residual, hidden)
        torch.testing.assert_close(
            injection, torch.ones(2, streams, dtype=torch.bfloat16)
        )
        output = torch.tensor([[1, 2, 3], [-3, -2, -1]], dtype=torch.bfloat16)
        torch.testing.assert_close(
            inject_into_residual(residual, output, injection),
            hidden + output.repeat(1, streams),
            rtol=0,
            atol=0,
        )

    def test_rectangular_attention_and_two_eight_token_blocks(self):
        torch.manual_seed(49)
        width, heads, kv_heads, head_dim, streams, rank = 6, 2, 1, 4, 4, 3
        attn_config = SimpleNamespace(
            head_num=heads, kv_head_num=kv_heads, size_per_head=head_dim
        )
        parallel = SimpleNamespace(get_attn_tp_size=lambda: 1)
        config = SimpleNamespace(
            glm53_dspark_config={
                "hc_count": streams,
                "block_size": 8,
                "conv_group_size": 3,
            },
            layernorm_eps=1e-5,
            activation_type=None,
            getAttentionConfigs=lambda _: attn_config,
        )
        weights = {
            W.attn_qkv_w: torch.randn(width, (heads + 2 * kv_heads) * head_dim) / 10,
            W.attn_o_w: torch.randn(heads * head_dim, width) / 10,
        }
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            prefix = "layers.0." + name + "."
            weights[prefix + "hc_norm.weight"] = torch.randn(streams * width) / 10
            weights[prefix + "input_mix_weight_down.weight"] = (
                torch.randn(rank, streams * width) / 10
            )
            weights[prefix + "input_mix_weight_up.weight"] = (
                torch.randn(streams * width, rank) / 10
            )
            weights[prefix + "block_inject_weight.weight"] = (
                torch.randn(streams, streams * width) / 10
            )
        for name in ("attention_conv", "mlp_conv"):
            prefix = "layers.0." + name + "."
            weights[prefix + "base_kernel"] = torch.randn(2, 2, width) / 10
            weights[prefix + "kernel_projection.weight"] = torch.randn(8, width) / 10
        # Keep the real CausalAttention projections, substituting CPU linears
        # and a per-row FMHA stub. Neither fixture can couple requests.
        with (
            patch(
                MODULE + "CausalAttention",
                partial(CausalAttention, linear_factory=_LinearFactory),
            ),
            patch(MODULE + "DenseMLP", return_value=nn.Identity()),
        ):
            layer = Glm53DSparkLayer(config, parallel, 0, weights)
        fmha = SimpleNamespace(forward=lambda qkv, *_: qkv[:, : heads * head_dim])
        hidden = torch.randn(16, streams * width)
        batched = layer(hidden, fmha, None)
        isolated = layer(hidden[8:], fmha, None)
        self.assertEqual(batched.shape, hidden.shape)
        self.assertEqual(layer.self_attn.q_size, 8)
        self.assertEqual(layer.self_attn.o_proj.weight.shape, (8, 6))
        torch.testing.assert_close(batched[8:], isolated)
        changed = hidden.clone()
        changed[:8] += 50
        torch.testing.assert_close(
            layer(changed, fmha, None)[8:], batched[8:], rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
