import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel
from rtp_llm.models_py.modules.base.common.multimodal_embedding import (
    MultimodalEmbeddingInjector,
)


class MaskedEmbedding(nn.Embedding):
    """CPU lookup with the same text-mask contract as the CUDA kernel."""

    def forward(self, ids, position_ids=None, token_types=None, text_tokens_mask=None):
        if text_tokens_mask is not None:
            ids = torch.where(text_tokens_mask.bool(), ids, 0)
        return super().forward(ids)


class Glm5MtpIndexerStateTest(unittest.TestCase):
    def setUp(self):
        self.model = GenericMoeMTPModel.__new__(GenericMoeMTPModel)
        nn.Module.__init__(self.model)
        self.model.config = SimpleNamespace(attn_config=SimpleNamespace(indexer_topk=4))
        self.model._mtp_indexer_share_enabled = True
        self.model._mtp_shared_topk_indices = torch.full((3, 4), -1, dtype=torch.int32)

    def reuse(self, positions):
        return self.model._get_mtp_reuse_topk_indices(
            torch.zeros(len(positions), 8),
            SimpleNamespace(
                fmha_params=SimpleNamespace(positions_d=torch.tensor(positions))
            ),
        )

    def test_seed_rows_follow_request_order(self):
        seed = torch.tensor(
            [[0, 1, -1, -1], [2, 1, 0, -1], [3, 2, 1, 0]], dtype=torch.int32
        )
        self.model._store_mtp_topk_indices(
            seed, torch.tensor([2, 0], dtype=torch.int32)
        )
        torch.testing.assert_close(
            self.model.snapshot_mtp_indexer_topk(2), seed[[2, 0]]
        )
        seed.zero_()
        self.assertEqual(self.model.snapshot_mtp_indexer_topk(2)[0, 0].item(), 3)

    def test_consecutive_reuse_preserves_new_positions_and_evicts_tail(self):
        self.model.load_mtp_indexer_topk(
            torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
        )
        for position, expected in (
            (2, [2, 0, 1, -1]),
            (3, [3, 2, 0, 1]),
            (4, [4, 3, 2, 0]),
            (3, [4, 3, 2, 0]),
        ):
            with self.subTest(position=position):
                torch.testing.assert_close(
                    self.reuse([position]), torch.tensor([expected], dtype=torch.int32)
                )

    def test_batch_shrink_and_reload(self):
        seed = torch.tensor(
            [[0, 1, -1, -1], [0, 1, 2, -1], [0, 1, 2, 3]], dtype=torch.int32
        )
        self.model.load_mtp_indexer_topk(seed)
        self.reuse([2])
        torch.testing.assert_close(
            self.model.snapshot_mtp_indexer_topk(3)[1:], seed[1:]
        )
        self.model.load_mtp_indexer_topk(seed.flip(0))
        torch.testing.assert_close(
            self.model.snapshot_mtp_indexer_topk(3), seed.flip(0)
        )

    def test_reject_invalid_seed_and_batch(self):
        for seed in (
            torch.zeros(2, 4),
            torch.zeros(2, 3, dtype=torch.int32),
            torch.zeros(4, 4, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
        ):
            with self.subTest(shape=seed.shape, dtype=seed.dtype):
                with self.assertRaises(RuntimeError):
                    self.model.load_mtp_indexer_topk(seed)
        for batch in (-1, 4):
            with self.assertRaises(RuntimeError):
                self.model.snapshot_mtp_indexer_topk(batch)
        with self.assertRaises(RuntimeError):
            self.reuse([1, 2, 3, 4])
        with self.assertRaises(RuntimeError):
            self.model._get_mtp_reuse_topk_indices(
                torch.zeros(2, 8),
                SimpleNamespace(
                    fmha_params=SimpleNamespace(positions_d=torch.tensor([1]))
                ),
            )

    def test_disabled_share_is_noop(self):
        self.model._mtp_indexer_share_enabled = False
        original = self.model._mtp_shared_topk_indices.clone()
        self.model.load_mtp_indexer_topk(torch.ones(5))
        self.model.set_mtp_indexer_role(2)
        self.assertEqual(self.model._mtp_indexer_role, 0)
        torch.testing.assert_close(self.model.snapshot_mtp_indexer_topk(99), original)
        with self.assertRaises(ValueError):
            self.model.set_mtp_indexer_role(3)

    def _build_forward_model(self):
        model = self.model
        model.config.num_layers = 0
        model.config.vocab_size = 4
        model.config.capture_aux_hidden_layer_ids = []
        model.parallelism_config = model.weight = model.moe_config = None
        model.fmha_config = model.py_hw_kernel_config = None
        model.max_generate_batch_size = 2
        model.device_type = torch.device("cpu")
        model.layers = nn.ModuleList()
        model.embed_tokens = MaskedEmbedding(4, 2)
        model.multimodal_embedding_injector = MultimodalEmbeddingInjector()
        model.embed_tokens.tp_size = 1
        model.pre_fc_norm_embedding = model.pre_fc_norm_hidden = nn.Identity()
        model.fc = nn.Identity()
        model.norm = lambda hidden, residual: (hidden + residual, residual)
        model._mtp_indexer_share_enabled = False
        return model

    def test_graph_clone_runs_draft_forward_with_its_frontend(self):
        model = self._build_forward_model()
        inputs = SimpleNamespace(
            input_ids=torch.tensor([1]),
            input_hiddens=torch.tensor([[2.0, 3.0]]),
            prefill_layer_progress=None,
        )
        expected = torch.cat(
            (model.embed_tokens(inputs.input_ids), inputs.input_hiddens), -1
        )
        for frontend in (None, object()):
            with self.subTest(fused=frontend is not None):
                model._mtp_frontend_native = frontend
                clone = model.clone_for_cuda_graph()
                actual = clone(inputs, fmha_impl=object()).hidden_states
                torch.testing.assert_close(actual, expected)
                self.assertIs(clone._mtp_frontend_native, frontend)
                self.assertIs(
                    clone.multimodal_embedding_injector,
                    model.multimodal_embedding_injector,
                )

    def test_shifted_visual_rows_are_injected_before_draft_embedding_norm(self):
        model = self._build_forward_model()
        model._mtp_frontend_native = object()
        # The shifted first row is visual at position zero. The third and
        # fourth rows span another image. Hash IDs cannot index the vocabulary.
        inputs = SimpleNamespace(
            input_ids=torch.tensor([872314, 1, -663024, 980721, 3]),
            input_hiddens=torch.arange(10, dtype=torch.float32).view(5, 2),
            combo_position_ids=None,
            embedding_inputs=SimpleNamespace(
                combo_tokens_type_ids=None, text_tokens_mask=torch.tensor([0, 1, 0, 0, 1])
            ),
            multimodal_inputs=SimpleNamespace(
                multimodal_features=[
                    torch.tensor([[2.0, 3.0]]),
                    torch.tensor([[7.0, 8.0], [9.0, 10.0]]),
                ],
                mm_features_locs=torch.tensor([0, 2], dtype=torch.int32),
            ),
            prefill_layer_progress=None,
        )
        fmha = SimpleNamespace(
            fmha_params=SimpleNamespace(positions_d=torch.tensor([0, 1, 2, 3, 4]))
        )
        expected = torch.stack(
            [
                torch.zeros(2),
                model.embed_tokens.weight[1],
                *inputs.multimodal_inputs.multimodal_features[1],
                model.embed_tokens.weight[3],
            ]
        )
        norm_inputs = []
        model.pre_fc_norm_embedding = nn.Identity()
        model.pre_fc_norm_embedding.register_forward_pre_hook(
            lambda _, args: norm_inputs.append(args[0].clone())
        )
        clone = model.clone_for_cuda_graph()
        with patch(
            "rtp_llm.models_py.model_desc.generic_moe_mtp.try_mtp_frontend",
            return_value=None,
        ) as frontend:
            clone(inputs, fmha_impl=fmha)
            frontend.assert_not_called()
            self.assertEqual(len(norm_inputs), 1)
            torch.testing.assert_close(norm_inputs[0], expected)

            # Empty side inputs on text-only work must still try the fused path.
            inputs.multimodal_inputs.multimodal_features = []
            inputs.input_ids = torch.tensor([0, 1, 2, 3, 3])
            clone(inputs, fmha_impl=fmha)
            frontend.assert_called_once()

    def test_only_position_zero_embedding_is_masked(self):
        embeddings = torch.arange(12).reshape(3, 4).float()
        result = self.model._mask_position_zero_embeddings(
            embeddings,
            torch.tensor([0, 5, 0]),
        )
        expected = embeddings.clone()
        expected[[0, 2]] = 0
        torch.testing.assert_close(result, expected)
        self.assertEqual(embeddings[2, 0].item(), 8)


if __name__ == "__main__":
    unittest.main()
