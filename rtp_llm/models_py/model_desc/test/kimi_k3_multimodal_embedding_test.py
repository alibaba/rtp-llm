"""K3 image embedding across TP/SP and native MTP request boundaries.

Run the real embedding and projection kernels with a same-GPU peer
callback for the TP layout checks.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
from rtp_llm.models_py.model_desc.kimi_k3_mtp import KimiK3MtpModel
from rtp_llm.models_py.modules import MultimodalEmbeddingInjector
from rtp_llm.models_py.modules.base.common import embedding as embedding_module
from rtp_llm.models_py.modules.base.common.embedding import Embedding
from rtp_llm.ops.compute_ops import PyAttentionInputs


class _UnfusedIdentityNorm(nn.Identity):
    def __init__(self):
        super().__init__()
        # This layout fixture preserves identity forward rather than RMSNorm.
        # An FP32 weight explicitly excludes the BF16 RMSNorm fusion contract.
        self.register_buffer("weight", torch.empty(0, dtype=torch.float32))


def _consecutive_image_chunks(image_a, image_b):
    """Literal producer windows for images at [3, 7) and [9, 12).

    Each tuple is (ids, text mask, features, locations). The draft consumes
    the already shifted C++ window, including the next image row at its tail.
    Padding is text and follows the logical rows of each window.
    """
    image_hash = 2**31 - 1
    return [
        (
            0,
            3,
            ([0, 1, 2, 0], [1, 1, 1, 1], [], []),
            ([1, 2, image_hash, 0], [1, 1, 0, 1], [image_a[0:1]], [2]),
        ),
        (
            3,
            3,
            ([image_hash] * 3 + [0], [0, 0, 0, 1], [image_a[0:3]], [0]),
            ([image_hash] * 3 + [0], [0, 0, 0, 1], [image_a[1:4]], [0]),
        ),
        (
            6,
            3,
            ([image_hash, 3, 1, 0], [0, 1, 1, 1], [image_a[3:4]], [0]),
            ([3, 1, image_hash, 0], [1, 1, 0, 1], [image_b[0:1]], [2]),
        ),
        (
            9,
            3,
            ([image_hash] * 3 + [0], [0, 0, 0, 1], [image_b[0:3]], [0]),
            ([image_hash, image_hash, 0, 0], [0, 0, 1, 1], [image_b[1:3]], [0]),
        ),
        (12, 1, ([0, 0], [1, 1], [], []), ([3, 0], [1, 1], [], [])),
    ]


class TextOnlyMultimodalInputs:
    multimodal_features = ()

    @property
    def mm_features_locs(self):
        raise AssertionError("text embedding must not read or copy MM locations")


class KimiK3MultimodalEmbeddingCudaTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "this target requires a CUDA GPU")
        self.weight = torch.arange(16 * 8, device="cuda", dtype=torch.bfloat16).reshape(
            16, 8
        )

    def make_model(self, cls=KimiK3Model, tp=1, rank=0):
        model = object.__new__(cls)
        nn.Module.__init__(model)
        model.tp_size, model.tp_rank = tp, rank
        model.prefill_query_cp = False
        model._query_layout = model._outer_layout = None
        model.register_buffer("_mtp_prefill_hidden_buffer", None, persistent=False)
        model.embed_tokens = Embedding(
            SimpleNamespace(), SimpleNamespace(get_attn_tp_size=lambda: tp), self.weight
        )
        model.multimodal_embedding_injector = MultimodalEmbeddingInjector()
        model.kv_cache = None
        model.layers = nn.ModuleList()
        model.num_blocks = 0
        model.use_paged_conv_prefill = False
        if cls is KimiK3MtpModel:
            model.media_token_id = 11
        return model

    def make_draft(self, rank, gather, previous_scale=0):
        model = self.make_model(KimiK3MtpModel, tp=2, rank=rank)
        layer = nn.Module()
        layer.attention = SimpleNamespace(
            _mtp_bf16_collectives=SimpleNamespace(all_gather_modeling_boundary=gather)
        )
        model.layers = nn.ModuleList([layer])
        model.enorm = model.hnorm = _UnfusedIdentityNorm()
        model.eh_proj = nn.Linear(
            32, 16, bias=False, device=self.weight.device, dtype=self.weight.dtype
        )
        identity = torch.eye(16, device=self.weight.device, dtype=self.weight.dtype)
        with torch.no_grad():
            model.eh_proj.weight.copy_(
                torch.cat((identity, previous_scale * identity), dim=1)
            )
        return model

    def inputs(self, ids, mask, features, locations):
        return SimpleNamespace(
            prefill_padding_tokens=0,
            input_ids=torch.tensor(ids, device="cuda", dtype=torch.int32),
            embedding_inputs=SimpleNamespace(
                text_tokens_mask=(
                    None
                    if mask is None
                    else torch.tensor(mask, device="cuda", dtype=torch.int32)
                )
            ),
            multimodal_inputs=SimpleNamespace(
                multimodal_features=features,
                mm_features_locs=torch.tensor(
                    locations, device="cuda", dtype=torch.int32
                ),
            ),
            attention_inputs=PyAttentionInputs(),
        )

    def peer_gather(self, local, *args, **kwargs):
        # Embedding's TP output consists of hidden-dimension shards, gathered
        # as rank-major rows before its transpose/reshape to full hidden rows.
        return torch.cat((local, local + 100), dim=0)

    def expected(self, ids, features, locations, *, tp=1):
        safe_ids = ids.to(torch.long).clamp(0, self.weight.shape[0] - 1)
        local = self.weight.index_select(0, safe_ids)
        full = torch.cat((local, local + 100), dim=-1) if tp > 1 else local
        for feature, location in zip(features, locations):
            full[location : location + feature.shape[0]] = feature
        return full

    def test_target_injects_images_and_draft_restores_ids_before_sp_slice(self):
        features = [
            torch.full((2, 16), value, device="cuda", dtype=torch.bfloat16)
            for value in (500, 700)
        ]
        inputs = self.inputs(
            [-(2**31), 2**31 - 1, 4, 2**31 - 1, -(2**31), 5, 6, 7],
            [0, 0, 1, 0, 0, 1, 1, 1],
            features,
            [0, 3],
        )
        inputs.input_hiddens = self.weight.new_zeros((8, 16))
        original_ids = inputs.input_ids.clone()
        restored_ids = inputs.input_ids.masked_fill(
            inputs.embedding_inputs.text_tokens_mask == 0, 11
        )
        expected_target = self.expected(original_ids, features, [0, 3], tp=2)
        expected_draft = self.expected(restored_ids, [], [], tp=2)
        for rank in (0, 1):
            with self.subTest(rank=rank):
                target = self.make_model(tp=2, rank=rank)
                gather_draft = Mock(side_effect=self.peer_gather)
                draft = self.make_draft(rank, gather_draft)
                with patch.object(
                    embedding_module, "all_gather", side_effect=self.peer_gather
                ) as gather_target:
                    target_output = target._forward_layers(
                        None, inputs, {}, gather_output=False
                    )
                    draft_output = draft._project_local_mtp_input(inputs)
                gather_target.assert_called_once()
                gather_draft.assert_called_once()
                for actual, expected in (
                    (target_output, expected_target),
                    (draft_output, expected_draft),
                ):
                    torch.testing.assert_close(
                        actual, expected.narrow(0, rank * 4, 4), rtol=0, atol=0
                    )
        torch.testing.assert_close(inputs.input_ids, original_ids, rtol=0, atol=0)

    def test_mtp_text_projection_without_position_ids(self):
        inputs = self.inputs([1, 2, 3, 4], None, [], [])
        inputs.combo_position_ids = inputs.input_ids[:0]
        inputs.input_hiddens = self.weight.new_zeros((4, 16))
        gather = Mock(side_effect=self.peer_gather)
        model = self.make_draft(1, gather)
        model.media_token_id = None
        actual = model._project_local_mtp_input(inputs)
        expected = self.expected(inputs.input_ids, [], [], tp=2)[2:]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gather.assert_called_once()

    def test_consecutive_chunks_run_real_embedding_and_native_mtp_projection(self):
        # Constant row values keep every expected projection exactly representable
        # in BF16, including media-token lookup and target image rows.
        self.weight = (
            torch.arange(16, device="cuda", dtype=torch.bfloat16)[:, None]
            .expand(16, 8)
            .contiguous()
            * 16
        )
        gather = Mock(
            side_effect=lambda local, *args, **kwargs: torch.cat((local, local))
        )
        targets = [self.make_model(tp=2, rank=rank) for rank in (0, 1)]
        drafts = [self.make_draft(rank, gather, previous_scale=2) for rank in (0, 1)]

        expected_target = torch.tensor(
            [0, 16, 32, 512, 544, 576, 608, 48, 16, 768, 800, 832, 0],
            device="cuda",
            dtype=torch.bfloat16,
        )[:, None].expand(13, 16)
        expected_mtp = torch.tensor(
            [16, 64, 240, 1200, 1264, 1328, 1264, 112, 208, 1712, 1776, 1664, 48],
            device="cuda",
            dtype=torch.bfloat16,
        )[:, None].expand(13, 16)
        images = [expected_target[3:7].clone(), expected_target[9:12].clone()]
        originals = [image.clone() for image in images]
        chunks = _consecutive_image_chunks(*images)
        with patch.object(
            embedding_module, "all_gather", side_effect=gather
        ) as default:
            for start, logical, target_fields, draft_fields in chunks:
                with self.subTest(chunk_start=start):
                    inputs = self.inputs(*target_fields)
                    original_ids = inputs.input_ids.clone()
                    hidden = torch.cat(
                        [
                            model._forward_layers(None, inputs, {}, gather_output=False)
                            for model in targets
                        ]
                    )
                    rows = slice(start, start + logical)
                    torch.testing.assert_close(
                        hidden[:logical], expected_target[rows], rtol=0, atol=0
                    )
                    torch.testing.assert_close(inputs.input_ids, original_ids)

                    inputs = self.inputs(*draft_fields)
                    # C++ pads the target hidden rows with zeros for the draft.
                    inputs.input_hiddens = hidden.clone()
                    inputs.input_hiddens[logical:].zero_()
                    original_ids = inputs.input_ids.clone()
                    actual = torch.cat(
                        [model._project_local_mtp_input(inputs) for model in drafts]
                    )
                    torch.testing.assert_close(
                        actual[:logical], expected_mtp[rows], rtol=0, atol=0
                    )
                    torch.testing.assert_close(inputs.input_ids, original_ids)
        for current, original in zip(images, originals):
            torch.testing.assert_close(current, original, rtol=0, atol=0)
        self.assertEqual(default.call_count, 10)
        self.assertEqual(gather.call_count, 20)

    def test_text_embedding_keeps_graph_capture_without_multimodal_work(self):
        for cls in (KimiK3Model, KimiK3MtpModel):
            for mask in (None, []):
                with self.subTest(model=cls.__name__, mask=mask):
                    model = self.make_model(cls)
                    model.media_token_id = None
                    inputs = self.inputs([1, 2, 3, 4], mask, [], [])
                    inputs.multimodal_inputs = TextOnlyMultimodalInputs()
                    with (
                        patch.object(
                            model.multimodal_embedding_injector,
                            "forward",
                            side_effect=AssertionError(
                                "text must bypass the multimodal injector"
                            ),
                        ),
                        patch(
                            "torch.Tensor.masked_fill",
                            side_effect=AssertionError(
                                "text must not restore media IDs"
                            ),
                        ),
                    ):
                        warmup = torch.cuda.Stream()
                        warmup.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(warmup):
                            for _ in range(3):
                                model._embed_inputs(inputs)
                        torch.cuda.current_stream().wait_stream(warmup)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            actual = model._embed_inputs(inputs)
                        graph.replay()
                    torch.testing.assert_close(
                        actual,
                        self.weight.index_select(0, inputs.input_ids.to(torch.long)),
                        rtol=0,
                        atol=0,
                    )

    def test_multimodal_without_mask_fails_before_embedding_kernel(self):
        for cls in (KimiK3Model, KimiK3MtpModel):
            for mask in (None, [], [0], [[0, 1]]):
                with self.subTest(model=cls.__name__, mask=mask):
                    model = self.make_model(cls)
                    inputs = self.inputs(
                        [2**31 - 1, 1],
                        mask,
                        [torch.ones((1, 8), device="cuda", dtype=torch.bfloat16)],
                        [0],
                    )
                    inputs.input_hiddens = torch.zeros_like(self.weight[:2])
                    with patch.object(model.embed_tokens, "forward") as embedding:
                        with self.assertRaisesRegex(ValueError, "text.*mask"):
                            if cls is KimiK3Model:
                                model._forward_layers(
                                    None, inputs, {}, gather_output=False
                                )
                            else:
                                model._project_local_mtp_input(inputs)
                        embedding.assert_not_called()

    def test_mtp_missing_media_id_fails_only_for_multimodal_input(self):
        model = self.make_model(KimiK3MtpModel)
        model.media_token_id = None
        inputs = self.inputs(
            [2**31 - 1, 1],
            [0, 1],
            [torch.ones((1, 8), device="cuda", dtype=torch.bfloat16)],
            [0],
        )
        inputs.input_hiddens = torch.zeros_like(self.weight[:2])
        original_ids = inputs.input_ids.clone()
        with patch.object(model.embed_tokens, "forward") as embedding:
            with self.assertRaisesRegex(ValueError, "media_placeholder_token_id"):
                model._project_local_mtp_input(inputs)
            embedding.assert_not_called()
        torch.testing.assert_close(inputs.input_ids, original_ids, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
