import json
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, main, mock

import torch
from torch.nn import functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.layers.linear import LinearBase
from rtp_llm.models_py.model_loader import NewLoaderConfig
from rtp_llm.models_py.new_models.bert.language import BertEncoderOwner
from rtp_llm.models_py.quant_methods.base import QuantizationConfig
from rtp_llm.ops import ActivationType, ParallelismConfig
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs, get_typemeta

_ZERO_LAYER_HIDDEN_SIZE = 4
_VOCAB_SIZE = 8
_ONE_LAYER_HIDDEN_SIZE = 128


class _UnusedFmhaImpl:
    """Fail explicitly if a zero-layer test unexpectedly reaches attention."""

    def forward(self, *_args, **_kwargs):
        raise AssertionError("zero-layer BertEncoderOwner must not invoke FMHA")


_FMHA_NOT_USED = _UnusedFmhaImpl()


def _build_word_embedding(
    *,
    dtype: torch.dtype = torch.float16,
    hidden_size: int = _ZERO_LAYER_HIDDEN_SIZE,
) -> torch.Tensor:
    # Keep every row distinguishable after BF16 conversion. A flat low-precision
    # arange loses unit increments at large hidden sizes and can let a wrong-row
    # lookup satisfy the oracle.
    rows = torch.arange(_VOCAB_SIZE, dtype=torch.float32, device="cuda").unsqueeze(1)
    columns = (
        torch.arange(hidden_size, dtype=torch.float32, device="cuda") % 16
    ).unsqueeze(0)
    return (rows * 0.5 + columns / 64).to(dtype)


def _build_inputs(
    *,
    with_text_tokens_mask: bool = True,
    dtype: torch.dtype = torch.float16,
    hidden_size: int = _ZERO_LAYER_HIDDEN_SIZE,
) -> PyModelInputs:
    inputs = PyModelInputs()
    inputs.input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    inputs.bert_embedding_inputs.combo_position_ids = torch.tensor(
        [0, 1, 2, 3], dtype=torch.int32, device="cuda"
    )
    inputs.bert_embedding_inputs.position_encoding = torch.zeros(
        (4, hidden_size), dtype=dtype, device="cuda"
    )
    inputs.bert_embedding_inputs.combo_tokens_type_ids = torch.zeros(
        4, dtype=torch.int32, device="cuda"
    )
    inputs.bert_embedding_inputs.token_type_embedding = torch.zeros(
        (2, hidden_size), dtype=dtype, device="cuda"
    )
    if with_text_tokens_mask:
        inputs.embedding_inputs.text_tokens_mask = torch.ones(
            4, dtype=torch.int32, device="cuda"
        )
    return inputs


class BertMultimodalEmbeddingTest(TestCase):
    """Covers multimodal injection, deferred bias, and pooled output rows on BertEncoderOwner."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")

    def _make_config_dir(
        self,
        *,
        num_layers: int,
        hidden_size: int,
        max_position_embeddings: int = 16,
        type_vocab_size: int = 2,
    ) -> str:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        (Path(tmpdir.name) / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": num_layers,
                    "hidden_size": hidden_size,
                    "vocab_size": _VOCAB_SIZE,
                    "max_position_embeddings": max_position_embeddings,
                    "type_vocab_size": type_vocab_size,
                    "position_embedding_type": "absolute",
                }
            )
        )
        return tmpdir.name

    def _build_model(
        self,
        *,
        dtype: torch.dtype = torch.float16,
        hidden_size: int = _ZERO_LAYER_HIDDEN_SIZE,
    ) -> BertEncoderOwner:
        config = ModelConfig()
        config.ckpt_path = self._make_config_dir(
            num_layers=0,
            hidden_size=hidden_size,
            max_position_embeddings=8,
            type_vocab_size=2,
        )
        config.num_layers = 0
        config.hidden_size = hidden_size
        config.vocab_size = _VOCAB_SIZE
        config.max_seq_len = 8
        config.layernorm_eps = 1e-5

        load = NewLoaderConfig(
            compute_dtype=dtype,
            device="cuda",
            parallelism_config=ParallelismConfig(),
            attn_tp_size=1,
            attn_tp_rank=0,
            ffn_tp_size=1,
            ffn_tp_rank=0,
            max_generate_batch_size=1,
            quant_config=QuantizationConfig("none"),
            resident_construction={"input_rows": _VOCAB_SIZE, "input_major": False},
        )
        model = BertEncoderOwner(config, load)
        state = {
            "embeddings.word_embeddings.weight": _build_word_embedding(
                dtype=dtype, hidden_size=hidden_size
            ).cpu(),
            "embeddings.position_embeddings.weight": torch.zeros(
                (8, hidden_size), dtype=dtype
            ),
            "embeddings.token_type_embeddings.weight": torch.zeros(
                (2, hidden_size), dtype=dtype
            ),
            "embeddings.LayerNorm.weight": torch.ones(hidden_size, dtype=dtype),
            "embeddings.LayerNorm.bias": torch.zeros(hidden_size, dtype=dtype),
        }
        model.load_weights(state)
        model.to("cuda")
        self.assertEqual(len(model.encoder.layer), 0)
        return model

    def _build_encoder_model(
        self, *, num_layers: int = 1, quantized: bool = False
    ) -> BertEncoderOwner:
        dtype = torch.bfloat16 if quantized else torch.float16
        hidden_size = _ONE_LAYER_HIDDEN_SIZE
        inter_size = hidden_size * 2
        config = ModelConfig()
        config.ckpt_path = self._make_config_dir(
            num_layers=num_layers,
            hidden_size=hidden_size,
            max_position_embeddings=64,
            type_vocab_size=2,
        )
        config.num_layers = num_layers
        config.hidden_size = hidden_size
        config.vocab_size = _VOCAB_SIZE
        config.inter_size = inter_size
        config.max_seq_len = 64
        config.layernorm_eps = 1e-5
        config.activation_type = ActivationType.Gelu
        config.attn_config.head_num = 1
        config.attn_config.kv_head_num = 1
        config.attn_config.size_per_head = hidden_size
        config.attn_config.tokens_per_block = 64
        config.attn_config.kernel_tokens_per_block = 64
        config.use_kvcache = False

        quant_config = QuantizationConfig(
            "fp8_block_online" if quantized else "none"
        )
        load = NewLoaderConfig(
            compute_dtype=dtype,
            device="cuda",
            parallelism_config=ParallelismConfig(),
            attn_tp_size=1,
            attn_tp_rank=0,
            ffn_tp_size=1,
            ffn_tp_rank=0,
            max_generate_batch_size=2,
            quant_config=quant_config,
            resident_construction={"input_rows": _VOCAB_SIZE, "input_major": False},
        )
        model = BertEncoderOwner(config, load)

        generator = torch.Generator(device="cpu").manual_seed(7)
        state = {
            "embeddings.word_embeddings.weight": torch.randn(
                (config.vocab_size, hidden_size), generator=generator, dtype=dtype
            ),
            "embeddings.position_embeddings.weight": torch.zeros(
                (64, hidden_size), dtype=dtype
            ),
            "embeddings.token_type_embeddings.weight": torch.zeros(
                (2, hidden_size), dtype=dtype
            ),
            "embeddings.LayerNorm.weight": torch.ones(hidden_size, dtype=dtype),
            "embeddings.LayerNorm.bias": torch.zeros(hidden_size, dtype=dtype),
        }
        q_w = torch.randn((hidden_size, hidden_size), generator=generator, dtype=dtype) * 0.02
        k_w = torch.randn((hidden_size, hidden_size), generator=generator, dtype=dtype) * 0.02
        v_w = torch.randn((hidden_size, hidden_size), generator=generator, dtype=dtype) * 0.02
        o_w = torch.randn((hidden_size, hidden_size), generator=generator, dtype=dtype) * 0.02
        up_w = torch.randn((inter_size, hidden_size), generator=generator, dtype=dtype) * 0.02
        down_w = torch.randn((hidden_size, inter_size), generator=generator, dtype=dtype) * 0.02
        if num_layers > 1:
            q_b = torch.randn(hidden_size, generator=generator, dtype=dtype) * 0.01
            k_b = torch.randn(hidden_size, generator=generator, dtype=dtype) * 0.01
            v_b = torch.randn(hidden_size, generator=generator, dtype=dtype) * 0.01
            o_b = torch.randn(hidden_size, generator=generator, dtype=dtype) * 0.01
            up_b = torch.randn(inter_size, generator=generator, dtype=dtype) * 0.01
            down_b = torch.randn(hidden_size, generator=generator, dtype=dtype) * 0.01
        else:
            q_b = torch.zeros(hidden_size, dtype=dtype)
            k_b = torch.zeros(hidden_size, dtype=dtype)
            v_b = torch.zeros(hidden_size, dtype=dtype)
            o_b = torch.zeros(hidden_size, dtype=dtype)
            up_b = torch.zeros(inter_size, dtype=dtype)
            down_b = torch.zeros(hidden_size, dtype=dtype)

        for layer_index in range(num_layers):
            prefix = f"encoder.layer.{layer_index}."
            state[prefix + "attention.self.query.weight"] = q_w.clone()
            state[prefix + "attention.self.query.bias"] = q_b.clone()
            state[prefix + "attention.self.key.weight"] = k_w.clone()
            state[prefix + "attention.self.key.bias"] = k_b.clone()
            state[prefix + "attention.self.value.weight"] = v_w.clone()
            state[prefix + "attention.self.value.bias"] = v_b.clone()
            state[prefix + "attention.output.dense.weight"] = o_w.clone()
            state[prefix + "attention.output.dense.bias"] = o_b.clone()
            state[prefix + "attention.output.LayerNorm.weight"] = torch.ones(
                hidden_size, dtype=dtype
            )
            state[prefix + "attention.output.LayerNorm.bias"] = torch.zeros(
                hidden_size, dtype=dtype
            )
            state[prefix + "intermediate.dense.weight"] = up_w.clone()
            state[prefix + "intermediate.dense.bias"] = up_b.clone()
            state[prefix + "output.dense.weight"] = down_w.clone()
            state[prefix + "output.dense.bias"] = down_b.clone()
            state[prefix + "output.LayerNorm.weight"] = torch.ones(
                hidden_size, dtype=dtype
            )
            state[prefix + "output.LayerNorm.bias"] = torch.zeros(
                hidden_size, dtype=dtype
            )

        model.load_weights(state)
        model.to("cuda")
        for module in model.modules():
            if issubclass(type(module), LinearBase):
                module.process_weights_after_loading()
        return model

    def _build_encoder_inputs(
        self, *, dtype=torch.float16, lengths=(4,)
    ) -> PyModelInputs:
        hidden_size = _ONE_LAYER_HIDDEN_SIZE
        tokens = sum(lengths)
        inputs = PyModelInputs()
        inputs.input_ids = (
            torch.arange(1, tokens + 1, dtype=torch.int32, device="cuda") % _VOCAB_SIZE
        )
        inputs.bert_embedding_inputs.combo_position_ids = torch.cat(
            [
                torch.arange(length, dtype=torch.int32, device="cuda")
                for length in lengths
            ]
        )
        inputs.bert_embedding_inputs.position_encoding = torch.zeros(
            (max(lengths), hidden_size), dtype=dtype, device="cuda"
        )
        inputs.bert_embedding_inputs.combo_tokens_type_ids = torch.zeros(
            tokens, dtype=torch.int32, device="cuda"
        )
        inputs.bert_embedding_inputs.token_type_embedding = torch.zeros(
            (2, hidden_size), dtype=dtype, device="cuda"
        )
        attention_inputs = PyAttentionInputs()
        attention_inputs.is_prefill = True
        attention_inputs.input_lengths = torch.tensor(
            lengths, dtype=torch.int32, device="cpu"
        ).pin_memory()
        attention_inputs.sequence_lengths = torch.empty(
            0, dtype=torch.int32, device="cpu"
        ).pin_memory()
        attention_inputs.prefix_lengths = torch.zeros(
            len(lengths), dtype=torch.int32, device="cpu"
        ).pin_memory()
        attention_inputs.cu_seqlens_device = torch.tensor(
            [0, *accumulate(lengths)], dtype=torch.int32, device="cuda"
        )
        attention_inputs.dtype = get_typemeta(
            torch.empty(1, dtype=dtype, device="cuda")
        )
        inputs.attention_inputs = attention_inputs
        return inputs

    def test_forward_splices_post_layernorm_features_and_preserves_text(self):
        model = self._build_model()
        baseline_inputs = _build_inputs(with_text_tokens_mask=False)
        baseline = model.forward(
            baseline_inputs, fmha_impl=_FMHA_NOT_USED
        ).hidden_states

        multimodal_inputs = _build_inputs()
        first_feature = torch.tensor(
            [[9.0, 8.0, 7.0, 6.0]], dtype=torch.float16, device="cuda"
        )
        last_feature = torch.tensor(
            [[6.0, 7.0, 8.0, 9.0], [5.0, 4.0, 3.0, 2.0]],
            dtype=torch.float16,
            device="cuda",
        )
        multimodal_inputs.multimodal_inputs.multimodal_features = [
            first_feature,
            last_feature,
        ]
        multimodal_inputs.input_ids[0] = 123456
        multimodal_inputs.input_ids[2:] = torch.tensor(
            [-3, 741852], dtype=torch.int32, device="cuda"
        )
        multimodal_inputs.bert_embedding_inputs.combo_tokens_type_ids = torch.tensor(
            [-1, 0, -3, 741852], dtype=torch.int32, device="cuda"
        )
        multimodal_inputs.embedding_inputs.text_tokens_mask = torch.tensor(
            [0, 1, 0, 0], dtype=torch.int32, device="cuda"
        )
        multimodal_inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [0, 2], dtype=torch.int32, device="cuda"
        )
        output = model.forward(
            multimodal_inputs, fmha_impl=_FMHA_NOT_USED
        ).hidden_states

        torch.testing.assert_close(output[0:1], first_feature)
        torch.testing.assert_close(output[2:4], last_feature)
        torch.testing.assert_close(output[1:2], baseline[1:2])

    def test_multimodal_producer_contract_matches_full_reference_oracle(self):
        """Check text and producer-owned image rows against independent formulas."""
        model = self._build_model()
        inputs = _build_inputs()

        word_embedding = _build_word_embedding()
        position_encoding = torch.tensor(
            [
                [0.5, -0.5, 1.0, -1.0],
                [1.5, 0.25, -0.75, 0.5],
                [-0.25, 1.25, 0.75, -1.5],
                [2.0, -1.0, 0.5, 1.5],
            ],
            dtype=torch.float16,
            device="cuda",
        )
        token_type_embedding = torch.tensor(
            [
                [0.125, -0.25, 0.5, -0.75],
                [1.0, 0.75, -0.5, -0.25],
            ],
            dtype=torch.float16,
            device="cuda",
        )
        text_ln_weight = torch.tensor(
            [1.25, 0.75, 1.5, 0.5], dtype=torch.float16, device="cuda"
        )
        text_ln_bias = torch.tensor(
            [0.2, -0.3, 0.4, -0.1], dtype=torch.float16, device="cuda"
        )
        text_ln_eps = 1e-5
        input_embedding_scalar = 0.5

        with torch.no_grad():
            model.embeddings.LayerNorm.weight.copy_(text_ln_weight)
            model.embeddings.LayerNorm.bias.copy_(text_ln_bias)
            model.embeddings.LayerNorm.variance_epsilon = text_ln_eps
            model.embeddings.position_embeddings.weight[:4].copy_(position_encoding)
            model.embeddings.token_type_embeddings.weight[:2].copy_(
                token_type_embedding
            )
        inputs.input_ids = torch.tensor(
            [1, 123456, 3, 4], dtype=torch.int32, device="cuda"
        )
        inputs.bert_embedding_inputs.combo_position_ids = torch.tensor(
            [3, 2, 1, 0], dtype=torch.int32, device="cuda"
        )
        inputs.bert_embedding_inputs.position_encoding = position_encoding
        inputs.bert_embedding_inputs.combo_tokens_type_ids = torch.tensor(
            [1, 0, 1, 0], dtype=torch.int32, device="cuda"
        )
        inputs.bert_embedding_inputs.token_type_embedding = token_type_embedding
        inputs.bert_embedding_inputs.input_embedding_scalar = input_embedding_scalar
        inputs.embedding_inputs.text_tokens_mask = torch.tensor(
            [1, 0, 1, 1], dtype=torch.int32, device="cuda"
        )

        vision_input = torch.tensor(
            [[0.25, -0.5, 1.5]], dtype=torch.float32, device="cuda"
        )
        projector_weight = torch.tensor(
            [
                [1.0, -0.5, 0.25],
                [0.0, 0.5, 1.0],
                [-1.0, 0.25, 0.5],
                [0.75, 0.0, -0.25],
            ],
            dtype=torch.float32,
            device="cuda",
        )
        projector_bias = torch.tensor(
            [0.1, -0.2, 0.3, -0.4], dtype=torch.float32, device="cuda"
        )
        projector_ln_weight = torch.tensor(
            [0.5, 1.5, 2.0, 0.75], dtype=torch.float32, device="cuda"
        )
        projector_ln_bias = torch.tensor(
            [0.2, -0.1, 0.4, -0.3], dtype=torch.float32, device="cuda"
        )
        projector_ln_eps = 1e-5
        projected_feature = F.layer_norm(
            F.linear(vision_input, projector_weight, projector_bias),
            (_ZERO_LAYER_HIDDEN_SIZE,),
            projector_ln_weight,
            projector_ln_bias,
            projector_ln_eps,
        ).to(torch.float16)

        inputs.multimodal_inputs.multimodal_features = [projected_feature]
        inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [1], dtype=torch.int32, device="cuda"
        )

        actual = model.forward(inputs, fmha_impl=_FMHA_NOT_USED).hidden_states

        text_rows = torch.tensor([0, 2, 3], dtype=torch.long, device="cuda")
        text_input_ids = inputs.input_ids.index_select(0, text_rows).long()
        text_position_ids = (
            inputs.bert_embedding_inputs.combo_position_ids.index_select(
                0, text_rows
            ).long()
        )
        text_token_type_ids = (
            inputs.bert_embedding_inputs.combo_tokens_type_ids.index_select(
                0, text_rows
            ).long()
        )
        text_pre_ln = (
            word_embedding.index_select(0, text_input_ids) * input_embedding_scalar
            + position_encoding.index_select(0, text_position_ids)
            + token_type_embedding.index_select(0, text_token_type_ids)
        )
        expected_text = F.layer_norm(
            text_pre_ln.float(),
            (_ZERO_LAYER_HIDDEN_SIZE,),
            text_ln_weight.float(),
            text_ln_bias.float(),
            text_ln_eps,
        ).to(torch.float16)
        expected = torch.empty_like(actual)
        expected.index_copy_(0, text_rows, expected_text)
        expected[1:2].copy_(projected_feature)

        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

        image_position_and_type = position_encoding[2:3] + token_type_embedding[0:1]
        image_with_text_components = projected_feature + image_position_and_type
        self.assertFalse(torch.allclose(actual[1:2], image_with_text_components))

        doubly_normalized = F.layer_norm(
            projected_feature.float(),
            (_ZERO_LAYER_HIDDEN_SIZE,),
            text_ln_weight.float(),
            text_ln_bias.float(),
            text_ln_eps,
        ).to(torch.float16)
        self.assertFalse(torch.allclose(actual[1:2], doubly_normalized))

    def test_post_layernorm_features_flow_through_real_decoder_and_fmha(self):
        if torch.version.hip is not None:
            self.skipTest("real Bert FMHA coverage is CUDA-only")
        model = self._build_encoder_model()
        baseline_inputs = self._build_encoder_inputs()
        multimodal_inputs = self._build_encoder_inputs()
        multimodal_inputs.embedding_inputs.text_tokens_mask = torch.ones(
            4, dtype=torch.int32, device="cuda"
        )
        feature = torch.linspace(
            -1.0, 1.0, _ONE_LAYER_HIDDEN_SIZE, dtype=torch.float16, device="cuda"
        ).reshape(1, _ONE_LAYER_HIDDEN_SIZE)
        multimodal_inputs.input_ids[1] = 123456
        multimodal_inputs.embedding_inputs.text_tokens_mask[1] = 0
        multimodal_inputs.multimodal_inputs.multimodal_features = [feature]
        multimodal_inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [1], dtype=torch.int32, device="cuda"
        )

        decoder_inputs = []
        hook = model.encoder.layer["0"].register_forward_pre_hook(
            lambda _module, args: decoder_inputs.append(args[0].detach().clone())
        )
        try:
            baseline = model.forward(baseline_inputs).hidden_states
            actual = model.forward(multimodal_inputs).hidden_states
        finally:
            hook.remove()

        self.assertEqual(len(decoder_inputs), 2)
        baseline_decoder_input, multimodal_decoder_input = decoder_inputs
        torch.testing.assert_close(multimodal_decoder_input[1:2], feature)
        text_rows = torch.tensor([0, 2, 3], device="cuda")
        torch.testing.assert_close(
            multimodal_decoder_input[text_rows], baseline_decoder_input[text_rows]
        )
        self.assertTrue(torch.isfinite(actual).all())
        self.assertFalse(torch.allclose(actual, baseline))

    def test_handler_negotiates_first_or_last_rows_and_can_require_full_output(self):
        from rtp_llm.utils.tensor_utils import first_token_indices, last_token_indices

        if torch.version.hip is not None:
            self.skipTest("real Bert FMHA coverage is CUDA-only")
        model = self._build_encoder_model()
        first = SimpleNamespace(pooled_row_indices=first_token_indices)
        self.assertIsNone(
            model.get_pooled_embedding_forward(first)
        )  # Plain FP16 linear.
        with mock.patch.object(
            LinearBase,
            "supports_output_rows",
            new_callable=mock.PropertyMock,
            return_value=True,
        ):
            self.assertIsNone(model.get_pooled_embedding_forward(object()))
            inputs = self._build_encoder_inputs()
            full = model.forward(inputs).hidden_states
            for indices, expected in (
                (first_token_indices, 0),
                (last_token_indices, -1),
            ):
                forward = model.get_pooled_embedding_forward(
                    SimpleNamespace(pooled_row_indices=indices)
                )
                torch.testing.assert_close(
                    forward(inputs).hidden_states,
                    full[[expected]],
                    atol=1e-3,
                    rtol=1e-3,
                )

    def test_pooling_falls_back_for_tp_and_unsupported_projections(self):
        model = self._build_encoder_model()
        handler = SimpleNamespace(pooled_row_indices=lambda lengths: lengths)
        self.assertIsNone(model.get_pooled_embedding_forward(handler))
        self.assertIsNone(self._build_model().get_pooled_embedding_forward(handler))
        layer = model.encoder.layer[str(model.config.num_layers - 1)]

        with mock.patch.object(
            LinearBase,
            "supports_output_rows",
            new_callable=mock.PropertyMock,
            return_value=True,
        ):
            self.assertTrue(model.supports_pooled_embedding)
            self.assertIsNotNone(model.get_pooled_embedding_forward(handler))
            for attn_tp, ffn_tp in ((2, 1), (1, 2)):
                with self.subTest(attn_tp=attn_tp, ffn_tp=ffn_tp), mock.patch.object(
                    layer.attn_output, "tp_size", attn_tp
                ), mock.patch.object(
                    model,
                    "parallelism_config",
                    SimpleNamespace(get_ffn_tp_size=lambda: ffn_tp),
                ):
                    self.assertFalse(model.supports_pooled_embedding)
                    self.assertIsNone(model.get_pooled_embedding_forward(handler))
            for name in ("attn_output", "intermediate", "output"):
                with self.subTest(projection=name), mock.patch.object(
                    layer, name, torch.nn.Identity()
                ):
                    self.assertFalse(model.supports_pooled_embedding)
                    self.assertIsNone(model.get_pooled_embedding_forward(handler))

    def test_row_parallel_deferred_bias_preserves_tp_reduction(self):
        layer = self._build_encoder_model().encoder.layer["0"]
        for label, projection in (
            ("attn_output", layer.attn_output),
            ("output", layer.output),
        ):
            with self.subTest(projection=label):
                hidden = torch.randn(
                    (4, projection.input_size), dtype=torch.float16, device="cuda"
                )
                with torch.no_grad():
                    projection.bias.copy_(
                        torch.linspace(
                            -0.1,
                            0.1,
                            projection.output_size,
                            dtype=torch.float16,
                            device="cuda",
                        )
                    )
                full = projection(hidden)
                without_bias, deferred_bias = projection.forward_without_output_bias(
                    hidden
                )
                self.assertIs(deferred_bias, projection.bias)
                torch.testing.assert_close(
                    without_bias + deferred_bias, full, rtol=1e-3, atol=1e-3
                )

                expected_tp = (
                    projection.quant_method.apply(projection, hidden, None) * 2
                    + projection.bias
                )
                with mock.patch.object(projection, "tp_size", 2), mock.patch(
                    "rtp_llm.models_py.distributed.collective_torch.all_reduce",
                    side_effect=lambda x, group: x * 2,
                ) as reduce:
                    actual_tp, tp_deferred_bias = (
                        projection.forward_without_output_bias(hidden)
                    )
                reduce.assert_called_once()
                self.assertIsNone(tp_deferred_bias)
                torch.testing.assert_close(actual_tp, expected_tp, rtol=0, atol=0)

    def _assert_two_layer_selected_rows(self, model, *, dtype, automatic=False):
        inputs = self._build_encoder_inputs(dtype=dtype, lengths=(2, 3))
        rows = torch.tensor([4, 0, 4], dtype=torch.long, device="cuda")
        full = model.forward(inputs).hidden_states
        with ExitStack() as stack:
            calls = []
            for layer in model.encoder.layer.values():
                calls.append(
                    (
                        stack.enter_context(
                            mock.patch.object(
                                layer,
                                "_attention_context",
                                wraps=layer._attention_context,
                            )
                        ),
                        stack.enter_context(
                            mock.patch.object(
                                layer.attn_output,
                                "forward_without_bias",
                                wraps=layer.attn_output.forward_without_bias,
                            )
                        ),
                        stack.enter_context(
                            mock.patch.object(
                                layer,
                                "_mlp_without_output_bias",
                                wraps=layer._mlp_without_output_bias,
                            )
                        ),
                    )
                )
            if automatic:
                self.assertTrue(model.supports_pooled_embedding)
                forward = model.get_pooled_embedding_forward(
                    SimpleNamespace(pooled_row_indices=lambda lengths: rows)
                )
                self.assertIsNotNone(forward)
                compact = forward(inputs).hidden_states
            else:
                compact = model.forward(inputs, output_rows=rows).hidden_states

        for index, (attention, output_projection, mlp) in enumerate(calls):
            for call in (attention, output_projection, mlp):
                call.assert_called_once()
            self.assertEqual(attention.call_args.args[0].size(0), 5)
            expected_rows = 5 if index == 0 else rows.numel()
            self.assertEqual(output_projection.call_args.args[0].size(0), expected_rows)
            self.assertEqual(mlp.call_args.args[0].size(0), expected_rows)
        tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(
            compact, full.index_select(0, rows), atol=tolerance, rtol=tolerance
        )

    def test_final_layer_computes_only_requested_rows_after_full_attention(self):
        if torch.version.hip is not None:
            self.skipTest("real Bert FMHA coverage is CUDA-only")
        self._assert_two_layer_selected_rows(
            self._build_encoder_model(num_layers=2), dtype=torch.float16
        )

    def test_sm120_fp8_automatically_selects_rows_only_in_the_final_layer(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("automatic FP8 BERT output rows require CUDA SM120")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm

        if not has_deep_gemm():
            self.skipTest("DeepGEMM is not installed")
        self._assert_two_layer_selected_rows(
            self._build_encoder_model(num_layers=2, quantized=True),
            dtype=torch.bfloat16,
            automatic=True,
        )

    def test_forward_rejects_nonempty_mask_without_multimodal_features(self):
        model = self._build_model()
        masked_inputs = _build_inputs()
        masked_inputs.embedding_inputs.text_tokens_mask = torch.tensor(
            [0, 1, 0, 1], dtype=torch.int32, device="cuda"
        )
        with self.assertRaisesRegex(
            ValueError,
            "features, locations, and text_tokens_mask must be provided together",
        ):
            model.forward(masked_inputs, fmha_impl=_FMHA_NOT_USED)

    def test_forward_rejects_multimodal_features_without_mask(self):
        model = self._build_model()
        inputs = _build_inputs(with_text_tokens_mask=False)
        self.assertIsNone(inputs.embedding_inputs.text_tokens_mask)
        inputs.multimodal_inputs.multimodal_features = [
            torch.ones((1, 4), dtype=torch.float16, device="cuda")
        ]
        inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [0], dtype=torch.int32, device="cuda"
        )
        with self.assertRaisesRegex(ValueError, "must be provided together"):
            model.forward(inputs, fmha_impl=_FMHA_NOT_USED)

    def test_forward_rejects_multimodal_features_with_empty_mask(self):
        model = self._build_model()
        inputs = _build_inputs()
        inputs.multimodal_inputs.multimodal_features = [
            torch.ones((1, 4), dtype=torch.float16, device="cuda")
        ]
        inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [0], dtype=torch.int32, device="cuda"
        )
        inputs.embedding_inputs.text_tokens_mask = torch.empty(
            0, dtype=torch.int32, device="cuda"
        )

        with self.assertRaisesRegex(ValueError, "must be provided together"):
            model.forward(inputs, fmha_impl=_FMHA_NOT_USED)

    def test_forward_rejects_locations_without_features_and_mask(self):
        model = self._build_model()
        inputs = _build_inputs(with_text_tokens_mask=False)
        inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [0], dtype=torch.int32, device="cuda"
        )

        with self.assertRaisesRegex(ValueError, "must be provided together"):
            model.forward(inputs, fmha_impl=_FMHA_NOT_USED)


if __name__ == "__main__":
    main()
