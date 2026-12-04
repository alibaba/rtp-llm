import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from rtp_llm.models_py.model_desc.generic_moe import DecodeLayerOutput, GenericMoeModel
from rtp_llm.ops import ParallelismConfig, RoleType
from torch import nn

_PACKAGE = "rtp_llm.models_py.model_desc.generic_moe."


class _Layer(nn.Module):
    def __init__(self, step, events):
        super().__init__()
        self.step = step
        self.events = events

    def forward(self, hidden, residual, fmha, **kwargs):
        cmp = kwargs["enable_cmp"]
        self.events.append(("layer", self.step - 1, cmp, kwargs["kv_cache"]))
        # Later layers overwrite the same storage. Capture must materialize
        # each boundary, not retain a view of a live decoder intermediate.
        increment = self.step * (2 if cmp else 1)
        hidden.add_(increment)
        residual.add_(10 * increment)
        return DecodeLayerOutput(hidden, residual)


class _FinalNorm(nn.Module):
    def forward(self, hidden, residual):
        return (hidden + residual) / 2, residual


class _LayeredCache:
    def __init__(self, events):
        self.events = events
        self.active = False

    def begin_forward(self, fmha):
        self.active = True
        self.events.append(("begin",))

    def before_layer(self, layer):
        self.events.append(("before", layer))

    def end_forward(self, failed):
        self.events.append(("end", failed))
        self.active = False


class GenericMoeDSparkCaptureTest(unittest.TestCase):
    def make_model(self, aux_ids=(0, 2), events=None):
        events = [] if events is None else events
        config = SimpleNamespace(
            model_type="glm_5",
            num_layers=3,
            vocab_size=8,
            hidden_size=4,
            layernorm_eps=1e-6,
            capture_aux_hidden_layer_ids=list(aux_ids),
        )
        embedding = nn.Embedding(8, 4).requires_grad_(False)
        with torch.no_grad():
            embedding.weight.copy_(torch.arange(32).reshape(8, 4))
        with (
            patch(_PACKAGE + "Embedding", return_value=embedding),
            patch(_PACKAGE + "RMSResNorm", return_value=_FinalNorm()),
            patch(
                _PACKAGE + "GenericMoeDecoderLayer",
                side_effect=lambda *args, **kwargs: _Layer(args[4] + 1, events),
            ),
        ):
            weights = Mock(weights=[{}, {}, {}], global_weights={})
            return GenericMoeModel(config, ParallelismConfig(), weights, None, 4)

    def forward(self, model, tokens=(0, 1), verify=False, cmp=False, progress=None):
        attn = SimpleNamespace(
            is_prefill=not verify,
            is_target_verify=verify,
            kv_cache_kernel_block_id_device_by_group=None,
        )
        inputs = SimpleNamespace(
            input_ids=torch.tensor(tokens, dtype=torch.long),
            attention_inputs=attn,
            prefill_layer_progress=progress,
        )
        fmha = SimpleNamespace(attn_inputs=attn, fmha_params=None)
        with (
            patch(_PACKAGE + "should_enable_glm5_cmp", return_value=cmp),
            patch("rtp_llm.models_py.modules.dsv4._record_tensor.ENABLED", False),
        ):
            outputs = model(inputs, fmha)
        self.assertIs(fmha.pinned_mla_groups, model.pinned_mla_groups)
        self.assertIs(fmha.layered_prefill_cache, model.layered_prefill_cache)
        return outputs

    def test_layer_outputs_include_residual_for_plain_and_cmp_paths(self):
        for cmp in (False, True):
            with self.subTest(cmp=cmp):
                events = []
                model = self.make_model(events=events)
                outputs = self.forward(model, cmp=cmp)
                embedded = model.embed_tokens(torch.tensor([0, 1]))
                factor = 2 if cmp else 1
                expected = torch.cat(
                    (embedded + 11 * factor, embedded + 66 * factor), dim=-1
                )
                torch.testing.assert_close(outputs.mtp_target_hidden_states, expected)
                torch.testing.assert_close(
                    outputs.hidden_states, (embedded + 66 * factor) / 2
                )
                self.assertEqual([event[2] for event in events], [cmp] * 3)
                torch.testing.assert_close(
                    model.get_mtp_target_hidden_states(1), expected[:1]
                )
                with self.assertRaisesRegex(RuntimeError, "captured rows"):
                    model.get_mtp_target_hidden_states(3)

    def test_verify_buffer_survives_prompt_growth_and_batch_shrink(self):
        model = self.make_model()
        verify = self.forward(model, verify=True).mtp_target_hidden_states
        snapshot = verify.clone()
        self.forward(model, tokens=(0, 1, 2, 3), verify=False)
        torch.testing.assert_close(verify, snapshot)
        smaller = self.forward(model, tokens=(2,), verify=True).mtp_target_hidden_states
        self.assertEqual(smaller.data_ptr(), verify.data_ptr())
        self.assertEqual(tuple(smaller.shape), (1, 8))
        embedded = model.embed_tokens(torch.tensor([2]))
        torch.testing.assert_close(
            smaller, torch.cat((embedded + 11, embedded + 66), dim=-1)
        )

    def test_empty_rank_retains_feature_width(self):
        model = self.make_model()
        outputs = self.forward(model, tokens=())
        self.assertEqual(tuple(outputs.hidden_states.shape), (0, 4))
        self.assertEqual(tuple(outputs.mtp_target_hidden_states.shape), (0, 8))
        self.assertEqual(tuple(model.get_mtp_target_hidden_states(-1).shape), (0, 8))

    def test_unconfigured_model_preserves_ordinary_cp_mtp_hidden(self):
        model = self.make_model(aux_ids=())
        model._cp_mtp_handoff_enabled = True
        outputs = self.forward(model)
        torch.testing.assert_close(
            model.get_mtp_target_hidden_states(-1), outputs.hidden_states
        )
        self.assertIsNone(model._mtp_aux_capture_buffer)
        self.assertIsNone(outputs.mtp_target_hidden_states)

    def test_cp_handoff_prefers_auxiliary_rank_local_rows(self):
        model = self.make_model()
        model._cp_mtp_handoff_enabled = True
        outputs = self.forward(model, tokens=(0, 1, 2, 3))
        torch.testing.assert_close(
            model.get_mtp_target_hidden_states(-1), outputs.mtp_target_hidden_states
        )
        torch.testing.assert_close(model._cp_mtp_hidden, outputs.hidden_states)
        self.assertEqual(tuple(model.get_mtp_target_hidden_states(-1).shape), (4, 8))

    def test_layered_prefetch_and_progress_lifecycle_are_preserved(self):
        events = []
        model = self.make_model(events=events)
        model.layered_prefill_cache = _LayeredCache(events)
        model.kv_cache = SimpleNamespace(get_layer_cache=lambda i: f"cache_{i}")
        self.forward(model, cmp=True, progress=lambda i: events.append(("progress", i)))
        self.assertEqual(
            events,
            [("begin",), ("progress", -1)]
            + [
                event
                for i in range(3)
                for event in (
                    ("before", i),
                    ("layer", i, False, f"cache_{i}"),
                    ("progress", i),
                )
            ]
            + [("end", False)],
        )
        self.assertFalse(model.layered_prefill_cache.active)

    def test_layered_cache_cleanup_on_decoder_failure(self):
        events = []
        model = self.make_model(events=events)
        model.layered_prefill_cache = _LayeredCache(events)
        with patch.object(
            model.layers[1], "forward", side_effect=RuntimeError("layer")
        ):
            with self.assertRaisesRegex(RuntimeError, "layer"):
                self.forward(model)
        self.assertEqual(events[-1], ("end", True))
        self.assertFalse(model.layered_prefill_cache.active)
        self.assertIsNone(model._mtp_target_hidden_states)

    def test_missing_configured_layer_does_not_publish_partial_features(self):
        model = self.make_model()
        model.layers = nn.ModuleList(list(model.layers)[:2])
        with self.assertRaisesRegex(RuntimeError, "missed configured layers"):
            self.forward(model)
        self.assertIsNone(model._mtp_target_hidden_states)

    def test_rejects_invalid_layer_ids(self):
        for ids in ((2, 0), (0, 0), (-1,), (3,)):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "layer IDs"):
                self.make_model(aux_ids=ids)

    def test_auxiliary_capture_validates_cp_role_and_pp(self):
        model = self.make_model()
        model.parallelism_config = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: True),
            role_type=RoleType.PREFILL,
            pp_size=1,
        )
        model._validate_aux_hidden_capture_config()
        for cp, role, pp, message in (
            (True, RoleType.PDFUSION, 1, "RoleType.PREFILL"),
            (False, RoleType.PDFUSION, 2, "pp_size=1"),
        ):
            model.parallelism_config = SimpleNamespace(
                prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp),
                role_type=role,
                pp_size=pp,
            )
            with (
                self.subTest(cp=cp, role=role, pp=pp),
                self.assertRaisesRegex(ValueError, message),
            ):
                model._validate_aux_hidden_capture_config()


if __name__ == "__main__":
    unittest.main()
