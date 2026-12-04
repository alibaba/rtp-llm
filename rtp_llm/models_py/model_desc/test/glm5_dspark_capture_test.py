import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.glm5 import DecodeLayerOutput, Glm5MoeModel
from rtp_llm.ops import ParallelismConfig


class _Layer(nn.Module):
    def __init__(self, step):
        super().__init__()
        self.step = step

    def forward(self, hidden, residual, fmha, **kwargs):
        return DecodeLayerOutput(hidden + self.step, residual + 10 * self.step)


class _FinalNorm(nn.Module):
    def forward(self, hidden, residual):
        return (hidden + residual) / 2, residual


class Glm5DSparkCaptureTest(unittest.TestCase):
    def make_model(self, aux_ids=(0, 2), capture_ids=()):
        config = SimpleNamespace(
            is_mtp=False,
            num_layers=3,
            vocab_size=8,
            hidden_size=4,
            layernorm_eps=1e-6,
            hidden_state_capture_layer_ids=list(capture_ids),
            capture_aux_hidden_layer_ids=list(aux_ids),
        )
        embedding = nn.Embedding(8, 4).requires_grad_(False)
        with torch.no_grad():
            embedding.weight.copy_(torch.arange(32).reshape(8, 4))
        package = "rtp_llm.models_py.model_desc.glm5."
        with (
            patch(package + "Embedding", return_value=embedding),
            patch(package + "RMSResNorm", return_value=_FinalNorm()),
            patch(
                package + "Glm5MoeDecoderLayer",
                side_effect=lambda *args, **kwargs: _Layer(args[4] + 1),
            ),
        ):
            weights = Mock(weights=[{}, {}, {}], global_weights={})
            return Glm5MoeModel(config, ParallelismConfig(), weights, None, 4)

    def forward(self, model, tokens=(0, 1), verify=False, capture=False):
        attn = SimpleNamespace(is_prefill=not verify, is_target_verify=verify)
        inputs = SimpleNamespace(
            input_ids=torch.tensor(tokens),
            capture_hidden_states=capture,
            expert_token_counts=None,
            attention_inputs={"default": attn, "indexer_kv": attn},
        )
        fmha = {
            "default": SimpleNamespace(attn_inputs=attn),
            "indexer_kv": SimpleNamespace(attn_inputs=attn),
        }
        with patch(
            "rtp_llm.models_py.model_desc.glm5.should_enable_glm5_cmp",
            return_value=False,
        ):
            return model(inputs, fmha)

    def test_layer_outputs_include_residual_before_final_norm(self):
        model = self.make_model()
        outputs = self.forward(model)
        embedded = model.embed_tokens(torch.tensor([0, 1]))
        expected = torch.cat((embedded + 11, embedded + 66), dim=-1)
        torch.testing.assert_close(outputs.mtp_target_hidden_states, expected)
        torch.testing.assert_close(outputs.hidden_states, (embedded + 66) / 2)
        torch.testing.assert_close(model.get_mtp_target_hidden_states(1), expected[:1])
        with self.assertRaisesRegex(RuntimeError, "captured rows"):
            model.get_mtp_target_hidden_states(3)

    def test_verify_buffer_survives_prompt_growth_and_batch_shrink(self):
        model = self.make_model()
        verify = self.forward(model, verify=True).mtp_target_hidden_states
        verify_snapshot = verify.clone()
        self.forward(model, tokens=(0, 1, 2, 3), verify=False)
        torch.testing.assert_close(verify, verify_snapshot)
        smaller = self.forward(model, tokens=(2,), verify=True).mtp_target_hidden_states
        self.assertEqual(smaller.data_ptr(), verify.data_ptr())
        self.assertEqual(smaller.shape, (1, 8))
        embedded = model.embed_tokens(torch.tensor([2]))
        torch.testing.assert_close(
            smaller, torch.cat((embedded + 11, embedded + 66), dim=-1)
        )

    def test_auxiliary_and_requested_hidden_capture_are_independent(self):
        model = self.make_model(capture_ids=(1, 0))
        outputs = self.forward(model, capture=True)
        embedded = model.embed_tokens(torch.tensor([0, 1]))
        torch.testing.assert_close(
            outputs.captured_hidden_states,
            torch.cat((embedded + 33, embedded + 11, (embedded + 66) / 2), dim=-1),
        )
        torch.testing.assert_close(outputs.hidden_states, (embedded + 66) / 2)
        torch.testing.assert_close(
            outputs.mtp_target_hidden_states,
            torch.cat((embedded + 11, embedded + 66), dim=-1),
        )

    def test_unconfigured_model_preserves_cp_mtp_handoff(self):
        model = self.make_model(aux_ids=())
        model._cp_mtp_handoff_enabled = True
        outputs = self.forward(model)
        torch.testing.assert_close(
            model.get_mtp_target_hidden_states(-1), outputs.hidden_states
        )
        self.assertIsNone(model._mtp_aux_capture_buffer)

    def test_rejects_invalid_layer_ids(self):
        for ids in ((2, 0), (0, 0), (-1,), (3,)):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "layer IDs"):
                self.make_model(aux_ids=ids)

    def test_auxiliary_capture_validates_cp_role_and_pp(self):
        from rtp_llm.ops import RoleType

        model = self.make_model()
        # Prefill CP is allowed on dedicated PREFILL workers.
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
            with self.subTest(cp=cp, role=role, pp=pp), self.assertRaisesRegex(
                ValueError, message
            ):
                model._validate_aux_hidden_capture_config()


if __name__ == "__main__":
    unittest.main()
