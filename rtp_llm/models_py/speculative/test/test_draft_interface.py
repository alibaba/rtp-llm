import dataclasses
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_INTERFACE_PATH = Path(__file__).parents[1] / "draft_interface.py"
_SPEC = importlib.util.spec_from_file_location("draft_interface", _INTERFACE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

DraftInputPolicy = _MODULE.DraftInputPolicy
DraftModelProtocol = _MODULE.DraftModelProtocol
DraftProposeOutputs = _MODULE.DraftProposeOutputs
DraftSamplerProtocol = _MODULE.DraftSamplerProtocol
DraftSamplingContext = _MODULE.DraftSamplingContext
MultimodalShiftMode = _MODULE.MultimodalShiftMode
SpeculativeCapabilities = _MODULE.SpeculativeCapabilities
normalize_draft_input_policy = _MODULE.normalize_draft_input_policy
normalize_multimodal_shift_mode = _MODULE.normalize_multimodal_shift_mode


class DraftInterfaceTest(unittest.TestCase):
    def test_pure_python_zero_torch_or_compute_ops_import(self):
        source = _INTERFACE_PATH.read_text(encoding="utf-8")
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                self.assertNotIn("compute_ops", stripped)
                self.assertNotIn("torch", stripped)

    def test_speculative_capabilities_reconciled_defaults(self):
        caps = SpeculativeCapabilities()
        self.assertEqual(caps.propose_method, "forward")
        self.assertIsNone(caps.commit_method)
        self.assertFalse(caps.owns_draft_sampling)
        self.assertTrue(caps.skip_post_layers_on_commit)
        self.assertTrue(caps.needs_target_verify_seq_len_plus_1)
        self.assertIsNone(caps.needs_context_total_kv_length)
        self.assertFalse(caps.eager_outputs_owned)
        self.assertEqual(caps.cuda_graph_input_hidden_size, 0)
        self.assertIsNone(caps.cuda_graph_position_id_len_factor)
        self.assertFalse(caps.cuda_graph_draft_prefill_uses_request_lanes)
        self.assertIsNone(caps.cuda_graph_propose_tokens_per_bs)
        self.assertIsNone(caps.cuda_graph_commit_tokens_per_bs)
        self.assertFalse(caps.supports_mtp_indexer_share)
        self.assertEqual(caps.mtp_indexer_topk, 0)
        self.assertFalse(caps.requires_prefill_role_for_speculative_cp)
        self.assertFalse(caps.supports_shared_target_kv)
        self.assertEqual(caps.shared_target_kv_layers, {})
        self.assertFalse(caps.supports_cuda_graph_clone)
        self.assertFalse(caps.supports_mega_moe_buffer_share)
        self.assertIsNone(caps.keep_full_model_config_in_init)
        self.assertIsNone(caps.single_module_only_in_init)
        self.assertFalse(caps.skips_lm_head_on_propose)
        self.assertIsNone(caps.sample_method)

        overridden = SpeculativeCapabilities(
            owns_draft_sampling=True,
            skips_lm_head_on_propose=True,
            sample_method="sample_draft",
        )
        self.assertTrue(overridden.owns_draft_sampling)
        self.assertTrue(overridden.skips_lm_head_on_propose)
        self.assertEqual(overridden.sample_method, "sample_draft")

        # Ensure dict field defaults are isolated across instances.
        other = SpeculativeCapabilities()
        caps.shared_target_kv_layers["shared_kv"] = [0, 1]
        self.assertEqual(other.shared_target_kv_layers, {})
        self.assertTrue(dataclasses.is_dataclass(caps))

    def test_draft_input_policy_normalization_and_validation(self):
        default_policy = DraftInputPolicy()
        self.assertTrue(default_policy.shift_prefill_tokens)
        self.assertTrue(default_policy.shift_prefill_positions)
        self.assertEqual(
            default_policy.multimodal_shift_mode,
            MultimodalShiftMode.SHIFT_AFTER_TARGET,
        )
        self.assertFalse(default_policy.has_prepare_draft_prefill_hook)

        policy_from_str = DraftInputPolicy(
            shift_prefill_tokens=False,
            shift_prefill_positions=False,
            multimodal_shift_mode="python_hook",
            has_prepare_draft_prefill_hook=True,
        )
        self.assertEqual(
            policy_from_str.multimodal_shift_mode,
            MultimodalShiftMode.PYTHON_HOOK,
        )

        with self.assertRaises(ValueError):
            DraftInputPolicy(
                multimodal_shift_mode=MultimodalShiftMode.PYTHON_HOOK,
                has_prepare_draft_prefill_hook=False,
            )

        with self.assertRaises(ValueError):
            DraftInputPolicy(multimodal_shift_mode="invalid_mode")

    def test_draft_model_protocol_runtime_checkable(self):
        class CompliantModel:
            def get_speculative_capabilities(self):
                return SpeculativeCapabilities()

            def get_draft_input_policy(self):
                return DraftInputPolicy()

            def prepare_draft_prefill_inputs(self, inputs, draft_prefill_ctx):
                del draft_prefill_ctx
                return inputs

            def initialize_draft_resources(self, resources):
                del resources

        self.assertIsInstance(CompliantModel(), DraftModelProtocol)
        self.assertNotIsInstance(SimpleNamespace(), DraftModelProtocol)

    def test_normalize_helpers_and_draft_sampler_contract(self):
        self.assertEqual(
            normalize_multimodal_shift_mode("none"),
            MultimodalShiftMode.NONE,
        )
        self.assertEqual(
            normalize_multimodal_shift_mode(MultimodalShiftMode.PYTHON_HOOK),
            MultimodalShiftMode.PYTHON_HOOK,
        )
        with self.assertRaises(ValueError):
            normalize_multimodal_shift_mode("bad_mode")
        with self.assertRaises(TypeError):
            normalize_multimodal_shift_mode(123)

        dict_policy = normalize_draft_input_policy(
            {
                "shift_prefill_tokens": False,
                "shift_prefill_positions": False,
                "multimodal_shift_mode": "python_hook",
                "has_prepare_draft_prefill_hook": True,
            }
        )
        self.assertIsInstance(dict_policy, DraftInputPolicy)
        self.assertFalse(dict_policy.shift_prefill_tokens)
        self.assertEqual(
            dict_policy.multimodal_shift_mode, MultimodalShiftMode.PYTHON_HOOK
        )

        copied_policy = normalize_draft_input_policy(dict_policy)
        self.assertEqual(copied_policy, dict_policy)
        with self.assertRaises(TypeError):
            normalize_draft_input_policy("shift_after_target")
        with self.assertRaises(TypeError):
            normalize_draft_input_policy(123)

        ctx = DraftSamplingContext(
            temperatures=[0.5, 1.0],
            anchors=[10, 20],
            do_sample=True,
        )
        out = DraftProposeOutputs(
            draft_tokens=[[1, 2], [3, 4]],
            draft_probs=None,
            token_ids_are_point_mass=True,
        )
        self.assertTrue(out.token_ids_are_point_mass)
        self.assertEqual(ctx.anchors, [10, 20])

        class SamplerModel:
            def sample_draft(self, propose_output, sampling_ctx):
                del propose_output, sampling_ctx
                return out

        self.assertIsInstance(SamplerModel(), DraftSamplerProtocol)
        self.assertNotIsInstance(SimpleNamespace(), DraftSamplerProtocol)


if __name__ == "__main__":
    unittest.main()
