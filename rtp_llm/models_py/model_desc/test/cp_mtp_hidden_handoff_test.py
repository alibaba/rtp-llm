import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

path = Path(__file__).parents[1] / "cp_mtp_hidden_handoff.py"
spec = importlib.util.spec_from_file_location("cp_mtp_hidden_handoff", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class _Base:
    def initialize(self, resource):
        return True

    def get_mtp_target_hidden_states(self, rows):
        return self.fallback


class _Model(module.CpMtpHiddenHandoff, _Base):
    def __init__(self, cp=True):
        self.parallelism_config = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp)
        )
        self.weight = SimpleNamespace(global_weights={"embedding": torch.ones(2, 4)})
        self.config = SimpleNamespace(hidden_size=4)
        self.fallback = torch.zeros(1, 4)


def _resource(speculative=True, decode=False):
    return SimpleNamespace(is_speculative=speculative, is_decode_role=decode)


class CpMtpHiddenHandoffTest(unittest.TestCase):
    def test_declares_empty_handoff_then_retains_all_local_rows(self):
        model = _Model()
        self.assertTrue(model.initialize(_resource()))
        self.assertTrue(model.has_mtp_hidden_buffer())
        self.assertEqual(model.get_mtp_target_hidden_states(-1).shape, (0, 4))
        hidden = torch.arange(20).view(5, 4).float()
        model.capture_cp_mtp_hidden(hidden)
        self.assertIs(model.get_mtp_target_hidden_states(-1), hidden)
        torch.testing.assert_close(model.get_mtp_target_hidden_states(3), hidden[:3])
        with self.assertRaisesRegex(RuntimeError, "local rows"):
            model.get_mtp_target_hidden_states(6)

    def test_non_cp_non_speculative_and_decode_keep_base_contract(self):
        for model, resource in [
            (_Model(False), _resource()),
            (_Model(), _resource(False)),
            (_Model(), _resource(decode=True)),
        ]:
            model.initialize(resource)
            self.assertFalse(model.has_mtp_hidden_buffer())
            model.capture_cp_mtp_hidden(torch.ones(3, 4))
            self.assertIs(model.get_mtp_target_hidden_states(-1), model.fallback)

    def test_reinitialize_drops_stale_rows(self):
        model = _Model()
        model.initialize(_resource())
        model.capture_cp_mtp_hidden(torch.ones(5, 4))
        model.initialize(_resource())
        self.assertEqual(model.get_mtp_target_hidden_states(-1).shape[0], 0)
        with self.assertRaises(AttributeError):
            _ = model.get_mtp_last_hidden_states

    def test_cp_mtp_last_hidden_handoff_variant(self):
        class _LastModel(module.CpMtpLastHiddenHandoff, _Base):
            def __init__(self, cp=True):
                self.parallelism_config = SimpleNamespace(
                    prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp)
                )
                self.weight = SimpleNamespace(
                    global_weights={"embedding": torch.ones(2, 4)}
                )
                self.config = SimpleNamespace(hidden_size=4)
                self.fallback = torch.zeros(1, 4)

        last_model = _LastModel()
        self.assertTrue(last_model.initialize(_resource()))
        self.assertEqual(last_model.get_mtp_last_hidden_states(-1).shape, (0, 4))
        rows = torch.arange(12).view(3, 4).float()
        last_model.capture_cp_mtp_last_hidden(rows)
        torch.testing.assert_close(last_model.get_mtp_last_hidden_states(2), rows[:2])
        with self.assertRaisesRegex(RuntimeError, "CP MTP last rows"):
            last_model.get_mtp_last_hidden_states(4)

        non_cp = _LastModel(cp=False)
        non_cp.initialize(_resource())
        self.assertIsNone(non_cp.get_mtp_last_hidden_states(1))


if __name__ == "__main__":
    unittest.main()
