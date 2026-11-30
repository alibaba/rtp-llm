import ast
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

    def test_qwen3_next_target_and_mtp_wire_cp_handoff(self):
        model_desc_dir = Path(__file__).parents[1]
        expected_bases = {
            "qwen3_next.py": ("Qwen3NextModel", "CpMtpHiddenHandoff"),
            "qwen3_next_mtp.py": ("Qwen3NextMTPModel", "CpMtpHiddenHandoff"),
        }
        for filename, (class_name, base_name) in expected_bases.items():
            source = (model_desc_dir / filename).read_text(encoding="utf-8")
            tree = ast.parse(source)
            cls_node = next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == class_name
            )
            bases = [
                base.id if isinstance(base, ast.Name) else ast.unparse(base)
                for base in cls_node.bases
            ]
            self.assertIn(base_name, bases, f"{class_name} missing {base_name}")
            self.assertEqual(bases[0], base_name, f"{class_name} MRO order")
            forward_node = next(
                node
                for node in cls_node.body
                if isinstance(node, ast.FunctionDef) and node.name == "forward"
            )
            self.assertIn("capture_cp_mtp_hidden", ast.unparse(forward_node))


if __name__ == "__main__":
    unittest.main()
