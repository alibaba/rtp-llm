import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

_HELPERS_PATH = Path(__file__).parents[1] / "mtp_input_helpers.py"
_SPEC = importlib.util.spec_from_file_location("mtp_input_helpers", _HELPERS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


class MtpInputHelpersTest(unittest.TestCase):
    def test_pure_pytorch_zero_compute_ops_import(self):
        source = _HELPERS_PATH.read_text(encoding="utf-8")
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                self.assertNotIn("compute_ops", stripped)

    def test_resolve_positions_precedence_and_mask_zero(self):
        fmha_pos = torch.tensor([0, 1, 2, 0], dtype=torch.int32)
        input_pos = torch.tensor([9, 9, 9, 9], dtype=torch.int32)
        fmha_impl = SimpleNamespace(fmha_params=SimpleNamespace(positions_d=fmha_pos))
        inputs = SimpleNamespace(
            combo_position_ids=input_pos,
            attention_inputs=SimpleNamespace(combo_position_ids=None),
        )

        self.assertIs(
            _MODULE.resolve_positions_from_fmha_or_inputs(inputs, fmha_impl),
            fmha_pos,
        )
        self.assertIs(
            _MODULE.resolve_positions_from_fmha_or_inputs(inputs, None),
            input_pos,
        )
        attn_inputs = SimpleNamespace(
            combo_position_ids=None,
            attention_inputs=SimpleNamespace(combo_position_ids=fmha_pos),
        )
        self.assertIs(
            _MODULE.resolve_positions_from_fmha_or_inputs(attn_inputs, None),
            fmha_pos,
        )

        embeds = torch.ones((4, 3), dtype=torch.float32)
        masked = _MODULE.mask_position_zero_embeddings(embeds, fmha_pos)
        self.assertEqual(masked[0].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(masked[1].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(masked[3].tolist(), [0.0, 0.0, 0.0])
        # Mismatched length returns unmodified embeddings.
        self.assertIs(
            _MODULE.mask_position_zero_embeddings(embeds, torch.tensor([0, 1])),
            embeds,
        )

    def test_gather_cp_last_hidden_by_request_explicit_and_fallback(self):
        # Rank 0 holds req 0 last row at index 1; rank 1 holds req 1 last row at index 0.
        r0_hidden = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
        r1_hidden = torch.tensor([[30.0, 40.0], [3.0, 4.0]])
        cp_info = SimpleNamespace(
            prefill_actual_input_lengths_cpu=torch.tensor([2, 2], dtype=torch.int32),
            last_token_ranks=torch.tensor([0, 1], dtype=torch.int32),
            last_token_local_indices=torch.tensor([1, 0], dtype=torch.int32),
        )
        partials = []
        for rank, hidden in ((0, r0_hidden), (1, r1_hidden)):
            partials.append(
                _MODULE.gather_cp_last_hidden_by_request(
                    hidden, cp_info, tp_rank=rank, all_reduce_fn=lambda x: x
                )
            )
        reduced = partials[0] + partials[1]
        torch.testing.assert_close(reduced, torch.tensor([[10.0, 20.0], [30.0, 40.0]]))

        # Fallback to cu_seqlens on single rank.
        cu_info = SimpleNamespace(
            prefill_actual_input_lengths_cpu=torch.tensor([2, 1], dtype=torch.int32),
            prefill_cu_seqlens_cpu=torch.tensor([0, 2, 3], dtype=torch.int32),
        )
        hidden3 = torch.tensor([[1.0], [2.0], [3.0]])
        gathered = _MODULE.gather_cp_last_hidden_by_request(
            hidden3, cu_info, tp_rank=0, all_reduce_fn=lambda x: x
        )
        torch.testing.assert_close(gathered, torch.tensor([[2.0], [3.0]]))


if __name__ == "__main__":
    unittest.main()
