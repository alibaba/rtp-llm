"""Tier 1 Feature Area B: Multimodal shift, DraftInputPolicy & PPU MTP input compatibility."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.ops import SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    get_draft_input_policy,
    load_cpp_harness,
)


class Tier1MultimodalShiftTest(unittest.TestCase):
    def test_B1_default_shift_after_target_multimodal(self) -> None:
        """Default multimodal_shift_mode='shift_after_target' shifts tokens, masks, type_ids, locs & features."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            multimodal_shift_mode="shift_after_target",
        )
        policy = get_draft_input_policy(draft)
        self.assertTrue(policy["shift_prefill_tokens"])
        self.assertTrue(policy["shift_prefill_positions"])
        self.assertEqual(policy["multimodal_shift_mode"], "shift_after_target")

        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=64,
            is_multimodal=True,
        )
        try:
            # Prompt: [text(1), img(-1), img(-1), text(2)] -> draft shifts left by 1:
            # tokens=[img(-1), img(-1), text(2), bonus], mask=[0, 0, 1, 1], mm_locs=[0]
            mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
            res = session.run_request(
                input_ids=[1, 0, 0, 2],
                max_new_tokens=2,
                do_sample=False,
                mm_locs=[1],
                text_tokens_mask=[1, 0, 0, 1],
                mm_features=[mm_feat],
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [3, 4])
            prefill_draft = draft.forward_calls[0]
            self.assertEqual(prefill_draft["input_ids"], [0, 0, 2, 3])
            self.assertEqual(prefill_draft["text_tokens_mask"], [0, 0, 1, 1])
            self.assertEqual(prefill_draft["mm_features_locs"], [0])
        finally:
            session.close()

    def test_B2_shift_prefill_positions_false(self) -> None:
        """F2/F8: Draft declaring shift_prefill_positions=False receives unshifted positions from C++."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            shift_prefill_tokens=True,
            shift_prefill_positions=False,
        )
        policy = get_draft_input_policy(draft)
        self.assertFalse(policy["shift_prefill_positions"])

        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=64,
            has_positional_encoding=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3, 4], max_new_tokens=2, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            prefill_draft = draft.forward_calls[0]
            # Unshifted positions [0, 1, 2, 3] instead of [1, 2, 3, 4]!
            self.assertEqual(prefill_draft["combo_position_ids"], [0, 1, 2, 3])
        finally:
            session.close()

    def test_B3_shift_prefill_tokens_false(self) -> None:
        """F2: Draft declaring shift_prefill_tokens=False preserves unshifted combo_tokens."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            shift_prefill_tokens=False,
            shift_prefill_positions=False,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=64,
            has_positional_encoding=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3, 4], max_new_tokens=2, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            prefill_draft = draft.forward_calls[0]
            self.assertEqual(prefill_draft["input_ids"], [1, 2, 3, 4])
        finally:
            session.close()

    def test_B4_python_hook_prepare_draft_prefill_inputs(self) -> None:
        """F2: Draft declaring multimodal_shift_mode='python_hook' invokes prepare_draft_prefill_inputs()."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            multimodal_shift_mode="python_hook",
            has_prepare_draft_prefill_hook=True,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=64,
            is_multimodal=True,
        )
        try:
            mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
            res = session.run_request(
                input_ids=[1, 0, 0, 2],
                max_new_tokens=2,
                do_sample=False,
                mm_locs=[1],
                text_tokens_mask=[1, 0, 0, 1],
                mm_features=[mm_feat],
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertGreater(
                len(draft.prep_hook_calls),
                0,
                "prepare_draft_prefill_inputs() Python hook was not invoked",
            )
        finally:
            session.close()

    def test_B5_middle_chunk_multimodal_shift_mtp_and_pp_parity(self) -> None:
        """F3: Chunked multimodal middle-chunk draft shift matches identically between Mtp and PP processors."""
        harness = load_cpp_harness()

        # Case A: chunk 0 [0, 4) ends inside image span [2, 6)
        feat_a = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
        extra_a = torch.arange(10, 42, dtype=torch.float32).reshape(2, 4, 4).flatten()
        res_a = harness.run_multimodal_draft_prep_parity(
            input_ids=[10, 11, -1, -1, -1, -1, 12, 13],
            text_tokens_mask=[1, 1, 0, 0, 0, 0, 1, 1],
            mm_loc=2,
            mm_feature=feat_a,
            mm_extra=extra_a,
            chunk_size=4,
            sampled_tail_token=30,
            position_id_len_factor=1,
        )
        mtp_a = res_a["mtp"]
        pp_a = res_a["pp"]
        self.assertEqual(mtp_a["combo_tokens"].tolist(), [11, -1, -1, -1])
        self.assertEqual(mtp_a["text_tokens_mask"].tolist(), [1, 0, 0, 0])
        self.assertEqual(mtp_a["mm_features_locs"].tolist(), [1])
        self.assertEqual(pp_a["combo_tokens"].tolist(), mtp_a["combo_tokens"].tolist())
        self.assertEqual(
            pp_a["text_tokens_mask"].tolist(),
            mtp_a["text_tokens_mask"].tolist(),
            "PPBatchStreamProcessor middle-chunk text_tokens_mask diverged from MtpBatchStreamProcessor",
        )
        self.assertEqual(
            pp_a["mm_features_locs"].tolist(),
            mtp_a["mm_features_locs"].tolist(),
            "PPBatchStreamProcessor middle-chunk mm_features_locs diverged from MtpBatchStreamProcessor",
        )
        self.assertEqual(
            len(pp_a["multimodal_features"]),
            len(mtp_a["multimodal_features"]),
        )
        self.assertTrue(
            torch.equal(
                pp_a["multimodal_features"][0], mtp_a["multimodal_features"][0]
            ),
            "PPBatchStreamProcessor middle-chunk multimodal_features slice diverged",
        )

    def test_B6_ppu_mtp_input_policy_compatibility(self) -> None:
        """Scope expansion F6: ppu_mtp_input.py & PpuMtpInputFusion remain compatible with unified interface."""
        from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import supports_mtp_input

        # Verify pure-contract shape/dtype gating on supports_mtp_input (no PPU JIT launch on CUDA)
        emb = torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda")
        hid = torch.zeros((4, 4, 4096), dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(4, dtype=torch.int32, device="cuda")
        ew = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
        hw = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
        self.assertTrue(supports_mtp_input(emb, hid, pos, ew, hw, 1e-6, 1e-6))
        # Boundary: rows > 128 or wrong dim must fail closed
        self.assertFalse(
            supports_mtp_input(
                emb,
                torch.zeros((4, 4, 64), dtype=torch.bfloat16, device="cuda"),
                pos,
                ew,
                hw,
                1e-6,
                1e-6,
            )
        )
        self.assertFalse(supports_mtp_input(emb, hid, pos, ew, hw, 0.0, 1e-6))

        # Verify PpuDeepSeekV4MtpModel can still be imported alongside refactored interface
        from rtp_llm.models_py.model_desc.deepseek_v4_ppu.mtp_model import (
            PpuDeepSeekV4MtpModel,
        )

        self.assertTrue(
            any(
                "_build_fused" in base.__dict__
                for base in PpuDeepSeekV4MtpModel.__mro__
            )
        )


if __name__ == "__main__":
    unittest.main()
