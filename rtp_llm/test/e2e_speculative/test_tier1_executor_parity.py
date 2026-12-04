"""Tier 1 Feature Area C: MtpExecutor & PPExecutor generic parity & capability hooks."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.ops import SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
)


class Tier1ExecutorParityTest(unittest.TestCase):
    def test_C1_mtp_vs_pp_greedy_speculative_parity(self) -> None:
        """Identical scripted target + standard MTP draft produce identical tokens in MtpExecutor & PPExecutor."""
        outputs = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                step_delta=1,
                owns_draft_sampling=False,
            )
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2, 3], max_new_tokens=6, do_sample=False
                )
                self.assertFalse(res["has_error"], f"{kind} error: {res['error_info']}")
                self.assertTrue(res["finished"])
                outputs[kind] = res["generated_tokens"]
            finally:
                session.close()

        self.assertEqual(outputs["mtp"], [4, 5, 6, 7, 8, 9])
        self.assertEqual(outputs["pp"], outputs["mtp"])

    def test_C2_mtp_vs_pp_block_draft_python_sampling_parity(self) -> None:
        """F5: Block-draft model with owns_draft_sampling=True runs identically on MtpExecutor and PPExecutor."""
        outputs = {}
        zero_lm_head = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                step_delta=1,
                owns_draft_sampling=True,
                commit_method="forward_commit",
                propose_method="forward_propose",
                block_width=2,
            )
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.DSPARK,
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
                draft_lm_head_weight=zero_lm_head,
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2, 3], max_new_tokens=5, do_sample=False
                )
                self.assertFalse(res["has_error"], f"{kind} error: {res['error_info']}")
                outputs[kind] = res["generated_tokens"]
                self.assertEqual(draft.post_layer_calls, 0)
                self.assertGreater(len(draft.commit_calls), 0)
                self.assertGreater(len(draft.propose_calls), 0)
            finally:
                session.close()

        self.assertEqual(outputs["mtp"], [4, 5, 6, 7, 8])
        self.assertEqual(outputs["pp"], outputs["mtp"])

    def test_C3_generic_shared_kv_and_indexer_capability(self) -> None:
        """F4: supports_shared_target_kv & supports_mtp_indexer_share activate without model_type=='glm_5*'."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            supports_shared_target_kv=True,
            supports_mtp_indexer_share=True,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=3,
            vocab_size=64,
            hidden_size=64,
            allow_cuda_graph=True,
            target_model_type="non_glm5_sparse_target",
            draft_model_type="non_glm5_sparse_draft",
            indexer_topk=4,
            is_sparse=True,
        )
        try:
            self.assertTrue(
                draft.shared_kv_enabled or len(draft.initialized_resources) > 0,
                "Expected generic shared KV / indexer resource initialization without glm_5* hardcoding",
            )
            self.assertNotEqual(
                draft.indexer_role,
                0,
                "Expected MtpExecutor to wire MTP indexer sharing via capability hook rather than glm_5_mtp string match",
            )
        finally:
            session.close()

    def test_C4_verify_seq_len_plus_1_capability(self) -> None:
        """F1/F4: needs_target_verify_seq_len_plus_1 controls capability contract without hardcoded sp_type."""
        for flag in (True, False):
            draft = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                needs_target_verify_seq_len_plus_1=flag,
            )
            caps = draft.get_speculative_capabilities()
            self.assertEqual(caps["needs_target_verify_seq_len_plus_1"], flag)

            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind="mtp",
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2], max_new_tokens=3, do_sample=False
                )
                self.assertFalse(res["has_error"], res["error_info"])
                self.assertEqual(res["generated_tokens"], [3, 4, 5])
            finally:
                session.close()

    def test_C5_cuda_graph_metadata_hooks(self) -> None:
        """F1: Generic on_cuda_graph_{warmup,capture,replay} hooks execute on GPU without model-specific graph entries."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            owns_draft_sampling=False,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=64,
            allow_cuda_graph=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7])
            self.assertIn("warmup", draft.cg_events)
            self.assertIn("capture", draft.cg_events)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
