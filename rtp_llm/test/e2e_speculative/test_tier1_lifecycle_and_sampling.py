"""Tier 1 Feature Area A: Python-extensible draft lifecycle, registration & sampling."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.ops import SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    get_speculative_capabilities,
    load_cpp_harness,
)


class Tier1LifecycleAndSamplingTest(unittest.TestCase):
    def test_A1_default_capabilities_preserve_standard_mtp(self) -> None:
        """Standard MTP draft (owns_draft_sampling=False, no commit_method) runs forward -> C++ lm_head -> SpeculativeSampler."""
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            owns_draft_sampling=False,
            commit_method=None,
            propose_method="forward",
        )
        caps = get_speculative_capabilities(draft)
        self.assertFalse(caps["owns_draft_sampling"])
        self.assertIsNone(caps["commit_method"])
        self.assertEqual(caps["propose_method"], "forward")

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
                input_ids=[1, 2, 3], max_new_tokens=5, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertTrue(res["finished"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7, 8])
            self.assertGreater(len(draft.forward_calls), 0)
        finally:
            session.close()

    def test_A2_python_owned_sampling_emits_tokens_and_probs(self) -> None:
        """Post-refactor F5: draft with owns_draft_sampling=True emits draft_tokens/draft_probs without C++ lm_head."""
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
        caps = get_speculative_capabilities(draft)
        self.assertTrue(caps["owns_draft_sampling"])

        # Deliberately pass zero draft_lm_head_weight so C++ cannot cheat by using C++ lm_head!
        zero_lm_head = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            draft_lm_head_weight=zero_lm_head,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=5, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7, 8])
            # With owns_draft_sampling=True, Python-emitted draft proposals match target
            # and finish in <= 3 steps (instead of 5 steps when zero_lm_head proposes token 0!).
            self.assertLessEqual(res["step_count"], 3)
            self.assertEqual(draft.post_layer_calls, 0)
            self.assertGreater(len(draft.propose_calls), 0)
        finally:
            session.close()

    def test_A3_generic_commit_and_propose_hooks(self) -> None:
        """Post-refactor F1/F5: commit_method + propose_method dispatch generically without legacy DSpark role enums."""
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
        caps = get_speculative_capabilities(draft)
        self.assertEqual(caps["commit_method"], "forward_commit")
        self.assertEqual(caps["propose_method"], "forward_propose")

        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7])
            self.assertGreater(
                len(draft.commit_calls), 0, "commit_method was not invoked"
            )
            self.assertGreater(
                len(draft.propose_calls), 0, "propose_method was not invoked"
            )
        finally:
            session.close()

    def test_A4_generic_lifecycle_and_post_layers_hooks(self) -> None:
        """Post-refactor F1: initialize_draft_resources & generic CUDA graph hooks invoked via PyWrappedModel/MtpExecutor."""
        harness = load_cpp_harness()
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
            self.assertGreater(
                len(draft.initialized_resources),
                0,
                "Expected generic initialize_draft_resources() to be called during executor init",
            )
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=3, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertGreater(
                len(draft.cg_events),
                0,
                "Expected generic on_cuda_graph_{warmup,capture,replay} hooks to fire",
            )
        finally:
            session.close()

        # Also verify run_py_wrapped_model_forward drives PyWrappedModel cleanly
        combo = torch.tensor([1, 2, 3], dtype=torch.int32)
        in_lens = torch.tensor([3], dtype=torch.int32)
        pref_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([], dtype=torch.int32)
        pos = torch.tensor([0, 1, 2], dtype=torch.int32)
        idx = torch.tensor([2], dtype=torch.int32)
        out = harness.run_py_wrapped_model_forward(
            target,
            64,
            64,
            combo,
            in_lens,
            pref_lens,
            seq_lens,
            pos,
            idx,
            torch.Tensor(),
            False,
            True,
            False,
            1,
            target.lm_head_weight,
            False,
        )
        self.assertEqual(int(out["logits"].argmax(dim=-1)[0].item()), 4)

    def test_A5_dspark_proposer_mixin_regression(self) -> None:
        """F6: DSparkProposerMixin (Qwen3DSpark/Qwen3DFlash/DSv4 compatible) runs commit/propose cleanly."""
        from rtp_llm.models_py.speculative.dspark_proposer_mixin import (
            DSparkProposerMixin,
            map_context_rows,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

        class _TestProposer(DSparkProposerMixin):
            def __init__(self) -> None:
                self.init_dspark_proposer(
                    width=3,
                    query_width=3,
                    noise_token_id=63,
                    aux_feature_dim=16,
                    hidden_dim=16,
                )
                self.committed = []
                self.queried = []

            def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
                return features.to(torch.bfloat16)

            def commit_feature_rows(
                self,
                main_x,
                context_req_ids,
                context_positions,
                committed_ends,
                inputs,
                commit_ctx=None,
            ) -> None:
                del inputs, commit_ctx
                self.committed.append(
                    (
                        main_x.shape,
                        context_req_ids.cpu().tolist(),
                        context_positions.cpu().tolist(),
                        committed_ends.cpu().tolist(),
                    )
                )

            def forward_query_block(
                self,
                query_ids,
                query_positions,
                prefix_lengths,
                active_requests,
                inputs,
                fmha_impl=None,
            ) -> torch.Tensor:
                del active_requests, inputs, fmha_impl
                self.queried.append(
                    (
                        query_ids.cpu().tolist(),
                        query_positions.cpu().tolist(),
                        prefix_lengths.cpu().tolist(),
                    )
                )
                return torch.ones(
                    (query_ids.numel(), 16),
                    dtype=torch.bfloat16,
                    device=query_ids.device,
                )

        proposer = _TestProposer()
        req, pos = map_context_rows(
            torch.tensor([0, 3], dtype=torch.int32),
            torch.tensor([2, 1], dtype=torch.int32),
            torch.tensor([5, 4], dtype=torch.int32),
            4,
        )
        self.assertEqual(req.tolist(), [0, 0, -1, 1])
        self.assertEqual(pos.tolist(), [3, 4, -1, 3])

        attn = PyAttentionInputs()
        attn.is_prefill = True
        attn.input_lengths = torch.tensor([2], dtype=torch.int32)
        attn.prefix_lengths = torch.tensor([0], dtype=torch.int32)
        inp = PyModelInputs()
        inp.input_ids = torch.tensor([10, 11], dtype=torch.int32, device="cuda")
        inp.input_hiddens = torch.ones((2, 16), dtype=torch.bfloat16, device="cuda")
        inp.attention_inputs = attn

        commit_out = proposer.run_commit_step(inp, device=torch.device("cuda"))
        self.assertEqual(len(proposer.committed), 1)
        self.assertEqual(commit_out.hidden_states.shape, (2, 16))

        attn_p = PyAttentionInputs()
        attn_p.is_prefill = False
        attn_p.input_lengths = torch.tensor([3], dtype=torch.int32)
        attn_p.prefix_lengths = torch.tensor([2], dtype=torch.int32)
        inp_p = PyModelInputs()
        inp_p.input_ids = torch.tensor([11, 63, 63], dtype=torch.int32, device="cuda")
        inp_p.combo_position_ids = torch.tensor(
            [2, 3, 4], dtype=torch.int32, device="cuda"
        )
        inp_p.attention_inputs = attn_p

        propose_out = proposer.run_propose_step(
            inp_p, fmha_impl=None, device=torch.device("cuda")
        )
        self.assertEqual(propose_out.hidden_states.shape, (3, 16))
        self.assertEqual(len(proposer.queried), 1)


if __name__ == "__main__":
    unittest.main()
