"""Tier 3 Pairwise Cross-Feature Combinatorial E2E Tests (>= 15 tests across Areas A-E)."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import LoraConfig, PyEnvConfigs
from rtp_llm.model_factory import ModelFactory
from rtp_llm.ops import RopeStyle, SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    get_speculative_capabilities,
    load_cpp_harness,
    make_model_args,
)
from rtp_llm.test.e2e_speculative.synth_checkpoints import (
    build_glm5_mtp_pair,
    build_qwen3_dspark_or_dflash_pair,
    build_qwen3_next_or_qwen35_mtp_pair,
)
from rtp_llm.utils.model_weight import W


def _load_pair(
    test_case: unittest.TestCase,
    pair,
    sp_type: SpeculativeType,
    gen_num_per_cycle: int,
    dspark_mask_token_id: int = -1,
):
    py_env = PyEnvConfigs()
    py_env.model_args.act_type = "bf16"
    py_env.sp_config.type = sp_type
    py_env.sp_config.model_type = pair.draft_model_type
    py_env.sp_config.checkpoint_path = pair.draft_dir
    py_env.sp_config.gen_num_per_cycle = gen_num_per_cycle
    py_env.sp_config.sp_dspark_mask_token_id = dspark_mask_token_id
    py_env.kv_cache_config = KVCacheConfig()
    py_env.kv_cache_config.seq_size_per_block = 64
    py_env.kv_cache_config.test_block_num = 64
    py_env.max_generate_batch_size_override = 4
    py_env.runtime_config.warm_up = False
    ec = EngineConfig.create(py_env)
    ec.runtime_config.max_generate_batch_size = 4

    t_args = make_model_args(pair.target_model_type, pair.target_dir)
    t_cfg = ModelFactory.create_model_config(
        t_args, LoraConfig(), ec.kv_cache_config, ec.profiling_debug_logging_config
    )
    ModelFactory.update_engine_config_from_model_config(ec, t_cfg)
    t_cfg.gen_num_per_cycle = ec.sp_config.gen_num_per_cycle
    d_cfg = ModelFactory.create_propose_model_config(ec, t_cfg, t_args)
    t_model = ModelFactory._create_model(t_cfg, ec)
    propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
    test_case.assertIsNotNone(propose)
    return ec, t_cfg, d_cfg, t_model, propose.model


class Tier3PairwiseTest(unittest.TestCase):
    def test_T3_P01_owns_draft_sampling_x_pp_executor(self) -> None:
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
        zero_lm = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="pp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            draft_lm_head_weight=zero_lm,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=5, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7, 8])
            self.assertLessEqual(res["step_count"], 3)
            self.assertEqual(draft.post_layer_calls, 0)
            self.assertGreater(len(draft.propose_calls), 0)
        finally:
            session.close()

    def test_T3_P02_commit_propose_hooks_x_cuda_graph_x_mtp_executor(self) -> None:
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
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            allow_cuda_graph=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [3, 4, 5, 6])
            self.assertGreater(len(draft.commit_calls), 0)
            self.assertGreater(len(draft.propose_calls), 0)
            self.assertIn("warmup", draft.cg_events)
        finally:
            session.close()

    def test_T3_P03_shift_positions_false_x_multimodal_x_pp_vs_mtp_parity(self) -> None:
        outputs = {}
        positions = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                step_delta=1,
                shift_prefill_tokens=True,
                shift_prefill_positions=False,
                multimodal_shift_mode="shift_after_target",
            )
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=1,
                vocab_size=64,
                hidden_size=64,
                is_multimodal=True,
                has_positional_encoding=True,
            )
            try:
                mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
                res = session.run_request(
                    input_ids=[1, 0, 0, 2],
                    max_new_tokens=3,
                    do_sample=False,
                    mm_locs=[1],
                    text_tokens_mask=[1, 0, 0, 1],
                    mm_features=[mm_feat],
                )
                self.assertFalse(res["has_error"], res["error_info"])
                outputs[kind] = res["generated_tokens"]
                positions[kind] = draft.forward_calls[0]["combo_position_ids"]
            finally:
                session.close()
        self.assertEqual(outputs["mtp"], [3, 4, 5])
        self.assertEqual(outputs["pp"], outputs["mtp"])
        self.assertEqual(positions["mtp"], [0, 1, 2, 3])
        self.assertEqual(positions["pp"], positions["mtp"])

    def test_T3_P04_python_hook_x_chunked_prefill_x_mtp_vs_pp_parity(self) -> None:
        outputs = {}
        hook_counts = {}
        for kind in ("mtp", "pp"):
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
                executor_kind=kind,
                gen_num_per_cycle=1,
                vocab_size=64,
                hidden_size=64,
                is_multimodal=True,
                prefill_chunk_size=3,
            )
            try:
                mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
                res = session.run_request(
                    input_ids=[1, 2, 0, 0, 3],
                    max_new_tokens=2,
                    do_sample=False,
                    mm_locs=[2],
                    text_tokens_mask=[1, 1, 0, 0, 1],
                    mm_features=[mm_feat],
                )
                self.assertFalse(res["has_error"], res["error_info"])
                outputs[kind] = res["generated_tokens"]
                hook_counts[kind] = len(draft.prep_hook_calls)
            finally:
                session.close()
        self.assertEqual(outputs["pp"], outputs["mtp"])
        self.assertGreater(hook_counts["mtp"], 0)
        self.assertGreater(hook_counts["pp"], 0)

    def test_T3_P05_shared_kv_x_indexer_share_x_cuda_graph(self) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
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
            indexer_topk=4,
            is_sparse=True,
        )
        try:
            self.assertTrue(draft.shared_kv_enabled)
            self.assertNotEqual(draft.indexer_role, 0)
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=3, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6])
        finally:
            session.close()

    def test_T3_P06_verify_seq_len_plus_1_false_x_block_draft_x_pp_executor(
        self,
    ) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            needs_target_verify_seq_len_plus_1=False,
            block_width=2,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="pp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [3, 4, 5, 6])
        finally:
            session.close()

    def test_T3_P07_reuse_cache_x_stop_words_x_owns_draft_sampling(self) -> None:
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
        zero_lm = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            reuse_cache=True,
            tokens_per_block=4,
            draft_lm_head_weight=zero_lm,
        )
        try:
            r1 = session.run_request(
                input_ids=[1, 2, 3, 4],
                max_new_tokens=6,
                do_sample=False,
                stop_words_list=[[6]],
            )
            r2 = session.run_request(
                input_ids=[1, 2, 3, 4, 5],
                max_new_tokens=4,
                do_sample=False,
                stop_words_list=[[8]],
            )
            self.assertFalse(r1["has_error"], r1["error_info"])
            self.assertFalse(r2["has_error"], r2["error_info"])
            self.assertEqual(r1["generated_tokens"], [5, 6])
            self.assertEqual(r2["generated_tokens"], [6, 7, 8])
            self.assertEqual(draft.post_layer_calls, 0)
            self.assertGreater(len(draft.propose_calls), 0)
        finally:
            session.close()

    def test_T3_P08_stochastic_sampling_top_k_x_mtp_vs_pp_parity(self) -> None:
        for kind in ("mtp", "pp"):
            with self.subTest(executor=kind):
                target = ScriptedTargetPyModel(
                    vocab_size=64, hidden_size=64, step_delta=1
                )
                draft = ScriptedDraftPyModel(
                    vocab_size=64, hidden_size=64, step_delta=1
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
                        input_ids=[1, 2, 3],
                        max_new_tokens=4,
                        do_sample=True,
                        temperature=0.8,
                        top_k=4,
                        top_p=0.9,
                    )
                    self.assertFalse(res["has_error"], res["error_info"])
                    self.assertEqual(len(res["generated_tokens"]), 4)
                finally:
                    session.close()

    def test_T3_P09_hc_mult_4_target_x_standard_mtp_x_cuda_graph(self) -> None:
        target = ScriptedTargetPyModel(
            vocab_size=64, hidden_size=32, step_delta=1, hc_mult=4
        )
        draft = ScriptedDraftPyModel(vocab_size=64, hidden_size=32, step_delta=1)
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=1,
            vocab_size=64,
            hidden_size=32,
            hc_mult=4,
            allow_cuda_graph=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2], max_new_tokens=3, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [3, 4, 5])
        finally:
            session.close()

    def test_T3_P10_mrope_factor_3_x_multimodal_x_shift_tokens_false(self) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            shift_prefill_tokens=False,
            shift_prefill_positions=False,
            multimodal_shift_mode="none",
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
            position_id_len_factor=3,
            mm_position_ids_style=2,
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
            self.assertEqual(draft.forward_calls[0]["input_ids"], [1, 0, 0, 2])
            self.assertEqual(len(draft.forward_calls[0]["combo_position_ids"]), 12)
        finally:
            session.close()

    def test_T3_P13_qwen3_dspark_x_dspark_proposer_capabilities_and_commit(
        self,
    ) -> None:
        from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

        pair = build_qwen3_dspark_or_dflash_pair(variant="qwen3_dspark", block_size=4)
        self.addCleanup(pair.cleanup)
        _, _, _, _, draft = _load_pair(
            self,
            pair,
            SpeculativeType.DSPARK,
            4,
            dspark_mask_token_id=pair.vocab_size - 1,
        )
        caps = get_speculative_capabilities(draft.py_model)
        self.assertEqual(caps["commit_method"], "forward_commit")
        self.assertEqual(caps["propose_method"], "forward_propose")

        attn = PyAttentionInputs()
        attn.is_prefill = True
        attn.input_lengths = torch.tensor([2], dtype=torch.int32)
        attn.prefix_lengths = torch.tensor([0], dtype=torch.int32)
        inp = PyModelInputs()
        inp.input_ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        inp.input_hiddens = torch.ones(
            (2, len(pair.extra["target_layer_ids"]) * pair.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
        )
        inp.attention_inputs = attn
        out = draft.py_model.forward_commit(inp)
        self.assertIsNotNone(out)

    def test_T3_P14_glm5_mtp_layout_b_x_cuda_graph_clone_x_indexer_share(self) -> None:
        pair = build_glm5_mtp_pair(layout="B", num_main_layers=2)
        self.addCleanup(pair.cleanup)
        _, _, _, _, draft = _load_pair(self, pair, SpeculativeType.MTP, 3)
        cloned = draft.py_model.clone_for_cuda_graph()
        with self.assertRaisesRegex(
            RuntimeError, "Shared MegaMoE buffers require a MoE layer"
        ):
            draft.py_model.clone_for_cuda_graph(share_mega_buf=True)
        caps = get_speculative_capabilities(cloned)
        raw_caps = cloned.get_speculative_capabilities()
        self.assertTrue(caps["supports_mtp_indexer_share"])
        self.assertTrue(raw_caps.supports_mega_moe_buffer_share)

    def test_T3_P15_qwen35_moe_mtp_x_rope_base_x_py_wrapped_forward(self) -> None:
        harness = load_cpp_harness()
        pair = build_qwen3_next_or_qwen35_mtp_pair(variant="qwen35_moe_mtp")
        self.addCleanup(pair.cleanup)
        _, _, d_cfg, _, draft = _load_pair(self, pair, SpeculativeType.MTP, 1)
        self.assertEqual(d_cfg.attn_config.rope_config.style, RopeStyle.Base)
        out = harness.run_py_wrapped_model_forward(
            draft.py_model,
            pair.vocab_size,
            pair.hidden_size,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.ones((2, pair.hidden_size), dtype=torch.bfloat16, device="cuda"),
            False,
            False,
            False,
            1,
            draft.weight.global_weights[W.lm_head],
            False,
        )
        self.assertEqual(tuple(out["logits"].shape), (1, pair.vocab_size))


if __name__ == "__main__":
    unittest.main()
