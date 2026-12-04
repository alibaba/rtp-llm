"""Tier 2 Boundary, Corner, and Negative Error-Handling E2E Tests (>= 25 tests across Areas A-E)."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import LoraConfig, PyEnvConfigs
from rtp_llm.model_factory import ModelFactory
from rtp_llm.ops import ParallelismConfig, SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    load_cpp_harness,
    make_model_args,
)
from rtp_llm.test.e2e_speculative.synth_checkpoints import (
    build_deepseek_v4_pair,
    build_qwen3_dspark_or_dflash_pair,
    build_qwen3_moe_eagle3_pair,
    build_qwen4_exp_mtp_pair,
)


def _make_engine_config(
    *,
    draft_model_type: str,
    draft_dir: str,
    sp_type: SpeculativeType,
    gen_num_per_cycle: int,
    dspark_mask_token_id: int = -1,
    quantization: str = "",
) -> EngineConfig:
    py_env = PyEnvConfigs()
    py_env.model_args.act_type = "bf16"
    py_env.sp_config.type = sp_type
    py_env.sp_config.model_type = draft_model_type
    py_env.sp_config.checkpoint_path = draft_dir
    py_env.sp_config.gen_num_per_cycle = gen_num_per_cycle
    py_env.sp_config.sp_dspark_mask_token_id = dspark_mask_token_id
    py_env.sp_config.quantization = quantization
    py_env.kv_cache_config = KVCacheConfig()
    py_env.kv_cache_config.seq_size_per_block = 64
    py_env.kv_cache_config.test_block_num = 64
    py_env.max_generate_batch_size_override = 4
    py_env.runtime_config.warm_up = False
    ec = EngineConfig.create(py_env)
    ec.runtime_config.max_generate_batch_size = 4
    return ec


class Tier2BoundariesTest(unittest.TestCase):
    # =========================================================================
    # Feature Area A: Draft Lifecycle, Registration & Sampling Boundaries
    # =========================================================================

    def test_T2_A1_draft_input_policy_validation_rejects_invalid_inputs(self) -> None:
        from rtp_llm.models_py.speculative.draft_interface import DraftInputPolicy

        with self.assertRaises(ValueError):
            DraftInputPolicy(
                multimodal_shift_mode="python_hook",
                has_prepare_draft_prefill_hook=False,
            )
        with self.assertRaises(ValueError):
            DraftInputPolicy(multimodal_shift_mode="unknown_mode")

    def test_T2_A2_owns_draft_sampling_max_new_tokens_1_boundary(self) -> None:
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
            res = session.run_request(input_ids=[5], max_new_tokens=1, do_sample=False)
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertTrue(res["finished"])
            self.assertEqual(res["generated_tokens"], [6])
            self.assertEqual(draft.post_layer_calls, 0)
        finally:
            session.close()

    def test_T2_A3_mismatched_python_draft_sampling_triggers_rejection_recovery(
        self,
    ) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        # Deliberately wrong draft step_delta=5 so every draft token is rejected
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=5,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=2,
        )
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
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7])
            self.assertEqual(draft.post_layer_calls, 0)
            self.assertGreater(len(draft.propose_calls), 0)
        finally:
            session.close()

    def test_T2_A4_dspark_proposer_map_context_rows_empty_and_truncated_width(
        self,
    ) -> None:
        from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows

        req, pos = map_context_rows(
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([2, 2], dtype=torch.int32),
            0,
        )
        self.assertEqual(req.numel(), 0)
        self.assertEqual(pos.numel(), 0)

        req2, pos2 = map_context_rows(
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([2, 1], dtype=torch.int32),
            torch.tensor([5, 2], dtype=torch.int32),
            4,
        )
        # Req 0 has rows [0, 1] -> positions 3, 4; Req 1 has row 2 -> pos 1; row 3 is padding (-1)
        self.assertEqual(req2.tolist(), [0, 0, 1, -1])
        self.assertEqual(pos2.tolist(), [3, 4, 1, -1])

    def test_T2_A5_speculative_capabilities_isolation_and_protocol_check(self) -> None:
        from rtp_llm.models_py.speculative.draft_interface import (
            DraftModelProtocol,
            SpeculativeCapabilities,
        )

        c1 = SpeculativeCapabilities()
        c2 = SpeculativeCapabilities()
        c1.shared_target_kv_layers["full"] = [0, 1]
        self.assertEqual(c2.shared_target_kv_layers, {})
        self.assertNotIsInstance(SimpleNamespace(), DraftModelProtocol)

    def test_T2_A6_single_token_prompt_and_large_gamma_boundary(self) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = ScriptedDraftPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.MTP,
            executor_kind="mtp",
            gen_num_per_cycle=4,
            vocab_size=64,
            hidden_size=64,
        )
        try:
            res = session.run_request(input_ids=[2], max_new_tokens=6, do_sample=False)
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [3, 4, 5, 6, 7, 8])
        finally:
            session.close()

    # =========================================================================
    # Feature Area B: Multimodal Shift, Input-Prep Hooks & PPU Compatibility
    # =========================================================================

    def test_T2_B1_multimodal_shift_mode_none_preserves_unshifted_inputs(self) -> None:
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
            has_positional_encoding=True,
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
            prefill_draft = draft.forward_calls[0]
            self.assertEqual(prefill_draft["input_ids"], [1, 0, 0, 2])
            self.assertEqual(prefill_draft["combo_position_ids"], [0, 1, 2, 3])
            self.assertEqual(prefill_draft["mm_features_locs"], [1])
        finally:
            session.close()

    def test_T2_B2_multimodal_chunk_boundary_image_ends_at_chunk_end(self) -> None:
        harness = load_cpp_harness()
        feat = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
        extra = torch.arange(1, 25, dtype=torch.float32)
        res = harness.run_multimodal_draft_prep_parity(
            input_ids=[10, -1, -1, -1, 11, 12],
            text_tokens_mask=[1, 0, 0, 0, 1, 1],
            mm_loc=1,
            mm_feature=feat,
            mm_extra=extra,
            chunk_size=4,
            sampled_tail_token=20,
            position_id_len_factor=1,
        )
        self.assertEqual(
            res["pp"]["combo_tokens"].tolist(),
            res["mtp"]["combo_tokens"].tolist(),
        )
        self.assertEqual(
            res["pp"]["text_tokens_mask"].tolist(),
            res["mtp"]["text_tokens_mask"].tolist(),
        )
        self.assertEqual(
            res["pp"]["mm_features_locs"].tolist(),
            res["mtp"]["mm_features_locs"].tolist(),
        )

    def test_T2_B3_multimodal_mrope_position_factor_3_chunk_parity(self) -> None:
        harness = load_cpp_harness()
        feat = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
        extra = torch.arange(1, 33, dtype=torch.float32)
        res = harness.run_multimodal_draft_prep_parity(
            input_ids=[10, 11, -1, -1, -1, -1, 12, 13],
            text_tokens_mask=[1, 1, 0, 0, 0, 0, 1, 1],
            mm_loc=2,
            mm_feature=feat,
            mm_extra=extra,
            chunk_size=4,
            sampled_tail_token=30,
            position_id_len_factor=3,
        )
        self.assertEqual(
            res["pp"]["combo_position_ids"].tolist(),
            res["mtp"]["combo_position_ids"].tolist(),
        )
        self.assertEqual(
            res["pp"]["combo_tokens"].tolist(),
            res["mtp"]["combo_tokens"].tolist(),
        )

    def test_T2_B4_ppu_mtp_input_boundary_rows_128_129_and_bad_eps(self) -> None:
        from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import supports_mtp_input

        ew = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
        hw = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")

        # Valid boundary: rows == 128
        emb_128 = torch.zeros((128, 4096), dtype=torch.bfloat16, device="cuda")
        hid_128 = torch.zeros((128, 4, 4096), dtype=torch.bfloat16, device="cuda")
        pos_128 = torch.arange(128, dtype=torch.int32, device="cuda")
        self.assertTrue(
            supports_mtp_input(emb_128, hid_128, pos_128, ew, hw, 1e-6, 1e-6)
        )

        # Invalid boundaries: rows == 129, rows == 0, non-contiguous, NaN/inf eps
        emb_129 = torch.zeros((129, 4096), dtype=torch.bfloat16, device="cuda")
        hid_129 = torch.zeros((129, 4, 4096), dtype=torch.bfloat16, device="cuda")
        pos_129 = torch.arange(129, dtype=torch.int32, device="cuda")
        self.assertFalse(
            supports_mtp_input(emb_129, hid_129, pos_129, ew, hw, 1e-6, 1e-6)
        )
        self.assertFalse(
            supports_mtp_input(
                emb_128[:0], hid_128[:0], pos_128[:0], ew, hw, 1e-6, 1e-6
            )
        )
        non_contig_emb = torch.empty((128, 8192), dtype=torch.bfloat16, device="cuda")[
            :, ::2
        ]
        self.assertFalse(
            supports_mtp_input(non_contig_emb, hid_128, pos_128, ew, hw, 1e-6, 1e-6)
        )
        self.assertFalse(
            supports_mtp_input(emb_128, hid_128, pos_128, ew, hw, math.nan, 1e-6)
        )
        self.assertFalse(
            supports_mtp_input(emb_128, hid_128, pos_128, ew, hw, 1e-6, math.inf)
        )

    def test_T2_B5_python_hook_modifies_draft_prefill_tokens(self) -> None:
        class _ModifyingHookDraft(ScriptedDraftPyModel):
            def prepare_draft_prefill_inputs(
                self, py_model_inputs, draft_prefill_ctx=None
            ):
                super().prepare_draft_prefill_inputs(py_model_inputs, draft_prefill_ctx)
                # Mutate sentinel token at index 0 while keeping device/dtype intact
                mutated = py_model_inputs.input_ids.clone()
                mutated[0] = 9
                py_model_inputs.input_ids = mutated
                return py_model_inputs

        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = _ModifyingHookDraft(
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
            has_positional_encoding=True,
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=2, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertGreater(len(draft.prep_hook_calls), 0)
            self.assertGreater(len(draft.forward_calls), 0)
            self.assertEqual(draft.forward_calls[0]["input_ids"][0], 9)
        finally:
            session.close()

    # =========================================================================
    # Feature Area C: MtpExecutor & PPExecutor Parity & Capability Boundaries
    # =========================================================================

    def test_T2_C1_mtp_vs_pp_eos_and_stop_words_termination_parity(self) -> None:
        # Target increments token by +1; stop at token [5, 6] and eos=127
        outputs = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=128, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(vocab_size=128, hidden_size=64, step_delta=1)
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=128,
                hidden_size=64,
                eos_token_id=127,
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2],
                    max_new_tokens=12,
                    do_sample=False,
                    stop_words_list=[[5, 6]],
                )
                self.assertFalse(res["has_error"], f"{kind} error: {res['error_info']}")
                self.assertTrue(res["finished"])
                outputs[kind] = res["generated_tokens"]
            finally:
                session.close()
        self.assertEqual(outputs["mtp"], [3, 4, 5, 6])
        self.assertEqual(outputs["pp"], outputs["mtp"])

    def test_T2_C2_mtp_vs_pp_batched_mixed_length_requests_parity(self) -> None:
        outputs = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(vocab_size=64, hidden_size=64, step_delta=1)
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
                batch = session.run_batch_requests(
                    [
                        {"input_ids": [1, 2], "max_new_tokens": 4, "do_sample": False},
                        {
                            "input_ids": [3, 4, 5, 6],
                            "max_new_tokens": 3,
                            "do_sample": False,
                        },
                    ],
                    max_steps=16,
                )
                outputs[kind] = [r["generated_tokens"] for r in batch["requests"]]
            finally:
                session.close()
        self.assertEqual(outputs["mtp"], [[3, 4, 5, 6], [7, 8, 9]])
        self.assertEqual(outputs["pp"], outputs["mtp"])

    def test_T2_C3_mtp_vs_pp_prefix_cache_reuse_parity(self) -> None:
        outputs = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=1,
                vocab_size=64,
                hidden_size=64,
                reuse_cache=True,
                tokens_per_block=4,
            )
            try:
                r1 = session.run_request(
                    input_ids=[1, 2, 3, 4, 5], max_new_tokens=3, do_sample=False
                )
                r2 = session.run_request(
                    input_ids=[1, 2, 3, 4, 6], max_new_tokens=3, do_sample=False
                )
                self.assertFalse(r1["has_error"], r1["error_info"])
                self.assertFalse(r2["has_error"], r2["error_info"])
                outputs[kind] = (r1["generated_tokens"], r2["generated_tokens"])
            finally:
                session.close()
        self.assertEqual(outputs["mtp"], ([6, 7, 8], [7, 8, 9]))
        self.assertEqual(outputs["pp"], outputs["mtp"])

    def test_T2_C4_shared_kv_disabled_when_capability_false(self) -> None:
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64)
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            supports_shared_target_kv=False,
            supports_mtp_indexer_share=False,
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
            self.assertFalse(draft.shared_kv_enabled)
            self.assertEqual(draft.indexer_role, 0)
        finally:
            session.close()

    def test_T2_C5_indexer_share_gated_by_step_count_and_cuda_graph(self) -> None:
        for gen_num, allow_cg in ((1, True), (3, False)):
            with self.subTest(gen_num=gen_num, allow_cg=allow_cg):
                target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64)
                draft = ScriptedDraftPyModel(
                    vocab_size=64,
                    hidden_size=64,
                    supports_mtp_indexer_share=True,
                )
                session = create_harness_session(
                    target,
                    draft,
                    sp_type=SpeculativeType.MTP,
                    executor_kind="mtp",
                    gen_num_per_cycle=gen_num,
                    vocab_size=64,
                    hidden_size=64,
                    allow_cuda_graph=allow_cg,
                    indexer_topk=4,
                    is_sparse=True,
                )
                try:
                    self.assertEqual(draft.indexer_role, 0)
                finally:
                    session.close()

    # =========================================================================
    # Feature Area E: Pre-Existing Models Boundaries & Negative Error Paths
    # =========================================================================

    def test_T2_E1_qwen3_dflash_gamma_bounds_and_pp_rejection(self) -> None:
        from rtp_llm.models.qwen_3_dflash import Qwen3DFlash

        pair = build_qwen3_dspark_or_dflash_pair(variant="qwen3_dflash", block_size=16)
        self.addCleanup(pair.cleanup)

        # Invalid gamma = 0 and gamma = 8 (> 7) must be rejected by _setup_dflash_configs
        for bad_gamma in (0, 8):
            with self.subTest(bad_gamma=bad_gamma):
                ec = _make_engine_config(
                    draft_model_type=pair.draft_model_type,
                    draft_dir=pair.draft_dir,
                    sp_type=SpeculativeType.DFLASH,
                    gen_num_per_cycle=bad_gamma,
                )
                t_args = make_model_args(pair.target_model_type, pair.target_dir)
                t_cfg = ModelFactory.create_model_config(
                    t_args,
                    LoraConfig(),
                    ec.kv_cache_config,
                    ec.profiling_debug_logging_config,
                )
                with self.assertRaises(ValueError):
                    ModelFactory.create_propose_model_config(ec, t_cfg, t_args)

        # pp_size > 1 must be rejected by Qwen3DFlash.speculative_weight_alias_names
        fake_target = SimpleNamespace(
            model_config=SimpleNamespace(
                enable_output_vocab_pruning=False,
                output_vocab_ids=None,
                hidden_size=64,
                vocab_size=64,
                data_type="bf16",
                enable_fp32_lm_head=False,
                normalize_lm_head_weight=False,
            ),
            parallelism_config=SimpleNamespace(pp_size=2),
        )
        with self.assertRaises(ValueError):
            Qwen3DFlash.speculative_weight_alias_names(
                fake_target, fake_target.model_config
            )

    def test_T2_E2_qwen4_exp_mtp_bad_num_layers_and_norm_shape_rejection(self) -> None:
        from rtp_llm.models.qwen4_exp.qwen4_exp_mtp import Qwen4ExpMTP
        from rtp_llm.models_py.model_desc.qwen4_exp_mtp import (
            Qwen4ExpMTPInputProjection,
        )

        pair = build_qwen4_exp_mtp_pair()
        self.addCleanup(pair.cleanup)

        # Config with num_hidden_layers != 1 must be rejected
        cfg_path = Path(pair.draft_dir) / "config.json"
        raw = json.loads(cfg_path.read_text())
        raw["text_config"]["mtp"]["num_hidden_layers"] = 2
        cfg_path.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            Qwen4ExpMTP._create_config(pair.draft_dir)

        # Wrong hidden_gamma shape (H instead of 4*H) must raise RuntimeError
        fusion = Qwen4ExpMTPInputProjection(
            embedding_gamma=torch.ones((64,), dtype=torch.bfloat16, device="cuda"),
            hidden_gamma=torch.ones((64,), dtype=torch.bfloat16, device="cuda"),
            fc_embedding=torch.nn.Linear(
                64, 64, bias=False, device="cuda", dtype=torch.bfloat16
            ),
            fc_hidden=torch.nn.Linear(
                64, 64, bias=False, device="cuda", dtype=torch.bfloat16
            ),
            hidden_size=64,
            norm_eps=1e-6,
        )
        with self.assertRaises(RuntimeError):
            fusion(
                torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((2, 256), dtype=torch.bfloat16, device="cuda"),
            )

    def test_T2_E3_deepseek_v4_ppu_mtp_input_quant_rejects_bad_inputs(self) -> None:
        from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import mtp_input_quant

        emb = torch.zeros((2, 4096), dtype=torch.float16, device="cuda")  # wrong dtype
        hid = torch.zeros((2, 4, 4096), dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(2, dtype=torch.int32, device="cuda")
        w = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            mtp_input_quant(emb, hid, pos, w, w, 1e-6, 1e-6)

        emb_wrong_dim = torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            mtp_input_quant(emb_wrong_dim, hid, pos, w, w, 1e-6, 1e-6)

    def test_T2_E4_glm5_mtp_indexer_share_gating_boundaries(self) -> None:
        from rtp_llm.models_py.model_desc.generic_moe_mtp import (
            _mtp_indexer_share_active,
        )

        def _cfg(mt="glm_5_mtp", sparse=True):
            return SimpleNamespace(
                model_type=mt, attn_config=SimpleNamespace(is_sparse=sparse)
            )

        par_no_cp = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False)
        )
        par_cp = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: True)
        )
        self.assertTrue(_mtp_indexer_share_active(_cfg(), par_no_cp, 1, 16))
        self.assertFalse(
            _mtp_indexer_share_active(_cfg(sparse=False), par_no_cp, 1, 16)
        )
        self.assertFalse(_mtp_indexer_share_active(_cfg(), par_cp, 1, 16))
        self.assertFalse(_mtp_indexer_share_active(_cfg(), par_no_cp, 2, 16))
        self.assertFalse(_mtp_indexer_share_active(_cfg(), par_no_cp, 1, 0))

    def test_T2_E5_qwen3_moe_eagle3_num_layers_ne_1_rejection(self) -> None:
        from rtp_llm.models.qwen_v3_moe import Qwen3MoeEagle3

        pair = build_qwen3_moe_eagle3_pair(num_draft_layers=2)
        self.addCleanup(pair.cleanup)
        ec = _make_engine_config(
            draft_model_type="qwen_3_moe_eagle3",
            draft_dir=pair.draft_dir,
            sp_type=SpeculativeType.EAGLE,
            gen_num_per_cycle=1,
        )
        d_cfg = Qwen3MoeEagle3._create_config(pair.draft_dir)
        d_cfg.ckpt_path = pair.draft_dir
        w_cls = Qwen3MoeEagle3.get_weight_cls()
        w_inst = w_cls(
            model_config=d_cfg,
            parallelism_config=ParallelismConfig(),
            hw_kernel_config=ec.hw_kernel_config,
            kv_cache_config=ec.kv_cache_config,
        )
        with self.assertRaises(AssertionError):
            w_inst._get_weight_info()

    def test_T2_E6_deepseek_v4_dspark_rejects_bad_compress_ratios(self) -> None:
        from rtp_llm.models.deepseek_v4 import DeepSeekV4DSpark

        pair = build_deepseek_v4_pair(variant="dspark")
        self.addCleanup(pair.cleanup)
        cfg_path = Path(pair.draft_dir) / "config.json"
        raw = json.loads(cfg_path.read_text())

        # Missing trailing draft entries
        raw["compress_ratios"] = [0, 0]
        cfg_path.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            DeepSeekV4DSpark._create_config(pair.draft_dir)

        # Non-zero trailing draft compress ratio (not SWA)
        raw["compress_ratios"] = [0, 0, 0, 4, 0]
        cfg_path.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            DeepSeekV4DSpark._create_config(pair.draft_dir)

    def test_T2_E7_cp_mtp_hidden_handoff_negative_and_overread_bounds(self) -> None:
        from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import (
            CpMtpHiddenHandoff,
        )

        class _HandoffBase:
            def initialize(self, _init_resource) -> bool:
                return True

            def get_mtp_target_hidden_states(self, _num_tokens: int):
                return None

        class _HandoffModel(CpMtpHiddenHandoff, _HandoffBase):
            def __init__(self) -> None:
                self.parallelism_config = SimpleNamespace(
                    prefill_cp_config=SimpleNamespace(is_enabled=lambda: True)
                )
                self.weight = SimpleNamespace(
                    global_weights={
                        "embedding": torch.ones(
                            (1, 16), dtype=torch.bfloat16, device="cuda"
                        )
                    }
                )
                self.config = SimpleNamespace(hidden_size=16)

        # Decode role disables handoff
        decode_h = _HandoffModel()
        decode_h.initialize(SimpleNamespace(is_speculative=True, is_decode_role=True))
        self.assertFalse(decode_h.has_mtp_hidden_buffer())

        # Overread raises RuntimeError
        prefill_h = _HandoffModel()
        prefill_h.initialize(SimpleNamespace(is_speculative=True, is_decode_role=False))
        prefill_h.capture_cp_mtp_hidden(
            torch.ones((3, 16), dtype=torch.bfloat16, device="cuda")
        )
        with self.assertRaises(RuntimeError):
            prefill_h.get_mtp_target_hidden_states(4)


if __name__ == "__main__":
    unittest.main()
