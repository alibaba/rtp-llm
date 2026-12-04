"""Tier 4 Real-World Multi-Step End-to-End Speculative Inference Scenarios (S1-S8)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import LoraConfig, PyEnvConfigs
from rtp_llm.model_factory import ModelFactory
from rtp_llm.ops import SpeculativeType
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    get_speculative_capabilities,
    make_model_args,
)
from rtp_llm.test.e2e_speculative.synth_checkpoints import (
    build_deepseek_v4_pair,
    build_glm5_mtp_pair,
    build_qwen3_dspark_or_dflash_pair,
    build_qwen3_next_or_qwen35_mtp_pair,
    build_qwen4_exp_mtp_pair,
)


def _load_real_pair(
    pair,
    sp_type: SpeculativeType,
    gen_num_per_cycle: int,
    dspark_mask_token_id: int = -1,
    quantization: str = "",
):
    py_env = PyEnvConfigs()
    py_env.model_args.act_type = "bf16"
    py_env.sp_config.type = sp_type
    py_env.sp_config.model_type = pair.draft_model_type
    py_env.sp_config.checkpoint_path = pair.draft_dir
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

    t_args = make_model_args(pair.target_model_type, pair.target_dir)
    t_cfg = ModelFactory.create_model_config(
        t_args, LoraConfig(), ec.kv_cache_config, ec.profiling_debug_logging_config
    )
    ModelFactory.update_engine_config_from_model_config(ec, t_cfg)
    t_cfg.gen_num_per_cycle = ec.sp_config.gen_num_per_cycle
    d_cfg = ModelFactory.create_propose_model_config(ec, t_cfg, t_args)
    t_model = ModelFactory._create_model(t_cfg, ec)
    propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
    return ec, t_cfg, d_cfg, t_model, propose.model


class Tier4ScenariosTest(unittest.TestCase):
    def test_S6_chunked_multimodal_prefill_to_multi_round_decode_mtp_vs_pp_parity(
        self,
    ) -> None:
        """S6: Chunked multimodal prefill -> multi-round decode parity across MtpExecutor & PPExecutor."""
        outputs = {}
        draft_prefills = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                step_delta=1,
                multimodal_shift_mode="shift_after_target",
            )
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
                is_multimodal=True,
                prefill_chunk_size=4,
            )
            try:
                mm_feat = torch.ones((4, 64), dtype=torch.bfloat16)
                res = session.run_request(
                    input_ids=[1, 2, 0, 0, 0, 0, 3],
                    max_new_tokens=6,
                    do_sample=False,
                    mm_locs=[2],
                    text_tokens_mask=[1, 1, 0, 0, 0, 0, 1],
                    mm_features=[mm_feat],
                )
                self.assertFalse(res["has_error"], f"{kind} error: {res['error_info']}")
                outputs[kind] = res["generated_tokens"]
                draft_prefills[kind] = [
                    (c["input_ids"], c["mm_features_locs"])
                    for c in draft.forward_calls[:2]
                ]
            finally:
                session.close()
        self.assertEqual(outputs["mtp"], [4, 5, 6, 7, 8, 9])
        self.assertEqual(outputs["pp"], outputs["mtp"])
        self.assertEqual(draft_prefills["pp"], draft_prefills["mtp"])

    def test_S7_deepseek_v4_v41_and_ppu_end_to_end_contracts_and_session(self) -> None:
        """S7: DeepSeek V4/V4.1 DSpARK/MTP & PPU MTP contracts + hc_mult=4 E2E CG replay."""
        from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import supports_mtp_input
        from rtp_llm.models_py.model_desc.deepseek_v4_model import (
            DeepSeekV4Model,
            Dsv4MtpHiddenBufferSpec,
            Dsv4SharedRuntimeBufferStore,
        )
        from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer
        from rtp_llm.models_py.modules.dsv41.dspark_softmax import dspark_softmax

        pair_v4 = build_deepseek_v4_pair(variant="dspark")
        pair_v41 = build_deepseek_v4_pair(variant="v41_dspark")
        self.addCleanup(pair_v4.cleanup)
        self.addCleanup(pair_v41.cleanup)

        # Verify shared runtime buffer + dspark_softmax + PPU input compatibility
        Dsv4SharedRuntimeBufferStore._reset_for_test()
        try:
            Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
            store = Dsv4SharedRuntimeBufferStore.get_or_create(
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
                mtp_hidden=Dsv4MtpHiddenBufferSpec(token_capacity=4, hc_dim=256),
            )
            v4_stub = SimpleNamespace(
                _mtp_hidden_buffer=store._views(), _mtp_hidden_valid_tokens=0
            )
            h_buf = torch.ones((3, 256), dtype=torch.bfloat16, device="cuda")
            V4Transformer._write_mtp_hidden_buffer(v4_stub, h_buf, is_cuda_graph=False)
            model_stub = SimpleNamespace(v4=v4_stub, _is_decode_role=False)
            self.assertTrue(
                torch.equal(
                    DeepSeekV4Model.get_mtp_target_hidden_states(model_stub, 3), h_buf
                )
            )
        finally:
            Dsv4SharedRuntimeBufferStore._reset_for_test()
        probs = dspark_softmax(
            torch.randn((2, 256), dtype=torch.bfloat16, device="cuda")
        )
        self.assertEqual(tuple(probs.shape), (2, 256))
        self.assertTrue(
            supports_mtp_input(
                torch.zeros((2, 4096), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((2, 4, 4096), dtype=torch.bfloat16, device="cuda"),
                torch.arange(2, dtype=torch.int32, device="cuda"),
                torch.ones((4096,), dtype=torch.bfloat16, device="cuda"),
                torch.ones((4096,), dtype=torch.bfloat16, device="cuda"),
                1e-6,
                1e-6,
            )
        )

        # Drive E2E commit -> propose -> verify -> CG replay session with hc_mult=4
        target = ScriptedTargetPyModel(
            vocab_size=64, hidden_size=32, step_delta=1, hc_mult=4
        )
        draft = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=32,
            step_delta=1,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=3,
        )
        session = create_harness_session(
            target,
            draft,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=3,
            vocab_size=64,
            hidden_size=32,
            hc_mult=4,
            allow_cuda_graph=True,
            target_model_type="deepseek_v41",
            draft_model_type="deepseek_v41_dspark",
        )
        try:
            res = session.run_request(
                input_ids=[1, 2, 3], max_new_tokens=6, do_sample=False
            )
            self.assertFalse(res["has_error"], res["error_info"])
            self.assertEqual(res["generated_tokens"], [4, 5, 6, 7, 8, 9])
            self.assertGreater(len(draft.commit_calls), 0)
            self.assertGreater(len(draft.propose_calls), 0)
            self.assertIn("capture", draft.cg_events)
        finally:
            session.close()

    def test_S8_qwen3_qwen4_glm5_preexisting_models_multi_step_parity(self) -> None:
        """S8: Qwen3 DSpARK/DFlash, Qwen3.5 MTP, Qwen4-Exp MTP & GLM5 indexer-share across Mtp & PP."""
        # Load synthetic checkpoints for pre-existing models
        p_dflash = build_qwen3_dspark_or_dflash_pair(
            variant="qwen3_dflash", block_size=16
        )
        p_q35 = build_qwen3_next_or_qwen35_mtp_pair(variant="qwen35_dense_mtp")
        p_q4 = build_qwen4_exp_mtp_pair()
        p_glm5 = build_glm5_mtp_pair(layout="A")
        for p in (p_dflash, p_q35, p_q4, p_glm5):
            self.addCleanup(p.cleanup)

        _, _, _, _, d_dflash = _load_real_pair(
            p_dflash,
            SpeculativeType.DFLASH,
            15,
            dspark_mask_token_id=p_dflash.vocab_size - 1,
        )
        _, _, _, _, d_q35 = _load_real_pair(p_q35, SpeculativeType.MTP, 1)
        _, _, _, _, d_q4 = _load_real_pair(p_q4, SpeculativeType.MTP, 1)
        _, _, _, _, d_glm5 = _load_real_pair(p_glm5, SpeculativeType.MTP, 3)

        self.assertEqual(
            get_speculative_capabilities(d_dflash.py_model)["propose_method"],
            "forward_propose",
        )
        self.assertEqual(
            get_speculative_capabilities(d_q35.py_model)["propose_method"], "forward"
        )
        self.assertTrue(
            get_speculative_capabilities(d_q4.py_model)[
                "cuda_graph_draft_prefill_uses_request_lanes"
            ]
        )
        self.assertEqual(
            d_q4.py_model.mtp_input_projection.hc_hidden_size,
            4 * p_q4.hidden_size,
        )
        self.assertTrue(
            get_speculative_capabilities(d_glm5.py_model)["supports_mtp_indexer_share"]
        )

        # Verify multi-step E2E parity across MtpExecutor & PPExecutor with indexer share + CG
        outputs = {}
        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft_driver = ScriptedDraftPyModel(
                vocab_size=64,
                hidden_size=64,
                step_delta=1,
                supports_mtp_indexer_share=True,
                supports_shared_target_kv=True,
            )
            session = create_harness_session(
                target,
                draft_driver,
                sp_type=SpeculativeType.MTP,
                executor_kind=kind,
                gen_num_per_cycle=3,
                vocab_size=64,
                hidden_size=64,
                allow_cuda_graph=True,
                indexer_topk=4,
                is_sparse=True,
                target_model_type="glm_5",
                draft_model_type="glm_5_mtp",
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2, 3, 4], max_new_tokens=6, do_sample=False
                )
                self.assertFalse(res["has_error"], f"{kind} error: {res['error_info']}")
                outputs[kind] = res["generated_tokens"]
            finally:
                session.close()

        self.assertEqual(outputs["mtp"], [5, 6, 7, 8, 9, 10])
        self.assertEqual(outputs["pp"], outputs["mtp"])


if __name__ == "__main__":
    unittest.main()
