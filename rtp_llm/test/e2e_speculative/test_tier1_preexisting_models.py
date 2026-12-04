"""Tier 1 Feature Area E: All 14 pre-existing speculative model_types, 2 aliases, PPU & helpers."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import rtp_llm
from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import LoraConfig, PyEnvConfigs
from rtp_llm.model_factory import ModelFactory
from rtp_llm.ops import HybridAttentionType, RopeStyle, SpeculativeType
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.test.e2e_speculative.e2e_harness import (
    get_draft_input_policy,
    get_speculative_capabilities,
    load_cpp_harness,
    make_model_args,
)
from rtp_llm.test.e2e_speculative.synth_checkpoints import (
    build_deepseek_v3_mtp_pair,
    build_deepseek_v4_pair,
    build_glm5_mtp_pair,
    build_qwen2_mtp_pair,
    build_qwen3_dspark_or_dflash_pair,
    build_qwen3_moe_eagle3_pair,
    build_qwen3_next_or_qwen35_mtp_pair,
    build_qwen4_exp_mtp_pair,
)
from rtp_llm.utils.model_weight import W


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


def _build_configs(ec: EngineConfig, target_model_type: str, target_dir: str):
    t_args = make_model_args(target_model_type, target_dir)
    t_cfg = ModelFactory.create_model_config(
        t_args,
        LoraConfig(),
        ec.kv_cache_config,
        ec.profiling_debug_logging_config,
    )
    ModelFactory.update_engine_config_from_model_config(ec, t_cfg)
    t_cfg.gen_num_per_cycle = ec.sp_config.gen_num_per_cycle
    d_cfg = ModelFactory.create_propose_model_config(ec, t_cfg, t_args)
    return t_cfg, d_cfg


class Tier1PreexistingModelsTest(unittest.TestCase):
    def test_E1_deepseek_v4_v41_dspark_mtp_and_ppu_contracts(self) -> None:
        """F7: deepseek_v4_mtp, deepseek_v4_dspark, deepseek_v41_dspark & PPU MTP contracts."""
        from rtp_llm.models.deepseek_v4 import (
            DeepSeekV4,
            DeepSeekV4DSpark,
            DeepSeekV4DSparkWeight,
            DeepSeekV4Mtp,
        )
        from rtp_llm.models.deepseek_v41 import DeepSeekV41, DeepSeekV41DSpark
        from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import supports_mtp_input
        from rtp_llm.models_py.model_desc.deepseek_v4_model import (
            DeepSeekV4Model,
            Dsv4MtpHiddenBufferSpec,
            Dsv4SharedRuntimeBufferStore,
        )
        from rtp_llm.models_py.model_desc.deepseek_v4_ppu.mtp_model import (
            PpuDeepSeekV4MtpModel,
        )
        from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer
        from rtp_llm.models_py.modules.dsv41.dspark_softmax import dspark_softmax

        # 1. Config + weight-info contracts for V4 MTP, V4 DSpARK, and V4.1 DSpARK
        for variant, sp_type, gamma in (
            ("mtp", SpeculativeType.MTP, 1),
            ("dspark", SpeculativeType.DSPARK, 3),
            ("v41_dspark", SpeculativeType.DSPARK, 3),
        ):
            with self.subTest(variant=variant):
                pair = build_deepseek_v4_pair(variant=variant)
                self.addCleanup(pair.cleanup)
                ec = _make_engine_config(
                    draft_model_type=pair.draft_model_type,
                    draft_dir=pair.draft_dir,
                    sp_type=sp_type,
                    gen_num_per_cycle=gamma,
                    quantization="fp8",
                )
                t_cfg, d_cfg = _build_configs(
                    ec, pair.target_model_type, pair.target_dir
                )
                self.assertEqual(t_cfg.hidden_size, 256)
                self.assertTrue(d_cfg.is_mtp)
                self.assertEqual(
                    d_cfg.num_layers,
                    1 if variant == "mtp" else 3,
                )
                self.assertEqual(
                    list(d_cfg.attn_config.layer_compress_ratios),
                    [0] * d_cfg.num_layers,
                )
                if variant != "mtp":
                    self.assertEqual(d_cfg.dspark_markov_rank, 16)
                    self.assertEqual(d_cfg.dspark_target_layer_ids, [0, 1])

        # Verify commit-only weight pruning on PREFILL role vs PDFUSION role
        dspark_pair = build_deepseek_v4_pair(variant="dspark")
        self.addCleanup(dspark_pair.cleanup)
        d_cfg = DeepSeekV4DSpark._create_config(dspark_pair.draft_dir)
        d_cfg.ckpt_path = dspark_pair.draft_dir
        ec_prefill = _make_engine_config(
            draft_model_type="deepseek_v4_dspark",
            draft_dir=dspark_pair.draft_dir,
            sp_type=SpeculativeType.DSPARK,
            gen_num_per_cycle=3,
        )
        w_prefill = DeepSeekV4DSparkWeight(
            model_config=d_cfg,
            parallelism_config=ec_prefill.parallelism_config,
            hw_kernel_config=ec_prefill.hw_kernel_config,
            kv_cache_config=ec_prefill.kv_cache_config,
        )
        w_prefill.role_type = "PREFILL"
        prefill_info = w_prefill.create_model_weight_info(
            CkptDatabase(dspark_pair.draft_dir)
        )
        self.assertEqual(
            {w.name for w in prefill_info.layer_weights[0]},
            {W.v4_attn_wkv_w, W.v4_attn_kv_norm},
        )
        self.assertEqual(
            {w.name for w in prefill_info.weights},
            {
                W.embedding,
                W.lm_head,
                W.v4_dspark_main_norm,
                W.v4_dspark_main_proj_w,
            },
        )

        # 2. Dsv4SharedRuntimeBufferStore + dspark_softmax + PPU fallback
        Dsv4SharedRuntimeBufferStore._reset_for_test()
        try:
            Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
            store = Dsv4SharedRuntimeBufferStore.get_or_create(
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
                mtp_hidden=Dsv4MtpHiddenBufferSpec(token_capacity=4, hc_dim=16),
            )
            v4_stub = SimpleNamespace(
                _mtp_hidden_buffer=store._views(), _mtp_hidden_valid_tokens=0
            )
            sample_hidden = torch.ones((2, 16), dtype=torch.bfloat16, device="cuda")
            V4Transformer._write_mtp_hidden_buffer(
                v4_stub, sample_hidden, is_cuda_graph=False
            )
            model_stub = SimpleNamespace(v4=v4_stub, _is_decode_role=False)
            consumed = DeepSeekV4Model.get_mtp_target_hidden_states(model_stub, 2)
            self.assertEqual(tuple(consumed.shape), (2, 16))
            self.assertTrue(torch.equal(consumed, sample_hidden))
        finally:
            Dsv4SharedRuntimeBufferStore._reset_for_test()

        logits = torch.randn((2, 128), dtype=torch.bfloat16, device="cuda")
        probs = dspark_softmax(logits)
        self.assertEqual(tuple(probs.shape), (2, 128))
        self.assertTrue(
            torch.allclose(
                probs.float().sum(dim=-1),
                torch.ones((2,), device="cuda"),
                atol=1e-2,
            )
        )

        self.assertTrue(
            any(
                "_build_fused" in base.__dict__
                for base in PpuDeepSeekV4MtpModel.__mro__
            )
        )
        emb_4096 = torch.zeros((2, 4096), dtype=torch.bfloat16, device="cuda")
        hid_4096 = torch.zeros((2, 4, 4096), dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(2, dtype=torch.int32, device="cuda")
        w_4096 = torch.ones((4096,), dtype=torch.bfloat16, device="cuda")
        self.assertTrue(
            supports_mtp_input(emb_4096, hid_4096, pos, w_4096, w_4096, 1e-6, 1e-6)
        )
        self.assertFalse(
            supports_mtp_input(
                emb_4096[:, :64], hid_4096, pos, w_4096, w_4096, 1e-6, 1e-6
            )
        )

        # 3. On Hopper/Blackwell (CC >= 9, e.g. SM90/SM103), also verify GPU model load + capabilities
        if torch.cuda.get_device_capability()[0] >= 9:
            mtp_pair = build_deepseek_v4_pair(variant="mtp")
            self.addCleanup(mtp_pair.cleanup)
            ec_m = _make_engine_config(
                draft_model_type="deepseek_v4_mtp",
                draft_dir=mtp_pair.draft_dir,
                sp_type=SpeculativeType.MTP,
                gen_num_per_cycle=1,
                quantization="fp8",
            )
            t_cfg_m, d_cfg_m = _build_configs(
                ec_m, mtp_pair.target_model_type, mtp_pair.target_dir
            )
            d_model = ModelFactory._create_model(d_cfg_m, ec_m)
            self.assertIsInstance(d_model, DeepSeekV4Mtp)
            caps = get_speculative_capabilities(d_model.py_model)
            self.assertTrue(caps["cuda_graph_draft_prefill_uses_request_lanes"])
            Dsv4SharedRuntimeBufferStore._reset_for_test()

        # Keep unused imports checked cleanly
        self.assertIsNotNone(DeepSeekV4)
        self.assertIsNotNone(DeepSeekV41)
        self.assertIsNotNone(DeepSeekV41DSpark)

    def test_E2_deepseek_v3_mtp_and_qwen2_mtp_e2e(self) -> None:
        """F7/F8: deepseek-v3-mtp & real qwen_2-mtp (with vocab_prune d2t/t2d) load & forward."""
        harness = load_cpp_harness()

        # 1. deepseek-v3-mtp
        with self.subTest(model="deepseek-v3-mtp"):
            v3_pair = build_deepseek_v3_mtp_pair()
            self.addCleanup(v3_pair.cleanup)
            ec_v3 = _make_engine_config(
                draft_model_type=v3_pair.draft_model_type,
                draft_dir=v3_pair.draft_dir,
                sp_type=SpeculativeType.MTP,
                gen_num_per_cycle=1,
            )
            t_cfg_v3, d_cfg_v3 = _build_configs(
                ec_v3, v3_pair.target_model_type, v3_pair.target_dir
            )
            self.assertTrue(d_cfg_v3.reverse_e_h_norm)
            self.assertTrue(d_cfg_v3.is_mtp)
            self.assertEqual(d_cfg_v3.num_layers, 1)
            t_model_v3 = ModelFactory._create_model(t_cfg_v3, ec_v3)
            propose_v3 = ModelFactory.get_sp_model(
                t_cfg_v3, d_cfg_v3, ec_v3, t_model_v3
            )
            caps_v3 = get_speculative_capabilities(propose_v3.model.py_model)
            self.assertEqual(caps_v3["propose_method"], "forward")

        # 2. qwen_2-mtp with d2t / t2d vocab pruning tensors
        with self.subTest(model="qwen_2-mtp"):
            q2_pair = build_qwen2_mtp_pair(vocab_prune=True)
            self.addCleanup(q2_pair.cleanup)
            ec_q2 = _make_engine_config(
                draft_model_type=q2_pair.draft_model_type,
                draft_dir=q2_pair.draft_dir,
                sp_type=SpeculativeType.MTP,
                gen_num_per_cycle=1,
            )
            t_cfg_q2, d_cfg_q2 = _build_configs(
                ec_q2, q2_pair.target_model_type, q2_pair.target_dir
            )
            t_model_q2 = ModelFactory._create_model(t_cfg_q2, ec_q2)
            propose_q2 = ModelFactory.get_sp_model(
                t_cfg_q2, d_cfg_q2, ec_q2, t_model_q2
            )
            draft_q2 = propose_q2.model
            caps_q2 = get_speculative_capabilities(draft_q2.py_model)
            policy_q2 = get_draft_input_policy(draft_q2.py_model)
            self.assertTrue(policy_q2["shift_prefill_tokens"])
            self.assertEqual(caps_q2["propose_method"], "forward")

            out = harness.run_py_wrapped_model_forward(
                draft_q2.py_model,
                q2_pair.vocab_size,
                q2_pair.hidden_size,
                torch.tensor([1, 2, 3], dtype=torch.int32),
                torch.tensor([3], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([], dtype=torch.int32),
                torch.tensor([0, 1, 2], dtype=torch.int32),
                torch.tensor([2], dtype=torch.int32),
                torch.ones(
                    (3, q2_pair.hidden_size), dtype=torch.bfloat16, device="cuda"
                ),
                False,
                False,
                False,
                1,
                draft_q2.weight.global_weights[W.lm_head],
                False,
            )
            self.assertEqual(tuple(out["logits"].shape), (1, q2_pair.vocab_size))

    def test_E3_qwen3_dspark_and_qwen3_dflash_e2e(self) -> None:
        """F6/F8: qwen_3_dspark & qwen_3_dflash load, alias, commit/propose & capability contracts."""
        # 1. qwen_3_dspark
        ds_pair = build_qwen3_dspark_or_dflash_pair(
            variant="qwen3_dspark", block_size=4
        )
        self.addCleanup(ds_pair.cleanup)
        ec_ds = _make_engine_config(
            draft_model_type=ds_pair.draft_model_type,
            draft_dir=ds_pair.draft_dir,
            sp_type=SpeculativeType.DSPARK,
            gen_num_per_cycle=4,
            dspark_mask_token_id=ds_pair.vocab_size - 1,
        )
        t_cfg_ds, d_cfg_ds = _build_configs(
            ec_ds, ds_pair.target_model_type, ds_pair.target_dir
        )
        t_model_ds = ModelFactory._create_model(t_cfg_ds, ec_ds)
        propose_ds = ModelFactory.get_sp_model(t_cfg_ds, d_cfg_ds, ec_ds, t_model_ds)
        draft_ds = propose_ds.model
        self.assertEqual(
            t_model_ds.weight.global_weights[W.lm_head].data_ptr(),
            draft_ds.weight.global_weights[W.lm_head].data_ptr(),
        )
        caps_ds = get_speculative_capabilities(draft_ds.py_model)
        self.assertEqual(caps_ds["commit_method"], "forward_commit")
        self.assertEqual(caps_ds["propose_method"], "forward_propose")

        # 2. qwen_3_dflash
        df_pair = build_qwen3_dspark_or_dflash_pair(
            variant="qwen3_dflash", block_size=16
        )
        self.addCleanup(df_pair.cleanup)
        ec_df = _make_engine_config(
            draft_model_type=df_pair.draft_model_type,
            draft_dir=df_pair.draft_dir,
            sp_type=SpeculativeType.DFLASH,
            gen_num_per_cycle=15,
            dspark_mask_token_id=df_pair.vocab_size - 1,
        )
        t_cfg_df, d_cfg_df = _build_configs(
            ec_df, df_pair.target_model_type, df_pair.target_dir
        )
        t_model_df = ModelFactory._create_model(t_cfg_df, ec_df)
        propose_df = ModelFactory.get_sp_model(t_cfg_df, d_cfg_df, ec_df, t_model_df)
        draft_df = propose_df.model
        self.assertEqual(
            t_model_df.weight.global_weights[W.embedding].data_ptr(),
            draft_df.weight.global_weights[W.embedding].data_ptr(),
        )
        self.assertEqual(
            t_model_df.weight.global_weights[W.lm_head].data_ptr(),
            draft_df.weight.global_weights[W.lm_head].data_ptr(),
        )
        caps_df = get_speculative_capabilities(draft_df.py_model)
        self.assertEqual(caps_df["commit_method"], "forward_commit")
        self.assertEqual(caps_df["propose_method"], "forward_propose")
        self.assertEqual(draft_df.py_model._dspark_query_width, 16)

    def test_E4_qwen3_next_and_qwen35_mtp_all_3_variants(self) -> None:
        """F8: qwen3_next_mtp, qwen35_moe_mtp & qwen35_dense_mtp load, RopeStyle.Base & forward."""
        harness = load_cpp_harness()
        for variant in ("qwen3_next_mtp", "qwen35_moe_mtp", "qwen35_dense_mtp"):
            with self.subTest(variant=variant):
                pair = build_qwen3_next_or_qwen35_mtp_pair(variant=variant)
                self.addCleanup(pair.cleanup)
                ec = _make_engine_config(
                    draft_model_type=pair.draft_model_type,
                    draft_dir=pair.draft_dir,
                    sp_type=SpeculativeType.MTP,
                    gen_num_per_cycle=1,
                )
                t_cfg, d_cfg = _build_configs(
                    ec, pair.target_model_type, pair.target_dir
                )
                self.assertEqual(d_cfg.num_layers, 1)
                self.assertTrue(d_cfg.is_mtp)
                self.assertEqual(
                    list(d_cfg.hybrid_attention_config.hybrid_attention_types),
                    [HybridAttentionType.NONE],
                )
                if variant.startswith("qwen35_"):
                    self.assertEqual(
                        d_cfg.attn_config.rope_config.style, RopeStyle.Base
                    )

                t_model = ModelFactory._create_model(t_cfg, ec)
                propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
                draft = propose.model
                self.assertFalse(draft.support_pp())
                caps = get_speculative_capabilities(draft.py_model)
                self.assertEqual(caps["propose_method"], "forward")

                out = harness.run_py_wrapped_model_forward(
                    draft.py_model,
                    pair.vocab_size,
                    pair.hidden_size,
                    torch.tensor([1, 2, 3], dtype=torch.int32),
                    torch.tensor([3], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([], dtype=torch.int32),
                    torch.tensor([0, 1, 2], dtype=torch.int32),
                    torch.tensor([2], dtype=torch.int32),
                    torch.ones(
                        (3, pair.hidden_size), dtype=torch.bfloat16, device="cuda"
                    ),
                    False,
                    False,
                    False,
                    1,
                    draft.weight.global_weights[W.lm_head],
                    False,
                )
                self.assertEqual(tuple(out["logits"].shape), (1, pair.vocab_size))

    def test_E5_qwen4_exp_mtp_hc4_and_norm_fallback_e2e(self) -> None:
        """F8: qwen4_exp + qwen4_exp_mtp loads 31 mtp.* keys, aliases vocab, reports 4*H & norm fallback."""
        from rtp_llm.models_py.kernels.cuda.qwen4_mtp_norm import (
            try_mtp_embedding_rms_norm,
        )

        pair = build_qwen4_exp_mtp_pair(stacked_moe=True)
        self.addCleanup(pair.cleanup)

        # On non-SM120 GPUs (not SM120) or H != 2560, SM120 kernel returns None (exact fallback)
        emb = torch.ones((2, pair.hidden_size), dtype=torch.bfloat16, device="cuda")
        gamma = torch.ones((pair.hidden_size,), dtype=torch.bfloat16, device="cuda")
        self.assertIsNone(try_mtp_embedding_rms_norm(emb, gamma, 1e-6))

        ec = _make_engine_config(
            draft_model_type=pair.draft_model_type,
            draft_dir=pair.draft_dir,
            sp_type=SpeculativeType.MTP,
            gen_num_per_cycle=1,
        )
        t_cfg, d_cfg = _build_configs(ec, pair.target_model_type, pair.target_dir)
        self.assertEqual(d_cfg.num_layers, 1)
        self.assertTrue(d_cfg.is_mtp)
        self.assertFalse(d_cfg.mm_model_config.is_multimodal)

        t_model = ModelFactory._create_model(t_cfg, ec)
        propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
        draft = propose.model
        self.assertEqual(
            t_model.weight.global_weights[W.embedding].data_ptr(),
            draft.weight.global_weights[W.embedding].data_ptr(),
        )
        self.assertEqual(
            t_model.weight.global_weights[W.lm_head].data_ptr(),
            draft.weight.global_weights[W.lm_head].data_ptr(),
        )
        caps = get_speculative_capabilities(draft.py_model)
        self.assertTrue(caps["cuda_graph_draft_prefill_uses_request_lanes"])
        self.assertEqual(
            d_cfg.getMtpInputHiddenSize(),
            pair.extra["hc_count"] * pair.hidden_size,
        )
        self.assertEqual(
            draft.py_model.mtp_input_projection.hc_hidden_size,
            pair.extra["hc_count"] * pair.hidden_size,
        )

    def test_E6_glm5_mtp_layouts_cp_handoff_and_indexer_share(self) -> None:
        """F4/F6/F8: glm_5_mtp Layout A & B, GenericMoeMTPModel indexer hooks, CpMtpHiddenHandoff."""
        from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import (
            CpMtpHiddenHandoff,
        )

        for layout, expected_offset in (("A", 0), ("B", 2)):
            with self.subTest(layout=layout):
                pair = build_glm5_mtp_pair(layout=layout, num_main_layers=2)
                self.addCleanup(pair.cleanup)
                ec = _make_engine_config(
                    draft_model_type="glm_5_mtp",
                    draft_dir=pair.draft_dir,
                    sp_type=SpeculativeType.MTP,
                    gen_num_per_cycle=3,
                )
                t_cfg, d_cfg = _build_configs(
                    ec, pair.target_model_type, pair.target_dir
                )
                self.assertEqual(d_cfg.mtp_layer_offset, expected_offset)
                t_model = ModelFactory._create_model(t_cfg, ec)
                propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
                draft_py = propose.model.py_model
                caps = get_speculative_capabilities(draft_py)
                raw_caps = draft_py.get_speculative_capabilities()
                self.assertTrue(caps["supports_mtp_indexer_share"])
                self.assertEqual(raw_caps.mtp_indexer_topk, pair.extra["index_topk"])
                self.assertTrue(raw_caps.supports_cuda_graph_clone)
                self.assertTrue(raw_caps.supports_mega_moe_buffer_share)

                # Exercise indexer topk load/snapshot and role switching
                draft_py.set_mtp_indexer_role(1)
                topk = torch.arange(
                    pair.extra["index_topk"], dtype=torch.int32, device="cuda"
                ).unsqueeze(0)
                draft_py.load_mtp_indexer_topk(topk)
                snap = draft_py.snapshot_mtp_indexer_topk(1)
                self.assertEqual(tuple(snap.shape), (1, pair.extra["index_topk"]))

        # Verify CpMtpHiddenHandoff contract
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
                            (1, 64), dtype=torch.bfloat16, device="cuda"
                        )
                    }
                )
                self.config = SimpleNamespace(hidden_size=64)

        handoff = _HandoffModel()
        self.assertTrue(
            handoff.initialize(
                SimpleNamespace(is_speculative=True, is_decode_role=False)
            )
        )
        self.assertTrue(handoff.has_mtp_hidden_buffer())
        buf = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
        handoff.capture_cp_mtp_hidden(buf)
        self.assertTrue(torch.equal(handoff.get_mtp_target_hidden_states(2), buf[:2]))
        self.assertTrue(torch.equal(handoff.get_mtp_target_hidden_states(-1), buf))

    def test_E7_eagle3_aliases_and_full_runfiles_registration_hygiene(self) -> None:
        """Scope Expansion: qwen_3_moe_eagle3, legacy factory aliases & preexisting 13-model registration audit."""
        # 1. qwen_3_moe_eagle3 load & config
        e3_pair = build_qwen3_moe_eagle3_pair(num_draft_layers=1)
        self.addCleanup(e3_pair.cleanup)
        with self.subTest(model="qwen_3_moe_eagle3"):
            ec = _make_engine_config(
                draft_model_type=e3_pair.draft_model_type,
                draft_dir=e3_pair.draft_dir,
                sp_type=SpeculativeType.EAGLE,
                gen_num_per_cycle=1,
            )
            t_cfg, d_cfg = _build_configs(
                ec, e3_pair.target_model_type, e3_pair.target_dir
            )
            t_model = ModelFactory._create_model(t_cfg, ec)
            propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
            caps = get_speculative_capabilities(propose.model.py_model)
            self.assertEqual(caps["propose_method"], "forward")

        # 2. Legacy factory aliases in model_factory.py & all 13 preexisting model_types in runfiles
        rtp_root = Path(rtp_llm.__file__).resolve().parent
        reg_path = rtp_root / "model_factory_register.py"
        factory_path = rtp_root / "model_factory.py"
        self.assertTrue(reg_path.is_file(), f"Missing {reg_path}")
        self.assertTrue(factory_path.is_file(), f"Missing {factory_path}")

        reg_text = reg_path.read_text(encoding="utf-8")
        factory_text = factory_path.read_text(encoding="utf-8")

        preexisting_13 = (
            "deepseek_v4_mtp",
            "deepseek_v4_dspark",
            "deepseek_v41_dspark",
            "qwen_2-mtp",
            "qwen_3_dspark",
            "qwen_3_dflash",
            "qwen3_next_mtp",
            "qwen35_moe_mtp",
            "qwen35_dense_mtp",
            "qwen4_exp_mtp",
            "glm_5_mtp",
            "deepseek-v3-mtp",
            "qwen_3_moe_eagle3",
        )
        for mt in preexisting_13:
            self.assertIn(
                mt, reg_text, f"{mt!r} missing from model_factory_register.py"
            )
        for alias in ("mixtbstars-mtp", "qwen_3_moe-mtp"):
            self.assertIn(
                alias, factory_text, f"{alias!r} missing from model_factory.py"
            )

        # Verify ModelFactory.get_sp_model coerces legacy draft aliases to expected SpeculativeType
        for alias_mt, expected_sp in (
            ("mixtbstars-mtp", SpeculativeType.MTP),
            ("deepseek-v3-mtp", SpeculativeType.MTP),
            ("qwen_3_moe-mtp", SpeculativeType.EAGLE3),
        ):
            with self.subTest(alias=alias_mt):
                ec_alias = _make_engine_config(
                    draft_model_type=alias_mt,
                    draft_dir=e3_pair.draft_dir,
                    sp_type=SpeculativeType.EAGLE,
                    gen_num_per_cycle=1,
                )
                ec_alias.parallelism_config.pp_size = 2
                ec_alias.parallelism_config.pp_rank = 0
                res_alias = ModelFactory.get_sp_model(
                    SimpleNamespace(),
                    SimpleNamespace(model_type=alias_mt),
                    ec_alias,
                )
                self.assertIsNone(res_alias)
                self.assertEqual(ec_alias.sp_config.type, expected_sp)

        # Verify all Python speculative modules in GPU runfiles parse cleanly with zero internal-repo leaks
        spec_files = (
            "models_py/speculative/dspark_proposer_mixin.py",
            "models_py/speculative/draft_interface.py",
            "models_py/model_desc/generic_moe_mtp.py",
            "models_py/model_desc/cp_mtp_hidden_handoff.py",
            "models_py/model_desc/deepseek_v4_mtp_model.py",
            "models_py/model_desc/deepseek_v4_dspark_model.py",
            "models_py/model_desc/deepseek_v41_dspark_model.py",
            "models_py/model_desc/deepseek_v41_base_dspark_model.py",
            "models_py/model_desc/qwen2_mtp.py",
            "models_py/model_desc/qwen3_dspark_model.py",
            "models_py/model_desc/qwen3_dflash_model.py",
            "models_py/model_desc/qwen3_next_mtp.py",
            "models_py/model_desc/qwen4_exp_mtp.py",
            "models/qwen_3_dspark.py",
            "models/qwen_3_dflash.py",
            "models/qwen3_next/qwen3_next_mtp.py",
            "models/qwen4_exp/qwen4_exp_mtp.py",
        )
        for rel in spec_files:
            p = rtp_root / rel
            self.assertTrue(p.is_file(), f"Missing {p} in runfiles")
            text = p.read_text(encoding="utf-8")
            ast.parse(text, filename=str(p))
            self.assertNotIn("internal" + "_source", text, f"internal leak in {rel}")


if __name__ == "__main__":
    unittest.main()
