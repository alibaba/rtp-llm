import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel
from rtp_llm.models_py.model_desc.glm5 import Glm5MoeModel
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.speculative.draft_interface import (
    DraftInputPolicy,
    MultimodalShiftMode,
)


class _DummyBaseModel(GptModelBase):
    pass


class _LegacyProbeModel(GptModelBase):
    _mtp_indexer_share_enabled = True

    def forward_propose(self, inputs, fmha_impl=None):
        del inputs, fmha_impl
        return None

    def forward_commit(self, inputs, fmha_impl=None):
        del inputs, fmha_impl
        return None

    def shared_target_kv_layers(self):
        return {"shared_kv": [1, 3]}

    def cuda_graph_position_id_len_factor(self):
        return 4

    def needs_context_total_kv_length(self):
        return True

    def needs_target_verify_seq_len_plus_1(self):
        return False

    def eager_outputs_owned(self):
        return True

    def cuda_graph_input_hidden_size(self):
        return 256

    def cuda_graph_draft_prefill_uses_request_lanes(self):
        return True

    def clone_for_cuda_graph(self):
        return self


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/ROCm")
class GptModelBaseSpecHooksTest(unittest.TestCase):
    def test_base_defaults_and_legacy_probe_capabilities(self):
        base = object.__new__(_DummyBaseModel)
        base_caps = base.get_speculative_capabilities()
        self.assertEqual(base_caps.propose_method, "forward")
        self.assertIsNone(base_caps.commit_method)
        self.assertTrue(base_caps.skip_post_layers_on_commit)
        self.assertIsNone(base_caps.needs_context_total_kv_length)
        self.assertIsNone(base_caps.cuda_graph_position_id_len_factor)
        self.assertFalse(base_caps.supports_shared_target_kv)
        self.assertEqual(base_caps.shared_target_kv_layers, {})
        self.assertFalse(base_caps.supports_cuda_graph_clone)
        self.assertFalse(base_caps.skips_lm_head_on_propose)
        self.assertIsNone(base_caps.sample_method)

        class _DelegatedSamplerModel(GptModelBase):
            def owns_draft_sampling(self):
                return True

            def skips_lm_head_on_propose(self):
                return True

            def sample_draft(self, propose_output, sampling_ctx):
                return propose_output

        delegated = object.__new__(_DelegatedSamplerModel)
        delegated_caps = delegated.get_speculative_capabilities()
        self.assertTrue(delegated_caps.owns_draft_sampling)
        self.assertTrue(delegated_caps.skips_lm_head_on_propose)
        self.assertEqual(delegated_caps.sample_method, "sample_draft")

        policy = base.get_draft_input_policy()
        self.assertIsInstance(policy, DraftInputPolicy)
        self.assertEqual(
            policy.multimodal_shift_mode,
            MultimodalShiftMode.SHIFT_AFTER_TARGET,
        )
        self.assertFalse(policy.has_prepare_draft_prefill_hook)
        self.assertIsNone(base.prepare_draft_prefill_inputs(None, {}))
        base.initialize_draft_resources(SimpleNamespace())

        # Preserve CudaGraphRunner's own probe contract without base no-ops.
        for hook_name in (
            "on_cuda_graph_warmup",
            "on_cuda_graph_capture",
            "on_cuda_graph_replay",
        ):
            for base_cls in GptModelBase.__mro__:
                self.assertNotIn(hook_name, base_cls.__dict__)

        probed = object.__new__(_LegacyProbeModel)
        caps = probed.get_speculative_capabilities()
        self.assertEqual(caps.propose_method, "forward_propose")
        self.assertEqual(caps.commit_method, "forward_commit")
        self.assertTrue(caps.needs_context_total_kv_length)
        self.assertFalse(caps.needs_target_verify_seq_len_plus_1)
        self.assertTrue(caps.eager_outputs_owned)
        self.assertEqual(caps.cuda_graph_input_hidden_size, 256)
        self.assertEqual(caps.cuda_graph_position_id_len_factor, 4)
        self.assertTrue(caps.cuda_graph_draft_prefill_uses_request_lanes)
        self.assertTrue(caps.supports_mtp_indexer_share)
        self.assertTrue(caps.supports_shared_target_kv)
        self.assertEqual(caps.shared_target_kv_layers, {"shared_kv": [1, 3]})
        self.assertTrue(caps.supports_cuda_graph_clone)

    def test_generic_moe_mtp_and_glm5_capabilities(self):
        mtp_model = object.__new__(GenericMoeMTPModel)
        mtp_model._mtp_indexer_share_enabled = True
        mtp_model.config = SimpleNamespace(
            attn_config=SimpleNamespace(indexer_topk=64)
        )
        mtp_caps = mtp_model.get_speculative_capabilities()
        self.assertTrue(mtp_caps.supports_mtp_indexer_share)
        self.assertEqual(mtp_caps.mtp_indexer_topk, 64)
        self.assertTrue(mtp_caps.supports_cuda_graph_clone)
        self.assertTrue(mtp_caps.supports_mega_moe_buffer_share)

        glm5 = object.__new__(Glm5MoeModel)
        glm5_caps = glm5.get_speculative_capabilities()
        self.assertTrue(glm5_caps.requires_prefill_role_for_speculative_cp)

    def test_preexisting_mtp_and_eagle3_capabilities_and_policies(self):
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.generic_moe_mtp import (
            _mtp_indexer_share_active,
        )
        from rtp_llm.models_py.model_desc.qwen2_mtp import Qwen2MtpModel
        from rtp_llm.models_py.model_desc.qwen3_eagle3_model import Qwen3Eagle3Model
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel
        from rtp_llm.models_py.model_desc.qwen4_exp_mtp import Qwen4ExpMTPModel
        from rtp_llm.ops import ParallelismConfig
        from rtp_llm.ops.compute_ops import PyModelInputs
        from rtp_llm.utils.model_weight import W

        # Qwen2MtpModel
        q2 = object.__new__(Qwen2MtpModel)
        q2.config = SimpleNamespace(hidden_size=1024)
        q2_caps = q2.get_speculative_capabilities()
        self.assertEqual(q2_caps.propose_method, "forward")
        self.assertIsNone(q2_caps.commit_method)
        self.assertFalse(q2_caps.owns_draft_sampling)
        self.assertEqual(q2_caps.cuda_graph_input_hidden_size, 1024)
        self.assertEqual(
            q2.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # Qwen3NextMTPModel
        q3n = object.__new__(Qwen3NextMTPModel)
        q3n.config = SimpleNamespace(hidden_size=2048)
        q3n_caps = q3n.get_speculative_capabilities()
        self.assertEqual(q3n_caps.propose_method, "forward")
        self.assertFalse(q3n_caps.owns_draft_sampling)
        self.assertEqual(q3n_caps.cuda_graph_input_hidden_size, 2048)
        self.assertEqual(
            q3n.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.SHIFT_AFTER_TARGET,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # Qwen4ExpMTPModel (keeps direct methods alongside capabilities)
        q4 = object.__new__(Qwen4ExpMTPModel)
        q4.config = SimpleNamespace(
            attn_config=SimpleNamespace(rope_config=SimpleNamespace(index_factor=3)),
            getMtpInputHiddenSize=lambda: 4096,
        )
        self.assertTrue(q4.cuda_graph_draft_prefill_uses_request_lanes())
        self.assertEqual(q4.cuda_graph_position_id_len_factor(), 3)
        q4_caps = q4.get_speculative_capabilities()
        self.assertTrue(q4_caps.cuda_graph_draft_prefill_uses_request_lanes)
        self.assertEqual(q4_caps.cuda_graph_position_id_len_factor, 3)
        self.assertEqual(q4_caps.cuda_graph_input_hidden_size, 4096)
        self.assertEqual(
            q4.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.SHIFT_AFTER_TARGET,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # GenericMoeMTPModel explicit supports_mtp_indexer_share without model_type=='glm_5_mtp'
        no_cp = SimpleNamespace(prefill_cp_config=None)
        custom_cfg = SimpleNamespace(
            model_type="custom_mtp",
            supports_mtp_indexer_share=True,
            attn_config=SimpleNamespace(is_sparse=True),
        )
        self.assertTrue(_mtp_indexer_share_active(custom_cfg, no_cp, 1, 64))
        v3_cfg = SimpleNamespace(
            model_type="deepseek-v3-mtp",
            supports_mtp_indexer_share=False,
            attn_config=SimpleNamespace(is_sparse=True),
        )
        self.assertFalse(_mtp_indexer_share_active(v3_cfg, no_cp, 1, 64))

        gen_mtp = object.__new__(GenericMoeMTPModel)
        gen_mtp._mtp_indexer_share_enabled = False
        gen_mtp.config = SimpleNamespace(
            hidden_size=512, attn_config=SimpleNamespace(indexer_topk=0)
        )
        gen_caps = gen_mtp.get_speculative_capabilities()
        self.assertEqual(gen_caps.cuda_graph_input_hidden_size, 512)
        self.assertEqual(
            gen_mtp.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # Qwen3Eagle3Model synthetic instantiation with W.eagle3_* (+ optional final_ln_gamma)
        device = torch.device("cuda")
        for include_final_norm in (False, True):
            with self.subTest(include_final_norm=include_final_norm):
                cfg = ModelConfig()
                cfg.num_layers = 1
                cfg.hidden_size = 16
                cfg.inter_size = 32
                cfg.vocab_size = 32
                cfg.max_seq_len = 64
                cfg.layernorm_eps = 1e-6
                cfg.activation_type = "SiGLU"
                cfg.qk_norm = True
                cfg.is_mtp = True
                cfg.attn_config.head_num = 2
                cfg.attn_config.kv_head_num = 1
                cfg.attn_config.size_per_head = 8
                par = ParallelismConfig()

                weights = ModelWeights(1, str(device), torch.bfloat16)
                weights.set_global_weight(
                    W.embedding,
                    torch.randn(32, 16, device=device, dtype=torch.bfloat16) * 0.02,
                )
                weights.set_global_weight(
                    W.lm_head,
                    torch.randn(32, 16, device=device, dtype=torch.bfloat16) * 0.02,
                )
                if include_final_norm:
                    weights.set_global_weight(
                        W.final_ln_gamma,
                        torch.ones(16, device=device, dtype=torch.bfloat16),
                    )
                lw = weights.weights[0]
                lw[W.pre_ln_gamma] = torch.ones(
                    16, device=device, dtype=torch.bfloat16
                )
                lw[W.post_ln_gamma] = torch.ones(
                    16, device=device, dtype=torch.bfloat16
                )
                lw[W.q_ln_gamma] = torch.ones(8, device=device, dtype=torch.bfloat16)
                lw[W.k_ln_gamma] = torch.ones(8, device=device, dtype=torch.bfloat16)
                lw[W.attn_qkv_w] = (
                    torch.randn(16, 32, device=device, dtype=torch.bfloat16) * 0.02
                )
                lw[W.attn_o_w] = (
                    torch.randn(16, 16, device=device, dtype=torch.bfloat16) * 0.02
                )
                lw[W.ffn_w1] = (
                    torch.randn(16, 32, device=device, dtype=torch.bfloat16) * 0.02
                )
                lw[W.ffn_w3] = (
                    torch.randn(16, 32, device=device, dtype=torch.bfloat16) * 0.02
                )
                lw[W.ffn_w2] = (
                    torch.randn(32, 16, device=device, dtype=torch.bfloat16) * 0.02
                )
                lw[W.eagle3_input_norm_gamma] = torch.ones(
                    16, device=device, dtype=torch.bfloat16
                )
                lw[W.eagle3_fc_norm_gamma] = torch.ones(
                    16, device=device, dtype=torch.bfloat16
                )
                lw[W.eagle3_fc_proj] = (
                    torch.randn(48, 16, device=device, dtype=torch.bfloat16) * 0.02
                )

                eagle3 = Qwen3Eagle3Model(cfg, par, weights, max_generate_batch_size=2)
                e_caps = eagle3.get_speculative_capabilities()
                self.assertEqual(e_caps.propose_method, "forward")
                self.assertFalse(e_caps.owns_draft_sampling)
                self.assertEqual(e_caps.cuda_graph_input_hidden_size, 48)
                self.assertEqual(
                    e_caps.cuda_graph_input_hidden_size,
                    eagle3._warmup_hidden_width(),
                )
                self.assertFalse(e_caps.keep_full_model_config_in_init)
                self.assertTrue(e_caps.single_module_only_in_init)
                self.assertEqual(
                    eagle3.get_draft_input_policy(),
                    DraftInputPolicy(
                        shift_prefill_tokens=True,
                        shift_prefill_positions=True,
                        multimodal_shift_mode=MultimodalShiftMode.NONE,
                        has_prepare_draft_prefill_hook=False,
                    ),
                )
                self.assertEqual(eagle3.norm is not None, include_final_norm)

                # Cacheless warmup (kv_cache=None, input_hiddens=empty)
                warmup_in = PyModelInputs()
                warmup_in.input_ids = torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                )
                warmup_in.input_hiddens = torch.empty(
                    (0,), dtype=torch.bfloat16, device=device
                )
                eagle3.layers = torch.nn.ModuleList([])  # skip FMHA impl in unit test
                out = eagle3.forward(warmup_in, fmha_impl=object())
                self.assertEqual(tuple(out.hidden_states.shape), (2, 16))

                # Forward with CUDA-graph-sized input_hiddens (width = 3 * hidden_size)
                cg_in = PyModelInputs()
                cg_in.input_ids = torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                )
                cg_in.input_hiddens = torch.randn(
                    (2, e_caps.cuda_graph_input_hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                cg_out = eagle3.forward(cg_in, fmha_impl=object())
                self.assertEqual(tuple(cg_out.hidden_states.shape), (2, 16))
                self.assertTrue(torch.isfinite(cg_out.hidden_states).all())

        # Prefer fc_proj.in_features over raw packed weight shape when available
        from unittest.mock import patch

        from rtp_llm.models_py.modules import LinearFactory

        orig_create = LinearFactory.create_linear_from_weights
        lw[W.eagle3_fc_proj] = (
            torch.randn(24, 16, device=device, dtype=torch.bfloat16) * 0.02
        )

        def _fake_packed_fc_proj(weights_dict, weight_key, *args, **kwargs):
            if weight_key == W.eagle3_fc_proj:
                return SimpleNamespace(in_features=96)
            return orig_create(weights_dict, weight_key, *args, **kwargs)

        with patch.object(
            LinearFactory,
            "create_linear_from_weights",
            side_effect=_fake_packed_fc_proj,
        ):
            packed_eagle3 = Qwen3Eagle3Model(
                cfg, par, weights, max_generate_batch_size=2
            )
        self.assertEqual(packed_eagle3._warmup_hidden_width(), 96)
        self.assertEqual(
            packed_eagle3.get_speculative_capabilities().cuda_graph_input_hidden_size,
            96,
        )


if __name__ == "__main__":
    unittest.main()
