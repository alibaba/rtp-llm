from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.deepseek_v2 import DeepSeekV3Mtp
from rtp_llm.models.deepseek_v4 import (
    DeepSeekV4,
    DeepSeekV4DSpark,
    DeepSeekV4Mtp,
    configure_ppu_scheduler,
)
from rtp_llm.models_py.model_desc.deepseek_v4_dspark_model import (
    DeepSeekV4DSparkModel,
)
from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.model_desc.deepseek_v4_mtp_model import DeepSeekV4MtpModel
from rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model import (
    DeepSeekV4DSparkModel as DeepSeekV41BaseDSparkModel,
)
from rtp_llm.models_py.model_desc.deepseek_v41_dspark_model import (
    DeepSeekV41DSparkModel,
)
from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel
from rtp_llm.models_py.speculative.draft_interface import (
    DraftInputPolicy,
    DraftSamplingContext,
    MultimodalShiftMode,
)
from rtp_llm.models_py.speculative.draft_sampling import run_dspark_markov_sampling
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


def _lookup_class_attr(cls, name: str):
    for base in cls.__mro__:
        if name in base.__dict__:
            return True, base.__dict__[name]
    return False, None


class DeepSeekV4SpeculativeHooksTest(unittest.TestCase):
    def test_v4_dspark_capabilities_policy_and_weights(self) -> None:
        model = object.__new__(DeepSeekV4DSparkModel)
        torch.nn.Module.__init__(model)
        model._v4_args = SimpleNamespace(dim=8, norm_eps=1e-6, vocab_size=6)
        model.config = SimpleNamespace(vocab_size=6)
        model.init_dspark_proposer(
            width=2,
            noise_token_id=1,
            aux_feature_dim=16,
            hidden_dim=8,
            owns_draft_sampling=True,
            skips_lm_head_on_propose=False,
            sample_method="sample_draft",
        )
        model.markov_w1 = None
        model.markov_w2 = None

        caps = model.get_speculative_capabilities()
        self.assertEqual(caps.propose_method, "forward_propose")
        self.assertEqual(caps.commit_method, "forward_commit")
        self.assertTrue(caps.owns_draft_sampling)
        self.assertFalse(caps.skips_lm_head_on_propose)
        self.assertEqual(caps.sample_method, "sample_draft")
        self.assertEqual(
            model.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # Commit-only PREFILL skips W.dspark_markov_w1/w2 cleanly.
        gw_commit = {
            W.v4_dspark_main_norm: torch.ones(16),
            W.v4_dspark_main_proj_w: torch.ones(8, 16),
            W.v4_dspark_main_proj_s: torch.ones(1, 1),
        }
        model._commit_only_prefill = True
        with patch(
            "rtp_llm.models_py.model_desc.deepseek_v4_dspark_model._v4_fp8_linear",
            return_value=torch.nn.Identity(),
        ):
            model._load_extra_weights(SimpleNamespace(global_weights=gw_commit))
        self.assertIsNone(model.markov_w1)
        self.assertIsNone(model.markov_w2)
        with self.assertRaises(RuntimeError):
            model.sample_draft(
                SimpleNamespace(logits=torch.zeros((2, 6))),
                DraftSamplingContext(
                    anchors=torch.tensor([0], dtype=torch.int32)
                ),
            )

        # Non-commit-only fails fast if Markov weights are missing.
        model._commit_only_prefill = False
        with patch(
            "rtp_llm.models_py.model_desc.deepseek_v4_dspark_model._v4_fp8_linear",
            return_value=torch.nn.Identity(),
        ):
            with self.assertRaises(KeyError):
                model._load_extra_weights(
                    SimpleNamespace(global_weights=gw_commit)
                )

            # Succeeds when W.dspark_markov_w1/w2 are present.
            w1 = torch.eye(6, 4, dtype=torch.float32)
            w2 = torch.eye(6, 4, dtype=torch.float32) * 3.0
            gw_decode = {
                **gw_commit,
                W.dspark_markov_w1: w1,
                W.dspark_markov_w2: w2,
            }
            model._load_extra_weights(SimpleNamespace(global_weights=gw_decode))
        self.assertIs(model.markov_w1, w1)
        self.assertIs(model.markov_w2, w2)

    def test_v41_dspark_preserves_cpp_sampling_and_policy(self) -> None:
        # V4.1 adaptive DSpARK must retain C++ confidence/adaptive draft sampling.
        for model_cls in (DeepSeekV41BaseDSparkModel, DeepSeekV41DSparkModel):
            with self.subTest(model_cls=model_cls.__name__):
                model = object.__new__(model_cls)
                torch.nn.Module.__init__(model)
                model.init_dspark_proposer(
                    width=2,
                    noise_token_id=1,
                    aux_feature_dim=16,
                    hidden_dim=8,
                )
                caps = model.get_speculative_capabilities()
                self.assertEqual(caps.propose_method, "forward_propose")
                self.assertEqual(caps.commit_method, "forward_commit")
                self.assertFalse(caps.owns_draft_sampling)
                self.assertFalse(caps.skips_lm_head_on_propose)
                self.assertIsNone(caps.sample_method)
                self.assertEqual(
                    model.get_draft_input_policy(),
                    DraftInputPolicy(
                        shift_prefill_tokens=True,
                        shift_prefill_positions=True,
                        multimodal_shift_mode=MultimodalShiftMode.NONE,
                        has_prepare_draft_prefill_hook=False,
                    ),
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_v4_dspark_sample_draft_and_warmup_cuda(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(21)
        vocab, padded_vocab, rank, batch, gamma, dim = 6, 8, 4, 2, 2, 8

        model = object.__new__(DeepSeekV4DSparkModel)
        torch.nn.Module.__init__(model)
        model._commit_only_prefill = False
        model._gen_num_per_cycle = gamma
        model._v4_args = SimpleNamespace(dim=dim, norm_eps=1e-6, vocab_size=vocab)
        model.config = SimpleNamespace(vocab_size=vocab)
        model.kv_cache = None
        model.v4 = SimpleNamespace(
            embed=SimpleNamespace(
                weight=torch.empty((vocab, dim), dtype=torch.bfloat16, device=device)
            )
        )
        model.init_dspark_proposer(
            width=gamma,
            noise_token_id=1,
            aux_feature_dim=16,
            hidden_dim=dim,
            owns_draft_sampling=True,
            skips_lm_head_on_propose=False,
            sample_method="sample_draft",
        )
        model.markov_w1 = torch.randn((vocab, rank), device=device, dtype=torch.float32)
        model.markov_w2 = torch.randn((vocab, rank), device=device, dtype=torch.float32)

        # Warmup forward_propose still emits [B*gamma, dim] bf16 hidden_states.
        warmup_in = PyModelInputs()
        warmup_in.input_ids = torch.zeros(
            batch * gamma, dtype=torch.int32, device=device
        )
        warmup_out = model.forward_propose(warmup_in)
        self.assertEqual(tuple(warmup_out.hidden_states.shape), (batch * gamma, dim))
        self.assertEqual(warmup_out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(warmup_out.draft_tokens)

        # Padded logits [B*gamma, padded_vocab] narrowed to vocab=6.
        logits = torch.randn(
            (batch * gamma, padded_vocab), device=device, dtype=torch.float32
        )
        logits[:, vocab:] = 100.0
        anchors = torch.tensor([1, 3], dtype=torch.int32, device=device)

        greedy_out = model.sample_draft(
            PyModelOutputs(logits=logits),
            DraftSamplingContext(anchors=anchors, point_mass_greedy=True),
        )
        expected_greedy = run_dspark_markov_sampling(
            logits[:, :vocab],
            anchors,
            model.markov_w1,
            model.markov_w2,
            point_mass_greedy=True,
        )
        self.assertTrue(greedy_out.token_ids_are_point_mass)
        self.assertIsNone(greedy_out.draft_probs)
        torch.testing.assert_close(
            greedy_out.draft_tokens, expected_greedy.draft_tokens
        )

        # Stochastic parity with uniform deterministic logits/weights
        det_logits = torch.zeros(
            (batch * gamma, padded_vocab), device=device, dtype=torch.float32
        )
        det_logits[:, 2] = 50.0
        det_logits[:, vocab:] = 100.0
        model.markov_w1.zero_()
        model.markov_w2.zero_()
        stoch_out = model.sample_draft(
            PyModelOutputs(logits=det_logits),
            DraftSamplingContext(
                anchors=anchors,
                temperatures=torch.tensor([0.8, 0.5], device=device),
                do_sample=True,
                point_mass_greedy=False,
            ),
        )
        self.assertFalse(stoch_out.token_ids_are_point_mass)
        self.assertEqual(tuple(stoch_out.draft_tokens.shape), (batch, gamma))
        self.assertEqual(tuple(stoch_out.draft_probs.shape), (batch, gamma, vocab))
        self.assertTrue((stoch_out.draft_tokens == 2).all())

    def test_v4_mtp_capabilities_policy_and_scheduler_delegation(self) -> None:
        mtp_model = object.__new__(DeepSeekV4MtpModel)
        torch.nn.Module.__init__(mtp_model)
        caps = mtp_model.get_speculative_capabilities()
        self.assertEqual(caps.propose_method, "forward")
        self.assertIsNone(caps.commit_method)
        self.assertFalse(caps.owns_draft_sampling)
        self.assertFalse(caps.skips_lm_head_on_propose)
        self.assertTrue(caps.cuda_graph_draft_prefill_uses_request_lanes)
        self.assertEqual(
            mtp_model.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.SHIFT_AFTER_TARGET,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # Keep test_mtp_hidden.py identity invariant intact: DeepSeekV4MtpModel must
        # not override any of the 5 shared capacity/buffer hooks so PpuDeepSeekV4MtpModel
        # resolves them from PpuDeepSeekV4Model while inheriting capabilities/policy.
        for method in (
            "_resolve_shared_token_capacity",
            "_resolve_mtp_hidden_token_capacity",
            "_resolve_prefill_q_token_capacity",
            "_resolve_prefill_q_dim",
            "_bind_runtime_buffers",
        ):
            self.assertNotIn(method, DeepSeekV4MtpModel.__dict__)
            found, base_impl = _lookup_class_attr(DeepSeekV4Model, method)
            if found:
                _, mtp_impl = _lookup_class_attr(DeepSeekV4MtpModel, method)
                self.assertIs(mtp_impl, base_impl)

        self.assertEqual(
            DeepSeekV4Mtp.speculative_draft_input_policy(None),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.SHIFT_AFTER_TARGET,
                has_prepare_draft_prefill_hook=False,
            ),
        )
        self.assertEqual(
            DeepSeekV4DSpark.speculative_draft_input_policy(None),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )

        # DeepSeekV4.configure_runtime_scheduler matches configure_ppu_scheduler.
        sched = SimpleNamespace(
            prefill_chunk_size=256,
            max_context_batch_size=4,
            max_batch_tokens_size=512,
        )
        for model_type, layers, expected_tokens in (
            ("deepseek_v4", 43, 512),
            ("deepseek_v4_mtp", 1, 512),
            ("deepseek_v4_dspark", 3, 128),
        ):
            cfg_cls = SimpleNamespace(
                model_type=model_type,
                hidden_size=4096,
                num_layers=layers,
                max_seq_len=1024,
                moe_prefill_max_tokens_per_rank=128,
            )
            cfg_ref = SimpleNamespace(**vars(cfg_cls))
            with patch("rtp_llm.device.device_type.is_ppu", return_value=True):
                DeepSeekV4.configure_runtime_scheduler(cfg_cls, sched)
                configure_ppu_scheduler(cfg_ref, sched)
            self.assertEqual(cfg_cls.moe_prefill_max_tokens_per_rank, expected_tokens)
            self.assertEqual(
                cfg_cls.moe_prefill_max_tokens_per_rank,
                cfg_ref.moe_prefill_max_tokens_per_rank,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_deepseek_v3_mtp_uses_generic_moe_mtp_with_layer0_fallback(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(5)
        hidden_size, vocab_size = 8, 16

        cfg = ModelConfig()
        cfg.model_type = "deepseek-v3-mtp"
        cfg.num_layers = 1
        cfg.hidden_size = hidden_size
        cfg.inter_size = 16
        cfg.vocab_size = vocab_size
        cfg.max_seq_len = 64
        cfg.layernorm_eps = 1e-6
        cfg.is_mtp = True
        cfg.reverse_e_h_norm = True
        cfg.supports_mtp_indexer_share = False
        cfg.attn_config.is_sparse = False
        cfg.attn_config.use_mla = True
        cfg.attn_config.indexer_topk = 0
        par = ParallelismConfig()

        # DeepSeekV3MtpWeight puts MTP tensors in weights[0], NOT global_weights.
        weights = ModelWeights(1, str(device), torch.bfloat16)
        weights.set_global_weight(
            W.embedding,
            torch.randn((vocab_size, hidden_size), device=device, dtype=torch.bfloat16),
        )
        weights.set_global_weight(
            W.lm_head,
            torch.randn((vocab_size, hidden_size), device=device, dtype=torch.bfloat16),
        )
        lw0 = weights.weights[0]
        lw0[W.multi_tokens_predict_enorm] = torch.ones(
            (hidden_size,), device=device, dtype=torch.bfloat16
        )
        lw0[W.multi_tokens_predict_hnorm] = torch.ones(
            (hidden_size,), device=device, dtype=torch.bfloat16
        )
        lw0[W.multi_tokens_predict_eh_proj] = (
            torch.randn(
                (2 * hidden_size, hidden_size), device=device, dtype=torch.bfloat16
            )
            * 0.05
        )
        lw0[W.multi_tokens_predict_final_ln_gamma] = torch.ones(
            (hidden_size,), device=device, dtype=torch.bfloat16
        )

        # Construct via DeepSeekV3Mtp._create_python_model() while stubbing decoder layers.
        v3_mtp = object.__new__(DeepSeekV3Mtp)
        v3_mtp.model_config = cfg
        v3_mtp.parallelism_config = par
        v3_mtp.weight = weights
        v3_mtp.moe_config = SimpleNamespace()
        v3_mtp.max_generate_batch_size = 2
        v3_mtp.fmha_config = None
        v3_mtp.hw_kernel_config = None

        with patch.object(
            GenericMoeMTPModel, "_initialize_decoder_layers", return_value=None
        ):
            v3_mtp._create_python_model()

        py_model = v3_mtp.py_model
        self.assertIsInstance(py_model, GenericMoeMTPModel)
        py_model.layers = torch.nn.ModuleList([])
        caps = py_model.get_speculative_capabilities()
        self.assertFalse(caps.supports_mtp_indexer_share)
        self.assertEqual(caps.cuda_graph_input_hidden_size, hidden_size)
        self.assertEqual(
            py_model.get_draft_input_policy(),
            DraftInputPolicy(
                shift_prefill_tokens=True,
                shift_prefill_positions=True,
                multimodal_shift_mode=MultimodalShiftMode.NONE,
                has_prepare_draft_prefill_hook=False,
            ),
        )
        self.assertEqual(
            DeepSeekV3Mtp.speculative_draft_input_policy(cfg),
            py_model.get_draft_input_policy(),
        )

        # 1. Cacheless warmup (kv_cache=None, empty input_hiddens) must succeed.
        py_model.kv_cache = None
        warmup_in = PyModelInputs()
        warmup_in.input_ids = torch.tensor([2, 3], dtype=torch.int32, device=device)
        warmup_in.input_hiddens = torch.empty((0,), dtype=torch.bfloat16, device=device)
        dummy_fmha = SimpleNamespace(
            fmha_params=SimpleNamespace(positions_d=torch.tensor([1, 2], device=device))
        )
        with patch.object(
            py_model,
            "_forward_decoder_layers",
            side_effect=lambda h, *_a, **_kw: SimpleNamespace(
                hidden_states=h, residual=torch.zeros_like(h), topk_indices=None
            ),
        ):
            warmup_out = py_model.forward(warmup_in, fmha_impl=dummy_fmha)
        self.assertEqual(tuple(warmup_out.hidden_states.shape), (2, hidden_size))

        # 2. Forward matches torch.cat([enorm(e), hnorm(h)], -1) -> eh_proj -> norm.
        input_ids = torch.tensor([4, 5], dtype=torch.int32, device=device)
        input_hiddens = torch.randn(
            (2, hidden_size), dtype=torch.bfloat16, device=device
        )
        fwd_in = PyModelInputs()
        fwd_in.input_ids = input_ids
        fwd_in.input_hiddens = input_hiddens
        with patch.object(
            py_model,
            "_forward_decoder_layers",
            side_effect=lambda h, *_a, **_kw: SimpleNamespace(
                hidden_states=h, residual=torch.zeros_like(h), topk_indices=None
            ),
        ):
            actual = py_model.forward(fwd_in, fmha_impl=dummy_fmha)

        e = py_model.embed_tokens(input_ids)
        e_norm = py_model.pre_fc_norm_embedding(e)
        h_norm = py_model.pre_fc_norm_hidden(input_hiddens)
        expected_fc = py_model.fc(torch.cat([e_norm, h_norm], -1))
        expected, _ = py_model.norm(expected_fc, torch.zeros_like(expected_fc))
        torch.testing.assert_close(actual.hidden_states, expected)


if __name__ == "__main__":
    unittest.main()
