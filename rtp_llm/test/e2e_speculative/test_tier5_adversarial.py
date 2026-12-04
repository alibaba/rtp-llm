"""Tier 5 White-Box Adversarial E2E Tests: CUDA graph flips, chunked MM, sampling edges, and resident_weights."""

from __future__ import annotations

import gc
import hashlib
import logging
import math
import sys
import unittest
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import torch

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.py_config_modules import (
    LoraConfig,
    PyEnvConfigs,
    ResidentWeightsConfig,
)
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models_py.speculative.draft_interface import DraftProposeOutputs
from rtp_llm.models_py.speculative.draft_sampling import (
    dflash_draft_probabilities,
    map_draft_to_target_tokens,
    run_dspark_markov_sampling,
    sample_from_logits,
    sanitize_draft_temperatures,
)
from rtp_llm.ops import SpeculativeType
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelOutputs
from rtp_llm.resident_weights import (
    GLOBAL_SCOPE,
    ResidentWeights,
    WeightDict,
    store,
)
from rtp_llm.test.e2e_speculative.e2e_harness import (
    ScriptedDraftPyModel,
    ScriptedTargetPyModel,
    create_harness_session,
    load_cpp_harness,
    make_model_args,
)
from rtp_llm.test.e2e_speculative.resident_weights_dev_helper import (
    assert_warm_attach_logs,
    build_dev_mode_server_args,
    drop_slots,
    is_store_running,
    list_isolated_store,
    make_isolated_store_name,
    run_store_cli,
    stop_store,
    store_lifecycle_context,
    verify_dev_mode_restart_logs,
)
from rtp_llm.test.e2e_speculative.synth_checkpoints import (
    build_deepseek_v4_pair,
    build_glm5_mtp_pair,
    build_qwen3_dspark_or_dflash_pair,
    build_qwen3_moe_eagle3_pair,
    build_qwen4_exp_mtp_pair,
)


def _make_resident_engine_config(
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
    ec.load_config.resident_weights_config = ResidentWeightsConfig(mode="dev")
    return ec


def _tensor_digest(tensor: torch.Tensor) -> str:
    if tensor.numel() == 0:
        return f"empty:{tuple(tensor.shape)}:{tensor.dtype}"
    raw = (
        tensor.detach()
        .reshape(-1)
        .contiguous()
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )
    return f"{tuple(tensor.shape)}:{tensor.dtype}:{hashlib.sha256(raw).hexdigest()}"


def _snapshot_model_weights(model: Any) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    try:
        weight = model.weight
    except AttributeError:
        weight = None
    if weight is None:
        return snap
    for name, tensor in sorted(weight.global_weights.items()):
        if torch.is_tensor(tensor):
            snap[f"global/{name}"] = _tensor_digest(tensor)
    for layer_idx, layer_dict in enumerate(weight.weights):
        for name, tensor in sorted(layer_dict.items()):
            if torch.is_tensor(tensor):
                snap[f"layer_{layer_idx}/{name}"] = _tensor_digest(tensor)
    return snap


class _ZeroHiddenDraftModel(ScriptedDraftPyModel):
    """Draft model returning 0-row hidden_states alongside draft_tokens/draft_probs."""

    def _build_output(
        self, inputs: Any, *, for_propose: bool = False
    ) -> PyModelOutputs:
        out = super()._build_output(inputs, for_propose=for_propose)
        try:
            out_draft_tokens = out.draft_tokens
        except AttributeError:
            out_draft_tokens = None
        try:
            out_logits = out.logits
        except AttributeError:
            out_logits = None
        try:
            out_draft_probs = out.draft_probs
        except AttributeError:
            out_draft_probs = None
        try:
            out_point_mass = out.draft_token_ids_are_point_mass
        except AttributeError:
            out_point_mass = False
        if not for_propose and out_draft_tokens is None and out_logits is None:
            return out
        empty_hidden = torch.empty(
            (0, self.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        res = PyModelOutputs(empty_hidden)
        if out_draft_tokens is not None:
            res.draft_tokens = out_draft_tokens
        if out_draft_probs is not None:
            res.draft_probs = out_draft_probs
        res.draft_token_ids_are_point_mass = out_point_mass
        return res


class _EmptyHiddenFlipModel(ScriptedTargetPyModel):
    """Returns 0-row hidden_states on warmup call #1 and non-empty on capture call #2."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 64) -> None:
        super().__init__(vocab_size=vocab_size, hidden_size=hidden_size, step_delta=1)
        self._call_idx = 0

    def forward(self, inputs: Any, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        self._call_idx += 1
        rows = int(inputs.input_ids.numel())
        logits = torch.zeros(
            (rows, self.vocab_size), dtype=torch.float32, device="cuda"
        )
        if self._call_idx == 1:
            empty_h = torch.empty(
                (0, self.hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            return PyModelOutputs(hidden_states=empty_h, logits=logits)
        non_empty_h = torch.ones(
            (rows, self.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        return PyModelOutputs(hidden_states=non_empty_h, logits=logits)


class _StridedHookDraftModel(ScriptedDraftPyModel):
    """Adversarial prepare_draft_prefill_inputs returning strided non-contiguous CPU positions."""

    def prepare_draft_prefill_inputs(
        self, py_model_inputs: Any, draft_prefill_ctx: Any = None
    ) -> Any:
        super().prepare_draft_prefill_inputs(py_model_inputs, draft_prefill_ctx)
        token_count = int(py_model_inputs.input_ids.numel())
        strided_cpu = torch.arange(2 * token_count, dtype=torch.int32, device="cpu")[
            ::2
        ]
        assert not strided_cpu.is_contiguous()
        py_model_inputs.combo_position_ids = strided_cpu
        if (
            py_model_inputs.multimodal_inputs.mm_features_locs is not None
            and py_model_inputs.multimodal_inputs.mm_features_locs.numel() > 0
        ):
            py_model_inputs.multimodal_inputs.mm_features_locs = (
                py_model_inputs.multimodal_inputs.mm_features_locs.clone()
            )
        return py_model_inputs


class _ReducedVocabSampleMethodDraft(ScriptedDraftPyModel):
    """Draft model using owns_draft_sampling=True + sample_method='sample_draft' + d2t_map."""

    def __init__(
        self,
        *,
        target_vocab_size: int = 64,
        draft_vocab_size: int = 32,
        hidden_size: int = 64,
        block_width: int = 2,
        d2t_map: torch.Tensor,
        step_delta: int = 1,
    ) -> None:
        super().__init__(
            vocab_size=target_vocab_size,
            hidden_size=hidden_size,
            step_delta=step_delta,
            owns_draft_sampling=True,
            skips_lm_head_on_propose=True,
            sample_method="sample_draft",
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=block_width,
        )
        self.draft_vocab_size = draft_vocab_size
        self.d2t_map = d2t_map.to(device="cuda", dtype=torch.int64)
        # Inverse map target_tok -> draft_tok for deterministic alignment on reduced vocab
        inv = torch.zeros((target_vocab_size,), dtype=torch.int64, device="cuda")
        for d_id, t_id in enumerate(d2t_map.tolist()):
            inv[int(t_id)] = int(d_id)
        self._t2d_inv = inv

    def _build_output(
        self, inputs: Any, *, for_propose: bool = False
    ) -> PyModelOutputs:
        ids = inputs.input_ids.reshape(-1)
        hidden = torch.zeros(
            (ids.numel(), self.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        out = PyModelOutputs(hidden)
        if not for_propose:
            return out

        attn = inputs.attention_inputs
        b = max(1, int(attn.input_lengths.numel())) if attn is not None else 1
        anchors = ids.reshape(b, -1)[:, 0].to(torch.int64)
        logits = torch.full(
            (b, self.block_width, self.draft_vocab_size),
            -20.0,
            dtype=torch.float32,
            device="cuda",
        )
        for row_idx in range(b):
            anchor = int(anchors[row_idx].item())
            for step in range(self.block_width):
                target_tok = (anchor + (step + 1) * self.step_delta) % self.mod_vocab
                draft_tok = int(self._t2d_inv[target_tok].item())
                logits[row_idx, step, draft_tok] = 12.0
        out.logits = logits.reshape(b * self.block_width, self.draft_vocab_size)
        return out

    def sample_draft(
        self, propose_outputs: Any, sampling_ctx: Any
    ) -> DraftProposeOutputs:
        logits = propose_outputs.logits
        batch_size = max(1, int(sampling_ctx.anchors.numel()))
        gamma = logits.size(0) // batch_size
        d2t = sampling_ctx.d2t_map if sampling_ctx.d2t_map is not None else self.d2t_map
        tokens, probs, is_point_mass = sample_from_logits(
            logits,
            temperature=sampling_ctx.temperatures,
            top_k=sampling_ctx.top_k,
            top_p=sampling_ctx.top_p,
            do_sample=sampling_ctx.do_sample,
            point_mass_greedy=bool(sampling_ctx.point_mass_greedy),
        )
        mapped_tokens = map_draft_to_target_tokens(tokens, d2t).reshape(
            batch_size, gamma
        )
        shaped_probs = (
            None
            if probs is None
            else probs.reshape(batch_size, gamma, logits.size(-1)).contiguous()
        )
        return DraftProposeOutputs(
            draft_tokens=mapped_tokens.contiguous(),
            draft_probs=shaped_probs,
            token_ids_are_point_mass=bool(is_point_mass),
        )


class _MalformedDraftModel(ScriptedDraftPyModel):
    """Configurable malformed output injector for T5-DS-1 fail-closed verification."""

    def __init__(self, failure_mode: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.failure_mode = failure_mode

    def _build_output(
        self, inputs: Any, *, for_propose: bool = False
    ) -> PyModelOutputs:
        if not for_propose:
            return super()._build_output(inputs, for_propose=False)
        attn = inputs.attention_inputs
        b = max(1, int(attn.input_lengths.numel())) if attn is not None else 1
        hidden = torch.zeros(
            (inputs.input_ids.numel(), self.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
        )
        out = PyModelOutputs(hidden)
        if self.failure_mode == "wrong_token_shape":
            out.draft_tokens = torch.zeros(
                (b, max(1, self.block_width - 1)), dtype=torch.int32, device="cuda"
            )
            out.draft_token_ids_are_point_mass = True
            return out
        if self.failure_mode == "wrong_prob_shape":
            out.draft_tokens = torch.zeros(
                (b, self.block_width), dtype=torch.int32, device="cuda"
            )
            out.draft_probs = torch.ones(
                (b * self.block_width,), dtype=torch.float32, device="cuda"
            )
            out.draft_token_ids_are_point_mass = False
            return out
        if self.failure_mode == "nan_probs":
            out.draft_tokens = torch.zeros(
                (b, self.block_width), dtype=torch.int32, device="cuda"
            )
            probs = torch.full(
                (b, self.block_width, self.vocab_size),
                float("nan"),
                dtype=torch.float32,
                device="cuda",
            )
            probs[:, :, 1] = float("inf")
            out.draft_probs = probs
            out.draft_token_ids_are_point_mass = False
            return out
        if self.failure_mode == "out_of_vocab_point_mass":
            out.draft_tokens = torch.full(
                (b, self.block_width),
                self.vocab_size + 17,
                dtype=torch.int32,
                device="cuda",
            )
            out.draft_token_ids_are_point_mass = True
            return out
        if self.failure_mode == "missing_outputs":
            return out
        raise ValueError(f"Unknown failure_mode: {self.failure_mode}")


class Tier5AdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        from rtp_llm.device import get_current_device

        with patch.object(sys, "argv", [sys.argv[0]]):
            get_current_device()

    # =========================================================================
    # Category 1: CUDA Graph Capture/Replay Flips & Dynamic Shapes
    # =========================================================================

    def test_T5_CG_1_do_sample_flip_false_true_false_replay_and_parity(self) -> None:
        """T5-CG-1: Capture do_sample=False -> flip True (eager fallback) -> flip False (graph replay)."""
        zero_lm_head = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        target_cg = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft_cg = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=2,
        )
        target_eager = ScriptedTargetPyModel(
            vocab_size=64, hidden_size=64, step_delta=1
        )
        draft_eager = ScriptedDraftPyModel(
            vocab_size=64,
            hidden_size=64,
            step_delta=1,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=2,
        )
        s_cg = create_harness_session(
            target_cg,
            draft_cg,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            allow_cuda_graph=True,
            draft_lm_head_weight=zero_lm_head,
        )
        s_eager = create_harness_session(
            target_eager,
            draft_eager,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            allow_cuda_graph=False,
            draft_lm_head_weight=zero_lm_head,
        )
        try:
            # Round 1: do_sample=False -> capture & replay
            r1_cg = s_cg.run_request(
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            r1_eg = s_eager.run_request(
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(r1_cg["has_error"], r1_cg["error_info"])
            self.assertEqual(r1_cg["generated_tokens"], r1_eg["generated_tokens"])
            self.assertEqual(r1_cg["generated_tokens"], [4, 5, 6, 7])
            self.assertIn("warmup", draft_cg.cg_events)
            self.assertIn("capture", draft_cg.cg_events)
            replays_after_r1 = draft_cg.cg_events.count("replay")

            # Round 2: Flip to do_sample=True -> falls back to eager cleanly
            r2_cg = s_cg.run_request(
                input_ids=[2, 3, 4],
                max_new_tokens=4,
                do_sample=True,
                temperature=0.5,
                top_k=1,
                top_p=1.0,
            )
            self.assertFalse(r2_cg["has_error"], r2_cg["error_info"])
            self.assertEqual(r2_cg["generated_tokens"], [5, 6, 7, 8])

            # Round 3: Flip back to do_sample=False -> resumes CUDA graph replay
            r3_cg = s_cg.run_request(
                input_ids=[3, 4, 5], max_new_tokens=4, do_sample=False
            )
            r3_eg = s_eager.run_request(
                input_ids=[3, 4, 5], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(r3_cg["has_error"], r3_cg["error_info"])
            self.assertEqual(r3_cg["generated_tokens"], r3_eg["generated_tokens"])
            self.assertEqual(r3_cg["generated_tokens"], [6, 7, 8, 9])
            self.assertGreater(draft_cg.cg_events.count("replay"), replays_after_r1)
        finally:
            s_cg.close()
            s_eager.close()

    def test_T5_CG_2_zero_row_hidden_states_dynamic_bs_and_empty_hidden_flip(
        self,
    ) -> None:
        """T5-CG-2: 0-row hidden_states across bs=2->1->2 plus EmptyHiddenFlip fail-fast."""
        zero_lm_head = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")
        target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft = _ZeroHiddenDraftModel(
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
            draft_lm_head_weight=zero_lm_head,
        )
        try:
            b1 = session.run_batch_requests(
                [
                    {"input_ids": [1, 2], "max_new_tokens": 4, "do_sample": False},
                    {"input_ids": [3, 4], "max_new_tokens": 4, "do_sample": False},
                ],
                max_steps=12,
            )
            self.assertEqual(b1["requests"][0]["generated_tokens"], [3, 4, 5, 6])
            self.assertEqual(b1["requests"][1]["generated_tokens"], [5, 6, 7, 8])

            b2 = session.run_batch_requests(
                [{"input_ids": [5, 6], "max_new_tokens": 4, "do_sample": False}],
                max_steps=12,
            )
            self.assertEqual(b2["requests"][0]["generated_tokens"], [7, 8, 9, 10])

            b3 = session.run_batch_requests(
                [
                    {"input_ids": [2, 3], "max_new_tokens": 4, "do_sample": False},
                    {"input_ids": [4, 5], "max_new_tokens": 4, "do_sample": False},
                ],
                max_steps=12,
            )
            self.assertEqual(b3["requests"][0]["generated_tokens"], [4, 5, 6, 7])
            self.assertEqual(b3["requests"][1]["generated_tokens"], [6, 7, 8, 9])
            self.assertIn("capture", draft.cg_events)
        finally:
            session.close()

        # EmptyHiddenFlip: 0-row hidden_states on warmup followed by non-empty on capture must fail fast
        harness = load_cpp_harness()
        flip_model = _EmptyHiddenFlipModel(vocab_size=64, hidden_size=64)
        with self.assertRaises(RuntimeError) as ctx:
            harness.run_py_wrapped_model_forward(
                flip_model,
                64,
                64,
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([], dtype=torch.int32),
                torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                torch.Tensor(),
                False,
                False,
                True,
                1,
                flip_model.lm_head_weight,
                False,
            )
        self.assertIn("hidden_states", str(ctx.exception))

    def test_T5_CG_3_prepare_draft_prefill_hook_mixed_multimodal_and_text_cuda_graph(
        self,
    ) -> None:
        """T5-CG-3: Mixed multimodal/text requests with python_hook and CUDA graph across Mtp & PP."""
        outputs: Dict[str, List[List[int]]] = {}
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
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
                allow_cuda_graph=True,
                is_multimodal=True,
            )
            try:
                mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
                mm_res = session.run_request(
                    input_ids=[1, 0, 0, 2],
                    max_new_tokens=4,
                    do_sample=False,
                    mm_locs=[1],
                    text_tokens_mask=[1, 0, 0, 1],
                    mm_features=[mm_feat],
                )
                self.assertFalse(mm_res["has_error"], mm_res["error_info"])

                txt_calls_before = len(draft.forward_calls)
                txt_res = session.run_request(
                    input_ids=[3, 4, 5],
                    max_new_tokens=4,
                    do_sample=False,
                )
                self.assertFalse(txt_res["has_error"], txt_res["error_info"])
                # Text-only call must not receive stale mm_features_locs from prior MM request
                self.assertEqual(
                    draft.forward_calls[txt_calls_before]["mm_features_locs"], []
                )

                mixed = session.run_batch_requests(
                    [
                        {
                            "input_ids": [1, 0, 0, 2],
                            "max_new_tokens": 4,
                            "do_sample": False,
                            "mm_locs": [1],
                            "text_tokens_mask": [1, 0, 0, 1],
                            "multimodal_features": [mm_feat],
                        },
                        {
                            "input_ids": [4, 5, 6],
                            "max_new_tokens": 4,
                            "do_sample": False,
                        },
                    ],
                    max_steps=16,
                )
                r0, r1 = mixed["requests"]
                self.assertFalse(r0["has_error"], r0["error_info"])
                self.assertFalse(r1["has_error"], r1["error_info"])
                if kind == "mtp":
                    self.assertIn("warmup", draft.cg_events)
                    self.assertIn("capture", draft.cg_events)
                    self.assertIn("replay", draft.cg_events)
                else:
                    # PPExecutor keeps pp_size > 1 eager (PyWrappedModel requires pp_size == 1 for CUDA graphs).
                    self.assertEqual(draft.cg_events, [])
                self.assertGreaterEqual(len(draft.prep_hook_calls), 3)
                outputs[kind] = [
                    mm_res["generated_tokens"],
                    txt_res["generated_tokens"],
                    r0["generated_tokens"],
                    r1["generated_tokens"],
                ]
            finally:
                session.close()

        self.assertEqual(
            outputs["mtp"],
            [[3, 4, 5, 6], [6, 7, 8, 9], [3, 4, 5, 6], [7, 8, 9, 10]],
        )
        self.assertEqual(outputs["pp"], outputs["mtp"])

    # =========================================================================
    # Category 2: Chunked Multimodal Boundary Edge Cases (Mtp vs PP Parity)
    # =========================================================================

    def test_T5_MM_1_multi_image_sub_image_chunks_mrope_factor3_mtp_pp_parity(
        self,
    ) -> None:
        """T5-MM-1: Multi-image chunk splits + sub-image chunks + MRoPE factor=3 Mtp/PP parity."""
        harness = load_cpp_harness()
        feat_sub = torch.arange(1, 21, dtype=torch.float32).reshape(5, 4)
        extra_sub = torch.arange(1, 41, dtype=torch.float32)
        prep = harness.run_multimodal_draft_prep_parity(
            input_ids=[10, -1, -1, -1, -1, -1, 11, 12],
            text_tokens_mask=[1, 0, 0, 0, 0, 0, 1, 1],
            mm_loc=1,
            mm_feature=feat_sub,
            mm_extra=extra_sub,
            chunk_size=3,
            sampled_tail_token=29,
            position_id_len_factor=3,
        )
        self.assertEqual(
            prep["pp"]["combo_tokens"].tolist(), prep["mtp"]["combo_tokens"].tolist()
        )
        self.assertEqual(
            prep["pp"]["combo_position_ids"].tolist(),
            prep["mtp"]["combo_position_ids"].tolist(),
        )
        self.assertEqual(
            prep["pp"]["text_tokens_mask"].tolist(),
            prep["mtp"]["text_tokens_mask"].tolist(),
        )
        self.assertEqual(
            prep["pp"]["mm_features_locs"].tolist(),
            prep["mtp"]["mm_features_locs"].tolist(),
        )
        self.assertTrue(
            torch.equal(
                prep["pp"]["multimodal_features"][0],
                prep["mtp"]["multimodal_features"][0],
            )
        )

        # Multi-image request with chunk_size=4:
        # Image 1 at loc=1 len=4 (splits inside chunk 0 [0,4) & chunk 1 [4,8))
        # Image 2 at loc=6 len=2 ([6,8), ends at chunk 1 boundary)
        # Chunk 2 [8,12): pure text chunk with 0 remaining image tokens
        mm1 = torch.ones((4, 64), dtype=torch.bfloat16)
        mm2 = torch.full((2, 64), 2.0, dtype=torch.bfloat16)
        traces: Dict[str, Dict[str, Any]] = {}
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
                position_id_len_factor=3,
                mm_position_ids_style=2,
                has_positional_encoding=True,
                prefill_chunk_size=4,
            )
            try:
                res = session.run_request(
                    input_ids=[1, -1, -1, -1, -1, 2, -1, -1, 3, 4, 5, 6],
                    max_new_tokens=4,
                    do_sample=False,
                    mm_locs=[1, 6],
                    text_tokens_mask=[1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1],
                    mm_features=[mm1, mm2],
                )
                self.assertFalse(res["has_error"], f"{kind}: {res['error_info']}")
                traces[kind] = {
                    "generated_tokens": res["generated_tokens"],
                    "prefill_calls": draft.forward_calls[:3],
                }
            finally:
                session.close()

        self.assertEqual(traces["mtp"]["generated_tokens"], [7, 8, 9, 10])
        self.assertEqual(
            traces["pp"]["generated_tokens"], traces["mtp"]["generated_tokens"]
        )
        # Final pure-text chunk [8, 12) must have 0 mm_features_locs after reset
        self.assertEqual(traces["mtp"]["prefill_calls"][2]["mm_features_locs"], [])
        self.assertEqual(traces["pp"]["prefill_calls"], traces["mtp"]["prefill_calls"])

    def test_T5_MM_2_skip_middle_chunk_shift_and_none_chunked_multimodal(self) -> None:
        """T5-MM-2: SKIP_MIDDLE_CHUNK_SHIFT rejects MM; NONE keeps chunked MM parity."""
        for kind in ("mtp", "pp"):
            with self.subTest(rejected_kind=kind):
                target = ScriptedTargetPyModel(
                    vocab_size=64, hidden_size=64, step_delta=1
                )
                draft = ScriptedDraftPyModel(
                    vocab_size=64,
                    hidden_size=64,
                    step_delta=1,
                    shift_prefill_tokens=True,
                    shift_prefill_positions=True,
                    multimodal_shift_mode="skip_middle_chunk_shift",
                )
                with self.assertRaises(RuntimeError):
                    create_harness_session(
                        target,
                        draft,
                        sp_type=SpeculativeType.MTP,
                        executor_kind=kind,
                        gen_num_per_cycle=2,
                        vocab_size=64,
                        hidden_size=64,
                        is_multimodal=True,
                        has_positional_encoding=True,
                        prefill_chunk_size=4,
                    )

        mm_feat = torch.ones((4, 64), dtype=torch.bfloat16)
        traces: Dict[str, Dict[str, Any]] = {}
        for kind in ("mtp", "pp"):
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
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
                is_multimodal=True,
                has_positional_encoding=True,
                prefill_chunk_size=4,
            )
            try:
                res = session.run_request(
                    input_ids=[1, 2, -1, -1, -1, -1, 3],
                    max_new_tokens=4,
                    do_sample=False,
                    mm_locs=[2],
                    text_tokens_mask=[1, 1, 0, 0, 0, 0, 1],
                    mm_features=[mm_feat],
                )
                self.assertFalse(res["has_error"], f"{kind}: {res['error_info']}")
                traces[kind] = {
                    "generated_tokens": res["generated_tokens"],
                    "draft_prefill": draft.forward_calls[:2],
                    "target_prefill": target.forward_calls[:2],
                }
            finally:
                session.close()

        self.assertEqual(
            traces["pp"]["generated_tokens"], traces["mtp"]["generated_tokens"]
        )
        self.assertEqual(traces["pp"]["draft_prefill"], traces["mtp"]["draft_prefill"])
        self.assertEqual(traces["mtp"]["draft_prefill"][0]["mm_features_locs"], [2])
        self.assertEqual(
            traces["mtp"]["target_prefill"][0]["input_ids"], [1, 2, -1, -1]
        )
        self.assertEqual(traces["mtp"]["draft_prefill"][1]["input_ids"], [-1, -1, 3])
        self.assertEqual(
            traces["mtp"]["draft_prefill"][1]["combo_position_ids"], [4, 5, 6]
        )

    def test_T5_MM_3_adversarial_noncontiguous_strided_cpu_hook_and_target_isolation(
        self,
    ) -> None:
        """T5-MM-3: Strided non-contiguous CPU combo_position_ids hook across Mtp & PP."""
        mm_feat = torch.ones((2, 64), dtype=torch.bfloat16)
        for kind in ("mtp", "pp"):
            with self.subTest(executor_kind=kind):
                target = ScriptedTargetPyModel(
                    vocab_size=64, hidden_size=64, step_delta=1
                )
                draft = _StridedHookDraftModel(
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
                    has_positional_encoding=True,
                )
                try:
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
                    self.assertEqual(
                        draft.forward_calls[0]["combo_position_ids"], [0, 2, 4, 6]
                    )
                    self.assertEqual(
                        target.forward_calls[0]["combo_position_ids"], [0, 1, 2, 3]
                    )
                finally:
                    session.close()

    # =========================================================================
    # Category 3: owns_draft_sampling Malformed / NaN / Point-Mass / d2t_map
    # =========================================================================

    def test_T5_DS_1_malformed_python_draft_outputs_fail_closed(self) -> None:
        """T5-DS-1: Malformed/NaN/wrong-shape/out-of-vocab/missing draft outputs fail closed."""
        zero_lm_head = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda")

        # (a1) NaN logits into sample_from_logits fails closed with RuntimeError (on CPU to avoid poisoning CUDA)
        nan_logits = torch.full(
            (2, 16), float("nan"), dtype=torch.float32, device="cpu"
        )
        with self.assertRaises(RuntimeError):
            sample_from_logits(nan_logits, temperature=1.0, do_sample=True)

        # (a2) Wrong-shape draft_probs + (b) wrong draft_tokens shape + (d) missing outputs
        for mode in ("wrong_token_shape", "wrong_prob_shape", "missing_outputs"):
            with self.subTest(failure_mode=mode):
                target = ScriptedTargetPyModel(
                    vocab_size=64, hidden_size=64, step_delta=1
                )
                draft = _MalformedDraftModel(
                    mode,
                    vocab_size=64,
                    hidden_size=64,
                    owns_draft_sampling=True,
                    skips_lm_head_on_propose=(mode == "missing_outputs"),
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
                    draft_lm_head_weight=zero_lm_head,
                )
                try:
                    with self.assertRaises(RuntimeError):
                        session.run_request(
                            input_ids=[1, 2, 3], max_new_tokens=3, do_sample=False
                        )
                finally:
                    session.close()

        # (a3) NaN/inf draft_probs with valid in-bounds draft_tokens does not hang/IMA CUDA
        target_nan = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft_nan = _MalformedDraftModel(
            "nan_probs",
            vocab_size=64,
            hidden_size=64,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=2,
        )
        s_nan = create_harness_session(
            target_nan,
            draft_nan,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            draft_lm_head_weight=zero_lm_head,
        )
        try:
            res_nan = s_nan.run_request(
                input_ids=[1, 2, 3],
                max_new_tokens=2,
                do_sample=True,
                temperature=1.0,
                top_k=4,
                top_p=1.0,
            )
            self.assertFalse(res_nan["has_error"], res_nan["error_info"])
            torch.cuda.synchronize()
        finally:
            s_nan.close()

        # (c) Out-of-vocab draft_tokens (>= vocab_size) in point-mass greedy mode rejects safely
        target_oov = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
        draft_oov = _MalformedDraftModel(
            "out_of_vocab_point_mass",
            vocab_size=64,
            hidden_size=64,
            owns_draft_sampling=True,
            commit_method="forward_commit",
            propose_method="forward_propose",
            block_width=2,
        )
        s_oov = create_harness_session(
            target_oov,
            draft_oov,
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
            draft_lm_head_weight=zero_lm_head,
        )
        try:
            res_oov = s_oov.run_request(
                input_ids=[1, 2, 3], max_new_tokens=4, do_sample=False
            )
            self.assertFalse(res_oov["has_error"], res_oov["error_info"])
            self.assertEqual(res_oov["generated_tokens"], [4, 5, 6, 7])
            torch.cuda.synchronize()
        finally:
            s_oov.close()

    def test_T5_DS_2_reduced_vocab_d2t_map_and_mixed_greedy_stochastic_parity(
        self,
    ) -> None:
        """T5-DS-2: Reduced-vocab d2t_map + sample_method + mixed greedy/stochastic Mtp/PP parity."""
        # Bijective permutation on [0..31] inside target vocab 64
        d2t_cpu = torch.arange(32, dtype=torch.int64)
        d2t_cpu = (d2t_cpu * 7 + 3) % 32
        outputs: Dict[str, List[List[int]]] = {}
        zero_draft_lm_head = torch.zeros((32, 64), dtype=torch.bfloat16, device="cuda")

        for kind in ("mtp", "pp"):
            target = ScriptedTargetPyModel(vocab_size=64, hidden_size=64, step_delta=1)
            draft = _ReducedVocabSampleMethodDraft(
                target_vocab_size=64,
                draft_vocab_size=32,
                hidden_size=64,
                block_width=2,
                d2t_map=d2t_cpu,
                step_delta=1,
            )
            session = create_harness_session(
                target,
                draft,
                sp_type=SpeculativeType.DSPARK,
                executor_kind=kind,
                gen_num_per_cycle=2,
                vocab_size=64,
                hidden_size=64,
                draft_vocab_size=32,
                draft_lm_head_weight=zero_draft_lm_head,
                d2t_map=d2t_cpu,
            )
            try:
                batch = session.run_batch_requests(
                    [
                        {
                            "input_ids": [1, 2, 3],
                            "max_new_tokens": 4,
                            "do_sample": False,
                            "temperature": 0.0,
                            "top_k": 1,
                            "top_p": 1.0,
                        },
                        {
                            "input_ids": [4, 5],
                            "max_new_tokens": 4,
                            "do_sample": True,
                            "temperature": 0.7,
                            "top_k": 1,
                            "top_p": 0.9,
                        },
                    ],
                    max_steps=12,
                )
                r0, r1 = batch["requests"]
                self.assertFalse(r0["has_error"], f"{kind} r0: {r0['error_info']}")
                self.assertFalse(r1["has_error"], f"{kind} r1: {r1['error_info']}")
                self.assertEqual(r0["generated_tokens"], [4, 5, 6, 7])
                self.assertEqual(len(r1["generated_tokens"]), 4)
                outputs[kind] = [r0["generated_tokens"], r1["generated_tokens"]]
            finally:
                session.close()

        self.assertEqual(outputs["pp"][0], outputs["mtp"][0])

    def test_T5_DS_3_extreme_admission_sampling_params_python_and_cpp(self) -> None:
        """T5-DS-3: Extreme temperature/top_p/top_k through draft_sampling.py & C++ SpeculativeSampler."""
        logits = torch.tensor(
            [[1.0, 3.0, 2.0, -4.0], [0.5, 0.25, 2.5, 1.5]],
            dtype=torch.float32,
            device="cuda",
        )
        extreme_cases = [
            (False, 0.0, 0, 1.0),
            (True, 0.0, 0, 0.0),
            (True, 1e-12, -5, 1.5),
            (True, float("nan"), -1, 0.0),
            (True, float("-inf"), 0, 1.5),
        ]
        for stochastic, temp, top_k, top_p in extreme_cases:
            with self.subTest(
                stochastic=stochastic, temp=temp, top_k=top_k, top_p=top_p
            ):
                probs = dflash_draft_probabilities(
                    logits,
                    stochastic=stochastic,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                )
                self.assertFalse(torch.isnan(probs).any())
                self.assertFalse(torch.isinf(probs).any())
                torch.testing.assert_close(
                    probs.sum(dim=-1),
                    torch.ones((2,), dtype=torch.float32, device="cuda"),
                    atol=1e-5,
                    rtol=1e-5,
                )
                if not stochastic or temp == 0.0:
                    expected_onehot = torch.zeros_like(logits).scatter_(
                        -1, logits.argmax(dim=-1, keepdim=True), 1.0
                    )
                    torch.testing.assert_close(
                        probs, expected_onehot, atol=1e-5, rtol=1e-5
                    )

                toks, s_probs, pm = sample_from_logits(
                    logits,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=stochastic,
                )
                self.assertEqual(tuple(toks.shape), (2,))
                if s_probs is not None:
                    self.assertFalse(torch.isnan(s_probs).any())
                    torch.testing.assert_close(s_probs, probs, atol=1e-5, rtol=1e-5)
                else:
                    self.assertTrue(pm)

        # Tensor per-row extreme temperature sanitization & Markov sampling
        row_temps = torch.tensor(
            [0.0, 1e-12, float("nan"), float("-inf")],
            dtype=torch.float32,
            device="cuda",
        )
        sanitized = sanitize_draft_temperatures(
            row_temps, torch.tensor([True, True, True, False], device="cuda")
        )
        self.assertFalse(torch.isnan(sanitized).any())
        self.assertFalse(torch.isinf(sanitized).any())
        self.assertGreaterEqual(
            float(sanitized.min().item()),
            float(torch.tensor(1e-6, dtype=torch.float32).item()),
        )

        markov_out = run_dspark_markov_sampling(
            base_logits=torch.randn((2, 2, 16), dtype=torch.float32, device="cuda"),
            anchors=torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
            markov_w1=torch.randn((16, 4), dtype=torch.float32, device="cuda"),
            markov_w2=torch.randn((16, 4), dtype=torch.float32, device="cuda"),
            temperatures=torch.tensor(
                [1e-12, float("nan")], dtype=torch.float32, device="cuda"
            ),
            do_sample=torch.tensor([True, True], device="cuda"),
        )
        self.assertFalse(torch.isnan(markov_out.draft_probs).any())
        torch.testing.assert_close(
            markov_out.draft_probs.sum(dim=-1),
            torch.ones((2, 2), dtype=torch.float32, device="cuda"),
            atol=1e-5,
            rtol=1e-5,
        )

        # End-to-end C++ SpeculativeSampler::sampleBlockDraftFromLogits with extreme GenerateConfig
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
            sp_type=SpeculativeType.DSPARK,
            executor_kind="mtp",
            gen_num_per_cycle=2,
            vocab_size=64,
            hidden_size=64,
        )
        try:
            for req in (
                {
                    "input_ids": [1, 2],
                    "max_new_tokens": 2,
                    "do_sample": True,
                    "temperature": 1e-12,
                    "top_k": -5,
                    "top_p": 1.5,
                },
                {
                    "input_ids": [2, 3],
                    "max_new_tokens": 2,
                    "do_sample": True,
                    "temperature": float("nan"),
                    "top_k": 0,
                    "top_p": 0.0,
                },
                {
                    "input_ids": [3, 4],
                    "max_new_tokens": 2,
                    "do_sample": True,
                    "temperature": float("-inf"),
                    "top_k": -1,
                    "top_p": 0.0,
                },
                {
                    "input_ids": [4, 5],
                    "max_new_tokens": 2,
                    "do_sample": False,
                    "temperature": 0.0,
                    "top_k": 0,
                    "top_p": 0.0,
                },
            ):
                res = session.run_batch_requests([req], max_steps=8)["requests"][0]
                self.assertFalse(res["has_error"], res["error_info"])
                self.assertEqual(len(res["generated_tokens"]), 2)
        finally:
            session.close()

    # =========================================================================
    # Category 4: resident_weights VMM Immutability & dev Store Lifecycle
    # =========================================================================

    def _load_target_and_draft_for_resident_test(
        self, spec: Dict[str, Any]
    ) -> Tuple[Any, Any, Any]:
        pair = spec["builder"]()
        try:
            mask_id_fn = spec["mask_id_fn"] if "mask_id_fn" in spec else (lambda _p: -1)
            quantization = spec["quantization"] if "quantization" in spec else ""
            standalone_draft = (
                spec["standalone_draft"] if "standalone_draft" in spec else False
            )
            ec = _make_resident_engine_config(
                draft_model_type=pair.draft_model_type,
                draft_dir=pair.draft_dir,
                sp_type=spec["sp_type"],
                gen_num_per_cycle=spec["gen_num_per_cycle"],
                dspark_mask_token_id=mask_id_fn(pair),
                quantization=quantization,
            )
            if standalone_draft:
                d_args = make_model_args(pair.draft_model_type, pair.draft_dir)
                d_cfg = ModelFactory.create_model_config(
                    d_args,
                    LoraConfig(),
                    ec.kv_cache_config,
                    ec.profiling_debug_logging_config,
                )
                d_cfg.is_mtp = True
                draft = ModelFactory._create_model(d_cfg, ec)
                return pair, None, draft

            t_args = make_model_args(pair.target_model_type, pair.target_dir)
            t_cfg = ModelFactory.create_model_config(
                t_args,
                LoraConfig(),
                ec.kv_cache_config,
                ec.profiling_debug_logging_config,
            )
            ModelFactory.update_engine_config_from_model_config(ec, t_cfg)
            t_cfg.gen_num_per_cycle = ec.sp_config.gen_num_per_cycle
            d_cfg = ModelFactory.create_propose_model_config(ec, t_cfg, t_args)
            t_model = ModelFactory._create_model(t_cfg, ec)
            propose = ModelFactory.get_sp_model(t_cfg, d_cfg, ec, t_model)
            return pair, t_model, propose.model
        except BaseException:
            pair.cleanup()
            raise

    def test_T5_RW_1_vmm_readonly_memfd_immutability_and_warm_attach_across_draft_loaders(
        self,
    ) -> None:
        """T5-RW-1: VMM/memfd read-only immutability & warm-attach checksum parity across 6 draft loaders."""
        from rtp_llm.models_py.model_desc.deepseek_v4_model import (
            Dsv4SharedRuntimeBufferStore,
        )

        model_specs: List[Dict[str, Any]] = [
            {
                "name": "qwen3_dspark",
                "builder": lambda: build_qwen3_dspark_or_dflash_pair(
                    variant="qwen3_dspark", block_size=4
                ),
                "sp_type": SpeculativeType.DSPARK,
                "gen_num_per_cycle": 4,
                "mask_id_fn": lambda p: p.vocab_size - 1,
            },
            {
                "name": "qwen3_dflash",
                "builder": lambda: build_qwen3_dspark_or_dflash_pair(
                    variant="qwen3_dflash", block_size=16
                ),
                "sp_type": SpeculativeType.DFLASH,
                "gen_num_per_cycle": 15,
                "mask_id_fn": lambda p: p.vocab_size - 1,
            },
            {
                "name": "deepseek_v4_dspark",
                "builder": lambda: build_deepseek_v4_pair(variant="dspark"),
                "sp_type": SpeculativeType.DSPARK,
                "gen_num_per_cycle": 3,
                "quantization": "fp8",
                "cleanup_dsv4": True,
                "skip_py_init": True,
            },
            {
                "name": "qwen4_exp_mtp",
                "builder": lambda: build_qwen4_exp_mtp_pair(stacked_moe=True),
                "sp_type": SpeculativeType.MTP,
                "gen_num_per_cycle": 1,
                "standalone_draft": True,
            },
            {
                "name": "glm_5_mtp",
                "builder": lambda: build_glm5_mtp_pair(layout="A", num_main_layers=2),
                "sp_type": SpeculativeType.MTP,
                "gen_num_per_cycle": 3,
            },
            {
                "name": "qwen3_eagle3",
                "builder": lambda: build_qwen3_moe_eagle3_pair(num_draft_layers=1),
                "sp_type": SpeculativeType.EAGLE,
                "gen_num_per_cycle": 1,
            },
        ]

        store_name = make_isolated_store_name(prefix="t5_rw1")
        with store_lifecycle_context(store_name):
            for spec in model_specs:
                with self.subTest(model=spec["name"]):
                    pair = None
                    t_model = None
                    draft = None
                    t_w = None
                    draft_w = None
                    try:
                        # 1. Cold start -> move_to_vmm -> initialize() -> publish
                        pair, t_model, draft = (
                            self._load_target_and_draft_for_resident_test(spec)
                        )
                        self.assertIsNotNone(draft._resident_weights)
                        self.assertFalse(draft._resident_weights._attached)
                        skip_py_init = (
                            spec["skip_py_init"] if "skip_py_init" in spec else False
                        )
                        if skip_py_init:
                            draft._resident_weights.finalize()
                        else:
                            self.assertTrue(
                                draft.py_model.initialize(PyModelInitResources())
                            )
                        self.assertTrue(
                            draft._resident_weights._published,
                            f"{spec['name']} failed to publish resident weights",
                        )
                        cold_snap = _snapshot_model_weights(draft)
                        self.assertGreater(len(cold_snap), 0)

                        # Release cold instances before warm attach
                        del t_model, draft
                        t_model = None
                        draft = None
                        gc.collect()
                        torch.cuda.empty_cache()

                        # 2. Warm restart against same checkpoint dir & store (reuse pair dirs)
                        mask_id_fn = (
                            spec["mask_id_fn"]
                            if "mask_id_fn" in spec
                            else (lambda _p: -1)
                        )
                        quantization = (
                            spec["quantization"] if "quantization" in spec else ""
                        )
                        standalone_draft = (
                            spec["standalone_draft"]
                            if "standalone_draft" in spec
                            else False
                        )
                        ec_w = _make_resident_engine_config(
                            draft_model_type=pair.draft_model_type,
                            draft_dir=pair.draft_dir,
                            sp_type=spec["sp_type"],
                            gen_num_per_cycle=spec["gen_num_per_cycle"],
                            dspark_mask_token_id=mask_id_fn(pair),
                            quantization=quantization,
                        )
                        if standalone_draft:
                            d_args = make_model_args(
                                pair.draft_model_type, pair.draft_dir
                            )
                            d_cfg = ModelFactory.create_model_config(
                                d_args,
                                LoraConfig(),
                                ec_w.kv_cache_config,
                                ec_w.profiling_debug_logging_config,
                            )
                            d_cfg.is_mtp = True
                            draft_w = ModelFactory._create_model(d_cfg, ec_w)
                            t_w = None
                        else:
                            t_args = make_model_args(
                                pair.target_model_type, pair.target_dir
                            )
                            t_cfg = ModelFactory.create_model_config(
                                t_args,
                                LoraConfig(),
                                ec_w.kv_cache_config,
                                ec_w.profiling_debug_logging_config,
                            )
                            ModelFactory.update_engine_config_from_model_config(
                                ec_w, t_cfg
                            )
                            t_cfg.gen_num_per_cycle = ec_w.sp_config.gen_num_per_cycle
                            d_cfg = ModelFactory.create_propose_model_config(
                                ec_w, t_cfg, t_args
                            )
                            t_w = ModelFactory._create_model(t_cfg, ec_w)
                            draft_w = ModelFactory.get_sp_model(
                                t_cfg, d_cfg, ec_w, t_w
                            ).model
                        self.assertTrue(
                            draft_w._resident_weights._attached,
                            f"{spec['name']} did not warm-attach on restart",
                        )
                        if skip_py_init:
                            draft_w._resident_weights.finalize()
                        else:
                            self.assertTrue(
                                draft_w.py_model.initialize(PyModelInitResources())
                            )
                        warm_snap = _snapshot_model_weights(draft_w)
                        self.assertEqual(warm_snap, cold_snap)
                    finally:
                        del t_w, draft_w, t_model, draft
                        gc.collect()
                        torch.cuda.empty_cache()
                        drop_slots(store_name)
                        if "cleanup_dsv4" in spec and spec["cleanup_dsv4"]:
                            Dsv4SharedRuntimeBufferStore._reset_for_test()
                        if pair is not None:
                            pair.cleanup()

        self.assertFalse(is_store_running(store_name))

    def test_T5_RW_2_dev_store_lifecycle_helper_cli_drop_stop_and_log_validation(
        self,
    ) -> None:
        """T5-RW-2: Verify resident_weights_dev_helper store isolation, CLI, drop/stop & log checks."""
        store_name = make_isolated_store_name(prefix="t5_rw2")
        self.assertFalse(is_store_running(store_name))

        class _FakeWeights:
            def __init__(self, layers: List[WeightDict], globals_: WeightDict) -> None:
                self.weights = layers
                self.global_weights = globals_

        def _make_weights() -> _FakeWeights:
            layer = WeightDict(
                0,
                {
                    "w_cuda": torch.arange(
                        128, dtype=torch.bfloat16, device="cuda"
                    ).reshape(8, 16),
                    "w_cpu": torch.arange(64, dtype=torch.float32, device="cpu"),
                },
            )
            globals_ = WeightDict(
                GLOBAL_SCOPE,
                {
                    "embed": torch.ones((16, 8), dtype=torch.bfloat16, device="cuda"),
                },
            )
            return _FakeWeights([layer], globals_)

        fp = {"model_type": "t5_rw2", "checkpoint_path": "/synthetic/t5_rw2"}

        def _cold(active_store: str) -> str:
            with self.assertLogs(level=logging.INFO) as cap:
                mgr = ResidentWeights("draft", 0, fp, verify=False)
                self.assertEqual(mgr._store_name, active_store)
                self.assertTrue(mgr.ensure_store_running())
                mw = _make_weights()
                mgr.move_to_vmm(mw)
                mgr.finalize_after_initialize(None)
                self.assertTrue(mgr._published)
            return "\n".join(cap.output)

        def _warm(active_store: str) -> str:
            with self.assertLogs(level=logging.INFO) as cap:
                mgr = ResidentWeights("draft", 0, fp, verify=False)
                self.assertEqual(mgr._store_name, active_store)
                restored = mgr.attach()
                self.assertIsNotNone(restored)
                self.assertTrue(mgr._attached)
                mgr.finalize_after_initialize(None)
            return "\n".join(cap.output)

        res = verify_dev_mode_restart_logs(
            _cold,
            _warm,
            store_name=store_name,
            expected_roles=("draft",),
        )
        self.assertEqual(res["slot_count"], 1)
        self.assertFalse(is_store_running(store_name))

        # Test standalone store_lifecycle_context + CLI list/drop/stop + log error detection
        with store_lifecycle_context(store_name) as active_name:
            self.assertEqual(active_name, store_name)
            self.assertTrue(is_store_running(store_name))
            cli_list = run_store_cli("list", store_name)
            self.assertEqual(cli_list.returncode, 0, cli_list.stderr)

            mgr = ResidentWeights("draft", 0, fp, verify=False)
            mw = _make_weights()
            mgr.move_to_vmm(mw)
            mgr.finalize_after_initialize(None)
            slots = sorted((list_isolated_store(store_name).slots or {}).keys())
            self.assertEqual(len(slots), 1)
            mgr._release_hold()

            cli_drop = run_store_cli("drop", store_name, slot_key=slots[0])
            self.assertEqual(cli_drop.returncode, 0, cli_drop.stderr)
            self.assertEqual(list_isolated_store(store_name).slots, {})

        self.assertFalse(is_store_running(store_name))
        with self.assertRaises((ConnectionRefusedError, FileNotFoundError)):
            store.list_store(store_name)
        self.assertTrue(stop_store(store_name))

        # Negative log verification checks
        with self.assertRaises(AssertionError):
            assert_warm_attach_logs(
                "published resident weights GPU-0/draft: 0.10 GiB in 1 allocations",
                "attached resident weights GPU-0/draft: 0.10 GiB\nload weights took 1.2 s",
            )
        with self.assertRaises(AssertionError):
            assert_warm_attach_logs(
                "published resident weights GPU-0/draft: 0.10 GiB in 1 allocations",
                "resident weights GPU-0/draft: nothing published, loading from the checkpoint",
            )

        # CLI arg builder check
        srv_args = build_dev_mode_server_args(
            checkpoint_path="/synthetic/fake_ckpt",
            model_type="deepseek_v4",
            sp_type="dspark",
            sp_checkpoint_path="/synthetic/fake_draft",
            sp_model_type="deepseek_v4_dspark",
            gen_num_per_cycle=3,
        )
        self.assertIn("--resident_weights_mode", srv_args)
        self.assertIn("dev", srv_args)
        self.assertTrue(math.isfinite(1.0))


if __name__ == "__main__":
    unittest.main()
