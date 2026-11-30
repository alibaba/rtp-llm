import datetime
import gc
import importlib
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _install_isolated_graph_capture_stubs() -> None:
    models_py = types.ModuleType("rtp_llm.models_py")
    models_py.__path__ = []
    distributed = types.ModuleType("rtp_llm.models_py.distributed")
    distributed.__path__ = []
    collectives = types.ModuleType("rtp_llm.models_py.distributed.all_reduce")
    collectives.begin_graph_capture = lambda: None
    collectives.end_graph_capture = lambda: None
    collectives.abort_graph_capture = lambda: None
    rocm_rccl = types.ModuleType("rtp_llm.models_py.distributed.rocm_rccl")
    rocm_rccl.set_graph_capture_nccl_comm = lambda *_args: None
    rocm_rccl.enter_graph_capture_mode = lambda *_args: None
    rocm_rccl.exit_graph_capture_mode = lambda: None
    rocm_rccl.finish_hipgraph_capture_session = lambda: None

    models_py.distributed = distributed
    distributed.all_reduce = collectives
    distributed.rocm_rccl = rocm_rccl
    sys.modules["rtp_llm.models_py"] = models_py
    sys.modules["rtp_llm.models_py.distributed"] = distributed
    sys.modules["rtp_llm.models_py.distributed.all_reduce"] = collectives
    sys.modules["rtp_llm.models_py.distributed.rocm_rccl"] = rocm_rccl


_install_isolated_graph_capture_stubs()

_ext = importlib.import_module(
    "rtp_llm.cpp.cuda_graph.tests.libth_pywrapped_in_graph_lm_head_test"
)
PyModelOutputs = _ext.PyModelOutputs
PyWrappedModelHarness = _ext.PyWrappedModelHarness


class _DeviceOnlyDecodeFmhaImpl:
    requires_host_mirrors = False

    def __init__(self, seq_lens_plus_1: torch.Tensor, is_cuda_graph: bool) -> None:
        self.prepare_calls = 0
        self.is_cuda_graph = is_cuda_graph
        self.seq_lens_buf = (
            seq_lens_plus_1.clone() if is_cuda_graph else seq_lens_plus_1
        )

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare_calls += 1
        self.seq_lens_buf.copy_(attn_inputs.sequence_lengths_plus_1_device)


class _MockCgParams:
    def __init__(
        self, seq_lens: torch.Tensor, kv_cache_offset=None, n: int = 0
    ) -> None:
        self.seq_lens = seq_lens
        self.kv_cache_offset = kv_cache_offset
        self.N = n


class _MockRopeParams:
    def __init__(self, sequence_lengths: torch.Tensor) -> None:
        self.sequence_lengths = sequence_lengths


class _CgFusableDecodeFmhaImpl:
    requires_host_mirrors = False

    def __init__(
        self,
        seq_lens_plus_1: torch.Tensor,
        is_cuda_graph: bool,
        *,
        need_rope: bool = True,
        has_kv_cache_offset: bool = False,
        has_write_cache_store: bool = False,
        return_none_rope_buf: bool = False,
        alias_rope_buf: bool = True,
        use_rope_params_binding: bool = False,
    ) -> None:
        self.prepare_calls = 0
        self.is_cuda_graph = is_cuda_graph
        n = int(seq_lens_plus_1.numel())
        self.need_rope_kv_cache = need_rope
        self.write_cache_store_impl = object() if has_write_cache_store else None
        cg_seq_lens = seq_lens_plus_1.clone() if is_cuda_graph else seq_lens_plus_1
        kv_cache_offset = (
            torch.zeros((n,), dtype=torch.int32, device=seq_lens_plus_1.device)
            if has_kv_cache_offset
            else None
        )
        self._cg = _MockCgParams(
            cg_seq_lens,
            kv_cache_offset=kv_cache_offset,
            n=n,
        )
        self._rope_seq_lens_buf = torch.clamp(seq_lens_plus_1 - 1, min=0)
        self._return_none_rope_buf = return_none_rope_buf
        if use_rope_params_binding:
            self._fused_decode_seq_lens = None
            bound = (
                self._rope_seq_lens_buf
                if alias_rope_buf
                else self._rope_seq_lens_buf.clone()
            )
            self.rope_params = _MockRopeParams(bound)
        else:
            self.rope_params = None
            self._fused_decode_seq_lens = (
                self._rope_seq_lens_buf
                if alias_rope_buf
                else self._rope_seq_lens_buf.clone()
            )

    def _get_fusable_rope_seq_lens_buffer(self):
        if not self.need_rope_kv_cache or self._return_none_rope_buf:
            return None
        return self._rope_seq_lens_buf

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare_calls += 1
        src = attn_inputs.sequence_lengths_plus_1_device
        self._cg.seq_lens.copy_(src)
        if self.need_rope_kv_cache:
            rope_val = torch.clamp(src - 1, min=0)
            self._rope_seq_lens_buf.copy_(rope_val)
            if self.rope_params is not None:
                if (
                    self.rope_params.sequence_lengths.data_ptr()
                    != self._rope_seq_lens_buf.data_ptr()
                ):
                    self.rope_params.sequence_lengths.copy_(rope_val)
            elif (
                self._fused_decode_seq_lens is not None
                and self._fused_decode_seq_lens.data_ptr()
                != self._rope_seq_lens_buf.data_ptr()
            ):
                self._fused_decode_seq_lens.copy_(rope_val)


class _DummyTokenModel:
    def __init__(
        self,
        hidden_size: int,
        use_request_lanes: bool = False,
        use_device_only_decode_fmha: bool = False,
        position_id_len_factor: int = 0,
        fmha_impl_factory=None,
    ):
        self.hidden_size = hidden_size
        self.use_request_lanes = use_request_lanes
        self.use_device_only_decode_fmha = use_device_only_decode_fmha
        self.position_id_len_factor = position_id_len_factor
        self.fmha_impl_factory = fmha_impl_factory
        self.created_cg_impls = []
        self.forward_calls = 0
        self.prepare_fmha_calls = 0
        self.last_context_total_kv_length = None

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return self.use_request_lanes

    def initialize(self, init_resources) -> bool:
        return True

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        self.prepare_fmha_calls += 1
        self.last_context_total_kv_length = (
            inputs.attention_inputs.context_total_kv_length
        )
        if self.fmha_impl_factory is not None:
            impl = self.fmha_impl_factory(inputs, is_cuda_graph)
            if is_cuda_graph and impl is not None:
                self.created_cg_impls.append(impl)
            return impl
        if self.use_device_only_decode_fmha:
            return _DeviceOnlyDecodeFmhaImpl(
                inputs.attention_inputs.sequence_lengths_plus_1_device,
                is_cuda_graph,
            )
        return None

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        self.forward_calls += 1
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        base = (
            torch.arange(
                self.hidden_size, device=token_ids.device, dtype=torch.bfloat16
            )
            .unsqueeze(0)
            .expand(rows, self.hidden_size)
        )
        hidden = base + (token_ids.to(torch.bfloat16).unsqueeze(1) + 1.0) * 0.25
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            hidden = hidden + inputs.input_hiddens
        if fmha_impl is not None:
            if hasattr(fmha_impl, "_cg"):
                seq_plus_1 = (
                    fmha_impl._cg.seq_lens[:rows].to(torch.bfloat16).unsqueeze(1)
                )
                hidden = hidden + seq_plus_1 * 0.125
                if getattr(fmha_impl, "need_rope_kv_cache", False):
                    rope_sl = (
                        fmha_impl._fused_decode_seq_lens
                        if getattr(fmha_impl, "_fused_decode_seq_lens", None)
                        is not None
                        else fmha_impl.rope_params.sequence_lengths
                    )
                    hidden = (
                        hidden + rope_sl[:rows].to(torch.bfloat16).unsqueeze(1) * 0.0625
                    )
            else:
                seq_plus_1 = (
                    fmha_impl.seq_lens_buf[:rows].to(torch.bfloat16).unsqueeze(1)
                )
                hidden = hidden + seq_plus_1 * 0.125
        if (
            self.position_id_len_factor > 0
            and inputs.combo_position_ids is not None
            and inputs.combo_position_ids.numel() > 0
        ):
            pos = inputs.combo_position_ids[: rows * self.position_id_len_factor]
            pos_sum = (
                pos.reshape(rows, self.position_id_len_factor)
                .sum(dim=1, keepdim=True)
                .to(torch.bfloat16)
            )
            hidden = hidden + pos_sum * 0.0625
        return PyModelOutputs(hidden)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PyWrappedModelInGraphLmHeadTest(unittest.TestCase):
    def test_build_attention_inputs_zero_sync_prefix_lengths(self) -> None:
        hidden_size = 16
        for (
            is_sparse,
            is_target_verify,
            is_draft_extend,
            use_cuda_prefix,
            expected_kv,
        ) in (
            (False, False, False, True, 8),
            (True, True, False, True, 8),
            (True, False, True, True, 8),
            (True, False, False, True, 16),
            (True, False, False, False, 16),
        ):
            with self.subTest(
                is_sparse=is_sparse,
                is_target_verify=is_target_verify,
                is_draft_extend=is_draft_extend,
                use_cuda_prefix=use_cuda_prefix,
            ):
                py_model = _DummyTokenModel(hidden_size)
                harness = PyWrappedModelHarness(
                    py_model,
                    torch.empty(0),
                    hidden_size=hidden_size,
                    model_id=0,
                    is_prefill_cuda_graph=False,
                    enable_cuda_graph=False,
                    is_sparse=is_sparse,
                )
                combo_tokens = torch.arange(8, dtype=torch.int32, device="cuda")
                input_lengths = torch.tensor([4, 4], dtype=torch.int32, device="cuda")
                prefix_lengths = (
                    torch.tensor([3, 5], dtype=torch.int32, device="cuda")
                    if use_cuda_prefix
                    else torch.tensor([3, 5], dtype=torch.int32).pin_memory()
                )
                seq_lengths = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.zeros((2, 2), dtype=torch.int32, device="cuda")
                lm_indexes = torch.tensor([3, 7], dtype=torch.int32, device="cuda")

                # Warm up caching allocator / pinned buffers once before stream-sync assertion.
                harness.prepare_attention_inputs(
                    combo_tokens,
                    input_lengths,
                    prefix_lengths,
                    seq_lengths,
                    block_ids,
                    lm_output_indexes=lm_indexes,
                    is_target_verify=is_target_verify,
                    is_draft_extend=is_draft_extend,
                )
                expect_sync = (
                    is_sparse
                    and not is_target_verify
                    and not is_draft_extend
                    and use_cuda_prefix
                )
                torch.cuda.synchronize()
                torch.cuda._sleep(400_000_000)

                harness.prepare_attention_inputs(
                    combo_tokens,
                    input_lengths,
                    prefix_lengths,
                    seq_lengths,
                    block_ids,
                    lm_output_indexes=lm_indexes,
                    is_target_verify=is_target_verify,
                    is_draft_extend=is_draft_extend,
                )
                self.assertEqual(torch.cuda.current_stream().query(), expect_sync)
                torch.cuda.synchronize()

                harness.forward(
                    combo_tokens,
                    input_lengths,
                    prefix_lengths,
                    seq_lengths,
                    block_ids,
                    lm_output_indexes=lm_indexes,
                    is_target_verify=is_target_verify,
                    is_draft_extend=is_draft_extend,
                    skip_lm_head=True,
                )
                self.assertEqual(py_model.last_context_total_kv_length, expected_kv)

    def test_target_decode_and_target_verify_in_graph_lm_head_parity_and_clone_safety(
        self,
    ) -> None:
        torch.manual_seed(23)
        hidden_size = 16
        vocab_size = 32
        lm_head = (
            torch.randn((vocab_size, hidden_size), device="cuda", dtype=torch.bfloat16)
            * 0.1
        )

        # Plain decode (model_id=0, sp_gen_num_per_cycle=0): fast path + unused lm_output_indexes skipped.
        eager_dec_model = _DummyTokenModel(hidden_size)
        graph_dec_model = _DummyTokenModel(hidden_size)
        eager_dec = PyWrappedModelHarness(
            eager_dec_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=0,
            check_nan=True,
        )
        graph_dec = PyWrappedModelHarness(
            graph_dec_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=0,
            check_nan=True,
        )
        replay_calls_baseline = graph_dec_model.forward_calls
        retained_dec = []
        for bs in (2, 1, 3):
            tokens = torch.arange(bs, dtype=torch.int32, device="cuda") + bs
            in_len = torch.ones(bs, dtype=torch.int32).pin_memory()
            prefix = torch.empty(0, dtype=torch.int32).pin_memory()
            seq_len = torch.full((bs,), 4, dtype=torch.int32).pin_memory()
            block_ids = torch.zeros((bs, 2), dtype=torch.int32).pin_memory()
            empty_idx = torch.empty(0, dtype=torch.int32).pin_memory()

            ref = eager_dec.forward(
                tokens, in_len, prefix, seq_len, block_ids, lm_output_indexes=empty_idx
            )
            got = graph_dec.forward(
                tokens, in_len, prefix, seq_len, block_ids, lm_output_indexes=empty_idx
            )
            self.assertEqual(graph_dec_model.forward_calls, replay_calls_baseline)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                got["logits"], ref["logits"], rtol=1e-3, atol=1e-3
            )
            torch.testing.assert_close(got["hidden_states"], ref["hidden_states"])
            retained_dec.append((got["logits"], ref["logits"]))

            # Fallback options remain consistent.
            ref_skip = eager_dec.forward(
                tokens,
                in_len,
                prefix,
                seq_len,
                block_ids,
                lm_output_indexes=empty_idx,
                skip_lm_head=True,
            )
            got_skip = graph_dec.forward(
                tokens,
                in_len,
                prefix,
                seq_len,
                block_ids,
                lm_output_indexes=empty_idx,
                skip_lm_head=True,
            )
            self.assertTrue(
                got_skip["logits"] is None or got_skip["logits"].numel() == 0
            )
            torch.testing.assert_close(
                got_skip["all_hidden_states"], ref_skip["all_hidden_states"]
            )

        for got_logits, ref_logits in retained_dec:
            torch.testing.assert_close(got_logits, ref_logits, rtol=1e-3, atol=1e-3)

        # Target verify (model_id=0, sp_gen_num_per_cycle=4 -> 5 tokens/request).
        eager_tv_model = _DummyTokenModel(hidden_size)
        graph_tv_model = _DummyTokenModel(hidden_size)
        eager_tv = PyWrappedModelHarness(
            eager_tv_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=4,
            check_nan=True,
        )
        graph_tv = PyWrappedModelHarness(
            graph_tv_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            check_nan=True,
        )
        tv_calls_baseline = graph_tv_model.forward_calls
        retained_tv = []
        for step, bs in enumerate((2, 1, 3)):
            rows = bs * 5
            tokens = torch.arange(rows, dtype=torch.int32, device="cuda") + step * 3
            in_len = torch.full((bs,), 5, dtype=torch.int32, device="cuda")
            prefix = torch.full((bs,), 7 + step, dtype=torch.int32, device="cuda")
            seq_len = torch.empty(0, dtype=torch.int32, device="cuda")
            block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
            lm_idx = torch.arange(rows, dtype=torch.int32, device="cuda")

            ref = eager_tv.forward(
                tokens,
                in_len,
                prefix,
                seq_len,
                block_ids,
                lm_output_indexes=lm_idx,
                is_target_verify=True,
            )
            got = graph_tv.forward(
                tokens,
                in_len,
                prefix,
                seq_len,
                block_ids,
                lm_output_indexes=lm_idx,
                is_target_verify=True,
            )
            self.assertEqual(graph_tv_model.forward_calls, tv_calls_baseline)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                got["logits"], ref["logits"], rtol=1e-3, atol=1e-3
            )
            torch.testing.assert_close(got["hidden_states"], ref["hidden_states"])
            torch.testing.assert_close(
                got["all_hidden_states"], ref["all_hidden_states"]
            )
            retained_tv.append((got["logits"], ref["logits"]))

        for got_logits, ref_logits in retained_tv:
            torch.testing.assert_close(got_logits, ref_logits, rtol=1e-3, atol=1e-3)

    def test_draft_prefill_in_graph_index_select_and_fp8_lm_head_parity(self) -> None:
        torch.manual_seed(31)
        hidden_size = 16
        vocab_size = 32
        weight_f32 = torch.randn((vocab_size, hidden_size), device="cuda") * 0.25
        row_max = weight_f32.abs().amax(dim=1).clamp(min=1e-4)
        fp8_scales = (row_max / 448.0).to(torch.float32).unsqueeze(0).contiguous()
        fp8_weight = (weight_f32 / fp8_scales.t()).to(torch.float8_e4m3fn).contiguous()

        for use_request_lanes in (False, True):
            with self.subTest(use_request_lanes=use_request_lanes):
                eager_model = _DummyTokenModel(
                    hidden_size, use_request_lanes=use_request_lanes
                )
                graph_model = _DummyTokenModel(
                    hidden_size, use_request_lanes=use_request_lanes
                )
                eager = PyWrappedModelHarness(
                    eager_model,
                    fp8_weight,
                    lm_head_scales=fp8_scales,
                    hidden_size=hidden_size,
                    model_id=1,
                    is_prefill_cuda_graph=True,
                    enable_cuda_graph=False,
                    sp_gen_num_per_cycle=4,
                    emit_bf16_logits=True,
                    check_nan=True,
                )
                graph = PyWrappedModelHarness(
                    graph_model,
                    fp8_weight,
                    lm_head_scales=fp8_scales,
                    hidden_size=hidden_size,
                    model_id=1,
                    is_prefill_cuda_graph=True,
                    enable_cuda_graph=True,
                    sp_gen_num_per_cycle=4,
                    emit_bf16_logits=True,
                    check_nan=True,
                )
                baseline_calls = graph_model.forward_calls
                retained = []
                test_cases = [
                    (2, [2, 7], True, True),
                    (1, [4], False, True),
                    (3, [0, 8, 12], True, False),
                ]
                for step, (bs, idx_list, pre_prepare_stale, cuda_indexes) in enumerate(
                    test_cases
                ):
                    with self.subTest(
                        step=step,
                        bs=bs,
                        idx_list=idx_list,
                        pre_prepare_stale=pre_prepare_stale,
                        cuda_indexes=cuda_indexes,
                    ):
                        rows = bs * 5
                        tokens = (
                            torch.arange(rows, dtype=torch.int32, device="cuda") + step
                        )
                        if use_request_lanes:
                            in_len = torch.full(
                                (bs,), 5, dtype=torch.int32, device="cuda"
                            )
                            prefix = torch.full(
                                (bs,), 6 + step, dtype=torch.int32, device="cuda"
                            )
                        else:
                            in_len = torch.full(
                                (bs,), 5, dtype=torch.int32
                            ).pin_memory()
                            prefix = torch.full(
                                (bs,), 6 + step, dtype=torch.int32
                            ).pin_memory()
                        seq_len = torch.empty(0, dtype=torch.int32).pin_memory()
                        block_ids = torch.zeros((bs, 2), dtype=torch.int32).pin_memory()
                        last_hiddens = (
                            torch.arange(
                                rows * hidden_size, dtype=torch.float32, device="cuda"
                            )
                            .remainder(11)
                            .reshape(rows, hidden_size)
                            .to(torch.bfloat16)
                            * 0.125
                        )

                        if pre_prepare_stale:
                            stale_idx = torch.arange(
                                rows, dtype=torch.int32, device="cuda"
                            )
                            graph.prepare_attention_inputs(
                                tokens,
                                in_len,
                                prefix,
                                seq_len,
                                block_ids,
                                lm_output_indexes=stale_idx,
                                is_draft_extend=True,
                            )

                        lm_idx = (
                            torch.tensor(idx_list, dtype=torch.int32, device="cuda")
                            if cuda_indexes
                            else torch.tensor(idx_list, dtype=torch.int32).pin_memory()
                        )
                        ref = eager.forward(
                            tokens,
                            in_len,
                            prefix,
                            seq_len,
                            block_ids,
                            lm_output_indexes=lm_idx,
                            last_hidden_states=last_hiddens,
                            is_draft_extend=True,
                        )
                        got = graph.forward(
                            tokens,
                            in_len,
                            prefix,
                            seq_len,
                            block_ids,
                            lm_output_indexes=lm_idx,
                            last_hidden_states=last_hiddens,
                            is_draft_extend=True,
                        )
                        self.assertEqual(graph_model.forward_calls, baseline_calls)
                        torch.cuda.synchronize()
                        self.assertEqual(got["logits"].dtype, torch.bfloat16)
                        self.assertEqual(tuple(got["logits"].shape), (bs, vocab_size))
                        self.assertEqual(
                            tuple(got["hidden_states"].shape), (bs, hidden_size)
                        )
                        self.assertEqual(
                            tuple(got["all_hidden_states"].shape), (rows, hidden_size)
                        )
                        torch.testing.assert_close(
                            got["logits"], ref["logits"], rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            got["hidden_states"], ref["hidden_states"]
                        )
                        torch.testing.assert_close(
                            got["all_hidden_states"], ref["all_hidden_states"]
                        )
                        retained.append((got["logits"], ref["logits"]))

                for got_logits, ref_logits in retained:
                    torch.testing.assert_close(got_logits, ref_logits, rtol=0, atol=0)

    def test_decode_continuation_parity_clone_safety_and_fallbacks(self) -> None:
        torch.manual_seed(41)
        hidden_size = 16
        vocab_size = 32
        pos_factor = 3
        lm_head = (
            torch.randn((vocab_size, hidden_size), device="cuda", dtype=torch.bfloat16)
            * 0.1
        )

        eager_model = _DummyTokenModel(
            hidden_size,
            use_device_only_decode_fmha=True,
            position_id_len_factor=pos_factor,
        )
        graph_model = _DummyTokenModel(
            hidden_size,
            use_device_only_decode_fmha=True,
            position_id_len_factor=pos_factor,
        )
        eager = PyWrappedModelHarness(
            eager_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=4,
            check_nan=True,
            position_id_len_factor=pos_factor,
        )
        graph = PyWrappedModelHarness(
            graph_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            check_nan=True,
            position_id_len_factor=pos_factor,
            decode_capture_seq_len_buckets=[8, 64],
        )

        bs = 3
        in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
        prefix = torch.empty(0, dtype=torch.int32, device="cuda")
        block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
        empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")

        # Host sequence_lengths=5 on step 0 enters bucket seq_len=8 with headroom=2
        # (max_total_len = 5 + 1 = 6 <= 8 -> 2 continuation steps fit).
        host_seq0 = torch.full((bs,), 5, dtype=torch.int32).pin_memory()
        tokens0 = torch.tensor([2, 5, 9], dtype=torch.int32, device="cuda")
        hiddens0 = (
            torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.2
        )
        pos0 = torch.tensor(
            [5, 5, 5, 6, 6, 6, 7, 7, 7], dtype=torch.int32, device="cuda"
        )

        baseline_fwd_calls = graph_model.forward_calls
        ref0 = eager.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
        )
        got0 = graph.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
            release_buffers=False,
        )
        self.assertEqual(graph_model.forward_calls, baseline_fwd_calls)
        self.assertTrue(graph.has_valid_decode_continuation())
        self.assertEqual(graph.decode_continuation_headroom(), 2)
        torch.cuda.synchronize()
        torch.testing.assert_close(got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(got0["hidden_states"], ref0["hidden_states"])

        retained = [
            (
                got0["logits"],
                ref0["logits"],
                got0["hidden_states"],
                ref0["hidden_states"],
            )
        ]
        prev_hidden = got0["hidden_states"]

        for step, expected_headroom in ((1, 1), (2, 0)):
            tokens = torch.tensor(
                [10 + step, 20 + step, 30 + step], dtype=torch.int32, device="cuda"
            )
            seq_cuda = torch.full((bs,), 5 + step, dtype=torch.int32, device="cuda")
            pos = pos0 + step
            ref = eager.forward(
                tokens,
                in_len,
                prefix,
                seq_cuda,
                block_ids,
                lm_output_indexes=empty_idx,
                last_hidden_states=prev_hidden,
                combo_position_ids=pos,
            )
            got = graph.forward_decode_continuation(
                tokens,
                in_len,
                prefix,
                seq_cuda,
                block_ids,
                lm_output_indexes=empty_idx,
                last_hidden_states=prev_hidden,
                combo_position_ids=pos,
            )
            self.assertEqual(graph_model.forward_calls, baseline_fwd_calls)
            self.assertTrue(graph.has_valid_decode_continuation())
            self.assertEqual(graph.decode_continuation_headroom(), expected_headroom)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                got["logits"], ref["logits"], rtol=1e-3, atol=1e-3
            )
            torch.testing.assert_close(got["hidden_states"], ref["hidden_states"])
            torch.testing.assert_close(
                got["all_hidden_states"], ref["all_hidden_states"]
            )
            retained.append(
                (
                    got["logits"],
                    ref["logits"],
                    got["hidden_states"],
                    ref["hidden_states"],
                )
            )
            prev_hidden = got["hidden_states"]

        # Step 3 exceeds bucket 8 headroom -> cleanly falls back to forward() and re-arms
        # with the new CUDA-resident sequence_lengths (headroom = INT_MAX).
        tokens3 = torch.tensor([13, 23, 33], dtype=torch.int32, device="cuda")
        seq3 = torch.full((bs,), 8, dtype=torch.int32, device="cuda")
        pos3 = pos0 + 3
        ref3 = eager.forward(
            tokens3,
            in_len,
            prefix,
            seq3,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=prev_hidden,
            combo_position_ids=pos3,
        )
        got3 = graph.forward_decode_continuation(
            tokens3,
            in_len,
            prefix,
            seq3,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=prev_hidden,
            combo_position_ids=pos3,
        )
        self.assertEqual(graph_model.forward_calls, baseline_fwd_calls)
        self.assertTrue(graph.has_valid_decode_continuation())
        self.assertGreater(graph.decode_continuation_headroom(), 1000)
        torch.cuda.synchronize()
        torch.testing.assert_close(got3["logits"], ref3["logits"], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(got3["hidden_states"], ref3["hidden_states"])
        retained.append(
            (
                got3["logits"],
                ref3["logits"],
                got3["hidden_states"],
                ref3["hidden_states"],
            )
        )

        # Clone safety: all retained outputs from earlier continuation steps remain intact.
        for g_logits, r_logits, g_hidden, r_hidden in retained:
            torch.testing.assert_close(g_logits, r_logits, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(g_hidden, r_hidden)

        # Invalidation hooks clear decode continuation state and fallback stays identical.
        graph.update_kv_cache_kernel_block_id(
            tokens3, in_len, prefix, seq3, block_ids, lm_output_indexes=empty_idx
        )
        self.assertFalse(graph.has_valid_decode_continuation())
        graph.release_buffers()
        self.assertFalse(graph.has_valid_decode_continuation())

        # Calling continuation when invalid or with skip_lm_head=True falls back safely.
        got_fallback = graph.forward_decode_continuation(
            tokens3,
            in_len,
            prefix,
            seq3,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=prev_hidden,
            combo_position_ids=pos3,
            skip_lm_head=True,
        )
        ref_skip = eager.forward(
            tokens3,
            in_len,
            prefix,
            seq3,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=prev_hidden,
            combo_position_ids=pos3,
            skip_lm_head=True,
        )
        self.assertFalse(graph.has_valid_decode_continuation())
        torch.cuda.synchronize()
        self.assertTrue(
            got_fallback["logits"] is None or got_fallback["logits"].numel() == 0
        )
        torch.testing.assert_close(
            got_fallback["all_hidden_states"], ref_skip["all_hidden_states"]
        )

    def test_decode_continuation_zero_gil_direct_fusable_fmha(self) -> None:
        torch.manual_seed(7)
        hidden_size = 16
        vocab_size = 32
        pos_factor = 3
        lm_head = (
            torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
            * 0.1
        )

        for use_rope_params_binding, bs in ((False, 3), (False, 4), (True, 3)):
            with self.subTest(use_rope_params_binding=use_rope_params_binding, bs=bs):

                def _factory(inputs, is_cuda_graph, bind_rp=use_rope_params_binding):
                    return _CgFusableDecodeFmhaImpl(
                        inputs.attention_inputs.sequence_lengths_plus_1_device,
                        is_cuda_graph,
                        need_rope=True,
                        use_rope_params_binding=bind_rp,
                    )

                eager_model = _DummyTokenModel(
                    hidden_size,
                    position_id_len_factor=pos_factor,
                    fmha_impl_factory=_factory,
                )
                graph_model = _DummyTokenModel(
                    hidden_size,
                    position_id_len_factor=pos_factor,
                    fmha_impl_factory=_factory,
                )
                eager = PyWrappedModelHarness(
                    eager_model,
                    lm_head,
                    hidden_size=hidden_size,
                    model_id=1,
                    is_prefill_cuda_graph=False,
                    enable_cuda_graph=False,
                    sp_gen_num_per_cycle=4,
                    position_id_len_factor=pos_factor,
                )
                graph = PyWrappedModelHarness(
                    graph_model,
                    lm_head,
                    hidden_size=hidden_size,
                    model_id=1,
                    is_prefill_cuda_graph=False,
                    enable_cuda_graph=True,
                    sp_gen_num_per_cycle=4,
                    position_id_len_factor=pos_factor,
                    decode_capture_batch_sizes=[2, 4],
                    decode_capture_seq_len_buckets=[8, 64],
                )

                in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
                prefix = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
                empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
                host_seq0 = torch.full((bs,), 5, dtype=torch.int32).pin_memory()
                tokens0 = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
                hiddens0 = (
                    torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda")
                    * 0.2
                )
                pos0 = torch.arange(bs * pos_factor, dtype=torch.int32, device="cuda")

                ref0 = eager.forward(
                    tokens0,
                    in_len,
                    prefix,
                    host_seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                    combo_position_ids=pos0,
                )
                got0 = graph.forward(
                    tokens0,
                    in_len,
                    prefix,
                    host_seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                    combo_position_ids=pos0,
                    release_buffers=False,
                )
                self.assertTrue(graph.has_valid_decode_continuation())
                self.assertEqual(
                    sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3
                )
                torch.testing.assert_close(got0["hidden_states"], ref0["hidden_states"])

                prev_hidden = got0["hidden_states"]
                for step in (1, 2):
                    tokens = tokens0 + step
                    seq_cuda = torch.full(
                        (bs,), 5 + step, dtype=torch.int32, device="cuda"
                    )
                    pos = pos0 + step
                    ref = eager.forward(
                        tokens,
                        in_len,
                        prefix,
                        seq_cuda,
                        block_ids,
                        lm_output_indexes=empty_idx,
                        last_hidden_states=prev_hidden,
                        combo_position_ids=pos,
                    )
                    got = graph.forward_decode_continuation(
                        tokens,
                        in_len,
                        prefix,
                        seq_cuda,
                        block_ids,
                        lm_output_indexes=empty_idx,
                        last_hidden_states=prev_hidden,
                        combo_position_ids=pos,
                    )
                    # Direct continuation bypasses Python prepare_cuda_graph completely.
                    self.assertEqual(
                        sum(
                            impl.prepare_calls for impl in graph_model.created_cg_impls
                        ),
                        1,
                    )
                    self.assertTrue(graph.has_valid_decode_continuation())
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        got["logits"], ref["logits"], rtol=1e-3, atol=1e-3
                    )
                    torch.testing.assert_close(
                        got["hidden_states"], ref["hidden_states"]
                    )
                    prev_hidden = got["hidden_states"]

                # When bs < captured bucket size (4), padded tail must remain 1 / 0.
                active_impls = [
                    impl
                    for impl in graph_model.created_cg_impls
                    if impl.prepare_calls > 0
                ]
                self.assertEqual(len(active_impls), 1)
                if bs < 4:
                    self.assertTrue(
                        torch.equal(
                            active_impls[0]._cg.seq_lens[bs:].cpu(),
                            torch.ones((4 - bs,), dtype=torch.int32),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            active_impls[0]._rope_seq_lens_buf[bs:].cpu(),
                            torch.zeros((4 - bs,), dtype=torch.int32),
                        )
                    )

    def test_decode_continuation_fallback_when_cg_not_direct_fusable(self) -> None:
        torch.manual_seed(11)
        hidden_size = 16
        vocab_size = 32
        lm_head = (
            torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
            * 0.1
        )

        for label, extra_kwargs in (
            ("has_kv_cache_offset", {"has_kv_cache_offset": True}),
            ("has_write_cache_store", {"has_write_cache_store": True}),
            ("none_rope_buf", {"return_none_rope_buf": True}),
            ("non_aliased_rope_buf", {"alias_rope_buf": False}),
        ):
            with self.subTest(case=label):

                def _factory(inputs, is_cuda_graph, kw=extra_kwargs):
                    return _CgFusableDecodeFmhaImpl(
                        inputs.attention_inputs.sequence_lengths_plus_1_device,
                        is_cuda_graph,
                        need_rope=True,
                        **kw,
                    )

                eager_model = _DummyTokenModel(hidden_size, fmha_impl_factory=_factory)
                graph_model = _DummyTokenModel(hidden_size, fmha_impl_factory=_factory)
                eager = PyWrappedModelHarness(
                    eager_model,
                    lm_head,
                    hidden_size=hidden_size,
                    model_id=1,
                    enable_cuda_graph=False,
                    sp_gen_num_per_cycle=4,
                )
                graph = PyWrappedModelHarness(
                    graph_model,
                    lm_head,
                    hidden_size=hidden_size,
                    model_id=1,
                    enable_cuda_graph=True,
                    sp_gen_num_per_cycle=4,
                    decode_capture_batch_sizes=[2],
                    decode_capture_seq_len_buckets=[8],
                )

                bs = 2
                in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
                prefix = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
                empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
                host_seq0 = torch.full((bs,), 4, dtype=torch.int32).pin_memory()
                tokens0 = torch.tensor([3, 7], dtype=torch.int32, device="cuda")
                hiddens0 = (
                    torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda")
                    * 0.2
                )

                ref0 = eager.forward(
                    tokens0,
                    in_len,
                    prefix,
                    host_seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                )
                got0 = graph.forward(
                    tokens0,
                    in_len,
                    prefix,
                    host_seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                    release_buffers=False,
                )
                self.assertEqual(
                    sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3
                )

                seq1 = torch.full((bs,), 5, dtype=torch.int32, device="cuda")
                tokens1 = torch.tensor([4, 8], dtype=torch.int32, device="cuda")
                ref1 = eager.forward(
                    tokens1,
                    in_len,
                    prefix,
                    seq1,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=got0["hidden_states"],
                )
                got1 = graph.forward_decode_continuation(
                    tokens1,
                    in_len,
                    prefix,
                    seq1,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=got0["hidden_states"],
                )
                # Non-fusable configs must still invoke Python prepare_cuda_graph().
                self.assertEqual(
                    sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 2
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    got1["logits"], ref1["logits"], rtol=1e-3, atol=1e-3
                )
                torch.testing.assert_close(got1["hidden_states"], ref1["hidden_states"])

    def test_allow_borrowed_graph_logits_zero_clone_opt_in(self) -> None:
        torch.manual_seed(17)
        hidden_size = 16
        vocab_size = 32
        lm_head = (
            torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
            * 0.1
        )
        bs = 2
        in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
        prefix = torch.empty(0, dtype=torch.int32, device="cuda")
        block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
        empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
        host_seq0 = torch.full((bs,), 4, dtype=torch.int32).pin_memory()
        tokens0 = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        hiddens0 = (
            torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.2
        )

        def _factory(inputs, is_cuda_graph):
            return _CgFusableDecodeFmhaImpl(
                inputs.attention_inputs.sequence_lengths_plus_1_device,
                is_cuda_graph,
                need_rope=True,
            )

        graph = PyWrappedModelHarness(
            _DummyTokenModel(hidden_size, fmha_impl_factory=_factory),
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            check_nan=False,
            decode_capture_batch_sizes=[2],
            decode_capture_seq_len_buckets=[8],
        )

        # Default allow_borrowed_graph_logits=False returns an independent clone.
        cloned0 = graph.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            release_buffers=False,
            allow_borrowed_graph_logits=False,
        )
        cloned0_logits_snapshot = cloned0["logits"].clone()

        borrowed0 = graph.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            release_buffers=False,
            allow_borrowed_graph_logits=True,
        )
        self.assertNotEqual(
            cloned0["logits"].data_ptr(), borrowed0["logits"].data_ptr()
        )
        borrowed_ptr = borrowed0["logits"].data_ptr()

        # Continuation with allow_borrowed_graph_logits=True reuses graph logits buffer
        # while still cloning hidden_states safely.
        seq1 = torch.full((bs,), 5, dtype=torch.int32, device="cuda")
        tokens1 = torch.tensor([8, 9], dtype=torch.int32, device="cuda")
        borrowed1 = graph.forward_decode_continuation(
            tokens1,
            in_len,
            prefix,
            seq1,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=borrowed0["hidden_states"],
            allow_borrowed_graph_logits=True,
        )
        torch.cuda.synchronize()
        self.assertEqual(borrowed1["logits"].data_ptr(), borrowed_ptr)
        self.assertNotEqual(
            borrowed1["hidden_states"].data_ptr(), borrowed0["hidden_states"].data_ptr()
        )
        # Earlier cloned logits remained untouched across subsequent graph replays.
        torch.testing.assert_close(cloned0["logits"], cloned0_logits_snapshot)

        # need_all_logits=True and check_nan=True must force owned non-borrowed tensors.
        full_out = graph.forward(
            tokens1,
            in_len,
            prefix,
            seq1,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=borrowed1["hidden_states"],
            need_all_logits=True,
            release_buffers=False,
            allow_borrowed_graph_logits=True,
        )
        self.assertNotEqual(full_out["logits"].data_ptr(), borrowed_ptr)

        nan_checked = PyWrappedModelHarness(
            _DummyTokenModel(hidden_size, fmha_impl_factory=_factory),
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            check_nan=True,
            decode_capture_batch_sizes=[2],
            decode_capture_seq_len_buckets=[8],
        )
        nc0 = nan_checked.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            release_buffers=False,
            allow_borrowed_graph_logits=True,
        )
        nc1 = nan_checked.forward_decode_continuation(
            tokens1,
            in_len,
            prefix,
            seq1,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=nc0["hidden_states"],
            allow_borrowed_graph_logits=True,
        )
        self.assertNotEqual(nc0["logits"].data_ptr(), nc1["logits"].data_ptr())

    def test_decode_step0_zero_gil_direct_fast_path_and_fallbacks(self) -> None:
        torch.manual_seed(23)
        hidden_size = 16
        vocab_size = 32
        pos_factor = 3
        lm_head = (
            torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
            * 0.1
        )

        captured_bt_by_impl = {}

        def _factory(inputs, is_cuda_graph):
            impl = _CgFusableDecodeFmhaImpl(
                inputs.attention_inputs.sequence_lengths_plus_1_device,
                is_cuda_graph,
                need_rope=True,
                use_rope_params_binding=False,
            )
            if is_cuda_graph:
                captured_bt_by_impl[id(impl)] = (
                    inputs.attention_inputs.kv_cache_kernel_block_id_device
                )
            return impl

        eager_model = _DummyTokenModel(
            hidden_size,
            position_id_len_factor=pos_factor,
            fmha_impl_factory=_factory,
        )
        graph_model = _DummyTokenModel(
            hidden_size,
            position_id_len_factor=pos_factor,
            fmha_impl_factory=_factory,
        )
        eager = PyWrappedModelHarness(
            eager_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=4,
            position_id_len_factor=pos_factor,
        )
        graph = PyWrappedModelHarness(
            graph_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            position_id_len_factor=pos_factor,
            decode_capture_batch_sizes=[2, 4],
            decode_capture_seq_len_buckets=[8, 64],
        )
        self.assertFalse(graph.is_dynamic_decode_enabled())

        capture_forwards = graph_model.forward_calls
        # Run CUDA-resident step 0 at bs=4, then shrink to bs=3 (< bucket capacity 4).
        for bs in (4, 3):
            with self.subTest(bs=bs):
                in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
                prefix = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.arange(
                    1, bs * 2 + 1, dtype=torch.int32, device="cuda"
                ).reshape(bs, 2)
                empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
                seq0 = torch.arange(3, 3 + bs, dtype=torch.int32, device="cuda")
                tokens0 = torch.arange(10, 10 + bs, dtype=torch.int32, device="cuda")
                hiddens0 = (
                    torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda")
                    * 0.25
                )
                pos0 = torch.arange(
                    1, bs * pos_factor + 1, dtype=torch.int32, device="cuda"
                )

                ref0 = eager.forward(
                    tokens0,
                    in_len,
                    prefix,
                    seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                    combo_position_ids=pos0,
                )
                got0 = graph.forward(
                    tokens0,
                    in_len,
                    prefix,
                    seq0,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=hiddens0,
                    combo_position_ids=pos0,
                    release_buffers=False,
                    allow_borrowed_graph_logits=True,
                )
                # Step 0 must avoid both Python prepare_cuda_graph and Python forward.
                self.assertEqual(
                    sum(impl.prepare_calls for impl in graph_model.created_cg_impls),
                    0,
                )
                self.assertEqual(graph_model.forward_calls, capture_forwards)
                self.assertTrue(graph.has_valid_decode_continuation())
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3
                )
                torch.testing.assert_close(got0["hidden_states"], ref0["hidden_states"])

                if bs == 3:
                    # Right after shrinking bs=4 -> bs=3 step-0 replay, the 4th row must
                    # be reset to 1 (FMHA seq_lens), 0 (RoPE), and 0 (block table).
                    matched = [
                        impl
                        for impl in graph_model.created_cg_impls
                        if impl._cg.N == 4
                        and torch.equal(
                            impl._cg.seq_lens.cpu(),
                            torch.tensor([4, 5, 6, 1], dtype=torch.int32),
                        )
                    ]
                    self.assertEqual(len(matched), 1)
                    self.assertTrue(
                        torch.equal(
                            matched[0]._rope_seq_lens_buf.cpu(),
                            torch.tensor([3, 4, 5, 0], dtype=torch.int32),
                        )
                    )
                    bt_cap = captured_bt_by_impl[id(matched[0])]
                    self.assertTrue(torch.equal(bt_cap[:3, :2].cpu(), block_ids.cpu()))
                    self.assertTrue(
                        torch.equal(
                            bt_cap[3:].cpu(),
                            torch.zeros_like(bt_cap[3:].cpu()),
                        )
                    )

                # Chain directly into continuation step 1 without breaking zero-GIL.
                tokens1 = tokens0 + 1
                seq1 = seq0 + 1
                pos1 = pos0 + 1
                ref1 = eager.forward(
                    tokens1,
                    in_len,
                    prefix,
                    seq1,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=got0["hidden_states"],
                    combo_position_ids=pos1,
                )
                got1 = graph.forward_decode_continuation(
                    tokens1,
                    in_len,
                    prefix,
                    seq1,
                    block_ids,
                    lm_output_indexes=empty_idx,
                    last_hidden_states=got0["hidden_states"],
                    combo_position_ids=pos1,
                    allow_borrowed_graph_logits=True,
                )
                self.assertEqual(
                    sum(impl.prepare_calls for impl in graph_model.created_cg_impls),
                    0,
                )
                self.assertEqual(graph_model.forward_calls, capture_forwards)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    got1["logits"], ref1["logits"], rtol=1e-3, atol=1e-3
                )
                torch.testing.assert_close(got1["hidden_states"], ref1["hidden_states"])

        # After step 1 on bs=3, FMHA and RoPE buffers retain [5, 6, 7, 1] / [4, 5, 6, 0].
        bucket0_4_impl = [
            impl
            for impl in graph_model.created_cg_impls
            if impl._cg.N == 4
            and torch.equal(
                impl._cg.seq_lens.cpu(), torch.tensor([5, 6, 7, 1], dtype=torch.int32)
            )
        ]
        self.assertEqual(len(bucket0_4_impl), 1)
        self.assertTrue(
            torch.equal(
                bucket0_4_impl[0]._rope_seq_lens_buf.cpu(),
                torch.tensor([4, 5, 6, 0], dtype=torch.int32),
            )
        )

        # Fallback cases must transparently enter Python prepare_cuda_graph or eager forward.
        bs = 2
        in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
        prefix = torch.empty(0, dtype=torch.int32, device="cuda")
        block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
        empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
        tokens0 = torch.tensor([4, 5], dtype=torch.int32, device="cuda")
        hiddens0 = (
            torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.2
        )
        pos0 = torch.arange(bs * pos_factor, dtype=torch.int32, device="cuda")
        seq0_cuda = torch.full((bs,), 4, dtype=torch.int32, device="cuda")

        # 1) Host sequence_lengths -> falls back to normal Python prepare_cuda_graph.
        host_seq0 = torch.full((bs,), 4, dtype=torch.int32).pin_memory()
        _ = graph.forward(
            tokens0,
            in_len,
            prefix,
            host_seq0,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1
        )

        # 2) need_all_logits=True -> falls back to normal path.
        _ = graph.forward(
            tokens0,
            in_len,
            prefix,
            seq0_cuda,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
            need_all_logits=True,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 2
        )

        # 3) _dynamic_decode_enabled=True -> bypasses fast step-0 even for CUDA inputs.
        dyn_model = _DummyTokenModel(
            hidden_size,
            position_id_len_factor=pos_factor,
            fmha_impl_factory=_factory,
        )
        dyn_model._dynamic_decode_enabled = True
        dyn_graph = PyWrappedModelHarness(
            dyn_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            position_id_len_factor=pos_factor,
            decode_capture_batch_sizes=[2],
            decode_capture_seq_len_buckets=[8],
        )
        self.assertTrue(dyn_graph.is_dynamic_decode_enabled())
        dyn_out = dyn_graph.forward(
            tokens0,
            in_len,
            prefix,
            seq0_cuda,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
        )
        dyn_ref = eager.forward(
            tokens0,
            in_len,
            prefix,
            seq0_cuda,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in dyn_model.created_cg_impls), 1
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            dyn_out["logits"], dyn_ref["logits"], rtol=1e-3, atol=1e-3
        )

        # 4) Unregistered/non-fusable backend (has_kv_cache_offset) falls back on step 0.
        def _non_fusable_factory(inputs, is_cuda_graph):
            return _CgFusableDecodeFmhaImpl(
                inputs.attention_inputs.sequence_lengths_plus_1_device,
                is_cuda_graph,
                need_rope=True,
                has_kv_cache_offset=True,
            )

        nf_model = _DummyTokenModel(
            hidden_size,
            position_id_len_factor=pos_factor,
            fmha_impl_factory=_non_fusable_factory,
        )
        nf_graph = PyWrappedModelHarness(
            nf_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            position_id_len_factor=pos_factor,
            decode_capture_batch_sizes=[2],
            decode_capture_seq_len_buckets=[8],
        )
        nf_out = nf_graph.forward(
            tokens0,
            in_len,
            prefix,
            seq0_cuda,
            block_ids,
            lm_output_indexes=empty_idx,
            last_hidden_states=hiddens0,
            combo_position_ids=pos0,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in nf_model.created_cg_impls), 1
        )
        self.assertTrue(torch.isfinite(nf_out["logits"]).all())


class _MultiTokenMockCg:
    def __init__(self, seq_lens, kv_cache_offset, n):
        self.seq_lens = seq_lens
        self.kv_cache_offset = kv_cache_offset
        self.N = n


class _MultiTokenFmhaImpl:
    def __init__(
        self,
        attn_inputs,
        is_cuda_graph: bool,
        *,
        host_mirrors: bool = False,
        has_kv_cache_offset: bool = False,
        need_rope: bool = False,
        use_fused_rope_fp8: bool = True,
        max_q_len: Optional[int] = None,
        is_draft_extend_impl: bool = False,
        marker_src: Optional[torch.Tensor] = None,
        marker_dst: Optional[torch.Tensor] = None,
    ) -> None:
        self.requires_host_mirrors = host_mirrors
        self.prepare_calls = 0
        self.is_cuda_graph = is_cuda_graph
        self.need_rope_kv_cache = need_rope
        self._use_fused_rope_fp8 = use_fused_rope_fp8
        self.write_cache_store_impl = None
        self.marker_src = marker_src
        self.marker_dst = marker_dst
        n = int(attn_inputs.prefix_lengths_device.numel())
        seq_lens = (
            attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device
        ).to(torch.int32)
        bt = attn_inputs.kv_cache_kernel_block_id_device
        kv_offset = (
            torch.stack([bt * 2, bt * 2 + 1], dim=1).contiguous()
            if has_kv_cache_offset
            else None
        )
        self._cg = _MultiTokenMockCg(seq_lens, kv_offset, n)
        resolved_max_q = (
            max_q_len
            if max_q_len is not None
            else (
                int(attn_inputs.input_lengths_device.max().item())
                if (is_draft_extend_impl and n > 0)
                else None
            )
        )
        self.fmha_params = types.SimpleNamespace(
            block_tables=bt, max_q_len=resolved_max_q
        )
        self.rope_params = (
            types.SimpleNamespace(
                cu_seqlens=attn_inputs.cu_seqlens_device,
                cu_kv_seqlens=attn_inputs.cu_kv_seqlens_device,
                prefix_lengths_device=attn_inputs.prefix_lengths_device,
                padding_offset=torch.zeros(
                    int(attn_inputs.cu_seqlens_device[-1].item()),
                    dtype=torch.int32,
                    device=bt.device,
                ),
                position_ids=attn_inputs.combo_position_ids,
                kv_cache_offset=kv_offset,
            )
            if (need_rope and not use_fused_rope_fp8)
            else None
        )

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare_calls += 1
        self._cg.seq_lens.copy_(
            attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device
        )
        if self._cg.kv_cache_offset is not None:
            bt = attn_inputs.kv_cache_kernel_block_id_device
            self._cg.kv_cache_offset.copy_(torch.stack([bt * 2, bt * 2 + 1], dim=1))
        if self.marker_src is not None and self.marker_dst is not None:
            self.marker_dst.copy_(self.marker_src)


class _MultiTokenDummyModel:
    def __init__(
        self,
        hidden_dim: int,
        *,
        fmha_impl_factory,
        hybrid_tags: bool = False,
        use_request_lanes: bool = False,
        expose_mtp_target_getter: bool = False,
        pos_factor: int = 3,
        delay_ops=None,
        delay_marker: Optional[torch.Tensor] = None,
    ) -> None:
        self.hidden_size = hidden_dim
        self.fmha_impl_factory = fmha_impl_factory
        self.hybrid_tags = hybrid_tags
        self.use_request_lanes = use_request_lanes
        self.pos_factor = pos_factor
        self.delay_ops = delay_ops
        self.delay_marker = delay_marker
        self.created_cg_impls = []
        self.forward_calls = 0
        self.prepare_fmha_calls = 0
        self.target_getter_calls = 0
        if expose_mtp_target_getter:
            self.get_mtp_target_hidden_states = self._get_mtp_target_hidden_states

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return self.use_request_lanes

    def initialize(self, init_resources) -> bool:
        return True

    def _get_mtp_target_hidden_states(self, num_tokens: int):
        self.target_getter_calls += 1
        return torch.ones(
            (max(1, num_tokens), self.hidden_size), device="cuda", dtype=torch.bfloat16
        )

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        self.prepare_fmha_calls += 1
        attn = inputs.attention_inputs
        if isinstance(attn, dict):
            full_impl = self.fmha_impl_factory(attn["full"], inputs, is_cuda_graph)
            if is_cuda_graph and full_impl is not None:
                self.created_cg_impls.append(full_impl)
            return {"full": full_impl}
        impl = self.fmha_impl_factory(attn, inputs, is_cuda_graph)
        if is_cuda_graph and impl is not None:
            self.created_cg_impls.append(impl)
        return impl

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        self.forward_calls += 1
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        attn_map = inputs.attention_inputs
        if isinstance(attn_map, dict):
            full_attn, lin_attn, impl = (
                attn_map["full"],
                attn_map["linear"],
                fmha_impl["full"],
            )
        else:
            full_attn, lin_attn, impl = attn_map, None, fmha_impl

        cap_bs = int(full_attn.prefix_lengths_device.numel())
        assert full_attn.input_lengths_device.numel() == cap_bs
        base = (
            torch.arange(
                self.hidden_size, device=token_ids.device, dtype=torch.bfloat16
            )
            .unsqueeze(0)
            .expand(rows, self.hidden_size)
        )
        hidden = base + (token_ids.to(torch.bfloat16).unsqueeze(1) + 1.0) * 0.25
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            hidden = hidden + inputs.input_hiddens[:rows] * 0.125
        if (
            inputs.combo_position_ids is not None
            and inputs.combo_position_ids.numel() >= rows * self.pos_factor
        ):
            pos = (
                inputs.combo_position_ids[: rows * self.pos_factor]
                .reshape(rows, self.pos_factor)[:, 0]
                .to(torch.bfloat16)
            )
            hidden = hidden + pos.unsqueeze(1) * 0.03125
        if self.delay_ops is not None:
            da, db, diters = self.delay_ops
            for _ in range(diters):
                da = torch.mm(da, db)
            hidden = hidden + (da[0, 0] * 0.0).to(hidden.dtype)
            if self.delay_marker is not None:
                self.delay_marker.add_(1)

        req_sig = (
            full_attn.prefix_lengths_device.to(torch.float32) * 0.1
            + full_attn.input_lengths_device.to(torch.float32) * 0.05
            + impl._cg.seq_lens.to(torch.float32) * 0.02
            + full_attn.kv_cache_kernel_block_id_device[:, 0].to(torch.float32) * 0.03
            + full_attn.cu_kv_seqlens_device[1 : cap_bs + 1].to(torch.float32) * 0.005
        )
        if (
            not full_attn.is_draft_extend
            and full_attn.sequence_lengths_plus_1_device.numel() >= cap_bs
        ):
            req_sig = (
                req_sig
                + full_attn.sequence_lengths_plus_1_device[:cap_bs].to(torch.float32)
                * 0.04
            )
        if impl._cg.kv_cache_offset is not None:
            req_sig = (
                req_sig
                + impl._cg.kv_cache_offset[:, 0, 0].to(torch.float32) * 0.01
                + impl._cg.kv_cache_offset[:, 1, 0].to(torch.float32) * 0.015
            )
        if lin_attn is not None:
            req_sig = (
                req_sig
                + lin_attn.kv_cache_kernel_block_id_device[:, 0].to(torch.float32)
                * 0.07
            )
        cu_ends = full_attn.cu_seqlens_device[1:cap_bs]
        tok_ids = torch.arange(rows, device=token_ids.device, dtype=cu_ends.dtype)
        tok_req = (
            (tok_ids.unsqueeze(1) >= cu_ends.unsqueeze(0)).to(torch.int32).sum(dim=1)
        )
        hidden = hidden + req_sig[tok_req].to(torch.bfloat16).unsqueeze(1)
        return PyModelOutputs(hidden)


class PyWrappedModelInGraphMultiTokenTest(unittest.TestCase):
    def _verify_direct_replay_matches_eager(
        self,
        verify_graph,
        verify_eager,
        graph_model,
        *,
        bs: int,
        t_per_bs: int,
        pos_factor: int,
    ) -> None:
        tokens = torch.arange(10, 10 + bs * t_per_bs, device="cuda", dtype=torch.int32)
        in_lens = torch.full((bs,), t_per_bs, device="cuda", dtype=torch.int32)
        prefix = torch.arange(2, 2 + bs, device="cuda", dtype=torch.int32)
        empty_seq = torch.empty((0,), device="cuda", dtype=torch.int32)
        lm_idx = torch.arange(bs * t_per_bs, device="cuda", dtype=torch.int32)
        pos = torch.arange(
            1, 1 + bs * t_per_bs * pos_factor, device="cuda", dtype=torch.int32
        )
        bt_lin = torch.randint(0, 4, (bs, 2), device="cuda", dtype=torch.int32)
        bt_full = torch.randint(0, 4, (bs, 2), device="cuda", dtype=torch.int32)
        bt_both = torch.stack([bt_lin, bt_full], dim=0).contiguous()

        calls_before = sum(impl.prepare_calls for impl in graph_model.created_cg_impls)
        fwd_before = graph_model.forward_calls
        out_g = verify_graph.forward(
            tokens,
            in_lens,
            prefix,
            empty_seq,
            bt_both,
            lm_output_indexes=lm_idx,
            combo_position_ids=pos,
            is_target_verify=True,
            kv_cache_group_tags=["linear", "full"],
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in graph_model.created_cg_impls),
            calls_before,
        )
        self.assertEqual(graph_model.forward_calls, fwd_before)

        out_e = verify_eager.forward(
            tokens,
            in_lens,
            prefix,
            empty_seq,
            bt_both,
            lm_output_indexes=lm_idx,
            combo_position_ids=pos,
            is_target_verify=True,
            kv_cache_group_tags=["linear", "full"],
        )
        torch.cuda.synchronize()
        self.assertEqual(out_g["logits"].shape, out_e["logits"].shape)
        torch.testing.assert_close(
            out_g["logits"], out_e["logits"], rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            out_g["hidden_states"], out_e["hidden_states"], rtol=1e-3, atol=1e-3
        )

    def _assert_target_verify_fallbacks(
        self, fp8_graph, fp8_model, *, pos_factor: int, vocab_size: int
    ) -> None:
        tokens_fp8 = torch.tensor([5, 6, 7, 8], device="cuda", dtype=torch.int32)
        in_fp8 = torch.full((2,), 2, device="cuda", dtype=torch.int32)
        pfx_fp8 = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
        empty_seq = torch.empty((0,), device="cuda", dtype=torch.int32)
        lm_fp8 = torch.arange(4, device="cuda", dtype=torch.int32)
        pos_fp8 = torch.arange(1, 1 + 4 * pos_factor, device="cuda", dtype=torch.int32)
        bt_fp8 = torch.tensor([[1, 2], [2, 3]], device="cuda", dtype=torch.int32)

        calls_before = sum(impl.prepare_calls for impl in fp8_model.created_cg_impls)
        out_fp8 = fp8_graph.forward(
            tokens_fp8,
            in_fp8,
            pfx_fp8,
            empty_seq,
            bt_fp8,
            lm_output_indexes=lm_fp8,
            combo_position_ids=pos_fp8,
            is_target_verify=True,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in fp8_model.created_cg_impls), calls_before
        )
        self.assertEqual(out_fp8["logits"].shape, (4, vocab_size))

        fallback_kwargs_list = [
            {"warmup": True},
            {"is_fake_stream": True},
            {"pd_separation": True},
            {"skip_lm_head": True},
            {"need_all_logits": True},
            {"need_all_hidden_states": True},
            {"text_tokens_mask": torch.ones(4, device="cuda", dtype=torch.int32)},
        ]
        for extra_kw in fallback_kwargs_list:
            calls_before = sum(
                impl.prepare_calls for impl in fp8_model.created_cg_impls
            )
            fwd_before = fp8_model.forward_calls
            out_fb = fp8_graph.forward(
                tokens_fp8,
                in_fp8,
                pfx_fp8,
                empty_seq,
                bt_fp8,
                lm_output_indexes=lm_fp8,
                combo_position_ids=pos_fp8,
                is_target_verify=True,
                **extra_kw,
            )
            self.assertTrue(
                sum(impl.prepare_calls for impl in fp8_model.created_cg_impls)
                > calls_before
                or fp8_model.forward_calls > fwd_before,
                f"expected fallback for {extra_kw}",
            )
            if not extra_kw.get("skip_lm_head", False):
                self.assertTrue(torch.isfinite(out_fb["logits"]).all())

    def test_target_verify_zero_gil_direct_fast_path_dynamic_k_and_fallbacks(self):
        hidden_size = 16
        vocab_size = 8
        lm_head = (
            torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16)
            * 0.1
        )
        pos_factor = 3

        def _make_hybrid_bf16(attn, inputs, is_cg):
            return _MultiTokenFmhaImpl(
                attn,
                is_cg,
                has_kv_cache_offset=True,
                need_rope=True,
                use_fused_rope_fp8=False,
            )

        def _make_fp8(attn, inputs, is_cg):
            return _MultiTokenFmhaImpl(
                attn,
                is_cg,
                has_kv_cache_offset=False,
                need_rope=True,
                use_fused_rope_fp8=True,
            )

        graph_model = _MultiTokenDummyModel(
            hidden_size,
            fmha_impl_factory=_make_hybrid_bf16,
            hybrid_tags=True,
            expose_mtp_target_getter=False,
        )
        eager_model = _MultiTokenDummyModel(
            hidden_size,
            fmha_impl_factory=_make_hybrid_bf16,
            hybrid_tags=True,
            expose_mtp_target_getter=False,
        )
        verify_graph = PyWrappedModelHarness(
            graph_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=3,
            decode_capture_batch_sizes=[1, 2, 4],
            position_id_len_factor=pos_factor,
            decode_capture_seq_len_buckets=[8],
            dynamic_k_schedule="1:3,4:2",
            use_hybrid_tags=True,
        )
        verify_eager = PyWrappedModelHarness(
            eager_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=3,
            position_id_len_factor=pos_factor,
            use_hybrid_tags=True,
        )

        self.assertTrue(verify_graph.supports_direct_target_verify_replay(1, 4))
        self.assertTrue(verify_graph.supports_direct_target_verify_replay(2, 3))
        self.assertTrue(verify_graph.supports_direct_target_verify_replay(3, 3))
        self.assertFalse(verify_graph.supports_direct_target_verify_replay(2, 2))
        self.assertIsNone(verify_graph.get_mtp_target_hidden_states(2))
        self.assertIsNone(verify_graph.get_mtp_last_hidden_states(2))

        for bs, t_per_bs in [(1, 4), (3, 3)]:
            self._verify_direct_replay_matches_eager(
                verify_graph,
                verify_eager,
                graph_model,
                bs=bs,
                t_per_bs=t_per_bs,
                pos_factor=pos_factor,
            )

        fp8_model = _MultiTokenDummyModel(
            hidden_size, fmha_impl_factory=_make_fp8, expose_mtp_target_getter=True
        )
        fp8_graph = PyWrappedModelHarness(
            fp8_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=0,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=1,
            decode_capture_batch_sizes=[2],
            position_id_len_factor=pos_factor,
            decode_capture_seq_len_buckets=[8],
        )
        self.assertEqual(
            fp8_graph.get_mtp_target_hidden_states(2).shape, (2, hidden_size)
        )
        self.assertEqual(fp8_model.target_getter_calls, 1)
        self._assert_target_verify_fallbacks(
            fp8_graph, fp8_model, pos_factor=pos_factor, vocab_size=vocab_size
        )

        no_lm_graph = PyWrappedModelHarness(
            _MultiTokenDummyModel(hidden_size, fmha_impl_factory=_make_fp8),
            torch.empty(0, device="cuda", dtype=torch.bfloat16),
            hidden_size=hidden_size,
            model_id=0,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=1,
            decode_capture_batch_sizes=[2],
            position_id_len_factor=pos_factor,
            decode_capture_seq_len_buckets=[8],
        )
        self.assertFalse(no_lm_graph.supports_direct_target_verify_replay(2, 2))

    def _run_draft_prefill_mode(
        self, lm_head, *, use_lanes: bool, has_kv_off: bool
    ) -> None:
        hidden_size = 16
        vocab_size = 8
        pos_factor = 3

        def _factory(attn, _inputs, _is_cg):
            return _MultiTokenFmhaImpl(
                attn,
                _is_cg,
                has_kv_cache_offset=has_kv_off,
                need_rope=has_kv_off,
                use_fused_rope_fp8=not has_kv_off,
                is_draft_extend_impl=True,
            )

        graph_model = _MultiTokenDummyModel(
            hidden_size, fmha_impl_factory=_factory, use_request_lanes=use_lanes
        )
        eager_model = _MultiTokenDummyModel(
            hidden_size, fmha_impl_factory=_factory, use_request_lanes=use_lanes
        )
        draft_graph = PyWrappedModelHarness(
            graph_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=True,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=2,
            decode_capture_batch_sizes=[1, 3],
            position_id_len_factor=pos_factor,
            prefill_capture_seq_lens=[3, 9],
        )
        draft_eager = PyWrappedModelHarness(
            eager_model,
            lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=2,
            position_id_len_factor=pos_factor,
        )

        self.assertTrue(draft_graph.supports_direct_draft_prefill_replay(1, 3))
        self.assertTrue(draft_graph.supports_direct_draft_prefill_replay(2, 3))
        self.assertTrue(draft_graph.supports_direct_draft_prefill_replay(4, 3))
        self.assertFalse(draft_graph.supports_direct_draft_prefill_replay(5, 3))
        self.assertFalse(draft_graph.supports_direct_draft_prefill_replay(1, 2))

        bs, t_per_bs = 2, 3
        tokens = torch.tensor([1, 2, 3, 4, 5, 6], device="cuda", dtype=torch.int32)
        in_lens = torch.full((bs,), t_per_bs, device="cuda", dtype=torch.int32)
        pfx = torch.tensor([4, 1], device="cuda", dtype=torch.int32)
        empty_seq = torch.empty((0,), device="cuda", dtype=torch.int32)
        lm_idx = torch.tensor([1, 5], device="cuda", dtype=torch.int32)
        hiddens = (
            torch.randn(bs * t_per_bs, hidden_size, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        pos = torch.arange(
            1, 1 + bs * t_per_bs * pos_factor, device="cuda", dtype=torch.int32
        )
        bt = torch.tensor([[1, 2], [3, 0]], device="cuda", dtype=torch.int32)

        calls_before = sum(impl.prepare_calls for impl in graph_model.created_cg_impls)
        fwd_before = graph_model.forward_calls
        out_g = draft_graph.forward(
            tokens,
            in_lens,
            pfx,
            empty_seq,
            bt,
            lm_output_indexes=lm_idx,
            last_hidden_states=hiddens,
            combo_position_ids=pos,
            is_draft_extend=True,
        )
        self.assertEqual(
            sum(impl.prepare_calls for impl in graph_model.created_cg_impls),
            calls_before,
        )
        self.assertEqual(graph_model.forward_calls, fwd_before)

        out_e = draft_eager.forward(
            tokens,
            in_lens,
            pfx,
            empty_seq,
            bt,
            lm_output_indexes=lm_idx,
            last_hidden_states=hiddens,
            combo_position_ids=pos,
            is_draft_extend=True,
        )
        torch.cuda.synchronize()
        self.assertEqual(out_g["logits"].shape, (bs, vocab_size))
        self.assertEqual(out_g["all_hidden_states"].shape, (bs * t_per_bs, hidden_size))
        torch.testing.assert_close(
            out_g["logits"], out_e["logits"], rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            out_g["hidden_states"], out_e["hidden_states"], rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            out_g["all_hidden_states"], out_e["all_hidden_states"], rtol=1e-3, atol=1e-3
        )

        for label, override in [
            (
                "compact_cpu_in_lens",
                {
                    "in_lens": torch.tensor([2, 3], dtype=torch.int32),
                    "tokens": torch.tensor(
                        [1, 2, 4, 5, 6], device="cuda", dtype=torch.int32
                    ),
                    "hiddens": hiddens[:5],
                    "pos": pos[: 5 * pos_factor],
                    "lm_idx": torch.tensor([1, 4], device="cuda", dtype=torch.int32),
                },
            ),
            ("warmup", {"extra": {"warmup": True}}),
            ("pd_separation", {"extra": {"pd_separation": True}}),
            ("need_all_logits", {"extra": {"need_all_logits": True}}),
        ]:
            calls_before = sum(
                impl.prepare_calls for impl in graph_model.created_cg_impls
            )
            fwd_before = graph_model.forward_calls
            out_fb = draft_graph.forward(
                override.get("tokens", tokens),
                override.get("in_lens", in_lens),
                pfx,
                empty_seq,
                bt,
                lm_output_indexes=override.get("lm_idx", lm_idx),
                last_hidden_states=override.get("hiddens", hiddens),
                combo_position_ids=override.get("pos", pos),
                is_draft_extend=True,
                **override.get("extra", {}),
            )
            self.assertTrue(
                sum(impl.prepare_calls for impl in graph_model.created_cg_impls)
                > calls_before
                or graph_model.forward_calls > fwd_before,
                f"expected fallback for {label}",
            )
            self.assertTrue(torch.isfinite(out_fb["logits"]).all())

    def test_draft_prefill_zero_gil_direct_fast_path_and_fallbacks(self):
        lm_head = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16) * 0.1
        for use_lanes, has_kv_off in [(True, True), (False, False)]:
            self._run_draft_prefill_mode(
                lm_head, use_lanes=use_lanes, has_kv_off=has_kv_off
            )

    def _calibrate_slow_iters(self):
        a = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        for _ in range(4):
            a = torch.mm(a, b)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 0
        elapsed = 0.0
        while elapsed < 0.08 and iters < 256:
            for _ in range(4):
                a = torch.mm(a, b)
                iters += 1
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        return a, b, max(4, min(512, int(iters * (0.20 / max(elapsed, 0.01)))))

    def test_async_prepare_skips_cpu_forward_event_sync_when_no_host_mirrors(self):
        hidden_size = 16
        lm_head = torch.randn(8, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
        marker_src = torch.zeros((1,), device="cuda", dtype=torch.int32)
        marker_dst = torch.zeros((1,), device="cuda", dtype=torch.int32)
        a, b, slow_iters = self._calibrate_slow_iters()

        def _make_order_harness(*, host_mirrors: bool):
            def _factory(attn, _inputs, _is_cg):
                return _MultiTokenFmhaImpl(
                    attn,
                    _is_cg,
                    host_mirrors=host_mirrors,
                    marker_src=marker_src,
                    marker_dst=marker_dst,
                )

            return PyWrappedModelHarness(
                _MultiTokenDummyModel(
                    hidden_size,
                    fmha_impl_factory=_factory,
                    delay_ops=(a, b, slow_iters),
                    delay_marker=marker_src,
                ),
                lm_head,
                hidden_size=hidden_size,
                model_id=0,
                enable_cuda_graph=True,
                sp_gen_num_per_cycle=1,
                decode_capture_batch_sizes=[2],
                decode_capture_seq_len_buckets=[8],
            )

        hostless_harness = _make_order_harness(host_mirrors=False)
        blocking_harness = _make_order_harness(host_mirrors=True)

        tokens = torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.int32)
        in_lens = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
        pfx = torch.tensor([1, 1], device="cuda", dtype=torch.int32)
        empty_seq = torch.empty((0,), device="cuda", dtype=torch.int32)
        lm_idx = torch.arange(4, device="cuda", dtype=torch.int32)
        bt = torch.tensor([[1, 2], [2, 3]], device="cuda", dtype=torch.int32)
        s_fwd = torch.cuda.Stream()
        s_prep = torch.cuda.Stream()

        for harness, expected_marker, expect_blocking in [
            (hostless_harness, 42, False),
            (blocking_harness, 99, True),
        ]:
            marker_src.fill_(expected_marker - 1)
            marker_dst.zero_()
            torch.cuda.synchronize()
            with torch.cuda.stream(s_fwd):
                harness.forward(
                    tokens,
                    in_lens,
                    pfx,
                    empty_seq,
                    bt,
                    lm_output_indexes=lm_idx,
                    is_target_verify=True,
                    allow_borrowed_graph_logits=True,
                )
            self.assertFalse(s_fwd.query())

            with torch.cuda.stream(s_prep):
                harness.prepare_attention_inputs(
                    tokens,
                    in_lens,
                    pfx,
                    empty_seq,
                    bt,
                    lm_output_indexes=lm_idx,
                    is_target_verify=True,
                    skip_forward_event_sync=False,
                )
            self.assertEqual(s_fwd.query(), expect_blocking)
            s_prep.synchronize()
            self.assertEqual(int(marker_dst.item()), expected_marker)
            s_fwd.synchronize()


def _tp2_in_graph_lm_head_worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
        timeout=datetime.timedelta(seconds=90),
    )
    collective_torch = types.ModuleType(
        "rtp_llm.models_py.distributed.collective_torch"
    )
    collective_torch.Group = types.SimpleNamespace(STAGE=0)
    collective_torch.barrier = lambda _group=None: dist.barrier()
    sys.modules["rtp_llm.models_py.distributed"].collective_torch = collective_torch
    sys.modules["rtp_llm.models_py.distributed.collective_torch"] = collective_torch

    gather_calls = [0]

    def unexpected(*_args):
        raise AssertionError("unexpected non-allgather collective during LM head test")

    def gather(recv, mode, send, inplace):
        assert mode == 0 and len(recv) == 1
        gather_calls[0] += 1
        dest = recv[0].view(-1)
        if inplace:
            assert not send
            size = dest.numel() // 2
            local = dest[rank * size : (rank + 1) * size].clone()
            dist.all_gather_into_tensor(dest, local)
        else:
            assert len(send) == 1
            dist.all_gather_into_tensor(dest, send[0].reshape(-1))

    _ext.register_comm_ops(unexpected, unexpected, gather, unexpected, unexpected)
    dist.barrier()
    eager_harness = None
    graph_harness = None
    eager_draft_harness = None
    graph_draft_harness = None
    try:
        hidden_size = 16
        output_vocab_size = 61
        output_vocab_padded_size = 64
        torch.manual_seed(2026)
        full_lm_head = (
            torch.randn(
                (output_vocab_padded_size, hidden_size),
                device="cpu",
                dtype=torch.bfloat16,
            )
            * 0.1
        ).cuda(rank)
        shard = full_lm_head[rank * 32 : (rank + 1) * 32].contiguous()

        # 1) Sharded target decode & verify in-graph lm_head at tp_size=2:
        # verify enable_distributed_argmax=False skips in-graph argmax/AllGather
        # while enable_distributed_argmax=True supports prefer_distributed_argmax=True.
        for sp_gen, is_tv in ((0, False), (2, True)):
            tokens_per_req = sp_gen + 1
            eager_model = _DummyTokenModel(hidden_size)
            graph_model = _DummyTokenModel(hidden_size)
            eager_harness = PyWrappedModelHarness(
                eager_model,
                shard,
                hidden_size=hidden_size,
                model_id=0,
                is_prefill_cuda_graph=False,
                enable_cuda_graph=False,
                sp_gen_num_per_cycle=sp_gen,
                decode_capture_batch_sizes=[1],
                decode_capture_seq_len_buckets=[8],
                tp_size=2,
                tp_rank=rank,
                vocab_size=output_vocab_padded_size,
                output_vocab_size=output_vocab_size,
                output_vocab_padded_size=output_vocab_padded_size,
                lm_head_replicated=False,
                enable_distributed_argmax=False,
            )
            gather_calls[0] = 0
            graph_harness = PyWrappedModelHarness(
                graph_model,
                shard,
                hidden_size=hidden_size,
                model_id=0,
                is_prefill_cuda_graph=False,
                enable_cuda_graph=True,
                sp_gen_num_per_cycle=sp_gen,
                decode_capture_batch_sizes=[1],
                decode_capture_seq_len_buckets=[8],
                tp_size=2,
                tp_rank=rank,
                vocab_size=output_vocab_padded_size,
                output_vocab_size=output_vocab_size,
                output_vocab_padded_size=output_vocab_padded_size,
                lm_head_replicated=False,
                enable_distributed_argmax=False,
            )
            assert gather_calls[0] > 0
            for step in range(2):
                combo_tokens = torch.tensor(
                    [step * 3 + i for i in range(tokens_per_req)],
                    device="cuda",
                    dtype=torch.int32,
                )
                in_lens = (
                    torch.tensor([tokens_per_req], device="cuda", dtype=torch.int32)
                    if is_tv
                    else torch.tensor([1], device="cuda", dtype=torch.int32)
                )
                pfx = (
                    torch.tensor([4 + step], device="cuda", dtype=torch.int32)
                    if is_tv
                    else torch.empty(0, device="cuda", dtype=torch.int32)
                )
                seq = (
                    torch.empty(0, device="cuda", dtype=torch.int32)
                    if is_tv
                    else torch.tensor([4 + step], device="cuda", dtype=torch.int32)
                )
                bt = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
                lm_idx = torch.arange(tokens_per_req, device="cuda", dtype=torch.int32)

                gather_calls[0] = 0
                got = graph_harness.forward(
                    combo_tokens,
                    in_lens,
                    pfx,
                    seq,
                    bt,
                    lm_output_indexes=lm_idx,
                    is_target_verify=is_tv,
                    prefer_distributed_argmax=True,
                )
                assert gather_calls[0] == 0
                assert got["token_ids"] is None
                ref = eager_harness.forward(
                    combo_tokens,
                    in_lens,
                    pfx,
                    seq,
                    bt,
                    lm_output_indexes=lm_idx,
                    is_target_verify=is_tv,
                )
                assert gather_calls[0] == 1
                assert got["logits"].shape == (tokens_per_req, output_vocab_size)
                torch.testing.assert_close(
                    got["logits"], ref["logits"], rtol=1e-3, atol=1e-3
                )
            graph_harness = None
            eager_harness = None
            gc.collect()
            torch.cuda.synchronize()

            # Distributed argmax enabled path (MTP mode).
            dist_eager_model = _DummyTokenModel(hidden_size)
            dist_graph_model = _DummyTokenModel(hidden_size)
            eager_harness = PyWrappedModelHarness(
                dist_eager_model,
                shard,
                hidden_size=hidden_size,
                model_id=0,
                is_prefill_cuda_graph=False,
                enable_cuda_graph=False,
                sp_gen_num_per_cycle=sp_gen,
                decode_capture_batch_sizes=[1],
                decode_capture_seq_len_buckets=[8],
                tp_size=2,
                tp_rank=rank,
                vocab_size=output_vocab_padded_size,
                output_vocab_size=output_vocab_size,
                output_vocab_padded_size=output_vocab_padded_size,
                lm_head_replicated=False,
                enable_distributed_argmax=True,
            )
            gather_calls[0] = 0
            graph_harness = PyWrappedModelHarness(
                dist_graph_model,
                shard,
                hidden_size=hidden_size,
                model_id=0,
                is_prefill_cuda_graph=False,
                enable_cuda_graph=True,
                sp_gen_num_per_cycle=sp_gen,
                decode_capture_batch_sizes=[1],
                decode_capture_seq_len_buckets=[8],
                tp_size=2,
                tp_rank=rank,
                vocab_size=output_vocab_padded_size,
                output_vocab_size=output_vocab_size,
                output_vocab_padded_size=output_vocab_padded_size,
                lm_head_replicated=False,
                enable_distributed_argmax=True,
            )
            assert gather_calls[0] > 0
            combo_tokens = torch.tensor(
                [7 + i for i in range(tokens_per_req)],
                device="cuda",
                dtype=torch.int32,
            )
            in_lens = (
                torch.tensor([tokens_per_req], device="cuda", dtype=torch.int32)
                if is_tv
                else torch.tensor([1], device="cuda", dtype=torch.int32)
            )
            pfx = (
                torch.tensor([5], device="cuda", dtype=torch.int32)
                if is_tv
                else torch.empty(0, device="cuda", dtype=torch.int32)
            )
            seq = (
                torch.empty(0, device="cuda", dtype=torch.int32)
                if is_tv
                else torch.tensor([5], device="cuda", dtype=torch.int32)
            )
            bt = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
            lm_idx = torch.arange(tokens_per_req, device="cuda", dtype=torch.int32)
            gather_calls[0] = 0
            got_dist = graph_harness.forward(
                combo_tokens,
                in_lens,
                pfx,
                seq,
                bt,
                lm_output_indexes=lm_idx,
                is_target_verify=is_tv,
                prefer_distributed_argmax=True,
            )
            assert gather_calls[0] == 0
            assert got_dist["token_ids"] is not None
            ref_dist = eager_harness.forward(
                combo_tokens,
                in_lens,
                pfx,
                seq,
                bt,
                lm_output_indexes=lm_idx,
                is_target_verify=is_tv,
                prefer_distributed_argmax=False,
            )
            assert gather_calls[0] == 1
            expected_ids = (
                ref_dist["logits"].argmax(dim=-1, keepdim=True).to(torch.int32)
            )
            assert torch.equal(got_dist["token_ids"], expected_ids)
            graph_harness = None
            eager_harness = None
            gc.collect()
            torch.cuda.synchronize()

        # 2) Pruned replicated draft lm_head + E3 multi-step draft graph at tp_size=2
        # runs all K draft steps with zero vocab all-gather.
        draft_vocab = 32
        torch.manual_seed(3031)
        draft_lm_head = (
            torch.randn((draft_vocab, hidden_size), device="cpu", dtype=torch.bfloat16)
            * 0.5
        ).cuda(rank)
        d2t_map = torch.arange(draft_vocab, device="cuda", dtype=torch.int64) * 7 + 11

        def _fusable_factory(inputs, is_cg: bool):
            if inputs.attention_inputs.is_prefill:
                return None
            return _CgFusableDecodeFmhaImpl(
                inputs.attention_inputs.sequence_lengths_plus_1_device,
                is_cg,
                use_rope_params_binding=True,
            )

        draft_eager = _DummyTokenModel(hidden_size, fmha_impl_factory=_fusable_factory)
        draft_graph = _DummyTokenModel(hidden_size, fmha_impl_factory=_fusable_factory)
        eager_draft_harness = PyWrappedModelHarness(
            draft_eager,
            draft_lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=False,
            sp_gen_num_per_cycle=4,
            decode_capture_batch_sizes=[1],
            decode_capture_seq_len_buckets=[8],
            tp_size=2,
            tp_rank=rank,
            vocab_size=draft_vocab,
            lm_head_replicated=True,
        )
        gather_calls[0] = 0
        graph_draft_harness = PyWrappedModelHarness(
            draft_graph,
            draft_lm_head,
            hidden_size=hidden_size,
            model_id=1,
            is_prefill_cuda_graph=False,
            enable_cuda_graph=True,
            sp_gen_num_per_cycle=4,
            decode_capture_batch_sizes=[1],
            decode_capture_seq_len_buckets=[8],
            tp_size=2,
            tp_rank=rank,
            vocab_size=draft_vocab,
            lm_head_replicated=True,
        )
        graph_draft_harness.init_multi_step_draft_decode_graphs([3], d2t_map)
        assert gather_calls[0] == 0
        assert graph_draft_harness.supports_direct_multi_step_draft_decode(1, 3)

        step0_token = torch.tensor([5], device="cuda", dtype=torch.int32)
        step0_in_len = torch.tensor([1], device="cuda", dtype=torch.int32)
        step0_pfx = torch.empty(0, device="cuda", dtype=torch.int32)
        step0_seq = torch.tensor([3], device="cuda", dtype=torch.int32)
        step0_bt = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
        torch.manual_seed(4041)
        step0_hidden = torch.randn(
            (1, hidden_size), device="cpu", dtype=torch.bfloat16
        ).cuda(rank)

        # Compute step-by-step eager reference for 3 draft steps.
        expected_steps = []
        cur_tok = step0_token.clone()
        cur_hid = step0_hidden.clone()
        cur_seq = step0_seq.clone()
        for _ in range(3):
            out = eager_draft_harness.forward(
                cur_tok,
                step0_in_len,
                step0_pfx,
                cur_seq,
                step0_bt,
                last_hidden_states=cur_hid,
            )
            draft_id = out["logits"].argmax(dim=-1)
            target_tok = d2t_map[draft_id].to(torch.int32)
            expected_steps.append(target_tok)
            cur_tok = target_tok
            cur_hid = out["hidden_states"].to(torch.bfloat16)
            cur_seq = cur_seq + 1
        expected_multi = torch.stack(expected_steps, dim=0)

        gather_calls[0] = 0
        fused_tokens = graph_draft_harness.try_forward_multi_step_draft_decode(
            step0_token,
            step0_in_len,
            step0_pfx,
            step0_seq,
            step0_bt,
            last_hidden_states=step0_hidden,
            k_steps=3,
        )
        assert gather_calls[0] == 0
        assert fused_tokens is not None
        assert torch.equal(fused_tokens, expected_multi)

        graph_draft_harness = None
        eager_draft_harness = None
        dist.barrier()
    finally:
        # Release captured CUDA graphs and cyclic pybind11 harness references
        # before dist.destroy_process_group() so ncclCommDestroy does not block
        # on graph-retained NCCL handles in CUDA 13 / PyTorch 2.11.
        graph_harness = None
        eager_harness = None
        graph_draft_harness = None
        eager_draft_harness = None
        _ext.clear_comm_ops()
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()


class PyWrappedModelInGraphLmHeadTpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise unittest.SkipTest("requires two CUDA devices")

    def test_tp2_in_graph_target_and_replicated_multi_step_draft_graph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            ctx = mp.get_context("spawn")
            processes = [
                ctx.Process(
                    target=_tp2_in_graph_lm_head_worker, args=(rank, rendezvous)
                )
                for rank in range(2)
            ]
            exitcodes = []
            try:
                for proc in processes:
                    proc.start()
                deadline = time.monotonic() + 180.0
                for proc in processes:
                    proc.join(timeout=max(0.0, deadline - time.monotonic()))
                exitcodes = [proc.exitcode for proc in processes]
            finally:
                for proc in processes:
                    if proc.is_alive():
                        proc.terminate()
                for proc in processes:
                    proc.join(timeout=5)
                for proc in processes:
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)
            self.assertEqual(exitcodes, [0, 0])


if __name__ == "__main__":
    unittest.main()
