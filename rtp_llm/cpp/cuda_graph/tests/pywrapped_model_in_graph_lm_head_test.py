import importlib
import sys
import types
import unittest
from typing import Optional

import torch


def _install_isolated_graph_capture_stubs() -> None:
    try:
        importlib.import_module("rtp_llm.models_py.distributed.all_reduce")
        importlib.import_module("rtp_llm.models_py.distributed.rocm_rccl")
        return
    except ImportError:
        pass
    models_py = importlib.import_module("rtp_llm.models_py")
    distributed = sys.modules.get("rtp_llm.models_py.distributed")
    if distributed is None:
        distributed = types.ModuleType("rtp_llm.models_py.distributed")
        distributed.__path__ = []
        models_py.distributed = distributed
        sys.modules["rtp_llm.models_py.distributed"] = distributed
    collectives = types.ModuleType("rtp_llm.models_py.distributed.all_reduce")
    collectives.begin_graph_capture = lambda: None
    collectives.end_graph_capture = lambda: None
    collectives.abort_graph_capture = lambda: None
    rocm_rccl = types.ModuleType("rtp_llm.models_py.distributed.rocm_rccl")
    rocm_rccl.set_graph_capture_nccl_comm = lambda *_args: None
    rocm_rccl.enter_graph_capture_mode = lambda *_args: None
    rocm_rccl.exit_graph_capture_mode = lambda: None
    rocm_rccl.finish_hipgraph_capture_session = lambda: None
    distributed.all_reduce = collectives
    distributed.rocm_rccl = rocm_rccl
    sys.modules["rtp_llm.models_py.distributed.all_reduce"] = collectives
    sys.modules["rtp_llm.models_py.distributed.rocm_rccl"] = rocm_rccl


_install_isolated_graph_capture_stubs()

_ext = importlib.import_module("rtp_llm.cpp.cuda_graph.tests.libth_pywrapped_in_graph_lm_head_test")
_compute_ops = importlib.import_module("rtp_llm.ops.compute_ops")
_lm_head_mod = importlib.import_module("rtp_llm.models_py.modules.base.common.lm_head")
LmHeadModule = _lm_head_mod.LmHeadModule
PyDirectGraphReplaySpec = _compute_ops.PyDirectGraphReplaySpec
PyModelOutputs = _compute_ops.PyModelOutputs
PyWrappedModelHarness = _ext.PyWrappedModelHarness


class _HeadMixin:
    lm_head = None

    def initialize(self, init_resources) -> bool:
        if init_resources.lm_head_init_params is not None:
            self.lm_head = LmHeadModule.from_init_params(init_resources.lm_head_init_params)
        return True

    def forward_with_head(
        self, inputs, fmha_impl=None, *, out_logits=None, select_lm_output=False,
        emit_bf16=None, use_distributed_argmax=False, compute_top1_token=False, apply_d2t=False,
    ) -> PyModelOutputs:
        outputs = self.forward(inputs, fmha_impl)
        if self.lm_head is None:
            return outputs
        hidden = outputs.hidden_states
        head_input = torch.index_select(hidden, 0, inputs.lm_output_indexes.to(torch.long)) if select_lm_output else hidden
        logits, token_ids, logits_are_sharded = self.lm_head.forward(
            head_input, out_logits=out_logits, emit_bf16=emit_bf16,
            use_distributed_argmax=use_distributed_argmax, compute_top1_token=compute_top1_token, apply_d2t=apply_d2t,
        )
        outputs.logits = logits
        if select_lm_output:
            outputs.selected_hidden_states = head_input
        if token_ids is not None:
            outputs.token_ids = token_ids
        outputs.logits_are_sharded = logits_are_sharded
        return outputs


class _CgFusableDecodeFmhaImpl:
    requires_host_mirrors = False

    def __init__(self, seq_lens_plus_1: torch.Tensor, is_cuda_graph: bool, *, has_kv_cache_offset: bool = False, use_rope_params_binding: bool = False) -> None:
        self.prepare_calls = 0
        self.is_cuda_graph = is_cuda_graph
        n = int(seq_lens_plus_1.numel())
        self.need_rope_kv_cache = True
        self.write_cache_store_impl = None
        cg_seq_lens = seq_lens_plus_1.clone() if is_cuda_graph else seq_lens_plus_1
        kv_offset = torch.zeros((n,), dtype=torch.int32, device=seq_lens_plus_1.device) if has_kv_cache_offset else None
        self._cg = types.SimpleNamespace(seq_lens=cg_seq_lens, kv_cache_offset=kv_offset, N=n)
        self._rope_seq_lens_buf = torch.clamp(seq_lens_plus_1 - 1, min=0)
        if use_rope_params_binding:
            self._fused_decode_seq_lens = None
            self.rope_params = types.SimpleNamespace(sequence_lengths=self._rope_seq_lens_buf)
        else:
            self.rope_params = None
            self._fused_decode_seq_lens = self._rope_seq_lens_buf

    def _get_fusable_rope_seq_lens_buffer(self):
        return self._rope_seq_lens_buf

    def direct_graph_replay_spec(self, attn_inputs=None, *, is_draft_extend: bool = False, position_id_len_factor: int = 0):
        if self._cg.kv_cache_offset is not None:
            return None
        return PyDirectGraphReplaySpec(is_decode=True, cg_n=self._cg.N, fmha_seq_lens=self._cg.seq_lens, rope_seq_lens=self._rope_seq_lens_buf)

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare_calls += 1
        src = attn_inputs.sequence_lengths_plus_1_device
        self._cg.seq_lens.copy_(src)
        self._rope_seq_lens_buf.copy_(torch.clamp(src - 1, min=0))


class _DummyTokenModel(_HeadMixin):
    def __init__(self, hidden_size: int, position_id_len_factor: int = 0, fmha_impl_factory=None):
        self.hidden_size = hidden_size
        self.position_id_len_factor = position_id_len_factor
        self.fmha_impl_factory = fmha_impl_factory
        self.created_cg_impls = []
        self.forward_calls = 0

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return False

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        impl = self.fmha_impl_factory(inputs, is_cuda_graph) if self.fmha_impl_factory is not None else None
        if is_cuda_graph and impl is not None:
            self.created_cg_impls.append(impl)
        return impl

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        self.forward_calls += 1
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        base = torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.bfloat16).unsqueeze(0).expand(rows, self.hidden_size)
        hidden = base + (token_ids.to(torch.bfloat16).unsqueeze(1) + 1.0) * 0.25
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            hidden = hidden + inputs.input_hiddens
        if fmha_impl is not None:
            hidden = hidden + fmha_impl._cg.seq_lens[:rows].to(torch.bfloat16).unsqueeze(1) * 0.125
            rope_sl = fmha_impl._fused_decode_seq_lens if fmha_impl._fused_decode_seq_lens is not None else fmha_impl.rope_params.sequence_lengths
            hidden = hidden + rope_sl[:rows].to(torch.bfloat16).unsqueeze(1) * 0.0625
        if self.position_id_len_factor > 0 and inputs.combo_position_ids is not None and inputs.combo_position_ids.numel() > 0:
            pos_sum = inputs.combo_position_ids[: rows * self.position_id_len_factor].reshape(rows, self.position_id_len_factor).sum(dim=1, keepdim=True).to(torch.bfloat16)
            hidden = hidden + pos_sum * 0.0625
        return PyModelOutputs(hidden)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PyWrappedModelInGraphLmHeadTest(unittest.TestCase):
    def test_decode_continuation_zero_gil_direct_fusable_fmha(self) -> None:
        torch.manual_seed(7)
        hidden_size, vocab_size, pos_factor = 16, 32, 3
        lm_head = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.1
        for use_rope_params_binding, bs in ((False, 3), (False, 4), (True, 3)):
            with self.subTest(use_rope_params_binding=use_rope_params_binding, bs=bs):
                factory = lambda inputs, is_cg, bind_rp=use_rope_params_binding: _CgFusableDecodeFmhaImpl(
                    inputs.attention_inputs.sequence_lengths_plus_1_device, is_cg, use_rope_params_binding=bind_rp
                )
                eager_model = _DummyTokenModel(hidden_size, pos_factor, factory)
                graph_model = _DummyTokenModel(hidden_size, pos_factor, factory)
                eager = PyWrappedModelHarness(eager_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=False, sp_gen_num_per_cycle=4, position_id_len_factor=pos_factor)
                graph = PyWrappedModelHarness(graph_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=True, sp_gen_num_per_cycle=4, decode_capture_batch_sizes=[2, 4], position_id_len_factor=pos_factor)
                self.assertEqual(eager_model.lm_head.max_graph_logits_rows, 0)
                self.assertGreater(graph_model.lm_head.max_graph_logits_rows, 0)
                self.assertFalse(
                    graph_model.lm_head.lm_head_replicated
                    or graph_model.lm_head.emit_bf16_logits
                    or graph_model.lm_head.emit_bf16_target_verify_logits
                    or graph_model.lm_head.enable_distributed_argmax
                )

                in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
                prefix = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.zeros((bs, 2), dtype=torch.int32, device="cuda")
                empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
                host_seq0 = torch.full((bs,), 5, dtype=torch.int32).pin_memory()
                tokens0 = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
                hiddens0 = torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.2
                pos0 = torch.arange(bs * pos_factor, dtype=torch.int32, device="cuda")

                ref0 = eager.forward(tokens0, in_len, prefix, host_seq0, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
                got0 = graph.forward(tokens0, in_len, prefix, host_seq0, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0, release_buffers=False)
                self.assertTrue(graph.has_valid_decode_continuation())
                self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1)
                torch.cuda.synchronize()
                torch.testing.assert_close(got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(got0["hidden_states"], ref0["hidden_states"])

                prev_hidden = got0["hidden_states"]
                for step in (1, 2):
                    seq_cuda = torch.full((bs,), 5 + step, dtype=torch.int32, device="cuda")
                    ref = eager.forward(tokens0 + step, in_len, prefix, seq_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=prev_hidden, combo_position_ids=pos0 + step)
                    got = graph.forward(tokens0 + step, in_len, prefix, seq_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=prev_hidden, combo_position_ids=pos0 + step, release_buffers=False, allow_decode_continuation=True)
                    self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1)
                    self.assertTrue(graph.has_valid_decode_continuation())
                    torch.cuda.synchronize()
                    torch.testing.assert_close(got["logits"], ref["logits"], rtol=1e-3, atol=1e-3)
                    torch.testing.assert_close(got["hidden_states"], ref["hidden_states"])
                    prev_hidden = got["hidden_states"]

                active = [impl for impl in graph_model.created_cg_impls if impl.prepare_calls > 0]
                self.assertEqual(len(active), 1)
                if bs < 4:
                    self.assertTrue(torch.equal(active[0]._cg.seq_lens[bs:].cpu(), torch.ones((4 - bs,), dtype=torch.int32)))
                    self.assertTrue(torch.equal(active[0]._rope_seq_lens_buf[bs:].cpu(), torch.zeros((4 - bs,), dtype=torch.int32)))

    def test_decode_step0_zero_gil_direct_fast_path_and_fallbacks(self) -> None:
        torch.manual_seed(23)
        hidden_size, vocab_size, pos_factor = 16, 32, 3
        lm_head = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.1
        captured_bt_by_impl = {}

        def _factory(inputs, is_cg):
            impl = _CgFusableDecodeFmhaImpl(inputs.attention_inputs.sequence_lengths_plus_1_device, is_cg)
            if is_cg:
                captured_bt_by_impl[id(impl)] = inputs.attention_inputs.kv_cache_kernel_block_id_device
            return impl

        eager_model = _DummyTokenModel(hidden_size, pos_factor, _factory)
        graph_model = _DummyTokenModel(hidden_size, pos_factor, _factory)
        eager = PyWrappedModelHarness(eager_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=False, sp_gen_num_per_cycle=4, position_id_len_factor=pos_factor)
        graph = PyWrappedModelHarness(graph_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=True, sp_gen_num_per_cycle=4, decode_capture_batch_sizes=[2, 4], position_id_len_factor=pos_factor)
        self.assertFalse(graph.is_dynamic_decode_enabled())

        capture_forwards = graph_model.forward_calls
        for bs in (4, 3):
            with self.subTest(bs=bs):
                in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
                prefix = torch.empty(0, dtype=torch.int32, device="cuda")
                block_ids = torch.arange(1, bs * 2 + 1, dtype=torch.int32, device="cuda").reshape(bs, 2)
                empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
                seq0 = torch.arange(3, 3 + bs, dtype=torch.int32, device="cuda")
                tokens0 = torch.arange(10, 10 + bs, dtype=torch.int32, device="cuda")
                hiddens0 = torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.25
                pos0 = torch.arange(1, bs * pos_factor + 1, dtype=torch.int32, device="cuda")

                ref0 = eager.forward(tokens0, in_len, prefix, seq0, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
                got0 = graph.forward(tokens0, in_len, prefix, seq0, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0, release_buffers=False, allow_borrowed_graph_outputs=True)
                self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 0)
                self.assertEqual(graph_model.forward_calls, capture_forwards)
                self.assertTrue(graph.has_valid_decode_continuation())
                torch.cuda.synchronize()
                torch.testing.assert_close(got0["logits"], ref0["logits"], rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(got0["hidden_states"], ref0["hidden_states"])

                if bs == 3:
                    matched = [i for i in graph_model.created_cg_impls if i._cg.N == 4 and torch.equal(i._cg.seq_lens.cpu(), torch.tensor([4, 5, 6, 1], dtype=torch.int32))]
                    self.assertEqual(len(matched), 1)
                    self.assertTrue(torch.equal(matched[0]._rope_seq_lens_buf.cpu(), torch.tensor([3, 4, 5, 0], dtype=torch.int32)))
                    bt_cap = captured_bt_by_impl[id(matched[0])]
                    self.assertTrue(torch.equal(bt_cap[:3, :2].cpu(), block_ids.cpu()))
                    self.assertTrue(torch.equal(bt_cap[3:].cpu(), torch.zeros_like(bt_cap[3:].cpu())))

                ref1 = eager.forward(tokens0 + 1, in_len, prefix, seq0 + 1, block_ids, lm_output_indexes=empty_idx, last_hidden_states=got0["hidden_states"], combo_position_ids=pos0 + 1)
                got1 = graph.forward(tokens0 + 1, in_len, prefix, seq0 + 1, block_ids, lm_output_indexes=empty_idx, last_hidden_states=got0["hidden_states"], combo_position_ids=pos0 + 1, release_buffers=False, allow_borrowed_graph_outputs=True, allow_decode_continuation=True)
                self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 0)
                self.assertEqual(graph_model.forward_calls, capture_forwards)
                torch.cuda.synchronize()
                torch.testing.assert_close(got1["logits"], ref1["logits"], rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(got1["hidden_states"], ref1["hidden_states"])

        bs = 2
        in_len = torch.ones(bs, dtype=torch.int32, device="cuda")
        prefix, block_ids, empty_idx = torch.empty(0, dtype=torch.int32, device="cuda"), torch.zeros((bs, 2), dtype=torch.int32, device="cuda"), torch.empty(0, dtype=torch.int32, device="cuda")
        tokens0 = torch.tensor([4, 5], dtype=torch.int32, device="cuda")
        hiddens0 = torch.randn((bs, hidden_size), dtype=torch.bfloat16, device="cuda") * 0.2
        pos0, seq0_cuda = torch.arange(bs * pos_factor, dtype=torch.int32, device="cuda"), torch.full((bs,), 4, dtype=torch.int32, device="cuda")

        host_seq0 = torch.full((bs,), 4, dtype=torch.int32).pin_memory()
        graph.forward(tokens0, in_len, prefix, host_seq0, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
        self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 1)

        graph.forward(tokens0, in_len, prefix, seq0_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0, need_all_logits=True)
        self.assertEqual(sum(impl.prepare_calls for impl in graph_model.created_cg_impls), 2)

        dyn_model = _DummyTokenModel(hidden_size, pos_factor, _factory)
        dyn_model._dynamic_decode_enabled = True
        dyn_graph = PyWrappedModelHarness(dyn_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=True, sp_gen_num_per_cycle=4, decode_capture_batch_sizes=[2], position_id_len_factor=pos_factor)
        self.assertTrue(dyn_graph.is_dynamic_decode_enabled())
        dyn_out = dyn_graph.forward(tokens0, in_len, prefix, seq0_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
        dyn_ref = eager.forward(tokens0, in_len, prefix, seq0_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
        self.assertEqual(sum(impl.prepare_calls for impl in dyn_model.created_cg_impls), 1)
        torch.cuda.synchronize()
        torch.testing.assert_close(dyn_out["logits"], dyn_ref["logits"], rtol=1e-3, atol=1e-3)

        nf_model = _DummyTokenModel(hidden_size, pos_factor, lambda i, cg: _CgFusableDecodeFmhaImpl(i.attention_inputs.sequence_lengths_plus_1_device, cg, has_kv_cache_offset=True))
        nf_graph = PyWrappedModelHarness(nf_model, lm_head, hidden_size=hidden_size, model_id=1, enable_cuda_graph=True, sp_gen_num_per_cycle=4, decode_capture_batch_sizes=[2], position_id_len_factor=pos_factor)
        nf_out = nf_graph.forward(tokens0, in_len, prefix, seq0_cuda, block_ids, lm_output_indexes=empty_idx, last_hidden_states=hiddens0, combo_position_ids=pos0)
        self.assertEqual(sum(impl.prepare_calls for impl in nf_model.created_cg_impls), 1)
        self.assertTrue(torch.isfinite(nf_out["logits"]).all())


class _MultiTokenFmhaImpl:
    def __init__(self, attn_inputs, is_cuda_graph: bool, *, has_kv_cache_offset: bool = False, use_fused_rope_fp8: bool = True) -> None:
        self.requires_host_mirrors = False
        self.prepare_calls = 0
        self.is_cuda_graph = is_cuda_graph
        self.need_rope_kv_cache = True
        self._use_fused_rope_fp8 = use_fused_rope_fp8
        self.write_cache_store_impl = None
        n = int(attn_inputs.prefix_lengths_device.numel())
        seq_lens = (attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device).to(torch.int32)
        bt = attn_inputs.kv_cache_kernel_block_id_device
        kv_offset = torch.stack([bt * 2, bt * 2 + 1], dim=1).contiguous() if has_kv_cache_offset else None
        self._cg = types.SimpleNamespace(seq_lens=seq_lens, kv_cache_offset=kv_offset, N=n)
        self.fmha_params = types.SimpleNamespace(block_tables=bt, max_q_len=None)
        self.rope_params = (
            types.SimpleNamespace(
                cu_seqlens=attn_inputs.cu_seqlens_device, cu_kv_seqlens=attn_inputs.cu_kv_seqlens_device,
                prefix_lengths_device=attn_inputs.prefix_lengths_device,
                padding_offset=torch.zeros(int(attn_inputs.cu_seqlens_device[-1].item()), dtype=torch.int32, device=bt.device),
                position_ids=attn_inputs.combo_position_ids, kv_cache_offset=kv_offset,
            )
            if not use_fused_rope_fp8
            else None
        )

    def direct_graph_replay_spec(self, attn_inputs=None, *, is_draft_extend: bool = False, position_id_len_factor: int = 0):
        return PyDirectGraphReplaySpec(
            is_decode=False, cg_n=self._cg.N, fmha_seq_lens=self._cg.seq_lens,
            rope_seq_lens=None, kv_cache_offset=self._cg.kv_cache_offset, fmha_block_tables=self.fmha_params.block_tables,
        )

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare_calls += 1
        self._cg.seq_lens.copy_(attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device)
        if self._cg.kv_cache_offset is not None:
            bt = attn_inputs.kv_cache_kernel_block_id_device
            self._cg.kv_cache_offset.copy_(torch.stack([bt * 2, bt * 2 + 1], dim=1))


class _MultiTokenDummyModel(_HeadMixin):
    def __init__(self, hidden_dim: int, *, fmha_impl_factory, pos_factor: int = 3) -> None:
        self.hidden_size = hidden_dim
        self.fmha_impl_factory = fmha_impl_factory
        self.pos_factor = pos_factor
        self.created_cg_impls = []
        self.forward_calls = 0

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return False

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        impl = self.fmha_impl_factory(inputs.attention_inputs, inputs, is_cuda_graph)
        if is_cuda_graph and impl is not None:
            self.created_cg_impls.append(impl)
        return impl

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        self.forward_calls += 1
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        attn = inputs.attention_inputs
        cap_bs = int(attn.prefix_lengths_device.numel())
        base = torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.bfloat16).unsqueeze(0).expand(rows, self.hidden_size)
        hidden = base + (token_ids.to(torch.bfloat16).unsqueeze(1) + 1.0) * 0.25
        if inputs.combo_position_ids is not None and inputs.combo_position_ids.numel() >= rows * self.pos_factor:
            hidden = hidden + inputs.combo_position_ids[: rows * self.pos_factor].reshape(rows, self.pos_factor)[:, 0].to(torch.bfloat16).unsqueeze(1) * 0.03125
        req_sig = (
            attn.prefix_lengths_device.to(torch.float32) * 0.1 + attn.input_lengths_device.to(torch.float32) * 0.05
            + fmha_impl._cg.seq_lens.to(torch.float32) * 0.02 + attn.kv_cache_kernel_block_id_device[:, 0].to(torch.float32) * 0.03
            + attn.cu_kv_seqlens_device[1 : cap_bs + 1].to(torch.float32) * 0.005
        )
        if not attn.is_draft_extend and attn.sequence_lengths_plus_1_device.numel() >= cap_bs:
            req_sig = req_sig + attn.sequence_lengths_plus_1_device[:cap_bs].to(torch.float32) * 0.04
        if fmha_impl._cg.kv_cache_offset is not None:
            req_sig = req_sig + fmha_impl._cg.kv_cache_offset[:, 0, 0].to(torch.float32) * 0.01 + fmha_impl._cg.kv_cache_offset[:, 1, 0].to(torch.float32) * 0.015
        cu_ends = attn.cu_seqlens_device[1:cap_bs]
        tok_req = (torch.arange(rows, device=token_ids.device, dtype=cu_ends.dtype).unsqueeze(1) >= cu_ends.unsqueeze(0)).to(torch.int32).sum(dim=1)
        return PyModelOutputs(hidden + req_sig[tok_req].to(torch.bfloat16).unsqueeze(1))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PyWrappedModelInGraphMultiTokenTest(unittest.TestCase):
    def test_target_verify_zero_gil_direct_fast_path_and_fallbacks(self):
        hidden_size, vocab_size, pos_factor = 16, 8, 3
        lm_head = torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
        make_bf16 = lambda a, i, cg: _MultiTokenFmhaImpl(a, cg, has_kv_cache_offset=True, use_fused_rope_fp8=False)
        make_fp8 = lambda a, i, cg: _MultiTokenFmhaImpl(a, cg, has_kv_cache_offset=False, use_fused_rope_fp8=True)

        graph_model = _MultiTokenDummyModel(hidden_size, fmha_impl_factory=make_bf16)
        eager_model = _MultiTokenDummyModel(hidden_size, fmha_impl_factory=make_bf16)
        verify_graph = PyWrappedModelHarness(graph_model, lm_head, hidden_size=hidden_size, model_id=0, enable_cuda_graph=True, sp_gen_num_per_cycle=3, decode_capture_batch_sizes=[1, 2, 4], position_id_len_factor=pos_factor)
        verify_eager = PyWrappedModelHarness(eager_model, lm_head, hidden_size=hidden_size, model_id=0, enable_cuda_graph=False, sp_gen_num_per_cycle=3, position_id_len_factor=pos_factor)

        for bs, t_per_bs in [(1, 4), (3, 4)]:
            tokens = torch.arange(10, 10 + bs * t_per_bs, device="cuda", dtype=torch.int32)
            in_lens = torch.full((bs,), t_per_bs, device="cuda", dtype=torch.int32)
            prefix = torch.arange(2, 2 + bs, device="cuda", dtype=torch.int32)
            empty_seq = torch.empty((0,), device="cuda", dtype=torch.int32)
            lm_idx = torch.arange(bs * t_per_bs, device="cuda", dtype=torch.int32)
            pos = torch.arange(1, 1 + bs * t_per_bs * pos_factor, device="cuda", dtype=torch.int32)
            bt = torch.randint(0, 4, (bs, 2), device="cuda", dtype=torch.int32)
            calls_before, fwd_before = sum(i.prepare_calls for i in graph_model.created_cg_impls), graph_model.forward_calls
            out_g = verify_graph.forward(tokens, in_lens, prefix, empty_seq, bt, lm_output_indexes=lm_idx, combo_position_ids=pos, is_target_verify=True)
            self.assertEqual(sum(i.prepare_calls for i in graph_model.created_cg_impls), calls_before)
            self.assertEqual(graph_model.forward_calls, fwd_before)
            out_e = verify_eager.forward(tokens, in_lens, prefix, empty_seq, bt, lm_output_indexes=lm_idx, combo_position_ids=pos, is_target_verify=True)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_g["logits"], out_e["logits"], rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(out_g["hidden_states"], out_e["hidden_states"], rtol=1e-3, atol=1e-3)

        fp8_model = _MultiTokenDummyModel(hidden_size, fmha_impl_factory=make_fp8)
        fp8_graph = PyWrappedModelHarness(fp8_model, lm_head, hidden_size=hidden_size, model_id=0, enable_cuda_graph=True, sp_gen_num_per_cycle=1, decode_capture_batch_sizes=[2], position_id_len_factor=pos_factor)
        tokens_fp8 = torch.tensor([5, 6, 7, 8], device="cuda", dtype=torch.int32)
        in_fp8, pfx_fp8 = torch.full((2,), 2, device="cuda", dtype=torch.int32), torch.tensor([1, 3], device="cuda", dtype=torch.int32)
        empty_seq, lm_fp8 = torch.empty((0,), device="cuda", dtype=torch.int32), torch.arange(4, device="cuda", dtype=torch.int32)
        pos_fp8, bt_fp8 = torch.arange(1, 1 + 4 * pos_factor, device="cuda", dtype=torch.int32), torch.tensor([[1, 2], [2, 3]], device="cuda", dtype=torch.int32)
        calls_before = sum(i.prepare_calls for i in fp8_model.created_cg_impls)
        out_fp8 = fp8_graph.forward(tokens_fp8, in_fp8, pfx_fp8, empty_seq, bt_fp8, lm_output_indexes=lm_fp8, combo_position_ids=pos_fp8, is_target_verify=True)
        self.assertEqual(sum(i.prepare_calls for i in fp8_model.created_cg_impls), calls_before)
        self.assertEqual(out_fp8["logits"].shape, (4, vocab_size))
        for extra_kw in (
            {"warmup": True}, {"is_fake_stream": True}, {"pd_separation": True},
            {"skip_lm_head": True}, {"need_all_logits": True}, {"need_all_hidden_states": True},
            {"text_tokens_mask": torch.ones(4, device="cuda", dtype=torch.int32)},
        ):
            cb, fb = sum(i.prepare_calls for i in fp8_model.created_cg_impls), fp8_model.forward_calls
            out_fb = fp8_graph.forward(tokens_fp8, in_fp8, pfx_fp8, empty_seq, bt_fp8, lm_output_indexes=lm_fp8, combo_position_ids=pos_fp8, is_target_verify=True, **extra_kw)
            self.assertTrue(sum(i.prepare_calls for i in fp8_model.created_cg_impls) > cb or fp8_model.forward_calls > fb)
            if not extra_kw.get("skip_lm_head", False):
                self.assertTrue(torch.isfinite(out_fb["logits"]).all())


if __name__ == "__main__":
    unittest.main()
