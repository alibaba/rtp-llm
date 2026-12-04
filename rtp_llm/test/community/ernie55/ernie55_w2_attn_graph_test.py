"""ERNIE-5.5 CUDA-Graph decode/MTP, ``is_s_padded``, DP+EP hook, and 66K chunked tests.

Covers:
  1. ``is_s_padded=True`` with all-zero block tables executes cleanly while
     leaving block 0 untouched (``0xFF``), whereas ``is_s_padded=False`` raises
     ``ERNIE55_PAGED_SLOT_UNALLOCATED``.
  2. :class:`Ernie55DecodeFmhaImpl` real ``torch.cuda.CUDAGraph`` capture and
     6-step replay at ``B=4`` (``q_len=1`` decode and ``q_len=3`` target verify,
     crossing ``pos=127`` and shrinking to ``current_bs=2 < 4``): bitwise exact
     replay vs graph-safe eager and ``cos > 0.999`` vs eager oracle.
  3. :class:`Ernie55MtpModel` fixed-lane ``sp_prefill_draft_`` CUDA-Graph
     capture and variable-acceptance replay.
  4. ``ERNIE55_TP_SHARDING_UNSUPPORTED`` guard, DP/EP step hooks, MoE decode
     workspace pre-warm sizing at ``EP > 1``, and FP8 ``prewarm_sched_meta``
     cache key contract.
  5. Long-context ``>65535`` H-layer KV gather grid launch and Q-chunked D-layer
     FP8 MQA indexer exact match.
"""

from __future__ import annotations
import copy
import unittest
from types import SimpleNamespace
from typing import Tuple
import torch
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.test.community.ernie55.fake_kv_cache import (D_TAGS, H_TAGS, FakeKVCache, FakeRequest,)
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55.synth_fixtures import (
    PyAttentionInputsDeviceProxy as _PyAttentionInputsDeviceProxy,
    build_full_model_weights as _build_full_model_weights, build_model_inputs as _sf_build_model_inputs,
    commit_spec_verify as _commit_spec_verify, cosine_sim as _cosine_sim, ensure_spec_verify as _ensure_spec_verify,
    model_config_from_args as _model_config_from_args,
)

def _build_model_inputs(*args, **kwargs):
    kwargs.setdefault("auto_proxy_large_batch", True)
    return _sf_build_model_inputs(*args, **kwargs)

class Ernie55AttnGraphTest(unittest.TestCase):
    """GPU tests for ERNIE-5.5 CUDA-Graph decode/MTP, ``is_s_padded``, and 66K chunking."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for ernie55_w2_attn_graph_test")
        cls.device = torch.device("cuda")
        Ernie55Model._reset_mtp_hidden_for_test()
        cls.t_args, cls.t_mw, cls.m_args, cls.m_mw = _build_full_model_weights(cls.device)
        cls.eager_target = Ernie55Transformer(cls.t_args, cls.t_mw)

    def setUp(self):
        Ernie55Model._reset_mtp_hidden_for_test()

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()

    def _ids(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randint(0, self.t_args.vocab_size, (n,), generator=g, dtype=torch.int64).to(self.device)

    def _make_fused_target(
        self, *, stride_pad: int = 0, num_blocks: int = 32, max_generate_batch_size: int = 8, fp8_kv: bool = False,
    ) -> Tuple[Ernie55Model, FakeKVCache]:
        model = Ernie55Model(
            _model_config_from_args(self.t_args), None, self.t_mw, None,
            max_generate_batch_size=max_generate_batch_size,
        )
        cache = FakeKVCache(
            [H_TAGS, D_TAGS], kv_itemsize=2, num_blocks=num_blocks, device=self.device, args=self.t_args,
            d_kv_entry_bytes=(656 if fp8_kv else None), stride_pad=stride_pad, gen_num_per_cycle=4,
        )
        model.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))
        self.assertTrue(bool(model.transformer.use_fused))
        return model, cache

    def _run_cudagraph_replay_suite(self, *, q_len: int, is_target_verify: bool, fp8_kv: bool = False):
        B, max_blocks = 4, 4
        model_cg, cache_cg = self._make_fused_target(num_blocks=40, fp8_kv=fp8_kv)
        model_ge, _ = self._make_fused_target(num_blocks=40, fp8_kv=fp8_kv)
        init_lens = [125, 60, 253, 15] if q_len == 1 else [123, 50, 250, 20]
        seq_tokens = [self._ids(max(init_lens) + 6 * q_len + 4, 700 + b * 17 + q_len) for b in range(B)]

        def _make_static(cache: FakeKVCache):
            ids = torch.zeros(B * q_len, dtype=torch.int32, device=self.device)
            seq_p1 = torch.ones(B, dtype=torch.int32, device=self.device)
            pref = torch.zeros(B, dtype=torch.int32, device=self.device)
            il = torch.full((B,), q_len, dtype=torch.int32, device=self.device)
            bts = {
                tag: torch.zeros((B, max_blocks), dtype=torch.int32, device=self.device)
                for tag in cache.group_tags
            }
            by_tag = {}
            for tag in cache.group_tags:
                a = PyAttentionInputs()
                a.is_prefill = a.is_target_verify = bool(is_target_verify)
                a.input_lengths = torch.full((B,), q_len, dtype=torch.int32)
                a.kv_cache_kernel_block_id_device = bts[tag]
                if is_target_verify:
                    a.prefix_lengths = torch.zeros(B, dtype=torch.int32)
                    by_tag[tag] = _PyAttentionInputsDeviceProxy(
                        a, input_lengths_device=il, prefix_lengths_device=pref
                    )
                else:
                    a.sequence_lengths = torch.zeros(B, dtype=torch.int32)
                    a.sequence_lengths_plus_1_device = seq_p1
                    by_tag[tag] = a
            inp = (
                SimpleNamespace(input_ids=ids, attention_inputs=by_tag)
                if is_target_verify
                else PyModelInputs(input_ids=ids, attention_inputs=by_tag)
            )
            return inp, ids, seq_p1, pref, bts
        with torch.inference_mode():
            oracle_hiddens = [self.eager_target(seq_tokens[b], apply_lm_head=False) for b in range(B)]
            reqs_cg = [FakeRequest(cache_cg) for _ in range(B)]
            for b in range(B):
                reqs_cg[b].ensure(init_lens[b])
            model_cg.forward(
                _build_model_inputs(
                    reqs_cg, torch.cat([seq_tokens[b][: init_lens[b]] for b in range(B)], dim=0), init_lens, [0] * B,
                    is_prefill=True, device=self.device,
                )
            )
            cache_ge = cache_cg.clone_deep()
            model_ge.kv_cache = cache_ge
            reqs_ge = [FakeRequest(cache_ge) for _ in range(B)]
            for b in range(B):
                reqs_ge[b].tables = copy.deepcopy(reqs_cg[b].tables)
            cg_inputs, static_ids, static_seq_p1, static_prefix, static_bts = (_make_static(cache_cg))
            ge_inputs, eager_ids, eager_seq_p1, eager_prefix, eager_bts = _make_static(cache_ge)
            fmha_cg = model_cg.prepare_fmha_impl(cg_inputs, is_cuda_graph=True)
            self.assertTrue(fmha_cg.support_cuda_graph())
            fmha_ge = model_ge.prepare_fmha_impl(ge_inputs, is_cuda_graph=True)
            orig_pos_ptr = fmha_cg.meta.positions_i32.data_ptr()
            orig_bt_ptrs = {t: bt.data_ptr() for t, bt in fmha_cg.meta.block_tables.items()}
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = model_cg.forward(cg_inputs, fmha_impl=fmha_cg)
            torch.cuda.current_stream(self.device).wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                captured_outputs = model_cg.forward(cg_inputs, fmha_impl=fmha_cg)
            torch.cuda.synchronize(self.device)
            cur_pos = list(init_lens)
            for step in range(6):
                current_bs = 4 if step < 4 else 2
                for b in range(current_bs):
                    if is_target_verify:
                        _ensure_spec_verify(reqs_cg[b], cur_pos[b], q_len)
                        _ensure_spec_verify(reqs_ge[b], cur_pos[b], q_len)
                    else:
                        reqs_cg[b].ensure(cur_pos[b] + q_len)
                        reqs_ge[b].ensure(cur_pos[b] + q_len)
                step_toks = torch.zeros(B * q_len, dtype=torch.int32, device=self.device)
                for b in range(current_bs):
                    step_toks[b * q_len : (b + 1) * q_len] = seq_tokens[b][
                        cur_pos[b] : cur_pos[b] + q_len
                    ].to(torch.int32)
                static_ids.copy_(step_toks)
                eager_ids.copy_(step_toks)
                if is_target_verify:
                    pl_t = torch.tensor(
                        [cur_pos[b] if b < current_bs else 0 for b in range(B)], dtype=torch.int32,
                        device=self.device,
                    )
                    static_prefix.copy_(pl_t)
                    eager_prefix.copy_(pl_t)
                else:
                    sl1_t = torch.tensor(
                        [(cur_pos[b] + 1) if b < current_bs else 1 for b in range(B)], dtype=torch.int32,
                        device=self.device,
                    )
                    static_seq_p1.copy_(sl1_t)
                    eager_seq_p1.copy_(sl1_t)
                for tag in cache_cg.group_tags:
                    bt_cg = torch.zeros(B, max_blocks, dtype=torch.int32)
                    bt_ge = torch.zeros(B, max_blocks, dtype=torch.int32)
                    for b in range(current_bs):
                        bt_cg[b, : len(reqs_cg[b].tables[tag])] = torch.tensor(
                            reqs_cg[b].tables[tag], dtype=torch.int32
                        )
                        bt_ge[b, : len(reqs_ge[b].tables[tag])] = torch.tensor(
                            reqs_ge[b].tables[tag], dtype=torch.int32
                        )
                    static_bts[tag].copy_(bt_cg.to(self.device))
                    eager_bts[tag].copy_(bt_ge.to(self.device))
                fmha_cg.prepare_cuda_graph(cg_inputs.attention_inputs)
                self.assertEqual(fmha_cg.meta.positions_i32.data_ptr(), orig_pos_ptr)
                for t, ptr in orig_bt_ptrs.items():
                    self.assertEqual(fmha_cg.meta.block_tables[t].data_ptr(), ptr)
                graph.replay()
                replay_h = captured_outputs.hidden_states.clone()
                fmha_ge.prepare_cuda_graph(ge_inputs.attention_inputs)
                eager_h = model_ge.forward(ge_inputs, fmha_impl=fmha_ge).hidden_states
                live_rows = current_bs * q_len
                self.assertEqual(
                    float((replay_h[:live_rows].float() - eager_h[:live_rows].float()) .abs() .max() .item()), 0.0,
                )
                oracle_step = torch.cat(
                    [oracle_hiddens[b][cur_pos[b] : cur_pos[b] + q_len] for b in range(current_bs)], dim=0,
                )
                self.assertGreater(_cosine_sim(replay_h[:live_rows], oracle_step), 0.995 if fp8_kv else 0.999,)
                for b in range(current_bs):
                    cur_pos[b] += q_len
                    if is_target_verify:
                        _commit_spec_verify(reqs_cg[b], cur_pos[b])
                        _commit_spec_verify(reqs_ge[b], cur_pos[b])

    def test_02b_fp8_kv_decode_and_target_verify_cudagraph_replay(self):
        self._run_cudagraph_replay_suite(q_len=1, is_target_verify=False, fp8_kv=True)
        self._run_cudagraph_replay_suite(q_len=3, is_target_verify=True, fp8_kv=True)

    def _run_mtp_draft_prefill_cudagraph_suite(self, *, fp8_kv: bool = False):
        B, lanes, max_blocks = 3, 2, 4
        T_cap, width = B * lanes, self.m_args.hc_mult * self.m_args.dim
        draft_cg = Ernie55MtpModel(
            _model_config_from_args(self.m_args), None, self.m_mw, None, max_generate_batch_size=8,
        )
        self.assertTrue(draft_cg.cuda_graph_draft_prefill_uses_request_lanes())
        d_cache_cg = FakeKVCache(
            [D_TAGS], 2, 24, self.device, self.m_args, d_kv_entry_bytes=(656 if fp8_kv else None), stride_pad=0,
            gen_num_per_cycle=4,
        )
        draft_cg.initialize(SimpleNamespace(kv_cache=d_cache_cg, is_speculative=True))
        draft_ref = Ernie55MtpModel(
            _model_config_from_args(self.m_args), None, self.m_mw, None, max_generate_batch_size=8,
        )
        d_cache_ref = FakeKVCache(
            [D_TAGS], 2, 24, self.device, self.m_args, d_kv_entry_bytes=(656 if fp8_kv else None), stride_pad=0,
            gen_num_per_cycle=4,
        )
        draft_ref.initialize(SimpleNamespace(kv_cache=d_cache_ref, is_speculative=True))
        init_lens = [126, 40, 250]
        total_needed = max(init_lens) + 12
        tok_seqs = [self._ids(total_needed, 910 + b * 23) for b in range(B)]
        g_hc = torch.Generator(device="cpu").manual_seed(9901)
        hc_seqs = [
            torch.randn(total_needed, width, generator=g_hc).to(device=self.device, dtype=torch.bfloat16)
            for _ in range(B)
        ]
        with torch.inference_mode():
            reqs_cg = [FakeRequest(d_cache_cg) for _ in range(B)]
            for b in range(B):
                reqs_cg[b].ensure(init_lens[b])
            draft_cg.forward(
                _build_model_inputs(
                    reqs_cg,
                    torch.cat([tok_seqs[b][: init_lens[b]] for b in range(B)], dim=0),
                    init_lens,
                    [0] * B,
                    is_prefill=True,
                    input_hiddens=torch.cat([hc_seqs[b][: init_lens[b]] for b in range(B)], dim=0),
                    combo_position_ids=torch.cat(
                        [torch.arange(1, init_lens[b] + 1, dtype=torch.int32, device=self.device,) for b in range(B)],
                        dim=0,
                    ),
                    device=self.device,
                )
            )
            d_cache_ref = d_cache_cg.clone_deep()
            draft_ref.kv_cache = d_cache_ref
            reqs_ref = [FakeRequest(d_cache_ref) for _ in range(B)]
            for b in range(B):
                reqs_ref[b].tables = copy.deepcopy(reqs_cg[b].tables)
            static_ids = torch.zeros(T_cap, dtype=torch.int32, device=self.device)
            static_hiddens = torch.zeros((T_cap, width), dtype=torch.bfloat16, device=self.device)
            static_il = torch.full((B,), lanes, dtype=torch.int32, device=self.device)
            static_pl = torch.full((B,), self.m_args.max_seq_len - lanes, dtype=torch.int32, device=self.device,)
            static_bts = {
                tag: torch.zeros((B, max_blocks), dtype=torch.int32, device=self.device)
                for tag in d_cache_cg.group_tags
            }
            by_tag_cg = {}
            for tag in d_cache_cg.group_tags:
                a = PyAttentionInputs()
                a.is_prefill, a.is_target_verify = True, False
                a.input_lengths = torch.full((B,), lanes, dtype=torch.int32)
                a.prefix_lengths = torch.full((B,), self.m_args.max_seq_len - lanes, dtype=torch.int32)
                a.kv_cache_kernel_block_id_device = static_bts[tag]
                by_tag_cg[tag] = _PyAttentionInputsDeviceProxy(
                    a, input_lengths_device=static_il, prefix_lengths_device=static_pl
                )
            cg_inputs = SimpleNamespace(
                input_ids=static_ids, input_hiddens=static_hiddens, attention_inputs=by_tag_cg,
            )
            fmha_cg = draft_cg.prepare_fmha_impl(cg_inputs, is_cuda_graph=True)
            self.assertTrue(fmha_cg.config.is_draft_prefill)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = draft_cg.forward(cg_inputs, fmha_impl=fmha_cg)
            torch.cuda.current_stream(self.device).wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                captured_out = draft_cg.forward(cg_inputs, fmha_impl=fmha_cg)
            torch.cuda.synchronize(self.device)
            cur_pos = list(init_lens)
            for accept_lens in ([2, 1, 2], [1, 1, 1], [2, 2, 2], [1, 2, 0]):
                rows, live_bs = sum(accept_lens), sum(1 for x in accept_lens if x > 0)
                packed_ids = torch.cat(
                    [tok_seqs[b][cur_pos[b] : cur_pos[b] + accept_lens[b]].to( torch.int32 ) for b in range(live_bs)],
                    dim=0,
                )
                packed_hcs = torch.cat(
                    [hc_seqs[b][cur_pos[b] : cur_pos[b] + accept_lens[b]] for b in range(live_bs)], dim=0,
                )
                for b in range(live_bs):
                    reqs_cg[b].ensure(cur_pos[b] + accept_lens[b])
                    reqs_ref[b].ensure(cur_pos[b] + accept_lens[b])
                static_ids.zero_()
                static_ids[:rows].copy_(packed_ids)
                static_hiddens.zero_()
                static_hiddens[:rows].copy_(packed_hcs)
                static_il.copy_(torch.tensor(accept_lens, dtype=torch.int32, device=self.device))
                static_pl.copy_(
                    torch.tensor(
                        [cur_pos[b] if accept_lens[b] > 0 else 0 for b in range(B)], dtype=torch.int32,
                        device=self.device,
                    )
                )
                for tag in d_cache_cg.group_tags:
                    bt_cpu = torch.zeros(B, max_blocks, dtype=torch.int32)
                    for b in range(live_bs):
                        bt_cpu[b, : len(reqs_cg[b].tables[tag])] = torch.tensor(
                            reqs_cg[b].tables[tag], dtype=torch.int32
                        )
                    static_bts[tag].copy_(bt_cpu.to(self.device))
                fmha_cg.prepare_cuda_graph(cg_inputs.attention_inputs)
                graph.replay()
                ref_pos = torch.cat(
                    [
                        torch.arange(cur_pos[b], cur_pos[b] + accept_lens[b], dtype=torch.int32, device=self.device,)
                        for b in range(live_bs)
                    ],
                    dim=0,
                )
                ref_out = draft_ref.forward(
                    _build_model_inputs(
                        reqs_ref[:live_bs], packed_ids, accept_lens[:live_bs], [cur_pos[b] for b in range(live_bs)],
                        is_prefill=True, input_hiddens=packed_hcs, combo_position_ids=ref_pos, device=self.device,
                    )
                )
                self.assertGreater(
                    _cosine_sim(captured_out.hidden_states[:rows].clone(), ref_out.hidden_states), 0.9999,
                )
                self.assertGreater(
                    _cosine_sim(
                        captured_out.mtp_target_hidden_states[:rows].clone(), ref_out.mtp_target_hidden_states,
                    ),
                    0.9999,
                )
                for b in range(live_bs):
                    cur_pos[b] += accept_lens[b]
            for pool in d_cache_cg.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))

    def test_03b_fp8_kv_mtp_draft_prefill_cudagraph_and_speculative_lifecycle(self):
        self._run_mtp_draft_prefill_cudagraph_suite(fp8_kv=True)
        # Full-dim fused Target (Ernie55) + ECHO Draft (Ernie55Mtp) speculative
        # lifecycle under 656 B FP8 d_kv: target prefill -> draft prefill ->
        # draft propose -> target verify (q_len=4 partial accept rollback) ->
        # post-verify draft prefill -> target decode past rollback.
        target = Ernie55Model(_model_config_from_args(self.t_args), None, self.t_mw, None, max_generate_batch_size=8,)
        t_cache = FakeKVCache(
            [H_TAGS, D_TAGS], kv_itemsize=2, num_blocks=24, device=self.device, args=self.t_args,
            d_kv_entry_bytes=656, stride_pad=0, gen_num_per_cycle=4,
        )
        target.initialize(SimpleNamespace(kv_cache=t_cache, is_speculative=True))
        self.assertTrue(bool(target.transformer.use_fused))
        draft = Ernie55MtpModel(
            _model_config_from_args(self.m_args), None, self.m_mw, None, max_generate_batch_size=8,
        )
        d_cache = FakeKVCache(
            [D_TAGS], kv_itemsize=2, num_blocks=24, device=self.device, args=self.m_args, d_kv_entry_bytes=656,
            stride_pad=0, gen_num_per_cycle=4,
        )
        draft.initialize(SimpleNamespace(kv_cache=d_cache, is_speculative=True))
        self.assertTrue(bool(draft.transformer.use_fused))
        true_toks = self._ids(140, 1409)
        bad_toks = self._ids(8, 2409)
        t_req = FakeRequest(t_cache)
        d_req = FakeRequest(d_cache)
        with torch.inference_mode():
            bf16_oracle = self.eager_target(true_toks[:132], apply_lm_head=False)
            t_req.ensure(126)
            t_pre = target.forward(
                _build_model_inputs([t_req], true_toks[:126], [126], [0], is_prefill=True, device=self.device,)
            )
            self.assertGreater(_cosine_sim(t_pre.hidden_states, bf16_oracle[:126]), 0.995)
            d_req.ensure(126)
            d_pre = draft.forward(
                _build_model_inputs(
                    [d_req], true_toks[1:127], [126], [0], is_prefill=True,
                    input_hiddens=t_pre.mtp_target_hidden_states, device=self.device,
                )
            )
            d_req.ensure(127)
            d_prop = draft.forward(
                _build_model_inputs(
                    [d_req], true_toks[127:128], [1], [126], is_prefill=False,
                    input_hiddens=d_pre.mtp_target_hidden_states[-1:], device=self.device,
                )
            )
            self.assertEqual(tuple(d_prop.hidden_states.shape), (1, self.m_args.dim))
            cand = torch.cat([true_toks[126:128], bad_toks[:2]], dim=0)
            _ensure_spec_verify(t_req, 126, 4)
            t_ver = target.forward(
                _build_model_inputs(
                    [t_req], cand, [4], [126], is_prefill=False, is_target_verify=True, device=self.device,
                )
            )
            _commit_spec_verify(t_req, 128)
            self.assertGreater(_cosine_sim(t_ver.hidden_states[:2], bf16_oracle[126:128]), 0.995)
            d_req.ensure(128)
            d_post = draft.forward(
                _build_model_inputs(
                    [d_req], true_toks[127:129], [2], [126], is_prefill=True,
                    input_hiddens=t_ver.mtp_target_hidden_states[:2], device=self.device,
                )
            )
            self.assertEqual(tuple(d_post.hidden_states.shape), (2, self.m_args.dim))
            t_req.ensure(129)
            t_dec = target.forward(
                _build_model_inputs([t_req], true_toks[128:129], [1], [128], is_prefill=False, device=self.device,)
            )
            self.assertGreater(_cosine_sim(t_dec.hidden_states, bf16_oracle[128:129]), 0.995)
            for pool in t_cache.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))
            for pool in d_cache.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))

if __name__ == "__main__":
    unittest.main()
