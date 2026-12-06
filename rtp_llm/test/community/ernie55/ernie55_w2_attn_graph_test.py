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
import math
import unittest
from types import SimpleNamespace
from typing import List, Tuple
from unittest import mock

import torch

from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.ernie55.paged_pools import UNALLOCATED_TAG
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    H_TAGS,
    FakeKVCache,
    FakeRequest,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    PyAttentionInputsDeviceProxy as _PyAttentionInputsDeviceProxy,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_full_model_weights as _build_full_model_weights,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_model_inputs as _sf_build_model_inputs,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    commit_spec_verify as _commit_spec_verify,
)
from rtp_llm.test.community.ernie55.synth_fixtures import cosine_sim as _cosine_sim
from rtp_llm.test.community.ernie55.synth_fixtures import (
    ensure_spec_verify as _ensure_spec_verify,
)
from rtp_llm.test.community.ernie55.synth_fixtures import full_args as _full_args
from rtp_llm.test.community.ernie55.synth_fixtures import (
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
        cls.t_args, cls.t_mw, cls.m_args, cls.m_mw = _build_full_model_weights(
            cls.device
        )
        cls.eager_target = Ernie55Transformer(cls.t_args, cls.t_mw)

    def setUp(self):
        Ernie55Model._reset_mtp_hidden_for_test()

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()

    def _ids(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randint(
            0, self.t_args.vocab_size, (n,), generator=g, dtype=torch.int64
        ).to(self.device)

    def _make_fused_target(
        self,
        *,
        stride_pad: int = 0,
        num_blocks: int = 32,
        max_generate_batch_size: int = 8,
        fp8_kv: bool = False,
    ) -> Tuple[Ernie55Model, FakeKVCache]:
        model = Ernie55Model(
            _model_config_from_args(self.t_args),
            None,
            self.t_mw,
            None,
            max_generate_batch_size=max_generate_batch_size,
        )
        cache = FakeKVCache(
            [H_TAGS, D_TAGS],
            kv_itemsize=2,
            num_blocks=num_blocks,
            device=self.device,
            args=self.t_args,
            d_kv_entry_bytes=(656 if fp8_kv else None),
            stride_pad=stride_pad,
            gen_num_per_cycle=4,
        )
        model.initialize(SimpleNamespace(kv_cache=cache, is_speculative=False))
        self.assertTrue(bool(model.transformer.use_fused))
        return model, cache

    def test_01_is_s_padded_vs_unallocated_fail_loud(self):
        model, cache = self._make_fused_target(num_blocks=8)
        dummy_req = FakeRequest(cache)
        for tag in cache.group_tags:
            dummy_req.tables[tag] = [0, 0]
        ids_pre, ids_dec = self._ids(16, 601), self._ids(1, 602)

        with torch.inference_mode():
            out_pre = model.forward(
                _build_model_inputs(
                    [dummy_req],
                    ids_pre,
                    [16],
                    [0],
                    is_prefill=True,
                    is_s_padded=True,
                    device=self.device,
                )
            ).hidden_states
            self.assertEqual(tuple(out_pre.shape), (16, self.t_args.dim))
            self.assertTrue(torch.isfinite(out_pre).all().item())

            out_dec = model.forward(
                _build_model_inputs(
                    [dummy_req],
                    ids_dec,
                    [1],
                    [127],
                    is_prefill=False,
                    is_s_padded=True,
                    device=self.device,
                )
            ).hidden_states
            self.assertEqual(tuple(out_dec.shape), (1, self.t_args.dim))
            self.assertTrue(torch.isfinite(out_dec).all().item())
            for pool in cache.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))

            for ids_cur, lens, pos, is_pre in (
                (ids_pre, [16], [0], True),
                (ids_dec, [1], [5], False),
            ):
                with self.assertRaisesRegex(RuntimeError, UNALLOCATED_TAG):
                    model.forward(
                        _build_model_inputs(
                            [dummy_req],
                            ids_cur,
                            lens,
                            pos,
                            is_prefill=is_pre,
                            is_s_padded=False,
                            device=self.device,
                        )
                    )

    def _run_cudagraph_replay_suite(
        self, *, q_len: int, is_target_verify: bool, fp8_kv: bool = False
    ):
        B, max_blocks = 4, 4
        model_cg, cache_cg = self._make_fused_target(num_blocks=40, fp8_kv=fp8_kv)
        model_ge, _ = self._make_fused_target(num_blocks=40, fp8_kv=fp8_kv)
        init_lens = [125, 60, 253, 15] if q_len == 1 else [123, 50, 250, 20]
        seq_tokens = [
            self._ids(max(init_lens) + 6 * q_len + 4, 700 + b * 17 + q_len)
            for b in range(B)
        ]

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
            oracle_hiddens = [
                self.eager_target(seq_tokens[b], apply_lm_head=False) for b in range(B)
            ]
            reqs_cg = [FakeRequest(cache_cg) for _ in range(B)]
            for b in range(B):
                reqs_cg[b].ensure(init_lens[b])
            model_cg.forward(
                _build_model_inputs(
                    reqs_cg,
                    torch.cat([seq_tokens[b][: init_lens[b]] for b in range(B)], dim=0),
                    init_lens,
                    [0] * B,
                    is_prefill=True,
                    device=self.device,
                )
            )
            cache_ge = cache_cg.clone_deep()
            model_ge.kv_cache = cache_ge
            reqs_ge = [FakeRequest(cache_ge) for _ in range(B)]
            for b in range(B):
                reqs_ge[b].tables = copy.deepcopy(reqs_cg[b].tables)

            cg_inputs, static_ids, static_seq_p1, static_prefix, static_bts = (
                _make_static(cache_cg)
            )
            ge_inputs, eager_ids, eager_seq_p1, eager_prefix, eager_bts = _make_static(
                cache_ge
            )
            fmha_cg = model_cg.prepare_fmha_impl(cg_inputs, is_cuda_graph=True)
            self.assertTrue(fmha_cg.support_cuda_graph())
            fmha_ge = model_ge.prepare_fmha_impl(ge_inputs, is_cuda_graph=True)

            orig_pos_ptr = fmha_cg.meta.positions_i32.data_ptr()
            orig_bt_ptrs = {
                t: bt.data_ptr() for t, bt in fmha_cg.meta.block_tables.items()
            }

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

                step_toks = torch.zeros(
                    B * q_len, dtype=torch.int32, device=self.device
                )
                for b in range(current_bs):
                    step_toks[b * q_len : (b + 1) * q_len] = seq_tokens[b][
                        cur_pos[b] : cur_pos[b] + q_len
                    ].to(torch.int32)
                static_ids.copy_(step_toks)
                eager_ids.copy_(step_toks)

                if is_target_verify:
                    pl_t = torch.tensor(
                        [cur_pos[b] if b < current_bs else 0 for b in range(B)],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    static_prefix.copy_(pl_t)
                    eager_prefix.copy_(pl_t)
                else:
                    sl1_t = torch.tensor(
                        [(cur_pos[b] + 1) if b < current_bs else 1 for b in range(B)],
                        dtype=torch.int32,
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
                    float(
                        (replay_h[:live_rows].float() - eager_h[:live_rows].float())
                        .abs()
                        .max()
                        .item()
                    ),
                    0.0,
                )
                oracle_step = torch.cat(
                    [
                        oracle_hiddens[b][cur_pos[b] : cur_pos[b] + q_len]
                        for b in range(current_bs)
                    ],
                    dim=0,
                )
                self.assertGreater(
                    _cosine_sim(replay_h[:live_rows], oracle_step),
                    0.995 if fp8_kv else 0.999,
                )

                for b in range(current_bs):
                    cur_pos[b] += q_len
                    if is_target_verify:
                        _commit_spec_verify(reqs_cg[b], cur_pos[b])
                        _commit_spec_verify(reqs_ge[b], cur_pos[b])

    def test_02_decode_fmha_impl_cudagraph_capture_and_multistep_replay(self):
        self._run_cudagraph_replay_suite(q_len=1, is_target_verify=False)
        self._run_cudagraph_replay_suite(q_len=3, is_target_verify=True)

    def test_02b_fp8_kv_decode_and_target_verify_cudagraph_replay(self):
        self._run_cudagraph_replay_suite(q_len=1, is_target_verify=False, fp8_kv=True)
        self._run_cudagraph_replay_suite(q_len=3, is_target_verify=True, fp8_kv=True)

    def _run_mtp_draft_prefill_cudagraph_suite(self, *, fp8_kv: bool = False):
        B, lanes, max_blocks = 3, 2, 4
        T_cap, width = B * lanes, self.m_args.hc_mult * self.m_args.dim

        draft_cg = Ernie55MtpModel(
            _model_config_from_args(self.m_args),
            None,
            self.m_mw,
            None,
            max_generate_batch_size=8,
        )
        self.assertTrue(draft_cg.cuda_graph_draft_prefill_uses_request_lanes())
        d_cache_cg = FakeKVCache(
            [D_TAGS],
            2,
            24,
            self.device,
            self.m_args,
            d_kv_entry_bytes=(656 if fp8_kv else None),
            stride_pad=0,
            gen_num_per_cycle=4,
        )
        draft_cg.initialize(SimpleNamespace(kv_cache=d_cache_cg, is_speculative=True))

        draft_ref = Ernie55MtpModel(
            _model_config_from_args(self.m_args),
            None,
            self.m_mw,
            None,
            max_generate_batch_size=8,
        )
        d_cache_ref = FakeKVCache(
            [D_TAGS],
            2,
            24,
            self.device,
            self.m_args,
            d_kv_entry_bytes=(656 if fp8_kv else None),
            stride_pad=0,
            gen_num_per_cycle=4,
        )
        draft_ref.initialize(SimpleNamespace(kv_cache=d_cache_ref, is_speculative=True))

        init_lens = [126, 40, 250]
        total_needed = max(init_lens) + 12
        tok_seqs = [self._ids(total_needed, 910 + b * 23) for b in range(B)]
        g_hc = torch.Generator(device="cpu").manual_seed(9901)
        hc_seqs = [
            torch.randn(total_needed, width, generator=g_hc).to(
                device=self.device, dtype=torch.bfloat16
            )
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
                    input_hiddens=torch.cat(
                        [hc_seqs[b][: init_lens[b]] for b in range(B)], dim=0
                    ),
                    combo_position_ids=torch.cat(
                        [
                            torch.arange(
                                1,
                                init_lens[b] + 1,
                                dtype=torch.int32,
                                device=self.device,
                            )
                            for b in range(B)
                        ],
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
            static_hiddens = torch.zeros(
                (T_cap, width), dtype=torch.bfloat16, device=self.device
            )
            static_il = torch.full((B,), lanes, dtype=torch.int32, device=self.device)
            static_pl = torch.full(
                (B,),
                self.m_args.max_seq_len - lanes,
                dtype=torch.int32,
                device=self.device,
            )
            static_bts = {
                tag: torch.zeros((B, max_blocks), dtype=torch.int32, device=self.device)
                for tag in d_cache_cg.group_tags
            }
            by_tag_cg = {}
            for tag in d_cache_cg.group_tags:
                a = PyAttentionInputs()
                a.is_prefill, a.is_target_verify = True, False
                a.input_lengths = torch.full((B,), lanes, dtype=torch.int32)
                a.prefix_lengths = torch.full(
                    (B,), self.m_args.max_seq_len - lanes, dtype=torch.int32
                )
                a.kv_cache_kernel_block_id_device = static_bts[tag]
                by_tag_cg[tag] = _PyAttentionInputsDeviceProxy(
                    a, input_lengths_device=static_il, prefix_lengths_device=static_pl
                )
            cg_inputs = SimpleNamespace(
                input_ids=static_ids,
                input_hiddens=static_hiddens,
                attention_inputs=by_tag_cg,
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
                    [
                        tok_seqs[b][cur_pos[b] : cur_pos[b] + accept_lens[b]].to(
                            torch.int32
                        )
                        for b in range(live_bs)
                    ],
                    dim=0,
                )
                packed_hcs = torch.cat(
                    [
                        hc_seqs[b][cur_pos[b] : cur_pos[b] + accept_lens[b]]
                        for b in range(live_bs)
                    ],
                    dim=0,
                )
                for b in range(live_bs):
                    reqs_cg[b].ensure(cur_pos[b] + accept_lens[b])
                    reqs_ref[b].ensure(cur_pos[b] + accept_lens[b])
                static_ids.zero_()
                static_ids[:rows].copy_(packed_ids)
                static_hiddens.zero_()
                static_hiddens[:rows].copy_(packed_hcs)
                static_il.copy_(
                    torch.tensor(accept_lens, dtype=torch.int32, device=self.device)
                )
                static_pl.copy_(
                    torch.tensor(
                        [cur_pos[b] if accept_lens[b] > 0 else 0 for b in range(B)],
                        dtype=torch.int32,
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
                        torch.arange(
                            cur_pos[b],
                            cur_pos[b] + accept_lens[b],
                            dtype=torch.int32,
                            device=self.device,
                        )
                        for b in range(live_bs)
                    ],
                    dim=0,
                )
                ref_out = draft_ref.forward(
                    _build_model_inputs(
                        reqs_ref[:live_bs],
                        packed_ids,
                        accept_lens[:live_bs],
                        [cur_pos[b] for b in range(live_bs)],
                        is_prefill=True,
                        input_hiddens=packed_hcs,
                        combo_position_ids=ref_pos,
                        device=self.device,
                    )
                )
                self.assertGreater(
                    _cosine_sim(
                        captured_out.hidden_states[:rows].clone(), ref_out.hidden_states
                    ),
                    0.9999,
                )
                self.assertGreater(
                    _cosine_sim(
                        captured_out.mtp_target_hidden_states[:rows].clone(),
                        ref_out.mtp_target_hidden_states,
                    ),
                    0.9999,
                )
                for b in range(live_bs):
                    cur_pos[b] += accept_lens[b]
            for pool in d_cache_cg.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))

    def test_03_mtp_draft_prefill_lanes_cudagraph_variable_acceptance(self):
        self._run_mtp_draft_prefill_cudagraph_suite(fp8_kv=False)

    def test_03b_fp8_kv_mtp_draft_prefill_cudagraph_and_speculative_lifecycle(self):
        self._run_mtp_draft_prefill_cudagraph_suite(fp8_kv=True)

        # Full-dim fused Target (Ernie55) + ECHO Draft (Ernie55Mtp) speculative
        # lifecycle under 656 B FP8 d_kv: target prefill -> draft prefill ->
        # draft propose -> target verify (q_len=4 partial accept rollback) ->
        # post-verify draft prefill -> target decode past rollback.
        target = Ernie55Model(
            _model_config_from_args(self.t_args),
            None,
            self.t_mw,
            None,
            max_generate_batch_size=8,
        )
        t_cache = FakeKVCache(
            [H_TAGS, D_TAGS],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=self.t_args,
            d_kv_entry_bytes=656,
            stride_pad=0,
            gen_num_per_cycle=4,
        )
        target.initialize(SimpleNamespace(kv_cache=t_cache, is_speculative=True))
        self.assertTrue(bool(target.transformer.use_fused))

        draft = Ernie55MtpModel(
            _model_config_from_args(self.m_args),
            None,
            self.m_mw,
            None,
            max_generate_batch_size=8,
        )
        d_cache = FakeKVCache(
            [D_TAGS],
            kv_itemsize=2,
            num_blocks=24,
            device=self.device,
            args=self.m_args,
            d_kv_entry_bytes=656,
            stride_pad=0,
            gen_num_per_cycle=4,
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
                _build_model_inputs(
                    [t_req],
                    true_toks[:126],
                    [126],
                    [0],
                    is_prefill=True,
                    device=self.device,
                )
            )
            self.assertGreater(
                _cosine_sim(t_pre.hidden_states, bf16_oracle[:126]), 0.995
            )
            d_req.ensure(126)
            d_pre = draft.forward(
                _build_model_inputs(
                    [d_req],
                    true_toks[1:127],
                    [126],
                    [0],
                    is_prefill=True,
                    input_hiddens=t_pre.mtp_target_hidden_states,
                    device=self.device,
                )
            )
            d_req.ensure(127)
            d_prop = draft.forward(
                _build_model_inputs(
                    [d_req],
                    true_toks[127:128],
                    [1],
                    [126],
                    is_prefill=False,
                    input_hiddens=d_pre.mtp_target_hidden_states[-1:],
                    device=self.device,
                )
            )
            self.assertEqual(tuple(d_prop.hidden_states.shape), (1, self.m_args.dim))

            cand = torch.cat([true_toks[126:128], bad_toks[:2]], dim=0)
            _ensure_spec_verify(t_req, 126, 4)
            t_ver = target.forward(
                _build_model_inputs(
                    [t_req],
                    cand,
                    [4],
                    [126],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                )
            )
            _commit_spec_verify(t_req, 128)
            self.assertGreater(
                _cosine_sim(t_ver.hidden_states[:2], bf16_oracle[126:128]), 0.995
            )

            d_req.ensure(128)
            d_post = draft.forward(
                _build_model_inputs(
                    [d_req],
                    true_toks[127:129],
                    [2],
                    [126],
                    is_prefill=True,
                    input_hiddens=t_ver.mtp_target_hidden_states[:2],
                    device=self.device,
                )
            )
            self.assertEqual(tuple(d_post.hidden_states.shape), (2, self.m_args.dim))

            t_req.ensure(129)
            t_dec = target.forward(
                _build_model_inputs(
                    [t_req],
                    true_toks[128:129],
                    [1],
                    [128],
                    is_prefill=False,
                    device=self.device,
                )
            )
            self.assertGreater(
                _cosine_sim(t_dec.hidden_states, bf16_oracle[128:129]), 0.995
            )
            for pool in t_cache.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))
            for pool in d_cache.pools.values():
                self.assertTrue(bool((pool[0] == 0xFF).all().item()))

    def test_04_scope_guard_dp_ep_hooks_and_prewarm_contracts(self):
        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as _fp8_dec,
        )

        t_cfg = _model_config_from_args(self.t_args)
        for bad_cfg in (
            SimpleNamespace(
                tp_size=2,
                tp_rank=0,
                dp_size=1,
                dp_rank=0,
                ep_size=2,
                ep_rank=0,
                prefill_cp_config=None,
                get_attn_tp_size=lambda: 1,
            ),
            SimpleNamespace(
                tp_size=1,
                tp_rank=0,
                dp_size=1,
                dp_rank=0,
                ep_size=1,
                ep_rank=0,
                prefill_cp_config=None,
                get_attn_tp_size=lambda: 2,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "ERNIE55_TP_SHARDING_UNSUPPORTED"):
                Ernie55Model(t_cfg, bad_cfg, self.t_mw, None, max_generate_batch_size=8)

        model, cache = self._make_fused_target(
            num_blocks=12, max_generate_batch_size=16
        )
        hook_log: List[Tuple] = []
        model.transformer.begin_dp_ep_step = lambda local_tokens, *, is_cuda_graph=False, fixed_pad_tokens=None: hook_log.append(
            ("begin", int(local_tokens), bool(is_cuda_graph), fixed_pad_tokens)
        )
        model.transformer.end_dp_ep_step = lambda: hook_log.append(("end",))

        req = FakeRequest(cache)
        req.ensure(16)
        ids = self._ids(16, 901)
        with torch.inference_mode():
            model.forward(
                _build_model_inputs(
                    [req], ids[:8], [8], [0], is_prefill=True, device=self.device
                )
            )
            dec_inp = _build_model_inputs(
                [req],
                ids[8:11],
                [3],
                [8],
                is_prefill=False,
                is_target_verify=True,
                use_device_length_proxy=True,
                device=self.device,
            )
            impl = model.prepare_fmha_impl(dec_inp, is_cuda_graph=True)
            model.forward(dec_inp, fmha_impl=impl)
        self.assertEqual(
            hook_log,
            [("begin", 8, False, None), ("end",), ("begin", 3, True, 16 * 3), ("end",)],
        )

        # Verify EP=8 decode workspace pre-warm uses max_gbs * q_len * ep_size
        seen_max_m: List[int] = []
        orig_ep, orig_ensure = (
            model.transformer.args.ep_size,
            model.transformer.layers[1].moe.ensure_decode_workspace,
        )
        try:
            model.transformer.args.ep_size = 8
            model.transformer.layers[1].moe.ensure_decode_workspace = (
                lambda dev, m: seen_max_m.append(int(m))
            )
            _ = model.prepare_fmha_impl(dec_inp, is_cuda_graph=True)
        finally:
            model.transformer.args.ep_size = orig_ep
            model.transformer.layers[1].moe.ensure_decode_workspace = orig_ensure
        self.assertEqual(seen_max_m, [16 * 3 * 8])

        # Verify prewarm_sched_meta populates _SCHED_META_CACHE with ((B*q_len, 1, 64), k_pad64)
        sentinel_meta = object()
        saved_cache = dict(_fp8_dec._SCHED_META_CACHE)
        _fp8_dec._SCHED_META_CACHE.clear()
        try:
            with (
                mock.patch.object(_fp8_dec, "_FLASH_MLA_FP8_AVAILABLE", True),
                mock.patch.object(_fp8_dec, "is_sm12x", return_value=False),
                mock.patch.object(
                    _fp8_dec,
                    "get_mla_metadata",
                    return_value=(sentinel_meta, None),
                    create=True,
                ),
                mock.patch.object(
                    _fp8_dec,
                    "flash_mla_with_kvcache",
                    return_value=(None, None),
                    create=True,
                ) as mock_mla,
            ):
                _fp8_dec.prewarm_sched_meta(4, 3, 64, 2176, self.device)
                self.assertIs(
                    _fp8_dec._SCHED_META_CACHE[((12, 1, 64), 2176)], sentinel_meta
                )
                self.assertEqual(
                    tuple(mock_mla.call_args.kwargs["q"].shape), (12, 1, 64, 576)
                )
                self.assertEqual(
                    tuple(mock_mla.call_args.kwargs["indices"].shape), (12, 1, 2176)
                )
        finally:
            _fp8_dec._SCHED_META_CACHE.clear()
            _fp8_dec._SCHED_META_CACHE.update(saved_cache)

    def test_05_long_66k_h_kv_gather_grid_and_chunked_d_indexer(self):
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
            _prefill_score_chunk_q,
            ernie_d_fp8_indexer,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _ernie_h_attn_comp_pool_chunk_kernel,
            _ernie_h_attn_kv_gather_kernel,
        )

        # 5a. Regression guard for CUDA gridDim.y <= 65535 at 64K/128K prefill (66048 > 65535)
        num_q_long, n_blk_long = 65536, 512
        max_rows_long, batch_size = num_q_long + n_blk_long, 2
        kv_rot = torch.randn(
            (num_q_long + 128, 512), dtype=torch.bfloat16, device=self.device
        )
        swa_pool = torch.zeros((2, 2 * 512), dtype=torch.bfloat16, device=self.device)
        swa_bt = torch.zeros((batch_size, 1), dtype=torch.int32, device=self.device)
        hca_blocks = n_blk_long + 2
        hca_pool = torch.randn(
            (hca_blocks + 1, 2 * 512), dtype=torch.bfloat16, device=self.device
        )
        hca_bt = torch.zeros(
            (batch_size, hca_blocks // 2 + 1), dtype=torch.int32, device=self.device
        )
        hca_bt[0, : n_blk_long // 2] = torch.arange(
            1, n_blk_long // 2 + 1, dtype=torch.int32, device=self.device
        )
        hca_bt[1, 0] = n_blk_long // 2 + 1
        kv_table_out = torch.empty(
            (max_rows_long + 129, 512), dtype=torch.bfloat16, device=self.device
        )

        _ernie_h_attn_kv_gather_kernel[(max_rows_long, batch_size)](
            torch.tensor([0, num_q_long], dtype=torch.int32, device=self.device),
            torch.tensor([num_q_long, 128], dtype=torch.int32, device=self.device),
            torch.tensor([0, 0], dtype=torch.int32, device=self.device),
            torch.tensor([num_q_long, 128], dtype=torch.int32, device=self.device),
            torch.tensor([0, max_rows_long], dtype=torch.int32, device=self.device),
            torch.tensor(
                [num_q_long, max_rows_long + 128], dtype=torch.int32, device=self.device
            ),
            kv_rot,
            swa_pool,
            swa_bt,
            hca_pool,
            hca_bt,
            kv_table_out,
            batch_size,
            max_rows_long,
            256,
            0,
            kv_rot.stride(0),
            swa_bt.stride(0),
            int(swa_bt.shape[1]),
            256,
            130,
            swa_pool.stride(0),
            hca_bt.stride(0),
            int(hca_bt.shape[1]),
            256,
            2,
            hca_pool.stride(0),
            IS_FIXED_STRIDE=False,
            num_warps=4,
        )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(kv_table_out[0], kv_rot[0]))
        self.assertTrue(torch.equal(kv_table_out[65535], kv_rot[65535]))
        self.assertTrue(torch.equal(kv_table_out[66047], hca_pool[256, 512:1024]))
        self.assertTrue(
            torch.equal(kv_table_out[max_rows_long + 127], kv_rot[num_q_long + 127])
        )
        del kv_rot, kv_table_out, hca_pool

        freqs_ri = torch.zeros((512, 64), dtype=torch.float32, device=self.device)
        freqs_ri[:, 0::2] = 1.0
        st_pool = torch.zeros((2, 256 * 1024), dtype=torch.float32, device=self.device)
        hca_p2 = torch.zeros((2, 2 * 512), dtype=torch.bfloat16, device=self.device)
        _ernie_h_attn_comp_pool_chunk_kernel[(2, 1)](
            torch.tensor([0], dtype=torch.int32, device=self.device),
            torch.tensor([0], dtype=torch.int32, device=self.device),
            torch.tensor([256], dtype=torch.int32, device=self.device),
            torch.randn((256, 1024), dtype=torch.float32, device=self.device),
            torch.ones((512,), dtype=torch.bfloat16, device=self.device),
            freqs_ri,
            st_pool,
            torch.zeros((1, 1), dtype=torch.int32, device=self.device),
            hca_p2,
            torch.tensor([[1]], dtype=torch.int32, device=self.device),
            1,
            2,
            1024,
            512,
            1,
            1,
            256,
            130,
            st_pool.stride(0),
            1,
            1,
            256,
            2,
            hca_p2.stride(0),
            1e-6,
            num_warps=8,
        )
        torch.cuda.synchronize(self.device)
        self.assertGreater(float(hca_p2[1].abs().max().item()), 0.0)

        # 5b. Q-chunked prefill FP8 MQA indexer exact match vs unchunked + 64K/128K cap check
        self.assertEqual(_prefill_score_chunk_q(65536, 65536), 2048)
        self.assertEqual(_prefill_score_chunk_q(131072, 131072), 1024)
        self.assertEqual(_prefill_score_chunk_q(2048, 4096), 2048)

        g = torch.Generator(device=self.device).manual_seed(20261119)
        q_idx = torch.randn((384, 64, 128), generator=g, device=self.device).to(
            torch.bfloat16
        )
        k_idx = torch.randn((384, 128), generator=g, device=self.device).to(
            torch.bfloat16
        )
        hw = torch.rand((384, 64), generator=g, device=self.device) * 0.05
        pos = torch.cat(
            [
                torch.arange(200, dtype=torch.int32, device=self.device),
                torch.arange(184, dtype=torch.int32, device=self.device),
            ]
        )
        cu_q = torch.tensor([0, 200, 384], dtype=torch.int32, device=self.device)
        for tk in (64, 2048):
            idx_full, len_full = ernie_d_fp8_indexer(
                q_idx,
                k_idx,
                hw,
                pos,
                cu_q,
                window_size=32,
                topk=tk,
                force_score=True,
                score_chunk_q=None,
            )
            idx_chunk, len_chunk = ernie_d_fp8_indexer(
                q_idx,
                k_idx,
                hw,
                pos,
                cu_q,
                window_size=32,
                topk=tk,
                force_score=True,
                score_chunk_q=80,
            )
            self.assertTrue(torch.equal(len_full, len_chunk))
            self.assertTrue(torch.equal(idx_full, idx_chunk))

    def test_06_aux_hidden_capture_fusion_parity_cudagraph_and_bench(self):
        from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
            _ernie_capture_aux_hidden_n4_kernel,
            ernie_capture_aux_hidden,
            ernie_mhc_head_rmsnorm,
            ernie_mhc_post_pre_rmsnorm,
            mhc_aux_capture_scope,
            pack_ernie_hc_alpha,
        )

        dim, n_streams, n_slots = 4096, 4, 3
        width = n_streams * dim
        g = torch.Generator(device=self.device).manual_seed(20261125)

        def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
            ua = a.view(torch.uint16).to(torch.int32)
            ub = b.view(torch.uint16).to(torch.int32)
            oa = torch.where(ua >= 0x8000, 0x8000 - ua, ua)
            ob = torch.where(ub >= 0x8000, 0x8000 - ub, ub)
            return int((oa - ob).abs().max().item())

        def _cache_count(kfn) -> int:
            return sum(len(c[0]) for c in kfn.device_caches.values())

        # 1. Standalone ernie_capture_aux_hidden parity, zero recompilation, zero ATen
        aux_warm = torch.empty(
            (16, n_slots * dim), dtype=torch.bfloat16, device=self.device
        )
        x_warm = torch.randn(
            (3, width), dtype=torch.float32, device=self.device, generator=g
        )
        ernie_capture_aux_hidden(
            x_warm, aux_warm, aux_col_offset=0, n=n_streams, dim=dim
        )
        torch.cuda.synchronize(self.device)
        compiled_after_warm = _cache_count(_ernie_capture_aux_hidden_n4_kernel)

        for T in (0, 1, 7, 16, 128, 2048):
            rows_cap = max(T + 4, 8)
            aux_cand = torch.full(
                (rows_cap, n_slots * dim),
                -7.0,
                dtype=torch.bfloat16,
                device=self.device,
            )
            aux_ref = aux_cand.clone()
            for slot in range(n_slots):
                x = torch.randn(
                    (T, width), dtype=torch.float32, device=self.device, generator=g
                )
                ernie_capture_aux_hidden(
                    x, aux_cand, aux_col_offset=slot * dim, n=n_streams, dim=dim
                )
                if T > 0:
                    red = x.view(T, n_streams, dim).mean(dim=1).to(torch.bfloat16)
                    aux_ref[:T, slot * dim : (slot + 1) * dim].copy_(red)
            if T > 0:
                self.assertLessEqual(_bf16_max_ulp(aux_cand[:T], aux_ref[:T]), 1)
            # Tail rows beyond T remain untouched
            self.assertTrue(torch.equal(aux_cand[T:], aux_ref[T:]))

        self.assertEqual(
            _cache_count(_ernie_capture_aux_hidden_n4_kernel),
            compiled_after_warm,
            "ernie_capture_aux_hidden must not recompile across dynamic T or slot offsets",
        )

        # Generic N != 4 check
        x_n2 = torch.randn(
            (5, 2 * dim), dtype=torch.float32, device=self.device, generator=g
        )
        aux_n2 = torch.empty((5, dim), dtype=torch.bfloat16, device=self.device)
        ernie_capture_aux_hidden(x_n2, aux_n2, aux_col_offset=0, n=2, dim=dim)
        ref_n2 = x_n2.view(5, 2, dim).mean(dim=1).to(torch.bfloat16)
        self.assertLessEqual(_bf16_max_ulp(aux_n2, ref_n2), 1)

        # Profiler check: 0 aten:: CUDA kernels inside ernie_capture_aux_hidden
        x_prof = torch.randn(
            (16, width), dtype=torch.float32, device=self.device, generator=g
        )
        aux_prof = torch.empty(
            (16, n_slots * dim), dtype=torch.bfloat16, device=self.device
        )
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for slot in range(n_slots):
                ernie_capture_aux_hidden(
                    x_prof, aux_prof, aux_col_offset=slot * dim, n=n_streams, dim=dim
                )
        cuda_names = [
            e.key for e in prof.key_averages() if e.device_time_total > 0 and e.key
        ]
        aten_cuda = [k for k in cuda_names if "at::native" in k or "aten::" in k]
        self.assertEqual(aten_cuda, [], f"Unexpected ATen CUDA kernels: {aten_cuda}")

        # 2. Fused mHC epilogue (decode Split-K, mid-T, Ozaki prefill, and head epilogue)
        m_out = n_streams * n_streams + 2 * n_streams
        mapping_next = torch.randn(
            (width, m_out), dtype=torch.float32, device=self.device, generator=g
        ) / math.sqrt(width)
        mapping_other = torch.randn(
            (width, m_out), dtype=torch.float32, device=self.device, generator=g
        ) / math.sqrt(width)
        alpha_v = pack_ernie_hc_alpha(
            torch.tensor([0.85], device=self.device),
            torch.tensor([0.65], device=self.device),
            torch.tensor([1.15], device=self.device),
            n=n_streams,
        )
        bias_v = (
            torch.randn((m_out,), dtype=torch.float32, device=self.device, generator=g)
            * 0.2
        )
        gamma_v = (
            torch.ones((dim,), dtype=torch.bfloat16, device=self.device)
            + 0.05
            * torch.randn((dim,), device=self.device, generator=g).to(torch.bfloat16)
        ).contiguous()

        for T_case in (1, 4, 16, 640, 1024):
            x_in = torch.randn(
                (T_case, width), dtype=torch.float32, device=self.device, generator=g
            )
            y_in = torch.randn(
                (T_case, dim), dtype=torch.bfloat16, device=self.device, generator=g
            )
            h_res = (
                torch.eye(n_streams, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .expand(T_case, -1, -1)
                .contiguous()
            )
            h_post = torch.full(
                (T_case, n_streams), 0.5, dtype=torch.float32, device=self.device
            )
            aux_epi = torch.empty(
                (T_case + 2, n_slots * dim), dtype=torch.bfloat16, device=self.device
            )
            aux_standalone = torch.empty_like(aux_epi)

            # Scope must NOT trigger on unrelated mapping_other, MUST trigger on mapping_next
            with mhc_aux_capture_scope(aux_epi, dim, mapping_next) as scope_state:
                _ = ernie_mhc_post_pre_rmsnorm(
                    x_in.clone(),
                    h_res,
                    h_post,
                    y_in,
                    mapping_other,
                    alpha_v,
                    bias_v,
                    gamma_v,
                    n=n_streams,
                    dim=dim,
                    emit_fp8_ue8m0=True,
                )
                self.assertFalse(scope_state.captured)
                x_new, normed_w, hp_w, hr_w, _ = ernie_mhc_post_pre_rmsnorm(
                    x_in.clone(),
                    h_res,
                    h_post,
                    y_in,
                    mapping_next,
                    alpha_v,
                    bias_v,
                    gamma_v,
                    n=n_streams,
                    dim=dim,
                    emit_fp8_ue8m0=True,
                )
                self.assertTrue(scope_state.captured)

            x_new_ref, normed_ref, hp_ref, hr_ref, _ = ernie_mhc_post_pre_rmsnorm(
                x_in.clone(),
                h_res,
                h_post,
                y_in,
                mapping_next,
                alpha_v,
                bias_v,
                gamma_v,
                n=n_streams,
                dim=dim,
                emit_fp8_ue8m0=True,
            )
            self.assertTrue(torch.equal(normed_w, normed_ref))
            self.assertTrue(torch.equal(hp_w, hp_ref))
            self.assertTrue(torch.equal(hr_w, hr_ref))
            ernie_capture_aux_hidden(
                x_new_ref, aux_standalone, aux_col_offset=dim, n=n_streams, dim=dim
            )
            self.assertTrue(
                torch.equal(
                    aux_epi[:T_case, dim : 2 * dim],
                    aux_standalone[:T_case, dim : 2 * dim],
                ),
                f"Fused mHC epilogue aux_out must match standalone Triton bit-exact at T={T_case}",
            )
            ref_pt = (
                x_new_ref.view(T_case, n_streams, dim).mean(dim=1).to(torch.bfloat16)
            )
            self.assertLessEqual(
                _bf16_max_ulp(aux_epi[:T_case, dim : 2 * dim], ref_pt), 1
            )

        # ernie_mhc_pre_rmsnorm + ernie_mhc_head_rmsnorm direct aux_out parity
        fn_head = (
            torch.randn(
                (width, n_streams), dtype=torch.float32, device=self.device, generator=g
            )
            * 0.02
        )
        base_head = torch.zeros((n_streams,), dtype=torch.float32, device=self.device)
        scale_head = torch.tensor([0.5], dtype=torch.float32, device=self.device)
        x_h = torch.randn(
            (16, width), dtype=torch.float32, device=self.device, generator=g
        )
        aux_h = torch.empty(
            (20, n_slots * dim), dtype=torch.bfloat16, device=self.device
        )
        aux_h_ref = torch.empty_like(aux_h)
        out_h = ernie_mhc_head_rmsnorm(
            x_h,
            fn_head,
            base_head,
            scale_head,
            gamma_v,
            n=n_streams,
            dim=dim,
            aux_out=aux_h,
            aux_col_offset=2 * dim,
        )
        out_h_ref = ernie_mhc_head_rmsnorm(
            x_h, fn_head, base_head, scale_head, gamma_v, n=n_streams, dim=dim
        )
        self.assertTrue(torch.equal(out_h, out_h_ref))
        ernie_capture_aux_hidden(
            x_h, aux_h_ref, aux_col_offset=2 * dim, n=n_streams, dim=dim
        )
        self.assertTrue(
            torch.equal(
                aux_h[:16, 2 * dim : 3 * dim], aux_h_ref[:16, 2 * dim : 3 * dim]
            )
        )

        # 3. End-to-end Decode CUDA Graph + Prefill with aux capture on interior (L0) & last (L1) layers
        t_cfg = _model_config_from_args(self.t_args)
        t_cfg.capture_aux_hidden_layer_ids = [0, 1]
        model_cg = Ernie55Model(t_cfg, None, self.t_mw, None, max_generate_batch_size=4)
        model_ge = Ernie55Model(t_cfg, None, self.t_mw, None, max_generate_batch_size=4)
        cache_cg = FakeKVCache(
            [H_TAGS, D_TAGS],
            2,
            24,
            self.device,
            self.t_args,
            stride_pad=0,
            gen_num_per_cycle=4,
        )
        model_cg.initialize(SimpleNamespace(kv_cache=cache_cg, is_speculative=True))
        model_ge.initialize(
            SimpleNamespace(kv_cache=cache_cg.clone_deep(), is_speculative=True)
        )
        B_cg = 2
        with torch.inference_mode():
            reqs_cg = [FakeRequest(cache_cg) for _ in range(B_cg)]
            for b, init_l in enumerate((12, 8)):
                reqs_cg[b].ensure(init_l)
            ids_p = self._ids(20, 9601)
            model_cg.forward(
                _build_model_inputs(
                    reqs_cg, ids_p, [12, 8], [0, 0], is_prefill=True, device=self.device
                )
            )
            aux_pre = model_cg.get_mtp_target_hidden_states(20)
            self.assertIsNotNone(aux_pre)
            assert aux_pre is not None
            self.assertEqual(tuple(aux_pre.shape), (20, 2 * dim))
            self.assertTrue(bool(torch.isfinite(aux_pre).all().item()))

            # Compare prefill aux hidden against standalone eager oracle
            oracle_aux = torch.empty(
                (20, 2 * dim), dtype=torch.bfloat16, device=self.device
            )
            self.eager_target.set_aux_hidden_capture_layer_ids((0, 1))
            try:
                _ = self.eager_target(
                    ids_p,
                    positions=torch.cat(
                        [
                            torch.arange(12, device=self.device),
                            torch.arange(8, device=self.device),
                        ]
                    ),
                    cu_seqlens=torch.tensor(
                        [0, 12, 20], dtype=torch.int64, device=self.device
                    ),
                    apply_lm_head=False,
                    aux_hidden_buf=oracle_aux,
                )
            finally:
                self.eager_target.set_aux_hidden_capture_layer_ids(())
            self.assertGreater(_cosine_sim(aux_pre, oracle_aux), 0.999)

            cache_ge = cache_cg.clone_deep()
            model_ge.kv_cache = cache_ge
            reqs_ge = [FakeRequest(cache_ge) for _ in range(B_cg)]
            for b in range(B_cg):
                reqs_ge[b].tables = copy.deepcopy(reqs_cg[b].tables)
                reqs_cg[b].ensure(14)
                reqs_ge[b].ensure(14)

            static_ids = torch.tensor([11, 22], dtype=torch.int32, device=self.device)
            static_seq_p1 = torch.tensor([13, 9], dtype=torch.int32, device=self.device)
            max_blk = max(
                len(r.tables[t]) for r in reqs_cg for t in cache_cg.group_tags
            )
            static_bts = {}
            by_tag_cg = {}
            for tag in cache_cg.group_tags:
                bt = torch.zeros((B_cg, max_blk), dtype=torch.int32, device=self.device)
                for b in range(B_cg):
                    bt[b, : len(reqs_cg[b].tables[tag])] = torch.tensor(
                        reqs_cg[b].tables[tag], dtype=torch.int32, device=self.device
                    )
                static_bts[tag] = bt
                a = PyAttentionInputs()
                a.is_prefill = False
                a.is_target_verify = False
                a.input_lengths = torch.ones(B_cg, dtype=torch.int32)
                a.sequence_lengths = torch.tensor([12, 8], dtype=torch.int32)
                a.sequence_lengths_plus_1_device = static_seq_p1
                a.kv_cache_kernel_block_id_device = bt
                by_tag_cg[tag] = a
            cg_inp = PyModelInputs(input_ids=static_ids, attention_inputs=by_tag_cg)
            fmha_cg = model_cg.prepare_fmha_impl(cg_inp, is_cuda_graph=True)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = model_cg.forward(cg_inp, fmha_impl=fmha_cg)
            torch.cuda.current_stream(self.device).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                cg_out = model_cg.forward(cg_inp, fmha_impl=fmha_cg)
            torch.cuda.synchronize(self.device)

            # Step 1: mutate tokens at [13, 9] (overwriting warmup/capture slots 12, 8)
            next_ids1 = torch.tensor([33, 44], dtype=torch.int32, device=self.device)
            static_ids.copy_(next_ids1)
            static_seq_p1.copy_(
                torch.tensor([13, 9], dtype=torch.int32, device=self.device)
            )
            fmha_cg.prepare_cuda_graph(cg_inp.attention_inputs)
            graph.replay()
            replay_h1 = cg_out.hidden_states.clone()
            replay_aux1 = model_cg.get_mtp_target_hidden_states(B_cg).clone()

            ge_inp1 = _build_model_inputs(
                reqs_ge,
                next_ids1,
                [1, 1],
                [12, 8],
                is_prefill=False,
                device=self.device,
            )
            fmha_ge1 = model_ge.prepare_fmha_impl(ge_inp1, is_cuda_graph=True)
            ge_out1 = model_ge.forward(ge_inp1, fmha_impl=fmha_ge1)
            ge_aux1 = model_ge.get_mtp_target_hidden_states(B_cg).clone()
            self.assertTrue(torch.equal(replay_h1, ge_out1.hidden_states))
            self.assertTrue(torch.equal(replay_aux1, ge_aux1))

            # Step 2: mutate tokens AND positions to [14, 10]
            next_ids2 = torch.tensor([55, 66], dtype=torch.int32, device=self.device)
            static_ids.copy_(next_ids2)
            static_seq_p1.copy_(
                torch.tensor([14, 10], dtype=torch.int32, device=self.device)
            )
            fmha_cg.prepare_cuda_graph(cg_inp.attention_inputs)
            graph.replay()
            replay_h2 = cg_out.hidden_states.clone()
            replay_aux2 = model_cg.get_mtp_target_hidden_states(B_cg).clone()

            ge_inp2 = _build_model_inputs(
                reqs_ge,
                next_ids2,
                [1, 1],
                [13, 9],
                is_prefill=False,
                device=self.device,
            )
            fmha_ge2 = model_ge.prepare_fmha_impl(ge_inp2, is_cuda_graph=True)
            ge_out2 = model_ge.forward(ge_inp2, fmha_impl=fmha_ge2)
            ge_aux2 = model_ge.get_mtp_target_hidden_states(B_cg).clone()
            self.assertTrue(torch.equal(replay_h2, ge_out2.hidden_states))
            self.assertTrue(torch.equal(replay_aux2, ge_aux2))
            graph.reset()


class TestErnie55OptDPrefillAndRuntimeFlags(unittest.TestCase):
    """Verify P6 zero-sync max_pos bound and ERNIE-5.5 device-owned C++ interop flags."""

    def test_prefill_attention_max_pos_none_avoids_cuda_item_sync(self):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        from rtp_llm.models_py.modules.ernie55.paged_pools import (
            ErniePagedPools,
            block_tables_for,
        )
        from rtp_llm.models_py.modules.ernie55.prefill.forward import (
            d_prefill_attention,
            h_prefill_attention,
        )

        device = torch.device("cuda")
        t_args, t_mw, _, _ = _build_full_model_weights(device)
        target = Ernie55Transformer(t_args, t_mw)
        L0, L1 = 12, 8

        def _make_pools():
            cache = FakeKVCache(
                [H_TAGS, D_TAGS],
                kv_itemsize=2,
                num_blocks=16,
                device=device,
                args=t_args,
                stride_pad=0,
                gen_num_per_cycle=4,
            )
            for tensor in cache.pools.values():
                tensor.zero_()
            req = FakeRequest(cache)
            req.ensure(L0 + L1)
            attn_inputs = _build_model_inputs(
                [req],
                torch.arange(L0, dtype=torch.int32, device=device),
                [L0],
                [0],
                is_prefill=True,
                is_s_padded=True,
                device=device,
            ).attention_inputs
            return (
                req,
                ErniePagedPools(
                    cache,
                    block_tables_for(cache, attn_inputs),
                    t_args,
                    kv_dtype=torch.bfloat16,
                    is_s_padded=True,
                ),
            )

        req_ref, pools_ref = _make_pools()
        req_test, pools_test = _make_pools()
        pos0 = torch.arange(0, L0, dtype=torch.long, device=device)
        reqs0 = [(0, L0, 0)]
        x0 = (torch.randn(L0, t_args.dim, device=device) * 0.1).to(torch.bfloat16)

        pos1 = torch.arange(L0, L0 + L1, dtype=torch.long, device=device)
        reqs1 = [(0, L1, L0)]
        x1 = (torch.randn(L1, t_args.dim, device=device) * 0.1).to(torch.bfloat16)

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(tensor: torch.Tensor):
            if tensor.is_cuda:
                raise AssertionError(
                    "Unexpected CUDA .item() synchronization during prefill attention"
                )
            return orig_item(tensor)

        with torch.inference_mode():
            h_ref0 = h_prefill_attention(
                target.layers[0].attn, x0, pos0, reqs0, pools_ref, 0, max_pos=L0
            )
            d_ref0 = d_prefill_attention(
                target.layers[1].attn, x0, pos0, reqs0, pools_ref, 1, max_pos=L0
            )
            h_ref1 = h_prefill_attention(
                target.layers[0].attn, x1, pos1, reqs1, pools_ref, 0, max_pos=L0 + L1
            )
            d_ref1 = d_prefill_attention(
                target.layers[1].attn, x1, pos1, reqs1, pools_ref, 1, max_pos=L0 + L1
            )

            torch.Tensor.item = _forbid_cuda_item
            try:
                h_out0 = h_prefill_attention(
                    target.layers[0].attn, x0, pos0, reqs0, pools_test, 0, max_pos=None
                )
                d_out0 = d_prefill_attention(
                    target.layers[1].attn, x0, pos0, reqs0, pools_test, 1, max_pos=None
                )
                h_out1 = h_prefill_attention(
                    target.layers[0].attn, x1, pos1, reqs1, pools_test, 0, max_pos=None
                )
                d_out1 = d_prefill_attention(
                    target.layers[1].attn, x1, pos1, reqs1, pools_test, 1, max_pos=None
                )
            finally:
                torch.Tensor.item = orig_item
            self.assertTrue(bool(torch.isfinite(h_out0).all()))
            self.assertTrue(bool(torch.isfinite(h_out1).all()))
            self.assertTrue(torch.equal(h_out0, h_ref0))
            self.assertTrue(torch.equal(d_out0, d_ref0))
            self.assertTrue(torch.equal(h_out1, h_ref1))
            self.assertTrue(torch.equal(d_out1, d_ref1))

    def test_ernie55_target_and_mtp_flags(self):
        t_args = _full_args(max_seq_len=256)
        target = Ernie55Model(
            _model_config_from_args(t_args), None, None, None, max_generate_batch_size=4
        )
        self.assertFalse(target.needs_context_total_kv_length())
        self.assertTrue(target.eager_outputs_owned())
        self.assertFalse(target.needs_host_attention_mirrors())

    def test_aot_update_decode_and_draft_prefill_meta_parity_all_shapes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        from rtp_llm.models_py.model_desc.ernie55 import dspark_model
        from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_attn_ops

        self.assertIsNotNone(fused_attn_ops._CPP_UPDATE_DECODE_GRAPH_META)
        self.assertIsNotNone(fused_attn_ops._CPP_UPDATE_DRAFT_PREFILL_GRAPH_META)
        self.assertIsNotNone(dspark_model._CPP_PADDED_COPY_2D)

        device = torch.device("cuda")
        t_args = _full_args(max_seq_len=2048)
        pools = FakeKVCache(
            [H_TAGS, D_TAGS],
            kv_itemsize=2,
            num_blocks=16,
            device=device,
            args=t_args,
            stride_pad=0,
            gen_num_per_cycle=4,
        )

        def _make_meta(max_bs: int, q_len: int, is_tv: bool, is_dp: bool):
            bt_caps = {tag: 8 for tag in fused_attn_ops.ALL_ERNIE55_TAGS}
            meta = fused_attn_ops.allocate_decode_graph_meta(
                args=t_args,
                kv_cache=pools,
                max_batch_size=max_bs,
                q_len=q_len,
                is_target_verify=is_tv,
                device=device,
                block_table_caps=bt_caps,
                is_draft_prefill=is_dp,
            )
            # Pre-poison outputs so stale values cannot pass silently
            meta.positions_i32.fill_(-99)
            meta.doc_ids_i32.fill_(-99)
            meta.req_start_q_i32.fill_(-99)
            meta.req_len_q_i32.fill_(-99)
            meta.req_prefix_i32.fill_(-99)
            meta.req_seq_end_i32.fill_(-99)
            if meta.h_indices_i32 is not None:
                meta.h_indices_i32.fill_(-99)
            if meta.h_topk_len_i32 is not None:
                meta.h_topk_len_i32.fill_(-99)
            if meta.d_remote_lens_i32 is not None:
                meta.d_remote_lens_i32.fill_(-99)
            if meta.d_zero_offsets_i32 is not None:
                meta.d_zero_offsets_i32.fill_(-99)
            for bt in meta.block_tables.values():
                bt.fill_(-99)
            return meta

        def _assert_meta_eq(got, ref, label: str):
            self.assertTrue(torch.equal(got.positions_i32, ref.positions_i32), label)
            self.assertTrue(torch.equal(got.doc_ids_i32, ref.doc_ids_i32), label)
            self.assertTrue(
                torch.equal(got.req_start_q_i32, ref.req_start_q_i32), label
            )
            self.assertTrue(torch.equal(got.req_len_q_i32, ref.req_len_q_i32), label)
            self.assertTrue(torch.equal(got.req_prefix_i32, ref.req_prefix_i32), label)
            self.assertTrue(
                torch.equal(got.req_seq_end_i32, ref.req_seq_end_i32), label
            )
            if got.h_indices_i32 is not None:
                self.assertTrue(
                    torch.equal(got.h_indices_i32, ref.h_indices_i32), label
                )
                self.assertTrue(
                    torch.equal(got.h_topk_len_i32, ref.h_topk_len_i32), label
                )
            if got.d_remote_lens_i32 is not None:
                self.assertTrue(
                    torch.equal(got.d_remote_lens_i32, ref.d_remote_lens_i32), label
                )
                self.assertTrue(
                    torch.equal(got.d_zero_offsets_i32, ref.d_zero_offsets_i32), label
                )
            for tag in got.block_tables:
                self.assertTrue(
                    torch.equal(got.block_tables[tag], ref.block_tables[tag]),
                    f"{label} tag={tag}",
                )

        for max_bs, src_bs, q_len, is_tv, is_dp in (
            (1, 1, 1, False, False),
            (3, 2, 1, False, False),
            (7, 5, 3, True, False),
            (13, 9, 6, True, False),
            (25, 19, 4, False, False),
            (5, 3, 2, False, True),
            (11, 7, 6, False, True),
            (19, 13, 3, False, True),
        ):
            src_bts = {}
            for k_idx, tag in enumerate(fused_attn_ops.ALL_ERNIE55_TAGS):
                cols = 2 + ((k_idx + src_bs) % 5)
                bt = torch.randint(
                    1, 120, (src_bs, cols), dtype=torch.int32, device=device
                )
                if src_bs >= 2:
                    # Row 1 unallocated (all 0), row last ring-pool with leading 0
                    bt[1].zero_()
                    bt[-1, 0] = 0
                src_bts[tag] = bt
            src_lens = torch.tensor(
                [5 + ((i * 61) % 300) for i in range(src_bs)],
                dtype=torch.int32,
                device=device,
            )
            src_in_lens = (
                torch.tensor(
                    [0 if i == 1 else (1 + (i % q_len)) for i in range(src_bs)],
                    dtype=torch.int32,
                    device=device,
                )
                if is_dp
                else None
            )

            got_meta = _make_meta(max_bs, q_len, is_tv, is_dp)
            ref_meta = _make_meta(max_bs, q_len, is_tv, is_dp)
            fused_attn_ops.update_decode_graph_meta_in_place(
                got_meta,
                src_lens,
                src_bts,
                primary_live_tag=fused_attn_ops.D_KV_TAG,
                src_input_lengths_dev=src_in_lens,
                is_draft_prefill=is_dp,
            )
            with (
                mock.patch.object(
                    fused_attn_ops, "_CPP_UPDATE_DECODE_GRAPH_META", None
                ),
                mock.patch.object(
                    fused_attn_ops, "_CPP_UPDATE_DRAFT_PREFILL_GRAPH_META", None
                ),
            ):
                fused_attn_ops.update_decode_graph_meta_in_place(
                    ref_meta,
                    src_lens,
                    src_bts,
                    primary_live_tag=fused_attn_ops.D_KV_TAG,
                    src_input_lengths_dev=src_in_lens,
                    is_draft_prefill=is_dp,
                )
            _assert_meta_eq(
                got_meta,
                ref_meta,
                f"bs={max_bs} src={src_bs} q={q_len} tv={is_tv} dp={is_dp}",
            )

        # Padded 2D copy AOT vs Triton parity over arbitrary odd shapes + empty src
        for buf_r, buf_c, r, c in ((5, 11, 3, 7), (17, 300, 11, 259), (9, 64, 0, 0)):
            src_2d = (
                torch.randint(1, 500, (r, c), dtype=torch.int32, device=device)
                if r > 0 and c > 0
                else None
            )
            got_dst = torch.full((buf_r, buf_c), -77, dtype=torch.int32, device=device)
            ref_dst = torch.full((buf_r, buf_c), -77, dtype=torch.int32, device=device)
            dspark_model._triton_padded_copy_2d(got_dst, src_2d, r, c)
            with mock.patch.object(dspark_model, "_CPP_PADDED_COPY_2D", None):
                dspark_model._triton_padded_copy_2d(ref_dst, src_2d, r, c)
            self.assertTrue(torch.equal(got_dst, ref_dst))

    def test_d_indexer_prefill_score_chunk_q_sm10x_block_cap(self):
        """SM100 DeepGEMM num_q_blocks <= 16384 row cap bounds both SM10x prefill paths."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        import rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn as dia

        self.assertEqual(
            dia._prefill_score_chunk_q(
                40000,
                512,
                max_elems=dia._MAX_PREFILL_LOGITS_ELEMS_SM10X,
                max_q_rows=16384 * (128 // 64),
            ),
            32768,
        )
        self.assertEqual(
            dia._prefill_score_chunk_q(
                40000,
                100000,
                max_elems=dia._MAX_PREFILL_LOGITS_ELEMS_SM10X,
                max_q_rows=16384 * (128 // 64),
            ),
            21248,
        )

        device = torch.device("cuda")
        num_q, num_k, topk = 40960, 1024, 512
        q_fp8 = torch.zeros((num_q, 64, 128), dtype=torch.float8_e4m3fn, device=device)
        k_fp8 = torch.zeros((num_k, 128), dtype=torch.float8_e4m3fn, device=device)
        k_scale = torch.ones((num_k,), dtype=torch.float32, device=device)
        w_fold = torch.zeros((num_q, 64), dtype=torch.float32, device=device)
        ks = torch.zeros((num_q,), dtype=torch.int32, device=device)
        ke = torch.full((num_q,), num_k, dtype=torch.int32, device=device)
        rl = torch.full((num_q,), num_k, dtype=torch.int32, device=device)

        for max_doc_kv, ks_is_zero in ((512, False), (0, True)):
            seen_q = []

            def _fake_score(q_chunk, *_args, **kwargs):
                seen_q.append(int(q_chunk.shape[0]))
                cols = (
                    max_doc_kv
                    if ("pack_to_row_start" in kwargs and kwargs["pack_to_row_start"])
                    else num_k
                )
                return torch.zeros(
                    (int(q_chunk.shape[0]), cols), dtype=torch.float32, device=device
                )

            with (
                mock.patch.object(dia, "get_sm", return_value=(10, 0)),
                mock.patch.object(dia, "is_sm12x", return_value=False),
                mock.patch.object(dia, "_can_use_sm10x_topk_v3", return_value=True),
                mock.patch.object(dia, "deep_gemm", SimpleNamespace()),
                mock.patch.object(
                    dia,
                    "_get_sm10x_topk_v3_workspace",
                    return_value=torch.empty(0, device=device),
                ),
                mock.patch.object(
                    dia, "_score_mqa_logits_raw", side_effect=_fake_score
                ),
                mock.patch.object(
                    dia,
                    "rtp_llm_ops",
                    SimpleNamespace(topk_v3=lambda *_a, **_kw: None),
                ),
            ):
                top_idx, _ = dia._score_and_select_remote_topk_impl(
                    q_fp8,
                    k_fp8,
                    k_scale,
                    w_fold,
                    ks,
                    ke,
                    rl,
                    topk=topk,
                    max_doc_kv=max_doc_kv,
                    ks_is_zero=ks_is_zero,
                )
            self.assertEqual(tuple(top_idx.shape), (num_q, topk))
            self.assertEqual(seen_q, [32768, 8192])


if __name__ == "__main__":
    unittest.main()
