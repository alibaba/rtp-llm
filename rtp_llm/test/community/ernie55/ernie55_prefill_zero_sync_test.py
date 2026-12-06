"""Zero-sync verification tests for ERNIE-5.5 prefill forward and profiler trace.

Verifies that ERNIE-5.5 prefill runs with zero ``cudaStreamSynchronize``, zero
``cudaDeviceSynchronize``, and zero Pageable HtoD / blocking DtoH transfers:

1. Real multi-layer fused ``Ernie55Model`` prefill (``B=1`` and ``B=2`` with
   prefix lengths, DeepGEMM FP8 linear/attention/indexer/mHC/MoE kernels) under
   ``torch.profiler`` Chrome trace inspection and CUDA ``.item()`` guard.
2. 42-layer ``forward_prefill`` with ``ErnieFusedLatentMoe``-style MegaMoE
   chunking + CPU Gloo ``collective_torch._stage_gloo_group`` enters
   ``synchronized_moe_chunk_plan`` once (1 CPU Gloo ``all_reduce``, 0 per-layer
   collectives, 0 CUDA syncs), including idle ``T=0`` DP ranks.
3. Device-only ``B=1`` prefill metadata and CP ``global_positions`` pinned HtoD.
4. ``ErnieDpEpDispatcher`` reuse of ``collective_torch._stage_gloo_group`` when
   ``world_size > ep_size``.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.profiler import ProfilerActivity

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
from rtp_llm.models_py.modules.ernie55.fused_moe import dp_ep_dispatcher as _disp_mod
from rtp_llm.models_py.modules.ernie55.fused_moe.dp_ep_dispatcher import (
    ErnieDpEpDispatcher,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8 import (
    ErnieFusedLatentMoe,
)
from rtp_llm.models_py.modules.ernie55.prefill import forward as prefill_forward
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
    build_fused_cp_prefill_meta,
    build_fused_prefill_meta,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import chunked_layer
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.rebalance import (
    MegaMoePrefillRebalancer,
    needs_ep_input_rebalance,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    H_TAGS,
    FakeKVCache,
    FakeRequest,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_layer_weights as _sf_build_layer_weights,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_model_inputs as _sf_build_model_inputs,
)
from rtp_llm.test.community.ernie55.synth_fixtures import d_indexer_hadamard_fp32_ref
from rtp_llm.test.community.ernie55.synth_fixtures import full_args as _sf_full_args
from rtp_llm.test.community.ernie55.synth_fixtures import fwht_fp32
from rtp_llm.test.community.ernie55.synth_fixtures import (
    model_config_from_args as _model_config_from_args,
)
from rtp_llm.utils.model_weight import W


def _test_args(max_seq_len: int = 2048):
    return _sf_full_args(is_mtp=False, max_seq_len=max_seq_len, vocab_size=1024)


def _build_layer_weights(args, is_h_dense: bool, seed: int, device: torch.device):
    return _sf_build_layer_weights(
        args, is_h_dense, seed, device, jitter_attn_norm=False
    )


def _build_prefill_inputs(
    reqs: Sequence[FakeRequest],
    input_ids: torch.Tensor,
    input_lengths: Sequence[int],
    prefix_lengths: Sequence[int],
    device: torch.device,
) -> PyModelInputs:
    return _sf_build_model_inputs(
        reqs,
        input_ids,
        input_lengths,
        prefix_lengths,
        is_prefill=True,
        is_target_verify=False,
        is_s_padded=False,
        use_device_length_proxy=False,
        auto_proxy_large_batch=False,
        device=device,
    )


def _trace_sync_and_copy_counts_raw(trace_json_path: str) -> Dict[str, int]:
    with open(trace_json_path, "r", encoding="utf-8") as fh:
        trace = json.load(fh)
    counts = {
        "cudaStreamSynchronize": 0,
        "cudaDeviceSynchronize": 0,
        "cudaEventSynchronize": 0,
        "pageable_htod": 0,
        "dtoh": 0,
    }
    for ev in trace["traceEvents"] if "traceEvents" in trace else ():
        name = ev["name"] if "name" in ev else ""
        if name == "cudaStreamSynchronize":
            counts["cudaStreamSynchronize"] += 1
        elif name == "cudaDeviceSynchronize":
            counts["cudaDeviceSynchronize"] += 1
        elif name == "cudaEventSynchronize":
            counts["cudaEventSynchronize"] += 1
        elif "Memcpy HtoD (Pageable" in name:
            counts["pageable_htod"] += 1
        elif "Memcpy DtoH" in name:
            counts["dtoh"] += 1
    return counts


_PROFILER_TOOLCHAIN_FLOOR: Dict[str, Optional[Dict[str, int]]] = {"floor": None}


def _profile_empty_window_counts() -> Dict[str, int]:
    """Calibrate the profiler's own teardown noise once per process.

    Stopping a CUDA profiling window makes torch/kineto drain CUPTI activity
    buffers with one ``cudaDeviceSynchronize`` (no external correlation, at
    the window tail). Measure that fixed floor with an empty window so
    user-code syncs remain countable at exact zero; every count above the
    floor is production code.
    """
    cached = _PROFILER_TOOLCHAIN_FLOOR["floor"]
    if cached is not None:
        return cached
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "empty_window.json")
        with torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            # One tiny kernel so the window is representative of the measured
            # windows (CUPTI records GPU activity, so the teardown drain runs).
            _ = torch.ones(1, device="cuda") + 1
        torch.cuda.synchronize()
        prof.export_chrome_trace(path)
        floor = _trace_sync_and_copy_counts_raw(path)
    _PROFILER_TOOLCHAIN_FLOOR["floor"] = floor
    return floor


def _trace_sync_and_copy_counts(trace_json_path: str) -> Dict[str, int]:
    raw = _trace_sync_and_copy_counts_raw(trace_json_path)
    floor = _profile_empty_window_counts()
    return {key: raw[key] - (floor[key] if key in floor else 0) for key in raw}


class Ernie55PrefillZeroSyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for ernie55_prefill_zero_sync_test")
        cls.device = torch.device("cuda:0")
        args = _test_args()
        g = torch.Generator(device="cpu").manual_seed(2026)
        n, c = args.hc_mult, args.dim
        gw = {
            W.embedding: (torch.randn(args.vocab_size, c, generator=g) * 1.15).to(
                device=cls.device, dtype=torch.bfloat16
            ),
            W.lm_head: (torch.randn(args.vocab_size, c, generator=g) * 0.15).to(
                device=cls.device, dtype=torch.bfloat16
            ),
            W.final_ln_gamma: torch.ones(c, dtype=torch.bfloat16, device=cls.device),
            W.ernie_hc_head_fn: (torch.randn(n * c, n, generator=g) * 0.02).to(
                cls.device
            ),
            W.ernie_hc_head_base: torch.zeros(n, device=cls.device),
            W.ernie_hc_head_scale: torch.tensor([0.5], device=cls.device),
        }
        mw = SimpleNamespace(
            global_weights=gw,
            weights=[
                _build_layer_weights(args, True, 500, cls.device),
                _build_layer_weights(args, False, 900, cls.device),
            ],
        )
        Ernie55Model._reset_mtp_hidden_for_test()
        cls.args = args
        cls.model = Ernie55Model(
            _model_config_from_args(args), None, mw, None, max_generate_batch_size=8
        )
        cls.cache = FakeKVCache(
            [H_TAGS, D_TAGS],
            kv_itemsize=2,
            num_blocks=48,
            device=cls.device,
            args=args,
            stride_pad=96,
            gen_num_per_cycle=4,
        )
        cls.model.initialize(SimpleNamespace(kv_cache=cls.cache, is_speculative=False))
        assert cls.model.transformer.use_fused

    def test_01_fused_model_prefill_profiler_zero_sync(self) -> None:
        torch.cuda.synchronize(self.device)
        req0 = FakeRequest(self.cache)
        req1 = FakeRequest(self.cache)
        req0.ensure(192)
        req1.ensure(256)

        ids_warm_1 = torch.randint(
            0, self.args.vocab_size, (64,), device=self.device, dtype=torch.int64
        )
        ids_warm_1b = torch.randint(
            0, self.args.vocab_size, (128,), device=self.device, dtype=torch.int64
        )
        ids_warm_2 = torch.randint(
            0, self.args.vocab_size, (80,), device=self.device, dtype=torch.int64
        )
        ids_meas = torch.randint(
            0, self.args.vocab_size, (80,), device=self.device, dtype=torch.int64
        )
        with torch.inference_mode():
            _ = self.model.forward(
                _build_prefill_inputs([req0], ids_warm_1, [64], [0], self.device)
            )
            _ = self.model.forward(
                _build_prefill_inputs([req1], ids_warm_1b, [128], [0], self.device)
            )
            _ = self.model.forward(
                _build_prefill_inputs(
                    [req0, req1], ids_warm_2, [32, 48], [64, 128], self.device
                )
            )
        inp_meas = _build_prefill_inputs(
            [req0, req1],
            ids_meas,
            [32, 48],
            [96, 176],
            self.device,
        )
        torch.cuda.synchronize(self.device)

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(tensor: torch.Tensor):
            if tensor.is_cuda:
                raise AssertionError("Unexpected CUDA .item() during ERNIE prefill")
            return orig_item(tensor)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "ernie55_fused_prefill.json")
            torch.Tensor.item = _forbid_cuda_item
            try:
                with torch.inference_mode():
                    with torch.profiler.profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        record_shapes=False,
                    ) as prof:
                        out = self.model.forward(inp_meas).hidden_states
            finally:
                torch.Tensor.item = orig_item
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        self.assertEqual(tuple(out.shape), (80, self.args.dim))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(counts["cudaStreamSynchronize"], 0, counts)
        self.assertEqual(counts["cudaDeviceSynchronize"], 0, counts)
        self.assertEqual(counts["cudaEventSynchronize"], 0, counts)
        self.assertEqual(counts["pageable_htod"], 0, counts)
        self.assertEqual(counts["dtoh"], 0, counts)

    def test_02_42_layer_megamoe_prefill_one_gloo_sync_zero_cuda_sync(self) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            run_moe_chunks,
        )

        dim = 64
        cap = 16384
        chunk_calls_per_layer: List[List[Tuple[int, int]]] = []

        class _FakeMegaLayer(torch.nn.Module):
            def __init__(self, layer_id: int, is_moe: bool) -> None:
                super().__init__()
                self.layer_id = layer_id
                self.is_h = layer_id % 6 == 0
                self.use_fused = True
                self.stream_dtype = torch.float32
                self._attn_map_f32 = None
                self.attn = SimpleNamespace(
                    forward_paged=lambda normed, _lid, _kv, _meta, x_prequant=None: normed
                )
                self.moe = SimpleNamespace(_mega_moe_enabled=True) if is_moe else None

            def forward_with_attn(
                self,
                h: torch.Tensor,
                fn,
                *,
                is_decode: bool = False,
                attn_accepts_prequant: bool = True,
                prefetched_attn_pre=None,
                next_attn_pre_params=None,
            ) -> torch.Tensor:
                _ = fn(h, None)
                if self.moe is None:
                    return h
                calls: List[Tuple[int, int]] = []
                chunk_calls_per_layer.append(calls)

                def _call_chunk(start: int, end: int, _out: Optional[torch.Tensor]):
                    calls.append((start, end))
                    return h[start:end]

                return run_moe_chunks(
                    h,
                    cap,
                    _call_chunk,
                    is_decode_forward=is_decode,
                )

        layers = [_FakeMegaLayer(i, i > 0) for i in range(42)]
        fake_transformer = SimpleNamespace(
            use_fused=True,
            embed=torch.empty(16, dim, dtype=torch.bfloat16, device=self.device),
            args=SimpleNamespace(dim=dim, n_layers=42, norm_eps=1e-6),
            n=1,
            layers=layers,
            embed_streams_forward=lambda ids: torch.ones(
                (int(ids.numel()), dim), dtype=torch.bfloat16, device=ids.device
            ),
            head_hidden_forward=lambda h, return_pre_hc=False, **_kwargs: (
                (h, h) if return_pre_hc else h
            ),
        )
        attn = SimpleNamespace(
            is_prefill=True,
            is_s_padded=False,
            input_lengths=None,
            input_lengths_device=None,
            prefix_lengths=None,
            prefix_lengths_device=None,
            kv_cache_kernel_block_id=None,
            kv_cache_kernel_block_id_device=None,
            cache_store_writer=None,
        )
        fake_meta = SimpleNamespace(
            positions_i32=torch.empty(0, dtype=torch.int32, device=self.device)
        )
        gloo_pg = object()
        gloo_calls: List[Tuple[str, torch.dtype, object]] = []

        def _fake_gloo_reduce(tensor: torch.Tensor, op=None, group=None):
            gloo_calls.append((tensor.device.type, tensor.dtype, group))
            tensor.fill_(65536)

        ids_warm = torch.empty((0,), dtype=torch.int32, device=self.device)
        ids_cpu = torch.arange(256, dtype=torch.int32)

        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", gloo_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "all_reduce", side_effect=_fake_gloo_reduce),
            mock.patch.object(
                prefill_forward, "primary_attention_inputs", return_value=attn
            ),
            mock.patch.object(
                prefill_forward,
                "_get_fused_prefill_ops",
                return_value=(
                    None,
                    None,
                    None,
                    lambda *_a, **_kw: fake_meta,
                    lambda *_a, **_kw: fake_meta,
                    None,
                ),
            ),
        ):
            # Idle DP=0 rank warmup + measured 256-token rank (peer has 65536 -> 4 chunks)
            _ = prefill_forward.forward_prefill(
                fake_transformer, None, ids_warm, {"d_kv": attn}
            )
            gloo_calls.clear()
            chunk_calls_per_layer.clear()

        # The profiler must start BEFORE the dist mocks: torch's profiler
        # queries torch.distributed at start and the mocked "initialized"
        # state without a default group crashes it (baseline-test precedent).
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "ernie55_42l_megamoe.json")
            with torch.profiler.profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                with (
                    mock.patch.object(collective_torch, "_stage_gloo_group", gloo_pg),
                    mock.patch.object(dist, "is_available", return_value=True),
                    mock.patch.object(dist, "is_initialized", return_value=True),
                    mock.patch.object(
                        dist, "all_reduce", side_effect=_fake_gloo_reduce
                    ),
                    mock.patch.object(
                        prefill_forward, "primary_attention_inputs", return_value=attn
                    ),
                    mock.patch.object(
                        prefill_forward,
                        "_get_fused_prefill_ops",
                        return_value=(
                            None,
                            None,
                            None,
                            lambda *_a, **_kw: fake_meta,
                            lambda *_a, **_kw: fake_meta,
                            None,
                        ),
                    ),
                ):
                    out = prefill_forward.forward_prefill(
                        fake_transformer, None, ids_cpu, {"d_kv": attn}
                    )
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        # Must run exactly ONE CPU Gloo collective across all 41 MoE layers (not 41/82!)
        self.assertEqual(len(gloo_calls), 1)
        self.assertEqual(gloo_calls[0], ("cpu", torch.int64, gloo_pg))
        self.assertEqual(len(chunk_calls_per_layer), 41)
        expected_chunks = [(0, 256), (256, 256), (256, 256), (256, 256)]
        for calls in chunk_calls_per_layer:
            self.assertEqual(calls, expected_chunks)
        self.assertEqual(tuple(out.shape), (256, dim))
        self.assertEqual(counts["cudaStreamSynchronize"], 0, counts)
        self.assertEqual(counts["cudaDeviceSynchronize"], 0, counts)
        self.assertEqual(counts["cudaEventSynchronize"], 0, counts)
        self.assertEqual(counts["pageable_htod"], 0, counts)
        self.assertEqual(counts["dtoh"], 0, counts)

    def test_03_prefill_meta_device_only_b1_and_cp_pinned_zero_sync(self) -> None:
        torch.cuda.synchronize(self.device)
        req0 = FakeRequest(self.cache)
        req0.ensure(64)
        bt = torch.tensor([req0.tables["d_kv"]], dtype=torch.int32)
        bt_by_tag = {}
        for tag in self.cache.group_tags:
            row = req0.tables[tag]
            t = torch.tensor([row], dtype=torch.int32)
            a = PyAttentionInputs()
            a.is_prefill = True
            a.is_s_padded = False
            a.input_lengths = torch.empty(0, dtype=torch.int32)
            a.prefix_lengths = torch.empty(0, dtype=torch.int32)
            a.kv_cache_kernel_block_id = t
            a.kv_cache_kernel_block_id_device = t.to(self.device)
            bt_by_tag[tag] = SimpleNamespace(
                is_prefill=True,
                is_s_padded=False,
                input_lengths=a.input_lengths,
                input_lengths_device=torch.tensor(
                    [32], dtype=torch.int32, device=self.device
                ),
                prefix_lengths=torch.tensor([16], dtype=torch.int32),
                prefix_lengths_device=torch.tensor(
                    [16], dtype=torch.int32, device=self.device
                ),
                kv_cache_kernel_block_id=t,
                kv_cache_kernel_block_id_device=a.kv_cache_kernel_block_id_device,
                kv_cache_block_id=t,
            )
        _ = bt  # keep ref clean

        cp_ctx = SimpleNamespace(
            seq_len_full=64,
            prefix_length=0,
            input_lengths_global_host=[64],
            prefix_lengths_host=[0],
            input_lengths_global=torch.tensor(
                [64], dtype=torch.int32, device=self.device
            ),
            prefix_lengths=torch.tensor([0], dtype=torch.int32, device=self.device),
            global_positions=torch.arange(32, dtype=torch.int32),
            req_id_per_token=torch.zeros(32, dtype=torch.int32),
        )
        # Warmup Triton meta kernels outside profiler window
        _ = build_fused_prefill_meta(self.args, self.cache, bt_by_tag, 32, self.device)
        _ = build_fused_cp_prefill_meta(
            self.args, self.cache, bt_by_tag, cp_ctx, 32, self.device
        )
        torch.cuda.synchronize(self.device)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "meta_zero_sync.json")
            with torch.profiler.profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                m_std = build_fused_prefill_meta(
                    self.args, self.cache, bt_by_tag, 32, self.device
                )
                m_cp = build_fused_cp_prefill_meta(
                    self.args, self.cache, bt_by_tag, cp_ctx, 32, self.device
                )
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        self.assertEqual(m_std.num_tokens, 32)
        self.assertEqual(m_cp.num_tokens, 64)
        self.assertEqual(counts["cudaStreamSynchronize"], 0, counts)
        self.assertEqual(counts["pageable_htod"], 0, counts)
        self.assertEqual(counts["dtoh"], 0, counts)

    def test_04_dp_ep_dispatcher_reuses_stage_gloo_group_when_world_gt_ep(self) -> None:
        stage_pg = mock.MagicMock(spec=dist.ProcessGroup)
        stage_gloo = mock.MagicMock(spec=dist.ProcessGroup)
        stage_gloo.size.return_value = 4
        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", stage_gloo),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_world_size", return_value=8),
            mock.patch.object(
                _disp_mod.collective_torch, "_get_group", return_value=stage_pg
            ),
        ):
            disp = ErnieDpEpDispatcher(
                ep_size=4, ep_rank=0, latent_dim=2048, topk=10, device=self.device
            )
            self.assertIs(disp._cpu_group, stage_gloo)
            self.assertIs(disp.process_group, stage_pg)

    def test_05_d_indexer_hadamard_fp32_ref_zero_sync_and_exact_parity(self) -> None:
        torch.cuda.synchronize(self.device)
        g = torch.Generator(device="cpu").manual_seed(77)
        # Ragged multi-doc: short (rem <= topk), empty doc, long (rem > topk), prefix KV, small pos
        cu_q_list = [0, 6, 6, 30, 38]
        cu_kv_list = [0, 8, 12, 48, 56]
        num_q = cu_q_list[-1]
        num_k = cu_kv_list[-1]
        heads, hdim = 8, 64
        window_size, topk = 6, 8

        q_idx = torch.randn(num_q, heads, hdim, generator=g).to(
            device=self.device, dtype=torch.bfloat16
        )
        k_idx = torch.randn(num_k, hdim, generator=g).to(
            device=self.device, dtype=torch.bfloat16
        )
        head_weights = torch.randn(num_q, heads, generator=g).to(
            device=self.device, dtype=torch.float32
        )
        q_pos = torch.cat(
            [
                torch.arange(2, 8, dtype=torch.int32),
                torch.arange(10, 34, dtype=torch.int32),
                torch.arange(0, 8, dtype=torch.int32),
            ]
        ).to(self.device)
        cu_seqlens_q = torch.tensor(cu_q_list, dtype=torch.int32, device=self.device)
        cu_seqlens_kv = torch.tensor(cu_kv_list, dtype=torch.int32, device=self.device)

        # Warmup once
        _ = d_indexer_hadamard_fp32_ref(
            q_idx,
            k_idx,
            head_weights,
            q_pos,
            cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            window_size=window_size,
            topk=topk,
            return_scores=True,
        )
        torch.cuda.synchronize(self.device)

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(tensor: torch.Tensor):
            if tensor.is_cuda:
                raise AssertionError(
                    "Unexpected CUDA .item() in d_indexer_hadamard_fp32_ref"
                )
            return orig_item(tensor)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "d_indexer_ref.json")
            torch.Tensor.item = _forbid_cuda_item
            try:
                with torch.profiler.profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                ) as prof:
                    out_idx, out_len, masked = d_indexer_hadamard_fp32_ref(
                        q_idx,
                        k_idx,
                        head_weights,
                        q_pos,
                        cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        window_size=window_size,
                        topk=topk,
                        return_scores=True,
                    )
            finally:
                torch.Tensor.item = orig_item
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        self.assertEqual(counts["cudaStreamSynchronize"], 0, counts)
        self.assertEqual(counts["pageable_htod"], 0, counts)
        self.assertEqual(counts["dtoh"], 0, counts)

        # Exact scalar loop check on identical unmasked scores
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
            _align_sparse_k,
        )

        raw = torch.einsum(
            "th,ths->ts",
            head_weights.float(),
            torch.relu(
                torch.einsum(
                    "thd,sd->ths", fwht_fp32(q_idx.float()), fwht_fp32(k_idx.float())
                )
            ),
        ) * float(128.0**-0.5)
        k_pad64 = _align_sparse_k(topk + window_size, self.device)
        ref_idx = torch.full(
            (num_q, 1, k_pad64), -1, dtype=torch.int32, device=self.device
        )
        ref_len = torch.zeros((num_q,), dtype=torch.int32, device=self.device)
        ref_masked = torch.full_like(raw, float("-inf"))
        pos_cpu = q_pos.cpu().tolist()
        for d in range(len(cu_q_list) - 1):
            q_lo, q_hi = cu_q_list[d], cu_q_list[d + 1]
            kv_lo, kv_hi = cu_kv_list[d], cu_kv_list[d + 1]
            doc_kv_len = kv_hi - kv_lo
            for t in range(q_lo, q_hi):
                p = pos_cpu[t]
                rem_len = min(max(0, p - window_size + 1), doc_kv_len)
                if rem_len > 0:
                    ref_masked[t, kv_lo : kv_lo + rem_len] = raw[
                        t, kv_lo : kv_lo + rem_len
                    ]
                if rem_len <= topk:
                    rem_i = torch.arange(
                        kv_lo, kv_lo + rem_len, dtype=torch.int32, device=self.device
                    )
                else:
                    _, top_loc = torch.topk(
                        raw[t, kv_lo : kv_lo + rem_len], k=topk, dim=-1
                    )
                    rem_i = (top_loc + kv_lo).to(torch.int32)
                w_lo = max(0, p - window_size + 1)
                w_hi = min(p, doc_kv_len - 1)
                w_len = max(0, w_hi - w_lo + 1)
                win_i = torch.arange(
                    kv_lo + w_lo,
                    kv_lo + w_lo + w_len,
                    dtype=torch.int32,
                    device=self.device,
                )
                comb = torch.cat([rem_i, win_i], dim=0)
                cnt = int(comb.numel())
                ref_idx[t, 0, :cnt] = comb
                ref_len[t] = cnt

        self.assertTrue(torch.equal(out_len, ref_len))
        self.assertTrue(torch.equal(out_idx, ref_idx))
        self.assertTrue(torch.equal(torch.isinf(masked), torch.isinf(ref_masked)))
        self.assertTrue(
            torch.equal(
                masked[masked != float("-inf")], ref_masked[ref_masked != float("-inf")]
            )
        )

    def test_06_prefill_meta_b12_and_device_only_ctx_kv_zero_sync(self) -> None:
        torch.cuda.synchronize(self.device)
        # Case A: B=12 (>8 batch triggers _copy_i32_to_device) with host lengths
        B = 12
        reqs_b12 = [FakeRequest(self.cache) for _ in range(B)]
        for r in reqs_b12:
            r.ensure(32)
        ids_b12 = torch.arange(B * 16, dtype=torch.int64, device=self.device)
        inp_b12 = _build_prefill_inputs(
            reqs_b12, ids_b12, [16] * B, [8] * B, self.device
        )

        # Case B: True device-only B=1 with context_total_kv_length (48 = 32 + 16)
        req_dev = reqs_b12[0]
        bt_dev = {}
        for tag in self.cache.group_tags:
            t = torch.tensor([req_dev.tables[tag]], dtype=torch.int32)
            bt_dev[tag] = SimpleNamespace(
                is_prefill=True,
                is_s_padded=False,
                input_lengths=torch.empty(0, dtype=torch.int32),
                input_lengths_device=torch.tensor(
                    [32], dtype=torch.int32, device=self.device
                ),
                prefix_lengths=torch.empty(0, dtype=torch.int32),
                prefix_lengths_device=torch.tensor(
                    [16], dtype=torch.int32, device=self.device
                ),
                context_total_kv_length=48,
                kv_cache_kernel_block_id=t,
                kv_cache_kernel_block_id_device=t.to(self.device),
                kv_cache_block_id=t,
            )

        # Case C: CP B=1 without prefix_lengths_host (CUDA prefix_lengths on device)
        cp_ctx_dev = SimpleNamespace(
            seq_len_full=48,
            prefix_length=16,
            input_lengths_global_host=[48],
            prefix_lengths_host=None,
            input_lengths_global=torch.tensor(
                [48], dtype=torch.int32, device=self.device
            ),
            prefix_lengths=torch.tensor([16], dtype=torch.int32, device=self.device),
            global_positions=torch.arange(16, 40, dtype=torch.int32),
            req_id_per_token=torch.zeros(24, dtype=torch.int32),
        )

        # Warmup outside profiler
        _ = build_fused_prefill_meta(
            self.args, self.cache, inp_b12.attention_inputs, B * 16, self.device
        )
        _ = build_fused_prefill_meta(self.args, self.cache, bt_dev, 32, self.device)
        _ = build_fused_cp_prefill_meta(
            self.args, self.cache, bt_dev, cp_ctx_dev, 24, self.device
        )
        torch.cuda.synchronize(self.device)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "meta_b12_ctxkv.json")
            with torch.profiler.profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                m_b12 = build_fused_prefill_meta(
                    self.args, self.cache, inp_b12.attention_inputs, B * 16, self.device
                )
                m_dev = build_fused_prefill_meta(
                    self.args, self.cache, bt_dev, 32, self.device
                )
                m_cp = build_fused_cp_prefill_meta(
                    self.args, self.cache, bt_dev, cp_ctx_dev, 24, self.device
                )
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        self.assertEqual(m_b12.num_tokens, B * 16)
        self.assertEqual(m_dev.num_tokens, 32)
        self.assertEqual(m_cp.num_tokens, 48)
        self.assertEqual(int(m_dev.req_prefix_i32[0].cpu().item()), 16)
        self.assertEqual(int(m_cp.req_prefix_i32[0].cpu().item()), 16)
        self.assertEqual(counts["cudaStreamSynchronize"], 0, counts)
        self.assertEqual(counts["pageable_htod"], 0, counts)
        self.assertEqual(counts["dtoh"], 0, counts)

    def test_07_sm103_before_after_prefill_zero_sync_parity_and_perf(self) -> None:
        torch.cuda.synchronize(self.device)
        B = 8
        seq_len = 96
        prefix_len = 32
        T = B * seq_len
        reqs = [FakeRequest(self.cache) for _ in range(B)]
        for r in reqs:
            r.ensure(seq_len + prefix_len)
        prefix_ids = torch.randint(
            0,
            self.args.vocab_size,
            (B * prefix_len,),
            device=self.device,
            dtype=torch.int64,
        )
        with torch.inference_mode():
            _ = self.model.forward(
                _build_prefill_inputs(
                    reqs, prefix_ids, [prefix_len] * B, [0] * B, self.device
                )
            )
        ids = torch.randint(
            0, self.args.vocab_size, (T,), device=self.device, dtype=torch.int64
        )
        inp = _build_prefill_inputs(
            reqs, ids, [seq_len] * B, [prefix_len] * B, self.device
        )

        gloo_pg = object()
        sync_counter = {"gloo": 0}

        def _fake_gloo_reduce(tensor: torch.Tensor, op=None, group=None):
            sync_counter["gloo"] += 1
            return None

        # Pre-fix simulation inputs (device-only lengths forcing old .to("cpu") + per-layer CUDA sync)
        il_dev = torch.tensor([seq_len] * B, dtype=torch.int32, device=self.device)
        pl_dev = torch.tensor([prefix_len] * B, dtype=torch.int32, device=self.device)

        def _pre_fix_simulated_step() -> torch.Tensor:
            # Simulates pre-fix: host metadata D2H (.to("cpu")), pageable H2D, + 2 CUDA scalar syncs
            _ = il_dev.to("cpu").tolist()
            _ = pl_dev.to("cpu").tolist()
            _ = torch.tensor([seq_len] * B, dtype=torch.int32).to(self.device)
            _ = (
                torch.tensor([T, 0], dtype=torch.int64, device=self.device)
                .to("cpu")
                .tolist()
            )
            out = self.model.forward(inp).hidden_states
            _ = torch.tensor([T], dtype=torch.int64, device=self.device).item()
            return out

        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", gloo_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "all_reduce", side_effect=_fake_gloo_reduce),
        ):
            with torch.inference_mode():
                # Warm up Triton/JIT caches before measuring sync/Gloo counts
                _ = _pre_fix_simulated_step()
                _ = self.model.forward(inp).hidden_states
                torch.cuda.synchronize(self.device)
                before_out = _pre_fix_simulated_step()
                sync_counter["gloo"] = 0
                after_out = self.model.forward(inp).hidden_states
                torch.cuda.synchronize(self.device)
                after_gloo_per_step = sync_counter["gloo"]

        # Capture profiler trace on Before vs After single step
        with tempfile.TemporaryDirectory() as tmpdir:
            tr_before = os.path.join(tmpdir, "before.json")
            tr_after = os.path.join(tmpdir, "after.json")
            with torch.inference_mode():
                with torch.profiler.profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ) as pb:
                    _ = _pre_fix_simulated_step()
                torch.cuda.synchronize(self.device)
                pb.export_chrome_trace(tr_before)
                # Profiler starts BEFORE the dist mocks (torch's profiler
                # queries torch.distributed at start; the mocked state has no
                # default process group).
                with torch.profiler.profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ) as pa:
                    with (
                        mock.patch.object(
                            collective_torch, "_stage_gloo_group", gloo_pg
                        ),
                        mock.patch.object(dist, "is_available", return_value=True),
                        mock.patch.object(dist, "is_initialized", return_value=True),
                        mock.patch.object(
                            dist, "all_reduce", side_effect=_fake_gloo_reduce
                        ),
                    ):
                        _ = self.model.forward(inp).hidden_states
                torch.cuda.synchronize(self.device)
                pa.export_chrome_trace(tr_after)
            before_counts = _trace_sync_and_copy_counts(tr_before)
            after_counts = _trace_sync_and_copy_counts(tr_after)

        diff = (after_out.float() - before_out.float()).abs()
        max_abs = float(diff.max().item())
        cos = float(
            F.cosine_similarity(
                after_out.float().reshape(1, -1), before_out.float().reshape(1, -1)
            ).item()
        )
        self.assertLessEqual(max_abs, 1e-4)
        self.assertGreaterEqual(cos, 0.999999)
        self.assertEqual(after_counts["cudaStreamSynchronize"], 0, after_counts)
        self.assertEqual(after_counts["pageable_htod"], 0, after_counts)
        self.assertEqual(after_counts["dtoh"], 0, after_counts)
        self.assertGreater(before_counts["pageable_htod"] + before_counts["dtoh"], 0)
        self.assertEqual(after_gloo_per_step, 1)

        # 42-layer MegaMoE stack check: single CPU Gloo sync via synchronized_moe_chunk_plan
        stack_layers = [SimpleNamespace(moe=None)] + [
            SimpleNamespace(moe=SimpleNamespace(_mega_moe_enabled=True))
            for _ in range(41)
        ]
        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", gloo_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "all_reduce", side_effect=_fake_gloo_reduce),
        ):
            sync_counter["gloo"] = 0
            with chunked_layer.synchronized_moe_chunk_plan(
                stack_layers, T, self.device, is_decode_forward=False
            ):
                for lyr in stack_layers:
                    if lyr.moe is not None:
                        _ = chunked_layer.synchronize_moe_chunk_tokens(T, self.device)
                        _ = chunked_layer.synchronize_moe_chunk_tokens(T, self.device)
            stack_gloo_calls = sync_counter["gloo"]

        self.assertEqual(stack_gloo_calls, 1)

    def test_08_4rank_real_gloo_rebalancer_caches_counts_once_across_42_layers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = os.path.join(tmpdir, "gloo_rendezvous")
            mp.spawn(
                _gloo_rebalance_worker,
                args=(store_path,),
                nprocs=4,
                join=True,
            )

    def test_09_ernie_fused_latent_moe_rebalance_zero_cuda_sync_41_layers(
        self,
    ) -> None:
        import deep_gemm

        torch.cuda.synchronize(self.device)
        lw_d = _build_layer_weights(self.args, False, 901, self.device)
        moe = ErnieFusedLatentMoe.from_layer_weights(
            lw_d,
            self.args,
            ep_size=1,
            ep_rank=0,
            use_mega_moe=False,
            mega_moe_prefill_rebalance=True,
        )
        cap = 256
        sym_buf = SimpleNamespace(
            x=torch.empty(
                (cap, moe.latent_dim), dtype=torch.float8_e4m3fn, device=self.device
            ),
            x_sf=torch.empty(
                (cap, moe.latent_dim // 128), dtype=torch.int32, device=self.device
            ),
            topk_idx=torch.empty(
                (cap, moe.topk), dtype=torch.int64, device=self.device
            ),
            topk_weights=torch.empty(
                (cap, moe.topk), dtype=torch.float32, device=self.device
            ),
            num_max_tokens_per_rank=cap,
        )
        moe._mega_l1_w, moe._mega_l1_sf = None, None
        moe._mega_l2_w, moe._mega_l2_sf = None, None
        moe._mega_buf = sym_buf
        moe._mega_y = torch.zeros(
            (cap, moe.latent_dim), dtype=torch.bfloat16, device=self.device
        )
        moe._mega_moe_enabled = True
        moe.ep_size = 4
        moe.mega_moe_prefill_rebalance = True

        class _FakeMegaLatentLayer(torch.nn.Module):
            def __init__(self, layer_id: int, moe_mod: Optional[ErnieFusedLatentMoe]):
                super().__init__()
                self.layer_id = layer_id
                self.is_h = layer_id % 6 == 0
                self.use_fused = True
                self.stream_dtype = torch.float32
                self._attn_map_f32 = None
                self.attn = SimpleNamespace(
                    forward_paged=lambda normed, _lid, _kv, _meta, x_prequant=None: normed
                )
                self.moe = moe_mod

            def forward_with_attn(
                self,
                h: torch.Tensor,
                fn,
                *,
                is_decode: bool = False,
                attn_accepts_prequant: bool = True,
                prefetched_attn_pre=None,
                next_attn_pre_params=None,
            ) -> torch.Tensor:
                _ = fn(h, None)
                if self.moe is None:
                    return h
                return self.moe.forward(h, is_decode=is_decode)

        layers = [_FakeMegaLatentLayer(0, None)] + [
            _FakeMegaLatentLayer(i, moe) for i in range(1, 42)
        ]
        fake_transformer = SimpleNamespace(
            use_fused=True,
            embed=torch.empty(
                16, self.args.dim, dtype=torch.bfloat16, device=self.device
            ),
            args=SimpleNamespace(dim=self.args.dim, n_layers=42, norm_eps=1e-6),
            n=1,
            layers=layers,
            embed_streams_forward=lambda ids: (
                torch.randn(
                    (int(ids.numel()), self.args.dim),
                    dtype=torch.bfloat16,
                    device=ids.device,
                )
                * 0.1
            ),
            head_hidden_forward=lambda h, return_pre_hc=False, **_kwargs: (
                (h, h) if return_pre_hc else h
            ),
        )
        attn = SimpleNamespace(
            is_prefill=True,
            is_s_padded=False,
            input_lengths=None,
            input_lengths_device=None,
            prefix_lengths=None,
            prefix_lengths_device=None,
            kv_cache_kernel_block_id=None,
            kv_cache_kernel_block_id_device=None,
            cache_store_writer=None,
        )
        fake_meta = SimpleNamespace(
            positions_i32=torch.empty(0, dtype=torch.int32, device=self.device)
        )

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(tensor: torch.Tensor):
            if tensor.is_cuda:
                raise AssertionError(
                    "Unexpected CUDA .item() during ERNIE MegaMoE rebalanced prefill"
                )
            return orig_item(tensor)

        def _forbid_all_gather(*_args, **_kwargs):
            raise AssertionError(
                "Unexpected GPU dist.all_gather_into_tensor during ERNIE MegaMoE prefill"
            )

        scenarios = [
            ("balanced", 0, [256, 256, 256, 256], False, 0, 41),
            ("imbalanced_single_chunk", 0, [384, 0, 0, 0], True, 82, 41),
            ("imbalanced_multi_chunk", 0, [1280, 0, 0, 0], True, 82, 82),
            ("imbalanced_idle_rank", 1, [0, 512, 0, 0], True, 82, 41),
        ]

        for (
            name,
            ep_rank,
            counts_by_rank,
            expect_rebal,
            expected_a2a_calls,
            expected_mega_calls,
        ) in scenarios:
            moe.ep_rank = ep_rank
            moe._mega_prefill_rebalancer = None
            ep_pg = SimpleNamespace(size=lambda: 4, rank=lambda: ep_rank)
            moe.ep_group = ep_pg
            local_tokens = counts_by_rank[ep_rank]
            ids_dev = (
                torch.empty((0,), dtype=torch.int32, device=self.device)
                if local_tokens == 0
                else torch.arange(local_tokens, dtype=torch.int32, device=self.device)
            )
            stats = {"gloo": 0, "mega": 0, "a2a": 0}

            def _fake_gloo_reduce(
                tensor: torch.Tensor, op=None, group=None, _c=counts_by_rank, _st=stats
            ):
                _st["gloo"] += 1
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(tensor.dtype, torch.int64)
                tensor[0] = max(_c)
                if tensor.numel() == 1 + len(_c):
                    for idx, val in enumerate(_c):
                        tensor[1 + idx] = val
                elif tensor.numel() == len(_c):
                    for idx, val in enumerate(_c):
                        tensor[idx] = val

            def _fake_mega(*, y, **_kwargs):
                stats["mega"] += 1
                y.zero_()

            def _fake_a2a(output, _inp, *_args, **_kwargs):
                stats["a2a"] += 1
                if output.numel() > 0:
                    output.zero_()

            with (
                mock.patch.object(collective_torch, "_stage_gloo_group", ep_pg),
                mock.patch.object(dist, "is_available", return_value=True),
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(
                    dist, "get_process_group_ranks", return_value=[0, 1, 2, 3]
                ),
                mock.patch.object(dist, "all_reduce", side_effect=_fake_gloo_reduce),
                mock.patch.object(
                    dist, "all_gather_into_tensor", side_effect=_forbid_all_gather
                ),
                mock.patch.object(dist, "all_to_all_single", side_effect=_fake_a2a),
                mock.patch.object(
                    deep_gemm, "fp8_fp4_mega_moe", side_effect=_fake_mega
                ),
                mock.patch.object(
                    prefill_forward, "primary_attention_inputs", return_value=attn
                ),
                mock.patch.object(
                    prefill_forward,
                    "_get_fused_prefill_ops",
                    return_value=(
                        None,
                        None,
                        None,
                        lambda *_a, **_kw: fake_meta,
                        lambda *_a, **_kw: fake_meta,
                        None,
                    ),
                ),
            ):
                # Warm up Triton kernels once before profiling
                with torch.inference_mode():
                    _ = prefill_forward.forward_prefill(
                        fake_transformer, None, ids_dev, {"d_kv": attn}
                    )
                torch.cuda.synchronize(self.device)
                stats["gloo"] = 0
                stats["mega"] = 0
                stats["a2a"] = 0

            with tempfile.TemporaryDirectory() as tmpdir:
                trace_path = os.path.join(tmpdir, f"ernie55_rebal_{name}.json")
                torch.Tensor.item = _forbid_cuda_item
                try:
                    with torch.inference_mode():
                        with torch.profiler.profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            record_shapes=False,
                        ) as prof:
                            with (
                                mock.patch.object(
                                    collective_torch, "_stage_gloo_group", ep_pg
                                ),
                                mock.patch.object(
                                    dist, "is_available", return_value=True
                                ),
                                mock.patch.object(
                                    dist, "is_initialized", return_value=True
                                ),
                                mock.patch.object(
                                    dist,
                                    "get_process_group_ranks",
                                    return_value=[0, 1, 2, 3],
                                ),
                                mock.patch.object(
                                    dist, "all_reduce", side_effect=_fake_gloo_reduce
                                ),
                                mock.patch.object(
                                    dist,
                                    "all_gather_into_tensor",
                                    side_effect=_forbid_all_gather,
                                ),
                                mock.patch.object(
                                    dist, "all_to_all_single", side_effect=_fake_a2a
                                ),
                                mock.patch.object(
                                    deep_gemm,
                                    "fp8_fp4_mega_moe",
                                    side_effect=_fake_mega,
                                ),
                                mock.patch.object(
                                    prefill_forward,
                                    "primary_attention_inputs",
                                    return_value=attn,
                                ),
                                mock.patch.object(
                                    prefill_forward,
                                    "_get_fused_prefill_ops",
                                    return_value=(
                                        None,
                                        None,
                                        None,
                                        lambda *_a, **_kw: fake_meta,
                                        lambda *_a, **_kw: fake_meta,
                                        None,
                                    ),
                                ),
                            ):
                                out = prefill_forward.forward_prefill(
                                    fake_transformer, None, ids_dev, {"d_kv": attn}
                                )
                                # Also verify standalone balanced gather uses CPU Gloo (no GPU all_gather)
                                rebal = moe._get_mega_prefill_rebalancer(self.device)
                                self.assertIsNotNone(rebal)
                                self.assertEqual(
                                    rebal.gather_counts(local_tokens), counts_by_rank
                                )
                                self.assertEqual(
                                    needs_ep_input_rebalance(counts_by_rank),
                                    expect_rebal,
                                )
                finally:
                    torch.Tensor.item = orig_item
                torch.cuda.synchronize(self.device)
                prof.export_chrome_trace(trace_path)
                counts = _trace_sync_and_copy_counts(trace_path)

            self.assertEqual(tuple(out.shape), (local_tokens, self.args.dim))
            if local_tokens > 0:
                self.assertTrue(bool(torch.isfinite(out).all()))
            # 1 Gloo collective for the 42-layer forward plan + 1 for standalone gather check
            self.assertEqual(stats["gloo"], 2, (name, stats))
            self.assertEqual(stats["mega"], expected_mega_calls, (name, stats))
            self.assertEqual(stats["a2a"], expected_a2a_calls, (name, stats))
            self.assertEqual(counts["cudaStreamSynchronize"], 0, (name, counts))
            self.assertEqual(counts["cudaDeviceSynchronize"], 0, (name, counts))
            self.assertEqual(counts["cudaEventSynchronize"], 0, (name, counts))
            self.assertEqual(counts["pageable_htod"], 0, (name, counts))
            self.assertEqual(counts["dtoh"], 0, (name, counts))

    def test_10_cp_eq_ep_prefill_zero_gloo_zero_cuda_sync(self):
        """CP==EP balanced DP1 prefill skips the Gloo count all_reduce completely."""
        import deep_gemm

        torch.cuda.synchronize(self.device)
        lw_d = _build_layer_weights(self.args, False, 902, self.device)
        moe = ErnieFusedLatentMoe.from_layer_weights(
            lw_d,
            self.args,
            ep_size=1,
            ep_rank=0,
            use_mega_moe=False,
            mega_moe_prefill_rebalance=True,
        )
        cap = 256
        sym_buf = SimpleNamespace(
            x=torch.empty(
                (cap, moe.latent_dim), dtype=torch.float8_e4m3fn, device=self.device
            ),
            x_sf=torch.empty(
                (cap, moe.latent_dim // 128), dtype=torch.int32, device=self.device
            ),
            topk_idx=torch.empty(
                (cap, moe.topk), dtype=torch.int64, device=self.device
            ),
            topk_weights=torch.empty(
                (cap, moe.topk), dtype=torch.float32, device=self.device
            ),
            num_max_tokens_per_rank=cap,
        )
        moe._mega_l1_w, moe._mega_l1_sf = None, None
        moe._mega_l2_w, moe._mega_l2_sf = None, None
        moe._mega_buf = sym_buf
        moe._mega_y = torch.zeros(
            (cap, moe.latent_dim), dtype=torch.bfloat16, device=self.device
        )
        moe._mega_moe_enabled = True
        moe.ep_size = 4
        moe.ep_rank = 0
        ep_pg = SimpleNamespace(size=lambda: 4, rank=lambda: 0)
        moe.ep_group = ep_pg
        moe.mega_moe_prefill_rebalance = True
        moe._mega_prefill_rebalancer = None

        class _FakeMegaLatentLayerCp(torch.nn.Module):
            def __init__(self, layer_id: int, moe_mod: Optional[ErnieFusedLatentMoe]):
                super().__init__()
                self.layer_id = layer_id
                self.is_h = layer_id % 6 == 0
                self.use_fused = True
                self.stream_dtype = torch.float32
                self._attn_map_f32 = None
                self.attn = SimpleNamespace(
                    forward_paged=lambda normed, _lid, _kv, _meta, x_prequant=None: normed
                )
                self.moe = moe_mod

            def forward_with_attn(
                self,
                h: torch.Tensor,
                fn,
                *,
                is_decode: bool = False,
                attn_accepts_prequant: bool = True,
                prefetched_attn_pre=None,
                next_attn_pre_params=None,
            ) -> torch.Tensor:
                _ = fn(h, None)
                if self.moe is None:
                    return h
                return self.moe.forward(h, is_decode=is_decode)

        layers = [_FakeMegaLatentLayerCp(0, None)] + [
            _FakeMegaLatentLayerCp(i, moe) for i in range(1, 42)
        ]
        fake_transformer = SimpleNamespace(
            use_fused=True,
            embed=torch.empty(
                16, self.args.dim, dtype=torch.bfloat16, device=self.device
            ),
            args=SimpleNamespace(
                dim=self.args.dim,
                n_layers=42,
                norm_eps=1e-6,
                dp_size=1,
                ep_size=4,
                cp_size=4,
                tp_size=4,
            ),
            n=1,
            layers=layers,
            embed_streams_forward=lambda ids: (
                torch.randn(
                    (int(ids.numel()), self.args.dim),
                    dtype=torch.bfloat16,
                    device=ids.device,
                )
                * 0.1
            ),
            head_hidden_forward=lambda h, return_pre_hc=False, **_kwargs: (
                (h, h) if return_pre_hc else h
            ),
        )
        attn = SimpleNamespace(
            is_prefill=True,
            is_s_padded=False,
            input_lengths=None,
            input_lengths_device=None,
            prefix_lengths=None,
            prefix_lengths_device=None,
            kv_cache_kernel_block_id=None,
            kv_cache_kernel_block_id_device=None,
            cache_store_writer=None,
        )
        local_tokens = 256
        seq_len_full = 1024
        fake_cp_ctx = SimpleNamespace(
            chunk_length=local_tokens,
            seq_len_full=seq_len_full,
            padded_seq_len=seq_len_full,
            gather_restore_positions=None,
            cp_size=4,
        )
        fake_meta = SimpleNamespace(
            num_tokens=seq_len_full,
            positions_i32=torch.empty(0, dtype=torch.int32, device=self.device),
        )
        ids_dev = torch.arange(local_tokens, dtype=torch.int32, device=self.device)
        stats = {"gloo": 0, "mega": 0}

        def _forbid_gloo(*_args, **_kwargs):
            stats["gloo"] += 1
            raise AssertionError("Unexpected Gloo collective during DP1 CP==EP prefill")

        def _forbid_all_gather(*_args, **_kwargs):
            raise AssertionError("Unexpected GPU all_gather_into_tensor")

        def _fake_mega(*, y, **_kwargs):
            stats["mega"] += 1
            y.zero_()

        orig_item = torch.Tensor.item

        def _forbid_cuda_item(tensor: torch.Tensor):
            if tensor.is_cuda:
                raise AssertionError("Unexpected CUDA .item() during CP==EP prefill")
            return orig_item(tensor)

        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", ep_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(
                dist, "get_process_group_ranks", return_value=[0, 1, 2, 3]
            ),
            mock.patch.object(dist, "all_reduce", side_effect=_forbid_gloo),
            mock.patch.object(
                dist, "all_gather_into_tensor", side_effect=_forbid_all_gather
            ),
            mock.patch.object(deep_gemm, "fp8_fp4_mega_moe", side_effect=_fake_mega),
            mock.patch.object(
                prefill_forward, "primary_attention_inputs", return_value=attn
            ),
            mock.patch.object(
                prefill_forward,
                "build_ernie55_prefill_cp_ctx",
                return_value=fake_cp_ctx,
            ),
            mock.patch.object(
                prefill_forward,
                "_get_fused_prefill_ops",
                return_value=(
                    None,
                    None,
                    None,
                    lambda *_a, **_kw: fake_meta,
                    lambda *_a, **_kw: fake_meta,
                    None,
                ),
            ),
        ):
            with torch.inference_mode():
                _ = prefill_forward.forward_prefill(
                    fake_transformer, None, ids_dev, {"d_kv": attn}
                )
            torch.cuda.synchronize(self.device)
            stats["gloo"] = 0
            stats["mega"] = 0

        # Start profiler BEFORE dist mocks (same reason as test_02 / test_09).
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "ernie55_cp_eq_ep.json")
            torch.Tensor.item = _forbid_cuda_item
            try:
                with torch.inference_mode():
                    with torch.profiler.profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        record_shapes=False,
                    ) as prof:
                        with (
                            mock.patch.object(
                                collective_torch, "_stage_gloo_group", ep_pg
                            ),
                            mock.patch.object(dist, "is_available", return_value=True),
                            mock.patch.object(
                                dist, "is_initialized", return_value=True
                            ),
                            mock.patch.object(
                                dist,
                                "get_process_group_ranks",
                                return_value=[0, 1, 2, 3],
                            ),
                            mock.patch.object(
                                dist, "all_reduce", side_effect=_forbid_gloo
                            ),
                            mock.patch.object(
                                dist,
                                "all_gather_into_tensor",
                                side_effect=_forbid_all_gather,
                            ),
                            mock.patch.object(
                                deep_gemm, "fp8_fp4_mega_moe", side_effect=_fake_mega
                            ),
                            mock.patch.object(
                                prefill_forward,
                                "primary_attention_inputs",
                                return_value=attn,
                            ),
                            mock.patch.object(
                                prefill_forward,
                                "build_ernie55_prefill_cp_ctx",
                                return_value=fake_cp_ctx,
                            ),
                            mock.patch.object(
                                prefill_forward,
                                "_get_fused_prefill_ops",
                                return_value=(
                                    None,
                                    None,
                                    None,
                                    lambda *_a, **_kw: fake_meta,
                                    lambda *_a, **_kw: fake_meta,
                                    None,
                                ),
                            ),
                        ):
                            out = prefill_forward.forward_prefill(
                                fake_transformer, None, ids_dev, {"d_kv": attn}
                            )
            finally:
                torch.Tensor.item = orig_item
            torch.cuda.synchronize(self.device)
            prof.export_chrome_trace(trace_path)
            counts = _trace_sync_and_copy_counts(trace_path)

        self.assertEqual(tuple(out.shape), (local_tokens, self.args.dim))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(stats["gloo"], 0)
        self.assertEqual(stats["mega"], 41)
        self.assertEqual(counts["cudaStreamSynchronize"], 0)
        self.assertEqual(counts["cudaDeviceSynchronize"], 0)
        self.assertEqual(counts["cudaEventSynchronize"], 0)
        self.assertEqual(counts["pageable_htod"], 0)
        self.assertEqual(counts["dtoh"], 0)

    def test_11_resolve_cp_uniform_moe_plan_guards_and_eager_fused_parity(self):
        """Guard conditions on CP==EP uniform MoE plan and eager/fused helper parity."""
        ep_pg = SimpleNamespace(size=lambda: 4, rank=lambda: 0)
        bad_pg = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        layers = [SimpleNamespace(moe=SimpleNamespace(ep_group=ep_pg))]
        base_args = SimpleNamespace(dp_size=1, cp_size=4, ep_size=4, tp_size=4, dim=8)
        base_cp = SimpleNamespace(
            cp_size=4,
            chunk_length=256,
            seq_len_full=1024,
            padded_seq_len=1024,
            gather_restore_positions=None,
        )
        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", ep_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
        ):
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, base_cp, 256, expected_full_tokens=1024
                ),
                (256, [256, 256, 256, 256]),
            )
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, base_cp, 256
                ),
                (256, [256, 256, 256, 256]),
            )
            # T == 0
            zero_cp = SimpleNamespace(
                **{**base_cp.__dict__, "chunk_length": 0, "padded_seq_len": 0}
            )
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, zero_cp, 0, expected_full_tokens=1024
                ),
                (None, None),
            )
            # tp_size != cp_size
            bad_tp = SimpleNamespace(**{**base_args.__dict__, "tp_size": 2})
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    bad_tp, layers, base_cp, 256, expected_full_tokens=1024
                ),
                (None, None),
            )
            # padded_seq_len != T * cp_size
            bad_pad = SimpleNamespace(**{**base_cp.__dict__, "padded_seq_len": 1280})
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, bad_pad, 256, expected_full_tokens=1024
                ),
                (None, None),
            )
            # gather_restore_positions is not None
            with_restore = SimpleNamespace(
                **{**base_cp.__dict__, "gather_restore_positions": torch.empty(0)}
            )
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, with_restore, 256, expected_full_tokens=1024
                ),
                (None, None),
            )
            # expected_full_tokens mismatch
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, base_cp, 256, expected_full_tokens=900
                ),
                (None, None),
            )
            # layer ep_group world_size != cp_size
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args,
                    [SimpleNamespace(moe=SimpleNamespace(ep_group=bad_pg))],
                    base_cp,
                    256,
                    expected_full_tokens=1024,
                ),
                (None, None),
            )
        # stage_gloo_group world_size != cp_size
        with (
            mock.patch.object(collective_torch, "_stage_gloo_group", bad_pg),
            mock.patch.object(dist, "is_available", return_value=True),
            mock.patch.object(dist, "is_initialized", return_value=True),
        ):
            self.assertEqual(
                prefill_forward._resolve_cp_uniform_moe_plan(
                    base_args, layers, base_cp, 256, expected_full_tokens=1024
                ),
                (None, None),
            )

        # Eager vs fused forward_prefill both route synchronized_moe_chunk_plan through _resolve_cp_uniform_moe_plan
        recorded = []
        from contextlib import nullcontext

        def _capture_plan(
            _layers,
            _T,
            _device,
            *,
            synchronized_tokens=None,
            synchronized_rank_counts=None,
            **_kw,
        ):
            recorded.append((synchronized_tokens, synchronized_rank_counts))
            return nullcontext()

        embed = torch.empty(1, 8, dtype=torch.bfloat16, device=self.device)
        cp_full = SimpleNamespace(
            cp_size=4,
            chunk_length=4,
            seq_len_full=16,
            padded_seq_len=16,
            gather_restore_positions=None,
            input_lengths_global_host=[16],
            input_lengths_global=None,
            prefix_lengths_host=[0],
            prefix_lengths=None,
            prefix_length=0,
            global_positions=torch.arange(4, dtype=torch.long, device=self.device),
            req_id_per_token=torch.zeros(4, dtype=torch.long, device=self.device),
        )
        fake_meta = SimpleNamespace(
            num_tokens=16,
            positions_i32=torch.arange(4, dtype=torch.int32, device=self.device),
        )
        ids_dev = torch.zeros(4, dtype=torch.int32, device=self.device)
        for use_fused in (False, True):
            model = SimpleNamespace(
                use_fused=use_fused,
                embed=embed,
                args=base_args,
                n=1,
                layers=[],
                begin_dp_ep_step=lambda *_a, **_kw: None,
                end_dp_ep_step=lambda *_a, **_kw: None,
                final_norm=lambda x: x,
                hc_head=SimpleNamespace(head=lambda x: x.squeeze(1)),
                embed_streams_forward=lambda ids: torch.zeros(
                    (ids.numel(), 8), dtype=torch.bfloat16, device=self.device
                ),
                head_hidden_forward=lambda h, return_pre_hc=False, **_kw: (
                    (h, h) if return_pre_hc else h
                ),
            )
            with (
                mock.patch.object(collective_torch, "_stage_gloo_group", ep_pg),
                mock.patch.object(dist, "is_available", return_value=True),
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(
                    prefill_forward,
                    "synchronized_moe_chunk_plan",
                    side_effect=_capture_plan,
                ),
                mock.patch.object(
                    prefill_forward,
                    "build_ernie55_prefill_cp_ctx",
                    return_value=cp_full,
                ),
                mock.patch.object(
                    prefill_forward, "ErniePagedPools", return_value=SimpleNamespace()
                ),
                mock.patch.object(
                    prefill_forward, "block_tables_for", return_value=None
                ),
                mock.patch.object(
                    prefill_forward,
                    "embed_streams",
                    return_value=torch.zeros(
                        (4, 8), dtype=torch.bfloat16, device=self.device
                    ),
                ),
                mock.patch.object(
                    prefill_forward,
                    "_get_fused_prefill_ops",
                    return_value=(
                        None,
                        None,
                        None,
                        lambda *_a, **_kw: fake_meta,
                        lambda *_a, **_kw: fake_meta,
                        None,
                    ),
                ),
            ):
                prefill_forward.forward_prefill(model, None, ids_dev, None)
        self.assertEqual(recorded, [(4, [4, 4, 4, 4]), (4, [4, 4, 4, 4])])


def _gloo_rebalance_worker(rank: int, store_path: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    prev_stage = collective_torch._stage_gloo_group
    collective_torch._stage_gloo_group = dist.group.WORLD
    orig_all_reduce = dist.all_reduce
    orig_all_gather = dist.all_gather_into_tensor
    calls = {"all_reduce": 0}

    def _counted_all_reduce(*args, **kwargs):
        calls["all_reduce"] += 1
        return orig_all_reduce(*args, **kwargs)

    def _forbid_all_gather(*_args, **_kwargs):
        raise AssertionError("Unexpected all_gather_into_tensor in Gloo rebalancer")

    try:
        layers = [SimpleNamespace(moe=None)] + [
            SimpleNamespace(moe=SimpleNamespace(_mega_moe_enabled=True))
            for _ in range(41)
        ]
        rebal = MegaMoePrefillRebalancer(
            ep_rank=rank,
            ep_size=4,
            group=dist.group.WORLD,
            device=torch.device("cuda:0"),
            latent_dim=2048,
            topk=4,
            num_experts=16,
        )
        assert rebal.uses_stage_group is True
        sub_pg = dist.new_group([0, 1])

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(dist, "all_reduce", side_effect=_counted_all_reduce),
            mock.patch.object(
                dist, "all_gather_into_tensor", side_effect=_forbid_all_gather
            ),
        ):
            for counts_by_rank in (
                [256, 256, 256, 256],
                [512, 0, 256, 0],
                [19, 0, 16385, 7],
            ):
                local_t = counts_by_rank[rank]
                calls["all_reduce"] = 0
                with chunked_layer.synchronized_moe_chunk_plan(
                    layers, local_t, torch.device("cuda:0"), is_decode_forward=False
                ):
                    assert chunked_layer.planned_moe_tokens() == max(counts_by_rank)
                    assert chunked_layer.planned_moe_rank_counts() == tuple(
                        counts_by_rank
                    )
                    for _ in range(41):
                        assert rebal.gather_counts(local_t) == counts_by_rank
                        assert chunked_layer.synchronize_moe_chunk_tokens(
                            local_t, torch.device("cuda:0")
                        ) == max(counts_by_rank)
                    assert calls["all_reduce"] == 1
                    if rank in (0, 1):
                        sub_rebal = MegaMoePrefillRebalancer(
                            ep_rank=rank,
                            ep_size=2,
                            group=sub_pg,
                            device=torch.device("cuda:0"),
                            latent_dim=2048,
                            topk=4,
                            num_experts=16,
                        )
                        assert sub_rebal._planned_counts_match_group() is False
                        assert sub_rebal.uses_stage_group is True
                        assert sub_rebal.gather_counts(local_t) == counts_by_rank[:2]
                assert chunked_layer.planned_moe_rank_counts() is None

                calls["all_reduce"] = 0
                assert rebal.gather_counts(local_t) == counts_by_rank
                assert calls["all_reduce"] == 1
    finally:
        dist.all_reduce = orig_all_reduce
        dist.all_gather_into_tensor = orig_all_gather
        collective_torch._stage_gloo_group = prev_stage
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
