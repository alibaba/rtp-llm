"""Host admission plus SM120 parity, isolation, and CUDA Graph tests for SM120 SA4 QSA."""

from __future__ import annotations

import math
import os
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.qwen4_exp.qsa import sm120_sa4, sparse_gqa_impl
from rtp_llm.models_py.modules.qwen4_exp.qsa.fmha_plans import (
    IncrementalPrefillInputs,
    PagedInputs,
    PrefillRequest,
)


def _max_row_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.float().reshape(-1, 256)
    r = ref.float().reshape(-1, 256)
    num = torch.linalg.vector_norm(a - r, dim=-1)
    den = torch.linalg.vector_norm(r, dim=-1).clamp(min=1e-6)
    return float((num / den).max().item())


def _pack_tok_sel(block_ids: torch.Tensor, width: int = 2051) -> torch.Tensor:
    tokens = block_ids.shape[0]
    packed = torch.full((tokens, width), -1, dtype=torch.int32, device=block_ids.device)
    valid = block_ids >= 0
    for off in range(4):
        packed[:, off:2048:4] = torch.where(valid, block_ids * 4 + off, -1)
    if width == 2052:
        packed[:, 2051] = (valid.sum(dim=-1) * 4).to(torch.int32)
    return packed


def _sample_blocks(
    vis_lens: list[int], seed: int, device: torch.device
) -> torch.Tensor:
    """Sample strictly unique valid block IDs in [0, vis // 4) per row."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    sel = torch.full((len(vis_lens), 512), -1, dtype=torch.int32)
    prev = None
    prev_comp = -1
    for row, vis in enumerate(vis_lens):
        comp = vis // 4
        if comp <= 0:
            prev = None
            prev_comp = -1
            continue
        if comp <= 512:
            sel[row, :comp] = torch.randperm(comp, generator=g, dtype=torch.int32)
            prev = None
            prev_comp = -1
        else:
            if prev is not None and prev_comp <= comp:
                keep = prev[:384]
                mask = torch.ones(comp, dtype=torch.bool)
                mask[keep.long()] = False
                avail = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
                pick = avail[torch.randperm(avail.numel(), generator=g)[:128]]
                comb = torch.cat([keep, pick])
            else:
                comb = torch.randperm(comp, generator=g, dtype=torch.int32)[:512]
            sel[row] = comb
            prev = comb
            prev_comp = comp
    return sel.to(device)


def _append_partial_tails(sel: torch.Tensor, vis_lens: list[int]) -> None:
    flat = sel.view(len(vis_lens), -1)
    for row, vlen in enumerate(vis_lens):
        rem = vlen % 4
        if rem:
            base = (vlen // 4) * 4
            for t in range(rem):
                flat[row, 2048 + t] = base + t


class Sm120Sa4HostAdmissionTest(unittest.TestCase):
    def test_graph_decode_workspace_declines_oversized_verify_bucket(self):
        device = torch.device("cuda:0")
        workspace = SimpleNamespace(device=device, max_tokens=128)
        pool = sm120_sa4.Sm120Sa4ModelWorkspaces()
        pool.graph_decode_ws = workspace
        owner = SimpleNamespace(_sm120_sa4_pool=pool)

        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "1"}), patch.object(
            sm120_sa4, "_is_sm120_cuda", return_value=True
        ), patch.object(sm120_sa4, "_load_sa4_sm120"), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            self.assertIs(
                sm120_sa4.get_or_create_graph_decode_workspace(owner, device, 128),
                workspace,
            )
            self.assertIsNone(
                sm120_sa4.get_or_create_graph_decode_workspace(owner, device, 512)
            )
        self.assertIs(pool.graph_decode_ws, workspace)

    def test_cpu_and_bad_scale_decline_without_extension(self):
        q = torch.zeros((4, 3072), dtype=torch.bfloat16)
        kv = torch.zeros((4, 2, 1, 128, 256), dtype=torch.float8_e4m3fn)
        table = torch.ones((1, 4), dtype=torch.int32)
        lens = torch.full((4,), 256, dtype=torch.int32)
        sel = torch.full((4, 2051), -1, dtype=torch.int32)
        with patch.dict(sys.modules, {"rtp_kernel.sa4.sm120": None}):
            self.assertIsNone(
                sm120_sa4.try_sm120_sa4_decode(
                    q,
                    kv,
                    table,
                    lens,
                    sel,
                    batch=1,
                    query_len=4,
                    head_num=12,
                    kv_head_num=1,
                    head_dim=256,
                    page_size=128,
                )
            )
            self.assertIsNone(
                sm120_sa4.try_sm120_sa4_decode(
                    q,
                    kv,
                    table,
                    lens,
                    sel,
                    batch=1,
                    query_len=4,
                    head_num=12,
                    kv_head_num=1,
                    head_dim=256,
                    page_size=128,
                    kv_scale=torch.ones((4, 2, 1, 128), dtype=torch.float32),
                )
            )

    def test_missing_or_legacy_wheel_on_sm120(self):
        name = "QWEN_SM120_QSA_SA4"
        legacy = SimpleNamespace(
            geometry=lambda: {},
            decode_forward=lambda q, k, v, *, workspace: None,
            prefill_forward=lambda q, k, v, *, workspace: None,
        )
        old_native = SimpleNamespace(
            geometry=lambda: {
                "supports_per_token_kv_scale": True,
                "prefill_offsets_from_lengths_host": True,
            }
        )
        old_wrapper = SimpleNamespace(
            geometry=lambda: {
                "supports_per_token_kv_scale": True,
                "packed_selection_includes_count": True,
            }
        )
        for wheel in (None, legacy, old_native, old_wrapper):
            with patch.dict(sys.modules, {"rtp_kernel.sa4.sm120": wheel}), patch.object(
                sm120_sa4, "_is_sm120_cuda", return_value=True
            ), patch.dict(os.environ):
                device = torch.device("cuda:0")
                os.environ[name] = "0"
                self.assertIsNone(
                    sm120_sa4.get_or_create_graph_decode_workspace(self, device, 1)
                )
                for value in (None, "1"):
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                    with self.subTest(wheel=wheel, value=value), self.assertRaisesRegex(
                        RuntimeError, "rtp_kernel.sa4.sm120"
                    ):
                        sm120_sa4.get_or_create_graph_decode_workspace(self, device, 1)

    def test_invalid_env_value_rejected(self):
        for value in ("auto", "", "true", "false", "on", "off", "require", "2"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"QWEN_SM120_QSA_SA4": value}
            ):
                with self.assertRaises(ValueError):
                    sm120_sa4.get_or_create_graph_decode_workspace(
                        self, torch.device("cpu"), 1
                    )

    def test_compact_decode_splits_cover_all_token_counts(self):
        def choose_splits(num_queries: int, sm_count: int = 110) -> int:
            if sm_count == 110:
                if num_queries == 32:
                    return 13
                if num_queries == 64:
                    return 6
                if num_queries == 16:
                    return 22
                if num_queries <= 8:
                    return 16
            return max(1, min(32, (sm_count * 4) // max(1, num_queries)))

        fake_sa4 = SimpleNamespace(choose_decode_splits=choose_splits)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 1, 110), 16)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 8, 110), 16)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 16, 110), 28)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 32, 110), 14)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 64, 110), 7)
        self.assertEqual(sm120_sa4._decode_splits_for_capacity(fake_sa4, 128, 110), 4)
        for cap in (1, 4, 8, 16, 32, 64, 128):
            max_splits = sm120_sa4._decode_splits_for_capacity(fake_sa4, cap, 110)
            for t in range(1, cap + 1):
                self.assertGreaterEqual(
                    (cap * max_splits) // t,
                    choose_splits(t, 110),
                    f"cap={cap} t={t}",
                )

    def test_model_pool_shares_graphs_isolates_models_and_sizes_standalone(self):
        device = torch.device("cuda:0")
        created_decode = []
        created_prefill = []

        class FakeDecodeWS:
            def __init__(self, dev, *, max_tokens, max_splits):
                self.device = dev
                self.max_tokens = max_tokens
                self.max_splits = max_splits
                created_decode.append((max_tokens, max_splits))

        class FakePrefillWS:
            def __init__(self, dev, *, initial_g2_capacity):
                self.device = dev
                self.initial_g2_capacity = initial_g2_capacity
                self.wave_slots = 220
                created_prefill.append(initial_g2_capacity)

            def ensure_g2_capacity(self, cap):
                self.initial_g2_capacity = max(self.initial_g2_capacity, cap)

        def choose_splits(num_queries: int, sm_count: int = 110) -> int:
            if num_queries <= 8:
                return 16
            return max(1, min(32, (sm_count * 4) // num_queries))

        fake_sa4 = SimpleNamespace(
            DecodeWorkspace=FakeDecodeWS,
            PrefillWorkspace=FakePrefillWS,
            choose_decode_splits=choose_splits,
        )

        from rtp_llm.ops import KvCacheDataType, RoleType, SpeculativeType

        def fake_model(kv_dtype=KvCacheDataType.FP8):
            attn_cfg = SimpleNamespace(
                indexer_topk=512,
                head_num=12,
                kv_head_num=1,
                size_per_head=256,
                kernel_tokens_per_block=128,
                kv_cache_dtype=kv_dtype,
            )
            return SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(qsa_indexer=SimpleNamespace())
                    )
                ],
                config=SimpleNamespace(
                    max_seq_len=16384,
                    getAttentionConfigs=lambda _tp: attn_cfg,
                ),
                parallelism_config=SimpleNamespace(get_attn_tp_size=lambda: 1),
                _sm120_sa4_workspaces=sm120_sa4.Sm120Sa4ModelWorkspaces(),
            )

        def fake_engine_config(role=RoleType.PDFUSION, chunk=8192):
            return SimpleNamespace(
                parallelism_config=SimpleNamespace(role_type=role, local_rank=0),
                runtime_config=SimpleNamespace(
                    max_generate_batch_size=32,
                    reserve_runtime_mem_mb=2048,
                    fifo_scheduler_config=SimpleNamespace(
                        max_batch_tokens_size=16384,
                        prefill_chunk_size=chunk,
                        max_context_batch_size=8,
                    ),
                ),
                sp_config=SimpleNamespace(
                    type=SpeculativeType.MTP, gen_num_per_cycle=3
                ),
                kv_cache_config=SimpleNamespace(kv_cache_mem_mb=4096),
            )

        gib = 1024**3
        with (
            patch.object(sm120_sa4, "_is_sm120_cuda", return_value=True),
            patch.object(sm120_sa4, "_load_sa4_sm120", return_value=fake_sa4),
            patch.object(sm120_sa4, "_device_sm_count", return_value=110),
            patch.object(sm120_sa4, "_stream_key", return_value=(0, 100)),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "mem_get_info", return_value=(40 * gib, 72 * gib)),
        ):
            # BF16 KV cache model must allocate nothing.
            bf16_model = fake_model(kv_dtype=KvCacheDataType.BASE)
            sm120_sa4.prepare_model_sa4_workspaces(bf16_model, fake_engine_config())
            self.assertEqual(created_decode, [])
            self.assertEqual(created_prefill, [])

            # Target PDFUSION model pre-allocates ONE compact decode (128, 4) + budgeted prefill.
            target = fake_model()
            sm120_sa4.prepare_model_sa4_workspaces(target, fake_engine_config())
            self.assertEqual(created_decode, [(128, 4)])
            self.assertEqual(created_prefill, [(8192 + 8) // 2])
            self.assertEqual(target._sm120_sa4_workspaces.prefill_max_g2_capacity, 4100)

            # Multiple captured graph FMHA instances of target share the single pre-allocated decode WS.
            impl_b1 = SimpleNamespace(_sm120_sa4_pool=None, _sm120_sa4_decode_ws=None)
            impl_b32 = SimpleNamespace(_sm120_sa4_pool=None, _sm120_sa4_decode_ws=None)
            sm120_sa4.bind_model_sa4_workspaces(target, {"main": impl_b1})
            sm120_sa4.bind_model_sa4_workspaces(target, impl_b32)
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                ws1 = sm120_sa4.get_or_create_graph_decode_workspace(impl_b1, device, 1)
                ws32 = sm120_sa4.get_or_create_graph_decode_workspace(
                    impl_b32, device, 32
                )
            self.assertIs(ws1, ws32)
            self.assertIs(ws1, target._sm120_sa4_workspaces.graph_decode_ws)
            self.assertEqual(len(created_decode), 1)

            # Separate draft model (DECODE only) gets its own isolated pool and allocates no prefill WS.
            draft = fake_model()
            sm120_sa4.prepare_model_sa4_workspaces(
                draft, fake_engine_config(role=RoleType.DECODE)
            )
            self.assertEqual(len(created_decode), 2)
            self.assertEqual(len(created_prefill), 1)
            draft_impl = SimpleNamespace(
                _sm120_sa4_pool=None, _sm120_sa4_decode_ws=None
            )
            sm120_sa4.bind_model_sa4_workspaces(draft, draft_impl)
            draft_ws = sm120_sa4.get_or_create_graph_decode_workspace(
                draft_impl, device, 16
            )
            self.assertIsNot(draft_ws, ws1)

            # Standalone/unbound FMHA instances stay isolated and sized precisely to tokens.
            lone1 = SimpleNamespace(_sm120_sa4_pool=None, _sm120_sa4_decode_ws=None)
            lone2 = SimpleNamespace(_sm120_sa4_pool=None, _sm120_sa4_decode_ws=None)
            lws1 = sm120_sa4.get_or_create_graph_decode_workspace(lone1, device, 1)
            lws2 = sm120_sa4.get_or_create_graph_decode_workspace(lone2, device, 16)
            self.assertIsNot(lws1, lws2)
            self.assertEqual((lws1.max_tokens, lws1.max_splits), (1, 16))
            self.assertEqual((lws2.max_tokens, lws2.max_splits), (16, 28))

            # Tight VRAM declines prefill pre-allocation cleanly without OOM.
            tight = fake_model()
            with patch.object(
                torch.cuda, "mem_get_info", return_value=(5 * gib, 72 * gib)
            ):
                sm120_sa4.prepare_model_sa4_workspaces(
                    tight, fake_engine_config(role=RoleType.PREFILL)
                )
            self.assertEqual(tight._sm120_sa4_workspaces.prefill_max_g2_capacity, 0)
            self.assertIsNone(
                tight._sm120_sa4_workspaces.get_or_create_prefill(
                    fake_sa4, device, needed_g2=64
                )
            )

            # Budgeted prefill pool rejects batches exceeding pre-allocated capacity.
            self.assertIsNone(
                target._sm120_sa4_workspaces.get_or_create_prefill(
                    fake_sa4, device, needed_g2=5000
                )
            )
            self.assertIsNotNone(
                target._sm120_sa4_workspaces.get_or_create_prefill(
                    fake_sa4, device, needed_g2=4100
                )
            )

            # close_model_sa4_workspaces clears all references.
            sm120_sa4.close_model_sa4_workspaces(target)
            self.assertIsNone(target._sm120_sa4_workspaces.graph_decode_ws)
            self.assertEqual(len(target._sm120_sa4_workspaces.prefill_workspaces), 0)
            self.assertIsNone(target._sm120_sa4_workspaces.prefill_max_g2_capacity)

    def test_qwen4_model_close_clears_sa4_workspaces(self):
        import torch.nn as nn

        from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpModel

        model = Qwen4ExpModel.__new__(Qwen4ExpModel)
        nn.Module.__init__(model)
        model.ple_layers = nn.ModuleDict()
        pool = sm120_sa4.Sm120Sa4ModelWorkspaces()
        pool.graph_decode_ws = SimpleNamespace(device=torch.device("cpu"))
        pool.prefill_workspaces[(0, 0)] = SimpleNamespace(device=torch.device("cpu"))
        model._sm120_sa4_workspaces = pool

        model.close()
        self.assertIsNone(pool.graph_decode_ws)
        self.assertEqual(len(pool.prefill_workspaces), 0)
        self.assertTrue(model._closed)


class Sm120Sa4IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            raise unittest.SkipTest("SM120 required")
        cls.sa4 = sm120_sa4._load_sa4_sm120()

    @staticmethod
    def _make_impl(*, kv_scale_is_unity: bool = True, is_cuda_graph: bool = False):
        impl = object.__new__(sparse_gqa_impl.SparseGqaFmhaImpl)
        impl.head_num = 12
        impl.kv_head_num = 1
        impl.head_dim = 256
        impl.q_width = 3072
        impl.kv_width = 256
        impl._is_mtp_draft = False
        impl._sm120_sa4_decode_ws = None
        impl.attn_configs = SimpleNamespace(
            indexer_topk=512, kernel_tokens_per_block=128
        )
        impl.attn_inputs = SimpleNamespace(is_cuda_graph=is_cuda_graph)
        if kv_scale_is_unity:
            impl.rope_kvcache_impl = SimpleNamespace(fp8_kv_scale_is_unity=True)
        return impl

    def _make_fp8_cache(
        self, num_pages: int, seed: int, *, heterogeneous_scales: bool = False
    ):
        g = torch.Generator(device="cuda").manual_seed(seed)
        kv = (
            torch.randn((num_pages, 2, 1, 128, 256), generator=g, device="cuda") * 0.5
        ).to(torch.float8_e4m3fn)
        scales = torch.ones((num_pages, 2, 1, 128), dtype=torch.float32, device="cuda")
        if heterogeneous_scales:
            scales[:, 0].uniform_(0.5, 2.0, generator=g)
            scales[:, 1].uniform_(-2.0, 2.0, generator=g)
        return SimpleNamespace(kv_cache_base=kv, kv_scale_base=scales)

    def test_decode_strided_q_and_fused_gate_parity(self):
        impl = self._make_impl(kv_scale_is_unity=True)
        for batch, query_len, seq_len, with_gate, het_scale in (
            (1, 1, 513, False, False),
            (4, 4, 8192, True, False),
            (4, 4, 8195, True, True),
            (16, 4, 10240, True, True),
        ):
            with self.subTest(
                batch=batch,
                query_len=query_len,
                seq_len=seq_len,
                with_gate=with_gate,
                het_scale=het_scale,
            ):
                tokens = batch * query_len
                tw = math.ceil(seq_len / 128)
                cache = self._make_fp8_cache(
                    tw + 16, seed=10 + batch, heterogeneous_scales=het_scale
                )
                table = (
                    torch.arange(1, tw + 1, dtype=torch.int32, device="cuda")
                    .unsqueeze(0)
                    .repeat(batch, 1)
                    .contiguous()
                )
                g = torch.Generator(device="cuda").manual_seed(20 + tokens)
                qkv = (
                    torch.randn(
                        (tokens, 3584), generator=g, device="cuda", dtype=torch.bfloat16
                    )
                    * 0.5
                )
                q = qkv[:, :3072]
                gate = (
                    torch.randn(
                        (tokens, 3072), generator=g, device="cuda", dtype=torch.bfloat16
                    )
                    if with_gate
                    else None
                )
                vis = [
                    min(seq_len, max(1, seq_len - b * 19 - query_len) + q_off + 1)
                    for b in range(batch)
                    for q_off in range(query_len)
                ]
                if batch >= 4:
                    vis[-1] = 0
                kv_lens = torch.tensor(vis, dtype=torch.int32, device="cuda").view(
                    batch, query_len
                )
                sel_blk = _sample_blocks(
                    vis, seed=30 + seq_len, device=torch.device("cuda")
                )
                sel = _pack_tok_sel(sel_blk, width=2051).view(batch, query_len, 2051)
                _append_partial_tails(sel, vis)

                plan = PagedInputs(
                    batch=batch,
                    query_len=query_len,
                    tokens=tokens,
                    block_table=table,
                    kv_lens=kv_lens,
                    selected_indices=sel,
                    page_size=128,
                )

                with patch(
                    "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
                    side_effect=AssertionError("expected SM120 SA4 fast path"),
                ):
                    actual = impl._forward_paged(q, cache, plan, output_gate=gate)

                with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
                    expected = impl._forward_paged(q, cache, plan, output_gate=gate)

                self.assertEqual(actual.shape, (tokens, 3072))
                self.assertTrue(torch.isfinite(actual).all().item())
                if batch >= 4:
                    self.assertTrue(torch.all(actual[-1] == 0).item())
                self.assertLess(_max_row_rel_l2(actual, expected), 0.008)

    def test_reused_prefix_historical_v_scale_honored_in_decode_and_prefill(self):
        """A historical token with V_scale=2.0 must output 2.0 even when writer has unity scale."""
        impl = self._make_impl(kv_scale_is_unity=True)
        # Repro: V = 1.0 everywhere, historical token 0 has V_scale = 2.0, Q = 0.0
        kv = torch.ones((6, 2, 1, 128, 256), dtype=torch.float32, device="cuda").to(
            torch.float8_e4m3fn
        )
        scales = torch.ones((6, 2, 1, 128), dtype=torch.float32, device="cuda")
        scales[1, 1, 0, 0] = 2.0
        cache = SimpleNamespace(kv_cache_base=kv, kv_scale_base=scales)

        # 1) Decode with kv_len = 1 (pure historical token 0)
        q_dec = torch.zeros((1, 3072), dtype=torch.bfloat16, device="cuda")
        table_dec = torch.tensor([[1]], dtype=torch.int32, device="cuda")
        kv_lens_dec = torch.tensor([[1]], dtype=torch.int32, device="cuda")
        sel_dec = torch.full((1, 1, 2051), -1, dtype=torch.int32, device="cuda")
        sel_dec[0, 0, 2048] = 0
        plan_dec = PagedInputs(
            batch=1,
            query_len=1,
            tokens=1,
            block_table=table_dec,
            kv_lens=kv_lens_dec,
            selected_indices=sel_dec,
            page_size=128,
        )
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=AssertionError("expected SM120 SA4 decode path"),
        ):
            out_sa4 = impl._forward_paged(q_dec, cache, plan_dec)
        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            out_ref = impl._forward_paged(q_dec, cache, plan_dec)
        torch.testing.assert_close(
            out_ref, torch.full_like(out_ref, 2.0), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(out_sa4, out_ref, atol=1e-2, rtol=1e-2)

        # 2) Ragged Prefill with reused prefix=128 where historical page 1 has V_scale=2.0
        scales[1, 1, 0, :128] = 2.0
        lengths = [128]
        prefixes = [128]
        tokens = 128
        q_pre = torch.zeros((tokens, 3072), dtype=torch.bfloat16, device="cuda")
        table_pre = torch.tensor([[1, 2]], dtype=torch.int32, device="cuda")
        cu = torch.tensor([0, 128], dtype=torch.int32, device="cuda")
        pd = torch.tensor([128], dtype=torch.int32, device="cuda")
        # Select only block 0 (tokens 0..3 from historical page 1 with V_scale=2.0)
        sel_pre = torch.full((tokens, 2051), -1, dtype=torch.int32, device="cuda")
        for off in range(4):
            sel_pre[:, off] = off
        req_lens = (
            128 + torch.arange(1, tokens + 1, dtype=torch.int32, device="cuda")
        ).unsqueeze(0)
        for row in range(tokens):
            vlen = 128 + row + 1
            rem = vlen % 4
            for t in range(rem):
                sel_pre[row, 2048 + t] = (vlen // 4) * 4 + t
        plan_pre = IncrementalPrefillInputs(
            1,
            tokens,
            table_pre,
            128,
            [PrefillRequest(0, tokens, req_lens, sel_pre.unsqueeze(0), 128)],
            sel_pre,
            pd,
            cu,
        )
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=AssertionError("expected SM120 SA4 prefill path"),
        ):
            p_sa4 = impl._forward_ragged_paged(
                q_pre, cache, plan_pre, trusted_selected=True
            )
        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            p_ref = impl._forward_ragged_paged(
                q_pre, cache, plan_pre, trusted_selected=True
            )
        # Row 3 (vlen=132, no partial tail) attends ONLY to block 0 (V_scale=2.0) => exact 2.0
        torch.testing.assert_close(
            p_sa4[3], torch.full_like(p_sa4[3], 2.0), atol=1e-2, rtol=1e-2
        )
        self.assertLess(_max_row_rel_l2(p_sa4, p_ref), 0.008)

    def test_wide_table_verify_routes_on_every_graph_replay(self):
        batch, query_len, width = 2, 4, 259
        cache = self._make_fp8_cache(132, seed=42, heterogeneous_scales=True)
        table = (
            torch.arange(width, dtype=torch.int32, device="cuda") % 131 + 1
        ).repeat(batch, 1)
        q = torch.randn((8, 3072), dtype=torch.bfloat16, device="cuda") * 0.5
        gate = torch.randn_like(q)
        lens = torch.empty((batch, query_len), dtype=torch.int32, device="cuda")
        sel = torch.empty((batch, query_len, 2051), dtype=torch.int32, device="cuda")
        ws = self.sa4.DecodeWorkspace(q.device, max_tokens=8)
        impl = self._make_impl(is_cuda_graph=False)
        plan = PagedInputs(
            batch=batch,
            query_len=query_len,
            tokens=8,
            block_table=table,
            kv_lens=lens,
            selected_indices=sel,
            page_size=128,
        )

        def update(last):
            vis = list(range(8189, 8193)) + list(range(last - 3, last + 1))
            lens.copy_(
                torch.tensor(vis, dtype=torch.int32, device=q.device).view_as(lens)
            )
            blocks = _sample_blocks(vis, seed=101, device=q.device)
            blocks[:, 0] = torch.tensor([n // 4 - 1 for n in vis], device=q.device)
            # Keep the selected blocks unique after forcing a high physical position.
            for row in range(8):
                blocks[row, 1:].masked_fill_(blocks[row, 1:] == blocks[row, 0], -1)
            sel.copy_(_pack_tok_sel(blocks).view_as(sel))
            _append_partial_tails(sel, vis)

        def active():
            return sm120_sa4.try_sm120_sa4_decode(
                q,
                cache.kv_cache_base,
                table,
                lens,
                sel,
                batch=batch,
                query_len=query_len,
                head_num=12,
                kv_head_num=1,
                head_dim=256,
                page_size=128,
                kv_scale=cache.kv_scale_base,
                output_gate=gate,
                workspace=ws,
            )

        update(10240)
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            self.assertIsNotNone(active())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = active()
        for last in (8192, 10240, 16384, 16385, 16387, 10240):
            update(last)
            graph.replay()
            if last <= 16384:
                k, v = self.sa4.as_hnd_fp8_kv(cache.kv_cache_base)
                ref = self.sa4.decode_forward(
                    q,
                    k,
                    v,
                    table,
                    sel.view(8, -1),
                    lens.flatten(),
                    workspace=ws,
                    query_len=4,
                    max_seq_len=16384,
                    page0_sentinel=True,
                    output_gate=gate,
                    kv_scale=cache.kv_scale_base,
                )
            else:
                with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
                    ref = impl._forward_paged(q, cache, plan, output_gate=gate)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)

    def test_packed_count_zero_and_partial_group_across_graph_fallback(self):
        # A nonzero suffix must never contribute, even when visibility supplies a causal tail.
        device = torch.device("cuda")
        table = torch.ones((1, 259), dtype=torch.int32, device=device)
        basis = torch.eye(128, 256, device=device)
        cache = basis.expand(2, 2, 1, 128, 256).to(torch.float8_e4m3fn).contiguous()
        q = torch.zeros((4, 3072), device=device, dtype=torch.bfloat16)
        packed = torch.full((4, 2052), 16, dtype=torch.int32, device=device)
        packed[:, :8] = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], device=device)
        counts = (0, 1, 4, 6)
        packed[:, -1] = torch.tensor(counts, device=device)
        lens = torch.empty(4, dtype=torch.int32, device=device)
        ws = self.sa4.DecodeWorkspace(device, max_tokens=4)

        def forward():
            return sm120_sa4.try_sm120_sa4_decode(
                q,
                cache,
                table,
                lens,
                packed,
                batch=1,
                query_len=4,
                head_num=12,
                kv_head_num=1,
                head_dim=256,
                page_size=128,
                workspace=ws,
            )

        lens.fill_(128)
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            self.assertIsNotNone(forward())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = forward()
        for last, row_counts in (
            (10240, counts),
            (16384, counts[::-1]),
            (16385, counts),
            (8192, counts[::-1]),
        ):
            lens.copy_(torch.arange(last - 3, last + 1, device=device))
            packed[:, -1] = torch.tensor(row_counts, device=device)
            graph.replay()
            expected = torch.zeros((4, 12, 256), device=device, dtype=q.dtype)
            for row, count in enumerate(row_counts):
                if count:
                    ids = [4, 5, 6, 7, 0, 1][:count]
                    expected[row, :, ids] = 1.0 / count
            torch.testing.assert_close(
                out.view_as(expected), expected, atol=0.001, rtol=0.004
            )

    def test_wide_packed_count_padding_unit_scale_and_strided_gate(self):
        # One true block and nonzero unused storage. Only the prefix up to count is valid.
        cache = self._make_fp8_cache(132, seed=118)
        for batch, queries, visible, use_gate in (
            (1, 1, 16384, False),
            (3, 2, 16388, True),
        ):
            with self.subTest(batch=batch, queries=queries):
                n = batch * queries
                q = torch.zeros((n, 3072), dtype=torch.bfloat16, device="cuda")
                gate = (
                    torch.zeros((n, 3080), dtype=q.dtype, device=q.device)[:, :3072]
                    if use_gate
                    else None
                )
                table = (
                    torch.arange(259, dtype=torch.int32, device=q.device) % 131 + 1
                ).repeat(batch, 1)
                sel = torch.full((n, 2052), 16, dtype=torch.int32, device=q.device)
                sel[:, :4] = torch.arange(4, dtype=torch.int32, device=q.device)
                sel[:, -1] = 4
                lens = torch.full((n,), visible, dtype=torch.int32, device=q.device)
                if batch > 1:
                    lens[-queries:] = 0
                    sel[-queries:, -1] = 0
                args = dict(
                    batch=batch,
                    query_len=queries,
                    head_num=12,
                    kv_head_num=1,
                    head_dim=256,
                    page_size=128,
                    output_gate=gate,
                )
                actual = sm120_sa4.try_sm120_sa4_decode(
                    q, cache.kv_cache_base.flatten(1), table, lens, sel, **args
                )
                ref = cache.kv_cache_base[1, 1, 0, :4].float().mean(0).to(q.dtype)
                if use_gate:
                    ref = ref * 0.5
                ref = ref.repeat(12).expand_as(q).clone()
                if batch > 1:
                    ref[-queries:].zero_()
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_misaligned_contiguous_output_gate_falls_back_cleanly(self):
        """A contiguous 2B-aligned BF16 output_gate (storage_offset=1) must fall back, not raise."""
        impl = self._make_impl(kv_scale_is_unity=True)
        batch, query_len, seq_len = 2, 4, 512
        tokens = batch * query_len
        cache = self._make_fp8_cache(8, seed=42)
        table = (
            torch.arange(1, 5, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .repeat(batch, 1)
            .contiguous()
        )
        q = torch.randn((tokens, 3072), dtype=torch.bfloat16, device="cuda") * 0.5
        vis = [500 + i for i in range(tokens)]
        kv_lens = torch.tensor(vis, dtype=torch.int32, device="cuda").view(
            batch, query_len
        )
        sel = _pack_tok_sel(
            _sample_blocks(vis, seed=43, device=torch.device("cuda")), width=2051
        ).view(batch, query_len, 2051)
        _append_partial_tails(sel, vis)
        plan = PagedInputs(
            batch=batch,
            query_len=query_len,
            tokens=tokens,
            block_table=table,
            kv_lens=kv_lens,
            selected_indices=sel,
            page_size=128,
        )

        # Slice off 1 BF16 element: still contiguous, but data_ptr() % 8 == 2
        backing = torch.randn((tokens * 3072 + 1,), dtype=torch.bfloat16, device="cuda")
        misaligned_gate = backing[1:].view(tokens, 3072)
        self.assertTrue(misaligned_gate.is_contiguous())
        self.assertEqual(misaligned_gate.data_ptr() % 8, 2)

        self.assertIsNone(
            sm120_sa4.try_sm120_sa4_decode(
                q,
                cache.kv_cache_base,
                table,
                kv_lens,
                sel,
                batch=batch,
                query_len=query_len,
                head_num=12,
                kv_head_num=1,
                head_dim=256,
                page_size=128,
                kv_scale=cache.kv_scale_base,
                output_gate=misaligned_gate,
            )
        )
        actual = impl._forward_paged(q, cache, plan, output_gate=misaligned_gate)
        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            expected = impl._forward_paged(q, cache, plan, output_gate=misaligned_gate)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_concurrent_dual_stream_eager_and_dual_cuda_graph_isolation(self):
        """Concurrent eager streams and concurrent CUDA Graph replays must not corrupt workspaces."""
        batch, query_len, seq_len = 4, 4, 4096
        tokens = batch * query_len
        tw = seq_len // 128

        # Two caches with distinct constant V (+1.5 vs -2.0) make any cross-stream overwrite immediately obvious
        kv1 = torch.ones((tw + 4, 2, 1, 128, 256), dtype=torch.float32, device="cuda")
        kv1[:, 1].fill_(1.5)
        cache1 = SimpleNamespace(
            kv_cache_base=kv1.to(torch.float8_e4m3fn),
            kv_scale_base=torch.ones(
                (tw + 4, 2, 1, 128), dtype=torch.float32, device="cuda"
            ),
        )
        kv2 = torch.ones((tw + 4, 2, 1, 128, 256), dtype=torch.float32, device="cuda")
        kv2[:, 1].fill_(-2.0)
        cache2 = SimpleNamespace(
            kv_cache_base=kv2.to(torch.float8_e4m3fn),
            kv_scale_base=torch.ones(
                (tw + 4, 2, 1, 128), dtype=torch.float32, device="cuda"
            ),
        )
        table = (
            torch.arange(1, tw + 1, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .repeat(batch, 1)
            .contiguous()
        )
        q1 = torch.randn((tokens, 3072), dtype=torch.bfloat16, device="cuda") * 0.25
        q2 = torch.randn((tokens, 3072), dtype=torch.bfloat16, device="cuda") * 0.25
        vis = [seq_len] * tokens
        kv_lens = torch.tensor(vis, dtype=torch.int32, device="cuda").view(
            batch, query_len
        )
        sel = _pack_tok_sel(
            _sample_blocks(vis, seed=88, device=torch.device("cuda")), width=2051
        ).view(batch, query_len, 2051)
        plan = PagedInputs(
            batch=batch,
            query_len=query_len,
            tokens=tokens,
            block_table=table,
            kv_lens=kv_lens,
            selected_indices=sel,
            page_size=128,
        )

        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        impl_eager = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=False)

        # 1) Concurrent Eager Decode across two streams
        torch.cuda.synchronize()
        for _ in range(10):
            with torch.cuda.stream(s1):
                o1 = impl_eager._forward_paged(q1, cache1, plan)
            with torch.cuda.stream(s2):
                o2 = impl_eager._forward_paged(q2, cache2, plan)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                o1, torch.full_like(o1, 1.5), atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                o2, torch.full_like(o2, -2.0), atol=1e-2, rtol=1e-2
            )

        # 2) Concurrent Eager Ragged Prefill across two streams
        p_lengths = [256]
        p_prefixes = [2048]
        p_tokens = 256
        pq1 = torch.randn((p_tokens, 3072), dtype=torch.bfloat16, device="cuda") * 0.25
        pq2 = torch.randn((p_tokens, 3072), dtype=torch.bfloat16, device="cuda") * 0.25
        p_vis = [2048 + i + 1 for i in range(p_tokens)]
        p_sel = _pack_tok_sel(
            _sample_blocks(p_vis, seed=89, device=torch.device("cuda")), width=2051
        )
        _append_partial_tails(p_sel, p_vis)
        cu = torch.tensor([0, p_tokens], dtype=torch.int32, device="cuda")
        pd = torch.tensor(p_prefixes, dtype=torch.int32, device="cuda")
        req_lens = torch.tensor(p_vis, dtype=torch.int32, device="cuda").unsqueeze(0)
        p_plan = IncrementalPrefillInputs(
            1,
            p_tokens,
            table[:1].contiguous(),
            128,
            [PrefillRequest(0, p_tokens, req_lens, p_sel.unsqueeze(0), 2048)],
            p_sel,
            pd,
            cu,
        )
        for _ in range(6):
            with torch.cuda.stream(s1):
                po1 = impl_eager._forward_ragged_paged(
                    pq1, cache1, p_plan, trusted_selected=True
                )
            with torch.cuda.stream(s2):
                po2 = impl_eager._forward_ragged_paged(
                    pq2, cache2, p_plan, trusted_selected=True
                )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                po1, torch.full_like(po1, 1.5), atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                po2, torch.full_like(po2, -2.0), atol=1e-2, rtol=1e-2
            )

        # 3) Concurrent CUDA Graph replays across two streams with per-instance workspaces
        g_impl1 = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=True)
        g_impl2 = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=True)
        # Warm outside capture (creates per-instance isolated DecodeWorkspaces)
        g_impl1._forward_paged(q1, cache1, plan)
        g_impl2._forward_paged(q2, cache2, plan)
        self.assertIsNotNone(g_impl1._sm120_sa4_decode_ws)
        self.assertIsNotNone(g_impl2._sm120_sa4_decode_ws)
        self.assertIsNot(g_impl1._sm120_sa4_decode_ws, g_impl2._sm120_sa4_decode_ws)
        torch.cuda.synchronize()

        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=s1):
            go1 = g_impl1._forward_paged(q1, cache1, plan)
        with torch.cuda.graph(g2, stream=s2):
            go2 = g_impl2._forward_paged(q2, cache2, plan)
        torch.cuda.synchronize()

        for _ in range(20):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                go1, torch.full_like(go1, 1.5), atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                go2, torch.full_like(go2, -2.0), atol=1e-2, rtol=1e-2
            )

    def test_decode_cuda_graph_capture_and_inplace_replay(self):
        impl = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=True)
        batch, query_len, seq_len = 8, 4, 8192
        tokens = batch * query_len
        tw = seq_len // 128
        cache = self._make_fp8_cache(tw + 16, seed=77, heterogeneous_scales=True)
        table = (
            torch.arange(1, tw + 1, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .repeat(batch, 1)
            .contiguous()
        )
        qkv = torch.randn((tokens, 3584), device="cuda", dtype=torch.bfloat16) * 0.5
        q = qkv[:, :3072]
        gate = torch.randn((tokens, 3072), device="cuda", dtype=torch.bfloat16)
        vis1 = [
            min(seq_len, 6000 + b * 77 + i)
            for b in range(batch)
            for i in range(query_len)
        ]
        kv_lens = torch.tensor(vis1, dtype=torch.int32, device="cuda").view(
            batch, query_len
        )
        sel = _pack_tok_sel(
            _sample_blocks(vis1, seed=78, device=torch.device("cuda")), width=2051
        ).view(batch, query_len, 2051)
        _append_partial_tails(sel, vis1)

        plan = PagedInputs(
            batch=batch,
            query_len=query_len,
            tokens=tokens,
            block_table=table,
            kv_lens=kv_lens,
            selected_indices=sel,
            page_size=128,
        )
        eager1 = impl._forward_paged(q, cache, plan, output_gate=gate).clone()
        impl._forward_paged(q, cache, plan, output_gate=gate)
        torch.cuda.synchronize()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = impl._forward_paged(q, cache, plan, output_gate=gate)
        torch.cuda.current_stream().wait_stream(stream)

        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager1))

        ref_impl = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=False)
        for step in range(3):
            qkv.normal_(0, 0.5)
            gate.normal_(0, 1.0)
            cache.kv_scale_base[:, 1].mul_(-1.25)
            vis_s = [
                min(seq_len, 4096 + (step + 1) * 311 + b * 53 + i)
                for b in range(batch)
                for i in range(query_len)
            ]
            kv_lens.copy_(
                torch.tensor(vis_s, dtype=torch.int32, device="cuda").view(
                    batch, query_len
                )
            )
            new_sel = _pack_tok_sel(
                _sample_blocks(vis_s, seed=100 + step, device=torch.device("cuda")),
                width=2051,
            ).view(batch, query_len, 2051)
            _append_partial_tails(new_sel, vis_s)
            sel.copy_(new_sel)
            graph.replay()
            torch.cuda.synchronize()
            replay_out = out.clone()
            with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
                ref_out = ref_impl._forward_paged(q, cache, plan, output_gate=gate)
            self.assertLess(_max_row_rel_l2(replay_out, ref_out), 0.008)

    def test_ragged_prefill_parity_and_untrusted_fallback(self):
        impl = self._make_impl(kv_scale_is_unity=True)
        lengths = [257, 513]
        prefixes = [4096, 6144]
        tokens = sum(lengths)
        max_vis = max(p + l for p, l in zip(prefixes, lengths))
        tw = math.ceil(max_vis / 128)
        cache = self._make_fp8_cache(tw + 16, seed=91, heterogeneous_scales=True)
        table = (
            torch.arange(1, tw + 1, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .repeat(len(lengths), 1)
            .contiguous()
        )
        qkv = torch.randn((tokens, 3584), device="cuda", dtype=torch.bfloat16) * 0.5
        q = qkv[:, :3072]
        cu = torch.tensor([0, lengths[0], tokens], dtype=torch.int32, device="cuda")
        pd = torch.tensor(prefixes, dtype=torch.int32, device="cuda")

        vis = []
        for l, p in zip(lengths, prefixes):
            for i in range(l):
                vis.append(p + i + 1)
        sel_blk = _sample_blocks(vis, seed=92, device=torch.device("cuda"))
        sel = _pack_tok_sel(sel_blk, width=2051)
        _append_partial_tails(sel, vis)

        impl.is_prefill, impl.is_target_verify = True, False
        impl.attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor(lengths, dtype=torch.int32),
            prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
            cu_seqlens_device=cu,
            kv_cache_kernel_block_id_device=table,
            is_s_padded=False,
        )
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, sel)

        with patch.object(
            self.sa4,
            "prefill_forward",
            autospec=True,
            side_effect=self.sa4.prefill_forward,
        ) as native:
            actual = impl._forward_ragged_paged(q, cache, plan, trusted_selected=True)
        self.assertIsNone(native.call_args.args[5])

        stale_cu = cu.clone()
        stale_cu[1] += 1
        external = replace(plan, cu_seqlens=stale_cu, partition_validated=False)
        with self.assertRaisesRegex(ValueError, "cu_seqlens"):
            impl._forward_ragged_paged(q, cache, external, trusted_selected=True)

        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            expected = impl._forward_ragged_paged(q, cache, plan, trusted_selected=True)

        self.assertEqual(actual.shape, (tokens, 3072))
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertLess(_max_row_rel_l2(actual, expected), 0.008)

        with patch.object(
            sm120_sa4,
            "try_sm120_sa4_ragged_prefill",
            side_effect=AssertionError("untrusted selection must not enter SM120 SA4"),
        ):
            impl._forward_ragged_paged(q, cache, plan, trusted_selected=False)

    def test_model_shared_decode_workspace_multi_graph_and_compact_memory(self):
        """Multiple captured graphs of one model share one compact ~6 MiB DecodeWorkspace."""
        device = torch.device("cuda", torch.cuda.current_device())
        pool = sm120_sa4.Sm120Sa4ModelWorkspaces()
        ws = pool.get_or_create_graph_decode(self.sa4, device, 128)
        self.assertEqual(ws.max_tokens, 128)
        self.assertEqual(ws.max_splits, 4)
        ws_bytes = ws.partial_o.nbytes + ws.partial_stats.nbytes
        self.assertEqual(
            ws_bytes, 128 * 12 * 4 * (256 + 2) * 4
        )  # 6.05 MiB, not 48.375 MiB

        tw = 32
        cache = self._make_fp8_cache(tw + 4, seed=131, heterogeneous_scales=True)
        graphs = []
        outputs = []
        refs = []
        keep_alive = []
        ref_impl = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=False)
        stream = torch.cuda.Stream()
        for batch, query_len in ((1, 1), (4, 4), (8, 4)):
            tokens = batch * query_len
            impl = self._make_impl(kv_scale_is_unity=True, is_cuda_graph=True)
            impl._sm120_sa4_pool = pool
            table = (
                torch.arange(1, tw + 1, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .repeat(batch, 1)
                .contiguous()
            )
            q = torch.randn((tokens, 3072), dtype=torch.bfloat16, device=device) * 0.5
            gate = torch.randn_like(q)
            vis = [min(tw * 128, 2048 + i * 37) for i in range(tokens)]
            kv_lens = torch.tensor(vis, dtype=torch.int32, device=device).view(
                batch, query_len
            )
            sel = _pack_tok_sel(
                _sample_blocks(vis, seed=140 + tokens, device=device), width=2051
            ).view(batch, query_len, 2051)
            _append_partial_tails(sel, vis)
            plan = PagedInputs(
                batch=batch,
                query_len=query_len,
                tokens=tokens,
                block_table=table,
                kv_lens=kv_lens,
                selected_indices=sel,
                page_size=128,
            )
            keep_alive.append((impl, table, q, gate, kv_lens, sel, plan))
            with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
                refs.append(ref_impl._forward_paged(q, cache, plan, output_gate=gate))
            torch.cuda.synchronize()

            # Capture directly without allocating any new DecodeWorkspace.
            with patch.object(
                self.sa4,
                "DecodeWorkspace",
                side_effect=AssertionError(
                    "expected reuse of pre-allocated model DecodeWorkspace"
                ),
            ):
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = impl._forward_paged(q, cache, plan, output_gate=gate)
                torch.cuda.current_stream().wait_stream(stream)
            self.assertIs(impl._sm120_sa4_decode_ws, ws)
            graphs.append(graph)
            outputs.append(out)

        for graph, out, ref in zip(graphs, outputs, refs):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertLess(_max_row_rel_l2(out, ref), 0.008)

        pool.close()
        self.assertIsNone(pool.graph_decode_ws)

    def test_model_budgeted_prefill_workspace_parity_and_over_budget_fallback(self):
        """Budgeted model prefill workspace hits SA4 within cap and falls back above cap."""
        device = torch.device("cuda", torch.cuda.current_device())
        pool = sm120_sa4.Sm120Sa4ModelWorkspaces()
        pool.prefill_max_g2_capacity = 200
        key = sm120_sa4._stream_key(device)
        ws = self.sa4.PrefillWorkspace(device, initial_g2_capacity=200)
        pool.prefill_workspaces[key] = ws
        initial_entries_numel = ws.g2_entries.numel()

        impl = self._make_impl(kv_scale_is_unity=True)
        impl._sm120_sa4_pool = pool
        tw = 40
        cache = self._make_fp8_cache(tw + 4, seed=161, heterogeneous_scales=True)

        def run_case(seq_len: int):
            table = (
                torch.arange(1, tw + 1, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .contiguous()
            )
            q = torch.randn((seq_len, 3072), dtype=torch.bfloat16, device=device) * 0.5
            cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
            pd = torch.tensor([1024], dtype=torch.int32, device=device)
            vis = [1024 + i + 1 for i in range(seq_len)]
            sel = _pack_tok_sel(
                _sample_blocks(vis, seed=170 + seq_len, device=device), width=2051
            )
            _append_partial_tails(sel, vis)
            req_lens = torch.tensor(vis, dtype=torch.int32, device=device).unsqueeze(0)
            plan = IncrementalPrefillInputs(
                1,
                seq_len,
                table,
                128,
                [PrefillRequest(0, seq_len, req_lens, sel.unsqueeze(0), 1024)],
                sel,
                pd,
                cu,
            )
            return q, plan

        # 256 tokens -> needed_g2=128 <= 200: must hit SA4 fast path without reallocating.
        q_ok, plan_ok = run_case(256)
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=AssertionError("expected budgeted SA4 prefill fast path"),
        ):
            out_ok = impl._forward_ragged_paged(
                q_ok, cache, plan_ok, trusted_selected=True
            )
        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            ref_ok = impl._forward_ragged_paged(
                q_ok, cache, plan_ok, trusted_selected=True
            )
        self.assertLess(_max_row_rel_l2(out_ok, ref_ok), 0.008)
        self.assertEqual(ws.g2_entries.numel(), initial_entries_numel)

        # 512 tokens -> needed_g2=256 > 200: must decline SA4 cleanly without growing workspace.
        q_big, plan_big = run_case(512)
        with patch.object(
            self.sa4,
            "prefill_forward",
            side_effect=AssertionError("over-budget prefill must fall back cleanly"),
        ):
            out_big = impl._forward_ragged_paged(
                q_big, cache, plan_big, trusted_selected=True
            )
        with patch.dict(os.environ, {"QWEN_SM120_QSA_SA4": "0"}):
            ref_big = impl._forward_ragged_paged(
                q_big, cache, plan_big, trusted_selected=True
            )
        torch.testing.assert_close(out_big, ref_big, atol=0, rtol=0)
        self.assertEqual(ws.g2_entries.numel(), initial_entries_numel)

        pool.close()
        self.assertEqual(len(pool.prefill_workspaces), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
