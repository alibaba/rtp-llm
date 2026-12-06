"""ERNIE-5.5 paged-KV pool unit tests and MultiMax logits-hook tests.

Verifies :class:`ErniePagedPools` slot math, stride-padding isolation, ring
survivor/retention masks, fail-loud guards, :meth:`Ernie55Model.forward`
warmup/decode/target-verify dispatch, and :meth:`Ernie55Model.forward_post_layers`.
"""

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    H_TAGS,
    STRIDE_PAD,
    FakeKVCache,
    FakeRequest,
    prefill,
)


class ErniePagedPoolsUnitTest(unittest.TestCase):
    """Slot math / fail-loud contracts of ErniePagedPools (no checkpoint)."""

    def setUp(self):
        from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.args = Ernie55Args()
        self.cache = FakeKVCache([H_TAGS, D_TAGS], 2, 8, self.device, self.args)

    def _pools(self, tables, kv_dtype=torch.bfloat16):
        from rtp_llm.models_py.modules.ernie55.paged_pools import ErniePagedPools

        bt = {
            tag: torch.tensor([row], dtype=torch.int32, device=self.device)
            for tag, row in tables.items()
        }
        return ErniePagedPools(self.cache, bt, self.args, kv_dtype)

    def test_tags_match_kv_cache_desc(self):
        from rtp_llm.models.ernie55 import kv_cache as desc
        from rtp_llm.models_py.modules.ernie55 import paged_pools as pp

        self.assertEqual(
            (
                pp.HCA_KV_TAG,
                pp.HCA_STATE_TAG,
                pp.SWA_KV_TAG,
                pp.D_KV_TAG,
                pp.INDEXER_KV_TAG,
            ),
            (
                desc.HCA_KV_TAG,
                desc.HCA_STATE_TAG,
                desc.SWA_KV_TAG,
                desc.D_KV_TAG,
                desc.INDEXER_KV_TAG,
            ),
        )
        self.assertEqual(desc.H_LAYER_TAGS, H_TAGS)
        self.assertEqual(desc.D_LAYER_TAGS, D_TAGS)

    def test_slot_math(self):
        pools = self._pools(
            {
                "swa_kv": [3, 5],
                "hca_state": [2, 4],
                "hca_kv": [6, 7],
                "d_kv": [1, 2],
                "ernie_indexer_kv": [3, 4],
            }
        )
        P = lambda *v: torch.tensor(v, dtype=torch.long, device=self.device)
        blk, ent = pools.slots("swa_kv", 0, P(200, 256, 300))
        self.assertEqual(blk.tolist(), [3, 5, 5])
        self.assertEqual(ent.tolist(), [200 % 130, 256 % 130, 300 % 130])
        # state ring wraps the block-table column: (600 // 256) % 2 == 0
        blk, ent = pools.slots("hca_state", 0, P(600, 300))
        self.assertEqual(blk.tolist(), [2, 4])
        self.assertEqual(ent.tolist(), [600 % 130, 300 % 130])
        # hca_kv: 2 compressed entries per 256-token block
        blk, ent = pools.slots("hca_kv", 0, P(0, 128, 256, 384))
        self.assertEqual(blk.tolist(), [6, 6, 7, 7])
        self.assertEqual(ent.tolist(), [0, 1, 0, 1])
        blk, ent = pools.slots("d_kv", 0, P(5, 261))
        self.assertEqual(blk.tolist(), [1, 2])
        self.assertEqual(ent.tolist(), [5, 5])

    def test_roundtrip_and_padding(self):
        pools = self._pools({"d_kv": [1, 2]})
        pos = torch.arange(0, 300, device=self.device)
        vals = torch.randn(300, 576, device=self.device).to(torch.bfloat16)
        pools.write(1, "d_kv", 0, pos, vals)
        self.assertTrue(torch.equal(pools.read(1, "d_kv", 0, pos), vals))
        # the stride padding bytes stay untouched (0xFF)
        raw = self.cache.pools[(1, "d_kv")]
        self.assertTrue(bool((raw[1:3, -STRIDE_PAD:] == 0xFF).all()))

    def test_fail_loud(self):
        from rtp_llm.models_py.modules.ernie55 import paged_pools as pp

        pools = self._pools({"swa_kv": [0, 3], "hca_kv": [1]})
        P = lambda *v: torch.tensor(v, dtype=torch.long, device=self.device)
        with self.assertRaisesRegex(RuntimeError, pp.UNALLOCATED_TAG):
            pools.read(0, "swa_kv", 0, P(5))  # block id 0 = unallocated
        with self.assertRaisesRegex(RuntimeError, pp.UNALLOCATED_TAG):
            pools.read(0, "hca_kv", 0, P(256))  # beyond the block table
        with self.assertRaisesRegex(RuntimeError, pp.DUPLICATE_TAG):
            pools.write(0, "swa_kv", 0, P(256, 256 + 130), torch.zeros(2, 512))
        # FP8-width pools are rejected (logical 512 B entries < 1024 B BF16)
        fp8_cache = FakeKVCache([H_TAGS], 1, 4, self.device, self.args)
        from rtp_llm.models_py.modules.ernie55.paged_pools import ErniePagedPools

        bt = {"hca_kv": torch.tensor([[1]], dtype=torch.int32, device=self.device)}
        fp8_pools = ErniePagedPools(fp8_cache, bt, self.args, torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, pp.LAYOUT_TAG):
            fp8_pools.view(0, "hca_kv")

    def test_ring_survivors(self):
        pools = self._pools({"swa_kv": [3, 5]})
        pos = torch.arange(0, 300, device=self.device)
        keep = pools.ring_survivors("swa_kv", pos, 300)
        # block 0: last 130 positions before 256; block 1: last 130 before 300
        expect = ((pos >= 126) & (pos < 256)) | (pos >= 256)
        self.assertTrue(torch.equal(keep, expect))

    def test_allocated_mask(self):
        pools = self._pools({"swa_kv": [0, 5], "hca_state": [0, 4]})
        pos = torch.tensor([10, 300, 600], device=self.device)
        self.assertEqual(
            pools.allocated("swa_kv", 0, pos).tolist(), [False, True, False]
        )
        # state ring wraps the column: (600 // 256) % 2 == 0 -> NULL
        self.assertEqual(
            pools.allocated("hca_state", 0, pos).tolist(), [False, True, False]
        )

    def test_retained_ring_positions(self):
        from rtp_llm.models_py.modules.ernie55.paged_pools import ErniePagedPools

        pos = torch.arange(0, 300, device=self.device)
        swa = ErniePagedPools.retained("swa_kv", pos, 300, 128, 128)
        self.assertTrue(torch.equal(swa, pos >= 173))  # last W-1 = 127 rows
        st = ErniePagedPools.retained("hca_state", pos, 300, 128, 128)
        self.assertTrue(torch.equal(st, pos >= 256))  # trailing interval
        st = ErniePagedPools.retained("hca_state", pos[:256], 256, 128, 128)
        self.assertFalse(bool(st.any()))  # aligned end: nothing to persist

    def test_dispatch_warmup_and_target_verify(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
        from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

        warm = SimpleNamespace(
            kv_cache=None,
            transformer=None,
            args=self.args,
            _emit_mtp_pre_hc=False,
            _capture_mtp_target_hidden=False,
        )
        ids = torch.zeros(5, dtype=torch.int32)
        out = Ernie55Model.forward(warm, PyModelInputs(input_ids=ids))
        self.assertEqual(tuple(out.hidden_states.shape), (5, self.args.dim))
        # Multi-token target_verify now dispatches into forward_decode (covered
        # end-to-end in ernie55_mtp_paged_test); verify both C++ normal decode
        # (where input_lengths holds prompt_len and cu_seqlens is [0, 0]) and
        # multi-token target_verify dispatch with a 0-layer stub transformer:
        stub_model = SimpleNamespace(
            embed=torch.zeros(
                16, self.args.dim, device=self.device, dtype=torch.bfloat16
            ),
            n=self.args.hc_mult,
            args=self.args,
            use_fused=False,
            layers=[],
            hc_head=SimpleNamespace(head=lambda x: x.mean(dim=1).to(torch.bfloat16)),
            final_norm=lambda x: x,
            begin_dp_ep_step=lambda *a, **kw: None,
            end_dp_ep_step=lambda: None,
        )
        req = FakeRequest(self.cache)
        prefill(
            stub_model,
            self.cache,
            [req],
            [(torch.tensor([1, 2, 3], device=self.device), 0)],
            self.device,
        )
        live = SimpleNamespace(
            kv_cache=self.cache,
            transformer=stub_model,
            args=self.args,
            _emit_mtp_pre_hc=False,
            _capture_mtp_target_hidden=False,
            _cp_enabled=False,
            _last_cp_prefill_ctx=None,
            _mtp_target_hidden_states=None,
            _build_prepare_streams_fn=lambda _inputs: None,
        )
        req.ensure(4)
        dec_by_tag = {}
        for tag in self.cache.group_tags:
            a = PyAttentionInputs()
            a.is_prefill = False
            a.is_target_verify = False
            a.input_lengths = torch.tensor([3], dtype=torch.int32)
            a.cu_seqlens = torch.tensor([0, 0], dtype=torch.int32)
            a.sequence_lengths = torch.tensor([3], dtype=torch.int32)
            a.kv_cache_kernel_block_id_device = torch.tensor(
                [req.tables[tag]], dtype=torch.int32, device=self.device
            )
            dec_by_tag[tag] = a
        dec_out = Ernie55Model.forward(
            live,
            PyModelInputs(
                input_ids=torch.tensor([4], device=self.device),
                attention_inputs=dec_by_tag,
            ),
        )
        self.assertEqual(tuple(dec_out.hidden_states.shape), (1, self.args.dim))
        req.ensure(6)
        by_tag = {}
        for tag in self.cache.group_tags:
            a = PyAttentionInputs()
            a.is_prefill = False
            a.is_target_verify = True
            a.input_lengths = torch.tensor([2], dtype=torch.int32)
            a.prefix_lengths = torch.tensor([4], dtype=torch.int32)
            a.sequence_lengths = torch.tensor([3], dtype=torch.int32)
            a.kv_cache_kernel_block_id_device = torch.tensor(
                [req.tables[tag]], dtype=torch.int32, device=self.device
            )
            by_tag[tag] = a
        verify_out = Ernie55Model.forward(
            live,
            PyModelInputs(
                input_ids=torch.tensor([5, 6], device=self.device),
                attention_inputs=by_tag,
            ),
        )
        self.assertEqual(tuple(verify_out.hidden_states.shape), (2, self.args.dim))


class Ernie55LogitsHookTest(unittest.TestCase):
    """``Ernie55Model._apply_multimax`` and ``forward_post_layers`` — the
    MultiMax correction applied to engine logits."""

    # released checkpoint values (model.lm_head.multimax_{ranges,ts}, BF16)
    R = (14.875, 15.8125, 8.75, 0.3046875)
    T = (-0.095703125, 0.470703125, -0.15625, -0.01531982421875)

    def _self(self, ranges, ts):
        return SimpleNamespace(
            transformer=SimpleNamespace(
                multimax_ranges=ranges,
                multimax_ts=ts,
                multimax_ranges_f32=None,
                multimax_ts_f32=None,
            )
        )

    def test_matches_eager_multimax_and_reference_formula(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
        from rtp_llm.models_py.modules.ernie55.quant import multimax

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.Generator().manual_seed(5)
        logits = (torch.randn(6, 1000, generator=g) * 20).to(device)
        ranges = torch.tensor(self.R, dtype=torch.bfloat16, device=device)
        ts = torch.tensor(self.T, dtype=torch.bfloat16, device=device)
        got = Ernie55Model._apply_multimax(self._self(ranges, ts), logits)
        self.assertEqual(got.dtype, torch.float32)
        self.assertEqual(got.shape, logits.shape)
        self.assertTrue(torch.equal(got, multimax(logits, ranges, ts)))
        r, t = self.R, self.T
        relu = torch.relu
        ref = (
            logits
            + t[0] * relu(r[0] - logits)
            + t[1] * relu(logits - r[1])
            + t[2] * relu(r[2] - logits) ** 2
            + t[3] * relu(logits - r[3]) ** 2
        )
        torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-5)
        self.assertGreater((got - logits).abs().max().item(), 1.0)  # non-identity

    def test_identity_when_zero_or_absent(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

        logits = torch.randn(3, 50) * 20
        zeros = torch.zeros(4, dtype=torch.bfloat16)
        out = Ernie55Model._apply_multimax(self._self(zeros, zeros), logits)
        self.assertTrue(torch.equal(out, logits))
        self.assertIs(
            Ernie55Model._apply_multimax(self._self(None, None), logits), logits
        )
        absent = SimpleNamespace(transformer=None)
        self.assertIs(Ernie55Model._apply_multimax(absent, logits), logits)


class Ernie55W3aHotPathUnitTest(unittest.TestCase):
    """M-6 decode batch parsing (>8 batch) and eager hc.py pre-packed weight parity."""

    def test_parse_decode_batch_b16_uniform_and_ragged(self):
        from rtp_llm.models_py.modules.ernie55.decode.forward import _parse_decode_batch
        from rtp_llm.ops.compute_ops import PyAttentionInputs

        B = 16
        a = PyAttentionInputs()
        a.is_prefill = False
        a.is_target_verify = False
        a.sequence_lengths = torch.arange(10, 10 + B, dtype=torch.int32)
        a.input_lengths = torch.full((B,), 100, dtype=torch.int32)
        reqs, pos = _parse_decode_batch({"d_kv": a}, None, B)
        self.assertEqual(len(reqs), B)
        self.assertEqual(reqs[0], (0, 1, 10))
        self.assertEqual(reqs[-1], (15, 1, 25))
        self.assertEqual(pos.tolist(), list(range(10, 10 + B)))

        # Ragged target verify across B=12
        B_r = 12
        lens = [2 if (i % 2 == 0) else 3 for i in range(B_r)]
        starts = [50 + i * 7 for i in range(B_r)]
        a2 = PyAttentionInputs()
        a2.is_prefill = True
        a2.is_target_verify = True
        a2.input_lengths = torch.tensor(lens, dtype=torch.int32)
        a2.prefix_lengths = torch.tensor(starts, dtype=torch.int32)
        reqs2, pos2 = _parse_decode_batch({"d_kv": a2}, None, sum(lens))
        self.assertEqual(len(reqs2), B_r)
        expect_pos = []
        for l_b, p_b in zip(lens, starts):
            expect_pos.extend(range(p_b, p_b + l_b))
        self.assertEqual(pos2.tolist(), expect_pos)

    def test_fp8_132b_subpage64_indexer_kv_write_and_read(self):
        from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
        from rtp_llm.models_py.modules.ernie55.paged_pools import (
            INDEXER_KV_TAG,
            ErniePagedPools,
        )
        from rtp_llm.test.community.ernie55.fake_kv_cache import (
            D_TAGS,
            H_TAGS,
            FakeKVCache,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args = Ernie55Args()
        cache = FakeKVCache([H_TAGS, D_TAGS], 2, 4, dev, args)
        self.assertEqual(cache.entry_bytes[INDEXER_KV_TAG], args.index_head_dim + 4)
        bt = torch.tensor([[1]], dtype=torch.int32, device=dev)
        pools = ErniePagedPools(cache, {INDEXER_KV_TAG: bt}, args, torch.bfloat16)
        self.assertEqual(pools._index_head_dim, args.index_head_dim)
        # Exercise positions crossing subpage-64 boundaries (0, 63, 64, 127, 128, 199) inside TPB=256 block.
        pos = torch.tensor([0, 63, 64, 127, 128, 199], dtype=torch.long, device=dev)
        torch.manual_seed(19)
        vals = (torch.randn(pos.numel(), args.index_head_dim, device=dev) * 0.5).to(
            torch.bfloat16
        )
        pools.write(1, INDEXER_KV_TAG, 0, pos, vals)
        got = pools.read(1, INDEXER_KV_TAG, 0, pos)
        self.assertEqual(
            (got.dtype, tuple(got.shape)),
            (torch.bfloat16, (pos.numel(), args.index_head_dim)),
        )
        rel_err = float(
            (got.float() - vals.float()).norm() / vals.float().norm().clamp_min(1e-12)
        )
        self.assertLess(rel_err, 0.08)

        # is_s_padded=True zero-block entries stay isolated on read/write.
        pad_bt = torch.tensor([[0, 2]], dtype=torch.int32, device=dev)
        pools_pad = ErniePagedPools(
            cache, {INDEXER_KV_TAG: pad_bt}, args, torch.bfloat16, is_s_padded=True
        )
        pad_pos = torch.tensor([5, 260, 330], dtype=torch.long, device=dev)
        pad_vals = (
            torch.ones(
                (pad_pos.numel(), args.index_head_dim), dtype=torch.bfloat16, device=dev
            )
            * 2.0
        )
        pools_pad.write(1, INDEXER_KV_TAG, 0, pad_pos, pad_vals)
        pad_got = pools_pad.read(1, INDEXER_KV_TAG, 0, pad_pos)
        self.assertEqual(float(pad_got[0].abs().max()), 0.0)
        torch.testing.assert_close(pad_got[1:], pad_vals[1:], rtol=0.08, atol=0.1)


class Ernie55Opt1VectorizedValidationAndL2PolicyTest(unittest.TestCase):
    """Vectorized validate_cpu_block_tables parity (B>=1 ragged) & FlashMLA L2 policy."""

    def test_validate_cpu_block_tables_ragged_and_errors(self):
        from rtp_llm.models_py.modules.ernie55.paged_pools import (
            D_KV_TAG,
            FULL_POOL_TAGS,
            HCA_KV_TAG,
            HCA_STATE_TAG,
            INDEXER_KV_TAG,
            RING_POOL_TAGS,
            SWA_KV_TAG,
            UNALLOCATED_TAG,
            validate_cpu_block_tables,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs

        ALL_TAGS = FULL_POOL_TAGS + RING_POOL_TAGS

        tpb = 256
        mb = 300
        kv_cache = SimpleNamespace(
            group_tags=list(ALL_TAGS),
            get_kernel_seq_size_per_block=lambda _tag: tpb,
            get_seq_size_per_block=lambda _tag: tpb,
            get_entries_per_block=lambda _tag: 256,
        )

        def _make_inputs(rows, target_tag=None):
            bt = torch.arange(1, 1 + len(rows) * mb, dtype=torch.int32).view(
                len(rows), mb
            )
            bt_bad = bt.clone()
            for b, rvals in enumerate(rows):
                if rvals is not None:
                    for col, val in rvals.items():
                        bt_bad[b, col] = val
            by_tag = {}
            for tag in ALL_TAGS:
                a = PyAttentionInputs()
                a.kv_cache_kernel_block_id = (
                    bt_bad.clone()
                    if (target_tag is None or tag == target_tag)
                    else bt.clone()
                )
                by_tag[tag] = a
            return by_tag

        # 1) Valid heterogeneous ragged batch (B=5: cold short, 64K high-reuse, unaligned, 0-length)
        bounds_ragged = [
            (0, 64, 0),
            (64, 6656, 58880),
            (6720, 0, 128),
            (6720, 300, 1025),
            (7020, 1, 65535),
        ]
        validate_cpu_block_tables(_make_inputs([None] * 5), kv_cache, bounds_ragged)
        # B=1 boundary
        validate_cpu_block_tables(_make_inputs([None]), kv_cache, [(0, 129, 0)])

        # 2) Unallocated zero/negative block & OOB checks across every tag category
        for bad_tag, bad_bounds, col_zero in (
            (D_KV_TAG, [(0, 6656, 58880)], 250),
            (INDEXER_KV_TAG, [(0, 100, 1000)], 4),
            (HCA_KV_TAG, [(0, 512, 512)], 3),
            (SWA_KV_TAG, [(0, 64, 58880)], 58880 // tpb),
            (HCA_STATE_TAG, [(0, 200, 1025)], 1024 // tpb),
        ):
            inp = _make_inputs([None, {col_zero: 0}], target_tag=bad_tag)
            b_list = [(0, 10, 0), bad_bounds[0]]
            with self.assertRaises(RuntimeError) as cm:
                validate_cpu_block_tables(inp, kv_cache, b_list)
            self.assertIn(UNALLOCATED_TAG, str(cm.exception))
            self.assertIn(f"tag={bad_tag} req=1 col={col_zero}", str(cm.exception))

        # OOB column >= mb
        inp_oob = _make_inputs([None])
        with self.assertRaises(RuntimeError) as cm_oob:
            validate_cpu_block_tables(inp_oob, kv_cache, [(0, 256, mb * tpb)])
        self.assertIn(UNALLOCATED_TAG, str(cm_oob.exception))
        self.assertIn(f"col={mb}", str(cm_oob.exception))

    def test_d_indexer_attn_disables_l2_persist_by_default(self):
        import os

        import rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn as _dia

        _dia._ensure_l2_persist_configured()
        self.assertEqual(os.environ.get("FLASH_MLA_NO_L2_PERSIST"), "1")


if __name__ == "__main__":
    unittest.main()
