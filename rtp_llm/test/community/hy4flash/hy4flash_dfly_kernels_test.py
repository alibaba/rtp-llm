import unittest
import torch
import rtp_llm.models_py.modules.hy4flash.dfly_kernels as dk
from rtp_llm.models_py.modules.hy4flash.dfly import (Hy4DflyAttention, Hy4DflyDraft,)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (make_dfly_args as _mini_dfly_args, make_dfly_layer_weights as _layer_lw)
_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = dk._HAS_TRITON
_GPU = _CUDA and _TRITON
torch.manual_seed(3)
_UNPARSED = unittest.skipUnless(_GPU, "NVIDIA CUDA + triton required")
@_UNPARSED
class ReuseMaskParityTest(unittest.TestCase):
    def _attention(self, window=0, flag=True):
        args = _mini_dfly_args(use_dfly_kernels=flag, context_local_window=window)
        lw = _layer_lw(args, 0, device="cuda")
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        return Hy4DflyAttention(args, lw, 0, Hy4Rope(args))
    def _check(self, B, S, K, window, hist, flag):
        att = self._attention(window=window, flag=flag)
        with torch.inference_mode():
            got = att._reuse_mask(B, S, K, hist, torch.device("cuda"))
            ref = att._reuse_mask_eager(B, S, K, hist, torch.device("cuda"))
        self.assertEqual(tuple(got.shape), (B, 1, S, K))
        if hist is None:
            ref = ref.expand(B, 1, S, K)
        self.assertTrue(torch.equal(got, ref), "K3 mask != eager mask")
    def test_mask_matrix(self):
        for window in (0, 4):
            for B, S in ((1, 1), (2, 6), (3, 4)):
                K = 64
                hist = torch.randint(0, K - S - 1, (B, 5), device="cuda")
                hist[:, 1] = -1
                hist[:, 2] = K - S - 1 - window  # the boundary row
                with self.subTest(window=window, B=B, S=S):
                    self._check(B, S, K, window, hist, True)
        for window in (0, 4):
            with self.subTest(window=window, oracle=True):
                self._check(3, 4, 64, window, None, True)
@_UNPARSED
class RuntimeFusedDflyKernelsTest(unittest.TestCase):
    def test_anchor_write_read_multi_layer_bitwise(self):
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        dev = torch.device("cuda")
        B, S, D = 4, 6, 3072
        n_layers, shard, seq, n_blocks, width = 5, 640, 16, 32, 8
        row_stride = seq * shard
        pools = [torch.zeros(n_blocks * row_stride, dtype=torch.bfloat16, device=dev) for _ in range(n_layers)]
        table = torch.arange(B * width, dtype=torch.int32, device=dev).view(B, width)
        starts_i32 = torch.tensor([0, 14, 33, 60], dtype=torch.int32, device=dev)
        feats = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev)
        with torch.inference_mode():
            ok = dfly_kernels.dfly_write_anchor_shards(feats, starts_i32, table, pools, seq=seq,
                row_stride=row_stride, n_blocks=n_blocks, shard_elems=shard, validate=True)
            self.assertTrue(ok)
            for off in (0, 2, S - 1):
                got = dfly_kernels.dfly_read_anchor_shards(starts_i32 + off, table, pools, dim=D, shard_elems=shard,
                    seq=seq, row_stride=row_stride, n_blocks=n_blocks, from_bases=False, validate=True)
                self.assertTrue(torch.equal(got, feats[:, off, :]))
            bases = torch.tensor([0, 15, 36, 66], dtype=torch.int32, device=dev)
            got_a, s_i64, e_i64 = dfly_kernels.dfly_read_anchor_shards(bases, table, pools, dim=D, shard_elems=shard,
                seq=seq, row_stride=row_stride, n_blocks=n_blocks, from_bases=True, query_width=S, emit_bounds=True,
                validate=True)
            self.assertEqual(s_i64.dtype, torch.int64)
            self.assertEqual(e_i64.dtype, torch.int64)
            self.assertTrue(torch.equal(s_i64, bases.long()))
            self.assertTrue(torch.equal(e_i64, bases.long() + S))
            self.assertTrue(torch.equal(got_a[0], torch.zeros(D, dtype=torch.bfloat16, device=dev)))
            self.assertTrue(torch.equal(got_a[1], feats[1, 0, :]))
            self.assertTrue(torch.equal(got_a[2], feats[2, 2, :]))
            self.assertTrue(torch.equal(got_a[3], feats[3, 5, :]))
            bad_table = table.clone()
            bad_table[1, 0] = -1
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                dfly_kernels.dfly_write_anchor_shards(feats, torch.zeros(B, dtype=torch.int32, device=dev), bad_table,
                    pools, seq=seq, row_stride=row_stride, n_blocks=n_blocks, shard_elems=shard, validate=True)
    def test_propose_preamble_and_inplace_norm_bitwise(self):
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (_build_mrope_plane_ids,)
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        dev = torch.device("cuda")
        torch.manual_seed(2026)
        B, Q, D, SHARD, L, SEQ, N_BLK = 4, 6, 3072, 640, 5, 64, 16
        V = 128
        embed = torch.randn(V, D, dtype=torch.bfloat16, device=dev)
        pools = tuple(torch.randn(N_BLK * SEQ * SHARD, dtype=torch.bfloat16, device=dev) for _ in range(L))
        table = torch.tensor([[2, 5, 9], [1, 4, 8], [0, 3, 7], [6, 10, 11]], dtype=torch.int32, device=dev,)
        bases = torch.tensor([0, 1, 64, 130], dtype=torch.int32, device=dev)
        ids = torch.tensor(
            [[-5, 3, 128, 7, 999, 0], [12, 4, 5, 6, 7, 8], [0, 127, -1, 10, 20, 30], [50, 60, 70, 80, 90, 100],],
            dtype=torch.int32, device=dev)
        enorm = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
        hnorm = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
        eps = 1e-5
        args = _mini_dfly_args()
        rope = Hy4Rope(args)
        inv = rope._inv_for("indexed_attention", dev)
        plane_ids = _build_mrope_plane_ids(rope.section, dev)
        with torch.inference_mode():
            ref_anchor, ref_starts, ref_ends = dfly_kernels.dfly_read_anchor_shards(bases, table, pools, dim=D,
                shard_elems=SHARD, seq=SEQ, row_stride=SEQ * SHARD, n_blocks=N_BLK, from_bases=True, query_width=Q,
                emit_bounds=True, validate=False)
            ref_emb = dfly_kernels.dfly_clamp_embed(ids, embed)
            ref_comb = dfly_kernels.dfly_dual_rmsnorm_cat(ref_emb[:, 0, :], enorm, ref_anchor, hnorm, eps)
            combos = [None, torch.randint(0, 500, (B * Q,), dtype=torch.int32, device=dev),
                torch.randint(0, 500, (3 * B * Q,), dtype=torch.int32, device=dev)]
            for combo in combos:
                ref_cos, ref_sin = dfly_kernels.dfly_cos_sin_from_inputs(combo, bases, B, Q, inv, plane_ids)
                got = dfly_kernels.dfly_propose_preamble(ids_2d=ids, embed=embed, bases=bases, table=table,
                    pools=pools, enorm=enorm, hnorm=hnorm, eps=eps, combo=combo, inv=inv, plane_ids=plane_ids,
                    shard_elems=SHARD, seq=SEQ, row_stride=SEQ * SHARD, n_blocks=N_BLK, validate=True)
                self.assertIsNotNone(got)
                g_emb, g_comb, (g_cos, g_sin), g_starts, g_ends = got
                torch.testing.assert_close(g_emb, ref_emb, rtol=0, atol=0)
                torch.testing.assert_close(g_comb, ref_comb, rtol=0, atol=0)
                torch.testing.assert_close(g_cos, ref_cos, rtol=0, atol=0)
                torch.testing.assert_close(g_sin, ref_sin, rtol=0, atol=0)
                torch.testing.assert_close(g_starts, ref_starts, rtol=0, atol=0)
                torch.testing.assert_close(g_ends, ref_ends, rtol=0, atol=0)
            bad_table = table.clone()
            bad_table[2, 0] = N_BLK + 5
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                dfly_kernels.dfly_propose_preamble(ids_2d=ids, embed=embed, bases=bases, table=bad_table, pools=pools,
                    enorm=enorm, hnorm=hnorm, eps=eps, combo=None, inv=inv, plane_ids=plane_ids, shard_elems=SHARD,
                    seq=SEQ, row_stride=SEQ * SHARD, n_blocks=N_BLK, validate=True)
            h_ref = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            o_in = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            pn = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            pln = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            s_oop, n_oop, q_oop, sc_oop = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                h_ref, o_in, pn, pln, eps, return_fp8_ue8m0=True, return_bf16=False, inplace=False
            )
            h_inp = h_ref.clone()
            s_inp, n_inp, q_inp, sc_inp = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                h_inp, o_in, pn, pln, eps, return_fp8_ue8m0=True, return_bf16=False, inplace=True
            )
            self.assertIsNone(n_oop)
            self.assertIsNone(n_inp)
            self.assertEqual(s_inp.data_ptr(), h_inp.data_ptr())
            torch.testing.assert_close(s_inp, s_oop, rtol=0, atol=0)
            torch.testing.assert_close(q_inp.view(torch.uint8), q_oop.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(sc_inp, sc_oop, rtol=0, atol=0)
    def test_target_to_draft_topk_snapshot_bus_and_ring_cuda_graph(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        dev = torch.device("cuda", torch.cuda.current_device())
        producers = (25, 29, 33, 37, 41)
        topk = 16
        B, S = 2, 6
        hy_seq, anc_seq = 8, 8
        hy_n_blocks, anc_n_blocks = 32, 32
        hy_stride = 10  # verify stride_slots != seq physical stride translation
        bus = dfly_kernels.register_target_topk_producers(
            dev, producers, topk, active=True, max_batch=8, max_q_len=8, max_n_blocks=32
        )
        ring = dfly_kernels.create_dfly_topk_ring(dev, producers, topk, max_slots=anc_n_blocks * anc_seq)
        self.assertIsNotNone(bus)
        self.assertIsNotNone(ring)
        hy_tbl = torch.tensor([[7, 3, 5, 9, 11, 13], [7, 4, 6, 8, 12, 14],], dtype=torch.int32, device=dev,)
        anc_tbl = torch.tensor([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25],], dtype=torch.int32, device=dev,)
        starts = torch.tensor([16, 20], dtype=torch.int64, device=dev)
        ends = starts + S  # [22, 26]
        exp_logical = torch.full((len(producers), B, S, topk), -1, dtype=torch.int32, device=dev)
        exp_logical[:, 0, :, :4] = torch.tensor([0, 9, 15, 16], dtype=torch.int32, device=dev)
        exp_logical[:, 1, :, :4] = torch.tensor([3, 10, 17, 19], dtype=torch.int32, device=dev)
        for p_idx in range(len(producers)):
            for w in range(S):
                exp_logical[p_idx, 0, w, 4] = (p_idx + w) % 16
                exp_logical[p_idx, 1, w, 4] = 8 + ((p_idx + w) % 12)
        def _to_phys(log_row, b_idx):
            pages = log_row // hy_seq
            in_p = log_row % hy_seq
            bids = hy_tbl[b_idx][pages.clamp_min(0)]
            return torch.where(log_row >= 0, bids * hy_stride + in_p, -1).to(torch.int32)
        step = dfly_kernels.begin_target_topk_step(bus, B, S, ends, starts)
        self.assertEqual(step, (B, S, -1))
        for p_idx, lid in enumerate(producers):
            if p_idx == 2:
                dfly_kernels.record_target_topk_layer(bus, lid, ("dense", None), B, S, S, -1)
            elif p_idx == 4:
                dfly_kernels.record_target_topk_layer(bus, lid, ("logical", exp_logical[p_idx], None), B, S, S, -1)
            else:
                phys_mat = torch.stack([_to_phys(exp_logical[p_idx, 0], 0), _to_phys(exp_logical[p_idx, 1], 1)], dim=0)
                tlen = torch.full((B, S), 5, dtype=torch.int32, device=dev)
                phys_mat[:, :, 5:] = 99
                dfly_kernels.record_target_topk_layer(bus, lid, ("phys", phys_mat, tlen), B, S, S, -1, table=hy_tbl,
                    seq=hy_seq, stride_slots=hy_stride, n_blocks=hy_n_blocks)
        dfly_kernels.finish_target_topk_step(bus)
        dfly_kernels.commit_target_topk_to_ring(
            ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
        )
        bases_perm = torch.tensor([starts[1] + 6, starts[0] + 2], dtype=torch.int64, device=dev)
        anc_tbl_perm = anc_tbl[[1, 0]].contiguous()
        snaps = dfly_kernels.lookup_dfly_history_snapshots(ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks)
        self.assertEqual(tuple(snaps.shape), (len(producers), B, topk))
        for p_idx in range(len(producers)):
            if p_idx == 2:
                self.assertEqual(int(snaps[p_idx, 0, 0].item()), -2)
                self.assertEqual(int(snaps[p_idx, 1, 0].item()), -2)
            else:
                torch.testing.assert_close(snaps[p_idx, 0], exp_logical[p_idx, 1, 5], rtol=0, atol=0)
                torch.testing.assert_close(snaps[p_idx, 1], exp_logical[p_idx, 0, 1], rtol=0, atol=0)
        K_mask = 32
        hist_sent = torch.full((2, topk), -1, dtype=torch.int32, device=dev)
        hist_sent[0, 0] = -2
        hist_sent[1, 0] = -3
        with torch.inference_mode():
            got_sent = dfly_kernels.build_dfly_reuse_mask(history_indices=hist_sent, batch_size=2, width=4,
                cache_len=K_mask, window=0, device=dev)
            self.assertIsNotNone(got_sent)
            self.assertTrue(torch.equal(~got_sent[0, 0, :28], torch.ones(28, dtype=torch.bool, device=dev)))
            self.assertTrue(torch.equal(~got_sent[1, 0, :28 - topk], torch.zeros(28 - topk, dtype=torch.bool, device=dev)))
            self.assertTrue(torch.equal(~got_sent[1, 0, 28 - topk : 28], torch.ones(topk, dtype=torch.bool, device=dev)))
        dfly_kernels.commit_target_topk_to_ring(
            ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
        )
        snaps_miss = dfly_kernels.lookup_dfly_history_snapshots(
            ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks
        )
        self.assertTrue((snaps_miss[:, :, 0] == -3).all())
        phys_planes = [
            torch.stack([_to_phys(exp_logical[p_idx, 0], 0), _to_phys(exp_logical[p_idx, 1], 1)], dim=0)
            for p_idx in range(len(producers))
        ]
        cg_out = torch.empty((len(producers), B, topk), dtype=torch.int32, device=dev)
        def _run_cg_cycle():
            dfly_kernels.begin_target_topk_step(bus, B, S, ends, starts)
            for p_idx, lid in enumerate(producers):
                dfly_kernels.record_target_topk_layer(bus, lid, ("phys", phys_planes[p_idx], None), B, S, S, -1,
                    table=hy_tbl, seq=hy_seq, stride_slots=hy_stride, n_blocks=hy_n_blocks)
            dfly_kernels.finish_target_topk_step(bus)
            dfly_kernels.commit_target_topk_to_ring(
                ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
            )
            cg_out.copy_(
                dfly_kernels.lookup_dfly_history_snapshots(ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks)
            )
        _run_cg_cycle()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _run_cg_cycle()
        starts.copy_(torch.tensor([24, 28], dtype=torch.int64, device=dev))
        ends.copy_(starts + S)
        exp_logical[:, 0, 1, 0] = 21
        exp_logical[:, 1, 5, 0] = 27
        for p_idx in range(len(producers)):
            phys_planes[p_idx][0].copy_(_to_phys(exp_logical[p_idx, 0], 0))
            phys_planes[p_idx][1].copy_(_to_phys(exp_logical[p_idx, 1], 1))
        bases_perm.copy_(torch.tensor([28 + 6, 24 + 2], dtype=torch.int64, device=dev))
        cg.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(cg_out[:, 0], exp_logical[:, 1, 5], rtol=0, atol=0)
        torch.testing.assert_close(cg_out[:, 1], exp_logical[:, 0, 1], rtol=0, atol=0)
        self.assertTrue(bus.frozen)
        self.assertTrue(ring.frozen)
        bus_topk_ptr = bus.pending_topk.data_ptr()
        bus_inv_ptr = bus.inv_page_base.data_ptr()
        ring_slot_ptr = ring.slot_to_entry.data_ptr()
        try:
            bus_after = dfly_kernels.register_target_topk_producers(
                dev, producers, topk, active=True, max_batch=64, max_q_len=16, max_n_blocks=70423
            )
            self.assertIs(bus_after, bus)
            self.assertFalse(dfly_kernels._ensure_bus_capacity(bus, 64, 16, 70423))
            self.assertFalse(dfly_kernels._ensure_ring_slots(ring, anc_seq, 70423))
            self.assertEqual(bus.pending_topk.data_ptr(), bus_topk_ptr)
            self.assertEqual(bus.inv_page_base.data_ptr(), bus_inv_ptr)
            self.assertEqual(ring.slot_to_entry.data_ptr(), ring_slot_ptr)
        finally:
            dfly_kernels._TARGET_TOPK_BUSES.pop(int(dev.index or 0), None)
if __name__ == "__main__":
    unittest.main()
