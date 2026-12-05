"""Empirical CUDA Graph node audit for DSv4 FP8 decode paths."""

from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import inspect_cuda_graph_nodes

from rtp_llm.models_py.modules.dsv4.fp8 import _dspark_meta_triton
from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
    allocate_decode_metadata_fp8,
    build_decode_metadata_fp8,
    update_decode_metadata_in_place_fp8,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import MegaCSAAdapter
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import (
    HC,
    HCA_COMPRESS_RATIO,
    HEAD_DIM,
    PRO_GEOMETRY,
)
from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import t32
from rtp_llm.models_py.modules.dsv4.fp8.test.mega_attention_test_utils import (
    fill_random_hca_state,
    fill_random_mega_context,
    make_mega_layer,
    make_mega_layer_weights,
    make_mega_pools,
)


def _audit_graph(fn) -> dict[str, int]:
    torch.cuda.synchronize()
    stream, cur = torch.cuda.Stream(), torch.cuda.current_stream()
    stream.wait_stream(cur)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    cur.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    torch.cuda.synchronize()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    info = inspect_cuda_graph_nodes(graph)
    graph.reset()
    del out, graph
    return info


def _pool_specs(pools, extra_cols: int = 0) -> dict:
    return {
        at: (
            pools.entries_per_block[at],
            pools.tokens_per_block[at],
            max(8, int(bt.shape[1]) + extra_cols) if extra_cols else int(bt.shape[1]),
        )
        for at, bt in pools.block_tables.items()
    }


def _alloc_meta(
    pools,
    dev: torch.device,
    *,
    bsz: int,
    q_len: int,
    ratios: list[int],
    specs=None,
    bind: bool = False,
):
    meta = allocate_decode_metadata_fp8(
        max_batch_size=bsz,
        q_len=q_len,
        window_size=128,
        head_dim=HEAD_DIM,
        max_seq_len=pools.max_seq_len,
        compress_ratios=ratios,
        index_topk=PRO_GEOMETRY.index_topk,
        device=dev,
        paged_pool_specs=specs or _pool_specs(pools),
    )
    if bind:
        for at, bt in pools.block_tables.items():
            if at in meta.pool_block_tables:
                meta.pool_block_tables[at] = bt[:bsz]
    return meta


def _update_meta(meta, sp: torch.Tensor, pools, block_tables=None) -> None:
    kw = pools.meta_kw()
    if block_tables is not None:
        kw["paged_block_tables"] = block_tables
    update_decode_metadata_in_place_fp8(meta, sp, **kw, forbid_realloc=True)


class DecodeGraphMemsetAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cap = torch.cuda.get_device_capability()
        if cap not in ((10, 0), (10, 3)):
            raise unittest.SkipTest(f"Requires sm_100a/sm_103a, got {cap}")
        cls.device = torch.device("cuda", torch.cuda.current_device())

    def test_audit_mega_csa_hca_and_standard_decode_graphs(self) -> None:
        dev = self.device
        csa_b, csa_rt, csa_ad = make_mega_layer("csa", dev, PRO_GEOMETRY)
        hca_b, hca_rt, hca_ad = make_mega_layer("hca", dev, PRO_GEOMETRY)
        for mode, blk, rt, ad, ratios, sp_v, sbase, f_st in (
            ("csa", csa_b, csa_rt, csa_ad, [4], 32, 111, False),
            ("hca", hca_b, hca_rt, hca_ad, [HCA_COMPRESS_RATIO], 260, 511, True),
        ):
            for bs in (1, 8, 32, 64, 96):
                pools = make_mega_pools(mode, dev, bs)
                fill_random_mega_context(mode, pools, dev, seed=sbase + bs)
                if f_st:
                    fill_random_hca_state(pools, dev, seed=sbase + 100 + bs)
                meta = build_decode_metadata_fp8(
                    torch.full((bs,), sp_v, dtype=torch.int32, device=dev),
                    1,
                    128,
                    HEAD_DIM,
                    pools.max_seq_len,
                    ratios,
                    PRO_GEOMETRY.index_topk,
                    dev,
                    **pools.meta_kw(),
                )
                hid = torch.randn(
                    bs, 1, HC, PRO_GEOMETRY.dim, dtype=torch.bfloat16, device=dev
                )
                res = _audit_graph(
                    lambda rt=rt, ad=ad, blk=blk, h=hid, m=meta, kv=pools.kv_cache: (
                        rt.begin_decode(m),
                        ad.forward_attention_sublayer(blk, h, m, kv_cache=kv),
                    )[1]
                )
                self.assertEqual((res["memset"], res["memcpy"]), (0, 0))

        csa_ads_4 = [
            MegaCSAAdapter(
                csa_b, make_mega_layer_weights("csa", dev, PRO_GEOMETRY), csa_rt
            )
            for _ in range(4)
        ]
        for bs in (1, 32, 96):
            pools = make_mega_pools("csa", dev, bs)
            fill_random_mega_context("csa", pools, dev, seed=411 + bs)
            ma = _alloc_meta(pools, dev, bsz=bs, q_len=1, ratios=[4], bind=True)
            sp = torch.full((bs,), 32, dtype=torch.int32, device=dev)
            hid = torch.randn(
                bs, 1, HC, PRO_GEOMETRY.dim, dtype=torch.bfloat16, device=dev
            )

            def _run_4(ma=ma, sp=sp, p=pools, h=hid):
                _update_meta(ma, sp, p)
                csa_rt.begin_decode(ma)
                x = h
                for ad in csa_ads_4:
                    x = ad.forward_attention_sublayer(csa_b, x, ma, kv_cache=p.kv_cache)
                return x

            res = _audit_graph(_run_4)
            self.assertEqual((res["memset"], res["memcpy"]), (0, 0))

        for bs, q_len in ((1, 1), (8, 1), (32, 1), (64, 1), (96, 1), (8, 4), (32, 4)):
            pools = make_mega_pools("csa", dev, bs)
            fill_random_mega_context("csa", pools, dev, seed=711 + bs)
            ma = _alloc_meta(pools, dev, bsz=bs, q_len=q_len, ratios=[4], bind=True)
            sp = torch.full((bs,), 32, dtype=torch.int32, device=dev)
            x_in = torch.randn(
                bs, q_len, PRO_GEOMETRY.dim, dtype=torch.bfloat16, device=dev
            )
            res = _audit_graph(
                lambda ma=ma, sp=sp, p=pools, x=x_in: (
                    _update_meta(ma, sp, p),
                    csa_b.attn.forward_decode(x, ma, kv_cache=p.kv_cache),
                )[1]
            )
            self.assertEqual(res["memset"], 0)

        bt_ds = torch.arange(1, 513, dtype=torch.int32, device=dev).view(32, 16)
        pos_ds = (
            torch.arange(128, 132, dtype=torch.int64, device=dev)
            .view(1, 4)
            .expand(32, 4)
            .contiguous()
        )
        res_ds = _audit_graph(
            lambda: _dspark_meta_triton.try_compute_dspark_decode_meta(
                bt_ds,
                pos_ds,
                torch.full((32,), 128, dtype=torch.int32, device=dev),
                torch.ones((32,), dtype=torch.bool, device=dev),
                gamma=4,
                window=128,
                entries_per_block=64,
                tokens_per_block=128,
            )
        )
        self.assertEqual(res_ds["memset"], 0)

    def test_in_graph_non_aliased_block_table_capture_zero_memset_and_multistep_equivalence(
        self,
    ) -> None:
        dev = self.device
        pf = make_mega_pools("hca", dev, 32)
        fill_random_mega_context("hca", pf, dev, seed=811)
        fill_random_hca_state(pf, dev, seed=812)
        mw = _alloc_meta(
            pf,
            dev,
            bsz=32,
            q_len=1,
            ratios=[HCA_COMPRESS_RATIO],
            specs=_pool_specs(pf, extra_cols=4),
        )
        narrow = {
            at: bt[:12, : max(1, int(bt.shape[1]) - 1)].clone()
            for at, bt in pf.block_tables.items()
        }
        for dst_bt in mw.pool_block_tables.values():
            dst_bt.fill_(777)
        sp12 = torch.full((12,), 258, dtype=torch.int32, device=dev)
        _update_meta(mw, sp12, pf, narrow)
        for at, dst_bt in mw.pool_block_tables.items():
            nc = min(narrow[at].shape[1], dst_bt.shape[1])
            self.assertEqual(torch.count_nonzero(dst_bt[12:]).item(), 0)
            if nc < dst_bt.shape[1]:
                self.assertEqual(torch.count_nonzero(dst_bt[:12, nc:]).item(), 0)
        self.assertEqual(
            _audit_graph(lambda: _update_meta(mw, sp12, pf, narrow))["memset"], 0
        )

        m16 = _alloc_meta(pf, dev, bsz=16, q_len=1, ratios=[HCA_COMPRESS_RATIO])
        _update_meta(
            m16,
            torch.full((16,), 300, dtype=torch.int32, device=dev),
            pf,
            {at: bt[:16].contiguous() for at, bt in pf.block_tables.items()},
        )
        _update_meta(
            m16,
            t32([129], dev),
            pf,
            {at: bt[:1].contiguous() for at, bt in pf.block_tables.items()},
        )
        self.assertEqual(
            torch.count_nonzero(m16.hca_front_position_ids_16[1:]).item(), 0
        )
        self.assertTrue(torch.all(m16.hca_front_state_rows_16[1:] == -1).item())

        hb, hrt, had = make_mega_layer("hca", dev, PRO_GEOMETRY)
        cb, crt, cad = make_mega_layer("csa", dev, PRO_GEOMETRY)
        for name, mode, mod, ad, rt, ratios in (
            ("mega_csa", "csa", cb, cad, crt, [4]),
            ("mega_hca", "hca", hb, had, hrt, [HCA_COMPRESS_RATIO]),
        ):
            p_max = make_mega_pools(mode, dev, 32)
            fill_random_mega_context(mode, p_max, dev, seed=901)
            if mode == "hca":
                fill_random_hca_state(p_max, dev, seed=1901)
            specs, graphs, stream, cur = (
                _pool_specs(p_max),
                {},
                torch.cuda.Stream(),
                torch.cuda.current_stream(),
            )
            for bsz in (1, 4, 8, 32):
                mb = _alloc_meta(
                    p_max, dev, bsz=bsz, q_len=1, ratios=ratios, specs=specs
                )
                sp_b = torch.full((bsz,), 256, dtype=torch.int32, device=dev)
                hid_b = torch.randn(
                    bsz, 1, HC, PRO_GEOMETRY.dim, dtype=torch.bfloat16, device=dev
                )
                bt_b = {
                    at: bt[:bsz].contiguous() for at, bt in p_max.block_tables.items()
                }
                step = lambda mb=mb, sp=sp_b, hb=hid_b, btb=bt_b: (
                    _update_meta(mb, sp, p_max, btb),
                    rt.begin_decode(mb),
                    ad.forward_attention_sublayer(mod, hb, mb, kv_cache=p_max.kv_cache),
                )[2]
                stream.wait_stream(cur)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        step()
                cur.wait_stream(stream)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    out_b = step()
                cur.wait_stream(stream)
                graphs[bsz] = (g, mb, out_b, sp_b, hid_b, bt_b)
            torch.cuda.synchronize()
            for si, bsz in enumerate((32, 1, 8, 4, 32, 1, 8)):
                g, _mb, out_b, sp_b, hid_b, bt_b = graphs[bsz]
                nsp = torch.randint(130, 320, (bsz,), dtype=torch.int32, device=dev)
                nhid = torch.randn_like(hid_b)
                sp_b.copy_(nsp)
                hid_b.copy_(nhid)
                g.replay()
                torch.cuda.synchronize()
                got = out_b.clone()
                mref = _alloc_meta(
                    p_max, dev, bsz=bsz, q_len=1, ratios=ratios, specs=specs
                )
                _update_meta(mref, nsp, p_max, bt_b)
                rt.begin_decode(mref)
                ref = ad.forward_attention_sublayer(
                    mod, nhid, mref, kv_cache=p_max.kv_cache
                )
                torch.testing.assert_close(
                    got, ref, rtol=1e-2, atol=1e-2, msg=f"{name} step={si} bs={bsz}"
                )
            for g, *_ in graphs.values():
                g.reset()


if __name__ == "__main__":
    unittest.main()
