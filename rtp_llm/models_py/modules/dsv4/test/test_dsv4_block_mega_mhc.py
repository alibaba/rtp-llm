"""Contract and SM103 GPU parity tests for Block and Mega adapters."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dsv4_test_utils as _u
import torch
import torch.nn as nn

_u.install_cpu_native_stubs(include_deep_gemm=True)

from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm  # noqa: E402
from rtp_llm.models_py.modules.dsv4.block import Block  # noqa: E402
from rtp_llm.models_py.modules.dsv4.decode.forward import forward_layers  # noqa: E402
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8  # noqa: E402
from rtp_llm.models_py.modules.dsv4.hc import build_hc_unit  # noqa: E402
from rtp_llm.models_py.modules.dsv4.hc import mega_mhc as _mm  # noqa: E402


def _make_block(*, dim=4096, device="cpu", seed=0, layer_id=0) -> Block:
    blk = _u.bare_module(Block)
    blk.layer_id, blk.dim, blk.hc_mult = layer_id, dim, 4
    blk.attn_hc, blk.ffn_hc, _ = _u.make_tilelang_hc_pair(
        dim=dim, device=device, seed=seed, layer_id=layer_id
    )
    blk.attn_norm = _u.make_rmsnorm(dim, device=device, seed=seed + 20)
    blk.ffn_norm = _u.make_rmsnorm(dim, device=device, seed=seed + 20)
    blk._mega_csa_adapter = blk._mega_hca_adapter = None
    blk._cp_sync_after_attn_done = blk._cp_sync_after_attn_enabled = False
    blk.attn, blk.ffn = nn.Module(), nn.Module()
    blk.attn.prefill_fast_protocol = blk.attn.prefill_fused_attn_norm_input_quant = None
    blk.attn._cp_ctx = blk.attn.wq_a = blk.attn.indexer = None
    blk.attn.forward_decode = lambda xp, m, kv_cache=None: xp * 0.75 + 0.05
    blk.attn.forward = lambda xp, p, **_k: xp * 0.75 + 0.05
    blk.ffn.strategy_name = "fused"
    blk.ffn.forward = (
        lambda xp, ids, is_decode_forward=False, expert_load=None: xp * 0.5 - 0.025
    )
    return blk


class _FakeMegaAdapter:
    supports_fused_outputs: bool = True

    def __init__(self, *, supports=True) -> None:
        self._supports, self.calls = supports, []

    supports_decode_shape = lambda self, hidden, meta: self._supports

    def _synth(self, h):
        p = torch.ones(*h.shape[:2], 4, 1, device=h.device)
        c = torch.eye(4, device=h.device).view(1, 1, 4, 4).expand(*h.shape[:2], 4, 4)
        return h[:, :, 0, :] * 0.5, p, c.contiguous()

    def forward_attention_sublayer(self, blk, h, m, *, kv_cache=None):
        self.calls.append("full")
        o, p, c = self._synth(h)
        return blk.attn_hc.post(o, h, p, c)

    def forward_attention_sublayer_outputs(self, blk, h, m, *, kv_cache=None):
        self.calls.append("outputs")
        o, p, c = self._synth(h)
        return o, h, p, c


class _MockFuseAttn(AttentionFP8):
    _set_compressor_pool_context = _clear_compressor_pool_context = lambda self: None

    def __init__(self, dim, sgl_q):
        nn.Module.__init__(self)
        self.layer_id, self.calls, fn = 0, [], lambda *a: None
        self._kv_cache = self._block_tables_by_type = self._cp_ctx = None
        self.wq_a = SimpleNamespace(
            K=dim, scale_ue8m0=True, quantize_input=sgl_q, forward_quantized=fn
        )
        self.wkv = SimpleNamespace(K=dim, scale_ue8m0=True, forward_quantized=fn)

    def _forward_prefill(self, x, positions, shared_input_quant=None, **_k):
        sq = shared_input_quant
        cq = None if sq is None else (sq[0].clone(), sq[1].clone())
        self.calls.append((sq is not None, x.clone(), cq))
        return x * 0.25

    forward = lambda self, x, p, **_k: self._forward_prefill(x, p)


@unittest.skipUnless(_u.gpu_test_enabled(), "GPU parity tests skipped when GPU_COUNT=0")
class TestDSV4BlockMegaMHCSm103Gpu(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] == 10
            and _mm._get_mega_mhc() is not None
        )
        self.device = torch.device("cuda:0")

    def test_single_block_and_multilayer_cuda_graph_parity(self) -> None:
        dev, dim, bf = self.device, 4096, torch.bfloat16
        t = lambda *s: (torch.randn(*s) * 0.25).to(device=dev, dtype=bf)
        blk, blkm = _make_block(dim=dim, device=dev, seed=42), _make_block(
            dim=dim, device=dev, seed=42
        )
        blkm._mega_csa_adapter = _FakeMegaAdapter(supports=True)
        xd, idd, meta = (
            t(4, 1, 4, dim),
            torch.zeros(4, 1, dtype=torch.long, device=dev),
            SimpleNamespace(),
        )
        with patch.object(_mm, "try_fused_post_pre", return_value=None):
            rd = blk.forward_decode(xd.clone(), meta, idd)
        _u.close(blk.forward_decode(xd.clone(), meta, idd), rd, atol=4e-2, rtol=3e-2)
        with patch.object(_mm, "is_supported", return_value=False):
            rm = blkm.forward_decode(xd.clone(), meta, idd)
        _u.close(blkm.forward_decode(xd.clone(), meta, idd), rm, atol=4e-2, rtol=3e-2)

        xp, pos, cu = (
            t(130, 4, dim),
            torch.arange(130, dtype=torch.long, device=dev),
            _u.i64([0, 130], dev),
        )
        blk.attn.forward = blk.attn.__call__ = (
            lambda x_pad, *_a, **_k: x_pad * 0.75 + 0.05
        )
        with patch.object(_mm, "try_fused_post_pre", return_value=None):
            rp = blk.forward(xp.clone(), None, pos, cu)
        _u.close(blk.forward(xp.clone(), None, pos, cu), rp, atol=4e-2, rtol=3e-2)

        lf = [
            _make_block(dim=dim, device=dev, seed=100 + i * 30, layer_id=i)
            for i in range(4)
        ]
        lr = [
            _make_block(dim=dim, device=dev, seed=100 + i * 30, layer_id=i)
            for i in range(4)
        ]
        lf[2]._mega_csa_adapter = lr[2]._mega_csa_adapter = _FakeMegaAdapter(
            supports=True
        )
        ew, fn = t(16, dim), RMSNorm(torch.ones(dim, dtype=bf, device=dev))
        mk = lambda ls: SimpleNamespace(
            embed=lambda ids: ew[ids],
            _embed=lambda ids: ew[ids],
            hc_mult=4,
            layers=ls,
            capture_aux_hidden_layer_ids=[],
            capture_aux_hidden=MagicMock(),
            _mtp_hidden_buffer=None,
            _hc_head_reduce=lambda h: h.mean(dim=-2),
            norm=fn,
            _norm=fn,
            begin_decode=None,
        )
        vf, vr = mk(lf), mk(lr)
        ig, mg = _u.i64([[1], [3], [5], [7]], dev), SimpleNamespace(
            batch_size=4, q_len_per_req=1, is_cuda_graph=True
        )
        off_p = lambda: patch.multiple(
            _mm,
            is_supported=lambda *_a: False,
            try_fused_post_pre=lambda *_a, **_k: None,
        )
        with off_p():
            ro = forward_layers(vr, None, ig, mg)
        _u.close(forward_layers(vf, None, ig, mg), ro, atol=6e-2, rtol=5e-2)

        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            forward_layers(vf, None, ig, mg)
        s.synchronize()
        si, g = ig.clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            g_out = forward_layers(vf, None, si, mg)
        ni = _u.i64([[2], [4], [6], [8]], dev)
        si.copy_(ni)
        g.replay()
        torch.cuda.synchronize(dev)
        with off_p():
            rn = forward_layers(vr, None, ni, mg)
        _u.close(g_out, rn, atol=6e-2, rtol=5e-2)

    @torch.inference_mode()
    def test_block_prefill_fast_and_forward_fuse_qnorm_quant_small_and_large_m(
        self,
    ) -> None:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )

        dev, dim, hc_mult = self.device, 4096, 4
        sgl_q = lambda t: sgl_per_token_group_quant_fp8(
            t,
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        torch.manual_seed(123)
        blk = _u.bare_module(Block)
        blk.layer_id, blk.fp8_kv_cache, blk._cp_sync_after_attn_done, blk.attn = (
            0,
            False,
            True,
            _MockFuseAttn(dim, sgl_q),
        )
        blk.attn_norm, blk.ffn_norm = _u.make_rmsnorm(
            dim, device=dev, seed=7
        ), _u.make_rmsnorm(dim, device=dev, seed=8)
        hc = lambda s, n: _u.make_tilelang_hc_unit(
            dim=dim, device=dev, seed=s, name=n, sinkhorn_iters=10, cls=build_hc_unit
        )
        blk.attn_hc, blk.ffn_hc = hc(1, "attn"), hc(2, "ffn")

        class _FfnStub:
            strategy_name = "test"

            def __call__(self, x_pre, input_ids, **_kw):
                return x_pre * 0.125

        blk.ffn = _FfnStub()
        (
            blk._prefill_fast_hc_impls_cached,
            blk._mega_csa_adapter,
            blk._mega_hca_adapter,
        ) = (blk._resolve_prefill_fast_hc_impls(), None, None)
        for tokens in (16, 1024):
            x = torch.randn((tokens, hc_mult, dim), dtype=torch.bfloat16, device=dev)
            ids, cu = torch.arange(tokens, dtype=torch.long, device=dev), _u.i64(
                [0, tokens]
            )
            xp, pr, cr = blk.attn_hc.pre(x)
            ref_n = blk.attn_norm(xp.clone())
            ref_q, ref_s = sgl_q(ref_n)
            ra = blk.attn_hc.post(ref_n * 0.25, x.clone(), pr, cr)
            fp, fpost, fcomb = blk.ffn_hc.pre(ra)
            ref_o = blk.ffn_hc.post(
                blk.ffn_norm(fp.clone()) * 0.125, ra.clone(), fpost, fcomb
            )
            blk.attn.calls.clear()
            with patch.object(
                AttentionFP8,
                "prefill_fused_attn_norm_input_quant",
                side_effect=AssertionError("legacy fallback"),
            ):
                fo, wo = blk._forward_prefill_fast_fp8(
                    x.clone(), ids, ids, cu
                ), blk.forward(x.clone(), ids, ids, cu)
            self.assertEqual(len(blk.attn.calls), 2)
            for shared, sn, sq in blk.attn.calls:
                self.assertTrue(shared and sq is not None)
                _u.close(sn, ref_n, atol=2e-2, rtol=2e-2)
                _u.assert_fp8_scale_parity(
                    self,
                    ref_q,
                    sq[0],
                    ref_s,
                    sq[1],
                    min_fp8_exact=0.0,
                    min_scale_exact=0.0,
                    max_fp8_ulp=2,
                    max_scale_byte=1,
                )
            _u.close(fo, ref_o, atol=3e-2, rtol=3e-2)
            _u.close(wo, ref_o, atol=3e-2, rtol=3e-2)
        nc, orig = [False], blk.attn_norm.forward
        blk.attn.calls.clear()
        blk.attn_norm.forward = lambda t: (nc.__setitem__(0, True) or orig(t) * 2.0)
        i16 = torch.arange(16, dtype=torch.long, device=dev)
        blk.forward(
            torch.randn((16, hc_mult, dim), dtype=torch.bfloat16, device=dev),
            i16,
            i16,
            _u.i64([0, 16]),
        )
        self.assertTrue(
            nc[0] and (len(blk.attn.calls), blk.attn.calls[0][0]) == (1, False)
        )


class TestBlockCpSyncAfterAttnScope(unittest.TestCase):
    def test_cp_sync_after_attn_cached_in_init_and_scoped_to_tp_group(self) -> None:
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.modules.dsv4.block import Block as Dsv4Block

        tp_obj = object()
        for cls, default_en in ((Dsv4Block, True),):
            self.assertEqual(cls._cp_sync_after_attn_enabled, default_en)
            blk = _u.bare_module(cls)
            blk.layer_id, blk.attn, blk.ffn = (
                0,
                SimpleNamespace(_cp_ctx=object()),
                SimpleNamespace(strategy_name="mega_moe"),
            )
            blk._cp_sync_after_attn_done, blk._cp_sync_after_attn_enabled = False, True
            for tp_ws, expect in ((1, False), (4, True)):
                mg, ms, mb = (
                    MagicMock(side_effect=lambda g: tp_obj),
                    MagicMock(),
                    MagicMock(),
                )
                p1 = _u.patch_attrs(
                    collective_torch, [("_initialized", True), ("_get_group", mg)]
                )
                p2 = _u.patch_attrs(
                    torch.distributed,
                    [
                        ("is_available", lambda: True),
                        ("is_initialized", lambda: True),
                        (
                            "get_world_size",
                            lambda group=None, _w=tp_ws: (
                                _w if group is tp_obj else 8 // _w
                            ),
                        ),
                        ("barrier", mb),
                    ],
                )
                p3 = _u.patch_attrs(
                    torch.cuda, [("current_device", lambda: 0), ("synchronize", ms)]
                )
                with p1, p2, p3:
                    blk._sync_after_first_cp_prefill_attention()
                    mg.assert_called_once_with(collective_torch.Group.TP)
                    if expect:
                        ms.assert_called_once_with()
                        mb.assert_called_once_with(group=tp_obj, device_ids=[0])
                    else:
                        ms.assert_not_called()
                        mb.assert_not_called()
                    self.assertEqual(blk._cp_sync_after_attn_done, expect)

        # Attn-DP + CP (dp_size=2, tp_size=cp_size=4) maps Group.TP to per-DP CP slices,
        # not WORLD, and cp_size == 1 skips the barrier cleanly.
        from rtp_llm.models_py.distributed.rank_layout import RankLayout

        layout = RankLayout(world_size=8, pp_size=1, dp_size=2, tp_size=4)
        self.assertEqual(
            layout.groups(collective_torch.Group.TP), [[0, 1, 2, 3], [4, 5, 6, 7]]
        )
        blk_cp1 = _u.bare_module(Dsv4Block)
        blk_cp1.layer_id, blk_cp1.attn, blk_cp1.ffn = (
            0,
            SimpleNamespace(_cp_ctx=SimpleNamespace(cp_size=1)),
            SimpleNamespace(strategy_name="mega_moe"),
        )
        blk_cp1._cp_sync_after_attn_done, blk_cp1._cp_sync_after_attn_enabled = (
            False,
            True,
        )
        mb_cp1 = MagicMock()
        with _u.patch_attrs(torch.distributed, [("barrier", mb_cp1)]):
            blk_cp1._sync_after_first_cp_prefill_attention()
        mb_cp1.assert_not_called()
        self.assertFalse(blk_cp1._cp_sync_after_attn_done)


if __name__ == "__main__":
    unittest.main()
