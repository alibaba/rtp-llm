"""Unit tests for prefill sync elimination, kernel parity, and norm+quant wiring."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import flashinfer
import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.dsv4 import cp as cp_m
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as cvt
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    _build_pool_spec,
    _v4_fp8_linear,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8
from rtp_llm.models_py.modules.dsv4.fp8.indexer import IndexerFP8
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    CSA_KV,
    CSA_STATE,
    HCA_KV,
    HCA_STATE,
    INDEXER_KV,
    INDEXER_STATE,
    SWA_KV,
)
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis

t32, t64, eq = fu.t32, fu.t64, fu.eq


@contextlib.contextmanager
def _forbid_cuda_d2h_sync():
    T, o_to, o_nz = torch.Tensor, torch.Tensor.to, torch.nonzero

    def _g(nm: str, fn):
        def _w(s: torch.Tensor, *a, **kw):
            assert not s.is_cuda, f"Unexpected CUDA .{nm}() on {s.shape}"
            return fn(s, *a, **kw)

        return _w

    def _to(self: torch.Tensor, *a, **kw):
        tgt = kw["device"] if "device" in kw else None
        if tgt is None and a:
            t0 = type(a[0])
            tgt = (
                a[0].device
                if t0 is T
                else (a[0] if t0 in (torch.device, str) else None)
            )
        assert not (
            self.is_cuda and tgt is not None and torch.device(tgt).type == "cpu"
        )
        return o_to(self, *a, **kw)

    def _nz(inp, *a, **kw):
        assert not (type(inp) is T and inp.is_cuda), "Unexpected CUDA torch.nonzero()"
        return o_nz(inp, *a, **kw)

    with (
        patch.object(
            torch.cuda, "synchronize", side_effect=AssertionError("CUDA sync")
        ),
        patch.object(T, "item", _g("item", T.item)),
        patch.object(T, "tolist", _g("tolist", T.tolist)),
        patch.object(T, "cpu", _g("cpu", T.cpu)),
        patch.object(T, "nonzero", _g("nonzero", T.nonzero)),
        patch.object(T, "to", _to),
        patch.object(torch, "nonzero", _nz),
    ):
        yield


def _dequant_584b_kv(flat: torch.Tensor, slots: torch.Tensor, bs: int) -> torch.Tensor:
    out = []
    for s in slots.tolist():
        b, p = s // bs, s % bs
        row, so = flat[b, p * 576 : (p + 1) * 576], bs * 576 + p * 8
        sc = torch.exp2((flat[b, so : so + 7].to(torch.int32) - 127).float())
        fp = (
            row[:448].view(torch.float8_e4m3fn).float().view(7, 64) * sc[:, None]
        ).reshape(448)
        out.append(torch.cat([fp, row[448:576].view(torch.bfloat16).float()], 0))
    return torch.stack(out, dim=0)


def _dummy_kv_pools(nb: int, bs: int, hd: int, ihd: int, dev: torch.device):
    specs = (
        (SWA_KV, bs * 584, torch.uint8),
        (CSA_KV, max(1, bs // 4) * 584, torch.uint8),
        (HCA_KV, max(1, bs // 128) * 584, torch.uint8),
        (INDEXER_KV, max(1, bs // 4) * 132, torch.uint8),
        (CSA_STATE, bs * 4 * hd, torch.float32),
        (HCA_STATE, bs * 2 * hd, torch.float32),
        (INDEXER_STATE, bs * 4 * ihd, torch.float32),
    )
    lays = {
        t: SimpleNamespace(
            kv_cache_base=torch.zeros((nb, c), dtype=dt, device=dev),
            seq_size_per_block=bs,
        )
        for t, c, dt in specs
    }
    mgr = SimpleNamespace(
        group_tags=list(lays),
        get_layer_cache=lambda _lid, tag: lays[tag],
        get_seq_size_per_block=lambda _t: bs,
        get_kernel_seq_size_per_block=lambda _t: bs,
    )
    bt = (
        torch.arange(1, nb, dtype=torch.int32, device=dev)
        .view(1, -1)
        .expand(4, -1)
        .contiguous()
    )
    return mgr, {t: bt for t, _, _ in specs}


def _lin(of: int, inf: int, dev: torch.device):
    wf = (torch.randn(of, inf, dtype=torch.bfloat16, device=dev) * 0.03).to(
        torch.float8_e4m3fn
    )
    return _v4_fp8_linear(
        *requant_weight_ue8m0(wf, torch.ones(of // 128, inf // 128, device=dev))
    )


def _mk_cmp(hd: int, ratio: int):
    c = CompressorFP8.__new__(CompressorFP8)
    torch.nn.Module.__init__(c)
    c.head_dim, c.compress_ratio, c.rope_head_dim, c._cp_ctx = hd, ratio, 64, None
    c._state_eb, c._state_tokens_per_block, c._kv_eb = 256, 256, 256 // ratio
    c._kv_tokens_per_block = c._kv_owner_tokens_per_block = 256
    c._state_pool_view = c._state_block_table = c._kv_pool_view = c._kv_block_table = (
        None
    )
    return c


def _mk_idx(topk: int = 256, wqb=None, freqs=None):
    idx = IndexerFP8.__new__(IndexerFP8)
    torch.nn.Module.__init__(idx)
    idx.n_heads, idx.head_dim, idx.rope_head_dim, idx.index_n_heads = 32, 128, 64, 32
    idx.index_topk, idx.compress_ratio, idx.eps, idx._cp_ctx = topk, 4, 1e-6, None
    idx._kv_cache_t, idx.compressor, idx.wq_b, idx.freqs_cis = (
        64,
        _mk_cmp(128, 4),
        wqb,
        freqs,
    )
    return idx


def _mk_attn(ratio: int, dev: torch.device, kvc, bts):
    lay = fu.make_bare_attn(
        0, ratio, window_size=128, dim=512, _kv_cache=kvc, _block_tables_by_type=bts
    )
    lay.q_lora_rank, lay.n_heads, lay.rope_head_dim = 1536, 16, 64
    lay._pool_spec = _build_pool_spec(512, 128)
    lay.freqs_cis = precompute_freqs_cis(64, 4096, 0, 10000.0, 1.0, 32, 1).to(dev)
    lay.compressor = _mk_cmp(512, ratio) if ratio in (4, 128) else None
    lay.indexer = _mk_idx(wqb=object()) if ratio == 4 else None
    return lay


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PrefillSyncAndParityTest(unittest.TestCase):
    @torch.inference_mode()
    def test_prefill_meta_and_cp_zero_cuda_sync(self) -> None:
        dev = torch.device("cuda")
        lc, cc, pc = (
            t32([6, 10, 8], "cpu"),
            t32([4, 6, 4], "cpu"),
            t32([0, 4, 12], "cpu"),
        )
        pm = torch.ones(28, dtype=torch.int32, device=dev)
        ap = torch.arange(28, dtype=torch.int32, device=dev)
        pm[6:8] = pm[18:20] = 0
        cpi = SimpleNamespace(
            prefill_qkv_padding_mask=pm,
            prefill_qkv_restore_indice=ap,
            prefill_shuffle_indices=ap,
            prefill_actual_input_lengths=lc,
            prefill_actual_input_lengths_cpu=lc,
            prefill_cp_chunk_lengths=None,
        )
        with _forbid_cuda_d2h_sync():
            cp_ctx = cp_m.build_cp_context_for_forward(
                cpi,
                2,
                0,
                14,
                dev,
                prefix_lengths=pc.to(dev),
                prefix_lengths_host=pc,
                chunk_lengths_device=cc.to(dev),
                chunk_lengths_host=cc,
                kv_cache_sharded=True,
            )
            ag_fn = lambda t, group=None: t.repeat(2, *([1] * (t.dim() - 1)))
            with cp_m.override_direct_collective(False), patch(
                "rtp_llm.models_py.modules.dsv4.cp.all_gather", side_effect=ag_fn
            ):
                gath = cp_m.cp_gather_last_by_request(
                    torch.randn(14, 16, dtype=torch.bfloat16, device=dev), cp_ctx
                )
        self.assertEqual(
            (cp_ctx.input_lengths_global_host, tuple(gath.shape)), ((6, 10, 8), (3, 16))
        )

        kvc, bts = _dummy_kv_pools(32, 256, 512, 128, dev)
        inv = [150, 260, 140]
        x = torch.empty((sum(inv), 512), dtype=torch.bfloat16, device=dev)
        for pfv in ([0, 0, 0], [64, 130, 32]):
            pos, req, cu = fu.flat_positions(pfv, inv, dev)
            pft = t32(pfv, dev)
            bkw = dict(
                sp_per_req=pft.long(),
                cu_seqlens=cu,
                batch_size=3,
                input_lengths=t32(inv, dev),
                prefix_lengths=pft,
                position_ids=pos,
                req_id_per_token=req,
                max_seqlen_q=max(inv),
            )
            hkw = dict(
                host_input_lengths=tuple(inv),
                host_input_lengths_global=tuple(inv),
                host_prefix_lengths=tuple(pfv),
            )
            for ratio in (0, 4, 128):
                attn = _mk_attn(ratio, dev, kvc, bts)
                rm = attn._build_shared_prefill_meta(
                    x, pfv[0], any_cont=any(pfv), **bkw
                )
                with _forbid_cuda_d2h_sync():
                    fm = attn._build_shared_prefill_meta(x, pfv[0], **hkw, **bkw)
                with self.assertRaisesRegex(
                    ValueError, "host_input_lengths must sum to"
                ):
                    attn._build_shared_prefill_meta(
                        x,
                        pfv[0],
                        host_input_lengths=tuple(v + 2 for v in inv),
                        host_prefix_lengths=tuple(pfv),
                        **bkw,
                    )
                self.assertEqual(
                    (fm.any_cont, fm.swa_meta.M, fm.swa_meta.total_ws_rows),
                    (rm.any_cont, rm.swa_meta.M, rm.swa_meta.total_ws_rows),
                )
                if ratio in (4, 128):
                    sf, sr = (
                        (fm.csa_meta, rm.csa_meta)
                        if ratio == 4
                        else (fm.hca_meta, rm.hca_meta)
                    )
                    eq(
                        sf.workspace_meta.new_k_slot_in_flat,
                        sr.workspace_meta.new_k_slot_in_flat,
                    )
                    self.assertIsNone(sf.compressor_meta.active_state_indices)
                    eq(
                        sf.compressor_meta.active_boundary_indices,
                        sr.compressor_meta.active_boundary_indices,
                    )

    @torch.inference_mode()
    def test_hca_ratio128_split_kernel_parity(self) -> None:
        torch.manual_seed(0)
        dev, hd, rd, ratio, pg = torch.device("cuda"), 512, 64, 128, 256
        rw = torch.rand(hd, dtype=torch.bfloat16, device=dev) + 0.5
        ape = torch.randn(ratio, hd, dtype=torch.float32, device=dev) * 0.1
        cs, _ = cvt.build_cos_sin_cache(
            precompute_freqs_cis(rd, 8192, 0, 10000.0, 1.0, 32, 1).to(dev)
        )

        def _chk(sc, sbt, tr, pos, ssl, sps, may_c, nkv=3, spr=None, cur=None):
            m = int(pos.numel())
            kvr, scr = (
                torch.randn(m, hd, device=dev) * 0.1,
                torch.randn(m, hd, device=dev) * 0.1,
            )
            isb = ((pos + 1) % ratio) == 0
            act = torch.nonzero(isb).squeeze(-1).int().contiguous()
            kvb = max(int(act.numel()), 1)
            ksl = torch.where(isb, kvb + torch.cumsum(isb.long(), 0) - 1, -1)
            (kc1, f1), (kc2, f2) = fu.alloc_hca_kv_cache(
                nkv, kvb, dev
            ), fu.alloc_hca_kv_cache(nkv, kvb, dev)
            base = dict(
                disable_raw_path=False,
                head_dim=hd,
                rope_head_dim=rd,
                compress_ratio=ratio,
                overlap=False,
                seq_start_per_req=spr,
                cu_seq_per_req=cur,
                state_tokens_per_block=pg,
                may_use_cache=may_c,
            )
            for kc, ai in ((kc1, act), (kc2, None)):
                cvt.run_fused_compress_kv_write(
                    sc if may_c else None,
                    tr,
                    pos,
                    ssl,
                    sbt if may_c else None,
                    rw,
                    1e-6,
                    cs,
                    kc,
                    ksl,
                    kvr,
                    scr,
                    ape,
                    sps,
                    **base,
                    active_token_indices=ai,
                )
            a, b = _dequant_584b_kv(f1, ksl[act], kvb), _dequant_584b_kv(
                f2, ksl[act], kvb
            )
            torch.testing.assert_close(a[:, 448:], b[:, 448:], atol=2e-2, rtol=2e-2)
            self.assertGreater(
                float(
                    torch.nn.functional.cosine_similarity(
                        a[:, :448], b[:, :448], dim=-1
                    ).min()
                ),
                0.999,
            )

        lens, pfs = [300, 512, 410], [64, 0, 192]
        sbt = torch.arange(1, 25, dtype=torch.int32, device=dev).view(3, 8)
        pos, tr, cu = fu.flat_positions(pfs, lens, dev)
        _chk(
            torch.randn(32, pg, 2 * hd, device=dev) * 0.1,
            sbt,
            tr,
            pos,
            sbt[tr.long(), pos // pg].long() * pg + (pos % pg),
            pfs[0],
            True,
            4,
            t64(pfs, dev),
            cu.long(),
        )
        pos2 = torch.arange(64, 64 + 1024, dtype=torch.int64, device=dev)
        _chk(
            torch.randn(8, pg, 2 * hd, device=dev) * 0.1,
            torch.arange(8, dtype=torch.int32, device=dev)[None],
            torch.zeros(1024, dtype=torch.int32, device=dev),
            pos2,
            (pos2 // pg) * pg + (pos2 % pg),
            64,
            True,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and has_deep_gemm() and is_deep_gemm_e8m0_used(),
        "SM100/SM103 DeepGEMM UE8M0 required",
    )
    @torch.inference_mode()
    def test_qnorm_fused_ue8m0_quant_attention_wiring(self) -> None:
        torch.manual_seed(1)
        dev = torch.device("cuda")
        attn = fu.make_bare_attn(0, 0, window_size=128, dim=4096)
        attn.q_lora_rank, attn.n_heads, attn.rope_head_dim = 1536, 16, 64
        attn.wq_a, attn.wkv, attn.wq_b = (
            _lin(1536, 4096, dev),
            _lin(512, 4096, dev),
            _lin(8192, 1536, dev),
        )
        attn.q_norm = torch.rand(1536, dtype=torch.bfloat16, device=dev) + 0.5
        attn.kv_norm = torch.rand(512, dtype=torch.bfloat16, device=dev) + 0.5
        nw = torch.rand(4096, dtype=torch.bfloat16, device=dev) + 0.5
        freqs = precompute_freqs_cis(64, 2048, 0, 10000.0, 1.0, 32, 1).to(dev)
        ws = PrefillWorkspace(
            dev, q_rows=512, q_dim=8192, reserve_cp=False, align_bytes=1 << 20
        )
        mk = lambda m: fu.make_prefill_meta(
            m,
            m,
            dev,
            rd=64,
            freqs_cis=freqs[:m],
            topk_idxs=torch.empty(0, device=dev),
            row_seqlens_full=t64([m], dev),
            use_varlen=True,
            workspace=ws,
        )
        cos = lambda a, b, d: float(
            torch.nn.functional.cosine_similarity(
                a.float().reshape(-1, d), b.float().reshape(-1, d), dim=-1
            ).min()
        )
        for m in (2, 129):
            x = (
                torch.randn(m, 4096, dtype=torch.bfloat16, device=dev) * 0.4
            ).contiguous()
            xr = flashinfer.norm.rmsnorm(x.clone(), nw, eps=1e-6)
            rq = sgl_per_token_group_quant_fp8(
                xr,
                group_size=128,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            _, qp = attn.prefill_fused_attn_norm_input_quant(x, nw, 1e-6)
            torch.testing.assert_close(
                attn.wq_a.forward_quantized(*qp),
                attn.wq_a.forward_quantized(*rq),
                atol=5e-2,
                rtol=5e-2,
            )
            com, attn.indexer = mk(m), None
            q_f = attn._materialize_prefill_q(
                attn._prefill_compute_qkv(x, com), com
            ).q.clone()
            with patch.object(attn, "_can_use_qr_fused_quant", return_value=False):
                q_r = attn._materialize_prefill_q(
                    attn._prefill_compute_qkv(x, com), com
                ).q.clone()
            self.assertGreater(cos(q_f, q_r, 512), 0.999)
        attn.indexer = _mk_idx(64, _lin(4096, 1536, dev), freqs)
        x7, c7 = (
            torch.randn(7, 4096, dtype=torch.bfloat16, device=dev) * 0.4
        ).contiguous(), mk(7)
        qc = attn._prefill_compute_qkv(x7, c7)
        iq_n = attn.indexer._compute_indexer_q(qc.qr, freqs[:7], qr_quant=qc.qr_quant)
        with patch.object(attn, "_can_use_qr_fused_quant", return_value=False):
            iq_r = attn.indexer._compute_indexer_q(
                attn._prefill_compute_qkv(x7, c7).qr, freqs[:7]
            )
        self.assertGreater(cos(iq_n, iq_r, 128), 0.999)


if __name__ == "__main__":
    unittest.main()
