import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dsv4_test_utils as _u
import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.cp import _CP_ROLE_MAIN, CPContext
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as _cc
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_ops_triton
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as _cmp
from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8, PrefillQKV
from rtp_llm.models_py.modules.dsv4.fp8.indexer import IndexerFP8
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W

_KD, _KE = _cc.KV_HEAD_DIM, _cc.KV_ENTRY_BYTES
_IHD, _IEB = _cc.INDEXER_HEAD_DIM, _cc.INDEXER_ENTRY_BYTES
_Z = lambda sh, dev, dt=torch.uint8: torch.zeros(sh, dtype=dt, device=dev)


class _PagedCache:
    def __init__(self, dev, rows, cols, flip):
        self.layers, self.block_tables, self.specs = {}, {}, {}
        for tag, dt, w, ent, tpb, raw in rows:
            nc = cols or (int(raw.shape[0]) - 1) // 2
            bt = torch.arange(1, 2 * nc + 1, dtype=torch.int32, device=dev).reshape(
                2, nc
            )
            self.layers[tag] = LayerKVCache(raw, tpb, 0, tag)
            self.block_tables[tag] = bt.flip(1).contiguous() if flip else bt
            self.specs[tag] = (dt, w)
        self.group_tags = list(self.layers)

    def get_layer_cache(self, layer_id, tag):
        assert layer_id == 0
        return self.layers[tag]

    get_seq_size_per_block = lambda self, t: self.layers[t].seq_size_per_block
    get_kernel_seq_size_per_block = get_seq_size_per_block


def _cache(dev, ratio, *, win=4, bt=0, cols=0, full=False):
    u8, f32, bf = torch.uint8, torch.float32, torch.bfloat16
    ctag = _kv.CSA_KV if ratio == 4 else _kv.HCA_KV
    if full:
        idx = _Z((17, 16 * _IEB), dev)
        idx[:, : 16 * _IHD] = torch.arange(17, device=dev).to(u8)[:, None]
        idx[:, 16 * _IHD :].view(f32).fill_(1)
        rows = [
            (_kv.SWA_KV, u8, _KE, 4, 2048, _Z((3, 4 * _KE), dev)),
            (_kv.CSA_KV, u8, _KE, 16, 64, _Z((17, 16 * _KE), dev)),
            (_kv.INDEXER_KV, u8, _IEB, 16, 64, idx),
            (_kv.CSA_STATE, f32, 4 * _KD, 256, 2048, _Z((3, 4096 * _KD), dev)),
            (_kv.INDEXER_STATE, f32, 4 * _IHD, 256, 2048, _Z((3, 4096 * _IHD), dev)),
        ]
        return _PagedCache(dev, rows, 0, False)
    if cols:
        rows = [(_kv.SWA_KV, u8, _KE, win, bt, _Z((11, win * _KE), dev))]
        if ratio:
            ent = bt // ratio
            rows.append((ctag, u8, _KE, ent, bt, _Z((11, ent * _KE), dev)))
        return _PagedCache(dev, rows, cols, True)
    rng = lambda c, e: (
        torch.arange((2 * c + 1) * e * 8, device=dev).to(u8).reshape(2 * c + 1, e * 8)
    )
    rows = [(_kv.SWA_KV, bf, 4, 4, 2048, rng(1, 4))]
    if ratio >= 0:
        rows.append((ctag, bf, 4, 16, 16 * max(ratio, 1), rng(8, 16)))
    return _PagedCache(dev, rows, 0, False)


def _cmp_w(hd, dev):
    return {
        "ape": _Z((4, 2 * hd), dev, torch.float32),
        "wkv": _Z((2 * hd, 128), dev, torch.bfloat16),
        "wgate": _Z((2 * hd, 128), dev, torch.bfloat16),
        "norm": torch.ones(hd, dtype=torch.bfloat16, device=dev),
    }


def _mk_attn(dev, cache, ratio=0, win=4, heads=1):
    a = _u.bare_module(AttentionFP8)
    a.layer_id, a.head_dim, a.dim, a.n_heads = 0, _KD, _KD, heads
    a.window_size, a.compress_ratio, a.softmax_scale, a.tp_size = win, ratio, 1.0, 1
    a._cp_ctx, a.attn_sink = None, torch.zeros(heads, device=dev)
    a._kv_cache, a._block_tables_by_type, a._pool_spec = (
        cache,
        cache.block_tables,
        cache.specs,
    )
    a.compressor = a.indexer = None
    return a


def _ma(dev, ls, prefs, pos, req, cu, with_sd=True):
    d = dict(
        batch_size=int(ls.numel()),
        cu_seqlens=cu,
        input_lengths=ls,
        prefix_lengths=prefs,
        position_ids=pos,
        req_id_per_token=req,
    )
    return {**d, "seqlen": int(pos.numel()), "device": dev} if with_sd else d


def _seq_t(dev, ls_v, pf_v):
    pos_v = [p + o for ln, p in zip(ls_v, pf_v) for o in range(ln)]
    req_v = [r for r, ln in enumerate(ls_v) for _ in range(ln)]
    cu_v = [0, ls_v[0], sum(ls_v)]
    t = _u.i32
    ls, pf, cu, rq = t(ls_v, dev), t(pf_v, dev), t(cu_v, dev), t(req_v, dev)
    return ls, pf, cu, torch.tensor(pos_v, device=dev), rq


def _replay_update(ls, prefs, cu, req, pos, lens, nps, dev):
    ls.copy_(_u.i32(lens, dev))
    prefs.copy_(_u.i32(nps, dev))
    cu.copy_(_u.i32([0, lens[0], sum(lens)], dev))
    req.copy_(_u.i32([0] * lens[0] + [1] * lens[1], dev))
    vals = [p + o for ln, p in zip(lens, nps) for o in range(ln)]
    pos.copy_(torch.tensor(vals, device=dev))


def _gather_slots(cache, sl):
    p = cache.layers[_kv.SWA_KV].kv_cache_base.reshape(-1, 8)
    return torch.where((sl >= 0).unsqueeze(-1), p[sl.clamp_min(0)], 0)


def _chk_slots(cap_sl, eag_sl, cap_kv, eag_kv):
    w = eag_sl.shape[1]
    _u.close(cap_sl[:, :w], eag_sl)
    _u.close(cap_kv[:, :w], eag_kv)
    return w


def _close_seq(xs, ys):
    for a, b in zip(xs, ys):
        _u.close(a, b)


def _ci_t(m):
    return (m.cu_kv_seqlens, m.ks, m.ke, m.positions_d, m.freqs_cis_slice)


def _cm_t(m):
    return (m.positions, m.b_idx, m.state_slots, m.kv_slots, m.token_to_req)


class PrefillFastPathCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            raise AssertionError("SM100+ CUDA is required by this GPU target")

    @torch.inference_mode()
    def test_chunked_swa_csa_hca_attention_matches_dense_reference(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        lengths, bt, win, heads, cols = (530, 401), 128, 128, 64, 5
        tbf = lambda v: torch.tensor(v, dtype=torch.bfloat16, device=dev)
        for ratio, chunk in ((0, 128), (4, 128), (128, 256)):
            cache = _cache(dev, ratio, win=win, bt=bt, cols=cols)
            attn = _mk_attn(dev, cache, ratio=ratio, win=win, heads=heads)
            attn.allow_ws_reuse = False
            attn._prefill_output_proj_into = lambda o, _f, *, out: out.copy_(o[:, 0])
            kv_v = [
                [2 ** (p // bt + p % 4 + r) for p in range(ln)]
                for r, ln in enumerate(lengths)
            ]
            cv_v = [
                [32 * 2 ** (i % 2 + r) for i in range(ln // max(ratio, 1))]
                for r, ln in enumerate(lengths)
            ]
            keys = [tbf(v)[:, None].expand(-1, _KD).contiguous() for v in kv_v]
            for start in range(0, max(lengths), chunk):
                prefs = [min(start, ln) for ln in lengths]
                grants = [min(chunk, ln - p) for ln, p in zip(lengths, prefs)]
                tot = sum(grants)
                ls, pf_t, cu, pos, req = _seq_t(dev, grants, prefs)
                ma = _ma(dev, ls, pf_t, pos, req, cu)
                swa = attn._build_swa_prefill_meta_varlen(any_cont=start > 0, **ma)
                ws = PrefillWorkspace(
                    dev, q_rows=tot, q_dim=heads * _KD, reserve_cp=False, align_bytes=1
                )
                q = ws.prefill_q(tot).view(-1, heads, _KD)
                q.zero_()
                k_new = torch.cat(
                    [k[p : p + g] for k, p, g in zip(keys, prefs, grants)]
                )
                qkv = PrefillQKV(torch.empty(tot, _KD, device=dev), q, k_new)
                cmn = SimpleNamespace(
                    swa_meta=swa,
                    use_varlen=True,
                    batch_size=2,
                    cp_on=False,
                    cp_ctx=None,
                    any_cont=start > 0,
                    workspace=ws,
                    freqs_cis=torch.empty(tot, 1, device=dev),
                )
                attn._prefill_write_swa_fp8_paged(cmn, qkv.kv_full)
                if ratio:
                    tag, ent = (_kv.CSA_KV if ratio == 4 else _kv.HCA_KV), bt // ratio
                    tbl = cache.block_tables[tag]
                    for r, (p, g) in enumerate(zip(prefs, grants)):
                        idxs = torch.arange(p // ratio, (p + g) // ratio, device=dev)
                        if idxs.numel():
                            ct = tbf(cv_v[r])[idxs, None].expand(-1, _KD).contiguous()
                            slots = tbl[r, idxs // ent].long() * ent + idxs % ent
                            quantize_and_insert_k_cache(
                                ct, attn._pool_view_3d_fp8(tag), slots
                            )
                    wm = attn._build_workspace_meta(
                        sp_int=0,
                        with_dense_cmp_topk=ratio == 128,
                        use_varlen=True,
                        **ma,
                    )
                    tk = (
                        torch.arange(wm.N, dtype=torch.int32, device=dev)
                        .expand(tot, -1)
                        .contiguous()
                    )
                    out = attn._attn_via_workspace(qkv, cmn, wm, tk)
                elif start:
                    out = attn._attn_fp8_swa_via_concat(qkv, cmn)
                else:
                    w_fn = _swa_ops_triton.compute_window_topk_and_length_varlen
                    cmn.topk_idxs, _ = w_fn(win, cu, pos, pf_t, req)
                    out = attn._attn_fp8_swa_via_kv_full(qkv, cmn)
                exp = []
                for r, (p, g) in enumerate(zip(prefs, grants)):
                    for q_i in range(p, p + g):
                        sl = kv_v[r][max(0, q_i - win + 1) : q_i + 1]
                        cs = cv_v[r][: (q_i + 1) // ratio] if ratio else []
                        exp.append((sum(sl) + sum(cs)) / (len(sl) + len(cs) + 1))
                ref = torch.tensor(exp, dtype=torch.float32, device=dev)[:, None]
                _u.close(out.float(), ref.expand_as(out), rtol=0.01, atol=0.02)

    def test_cp_continuation_and_paged_metadata_capture_and_replay(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        for cp_size, rank in ((2, 0), (4, 3)):
            cache, gl = _cache(dev, -1), 4 * cp_size
            attn = _mk_attn(dev, cache)
            b, e = rank * 2, gl - (rank + 1) * 2
            loc = torch.tensor([b, b + 1, e, e + 1] * 2, device=dev)
            ls, prefs, cu, _, req = _seq_t(dev, [4, 4], [1, 0])
            req = req.long()
            pos = loc + prefs[req]
            m1, ar = torch.ones(8, dtype=torch.bool, device=dev), torch.arange(
                2 * gl, device=dev
            )
            attn._cp_ctx = CPContext(
                cp_size,
                rank,
                8,
                2 * gl,
                2 * gl,
                loc + req * gl,
                1,
                pos,
                m1,
                ar,
                gl + 1,
                None,
                req,
                prefs,
                ls * cp_size,
                cu * cp_size,
            )

            def build_cp():
                m = attn._build_swa_prefill_meta_varlen(
                    any_cont=True, **_ma(dev, ls, prefs, pos, req, cu)
                )
                return m, _gather_slots(cache, m.cache_slot_mapping)

            g, (cap, ckv), _ = _u.capture_cuda_graph(build_cp, inspect_nodes=False)
            for np in ([129, 260], [0, 2]):
                prefs.copy_(_u.i32(np, dev))
                pos.copy_(loc + prefs[req])
                g.replay()
                torch.cuda.synchronize()
                eag, ekv = build_cp()
                _u.close(cap.slot_mapping, eag.slot_mapping)
                w = _chk_slots(cap.cache_slot_mapping, eag.cache_slot_mapping, ckv, ekv)
                self.assertTrue(torch.all(ckv[:, w:] == 0))
                ci, cl = _swa_ops_triton.combine_topk_swa_indices_cp(
                    _Z((8, 0), dev, torch.int32),
                    pos,
                    0,
                    4,
                    1,
                    0,
                    req_id_per_token=req.to(torch.int32),
                    prefix_lengths=prefs,
                    cu_swa_offsets=cap.cu_swa_offsets,
                )
                _close_seq(
                    (cap.combined_indices, cap.combined_lens, cap.combined_lens),
                    (ci, cl, eag.combined_lens),
                )

        for ratio in (0, 128):
            cache = _cache(dev, ratio)
            attn = _mk_attn(dev, cache, ratio=ratio)
            ls, prefs, cu, pos, req = _seq_t(dev, [4, 4], [1, 0])

            def build_p():
                cm = _ma(dev, ls, prefs, pos, req, cu)
                swa = attn._build_swa_prefill_meta_varlen(any_cont=True, **cm)
                ws = (
                    attn._build_workspace_meta(
                        sp_int=0, with_dense_cmp_topk=True, use_varlen=True, **cm
                    )
                    if ratio
                    else None
                )
                sl = ws.swa_cache_slot_mapping if ws else swa.cache_slot_mapping
                return swa, ws, sl, _gather_slots(cache, sl)

            g, (c_swa, c_ws, c_sl, c_kv), _ = _u.capture_cuda_graph(
                build_p, inspect_nodes=False
            )
            for lens, nps in (([3, 5], [129, 260]), ([0, 8], [0, 2])):
                _replay_update(ls, prefs, cu, req, pos, lens, nps, dev)
                g.replay()
                torch.cuda.synchronize()
                e_swa, e_ws, e_sl, e_kv = build_p()
                _u.close(c_swa.slot_mapping, e_swa.slot_mapping)
                w = _chk_slots(c_sl, e_sl, c_kv, e_kv)
                self.assertTrue(
                    torch.all(c_sl[:, w:] == -1) and torch.all(c_kv[:, w:] == 0)
                )
                meta, cur = (c_ws or c_swa), [0, lens[0]]
                if c_ws:
                    ecmp = [r * (c_ws.N + 3) + cur[r] for r in range(2)]
                    eswa = [o + c_ws.N for o in ecmp]
                    self.assertEqual(c_ws.total_ws_rows, 2 * (c_ws.N + 3) + 8)
                    _close_seq(
                        (c_ws.cu_cmp_offsets, c_ws.cu_swa_offsets, c_ws.cmp_seq_lens),
                        (_u.i32(ecmp, dev), _u.i32(eswa, dev), e_ws.cmp_seq_lens),
                    )
                else:
                    eswa = [r * 3 + cur[r] for r in range(2)]
                    self.assertEqual(c_swa.total_ws_rows, 2 * 3 + 8)
                    _u.close(c_swa.cu_swa_offsets, _u.i32(eswa, dev))
                exp_flat = [
                    eswa[r] + min(p, 3) + o
                    for r, (ln, p) in enumerate(zip(lens, nps))
                    for o in range(ln)
                ]
                got_flat = meta.new_k_slot_in_flat if c_ws else meta.slot_in_flat
                t_exp = torch.tensor(exp_flat, device=dev)
                _u.close(got_flat, t_exp, check_dtype=False)

    def test_cp_sharded_indexer_rejects_graph_and_full_csa_capture_replay(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        idx = _u.bare_module(IndexerFP8)
        idx.compress_ratio = 4
        idx.freqs_cis = torch.ones((32, 32), dtype=torch.complex64, device=dev)
        ls, pf0, cu2, pos2, rq2 = _seq_t(dev, [2, 2], [0, 0])
        idx._cp_ctx = SimpleNamespace(
            cp_size=2, cp_rank=0, kv_cache_sharded=True, input_lengths_global=ls * 2
        )
        marker, g = torch.zeros(1, device=dev), torch.cuda.CUDAGraph()
        bt1 = torch.ones((2, 1), dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        with torch.cuda.graph(g), torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, "CP-sharded indexer"):
                idx.prepare(
                    bsz=1,
                    sp_int=0,
                    kv_block_table=bt1,
                    kv_eb=4,
                    use_varlen=True,
                    max_seqlen_q=2,
                    has_prefix=False,
                    **_ma(dev, ls, pf0, pos2, rq2, cu2),
                )
            marker.add_(1)
        marker.zero_()
        g.replay()
        torch.cuda.synchronize()
        _u.close(marker, torch.ones_like(marker))

        attn = _mk_attn(dev, _cache(dev, 4, full=True), ratio=4)
        attn.rope_head_dim = 64
        attn.freqs_cis = torch.ones((512, 32), dtype=torch.complex64, device=dev)
        ckw = dict(cp_role=_CP_ROLE_MAIN, compressor_weights=_cmp_w(_KD, dev))
        attn.compressor = _cmp.CompressorFP8(128, _KD, 64, 4, 2, **ckw)
        iw, f8 = _cmp_w(_IHD, dev), torch.float8_e4m3fn
        lw = {
            W.v4_indexer_wq_b_w: _Z((128, 128), dev).view(f8),
            W.v4_indexer_wq_b_s: torch.ones((1, 1), device=dev),
            W.v4_indexer_weights_proj_w: _Z((1, 128), dev, torch.bfloat16),
            W.v4_indexer_compressor_ape: iw["ape"],
            W.v4_indexer_compressor_wkv: iw["wkv"],
            W.v4_indexer_compressor_wgate: iw["wgate"],
            W.v4_indexer_compressor_norm: iw["norm"],
        }
        with patch(
            "rtp_llm.models_py.modules.dsv4.fp8.attention._v4_fp8_linear",
            return_value=None,
        ):
            attn.indexer = IndexerFP8(
                128, 128, 1, _IHD, 64, 4, 4, 2, 512, layer_weights=lw
            )
        x = torch.empty((4, 128), dtype=torch.bfloat16, device=dev)
        ls, prefs, cu, pos, req = _seq_t(dev, [2, 2], [1, 0])

        def build_and_gather():
            m = attn._build_shared_prefill_meta(
                x,
                0,
                sp_per_req=prefs,
                max_seqlen_q=4,
                any_cont=True,
                **_ma(dev, ls, prefs, pos, req, cu, with_sd=False),
            )
            im = m.csa_meta.indexer_meta
            keys, scales = _Z((im.T, _IHD), dev).view(f8), _Z((im.T, 4), dev)
            if im.T:
                attn._set_compressor_pool_context()
                try:
                    attn.indexer._gather_prefill_k_cache(im, keys, scales)
                finally:
                    attn._clear_compressor_pool_context()
            return m.csa_meta, keys.view(torch.uint8), scales

        g2, (cap, ck, cs), _ = _u.capture_cuda_graph(
            build_and_gather,
            inspect_nodes=False,
            extra=lambda: (
                prefs.fill_(4),
                build_and_gather(),
                prefs.copy_(_u.i32([1, 0], dev)),
            ),
        )
        self.assertEqual(cap.indexer_meta.T, 2 * 512 // 4)
        for lens, nps in (([3, 1], [129, 260]), ([0, 4], [0, 2])):
            _replay_update(ls, prefs, cu, req, pos, lens, nps, dev)
            g2.replay()
            torch.cuda.synchronize()
            eag, ek, es = build_and_gather()
            _close_seq(_ci_t(cap.indexer_meta), _ci_t(eag.indexer_meta))
            for cc, ec in (
                (cap.compressor_meta, eag.compressor_meta),
                (cap.indexer_meta.compressor_meta, eag.indexer_meta.compressor_meta),
            ):
                self.assertTrue(cc.state_slots is not None and cc.kv_slots is not None)
                _close_seq(_cm_t(cc), _cm_t(ec))
            live = eag.indexer_meta.T
            _close_seq((ck[:live], cs[:live]), (ek, es))
            self.assertTrue(torch.all(ck[live:] == 0) and torch.all(cs[live:] == 0))


if __name__ == "__main__":
    unittest.main()
