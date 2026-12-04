"""Shared fixtures, pools, and eager/graph harness for DSv4 Mega attention tests."""

from __future__ import annotations

import os
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import mega_weights as _mw
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    CSA_KV,
    CSA_STATE,
    HCA_KV,
    HCA_STATE,
    INDEXER_KV,
    INDEXER_STATE,
    SWA_KV,
)
from rtp_llm.utils.model_weight import W

_TEST_MAX_SEQ_LEN, _MODEL_MAX_SEQ_LEN = 4096, 65536
_TOKENS_PER_BLOCK, _CSA_EPB, _HCA_EPB, _SWA_EPB = 256, 64, 2, 128
_CSA_ST_EPB, _HCA_ST_EPB, _KV_BYTES, _IDX_BYTES, _KV_ALIGN = 8, 128, 584, 132, 576
_O_LORA_RANK = 1024


class TaggedKVCache:
    def __init__(self, tensors: dict[str, torch.Tensor], tpb: int) -> None:
        from rtp_llm.ops.compute_ops import LayerKVCache

        self.layers = {t: LayerKVCache(x, tpb, 0, tag=t) for t, x in tensors.items()}

    def get_layer_cache(self, layer_id: int, tag: str):
        assert layer_id == 0
        return self.layers[tag]

    def get_seq_size_per_block(self, tag: str) -> int:
        return self.layers[tag].seq_size_per_block

    def get_kernel_seq_size_per_block(self, tag: str) -> int:
        return self.get_seq_size_per_block(tag)


def ue8m0_scale(sh: tuple[int, int], dev: Any, src: int) -> torch.Tensor:
    r = torch.arange(sh[0], dtype=torch.int64, device=dev)[:, None]
    c = torch.arange(sh[1], dtype=torch.int64, device=dev)[None, :]
    return (124 + (src + r * 3 + c * 5) % 7).to(torch.uint8).view(torch.float8_e8m0fnu)


def pack_deepgemm_scale(scale: torch.Tensor) -> torch.Tensor:
    return (
        scale.view(torch.uint8).repeat_interleave(128, 0).contiguous().view(torch.int32)
    )


class AttentionBlock(torch.nn.Module):
    def __init__(self, attn: Any, lw: dict[str, torch.Tensor]) -> None:
        super().__init__()
        from rtp_llm.models_py.modules import RMSNorm
        from rtp_llm.models_py.modules.dsv4.hc import build_hc_unit

        self.attn, self.attn_norm = attn, RMSNorm(lw[W.v4_attn_norm], 1.0e-6)
        self.attn_hc = build_hc_unit(
            lw[W.v4_hc_attn_fn],
            lw[W.v4_hc_attn_base],
            lw[W.v4_hc_attn_scale],
            dim=attn.dim,
            hc_mult=_mw.HC,
            hc_sinkhorn_iters=20,
            norm_eps=1e-6,
            hc_eps=1e-6,
            layer_id=0,
            name="attn",
        )


@dataclass
class MegaPools:
    kv_cache: TaggedKVCache
    tensors: dict[str, torch.Tensor]
    block_tables: dict[str, torch.Tensor]
    entries_per_block: dict[str, int]
    tokens_per_block: dict[str, int]
    max_seq_len: int
    mode: str

    def reset(self) -> None:
        self.tensors[SWA_KV].zero_()
        if self.mode == "csa":
            self.tensors[CSA_KV].zero_()
            self.tensors[INDEXER_KV].zero_()
            bs = (
                (CSA_STATE, _CSA_ST_EPB, 4 * _mw.HEAD_DIM, 2 * _mw.HEAD_DIM),
                (
                    INDEXER_STATE,
                    _CSA_ST_EPB,
                    4 * _mw.INDEX_HEAD_DIM,
                    2 * _mw.INDEX_HEAD_DIM,
                ),
            )
        else:
            self.tensors[HCA_KV].zero_()
            bs = (
                (HCA_STATE, _HCA_ST_EPB, 2 * _mw.HCA_STATE_WIDTH, _mw.HCA_STATE_WIDTH),
            )
        for tag, epb, tot, w in bs:
            st = self.tensors[tag].view(-1, epb, tot)
            st[..., :w].zero_()
            st[..., w:].fill_(float("-inf"))

    def packed_view(self, t: str, epb: int, eb: int) -> torch.Tensor:
        r = self.tensors[t]
        return r.as_strided((int(r.shape[0]), epb, eb), (int(r.stride(0)), eb, 1))

    def meta_kw(self) -> dict[str, Any]:
        return {
            "paged_block_tables": self.block_tables,
            "paged_pool_entries_per_block": self.entries_per_block,
            "paged_pool_tokens_per_block": self.tokens_per_block,
        }


def _specs(m: str, d: int, qr: int, mh: int, og: int, cw: int, ar: int):
    hd, ih, ihd, hc, ol = (
        _mw.HEAD_DIM,
        _mw.INDEX_HEADS,
        _mw.INDEX_HEAD_DIM,
        _mw.HC,
        _O_LORA_RANK,
    )
    oi, si = mh * hd // og, 4 if m == "csa" else 3
    s = [
        (W.v4_attn_wq_a_w, (qr, d), "fp8", 0.02, 0),
        (W.v4_attn_wq_a_s, (qr // 128, d // 128), "s", 0, 0),
        (W.v4_attn_wkv_w, (hd, d), "fp8", 0.02, 0),
        (W.v4_attn_wkv_s, (hd // 128, d // 128), "s", 0, 1),
        (W.v4_attn_wq_b_w, (mh * hd, qr), "fp8", 0.03, 0),
        (W.v4_attn_wq_b_s, (mh * hd // 128, qr // 128), "s", 0, 2),
        (W.v4_compressor_wkv, (cw, d), "bf16", 0.02, 0),
        (W.v4_compressor_wgate, (cw, d), "bf16", 0.02, 0),
        (W.v4_attn_q_norm, (qr,), "norm", 0.5, 0),
        (W.v4_attn_kv_norm, (hd,), "norm", 0.5, 0),
        (W.v4_compressor_norm, (hd,), "norm", 0.5, 0),
        (W.v4_compressor_ape, (ar, cw), "f32_n", 0.02, 0),
        (W.v4_hc_attn_fn, (24, hc * d), "f32_n", 0.01, 0),
        (W.v4_hc_attn_base, (24,), "f32_n", 0.1, 0),
        (W.v4_hc_attn_scale, (3,), "f32_u", 0.5, 0),
        (W.v4_attn_norm, (d,), "norm", 0.5, 0),
        (W.v4_attn_sink, (mh,), "f32_n", 1.0, 0),
        (W.v4_attn_wo_a_w, (og * ol, oi), "fp8", 0.01, 0),
        (W.v4_attn_wo_a_s, (og * ol // 128, oi // 128), "s", 0, si),
        (W.v4_attn_wo_b_w, (d, og * ol), "fp8", 0.01, 0),
        (W.v4_attn_wo_b_s, (d // 128, og * ol // 128), "s", 0, si + 1),
    ]
    if m == "csa":
        s += [
            (W.v4_indexer_wq_b_w, (ih * ihd, qr), "fp8", 0.03, 0),
            (W.v4_indexer_wq_b_s, (ih * ihd // 128, qr // 128), "s", 0, 3),
            (W.v4_indexer_compressor_wkv, (2 * ihd, d), "bf16", 0.02, 0),
            (W.v4_indexer_compressor_wgate, (2 * ihd, d), "bf16", 0.02, 0),
            (W.v4_indexer_weights_proj_w, (ih, d), "bf16", 0.02, 0),
            (W.v4_indexer_compressor_norm, (ihd,), "norm", 0.5, 0),
            (W.v4_indexer_compressor_ape, (4, 2 * ihd), "f32_n", 0.02, 0),
        ]
    return s


def make_mega_layer_weights(
    mode: str, device: Any, g: Any, *, meta: bool = False
) -> dict[str, torch.Tensor]:
    w, ar = (
        (2 * _mw.HEAD_DIM, 4)
        if mode == "csa"
        else (_mw.HCA_STATE_WIDTH, _mw.HCA_APE_ROWS)
    )
    specs = _specs(mode, g.dim, g.q_lora_rank, g.main_heads, g.o_groups, w, ar)
    if meta:
        dt = {
            "fp8": torch.float8_e4m3fn,
            "s": torch.float8_e8m0fnu,
            "bf16": torch.bfloat16,
            "norm": torch.bfloat16,
            "f32_n": torch.float32,
            "f32_u": torch.float32,
        }
        return {
            k: torch.empty(sh, dtype=dt[knd], device="meta")
            for k, sh, knd, *_ in specs
            if k != W.v4_attn_sink
        }
    torch.manual_seed(20260815 if mode == "csa" else 20260818)
    bf = lambda sh, sc: torch.randn(sh, device=device, dtype=torch.bfloat16).mul_(sc)
    mk = {
        "fp8": lambda sh, sc, _: bf(sh, sc).to(torch.float8_e4m3fn),
        "s": lambda sh, _, sr: ue8m0_scale(sh, device, sr),
        "bf16": lambda sh, sc, _: bf(sh, sc),
        "norm": lambda sh, sc, _: torch.rand(sh, device=device).add_(sc).bfloat16(),
        "f32_u": lambda sh, sc, _: torch.rand(sh, device=device).add_(sc),
        "f32_n": lambda sh, sc, _: torch.randn(sh, device=device).mul_(sc),
    }
    return {k: mk[knd](sh, sc, sr) for k, sh, knd, sc, sr in specs}


def make_meta_layer_weights(mode: str) -> dict[str, torch.Tensor]:
    ns = SimpleNamespace(
        dim=_mw.DIM, q_lora_rank=_mw.Q_LORA_RANK, main_heads=128, o_groups=4
    )
    return make_mega_layer_weights(mode, "meta", ns, meta=True)


def make_mega_attention(
    device: torch.device, g: Any, *, ratio: int, max_seq_len: int = _MODEL_MAX_SEQ_LEN
):
    from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8

    mode = "hca" if ratio == _mw.HCA_COMPRESS_RATIO else "csa"
    ws = make_mega_layer_weights(mode, device, g)
    attn = AttentionFP8(
        layer_id=0,
        dim=g.dim,
        n_heads=g.main_heads,
        q_lora_rank=g.q_lora_rank,
        head_dim=_mw.HEAD_DIM,
        rope_head_dim=_mw.ROPE_DIM,
        o_lora_rank=_O_LORA_RANK,
        o_groups=g.o_groups,
        window_size=128,
        compress_ratio=ratio,
        compress_rope_theta=160000.0,
        rope_theta=10000.0,
        rope_factor=16.0,
        beta_fast=32,
        beta_slow=1,
        original_seq_len=max_seq_len,
        max_batch_size=256,
        max_seq_len=max_seq_len,
        index_n_heads=_mw.INDEX_HEADS,
        index_head_dim=_mw.INDEX_HEAD_DIM,
        index_topk=g.index_topk,
        norm_eps=1e-6,
        layer_weights=ws,
        tp_size=1,
        tp_rank=0,
    )
    attn.init_rope_cache(device)
    return attn, ws


def make_mega_layer(mode: str, device: torch.device, g: Any):
    from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import (
        MegaCSAAdapter,
        MegaHCAAdapter,
    )
    from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import MegaCSARuntime

    attn, ws = make_mega_attention(
        device, g, ratio=4 if mode == "csa" else _mw.HCA_COMPRESS_RATIO
    )
    if mode == "hca":
        assert attn.indexer is None
    blk, rt = AttentionBlock(attn, ws), MegaCSARuntime()
    return blk, rt, (MegaCSAAdapter if mode == "csa" else MegaHCAAdapter)(blk, ws, rt)


def make_mega_pools(
    mode: str,
    device: torch.device,
    batch_size: int,
    max_seq_len: int = _TEST_MAX_SEQ_LEN,
) -> MegaPools:
    cp = max_seq_len // _TOKENS_PER_BLOCK
    ceb, ktag = (_CSA_EPB, CSA_KV) if mode == "csa" else (_HCA_EPB, HCA_KV)
    cbl, fbl = 1 + batch_size * cp, 1 + batch_size * 2
    cbt = torch.arange(1, cbl, dtype=torch.int32, device=device).view(batch_size, cp)
    fbt = torch.arange(1, fbl, dtype=torch.int32, device=device).view(batch_size, 2)
    al = lambda v: ((v + _KV_ALIGN - 1) // _KV_ALIGN) * _KV_ALIGN
    z = lambda r, col: torch.zeros(r, col, dtype=torch.uint8, device=device)
    e = lambda r, col: torch.empty(r, col, dtype=torch.float32, device=device)
    ts = {ktag: z(cbl, al(ceb * _KV_BYTES)), SWA_KV: z(fbl, al(_SWA_EPB * _KV_BYTES))}
    bts, epb = {ktag: cbt, SWA_KV: fbt.clone()}, {ktag: ceb, SWA_KV: _SWA_EPB}
    if mode == "csa":
        ts[INDEXER_KV], bts[INDEXER_KV], epb[INDEXER_KV] = (
            z(cbl, ceb * _IDX_BYTES),
            cbt.clone(),
            ceb,
        )
        for st, hd in ((INDEXER_STATE, _mw.INDEX_HEAD_DIM), (CSA_STATE, _mw.HEAD_DIM)):
            ts[st], epb[st] = e(fbl, _CSA_ST_EPB * 4 * hd), _CSA_ST_EPB
            bts[st] = fbt if st == INDEXER_STATE else fbt.clone()
    else:
        ts[HCA_STATE], bts[HCA_STATE], epb[HCA_STATE] = (
            e(fbl, _HCA_ST_EPB * 2 * _mw.HCA_STATE_WIDTH),
            fbt,
            _HCA_ST_EPB,
        )
    p = MegaPools(
        TaggedKVCache(ts, _TOKENS_PER_BLOCK),
        ts,
        bts,
        epb,
        {k: _TOKENS_PER_BLOCK for k in epb},
        max_seq_len,
        mode,
    )
    p.reset()
    return p


def fill_random_hca_state(pools: MegaPools, device: torch.device, seed: int) -> None:
    w, gen = _mw.HCA_STATE_WIDTH, torch.Generator(device=device).manual_seed(seed)
    st = pools.tensors[HCA_STATE].view(-1, _HCA_ST_EPB, 2 * w)
    sh = tuple(st.shape[:2]) + (w,)
    st[..., :w] = torch.randn(
        sh, generator=gen, device=device, dtype=torch.float32
    ).mul_(0.05)
    st[..., w:] = torch.randn(
        sh, generator=gen, device=device, dtype=torch.float32
    ).mul_(0.5)


def fill_random_mega_context(
    mode: str, pools: MegaPools, device: torch.device, seed: int
) -> None:
    from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
        quantize_and_insert_k_cache,
    )
    from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import (
        quantize_indexer_k,
    )

    gen = torch.Generator(device=device).manual_seed(seed)
    kt, (r, eb) = (
        (CSA_KV, (4, _CSA_EPB))
        if mode == "csa"
        else (HCA_KV, (_mw.HCA_COMPRESS_RATIO, _HCA_EPB))
    )
    cnt = int(pools.block_tables[kt].shape[0]) * (pools.max_seq_len // r)
    csl = torch.arange(eb, eb + cnt, dtype=torch.int64, device=device)
    ar = torch.arange(_SWA_EPB, dtype=torch.int64, device=device)
    ssl = (pools.block_tables[SWA_KV].long().unsqueeze(-1) * _SWA_EPB + ar).flatten()
    rn = lambda n, d: torch.randn(
        n, d, generator=gen, dtype=torch.bfloat16, device=device
    ).mul_(0.05)
    if mode == "csa":
        quantize_indexer_k(
            rn(cnt, _mw.INDEX_HEAD_DIM),
            csl,
            pools.packed_view(INDEXER_KV, eb, _IDX_BYTES),
        )
    quantize_and_insert_k_cache(
        rn(cnt, _mw.HEAD_DIM), pools.packed_view(kt, eb, _KV_BYTES), csl
    )
    quantize_and_insert_k_cache(
        rn(ssl.numel(), _mw.HEAD_DIM),
        pools.packed_view(SWA_KV, _SWA_EPB, _KV_BYTES),
        ssl,
    )


@torch.inference_mode()
def check_dynamic_graph_replays(test: Any) -> None:
    from rtp_llm.models_py.modules.dsv4.fp8.decode import decode_attn_metadata as dm
    from rtp_llm.test.utils.numeric_util import calc_diff

    mode, attn, dev = test._MODE, test.block.attn, test.device
    r = int(attn.compress_ratio)
    upd = lambda m, p, sp, fw=False: dm.update_decode_metadata_in_place_fp8(
        m,
        sp,
        forbid_realloc=True,
        **p.meta_kw(),
        **({"capture_full_width_lengths": True} if fw else {}),
    )
    buckets = []
    for bsz, ql in ((1, 1), (2, 3)):
        ps, rps = make_mega_pools(mode, dev, bsz), make_mega_pools(mode, dev, bsz)
        sp = {
            k: (ps.entries_per_block[k], ps.tokens_per_block[k], t.shape[1])
            for k, t in ps.block_tables.items()
        }
        m = dm.allocate_decode_metadata_fp8(
            bsz,
            ql,
            attn.window_size,
            attn.head_dim,
            ps.max_seq_len,
            [r],
            _mw.GEOMETRY_BY_DIM[attn.dim].index_topk,
            dev,
            paged_pool_specs=sp,
        )
        m.is_cuda_graph = True
        upd(m, ps, torch.full((bsz,), r - 1, dtype=torch.int32, device=dev), fw=True)
        gin = torch.randn(
            bsz, ql, _mw.HC, attn.dim, dtype=torch.bfloat16, device=dev
        ).mul_(0.05)
        gw = torch.empty_like(gin)
        for _ in range(2):
            test.runtime.begin_decode(m)
            test._forward_mega(gin.clone(), m, ps)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            test.runtime.begin_decode(m)
            gw.copy_(gin)
            out = test._forward_mega(gw, m, ps)
        buckets.append((g, gin, out, m, ps, rps))

    for rep in range(2):
        for g, gin, out, m, ps, rps in buckets:
            bsz, ql = gin.shape[:2]
            lbl = f"Graph ratio={r} B={bsz} S={ql} replay={rep}"
            for p in (ps, rps):
                p.reset()
                fill_random_mega_context(mode, p, dev, seed=71 + rep)
                if mode == "hca":
                    fill_random_hca_state(p, dev, seed=71 + rep)
                if rep:
                    for t in p.block_tables.values():
                        t.copy_(t.flip(0).flip(1))
            step = (
                _mw.MQA_SPLIT_KV * (rep + 1) + 1
                if r == _mw.COMPRESS_RATIO
                else 1 + rep * 2
            )
            pos = r * step - 1
            pt = (
                torch.full((bsz,), pos, dtype=torch.int32, device=dev)
                if rep == 0
                else torch.arange(pos, pos - bsz, -1, dtype=torch.int32, device=dev)
            )
            nh, rm = torch.randn_like(gin).mul_(0.05), test._metadata(0, rps, ql)
            upd(m, ps, pt)
            upd(rm, rps, pt)
            gin.copy_(nh)
            g.replay()
            ro = test._forward_reference(nh.clone(), rm, rps)
            test.assertLess(calc_diff(out.float(), ro.float()), 1e-3, lbl)
            test._assert_written_pools_match(
                m, rm, ps, rps, label=lbl, expect_boundary_write=True
            )


class MegaRTPEagerTestBase(unittest.TestCase):
    _MODE: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        cap = torch.cuda.get_device_capability()
        if cap not in ((10, 0), (10, 3)):
            raise unittest.SkipTest(f"Mega {cls._MODE} needs sm_100a/103a, got {cap}")
        cls.device = torch.device("cuda", torch.cuda.current_device())
        tmp = os.environ.get("TEST_TMPDIR")
        ov = {"TILELANG_CACHE_DIR": os.path.join(tmp, "tilelang_cache")} if tmp else {}
        ep = patch.dict(os.environ, ov)
        ep.start()
        cls.addClassCleanup(ep.stop)
        cls.block, cls.runtime, cls.adapter = make_mega_layer(
            cls._MODE, cls.device, _mw.PRO_GEOMETRY
        )
        cls.mega_pools = make_mega_pools(cls._MODE, cls.device, 1)
        cls.reference_pools = make_mega_pools(cls._MODE, cls.device, 1)

    def setUp(self) -> None:
        self.mega_pools.reset()
        self.reference_pools.reset()

    def _metadata(self, pos: Any, pools: MegaPools, q_len: int = 1):
        from rtp_llm.models_py.modules.dsv4.fp8.decode import decode_attn_metadata as dm

        csa = self._MODE == "csa"
        bsz = int(pools.block_tables[CSA_KV if csa else HCA_KV].shape[0])
        a = self.block.attn
        tk = a.indexer.index_topk if csa else self.adapter.weights.geometry.index_topk
        sp = (
            torch.full((bsz,), pos, dtype=torch.int32, device=self.device)
            if type(pos) is int
            else pos
        )
        r = [4 if csa else _mw.HCA_COMPRESS_RATIO]
        return dm.build_decode_metadata_fp8(
            sp,
            q_len,
            128,
            _mw.HEAD_DIM,
            pools.max_seq_len,
            r,
            tk,
            self.device,
            **pools.meta_kw(),
        )

    @torch.inference_mode()
    def _forward_mega(self, hidden: torch.Tensor, meta: object, pools: MegaPools):
        return self.adapter.forward_attention_sublayer(
            self.block, hidden, meta, kv_cache=pools.kv_cache
        )

    @torch.inference_mode()
    def _forward_reference(self, hidden: torch.Tensor, meta: object, pools: MegaPools):
        xp, post, comb = self.block.attn_hc.pre(hidden)
        bsz, ql, dim = xp.shape
        x_in = self.block.attn_norm(xp.reshape(bsz * ql, dim)).view(bsz, ql, dim)
        out = self.block.attn.forward_decode(x_in, meta, kv_cache=pools.kv_cache)
        return self.block.attn_hc.post(out, hidden, post, comb)

    def _run_step(
        self, pos: int, hidden: torch.Tensor, pools: MegaPools, *, mega: bool
    ):
        m = self._metadata(pos, pools, int(hidden.shape[1]))
        if mega:
            self.runtime.begin_decode(m)
            out = self._forward_mega(hidden, m, pools)
        else:
            out = self._forward_reference(hidden, m, pools)
        self.assertTrue(
            tuple(out.shape) == tuple(hidden.shape) and torch.isfinite(out).all().item()
        )
        return out, m

    def _run_mega_step(self, pos: int, hidden: torch.Tensor, pools: MegaPools):
        return self._run_step(pos, hidden, pools, mega=True)

    def _run_reference_step(self, pos: int, hidden: torch.Tensor, pools: MegaPools):
        return self._run_step(pos, hidden, pools, mega=False)

    def _assert_written_pools_match(
        self,
        mm: Any,
        rm: Any,
        mp: MegaPools,
        rp: MegaPools,
        *,
        label: str,
        expect_boundary_write: bool = True,
    ) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sd
        from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
        from rtp_llm.test.utils.numeric_util import calc_diff

        csa, dq_s, dq_i = (
            self._MODE == "csa",
            sd.dequantize_slots_to_bf16,
            fu.dequantize_indexer_k,
        )
        cs = (
            [
                (CSA_KV, _KV_BYTES, dq_s),
                (INDEXER_KV, _IDX_BYTES, dq_i),
                (SWA_KV, _KV_BYTES, dq_s),
            ]
            if csa
            else [(SWA_KV, _KV_BYTES, dq_s)]
            + ([(HCA_KV, _KV_BYTES, dq_s)] if expect_boundary_write else [])
        )
        exact = lambda a, b: torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
        for at, eb, dq in cs:
            ms, rs = mm.pool_write_slot_mappings[at], rm.pool_write_slot_mappings[at]
            exact(ms, rs)
            val = ms >= 0
            self.assertTrue(val.any().item(), msg=f"{label} {at}")
            epb = mp.entries_per_block[at]
            a = dq(mp.packed_view(at, epb, eb), ms[val].long()).float()
            b = dq(rp.packed_view(at, epb, eb), rs[val].long()).float()
            self.assertLess(calc_diff(a, b), 1e-3, msg=f"{label} {at}")
        for at in (CSA_STATE, INDEXER_STATE) if csa else (HCA_STATE,):
            ms, rs = (
                mm.compressor_state_slot_mappings[at],
                rm.compressor_state_slot_mappings[at],
            )
            exact(ms, rs)
            w2 = 2 * _mw.HCA_STATE_WIDTH
            mst = mp.tensors[at] if csa else mp.tensors[at].view(-1, w2)[ms.long()]
            rst = rp.tensors[at] if csa else rp.tensors[at].view(-1, w2)[rs.long()]
            mf, rf = torch.isfinite(mst), torch.isfinite(rst)
            exact(mf, rf)
            self.assertLess(calc_diff(mst[mf], rst[rf]), 1e-4, msg=f"{label} {at}")
