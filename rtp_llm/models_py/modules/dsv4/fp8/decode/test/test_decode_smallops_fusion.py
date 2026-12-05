"""Parity and CUDA Graph audit tests for decode small-ops fusion."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import dsv4_test_utils as _u
import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp8_weight
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
    indexer_q_fp8_quant_fold,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import fp8_paged_indexer_score
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.fp8.decode.compute_qkv import (
    DecodeQKV,
    decode_compute_qkv,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import MegaCSARuntime
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import (
    FLASH_GEOMETRY,
    HEAD_DIM,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    PRO_GEOMETRY,
    ROPE_DIM,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.output_proj import decode_output_proj
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.fp8.test.mega_attention_test_utils import (
    make_mega_attention,
)
from rtp_llm.models_py.modules.dsv4.indexer_topk import select_indexer_topk
from rtp_llm.models_py.modules.dsv4.rope import apply_rotary_emb_batched
from rtp_llm.test.utils.numeric_util import calc_diff

_MAX_SEQ = 4096


def _unfused_qkv_ref(
    a: AttentionFP8, x, pos_ids, *, return_freqs_cis=True, return_qr=None
) -> DecodeQKV:
    pos = pos_ids.reshape(-1).to(device=a.freqs_cis.device)
    qr = a._rmsnorm_weighted(a._lin(a.wq_a, x), a.q_norm)
    q = fused_rmsnorm_rope(
        a._lin(a.wq_b, qr).unflatten(-1, (a.n_heads, a.head_dim)),
        None,
        a.freqs_cis,
        a.rope_head_dim,
        eps=a.eps,
        position_ids=pos,
    )
    kv = fused_rmsnorm_rope(
        a._lin(a.wkv, x),
        a.kv_norm,
        a.freqs_cis,
        a.rope_head_dim,
        eps=a.eps,
        position_ids=pos,
    )
    need_qr = bool(return_qr) if return_qr is not None else (a.compress_ratio == 4)
    fc = (
        a.freqs_cis.index_select(0, pos.long()).contiguous()
        if return_freqs_cis
        else a.freqs_cis
    )
    return DecodeQKV(qr=qr if need_qr else None, q=q, kv=kv, freqs_cis=fc)


def _pytorch_indexer_ref(q, kv, w, cmp_lens, scale: float, k: int, out_buf):
    bsz, ql, _, _ = q.shape
    t_max, dev = kv.shape[1], q.device
    scores = (
        torch.einsum("bshd,btd->bsht", q.float(), kv.float()).relu_()
        * (w.float() * scale)[..., None]
    ).sum(2)
    lens = cmp_lens.to(device=dev, dtype=torch.int32).view(bsz, 1, 1)
    valid = torch.arange(t_max, device=dev, dtype=torch.int32).view(1, 1, t_max) < lens
    k_eff = min(k, t_max)
    idxs = (
        torch.where(valid, scores, float("-inf"))
        .topk(k_eff, dim=-1)
        .indices.to(torch.int32)
    )
    if k_eff < k:
        pad = torch.full((bsz, ql, k - k_eff), -1, dtype=torch.int32, device=dev)
        idxs = torch.cat([idxs, pad], dim=-1)
    out_buf.copy_(torch.where(idxs < lens, idxs, -1))
    return out_buf


def _make_paged_indexer_buffers(bsz: int, t_max: int, bkv: int, dev: torch.device):
    bpr = (t_max + bkv - 1) // bkv
    t_pad, nblk = bpr * bkv, bsz * bpr
    pool = torch.zeros(
        (nblk, bkv, fu.INDEXER_ENTRY_BYTES), dtype=torch.uint8, device=dev
    )
    slots = (
        torch.arange(bsz, dtype=torch.int64, device=dev)[:, None] * t_pad
        + torch.arange(t_max, dtype=torch.int64, device=dev)[None, :]
    ).reshape(-1)
    bt = torch.arange(nblk, dtype=torch.int32, device=dev).view(bsz, bpr)
    return pool, slots, bt, t_pad


def _fp8_indexer_step(
    q, kv, w, cmp_lens, scale: float, k: int, bkv: int, bufs, out_buf
):
    pool, slots, bt, t_pad = bufs
    bsz, ql, h, d = q.shape
    q_fp8, w_fold = indexer_q_fp8_quant_fold(
        q.contiguous(), (w.float() * scale).contiguous()
    )
    fu.quantize_indexer_k(kv.contiguous().view(-1, d), slots, pool)
    ctx_lens = (
        cmp_lens.to(torch.int32).contiguous().view(bsz, 1).expand(bsz, ql).contiguous()
    )
    logits = fp8_paged_indexer_score(
        q_fp8,
        w_fold.view(bsz * ql, h),
        pool.view(-1, fu.INDEXER_ENTRY_BYTES),
        bt,
        ctx_lens,
        bkv,
        t_pad,
    ).view(bsz, ql, t_pad)
    out_buf.copy_(select_indexer_topk(logits, k, lengths=ctx_lens.reshape(-1)))
    return out_buf


@contextmanager
def _capture_cpu_ops(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False
    ) as prof:
        fn()
    torch.cuda.synchronize()
    yield {e.key for e in prof.key_averages()}


class DecodeSmallOpsFusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise AssertionError("CUDA is required")
        d = cls.device = torch.device("cuda", torch.cuda.current_device())
        mk = lambda g, r: make_mega_attention(d, g, ratio=r, max_seq_len=_MAX_SEQ)[0]
        cls.flash_csa, cls.flash_hca = mk(FLASH_GEOMETRY, 4), mk(FLASH_GEOMETRY, 128)
        cls.flash_swa, cls.pro_csa = mk(FLASH_GEOMETRY, 0), mk(PRO_GEOMETRY, 4)
        cls.pro_swa = mk(PRO_GEOMETRY, 0)

    def _assert_qkv_close(self, got: DecodeQKV, ref: DecodeQKV) -> None:
        _u.close(got.q, ref.q, atol=2e-2, rtol=2e-2)
        _u.close(got.kv, ref.kv, atol=2e-2, rtol=2e-2)
        _u.close(got.freqs_cis, ref.freqs_cis, atol=0.0, rtol=0.0)
        if ref.qr is None:
            self.assertIsNone(got.qr)
        else:
            _u.close(got.qr, ref.qr, atol=2e-2, rtol=2e-2)

    def _assert_qkv_matches(self, attn: AttentionFP8, bsz: int, q_len: int, **kw):
        torch.manual_seed(1000 + bsz * 13 + q_len * 7 + int(attn.compress_ratio))
        x = torch.randn(
            bsz, q_len, attn.dim, dtype=torch.bfloat16, device=self.device
        ).mul_(0.25)
        pos = torch.randint(
            0, _MAX_SEQ, (bsz * q_len,), dtype=torch.int32, device=self.device
        )
        ref, got = _unfused_qkv_ref(attn, x, pos, **kw), decode_compute_qkv(
            attn, x, pos, **kw
        )
        self.assertEqual(
            (tuple(got.q.shape), tuple(got.kv.shape)),
            (tuple(ref.q.shape), tuple(ref.kv.shape)),
        )
        self.assertTrue(
            got.q.is_contiguous()
            and got.kv.is_contiguous()
            and got.freqs_cis.is_contiguous()
        )
        self._assert_qkv_close(got, ref)

    @torch.inference_mode()
    def test_compute_qkv_parity_edge_cases_and_guards(self) -> None:
        dev = self.device
        for attn, bs, ql in (
            (self.flash_csa, 1, 1),
            (self.flash_csa, 128, 1),
            (self.flash_hca, 64, 1),
            (self.flash_swa, 16, 1),
            (self.flash_csa, 16, 4),
            (self.flash_swa, 32, 4),
            (self.pro_csa, 32, 1),
            (self.pro_swa, 16, 4),
        ):
            self._assert_qkv_matches(attn, bs, ql)
        self._assert_qkv_matches(
            self.flash_swa, 16, 1, return_freqs_cis=False, return_qr=True
        )
        self._assert_qkv_matches(
            self.flash_csa, 8, 4, return_freqs_cis=False, return_qr=False
        )

        x = torch.randn(
            4, 1, self.flash_csa.dim, dtype=torch.bfloat16, device=dev
        ).mul_(0.2)
        pos_s = _u.i32([17, 999, 1024, 0, 5, 3, 2048, 7], dev)[::2]
        ref = _unfused_qkv_ref(self.flash_csa, x, pos_s)
        for p in (pos_s, pos_s.long()):
            got = decode_compute_qkv(self.flash_csa, x, p, return_freqs_cis=True)
            _u.close(got.freqs_cis, ref.freqs_cis, rtol=0.0, atol=0.0)
            self.assertTrue(got.freqs_cis.is_contiguous())
        got0 = decode_compute_qkv(
            self.flash_swa,
            torch.empty(0, 1, self.flash_swa.dim, dtype=torch.bfloat16, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
        )
        self.assertEqual(
            (tuple(got0.q.shape), tuple(got0.freqs_cis.shape)),
            ((0, 1, self.flash_swa.n_heads, HEAD_DIM), (0, ROPE_DIM // 2)),
        )

        attn = make_mega_attention(dev, FLASH_GEOMETRY, ratio=4, max_seq_len=_MAX_SEQ)[
            0
        ]
        x8 = torch.randn(8, 1, attn.dim, dtype=torch.bfloat16, device=dev).mul_(0.2)
        pos8 = torch.arange(8, dtype=torch.int32, device=dev)
        cnt = {"wq_a": 0, "wkv": 0, "lin": 0, "norm": 0}
        bump = lambda k, fn: (
            lambda *a, **kw: (cnt.__setitem__(k, cnt[k] + 1) or fn(*a, **kw))
        )
        with (
            patch.object(
                attn.wq_a,
                "quantize_input",
                side_effect=bump("wq_a", attn.wq_a.quantize_input),
            ),
            patch.object(
                attn.wkv,
                "quantize_input",
                side_effect=bump("wkv", attn.wkv.quantize_input),
            ),
        ):
            decode_compute_qkv(attn, x8, pos8)
        with (
            patch.object(attn, "allow_fused_qkv", False),
            patch.object(
                attn,
                "_lin",
                side_effect=bump(
                    "lin", lambda l, i, out=None: AttentionFP8._lin(attn, l, i, out=out)
                ),
            ),
        ):
            decode_compute_qkv(attn, x8, pos8)
        with (
            patch.object(attn, "allow_fused_qkv", False),
            patch.object(
                attn,
                "_rmsnorm_weighted",
                side_effect=bump(
                    "norm", lambda i, w: AttentionFP8._rmsnorm_weighted(attn, i, w)
                ),
            ),
        ):
            decode_compute_qkv(attn, x8, pos8)
        self.assertEqual(
            (cnt["wq_a"], cnt["wkv"], cnt["lin"], cnt["norm"]), (1, 0, 3, 1)
        )

    @torch.inference_mode()
    def test_compute_qkv_cuda_graph_audit_and_replay_parity(self) -> None:
        for attn, bs, ql in (
            (self.flash_csa, 32, 1),
            (self.flash_csa, 8, 4),
            (self.flash_swa, 32, 1),
        ):
            x = torch.randn(
                bs, ql, attn.dim, dtype=torch.bfloat16, device=self.device
            ).mul_(0.2)
            pos = torch.randint(
                0, 1024, (bs * ql,), dtype=torch.int32, device=self.device
            )
            with _capture_cpu_ops(lambda: decode_compute_qkv(attn, x, pos)) as ops:
                self.assertNotIn("aten::index_select", ops)
            _, _, rn = _u.capture_cuda_graph(lambda: _unfused_qkv_ref(attn, x, pos))
            g, out, nodes = _u.capture_cuda_graph(
                lambda: decode_compute_qkv(attn, x, pos)
            )
            self.assertTrue(
                (nodes["memset"], nodes["memcpy"]) == (0, 0)
                and nodes["kernel"] < rn["kernel"]
            )
            nx = torch.randn_like(x).mul_(0.3)
            np = torch.randint(
                1024, 3000, (bs * ql,), dtype=torch.int32, device=self.device
            )
            x.copy_(nx)
            pos.copy_(np)
            g.replay()
            torch.cuda.synchronize()
            self._assert_qkv_close(out, _unfused_qkv_ref(attn, nx, np))

    @torch.inference_mode()
    def test_indexer_decode_op_parity_and_cuda_graph(self) -> None:
        dev = self.device
        h, d, k, bkv, scale = (
            INDEX_HEADS,
            INDEX_HEAD_DIM,
            512,
            64,
            1.0 / (INDEX_HEAD_DIM**0.5),
        )
        bf = lambda *s, sc=0.2: torch.randn(*s, dtype=torch.bfloat16, device=dev).mul_(
            sc
        )
        iou = lambda a, b: min(
            len(
                (ga := {int(v) for v in a[i, s].tolist() if int(v) >= 0})
                & (gb := {int(v) for v in b[i, s].tolist() if int(v) >= 0})
            )
            / max(len(ga | gb), 1)
            for i in range(a.shape[0])
            for s in range(a.shape[1])
        )

        for bs, ql, tmax in ((1, 1, 700), (64, 1, 700), (16, 4, 600)):
            torch.manual_seed(4000 + bs * 17 + ql * 3 + tmax)
            q, kv, w = (
                bf(bs, ql, h, d),
                bf(bs, tmax, d),
                bf(bs, ql, h, sc=0.5).abs().add_(0.2),
            )
            q[..., :4].add_(0.25)
            kv[:, :k, :4].add_(0.5)
            lens = torch.randint(
                max(k + 8, tmax // 2), tmax + 1, (bs,), dtype=torch.int32, device=dev
            )
            bufs = _make_paged_indexer_buffers(bs, tmax, bkv, dev)
            of = torch.full((bs, ql, k), -9, dtype=torch.int32, device=dev)
            or_ = torch.full((bs, ql, k), -9, dtype=torch.int32, device=dev)
            _fp8_indexer_step(q, kv, w, lens, scale, k, bkv, bufs, of)
            _pytorch_indexer_ref(q, kv, w, lens, scale, k, or_)
            self.assertTrue(
                all((of[b] < int(lens[b])).all() for b in range(bs))
                and iou(of, or_) >= 0.95
            )

        osr = torch.full((2, 4, k), -7, dtype=torch.int32, device=dev)
        osf = torch.full((2, 4, k), -7, dtype=torch.int32, device=dev)
        args_s = (
            bf(2, 4, h, d, sc=0.1),
            bf(2, 120, d, sc=0.1),
            bf(2, 4, h, sc=0.2),
            _u.i32([120, 80], dev),
        )
        _pytorch_indexer_ref(*args_s, scale, k, osr)
        _fp8_indexer_step(
            *args_s, scale, k, bkv, _make_paged_indexer_buffers(2, 120, bkv, dev), osf
        )
        for o in (osr, osf):
            self.assertTrue(
                (o[:, :, 120:] == -1).all().item() and (o[1, :, 80:] == -1).all().item()
            )
        for b, lim in ((0, 120), (1, 80)):
            for s in range(4):
                self.assertEqual(
                    {int(v) for v in osf[b, s].tolist() if int(v) >= 0}, set(range(lim))
                )

        ost = torch.empty((4, 1, k), dtype=torch.int32, device=dev)
        _fp8_indexer_step(
            bf(4, 1, h, d),
            bf(4, 700, d),
            bf(4, 1, h, sc=0.5),
            _u.i64([600, 620, 640, 660, 700, 700, 700, 700], dev)[::2],
            scale,
            k,
            bkv,
            _make_paged_indexer_buffers(4, 700, bkv, dev),
            ost,
        )
        self.assertTrue((ost >= 0).all().item())

        for bs, ql in ((32, 1), (8, 4)):
            q, kv, w = (
                bf(bs, ql, h, d),
                bf(bs, 700, d),
                bf(bs, ql, h, sc=0.5).abs().add_(0.2),
            )
            q[..., :4].add_(0.25)
            kv[:, :k, :4].add_(0.5)
            lens = torch.full((bs,), 680, dtype=torch.int32, device=dev)
            of, gbufs = torch.empty(
                (bs, ql, k), dtype=torch.int32, device=dev
            ), _make_paged_indexer_buffers(bs, 700, bkv, dev)
            g, _, _ = _u.capture_cuda_graph(
                lambda: _fp8_indexer_step(q, kv, w, lens, scale, k, bkv, gbufs, of)
            )
            nq, nkv = bf(bs, ql, h, d, sc=0.3), bf(bs, 700, d, sc=0.3)
            nq[..., :4].add_(0.25)
            nkv[:, :k, :4].add_(0.5)
            q.copy_(nq)
            kv.copy_(nkv)
            w.copy_(bf(bs, ql, h, sc=0.5).abs().add_(0.2))
            lens.fill_(550)
            g.replay()
            torch.cuda.synchronize()
            exp = torch.empty_like(of)
            _pytorch_indexer_ref(q, kv, w, lens, scale, k, exp)
            self.assertTrue(((of >= 0) & (of < 550)).all() and iou(of, exp) >= 0.95)

    @torch.inference_mode()
    def test_output_proj_and_runtime_smallops(self) -> None:
        dev, swa = self.device, self.flash_swa
        with patch(
            "rtp_llm.models_py.modules.dsv4.fp8.decode.output_proj.dequantize_fp8_weight",
            side_effect=AssertionError("skip"),
        ):
            out0 = decode_output_proj(
                swa,
                torch.empty(
                    0, 1, swa.n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
                ),
                torch.empty(0, ROPE_DIM // 2, dtype=torch.complex64, device=dev),
                bsz=0,
                q_len=1,
            )
        self.assertEqual((tuple(out0.shape), out0.device), ((0, 1, swa.dim), dev))
        wo_a = (
            dequantize_fp8_weight(swa.wo_a_w, swa.wo_a_s)
            .to(torch.bfloat16)
            .view(swa.n_groups, swa.o_lora_rank, -1)
        )
        for bs, ql in ((1, 1), (32, 1), (8, 4)):
            o = torch.randn(
                bs, ql, swa.n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
            ).mul_(0.1)
            freqs = swa.freqs_cis.index_select(
                0, torch.randint(0, 512, (bs * ql,), dtype=torch.int64, device=dev)
            )
            got = decode_output_proj(swa, o.clone(), freqs, bsz=bs, q_len=ql)
            ref_o = o.clone()
            rb = ref_o[..., -ROPE_DIM:].reshape(bs * ql, 1, swa.n_heads, ROPE_DIM)
            apply_rotary_emb_batched(rb, freqs, inverse=True)
            ref_o[..., -ROPE_DIM:] = rb.reshape(bs, ql, swa.n_heads, ROPE_DIM)
            ref = swa._lin(
                swa.wo_b,
                torch.einsum(
                    "bsgd,grd->bsgr", ref_o.reshape(bs, ql, swa.n_groups, -1), wo_a
                ).flatten(2),
            )
            self.assertTrue(
                tuple(got.shape) == (bs, ql, swa.dim)
                and torch.isfinite(got).all().item()
                and calc_diff(got.float(), ref.float()) < 5e-3
            )

        MegaCSARuntime._DEVICE_SM_COUNTS.clear()
        orig, calls = torch.cuda.get_device_properties, 0

        def count_props(d):
            nonlocal calls
            calls += 1
            return orig(d)

        with patch.object(torch.cuda, "get_device_properties", side_effect=count_props):
            splits = [MegaCSARuntime.num_hc_splits(b, dev) for b in (1, 32, 128)]
        self.assertTrue(calls == 1 and all(s >= 1 for s in splits))


if __name__ == "__main__":
    unittest.main()
