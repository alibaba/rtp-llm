"""Exact-equivalence tests for fused DSV4 CP metadata builders."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dsv4_test_utils as _u
import torch

from rtp_llm.models_py.modules.dsv4 import _cp_metadata_triton as _cm
from rtp_llm.models_py.modules.dsv4.cp import (
    build_cp_context,
    build_kv_allgather_restore_indices,
    cp_padded_local_kv_len,
)


class _CountingKernel:
    def __init__(self, kernel, launches: list):
        self._kernel, self._launches = kernel, launches

    def __getitem__(self, grid):
        self._launches.append(grid)
        return self._kernel[grid]


def _restore_ref(lengths: list[int], cp_size: int, bs: int) -> list[int]:
    ll = [((ln + cp_size * bs - 1) // (cp_size * bs)) * bs for ln in lengths]
    tot, off, exp = sum(ll), 0, []
    for ln, llen in zip(lengths, ll):
        for pos in range(ln):
            bidx, tib = divmod(pos, bs)
            exp.append((bidx % cp_size) * tot + off + (bidx // cp_size) * bs + tib)
        off += llen
    return exp


def _cp_fwd_ref(inp: dict) -> tuple[torch.Tensor, ...]:
    ls, chks = inp["lengths"].cpu().tolist(), inp["chunks"].cpu().tolist()
    pfxs = inp["prefixes"].cpu().tolist()
    pad, res, shuf = inp["padding"], inp["restore"], inp["shuffle"].long()
    rel_p, glob_p, req_p, p_off, l_off = [], [], [], 0, 0
    for rid, (ln, chk, pfx) in enumerate(zip(ls, chks, pfxs)):
        sh = shuf[l_off : l_off + chk]
        rel_p.append(sh + p_off)
        glob_p.append(sh.clamp_max(max(ln - 1, 0)) + pfx)
        req_p.append(torch.full((chk,), rid, dtype=torch.int32, device="cuda"))
        p_off, l_off = p_off + chk * int(inp["cp_size"]), l_off + chk
    rel = torch.cat(rel_p)
    z = torch.zeros(1, dtype=torch.int32, device="cuda")
    cu = torch.cat([z, inp["lengths"].cumsum(0).to(torch.int32)])
    return (
        rel,
        torch.cat(glob_p),
        torch.cat(req_p),
        pad[rel] != 0,
        res[pad != 0].long(),
        cu,
        inp["prefixes"].long(),
    )


def _fwd(inp, cp_size, cp_rank):
    return _cm.try_build_cp_forward_metadata(
        inp["lengths"],
        inp["chunks"],
        inp["prefixes"],
        inp["padding"],
        inp["restore"],
        inp["shuffle"],
        cp_size=cp_size,
        cp_rank=cp_rank,
        chunk_length=inp["chunk_length"],
        seq_len_full=inp["seq_len_full"],
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CPMetadataTritonTest(unittest.TestCase):
    def _assert_fwd_eq(self, act, exp) -> None:
        self.assertEqual(len(act), len(exp))
        for a, e in zip(act, exp):
            _u.close(a, e, rtol=0, atol=0)
            self.assertTrue(a.dtype == e.dtype and a.is_contiguous())

    def test_hot_path_single_kernel_and_build_cp_context_b64(self):
        inp = _u.make_cp_forward_inputs(
            [16385, 8193, 4097, 1025], [0, 16384, 32768, 49152], 4, 2
        )
        run = lambda: _fwd(inp, 4, 2)
        for _ in range(2):
            self.assertIsNotNone(run())
        torch.cuda.synchronize()
        launches = []
        with patch.object(
            _cm,
            "_cp_forward_metadata_kernel",
            _CountingKernel(_cm._cp_forward_metadata_kernel, launches),
        ):
            act = run()
        torch.cuda.synchronize()
        self._assert_fwd_eq(act, _cp_fwd_ref(inp))
        self.assertEqual(len(launches), 1)

        ls, pfxs = _u.random_varlen_case(64, seed=2026082264)
        i64_in = _u.make_cp_forward_inputs(ls, pfxs, 4, 3)
        cp_info = SimpleNamespace(
            prefill_qkv_padding_mask=i64_in["padding"],
            prefill_qkv_restore_indice=i64_in["restore"],
            prefill_actual_input_lengths_cpu=_u.i32(ls),
            prefill_cp_chunk_lengths=i64_in["chunks"],
            prefill_shuffle_indices=i64_in["shuffle"],
        )
        t_fn = lambda c: (
            c.relative_positions,
            c.global_positions,
            c.req_id_per_token,
            c.prefix_lengths,
            c.local_is_real,
            c.unpad_restore,
            c.input_lengths_global,
            c.cu_seqlens_global,
        )
        s_fn = lambda c: (
            c.cp_size,
            c.cp_rank,
            c.chunk_length,
            c.padded_seq_len,
            c.seq_len_full,
            c.prefix_length,
            c.seq_len_total,
            c.chunk_lengths_per_req,
            c.kv_cache_sharded,
            c.input_lengths_global_host,
            c.prefix_lengths_host,
        )
        for sharded in (False, True):
            kw = dict(
                cp_info=cp_info,
                cp_size=4,
                cp_rank=3,
                chunk_length=i64_in["chunk_length"],
                device=torch.device("cuda"),
                position_offset=i64_in["prefixes"],
                position_offset_host=_u.i32(pfxs),
                chunk_lengths_device=i64_in["chunks"],
                kv_cache_sharded=sharded,
            )
            with patch.object(
                _cm, "try_build_cp_forward_metadata", return_value=None
            ) as fb:
                exp = build_cp_context(**kw)
            fb.assert_called_once()
            for _ in range(2):
                build_cp_context(**kw)
            torch.cuda.synchronize()
            ls64 = []
            with patch.object(
                _cm,
                "_cp_forward_metadata_kernel",
                _CountingKernel(_cm._cp_forward_metadata_kernel, ls64),
            ):
                act = build_cp_context(**kw)
            torch.cuda.synchronize()
            for a, e in zip(t_fn(act), t_fn(exp)):
                _u.close(a, e, rtol=0, atol=0)
            self.assertEqual((s_fn(act), len(ls64)), (s_fn(exp), 1))

    def test_restore_indices_full_positions_and_integrated_builder(self):
        b32_l, _ = _u.random_varlen_case(32, 2026082232)
        b64_l, _ = _u.random_varlen_case(64, 2026082264)
        for lh, csz, bs in (
            ([1], 2, 1),
            ([8, 0, 4], 2, 4),
            ([0, 9, 33], 4, 8),
            ([1, 2, 3, 31], 4, 2),
            (b32_l, 4, 4),
            (b64_l, 4, 4),
        ):
            tloc = sum(((ln + csz * bs - 1) // (csz * bs)) * bs for ln in lh)
            act = _cm.try_build_cp_restore_indices(
                _u.i64(lh, "cuda"),
                cp_size=csz,
                owner_block_size=bs,
                total_tokens=sum(lh),
                total_local_kv=tloc,
            )
            _u.close(act, _u.i64(_restore_ref(lh, csz, bs), "cuda"), rtol=0, atol=0)
            self.assertTrue(act.dtype == torch.int64 and act.is_contiguous())

        for lh, ph in (
            ([17], [123]),
            ([8, 0, 14], [10, 40, 100]),
            ([1, 2, 3, 31], [0, 5, 20, 1000]),
            _u.random_varlen_case(64, 2026082264),
        ):
            pos, rids = _cm.try_build_cp_full_prefill_positions(
                _u.i64(lh, "cuda"), _u.i64(ph, "cuda"), total_tokens=sum(lh)
            )
            _u.close(
                pos,
                _u.i64(
                    [p for pfx, ln in zip(ph, lh) for p in range(pfx, pfx + ln)], "cuda"
                ),
                rtol=0,
                atol=0,
            )
            _u.close(
                rids,
                _u.i64([ri for ri, ln in enumerate(lh) for _ in range(ln)], "cuda"),
                rtol=0,
                atol=0,
            )

        self.assertIsNone(
            _cm.try_build_cp_restore_indices(
                torch.ones(65, dtype=torch.int64, device="cuda"),
                cp_size=2,
                owner_block_size=4,
                total_tokens=65,
                total_local_kv=260,
            )
        )
        lh = [16384, 8192, 0, 4096]
        kw = dict(
            per_req_total_kv_lens=_u.i64(lh, "cuda"),
            cp_size=4,
            block_size=4,
            device=torch.device("cuda"),
            total_kv_len=sum(lh),
            total_local_kv=sum(cp_padded_local_kv_len(ln, 4, 4) for ln in lh),
        )
        with patch.object(_cm, "try_build_cp_restore_indices", return_value=None) as fb:
            exp = build_kv_allgather_restore_indices(**kw)
        fb.assert_called_once()
        for _ in range(2):
            build_kv_allgather_restore_indices(**kw)
        torch.cuda.synchronize()
        lr = []
        with patch.object(
            _cm,
            "_cp_restore_varlen_kernel",
            _CountingKernel(_cm._cp_restore_varlen_kernel, lr),
        ):
            act = build_kv_allgather_restore_indices(**kw)
        torch.cuda.synchronize()
        _u.close(act, exp, rtol=0, atol=0)
        self.assertEqual(len(lr), 1)


if __name__ == "__main__":
    unittest.main()
