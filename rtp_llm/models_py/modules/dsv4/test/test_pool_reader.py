"""Per-iteration pool reader unit tests."""

import unittest
from unittest.mock import patch

import dsv4_test_utils as _u
import torch

_DEQUANT_CALLS: list = []
CP = _u.load_cp_module(async_identity=True, dequant_calls=_DEQUANT_CALLS)
PR = _u.load_dsv4_module("fp8/_pool_reader.py", "_dsv4_pool_reader_for_test_5b3")


def _rank_major_payload(per_req, cp_sz, bsz, tot_loc, d_dim):
    g = torch.zeros((cp_sz * tot_loc, PR.ENTRY_BYTES), dtype=torch.uint8)
    offs = [0]
    for ln in PR.cp_padded_local_kv_lens(per_req, cp_sz, bsz).tolist():
        offs.append(offs[-1] + int(ln))
    for rid, rlen in enumerate(per_req.tolist()):
        for tok in range(int(rlen)):
            bidx, tib = divmod(tok, bsz)
            row = (bidx % cp_sz) * tot_loc + offs[rid] + (bidx // cp_sz) * bsz + tib
            tag = rid * 40 + tok + 1
            g[row, :d_dim] = torch.arange(tag, tag + d_dim, dtype=torch.uint8)
    return g


def _mk_reader(cp_sz, per, bs, tot_loc, *, rank=0, obs=None, seq_tot=None):
    ridx = CP.build_kv_allgather_restore_indices(per, cp_sz, obs or bs, per.device)
    cfg = PR.CPShardConfig(
        _u.make_fake_cp_ctx(cp_sz, rank),
        per,
        ridx,
        bs,
        tot_loc,
        owner_block_size=obs,
        seq_lens_total=seq_tot,
    )
    return PR.CPShardedPoolReader(cfg)


def _fill(rdr, out, kc, sl, bt, bs, off=0, gl=None, **kw):
    return rdr.fill(
        out=out,
        k_cache=kc,
        seq_lens=sl,
        gather_lens=gl,
        block_table=bt,
        block_size=bs,
        offset=off,
        **kw,
    )


class PoolReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        _DEQUANT_CALLS.clear()

    def test_pack_scatter_local_and_cp_sharded_fill(self) -> None:
        z, eb = torch.zeros, PR.ENTRY_BYTES
        self.assertTrue(
            _u.eq(
                PR.cp_padded_local_kv_lens(
                    torch.tensor([16, 17, 0]), cp_size=2, block_size=4
                ),
                torch.tensor([8, 12, 0]),
            )
        )
        padded = z((3, 5, 2))
        padded[0, 0], padded[0, 1], padded[1, 0] = (
            torch.tensor([1.0, 2.0]),
            torch.tensor([3.0, 4.0]),
            torch.tensor([5.0, 6.0]),
        )
        flat = PR._pack_padded_to_flat(padded, torch.tensor([2, 1, 0]), total=3, D=2)
        self.assertTrue(
            flat.shape == (3, 2)
            and _u.eq(flat[0], torch.tensor([1.0, 2.0]))
            and _u.eq(flat[2], torch.tensor([5.0, 6.0]))
        )
        self.assertEqual(
            PR._pack_padded_to_flat(
                z((1, 0, 2)), torch.tensor([0]), total=0, D=2
            ).shape,
            (0, 2),
        )

        out, res = torch.full((2, 6, 3), -1.0), torch.arange(
            15, dtype=torch.float32
        ).reshape(5, 3)
        PR._scatter_flat_to_workspace(res, out, torch.tensor([3, 2]), offset=1)
        m1 = torch.full((3,), -1.0)
        self.assertTrue(
            _u.eq(out[0, 1:4], res[0:3])
            and _u.eq(out[1, 1:3], res[3:5])
            and _u.eq(out[0, 0], m1)
            and _u.eq(out[0, 4], m1)
        )

        _fill(
            PR.LocalPoolReader(),
            z((1, 4, 2)),
            z((4, 4, 2)),
            torch.tensor([4]),
            z((1, 1), dtype=torch.int32),
            4,
        )
        self.assertEqual(len(_DEQUANT_CALLS), 1)
        per1, out1 = _u.i64([8]), torch.full((1, 8, 2), -1.0)
        with patch.object(PR, "all_gather", side_effect=lambda t, group=None: t):
            _fill(
                _mk_reader(1, per1, 4, 8),
                out1,
                z((4, 4, 2)),
                torch.tensor([8]),
                z((1, 2), dtype=torch.int32),
                4,
            )
        self.assertTrue(_u.eq(out1, z((1, 8, 2))) and len(_DEQUANT_CALLS) == 2)

        per2, d_dim = _u.i64([5, 9]), 3
        for pbs, obs in ((4, None), (2, 4)):
            _DEQUANT_CALLS.clear()
            eo = obs or pbs
            ll = PR.cp_padded_local_kv_lens(per2, 2, eo)
            tl = int(ll.sum().item())
            g, out2 = _rank_major_payload(per2, 2, eo, tl, d_dim), torch.full(
                (2, 11, d_dim), -1.0
            )
            btc = (
                int((ll.max().item() + pbs - 1) // pbs) if obs else int(ll.max().item())
            )
            ag = lambda loc, group=None, _g=g, _tl=tl: (
                (_ for _ in ()).throw(AssertionError())
                if loc.shape != (_tl, eb)
                else _g
            )
            with patch.object(PR, "all_gather", side_effect=ag):
                _fill(
                    _mk_reader(2, per2, pbs, tl, obs=obs),
                    out2,
                    z((8, pbs, eb), dtype=torch.uint8),
                    per2.to(torch.int32),
                    z((2, btc), dtype=torch.int32),
                    pbs,
                    off=1,
                )
            for rid, rlen in enumerate(per2.tolist()):
                for tok in range(int(rlen)):
                    tag = rid * 40 + tok + 1
                    self.assertTrue(
                        _u.eq(
                            out2[rid, 1 + tok],
                            torch.arange(tag, tag + d_dim, dtype=torch.float32),
                        )
                    )
                if not obs:
                    n1 = torch.full((d_dim,), -1.0)
                    self.assertTrue(
                        _u.eq(out2[rid, 0], n1) and _u.eq(out2[rid, 1 + int(rlen)], n1)
                    )
            self.assertEqual(_DEQUANT_CALLS[0]["block_size"], pbs)
            if obs:
                self.assertTrue(
                    _u.eq(
                        _DEQUANT_CALLS[0]["seq_lens"],
                        CP.cp_actual_owned_kv_lens(per2, 2, eo, 0).to(torch.int32),
                    )
                )

        rf = PR.CPShardedPoolReader(
            PR.CPShardConfig(
                _u.make_fake_cp_ctx(1, 0), _u.i64([2]), _u.i64([1, 0]), 2, 2
            )
        )
        of, calls, gf = (
            torch.full((1, 4, 2), -1.0),
            [],
            torch.tensor([[10.0, 11.0], [20.0, 21.0]]),
        )
        with patch.object(
            PR, "all_gather", side_effect=lambda t, group=None: (calls.append(t), gf)[1]
        ):
            _fill(
                rf,
                of,
                z((2, 2, 2)),
                torch.tensor([2]),
                z((1, 1), dtype=torch.int32),
                2,
                off=1,
            )
        self.assertTrue(
            len(calls) == 1
            and _u.eq(of[0, 1], torch.tensor([20.0, 21.0]))
            and _u.eq(of[0, 2], torch.tensor([10.0, 11.0]))
        )

        work, e0 = _u.CountingWork(), torch.empty(0)
        h = PR.CPShardedPoolReadHandle(e0, e0, work, None, None, None, e0, e0, 0)
        rf._wait_fill_work_once(h)
        rf._wait_fill_work_once(h)
        self.assertEqual((work.wait_calls, h.work_waited), (1, True))
        r_val = _mk_reader(2, per1, 4, 4)
        for gl, bsz, exc in (
            (_u.i32([4]), 4, NotImplementedError),
            (None, 8, ValueError),
        ):
            with self.assertRaises(exc):
                _fill(
                    r_val,
                    z((1, 8, 2)),
                    z((4, 4, 2)),
                    _u.i32([8]),
                    z((1, 1), dtype=torch.int32),
                    bsz,
                    gl=gl,
                )

    def test_cp_sharded_fill_and_async_ragged_2d_workspace(self) -> None:
        from rtp_llm.models_py.distributed import collective_torch

        dev, eb = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            PR.ENTRY_BYTES,
        )
        per = _u.i64([3, 1], dev)
        reader, cu_dst = _mk_reader(2, per, 2, 4, seq_tot=4), _u.i32([1, 6], dev)
        kc = torch.randint(0, 100, (4, 2, eb), dtype=torch.uint8, device=dev)
        kc[..., :448] &= 0x3F
        kc[..., 576:] = 127
        gat = torch.randint(0, 64, (8, eb), dtype=torch.uint8, device=dev)
        gat[..., 576:] = 127
        fl = lambda *, k_cache, block_table, block_size, device: torch.zeros(
            (4, eb), dtype=torch.uint8, device=device
        )
        fkw = dict(
            k_cache=kc,
            seq_lens=per.to(torch.int32),
            gather_lens=None,
            block_table=_u.i32([[0, 1], [2, 0]], dev),
            block_size=2,
            offset=0,
        )
        o3 = torch.full((2, 4, 512), -9.0, dtype=torch.bfloat16, device=dev)
        o2 = torch.full((8, 512), -9.0, dtype=torch.bfloat16, device=dev)
        with patch.object(reader, "_build_local_flat", side_effect=fl), patch.object(
            PR, "all_gather", side_effect=lambda t, group=None: gat
        ):
            reader.fill(out=o3, **fkw)
            reader.fill(out=o2, cu_dst_offsets=cu_dst, max_tokens_hint=3, **fkw)
        chk = lambda got: self.assertTrue(
            _u.eq(got[1:4].view(torch.int16), o3[0, :3].view(torch.int16))
            and _u.eq(got[6:7].view(torch.int16), o3[1, :1].view(torch.int16))
            and torch.all(got[4:6] == -9.0)
        )
        chk(o2)
        self.assertTrue(torch.all(o2[0:1] == -9.0) and torch.all(o2[7:8] == -9.0))
        if dev.type == "cuda":
            ofb, oa, fw = (
                torch.full_like(o2, -9.0),
                torch.full_like(o2, -9.0),
                _u.CountingWork(),
            )
            with patch.object(
                PR,
                "try_restore_dequantize_scatter_packed_k_cache_flat",
                return_value=False,
            ), patch.object(reader, "_build_local_flat", side_effect=fl), patch.object(
                PR, "all_gather", side_effect=lambda t, group=None: gat
            ):
                reader.fill(out=ofb, cu_dst_offsets=cu_dst, **fkw)
            chk(ofb)
            ag_fn = lambda dst, src, group=None, async_op=False: (dst.copy_(gat), fw)[1]
            with patch.object(
                reader, "_build_local_flat", side_effect=fl
            ), patch.object(
                collective_torch, "_get_group", lambda g: object(), create=True
            ), _u.patch_attrs(
                torch.distributed,
                [
                    ("get_world_size", lambda g=None: 2),
                    ("is_initialized", lambda: True),
                    ("all_gather_into_tensor", ag_fn),
                ],
            ):
                h = reader.start_fill_async(
                    out=oa, stream=torch.cuda.Stream(), cu_dst_offsets=cu_dst, **fkw
                )
                self.assertTrue(h is not None and h.cu_dst_offsets is cu_dst)
                reader.prepare_fill_async(h, stream=torch.cuda.Stream())
                reader.wait_fill_async(h)
            chk(oa)


if __name__ == "__main__":
    unittest.main()
