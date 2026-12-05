"""Two-rank distributed NCCL parity test for CP all_gather coalescing."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import dsv4_test_utils as _u
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.profiler import ProfilerActivity, profile

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.utils.memory import dispose_tensor

try:
    from rtp_llm.models_py.distributed.collective_torch import (
        acquire_grow_only_buffer,
        acquire_grow_only_u8_holder,
        all_gather_into,
        clear_grow_only_buffers,
    )
except (ImportError, AttributeError):
    acquire_grow_only_buffer = acquire_grow_only_u8_holder = None
    all_gather_into = clear_grow_only_buffers = None

_WORLD_SIZE = 2


def _assert_seq_eq(rank: int, label: str, got_seq, ref_seq, check_shape=False):
    for i, (g, r) in enumerate(zip(got_seq, ref_seq)):
        if g.dtype != r.dtype or (check_shape and g.shape != r.shape):
            raise AssertionError(f"rank {rank} {label} meta idx={i}")
        gv = g.view(torch.uint8) if g.dtype == torch.float8_e4m3fn else g
        rv = r.view(torch.uint8) if r.dtype == torch.float8_e4m3fn else r
        if not _u.eq(gv, rv):
            raise AssertionError(f"rank {rank} {label} mismatch idx={i}")


def _make_cp_ctx(rank: int, dev: torch.device, per_req, prefix_mode: bool):
    if prefix_mode:
        chk = [((per_req[0] + 2 * _WORLD_SIZE - 1) // (2 * _WORLD_SIZE)) * 2]
        plen = _WORLD_SIZE * chk[0]
        mask = torch.zeros((plen,), dtype=torch.int32)
        mask[: per_req[0]] = 1
        res, chunks_t, clen = torch.arange(plen, dtype=torch.int32), _u.i32(chk), chk[0]
    else:
        fi = _u.make_cp_forward_inputs(
            list(per_req), [0] * len(per_req), 2, rank, "cpu"
        )
        mask, res, chunks_t = fi["padding"], fi["restore"], fi["chunks"]
        clen = int(fi["chunk_length"])
    info = SimpleNamespace(
        prefill_qkv_padding_mask=mask,
        prefill_qkv_restore_indice=res,
        prefill_actual_input_lengths_cpu=_u.i32(per_req),
        prefill_cp_chunk_lengths=chunks_t,
        prefill_shuffle_indices=None,
    )
    return _cp.build_cp_context(info, _WORLD_SIZE, rank, chunk_length=clen, device=dev)


def _parity_worker(rank: int, world_size: int, init_file: str) -> None:
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    has_go = (
        acquire_grow_only_buffer is not None
        and acquire_grow_only_u8_holder is not None
        and all_gather_into is not None
    )
    try:
        dist.init_process_group(
            "nccl",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=120),
        )
        collective_torch._group_map.clear()
        collective_torch._group_map[Group.WORLD] = dist.group.WORLD
        pc = SimpleNamespace(
            tp_size=world_size, dp_size=1, pp_size=1, world_size=world_size
        )
        collective_torch._parallelism_config = pc
        collective_torch._initialized = True
        torch.manual_seed(1000 + rank)
        gs, ps = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
        f8 = (
            lambda r, c: torch.randint(-6, 7, (r, c), device=dev)
            .float()
            .to(torch.float8_e4m3fn)
        )
        u8 = lambda r, c: torch.randint(0, 250, (r, c), dtype=torch.uint8, device=dev)
        i8 = lambda r, c: torch.randint(-128, 128, (r, c), dtype=torch.int8, device=dev)
        ag = lambda t, **kw: _cp.cp_all_gather_coalesced(t, group=Group.TP, **kw)
        stg = lambda t, **kw: _cp.start_cp_all_gather_coalesced(
            t, group=Group.TP, async_op=True, stream=gs, allow_col2d=True, **kw
        )

        col_in = (
            torch.randn((16, 512), device=dev),
            torch.randn((16, 2048), device=dev),
            torch.randn((16, 512), dtype=torch.bfloat16, device=dev),
            f8(16, 512),
            i8(16, 512),
        )
        ref_c = tuple(all_gather(t, group=Group.TP) for t in col_in)
        _assert_seq_eq(
            rank, "col2d", ag(col_in, allow_col2d=True, slot_key="ut.col2d"), ref_c
        )
        hc = stg(col_in, slot_key="ut.col2d.async")
        assert hc.layout == ("col2d" if has_go else "passthrough")
        _cp.prepare_cp_all_gather_coalesced(hc, stream=ps)
        _assert_seq_eq(rank, "col2d async", _cp.wait_cp_all_gather_coalesced(hc), ref_c)

        mixed = (
            u8(17, 132),
            u8(31, 584),
            u8(5, 2920),
            torch.randn((11, 17), device=dev),
            u8(3, 7),
            torch.randint(-100, 100, (3, 19), dtype=torch.int32, device=dev),
            torch.empty((0, 132), dtype=torch.uint8, device=dev),
            torch.randn((4, 64), dtype=torch.bfloat16, device=dev),
            torch.randn((2, 8), dtype=torch.complex64, device=dev),
            f8(7, 13),
            i8(9, 11),
        )
        ref_m = tuple(all_gather(t, group=Group.TP) for t in mixed)
        hm = stg(mixed, slot_key="ut.mixed")
        assert hm.layout == ("flat1d" if has_go else "passthrough")
        _cp.prepare_cp_all_gather_coalesced(hm, stream=ps)
        _assert_seq_eq(
            rank, "mixed async", _cp.wait_cp_all_gather_coalesced(hm), ref_m, True
        )
        _assert_seq_eq(
            rank,
            "mixed sync",
            ag(mixed, allow_col2d=False, slot_key="ut.mixed.s"),
            ref_m,
        )

        emp = (
            torch.empty((0, 512), dtype=torch.bfloat16, device=dev),
            torch.empty((0, 132), dtype=torch.uint8, device=dev),
        )
        oea, oeb = ag(emp, slot_key="ut.empty")
        assert oea.shape == (0, 512) and oeb.shape == (0, 132)

        for pfx_m, rl in ((True, (12,)), (False, (7, 11))):
            ctx = _make_cp_ctx(rank, dev, rl, pfx_m)
            kvl = torch.randn((ctx.chunk_length, 512), dtype=torch.bfloat16, device=dev)
            othl = torch.randn((ctx.chunk_length, 1024), device=dev)
            kvr = _cp.cp_all_gather_full_varlen(kvl, ctx)
            othr = _cp.cp_all_gather_full_varlen(othl, ctx)
            kvg, othg = ag((kvl, othl), allow_col2d=True, slot_key="ut.vr")
            kv_got = _cp.cp_restore_from_coalesced(
                kvg, ctx, (512,), own_prefix_view=True
            )
            oth_got = _cp.cp_restore_from_coalesced(
                othg, ctx, (1024,), own_prefix_view=False
            )
            assert _u.eq(kv_got, kvr) and _u.eq(oth_got, othr)
            dispose_tensor(kv_got)
            kvg2, _ = ag((kvl, othl), allow_col2d=True, slot_key="ut.vr")
            assert _u.eq(
                _cp.cp_restore_from_coalesced(kvg2, ctx, (512,), own_prefix_view=True),
                kvr,
            )

        c1 = (
            torch.randn((32, 512), device=dev),
            torch.randn((32, 2048), device=dev),
            torch.randn((32, 512), dtype=torch.bfloat16, device=dev),
            u8(2, 19296),
            u8(2, 19296),
        )
        c2 = (u8(128, 132), u8(128, 584), u8(16, 2920))
        h1, h2 = (torch.randn((32, 1024), device=dev), c1[2], c1[4]), c2[1:]

        def _trace_step(use_c: bool) -> None:
            for n, grps, pfx in ((21, (c1, c2), "csa"), (20, (h1, h2), "hca")):
                for _ in range(n):
                    for gi, g in enumerate(grps):
                        if use_c:
                            ag(g, allow_col2d=False, slot_key=f"tr.{pfx}.{gi}")
                        else:
                            for t in g:
                                all_gather(t, group=Group.TP)
            for _ in range(2):
                if use_c and has_go:
                    dst = acquire_grow_only_buffer(
                        dev, "tr.swa", (world_size * 32, 512), dtype=torch.bfloat16
                    )
                    all_gather_into(dst, c1[2], group=Group.TP)
                else:
                    all_gather(c1[2], group=Group.TP)

        for uc in (True, False, True):
            _trace_step(uc)
        torch.cuda.synchronize(dev)
        dist.barrier()
        profs = []
        for uc in (False, True):
            dist.barrier()
            with profile(activities=[ProfilerActivity.CPU]) as p:
                _trace_step(uc)
                torch.cuda.synchronize(dev)
            profs.append(p)
        cnt = lambda p, s: sum(int(e.count) for e in p.key_averages() if s in e.key)
        bg = cnt(profs[0], "_allgather_base_")
        cg, ce = cnt(profs[1], "_allgather_base_"), cnt(profs[1], "aten::empty")
        ok = (cg * 3 <= bg and ce == 0) if has_go else (cg > 0)
        assert (
            bg > 0 and ok
        ), f"trace r{rank}: base={bg} coal={cg} empty={ce} go={has_go}"
        dist.barrier()
    finally:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()
        if clear_grow_only_buffers is not None:
            clear_grow_only_buffers()
        collective_torch._group_map.clear()
        collective_torch._parallelism_config = None
        collective_torch._initialized = False


class CPCoalescePlanCpuTest(unittest.TestCase):
    def tearDown(self) -> None:
        if clear_grow_only_buffers is not None:
            clear_grow_only_buffers()

    def test_one_byte_fp8_and_int8_preserve_raw_bits_in_col2d_and_flat1d(self) -> None:
        f_vals = (
            [[-0.375, 0.125, -1.5, 448.0, 0.0, 1.75, -0.0625, 3.5]],
            [[2.25, -4.0, 0.25, -16.0, 0.5, -0.125, 1.25, -2.5]],
        )
        i_vals = (
            [[-128, -5, 0, 7, 127, -42, 19, -1]],
            [[64, -99, 12, -1, 0, 88, -7, 126]],
        )
        fp8 = tuple(
            torch.tensor(v, dtype=torch.float32).to(torch.float8_e4m3fn).repeat(2, 2)
            for v in f_vals
        )
        i8 = tuple(torch.tensor(v, dtype=torch.int8).repeat(2, 2) for v in i_vals)
        b = (
            torch.tensor([[True, False] * 8] * 2),
            torch.tensor([[False, True] * 8] * 2),
        )

        def _fake_acq(dev, _k, nb, check_capture=True):
            if nb == 0:
                return torch.empty(0, device=dev, dtype=torch.uint8), None, 0
            buf = torch.empty((int(nb) + 15) & ~15, device=dev, dtype=torch.uint8)
            return buf[:nb], [buf, 1], 1

        for allow_col2d, pfx in ((True, "cpu.col2d"), (False, "cpu.flat1d")):
            emp = (
                () if allow_col2d else (torch.empty((0, 7), dtype=torch.float8_e4m3fn),)
            )
            by_r = ((fp8[0], i8[0], b[0]) + emp, (fp8[1], i8[1], b[1]) + emp)
            p1 = patch.object(
                collective_torch, "_get_group", return_value=object(), create=True
            )
            p2 = patch.object(dist, "get_world_size", return_value=2)
            p3 = patch.object(
                collective_torch,
                "acquire_grow_only_u8_holder",
                side_effect=_fake_acq,
                create=True,
            )
            with p1, p2, p3:
                plans = []
                for r in (0, 1):
                    pl = _cp._build_coalesced_plan(
                        by_r[r],
                        device=torch.device("cpu"),
                        group=Group.TP,
                        allow_col2d=allow_col2d,
                        slot_key=f"{pfx}.r{r}",
                    )
                    self.assertEqual(pl.layout, "col2d" if allow_col2d else "flat1d")
                    for idx, dst, is_c in pl.send_pairs:
                        dst.copy_(
                            torch.view_as_real(by_r[r][idx]) if is_c else by_r[r][idx]
                        )
                    plans.append(pl)
                cat_s = torch.cat if allow_col2d else torch.stack
                plans[0].recv_buf.copy_(cat_s([p.send_buf for p in plans], dim=0))
                for dst2, src2 in plans[0].unpack_pairs:
                    dst2.copy_(src2)
                for idx, out in enumerate(plans[0].outputs):
                    ref = torch.cat([by_r[0][idx], by_r[1][idx]], dim=0)
                    self.assertEqual((out.dtype, out.shape), (ref.dtype, ref.shape))
                    chk = (
                        _u.eq(out.view(torch.uint8), ref.view(torch.uint8))
                        if out.dtype == torch.float8_e4m3fn
                        else _u.eq(out, ref)
                    )
                    self.assertTrue(chk)


class CPCoalesceDistributedTest(unittest.TestCase):
    def test_two_rank_coalesced_parity_and_zero_empty(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE:
            self.skipTest("two CUDA devices are required")
        if not dist.is_available() or not dist.is_nccl_available():
            self.skipTest("NCCL torch.distributed backend is required")
        with tempfile.TemporaryDirectory(prefix="dsv4_cp_coalesce_dist_") as tmp:
            mp.spawn(
                _parity_worker,
                args=(_WORLD_SIZE, os.path.join(tmp, "nccl_file_store")),
                nprocs=_WORLD_SIZE,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
