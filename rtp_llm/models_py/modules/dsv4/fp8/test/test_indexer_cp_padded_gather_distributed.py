"""Two-rank integration test for fused CP indexer-K gather and restore."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv4.fp8._indexer_cp_assembler import (
    build_indexer_cp_chunk_plan,
    prepare_assemble_indexer_k_async,
    start_assemble_indexer_k_async,
    wait_assemble_indexer_k_async,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_cp_gather_triton import (
    try_gather_indexer_k_to_padded,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
)

_WORLD_SIZE, _KERNEL_BS, _REQ_LENS = 2, 4, (13, 10, 20)


def _expected_payload() -> tuple[torch.Tensor, torch.Tensor]:
    dim_off = torch.arange(INDEXER_HEAD_DIM, dtype=torch.int64)
    k_rows = [
        ((dim_off + r * 37 + t * 11) % 251).to(torch.uint8)
        for r, ln in enumerate(_REQ_LENS)
        for t in range(ln)
    ]
    scales = [r * 100.0 + t + 0.25 for r, ln in enumerate(_REQ_LENS) for t in range(ln)]
    return (
        torch.stack(k_rows).contiguous(),
        torch.tensor(scales, dtype=torch.float32)
        .view(torch.uint8)
        .reshape(-1, 4)
        .contiguous(),
    )


def _rank_cache_payload(
    rank: int, owner_bs: int, exp_k: torch.Tensor, exp_s: torch.Tensor
):
    owned_by_r = [
        [t for t in range(ln) if (t // owner_bs) % _WORLD_SIZE == rank]
        for ln in _REQ_LENS
    ]
    blocks_by_r = [(len(tok) + _KERNEL_BS - 1) // _KERNEL_BS for tok in owned_by_r]
    bt = torch.full((len(_REQ_LENS), max(blocks_by_r)), -1, dtype=torch.int32)
    nxt = 1
    for r_id, nb in enumerate(blocks_by_r):
        if nb > 0:
            bt[r_id, :nb] = torch.arange(nxt, nxt + nb, dtype=torch.int32)
            nxt += nb
    pool = torch.full(
        (max(nxt, 1), _KERNEL_BS, INDEXER_ENTRY_BYTES), 0xCD, dtype=torch.uint8
    )
    pool[0].fill_(0xFF)
    g0, act_lens = 0, []
    for r_id, (rl, owned) in enumerate(zip(_REQ_LENS, owned_by_r)):
        act_lens.append(len(owned))
        for lt, gt in enumerate(owned):
            lb, tib = divmod(lt, _KERNEL_BS)
            bview = pool[int(bt[r_id, lb])].reshape(-1)
            bview[tib * INDEXER_HEAD_DIM : (tib + 1) * INDEXER_HEAD_DIM].copy_(
                exp_k[g0 + gt]
            )
            s0 = _KERNEL_BS * INDEXER_HEAD_DIM + tib * 4
            bview[s0 : s0 + 4].copy_(exp_s[g0 + gt])
        g0 += rl
    return pool, bt, tuple(act_lens)


def _worker(rank: int, world_size: int, init_file: str, owner_bs: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    try:
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=120),
        )
        collective_torch._group_map.clear()
        collective_torch._group_map[Group.WORLD] = dist.group.WORLD
        collective_torch._parallelism_config = SimpleNamespace(
            tp_size=_WORLD_SIZE, dp_size=1, pp_size=1, world_size=_WORLD_SIZE
        )
        collective_torch._initialized = True

        exp_k, exp_s = _expected_payload()
        pool_cpu, bt_cpu, exp_act = _rank_cache_payload(rank, owner_bs, exp_k, exp_s)
        plan = build_indexer_cp_chunk_plan(
            cp_ctx=SimpleNamespace(cp_size=world_size, cp_rank=rank),
            per_req_total_kv_lens=torch.tensor(
                _REQ_LENS, dtype=torch.int64, device=device
            ),
            block_size=_KERNEL_BS,
            owner_block_size=owner_bs,
            total_kv_len=sum(_REQ_LENS),
            device=device,
        )
        assert tuple(plan.per_req_actual_local_kv_lens.cpu().tolist()) == exp_act
        pool_src, pool, bt = (
            pool_cpu.to(device),
            torch.empty_like(pool_cpu, device=device),
            bt_cpu.to(device),
        )
        lq, ls = torch.empty(
            (plan.total_local_T, INDEXER_HEAD_DIM),
            dtype=torch.float8_e4m3fn,
            device=device,
        ), torch.empty((plan.total_local_T, 4), dtype=torch.uint8, device=device)
        tot = sum(_REQ_LENS)
        oq, os_ = torch.empty(
            (tot, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        ), torch.empty((tot, 4), dtype=torch.uint8, device=device)
        oq.view(torch.uint8).fill_(0xA5)
        os_.fill_(0xA5)

        prod_s, gath_s, post_s = (torch.cuda.Stream(device=device) for _ in range(3))
        prod_s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(prod_s):
            pool.copy_(pool_src)
            assert try_gather_indexer_k_to_padded(
                pool,
                bt,
                plan.per_req_local_kv_lens,
                plan.per_req_actual_local_kv_lens,
                lq,
                ls,
                total_actual_tokens=plan.total_actual_local_T,
            )
            handle = start_assemble_indexer_k_async(
                plan=plan,
                local_k_quant=lq,
                local_k_scale=ls,
                out_k_quant=oq,
                out_k_scale=os_,
                stream=gath_s,
            )
        assert handle is not None
        prepare_assemble_indexer_k_async(handle, stream=post_s)
        wait_assemble_indexer_k_async(handle)
        torch.cuda.synchronize(device)
        assert torch.equal(oq.view(torch.uint8).cpu(), exp_k) and torch.equal(
            os_.cpu(), exp_s
        )
        pad_lens = tuple(plan.per_req_local_kv_lens.cpu().tolist())
        assert any(p > a for p, a in zip(pad_lens, exp_act))
        lqb, lsb, p0 = lq.view(torch.uint8).cpu(), ls.cpu(), 0
        for p, a in zip(pad_lens, exp_act):
            assert (
                int(lqb[p0 + a : p0 + p].count_nonzero()) == 0
                and int(lsb[p0 + a : p0 + p].count_nonzero()) == 0
            )
            p0 += p
    finally:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(device)
            except Exception:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()
        collective_torch._group_map.clear()
        collective_torch._parallelism_config = None
        collective_torch._initialized = False


class IndexerCPPaddedGatherDistributedTest(unittest.TestCase):
    def test_two_rank_single_and_multi_block_owner_restore_exact(self) -> None:
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() < _WORLD_SIZE
            or not dist.is_available()
            or not dist.is_nccl_available()
        ):
            self.skipTest("two CUDA devices and NCCL required")
        for owner_bs in (_KERNEL_BS, 2 * _KERNEL_BS):
            with self.subTest(owner_block_size=owner_bs), tempfile.TemporaryDirectory(
                prefix="dsv4_indexer_cp_dist_"
            ) as td:
                mp.spawn(
                    _worker,
                    args=(_WORLD_SIZE, os.path.join(td, "nccl_file_store"), owner_bs),
                    nprocs=_WORLD_SIZE,
                    join=True,
                )


if __name__ == "__main__":
    unittest.main()
