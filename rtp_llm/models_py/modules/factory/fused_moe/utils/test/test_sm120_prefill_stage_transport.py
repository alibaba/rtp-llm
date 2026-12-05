"""Concurrent pure-CP MoE rounds in two real stage-local NCCL groups."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed import collective_torch as collectives
from rtp_llm.models_py.distributed.rank_layout import Group, RankLayout
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_ep_gather_reduce import (
    Fp8Fp4EpGatherReduceExecutor,
)


class _WeightedIdentity:
    """Keep production routing and transport while replacing the grouped GEMMs."""

    def __init__(self, stage_width: int) -> None:
        bits = stage_width.bit_length() - 1
        self._stage_width = stage_width
        self._perm = [int(f"{rank:0{bits}b}"[::-1], 2) for rank in range(stage_width)]

    def forward_eager(self, x, weights, ids, *, output_rank_count, expert_load=None):
        assert output_rank_count == self._stage_width
        partial = x.float() * weights.sum(dim=-1, keepdim=True)
        destination_shards = partial.view(self._stage_width, -1, x.size(-1))
        # EP gather emits ranks in bit-reversed order for ordered_reduce_scatter.
        return destination_shards[self._perm].reshape_as(partial).contiguous()


def _worker(rank, rendezvous, stage_width):
    torch.cuda.set_device(rank)
    world_size = 2 * stage_width
    layout = RankLayout(world_size=world_size, pp_size=2, tp_size=stage_width)
    coord = layout.coord_of(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        config = collectives.ParallelismConfig()
        config.world_size = world_size
        config.world_rank = rank
        config.local_world_size = world_size
        config.pp_size = layout.pp_size
        config.tp_size = layout.tp_size
        config.dp_size = layout.dp_size
        collectives._normalize_parallelism_ranks(config)
        collectives._parallelism_config = config
        collectives._initialized = True
        collectives._group_map[Group.WORLD] = dist.group.WORLD
        collectives._create_process_groups(config, "nccl", timedelta(seconds=60))
        group = collectives._get_group(Group.TP)
        assert dist.get_process_group_ranks(group) == layout.group_of(Group.TP, rank)

        executor = SimpleNamespace(
            cfg=SimpleNamespace(
                world_size=world_size,
                world_rank=rank,
                ep_size=stage_width,
                ep_rank=coord.tp,
                n_local_experts=1,
                local_expert_start=coord.tp,
                moe_cp_size=stage_width,
                moe_tp_rank=coord.tp,
                moe_rank_layout=layout,
                is_decode_role=False,
            ),
            _local=_WeightedIdentity(stage_width),
        )
        device = torch.device("cuda", rank)
        # The two stages have different collective counts and tensor shapes.
        # Every lane within a stage follows the same CP chunk schedule.
        for rows in (2, 3) if coord.pp == 0 else (5, 4, 1):
            x = (
                torch.arange(rows * 128, device=device, dtype=torch.float32)
                .reshape(rows, 128)
                .add_(rank * 16)
                .to(torch.bfloat16)
            )
            weights = torch.tensor([0.25, 0.75], device=device).expand(rows, 2)
            indices = (
                torch.tensor([coord.tp, (coord.tp + 1) % stage_width], device=device)
                .expand(rows, 2)
                .contiguous()
            )
            result = Fp8Fp4EpGatherReduceExecutor._forward_cp_reduce_scatter(
                executor, x, weights.contiguous(), indices
            )
            torch.testing.assert_close(result, x.float(), rtol=0, atol=0)
        dist.barrier()
    finally:
        collectives.destroy_distributed_environment()


def test_two_cp2_ep2_stages_run_independent_moe_rounds(tmp_path):
    assert torch.cuda.device_count() >= 4
    mp.spawn(
        _worker,
        args=((tmp_path / "rendezvous").as_uri(), 2),
        nprocs=4,
        join=True,
    )


def test_two_cp4_ep4_stages_run_independent_moe_rounds(tmp_path):
    assert torch.cuda.device_count() >= 8
    mp.spawn(
        _worker,
        args=((tmp_path / "rendezvous").as_uri(), 4),
        nprocs=8,
        join=True,
    )
