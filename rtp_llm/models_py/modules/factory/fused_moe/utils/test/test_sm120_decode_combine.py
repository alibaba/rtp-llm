from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
    fp8_fp4_a2a_decode,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
    Fp8Fp4A2aDecodeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.shared_expert import (
    combine_routed_and_shared,
)


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("rows", [1, 4, 17])
def test_eager_preserves_peer_sum_until_shared_add(world, rows, monkeypatch):
    monkeypatch.setenv("MOE_SHARED_EXPERT_BF16_ADD", "0")
    monkeypatch.setenv("MOE_STRICT_FUSED", "1")
    hidden = 128
    x = torch.ones((rows, hidden), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones((rows, 1), device="cuda")
    indices = torch.zeros((rows, 1), dtype=torch.int64, device="cuda")
    # Exact in both wire formats, but their FP32 sum is not BF16-representable.
    # This isolates premature rounding from transport quantization differences.
    partials = torch.zeros((world, rows, hidden), dtype=x.dtype, device=x.device)
    partials[0].fill_(1)
    partials[1].fill_(2**-9)
    partials = partials.flatten(0, 1)
    # The return wire is fp32 unconditionally, so it carries the expert
    # partials unquantized (see fp8_fp4_a2a_decode._compute_received).
    payload = partials.float()

    executor = Fp8Fp4A2aDecodeExecutor.__new__(Fp8Fp4A2aDecodeExecutor)
    torch.nn.Module.__init__(executor)
    executor.cfg = SimpleNamespace(n_routed_experts=world, local_expert_start=0)
    executor._experts = Mock()
    executor._compute_received = Mock(return_value=payload)

    def gather(out, src, **kwargs):
        out.view(world, *src.shape).copy_(src)

    def exchange(out, src, **kwargs):
        # Exercise the production transport callers and CUDA combine kernels
        # on one GPU; only remote exchange and expert computation are replaced.
        if out.shape == payload.shape:
            out.copy_(payload)
        elif out.dtype == torch.bfloat16:
            out.copy_(partials)
        else:
            out.copy_(src)

    with (
        patch.object(torch.distributed, "get_world_size", return_value=world),
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather),
        patch.object(torch.distributed, "all_to_all_single", side_effect=exchange),
    ):
        eager = executor._forward_all_to_all(x, weights, indices)

    expected = partials.view(world, rows, hidden).float().sum(0)
    assert eager.dtype == torch.float32
    torch.testing.assert_close(eager, expected, rtol=0, atol=0)
    shared = torch.full_like(x, 2**-8)
    expected_output = (expected + shared.float()).to(x.dtype)
    early_rounded = (expected.to(x.dtype).float() + shared.float()).to(x.dtype)
    assert not torch.equal(expected_output, early_rounded)
    torch.testing.assert_close(
        combine_routed_and_shared(eager, shared, x.dtype),
        expected_output,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "counts", [(0, 0, 0, 0), (4, 4, 4, 4), (5, 4, 4, 4), (9, 0, 3, 8)]
)
def test_oversize_rounds_are_bounded_and_symmetric(counts, monkeypatch):
    world, dim, bound = len(counts), 128, 16
    monkeypatch.setattr(fp8_fp4_a2a_decode, "_A2A_PAYLOAD_TOKEN_BOUND", bound)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *_: world)
    rounds_by_rank = []
    for rank, rows in enumerate(counts):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda *_: rank)
        executor = Fp8Fp4A2aDecodeExecutor.__new__(Fp8Fp4A2aDecodeExecutor)
        torch.nn.Module.__init__(executor)
        executor.cfg = SimpleNamespace(n_routed_experts=world * 4)
        executor._chunk_tokens = 6
        executor._compute_received = lambda recv, n, x, *_: torch.ones(
            n, dim, dtype=torch.float32, device=x.device
        )
        rounds = []

        def gather(out, src, **kwargs):
            out.copy_(torch.tensor(counts, device=out.device).reshape_as(out))

        def exchange(out, src, **kwargs):
            if out.dtype == torch.uint8:
                received = kwargs["output_split_sizes"]
                assert sum(received) <= bound
                assert kwargs["input_split_sizes"] == [received[rank]] * world
                rounds.append(tuple(received))
                out.zero_()
            else:
                out.fill_(1)

        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
        monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
        x = torch.ones(rows, dim, dtype=torch.bfloat16, device="cuda")
        weights = torch.ones(rows, 1, device="cuda")
        indices = torch.zeros(rows, 1, dtype=torch.int64, device="cuda")
        actual = executor._forward_all_to_all(x, weights, indices)
        torch.testing.assert_close(
            actual, torch.full_like(actual, world), rtol=0, atol=0
        )
        assert sum(part[rank] for part in rounds) == rows
        rounds_by_rank.append(rounds)
    assert all(rounds == rounds_by_rank[0] for rounds in rounds_by_rank)


_CASES = {
    2: ((0, 0), (8, 8), (9, 8), (17, 0), (0, 17), (17, 5)),
    4: (
        (0, 0, 0, 0),
        (8, 8, 8, 8),
        (9, 8, 7, 6),
        (17, 0, 17, 0),
        (17, 5, 3, 0),
        (17, 17, 17, 17),
    ),
}


def _worker(rank, world, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    try:
        # Exercise the production capacity boundary with small allocations.
        fp8_fp4_a2a_decode._A2A_PAYLOAD_TOKEN_BOUND = 16
        executor = fp8_fp4_a2a_decode.Fp8Fp4A2aDecodeExecutor.__new__(
            fp8_fp4_a2a_decode.Fp8Fp4A2aDecodeExecutor
        )
        torch.nn.Module.__init__(executor)
        experts_per_rank = 4 // world
        executor.cfg = SimpleNamespace(
            n_routed_experts=4,
            n_local_experts=experts_per_rank,
            local_expert_start=rank * experts_per_rank,
        )
        executor._chunk_tokens = 6

        def weighted_identity(x, weights, indices, input_scale):
            # Isolate transport from GEMM approximation; quantization and both
            # NCCL exchanges still use their production implementations.
            scale = input_scale.view(torch.float8_e8m0fnu).float()
            values = (x.float().reshape(-1, 4, 32) * scale[..., None]).reshape(-1, 128)
            return values * weights.sum(-1, keepdim=True)

        executor._experts = weighted_identity
        for counts in _CASES[world]:
            rows = counts[rank]
            x = torch.full((rows, 128), 2**rank, dtype=torch.bfloat16, device=rank)
            weights = torch.full((rows, 2), 0.5, device=rank)
            indices = torch.tensor([0, 2], device=rank).expand(rows, 2).contiguous()
            actual = executor._forward_all_to_all(x, weights, indices)
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, x.float(), rtol=0, atol=0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_bounded_dispatch_with_real_nccl_2rank(tmp_path):
    assert torch.cuda.device_count() >= 2
    mp.spawn(
        _worker,
        args=(2, (tmp_path / "rendezvous").as_uri()),
        nprocs=2,
        join=True,
    )


def test_bounded_dispatch_with_real_nccl_4rank(tmp_path):
    assert torch.cuda.device_count() >= 4
    mp.spawn(
        _worker,
        args=(4, (tmp_path / "rendezvous").as_uri()),
        nprocs=4,
        join=True,
    )
