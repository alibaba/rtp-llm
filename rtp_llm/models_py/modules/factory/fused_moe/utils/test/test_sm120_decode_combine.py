from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import DecodeMoePlan
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
    fp8_fp4_a2a_decode,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
    FlashInferDecodeExperts,
    Fp8Fp4A2aDecodeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode import (
    flashinfer_decode_available,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
    Fp8Fp4DecodeGraphWorkspace,
    decode_workspace_geometry,
    fp32_peer_sum,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.shared_expert import (
    combine_routed_and_shared,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.ops.compute_ops import DecodeExecutionMode, DecodeExecutionPhase
from rtp_llm.utils.model_weight import W


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("rows", [1, 4, 17])
def test_eager_preserves_peer_sum_until_shared_add(world, rows, monkeypatch):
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
    # The return wire carries BF16 expert partials; fp32_peer_sum widens and
    # accumulates them in FP32 without premature BF16 rounding.
    payload = partials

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
        executor._compute_received = lambda recv, n, x, *_, **_kw: torch.ones(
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
            ep_size=world,
            ep_rank=rank,
            moe_inter_dim=128,
            moe_workspace=MoeWorkspace(),
        )
        executor._chunk_tokens = 6
        executor._local_fi_chunk_tokens = 6

        fake_experts = FlashInferDecodeExperts.__new__(FlashInferDecodeExperts)
        torch.nn.Module.__init__(fake_experts)
        fake_experts.cfg = executor.cfg

        def weighted_identity(
            x_q,
            x_sf,
            weights,
            ids,
            *,
            output,
            workspace_buffer,
            tune_max_num_tokens,
        ):
            # Isolate transport from GEMM approximation; quantization and both
            # NCCL exchanges still use their production implementations.
            scale = x_sf.view(torch.float8_e8m0fnu).float()
            values = (x_q.float().reshape(-1, 4, 32) * scale[..., None]).reshape(
                -1, 128
            )
            valid_w = torch.where(ids >= 0, weights, 0.0)
            output.copy_((values * valid_w.sum(-1, keepdim=True)).to(output.dtype))
            return output

        fake_experts.forward_quantized_bf16 = weighted_identity
        executor._experts = fake_experts
        with patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode."
            "query_flashinfer_decode_workspace_bytes",
            side_effect=lambda rows, *_args, **_kwargs: rows * 64,
        ):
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


def test_compute_received_flashinfer_chunks_at_512_rows():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, hidden, topk = 1025, 128, 4
    scale_cols = hidden // 32
    x_end = hidden
    scale_end = x_end + scale_cols
    weight_end = scale_end + topk * 4
    payload_cols = weight_end + topk * 4
    recv_buf = torch.zeros((n_rows, payload_cols), dtype=torch.uint8, device=device)
    x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)

    fake_experts = FlashInferDecodeExperts.__new__(FlashInferDecodeExperts)
    torch.nn.Module.__init__(fake_experts)
    fake_experts.cfg = SimpleNamespace(n_routed_experts=4)
    chunk_calls = []

    def fake_forward(
        x_q, x_sf, weights, ids, *, output, workspace_buffer, tune_max_num_tokens
    ):
        begin = sum(c[0] for c in chunk_calls)
        chunk_calls.append(
            (
                int(x_q.size(0)),
                int(tune_max_num_tokens),
                int(workspace_buffer.numel()),
                int(workspace_buffer.data_ptr()),
            )
        )
        vals = (
            torch.arange(
                begin + 1,
                begin + x_q.size(0) + 1,
                device=output.device,
                dtype=output.dtype,
            )
            .unsqueeze(1)
            .expand(-1, hidden)
        )
        output.copy_(vals)
        return output

    fake_experts.forward_quantized_bf16 = fake_forward
    executor = Fp8Fp4A2aDecodeExecutor.__new__(Fp8Fp4A2aDecodeExecutor)
    torch.nn.Module.__init__(executor)
    executor.cfg = SimpleNamespace(
        ep_size=4,
        ep_rank=1,
        moe_inter_dim=128,
        n_routed_experts=16,
        local_expert_start=4,
        n_local_experts=4,
    )
    executor._chunk_tokens = 4096
    executor._local_fi_chunk_tokens = 512
    executor._experts = fake_experts

    with patch(
        "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode."
        "query_flashinfer_decode_workspace_bytes",
        side_effect=lambda rows, *_args, **_kwargs: rows * 64,
    ):
        actual = executor._compute_received(
            recv_buf, n_rows, x, x_end, scale_end, weight_end
        )
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert [c[:3] for c in chunk_calls] == [
        (512, 512, 512 * 64),
        (512, 512, 512 * 64),
        (1, 1, 64),
    ]
    assert len({c[3] for c in chunk_calls}) == 1
    expected = (
        torch.arange(1, n_rows + 1, device=actual.device, dtype=actual.dtype)
        .unsqueeze(1)
        .expand(n_rows, hidden)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _graph_worker(rank, world, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    graph = None
    try:
        assert is_sm120(rank) and flashinfer_decode_available(
            torch.device("cuda", rank)
        )
        torch.manual_seed(1234 + rank)
        hidden, inter, total_experts, local_experts, topk = 512, 512, 16, 4, 4
        bucket = 4
        moe_ws = MoeWorkspace()
        cfg = SimpleNamespace(
            n_routed_experts=total_experts,
            n_local_experts=local_experts,
            local_expert_start=rank * local_experts,
            n_activated_experts=topk,
            moe_k=topk,
            dim=hidden,
            moe_inter_dim=inter,
            moe_w1_layout="gate_up",
            swiglu_limit=10.0,
            ep_size=world,
            ep_rank=rank,
            dp_size=world,
            world_size=world,
            world_rank=rank,
            attn_tp_size=1,
            moe_cp_enabled=False,
            moe_workspace=moe_ws,
        )
        gen = torch.Generator(device="cuda").manual_seed(9000 + rank)
        w1 = torch.randint(
            0,
            128,
            (local_experts, 2 * inter, hidden // 2),
            dtype=torch.uint8,
            device=rank,
            generator=gen,
        )
        w2 = torch.randint(
            0,
            128,
            (local_experts, hidden, inter // 2),
            dtype=torch.uint8,
            device=rank,
            generator=gen,
        )
        s1 = torch.full(
            (local_experts, 2 * inter, hidden // 32),
            127,
            dtype=torch.uint8,
            device=rank,
        ).view(torch.float8_e8m0fnu)
        s2 = torch.full(
            (local_experts, hidden, inter // 32), 127, dtype=torch.uint8, device=rank
        ).view(torch.float8_e8m0fnu)
        executor = Fp8Fp4A2aDecodeExecutor.__new__(Fp8Fp4A2aDecodeExecutor)
        torch.nn.Module.__init__(executor)
        executor.cfg = cfg
        executor.setup_weights({W.moe_w1: w1, W.moe_s1: s1, W.moe_w2: w2, W.moe_s2: s2})

        device = torch.device("cuda", rank)
        geom = decode_workspace_geometry(
            [bucket], [1], world, hidden, inter, total_experts, topk
        )
        moe_ws.get_or_create(Fp8Fp4DecodeGraphWorkspace).reserve(
            geom, device, ep_rank=rank
        )

        x_buf = (
            torch.randn((bucket, hidden), dtype=torch.bfloat16, device=device) * 0.25
        )
        w_buf = (
            torch.tensor([[0.3, 0.3, 0.2, 0.2]], dtype=torch.float32, device=device)
            .expand(bucket, topk)
            .clone()
        )
        ids_buf = (
            torch.tensor(
                [[rank, (rank + 1) * local_experts % total_experts, 5, 13]],
                dtype=torch.int64,
                device=device,
            )
            .expand(bucket, topk)
            .clone()
        )
        valid_buf = torch.tensor(
            [True, True, False, False], dtype=torch.bool, device=device
        )

        graph_plan = DecodeMoePlan(
            DecodeExecutionMode.GRAPH, DecodeExecutionPhase.TARGET, bucket, 1, valid_buf
        )
        eager_ref = executor._forward_all_to_all(
            x_buf,
            torch.where(valid_buf[:, None], w_buf, 0.0),
            torch.where(valid_buf[:, None], ids_buf, -1),
        ).clone()

        # Warmup in GRAPH mode before capture.
        warmup_out = executor.forward(x_buf, w_buf, ids_buf, plan=graph_plan)
        assert warmup_out.dtype == torch.float32
        torch.testing.assert_close(
            warmup_out[2:], torch.zeros_like(warmup_out[2:]), rtol=0, atol=0
        )
        rel_err = (warmup_out[:2] - eager_ref[:2]).norm() / eager_ref[
            :2
        ].norm().clamp_min(1e-10)
        assert rel_err < 0.01, rel_err.item()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = executor.forward(x_buf, w_buf, ids_buf, plan=graph_plan)

        # Replay 1: mixed valid/invalid rows with rank 2 completely invalid.
        if rank == 2:
            valid_buf.fill_(False)
        else:
            valid_buf.copy_(torch.tensor([True, False, True, False], device=device))
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        replay_ref = executor._forward_all_to_all(
            x_buf,
            torch.where(valid_buf[:, None], w_buf, 0.0),
            torch.where(valid_buf[:, None], ids_buf, -1),
        )
        if rank == 2:
            torch.testing.assert_close(
                captured, torch.zeros_like(captured), rtol=0, atol=0
            )
        else:
            for row in (1, 3):
                torch.testing.assert_close(
                    captured[row], torch.zeros_like(captured[row]), rtol=0, atol=0
                )
            for row in (0, 2):
                err = (captured[row] - replay_ref[row]).norm() / replay_ref[
                    row
                ].norm().clamp_min(1e-10)
                assert err < 0.01, err.item()
        dist.barrier()
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if graph is not None:
            graph.reset()
            del graph
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fixed_graph_dispatch_with_real_nccl_4rank(tmp_path):
    if not (torch.cuda.is_available() and is_sm120()):
        pytest.skip("Requires SM120 GPU")
    if not flashinfer_decode_available():
        pytest.fail(
            "SM120 4-rank fixed decode graph test requires FlashInfer decode providers"
        )
    assert torch.cuda.device_count() >= 4
    mp.spawn(
        _graph_worker,
        args=(4, (tmp_path / "graph_rendezvous").as_uri()),
        nprocs=4,
        join=True,
    )


@pytest.mark.parametrize("world", [2, 4, 8])
def test_fp32_peer_sum_is_cross_batch_invariant_and_graph_exact(world):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA device")
    device = torch.device("cuda")
    hidden = 512
    max_rows = 128
    torch.manual_seed(20261204 + world)
    base = (torch.randn((world, max_rows, hidden), device=device) * 4.0).to(
        torch.bfloat16
    )

    single_ref = []
    for row_idx in range(max_rows):
        out_single = torch.empty((1, hidden), dtype=torch.float32, device=device)
        fp32_peer_sum(
            base[:, row_idx : row_idx + 1, :].reshape(world, hidden).contiguous(),
            world,
            out_single,
        )
        single_ref.append(out_single)
    ref_full = torch.cat(single_ref, dim=0)

    for rows in (1, 4, 16, 32, 64, 128):
        out = torch.empty((rows, hidden), dtype=torch.float32, device=device)
        fp32_peer_sum(
            base[:, :rows, :].reshape(world * rows, hidden).contiguous(),
            world,
            out,
        )
        torch.testing.assert_close(out, ref_full[:rows], rtol=0, atol=0)

    graph_rows = 32
    src_buf = base[:, :graph_rows, :].reshape(world * graph_rows, hidden).contiguous()
    out_buf = torch.empty((graph_rows, hidden), dtype=torch.float32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fp32_peer_sum(src_buf, world, out_buf)
    out_buf.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out_buf, ref_full[:graph_rows], rtol=0, atol=0)
    graph.reset()
