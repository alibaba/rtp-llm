"""Unit and GPU tests for SM120 fixed-shape EP decode workspace and routing helpers."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import FP4_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import DecodeMoePlan
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
    FlashInferDecodeExperts,
    flashinfer_decode_available,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
    LOCAL_FI_CHUNK_TOKENS,
    DecodeMoeGeometry,
    Fp8Fp4DecodeGraphWorkspace,
    decode_workspace_geometry,
    fixed_payload_views,
    pack_fixed_payload,
    unpack_gathered_payload,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.ops.compute_ops import DecodeExecutionMode, DecodeExecutionPhase
from rtp_llm.utils.model_weight import W


def _require_sm120_flashinfer() -> None:
    if not (torch.cuda.is_available() and is_sm120()):
        pytest.skip("Requires SM120 GPU")
    if not flashinfer_decode_available():
        pytest.fail(
            "SM120 GPU detected but FlashInfer CUTLASS fused MoE kernels are unavailable"
        )


def _packed_fp4_weights(experts: int, hidden: int, inter: int):
    # Deterministic small nibbles in FP4 E2M1 with unit UE8M0 scales.
    w1_u8 = torch.randint(
        0, 128, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, device="cuda"
    )
    w2_u8 = torch.randint(
        0, 128, (experts, hidden, inter // 2), dtype=torch.uint8, device="cuda"
    )
    s1 = torch.full(
        (experts, 2 * inter, hidden // 32), 127, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    s2 = torch.full(
        (experts, hidden, inter // 32), 127, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    return {
        W.moe_w1: w1_u8,
        W.moe_s1: s1,
        W.moe_w2: w2_u8,
        W.moe_s2: s2,
    }


def test_decode_moe_plan_from_inputs_modes_and_validation():
    assert DecodeMoePlan.from_inputs(None) is None
    assert DecodeMoePlan.from_inputs(SimpleNamespace()) is None

    valid_rows = torch.tensor([True, True, False, False], dtype=torch.bool)
    inputs = SimpleNamespace(
        decode_execution=SimpleNamespace(
            mode=DecodeExecutionMode.GRAPH,
            phase=DecodeExecutionPhase.MTP_DRAFT,
            bucket=4,
            token_width=1,
        ),
        decode_row_validity=valid_rows,
    )
    plan = DecodeMoePlan.from_inputs(inputs)
    assert plan is not None
    assert plan.fixed
    assert plan.mode == DecodeExecutionMode.GRAPH
    assert plan.phase == DecodeExecutionPhase.MTP_DRAFT
    plan.validate_rows(torch.empty((4, 8)))

    with pytest.raises(ValueError, match="Decode validity must be"):
        plan.validate_rows(torch.empty((3, 8)))

    bad_width_plan = DecodeMoePlan(
        DecodeExecutionMode.GRAPH,
        DecodeExecutionPhase.TARGET,
        2,
        1,
        valid_rows,
    )
    with pytest.raises(ValueError, match="Decode rows must match"):
        bad_width_plan.validate_rows(torch.empty((4, 8)))


def test_geometry_and_arena_size_under_85mib():
    _require_sm120_flashinfer()
    geometry = decode_workspace_geometry(
        buckets=[1, 4, 16, 64],
        token_widths=[1],
        world=8,
        hidden=4096,
        inter=1280,
        total_experts=128,
        topk=8,
    )
    assert geometry.rows == 512
    ws = Fp8Fp4DecodeGraphWorkspace()
    reserved = ws.reserve(geometry, torch.device("cuda", 0), ep_rank=3)

    storage = ws._reserved_storage
    assert storage is not None
    assert (
        0 < storage.nbytes < 85 * 1024 * 1024
    ), f"arena={storage.nbytes} bytes exceeds 85 MiB"
    device = torch.device("cuda", 0)
    slab_key = (ws._device_index(device), ws._stream_id(device))
    eager_slab = ws._eager_slabs[slab_key] if slab_key in ws._eager_slabs else None
    assert eager_slab is not None and eager_slab.nbytes > 0
    assert reserved == storage.nbytes + eager_slab.nbytes
    arena_start = storage.data_ptr()
    arena_end = arena_start + storage.nbytes

    small_plan = DecodeMoePlan(
        DecodeExecutionMode.GRAPH,
        DecodeExecutionPhase.MTP_COMMIT,
        16,
        1,
        torch.ones(16, dtype=torch.bool, device="cuda"),
    )
    bufs = ws.get_for_plan(
        small_plan,
        DecodeMoeGeometry(16, 8, 4096, 1280, 128, 8),
        torch.device("cuda", 0),
        ep_rank=3,
    )
    for tensor in (
        bufs.payload,
        bufs.gathered,
        bufs.unpacked_x,
        bufs.unpacked_sf,
        bufs.unpacked_weights,
        bufs.unpacked_ids,
        bufs.fi_workspace,
        bufs.partial,
        bufs.returned,
        bufs.output,
    ):
        assert arena_start <= tensor.data_ptr()
        assert tensor.data_ptr() + tensor.nbytes <= arena_end
    assert bufs.unpacked_x.is_contiguous()
    assert bufs.partial.dtype == torch.bfloat16
    assert bufs.output.dtype == torch.float32


def test_unreserved_bucket_refused_during_capture():
    _require_sm120_flashinfer()
    ws = Fp8Fp4DecodeGraphWorkspace()
    ws.reserve(
        DecodeMoeGeometry(8, 4, 512, 512, 16, 4), torch.device("cuda", 0), ep_rank=1
    )

    oversized_plan = DecodeMoePlan(
        DecodeExecutionMode.GRAPH,
        DecodeExecutionPhase.MTP_COMMIT,
        8,
        2,
        torch.ones(16, dtype=torch.bool, device="cuda"),
    )
    with patch("torch.cuda.is_current_stream_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="exceeds reserved capacity"):
            ws.get_for_plan(
                oversized_plan,
                DecodeMoeGeometry(16, 4, 512, 512, 16, 4),
                torch.device("cuda", 0),
                ep_rank=1,
            )


def test_pack_fixed_and_unpack_compact_views_with_unaligned_pitch():
    _require_sm120_flashinfer()
    device = torch.device("cuda", 0)
    world, rows, hidden, inter, total_experts, topk = 4, 5, 4096, 512, 16, 8
    ws = Fp8Fp4DecodeGraphWorkspace()
    g = DecodeMoeGeometry(rows, world, hidden, inter, total_experts, topk)
    ws.reserve(g, device, ep_rank=2)
    plan = DecodeMoePlan(
        DecodeExecutionMode.GRAPH,
        DecodeExecutionPhase.TARGET_VERIFY,
        1,
        rows,
        torch.tensor([True, True, False, True, False], device=device),
    )
    bufs = ws.get_for_plan(plan, g, device, ep_rank=2)
    # 4096 + 128 + 32 + 32 = 4288 (not divisible by 128*4=512 or power of 2).
    assert bufs.payload.size(1) == 4288

    torch.manual_seed(7)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weights = torch.tensor(
        [
            [0.2, 0.3, 0.1, 0.4, 0.0, 0.5, 0.1, 0.2],
            [0.5, -0.5, 0.25, 0.25, 0.1, 0.1, 0.0, 0.3],
            [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            [0.4, 0.2, 0.2, 0.0, 0.1, 0.1, 0.1, 0.1],
            [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        ],
        dtype=torch.float32,
        device=device,
    )
    ids = torch.tensor(
        [
            [0, 0, 2, 5, -1, 7, 15, 1],
            [3, 3, 4, 4, 9, 9, 10, 11],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [12, 12, 12, 13, 14, 15, -1, -1],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int32,
        device=device,
    )
    pack_fixed_payload(x, weights, ids, plan.valid_rows, bufs.payload, total_experts)

    _, local_sf, local_w, local_ids = fixed_payload_views(bufs.payload, hidden, topk)
    for bad_row in (2, 4):
        assert torch.equal(local_sf[bad_row], torch.full_like(local_sf[bad_row], 127))
        assert torch.equal(local_w[bad_row], torch.zeros_like(local_w[bad_row]))
        assert torch.equal(local_ids[bad_row], torch.full_like(local_ids[bad_row], -1))

    # Simulate an all-gather where every peer contributes its own payload.
    for rank in range(world):
        bufs.gathered[rank * rows : (rank + 1) * rows].copy_(bufs.payload)
    unpack_gathered_payload(bufs, hidden, topk)

    assert bufs.unpacked_x.is_contiguous()
    assert bufs.unpacked_sf.is_contiguous()
    assert bufs.unpacked_weights.is_contiguous()
    assert bufs.unpacked_ids.is_contiguous()
    p_x, p_sf, p_w, p_ids = fixed_payload_views(bufs.payload, hidden, topk)
    for rank in range(world):
        s = slice(rank * rows, (rank + 1) * rows)
        assert torch.equal(bufs.unpacked_x.view(torch.uint8)[s], p_x.view(torch.uint8))
        assert torch.equal(bufs.unpacked_sf[s], p_sf)
        assert torch.equal(bufs.unpacked_weights[s], p_w)
        assert torch.equal(bufs.unpacked_ids[s], p_ids)


def _setup_flashinfer_workspace_fixture():
    _require_sm120_flashinfer()
    device = torch.device("cuda", 0)
    hidden, inter, total_experts, local_experts, topk = 512, 512, 16, 4, 4
    world, ep_rank = 4, 1
    cfg = SimpleNamespace(
        dim=hidden,
        moe_inter_dim=inter,
        n_routed_experts=local_experts,
        local_expert_start=ep_rank * local_experts,
        n_activated_experts=topk,
        moe_w1_layout="gate_up",
        swiglu_limit=10.0,
    )
    experts = FlashInferDecodeExperts(
        cfg,
        _packed_fp4_weights(local_experts, hidden, inter),
        ep_size=world,
        ep_rank=ep_rank,
    )
    ws = Fp8Fp4DecodeGraphWorkspace()
    geom = DecodeMoeGeometry(4, world, hidden, inter, total_experts, topk)
    reserved = ws.reserve(geom, device, ep_rank=ep_rank)
    return (
        device,
        hidden,
        inter,
        total_experts,
        topk,
        world,
        ep_rank,
        experts,
        ws,
        geom,
        reserved,
    )


def _capture_flashinfer_test_graph(
    experts,
    ws,
    geom,
    device,
    world: int,
    ep_rank: int,
    hidden: int,
    total_experts: int,
    topk: int,
):
    plan = DecodeMoePlan(
        DecodeExecutionMode.GRAPH,
        DecodeExecutionPhase.TARGET,
        4,
        1,
        torch.ones(4, dtype=torch.bool, device=device),
    )
    bufs = ws.get_for_plan(plan, geom, device, ep_rank=ep_rank)
    x_graph = torch.randn((4, hidden), dtype=torch.bfloat16, device=device) * 0.25
    w_graph = torch.full((4, topk), 0.25, dtype=torch.float32, device=device)
    ids_graph = (
        torch.tensor([[4, 5, 6, 7]], dtype=torch.int32, device=device)
        .expand(4, -1)
        .contiguous()
    )
    pack_fixed_payload(
        x_graph, w_graph, ids_graph, plan.valid_rows, bufs.payload, total_experts
    )
    for r in range(world):
        bufs.gathered[r * 4 : (r + 1) * 4].copy_(bufs.payload)
    unpack_gathered_payload(bufs, hidden, topk)

    experts.forward_quantized_bf16(
        bufs.unpacked_x,
        bufs.unpacked_sf,
        bufs.unpacked_weights,
        bufs.unpacked_ids,
        output=bufs.partial,
        workspace_buffer=bufs.fi_workspace,
        tune_max_num_tokens=4,
    )
    expected_ref = bufs.partial.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        experts.forward_quantized_bf16(
            bufs.unpacked_x,
            bufs.unpacked_sf,
            bufs.unpacked_weights,
            bufs.unpacked_ids,
            output=bufs.partial,
            workspace_buffer=bufs.fi_workspace,
            tune_max_num_tokens=4,
        )
    return bufs, graph, expected_ref


def _run_flashinfer_decode_chunk(
    experts: FlashInferDecodeExperts,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    *,
    slab: torch.Tensor,
    total_experts: int,
    ep_rank: int,
) -> torch.Tensor:
    from flashinfer import mxfp8_quantize

    n_rows, hidden = int(x.size(0)), int(x.size(1))
    x_q, scale = mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=False)
    x_sf = scale.view(torch.uint8).reshape(n_rows, hidden // FP4_BLOCK)
    local_start = ep_rank * experts.cfg.n_routed_experts
    ids_i32 = ids.to(torch.int32)
    weights_f = weights.float()
    in_shard = (
        (ids_i32 >= local_start)
        & (ids_i32 < local_start + experts.cfg.n_routed_experts)
        & (weights_f != 0)
    )
    out = torch.empty((n_rows, hidden), dtype=torch.bfloat16, device=x.device)
    return experts.forward_quantized_bf16(
        x_q,
        x_sf,
        torch.where(in_shard, weights_f, 0.0),
        torch.where(in_shard, ids_i32, -1),
        output=out,
        workspace_buffer=slab,
        tune_max_num_tokens=n_rows,
    )


def _verify_eager_chunk_and_graph_replay(
    experts,
    bufs,
    graph,
    expected_ref,
    ws,
    device,
    hidden,
    inter,
    total_experts,
    topk,
    world,
    ep_rank,
    rows,
):
    x_eager = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.2
    w_eager = torch.full((rows, topk), 0.25, dtype=torch.float32, device=device)
    ids_eager = (
        torch.tensor([[4, 5, 6, -1]], dtype=torch.int32, device=device)
        .expand(rows, -1)
        .contiguous()
    )
    for begin in range(0, rows, LOCAL_FI_CHUNK_TOKENS):
        end = min(begin + LOCAL_FI_CHUNK_TOKENS, rows)
        slab = ws.get_eager_fi_workspace(
            end - begin,
            hidden,
            inter,
            total_experts,
            topk,
            world=world,
            ep_rank=ep_rank,
            device=device,
        )
        out_chunk = _run_flashinfer_decode_chunk(
            experts,
            x_eager[begin:end],
            w_eager[begin:end],
            ids_eager[begin:end],
            slab=slab,
            total_experts=total_experts,
            ep_rank=ep_rank,
        )
        assert out_chunk.dtype == torch.bfloat16 and torch.isfinite(out_chunk).all()
    bufs.partial.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(bufs.partial, expected_ref, rtol=0, atol=0)
    graph.reset()


def test_eager_fi_workspace_chunking_and_graph_replay_isolation():
    device, hidden, inter, total_experts, topk, world, ep_rank, experts, ws, g, _ = (
        _setup_flashinfer_workspace_fixture()
    )
    assert ws._reserved_storage is not None
    arena_ptr = ws._reserved_storage.data_ptr()

    slab_511 = ws.get_eager_fi_workspace(
        511,
        hidden,
        inter,
        total_experts,
        topk,
        world=world,
        ep_rank=ep_rank,
        device=device,
    )
    slab_512 = ws.get_eager_fi_workspace(
        512,
        hidden,
        inter,
        total_experts,
        topk,
        world=world,
        ep_rank=ep_rank,
        device=device,
    )
    assert LOCAL_FI_CHUNK_TOKENS == 512 and slab_512.nbytes >= slab_511.nbytes
    for too_large in (513, 4096):
        with pytest.raises(ValueError, match="exceeds 512 rows"):
            ws.get_eager_fi_workspace(
                too_large,
                hidden,
                inter,
                total_experts,
                topk,
                world=world,
                ep_rank=ep_rank,
                device=device,
            )
    assert ws._reserved_storage.data_ptr() == arena_ptr

    bufs, graph, expected_ref = _capture_flashinfer_test_graph(
        experts, ws, g, device, world, ep_rank, hidden, total_experts, topk
    )
    _verify_eager_chunk_and_graph_replay(
        experts,
        bufs,
        graph,
        expected_ref,
        ws,
        device,
        hidden,
        inter,
        total_experts,
        topk,
        world,
        ep_rank,
        513,
    )


def test_graph_to_eager_first_transition_reuses_reserved_slab():
    (
        device,
        hidden,
        inter,
        total_experts,
        topk,
        world,
        ep_rank,
        experts,
        ws,
        g,
        reserved,
    ) = _setup_flashinfer_workspace_fixture()
    assert len(ws._eager_slabs) == 1
    reserved_slab = next(iter(ws._eager_slabs.values()))
    assert reserved == ws._reserved_storage.nbytes + reserved_slab.nbytes

    bufs, graph, expected_ref = _capture_flashinfer_test_graph(
        experts, ws, g, device, world, ep_rank, hidden, total_experts, topk
    )
    graph.replay()
    torch.testing.assert_close(bufs.partial, expected_ref, rtol=0, atol=0)

    slab = ws.get_eager_fi_workspace(
        LOCAL_FI_CHUNK_TOKENS,
        hidden,
        inter,
        total_experts,
        topk,
        world=world,
        ep_rank=ep_rank,
        device=device,
    )
    assert slab.data_ptr() == reserved_slab.data_ptr()
    _verify_eager_chunk_and_graph_replay(
        experts,
        bufs,
        graph,
        expected_ref,
        ws,
        device,
        hidden,
        inter,
        total_experts,
        topk,
        world,
        ep_rank,
        LOCAL_FI_CHUNK_TOKENS,
    )


def test_reserve_after_graph_checkout_retires_prior_arena():
    _require_sm120_flashinfer()
    device = torch.device("cuda", 0)
    ws = Fp8Fp4DecodeGraphWorkspace()
    g_small = DecodeMoeGeometry(4, 4, 512, 512, 16, 4)
    ws.reserve(g_small, device, ep_rank=1)
    first_arena = ws._reserved_storage
    assert first_arena is not None
    ws.get_for_plan(
        DecodeMoePlan(
            DecodeExecutionMode.GRAPH,
            DecodeExecutionPhase.TARGET,
            4,
            1,
            torch.ones(4, dtype=torch.bool, device=device),
        ),
        g_small,
        device,
        ep_rank=1,
    )
    assert ws._arena_checked_out_for_graph

    ws.reserve(DecodeMoeGeometry(8, 4, 512, 512, 16, 4), device, ep_rank=1)
    assert ws._reserved_storage is not first_arena
    assert ws._retired_storages == [first_arena]
    assert len(ws._eager_slabs) == 1


def test_get_eager_fi_workspace_reuses_per_stream_and_isolates_streams():
    _require_sm120_flashinfer()
    device = torch.device("cuda", 0)
    ws = Fp8Fp4DecodeGraphWorkspace()
    ws.reserve(DecodeMoeGeometry(4, 4, 512, 512, 16, 4), device, ep_rank=1)
    assert len(ws._eager_slabs) == 1
    reserved_ptr = next(iter(ws._eager_slabs.values())).data_ptr()

    default_slab = ws.get_eager_fi_workspace(
        128, 512, 512, 16, 4, world=4, ep_rank=1, device=device
    )
    assert default_slab.data_ptr() == reserved_ptr
    assert len(ws._eager_slabs) == 1

    secondary = torch.cuda.Stream(device=device)
    with torch.cuda.stream(secondary):
        slab = ws.get_eager_fi_workspace(
            128, 512, 512, 16, 4, world=4, ep_rank=1, device=device
        )
    secondary.synchronize()
    assert slab.data_ptr() != reserved_ptr
    assert len(ws._eager_slabs) == 2


def test_pack_fixed_payload_rejects_int64_overflow_and_nonfinite_weights():
    import sys
    import types

    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
        decode_payload_offsets,
        fixed_payload_views,
    )

    hidden, total_experts = 128, 16
    _, _, payload_cols = decode_payload_offsets(hidden, 2)
    payload = torch.empty((3, payload_cols), dtype=torch.uint8)
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.mxfp8_quantize = lambda x, is_sf_swizzled_layout=False: (
        x.to(torch.float8_e4m3fn),
        torch.full((x.size(0), max(1, x.size(1) // 32)), 127, dtype=torch.uint8),
    )

    x = torch.ones((3, hidden), dtype=torch.bfloat16)
    ids = torch.tensor([[2**32, 1], [2, 3], [4, 5]], dtype=torch.int64)
    weights = torch.tensor(
        [[1.0, float("nan")], [float("inf"), 0.5], [-float("inf"), 0.25]],
        dtype=torch.float32,
    )
    valid = torch.tensor([True, True, True], dtype=torch.bool)
    with patch.dict(sys.modules, {"flashinfer": fake_fi}):
        pack_fixed_payload(x, weights, ids, valid, payload, total_experts)

    _, _, routes, experts = fixed_payload_views(payload, hidden, 2)
    assert int(experts[0, 0].item()) == -1
    assert float(routes[0, 0].item()) == 0.0
    assert int(experts[0, 1].item()) == -1
    assert int(experts[1, 0].item()) == -1
    assert int(experts[1, 1].item()) == 3
    assert int(experts[2, 0].item()) == -1
    assert int(experts[2, 1].item()) == 5


def test_moe_workspace_retires_only_graph_used_instances():
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
        MoeWorkspace,
    )

    ws = MoeWorkspace()
    dev = torch.device("cpu")
    buf_a = object()
    buf_b = object()
    buf_c = object()

    with patch.object(MoeWorkspace, "is_graph_context", return_value=True):
        assert (
            ws.get_or_update(
                "ns", dev, "k", is_usable=lambda _: True, build=lambda *_: buf_a
            )
            is buf_a
        )
    assert (
        ws.get_or_update(
            "ns", dev, "k", is_usable=lambda _: False, build=lambda *_: buf_b
        )
        is buf_b
    )
    assert ws._retired_graph_buffers == [buf_a]
    assert (
        ws.get_or_update(
            "ns", dev, "k", is_usable=lambda _: False, build=lambda *_: buf_c
        )
        is buf_c
    )
    assert ws._retired_graph_buffers == [buf_a]
