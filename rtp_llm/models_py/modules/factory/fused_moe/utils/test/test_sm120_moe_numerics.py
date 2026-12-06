"""Executor numerics against unpacked FP4 weights and ordinary matmuls."""

import hashlib
import os
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.quant_layouts import FP4_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
    FlashInferDecodeExperts,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4 import (
    GroupedFp4Executor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import flashinfer_decode
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode import (
    flashinfer_decode_available,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.graph_decode import (
    fp32_peer_sum,
    query_flashinfer_decode_workspace_bytes,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.weight_adapter import (
    adapt_split_moe_weights,
)
from rtp_llm.models_py.triton_kernels.moe.silu_mul_fp8_quant import (
    silu_mul_fp8_quant_packed_g32,
)
from rtp_llm.resident_weights import (
    GLOBAL_SCOPE,
    ResidentWeights,
    WeightDict,
    resident_weights_of,
    store,
)
from rtp_llm.utils.model_weight import W


def test_grouped_fp4_warmup_uses_eager_and_capture_uses_topk():
    executor = GroupedFp4Executor.__new__(GroupedFp4Executor)
    torch.nn.Module.__init__(executor)
    executor.cfg = SimpleNamespace(physical_expert_num=4)
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    weights = torch.ones((2, 1), dtype=torch.float32)
    indices = torch.zeros((2, 1), dtype=torch.int64)
    with (
        patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}),
        patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4._stream_is_capturing",
            return_value=False,
        ),
        patch.object(executor, "forward_eager", return_value="eager") as eager,
        patch.object(executor, "_forward_capture_topk", return_value="capture") as cap,
    ):
        assert executor.forward(x, weights, indices) == "eager"
        eager.assert_called_once()
        cap.assert_not_called()

    with (
        patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4._stream_is_capturing",
            return_value=True,
        ),
        patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4.recompute_topk_ids_sum_expert_count",
            return_value=(indices, torch.zeros(4, dtype=torch.int32)),
        ),
        patch.object(executor, "forward_eager", return_value="eager") as eager,
        patch.object(executor, "_forward_capture_topk", return_value="capture") as cap,
    ):
        assert executor.forward(x, weights, indices) == "capture"
        cap.assert_called_once()
        eager.assert_not_called()


def _weights(experts, dim, inter, layout):
    weights, dense = {}, []
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    for w_key, s_key, out_dim, in_dim in (
        (W.moe_w1, W.moe_s1, 2 * inter, dim),
        (W.moe_w2, W.moe_s2, dim, inter),
    ):
        packed = torch.randint(
            0, 256, (experts, out_dim, in_dim // 2), dtype=torch.uint8, device="cuda"
        )
        scales = torch.randint(
            119, 124, (experts, out_dim, in_dim // 32), dtype=torch.uint8, device="cuda"
        )
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
        expanded_scales = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
        dense.append(table[codes] * expanded_scales)
        weights[w_key] = packed.view(torch.int8)
        weights[s_key] = scales.view(torch.float8_e8m0fnu)
    if layout == "up_gate":
        for key in (W.moe_w1, W.moe_s1):
            value = weights[key]
            weights[key] = torch.cat(
                (
                    value[:, inter:].view(torch.uint8),
                    value[:, :inter].view(torch.uint8),
                ),
                dim=1,
            ).view(value.dtype)
    return weights, dense


def _reference(x, weights, ids, dense, limit):
    w13, w2 = dense
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(w13.size(0)):
        rows, slots = torch.where((ids == expert) & (weights != 0))
        if rows.numel() == 0:
            continue
        gate, up = F.linear(x[rows].float(), w13[expert]).chunk(2, -1)
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        hidden = F.silu(gate) * up
        output = F.linear(hidden, w2[expert]) * weights[rows, slots, None]
        result.index_add_(0, rows, output)
    return result


@pytest.mark.parametrize("layout", ["gate_up", "up_gate"])
@pytest.mark.parametrize("rows", [1, 3, 129, 4097])
@pytest.mark.parametrize("limit", [0.0, 1.5])
def test_executor_matches_unpacked_reference(layout, rows, limit):
    torch.manual_seed(1729)
    experts, dim, inter, topk = 16, 512, 512, 6
    cfg = SimpleNamespace(
        physical_expert_num=experts,
        n_routed_experts=experts,
        n_activated_experts=topk,
        dim=dim,
        moe_inter_dim=inter,
        moe_w1_layout=layout,
        swiglu_limit=limit,
        max_tokens_per_rank=rows,
    )
    layer_weights, dense = _weights(experts, dim, inter, layout)
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    ids = torch.arange(topk, device="cuda").expand(rows, -1).clone()
    weights = torch.rand(rows, topk, device="cuda") / topk
    # Expert zero sees every token; ten experts see none. Masked slots must
    # contribute nothing, including when a valid expert id has zero weight.
    ids[:, -1] = -1
    weights[:, -2] = 0
    if rows > 1:
        weights[1] = 0
    expected = _reference(x, weights, ids, dense, cfg.swiglu_limit)
    executor = GroupedFp4Executor.__new__(GroupedFp4Executor)
    torch.nn.Module.__init__(executor)
    executor.cfg = cfg
    executor.setup_weights(layer_weights)
    forward = executor.forward

    def check(actual):
        assert torch.isfinite(actual).all()
        # This is an unquantized reference; the executor rounds activations
        # to FP8 and GEMM outputs to BF16. Bound relative aggregate error.
        error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-10)
        assert error < 0.08, (rows, layout, error.item())
        if rows > 1:
            torch.testing.assert_close(
                actual[1], torch.zeros_like(actual[1]), rtol=0, atol=0
            )

    check(forward(x, weights, ids))
    if rows <= 3:
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            check(executor._forward_capture_topk(x, weights, ids))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward(x, weights, ids)
        captured.fill_(float("nan"))
        graph.replay()
        check(captured)
        graph.reset()


def test_grouped_fp4_supports_128_inter_dim():
    torch.manual_seed(17)
    experts, dim, inter, topk, rows = 8, 512, 128, 4, 5
    cfg = SimpleNamespace(
        physical_expert_num=experts,
        n_routed_experts=experts,
        n_activated_experts=topk,
        dim=dim,
        moe_inter_dim=inter,
        moe_w1_layout="gate_up",
        swiglu_limit=0.0,
        max_tokens_per_rank=rows,
    )
    layer_weights, dense = _weights(experts, dim, inter, "gate_up")
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    ids = torch.arange(topk, device="cuda").expand(rows, -1).clone()
    weights = torch.rand(rows, topk, device="cuda") / topk
    expected = _reference(x, weights, ids, dense, cfg.swiglu_limit)
    executor = GroupedFp4Executor.__new__(GroupedFp4Executor)
    torch.nn.Module.__init__(executor)
    executor.cfg = cfg
    executor.setup_weights(layer_weights)
    actual = executor.forward_eager(x, weights, ids)
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-10)
    assert error < 0.08, error.item()


def test_grouped_fp4_eager_bit_reverse_output_rank_count_and_large_g32_invariance():
    torch.manual_seed(20261209)
    experts, dim, inter, topk, rows = 8, 512, 512, 4, 8
    cfg = SimpleNamespace(
        physical_expert_num=experts,
        n_routed_experts=experts,
        n_activated_experts=topk,
        dim=dim,
        moe_inter_dim=inter,
        moe_w1_layout="gate_up",
        swiglu_limit=10.0,
        max_tokens_per_rank=rows,
    )
    layer_weights, _ = _weights(experts, dim, inter, "gate_up")
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="cuda") * 0.25
    ids = torch.arange(topk, device="cuda").expand(rows, -1).clone()
    weights = torch.rand(rows, topk, device="cuda") / topk
    executor = GroupedFp4Executor.__new__(GroupedFp4Executor)
    torch.nn.Module.__init__(executor)
    executor.cfg = cfg
    executor.setup_weights(layer_weights)

    plain = executor.forward_eager(x, weights, ids, output_rank_count=1)
    sharded = executor.forward_eager(x, weights, ids, output_rank_count=4)
    shard_rows = rows // 4
    expected_sharded = torch.cat(
        [
            plain[0 * shard_rows : 1 * shard_rows],
            plain[2 * shard_rows : 3 * shard_rows],
            plain[1 * shard_rows : 2 * shard_rows],
            plain[3 * shard_rows : 4 * shard_rows],
        ],
        dim=0,
    )
    torch.testing.assert_close(sharded, expected_sharded, rtol=0, atol=0)

    # Verify g32 fused SiLU+FP8 quant stays invariant across the >4Mi element threshold.
    gate_up_large = torch.randn((1025, 2 * 4096), dtype=torch.bfloat16, device="cuda")
    q_small, s_small = silu_mul_fp8_quant_packed_g32(
        gate_up_large[:1].contiguous(), clamp_limit=10.0
    )
    q_large, s_large = silu_mul_fp8_quant_packed_g32(gate_up_large, clamp_limit=10.0)
    torch.testing.assert_close(q_large[:1], q_small, rtol=0, atol=0)
    torch.testing.assert_close(s_large[:1], s_small, rtol=0, atol=0)


def test_silu_mul_fp8_quant_packed_g32_overflow_preserves_finite_neighbor():
    gate_up = torch.zeros((1, 256), dtype=torch.bfloat16, device="cuda")
    # Group 0 lane 0 overflows BF16 SwiGLU to +inf; lane 1 stays exact at 2**122.
    gate_up[0, 0] = 1.0e20
    gate_up[0, 128] = 1.0e20
    gate_up[0, 1] = 2.0**61
    gate_up[0, 129] = 2.0**61

    q, scales = silu_mul_fp8_quant_packed_g32(gate_up, clamp_limit=None)
    assert torch.isfinite(q.float()).all()
    byte0 = int(scales[0, 0].item()) & 0xFF
    assert byte0 == 254
    reconstructed = float(q[0, 1].float().item()) * (2.0 ** (byte0 - 127))
    assert reconstructed == 2.0**122


class _ModelWeights:
    """Weakref-able container matching the attributes ResidentWeights binds."""

    def __init__(self, layers, global_weights):
        self.weights = layers
        self.global_weights = global_weights


def _tensor_digest(tensor: torch.Tensor) -> str:
    flat = tensor.detach().reshape(-1).clone()
    storage = flat.untyped_storage()
    raw = (
        torch.empty(0, dtype=torch.uint8, device=flat.device)
        .set_(storage, 0, (storage.nbytes(),), (1,))
        .cpu()
        .numpy()
        .tobytes()
    )
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _private_resident_store():
    prev_store = (
        os.environ["RTP_LLM_RESIDENT_STORE"]
        if "RTP_LLM_RESIDENT_STORE" in os.environ
        else None
    )
    os.environ["RTP_LLM_RESIDENT_STORE"] = (
        f"rtp_llm_sm120_resident_test.{uuid.uuid4().hex}"
    )
    store_name = store.default_store_name()
    store.ensure_running(store_name, owner_pid=os.getpid())
    try:
        yield store_name
    finally:
        try:
            store.stop_store(store_name)
        except ConnectionRefusedError:
            pass
        if prev_store is None:
            os.environ.pop("RTP_LLM_RESIDENT_STORE", None)
        else:
            os.environ["RTP_LLM_RESIDENT_STORE"] = prev_store


def _make_split_moe_weights(experts: int, dim: int, inter: int) -> dict:
    def packed(out_dim: int, in_dim: int) -> torch.Tensor:
        return torch.randint(
            0, 256, (experts, out_dim, in_dim // 2), dtype=torch.uint8, device="cuda"
        ).view(torch.int8)

    def scale(out_dim: int, in_dim: int) -> torch.Tensor:
        return torch.randint(
            119, 124, (experts, out_dim, in_dim // 32), dtype=torch.uint8, device="cuda"
        ).view(torch.float8_e8m0fnu)

    return {
        "cp.router": torch.randn(experts, dim, dtype=torch.bfloat16, device="cuda"),
        "cp.routed_gate": packed(inter, dim),
        "cp.routed_up": packed(inter, dim),
        "cp.routed_gate_scale": scale(inter, dim),
        "cp.routed_up_scale": scale(inter, dim),
        "cp.routed_down": packed(dim, inter),
        "cp.routed_down_scale": scale(dim, inter),
    }


def _executor_weight_digests(executor) -> tuple[str, ...]:
    if type(executor) is GroupedFp4Executor:
        tensors = (executor._w13, executor._w2, executor._s13, executor._s2)
    else:
        tensors = (executor._w13, executor._w2, executor._s13_sm120, executor._s2_sm120)
    return tuple(_tensor_digest(t) for t in tensors)


def _run_flashinfer_decode_experts(
    experts: FlashInferDecodeExperts,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    from flashinfer import mxfp8_quantize

    n_rows, hidden = int(x.size(0)), int(x.size(1))
    x_q, scale = mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=False)
    x_sf = scale.view(torch.uint8).reshape(n_rows, hidden // FP4_BLOCK)
    total_experts = experts.cfg.n_routed_experts * experts._ep_size
    local_start = experts._ep_rank * experts.cfg.n_routed_experts
    ids_i32 = ids.to(torch.int32)
    weights_f = weights.float()
    in_shard = (
        (ids_i32 >= local_start)
        & (ids_i32 < local_start + experts.cfg.n_routed_experts)
        & (weights_f != 0)
    )
    w_shard = torch.where(in_shard, weights_f, 0.0)
    ids_shard = torch.where(in_shard, ids_i32, -1)
    out = torch.empty((n_rows, hidden), dtype=torch.bfloat16, device=x.device)
    ws_bytes = query_flashinfer_decode_workspace_bytes(
        n_rows,
        hidden,
        experts.cfg.moe_inter_dim,
        total_experts,
        int(w_shard.size(1)),
        world=experts._ep_size,
        ep_rank=experts._ep_rank,
        device=x.device,
    )
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=x.device)
    return experts.forward_quantized_bf16(
        x_q,
        x_sf,
        w_shard,
        ids_shard,
        output=out,
        workspace_buffer=ws,
        tune_max_num_tokens=n_rows,
    )


def _run_executor(
    executor, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    if type(executor) is FlashInferDecodeExperts:
        return _run_flashinfer_decode_experts(executor, x, weights, ids)
    return executor.forward(x, weights, ids)


def _instantiate_sm120_executor(executor_cls, cfg, layer_weights):
    try:
        _ = executor_cls.setup_weights
        has_setup_weights = True
    except AttributeError:
        has_setup_weights = False
    if has_setup_weights:
        executor = executor_cls.__new__(executor_cls)
        torch.nn.Module.__init__(executor)
        executor.cfg = cfg
        executor.setup_weights(layer_weights)
        return executor
    return executor_cls(cfg, layer_weights)


def _run_resident_round_trip(
    executor_cls,
    raw_weights: dict,
    *,
    fingerprint: dict,
    prepare_layer=None,
    assert_cold_layer=None,
):
    experts, dim, inter, topk = 16, 512, 512, 6
    cfg = SimpleNamespace(
        physical_expert_num=experts,
        n_routed_experts=experts,
        n_activated_experts=topk,
        dim=dim,
        moe_inter_dim=inter,
        moe_w1_layout="gate_up",
        swiglu_limit=0.0,
        max_tokens_per_rank=8,
    )
    x = torch.randn(4, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    ids = torch.arange(topk, device="cuda").expand(4, -1).contiguous()
    wts = torch.full((4, topk), 1.0 / topk, dtype=torch.float32, device="cuda")

    with _private_resident_store() as store_name:
        cold_mgr = ResidentWeights("target", 0, dict(fingerprint), False)
        assert cold_mgr.ensure_store_running()
        mw = _ModelWeights(
            [WeightDict(0, raw_weights)],
            WeightDict(GLOBAL_SCOPE, {}),
        )
        cold_mgr.move_to_vmm(mw)
        cold_layer = mw.weights[0]
        if assert_cold_layer is not None:
            assert_cold_layer(cold_layer)
        if prepare_layer is not None:
            prepare_layer(cold_layer, inter)
        cold_exec = _instantiate_sm120_executor(executor_cls, cfg, cold_layer)

        cold_out = _run_executor(cold_exec, x, wts, ids).clone()
        assert cold_out.float().abs().mean().item() > 1e-3
        cold_digests = _executor_weight_digests(cold_exec)
        cold_mgr.finalize()
        assert (
            f"{torch.cuda.get_device_properties(0).uuid}/target"
            in store.list_store(store_name).slots
        )
        del cold_exec, cold_layer, mw

        hot_mgr = ResidentWeights("target", 0, dict(fingerprint), False)
        assert hot_mgr.ensure_store_running()
        restored = hot_mgr.attach()
        assert restored is not None
        hot_mw = _ModelWeights([{}], {})
        for item in restored:
            target = (
                hot_mw.global_weights
                if item.scope == GLOBAL_SCOPE
                else hot_mw.weights[item.scope]
            )
            target[item.name] = item.tensor
        hot_mgr.bind(hot_mw)
        hot_layer = hot_mw.weights[0]
        if prepare_layer is not None:
            prepare_layer(hot_layer, inter)
        assert W.moe_s1 not in hot_layer and W.moe_s2 not in hot_layer
        hot_w1_ptr = hot_layer[W.moe_w1].data_ptr() if W.moe_w1 in hot_layer else None
        if prepare_layer is not None or executor_cls is FlashInferDecodeExperts:
            assert W.moe_w1 not in hot_layer
        else:
            assert hot_w1_ptr is not None

        with (
            patch.object(
                GroupedFp4Executor,
                "_build_weights",
                side_effect=AssertionError("builder must not run on resident restart"),
            ),
            patch.object(
                flashinfer_decode,
                "build_flashinfer_fp4_weights",
                side_effect=AssertionError("builder must not run on resident restart"),
            ),
        ):
            hot_exec = _instantiate_sm120_executor(executor_cls, cfg, hot_layer)
        if hot_w1_ptr is not None:
            assert hot_exec._w13.data_ptr() == hot_w1_ptr
        hot_mgr.finalize()
        assert _executor_weight_digests(hot_exec) == cold_digests
        hot_out = _run_executor(hot_exec, x, wts, ids)
        assert _tensor_digest(hot_out) == _tensor_digest(cold_out)


@pytest.mark.parametrize(
    "executor_cls",
    [GroupedFp4Executor, FlashInferDecodeExperts],
)
def test_sm120_executors_replay_resident_weights(executor_cls):
    torch.manual_seed(20261125)
    names = {
        "router": "cp.router",
        "routed_gate": "cp.routed_gate",
        "routed_up": "cp.routed_up",
        "routed_gate_scale": "cp.routed_gate_scale",
        "routed_up_scale": "cp.routed_up_scale",
        "routed_down": "cp.routed_down",
        "routed_down_scale": "cp.routed_down_scale",
    }
    _run_resident_round_trip(
        executor_cls,
        _make_split_moe_weights(16, 512, 512),
        fingerprint={"model_type": "deepseek_v4", "executor": executor_cls.__name__},
        prepare_layer=lambda layer, inter: adapt_split_moe_weights(
            layer, inter, 0, names
        ),
    )


def test_grouped_fp4_replays_direct_vmm_gate_up_weights():
    torch.manual_seed(20261126)
    layer_weights, _ = _weights(16, 512, 512, "gate_up")
    _run_resident_round_trip(
        GroupedFp4Executor,
        layer_weights,
        fingerprint={
            "model_type": "deepseek_v4",
            "executor": "GroupedFp4ExecutorDirectVmm",
        },
        assert_cold_layer=lambda layer: _assert_vmm_backed(layer[W.moe_w1]),
    )


def _assert_vmm_backed(tensor: torch.Tensor) -> None:
    assert resident_weights_of(tensor) is not None


def test_flashinfer_decode_experts_numerics_and_edge_cases():
    if not (torch.cuda.is_available() and flashinfer_decode_available()):
        pytest.skip("Requires SM120 FlashInfer decode kernels")
    from flashinfer import mxfp8_quantize

    torch.manual_seed(20261129)
    world, experts_per_rank, dim, inter, topk, rows = 4, 4, 512, 512, 6, 16
    total_experts = world * experts_per_rank
    layer_weights, dense = _weights(total_experts, dim, inter, "gate_up")

    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="cuda") * 0.25
    # Mix split-rank experts across [0..15] and -1 invalid slots.
    ids = (
        torch.tensor([0, 1, 4, 5, 9, 10], dtype=torch.int64, device="cuda")
        .expand(rows, topk)
        .clone()
    )
    weights = (
        torch.tensor(
            [0.3, 0.2, 0.5, -0.5, 0.25, 0.15], dtype=torch.float32, device="cuda"
        )
        .expand(rows, topk)
        .clone()
    )
    ids[3:, -1] = -1
    expected = _reference(x, weights, ids, dense, limit=10.0)

    rank_partials = []
    for ep_rank in range(world):
        start = ep_rank * experts_per_rank
        end = start + experts_per_rank
        shard_weights = {
            W.moe_w1: layer_weights[W.moe_w1][start:end].clone(),
            W.moe_s1: layer_weights[W.moe_s1][start:end].clone(),
            W.moe_w2: layer_weights[W.moe_w2][start:end].clone(),
            W.moe_s2: layer_weights[W.moe_s2][start:end].clone(),
        }
        cfg = SimpleNamespace(
            n_routed_experts=experts_per_rank,
            local_expert_start=start,
            n_activated_experts=topk,
            dim=dim,
            moe_inter_dim=inter,
            moe_w1_layout="gate_up",
            swiglu_limit=10.0,
        )
        experts = FlashInferDecodeExperts(
            cfg, shard_weights, ep_size=world, ep_rank=ep_rank
        )
        partial = _run_flashinfer_decode_experts(experts, x, weights, ids)
        assert partial.dtype == torch.bfloat16
        assert torch.isfinite(partial).all()
        rank_partials.append(partial)

    combined = torch.empty((rows, dim), dtype=torch.float32, device="cuda")
    fp32_peer_sum(torch.cat(rank_partials, dim=0), world, combined)
    error = (combined - expected).norm() / expected.norm().clamp_min(1e-10)
    assert (
        error < 0.08
    ), f"SM120 fixed EP combined relative error too high: {error.item()}"

    # Masked invalid slots (-1 expert ID or 0.0 weight on owned expert) produce exact zeros.
    cfg_r1 = SimpleNamespace(
        n_routed_experts=experts_per_rank,
        local_expert_start=experts_per_rank,
        n_activated_experts=topk,
        dim=dim,
        moe_inter_dim=inter,
        moe_w1_layout="gate_up",
        swiglu_limit=10.0,
    )
    r1_slice = {
        W.moe_w1: layer_weights[W.moe_w1][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_s1: layer_weights[W.moe_s1][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_w2: layer_weights[W.moe_w2][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_s2: layer_weights[W.moe_s2][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
    }
    experts_r1 = FlashInferDecodeExperts(cfg_r1, r1_slice, ep_size=world, ep_rank=1)
    masked_ids = torch.full((rows, topk), -1, dtype=torch.int64, device="cuda")
    masked_ids[:, :2] = 5
    masked_w = torch.zeros((rows, topk), dtype=torch.float32, device="cuda")
    torch.testing.assert_close(
        _run_flashinfer_decode_experts(experts_r1, x, masked_w, masked_ids),
        torch.zeros((rows, dim), dtype=torch.bfloat16, device="cuda"),
        rtol=0,
        atol=0,
    )

    # CUDA graph capture & replay with half-padded -1 rows and all--1 idle rank.
    x_q, x_sf_raw = mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=False)
    x_sf = x_sf_raw.view(torch.uint8).reshape(rows, dim // 32).clone()
    ids_i32 = ids.to(torch.int32)
    in_r1 = (
        (ids_i32 >= experts_per_rank)
        & (ids_i32 < 2 * experts_per_rank)
        & (weights != 0)
    )
    w_buf = torch.where(in_r1, weights, 0.0).contiguous()
    id_buf = torch.where(in_r1, ids_i32, -1).contiguous()
    out_buf = torch.empty((rows, dim), dtype=torch.bfloat16, device="cuda")
    ws_bytes = query_flashinfer_decode_workspace_bytes(
        rows, dim, inter, total_experts, topk, world=world, ep_rank=1, device=x.device
    )
    ws_buf = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
    experts_r1.forward_quantized_bf16(
        x_q,
        x_sf,
        w_buf,
        id_buf,
        output=out_buf,
        workspace_buffer=ws_buf,
        tune_max_num_tokens=rows,
    )
    ref_r1_valid = out_buf[: rows // 2].clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        experts_r1.forward_quantized_bf16(
            x_q,
            x_sf,
            w_buf,
            id_buf,
            output=out_buf,
            workspace_buffer=ws_buf,
            tune_max_num_tokens=rows,
        )

    # Half-padded replay: tail rows masked with -1 / 0.0 must be zeroed in output.
    id_buf[rows // 2 :].fill_(-1)
    w_buf[rows // 2 :].fill_(0.0)
    out_buf.fill_(77.0)
    graph.replay()
    assert torch.isfinite(out_buf).all()
    torch.testing.assert_close(out_buf[: rows // 2], ref_r1_valid, rtol=0, atol=0)
    torch.testing.assert_close(
        out_buf[rows // 2 :],
        torch.zeros((rows - rows // 2, dim), dtype=torch.bfloat16, device="cuda"),
        rtol=0,
        atol=0,
    )

    # All--1 idle rank replay: entire rank output must be exact zero.
    id_buf.fill_(-1)
    w_buf.fill_(0.0)
    out_buf.fill_(55.0)
    graph.replay()
    torch.testing.assert_close(
        out_buf,
        torch.zeros((rows, dim), dtype=torch.bfloat16, device="cuda"),
        rtol=0,
        atol=0,
    )
    graph.reset()

    # Asymmetric swiglu_limit=10.0 clamps large gate activations relative to unlimited.
    x_large = x * 8.0
    cfg_nolim = SimpleNamespace(**vars(cfg_r1))
    cfg_nolim.swiglu_limit = 0.0
    r1_nolim_weights = {
        W.moe_w1: layer_weights[W.moe_w1][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_s1: layer_weights[W.moe_s1][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_w2: layer_weights[W.moe_w2][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
        W.moe_s2: layer_weights[W.moe_s2][
            experts_per_rank : 2 * experts_per_rank
        ].clone(),
    }
    experts_r1_nolim = FlashInferDecodeExperts(
        cfg_nolim, r1_nolim_weights, ep_size=world, ep_rank=1
    )
    out_lim = _run_flashinfer_decode_experts(
        experts_r1, x_large, w_buf.zero_() + 0.5, torch.full_like(id_buf, 5)
    )
    out_nolim = _run_flashinfer_decode_experts(
        experts_r1_nolim,
        x_large,
        torch.full_like(w_buf, 0.5),
        torch.full_like(id_buf, 5),
    )
    assert (out_lim.float() - out_nolim.float()).abs().max().item() > 1e-2


def test_eager_hash_gate_clamps_oob_token_ids():
    import rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate as gate_mod
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import Gate

    torch.manual_seed(20261207)
    rows, experts, topk = 6, 32, 6
    tid2eid = torch.stack(
        [torch.randperm(experts, device="cuda")[:topk] for _ in range(rows)]
    )
    gate = Gate(
        0,
        64,
        experts,
        topk,
        n_hash_layers=1,
        vocab_size=rows,
        score_func="sqrtsoftplus",
        route_scale=2.5,
        layer_weights={
            W.moe_gate: torch.randn(experts, 64, device="cuda", dtype=torch.bfloat16),
            W.moe_gate_tid2eid: tid2eid,
        },
    )
    scores = torch.randn((rows, experts), device="cuda", dtype=torch.bfloat16)
    scores[0, tid2eid[0]] = torch.tensor(
        [-18.0, -20.0, -22.0, -25.0, -17.0, -19.0],
        device="cuda",
        dtype=torch.bfloat16,
    )
    scores[1, tid2eid[1, 0]] = float("-inf")
    scores[1, tid2eid[1, 1:]] = 1.0
    unselected_2 = next(i for i in range(experts) if i not in set(tid2eid[2].tolist()))
    scores[2, unselected_2] = float("nan")
    unselected_3 = next(i for i in range(experts) if i not in set(tid2eid[3].tolist()))
    scores[3, unselected_3] = float("inf")

    x_zero = torch.zeros((rows, 64), device="cuda", dtype=torch.bfloat16)
    oob_ids = torch.tensor([-1, 1, 2, 3, rows + 5, -100], device="cuda")
    clamped_ids = oob_ids.clamp(0, rows - 1)
    with (
        patch.object(gate, "_bf16_scores", return_value=scores),
        patch.object(gate_mod, "fused_sqrtsoftplus_hash_gate") as fused_spy,
        patch.dict(os.environ, {"MOE_GATE_FUSED": "1", "MOE_GATE_FP32": "0"}),
    ):
        oob_w, oob_idx = gate(x_zero, oob_ids)
        clamped_w, clamped_idx = gate(x_zero, clamped_ids)

    fused_spy.assert_not_called()
    assert torch.equal(oob_idx, clamped_idx)
    torch.testing.assert_close(oob_w, clamped_w, rtol=0, atol=0)
    assert oob_w[0].min().item() > 0.0
    assert oob_w[1, 0].item() == 0.0 and torch.isfinite(oob_w[1]).all().item()
    uniform = torch.full((topk,), 2.5 / topk, device="cuda")
    torch.testing.assert_close(oob_w[2], uniform, rtol=0, atol=0)
    torch.testing.assert_close(oob_w[3], uniform, rtol=0, atol=0)


def test_sqrtsoftplus_topk_gate_fused_underflow_and_nonfinite_fallback():
    import rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate as gate_mod
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import Gate
    from rtp_llm.models_py.triton_kernels.moe.gate_fused import fused_sqrtsoftplus_gate

    torch.manual_seed(20261208)
    rows, experts, topk = 4, 16, 4
    gate = Gate(
        0,
        64,
        experts,
        topk,
        score_func="sqrtsoftplus",
        route_scale=2.5,
        layer_weights={
            W.moe_gate: torch.randn(experts, 64, device="cuda", dtype=torch.bfloat16),
            W.moe_gate_bias: torch.zeros(experts, device="cuda", dtype=torch.float32),
        },
    )
    scores = torch.full((rows, experts), -30.0, device="cuda", dtype=torch.bfloat16)
    scores[0, :topk] = torch.tensor(
        [-25.0, -26.0, -27.0, -28.0], device="cuda", dtype=torch.bfloat16
    )
    scores[1, 0] = float("-inf")
    scores[1, 1:5] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.bfloat16
    )
    scores[2, 7] = float("nan")
    scores[3, 9] = float("inf")

    x_zero = torch.zeros((rows, 64), device="cuda", dtype=torch.bfloat16)
    with (
        patch.object(gate, "_bf16_scores", return_value=scores),
        patch.object(
            gate_mod, "fused_sqrtsoftplus_gate", wraps=fused_sqrtsoftplus_gate
        ) as fused_spy,
    ):
        with patch.dict(os.environ, {"MOE_GATE_FUSED": "0", "MOE_GATE_FP32": "0"}):
            ref_w, ref_ids = gate(x_zero, None)
        with patch.dict(os.environ, {"MOE_GATE_FUSED": "1", "MOE_GATE_FP32": "0"}):
            got_w, got_ids = gate(x_zero, None)
    assert fused_spy.call_count == 1
    assert torch.equal(got_ids[0], torch.arange(topk, device="cuda", dtype=torch.int64))
    assert torch.equal(got_ids[0], ref_ids[0])
    torch.testing.assert_close(got_w[0], ref_w[0], rtol=1e-5, atol=1e-5)
    assert got_w[0].min().item() > 0.0
    fallback_ids = torch.arange(topk, device="cuda", dtype=torch.int64)
    fallback_w = torch.full((topk,), 2.5 / topk, device="cuda", dtype=torch.float32)
    for row in (1, 2, 3):
        assert torch.equal(got_ids[row], fallback_ids)
        torch.testing.assert_close(got_w[row], fallback_w, rtol=0, atol=0)
    assert torch.isfinite(got_w).all().item()
    assert ((got_ids >= 0) & (got_ids < experts)).all().item()
