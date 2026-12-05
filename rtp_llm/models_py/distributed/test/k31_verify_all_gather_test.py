"""Check K3.1 TP4 Target Verify communication and its consumers."""

import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import create_custom_all_gather
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_comm_fusion import (
    DecodeNvfp4AllGather,
    decode_packet_capacity,
)
from rtp_llm.models_py.modules.kimi_k3.residual import KimiK3AttentionResidual

TP = 4
LOCAL_ROWS = (4, 16, 17, 24, 32, 132)
HIDDEN = 7168
GRAPH_WARMUPS = 4


def _capture(operation, stream):
    with torch.cuda.stream(stream):
        for _ in range(GRAPH_WARMUPS):
            operation()
    stream.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(2):
            output = operation()
    return graph, output


def _verify_layout(actual, reference, rows, has_index):
    def live_scales(activation):
        # CUTLASS stores each tile in row-bank order. Compare only live rows.
        return (
            activation.block_scales.view(-1, HIDDEN // 64, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(-1, HIDDEN // 16)[: rows * TP]
        )

    fp4, fp8, gate = actual
    ref_fp4, ref_fp8, ref_gate = reference
    torch.testing.assert_close(
        (fp4.values, fp4.scale, live_scales(fp4)),
        (ref_fp4.values, ref_fp4.scale, live_scales(ref_fp4)),
        rtol=0,
        atol=0,
    )
    if has_index:
        torch.testing.assert_close(
            (fp8[0].view(torch.uint8), fp8[1], gate),
            (ref_fp8[0].view(torch.uint8), ref_fp8[1], ref_gate),
            rtol=0,
            atol=0,
        )


def _verify_packed_projection(device, group):
    from rtp_llm.config.quant_config import ModelOptFp4Config
    from rtp_llm.models.kimi_k3.nvfp4_tensor import quantize_nvfp4_weight
    from rtp_llm.models_py.kernels.cuda.fp8_kernel import quant_weight_ue8m0_packed
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear import (
        CudaFp4GEMMLinear,
    )
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
        CudaFp8DeepGEMMLinear,
    )

    local_heads = 96 // TP
    head_width = local_heads * 128
    kda_logical_width = 4 * head_width + 128 + local_heads
    kda_width = (kda_logical_width + 31) // 32 * 32
    dsa_width = 1536 + 512 + 64 + head_width
    index_width = 128
    gate_columns = 3 * 32
    options = {"dtype": torch.bfloat16, "device": device}
    norm = torch.ones(HIDDEN, **options)
    residual = KimiK3AttentionResidual(norm, norm, 1e-5)
    quant_config = ModelOptFp4Config(
        bits=4, group_size=16, is_quanted=False, activation_scheme="dynamic"
    )

    def nvfp4_projection(width):
        weight = torch.randn(width, HIDDEN, **options) * 0.02
        codes, scales, scale = quantize_nvfp4_weight(weight)
        return CudaFp4GEMMLinear(
            codes, scales, quant_config=quant_config, weight_scale_2=scale
        )

    def index_projection():
        weight = torch.randn(index_width, HIDDEN, **options) * 0.02
        return CudaFp8DeepGEMMLinear(*quant_weight_ue8m0_packed(weight))

    def make_packet(rows, columns):
        packet = residual(
            torch.randn(rows, HIDDEN, **options),
            torch.empty((rows, 0, HIDDEN), **options),
            output_norm_weight=norm,
            output_norm_eps=1e-5,
            quantize_nvfp4=True,
            rowwise_nvfp4=True,
            decode_head_gate_columns=columns,
        )
        if columns:
            gate = packet.views()[2]
            gate.copy_(torch.randn_like(gate))
        return packet

    max_rows = max(LOCAL_ROWS)
    direct = create_custom_all_gather(
        group,
        device,
        max_m=max_rows * TP,
        k=HIDDEN,
        fp8=False,
        staging_only=False,
        packed_bytes=decode_packet_capacity(
            max_rows, HIDDEN, gate_columns, rowwise=True
        ),
    )
    if direct is None:
        raise RuntimeError("K3.1 packed AG test requires NVLink multicast")
    exchange = DecodeNvfp4AllGather(group, direct)
    nccl = DecodeNvfp4AllGather(group, None)
    index_stream = torch.cuda.Stream(device=device)
    capture_stream = torch.cuda.Stream(device=device)

    def project(packet, gather, projection, index):
        fp4, fp8, gate = gather(packet)
        if index is None:
            return projection.forward_quantized(fp4)
        # Verify issues input and key projections on separate streams.
        compute = torch.cuda.current_stream(device)
        index_stream.wait_stream(compute)
        with torch.cuda.stream(index_stream):
            key = index.forward_quantized(*fp8)
        value = projection.forward_quantized(fp4)
        compute.wait_stream(index_stream)
        return value, key, gate

    mixed_cases = {}
    for case, width, columns in (
        ("kda", kda_width, 0),
        ("dsa", dsa_width, gate_columns),
    ):
        projection = nvfp4_projection(width), index_projection() if columns else None
        for rows in LOCAL_ROWS:
            packet = make_packet(rows, columns)
            reference = exchange.gather_and_unpack(packet)
            layout = exchange.gather_gemm_layout(packet)
            if rows % 4:
                assert layout is None
                _verify_layout(exchange(packet), nccl(packet), rows, columns)
            elif layout is None:
                raise RuntimeError(
                    f"packed {case} GEMM-layout AG unavailable for {rows} rows"
                )
            else:
                _verify_layout(layout, reference, rows, columns)

            expected = project(packet, exchange.gather_and_unpack, *projection)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            graph, output = _capture(
                lambda: project(packet, exchange, *projection),
                capture_stream,
            )
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

            packet.wire.copy_(make_packet(rows, columns).wire)
            expected = project(packet, exchange.gather_and_unpack, *projection)
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            if rows == 16:
                mixed_cases[case] = packet, projection, expected

    kda_packet, kda_projection, kda_expected = mixed_cases["kda"]
    dsa_packet, dsa_projection, dsa_expected = mixed_cases["dsa"]
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    dist.barrier()
    mixed_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mixed_graph, stream=capture_stream):
        dsa_value, dsa_key, dsa_gate = project(dsa_packet, exchange, *dsa_projection)
        # The next layer may overwrite the gather workspace after its consumers.
        consumed_gate = dsa_gate.clone()
        kda_value = project(kda_packet, exchange, *kda_projection)
    for _ in range(2):
        mixed_graph.replay()
        torch.testing.assert_close(kda_value, kda_expected, rtol=0, atol=0)
        torch.testing.assert_close(
            (dsa_value, dsa_key, consumed_gate), dsa_expected, rtol=0, atol=0
        )


def _worker(rank, rendezvous):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError("expected SM103 for this target-verify comparison")
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=TP,
        timeout=timedelta(seconds=90),
    )
    try:
        group = dist.group.WORLD
        _verify_packed_projection(device, group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if torch.cuda.device_count() != TP:
        raise RuntimeError(
            f"expected {TP} CUDA devices, found {torch.cuda.device_count()}"
        )
    with tempfile.TemporaryDirectory(prefix="k31-ag-") as rendezvous_dir:
        rendezvous = (Path(rendezvous_dir) / "store").as_uri()
        mp.spawn(_worker, args=(rendezvous,), nprocs=TP)
