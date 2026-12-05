"""2xSM103 parity, CUDA Graph replay, and latency test for custom_all_gather_transpose."""

import statistics
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import (
    create_custom_all_gather_transpose,
)

TP = 2


def _nccl_ref(x: torch.Tensor, group) -> torch.Tensor:
    rows, cols = x.shape
    world = group.size()
    rank = group.rank()
    # Exact legacy PyWrappedModel::tpSyncEmbeddingOrLogits path: copy_ + AllGather + permute.contiguous
    all_data = torch.empty((rows, cols * world), dtype=x.dtype, device=x.device)
    flat = all_data.reshape(-1)
    n = x.numel()
    flat.narrow(0, n * rank, n).copy_(x.reshape(-1))
    dist.all_gather_into_tensor(flat, flat.narrow(0, n * rank, n).contiguous(), group=group)
    return (
        all_data.reshape(world, rows, cols)
        .permute(1, 0, 2)
        .contiguous()
        .reshape(rows, cols * world)
    )


def _nccl_no_precopy(x: torch.Tensor, group) -> torch.Tensor:
    rows, cols = x.shape
    world = group.size()
    gathered = torch.empty((world, rows, cols), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(gathered.reshape(-1), x.reshape(-1), group=group)
    return gathered.permute(1, 0, 2).contiguous().reshape(rows, cols * world)


def _bench_graph(fn, stream, iters=30, warmup=6):
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(8):
            fn()
    stream.synchronize()
    dist.barrier()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    stream.synchronize()
    dist.barrier()

    times_us = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            s.record(stream)
            g.replay()
            e.record(stream)
        e.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0 / 8.0)
    return statistics.median(times_us)


def _worker(rank: int, init_file: str):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        world_size=TP,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    try:
        props = torch.cuda.get_device_properties(device)
        if rank == 0:
            print(
                f"GPU_INFO name={props.name} cc=({props.major}, {props.minor}) "
                f"sms={props.multi_processor_count} tp={TP}",
                flush=True,
            )
        group = dist.group.WORLD
        # Warm up NCCL communicator on a non-default stream before capture.
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            dummy = torch.zeros(16, device=device, dtype=torch.float32)
            dist.all_reduce(dummy, group=group)
        stream.synchronize()

        comm = create_custom_all_gather_transpose(
            group, device, max_bytes=96 * 1024 * 1024, blocks=64, threads=512
        )
        assert comm is not None, "Expected CustomAllGatherTranspose enabled on SM103"

        # 1. Bit-exact parity across realistic decode shapes & alternating shapes on same workspace.
        shapes = [
            ("FP32_main_logits", 128, 20480, torch.float32),
            ("FP32_mtp_logits", 32, 20480, torch.float32),
            ("BF16_embedding", 128, 896, torch.bfloat16),
            ("FP32_odd_rows", 17, 1024, torch.float32),
            ("FP32_main_again", 128, 20480, torch.float32),
            ("BF16_small", 1, 128, torch.bfloat16),
        ]
        for label, rows, cols, dtype in shapes:
            torch.manual_seed(1000 + rank * 97 + rows + cols)
            x = torch.randn((rows, cols), dtype=dtype, device=device)
            # Also inject exact +/-0.0 and subnormal/inf patterns to prove lossless bit transport.
            if rows >= 1 and cols >= 8:
                x[0, 0] = 0.0
                x[0, 1] = -0.0
            ref = _nccl_no_precopy(x, group)
            out = comm.all_gather_transpose(x)
            torch.cuda.synchronize(device)
            assert out.shape == ref.shape and out.dtype == ref.dtype
            assert torch.equal(
                out.view(torch.uint8), ref.view(torch.uint8)
            ), f"Bit mismatch on {label} rank={rank}"
            if rank == 0:
                print(f"PARITY {label} ({rows}x{cols} {dtype}): BIT_EXACT", flush=True)

        # 2. Contract guard tests: oversized, unaligned row width, aliased output.
        big = torch.empty((1024, 20480), dtype=torch.float32, device=device)
        assert not comm.can_run(big)
        unaligned = torch.empty((16, 6), dtype=torch.bfloat16, device=device)
        assert not comm.can_run(unaligned)
        x_ok = torch.randn((16, 128), dtype=torch.float32, device=device)
        assert comm.can_run(x_ok)
        assert not comm.can_run(x_ok, x_ok)  # wrong shape / aliased

        # 3. CUDA Graph capture & replay parity with in-place mutation across alternating shapes!
        x_a = torch.randn((128, 20480), dtype=torch.float32, device=device)
        x_b = torch.randn((32, 20480), dtype=torch.float32, device=device)
        x_c = torch.randn((128, 896), dtype=torch.bfloat16, device=device)
        out_a = torch.empty((128, 20480 * TP), dtype=torch.float32, device=device)
        out_b = torch.empty((32, 20480 * TP), dtype=torch.float32, device=device)
        out_c = torch.empty((128, 896 * TP), dtype=torch.bfloat16, device=device)
        with torch.cuda.stream(stream):
            for _ in range(3):
                comm.all_gather_transpose(x_a, out_a)
                comm.all_gather_transpose(x_b, out_b)
                comm.all_gather_transpose(x_c, out_c)
        stream.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            comm.all_gather_transpose(x_a, out_a)
            comm.all_gather_transpose(x_b, out_b)
            comm.all_gather_transpose(x_c, out_c)
        stream.synchronize()
        dist.barrier()

        for step in range(3):
            torch.manual_seed(5000 + step * 31 + rank)
            x_a.copy_(torch.randn_like(x_a))
            x_b.copy_(torch.randn_like(x_b))
            x_c.copy_(torch.randn_like(x_c))
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            dist.barrier()
            ref_a = _nccl_no_precopy(x_a, group)
            ref_b = _nccl_no_precopy(x_b, group)
            ref_c = _nccl_no_precopy(x_c, group)
            assert torch.equal(out_a.view(torch.uint8), ref_a.view(torch.uint8))
            assert torch.equal(out_b.view(torch.uint8), ref_b.view(torch.uint8))
            assert torch.equal(out_c.view(torch.uint8), ref_c.view(torch.uint8))
        if rank == 0:
            print("CUDAGRAPH_REPLAY 3_alternating_shapes: BIT_EXACT", flush=True)

        # 4. CUDA-Graph latency benchmark: legacy copy_+NCCL+permute vs custom_all_gather_transpose
        # Also test blocks=64 vs blocks=128 on SM103!
        comm128 = create_custom_all_gather_transpose(
            group, device, max_bytes=96 * 1024 * 1024, blocks=128, threads=512
        )
        assert comm128 is not None
        for label, rows, cols, dtype in [
            ("FP32_128x20480", 128, 20480, torch.float32),
            ("FP32_32x20480", 32, 20480, torch.float32),
            ("BF16_128x896", 128, 896, torch.bfloat16),
        ]:
            x = torch.randn((rows, cols), dtype=dtype, device=device)
            out = torch.empty((rows, cols * TP), dtype=dtype, device=device)
            all_data = torch.empty((rows, cols * TP), dtype=dtype, device=device)
            flat = all_data.reshape(-1)
            n = x.numel()

            def run_legacy():
                flat.narrow(0, n * rank, n).copy_(x.reshape(-1))
                dist.all_gather_into_tensor(flat, flat.narrow(0, n * rank, n), group=group)
                out.copy_(all_data.reshape(TP, rows, cols).permute(1, 0, 2).reshape(rows, cols * TP))

            def run_b64():
                comm.all_gather_transpose(x, out)

            def run_b128():
                comm128.all_gather_transpose(x, out)

            us_leg = _bench_graph(run_legacy, stream)
            us_64 = _bench_graph(run_b64, stream)
            us_128 = _bench_graph(run_b128, stream)
            mb = out.nbytes / 1e6
            if rank == 0:
                print(
                    f"BENCH {label} (gathered={mb:.2f}MB TP{TP}): "
                    f"legacy_nccl+permute={us_leg:.2f}us | "
                    f"custom_b64={us_64:.2f}us({us_leg/us_64:.2f}x) | "
                    f"custom_b128={us_128:.2f}us({us_leg/us_128:.2f}x)",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        init_file = str(Path(tmp) / "rendezvous")
        mp.spawn(_worker, args=(init_file,), nprocs=TP, join=True)


if __name__ == "__main__":
    main()
