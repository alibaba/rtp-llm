"""4xSM103 (TP4) bit-exact parity, adversarial race probe, and launch sweep for push_reduce_scatter."""

import statistics
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import create_push_reduce_scatter
from rtp_llm.ops.compute_ops import rtp_llm_ops

TP = 4
HIDDEN = 7168


def _make_input(m: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    x = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    if m >= 4:
        x[0, :64] = 0.0
        x[1, :64] = -0.0
        x[2, :64] = 0.0
        x[3, :64] = -0.0
    return x


def _fp32_ref(x: torch.Tensor, group, rank: int) -> torch.Tensor:
    gathered = [torch.empty_like(x) for _ in range(TP)]
    dist.all_gather(gathered, x, group=group)
    local_m = x.shape[0] // TP
    acc = torch.zeros((local_m, x.shape[1]), dtype=torch.float32, device=x.device)
    for r in range(TP):
        acc += gathered[r][rank * local_m : (rank + 1) * local_m].float()
    return acc.to(torch.bfloat16)


def _bench_graph_chain(fn_list, stream, iters=40, warmup=8):
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            for fn in fn_list:
                fn()
    stream.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for fn in fn_list:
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
        times_us.append(s.elapsed_time(e) * 1000.0 / len(fn_list))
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
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            dummy = torch.zeros(16, device=device, dtype=torch.float32)
            dist.all_reduce(dummy, group=group)
        stream.synchronize()

        max_m = 256
        push_rs = create_push_reduce_scatter(group, device, max_m=max_m, n=HIDDEN)
        assert push_rs is not None, "PushReduceScatter unavailable"
        op = rtp_llm_ops.push_reduce_scatter

        # 1. Exact parity vs rank-ordered FP32 ref across M=4..256 (including +0/-0 and in-place slice!)
        for m in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
            x = _make_input(m, device, seed=100 + m * 13 + rank)
            ref = _fp32_ref(x, group, rank)
            out = torch.empty((m // TP, HIDDEN), dtype=torch.bfloat16, device=device)
            push_rs.reduce_scatter(x, out)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            # Also verify in-place output aliasing own shard input[rank*lm:(rank+1)*lm]
            x_ip = x.clone()
            lm = m // TP
            out_ip = x_ip[rank * lm : (rank + 1) * lm]
            push_rs.reduce_scatter(x_ip, out_ip)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_ip, ref, rtol=0, atol=0)
        if rank == 0:
            print("PARITY all_M_(4..256)_out_and_inplace: BIT_EXACT", flush=True)

        # 2. Adversarial odd-length (7-call) varying-M CUDA Graph + eager + asymmetric delay
        seq_m = [32, 128, 64, 256, 16, 192, 128]
        xs7 = [_make_input(m, device, seed=2000 + i * 31 + rank) for i, m in enumerate(seq_m)]
        outs7 = [torch.empty((m // TP, HIDDEN), dtype=torch.bfloat16, device=device) for m in seq_m]
        delay_a = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
        delay_b = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
        delay_c = torch.empty((512, 512), dtype=torch.bfloat16, device=device)

        with torch.cuda.stream(stream):
            torch.mm(delay_a, delay_b, out=delay_c)
            for _ in range(2):
                for x, o in zip(xs7, outs7):
                    push_rs.reduce_scatter(x, o)
        stream.synchronize()
        dist.barrier()

        g7 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g7, stream=stream):
            for idx, (x, o) in enumerate(zip(xs7, outs7)):
                push_rs.reduce_scatter(x, o)
                if rank == 1 and idx % 2 == 0:
                    torch.mm(delay_a, delay_b, out=delay_c)
        stream.synchronize()
        dist.barrier()

        x_eager = _make_input(64, device, seed=5000 + rank)
        o_eager = torch.empty((64 // TP, HIDDEN), dtype=torch.bfloat16, device=device)
        for step in range(10):
            for i, m in enumerate(seq_m):
                xs7[i].copy_(_make_input(m, device, seed=9000 + step * 100 + i * 7 + rank))
            x_eager.copy_(_make_input(64, device, seed=15000 + step * 13 + rank))
            with torch.cuda.stream(stream):
                g7.replay()
                push_rs.reduce_scatter(x_eager, o_eager)
                if rank == 2:
                    torch.mm(delay_a, delay_b, out=delay_c)
                g7.replay()
            stream.synchronize()
            dist.barrier()
            for i, (m, x, o) in enumerate(zip(seq_m, xs7, outs7)):
                torch.testing.assert_close(o, _fp32_ref(x, group, rank), rtol=0, atol=0)
            torch.testing.assert_close(o_eager, _fp32_ref(x_eager, group, rank), rtol=0, atol=0)
        if rank == 0:
            print("RACE_PROBE odd7_varM+eager_asymDelay_10iters: BIT_EXACT", flush=True)

        # 3. Latency benchmark + (blocks, threads) sweep for TP4 M=16..256
        for m in (16, 32, 64, 128, 192, 256):
            x = _make_input(m, device, seed=30000 + m + rank)
            o = torch.empty((m // TP, HIDDEN), dtype=torch.bfloat16, device=device)
            us_def = _bench_graph_chain(
                [lambda x=x, o=o: push_rs.reduce_scatter(x, o) for _ in range(16)],
                stream,
            )
            parts = []
            best_us = us_def
            best_cfg = "default"
            for blks, thds in ((64, 128), (96, 128), (128, 128), (96, 256), (128, 256), (144, 256), (96, 512), (128, 512), (144, 512)):
                us = _bench_graph_chain(
                    [
                        lambda x=x, o=o, b=blks, t=thds: op(
                            x, o, push_rs.peers, push_rs.counters, rank, b, t
                        )
                        for _ in range(16)
                    ],
                    stream,
                )
                parts.append(f"b{blks}t{thds}={us:.2f}")
                if us < best_us:
                    best_us = us
                    best_cfg = f"b{blks}t{thds}"
            if rank == 0:
                print(
                    f"BENCH TP{TP} M={m:3d}: opt_def={us_def:.2f}us | best({best_cfg})={best_us:.2f}us | "
                    + " ".join(parts),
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
