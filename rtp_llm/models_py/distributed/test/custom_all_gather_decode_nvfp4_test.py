"""2xSM103 parity, adversarial race probe, and latency sweep for double-buffered DecodeNvfp4AllGather."""

import statistics
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import create_custom_all_gather
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_comm_fusion import (
    DecodeNvfp4AllGather,
    DsaDecodeActivation,
    PackedNvfp4Activation,
    decode_packet_capacity,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

TP = 2
HIDDEN = 7168
GATE_COLS = 96


def _live_scales(activation, rows: int) -> torch.Tensor:
    return (
        activation.block_scales.view(-1, HIDDEN // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(-1, HIDDEN // 16)[: rows * TP]
    )


def _make_packet(local_rows: int, dsa: bool, device: torch.device, seed: int):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    if dsa:
        local_hidden = torch.empty((local_rows, HIDDEN), dtype=torch.bfloat16, device=device)
        pkt = DsaDecodeActivation.empty(local_hidden, GATE_COLS, rowwise=True)
        pkt.wire.copy_(
            torch.randint(0, 256, pkt.wire.shape, dtype=torch.uint8, device=device, generator=g)
        )
        # Keep float32 scales/gates finite so equality checks never see NaN semantics.
        fp4_pkt, fp8_act, gate = pkt.views()
        fp4_u = fp4_pkt.unpack(fp4_pkt.wire)
        fp4_u.scale.copy_(torch.randn(local_rows, dtype=torch.float32, device=device, generator=g))
        gate.copy_(torch.randn((local_rows, GATE_COLS), dtype=torch.float32, device=device, generator=g))
        return pkt
    pkt = PackedNvfp4Activation.empty(local_rows, HIDDEN, device, rowwise=True)
    pkt.wire.copy_(
        torch.randint(0, 256, pkt.wire.shape, dtype=torch.uint8, device=device, generator=g)
    )
    fp4_u = pkt.unpack(pkt.wire)
    fp4_u.scale.copy_(torch.randn(local_rows, dtype=torch.float32, device=device, generator=g))
    return pkt


def _assert_bit_exact(actual, ref, local_rows: int, dsa: bool, tag: str):
    fp4, fp8, gate = actual
    rfp4, rfp8, rgate = ref
    assert torch.equal(fp4.values, rfp4.values), f"{tag}: fp4.values mismatch"
    assert torch.equal(fp4.scale.view(torch.uint8), rfp4.scale.view(torch.uint8)), f"{tag}: fp4.scale mismatch"
    assert torch.equal(_live_scales(fp4, local_rows), _live_scales(rfp4, local_rows)), f"{tag}: fp4.block_scales mismatch"
    if dsa:
        assert torch.equal(fp8[0].view(torch.uint8), rfp8[0].view(torch.uint8)), f"{tag}: fp8 values mismatch"
        assert torch.equal(fp8[1], rfp8[1]), f"{tag}: fp8 scales mismatch"
        assert torch.equal(gate.view(torch.uint8), rgate.view(torch.uint8)), f"{tag}: head_gate mismatch"


def _snapshot(out, local_rows: int, dsa: bool):
    fp4, fp8, gate = out
    snap = [fp4.values.clone(), fp4.scale.clone(), _live_scales(fp4, local_rows).clone()]
    if dsa:
        snap.extend([fp8[0].view(torch.uint8).clone(), fp8[1].clone(), gate.clone()])
    return snap


def _copy_into_snapshot(out, snap, local_rows: int, dsa: bool):
    fp4, fp8, gate = out
    snap[0].copy_(fp4.values)
    snap[1].copy_(fp4.scale)
    snap[2].copy_(_live_scales(fp4, local_rows))
    if dsa:
        snap[3].copy_(fp8[0].view(torch.uint8))
        snap[4].copy_(fp8[1])
        snap[5].copy_(gate)


def _assert_snap_exact(snap, ref, local_rows: int, dsa: bool, tag: str):
    rfp4, rfp8, rgate = ref
    assert torch.equal(snap[0], rfp4.values), f"{tag}: snap fp4.values mismatch"
    assert torch.equal(snap[1].view(torch.uint8), rfp4.scale.view(torch.uint8)), f"{tag}: snap fp4.scale mismatch"
    assert torch.equal(snap[2], _live_scales(rfp4, local_rows)), f"{tag}: snap block_scales mismatch"
    if dsa:
        assert torch.equal(snap[3], rfp8[0].view(torch.uint8)), f"{tag}: snap fp8 mismatch"
        assert torch.equal(snap[4], rfp8[1]), f"{tag}: snap fp8 scales mismatch"
        assert torch.equal(snap[5].view(torch.uint8), rgate.view(torch.uint8)), f"{tag}: snap gate mismatch"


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

        max_local = 32
        pkt_cap = decode_packet_capacity(max_local, HIDDEN, GATE_COLS, rowwise=True)
        direct_db = create_custom_all_gather(
            group,
            device,
            max_m=max_local * TP,
            k=HIDDEN,
            fp8=False,
            staging_only=False,
            packed_bytes=pkt_cap,
            packed_slots=2,
        )
        direct_sb = create_custom_all_gather(
            group,
            device,
            max_m=max_local * TP,
            k=HIDDEN,
            fp8=False,
            staging_only=False,
            packed_bytes=pkt_cap,
            packed_slots=1,
        )
        assert direct_db is not None and direct_db.packed_slots == 2
        assert direct_sb is not None and direct_sb.packed_slots == 1

        ag_db = DecodeNvfp4AllGather(group, direct_db)
        ag_sb = DecodeNvfp4AllGather(group, direct_sb)
        ag_nccl = DecodeNvfp4AllGather(group, None)

        # 1. Bit-exact parity across aligned AND unaligned (local_rows % 4 != 0, rows % 4 != 0) shapes, KDA & DSA, 1-slot & 2-slot
        test_lrs = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)
        for lr in test_lrs:
            for dsa in (False, True):
                pkt = _make_packet(lr, dsa, device, seed=1000 + lr * 17 + int(dsa) * 5 + rank)
                ref = ag_nccl(pkt)
                out_db = ag_db.gather_gemm_layout(pkt)
                assert out_db is not None, f"db_lr{lr}_dsa{int(dsa)} fell back instead of using direct kernel"
                _assert_bit_exact(out_db, ref, lr, dsa, f"db_lr{lr}_dsa{int(dsa)}")
                out_sb = ag_sb.gather_gemm_layout(pkt)
                assert out_sb is not None, f"sb_lr{lr}_dsa{int(dsa)} fell back instead of using direct kernel"
                _assert_bit_exact(out_sb, ref, lr, dsa, f"sb_lr{lr}_dsa{int(dsa)}")
        if rank == 0:
            print(f"PARITY all_rows_{test_lrs}_KDA+DSA_1slot+2slot: BIT_EXACT", flush=True)

        # 1b. Verify unaligned local_rows=3 (rows=6, rows%4!=0) & local_rows=5 (rows=10) inside CUDA Graph
        for lr_u in (1, 3, 5, 7, 10):
            for dsa in (False, True):
                pkt_u = _make_packet(lr_u, dsa, device, seed=3100 + lr_u * 13 + int(dsa) + rank)
                ref_u = ag_nccl(pkt_u)
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        ag_db(pkt_u)
                stream.synchronize()
                dist.barrier()
                g_u = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_u, stream=stream):
                    out_u0 = ag_db(pkt_u)
                    out_u1 = ag_db(pkt_u)
                g_u.replay()
                stream.synchronize()
                _assert_bit_exact(out_u0, ref_u, lr_u, dsa, f"cg_slot0_lr{lr_u}_dsa{int(dsa)}")
                _assert_bit_exact(out_u1, ref_u, lr_u, dsa, f"cg_slot1_lr{lr_u}_dsa{int(dsa)}")
        if rank == 0:
            print("PARITY unaligned_cg_(1,3,5,7,10)_KDA+DSA: BIT_EXACT", flush=True)

        # 2. Adversarial 7-call (ODD!) CUDA Graph race probe with asymmetric per-rank compute delay
        #    + 1-call graph + 6-call (EVEN!) graph + interleaved switching!
        seq7 = [False, True, False, True, False, True, False]  # 7 calls (odd!)
        pkts7 = [_make_packet(16, dsa, device, seed=2000 + i * 13 + rank) for i, dsa in enumerate(seq7)]
        snaps7 = [_snapshot(ag_nccl(p), 16, dsa) for p, dsa in zip(pkts7, seq7)]
        delay_a = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
        delay_b = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
        delay_out = torch.empty((512, 512), dtype=torch.bfloat16, device=device)

        def run_chain7():
            for i, (p, dsa) in enumerate(zip(pkts7, seq7)):
                out = ag_db(p)
                # Asymmetric delay BEFORE reading out: force peer rank to race ahead into next call!
                if (i % 2) == rank:
                    torch.mm(delay_a, delay_b, out=delay_out)
                    torch.mm(delay_a, delay_b, out=delay_out)
                _copy_into_snapshot(out, snaps7[i], 16, dsa)

        with torch.cuda.stream(stream):
            for _ in range(3):
                run_chain7()
        stream.synchronize()
        dist.barrier()

        g7 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g7, stream=stream):
            run_chain7()

        # Also capture a 1-call graph (L=1, local_rows=8) on the SAME ag_db!
        pkt1 = _make_packet(8, True, device, seed=3000 + rank)
        snap1 = _snapshot(ag_nccl(pkt1), 8, True)
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=stream):
            out1 = ag_db(pkt1)
            if rank == 0:
                torch.mm(delay_a, delay_b, out=delay_out)
            _copy_into_snapshot(out1, snap1, 8, True)
        stream.synchronize()
        dist.barrier()

        # Capture a 6-call (EVEN!) graph too so we test odd/even/1-call -> eager transitions with NO intervening sync!
        seq6 = [False, True, False, True, False, True]
        pkts6 = [_make_packet(16, dsa, device, seed=2500 + i * 13 + rank) for i, dsa in enumerate(seq6)]
        snaps6 = [_snapshot(ag_nccl(p), 16, dsa) for p, dsa in zip(pkts6, seq6)]

        def run_chain6():
            for i, (p, dsa) in enumerate(zip(pkts6, seq6)):
                out = ag_db(p)
                if (i % 2) == rank:
                    torch.mm(delay_a, delay_b, out=delay_out)
                _copy_into_snapshot(out, snaps6[i], 16, dsa)

        g6 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g6, stream=stream):
            run_chain6()
        stream.synchronize()
        dist.barrier()

        # Back-to-back g7 -> g1 -> g6 -> eager (ZERO intervening sync/barrier!) with fresh data every step!
        eager_pkt = _make_packet(12, False, device, seed=9000 + rank)
        eager_snap = _snapshot(ag_nccl(eager_pkt), 12, False)
        for step in range(12):
            for i, (p, dsa) in enumerate(zip(pkts7, seq7)):
                fresh = _make_packet(16, dsa, device, seed=4000 + step * 97 + i * 11 + rank)
                p.wire.copy_(fresh.wire)
            for i, (p, dsa) in enumerate(zip(pkts6, seq6)):
                fresh = _make_packet(16, dsa, device, seed=6000 + step * 83 + i * 17 + rank)
                p.wire.copy_(fresh.wire)
            fresh1 = _make_packet(8, True, device, seed=8000 + step * 53 + rank)
            pkt1.wire.copy_(fresh1.wire)
            fresh_e = _make_packet(12, False, device, seed=9000 + step * 19 + rank)
            eager_pkt.wire.copy_(fresh_e.wire)

            # Launch g7, g1, g6, and two eager calls back-to-back on stream with NO sync/barrier between them!
            with torch.cuda.stream(stream):
                g7.replay()
                g1.replay()
                g6.replay()
                out_e = ag_db(eager_pkt)
                if rank == 1:
                    torch.mm(delay_a, delay_b, out=delay_out)
                _copy_into_snapshot(out_e, eager_snap, 12, False)
            stream.synchronize()
            dist.barrier()

            for i, (p, dsa) in enumerate(zip(pkts7, seq7)):
                _assert_snap_exact(snaps7[i], ag_nccl(p), 16, dsa, f"g7_step{step}_call{i}")
            _assert_snap_exact(snap1, ag_nccl(pkt1), 8, True, f"g1_step{step}")
            for i, (p, dsa) in enumerate(zip(pkts6, seq6)):
                _assert_snap_exact(snaps6[i], ag_nccl(p), 16, dsa, f"g6_step{step}_call{i}")
            _assert_snap_exact(eager_snap, ag_nccl(eager_pkt), 12, False, f"eager_step{step}")

        if rank == 0:
            print("RACE_PROBE back2back_g7+g1+g6+eager_no_sync_12iters: BIT_EXACT", flush=True)

        # 3. CUDA-Graph latency benchmark: 2-barrier baseline vs 1-barrier double-buffered across blocks sweep
        slot_bytes = direct_db.packed_slot_bytes
        ws_full = direct_db.storage["values"]
        sem = direct_db.storage["semaphores"]
        val_mc = direct_db.pointers["values"]
        sem_mc = direct_db.pointers["semaphores"]
        op = rtp_llm_ops.custom_all_gather_decode_nvfp4

        for label, dsa, old_blocks in [("KDA_lr16", False, 8), ("DSA_lr16", True, 15)]:
            pkt = _make_packet(16, dsa, device, seed=7000 + int(dsa) + rank)
            wire_v = pkt.wire.view(1, -1)
            nbytes = TP * pkt.wire.numel()
            out0 = ws_full[:nbytes].view(TP, -1)
            out1 = ws_full[slot_bytes : slot_bytes + nbytes].view(TP, -1)
            mc0 = val_mc
            mc1 = val_mc + slot_bytes

            # 16-call chain inside 1 CUDA Graph: entry_barrier=True (baseline) vs entry_barrier=False (slot-alternating)
            def make_chain(blocks, single_barrier):
                fns = []
                for idx in range(16):
                    s = idx & 1
                    o = out0 if s == 0 else out1
                    m = mc0 if s == 0 else mc1
                    eb = True if (not single_barrier or idx == 0) else False
                    fns.append(lambda o=o, m=m, eb=eb, b=blocks: op(wire_v, o, sem, m, sem_mc, rank, b, 16, eb))
                return fns

            us_base = _bench_graph_chain(make_chain(old_blocks, False), stream)
            parts = [f"base_2bar_b{old_blocks}={us_base:.2f}us"]
            opt_b = 29 if dsa else 8
            us_1bar = _bench_graph_chain(make_chain(opt_b, True), stream)
            parts.append(f"1bar_b{opt_b}={us_1bar:.2f}us({us_base/us_1bar:.2f}x)")
            if rank == 0:
                print(f"BENCH {label}: " + " | ".join(parts), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        init_file = str(Path(tmp) / "rendezvous")
        mp.spawn(_worker, args=(init_file,), nprocs=TP, join=True)


if __name__ == "__main__":
    main()
