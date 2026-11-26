"""Measure packed K gather and page insertion against the two BF16 gathers."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from rtp_llm.models_py.modules.minimax_m3pro import cache_codec as codec


def gather_in_restore_order(local, restore, world):
    gathered = local.new_zeros((world * local.shape[0], local.shape[1]))
    dist.all_gather_into_tensor(gathered, local)
    return gathered.index_select(0, restore)


def make_case(rows, rank, world, device, *, edge=False):
    generator = torch.Generator(device=device).manual_seed(173 + rank)
    main = torch.randn((rows, codec.MAIN_DIM), device=device, generator=generator).bfloat16()
    index = torch.randn((rows, codec.INDEX_DIM), device=device, generator=generator).bfloat16()
    restore = torch.arange(rows * world, device=device).view(world, rows).T.reshape(-1)
    if edge:
        # Simulate last-row padding and values near both codecs' scale floors.
        restore = restore[:-world]
        main[:2] = 0
        main[0, 0] = -0.0
        main[2].mul_(2.0**-30)
        index[:2] = 0
        index[0, 0] = -0.0
        index[2].mul_(2.0**-14)

    pages = (restore.numel() + codec.PAGE_SIZE - 1) // codec.PAGE_SIZE + 1
    main_slots = torch.arange(restore.numel(), dtype=torch.int64, device=device)
    index_slots = main_slots.flip(0).to(torch.int32).contiguous()
    if edge:
        main_slots[2] = -1
        main_slots[-1] = pages * codec.PAGE_SIZE
        index_slots[3] = -1
        index_slots[-2] = pages * codec.PAGE_SIZE

    def new_cache(entry_bytes):
        return torch.full(
            (pages, codec.PAGE_SIZE, entry_bytes), 90, dtype=torch.uint8, device=device
        )

    reference = (new_cache(codec.MAIN_ENTRY_BYTES), new_cache(codec.INDEX_ENTRY_BYTES))
    candidate = (new_cache(codec.MAIN_ENTRY_BYTES), new_cache(codec.INDEX_ENTRY_BYTES))

    def baseline():
        full_main = gather_in_restore_order(main, restore, world)
        full_index = gather_in_restore_order(index, restore, world)
        codec.write_main_k(full_main, main_slots, reference[0])
        codec.write_index_k(full_index, index_slots, reference[1])

    def packed():
        local = codec.pack_kv_rows_for_cp(main, index)
        full = gather_in_restore_order(local, restore, world)
        codec.write_packed_kv_rows(full, main_slots, index_slots, *candidate)

    def compare():
        baseline()
        packed()
        local_exact = [torch.equal(a, b) for a, b in zip(reference, candidate)]
        all_equal = torch.tensor(local_exact, dtype=torch.int32, device=device)
        dist.all_reduce(all_equal, op=dist.ReduceOp.MIN)
        if not bool(all_equal.all()):
            raise RuntimeError(f"KV page bytes differ on at least one rank: {all_equal.tolist()}")

    return baseline, packed, compare


def timed_ms(run):
    dist.barrier()
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rows < 1 or args.rounds < 2:
        parser.error("positive rows and at least two rounds are required")

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if world < 2 or torch.cuda.get_device_capability(device) != (10, 3):
            raise RuntimeError("use at least two SM103 GPUs")
        _, _, compare_edge = make_case(31, rank, world, device, edge=True)
        compare_edge()
        baseline, packed, compare = make_case(args.rows, rank, world, device)
        compare()
        for _ in range(3):
            baseline()
            packed()
        torch.cuda.synchronize()

        samples = {"baseline": [], "packed": []}
        arms = [("baseline", baseline), ("packed", packed)]
        for round_id in range(args.rounds):
            for name, run in arms if round_id % 2 == 0 else reversed(arms):
                samples[name].append(timed_ms(run))
        all_samples = [None] * world
        dist.all_gather_object(all_samples, samples)
        if rank == 0:
            print(json.dumps({
                "codec_source": str(Path(codec.__file__).resolve()),
                "world": world,
                "rows_per_rank": args.rows,
                "cache_bytes_equal_on_all_ranks": True,
                "edge_cache_bytes_equal_on_all_ranks": True,
                "input_bytes_per_rank": {
                    "baseline": args.rows * (codec.MAIN_DIM + codec.INDEX_DIM) * 2,
                    "packed": args.rows * codec.PACKED_KV_ROW_BYTES,
                },
                "per_rank_ms": all_samples,
                "median_of_slowest_rank_per_round_ms": {
                    name: median(max(s[name][i] for s in all_samples) for i in range(args.rounds))
                    for name in samples
                },
            }, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
