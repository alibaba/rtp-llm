"""Check batch invariance across running DeepSeek V4 Flash PPU PD workers."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import grpc
import numpy as np
from tokenizers import Tokenizer

from service_test import (
    collect,
    compare,
    make_prompt,
    read_records,
    read_vocab_size,
    real_rows,
    record_offsets,
    start_request,
)

from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import RpcServiceStub


class Execution(NamedTuple):
    owner_id: str
    exec_id: str
    batch_size: int
    rows: list[dict]
    target_row: int


def verify_worker(log_dir, offsets, phase, target_id, peers, order, total, chunk_size):
    target_id = str(target_id)
    peers = {str(request_id) for request_id in peers}
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        records = []
        grants = []
        local_requests = set()
        for batch in read_records(log_dir, offsets, recursive=True):
            rows = real_rows(batch)
            for index, row in enumerate(rows):
                if row["phase"] == phase and row.get("client_request_id") == target_id:
                    assert all(item["phase"] == phase for item in rows), rows
                    local_requests.add((batch["owner_id"], row["request_id"]))
                    grants.append((row["kv_len"], row["q_len"]))
                    records.append(Execution(
                        batch["owner_id"], batch["exec_id"], len(batch["requests"]), rows, index,
                    ))
        granted = sum(grant for _, grant in grants)
        if granted >= total:
            break
        time.sleep(0.1)
    else:
        raise AssertionError(f"missing {phase} batch records for {target_id=}, {granted=}, {total=}")

    assert granted == total and len(local_requests) == 1, (phase, target_id, grants, local_requests)
    if phase == "prefill" and chunk_size == 0:
        assert grants == [(0, total)], f"expected one full Prefill grant, got {grants}"
    elif phase == "prefill":
        prefix = 0
        assert len(grants) > 1, grants
        for pos, grant in sorted(grants):
            assert pos == prefix and 0 < grant <= chunk_size, grants
            prefix += grant
    else:
        prompt_tokens = records[0].rows[records[0].target_row]["input_len"]
        assert sorted(grants) == [(prompt_tokens + step, 1) for step in range(total)], grants

    if not peers:
        assert all(len(record.rows) == 1 for record in records), records
    else:
        assert any(
            peers <= {row.get("client_request_id") for row in record.rows}
            and (order != "first" or record.target_row == 0)
            and (order != "last" or record.target_row == len(record.rows) - 1)
            for record in records
        ), f"missing {phase} co-batch for {target_id=}, {peers=}, {order=}"
    owner, local_id = next(iter(local_requests))
    print(f"Verified {phase} {target_id=} {local_id=} {owner=} {grants=}", flush=True)
    return records


def verify_decode_mode(log_dir, offsets, records, *, graph):
    workers = {}
    for path in log_dir.rglob("batch_record/owner-*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        owner = manifest["owner_id"]
        workers[owner] = (int(owner.split("-", 1)[0]), manifest["world_rank"])

    observed = {}
    for path in log_dir.rglob("engine.log"):
        with path.open(encoding="utf-8") as log:
            log.seek(offsets.get(path, 0))
            for line in log:
                worker = re.search(r"\[(\d+):\d+\]\s+\[RANK (\d+)\].*\[PyWrappedModel\] (.*)", line)
                if worker is None:
                    continue
                pid, rank, message = worker.groups()
                eager = re.fullmatch(r"using normal forward, is_target_verify=0, is_prefill=0, exec_id=(\d+)", message)
                replay = re.fullmatch(
                    r"CUDA graph forward completed, is_prefill=0, batch_size=(\d+), graph_bs=(\d+), exec_id=(\d+)",
                    message,
                )
                if eager:
                    observed[int(pid), int(rank), eager[1]] = ("eager",)
                elif replay:
                    observed[int(pid), int(rank), replay[3]] = ("graph", int(replay[1]), int(replay[2]))

    buckets = set()
    for record in records:
        assert record.owner_id in workers, f"no Decode manifest for {record.owner_id}"
        pid, rank = workers[record.owner_id]
        expected = ("eager",)
        if graph:
            size = record.batch_size
            assert 1 <= size <= 4, record
            bucket = 1 if size == 1 else 4
            expected = ("graph", size, bucket)
            buckets.add(bucket)
        actual = observed.get((pid, rank, record.exec_id))
        assert actual == expected, (
            f"Decode {pid=} {rank=} exec_id={record.exec_id} expected {expected}, got {actual}. "
            "Use LOG_LEVEL=DEBUG and configure Decode capture buckets 1,4 for --graph."
        )
    print(f"Verified Decode graph buckets {sorted(buckets)}" if graph else "Verified eager Decode", flush=True)


def wait_for_first_token(call):
    for response in call:
        if response.flatten_output.output_ids.int32_data:
            return
    raise AssertionError("neighbor finished before returning a token")


def run(args, target, peers, vocab_size, target_id, peer_ids):
    def request(stub, request_id, ids, *, measure=False):
        return start_request(
            stub, ids, args.steps if measure else args.peer_steps,
            measure=measure, force_continuation=False,
            prefill_address=args.prefill_address, timeout=args.timeout, request_id=request_id,
        )

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as drain:
        target_channel = stack.enter_context(grpc.insecure_channel(args.decode_address))
        target_stub = RpcServiceStub(target_channel)
        if args.neighbor_decode_address:
            peer_channel = stack.enter_context(grpc.insecure_channel(args.neighbor_decode_address))
            peer_stub = RpcServiceStub(peer_channel)
        else:
            peer_stub = target_stub

        def start_peers():
            for request_id, ids in zip(peer_ids, peers):
                peer_calls.append(request(peer_stub, request_id, ids))

        peer_calls = []
        try:
            if args.scenario == "decode":
                start_peers()
                for call in peer_calls:
                    wait_for_first_token(call)
            if args.scenario in ("prefill", "both") and args.row != "first":
                start_peers()
            target_call = request(target_stub, target_id, target, measure=True)
            if args.scenario in ("prefill", "both") and args.row == "first":
                start_peers()
            futures = [drain.submit(list, call) for call in peer_calls]
            result = collect(target_call, args.steps, vocab_size, require_pd=True)
        finally:
            for call in peer_calls:
                call.cancel()
        for future in futures:
            try:
                future.result()
            except grpc.RpcError as error:
                if error.code() != grpc.StatusCode.CANCELLED:
                    raise
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prefill-address", required=True)
    parser.add_argument("--decode-address", required=True)
    parser.add_argument("--neighbor-decode-address", help="Second DP rank for Prefill-only mixing")
    parser.add_argument("--prefill-log-dir", required=True, type=Path)
    parser.add_argument("--decode-log-dir", required=True, type=Path)
    parser.add_argument("--scenario", choices=("solo", "prefill", "decode", "both"), default="solo")
    parser.add_argument("--row", choices=("first", "last", "any"), default="any")
    parser.add_argument("--prompt-tokens", type=int, default=4097)
    parser.add_argument("--prefill-chunk-size", type=int, default=0)
    parser.add_argument("--peers", choices=(1, 2), type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--peer-steps", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--graph", action="store_true", help="Require a Decode replay for every target batch")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--save", type=Path)
    output.add_argument("--reference", type=Path)
    args = parser.parse_args()

    if args.scenario == "prefill" and args.neighbor_decode_address in (None, args.decode_address):
        parser.error("Prefill-only mixing needs a different Decode address for neighbors")
    if args.scenario != "prefill" and args.neighbor_decode_address is not None:
        parser.error("--neighbor-decode-address applies to Prefill-only mixing")
    if args.save and (args.scenario != "solo" or args.graph or args.prefill_chunk_size):
        parser.error("Save the eager, unchunked solo result as the reference")
    if args.steps < 2 or args.peer_steps < 2:
        parser.error("PD requests must generate at least two tokens")
    if args.prefill_chunk_size < 0:
        parser.error("--prefill-chunk-size must be nonnegative")

    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    target = make_prompt(tokenizer, args.prompt_tokens, " The ocean is calm.")
    peer_lengths = (143, 641)[: args.peers] if args.scenario != "solo" else ()
    peers = [make_prompt(tokenizer, length, " Trees grow by the river.") for length in peer_lengths]
    target_id = time.time_ns()
    peer_ids = tuple(target_id + index for index in range(1, len(peers) + 1))
    prefill_offsets = record_offsets(args.prefill_log_dir, recursive=True)
    decode_offsets = record_offsets(args.decode_log_dir, check_graph=True, recursive=True)
    actual = run(args, target, peers, read_vocab_size(args.checkpoint), target_id, peer_ids)

    p_peers = peer_ids if args.scenario in ("prefill", "both") else ()
    d_peers = peer_ids if args.scenario in ("decode", "both") else ()
    verify_worker(
        args.prefill_log_dir, prefill_offsets, "prefill", target_id, p_peers,
        args.row, len(target), args.prefill_chunk_size,
    )
    decode_records = verify_worker(
        args.decode_log_dir, decode_offsets, "decode", target_id, d_peers,
        args.row, args.steps - 1, 0,
    )
    verify_decode_mode(args.decode_log_dir, decode_offsets, decode_records, graph=args.graph)
    if args.save:
        np.savez(args.save, **actual)
    else:
        with np.load(args.reference) as baseline:
            compare(baseline, actual, f"PPU PD {args.scenario}")


if __name__ == "__main__":
    main()
