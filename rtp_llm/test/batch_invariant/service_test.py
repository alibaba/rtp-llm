"""Compare raw gRPC outputs and require execution records proving co-batching."""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import grpc
import numpy as np
from tokenizers import Tokenizer

from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import RpcServiceStub

# Each digit is a separate token in both Qwen vocabularies. A regex literal
# can otherwise admit several token sequences for the same text.
CONTINUATION = "1234"
SHORT_LENGTH = 11
BLOCKER_STEPS = 64


def read_vocab_size(checkpoint):
    with (checkpoint / "config.json").open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    vocab_size = (config.get("text_config") or config).get("vocab_size")
    assert isinstance(vocab_size, int) and vocab_size > 0, (checkpoint, vocab_size)
    return vocab_size


def make_prompt(encode, length, lead, *, instruction=f"\nContinue: {CONTINUATION}\n"):
    suffix = encode(instruction)
    text = encode(lead * (length + 1))
    prompt = text[: length - len(suffix)] + suffix
    assert len(prompt) == length
    return prompt


def make_request(
    ids, steps, *, measure=False, streaming=True, continuation=CONTINUATION
):
    generate = pb.GenerateConfigPB(
        max_new_tokens=steps,
        num_beams=1,
        num_return_sequences=1,
        top_k=1,
        top_p=1.0,
        temperature=1.0,
        repetition_penalty=1.0,
        ignore_eos=True,
        return_incremental=streaming,
        is_streaming=streaming,
        timeout_ms=180_000,
        return_logits=measure,
        return_softmax_probs=measure,
    )
    generate.aux_info.value = measure
    if measure:
        generate.regex.value = continuation
        if "return_logprobs" in generate.DESCRIPTOR.fields_by_name:
            generate.return_logprobs = True
    return pb.GenerateInputPB(
        request_id=time.time_ns(), token_ids=ids, generate_config=generate
    )


def start_request(stub, ids, steps, *, measure=False):
    request = make_request(ids, steps, measure=measure)
    return stub.GenerateStreamCall(request, timeout=180)


def read_tensor(tensor, data_type, field, dtype):
    assert tensor.data_type == data_type
    return np.frombuffer(getattr(tensor, field), dtype=dtype).reshape(
        tuple(tensor.shape)
    )


def collect(call, steps, vocab_size):
    tokens, logits, softmax_probs, token_logprobs = [], [], [], []
    raw_logprobs = []
    for response in call:
        output = response.flatten_output
        ids = read_tensor(output.output_ids, pb.TensorPB.INT32, "int32_data", "<i4")
        if not ids.size:
            continue
        row = read_tensor(output.logits, pb.TensorPB.FP32, "fp32_data", "<f4")
        probs = read_tensor(
            output.aux_info[0].softmax_probs, pb.TensorPB.FP32, "fp32_data", "<f4"
        )
        assert ids.size == probs.size == 1
        assert row.ndim and row.shape[-1] == vocab_size and row.size == vocab_size, (
            row.shape,
            vocab_size,
        )
        assert np.isfinite(row).all() and 0 < probs.item() <= 1
        tokens.append(ids.item())
        logits.append(row.reshape(vocab_size))
        softmax_probs.append(probs.item())
        aux = output.aux_info[0]
        if "raw_logprobs" in aux.DESCRIPTOR.fields_by_name:
            assert aux.HasField("raw_logprobs")
            raw = read_tensor(aux.raw_logprobs, pb.TensorPB.FP32, "fp32_data", "<f4")
            assert raw.size == 1 and np.isfinite(raw.item())
            raw_logprobs.append(raw.item())
        if "token_logprobs" in output.DESCRIPTOR.fields_by_name:
            logprob = read_tensor(
                output.token_logprobs, pb.TensorPB.FP32, "fp32_data", "<f4"
            )
            assert list(output.logprobs_offsets) == [0]
            assert list(output.logprobs_counts) == [1]
            assert logprob.size == 1 and np.isfinite(logprob.item())
            token_logprobs.append(logprob.item())
    assert len(tokens) == steps, (len(tokens), steps, tokens)
    result = {
        "tokens": np.asarray(tokens, dtype=np.int32),
        "logits": np.stack(logits),
        "softmax_probs": np.asarray(softmax_probs, dtype=np.float32),
    }
    if raw_logprobs:
        result["raw_logprobs"] = np.asarray(raw_logprobs, dtype=np.float32)
    if token_logprobs:
        assert len(token_logprobs) == steps
        result["token_logprobs"] = np.asarray(token_logprobs, dtype=np.float32)
    return result


def compare(reference, actual, name):
    differences, first_differences = {}, {}
    for field, second in actual.items():
        first = reference[field]
        assert first.dtype == second.dtype and first.shape == second.shape
        first_bits, second_bits = first.view(np.uint32), second.view(np.uint32)
        mismatch = first_bits != second_bits
        differences[field] = int(np.count_nonzero(mismatch))
        if differences[field]:
            index = np.unravel_index(mismatch.argmax(), mismatch.shape)
            first_differences[field] = {
                "index": [int(position) for position in index],
                "reference": first[index].item(),
                "actual": second[index].item(),
                "reference_bits": hex(first_bits[index]),
                "actual_bits": hex(second_bits[index]),
            }
    result = {
        "case": name,
        "steps": len(actual["tokens"]),
        "logits_shape": list(actual["logits"].shape),
        "different_elements": differences,
        "first_differences": first_differences,
    }
    print(json.dumps(result), flush=True)
    assert not first_differences, f"{name}: {differences}"


def record_offsets(log_dir, check_graph=False):
    paths = list(log_dir.glob("batch_schedule.*.log"))
    if check_graph:
        paths.append(log_dir / "engine.log")
    return {path: path.stat().st_size for path in paths}


def read_records(log_dir, offsets):
    for path in log_dir.glob("batch_schedule.*.log"):
        with path.open("r", encoding="utf-8") as file:
            file.seek(offsets.get(path, 0))
            for line in file:
                start = line.find("{")
                if start >= 0 and line.endswith("\n"):
                    yield json.loads(line[start:])


def real_rows(batch):
    return [row for row in batch["requests"] if not row.get("is_fake")]


def verify_decode_graph(path, offset, records, neighbors):
    eager, replayed = set(), {}
    eager_prefill = "using normal forward, is_target_verify=0, is_prefill=1, exec_id="
    with path.open(encoding="utf-8") as log:
        log.seek(offset)
        for line in log:
            if "[RANK 0]" not in line or "[PyWrappedModel]" not in line:
                continue
            if eager_prefill in line:
                eager.add(line.rstrip().split(eager_prefill, 1)[1])
            match = re.search(
                r"CUDA graph forward completed, is_prefill=0, batch_size=(\d+), "
                r"graph_bs=(\d+), exec_id=(\d+)",
                line,
            )
            if match:
                real, captured, exec_id = match.groups()
                replayed[exec_id] = (int(real), int(captured))

    witnessed = set()
    for _, rows, exec_id in records:
        if any(row["phase"] == "prefill" for row in rows):
            assert exec_id in eager, f"missing eager prefill for {exec_id=} in {path}"
            continue
        size = len(rows)
        bucket = 1 if size == 1 else 4
        assert replayed.get(exec_id) == (size, bucket), (
            f"expected decode replay {size=} {bucket=} for {exec_id=} in {path}, "
            f"saw {replayed.get(exec_id)}. Use LOG_LEVEL=DEBUG and capture buckets 1,4"
        )
        if set(neighbors) <= {row["input_len"] for row in rows}:
            witnessed.add(size)
    assert len(neighbors) + 1 in witnessed, (neighbors, witnessed)
    print(f"Verified eager prefill and target decode replay for batches {witnessed}")


def verify_execution(
    log_dir,
    offsets,
    neighbors=(),
    *,
    target_length,
    prefill_grants,
    target_first=True,
    decode_steps=0,
):
    # Require the full prefill history so an async log flush from the previous
    # request cannot satisfy the check.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        targets = defaultdict(list)
        for batch in read_records(log_dir, offsets):
            rows = real_rows(batch)
            for i, row in enumerate(rows):
                if row["input_len"] == target_length:
                    targets[row["request_id"]].append((i, rows, batch["exec_id"]))

        for records in targets.values():
            prefill = []
            mixed_phases = set()
            for i, rows, _ in records:
                row = rows[i]
                phase = row["phase"]
                if phase == "prefill":
                    prefill.append((row["kv_len"], row["q_len"]))
                wanted_row = 0 if target_first else len(rows) - 1
                lengths = {peer["input_len"] for peer in rows if peer["phase"] == phase}
                if neighbors and i == wanted_row and set(neighbors) <= lengths:
                    mixed_phases.add(phase)
            grants = [size for _, size in sorted(prefill)]
            if grants != prefill_grants:
                continue
            if neighbors:
                if mixed_phases != {"prefill", "decode"}:
                    continue
            elif not all(len(rows) == 1 for _, rows, _ in records):
                continue
            engine_log = log_dir / "engine.log"
            if engine_log in offsets:
                if len(records) < len(grants) + decode_steps:
                    continue
                verify_decode_graph(engine_log, offsets[engine_log], records, neighbors)
            print(
                f"target prefill grants {grants}, mixed phases {sorted(mixed_phases)}"
            )
            return
        time.sleep(0.1)
    raise AssertionError(
        f"missing execution evidence for {neighbors=}, {target_first=}, "
        f"{target_length=}, {prefill_grants=}"
    )


def run_mixed(
    stub,
    blocker,
    order,
    target,
    steps,
    vocab_size,
    *,
    target_request=None,
    blocker_steps=BLOCKER_STEPS,
    submit_interval=0.025,
    peer=None,
):
    # Keep the worker busy so all the measured requests can queue together.
    hold = start_request(stub, blocker, blocker_steps)
    next(hold)
    if peer:
        peer_stub, peer_request = peer
        peer_call = peer_stub.GenerateStreamCall(peer_request, timeout=180)
    calls = []
    for ids in order:
        request = (
            target_request
            if ids is target and target_request is not None
            else make_request(ids, steps, measure=ids is target)
        )
        calls.append(stub.GenerateStreamCall(request, timeout=180))
        time.sleep(submit_interval)
    for _ in hold:
        pass
    for ids, call in zip(order, calls):
        if ids is target:
            result = collect(call, steps, vocab_size)
        else:
            for _ in call:
                pass
    if peer:
        for _ in peer_call:
            pass
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--address", default="127.0.0.1:19481")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--page-size", type=int, default=64, help="Physical KV cache page size"
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--save", type=Path, help="Save the unchunked solo reference")
    budget.add_argument(
        "--reference", type=Path, help="Compare with a saved unchunked solo reference"
    )
    parser.add_argument(
        "--decode-graph",
        choices=("unchunked", "chunked"),
        help="Check graph replay against --reference",
    )
    args = parser.parse_args()
    if args.decode_graph and not args.reference:
        parser.error("--decode-graph requires an eager --reference at the same TP size")
    if args.page_size < 1:
        parser.error("--page-size must be positive")
    # Match the server's aligned chunk budget. The target spans at least three pages.
    chunk_size = max(2, 192 // args.page_size) * args.page_size
    target_length = chunk_size + 1
    long_length = target_length + 128
    chunked = args.reference is not None and args.decode_graph != "unchunked"
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    vocab_size = read_vocab_size(args.checkpoint)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    fixed = encode(CONTINUATION)
    target = make_prompt(encode, target_length, " The ocean is calm.")
    short = make_prompt(encode, SHORT_LENGTH, " Good.")
    long = make_prompt(encode, long_length, " An oak grew near the hill.")
    blocker = make_prompt(encode, 37, " Write a long story.")
    with grpc.insecure_channel(args.address) as channel:
        grpc.channel_ready_future(channel).result(timeout=600)
        stub = RpcServiceStub(channel)
        offsets = record_offsets(args.log_dir, args.decode_graph)
        solo = collect(
            start_request(stub, target, len(fixed), measure=True),
            len(fixed),
            vocab_size,
        )
        decode_steps = len(fixed) - 1
        verify_execution(
            args.log_dir,
            offsets,
            target_length=target_length,
            prefill_grants=[chunk_size, 1] if chunked else [target_length],
            decode_steps=decode_steps,
        )
        np.testing.assert_array_equal(solo["tokens"], fixed)
        baseline = solo
        if args.reference:
            with np.load(args.reference) as saved:
                if not solo.keys() <= set(saved.files):
                    parser.error("Regenerate the unchunked reference with --save")
                baseline = {field: saved[field] for field in solo}
            compare(baseline, solo, "chunked solo" if chunked else "unchunked solo")
        else:
            np.savez(args.save, **solo)
        if chunked:
            cases = ((target, short), (short, target))
            neighbors = (SHORT_LENGTH,)
        else:
            cases = ((target, short, long), (long, short, target))
            neighbors = (SHORT_LENGTH, long_length)
        for order in cases:
            target_first = order[0] is target
            offsets = record_offsets(args.log_dir, args.decode_graph)
            result = run_mixed(stub, blocker, order, target, len(fixed), vocab_size)
            prefill_grants = [target_length]
            if chunked:
                budget = chunk_size if target_first else chunk_size - SHORT_LENGTH
                first_chunk = budget // args.page_size * args.page_size
                prefill_grants = [first_chunk, target_length - first_chunk]
            verify_execution(
                args.log_dir,
                offsets,
                neighbors,
                target_length=target_length,
                prefill_grants=prefill_grants,
                target_first=target_first,
                decode_steps=decode_steps,
            )
            compare(baseline, result, f"target {'first' if target_first else 'last'}")


if __name__ == "__main__":
    main()
