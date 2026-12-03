"""Compare Qwen3.8-Flash-Next token IDs, full-vocabulary logits and probabilities.

Eager runs repeat the M11 cases: one request alone and inside batches of
different composition and order, with and without a 256-token prefill budget.
The CUDA Graph run adds local prefix reuse: the cold result of a prompt must
match its later prefix hits, alone and co-batched, on the same DP rank.
"""

import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import grpc
import numpy as np

from rtp_llm.config.py_config_modules import ServerConfig
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory import TokenizerFactory
from rtp_llm.test.batch_invariant import service_test as rpc
from rtp_llm.test.batch_invariant.m11_service_test import run_cases, verify_layout
from rtp_llm.test.utils.maga_server_manager import MagaServerManager
from rtp_llm.utils.qwen4_ple import shared_ple

GRAPH_ARGS = (
    " --enable_cuda_graph 1 --decode_capture_config 1,4"
    " --reuse_cache 1 --enable_device_cache 1"
)


def run_reuse_cases(server, directory, checkpoint, baseline):
    tokenizer = TokenizerFactory.create(str(checkpoint), str(checkpoint), "qwen4_exp")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Digits are single tokens, so the regex admits one token sequence even
    # for the 8-layer proxy, which would not pick whole-word tokens itself.
    continuation = rpc.CONTINUATION
    fixed = encode(continuation)
    vocab_size = rpc.read_vocab_size(checkpoint)
    make_prompt = partial(
        rpc.make_prompt,
        encode,
        instruction=f"\nContinue with the text:{continuation}\n",
    )
    target = make_prompt(257, " The ocean is calm.")
    short = make_prompt(11, " Good.")
    long = make_prompt(321, " An oak grew near the hill.")
    blocker = make_prompt(37, " Write a long story.")
    config = ServerConfig()
    config.start_port = int(server.port)
    results = {}
    with ExitStack() as stack:
        stubs = []
        for rank in range(8):
            config.set_local_rank(rank)
            channel = stack.enter_context(
                grpc.insecure_channel(f"127.0.0.1:{config.rpc_server_port}")
            )
            grpc.channel_ready_future(channel).result(timeout=600)
            stubs.append(rpc.RpcServiceStub(channel))

        def check(name, rank, prompts, grants):
            offsets = rpc.record_offsets(directory)
            process_log = Path(server.log_file_path)
            log_offset = process_log.stat().st_size
            request = rpc.make_request(
                target, len(fixed), measure=True, continuation=continuation
            )
            request.generate_config.reuse_cache = True
            request.generate_config.enable_device_cache = True
            if len(prompts) == 1:
                call = stubs[rank].GenerateStreamCall(request, timeout=180)
                actual = rpc.collect(call, len(fixed), vocab_size)
            else:
                actual = rpc.run_mixed(
                    stubs[rank],
                    blocker,
                    prompts,
                    target,
                    len(fixed),
                    vocab_size,
                    target_request=request,
                    blocker_steps=2,
                    submit_interval=0.004,
                )
            np.testing.assert_array_equal(actual["tokens"], fixed)
            verify_layout(
                directory,
                offsets,
                rank,
                str(request.request_id),
                grants,
                list(map(len, prompts)),
                len(fixed) - 1,
            )
            if rank == 0:
                graph_records = []
                for batch in rpc.read_records(directory, offsets):
                    if batch.get("dp_rank") != rank:
                        continue
                    rows = rpc.real_rows(batch)
                    for i, row in enumerate(rows):
                        if row.get("rpc_request_id") == str(request.request_id):
                            graph_records.append((i, rows, batch["exec_id"]))
                neighbors = [len(prompt) for prompt in prompts if prompt is not target]
                rpc.verify_decode_graph(
                    process_log, log_offset, graph_records, neighbors
                )
            results[name] = actual
            return actual

        cold, hit = [(0, 257)], [(256, 1)]
        reference = check("cold rank 0", 0, [target], cold)
        check("hit rank 0", 0, [target], hit)
        check("hit in batch rank 0", 0, [target, short, long], hit)
        check("hit in batch reversed rank 0", 0, [long, short, target], hit)
        check("cold in batch rank 7", 7, [short, target, long], cold)
        check("hit rank 7", 7, [target], hit)
    for name, actual in results.items():
        rpc.compare(reference, actual, f"graph+reuse {name}")
    # Graph runs switch the QSA indexer to the replayable decode-key writer, so
    # agreement with eager execution is reported rather than required.
    eager = {
        field: int(
            np.count_nonzero(baseline[field].view(np.uint32) != value.view(np.uint32))
        )
        for field, value in reference.items()
    }
    print(json.dumps({"case": "graph vs eager baseline", "different_elements": eager}))


def main():
    checkpoint = Path(os.environ["QWEN38_CHECKPOINT"]).resolve(strict=True)
    output = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]).resolve()
    assert "raw_logprobs" in rpc.pb.AuxInfoPB.DESCRIPTOR.fields_by_name
    arms = os.environ.get("QWEN38_BI_ARMS", "eager,graph").split(",")
    if not set(arms) <= {"eager", "graph"}:
        raise ValueError(f"Unknown QWEN38_BI_ARMS: {arms}")
    with shared_ple(checkpoint) as table_fd:
        baseline = None
        runs = [("eager", 0, ""), ("eager", 256, ""), ("graph", 0, GRAPH_ARGS)]
        for arm, budget, extra in runs:
            if arm not in arms:
                continue
            run_dir = output / f"{arm}-budget-{budget}"
            run_dir.mkdir(parents=True, exist_ok=True)
            settings = {
                "RTP_BATCH_INVARIANT": "1",
                "MAGA_SERVER_WORK_DIR": str(run_dir),
                "TEST_UNDECLARED_OUTPUTS_DIR": str(run_dir),
            }
            if arm == "graph":
                settings["LOG_LEVEL"] = "DEBUG"
            with patch.dict(os.environ, settings):
                smoke_args = (
                    os.environ["SMOKE_ARGS"] + f" --prefill_chunk_size {budget}" + extra
                )
                server = MagaServerManager(
                    env_args={"FT_SERVER_TEST": "1"},
                    role_name="qwen38_batch_invariant",
                    smoke_args_str=smoke_args,
                )
                try:
                    if not server.start_server(
                        str(checkpoint), "qwen4_exp", timeout=1800, pass_fds=(table_fd,)
                    ):
                        raise RuntimeError(f"Qwen3.8 {arm} server failed ({budget=})")
                    if arm == "eager":
                        baseline = run_cases(
                            server,
                            run_dir / "logs",
                            checkpoint,
                            budget,
                            baseline,
                            continuation=rpc.CONTINUATION,
                        )
                    else:
                        if baseline is None:
                            baseline = np.load(output / "eager-budget-0" / "solo.npz")
                        run_reuse_cases(server, run_dir / "logs", checkpoint, baseline)
                    if arm == "eager" and budget == 0:
                        np.savez(run_dir / "solo.npz", **baseline)
                finally:
                    if not server.stop_server():
                        raise RuntimeError(f"Qwen3.8 workers still active after {arm}")


if __name__ == "__main__":
    main()
