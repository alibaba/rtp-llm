"""Run the shared GLM5.4 P4/D4 profile against the small native BF16 fixture."""

import argparse
import json
import logging
import os
import re
import shlex
from collections import Counter
from pathlib import Path

import torch
from smoke.common_def import REL_PATH
from smoke.multi_inst_case_runner import PdSeperationCaseRunner
from smoke.prefill_chunk_verifier import verify_prefill_chunks
from smoke.task_info import TaskInfo
from smoke.utils import resolve_prompt_refs

from tools.glm54_pdv import (
    DECODE_BUCKETS,
    DECODE_DP,
    MTP_STEPS,
    PAGE_TOKENS,
    PREFILL_CP,
    role_configs,
)

CONTEXT_LIMIT = 4096
CHUNK_SIZE = PREFILL_CP * PAGE_TOKENS
CAPTURE = re.compile(r"\[RANK\s+(\d+)\].*capture success for batch size:\s+(\d+)")
ROLE_LOGS = ("prefill_logs", "decode_logs")


def smoke_task(path):
    payload = json.loads(path.read_text())
    for case in payload["query_result"]:
        compare = case["compare_config"]
        warm = compare["aux_info_health_check"].get("min_prefill_local_reuse_len")
        if warm is not None:
            compare["aux_info_health_check"]["min_prefill_local_reuse_len"] = CHUNK_SIZE
        if "prefill_chunk_video_spans" in compare:
            parts = case["query"]["messages"][0]["content"]
            # CP4 cache keys advance by one 256-token stripe. The legacy video
            # prompt is shorter; pad after both video spans so their positions
            # and the expected cold/warm video coverage remain unchanged.
            for part in parts:
                if part["type"] == "text":
                    part["text"] += "\n" + " tall" * CHUNK_SIZE
    payload["query_result"] = [
        resolve_prompt_refs(case) for case in payload["query_result"]
    ]
    return TaskInfo(**payload, taskinfo_rel_path=str(path))


def runtime_proof(output_dir, responses, mm_transport_mode="grpc"):
    rdma_reads = 0
    capture_counts = Counter()
    cp_ranks = set()
    for role_log in ROLE_LOGS:
        for path in (output_dir / role_log).rglob("*.log*"):
            with path.open(errors="replace") as log:
                for line in log:
                    if role_log == "prefill_logs":
                        rdma_reads += int("[MM-RDMA-HIT]" in line)
                        if (
                            "GLM5.4 CP prefix reuse: supported=1" in line
                            and "checkpoint_pages=2" in line
                        ):
                            match = re.search(r"\[RANK\s+(\d+)\]", line)
                            if match:
                                cp_ranks.add(int(match[1]))
                    else:
                        match = CAPTURE.search(line)
                        if match:
                            capture_counts[tuple(map(int, match.groups()))] += 1
    captures = [
        {"rank": rank, "request_batch": batch, "successful_captures": count}
        for (rank, batch), count in sorted(capture_counts.items())
    ]
    speculative = []
    for response in responses:
        aux = response.aux_info
        speculative.append(
            {
                "draft_rounds": aux.speculative_draft_rounds,
                "accepted_tokens_per_position": aux.speculative_accepted_tokens_per_pos,
                "prefill_local_reuse_len": aux.prefill_local_reuse_len,
            }
        )
    expected = {(rank, batch) for rank in range(DECODE_DP) for batch in DECODE_BUCKETS}
    evidence = {
        "prefill_cp_ranks_with_two_page_reuse_support": sorted(cp_ranks),
        "decode_captures": captures,
        "speculative_responses": speculative,
        "max_verify_rows": max(DECODE_BUCKETS) * (MTP_STEPS + 1),
        "vit_shared_gpu": "last Decode rank",
        "mm_transport_mode": mm_transport_mode,
        "prefill_rdma_reads": rdma_reads,
        "checkpoint": "native BF16-on-load mock",
    }
    (output_dir / "glm54_optimized_runtime_proof.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    if mm_transport_mode == "rdma" and rdma_reads == 0:
        raise AssertionError("No actual ViT RDMA read observed in Prefill logs")
    if not expected.issubset(capture_counts):
        raise AssertionError(
            f"Missing Decode CUDA Graph buckets: {sorted(expected - capture_counts.keys())}"
        )
    if cp_ranks != set(range(PREFILL_CP)):
        raise AssertionError(
            "Prefill did not create the CP4 two-page reuse snapshot on all ranks"
        )
    if not any(
        row["draft_rounds"] > 0
        and len(row["accepted_tokens_per_position"]) == MTP_STEPS
        for row in speculative
    ):
        raise AssertionError("No actual five-step MTP rounds in the responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-info", required=True)
    parser.add_argument("--mm-transport-mode", choices=("grpc", "rdma"), default="grpc")
    args = parser.parse_args()
    if torch.version.cuda is None or not torch.version.cuda.startswith("13."):
        raise RuntimeError("GLM5.4 optimized smoke requires CUDA 13")
    cards = PREFILL_CP + DECODE_DP
    if int(os.environ["GPU_COUNT"]) != cards or torch.cuda.device_count() < cards:
        raise RuntimeError(f"Reserve {cards} GPUs; ViT shares the last Decode rank")
    if any(torch.cuda.get_device_capability(rank) != (10, 3) for rank in range(cards)):
        raise RuntimeError("GLM5.4 optimized smoke requires eight SM103 GPUs")
    task = smoke_task(Path(REL_PATH) / args.task_info)
    configs = role_configs(
        task.model_path,
        tokenizer=task.tokenizer_path,
        max_seq_len=CONTEXT_LIMIT,
        prefill_chunk_size=CHUNK_SIZE,
        gpu_kv_mb=4096,
        source_fp32_linear=False,
        mm_transport_mode=args.mm_transport_mode,
    )
    envs = {
        role: [f"{key}={value}" for key, value in cfg.env.items()]
        + [f"WORLD_SIZE={cfg.processes}"]
        for role, cfg in configs.items()
    }
    role_args = {role: shlex.join(cfg.args) for role, cfg in configs.items()}
    role_args["prefill"] += " --enable_detail_log 1"
    output_dir = Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "."))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "glm54_optimized_smoke_profile.json").write_text(
        json.dumps({"args": role_args, "envs": envs}, indent=2) + "\n"
    )
    state = PdSeperationCaseRunner(
        task_info=task,
        env_args=envs,
        gpu_card="SM103_CU13",
        smoke_args=role_args,
        vit_share_decode_gpu=True,
        decode_rank_zero_only=True,
    ).run()
    if not state.ret:
        raise RuntimeError(f"GLM5.4 optimized native PDV smoke failed:\n{state}")
    responses = [tracer.actual_result for _, _, tracer in state.query_status]
    verify_prefill_chunks(
        output_dir, task.query_result, responses, CHUNK_SIZE, mtp=True
    )
    runtime_proof(output_dir, responses, args.mm_transport_mode)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
