#!/usr/bin/env python3
"""Regression for stream-async KV boundaries and repeated concurrent outputs.

Run against an already configured OpenAI-compatible RTP-LLM server. The same
case IDs and prompts are reused in every round so hash comparisons do not mix
different inputs. The process exits nonzero on request failures, incomplete
outputs, or unstable output hashes.
"""

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.request
from collections import defaultdict

FILLER = "这是一段用于测试长上下文推理性能的填充文本，内容本身没有特别含义。"


def build_prompt(target_tokens, case_id):
    chars = max(1, int(target_tokens / 0.66))
    head = "请阅读下面的文本，然后写一段详细分析，不要提前结束。\n\n"
    body = (FILLER * (chars // len(FILLER) + 1))[:chars]
    return head + body + "\n\n测试编号：" + case_id


def request_one(url, model, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "min_new_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "stream": True,
        "reuse_cache": False,
        "enable_device_cache": False,
        "enable_memory_cache": False,
        "enable_disk_cache": False,
        "enable_remote_cache": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    parts = []
    usage = None
    error = None
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                event = json.loads(body)
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        parts.append(content)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    text = "".join(parts)
    return {
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "output_tokens": (usage or {}).get("completion_tokens"),
        "error": error,
    }


def run_group(url, model, group, case_ids, prompt_tokens, output_tokens, rounds):
    records = []
    prompts = {case_id: build_prompt(prompt_tokens, case_id) for case_id in case_ids}
    for round_index in range(rounds):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(case_ids)) as executor:
            futures = {
                case_id: executor.submit(request_one, url, model, prompts[case_id], output_tokens)
                for case_id in case_ids
            }
            for case_id, future in futures.items():
                result = future.result()
                result.update(group=group, case_id=case_id, round=round_index)
                records.append(result)
        print(f"completed group={group} round={round_index + 1}/{rounds}", flush=True)
    return records


def summarize(records, expected_output_tokens, allow_concurrent_unstable=False):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["group"], record["case_id"])].append(record)
    unstable = []
    for (group, case_id), case_records in sorted(grouped.items()):
        hashes = sorted({record["output_sha256"] for record in case_records})
        if len(hashes) != 1:
            unstable.append({"group": group, "case_id": case_id, "output_sha256": hashes})

    def allowed_unstable(item):
        group = item["group"]
        try:
            concurrency = int(group.removeprefix("concurrency_"))
        except ValueError:
            return False
        return allow_concurrent_unstable and group.startswith("concurrency_") and concurrency > 1

    allowed = [item for item in unstable if allowed_unstable(item)]
    fatal = [item for item in unstable if not allowed_unstable(item)]
    errors = [
        record
        for record in records
        if record["error"] or record["output_tokens"] != expected_output_tokens.get(record["group"])
    ]
    groups = {}
    for group in sorted({record["group"] for record in records}):
        group_records = [record for record in records if record["group"] == group]
        groups[group] = {
            "requests": len(group_records),
            "cases": len({record["case_id"] for record in group_records}),
            "unstable_cases": sum(1 for item in unstable if item["group"] == group),
            "prompt_tokens": sorted({record["prompt_tokens"] for record in group_records}),
        }
    return {
        "groups": groups,
        "request_errors": errors,
        "unstable_cases": fatal,
        "allowed_unstable_cases": allowed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:31077/v1/chat/completions")
    parser.add_argument("--model", default="qwen3")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-boundary", action="store_true")
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument(
        "--allow-concurrent-unstable",
        action="store_true",
        help="allow known batching-dependent text branches only for concurrency > 1",
    )
    args = parser.parse_args()
    if args.concurrency < 1 or args.rounds < 2 or args.output_tokens < 1:
        parser.error("concurrency and output-tokens must be positive; rounds must be at least two")
    if args.skip_boundary and args.boundary_only:
        parser.error("--skip-boundary and --boundary-only are mutually exclusive")

    expected_output_tokens = {}
    records = []
    if not args.skip_boundary:
        # Qwen3 tokenizes the 80-token-target prompt to roughly 96 actual tokens,
        # so 64 generated tokens exercise the first 128-token page boundary.
        for boundary, prompt_tokens in ((128, 80), (512, 512)):
            group = f"boundary_{boundary}"
            expected_output_tokens[group] = args.output_tokens
            records.extend(
                run_group(
                    args.url,
                    args.model,
                    group,
                    [f"boundary-{boundary}"],
                    prompt_tokens,
                    args.output_tokens,
                    args.rounds,
                )
            )
    if not args.boundary_only:
        group = f"concurrency_{args.concurrency}"
        expected_output_tokens[group] = args.output_tokens
        records.extend(
            run_group(
                args.url,
                args.model,
                group,
                [f"stable-{index}" for index in range(args.concurrency)],
                512,
                args.output_tokens,
                args.rounds,
            )
        )

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "rounds": args.rounds,
        "request_count": len(records),
        **summarize(records, expected_output_tokens, args.allow_concurrent_unstable),
    }
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump({"report": report, "records": records}, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 1 if report["request_errors"] or report["unstable_cases"] else 0


if __name__ == "__main__":
    sys.exit(main())
