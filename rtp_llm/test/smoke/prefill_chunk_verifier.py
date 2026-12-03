"""Verify sequential Prefill chunks against PD smoke response and request logs."""

import json
import logging
import re
from datetime import datetime
from pathlib import Path

_CHUNK_LINE = re.compile(
    r'model_input: GptModelInputs \{ trace_ids: "([^"\n]*)", '
    r"combo_tokens: Tensor\([^\n]*?shape=\[(\d+)\]"
)
_TIMESTAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{1,6})\]")


def _read_prefill_logs(log_dir: Path, traces: set[str], mtp: bool):
    requests = {}
    chunks = {trace: [] for trace in traces}
    seen_chunks = set()
    for file in sorted(log_dir.rglob("*.log*")):
        if not file.is_file():
            continue
        request_log = "prefill_requests" in file.relative_to(log_dir).parts
        with file.open(errors="replace") as log:
            for line in log:
                if request_log:
                    if not line.startswith("{"):
                        continue
                    request = json.loads(line)["request"]
                    trace = request.get("generate_config", {}).get(
                        "trace_id"
                    ) or request.get("request_info", {}).get("trace_id")
                    if trace not in traces:
                        continue
                    if requests.setdefault(trace, request) != request:
                        raise AssertionError(f"{trace}: different Prefill RPC requests")
                    continue
                if mtp and (
                    "[RANK 0]" not in line
                    or "prefill target model model_input:" not in line
                ):
                    continue
                match = _CHUNK_LINE.search(line)
                if not match:
                    continue
                trace_ids, rows = match.groups()
                batch = [
                    trace.strip() for trace in trace_ids.split(",") if trace.strip()
                ]
                if not traces.intersection(batch):
                    continue
                if len(batch) != 1:
                    raise AssertionError(f"Expected a single-request Prefill: {batch}")
                key = line.rstrip("\n")
                if key not in seen_chunks:
                    timestamp = _TIMESTAMP.match(line)
                    if timestamp is None:
                        raise AssertionError(
                            f"{batch[0]}: Prefill forward has no timestamp"
                        )
                    seen_chunks.add(key)
                    chunks[batch[0]].append(
                        (datetime.fromisoformat(timestamp.group(1)), int(rows))
                    )
    for trace, entries in chunks.items():
        entries.sort(key=lambda entry: entry[0])
        if len({timestamp for timestamp, _ in entries}) != len(entries):
            raise AssertionError(f"{trace}: ambiguous Prefill forward order")
        chunks[trace] = [rows for _, rows in entries]
    return requests, chunks


def _image_count(case: dict) -> int:
    return sum(
        part["type"] == "image_url"
        for message in case["query"]["messages"]
        if isinstance(message["content"], list)
        for part in message["content"]
    )


def _verify_video_spans(trace, spans, expected, response, reuse, prefix_reused):
    actual = [dict(span, offset=span.get("offset", 0)) for span in spans]
    if not expected or actual != expected:
        raise AssertionError(
            f"{trace}: Prefill video frame spans do not match the fixture: {actual}"
        )
    details = response.usage.prompt_tokens_details
    video_tokens = getattr(details, "video_tokens", None) or 0
    if video_tokens != sum(span["length"] for span in actual):
        raise AssertionError(
            f"{trace}: Prefill video spans do not match video token count"
        )
    reused = [span["offset"] + span["length"] <= reuse for span in actual]
    if any(frame_reused != prefix_reused for frame_reused in reused):
        raise AssertionError(
            f"{trace}: Prefill reuse did not match video frame coverage: {reused}"
        )
    return {
        "video_tokens": video_tokens,
        "video_spans": actual,
        "reused_video_frames": reused,
    }


def verify_prefill_chunks(
    output_dir: Path,
    cases: list[dict],
    responses: list,
    chunk_size: int,
    *,
    mtp: bool = False,
) -> None:
    """Check the forwarded suffix and the fixture's media spans."""
    trace_ids = [case["query"]["trace_id"] for case in cases]
    if not trace_ids or len(set(trace_ids)) != len(trace_ids):
        raise ValueError("Sequential Prefill verification requires unique trace IDs")
    if len(responses) != len(cases) or chunk_size <= 0:
        raise ValueError(
            "Prefill verification requires one response per case and a positive chunk size"
        )
    requests, forwarded = _read_prefill_logs(
        output_dir / "prefill_logs", set(trace_ids), mtp
    )
    verified = []
    for trace, case, response in zip(trace_ids, cases, responses):
        if response is None or trace not in requests:
            raise AssertionError(f"{trace}: missing response or Prefill RPC input")
        prompt = response.usage.prompt_tokens
        reuse = response.aux_info.prefill_local_reuse_len
        image_tokens = (
            getattr(response.usage.prompt_tokens_details, "image_tokens", None) or 0
        )
        if not 0 <= reuse < prompt or len(requests[trace]["token_ids"]) != prompt:
            raise AssertionError(
                f"{trace}: inconsistent Prefill input length or reuse: {prompt=}, {reuse=}"
            )

        # Single-request FIFO admits full grants followed by at most one
        # short grant. The reader restores timestamp order across rotated files.
        full_chunks, last_chunk = divmod(prompt - reuse, chunk_size)
        expected = [chunk_size] * full_chunks
        if last_chunk:
            expected.append(last_chunk)
        sizes = forwarded[trace]
        if sizes != expected:
            raise AssertionError(
                f"{trace}: Prefill rows {sizes} do not match expected {expected}"
            )
        chunks = []
        start = reuse
        for size in sizes:
            chunks.append([start, start + size])
            start += size

        spans = requests[trace].get("multimodal_token_layout", {}).get("spans", [])
        compare = case["compare_config"]
        expected_video_spans = compare.get("prefill_chunk_video_spans")
        if expected_video_spans is None:
            if (
                len(spans) != _image_count(case)
                or sum(span["length"] for span in spans) != image_tokens
            ):
                raise AssertionError(
                    f"{trace}: Prefill image spans do not match response image count"
                )
            video_evidence = {}
        else:
            if _image_count(case) or image_tokens:
                raise AssertionError(f"{trace}: expected a video-only fixture")
            video_evidence = _verify_video_spans(
                trace,
                spans,
                expected_video_spans,
                response,
                reuse,
                compare["prefill_chunk_video_prefix_reused"],
            )
        crossed = []
        for span in spans:
            start = span.get("offset", 0)
            end = start + span["length"]
            if not 0 <= start < end <= prompt:
                raise AssertionError(f"{trace}: invalid Prefill image span {span}")
            crossed.append(any(start < boundary < end for _, boundary in chunks[:-1]))
        for index in case["compare_config"].get("prefill_chunk_image_crossings", []):
            if not 0 <= index < len(crossed) or not crossed[index]:
                raise AssertionError(
                    f"{trace}: image {index} did not cross a Prefill chunk boundary"
                )
        verified.append(
            {
                "trace_id": trace,
                "prompt_tokens": prompt,
                "prefill_local_reuse_len": reuse,
                "image_tokens": image_tokens,
                "chunks": chunks,
                "image_spans": spans if expected_video_spans is None else [],
                "crossed_image_spans": crossed if expected_video_spans is None else [],
                **video_evidence,
            }
        )
        logging.info(
            "%s: %d Prefill chunks, %d reused + %d forwarded = %d prompt tokens, image crossings %s",
            trace,
            len(chunks),
            reuse,
            sum(sizes),
            prompt,
            crossed,
        )
    (output_dir / "prefill-chunk-verification.json").write_text(
        json.dumps(verified, indent=2) + "\n"
    )
