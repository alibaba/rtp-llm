"""Benchmark online serving throughput and streaming latency.

On the client side, run:
    python benchmark/benchmark_serving.py \
        --backend <backend> \
        --tokenizer <your_model> --dataset <target_dataset> \
        --request-rate <request_rate>
"""

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    List,
    Optional,
    Tuple,
)

import aiohttp
import numpy as np
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# (prompt len, output len, latency) kept for backward compatibility
REQUEST_LATENCY: List[Tuple[int, int, float]] = []

BACKEND_DEFAULT_ENDPOINTS: Dict[str, str] = {
    "vllm": "/generate",
    "tgi": "/generate",
    "rtp-llm": "",
    "trt": "/v2/models/ensemble/generate",
    "openai-chat": "/v1/chat/completions",
    "anthropic-messages": "/v1/messages",
}

STREAMING_BACKENDS = {"openai-chat", "anthropic-messages"}


@dataclass
class RequestMetrics:
    """Per-request timing and outcome metrics."""

    prompt_len: int
    output_len: int
    latency: float
    ttft: Optional[float] = None
    itl: List[float] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None


@dataclass
class BenchmarkSummary:
    """Aggregated benchmark throughput and latency statistics."""

    completed_requests: int
    failed_requests: int
    total_time_s: float
    requests_per_s: float
    input_tokens_per_s: float
    output_tokens_per_s: float
    total_tokens_per_s: float
    latency_ms: Dict[str, float]
    per_token_latency_ms: Dict[str, float]
    per_output_token_latency_ms: Dict[str, float]
    ttft_ms: Optional[Dict[str, float]] = None
    tpot_ms: Optional[Dict[str, float]] = None
    itl_ms: Optional[Dict[str, float]] = None


def sample_requests(
    dataset_path: str,
    num_requests: int,
    tokenizer: "PreTrainedTokenizerBase",
) -> List[Tuple[str, int, int]]:
    """Load ShareGPT-style dataset and return filtered (prompt, prompt_len, output_len) tuples."""
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = [data for data in dataset if len(data["conversations"]) >= 2]
    dataset = [
        (data["conversations"][0]["value"], data["conversations"][1]["value"])
        for data in dataset
    ]

    dataset = dataset[: min(num_requests * 2, len(dataset))]
    if not dataset:
        return []

    prompts = [prompt for prompt, _ in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    completions = [completion for _, completion in dataset]
    completion_token_ids = tokenizer(completions).input_ids

    filtered_dataset: List[Tuple[str, int, int]] = []
    for i in range(len(dataset)):
        prompt_len = len(prompt_token_ids[i])
        output_len = len(completion_token_ids[i])
        if prompt_len < 4 or output_len < 4:
            continue
        if prompt_len > 1024 or prompt_len + output_len > 2048:
            continue
        filtered_dataset.append((prompts[i], prompt_len, output_len))

    return filtered_dataset[:num_requests]


async def get_request(
    input_requests: List[Tuple[str, int, int]],
    request_rate: float,
) -> AsyncGenerator[Tuple[str, int, int], None]:
    """Yield requests according to a Poisson arrival process."""
    if request_rate <= 0:
        raise ValueError("request_rate must be > 0")
    for request in input_requests:
        yield request
        if request_rate == float("inf"):
            continue
        interval = np.random.exponential(1.0 / request_rate)
        await asyncio.sleep(interval)


def build_api_url(
    backend: str,
    host: str,
    port: int,
    endpoint: Optional[str] = None,
) -> str:
    """Build target HTTP URL for the selected backend and optional endpoint override."""
    if backend not in BACKEND_DEFAULT_ENDPOINTS:
        raise ValueError(f"Unknown backend: {backend}")
    if endpoint is not None:
        normalized = f"/{endpoint.lstrip('/')}" if endpoint else ""
        return f"http://{host}:{port}{normalized}"
    return f"http://{host}:{port}{BACKEND_DEFAULT_ENDPOINTS[backend]}"


def build_request_headers(
    backend: str,
    api_key: Optional[str] = None,
) -> Dict[str, str]:
    """Build HTTP headers appropriate for the target backend."""
    headers: Dict[str, str] = {"User-Agent": "Benchmark Client"}
    if backend == "openai-chat" and api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif backend == "anthropic-messages":
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["x-api-key"] = api_key
    return headers


def _reject_beam_search(backend: str, use_beam_search: bool) -> None:
    if use_beam_search:
        raise ValueError(f"Beam search is not supported for backend: {backend}")


def _build_anthropic_payload(
    prompt: str,
    output_len: int,
    model: str,
    stream: bool,
    thinking_budget: Optional[int],
) -> Dict[str, Any]:
    max_tokens = output_len
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if thinking_budget is not None and thinking_budget > 0:
        payload["max_tokens"] = max(max_tokens, thinking_budget + 1)
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    return payload


def build_request_payload(
    backend: str,
    prompt: str,
    output_len: int,
    best_of: int = 1,
    use_beam_search: bool = False,
    model: str = "default",
    stream: bool = False,
    thinking_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct the JSON request payload for the specified backend."""
    if backend == "vllm":
        return {
            "prompt": prompt,
            "n": 1,
            "best_of": best_of,
            "use_beam_search": use_beam_search,
            "temperature": 0.0 if use_beam_search else 1.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_tokens": output_len,
            "ignore_eos": True,
            "stream": False,
        }
    if backend == "tgi":
        _reject_beam_search(backend, use_beam_search)
        return {
            "inputs": prompt,
            "parameters": {
                "best_of": best_of,
                "max_new_tokens": output_len,
                "do_sample": True,
            },
        }
    if backend == "rtp-llm":
        _reject_beam_search(backend, use_beam_search)
        return {
            "prompt": prompt,
            "top_k": 1,
            "print_stop_words": True,
            "min_new_tokens": output_len,
            "max_new_tokens": output_len,
        }
    if backend == "trt":
        _reject_beam_search(backend, use_beam_search)
        return {
            "text_input": prompt,
            "top_k": 1,
            "stream": False,
            "return_log_probs": False,
            "max_tokens": output_len,
            "min_length": output_len,
        }
    if backend == "openai-chat":
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": output_len,
            "temperature": 0.0 if use_beam_search else 1.0,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload
    if backend == "anthropic-messages":
        return _build_anthropic_payload(
            prompt=prompt,
            output_len=output_len,
            model=model,
            stream=stream,
            thinking_budget=thinking_budget,
        )
    raise ValueError(f"Unknown backend: {backend}")


def _openai_choice_has_token(choice: Dict[str, Any]) -> bool:
    if "delta" not in choice or not choice["delta"]:
        return False
    delta = choice["delta"]
    return any(
        k in delta and delta[k]
        for k in ("content", "reasoning_content", "tool_calls")
    )


def _extract_usage_int(payload: Dict[str, Any], token_key: str) -> Optional[int]:
    if "usage" not in payload or payload["usage"] is None:
        return None
    usage = payload["usage"]
    if token_key not in usage or usage[token_key] is None:
        return None
    return int(usage[token_key])


def _extract_openai_sse_chunk(data: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
    """Inspect an OpenAI chat streaming chunk for token activity and completion usage."""
    if "error" in data:
        raise RuntimeError(f"Server returned SSE error: {data['error']}")

    has_token = False
    if "choices" in data and data["choices"]:
        has_token = any(_openai_choice_has_token(choice) for choice in data["choices"])

    return has_token, _extract_usage_int(data, "completion_tokens")


def _extract_anthropic_sse_chunk(data: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
    """Inspect an Anthropic Messages SSE payload for token activity and output usage."""
    if "type" not in data:
        return False, None

    event_type = data["type"]
    if event_type == "error":
        err = data["error"] if "error" in data else data
        raise RuntimeError(f"Server returned SSE error: {err}")

    if event_type == "content_block_delta":
        if "delta" not in data or not data["delta"]:
            return False, None
        delta = data["delta"]
        has_token = any(
            k in delta and delta[k] for k in ("text", "thinking", "partial_json")
        )
        return has_token, None

    if event_type == "message_delta":
        return False, _extract_usage_int(data, "output_tokens")

    return False, None


def _parse_sse_chunk(
    backend: str,
    data: Dict[str, Any],
) -> Tuple[bool, Optional[int]]:
    if backend == "openai-chat":
        return _extract_openai_sse_chunk(data)
    if backend == "anthropic-messages":
        return _extract_anthropic_sse_chunk(data)
    raise ValueError(f"Streaming SSE not supported for backend: {backend}")


@dataclass
class _SSEStreamState:
    request_start_time: float
    ttft: Optional[float] = None
    last_token_time: Optional[float] = None
    itl: List[float] = field(default_factory=list)
    usage_output_tokens: Optional[int] = None


def _process_sse_line(
    raw_line: bytes,
    backend: str,
    state: _SSEStreamState,
) -> bool:
    """Process one SSE line; return True when stream termination marker is reached."""
    line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace").strip()
    if not line or not line.startswith("data:"):
        return False

    payload_str = line[5:].strip()
    if payload_str == "[DONE]":
        return True

    data = json.loads(payload_str)
    has_token, chunk_usage = _parse_sse_chunk(backend, data)
    if chunk_usage is not None:
        state.usage_output_tokens = chunk_usage

    if has_token:
        now = time.perf_counter()
        if state.ttft is None:
            state.ttft = now - state.request_start_time
        elif state.last_token_time is not None:
            state.itl.append(now - state.last_token_time)
        state.last_token_time = now

    return "type" in data and data["type"] == "message_stop"


async def _read_sse_stream(
    response: aiohttp.ClientResponse,
    backend: str,
    request_start_time: float,
) -> Tuple[Optional[float], List[float], Optional[int]]:
    """Parse line-buffered SSE events and measure TTFT, ITL, and output token count."""
    buffer = bytearray()
    state = _SSEStreamState(request_start_time=request_start_time)

    async for chunk in response.content.iter_any():
        buffer.extend(chunk)
        while b"\n" in buffer:
            newline_idx = buffer.index(b"\n")
            raw_line = bytes(buffer[:newline_idx])
            del buffer[: newline_idx + 1]
            if _process_sse_line(raw_line, backend, state):
                return state.ttft, state.itl, state.usage_output_tokens

    if buffer:
        _process_sse_line(bytes(buffer), backend, state)

    return state.ttft, state.itl, state.usage_output_tokens


async def _execute_single_attempt(
    session: aiohttp.ClientSession,
    backend: str,
    api_url: str,
    headers: Dict[str, str],
    pload: Dict[str, Any],
    use_stream: bool,
    request_start_time: float,
) -> Tuple[Optional[float], List[float], Optional[int]]:
    """Execute one HTTP request attempt and return (ttft, itl, usage_output_tokens)."""
    async with session.post(api_url, headers=headers, json=pload) as response:
        if response.status >= 400:
            body = await response.text()
            raise RuntimeError(f"HTTP {response.status}: {body[:500]}")

        if use_stream:
            return await _read_sse_stream(response, backend, request_start_time)

        raw_body = await response.read()
        output = json.loads(raw_body.decode("utf-8"))
        if "error" in output or "error_code" in output:
            raise RuntimeError(f"Server error payload: {output}")

        usage_tokens = _extract_non_streaming_output_tokens(backend, output)
        return None, [], usage_tokens


def _extract_non_streaming_output_tokens(
    backend: str,
    output: Dict[str, Any],
) -> Optional[int]:
    if backend == "openai-chat":
        return _extract_usage_int(output, "completion_tokens")
    if backend == "anthropic-messages":
        return _extract_usage_int(output, "output_tokens")
    return None


async def send_request(
    backend: str,
    api_url: str,
    prompt: str,
    prompt_len: int,
    output_len: int,
    best_of: int,
    use_beam_search: bool,
    pbar: Any,
    sem: asyncio.Semaphore,
    session: Optional[aiohttp.ClientSession] = None,
    model: str = "default",
    api_key: Optional[str] = None,
    stream: bool = False,
    thinking_budget: Optional[int] = None,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> RequestMetrics:
    """Send a single benchmark request with bounded retries and record latency metrics."""
    use_stream = stream and backend in STREAMING_BACKENDS
    headers = build_request_headers(backend, api_key=api_key)
    pload = build_request_payload(
        backend=backend,
        prompt=prompt,
        output_len=output_len,
        best_of=best_of,
        use_beam_search=use_beam_search,
        model=model,
        stream=use_stream,
        thinking_budget=thinking_budget,
    )

    owns_session = session is None
    if owns_session:
        timeout = aiohttp.ClientTimeout(total=3 * 3600)
        session = aiohttp.ClientSession(timeout=timeout)

    try:
        return await _run_request_with_retries(
            session=session,
            backend=backend,
            api_url=api_url,
            headers=headers,
            pload=pload,
            prompt_len=prompt_len,
            output_len=output_len,
            use_stream=use_stream,
            pbar=pbar,
            sem=sem,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
    finally:
        if owns_session:
            await session.close()


async def _run_request_with_retries(
    session: aiohttp.ClientSession,
    backend: str,
    api_url: str,
    headers: Dict[str, str],
    pload: Dict[str, Any],
    prompt_len: int,
    output_len: int,
    use_stream: bool,
    pbar: Any,
    sem: asyncio.Semaphore,
    max_retries: int,
    retry_backoff: float,
) -> RequestMetrics:
    last_error: Optional[str] = None
    attempts = max(1, max_retries + 1)

    for attempt in range(attempts):
        try:
            async with sem:
                request_start_time = time.perf_counter()
                ttft, itl, usage_tokens = await _execute_single_attempt(
                    session=session,
                    backend=backend,
                    api_url=api_url,
                    headers=headers,
                    pload=pload,
                    use_stream=use_stream,
                    request_start_time=request_start_time,
                )
                request_latency = time.perf_counter() - request_start_time
            resolved_output_len = usage_tokens if usage_tokens is not None else output_len
            if pbar is not None:
                pbar.update(1)
            REQUEST_LATENCY.append((prompt_len, resolved_output_len, request_latency))
            return RequestMetrics(
                prompt_len=prompt_len,
                output_len=resolved_output_len,
                latency=request_latency,
                ttft=ttft,
                itl=itl,
                success=True,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = str(exc)
            if attempt < attempts - 1 and retry_backoff > 0:
                await asyncio.sleep(retry_backoff * (2 ** attempt))

    if pbar is not None:
        pbar.update(1)
    return RequestMetrics(
        prompt_len=prompt_len,
        output_len=0,
        latency=0.0,
        success=False,
        error=last_error,
    )


async def benchmark(
    backend: str,
    api_url: str,
    input_requests: List[Tuple[str, int, int]],
    best_of: int,
    use_beam_search: bool,
    request_rate: float,
    max_batch_size: int,
    model: str = "default",
    api_key: Optional[str] = None,
    stream: bool = False,
    thinking_budget: Optional[int] = None,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> List[RequestMetrics]:
    """Run all benchmark requests concurrently with a shared HTTP client session."""
    tasks: List[asyncio.Task[RequestMetrics]] = []
    sem = asyncio.Semaphore(max_batch_size)
    pbar = tqdm(total=len(input_requests))
    timeout = aiohttp.ClientTimeout(total=3 * 3600)
    connector = aiohttp.TCPConnector(limit=0)

    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            try:
                async for request in get_request(input_requests, request_rate):
                    prompt, prompt_len, output_len = request
                    task = asyncio.create_task(
                        send_request(
                            backend=backend,
                            api_url=api_url,
                            prompt=prompt,
                            prompt_len=prompt_len,
                            output_len=output_len,
                            best_of=best_of,
                            use_beam_search=use_beam_search,
                            pbar=pbar,
                            sem=sem,
                            session=session,
                            model=model,
                            api_key=api_key,
                            stream=stream,
                            thinking_budget=thinking_budget,
                            max_retries=max_retries,
                            retry_backoff=retry_backoff,
                        )
                    )
                    tasks.append(task)
                return list(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                raise
    finally:
        pbar.close()


def _summarize_distribution(values: List[float], scale: float = 1.0) -> Dict[str, float]:
    scaled = [v * scale for v in values]
    return {
        "mean": float(np.mean(scaled)),
        "p50": float(np.percentile(scaled, 50)),
        "p90": float(np.percentile(scaled, 90)),
        "p99": float(np.percentile(scaled, 99)),
    }


def _distribution_or_zero(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return _summarize_distribution(values, scale=1000.0)


def compute_metrics(
    results: List[RequestMetrics],
    benchmark_time: float,
) -> Dict[str, Any]:
    """Compute throughput and mean/P50/P90/P99 latency metrics from request results."""
    succeeded = [r for r in results if r.success]
    failed_count = len(results) - len(succeeded)
    safe_time = benchmark_time if benchmark_time > 0 else 1e-9

    total_input = sum(r.prompt_len for r in succeeded)
    total_output = sum(r.output_len for r in succeeded)
    latencies = [r.latency for r in succeeded]
    per_token = [
        r.latency / (r.prompt_len + r.output_len)
        for r in succeeded
        if (r.prompt_len + r.output_len) > 0
    ]
    per_output_token = [r.latency / r.output_len for r in succeeded if r.output_len > 0]

    ttfts = [r.ttft for r in succeeded if r.ttft is not None]
    tpots = [
        (r.latency - r.ttft) / (r.output_len - 1)
        for r in succeeded
        if r.ttft is not None and r.output_len > 1
    ]
    itls = [delta for r in succeeded for delta in r.itl]

    summary = BenchmarkSummary(
        completed_requests=len(succeeded),
        failed_requests=failed_count,
        total_time_s=benchmark_time,
        requests_per_s=len(succeeded) / safe_time,
        input_tokens_per_s=total_input / safe_time,
        output_tokens_per_s=total_output / safe_time,
        total_tokens_per_s=(total_input + total_output) / safe_time,
        latency_ms=_distribution_or_zero(latencies),
        per_token_latency_ms=_distribution_or_zero(per_token),
        per_output_token_latency_ms=_distribution_or_zero(per_output_token),
        ttft_ms=_summarize_distribution(ttfts, scale=1000.0) if ttfts else None,
        tpot_ms=_summarize_distribution(tpots, scale=1000.0) if tpots else None,
        itl_ms=_summarize_distribution(itls, scale=1000.0) if itls else None,
    )
    return asdict(summary)


def _print_percentile_row(label: str, stats: Dict[str, float]) -> None:
    print(
        f"{label}: mean={stats['mean']:.2f} ms, "
        f"p50={stats['p50']:.2f} ms, p90={stats['p90']:.2f} ms, p99={stats['p99']:.2f} ms"
    )


def print_metrics(summary: Dict[str, Any]) -> None:
    """Print benchmark throughput and latency statistics to stdout."""
    print(f"Completed requests: {summary['completed_requests']} (failed: {summary['failed_requests']})")
    print(f"Total time: {summary['total_time_s']:.2f} s")
    print(f"Throughput: {summary['requests_per_s']:.2f} requests/s")
    print(f"Average latency: {summary['latency_ms']['mean'] / 1000.0:.2f} s")
    _print_percentile_row("End-to-end latency", summary["latency_ms"])
    _print_percentile_row("Latency per token", summary["per_token_latency_ms"])
    _print_percentile_row("Latency per output token", summary["per_output_token_latency_ms"])
    if "ttft_ms" in summary and summary["ttft_ms"] is not None:
        _print_percentile_row("TTFT", summary["ttft_ms"])
    if "tpot_ms" in summary and summary["tpot_ms"] is not None:
        _print_percentile_row("TPOT", summary["tpot_ms"])
    if "itl_ms" in summary and summary["itl_ms"] is not None:
        _print_percentile_row("ITL", summary["itl_ms"])
    print(f"input token Throughput: {summary['input_tokens_per_s']:.2f} tokens/s")
    print(f"output token Throughput: {summary['output_tokens_per_s']:.2f} tokens/s")
    print(f"total token Throughput: {summary['total_tokens_per_s']:.2f} tokens/s")


def _format_safe_args(args: argparse.Namespace) -> argparse.Namespace:
    """Return a copy of parsed args with sensitive credentials redacted for logging."""
    safe_dict = dict(vars(args))
    if "api_key" in safe_dict and safe_dict["api_key"]:
        safe_dict["api_key"] = "***"
    return argparse.Namespace(**safe_dict)


def main(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    print(_format_safe_args(args))
    random.seed(args.seed)
    np.random.seed(args.seed)
    REQUEST_LATENCY.clear()

    api_url = build_api_url(args.backend, args.host, args.port, endpoint=args.endpoint)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code, use_fast=False
    )
    input_requests = sample_requests(args.dataset, args.num_prompts, tokenizer)

    benchmark_start_time = time.perf_counter()
    results = asyncio.run(
        benchmark(
            backend=args.backend,
            api_url=api_url,
            input_requests=input_requests,
            best_of=args.best_of,
            use_beam_search=args.use_beam_search,
            request_rate=args.request_rate,
            max_batch_size=args.max_batch_size,
            model=args.model,
            api_key=args.api_key,
            stream=args.stream,
            thinking_budget=args.thinking_budget,
            max_retries=args.max_retries,
        )
    )
    benchmark_time = time.perf_counter() - benchmark_start_time

    summary = compute_metrics(results, benchmark_time)
    print_metrics(summary)

    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for benchmark_serving."""
    parser = argparse.ArgumentParser(
        description="Benchmark the online serving throughput and streaming latency."
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="rtp-llm",
        choices=list(BACKEND_DEFAULT_ENDPOINTS.keys()),
    )
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help="Optional endpoint path override (e.g. /v1/chat/completions).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="default",
        help="Model name sent to OpenAI/Anthropic compatible endpoints.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key sent via Bearer or x-api-key header.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable SSE streaming for OpenAI/Anthropic backends and measure TTFT/TPOT/ITL.",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional thinking budget_tokens for anthropic-messages backend.",
    )
    parser.add_argument(
        "--dataset", type=str, required=True, help="Path to the dataset."
    )
    parser.add_argument(
        "--tokenizer", type=str, required=True, help="Name or path of the tokenizer."
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=1,
        help="Generates `best_of` sequences per prompt and returns the best one.",
    )
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument(
        "--num-prompts", type=int, default=1000, help="Number of prompts to process."
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Number of requests per second. If this is inf, "
        "then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process to synthesize "
        "the request arrival times.",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=64,
        help="Limit max num requests sent at the same time.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per failed request.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from huggingface.",
    )
    parser.add_argument(
        "--save-result",
        type=str,
        default=None,
        help="Optional path to save aggregated benchmark metrics as JSON.",
    )
    return parser


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
