"""Minimal K3.1 TP8EP8CP8 PREFILL (with MTP) timeline capture smoke test."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import statistics
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rtp_llm.test.utils.maga_server_manager import MagaServerManager

CHECKPOINT_ROOT = Path("/mnt/fuse/smoke-test/hf")

# Deterministic diverse prose block so DSA FP8 Indexer top-k scoring sees
# realistic token entropy instead of degenerate single-token repetition.
_DIVERSE_WORDS = (
    "distributed inference engines coordinate attention caches across tensor parallel "
    "ranks while sparse indexers select relevant memory blocks during long context "
    "prefill stages; numerical stability depends on quantization scales, rotary "
    "embeddings, gating projections, linear recurrence states, routed experts, "
    "all-gather communication buffers, and synchronized execution streams across "
    "hardware accelerators under sustained batch workloads. "
    "Meanwhile speculative decoding prepares compact draft states after the main "
    "transformer finishes verifying prompt tokens, keeping host scheduling overhead "
    "hidden behind dense matrix multiplications and fused kernel pipelines. "
    "In 2026 benchmarks, verifying 70K context sequences measures indexer scoring, "
    "sparse MLA bandwidth, NVFP4 MoE throughput, and CP8 collective balance cleanly. "
).split()


def _env_int_list(name: str, default: str) -> list[int]:
    raw = os.environ.get(name, default)
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"{name} must contain positive integers, got {raw!r}")
    return values


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _post_json(
    url: str, payload: dict[str, Any], timeout: float = 600.0
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"POST {url} HTTP {resp.status}: {body[:400]}")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"POST {url} HTTP {exc.code}: {detail}") from exc


def _tokenize_len(base_url: str, prompt: str) -> int:
    body = _post_json(f"{base_url}/tokenize", {"prompt": prompt}, timeout=120.0)
    token_ids = body.get("token_ids")
    if not isinstance(token_ids, list):
        raise RuntimeError(f"invalid /tokenize response: {body}")
    return len(token_ids)


def _make_diverse_text(word_count: int) -> str:
    n = len(_DIVERSE_WORDS)
    full, rem = divmod(word_count, n)
    # Vary periodic section tags slightly so blocks are not byte-identical.
    parts: list[str] = []
    block = " ".join(_DIVERSE_WORDS)
    for i in range(full):
        parts.append(f"[sec{i % 997}] {block}")
    if rem:
        parts.append(" ".join(_DIVERSE_WORDS[:rem]))
    return " ".join(parts)


def _build_exact_diverse_prompt(base_url: str, target_len: int) -> str:
    lo, hi = 1, target_len * 2
    best_prompt = _make_diverse_text(target_len)
    best_len = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt = _make_diverse_text(mid)
        tok_len = _tokenize_len(base_url, prompt)
        if tok_len == target_len:
            return prompt
        if tok_len < target_len:
            best_prompt, best_len = prompt, tok_len
            lo = mid + 1
        else:
            hi = mid - 1
    for suffix in (" 0", " 1", " a", ".", "\n"):
        cand = best_prompt
        cur_len = best_len
        while cur_len < target_len:
            cand += suffix
            cur_len = _tokenize_len(base_url, cand)
            if cur_len == target_len:
                return cand
    raise RuntimeError(
        f"failed to fit prompt to exact token length {target_len} (closest={best_len})"
    )


def _configure_scheduler(base_url: str, batch_size: int) -> None:
    last_err = ""
    for _ in range(10):
        try:
            body = _post_json(
                f"{base_url}/update_scheduler_info",
                {"batch_size": batch_size, "mode": "prefill"},
                timeout=60.0,
            )
            if body.get("status") == "ok":
                return
            last_err = str(body)
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise RuntimeError(
        f"update_scheduler_info(bs={batch_size}, mode=prefill) failed: {last_err}"
    )


def _run_prefill_batch(
    base_url: str,
    batch_size: int,
    prompt: str,
    output_len: int,
) -> tuple[list[dict[str, Any]], float]:
    gen_cfg: dict[str, Any] = {
        "max_new_tokens": output_len,
        "min_new_tokens": output_len,
        "top_k": 1,
    }
    payload = {"prompt": prompt, "generate_config": gen_cfg}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=batch_size) as pool:
        futures = [
            pool.submit(_post_json, base_url, payload, 600.0) for _ in range(batch_size)
        ]
        resps = [f.result() for f in futures]
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return resps, elapsed_ms


def _wait_for_traces(
    trace_dir: Path,
    trace_name: str,
    before: set[Path],
    expected_ranks: int,
    timeout_s: float = 300.0,
) -> list[Path]:
    deadline = time.monotonic() + timeout_s
    seen_sizes: dict[Path, int] = {}
    stable_ticks: dict[Path, int] = {}
    verified: set[Path] = set()
    while time.monotonic() < deadline:
        for path in sorted(trace_dir.glob(f"{trace_name}*.json")):
            if path in before or path in verified:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > 0 and seen_sizes.get(path) == size:
                stable_ticks[path] = stable_ticks.get(path, 0) + 1
                if stable_ticks[path] >= 2:
                    try:
                        with path.open("rb") as f:
                            f.seek(max(0, size - 64))
                            tail = f.read().strip()
                        if tail.endswith(b"}"):
                            verified.add(path)
                    except OSError:
                        continue
            else:
                seen_sizes[path] = size
                stable_ticks[path] = 0
        if len(verified) >= expected_ranks:
            return sorted(verified)
        time.sleep(1.0)
    raise RuntimeError(
        f"timed out waiting for {expected_ranks} trace(s) matching "
        f"{trace_name}*.json in {trace_dir} (got {len(verified)})"
    )


def _count_gpu_kernels(trace_path: Path) -> tuple[int, int]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    events = data.get("traceEvents", [])
    gpu_kernels = sum(
        1
        for ev in events
        if isinstance(ev, dict)
        and str(ev.get("cat", "")).lower() in ("kernel", "gpu_memcpy", "gpu_memset")
    )
    return len(events), gpu_kernels


class KimiK31PrefillPerfTest(unittest.TestCase):
    def test_prefill_timeline(self) -> None:
        batch_sizes = _env_int_list("K31_PREFILL_BS", "1")
        seq_lens = _env_int_list("K31_PREFILL_LEN", "71680")
        output_len = int(os.environ.get("K31_PREFILL_OUTPUT_LEN", "1"))
        warmup_rounds = int(os.environ.get("K31_PREFILL_WARMUP_ROUNDS", "2"))
        start_step = int(os.environ.get("K31_PREFILL_PROFILE_START_STEP", "0"))
        profile_steps = int(os.environ.get("K31_PREFILL_PROFILE_STEPS", "10"))
        all_ranks = _env_bool("K31_PREFILL_PROFILE_ALL_RANKS", True)
        keep_ranks_raw = os.environ.get("K31_PREFILL_KEEP_RANKS", "all").strip().lower()
        keep_ranks = (
            None
            if keep_ranks_raw in ("", "all", "*")
            else {int(tok.strip()) for tok in keep_ranks_raw.split(",") if tok.strip()}
        )

        checkpoint = Path(
            os.environ.get("K31_PREFILL_CHECKPOINT", str(CHECKPOINT_ROOT / "Kimi-K3.1"))
        )
        draft = Path(
            os.environ.get(
                "K31_PREFILL_DRAFT_CHECKPOINT", str(CHECKPOINT_ROOT / "Kimi-K3.1-MTP")
            )
        )
        self.assertTrue(checkpoint.exists(), f"missing checkpoint: {checkpoint}")
        self.assertTrue(draft.exists(), f"missing draft checkpoint: {draft}")

        out_root = Path(
            os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "/tmp/kimi-k31-prefill-perf")
        )
        trace_dir = out_root / "timeline"
        trace_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="k31-prefill-", dir="/tmp") as runtime:
            server = MagaServerManager(
                role_name="k31_prefill_perf",
                smoke_args_str=os.environ["SMOKE_ARGS"],
                env_args={
                    "SP_CHECKPOINT_PATH": str(draft),
                    "TORCH_CUDA_PROFILER_DIR": str(trace_dir),
                    "TMPDIR": runtime,
                    "RTP_LLM_CPU_TP_BROADCASTER_DIR": runtime,
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
            )
            try:
                started = time.monotonic()
                self.assertTrue(
                    server.start_server(
                        model_path=str(checkpoint),
                        model_type="kimi_k31",
                        timeout=1800,
                    ),
                    f"K3.1 PREFILL failed to start, exit_code={server.exit_code}",
                )
                print(
                    f"K3.1 PREFILL started in {time.monotonic() - started:.2f}s",
                    flush=True,
                )
                base_url = f"http://127.0.0.1:{server.port}"
                prompts = {
                    seq_len: _build_exact_diverse_prompt(base_url, seq_len)
                    for seq_len in seq_lens
                }

                for bs in batch_sizes:
                    _configure_scheduler(base_url, bs)
                    for seq_len in seq_lens:
                        prompt = prompts[seq_len]
                        for w in range(warmup_rounds):
                            resps, elapsed_ms = _run_prefill_batch(
                                base_url, bs, prompt, output_len
                            )
                            got_in = int(
                                (resps[0].get("aux_info") or {}).get("input_len", 0)
                            )
                            self.assertEqual(got_in, seq_len)
                            print(
                                f"PREFILL_WARMUP {w + 1}/{warmup_rounds} "
                                f"bs={bs} len={seq_len} wall_ms={elapsed_ms:.1f} "
                                f"tps={bs * seq_len / (elapsed_ms / 1000.0):.1f}",
                                flush=True,
                            )

                        trace_name = f"k31_prefill_bs{bs}_l{seq_len}"
                        before = set(trace_dir.glob(f"{trace_name}*.json"))
                        start_resp = _post_json(
                            f"{base_url}/start_profile",
                            {
                                "gen_timeline": True,
                                "trace_name": trace_name,
                                "start_step": start_step,
                                "num_steps": profile_steps,
                                "enable_all_rank": all_ranks,
                            },
                            timeout=60.0,
                        )
                        self.assertEqual(start_resp.get("status"), "ok", start_resp)

                        total_rounds = start_step + profile_steps
                        round_ms: list[float] = []
                        for i in range(total_rounds):
                            resps, elapsed_ms = _run_prefill_batch(
                                base_url, bs, prompt, output_len
                            )
                            got_in = int(
                                (resps[0].get("aux_info") or {}).get("input_len", 0)
                            )
                            self.assertEqual(got_in, seq_len)
                            round_ms.append(elapsed_ms)
                            print(
                                f"PREFILL_ROUND {i + 1}/{total_rounds} "
                                f"bs={bs} len={seq_len} wall_ms={elapsed_ms:.1f} "
                                f"tps={bs * seq_len / (elapsed_ms / 1000.0):.1f}",
                                flush=True,
                            )
                        print(
                            f"PREFILL_SUMMARY bs={bs} len={seq_len} "
                            f"med_wall_ms={statistics.median(round_ms):.1f} "
                            f"min_wall_ms={min(round_ms):.1f} "
                            f"med_tps={bs * seq_len / (statistics.median(round_ms) / 1000.0):.1f}",
                            flush=True,
                        )

                        expected_ranks = 8 if all_ranks else 1
                        traces = _wait_for_traces(
                            trace_dir, trace_name, before, expected_ranks
                        )
                        kept_paths: list[Path] = []
                        for trace_path in traces:
                            name = trace_path.name
                            keep = (
                                not all_ranks
                                or keep_ranks is None
                                or any(f"_wr{r}_" in name for r in keep_ranks)
                            )
                            if keep:
                                total_ev, gpu_kernels = _count_gpu_kernels(trace_path)
                                self.assertGreater(
                                    gpu_kernels,
                                    0,
                                    f"trace {trace_path} has no GPU kernel events",
                                )
                                gz_path = trace_path.with_suffix(".json.gz")
                                with trace_path.open("rb") as src, gzip.open(
                                    gz_path, "wb", compresslevel=3
                                ) as dst:
                                    shutil.copyfileobj(src, dst)
                                print(
                                    f"TIMELINE saved={gz_path} "
                                    f"raw_mb={trace_path.stat().st_size / 1e6:.2f} "
                                    f"gz_mb={gz_path.stat().st_size / 1e6:.2f} "
                                    f"events={total_ev} gpu_kernels={gpu_kernels}",
                                    flush=True,
                                )
                                kept_paths.append(gz_path)
                            trace_path.unlink(missing_ok=True)
                            zip_dup = Path(f"{trace_path}.zip")
                            zip_dup.unlink(missing_ok=True)
                        expected_kept = (
                            expected_ranks
                            if (not all_ranks or keep_ranks is None)
                            else min(len(keep_ranks), expected_ranks)
                        )
                        self.assertGreaterEqual(
                            len(kept_paths),
                            expected_kept,
                            f"expected {expected_kept} kept traces, got {kept_paths}",
                        )
            finally:
                server.stop_server()


if __name__ == "__main__":
    unittest.main()
