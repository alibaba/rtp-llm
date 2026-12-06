"""ERNIE-5.5-Flash-Preview real-checkpoint SM103 smoke & semantic golden contract.

Covers:
  * DP4+EP4 colocated (PDFUSION) and CP4+EP4 -> DP4+EP4 disaggregated (PD)
  * MXFP4 routed experts + FP8 attention/MLP + FlashIndexer + MultiMax LM head
  * FP8 KV cache on D-layers + DSpARK bundled draft (gamma=7) + CUDA Graph
  * Greedy determinism, Scenario (1) & (3) prefix reuse, DSpARK acceptance stats
  * OpenAI /v1/chat/completions via Ernie55Renderer (reasoning, non-thinking,
    tool calls, bilingual semantic coherence) + golden comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from transformers import AutoTokenizer

from rtp_llm.server.host_service import EndPoint, GroupEndPoint, ServiceRoute
from rtp_llm.test.utils.maga_server_manager import MagaServerManager

_PREVIEW_CKPT_CANDIDATES = (
    "/mnt/fuse/smoke-test/hf/baidu--ERNIE-5.5-Flash-Preview--ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe",
    "/mnt/local/models/ERNIE-5.5-Flash-Preview",
)
_PREVIEW_CKPT_ALIASES = _PREVIEW_CKPT_CANDIDATES + ("baidu/ERNIE-5.5-Flash-Preview",)


def _resolve_preview_ckpt(raw_path: str) -> str:
    if raw_path and (Path(raw_path) / "config.json").is_file():
        return raw_path
    norm = raw_path.rstrip("/")
    if not norm or norm in _PREVIEW_CKPT_ALIASES:
        for candidate in _PREVIEW_CKPT_CANDIDATES:
            if (Path(candidate) / "config.json").is_file():
                return candidate
    return raw_path


def _parse_flags(args_str: str) -> Dict[str, str]:
    flags: Dict[str, str] = {}
    tokens = shlex.split(args_str)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok[2:].split("=", 1)
                flags[k] = v
                i += 1
                continue
            v = "1"
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                v = tokens[i + 1]
                i += 1
            flags[tok[2:]] = v
        i += 1
    return flags


def _visible_gpus(default_ws: int) -> List[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [x.strip() for x in raw.split(",") if x.strip()]
    return [str(i) for i in range(default_ws)]


def _pick_separated_ports(min_gap: int = 24) -> Tuple[int, int]:
    p0 = int(MagaServerManager.get_free_port())
    for _ in range(32):
        p1 = int(MagaServerManager.get_free_port())
        if abs(p1 - p0) >= min_gap:
            return p0, p1
    return p0, p0 + min_gap


def _drop_flag(args_str: str, flag_name: str) -> List[str]:
    tokens = shlex.split(args_str)
    out: List[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == flag_name:
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        if tokens[i].startswith(flag_name + "="):
            i += 1
            continue
        out.append(tokens[i])
        i += 1
    return out


def _opt(mapping: Any, key: Any, default: Any = None) -> Any:
    return mapping[key] if mapping is not None and key in mapping else default


def _canonical_openai_result(resp: Dict[str, Any]) -> Dict[str, Any]:
    choices = _opt(resp, "choices") or []
    first = choices[0] if choices else {}
    msg = _opt(first, "message") or {}
    canonical_msg: Dict[str, Any] = {
        "role": _opt(msg, "role", "assistant"),
        "content": _opt(msg, "content"),
        "reasoning_content": _opt(msg, "reasoning_content"),
    }
    tool_calls = _opt(msg, "tool_calls")
    if tool_calls is not None:
        canonical_calls = []
        for idx, tc in enumerate(tool_calls):
            fn = _opt(tc, "function") or {}
            canonical_calls.append(
                {
                    "index": _opt(tc, "index", idx),
                    "type": _opt(tc, "type", "function"),
                    "function": {
                        "name": _opt(fn, "name"),
                        "arguments": _opt(fn, "arguments"),
                    },
                }
            )
        canonical_msg["tool_calls"] = canonical_calls
    return {
        "choices": [
            {
                "index": 0,
                "message": canonical_msg,
                "finish_reason": _opt(first, "finish_reason"),
            }
        ]
    }


def _golden_view(result: Dict[str, Any], strip_reasoning: bool) -> Dict[str, Any]:
    if not strip_reasoning:
        return result
    choices = []
    for choice in _opt(result, "choices") or []:
        msg = _opt(choice, "message") or {}
        filtered_msg = {k: v for k, v in msg.items() if k != "reasoning_content"}
        choices.append(
            {
                "index": _opt(choice, "index", 0),
                "message": filtered_msg,
                "finish_reason": _opt(choice, "finish_reason"),
            }
        )
    return {"choices": choices}


def _save_response_enabled() -> bool:
    return os.environ.get("SAVE_RESPONSE", "False") == "True"


class Ernie55PreviewSmokeTest(unittest.TestCase):
    pd_separation: bool = False
    smoke_mode: str = "dp"
    fixture_rel: str = "data/model/ernie55/preview_dp4_ep4_dspark_sm103.json"

    @classmethod
    def setUpClass(cls) -> None:
        cls.ckpt = _resolve_preview_ckpt(os.environ.get("CHECKPOINT_PATH", ""))
        if (
            not cls.ckpt
            or not (Path(cls.ckpt) / "model.safetensors.index.json").is_file()
        ):
            raise unittest.SkipTest(
                f"ERNIE-5.5-Flash-Preview checkpoint not visible: {cls.ckpt!r}"
            )
        smoke_root = Path(__file__).resolve().parents[2]
        cls.fixture_path = smoke_root / cls.fixture_rel
        cls.fixture = json.loads(cls.fixture_path.read_text(encoding="utf-8"))
        cls.tokenizer = AutoTokenizer.from_pretrained(
            cls.ckpt, trust_remote_code=True, local_files_only=True
        )
        cls.out_dir = Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "."))
        cls.out_dir.mkdir(parents=True, exist_ok=True)

        raw_smoke = os.environ.get(
            "SMOKE_ARGS",
            "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 "
            "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
            "--act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --max_seq_len 8192 "
            "--load_method fastsafetensors --fake_balance_expert 0 --reuse_cache 1 "
            "--enable_device_cache 1 --enable_memory_cache 1 --memory_cache_size_mb 4096 "
            "--frontend_server_count 1 --max_context_batch_size 4 --concurrency_limit 8 "
            "--enable_cuda_graph 1 --decode_capture_config 1,2,4 --warm_up 0 "
            "--sp_type dspark --sp_model_type ernie5_5_dspark --sp_act_type BF16 "
            "--gen_num_per_cycle 7 --kv_cache_mem_mb 32768 --reserver_runtime_mem_mb 32768",
        )
        cls._smoke_flags = _parse_flags(raw_smoke)
        cls.pd_separation = (
            _opt(cls._smoke_flags, "pd_sep", "0") == "1" or cls.smoke_mode == "pd"
        )
        cls.dp_size = int(
            _opt(cls._smoke_flags, "dp_size", "4" if cls.pd_separation else "1")
        )
        cls.prefill_dp_size = 1 if cls.pd_separation else cls.dp_size
        cls.cuda_graph_enabled = _opt(cls._smoke_flags, "enable_cuda_graph", "1") == "1"
        cls.gamma = int(_opt(cls._smoke_flags, "gen_num_per_cycle", "7"))
        cls.reuse_field = "reuse_len"

        cls.session = requests.Session()
        cls.session.trust_env = False
        cls.addClassCleanup(cls.session.close)
        cls.server: Optional[MagaServerManager] = None
        cls.decode_server: Optional[MagaServerManager] = None

        t0 = time.monotonic()
        cls._start_servers(raw_smoke)
        cls.load_seconds = time.monotonic() - t0
        for srv in cls._servers():
            for _ in range(max(1, cls.dp_size)):
                lvl = cls.session.post(
                    f"http://127.0.0.1:{srv.port}/set_log_level",
                    json={"log_level": "DEBUG"},
                    timeout=30,
                )
                lvl.raise_for_status()
        cls.log_offsets = {
            srv: Path(srv.log_file_path).stat().st_size for srv in cls._servers()
        }
        cls.dspark_stats: List[Dict[str, Any]] = []

        for srv in cls._servers():
            slog = Path(srv.log_file_path).read_text(errors="replace")
            if "Ernie55Model initialized:" not in slog:
                raise AssertionError(
                    f"Missing Ernie55Model initialization in {srv.log_file_path}"
                )
            if "Ernie55DSparkModel configured:" not in slog:
                raise AssertionError(
                    f"Missing Ernie55DSparkModel init in {srv.log_file_path}"
                )

    @classmethod
    def _servers(cls) -> List[MagaServerManager]:
        srvs: List[MagaServerManager] = []
        if cls.decode_server is not None and cls.decode_server is not cls.server:
            srvs.append(cls.decode_server)
        if cls.server is not None:
            srvs.append(cls.server)
        return srvs

    @classmethod
    def _start_servers(cls, raw_smoke: str) -> None:
        if cls.pd_separation:
            cls._start_pd_servers(raw_smoke)
            return
        flags = cls._smoke_flags
        ws = int(_opt(flags, "world_size", "4"))
        gpus = _visible_gpus(ws)[:ws]
        tokens = _drop_flag(raw_smoke, "--pd_sep")
        if "--sp_checkpoint_path" not in tokens:
            tokens.extend(["--sp_checkpoint_path", cls.ckpt])
        if "--sp_model_type" not in tokens:
            tokens.extend(["--sp_model_type", "ernie5_5_dspark"])
        if "--gen_num_per_cycle" not in tokens:
            tokens.extend(["--gen_num_per_cycle", str(cls.gamma)])
        smoke_args_str = " ".join(shlex.quote(t) for t in tokens)
        env_args = {
            "LOAD_PYTHON_MODEL": "1",
            "LOG_LEVEL": os.environ.get("LOG_LEVEL", "DEBUG"),
            "FT_SERVER_TEST": "1",
            "ROLE_TYPE": "PDFUSION",
            "CUDA_VISIBLE_DEVICES": ",".join(gpus),
            "WORLD_SIZE": str(ws),
            "RTP_LLM_STREAM_ASYNC": "1",
            "RTP_LLM_DROP_BROAD_SYNC": "1",
            "RTP_LLM_DEVICE_INPUT": "1",
        }
        cls.server = MagaServerManager(
            env_args=env_args,
            role_name="ernie55_preview_dp",
            smoke_args_str=smoke_args_str,
        )
        cls.decode_server = cls.server
        cls.addClassCleanup(cls.server.stop_server)
        if not cls.server.start_server(
            model_path=cls.ckpt, model_type="ernie5_5_moe", timeout=3600
        ):
            raise AssertionError(
                f"DP server failed to start; log={cls.server.log_file_path}"
            )

    @classmethod
    def _start_pd_servers(cls, raw_smoke: str) -> None:
        flags = cls._smoke_flags
        ws = int(_opt(flags, "world_size", "8"))
        gpus = _visible_gpus(ws)
        half = int(_opt(flags, "pd_half_world_size", str(ws // 2)))
        if half < 1 or 2 * half > len(gpus):
            raise AssertionError(f"Invalid PD GPU split: half={half}, visible={gpus}")
        cls.dp_size = half

        block = _opt(flags, "seq_size_per_block", "256")
        max_seq = _opt(flags, "max_seq_len", "8192")
        max_ctx_bs = _opt(flags, "max_context_batch_size", "4")
        conc = _opt(flags, "concurrency_limit", "8")
        res_mb = _opt(flags, "reserver_runtime_mem_mb", "32768")
        kv_mb = _opt(flags, "kv_cache_mem_mb", "32768")
        capture_cfg = _opt(flags, "decode_capture_config", "1,2,4")
        load_method = _opt(flags, "load_method", "fastsafetensors")
        fp8_kv = _opt(flags, "fp8_kv_cache", "1")
        sp_flags = (
            f"--sp_type dspark --sp_model_type ernie5_5_dspark "
            f"--sp_checkpoint_path {shlex.quote(cls.ckpt)} --sp_act_type BF16 "
            f"--gen_num_per_cycle {cls.gamma} "
        )
        cp_pre = (
            "--cp_rotate_method ALL_GATHER --prefill_cp_kv_cache_sharded 0 "
            if half > 1
            else ""
        )
        cp_dec = (
            f"--cp_rotate_method PREFILL_CP --prefill_cp_size {half} "
            "--prefill_cp_kv_cache_sharded 0 "
            if half > 1
            else ""
        )
        common = (
            f"--act_type BF16 --fp8_kv_cache {fp8_kv} --load_method {load_method} "
            "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
            f"--fake_balance_expert 0 --max_seq_len {max_seq} --seq_size_per_block {block} "
            f"--reserver_runtime_mem_mb {res_mb} --kv_cache_mem_mb {kv_mb} "
            "--cache_store_rdma_mode 0 --use_local 1 --reuse_cache 1 --enable_device_cache 1 "
            "--enable_memory_cache 0 --enable_remote_cache 0 --frontend_server_count 1 "
            f"--concurrency_limit {conc} --max_context_batch_size {max_ctx_bs} {sp_flags}"
        )

        decode_port, prefill_port = _pick_separated_ports()
        route = ServiceRoute(
            service_id="ernie55_preview_pd",
            role_endpoints=[
                GroupEndPoint(
                    group="default",
                    prefill_endpoint=EndPoint(
                        type="Vipserver",
                        address=f"127.0.0.1:{prefill_port}",
                        protocol="http",
                        path="/",
                    ),
                    decode_endpoint=EndPoint(
                        type="Vipserver",
                        address=f"127.0.0.1:{decode_port}",
                        protocol="http",
                        path="/",
                    ),
                )
            ],
            use_local=True,
        )

        cls.decode_server = MagaServerManager(
            port=str(decode_port),
            env_args={
                "LOAD_PYTHON_MODEL": "1",
                "LOG_LEVEL": os.environ.get("LOG_LEVEL", "DEBUG"),
                "FT_SERVER_TEST": "1",
                "ROLE_TYPE": "DECODE",
                "CUDA_VISIBLE_DEVICES": ",".join(gpus[:half]),
                "WORLD_SIZE": str(half),
                "REMOTE_RPC_SERVER_IP": "localhost",
                "REMOTE_SERVER_PORT": str(prefill_port),
                "RTP_LLM_STREAM_ASYNC": "1",
                "RTP_LLM_DROP_BROAD_SYNC": "1",
                "RTP_LLM_DEVICE_INPUT": "1",
            },
            role_name="ernie55_preview_pd_decode",
            smoke_args_str=(
                f"{common}--role_type DECODE --tp_size 1 --dp_size {half} "
                f"--ep_size {half} --world_size {half} {cp_dec}"
                "--load_cache_timeout_ms 360000 "
                f"--enable_cuda_graph {1 if cls.cuda_graph_enabled else 0} "
                f"--decode_capture_config {shlex.quote(capture_cfg)} --warm_up 0"
            ),
        )
        cls.server = MagaServerManager(
            port=str(prefill_port),
            env_args={
                "LOAD_PYTHON_MODEL": "1",
                "LOG_LEVEL": os.environ.get("LOG_LEVEL", "DEBUG"),
                "FT_SERVER_TEST": "1",
                "ROLE_TYPE": "PREFILL",
                "CUDA_VISIBLE_DEVICES": ",".join(gpus[half : 2 * half]),
                "WORLD_SIZE": str(half),
                "REMOTE_RPC_SERVER_IP": "localhost",
                "REMOTE_SERVER_PORT": str(decode_port),
                "MODEL_SERVICE_CONFIG": route.model_dump_json(),
                "RTP_LLM_STREAM_ASYNC": "1",
                "RTP_LLM_DROP_BROAD_SYNC": "1",
                "RTP_LLM_DEVICE_INPUT": "1",
            },
            role_name="ernie55_preview_pd_prefill",
            smoke_args_str=(
                f"{common}--role_type PREFILL --tp_size {half} --dp_size 1 "
                f"--ep_size {half} --world_size {half} {cp_pre}"
                "--enable_cuda_graph 0 --warm_up 0"
            ),
        )
        cls.addClassCleanup(cls.server.stop_server)
        cls.addClassCleanup(cls.decode_server.stop_server)
        if not cls.decode_server.start_server(
            model_path=cls.ckpt, model_type="ernie5_5_moe", timeout=3600
        ):
            raise AssertionError(
                f"PD Decode server failed; log={cls.decode_server.log_file_path}"
            )
        if not cls.server.start_server(
            model_path=cls.ckpt, model_type="ernie5_5_moe", timeout=3600
        ):
            raise AssertionError(
                f"PD Prefill server failed; log={cls.server.log_file_path}"
            )

    def _raw_request(
        self, label: str, prompt: str, reuse: bool, max_new: int = 28
    ) -> Dict[str, Any]:
        assert self.server is not None
        query = {
            "prompt": prompt,
            "generate_config": {
                "max_new_tokens": max_new,
                "top_k": 1,
                "top_p": 1.0,
                "random_seed": 42,
                "reuse_cache": reuse,
                "can_use_pd_separation": self.pd_separation,
                "return_input_ids": True,
                "return_output_ids": True,
                "aux_info": True,
            },
        }
        resp = self.session.post(
            f"http://127.0.0.1:{self.server.port}/", json=query, timeout=900
        )
        (self.out_dir / f"{label}.http.txt").write_text(resp.text, encoding="utf-8")
        resp.raise_for_status()
        actual = resp.json()
        self.assertNotIn("error_code", actual, f"{label}: {actual}")
        aux = actual["aux_info"]
        self.assertEqual(aux["pd_sep"], self.pd_separation, label)
        self._record_dspark(label, aux)
        return actual

    def _record_dspark(self, label: str, aux: Dict[str, Any]) -> None:
        rounds = int(_opt(aux, "speculative_draft_rounds", 0) or 0)
        accepted = list(_opt(aux, "speculative_accepted_tokens_per_pos") or [])
        out_len = int(_opt(aux, "output_len", 0) or 0)
        total_acc = sum(int(x) for x in accepted)
        avg_acc_len = float(out_len) / rounds if rounds > 0 else 0.0
        per_pos_rate = (
            [round(float(x) / rounds, 4) for x in accepted] if rounds > 0 else []
        )
        entry = {
            "label": label,
            "rounds": rounds,
            "output_len": out_len,
            "accepted_per_pos": accepted,
            "total_spec_accepted": total_acc,
            "avg_tokens_per_cycle": round(avg_acc_len, 4),
            "per_pos_accept_rate": per_pos_rate,
        }
        self.dspark_stats.append(entry)
        logging.info("[dspark-stat] %s: %s", label, entry)

    def _seed_prefix(self, label: str, prompt: str) -> None:
        for i in range(self.prefill_dp_size):
            r = self._raw_request(f"{label}_seed_{i}", prompt, reuse=True, max_new=8)
            self.assertEqual(int(r["aux_info"][self.reuse_field]), 0)

    def _assert_semantic_contract(
        self, name: str, contract: Dict[str, Any], canonical: Dict[str, Any]
    ) -> None:
        choice = canonical["choices"][0]
        msg = choice["message"]
        content = _opt(msg, "content") or ""
        reasoning = _opt(msg, "reasoning_content")
        expected_reason = _opt(contract, "finish_reason")
        if expected_reason is not None:
            self.assertEqual(
                _opt(choice, "finish_reason"),
                expected_reason,
                f"{name}: finish_reason mismatch in {canonical}",
            )
        if _opt(contract, "require_thinking") is True:
            self.assertTrue(
                reasoning and reasoning.strip(),
                f"{name}: expected non-empty reasoning_content in {canonical}",
            )
            self.assertNotIn("<ernie:think>", reasoning)
            self.assertNotIn("</ernie:think>", reasoning)
        elif _opt(contract, "require_thinking") is False:
            self.assertIsNone(
                reasoning,
                f"{name}: unexpected reasoning_content when thinking disabled",
            )
        self.assertNotIn("<ernie:think>", content)
        self.assertNotIn("</ernie:think>", content)
        self.assertNotIn("<|ernie:im_end|>", content)
        for substr in _opt(contract, "content_contains") or ():
            self.assertIn(substr, content, f"{name}: missing {substr!r} in {content!r}")
        min_chars = int(_opt(contract, "min_content_chars", 0))
        if min_chars > 0:
            self.assertGreaterEqual(
                len(content.strip()),
                min_chars,
                f"{name}: content too short: {content!r}",
            )
        expected_tool = _opt(contract, "tool_name")
        if expected_tool is not None:
            calls = _opt(msg, "tool_calls") or []
            self.assertGreaterEqual(
                len(calls), 1, f"{name}: missing tool_calls in {canonical}"
            )
            self.assertEqual(calls[0]["function"]["name"], expected_tool)
            parsed_args = json.loads(calls[0]["function"]["arguments"])
            arg_substr = _opt(contract, "tool_arg_contains")
            if arg_substr is not None:
                self.assertIn(arg_substr, json.dumps(parsed_args, ensure_ascii=False))

    def _assert_cuda_graph_replayed(self) -> None:
        assert self.decode_server is not None
        log_path = Path(self.decode_server.log_file_path)
        full_log = log_path.read_text(errors="replace")
        self.assertIn("CUDA graph capture is enabled", full_log)
        captured = re.findall(
            r"\[CudaGraph Memory\] captured batch size (\d+)", full_log
        )
        self.assertTrue(captured, "No CUDA Graph bucket completed capture")
        rank0_runners = len(
            re.findall(r"\[RANK 0\].*Initialize CudaGraphRunner", full_log)
        )
        self.assertGreaterEqual(
            rank0_runners,
            3,
            f"Expected >=3 CudaGraphRunners on rank 0 (target+propose+commit), got {rank0_runners}",
        )
        rank0_cap_b1 = len(re.findall(r"\[RANK 0\].*captured batch size 1\b", full_log))
        self.assertGreaterEqual(
            rank0_cap_b1,
            3,
            f"Expected >=3 captured graphs at batch_size=1 on rank 0, got {rank0_cap_b1}",
        )
        offset = _opt(self.log_offsets, self.decode_server, 0)
        with log_path.open("rb") as reader:
            reader.seek(offset)
            runtime_log = reader.read().decode(errors="replace")
        replayed = re.findall(
            r"\[PyWrappedModel\] using CUDA graph forward, "
            r"is_target_verify=(?:0|1), is_prefill=(?:0|1), graph_bs=(\d+)",
            runtime_log,
        )
        self.assertTrue(
            replayed,
            f"No runtime decode/verify CUDA Graph replay in {log_path} (captured={sorted(set(captured))})",
        )
        replayed_bs = sorted({int(bs) for bs in replayed})
        self.assertIn(
            1,
            replayed_bs,
            f"Expected graph_bs=1 replay, got replayed_bs={replayed_bs}",
        )
        self.assertTrue(
            any(bs >= 2 for bs in replayed_bs),
            f"Expected graph_bs>=2 replay, got replayed_bs={replayed_bs}",
        )
        if self.server is not None and self.server is not self.decode_server:
            prefill_log = Path(self.server.log_file_path).read_text(errors="replace")
            self.assertNotIn(
                "Capture Decode Start",
                prefill_log,
                "PD Prefill server unexpectedly captured decode CUDA graphs",
            )
        logging.info(
            "[cuda-graph] rank0_runners=%d captured=%s replayed_count=%d replayed_buckets=%s",
            rank0_runners,
            sorted(set(captured)),
            len(replayed),
            replayed_bs,
        )

    def test_preview_e2e_dspark_reuse_graph_and_openai_golden(self) -> None:
        # 1. Raw greedy determinism + DSpARK acceptance verification
        prompt = "The capital of France is"
        r0 = self._raw_request("greedy_0", prompt, reuse=False, max_new=28)
        r1 = self._raw_request("greedy_1", prompt, reuse=False, max_new=28)
        self.assertEqual(r0["output_ids"], r1["output_ids"])
        self.assertEqual(r0["response"], r1["response"])
        self.assertGreaterEqual(
            int(r0["aux_info"]["speculative_draft_rounds"]),
            2,
            f"DSpARK did not run multi-round speculation: {r0['aux_info']}",
        )
        acc = r0["aux_info"]["speculative_accepted_tokens_per_pos"]
        self.assertEqual(
            len(acc), self.gamma, f"Expected gamma={self.gamma} pos stats, got {acc}"
        )
        self.assertGreater(
            sum(acc), 0, f"Zero speculative draft acceptances: {r0['aux_info']}"
        )

        # 2. Prefix cache reuse Scenarios (1) & (3)
        chunks = [
            f"Entry {i:03d}: ERNIE 5.5 Flash Preview combines HCA compression, DSA sparse attention, MXFP4 experts, and DSpARK.\n"
            for i in range(64)
        ]
        long_prefix = "Technical summary archive:\n" + "".join(chunks)
        while len(self.tokenizer.encode(long_prefix)) < 600:
            long_prefix += chunks[0]

        follow_1 = long_prefix + "Count upward strictly by ten: 10, 20, 30, 40, 50, 60,"
        uncached_1 = self._raw_request(
            "reuse1_uncached", follow_1, reuse=False, max_new=16
        )
        self._seed_prefix("reuse1", long_prefix + "Seed completion.")
        cached_1 = self._raw_request("reuse1_cached", follow_1, reuse=True, max_new=16)
        reuse_1 = int(cached_1["aux_info"][self.reuse_field])
        self.assertGreaterEqual(
            reuse_1, 512, f"Expected >=512 prefix reuse, got {cached_1['aux_info']}"
        )
        self.assertEqual(reuse_1 % 256, 0)
        u1_ids = [int(t) for t in uncached_1["output_ids"][0]]
        c1_ids = [int(t) for t in cached_1["output_ids"][0]]
        logging.info(
            "[reuse1] uncached=%s cached=%s exact=%s", u1_ids, c1_ids, c1_ids == u1_ids
        )
        self.assertEqual(
            c1_ids[:6],
            u1_ids[:6],
            f"reuse1 prefix tokens mismatch: cached={c1_ids} vs uncached={u1_ids}",
        )

        # Scenario (3): concurrent mixed batch [cold_A, hit_B, cold_C]
        cold_a = "Arithmetic sequence: 10 + 10 = 20, 20 + 20 = 40, 30 + 30 ="
        hit_b = long_prefix + "Summarize the core model components in one sentence:"
        cold_c = "Powers of two: 2, 4, 8, 16, 32, 64,"
        base_a = self._raw_request("reuse3_base_a", cold_a, reuse=False, max_new=16)
        base_b = self._raw_request("reuse3_base_b", hit_b, reuse=False, max_new=16)
        base_c = self._raw_request("reuse3_base_c", cold_c, reuse=False, max_new=16)

        assert self.server is not None
        batch_req = {
            "prompt_batch": [cold_a, hit_b, cold_c],
            "generate_config": {
                "max_new_tokens": 16,
                "top_k": 1,
                "top_p": 1.0,
                "random_seed": 42,
                "reuse_cache": True,
                "can_use_pd_separation": self.pd_separation,
                "return_input_ids": True,
                "return_output_ids": True,
                "aux_info": True,
            },
        }
        batch_http = self.session.post(
            f"http://127.0.0.1:{self.server.port}/", json=batch_req, timeout=900
        )
        (self.out_dir / "mixed_batch.http.txt").write_text(
            batch_http.text, encoding="utf-8"
        )
        batch_http.raise_for_status()
        rows = batch_http.json()["response_batch"]
        self.assertEqual(len(rows), 3)
        reuses = [int(row["aux_info"][self.reuse_field]) for row in rows]
        self.assertEqual(reuses[0], 0, f"cold_A hit cache unexpectedly: {reuses}")
        self.assertGreaterEqual(reuses[1], 512, f"hit_B reuse too small: {reuses}")
        self.assertEqual(reuses[1] % 256, 0)
        self.assertEqual(reuses[2], 0, f"cold_C hit cache unexpectedly: {reuses}")
        reuse3_exact: List[bool] = []
        for idx, base in enumerate((base_a, base_b, base_c)):
            row_ids = [int(t) for t in rows[idx]["output_ids"][0]]
            base_ids = [int(t) for t in base["output_ids"][0]]
            reuse3_exact.append(row_ids == base_ids)
            logging.info(
                "[reuse3 idx=%d] batch=%s base=%s exact=%s",
                idx,
                row_ids,
                base_ids,
                row_ids == base_ids,
            )
            if idx == 1:
                self.assertEqual(
                    row_ids[:6],
                    base_ids[:6],
                    f"batch[{idx}] prefix mismatch: {row_ids} vs {base_ids}",
                )
            else:
                self.assertEqual(row_ids, base_ids, f"batch[{idx}] mismatch")

        # 3. OpenAI /v1/chat/completions semantic & golden checks
        save_mode = _save_response_enabled()
        fixture_stem = Path(self.fixture_rel).stem
        actual_dir = self.out_dir / "smoke_actual" / "data" / "model" / "ernie55"
        actual_dir.mkdir(parents=True, exist_ok=True)

        recorded_queries: List[Dict[str, Any]] = []
        for idx, case in enumerate(self.fixture["query_result"]):
            name = case["name"]
            payload = dict(case["query"])
            payload["model"] = "ernie55"
            payload["stream"] = False
            resp = self.session.post(
                f"http://127.0.0.1:{self.server.port}/v1/chat/completions",
                json=payload,
                timeout=900,
            )
            (self.out_dir / f"openai_{idx}_{name}.http.txt").write_text(
                resp.text, encoding="utf-8"
            )
            resp.raise_for_status()
            body = resp.json()
            canonical = _canonical_openai_result(body)
            (actual_dir / f"{fixture_stem}.query_{idx}.json").write_text(
                json.dumps(canonical, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            contract = _opt(case, "expect_contract") or {}
            self._assert_semantic_contract(name, contract, canonical)
            if not save_mode:
                expected = _opt(case, "result") or {}
                self.assertTrue(
                    expected,
                    f"{name}: golden result is empty and SAVE_RESPONSE is off",
                )
                strip_reasoning = _opt(contract, "require_thinking") is True
                actual_cmp = _golden_view(canonical, strip_reasoning)
                expected_cmp = _golden_view(expected, strip_reasoning)
                alternatives = _opt(case, "result_alternatives") or []
                alt_cmps = [_golden_view(alt, strip_reasoning) for alt in alternatives]
                if actual_cmp == expected_cmp:
                    pass
                elif actual_cmp in alt_cmps:
                    logging.info(
                        "[STABILITY_DIAG] %s: OpenAI output matched "
                        "alternative golden",
                        name,
                    )
                else:
                    self.assertEqual(
                        actual_cmp,
                        expected_cmp,
                        f"{name}: OpenAI output diverged from golden",
                    )
            recorded_queries.append(
                {
                    "idx": idx,
                    "name": name,
                    "canonical": canonical,
                    "usage": _opt(body, "usage"),
                }
            )
            logging.info(
                "[openai-query %d %s] %s",
                idx,
                name,
                json.dumps(canonical, ensure_ascii=False),
            )

        # 4. Concurrent multi-request decode batch to ensure >=2 active decode
        #    streams overlap on the Decode engine even when PD Prefill staggers
        #    request handoff by ~200ms per prompt.
        graph_prompts = [
            "Explain in thorough technical detail how modern CPU branch predictors, instruction pipelines, out-of-order execution, and cache hierarchies interact:",
            "Write a step-by-step mathematical guide covering eigenvalues, eigenvectors, singular value decomposition, and principal component analysis:",
            "Describe in detail how distributed consensus protocols handle leader election, log replication, network partitions, and dynamic membership changes:",
            "Walk through how relational database storage engines combine B-tree indexing, write-ahead logging, MVCC snapshots, and cost-based query optimization:",
        ]
        graph_req = {
            "prompt_batch": graph_prompts,
            "generate_config": {
                "max_new_tokens": 160,
                "top_k": 1,
                "top_p": 1.0,
                "random_seed": 42,
                "reuse_cache": False,
                "can_use_pd_separation": self.pd_separation,
                "return_input_ids": True,
                "return_output_ids": True,
                "aux_info": True,
            },
        }
        graph_http = self.session.post(
            f"http://127.0.0.1:{self.server.port}/", json=graph_req, timeout=900
        )
        (self.out_dir / "concurrent_graph_batch.http.txt").write_text(
            graph_http.text, encoding="utf-8"
        )
        graph_http.raise_for_status()
        graph_rows = graph_http.json()["response_batch"]
        self.assertEqual(len(graph_rows), len(graph_prompts))
        graph_batch_stats = []
        for idx, row in enumerate(graph_rows):
            self.assertTrue(
                _opt(row, "finished"),
                f"concurrent_graph_batch[{idx}] did not finish: {row}",
            )
            out_ids = [int(t) for t in row["output_ids"][0]]
            self.assertGreaterEqual(
                len(out_ids),
                64,
                f"concurrent_graph_batch[{idx}] stopped too early: len={len(out_ids)}",
            )
            aux = row["aux_info"]
            rounds = int(aux["speculative_draft_rounds"])
            acc = [int(x) for x in aux["speculative_accepted_tokens_per_pos"]]
            self.assertGreaterEqual(
                rounds, 2, f"concurrent_graph_batch[{idx}] rounds={rounds}"
            )
            self.assertGreater(
                sum(acc), 0, f"concurrent_graph_batch[{idx}] zero accept: {acc}"
            )
            graph_batch_stats.append(
                {
                    "idx": idx,
                    "output_len": len(out_ids),
                    "rounds": rounds,
                    "accepted": sum(acc),
                }
            )

        if self.cuda_graph_enabled:
            self._assert_cuda_graph_replayed()

        summary = {
            "ckpt": self.ckpt,
            "pd_separation": self.pd_separation,
            "load_seconds": round(self.load_seconds, 2),
            "gamma": self.gamma,
            "dspark_stats": self.dspark_stats,
            "reuse_1": reuse_1,
            "reuse_1_ids": {
                "uncached": u1_ids,
                "cached": c1_ids,
                "exact": c1_ids == u1_ids,
            },
            "reuse_3": reuses,
            "reuse_3_exact": reuse3_exact,
            "openai_queries": recorded_queries,
            "concurrent_graph_batch": graph_batch_stats,
        }
        (self.out_dir / f"{fixture_stem}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[preview-smoke] {fixture_stem} summary: {json.dumps(summary, ensure_ascii=False)}",
            flush=True,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dp", choices=("dp", "pd"))
    parser.add_argument(
        "--fixture",
        default="data/model/ernie55/preview_dp4_ep4_dspark_sm103.json",
    )
    args, remaining = parser.parse_known_args()
    Ernie55PreviewSmokeTest.smoke_mode = args.mode
    Ernie55PreviewSmokeTest.fixture_rel = args.fixture
    sys.argv = [sys.argv[0]] + remaining
    unittest.main()
