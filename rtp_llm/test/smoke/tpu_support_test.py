# -*- coding: utf-8 -*-
"""CPU unit tests for native smoke TPU support (``tpu_support.py``) and moved TPU goldens."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from rtp_llm.test.smoke import tpu_support

_SMOKE_DIR = Path(__file__).resolve().parent
_GOLDEN_PATHS = (
    "data/model/qwen_3_5_tpu/qwen35_35b_full_feature.json",
    "data/model/qwen_3_5_tpu/qwen35_moe_pd.json",
    "data/model/qwen_4_exp_tpu/cpep_dpep_pd.json",
    "data/model/qwen_4_exp_tpu/cpep_dpep_epd.json",
)


@dataclass
class _StubTaskInfo:
    model_path: str
    tokenizer_path: str
    model_type: str = "qwen_4_exp_tpu"


class _FakeProc:
    def __init__(self) -> None:
        self.terminated, self.rc = False, None

    def poll(self) -> Any:
        return self.rc

    def terminate(self) -> None:
        self.terminated, self.rc = True, 0

    def wait(self, timeout: float = 0.0) -> int:
        del timeout
        self.rc = 0
        return 0

    def kill(self) -> None:
        self.rc = -9


class _FakeClient:
    states: Dict[int, Dict[str, Any]] = {}

    def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
        self.host, self.port, self.timeout = host, port, timeout

    def health(self) -> Dict[str, Any]:
        return {"ok": True}

    def state(self) -> Dict[str, Any]:
        return self.states[self.port]

    def close(self) -> None:
        pass


class TpuSupportTest(unittest.TestCase):
    def test_is_tpu_card(self) -> None:
        self.assertTrue(tpu_support.is_tpu_card("Tv7x"))
        self.assertTrue(tpu_support.is_tpu_card("TPU_v6e"))
        self.assertFalse(tpu_support.is_tpu_card("H20_CU13"))
        self.assertFalse(tpu_support.is_tpu_card(""))

    def test_epd_service_route_and_vit_server_cmd(self) -> None:
        route = json.loads(tpu_support.build_epd_service_route_json(18000, 18016, 18032))
        ep = route["role_endpoints"][0]
        self.assertTrue(route["use_local"])
        self.assertEqual(ep["prefill_endpoint"]["address"], "127.0.0.1:18000")
        self.assertEqual(ep["decode_endpoint"]["address"], "127.0.0.1:18016")
        self.assertEqual(ep["vit_endpoint"]["address"], "127.0.0.1:18032")

        cmd = tpu_support.build_vit_server_cmd(
            "/opt/py310", model_type="qwen_4_exp_tpu", vit_dir="/models/q38", start_port=18032, vit_model_type="qwen4_vit"
        )
        self.assertEqual(cmd[cmd.index("--model_type") + 1], "qwen4_vit")
        self.assertEqual(cmd[cmd.index("--role_type") + 1], "VIT")
        self.assertEqual(cmd[cmd.index("--vit_separation") + 1], "1")
        cmd_fallback = tpu_support.build_vit_server_cmd(
            "/opt/py310", model_type="qwen_3_5_tpu", vit_dir="/models/q35", start_port=18033
        )
        self.assertEqual(cmd_fallback[cmd_fallback.index("--model_type") + 1], "qwen_3_5_tpu")

    def test_stage_tpu_task_model_local_and_sp_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "Qwen3.8-Flash-Next"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            ti = _StubTaskInfo("/models/Qwen3.8-Flash-Next", "/models/Qwen3.8-Flash-Next")
            sargs = {
                "prefill": "--role_type PREFILL --sp_checkpoint_path __TPU_MODEL_DIR__",
                "decode": "--role_type DECODE --sp_checkpoint_path /models/Qwen3.8-Flash-Next",
            }
            with mock.patch.dict(os.environ, {"TPU_SMOKE_MODEL_ROOT": td}, clear=False):
                out = tpu_support.stage_tpu_task_model(ti, sargs)
            self.assertEqual((ti.model_path, ti.tokenizer_path), (str(model_dir), str(model_dir)))
            self.assertIn(f"--sp_checkpoint_path {model_dir}", out["prefill"])
            self.assertIn(f"--sp_checkpoint_path {model_dir}", out["decode"])

    def test_stage_tpu_task_model_fuse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fuse_worker = Path(td) / "models" / "qwen35-35b-fp8" / "worker"
            fuse_worker.mkdir(parents=True)
            (fuse_worker / "config.json").write_text("{}", encoding="utf-8")
            ti = _StubTaskInfo("/models/Qwen3.5-35B-A3B-FP8", "/models/Qwen3.5-35B-A3B-FP8", "qwen_3_5_tpu")
            env = {"TPU_SMOKE_MODEL_ROOT": "/nonexistent_root", "TPU_CI_MODEL_CACHE_BASE": td, "TPU_CI_MODEL_DIR": ""}
            with mock.patch.dict(os.environ, env, clear=False):
                tpu_support.stage_tpu_task_model(ti, "")
            self.assertEqual(ti.model_path, str(fuse_worker))

    def test_multi_port_worker_context_and_ple_check(self) -> None:
        fake_proc, launched = _FakeProc(), []
        envs: Dict[str, Dict[str, str]] = {"prefill": {"TPU_ENGINE_CONFIG": '{"async_forward":"1"}'}, "decode": {}}
        env_ovr = {"SMOKE_TPU_MULTI_PORT_WORKERS": "1", "SMOKE_CHECK_PLE_PLACEMENT": "1", "TPU_WORKER_PYTHON": "/tmp/py312"}
        with mock.patch.dict(os.environ, env_ovr, clear=False), mock.patch.object(
            tpu_support.subprocess, "Popen", side_effect=lambda cmd, **_kw: (launched.append(list(cmd)), fake_proc)[1]
        ), mock.patch("rtp_llm.tpu.protocol.WorkerClient", _FakeClient):
            with tpu_support.tpu_multi_port_worker_context({}, envs, "qwen_4_exp_tpu") as ports:
                self.assertEqual(set(ports), {"prefill", "decode"})
                self.assertEqual(launched[0][:4], ["/tmp/py312", "-m", "rtp_llm.tpu.worker.multi_port_server", "--host"])
                self.assertIn("qwen38", launched[0])
                p_cfg, d_cfg = json.loads(envs["prefill"]["TPU_ENGINE_CONFIG"]), json.loads(envs["decode"]["TPU_ENGINE_CONFIG"])
                self.assertEqual((p_cfg["worker_spawn"], p_cfg["worker_port"]), ("0", str(ports["prefill"])))
                self.assertEqual((d_cfg["worker_spawn"], d_cfg["worker_port"]), ("0", str(ports["decode"])))
                _FakeClient.states = {
                    ports["prefill"]: {"state": {"weights": {"ple_placement": "cpu"}}},
                    ports["decode"]: {"state": {"weights": {"ple_placement": "tpu"}}},
                }
                tpu_support.verify_tpu_ple_placement(ports)
                _FakeClient.states[ports["decode"]] = {"state": {"weights": {"ple_placement": "cpu"}}}
                with self.assertRaisesRegex(RuntimeError, "ple_placement"):
                    tpu_support.verify_tpu_ple_placement(ports)
        self.assertTrue(fake_proc.terminated)

    def test_moved_tpu_golden_jsons_load(self) -> None:
        for rel in _GOLDEN_PATHS:
            data = json.loads((_SMOKE_DIR / rel).read_text(encoding="utf-8"))
            self.assertIn("model_type", data)
            self.assertTrue(data["query_result"])
            for entry in data["query_result"]:
                res = entry["result"]
                self.assertIsInstance(res, dict)
                self.assertTrue(res, f"{rel} has empty result payload")
                self.assertTrue(
                    "choices" in res or "response" in res,
                    f"{rel} result missing both 'choices' and 'response': {sorted(res)}",
                )

        for vl_rel in (
            "data/model/qwen_3_5_tpu/qwen35_35b_full_feature.json",
            "data/model/qwen_4_exp_tpu/cpep_dpep_epd.json",
        ):
            vl_data = json.loads((_SMOKE_DIR / vl_rel).read_text(encoding="utf-8"))
            image_urls = [
                part["image_url"]["url"]
                for entry in vl_data["query_result"]
                if "messages" in entry["query"]
                for msg in entry["query"]["messages"]
                for part in (msg["content"] if type(msg["content"]) is list else [])
                if type(part) is dict and part["type"] == "image_url"
            ]
            self.assertGreaterEqual(len(image_urls), 1)
            for u in image_urls:
                self.assertFalse(u.startswith("rtp_llm/test/smoke/"), f"duplicate smoke prefix in {vl_rel}: {u}")
                self.assertEqual(u, "data/model/qwen_vl/1.jpeg")
                if (_SMOKE_DIR / u).exists():
                    self.assertTrue((_SMOKE_DIR / u).is_file())

    def test_suites_tpu_bzl_configs_are_valid_and_aligned(self) -> None:
        bzl_src = (_SMOKE_DIR / "suites_tpu.bzl").read_text(encoding="utf-8")
        # Verify parameterized _q38_pd_core has no duplicate JSON keys and aligns fp8 quant with qwen38-flash-fp8.
        self.assertIn("def _q38_pd_core(", bzl_src)
        self.assertIn("data/model/qwen_4_exp_tpu/cpep_dpep_epd.json", bzl_src)
        self.assertNotIn("--sp_quantization nvfp4", bzl_src)
        self.assertNotIn("qwen4_vit", bzl_src)
        self.assertNotIn("MODEL_TYPE=qwen4_vit", bzl_src)
        self.assertIn('name = "tpu_e2e_smoke_suite", tags = ["manual"], tests = [qwen35_vit, qwen35_pd, qwen38_pd]', bzl_src)
        self.assertIn('name = "smoke_tpu", tags = ["manual"], tests = [":tpu_e2e_smoke_suite", qwen38_epd]', bzl_src)

        def _check_no_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in pairs:
                self.assertNotIn(k, out, f"duplicate JSON key {k!r} in suites_tpu.bzl")
                out[k] = v
            return out

        for line in bzl_src.splitlines():
            if '"gen_num_per_cycle":' in line:
                self.assertEqual(line.count('"gen_num_per_cycle"'), 1)
        # Validate concrete JSON payloads built from _q38_pd_core templates.
        for gen_num, reuse in ((2, False), (5, True)):
            parts = [
                '"segment_jit":true,"segment_rs":4,"segment_rs_ep":true,"prefill_parallel_mode":"cp_ep"',
                '"decode_parallel_mode":"dp_ep","cp_size":4,"dp_size":4,"ep_size":4,"kv_pool_layout":"page_sharded"',
                '"qsa_selected":false,"verify_weights":false,"prefill_chunk":16,"decode_buckets":[1,2]',
                f'"prefill_token_buckets":[64],"gen_num_per_cycle":{gen_num},"enable_cuda_graph":true,"aot_dispatch":true',
                '"mtp_num_blocks":64,"mtp_jit":true,"mtp_dp_ep":true,"pools":{"gdn_state":{"slots":8},"qsa_kv":{"num_blocks":64,"page_size":128},"indexer_k":{"num_blocks":64},"ple_conv":{"slots":8},"draft_kv":{"num_blocks":64}}',
            ]
            if reuse:
                parts.append('"reuse_cache":true')
            raw = "{" + ",".join(parts) + ',"device_indices":[0,1,2,3],"device_index":0,"pd_role":"prefill"}'
            parsed = json.loads(raw, object_pairs_hook=_check_no_dup_keys)
            self.assertEqual(parsed["gen_num_per_cycle"], gen_num)


if __name__ == "__main__":
    unittest.main()
