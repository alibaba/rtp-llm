# -*- coding: utf-8 -*-
"""CPU unit tests for native smoke TPU support (``tpu_support.py``) and moved TPU goldens."""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import tempfile
import threading
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from rtp_llm.test.smoke import tpu_support
from rtp_llm.tpu import _oss_io
from rtp_llm.tpu.worker.weights import remote_cache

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
        m_bks = re.search(r'"prefill_token_buckets":\[([0-9,\s]+)\]', bzl_src[bzl_src.index("def _q38_pd_core(") :])
        self.assertIsNotNone(m_bks, "missing prefill_token_buckets in _q38_pd_core")
        q38_buckets = [int(x.strip()) for x in m_bks.group(1).split(",") if x.strip()]
        self.assertGreaterEqual(max(q38_buckets), 128)
        self.assertIn("--seq_size_per_block 128", bzl_src)
        # Validate concrete JSON payloads built from _q38_pd_core templates.
        for gen_num, reuse in ((2, False), (5, True)):
            parts = [
                '"segment_jit":true,"segment_rs":4,"segment_rs_ep":true,"prefill_parallel_mode":"cp_ep"',
                '"decode_parallel_mode":"dp_ep","cp_size":4,"dp_size":4,"ep_size":4,"kv_pool_layout":"page_sharded"',
                '"qsa_selected":false,"verify_weights":false,"prefill_chunk":16,"decode_buckets":[1,2]',
                f'"prefill_token_buckets":{json.dumps(q38_buckets)},"gen_num_per_cycle":{gen_num},"enable_cuda_graph":true,"aot_dispatch":true',
                '"mtp_num_blocks":64,"mtp_jit":true,"mtp_dp_ep":true,"pools":{"gdn_state":{"slots":8},"qsa_kv":{"num_blocks":64,"page_size":128},"indexer_k":{"num_blocks":64},"ple_conv":{"slots":8},"draft_kv":{"num_blocks":64}}',
            ]
            if reuse:
                parts.append('"reuse_cache":true')
            raw = "{" + ",".join(parts) + ',"device_indices":[0,1,2,3],"device_index":0,"pd_role":"prefill"}'
            parsed = json.loads(raw, object_pairs_hook=_check_no_dup_keys)
            self.assertEqual(parsed["gen_num_per_cycle"], gen_num)
            self.assertGreaterEqual(max(parsed["prefill_token_buckets"]), 128)

    @staticmethod
    def _start_blob_server(blobs: Dict[str, bytes]) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
        class _Handler(BaseHTTPRequestHandler):
            def do_HEAD(self) -> None:
                path = self.path.split("?", 1)[0]
                if path not in blobs:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(blobs[path])))
                self.end_headers()

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path not in blobs:
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = blobs[path]
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    lo_s, hi_s = rng[6:].split("-", 1)
                    lo = int(lo_s)
                    hi = int(hi_s) if hi_s else (len(payload) - 1)
                    chunk = payload[lo : hi + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}", thr

    @staticmethod
    def _make_tar_bytes(files: Dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in files.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    def test_stage_from_oss_indexed_host_vision_shards_flock_and_repair(self) -> None:
        s01, s09, s14 = b"L0" * 64, b"EMBED_AND_HEAD" * 10, b"VISION_SHARD" * 12
        idx_bytes = json.dumps({
            "weight_map": {
                "model.language_model.layers.0.mlp.weight": "model.safetensors-00001-of-00014.safetensors",
                "model.language_model.embed_tokens.weight": "model.safetensors-00009-of-00014.safetensors",
                "lm_head.weight": "model.safetensors-00009-of-00014.safetensors",
                "model.visual.blocks.0.attn.proj.bias": "model.safetensors-00014-of-00014.safetensors",
            }
        }).encode("utf-8")
        layout_bytes = json.dumps({
            "model_id": "qwen35-35b-fp8",
            "files": [
                {"filename": "model.safetensors-00001-of-00014.safetensors", "size_bytes": len(s01), "data_base": 0, "tensors": {}},
                {"filename": "model.safetensors-00009-of-00014.safetensors", "size_bytes": len(s09), "data_base": 0, "tensors": {}},
                {"filename": "model.safetensors-00014-of-00014.safetensors", "size_bytes": len(s14), "data_base": 0, "tensors": {}},
            ],
        }).encode("utf-8")
        eng_tar = self._make_tar_bytes({"config.json": b"{}", "tpu_engine_minimal.json": b"{}", "model.safetensors": b"ENG"})
        blobs = {
            "/models/qwen35-35b-fp8/worker_layout.json": layout_bytes,
            "/models/qwen35-35b-fp8/engine_minimal.tar": eng_tar,
            "/models/qwen35-35b-fp8/worker/config.json": b'{"model_type":"qwen3_5_moe"}',
            "/models/qwen35-35b-fp8/worker/model.safetensors.index.json": idx_bytes,
            "/models/qwen35-35b-fp8/worker/model.safetensors-00001-of-00014.safetensors": s01,
            "/models/qwen35-35b-fp8/worker/model.safetensors-00009-of-00014.safetensors": s09,
            "/models/qwen35-35b-fp8/worker/model.safetensors-00014-of-00014.safetensors": s14,
        }
        srv, base_url, _ = self._start_blob_server(blobs)
        flock_calls: list[str] = []
        orig_flock = _oss_io.with_model_flock

        def _spy_flock(lock_key: str, lock_dir: Path, fn: Any, **kw: Any) -> Any:
            flock_calls.append(lock_key)
            return orig_flock(lock_key, lock_dir, fn, **kw)

        try:
            with tempfile.TemporaryDirectory() as td:
                cache_base = Path(td) / "cache"
                fuse_partial = cache_base / "models" / "qwen35-35b-fp8" / "worker"
                fuse_partial.mkdir(parents=True)
                (fuse_partial / "config.json").write_bytes(b"{}")
                (fuse_partial / "model.safetensors.index.json").write_bytes(idx_bytes)
                env = {
                    "TPU_CI_MODEL_CACHE_BASE": str(cache_base),
                    "TPU_SMOKE_MODEL_ROOT": "/nonexistent_root",
                    "TPU_CI_MODEL_DIR": "",
                    "TPU_MODEL_MANIFEST_URL": "",
                    "TPU_CI_MANIFEST_QWEN35_35B_FP8": "",
                    "TPU_OSS_BUCKET": "test-bkt",
                    "TPU_OSS_ENDPOINT": "oss-test.example.com",
                    "TPU_OSS_ACCESS_KEY_ID": "ak",
                    "TPU_OSS_ACCESS_KEY_SECRET": "sk",
                }
                ti = _StubTaskInfo("/models/Qwen3.5-35B-A3B-FP8", "/models/Qwen3.5-35B-A3B-FP8", "qwen_3_5_tpu")
                with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                    _oss_io, "list_oss_objects", return_value=[k.lstrip("/") for k in blobs]
                ), mock.patch.object(
                    _oss_io, "sign_oss_v1_url", side_effect=lambda _a, _s, _b, _e, key, **_kw: f"{base_url}/{key.lstrip('/')}"
                ), mock.patch.object(
                    _oss_io, "with_model_flock", side_effect=_spy_flock
                ):
                    tpu_support.stage_tpu_task_model(ti, "")
                    wdir = Path(ti.model_path)
                    self.assertEqual(wdir, cache_base / "qwen35-35b-fp8_worker")
                    self.assertIn("stage_qwen35-35b-fp8", flock_calls)
                    mpath = cache_base / "qwen35-35b-fp8_manifest.json"
                    self.assertEqual(os.environ["TPU_MODEL_MANIFEST_URL"], str(mpath))
                    mf = json.loads(mpath.read_text(encoding="utf-8"))
                    self.assertIn("worker_layout_url", mf)
                    self.assertIn("engine_minimal_url", mf)
                    self.assertEqual(mf["worker_layout_path"], str(cache_base / "qwen35-35b-fp8_worker_layout.json"))
                    self.assertTrue((wdir / "worker_layout.json").is_file())
                    self.assertEqual((wdir / "model.safetensors-00009-of-00014.safetensors").read_bytes(), s09)
                    self.assertEqual((wdir / "model.safetensors-00014-of-00014.safetensors").read_bytes(), s14)
                    self.assertFalse((wdir / "model.safetensors-00001-of-00014.safetensors").exists())

                    # Truncated/missing host or vision shard must be repaired on re-stage.
                    (wdir / "model.safetensors-00014-of-00014.safetensors").write_bytes(b"BAD")
                    (wdir / "model.safetensors-00009-of-00014.safetensors").unlink()
                    os.environ["TPU_MODEL_MANIFEST_URL"] = ""
                    tpu_support._stage_from_oss("qwen35-35b-fp8")
                    self.assertEqual((wdir / "model.safetensors-00009-of-00014.safetensors").read_bytes(), s09)
                    self.assertEqual((wdir / "model.safetensors-00014-of-00014.safetensors").read_bytes(), s14)

                    # Size mismatch against worker_layout.json must fail verification.
                    (wdir / "model.safetensors-00014-of-00014.safetensors").unlink()
                    blobs["/models/qwen35-35b-fp8/worker/model.safetensors-00014-of-00014.safetensors"] = b"SHORT"
                    os.environ["TPU_MODEL_MANIFEST_URL"] = ""
                    with self.assertRaisesRegex(RuntimeError, "incomplete/size mismatch"):
                        tpu_support._stage_from_oss("qwen35-35b-fp8")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_stage_from_oss_engine_minimal_tar_when_non_indexed(self) -> None:
        layout_bytes = json.dumps({
            "model_id": "qwen38-flash-fp8",
            "files": [{"filename": "model-00001-of-00002.safetensors", "size_bytes": 64, "data_base": 0, "tensors": {}}],
        }).encode("utf-8")
        eng_tar = self._make_tar_bytes({
            "config.json": b'{"model_type":"qwen4_exp"}',
            "tpu_engine_minimal.json": b'{"num_hidden_layers":48}',
            "model.safetensors": b"EMBED_LM_HEAD_BLOB",
        })
        blobs = {
            "/models/qwen38-flash-fp8/worker_layout.json": layout_bytes,
            "/models/qwen38-flash-fp8/engine_minimal.tar": eng_tar,
            "/models/qwen38-flash-fp8/worker/config.json": b'{"model_type":"qwen4_exp"}',
            "/models/qwen38-flash-fp8/worker/tokenizer.json": b'{"tok":1}',
            "/models/qwen38-flash-fp8/worker/model-00001-of-00002.safetensors": b"X" * 64,
        }
        srv, base_url, _ = self._start_blob_server(blobs)
        try:
            with tempfile.TemporaryDirectory() as td:
                cache_base = Path(td) / "cache"
                env = {
                    "TPU_CI_MODEL_CACHE_BASE": str(cache_base),
                    "TPU_MODEL_MANIFEST_URL": "",
                    "TPU_CI_MANIFEST_QWEN38_FLASH_FP8": "",
                    "TPU_OSS_BUCKET": "test-bkt",
                    "TPU_OSS_ENDPOINT": "oss-test.example.com",
                    "TPU_OSS_ACCESS_KEY_ID": "ak",
                    "TPU_OSS_ACCESS_KEY_SECRET": "sk",
                }
                with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                    _oss_io, "list_oss_objects", return_value=[k.lstrip("/") for k in blobs]
                ), mock.patch.object(
                    _oss_io, "sign_oss_v1_url", side_effect=lambda _a, _s, _b, _e, key, **_kw: f"{base_url}/{key.lstrip('/')}"
                ):
                    edir = tpu_support._stage_from_oss("qwen38-flash-fp8")
                    self.assertEqual(edir, cache_base / "qwen38-flash-fp8_engine")
                    self.assertTrue((edir / "tpu_engine_minimal.json").is_file())
                    self.assertEqual((edir / "model.safetensors").read_bytes(), b"EMBED_LM_HEAD_BLOB")
                    self.assertEqual((edir / "tokenizer.json").read_bytes(), b'{"tok":1}')
                    self.assertTrue((edir / ".url_marker").is_file())
                    mf = json.loads((cache_base / "qwen38-flash-fp8_manifest.json").read_text(encoding="utf-8"))
                    self.assertIn("worker_layout_url", mf)
                    self.assertIn("engine_minimal_url", mf)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_remote_cache_find_manifest_source_partial_vs_complete_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf_path = root / "qwen35-35b-fp8_manifest.json"
            mf_path.write_text("{}", encoding="utf-8")
            wdir = root / "qwen35-35b-fp8_worker"
            wdir.mkdir()
            (wdir / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "layers.0.w": "model.safetensors-00001-of-00014.safetensors",
                        "embed.w": "model.safetensors-00009-of-00014.safetensors",
                        "vis.w": "model.safetensors-00014-of-00014.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            (wdir / "model.safetensors-00009-of-00014.safetensors").write_bytes(b"s09")
            (wdir / "model.safetensors-00014-of-00014.safetensors").write_bytes(b"s14")

            with mock.patch.dict(os.environ, {"TPU_MODEL_MANIFEST_URL": str(mf_path)}, clear=False):
                # Partial local indexed shards must NOT suppress TPU_MODEL_MANIFEST_URL.
                self.assertEqual(remote_cache.find_manifest_source(str(wdir)), str(mf_path))
                # Empty 0-byte shard still counts as missing.
                (wdir / "model.safetensors-00001-of-00014.safetensors").write_bytes(b"")
                self.assertEqual(remote_cache.find_manifest_source(str(wdir)), str(mf_path))
                # Complete local indexed shards suppress TPU_MODEL_MANIFEST_URL.
                (wdir / "model.safetensors-00001-of-00014.safetensors").write_bytes(b"s01")
                self.assertIsNone(remote_cache.find_manifest_source(str(wdir)))

                # engine_minimal dir with model.safetensors + tpu_engine_minimal.json must NOT suppress manifest.
                edir = root / "qwen38_engine"
                edir.mkdir()
                (edir / "tpu_engine_minimal.json").write_text("{}", encoding="utf-8")
                (edir / "model.safetensors").write_bytes(b"eng")
                self.assertEqual(remote_cache.find_manifest_source(str(edir)), str(mf_path))

                # Complete non-indexed local dir (no index.json, no tpu_engine_minimal.json) returns None.
                non_idx = root / "non_idx"
                non_idx.mkdir()
                (non_idx / "model-00001-of-00001.safetensors").write_bytes(b"full")
                self.assertIsNone(remote_cache.find_manifest_source(str(non_idx)))


if __name__ == "__main__":
    unittest.main()
