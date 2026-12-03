"""Actual H3 SPI/repository against independently running Navi cache servers."""

import multiprocessing
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from whitemodel.checkpoint.conformance import run_backend_conformance_suite
from whitemodel.checkpoint.protocol import CheckpointConfig, CheckpointLineage, DenoiseCheckpointRepository
from whitemodel.checkpoint.spi import (
    CheckpointCorruptError, CheckpointNotFoundError, CheckpointStorageError,
    WriteMode, resolve_checkpoint_backend,
)
from navi_sched.cache import _navi_sched_cache_core as core
from navi_sched.cache.checkpoint import NaviSchedCacheCheckpointBackend
from navi_sched.cache.checkpoint import _environment_config


URI = "navicache://test-tenant/h3/isolated-spi"


def _server(pipe):
    from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
    with patch("navi_sched.cache.server.container_memory_bytes", return_value=128 * 1024 * 1024):
        server = NaviSchedCacheServer(NaviSchedCacheServerConfig(
            execution_reserve_bytes=32 * 1024 * 1024))
    pipe.send(server.port)
    try:
        pipe.recv()
    finally:
        server.close()


def _backend(config, uri=URI):
    return resolve_checkpoint_backend(uri, options={"single_writer": True, "client_config": config})


def _lineage(name):
    return CheckpointLineage(case_id=name, source_video_path="oss://fixture/input.mp4",
                             source_version={"etag": "v1"}, prompt="video", seed=42,
                             base_model_uri="fixture/base", checkpoint_uri="fixture/adapter",
                             num_sigma_points=5)


def _base(repo):
    repo.commit_base(conditioning={"latent": torch.arange(12).reshape(3, 4),
                                   "empty": torch.empty(0, 32), "schema": "fixture"},
                     delivery_plan={"frames": 5}, source_sha256="a" * 64,
                     target_shape=(8, 96))


def _checkpoint_writer(config, pipe):
    with_backend = _backend(config)
    repo = DenoiseCheckpointRepository(with_backend, _lineage("crash-resume"))
    _base(repo)
    repo.commit_step(0, None)
    repo.commit_step(1, torch.full((8, 96), 1.25, dtype=torch.float32))
    pipe.send("committed")
    pipe.recv()


def _partial_writer(config, pipe):
    backend = _backend(config)
    original = backend._client._runtime

    class PauseAfterData:
        def __getattr__(self, name):
            return getattr(original, name)

        def call(self, nodes, requests, timeout):
            result = original.call(nodes, requests, timeout)
            if any(r.action == core._Action.PUT for r in requests):
                pipe.send("partial-data-written")
                pipe.recv()
            return result

    backend._client._runtime = PauseAfterData()
    backend.put("partial/object", b"new" * 100000)


class CheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = multiprocessing.get_context("spawn")
        cls.servers = []
        nodes = []
        for _ in range(3):
            parent, child = cls.context.Pipe()
            process = cls.context.Process(target=_server, args=(child,))
            process.start()
            if not parent.poll(30):
                process.kill()
                process.join()
                raise RuntimeError("SPI test server readiness timeout")
            nodes.append(("127.0.0.1", parent.recv()))
            cls.servers.append((process, parent))
        cls.config = {"diagnostic_nodes": nodes, "block_bytes": 4096,
                      "replicas": 2, "max_fanout": 4, "timeout_ms": 3000}

    @classmethod
    def tearDownClass(cls):
        for process, pipe in cls.servers:
            if process.is_alive():
                pipe.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            pipe.close()

    def backend(self, uri=URI):
        backend = _backend(self.config, uri)
        self.addCleanup(backend.close)
        return backend

    def test_entry_point_and_official_conformance_reopen(self):
        report = run_backend_conformance_suite(lambda: _backend(self.config), reopen=True)
        self.assertEqual("PASS", report["status"])
        self.assertIn("recovery_after_client_reopen", report["checks_passed"])
        self.assertFalse(report["capabilities"]["atomic_if_absent"])
        self.assertFalse(report["capabilities"]["supports_list_prefix"])
        print({"official_h3_conformance": report}, flush=True)

    def test_one_query_root_owns_independent_file_streams(self):
        backend = self.backend()
        repo = DenoiseCheckpointRepository(backend, _lineage("single-append-key"))
        _base(repo)
        repo.commit_step(1, torch.full((8, 96), 1.0))
        root = backend._key(repo.prefix)
        before = {info.file_path: info for info in backend._client.list_files(root)}
        self.assertGreater(len(before), 1)
        repo.commit_step(2, torch.full((8, 96), 2.0))
        after = {info.file_path: info for info in backend._client.list_files(root)}
        self.assertGreater(len(after), len(before))
        self.assertEqual({root.hash()}, set(backend._client._written_keys))
        self.assertIsNone(backend.head(repo.prefix))
        restored = DenoiseCheckpointRepository(self.backend(), _lineage("single-append-key")).load_latest_state()
        self.assertEqual(2, restored.completed_steps)
        self.assertTrue(torch.equal(torch.full((8, 96), 2.0), restored.video_target_rows))
        backend.on_session_complete(repo.prefix)
        self.assertEqual([], backend._client.list_files(root))

    def head_without_payload_get(self, backend, name):
        original = backend._client._call
        metadata_hash = backend._key(name, metadata=True).hash()

        def guard(nodes, requests, deadline):
            for request in requests:
                if request.action == core._Action.GET:
                    self.assertEqual(metadata_hash, request.key_hash, "HEAD downloaded payload/legacy stream")
            return original(nodes, requests, deadline)

        with patch.object(backend._client, "get_file", side_effect=AssertionError("HEAD requested a payload file")), patch.object(backend._client, "_call", side_effect=guard):
            return backend.head(name)

    def test_cold_head_uses_only_internal_metadata_and_detects_legacy_overwrite(self):
        backend = self.backend()
        name = "head-query/lineage/blob"
        backend.put(name, b"payload-a", write_mode=WriteMode.OVERWRITE)
        reopened = self.backend()
        head = self.head_without_payload_get(reopened, name)
        self.assertEqual(9, head.size_bytes)
        self.assertIsNone(head.etag)
        self.assertIsNone(head.sha256)
        self.assertIsNone(reopened.head("head-query/lineage/missing"))
        # A writer from the previous release changes the payload without updating the index.
        _, frames = backend._frames(name, b"a longer legacy overwrite")
        backend._append(backend._payload_key(name, create=True), frames)
        self.assertIsNone(self.head_without_payload_get(reopened, name))
        self.assertEqual(b"a longer legacy overwrite", reopened.get(name))
        backend.on_session_complete("head-query/lineage")
        self.assertIsNone(backend._client._get(backend._key(name, metadata=True)))

    def test_cold_overwrite_append_does_not_download_previous_payload(self):
        name = "metadata-append/session/blob"
        writer = self.backend()
        writer.put(name, b"old" * 5000)
        data_key_hash = writer._payload_key(name).hash()
        cold = self.backend()
        original = cold._client._call
        fetched_keys = []

        def observe(nodes, requests, deadline):
            fetched_keys.extend(r.key_hash for r in requests if r.action == core._Action.GET)
            return original(nodes, requests, deadline)

        with patch.object(cold._client, "_call", side_effect=observe):
            cold.put(name, b"new" * 6000)
        self.assertNotIn(data_key_hash, fetched_keys)
        self.assertEqual(b"new" * 6000, cold.get(name))
        self.assertEqual(18000, cold.head(name).size_bytes)
        cold.on_session_complete("metadata-append/session")

    def test_metadata_append_failure_and_partial_index_fall_back_to_validated_payload(self):
        for phase in ("before_append", "partial_index", "lost_ack"):
            with self.subTest(phase=phase):
                backend = self.backend()
                name = "index-" + phase + "/session/object"
                backend.put(name, b"old", write_mode=WriteMode.OVERWRITE)
                original = backend._append

                def fail_index(key, frames, *, internal=False):
                    if not internal:
                        return original(key, frames)
                    if phase == "partial_index":
                        original(key, frames[:1], internal=True)
                    elif phase == "lost_ack":
                        original(key, frames, internal=True)
                    raise ConnectionError("metadata acknowledgement unavailable")

                with patch.object(backend, "_append", side_effect=fail_index):
                    with self.assertRaises(CheckpointStorageError):
                        backend.put(name, b"new payload", write_mode=WriteMode.OVERWRITE)
                cold = self.backend()
                head = self.head_without_payload_get(cold, name)
                if phase == "lost_ack":
                    self.assertEqual(11, head.size_bytes)  # The full new index was committed.
                else:
                    self.assertIsNone(head)
                self.assertEqual(b"new payload", cold.get(name))
                backend.put(name, b"new payload", write_mode=WriteMode.OVERWRITE)
                self.assertEqual(1, len(backend._client._written_keys))
                with patch.object(cold._client, "get_file", side_effect=AssertionError("payload GET from indexed head")):
                    self.assertEqual(11, cold.head(name).size_bytes)
                backend.on_session_complete(backend._session(name))
                for internal in (False, True):
                    self.assertIsNone(backend._client._get(backend._key(name, metadata=internal)))

    def test_partial_native_metadata_publication_retries_without_an_extra_logical_key(self):
        backend = self.backend()
        name = "partial-native-index/session/object"
        backend.put(name, b"old", write_mode=WriteMode.OVERWRITE)
        index_hash = backend._key(name, metadata=True).hash()
        original = backend._client._reserve_and_write
        failures = []

        def interrupt_index(targets, requests, all_nodes, deadline):
            if requests[0].key_hash == index_hash and len(failures) < 2:
                failures.append(True)
                replies = original(targets[:1], requests[:1], all_nodes, deadline)
                return replies + [None] * (len(requests) - 1)
            return original(targets, requests, all_nodes, deadline)

        with patch.object(backend._client, "_reserve_and_write", side_effect=interrupt_index):
            with self.assertRaises(CheckpointStorageError):
                backend.put(name, b"new payload", write_mode=WriteMode.OVERWRITE)
        self.assertIn(index_hash, backend._client._pending)
        cold = self.backend()
        self.assertIsNone(self.head_without_payload_get(cold, name))
        self.assertEqual(b"new payload", cold.get(name))
        backend.put(name, b"new payload", write_mode=WriteMode.OVERWRITE)
        self.assertNotIn(index_hash, backend._client._pending)
        self.assertEqual(1, len(backend._client._written_keys))
        with patch.object(cold._client, "get_file", side_effect=AssertionError("metadata-only head read payload")):
            self.assertEqual(11, cold.head(name).size_bytes)
        backend.on_session_complete(backend._session(name))

    def test_delete_failure_still_attempts_both_payload_and_metadata_streams(self):
        backend = self.backend()
        name = "delete-index/session/object"
        backend.put(name, b"payload", write_mode=WriteMode.OVERWRITE)
        original = backend._client._delete
        attempts = []

        def fail_metadata(key):
            attempts.append(key.hash())
            if key.hash() == backend._key(name, metadata=True).hash():
                raise ConnectionError("metadata node unavailable")
            return original(key)

        with patch.object(backend._client, "_delete", side_effect=fail_metadata):
            with self.assertRaises(CheckpointStorageError):
                backend.on_session_complete(backend._session(name))
        self.assertEqual({backend._key(name).hash(), backend._key(name, metadata=True).hash()}, set(attempts))
        self.assertIsNone(backend._client._get(backend._key(name)))
        backend.on_session_complete(backend._session(name))
        self.assertIsNone(backend._client._get(backend._key(name, metadata=True)))

    def test_partial_delete_and_index_eviction_preserve_other_object_metadata(self):
        backend = self.backend()
        first, second = "partial-index/session/one", "partial-index/session/two"
        backend.put(first, b"first", write_mode=WriteMode.OVERWRITE)
        backend.put(second, b"second", write_mode=WriteMode.OVERWRITE)
        backend.delete([first])
        cold = self.backend()
        with patch.object(cold._client, "get_file", side_effect=AssertionError("indexed head fetched payload")):
            self.assertIsNone(cold.head(first))
            self.assertEqual(6, cold.head(second).size_bytes)
        backend._client._delete(backend._key(first, metadata=True))
        self.assertIsNone(self.head_without_payload_get(cold, second))
        self.assertEqual(b"second", cold.get(second))
        backend.put(first, b"recreated", write_mode=WriteMode.OVERWRITE)
        with patch.object(cold._client, "get_file", side_effect=AssertionError("rebuilt head fetched payload")):
            self.assertEqual(9, cold.head(first).size_bytes)
        # Only first's index was rebuilt. HEAD must not fetch second's payload.
        self.assertIsNone(self.head_without_payload_get(cold, second))
        self.assertEqual(b"second", cold.get(second))
        backend.on_session_complete(backend._session(first))

    def test_snapshot_exception_and_close_release_all_session_buffers(self):
        backend = self.backend()
        backend.put("one/session/object", b"one", write_mode=WriteMode.OVERWRITE)
        backend.put("two/session/object", b"two", write_mode=WriteMode.OVERWRITE)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with backend.read_snapshot():
                self.assertEqual(b"one", backend.get("one/session/object"))
                self.assertEqual(b"two", backend.get("two/session/object"))
                self.assertIn(("one/session/object", False), backend._read_snapshot)
                self.assertIn(("two/session/object", False), backend._read_snapshot)
                raise RuntimeError("interrupted")
        self.assertIsNone(backend._read_snapshot)
        with backend.read_snapshot():
            backend.get("one/session/object")
            self.assertTrue(backend._read_snapshot)
            backend.close()
            self.assertEqual({}, backend._read_snapshot)
        self.assertIsNone(backend._read_snapshot)
        with self.assertRaises(CheckpointStorageError):
            with backend.read_snapshot():
                pass

    def test_normal_base_and_step_commits_do_not_fetch_payload_chunks(self):
        backend = self.backend()
        repo = DenoiseCheckpointRepository(backend, _lineage("no-recovery"))
        payload_hash = backend._key(repo.prefix, metadata=True).hash()
        original = backend._client._call
        payload_reads = []

        def observe(nodes, requests, deadline):
            payload_reads.extend(request for request in requests
                                 if request.action == core._Action.GET and request.key_hash != payload_hash)
            return original(nodes, requests, deadline)

        with patch.object(backend._client, "_call", side_effect=observe):
            _base(repo)
            for step in range(1, 5):
                repo.commit_step(step, torch.full((8, 96), float(step)))
        self.assertEqual([], payload_reads)
        loaded = repo.load_latest_state()
        self.assertTrue(torch.equal(torch.full((8, 96), 4.0), loaded.video_target_rows))

    def test_inline_controls_refresh_on_overwrite_and_fall_back_after_legacy_write(self):
        backend = self.backend()
        name = "inline-control/session/latest.json"
        backend.put_json(name, {"step": 1})
        cold = self.backend()
        with patch.object(cold._client, "get_file", side_effect=AssertionError("inline JSON fetched payload")):
            self.assertEqual({"step": 1}, cold.get_json(name))
        backend.put_json(name, {"step": 2})
        with patch.object(cold._client, "get_file", side_effect=AssertionError("new JSON fetched payload")):
            self.assertEqual({"step": 2}, cold.get_json(name))
        _, frames = backend._frames(name, b'{"step":3}', content_type="application/json")
        backend._append(backend._payload_key(name, create=True), frames)
        self.assertEqual({"step": 3}, cold.get_json(name))
        backend.put_json(name, {"step": 4})
        with patch.object(cold._client, "get_file", side_effect=AssertionError("rebuilt JSON fetched payload")):
            self.assertEqual({"step": 4}, cold.get_json(name))
        backend.delete([name])
        with self.assertRaises(CheckpointNotFoundError):
            cold.get_json(name)

    def test_inline_control_publication_failure_never_returns_an_old_index_value(self):
        for phase in ("before_append", "partial_index", "lost_ack"):
            with self.subTest(phase=phase):
                backend = self.backend()
                name = "inline-failure-" + phase + "/session/latest.json"
                backend.put_json(name, {"step": 1})
                append = backend._append

                def fail_index(key, frames, *, internal=False):
                    if not internal:
                        return append(key, frames)
                    if phase == "partial_index":
                        append(key, frames[:1], internal=True)
                    elif phase == "lost_ack":
                        append(key, frames, internal=True)
                    raise ConnectionError("index update uncertain")

                with patch.object(backend, "_append", side_effect=fail_index):
                    with self.assertRaises(CheckpointStorageError):
                        backend.put_json(name, {"step": 2})
                cold = self.backend()
                self.assertEqual({"step": 2}, cold.get_json(name))
                backend.put_json(name, {"step": 2})
                with patch.object(cold._client, "get_file", side_effect=AssertionError("inline retry fetched payload")):
                    self.assertEqual({"step": 2}, cold.get_json(name))
                backend.on_session_complete(backend._session(name))

    def test_inline_hash_and_size_limit_preserve_payload_validation(self):
        backend = self.backend()
        name = "inline-integrity/session/control.json"
        backend.put_json(name, {"correct": True})
        index = backend._objects(name, metadata=True)
        header = json.loads(index[backend._index_slot(name)][1])
        header["inline_hex"] = b'{"wrong":true}'.hex()
        _, frames = backend._frames(backend._index_slot(name), backend._encode_header(header))
        backend._append(backend._key(name, metadata=True), frames, internal=True)
        self.assertEqual({"correct": True}, self.backend().get_json(name))
        large = {"text": "x" * (64 * 1024)}
        backend.put_json(name, large)
        cold = self.backend()
        with patch.object(cold._client, "get_file", wraps=cold._client.get_file) as payload_reads:
            self.assertEqual(large, cold.get_json(name))
            self.assertEqual(1, payload_reads.call_count)

    def test_probe_uses_inline_controls_and_load_fetches_only_required_files(self):
        backend = self.backend()
        lineage = _lineage("read-snapshot")
        repo = DenoiseCheckpointRepository(backend, lineage)
        _base(repo)
        repo.commit_step(1, torch.ones((8, 96)))
        original = backend._client._call
        payload_keys = set()
        def observe(nodes, requests, deadline):
            payload_keys.update(request.key_hash for request in requests
                                if request.action == core._Action.GET and request.version == 3)
            return original(nodes, requests, deadline)
        with patch.object(backend._client, "_call", side_effect=observe):
            self.assertIsNotNone(repo.probe_latest_manifest())
            self.assertEqual(set(), payload_keys)
            loaded = repo.load_latest_state()
            self.assertTrue(torch.equal(torch.ones((8, 96)), loaded.video_target_rows))
            self.assertEqual(2, len(payload_keys))  # conditioning and selected denoise state
            self.assertIsNone(backend._read_snapshot)
        repo.commit_step(2, torch.full((8, 96), 2.0))
        payload_keys.clear()
        with patch.object(backend._client, "_call", side_effect=observe):
            loaded = repo.load_latest_state()
            self.assertEqual(2, loaded.completed_steps)
            self.assertTrue(torch.equal(torch.full((8, 96), 2.0), loaded.video_target_rows))
            self.assertEqual(2, len(payload_keys))

    def test_native_tensor_io_bypasses_default_packing_and_owns_output(self):
        backend = self.backend()
        tensors = {"fp32": torch.arange(24, dtype=torch.float32).reshape(6, 4),
                   "bf16": torch.full((3, 4), 1.5, dtype=torch.bfloat16),
                   "i64": torch.tensor([0, 42], dtype=torch.int64),
                   "bool": torch.tensor([True, False]), "empty": torch.empty(0, 32),
                   "scalar": torch.tensor(3.25)}
        expected = {name: tensor.clone() for name, tensor in tensors.items()}
        header = {"step": 3, "schema": {"version": 1}, "values": [1, None, "x"]}
        with patch("whitemodel.checkpoint.spi.pack_safetensors_bundle", side_effect=AssertionError("default packing used")), \
                patch.object(backend, "put", side_effect=AssertionError("Tier 1 wrapper used")):
            meta, info = backend.put_tensors("native/tensors/value", tensors, header,
                                             write_mode=WriteMode.OVERWRITE)
        for tensor in tensors.values():
            tensor.zero_()
        self.assertTrue(backend.capabilities.supports_native_tensor_io)
        self.assertFalse(backend.capabilities.zero_copy_host_buffers)
        self.assertEqual(1 + sum(tensor.numel() > 0 for tensor in expected.values()),
                         backend._client._positions[backend._payload_key("native/tensors/value").hash()].count)
        self.assertEqual(info["bytes"], meta.size_bytes)
        self.assertEqual(info["bytes"], backend.head("native/tensors/value").size_bytes)
        loaded, loaded_header = backend.get_tensors("native/tensors/value",
            expected_sha256=info["sha256"], expected_bytes=info["bytes"])
        for digest, size in [("0" * 64, info["bytes"]), (info["sha256"], info["bytes"] + 1)]:
            with self.assertRaises(CheckpointCorruptError):
                backend.get_tensors("native/tensors/value", expected_sha256=digest, expected_bytes=size)
        backend.close()
        self.assertEqual(header, loaded_header)
        self.assertEqual(set(expected), set(loaded))
        for name, value in expected.items():
            self.assertEqual(value.dtype, loaded[name].dtype)
            self.assertEqual(value.shape, loaded[name].shape)
            self.assertEqual("cpu", loaded[name].device.type)
            self.assertTrue(torch.equal(value, loaded[name]), name)

    def test_explicit_single_writer_and_namespace_validation(self):
        for uri, options in [(URI, {}), ("navicache://u:p@tenant/root", {"single_writer": True}),
                             ("navicache://tenant/../root", {"single_writer": True}),
                             (URI + "?secret=hidden", {"single_writer": True})]:
            with self.assertRaises(CheckpointStorageError) as caught:
                NaviSchedCacheCheckpointBackend(uri, client_config=self.config, **options)
            self.assertFalse(caught.exception.retryable)
            self.assertNotIn("hidden", str(caught.exception))

    def test_h3_environment_only_sees_backend_uri_and_spi(self):
        with patch.dict(os.environ, {
                "NAVI_SCHED_CACHE_SINGLE_WRITER": "1",
                "NAVI_SCHED_CACHE_BLOCK_BYTES": "4096",
                "NAVI_SCHED_CACHE_REPLICAS": "2",
                "NAVI_SCHED_CACHE_TIMEOUT_MS": "3000",
                "WM_DENOISE_CHECKPOINT": "1", "WM_CHECKPOINT_URI": URI,
                "WM_CHECKPOINT_BACKEND": "auto", "WM_CHECKPOINT_OPTIONS": "{}",
            }):
                settings = _environment_config()
                self.assertEqual(4096, settings["block_bytes"])
                self.assertEqual(2, settings["replicas"])
                self.assertEqual(3000, settings["timeout_ms"])
                config = CheckpointConfig.from_env()
                self.assertEqual({}, config.options)
                self.assertNotIn("vip_domain", json.dumps(config.to_payload()))
                # Only replace discovery in this isolated test. The VIP suite
                # exercises actual environment settings and GIG subscription.
                with patch("navi_sched.cache.checkpoint._environment_config", return_value=self.config):
                    writer = config.open_backend()
                    self.addCleanup(writer.close)
                    worker_config = CheckpointConfig(**config.to_payload())
                    reader = worker_config.open_backend()
                    self.addCleanup(reader.close)
                writer.put("raw/opaque-configuration", b"configured-by-cache")
                self.assertEqual(b"configured-by-cache", reader.get("raw/opaque-configuration"))
                os.environ["NAVI_SCHED_CACHE_TIMEOUT_MS"] = "invalid-secret-content"
                self.assertEqual(b"configured-by-cache", reader.get("raw/opaque-configuration"))
                with self.assertRaises(CheckpointStorageError) as caught:
                    worker_config.open_backend()
                self.assertFalse(caught.exception.retryable)
                self.assertNotIn("secret-content", str(caught.exception))

    def test_actual_worker_hook_upload_drains_before_backend_close(self):
        from dataclasses import asdict
        from types import SimpleNamespace
        from whitemodel.checkpoint import sglang_plugin as plugin

        backend = self.backend()
        lineage = _lineage("worker-hook")
        repo = DenoiseCheckpointRepository(backend, lineage)
        _base(repo)
        repo.commit_step(1, torch.ones((8, 96)))
        config = CheckpointConfig(enabled=True, backend="navicache", uri=URI,
                                  options={"single_writer": True, "client_config": self.config})
        descriptor = {"enabled": True, "config": config.to_payload(),
                      "lineage": asdict(lineage), "expect_resume": True}
        batch = SimpleNamespace(extra={plugin.H3_CHECKPOINT_EXTRA_KEY: descriptor})
        session = plugin._get_or_init_worker_session(batch)
        self.assertEqual(1, session.resumed_state.completed_steps)
        plugin._start_checkpoint_writer(session, torch.device("cpu"))
        self.assertIsNotNone(session.coordinator)
        coordinator = session.coordinator
        self.addCleanup(coordinator.close, wait=True, timeout_s=15)
        rows = torch.full((8, 96), 2.75)
        self.assertTrue(coordinator.submit_step(2, rows))
        rows.zero_()
        session.close()
        coordinator._thread.join(15)
        self.assertFalse(coordinator._thread.is_alive())
        self.assertIsNone(coordinator.statistics()["upload_error"])
        self.assertEqual(2, coordinator.statistics()["saved_step"])
        self.assertTrue(session.repository.backend._closed)
        self.assertTrue(plugin._WRITER_SLOT.acquire(timeout=1))
        plugin._WRITER_SLOT.release()
        restored = DenoiseCheckpointRepository(self.backend(), lineage).load_latest_state()
        self.assertEqual(2, restored.completed_steps)
        self.assertTrue(torch.equal(torch.full((8, 96), 2.75), restored.video_target_rows))

    def test_actual_janitor_reopens_backend_and_purges(self):
        from whitemodel.checkpoint.gc import AsyncCheckpointJanitor

        lineage = _lineage("janitor")
        backend = self.backend()
        repo = DenoiseCheckpointRepository(backend, lineage)
        _base(repo)
        repo.commit_step(1, torch.ones((8, 96)))
        config = CheckpointConfig(enabled=True, backend="navicache", uri=URI,
                                  options={"single_writer": True, "client_config": self.config})
        purged = threading.Event()
        notified = []
        original_purge = DenoiseCheckpointRepository.purge_session

        def purge_and_signal(repository):
            removed = original_purge(repository)
            purged.set()
            return removed

        with patch.object(DenoiseCheckpointRepository, "purge_session", purge_and_signal), \
                patch.object(NaviSchedCacheCheckpointBackend, "on_session_complete",
                             side_effect=lambda prefix: notified.append(prefix)):
            janitor = AsyncCheckpointJanitor(config)
            try:
                self.assertTrue(janitor.schedule_purge(lineage, delay_s=0))
                self.assertTrue(purged.wait(20), "janitor did not finish purging the session")
            finally:
                janitor.close()
                janitor._thread.join(3)
        self.assertEqual([repo.prefix], notified)
        self.assertFalse(janitor._thread.is_alive())
        self.assertIsNone(DenoiseCheckpointRepository(self.backend(), lineage).load_latest_state())

    def test_empty_overwrite_shorter_and_input_lifetime(self):
        backend = self.backend()
        key = "raw/overwrite"
        data = bytearray(b"x" * 20000)
        backend.put(key, memoryview(data))
        data[:] = b"y" * len(data)
        self.assertEqual(b"x" * 20000, backend.get(key))
        backend.put(key, b"short")
        self.assertEqual(b"short", backend.get(key))
        backend.put(key, b"")
        self.assertEqual(b"", backend.get(key))
        self.assertEqual(0, backend.head(key).size_bytes)
        backend.delete([key, key, "raw/missing"])
        self.assertIsNone(backend.head(key))
        backend.put(key, b"after-delete")
        self.assertEqual(b"after-delete", backend.get(key))

    def test_unsupported_if_absent_is_not_emulated(self):
        backend = self.backend()
        with self.assertRaises(CheckpointStorageError) as caught:
            backend.put("raw/if-absent", b"v", write_mode=WriteMode.IF_ABSENT)
        self.assertFalse(caught.exception.retryable)
        self.assertIsNone(backend.head("raw/if-absent"))

    def test_cross_process_sigkill_recovery_and_second_save(self):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_checkpoint_writer, args=(self.config, child))
        process.start()
        try:
            self.assertTrue(parent.poll(45), "checkpoint writer timeout")
            self.assertEqual("committed", parent.recv())
        finally:
            process.kill()
            process.join(15)
            parent.close()
        self.assertNotEqual(0, process.exitcode)
        backend = self.backend()
        repo = DenoiseCheckpointRepository(backend, _lineage("crash-resume"))
        restored = repo.load_latest_state()
        self.assertEqual(1, restored.completed_steps)
        self.assertTrue(torch.equal(torch.full((8, 96), 1.25), restored.video_target_rows))
        self.assertEqual((0, 32), tuple(restored.conditioning["empty"].shape))
        repo.commit_step(2, torch.full((8, 96), 2.5))
        backend.close()
        third = DenoiseCheckpointRepository(self.backend(), _lineage("crash-resume"))
        restored = third.load_latest_state()
        self.assertEqual(2, restored.completed_steps)
        self.assertTrue(torch.equal(torch.full((8, 96), 2.5), restored.video_target_rows))
        third.purge_session()
        self.assertIsNone(third.load_latest_state())

    def test_kill_during_blob_write_keeps_old_object_and_can_overwrite(self):
        backend = self.backend()
        backend.put("partial/object", b"old-complete")
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_partial_writer, args=(self.config, child))
        process.start()
        try:
            self.assertTrue(parent.poll(30))
            self.assertEqual("partial-data-written", parent.recv())
        finally:
            process.kill()
            process.join(15)
            parent.close()
        new = self.backend()
        self.assertEqual(b"old-complete", new.get("partial/object"))
        new.put("partial/object", b"new-complete")
        self.assertEqual(b"new-complete", self.backend().get("partial/object"))

    def test_missing_newest_blob_falls_back_to_older_step(self):
        backend = self.backend()
        repo = DenoiseCheckpointRepository(backend, _lineage("fallback"), retain_steps=3)
        _base(repo)
        repo.commit_step(1, torch.full((8, 96), 1.0))
        commit = repo.commit_step(2, torch.full((8, 96), 2.0))
        name = commit["state_bundle"]["key"]
        reader = self.backend()
        original = reader._client._call

        def missing_fragment(nodes, requests, deadline):
            replies = original(nodes, requests, deadline)
            for request, reply in zip(requests, replies):
                if (reply is not None and request.action == core._Action.GET
                        and name.encode() in reply.data[:1000]):
                    reply.data = b"damaged-step-fragment"
            return replies

        with patch.object(reader._client, "_call", side_effect=missing_fragment):
            recovered = DenoiseCheckpointRepository(reader, _lineage("fallback")).load_latest_state()
        self.assertEqual(1, recovered.completed_steps)
        self.assertTrue(torch.equal(torch.full((8, 96), 1.0), recovered.video_target_rows))

    def test_partial_object_is_corruption_not_a_hit(self):
        backend = self.backend()
        backend.put("raw/truncated", b"a" * 9000)
        original = backend._client.get_file

        def truncated(*args):
            value = original(*args)
            return value[:-1]

        with patch.object(backend._client, "get_file", side_effect=truncated):
            with self.assertRaises(CheckpointCorruptError):
                backend.get("raw/truncated")

    def test_acked_overwrite_tail_loss_never_returns_previous_version(self):
        backend = self.backend()
        name = "raw/strict-overwrite-gap"
        backend.put(name, b"previous-complete-version")
        backend.put(name, b"new-complete-version")
        index_hash = backend._payload_key(name).hash()
        original = backend._client._call

        def corrupt_latest_publication(nodes, requests, deadline):
            replies = original(nodes, requests, deadline)
            for request, reply in zip(requests, replies):
                if (reply is not None and request.action == core._Action.GET
                        and request.key_hash == index_hash and request.chunk.index == 1):
                    reply.data = b"damaged-publication"
            return replies

        with patch.object(backend._client, "_call", side_effect=corrupt_latest_publication):
            with self.assertRaises(CheckpointNotFoundError):
                backend.get(name)
        self.assertEqual(b"new-complete-version", backend.get(name))
        def evicted_tail(nodes, requests, deadline):
            replies = original(nodes, requests, deadline)
            for request, reply in zip(requests, replies):
                if reply is not None and request.key_hash == index_hash and request.action == core._Action.LIST:
                    reply.chunks = [chunk for chunk in reply.chunks if chunk.index == 0]
            return replies
        with patch.object(backend._client, "_call", side_effect=evicted_tail):
            self.assertIsNone(backend.head(name))
            with self.assertRaises(CheckpointNotFoundError):
                backend.get(name)
        self.assertEqual(b"new-complete-version", backend.get(name))

    def test_short_and_nested_object_names_never_alias_under_same_root(self):
        backend = self.backend()
        first, second = "alias-case/name", "alias-case/name/name"
        self.assertEqual(backend._key(first).hash(), backend._key(second).hash())
        first_meta = backend.put(first, b"short-object", metadata={"path": "short"})
        second_meta = backend.put(second, b"nested-object", metadata={"path": "nested"})
        self.assertNotEqual(backend._payload_key(first).hash(), backend._payload_key(second).hash())
        reader = self.backend()
        for name, value, label in ((first, b"short-object", "short"), (second, b"nested-object", "nested")):
            self.assertEqual(value, reader.get(name))
            head = reader.head(name)
            self.assertEqual(name, head.key)
            self.assertEqual(len(value), head.size_bytes)
            self.assertEqual({"path": label}, head.metadata)
            self.assertIsNone(head.etag)
        backend.delete([first])
        self.assertIsNone(reader.head(first))
        with self.assertRaises(CheckpointNotFoundError):
            reader.get(first)
        self.assertEqual(b"nested-object", reader.get(second))
        self.assertEqual(second_meta.size_bytes, reader.head(second).size_bytes)
        backend.put(first, b"recreated-short")
        backend.delete([second])
        self.assertIsNone(reader.head(second))
        with self.assertRaises(CheckpointNotFoundError):
            reader.get(second)
        self.assertEqual(b"recreated-short", reader.get(first))
        backend.on_session_complete(backend._session(first))
        self.assertEqual([], reader._client.list_files(reader._key(first)))

    def test_legacy_flat_session_is_readable_and_deleted_with_new_files(self):
        backend = self.backend()
        name = "legacy/session/old.bin"
        _, frames = backend._frames(name, b"old-v2-data")
        backend._append(backend._key(name), frames)
        cold = self.backend()
        self.assertIsNone(self.head_without_payload_get(cold, name))
        self.assertEqual(b"old-v2-data", cold.get(name))
        self.assertIsNone(self.head_without_payload_get(cold, name))
        backend.put("legacy/session/new.bin", b"new-v3-data")
        self.assertEqual(b"old-v2-data", cold.get(name))
        self.assertEqual(b"new-v3-data", cold.get("legacy/session/new.bin"))
        backend.on_session_complete("legacy/session")
        self.assertEqual([], cold._client.list_files(cold._key(name)))
        self.assertIsNone(cold._client._get(cold._key(name)))
        self.assertIsNone(cold._client._get(cold._key(name, metadata=True)))

    def test_head_missing_index_does_not_download_an_existing_file(self):
        backend = self.backend()
        name = "missing-index/session/file"
        _, frames = backend._frames(name, b"unindexed-payload")
        backend._append(backend._payload_key(name, create=True), frames)
        cold = self.backend()
        self.assertIsNone(self.head_without_payload_get(cold, name))
        self.assertEqual(b"unindexed-payload", cold.get(name))
        backend.on_session_complete(backend._session(name))

    def test_head_corrupt_metadata_stream_is_miss_without_payload_get(self):
        backend = self.backend()
        name = "corrupt-head/session/file"
        backend.put(name, b"payload")
        backend._append(backend._key(name, metadata=True), (b"not-a-valid-NSC2-frame",), internal=True)
        self.assertIsNone(self.head_without_payload_get(self.backend(), name))
        backend.on_session_complete(backend._session(name))

    def test_head_wrong_watermark_never_claims_payload_size(self):
        backend = self.backend()
        name = "watermark-head/session/file"
        backend.put(name, b"payload")
        position = backend._position(backend._client._positions[backend._payload_key(name).hash()])
        position["generation"] = "f" * 32
        _, frames = backend._frames(backend._index_watermark(name), backend._encode_header(position))
        backend._append(backend._key(name, metadata=True), frames, internal=True)
        self.assertIsNone(self.head_without_payload_get(self.backend(), name))
        backend.on_session_complete(backend._session(name))

    def test_head_empty_and_inline_control_use_only_validated_metadata(self):
        backend = self.backend()
        empty, control = "head-controls/session/empty", "head-controls/session/control"
        backend.put(empty, b"")
        backend.put(control, b'{"enabled":true}', content_type="application/json")
        cold = self.backend()
        self.assertEqual(0, self.head_without_payload_get(cold, empty).size_bytes)
        self.assertEqual(16, self.head_without_payload_get(cold, control).size_bytes)
        self.assertIsNone(self.head_without_payload_get(cold, empty).sha256)
        self.assertIsNone(self.head_without_payload_get(cold, control).etag)
        backend.put(control, b'{"enabled":false}', content_type="application/json")
        self.assertEqual(17, self.head_without_payload_get(cold, control).size_bytes)
        backend.on_session_complete(backend._session(empty))
        self.assertIsNone(self.head_without_payload_get(cold, empty))

    def test_permission_timeout_and_all_nodes_down_are_not_missing(self):
        backend = self.backend()
        for error, retryable in [(PermissionError("secret-credential"), False),
                                 (TimeoutError("signed-uri-secret"), True)]:
            with patch.object(backend._client, "_get", side_effect=error):
                for operation in (backend.get, backend.head):
                    with self.assertRaises(CheckpointStorageError) as caught:
                        operation("raw/error")
                    self.assertEqual(retryable, caught.exception.retryable)
                    self.assertNotIn("secret", str(caught.exception))
        with patch.object(backend._client, "_call", return_value=[None] * 3):
            with self.assertRaises(CheckpointStorageError) as caught:
                backend.head("raw/error")
            self.assertTrue(caught.exception.retryable)

    def test_tenant_and_root_isolation(self):
        first = self.backend()
        first.put("raw/isolation", b"private")
        for uri in ("navicache://other-tenant/h3/isolated-spi", "navicache://test-tenant/other-root"):
            with self.assertRaises(CheckpointNotFoundError):
                self.backend(uri).get("raw/isolation")

    def test_publication_lost_ack_then_read_and_next_overwrite(self):
        backend = self.backend()
        name = "raw/publication-ack"
        index_hash = backend._payload_key(name).hash()
        original = backend._client._call
        dropped = 0

        def lost_ack(nodes, requests, deadline):
            nonlocal dropped
            result = original(nodes, requests, deadline)
            if dropped < 2 and any(r.action == core._Action.PUT and r.key_hash == index_hash
                                   for r in requests):
                dropped += 1
                return [None] * len(result)
            return result

        with patch.object(backend._client, "_call", side_effect=lost_ack):
            with self.assertRaises(CheckpointStorageError) as caught:
                backend.put(name, b"unknown-result")
            self.assertTrue(caught.exception.retryable)
            self.assertEqual(b"unknown-result", self.backend().get(name))
            backend.put(name, b"next-overwrite")
        self.assertEqual(2, dropped)
        self.assertEqual(b"next-overwrite", self.backend().get(name))
        self.assertEqual(2, backend._client._positions[index_hash].count)
        self.assertEqual({}, backend._client._pending)

    def test_42_mib_object_stripes_across_all_three_nodes(self):
        backend = _backend({**self.config, "block_bytes": 1024 * 1024})
        self.addCleanup(backend.close)
        name = "raw/large-video-step"
        payload = bytes(range(256)) * (42 * 1024 * 1024 // 256)
        backend.put(name, payload)
        self.assertEqual(payload, self.backend().get(name))
        blob = backend._payload_key(name)
        nodes = backend._client._nodes()
        requests = [backend._client._request(core._Action.LIST, blob.hash()) for _ in nodes]
        replies = backend._client._runtime.call(nodes, requests, 3000)
        counts = [len(reply.chunks) for reply in replies]
        self.assertEqual(86, sum(counts))
        self.assertTrue(all(count > 0 for count in counts), counts)
        print({"spi_object_bytes": len(payload), "replicated_blocks_per_node": counts}, flush=True)
        backend.delete([name])

    def test_parallel_readers_only_observe_complete_overwrites(self):
        writer = self.backend()
        readers = [self.backend(), self.backend()]
        key = "raw/atomic"
        values = [bytes([i]) * (10000 + i * 1000) for i in range(6)]
        writer.put(key, values[0])
        errors = []

        def read_loop(reader):
            try:
                for _ in range(20):
                    try:
                        self.assertIn(reader.get(key), values)
                    except CheckpointNotFoundError:
                        pass
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=read_loop, args=(reader,)) for reader in readers]
        for thread in threads:
            thread.start()
        for value in values[1:]:
            writer.put(key, value)
        for thread in threads:
            thread.join(30)
            self.assertFalse(thread.is_alive())
        self.assertEqual([], errors)
        self.assertEqual(values[-1], readers[0].get(key))


class DiscoveryErrorReportingTest(unittest.TestCase):
    def test_spi_preserves_numeric_diagnostics_without_error_messages_or_unknown_fields(self):
        backend = NaviSchedCacheCheckpointBackend.__new__(NaviSchedCacheCheckpointBackend)
        error = ConnectionError("private-message")
        error.cache_diagnostics = {"registry_ok": 0, "registry_error": 1001, "registry_nodes": 0,
                                   "registry_valid": "private-value", "gig_nodes": 0,
                                   "token": "private-token"}
        with self.assertRaises(CheckpointStorageError) as caught:
            with backend._errors("head"):
                raise error
        self.assertEqual("NaviCache head failed (ConnectionError; registry_ok=0, registry_error=1001, registry_nodes=0, gig_nodes=0)",
                         str(caught.exception))
        self.assertTrue(caught.exception.retryable)
        error.cache_diagnostics = {"registry_error": -30002, "registry_log_curl_error": 7,
                                   "url": "private-url"}
        with self.assertRaises(CheckpointStorageError) as caught:
            with backend._errors("head"):
                raise error
        self.assertEqual("NaviCache head failed (ConnectionError; registry_error=-30002, registry_log_curl_error=7)",
                         str(caught.exception))
        error.cache_diagnostics = "private-value"
        with self.assertRaises(CheckpointStorageError) as caught:
            with backend._errors("head"):
                raise error
        self.assertEqual("NaviCache head failed (ConnectionError)", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
