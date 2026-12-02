"""Mandatory small native protocol regression; the 400M capacity test stays opt-in."""

import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import NamedTuple, TypedDict, cast


class Status(TypedDict):
    status: str
    version: int
    mapping_fingerprint: str
    received_bytes: int


class Worker(NamedTuple):
    process: subprocess.Popen[bytes]
    port: int
    cache: Path


class ConstraintTreeChunkTest(unittest.TestCase):
    binary: str = ""
    mapping = "a" * 64
    content = "b" * 64

    def request(
        self, port: int, path: str, body: bytes | None = None, expected: int = 200
    ) -> Status:
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body)
        try:
            response = urllib.request.urlopen(request, timeout=2)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            payload = response.read()
            self.assertEqual(expected, response.code, payload)
            return cast(Status, json.loads(payload))

    def start_worker(self, root: Path) -> Worker:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        manifest = root / "mapping.json"
        manifest.write_text(
            json.dumps(
                {
                    "mapping_fingerprint": self.mapping,
                    "vocab_size": 256,
                    "start_token_id": 13,
                    "end_token_id": 99,
                }
            )
        )
        cache = root / "cache"
        cache.mkdir(exist_ok=True)
        process = subprocess.Popen(
            [self.binary, str(port), str(manifest)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "CONSTRAINT_TREE_CACHE_DIR": str(cache)},
        )
        self.addCleanup(self.stop_worker, process)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self.assertIsNone(process.poll(), "native Worker exited during startup")
            try:
                self.request(port, "/constraint_tree_status")
                return Worker(process, port, cache)
            except (OSError, urllib.error.URLError):
                time.sleep(0.02)
        self.fail("native Worker startup timed out")

    @staticmethod
    def stop_worker(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        assert process.stdin is not None
        process.stdin.close()

    def tree(self, version: int, corrupt: bool = False) -> bytes:
        header = struct.pack(
            "<8sIIQiiiiQ", b"RTPCSR01", 2, 176, version, 13, 99, 2, 2, 1
        )
        arrays = struct.pack("<7i", 1 if corrupt else 0, 1, 2, 17, 99, 1, -1)
        return header + self.mapping.encode() + self.content.encode() + arrays

    def chunk(self, data: bytes, version: int, offset: int, count: int) -> bytes:
        block = data[offset : offset + count]
        return (
            struct.pack(
                "<8sIIQQQII",
                b"RTPCSC01",
                1,
                176,
                version,
                len(data),
                offset,
                len(block),
                zlib.crc32(block),
            )
            + self.mapping.encode()
            + self.content.encode()
            + block
        )

    def upload(self, port: int, data: bytes, version: int) -> None:
        for offset in range(0, len(data), 41):
            self.request(
                port,
                "/update_constraint_tree_chunk",
                self.chunk(data, version, offset, 41),
            )

    def await_status(self, port: int, state: str) -> Status:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.request(port, "/constraint_tree_status")
            if status["status"] == state:
                return status
            time.sleep(0.02)
        self.fail(f"native Worker did not reach {state}: {status}")

    def test_chunk_restart_crc_and_atomic_activation(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as work:
            root = Path(work)
            process, port, cache = self.start_worker(root)
            data = self.tree(100)
            first = self.chunk(data, 100, 0, 41)
            for _ in range(2):
                status = self.request(port, "/update_constraint_tree_chunk", first)
                self.assertEqual(41, status["received_bytes"])
            corrupt = first[:-1] + bytes([first[-1] ^ 1])
            self.request(port, "/update_constraint_tree_chunk", corrupt, expected=400)
            self.assertEqual(
                [],
                list(cache.iterdir()),
                "upload bytes must have no persistent pathname",
            )
            self.stop_worker(
                process
            )  # SIGKILL during upload; descriptors must release disk space.
            self.assertEqual([], list(cache.iterdir()))
            _, port, _ = self.start_worker(root)
            self.upload(port, data, 100)
            status = self.await_status(port, "ready")
            self.assertEqual(100, status["version"])
            self.assertEqual(self.mapping, status["mapping_fingerprint"])
            self.upload(port, self.tree(101, corrupt=True), 101)
            status = self.await_status(port, "failed")
            self.assertEqual(
                100, status["version"], "invalid CSR must preserve the active tree"
            )
            self.assertEqual([], list(cache.iterdir()))


if __name__ == "__main__":
    ConstraintTreeChunkTest.binary = str(Path(sys.argv.pop(1)).resolve())
    if not os.access(ConstraintTreeChunkTest.binary, os.X_OK):
        raise RuntimeError(
            "compiled native Worker is required; this regression cannot skip"
        )
    unittest.main()
