"""H3 object SPI: a request root owns independent append-only file streams."""

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
from urllib.parse import urlsplit
import uuid

from whitemodel.checkpoint.spi import (
    BackendCapabilities, CheckpointError, CheckpointCorruptError,
    CheckpointNotFoundError, CheckpointStorageBackend, CheckpointStorageError,
    ObjectMeta, WriteMode, normalize_relative_key,
)

from . import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
from . import _navi_sched_cache_core as core

import torch


# SPI-internal read telemetry; these are not wire Action values.
_METADATA_INDEX_READ = 16
_LEGACY_FALLBACK_READ = 17
_INTERNAL_READ_PURPOSES = {16: "metadata_index_read", 17: "legacy_fallback_read"}
_LARGE_INTERNAL_READ_BYTES = 32 * 1024 * 1024
_LARGE_READ_LOG_LIMIT = 8
_LARGE_READ_LOG_PERIOD_SECONDS = 60
_large_read_log_lock = threading.Lock()
_large_read_log_period_start = 0.0
_large_read_log_emitted = 0


def _log_large_internal_read(operation, key_hash, size, elapsed_ms):
    global _large_read_log_period_start, _large_read_log_emitted
    try:
        if operation not in _INTERNAL_READ_PURPOSES or size < _LARGE_INTERNAL_READ_BYTES or not re.fullmatch(r"[0-9a-f]{64}", key_hash):
            return
        now = time.monotonic()
        with _large_read_log_lock:
            if now - _large_read_log_period_start >= _LARGE_READ_LOG_PERIOD_SECONDS or now < _large_read_log_period_start:
                _large_read_log_period_start, _large_read_log_emitted = now, 0
            if _large_read_log_emitted >= _LARGE_READ_LOG_LIMIT:
                return
            _large_read_log_emitted += 1
        print(json.dumps({"event": "navi_sched_cache_large_internal_read",
                          "purpose": _INTERNAL_READ_PURPOSES[operation], "key_hash": key_hash,
                          "bytes": size, "elapsed_ms": round(elapsed_ms, 3)}), flush=True)
    except Exception:
        pass


def _environment_config():
    return vars(NaviSchedCacheClientConfig.from_env())


class NaviSchedCacheCheckpointBackend(CheckpointStorageBackend):
    """Only complete records are visible; deployment serializes session writers.

    The memory cache may expose an earlier valid checkpoint after tail loss.
    It provides neither strict latest-value consensus nor a global delete barrier.
    """

    scheme = "navicache"
    capabilities = BackendCapabilities(
        atomic_if_absent=False, supports_list_prefix=False,
        supports_native_tensor_io=True, zero_copy_host_buffers=False,
        max_batch_delete=1000,
    )

    def __init__(self, uri: str, *, single_writer: bool | None = None,
                 client_config: Mapping | None = None):
        # Direct settings are for cache-side embedding/tests. H3 supplies only
        # the URI; cache deployment settings stay in individual environment vars.
        try:
            if single_writer is None:
                single_writer = os.environ.get("NAVI_SCHED_CACHE_SINGLE_WRITER", "0") == "1"
            if single_writer is not True:
                raise ValueError("external session writer serialization required")
            parsed = urlsplit(uri)
            if (parsed.scheme != self.scheme or parsed.query or parsed.fragment
                    or not re.fullmatch(r"[A-Za-z0-9._-]+", parsed.netloc)):
                raise ValueError("invalid URI")
            root = normalize_relative_key(parsed.path.rstrip("/"))
            config = NaviSchedCacheClientConfig(**dict(
                client_config if client_config is not None else _environment_config()))
            config.validate()
            if config.block_bytes < 4096:
                raise ValueError("checkpoint blocks must be at least 4096 bytes")
        except (ValueError, TypeError):
            raise CheckpointStorageError(
                "Invalid NaviCache checkpoint settings; external single-writer serialization is required",
                retryable=False) from None
        self._tenant, self._root = parsed.netloc, root
        self._block_bytes = config.block_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._read_snapshot = None
        with self._errors("initialize"):
            self._client = NaviSchedCacheClient(config)

    @contextmanager
    def _errors(self, operation):
        try:
            yield
        except CheckpointError:
            raise
        except Exception as error:
            diagnostic = getattr(error, "cache_diagnostics", {})
            fields = ("registry_ok", "registry_error", "registry_nodes", "registry_valid", "gig_nodes",
                      "registry_log_curl_error")
            values = [f"{name}={diagnostic[name]}" for name in fields
                      if isinstance(diagnostic, dict) and type(diagnostic.get(name)) is int]
            details = "; " + ", ".join(values) if values else ""
            raise CheckpointStorageError(
                f"NaviCache {operation} failed ({type(error).__name__}{details})",
                retryable=not isinstance(error, (PermissionError, ValueError, TypeError)),
            ) from None

    def _check_open(self):
        if self._closed:
            raise CheckpointStorageError("NaviCache backend is closed", retryable=False)

    @staticmethod
    def _session(name):
        # H3 paths begin with case/lineage; the remaining path is an object name.
        return "/".join(name.split("/")[:2])

    def _key(self, name, *, metadata=False):
        key = NaviSchedCacheKey()
        key.tenant_id = self._tenant
        key.namespace_name = "h3-checkpoint-spi-v2"
        key.key = self._session(name)
        key.attributes = {"root": self._root}
        if metadata:
            key.attributes = {"root": self._root, "internal_stream": "object_metadata_v1"}
        return key

    def _relative_file(self, name):
        # Full normalized SPI identity is injective even for short object paths.
        # root remains case/lineage; repeating it in the leaf avoids aliases.
        return name

    def _payload_key(self, name, *, create=False):
        path = self._relative_file(name)
        if not path:
            raise CheckpointNotFoundError(name)
        return self._client._prepare_file(self._key(name), path, create=create)

    @staticmethod
    def _encode_header(header):
        return json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    def _frames(self, name, raw, *, deleted=False, content_type="application/octet-stream", metadata=None):
        segments = (raw,) if isinstance(raw, (bytes, bytearray, memoryview)) else raw
        segments = tuple(memoryview(segment).cast("B") for segment in segments)
        total = sum(segment.nbytes for segment in segments)
        header = {"format": 2, "key": name, "version": uuid.uuid4().hex,
                  "deleted": deleted, "size": total, "time": time.time(),
                  "content_type": str(content_type),
                  "metadata": {str(k): str(v) for k, v in (metadata or {}).items()}}
        reserved = self._encode_header({**header, "part": (1 << 64) - 1, "parts": (1 << 64) - 1})
        capacity = self._block_bytes - 12 - len(reserved)
        if capacity <= 0 or len(reserved) > 65536:
            raise CheckpointStorageError("Checkpoint record metadata is too large", retryable=False)
        # Keep tensor segments separate: an envelope and each nonempty tensor
        # produce their own chunks rather than one combined packed buffer.
        parts = max(1, sum((segment.nbytes + capacity - 1) // capacity for segment in segments))
        frames = []
        payloads = (segment[begin:begin + capacity] for segment in segments
                    for begin in range(0, segment.nbytes, capacity))
        for part in range(parts):
            encoded = self._encode_header({**header, "part": part, "parts": parts})
            payload = next(payloads, b"")
            frames.append(b"".join((b"NSC2", struct.pack(">II", len(encoded), len(payload)), encoded, payload)))
        return header, tuple(frames)

    def _append(self, key, frames, *, internal=False):
        if self._read_snapshot is not None:
            self._read_snapshot.clear()
        if internal:
            pending = self._client._pending.get(key.hash())
            if pending is not None:
                self._client._append_payloads_impl(key, pending[0], pending[0])
            append = lambda: self._client._append_payloads_impl(key, frames, frames)
        elif getattr(key, "file_path", ""):
            root = NaviSchedCacheKey(key)
            root.file_path = ""
            self._client._retry_pending(key)
            append = lambda: self._client._append_file_blocks(root, key.file_path, frames)
        else:
            self._client._retry_pending(key)
            if key.hash() not in self._client._positions:
                self._client._prime_append_position(key)
            append = lambda: self._client._append_blocks(key, frames)
        previous = self._position(self._client._positions.get(key.hash()))
        try:
            append()
        except ConnectionError:
            append()
        return previous

    @staticmethod
    def _position(position):
        return ({"generation": position.generation, "last_hash": position.last_hash,
                 "count": position.count, "length": position.length} if position is not None and position.count else None)

    def _index_slot(self, name):
        return self._session(name) + "/_navi_index/objects/" + hashlib.sha256(name.encode()).hexdigest()

    def _index_watermark(self, name):
        return self._session(name) + "/_navi_index/watermarks/" + hashlib.sha256(name.encode()).hexdigest()

    @staticmethod
    def _metadata_header(header, value):
        result = dict(header)
        if header["content_type"].split(";", 1)[0].strip().lower() == "application/json" and len(value) <= 64 * 1024:
            result["inline_hex"] = value.hex()
            result["inline_sha256"] = hashlib.sha256(value).hexdigest()
        return result

    def _publish_metadata(self, name, headers, previous):
        index_key = self._key(name, metadata=True)
        try:
            index = self._objects(name, metadata=True)
            watermark = index.get(self._index_watermark(name))
            old = json.loads(watermark[1]) if watermark is not None else None
        except (CheckpointCorruptError, ValueError, TypeError):
            old = None
        if old != previous:
            # A legacy writer or index eviction can leave earlier objects unindexed.
            # Rebuild a complete small index before claiming that an absent object is missing.
            headers = [self._metadata_header(record, value) for record, value in self._objects(name).values()] if previous is not None else headers
        frames = []
        for header in headers:
            frames.extend(self._frames(self._index_slot(header["key"]), self._encode_header(header))[1])
        current = self._position(self._client._positions[self._payload_key(name).hash()])
        frames.extend(self._frames(self._index_watermark(name), self._encode_header(current))[1])
        self._append(index_key, tuple(frames), internal=True)

    def _catalog_matches(self, name, position):
        key = self._payload_key(name)
        replicas = self._client._listed_replicas(
            key.hash(), self._client._nodes(),
            time.monotonic() + self._client._config.timeout_ms / 3000)
        chunks = {chunk.chain_hash: chunk for copies in replicas.values() for _, chunk in copies}
        if any(chunk.generation != position["generation"] or chunk.index >= position["count"]
               for chunk in chunks.values()):
            return False
        tip, offset = position["last_hash"], position["length"]
        for index in reversed(range(position["count"])):
            chunk = chunks.get(tip)
            if (chunk is None or chunk.key_hash != key.hash() or chunk.index != index
                    or chunk.offset + chunk.length != offset or chunk.chain_hash != chunk.calculate_hash()):
                return False
            tip, offset = chunk.previous_hash, chunk.offset
        return offset == 0 and tip == core._prefix_root(key.hash(), position["generation"])

    def _committed_watermark(self, name):
        value = self._objects(name, metadata=True).get(self._index_watermark(name))
        if value is None:
            return None
        position = json.loads(value[1])
        if (not isinstance(position, dict) or type(position.get("count")) is not int
                or type(position.get("length")) is not int or position["count"] < 1
                or position["length"] < 1 or not isinstance(position.get("generation"), str)
                or not isinstance(position.get("last_hash"), str)):
            raise CheckpointCorruptError("Invalid object metadata watermark")
        return position

    def _require_committed_prefix(self, name, observed):
        """An ACKed overwrite may never turn into a hit on an older object version."""
        committed = self._committed_watermark(name)
        if committed is None:
            return
        if observed is None:
            raise CheckpointNotFoundError(name)
        if observed["generation"] != committed["generation"] or (
                observed["count"] < committed["count"] or observed["length"] < committed["length"]
                or observed["count"] == committed["count"] and observed["last_hash"] != committed["last_hash"]):
            raise CheckpointNotFoundError(name)

    def _metadata_record(self, name):
        index = self._objects(name, metadata=True)
        watermark = index.get(self._index_watermark(name))
        if watermark is None:
            return False, None
        position = json.loads(watermark[1])
        if not isinstance(position, dict):
            return False, None
        check_key = ("catalog", name, tuple(sorted(position.items())))
        if self._read_snapshot is not None and check_key in self._read_snapshot:
            current = self._read_snapshot[check_key]
        else:
            current = self._catalog_matches(name, position)
            if self._read_snapshot is not None:
                self._read_snapshot[check_key] = current
        value = index.get(self._index_slot(name))
        if not current and (value is None or not json.loads(value[1]).get("deleted")):
            return False, None
        if value is None:
            return True, None
        header = json.loads(value[1])
        if (not isinstance(header, dict) or header.get("key") != name or header.get("format") != 2
                or type(header.get("deleted")) is not bool or type(header.get("size")) is not int
                or header["size"] < 0 or not re.fullmatch(r"[0-9a-f]{32}", header.get("version", ""))
                or not isinstance(header.get("metadata"), dict)):
            raise CheckpointCorruptError("Invalid object metadata index")
        return True, None if header["deleted"] else header

    @contextmanager
    def read_snapshot(self):
        # Keep the lock and view scoped to a single repository probe/load.
        with self._lock:
            self._check_open()
            previous = self._read_snapshot
            if previous is None:
                self._read_snapshot = {}
            try:
                yield
            finally:
                self._read_snapshot = previous

    def _objects(self, name, *, metadata=False):
        session = (self._session(name) if metadata else name, metadata)
        if self._read_snapshot is None:
            return self._load_objects(name, metadata=metadata)
        if session not in self._read_snapshot:
            self._read_snapshot[session] = self._load_objects(name, metadata=metadata)
        return self._read_snapshot[session]

    def _read_internal(self, key, operation):
        begin, status, size = time.monotonic(), 100, 0
        try:
            raw = self._client._get(key)
            status, size = (0, len(raw)) if raw is not None else (1, 0)
            return raw
        finally:
            # Telemetry must preserve the original read result or exception.
            try:
                self._client._report_operation(operation, status, size, begin)
            except Exception:
                pass
            if size >= _LARGE_INTERNAL_READ_BYTES:
                try:
                    _log_large_internal_read(operation, key.hash(), size,
                                             (time.monotonic() - begin) * 1000)
                except Exception:
                    pass

    def _load_objects(self, name, *, metadata=False):
        if metadata:
            raw = self._read_internal(self._key(name, metadata=True), _METADATA_INDEX_READ)
        else:
            if not self._relative_file(name):
                return {}
            root = self._key(name)
            raw = self._client.get_file(root, self._relative_file(name))
            position = self._client._positions.get(core._file_key_hash(root.hash(), self._relative_file(name)))
            self._require_committed_prefix(name, self._position(position))
            if raw is None:
                # Legacy v2 writers stored the whole session under the flat root.
                legacy_key = ("legacy", self._session(name))
                if self._read_snapshot is not None and legacy_key in self._read_snapshot:
                    raw = self._read_snapshot[legacy_key]
                else:
                    raw = self._read_internal(root, _LEGACY_FALLBACK_READ)
                    if self._read_snapshot is not None:
                        self._read_snapshot[legacy_key] = raw
        objects = {}
        if raw is None:
            return objects
        offset, active, pieces, next_part = 0, None, [], 0
        try:
            while offset < len(raw):
                if raw[offset:offset + 4] != b"NSC2" or len(raw) - offset < 12:
                    raise ValueError("invalid record frame")
                header_size, payload_size = struct.unpack_from(">II", raw, offset + 4)
                offset += 12
                if (not 0 < header_size <= 65536 or payload_size > 8 * 1024 * 1024
                        or offset + header_size + payload_size > len(raw)):
                    raise ValueError("truncated record frame")
                header = json.loads(raw[offset:offset + header_size])
                offset += header_size
                payload = raw[offset:offset + payload_size]
                offset += payload_size
                if (not isinstance(header, dict) or header.get("format") != 2
                        or type(header.get("deleted")) is not bool
                        or not re.fullmatch(r"[0-9a-f]{32}", header.get("version", ""))
                        or type(header.get("size")) is not int or header["size"] < 0
                        or type(header.get("part")) is not int
                        or type(header.get("parts")) is not int
                        or not 0 <= header["part"] < header["parts"] <= (1 << 64) - 1
                        or normalize_relative_key(header["key"]) != header["key"]
                        or self._session(header["key"]) != self._session(name)
                        or not isinstance(header.get("metadata"), dict)
                        or not all(isinstance(k, str) and isinstance(v, str)
                                   for k, v in header["metadata"].items())
                        or not isinstance(header.get("time"), (int, float))
                        or not math.isfinite(header["time"])):
                    raise ValueError("invalid record header")
                part = header["part"]
                identity = {k: v for k, v in header.items() if k != "part"}
                if part == 0:
                    # A new record may follow an unfinished record left by a
                    # killed writer. Every frame occupies one whole native chunk.
                    active, pieces, next_part = identity, [], 0
                if active != identity or part != next_part:
                    raise ValueError("record fragments do not match")
                pieces.append(payload)
                next_part += 1
                if next_part == header["parts"]:
                    value = b"".join(pieces)
                    if len(value) != header["size"] or (header["deleted"] and value):
                        raise ValueError("record length mismatch")
                    if header["deleted"]:
                        objects.pop(header["key"], None)
                    else:
                        objects[header["key"]] = (header, value)
                    active, pieces, next_part = None, [], 0
            # An unfinished multi-chunk record at EOF is never delivered.
        except (ValueError, TypeError, KeyError, UnicodeError, struct.error):
            raise CheckpointCorruptError("Invalid NaviCache checkpoint record stream") from None
        return objects

    @staticmethod
    def _meta(name, header):
        return ObjectMeta(key=name, size_bytes=header["size"], sha256=None,
                          etag=None, last_modified=header["time"],
                          metadata=header["metadata"])

    def put(self, key: str, data: bytes | bytearray | memoryview, *,
            write_mode: WriteMode = WriteMode.OVERWRITE,
            content_type: str = "application/octet-stream",
            metadata: Mapping[str, str] | None = None) -> ObjectMeta:
        with self._lock, self._errors("put"):
            self._check_open()
            name = normalize_relative_key(key)
            if write_mode != WriteMode.OVERWRITE:
                raise CheckpointStorageError("NaviCache does not provide atomic IF_ABSENT", retryable=False)
            value = bytes(data)
            header, frames = self._frames(name, value, content_type=content_type, metadata=metadata)
            previous = self._append(self._payload_key(name, create=True), frames)
            self._publish_metadata(name, [self._metadata_header(header, value)], previous)
            return self._meta(name, header)

    def get(self, key: str) -> bytes:
        with self._lock, self._errors("get"):
            self._check_open()
            name = normalize_relative_key(key)
            payload_cached = self._read_snapshot is not None and (name, False) in self._read_snapshot
            if not payload_cached:
                try:
                    indexed, header = self._metadata_record(name)
                    if indexed and header is None:
                        raise CheckpointNotFoundError(name)
                    if indexed and "inline_hex" in header:
                        value = bytes.fromhex(header["inline_hex"])
                        if (len(value) > 64 * 1024 or len(value) != header["size"]
                                or hashlib.sha256(value).hexdigest() != header.get("inline_sha256")):
                            raise CheckpointCorruptError("Invalid inline checkpoint control record")
                        return value
                except (CheckpointCorruptError, ValueError, TypeError, KeyError):
                    pass
            value = self._objects(name).get(name)
            if value is None:
                raise CheckpointNotFoundError(name)
            return value[1]

    def head(self, key: str) -> ObjectMeta | None:
        with self._lock, self._errors("head"):
            self._check_open()
            name = normalize_relative_key(key)
            if not self._relative_file(name):
                return None
            try:
                indexed, header = self._metadata_record(name)
                return self._meta(name, header) if indexed and header is not None else None
            except (CheckpointCorruptError, ValueError, TypeError, KeyError):
                # A missing/stale index is a cache miss, never a payload probe.
                return None

    def put_tensors(self, key, tensors, header=None, *, write_mode=WriteMode.IF_ABSENT):
        with self._lock, self._errors("put tensors"):
            self._check_open()
            name = normalize_relative_key(key)
            if write_mode != WriteMode.OVERWRITE:
                raise CheckpointStorageError("NaviCache does not provide atomic IF_ABSENT", retryable=False)
            descriptors, views = [], []
            for tensor_name, tensor in sorted(tensors.items()):
                if (not isinstance(tensor_name, str) or not tensor_name or not torch.is_tensor(tensor)
                        or tensor.device.type != "cpu" or not tensor.is_contiguous()
                        or tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg()):
                    raise ValueError("native tensor input must be named contiguous CPU tensors")
                view = memoryview(tensor.detach().reshape(-1).view(torch.uint8).numpy()).cast("B")
                descriptors.append({"name": tensor_name, "dtype": str(tensor.dtype),
                                    "shape": list(tensor.shape), "bytes": view.nbytes})
                views.append(view)
            envelope = self._encode_header({"format": "navi-tensors-v1", "header": dict(header or {}),
                                            "tensors": descriptors})
            if len(envelope) > 1024 * 1024:
                raise ValueError("tensor header too large")
            segments = (b"NSCT1" + struct.pack(">I", len(envelope)) + envelope, *views)
            digest = hashlib.sha256()
            for segment in segments:
                digest.update(segment)
            digest = digest.hexdigest()
            record, frames = self._frames(name, segments, content_type="application/x-navi-tensors",
                                          metadata={"sha256": digest})
            previous = self._append(self._payload_key(name, create=True), frames)
            self._publish_metadata(name, [record], previous)
            meta = self._meta(name, record)
            return meta, {"format": "navi-tensors-v1", "bytes": record["size"], "sha256": digest}

    def get_tensors(self, key, *, expected_sha256=None, expected_bytes=None):
        raw = self.get(key)
        if ((expected_bytes is not None and len(raw) != expected_bytes)
                or (expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256)):
            raise CheckpointCorruptError("Native tensor bundle length or digest mismatch")
        try:
            if raw[:5] != b"NSCT1" or len(raw) < 9:
                raise ValueError("invalid native tensor bundle")
            size, = struct.unpack_from(">I", raw, 5)
            if not 0 < size <= 1024 * 1024 or size + 9 > len(raw):
                raise ValueError("invalid tensor header length")
            envelope = json.loads(raw[9:9 + size])
            if (envelope.get("format") != "navi-tensors-v1"
                    or not isinstance(envelope.get("header"), dict)
                    or not isinstance(envelope.get("tensors"), list)):
                raise ValueError("invalid tensor metadata")
            tensors, offset = {}, 9 + size
            for descriptor in envelope["tensors"]:
                name, shape = descriptor["name"], descriptor["shape"]
                dtype_name = descriptor["dtype"]
                if (not isinstance(name, str) or not name or name in tensors
                        or not isinstance(shape, list) or len(shape) > 64
                        or not all(type(dim) is int and dim >= 0 for dim in shape)
                        or not isinstance(dtype_name, str) or not dtype_name.startswith("torch.")):
                    raise ValueError("invalid tensor descriptor")
                dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
                if not isinstance(dtype, torch.dtype):
                    raise ValueError("unsupported dtype")
                count = math.prod(shape)
                nbytes = count * torch.empty((), dtype=dtype).element_size()
                if type(descriptor["bytes"]) is not int or nbytes != descriptor["bytes"] or offset + nbytes > len(raw):
                    raise ValueError("tensor layout exceeds bundle")
                if nbytes:
                    tensor = torch.frombuffer(bytearray(raw[offset:offset + nbytes]), dtype=dtype).reshape(shape)
                else:
                    tensor = torch.empty(shape, dtype=dtype)
                tensors[name] = tensor
                offset += nbytes
            if offset != len(raw):
                raise ValueError("trailing tensor bundle data")
            return tensors, envelope["header"]
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, struct.error):
            raise CheckpointCorruptError("Invalid native NaviCache tensor bundle") from None

    def delete(self, keys: Sequence[str]) -> int:
        with self._lock, self._errors("delete"):
            if self._read_snapshot is not None:
                self._read_snapshot.clear()
            self._check_open()
            for key in keys:
                name = normalize_relative_key(key)
                if not self._relative_file(name):
                    continue
                header, frames = self._frames(name, b"", deleted=True)
                root = self._key(name)
                # Legacy v2 sessions share a flat stream. Its deleted record
                # must survive loss of the separate object index, without
                # deleting sibling objects or reading their payloads. Do not
                # create a legacy stream for ordinary v3-only sessions.
                legacy = self._client._prime_append_position(root)
                if legacy is not None or root.hash() in self._client._pending:
                    self._append(root, frames, internal=True)
                previous = self._append(self._payload_key(name, create=True), frames)
                self._publish_metadata(name, [header], previous)
                self._client.delete_files(root, [self._relative_file(name)])
            return len(keys)

    def _delete_streams(self, name):
        if self._read_snapshot is not None:
            self._read_snapshot.clear()
        failure = None
        for internal in ("files", False, True):
            try:
                if internal == "files":
                    self._client.delete_files(self._key(name))
                elif internal:
                    self._client._delete(self._key(name, metadata=True))
                else:
                    self._client.delete(self._key(name))
            except Exception as error:
                failure = error
        if failure is not None:
            raise failure

    def on_session_complete(self, session_prefix: str):
        with self._lock, self._errors("session complete"):
            self._check_open()
            self._delete_streams(normalize_relative_key(session_prefix))

    def close(self):
        with self._lock, self._errors("close"):
            if not self._closed:
                try:
                    self._client.close()
                finally:
                    self._closed = True
                    if self._read_snapshot is not None:
                        self._read_snapshot.clear()
