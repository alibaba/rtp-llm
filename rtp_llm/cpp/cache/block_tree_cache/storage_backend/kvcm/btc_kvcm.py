# SPDX-License-Identifier: Apache-2.0
"""Python bindings to the optional BTC KVCM Host backend."""

from __future__ import annotations

import asyncio
import ctypes
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Thread
from time import time
from urllib.parse import urlsplit


_Payload = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))


class PaceBufferOwnershipUnknown(RuntimeError):
    """The native SDK cannot prove that a Host span is safe to reuse."""


class BtcHostOwnershipUnknown(RuntimeError):
    """A worker may still be accessing a Host slot after losing its reply."""


@lru_cache(maxsize=1)
def _library():
    path = os.environ.get("RTP_BTC_KVCM_LIBRARY")
    if path is None:
        path = Path(__file__).with_name("_btc_kvcm_lib") / "libbtc_kvcm.so"
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    text = ctypes.c_char_p
    functions = {
        "last_error": (text, ()),
        "free": (None, (ptr,)),
        "create_metadata": (ptr, (text,)),
        "destroy_metadata": (None, (ptr,)),
        "metadata": (ctypes.c_int, (ptr, text, ctypes.POINTER(ptr))),
        "write_group": (ctypes.c_int, (ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, _Payload)),
        "bind_driver": (ptr, (ptr, text, _Payload, ptr)),
        "destroy_driver": (None, (ptr,)),
        "create_transfer": (ptr, (ptr, ctypes.c_size_t, ctypes.c_int)),
        "destroy_transfer": (None, (ptr,)),
        "transfer": (ctypes.c_int, (ptr, text, ctypes.POINTER(ptr))),
    }
    for name, (result, args) in functions.items():
        func = getattr(lib, "btc_kvcm_" + name)
        func.restype = result
        func.argtypes = args
    return lib


def _json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def _raise_native_error(lib, status):
    message = lib.btc_kvcm_last_error().decode(errors="replace")
    if status == -2:
        raise PaceBufferOwnershipUnknown(message)
    raise RuntimeError(message)


def _invoke(lib, function, handle, op, **fields):
    if not handle:
        raise RuntimeError("BTC KVCM handle is closed")
    result = ctypes.c_void_p()
    status = function(handle, _json(dict(op=op, **fields)), ctypes.byref(result))
    if status:
        _raise_native_error(lib, status)
    try:
        return json.loads(ctypes.string_at(result))
    finally:
        lib.btc_kvcm_free(result)


@dataclass(frozen=True)
class PaceSpec:
    """A location-name, byte offset and packed per-rank lengths."""

    name: str
    offset: int
    rank_bytes: tuple[int, ...]

    def __post_init__(self):
        if not (
            isinstance(self.name, str)
            and self.name
            and type(self.offset) is int
            and self.offset >= 0
            and self.rank_bytes
            and all(type(v) is int and v > 0 for v in self.rank_bytes)
        ):
            raise ValueError(f"Invalid BTC PACE spec {self}")

    @property
    def size(self):
        return sum(self.rank_bytes)


def _signed_key(key):
    return int.from_bytes(key[-8:].rjust(8, b"\0"), "big", signed=True)


def _locations(group, key, descriptor):
    stored_group, stored_key, locations = json.loads(descriptor)
    if (stored_group, stored_key) != (group, key.hex()):
        raise ValueError("KVCM read descriptor belongs to another cache page")
    return locations


def _read_current(storage, items):
    items = tuple(items)
    descriptions = storage.describe((group, key) for group, key, _ in items)
    if any((group, key) not in descriptions for group, key, _ in items):
        return False
    return storage.read_described([
        (group, key, dest, descriptions[group, key]) for group, key, dest in items
    ])


class PaceMetadata:
    """BTC-owned native KVCM registration, lookup and write sessions."""

    def __init__(self, config, specs_by_group):
        self._handle = None
        endpoint = config["kvcm_url"].rstrip("/")
        url = urlsplit(endpoint)
        rpc_address = config.get("kvcm_rpc_address", "")
        instance = config["instance_id"]
        instance_group = config["instance_group"]
        block_size = config["block_size"]
        replicas = config.get("min_replica_count", 1)
        write_timeout = config.get("write_timeout_seconds", 30)
        commit_timeout = float(config.get("commit_timeout_s", 5))
        request_timeout = float(config.get("request_timeout_s", 5))
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("BTC PACE requires a KVCM checksum HTTP endpoint")
        if not isinstance(rpc_address, str):
            raise ValueError("BTC PACE metadata RPC address must be a string")
        if not all(isinstance(v, str) and v for v in (instance, instance_group)):
            raise ValueError("BTC PACE requires an instance ID and instance group")
        if any(
            type(v) is not int or v <= 0 for v in (block_size, replicas, write_timeout)
        ):
            raise ValueError(
                "BTC PACE requires positive sizes, replicas and write timeout"
            )
        if any(
            not math.isfinite(v) or v <= 0 for v in (commit_timeout, request_timeout)
        ):
            raise ValueError("BTC PACE requires finite, positive timeouts")

        self._specs = {group: tuple(specs) for group, specs in specs_by_group.items()}
        groups = [
            dict(id=str(group), specs=[dict(name=spec.name, size=spec.size, ranks=len(spec.rank_bytes)) for spec in specs])
            for group, specs in self._specs.items()
        ]

        deployment = dict(
            model_name="default",
            dtype="bytes",
            use_mla=False,
            tp_size=1,
            dp_size=1,
            pp_size=1,
            use_eagle_pop=config.get("use_eagle_pop", False),
        )
        deployment.update(config.get("model_deployment", {}))
        sdk_config = dict(
            thread_num=4,
            queue_size=1000,
            sdk_backend_configs=[],
            timeout_config={"get_timeout_ms": 5000, "put_timeout_ms": 10000},
        )
        sdk_config.update(config.get("sdk_config", {}))
        options = dict(
            instance_group=instance_group,
            instance_id=instance,
            block_size=block_size,
            sdk_config=sdk_config,
        )
        registration = dict(
            instance_group=instance_group,
            instance_id=instance,
            block_size=block_size,
            model_deployment=deployment,
            default_query_type="QT_PREFIX_MATCH_WITH_MAMBA",
        )
        native_config = dict(
            url=endpoint,
            rpc_address=rpc_address,
            request_timeout_ms=math.ceil(request_timeout * 1000),
            commit_timeout_ms=math.ceil(commit_timeout * 1000),
            write_timeout_seconds=write_timeout,
            min_replica_count=replicas,
            registration=registration,
            options=options,
            groups=groups,
        )
        self._lib = _library()
        self._handle = self._lib.btc_kvcm_create_metadata(_json(native_config))
        if not self._handle:
            raise RuntimeError(self._lib.btc_kvcm_last_error().decode(errors="replace"))

    def _call(self, op, **fields):
        return _invoke(
            self._lib, self._lib.btc_kvcm_metadata, self._handle, op, **fields
        )

    def connect(self):
        return tuple(self._call("connect"))

    def proofs(self, items):
        """Map ((group, hash), spec name) to an address and rank digests."""
        lines = [(group, _signed_key(key), spec.name) for (group, key), spec in items]
        proofs = self._call("proofs", items=lines)
        return {
            (items[index][0], items[index][1].name): (uri, digests)
            for index, uri, digests in proofs
        }

    def lookup(self, keys):
        return set(self.describe(keys))

    def describe(self, keys):
        """Capture the exact URIs and checksums found at match time."""
        keys = tuple(dict.fromkeys(keys))
        rows = [(group, _signed_key(key), key.hex()) for group, key in keys]
        descriptions = self._call("describe", rows=rows)
        return {keys[index]: descriptor.encode() for index, descriptor in descriptions}

    def write_group_via(self, block, write, *, expected_digests=None):
        group, key = block
        if not self._handle:
            raise RuntimeError("BTC KVCM handle is closed")
        encoded = error = None

        @_Payload
        def execute(data, output):
            nonlocal encoded, error
            try:
                request = json.loads(data)
                if request["op"] == "digest":
                    assert expected_digests is not None
                    result = expected_digests()
                else:
                    result = write(request["uris"])
                encoded = ctypes.create_string_buffer(_json(result))
                output[0] = ctypes.cast(encoded, ctypes.c_void_p)
                return 0
            except BaseException as exc:
                error = exc
                return -1

        status = self._lib.btc_kvcm_write_group(
            self._handle, group, _signed_key(key), expected_digests is not None, execute
        )
        if error is not None:
            raise error
        if status < 0:
            _raise_native_error(self._lib, status)
        return bool(status)

    def close(self):
        if self._handle:
            self._lib.btc_kvcm_destroy_metadata(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class PaceHostTransfer:
    """Shared KVCM SDK client borrowing one fd-backed BTC Host mapping."""

    def __init__(self, memory, memory_fd):
        self._handle = None
        self._closed = True
        if type(memory_fd) is not int or memory_fd < 0:
            raise ValueError("BTC PACE requires an open fd backing its Host mmap")
        self._memory = memoryview(memory).cast("B")
        if self._memory.readonly or self._memory.nbytes == 0:
            self._memory.release()
            raise ValueError("BTC PACE requires a writable contiguous Host mmap")
        try:
            self._base = ctypes.addressof(ctypes.c_char.from_buffer(self._memory))
            self._lib = _library()
            self._handle = self._lib.btc_kvcm_create_transfer(
                self._base,
                self._memory.nbytes,
                memory_fd,
            )
            if not self._handle:
                raise RuntimeError(
                    self._lib.btc_kvcm_last_error().decode(errors="replace")
                )
        except BaseException:
            self._memory.release()
            raise
        self._closed = False

    def _call(self, op, **fields):
        return _invoke(
            self._lib, self._lib.btc_kvcm_transfer, self._handle, op, **fields
        )

    def connect(self, storage_configs, options, self_location_spec_name):
        self._call(
            "connect",
            storage=storage_configs,
            options=options,
            name=self_location_spec_name,
        )

    def offset(self, view, size):
        row = view.cast("B")
        if row.readonly or row.nbytes < size:
            raise ValueError("BTC PACE needs a writable, complete Host row")
        offset = ctypes.addressof(ctypes.c_char.from_buffer(row)) - self._base
        if not 0 <= offset <= self._memory.nbytes - size:
            raise ValueError("BTC PACE Host span lies outside the registered mmap")
        return offset

    def read_spec(self, uri, spec, offset, digests):
        return self.read_many([(uri, spec, offset, digests)])

    def read_many(self, items):
        return self._call(
            "read",
            entries=[
                (uri, offset, spec.rank_bytes, digests)
                for uri, spec, offset, digests in items
            ],
        )

    def digest(self, spec, offset):
        return self._call("digest", rank_bytes=spec.rank_bytes, offset=offset)

    def write_spec(self, uri, spec, offset):
        return self._call("write", uri=uri, rank_bytes=spec.rank_bytes, offset=offset)

    def write_receipt(self, uri, spec, offset):
        return self._call("write_receipt", uri=uri, rank_bytes=spec.rank_bytes, offset=offset)

    def close(self):
        if not self._closed:
            self._lib.btc_kvcm_destroy_transfer(self._handle)
            self._handle = None
            self._memory.release()
            self._closed = True

    def __del__(self):
        self.close()


class PaceStorageBackend:
    """KVCM and PACE for an engine whose Host rows fit in one mapping."""

    def __init__(self, config, rank_bytes, ranks, *, memory, memory_fd):
        if any(type(v) is not int or v <= 0 for v in (rank_bytes, ranks)):
            raise ValueError("BTC PACE requires positive rank count and rank size")
        self._payload = rank_bytes * ranks
        self._specs = {group: tuple(specs) for group, specs in config["specs"].items()}
        for specs in self._specs.values():
            end = 0
            if not specs:
                raise ValueError("BTC PACE requires at least one spec per cache group")
            for spec in sorted(specs, key=lambda spec: spec.offset):
                if spec.offset < end or spec.offset + spec.size > self._payload:
                    raise ValueError(f"Invalid BTC PACE Host slice {spec}")
                end = spec.offset + spec.size
        if memory.nbytes < self._payload:
            raise ValueError("BTC PACE requires one complete Host row")
        deployment = {"tp_size": ranks, **config.get("model_deployment", {})}
        self._metadata = PaceMetadata(
            dict(config, model_deployment=deployment), self._specs
        )
        self._self_spec = next(iter(self._specs.values()))[0].name
        self._host = PaceHostTransfer(memory, memory_fd)
        self._connected = False

    def _connect(self):
        if not self._connected:
            storage, options = self._metadata.connect()
            self._host.connect(storage, options, self._self_spec)
            self._connected = True

    def lookup(self, keys):
        return self._metadata.lookup(keys)

    def describe(self, keys):
        return self._metadata.describe(keys)

    def read(self, group, key, dest):
        return self.read_many([(group, key, dest)])

    def read_many(self, items):
        return _read_current(self, items)

    def read_described(self, items):
        self._connect()
        reads = []
        for group, key, dest, descriptor in items:
            locations = _locations(group, key, descriptor)
            offset = self._host.offset(dest, self._payload)
            for spec in self._specs[group]:
                uri, digests = locations[spec.name]
                reads.append((uri, spec, offset + spec.offset, digests))
        return self._host.read_many(reads)

    def write(self, group, key, source):
        offset = self._host.offset(source, self._payload)
        self._connect()
        specs = self._specs[group]

        def save(uris):
            return {
                spec.name: self._host.write_spec(
                    uris[spec.name], spec, offset + spec.offset
                )
                for spec in specs
                if spec.name in uris
            }

        def digest():
            return {
                spec.name: self._host.digest(spec, offset + spec.offset)
                for spec in specs
            }

        return self._metadata.write_group_via(
            (group, key), save, expected_digests=digest
        )

    def close(self):
        try:
            self._host.close()
        finally:
            self._metadata.close()

_quarantined = []


class KVCMWorkerRegistration:
    def __init__(self, rank, slot_bounds, retain_mapping, memory, fd):
        self._slot_bounds = slot_bounds
        self._rank = rank
        self._instance = None
        self._generations = {}
        self._retain_mapping = retain_mapping
        self._transfer = PaceHostTransfer(memory, fd)
        self._specs = {}
        self.safe_to_unmap = True

    def _connect(self, command):
        specs = {}
        for group, name, offset, sizes in command["specs"]:
            spec = PaceSpec(name, offset, tuple(sizes))
            _, end = self._slot_bounds(group, 0)
            if offset + spec.size > end or (group, name) in specs:
                raise ValueError("KVCM location exceeds or duplicates a registered Host slice")
            specs[group, name] = spec
        if not specs:
            raise ValueError("KVCM worker has no registered payload")
        self._transfer.connect(command["storage_configs"], command["options"], next(iter(specs.values())).name)
        self._specs = specs

    def _span(self, group, slot, name):
        spec = self._specs[group, name]
        begin, _ = self._slot_bounds(group, slot)
        return spec, begin + spec.offset

    def _resolve(self, group, page, name):
        pool, slot, generation, hold = page
        if pool != (1 << 64) - 1 or generation <= 0 or hold != 0:
            raise ValueError("Invalid KVCM Host page identity")
        if generation < self._generations.get(slot, 0):
            raise ValueError("KVCM command refers to a retired Host page")
        result = self._span(group, slot, name)
        self._generations[slot] = generation
        return result

    def _payload(self, command, reply):
        entries = [(uri, *self._resolve(group, page, name), digest)
                   for group, page, name, uri, digest in command["entries"]]
        if command["op"] == "transfer_read":
            reply["failed"] = not self._transfer.read_many(entries)
        else:
            written = {}
            for uri, spec, offset, _ in entries:
                if time() >= command["admit_until"]:
                    return reply
                value = self._transfer.write_receipt(uri, spec, offset)
                if value is None:
                    return reply
                written[spec.name] = value
            reply.update(failed=False, written=written)
        return reply

    def execute(self, command):
        try:
            op = command["op"]
            if op == "connect":
                self._connect(command)
                return {"failed": False}
            if op == "instance":
                self._instance = command["instance"]
                self._generations.clear()
                return {"failed": False}
            if op in ("transfer_read", "transfer_write", "source_digest"):
                instance, _ = command["id"]
                reply = dict(id=command["id"], rank=self._rank, failed=True, safe=True)
                if instance != self._instance or time() >= command["admit_until"]:
                    return reply
                try:
                    if op == "source_digest":
                        digests = {name: self._transfer.digest(*self._resolve(group, page, name))
                                   for group, page, name in command["entries"]}
                        return dict(reply, failed=False, digests=digests)
                    return self._payload(command, reply)
                except ValueError:
                    return reply
            raise ValueError(f"Unknown KVCM payload operation {op!r}")
        except PaceBufferOwnershipUnknown:
            self.safe_to_unmap = False
            raise

    def close(self):
        if self._transfer is None:
            return
        if self.safe_to_unmap:
            self._transfer.close()
        else:
            _quarantined.append((self._retain_mapping(), self._transfer))
        self._transfer = None


def shard_spec(group: int, rank: int, size: int) -> PaceSpec:
    return PaceSpec(f"G{group}.R{rank}", 0, (size,))


class KVCMStorageBackend:
    def __init__(self, config, *, client_factory):
        self._config = dict(config)
        self._client_factory = client_factory

    def register_worker(self, rank, slot_bounds, retain_mapping, memory, fd):
        return KVCMWorkerRegistration(rank, slot_bounds, retain_mapping, memory, fd)

    def open_whole_rows(self, *, rank_bytes, num_ranks, capacity, checkpoints, block_size, endpoint):
        rank_bytes = (rank_bytes,) * num_ranks
        specs = self._config.get("specs")
        if specs is None:
            specs = {g: (PaceSpec(f"{'L' if cp else 'F'}{g}", 0, rank_bytes),)
                     for g, cp in enumerate(checkpoints)}
        if set(specs) != set(range(len(checkpoints))):
            raise ValueError("BTC PACE requires specs for every cache group")
        for locations in specs.values():
            end = 0
            if not locations:
                raise ValueError("BTC PACE requires a nonempty group")
            for spec in sorted(locations, key=lambda spec: spec.offset):
                if spec.offset < end or spec.offset + spec.size > sum(rank_bytes):
                    raise ValueError(f"Invalid BTC PACE Host slice {spec}")
                end = spec.offset + spec.size
        deployment = {"tp_size": num_ranks, **self._config.get("model_deployment", {})}
        config = dict(self._config, block_size=block_size, model_deployment=deployment, use_eagle_pop=False)
        owners = {group: {0: tuple(parts)} for group, parts in specs.items()}
        return self._open(config, owners, {0: endpoint}, capacity, verify_existing=True)

    def open_sharded(self, group_bytes_by_rank, endpoints, capacity, *, fingerprint, block_size,
                     model_name, dtype, tp_size, pp_size):
        deployment = dict(model_name=model_name, dtype=dtype, tp_size=tp_size, dp_size=1, pp_size=pp_size)
        deployment.update(self._config.get("model_deployment", {}))
        config = dict(self._config, block_size=block_size, use_eagle_pop=False, model_deployment=deployment,
                      instance_id=f"{self._config['instance_id']}.btc1.{fingerprint}")
        owners = {
            group: {rank: (shard_spec(group, rank, size),)
                    for rank, size in enumerate(sizes) if size}
            for group, sizes in enumerate(group_bytes_by_rank)
        }
        return self._open(config, owners, endpoints, capacity, verify_existing=False)

    def _open(self, config, owners, endpoints, capacity, *, verify_existing):
        clients = {rank: self._client_factory(endpoints[rank], rank)
                   for rank in sorted({r for ranks in owners.values() for r in ranks})}
        driver = _KVCMDriver(config, owners, clients, capacity, verify_existing=verify_existing)
        try:
            driver._bind_driver(config)
        except BaseException:
            driver.close()
            raise
        return driver


class _KVCMDriver:

    def __init__(self, config, owners, clients, capacity, *, verify_existing):
        self.capacity = capacity
        self._owners = owners
        self._verify_existing = verify_existing
        config = dict(config)
        self._timeout = float(config.get("worker_timeout_s", 60 if verify_existing else 30))
        write_timeout = config.setdefault("write_timeout_seconds", 30 if verify_existing else 60)
        request_timeout = float(config.get("request_timeout_s", 5))
        sdk_put_ms = config.get("sdk_config", {}).get("timeout_config", {}).get("put_timeout_ms", 10000)
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("BTC PACE worker_timeout_s must be finite and positive")
        if (type(write_timeout) is not int or write_timeout <= 0 or type(sdk_put_ms) is not int or sdk_put_ms <= 0
                or not math.isfinite(request_timeout) or request_timeout <= 0):
            raise ValueError("Invalid KVCM write lease or SDK timeout")
        if verify_existing:
            # A whole-row deployment can have a short legacy lease. Reserve
            # time for the SDK put, including on SDKs without per-call deadlines.
            put = sdk_put_ms if sdk_put_ms < write_timeout * 1000 else write_timeout * 500
            if put != sdk_put_ms:
                sdk_config = dict(config.get("sdk_config", {}))
                sdk_config["timeout_config"] = {"get_timeout_ms": 5000, **sdk_config.get("timeout_config", {}),
                                                "put_timeout_ms": put}
                config["sdk_config"] = sdk_config
            self._admit_budget = write_timeout - put / 1000
        else:
            self._admit_budget = write_timeout - request_timeout - sdk_put_ms / 1000
            if self._admit_budget <= self._timeout:
                raise ValueError("BTC PACE write lease must outlive RPC and SDK write timeouts")
        self._rank_specs = defaultdict(list)
        for group, ranks in owners.items():
            for rank, specs in ranks.items():
                for spec in specs:
                    self._rank_specs[rank].append((group, spec.name, spec.offset, spec.rank_bytes))
        specifications = {
            group: tuple(spec for parts in ranks.values() for spec in parts)
            for group, ranks in owners.items()
        }
        self._clients = clients
        self._loop = asyncio.new_event_loop()
        try:
            self._metadata = PaceMetadata(config, specifications)
            try:
                self._thread = Thread(target=self._loop.run_forever, name="btc-storage-ranks", daemon=True)
                self._thread.start()
            except BaseException:
                self._metadata.close()
                raise
        except BaseException:
            self._loop.close()
            raise
        self._recoveries = set()
        self._instance = None
        self._driver = None
        self._connected = False

    def _bind_driver(self, config):
        from block_tree_cache import StorageDriverV1

        timeout = float(config.get("lookup_timeout_s", 5))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("lookup_timeout_s must be finite and positive")
        self.driver = StorageDriverV1()
        self._callback = _Payload(self._deliver_native)
        layout = dict(verify_existing=self._verify_existing,
                      specs=[(group, rank, spec.name) for group, ranks in self._owners.items()
                             for rank, specs in ranks.items() for spec in specs],
                      budget_ms=math.ceil(self._timeout * 1000),
                      write_budget_ms=math.ceil(min(self._timeout, self._admit_budget) * 1000),
                      lookup_timeout_ms=math.ceil(timeout * 1000))
        self._driver = self._metadata._lib.btc_kvcm_bind_driver(
            self._metadata._handle, _json(layout), self._callback, ctypes.byref(self.driver))
        if not self._driver:
            _raise_native_error(self._metadata._lib, -1)

    def _deliver_native(self, data, output):
        try:
            self._reply_buffer = ctypes.create_string_buffer(_json(self.deliver(json.loads(data))))
            output[0] = ctypes.cast(self._reply_buffer, ctypes.c_void_p)
            return 0
        except BaseException:
            return -1

    def deliver(self, work):
        limit = time() + work["budget_ms"] / 1000
        try:
            self._connect()
            instance = work["id"][0]
            if instance != self._instance:
                results = self._call({rank: dict(op="instance", instance=instance) for rank in self._clients})
                if any(result["failed"] for result in results):
                    raise RuntimeError("Storage owner refused the new cache instance")
                self._instance = instance
        except Exception:
            # Registration cannot touch a page from this payload.
            return [dict(id=work["id"], rank=rank, failed=True, safe=True) for rank, _ in work["ranks"]]
        async def dispatch():
            async def send(rank, entries):
                action = work["op"]
                command = dict(op=action if action == "source_digest" else "transfer_" + action, id=work["id"],
                               entries=entries, admit_until=limit)
                try:
                    reply = await self._clients[rank].submit(command, self._timeout)
                    if reply.get("not_sent"):
                        return dict(id=work["id"], rank=rank, failed=True, safe=True)
                    if reply.get("id") != work["id"] or reply.get("rank") != rank:
                        raise ValueError("Worker receipt does not match its command")
                    return reply
                except Exception:
                    return dict(id=work["id"], rank=rank, failed=True, safe=False)
            replies = await asyncio.gather(*(send(rank, entries) for rank, entries in work["ranks"]))
            unknown = [reply["rank"] for reply in replies if not reply["safe"]]
            if unknown:
                recovery = asyncio.create_task(self._recover(work["parent"], work["id"], unknown))
                self._recoveries.add(recovery)
                recovery.add_done_callback(self._recoveries.discard)
            return replies

        return self._run(dispatch())

    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    async def _recover(self, parent, command, ranks):
        async def recover_rank(rank):
            delay = 0.1
            while True:
                try:
                    return await self._clients[rank].recover(command, self._timeout)
                except (TimeoutError, OSError, asyncio.IncompleteReadError):
                    await asyncio.sleep(delay)
                    delay = min(5.0, 2 * delay)
        if all(await asyncio.gather(*(recover_rank(rank) for rank in ranks))):
            await asyncio.to_thread(self.buffers_released, *parent)

    def _call(self, commands):
        async def fanout():
            return await asyncio.gather(
                *(self._clients[rank].submit(command, self._timeout) for rank, command in commands.items()),
                return_exceptions=True,
            )

        results = self._run(fanout())
        for rank, result in zip(commands, results, strict=True):
            if isinstance(result, BaseException):
                raise BtcHostOwnershipUnknown(f"Lost BTC PACE receipt from rank {rank}") from result
        return results

    def _connect(self):
        if not self._connected:
            storage, options = self._metadata.connect()
            results = self._call({
                rank: dict(op="connect", storage_configs=storage, options=options, specs=specs)
                for rank, specs in self._rank_specs.items()
            })
            if any(result["failed"] for result in results):
                raise RuntimeError("A BTC worker did not register its PACE Host mapping")
            self._connected = True

    def close(self):
        if self._loop.is_closed():
            return

        async def close_clients():
            for task in self._recoveries:
                task.cancel()
            await asyncio.gather(*self._recoveries, return_exceptions=True)
            await asyncio.gather(*(client.close() for client in self._clients.values()))

        try:
            self._run(close_clients())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()
            if self._driver:
                self._metadata._lib.btc_kvcm_destroy_driver(self._driver)
                self._driver = None
            self._metadata.close()
