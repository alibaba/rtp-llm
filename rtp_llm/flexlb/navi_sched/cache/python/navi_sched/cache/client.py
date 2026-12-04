"""Python control API; data integrity and graph execution remain native."""

from dataclasses import dataclass
import copy
import json
import random
import time
import uuid

from . import _navi_sched_cache_core as core
from .config import NaviSchedCacheClientConfig, runtime_config
from .discovery import vip_bootstrap_log_stats


@dataclass(frozen=True)
class NaviSchedCacheFileInfo:
    file_path: str
    generation: str
    size_bytes: int
    chunk_count: int


@dataclass
class _Position:
    generation: str
    last_hash: str
    count: int
    length: int


class NaviSchedCacheClient:
    """Caller-serialized client. Separate instances can run concurrently.

    append accepts bytes; get returns only a verified contiguous byte prefix.
    Model checkpoint framing is owned by the video-generation adapter.
    """

    def __init__(self, config: NaviSchedCacheClientConfig | None = None):
        config = copy.deepcopy(config if config is not None else NaviSchedCacheClientConfig.from_env())
        config.validate()
        self._config = config
        self._runtime = core._Runtime()
        self._runtime.start("navi_sched_cache_client", "navi_sched.cache.client",
                            runtime_config(config), 0)
        self._report_client_operation = self._best_effort(self._runtime.report_client_operation)
        self._report_client_keys = self._best_effort(self._runtime.report_client_keys)
        self._report_client_read_success = self._best_effort(self._runtime.report_client_read_success)
        self._written_keys = {}
        self._written_bytes = 0
        self._positions = {}
        self._pending = {}
        self._placement_nodes = {}
        self._file_bindings = {}
        self._root_groups = {}
        self._file_written = {}
        self._random = random.SystemRandom()
        self._attempt = uuid.uuid4().hex
        self._closed = False
        self._runtime.nodes(config.server_biz)
        self._report_client_keys(0, 0, 0, False)

    @staticmethod
    def _best_effort(report):
        def wrapped(*values):
            try:
                report(*values)
            except Exception:
                # Telemetry must not change append acknowledgements or verified reads.
                pass
        return wrapped

    @staticmethod
    def _root_key(root):
        root = core.NaviSchedCacheKey(root)
        if getattr(root, "file_path", ""):
            raise ValueError("file operations require a root key without file_path")
        return root

    @staticmethod
    def _file_path(path):
        if not isinstance(path, str) or not path or path.startswith("/") or any(
                part in ("", ".", "..") for part in path.split("/")):
            raise ValueError("file_path must be a normalized relative path")
        return path

    def _root_request(self, action, root, generation=""):
        request = self._request(action, root.hash())
        request.version = 3
        request.parent_hash = root.hash()
        request.group_generation = generation
        return request

    def _directory(self, root):
        root = self._root_key(root)
        nodes = self._nodes()
        deadline = time.monotonic() + self._config.timeout_ms / 1000
        replies = self._call(nodes, [self._root_request(core._Action.LIST_FILES, root) for _ in nodes], deadline)
        if any(reply is None or reply.status != 0 or reply.key_hash != root.hash() for reply in replies):
            raise ConnectionError("file directory incomplete")
        grouped, witnesses = {}, []
        for node, reply in zip(nodes, replies):
            if reply.generation:
                witnesses.append((node, reply.generation))
            for info in reply.files:
                path = self._file_path(info.file_path)
                if info.key_hash != core._file_key_hash(root.hash(), path) or not info.generation:
                    raise ConnectionError("file directory contains an invalid identity")
                old = grouped.setdefault(info.generation, {}).get(path)
                grouped[info.generation][path] = NaviSchedCacheFileInfo(
                    path, info.generation, max(old.size_bytes if old else 0, info.total_bytes),
                    max(old.chunk_count if old else 0, info.chunk_count))
        deleted = {generation for _, generation in witnesses}
        for generation in set(grouped) - deleted:
            if not witnesses:
                break
            checks = [self._root_request(core._Action.LIST_FILES, root, generation) for _ in witnesses]
            for request in checks:
                request.record_id = "check_generation"
            answers = self._call([node for node, _ in witnesses], checks, deadline)
            if any(reply is None or reply.status != 0 or reply.generation != generation
                   or reply.record_id != "not_deleted" for reply in answers):
                deleted.add(generation)
        return {generation: files for generation, files in grouped.items() if generation not in deleted}

    def _file_info(self, root, path, generation):
        leaf = core.NaviSchedCacheKey(root)
        leaf.file_path = path
        self._file_bindings[leaf.hash()] = (root, path, generation)
        replicas = self._listed_replicas(leaf.hash(), self._nodes(),
                                         time.monotonic() + self._config.timeout_ms / 1000)
        position = self._metadata_position(leaf.hash(), replicas)
        return (NaviSchedCacheFileInfo(path, position.generation, position.length, position.count)
                if position is not None else None)

    @staticmethod
    def _metadata_position(key_hash, replicas):
        """Select the same chain tip as PrefixCollector, without reading payload.

        LIST has checked live ownership/presence on each reporting node. This
        chooses a position only, never certifies or returns any payload bytes.
        """
        reachable = {}
        best = None
        for copies in sorted(replicas.values(), key=lambda values: values[0][1].index):
            chunk = copies[0][1]
            if chunk.index == 0:
                valid = chunk.offset == 0 and chunk.previous_hash == core._prefix_root(key_hash, chunk.generation)
            else:
                parent = reachable.get(chunk.previous_hash)
                valid = (parent is not None and parent.generation == chunk.generation and parent.index + 1 == chunk.index
                         and parent.offset + parent.length == chunk.offset)
            if valid:
                reachable[chunk.chain_hash] = chunk
                # Match common/Prefix.cpp exactly: longest end offset, then
                # lexicographically smallest tip hash (not largest index/hash).
                if (best is None or chunk.offset + chunk.length > best.offset + best.length
                        or (chunk.offset + chunk.length == best.offset + best.length
                            and chunk.chain_hash < best.chain_hash)):
                    best = chunk
        return (_Position(best.generation, best.chain_hash, best.index + 1, best.offset + best.length)
                if best is not None else None)

    def _prime_append_position(self, key):
        key = core.NaviSchedCacheKey(key)
        key_hash = key.hash()
        # Lost ACK retry owns immutable operation IDs and the original tip.
        # A metadata refresh must not advance it or discard that pending write.
        if key_hash in self._pending:
            return self._positions.get(key_hash)
        replicas = self._listed_replicas(key_hash, self._nodes(),
                                        time.monotonic() + self._config.timeout_ms / 3000)
        position = self._metadata_position(key_hash, replicas)
        if position is None:
            self._positions.pop(key_hash, None)
            return None
        self._positions[key_hash] = position
        binding = self._file_bindings.get(key_hash)
        if binding is not None:
            root, path, _ = binding
            self._file_bindings[key_hash] = (root, path, position.generation)
            self._root_groups.setdefault(root.hash(), {})[path] = position.generation
        return position

    def list_files(self, root):
        root = self._root_key(root)
        candidates = {}
        for generation, files in self._directory(root).items():
            for path in files:
                info = self._file_info(root, path, generation)
                old = candidates.get(path)
                if info is not None and (old is None or (info.size_bytes, info.generation) > (old.size_bytes, old.generation)):
                    candidates[path] = info
        self._root_groups[root.hash()] = {path: info.generation for path, info in candidates.items()}
        return [candidates[path] for path in sorted(candidates)]

    def get_files(self, root):
        """Return all listed file prefixes, or raise if a listed file is unavailable.

        This is a caller-serialized directory snapshot, not a concurrent-writer transaction.
        """
        root = self._root_key(root)
        observed = {path for files in self._directory(root).values() for path in files}
        infos = {info.file_path: info for info in self.list_files(root)}
        if observed != set(infos):
            raise ConnectionError("a listed file has no verified contiguous prefix")
        result = {}
        for path, info in infos.items():
            value = self.get_file(root, path)
            leaf_hash = core._file_key_hash(root.hash(), path)
            position = self._positions.get(leaf_hash)
            if value is None or len(value) < info.size_bytes or position.generation != info.generation:
                raise ConnectionError("file changed or became unavailable during root read")
            result[path] = value
        return result

    def _prepare_file(self, root, path, *, create=False):
        root, path = self._root_key(root), self._file_path(path)
        groups = self._root_groups.setdefault(root.hash(), {})
        group = groups.get(path, "") if create else ""
        leaf = core.NaviSchedCacheKey(root)
        leaf.file_path = path
        self._file_bindings[leaf.hash()] = (root, path, group)
        if create and (not group or leaf.hash() not in self._positions
                       or self._positions[leaf.hash()].generation != group):
            self._file_bindings[leaf.hash()] = (root, path, "")
            self._prime_append_position(leaf)
            position = self._positions.get(leaf.hash())
            group = position.generation if position else uuid.uuid4().hex
            groups[path] = group
            self._file_bindings[leaf.hash()] = (root, path, group)
            if position is None:
                self._positions[leaf.hash()] = _Position(group, core._prefix_root(leaf.hash(), group), 0, 0)
        return leaf

    def get_file(self, root, path):
        begin, status, size = time.monotonic(), 100, 0
        try:
            leaf = self._prepare_file(root, path)
            value = self._get(leaf, report_success=True) if leaf is not None else None
            status, size = (0, len(value)) if value is not None else (1, 0)
            return value
        finally:
            self._report_operation(2, status, size, begin)

    def head_file(self, root, path):
        root, path = self._root_key(root), self._file_path(path)
        return self._file_info(root, path, "")

    def append_file(self, root, path, data):
        if not isinstance(data, bytes) or not data:
            raise ValueError("append_file requires nonempty bytes")
        begin = time.monotonic()
        try:
            blocks = tuple(data[offset:offset + self._config.block_bytes]
                           for offset in range(0, len(data), self._config.block_bytes))
        except Exception:
            self._report_operation(0, 100, 0, begin)
            raise
        return self._append_file_blocks(root, path, blocks, _begin=begin)

    def _append_file_blocks(self, root, path, blocks, *, _begin=None):
        begin = time.monotonic() if _begin is None else _begin
        root, path = self._root_key(root), self._file_path(path)
        blocks = tuple(blocks)
        if not blocks or any(not isinstance(block, bytes) or not block
                             or len(block) > self._config.block_bytes for block in blocks):
            raise ValueError("file blocks must be nonempty bytes within block_bytes")
        status, size = 100, 0
        try:
            leaf = self._prepare_file(root, path, create=True)
            total = self._append_payloads_impl(leaf, blocks, blocks)
            old_group, old_size = self._written_keys.get(root.hash(), (None, 0))
            group = self._file_bindings[leaf.hash()][2]
            self._file_written[leaf.hash()] = (root.hash(), group, total)
            root_size = sum(length for parent, generation, length in self._file_written.values()
                            if parent == root.hash())
            self._written_keys[root.hash()] = (old_group or group, root_size)
            self._written_bytes += root_size - old_size
            self._report_client_keys(len(self._written_keys), self._written_bytes, root_size, old_group is None)
            status, size = 0, sum(map(len, blocks))
            return total
        finally:
            self._report_operation(0, status, size, begin)

    def delete_files(self, root, paths=None):
        root = self._root_key(root)
        begin, status, deleted = time.monotonic(), 100, 0
        try:
            groups = self._directory(root)
            selected = None if paths is None else {self._file_path(path) for path in paths}
            if selected is None:
                generations = set(groups) | set(self._root_groups.get(root.hash(), {}).values()) | {group for parent, _, group in self._file_bindings.values()
                                             if parent.hash() == root.hash() and group}
                if generations:
                    nodes = self._nodes()
                    requests = [self._root_request(core._Action.DELETE_FILES, root) for _ in nodes]
                    for request in requests:
                        request.data = json.dumps(sorted(generations), separators=(",", ":")).encode()
                    replies = self._call(nodes, requests, time.monotonic() + self._config.timeout_ms / 1000)
                    if any(reply is None or reply.status != 0 or reply.key_hash != root.hash() for reply in replies):
                        raise ConnectionError("root file deletion incomplete")
                deleted = len({path for files in groups.values() for path in files})
                self._root_groups.pop(root.hash(), None)
            else:
                root_files = self._root_groups.setdefault(root.hash(), {})
                targets = {(generation, path) for generation, files in groups.items() for path in selected & files.keys()}
                targets.update((group, path) for path, group in root_files.items() if path in selected and group)
                targets.update((group, path) for parent, path, group in self._file_bindings.values()
                               if parent.hash() == root.hash() and path in selected and group)
                for generation, path in sorted(targets):
                    root_files[path] = generation
                    leaf = core.NaviSchedCacheKey(root)
                    leaf.file_path = path
                    self._file_bindings[leaf.hash()] = (root, path, generation)
                    nodes = self._nodes()
                    requests = [self._request(core._Action.DELETE_GENERATION, leaf.hash(), generation) for _ in nodes]
                    replies = self._call(nodes, requests, time.monotonic() + self._config.timeout_ms / 1000)
                    if any(reply is None or reply.status != 0 for reply in replies):
                        raise ConnectionError("file deletion incomplete")
                    self._file_written.pop(leaf.hash(), None)
                    deleted += 1
                deleted = len({path for _, path in targets})
                for path in selected:
                    root_files.pop(path, None)
            for key_hash, binding in list(self._file_bindings.items()):
                if binding[0].hash() == root.hash() and (selected is None or binding[1] in selected):
                    self._positions.pop(key_hash, None)
                    self._pending.pop(key_hash, None)
                    self._placement_nodes.pop(key_hash, None)
                    self._file_bindings.pop(key_hash, None)
                    self._file_written.pop(key_hash, None)
            old = self._written_keys.pop(root.hash(), None)
            old_size = old[1] if old else 0
            remaining = sum(length for parent, _, length in self._file_written.values() if parent == root.hash())
            self._written_bytes += remaining - old_size
            if remaining:
                self._written_keys[root.hash()] = (old[0], remaining)
            self._report_client_keys(len(self._written_keys), self._written_bytes, 0, False)
            if selected is None:
                self._placement_nodes.pop(root.hash(), None)
            status = 0 if deleted else 1
            return deleted
        finally:
            self._report_operation(3, status, 0, begin)

    def _nodes(self):
        if self._closed:
            raise RuntimeError("cache client is closed")
        nodes = self._runtime.nodes(self._config.server_biz)
        if not nodes and self._config.vip_domain and self._config.discovery_timeout_ms:
            nodes = self._runtime.wait_nodes(self._config.server_biz, self._config.discovery_timeout_ms)
        # Stable ordering within this snapshot; no dependence on callback order.
        nodes.sort(key=lambda node: (node.host, node.port))
        if not nodes:
            error = ConnectionError("GIG has no cache nodes")
            if self._config.vip_domain:
                try:
                    error.cache_diagnostics = self._runtime.discovery_stats(
                        self._config.vip_domain, self._config.jmenv_domain)
                    if error.cache_diagnostics.get("registry_ok") == 0:
                        error.cache_diagnostics.update(vip_bootstrap_log_stats(self._config.jmenv_domain))
                except Exception:
                    # A diagnostic failure must preserve the original read failure.
                    pass
            raise error
        return nodes

    def _call(self, nodes, requests, deadline):
        replies = []
        # Submit every catalog query before waiting: one stalled batch must not
        # prevent discovery of healthy replicas later in the node snapshot.
        catalog = nodes and requests and all(r.action in (core._Action.LIST, getattr(core._Action, "LIST_FILES", core._Action.LIST)) for r in requests)
        fanout = len(nodes) if catalog else self._config.max_fanout
        for begin in range(0, len(nodes), fanout):
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                replies.extend([None] * (len(nodes) - begin))
                break
            end = begin + fanout
            replies.extend(self._runtime.call(nodes[begin:end], requests[begin:end], remaining))
        return replies

    def _request(self, action, key_hash, generation=""):
        request = core._Operation()
        request.action = action
        request.key_hash = key_hash
        request.generation = generation
        binding = self._file_bindings.get(key_hash)
        if binding is not None:
            root, path, group = binding
            request.version = 3
            request.parent_hash, request.file_path, request.group_generation = root.hash(), path, group or generation
        return request

    def _report_operation(self, action, status, size, begin):
        reporter = getattr(self, "_report_client_operation", None)
        if reporter is not None:
            reporter(action, status, size, (time.monotonic() - begin) * 1000)

    def get(self, key):
        begin, status, size = time.monotonic(), 100, 0
        try:
            key = self._root_key(key)
            data = self._get(key, report_success=True)
            status = 0 if data is not None else 1
            size = len(data) if data is not None else 0
            return data
        finally:
            self._report_operation(2, status, size, begin)

    def _listed_replicas(self, key_hash, nodes, metadata_deadline):
        requests = [self._request(core._Action.LIST, key_hash) for _ in nodes]
        listings = self._call(nodes, requests, metadata_deadline)
        if not any(reply is not None and reply.status == 0 for reply in listings):
            raise ConnectionError("all cache metadata queries failed")
        replicas, seen = {}, set()
        deletion_nodes = []
        for node, reply in zip(nodes, listings):
            if reply is None or reply.status != 0 or reply.key_hash != key_hash:
                continue
            if reply.generation:
                deletion_nodes.append((node, reply.generation))
            for chunk in reply.chunks:
                binding = self._file_bindings.get(key_hash)
                if chunk.key_hash != key_hash or binding is not None and binding[2] and chunk.generation != binding[2]:
                    continue
                try:
                    if chunk.chain_hash != chunk.calculate_hash():
                        continue
                except (ValueError, RuntimeError):
                    continue
                identity = (chunk.generation, chunk.chain_hash)
                endpoint = (node.host, node.port)
                if (*identity, *endpoint) not in seen:
                    seen.add((*identity, *endpoint))
                    replicas.setdefault(identity, []).append((node, chunk))
        if deletion_nodes and replicas:
            candidates = {generation for generation, _ in replicas}
            deleted = {generation for _, generation in deletion_nodes}
            # Usually the latest marker directly names the stale generation.
            # Reused keys can have older markers. Query only the nodes that reported deletion history.
            witnesses = [node for node, _ in deletion_nodes]
            for generation in candidates - deleted:
                checks = [self._request(core._Action.LIST, key_hash, generation) for _ in witnesses]
                for check in checks:
                    check.record_id = "check_generation"
                answers = self._call(witnesses, checks, metadata_deadline)
                if any(answer is None or answer.status != 0 or answer.key_hash != key_hash
                       or answer.generation != generation or answer.record_id != "not_deleted"
                       for answer in answers):
                    deleted.add(generation)
            replicas = {identity: copies for identity, copies in replicas.items() if identity[0] not in deleted}
        return replicas

    def _get(self, key, *, report_success=False):
        key = core.NaviSchedCacheKey(key)
        key_hash = key.hash()
        nodes = self._nodes()
        deadline = time.monotonic() + self._config.timeout_ms / 1000
        metadata_deadline = min(deadline, time.monotonic() + self._config.timeout_ms / 3000)
        replicas = self._listed_replicas(key_hash, nodes, metadata_deadline)
        pending = list(replicas.values())
        collector = core._PrefixCollector(key)
        assigned = {(node.host, node.port): 0 for node in nodes}
        while pending and time.monotonic() < deadline:
            # Leave time for remaining replicas if a selected endpoint stalls.
            attempts = max(len(candidates) for candidates in pending)
            now = time.monotonic()
            attempt_deadline = now + (deadline - now) / attempts
            fetch_nodes, fetch_requests = [], []
            for candidates in pending:
                chosen = min(range(len(candidates)), key=lambda index: (
                    assigned[(candidates[index][0].host, candidates[index][0].port)],
                    candidates[index][0].host, candidates[index][0].port))
                node, chunk = candidates.pop(chosen)
                assigned[(node.host, node.port)] += chunk.length
                request = self._request(core._Action.GET, key_hash, chunk.generation)
                request.record_id, request.chunk = chunk.chain_hash, chunk
                fetch_nodes.append(node)
                fetch_requests.append(request)
            fetched = self._call(fetch_nodes, fetch_requests, attempt_deadline)
            pending = [candidates for candidates, request, reply in zip(pending, fetch_requests, fetched)
                       if not collector.add_reply(request, reply) and candidates]
        # Freeze the key at entry through canonical native encoding/hash. The
        # current synchronous API requires caller serialization of mutable keys.
        prefix = collector.finish()
        data = prefix.data if prefix.chunk_count else None
        if data is not None and report_success:
            self._report_client_read_success(prefix.chunk_count, len(data))
        # Observing stored data must not discard an operation whose ACK was
        # lost. Its original identity is still needed for an identical retry.
        if key_hash in self._pending:
            return data
        if not prefix.chunk_count:
            self._positions.pop(key_hash, None)
            return None
        self._positions[key_hash] = _Position(prefix.generation, prefix.last_hash,
                                              prefix.chunk_count, len(data))
        binding = self._file_bindings.get(key_hash)
        if binding is not None:
            root, path, _ = binding
            self._file_bindings[key_hash] = (root, path, prefix.generation)
            self._root_groups.setdefault(root.hash(), {})[path] = prefix.generation
        return data

    def append(self, key, data):
        if not isinstance(data, bytes) or not data:
            raise ValueError("append requires nonempty bytes")
        payloads = (data[begin:begin + self._config.block_bytes]
                    for begin in range(0, len(data), self._config.block_bytes))
        return self._append_payloads(key, data, payloads)

    def _append_blocks(self, key, blocks):
        blocks = tuple(blocks)
        if not blocks or any(not isinstance(block, bytes) or not block
                             or len(block) > self._config.block_bytes for block in blocks):
            raise ValueError("append blocks must be nonempty bytes within block_bytes")
        return self._append_payloads(key, blocks, blocks)

    def _write_nodes(self, key_hash, nodes):
        limit = self._config.max_nodes_per_key
        if not limit or len(nodes) <= limit:
            return nodes
        placement_hash = self._file_bindings[key_hash][0].hash() if key_hash in self._file_bindings else key_hash
        preferred = self._placement_nodes.get(placement_hash, set())
        candidates = list(nodes)
        self._random.shuffle(candidates)
        # Capacity is the primary criterion; retain prior placements only on
        # exact ties. Unknown capacity ranks after every reported value.
        candidates.sort(key=lambda node: (
            -getattr(node, "available_bytes", -1),
            (node.host, node.port) not in preferred))
        selected = candidates[:limit]
        self._placement_nodes[placement_hash] = {(node.host, node.port) for node in selected}
        return sorted(selected, key=lambda node: (node.host, node.port))

    def _reserve_and_write(self, targets, requests, all_nodes, deadline):
        results = [None] * len(requests)
        tried = {}
        for node, request in zip(targets, requests):
            tried.setdefault(request.chunk.chain_hash, set()).add((node.host, node.port))

        def reserve(indices, nodes):
            reservations = []
            for index, node in zip(indices, nodes):
                source = requests[index]
                reservation = self._request(core._Action.RESERVE, source.key_hash, source.generation)
                reservation.chunk, reservation.record_id = source.chunk, source.record_id
                reservations.append(reservation)
                targets[index] = node
            for index, reply in zip(indices, self._call(nodes, reservations, deadline)):
                results[index] = reply

        # Pin the entire append's capacity before sending any payload. Reserving
        # and writing one block at a time could evict this append's own prefix.
        for begin in range(0, len(requests), self._config.max_fanout):
            indices = list(range(begin, min(begin + self._config.max_fanout, len(requests))))
            reserve(indices, targets[begin:begin + len(indices)])
            while True:
                overflow, replacements = [], []
                for index in indices:
                    reply = results[index]
                    if reply is None or reply.status != core._STATUS_FULL:
                        continue
                    seen = tried[requests[index].chunk.chain_hash]
                    candidates = [node for node in all_nodes if (node.host, node.port) not in seen]
                    if candidates:
                        self._random.shuffle(candidates)
                        node = max(candidates, key=lambda candidate: getattr(candidate, "available_bytes", -1))
                        seen.add((node.host, node.port))
                        overflow.append(index)
                        replacements.append(node)
                if not overflow or time.monotonic() >= deadline:
                    break
                reserve(overflow, replacements)
            if any(results[index] is None or results[index].status != 0 for index in indices):
                return results
        # Results must contain write acknowledgements, never reservation ACKs.
        results = self._call(targets, requests, deadline)
        return results

    def _append_payloads(self, key, data, payloads):
        begin, status, size = time.monotonic(), 100, 0
        try:
            key = self._root_key(key)
            total = self._append_payloads_impl(key, data, payloads)
            key_hash = key.hash()
            old_generation, old_size = self._written_keys.get(key_hash, (None, 0))
            generation = self._positions[key_hash].generation
            self._written_keys[key_hash] = (generation, total)
            self._written_bytes += total - old_size
            self._report_client_keys(len(self._written_keys), self._written_bytes,
                                     total, generation != old_generation)
            size = sum(map(len, data)) if isinstance(data, tuple) else len(data)
            status = 0
            return total
        finally:
            self._report_operation(0, status, size, begin)

    def _append_payloads_impl(self, key, data, payloads):
        key = core.NaviSchedCacheKey(key)
        key_hash = key.hash()
        if key_hash not in self._positions:
            self._prime_append_position(key)
        # Initial metadata replies also carry capacity: take a fresh snapshot
        # before selecting the write pool rather than reusing startup unknowns.
        all_nodes = self._nodes()
        nodes = self._write_nodes(key_hash, all_nodes)
        if len(nodes) < self._config.replicas:
            raise ConnectionError("insufficient nodes for configured replicas")
        position = self._positions.get(key_hash)
        if position is None:
            binding = self._file_bindings.get(key_hash)
            generation = binding[2] if binding is not None else uuid.uuid4().hex
            position = _Position(generation, core._prefix_root(key_hash, generation), 0, 0)
        self._positions[key_hash] = position
        pending = self._pending.get(key_hash)
        if pending:
            if pending[0] != data:
                raise RuntimeError("retry the failed append with identical data before appending new data")
            _, targets, requests, next_position = pending
            # Preserve immutable operation identities, but do not keep retrying
            # addresses that have left the current GIG topology snapshot.
            unique = {request.chunk.chain_hash: request for request in requests}
            previous = {}
            live = {(node.host, node.port): node for node in all_nodes}
            for node, request in zip(targets, requests):
                endpoint = (node.host, node.port)
                if endpoint in live:
                    previous.setdefault(request.chunk.chain_hash, {})[endpoint] = live[endpoint]
            targets, requests = [], []
            for request in unique.values():
                start = (int(key_hash[:16], 16) + request.chunk.index) % len(nodes)
                selected = list(previous.get(request.chunk.chain_hash, {}).values())[:self._config.replicas]
                for offset in range(len(nodes)):
                    candidate = nodes[(start + offset) % len(nodes)]
                    if len(selected) < self._config.replicas and all(
                            (candidate.host, candidate.port) != (node.host, node.port) for node in selected):
                        selected.append(candidate)
                for node in selected:
                    targets.append(node)
                    requests.append(request)
            self._pending[key_hash] = (data, targets, requests, next_position)
        else:
            targets, requests = [], []
            count, offset, last_hash = position.count, position.length, position.last_hash
            for payload in payloads:
                chunk = core._Chunk()
                chunk.key_hash = key_hash
                chunk.generation = position.generation
                chunk.attempt_id = self._attempt
                chunk.index, chunk.offset, chunk.length = count, offset, len(payload)
                chunk.previous_hash, chunk.content_hash = last_hash, core._sha256(payload)
                chunk.chain_hash = chunk.calculate_hash()
                request = self._request(core._Action.PUT, key_hash, position.generation)
                request.chunk, request.data = chunk, payload
                request.record_id = chunk.chain_hash
                start = (int(key_hash[:16], 16) + count) % len(nodes)
                for replica in range(self._config.replicas):
                    targets.append(nodes[(start + replica) % len(nodes)])
                    requests.append(request)
                count, offset, last_hash = count + 1, offset + len(payload), chunk.chain_hash
            next_position = _Position(position.generation, last_hash, count, offset)
            self._pending[key_hash] = (data, targets, requests, next_position)
        # One bounded data-write budget covers all quota reservations, overflow
        # attempts and PUT batches. _call only passes the remaining time to Navi.
        # Metadata/read/discovery continue using their existing timeouts.
        deadline = time.monotonic() + self._config.write_timeout_ms / 1000
        replies = self._reserve_and_write(targets, requests, all_nodes, deadline)
        if any(reply is None or reply.status != 0 for reply in replies):
            raise ConnectionError("append incomplete; identical retry is safe, and recovery may find a prefix")
        self._positions[key_hash] = next_position
        self._pending.pop(key_hash, None)
        return next_position.length

    def delete(self, key):
        begin, status = time.monotonic(), 100
        try:
            key = self._root_key(key)
            found = self._delete(key)
            old = self._written_keys.pop(key.hash(), None)
            if old is not None:
                self._written_bytes -= old[1]
            self._report_client_keys(len(self._written_keys), self._written_bytes, 0, False)
            status = 0 if found else 1
        finally:
            self._report_operation(3, status, 0, begin)

    def _delete(self, key):
        key = core.NaviSchedCacheKey(key)
        key_hash = key.hash()
        position = self._positions.get(key_hash)
        pending = self._pending.get(key_hash)
        generation = position.generation if position else (pending[3].generation if pending else "")
        nodes = self._nodes()
        deadline = time.monotonic() + self._config.timeout_ms / 1000
        generations = {generation} if generation else set()
        if not generations:
            # A missing prefix must not hide later chunks from cleanup. Only
            # catalog metadata is needed to identify the observed generations.
            requests = [self._request(core._Action.LIST, key_hash) for _ in nodes]
            listings = self._call(nodes, requests, deadline)
            if any(reply is None or reply.status != 0 or reply.key_hash != key_hash for reply in listings):
                raise ConnectionError("delete metadata incomplete; retry to reach remaining nodes")
            for reply in listings:
                for chunk in reply.chunks:
                    if chunk.key_hash != key_hash or not chunk.generation:
                        raise ConnectionError("delete metadata has an invalid key or generation")
                    generations.add(chunk.generation)
        for generation in sorted(generations):
            requests = [self._request(core._Action.DELETE_GENERATION, key_hash, generation) for _ in nodes]
            replies = self._call(nodes, requests, deadline)
            if any(reply is None or reply.status != 0 for reply in replies):
                raise ConnectionError("delete incomplete; retry to reach remaining nodes")
        self._positions.pop(key_hash, None)
        self._pending.pop(key_hash, None)
        self._placement_nodes.pop(key_hash, None)
        return bool(generations)

    def close(self):
        if not self._closed:
            try:
                self._written_keys.clear()
                self._written_bytes = 0
                self._report_client_keys(0, 0, 0, False)
                self._runtime.close()
            finally:
                self._pending.clear()
                self._positions.clear()
                self._placement_nodes.clear()
                self._file_bindings.clear()
                self._root_groups.clear()
                self._file_written.clear()
                self._closed = True

    def _retry_pending(self, key):
        pending = self._pending.get(key.hash())
        if pending is not None:
            if key.hash() in self._file_bindings:
                root, path, _ = self._file_bindings[key.hash()]
                self._append_file_blocks(root, path, pending[0])
            elif isinstance(pending[0], tuple):
                self._append_blocks(key, pending[0])
            else:
                self.append(key, pending[0])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
