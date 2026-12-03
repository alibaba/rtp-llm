"""Python control API; data integrity and graph execution remain native."""

from dataclasses import dataclass
import copy
import random
import time
import uuid

from . import _navi_sched_cache_core as core
from .config import NaviSchedCacheClientConfig, runtime_config
from .discovery import vip_bootstrap_log_stats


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
        catalog = nodes and requests and all(r.action == core._Action.LIST for r in requests)
        fanout = len(nodes) if catalog else self._config.max_fanout
        for begin in range(0, len(nodes), fanout):
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                replies.extend([None] * (len(nodes) - begin))
                break
            end = begin + fanout
            replies.extend(self._runtime.call(nodes[begin:end], requests[begin:end], remaining))
        return replies

    @staticmethod
    def _request(action, key_hash, generation=""):
        request = core._Operation()
        request.action = action
        request.key_hash = key_hash
        request.generation = generation
        return request

    def _report_operation(self, action, status, size, begin):
        reporter = getattr(self, "_report_client_operation", None)
        if reporter is not None:
            reporter(action, status, size, (time.monotonic() - begin) * 1000)

    def get(self, key):
        begin, status, size = time.monotonic(), 100, 0
        try:
            data = self._get(key, report_success=True)
            status = 0 if data is not None else 1
            size = len(data) if data is not None else 0
            return data
        finally:
            self._report_operation(2, status, size, begin)

    def _get(self, key, *, report_success=False):
        key = core.NaviSchedCacheKey(key)
        key_hash = key.hash()
        nodes = self._nodes()
        deadline = time.monotonic() + self._config.timeout_ms / 1000
        requests = [self._request(core._Action.LIST, key_hash) for _ in nodes]
        # A missing node must not consume the budget needed to fetch healthy replicas.
        metadata_deadline = min(deadline, time.monotonic() + self._config.timeout_ms / 3000)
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
                if chunk.key_hash != key_hash:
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
        preferred = self._placement_nodes.get(key_hash, set())
        candidates = list(nodes)
        self._random.shuffle(candidates)
        # Capacity is the primary criterion; retain prior placements only on
        # exact ties. Unknown capacity ranks after every reported value.
        candidates.sort(key=lambda node: (
            -getattr(node, "available_bytes", -1),
            (node.host, node.port) not in preferred))
        selected = candidates[:limit]
        self._placement_nodes[key_hash] = {(node.host, node.port) for node in selected}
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
            key = core.NaviSchedCacheKey(key)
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
            self._get(key)
        # Initial metadata replies also carry capacity: take a fresh snapshot
        # before selecting the write pool rather than reusing startup unknowns.
        all_nodes = self._nodes()
        nodes = self._write_nodes(key_hash, all_nodes)
        if len(nodes) < self._config.replicas:
            raise ConnectionError("insufficient nodes for configured replicas")
        position = self._positions.get(key_hash)
        if position is None:
            generation = uuid.uuid4().hex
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
        deadline = time.monotonic() + self._config.timeout_ms / 1000
        replies = self._reserve_and_write(targets, requests, all_nodes, deadline)
        if any(reply is None or reply.status != 0 for reply in replies):
            raise ConnectionError("append incomplete; identical retry is safe, and recovery may find a prefix")
        self._positions[key_hash] = next_position
        self._pending.pop(key_hash, None)
        return next_position.length

    def delete(self, key):
        begin, status = time.monotonic(), 100
        try:
            key = core.NaviSchedCacheKey(key)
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
                self._closed = True

    def _retry_pending(self, key):
        pending = self._pending.get(key.hash())
        if pending is not None:
            if isinstance(pending[0], tuple):
                self._append_blocks(key, pending[0])
            else:
                self.append(key, pending[0])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
