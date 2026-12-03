# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Execute KVCM payload commands against this worker's registered Host slots."""

from __future__ import annotations

from time import time

from btc_kvcm import PaceBufferOwnershipUnknown, PaceHostTransfer, PaceSpec
from btc_vllm.torchtpu.rank_rpc import RankCommandServer

# An SDK timeout can outlive the caller and the connector. The deployed SDK
# has no drain operation, so retain the registration and owner in that case.
_quarantined = []


class RankStorageWorker:
    def __init__(self, address, rank, rows, retain_mapping, memory, fd):
        self._rows = rows
        self._rank = rank
        self._instance = None
        self._generations = {}
        self._retain_mapping = retain_mapping
        self._transfer = PaceHostTransfer(memory, fd)
        self._specs = {}
        self._safe = True
        self._server = RankCommandServer(address, rank, self._execute, self._release)
        self.endpoint = self._server.endpoint

    def _connect(self, command):
        specs = {}
        for group, name, offset, sizes in command["specs"]:
            spec = PaceSpec(name, offset, tuple(sizes))
            _, end = self._rows.bounds(group, 0)
            if offset + spec.size > end or (group, name) in specs:
                raise ValueError("KVCM location exceeds or duplicates a registered Host slice")
            specs[group, name] = spec
        if not specs:
            raise ValueError("KVCM worker has no registered payload")
        self._transfer.connect(command["storage_configs"], command["options"], next(iter(specs.values())).name)
        self._specs = specs

    def _span(self, group, slot, name):
        spec = self._specs[group, name]
        begin, _ = self._rows.bounds(group, slot)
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

    def _execute(self, command):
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
            self._safe = False
            raise

    def _release(self):
        if self._safe:
            self._transfer.close()

    def close(self):
        if self._retain_mapping is None:
            return self._safe
        try:
            self._server.close()
        except BaseException:
            self._safe = False
            raise
        finally:
            if not self._safe:
                _quarantined.append((self._retain_mapping(), self))
            self._retain_mapping = None
        return self._safe
