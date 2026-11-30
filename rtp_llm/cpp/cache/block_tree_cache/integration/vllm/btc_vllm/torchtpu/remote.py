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

"""Run the legacy whole-row KVCM transaction on the worker owning its bytes."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from math import isfinite

from btc_kvcm import BtcHostOwnershipUnknown, PaceBufferOwnershipUnknown, PaceSpec, PaceStorageBackend
from btc_vllm.torchtpu.layout import BtcHostRows
from btc_vllm.torchtpu.rank_rpc import RankClient, RankCommandNotSent, RankCommandServer
from vllm.logger import init_logger

logger = init_logger(__name__)

# The SDK has no drain operation after an unproven completion. Keep the
# registration and its mapping alive for the worker process lifetime.
_quarantined_registrations = []


class WholeRowPaceServer:
    def __init__(self, geometry, region, config):
        self._geometry = geometry
        self._region = region
        self._config = config
        self._storage = None
        self._safe_to_unmap = True
        self._server = RankCommandServer("127.0.0.1", 0, self._execute, self._release)
        self.endpoint = self._server.endpoint

    def _open(self, step, checkpoints):
        geometry = self._geometry
        rank_bytes = (geometry.rank_bytes,) * geometry.num_ranks
        specs = self._config.get("specs")
        if specs is None:
            specs = {
                group: (PaceSpec(f"{'L' if checkpoint else 'F'}{group}", 0, rank_bytes),)
                for group, checkpoint in enumerate(checkpoints)
            }
        if set(specs) != set(range(len(checkpoints))):
            raise ValueError("BTC PACE requires specs for every cache group")
        self._rows = BtcHostRows(geometry.num_slots, geometry.row_bytes,
                                 (sum(rank_bytes),) * len(checkpoints))
        self._memory = self._region.create_kv_memoryview().cast("B")
        try:
            self._storage = PaceStorageBackend(
                dict(self._config, specs=specs, block_size=step, use_eagle_pop=False),
                geometry.rank_bytes, geometry.num_ranks, memory=self._memory, memory_fd=self._region.fd,
            )
        except BaseException:
            self._memory.release()
            raise

    def _slot(self, group, slot):
        begin, end = self._rows.bounds(group, slot)
        return self._memory[begin:end]

    def _execute(self, command):
        op = command["op"]
        if op == "open":
            self._open(command["step"], command["checkpoints"])
            return {"failed": False}
        try:
            if op == "describe":
                proofs = self._storage.describe([(g, bytes.fromhex(k)) for g, k in command["keys"]])
                return {"failed": False, "proofs": [(g, k.hex(), p.hex()) for (g, k), p in proofs.items()]}
            if op == "read":
                with ExitStack() as views:
                    ok = self._storage.read_described([
                        (g, bytes.fromhex(k), views.enter_context(self._slot(g, slot)), bytes.fromhex(proof))
                        for g, k, slot, proof in command["items"]
                    ])
            elif op == "write":
                group = command["group"]
                with self._slot(group, command["slot"]) as source:
                    ok = self._storage.write(group, bytes.fromhex(command["key"]), source)
            else:
                raise ValueError(f"Unknown BTC whole-row operation {op!r}")
            return {"failed": not ok}
        except (PaceBufferOwnershipUnknown, BtcHostOwnershipUnknown):
            self._safe_to_unmap = False
            raise  # RankServer poisons this session. The client quarantines its slots.
        except Exception:
            logger.exception("BTC whole-row PACE %s failed", op)
            return {"failed": True}

    def _release(self):
        if not self._safe_to_unmap:
            _quarantined_registrations.append((self._region, self._storage, self._memory))
        elif self._storage is not None:
            self._storage.close()
            self._memory.release()

    def close(self):
        self._server.close()
        return self._safe_to_unmap


class WholeRowPaceClient:
    def __init__(self, endpoint, capacity, config, step, checkpoints):
        self.capacity = capacity
        self._timeout = float(config.get("worker_timeout_s", 60))
        if not isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("BTC PACE worker_timeout_s must be finite and positive")
        self._client = RankClient(endpoint, 0)
        self._runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        try:
            self._call("open", step=step, checkpoints=checkpoints)
        except BaseException:
            self.close()
            raise

    def _call(self, op, **fields):
        try:
            return self._runner.run(self._client.call(dict(op=op, **fields), self._timeout))
        except RankCommandNotSent:
            raise
        except Exception as exc:
            if op not in ("read", "write"):
                raise
            raise BtcHostOwnershipUnknown(f"Lost BTC whole-row {op} receipt") from exc

    def describe(self, keys):
        reply = self._call("describe", keys=[(g, k.hex()) for g, k in keys])
        if reply["failed"]:
            raise RuntimeError("BTC worker failed to query KVCM")
        return {(g, bytes.fromhex(k)): bytes.fromhex(proof) for g, k, proof in reply["proofs"]}

    def read_described(self, items):
        return not self._call("read", items=[(g, k.hex(), slot, proof.hex())
                                            for g, k, slot, proof in items])["failed"]

    def write(self, group, key, slot):
        return not self._call("write", group=group, key=key.hex(), slot=slot)["failed"]

    def close(self):
        try:
            self._runner.run(self._client.close())
        finally:
            self._runner.close()
