# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import TYPE_CHECKING

from block_tree_cache import Operation, WorkKind
from btc_vllm.torchtpu.rank_rpc import RankClient, RankCommandServer, RankEndpoint
from btc_vllm.torchtpu.rank_transfers import RankResult
from vllm.logger import init_logger

if TYPE_CHECKING:
    from btc_vllm.scheduler import BtcScheduler
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)
_CAPACITY = 1024


class ReceiptPublisher:
    def __init__(self, address: str, rank: int):
        self._rank = rank
        self._queue = Queue(maxsize=_CAPACITY)
        self._server = RankCommandServer(address, rank, self._take, lambda: None)
        self.endpoint = self._server.endpoint

    def publish(self, receipts: Iterable[tuple[Operation, RankResult]]) -> None:
        for operation, result in receipts:
            try:
                self._queue.put_nowait(
                    (operation.instance, operation.operation, result.ok, result.safe)
                )
            except Full:
                break

    def _take(self, command):
        if command != {"action": "take"}:
            raise ValueError("Unknown BTC eviction receipt command")
        records = []
        try:
            records.append(self._queue.get(timeout=0.5))
            while len(records) < _CAPACITY:
                records.append(self._queue.get_nowait())
        except Empty:
            pass
        return {"failed": False, "rank": self._rank, "receipts": records}

    def close(self):
        self._server.close()


class ReceiptReceiver:
    def __init__(self, scheduler: BtcScheduler):
        self._scheduler = scheduler
        self._queue = Queue(maxsize=_CAPACITY)
        self._stop = Event()
        self._thread: Thread | None = None
        self._inflight: dict[int, set[int]] = {}

    def start(self, endpoints: dict[int, RankEndpoint | None], num_ranks: int) -> None:
        routes = {rank: addr for rank, addr in endpoints.items() if addr is not None}
        if (set(routes) != set(range(num_ranks))
                or len({addr[:2] for addr in routes.values()}) != num_ranks):
            raise ValueError("BTC needs a distinct eviction receipt endpoint for each rank")
        assert self._thread is None, "BTC eviction receipt receiver already started"

        async def run():
            await asyncio.gather(*(
                self._receive(rank, RankClient(addr, rank)) for rank, addr in routes.items()
            ))

        self._thread = Thread(
            target=lambda: asyncio.run(run()), name="btc-eviction-receipts", daemon=True
        )
        self._thread.start()

    async def _receive(self, rank, client):
        try:
            while not self._stop.is_set():
                reply = await client.call({"action": "take"}, timeout=3)
                if reply["failed"] or type(reply["rank"]) is not int or reply["rank"] != rank:
                    raise ValueError(f"Invalid BTC eviction receipt reply for rank {rank}")
                self._enqueue(rank, reply["receipts"])
        except Exception:
            if not self._stop.is_set():
                logger.warning(
                    "BTC rank %d will deliver eviction receipts with model outputs",
                    rank, exc_info=True,
                )
        finally:
            await client.close()

    def _enqueue(self, rank, records):
        for instance, job, ok, safe in records:
            if (type(instance) is not int or type(job) is not int
                    or type(ok) is not bool or type(safe) is not bool):
                raise ValueError(f"Invalid BTC eviction receipt fields for rank {rank}")
            try:
                self._queue.put_nowait((Operation(instance, job), rank, RankResult(ok, safe)))
            except Full:
                break

    def track(self, step: SchedulerOutput, slots: set[int]) -> None:
        if slots:
            self._inflight[id(step)] = slots.copy()

    def retire(self, step: SchedulerOutput) -> None:
        self._inflight.pop(id(step), None)

    def protected_slots(self) -> set[int]:
        return set().union(*self._inflight.values())

    def drain(self) -> None:
        receipts = {}
        for _ in range(_CAPACITY):
            try:
                operation, rank, result = self._queue.get_nowait()
            except Empty:
                break
            work = self._scheduler._device_work.get(operation)
            if work is not None and work.kind is WorkKind.DEVICE_TO_HOST:
                receipts.setdefault(operation, {})[rank] = result
        if receipts:
            self._scheduler.settle_device(receipts, self.protected_slots())

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.drain()
        self._inflight.clear()
