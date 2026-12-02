# SPDX-License-Identifier: Apache-2.0
"""Rank-local device transfer contract and BTC completion receipts."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import NamedTuple, Protocol

logger = logging.getLogger(__name__)

PageSegments = tuple[int, int, int, Sequence[tuple[int, int, int, int]]]


class RankResult(NamedTuple):
    ok: bool
    safe: bool


class RankAdmissionError(RuntimeError):
    """The backend rejected a job before any I/O could touch its buffers."""


class RankTransferRuntime(Protocol):
    """Device plugin facade for the native BTC rank-worker ABI.

    Each page is (group, device_block, host_slot, segments).
    Each segment is (buffer_index, device_offset, host_offset, byte_count).
    Offsets are bytes from the start of their registered buffers. load=True
    copies Host to device. submit retains the job until its I/O is safe.
    Report a pre-I/O rejection with RankAdmissionError. After admission, report
    failures via poll/wait, retaining buffers until safe. poll returns None for
    pending work or (ok, safe), while wait returns (ok, True) after draining.
    stats counts submitted jobs, executed batches, and failed batches. close
    drains outstanding I/O and releases registrations.
    """

    def buffer_sizes(self) -> Sequence[int]: ...
    def submit(self, job: int, load: bool, pages: Sequence[PageSegments]) -> None: ...
    def poll(self, job: int) -> tuple[bool, bool] | None: ...
    def wait(self, job: int) -> tuple[bool, bool]: ...
    def stats(self) -> tuple[int, int, int]: ...
    def close(self) -> None: ...


class RankTransfers:
    def __init__(
        self, runtime: RankTransferRuntime, rank: int,
        admission_error: type[Exception] = RankAdmissionError,
    ) -> None:
        self._runtime = runtime
        self._rank = rank
        self._admission_error = admission_error
        # True means the coordinator already saw an unproven completion.
        self._pending: dict[int, bool] = {}
        self._finished: dict[int, RankResult] = {}

    def submit(self, job: int, load: bool, pages: Sequence[PageSegments]) -> None:
        if not pages or job in self._pending or job in self._finished:
            raise ValueError(f"BTC rank received an empty or duplicate job {job}")
        try:
            self._runtime.submit(job, load, pages)
        except self._admission_error:
            logger.exception("BTC rank %d could not prepare job %d", self._rank, job)
            # Prepare runs before native WorkLoop admission.
            self._finished[job] = RankResult(ok=False, safe=True)
        else:
            self._pending[job] = False

    def wait(self, jobs: Iterable[int]) -> bool:
        success = True
        for job in jobs:
            if job in self._pending:
                result = RankResult(*self._runtime.wait(job))
                if not result.safe:
                    raise RuntimeError(f"BTC rank {self._rank} has no safety proof for {job}")
                self._finished[job] = result
                del self._pending[job]
            success &= self._finished[job].ok
        return success

    def get_finished(self) -> list[tuple[int, RankResult]]:
        for job, reported in tuple(self._pending.items()):
            raw = self._runtime.poll(job)
            if raw is None:
                continue
            result = RankResult(*raw)
            if result.safe:
                self._finished[job] = result
                del self._pending[job]
            elif not reported:
                self._finished[job] = result
                self._pending[job] = True
        results = list(self._finished.items())
        self._finished.clear()
        return results

    def stats(self) -> tuple[int, int, int]:
        return self._runtime.stats()

    def close(self) -> None:
        self._runtime.close()
        self._pending.clear()
        self._finished.clear()
