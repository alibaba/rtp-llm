"""All-rank gRPC RL control client with replica-common and per-rank validation.

This module imports neither Torch nor RTP native libraries. It is designed to
be owned exclusively by a single ``RlEngineClient`` per replica so that its
persistent gRPC channels and ``_observed_state`` never drift across competing
writers.
"""

from __future__ import annotations

import asyncio
import math
import re
from typing import Mapping, Optional, Sequence

import grpc

from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import RpcServiceStub


class ControlRpcError(RuntimeError):
    """Any partial or inconsistent control reply invalidates the replica."""


class ControlRpcClient:
    """Coordinated all-rank control client over native RlControl gRPC."""

    def __init__(
        self,
        addresses: Sequence[str],
        timeout: float = 120,
        *,
        topology: Optional[Mapping[str, int]] = None,
    ):
        if not addresses or len(set(addresses)) != len(addresses):
            raise ValueError("one unique endpoint per rank is required")
        if not math.isfinite(timeout) or not 0 < timeout <= 600:
            raise ValueError("control timeout must be in (0, 600] seconds")
        self.addresses = tuple(addresses)
        self.timeout = float(timeout)
        self._topology = None if topology is None else self._validate_topology(topology)
        self.version: Optional[str] = None
        self.update_id: str = ""
        self._observed_common: Optional[dict] = None
        self._observed_ranks: Optional[dict[int, dict]] = None
        self._pending_global_step: Optional[int] = None
        self._channels: Optional[list] = None
        self._lock = asyncio.Lock()
        self._failed = False

    def _validate_topology(self, topology: Mapping[str, int]) -> dict[str, int]:
        required = ("world_size", "tp_size", "dp_size", "ep_size")
        if any(type(topology.get(k)) is not int or topology[k] < 1 for k in required):
            raise ValueError("RL world topology requires positive integer sizes")
        parsed = {k: int(topology[k]) for k in required}
        if (
            parsed["world_size"] != parsed["tp_size"] * parsed["dp_size"]
            or parsed["world_size"] % parsed["ep_size"] != 0
            or len(self.addresses) != parsed["world_size"]
        ):
            raise ValueError("RL world topology does not match endpoint count")
        return parsed

    @staticmethod
    def _common_state(reply) -> dict:
        return {
            "phase": reply.phase,
            "model_version": reply.model_version,
            "update_id": reply.update_id,
            "global_step": reply.global_step,
            "received_weights": reply.received_weights,
            "quiescent": reply.quiescent,
            "kv_cache_ready": reply.kv_cache_ready,
            "weights_ready": reply.weights_ready,
        }

    @staticmethod
    def _rank_state(reply) -> dict:
        return {
            "kv_cache_bytes": reply.kv_cache_bytes,
            "applied_weights": reply.applied_weights,
        }

    def _check_world_transition(self, operation: int, replies: Sequence, kwargs: dict) -> None:
        """Validate replica-common transitions and per-rank local invariants."""
        common = self._common_state(replies[0])
        before_common = self._observed_common
        before_ranks = self._observed_ranks

        if common["phase"] not in ("running", "paused", "updating"):
            raise ControlRpcError("world returned an unknown or failed phase")
        if common["quiescent"] != (common["phase"] != "running"):
            raise ControlRpcError("world phase disagrees with quiescence")
        if common["global_step"] < 0:
            raise ControlRpcError("world returned a negative global step")

        if before_common is None:
            if (
                operation != pb.RlControlRequestPB.STATUS
                or common["update_id"]
                or common["phase"] == "updating"
            ):
                raise ControlRpcError("world control requires a clean initial status")
            return

        cache_mutating = operation in (
            pb.RlControlRequestPB.RELEASE_KV_CACHE,
            pb.RlControlRequestPB.RESTORE_KV_CACHE,
            pb.RlControlRequestPB.SLEEP,
            pb.RlControlRequestPB.WAKE_UP,
        )
        if not cache_mutating:
            if common["kv_cache_ready"] != before_common["kv_cache_ready"]:
                raise ControlRpcError(
                    "world KV residency changed outside cache release/restore"
                )
            for rank, reply in enumerate(replies):
                if reply.kv_cache_bytes != before_ranks[rank]["kv_cache_bytes"]:
                    raise ControlRpcError(
                        f"rank {rank} KV capacity changed outside cache release/restore"
                    )

        if operation == pb.RlControlRequestPB.SLEEP:
            if common["weights_ready"] or common["kv_cache_ready"] or not common["quiescent"]:
                raise ControlRpcError("sleep did not release both weight and KV tags")
        elif operation == pb.RlControlRequestPB.WAKE_UP:
            if common["weights_ready"] != before_common["weights_ready"]:
                raise ControlRpcError("mapping cannot publish refitted weights")
            expected_kv = before_common["kv_cache_ready"] or ("kv_cache" in kwargs["memory_tags"])
            if common["kv_cache_ready"] != expected_kv:
                raise ControlRpcError("wake acknowledged incorrect KV residency")

        if operation == pb.RlControlRequestPB.COMMIT_UPDATE:
            if (
                not common["weights_ready"]
                or before_common["phase"] != "updating"
                or not before_common["update_id"]
                or common["model_version"] != before_common["update_id"]
                or common["model_version"] == before_common["model_version"]
                or common["update_id"]
                or common["global_step"] != self._pending_global_step
                or common["received_weights"] != before_common["received_weights"]
                or common["received_weights"] == 0
                or any(reply.applied_weights <= 0 for reply in replies)
            ):
                raise ControlRpcError("world commit version/step/update/count mismatch")
            return

        if (
            common["model_version"] != before_common["model_version"]
            or common["global_step"] != before_common["global_step"]
        ):
            raise ControlRpcError(
                "world changed model version or global step outside commit"
            )

        if operation == pb.RlControlRequestPB.BEGIN_UPDATE:
            if (
                before_common["phase"] != "paused"
                or before_common["update_id"]
                or not common["update_id"]
                or common["update_id"] == common["model_version"]
                or common["received_weights"] != 0
                or any(reply.applied_weights != 0 for reply in replies)
            ):
                raise ControlRpcError("world begin update/count mismatch")
            return

        if common["update_id"] != before_common["update_id"]:
            raise ControlRpcError("world changed update ID outside begin/commit")

        expected_received = before_common["received_weights"] + int(
            operation == pb.RlControlRequestPB.WRITE_WEIGHT
        )
        if common["received_weights"] != expected_received or any(
            reply.applied_weights != before_ranks[rank]["applied_weights"]
            for rank, reply in enumerate(replies)
        ):
            raise ControlRpcError("world weight ACK count did not match the operation")

        if operation == pb.RlControlRequestPB.WRITE_WEIGHT and before_common["phase"] != "updating":
            raise ControlRpcError("world weight ACK has no active transaction")

        if operation == pb.RlControlRequestPB.STATUS and (
            common != before_common
            or any(
                self._rank_state(reply) != before_ranks[rank]
                for rank, reply in enumerate(replies)
            )
        ):
            raise ControlRpcError(
                "world status changed without a coordinated operation"
            )

    async def close(self) -> None:
        if self._channels is not None:
            await asyncio.gather(*(channel.close() for channel in self._channels))
            self._channels = None

    async def _call_all(
        self,
        operation: int,
        *,
        records: Optional[Sequence[Mapping]] = None,
        phase: Optional[str] = None,
        cache_ready: Optional[bool] = None,
        **kwargs,
    ):
        if self._failed:
            raise ControlRpcError("replica control has failed; restart all ranks")
        all_unimplemented = False
        try:
            if self._channels is None:
                self._channels = [
                    grpc.aio.insecure_channel(address) for address in self.addresses
                ]
            if records is not None and len(records) != len(self.addresses):
                raise ControlRpcError("control records must cover every rank")
            if (
                self._topology is not None
                and operation != pb.RlControlRequestPB.STATUS
                and self._observed_common is None
            ):
                raise ControlRpcError(
                    "world control requires an initial all-rank status"
                )
            if (
                self._topology is not None
                and operation == pb.RlControlRequestPB.BEGIN_UPDATE
            ):
                step = kwargs.get("global_step")
                capacity = kwargs.get("max_buffer_bytes")
                if (
                    type(step) is not int
                    or step < self._observed_common["global_step"]
                    or type(capacity) is not int
                    or capacity <= 0
                ):
                    raise ControlRpcError(
                        "invalid world update step or buffer capacity"
                    )

            requests = []
            for rank in range(len(self.addresses)):
                extra = {} if records is None else records[rank]
                world = (
                    {}
                    if self._topology is None
                    else {
                        "protocol_version": 3,
                        "expected_world_rank": rank,
                        "expected_world_size": self._topology["world_size"],
                        "expected_tp_size": self._topology["tp_size"],
                        "expected_dp_size": self._topology["dp_size"],
                        "expected_ep_size": self._topology["ep_size"],
                    }
                )
                requests.append(
                    pb.RlControlRequestPB(
                        operation=operation,
                        expected_version=self.version or "",
                        timeout_ms=int(self.timeout * 1000),
                        **world,
                        **kwargs,
                        **extra,
                    )
                )

            replies = await asyncio.gather(
                *(
                    RpcServiceStub(channel).RlControl(request, timeout=self.timeout + 5)
                    for channel, request in zip(self._channels, requests)
                ),
                return_exceptions=True,
            )

            all_unimplemented = all(
                isinstance(reply, grpc.RpcError)
                and reply.code() == grpc.StatusCode.UNIMPLEMENTED
                for reply in replies
            )
            for rank, reply in enumerate(replies):
                if isinstance(reply, BaseException):
                    raise ControlRpcError(
                        f"rank {rank} control failed: {reply}"
                    ) from reply
                if self._topology is None:
                    if (
                        reply.protocol_version != 2
                        or reply.tp_rank != rank
                        or reply.tp_size != len(replies)
                        or reply.dp_size != 1
                    ):
                        raise ControlRpcError(
                            "RL protocol or single-replica TP rank mapping mismatch"
                        )
                else:
                    expected_ep_rank = rank % self._topology["ep_size"]
                    if (
                        reply.protocol_version != 3
                        or reply.world_rank != rank
                        or reply.world_size != self._topology["world_size"]
                        or reply.tp_rank != rank % self._topology["tp_size"]
                        or reply.tp_size != self._topology["tp_size"]
                        or reply.dp_rank != rank // self._topology["tp_size"]
                        or reply.dp_size != self._topology["dp_size"]
                        or reply.ep_rank != expected_ep_rank
                        or reply.ep_size != self._topology["ep_size"]
                    ):
                        raise ControlRpcError(
                            f"RL protocol or world rank mapping mismatch at endpoint {rank}"
                        )
                if reply.quiescent != (reply.phase in ("paused", "updating")):
                    raise ControlRpcError(
                        f"rank {rank} phase {reply.phase!r} disagrees with quiescence={reply.quiescent}"
                    )
                if phase is not None and reply.phase != phase:
                    raise ControlRpcError(
                        f"rank {rank} returned unexpected phase {reply.phase}"
                    )
                if phase in ("paused", "updating") and not reply.quiescent:
                    raise ControlRpcError(
                        f"rank {rank} has not acknowledged quiescence"
                    )
                if cache_ready is not None and reply.kv_cache_ready != cache_ready:
                    raise ControlRpcError(
                        f"rank {rank} returned unexpected KV residency"
                    )
                if reply.kv_cache_ready != (reply.kv_cache_bytes > 0):
                    raise ControlRpcError(
                        f"rank {rank} returned inconsistent KV capacity"
                    )
                if reply.phase == "running" and not (
                    reply.weights_ready and reply.kv_cache_ready
                ):
                    raise ControlRpcError(
                        f"rank {rank} admitted generation with missing weights or KV"
                    )
                if reply.phase == "failed" or (
                    phase == "updating" and not reply.update_id
                ):
                    raise ControlRpcError(
                        f"rank {rank} returned an unusable transaction state"
                    )

            # Replica-common fields must agree across every rank; per-rank local
            # capacities (kv_cache_bytes, applied_weights) are validated per rank.
            for field in (
                "phase",
                "model_version",
                "update_id",
                "global_step",
                "received_weights",
                "kv_cache_ready",
                "weights_ready",
            ):
                if len({getattr(reply, field) for reply in replies}) != 1:
                    raise ControlRpcError(f"ranks disagree on {field}")

            if not replies[0].model_version:
                raise ControlRpcError("native engine did not publish a model version")

            if self._topology is not None:
                if len(replies) != self._topology["world_size"] or {
                    r.world_rank for r in replies
                } != set(range(self._topology["world_size"])):
                    raise ControlRpcError(
                        "missing or duplicate world-rank acknowledgements"
                    )
                self._check_world_transition(operation, replies, kwargs)
                self._observed_common = self._common_state(replies[0])
                self._observed_ranks = {
                    rank: self._rank_state(reply) for rank, reply in enumerate(replies)
                }
                if operation == pb.RlControlRequestPB.BEGIN_UPDATE:
                    self._pending_global_step = kwargs["global_step"]
                elif operation == pb.RlControlRequestPB.COMMIT_UPDATE:
                    self._pending_global_step = None

            self.version = replies[0].model_version
            self.update_id = replies[0].update_id
            return replies
        except BaseException:
            if not all_unimplemented:
                self._failed = True
            raise

    async def start_profile(
        self,
        *,
        start_step: int,
        num_steps: int,
        trace_name: str,
        ranks: Optional[Sequence[int]] = None,
    ) -> list[dict]:
        """Arm the native step-window profiler, one request per selected rank.

        ``ranks`` selects which ranks of this replica to arm; ``None`` arms all of them.
        Profiling never changes RL phase, version or weights, so a failure is
        reported per rank and never marks the replica as failed.
        """
        if type(start_step) is not int or not 0 <= start_step <= 2**31 - 1:
            raise ValueError("start_step must be a non-negative int32")
        if type(num_steps) is not int or not 1 <= num_steps <= 1000:
            raise ValueError("num_steps must be in [1, 1000]")
        if not isinstance(trace_name, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,64}", trace_name
        ):
            raise ValueError("trace_name must match [A-Za-z0-9_-]{1,64}")
        selected = None
        if ranks is not None:
            # Reject non-integers rather than truncating: int(1.9) would silently profile
            # rank 1 and hand back a timeline for a rank the caller did not ask for.
            if any(type(r) is not int for r in ranks):
                raise ValueError("ranks must contain ints")
            selected = sorted(set(ranks))
            if not selected or any(
                r < 0 or r >= len(self.addresses) for r in selected
            ):
                raise ValueError(
                    f"ranks must be a non-empty subset of [0, {len(self.addresses)})"
                )
        request = pb.StartProfileRequestPB(
            trace_name=trace_name,
            start_step=start_step,
            num_steps=num_steps,
            enable_all_rank=False,
        )
        async with self._lock:
            if self._channels is None:
                self._channels = [
                    grpc.aio.insecure_channel(address) for address in self.addresses
                ]
            targets = (
                list(enumerate(self._channels))
                if selected is None
                else [(r, self._channels[r]) for r in selected]
            )
            replies = await asyncio.gather(
                *(
                    RpcServiceStub(channel).StartProfile(request, timeout=self.timeout)
                    for _, channel in targets
                ),
                return_exceptions=True,
            )
        # Receipts carry the real rank, so a subset request stays attributable.
        return [
            {
                "rank": rank,
                "ok": not isinstance(reply, BaseException),
                "error": None if not isinstance(reply, BaseException) else str(reply),
            }
            for (rank, _), reply in zip(targets, replies)
        ]

    async def status(self):
        async with self._lock:
            return await self._call_all(pb.RlControlRequestPB.STATUS)

    async def pause(self):
        async with self._lock:
            if self.version is None:
                await self._call_all(pb.RlControlRequestPB.STATUS)
            return await self._call_all(pb.RlControlRequestPB.PAUSE, phase="paused")

    async def resume(self):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.RESUME, phase="running", cache_ready=True
            )

    async def sleep(self, *, level: int = 2):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.SLEEP,
                phase="paused",
                cache_ready=False,
                sleep_level=int(level),
            )

    async def wake_up(self, *, tags: Sequence[str] = ("weights", "kv_cache")):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.WAKE_UP,
                phase="paused",
                memory_tags=list(tags),
            )

    async def write_bucket(self, write_bucket_pb):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.WRITE_BUCKET,
                phase="updating",
                update_id=self.update_id,
                write_bucket=write_bucket_pb,
            )

    async def release_cache(self):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.RELEASE_KV_CACHE,
                phase="paused",
                cache_ready=False,
            )

    async def restore_cache(self):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.RESTORE_KV_CACHE,
                phase="paused",
                cache_ready=True,
            )

    async def begin_update(
        self,
        *,
        global_step: int,
        max_buffer_bytes: int = 2 * 1024**3,
        expected_source_names: Optional[Sequence[str]] = None,
    ):
        extra = {}
        if expected_source_names is not None:
            extra["expected_source_names"] = list(expected_source_names)
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.BEGIN_UPDATE,
                phase="updating",
                global_step=global_step,
                max_buffer_bytes=max_buffer_bytes,
                **extra,
            )

    async def push_weight(self, name: str, metadata_per_rank: Sequence[bytes]):
        if len(metadata_per_rank) != len(self.addresses):
            if self._topology is not None:
                self._failed = True
            raise ValueError("CUDA IPC descriptors must cover every rank")
        if self._topology is not None and (
            not isinstance(name, str)
            or not name
            or any(
                not isinstance(value, bytes) or not value
                for value in metadata_per_rank
            )
        ):
            self._failed = True
            raise ValueError(
                "each world rank requires a nonempty named CUDA IPC descriptor"
            )
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.WRITE_WEIGHT,
                phase="updating",
                update_id=self.update_id,
                weight_name=name,
                records=[{"cuda_ipc_metadata": value} for value in metadata_per_rank],
            )

    async def commit_update(self):
        async with self._lock:
            return await self._call_all(
                pb.RlControlRequestPB.COMMIT_UPDATE,
                phase="paused",
                update_id=self.update_id,
            )


# Compatibility alias for existing callers and tests.
