import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import ModuleType

import grpc


@dataclass(frozen=True)
class RpcProtocol:
    schedule: ModuleType
    master_service: ModuleType
    engine: ModuleType
    engine_service: ModuleType

    @asynccontextmanager
    async def master_client(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            yield MasterClient(
                self.schedule, self.master_service.FlexlbServiceStub(channel)
            )

    @asynccontextmanager
    async def engine_client(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            yield EngineClient(self.engine, self.engine_service.RpcServiceStub(channel))

    def text_request(
        self,
        request_id,
        token_ids,
        *,
        max_new_tokens,
        priority=50,
        cache_key_block_size=16,
        reuse_cache=False,
    ):
        """Build the matching numeric IDs and payload required for native BATCH."""
        engine_input = self.engine.GenerateInputPB(
            request_id=request_id,
            token_ids=token_ids,
            generate_config=self.engine.GenerateConfigPB(
                max_new_tokens=max_new_tokens,
                ignore_eos=True,
                return_incremental=True,
                can_use_pd_separation=True,
                reuse_cache=reuse_cache,
            ),
        )
        return self.schedule.FlexlbScheduleRequestPB(
            request_id=request_id,
            model="mock",
            seq_len=len(token_ids),
            max_new_tokens=max_new_tokens,
            priority=priority,
            cache_key_block_size=cache_key_block_size,
            request_time_ms=time.time_ns() // 1_000_000,
            generate_input=engine_input.SerializeToString(),
        )

    def apply_route(self, request, route):
        engine_input = self.engine.GenerateInputPB.FromString(request.generate_input)
        engine_input.enqueued_by_master = route.enqueued_by_master
        for worker in route.server_status:
            engine_input.generate_config.role_addrs.add(
                role=self.engine.RoleAddrPB.RoleType.Value(worker.role),
                ip=worker.server_ip,
                http_port=worker.http_port,
                grpc_port=worker.grpc_port,
            )
        return engine_input


def _request_identity(request_id):
    if isinstance(request_id, str):
        return {"request_id_str": request_id}
    return {"request_id": request_id}


class MasterClient:
    """Return real gRPC calls so each submission has its own response handle."""

    def __init__(self, messages, stub):
        self._messages = messages
        self._stub = stub

    def schedule(self, request, *, timeout=8):
        return self._stub.Schedule(request, timeout=timeout)

    def get_request_state(self, request_id, *, batch_id=0, phase=0, timeout=3):
        request = self._messages.GetRequestStateRequestPB(
            **_request_identity(request_id), batch_id=batch_id, phase=phase
        )
        return self._stub.GetRequestState(request, timeout=timeout)

    def cancel(self, request_id, *, reason, batch_id=0, phase=0, timeout=3):
        request = self._messages.FlexlbCancelRequestPB(
            **_request_identity(request_id),
            batch_id=batch_id,
            phase=phase,
            reason=reason,
        )
        return self._stub.Cancel(request, timeout=timeout)


class EngineClient:
    """Expose the stream so tests can inspect each frame and the RPC outcome."""

    def __init__(self, messages, stub):
        self._messages = messages
        self._stub = stub

    def fetch_response(self, request_id, *, timeout=5):
        return self._stub.FetchResponse(
            self._messages.FetchRequestPB(request_id=request_id), timeout=timeout
        )

    def worker_status(self, *, timeout=3):
        return self._stub.GetWorkerStatus(
            self._messages.StatusVersionPB(), timeout=timeout
        )

    def cache_status(self, *, timeout=3):
        return self._stub.GetCacheStatus(
            self._messages.CacheVersionPB(need_cache_keys=True), timeout=timeout
        )

    def cancel(self, request_id, prefill_address, *, timeout=3):
        return self._stub.Cancel(
            self._messages.CancelRequestPB(
                request_id=request_id, prefill_address=prefill_address
            ),
            timeout=timeout,
        )

    def generate(self, generate_input, *, timeout=5):
        return self._stub.GenerateStreamCall(generate_input, timeout=timeout)
