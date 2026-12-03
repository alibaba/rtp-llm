"""Forward selected RPCs to real Mock Engines and control their timing in tests."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import grpc


@dataclass
class Enqueue:
    request: object
    received_at: float
    allow_admission: asyncio.Event = field(default_factory=asyncio.Event)
    allow_ack: asyncio.Event = field(default_factory=asyncio.Event)
    admitted: asyncio.Event = field(default_factory=asyncio.Event)
    ack_returned: asyncio.Event = field(default_factory=asyncio.Event)
    rpc_finished: asyncio.Event = field(default_factory=asyncio.Event)
    rpc_cancelled: bool = False
    response: object = None

    @property
    def request_ids(self):
        return [
            item.input.request_id
            for slot in self.request.dp_slots
            for item in slot.requests
        ]


class EngineRpc:
    def __init__(
        self,
        upstream,
        *,
        hold_admission,
        hold_ack,
        hold_status,
        hold_cancel,
        hold_fetch,
    ):
        self.upstream = upstream
        self.hold_admission = hold_admission
        self.hold_ack = hold_ack
        self.hold_status = hold_status
        self.hold_cancel = hold_cancel
        self.hold_fetch = hold_fetch
        self.enqueues = []
        self.new_enqueues = asyncio.Queue()
        self.status_requested = asyncio.Event()
        self.cancel_requests = asyncio.Queue()
        self.cancel_replies = asyncio.Queue()
        self.fetch_request_ids = asyncio.Queue()
        self.withheld_status_ids = set()
        self.withheld_status_seen = asyncio.Event()

    async def _forward(self, method, request, context):
        try:
            return await method(request, timeout=context.time_remaining())
        except grpc.aio.AioRpcError as error:
            await context.abort(
                error.code(), error.details(), tuple(error.trailing_metadata() or ())
            )

    async def EnqueueBatch(self, request, context):
        enqueue = Enqueue(request, asyncio.get_running_loop().time())

        def record_close(rpc):
            enqueue.rpc_cancelled = rpc.cancelled()
            enqueue.rpc_finished.set()

        context.add_done_callback(record_close)
        self.enqueues.append(enqueue)
        self.new_enqueues.put_nowait(enqueue)
        if self.hold_admission:
            await enqueue.allow_admission.wait()
        enqueue.response = await self._forward(
            self.upstream.EnqueueBatch, request, context
        )
        enqueue.admitted.set()
        if self.hold_ack:
            await enqueue.allow_ack.wait()
        enqueue.ack_returned.set()
        return enqueue.response

    async def GetWorkerStatus(self, request, context):
        self.status_requested.set()
        if self.hold_status:
            await self.hold_status.wait()
        status = await self._forward(self.upstream.GetWorkerStatus, request, context)
        for items in (status.running_task_info, status.finished_task_list):
            for index in range(len(items) - 1, -1, -1):
                if items[index].request_id in self.withheld_status_ids:
                    del items[index]
                    self.withheld_status_seen.set()
        return status

    async def GetCacheStatus(self, request, context):
        return await self._forward(self.upstream.GetCacheStatus, request, context)

    async def GetPeerInfo(self, request, context):
        return await self._forward(self.upstream.GetPeerInfo, request, context)

    async def CheckHealth(self, request, context):
        return await self._forward(self.upstream.CheckHealth, request, context)

    async def Cancel(self, request, context):
        self.cancel_requests.put_nowait(request)
        if self.hold_cancel:
            await self.hold_cancel.wait()
        reply = await self._forward(self.upstream.Cancel, request, context)
        self.cancel_replies.put_nowait(reply)
        return reply

    async def FetchResponse(self, request, context):
        self.fetch_request_ids.put_nowait(request.request_id)
        if self.hold_fetch is not None:
            await self.hold_fetch.wait()
        try:
            async for reply in self.upstream.FetchResponse(
                request, timeout=context.time_remaining()
            ):
                yield reply
        except grpc.aio.AioRpcError as error:
            await context.abort(
                error.code(), error.details(), tuple(error.trailing_metadata() or ())
            )

    async def next_enqueue(self):
        return await asyncio.wait_for(self.new_enqueues.get(), timeout=5)

    def enqueued_request_counts(self):
        return Counter(
            request_id for batch in self.enqueues for request_id in batch.request_ids
        )


@asynccontextmanager
async def intercept_engine(
    protocol,
    upstream_address,
    *,
    hold_admission=False,
    hold_ack=False,
    hold_status=None,
    hold_cancel=None,
    hold_fetch=None,
    forward_decode=False,
):
    async with grpc.aio.insecure_channel(upstream_address) as channel:
        upstream = protocol.engine_service.RpcServiceStub(channel)
        service = EngineRpc(
            upstream,
            hold_admission=hold_admission,
            hold_ack=hold_ack,
            hold_status=hold_status,
            hold_cancel=hold_cancel,
            hold_fetch=hold_fetch,
        )
        server = grpc.aio.server()
        protocol.engine_service.add_RpcServiceServicer_to_server(
            _servicer(protocol, service), server
        )
        if forward_decode:
            server.add_generic_rpc_handlers((_decode_passthrough(channel, service),))
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            yield f"127.0.0.1:{port}", service
        finally:
            await server.stop(grace=None)


def _servicer(protocol, service):
    class Servicer(protocol.engine_service.RpcServiceServicer):
        EnqueueBatch = service.EnqueueBatch
        GetWorkerStatus = service.GetWorkerStatus
        GetCacheStatus = service.GetCacheStatus
        GetPeerInfo = service.GetPeerInfo
        CheckHealth = service.CheckHealth
        Cancel = service.Cancel
        FetchResponse = service.FetchResponse

    return Servicer()


def _decode_passthrough(channel, service):
    # The simulation-only P/D stream is forwarded byte-for-byte to the real Decode.
    name = "flexlb.mock.engine.MockDecodeService"
    get_layout = channel.unary_unary(f"/{name}/GetDecodeLayout")
    generate = channel.stream_stream(f"/{name}/RemoteGenerate")

    async def layout(request, context):
        return await service._forward(get_layout, request, context)

    async def remote_generate(requests, context):
        try:
            async for reply in generate(requests, timeout=context.time_remaining()):
                yield reply
        except grpc.aio.AioRpcError as error:
            await context.abort(
                error.code(), error.details(), tuple(error.trailing_metadata() or ())
            )

    return grpc.method_handlers_generic_handler(
        name,
        {
            "GetDecodeLayout": grpc.unary_unary_rpc_method_handler(layout),
            "RemoteGenerate": grpc.stream_stream_rpc_method_handler(remote_generate),
        },
    )
