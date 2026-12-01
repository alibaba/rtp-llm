import asyncio
import json
from collections import Counter
from urllib.request import urlopen

from tests.support.runtime import wait_for


async def read_master_inflight_status(master_http):
    def read():
        with urlopen(master_http + "/rtp_llm/inflight_status", timeout=3) as response:
            return json.load(response)

    return await asyncio.to_thread(read)


async def complete_batch_request(
    protocol, master_address, request_id, *, tokens=None, reuse_cache=False
):
    request = protocol.text_request(
        request_id, tokens or [1, 2], max_new_tokens=2, reuse_cache=reuse_cache
    )
    async with protocol.master_client(master_address) as master:
        route = await master.schedule(request)
    assert route.success and route.enqueued_by_master, route
    return await fetch_routed_output(protocol, route, request_id, 2)


def routed_prefill_identity(route):
    (prefill,) = [worker for worker in route.server_status if worker.role == "PREFILL"]
    # Inflight diagnostics use WorkerIdentity's logical HTTP address, including
    # engine index zero for a single-engine endpoint.
    return f"{prefill.server_ip}:{prefill.http_port}@{prefill.engine_index}"


def routed_prefill_address(route):
    (worker,) = [worker for worker in route.server_status if worker.role == "PREFILL"]
    return f"{worker.server_ip}:{worker.grpc_port}"


async def fetch_routed_output(protocol, route, request_id, output_tokens):
    prefill_address = routed_prefill_address(route)
    async with protocol.engine_client(prefill_address) as prefill:
        await check_output_stream(prefill, request_id, output_tokens)
    return prefill_address


def schedule_text_requests(
    master, protocol, request_ids, tokens, *, output_tokens, timeout=8
):
    return [
        master.schedule(
            protocol.text_request(request_id, tokens, max_new_tokens=output_tokens),
            timeout=timeout,
        )
        for request_id in request_ids
    ]


async def read_request_states(master, request_ids, *, batch_ids=None):
    batch_ids = batch_ids if batch_ids is not None else {}
    return await asyncio.gather(
        *(
            master.get_request_state(request_id, batch_id=batch_ids.get(request_id, 0))
            for request_id in request_ids
        )
    )


async def read_finished_request_counts(engine):
    worker_status = await engine.worker_status()
    return Counter(task.request_id for task in worker_status.finished_task_list)


async def wait_for_request_state(master, request_id, expected_state, *, batch_id=0):
    return await wait_for(
        lambda: master.get_request_state(request_id, batch_id=batch_id),
        lambda reply: reply.found and reply.lifecycle.state == expected_state,
        f"request {request_id} to reach state {expected_state}",
    )


async def check_output_stream(prefill, request_id, output_tokens, *, timeout=5):
    return await check_generation_stream(
        prefill.fetch_response(request_id, timeout=timeout), request_id, output_tokens
    )


async def check_generation_stream(stream, request_id, output_tokens):
    frames = [frame async for frame in stream]
    assert frames
    assert all(frame.request_id == request_id for frame in frames), frames
    assert all(frame.error_info.error_code == 0 for frame in frames), frames
    outputs = [
        frame.flatten_output for frame in frames if frame.HasField("flatten_output")
    ]
    assert outputs, frames
    assert list(outputs[-1].finished) == [True], outputs
    assert sum(any(output.finished) for output in outputs) == 1, outputs
    assert outputs[-1].aux_info[0].output_len == output_tokens, outputs
