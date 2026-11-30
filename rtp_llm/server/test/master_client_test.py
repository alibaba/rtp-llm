import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

import grpc

from rtp_llm.config.exceptions import (
    AdmissionRejectReason,
    ExceptionType,
    FtRuntimeException,
)
from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2 import (
    HIGHER_PRIORITY_AHEAD,
    RESOURCE_EXHAUSTED,
    SAME_PRIORITY_AHEAD,
    SCHEDULE_FAILURE_REASON_UNSPECIFIED,
    FlexlbScheduleResponsePB,
    FlexlbServerStatusPB,
)
from rtp_llm.server.master_client import MasterClient


class _FakeMasterConfig:
    master_max_connect_pool_size = 4
    master_session_timeout_s = 1
    master_default_timeout_ms = 3600000


class _FakeHostService:
    def get_master_addr(self):
        return "master:1234"

    def get_slave_addr(self):
        return None

    def can_omit_generate_input(self, addr: str) -> bool:
        return False


class _FakeHostServiceWithSlave(_FakeHostService):
    def get_slave_addr(self):
        return "slave:1234"


class _FakeGenerateConfig:
    max_new_tokens = 17
    num_beams = 2
    force_disable_sp_run = True
    ttft_timeout_ms = 3000
    timeout_ms = -1
    traffic_reject_priority = 12


class _FakeInput:
    prompt_length = 5

    def __init__(self, headers=None):
        self.generate_config = _FakeGenerateConfig()
        self.headers = {"x-request-id": "req-1"} if headers is None else headers


class _CaptureMasterClient(MasterClient):
    def __init__(self):
        super().__init__(
            host_service=_FakeHostService(),
            master_config=_FakeMasterConfig(),
        )
        self.calls = []

    async def _send_schedule_request(self, addr, request_pb, timeout_s, request_id):
        self.calls.append(
            {
                "addr": addr,
                "request_pb": request_pb,
                "timeout_s": timeout_s,
                "request_id": request_id,
            }
        )
        return FlexlbScheduleResponsePB(
            success=True,
            code=200,
            server_status=[
                FlexlbServerStatusPB(
                    role="PREFILL",
                    server_ip="10.0.0.7",
                    http_port=8080,
                    grpc_port=9000,
                )
            ],
            enqueued_by_master=True,
        )


class _DeadlineMasterClient(MasterClient):
    def __init__(self):
        super().__init__(
            host_service=_FakeHostServiceWithSlave(),
            master_config=_FakeMasterConfig(),
        )
        self.calls = []

    async def _send_schedule_request(self, addr, request_pb, timeout_s, request_id):
        self.calls.append(addr)
        raise FtRuntimeException(
            ExceptionType.DEADLINE_EXCEEDED, "schedule deadline exceeded"
        )


class _RejectingMasterClient(MasterClient):
    def __init__(self, code, reason, *, include_reason=True):
        super().__init__(
            host_service=_FakeHostService(),
            master_config=_FakeMasterConfig(),
        )
        self.code = code
        self.reason = reason
        self.include_reason = include_reason

    async def _send_schedule_request(self, addr, request_pb, timeout_s, request_id):
        fields = {
            "code": int(self.code),
            "error_message": "private scheduler diagnostic",
            "queue_length": 3,
        }
        if self.include_reason:
            fields["admission_reject_reason"] = int(self.reason)
        return SimpleNamespace(**fields)


class _FakeInputPB:
    def SerializeToString(self):
        return b"serialized-input"


class MasterClientBatchPayloadTest(unittest.IsolatedAsyncioTestCase):

    async def test_selected_vit_round_trips_optional_engine_index(self):
        for index in (None, 0, 1):
            with self.subTest(index=index):
                status = FlexlbServerStatusPB(
                    role="VIT",
                    server_ip="127.0.0.1",
                    http_port=8000,
                    grpc_port=8001,
                    worker_generation=42,
                )
                if index is not None:
                    status.engine_index = index
                client = _CaptureMasterClient()
                client._send_schedule_request = AsyncMock(
                    return_value=FlexlbScheduleResponsePB(
                        success=True, code=200, server_status=[status]
                    )
                )
                args = dict(
                    block_cache_keys=[],
                    cache_key_block_size=64,
                    input=_FakeInput(),
                    request_id=99,
                )
                first = await client.get_backend_role_addrs(**args, vit_only=True)
                await client.get_backend_role_addrs(
                    **args, selected_vit=first.result["server_status"][0]
                )
                sent = client._send_schedule_request.call_args.args[1].selected_vit
                self.assertEqual(sent, status)

    async def test_optional_payload_is_lazy_and_retried_once_after_batch_rejection(
        self,
    ):
        client = _CaptureMasterClient()
        client.host_service.can_omit_generate_input = lambda addr: addr == "master:1234"
        build_input = Mock(return_value=_FakeInputPB())
        success = FlexlbScheduleResponsePB(success=True, code=200)
        reject = FlexlbScheduleResponsePB(code=8409)
        send = AsyncMock(side_effect=[reject, success])
        client._send_schedule_request = send
        args = dict(
            block_cache_keys=[1],
            cache_key_block_size=128,
            input=_FakeInput(),
            request_id=99,
            input_pb_factory=build_input,
        )
        self.assertTrue((await client.get_backend_role_addrs(**args)).is_ok)
        self.assertEqual(send.await_count, 2)
        first, retry = (call.args for call in send.await_args_list)
        self.assertEqual(first[0], retry[0])
        self.assertEqual(first[1].request_id, retry[1].request_id)
        self.assertEqual(first[1].generate_input, b"")
        self.assertEqual(retry[1].generate_input, b"serialized-input")
        self.assertLess(retry[2], first[2])
        build_input.assert_called_once()

        for response in (
            success,
            FlexlbScheduleResponsePB(code=8409, enqueued_by_master=True),
            FlexlbScheduleResponsePB(code=8409, lifecycle={"request_id": 99}),
        ):
            send.reset_mock(side_effect=True)
            send.return_value = response
            build_input.reset_mock()
            if response.success:
                await client.get_backend_role_addrs(**args)
            else:
                with self.assertRaises(FtRuntimeException):
                    await client.get_backend_role_addrs(**args)
            self.assertEqual(send.await_count, 1)
            build_input.assert_not_called()

    def test_python_reason_enum_matches_schedule_wire_values(self):
        self.assertEqual(
            int(AdmissionRejectReason.UNSPECIFIED),
            SCHEDULE_FAILURE_REASON_UNSPECIFIED,
        )
        self.assertEqual(
            int(AdmissionRejectReason.HIGHER_PRIORITY_AHEAD),
            HIGHER_PRIORITY_AHEAD,
        )
        self.assertEqual(
            int(AdmissionRejectReason.SAME_PRIORITY_AHEAD),
            SAME_PRIORITY_AHEAD,
        )
        self.assertEqual(
            int(AdmissionRejectReason.RESOURCE_EXHAUSTED),
            RESOURCE_EXHAUSTED,
        )

    async def test_schedule_overload_preserves_channel_and_does_not_retry_slave(self):
        client = MasterClient(
            host_service=_FakeHostServiceWithSlave(), master_config=_FakeMasterConfig()
        )
        schedule = AsyncMock(
            side_effect=grpc.aio.AioRpcError(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                grpc.aio.Metadata(),
                grpc.aio.Metadata(),
                details="FlexLB gRPC executor saturated",
            )
        )
        with patch(
            "rtp_llm.server.master_client.FlexlbServiceStub",
            return_value=SimpleNamespace(Schedule=schedule),
        ), patch.object(client, "_get_channel") as channel, patch.object(
            client, "_close_channel", new_callable=AsyncMock
        ) as close_channel:
            with self.assertRaises(FtRuntimeException) as raised:
                await client.get_backend_role_addrs(
                    block_cache_keys=[1],
                    cache_key_block_size=128,
                    input=_FakeInput(),
                    request_id=99,
                )

        self.assertEqual(
            raised.exception.exception_type, ExceptionType.RESOURCE_EXHAUSTED
        )
        self.assertEqual(
            raised.exception.admission_reject_reason,
            AdmissionRejectReason.RESOURCE_EXHAUSTED,
        )
        self.assertEqual(raised.exception.message, "FlexLB gRPC executor saturated")
        channel.assert_called_once_with(client._get_grpc_target("master:1234"))
        close_channel.assert_not_awaited()
        schedule.assert_awaited_once()

    async def test_schedule_connection_failure_still_tries_slave(self):
        client = MasterClient(
            host_service=_FakeHostServiceWithSlave(), master_config=_FakeMasterConfig()
        )
        schedule = AsyncMock(
            side_effect=[
                grpc.aio.AioRpcError(
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.aio.Metadata(),
                    grpc.aio.Metadata(),
                ),
                FlexlbScheduleResponsePB(success=True, code=200),
            ]
        )
        with patch(
            "rtp_llm.server.master_client.FlexlbServiceStub",
            return_value=SimpleNamespace(Schedule=schedule),
        ), patch.object(client, "_get_channel") as channel, patch.object(
            client, "_close_channel", new_callable=AsyncMock
        ) as close_channel:
            response = await client.get_backend_role_addrs(
                block_cache_keys=[1],
                cache_key_block_size=128,
                input=_FakeInput(),
                request_id=99,
            )

        self.assertTrue(response.is_ok)
        master_target = client._get_grpc_target("master:1234")
        slave_target = client._get_grpc_target("slave:1234")
        self.assertEqual(
            channel.call_args_list, [call(master_target), call(slave_target)]
        )
        close_channel.assert_awaited_once_with(master_target)

    async def test_transport_failure_after_resend_does_not_try_slave(self):
        client = MasterClient(
            host_service=_FakeHostServiceWithSlave(), master_config=_FakeMasterConfig()
        )
        client.host_service.can_omit_generate_input = lambda addr: addr == "master:1234"
        schedule = AsyncMock(
            side_effect=[
                FlexlbScheduleResponsePB(
                    code=ExceptionType.MASTER_GENERATE_INPUT_REQUIRED
                ),
                grpc.aio.AioRpcError(
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.aio.Metadata(),
                    grpc.aio.Metadata(),
                ),
            ]
        )
        with patch(
            "rtp_llm.server.master_client.FlexlbServiceStub",
            return_value=SimpleNamespace(Schedule=schedule),
        ), patch.object(client, "_get_channel") as channel, patch.object(
            client, "_close_channel", new_callable=AsyncMock
        ):
            with self.assertRaises(FtRuntimeException) as raised:
                await client.get_backend_role_addrs(
                    block_cache_keys=[1],
                    cache_key_block_size=128,
                    input=_FakeInput(),
                    request_id=99,
                    input_pb_factory=_FakeInputPB,
                )

        self.assertEqual(
            raised.exception.exception_type, ExceptionType.RPC_FINISH_FAILED
        )
        self.assertEqual(
            raised.exception.message,
            "FlexLB schedule transport failed after resending GenerateInput",
        )
        self.assertEqual(schedule.await_count, 2)
        master_target = client._get_grpc_target("master:1234")
        self.assertEqual(
            channel.call_args_list, [call(master_target), call(master_target)]
        )
        initial, resent = (attempt.args[0] for attempt in schedule.await_args_list)
        self.assertEqual(initial.request_id, resent.request_id)
        self.assertEqual(initial.generate_input, b"")
        self.assertEqual(resent.generate_input, b"serialized-input")

    async def test_schedule_payload_contains_batch_fields_and_pb(self):
        client = _CaptureMasterClient()

        response = await client.get_backend_role_addrs(
            block_cache_keys=[1, 2, 3],
            cache_key_block_size=1024,
            input=_FakeInput(),
            request_id=99,
            input_pb_factory=_FakeInputPB,
        )

        self.assertTrue(response.is_ok)
        self.assertTrue(response.enqueued_by_master)
        self.assertEqual(response.role_addrs[0].ip, "10.0.0.7")

        call = client.calls[0]
        request_pb = call["request_pb"]
        self.assertEqual(call["addr"], "master:1234")
        self.assertEqual(call["timeout_s"], 3.0)
        self.assertEqual(call["request_id"], 99)
        self.assertEqual(list(request_pb.block_cache_keys), [1, 2, 3])
        self.assertEqual(request_pb.seq_len, 5)
        self.assertEqual(request_pb.generate_timeout, 3000)
        self.assertEqual(request_pb.request_id, 99)
        self.assertEqual(request_pb.max_new_tokens, 17)
        self.assertEqual(request_pb.num_beams, 2)
        self.assertTrue(request_pb.force_disable_sp_run)
        self.assertEqual(request_pb.generate_input, b"serialized-input")
        self.assertEqual(request_pb.cache_key_block_size, 1024)
        self.assertEqual(request_pb.priority, 50)

    async def test_schedule_payload_priority_from_qos_header(self):
        client = _CaptureMasterClient()

        await client.get_backend_role_addrs(
            block_cache_keys=[1],
            cache_key_block_size=1024,
            input=_FakeInput(headers={"x-dashscope-inner-qos-level": "70"}),
            request_id=101,
            input_pb_factory=_FakeInputPB,
        )

        self.assertEqual(client.calls[0]["request_pb"].priority, 70)

    async def test_schedule_payload_priority_defaults_when_header_missing(self):
        client = _CaptureMasterClient()

        await client.get_backend_role_addrs(
            block_cache_keys=[1],
            cache_key_block_size=1024,
            input=_FakeInput(headers={}),
            request_id=102,
            input_pb_factory=_FakeInputPB,
        )

        self.assertEqual(client.calls[0]["request_pb"].priority, 50)

    async def test_schedule_payload_priority_invalid_header_no_raise(self):
        client = _CaptureMasterClient()

        response = await client.get_backend_role_addrs(
            block_cache_keys=[1],
            cache_key_block_size=1024,
            input=_FakeInput(headers={"x-dashscope-inner-qos-level": "high"}),
            request_id=103,
            input_pb_factory=_FakeInputPB,
        )

        self.assertTrue(response.is_ok)
        self.assertEqual(client.calls[0]["request_pb"].priority, 50)

    async def test_schedule_deadline_does_not_retry_slave(self):
        client = _DeadlineMasterClient()

        with self.assertRaises(FtRuntimeException) as raised:
            await client.get_backend_role_addrs(
                block_cache_keys=[1],
                cache_key_block_size=1024,
                input=_FakeInput(),
                request_id=100,
                input_pb_factory=_FakeInputPB,
            )

        self.assertEqual(
            raised.exception.exception_type, ExceptionType.DEADLINE_EXCEEDED
        )
        self.assertEqual(client.calls, ["master:1234"])

    async def test_schedule_failure_preserves_typed_admission_reason(self):
        cases = (
            (
                ExceptionType.PRIORITY_ADMISSION_REJECTED,
                AdmissionRejectReason.HIGHER_PRIORITY_AHEAD,
            ),
            (
                ExceptionType.PRIORITY_ADMISSION_REJECTED,
                AdmissionRejectReason.SAME_PRIORITY_AHEAD,
            ),
            (
                ExceptionType.RESOURCE_EXHAUSTED,
                AdmissionRejectReason.RESOURCE_EXHAUSTED,
            ),
            (
                ExceptionType.ADMISSION_UNAVAILABLE,
                AdmissionRejectReason.UNSPECIFIED,
            ),
        )
        for exception_type, reason in cases:
            with self.subTest(exception_type=exception_type, reason=reason):
                client = _RejectingMasterClient(exception_type, reason)
                with self.assertRaises(FtRuntimeException) as raised:
                    await client.get_backend_role_addrs(
                        block_cache_keys=[1],
                        cache_key_block_size=1024,
                        input=_FakeInput(),
                        request_id=104,
                        input_pb_factory=_FakeInputPB,
                    )

                self.assertEqual(exception_type, raised.exception.exception_type)
                self.assertEqual(
                    reason,
                    raised.exception.admission_reject_reason,
                )
                self.assertEqual(
                    "private scheduler diagnostic",
                    raised.exception.message,
                )

    async def test_missing_reason_field_falls_back_to_unspecified(self):
        client = _RejectingMasterClient(
            ExceptionType.ADMISSION_UNAVAILABLE,
            AdmissionRejectReason.UNSPECIFIED,
            include_reason=False,
        )

        with self.assertRaises(FtRuntimeException) as raised:
            await client.get_backend_role_addrs(
                block_cache_keys=[1],
                cache_key_block_size=1024,
                input=_FakeInput(),
                request_id=105,
                input_pb_factory=_FakeInputPB,
            )

        self.assertEqual(
            AdmissionRejectReason.UNSPECIFIED,
            raised.exception.admission_reject_reason,
        )

    async def test_unknown_reason_is_preserved_as_invalid(self):
        client = _RejectingMasterClient(
            ExceptionType.PRIORITY_PREEMPTED,
            999,
        )

        with self.assertRaises(FtRuntimeException) as raised:
            await client.get_backend_role_addrs(
                block_cache_keys=[1],
                cache_key_block_size=1024,
                input=_FakeInput(),
                request_id=106,
                input_pb_factory=_FakeInputPB,
            )

        self.assertEqual(
            AdmissionRejectReason.INVALID,
            raised.exception.admission_reject_reason,
        )


if __name__ == "__main__":
    unittest.main()
