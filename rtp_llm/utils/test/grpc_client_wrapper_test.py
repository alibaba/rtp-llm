import unittest

import grpc

import rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 as pb2
from rtp_llm.utils.grpc_client_wrapper import GrpcClientWrapper

_REQUEST = {"auth_token": "test-secret", "dump_id": "dump-correlation-1"}


def _response(*world_ranks: int) -> pb2.TorchAllocatorDumpResponsePB:
    response = pb2.TorchAllocatorDumpResponsePB()
    for world_rank in world_ranks:
        result = response.results.add()
        result.world_rank = world_rank
        result.dp_rank = world_rank // 2
        result.tp_rank = world_rank % 2
        result.local_rank = world_rank
        result.pid = 1000 + world_rank
        result.success = True
        result.dump_id = _REQUEST["dump_id"]
        result.file_path = f"/logs/oom_allocator_rank_{world_rank}.log"
    return response


class _Stub:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0
        self.requests = []

    async def DumpTorchAllocator(self, request, timeout):
        self.calls += 1
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.response


class GrpcClientWrapperTest(unittest.IsolatedAsyncioTestCase):
    async def test_dump_torch_allocator_fans_out_all_dp_roots(self):
        client = GrpcClientWrapper(
            server_port=10000,
            dp_addresses=["dp0:10000", "dp1:10000"],
        )
        stubs = {
            "dp0:10000": _Stub(_response(0, 1)),
            "dp1:10000": _Stub(_response(2, 3)),
        }

        async def ensure_connection(address):
            client._dp_stubs[address] = stubs[address]

        client._ensure_dp_connection = ensure_connection
        result = await client.dump_torch_allocator(_REQUEST)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["backends"]), 4)
        self.assertEqual(result["errors"], [])
        self.assertEqual(
            {backend["world_rank"] for backend in result["backends"]},
            {0, 1, 2, 3},
        )
        self.assertEqual(stubs["dp0:10000"].calls, 1)
        self.assertEqual(stubs["dp1:10000"].calls, 1)
        for stub in stubs.values():
            self.assertEqual(stub.requests[0].auth_token, _REQUEST["auth_token"])
            self.assertEqual(stub.requests[0].dump_id, _REQUEST["dump_id"])
        self.assertEqual(
            {backend["dump_id"] for backend in result["backends"]},
            {_REQUEST["dump_id"]},
        )

    async def test_dump_torch_allocator_preserves_partial_results(self):
        client = GrpcClientWrapper(
            server_port=10000,
            dp_addresses=["dp0:10000", "dp1:10000"],
        )
        stubs = {
            "dp0:10000": _Stub(_response(0, 1)),
            "dp1:10000": _Stub(error=RuntimeError("backend unavailable")),
        }

        async def ensure_connection(address):
            client._dp_stubs[address] = stubs[address]

        client._ensure_dp_connection = ensure_connection
        result = await client.dump_torch_allocator(_REQUEST)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["backends"]), 2)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("dp1:10000", result["errors"][0])

    async def test_dump_torch_allocator_reports_backend_dump_failure(self):
        response = _response(0)
        response.results[0].success = False
        response.results[0].error = "snapshot failed"
        client = GrpcClientWrapper(server_port=10000, dp_addresses=["dp0:10000"])
        stub = _Stub(response)

        async def ensure_connection(address):
            client._dp_stubs[address] = stub

        client._ensure_dp_connection = ensure_connection
        result = await client.dump_torch_allocator(_REQUEST)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["backends"]), 1)
        self.assertEqual(result["errors"], ["dp0:10000/world_rank=0: snapshot failed"])

    async def test_dump_torch_allocator_rejects_mismatched_dump_id(self):
        response = _response(0, 1)
        response.results[1].dump_id = "different-request"
        client = GrpcClientWrapper(server_port=10000, dp_addresses=["dp0:10000"])
        stub = _Stub(response)

        async def ensure_connection(address):
            client._dp_stubs[address] = stub

        client._ensure_dp_connection = ensure_connection
        result = await client.dump_torch_allocator(_REQUEST)

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["backends"], [])
        self.assertEqual(
            result["errors"],
            ["dp0:10000/world_rank=1: allocator dump response id mismatch"],
        )

    async def test_insert_kv_cache_validates_and_forwards_token_ids(self):
        client = GrpcClientWrapper(server_port=10000)

        class _InsertStub:
            def __init__(self, response=None, error=None):
                self.response = response
                self.error = error
                self.requests = []

            async def InsertKVCache(self, request):
                self.requests.append(request)
                if self.error is not None:
                    raise self.error
                return self.response

        async def ensure_connection():
            return None

        client._ensure_connection = ensure_connection
        stub = _InsertStub(
            pb2.InsertKVCacheResponsePB(
                inserted_tokens=8,
                inserted_blocks=2,
                already_cached_tokens=4,
            )
        )
        client.stub = stub

        bad_body = await client.insert_kv_cache("not-a-dict")
        self.assertEqual(bad_body["http_status"], 400)
        self.assertIn("error", bad_body)

        bad_bool = await client.insert_kv_cache({"token_ids": [1, True]})
        self.assertEqual(bad_bool["http_status"], 400)
        self.assertIn("error", bad_bool)

        ok = await client.insert_kv_cache(
            {"token_ids": [10, 20, 30, 40], "auth_token": "grpc-secret"}
        )
        self.assertEqual(
            ok,
            {
                "status": "ok",
                "inserted_tokens": 8,
                "inserted_blocks": 2,
                "already_cached_tokens": 4,
            },
        )
        self.assertEqual(list(stub.requests[0].token_ids), [10, 20, 30, 40])
        self.assertEqual(stub.requests[0].auth_token, "grpc-secret")

        client.stub = _InsertStub(
            error=grpc.aio.AioRpcError(
                grpc.StatusCode.UNAUTHENTICATED,
                initial_metadata=grpc.aio.Metadata(),
                trailing_metadata=grpc.aio.Metadata(),
                details="insertKVCache authentication failed",
            )
        )
        unauth = await client.insert_kv_cache({"token_ids": [1, 2]})
        self.assertEqual(unauth["http_status"], 401)
        self.assertIn("authentication failed", unauth["error"])

        client.stub = _InsertStub(
            error=grpc.aio.AioRpcError(
                grpc.StatusCode.FAILED_PRECONDITION,
                initial_metadata=grpc.aio.Metadata(),
                trailing_metadata=grpc.aio.Metadata(),
                details="remote cache enabled",
            )
        )
        failed = await client.insert_kv_cache({"token_ids": [1, 2]})
        self.assertEqual(failed["http_status"], 412)
        self.assertIn("remote cache enabled", failed["error"])


if __name__ == "__main__":
    unittest.main()
