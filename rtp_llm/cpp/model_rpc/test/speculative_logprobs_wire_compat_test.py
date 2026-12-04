"""Request-scoped SP logprobs compatibility over localhost aio gRPC."""

import asyncio
import os
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import patch

import grpc
import torch

from rtp_llm.config.exceptions import ExceptionType as ET, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ReturnAllProbsMode as PM
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc as rpc
from rtp_llm.ops import (
    PDSepConfig,
    RoleType,
    SpeculativeExecutionConfig,
    SpeculativeType,
)
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor
from rtp_llm.utils.base_model_datatypes import GenerateInput
from rtp_llm.utils.grpc_util import trans_from_tensor


def _out_pb(mode=PM.NONE, *, finished=True):
    resp = pb.GenerateOutputsPB()
    out = resp.flatten_output
    out.finished.append(finished)
    out.output_ids.CopyFrom(trans_from_tensor(torch.tensor([[[3]]], dtype=torch.int32)))
    if mode != PM.NONE:
        p = [0.1, 0.2, 0.3, 0.4] if mode == 1 else [0.4, 0.3, 0.2, 0.1]
        out.all_probs.CopyFrom(
            trans_from_tensor(torch.tensor([[p]], dtype=torch.float32))
        )
    return resp


class _Peer(rpc.RpcServiceServicer):
    def __init__(self, *, new=False, fail_first=False):
        self.new, self.fail_first = new, fail_first
        self.inputs, self.calls, self.unsafe = [], 0, 0
        self.cancelled, self.release = asyncio.Event(), asyncio.Event()

    def _mode(self, cfg):
        if self.new and cfg.speculative_return_all_probs_mode in (2, 3):
            return cfg.speculative_return_all_probs_mode - 1
        return cfg.return_all_probs_mode - 1 if cfg.return_all_probs_mode else 0

    async def GenerateStreamCall(self, req, context):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "unavailable")
        self.inputs.append(req)
        m = self._mode(req.generate_config)
        if not self.new and not req.generate_config.force_disable_sp_run and m:
            self.unsafe += 1
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "unsafe SP")
        if self.new or not req.generate_config.speculative_return_all_probs_mode:
            yield _out_pb(m)
            return
        try:
            yield _out_pb(finished=False)
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def BatchGenerateCall(self, req, context):
        resp = pb.BatchGenerateOutputsPB()
        for item in req.inputs:
            self.inputs.append(item)
            resp.results.add().final_output.CopyFrom(
                _out_pb(self._mode(item.generate_config))
            )
        return resp


@asynccontextmanager
async def _serve(peer):
    srv = grpc.aio.server()
    rpc.add_RpcServiceServicer_to_server(peer, srv)
    port = srv.add_insecure_port("127.0.0.1:0")
    await srv.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        peer.release.set()
        await srv.stop(None)


def _req(mode, rid=1):
    cfg = GenerateConfig(max_new_tokens=1, top_k=1, timeout_ms=2000)
    cfg.is_streaming, cfg.return_all_probs = True, mode
    t = torch.tensor([1, 2], dtype=torch.int32)
    return GenerateInput(request_id=rid, token_ids=t, mm_inputs=[], generate_config=cfg)


async def _consume(v, req):
    s = await v.enqueue(req)
    try:
        return [x async for x in s]
    finally:
        await s.aclose()


class SpeculativeLogprobsWireCompatTest(unittest.IsolatedAsyncioTestCase):
    def _visitor(self, addr):
        cfg = SpeculativeExecutionConfig()
        cfg.model_type, cfg.type = "kimi_k3_mtp", SpeculativeType.MTP
        pd = PDSepConfig()
        pd.role_type, pd.max_rpc_timeout_ms = RoleType.PDFUSION, 2000
        with patch.dict(os.environ, {"MODEL_SERVICE_CONFIG": ""}):
            v = BackendRPCServerVisitor(64, 8, pd, [addr], sp_config=cfg)
        v.pd_route_retry_on_unavailable = 0
        self.addAsyncCleanup(v.close)
        return v

    async def test_legacy_new_batch_and_retry_wire_compat(self):
        legacy = _Peer(new=False)
        async with _serve(legacy) as addr:
            v = self._visitor(addr)
            with self.assertRaises(FtRuntimeException) as err:
                await _consume(v, _req(PM.ORIGINAL))
            self.assertEqual(err.exception.exception_type, ET.UNSUPPORTED_OPERATION)
            sp_m = legacy.inputs[0].generate_config.speculative_return_all_probs_mode
            self.assertEqual((legacy.unsafe, sp_m), (0, 3))
            await asyncio.wait_for(legacy.cancelled.wait(), 1)
            ok = await _consume(v, _req(PM.NONE, 2))
            self.assertEqual(ok[0].generate_outputs[0].output_ids.tolist(), [[3]])

        peer = _Peer(new=True)
        async with _serve(peer) as addr:
            v, reqs = self._visitor(addr), []
            for mode in (PM.DEFAULT, PM.ORIGINAL):
                req = _req(mode, mode)
                v.check_sp_supported(req)
                reqs.append(
                    replace(
                        req, generate_config=req.generate_config.model_copy(deep=True)
                    )
                )
            for req, wire, out in zip(reqs, peer.inputs, await v.batch_enqueue(reqs)):
                sp_m = wire.generate_config.speculative_return_all_probs_mode
                self.assertEqual(sp_m, req.generate_config.return_all_probs + 1)
                self.assertIsNotNone(out.generate_outputs[0].all_probs)

        rp = _Peer(fail_first=True)
        async with _serve(rp) as addr:
            v = self._visitor(addr)
            v.pd_route_retry_on_unavailable = 1
            v.set_request_id_factory(lambda: 2)
            with self.assertRaises(FtRuntimeException) as err:
                await _consume(v, _req(PM.DEFAULT))
            self.assertEqual(
                (rp.calls, err.exception.exception_type), (2, ET.CONNECT_FAILED)
            )


if __name__ == "__main__":
    unittest.main()
