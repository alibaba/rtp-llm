import asyncio
import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

import grpc
import numpy as np
import torch

import rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 as pb2
import rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc as pb2_grpc
from rtp_llm.async_decoder_engine.embedding.interface import EngineInputs, EngineOutputs
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.models.downstream_modules.utils import create_custom_module
from rtp_llm.ops import RoleType
from rtp_llm.server.host_service import HostService, HostServiceArgs
from rtp_llm.utils.grpc_host_channel_pool import GrpcHostChannelPool
from rtp_llm.utils.grpc_util import trans_from_tensor


def tensor_pb_to_torch(tensor_pb) -> Optional[torch.Tensor]:
    data_type = tensor_pb.data_type
    shape = list(tensor_pb.shape)
    if data_type == tensor_pb.DataType.FP32:
        dtype = torch.float32
        buffer = tensor_pb.fp32_data
    elif data_type == tensor_pb.DataType.INT32:
        dtype = torch.int32
        buffer = tensor_pb.int32_data
    elif data_type == tensor_pb.DataType.FP16:
        dtype = torch.float16
        buffer = tensor_pb.fp16_data
    elif data_type == tensor_pb.DataType.BF16:
        dtype = torch.bfloat16
        buffer = tensor_pb.bf16_data
    else:
        logging.warning(f"Unsupported data type: {data_type}")
        return None
    if not buffer:
        logging.warning("Empty data buffer")
        return None
    try:
        torch_tensor = torch.frombuffer(buffer, dtype=dtype).clone().reshape(shape)
        return torch_tensor
    except Exception as e:
        logging.warning(f"Failed to convert buffer to tensor: {e}")
        return None


class EmbeddingEndpoint(object):
    _health_channel: Optional[grpc.aio.Channel] = None
    options: Tuple[Tuple[str, Any], ...] = ()

    def __init__(
        self,
        model_config,
        grpc_config,
        server_config,
        tokenizer: BaseTokenizer,
    ):
        self.renderer = create_custom_module(model_config, tokenizer).renderer
        # 创建到服务器的连接
        self.address = f"localhost:{server_config.embedding_rpc_server_port}"
        logging.info(f"embedding endpoint connect to rpc addresses: {self.address}")
        self.options = []
        client_config = grpc_config.get_client_config()
        if client_config is not None:
            for key, value in client_config.items():
                self.options.append((key, value))
        existing = {k for k, _ in self.options}
        for k, v in (
            ("grpc.initial_reconnect_backoff_ms", 200),
            ("grpc.min_reconnect_backoff_ms", 200),
            ("grpc.max_reconnect_backoff_ms", 1000),
        ):
            if k not in existing:
                self.options.append((k, v))
        host_args = HostServiceArgs.create_from_env()
        self.host_service = HostService(host_args)
        logging.info(f"embedding endpoint grpc options: {self.options}")
        # Reuse channels across requests: creating a new aio channel per request
        # leaks C-core resources over time and causes RSS growth.
        self._channel_pool = GrpcHostChannelPool(
            options=self.options, cleanup_interval=60
        )
        self._health_channel: Optional[grpc.aio.Channel] = None

    async def _close_health_channel(self) -> None:
        ch, self._health_channel = self._health_channel, None
        if ch is not None:
            try:
                await ch.close()
            except Exception as e:
                logging.warning("Failed to close embedding health channel: %s", e)

    async def health_check(self) -> bool:
        """Liveness probe for the embedding backend over gRPC."""
        if self._health_channel is None:
            self._health_channel = grpc.aio.insecure_channel(self.address, options=list(self.options))
        try:
            stub = pb2_grpc.EmbeddingRpcServiceStub(self._health_channel)
            await stub.health(pb2.EmbeddingHealthRequestPB(request_id=0), timeout=3)
            return True
        except Exception as e:
            logging.warning("embedding backend health check failed: %s", e)
            await self._close_health_channel()
            return False

    async def start_profile(self, req: Any) -> Dict[str, Any]:
        try:
            if isinstance(req, str):
                req = json.loads(req)
            req = req or {}
            request = pb2.StartProfileRequestPB(
                trace_name=str(req.get("trace_name", "")),
                start_step=int(req.get("start_step", 0)),
                num_steps=int(req.get("num_steps", 0)),
                profile_light=req["profile_light"] if "profile_light" in req else False,
                enable_all_rank=self._as_bool(
                    req.get("enable_all_rank", req.get("all_tp", False))
                ),
            )
            channel = await self._channel_pool.get(self.address)
            stub = pb2_grpc.EmbeddingRpcServiceStub(channel)
            await stub.StartProfile(request, timeout=3)
            return {"status": "ok"}
        except Exception as e:
            logging.error("Start embedding profile failed: %s", e)
            return {"error": f"Failed to start profile: {e}"}

    async def close(self) -> None:
        await self._close_health_channel()
        await self._channel_pool.close()

    async def embedding(
        self, request: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        if isinstance(request, str):
            request = json.loads(request)
        try:
            profile_config = self._extract_profile_config(request)
            formate_request = self.renderer.render_request(request)
            batch_input = self.renderer.create_input(formate_request)
        except Exception as e:
            raise FtRuntimeException(ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e))
        try:
            batch_output = await self.generate_embeddings(batch_input, profile_config)
            response = await self.renderer.render_response(
                formate_request, batch_input, batch_output
            )
            logable_response = await self.renderer.render_log_response(response)
        except Exception as e:
            raise FtRuntimeException(ExceptionType.EXECUTION_EXCEPTION, str(e))
        return response, logable_response

    @staticmethod
    def _as_bool(value, default=False):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes")
        return bool(value) if value is not None else default

    @staticmethod
    def _extract_profile_config(request: Dict[str, Any]) -> Dict[str, Any]:
        def as_dict(value):
            return value if isinstance(value, dict) else {}

        def as_int(value, default=1):
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        extra_configs = as_dict(request.get("extra_configs"))
        generate_config = as_dict(request.get("generate_config"))
        config = {**extra_configs, **generate_config}
        return {
            "gen_timeline": EmbeddingEndpoint._as_bool(
                config.get("gen_timeline", False)
            ),
            "profile_light": (
                EmbeddingEndpoint._as_bool(config["profile_light"])
                if "profile_light" in config
                else False
            ),
            "profile_step": as_int(config.get("profile_step", 1)),
            "profile_trace_name": re.sub(
                r"[^A-Za-z0-9_-]", "", str(config.get("profile_trace_name", ""))
            ),
        }

    async def generate_embeddings(
        self, input: EngineInputs, profile_config: Optional[Dict[str, Any]] = None
    ):
        output = EngineOutputs(outputs=None, input_length=0)
        await self.generate_embeddings_grpc(input, output, profile_config)
        return output

    async def generate_embeddings_grpc(
        self,
        input: EngineInputs,
        output: EngineOutputs,
        profile_config: Optional[Dict[str, Any]] = None,
    ):
        profile_config = profile_config or {}
        channel = await self._channel_pool.get(self.address)
        stub = pb2_grpc.EmbeddingRpcServiceStub(channel)
        multimodal_features = []

        vit_role_addr = ""
        if input.multimodal_inputs and self.host_service:
            role_addrs = self.host_service.get_backend_role_addrs([RoleType.VIT])
            if role_addrs:
                vit_role_addr = role_addrs[0].ip + ":" + str(role_addrs[0].grpc_port)

        for feature in input.multimodal_inputs:
            preprocess_config = pb2.MMPreprocessConfigPB(
                width=feature.mm_preprocess_config.width,
                height=feature.mm_preprocess_config.height,
                min_pixels=feature.mm_preprocess_config.min_pixels,
                max_pixels=feature.mm_preprocess_config.max_pixels,
                fps=feature.mm_preprocess_config.fps,
                min_frames=feature.mm_preprocess_config.min_frames,
                max_frames=feature.mm_preprocess_config.max_frames,
                crop_positions=feature.mm_preprocess_config.crop_positions,
                mm_timeout_ms=feature.mm_preprocess_config.mm_timeout_ms,
                max_long_side_pixel=(feature.mm_preprocess_config.max_long_side_pixel),
            )
            multimodal_features.append(
                pb2.MultimodalInputPB(
                    multimodal_type=feature.mm_type,
                    multimodal_url=feature.url,
                    multimodal_tensor=trans_from_tensor(feature.tensor),
                    mm_preprocess_config=preprocess_config,
                )
            )
        request = pb2.EmbeddingInputPB(
            token_ids=input.token_ids.tolist(),  # 示例token ids
            token_type_ids=input.token_type_ids.tolist(),  # 示例segment ids
            input_lengths=input.input_lengths.tolist(),  # 输入长度
            request_id=1,  # 唯一请求ID
            multimodal_features=multimodal_features,
            vit_role_addr=vit_role_addr,
            gen_timeline=profile_config.get("gen_timeline", False),
            profile_light=(
                profile_config["profile_light"]
                if "profile_light" in profile_config
                else False
            ),
            profile_step=profile_config.get("profile_step", 1),
            profile_trace_name=profile_config.get("profile_trace_name", ""),
        )
        try:
            response = await stub.embedding(request)
            if response.output_is_tensor:
                tensor_pb = response.output_t
                result = tensor_pb_to_torch(tensor_pb)
            else:
                result = []
                for output_map_iter in response.output_map:
                    tensor_map = {}
                    for key, tensor_pb in output_map_iter.items():
                        torch_tensor = tensor_pb_to_torch(tensor_pb)
                        tensor_map[key] = torch_tensor
                    result.append(tensor_map)
            output.outputs = result
            output.input_length = input.input_length
            return result
        except grpc.RpcError as e:
            logging.warning(f"RPC failed: {e.code()}: {e.details()}")
            raise
