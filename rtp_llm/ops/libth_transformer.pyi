from __future__ import annotations

import typing

import torch

__all__: list[str] = [
    "EmbeddingCppOutput",
    "MultimodalInput",
    "RtpEmbeddingOp",
    "RtpLLMOp",
    "TypedOutput",
    "build_xgrammar_tokenizer_info_json",
    "refresh_logger_after_scr",
    "resume_kmonitor_after_scr",
]


class EmbeddingCppOutput:
    output: TypedOutput

    def __init__(self) -> None: ...
    def setMapOutput(self, arg0: list[dict[str, torch.Tensor]]) -> None: ...
    def setTensorOutput(self, arg0: torch.Tensor) -> None: ...
class MultimodalInput:
    mm_type: int
    tensor: torch.Tensor
    url: str

    def __init__(self, url: str, tensor: torch.Tensor, mm_type: int) -> None: ...
class RtpEmbeddingOp:
    def __init__(self) -> None: ...
    def decode(
        self,
        token_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        input_lengths: torch.Tensor,
        request_id: int,
        multimodal_inputs: list[MultimodalInput],
    ) -> typing.Any: ...
    def init(
        self,
        model: typing.Any,
        engine_config: typing.Any,
        vit_config: typing.Any,
        mm_process_engine: typing.Any,
    ) -> None: ...
    def stop(self) -> None: ...
class RtpLLMOp:
    @staticmethod
    def mark_metrics_draining() -> None: ...
    def __init__(self) -> None: ...
    def init(
        self,
        model: typing.Any,
        engine_config: typing.Any,
        vit_config: typing.Any,
        mm_process_engine: typing.Any,
        propose_model: typing.Any,
        token_processor: typing.Any,
    ) -> None: ...
    def start_http_server(
        self,
        model_weights_loader: typing.Any,
        lora_infos: typing.Any,
        world_info: typing.Any,
        tokenizer: typing.Any,
        render: typing.Any,
    ) -> None: ...
    def start_rpc_server(self) -> None: ...
    def stop(self) -> None: ...
    def gpu_cache_tensors(self) -> list[torch.Tensor]: ...
    def update_runtime_endpoints(self, runtime_config: typing.Any) -> None: ...
class TypedOutput:
    isTensor: bool

    def __init__(self) -> None: ...
    @property
    def map(self) -> typing.Any: ...
    @map.setter
    def map(self, arg1: list[dict[str, torch.Tensor]]) -> None: ...
    @property
    def t(self) -> typing.Any: ...
    @t.setter
    def t(self, arg1: torch.Tensor) -> None: ...
def build_xgrammar_tokenizer_info_json(
    vocab: dict[str, int],
    backend_tokenizer_str: str,
    vocab_size: int,
    stop_token_ids: list[int],
) -> str: ...
def refresh_logger_after_scr(pod_ip: str) -> None: ...
def resume_kmonitor_after_scr() -> bool: ...
