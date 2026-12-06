from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

import torch
from pydantic import BaseModel


from rtp_llm.models_py.downstream_heads import (
    handler_role_name,
    handler_weight_mappings,
    unpack_handler_mapping,
)
from rtp_llm.utils.model_weight import CkptWeightInfo, identity, sp_id

if TYPE_CHECKING:
    from rtp_llm.async_decoder_engine.embedding.interface import EngineInputs, EngineOutputs
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
    from rtp_llm.ops import EmbeddingCppOutput

"""
用于多种多样的下游任务
"""


class CustomAtomicWeight:
    """Metadata descriptor for replicated downstream handler weights.

    Retained as a lightweight compatibility record so downstream handlers
    (including out-of-tree extensions) can declare checkpoint keys without
    importing the removed legacy model_loader package.
    """

    prefix = "__custom__."

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        process_fun: Callable[[List[torch.Tensor]], torch.Tensor] = identity,
        data_type: Optional[torch.dtype] = None,
        split_func: Optional[Callable[[torch.Tensor], torch.Tensor]] = sp_id,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.weights = weights
        self.process_fun = process_fun
        self.data_type = data_type
        self.split_func = split_func
        self.extra_kwargs = kwargs

    def _get_split_func(self):
        return self.split_func


class CustomModule(object):
    renderer: "CustomRenderer"
    handler: Optional["CustomHandler"] = None

    def __init__(self, config: ModelConfig, tokenizer: BaseTokenizer):
        self.config_ = config
        self.tokenizer_ = tokenizer

    def create_cpp_handler(self) -> Any:
        raise NotImplementedError("not support cpp handler")

    def get_renderer(self, request: Dict[str, Any]) -> "CustomRenderer":
        return self.renderer

    def get_handler(self) -> Optional["CustomHandler"]:
        return self.handler

    def checkpoint_weight_mappings(self):
        handler = self.handler
        if handler is None:
            return ()
        declared = (
            handler.checkpoint_weight_mappings()
            if issubclass(type(handler), CustomHandler)
            else ()
        )
        try:
            custom_info = handler.custom_weight_info
        except AttributeError:
            custom_info = None
        records = custom_info() if callable(custom_info) else ()
        if not records:
            return declared
        if declared:
            raise ValueError("Ambiguous custom handler checkpoint declarations")
        # Out-of-tree handlers may still describe identity copies using the
        # published extension record. Read its metadata only: never invoke
        # its loader, transform a tensor here, or fall back to another loader.
        result = []
        for record in records:
            if (
                type(record) is not CustomAtomicWeight
                or len(record.weights) != 1
                or type(record.weights[0]) is not CkptWeightInfo
                or record.process_fun is not identity
                or record.weights[0].merge_fun is not identity
                or record.split_func is not sp_id
            ):
                raise ValueError("Unsupported custom handler checkpoint transform")
            source = record.weights[0].tensor_name(None)
            handler_role_name(record.name)
            mapping = (
                (record.name, source, record.data_type)
                if record.data_type is not None
                else (record.name, source)
            )
            unpack_handler_mapping(mapping)
            result.append(mapping)
        return tuple(result)

    def init(self, weight):
        if self.handler is None:
            return
        self.handler.init(
            {
                handler_role_name(role): weight.get_global_weight(role)
                for role, _, _ in map(
                    unpack_handler_mapping, self.checkpoint_weight_mappings()
                )
            }
        )


class CustomHandler(object):
    def __init__(self, config: ModelConfig):
        self.config_ = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.need_post_process = False

    def checkpoint_weight_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for layer in self.checkpoint_projection_layers()
            for name in layer
            if name is not None
        )

    def checkpoint_weight_mappings(self) -> tuple:
        """Replicated (export role, checkpoint key[, dtype]) declarations.

        Override when a handler's stable role (e.g. "__custom__.score.weight")
        differs from a model's file key. init() receives the role without
        "__custom__."; the checkpoint name is used only for reading.
        """
        return handler_weight_mappings(self.checkpoint_weight_names())

    def checkpoint_projection_layers(self) -> tuple:
        """Optional ordered (checkpoint weight, optional bias) linear stack on hidden states."""
        return ()

    def custom_weight_info(self) -> tuple:
        """Optional legacy CustomAtomicWeight declarations for out-of-tree handlers."""
        return ()

    # for cpp
    def init_cpp_handler(self) -> None:
        pass

    def init(self, tensor_map: Dict[str, torch.Tensor]) -> None:
        pass

    # 输入:
    # input_ids: [token_len]
    # hidden_states: [token_len, hidden_size]
    # input_lengths: [batch_size]
    # 输出:
    # [batch_size], 由endpoint格式化返回
    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> Union[torch.Tensor, List[Any]]:
        raise NotImplementedError

    # specify required args for extended_forward
    def extend_forward_args(self) -> List[str]:
        return ["input_lengths", "input_ids", "hidden_states"]

    def select_token_position(
        self, input_ids: torch.Tensor, text_tokens_mask: Optional[torch.Tensor] = None
    ) -> int:
        """Select on expanded CPU prompt tokens; -1 opts out. Called once per request."""
        raise NotImplementedError

    # extended_forward
    # input_lengths: [batch_size]
    # input_ids: [token_len]
    # hidden_states: [token_len, hidden_size]
    # moe_gating: list of Optional[Tensor], with length = layer_num, [token_len, expert_num]
    def extend_forward(self, **kwargs: Any) -> Union[torch.Tensor, List[Any]]:
        return self.forward(
            input_lengths=kwargs["input_lengths"],
            input_ids=kwargs["input_ids"],
            hidden_states=kwargs["hidden_states"],
        )

    def post_process(
        self, request: Any, batch_output: EmbeddingCppOutput
    ) -> EmbeddingCppOutput:
        return batch_output


class CustomRenderer(object):
    def __init__(self, config: ModelConfig, tokenizer: BaseTokenizer):
        self.config_ = config
        self.tokenizer_ = tokenizer

    def render_request(self, request_json: Dict[str, Any]) -> BaseModel:
        raise NotImplementedError

    def create_input(self, request: BaseModel) -> EngineInputs:
        raise NotImplementedError

    async def render_response(
        self, request: BaseModel, inputs: EngineInputs, outputs: EngineOutputs
    ) -> Dict[str, Any]:
        raise NotImplementedError

    async def render_log_response(self, response: Dict[str, Any]):
        return response
