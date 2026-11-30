from dataclasses import dataclass, field
from enum import IntEnum
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch

from rtp_llm.config.generate_config import GenerateConfig, RoleAddr
from rtp_llm.ops import MultimodalInput

GENERATION_PREFILL_CUDA_GRAPH_STATUS_NOT_REQUESTED = "not_requested"

CustomOutput = Union[List[Union[float, int]], List[List[Union[float, int]]]]


class EmbeddingOutput:
    text_embedding: torch.Tensor
    extra_input: Optional[torch.Tensor]

    def __init__(
        self, text_embedding: torch.Tensor, extra_input: Optional[List[torch.Tensor]]
    ):
        self.text_embedding = text_embedding
        if extra_input:
            try:
                self.extra_input = torch.concat(extra_input)
                self.extra_input = torch.Tensor(self.extra_input.shape[1:])
            except:
                raise Exception("Extra input must have same shape except dim 0")
        else:
            self.extra_input = None


class MMUrlType(IntEnum):
    DEFAULT = 0
    IMAGE = 1
    VIDEO = 2
    AUDIO = 3
    TENSOR = 4
    IGRAPH = 5


class VitParameters:
    """Vit parameters for multimodal models."""

    # config includes origin vit config in ckpt/config.json
    config: Dict[str, Any]
    special_token_ids: Dict[str, Any]
    special_tokens: Dict[str, Any]
    vit_weights: Any
    preprocess_batch_size: int
    eval_param_count: Any
    eval_model_size: Any

    def __init__(self):
        self.config = {}
        self.special_token_ids = {}
        self.special_tokens = {}
        self.vit_weights = None
        self.preprocess_batch_size = 1
        self.eval_param_count = None
        self.eval_model_size = None


# single batch prompt input
@dataclass
class RequestInfo:
    frontend_ip: str = ""
    dash_ip: str = ""
    trace_id: str = ""
    request_id: str = ""
    source_role: str = ""


@dataclass
class MultimodalTokenExpansion:
    token_ids: Sequence[int]
    # (offset, length) in the expanded sequence, in ViT output segment order.
    spans: List[Tuple[int, int]]


@dataclass
class GenerateInput:
    request_id: int
    token_ids: torch.Tensor
    mm_inputs: List[MultimodalInput]
    generate_config: GenerateConfig
    tokenizer: Any = None  # TODO: remove this
    prefix_length: int = 0
    token_type_ids: List[int] = field(default_factory=list)
    group_size: int = 1
    group_id: int = -1  # Batch group ID for force batch grouping, -1 means not set
    v41_inputs: Any = None
    enqueued_by_master: bool = False
    headers: Dict[str, str] = field(default_factory=dict, repr=False)
    frontend_metric_tags: Dict[str, str] = field(default_factory=dict, repr=False)
    frontend_metric_observer: Optional[Callable[[Any, int], None]] = field(
        default=None, repr=False, compare=False
    )
    request_info: RequestInfo = field(default_factory=RequestInfo, repr=False)
    # Internal receipt from ViT metadata, bound to the selected worker and media.
    # It is not accepted from request headers/config or sent to the model RPC.
    greennet_verified_vit: Optional[Tuple[str, int, Tuple[str, ...]]] = field(
        default=None, init=False, repr=False
    )
    mm_token_expansion: Optional[MultimodalTokenExpansion] = field(
        default=None, init=False, repr=False
    )
    _token_ids_list: Optional[List[int]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _token_ids_tensor: Optional[torch.Tensor] = field(
        default=None, init=False, repr=False, compare=False
    )
    _token_ids_shape: Optional[Tuple[int, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _token_ids_version: Optional[int] = field(
        default=None, init=False, repr=False, compare=False
    )

    class Config:
        arbitrary_types_allowed = True

    @property
    def input_length(self):
        return self.token_ids.shape[-1]

    @property
    def prompt_length(self):
        return self.token_ids.shape[-1] - self.prefix_length

    def cache_token_ids_list(self, token_ids_list: List[int]) -> None:
        if not isinstance(token_ids_list, list):
            return
        tensor = self.token_ids
        if not isinstance(tensor, torch.Tensor):
            return
        if tensor.is_floating_point() or tensor.is_complex():
            return
        if len(token_ids_list) != tensor.numel():
            return
        self._token_ids_list = list(token_ids_list)
        self._token_ids_tensor = tensor
        self._token_ids_shape = tensor.shape
        self._token_ids_version = getattr(tensor, "_version", None)

    def get_token_ids_list(self) -> List[int]:
        tensor = self.token_ids
        cached = self._token_ids_list
        if (
            cached is not None
            and tensor is self._token_ids_tensor
            and tensor.shape == self._token_ids_shape
            and getattr(tensor, "_version", None) == self._token_ids_version
            and len(cached) == tensor.numel()
        ):
            return cached
        flat = tensor.reshape(-1).tolist()
        self._token_ids_list = flat
        self._token_ids_tensor = tensor
        self._token_ids_shape = tensor.shape
        self._token_ids_version = getattr(tensor, "_version", None)
        return flat

    def update_prefix(self, prefix_tokens: torch.Tensor):
        self.mm_token_expansion = None
        self._token_ids_list = None
        self._token_ids_tensor = None
        self._token_ids_shape = None
        self._token_ids_version = None
        self.token_ids = torch.concat([prefix_tokens, self.token_ids], dim=0)
        self.prefix_length = prefix_tokens.nelement()


@dataclass
class AuxInfo:
    cost_time: float = 0
    iter_count: int = 0
    prefix_len: int = 0
    input_len: int = 0
    output_len: int = 0
    step_output_len: int = 0
    first_token_cost_time: float = 0
    wait_time: float = 0
    pd_sep: bool = False
    cum_log_probs: List[float] = field(default_factory=list)
    beam_responses: List[str] = field(default_factory=list)
    softmax_probs: List[float] = field(default_factory=list)

    reuse_len: int = 0
    local_reuse_len: int = 0
    remote_reuse_len: int = 0
    memory_reuse_len: int = 0
    disk_reuse_len: int = 0

    prefill_total_reuse_len: int = 0
    prefill_local_reuse_len: int = 0
    prefill_remote_reuse_len: int = 0
    prefill_memory_reuse_len: int = 0
    prefill_disk_reuse_len: int = 0

    decode_total_reuse_len: int = 0
    decode_local_reuse_len: int = 0
    decode_remote_reuse_len: int = 0
    decode_memory_reuse_len: int = 0
    decode_disk_reuse_len: int = 0

    multimodal_lengths: Dict[int, int] = field(default_factory=dict)
    speculative_draft_rounds: int = 0
    speculative_accepted_tokens_per_pos: List[int] = field(default_factory=list)
    generation_prefill_cuda_graph_status: str = (
        GENERATION_PREFILL_CUDA_GRAPH_STATUS_NOT_REQUESTED
    )

    role_addrs: List[RoleAddr] = field(default_factory=list)
    aux_string: str = ""


@dataclass
class GenerateOutput:
    hidden_states: Optional[torch.Tensor] = None
    all_hidden_states: Optional[torch.Tensor] = None
    output_ids: Optional[torch.Tensor] = None
    input_ids: Optional[torch.Tensor] = None
    finished: bool = False
    aux_info: Optional[AuxInfo] = None
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    all_probs: Optional[torch.Tensor] = None
    prompt_logits: Optional[Dict[str, Any]] = None
    # output of the deployment-registered post-layers CustomHandler
    custom_output: Optional[torch.Tensor] = None
    token_logprobs: Optional[torch.Tensor] = None
    top_logprob_token_ids: Optional[torch.Tensor] = None
    top_logprobs: Optional[torch.Tensor] = None
    # Compact logprob tensors cover
    # output_ids[logprobs_offset:logprobs_offset + logprobs_count].  ``None``
    # denotes the legacy one-row-per-output-token contract.
    logprobs_offset: Optional[int] = None
    logprobs_count: Optional[int] = None

    class Config:
        arbitrary_types_allowed = True


@dataclass
class GenerateOutputs:
    generate_outputs: Sequence[GenerateOutput] = field(default_factory=list)
    # Internal transport marker. Unlike AuxInfo fields, this wrapper-level
    # value is consumed by BackendRPCServerVisitor and is never serialized in
    # an outward inference response.
    frontend_metric_only: bool = field(default=False, repr=False, compare=False)
    frontend_sp_tpot_samples: List[Tuple[int, float]] = field(
        default_factory=list, repr=False, compare=False
    )
    frontend_input_len: Optional[int] = field(default=None, repr=False, compare=False)
    frontend_output_len: Optional[int] = field(default=None, repr=False, compare=False)
    frontend_context_token_num: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_context_token_num_with_cache: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_context_execute_time_us: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_context_execute_time_with_cache_us: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_generate_token_num: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_generate_execute_time_us: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_speculative_verify_rounds: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_speculative_accepted_token_num: Optional[int] = field(
        default=None, repr=False, compare=False
    )
    frontend_speculative_proposed_draft_tokens: Optional[int] = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class FrontendMetricFrame:
    """Typed private projection shared by frontend metric producers."""

    aux_info: List[Optional[AuxInfo]]
    _frontend_metric_attempt: int
    _frontend_context_batch_size: int
    _frontend_output_batch_size: int
    _frontend_metric_unit_id: Optional[int]
    frontend_input_len: Optional[int]
    frontend_output_len: Optional[int]
    context_token_num: Optional[int]
    context_token_num_with_cache: Optional[int]
    context_execute_time_us: Optional[int]
    context_execute_time_with_cache_us: Optional[int]
    generate_token_num: Optional[int]
    generate_execute_time_us: Optional[int]
    speculative_verify_rounds: Optional[int]
    speculative_accepted_token_num: Optional[int]
    speculative_proposed_draft_tokens: Optional[int]
    frontend_sp_tpot_samples: List[Tuple[int, float]]

    @classmethod
    def from_output(
        cls,
        output: GenerateOutputs,
        *,
        attempt: int,
        context_batch_size: int = 1,
        unit_id: Optional[int] = None,
    ) -> "FrontendMetricFrame":
        return cls(
            # Terminal beam storage is aux-free and materializes token rows on
            # indexing. Metrics only need its envelope and sequence count.
            aux_info=(
                []
                if isinstance(output.generate_outputs, BatchedTerminalOutputs)
                else [item.aux_info for item in output.generate_outputs]
            ),
            frontend_sp_tpot_samples=output.frontend_sp_tpot_samples,
            _frontend_metric_attempt=attempt,
            _frontend_context_batch_size=context_batch_size,
            _frontend_output_batch_size=len(output.generate_outputs),
            _frontend_metric_unit_id=unit_id,
            frontend_input_len=output.frontend_input_len,
            frontend_output_len=output.frontend_output_len,
            context_token_num=output.frontend_context_token_num,
            context_token_num_with_cache=output.frontend_context_token_num_with_cache,
            context_execute_time_us=output.frontend_context_execute_time_us,
            context_execute_time_with_cache_us=output.frontend_context_execute_time_with_cache_us,
            generate_token_num=output.frontend_generate_token_num,
            generate_execute_time_us=output.frontend_generate_execute_time_us,
            speculative_verify_rounds=output.frontend_speculative_verify_rounds,
            speculative_accepted_token_num=output.frontend_speculative_accepted_token_num,
            speculative_proposed_draft_tokens=output.frontend_speculative_proposed_draft_tokens,
        )


@dataclass(frozen=True)
class BatchedTerminalOutputs(Sequence[GenerateOutput]):
    """CPU terminal token storage; legacy consumers materialize rows on demand.

    The tensor retains its protobuf bytes through frombuffer's storage owner.
    Published tokens must be treated as read-only. No stream or KV owner is kept.
    Only the aux-free, token-only beam path uses this representation.
    Integer indexing returns GenerateOutput; slicing materializes a list of rows.
    """

    output_ids: torch.Tensor  # [outputs, 1, tokens], same shape as FlattenOutputPB
    input_ids: torch.Tensor

    def __len__(self) -> int:
        return self.output_ids.shape[0]

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return GenerateOutput(
            output_ids=self.output_ids[index],
            input_ids=self.input_ids,
            finished=True,
        )


@dataclass
class GenerateResponse:
    generate_outputs: GenerateOutputs
    generate_texts: List[str]


class GenerateContext(NamedTuple):
    inputs: Any
    input_embeds: Any
    attention_mask: Any
    pad_lengths: Any
    input_lengths: Any
    memory_length: Any
    sampler: Any
    batch_size: Any
    beam_width: Any
    max_input_length: Any
    finished: Any
    sequence_lengths: Any
    gen_length: Any
    cum_log_probs: Any
    extra_args: Any
    all_start_time: Any
    cache_indirection: Any
    output_token_ids: Any
