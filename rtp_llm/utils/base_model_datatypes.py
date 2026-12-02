from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import (
    TYPE_CHECKING,
    Any,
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

if TYPE_CHECKING:
    from rtp_llm.server.mm_cache_metadata import MMRoutingSnapshot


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
    enqueued_by_master: bool = False
    headers: Dict[str, str] = field(default_factory=dict, repr=False)
    request_info: RequestInfo = field(default_factory=RequestInfo, repr=False)
    mm_routing_snapshot: Optional["MMRoutingSnapshot"] = field(
        default=None, init=False, repr=False
    )
    # Internal receipt from ViT metadata, bound to the selected worker and media.
    # It is not accepted from request headers/config as proof of approval.
    greennet_verified_vit: Optional[Tuple[str, int, Tuple[str, ...]]] = field(
        default=None, init=False, repr=False
    )

    # Bound to the ViT selected for this routing attempt.
    deferred_inspection: Optional[Tuple[str, int, str]] = field(
        default=None, init=False, repr=False
    )

    class Config:
        arbitrary_types_allowed = True

    @property
    def input_length(self):
        return self.token_ids.shape[-1]

    @property
    def prompt_length(self):
        return self.token_ids.shape[-1] - self.prefix_length

    def update_prefix(self, prefix_tokens: torch.Tensor):
        self.token_ids = torch.concat([prefix_tokens, self.token_ids], dim=0)
        self.prefix_length = prefix_tokens.nelement()


@dataclass
class CacheTiming:
    """Request-local cache stage times (microseconds) and loaded device block counts."""

    local_cache_match_us: int = 0
    memory_cache_load_us: int = 0
    disk_cache_load_us: int = 0
    remote_cache_match_us: int = 0
    remote_cache_read_us: int = 0
    cache_load_wait_us: int = 0
    cache_join_wait_us: int = 0
    memory_cache_load_blocks: int = 0
    remote_cache_load_blocks: int = 0


@dataclass
class PrefillBatchInfo:
    """Worker-local prefill execution that produced this frame."""

    batch_id: int
    batch_size: int
    input_tokens: int
    hit_tokens: int
    compute_tokens: int
    actual_ms: float
    predicted_ms: Optional[float] = None
    gap_ms: Optional[float] = None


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
    xgrammar_update_timeout: bool = False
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
    # Missing legacy-server fields and any unmeasured published round are unknown.
    speculative_verified_draft_tokens: int = -1
    speculative_accepted_tokens_per_pos: List[int] = field(default_factory=list)
    generation_prefill_cuda_graph_status: str = (
        GENERATION_PREFILL_CUDA_GRAPH_STATUS_NOT_REQUESTED
    )

    role_addrs: List[RoleAddr] = field(default_factory=list)
    aux_string: str = ""
    cache_timing: Optional[CacheTiming] = None
    decode_cache_timing: Optional[CacheTiming] = None
    pd_cache_load_time_us: Optional[int] = None
    prefill_batch: Optional[PrefillBatchInfo] = None
    prefill_batch_context_tokens: int = 0


def response_aux_info(
    aux: Optional[AuxInfo], *, full: bool, beam_responses: Optional[List[str]] = None
) -> Dict[str, Any]:
    if aux is None:
        return {}
    if full:
        result = asdict(aux)
        if beam_responses is not None:
            result["beam_responses"] = beam_responses
        return result
    result = {
        "input_len": aux.input_len,
        "output_len": aux.output_len,
        "step_output_len": aux.step_output_len,
        "reuse_len": aux.reuse_len,
    }
    if aux.cache_timing is not None:
        result["cache_timing"] = asdict(aux.cache_timing)
    if aux.prefill_batch is not None:
        result["prefill_batch"] = asdict(aux.prefill_batch)
    return result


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


@dataclass(frozen=True)
class BatchedTerminalOutputs(Sequence[GenerateOutput]):
    """CPU terminal token storage; legacy consumers materialize rows on demand.

    The tensor retains its protobuf bytes through frombuffer's storage owner.
    Published tokens must be treated as read-only. No stream or KV owner is kept.
    Terminal beams share token storage and retain per-row basic diagnostics.
    Integer indexing returns GenerateOutput; slicing materializes a list of rows.
    """

    output_ids: torch.Tensor  # [outputs, 1, tokens], same shape as FlattenOutputPB
    input_ids: torch.Tensor
    aux_info: Sequence[AuxInfo] = ()

    def __len__(self) -> int:
        return self.output_ids.shape[0]

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return GenerateOutput(
            output_ids=self.output_ids[index],
            input_ids=self.input_ids,
            aux_info=self.aux_info[index] if self.aux_info else None,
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
