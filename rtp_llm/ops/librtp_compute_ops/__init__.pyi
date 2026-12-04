from __future__ import annotations

import typing

import libth_transformer_config
import torch

from . import rtp_llm_ops

__all__: list[str] = [
    "BertEmbeddingInputs",
    "CacheGroupType",
    "CacheStoreWriter",
    "LayerKVCache",
    "LinearReplayInputs",
    "LinearReplayLayerCache",
    "KVCache",
    "ParamsBase",
    "PyAttentionInputs",
    "PyCacheStoreInputs",
    "PyContextParallelParams",
    "PyDirectGraphReplaySpec",
    "PyEmbeddingInputs",
    "PyLmHeadInitParams",
    "PyModelInitResources",
    "PyModelInputs",
    "PyModelOutputs",
    "PyMultimodalInputs",
    "PyPrefillCudaGaphCopyParams",
    "TypeMeta",
    "get_device_id",
    "preprocess_weight_scale",
    "get_scalar_type",
    "get_typemeta",
    "init_exec_ctx",
    "register_comm_ops",
    "clear_comm_ops",
    "init_cpu_tp_broadcaster",
    "destroy_cpu_tp_broadcaster",
    "rtp_llm_ops",
]
class BertEmbeddingInputs:
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        combo_position_ids: torch.Tensor = ...,
        position_encoding: torch.Tensor = ...,
        combo_tokens_type_ids: torch.Tensor = ...,
        token_type_embedding: torch.Tensor = ...,
        input_embedding_scalar: float = 1.0,
    ) -> None: ...
    def __repr__(self) -> str: ...
    @property
    def combo_position_ids(self) -> torch.Tensor | None:
        """
        Combined position IDs tensor
        """

    @combo_position_ids.setter
    def combo_position_ids(self, arg0: torch.Tensor) -> None: ...
    @property
    def combo_tokens_type_ids(self) -> torch.Tensor | None:
        """
        Combined token type IDs tensor
        """

    @combo_tokens_type_ids.setter
    def combo_tokens_type_ids(self, arg0: torch.Tensor) -> None: ...
    @property
    def input_embedding_scalar(self) -> float:
        """
        Input embedding scalar value
        """

    @input_embedding_scalar.setter
    def input_embedding_scalar(self, arg0: float) -> None: ...
    @property
    def position_encoding(self) -> torch.Tensor | None:
        """
        Position encoding tensor
        """

    @position_encoding.setter
    def position_encoding(self, arg0: torch.Tensor) -> None: ...
    @property
    def token_type_embedding(self) -> torch.Tensor | None:
        """
        Token type embedding tensor
        """

    @token_type_embedding.setter
    def token_type_embedding(self, arg0: torch.Tensor) -> None: ...

class CacheGroupType:
    """
    Members:

      LINEAR

      FULL

      SWA
    """

    FULL: typing.ClassVar[CacheGroupType]
    LINEAR: typing.ClassVar[CacheGroupType]
    SWA: typing.ClassVar[CacheGroupType]
    __members__: typing.ClassVar[dict[str, CacheGroupType]]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: int) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: int) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class LinearReplayInputs:
    def __init__(self) -> None: ...
    slot_ids: torch.Tensor
    active_block_ids: torch.Tensor
    prev_accept_lengths: torch.Tensor
    history_valid_lengths: torch.Tensor
    history_log_banks: torch.Tensor
    init_kinds: torch.Tensor
    state_read_block_ids: torch.Tensor
    anchor_processed_lengths: torch.Tensor

class LinearReplayLayerCache:
    def __init__(self) -> None: ...
    k: torch.Tensor
    u: torch.Tensor
    g: torch.Tensor
    conv_inputs: torch.Tensor

class LayerKVCache:
    """Per-layer KV cache view. Returned by KVCache.get_layer_cache()."""

    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        kv_cache_base: torch.Tensor,
        seq_size_per_block: int,
        layer_id: int = -1,
        tag: str = "default",
        kv_scale_base: torch.Tensor | None = None,
    ) -> None: ...
    @property
    def kv_cache_base(self) -> torch.Tensor:
        """
        Key/value cache tensor (per-layer view)
        """

    @kv_cache_base.setter
    def kv_cache_base(self, arg0: torch.Tensor) -> None: ...
    @property
    def kv_scale_base(self) -> torch.Tensor:
        """
        Key/value cache scale tensor
        """

    @kv_scale_base.setter
    def kv_scale_base(self, arg0: torch.Tensor) -> None: ...
    linear_replay: LinearReplayLayerCache | None
    @property
    def group_id(self) -> int:
        """Physical cache group index, or -1 for a standalone view."""

    @property
    def layer_id(self) -> int:
        """
        Model-local (stage-local) layer id
        """

    @property
    def tag(self) -> str:
        """
        Cache group tag
        """

    @property
    def seq_size_per_block(self) -> int:
        """
        Sequence size per block
        """

class KVCache:
    """Read-only whole-model KV cache created by the C++ runtime."""

    @property
    def group_tags(self) -> list[str]: ...
    @property
    def layer_count(self) -> int: ...
    @typing.overload
    def get_layer_cache(self, arg0: int) -> LayerKVCache:
        """Return a per-layer LayerKVCache for the given global layer id."""
        ...
    @typing.overload
    def get_layer_cache(self, arg0: int, arg1: str) -> LayerKVCache:
        """Return a LayerKVCache for the given layer and tag."""
        ...
    def get_layer_cache_groups(self, arg0: int) -> list[LayerKVCache]:
        """Return all LayerKVCache objects for every group the layer owns."""
        ...
    def get_seq_size_per_block(self, arg0: str) -> int:
        """Return the physical sequence size per block for a cache tag."""
        ...
    def get_kernel_seq_size_per_block(self, arg0: str) -> int:
        """Return the kernel sequence size per block for a cache tag."""
        ...

    def get_entries_per_block(self, arg0: str) -> int:
        """Opaque logical entries per layer-cache block, excluding padding; zero for other specs."""
        ...

class ParamsBase:
    def __init__(self) -> None: ...
    def fill_params(
        self,
        sequence_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        kv_cache_block_id_host: torch.Tensor,
        batch_size: int,
        seq_size_per_block: int,
    ) -> None:
        """
        Fill parameters for CUDA graph execution
        """

class CacheStoreWriter:
    def write(
        self,
        cache_store_inputs: PyCacheStoreInputs,
        kv_cache: LayerKVCache,
    ) -> None: ...

class PyAttentionInputs:
    def __init__(self) -> None: ...
    @property
    def cache_store_inputs(self) -> PyCacheStoreInputs | None: ...
    @property
    def cache_store_writer(self) -> CacheStoreWriter | None: ...
    combo_position_ids: torch.Tensor
    context_parallel_info: PyContextParallelParams | None
    context_total_kv_length: int
    cu_kv_seqlens_device: torch.Tensor
    cu_seqlens_device: torch.Tensor
    cu_seqlens: torch.Tensor
    decode_cu_seqlens_device: torch.Tensor
    decode_cu_seqlens: torch.Tensor
    dtype: TypeMeta
    input_lengths: torch.Tensor
    input_lengths_host: torch.Tensor
    is_cuda_graph: bool
    is_prefill: bool
    is_s_padded: bool
    is_target_verify: bool
    is_draft_extend: bool
    mtp_indexer_seed_rows: torch.Tensor
    linear_replay: LinearReplayInputs | None
    is_packed_target_verify: bool
    padding_offset: torch.Tensor
    prefill_cuda_graph_copy_params: PyPrefillCudaGaphCopyParams | None
    prefix_lengths: torch.Tensor
    prefix_lengths_host: torch.Tensor
    sequence_lengths: torch.Tensor
    sequence_lengths_host: torch.Tensor
    sequence_lengths_plus_1_device: torch.Tensor
    total_tokens: int
    headwise_config: dict | None
    kv_cache_kernel_block_id: torch.Tensor
    kv_cache_kernel_block_id_device: torch.Tensor
    kv_cache_block_id: torch.Tensor
    kv_cache_block_id_device: torch.Tensor
    @property
    def input_lengths_device(self) -> torch.Tensor: ...
    @property
    def prefix_lengths_device(self) -> torch.Tensor: ...
    def __repr__(self) -> str: ...
    def __copy__(self) -> PyAttentionInputs: ...

class PyCacheStoreInputs:
    def __init__(self) -> None: ...

class PyContextParallelParams:
    prefill_qkv_restore_indice_cpu: torch.Tensor
    prefill_qkv_padding_mask_cpu: torch.Tensor
    prefill_mm_spans: torch.Tensor
    prefill_actual_input_lengths_cpu: torch.Tensor
    prefill_prefix_lengths_cpu: torch.Tensor
    prefill_cp_chunk_lengths: torch.Tensor
    prefill_cp_padding_lengths: torch.Tensor
    prefill_qkv_padding_mask: torch.Tensor
    prefill_qkv_restore_indice: torch.Tensor
    prefill_shuffle_indices: torch.Tensor
    def __init__(self) -> None: ...

class PyEmbeddingInputs:
    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...
    @property
    def combo_tokens_type_ids(self) -> torch.Tensor | None:
        """
        Combined token type IDs tensor
        """

    @combo_tokens_type_ids.setter
    def combo_tokens_type_ids(self, arg0: torch.Tensor) -> None: ...
    @property
    def text_tokens_mask(self) -> torch.Tensor | None:
        """
        Text tokens mask tensor
        """

    @text_tokens_mask.setter
    def text_tokens_mask(self, arg0: torch.Tensor) -> None: ...

class PyLmHeadInitParams:
    kernel: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor
    d2t_map: torch.Tensor
    output_vocab_size: int
    output_vocab_padded_size: int
    tp_size: int
    tp_rank: int
    lm_head_replicated: bool
    emit_bf16_logits: bool
    emit_bf16_target_verify_logits: bool
    enable_distributed_argmax: bool
    max_graph_logits_rows: int
    def __init__(self) -> None: ...

class PyDirectGraphReplaySpec:
    is_decode: bool
    cg_n: int
    fmha_seq_lens: torch.Tensor
    rope_seq_lens: torch.Tensor
    kv_cache_offset: torch.Tensor
    fmha_block_tables: torch.Tensor
    def __init__(self, is_decode: bool = False, cg_n: int = 0, fmha_seq_lens: torch.Tensor | None = None, rope_seq_lens: torch.Tensor | None = None, kv_cache_offset: torch.Tensor | None = None, fmha_block_tables: torch.Tensor | None = None) -> None: ...

class PyModelInitResources:
    lm_head_init_params: PyLmHeadInitParams | None
    def __init__(self) -> None: ...
    @property
    def kv_cache(self) -> KVCache | None:
        """
        Layered kv cache for all layers
        """
    @property
    def is_speculative(self) -> bool: ...
    @property
    def is_decode_role(self) -> bool: ...
    @property
    def max_context_batch_size(self) -> int: ...

class PyModelInputs:
    need_all_hidden_states: bool
    need_all_logits: bool
    engram_token_windows: torch.Tensor
    expert_token_counts: torch.Tensor | None
    input_ids_host: torch.Tensor | None
    text_tokens_mask_host: torch.Tensor | None
    lm_output_indexes: torch.Tensor
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        input_ids: torch.Tensor = ...,
        input_hiddens: torch.Tensor = ...,
        combo_position_ids: torch.Tensor = ...,
        embedding_inputs: PyEmbeddingInputs = ...,
        multimodal_inputs: PyMultimodalInputs = ...,
        attention_inputs: PyAttentionInputs | dict[str, PyAttentionInputs] = ...,
        bert_embedding_inputs: BertEmbeddingInputs = ...,
    ) -> None: ...
    @property
    def attention_inputs(self) -> PyAttentionInputs | dict[str, PyAttentionInputs]:
        """
        Attention inputs structure
        """

    @attention_inputs.setter
    def attention_inputs(self, arg0: PyAttentionInputs | dict[str, PyAttentionInputs]) -> None: ...
    @property
    def bert_embedding_inputs(self) -> BertEmbeddingInputs:
        """
        BERT embedding inputs structure
        """

    @bert_embedding_inputs.setter
    def bert_embedding_inputs(self, arg0: BertEmbeddingInputs) -> None: ...
    @property
    def capture_hidden_states(self) -> bool:
        """
        Capture configured hidden states for this homogeneous target-prefill batch
        """

    @capture_hidden_states.setter
    def capture_hidden_states(self, arg0: bool) -> None: ...
    @property
    def combo_position_ids(self) -> torch.Tensor:
        """
        Combo position IDs tensor
        """

    @combo_position_ids.setter
    def combo_position_ids(self, arg0: torch.Tensor) -> None: ...
    @property
    def embedding_inputs(self) -> PyEmbeddingInputs:
        """
        Embedding inputs structure
        """

    @embedding_inputs.setter
    def embedding_inputs(self, arg0: PyEmbeddingInputs) -> None: ...
    @property
    def input_hiddens(self) -> torch.Tensor:
        """
        Input hidden states tensor
        """

    @input_hiddens.setter
    def input_hiddens(self, arg0: torch.Tensor) -> None: ...
    @property
    def input_ids(self) -> torch.Tensor:
        """
        Input token IDs tensor
        """

    @input_ids.setter
    def input_ids(self, arg0: torch.Tensor) -> None: ...
    @property
    def multimodal_inputs(self) -> PyMultimodalInputs:
        """
        Multimodal inputs structure
        """

    @multimodal_inputs.setter
    def multimodal_inputs(self, arg0: PyMultimodalInputs) -> None: ...

    @property
    def pp_intermediates(self) -> dict[str, torch.Tensor]: ...
    @pp_intermediates.setter
    def pp_intermediates(self, arg0: dict[str, torch.Tensor]) -> None: ...

class PyModelOutputs:
    @typing.overload
    def __init__(self) -> None:
        """
        Default constructor
        """

    @typing.overload
    def __init__(self, hidden_states: torch.Tensor) -> None:
        """
        Initialize with hidden states tensor
        """

    @typing.overload
    def __init__(
        self,
        hidden_states: torch.Tensor,
        mtp_target_hidden_states: torch.Tensor,
    ) -> None:
        """
        Initialize with hidden states and speculative target features
        """

    @typing.overload
    def __init__(
        self,
        hidden_states: torch.Tensor,
        mtp_target_hidden_states: torch.Tensor,
        dspark_confidence_hidden_logits: torch.Tensor,
    ) -> None:
        """Initialize with hidden states, target features and scalar confidence contributions."""
    @typing.overload
    def __init__(self, *, hidden_states: torch.Tensor | None = None, logits: torch.Tensor | None = None, selected_hidden_states: torch.Tensor | None = None, token_ids: torch.Tensor | None = None, logits_are_sharded: bool = False, mtp_target_hidden_states: torch.Tensor | None = None, pp_intermediates: dict[str, torch.Tensor] = ...) -> None: ...

    logits: torch.Tensor
    selected_hidden_states: torch.Tensor
    token_ids: torch.Tensor
    logits_are_sharded: bool

    @property
    def hidden_states(self) -> torch.Tensor:
        """
        Canonical hidden states output tensor
        """

    @hidden_states.setter
    def hidden_states(self, arg0: torch.Tensor) -> None: ...
    @property
    def captured_hidden_states(self) -> torch.Tensor | None:
        """
        Optional packed hidden states for capture side path
        """

    @captured_hidden_states.setter
    def captured_hidden_states(self, arg0: torch.Tensor | None) -> None: ...
    @property
    def capture_error(self) -> str | None:
        """
        Recoverable capture-side diagnostic
        """

    @capture_error.setter
    def capture_error(self, arg0: str | None) -> None: ...
    @property
    def mtp_target_hidden_states(self) -> torch.Tensor | None:
        """
        Optional target features consumed by speculative decoding
        """

    @mtp_target_hidden_states.setter
    def mtp_target_hidden_states(self, arg0: torch.Tensor | None) -> None: ...

    @property
    def pp_intermediates(self) -> dict[str, torch.Tensor]: ...
    @pp_intermediates.setter
    def pp_intermediates(self, arg0: dict[str, torch.Tensor]) -> None: ...

    @property
    def dspark_confidence_hidden_logits(self) -> torch.Tensor | None:
        """Optional FP32 [tokens, 1] pre-norm hidden contribution to V4.1 confidence logits."""

    @dspark_confidence_hidden_logits.setter
    def dspark_confidence_hidden_logits(self, arg0: torch.Tensor | None) -> None: ...

class PyMultimodalInputs:
    mm_features_spans: torch.Tensor
    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...
    @property
    def mm_extra_input(self) -> list[torch.Tensor]:
        """
        Multimodal model-specific extra input tensor
        """

    @mm_extra_input.setter
    def mm_extra_input(self, arg0: list[torch.Tensor]) -> None: ...
    @property
    def mm_features_locs(self) -> torch.Tensor | None:
        """
        Multimodal features locations tensor
        """
    @mm_features_locs.setter
    def mm_features_locs(self, arg0: torch.Tensor) -> None:
        ...
    @property
    def multimodal_features(self) -> list[torch.Tensor]:
        """
        Multimodal features tensor
        """

    @multimodal_features.setter
    def multimodal_features(self, arg0: list[torch.Tensor]) -> None: ...

class PyPrefillCudaGaphCopyParams:
    cuda_graph_prefill_batch_size: torch.Tensor
    max_batch_size: int
    max_seq_len: int
    def __init__(self) -> None: ...

class TypeMeta:
    def __init__(self) -> None: ...

def get_device_id() -> int: ...
def preprocess_weight_scale(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor: ...
def get_scalar_type(arg0: TypeMeta) -> torch.dtype:
    """
    Convert TypeMeta to scalar type
    """

def get_typemeta(arg0: torch.Tensor) -> TypeMeta:
    """
    Convert tensor dtype to TypeMeta
    """

def init_exec_ctx(
    device_id: int,
) -> None: ...

def register_comm_ops(
    broadcast_fn: typing.Callable,
    allreduce_fn: typing.Callable,
    allgather_fn: typing.Callable,
    isend_fn: typing.Callable[[torch.Tensor, int, str], typing.Any],
    irecv_fn: typing.Callable[[torch.Tensor, int, str], typing.Any],
) -> None:
    """
    Register Python callbacks for C++ communication ops.
    """

def clear_comm_ops() -> None:
    """
    Clear registered Python communication callbacks.
    """

def init_cpu_tp_broadcaster(tp_rank: int, tp_size: int, base_path: str) -> None: ...
def destroy_cpu_tp_broadcaster() -> None: ...
