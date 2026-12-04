"""Pure-Python speculative draft model interfaces, capabilities, and input policies.

Keep this module free of ``rtp_llm.ops.compute_ops`` imports so pure-CPU unit
tests can import and validate draft interfaces without GPU runtime binaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Protocol, Union, runtime_checkable


class MultimodalShiftMode(str, Enum):
    """Controls how C++ prepares multimodal tensors for draft prefill."""

    SHIFT_AFTER_TARGET = "shift_after_target"
    SKIP_MIDDLE_CHUNK_SHIFT = "skip_middle_chunk_shift"
    PYTHON_HOOK = "python_hook"
    NONE = "none"


def normalize_multimodal_shift_mode(
    mode: Union[MultimodalShiftMode, str],
) -> MultimodalShiftMode:
    """Validate and convert a multimodal shift mode enum or string."""
    if type(mode) is MultimodalShiftMode:
        return mode
    if type(mode) is not str:
        raise TypeError(
            "multimodal_shift_mode must be MultimodalShiftMode or str, "
            f"got {type(mode).__name__}"
        )
    try:
        return MultimodalShiftMode(mode)
    except ValueError as exc:
        raise ValueError(f"Unknown multimodal_shift_mode: {mode!r}") from exc


@dataclass
class DraftInputPolicy:
    """Policy declared by a draft model for prefill-to-draft input preparation."""

    shift_prefill_tokens: bool = True
    shift_prefill_positions: bool = True
    multimodal_shift_mode: Union[MultimodalShiftMode, str] = (
        MultimodalShiftMode.SHIFT_AFTER_TARGET
    )
    has_prepare_draft_prefill_hook: bool = False

    def __post_init__(self) -> None:
        self.multimodal_shift_mode = normalize_multimodal_shift_mode(
            self.multimodal_shift_mode
        )
        if (
            self.multimodal_shift_mode == MultimodalShiftMode.PYTHON_HOOK
            and not self.has_prepare_draft_prefill_hook
        ):
            raise ValueError(
                "multimodal_shift_mode='python_hook' requires "
                "has_prepare_draft_prefill_hook=True"
            )


_ALLOWED_DRAFT_INPUT_POLICY_KEYS = frozenset(
    {
        "shift_prefill_tokens",
        "shift_prefill_positions",
        "multimodal_shift_mode",
        "has_prepare_draft_prefill_hook",
    }
)


def normalize_draft_input_policy(
    policy: Union[DraftInputPolicy, Mapping[str, Any]],
) -> DraftInputPolicy:
    """Validate and normalize a DraftInputPolicy or Mapping."""
    if type(policy) is DraftInputPolicy:
        return DraftInputPolicy(
            shift_prefill_tokens=bool(policy.shift_prefill_tokens),
            shift_prefill_positions=bool(policy.shift_prefill_positions),
            multimodal_shift_mode=policy.multimodal_shift_mode,
            has_prepare_draft_prefill_hook=bool(policy.has_prepare_draft_prefill_hook),
        )
    try:
        keys_fn = policy.keys
        getitem_fn = policy.__getitem__
    except AttributeError as exc:
        raise TypeError(
            "draft_input_policy must be DraftInputPolicy or Mapping, "
            f"got {type(policy).__name__}"
        ) from exc
    if not callable(keys_fn) or not callable(getitem_fn):
        raise TypeError(
            "draft_input_policy must be DraftInputPolicy or Mapping, "
            f"got {type(policy).__name__}"
        )
    unknown = sorted(set(keys_fn()) - _ALLOWED_DRAFT_INPUT_POLICY_KEYS)
    if unknown:
        raise ValueError(f"Unknown DraftInputPolicy keys: {unknown}")
    shift_tokens = (
        policy["shift_prefill_tokens"] if "shift_prefill_tokens" in policy else True
    )
    shift_positions = (
        policy["shift_prefill_positions"]
        if "shift_prefill_positions" in policy
        else True
    )
    shift_mode = (
        policy["multimodal_shift_mode"]
        if "multimodal_shift_mode" in policy
        else MultimodalShiftMode.SHIFT_AFTER_TARGET
    )
    has_hook = (
        policy["has_prepare_draft_prefill_hook"]
        if "has_prepare_draft_prefill_hook" in policy
        else False
    )
    return DraftInputPolicy(
        shift_prefill_tokens=bool(shift_tokens),
        shift_prefill_positions=bool(shift_positions),
        multimodal_shift_mode=shift_mode,
        has_prepare_draft_prefill_hook=bool(has_hook),
    )


@dataclass
class SpeculativeCapabilities:
    """Generic capability descriptor read by C++ wrappers and executors."""

    propose_method: str = "forward"
    commit_method: Optional[str] = None
    owns_draft_sampling: bool = False
    skips_lm_head_on_propose: bool = False
    sample_method: Optional[str] = None
    skip_post_layers_on_commit: bool = True
    needs_target_verify_seq_len_plus_1: bool = True
    needs_context_total_kv_length: Optional[bool] = None
    eager_outputs_owned: bool = False
    cuda_graph_input_hidden_size: int = 0
    cuda_graph_position_id_len_factor: Optional[int] = None
    cuda_graph_draft_prefill_uses_request_lanes: bool = False
    cuda_graph_propose_tokens_per_bs: Optional[int] = None
    cuda_graph_commit_tokens_per_bs: Optional[int] = None
    supports_mtp_indexer_share: bool = False
    mtp_indexer_topk: int = 0
    requires_prefill_role_for_speculative_cp: bool = False
    supports_shared_target_kv: bool = False
    shared_target_kv_layers: dict[str, list[int]] = field(default_factory=dict)
    supports_cuda_graph_clone: bool = False
    supports_mega_moe_buffer_share: bool = False
    keep_full_model_config_in_init: Optional[bool] = None
    single_module_only_in_init: Optional[bool] = None


@dataclass
class DraftSamplingContext:
    """Runtime per-batch sampling parameters handed to Python draft samplers."""

    anchors: Any = None
    temperatures: Any = None
    do_sample: Any = None
    top_k: Any = None
    top_p: Any = None
    draft_vocab_size: int = 0
    valid_vocab_size: int = 0
    point_mass_greedy: bool = False
    d2t_map: Any = None
    propose_step: int = 1


@dataclass
class DraftProposeOutputs:
    """Normalized Python draft proposal output container."""

    hidden_states: Any = None
    logits: Any = None
    draft_tokens: Any = None
    draft_probs: Any = None
    token_ids_are_point_mass: bool = False
    aux_state: Any = None
    confidence: Any = None


@runtime_checkable
class DraftSamplerProtocol(Protocol):
    """Optional protocol for post-forward Python draft sampling hooks."""

    def sample_draft(self, propose_outputs: Any, sampling_ctx: Any) -> Any:
        """Sample draft tokens (and optional probabilities) from forward outputs."""
        ...


@runtime_checkable
class DraftModelProtocol(Protocol):
    """Extensible Python protocol for speculative target/draft models."""

    def get_speculative_capabilities(
        self,
    ) -> Union[SpeculativeCapabilities, dict[str, Any]]:
        """Return speculative capability descriptor."""
        ...

    def get_draft_input_policy(self) -> Union[DraftInputPolicy, dict[str, Any]]:
        """Return prefill-to-draft input preparation policy."""
        ...

    def prepare_draft_prefill_inputs(
        self, inputs: Any, draft_prefill_ctx: dict[str, Any]
    ) -> Optional[Any]:
        """Prepare model-specific draft prefill inputs."""
        ...

    def initialize_draft_resources(self, resources: Any) -> None:
        """Initialize draft/target shared runtime resources."""
        ...


__all__ = [
    "DraftInputPolicy",
    "DraftModelProtocol",
    "DraftProposeOutputs",
    "DraftSamplerProtocol",
    "DraftSamplingContext",
    "MultimodalShiftMode",
    "SpeculativeCapabilities",
    "normalize_draft_input_policy",
    "normalize_multimodal_shift_mode",
]
