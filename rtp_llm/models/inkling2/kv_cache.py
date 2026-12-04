"""Inkling-2 / Inkling-2-Loop logical layer schedule and KV+sconv cache descriptors.

Both Inkling-2-Small (48 physical layers) and Inkling-2-Mini (24 physical layers
with 3 passes over the 12-layer core [6, 18)) unroll into 48 logical attention
and short-convolution slots:

  ==================  =========================================================
  logical layer type  cache regions (per logical layer)
  ==================  =========================================================
  local (40 layers)   ``swa_kv`` (MHA, SWA window 1024) + ``sconv_state``
                      (OPAQUE_STATE, 3 BF16 lag slots)
  global (8 layers)   ``full_kv`` (MHA, FULL) + ``sconv_state``
                      (OPAQUE_STATE, 3 BF16 lag slots)
  ==================  =========================================================

``sconv_state`` packs all four depthwise causal short-convolution histories
(kernel size 4 -> 3 lag positions per token stream) per logical layer:
  - ``k_sconv``    : ``[0, local_kv_dim)``
  - ``v_sconv``    : ``[local_kv_dim, 2 * local_kv_dim)``
  - ``attn_sconv`` : ``[2 * local_kv_dim, 2 * local_kv_dim + hidden_size)``
  - ``mlp_sconv``  : ``[2 * local_kv_dim + hidden_size, 2 * local_kv_dim + 2 * hidden_size)``
where ``local_kv_dim = local_kv_heads * head_dim`` matches the rank-local KV
head partition.
"""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from rtp_llm.ops import (
    CacheGroupType,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    DataType,
    HybridAttentionType,
    KvCacheDataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
    TpCacheTransferMode,
)

SWA_KV_TAG = "swa_kv"
FULL_KV_TAG = "full_kv"
SCONV_STATE_TAG = "sconv_state"

# Distinct cache layout seed so Inkling-2 prefix blocks never alias other models.
INKLING2_CACHE_KEY_HASH_SEED = 0x494E4B4C494E4732  # "INKLING2"

DEFAULT_SLIDING_WINDOW_SIZE = 1024
DEFAULT_SCONV_KERNEL_SIZE = 4
DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK = 6
DEFAULT_SEQ_SIZE_PER_BLOCK = 64


@dataclass(frozen=True)
class Inkling2LayerStep:
    """One logical execution step in the unrolled Inkling-2 layer schedule."""

    logical_idx: int
    physical_idx: int
    pass_idx: int
    loop_layer_idx: Optional[int]
    is_local: bool
    is_block_boundary: bool


def build_inkling2_logical_schedule(
    num_physical_layers: int,
    local_layer_ids: Sequence[int],
    loop_config: Optional[Mapping[str, Any]] = None,
    n_layers_per_attn_res_block: int = DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK,
) -> List[Inkling2LayerStep]:
    """Build the deterministic unrolled logical-to-physical execution schedule.

    For non-loop models (Inkling-2-Small), logical index equals physical index.
    For loop models (Inkling-2-Mini), physical layers ``[0, core_start)`` run
    once, ``[core_start, core_end)`` repeat ``num_passes`` times, and
    ``[core_end, num_physical_layers)`` run once.
    """
    if num_physical_layers <= 0:
        raise ValueError(
            f"num_physical_layers must be positive, got {num_physical_layers}"
        )
    if n_layers_per_attn_res_block <= 0:
        raise ValueError(
            f"n_layers_per_attn_res_block must be positive, got {n_layers_per_attn_res_block}"
        )

    local_set = {int(layer_id) for layer_id in local_layer_ids}
    invalid_local = sorted(
        layer_id for layer_id in local_set if not 0 <= layer_id < num_physical_layers
    )
    if invalid_local:
        raise ValueError(
            f"local_layer_ids out of range [0, {num_physical_layers}): {invalid_local}"
        )

    steps: List[Inkling2LayerStep] = []

    def _append(
        physical_idx: int, pass_idx: int, loop_layer_idx: Optional[int]
    ) -> None:
        steps.append(
            Inkling2LayerStep(
                logical_idx=len(steps),
                physical_idx=physical_idx,
                pass_idx=pass_idx,
                loop_layer_idx=loop_layer_idx,
                is_local=physical_idx in local_set,
                is_block_boundary=(physical_idx % n_layers_per_attn_res_block == 0),
            )
        )

    if not loop_config:
        for physical_idx in range(num_physical_layers):
            _append(physical_idx=physical_idx, pass_idx=0, loop_layer_idx=None)
        return steps

    if bool(loop_config["is_varloop"] if "is_varloop" in loop_config else False):
        raise ValueError(
            "Inkling-2 variable-loop (loop_config.is_varloop=True) is not supported"
        )

    core_start = int(loop_config["core_start"])
    core_end = int(loop_config["core_end"])
    num_passes = int(loop_config["num_passes"])
    if not (0 <= core_start < core_end <= num_physical_layers):
        raise ValueError(
            f"Invalid loop core range [{core_start}, {core_end}) for "
            f"num_physical_layers={num_physical_layers}"
        )
    if num_passes < 1:
        raise ValueError(f"loop_config.num_passes must be >= 1, got {num_passes}")

    for physical_idx in range(0, core_start):
        _append(physical_idx=physical_idx, pass_idx=0, loop_layer_idx=None)
    for pass_idx in range(num_passes):
        for loop_layer_idx, physical_idx in enumerate(range(core_start, core_end)):
            _append(
                physical_idx=physical_idx,
                pass_idx=pass_idx,
                loop_layer_idx=loop_layer_idx,
            )
    for physical_idx in range(core_end, num_physical_layers):
        _append(physical_idx=physical_idx, pass_idx=0, loop_layer_idx=None)

    return steps


def resolve_local_kv_heads(head_num_kv: int, tp_size: int = 1) -> int:
    """Resolve rank-local KV head count matching C++ MHAKVCacheSpec sharding."""
    if head_num_kv <= 0:
        raise ValueError(f"head_num_kv must be positive, got {head_num_kv}")
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if head_num_kv >= tp_size:
        if head_num_kv % tp_size != 0:
            raise ValueError(
                f"head_num_kv={head_num_kv} must be divisible by tp_size={tp_size}"
            )
        return head_num_kv // tp_size
    if tp_size % head_num_kv != 0:
        raise ValueError(
            f"tp_size={tp_size} must be divisible by head_num_kv={head_num_kv}"
        )
    return 1


def sconv_state_entry_elems(
    head_num_kv: int,
    head_dim: int,
    hidden_size: int,
    tp_size: int = 1,
) -> int:
    """Number of BF16 elements per lag slot in the packed sconv state."""
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    local_kv_dim = resolve_local_kv_heads(head_num_kv, tp_size) * head_dim
    return 2 * local_kv_dim + 2 * hidden_size


def compute_swa_active_tail_blocks(
    sliding_window_size: int, tokens_per_block: int
) -> int:
    """Minimum active SWA tail blocks needed to keep the full sliding window.

    With ``sliding_window_size = 1024`` and ``tokens_per_block = 64``, a query
    at offset 0 of a newly opened block still attends to the previous 1023
    tokens, which span ``ceil(1023 / 64) = 16`` completed blocks plus the
    active tail block -> 17 blocks.
    """
    if sliding_window_size <= 0:
        raise ValueError(
            f"sliding_window_size must be positive, got {sliding_window_size}"
        )
    if tokens_per_block <= 0:
        raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")
    window_blocks = (sliding_window_size - 1 + tokens_per_block - 1) // tokens_per_block
    return max(2, window_blocks + 1)


def resolve_kv_cache_data_type(kv_cache_dtype: KvCacheDataType) -> DataType:
    """Map ``KvCacheDataType`` to C++ ``DataType``."""
    if kv_cache_dtype == KvCacheDataType.FP8:
        return DataType.TYPE_FP8_E4M3
    return DataType.TYPE_BF16


def _mha_kv_desc(
    tag: str,
    group_type: CacheGroupType,
    kv_dtype: DataType,
    active_tail_blocks: Optional[int] = None,
) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.cache_type = KVCacheSpecType.MHA
    desc.is_state_cache = False
    desc.dtype = kv_dtype
    desc.group_type = group_type
    desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS

    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    desc.reuse = reuse

    if active_tail_blocks is not None:
        tail = CacheTailPolicyDesc()
        tail.active_tail_blocks = active_tail_blocks
        desc.tail = tail
    return desc


def _sconv_state_desc(
    entry_elems: int,
    sconv_kernel_size: int = DEFAULT_SCONV_KERNEL_SIZE,
) -> KVCacheSpecDesc:
    explicit_entry_count = sconv_kernel_size - 1
    if explicit_entry_count <= 0:
        raise ValueError(f"sconv_kernel_size must be >= 2, got {sconv_kernel_size}")
    desc = KVCacheSpecDesc()
    desc.tag = SCONV_STATE_TAG
    desc.cache_type = KVCacheSpecType.OPAQUE_STATE
    desc.is_state_cache = True
    desc.dtype = DataType.TYPE_BF16
    desc.entry_dtype = DataType.TYPE_BF16
    desc.entry_elems = entry_elems
    desc.entry_count_mode = OpaqueBlockEntryCountMode.EXPLICIT
    desc.explicit_entry_count = explicit_entry_count
    desc.group_type = CacheGroupType.FULL
    # sconv_state mixes TP-sharded k/v streams with replicated attn/mlp streams.
    desc.tp_transfer_mode = TpCacheTransferMode.LEGACY

    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    desc.reuse = reuse

    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = 0
    desc.tail = tail
    return desc


def build_inkling2_kv_cache_spec_descs(
    schedule: Sequence[Inkling2LayerStep],
    head_num_kv: int,
    head_dim: int,
    hidden_size: int,
    kv_dtype: DataType = DataType.TYPE_BF16,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    sconv_kernel_size: int = DEFAULT_SCONV_KERNEL_SIZE,
    tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Build per-logical-layer ``KVCacheSpecDesc`` lists for Inkling-2."""
    if not schedule:
        raise ValueError("schedule must be non-empty")

    swa_tail_blocks = compute_swa_active_tail_blocks(
        sliding_window_size, tokens_per_block
    )
    swa_desc = _mha_kv_desc(
        tag=SWA_KV_TAG,
        group_type=CacheGroupType.SWA,
        kv_dtype=kv_dtype,
        active_tail_blocks=swa_tail_blocks,
    )
    full_desc = _mha_kv_desc(
        tag=FULL_KV_TAG,
        group_type=CacheGroupType.FULL,
        kv_dtype=kv_dtype,
        active_tail_blocks=None,
    )
    sconv_desc = _sconv_state_desc(
        entry_elems=sconv_state_entry_elems(
            head_num_kv=head_num_kv,
            head_dim=head_dim,
            hidden_size=hidden_size,
            tp_size=tp_size,
        ),
        sconv_kernel_size=sconv_kernel_size,
    )

    return [[swa_desc if step.is_local else full_desc, sconv_desc] for step in schedule]


def configure_inkling2_kv_cache(
    model_config: Any,
    kv_cache_config: Any = None,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Configure Inkling-2's 48-logical-layer MHA + sconv KV cache specs."""
    from rtp_llm.models.inkling2.desc import get_inkling2_config

    cfg = get_inkling2_config(model_config)

    def _c(key: str, default=None):
        return cfg[key] if key in cfg else default

    schedule = build_inkling2_logical_schedule(
        num_physical_layers=int(_c("num_physical_layers", model_config.num_layers)),
        local_layer_ids=_c("local_layer_ids", []),
        loop_config=_c("loop_config"),
        n_layers_per_attn_res_block=int(
            _c("n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK)
        ),
    )
    sliding_window_size = int(
        _c(
            "sliding_window_size",
            model_config.attn_config.sliding_window or DEFAULT_SLIDING_WINDOW_SIZE,
        )
    )
    sconv_kernel_size = int(_c("sconv_kernel_size", DEFAULT_SCONV_KERNEL_SIZE))
    tokens_per_block = int(
        model_config.attn_config.tokens_per_block
        or (kv_cache_config.seq_size_per_block if kv_cache_config is not None else 0)
        or DEFAULT_SEQ_SIZE_PER_BLOCK
    )
    kv_dtype = resolve_kv_cache_data_type(model_config.attn_config.kv_cache_dtype)

    descs = build_inkling2_kv_cache_spec_descs(
        schedule=schedule,
        head_num_kv=int(model_config.attn_config.kv_head_num),
        head_dim=int(model_config.attn_config.size_per_head),
        hidden_size=int(model_config.hidden_size),
        kv_dtype=kv_dtype,
        sliding_window_size=sliding_window_size,
        sconv_kernel_size=sconv_kernel_size,
        tokens_per_block=tokens_per_block,
        tp_size=tp_size,
    )

    model_config.attn_config.sliding_window = sliding_window_size
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * len(schedule)
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = INKLING2_CACHE_KEY_HASH_SEED
    return descs


def build_inkling2_mtp_kv_cache_spec_descs(
    num_layers: int,
    hidden_size: int,
    kv_dtype: DataType = DataType.TYPE_BF16,
    tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
) -> List[List[KVCacheSpecDesc]]:
    """Build per-layer cache specs for Inkling-2 MTP (DFlash / RNN-Markov).

    C++ ``CacheConfig::mergeMTPModule`` requires every declared draft group tag to
    match an existing target group tag and cover every draft layer ``0..L-1``.
    Therefore:
      * ``full_kv`` covers all ``L`` draft layers (no SWA eviction; prefix reuse
        matches target ``full_kv``, while local draft layers still window indices).
      * ``sconv_state`` stores per-token ``f_rnn`` vectors in layer 0
        (``OPAQUE_STATE`` with ``explicit_entry_count = tokens_per_block`` and
        ``entry_elems = hidden_size``), matching target ``sconv_state`` policy.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    if tokens_per_block <= 0:
        raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")

    full_desc = _mha_kv_desc(
        tag=FULL_KV_TAG,
        group_type=CacheGroupType.FULL,
        kv_dtype=kv_dtype,
        active_tail_blocks=None,
    )
    frnn_desc = KVCacheSpecDesc()
    frnn_desc.tag = SCONV_STATE_TAG
    frnn_desc.cache_type = KVCacheSpecType.OPAQUE_STATE
    frnn_desc.is_state_cache = True
    frnn_desc.dtype = DataType.TYPE_BF16
    frnn_desc.entry_dtype = DataType.TYPE_BF16
    frnn_desc.entry_elems = int(hidden_size)
    frnn_desc.entry_count_mode = OpaqueBlockEntryCountMode.EXPLICIT
    frnn_desc.explicit_entry_count = int(tokens_per_block)
    frnn_desc.group_type = CacheGroupType.FULL
    frnn_desc.tp_transfer_mode = TpCacheTransferMode.LEGACY

    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    frnn_desc.reuse = reuse

    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = 0
    frnn_desc.tail = tail

    return [[full_desc, frnn_desc] for _ in range(int(num_layers))]


def configure_inkling2_mtp_kv_cache(
    model_config: Any,
    kv_cache_config: Any = None,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Configure Inkling-2 MTP's draft KV + f_rnn state cache specs."""
    del tp_size
    tokens_per_block = int(
        model_config.attn_config.tokens_per_block
        or (kv_cache_config.seq_size_per_block if kv_cache_config is not None else 0)
        or DEFAULT_SEQ_SIZE_PER_BLOCK
    )
    kv_dtype = resolve_kv_cache_data_type(model_config.attn_config.kv_cache_dtype)
    descs = build_inkling2_mtp_kv_cache_spec_descs(
        num_layers=int(model_config.num_layers),
        hidden_size=int(model_config.hidden_size),
        kv_dtype=kv_dtype,
        tokens_per_block=tokens_per_block,
    )
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * int(model_config.num_layers)
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = INKLING2_CACHE_KEY_HASH_SEED
    return descs
