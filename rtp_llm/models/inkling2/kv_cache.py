"""Inkling-2 / Inkling-2-Loop logical layer schedule and KV+sconv cache descriptors."""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from rtp_llm.ops import (
    CacheGroupType,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    DataType,
    HybridAttentionType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    KvCacheDataType,
    OpaqueBlockEntryCountMode,
    TpCacheTransferMode,
)

SWA_KV_TAG = "swa_kv"
FULL_KV_TAG = "full_kv"
SCONV_STATE_TAG = "sconv_state"
INKLING2_CACHE_KEY_HASH_SEED = 0x494E4B4C494E4732

DEFAULT_SLIDING_WINDOW_SIZE = 1024
DEFAULT_SCONV_KERNEL_SIZE = 4
DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK = 6
DEFAULT_SEQ_SIZE_PER_BLOCK = 64


@dataclass(frozen=True)
class Inkling2LayerStep:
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
    if num_physical_layers <= 0:
        raise ValueError(f"num_physical_layers must be positive, got {num_physical_layers}")
    if n_layers_per_attn_res_block <= 0:
        raise ValueError(f"n_layers_per_attn_res_block must be positive, got {n_layers_per_attn_res_block}")

    local_set = {int(lid) for lid in local_layer_ids}
    invalid_local = sorted(lid for lid in local_set if not 0 <= lid < num_physical_layers)
    if invalid_local:
        raise ValueError(f"local_layer_ids out of range [0, {num_physical_layers}): {invalid_local}")

    steps: List[Inkling2LayerStep] = []

    def _append(physical_idx: int, pass_idx: int, loop_layer_idx: Optional[int]) -> None:
        steps.append(
            Inkling2LayerStep(
                logical_idx=len(steps), physical_idx=physical_idx, pass_idx=pass_idx,
                loop_layer_idx=loop_layer_idx, is_local=physical_idx in local_set,
                is_block_boundary=(physical_idx % n_layers_per_attn_res_block == 0),
            )
        )

    if not loop_config:
        for pid in range(num_physical_layers):
            _append(pid, 0, None)
        return steps

    if bool(loop_config["is_varloop"] if "is_varloop" in loop_config else False):
        raise ValueError("Inkling-2 variable-loop (loop_config.is_varloop=True) is not supported")

    core_start, core_end, num_passes = int(loop_config["core_start"]), int(loop_config["core_end"]), int(loop_config["num_passes"])
    if not (0 <= core_start < core_end <= num_physical_layers):
        raise ValueError(f"Invalid loop core range [{core_start}, {core_end}) for num_physical_layers={num_physical_layers}")
    if num_passes < 1:
        raise ValueError(f"loop_config.num_passes must be >= 1, got {num_passes}")

    for pid in range(0, core_start):
        _append(pid, 0, None)
    for pass_idx in range(num_passes):
        for loop_idx, pid in enumerate(range(core_start, core_end)):
            _append(pid, pass_idx, loop_idx)
    for pid in range(core_end, num_physical_layers):
        _append(pid, 0, None)
    return steps


def resolve_local_kv_heads(head_num_kv: int, tp_size: int = 1) -> int:
    if head_num_kv <= 0:
        raise ValueError(f"head_num_kv must be positive, got {head_num_kv}")
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if head_num_kv >= tp_size:
        if head_num_kv % tp_size != 0:
            raise ValueError(f"head_num_kv={head_num_kv} must be divisible by tp_size={tp_size}")
        return head_num_kv // tp_size
    if tp_size % head_num_kv != 0:
        raise ValueError(f"tp_size={tp_size} must be divisible by head_num_kv={head_num_kv}")
    return 1


def sconv_state_entry_elems(head_num_kv: int, head_dim: int, hidden_size: int, tp_size: int = 1) -> int:
    if head_dim <= 0 or hidden_size <= 0:
        raise ValueError(f"head_dim and hidden_size must be positive, got {head_dim}, {hidden_size}")
    return 2 * resolve_local_kv_heads(head_num_kv, tp_size) * head_dim + 2 * hidden_size


def compute_swa_active_tail_blocks(sliding_window_size: int, tokens_per_block: int) -> int:
    if sliding_window_size <= 0 or tokens_per_block <= 0:
        raise ValueError(f"sliding_window_size and tokens_per_block must be positive, got {sliding_window_size}, {tokens_per_block}")
    return max(2, (sliding_window_size - 1 + tokens_per_block - 1) // tokens_per_block + 1)


def resolve_kv_cache_data_type(kv_cache_dtype: KvCacheDataType) -> DataType:
    return DataType.TYPE_FP8_E4M3 if kv_cache_dtype == KvCacheDataType.FP8 else DataType.TYPE_BF16


def _reuse_policy() -> CacheReusePolicyDesc:
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    return reuse


def _mha_kv_desc(tag: str, group_type: CacheGroupType, kv_dtype: DataType, active_tail_blocks: Optional[int] = None) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.cache_type = KVCacheSpecType.MHA
    desc.is_state_cache = False
    desc.dtype = kv_dtype
    desc.group_type = group_type
    desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS
    desc.reuse = _reuse_policy()
    if active_tail_blocks is not None:
        tail = CacheTailPolicyDesc()
        tail.active_tail_blocks = active_tail_blocks
        desc.tail = tail
    return desc


def _opaque_state_desc(entry_elems: int, explicit_entry_count: int) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = SCONV_STATE_TAG
    desc.cache_type = KVCacheSpecType.OPAQUE_STATE
    desc.is_state_cache = True
    desc.dtype = DataType.TYPE_BF16
    desc.entry_dtype = DataType.TYPE_BF16
    desc.entry_elems = int(entry_elems)
    desc.entry_count_mode = OpaqueBlockEntryCountMode.EXPLICIT
    desc.explicit_entry_count = int(explicit_entry_count)
    desc.group_type = CacheGroupType.FULL
    desc.tp_transfer_mode = TpCacheTransferMode.LEGACY
    desc.reuse = _reuse_policy()
    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = 0
    desc.tail = tail
    return desc


def build_inkling2_kv_cache_spec_descs(
    schedule: Sequence[Inkling2LayerStep], head_num_kv: int, head_dim: int, hidden_size: int,
    kv_dtype: DataType = DataType.TYPE_BF16, sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    sconv_kernel_size: int = DEFAULT_SCONV_KERNEL_SIZE, tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    if not schedule:
        raise ValueError("schedule must be non-empty")
    if sconv_kernel_size < 2:
        raise ValueError(f"sconv_kernel_size must be >= 2, got {sconv_kernel_size}")
    swa_desc = _mha_kv_desc(SWA_KV_TAG, CacheGroupType.SWA, kv_dtype, compute_swa_active_tail_blocks(sliding_window_size, tokens_per_block))
    full_desc = _mha_kv_desc(FULL_KV_TAG, CacheGroupType.FULL, kv_dtype)
    sconv_desc = _opaque_state_desc(sconv_state_entry_elems(head_num_kv, head_dim, hidden_size, tp_size), sconv_kernel_size - 1)
    return [[swa_desc if step.is_local else full_desc, sconv_desc] for step in schedule]


def _finalize_kv_cache(model_config: Any, descs: List[List[KVCacheSpecDesc]], num_layers: int) -> List[List[KVCacheSpecDesc]]:
    model_config.hybrid_attention_config.hybrid_attention_types = [HybridAttentionType.NONE] * num_layers
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = INKLING2_CACHE_KEY_HASH_SEED
    return descs


def configure_inkling2_kv_cache(model_config: Any, kv_cache_config: Any = None, tp_size: int = 1) -> List[List[KVCacheSpecDesc]]:
    from rtp_llm.models.inkling2.desc import get_inkling2_config

    cfg = get_inkling2_config(model_config)
    def _c(key: str, default=None):
        return cfg[key] if key in cfg else default

    schedule = build_inkling2_logical_schedule(
        num_physical_layers=int(_c("num_physical_layers", model_config.num_layers)),
        local_layer_ids=_c("local_layer_ids", []),
        loop_config=_c("loop_config"),
        n_layers_per_attn_res_block=int(_c("n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK)),
    )
    sliding_window_size = int(
        _c("sliding_window_size", model_config.attn_config.sliding_window or DEFAULT_SLIDING_WINDOW_SIZE)
    )
    sconv_kernel_size = int(_c("sconv_kernel_size", DEFAULT_SCONV_KERNEL_SIZE))
    tokens_per_block = int(
        model_config.attn_config.tokens_per_block
        or (kv_cache_config.seq_size_per_block if kv_cache_config is not None else 0)
        or DEFAULT_SEQ_SIZE_PER_BLOCK
    )
    descs = build_inkling2_kv_cache_spec_descs(
        schedule=schedule, head_num_kv=int(model_config.attn_config.kv_head_num),
        head_dim=int(model_config.attn_config.size_per_head), hidden_size=int(model_config.hidden_size),
        kv_dtype=resolve_kv_cache_data_type(model_config.attn_config.kv_cache_dtype),
        sliding_window_size=sliding_window_size, sconv_kernel_size=sconv_kernel_size,
        tokens_per_block=tokens_per_block, tp_size=tp_size,
    )
    model_config.attn_config.sliding_window = sliding_window_size
    return _finalize_kv_cache(model_config, descs, len(schedule))


def build_inkling2_mtp_kv_cache_spec_descs(
    num_layers: int, hidden_size: int, kv_dtype: DataType = DataType.TYPE_BF16,
    tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
) -> List[List[KVCacheSpecDesc]]:
    if num_layers <= 0 or hidden_size <= 0 or tokens_per_block <= 0:
        raise ValueError(f"num_layers, hidden_size, tokens_per_block must be positive, got {num_layers}, {hidden_size}, {tokens_per_block}")
    full_desc = _mha_kv_desc(FULL_KV_TAG, CacheGroupType.FULL, kv_dtype)
    frnn_desc = _opaque_state_desc(hidden_size, tokens_per_block)
    return [[full_desc, frnn_desc] for _ in range(int(num_layers))]


def configure_inkling2_mtp_kv_cache(model_config: Any, kv_cache_config: Any = None, tp_size: int = 1) -> List[List[KVCacheSpecDesc]]:
    del tp_size
    tokens_per_block = int(
        model_config.attn_config.tokens_per_block
        or (kv_cache_config.seq_size_per_block if kv_cache_config is not None else 0)
        or DEFAULT_SEQ_SIZE_PER_BLOCK
    )
    descs = build_inkling2_mtp_kv_cache_spec_descs(
        num_layers=int(model_config.num_layers), hidden_size=int(model_config.hidden_size),
        kv_dtype=resolve_kv_cache_data_type(model_config.attn_config.kv_cache_dtype),
        tokens_per_block=tokens_per_block,
    )
    return _finalize_kv_cache(model_config, descs, int(model_config.num_layers))
