"""ROCm-only helpers that tune engine configuration for a vendor backend.

These helpers run only after the backend table has selected a vendor
implementation, so they may assume the vendor package imports cleanly.
"""

import logging
from typing import TYPE_CHECKING

import torch

from rtp_llm.device.rocm.common import ATOM_REPLAY_POLICY
from rtp_llm.ops import DataType, KVCacheSpecType, LinearStateLayout, RoleType

if TYPE_CHECKING:
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.config.model_config import ModelConfig


def configure_ssm_replay(
    model_config: "ModelConfig", engine_config: "EngineConfig"
) -> None:
    """Select the request-owned state pool for supported ATOM MTP targets."""
    cache = engine_config.kv_cache_config
    parallel = engine_config.parallelism_config
    cp = parallel.prefill_cp_config
    sp = engine_config.sp_config
    linear = model_config.linear_attention_config
    role = parallel.role_type
    if cache.linear_ssm_double_buffer:
        # An explicit double buffer takes precedence over automatic single-state replay.
        return
    if not (
        torch.version.hip
        and (
            role == RoleType.PDFUSION
            or (role == RoleType.DECODE and not cache.reuse_cache)
        )
        and parallel.tp_size == parallel.local_world_size == 2
        and parallel.pp_size == parallel.dp_size == 1
        and not cp.is_enabled()
        and not cp.is_prefill_enabled()
        and not cp.kv_cache_sharded
        and cp.prefill_cp_size <= 1
        and not cache.enable_remote_cache
        and not sp.tree_decode_config
        and 1 <= sp.gen_num_per_cycle <= 3
        and model_config.attn_config.tokens_per_block > sp.gen_num_per_cycle
        and linear.ssm_state_dtype == DataType.TYPE_FP32
        and linear.conv_state_dtype == DataType.TYPE_BF16
        and linear.linear_key_head_dim == linear.linear_value_head_dim == 128
        and torch.cuda.device_count() == 2
    ):
        return

    linear_layouts = {
        desc.linear_state_layout
        for layer in model_config.kv_cache_spec_descs
        for desc in layer
        if desc.cache_type == KVCacheSpecType.LINEAR
    }
    if linear_layouts != {LinearStateLayout.SPLIT_EXPORT}:
        return
    if not _atom_replay_requested():
        return

    cache.linear_ssm_replay = True
    expected_slots = engine_config.runtime_config.max_generate_batch_size + 1
    if not cache.linear_pool_blocks:
        cache.linear_pool_blocks = expected_slots
    elif cache.linear_pool_blocks > expected_slots:
        logging.warning(
            "ATOM MTP single SSM replay uses linear_pool_blocks=%d as request-state slots "
            "(max_generate_batch_size=%d only requires %d slots; excess slots reserve extra HBM)",
            cache.linear_pool_blocks,
            engine_config.runtime_config.max_generate_batch_size,
            expected_slots,
        )
    logging.info("ATOM MTP single SSM replay pool: %d slots", cache.linear_pool_blocks)


def _atom_replay_requested() -> bool:
    """Whether ATOM asks for request-owned single SSM replay pools.

    Callers reach this only after the ATOM package imported cleanly, so a
    *missing* policy module is version skew (warn, keep the default) while an
    import error raised from inside it is a broken install and must surface.
    """
    try:
        module = __import__(ATOM_REPLAY_POLICY, fromlist=["replay_mode"])
    except ModuleNotFoundError as exc:
        # Distinguish "this module is absent" (skew) from a missing dependency
        # inside it (a real packaging bug that must not be swallowed).
        if exc.name is not None and (
            exc.name == ATOM_REPLAY_POLICY
            or ATOM_REPLAY_POLICY.startswith(f"{exc.name}.")
        ):
            logging.warning(
                "ATOM is installed but %s is missing; keeping the default SSM "
                "replay policy",
                ATOM_REPLAY_POLICY,
            )
            return False
        raise

    return module.replay_mode() == "1"
