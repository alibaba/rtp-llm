from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from rtp_llm.ops import SpeculativeType, TaskType
from rtp_llm.utils.time_util import timer_wrapper

if TYPE_CHECKING:
    from rtp_llm.async_decoder_engine.base_engine import BaseEngine
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.models.base_model import BaseModel
    from rtp_llm.models.propose_model.propose_model import ProposeModel


_AGREED_DECODE_MAX_BUCKETS = 32


def resolve_agreed_decode_capture_batch_sizes(
    buckets: list[int],
    concurrency_limit: int,
    max_generate_batch_size: int,
    *,
    max_buckets: int = _AGREED_DECODE_MAX_BUCKETS,
) -> list[int]:
    """Resolve and validate the sorted agreed-decode CUDA Graph capture catalog."""
    limits = [
        v for v in (int(concurrency_limit), int(max_generate_batch_size)) if v > 0
    ]
    effective_max = min(limits) if limits else 0

    if buckets:
        parsed = sorted(int(b) for b in buckets)
        if parsed[0] <= 0:
            raise ValueError(
                "agreed DP decode graphs require positive decode_capture_batch_sizes"
            )
        if len(set(parsed)) != len(parsed):
            raise ValueError(
                "agreed DP decode graphs require unique decode_capture_batch_sizes"
            )
        if len(parsed) > max_buckets:
            raise ValueError(
                f"agreed DP decode capture buckets exceed limit {max_buckets}: {len(parsed)}"
            )
        if effective_max > 0 and parsed[-1] > effective_max:
            raise ValueError(
                f"agreed DP decode capture bucket {parsed[-1]} exceeds effective batch limit {effective_max}"
            )
        return parsed

    if effective_max <= 0:
        raise ValueError(
            "agreed DP decode graphs require decode_capture_batch_sizes or a positive batch limit"
        )

    generated = [1]
    for size in (8, 16, 24, 32):
        if size <= effective_max:
            generated.append(size)
    generated.extend(range(48, effective_max + 1, 16))
    if generated[-1] != effective_max:
        generated.append(effective_max)
    if len(generated) <= max_buckets:
        return generated

    geometric = [size for size in (1, 2, 4, 8, 16, 24, 32) if size <= effective_max]
    base = 16
    while True:
        for size in (3 * base, 4 * base):
            if size <= effective_max:
                geometric.append(size)
        if 4 * base > effective_max:
            break
        base *= 2
    if geometric[-1] != effective_max:
        geometric.append(effective_max)
    if len(geometric) > max_buckets:
        return geometric[: max_buckets - 1] + [geometric[-1]]
    return geometric


def _require_reserve_decode_workspace(wrapper: object, error_msg: str):
    try:
        py_model = wrapper.py_model
    except AttributeError:
        py_model = None
    if py_model is None:
        raise ValueError(error_msg)
    try:
        return py_model.reserve_decode_workspace
    except AttributeError as exc:
        raise ValueError(error_msg) from exc


def _reserve_agreed_decode_workspaces(
    model: "BaseModel",
    engine_config: "EngineConfig",
    propose_model: Optional["ProposeModel"] = None,
) -> None:
    """Reserve fixed decode EP/attention scratch before C++ engine creation and KV sizing."""
    try:
        hw_cfg = engine_config.hw_kernel_config
    except AttributeError:
        hw_cfg = None
    if hw_cfg is None:
        return
    try:
        agreed = hw_cfg.enable_agreed_dp_decode
    except AttributeError:
        agreed = False
    try:
        cuda_graph = hw_cfg.enable_cuda_graph
    except AttributeError:
        cuda_graph = False
    if not (agreed and cuda_graph):
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("agreed DP decode CUDA graphs require CUDA")
    try:
        raw_concurrency_limit = engine_config.concurrency_config.concurrency_limit
    except AttributeError:
        raw_concurrency_limit = 0
    concurrency_limit = int(raw_concurrency_limit or 0)
    try:
        raw_max_generate_batch = engine_config.runtime_config.max_generate_batch_size
    except AttributeError:
        raw_max_generate_batch = 0
    max_generate_batch = int(raw_max_generate_batch or 0)
    try:
        raw_buckets = hw_cfg.decode_capture_batch_sizes
    except AttributeError:
        raw_buckets = []
    buckets = resolve_agreed_decode_capture_batch_sizes(
        list(raw_buckets or []),
        concurrency_limit,
        max_generate_batch,
    )
    # Propagate resolved buckets so C++ coordinator creation and CUDA graph
    # capture consume the exact same non-empty catalog as Python reservation.
    hw_cfg.decode_capture_batch_sizes = list(buckets)

    sp_cfg = engine_config.sp_config
    speculative = sp_cfg.type != SpeculativeType.NONE
    try:
        raw_gen_num = sp_cfg.gen_num_per_cycle
    except AttributeError:
        raw_gen_num = 0
    gen_num = int(raw_gen_num)
    target_width = gen_num + 1 if speculative and gen_num > 0 else 1

    reserve_decode_workspace = _require_reserve_decode_workspace(
        model, "agreed DP decode graphs require py_model.reserve_decode_workspace"
    )

    device_id = int(torch.cuda.current_device())
    workspace_bytes = int(reserve_decode_workspace(buckets, [target_width], device_id))
    if speculative:
        draft_model = propose_model.model if propose_model is not None else None
        reserve_sp_decode_workspace = _require_reserve_decode_workspace(
            draft_model,
            "agreed DP decode speculative graphs require py_sp_model.reserve_decode_workspace",
        )
        if sp_cfg.type == SpeculativeType.DSPARK:
            try:
                sample_from_anchor = bool(sp_cfg.sp_dspark_sample_from_anchor)
            except AttributeError:
                sample_from_anchor = True
            proposal_width = gen_num + int(not sample_from_anchor)
            draft_widths = sorted({proposal_width, target_width})
        else:
            draft_widths = [1, target_width]
        workspace_bytes += int(
            reserve_sp_decode_workspace(buckets, draft_widths, device_id)
        )

    logging.info(
        "Agreed DP decode workspace reserve=%d MiB",
        workspace_bytes // (1024 * 1024),
    )


@timer_wrapper(description="create async engine")
def create_engine(
    model: "BaseModel",
    engine_config: "EngineConfig",
    alog_conf_path: str,
    world_info=None,
    propose_model: Optional["ProposeModel"] = None,
) -> "BaseEngine":
    """
    Create an engine for the given model and config.

    Args:
        model: The BaseModel instance
        engine_config: EngineConfig instance containing runtime and parallelism configs
        alog_conf_path: Path to the alog configuration file
        world_info: Distributed world info (e.g., from get_world_info())
        propose_model: Optional propose model for speculative decoding
        mm_process_engine: Optional MMProcessEngine instance for multimodal processing in EmbeddingCppEngine

    Returns:
        BaseEngine instance
    """
    import torch

    from rtp_llm.ops import ensure_engine_ops_loaded

    ensure_engine_ops_loaded()
    torch.ops.rtp_llm.init_engine(alog_conf_path)

    from rtp_llm.models_py.distributed.all_reduce import prepare_collective_workspaces

    model_configs = [model.model_config]
    if propose_model is not None and propose_model.model is not None:
        model_configs.append(propose_model.model.model_config)
    prepare_collective_workspaces(model_configs, engine_config)
    _reserve_agreed_decode_workspaces(model, engine_config, propose_model)

    if model.model_config.task_type == TaskType.LANGUAGE_MODEL:
        from rtp_llm.async_decoder_engine.rpc_engine import LanguageCppEngine

        logging.info("create llm engine")
        return LanguageCppEngine(
            model=model,
            engine_config=engine_config,
            propose_model=propose_model,
        )
    else:
        from rtp_llm.async_decoder_engine.embedding.embedding_engine import (
            EmbeddingCppEngine,
        )

        logging.info("create embedding engine")
        return EmbeddingCppEngine(model, engine_config)
