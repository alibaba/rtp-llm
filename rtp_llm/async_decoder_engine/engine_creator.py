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


def _reserve_agreed_decode_workspaces(
    model: "BaseModel",
    engine_config: "EngineConfig",
    propose_model: Optional["ProposeModel"] = None,
) -> None:
    """Reserve fixed decode EP/attention scratch before C++ engine creation and KV sizing."""
    hw_cfg = getattr(engine_config, "hw_kernel_config", None)
    if not (
        getattr(hw_cfg, "enable_agreed_dp_decode", False)
        and getattr(hw_cfg, "enable_cuda_graph", False)
    ):
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("agreed DP decode CUDA graphs require CUDA")
    concurrency_limit = int(
        getattr(
            getattr(engine_config, "concurrency_config", None),
            "concurrency_limit",
            0,
        )
        or 0
    )
    max_generate_batch = int(
        getattr(
            getattr(engine_config, "runtime_config", None),
            "max_generate_batch_size",
            0,
        )
        or 0
    )
    buckets = resolve_agreed_decode_capture_batch_sizes(
        list(getattr(hw_cfg, "decode_capture_batch_sizes", []) or []),
        concurrency_limit,
        max_generate_batch,
    )
    # Propagate resolved buckets so C++ coordinator creation and CUDA graph
    # capture consume the exact same non-empty catalog as Python reservation.
    hw_cfg.decode_capture_batch_sizes = list(buckets)

    sp_cfg = engine_config.sp_config
    speculative = sp_cfg.type != SpeculativeType.NONE
    gen_num = int(getattr(sp_cfg, "gen_num_per_cycle", 0))
    target_width = gen_num + 1 if speculative and gen_num > 0 else 1

    py_model = getattr(model, "py_model", None)
    if py_model is None or not hasattr(py_model, "reserve_decode_workspace"):
        raise ValueError(
            "agreed DP decode graphs require py_model.reserve_decode_workspace"
        )

    device_id = int(torch.cuda.current_device())
    workspace_bytes = int(
        py_model.reserve_decode_workspace(buckets, [target_width], device_id)
    )
    if speculative:
        draft_model = propose_model.model if propose_model is not None else None
        py_sp_model = getattr(draft_model, "py_model", None)
        if py_sp_model is None or not hasattr(py_sp_model, "reserve_decode_workspace"):
            raise ValueError(
                "agreed DP decode speculative graphs require py_sp_model.reserve_decode_workspace"
            )
        if sp_cfg.type == SpeculativeType.DSPARK:
            sample_from_anchor = bool(
                getattr(sp_cfg, "sp_dspark_sample_from_anchor", True)
            )
            draft_widths = [gen_num + int(not sample_from_anchor)]
        else:
            draft_widths = [1, target_width]
        workspace_bytes += int(
            py_sp_model.reserve_decode_workspace(buckets, draft_widths, device_id)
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
