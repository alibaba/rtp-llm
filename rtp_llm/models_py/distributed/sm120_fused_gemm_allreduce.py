"""RTP dispatch for the optional SM120 row-parallel projection workspace."""

from __future__ import annotations

import logging
import os
from typing import Callable, List, Optional, Tuple

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

logger = logging.getLogger(__name__)
SUPPORTED_TP_SIZES = (2, 4, 8)
DEFAULT_MAX_NUMEL = 16384 * 2560
_FUSED_COMM = None
_DEFERRED_TP_GROUP = None


def is_sm120_fused_gemm_ar_enabled() -> bool:
    """Enable eligible model projections by default; set the flag to 0 to opt out."""
    return os.environ.get("QWEN_SM120_FUSED_GEMM_AR", "1") == "1"


def _supports_device(device):
    """Match the SM120 110-SM workspace shipped for RTX PRO 5000."""
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return False
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor, props.multi_processor_count) == (12, 0, 110)


def _model_workspace_numel(models, engine_config):
    """Largest row-parallel projection produced in one scheduler step."""
    from rtp_llm.ops import RoleType, SpeculativeType

    width = max(
        (
            proj.N
            for model in models
            if model.py_model is not None
            for name, proj in model.py_model.named_modules()
            if name.rsplit(".", 1)[-1] in ("o_proj", "out_proj", "down_proj")
            and callable(getattr(proj, "forward_all_reduce", None))
            and getattr(proj, "scale_ue8m0", False)
            and proj.bias is None
            and proj.N % 64 == 0
            and proj.K % 128 == 0
        ),
        default=0,
    )
    runtime = engine_config.runtime_config
    role = engine_config.parallelism_config.role_type
    rows = 0
    if role in (RoleType.PREFILL, RoleType.PDFUSION):
        fifo = runtime.fifo_scheduler_config
        # FIFO also admits a single legal request larger than the batch budget.
        rows = max(
            fifo.max_batch_tokens_size, max(m.model_config.max_seq_len for m in models)
        )
        if fifo.prefill_chunk_size > 0:
            rows = min(rows, fifo.prefill_chunk_size)
    if role in (RoleType.DECODE, RoleType.PDFUSION):
        sp = engine_config.sp_config
        verify_width = (
            1 if sp.type == SpeculativeType.NONE else 1 + sp.gen_num_per_cycle
        )
        # PDFUSION can combine prefill and decode in one forward.
        rows += runtime.max_generate_batch_size * verify_width
    return width * rows


def _workspace_budget(free, total, runtime_mb, kv_mb):
    # After weights are loaded, leave headroom for runtime and configured KV.
    mib = 1024**2
    runtime = max(runtime_mb * mib, 2048 * mib, total // 20)
    return max(0, min(total // 100, free - runtime - max(0, kv_mb) * mib))


def _affordable_numel(requested, budget, tp_size):
    if budget <= 0:
        return 0
    from rtp_kernel.gemm_ar import sm120_fp8

    # The native layout includes page-aligned IPC staging and private scratch.
    # Its cost is monotone but may have plateaus at alignment boundaries.
    required_bytes = sm120_fp8.workspace_total_bytes
    if required_bytes(requested, tp_size) <= budget:
        return requested
    low, high = 0, requested - 1
    while low < high:
        mid = (low + high + 1) // 2
        if required_bytes(mid, tp_size) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def defer_model_gemm_allreduce(group, device):
    """Agree on admission before weight loading so all ranks take the same path."""
    global _DEFERRED_TP_GROUP
    try:
        eligible = is_sm120_fused_gemm_ar_enabled() and _supports_device(device)
    except Exception as exc:
        logger.warning("SM120 GEMM+AR device check declined: %s", exc)
        eligible = False
    flags = exchange_group_state(group, eligible, "sm120_gemm_ar_eligible")
    if any(flags) and not all(flags):
        logger.warning("SM120 GEMM+AR eligibility differs across TP ranks")
    _DEFERRED_TP_GROUP = group if all(flags) else None


def prepare_model_gemm_allreduce(models, engine_config):
    """Reserve one bounded workspace for the loaded target and draft."""
    group = _DEFERRED_TP_GROUP
    if group is None or get_sm120_fused_gemm_allreduce() is not None:
        return
    parallel = engine_config.parallelism_config
    device = torch.device("cuda", parallel.local_rank)
    capacity = 0
    try:
        requested = _model_workspace_numel(models, engine_config)
        if requested > 0:
            free, total = torch.cuda.mem_get_info(device)
            budget = _workspace_budget(
                free,
                total,
                engine_config.runtime_config.reserve_runtime_mem_mb,
                engine_config.kv_cache_config.kv_cache_mem_mb,
            )
            capacity = _affordable_numel(requested, budget, parallel.tp_size)
    except Exception as exc:
        logger.warning("SM120 GEMM+AR workspace admission declined: %s", exc)
    # Ranks can finish weight loading minutes apart. Use the process group's
    # startup timeout, then pass one identical capacity to the IPC constructor.
    capacities = [0] * parallel.tp_size
    dist.all_gather_object(capacities, capacity, group=group)
    capacity = min(capacities)
    if capacity > 0:
        init_sm120_fused_gemm_allreduce(group, device, max_numel=capacity, enabled=True)


def _load_kernel(world_size):
    from rtp_kernel.gemm_ar import sm120_fp8

    workspace = getattr(sm120_fp8, "Sm120Fp8GemmAllReduceWorkspace", None)
    if world_size not in getattr(sm120_fp8, "SUPPORTED_WORLD_SIZES", ()):
        raise RuntimeError(f"rtp-kernel does not support TP{world_size}")
    for method in ("supports", "agree_all", "fused_gemm_allreduce", "destroy"):
        if not callable(getattr(workspace, method, None)):
            raise RuntimeError(f"rtp-kernel workspace lacks {method}")
    return workspace


def has_module_hooks(module: object) -> bool:
    """Return True if local or global PyTorch forward hooks are active on ``module``."""
    if getattr(module, "_forward_hooks", None) or getattr(
        module, "_forward_pre_hooks", None
    ):
        return True
    if (
        torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return True
    return False


_WRAPPER_OVERRIDE_ATTRS: Tuple[str, ...] = ("forward", "_should_use_flashinfer")
_BACKEND_OVERRIDE_ATTRS: Tuple[str, ...] = (
    "forward",
    "quantize_input",
    "forward_quantized",
)


def _has_method_override(module: object, attrs: Tuple[str, ...]) -> bool:
    """Return True if any method in ``attrs`` is overridden on the instance ``__dict__``."""
    inst_dict = getattr(module, "__dict__", None)
    return bool(inst_dict) and any(name in inst_dict for name in attrs)


def has_linear_hooks(module: object) -> bool:
    """Return True if forward hooks or instance method overrides exist on ``module`` or wrapped FP8 children."""
    if has_module_hooks(module) or _has_method_override(
        module, _WRAPPER_OVERRIDE_ATTRS + _BACKEND_OVERRIDE_ATTRS
    ):
        return True
    for attr in ("_deepgemm_linear", "_flashinfer_linear"):
        sub = getattr(module, attr, None)
        if sub is not None and (
            has_module_hooks(sub) or _has_method_override(sub, _BACKEND_OVERRIDE_ATTRS)
        ):
            return True
    return False


def _reduce_into(
    output: torch.Tensor,
    group: Group,
    *,
    out: Optional[torch.Tensor] = None,
    fallback_all_reduce: Optional[Callable] = None,
) -> torch.Tensor:
    """Run fallback AllReduce and guarantee caller-provided ``out`` receives the reduced result."""
    reduce_fn = fallback_all_reduce if fallback_all_reduce is not None else all_reduce
    reduced = reduce_fn(output, group=group)
    if out is not None and reduced is not out:
        if reduced.data_ptr() != out.data_ptr() or reduced.shape != out.shape:
            out.copy_(reduced)
        return out
    return reduced


class Sm120FusedGemmAllReduceCommunicator:
    """Bind one RTP TP group to its own kernel workspace."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_numel: int = DEFAULT_MAX_NUMEL,
        *,
        ce_wait_mode: int = 4,
        workspace_cls=None,
    ) -> None:
        if workspace_cls is None:
            workspace_cls = _load_kernel(dist.get_world_size(group))
        self._workspace = workspace_cls(
            group, device=device, max_numel=max_numel, ce_wait_mode=ce_wait_mode
        )
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._workspace, name)

    def can_fuse(self, a_fp8, a_scale, b_fp8, b_scale, out=None):
        return not self._closed and self._workspace.supports(
            a_fp8, a_scale, b_fp8, b_scale, out=out
        )

    def agree_fuse(self, local_ok: bool) -> bool:
        return not self._closed and self._workspace.agree_all(bool(local_ok))

    def fused_gemm_allreduce(
        self,
        a_fp8,
        a_scale,
        b_fp8,
        b_scale,
        *,
        out=None,
        engine="auto",
        force_split_k=0,
        engine1p_variant=0,
        tile_variant=-1,
        chunk_m_blocks=None,
        ce_wait_mode=None,
    ):
        return self._workspace.fused_gemm_allreduce(
            a_fp8,
            a_scale,
            b_fp8,
            b_scale,
            out=out,
            engine=engine,
            force_split_k=force_split_k,
            engine1p_variant=engine1p_variant,
            tile_variant=tile_variant,
            chunk_m_blocks=chunk_m_blocks,
            ce_wait_mode=ce_wait_mode,
        )

    def standalone_ce_allreduce(
        self, inp, *, out=None, num_chunks=3, ce_wait_mode=None
    ):
        return self._workspace.standalone_ce_allreduce(
            inp, out=out, num_chunks=num_chunks, ce_wait_mode=ce_wait_mode
        )

    def destroy(self):
        if not self._closed:
            self._closed = True
            self._workspace.destroy()


def init_sm120_fused_gemm_allreduce(
    group, device, *, max_numel=None, enabled=None, ce_wait_mode=4
):
    global _FUSED_COMM
    comm = get_sm120_fused_gemm_allreduce()
    if comm is not None:
        return comm

    if enabled is None:
        # Generic eager group setup has no model or scheduler budget. Only an
        # explicit opt-in may allocate the fixed-size workspace in that case.
        if max_numel is None:
            enabled = os.environ.get("QWEN_SM120_FUSED_GEMM_AR") == "1"
        else:
            enabled = is_sm120_fused_gemm_ar_enabled()
    world_size = dist.get_world_size(group)
    factory = capacity = wait_mode = error = None
    if enabled:
        try:
            if world_size not in SUPPORTED_TP_SIZES:
                raise ValueError(f"unsupported TP size {world_size}")
            capacity = DEFAULT_MAX_NUMEL if max_numel is None else int(max_numel)
            if capacity <= 0:
                raise ValueError("max_numel must be positive")
            wait_mode = int(ce_wait_mode)
            device = torch.device(device)
            if not _supports_device(device):
                raise ValueError("requires an SM120 device with 110 SMs")
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("workspace creation during CUDA Graph capture")
            factory = _load_kernel(world_size)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    peers = exchange_group_state(
        group, [bool(enabled), capacity, wait_mode, error], "sm120_gemm_ar_preflight"
    )
    if not all(row[0] for row in peers):
        if any(row[0] for row in peers):
            logger.warning("SM120 GEMM+AR opt-in differs across TP ranks")
        return None
    if any(row[3] for row in peers) or len({(row[1], row[2]) for row in peers}) != 1:
        logger.warning("SM120 GEMM+AR preflight declined across TP ranks: %s", peers)
        return None

    # Kernel construction handles topology, IPC admission and collective rollback.
    try:
        comm = Sm120FusedGemmAllReduceCommunicator(
            group, device, capacity, ce_wait_mode=wait_mode, workspace_cls=factory
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    peers = exchange_group_state(
        group, [comm is not None, error], "sm120_gemm_ar_initialized"
    )
    if not all(row[0] for row in peers):
        if any(row[0] for row in peers):
            # Destroy includes a barrier. It cannot run on a subset of TP ranks.
            raise RuntimeError(f"Non-atomic rtp-kernel GEMM+AR initialization: {peers}")
        logger.warning("SM120 GEMM+AR initialization failed: %s", peers)
        return None
    _FUSED_COMM = comm
    return comm


def get_sm120_fused_gemm_allreduce() -> Optional[Sm120FusedGemmAllReduceCommunicator]:
    return (
        _FUSED_COMM if (_FUSED_COMM is not None and not _FUSED_COMM._closed) else None
    )


def destroy_sm120_fused_gemm_allreduce() -> None:
    global _FUSED_COMM, _DEFERRED_TP_GROUP
    _DEFERRED_TP_GROUP = None
    if _FUSED_COMM is not None:
        try:
            _FUSED_COMM.destroy()
        finally:
            _FUSED_COMM = None


def fused_fp8_linear_all_reduce(
    linear,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    group: Group = Group.TP,
    *,
    out: Optional[torch.Tensor] = None,
    fallback_all_reduce: Optional[Callable] = None,
    fallback_gemm: Optional[Callable[[], torch.Tensor]] = None,
    outer_module: Optional[object] = None,
    skip_agree: bool = False,
) -> torch.Tensor:
    """Dispatch FP8 group128 UE8M0 GEMM + TP2/TP4/TP8 AllReduce with cross-rank consensus."""
    comm = get_sm120_fused_gemm_allreduce()
    if comm is not None and group == Group.TP:
        local_ok = (
            getattr(linear, "scale_ue8m0", False)
            and getattr(linear, "bias", None) is None
            and not has_linear_hooks(linear)
            and (outer_module is None or not has_linear_hooks(outer_module))
            and comm.can_fuse(
                input_fp8, input_scales, linear.weight, linear.weight_scales, out=out
            )
        )
        agreed = local_ok if skip_agree else comm.agree_fuse(local_ok)
        if agreed:
            return comm.fused_gemm_allreduce(
                input_fp8, input_scales, linear.weight, linear.weight_scales, out=out
            )

    if fallback_gemm is not None:
        output = fallback_gemm()
    elif callable(linear):
        # Invoke nn.Module.__call__ so registered forward/pre-forward hooks execute on fallback.
        output = linear(input_fp8, out=out, input_scales=input_scales)
    else:
        output = linear.forward_quantized(input_fp8, input_scales, out=out)
    return _reduce_into(output, group, out=out, fallback_all_reduce=fallback_all_reduce)
