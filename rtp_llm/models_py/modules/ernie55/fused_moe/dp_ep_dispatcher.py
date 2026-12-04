"""DP + EP collective dispatcher for ERNIE-5.5 Fused Latent MoE.

Implements the ``dp_ep_dispatcher`` protocol consumed by
:class:`ErnieFusedLatentMoe`:
  * ``begin_step(local_tokens, *, is_cuda_graph=False, fixed_pad_tokens=None)``
  * ``dispatch(z_fp8, z_scale, probs, top_indices) -> (recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle)``
  * ``combine(routed_recv, handle) -> routed_local [local_tokens, latent_dim]`` (FP32, BEFORE ``latent_norm``)
  * ``end_step()``

Supports two step modes:
  1. CUDA-Graph / Fixed-Capacity Decode (``is_cuda_graph=True`` or ``fixed_pad_tokens is not None``):
     Zero ``.item()`` host syncs, zero ``all_gather(local_n)``, persistent padded
     buffers, Triton pack/pad + ``all_gather`` + Triton TMA scale unpack +
     ``reduce_scatter`` + ``[:local_tokens]`` slice.
  2. Eager Dynamic (``is_cuda_graph=False`` and ``fixed_pad_tokens is None``):
     Single 1-element ``int64`` host-CPU Gloo ``all_reduce(MAX)`` in ``begin_step``
     (once per forward step, never per layer, 0 GPU ``cudaMemcpy`` / 0 ``at::native``
     kernels; falling back to ``_all_gather`` for custom GPU communicators),
     followed by the same Triton pack/unpack + ``all_gather`` / ``reduce_scatter``
     path across all MoE layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    reduce_scatter,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_contiguous_fp8_scale,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    planned_moe_rank_counts,
)

_FP8_DTYPE = torch.float8_e4m3fn
_GROUP_SIZE = 128

_STAGE_GLOO_GROUPS: dict[Tuple[int, ...], dist.ProcessGroup] = {}
_STAGE_GLOO_WORLD_REF: Optional[Any] = None


def _get_or_create_stage_gloo_group(ep_size: int) -> Optional[dist.ProcessGroup]:
    """Create once and cache a host-CPU Gloo process group across ``range(ep_size)``."""
    global _STAGE_GLOO_WORLD_REF
    if ep_size <= 1 or not dist.is_initialized() or not dist.is_gloo_available():
        return None
    if dist.get_world_size() != ep_size:
        return None
    world_pg = dist.group.WORLD
    if world_pg is not _STAGE_GLOO_WORLD_REF:
        _STAGE_GLOO_GROUPS.clear()
        _STAGE_GLOO_WORLD_REF = world_pg
    ranks = tuple(range(ep_size))
    pg = _STAGE_GLOO_GROUPS[ranks] if ranks in _STAGE_GLOO_GROUPS else None
    if pg is not None:
        return pg
    pg = dist.new_group(ranks=list(ranks), backend="gloo")
    _STAGE_GLOO_GROUPS[ranks] = pg
    return pg


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


@dataclass(frozen=True)
class DpEpDispatchHandle:
    local_tokens: int
    pad_tokens: int
    valid_tokens: Optional[int] = None


@dataclass
class _DpEpFixedWorkspace:
    pad_m: int
    send_z_fp8: torch.Tensor
    send_z_scale: torch.Tensor
    send_probs: torch.Tensor
    send_indices: torch.Tensor
    recv_z_fp8: torch.Tensor
    gathered_z_scale: torch.Tensor
    recv_z_scale: torch.Tensor
    recv_probs: torch.Tensor
    recv_indices: torch.Tensor
    scattered_routed: torch.Tensor
    ar_routed: torch.Tensor
    send_packed: Optional[torch.Tensor] = None
    recv_packed: Optional[torch.Tensor] = None


@dataclass
class _DpEpDynamicWorkspace:
    cap_pad_m: int
    send_z_fp8: torch.Tensor
    send_z_scale: torch.Tensor
    send_probs: torch.Tensor
    send_indices: torch.Tensor
    recv_z_scale_buf: torch.Tensor
    send_packed: Optional[torch.Tensor] = None


@triton.jit(do_not_specialize=["local_tokens", "stride_si_k"])
def _dp_ep_pack_dispatch_kernel(
    z_in_ptr,
    s_in_ptr,
    p_in_ptr,
    i_in_ptr,
    z_out_ptr,
    s_out_ptr,
    p_out_ptr,
    i_out_ptr,
    local_tokens,
    stride_zi_m,
    stride_si_m,
    stride_si_k,
    stride_pi_m,
    stride_ii_m,
    stride_zo_m,
    stride_so_m,
    stride_po_m,
    stride_io_m,
    HIDDEN_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALE_K: tl.constexpr,
    SCALE_K_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)

    offs_sk = tl.arange(0, SCALE_K_PAD)
    mask_sk = offs_sk < SCALE_K
    offs_tk = tl.arange(0, TOPK_PAD)
    mask_tk = offs_tk < TOPK

    stride_zi_m_i64 = tl.cast(stride_zi_m, tl.int64)
    stride_si_m_i64 = tl.cast(stride_si_m, tl.int64)
    stride_si_k_i64 = tl.cast(stride_si_k, tl.int64)
    stride_pi_m_i64 = tl.cast(stride_pi_m, tl.int64)
    stride_ii_m_i64 = tl.cast(stride_ii_m, tl.int64)

    stride_zo_m_i64 = tl.cast(stride_zo_m, tl.int64)
    stride_so_m_i64 = tl.cast(stride_so_m, tl.int64)
    stride_po_m_i64 = tl.cast(stride_po_m, tl.int64)
    stride_io_m_i64 = tl.cast(stride_io_m, tl.int64)

    if m < local_tokens:
        for k0 in tl.static_range(0, HIDDEN_K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < HIDDEN_K
            zv = tl.load(z_in_ptr + m * stride_zi_m_i64 + offs_k, mask=mask_k)
            tl.store(z_out_ptr + m * stride_zo_m_i64 + offs_k, zv, mask=mask_k)
        sv = tl.load(
            s_in_ptr + m * stride_si_m_i64 + offs_sk * stride_si_k_i64,
            mask=mask_sk,
        )
        tl.store(s_out_ptr + m * stride_so_m_i64 + offs_sk, sv, mask=mask_sk)
        pv = tl.load(
            p_in_ptr + m * stride_pi_m_i64 + offs_tk, mask=mask_tk, other=0.0
        ).to(tl.float32)
        tl.store(p_out_ptr + m * stride_po_m_i64 + offs_tk, pv, mask=mask_tk)
        iv = tl.load(
            i_in_ptr + m * stride_ii_m_i64 + offs_tk, mask=mask_tk, other=-1
        ).to(tl.int32)
        tl.store(i_out_ptr + m * stride_io_m_i64 + offs_tk, iv, mask=mask_tk)
    else:
        zero_fp8 = tl.zeros([BLOCK_K], dtype=tl.float32).to(z_out_ptr.dtype.element_ty)
        for k0 in tl.static_range(0, HIDDEN_K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < HIDDEN_K
            tl.store(z_out_ptr + m * stride_zo_m_i64 + offs_k, zero_fp8, mask=mask_k)
        if SCALE_UE8M0:
            tl.store(
                s_out_ptr + m * stride_so_m_i64 + offs_sk, 0x7F7F7F7F, mask=mask_sk
            )
        else:
            tl.store(s_out_ptr + m * stride_so_m_i64 + offs_sk, 1.0, mask=mask_sk)
        tl.store(p_out_ptr + m * stride_po_m_i64 + offs_tk, 0.0, mask=mask_tk)
        tl.store(i_out_ptr + m * stride_io_m_i64 + offs_tk, -1, mask=mask_tk)


@triton.jit(do_not_specialize=["total_m", "stride_out_k"])
def _dp_ep_unpack_scale_kernel(
    gathered_s_ptr,
    out_s_ptr,
    total_m,
    stride_in_m,
    stride_out_m,
    stride_out_k,
    SCALE_K: tl.constexpr,
    SCALE_K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m < total_m
    offs_k = tl.arange(0, SCALE_K_PAD).to(tl.int64)
    mask_k = offs_k < SCALE_K
    mask = mask_m[:, None] & mask_k[None, :]

    stride_in_m_i64 = tl.cast(stride_in_m, tl.int64)
    stride_out_m_i64 = tl.cast(stride_out_m, tl.int64)
    stride_out_k_i64 = tl.cast(stride_out_k, tl.int64)

    vals = tl.load(
        gathered_s_ptr + offs_m[:, None] * stride_in_m_i64 + offs_k[None, :],
        mask=mask,
    )
    tl.store(
        out_s_ptr
        + offs_m[:, None] * stride_out_m_i64
        + offs_k[None, :] * stride_out_k_i64,
        vals,
        mask=mask,
    )


@triton.jit(do_not_specialize=["total_m", "stride_so_k"])
def _dp_ep_unpack_coalesced_kernel(
    s_in_ptr,
    p_in_ptr,
    i_in_ptr,
    s_out_ptr,
    p_out_ptr,
    i_out_ptr,
    total_m,
    stride_si_m,
    stride_pi_m,
    stride_ii_m,
    stride_so_m,
    stride_so_k,
    stride_po_m,
    stride_io_m,
    SCALE_K: tl.constexpr,
    SCALE_K_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m < total_m

    stride_si_m_i64 = tl.cast(stride_si_m, tl.int64)
    stride_pi_m_i64 = tl.cast(stride_pi_m, tl.int64)
    stride_ii_m_i64 = tl.cast(stride_ii_m, tl.int64)
    stride_so_m_i64 = tl.cast(stride_so_m, tl.int64)
    stride_so_k_i64 = tl.cast(stride_so_k, tl.int64)
    stride_po_m_i64 = tl.cast(stride_po_m, tl.int64)
    stride_io_m_i64 = tl.cast(stride_io_m, tl.int64)

    offs_sk = tl.arange(0, SCALE_K_PAD).to(tl.int64)
    mask_sk = mask_m[:, None] & (offs_sk[None, :] < SCALE_K)
    sv = tl.load(
        s_in_ptr + offs_m[:, None] * stride_si_m_i64 + offs_sk[None, :],
        mask=mask_sk,
    )
    tl.store(
        s_out_ptr
        + offs_m[:, None] * stride_so_m_i64
        + offs_sk[None, :] * stride_so_k_i64,
        sv,
        mask=mask_sk,
    )

    offs_tk = tl.arange(0, TOPK_PAD).to(tl.int64)
    mask_tk = mask_m[:, None] & (offs_tk[None, :] < TOPK)
    pv = tl.load(
        p_in_ptr + offs_m[:, None] * stride_pi_m_i64 + offs_tk[None, :],
        mask=mask_tk,
    )
    tl.store(
        p_out_ptr + offs_m[:, None] * stride_po_m_i64 + offs_tk[None, :],
        pv,
        mask=mask_tk,
    )
    iv = tl.load(
        i_in_ptr + offs_m[:, None] * stride_ii_m_i64 + offs_tk[None, :],
        mask=mask_tk,
    )
    tl.store(
        i_out_ptr + offs_m[:, None] * stride_io_m_i64 + offs_tk[None, :],
        iv,
        mask=mask_tk,
    )


class ErnieDpEpDispatcher:
    """AllGather + ReduceScatter DP+EP dispatcher preserving TMA MN-major FP8 scales."""

    def __init__(
        self,
        ep_size: int,
        ep_rank: int,
        latent_dim: int,
        topk: int,
        *,
        max_generate_batch_size: int = 64,
        max_q_len: int = 8,
        scale_ue8m0: Optional[bool] = None,
        group: Group = Group.STAGE,
        process_group: Optional[dist.ProcessGroup] = None,
        cpu_process_group: Optional[dist.ProcessGroup] = None,
        comm_override: Optional[Any] = None,
        device: Optional[torch.device] = None,
        enable_symm_mem: bool = False,
    ) -> None:
        if ep_size <= 0:
            raise ValueError(f"ep_size must be positive, got {ep_size}")
        if not (0 <= ep_rank < ep_size):
            raise ValueError(f"ep_rank={ep_rank} out of [0, {ep_size})")
        if latent_dim <= 0 or latent_dim % _GROUP_SIZE != 0:
            raise ValueError(
                f"latent_dim={latent_dim} must be a positive multiple of {_GROUP_SIZE}"
            )
        if topk <= 0:
            raise ValueError(f"topk must be positive, got {topk}")

        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.latent_dim = int(latent_dim)
        self.topk = int(topk)
        self.max_generate_batch_size = int(max_generate_batch_size)
        self.max_q_len = int(max_q_len)
        self.default_fixed_pad_tokens = max(
            _ceil_align(self.max_generate_batch_size * self.max_q_len, 4), 4
        )
        self.scale_ue8m0 = (
            is_deep_gemm_e8m0_used()
            if scale_ue8m0 is None and torch.cuda.is_available()
            else bool(scale_ue8m0)
        )
        num_groups = self.latent_dim // _GROUP_SIZE
        self.scale_cols = _ceil_div(num_groups, 4) if self.scale_ue8m0 else num_groups
        self.scale_dtype = torch.int32 if self.scale_ue8m0 else torch.float32

        # Row-interleaved packed layout for coalesced 1-AllGather dispatch.
        # Offsets are 16-byte aligned; row_stride is 128-byte aligned so
        # zero-copy ``recv_z_fp8`` keeps 128-byte row alignment.
        self._pack_z_bytes = self.latent_dim
        self._pack_s_off = self._pack_z_bytes
        self._pack_s_bytes = self.scale_cols * 4
        self._pack_p_off = self._pack_s_off + _ceil_align(self._pack_s_bytes, 16)
        self._pack_p_bytes = self.topk * 4
        self._pack_i_off = self._pack_p_off + _ceil_align(self._pack_p_bytes, 16)
        self._pack_i_bytes = self.topk * 4
        self._pack_row_stride = _ceil_align(self._pack_i_off + self._pack_i_bytes, 128)

        self.group = group
        resolved_pg = process_group
        # Prefer the shared stage Gloo group when its size matches ``ep_size``:
        # EP then spans exactly the stage ranks, so the stage process group can
        # carry the tensor collectives and the pad sync stays on the CPU group
        # even for ``world_size > ep_size`` layouts.
        stage_gloo = collective_torch._stage_gloo_group
        matched_stage_gloo: Optional[dist.ProcessGroup] = None
        if stage_gloo is not None:
            try:
                if stage_gloo.size() == self.ep_size:
                    matched_stage_gloo = stage_gloo
            except (ValueError, RuntimeError, AttributeError):
                matched_stage_gloo = None
        if (
            resolved_pg is None
            and comm_override is None
            and self.ep_size > 1
            and dist.is_initialized()
            and not torch.version.hip
        ):
            try:
                pg = collective_torch._get_group(self.group)
                if pg is not None and (
                    matched_stage_gloo is not None
                    or dist.get_world_size(pg) == self.ep_size
                ):
                    resolved_pg = pg
            except Exception:
                resolved_pg = None
        self.process_group = resolved_pg
        # Optional symmetric-memory one-shot collectives (strictly opt-in via
        # ``enable_symm_mem=True``; size-gated in the collective wrappers).
        self._symm_ag = None
        self._symm_rs = None
        self._symm_group_name = None
        if (
            enable_symm_mem
            and self.process_group is not None
            and torch.cuda.is_available()
        ):
            try:
                from torch.distributed import _symmetric_memory as _sm

                _sm.enable_symm_mem_for_group(self.process_group.group_name)
                self._symm_ag = torch.ops.symm_mem._low_contention_all_gather
                self._symm_rs = torch.ops.symm_mem._low_contention_reduce_scatter
                self._symm_group_name = self.process_group.group_name
            except Exception:
                self._symm_ag = None
                self._symm_rs = None
                self._symm_group_name = None
        self.comm_override = comm_override
        if cpu_process_group is not None:
            self._cpu_group: Optional[dist.ProcessGroup] = cpu_process_group
        elif self.ep_size > 1 and process_group is None and comm_override is None:
            self._cpu_group = (
                matched_stage_gloo
                if matched_stage_gloo is not None
                else _get_or_create_stage_gloo_group(self.ep_size)
            )
        else:
            self._cpu_group = None
        with torch.inference_mode(False):
            self._cpu_n_buf = torch.zeros(
                (1 + 2 * self.ep_size,), dtype=torch.int64, device="cpu"
            )
        self._device = (
            torch.device(device)
            if device is not None
            else (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        )

        self._fixed_workspaces: dict[Tuple[torch.device, int], _DpEpFixedWorkspace] = {}
        self._dynamic_workspaces: dict[torch.device, _DpEpDynamicWorkspace] = {}
        self._comm_streams: dict[Tuple[torch.device, int], torch.cuda.Stream] = {}
        self._event_pools: dict[Tuple[torch.device, str, int], torch.cuda.Event] = {}
        self._in_step: bool = False
        self._step_is_fixed: bool = False
        self._step_local_tokens: int = 0
        self._step_pad_tokens: int = self.default_fixed_pad_tokens
        self._step_valid_tokens: int = self.ep_size * self.default_fixed_pad_tokens
        self._step_rank_counts: Optional[Tuple[int, ...]] = None

        if self._device.type == "cuda":
            self._get_fixed_workspace(self._device, self.default_fixed_pad_tokens)

    @property
    def in_step(self) -> bool:
        return self._in_step

    def _get_fixed_workspace(
        self, device: torch.device, pad_m: int
    ) -> _DpEpFixedWorkspace:
        aligned_pad_m = max(_ceil_align(int(pad_m), 4), 4)
        key = (device, aligned_pad_m)
        ws = self._fixed_workspaces[key] if key in self._fixed_workspaces else None
        if ws is not None:
            return ws

        total_m = self.ep_size * aligned_pad_m
        alloc_packed = self.ep_size > 1 and self.comm_override is None
        ws = _DpEpFixedWorkspace(
            pad_m=aligned_pad_m,
            send_z_fp8=torch.empty(
                (aligned_pad_m, self.latent_dim), device=device, dtype=_FP8_DTYPE
            ),
            send_z_scale=torch.empty(
                (aligned_pad_m, self.scale_cols), device=device, dtype=self.scale_dtype
            ),
            send_probs=torch.empty(
                (aligned_pad_m, self.topk), device=device, dtype=torch.float32
            ),
            send_indices=torch.empty(
                (aligned_pad_m, self.topk), device=device, dtype=torch.int32
            ),
            recv_z_fp8=torch.empty(
                (total_m, self.latent_dim), device=device, dtype=_FP8_DTYPE
            ),
            gathered_z_scale=torch.empty(
                (total_m, self.scale_cols), device=device, dtype=self.scale_dtype
            ),
            recv_z_scale=allocate_contiguous_fp8_scale(
                total_m,
                self.latent_dim,
                device,
                _GROUP_SIZE,
                scale_ue8m0=self.scale_ue8m0,
            ),
            recv_probs=torch.empty(
                (total_m, self.topk), device=device, dtype=torch.float32
            ),
            recv_indices=torch.empty(
                (total_m, self.topk), device=device, dtype=torch.int32
            ),
            scattered_routed=torch.empty(
                (aligned_pad_m, self.latent_dim), device=device, dtype=torch.float32
            ),
            ar_routed=torch.empty(
                (total_m, self.latent_dim), device=device, dtype=torch.float32
            ),
            send_packed=(
                torch.zeros(
                    (aligned_pad_m, self._pack_row_stride),
                    device=device,
                    dtype=torch.uint8,
                )
                if alloc_packed
                else None
            ),
            recv_packed=(
                torch.zeros(
                    (total_m, self._pack_row_stride),
                    device=device,
                    dtype=torch.uint8,
                )
                if alloc_packed
                else None
            ),
        )
        self._fixed_workspaces[key] = ws
        return ws

    def _get_dynamic_workspace(
        self, device: torch.device, pad_m: int, slot: int = 0
    ) -> _DpEpDynamicWorkspace:
        """Grow-only high-water-mark scratch cache for eager dynamic dispatch."""
        del slot
        req_pad_m = max(_ceil_align(int(pad_m), 4), 4)
        ws = (
            self._dynamic_workspaces[device]
            if device in self._dynamic_workspaces
            else None
        )
        if ws is not None and ws.cap_pad_m >= req_pad_m:
            return ws

        cap_total_m = _ceil_align(self.ep_size * req_pad_m, 4)
        alloc_packed = self.ep_size > 1 and self.comm_override is None
        ws = _DpEpDynamicWorkspace(
            cap_pad_m=req_pad_m,
            send_z_fp8=torch.empty(
                (req_pad_m, self.latent_dim), device=device, dtype=_FP8_DTYPE
            ),
            send_z_scale=torch.empty(
                (req_pad_m, self.scale_cols), device=device, dtype=self.scale_dtype
            ),
            send_probs=torch.empty(
                (req_pad_m, self.topk), device=device, dtype=torch.float32
            ),
            send_indices=torch.empty(
                (req_pad_m, self.topk), device=device, dtype=torch.int32
            ),
            recv_z_scale_buf=torch.empty(
                (self.scale_cols * cap_total_m,), device=device, dtype=self.scale_dtype
            ),
            send_packed=(
                torch.zeros(
                    (req_pad_m, self._pack_row_stride),
                    device=device,
                    dtype=torch.uint8,
                )
                if alloc_packed
                else None
            ),
        )
        self._dynamic_workspaces[device] = ws
        return ws

    def _get_comm_stream(
        self, device: torch.device, priority: int = -1
    ) -> Optional[torch.cuda.Stream]:
        if device.type != "cuda":
            return None
        key = (device, int(priority))
        stream = self._comm_streams[key] if key in self._comm_streams else None
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=int(priority))
            self._comm_streams[key] = stream
        return stream

    def _get_cached_event(
        self, device: torch.device, tag: str, slot: int = 0
    ) -> torch.cuda.Event:
        key = (device, tag, int(slot))
        ev = self._event_pools[key] if key in self._event_pools else None
        if ev is None:
            ev = torch.cuda.Event()
            self._event_pools[key] = ev
        return ev

    _SYMM_MAX_BYTES = 8 << 20

    def _get_nvlink_comm(self, device: torch.device) -> Optional[Any]:
        if self.comm_override is not None or self.ep_size <= 1 or device.type != "cuda":
            return None
        comm = collective_torch.get_nvlink_comm(self.group)
        if comm is None or comm.world_size != self.ep_size:
            return None
        if (
            self.process_group is not None
            and comm.group is not None
            and comm.group is not self.process_group
        ):
            return None
        return comm

    def _can_use_nvlink_ag(self, device: torch.device, pad_m: int) -> Optional[Any]:
        nvlink_comm = self._get_nvlink_comm(device)
        if nvlink_comm is None:
            return None
        row_bytes = (
            pad_m * self.latent_dim,
            pad_m * self.scale_cols * 4,
            pad_m * self.topk * 4,
            pad_m * self.topk * 4,
        )
        total_bytes = sum(
            ((b + 15) // 16) * 16 * nvlink_comm.world_size for b in row_bytes
        )
        if nvlink_comm.can_all_gather(total_bytes):
            return nvlink_comm
        return None

    def _packed_views(
        self, packed_u8: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            packed_u8[:, : self._pack_z_bytes].view(_FP8_DTYPE),
            packed_u8[:, self._pack_s_off : self._pack_s_off + self._pack_s_bytes].view(
                self.scale_dtype
            ),
            packed_u8[:, self._pack_p_off : self._pack_p_off + self._pack_p_bytes].view(
                torch.float32
            ),
            packed_u8[:, self._pack_i_off : self._pack_i_off + self._pack_i_bytes].view(
                torch.int32
            ),
        )

    def _all_gather_4(
        self,
        send_z_u8: torch.Tensor,
        send_z_scale: torch.Tensor,
        send_probs: torch.Tensor,
        send_indices: torch.Tensor,
        *,
        outs: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ep_size == 1:
            return send_z_u8, send_z_scale, send_probs, send_indices
        nvlink_comm = self._get_nvlink_comm(send_z_u8.device)
        if nvlink_comm is not None:
            tensors = [send_z_u8, send_z_scale, send_probs, send_indices]
            total_bytes = sum(
                ((t.numel() * t.element_size() + 15) // 16)
                * 16
                * nvlink_comm.world_size
                for t in tensors
            )
            if nvlink_comm.can_all_gather(total_bytes):
                r0, r1, r2, r3 = nvlink_comm.all_gather_packed(
                    tensors, outs=list(outs) if outs is not None else None
                )
                return r0, r1, r2, r3
        if outs is not None:
            o0, o1, o2, o3 = outs
        else:
            o0 = o1 = o2 = o3 = None
        return (
            self._all_gather(send_z_u8, out=o0),
            self._all_gather(send_z_scale, out=o1),
            self._all_gather(send_probs, out=o2),
            self._all_gather(send_indices, out=o3),
        )

    def _all_gather(
        self, tensor: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.ep_size == 1:
            return tensor
        if self.comm_override is not None:
            return self.comm_override.all_gather(tensor)
        if (
            self._symm_ag is not None
            and tensor.is_cuda
            and tensor.element_size() * tensor.numel() <= self._SYMM_MAX_BYTES
        ):
            # Low-contention symmetric-memory all-gather (multimem pull when
            # the input is symm-mem; staged copy otherwise).  Returns a fresh
            # tensor (graph-pool stable under capture); ``out`` is unused on
            # this path — callers consume the return value.
            return self._symm_ag(tensor, self._symm_group_name)
        if self.process_group is not None:
            if out is None:
                out = torch.empty(
                    [self.ep_size * tensor.shape[0], *tensor.shape[1:]],
                    device=tensor.device,
                    dtype=tensor.dtype,
                )
            dist.all_gather_into_tensor(out, tensor, group=self.process_group)
            return out
        return all_gather(tensor, group=self.group)

    _NVLINK_RS_VIA_AR_MAX_BYTES = 4 << 20

    def _reduce_scatter(
        self,
        tensor: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        ar_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ep_size == 1:
            return tensor
        if self.comm_override is not None:
            return self.comm_override.reduce_scatter(tensor)
        nvlink_comm = self._get_nvlink_comm(tensor.device)
        if (
            nvlink_comm is not None
            and tensor.nbytes <= self._NVLINK_RS_VIA_AR_MAX_BYTES
            and nvlink_comm.can_all_reduce(tensor)
        ):
            chunk = tensor.shape[0] // self.ep_size
            dst = (
                ar_out
                if (
                    ar_out is not None
                    and ar_out.shape == tensor.shape
                    and ar_out.dtype == tensor.dtype
                    and ar_out.device == tensor.device
                )
                else None
            )
            reduced = nvlink_comm.all_reduce(tensor, out=dst)
            start = self.ep_rank * chunk
            return reduced[start : start + chunk]
        if (
            self._symm_rs is not None
            and tensor.is_cuda
            and tensor.element_size() * tensor.numel() <= self._SYMM_MAX_BYTES
        ):
            # P2P all-to-all + reduction via symmetric memory (see the AG
            # wrapper note).  ReduceOp.SUM is the only op this dispatcher
            # uses.
            return self._symm_rs(tensor, "sum", self._symm_group_name)
        if self.process_group is not None:
            chunk = tensor.shape[0] // self.ep_size
            if out is None:
                out = torch.empty(
                    [chunk, *tensor.shape[1:]],
                    device=tensor.device,
                    dtype=tensor.dtype,
                )
            dist.reduce_scatter_tensor(
                out, tensor, op=dist.ReduceOp.SUM, group=self.process_group
            )
            return out
        return reduce_scatter(tensor, group=self.group)

    def _sync_dynamic_pad_tokens(
        self, local_n: int, device: torch.device
    ) -> Tuple[int, int]:
        if (
            self._cpu_group is not None
            and self._cpu_group is collective_torch._stage_gloo_group
        ):
            planned = planned_moe_rank_counts()
            if (
                planned is not None
                and len(planned) == self.ep_size
                and int(planned[self.ep_rank]) == local_n
            ):
                rank_counts = tuple(int(v) for v in planned)
                self._step_rank_counts = rank_counts
                step_max = max(max(rank_counts), 1)
                total_valid = max(sum(rank_counts), 0)
                return step_max, total_valid
        if self._cpu_group is not None:
            self._cpu_n_buf.zero_()
            self._cpu_n_buf[0] = local_n
            self._cpu_n_buf[1 + self.ep_rank] = local_n
            self._cpu_n_buf[1 + self.ep_size + self.ep_rank] = 1
            dist.all_reduce(
                self._cpu_n_buf, op=dist.ReduceOp.MAX, group=self._cpu_group
            )
            step_max = max(int(self._cpu_n_buf[0].item()), 1)
            ranks_seen = int(self._cpu_n_buf[1 + self.ep_size :].sum().item())
            if ranks_seen == self.ep_size:
                rank_counts = tuple(
                    int(v) for v in self._cpu_n_buf[1 : 1 + self.ep_size].tolist()
                )
                self._step_rank_counts = rank_counts
                total_valid = sum(rank_counts)
            else:
                self._step_rank_counts = None
                total_valid = self.ep_size * step_max
            return step_max, max(total_valid, 0)
        if self.ep_size == 1:
            self._step_rank_counts = (local_n,)
            return max(local_n, 1), max(local_n, 0)
        n_tensor = torch.full((1,), int(local_n), dtype=torch.int64, device=device)
        all_n = self._all_gather(n_tensor)
        all_n_cpu = all_n.to("cpu")
        rank_counts = tuple(int(v) for v in all_n_cpu.tolist())
        self._step_rank_counts = rank_counts
        step_max = max(int(all_n_cpu.max().item()), 1)
        total_valid = max(int(all_n_cpu.sum().item()), 0)
        return step_max, total_valid

    def begin_step(
        self,
        local_tokens: int,
        *,
        is_cuda_graph: bool = False,
        fixed_pad_tokens: Optional[int] = None,
    ) -> None:
        """Configure DP+EP padding once per forward step (never per MoE layer)."""
        local_n = int(local_tokens)
        if local_n < 0:
            raise ValueError(f"local_tokens must be >= 0, got {local_n}")

        use_fixed = bool(is_cuda_graph or fixed_pad_tokens is not None)
        if use_fixed:
            raw_pad = (
                self.default_fixed_pad_tokens
                if fixed_pad_tokens is None
                else int(fixed_pad_tokens)
            )
            pad_m = max(_ceil_align(raw_pad, 4), 4)
            if local_n > pad_m:
                raise ValueError(
                    f"local_tokens={local_n} exceeds fixed_pad_tokens={pad_m}"
                )
            if (
                self._device.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
            ):
                self._get_fixed_workspace(self._device, pad_m)
            self._step_is_fixed = True
            self._step_local_tokens = local_n
            self._step_pad_tokens = pad_m
            self._step_valid_tokens = self.ep_size * pad_m
            self._step_rank_counts = None
            self._in_step = True
            return

        # Eager dynamic mode: 1-call host CPU int64 MAX reduction ONCE per forward step.
        step_max, total_valid = self._sync_dynamic_pad_tokens(local_n, self._device)

        self._step_is_fixed = False
        self._step_local_tokens = local_n
        self._step_pad_tokens = step_max
        self._step_valid_tokens = total_valid
        self._in_step = True

    def end_step(self) -> None:
        """Reset step-scoped DP+EP state."""
        self._in_step = False
        self._step_rank_counts = None

    def _pack_send_buffers(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        send_z_fp8: torch.Tensor,
        send_z_scale: torch.Tensor,
        send_probs: torch.Tensor,
        send_indices: torch.Tensor,
        local_tokens: int,
        pad_m: int,
    ) -> None:
        block_k = min(512, triton.next_power_of_2(max(self.latent_dim, 16)))
        scale_k_pad = triton.next_power_of_2(max(self.scale_cols, 4))
        topk_pad = triton.next_power_of_2(max(self.topk, 4))

        # Avoid passing 0-row null data_ptr or specialized 0-row strides when local_tokens == 0.
        has_local = local_tokens > 0
        z_in = z_fp8 if has_local else send_z_fp8
        s_in = z_scale if has_local else send_z_scale
        p_in = probs if has_local else send_probs
        i_in = top_indices if has_local else send_indices
        stride_zi_m = z_fp8.stride(0) if has_local else self.latent_dim
        stride_si_m = z_scale.stride(0) if has_local else 1
        stride_si_k = z_scale.stride(1) if has_local else max(_ceil_align(pad_m, 4), 4)
        stride_pi_m = probs.stride(0) if has_local else self.topk
        stride_ii_m = top_indices.stride(0) if has_local else self.topk

        _dp_ep_pack_dispatch_kernel[(pad_m,)](
            z_in,
            s_in,
            p_in,
            i_in,
            send_z_fp8,
            send_z_scale,
            send_probs,
            send_indices,
            local_tokens,
            stride_zi_m,
            stride_si_m,
            stride_si_k,
            stride_pi_m,
            stride_ii_m,
            send_z_fp8.stride(0),
            send_z_scale.stride(0),
            send_probs.stride(0),
            send_indices.stride(0),
            HIDDEN_K=self.latent_dim,
            BLOCK_K=block_k,
            SCALE_K=self.scale_cols,
            SCALE_K_PAD=scale_k_pad,
            TOPK=self.topk,
            TOPK_PAD=topk_pad,
            SCALE_UE8M0=self.scale_ue8m0,
            num_warps=4,
        )

    def _unpack_gathered_scale(
        self, gathered_z_scale: torch.Tensor, recv_z_scale: torch.Tensor
    ) -> None:
        total_m = gathered_z_scale.shape[0]
        if total_m == 0:
            return
        scale_k_pad = triton.next_power_of_2(max(self.scale_cols, 4))
        block_m = 128
        grid = (triton.cdiv(total_m, block_m),)
        _dp_ep_unpack_scale_kernel[grid](
            gathered_z_scale,
            recv_z_scale,
            total_m,
            gathered_z_scale.stride(0),
            recv_z_scale.stride(0),
            recv_z_scale.stride(1),
            SCALE_K=self.scale_cols,
            SCALE_K_PAD=scale_k_pad,
            BLOCK_M=block_m,
            num_warps=4,
        )

    def _unpack_coalesced(
        self,
        gathered_s: torch.Tensor,
        gathered_p: torch.Tensor,
        gathered_i: torch.Tensor,
        recv_z_scale: torch.Tensor,
        recv_probs: torch.Tensor,
        recv_indices: torch.Tensor,
    ) -> None:
        total_m = gathered_s.shape[0]
        if total_m == 0:
            return
        scale_k_pad = triton.next_power_of_2(max(self.scale_cols, 4))
        topk_pad = triton.next_power_of_2(max(self.topk, 4))
        block_m = 128
        grid = (triton.cdiv(total_m, block_m),)
        _dp_ep_unpack_coalesced_kernel[grid](
            gathered_s,
            gathered_p,
            gathered_i,
            recv_z_scale,
            recv_probs,
            recv_indices,
            total_m,
            gathered_s.stride(0),
            gathered_p.stride(0),
            gathered_i.stride(0),
            recv_z_scale.stride(0),
            recv_z_scale.stride(1),
            recv_probs.stride(0),
            recv_indices.stride(0),
            SCALE_K=self.scale_cols,
            SCALE_K_PAD=scale_k_pad,
            TOPK=self.topk,
            TOPK_PAD=topk_pad,
            BLOCK_M=block_m,
            num_warps=4,
        )

    def dispatch(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        DpEpDispatchHandle,
    ]:
        """Pack + pad local tokens, AllGather across EP, and unpack TMA MN-major ``z_scale``."""
        device = z_fp8.device
        local_tokens = int(z_fp8.shape[0])

        if self._in_step:
            if local_tokens != self._step_local_tokens:
                raise ValueError(
                    f"dispatch got local_tokens={local_tokens} != begin_step({self._step_local_tokens})"
                )
            is_fixed = self._step_is_fixed
            pad_m = self._step_pad_tokens
            valid_tokens = self._step_valid_tokens
        elif torch.cuda.is_current_stream_capturing():
            is_fixed = True
            pad_m = self.default_fixed_pad_tokens
            valid_tokens = self.ep_size * pad_m
        else:
            is_fixed = False
            pad_m, valid_tokens = self._sync_dynamic_pad_tokens(local_tokens, device)

        if local_tokens > pad_m:
            raise ValueError(f"local_tokens={local_tokens} > pad_m={pad_m}")

        if is_fixed:
            ws = self._get_fixed_workspace(device, pad_m)
            pad_m = ws.pad_m
            use_coalesced = (
                self.ep_size > 1
                and self.comm_override is None
                and self._can_use_nvlink_ag(device, pad_m) is None
            )
            if use_coalesced:
                assert ws.send_packed is not None
                sz, ss, sp, si = self._packed_views(ws.send_packed)
                self._pack_send_buffers(
                    z_fp8,
                    z_scale,
                    probs,
                    top_indices,
                    sz,
                    ss,
                    sp,
                    si,
                    local_tokens,
                    pad_m,
                )
                recv_packed_out = (
                    ws.recv_packed if self.process_group is not None else None
                )
                recv_packed = self._all_gather(ws.send_packed, out=recv_packed_out)
                recv_z_fp8, rs, rp, ri = self._packed_views(recv_packed)
                self._unpack_coalesced(
                    rs,
                    rp,
                    ri,
                    ws.recv_z_scale,
                    ws.recv_probs,
                    ws.recv_indices,
                )
                return (
                    recv_z_fp8,
                    ws.recv_z_scale,
                    ws.recv_probs,
                    ws.recv_indices,
                    DpEpDispatchHandle(
                        local_tokens=local_tokens,
                        pad_tokens=pad_m,
                        valid_tokens=self.ep_size * pad_m,
                    ),
                )
            self._pack_send_buffers(
                z_fp8,
                z_scale,
                probs,
                top_indices,
                ws.send_z_fp8,
                ws.send_z_scale,
                ws.send_probs,
                ws.send_indices,
                local_tokens,
                pad_m,
            )
            use_fixed_outs = (
                self.process_group is not None
                or self._get_nvlink_comm(device) is not None
            )
            fixed_outs = (
                (
                    ws.recv_z_fp8.view(torch.uint8),
                    ws.gathered_z_scale,
                    ws.recv_probs,
                    ws.recv_indices,
                )
                if use_fixed_outs
                else None
            )
            recv_z_u8, gathered_z_scale, recv_probs, recv_indices = self._all_gather_4(
                ws.send_z_fp8.view(torch.uint8),
                ws.send_z_scale,
                ws.send_probs,
                ws.send_indices,
                outs=fixed_outs,
            )
            recv_z_fp8 = recv_z_u8.view(_FP8_DTYPE)
            self._unpack_gathered_scale(gathered_z_scale, ws.recv_z_scale)
            return (
                recv_z_fp8,
                ws.recv_z_scale,
                recv_probs,
                recv_indices,
                DpEpDispatchHandle(
                    local_tokens=local_tokens,
                    pad_tokens=pad_m,
                    valid_tokens=self.ep_size * pad_m,
                ),
            )

        return self._dispatch_dynamic(
            z_fp8,
            z_scale,
            probs,
            top_indices,
            pad_m=pad_m,
            valid_tokens=valid_tokens,
            slot=0,
        )

    def _dispatch_dynamic(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        *,
        pad_m: int,
        valid_tokens: int,
        slot: int = 0,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        DpEpDispatchHandle,
    ]:
        device = z_fp8.device
        local_tokens = int(z_fp8.shape[0])
        if local_tokens > pad_m:
            raise ValueError(f"local_tokens={local_tokens} > pad_m={pad_m}")

        dyn = self._get_dynamic_workspace(device, pad_m, slot=slot)
        use_coalesced = (
            self.ep_size > 1
            and self.comm_override is None
            and self._can_use_nvlink_ag(device, pad_m) is None
        )
        if use_coalesced:
            assert dyn.send_packed is not None
            send_packed = dyn.send_packed[:pad_m]
            sz, ss, sp, si = self._packed_views(send_packed)
            self._pack_send_buffers(
                z_fp8,
                z_scale,
                probs,
                top_indices,
                sz,
                ss,
                sp,
                si,
                local_tokens,
                pad_m,
            )
            recv_packed = self._all_gather(send_packed)
            recv_z_fp8, rs, rp, ri = self._packed_views(recv_packed)
            total_m = self.ep_size * pad_m
            aligned_total_m = _ceil_align(total_m, 4)
            recv_z_scale = (
                dyn.recv_z_scale_buf[: self.scale_cols * aligned_total_m]
                .view(self.scale_cols, aligned_total_m)
                .transpose(0, 1)[:total_m, :]
            )
            recv_probs = torch.empty(
                (total_m, self.topk), device=device, dtype=torch.float32
            )
            recv_indices = torch.empty(
                (total_m, self.topk), device=device, dtype=torch.int32
            )
            self._unpack_coalesced(rs, rp, ri, recv_z_scale, recv_probs, recv_indices)
            return (
                recv_z_fp8,
                recv_z_scale,
                recv_probs,
                recv_indices,
                DpEpDispatchHandle(
                    local_tokens=local_tokens,
                    pad_tokens=pad_m,
                    valid_tokens=valid_tokens,
                ),
            )

        send_z_fp8 = dyn.send_z_fp8[:pad_m]
        send_z_scale = dyn.send_z_scale[:pad_m]
        send_probs = dyn.send_probs[:pad_m]
        send_indices = dyn.send_indices[:pad_m]
        self._pack_send_buffers(
            z_fp8,
            z_scale,
            probs,
            top_indices,
            send_z_fp8,
            send_z_scale,
            send_probs,
            send_indices,
            local_tokens,
            pad_m,
        )

        recv_z_u8, gathered_z_scale, recv_probs, recv_indices = self._all_gather_4(
            send_z_fp8.view(torch.uint8),
            send_z_scale,
            send_probs,
            send_indices,
        )
        recv_z_fp8 = recv_z_u8.view(_FP8_DTYPE)

        total_m = self.ep_size * pad_m
        aligned_total_m = _ceil_align(total_m, 4)
        recv_z_scale = (
            dyn.recv_z_scale_buf[: self.scale_cols * aligned_total_m]
            .view(self.scale_cols, aligned_total_m)
            .transpose(0, 1)[:total_m, :]
        )
        self._unpack_gathered_scale(gathered_z_scale, recv_z_scale)
        return (
            recv_z_fp8,
            recv_z_scale,
            recv_probs,
            recv_indices,
            DpEpDispatchHandle(
                local_tokens=local_tokens,
                pad_tokens=pad_m,
                valid_tokens=valid_tokens,
            ),
        )

    def dispatch_async(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        *,
        pad_m: int,
        valid_tokens: int,
        slot: int = 0,
        comm_stream: Optional[torch.cuda.Stream] = None,
        consumer_stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        DpEpDispatchHandle,
        Optional[torch.cuda.Event],
    ]:
        """Run dynamic dispatch on ``comm_stream`` and return a completion event."""
        device = z_fp8.device
        if comm_stream is None or device.type != "cuda":
            res = self._dispatch_dynamic(
                z_fp8,
                z_scale,
                probs,
                top_indices,
                pad_m=pad_m,
                valid_tokens=valid_tokens,
                slot=slot,
            )
            return (*res, None)
        with torch.cuda.stream(comm_stream):
            recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle = (
                self._dispatch_dynamic(
                    z_fp8,
                    z_scale,
                    probs,
                    top_indices,
                    pad_m=pad_m,
                    valid_tokens=valid_tokens,
                    slot=slot,
                )
            )
            if consumer_stream is not None:
                recv_z_fp8.record_stream(consumer_stream)
                recv_z_scale.record_stream(consumer_stream)
                recv_probs.record_stream(consumer_stream)
                recv_indices.record_stream(consumer_stream)
            done_event = self._get_cached_event(device, "ag_done", slot)
            done_event.record(comm_stream)
        return recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle, done_event

    def combine(
        self, routed_recv: torch.Tensor, handle: DpEpDispatchHandle
    ) -> torch.Tensor:
        """ReduceScatter partial routed latents across EP BEFORE ``latent_norm``."""
        out_buf: Optional[torch.Tensor] = None
        ar_buf: Optional[torch.Tensor] = None
        if self._in_step and self._step_is_fixed:
            if (
                self.process_group is not None
                or self._get_nvlink_comm(routed_recv.device) is not None
            ):
                ws = self._get_fixed_workspace(routed_recv.device, handle.pad_tokens)
                out_buf = ws.scattered_routed
                ar_buf = ws.ar_routed
        scattered = self._reduce_scatter(routed_recv, out=out_buf, ar_out=ar_buf)
        return scattered[: handle.local_tokens]

    def forward_moe(
        self,
        moe: Any,
        x_bf16: torch.Tensor,
        *,
        is_decode: Optional[bool] = None,
        routing_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Execute ``ErnieFusedLatentMoe`` safely even when ``x_bf16`` has 0 local tokens."""
        orig_shape = x_bf16.shape
        x_2d = x_bf16.reshape(-1, moe.hidden_size)
        if x_2d.shape[0] > 0:
            return moe(
                x_bf16,
                is_decode=is_decode,
                routing_override=routing_override,
                x_prequant=x_prequant,
            )

        device = x_bf16.device
        empty_z_fp8 = torch.empty((0, self.latent_dim), device=device, dtype=_FP8_DTYPE)
        empty_z_scale = allocate_contiguous_fp8_scale(
            0, self.latent_dim, device, _GROUP_SIZE, scale_ue8m0=self.scale_ue8m0
        )
        empty_probs = torch.empty((0, self.topk), device=device, dtype=torch.float32)
        empty_indices = torch.empty((0, self.topk), device=device, dtype=torch.int32)

        recv_z_fp8, recv_z_scale, recv_probs, recv_indices, handle = self.dispatch(
            empty_z_fp8, empty_z_scale, empty_probs, empty_indices
        )
        use_decode = moe._should_use_decode(recv_z_fp8.shape[0], is_decode)
        routed_recv = moe.forward_routed_experts(
            recv_z_fp8,
            recv_z_scale,
            recv_probs,
            recv_indices,
            is_decode=use_decode,
            active_tokens=handle.valid_tokens,
        )
        _ = self.combine(routed_recv, handle)
        return torch.empty(orig_shape, device=device, dtype=torch.bfloat16)
