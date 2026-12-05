"""Minimal static EPLB runtime mapping for CUDA-graph-safe expert routing.

Adapted from DeepInfer 9bd9cf243fc53ef9afbf8f04d391d989117d6ab9
(Apache-2.0), deepinfer/model_executor/eplb/__init__.py.
"""

from collections.abc import Sequence

import torch

_MAP_IDS_BLOCK_SIZE = 256

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None
    tl = None


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "numel",
            "num_logical",
            "token_stride",
            "replica_offset",
            "stride_log2phy_e",
            "stride_log2phy_r",
            "stride_cnt",
        ],
        do_not_specialize_on_alignment=[
            "ids_ptr",
            "log2phy_ptr",
            "cnt_ptr",
            "out_ptr",
        ],
    )
    def _eplb_map_ids_kernel(
        ids_ptr,
        log2phy_ptr,
        cnt_ptr,
        out_ptr,
        numel,
        num_logical,
        token_stride,
        replica_offset,
        stride_log2phy_e,
        stride_log2phy_r,
        stride_cnt,
        BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < numel
        lid = tl.load(ids_ptr + offs, mask=in_bounds, other=-1)
        valid = in_bounds & (lid >= 0) & (lid < num_logical)
        safe_lid = tl.where(valid, lid, 0).to(tl.int64)

        cnt = tl.load(cnt_ptr + safe_lid * stride_cnt, mask=valid, other=1)
        cnt_u32 = tl.maximum(cnt.to(tl.int32), 1).to(tl.uint32)

        # DeepGEMM's gate uses uint32(input_rank + token_index * 23333).
        # The top-k column does not participate in replica selection.
        pos = (offs // token_stride).to(tl.int64)
        rot_u32 = ((pos * 23333 + replica_offset) & 0xFFFFFFFF).to(tl.uint32)
        replica = (rot_u32 % cnt_u32).to(tl.int64)

        pid = tl.load(
            log2phy_ptr + safe_lid * stride_log2phy_e + replica * stride_log2phy_r,
            mask=valid,
            other=-1,
        )
        out_val = tl.where(valid, pid, -1).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out_val, mask=in_bounds)

else:  # pragma: no cover
    _eplb_map_ids_kernel = None


class EplbLayer:
    """Borrow fixed routing tensors and actual executor weights.

    Every weight/scale has local physical experts on dimension zero. Other
    dimensions may be non-contiguous. Neither storage nor tensor addresses are
    replaced after CUDA graph capture. Gate IDs are logical IDs or -1.
    """

    def __init__(
        self,
        layer_id: int,
        logical_to_physical: torch.Tensor,
        logical_count: torch.Tensor,
        weights: Sequence[torch.Tensor],
        ep_rank: int = 0,
        replica_offset: int = 0,
    ) -> None:
        self.layer_id = layer_id
        self.logical_to_physical = logical_to_physical
        self.logical_count = logical_count
        self.weights = tuple(weights)
        self.ep_rank = ep_rank
        # PureTP peers reduce partial outputs and must select the same copy.
        # Independent dispatch streams may rotate by their own rank.
        self.replica_offset = replica_offset
        if (
            layer_id < 0
            or logical_count.ndim != 1
            or logical_count.numel() == 0
            or logical_to_physical.ndim != 2
            or logical_to_physical.size(0) != logical_count.numel()
            or logical_to_physical.dtype not in (torch.int32, torch.int64)
            or logical_count.dtype not in (torch.int32, torch.int64)
            or logical_count.device != logical_to_physical.device
        ):
            raise ValueError(
                "EPLB requires a nonnegative layer ID and integer routing maps"
            )
        counts = logical_count.cpu().long()
        mapping = logical_to_physical.cpu().long()
        if bool(((counts <= 0) | (counts > mapping.size(1))).any()):
            raise ValueError("Every logical expert must have valid physical replicas")
        valid = torch.arange(mapping.size(1), device="cpu").unsqueeze(
            0
        ) < counts.unsqueeze(1)
        physical_slots = mapping[valid]
        self.num_logical_experts = counts.numel()
        self.num_physical_experts = physical_slots.numel()
        if (
            mapping.size(1) != self.num_physical_experts - self.num_logical_experts + 1
            or not torch.equal(
                physical_slots.sort().values,
                torch.arange(self.num_physical_experts, device="cpu"),
            )
            or bool((mapping[~valid] != -1).any())
        ):
            raise ValueError("EPLB maps must cover every physical slot exactly once")
        if not self.weights or self.weights[0].ndim == 0:
            raise ValueError(
                "EPLB requires actual executor weights with an expert dimension"
            )
        self.num_local_experts = self.weights[0].size(0)
        if (
            self.num_local_experts <= 0
            or self.num_physical_experts % self.num_local_experts != 0
            or not 0 <= ep_rank < self.num_physical_experts // self.num_local_experts
            or any(
                w.ndim == 0
                or w.size(0) != self.num_local_experts
                or w.device != logical_to_physical.device
                for w in self.weights
            )
        ):
            raise ValueError(
                "EPLB weights must have matching local experts and routing device"
            )
        self.physical_to_logical = torch.empty(
            self.num_physical_experts, dtype=torch.int64, device="cpu"
        )
        logical_ids = (
            torch.arange(self.num_logical_experts, device="cpu")
            .unsqueeze(1)
            .expand_as(mapping)
        )
        self.physical_to_logical[physical_slots] = logical_ids[valid]
        self.physical_to_logical = self.physical_to_logical.to(
            device=logical_count.device, dtype=torch.int32
        )

    def _map_ids_torch(self, ids: torch.Tensor) -> torch.Tensor:
        valid = (ids >= 0) & (ids < self.num_logical_experts)
        logical = torch.where(valid, ids, 0).long()
        position = torch.arange(ids.numel(), device=ids.device).reshape(ids.shape)
        if ids.ndim > 1:
            position = position // ids.size(-1)
        # DeepGEMM's gate uses uint32(input_rank + token_index * 23333).
        # The top-k column does not participate in replica selection.
        rotation = (self.replica_offset + position * 23333) & 0xFFFFFFFF
        replica = rotation % self.logical_count[logical]
        physical = self.logical_to_physical[logical, replica]
        return torch.where(valid, physical, -1).to(ids.dtype)

    def _map_ids_triton(self, ids: torch.Tensor) -> torch.Tensor:
        numel = ids.numel()
        if numel == 0:
            return torch.empty_like(ids)
        ids_in = ids if ids.is_contiguous() else ids.contiguous()
        out = torch.empty_like(ids_in)
        token_stride = ids_in.size(-1) if ids_in.ndim > 1 else 1
        replica_offset_i32 = (
            ((self.replica_offset + 0x80000000) & 0xFFFFFFFF) - 0x80000000
        )
        grid = ((numel + _MAP_IDS_BLOCK_SIZE - 1) // _MAP_IDS_BLOCK_SIZE,)
        _eplb_map_ids_kernel[grid](
            ids_in,
            self.logical_to_physical,
            self.logical_count,
            out,
            numel,
            self.num_logical_experts,
            token_stride,
            replica_offset_i32,
            self.logical_to_physical.stride(0),
            self.logical_to_physical.stride(1),
            self.logical_count.stride(0),
            BLOCK_SIZE=_MAP_IDS_BLOCK_SIZE,
            num_warps=4,
        )
        return out

    def map_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Map [..., top_k] IDs without host synchronization; preserve -1."""
        if ids.numel() == 0:
            return torch.empty_like(ids)
        if (
            ids.is_cuda
            and self.logical_to_physical.is_cuda
            and self.logical_count.is_cuda
            and ids.dtype in (torch.int32, torch.int64)
            and _eplb_map_ids_kernel is not None
        ):
            return self._map_ids_triton(ids)
        return self._map_ids_torch(ids)
