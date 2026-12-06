"""Wire layout and fixed workspace arena for FP8/FP4 decode."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import cache
from math import prod
from typing import Optional

import torch

from rtp_llm.config.moe_strategy_constants import SUPPORTED_PEER_SUM_WORLDS
from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import DecodeMoePlan
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
)
from rtp_llm.models_py.utils.cuda_graph_warmup import stream_is_capturing
from rtp_llm.models_py.utils.math import align

_ALIGNMENT = 128
_TENSOR_ALIGN_BYTES = 256
_MAX_KERNEL_INDEX = (1 << 31) - 1
LOCAL_FI_CHUNK_TOKENS = 512


def decode_payload_offsets(hidden: int, topk: int) -> tuple[int, int, int]:
    """Return byte end offsets ``(scale_end, weight_end, payload_cols)``."""
    # E4M3 values, one UE8M0 byte per 32 values, FP32 weights, int32 global IDs.
    scale_end = hidden + hidden // 32
    weight_end = scale_end + topk * 4
    return scale_end, weight_end, weight_end + topk * 4


def fixed_payload_views(
    payload: torch.Tensor, hidden: int, topk: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return row-strided field views into packed ``[rows, payload_cols]`` uint8 bytes."""
    scale_end, weight_end, _ = decode_payload_offsets(hidden, topk)
    return (
        payload[:, :hidden].view(torch.float8_e4m3fn),
        payload[:, hidden:scale_end],
        payload[:, scale_end:weight_end].view(torch.float32),
        payload[:, weight_end:].view(torch.int32),
    )


def pack_fixed_payload(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    valid_rows: torch.Tensor,
    payload: torch.Tensor,
    total_experts: int,
) -> None:
    """Quantize and pack masked rank-local activations and valid routes."""
    from flashinfer import mxfp8_quantize

    valid = valid_rows[:, None]
    x_q, scale = mxfp8_quantize(
        torch.where(valid, x, 0.0).contiguous(), is_sf_swizzled_layout=False
    )
    valid_route = (
        valid
        & (ids >= 0)
        & (ids < total_experts)
        & torch.isfinite(weights)
        & (weights != 0)
    )
    masked_weights = torch.where(valid_route, weights.float(), 0.0)
    masked_ids = torch.where(valid_route, ids, -1).to(torch.int32)
    activations, scales, routes, experts = fixed_payload_views(
        payload, x.size(1), masked_weights.size(1)
    )
    activations.view(torch.uint8).copy_(torch.where(valid, x_q.view(torch.uint8), 0))
    # Neutral UE8M0 scale (2^0 = 127) avoids uninitialized/NaN scale bytes on padded lanes.
    scales.copy_(torch.where(valid, scale.view(torch.uint8).reshape_as(scales), 127))
    routes.copy_(masked_weights)
    experts.copy_(masked_ids)


@dataclass(frozen=True)
class DecodeMoeGeometry:
    """Geometry for a fixed-shape DP/EP decode MoE invocation."""

    rows_per_rank: int
    world: int
    hidden: int
    inter: int
    total_experts: int
    topk: int

    def __post_init__(self) -> None:
        if (
            self.rows_per_rank <= 0
            or self.world not in (4, 8)
            or self.hidden <= 0
            or self.hidden % _ALIGNMENT != 0
            or self.inter <= 0
            or self.inter % _ALIGNMENT != 0
            or self.total_experts <= 0
            or self.total_experts % self.world != 0
            or not 0 < self.topk <= min(self.total_experts, 32)
        ):
            raise ValueError(f"Unsupported decode graph MoE geometry: {self}")
        if (
            max(
                self.rows * self.payload_cols,
                self.rows * self.hidden,
                self.rows * self.topk,
            )
            > _MAX_KERNEL_INDEX
        ):
            raise ValueError(f"Decode graph MoE exceeds int32 kernel extents: {self}")

    @property
    def rows(self) -> int:
        return self.rows_per_rank * self.world

    @property
    def local_experts(self) -> int:
        return self.total_experts // self.world

    @property
    def payload_cols(self) -> int:
        return decode_payload_offsets(self.hidden, self.topk)[2]

    @property
    def signature(self) -> tuple[int, int, int, int, int]:
        return (self.world, self.hidden, self.inter, self.total_experts, self.topk)

    def fixed_buffer_specs(
        self, fi_workspace_bytes: int
    ) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
        """Return contiguous buffer specs for fixed-shape EP graph/fixed execution."""
        rows, hidden, topk = self.rows, self.hidden, self.topk
        return (
            ("payload", (self.rows_per_rank, self.payload_cols), torch.uint8),
            ("gathered", (rows, self.payload_cols), torch.uint8),
            ("unpacked_x", (rows, hidden), torch.float8_e4m3fn),
            ("unpacked_sf", (rows, hidden // 32), torch.uint8),
            ("unpacked_weights", (rows, topk), torch.float32),
            ("unpacked_ids", (rows, topk), torch.int32),
            ("partial", (rows, hidden), torch.bfloat16),
            ("returned", (rows, hidden), torch.bfloat16),
            ("output", (self.rows_per_rank, hidden), torch.float32),
            ("fi_workspace", (fi_workspace_bytes,), torch.uint8),
        )


@dataclass(frozen=True)
class DecodeGraphBuffers:
    """Contiguous scratch views inside a reserved/cached decode arena."""

    payload: torch.Tensor
    gathered: torch.Tensor
    unpacked_x: torch.Tensor
    unpacked_sf: torch.Tensor
    unpacked_weights: torch.Tensor
    unpacked_ids: torch.Tensor
    partial: torch.Tensor
    returned: torch.Tensor
    output: torch.Tensor
    fi_workspace: torch.Tensor


def unpack_gathered_payload(ws: DecodeGraphBuffers, hidden: int, topk: int) -> None:
    """Copy pitch-``payload_cols`` gathered columns into compact contiguous tensors."""
    g_x, g_sf, g_w, g_ids = fixed_payload_views(ws.gathered, hidden, topk)
    ws.unpacked_x.view(torch.uint8).copy_(g_x.view(torch.uint8))
    ws.unpacked_sf.copy_(g_sf)
    ws.unpacked_weights.copy_(g_w)
    ws.unpacked_ids.copy_(g_ids)


def local_decode_geometry(config, rows: int) -> DecodeMoeGeometry:
    """Build decode geometry for ``rows`` local tokens on this rank."""
    return DecodeMoeGeometry(
        rows,
        config.ep_size,
        config.dim,
        config.moe_inter_dim,
        config.n_routed_experts,
        config.moe_k,
    )


def decode_workspace_geometry(
    buckets, token_widths, world, hidden, inter, total_experts, topk
) -> DecodeMoeGeometry:
    """Size one model's scratch for its largest sequential graph invocation."""
    return DecodeMoeGeometry(
        max(buckets) * max(token_widths), world, hidden, inter, total_experts, topk
    )


@cache
def _query_flashinfer_decode_workspace_bytes_cached(
    ops,
    rows: int,
    hidden: int,
    inter: int,
    total_experts: int,
    topk: int,
    world: int,
    ep_rank: int,
    device_type: str,
    device_index: Optional[int],
) -> int:
    from flashinfer.tllm_enums import ActivationType

    device = (
        torch.device(device_type, device_index)
        if device_index is not None
        else torch.device(device_type)
    )
    return int(
        ops.workspace_size(
            rows,
            hidden,
            inter,
            total_experts,
            topk,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch.long,
            output_dtype=torch.bfloat16,
            ep_size=world,
            ep_rank=ep_rank,
            activation_type=ActivationType.Swiglu,
            use_mxfp8_act_scaling=True,
            use_fused_finalize=False,
            device=device,
        )
    )


def query_flashinfer_decode_workspace_bytes(
    rows: int,
    hidden: int,
    inter: int,
    total_experts: int,
    topk: int,
    *,
    world: int,
    ep_rank: int,
    device: torch.device,
) -> int:
    """Query FlashInfer CUTLASS MoE workspace bytes for MXFP8 x MXFP4 decode."""
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode import (
        bind_graph_moe,
    )

    ops = bind_graph_moe(device)
    dev_idx = Fp8Fp4DecodeGraphWorkspace._device_index(device)
    return _query_flashinfer_decode_workspace_bytes_cached(
        ops,
        rows,
        hidden,
        inter,
        total_experts,
        topk,
        world,
        ep_rank,
        device.type,
        dev_idx,
    )


def _arena_total_bytes(
    geometry: DecodeMoeGeometry, fi_workspace_bytes: int
) -> tuple[int, tuple[tuple[str, tuple[int, ...], torch.dtype, int], ...]]:
    offset = 0
    layout = []
    for name, shape, dtype in geometry.fixed_buffer_specs(fi_workspace_bytes):
        nbytes = prod(shape) * dtype.itemsize
        layout.append((name, shape, dtype, offset))
        offset += align(nbytes, _TENSOR_ALIGN_BYTES)
    return offset, tuple(layout)


def _allocate_arena(
    geometry: DecodeMoeGeometry, fi_workspace_bytes: int, device: torch.device
) -> torch.Tensor:
    total_bytes, _ = _arena_total_bytes(geometry, fi_workspace_bytes)
    return torch.empty(total_bytes, dtype=torch.uint8, device=device)


def _slice_arena(
    storage: torch.Tensor,
    max_fi_bytes: int,
    geometry: DecodeMoeGeometry,
    req_fi_bytes: int,
) -> DecodeGraphBuffers:
    _, layout = _arena_total_bytes(geometry, max_fi_bytes)
    tensors = {}
    for name, shape, dtype, offset in layout:
        target_shape = (req_fi_bytes,) if name == "fi_workspace" else shape
        nbytes = prod(target_shape) * dtype.itemsize
        tensors[name] = storage[offset : offset + nbytes].view(dtype).view(target_shape)
    return DecodeGraphBuffers(**tensors)


class Fp8Fp4DecodeGraphWorkspace:
    """Model-owned fixed-shape EP arena and per-stream eager slab."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reserved_device: Optional[torch.device] = None
        self._reserved_geometry: Optional[DecodeMoeGeometry] = None
        self._reserved_fi_bytes: int = 0
        self._reserved_storage: Optional[torch.Tensor] = None
        self._arena_checked_out_for_graph: bool = False
        self._retired_storages: list[torch.Tensor] = []
        self._eager_slabs: dict[tuple[Optional[int], int], torch.Tensor] = {}

    @staticmethod
    def _device_index(device: torch.device) -> Optional[int]:
        if device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.current_device() if device.index is None else device.index
        return device.index

    @staticmethod
    def _stream_id(device: torch.device) -> int:
        if device.type == "cuda" and torch.cuda.is_available():
            return int(torch.cuda.current_stream(device).cuda_stream)
        return 0

    def _matches_reserved(
        self, geometry: DecodeMoeGeometry, device: torch.device, req_fi_bytes: int
    ) -> bool:
        return (
            self._reserved_storage is not None
            and self._reserved_geometry is not None
            and self._reserved_device == device
            and self._reserved_geometry.signature == geometry.signature
            and self._reserved_geometry.rows >= geometry.rows
            and self._reserved_fi_bytes >= req_fi_bytes
        )

    def reserve(
        self, geometry: DecodeMoeGeometry, device: torch.device, *, ep_rank: int = 0
    ) -> int:
        """Pre-allocate one contiguous fixed arena and bounded eager slab before KV sizing."""
        fi_bytes = query_flashinfer_decode_workspace_bytes(
            geometry.rows,
            geometry.hidden,
            geometry.inter,
            geometry.total_experts,
            geometry.topk,
            world=geometry.world,
            ep_rank=ep_rank,
            device=device,
        )
        with self._lock:
            if not self._matches_reserved(geometry, device, fi_bytes):
                if stream_is_capturing(device):
                    raise RuntimeError(
                        "Decode MoE graph workspace must be reserved before capture"
                    )
                if (
                    self._reserved_storage is not None
                    and self._arena_checked_out_for_graph
                ):
                    self._retired_storages.append(self._reserved_storage)
                storage = _allocate_arena(geometry, fi_bytes, device)
                self._reserved_device = device
                self._reserved_geometry = geometry
                self._reserved_fi_bytes = fi_bytes
                self._reserved_storage = storage
                self._arena_checked_out_for_graph = False
            eager_slab, _ = self._ensure_eager_fi_slab_locked(
                LOCAL_FI_CHUNK_TOKENS,
                geometry.hidden,
                geometry.inter,
                geometry.total_experts,
                geometry.topk,
                world=geometry.world,
                ep_rank=ep_rank,
                device=device,
            )
            assert self._reserved_storage is not None
            return int(self._reserved_storage.nbytes) + int(eager_slab.nbytes)

    def get_for_plan(
        self,
        plan: DecodeMoePlan,
        geometry: DecodeMoeGeometry,
        device: torch.device,
        *,
        ep_rank: int = 0,
    ) -> DecodeGraphBuffers:
        """Return contiguous scratch views for ``GRAPH`` execution."""
        from rtp_llm.ops.compute_ops import DecodeExecutionMode

        req_fi_bytes = query_flashinfer_decode_workspace_bytes(
            geometry.rows,
            geometry.hidden,
            geometry.inter,
            geometry.total_experts,
            geometry.topk,
            world=geometry.world,
            ep_rank=ep_rank,
            device=device,
        )
        needs_reserved = plan.mode == DecodeExecutionMode.GRAPH or (
            MoeWorkspace.is_graph_context(device)
        )
        if not needs_reserved:
            raise ValueError(
                f"get_for_plan requires GRAPH mode or active graph context, got {plan.mode}"
            )
        with self._lock:
            if self._matches_reserved(geometry, device, req_fi_bytes):
                assert self._reserved_storage is not None
                self._arena_checked_out_for_graph = True
                return _slice_arena(
                    self._reserved_storage,
                    self._reserved_fi_bytes,
                    geometry,
                    req_fi_bytes,
                )
            if self._reserved_storage is None:
                raise RuntimeError(
                    "Decode MoE graph workspace must be reserved before capture"
                )
            if self._reserved_device != device:
                raise RuntimeError(
                    "Decode MoE graph workspace device mismatch: "
                    f"reserved={self._reserved_device}, requested={device}"
                )
            raise RuntimeError(
                "Decode MoE graph invocation exceeds reserved capacity: "
                f"reserved={self._reserved_geometry}, requested={geometry}"
            )

    def _ensure_eager_fi_slab_locked(
        self,
        num_tokens: int,
        hidden: int,
        inter: int,
        total_experts: int,
        topk: int,
        *,
        world: int,
        ep_rank: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        if num_tokens > LOCAL_FI_CHUNK_TOKENS:
            raise ValueError(
                f"Eager FlashInfer workspace chunk exceeds {LOCAL_FI_CHUNK_TOKENS} rows: "
                f"got {num_tokens}"
            )
        req_bytes = query_flashinfer_decode_workspace_bytes(
            max(num_tokens, 1),
            hidden,
            inter,
            total_experts,
            topk,
            world=world,
            ep_rank=ep_rank,
            device=device,
        )
        dev_idx = self._device_index(device)
        key = (dev_idx, self._stream_id(device))
        slab = self._eager_slabs[key] if key in self._eager_slabs else None
        if slab is not None and slab.numel() >= req_bytes:
            return slab, req_bytes
        if stream_is_capturing(device):
            raise RuntimeError(
                "Eager FlashInfer MoE slab cannot grow during CUDA graph capture"
            )
        # Pre-size to LOCAL_FI_CHUNK_TOKENS so oversized eager batches allocate once.
        cap_bytes = max(
            req_bytes,
            query_flashinfer_decode_workspace_bytes(
                LOCAL_FI_CHUNK_TOKENS,
                hidden,
                inter,
                total_experts,
                topk,
                world=world,
                ep_rank=ep_rank,
                device=device,
            ),
        )
        slab = torch.empty(cap_bytes, dtype=torch.uint8, device=device)
        self._eager_slabs[key] = slab
        return slab, req_bytes

    def get_eager_fi_workspace(
        self,
        num_tokens: int,
        hidden: int,
        inter: int,
        total_experts: int,
        topk: int,
        *,
        world: int,
        ep_rank: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a per-stream bounded FlashInfer slab independent of the graph arena."""
        with self._lock:
            slab, req_bytes = self._ensure_eager_fi_slab_locked(
                num_tokens,
                hidden,
                inter,
                total_experts,
                topk,
                world=world,
                ep_rank=ep_rank,
                device=device,
            )
            return slab[:req_bytes]


def fp32_peer_sum(
    src: torch.Tensor,
    world: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Sum peer-major ``[world * n_rows, D]`` bf16/fp32 into ``[n_rows, D]`` fp32.

    CUDA-graph safe: writes ``out`` in-place via ``torch.sum`` without host sync.
    """
    if world not in SUPPORTED_PEER_SUM_WORLDS:
        raise ValueError(
            f"fp32_peer_sum supports world in {SUPPORTED_PEER_SUM_WORLDS}, got {world}"
        )
    if src.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"fp32_peer_sum src must be fp32/bf16, got {src.dtype}")
    if out.dtype != torch.float32:
        raise ValueError("fp32_peer_sum expects float32 out")
    if out.dim() != 2:
        raise ValueError(f"fp32_peer_sum expects 2D out, got {out.dim()}D")
    if not src.is_contiguous() or not out.is_contiguous():
        raise ValueError("fp32_peer_sum requires contiguous src/out")
    n_rows, hidden = int(out.size(0)), int(out.size(1))
    if src.shape != (world * n_rows, hidden):
        raise ValueError(f"src shape {tuple(src.shape)} != {(world * n_rows, hidden)}")
    if n_rows == 0:
        return out
    return torch.sum(
        src.view(world, n_rows, hidden), dim=0, dtype=torch.float32, out=out
    )
