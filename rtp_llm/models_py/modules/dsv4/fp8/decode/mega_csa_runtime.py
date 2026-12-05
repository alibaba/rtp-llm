"""Per-forward workspace helpers for the TP1 DSV4 Mega CSA/HCA paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from weakref import ReferenceType, ref

import torch

from rtp_llm.models_py.utils import arm_legacy_mqa

from .mega_csa_weights import (
    DIM,
    HC,
    HC_MIX,
    HEAD_DIM,
    INDEX_HEADS,
    MQA_SPLIT_KV,
    PRO_GEOMETRY,
    CSAGeometry,
)


@dataclass
class MegaCSALayerWorkspace:
    hc_partial: torch.Tensor
    hc_sum_sq: torch.Tensor
    collapsed: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    mix: torch.Tensor
    hidden_fp8: torch.Tensor
    hidden_sf: torch.Tensor
    front_out: torch.Tensor
    window_y: torch.Tensor
    indexer_weights: torch.Tensor
    q_lora_fp8: torch.Tensor
    q_lora_sf: torch.Tensor
    indexer_q: torch.Tensor
    indexer_folded_weights: torch.Tensor
    o_proj_fp8: torch.Tensor
    o_proj_scale: torch.Tensor


@dataclass
class MegaCSASlotMappings:
    main_state_rows: torch.Tensor
    indexer_state_rows: torch.Tensor
    main_destinations: torch.Tensor
    indexer_destinations: torch.Tensor
    swa_destinations: torch.Tensor


@dataclass
class MegaHCALayerWorkspace:
    hc_partial: torch.Tensor
    hc_sum_sq: torch.Tensor
    collapsed: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    mix: torch.Tensor
    hidden_fp8: torch.Tensor
    hidden_sf: torch.Tensor
    front_out: torch.Tensor
    q_raw: torch.Tensor
    o_proj_fp8: torch.Tensor
    o_proj_scale: torch.Tensor


@dataclass
class MegaHCASlotMappings:
    state_rows: torch.Tensor
    compressed_destinations: torch.Tensor
    window_destinations: torch.Tensor


class MegaCSARuntime:
    """Runtime metadata shared by Mega CSA/HCA layers in one transformer."""

    def __init__(self) -> None:
        self._step = 0
        self._metadata_id: Optional[int] = None
        self._schedule_step = -1
        self._schedule_key: Optional[Tuple[str, int, int, int]] = None
        self._schedule: Optional[torch.Tensor] = None
        self._rope_cache: Dict[
            int,
            Tuple[ReferenceType, Optional[int], Tuple[torch.Tensor, torch.Tensor]],
        ] = {}

    def begin_decode(self, metadata: Any) -> None:
        """Mark one Python forward for shared metadata and schedule lifetime."""
        self._step += 1
        self._metadata_id = id(metadata)

    @staticmethod
    def num_hc_splits(m: int, device: torch.device, dim: int = DIM) -> int:
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        grid_size = max((m + 63) // 64, 1)
        num_block_k = (HC * dim + 63) // 64
        return max(min(max(num_sms, 1) // grid_size, num_block_k // 4), 1)

    def layer_workspace(
        self,
        m: int,
        num_split: int,
        device: torch.device,
        geometry: CSAGeometry = PRO_GEOMETRY,
    ) -> MegaCSALayerWorkspace:
        g = geometry
        o_heads_per_group = g.main_heads // g.o_groups
        o_aligned_m = ((m + 3) // 4) * 4
        o_proj_fp8 = torch.empty(
            g.o_groups,
            m,
            o_heads_per_group * HEAD_DIM,
            dtype=torch.float8_e4m3fn,
            device=device,
        ).transpose(0, 1)
        o_proj_scale = (
            torch.empty(
                g.o_groups * o_heads_per_group * o_aligned_m,
                dtype=torch.int32,
                device=device,
            )
            .as_strided(
                (g.o_groups, m, o_heads_per_group),
                (o_heads_per_group * o_aligned_m, 1, o_aligned_m),
            )
            .transpose(0, 1)
        )
        return MegaCSALayerWorkspace(
            hc_partial=torch.empty(
                num_split, m, HC_MIX, dtype=torch.float32, device=device
            ),
            hc_sum_sq=torch.empty(num_split, m, dtype=torch.float32, device=device),
            collapsed=torch.empty(m, g.dim, dtype=torch.bfloat16, device=device),
            pre=torch.empty(m, HC, dtype=torch.float32, device=device),
            post=torch.empty(m, HC, dtype=torch.float32, device=device),
            comb=torch.empty(m, HC, HC, dtype=torch.float32, device=device),
            mix=torch.empty(m, HC_MIX, dtype=torch.float32, device=device),
            hidden_fp8=torch.empty(m, g.dim, dtype=torch.float8_e4m3fn, device=device),
            hidden_sf=torch.empty(m, g.dim // 128, dtype=torch.uint8, device=device),
            front_out=torch.empty(
                m, g.front_out_dim, dtype=torch.bfloat16, device=device
            ),
            window_y=torch.empty(m, HEAD_DIM, dtype=torch.float32, device=device),
            indexer_weights=torch.empty(
                m, INDEX_HEADS, dtype=torch.float32, device=device
            ),
            q_lora_fp8=torch.empty(
                m, g.q_lora_rank, dtype=torch.float8_e4m3fn, device=device
            ),
            q_lora_sf=torch.empty(
                m, g.q_lora_rank // 128, dtype=torch.uint8, device=device
            ),
            indexer_q=torch.empty(
                m,
                INDEX_HEADS,
                128,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            indexer_folded_weights=torch.empty(
                m, INDEX_HEADS, dtype=torch.float32, device=device
            ),
            o_proj_fp8=o_proj_fp8,
            o_proj_scale=o_proj_scale,
        )

    def logits(self, m: int, score_capacity: int, device: torch.device) -> torch.Tensor:
        width = ((score_capacity + MQA_SPLIT_KV - 1) // MQA_SPLIT_KV) * MQA_SPLIT_KV
        return torch.empty(m, width, dtype=torch.float32, device=device)

    def slot_mappings(self, metadata: Any, m: int) -> MegaCSASlotMappings:
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            CSA_KV,
            CSA_STATE,
            INDEXER_KV,
            INDEXER_STATE,
            SWA_KV,
        )

        if self._metadata_id != id(metadata):
            raise RuntimeError(
                "MegaCSARuntime.begin_decode() must run before the CSA layer loop"
            )

        state = metadata.compressor_state_slot_mappings
        writes = metadata.pool_write_slot_mappings
        sources = (
            state.get(CSA_STATE),
            state.get(INDEXER_STATE),
            writes.get(CSA_KV),
            writes.get(INDEXER_KV),
            writes.get(SWA_KV),
        )
        names = (
            "CSA_STATE",
            "INDEXER_STATE",
            "CSA_KV",
            "INDEXER_KV",
            "SWA_KV",
        )
        for name, source in zip(names, sources):
            if source is None or int(source.numel()) < m:
                raise RuntimeError(f"DSV4 mega metadata is missing {name} slots")
            if not source.is_cuda or not source.is_contiguous():
                raise TypeError(
                    f"DSV4 mega {name} slots must be contiguous CUDA tensors"
                )
            if source.dtype != torch.int64:
                raise TypeError(f"DSV4 mega {name} slots must be int64")

        return MegaCSASlotMappings(*sources)

    def mqa_schedule(
        self, context_lens: torch.Tensor, entries_per_block: int
    ) -> torch.Tensor:
        if context_lens.dim() != 2:
            raise ValueError("DSV4 mega MQA context lengths must be [B,S]")
        context_2d = context_lens.contiguous()
        key = (
            str(context_lens.device),
            int(context_2d.shape[0]),
            int(context_2d.shape[1]),
            entries_per_block,
        )
        if self._schedule_step == self._step and self._schedule_key == key:
            assert self._schedule is not None
            return self._schedule

        import deep_gemm

        # DeepGEMM 2.8.1 removed the non-varlen SM100 metadata branch; the
        # schedule must use one token per row with each row's request id
        # (batch-major order keeps the kernel token layout unchanged).
        rows = int(context_2d.shape[0]) * int(context_2d.shape[1])
        lengths = context_2d.reshape(rows, 1)
        request_ids = (
            torch.arange(
                int(context_2d.shape[0]), dtype=torch.int32, device=context_2d.device
            )
            .repeat_interleave(int(context_2d.shape[1]))
            .contiguous()
        )
        get_metadata = arm_legacy_mqa.group128_metadata(
            deep_gemm, context_lens.device, entries_per_block
        )
        if get_metadata is None:
            if arm_legacy_mqa.restored_support(deep_gemm, context_lens.device):
                raise ValueError(
                    f"Unsupported group-128 MQA page size: {entries_per_block}"
                )
            get_metadata = deep_gemm.get_paged_mqa_logits_metadata
        schedule = get_metadata(
            lengths, entries_per_block, deep_gemm.get_num_sms(), indices=request_ids
        )
        # Like the ordinary indexer, let the allocator/capture pool own storage.
        self._schedule = schedule
        self._schedule_key = key
        self._schedule_step = self._step
        return schedule

    def rope_tables(self, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cache tables for each live source tensor, not its allocator address.

        Inference tensors have no version counter and must remain immutable;
        replace the source tensor to change their RoPE values. Any RoPE change
        after CUDA graph capture requires recapturing the graph.
        """
        if freqs_cis.dtype != torch.complex64 or freqs_cis.dim() != 2:
            raise TypeError("DSV4 mega requires 2D complex64 freqs_cis")
        key = id(freqs_cis)
        version = None if freqs_cis.is_inference() else freqs_cis._version
        cached = self._rope_cache.get(key)
        if cached is None or cached[0]() is not freqs_cis or cached[1] != version:
            tables = (freqs_cis.real.contiguous(), freqs_cis.imag.contiguous())
            cache = self._rope_cache
            cache[key] = (
                ref(freqs_cis, lambda _: cache.pop(key, None)),
                version,
                tables,
            )
            return tables
        return cached[2]

    def hca_layer_workspace(
        self,
        m: int,
        num_split: int,
        device: torch.device,
        geometry: CSAGeometry = PRO_GEOMETRY,
    ) -> MegaHCALayerWorkspace:
        """HCA twin of :meth:`layer_workspace`.

        The HCA front op zeroes rows ``[m, physical_m)`` itself, so the three
        activation buffers it reads are allocated at the padded row count.
        """
        g = geometry
        physical_m = max(m, 16)
        o_heads_per_group = g.main_heads // g.o_groups
        o_aligned_m = ((m + 3) // 4) * 4
        o_proj_fp8 = torch.empty(
            g.o_groups,
            m,
            o_heads_per_group * HEAD_DIM,
            dtype=torch.float8_e4m3fn,
            device=device,
        ).transpose(0, 1)
        o_proj_scale = (
            torch.empty(
                g.o_groups * o_heads_per_group * o_aligned_m,
                dtype=torch.int32,
                device=device,
            )
            .as_strided(
                (g.o_groups, m, o_heads_per_group),
                (o_heads_per_group * o_aligned_m, 1, o_aligned_m),
            )
            .transpose(0, 1)
        )
        return MegaHCALayerWorkspace(
            hc_partial=torch.empty(
                num_split, m, HC_MIX, dtype=torch.float32, device=device
            ),
            hc_sum_sq=torch.empty(num_split, m, dtype=torch.float32, device=device),
            collapsed=torch.empty(
                physical_m, g.dim, dtype=torch.bfloat16, device=device
            ),
            pre=torch.empty(m, HC, dtype=torch.float32, device=device),
            post=torch.empty(m, HC, dtype=torch.float32, device=device),
            comb=torch.empty(m, HC, HC, dtype=torch.float32, device=device),
            mix=torch.empty(m, HC_MIX, dtype=torch.float32, device=device),
            hidden_fp8=torch.empty(
                physical_m, g.dim, dtype=torch.float8_e4m3fn, device=device
            ),
            hidden_sf=torch.empty(
                physical_m, g.dim // 128, dtype=torch.uint8, device=device
            ),
            front_out=torch.empty(
                physical_m,
                g.front_fp8_rows,
                dtype=torch.bfloat16,
                device=device,
            ),
            q_raw=torch.empty(m, g.n_main, dtype=torch.bfloat16, device=device),
            o_proj_fp8=o_proj_fp8,
            o_proj_scale=o_proj_scale,
        )

    def hca_slot_mappings(self, metadata: Any, m: int) -> MegaHCASlotMappings:
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            HCA_KV,
            HCA_STATE,
            SWA_KV,
        )

        if self._metadata_id != id(metadata):
            raise RuntimeError(
                "MegaCSARuntime.begin_decode() must run before the HCA layer loop"
            )

        state = metadata.compressor_state_slot_mappings
        writes = metadata.pool_write_slot_mappings
        sources = (
            state.get(HCA_STATE),
            writes.get(HCA_KV),
            writes.get(SWA_KV),
        )
        names = ("HCA_STATE", "HCA_KV", "SWA_KV")
        for name, source in zip(names, sources):
            if source is None or int(source.numel()) < m:
                raise RuntimeError(f"DSV4 mega metadata is missing {name} slots")
            if not source.is_cuda or not source.is_contiguous():
                raise TypeError(
                    f"DSV4 mega {name} slots must be contiguous CUDA tensors"
                )
            if source.dtype != torch.int64:
                raise TypeError(f"DSV4 mega {name} slots must be int64")

        return MegaHCASlotMappings(*sources)


__all__ = [
    "MegaCSARuntime",
    "MegaCSASlotMappings",
    "MegaHCALayerWorkspace",
    "MegaHCASlotMappings",
]
