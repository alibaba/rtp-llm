"""KV cache write operation for Multi-Latent Attention (MLA).

This module provides the KV cache writing operation specifically for MLA architecture,
which uses a compressed KV cache layout.
"""

from typing import Optional

import torch

from rtp_llm.ops import KvCacheDataType, compute_ops
from rtp_llm.ops.compute_ops import LayerKVCache, rtp_llm_ops


class MlaKVCacheWriteOp:
    """Write compressed KV cache for Multi-Latent Attention."""

    def __init__(
        self,
        kv_cache_dtype: KvCacheDataType,
        *,
        power_of_two_scales: bool = False,
        unit_fp8_scales: bool = False,
    ) -> None:
        if unit_fp8_scales and (
            power_of_two_scales or kv_cache_dtype != KvCacheDataType.FP8
        ):
            raise ValueError("GLM5.4 unit scales require packed FP8 MLA KV")
        self.unit_fp8_scales = unit_fp8_scales
        self.kv_cache_type = (
            "fp8_ds_mla" if kv_cache_dtype == KvCacheDataType.FP8 else "auto"
        )
        self.power_of_two_scales = (
            power_of_two_scales and kv_cache_dtype == KvCacheDataType.FP8
        )
        self._writer_cache_type = (
            "fp8_ds_mla_pow2" if self.power_of_two_scales else self.kv_cache_type
        )
        # Scale tensor is required for concat_and_cache_mla even in non-FP8 mode
        self.scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")

    def forward(
        self,
        append_ckv_t: torch.Tensor,
        key_pe: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: rtp_llm_ops.SparseMlaParams,
        total_global_ids: Optional[torch.Tensor] = None,
        slot_mapping_override: Optional[torch.Tensor] = None,
    ) -> None:
        """Write compressed KV and position-encoded key to MLA cache.

        Args:
            append_ckv_t: Compressed KV tensor to append [num_tokens, kv_lora_rank]
            key_pe: Position-encoded key tensor [num_tokens, rope_head_dim]
            kv_cache: MLA KV cache with compressed layout
        """
        if kv_cache is not None:
            if slot_mapping_override is not None:
                slot_mapping = slot_mapping_override
            elif total_global_ids is not None:
                slot_mapping = fmha_params.slot_mapping[total_global_ids]
            else:
                slot_mapping = fmha_params.slot_mapping
            if self.unit_fp8_scales:
                from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
                    try_indexed_cache_write,
                )

                if not try_indexed_cache_write(
                    append_ckv_t,
                    key_pe,
                    None,
                    slot_mapping.contiguous(),
                    kv_cache.kv_cache_base.view(torch.uint8),
                    unit_fp8_scales=True,
                ):
                    raise ValueError("Unsupported KV tensor layout for GLM5.4 unit scales")
                return
            compute_ops.concat_and_cache_mla(
                append_ckv_t,
                key_pe,
                kv_cache.kv_cache_base,
                slot_mapping,
                self._writer_cache_type,
                self.scale,
            )
