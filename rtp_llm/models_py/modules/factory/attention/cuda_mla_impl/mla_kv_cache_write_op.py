"""KV cache write operation for Multi-Latent Attention (MLA).

This module provides the KV cache writing operation specifically for MLA architecture,
which uses a compressed KV cache layout.
"""

from typing import Any, Optional, Tuple

import flashinfer.page as page
import torch

from rtp_llm.ops import KvCacheDataType, compute_ops
from rtp_llm.ops.compute_ops import LayerKVCache, rtp_llm_ops


class MlaKVCacheWriteOp:
    """Write compressed KV cache for Multi-Latent Attention."""

    def __init__(
        self,
        kv_cache_dtype: KvCacheDataType,
        *,
        deinterleave_rope: bool = True,
    ) -> None:
        if kv_cache_dtype == KvCacheDataType.NVFP4:
            from .nvfp4_mla_cache import write_nvfp4_mla_cache

            self.kv_cache_type = "nvfp4_ds_mla"
            # GLM-5.3 QAD quantizes k_pe as [even | odd] halves with
            # single-level block-16 NVFP4 (nvfp4_block16_no_gsf, no GSF);
            # interleaved RoPE output must be de-interleaved before packing.
            self.deinterleave_rope = deinterleave_rope
            self._write_nvfp4_mla_cache = write_nvfp4_mla_cache
        else:
            self.kv_cache_type = (
                "fp8_ds_mla" if kv_cache_dtype == KvCacheDataType.FP8 else "auto"
            )
            # concat_and_cache_mla also requires a scale tensor in non-FP8 mode.
            self.scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")

    def forward(
        self,
        append_ckv_t: torch.Tensor,
        key_pe: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: rtp_llm_ops.SparseMlaParams,
        total_global_ids: torch.Tensor = None,
        slot_mapping_override: torch.Tensor = None,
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
            elif total_global_ids is None:
                slot_mapping = fmha_params.slot_mapping
            else:
                slot_mapping = fmha_params.slot_mapping[total_global_ids]
            if self.kv_cache_type == "nvfp4_ds_mla":
                self._write_nvfp4_mla_cache(
                    append_ckv_t,
                    key_pe,
                    kv_cache.kv_cache_base,
                    slot_mapping,
                    deinterleave_rope=self.deinterleave_rope,
                )
                return
            compute_ops.concat_and_cache_mla(
                append_ckv_t,
                key_pe,
                kv_cache.kv_cache_base,
                slot_mapping,
                self.kv_cache_type,
                self.scale,
            )
