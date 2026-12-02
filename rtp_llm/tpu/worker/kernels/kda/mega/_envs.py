# SPDX-License-Identifier: Apache-2.0
"""Pinned-default shim for ``vllm_torchtpu.envs`` (mega_kda subset)."""

KDA_MANUAL_STATE_DMA = None   # upstream default; N_max=1 decode path stays OFF.
KDA_MANUAL_H0_DMA = None      # upstream default; N_max=1 decode path stays OFF.
KDA_MANUAL_HT_DMA = None      # upstream default; N_max=1 decode path stays OFF.
KDA_OVERLAP_H0_DMA = True     # upstream default (boundary-chunk h0 double-buffer).
KDA_OVERLAP_HT_DMA = True     # upstream default (boundary-chunk ht write overlap).
KDA_PACK_HEAD_INV = True      # upstream default (pair heads on the MXU tile).
KDA_PACKED_METADATA = True    # upstream default (3 prefetch refs packed to 1).
KDA_FWD_MB = None             # upstream default; mini_batch = min(H, 32) only_fwd.

__all__ = [
    "KDA_MANUAL_STATE_DMA",
    "KDA_MANUAL_H0_DMA",
    "KDA_MANUAL_HT_DMA",
    "KDA_OVERLAP_H0_DMA",
    "KDA_OVERLAP_HT_DMA",
    "KDA_PACK_HEAD_INV",
    "KDA_PACKED_METADATA",
    "KDA_FWD_MB",
]
