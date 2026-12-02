# SPDX-License-Identifier: Apache-2.0
"""PJRT uses its native pre-admission error as the rejection proof."""

from block_tree_cache.device import PageSegments, RankResult, RankTransfers as _RankTransfers


class RankTransfers(_RankTransfers):
    def __init__(self, runtime, rank):
        from _btc_tpu_transfer import TpuDmaAdmissionError

        super().__init__(runtime, rank, TpuDmaAdmissionError)
