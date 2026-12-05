# SPDX-License-Identifier: Apache-2.0
"""Reduce per-query Page-RR FIA2A bounds into per-request scan lengths."""

import triton
import triton.language as tl


@triton.jit
def _prepare_scan_lengths(
    bounds,
    scan_lengths,
    queries: tl.constexpr,
    block: tl.constexpr,
):
    request = tl.program_id(0)
    query = tl.arange(0, block)
    lengths = tl.load(bounds + request * queries + query, query < queries, other=0)
    tl.store(scan_lengths + request, tl.max(lengths, axis=0))
