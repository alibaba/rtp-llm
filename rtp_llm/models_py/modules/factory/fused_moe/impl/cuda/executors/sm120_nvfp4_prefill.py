# SPDX-License-Identifier: Apache-2.0
"""Optional FlashInfer 0.7.3 SM120 prefill runner for Qwen4 NVFP4."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _load_073(library, device):
    from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.sm120_nvfp4_verify import (
        _load_sm120_module,
    )

    module = _load_sm120_module(library)
    with torch.cuda.device(device):
        runner = module.init(
            torch.bfloat16,
            torch.int64,
            torch.bfloat16,
            False,
            False,
            False,
            False,
            False,
            False,
        )
    if (runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count()) != (16, 16):
        raise ValueError("Unexpected SM120 prefill tactic table")
    return module, runner


class Sm120Prefill073:
    def __init__(self, library, device):
        self.module, self.runner = _load_073(library, device)

    def __call__(
        self, x, ids, router, w1, w2, scales, *, tp_size, tp_rank, ep_size, ep_rank
    ):
        rows = x.shape[0]
        if rows <= 768:
            tactic = (13, 29)
        elif rows <= 1536:
            tactic = (12, 28)
        elif rows <= 3072:
            tactic = (15, 31)
        elif rows <= 6144:
            tactic = (9, 25)
        else:
            tactic = (10, 26)
        output = torch.empty_like(x)
        self.runner.run_moe(
            output,
            x,
            ids,
            router,
            w1,
            None,
            w2,
            None,
            scales,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            True,
            tp_size,
            tp_rank,
            ep_size,
            ep_rank,
            1,
            0,
            False,
            False,
            list(tactic),
            True,
            3,
            None,
            0,
        )
        return output
