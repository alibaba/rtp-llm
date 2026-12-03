"""Qwen4 / Qwen3.8-Flash-Next workload presets for ``rtp_llm.rl``.

Model-specific serving arguments and backend env presets live here rather than
inside the generic ``rtp_llm.rl`` runtime package.
"""

from __future__ import annotations

from typing import Optional


def qwen4_exp_extra_args(
    *,
    seq_size_per_block: int = 128,
    kernel_seq_size_per_block: int = 128,
    linear_pool_blocks: int = 0,
    decode_capture_config: int = 1,
    moe_strategy: Optional[str] = None,
) -> list[str]:
    """Return ``rtp_llm.start_server`` flags tailored to Qwen4-Exp / Qwen3.8-Flash-Next."""
    args = [
        "--use_deepep_moe",
        "0",
        "--vit_separation",
        "2",
        "--seq_size_per_block",
        str(int(seq_size_per_block)),
        "--kernel_seq_size_per_block",
        str(int(kernel_seq_size_per_block)),
        "--linear_pool_blocks",
        str(int(linear_pool_blocks)),
        "--decode_capture_config",
        str(int(decode_capture_config)),
        "--use_batch_decode_scheduler",
        "0",
    ]
    if moe_strategy:
        args.extend(["--moe_strategy", str(moe_strategy)])
    return args


def qwen4_exp_extra_env(*, batch_invariant: bool = False) -> dict[str, str]:
    """Return official CUDA13 FlashInfer / QSA / GDN defaults for Qwen4-Exp."""
    env = {
        "QWEN4_GDN_BACKEND": "flashinfer",
        "QWEN4_QSA_INDEXER_BACKEND": "flashinfer",
        "QWEN4_QSA_FUSED_INDEXER_PREP": "1",
    }
    if batch_invariant:
        env["RTP_BATCH_INVARIANT"] = "1"
    return env
