"""Fuse existing draft Graph position arithmetic and cached-frequency RoPE.

Current transported positions deliberately remain distinct from logical cache
positions. This experiment keeps the qualified libdevice/cast math unchanged.
"""

import math

import torch
import triton

from rtp_llm.models_py.kernels.cuda.qsa.draft_decode_positions_triton import (
    _draft_decode_positions,
    _draft_decode_positions_masked,
    _prepare_mtp_step_positions,
)


def try_prepare_mtp_step_positions(
    lengths_plus_one: torch.Tensor,
    rope_seq_targets: list[torch.Tensor],
    pos_targets: list[torch.Tensor],
    index_factor: int,
) -> bool:
    """Fuse lengths_plus_one - 1 -> rope_seq and repeated combo_position_ids."""
    if not (
        lengths_plus_one.is_cuda
        and torch.version.hip is None
        and lengths_plus_one.ndim == 1
        and lengths_plus_one.dtype == torch.int32
        and lengths_plus_one.is_contiguous()
        and 1 <= lengths_plus_one.numel() <= 64
        and index_factor in (1, 3)
        and len(rope_seq_targets) <= 1
        and len(pos_targets) <= 2
        and torch.cuda.get_device_capability(lengths_plus_one.device) == (12, 0)
    ):
        return False
    rows = int(lengths_plus_one.numel())
    device = lengths_plus_one.device
    for t in rope_seq_targets:
        if not (
            t.is_cuda
            and t.device == device
            and t.dtype == torch.int32
            and t.is_contiguous()
            and t.numel() == rows
        ):
            return False
    for t in pos_targets:
        if not (
            t.is_cuda
            and t.device == device
            and t.dtype == torch.int32
            and t.is_contiguous()
            and t.numel() == rows * index_factor
        ):
            return False
    rope_dst = rope_seq_targets[0] if rope_seq_targets else lengths_plus_one
    pos0 = pos_targets[0] if len(pos_targets) >= 1 else lengths_plus_one
    pos1 = pos_targets[1] if len(pos_targets) >= 2 else lengths_plus_one
    block = 32 if rows <= 32 else 64
    _prepare_mtp_step_positions[(triton.cdiv(rows, block),)](
        lengths_plus_one,
        rope_dst,
        pos0,
        pos1,
        ROWS=rows,
        FACTOR=index_factor,
        HAS_ROPE_SEQ=bool(rope_seq_targets),
        HAS_POS0=len(pos_targets) >= 1,
        HAS_POS1=len(pos_targets) >= 2,
        BLOCK=block,
        num_warps=1,
    )
    return True


def try_prepare_decode_positions(
    sequence,
    positions,
    frequency,
    config,
    *,
    sub_one: bool = False,
    state_table: torch.Tensor | None = None,
    main_table: torch.Tensor | None = None,
    compute_main_kv_lens: bool = False,
):
    from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import is_qsa_rope_style

    if not (
        sequence.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(sequence.device) == (12, 0)
        and sequence.ndim == 1
        and sequence.dtype == torch.int32
        and sequence.is_contiguous()
        and 1 <= sequence.numel() <= 32
        and positions.ndim == 1
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and positions.device == sequence.device
        and isinstance(frequency, torch.Tensor)
        and frequency.dtype == torch.float32
        and frequency.shape == (32,)
        and frequency.is_contiguous()
        and frequency.device == sequence.device
        and int(config.dim) == 64
        and int(config.index_factor) in (1, 3)
        and positions.numel() == sequence.numel() * int(config.index_factor)
        and is_qsa_rope_style(config, "Base")
        and bool(getattr(config, "indexer_is_neox_style", True))
    ):
        return None
    scale = float(getattr(config, "scale", 1.0))
    base = float(config.base)
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(base) and base > 0):
        return None
    rows = sequence.numel()

    fused_mask = (
        sub_one
        or state_table is not None
        or main_table is not None
        or compute_main_kv_lens
    )
    if fused_mask:
        for table in (state_table, main_table):
            if table is not None and not (
                table.is_cuda
                and table.device == sequence.device
                and table.dtype == torch.int32
                and table.ndim == 2
                and table.shape[0] == rows
                and table.shape[1] > 0
                and table.stride(1) == 1
            ):
                return None
        seq_out = torch.empty_like(sequence)
        cc = torch.empty((rows, 64), device=sequence.device, dtype=torch.bfloat16)
        cs, bc, bs = torch.empty_like(cc), torch.empty_like(cc), torch.empty_like(cc)
        visible, compressed = torch.empty_like(sequence), torch.empty_like(sequence)
        main_kv_lens = torch.empty_like(sequence) if compute_main_kv_lens else visible
        _draft_decode_positions_masked[(rows,)](
            sequence,
            positions,
            frequency,
            state_table if state_table is not None else sequence,
            main_table if main_table is not None else sequence,
            seq_out,
            cc,
            cs,
            bc,
            bs,
            visible,
            compressed,
            main_kv_lens,
            FACTOR=int(config.index_factor),
            INV_SCALE=1.0 / scale,
            SUB_ONE=sub_one,
            HAS_STATE_MASK=state_table is not None,
            STATE_WIDTH=int(state_table.shape[1]) if state_table is not None else 0,
            STATE_STRIDE=int(state_table.stride(0)) if state_table is not None else 0,
            HAS_MAIN_MASK=main_table is not None,
            MAIN_WIDTH=int(main_table.shape[1]) if main_table is not None else 0,
            MAIN_STRIDE=int(main_table.stride(0)) if main_table is not None else 0,
            WRITE_MAIN_LENS=compute_main_kv_lens,
            num_warps=2,
            enable_fp_fusion=False,
        )
        return (
            seq_out,
            cc,
            cs,
            bc,
            bs,
            visible,
            compressed,
            main_kv_lens if compute_main_kv_lens else None,
        )

    cc = torch.empty((rows, 64), device=sequence.device, dtype=torch.bfloat16)
    cs, bc, bs = torch.empty_like(cc), torch.empty_like(cc), torch.empty_like(cc)
    visible, compressed = torch.empty_like(sequence), torch.empty_like(sequence)
    _draft_decode_positions[(triton.cdiv(rows, 4),)](
        sequence,
        positions,
        frequency,
        cc,
        cs,
        bc,
        bs,
        visible,
        compressed,
        ROWS=rows,
        FACTOR=int(config.index_factor),
        INV_SCALE=1.0 / scale,
        BLOCK=4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return cc, cs, bc, bs, visible, compressed
