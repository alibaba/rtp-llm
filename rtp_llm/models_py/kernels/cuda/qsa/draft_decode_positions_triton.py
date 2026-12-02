import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prepare_mtp_step_positions(
    LEN_PLUS_1,
    ROPE_SEQ,
    POS0,
    POS1,
    ROWS: tl.constexpr,
    FACTOR: tl.constexpr,
    HAS_ROPE_SEQ: tl.constexpr,
    HAS_POS0: tl.constexpr,
    HAS_POS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS
    seq = tl.load(LEN_PLUS_1 + row, mask, other=0) - 1
    if HAS_ROPE_SEQ:
        tl.store(ROPE_SEQ + row, seq, mask)
    if HAS_POS0:
        for k in tl.static_range(FACTOR):
            tl.store(POS0 + row * FACTOR + k, seq, mask)
    if HAS_POS1:
        for k in tl.static_range(FACTOR):
            tl.store(POS1 + row * FACTOR + k, seq, mask)


@triton.jit
def _draft_decode_positions(
    SEQ,
    POS,
    INV,
    CURRENT_COS,
    CURRENT_SIN,
    BLOCK_COS,
    BLOCK_SIN,
    VISIBLE,
    COMPRESSED,
    ROWS: tl.constexpr,
    FACTOR: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    frequency = tl.arange(0, 32)
    seq = tl.load(SEQ + row, row < ROWS, other=0)
    position = tl.load(POS + row * FACTOR, row < ROWS, other=0).to(tl.float32)
    block_position = ((seq.to(tl.int64) >> 2) << 2).to(tl.float32)
    inverse = tl.load(INV + frequency)
    current_angle = (position[:, None] * INV_SCALE) * inverse[None, :]
    block_angle = (block_position[:, None] * INV_SCALE) * inverse[None, :]
    offset = row[:, None] * 64 + frequency[None, :]
    cc, cs = libdevice.cos(current_angle), libdevice.sin(current_angle)
    bc, bs = libdevice.cos(block_angle), libdevice.sin(block_angle)
    tl.store(CURRENT_COS + offset, cc, row[:, None] < ROWS)
    tl.store(CURRENT_COS + offset + 32, cc, row[:, None] < ROWS)
    tl.store(CURRENT_SIN + offset, cs, row[:, None] < ROWS)
    tl.store(CURRENT_SIN + offset + 32, cs, row[:, None] < ROWS)
    tl.store(BLOCK_COS + offset, bc, row[:, None] < ROWS)
    tl.store(BLOCK_COS + offset + 32, bc, row[:, None] < ROWS)
    tl.store(BLOCK_SIN + offset, bs, row[:, None] < ROWS)
    tl.store(BLOCK_SIN + offset + 32, bs, row[:, None] < ROWS)
    tl.store(VISIBLE + row, seq + 1, row < ROWS)
    tl.store(COMPRESSED + row, (seq + 1) >> 2, row < ROWS)


@triton.jit
def _draft_decode_positions_masked(
    SEQ_SRC,
    POS,
    INV,
    STATE_TABLE,
    MAIN_TABLE,
    SEQ_OUT,
    CURRENT_COS,
    CURRENT_SIN,
    BLOCK_COS,
    BLOCK_SIN,
    VISIBLE,
    COMPRESSED,
    MAIN_KV_LENS,
    FACTOR: tl.constexpr,
    INV_SCALE: tl.constexpr,
    SUB_ONE: tl.constexpr,
    HAS_STATE_MASK: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    HAS_MAIN_MASK: tl.constexpr,
    MAIN_WIDTH: tl.constexpr,
    MAIN_STRIDE: tl.constexpr,
    WRITE_MAIN_LENS: tl.constexpr,
):
    row = tl.program_id(0)
    frequency = tl.arange(0, 32)
    raw_seq = tl.load(SEQ_SRC + row)
    seq = raw_seq - 1 if SUB_ONE else raw_seq
    tl.store(SEQ_OUT + row, seq)

    position = tl.load(POS + row * FACTOR).to(tl.float32)
    block_position = ((seq.to(tl.int64) >> 2) << 2).to(tl.float32)
    inverse = tl.load(INV + frequency)
    current_angle = (position * INV_SCALE) * inverse
    block_angle = (block_position * INV_SCALE) * inverse
    offset = row * 64 + frequency
    cc, cs = libdevice.cos(current_angle), libdevice.sin(current_angle)
    bc, bs = libdevice.cos(block_angle), libdevice.sin(block_angle)
    tl.store(CURRENT_COS + offset, cc)
    tl.store(CURRENT_COS + offset + 32, cc)
    tl.store(CURRENT_SIN + offset, cs)
    tl.store(CURRENT_SIN + offset + 32, cs)
    tl.store(BLOCK_COS + offset, bc)
    tl.store(BLOCK_COS + offset + 32, bc)
    tl.store(BLOCK_SIN + offset, bs)
    tl.store(BLOCK_SIN + offset + 32, bs)

    vis = seq + 1
    comp = vis >> 2
    if HAS_STATE_MASK:
        any_nz = 0
        cols = tl.arange(0, 64)
        for c0 in range(0, STATE_WIDTH, 64):
            c = c0 + cols
            val = tl.load(
                STATE_TABLE + row * STATE_STRIDE + c,
                mask=c < STATE_WIDTH,
                other=0,
            )
            any_nz = any_nz | tl.max((val != 0).to(tl.int32), axis=0)
        vis_masked = tl.where(any_nz != 0, vis, 0)
        comp_masked = tl.where(any_nz != 0, comp, 0)
    else:
        vis_masked = vis
        comp_masked = comp
    tl.store(VISIBLE + row, vis_masked)
    tl.store(COMPRESSED + row, comp_masked)

    if WRITE_MAIN_LENS:
        if HAS_MAIN_MASK:
            main_nz = 0
            cols = tl.arange(0, 64)
            for c0 in range(0, MAIN_WIDTH, 64):
                c = c0 + cols
                val = tl.load(
                    MAIN_TABLE + row * MAIN_STRIDE + c,
                    mask=c < MAIN_WIDTH,
                    other=0,
                )
                main_nz = main_nz | tl.max((val != 0).to(tl.int32), axis=0)
            main_len = tl.where(main_nz != 0, vis, 0)
        else:
            main_len = vis
        tl.store(MAIN_KV_LENS + row, main_len)
