"""BF16 shared-prefix/private-tail merge for gfx942, GQA 2, and 128 columns.

One wave processes both query heads of a row and streams eight private tokens
at a time. Its explicit FP32 reduction order matches the generic two-wave
Triton implementation before the final BF16 rounding.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _split_axis_bit(
    products, ROWS: gl.constexpr, WIDTH: gl.constexpr, STRIDE: gl.constexpr
):
    pairs = products.reshape(ROWS, WIDTH // (2 * STRIDE), 2, STRIDE).permute(0, 1, 3, 2)
    low, high = gl.split(pairs)
    return low.reshape(ROWS, WIDTH // 2), high.reshape(ROWS, WIDTH // 2)


@gluon.jit
def _sum_axis_bit(
    products, ROWS: gl.constexpr, WIDTH: gl.constexpr, STRIDE: gl.constexpr
):
    low, high = _split_axis_bit(products, ROWS, WIDTH, STRIDE)
    return low + high


@gluon.jit
def _dot_eight_columns(query, key, LAYOUT: gl.constexpr):
    # Match the two-wave reference: reduce the four even and four odd
    # columns independently, then add the two FP32 results.
    products = query * key
    pair_sums = _sum_axis_bit(products, 64, 8, 2)
    quartet_sums = _sum_axis_bit(pair_sums, 64, 4, 2)
    pack_sum = _sum_axis_bit(quartet_sums, 64, 2, 1)
    return gl.convert_layout(pack_sum.reshape(64), gl.SliceLayout(1, LAYOUT))


@gluon.jit
def _weighted_values(prob, values, LAYOUT: gl.constexpr):
    low, high = _split_axis_bit(values, 64, 8, 2)
    weights, _ = gl.broadcast(prob[None, :], values)
    prob_low, prob_high = _split_axis_bit(weights, 64, 8, 2)
    # AMD contracts the upper-token product with the already rounded
    # lower-token product when reducing lanes (0,2), (1,3), (4,6), (5,7).
    result = gl.fma(high, prob_high, low * prob_low)
    quartet_sums = _sum_axis_bit(result, 64, 4, 1)
    weighted_sum = _sum_axis_bit(quartet_sums, 64, 2, 1)
    return gl.convert_layout(weighted_sum.reshape(64), gl.SliceLayout(1, LAYOUT))


@gluon.jit
def _update_head(
    q_low,
    q_high,
    k_low,
    k_high,
    v_low,
    v_high,
    maximum,
    denom,
    acc_low,
    acc_high,
    lane,
    valid,
    SCALE: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    logits = _dot_eight_columns(q_low, k_low, LAYOUT) + _dot_eight_columns(
        q_high, k_high, LAYOUT
    )
    # Eight tokens occupy consecutive lanes. The eight lane groups carry
    # independent dimension packs for their collective 128-column dot.
    for stride in gl.static_range(3):
        logits = logits + gl.gather(logits, lane ^ (32 >> stride), 0)
    logits = gl.where(valid, logits * SCALE, -float("inf"))
    new_maximum = gl.maximum(logits, maximum)
    for stride in gl.static_range(3):
        new_maximum = gl.maximum(
            new_maximum, gl.gather(new_maximum, lane ^ (4 >> stride), 0)
        )
    safe_maximum = gl.where(new_maximum == -float("inf"), 0.0, new_maximum)
    alpha = gl.exp2(maximum - safe_maximum)
    prob = gl.exp2(logits - safe_maximum)
    # Match the two-wave token reduction, including its rounding order.
    weight_sum = prob + gl.gather(prob, lane ^ 2, 0)
    weight_sum = weight_sum + gl.gather(weight_sum, lane ^ 1, 0)
    weight_sum = weight_sum + gl.gather(weight_sum, lane ^ 4, 0)
    denom = gl.fma(denom, alpha, weight_sum)
    token_lanes = gl.arange(0, 8, layout=gl.SliceLayout(1, LAYOUT))
    token_weights = gl.convert_layout(
        gl.gather(prob, token_lanes, 0), gl.SliceLayout(0, LAYOUT)
    )
    return (
        new_maximum,
        denom,
        gl.fma(acc_low, alpha, _weighted_values(token_weights, v_low, LAYOUT)),
        gl.fma(acc_high, alpha, _weighted_values(token_weights, v_high, LAYOUT)),
    )


@gluon.jit
def _merge_prefix(
    maximum, denom, low, high, prefix_out, prefix_lse, out, out_offset, shared
):
    den_safe = gl.where(denom > 0, denom, 1.0)
    tail_logsum = gl.where(denom > 0, maximum + gl.log2(den_safe), -float("inf"))
    prefix_logsum = gl.where(
        shared > 0, gl.load(prefix_lse) * 1.4426950408889634, -float("inf")
    )
    maximum = gl.maximum(prefix_logsum, tail_logsum)
    maximum = gl.where(maximum == -float("inf"), 0.0, maximum)
    prefix_weight, tail_weight = gl.exp2(prefix_logsum - maximum), gl.exp2(
        tail_logsum - maximum
    )
    out_denom = gl.maximum(prefix_weight + tail_weight, 1e-30)
    prefix_low = gl.load(prefix_out + out_offset, shared > 0, 0.0).to(gl.float32)
    prefix_high = gl.load(prefix_out + out_offset + 64, shared > 0, 0.0).to(gl.float32)
    gl.store(
        out + out_offset,
        gl.fma(prefix_low, prefix_weight, low / den_safe * tail_weight) / out_denom,
    )
    gl.store(
        out + out_offset + 64,
        gl.fma(prefix_high, prefix_weight, high / den_safe * tail_weight) / out_denom,
    )


@gluon.jit
def wave64_private_tail_merge(
    Q,
    KV,
    TABLE,
    LENGTHS,
    CUTS,
    PREFIX_OUT,
    PREFIX_LSE,
    OUT,
    Q_ROW: gl.constexpr,
    Q_HEAD: gl.constexpr,
    KV_BLOCK: gl.constexpr,
    KV_PLANE: gl.constexpr,
    KV_HEAD: gl.constexpr,
    TABLE_ROW: gl.constexpr,
    ROWS: gl.constexpr,
    HEADS: gl.constexpr,
    SCALE: gl.constexpr,
    INDEX64: gl.constexpr,
):
    PAGE: gl.constexpr = 16
    DIM: gl.constexpr = 128
    LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [1, 1], [1, 0])
    row, head = gl.program_id(0), gl.program_id(1)
    lane = gl.arange(0, 64, layout=gl.SliceLayout(1, LAYOUT))
    element = gl.arange(0, 8, layout=gl.SliceLayout(0, LAYOUT))
    # K is shuffled in packs of eight adjacent BF16 columns. A lane
    # handles one token and two such packs, 64 columns apart, for both Q heads.
    q_offset = (
        row * Q_ROW + head * 2 * Q_HEAD + (lane[:, None] // 8) * 8 + element[None, :]
    )
    q0_low = gl.load(Q + q_offset).to(gl.float32)
    q0_high = gl.load(Q + q_offset + 64).to(gl.float32)
    q1_low = gl.load(Q + q_offset + Q_HEAD).to(gl.float32)
    q1_high = gl.load(Q + q_offset + Q_HEAD + 64).to(gl.float32)
    length, shared = gl.load(LENGTHS + row), gl.load(CUTS + row)
    maximum0 = gl.full((64,), -float("inf"), gl.float32, gl.SliceLayout(1, LAYOUT))
    zero = gl.full((64,), 0, gl.float32, gl.SliceLayout(1, LAYOUT))
    maximum1 = maximum0
    denom0, denom1 = zero, zero
    acc0_low, acc0_high, acc1_low, acc1_high = zero, zero, zero, zero
    # The planner cuts only at a full page. Each tile stays in one page,
    # including ragged batches and private suffixes spanning several pages.
    for base in range(shared, length, 8):
        page = gl.load(TABLE + row * TABLE_ROW + base // PAGE)
        if INDEX64:
            page = page.to(gl.int64)
        page_head = KV + page * KV_BLOCK + head * KV_HEAD
        k_offset = (
            (lane[:, None] // 8) * PAGE * 8
            + (base % PAGE + lane[:, None] % 8) * 8
            + element[None, :]
        )
        k_low = gl.load(page_head + k_offset).to(gl.float32)
        k_high = gl.load(page_head + k_offset + 8 * PAGE * 8).to(gl.float32)
        # V is physically contiguous over eight tokens for each column.
        # The last half-page may contain NaNs outside this row's history.
        v_offset = (base % PAGE // 8) * DIM * 8 + lane[:, None] * 8 + element[None, :]
        valid_values = element[None, :] + base < length
        v_low = gl.where(
            valid_values, gl.load(page_head + KV_PLANE + v_offset).to(gl.float32), 0.0
        )
        v_high = gl.where(
            valid_values,
            gl.load(page_head + KV_PLANE + v_offset + 64 * 8).to(gl.float32),
            0.0,
        )
        valid = (lane % 8) + base < length
        maximum0, denom0, acc0_low, acc0_high = _update_head(
            q0_low,
            q0_high,
            k_low,
            k_high,
            v_low,
            v_high,
            maximum0,
            denom0,
            acc0_low,
            acc0_high,
            lane,
            valid,
            SCALE,
            LAYOUT,
        )
        maximum1, denom1, acc1_low, acc1_high = _update_head(
            q1_low,
            q1_high,
            k_low,
            k_high,
            v_low,
            v_high,
            maximum1,
            denom1,
            acc1_low,
            acc1_high,
            lane,
            valid,
            SCALE,
            LAYOUT,
        )
    out_offset = (row * HEADS + head * 2) * DIM + lane
    _merge_prefix(
        maximum0,
        denom0,
        acc0_low,
        acc0_high,
        PREFIX_OUT,
        PREFIX_LSE + head * 2 * ROWS + row,
        OUT,
        out_offset,
        shared,
    )
    _merge_prefix(
        maximum1,
        denom1,
        acc1_low,
        acc1_high,
        PREFIX_OUT,
        PREFIX_LSE + (head * 2 + 1) * ROWS + row,
        OUT,
        out_offset + DIM,
        shared,
    )
