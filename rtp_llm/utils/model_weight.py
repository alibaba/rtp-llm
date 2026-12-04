import logging
import math
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import torch

from rtp_llm.utils.util import check_with_info


def get_pad_size(size: int, align_size: int) -> int:
    """Calculate padding size to align to align_size."""
    return (align_size - (size % align_size)) % align_size


def w_half1_t(ts: List[torch.Tensor], inter_size: int):
    return ts[0][:inter_size, ...].T.contiguous()


def w_half2_t(ts: List[torch.Tensor], inter_size: int):
    return ts[0][inter_size:, ...].T.contiguous()


def w_half1(ts: List[torch.Tensor], inter_size: int):
    return ts[0][:inter_size, ...].contiguous()


def w_half2(ts: List[torch.Tensor], inter_size: int):
    return ts[0][inter_size:, ...].contiguous()


def max_scalar(ts: List[torch.Tensor]) -> torch.Tensor:
    if len(ts) == 1:
        return ts[0]
    stacked = torch.stack(ts)
    return torch.max(stacked)


def concat_0(ts: List[torch.Tensor]) -> torch.Tensor:
    if len(ts) == 1:
        return ts[0]
    # torch.concat() dose not support fp8 in current rocm torch version
    if ts[0].dtype in [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
    ]:
        dtype = ts[0].dtype
        out_u8 = torch.concat([x.view(torch.uint8) for x in ts], dim=0).contiguous()
        return out_u8.view(dtype)
    else:
        return torch.concat(ts, dim=0).contiguous()


def concat_1(ts: List[torch.Tensor]) -> torch.Tensor:
    if len(ts) == 1:
        return ts[0]
    # torch.concat() does not support fp8 in current rocm torch version
    if ts[0].dtype in [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
    ]:
        dtype = ts[0].dtype
        out_u8 = torch.concat([x.view(torch.uint8) for x in ts], dim=1).contiguous()
        return out_u8.view(dtype)
    return torch.concat(ts, dim=1).contiguous()


def pad(ts: List[torch.Tensor], align_size: int, dim: int):
    """Pad tensor to align_size along the specified dimension.

    Args:
        ts: List containing the tensor to pad
        align_size: Alignment size for padding (0 means no padding needed)
        dim: Dimension to pad (0 or 1)
    """
    if align_size == 0:
        return ts[0].contiguous()

    # Calculate padding size based on tensor shape and align_size
    size_to_align = ts[0].shape[dim]
    pad_size = get_pad_size(size_to_align, align_size)

    logging.debug(
        "align_size: %s, size_to_align: %s, pad_size: %s, dim: %s",
        align_size,
        size_to_align,
        pad_size,
        dim,
    )

    if pad_size == 0:
        return ts[0].contiguous()

    if dim == 0:
        pad_shape = [pad_size, ts[0].shape[1]]
    elif dim == 1:
        pad_shape = [ts[0].shape[0], pad_size]
    else:
        raise Exception("unknown padding dim: " + str(dim))

    z = torch.zeros(pad_shape, device=ts[0].device).to(ts[0].dtype)
    if ts[0].dtype == torch.float8_e8m0fnu:
        return torch.cat((ts[0].view(torch.uint8), z.view(torch.uint8)), dim).view(
            ts[0].dtype
        )
    return torch.cat((ts[0], z), dim).to(ts[0].device).contiguous()


def transpose_pad(ts: List[torch.Tensor], align_size: int, dim: int):
    """Pad tensor to align_size along the specified dimension, then transpose.

    Args:
        ts: List containing the tensor to pad
        align_size: Alignment size for padding (0 means no padding needed)
        dim: Dimension to pad (0 or 1)
    """
    if align_size == 0:
        return ts[0].T.contiguous()

    # Calculate padding size based on tensor shape and align_size
    size_to_align = ts[0].shape[dim]
    pad_size = get_pad_size(size_to_align, align_size)

    if pad_size == 0:
        return ts[0].T.contiguous()

    if dim == 0:
        pad_shape = [pad_size, ts[0].shape[1]]
    elif dim == 1:
        pad_shape = [ts[0].shape[0], pad_size]
    else:
        raise Exception("unknown padding dim: " + str(dim))

    z = torch.zeros(pad_shape, device=ts[0].device).to(ts[0].dtype)
    return torch.cat((ts[0], z), dim).T.to(ts[0].device).contiguous()


def b_half_merge(ts: List[torch.Tensor]):
    n_ts_1 = []
    n_ts_2 = []
    for t in ts:
        t_a = t.chunk(2, dim=-1)
        n_ts_1.append(t_a[0].cuda())
        n_ts_2.append(t_a[1].cuda())
    return concat_0([concat_0(n_ts_1), concat_0(n_ts_2)])


def zeros(ts: List[torch.Tensor], shape: List[int]) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.half).contiguous()


def ones(ts: List[torch.Tensor], shape: List[int] = [1]) -> torch.Tensor:
    return torch.ones(shape, dtype=torch.half).contiguous()


def transpose(ts: List[torch.Tensor]) -> torch.Tensor:
    return ts[0].t().contiguous()


def identity(ts: List[torch.Tensor], allow_empty: bool = False) -> torch.Tensor:
    if len(ts) == 0:
        if allow_empty:
            return None
        else:
            raise Exception("ts is empty")
    return ts[0].contiguous()


def multipy_identity(ts: List[torch.Tensor], scale: float) -> torch.Tensor:
    t = identity(ts)
    return t * scale


def div(ts: List[torch.Tensor], allow_empty: bool = False) -> torch.Tensor:
    if len(ts) == 0:
        if allow_empty:
            return None
        else:
            raise Exception("ts is empty")
    return (1.0 / ts[0]).to(torch.float32).contiguous()


def get_tensor_reciprocal(ts: List[torch.Tensor]) -> torch.Tensor:
    return 1.0 / ts[0].reshape(-1)


def get_tensor_from_scalar(ts: List[torch.Tensor]) -> torch.Tensor:
    return ts[0].reshape(-1)


def get_list_tensor_reciprocal(ts: List[torch.Tensor]) -> torch.Tensor:
    for i in range(len(ts)):
        if (ts[i] == 0).any():
            raise ValueError(
                f"Tensor at index {i} contains zero elements, causing division by zero."
            )
        ts[i] = 1.0 / ts[i].reshape(-1)
    return concat_0(ts)


def get_list_tensor_from_scalar(ts: List[torch.Tensor]) -> torch.Tensor:
    for i in range(len(ts)):
        ts[i] = ts[i].reshape(-1)
    return concat_0(ts)


def tolerate_failed(
    ts: List[torch.Tensor], origin_func: Callable[[List[torch.Tensor]], torch.Tensor]
) -> torch.Tensor:
    try:
        return origin_func(ts)
    except Exception:
        return None


def choose_available(
    ts: List[Optional[torch.Tensor]],
    origin_func_list: List[Callable[[List[torch.Tensor]], torch.Tensor]],
) -> torch.Tensor:
    for t, func in zip(ts, origin_func_list):
        if t is not None and len(ts) > 0:
            return func([t])
    raise ValueError("all tensor is empty, but not allow empty")


def shift_one(ts: List[torch.Tensor], allow_empty: bool = False) -> torch.Tensor:
    if len(ts) == 0 and allow_empty:
        return None
    return (ts[0] + 1.0).contiguous()


def sp_0(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    return torch.split(t, t.shape[0] // tp, dim=0)[tp_rank]


def ffn_sp_0(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    ffn_tp_rank: int,
    ffn_tp_size: int,
    **kwargs: Any,
) -> torch.Tensor:
    return torch.split(t, t.shape[0] // ffn_tp_size, dim=0)[ffn_tp_rank]


def sp_1(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    return torch.split(t, t.shape[1] // tp, dim=1)[tp_rank]


def sp_neg1(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    if t.shape[-1] % tp != 0:
        raise ValueError(
            f"tensor split error: the last dimension size {t.shape[-1]} is not divisible by tp size: {tp}"
        )
    return torch.split(t, t.shape[-1] // tp, dim=-1)[tp_rank]


def ffn_sp_neg1(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    ffn_tp_rank: int,
    ffn_tp_size: int,
    **kwargs: Any,
) -> torch.Tensor:
    return torch.split(t, t.shape[-1] // ffn_tp_size, dim=-1)[ffn_tp_rank]


def sp_neg1_part_by_head(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    head_num: int,
    size_per_head: int,
    **kwargs: Any,
) -> torch.Tensor:
    t_0 = torch.split(
        t[:, : head_num * size_per_head], head_num * size_per_head // tp, dim=-1
    )[tp_rank]
    t_1 = t[:, head_num * size_per_head :]
    return torch.concat([t_0, t_1], dim=-1)


def sp_id(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    return t


def sp_moe_neg1(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    moe_pure_tp_mode: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    if moe_pure_tp_mode:
        return t.split(t.shape[-1] // tp, dim=-1)[tp_rank]
    else:
        return t


def sp_moe_w1(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    moe_pure_tp_mode: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    # [expert_num, 2*n, k] where dim=1 is gate+up concatenated
    if moe_pure_tp_mode:
        t1 = t.reshape([t.shape[0], 2, -1, t.shape[-1]])
        t2 = torch.split(t1, t1.shape[2] // tp, dim=2)[tp_rank]
        t2 = t2.reshape([t2.shape[0], -1, t2.shape[-1]])
        return t2
    else:
        return t


def stack_(ts: List[torch.Tensor]):
    return stack_0(ts)


def transpose_stack(ts: List[torch.Tensor]):
    return stack_0(ts).transpose(-1, -2).contiguous()


def stack_pad(ts: List[torch.Tensor], moe_align_size: int, dim: int):
    """Stack tensors and pad to moe_align_size along the specified dimension.

    Args:
        ts: List of tensors to stack
        moe_align_size: Alignment size for MoE padding
        dim: Dimension to pad (1 or 2 after stacking)
    """
    t = torch.stack(ts, dim=0)

    # Calculate padding size based on stacked tensor shape and moe_align_size
    if dim == 1:
        size_to_align = t.shape[1]
    elif dim == 2:
        size_to_align = t.shape[2]
    else:
        raise Exception("moe unknown padding dim: " + str(dim))

    pad_size = get_pad_size(size_to_align, moe_align_size)

    if pad_size == 0:
        return t

    if dim == 1:
        pad_shape = [t.shape[0], pad_size, t.shape[2]]
    elif dim == 2:
        pad_shape = [t.shape[0], t.shape[1], pad_size]

    z = torch.zeros(pad_shape, device=t.device).half()
    return torch.concat([t, z], dim)


def stack_moe_w1_pad(ts: List[torch.Tensor], moe_align_size: int, dim: int):
    """Stack MoE w1/w3 (gate/up) tensors and pad to moe_align_size.

    Args:
        ts: List of tensors (first half are gate weights, second half are up weights)
        moe_align_size: Alignment size for MoE padding
        dim: Dimension to pad (1 after stacking)
    """
    gate_ = ts[: len(ts) // 2]
    up_ = ts[len(ts) // 2 :]
    w1 = torch.stack(gate_, dim=0)
    w3 = torch.stack(up_, dim=0)

    if dim != 1:
        raise Exception("moe unknown padding dim: " + str(dim))

    # Calculate padding size based on stacked tensor shape and moe_align_size
    size_to_align = w1.shape[1]
    pad_size = get_pad_size(size_to_align, moe_align_size)

    if pad_size > 0:
        pad_shape = [w1.shape[0], pad_size, w1.shape[2]]
        z = torch.zeros(pad_shape, device=w1.device).half()
        w1 = torch.cat((w1, z), dim=1)
        w3 = torch.cat((w3, z), dim=1)
    x = torch.concat([w1, w3], dim=1)
    return x


def stack_0(ts: List[torch.Tensor]) -> torch.Tensor:
    if len(ts) == 1:
        return ts[0].unsqueeze(0)
    # torch.stack() does not support fp8 in current rocm torch version
    if ts[0].dtype in [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
    ]:
        dtype = ts[0].dtype
        out_u8 = torch.concat(
            [x.view(torch.uint8).unsqueeze(0) for x in ts], dim=0
        ).contiguous()
        return out_u8.view(dtype)
    else:
        return torch.stack(ts, dim=0).contiguous()


def stack_moe_w1(ts: List[torch.Tensor]):
    gate = ts[: len(ts) // 2]
    up = ts[len(ts) // 2 :]
    # Stack all gate and up weights first (2 big ops), then concat along dim=1 (1 op)
    # Instead of 512x concat_0 + 1x stack_0
    gate_stacked = stack_0(gate)  # [experts, intermediate, hidden]
    up_stacked = stack_0(up)  # [experts, intermediate, hidden]
    x = concat_1([gate_stacked, up_stacked])  # [experts, 2*intermediate, hidden]
    return x


def stack_moe_w1_s2(ts: List[torch.Tensor]):
    gate = ts[: len(ts) // 2]
    up = ts[len(ts) // 2 :]
    ws = []
    for w1, w3 in zip(gate, up):
        ws.append(max_scalar([w1, w3]))
    x = stack_0(ws)
    return x


def get_sp_tensor(
    t: torch.Tensor,
    head_num: int,
    head_num_kv: int,
    size_per_head: int,
    tp: int,
    tp_rank: int,
    **kwargs,
):
    t = t.reshape([-1, (head_num + head_num_kv * 2) * size_per_head])
    q_hidden = head_num * size_per_head
    kv_hidden = head_num_kv * size_per_head
    if len(t.shape) == 1:
        t = t.unsqueeze(0)
    qs = sp_neg1(t[:, :q_hidden], tp, tp_rank)

    _kv_tp = math.gcd(head_num_kv, tp)
    _kv_rank = tp_rank // (tp // _kv_tp)
    ks = sp_neg1(t[:, q_hidden : q_hidden + kv_hidden], _kv_tp, _kv_rank)
    vs = sp_neg1(t[:, q_hidden + kv_hidden :], _kv_tp, _kv_rank)
    return torch.concat([qs, ks, vs], dim=1).contiguous()


# MHA layout: [D, head*size_per_head, head*size_per_head, head*size_per_head] == [D, 3, D] (sp_neg)
# MQA layout: [D, head*size_per_head, kv_head*size_per_head, kv_head*size_per_head] (sp_head)
def sp_head(
    t: torch.Tensor,
    hidden_size: int,
    head_num: int,
    head_num_kv: int,
    size_per_head: int,
    bits: int,
    **kwargs: Any,
) -> torch.Tensor:
    # quant
    if len(t.shape) == 2 and t.dtype == torch.int32:
        nums = 32 // bits
        # awq
        if (
            t.shape[0] == hidden_size
            and t.shape[1] == ((head_num + head_num_kv * 2) * size_per_head) // nums
        ):
            size_per_head = size_per_head // nums
    return get_sp_tensor(
        t,
        head_num=head_num,
        head_num_kv=head_num_kv,
        size_per_head=size_per_head,
        **kwargs,
    )


def sp_head_s(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return get_sp_tensor(t, **kwargs)


def sp_head_z(
    t: torch.Tensor, size_per_head: int, bits: int, **kwargs: Any
) -> torch.Tensor:
    size_per_head = size_per_head // (32 // bits)
    z = get_sp_tensor(t, size_per_head=size_per_head, **kwargs)
    return z


def sp_head_b(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return get_sp_tensor(t, **kwargs)


def sp_head_qk_norm(
    t: torch.Tensor, tp, tp_rank, head_num, head_num_kv, size_per_head, **kwargs: Any
) -> torch.Tensor:
    q_hidden = head_num * size_per_head
    t = t.reshape(1, -1)
    qs = sp_neg1(t[:, :q_hidden], tp, tp_rank)

    _kv_tp = math.gcd(head_num_kv, tp)
    _kv_rank = tp_rank // (tp // _kv_tp)
    ks = sp_neg1(t[:, q_hidden:], _kv_tp, _kv_rank)
    return torch.concat([qs, ks], dim=1).contiguous()


def sp_head_lora(t: torch.Tensor, hidden_size, **kwargs: Any) -> torch.Tensor:
    hidden_size = t.shape[0]
    return get_sp_tensor(t, hidden_size=hidden_size, **kwargs)


def sp_head_gemm_a8(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return get_sp_tensor(t.reshape([t.shape[0], -1]).T, **kwargs).T


def get_sp_tensor_blocked(
    t: torch.Tensor,
    head_num: int,
    head_num_kv: int,
    size_per_head: int,
    tp: int,
    tp_rank: int,
    **kwargs,
):
    block_size = 128
    check_with_info(
        (head_num + head_num_kv * 2) * size_per_head % block_size == 0,
        "illegal head_num or size_per_head",
    )
    t = t.reshape([-1, (head_num + head_num_kv * 2) * size_per_head // block_size])
    q_hidden = head_num * size_per_head // block_size
    kv_hidden = head_num_kv * size_per_head // block_size
    if len(t.shape) == 1:
        t = t.unsqueeze(0)

    qs = sp_neg1(t[:, :q_hidden], tp, tp_rank)
    _kv_tp = math.gcd(head_num_kv, tp)
    _kv_rank = tp_rank // (tp // _kv_tp)
    ks = sp_neg1(t[:, q_hidden : q_hidden + kv_hidden], _kv_tp, _kv_rank)
    vs = sp_neg1(t[:, q_hidden + kv_hidden :], _kv_tp, _kv_rank)
    return concat_1([qs, ks, vs])


def sp_head_s_gemm_a8_block(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return get_sp_tensor_blocked(t.T, **kwargs).T


def sp_head_s_gemm_a8_channel(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return sp_head_s(t.T, **kwargs).T


def sp_head_s_gemm_a8(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return sp_head_s(t, **kwargs)


def sp_head_s_gemm_a4(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return sp_head_s(t.T, **kwargs).T


def sp_head_s_gemm_a4_group(t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return sp_head_s(t.T, **kwargs).T


def sp_attn_gate(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    head_num: int,
    hidden_size: int,
    size_per_head: int,
    **kwargs: Any,
):
    local_head_num = head_num // tp
    start_idx = local_head_num * tp_rank
    end_idx = local_head_num * (tp_rank + 1)
    t = t[:, start_idx * size_per_head : end_idx * size_per_head]
    return t


def trans_qkv(
    ts: List[torch.Tensor], hidden_size: int, head_num: int, size_per_head: int = -1
) -> torch.Tensor:
    if size_per_head == -1:
        size_per_head = hidden_size // head_num
    return (
        ts[0]
        .T.reshape(hidden_size, head_num, 3, size_per_head)
        .permute(0, 2, 1, 3)
        .reshape(hidden_size, 3 * head_num * size_per_head)
        .contiguous()
    )


def qkv_transpose(ts, hidden_size):
    return ts[0].reshape(hidden_size, -1)


def trans_qkv_b(
    ts: List[torch.Tensor], hidden_size: int, head_num: int
) -> torch.Tensor:
    return (
        ts[0]
        .reshape(head_num, 3, hidden_size // head_num)
        .permute(1, 0, 2)
        .reshape(3 * hidden_size)
        .contiguous()
    )


def qkv_gather(
    ts: List[torch.Tensor],
    dim0: int,
    head_num: int,
    head_num_kv: int,
    size_per_head: int = -1,
) -> torch.Tensor:
    t = ts[0].t().contiguous().reshape(dim0, -1)
    if size_per_head == -1:
        size_per_head = t.shape[1] // (head_num + head_num_kv * 2)
    new_idxs: List[int] = []
    q2kv_ratio = head_num // head_num_kv
    for q2kv_idx in range(head_num_kv):
        base_idx = (q2kv_ratio + 2) * q2kv_idx
        new_idxs.extend(list(range(base_idx, base_idx + q2kv_ratio)))
    for q2kv_idx in range(head_num_kv):
        new_idxs.append((q2kv_ratio + 2) * q2kv_idx + q2kv_ratio)
    for q2kv_idx in range(head_num_kv):
        new_idxs.append((q2kv_ratio + 2) * q2kv_idx + q2kv_ratio + 1)
    return t.reshape(dim0, head_num + head_num_kv * 2, size_per_head)[
        :, new_idxs, :
    ].reshape(dim0, -1)


def sp_0_pad8_size(row_count: int, tp: int) -> int:
    if row_count < 0:
        raise ValueError(f"row_count must be non-negative, got {row_count}")
    if tp <= 0:
        raise ValueError(f"tp must be positive, got {tp}")
    align_size = tp * 8
    return int(math.ceil(row_count / align_size) * align_size)


def sp_0_pad8(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    if t.dim() == 0:
        raise ValueError("sp_0_pad8 requires a tensor with at least one dimension")
    if tp_rank < 0 or tp_rank >= tp:
        raise ValueError(f"tp_rank must be in [0, {tp}), got {tp_rank}")

    padded_size = sp_0_pad8_size(t.shape[0], tp)
    per_slice_size = padded_size // tp
    slice_start = tp_rank * per_slice_size
    available_rows = max(0, min(per_slice_size, t.shape[0] - slice_start))
    shard = t.narrow(0, min(slice_start, t.shape[0]), available_rows)
    pad_size = per_slice_size - available_rows
    if pad_size:
        pad_shape = list(t.shape)
        pad_shape[0] = pad_size
        shard = torch.concat([shard, t.new_zeros(pad_shape)], dim=0)

    return shard


def merge_qkv_hf(ts: List[torch.Tensor]):
    q, k, v = ts
    qkv_weight = torch.concat([q.T, k.T, v.T], dim=1).contiguous()
    return qkv_weight


def merge_qkv_transpose_concat0(ts: List[torch.Tensor]):
    q, k, v = ts
    qkv_weight = torch.concat([q.T, k.T, v.T], dim=0).contiguous()
    return qkv_weight


def merge_qkv_b(ts: List[torch.Tensor]):
    q, k, v = ts
    qkv_b = torch.concat([q, k, v], dim=0).contiguous()
    return qkv_b


def trans_lora_qkv(ts: List[torch.Tensor], head_num: int, head_size: int):
    split = 3
    r = ts[0].shape[1]
    return (
        ts[0]
        .T.reshape(r, head_num, split, head_size)
        .permute(0, 2, 1, 3)
        .reshape(r, split, head_num * head_size)
        .contiguous()
    )


def merge_qkv_lora_A(
    ts: List[torch.Tensor],
    allow_empty=False,
    hidden_size: int = None,
    head_num: int = None,
    head_num_kv: int = None,
    size_per_head: int = -1,
):
    q, k, v = ts
    rank = -1
    if q is not None:
        rank = int(q.numel() // hidden_size)
    elif k is not None:
        rank = int(k.numel() // hidden_size)
    else:
        rank = int(v.numel() // hidden_size)
    logging.debug("merge_qkv_lora_A rank %d", rank)
    if allow_empty:
        if q is None:
            q = torch.zeros(rank, hidden_size)
            logging.info("lora_B  is empty, use zeros instead")
        if k is None:
            k = torch.zeros(rank, hidden_size)
            logging.info("lora_B  is empty, use zeros instead")
        if v is None:
            v = torch.zeros(rank, hidden_size)
            logging.info("lora_B  is empty, use zeros instead")

    try:
        qkv_weight = torch.concat([q.T, k.T, v.T], dim=1).contiguous()
        return qkv_weight
    except:
        raise Exception(
            f"merge_qkv_lora_A failed: q shape {q.shape}, k shape {k.shape}, v shape {v.shape}"
        )


def merge_qkv_lora_B(
    ts: List[torch.Tensor],
    allow_empty=False,
    hidden_size: int = None,
    head_num: int = None,
    head_num_kv: int = None,
    size_per_head: int = -1,
):
    q, k, v = ts
    if q is not None:
        rank = int(q.numel() // (head_num * size_per_head))
    elif k is not None:
        rank = int(k.numel() // (head_num_kv * size_per_head))
    else:
        rank = int(v.numel() // (head_num_kv * size_per_head))
    logging.debug("merge_qkv_lora_B rank %d", rank)

    if allow_empty:
        if q is None:
            q = torch.zeros(head_num * size_per_head, rank)
        if k is None:
            k = torch.zeros(head_num_kv * size_per_head, rank)
        if v is None:
            v = torch.zeros(head_num_kv * size_per_head, rank)
    t_q = torch.zeros_like(q)
    t_k = torch.zeros_like(k)
    t_v = torch.zeros_like(v)

    return torch.cat(
        (
            torch.cat((q, t_q, t_q), dim=1),
            torch.cat((t_k, k, t_k), dim=1),
            torch.cat((t_v, t_v, v), dim=1),
        )
    ).T.contiguous()


def merge_te_qkv(ts: List[torch.Tensor]):
    q, k, v = ts
    qkv_weight = torch.concat([q, k, v], dim=0).contiguous()
    return qkv_weight


def merge_block_scale(ts: List[torch.Tensor]):
    check_with_info(len(ts) == 3, "qkv scale should have 3 tensors")
    out_scale = torch.concat(ts, dim=0).contiguous()
    return out_scale


# from [torch.Size(1), torch.Size(1), torch.Size(1)] to torch.Size(3 * hidden_size)
def expand_scale(ts: List[torch.Tensor], hidden_size: int):
    new_ts: List[torch.Tensor] = []
    for t in ts:
        tmp_t = t.reshape(-1)
        if tmp_t.shape == torch.Size([1]):
            new_ts.append(tmp_t.expand(hidden_size))
        elif tmp_t.shape == torch.Size([hidden_size]):
            new_ts.append(tmp_t)
        else:
            raise Exception(f"unknown scale shape: {t.shape}")
    return torch.concat(new_ts, dim=-1)


# mla function


def yarn_get_mscale(scale: float = 1, mscale: float = 1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def kv_split(
    ts: List[torch.Tensor],
    kv_lora_rank: int,
    nope_head_dim: int,
    v_head_dim: int,
    idx: int,
):
    res_list = (
        ts[0]
        .reshape(-1, nope_head_dim + v_head_dim, kv_lora_rank)
        .split([nope_head_dim, v_head_dim], dim=1)
    )
    res = res_list[idx]
    res = res.reshape(-1, kv_lora_rank)
    # [head_num*head_dim, lora_rank]
    return res.contiguous()


def kv_split1(
    ts: List[torch.Tensor], kv_lora_rank: int, nope_head_dim: int, v_head_dim: int
) -> torch.Tensor:
    k, _ = (
        ts[0]
        .transpose(0, 1)
        .reshape(kv_lora_rank, -1, nope_head_dim + v_head_dim)
        .split([nope_head_dim, v_head_dim], dim=-1)
    )
    k = k.reshape(kv_lora_rank, -1)
    # [lora_rank, head_num * head_dim]
    return k.contiguous()


def kv_split2(
    ts: List[torch.Tensor], kv_lora_rank: int, nope_head_dim: int, v_head_dim: int
) -> torch.Tensor:
    _, v = (
        ts[0]
        .transpose(0, 1)
        .reshape(kv_lora_rank, -1, nope_head_dim + v_head_dim)
        .split([nope_head_dim, v_head_dim], dim=-1)
    )
    v = v.reshape(kv_lora_rank, -1)
    return v.contiguous()


def mla_pad(
    ts: List[torch.Tensor], head_num: int, nope_head_dim: int, rope_head_dim: int
) -> torch.Tensor:
    t = ts[0]
    t = t.reshape(-1, head_num, nope_head_dim)
    z = torch.zeros((t.shape[0], head_num, rope_head_dim), device=t.device).to(t.dtype)
    t = torch.cat([t, z], dim=-1)
    t = t.reshape(-1, head_num * (nope_head_dim + rope_head_dim))
    return t.contiguous()


def mla_pad_t(
    ts: List[torch.Tensor], head_num: int, nope_head_dim: int, rope_head_dim: int
) -> torch.Tensor:
    t = ts[0]
    t = t.reshape(-1, head_num, nope_head_dim)
    z = torch.zeros(t.shape[0], head_num, rope_head_dim, device=t.device).to(t.dtype)
    t = torch.cat([t, z], dim=-1)
    t = t.reshape(-1, head_num * (nope_head_dim + rope_head_dim))
    return t.T.contiguous()


def transpose_slice_k(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    t = ts[0]
    t = t.transpose(0, 1).view(lora_rank, head_num, nope_head_dim + v_head_dim)
    return t[:, :, :nope_head_dim].permute(1, 2, 0).contiguous()


def transpose_slice_v(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    t = ts[0]
    t = t.transpose(0, 1).view(lora_rank, head_num, nope_head_dim + v_head_dim)
    return t[:, :, nope_head_dim:].transpose(0, 1).contiguous()


def mla_pad_scale(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    rope_head_dim: int,
    group_size: int,
) -> torch.Tensor:
    t = ts[0]
    t = t.reshape(-1, head_num * nope_head_dim // group_size)
    z = torch.zeros(
        t.shape[0], head_num * rope_head_dim // group_size, device=t.device
    ).to(t.dtype)
    t = torch.cat([t, z], dim=-1)
    t = t.reshape(-1, head_num * (nope_head_dim + rope_head_dim) // group_size)
    return t.contiguous()


def concat_0_tranpose(ts: List[torch.Tensor]):
    return torch.concat(ts, dim=0).transpose(0, 1).contiguous()


# for w1 w3
def pad_w13(ts: List[torch.Tensor], align_size: int, dim: int):
    """Pad w1 and w3 tensors to align_size and concatenate them.

    Args:
        ts: List containing w1 and w3 tensors
        align_size: Alignment size for padding
        dim: Dimension to pad and concatenate
    """
    w1 = pad([ts[0]], align_size, dim)
    w3 = pad([ts[1]], align_size, dim)
    if w1.dtype in [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
    ]:
        dtype = w1.dtype
        out_u8 = torch.concat(
            [w1.view(torch.uint8), w3.view(torch.uint8)], dim=dim
        ).contiguous()
        return out_u8.view(dtype)
    else:
        return torch.concat([w1, w3], dim=dim).contiguous()


def transpose_w13(ts: List[torch.Tensor]):
    w1 = transpose([ts[0]])
    w3 = transpose([ts[1]])
    return torch.concat([w1, w3], dim=-1).contiguous()


def transpose_w13_2(ts: List[torch.Tensor]):
    w1 = transpose([ts[0]])
    w3 = transpose([ts[1]])
    return torch.concat([w1, w3], dim=0).contiguous()


def concat_w13(ts: List[torch.Tensor]):
    return torch.concat(ts, dim=-1).contiguous()


def concat_w13_2(ts: List[torch.Tensor]):
    # torch.concat() dose not support fp8 in current rocm torch version
    if ts[0].dtype in [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ]:
        dtype = ts[0].dtype
        out_u8 = torch.concat([x.view(torch.uint8) for x in ts], dim=0).contiguous()
        return out_u8.view(dtype)
    else:
        return torch.concat(ts, dim=0).contiguous()


def ffn_sp_neg1_w13(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    ffn_tp_rank: int,
    ffn_tp_size: int,
    **kwargs: Any,
) -> torch.Tensor:
    w1, w3 = torch.chunk(t, 2, dim=-1)
    w1 = ffn_sp_neg1(
        w1, tp, tp_rank, ep, ep_rank, dp, dp_rank, ffn_tp_rank, ffn_tp_size, **kwargs
    )
    w3 = ffn_sp_neg1(
        w3, tp, tp_rank, ep, ep_rank, dp, dp_rank, ffn_tp_rank, ffn_tp_size, **kwargs
    )
    return concat_w13([w1, w3])


def ffn_sp_0_w13(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    ffn_tp_rank: int,
    ffn_tp_size: int,
    **kwargs: Any,
) -> torch.Tensor:
    w1, w3 = torch.chunk(t, 2, dim=-1)
    w1 = ffn_sp_0(
        w1, tp, tp_rank, ep, ep_rank, dp, dp_rank, ffn_tp_rank, ffn_tp_size, **kwargs
    )
    w3 = ffn_sp_0(
        w3, tp, tp_rank, ep, ep_rank, dp, dp_rank, ffn_tp_rank, ffn_tp_size, **kwargs
    )
    return concat_w13([w1, w3])


def sp_0_w13(
    t: torch.Tensor,
    tp: int,
    tp_rank: int,
    ep: int,
    ep_rank: int,
    dp: int,
    dp_rank: int,
    ffn_tp_rank: int,
    ffn_tp_size: int,
    **kwargs: Any,
) -> torch.Tensor:
    w1, w3 = torch.chunk(t, 2, dim=0)
    w1 = sp_0(w1, ffn_tp_size, ffn_tp_rank, **kwargs)
    w3 = sp_0(w3, ffn_tp_size, ffn_tp_rank, **kwargs)
    return concat_0([w1, w3])


def convert_gate_up_proj_(ts: List[torch.Tensor]) -> torch.Tensor:
    tensor = identity(ts)
    tensor = tensor.permute(0, 2, 1).contiguous()  # (experts, 1536, hidden)
    split_size = tensor.shape[1] // 2
    gate, up = torch.split(tensor, split_size, dim=1)
    return torch.cat([up, gate], dim=1)


# List[gate_up, hidden] -> [Expert, up_gate, hidden]
def transpose_stack_moe_w1(ts: List[torch.Tensor]) -> torch.Tensor:
    stacked_tensor = torch.stack(ts, dim=0)
    gate_up_dim = stacked_tensor.shape[1] // 2
    return torch.cat(
        [stacked_tensor[:, gate_up_dim:, :], stacked_tensor[:, :gate_up_dim, :]], dim=1
    )


def convert_down_proj_(ts: List[torch.Tensor]) -> torch.Tensor:
    tensor = identity(ts)
    return tensor.permute(0, 2, 1).contiguous()


def split_slopes_tp(slopes: torch.Tensor, head_num: int, tp: int, tp_rank: int):
    local_head_num = 1 if head_num == 1 else head_num // tp
    start_pos = local_head_num * tp_rank
    return slopes[start_pos : start_pos + local_head_num]


def get_slopes(n: int) -> List[float]:
    def get_slopes_power_of_2(n: int) -> List[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio**i for i in range(n)]

    if math.log2(n).is_integer():
        return get_slopes_power_of_2(n)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n))

        return (
            get_slopes_power_of_2(closest_power_of_2)
            + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
        )


def slopes(ts: List[torch.Tensor], n: int):
    slopes = torch.Tensor(get_slopes(n))
    return slopes


def merge_qkvz_transpose_reorder(
    ts: List[torch.Tensor],
):
    """Merge and reorder qkv and z tensors for Qwen3.5Moe.

    Merges qkv (shape: [token, head_num_k * dim_q + head_num_k * dim_k + head_num_v * dim_v])
    and z (shape: [token, head_num_v, dim_v * group_v]) into a single transposed tensor.
    """
    qkv = ts[0]
    z = ts[1]
    return torch.cat([qkv, z], dim=0).T


def merge_ba_transpose_reorder(
    ts: List[torch.Tensor],
):
    """Merge and reorder b and a tensors, then transpose."""
    b = ts[0]
    a = ts[1]
    return torch.cat([b, a], dim=0).T


def split_q_gate(ts: List[torch.Tensor], head_num: int, head_dim: int, part: int):
    """Split q_gate tensor into q or gate part.

    This function is used for both weight and scale (if fp8_per_block).
    For weight, new_head_dim is head_dim; for scale, it's head_dim / block_size.
    """
    dim0, dim1 = ts[0].shape
    assert (
        dim0 % (head_num * 2) == 0
    ), f"dim0 % (head_num * 2) != 0, dim0: {dim0}, head_num: {head_num}, head_dim: {head_dim}, dim1: {dim1}"
    new_head_dim = dim0 // (head_num * 2)
    t = ts[0].reshape(head_num, 2, new_head_dim, dim1)
    if part == 0:
        return t[:, 0, :, :].reshape(-1, dim1)
    else:
        return t[:, 1, :, :].reshape(-1, dim1)


def plus_one(ts: List[torch.Tensor]):
    """Add one to the tensor. Qwen3Next uses gemma_rms_norm."""
    return ts[0] + 1


class W:
    # global
    embedding = "embedding"
    lm_head = "lm_head"
    lm_head_s = "lm_head.weight_only_quant_scale"
    lm_head_b = "lm_head_b"
    prefix_w = "transformer.prefix_encoder.embedding.weight"
    pre_decoder_ln_gamma = "pre_decoder_layernorm.gamma"
    pre_decoder_ln_beta = "pre_decoder_layernorm.bias"
    positional_embedding = "position_encoding.weight"
    token_type_embedding = "token_type_embedding.weight"
    final_ln_gamma = "final_layernorm.gamma"
    final_ln_beta = "final_layernorm.beta"

    # mtp
    multi_tokens_predict_enorm = "multi_tokens_predict_enorm.weight"
    multi_tokens_predict_hnorm = "multi_tokens_predict_hnorm.weight"
    multi_tokens_predict_eh_proj = "multi_tokens_predict_eh_proj.weight"
    multi_tokens_predict_final_ln_gamma = "multi_tokens_predict_final_layernorm.gamma"
    multi_tokens_predict_final_ln_beta = "multi_tokens_predict_final_layernorm.beta"
    multi_tokens_predict_d2t_map = "multi_tokens_predict_d2t_map"
    multi_tokens_predict_t2d_map = "multi_tokens_predict_t2d_map"

    # eagle3
    eagle3_fc_proj = "eagle3_fc.weight"
    eagle3_fc_norm_gamma = "eagle3_fc.gamma"
    eagle3_input_norm_gamma = "eagle3_input.gamma"

    # attn
    pre_ln_gamma = "pre_layernorm_weights.gamma"
    pre_ln_beta = "pre_layernorm_weights.beta"
    pre_attn_ln_gamma = "pre_attn_layernorm_weights.gamma"
    pre_attn_ln_beta = "pre_attn_layernorm_weights.beta"
    attn_qkv_w = "self_attention_weights.query_weight.kernel"
    attn_qkv_b = "self_attention_weights.query_weight.bias"
    attn_ln_gamma = "self_attention_weights.attention_layernorm.gamma"
    attn_ln_beta = "self_attention_weights.attention_layernorm.beta"
    qk_ln_gamma = "self_attention_weights.qk_layernorm.gamma"
    attn_o_w = "self_attention_weights.attention_output_weight.kernel"
    attn_o_b = "self_attention_weights.attention_output_weight.bias"
    post_ln_gamma = "post_layernorm_weights.gamma"
    post_ln_beta = "post_layernorm_weights.beta"
    linear_bias_slopes = "linear_bias_slopes"
    attn_gate_w = "self_attention_weights.gate.weight"
    attn_gate_s = "self_attention_weights.gate.scale"

    # linear_attn_weights
    linear_attn_qkvz_w = "linear_attn.in_proj_qkvz.weight"
    linear_attn_qkvz_s = "linear_attn.in_proj_qkvz.scale"
    linear_attn_ba_w = "linear_attn.in_proj_ba.weight"
    linear_attn_norm_w = "linear_attn.norm.weight"
    linear_attn_dt_b = "linear_attn.dt_bias"
    linear_attn_conv1d_w = "linear_attn.conv1d.weight"
    linear_attn_alog = "linear_attn.A_log"
    linear_attn_out_w = "linear_attn.out_proj.weight"
    linear_attn_out_s = "linear_attn.out_proj.scale"

    # KDA (Kimi Delta Attention) specific weights
    linear_attn_qkv_w = "linear_attn.in_proj_qkv.weight"
    # b_proj: [hidden] -> [num_heads], beta gate
    linear_attn_b_w = "linear_attn.b_proj.weight"
    # LoRA forget gate: f_a_proj [hidden -> lora_rank], f_b_proj [lora_rank -> num_heads*head_dim]
    linear_attn_f_a_w = "linear_attn.f_a_proj.weight"
    linear_attn_f_b_w = "linear_attn.f_b_proj.weight"
    # LoRA output gate: g_a_proj [hidden -> lora_rank], g_b_proj [lora_rank -> num_heads*head_dim]
    linear_attn_g_a_w = "linear_attn.g_a_proj.weight"
    linear_attn_g_b_w = "linear_attn.g_b_proj.weight"
    # KDA-specific dt_bias: shape [num_heads * head_dim] (per-dim vector)
    linear_attn_dt_b_kda = "linear_attn.dt_bias_kda"

    # jina_bert
    q_ln_gamma = "self_attention_weights.q_layernorm.gamma"
    q_ln_beta = "self_attention_weights.q_layernorm.beta"
    k_ln_gamma = "self_attention_weights.k_layernorm.gamma"
    k_ln_beta = "self_attention_weights.k_layernorm.beta"

    post_ln_2_gamma = "post_layernorm_weights_2.gamma"
    post_ln_2_beta = "post_layernorm_weights_2.beta"

    # mla
    mla_fusedqkrope_w = "self_attention_weights.mla.fusedqkrope.kernel"
    mla_fusedqkrope_no_lora_w = "self_attention_weights.mla.fusedqkrope_no_lora.kernel"
    mla_q_b_w = "self_attention_weights.mla.query_b_weight.kernel"
    mla_kv_b_w = "self_attention_weights.mla.kv_b_weight.kernel"
    mla_q_a_ln_gamma = "self_attention_weights.mla.query_a_layernorm_weight.gamma"
    mla_q_a_ln_beta = "self_attention_weights.mla.query_a_layernorm_weight.beta"
    mla_kv_a_ln_gamma = "self_attention_weights.mla.key_value_a_layernorm_weight.gamma"
    mla_kv_a_ln_beta = "self_attention_weights.mla.key_value_a_layernorm_weight.beta"

    mla_fusedqkrope_s = "self_attention_weights.mla.fusedqkrope.weight_only_quant_scale"
    mla_fusedqkrope_no_lora_s = (
        "self_attention_weights.mla.fusedqkrope_no_lora.weight_only_quant_scale"
    )
    mla_q_b_s = "self_attention_weights.mla.query_b_weight.weight_only_quant_scale"
    mla_kv_b_s = "self_attention_weights.mla.kv_b_weight.weight_only_quant_scale"

    # mla + absorb
    mla_kc = "self_attention_weights.mla.kc.kernel"
    mla_vc = "self_attention_weights.mla.vc.kernel"

    mla_kc_s = "self_attention_weights.mla.kc.weight_only_quant_scale"
    mla_vc_s = "self_attention_weights.mla.vc.weight_only_quant_scale"

    # ffn
    ffn = "__ffn_weights__"
    ffn_w1 = "ffn_weights.intermediate_weight.kernel"
    ffn_b1 = "ffn_weights.intermediate_weight.bias"
    ffn_w3 = "ffn_weights.intermediate_weight3.kernel"
    ffn_b3 = "ffn_weights.intermediate_weight3.bias"
    ffn_w13 = "ffn_weights.intermediate_weight13.kernel"
    ffn_b13 = "ffn_weights.intermediate_weight13.bias"
    ffn_ln_gamma = "ffn_weights.dense_layernorm.gamma"
    ffn_ln_beta = "ffn_weights.dense_layernorm.beta"
    ffn_w2 = "ffn_weights.intermediate_weight2.kernel"
    ffn_b2 = "ffn_weights.intermediate_weight2.bias"
    post_ffn_ln_gamma = "post_ffn_layernorm_weights.gamma"
    post_ffn_ln_beta = "post_ffn_layernorm_weights.beta"

    # partial moe
    moe = "__moe_weights__"
    shared_expert_gate = "ffn_weights.shared_expert_gate.kernel"
    moe_w1 = "partial_moe_weights.intermediate_weight.kernel"
    moe_b1 = "partial_moe_weights.intermediate_weight.bias"
    moe_w2 = "partial_moe_weights.intermediate_weight2.kernel"
    moe_b2 = "partial_moe_weights.intermediate_weight2.bias"
    moe_gate = "partial_moe_weights.gate.kernel"
    moe_gate_bias = "partial_moe_weights.gate.bias"
    moe_gate_bias_vl = "partial_moe_weights.gate.bias_vl"
    moe_gate_tid2eid = "partial_moe_weights.gate.token_id_to_expert_id"

    # eplb
    log2phy = "moe_eplb.log2phy"
    logic_expert_cnt = "moe_eplb.logic_expert_cnt"

    # deepseek3 noaux_tc
    e_score_correction_b = "partial_moe_weights.e_score_correction_bias"

    # deepseek32 indexer
    mla_indexer_qb_w = "self_attention_weights.mla.indexer.wq_b.kernel"
    mla_indexer_qb_s = "self_attention_weights.mla.indexer.wq_b.weight_only_quant_scale"
    mla_indexer_k_w = "self_attention_weights.mla.indexer.wk.kernel"
    mla_indexer_k_gate_w = "self_attention_weights.mla.indexer.wk_gate.kernel"
    mla_indexer_k_s = "self_attention_weights.mla.indexer.wk.weight_only_quant_scale"
    mla_indexer_k_norm_w = "self_attention_weights.mla.indexer.k_norm.kernel"
    mla_indexer_k_norm_b = "self_attention_weights.mla.indexer.k_norm.bias"
    mla_indexer_weights_proj_w = (
        "self_attention_weights.mla.indexer.weights_proj.kernel"
    )
    # cross attn
    cross_attn_pre_ln_gamma = "cross_attention_weights_pre_layernorm.gamma"
    cross_attn_pre_ln_beta = "cross_attention_weights_pre_layernorm.beta"
    cross_attn_qkv_w = "cross_attention_weights.query_weight.weight"
    cross_attn_qkv_b = "cross_attention_weights.query_weight.bias"
    cross_attn_o_w = "cross_attention_weights.output_weight.weight"
    cross_attn_o_b = "cross_attention_weights.output_weight.bias"

    # lora
    attn_qkv_w_lora_a = "self_attention_weights.query_weight.kernel.lora_A"
    attn_qkv_w_lora_b = "self_attention_weights.query_weight.kernel.lora_B"
    attn_o_w_lora_a = "self_attention_weights.attention_output_weight.kernel.lora_A"
    attn_o_w_lora_b = "self_attention_weights.attention_output_weight.kernel.lora_B"
    ffn_w1_lora_a = "ffn_weights.intermediate_weight.kernel.lora_A"
    ffn_w1_lora_b = "ffn_weights.intermediate_weight.kernel.lora_B"
    ffn_w3_lora_a = "ffn_weights.intermediate_weight3.kernel.lora_A"
    ffn_w3_lora_b = "ffn_weights.intermediate_weight3.kernel.lora_B"
    ffn_w2_lora_a = "ffn_weights.intermediate_weight2.kernel.lora_A"
    ffn_w2_lora_b = "ffn_weights.intermediate_weight2.kernel.lora_B"

    # gptq
    attn_qkv_z = "self_attention_weights.query_weight.zero"
    attn_qkv_s = "self_attention_weights.query_weight.weight_only_quant_scale"
    attn_qkv_s2 = "self_attention_weights.query_weight.weight_scale_2"
    attn_qkv_i_s = "self_attention_weights.query_weight.input_scale"
    attn_o_z = "self_attention_weights.attention_output_weight.zero"
    attn_o_s = "self_attention_weights.attention_output_weight.weight_only_quant_scale"
    attn_o_s2 = "self_attention_weights.attention_output_weight.weight_scale_2"
    attn_o_i_s = "self_attention_weights.attention_output_weight.input_scale"
    ffn_z1 = "ffn_weights.intermediate_weight.zero"
    ffn_s1 = "ffn_weights.intermediate_weight.weight_only_quant_scale"
    ffn_w1_s2 = "ffn_weights.intermediate_weight.weight_scale_2"
    ffn_w1_i_s = "ffn_weights.intermediate_weight.input_scale"
    ffn_z3 = "ffn_weights.intermediate_weight3.zero"
    ffn_s3 = "ffn_weights.intermediate_weight3.weight_only_quant_scale"
    ffn_w3_s2 = "ffn_weights.intermediate_weight3.weight_scale_2"
    ffn_w3_i_s = "ffn_weights.intermediate_weight3.input_scale"
    ffn_z13 = "ffn_weights.intermediate_weight13.zero"
    ffn_s13 = "ffn_weights.intermediate_weight13.weight_only_quant_scale"
    ffn_act_s = "ffn_weights.intermediate_weight2.act_quant_scale"  # gpt_xx model awq quant act need div scales
    ffn_w13_s2 = "ffn_weights.intermediate_weight13.weight_scale_2"
    ffn_w13_i_s = "ffn_weights.intermediate_weight13.input_scale"
    ffn_z2 = "ffn_weights.intermediate_weight2.zero"
    ffn_s2 = "ffn_weights.intermediate_weight2.weight_only_quant_scale"
    ffn_w2_s2 = "ffn_weights.intermediate_weight2.weight_scale_2"
    ffn_w2_i_s = "ffn_weights.intermediate_weight2.input_scale"
    moe_z1 = "partial_moe_weights.intermediate_weight.zero"
    moe_s1 = "partial_moe_weights.intermediate_weight.weight_only_quant_scale"
    moe_w1_s2 = "partial_moe_weights.intermediate_weight.weight_scale_2"
    moe_w1_i_s = "partial_moe_weights.intermediate_weight.input_scale"
    moe_z2 = "partial_moe_weights.intermediate_weight2.zero"
    moe_s2 = "partial_moe_weights.intermediate_weight2.weight_only_quant_scale"
    moe_w2_s2 = "partial_moe_weights.intermediate_weight2.weight_scale_2"
    moe_w2_i_s = "partial_moe_weights.intermediate_weight2.input_scale"

    # sq
    attn_i_smoother = "self_attention_weights.query_weight.smoother"
    attn_o_smoother = "self_attention_weights.attention_output_weight.smoother"
    attn_o_shift = "self_attention_weights.attention_output_weight.shift"
    ffn_smoother = "ffn_weights.intermediate_weight2.smoother"

    # per tensor quant
    pre_decoder_ln_static_quant = "pre_decoder_layernorm.static_quant"
    pre_decoder_ln_static_quant_reciprocal = (
        "pre_decoder_layernorm.static_quant_reciprocal"
    )
    pre_ln_static_quant = "pre_layernorm_weights.static_quant"
    pre_ln_static_quant_reciprocal = "pre_layernorm_weights.static_quant_reciprocal"
    attention_output_static_quant = (
        "self_attention_weights.attention_output_weight.static_quant"
    )
    attention_output_static_quant_reciprocal = (
        "self_attention_weights.attention_output_weight.static_quant_reciprocal"
    )
    post_ln_static_quant = "post_layernorm_weights.static_quant"
    post_ln_static_quant_reciprocal = "post_layernorm_weights.static_quant_reciprocal"
    ffn_intermediate_weight2_static_quant = (
        "ffn_weights.intermediate_weight2.static_quant"
    )
    ffn_intermediate_weight2_static_quant_reciprocal = (
        "ffn_weights.intermediate_weight2.static_quant_reciprocal"
    )
    ffn_intermediate_weight3_static_quant = (
        "ffn_weights.intermediate_weight3.static_quant"
    )
    ffn_intermediate_weight3_static_quant_reciprocal = (
        "ffn_weights.intermediate_weight3.static_quant_reciprocal"
    )

    post_ffn_ln_static_quant = "post_ffn_layernorm_weights.static_quant"
    post_ffn_ln_static_quant_reciprocal = (
        "post_ffn_layernorm_weights.static_quant_reciprocal"
    )

    # moe per static tensor quant
    moe_w1_input_s = "moe_w1_activation.static_quant"
    moe_w1_input_sr = "moe_w1_activation.static_quant_reciprocal"
    moe_w2_input_s = "moe_w2_activation.static_quant"
    moe_w2_input_sr = "moe_w2_activation.static_quant_reciprocal"

    # rotary embedding cos sin cache
    rope_cos_sin_cache = "rotary_embedding.cos_sin_cache"

    # ---- DSv4 ----
    # Dense MQA self-attn (FP8 e4m3 + UE8M0 [N/128,K/128] block scale)
    v4_attn_norm = "v4.attn_norm.weight"
    v4_attn_q_norm = "v4.attn.q_norm.weight"
    v4_attn_kv_norm = "v4.attn.kv_norm.weight"
    v4_attn_sink = "v4.attn.attn_sink"
    v4_attn_wq_a_w = "v4.attn.wq_a.weight"
    v4_attn_wq_a_s = "v4.attn.wq_a.scale"
    v4_attn_wq_b_w = "v4.attn.wq_b.weight"
    v4_attn_wq_b_s = "v4.attn.wq_b.scale"
    v4_attn_wkv_w = "v4.attn.wkv.weight"
    v4_attn_wkv_s = "v4.attn.wkv.scale"
    v4_attn_wo_a_w = "v4.attn.wo_a.weight"
    v4_attn_wo_a_s = "v4.attn.wo_a.scale"
    v4_attn_wo_b_w = "v4.attn.wo_b.weight"
    v4_attn_wo_b_s = "v4.attn.wo_b.scale"

    # Outer compressor (CSA + HCA)
    v41_indexer_wk = "v41.indexer.wk.weight"
    v41_indexer_k_norm = "v41.indexer.k_norm.weight"
    v4_router_bias_vl = "v4.router.bias_vl"
    v4_compressor_wkv = "v4.compressor.wkv.weight"
    v4_compressor_wgate = "v4.compressor.wgate.weight"
    v4_compressor_norm = "v4.compressor.norm.weight"
    v4_compressor_ape = "v4.compressor.ape"

    # Indexer (CSA only) — outer wq_b is FP8; inner compressor is BF16/F32
    v4_indexer_wq_b_w = "v4.indexer.wq_b.weight"
    v4_indexer_wq_b_s = "v4.indexer.wq_b.scale"
    v4_indexer_weights_proj_w = "v4.indexer.weights_proj.weight"
    v4_indexer_compressor_wkv = "v4.indexer.compressor.wkv.weight"
    v4_indexer_compressor_wgate = "v4.indexer.compressor.wgate.weight"
    v4_indexer_compressor_norm = "v4.indexer.compressor.norm.weight"
    v4_indexer_compressor_ape = "v4.indexer.compressor.ape"

    # mHC residual (per-layer F32)
    v4_hc_attn_base = "v4.hc.attn_base"
    v4_hc_attn_fn = "v4.hc.attn_fn"
    v4_hc_attn_scale = "v4.hc.attn_scale"
    v4_hc_ffn_base = "v4.hc.ffn_base"
    v4_hc_ffn_fn = "v4.hc.ffn_fn"
    v4_hc_ffn_scale = "v4.hc.ffn_scale"
    # mHC residual GLOBAL F32 (lives in `weights`, not `layer_weights`)
    v4_hc_head_base = "v4.hc.head_base"
    v4_hc_head_fn = "v4.hc.head_fn"
    v4_hc_head_scale = "v4.hc.head_scale"

    # qwen4_exp gated residual (per-layer). A different mechanism from the DSv4
    # mHC above: no sinkhorn, the mix is a low-rank silu/sigmoid element-wise
    # gate, and the norm lives inside the unit instead of in the block.
    qwen4_hc_attn_norm = "qwen4.hc.attn_norm"
    qwen4_hc_attn_mix_down = "qwen4.hc.attn_mix_down"
    qwen4_hc_attn_mix_up = "qwen4.hc.attn_mix_up"
    qwen4_hc_attn_inject = "qwen4.hc.attn_inject"
    qwen4_hc_mlp_norm = "qwen4.hc.mlp_norm"
    qwen4_hc_mlp_mix_down = "qwen4.hc.mlp_mix_down"
    qwen4_hc_mlp_mix_up = "qwen4.hc.mlp_mix_up"
    qwen4_hc_mlp_inject = "qwen4.hc.mlp_inject"
    # qwen4_exp gated residual GLOBAL (lives in `weights`, not `layer_weights`).
    # The mixer is built with use_combine=False, hence no inject tensor.
    qwen4_hc_mixer_norm = "qwen4.hc.mixer_norm"
    qwen4_hc_mixer_mix_down = "qwen4.hc.mixer_mix_down"
    qwen4_hc_mixer_mix_up = "qwen4.hc.mixer_mix_up"

    # qwen4_exp MTP uses two independent hidden-size projections.  Keep these
    # distinct at runtime: the checkpoint does not contain Qwen3.5's single
    # concat projection (`mtp.fc.weight`).
    qwen4_mtp_fc_embedding_w = "qwen4.mtp.fc_embedding.weight"
    qwen4_mtp_fc_hidden_w = "qwen4.mtp.fc_hidden.weight"

    # qwen4_exp QSA indexer (per full-attention layer). No `plus_one` on the
    # layernorms -- see qwen4_exp_weight's class docstring on why every plain
    # RMSNorm in this checkpoint is stored raw.
    qwen4_indexer_qk_proj_w = "qwen4.indexer.qk_proj.weight"
    qwen4_indexer_q_ln_gamma = "qwen4.indexer.q_ln.gamma"
    qwen4_indexer_k_ln_gamma = "qwen4.indexer.k_ln.gamma"

    # qwen4_exp PLE (per PLE layer): n-gram table shards + short conv + gate
    # projections. `qwen4_ple_ngram_shards` is a descriptor namespace; the
    # rank-local loader emits one runtime tensor per checkpoint shard as
    # `qwen4.ple.ngram_shards.<global shard index>` and never stacks the table.
    qwen4_ple_conv_w = "qwen4.ple.conv.weight"
    qwen4_ple_key_proj_w = "qwen4.ple.key_proj.weight"
    qwen4_ple_value_proj_w = "qwen4.ple.value_proj.weight"
    qwen4_ple_norm_conv_gamma = "qwen4.ple.norm_conv.gamma"
    qwen4_ple_norm_key_gamma = "qwen4.ple.norm_key.gamma"
    qwen4_ple_norm_query_gamma = "qwen4.ple.norm_query.gamma"
    qwen4_ple_multipliers = "qwen4.ple.multipliers"
    qwen4_ple_ngram_offsets = "qwen4.ple.ngram_offsets"
    qwen4_ple_ngram_vocab_sizes = "qwen4.ple.ngram_vocab_sizes"
    qwen4_ple_ngram_shards = "qwen4.ple.ngram_shards"
    qwen4_ple_ngram_scale = "qwen4.ple.ngram_scale"

    # MoE (per-layer)
    v4_ffn_norm = "v4.ffn_norm.weight"
    v4_router_w = "v4.router.weight"
    v4_router_bias = "v4.router.bias"
    v4_router_tid2eid = "v4.router.tid2eid"
    v4_shared_w1_w = "v4.shared.w1.weight"
    v4_shared_w1_s = "v4.shared.w1.scale"
    v4_shared_w2_w = "v4.shared.w2.weight"
    v4_shared_w2_s = "v4.shared.w2.scale"
    v4_shared_w3_w = "v4.shared.w3.weight"
    v4_shared_w3_s = "v4.shared.w3.scale"
    v4_shared_w13_w = "v4.shared.w13.weight"
    v4_shared_w13_s = "v4.shared.w13.scale"
    # routed experts (FP4 packed int8 + UE8M0 group=32 scale, per-expert)
    v4_routed_w1_w = "v4.routed.w1.weight"
    v4_routed_w1_s = "v4.routed.w1.scale"
    v4_routed_w2_w = "v4.routed.w2.weight"
    v4_routed_w2_s = "v4.routed.w2.scale"
    v4_routed_w3_w = "v4.routed.w3.weight"
    v4_routed_w3_s = "v4.routed.w3.scale"

    # DSV4 MTP-only per-block extras. The draft block reuses the normal
    # v4_attn/v4_ffn/v4_hc/v4_router/v4_expert tags with `mtp.{i}` ckpt
    # prefixes; only these fusion and per-block head tensors are unique.
    v4_mtp_enorm = "v4.mtp.enorm.weight"
    v4_mtp_hnorm = "v4.mtp.hnorm.weight"
    v4_mtp_norm = "v4.mtp.norm.weight"
    v4_mtp_e_proj_w = "v4.mtp.e_proj.weight"
    v4_mtp_e_proj_s = "v4.mtp.e_proj.scale"
    v4_mtp_h_proj_w = "v4.mtp.h_proj.weight"
    v4_mtp_h_proj_s = "v4.mtp.h_proj.scale"
    v4_mtp_hc_head_fn = "v4.mtp.hc_head_fn"
    v4_mtp_hc_head_base = "v4.mtp.hc_head_base"
    v4_mtp_hc_head_scale = "v4.mtp.hc_head_scale"

    # DSV4 DSpARK-only globals.  The three decoder stages continue to use
    # the regular v4_* per-layer tags with ``mtp.{i}`` checkpoint prefixes.
    # These tensors form the target-feature combiner around that shared V4 backbone.
    v4_dspark_main_norm = "v4.dspark.main_norm.weight"
    v4_dspark_main_proj_w = "v4.dspark.main_proj.weight"
    v4_dspark_main_proj_s = "v4.dspark.main_proj.scale"

    # Model-agnostic DSpARK globals.
    dspark_fc_w = "dspark_fc.weight"
    dspark_hidden_norm_gamma = "dspark_hidden_norm.gamma"
    dspark_markov_w1 = "dspark_markov_w1.weight"
    dspark_markov_w2 = "dspark_markov_w2.weight"
    # V4.1 acceptance-rate predictor: [1, hidden + markov_rank]. Checkpoint BF16
    # is loaded as FP32; enabling confidence requires this checkpoint tensor.
    dspark_confidence_head = "dspark_confidence_head.weight"
    dspark_rnn_proj_w = "dspark_rnn_proj.weight"
    dspark_rnn_proj_b = "dspark_rnn_proj.bias"
    dspark_hidden_out_w = "dspark_hidden_out.weight"
    dspark_hidden_out_b = "dspark_hidden_out.bias"
    dspark_logit_softcap = "dspark_logit_softcap"
    dspark_multimax_ranges = "dspark_multimax_ranges"
    dspark_multimax_ts = "dspark_multimax_ts"

    # LongCat-2.5 dual-lane (self_attn.1 / mlps.1) and Over-Embedding globals
    lc_pre_ln1_gamma = "lc.pre_layernorm_1.gamma"
    lc_post_ln1_gamma = "lc.post_layernorm_1.gamma"
    lc_attn1_o_w = "lc.attn1.o_proj.weight"
    lc_attn1_o_s = "lc.attn1.o_proj.scale"
    lc_attn1_fusedqkrope_w = "lc.attn1.fusedqkrope.weight"
    lc_attn1_fusedqkrope_s = "lc.attn1.fusedqkrope.scale"
    lc_attn1_q_a_ln_gamma = "lc.attn1.q_a_layernorm.weight"
    lc_attn1_q_b_w = "lc.attn1.q_b_proj.weight"
    lc_attn1_q_b_s = "lc.attn1.q_b_proj.scale"
    lc_attn1_kv_a_ln_gamma = "lc.attn1.kv_a_layernorm.weight"
    lc_attn1_kv_b_w = "lc.attn1.kv_b_proj.weight"
    lc_attn1_kv_b_s = "lc.attn1.kv_b_proj.scale"
    lc_attn1_kc = "lc.attn1.kc.weight"
    lc_attn1_kc_s = "lc.attn1.kc.scale"
    lc_attn1_vc = "lc.attn1.vc.weight"
    lc_attn1_vc_s = "lc.attn1.vc.scale"
    lc_ffn1_w1 = "lc.ffn1.w1.weight"
    lc_ffn1_s1 = "lc.ffn1.w1.scale"
    lc_ffn1_w2 = "lc.ffn1.w2.weight"
    lc_ffn1_s2 = "lc.ffn1.w2.scale"
    lc_ffn1_w3 = "lc.ffn1.w3.weight"
    lc_ffn1_s3 = "lc.ffn1.w3.scale"
    lc_ffn1_w13 = "lc.ffn1.w13.weight"
    lc_ffn1_s13 = "lc.ffn1.w13.scale"
    lc_oe_embed_merged = "lc.oe_embed_merged.weight"
    lc_oe_proj_stacked = "lc.oe_proj_stacked.weight"

    # ---- Hy4-flash (hy_v4_flash) ----
    # The DeepSeek-V3 MLA core (q_a/q_b/kv_a/kv_b/o_proj, layernorms, router
    # gate + e_score_correction_bias, stacked MoE experts) reuses the generic
    # mla_*/attn_*/moe_* keys; these cover the Hy4-specific extras.
    # Per-layer attention extras: learnable sinks (F32 [heads]), sandwich norm
    # after o_proj, and the separate (un-fused) q_a / kv_a projections.
    hy4_attn_sink = "hy4.self_attention.sink"
    hy4_post_proj_norm = "hy4.self_attention.post_proj_norm"
    hy4_q_a_w = "hy4.self_attention.q_a_weight"
    hy4_kv_a_w = "hy4.self_attention.kv_a_weight"
    # Compressed Lightning indexer (indexed layers only). key_value /
    # key_gate / ape / key_norm carry an F32 contract in the checkpoint.
    hy4_indexer_wq = "hy4.self_attention.indexer.query_weight"
    hy4_indexer_head_w = "hy4.self_attention.indexer.head_weight"
    hy4_indexer_wk = "hy4.self_attention.indexer.token_key_weight"
    hy4_indexer_token_norm = "hy4.self_attention.indexer.token_key_norm"
    hy4_indexer_kv_proj = "hy4.self_attention.indexer.key_value_weight"
    hy4_indexer_kgate = "hy4.self_attention.indexer.key_gate_weight"
    hy4_indexer_key_norm = "hy4.self_attention.indexer.key_norm"
    hy4_indexer_key_norm_b = "hy4.self_attention.indexer.key_norm_bias"
    hy4_indexer_ape = "hy4.self_attention.indexer.intra_group_ape"
    # iHC hyper-connection stream params (F32 contract) + final head.
    hy4_hc_attn_fn = "hy4.hc.attn.fn"
    hy4_hc_attn_base = "hy4.hc.attn.base"
    hy4_hc_attn_scale = "hy4.hc.attn.scale"
    hy4_hc_ffn_fn = "hy4.hc.ffn.fn"
    hy4_hc_ffn_base = "hy4.hc.ffn.base"
    hy4_hc_ffn_scale = "hy4.hc.ffn.scale"
    hy4_hc_head_fn = "hy4.hc_head.fn"
    hy4_hc_head_base = "hy4.hc_head.base"
    hy4_hc_head_scale = "hy4.hc_head.scale"
    # l-MoE latent wrapper projections, shared expert, sandwich norms.
    hy4_routed_expert_down_w = "hy4.moe.routed_expert_down_weight"
    hy4_routed_expert_up_w = "hy4.moe.routed_expert_up_weight"
    hy4_shared_w1 = "hy4.moe.shared_w1_weight"
    hy4_shared_w2 = "hy4.moe.shared_w2_weight"
    hy4_shared_w3 = "hy4.moe.shared_w3_weight"
    hy4_moe_norm = "hy4.moe.combine_output_norm"
    hy4_post_fc2_norm = "hy4.ffn.post_fc2_norm"
    # BF16-in-checkpoint tensors that must NOT ride the generic per-block-FP8
    # online-quant path: kv_b is stored BF16 on every layer (REF
    # modules_to_not_convert), and layer 0 (the modules_to_not_convert
    # exception layer) keeps its q_b / o_proj / linear_gate / dense-MLP in
    # BF16 while layers >= 1 store them as e4m3 + weight_scale_inv. Layer 0
    # rides the SAME hy4 fp8-trio keys (identical split strategies); its
    # BF16 exception is expressed by the checkpoint carrying no scale
    # companions for it (weight.py declares the scales conditionally).
    hy4_kv_kc = "hy4.self_attention.mla.kc_weight"
    hy4_kv_vc = "hy4.self_attention.mla.vc_weight"
    # DFLY draft globals (model.dfly_layers.*): values match the module's
    # DflyW constants (which reference these entries). All sp_id until the
    # module-TP milestone revisits the draft split surface (same rationale
    # as the target's hy4 attention entries — invalid above TP1, unused).
    hy4_dfly_fusion_eh_proj = "hy4.dfly.mtp_fusion.eh_proj.weight"
    hy4_dfly_fusion_enorm = "hy4.dfly.mtp_fusion.enorm.weight"
    hy4_dfly_fusion_hnorm = "hy4.dfly.mtp_fusion.hnorm.weight"
    hy4_dfly_fusion_gate = "hy4.dfly.mtp_fusion.gate"
    hy4_dfly_corr_gate = "hy4.dfly.hidden_correction.gate_proj.weight"
    hy4_dfly_corr_gate_s = "hy4.dfly.hidden_correction.gate_proj.scale"
    hy4_dfly_corr_up = "hy4.dfly.hidden_correction.up_proj.weight"
    hy4_dfly_corr_up_s = "hy4.dfly.hidden_correction.up_proj.scale"
    hy4_dfly_corr_down = "hy4.dfly.hidden_correction.down_proj.weight"
    hy4_dfly_corr_down_s = "hy4.dfly.hidden_correction.down_proj.scale"
    hy4_dfly_corr_hidden_norm = "hy4.dfly.hidden_correction.hidden_norm.weight"
    hy4_dfly_corr_embed_norm = "hy4.dfly.hidden_correction.embed_norm.weight"
    hy4_dfly_conf_w = "hy4.dfly.confidence_head.proj.weight"
    hy4_dfly_conf_b = "hy4.dfly.confidence_head.proj.bias"
    # DFLY draft dense-MLP & attention block-scale companions: the draft MLP
    # (and Hy4-FP8 draft q_a / kv_a / kv_b) are FP8+scale.
    hy4_dfly_q_a_s = "hy4.dfly.self_attention.q_a_scale"
    hy4_dfly_kv_a_s = "hy4.dfly.self_attention.kv_a_scale"
    hy4_dfly_kv_b_s = "hy4.dfly.self_attention.kv_b_scale"
    hy4_dfly_dense_s1 = "hy4.dfly.mlp.gate_scale"
    hy4_dfly_dense_s2 = "hy4.dfly.mlp.down_scale"
    hy4_dfly_dense_s3 = "hy4.dfly.mlp.up_scale"
    hy4_dense_w1 = "hy4.ffn.layer0.gate_weight"
    hy4_dense_w2 = "hy4.ffn.layer0.down_weight"
    hy4_dense_w3 = "hy4.ffn.layer0.up_weight"
    # Routed experts ride the RAW fp8 path (dsv41 v4_routed precedent): the
    # generic W.moe_w1 namespace is claimed by PerBlockFp8Weight's
    # qwen-layout quant path (permute + gate/up swap on [E, 2*inter, H] —
    # scrambles the Hy4 layout and OOMs the 512-expert serial loop). The
    # kernel + scale land in mw as separate raw tensors; the model layer
    # dequantizes them into the module's W.moe_w1/W.moe_w2 entries.
    # FP8 attention trio (q_b / linear_gate / o_proj) on the hy4 namespace
    # for the same quant-dispatch escape as the experts: the generic
    # mla_q_b_w / attn_o_w / attn_gate_w names are claimed by
    # PerBlockFp8Weight, which stores its own kernel+scale artifacts under
    # the generic scale names (observed (8192, 2) int32 at smoke r8).
    # Layer 0 is the BF16 exception (no scale key in the checkpoint).
    hy4_q_a_s = "hy4.self_attention.q_a_fp8_scale"
    hy4_kv_a_s = "hy4.self_attention.kv_a_fp8_scale"
    hy4_kv_kc_s = "hy4.self_attention.mla.kc_scale"
    hy4_kv_vc_s = "hy4.self_attention.mla.vc_scale"
    hy4_q_b_w = "hy4.self_attention.query_b_fp8_weight"
    hy4_q_b_s = "hy4.self_attention.query_b_fp8_scale"
    hy4_gate_w = "hy4.self_attention.gate_fp8_weight"
    hy4_gate_s = "hy4.self_attention.gate_fp8_scale"
    hy4_o_w = "hy4.self_attention.attention_output_fp8_weight"
    hy4_o_s = "hy4.self_attention.attention_output_fp8_scale"
    hy4_dense_s1 = "hy4.ffn.layer0.gate_scale"
    hy4_dense_s2 = "hy4.ffn.layer0.down_scale"
    hy4_dense_s3 = "hy4.ffn.layer0.up_scale"
    hy4_routed_expert_down_s = "hy4.moe.routed_expert_down_scale"
    hy4_routed_expert_up_s = "hy4.moe.routed_expert_up_scale"
    hy4_shared_s1 = "hy4.moe.shared_w1_scale"
    hy4_shared_s2 = "hy4.moe.shared_w2_scale"
    hy4_shared_s3 = "hy4.moe.shared_w3_scale"
    hy4_moe_gate_up_w = "hy4.moe.experts_gate_up_weight"
    hy4_moe_gate_up_s = "hy4.moe.experts_gate_up_scale"
    hy4_moe_gate_up_s2 = "hy4.moe.experts_gate_up_scale_2"
    hy4_moe_gate_up_i_s = "hy4.moe.experts_gate_up_input_scale"
    hy4_moe_down_w = "hy4.moe.experts_down_weight"
    hy4_moe_down_s = "hy4.moe.experts_down_scale"
    hy4_moe_down_s2 = "hy4.moe.experts_down_scale_2"
    hy4_moe_down_i_s = "hy4.moe.experts_down_input_scale"


    # ERNIE-5.5-Flash (ernie5_5) namespace.  FP8 tensors use the
    # `.weight` / `.weight_scale_inv` ckpt suffix pair (DSv2/V3 convention,
    # scale_fmt ue8m0 stored as F32); BF16/F32 tensors have no scale.
    # H-layer (compress 128) attention:
    ernie_attn_q_down_w = "ernie.attn.q_down.weight"
    ernie_attn_q_down_s = "ernie.attn.q_down.weight_scale_inv"
    ernie_attn_q_up_w = "ernie.attn.q_up.weight"
    ernie_attn_q_up_s = "ernie.attn.q_up.weight_scale_inv"
    ernie_attn_kv_w = "ernie.attn.kv.weight"
    ernie_attn_kv_s = "ernie.attn.kv.weight_scale_inv"
    ernie_attn_q_norm = "ernie.attn.q_norm.weight"
    ernie_attn_kv_norm = "ernie.attn.kv_norm.weight"
    ernie_attn_sink = "ernie.attn.attn_sink"
    ernie_compressor_wkv = "ernie.compressor.wkv.weight"
    ernie_compressor_wgate = "ernie.compressor.wgate.weight"
    ernie_compressor_norm = "ernie.compressor.norm.weight"
    ernie_compressor_ape = "ernie.compressor.ape"
    ernie_attn_gate_w = "ernie.attn.gate.weight"
    ernie_attn_gate_s = "ernie.attn.gate.weight_scale_inv"
    ernie_vha_u = "ernie.attn.vha_postmix_U"
    ernie_vha_v = "ernie.attn.vha_postmix_V"
    ernie_attn_ogroup_w = "ernie.attn.o_group.weight"
    ernie_attn_ogroup_s = "ernie.attn.o_group.weight_scale_inv"
    ernie_attn_o_w = "ernie.attn.o.weight"
    ernie_attn_o_s = "ernie.attn.o.weight_scale_inv"
    # D-layer (latent MQA + DSA) attention:
    ernie_attn_q_a_w = "ernie.attn.q_a.weight"
    ernie_attn_q_a_s = "ernie.attn.q_a.weight_scale_inv"
    ernie_attn_q_b_w = "ernie.attn.q_b.weight"
    ernie_attn_q_b_s = "ernie.attn.q_b.weight_scale_inv"
    ernie_attn_qa_norm = "ernie.attn.qa_norm.weight"
    ernie_attn_kv_a_w = "ernie.attn.kv_a.weight"
    ernie_attn_kv_a_s = "ernie.attn.kv_a.weight_scale_inv"
    ernie_attn_kv_b_w = "ernie.attn.kv_b.weight"
    ernie_attn_kv_b_s = "ernie.attn.kv_b.weight_scale_inv"
    ernie_attn_kva_norm = "ernie.attn.kva_norm.weight"
    ernie_attn_softmax_offset = "ernie.attn.softmax_offset"
    ernie_indexer_wq_b_w = "ernie.indexer.wq_b.weight"
    ernie_indexer_wq_b_s = "ernie.indexer.wq_b.weight_scale_inv"
    ernie_indexer_wk = "ernie.indexer.wk.weight"
    ernie_indexer_k_norm_w = "ernie.indexer.k_norm.weight"
    ernie_indexer_k_norm_b = "ernie.indexer.k_norm.bias"
    ernie_indexer_weights_proj_w = "ernie.indexer.weights_proj.weight"
    # hyper-connections (per sublayer, ERNIE mHC form):
    ernie_hc_attn_alpha_pre = "ernie.hc.attn.alpha_pre"
    ernie_hc_attn_alpha_post = "ernie.hc.attn.alpha_post"
    ernie_hc_attn_alpha_res = "ernie.hc.attn.alpha_res"
    ernie_hc_attn_bias = "ernie.hc.attn.bias"
    ernie_hc_attn_mapping = "ernie.hc.attn.mapping_proj.weight"
    ernie_hc_ffn_alpha_pre = "ernie.hc.ffn.alpha_pre"
    ernie_hc_ffn_alpha_post = "ernie.hc.ffn.alpha_post"
    ernie_hc_ffn_alpha_res = "ernie.hc.ffn.alpha_res"
    ernie_hc_ffn_bias = "ernie.hc.ffn.bias"
    ernie_hc_ffn_mapping = "ernie.hc.ffn.mapping_proj.weight"
    # latent MoE (split-feature router + latent projections + experts):
    ernie_router_w = "ernie.moe.gate.weight"
    ernie_router_w1 = "ernie.moe.gate.weight_1"
    ernie_router_bias = "ernie.moe.e_score_correction_bias"
    ernie_router_rho = "ernie.moe.routed_scaling_factor_param"
    ernie_moe_fc1_latent_w = "ernie.moe.fc1_latent.weight"
    ernie_moe_fc1_latent_s = "ernie.moe.fc1_latent.weight_scale_inv"
    ernie_moe_fc2_latent_w = "ernie.moe.fc2_latent.weight"
    ernie_moe_fc2_latent_s = "ernie.moe.fc2_latent.weight_scale_inv"
    ernie_moe_latent_norm = "ernie.moe.latent_norm.weight"
    ernie_routed_w1_w = "ernie.moe.routed.w1.weight"
    ernie_routed_w1_s = "ernie.moe.routed.w1.weight_scale_inv"
    ernie_routed_w1_s2 = "ernie.moe.routed.w1.weight_scale_2"
    ernie_routed_w1_i_s = "ernie.moe.routed.w1.input_scale"
    ernie_routed_w2_w = "ernie.moe.routed.w2.weight"
    ernie_routed_w2_s = "ernie.moe.routed.w2.weight_scale_inv"
    ernie_routed_w2_s2 = "ernie.moe.routed.w2.weight_scale_2"
    ernie_routed_w2_i_s = "ernie.moe.routed.w2.input_scale"
    ernie_routed_w3_w = "ernie.moe.routed.w3.weight"
    ernie_routed_w3_s = "ernie.moe.routed.w3.weight_scale_inv"
    ernie_routed_w3_s2 = "ernie.moe.routed.w3.weight_scale_2"
    ernie_routed_w3_i_s = "ernie.moe.routed.w3.input_scale"
    ernie_shared_w1_w = "ernie.moe.shared.w1.weight"
    ernie_shared_w1_s = "ernie.moe.shared.w1.weight_scale_inv"
    ernie_shared_w2_w = "ernie.moe.shared.w2.weight"
    ernie_shared_w2_s = "ernie.moe.shared.w2.weight_scale_inv"
    ernie_shared_w3_w = "ernie.moe.shared.w3.weight"
    ernie_shared_w3_s = "ernie.moe.shared.w3.weight_scale_inv"
    # globals:
    ernie_hc_head_base = "ernie.hc_head_base"
    ernie_hc_head_fn = "ernie.hc_head_fn"
    ernie_hc_head_scale = "ernie.hc_head_scale"
    ernie_multimax_ranges = "ernie.multimax_ranges"
    ernie_multimax_ts = "ernie.multimax_ts"
    # dense MLP (layer 0, SiTU-GLU) FP8 blocks:
    ernie_ffn_w1_w = "ernie.ffn.w1.weight"
    ernie_ffn_w1_s = "ernie.ffn.w1.weight_scale_inv"
    ernie_ffn_w2_w = "ernie.ffn.w2.weight"
    ernie_ffn_w2_s = "ernie.ffn.w2.weight_scale_inv"
    ernie_ffn_w3_w = "ernie.ffn.w3.weight"
    ernie_ffn_w3_s = "ernie.ffn.w3.weight_scale_inv"
    # ECHO MTP-only tensors (materialized under model.layers.43):
    ernie_mtp_enorm = "ernie.mtp.enorm.weight"
    ernie_mtp_hnorm = "ernie.mtp.hnorm.weight"
    ernie_mtp_shared_head_norm = "ernie.mtp.shared_head_norm.weight"
    ernie_mtp_e_proj_w = "ernie.mtp.e_proj.weight"
    ernie_mtp_e_proj_s = "ernie.mtp.e_proj.weight_scale_inv"
    ernie_mtp_h_proj_w = "ernie.mtp.h_proj.weight"
    ernie_mtp_h_proj_s = "ernie.mtp.h_proj.weight_scale_inv"
    ernie_mtp_hc_head_base = "ernie.mtp.hc_head_base"
    ernie_mtp_hc_head_fn = "ernie.mtp.hc_head_fn"
    ernie_mtp_hc_head_scale = "ernie.mtp.hc_head_scale"
    # FlashIndexer prefill head gate & ERNIE-5.5-Preview DSpARK extras:
    ernie_indexer_gate_w = "ernie.indexer.gate.weight"
    ernie_indexer_gate_bias = "ernie.indexer.gate.bias"
    ernie_dspark_fc_w = "ernie.dspark.fc.weight"
    ernie_dspark_fc_s = "ernie.dspark.fc.weight_scale_inv"
    ernie_dspark_confidence_w = "ernie.dspark.confidence_proj.weight"
    gpt_style_tp_strategy: Dict[str, Any] = {
        embedding: sp_neg1,
        lm_head: sp_0_pad8,
        lm_head_b: sp_0_pad8,
        pre_decoder_ln_gamma: sp_id,
        pre_decoder_ln_beta: sp_id,
        final_ln_gamma: sp_id,
        final_ln_beta: sp_id,
        pre_ln_gamma: sp_id,
        pre_ln_beta: sp_id,
        linear_bias_slopes: split_slopes_tp,
        rope_cos_sin_cache: sp_id,
        # deepseekv3-mtp
        multi_tokens_predict_enorm: sp_id,
        multi_tokens_predict_hnorm: sp_id,
        multi_tokens_predict_eh_proj: sp_id,
        multi_tokens_predict_final_ln_gamma: sp_id,
        multi_tokens_predict_final_ln_beta: sp_id,
        multi_tokens_predict_d2t_map: sp_id,
        multi_tokens_predict_t2d_map: sp_id,
        eagle3_fc_proj: sp_id,
        eagle3_fc_norm_gamma: sp_id,
        eagle3_input_norm_gamma: sp_id,
        pre_attn_ln_gamma: sp_id,
        pre_attn_ln_beta: sp_id,
        qk_ln_gamma: sp_head_qk_norm,
        q_ln_gamma: sp_id,
        k_ln_gamma: sp_id,
        attn_qkv_w: sp_head,
        attn_qkv_z: sp_head_z,
        attn_qkv_s: sp_head_s,
        attn_qkv_b: sp_head_b,
        attn_o_w: sp_0,
        attn_o_z: sp_0,
        attn_o_s: sp_0,
        attn_o_b: sp_id,
        attn_i_smoother: sp_0,
        attn_o_smoother: sp_0,
        attn_o_shift: sp_0,
        attn_gate_w: sp_attn_gate,
        # mla
        mla_q_b_w: sp_neg1,
        mla_fusedqkrope_w: sp_id,
        mla_fusedqkrope_s: sp_id,
        mla_fusedqkrope_no_lora_w: sp_neg1_part_by_head,
        mla_fusedqkrope_no_lora_s: sp_neg1_part_by_head,
        mla_kv_b_w: sp_neg1,
        mla_kv_b_s: sp_neg1,
        mla_q_a_ln_gamma: sp_id,
        mla_q_a_ln_beta: sp_id,
        mla_kv_a_ln_gamma: sp_id,
        mla_kv_a_ln_beta: sp_id,
        mla_q_b_s: sp_neg1,
        mla_fusedqkrope_s: sp_id,
        mla_kc: sp_0,
        mla_vc: sp_0,
        mla_kc_s: sp_0,
        mla_vc_s: sp_0,
        cross_attn_pre_ln_gamma: sp_id,
        cross_attn_pre_ln_beta: sp_id,
        cross_attn_qkv_w: sp_head,
        cross_attn_qkv_b: sp_head_b,
        cross_attn_o_w: sp_0,
        cross_attn_o_b: sp_id,
        ffn_w1: ffn_sp_neg1,
        ffn_z1: ffn_sp_neg1,
        ffn_s1: ffn_sp_neg1,
        ffn_b1: ffn_sp_neg1,
        ffn_w3: ffn_sp_neg1,
        ffn_z3: ffn_sp_neg1,
        ffn_s3: ffn_sp_neg1,
        ffn_b3: ffn_sp_neg1,
        ffn_w13: ffn_sp_neg1_w13,
        ffn_z13: ffn_sp_neg1_w13,
        ffn_s13: ffn_sp_neg1_w13,
        ffn_b13: ffn_sp_neg1_w13,
        ffn_w2: ffn_sp_0,
        ffn_z2: ffn_sp_0,
        ffn_s2: ffn_sp_0,
        ffn_b2: sp_id,
        ffn_act_s: ffn_sp_0,
        ffn_smoother: ffn_sp_0,
        moe_w1: sp_moe_w1,
        moe_z1: sp_moe_w1,
        moe_s1: sp_moe_w1,
        moe_w1_s2: sp_id,
        moe_w1_i_s: sp_id,
        moe_b1: sp_moe_neg1,
        moe_w2: sp_moe_neg1,
        moe_z2: sp_moe_neg1,
        moe_s2: sp_moe_neg1,
        moe_b2: sp_moe_neg1,
        moe_w2_s2: sp_id,
        moe_w2_i_s: sp_id,
        e_score_correction_b: sp_id,
        post_ln_beta: sp_id,
        post_ln_gamma: sp_id,
        positional_embedding: sp_neg1,
        attn_qkv_w_lora_a: sp_id,
        attn_qkv_w_lora_b: sp_head_lora,
        attn_o_w_lora_a: sp_0,
        attn_o_w_lora_b: sp_id,
        ffn_w1_lora_a: sp_id,
        ffn_w1_lora_b: sp_neg1,
        ffn_w3_lora_a: sp_id,
        ffn_w3_lora_b: sp_neg1,
        ffn_w2_lora_a: sp_0,
        ffn_w2_lora_b: sp_id,
        moe_gate: sp_id,
        shared_expert_gate: sp_id,
        post_ffn_ln_beta: sp_id,
        post_ffn_ln_gamma: sp_id,
        token_type_embedding: sp_neg1,
        attention_output_static_quant_reciprocal: sp_id,
        mla_indexer_k_norm_w: sp_id,
        mla_indexer_k_norm_b: sp_id,
        mla_indexer_weights_proj_w: sp_id,
        mla_indexer_k_gate_w: sp_id,
        mla_indexer_qb_w: sp_id,
        mla_indexer_k_w: sp_id,
        # ---- DSv4 (TP=1 today; all sp_id placeholders) ----
        v4_attn_norm: sp_id,
        v4_attn_q_norm: sp_id,
        v4_attn_kv_norm: sp_id,
        v4_attn_sink: sp_id,
        v4_attn_wq_a_w: sp_id,
        v4_attn_wq_a_s: sp_id,
        v4_attn_wq_b_w: sp_id,
        v4_attn_wq_b_s: sp_id,
        v4_attn_wkv_w: sp_id,
        v4_attn_wkv_s: sp_id,
        v4_attn_wo_a_w: sp_id,
        v4_attn_wo_a_s: sp_id,
        v4_attn_wo_b_w: sp_id,
        v4_attn_wo_b_s: sp_id,
        v41_indexer_wk: sp_id,
        v41_indexer_k_norm: sp_id,
        v4_router_bias_vl: sp_id,
        v4_compressor_wkv: sp_id,
        v4_compressor_wgate: sp_id,
        v4_compressor_norm: sp_id,
        v4_compressor_ape: sp_id,
        v4_indexer_wq_b_w: sp_id,
        v4_indexer_wq_b_s: sp_id,
        v4_indexer_weights_proj_w: sp_id,
        v4_indexer_compressor_wkv: sp_id,
        v4_indexer_compressor_wgate: sp_id,
        v4_indexer_compressor_norm: sp_id,
        v4_indexer_compressor_ape: sp_id,
        v4_hc_attn_base: sp_id,
        v4_hc_attn_fn: sp_id,
        v4_hc_attn_scale: sp_id,
        v4_hc_ffn_base: sp_id,
        v4_hc_ffn_fn: sp_id,
        v4_hc_ffn_scale: sp_id,
        v4_hc_head_base: sp_id,
        v4_hc_head_fn: sp_id,
        v4_hc_head_scale: sp_id,
        # Gates over the whole hc_mult*hidden stream: replicated, never sharded.
        qwen4_hc_attn_norm: sp_id,
        qwen4_hc_attn_mix_down: sp_id,
        qwen4_hc_attn_mix_up: sp_id,
        qwen4_hc_attn_inject: sp_id,
        qwen4_hc_mlp_norm: sp_id,
        qwen4_hc_mlp_mix_down: sp_id,
        qwen4_hc_mlp_mix_up: sp_id,
        qwen4_hc_mlp_inject: sp_id,
        qwen4_hc_mixer_norm: sp_id,
        qwen4_hc_mixer_mix_down: sp_id,
        qwen4_hc_mixer_mix_up: sp_id,
        qwen4_mtp_fc_embedding_w: sp_id,
        qwen4_mtp_fc_hidden_w: sp_id,
        # qwen4_exp QSA indexer: replicated per rank (the indexer runs
        # rank-locally, matching DSv4's indexer strategy above).
        qwen4_indexer_qk_proj_w: sp_id,
        qwen4_indexer_q_ln_gamma: sp_id,
        qwen4_indexer_k_ln_gamma: sp_id,
        # qwen4_exp PLE projections and hash metadata are small and replicated.
        # The n-gram table descriptor has its own load-before-split path and does
        # not use this generic strategy map.
        qwen4_ple_conv_w: sp_id,
        qwen4_ple_key_proj_w: sp_id,
        qwen4_ple_value_proj_w: sp_id,
        qwen4_ple_norm_conv_gamma: sp_id,
        qwen4_ple_norm_key_gamma: sp_id,
        qwen4_ple_norm_query_gamma: sp_id,
        qwen4_ple_multipliers: sp_id,
        qwen4_ple_ngram_offsets: sp_id,
        qwen4_ple_ngram_vocab_sizes: sp_id,
        v4_ffn_norm: sp_id,
        v4_router_w: sp_id,
        v4_router_bias: sp_id,
        v4_router_tid2eid: sp_id,
        v4_shared_w1_w: sp_id,
        v4_shared_w1_s: sp_id,
        v4_shared_w2_w: sp_id,
        v4_shared_w2_s: sp_id,
        v4_shared_w3_w: sp_id,
        v4_shared_w3_s: sp_id,
        v4_shared_w13_w: sp_id,
        v4_shared_w13_s: sp_id,
        v4_routed_w1_w: sp_id,
        v4_routed_w1_s: sp_id,
        v4_routed_w2_w: sp_id,
        v4_routed_w2_s: sp_id,
        v4_routed_w3_w: sp_id,
        v4_routed_w3_s: sp_id,
        v4_mtp_enorm: sp_id,
        v4_mtp_hnorm: sp_id,
        v4_mtp_norm: sp_id,
        v4_mtp_e_proj_w: sp_id,
        v4_mtp_e_proj_s: sp_id,
        v4_mtp_h_proj_w: sp_id,
        v4_mtp_h_proj_s: sp_id,
        v4_mtp_hc_head_fn: sp_id,
        v4_mtp_hc_head_base: sp_id,
        v4_mtp_hc_head_scale: sp_id,
        v4_dspark_main_norm: sp_id,
        v4_dspark_main_proj_w: sp_id,
        v4_dspark_main_proj_s: sp_id,
        dspark_fc_w: sp_id,
        dspark_hidden_norm_gamma: sp_id,
        dspark_markov_w1: sp_id,
        dspark_markov_w2: sp_id,
        dspark_confidence_head: sp_id,
        dspark_rnn_proj_w: sp_id,
        dspark_rnn_proj_b: sp_id,
        dspark_hidden_out_w: sp_id,
        dspark_hidden_out_b: sp_id,
        dspark_logit_softcap: sp_id,
        dspark_multimax_ranges: sp_id,
        dspark_multimax_ts: sp_id,
        # ---- LongCat-2.5 ----
        lc_pre_ln1_gamma: sp_id,
        lc_post_ln1_gamma: sp_id,
        lc_attn1_o_w: sp_0,
        lc_attn1_o_s: sp_0,
        lc_attn1_fusedqkrope_w: sp_id,
        lc_attn1_fusedqkrope_s: sp_id,
        lc_attn1_q_a_ln_gamma: sp_id,
        lc_attn1_q_b_w: sp_neg1,
        lc_attn1_q_b_s: sp_neg1,
        lc_attn1_kv_a_ln_gamma: sp_id,
        lc_attn1_kv_b_w: sp_neg1,
        lc_attn1_kv_b_s: sp_neg1,
        lc_attn1_kc: sp_0,
        lc_attn1_kc_s: sp_0,
        lc_attn1_vc: sp_0,
        lc_attn1_vc_s: sp_0,
        lc_ffn1_w1: ffn_sp_neg1,
        lc_ffn1_s1: ffn_sp_neg1,
        lc_ffn1_w2: ffn_sp_0,
        lc_ffn1_s2: ffn_sp_0,
        lc_ffn1_w3: ffn_sp_neg1,
        lc_ffn1_s3: ffn_sp_neg1,
        lc_ffn1_w13: ffn_sp_neg1_w13,
        lc_ffn1_s13: ffn_sp_neg1_w13,
        lc_oe_embed_merged: sp_id,
        lc_oe_proj_stacked: sp_id,
        # ---- Hy4-flash ----
        # Attention extras: sinks are PER-HEAD [H] — head-split rows (module
        # views them through the local head count); norms / separate q_a+kv_a
        # replicate like the V3 fused-qkv gate they replace; the indexer runs
        # rank-locally (same strategy as DSv4/qwen4_exp indexers).
        hy4_attn_sink: sp_0,
        hy4_post_proj_norm: sp_id,
        hy4_q_a_w: sp_id,
        hy4_kv_a_w: sp_id,
        hy4_indexer_wq: sp_id,
        hy4_indexer_head_w: sp_id,
        hy4_indexer_wk: sp_id,
        hy4_indexer_token_norm: sp_id,
        hy4_indexer_kv_proj: sp_id,
        hy4_indexer_kgate: sp_id,
        hy4_indexer_key_norm: sp_id,
        hy4_indexer_key_norm_b: sp_id,
        hy4_indexer_ape: sp_id,
        # iHC stream params and head: fp32 scalars, replicated.
        hy4_hc_attn_fn: sp_id,
        hy4_hc_attn_base: sp_id,
        hy4_hc_attn_scale: sp_id,
        hy4_hc_ffn_fn: sp_id,
        hy4_hc_ffn_base: sp_id,
        hy4_hc_ffn_scale: sp_id,
        hy4_hc_head_fn: sp_id,
        hy4_hc_head_base: sp_id,
        hy4_hc_head_scale: sp_id,
        # l-MoE latent wrapper + shared/dense experts: REPLICATED under
        # module-TP (P3). The eager ℓ-MoE consumes the full latent for every
        # token on each rank (expert memory shrinks via EP, not ffn-tp), and
        # the shared/dense SiLU MLPs forbid input-side partial splits
        # (SiLU(partial sums) != partial of SiLU) — the ffn_sp_* twins are
        # engine-[in, out] conventions that split the WRONG axis on the hy4
        # F.linear [out, in] layout. The routed partial is allreduced in
        # latent space by the module.
        hy4_routed_expert_down_w: sp_id,
        hy4_routed_expert_up_w: sp_id,
        hy4_shared_w1: sp_id,
        hy4_shared_w2: sp_id,
        hy4_shared_w3: sp_id,
        hy4_moe_norm: sp_id,
        hy4_post_fc2_norm: sp_id,
        # BF16-only tensors: kv_b splits like the generic mla_kc/mla_vc
        # (head-aligned dim0 after the transpose); the dense MLP mirrors its
        # generic twins' split strategies.
        hy4_kv_kc: sp_0,
        hy4_kv_vc: sp_0,
        # fp8 trio — module-TP head splits for the attention-output-allreduce
        # pattern (P3). hy4 tensors are F.linear [out, in], the OPPOSITE
        # storage of the engine's [in, out] generic twins — mirror the axis,
        # do not copy the twin: q_b/gate row-split (dim0 = head-major blocks
        # of qk / v), o col-splits its INPUT (dim -1 = head-major v blocks),
        # and each block scale follows its kernel's split axis.
        hy4_q_b_w: sp_0,
        hy4_q_b_s: sp_0,
        hy4_o_w: sp_neg1,
        hy4_o_s: sp_neg1,
        hy4_gate_w: sp_0,
        hy4_gate_s: sp_0,
        hy4_dfly_fusion_eh_proj: sp_id,
        hy4_dfly_fusion_enorm: sp_id,
        hy4_dfly_fusion_hnorm: sp_id,
        hy4_dfly_fusion_gate: sp_id,
        hy4_dfly_corr_gate: sp_id,
        hy4_dfly_corr_gate_s: sp_id,
        hy4_dfly_corr_up: sp_id,
        hy4_dfly_corr_up_s: sp_id,
        hy4_dfly_corr_down: sp_id,
        hy4_dfly_corr_down_s: sp_id,
        hy4_dfly_corr_hidden_norm: sp_id,
        hy4_dfly_corr_embed_norm: sp_id,
        hy4_dfly_conf_w: sp_id,
        hy4_dfly_conf_b: sp_id,
        hy4_dfly_q_a_s: sp_id,
        hy4_dfly_kv_a_s: sp_id,
        hy4_dfly_kv_b_s: sp_id,
        hy4_dfly_dense_s1: sp_id,
        hy4_dfly_dense_s2: sp_id,
        hy4_dfly_dense_s3: sp_id,
        hy4_q_a_s: sp_id,
        hy4_kv_a_s: sp_id,
        hy4_kv_kc_s: sp_0,
        hy4_kv_vc_s: sp_0,
        # Layer-0 dense MLP: replicated under module-TP (same SiLU partial-
        # split argument as the shared expert above; layer 0 is a single
        # [inter, C]/[C, inter] pair per side — no memory pressure).
        hy4_dense_w1: sp_id,
        hy4_dense_w2: sp_id,
        hy4_dense_w3: sp_id,
        hy4_dense_s1: sp_id,
        hy4_dense_s2: sp_id,
        hy4_dense_s3: sp_id,
        hy4_routed_expert_down_s: sp_id,
        hy4_routed_expert_up_s: sp_id,
        hy4_shared_s1: sp_id,
        hy4_shared_s2: sp_id,
        hy4_shared_s3: sp_id,
        # Raw expert tensors: TP1/EP1 replicates (the module layer owns the
        # expert sharding; dsv41 v4_routed precedent is sp_id).
        hy4_moe_gate_up_w: sp_id,
        hy4_moe_gate_up_s: sp_id,
        hy4_moe_gate_up_s2: sp_id,
        hy4_moe_gate_up_i_s: sp_id,
        hy4_moe_down_w: sp_id,
        hy4_moe_down_s: sp_id,
        hy4_moe_down_s2: sp_id,
        hy4_moe_down_i_s: sp_id,
        # ERNIE-5.5-Flash (ernie5_5): TP=1 + DP+EP topology (routed experts
        # sliced across ep_size by MoeAtomicWeight; non-routed weights replicated).
        ernie_attn_q_down_w: sp_id,
        ernie_attn_q_down_s: sp_id,
        ernie_attn_q_up_w: sp_id,
        ernie_attn_q_up_s: sp_id,
        ernie_attn_kv_w: sp_id,
        ernie_attn_kv_s: sp_id,
        ernie_attn_q_norm: sp_id,
        ernie_attn_kv_norm: sp_id,
        ernie_attn_sink: sp_id,
        ernie_compressor_wkv: sp_id,
        ernie_compressor_wgate: sp_id,
        ernie_compressor_norm: sp_id,
        ernie_compressor_ape: sp_id,
        ernie_attn_gate_w: sp_id,
        ernie_attn_gate_s: sp_id,
        ernie_vha_u: sp_id,
        ernie_vha_v: sp_id,
        ernie_attn_ogroup_w: sp_id,
        ernie_attn_ogroup_s: sp_id,
        ernie_attn_o_w: sp_id,
        ernie_attn_o_s: sp_id,
        ernie_attn_q_a_w: sp_id,
        ernie_attn_q_a_s: sp_id,
        ernie_attn_q_b_w: sp_id,
        ernie_attn_q_b_s: sp_id,
        ernie_attn_qa_norm: sp_id,
        ernie_attn_kv_a_w: sp_id,
        ernie_attn_kv_a_s: sp_id,
        ernie_attn_kv_b_w: sp_id,
        ernie_attn_kv_b_s: sp_id,
        ernie_attn_kva_norm: sp_id,
        ernie_attn_softmax_offset: sp_id,
        ernie_indexer_wq_b_w: sp_id,
        ernie_indexer_wq_b_s: sp_id,
        ernie_indexer_wk: sp_id,
        ernie_indexer_k_norm_w: sp_id,
        ernie_indexer_k_norm_b: sp_id,
        ernie_indexer_weights_proj_w: sp_id,
        ernie_hc_attn_alpha_pre: sp_id,
        ernie_hc_attn_alpha_post: sp_id,
        ernie_hc_attn_alpha_res: sp_id,
        ernie_hc_attn_bias: sp_id,
        ernie_hc_attn_mapping: sp_id,
        ernie_hc_ffn_alpha_pre: sp_id,
        ernie_hc_ffn_alpha_post: sp_id,
        ernie_hc_ffn_alpha_res: sp_id,
        ernie_hc_ffn_bias: sp_id,
        ernie_hc_ffn_mapping: sp_id,
        ernie_router_w: sp_id,
        ernie_router_w1: sp_id,
        ernie_router_bias: sp_id,
        ernie_router_rho: sp_id,
        ernie_moe_fc1_latent_w: sp_id,
        ernie_moe_fc1_latent_s: sp_id,
        ernie_moe_fc2_latent_w: sp_id,
        ernie_moe_fc2_latent_s: sp_id,
        ernie_moe_latent_norm: sp_id,
        ernie_routed_w1_w: sp_id,
        ernie_routed_w1_s: sp_id,
        ernie_routed_w1_s2: sp_id,
        ernie_routed_w1_i_s: sp_id,
        ernie_routed_w2_w: sp_id,
        ernie_routed_w2_s: sp_id,
        ernie_routed_w2_s2: sp_id,
        ernie_routed_w2_i_s: sp_id,
        ernie_routed_w3_w: sp_id,
        ernie_routed_w3_s: sp_id,
        ernie_routed_w3_s2: sp_id,
        ernie_routed_w3_i_s: sp_id,
        ernie_shared_w1_w: sp_id,
        ernie_shared_w1_s: sp_id,
        ernie_shared_w2_w: sp_id,
        ernie_shared_w2_s: sp_id,
        ernie_shared_w3_w: sp_id,
        ernie_shared_w3_s: sp_id,
        ernie_hc_head_base: sp_id,
        ernie_hc_head_fn: sp_id,
        ernie_hc_head_scale: sp_id,
        ernie_multimax_ranges: sp_id,
        ernie_multimax_ts: sp_id,
        ernie_ffn_w1_w: sp_id,
        ernie_ffn_w1_s: sp_id,
        ernie_ffn_w2_w: sp_id,
        ernie_ffn_w2_s: sp_id,
        ernie_ffn_w3_w: sp_id,
        ernie_ffn_w3_s: sp_id,
        ernie_mtp_enorm: sp_id,
        ernie_mtp_hnorm: sp_id,
        ernie_mtp_shared_head_norm: sp_id,
        ernie_mtp_e_proj_w: sp_id,
        ernie_mtp_e_proj_s: sp_id,
        ernie_mtp_h_proj_w: sp_id,
        ernie_mtp_h_proj_s: sp_id,
        ernie_mtp_hc_head_base: sp_id,
        ernie_mtp_hc_head_fn: sp_id,
        ernie_mtp_hc_head_scale: sp_id,
        ernie_indexer_gate_w: sp_id,
        ernie_indexer_gate_bias: sp_id,
        ernie_dspark_fc_w: sp_id,
        ernie_dspark_fc_s: sp_id,
        ernie_dspark_confidence_w: sp_id,
    }

    weights_list = [
        embedding,
        lm_head,
        lm_head_b,
        pre_decoder_ln_gamma,
        pre_decoder_ln_beta,
        positional_embedding,
        final_ln_gamma,
        final_ln_beta,
        prefix_w,
    ]

    fp32_weights_list = [
        e_score_correction_b,
    ]

    skip_weights_list = [
        attn_qkv_w,
        attn_qkv_b,
        attn_ln_gamma,
        attn_ln_beta,
        qk_ln_gamma,
        attn_o_w,
    ]


class CkptWeightInfo:
    name: str
    merge_fun: Callable[[List[torch.Tensor]], torch.Tensor]

    # hf checkpoint没有tensor做拆分的ckpt，所以默认函数可以是identity
    def __init__(
        self,
        name: str,
        merge_fun: Callable[[List[torch.Tensor]], torch.Tensor] = identity,
    ) -> None:
        self.name = name
        self.merge_fun = merge_fun

    def tensor_name(self, layer_id: Optional[int]):
        if layer_id is not None:
            return self.name.format(i=str(layer_id), i_1=str(layer_id + 1))
        return self.name

    def __str__(self) -> str:
        return f"CkptWeightInfo[{self.name}]"

    def __repr__(self) -> str:
        return self.__str__()


class WeightStyle(Enum):
    NONE = 0
    TRT_ENGINE = 1
    TRANSFORMER_ENGINE = 2
    RTP_LLM_STYLE = 3
    RTP_SMOOTH_LLM_STYLE = (
        4  # for ooold weight converted by rtp_llm.utils.smooth_quant_convert
    )


FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN = -352.0


def is_v4_weight(src_weight_info) -> bool:
    """Return True iff `src_weight_info.name` belongs to the DSv4 namespace
    (`v4.…`). Used by V4-specific quant subclass `support()` checks so they
    do not accidentally match DSv2/V3 weights with similar shapes."""
    name = getattr(src_weight_info, "name", None)
    return isinstance(name, str) and name.startswith("v4.")


def is_ernie55_weight(src_weight_info) -> bool:
    """Return True iff `src_weight_info.name` belongs to the ERNIE-5.5
    namespace (`ernie.`). Used by ERNIE55-specific quant subclass `support()`
    checks (mirrors :func:`is_v4_weight`)."""
    return src_weight_info.name.startswith("ernie.")
