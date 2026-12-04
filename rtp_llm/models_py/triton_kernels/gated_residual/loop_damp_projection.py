import torch
import triton
import triton.language as tl


@triton.jit
def _loop_damp_projection(
    normalized,
    weight,
    bias,
    output,
    hidden_size: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, block_size)
    valid = cols < hidden_size
    x = tl.load(normalized + row * hidden_size + cols, mask=valid, other=0).to(
        tl.float32
    )
    w = tl.load(weight + cols, mask=valid, other=0).to(tl.float32)
    logit = tl.sum(x * w, axis=0) + tl.load(bias).to(tl.float32)
    tl.store(output + row, logit)


def loop_damp_projection(
    normalized: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Project each token with the same FP32 reduction before BF16 sigmoid."""
    hidden_size = normalized.size(-1)
    rows = normalized.reshape(-1, hidden_size).contiguous()
    output = normalized.new_empty((*normalized.shape[:-1], 1))
    if rows.size(0):
        _loop_damp_projection[(rows.size(0),)](
            rows,
            weight.contiguous(),
            bias,
            output,
            hidden_size,
            triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return output
