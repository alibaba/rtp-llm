"""Fixed launches for the native PPU GEMMs used by the invariant model."""

import torch


def pad_token_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Pad the last launch without changing any live row or its reduction axis."""
    if x.size(0) == rows:
        return x
    # The dense FP8 payload represents zero as the byte 0. Using its byte view
    # also works on builds without a float8 copy/fill kernel.
    data = x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x
    padding = data.new_zeros((rows - x.size(0), *data.shape[1:]))
    return torch.cat((data, padding)).view(x.dtype)


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    rows_per_launch: int,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Project BF16 rows using one native GEMM shape in eager and Graph mode."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.size(-1) != weight.size(1):
        raise ValueError("Invariant PPU linear requires compatible BF16 operands")
    rows = x.reshape(-1, weight.size(1)).contiguous()
    result = torch.empty(
        (rows.size(0), weight.size(0)), device=x.device, dtype=output_dtype
    )
    matrix = weight.t()
    mm_options = {"out_dtype": torch.float32} if output_dtype == torch.float32 else {}
    # Out variants bypass autocast and autograd, so use them only where they
    # have the same contract as the ordinary inference GEMM.
    direct = (
        rows.size(0) >= rows_per_launch
        and (rows_per_launch * result.stride(0) * result.element_size()) % 256 == 0
        and output_dtype in (torch.bfloat16, torch.float32)
        and not torch.is_autocast_enabled(x.device.type)
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    )
    for start in range(0, rows.size(0), rows_per_launch):
        live = rows[start : start + rows_per_launch]
        padded = pad_token_rows(live, rows_per_launch)
        dst = result[start : start + live.size(0)]
        if direct and live.size(0) == rows_per_launch:
            torch.mm(padded, matrix, out=dst, **mm_options)
        else:
            tile = torch.mm(padded, matrix, **mm_options)
            dst.copy_(tile[: live.size(0)])
    return result.view(*x.shape[:-1], weight.size(0))
