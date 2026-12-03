"""Torch oracle for the QSA CUB top-k selection shared by CUB top-k tests."""

import torch


def cub_topk_reference(
    scores: torch.Tensor, lengths: torch.Tensor, finite: bool = True
) -> torch.Tensor:
    masked = scores.masked_fill(
        torch.arange(scores.shape[1], device=scores.device)[None, :]
        >= lengths[:, None] // 4,
        float("-inf"),
    )
    values, indices = torch.topk(masked, 512, dim=-1)
    valid = torch.isfinite(values) if finite else values > float("-inf")
    tokens = (
        torch.where(
            valid[..., None],
            indices[..., None] * 4 + torch.arange(4, device=scores.device),
            -1,
        )
        .flatten(1)
        .int()
    )
    tail = lengths[:, None] // 4 * 4 + torch.arange(3, device=scores.device)
    return torch.cat((tokens, torch.where(tail < lengths[:, None], tail, -1).int()), 1)
