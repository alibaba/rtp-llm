"""Shared runtime scratch for Indexer top-k, independent of kernel imports."""

import torch

_persistent_topk_workspace: dict[torch.device, torch.Tensor] = {}


def _get_topk_workspace(device: torch.device) -> torch.Tensor:
    device = torch.device(device)
    ws = _persistent_topk_workspace.get(device)
    if ws is None:
        ws = torch.empty(1 << 20, dtype=torch.uint8, device=device)
        _persistent_topk_workspace[device] = ws
    return ws
