"""Inspect live FP8 SWA data and scale bytes on each draft CP shard."""

import torch

DATA_BYTES = 576
SCALE_BYTES = 8
VALID_SCALES = 7


def packed_slice(raw, table, positions, physical_tokens, rank, world):
    """Return one rank's portion of each valid logical row; -1 denotes a different owner."""
    raw = raw.view(torch.uint8)
    width = raw.size(1)
    entries = width * world // (DATA_BYTES + SCALE_BYTES)
    pos = torch.tensor(positions, device=raw.device, dtype=torch.long)
    block = table.reshape(-1).index_select(0, pos // physical_tokens).long()
    if not bool((block > 0).all()):
        raise ValueError("unallocated SWA runtime page")
    ring = (pos % entries).reshape(-1, 1)
    data = ring * DATA_BYTES + torch.arange(DATA_BYTES, device=raw.device)
    scales = (
        entries * DATA_BYTES
        + ring * SCALE_BYTES
        + torch.arange(VALID_SCALES, device=raw.device)
    )
    offset = torch.cat((data, scales), dim=1) - rank * width
    owned = (offset >= 0) & (offset < width)
    values = raw[block[:, None], offset.clamp(0, width - 1)].short()
    return torch.where(owned, values, -1).cpu()


def unpack_slices(slices):
    values = torch.stack(slices)
    if not torch.all((values >= 0).sum(0) == 1):
        raise AssertionError(
            "SWA data or scale byte lacks exactly one physical CP owner"
        )
    return values.amax(0).to(torch.uint8)


def dequantize(rows):
    data = rows[..., :448].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(rows[..., DATA_BYTES:].float() - 127)
    nope = data.reshape(*data.shape[:-1], VALID_SCALES, 64) * scales.unsqueeze(-1)
    rope = rows[..., 448:DATA_BYTES].contiguous().view(torch.bfloat16).float()
    return torch.cat((nope.flatten(-2), rope), dim=-1)


def valid_rows(cold, warm):
    if (
        cold.shape != warm.shape
        or cold.shape[-1] != DATA_BYTES + VALID_SCALES
        or not cold.numel()
    ):
        raise AssertionError(
            "cold and warm SWA rows must cover equal nonempty data and scales"
        )
    torch.testing.assert_close(
        dequantize(warm), dequantize(cold), rtol=0.002, atol=0.002
    )
