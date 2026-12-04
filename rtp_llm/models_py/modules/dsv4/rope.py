"""DeepSeek-V4 partial RoPE with YaRN scaling."""

import math
import weakref
from typing import Optional, Tuple

import torch

_FREQS_CIS_CACHE: weakref.WeakValueDictionary[
    Tuple[int, int, int, float, float, int, int, Optional[str]], torch.Tensor
] = weakref.WeakValueDictionary()


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return YaRN complex cis tensor ``[seqlen, dim/2]`` (memoized per device)."""
    key = (
        dim,
        seqlen,
        original_seq_len,
        base,
        factor,
        beta_fast,
        beta_slow,
        str(device) if device is not None else None,
    )
    cached = _FREQS_CIS_CACHE.get(key)
    if cached is not None:
        return cached

    def _corr_dim(rot):
        return (
            dim
            * math.log(original_seq_len / (rot * 2 * math.pi))
            / (2 * math.log(base))
        )

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low = max(math.floor(_corr_dim(beta_fast)), 0)
        high = min(math.ceil(_corr_dim(beta_slow)), dim // 2 - 1)
        span = (high - low) if low != high else 0.001
        ramp = torch.clamp(
            (torch.arange(dim // 2, dtype=torch.float32) - low) / span, 0, 1
        )
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    freqs = torch.outer(torch.arange(seqlen), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    if device is not None and freqs_cis.device != torch.device(device):
        freqs_cis = freqs_cis.to(device)
    _FREQS_CIS_CACHE[key] = freqs_cis
    return freqs_cis


def _rotate_inplace(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool, batched: bool
) -> torch.Tensor:
    if x.numel() == 0 or freqs_cis.numel() == 0:
        return x
    y = x
    bsz, seqlen, last = x.size(0), x.size(1), x.size(-1)
    xc = torch.view_as_complex(x.float().unflatten(-1, (last // 2, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if batched:
        if xc.ndim == 3:
            fv = freqs_cis.view(bsz, 1, last // 2).expand(bsz, seqlen, last // 2)
        else:
            fv = freqs_cis.view(bsz, 1, 1, last // 2).expand(
                bsz, seqlen, xc.size(2), last // 2
            )
    elif xc.ndim == 3:
        fv = freqs_cis.view(bsz, seqlen, xc.size(-1))
    else:
        fv = freqs_cis.view(bsz, seqlen, 1, xc.size(-1))
    y.copy_(torch.view_as_real(xc * fv).flatten(-2))
    return y


def apply_rotary_emb_batched(
    x: torch.Tensor, freqs_cis_per_b: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    return _rotate_inplace(x, freqs_cis_per_b, inverse, batched=True)


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    return _rotate_inplace(x, freqs_cis, inverse, batched=False)
