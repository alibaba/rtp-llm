"""Backend-agnostic DeepGEMM MQA compatibility, metadata, and legacy dispatch."""

from __future__ import annotations

import re as _re
from contextlib import nullcontext
from functools import cache
from typing import Optional

import torch

from rtp_llm.device.device_type import is_hip, is_ppu

_UNSET: object = object()


def _default_backend():
    try:
        if not torch.cuda.is_available():
            return None
        import deep_gemm
    except Exception:
        return None
    return deep_gemm


def _legacy_mqa_logits_metadata_attr(dg):
    try:
        return dg.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        return None


def _resolve_legacy_mqa_getter(dg):
    getter = _legacy_mqa_logits_metadata_attr(dg)
    if callable(getter):
        return getter
    try:
        getter = dg.get_paged_mqa_logits_metadata
    except AttributeError:
        getter = None
    if callable(getter):
        return getter
    return None


def get_fp8_paged_mqa_logits_metadata(backend, *args, **kwargs):
    """Pair legacy FP8 logits with its 256-token schedule when available."""
    metadata = _legacy_mqa_logits_metadata_attr(backend)
    if not callable(metadata):
        metadata = backend.get_paged_mqa_logits_metadata
    return metadata(*args, **kwargs)


def get_legacy_paged_mqa_schedule_getter(backend=_UNSET):
    """Return the paged-MQA schedule getter for legacy DeepGEMM / Mega CSA.

    Prefers ``get_legacy_paged_mqa_logits_metadata`` (split-256 on CUDA 13
    x86 ``2.8.2+dcf3b02``) and falls back to ``get_paged_mqa_logits_metadata``
    when the legacy symbol is absent (preserving ``main``'s CUDA 13 ARM
    ``2.8.2+341b656`` and CUDA 12 paths). Returns ``None`` only when neither
    callable exists.
    """
    dg = _default_backend() if backend is _UNSET else backend
    if dg is None:
        return None
    return _resolve_legacy_mqa_getter(dg)


@cache
def _parse_version_str(ver: str) -> Optional[tuple[int, int, int]]:
    match = _re.match(r"v?(\d+)\.(\d+)\.(\d+)", ver.strip())
    return tuple(int(x) for x in match.groups()) if match else None


def _parse_version_tuple(backend) -> Optional[tuple[int, int, int]]:
    try:
        ver = backend.__version__
    except AttributeError:
        return None
    return _parse_version_str(str.__str__(ver)) if str in type(ver).__mro__ else None


def fp8_paged_mqa_uses_2d_context_lens(backend=_UNSET) -> bool:
    """Whether ``backend.fp8_paged_mqa_logits`` expects 2D ``[B, next_n]`` lengths.

    DeepGEMM >= 2.8 (such as CUDA 13's 2.8.2) requires contiguous 2D
    ``[B, next_n]`` context lengths. Older wheels such as CUDA 12.9's
    ``2.1.1+ee8d9c7`` index ``context_lens`` as 1D ``[B]`` per request;
    passing ``[B, next_n]`` when ``next_n > 1`` silently reads wrong
    request lengths when request lengths differ.
    """
    dg = _default_backend() if backend is _UNSET else backend
    if dg is None:
        return True
    if callable(_legacy_mqa_logits_metadata_attr(dg)):
        return True
    try:
        fp4_paged = dg.fp8_fp4_paged_mqa_logits
    except AttributeError:
        fp4_paged = None
    if callable(fp4_paged):
        return True
    ver_tuple = _parse_version_tuple(dg)
    return ver_tuple >= (2, 8, 0) if ver_tuple is not None else False


def prepare_fp8_paged_mqa_inputs(
    q_fp8: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    device: Optional[torch.device | str | int] = None,
    backend=_UNSET,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapt paged MQA inputs for DeepGEMM's length rank and next_n limits."""
    q_contig = q_fp8.contiguous()
    batch, next_n, heads, head_dim = q_contig.shape
    rows = batch * next_n
    target_device = torch.device(q_contig.device if device is None else device)
    uses_2d = fp8_paged_mqa_uses_2d_context_lens(backend)
    major: Optional[int] = None
    if target_device.type == "cuda" and torch.cuda.is_available():
        major = torch.cuda.get_device_capability(target_device)[0]

    def _expanded_bt() -> torch.Tensor:
        if block_table.shape[0] == rows:
            return block_table.contiguous()
        return block_table.repeat_interleave(next_n, dim=0).contiguous()

    if uses_2d:
        if context_lens.dim() == 1:
            if context_lens.numel() == batch:
                ctx_2d = context_lens.view(batch, 1).expand(batch, next_n)
            elif context_lens.numel() == rows:
                ctx_2d = context_lens.view(batch, next_n)
            else:
                raise ValueError(
                    f"context_lens numel={context_lens.numel()} incompatible with "
                    f"batch={batch}, next_n={next_n}"
                )
        else:
            ctx_2d = context_lens
        sm90_gt2 = next_n > 2 and major == 9
        if sm90_gt2:
            return (
                q_contig.reshape(rows, 1, heads, head_dim),
                ctx_2d.reshape(rows, 1).contiguous(),
                _expanded_bt(),
            )
        return q_contig, ctx_2d.contiguous(), block_table.contiguous()

    pre28_gt2 = next_n > 2 and (major is None or major in (9, 10))
    if context_lens.dim() == 1:
        if next_n > 1 and context_lens.numel() == rows:
            return (
                q_contig.reshape(rows, 1, heads, head_dim),
                context_lens.contiguous(),
                _expanded_bt(),
            )
        if context_lens.numel() != batch:
            raise ValueError(
                f"context_lens numel={context_lens.numel()} incompatible with "
                f"batch={batch}, next_n={next_n}"
            )
        if pre28_gt2:
            return (
                q_contig.reshape(rows, 1, heads, head_dim),
                context_lens.repeat_interleave(next_n).contiguous(),
                _expanded_bt(),
            )
        return q_contig, context_lens.contiguous(), block_table.contiguous()

    if next_n == 1:
        return (
            q_contig,
            context_lens.reshape(batch).contiguous(),
            block_table.contiguous(),
        )
    return (
        q_contig.reshape(rows, 1, heads, head_dim),
        context_lens.reshape(rows).contiguous(),
        _expanded_bt(),
    )


def _is_cuda_runtime_device(device) -> bool:
    if is_hip():
        return False
    if device is None:
        return torch.cuda.is_available()
    target = torch.device(device)
    return target.type == "cuda" and torch.cuda.is_available()


def _legacy_mqa_abi_ok(
    backend=_UNSET, *, allow_legacy_metadata_export: bool = False
) -> bool:
    dg = _default_backend() if backend is _UNSET else backend
    if dg is None:
        return False
    if allow_legacy_metadata_export and callable(_legacy_mqa_logits_metadata_attr(dg)):
        return True
    ver_tuple = _parse_version_tuple(dg)
    return ver_tuple is not None and ver_tuple < (2, 8, 1)


def _sm100_needs_triton_fallback(
    device,
    backend=_UNSET,
    *,
    allow_sm100_legacy_metadata: bool = False,
) -> bool:
    """Whether this wheel rejects the group-128 legacy logits calls on SM100."""
    return torch.cuda.get_device_capability(device)[0] == 10 and not (
        _legacy_mqa_abi_ok(
            backend, allow_legacy_metadata_export=allow_sm100_legacy_metadata
        )
    )


def deepgemm_supports_block_kv(device, block_kv: int, backend=_UNSET) -> bool:
    """DeepGEMM's legacy SM90/SM100/PPU paged-MQA metadata contract."""
    if not _is_cuda_runtime_device(device):
        return False
    dg = _default_backend() if backend is _UNSET else backend
    major = torch.cuda.get_device_capability(device)[0]
    if is_ppu():
        if block_kv == 32:
            return major == 10
        if block_kv == 64:
            return major in (9, 10)
        return True
    if major not in (9, 10):
        return False
    if not fp8_paged_mqa_uses_2d_context_lens(dg):
        return block_kv == 64
    if block_kv == 64:
        return True
    if block_kv == 32:
        return major == 10
    if block_kv == 128:
        return major == 10 and callable(_legacy_mqa_logits_metadata_attr(dg))
    return False


def supports_paged_mqa_logits(
    device,
    block_kv: Optional[int] = None,
    *,
    num_heads: Optional[int] = None,
    backend=_UNSET,
    allow_sm100_legacy_metadata: bool = False,
) -> bool:
    """Whether legacy DeepGEMM SM90/SM100/PPU paged MQA logits accepts ``device``."""
    if not _is_cuda_runtime_device(device):
        return False
    dg = _default_backend() if backend is _UNSET else backend
    has_paged = False
    if dg is not None:
        try:
            _ = dg.fp8_paged_mqa_logits
            has_logits = True
        except AttributeError:
            has_logits = False
        if has_logits:
            try:
                _ = dg.get_legacy_paged_mqa_logits_metadata
                has_paged = True
            except AttributeError:
                try:
                    _ = dg.get_paged_mqa_logits_metadata
                    has_paged = True
                except AttributeError:
                    pass
    if not has_paged or _sm100_needs_triton_fallback(
        device,
        backend=dg,
        allow_sm100_legacy_metadata=allow_sm100_legacy_metadata,
    ):
        return False
    if is_ppu():
        return block_kv is None or deepgemm_supports_block_kv(
            device, block_kv, backend=dg
        )
    cap_major = torch.cuda.get_device_capability(device)[0]
    if cap_major not in (9, 10):
        return False
    if cap_major == 9 and num_heads is not None and int(num_heads) not in (32, 64):
        return False
    return block_kv is None or deepgemm_supports_block_kv(device, block_kv, backend=dg)


def supports_mqa_logits(
    device,
    *,
    num_heads: Optional[int] = None,
    backend=_UNSET,
    allow_sm100_legacy_metadata: bool = False,
) -> bool:
    """Whether legacy DeepGEMM SM90/SM100/PPU MQA logits accepts ``device``."""
    if not _is_cuda_runtime_device(device):
        return False
    dg = _default_backend() if backend is _UNSET else backend
    try:
        _ = dg.fp8_mqa_logits
        has_mqa = True
    except AttributeError:
        has_mqa = False
    if not has_mqa or _sm100_needs_triton_fallback(
        device,
        backend=dg,
        allow_sm100_legacy_metadata=allow_sm100_legacy_metadata,
    ):
        return False
    if is_ppu():
        return True
    cap_major = torch.cuda.get_device_capability(device)[0]
    if cap_major not in (9, 10):
        return False
    if cap_major == 9 and num_heads is not None and int(num_heads) not in (32, 64):
        return False
    return True


_num_sms_cache: dict[int, int] = {}


def get_deepgemm_num_sms(device: Optional[torch.device], *, backend=_UNSET) -> int:
    """Return DeepGEMM's configured SM count or cache physical SM count."""
    dg = _default_backend() if backend is _UNSET else backend
    target = torch.device(device) if device is not None else None
    is_cuda_target = target is not None and target.type == "cuda"
    try:
        getter = dg.get_num_sms
    except AttributeError:
        getter = None
    if callable(getter):
        with torch.cuda.device(target) if is_cuda_target else nullcontext():
            return int(getter())
    dev_idx = (
        int(target.index)
        if is_cuda_target and target.index is not None
        else torch.cuda.current_device()
    )
    if dev_idx in _num_sms_cache:
        return _num_sms_cache[dev_idx]
    cached = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    _num_sms_cache[dev_idx] = cached
    return cached


_get_num_sms = get_deepgemm_num_sms


def _mask_relative_mqa_logits(
    out: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    num_keys: int,
) -> torch.Tensor:
    """Mask out-of-interval and out-of-bounds columns for relative MQA logits."""
    max_seqlen_k = out.shape[1]
    if max_seqlen_k == 0:
        return out
    starts = cu_seqlen_ks.to(device=out.device, dtype=torch.int64).unsqueeze(1)
    ends = cu_seqlen_ke.to(device=out.device, dtype=torch.int64).unsqueeze(1)
    rel = torch.arange(max_seqlen_k, device=out.device, dtype=torch.int64).unsqueeze(0)
    abs_pos = starts + rel
    valid = (
        (abs_pos >= starts) & (abs_pos < ends) & (abs_pos >= 0) & (abs_pos < num_keys)
    )
    out.masked_fill_(~valid, float("-inf"))
    return out


def _slice_relative_mqa_logits(
    out: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    clean_logits: bool,
    max_seqlen_k: int,
) -> torch.Tensor:
    if max_seqlen_k < 0:
        raise ValueError(f"max_seqlen_k must be non-negative, got {max_seqlen_k}")
    rows, cols = out.shape
    starts = cu_seqlen_ks.to(device=out.device, dtype=torch.long).unsqueeze(1)
    ends = cu_seqlen_ke.to(device=out.device, dtype=torch.long).unsqueeze(1)
    if max_seqlen_k == 0:
        if clean_logits:
            positions = torch.arange(cols, device=out.device).unsqueeze(0)
            valid = (positions >= starts) & (positions < ends)
            out.masked_fill_(~valid, float("-inf"))
        return out
    if cols == 0:
        return torch.full(
            (rows, max_seqlen_k),
            float("-inf"),
            dtype=out.dtype,
            device=out.device,
        )
    rel = torch.arange(max_seqlen_k, device=out.device).unsqueeze(0)
    abs_pos = starts + rel
    valid = (abs_pos >= starts) & (abs_pos < ends) & (abs_pos >= 0) & (abs_pos < cols)
    gathered = out.gather(1, abs_pos.clamp(0, cols - 1))
    gathered.masked_fill_(~valid, float("-inf"))
    return gathered


def run_legacy_fp8_mqa_logits(
    backend,
    q_fp8: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    clean_logits: bool = False,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """Invoke legacy ``backend.fp8_mqa_logits`` across 2D/1D DeepGEMM ABIs."""
    device = q_fp8.device
    k_len = k_quant.shape[0]
    ks_dev = cu_seqlen_ks.to(device=device, dtype=torch.int32).contiguous()
    ke_dev = cu_seqlen_ke.to(device=device, dtype=torch.int32).contiguous()
    with torch.cuda.device(device):
        if fp8_paged_mqa_uses_2d_context_lens(backend):
            try:
                out = backend.fp8_mqa_logits(
                    q_fp8.contiguous(),
                    (k_quant.contiguous(), k_scale.contiguous()),
                    w_fold.contiguous(),
                    ks_dev,
                    ke_dev,
                    bool(clean_logits) if max_seqlen_k == 0 else False,
                    max_seqlen_k,
                )
            except TypeError:
                pass
            else:
                if max_seqlen_k > 0 and clean_logits:
                    return _mask_relative_mqa_logits(out, ks_dev, ke_dev, k_len)
                return out
        raw = backend.fp8_mqa_logits(
            q_fp8.contiguous(),
            (k_quant.contiguous(), k_scale.contiguous()),
            w_fold.contiguous(),
            ks_dev,
            ke_dev,
            bool(clean_logits) if max_seqlen_k == 0 else False,
        )
        return _slice_relative_mqa_logits(
            raw,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
            max_seqlen_k=max_seqlen_k,
        )


__all__ = [
    "deepgemm_supports_block_kv",
    "fp8_paged_mqa_uses_2d_context_lens",
    "get_deepgemm_num_sms",
    "get_fp8_paged_mqa_logits_metadata",
    "get_legacy_paged_mqa_schedule_getter",
    "prepare_fp8_paged_mqa_inputs",
    "run_legacy_fp8_mqa_logits",
    "supports_mqa_logits",
    "supports_paged_mqa_logits",
]
