# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/index.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch
import triton

from rtp_llm.models_py.triton_kernels.fla.utils import tensor_cache

_MAX_STATIC_B1_CHUNKS = 4096
_IS_HIP = torch.version.hip is not None
_B1_CHUNK_INDICES_CACHE: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_PINNED_STAGING_POOL: dict[
    tuple[int, torch.dtype], list[tuple[torch.Tensor, torch.cuda.Event]]
] = {}
_PINNED_OFFSET_POOL: dict[
    tuple[int, torch.dtype], list[tuple[torch.Tensor, torch.cuda.Event]]
] = {}
_CHUNK_INDICES_CACHE: list[tuple[torch.Tensor, int, torch.Tensor]] = []
_LAST_CHUNK_INDICES: tuple[Optional[torch.Tensor], int, Optional[torch.Tensor]] = (
    None,
    0,
    None,
)
_CHUNK_OFFSETS_CACHE: list[tuple[torch.Tensor, int, torch.Tensor]] = []
_FAST_KERNEL_CACHE: dict[tuple, tuple] = {}


def can_fast_launch_triton() -> bool:
    if _IS_HIP:
        return False
    runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    if runtime_knobs is not None and (
        getattr(runtime_knobs, "interpret", False)
        or getattr(runtime_knobs, "debug", False)
    ):
        return False
    return True


def _build_cached_launcher(ck) -> tuple | None:
    run_obj = getattr(ck, "_run", None)
    if run_obj is None:
        run_obj = getattr(ck, "run", None)
    if run_obj is None or not hasattr(run_obj, "launch"):
        return None
    if getattr(run_obj, "global_scratch_size", 0) != 0:
        return None
    if getattr(run_obj, "profile_scratch_size", 0) != 0:
        return None
    if getattr(run_obj, "gsan_enabled", False):
        return None
    cu_fn = getattr(ck, "function", None)
    packed_meta = getattr(ck, "packed_metadata", None)
    if cu_fn is None or packed_meta is None:
        return None
    coop = run_obj.launch_cooperative_grid
    pdl = run_obj.launch_pdl
    launch_fn = run_obj.launch
    if hasattr(run_obj, "arg_annotations") and hasattr(run_obj, "kernel_signature"):
        return (
            1,
            ck,
            launch_fn,
            cu_fn,
            coop,
            pdl,
            packed_meta,
            run_obj.arg_annotations,
            run_obj.kernel_signature,
        )
    return (
        0,
        ck,
        launch_fn,
        cu_fn,
        coop,
        pdl,
        packed_meta,
    )


def fast_launch_triton_kernel(
    kernel_obj,
    cache_key: tuple,
    gx: int,
    gy: int,
    gz: int,
    stream: int,
    args_tuple: tuple,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> None:
    """Launch a Triton kernel via cached C-launcher, compiling once on cache miss."""
    entry = _FAST_KERNEL_CACHE.get(cache_key)
    if entry is not None and not _IS_HIP:
        runtime_knobs = triton.knobs.runtime
        if not (runtime_knobs.interpret or runtime_knobs.debug):
            enter_hook = runtime_knobs.launch_enter_hook
            exit_hook = runtime_knobs.launch_exit_hook
            has_enter = enter_hook is not None and bool(
                getattr(enter_hook, "calls", True)
            )
            has_exit = exit_hook is not None and bool(getattr(exit_hook, "calls", True))
            if has_enter:
                launch_meta = entry[1].launch_metadata(
                    (gx, gy, gz), stream, *args_tuple
                )
                enter_arg = enter_hook
            else:
                launch_meta = None
                enter_arg = None
            exit_arg = exit_hook if has_exit else None

            if entry[0] == 0:
                entry[2](
                    gx,
                    gy,
                    gz,
                    stream,
                    entry[3],
                    entry[4],
                    entry[5],
                    None,
                    None,
                    entry[6],
                    launch_meta,
                    enter_arg,
                    exit_arg,
                    *args_tuple,
                )
                return
            entry[2](
                gx,
                gy,
                gz,
                stream,
                entry[3],
                entry[4],
                entry[5],
                entry[6],
                launch_meta,
                enter_arg,
                exit_arg,
                None,
                None,
                entry[7],
                entry[8],
                args_tuple,
            )
            return

    jit_fn = kernel_obj
    while not isinstance(jit_fn, triton.runtime.JITFunction) and hasattr(jit_fn, "fn"):
        jit_fn = jit_fn.fn
    if hasattr(jit_fn, "arg_names"):
        assert len(args_tuple) == len(jit_fn.arg_names), (
            f"Triton kernel arg count mismatch for {jit_fn}: "
            f"expected {len(jit_fn.arg_names)}, got {len(args_tuple)}"
        )
    launch_kwargs = {}
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages
    ck = jit_fn[(gx, gy, gz)](*args_tuple, **launch_kwargs)
    if can_fast_launch_triton() and ck is not None and hasattr(jit_fn, "arg_names"):
        built = _build_cached_launcher(ck)
        if built is not None:
            _FAST_KERNEL_CACHE[cache_key] = built


def _get_static_b1_chunk_indices(
    total: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    table = _B1_CHUNK_INDICES_CACHE.get(key)
    if table is None:
        with torch.inference_mode(False):
            table = torch.zeros((_MAX_STATIC_B1_CHUNKS, 2), dtype=dtype, device=device)
            table[:, 1] = torch.arange(
                _MAX_STATIC_B1_CHUNKS, dtype=dtype, device=device
            )
        _B1_CHUNK_INDICES_CACHE[key] = table
    return table[:total]


def _build_chunk_indices_from_cu_list(
    cu: list[int],
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    num_seqs = len(cu) - 1
    if num_seqs <= 0:
        return torch.empty((0, 2), dtype=dtype, device=device)
    if num_seqs == 1:
        seq_len = cu[1] - cu[0]
        total = (seq_len + chunk_size - 1) // chunk_size
        if total <= 0:
            return torch.empty((0, 2), dtype=dtype, device=device)
        if device.type == "cuda" and total <= _MAX_STATIC_B1_CHUNKS:
            return _get_static_b1_chunk_indices(total, device, dtype)

    nums = [
        ((cu[i + 1] - cu[i]) + chunk_size - 1) // chunk_size for i in range(num_seqs)
    ]
    total = sum(nums)
    if total <= 0:
        return torch.empty((0, 2), dtype=dtype, device=device)

    seq_ids: list[int] = []
    chunk_ids: list[int] = []
    for seq_idx, n in enumerate(nums):
        if n > 0:
            seq_ids.extend([seq_idx] * n)
            chunk_ids.extend(range(n))

    with torch.inference_mode(False):
        seq_col = torch.tensor(seq_ids, dtype=dtype, device="cpu")
        chunk_col = torch.tensor(chunk_ids, dtype=dtype, device="cpu")
        if device.type != "cuda":
            return torch.stack((seq_col, chunk_col), dim=1).to(device=device)

        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        key = (dev_idx, dtype)
        pool = _PINNED_STAGING_POOL.setdefault(key, [])
        slot_buf = None
        slot_ev = None
        for buf, ev in pool:
            if buf.shape[0] >= total and ev.query():
                slot_buf, slot_ev = buf, ev
                break
        if slot_buf is None:
            cap = max(total, 1024)
            slot_buf = torch.empty((cap, 2), dtype=dtype, device="cpu", pin_memory=True)
            slot_ev = torch.cuda.Event()
            if len(pool) < 8:
                pool.append((slot_buf, slot_ev))
        view = slot_buf[:total]
        torch.stack((seq_col, chunk_col), dim=1, out=view)
        gpu_out = view.to(device=device, non_blocking=True)
        slot_ev.record(torch.cuda.current_stream(dev_idx))
        return gpu_out


def _cache_chunk_indices(
    cu_seqlens: torch.Tensor, chunk_size: int, result: torch.Tensor
) -> None:
    global _LAST_CHUNK_INDICES
    _LAST_CHUNK_INDICES = (cu_seqlens, chunk_size, result)
    for i, (cached_cu, cached_cs, _) in enumerate(_CHUNK_INDICES_CACHE):
        if cached_cu is cu_seqlens and cached_cs == chunk_size:
            _CHUNK_INDICES_CACHE[i] = (cu_seqlens, chunk_size, result)
            return
    if len(_CHUNK_INDICES_CACHE) >= 8:
        _CHUNK_INDICES_CACHE.pop(0)
    _CHUNK_INDICES_CACHE.append((cu_seqlens, chunk_size, result))


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


def prepare_chunk_indices_from_host(
    host_cu_seqlens: torch.Tensor,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype | None = None,
    device_cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute chunk_indices from a CPU cu_seqlens mirror without device sync."""
    target_dtype = dtype if dtype is not None else host_cu_seqlens.dtype
    if device_cu_seqlens is not None:
        last_cu, last_cs, last_res = _LAST_CHUNK_INDICES
        if (
            device_cu_seqlens is last_cu
            and chunk_size == last_cs
            and last_res is not None
        ):
            return last_res
    result = _build_chunk_indices_from_cu_list(
        host_cu_seqlens.tolist(), chunk_size, device, target_dtype
    )
    if device_cu_seqlens is not None:
        _cache_chunk_indices(device_cu_seqlens, chunk_size, result)
    return result


def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.LongTensor:
    global _LAST_CHUNK_INDICES
    last_cu, last_cs, last_res = _LAST_CHUNK_INDICES
    if cu_seqlens is last_cu and chunk_size == last_cs and last_res is not None:
        return last_res
    for i in range(len(_CHUNK_INDICES_CACHE) - 1, -1, -1):
        cached_cu, cached_cs, cached_res = _CHUNK_INDICES_CACHE[i]
        if cached_cu is cu_seqlens and cached_cs == chunk_size:
            _LAST_CHUNK_INDICES = (cu_seqlens, chunk_size, cached_res)
            return cached_res

    result = _build_chunk_indices_from_cu_list(
        cu_seqlens.tolist(), chunk_size, cu_seqlens.device, cu_seqlens.dtype
    )
    _cache_chunk_indices(cu_seqlens, chunk_size, result)
    return result


def prepare_chunk_offsets_from_host(
    host_cu_seqlens: torch.Tensor,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype | None = None,
    device_cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute chunk_offsets from a CPU cu_seqlens mirror without device sync."""
    target_dtype = dtype if dtype is not None else host_cu_seqlens.dtype
    if device_cu_seqlens is not None:
        for i in range(len(_CHUNK_OFFSETS_CACHE) - 1, -1, -1):
            cached_cu, cached_cs, cached_res = _CHUNK_OFFSETS_CACHE[i]
            if cached_cu is device_cu_seqlens and cached_cs == chunk_size:
                return cached_res
    cu = host_cu_seqlens.tolist()
    offsets = [0]
    for i in range(len(cu) - 1):
        offsets.append(
            offsets[-1] + ((cu[i + 1] - cu[i]) + chunk_size - 1) // chunk_size
        )
    with torch.inference_mode(False):
        if device.type != "cuda":
            result = torch.tensor(offsets, dtype=target_dtype, device=device)
        else:
            n = len(offsets)
            dev_idx = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            key = (dev_idx, target_dtype)
            pool = _PINNED_OFFSET_POOL.setdefault(key, [])
            slot_buf = None
            slot_ev = None
            for buf, ev in pool:
                if buf.shape[0] >= n and ev.query():
                    slot_buf, slot_ev = buf, ev
                    break
            if slot_buf is None:
                cap = max(n, 256)
                slot_buf = torch.empty(
                    cap, dtype=target_dtype, device="cpu", pin_memory=True
                )
                slot_ev = torch.cuda.Event()
                if len(pool) < 8:
                    pool.append((slot_buf, slot_ev))
            view = slot_buf[:n]
            view.copy_(torch.tensor(offsets, dtype=target_dtype, device="cpu"))
            result = view.to(device=device, non_blocking=True)
            slot_ev.record(torch.cuda.current_stream(dev_idx))
    if device_cu_seqlens is not None:
        if len(_CHUNK_OFFSETS_CACHE) >= 8:
            _CHUNK_OFFSETS_CACHE.pop(0)
        _CHUNK_OFFSETS_CACHE.append((device_cu_seqlens, chunk_size, result))
    return result


def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.LongTensor:
    for i in range(len(_CHUNK_OFFSETS_CACHE) - 1, -1, -1):
        cached_cu, cached_cs, cached_res = _CHUNK_OFFSETS_CACHE[i]
        if cached_cu is cu_seqlens and cached_cs == chunk_size:
            return cached_res
    result = torch.cat(
        [
            torch.zeros((1,), dtype=cu_seqlens.dtype, device=cu_seqlens.device),
            triton.cdiv(prepare_lens(cu_seqlens), chunk_size),
        ]
    ).cumsum(-1)
    if len(_CHUNK_OFFSETS_CACHE) >= 8:
        _CHUNK_OFFSETS_CACHE.pop(0)
    _CHUNK_OFFSETS_CACHE.append((cu_seqlens, chunk_size, result))
    return result
