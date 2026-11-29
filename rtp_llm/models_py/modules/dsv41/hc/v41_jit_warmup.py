"""Bounded startup compilation of the delayed V4.1 HC inference paths.

The pinned DeepGEMM 2.8.0 mega_mhc implementation specializes on hidden,
split count, SM count and output modes; M is a runtime argument. The split
planner below mirrors csrc/apis/mega_mhc.hpp and layout/mega_mhc.cuh.
TileKernels norm_fn, split_mixes, sinkhorn, apply_mix and post likewise use
T.dynamic for M; norm_fn needs one launch per reachable split count.
The small-prenorm DG GEMM uses fixed split16, but RTP's Triton reduction has
TOKENS constexpr: every reachable M <= 512 needs its own reduction variant
(<=64 with an explicit TileLang backend). Fused prenorm uses its runtime
wrapper's physical-SM split heuristic, independently of the DeepGEMM budget,
and needs one launch for each reachable split key.

Only disposable copies of HC units/weights are executed. No live pre_mix_out,
predecessor reference, weight tensor cache attribute or KV cache is modified.
This is prefill eager warmup; CUDA graph capture streams still need their own
existing eager preparation for DeepGEMM's per-stream split barriers.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from functools import partial

import torch

from rtp_llm.models_py.modules.dsv41 import dsv4_kernel_jit_warmup as common
from rtp_llm.models_py.modules.dsv41.hc import v41_mega_mhc, v41_prenorm
from rtp_llm.models_py.modules.dsv41.hc.delayed import (
    _SM90_BIG_PRE_MAX_ROWS,
    DelayedHCUnit,
    _big_pre_backend,
    _tile_ops,
    can_fuse_big_pre,
)

_WARMED_KEYS: set[tuple] = set()


def _unit_key(unit):
    if type(unit) is not DelayedHCUnit:
        return None
    if (
        unit.hc_mult != 4
        or unit.dim <= 0
        or (unit.dim * unit.hc_mult) % 256
        or unit.hc_sinkhorn_iters < 1
        or any(
            not math.isfinite(eps) or eps < 0 for eps in (unit.norm_eps, unit.hc_eps)
        )
        or tuple(unit.fn.shape) != (24, unit.dim * 4)
        or tuple(unit.base.shape) != (24,)
        or tuple(unit.scale.shape) != (3,)
        or any(
            t.dtype != torch.float32 or not t.is_contiguous()
            for t in (unit.fn, unit.base, unit.scale)
        )
    ):
        return None
    return (unit.dim, unit.hc_mult, unit.hc_sinkhorn_iters, unit.norm_eps, unit.hc_eps)


def _collect_v41_hc_configs(v4):
    """Collect actual delayed units and in-block seams; never guess by class name."""
    units, pairs = {}, {}
    for module in v4.modules():
        key = _unit_key(module)
        if key is not None:
            units.setdefault(key, module)
        previous = getattr(module, "attn_hc", None)
        next_hc = getattr(module, "ffn_hc", None)
        norm = getattr(module, "ffn_norm", None)
        next_key = _unit_key(next_hc)
        if (
            _unit_key(previous) is None
            or next_key is None
            or previous.dim != 5120
            or next_hc.dim != 5120
            or next_hc._previous_ref is None
            or next_hc._previous_ref() is not previous
            or type(norm).__module__ != "rtp_llm.models_py.modules.base.cuda.norm"
            or type(norm).__name__ != "RMSNorm"
        ):
            continue
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

        if (
            type(norm) is not RMSNorm
            or tuple(norm.weight.shape) != (5120,)
            or norm.weight.dtype != torch.bfloat16
            or not norm.weight.is_contiguous()
            or not math.isfinite(norm.variance_epsilon)
            or norm.variance_epsilon < 0
        ):
            continue
        pairs.setdefault(next_key + (norm.variance_epsilon,), (previous, next_hc, norm))
    return units, pairs


def _mega_num_splits(tokens, hidden, num_sms):
    """Pinned DG nondeterministic heuristic (deterministic mode uses split16)."""
    m_blocks = (tokens + 63) // 64
    k_blocks = hidden // 64
    max_splits = min(64, max(16, num_sms // m_blocks))
    per_split = (k_blocks + max_splits - 1) // max_splits
    return (k_blocks + per_split - 1) // per_split


def _mega_representative_ms(max_m, num_sms, hidden=5120):
    """First M for every reachable split key, bounded without large allocations.

    After ceil(M/64) > num_sms/16 the default split16 branch is stable.
    If DG deterministic mode is already enabled all these launches hit its
    one split16 key. We do not change DG's process-wide runtime policy.
    """
    if max_m <= 0:
        return ()
    if num_sms <= 0 or hidden <= 0 or hidden % 64:
        raise ValueError("Invalid mega_mhc device/hidden geometry")
    max_m = min(int(max_m), 1 << 20)
    max_blocks = min((max_m + 63) // 64, num_sms // 16 + 1)
    seen, representatives = set(), []
    for block in range(1, max_blocks + 1):
        tokens = (block - 1) * 64 + 1
        splits = _mega_num_splits(tokens, hidden, num_sms)
        if splits not in seen:
            seen.add(splits)
            representatives.append(tokens)
    return tuple(representatives)


def _small_prenorm_ms(max_m, capability):
    limit = min(int(max_m), v41_prenorm.max_supported_tokens(capability))
    return tuple(range(1, limit + 1))


def _fused_pre_warmup_specs(max_m: int, k_value: int) -> tuple[tuple[int, int], ...]:
    """Reuse runtime split selection; DG's configured SM budget is unrelated."""
    if max_m <= 0:
        return ()
    _tile_ops()
    fused_pre = importlib.import_module(
        "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.pre_big_fuse"
    )
    seen, specs = set(), []
    for tokens in range(1, int(max_m) + 1, 64):
        splits = fused_pre._compute_num_split(64, k_value, (tokens + 63) // 64)
        if splits not in seen:
            seen.add(splits)
            specs.append((splits, tokens))
        if splits == 1:
            break
    return tuple(specs)


def _fused_pre_splitk_specs(
    max_m: int, k_value: int, device
) -> tuple[tuple[int, int], ...]:
    """One representative M per reachable TileLang split-K specialization.

    The fused pre chain only selects split-K above 64 rows on SM90, and its
    planner keys on ``ceil(M / 32)``; reuse that runtime planner so warmup
    covers exactly the reachable ``n_splits`` values.
    """
    if int(max_m) <= 64:
        return ()
    _tile_ops()
    norm = importlib.import_module(
        "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.norm_fn"
    )
    index = device.index if device.index is not None else torch.cuda.current_device()
    num_sms = norm._tilelang_device_num_sms(index)
    return tuple(
        (norm._tilelang_split_plan(tokens, k_value, num_sms), tokens)
        for tokens in norm._tilelang_representative_ms(
            max_m, k_value, num_sms, min_m=65
        )
    )


def _largebs_representative_ms(
    max_m: int, k_value: int, backend: str, device
) -> tuple[int, ...]:
    """One M per reachable Phase-2 three-kernel split specialization."""
    max_m = min(int(max_m), 512)
    if max_m <= 64:
        return ()
    if backend == "deepgemm":
        _tile_ops()
        fused_pre = importlib.import_module(
            "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.pre_big_fuse"
        )
        seen, representatives = set(), []
        tokens = 65
        while tokens <= max_m:
            splits = fused_pre._compute_num_split(64, k_value, (tokens + 63) // 64)
            if splits not in seen:
                seen.add(splits)
                representatives.append(tokens)
            tokens += 64
        if max_m not in representatives:
            representatives.append(max_m)
        return tuple(representatives)
    _tile_ops()
    norm = importlib.import_module(
        "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.norm_fn"
    )
    index = device.index if device.index is not None else torch.cuda.current_device()
    return norm._tilelang_representative_ms(
        max_m, k_value, norm._tilelang_device_num_sms(index), min_m=65
    )


def _tilelang_norm_ms(max_m, hidden, device, *, use_small):
    min_m = 65 if use_small else 1
    if int(max_m) < min_m:
        return ()
    _tile_ops()
    norm = importlib.import_module(
        "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.ops.norm_fn"
    )
    index = device.index if device.index is not None else torch.cuda.current_device()
    return norm._tilelang_representative_ms(
        max_m, hidden, norm._tilelang_device_num_sms(index), min_m=min_m
    )


def _clone_unit(source, device):
    return DelayedHCUnit(
        source.fn.detach().to(device=device).clone(),
        source.base.detach().to(device=device).clone(),
        source.scale.detach().to(device=device).clone(),
        dim=source.dim,
        hc_mult=source.hc_mult,
        hc_sinkhorn_iters=source.hc_sinkhorn_iters,
        norm_eps=source.norm_eps,
        hc_eps=source.hc_eps,
    )


def _launch_small_prenorm(unit, tokens, device):
    residual = torch.ones((1, tokens, 4, unit.dim), dtype=torch.bfloat16, device=device)
    mixes = v41_prenorm.prenorm(residual, unit.fn, unit.norm_eps)
    if mixes is None:
        raise RuntimeError("V4.1 HC warmup small prenorm rejected a reachable shape")


def _launch_tilelang_norm(unit, tokens, device):
    residual = torch.ones((1, tokens, 4, unit.dim), dtype=torch.bfloat16, device=device)
    _tile_ops().mhc_pre_norm_fn(residual, unit.fn, None, unit.norm_eps, n_splits=1)


def _launch_tilelang_chain(unit, tokens, device, *, include_norm):
    ops = _tile_ops()  # Initializes TileLang/libz3/TVM environment before imports.
    residual = torch.ones((1, tokens, 4, unit.dim), dtype=torch.bfloat16, device=device)
    mixes = (
        ops.mhc_pre_norm_fn(residual, unit.fn, None, unit.norm_eps, n_splits=1)
        if include_norm
        else torch.zeros((1, tokens, 24), dtype=torch.float32, device=device)
    )
    pre, post, comb = ops.mhc_pre_split_mixes(
        mixes, unit.scale, unit.base, 4, 2.0, unit.hc_eps
    )
    comb = ops.sinkhorn_normalize(comb, repeat=unit.hc_sinkhorn_iters, eps=unit.hc_eps)
    # The delayed collapse/final head uses this same apply_mix specialization.
    hidden = ops.mhc_pre_apply_mix(residual, pre)
    ops.mhc_post(hidden, residual, post, comb, out=residual)


def _launch_sm90_mega(pair, tokens, device):
    """Compile the vLLM two-kernel MegaMHC boundary before graph capture."""
    previous, next_hc, norm = pair
    previous.pre_mix_out = torch.full(
        (1, tokens, 4), 0.25, dtype=torch.float32, device=device
    )
    residual = torch.ones((1, tokens, 4, 5120), dtype=torch.bfloat16, device=device)
    hidden = torch.zeros((1, tokens, 5120), dtype=torch.bfloat16, device=device)
    post = torch.full((1, tokens, 4, 1), 0.25, dtype=torch.float32, device=device)
    comb = (
        torch.eye(4, dtype=torch.float32, device=device)
        .expand(1, tokens, 4, 4)
        .contiguous()
    )
    for output_fp8 in (False, True):
        if (
            v41_mega_mhc.try_fused_post_pre(
                hidden, residual, post, comb, previous, next_hc, norm,
                output_fp8=output_fp8,
            )
            is None
        ):
            raise RuntimeError("V4.1 HC warmup SM90 mega_mhc rejected a reachable shape")
        # The decode seam hands over the deferred routed/shared pair instead of the
        # materialized bf16(routed + shared); that is a distinct kernel variant.
        if (
            v41_mega_mhc.try_fused_post_pre(
                hidden,
                residual,
                post,
                comb,
                previous,
                next_hc,
                norm,
                combine=(torch.zeros_like(hidden), torch.zeros_like(hidden)),
                output_fp8=output_fp8,
            )
            is None
        ):
            raise RuntimeError("V4.1 HC warmup SM90 combine rejected a reachable shape")


def _launch_sm90_largebs(pair, tokens, device, *, combine):
    """Compile the Phase-2 three-kernel boundary for one reachable split."""
    previous, next_hc, norm = pair
    previous.pre_mix_out = torch.full(
        (1, tokens, 4), 0.25, dtype=torch.float32, device=device
    )
    residual = torch.ones((1, tokens, 4, 5120), dtype=torch.bfloat16, device=device)
    hidden = torch.zeros((1, tokens, 5120), dtype=torch.bfloat16, device=device)
    post = torch.full((1, tokens, 4, 1), 0.25, dtype=torch.float32, device=device)
    comb = (
        torch.eye(4, dtype=torch.float32, device=device)
        .expand(1, tokens, 4, 4)
        .contiguous()
    )
    kwargs = {}
    if combine:
        kwargs["combine"] = (torch.zeros_like(hidden), torch.zeros_like(hidden))
    if (
        v41_mega_mhc.try_fused_post_pre(
            hidden, residual, post, comb, previous, next_hc, norm, **kwargs
        )
        is None
    ):
        raise RuntimeError(
            "V4.1 HC warmup SM90 three-kernel rejected a reachable shape"
        )


def _warmup_capability(device) -> tuple[int, int]:
    device = torch.device(device)
    if device.type != "cuda":
        # CPU contract tests exercise the dispatch without a GPU.
        return (10, 0)
    return tuple(torch.cuda.get_device_capability(device))


def _fused_pre_row_budget(capability: tuple[int, int]) -> int:
    """Mirror the runtime fused-pre DeepGEMM row budget."""
    if capability[0] == 9:
        return min(_SM90_BIG_PRE_MAX_ROWS, v41_prenorm.configured_max_tokens())
    return v41_prenorm.max_supported_tokens(capability)


def _launch_fused_pre(unit, tokens, device):
    residual = torch.ones((1, tokens, 4, unit.dim), dtype=torch.bfloat16, device=device)
    previous = torch.full((1, tokens, 4), 0.25, dtype=torch.float32, device=device)
    capability = _warmup_capability(device)
    # Mirror the runtime token gate. The tensor-level probe in the serving path
    # cannot run here: contract tests reuse disposable CPU fixtures.
    deepgemm_ok = tokens <= _fused_pre_row_budget(capability)
    _tile_ops().mhc_pre_big_fuse(
        residual,
        unit.fn,
        unit.scale,
        unit.base,
        unit.norm_eps,
        unit.hc_eps,
        unit.hc_eps,
        2.0,
        unit.hc_sinkhorn_iters,
        previous_pre_mix=previous,
        gemm_backend=_big_pre_backend(capability, deepgemm_ok),
    )


def _clone_pair(pair, device):
    from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

    previous, next_hc, norm = pair
    previous, next_hc = _clone_unit(previous, device), _clone_unit(next_hc, device)
    next_hc.set_previous(previous)
    norm = RMSNorm(
        norm.weight.detach().to(device=device).clone(), norm.variance_epsilon
    )
    return previous, next_hc, norm


def _launch_mega(pair, tokens, device):
    previous, next_hc, norm = pair
    previous.pre_mix_out = torch.full(
        (tokens, 4), 0.25, dtype=torch.float32, device=device
    )
    residual = torch.ones((tokens, 4, 5120), dtype=torch.bfloat16, device=device)
    hidden = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=device)
    post = torch.full((tokens, 4, 1), 0.25, dtype=torch.float32, device=device)
    comb = (
        torch.eye(4, dtype=torch.float32, device=device)
        .expand(tokens, 4, 4)
        .contiguous()
    )
    if (
        v41_mega_mhc.try_fused_post_pre(
            hidden, residual, post, comb, previous, next_hc, norm
        )
        is None
    ):
        raise RuntimeError("V4.1 HC warmup mega_mhc rejected a reachable shape")
    v41_mega_mhc.try_fused_post_pre(
        hidden, residual, post, comb, previous, next_hc, norm, output_fp8=True
    )


@torch.inference_mode()
def warmup_v41_hc_jit(v4, *, max_m, device):
    """Warm reachable HC variants before service readiness, outside graph capture."""
    if not common.model_warm_up_enabled():
        return
    device = torch.device(device)
    if not common._is_cuda_device(device) or int(max_m) <= 0:
        return
    if torch.version.hip is not None:
        return
    capability = tuple(torch.cuda.get_device_capability(device))
    arch_major = capability[0]
    if arch_major not in (9, 10):
        return
    common._assert_not_capturing()
    units, pairs = _collect_v41_hc_configs(v4)
    if not units:
        return
    small_enabled = v41_prenorm._has_prenorm_gemm()
    # The installed DG exports mega_mhc on Hopper too, but its kernel is SM100
    # only. Hopper supports the separate small-token prenorm primitive.
    mega_enabled = (
        arch_major == 10 and bool(pairs) and v41_mega_mhc._get_mega_mhc() is not None
    )
    sm90_mega_enabled = (
        capability == (9, 0)
        and bool(pairs)
        and v41_mega_mhc._get_sm90_mega_mhc() is not None
    )
    sm90_largebs_enabled = (
        capability == (9, 0)
        and device.type == "cuda"
        and int(max_m) > 64
        and bool(pairs)
        and v41_mega_mhc._get_sm90_largebs_mega_mhc() is not None
    )
    largebs_backend = ""
    largebs_ms: dict[tuple, tuple[int, ...]] = {}
    if sm90_largebs_enabled:
        largebs_module = v41_mega_mhc._get_sm90_largebs_mega_mhc()
        largebs_backend = largebs_module._select_gemm_backend()
        largebs_ms = {
            config: _largebs_representative_ms(
                min(int(max_m), largebs_module.MAX_TOKENS),
                source[1].dim * source[1].hc_mult,
                largebs_backend,
                device,
            )
            for config, source in pairs.items()
            if source[1].dim == 5120
        }
    mega_num_sms = common._get_deep_gemm_num_sms(device) if mega_enabled else 0
    fused_enabled = can_fuse_big_pre()
    fused_deepgemm = fused_enabled and v41_prenorm.configured_max_tokens() > 64
    # SM90 falls back to the TileLang split-K planner only when DeepGEMM is
    # not installed (or an explicit TileLang split-K backend is selected).
    dg_pre_available = (
        v41_prenorm._has_prenorm_gemm() and v41_prenorm.configured_max_tokens() > 64
    )
    fused_splitk = (
        fused_enabled
        and arch_major == 9
        and _big_pre_backend(capability, dg_pre_available) == "tilelang_splitk"
    )
    small_ms = _small_prenorm_ms(max_m, capability) if small_enabled else ()
    mega_ms = _mega_representative_ms(int(max_m), mega_num_sms) if mega_enabled else ()
    deepgemm_max_m = (
        min(int(max_m), _SM90_BIG_PRE_MAX_ROWS) if arch_major == 9 else int(max_m)
    )
    fused_specs = {
        config: _fused_pre_warmup_specs(deepgemm_max_m, source.dim * source.hc_mult)
        for config, source in units.items()
        if fused_deepgemm and source.dim == 5120
    }
    splitk_specs = {
        config: _fused_pre_splitk_specs(
            min(int(max_m), 512), source.dim * source.hc_mult, device
        )
        for config, source in units.items()
        if fused_splitk and source.dim == 5120
    }
    tile_ms = {
        config: _tilelang_norm_ms(
            max_m,
            source.dim * source.hc_mult,
            device,
            use_small=small_enabled and source.dim == 5120,
        )
        for config, source in units.items()
    }
    stream = torch.cuda.current_stream(device)
    key = (
        str(device),
        stream.cuda_stream,
        tuple(sorted(units)),
        tuple(sorted(pairs)),
        int(max_m),
        small_ms,
        mega_ms,
        mega_num_sms,
        tuple(sorted(fused_specs.items())),
        tuple(sorted(splitk_specs.items())),
        tuple(sorted(tile_ms.items())),
        fused_enabled,
        fused_splitk,
        sm90_mega_enabled,
        sm90_largebs_enabled,
        largebs_backend,
        tuple(sorted(largebs_ms.items())),
        os.environ.get("DSV4_MHC_PRE_GEMM_BACKEND", ""),
    )
    if key in _WARMED_KEYS:
        return
    logging.info(
        "[V41 HC] JIT warmup: small M=%s mega M=%s largebs M=%s configs=%d seams=%d",
        small_ms,
        mega_ms,
        largebs_ms,
        len(units),
        len(pairs),
    )

    def launch():
        for config, source in units.items():
            unit = _clone_unit(source, device)
            use_small = small_enabled and unit.dim == 5120
            if use_small:
                for tokens in small_ms:
                    # The runtime wrapper contains both the DG GEMM and its
                    # Triton reduction. Only known transient compile errors
                    # receive either existing retry policy.
                    detail = f"config={config} m={tokens} split16"
                    common._run_triton_warmup_launch_with_retry(
                        "V41 HC prenorm",
                        detail,
                        partial(
                            common._run_deepgemm_warmup_launch_with_retry,
                            "V41 HC prenorm",
                            detail,
                            partial(_launch_small_prenorm, unit, tokens, device),
                            device=device,
                        ),
                        device=device,
                    )
            norm_ms = tile_ms[config]
            common._run_tilelang_warmup_launch_with_retry(
                "V41 HC TileLang",
                f"config={config}",
                partial(
                    _launch_tilelang_chain,
                    unit,
                    norm_ms[0] if norm_ms else 1,
                    device,
                    include_norm=bool(norm_ms),
                ),
                device=device,
            )
            for tokens in norm_ms[1:]:
                common._run_tilelang_warmup_launch_with_retry(
                    "V41 HC TileLang prenorm",
                    f"config={config} m={tokens}",
                    partial(_launch_tilelang_norm, unit, tokens, device),
                    device=device,
                )
            if fused_enabled and unit.dim == 5120:
                fused_ms = {tokens for _, tokens in fused_specs.get(config, ())}
                fused_ms.update(tokens for _, tokens in splitk_specs.get(config, ()))
                if not fused_deepgemm:
                    # Explicit TileLang backend: DG only at M<=64, followed
                    # by the runtime-M TileLang single-split specialization.
                    if use_small:
                        fused_ms.add(1)
                    if int(max_m) > 64:
                        fused_ms.add(65)
                for tokens in sorted(fused_ms):
                    common._run_tilelang_warmup_launch_with_retry(
                        "V41 HC fused pre",
                        f"config={config} m={tokens}",
                        partial(_launch_fused_pre, unit, tokens, device),
                        device=device,
                    )
            del unit
            common._sync_cuda(device)
            common._release_cuda_cache(device)
        if mega_enabled:
            for config, source in pairs.items():
                pair = _clone_pair(source, device)
                for tokens in mega_ms:
                    common._run_deepgemm_warmup_launch_with_retry(
                        "V41 mega_mhc",
                        f"config={config} m={tokens}",
                        partial(_launch_mega, pair, tokens, device),
                        device=device,
                    )
                del pair
                common._sync_cuda(device)
                common._release_cuda_cache(device)
        if sm90_mega_enabled:
            for config, source in pairs.items():
                pair = _clone_pair(source, device)
                # T<16, 16<=T<=24, and 25<=T<=64 select distinct SM90 two-kernel
                # regimes (4-col TileLang, 1-warp N=24 TileLang, and coalesced
                # post+collapse + DeepGEMM split-80 / 12-col TileLang).
                for tokens in (1, 16, 25):
                    if tokens > min(int(max_m), 64):
                        continue
                    detail = f"config={config} m={tokens} vllm-two-kernel"
                    launch_step = partial(_launch_sm90_mega, pair, tokens, device)
                    if tokens >= 25 and small_enabled:
                        launch_step = partial(
                            common._run_deepgemm_warmup_launch_with_retry,
                            "V41 SM90 mega_mhc",
                            detail,
                            launch_step,
                            device=device,
                        )
                    common._run_tilelang_warmup_launch_with_retry(
                        "V41 SM90 mega_mhc",
                        detail,
                        launch_step,
                        device=device,
                    )
                del pair
                common._sync_cuda(device)
                common._release_cuda_cache(device)
        if sm90_largebs_enabled:
            for config, source in pairs.items():
                tokens_ms = largebs_ms.get(config, ())
                if not tokens_ms:
                    continue
                pair = _clone_pair(source, device)
                for tokens in tokens_ms:
                    # The plain and deferred-combine seams share the projection
                    # and epilogue specializations but not the post kernel.
                    for combine in (False, True):
                        detail = (
                            f"config={config} m={tokens} three-kernel "
                            f"combine={combine} backend={largebs_backend}"
                        )
                        launch_step = partial(
                            _launch_sm90_largebs,
                            pair,
                            tokens,
                            device,
                            combine=combine,
                        )
                        if largebs_backend == "deepgemm":
                            launch_step = partial(
                                common._run_deepgemm_warmup_launch_with_retry,
                                "V41 SM90 largebs mHC",
                                detail,
                                launch_step,
                                device=device,
                            )
                        common._run_tilelang_warmup_launch_with_retry(
                            "V41 SM90 largebs mHC",
                            detail,
                            launch_step,
                            device=device,
                        )
                del pair
                common._sync_cuda(device)
                common._release_cuda_cache(device)

    # Shared compilation cache, isolated temporary compiler files and retry
    # behavior match the established V4 startup warmups.
    with torch.cuda.device(device):
        common._run_deepgemm_warmup_launches_serialized("V41 HC", launch)
    _WARMED_KEYS.add(key)
    logging.info("[V41 HC] JIT warmup complete")


__all__ = ["warmup_v41_hc_jit"]
