"""Startup warmup for V4.1 local kernels (MXFP8 group32 and FP4 KV).

Run from model initialization, including the second initialization that binds
the real cache. Dummy launches use private outputs; model weights and KV data
are never overwritten. The ordinary startup request is still responsible for
the complete forward/collective path.
"""

from __future__ import annotations

import logging
import os
import time
from functools import partial

import torch
from rtp_llm.device.device_type import is_cuda
from rtp_llm.models_py.modules.dsv41 import dsv4_kernel_jit_warmup as common
from rtp_llm.utils.warmup import model_warm_up_enabled

_DENSE_WARMED: set[tuple] = set()
_SHARED_WARMED: set[tuple] = set()
_ENGRAM_WARMED: set[tuple] = set()
_DECODE_QUERY_WARMED: set[tuple] = set()
_MEGA_WARMED: set[tuple] = set()


@torch.inference_mode()
def warmup_v41_mega_jit(model, *, max_m, device, decode):
    """Warm native module loading and reachable GEMM/insert specializations.

    Ordinary model warmup switches and ``DSV41_MEGA_ATTENTION=0`` disable these launches.
    Every launch uses private KV/output allocations. Include the CUDA stream
    and the real SWA page size so later cache binding cannot reuse an incomplete
    pre-cache warmup entry.
    """
    if (
        not model_warm_up_enabled()
        or os.environ.get("DSV41_MEGA_ATTENTION", "1") != "1"
        or not common._is_cuda_device(device)
        or max_m <= 0
    ):
        return
    common._assert_not_capturing()
    from rtp_llm.models_py.modules.dsv41.chunk_env import FLASH_MLA_SPARSE_Q_CHUNK
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_mega_attention
    from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import pool_entry_count
    from rtp_llm.models_py.modules.dsv41.kv_cache_utils import swa_region_for_layer

    max_m = int(max_m) if decode else min(int(max_m), FLASH_MLA_SPARSE_Q_CHUNK)
    cache = getattr(model, "kv_cache", None)
    stream = torch.cuda.current_stream(device).cuda_stream
    sms = common._get_deep_gemm_num_sms(device)
    pending = {}
    for name, attn in model.named_modules():
        state = getattr(attn, "_mega_attention", None)
        if state is None:
            continue
        entries = 32
        if decode and cache is not None:
            tag = swa_region_for_layer(cache, attn.layer_id)
            base = cache.get_layer_cache(attn.layer_id, tag).kv_cache_base
            if base is None or base.ndim != 2:
                raise RuntimeError("Mega attention warmup requires allocated SWA pages")
            entries = pool_entry_count(cache, tag)
            if entries is None:
                entries = base.shape[1] * base.element_size() // 528
        grid = tuple(
            sorted(
                set(_dense_m_grid(max_m, state.heads * 512, attn.wq_b.K, sms))
                | set(
                    _dense_m_grid(
                        max_m, attn.o_lora_rank, 4096, sms, groups=state.groups
                    )
                )
                | set(_dense_m_grid(max_m, attn.wo_b.N, attn.wo_b.K, sms))
            )
        )
        key = (
            str(device),
            stream,
            decode,
            entries,
            grid,
            state.heads,
            state.groups,
            attn.wq_b.K,
            attn.o_lora_rank,
            attn.window_size,
            attn.index_topk if attn.compress_ratio else 0,
            attn.wo_b.N,
            attn.wo_b.K,
            os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto"),
        )
        if key not in _MEGA_WARMED:
            pending.setdefault(key, (name, attn, entries, grid))

    def launch():
        for key, (name, attn, entries, grid) in pending.items():
            for rows in grid:

                def call():
                    if not _v41_mega_attention.warmup(
                        attn, rows=rows, decode=decode, swa_entries=entries
                    ):
                        raise RuntimeError("Mega attention rejected its startup warmup")

                common._run_deepgemm_warmup_launch_with_retry(
                    "DSV41 MegaAttention",
                    f"{name} M={rows}",
                    partial(
                        common._run_triton_warmup_launch_with_retry,
                        "DSV41 MegaAttention",
                        f"{name} M={rows}",
                        call,
                        device=device,
                    ),
                    device=device,
                )
            common._sync_cuda(device)
            _MEGA_WARMED.add(key)
            logging.info(
                "[DSV41 MegaAttention] %s decode=%s SWA_entries=%d M=%s ready",
                name,
                decode,
                entries,
                grid,
            )

    if pending:
        common._run_deepgemm_warmup_launches_serialized("DSV41 MegaAttention", launch)


def collect_v41_dense_shapes(model):
    """Keep MXFP8 separate from V4's group128 FP8/FP4 scale contracts."""
    linears, outputs = {}, {}
    for name, module in model.named_modules():
        if type(module).__name__ == "V41MXFP8Linear":
            key = (int(module.N), int(module.K))
            linears.setdefault(key, (name, module))
        if type(module).__name__ == "AttentionV41FP8":
            weight = getattr(module, "_wo_a_stk_w", None)
            if isinstance(weight, torch.Tensor):
                key = tuple(int(dim) for dim in weight.shape)
                outputs.setdefault(key, (name, module))
    return linears, outputs


def _dense_m_grid(max_m, n, k, num_sms, groups=1):
    # Share V4's exhaustive heuristic-layout scan, but launch the actual V41
    # wrapper: it supplies recipe=(1,1,32), including the activation quantizer.
    grid = set(
        common._generate_dense_gemm_warmup_m_grid(
            max_m=max_m,
            n_value=n,
            k_value=k,
            kind="v41_fp8_batched" if groups > 1 else "v41_fp8",
            num_sms=num_sms,
            num_groups=groups,
        )
    )
    # Quantization dispatch and Triton alignment variants are independent of
    # the GEMM layout. Cover both sides of the 4M-element v2 threshold.
    threshold = (4 * 1024 * 1024 + k - 1) // k
    grid.update(
        m for m in (1, 2, 3, 4, 16, 17, threshold - 1, threshold) if 0 < m <= max_m
    )
    return tuple(sorted(grid))


def _sm90_dense_m_grid(max_m, k):
    """Exercise RTP quantization specializations, not SM100 GEMM heuristics.

    The wrapper launches cover RTP's
    packed-scale alignment and both quantizer dispatch branches. Full scheduler
    capacity is not a GEMM compile key: materializing its output can consume
    several GiB in addition to the already allocated weights and KV cache.
    """
    threshold = (4 * 1024 * 1024 + k - 1) // k
    return tuple(
        sorted(
            m
            for m in {
                1,
                2,
                3,
                4,
                16,
                17,
                511,
                512,
                threshold - 1,
                threshold,
                min(int(max_m), max(4096, threshold)),
            }
            if 0 < m <= max_m
        )
    )


def _run_sm90_dense_warmup_serialized(launch):
    """Bound concurrent native SM90 compiler load."""
    import fcntl

    path = os.path.join("/tmp", f"rtp_llm_dsv41_deepgemm_warmup_{os.getuid()}.lock")
    with open(path, "a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            launch()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _sm90_deepgemm_m_grid(max_m, k):
    """Cover block32 SM90 M-tile boundaries within bounded real launch sizes.

    Its candidates are M16/M32 only for small rows, then M64/M128/M256.
    Wave-count/layout changes therefore occur at multiples of 64 after M32.
    The service still eagerly warms each CUDA-graph shape before capture.
    Do not materialize a scheduler's million-token capacity during JIT warmup.
    """
    base = set(_sm90_dense_m_grid(max_m, k))
    if not base:
        return ()
    limit = max(base)
    base.update(m for m in (16, 17, 32, 33) if m <= limit)
    for m in range(64, limit + 1, 64):
        base.add(m)
        if m + 1 <= limit:
            base.add(m + 1)
    return tuple(sorted(base))


def _sm90_backend(adapter):
    backend = getattr(adapter, "backend", "deepgemm")
    return backend if isinstance(backend, str) else "deepgemm"


@torch.inference_mode()
def warmup_v41_dense_jit(model, *, max_m, device):
    if not model_warm_up_enabled() or not common._is_cuda_device(device) or max_m <= 0:
        return
    common._assert_not_capturing()
    linears, outputs = collect_v41_dense_shapes(model)
    sm90 = is_cuda() and torch.cuda.get_device_capability(device) == (9, 0)
    if sm90:
        # SM90 uses a grouped native DeepGEMM WO_A, never SM100's stacked DeepGEMM
        # kernel. Retain validation for older per-group owners/fixtures.
        for (groups, n, k), (name, attn) in outputs.items():
            if getattr(attn, "_sm90_wo_a", None) is not None:
                continue
            fallback = getattr(attn, "_wo_a_groups_v41", ())
            if len(fallback) != groups or any(
                getattr(linear, "_sm90_linear", None) is None for linear in fallback
            ):
                raise RuntimeError(
                    f"SM90 output projection has no DeepGEMM fallback: {name}"
                )
        for _, (name, module) in linears.items():
            if getattr(module, "_sm90_linear", None) is None:
                raise RuntimeError(
                    f"SM90 V41 dense projection has no DeepGEMM adapter: {name}"
                )
    sms = 0 if sm90 else common._get_deep_gemm_num_sms(device)
    key = (
        str(device),
        max_m,
        tuple(sorted(linears)),
        tuple(sorted(outputs)),
        sms,
        "sm90" if sm90 else "deepgemm",
        # Equal shapes do not imply equal JIT kernels after an opt-in SM90
        # backend switch in the same process. Key by instantiated adapters,
        # not the current environment (which may have changed since loading).
        (
            tuple(
                (
                    shape,
                    type(module._sm90_linear).__name__,
                    _sm90_backend(module._sm90_linear),
                )
                for shape, (_, module) in sorted(linears.items())
            )
            if sm90
            else ()
        ),
        (
            tuple(
                (
                    shape,
                    type(getattr(attn, "_sm90_wo_a", None)).__name__,
                    _sm90_backend(getattr(attn, "_sm90_wo_a", None)),
                )
                for shape, (_, attn) in sorted(outputs.items())
            )
            if sm90
            else ()
        ),
        os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto"),
    )
    if key in _DENSE_WARMED:
        return

    def launch():
        for (n, k), (name, module) in linears.items():
            native_sm90 = sm90 and _sm90_backend(module._sm90_linear) == "deepgemm"
            grid = (
                (_sm90_deepgemm_m_grid if native_sm90 else _sm90_dense_m_grid)(max_m, k)
                if sm90
                else _dense_m_grid(max_m, n, k, sms)
            )
            logging.info(
                "[DSV41 DenseGEMM] %s N=%d K=%d M=%s recipe=32 backend=%s",
                name,
                n,
                k,
                grid,
                f"{_sm90_backend(module._sm90_linear)}_sm90" if sm90 else "deepgemm",
            )
            launch_with_retry = (
                common._run_triton_warmup_launch_with_retry
                if sm90 and not native_sm90
                else common._run_deepgemm_warmup_launch_with_retry
            )
            for m in grid:
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                launch_with_retry(
                    "DSV41 DenseGEMM",
                    f"{name} M={m}",
                    partial(module, x),
                    device=device,
                )
                del x
            if sm90:
                adapter = module._sm90_linear
                orig_forward = getattr(adapter, "_sm90_small_m_orig_forward", None)
                if orig_forward is not None:
                    fallback_ms = tuple(m for m in (16, 32, 64) if m <= max_m)
                    if fallback_ms:
                        saved_forward = adapter._forward
                        adapter._forward = orig_forward
                        try:
                            for m in fallback_ms:
                                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                                common._run_deepgemm_warmup_launch_with_retry(
                                    "DSV41 DenseGEMM fallback",
                                    f"{name} M={m}",
                                    partial(module, x),
                                    device=device,
                                )
                                del x
                        finally:
                            adapter._forward = saved_forward
            common._sync_cuda(device)
            common._release_cuda_cache(device)
        if sm90:
            for (groups, n, k), (name, attn) in outputs.items():
                grouped = getattr(attn, "_sm90_wo_a", None)
                if grouped is None:
                    continue  # Legacy per-group modules were warmed above.
                native_sm90 = _sm90_backend(grouped) == "deepgemm"
                grid = (_sm90_deepgemm_m_grid if native_sm90 else _sm90_dense_m_grid)(
                    max_m, k
                )
                logging.info(
                    "[DSV41 GroupedWOA] %s G=%d N=%d K=%d M=%s backend=%s_sm90",
                    name,
                    groups,
                    n,
                    k,
                    grid,
                    _sm90_backend(grouped),
                )
                for m in grid:
                    x = torch.zeros(
                        (m, attn.n_heads, attn.head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    freqs = torch.ones(
                        (m, attn.rope_head_dim // 2),
                        dtype=torch.complex64,
                        device=device,
                    )
                    launch_with_retry = (
                        common._run_deepgemm_warmup_launch_with_retry
                        if native_sm90
                        else common._run_triton_warmup_launch_with_retry
                    )
                    launch_with_retry(
                        "DSV41 GroupedWOA",
                        f"{name} M={m}",
                        partial(grouped, x, freqs),
                        device=device,
                    )
                    del x, freqs
                common._sync_cuda(device)
                common._release_cuda_cache(device)
            # Do not prepare the unused SM100 output-quant epilogue.
            return
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_output_projection

        for (groups, n, k), (name, attn) in outputs.items():
            quantized_ready = _v41_output_projection.warmup_quantized_output(
                attn._wo_a_stk_w, attn._wo_a_stk_s
            )
            logging.info("[DSV41 WoAQuant] %s startup ready=%s", name, quantized_ready)
            grid = _dense_m_grid(max_m, n, k, sms, groups)
            logging.info("[DSV41 BatchedFP8Einsum] %s M=%s recipe=32", name, grid)
            for m in grid:
                x = torch.zeros(
                    (m, attn.n_heads, attn.head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                freqs = torch.ones(
                    (m, attn.rope_head_dim // 2), dtype=torch.complex64, device=device
                )
                if _v41_output_projection.is_supported(
                    x, freqs, attn._wo_a_stk_w, attn._wo_a_stk_s
                ):
                    common._run_deepgemm_warmup_launch_with_retry(
                        "DSV41 BatchedFP8Einsum",
                        f"{name} M={m}",
                        partial(
                            _v41_output_projection.grouped_output_projection,
                            x,
                            freqs,
                            attn._wo_a_stk_w,
                            attn._wo_a_stk_s,
                        ),
                        device=device,
                    )
                del x, freqs
            common._sync_cuda(device)
            common._release_cuda_cache(device)

    if sm90:
        _run_sm90_dense_warmup_serialized(launch)
    else:
        common._run_deepgemm_warmup_launches_serialized("DSV41 DenseGEMM", launch)
    _DENSE_WARMED.add(key)


def _shared_expert_signatures(model):
    """Collect the standalone native-group32 path, without running its executor."""
    from rtp_llm.models_py.modules.dsv41.sm90_deepgemm_dense import (
        native_mn_major_scales,
    )

    signatures = {}
    for name, moe in model.named_modules():
        executor = getattr(moe, "_shared_executor", None)
        if getattr(executor, "name", None) != "mxfp8" or getattr(
            moe, "_routed_includes_shared", False
        ):
            continue
        shared = moe.shared_experts
        dim, inter = int(shared.w13.K), int(shared.w13.N) // 2
        if (
            dim <= 0
            or inter <= 0
            or int(shared.w13.N) != 2 * inter
            or (int(shared.w2.N), int(shared.w2.K)) != (dim, inter)
        ):
            raise ValueError(f"invalid V41 shared-expert geometry: {name}")
        strategy = moe._strategy
        # Mega returns its BF16 buffer; other standalone strategies return
        # contiguous FP32 tensors. FlashInfer widens its native BF16 result;
        # the storage contract here does not imply FP32 accumulation accuracy.
        # Do not call forward/setup_runtime here:
        # those mutate shared runtime buffers and can enter EP collectives.
        routed = getattr(strategy, "_mega_y", None)
        if isinstance(routed, torch.Tensor):
            if routed.ndim != 2 or routed.shape[1] != dim:
                raise ValueError(f"invalid V41 routed output geometry: {name}")
            routed_dtype, routed_stride = routed.dtype, tuple(routed.stride())
        elif strategy.name == "mega":
            routed_dtype, routed_stride = torch.bfloat16, (dim, 1)
        elif strategy.name in (
            "local_loop",
            "grouped_fp4",
            "deepep",
        ):
            routed_dtype, routed_stride = torch.float32, (dim, 1)
        else:
            raise ValueError(f"unknown V41 routed output contract: {strategy.name}")
        clamp = max(float(shared.swiglu_limit), 0.0)
        # The scale store specializes on the output dtype, and the consumer
        # picks the variant: the SM90 adapter takes native FP32 MN-major
        # scales, every other backend takes packed UE8M0 words.
        fp32_scales = native_mn_major_scales(getattr(shared, "w2", None))
        signatures.setdefault(
            (dim, inter, clamp, routed_dtype, routed_stride, fp32_scales), name
        )
    return signatures


@torch.inference_mode()
def warmup_v41_shared_expert_jit(model, *, max_m, device):
    """Warm standalone MXFP8 activation/combine using only private tensors."""
    if not model_warm_up_enabled() or not common._is_cuda_device(device) or max_m <= 0:
        return
    common._assert_not_capturing()
    signatures = _shared_expert_signatures(model)
    if not signatures:
        return
    from rtp_llm.models_py.modules.dsv41.moe._shared_expert_triton import (
        fused_moe_epilogue,
    )
    from rtp_llm.models_py.modules.dsv41.moe._silu_mul_bf16_triton import (
        silu_mul_fp8_g32_quant,
        silu_mul_fp8_g32_quant_mn_major,
    )

    # Rows, scale stride and quantization policy do not specialize the kernel.
    # One row warms both policies for the actual projection width and clamp.
    rows_grid = (1,)
    fused_add = os.environ.get("DSV4_SHARED_EXPERT_BF16_ADD", "0") != "1"
    key = (str(device), frozenset(signatures), rows_grid, fused_add)
    if key in _SHARED_WARMED:
        return
    for signature, name in signatures.items():
        dim, inter, clamp, routed_dtype, routed_stride, fp32_scales = signature
        quantize = (
            silu_mul_fp8_g32_quant_mn_major if fp32_scales else silu_mul_fp8_g32_quant
        )
        for rows in rows_grid:
            gate_up = torch.zeros(
                (rows, 2 * inter), dtype=torch.bfloat16, device=device
            )
            common._run_triton_warmup_launch_with_retry(
                "DSV41 SharedExpert",
                f"{name} silu M={rows} D={inter} clamp={clamp} fp32_sf={fp32_scales}",
                partial(quantize, gate_up, clamp_limit=clamp, round_to_bf16=False),
                device=device,
            )
        if fused_add:
            # add_cast explicitly does_not_specialize M. One launch covers
            # every token count for this dtype/stride contract. In particular,
            # MXFP8's shared result is BF16; add_cast promotes both inputs
            # to FP32 inside the kernel before adding.
            rows = min(max_m, 2)
            routed = torch.empty_strided(
                (rows, dim), routed_stride, dtype=routed_dtype, device=device
            ).zero_()
            shared = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            common._run_triton_warmup_launch_with_retry(
                "DSV41 SharedExpert",
                f"{name} add_cast N={dim} routed={routed_dtype} stride={routed_stride}",
                partial(fused_moe_epilogue, routed, shared, torch.bfloat16),
                device=device,
            )
    common._sync_cuda(device)
    _SHARED_WARMED.add(key)
    logging.info(
        "[DSV41 SharedExpert] JIT warmup done; contracts=%d silu_M=%s fused_add=%s",
        len(signatures),
        rows_grid,
        fused_add,
    )


@torch.inference_mode()
def warmup_v41_engram_jit(model, *, max_m, device):
    if not model_warm_up_enabled() or not common._is_cuda_device(device):
        return
    state = getattr(model, "_engram_hash_state", None)
    if state is None:
        return
    common._assert_not_capturing()
    from rtp_llm.models_py.modules.dsv41.engram import (
        engram_lookup_prefetch_enabled,
        gated_engram_residual,
        prepare_engram_cpu_lookup,
    )

    layers = [layer.engram for layer in model.v4.layers if layer.engram is not None]
    if not layers or max_m <= 0:
        return
    layout = state.layout
    # HostEngramEmbedding passes the physical SM count captured at UVA setup
    # to lookup_host_rows. A DeepGEMM SM cap must not truncate lookup coverage.
    lookup_sms = tuple(int(layer.embed_tokens._num_sms) for layer in layers)
    if min(lookup_sms) <= 0:
        raise ValueError("Engram lookup requires a positive physical SM count")
    sms = max(lookup_sms)
    lookup_capabilities = tuple(
        (
            bool(getattr(layer.embed_tokens, "supports_cpu_lookup", True)),
            bool(getattr(layer.embed_tokens, "supports_generic_prefetch", True)),
        )
        for layer in layers
    )
    prefetch_layers = [
        layer
        for layer, capabilities in zip(layers, lookup_capabilities)
        if capabilities[1]
    ]
    # External Fabric views prefetch on a side stream with the plain host-row
    # kernel, so they need the stream but not the prefetch-tuned compilation.
    async_layers = [
        layer
        for layer in layers
        if not getattr(model, "_is_decode_role", False)
        and getattr(layer.embed_tokens, "supports_async_prefetch", False)
    ]
    prefetch_config = None
    prefetch_carveout = None
    from rtp_llm.models_py.modules.dsv41 import _engram_decode_prefetch

    if prefetch_layers and engram_lookup_prefetch_enabled():
        from rtp_llm.models_py.modules.dsv41._engram_triton import (
            PREFETCH_LOOKUP_CARVEOUT,
            PREFETCH_LOOKUP_CONFIG,
        )

        prefetch_config = PREFETCH_LOOKUP_CONFIG
        prefetch_carveout = PREFETCH_LOOKUP_CARVEOUT
    key = (
        str(device),
        layout.layer_ids,
        layout.n_hash_cols,
        layout.head_dim,
        tuple(
            (
                tuple(layer.q_weight.shape),
                layer.eps,
                getattr(layer, "_direct_fp8_lookup", False) is True,
                getattr(layer.embed_tokens, "_scale_shard_count", 1),
                tuple(layer.embed_tokens.table_shape),
            )
            for layer in layers
        ),
        max_m,
        lookup_sms,
        lookup_capabilities,
        prefetch_config,
        prefetch_carveout,
    )
    if key in _ENGRAM_WARMED:
        for layer in async_layers:
            layer.prepare_lookup_prefetch()
        for layer in layers:
            _engram_decode_prefetch.prepare(layer, model.v4)
        common._sync_cuda(device)
        prepare_engram_cpu_lookup(model, max_m=max_m)
        return
    # The UVA lookup uses GRID=min(ceil(tokens*heads/16),SMs) as constexpr.
    # Every reachable grid is represented, including the saturated grid and
    # aligned/unaligned token-count variants. Table contents stay on the host.
    limit = min(max_m, (sms * 16 + layout.n_hash_cols - 1) // layout.n_hash_cols + 16)
    prefetch_limit = (
        min(
            max_m,
            32768,
            (sms * prefetch_config[0] + layout.n_hash_cols - 1) // layout.n_hash_cols
            + 16,
        )
        if prefetch_config is not None
        else 0
    )
    for rows in range(1, max(limit, prefetch_limit) + 1):
        windows = torch.zeros(
            (rows, layout.max_ngram_size), dtype=torch.int32, device=device
        )
        dead = torch.zeros_like(windows, dtype=torch.bool)
        hashes = None

        def hash_launch():
            nonlocal hashes
            hashes = state.hash_token_windows(windows, dead_mask=dead)

        common._run_triton_warmup_launch_with_retry(
            "DSV41 Engram", f"hash rows={rows}", hash_launch, device=device
        )
        for layer, capabilities in zip(layers, lookup_capabilities):
            if hasattr(layer, "_maybe_attach_sm90_small_m_wkv"):
                layer._maybe_attach_sm90_small_m_wkv()
            ids = hashes[:, layer.layer_hash_index].contiguous()
            if rows <= limit:
                lookup = (
                    layer.warmup_lookup
                    if getattr(layer, "_direct_fp8_lookup", False) is True
                    else layer.embed_tokens
                )
                common._run_triton_warmup_launch_with_retry(
                    "DSV41 Engram",
                    f"lookup rows={rows}",
                    partial(lookup, ids, device),
                    device=device,
                )
            if rows <= prefetch_limit and capabilities[1]:
                common._run_triton_warmup_launch_with_retry(
                    "DSV41 Engram",
                    f"prefetch lookup rows={rows} config={prefetch_config}",
                    partial(layer.embed_tokens.warmup_prefetch, ids, device),
                    device=device,
                )
        if rows in (1, 16):
            for layer in layers:
                hc, dim = layer.q_weight.shape
                hidden = torch.zeros(
                    (rows, hc, dim), dtype=torch.bfloat16, device=device
                )
                kv = torch.zeros(
                    (rows, (hc + 1) * dim), dtype=torch.bfloat16, device=device
                )
                mask = torch.ones(rows, dtype=torch.bool, device=device)
                for token_mask in (None, mask):
                    common._run_triton_warmup_launch_with_retry(
                        "DSV41 Engram",
                        f"inject rows={rows} mask={token_mask is not None}",
                        partial(
                            gated_engram_residual,
                            hidden,
                            kv,
                            layer.q_weight,
                            layer.k_weight,
                            layer.eps,
                            token_mask,
                        ),
                        device=device,
                    )
    for layer in async_layers:
        layer.prepare_lookup_prefetch()
    for layer in layers:
        _engram_decode_prefetch.prepare(layer, model.v4)
    common._sync_cuda(device)
    prepare_engram_cpu_lookup(model, max_m=max_m)
    _ENGRAM_WARMED.add(key)
    logging.info(
        "[DSV41 Engram] decode scheduled lookup ready layers=%s scale_shards=%s",
        [
            layout.layer_ids[layer.layer_hash_index]
            for layer in layers
            if getattr(getattr(layer, "_decode_scheduled_stream", None), "ready", False)
        ],
        [getattr(layer.embed_tokens, "_scale_shard_count", 1) for layer in layers],
    )
    logging.info(
        "[DSV41 Engram] JIT warmup done; lookup grid covered through %d tokens; "
        "async lookup ready=%s block_rows=%s warps=%s carveout=%s covered_tokens=%d",
        limit,
        all(layer._lookup_stream is not None for layer in layers),
        prefetch_config[0] if prefetch_config else None,
        prefetch_config[1] if prefetch_config else None,
        prefetch_carveout,
        prefetch_limit,
    )


def _decode_query_quant_ms(max_m):
    # SF stride is ceil(M / 4) * 4. Cover its scalar alignment classes without
    # allocating the scheduler's maximum batch; M itself is only the grid size.
    return tuple(m for m in (1, 2, 3, 4, 16, 17) if m <= int(max_m))


def _decode_query_fp32_scales(attn):
    """Mirror ``try_project_quantized_qkv``'s scale-format gate exactly."""
    from rtp_llm.models_py.modules.dsv41.sm90_deepgemm_dense import (
        native_mn_major_scales,
    )

    index_wq = getattr(attn, "index_wq", None)
    return native_mn_major_scales(attn.wq_b) and (
        index_wq is None or native_mn_major_scales(index_wq)
    )


@torch.inference_mode()
def warmup_v41_decode_query_jit(model, *, max_m, device):
    if (
        not model_warm_up_enabled()
        or not common._is_cuda_device(device)
        or max_m <= 0
        or os.environ.get("DSV41_FUSED_QUERY_QUANT", "1") != "1"
        or os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto").strip().lower()
        not in ("auto", "legacy")
    ):
        return
    common._assert_not_capturing()
    signatures = {}
    for name, attn in model.named_modules():
        if type(attn).__name__ != "AttentionV41FP8":
            continue
        linear = getattr(attn, "wq_a_wkv", None)
        norm = getattr(attn, "q_norm", None)
        rank = int(attn.q_lora_rank)
        if (
            type(linear).__name__ != "V41MXFP8Linear"
            or type(attn.wq_b).__name__ != "V41MXFP8Linear"
            or not isinstance(norm, torch.Tensor)
            or norm.dtype != torch.bfloat16
            or norm.shape != (rank,)
            or not norm.is_contiguous()
            or not 128 <= rank <= 8192
            or rank % 32
            or rank >= int(linear.N)
        ):
            continue
        signatures.setdefault(
            (rank, int(linear.N), float(attn.eps), _decode_query_fp32_scales(attn)),
            (name, norm),
        )
    if not signatures:
        return
    rows_grid = _decode_query_quant_ms(max_m)
    key = (str(device), frozenset(signatures), rows_grid)
    if key in _DECODE_QUERY_WARMED:
        return
    from rtp_llm.models_py.modules.dsv41._v41_query_quant import (
        query_norm_quant,
        query_norm_quant_mn_major,
    )

    for (rank, width, eps, fp32_scales), (name, norm) in signatures.items():
        quantize = query_norm_quant_mn_major if fp32_scales else query_norm_quant
        for rows in rows_grid:
            projected = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
            common._run_triton_warmup_launch_with_retry(
                "DSV41 DecodeQuery",
                f"{name} M={rows} rank={rank} stride={width} fp32_sf={fp32_scales}",
                partial(quantize, projected[:, :rank], norm, eps),
                device=device,
            )
    common._sync_cuda(device)
    _DECODE_QUERY_WARMED.add(key)
    logging.info(
        "[DSV41 DecodeQuery] JIT warmup done; contracts=%d M=%s",
        len(signatures),
        rows_grid,
    )


def resolve_v41_decode_warmup_max_m(model):
    gamma = max(int(model._gen_num_per_cycle), 0)
    # Target verification also has gamma+1 rows even when this model is not
    # marked as the speculative/draft model in its initialization resources.
    return common.resolve_dense_gemm_warmup_max_m(
        max_seq_len=int(model._v4_args.max_seq_len),
        max_batch_size=int(model._max_generate_batch_size),
        role_type_name="DECODE",
        is_speculative=gamma > 0,
        gen_num_per_cycle=gamma,
    )


@torch.inference_mode()
def warmup_v41_decode_jit(model, *, device):
    """Warm local decode kernels without executing MoE or touching live KV.

    Cache-layout attention and stream-local overlap setup remain covered by
    each CUDA graph bucket's eager forwards on the actual capture stream.
    """
    device = torch.device(device)
    if (
        not model_warm_up_enabled()
        or not model._is_decode_role
        or not common._is_cuda_device(device)
    ):
        return
    common._assert_not_capturing()
    from rtp_llm.models_py.modules.dsv41.hc.v41_jit_warmup import warmup_v41_hc_jit

    max_m = resolve_v41_decode_warmup_max_m(model)
    start = time.monotonic()
    logging.info(
        "[DSV41 Decode] local JIT warmup start max_m=%d cache_bound=%s",
        max_m,
        model.kv_cache is not None,
    )
    warmup_v41_dense_jit(model, max_m=max_m, device=device)
    warmup_v41_shared_expert_jit(model, max_m=max_m, device=device)
    warmup_v41_hc_jit(model.v4, max_m=max_m, device=device)
    warmup_v41_decode_query_jit(model, max_m=max_m, device=device)
    warmup_v41_mega_jit(model, max_m=max_m, device=device, decode=True)
    if (
        is_cuda()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) == (9, 0)
    ):
        from rtp_llm.models_py.modules.dsv41.fp8._v41_attention_jit_warmup import (
            warmup_v41_sm90_decode_attention_jit,
        )

        warmup_v41_engram_jit(model, max_m=max_m, device=device)
        warmup_v41_sm90_decode_attention_jit(
            model.v4, max_seq_len=int(model._v4_args.max_seq_len), device=device
        )
    common._sync_cuda(device)
    common._release_cuda_cache(device)
    logging.info(
        "[DSV41 Decode] local JIT warmup done in %.2fs cache_bound=%s",
        time.monotonic() - start,
        model.kv_cache is not None,
    )


def _prefill_topology(model):
    config = getattr(model.parallelism_config, "prefill_cp_config", None)
    enabled = config is not None and bool(config.is_enabled())
    cp_size = max(int(model.parallelism_config.tp_size), 1) if enabled else 1
    return cp_size, bool(getattr(config, "kv_cache_sharded", False))


def resolve_v41_prefill_warmup_max_m(model, cp_size):
    """Bound rank-local rows by both workspace capacity and scheduler inputs."""
    capacity = max(int(model._resolve_prefill_q_token_capacity()), 1)
    total_tokens = int(getattr(model, "_max_prefill_batch_tokens", 0))
    if total_tokens <= 0:
        # Compatibility with older initialization resources: the allocated
        # workspace remains the safe upper bound when no scheduler cap exists.
        return capacity
    if cp_size <= 1:
        return min(capacity, total_tokens)
    batch = common.resolve_cp_metadata_warmup_max_batch_size(
        model._max_context_batch_size, model._max_generate_batch_size
    )
    # Each nonempty request contributes two equally padded CP chunks. Bound
    # the sum of per-request ceil divisions without assuming equal lengths.
    parts = 2 * cp_size
    padded = 2 * ((total_tokens + parts - 1) // parts)
    padded += 2 * (min(batch, total_tokens) - 1)
    return max(min(capacity, padded), 1)


@torch.inference_mode()
def warmup_v41_prefill_jit(model, *, device):
    """Same initialization/health-gate lifecycle as V4, with V41 kernel ABIs."""
    device = torch.device(device)
    if (
        not model_warm_up_enabled()
        or model._is_decode_role
        or not common._is_cuda_device(device)
    ):
        return
    common._assert_not_capturing()
    from rtp_llm.models_py.modules.dsv41.fp8._v41_attention_jit_warmup import (
        warmup_v41_attention_jit,
    )
    from rtp_llm.models_py.modules.dsv41.hc.v41_jit_warmup import warmup_v41_hc_jit

    cp_size, sharded = _prefill_topology(model)
    # MoE's separate chunk cap does not bound attention, Engram, or mHC.
    max_m = resolve_v41_prefill_warmup_max_m(model, cp_size)
    max_batch_size = common.resolve_cp_metadata_warmup_max_batch_size(
        model._max_context_batch_size, model._max_generate_batch_size
    )
    start = time.monotonic()
    logging.info(
        "[DSV41 Prefill] JIT warmup start max_m=%d max_batch_size=%d "
        "max_batch_tokens=%d cp=%d sharded=%s cache_bound=%s seq_size_per_block=%s",
        max_m,
        max_batch_size,
        int(getattr(model, "_max_prefill_batch_tokens", 0)),
        cp_size,
        sharded,
        model.kv_cache is not None,
        getattr(model.kv_cache, "seq_size_per_block", None),
    )
    common.warmup_prefill_cp_metadata_jit(
        is_decode_role=False,
        cp_enabled=cp_size > 1,
        cp_size=cp_size,
        max_batch_size=max_batch_size,
        # Only shared CP metadata here. V41 has different SWA/FP4 pool ABIs,
        # warmed below using private pools with the bound cache's layout.
        fp8_kv_cache=False,
        kv_cache_sharded=sharded,
        device=device,
    )
    # Shared experts can retain V4's FP8/FP4 linears even though attention
    # and Engram use MXFP8. MegaMoE's symmetric-memory kernels already warm
    # themselves in strategy.setup_runtime(), outside this local lock.
    legacy_dense = common._collect_dsv4_dense_gemm_shapes(model)
    if is_cuda() and torch.cuda.get_device_capability(device) == (9, 0):
        if legacy_dense:
            raise RuntimeError(
                "SM90 V4.1 still contains legacy DeepGEMM dense/FP4 projections: "
                f"{tuple(legacy_dense)}; adapt their production backend before warmup"
            )
    else:
        common.warmup_dense_gemm_jit(legacy_dense, max_m=max_m, device=device)
    warmup_v41_dense_jit(model, max_m=max_m, device=device)
    warmup_v41_shared_expert_jit(model, max_m=max_m, device=device)
    warmup_v41_hc_jit(model.v4, max_m=max_m, device=device)
    warmup_v41_engram_jit(model, max_m=max_m, device=device)
    warmup_v41_attention_jit(
        model.v4,
        max_seq_len=int(model._v4_args.max_seq_len),
        max_m=max_m,
        max_batch_size=max_batch_size,
        cp_size=cp_size,
        cp_rank=common._dist_rank() % cp_size,
        kv_cache_sharded=sharded,
        device=device,
        kv_cache=model.kv_cache,
    )
    warmup_v41_mega_jit(model, max_m=max_m, device=device, decode=False)
    common._sync_cuda(device)
    common._release_cuda_cache(device)
    logging.info(
        "[DSV41 Prefill] JIT warmup done in %.2fs cache_bound=%s",
        time.monotonic() - start,
        model.kv_cache is not None,
    )
