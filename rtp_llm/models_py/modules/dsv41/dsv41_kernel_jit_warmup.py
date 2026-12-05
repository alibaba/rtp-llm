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
from typing import Any, Protocol, runtime_checkable

import torch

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
    try:
        cache = model.kv_cache
    except AttributeError:
        cache = None
    stream = torch.cuda.current_stream(device).cuda_stream
    sms = common._get_deep_gemm_num_sms(device)
    pending = {}
    for name, attn in model.named_modules():
        try:
            state = attn._mega_attention
        except AttributeError:
            state = None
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


@runtime_checkable
class _V41RuntimeLinearProvider(Protocol):
    v41_runtime_linear: Any


@runtime_checkable
class _V41Group32Attention(Protocol):
    v41_group32_attention: bool


@runtime_checkable
class _HasWqAWkv(Protocol):
    wq_a_wkv: Any


@runtime_checkable
class _HasWoAGroupsV41(Protocol):
    _wo_a_groups_v41: Any


def _v41_runtime_linear(module):
    try:
        return module.v41_runtime_linear
    except AttributeError:
        return None


def _is_v41_group32_attention(module) -> bool:
    try:
        flag = module.v41_group32_attention
    except AttributeError:
        return False
    return bool(flag)


def collect_v41_dense_shapes(model):
    """Keep MXFP8 separate from V4's group128 FP8/FP4 scale contracts."""
    linears, outputs = {}, {}

    def add_linear(name, module):
        linear = _v41_runtime_linear(module)
        if linear is not None:
            key = (int(linear.N), int(linear.K))
            linears.setdefault(key, (name, linear))

    for name, module in model.named_modules():
        add_linear(name, module)
        if _is_v41_group32_attention(module):
            weight = getattr(module, "_wo_a_stk_w", None)
            if isinstance(weight, torch.Tensor):
                key = tuple(int(dim) for dim in weight.shape)
                outputs.setdefault(key, (name, module))
            # NewLoader deliberately does not register these derived views as
            # checkpoint owners. Do not lose their real launch shapes.
            try:
                wq_a_wkv = module.wq_a_wkv
            except AttributeError:
                pass
            else:
                add_linear(f"{name}.wq_a_wkv", wq_a_wkv)
            try:
                wo_a_groups = module._wo_a_groups_v41
            except AttributeError:
                pass
            else:
                for i, linear in enumerate(wo_a_groups):
                    add_linear(f"{name}._wo_a_groups_v41.{i}", linear)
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


@torch.inference_mode()
def warmup_v41_dense_jit(model, *, max_m, device):
    if not model_warm_up_enabled() or not common._is_cuda_device(device):
        return
    common._assert_not_capturing()
    linears, outputs = collect_v41_dense_shapes(model)
    sms = common._get_deep_gemm_num_sms(device)
    key = (
        str(device),
        max_m,
        tuple(sorted(linears)),
        tuple(sorted(outputs)),
        sms,
        os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto"),
    )
    if key in _DENSE_WARMED:
        return

    def launch():
        for (n, k), (name, module) in linears.items():
            grid = _dense_m_grid(max_m, n, k, sms)
            logging.info(
                "[DSV41 DenseGEMM] %s N=%d K=%d M=%s recipe=32", name, n, k, grid
            )
            for m in grid:
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                common._run_deepgemm_warmup_launch_with_retry(
                    "DSV41 DenseGEMM",
                    f"{name} M={m}",
                    partial(module, x),
                    device=device,
                )
                del x
            common._sync_cuda(device)
            common._release_cuda_cache(device)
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

    common._run_deepgemm_warmup_launches_serialized("DSV41 DenseGEMM", launch)
    _DENSE_WARMED.add(key)


def _shared_expert_signatures(model):
    """Collect the standalone native-group32 path, without running its executor."""
    signatures = {}
    for name, moe in model.named_modules():
        try:
            executor_name = moe._shared_executor.name
        except AttributeError:
            continue
        if executor_name != "mxfp8":
            continue
        try:
            includes_shared = moe._routed_includes_shared
        except AttributeError:
            try:
                includes_shared = moe.fused_moe.includes_shared_expert
            except AttributeError:
                includes_shared = False
        if includes_shared:
            continue
        shared = moe.shared_experts
        if shared is None:
            continue
        dim, inter = int(shared.w13.K), int(shared.w13.N) // 2
        if (
            dim <= 0
            or inter <= 0
            or int(shared.w13.N) != 2 * inter
            or (int(shared.w2.N), int(shared.w2.K)) != (dim, inter)
        ):
            raise ValueError(f"invalid V41 shared-expert geometry: {name}")
        try:
            strategy = moe._strategy
            strategy_name = strategy.name
        except AttributeError:
            strategy = moe.fused_moe.fused_experts
            strategy_name = moe.strategy_name
        # Mega returns its BF16 buffer; the other standalone strategies return
        # contiguous FP32 accumulators. Do not call forward/setup_runtime here:
        # those mutate shared runtime buffers and can enter EP collectives.
        try:
            routed = strategy._mega_y
        except AttributeError:
            routed = None
        if issubclass(type(routed), torch.Tensor):
            if routed.ndim != 2 or routed.shape[1] != dim:
                raise ValueError(f"invalid V41 routed output geometry: {name}")
            routed_dtype, routed_stride = routed.dtype, tuple(routed.stride())
        elif strategy_name in (
            "mega",
            "mega_moe",
            "mega_moe_se",
            "mega_moe_fp8",
            "mega_moe_fp8_se",
            "mega_moe_fused",
        ):
            routed_dtype, routed_stride = torch.bfloat16, (dim, 1)
        elif strategy_name in ("local_loop", "grouped_fp4", "deepep"):
            routed_dtype, routed_stride = torch.float32, (dim, 1)
        else:
            raise ValueError(f"unknown V41 routed output contract: {strategy_name}")
        clamp = max(float(shared.swiglu_limit), 0.0)
        signatures.setdefault((dim, inter, clamp, routed_dtype, routed_stride), name)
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
    )

    # Rows, scale stride and quantization policy do not specialize the kernel.
    # One row warms both policies for the actual projection width and clamp.
    rows_grid = (1,)
    fused_add = os.environ.get("DSV4_SHARED_EXPERT_BF16_ADD", "0") != "1"
    key = (str(device), frozenset(signatures), rows_grid, fused_add)
    if key in _SHARED_WARMED:
        return
    for (dim, inter, clamp, routed_dtype, routed_stride), name in signatures.items():
        for rows in rows_grid:
            gate_up = torch.zeros(
                (rows, 2 * inter), dtype=torch.bfloat16, device=device
            )
            common._run_triton_warmup_launch_with_retry(
                "DSV41 SharedExpert",
                f"{name} silu M={rows} D={inter} clamp={clamp}",
                partial(
                    silu_mul_fp8_g32_quant,
                    gate_up,
                    clamp_limit=clamp,
                    round_to_bf16=False,
                ),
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
def _lookup_capabilities(embedding):
    try:
        cpu_lookup = embedding.supports_cpu_lookup
    except AttributeError:
        cpu_lookup = True
    try:
        generic_prefetch = embedding.supports_generic_prefetch
    except AttributeError:
        generic_prefetch = True
    return bool(cpu_lookup), bool(generic_prefetch)


def _async_prefetch_supported(embedding):
    try:
        return embedding.supports_async_prefetch
    except AttributeError:
        return False


def _uses_direct_fp8_lookup(layer):
    try:
        return layer._direct_fp8_lookup is True
    except AttributeError:
        return False


def _lookup_scale_shards(embedding):
    try:
        return embedding._scale_shard_count
    except AttributeError:
        return 1


def _decode_lookup_ready(layer):
    try:
        return layer._decode_scheduled_stream.ready
    except AttributeError:
        return False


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
        _lookup_capabilities(layer.embed_tokens) for layer in layers
    )
    prefetch_layers = [
        layer
        for layer, capabilities in zip(layers, lookup_capabilities)
        if capabilities[1]
    ]
    # External Fabric views prefetch on a side stream with the plain host-row
    # kernel, so they need the stream but not the prefetch-tuned compilation.
    try:
        decode_role = model._is_decode_role
    except AttributeError:
        decode_role = False
    async_layers = [
        layer
        for layer in layers
        if not decode_role and _async_prefetch_supported(layer.embed_tokens)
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
                _uses_direct_fp8_lookup(layer),
                _lookup_scale_shards(layer.embed_tokens),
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
            ids = hashes[:, layer.layer_hash_index].contiguous()
            if rows <= limit:
                lookup = (
                    layer.warmup_lookup
                    if _uses_direct_fp8_lookup(layer)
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
            if _decode_lookup_ready(layer)
        ],
        [_lookup_scale_shards(layer.embed_tokens) for layer in layers],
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
        if not _is_v41_group32_attention(attn):
            continue
        linear = getattr(attn, "wq_a_wkv", None)
        norm = getattr(attn, "q_norm", None)
        rank = int(attn.q_lora_rank)
        if (
            _v41_runtime_linear(linear) is None
            or _v41_runtime_linear(attn.wq_b) is None
            or not isinstance(norm, torch.Tensor)
            or norm.dtype != torch.bfloat16
            or norm.shape != (rank,)
            or not norm.is_contiguous()
            or not 128 <= rank <= 8192
            or rank % 32
            or rank >= int(linear.N)
        ):
            continue
        signatures.setdefault((rank, int(linear.N), float(attn.eps)), (name, norm))
    if not signatures:
        return
    rows_grid = _decode_query_quant_ms(max_m)
    key = (str(device), frozenset(signatures), rows_grid)
    if key in _DECODE_QUERY_WARMED:
        return
    from rtp_llm.models_py.modules.dsv41._v41_query_quant import query_norm_quant

    for (rank, width, eps), (name, norm) in signatures.items():
        for rows in rows_grid:
            projected = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
            common._run_triton_warmup_launch_with_retry(
                "DSV41 DecodeQuery",
                f"{name} M={rows} rank={rank} stride={width}",
                partial(query_norm_quant, projected[:, :rank], norm, eps),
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
    common.warmup_dense_gemm_jit(
        common._collect_dsv4_dense_gemm_shapes(model), max_m=max_m, device=device
    )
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
