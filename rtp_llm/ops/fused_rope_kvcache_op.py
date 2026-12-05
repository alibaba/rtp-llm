import importlib.util
import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Optional

import torch

from librtp_compute_ops import LayerKVCache, PyAttentionInputs, get_scalar_type
from rtp_llm.ops.attention_input_utils import select_prefill_position_ids
from libth_transformer_config import (
    AttentionConfigs,
    RopeStyle,
    check_rope_cache,
    get_rope_cache_once,
)


class DecodeRopeContractError(RuntimeError):
    """Decode RoPE input/state invariant violation that must not fall back."""


def _load_fused_rope_kvcache_without_package_init() -> ModuleType:
    """Load the independent fused RoPE wrapper when optional siblings fail.

    Some rtp-kernel builds import every optional backend from package
    ``__init__``.  A missing FlashAttention runtime must not make the
    standalone fused RoPE/KV-cache extension unavailable.
    """
    package_spec = importlib.util.find_spec("rtp_kernel")
    if package_spec is None or package_spec.submodule_search_locations is None:
        raise ImportError("rtp_kernel package is unavailable")

    package_dir = next(iter(package_spec.submodule_search_locations), None)
    if package_dir is None:
        raise ImportError("rtp_kernel package directory is unavailable")

    module_path = Path(package_dir) / "fused_rope_kvcache.py"
    module_spec = importlib.util.spec_from_file_location(
        "_rtp_kernel_fused_rope_kvcache", module_path
    )
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"failed to load fused RoPE wrapper from {module_path}")

    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


@cache
def _get_fused_rope_kvcache() -> ModuleType:
    # Lazy: keeps import free of JIT builds; warm-up still hits this pre-readiness.
    try:
        from rtp_kernel import fused_rope_kvcache
    except ImportError as package_error:
        try:
            fused_rope_kvcache = _load_fused_rope_kvcache_without_package_init()
        except (ImportError, OSError):
            raise package_error
        logging.warning(
            "loaded rtp_kernel.fused_rope_kvcache without package initialization "
            "because an optional rtp_kernel backend failed to import: %s",
            package_error,
        )

    return fused_rope_kvcache


@dataclass
class FusedRopeAttnParams:
    kv_cache_offset: Optional[torch.Tensor]
    kv_cache_offset_h: Optional[torch.Tensor]
    padding_offset: Optional[torch.Tensor]
    position_ids: Optional[torch.Tensor]
    cu_seqlens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    input_lengths: torch.Tensor
    prefix_lengths: torch.Tensor
    sequence_lengths: torch.Tensor
    max_seq_len: int
    max_prefix_length: int
    context_total_kv_length: int
    decode_plan: bool
    attn_type: torch.dtype
    prefix_lengths_device: Optional[torch.Tensor] = None


class FusedRopeKVCachePrefillOpBase:
    def __init__(self, attn_configs: AttentionConfigs) -> None:
        self.attn_configs = attn_configs
        self._graph_rope_cache: Optional[torch.Tensor] = None

    def _prepare_graph_rope_cache(self, params: FusedRopeAttnParams) -> None:
        if self.attn_configs.rope_config.style not in (RopeStyle.Base, RopeStyle.Yarn):
            return
        # The longest input and prefix may belong to different requests.
        # Check actual per-request positions, including MTP replay batches.
        required = int((params.input_lengths + params.prefix_lengths).max().item())
        if self._graph_rope_cache is not None:
            if required > self._graph_rope_cache.shape[0]:
                raise RuntimeError("prefill replay exceeds its captured RoPE cache")
            return
        cache = get_rope_cache_once(
            self.attn_configs.rope_config, self.attn_configs.max_seq_len
        )
        if not check_rope_cache(self.attn_configs.rope_config, cache):
            return
        data = cache.data
        if data.shape[0] < min(required, self.attn_configs.max_seq_len):
            raise RuntimeError("RoPE cache does not cover real request positions")
        if required > data.shape[0]:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare scratch RoPE storage before graph capture")
            # Generation capture uses one discarded scratch sequence for the
            # total token bucket. Real requests keep their original position
            # limit and coefficients; only scratch positions need extra rows.
            # Own the extended tensor for the lifetime of the captured graph.
            data = torch.cat(
                (data, data[-1:].expand(required - data.shape[0], -1)), dim=0
            )
        self._graph_rope_cache = data

    def prepare_kv_cache_offset(
        self, attn_inputs: PyAttentionInputs
    ) -> Optional[torch.Tensor]:
        """Build the device KV-offset table without preparing host scalars.

        CUDA-graph replay only needs to refresh the page-table-derived offset.
        Re-running ``prepare`` would also read length maxima back to the host,
        although the captured RoPE launch geometry is unchanged.
        """
        block_ids = attn_inputs.kv_cache_kernel_block_id_device
        if block_ids is None or block_ids.numel() == 0:
            return None
        return _get_fused_rope_kvcache().convert_offset_to_block_array(block_ids)

    def prepare(self, attn_inputs: PyAttentionInputs) -> FusedRopeAttnParams:
        kv_cache_offset = self.prepare_kv_cache_offset(attn_inputs)
        kv_cache_offset_h = None  # not used

        # CP remaps explicit position IDs alongside the local token shard. Keep
        # them for models such as Qwen3-VL whose mRoPE positions have three axes;
        # shuffle indices are only a fallback for models without position IDs.
        position_ids = select_prefill_position_ids(attn_inputs)

        params = FusedRopeAttnParams(
            kv_cache_offset,
            kv_cache_offset_h,
            attn_inputs.padding_offset,
            position_ids,
            attn_inputs.cu_seqlens_device,
            attn_inputs.cu_kv_seqlens_device,
            attn_inputs.input_lengths,
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths.max().item(),
            attn_inputs.prefix_lengths.max().item(),
            attn_inputs.context_total_kv_length,
            False,
            get_scalar_type(attn_inputs.dtype),
        )
        if attn_inputs.is_cuda_graph:
            self._prepare_graph_rope_cache(params)
        return params

    def prepare_with_padding_sentinel(
        self, attn_inputs: PyAttentionInputs
    ) -> FusedRopeAttnParams:
        """Prepare prefill RoPE/KV params with one trailing reserved-block-0 sentinel row.

        Request-lane MTP draft graphs capture ``grid.x = bucket`` tokens while
        all ``B`` real rows can be live with fewer than ``bucket`` tokens.
        Routing padded tail tokens to sentinel row ``B`` (prefix 0, block 0,
        zero length) prevents both out-of-bounds batch indexing and live-row
        KV cache corruption.
        """
        params = self.prepare(attn_inputs)
        cu = params.cu_seqlens
        if cu is None or cu.ndim != 1 or cu.numel() < 2:
            raise RuntimeError(
                "FusedRopeKVCachePrefillOp sentinel requires 1-D cu_seqlens"
            )
        batch = int(cu.numel()) - 1
        sentinel_cu = torch.empty((batch + 2,), dtype=cu.dtype, device=cu.device)
        sentinel_cu[: batch + 1].copy_(cu, non_blocking=True)
        sentinel_cu[batch + 1 :].copy_(cu[batch : batch + 1], non_blocking=True)
        params.cu_seqlens = sentinel_cu

        src_prefix_device = getattr(attn_inputs, "prefix_lengths_device", None)
        src_prefix = (
            src_prefix_device
            if src_prefix_device is not None
            and src_prefix_device.numel() > 0
            and src_prefix_device.is_cuda
            else params.prefix_lengths
        )
        if src_prefix is not None and src_prefix.numel() > 0:
            if src_prefix.ndim != 1 or int(src_prefix.numel()) != batch:
                raise RuntimeError(
                    "FusedRopeKVCachePrefillOp sentinel prefix_lengths shape mismatch"
                )
            sentinel_prefix = torch.zeros(
                (batch + 1,), dtype=src_prefix.dtype, device=cu.device
            )
            sentinel_prefix[:batch].copy_(src_prefix, non_blocking=True)
            params.prefix_lengths_device = sentinel_prefix

        offset = params.kv_cache_offset
        if offset is not None:
            if (
                offset.ndim != 4
                or int(offset.shape[0]) != batch
                or int(offset.shape[2]) != 2
            ):
                raise RuntimeError(
                    "FusedRopeKVCachePrefillOp sentinel kv_cache_offset shape mismatch"
                )
            sentinel_offset = torch.empty(
                (batch + 1, *offset.shape[1:]),
                dtype=offset.dtype,
                device=offset.device,
            )
            sentinel_offset[:batch].copy_(offset, non_blocking=True)
            sentinel_offset[batch, :, 0, :].zero_()
            sentinel_offset[batch, :, 1, :].fill_(1)
            params.kv_cache_offset = sentinel_offset

        return params

    def refresh_padding_sentinel_params(
        self, params: FusedRopeAttnParams, attn_inputs: PyAttentionInputs
    ) -> None:
        """Refresh live rows in place while keeping sentinel row B at block 0."""
        captured_cu = params.cu_seqlens
        if captured_cu is None or captured_cu.ndim != 1 or captured_cu.numel() < 3:
            raise RuntimeError(
                "FusedRopeKVCachePrefillOp sentinel cu_seqlens is uninitialized"
            )
        batch = int(captured_cu.numel()) - 2
        live_cu = attn_inputs.cu_seqlens_device
        if (
            live_cu is None
            or live_cu.ndim != 1
            or int(live_cu.numel()) != batch + 1
            or live_cu.dtype != captured_cu.dtype
        ):
            raise RuntimeError(
                "FusedRopeKVCachePrefillOp sentinel replay cu_seqlens geometry changed"
            )
        captured_cu[: batch + 1].copy_(live_cu, non_blocking=True)
        captured_cu[batch + 1 :].copy_(live_cu[batch : batch + 1], non_blocking=True)

        captured_prefix = params.prefix_lengths_device
        if captured_prefix is not None:
            live_prefix = getattr(attn_inputs, "prefix_lengths_device", None)
            if live_prefix is None or live_prefix.numel() == 0:
                live_prefix = attn_inputs.prefix_lengths
            if (
                live_prefix is None
                or live_prefix.ndim != 1
                or int(live_prefix.numel()) != batch
                or live_prefix.dtype != captured_prefix.dtype
            ):
                raise RuntimeError(
                    "FusedRopeKVCachePrefillOp sentinel replay prefix_lengths geometry changed"
                )
            captured_prefix[:batch].copy_(live_prefix, non_blocking=True)

        captured_offset = params.kv_cache_offset
        if captured_offset is not None:
            offset = self.prepare_kv_cache_offset(attn_inputs)
            if (
                offset is None
                or offset.shape != (batch, *captured_offset.shape[1:])
                or offset.dtype != captured_offset.dtype
            ):
                raise RuntimeError(
                    "FusedRopeKVCachePrefillOp sentinel replay kv_cache_offset geometry changed"
                )
            captured_offset[:batch].copy_(offset, non_blocking=True)

    def _forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
        store_q_no_transpose: bool,
        store_q: bool,
        store_kv: bool,
        store_qkv: bool,
        store_qkv_fp8: bool,
        use_paged_fmha: bool,
    ) -> torch.Tensor:
        store_cache = kv_cache is not None
        rope_config = self.attn_configs.rope_config
        rope_cache_data = self._graph_rope_cache
        if rope_cache_data is None:
            rope_cache = get_rope_cache_once(rope_config, self.attn_configs.max_seq_len)
            if check_rope_cache(rope_config, rope_cache):
                rope_cache_data = rope_cache.data

        prefix_prompt_lengths = (
            params.prefix_lengths_device
            if params.prefix_lengths_device is not None
            and params.prefix_lengths_device.numel() > 0
            else params.prefix_lengths
        )

        return _get_fused_rope_kvcache().prefill_fused_rope_kvcache(
            qkv,
            params.cu_seqlens,
            params.cu_seqlens.size(0) - 1,
            params.max_seq_len,
            self.attn_configs.head_num,
            self.attn_configs.kv_head_num,
            self.attn_configs.size_per_head,
            tokens_per_block=self.attn_configs.kernel_tokens_per_block,
            store_q_no_transpose=store_q_no_transpose,
            store_q=store_q,
            store_kv=store_kv,
            store_qkv=store_qkv,
            store_qkv_fp8=store_qkv_fp8,
            store_cache=store_cache,
            use_paged_fmha=use_paged_fmha,
            kv_cache=None if kv_cache is None else kv_cache.kv_cache_base,
            kv_cache_scale=None if kv_cache is None else kv_cache.kv_scale_base,
            kv_cache_offset=params.kv_cache_offset,
            kv_cache_offset_h=params.kv_cache_offset_h,
            rope_cache=rope_cache_data,
            padding_offset=params.padding_offset,
            position_ids=params.position_ids,
            use_logn_attn=self.attn_configs.use_logn_attn,
            rope_style=rope_config.style,
            rope_dim=rope_config.dim,
            rope_base=rope_config.base,
            rope_scale=rope_config.scale,
            rope_beta_slow=rope_config.factor1,
            rope_beta_fast=rope_config.factor2,
            rope_original_max_position_embeddings=rope_config.max_pos,
            rope_extrapolation_factor=rope_config.extrapolation_factor,
            rope_mscale=rope_config.mscale,
            rope_offset=rope_config.offset,
            rope_index_factor=rope_config.index_factor,
            rope_mrope_dim1=rope_config.mrope_dim1,
            rope_mrope_dim2=rope_config.mrope_dim2,
            rope_mrope_dim3=rope_config.mrope_dim3,
            prefix_prompt_lengths=prefix_prompt_lengths,
            max_prefix_length=params.max_prefix_length,
            count_length=params.max_prefix_length > 0,
        )

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        raise NotImplementedError()


class FusedRopeKVCachePrefillOpQKVOut(FusedRopeKVCachePrefillOpBase):
    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        return self._forward(
            qkv, kv_cache, params, False, False, False, True, False, False
        )


class FusedRopeKVCachePrefillOpQOut(FusedRopeKVCachePrefillOpBase):
    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        use_paged_fmha = kv_cache is not None and params.max_prefix_length > 0

        return self._forward(
            qkv, kv_cache, params, True, False, False, False, False, use_paged_fmha
        )


class FusedRopeKVCacheDecodeOp:
    def __init__(self, attn_configs: AttentionConfigs) -> None:
        self.attn_configs = attn_configs
        self._dummy_scale: Optional[torch.Tensor] = None
        self._sequence_lengths_device: Optional[torch.Tensor] = None

    def _get_kv_scale(self, kv_cache: LayerKVCache) -> Optional[torch.Tensor]:
        # FP8 KV cache uses direct cast (no dynamic scaling), so the kernel always writes
        # scale = 1.0. The buffer here is an output target for the kernel, not a real scale.
        #
        # `is not None` is sufficient here: pybind11 maps an undefined C++ torch::Tensor to
        # Python None, and the cache allocator only stores defined tensors with numel > 0
        # (see CoordinatorCacheManager::allLayerCacheBase). MHAKVCacheSpec guarantees
        # FP8 dtype always has a scale buffer, so the dummy-scale branch below is purely
        # defensive and unreachable under normal operation.
        if kv_cache.kv_scale_base is not None:
            return kv_cache.kv_scale_base
        if kv_cache.kv_cache_base.dtype == torch.float8_e4m3fn:
            num_pages = kv_cache.kv_cache_base.shape[0]
            # convert_offset_to_block_array encodes K offset = page*2, V offset = page*2+1,
            # so max offset is 2*num_pages-1 and scale buffer needs 2*num_pages blocks.
            needed = 2 * num_pages * self.attn_configs.kernel_tokens_per_block * self.attn_configs.kv_head_num
            if self._dummy_scale is None or self._dummy_scale.numel() < needed:
                self._dummy_scale = torch.ones(needed, dtype=torch.float32, device=kv_cache.kv_cache_base.device)
            return self._dummy_scale
        return None

    def refresh_sequence_lengths(
        self,
        attn_inputs: PyAttentionInputs,
        device: Optional[torch.device] = None,
        *,
        forbid_reallocation: bool = False,
        snapshot_host_lengths: bool = False,
    ) -> torch.Tensor:
        """Refresh the stable CUDA buffer consumed by decode RoPE.

        CUDA graphs capture ``data_ptr()`` from the first prepared params, so
        the buffer is allocated once and updated in place for every replay. The
        authoritative ``sequence_lengths`` mirror is used instead of
        ``sequence_lengths_plus_1_device`` because RoPE needs the current token
        position rather than the plus-one KV length, and the graph runner zeros
        padded rows only in the former. CUDA graph callers must pass
        ``forbid_reallocation=True`` and enqueue this refresh on the same stream
        as the subsequent graph replay.
        """
        sequence_lengths = attn_inputs.sequence_lengths
        if sequence_lengths is None or sequence_lengths.numel() == 0:
            raise DecodeRopeContractError(
                "decode sequence_lengths must be a non-empty tensor"
            )
        if sequence_lengths.dtype != torch.int32:
            raise DecodeRopeContractError(
                f"decode sequence_lengths must use torch.int32, got {sequence_lengths.dtype}"
            )
        source_supports_async_copy = (
            sequence_lengths.is_cuda or sequence_lengths.is_pinned()
        )
        if not source_supports_async_copy and (
            forbid_reallocation or attn_inputs.is_cuda_graph
        ):
            raise DecodeRopeContractError(
                "CUDA graph decode sequence_lengths must be CUDA or pinned CPU memory"
            )

        if device is None:
            if self._sequence_lengths_device is not None:
                device = self._sequence_lengths_device.device
            elif sequence_lengths.is_cuda:
                device = sequence_lengths.device
            else:
                sequence_lengths_plus_1 = (
                    attn_inputs.sequence_lengths_plus_1_device
                )
                if (
                    sequence_lengths_plus_1 is None
                    or not sequence_lengths_plus_1.is_cuda
                ):
                    raise DecodeRopeContractError(
                        "a CUDA target device is required when sequence_lengths is on CPU"
                    )
                device = sequence_lengths_plus_1.device

        device = torch.device(device)
        if device.type != "cuda":
            raise DecodeRopeContractError(
                f"decode sequence_lengths target must be CUDA, got {device}"
            )
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())

        needs_allocation = (
            self._sequence_lengths_device is None
            or self._sequence_lengths_device.shape != sequence_lengths.shape
            or self._sequence_lengths_device.device != device
        )
        if needs_allocation:
            if (
                self._sequence_lengths_device is not None
                and (forbid_reallocation or attn_inputs.is_cuda_graph)
            ):
                raise DecodeRopeContractError(
                    "CUDA graph replay cannot resize or move the captured sequence_lengths buffer"
                )
            if self._sequence_lengths_device is not None:
                logging.warning(
                    "Reallocating decode RoPE sequence_lengths buffer outside CUDA graph: "
                    "shape %s on %s -> shape %s on %s",
                    tuple(self._sequence_lengths_device.shape),
                    self._sequence_lengths_device.device,
                    tuple(sequence_lengths.shape),
                    device,
                )
            self._sequence_lengths_device = torch.empty(
                sequence_lengths.shape,
                dtype=torch.int32,
                device=device,
            )

        if snapshot_host_lengths and not sequence_lengths.is_cuda:
            # The next prepare can rewrite the graph's host mirror before
            # this H2D reaches the front of the replay stream. Give the copy
            # a pinned source whose lifetime is tracked by PyTorch.
            snapshot = torch.empty_like(sequence_lengths, pin_memory=True)
            snapshot.copy_(sequence_lengths)
            sequence_lengths = snapshot
        self._sequence_lengths_device.copy_(
            sequence_lengths,
            non_blocking=source_supports_async_copy,
        )
        return self._sequence_lengths_device

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: LayerKVCache,
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        if params.kv_cache_offset is None:
            raise DecodeRopeContractError("decode RoPE requires kv_cache_offset")
        if not params.sequence_lengths.is_cuda:
            raise DecodeRopeContractError(
                "decode RoPE sequence_lengths must be on CUDA"
            )
        if params.sequence_lengths is not self._sequence_lengths_device:
            raise DecodeRopeContractError(
                "decode RoPE params lost the op-owned sequence_lengths buffer"
            )
        rope_config = self.attn_configs.rope_config
        rope_cache = get_rope_cache_once(rope_config, self.attn_configs.max_seq_len)
        use_rope_cache = check_rope_cache(rope_config, rope_cache)
        # The cached decode kernel receives sequence_lengths as its position
        # pointer, even when explicit multi-axis position_ids are supplied.
        # That op-owned buffer contains one value per request. Applying the
        # position-ID stride here reads past it (e.g. Qwen4 MTP inherits 3).
        cached_decode = use_rope_cache and rope_config.style in (
            RopeStyle.Base,
            RopeStyle.Yarn,
        )
        decode_index_factor = 1 if cached_decode else rope_config.index_factor
        return _get_fused_rope_kvcache().decode_fused_rope_kvcache(
            qkv,
            params.position_ids,
            params.sequence_lengths,
            params.sequence_lengths.size(0),
            self.attn_configs.head_num,
            self.attn_configs.kv_head_num,
            self.attn_configs.size_per_head,
            kv_cache.kv_cache_base,
            params.kv_cache_offset,
            tokens_per_block=self.attn_configs.kernel_tokens_per_block,
            store_kv=False,
            kv_cache_scale=self._get_kv_scale(kv_cache),
            kv_cache_offset_h=params.kv_cache_offset_h,
            rope_cache=rope_cache.data if use_rope_cache else None,
            use_logn_attn=self.attn_configs.use_logn_attn,
            rope_style=rope_config.style,
            rope_dim=rope_config.dim,
            rope_base=rope_config.base,
            rope_scale=rope_config.scale,
            rope_beta_slow=rope_config.factor1,
            rope_beta_fast=rope_config.factor2,
            rope_original_max_position_embeddings=rope_config.max_pos,
            rope_extrapolation_factor=rope_config.extrapolation_factor,
            rope_mscale=rope_config.mscale,
            rope_offset=rope_config.offset,
            rope_index_factor=decode_index_factor,
            rope_mrope_dim1=rope_config.mrope_dim1,
            rope_mrope_dim2=rope_config.mrope_dim2,
            rope_mrope_dim3=rope_config.mrope_dim3,
        )

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        *,
        forbid_reallocation: bool = False,
        snapshot_host_lengths: bool = False,
    ) -> FusedRopeAttnParams:
        assert (
            attn_inputs.kv_cache_kernel_block_id_device is not None
            and attn_inputs.kv_cache_kernel_block_id_device.numel() > 0
        )
        kv_cache_offset = _get_fused_rope_kvcache().convert_offset_to_block_array(
            attn_inputs.kv_cache_kernel_block_id_device
        )
        kv_cache_offset_h = None  # not used
        if self.attn_configs.need_rope_kv_cache:
            sequence_lengths_device = self.refresh_sequence_lengths(
                attn_inputs,
                kv_cache_offset.device,
                forbid_reallocation=forbid_reallocation,
                snapshot_host_lengths=snapshot_host_lengths,
            )
        else:
            # The params object is retained by attention implementations even
            # when RoPE is disabled, but its sequence lengths are never consumed.
            sequence_lengths_device = attn_inputs.sequence_lengths
        return FusedRopeAttnParams(
            kv_cache_offset,
            kv_cache_offset_h,
            attn_inputs.padding_offset,
            attn_inputs.combo_position_ids,
            attn_inputs.cu_seqlens_device,
            attn_inputs.cu_kv_seqlens_device,
            attn_inputs.input_lengths,
            attn_inputs.prefix_lengths,
            sequence_lengths_device,
            0,
            0,
            attn_inputs.context_total_kv_length,
            True,
            get_scalar_type(attn_inputs.dtype),
        )
