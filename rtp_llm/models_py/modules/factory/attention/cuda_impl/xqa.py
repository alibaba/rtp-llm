import copy
import logging
import threading
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.utils.arch import get_num_device_sms, get_sm, is_sm12x
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, ParallelismConfig
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOp,
    FusedRopeKVCachePrefillOpQOut,
    LayerKVCache,
    PyAttentionInputs,
)

try:
    from rtp_llm.models_py.modules.factory.attention.cuda_impl.trtllm_gen import (
        _init_decode_cg_params,
        _prepare_cg_decode_kernel,
        _prepare_cg_spec_decode_kernel,
    )
except ImportError:
    _init_decode_cg_params = None  # type: ignore[assignment]
    _prepare_cg_decode_kernel = None  # type: ignore[assignment]
    _prepare_cg_spec_decode_kernel = None  # type: ignore[assignment]

# Constants
DEFAULT_XQA_WORKSPACE_SIZE_MB = 248
DEFAULT_XQA_SEMAPHORES_SIZE_BYTES = 8 * 1024 * 1024

# Shared per-device workspace & semaphore buffers (all rank FMHA ops serialize
# on the compute stream, so CUDA graph buckets share one scratch buffer).
_g_xqa_workspace_by_device: dict[int, torch.Tensor] = {}
_g_xqa_semaphores_by_device: dict[int, torch.Tensor] = {}
_g_xqa_pool_lock = threading.Lock()


def _resolve_cuda_device_index(device: str | torch.device = "cuda") -> int:
    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError(
            f"XQA scratch buffers require CUDA device, got {target_device}"
        )
    return (
        target_device.index
        if target_device.index is not None
        else torch.cuda.current_device()
    )


def _get_shared_xqa_buffer(
    cache: dict[int, torch.Tensor],
    size_bytes: int,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    dev_idx = _resolve_cuda_device_index(device)
    with _g_xqa_pool_lock:
        buf = cache.get(dev_idx)
        if buf is None:
            buf = torch.zeros(
                size_bytes,
                dtype=torch.uint8,
                device=torch.device("cuda", dev_idx),
            )
            cache[dev_idx] = buf
        return buf


def get_xqa_workspace_buffer(
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Return the per-device shared XQA workspace buffer."""
    return _get_shared_xqa_buffer(
        _g_xqa_workspace_by_device,
        DEFAULT_XQA_WORKSPACE_SIZE_MB * 1024 * 1024,
        device,
    )


def get_xqa_semaphores_buffer(
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Return the per-device shared XQA semaphore buffer."""
    return _get_shared_xqa_buffer(
        _g_xqa_semaphores_by_device,
        DEFAULT_XQA_SEMAPHORES_SIZE_BYTES,
        device,
    )


def release_xqa_workspace_buffer(buffer: Optional[torch.Tensor] = None) -> None:
    """Retain the per-device shared XQA workspace buffer across op lifecycles."""
    del buffer


SM90_XQA_BS1_LONG_MIN_BLOCKS = 94


def _compute_sm90_adaptive_xqa_cap(batch_size: int) -> int:
    """Return SM90 adaptive split-K CTA cap: 16 for bs<=4, 12 for 5..7, 8 for bs>=8."""
    if batch_size <= 4:
        return 16
    if batch_size >= 8:
        return 8
    return 12


def _compute_xqa_nb_sub_seq(
    sm_count: int, batch_size: int, num_kv_heads: int, max_blocks: int
) -> int:
    """Compute XQA split-K block count with SM90 adaptive and long-context caps."""
    nb_sub_seq = min(sm_count // max(1, batch_size * num_kv_heads), max_blocks)
    try:
        is_sm9 = get_sm()[0] == 9
    except Exception:
        is_sm9 = False
    if is_sm9:
        if batch_size == 1 and max_blocks >= SM90_XQA_BS1_LONG_MIN_BLOCKS:
            cap = 32
        else:
            cap = _compute_sm90_adaptive_xqa_cap(batch_size)
        nb_sub_seq = min(cap, nb_sub_seq)
    return max(1, nb_sub_seq)


@dataclass
class XQAParams:
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    batch_size: int
    max_seq_len: int
    # FP8 KV cache uses direct cast (no dynamic scaling), so per-block scale is always 1.0.
    # See fused_rope_kvcache_kernel.cu: s_max is hardcoded to 128, stored scale = 128/128 = 1.0.
    q_scale: float = 1.0
    kv_scale: float = 1.0
    o_scale: float = 1.0

    @property
    def block_tables(self) -> torch.Tensor:
        return self.page_table


def _is_valid_device_i32_vec(
    tensor: Optional[torch.Tensor], min_numel: int
) -> bool:
    return (
        tensor is not None
        and tensor.is_cuda
        and tensor.dtype == torch.int32
        and tensor.is_contiguous()
        and tensor.numel() >= min_numel
    )


def _is_valid_device_block_table(
    tensor: Optional[torch.Tensor], rows: int, cols: int
) -> bool:
    return (
        tensor is not None
        and tensor.is_cuda
        and tensor.dtype == torch.int32
        and tensor.dim() == 2
        and tensor.is_contiguous()
        and tensor.shape[0] == rows
        and tensor.shape[1] == cols
    )


class XQADecodeImpl(FMHAImplBase):

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = XQAWrapper(attn_configs, attn_inputs)
        self.rope_kvcache_impl = FusedRopeKVCacheDecodeOp(attn_configs)

        self.attn_inputs = attn_inputs

        self.fmha_params = self.fmha_impl.prepare(attn_inputs)
        self.rope_params = self.rope_kvcache_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        kv_cache_offset = (
            getattr(self.rope_params, "kv_cache_offset", None)
            if self.need_rope_kv_cache
            else None
        )
        block_ids = attn_inputs.kv_cache_kernel_block_id_device
        bs = self.fmha_impl._batch_size
        if (
            _init_decode_cg_params is not None
            and block_ids is not None
            and block_ids.dim() == 2
            and block_ids.shape[0] == bs
            and self.fmha_impl._seq_lens_i32 is not None
        ):
            self._cg = _init_decode_cg_params(
                bs,
                block_ids,
                self.fmha_impl._seq_lens_i32,
                kv_cache_offset,
                skip_kv_offset=(kv_cache_offset is None),
            )
        else:
            self._cg = None

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if attn_inputs.is_prefill:
            return False
        # XQA has no SM120 binding. Let PyFlashinferDecodeImpl handle SM120.
        if is_sm12x():
            return False
        sm_major = get_sm()[0]
        if sm_major not in [9, 10]:
            return False
        group_size = attn_configs.head_num // attn_configs.kv_head_num
        return (
            attn_configs.dtype in [torch.bfloat16, torch.float16, torch.float8_e4m3fn]
            and 1 <= group_size <= 16
            and attn_configs.size_per_head in [64, 128, 256]
            and attn_configs.kernel_tokens_per_block in [16, 32, 64, 128]
        )

    def _get_fusable_rope_seq_lens_buffer(self) -> Optional[torch.Tensor]:
        if not self.need_rope_kv_cache or self._cg is None:
            return None
        buf = getattr(self.rope_kvcache_impl, "_sequence_lengths_device", None)
        if (
            isinstance(buf, torch.Tensor)
            and buf.is_cuda
            and buf.dtype == torch.int32
            and buf.is_contiguous()
            and buf.numel() == self._cg.N
        ):
            return buf
        return None

    @property
    def requires_host_mirrors(self) -> bool:
        return bool(
            self.need_rope_kv_cache and self._get_fusable_rope_seq_lens_buffer() is None
        )

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if self.need_rope_kv_cache:
            fmha_input = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        else:
            fmha_input = qkv

        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        return self.fmha_impl.forward(fmha_input, kv_cache, self.fmha_params)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        p = self._cg
        new_pt = attn_inputs.kv_cache_kernel_block_id_device
        src = getattr(attn_inputs, "sequence_lengths_plus_1_device", None)
        if (
            p is not None
            and _prepare_cg_decode_kernel is not None
            and self.fmha_impl._q_len_per_req == 1
            and _is_valid_device_i32_vec(src, p.N)
            and _is_valid_device_block_table(new_pt, p.N, p.M)
        ):
            if (
                self.fmha_params.page_table is not None
                and new_pt.data_ptr() != self.fmha_params.page_table.data_ptr()
            ):
                self.fmha_params.page_table.copy_(new_pt, non_blocking=True)
            skip_kv_offset = p.kv_cache_offset is None
            kv_offset_arg = (
                p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens
            )
            rope_buf = self._get_fusable_rope_seq_lens_buffer()
            if rope_buf is not None:
                _prepare_cg_decode_kernel[p.grid](
                    src,
                    p.seq_lens,
                    new_pt,
                    kv_offset_arg,
                    p.N,
                    p.M,
                    p.total_bm,
                    BLOCK_SIZE=p.BLOCK_SIZE,
                    rope_seq_lens_out_ptr=rope_buf,
                    HAS_ROPE_SEQ_LENS=True,
                    SKIP_KV_OFFSET=skip_kv_offset,
                )
                if self.rope_params is not None:
                    self.rope_params.sequence_lengths = rope_buf
                return

            _prepare_cg_decode_kernel[p.grid](
                src,
                p.seq_lens,
                new_pt,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                SKIP_KV_OFFSET=skip_kv_offset,
            )
            if self.need_rope_kv_cache:
                seq_lens_dev = self.rope_kvcache_impl.refresh_sequence_lengths(
                    attn_inputs, forbid_reallocation=True
                )
                if self.rope_params is not None:
                    self.rope_params.sequence_lengths = seq_lens_dev
            return

        self.fmha_impl.prepare_for_cuda_graph_replay(attn_inputs)

        new_fmha_params = self.fmha_impl.make_params(attn_inputs)
        # page_table 来自 attn_inputs.kv_cache_kernel_block_id_device，在生产路径中
        # 由 C++ CudaGraphRunner 预分配固定地址 tensor 并通过 in-place D2D copy 更新内容，
        # 因此这里赋值后 data_ptr 与 graph 捕获时一致，replay 安全。
        self.fmha_params.page_table = new_fmha_params.page_table
        self.fmha_params.seq_lens = new_fmha_params.seq_lens
        self.fmha_params.batch_size = new_fmha_params.batch_size
        self.fmha_params.max_seq_len = new_fmha_params.max_seq_len

        if self.need_rope_kv_cache:
            new_rope_params = self.rope_kvcache_impl.prepare(
                attn_inputs, forbid_reallocation=True
            )
            new_offset = new_rope_params.kv_cache_offset
            old_offset = self.rope_params.kv_cache_offset
            common.copy_kv_cache_offset(old_offset, new_offset)
            self.rope_params.sequence_lengths = new_rope_params.sequence_lengths


def _load_xqa_fn():
    """Load FlashInfer's XQA kernel. rtp_kernel no longer ships an XQA wrapper."""
    import inspect

    from flashinfer.xqa import xqa as fi_xqa

    return fi_xqa, inspect.signature(fi_xqa).parameters


class XQAWrapper:
    def __init__(
        self,
        config: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
    ):
        self.config = config
        self.attn_inputs = attn_inputs
        self.cu_qseqlens = attn_inputs.cu_seqlens_device
        assert not self.attn_inputs.is_prefill, "XQA is not supported"
        page_table = attn_inputs.kv_cache_kernel_block_id_device
        self._device: str | torch.device = (
            page_table.device
            if page_table is not None and page_table.is_cuda
            else "cuda"
        )
        self.workspace_buffer = get_xqa_workspace_buffer(self._device)
        self.semaphores = get_xqa_semaphores_buffer(self._device)

        self.enable_pdl = False
        self._sm_count = 1
        try:
            compute_capability = torch.cuda.get_device_capability(self._device)
            self.enable_pdl = compute_capability[0] >= 9
            self._sm_count = get_num_device_sms()
        except Exception as e:
            logging.warning(
                f"[XQA] Failed to get GPU compute capability, PDL optimization disabled: {e}"
            )

        self._xqa_fn, self._xqa_parameters = _load_xqa_fn()

        self._batch_size: int = 0
        self._q_len_per_req: int = 0
        self._spec_mask: Optional[torch.Tensor] = None
        self._output_buffer: Optional[torch.Tensor] = None
        self._seq_lens_i32: Optional[torch.Tensor] = None
        self._seq_lens_4d: Optional[torch.Tensor] = None

    def __del__(self):
        ws = getattr(self, "workspace_buffer", None)
        if ws is not None:
            release_xqa_workspace_buffer(ws)

    def support(self, attn_inputs: Any) -> bool:
        group_size = self.config.head_num // self.config.kv_head_num
        input_type_supported = self.config.dtype in [torch.bfloat16, torch.float16]
        output_type_supported = self.config.dtype in [
            torch.bfloat16,
            torch.float16,
            torch.float8_e4m3fn,
        ]
        group_size_supported = 1 <= group_size <= 16
        head_dim_supported = self.config.size_per_head in [64, 128, 256]
        page_size_supported = self.config.kernel_tokens_per_block in [16, 32, 64, 128]
        return (
            input_type_supported
            and output_type_supported
            and group_size_supported
            and head_dim_supported
            and page_size_supported
        )

    def _compute_batch_geometry(self, attn_inputs: PyAttentionInputs) -> None:
        cu_seqlens = attn_inputs.decode_cu_seqlens
        seqlens = torch.diff(cu_seqlens).tolist()
        assert (
            len(set(seqlens)) == 1
        ), f"All sequences must have the same length for XQA, got lengths: {seqlens}"
        self._q_len_per_req = seqlens[0]
        self._batch_size = len(seqlens)

    def _compute_spec_mask(self, device: str | torch.device = "cuda") -> None:
        q_len = self._q_len_per_req
        bs = self._batch_size
        if q_len <= 1:
            self._spec_mask = None
            return
        num_packed_masks_per_token = (q_len + 31) // 32
        q_indices = torch.arange(q_len, device=device, dtype=torch.int32).unsqueeze(1)
        kv_indices = torch.arange(q_len, device=device, dtype=torch.int32).unsqueeze(0)
        causal_bool_mask = kv_indices <= q_indices

        padded_seq_len = num_packed_masks_per_token * 32
        if padded_seq_len > q_len:
            padding = torch.zeros(
                q_len,
                padded_seq_len - q_len,
                device=device,
                dtype=torch.bool,
            )
            causal_bool_mask = torch.cat([causal_bool_mask, padding], dim=1)

        causal_bool_mask = causal_bool_mask.view(q_len, num_packed_masks_per_token, 32)
        bit_positions = torch.tensor(
            [1 << i for i in range(32)], device=device, dtype=torch.int64
        )
        mask_uint32 = (
            (causal_bool_mask.to(torch.int64) * bit_positions)
            .sum(dim=-1)
            .to(torch.uint32)
        )
        mask_uint32 = (
            mask_uint32.unsqueeze(0)
            .expand(bs, q_len, num_packed_masks_per_token)
            .contiguous()
        )
        self._spec_mask = mask_uint32.view(torch.uint16)

    def _alloc_buffers(
        self,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str | torch.device = "cuda",
    ) -> None:
        bs = self._batch_size
        q_len = self._q_len_per_req
        self._output_buffer = torch.zeros(
            bs,
            1,
            q_len,
            num_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )
        self._seq_lens_i32 = torch.zeros(bs, dtype=torch.int32, device=device)
        self._seq_lens_4d = self._seq_lens_i32.view(torch.uint32).unsqueeze(1)

    def _update_seq_lens_4d(
        self,
        seq_lens: torch.Tensor,
        seq_lens_plus_1_device: Optional[torch.Tensor] = None,
    ) -> None:
        """Update _seq_lens_4d from device plus-1 lengths or CPU seq_lens.

        Must be called OUTSIDE CUDA graph capture.
        """
        assert self._seq_lens_i32 is not None and self._seq_lens_4d is not None
        bs = self._batch_size
        if (
            self._q_len_per_req == 1
            and seq_lens_plus_1_device is not None
            and seq_lens_plus_1_device.is_cuda
            and seq_lens_plus_1_device.dtype == torch.int32
            and seq_lens_plus_1_device.numel() >= bs
        ):
            self._seq_lens_i32[:bs].copy_(
                seq_lens_plus_1_device[:bs], non_blocking=True
            )
            return
        new_seq_lens = (seq_lens[:bs] + self._q_len_per_req).to(torch.int32)
        self._seq_lens_i32[:bs].copy_(new_seq_lens, non_blocking=seq_lens.is_cuda)

    def make_params(
        self,
        attn_inputs: PyAttentionInputs,
        q_scale: float = 1.0,
        kv_scale: float = 1.0,
        o_scale: float = 1.0,
    ) -> XQAParams:
        return XQAParams(
            page_table=attn_inputs.kv_cache_kernel_block_id_device,
            seq_lens=attn_inputs.sequence_lengths,
            batch_size=attn_inputs.sequence_lengths.size(0),
            max_seq_len=(
                attn_inputs.sequence_lengths.max().item() + 1
                if attn_inputs.sequence_lengths.numel() > 0
                else 0
            ),
            q_scale=q_scale,
            kv_scale=kv_scale,
            o_scale=o_scale,
        )

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        q_scale: float = 1.0,
        kv_scale: float = 1.0,
        o_scale: float = 1.0,
    ) -> XQAParams:
        self._compute_batch_geometry(attn_inputs)
        self._compute_spec_mask(self._device)
        self._alloc_buffers(
            self.config.head_num,
            self.config.size_per_head,
            self.config.dtype,
            self._device,
        )
        self._update_seq_lens_4d(
            attn_inputs.sequence_lengths,
            getattr(attn_inputs, "sequence_lengths_plus_1_device", None),
        )
        return self.make_params(attn_inputs, q_scale, kv_scale, o_scale)

    def prepare_for_cuda_graph_replay(self, attn_inputs: PyAttentionInputs) -> None:
        self._update_seq_lens_4d(
            attn_inputs.sequence_lengths,
            getattr(attn_inputs, "sequence_lengths_plus_1_device", None),
        )

    def forward(
        self,
        q: torch.Tensor,  # [total_tokens, num_heads, head_dim]
        kv_cache: LayerKVCache,
        fmha_params: XQAParams,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache,
                self.config.kv_head_num,
                self.config.kernel_tokens_per_block,
                self.config.size_per_head,
            )
        k_cache = paged_kv_cache[:, 0, ...]
        v_cache = paged_kv_cache[:, 1, ...]
        page_table = fmha_params.page_table
        num_kv_heads = k_cache.shape[1]
        page_size = k_cache.shape[2]

        batch_size = self._batch_size
        q_len_per_req = self._q_len_per_req

        q_4d = q.reshape(batch_size, q_len_per_req, q.shape[1], q.shape[2])

        seq_lens_4d = self._seq_lens_4d[:batch_size]

        q_4d = q_4d.unsqueeze(1).contiguous()
        assert self._output_buffer is not None
        # FlashInfer XQA kernels (mha.cu and mha_sm90.cu) overwrite every output
        # element directly via direct stores across single-block and split-KV paths.
        output = self._output_buffer

        q_scale = fmha_params.q_scale
        kv_scale = fmha_params.kv_scale
        o_scale = fmha_params.o_scale
        rcp_out_scale = 1.0 / o_scale if o_scale != 1.0 else 1.0

        xqa_kwargs = dict(
            q=q_4d,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            seq_lens=seq_lens_4d,
            output=output,
            workspace_buffer=self.workspace_buffer,
            semaphores=self.semaphores,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            kv_layout="HND",
            enable_pdl=self.enable_pdl,
            q_seq_len=q_len_per_req,
            mask=self._spec_mask,
            sinks=None,
            q_scale=q_scale,
            kv_scale=kv_scale,
            rcp_out_scale=rcp_out_scale,
        )
        # Older wrappers accept a caller-selected KV split to fill the SMs
        # at small batch sizes (matches TRT-LLM XQA in mha.cu; during CUDA graph
        # capture max_seq_len is dummy=1 so use page_table width). Newer wrappers
        # (FlashInfer >= 0.7.5) choose the split internally and drop these kwargs.
        if "nb_sub_seq_per_seq" in self._xqa_parameters:
            _XQA_TILE_TOKENS = 64
            max_blocks = (
                max(1, int(page_table.shape[1]))
                if self.attn_inputs.is_cuda_graph
                and page_table is not None
                and page_table.dim() >= 2
                else (fmha_params.max_seq_len + _XQA_TILE_TOKENS - 1)
                // _XQA_TILE_TOKENS
            )
            xqa_kwargs["nb_sub_seq_per_seq"] = _compute_xqa_nb_sub_seq(
                self._sm_count, batch_size, num_kv_heads, max_blocks
            )
        if "use_qgmma" in self._xqa_parameters:
            xqa_kwargs["use_qgmma"] = True
        if "k_sf_cache" in self._xqa_parameters:
            xqa_kwargs["k_sf_cache"] = None
            xqa_kwargs["v_sf_cache"] = None
        self._xqa_fn(**xqa_kwargs)
        return output


def _fixed_width_active_prefix(
    input_lengths: Optional[torch.Tensor],
) -> Optional[Tuple[int, int]]:
    """Return ``(active_batch_size, query_width)`` for uniform or zero-padded batches."""
    if input_lengths is None or input_lengths.dim() != 1 or input_lengths.numel() == 0:
        return None
    lengths = [int(length) for length in input_lengths.detach().cpu().tolist()]
    query_width = lengths[0]
    if query_width <= 0:
        return None
    active_batch_size = 0
    while (
        active_batch_size < len(lengths) and lengths[active_batch_size] == query_width
    ):
        active_batch_size += 1
    if active_batch_size == 0 or any(
        length != 0 for length in lengths[active_batch_size:]
    ):
        return None
    return active_batch_size, query_width


def _rope_capture_inputs(attn_inputs: PyAttentionInputs) -> PyAttentionInputs:
    """Retain graph-owned device length buffers in fused-RoPE parameters."""
    rope_inputs = copy.copy(attn_inputs)
    if (
        attn_inputs.input_lengths_device is not None
        and attn_inputs.input_lengths_device.numel() > 0
    ):
        rope_inputs.input_lengths = attn_inputs.input_lengths_device
    if (
        attn_inputs.prefix_lengths_device is not None
        and attn_inputs.prefix_lengths_device.numel() > 0
    ):
        rope_inputs.prefix_lengths = attn_inputs.prefix_lengths_device
    return rope_inputs


def _resolve_dev_lengths(
    dev_tensor: Optional[torch.Tensor],
    host_or_tensor: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    if dev_tensor is not None and dev_tensor.numel() > 0 and dev_tensor.is_cuda:
        return dev_tensor
    assert host_or_tensor is not None
    return (
        host_or_tensor
        if host_or_tensor.is_cuda
        else host_or_tensor.to(device, non_blocking=True)
    )


class XQASpecVerifyImpl(FMHAImplBase):
    """XQA split-KV paged attention for speculative verification on SM90/SM100."""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        geometry = _fixed_width_active_prefix(attn_inputs.input_lengths)
        if geometry is None:
            raise ValueError("invalid fixed-width spec-verify geometry for XQA")
        active_bs, q_len = geometry
        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self._batch_size = (
            int(attn_inputs.input_lengths.size(0))
            if attn_inputs.is_cuda_graph
            else active_bs
        )
        self._q_len_per_req = q_len
        self._page_table = attn_inputs.kv_cache_kernel_block_id_device
        assert self._page_table is not None
        device = self._page_table.device

        self.rope_kvcache_impl = FusedRopeKVCachePrefillOpQOut(attn_configs)
        rope_inputs = (
            _rope_capture_inputs(attn_inputs)
            if attn_inputs.is_cuda_graph
            else attn_inputs
        )
        self.rope_params = self.rope_kvcache_impl.prepare(rope_inputs)
        if attn_inputs.is_cuda_graph and self.rope_params.max_prefix_length <= 0:
            # Ensure graph capture keeps paged prefix counting active for replay.
            self.rope_params.max_prefix_length = 1
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        self.workspace_buffer = get_xqa_workspace_buffer(device)
        self.semaphores = get_xqa_semaphores_buffer(device)
        self._xqa_fn, self._xqa_parameters = _load_xqa_fn()
        self.enable_pdl = False
        self._sm_count = 1
        try:
            cc = torch.cuda.get_device_capability(device)
            self.enable_pdl = cc[0] >= 9
            self._sm_count = get_num_device_sms()
        except Exception as e:
            logging.warning(f"[XQA] Failed to get device info: {e}")

        self._output_buffer = torch.zeros(
            self._batch_size,
            1,
            q_len,
            attn_configs.head_num,
            attn_configs.size_per_head,
            dtype=attn_configs.dtype,
            device=device,
        )
        self._seq_lens_i32 = torch.zeros(
            self._batch_size, dtype=torch.int32, device=device
        )
        self._seq_lens_4d = self._seq_lens_i32.view(torch.uint32).unsqueeze(1)
        self._spec_mask = self._build_spec_mask(self._batch_size, q_len, device)
        self._first_layer_idx: Optional[int] = None
        self._pfx_dev = (
            attn_inputs.prefix_lengths_device
            if (
                attn_inputs.is_cuda_graph
                and attn_inputs.prefix_lengths_device is not None
                and attn_inputs.prefix_lengths_device.is_cuda
            )
            else None
        )
        self._inp_dev = (
            attn_inputs.input_lengths_device
            if (
                attn_inputs.is_cuda_graph
                and attn_inputs.input_lengths_device is not None
                and attn_inputs.input_lengths_device.is_cuda
            )
            else None
        )
        self._update_seq_lens(attn_inputs)
        self.fmha_params = XQAParams(
            page_table=self._page_table,
            seq_lens=self._seq_lens_i32,
            batch_size=self._batch_size,
            max_seq_len=0,
        )
        kv_cache_offset = (
            getattr(self.rope_params, "kv_cache_offset", None)
            if self.need_rope_kv_cache
            else None
        )
        if (
            _init_decode_cg_params is not None
            and attn_inputs.is_cuda_graph
            and self._page_table.dim() == 2
            and self._page_table.size(0) == self._batch_size
        ):
            self._cg = _init_decode_cg_params(
                self._batch_size,
                self._page_table,
                self._seq_lens_i32,
                kv_cache_offset,
                skip_kv_offset=(kv_cache_offset is None),
            )
        else:
            self._cg = None

        num_kv_heads = attn_configs.kv_head_num
        if attn_inputs.is_cuda_graph:
            max_blocks = max(1, int(self._page_table.shape[1]))
        else:
            pfx = _resolve_dev_lengths(
                attn_inputs.prefix_lengths_device, attn_inputs.prefix_lengths, device
            )
            max_kv_len = (
                int(pfx[: self._batch_size].max().item()) + q_len
                if self._batch_size > 0
                else q_len
            )
            max_blocks = max(1, (max_kv_len + 63) // 64)
        self._nb_sub_seq = _compute_xqa_nb_sub_seq(
            self._sm_count, self._batch_size, num_kv_heads, max_blocks
        )

    @property
    def requires_host_mirrors(self) -> bool:
        if (
            self._pfx_dev is None
            or self._inp_dev is None
            or self._cg is None
            or self._cg.kv_cache_offset is None
        ):
            return True
        rp = self.rope_params
        return not (
            rp.cu_seqlens is not None
            and rp.cu_seqlens.is_cuda
            and rp.cu_kv_seqlens is not None
            and rp.cu_kv_seqlens.is_cuda
            and rp.prefix_lengths_device is not None
            and rp.prefix_lengths_device.is_cuda
            and (rp.padding_offset is None or rp.padding_offset.is_cuda)
            and (
                rp.position_ids is None
                or rp.position_ids.numel() == 0
                or rp.position_ids.is_cuda
            )
        )

    def __del__(self) -> None:
        ws = getattr(self, "workspace_buffer", None)
        if ws is not None:
            release_xqa_workspace_buffer(ws)

    @staticmethod
    def _build_spec_mask(
        bs: int, q_len: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        if q_len <= 1:
            return None
        num_packed = (q_len + 31) // 32
        q_idx = torch.arange(q_len, device=device, dtype=torch.int32).unsqueeze(1)
        kv_idx = torch.arange(q_len, device=device, dtype=torch.int32).unsqueeze(0)
        causal = kv_idx <= q_idx
        padded = num_packed * 32
        if padded > q_len:
            causal = torch.cat(
                [causal, torch.zeros(q_len, padded - q_len, device=device, dtype=torch.bool)],
                dim=1,
            )
        causal = causal.view(q_len, num_packed, 32)
        bits = torch.tensor(
            [1 << i for i in range(32)], device=device, dtype=torch.int64
        )
        u32 = (causal.to(torch.int64) * bits).sum(dim=-1).to(torch.uint32)
        return u32.unsqueeze(0).expand(bs, q_len, num_packed).contiguous().view(
            torch.uint16
        )

    def _update_seq_lens(self, attn_inputs: PyAttentionInputs) -> None:
        dev = self._seq_lens_i32.device
        bs = self._batch_size
        pfx = _resolve_dev_lengths(
            attn_inputs.prefix_lengths_device, attn_inputs.prefix_lengths, dev
        )
        inp = _resolve_dev_lengths(
            attn_inputs.input_lengths_device, attn_inputs.input_lengths, dev
        )
        torch.add(pfx[:bs], inp[:bs], out=self._seq_lens_i32)
        # Clamp padding rows (where prefix=0, input=0) to >= q_len so XQA's
        # internal (seq_len - q_seq_len) computation never underflows uint32.
        self._seq_lens_i32.clamp_(min=self._q_len_per_req)

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        if is_sm12x() or get_sm()[0] not in (9, 10):
            return False
        if (
            attn_configs.use_mla
            or not attn_configs.is_causal
            or not attn_configs.need_rope_kv_cache
            or attn_configs.q_scaling != 1.0
            or attn_configs.softmax_extra_scale != 1.0
            or not attn_inputs.is_prefill
            or not getattr(attn_inputs, "is_target_verify", False)
        ):
            return False
        if (
            attn_inputs.input_lengths is None
            or attn_inputs.input_lengths.numel() == 0
            or attn_inputs.prefix_lengths is None
            or attn_inputs.prefix_lengths.numel() == 0
            or attn_inputs.kv_cache_kernel_block_id_device is None
            or attn_inputs.kv_cache_kernel_block_id_device.numel() == 0
        ):
            return False
        if attn_configs.kv_head_num <= 0 or attn_configs.head_num % attn_configs.kv_head_num != 0:
            return False
        group_size = attn_configs.head_num // attn_configs.kv_head_num
        if not (
            1 <= group_size <= 16
            and attn_configs.size_per_head in (64, 128, 256)
            and attn_configs.kernel_tokens_per_block in (16, 32, 64, 128)
            and attn_configs.dtype in (torch.bfloat16, torch.float16)
            and attn_configs.kv_cache_dtype in (KvCacheDataType.BASE, KvCacheDataType.FP8)
        ):
            return False
        geometry = _fixed_width_active_prefix(attn_inputs.input_lengths)
        if geometry is None:
            return False
        active_bs, q_len = geometry
        return (
            1 < q_len <= 16
            and attn_inputs.prefix_lengths.numel() >= active_bs
            and attn_inputs.kv_cache_kernel_block_id_device.size(0) >= active_bs
        )

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        assert kv_cache is not None
        q = self.rope_kvcache_impl.forward(qkv, kv_cache, self.rope_params)
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache,
                self.attn_configs.kv_head_num,
                self.attn_configs.kernel_tokens_per_block,
                self.attn_configs.size_per_head,
            )
        k_cache = paged_kv_cache[:, 0, ...]
        v_cache = paged_kv_cache[:, 1, ...]
        page_table = self._page_table[: self._batch_size]
        num_kv_heads = k_cache.shape[1]
        page_size = k_cache.shape[2]
        q_4d = (
            q.reshape(
                self._batch_size,
                self._q_len_per_req,
                self.attn_configs.head_num,
                self.attn_configs.size_per_head,
            )
            .unsqueeze(1)
            .contiguous()
        )
        # FlashInfer XQA kernels (mha.cu and mha_sm90.cu) overwrite every output
        # element directly via direct stores across single-block and split-KV paths.
        xqa_kwargs = dict(
            q=q_4d,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            seq_lens=self._seq_lens_4d,
            output=self._output_buffer,
            workspace_buffer=self.workspace_buffer,
            semaphores=self.semaphores,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            kv_layout="HND",
            enable_pdl=self.enable_pdl,
            q_seq_len=self._q_len_per_req,
            mask=self._spec_mask,
            sinks=None,
            q_scale=1.0,
            kv_scale=1.0,
            rcp_out_scale=1.0,
        )
        if "nb_sub_seq_per_seq" in self._xqa_parameters:
            xqa_kwargs["nb_sub_seq_per_seq"] = self._nb_sub_seq
        if "use_qgmma" in self._xqa_parameters:
            xqa_kwargs["use_qgmma"] = True
        if "k_sf_cache" in self._xqa_parameters:
            xqa_kwargs["k_sf_cache"] = None
            xqa_kwargs["v_sf_cache"] = None
        if self._pfx_dev is not None and self._inp_dev is not None:
            if self._first_layer_idx is None:
                self._first_layer_idx = layer_idx
            if layer_idx == self._first_layer_idx:
                torch.add(
                    self._pfx_dev[: self._batch_size],
                    self._inp_dev[: self._batch_size],
                    out=self._seq_lens_i32,
                )
                self._seq_lens_i32.clamp_(min=self._q_len_per_req)
        self._xqa_fn(**xqa_kwargs)
        return self._output_buffer.view(
            -1, self.attn_configs.head_num * self.attn_configs.size_per_head
        )

    def support_cuda_graph(self) -> bool:
        return True

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        p = self._cg
        new_pt = attn_inputs.kv_cache_kernel_block_id_device
        pfx_dev = getattr(attn_inputs, "prefix_lengths_device", None)
        inp_dev = getattr(attn_inputs, "input_lengths_device", None)
        if (
            p is not None
            and _prepare_cg_spec_decode_kernel is not None
            and _is_valid_device_i32_vec(pfx_dev, p.N)
            and _is_valid_device_i32_vec(inp_dev, p.N)
            and _is_valid_device_block_table(new_pt, p.N, p.M)
        ):
            if new_pt.data_ptr() != self._page_table.data_ptr():
                self._page_table.copy_(new_pt, non_blocking=True)
            skip_kv_offset = p.kv_cache_offset is None
            kv_offset_arg = (
                p.kv_cache_offset if p.kv_cache_offset is not None else p.seq_lens
            )
            _prepare_cg_spec_decode_kernel[p.grid](
                pfx_dev,
                inp_dev,
                p.seq_lens,
                new_pt,
                kv_offset_arg,
                p.N,
                p.M,
                p.total_bm,
                BLOCK_SIZE=p.BLOCK_SIZE,
                SKIP_KV_OFFSET=skip_kv_offset,
            )
            return

        if self._pfx_dev is None or self._inp_dev is None:
            self._update_seq_lens(attn_inputs)
        if new_pt is not None and new_pt.data_ptr() != self._page_table.data_ptr():
            rows = min(self._page_table.size(0), new_pt.size(0))
            cols = min(self._page_table.size(1), new_pt.size(1))
            self._page_table[:rows, :cols].copy_(
                new_pt[:rows, :cols], non_blocking=True
            )
        if self.need_rope_kv_cache:
            new_offset = self.rope_kvcache_impl.prepare_kv_cache_offset(attn_inputs)
            if new_offset is not None and self.rope_params.kv_cache_offset is not None:
                common.copy_kv_cache_offset(
                    self.rope_params.kv_cache_offset, new_offset
                )
