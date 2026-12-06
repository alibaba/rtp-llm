"""ERNIE-5.5 DSpARK block-diffusion draft model (GptModelBase subclass)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.ernie55.model import Ernie55Model
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
    as_attention_inputs_by_tag,
    create_tagged_cache_store_writer,
    primary_attention_inputs,
)
from rtp_llm.models_py.modules.ernie55.attention import (
    _h_attend,
    _h_output,
    _h_project,
    _h_rope_table,
    _rope_tail,
)
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import ErnieFp8Linear
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_masked_fp8_scale,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    SWA_KV_TAG,
    ErniePagedPools,
    block_tables_for,
)
from rtp_llm.models_py.modules.ernie55.prefill.forward import (
    build_ernie55_prefill_cp_ctx,
)
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    ernie_h_dspark_build_propose_indices,
    ernie_h_dspark_commit_kv,
    ernie_h_dspark_propose_kv_gather,
    ernie_h_dspark_scatter_kv,
    ernie_h_sparse_attn,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import _align_sparse_k
from rtp_llm.models_py.speculative.dspark_proposer_mixin import (
    DSparkProposerMixin,
    optional_tensor,
)
from rtp_llm.ops import RoleType
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

_CPP_PADDED_COPY_2D = None
try:
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_padded_copy_2d as _CPP_PADDED_COPY_2D,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_PADDED_COPY_2D = None

if triton is not None:

    @triton.jit
    def _dspark_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_x_m,
        stride_out_m,
        dim,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        c_offs = tl.arange(0, BLOCK_D)
        c_mask = c_offs < dim
        x_base = x_ptr + pid_m * tl.cast(stride_x_m, tl.int64)
        xf = tl.load(x_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        sum_sq = tl.sum(xf * xf, axis=0)
        rstd = tl.rsqrt(sum_sq / tl.cast(dim, tl.float32) + eps)
        wf = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        out = (xf * rstd * wf).to(out_ptr.dtype.element_ty)
        out_base = out_ptr + pid_m * tl.cast(stride_out_m, tl.int64)
        tl.store(out_base + c_offs, out, mask=c_mask)

    @triton.jit(do_not_specialize=["row_count", "batch_size"])
    def _dspark_commit_meta_kernel(
        prefix_ptr,
        lengths_ptr,
        req_ptr,
        pos_ptr,
        committed_ends_ptr,
        batch_size,
        row_count,
        BLOCK_B: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = tl.arange(0, BLOCK_B)
        b_mask = b_offs < batch_size
        pref_b = tl.load(prefix_ptr + b_offs, mask=b_mask, other=0).to(tl.int64)
        len_b = tl.load(lengths_ptr + b_offs, mask=b_mask, other=0).to(tl.int64)
        stops_b = tl.cumsum(len_b, axis=0)
        starts_b = stops_b - len_b
        if pid == 0:
            committed_b = (pref_b + len_b).to(tl.int32)
            tl.store(committed_ends_ptr + b_offs, committed_b, mask=b_mask)

        r_offs = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = r_offs < tl.cast(row_count, tl.int64)
        hit = (
            (r_offs[:, None] >= starts_b[None, :])
            & (r_offs[:, None] < stops_b[None, :])
            & b_mask[None, :]
        )
        any_hit = tl.sum(hit.to(tl.int32), axis=1) > 0
        req_vals = tl.sum(tl.where(hit, b_offs[None, :], 0), axis=1)
        zero_i64 = tl.cast(0, tl.int64)
        start_vals = tl.sum(tl.where(hit, starts_b[None, :], zero_i64), axis=1)
        pref_vals = tl.sum(tl.where(hit, pref_b[None, :], zero_i64), axis=1)
        pos_vals = pref_vals + (r_offs - start_vals)
        out_req = tl.where(any_hit, req_vals.to(tl.int32), -1)
        out_pos = tl.where(any_hit, pos_vals.to(tl.int32), -1)
        tl.store(req_ptr + r_offs, out_req, mask=r_mask)
        tl.store(pos_ptr + r_offs, out_pos, mask=r_mask)

    @triton.jit(
        do_not_specialize=[
            "batch_size",
            "noise_token_id",
            "window",
            "stride_kv",
            "indices_stride_t",
            "k_pad64",
        ]
    )
    def _dspark_propose_prepare_kernel(
        raw_ids_ptr,
        prefix_ptr,
        query_ids_ptr,
        query_pos_ptr,
        prefix_out_ptr,
        indices_ptr,
        topk_len_ptr,
        noise_token_id,
        batch_size,
        window,
        stride_kv,
        indices_stride_t,
        k_pad64,
        WIDTH: tl.constexpr,
        WRITE_PREFIX: tl.constexpr,
        BUILD_INDICES: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        if b >= batch_size or c >= WIDTH:
            return
        pref = tl.load(prefix_ptr + b).to(tl.int32)
        if WRITE_PREFIX and c == 0:
            tl.store(prefix_out_ptr + b, pref)
        anchor = tl.load(raw_ids_ptr + b * WIDTH).to(tl.int32)
        qid = tl.where(c == 0, anchor, tl.cast(noise_token_id, tl.int32))
        idx = b * WIDTH + c
        tl.store(query_ids_ptr + idx, qid)
        tl.store(query_pos_ptr + idx, pref + c.to(tl.int32))
        if BUILD_INDICES:
            row_ptr = indices_ptr + idx * indices_stride_t
            k_offs = tl.arange(0, BLOCK_K)
            if pref <= 0:
                tl.store(topk_len_ptr + idx, 0)
                for k_base in range(0, k_pad64, BLOCK_K):
                    k_i = k_base + k_offs
                    tl.store(row_ptr + k_i, -1, mask=k_i < k_pad64)
                return
            n_ctx = tl.minimum(pref, window)
            total_valid = n_ctx + WIDTH
            tl.store(topk_len_ptr + idx, total_valid.to(tl.int32))
            req_base = (b * stride_kv).to(tl.int32)
            for k_base in range(0, k_pad64, BLOCK_K):
                k_i = k_base + k_offs
                val = tl.where(k_i < total_valid, req_base + k_i, -1)
                tl.store(row_ptr + k_i, val.to(tl.int32), mask=k_i < k_pad64)

    @triton.jit(
        do_not_specialize=[
            "rows",
            "cols",
            "buf_rows",
            "buf_cols",
            "src_stride0",
            "dst_stride0",
        ]
    )
    def _dspark_padded_copy_2d_kernel(
        src_ptr,
        dst_ptr,
        rows,
        cols,
        buf_rows,
        buf_cols,
        src_stride0,
        dst_stride0,
        HAS_SRC: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        dst_mask = (r < tl.cast(buf_rows, tl.int64)) & (c < tl.cast(buf_cols, tl.int64))
        if HAS_SRC:
            src_mask = (r < tl.cast(rows, tl.int64)) & (c < tl.cast(cols, tl.int64))
            val = tl.load(
                src_ptr + r * tl.cast(src_stride0, tl.int64) + c,
                mask=src_mask,
                other=0,
            ).to(dst_ptr.dtype.element_ty)
        else:
            val = tl.zeros((BLOCK_C,), dtype=dst_ptr.dtype.element_ty)
        tl.store(dst_ptr + r * tl.cast(dst_stride0, tl.int64) + c, val, mask=dst_mask)


def _triton_dspark_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    dim = int(x.shape[-1])
    x_2d = x if x.ndim == 2 else x.reshape(-1, dim)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    rows = int(x_2d.shape[0])
    out_2d = torch.empty((rows, dim), dtype=weight.dtype, device=x_2d.device)
    if rows == 0:
        return out_2d if x.ndim == 2 else out_2d.view(*x.shape)
    block_d = max(16, triton.next_power_of_2(dim))
    num_warps = 8 if block_d >= 2048 else (4 if block_d >= 512 else 2)
    _dspark_rmsnorm_kernel[(rows,)](
        x_2d,
        weight,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        dim,
        float(eps),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out_2d if x.ndim == 2 else out_2d.view(*x.shape)


def _triton_dspark_commit_meta(
    prefix_i32: torch.Tensor,
    lengths_i32: torch.Tensor,
    row_count: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = int(lengths_i32.numel())
    device = lengths_i32.device
    pref_c = prefix_i32 if prefix_i32.is_contiguous() else prefix_i32.contiguous()
    len_c = lengths_i32 if lengths_i32.is_contiguous() else lengths_i32.contiguous()
    req_out = torch.empty((row_count,), dtype=torch.int32, device=device)
    pos_out = torch.empty((row_count,), dtype=torch.int32, device=device)
    ends_out = torch.empty((batch_size,), dtype=torch.int32, device=device)
    if row_count == 0 or batch_size == 0:
        return req_out, pos_out, ends_out
    block_b = max(16, triton.next_power_of_2(batch_size))
    block_r = 128 if block_b <= 16 else 64
    grid = (triton.cdiv(row_count, block_r),)
    _dspark_commit_meta_kernel[grid](
        pref_c,
        len_c,
        req_out,
        pos_out,
        ends_out,
        batch_size,
        row_count,
        BLOCK_B=block_b,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return req_out, pos_out, ends_out


def _run_dspark_propose_prepare_kernel(
    raw_ids: torch.Tensor,
    prefix_src: torch.Tensor,
    noise_token_id: int,
    batch_size: int,
    width: int,
    *,
    window: Optional[int] = None,
    indices_out: Optional[torch.Tensor] = None,
    topk_len_out: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    device = raw_ids.device
    total = batch_size * width
    ids_c = raw_ids.reshape(-1)
    if not ids_c.is_contiguous():
        ids_c = ids_c.contiguous()
    pref_c = prefix_src if prefix_src.is_contiguous() else prefix_src.contiguous()
    query_ids_out = torch.empty((total,), dtype=torch.int32, device=device)
    query_pos_out = torch.empty((total,), dtype=torch.int32, device=device)
    write_prefix = pref_c.dtype != torch.int32
    prefix_i32 = (
        torch.empty((batch_size,), dtype=torch.int32, device=device)
        if write_prefix
        else pref_c
    )
    build_indices = window is not None
    dspark_indices: Optional[torch.Tensor] = None
    dspark_topk_len: Optional[torch.Tensor] = None
    stride_kv = 0
    k_pad64 = 0
    if build_indices:
        assert window is not None
        stride_kv = int(window) + int(width)
        k_pad64 = _align_sparse_k(stride_kv, device)
        dspark_indices = (
            indices_out
            if indices_out is not None
            else torch.empty((total, 1, k_pad64), dtype=torch.int32, device=device)
        )
        dspark_topk_len = (
            topk_len_out
            if topk_len_out is not None
            else torch.empty((total,), dtype=torch.int32, device=device)
        )
    if batch_size == 0 or width == 0:
        return query_ids_out, query_pos_out, prefix_i32, dspark_indices, dspark_topk_len
    block_k = 128 if (build_indices and k_pad64 >= 128) else 64
    _dspark_propose_prepare_kernel[(int(batch_size), int(width))](
        ids_c,
        pref_c,
        query_ids_out,
        query_pos_out,
        prefix_i32,
        dspark_indices if dspark_indices is not None else query_ids_out,
        dspark_topk_len if dspark_topk_len is not None else query_ids_out,
        int(noise_token_id),
        int(batch_size),
        int(window) if window is not None else 0,
        stride_kv,
        int(dspark_indices.stride(0)) if dspark_indices is not None else 0,
        k_pad64,
        WIDTH=int(width),
        WRITE_PREFIX=write_prefix,
        BUILD_INDICES=build_indices,
        BLOCK_K=block_k,
        num_warps=4 if build_indices else 1,
    )
    return query_ids_out, query_pos_out, prefix_i32, dspark_indices, dspark_topk_len


def _triton_dspark_propose_prepare(
    raw_ids: torch.Tensor,
    prefix_src: torch.Tensor,
    noise_token_id: int,
    batch_size: int,
    width: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_ids_out, query_pos_out, prefix_i32, _, _ = _run_dspark_propose_prepare_kernel(
        raw_ids, prefix_src, noise_token_id, batch_size, width
    )
    return query_ids_out, query_pos_out, prefix_i32


def _triton_padded_copy_2d(
    dst: torch.Tensor,
    src: Optional[torch.Tensor] = None,
    rows: int = 0,
    cols: int = 0,
) -> None:
    buf_rows, buf_cols = int(dst.shape[0]), int(dst.shape[1])
    if buf_rows == 0 or buf_cols == 0:
        return
    has_src = src is not None and rows > 0 and cols > 0
    if _CPP_PADDED_COPY_2D is not None and dst.is_cuda:
        if _CPP_PADDED_COPY_2D(dst, src if has_src else None, int(rows), int(cols)):
            return
    if triton is None or not dst.is_cuda:
        dst.zero_()
        if has_src:
            assert src is not None
            dst[:rows, :cols].copy_(src[:rows, :cols])
        return
    src_arg = src if has_src else dst
    src_stride0 = int(src_arg.stride(0)) if has_src else 0
    block_c = 256
    grid = (buf_rows, triton.cdiv(buf_cols, block_c))
    _dspark_padded_copy_2d_kernel[grid](
        src_arg,
        dst,
        int(rows),
        int(cols),
        buf_rows,
        buf_cols,
        src_stride0,
        int(dst.stride(0)),
        HAS_SRC=has_src,
        BLOCK_C=block_c,
        num_warps=4,
    )


def _ensure_i32_contig(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if t.device == device and t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(device=device, dtype=torch.int32).contiguous()


class Ernie55DSparkModel(DSparkProposerMixin, Ernie55Model):
    """ERNIE-5.5-Flash-Preview bundled DSpARK block-diffusion draft model."""

    _captures_aux_hidden: bool = False

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: Any,
        weights: ModelWeights,
        moe_config: Any,
        max_generate_batch_size: int,
        fmha_config: Any = None,
        py_hw_kernel_config: Any = None,
    ) -> None:
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self._capture_mtp_target_hidden = False
        self._capture_aux_hidden_layer_ids = ()

        role_type = (
            parallelism_config.role_type if parallelism_config is not None else None
        )
        self._commit_only_prefill: bool = (
            role_type == RoleType.PREFILL
            or str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"
        )
        self._dspark_cp_enabled: bool = bool(self._cp_enabled)

        gamma = int(model_config.gen_num_per_cycle or 0)
        if gamma <= 0:
            raise ValueError(
                f"Ernie55DSparkModel requires positive gen_num_per_cycle, got {gamma}"
            )

        noise_token_id = model_config.dspark_noise_token_id
        target_layer_ids = model_config.dspark_target_layer_ids
        markov_rank = model_config.dspark_markov_rank
        if noise_token_id is None or int(noise_token_id) < 0:
            raise ValueError(
                "Ernie55DSparkModel requires non-negative dspark_noise_token_id"
            )
        if not target_layer_ids:
            raise ValueError("Ernie55DSparkModel requires dspark_target_layer_ids")
        if markov_rank is None or int(markov_rank) <= 0:
            raise ValueError("Ernie55DSparkModel requires positive dspark_markov_rank")

        if self.args.n_layers <= 0:
            raise ValueError(
                f"Ernie55DSparkModel requires n_layers > 0, got {self.args.n_layers}"
            )
        if any(not self.args.is_h_layer(i) for i in range(int(self.args.n_layers))):
            raise ValueError(
                "Ernie55DSparkModel requires all draft layers to be H layers"
            )
        if self.args.has_compressor:
            raise ValueError(
                "Ernie55DSparkModel draft layers must have has_compressor=False"
            )
        if int(self.args.window_size) <= 0:
            raise ValueError("Ernie55DSparkModel requires positive window_size")
        if not bool(model_config.dspark_sample_from_anchor):
            raise ValueError(
                "Ernie55DSparkModel requires dspark_sample_from_anchor=True"
            )

        self._dspark_target_layer_ids: Tuple[int, ...] = tuple(
            int(v) for v in target_layer_ids
        )
        self._dspark_markov_rank: int = int(markov_rank)
        self.init_dspark_proposer(
            width=gamma,
            noise_token_id=int(noise_token_id),
            aux_feature_dim=len(self._dspark_target_layer_ids) * int(self.args.dim),
            hidden_dim=int(self.args.dim),
        )
        self._dspark_feature_norm: Optional[ErnieRMSNorm] = None
        self._dspark_feature_proj: Any = None
        self._commit_fmha_impl: Any = None
        logging.info(
            "Ernie55DSparkModel configured: gamma=%d layers=%d noise=%d "
            "target_layers=%s markov_rank=%d window=%d",
            gamma,
            self.args.n_layers,
            self._dspark_noise_token_id,
            self._dspark_target_layer_ids,
            self._dspark_markov_rank,
            int(self.args.window_size),
        )

    def _resolve_max_q_len(self) -> int:
        return max(int(self._dspark_width) + 1, 8)

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        ok = super().initialize(init_resource)
        self._capture_mtp_target_hidden = False
        self._capture_aux_hidden_layer_ids = ()
        if self.transformer is not None:
            self.transformer.set_aux_hidden_capture_layer_ids(())
        gw = self.weight.global_weights
        self._dspark_feature_norm = ErnieRMSNorm(
            gw[W.dspark_hidden_norm_gamma], float(self.args.norm_eps)
        )
        if self.transformer is not None and self.transformer.use_fused:
            if self.transformer.embed.is_cuda:
                init_rope_len = int(self.args.max_seq_len) + 256
                for layer in self.transformer.layers:
                    layer.attn._maybe_grow_rope(init_rope_len)
            fc_scale = gw[W.ernie_dspark_fc_s] if W.ernie_dspark_fc_s in gw else None
            self._dspark_feature_proj = ErnieFp8Linear(
                gw[W.ernie_dspark_fc_w], fc_scale
            )
        else:
            fc_scale = gw[W.ernie_dspark_fc_s] if W.ernie_dspark_fc_s in gw else None
            self._dspark_feature_proj = Fp8BlockLinear(
                gw[W.ernie_dspark_fc_w], fc_scale
            )
        return ok

    def has_mtp_hidden_buffer(self) -> bool:
        return False

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        return None

    def cuda_graph_input_hidden_size(self) -> int:
        return int(self._dspark_aux_feature_dim)

    def needs_prepare_cuda_graph_callback(self) -> bool:
        return True

    def forward_post_layers(
        self, last_hidden: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # MultiMax is applied after Markov correction inside C++ SpeculativeSampler.
        logits = self._project_lm_head(last_hidden, output=output)
        return self._finalize_logits(logits)

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        assert self._dspark_feature_proj is not None
        assert self._dspark_feature_norm is not None
        weight = self._dspark_feature_norm.weight
        x = features if features.dtype == weight.dtype else features.to(weight.dtype)
        proj = self._dspark_feature_proj(x)
        if (
            triton is not None
            and proj.is_cuda
            and weight.is_cuda
            and proj.stride(-1) == 1
            and weight.stride(0) == 1
            and int(proj.shape[-1]) <= 8192
        ):
            return _triton_dspark_rmsnorm(
                proj, weight, float(self._dspark_feature_norm.eps)
            )
        return self._dspark_feature_norm(proj)

    def run_commit_step(
        self,
        inputs: PyModelInputs,
        device: torch.device,
    ) -> PyModelOutputs:
        if (
            triton is None
            or self.transformer is None
            or not self.transformer.use_fused
            or device.type != "cuda"
        ):
            return super().run_commit_step(inputs, device)

        attention_inputs = primary_attention_inputs(
            inputs.attention_inputs, self.kv_cache
        )
        if attention_inputs is None:
            return PyModelOutputs(
                torch.empty(
                    (0, self._dspark_hidden_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
        try:
            input_lengths = optional_tensor(attention_inputs.input_lengths)
        except AttributeError:
            input_lengths = None
        try:
            lengths_source = optional_tensor(attention_inputs.input_lengths_device)
        except AttributeError:
            lengths_source = None
        if lengths_source is None:
            lengths_source = input_lengths
        batch_size = int(input_lengths.numel()) if input_lengths is not None else 0
        hidden = optional_tensor(inputs.input_hiddens)
        if batch_size == 0 or hidden is None or hidden.numel() == 0:
            return PyModelOutputs(
                torch.empty(
                    (0, self._dspark_hidden_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )

        aux_dim = self._dspark_aux_feature_dim
        if hidden.numel() % aux_dim != 0:
            raise RuntimeError(
                "DSpark target feature tensor cannot be reshaped to the "
                f"configured width {aux_dim}: shape={tuple(hidden.shape)}"
            )
        features = hidden.reshape(-1, aux_dim)
        if features.device != device:
            features = features.to(device=device)
        row_count = int(features.shape[0])

        try:
            prefix_lengths_source = optional_tensor(
                attention_inputs.prefix_lengths_device
            )
        except AttributeError:
            prefix_lengths_source = None
        if prefix_lengths_source is None:
            try:
                prefix_lengths_source = optional_tensor(attention_inputs.prefix_lengths)
            except AttributeError:
                prefix_lengths_source = None
        if (
            prefix_lengths_source is None
            or int(prefix_lengths_source.numel()) < batch_size
        ):
            raise RuntimeError(
                "DSpark commit requires prefix_lengths with one value per request"
            )

        try:
            cp_info = attention_inputs.context_parallel_info
        except AttributeError:
            cp_info = None
        try:
            cp_mask = (
                optional_tensor(cp_info.prefill_qkv_padding_mask)
                if cp_info is not None
                else None
            )
        except AttributeError:
            cp_mask = None
        try:
            global_lengths = (
                optional_tensor(cp_info.prefill_actual_input_lengths_cpu)
                if cp_info is not None
                else None
            )
        except AttributeError:
            global_lengths = None
        has_cp_mask = bool(self._dspark_cp_enabled and cp_mask is not None)

        if (
            batch_size <= 64
            and not has_cp_mask
            and global_lengths is None
            and lengths_source is not None
            and lengths_source.is_cuda
            and prefix_lengths_source.is_cuda
            and lengths_source.dtype == torch.int32
            and prefix_lengths_source.dtype == torch.int32
        ):
            req, positions, ends_i32 = _triton_dspark_commit_meta(
                prefix_lengths_source[:batch_size],
                lengths_source[:batch_size],
                row_count,
            )
            main_x = self.combine_hidden_states(features)
            self.commit_feature_rows(
                main_x,
                req,
                positions,
                ends_i32,
                inputs,
                commit_ctx=None,
            )
            return PyModelOutputs(main_x)

        return super().run_commit_step(inputs, device)

    def run_propose_step(
        self,
        inputs: PyModelInputs,
        fmha_impl: Any,
        device: torch.device,
    ) -> PyModelOutputs:
        if (
            triton is None
            or self.transformer is None
            or not self.transformer.use_fused
            or device.type != "cuda"
        ):
            return super().run_propose_step(inputs, fmha_impl, device)

        width = self._dspark_query_width
        token_count = int(inputs.input_ids.numel())
        if token_count % width != 0:
            raise RuntimeError(
                "DSpark input_ids must contain exactly B*gamma tokens: "
                f"numel={token_count}, gamma={width}"
            )
        batch_size = token_count // width

        attention_inputs = primary_attention_inputs(
            inputs.attention_inputs, self.kv_cache
        )
        prefix_lengths_source = None
        if attention_inputs is not None:
            try:
                prefix_lengths_source = optional_tensor(
                    attention_inputs.prefix_lengths_device
                )
            except AttributeError:
                prefix_lengths_source = None
            if prefix_lengths_source is None:
                try:
                    prefix_lengths_source = optional_tensor(
                        attention_inputs.prefix_lengths
                    )
                except AttributeError:
                    prefix_lengths_source = None

        if batch_size > 0 and (
            prefix_lengths_source is None
            or int(prefix_lengths_source.numel()) < batch_size
        ):
            raise RuntimeError(
                "DSpark requires prefix_lengths with one value per request"
            )

        if not inputs.input_ids.is_cuda or (
            batch_size > 0
            and (
                prefix_lengths_source is None
                or not prefix_lengths_source.is_cuda
                or prefix_lengths_source.dtype not in (torch.int32, torch.int64)
            )
        ):
            return super().run_propose_step(inputs, fmha_impl, device)

        dspark_indices: Optional[torch.Tensor] = None
        dspark_topk_len: Optional[torch.Tensor] = None
        if batch_size == 0:
            query_ids_flat = torch.empty((0,), dtype=torch.int32, device=device)
            query_pos_i32 = torch.empty((0,), dtype=torch.int32, device=device)
            prefix_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        else:
            assert prefix_lengths_source is not None
            (
                query_ids_flat,
                query_pos_i32,
                prefix_i32,
                dspark_indices,
                dspark_topk_len,
            ) = _run_dspark_propose_prepare_kernel(
                inputs.input_ids,
                prefix_lengths_source[:batch_size],
                self._dspark_noise_token_id,
                batch_size,
                width,
                window=int(self.args.window_size),
                indices_out=(
                    fmha_impl.dspark_indices_buf if fmha_impl is not None else None
                ),
                topk_len_out=(
                    fmha_impl.dspark_topk_len_buf if fmha_impl is not None else None
                ),
            )

        hidden = self._forward_query_block_fused(
            query_ids_flat,
            query_pos_i32,
            prefix_i32,
            inputs,
            fmha_impl,
            batch_size,
            width,
            dspark_indices=dspark_indices,
            dspark_topk_len=dspark_topk_len,
        )
        if batch_size == 0:
            return self.dspark_empty_outputs(0, device)
        return PyModelOutputs(self.compute_draft_hidden_states(hidden))

    def _extract_swa_block_table(self, attention_inputs: Any) -> torch.Tensor:
        by_tag = as_attention_inputs_by_tag(attention_inputs, self.kv_cache)
        tagged = by_tag[SWA_KV_TAG] if SWA_KV_TAG in by_tag else None
        bt = tagged.kv_cache_kernel_block_id_device if tagged is not None else None
        if bt is None or bt.numel() == 0:
            raise RuntimeError(
                f"Ernie55DSparkModel missing {SWA_KV_TAG} device block table"
            )
        return bt

    def map_commit_rows(
        self,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        committed_ends: torch.Tensor,
        row_count: int,
        inputs: PyModelInputs,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        cp_info = attn.context_parallel_info if attn is not None else None
        if not self._dspark_cp_enabled or cp_info is None:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        padding_mask = optional_tensor(cp_info.prefill_qkv_padding_mask)
        if padding_mask is None:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        device = committed_ends.device
        cp_ctx = build_ernie55_prefill_cp_ctx(
            self.args, inputs.attention_inputs, self.kv_cache, row_count, device
        )
        if cp_ctx is None:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        positions = cp_ctx.global_positions
        if int(positions.numel()) != int(row_count):
            raise RuntimeError(
                f"DSpARK CP commit row mismatch: rows={row_count}, "
                f"mapped={int(positions.numel())}"
            )
        valid = cp_ctx.local_is_real.to(device=device)
        req = (
            cp_ctx.req_id_per_token.to(device=device, dtype=torch.int32)
            if cp_ctx.req_id_per_token is not None
            else torch.zeros(row_count, dtype=torch.int32, device=device)
        )
        pos32 = positions.to(device=device, dtype=torch.int32)
        neg_one_req = torch.full_like(req, -1)
        neg_one_pos = torch.full_like(pos32, -1)
        return (
            torch.where(valid, req, neg_one_req).contiguous(),
            torch.where(valid, pos32, neg_one_pos).contiguous(),
            cp_ctx,
        )

    def commit_feature_rows(
        self,
        main_x: torch.Tensor,
        context_req_ids: torch.Tensor,
        context_positions: torch.Tensor,
        committed_ends: torch.Tensor,
        inputs: PyModelInputs,
        commit_ctx: Any = None,
    ) -> None:
        batch_size = int(committed_ends.numel())
        if batch_size == 0 or int(main_x.shape[0]) == 0:
            return
        assert self.transformer is not None
        assert self.kv_cache is not None

        write_cache_store_impl = create_tagged_cache_store_writer(
            self.kv_cache, inputs.attention_inputs
        )
        gathered_req: Optional[torch.Tensor] = None
        gathered_pos: Optional[torch.Tensor] = None
        if commit_ctx is not None:
            from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

            gathered_req = all_gather(context_req_ids.contiguous(), group=Group.TP)
            gathered_pos = all_gather(context_positions.contiguous(), group=Group.TP)

        swa_window = int(self.args.window_size)
        if self.transformer.use_fused and main_x.is_cuda:
            commit_fmha = self._commit_fmha_impl
            if (
                commit_fmha is not None
                and commit_fmha.swa_bt_buf is not None
                and batch_size <= int(commit_fmha.swa_bt_buf.shape[0])
            ):
                swa_bt = commit_fmha.swa_bt_buf[:batch_size]
            else:
                swa_bt = self._extract_swa_block_table(inputs.attention_inputs)[
                    :batch_size
                ]
            pos_i32 = _ensure_i32_contig(context_positions, main_x.device)
            req_i32 = _ensure_i32_contig(context_req_ids, main_x.device)
            ends_i32 = _ensure_i32_contig(committed_ends, main_x.device)
            max_pos_hint = int(self.args.max_seq_len) + 256

            # Share a single FP8 quantization of main_x across all draft layers when compatible.
            layers = self.transformer.layers
            first_kv = layers[0].attn.kv_proj_only
            shared_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            shared_scale_dtype: Optional[torch.dtype] = None
            if first_kv is not None and first_kv.is_deepgemm:
                shared_quant = first_kv.quantize_input(main_x)
                shared_scale_dtype = layers[0].attn._kv_proj_only_scale_dtype

            for layer_id, layer in enumerate(layers):
                attn = layer.attn
                attn._maybe_grow_rope(max_pos_hint)
                kv_proj = attn.kv_proj_only
                assert kv_proj is not None
                if (
                    shared_quant is not None
                    and attn._kv_proj_only_scale_dtype == shared_scale_dtype
                ):
                    kv_raw = kv_proj.forward_quantized(shared_quant[0], shared_quant[1])
                else:
                    kv_raw = kv_proj(main_x)
                swa_2d, swa_stride_bf16, _, swa_tpb, swa_eb = attn._get_paged_pools(
                    self.kv_cache, layer_id
                )[0]
                if commit_ctx is not None:
                    assert gathered_req is not None and gathered_pos is not None
                    kv_rot_local = ernie_h_dspark_commit_kv(
                        kv_raw,
                        attn.kv_norm_w,
                        attn.freqs_ri,
                        pos_i32,
                        req_i32,
                        attn.norm_eps,
                        emit_kv_rot=True,
                    )
                    assert kv_rot_local is not None
                    from rtp_llm.models_py.distributed.collective_torch import (
                        Group,
                        all_gather,
                    )

                    kv_rot_full = all_gather(kv_rot_local.contiguous(), group=Group.TP)
                    ernie_h_dspark_scatter_kv(
                        kv_rot_full,
                        gathered_pos.to(torch.int32).contiguous(),
                        gathered_req.to(torch.int32).contiguous(),
                        swa_2d,
                        swa_bt,
                        swa_stride_bf16,
                        swa_tpb,
                        swa_eb,
                        committed_ends=ends_i32,
                        swa_window=swa_window,
                    )
                else:
                    ernie_h_dspark_commit_kv(
                        kv_raw,
                        attn.kv_norm_w,
                        attn.freqs_ri,
                        pos_i32,
                        req_i32,
                        attn.norm_eps,
                        swa_2d=swa_2d,
                        swa_bt=swa_bt,
                        swa_stride_bf16=swa_stride_bf16,
                        swa_tpb=swa_tpb,
                        swa_eb=swa_eb,
                        committed_ends=ends_i32,
                        swa_window=swa_window,
                        emit_kv_rot=False,
                    )
                if write_cache_store_impl is not None:
                    write_cache_store_impl(layer_id)
            return

        # Eager fallback for standalone CPU / mini-geometry unit tests.
        bts = block_tables_for(self.kv_cache, inputs.attention_inputs)
        pools = ErniePagedPools(
            self.kv_cache,
            bts,
            self.args,
            kv_dtype=main_x.dtype,
            is_s_padded=True,
        )
        max_pos = (
            max(int(context_positions.max().item()) + 1, 1)
            if context_positions.numel() > 0
            else 1
        )
        safe_pos = context_positions.clamp(min=0).to(torch.long)
        ends_long = committed_ends.to(device=main_x.device, dtype=torch.long)
        for layer_id, layer in enumerate(self.transformer.layers):
            attn = layer.attn
            freqs_table = _h_rope_table(attn, max_pos, main_x.device)
            kv_normed = attn.kv_norm(attn.kv_proj(main_x))
            kv_rot = _rope_tail(kv_normed, attn.nope_dim, freqs_table[safe_pos])
            if commit_ctx is not None:
                from rtp_llm.models_py.distributed.collective_torch import (
                    Group,
                    all_gather,
                )

                assert gathered_req is not None and gathered_pos is not None
                kv_write = all_gather(kv_rot.contiguous(), group=Group.TP)
                req_write = gathered_req.to(torch.long)
                pos_write = gathered_pos.to(torch.long)
            else:
                kv_write = kv_rot
                req_write = context_req_ids.to(torch.long)
                pos_write = context_positions.to(torch.long)
            valid = (
                (req_write >= 0)
                & (pos_write >= 0)
                & (req_write < int(ends_long.numel()))
            )
            if bool(valid.any()):
                v_req = req_write[valid]
                v_pos = pos_write[valid]
                v_kv = kv_write[valid]
                for b_val in v_req.unique(sorted=True).tolist():
                    mask = v_req == int(b_val)
                    pos_b = v_pos[mask]
                    keep = pos_b >= (ends_long[int(b_val)] - swa_window)
                    if not bool(keep.any()):
                        continue
                    pos_keep = pos_b[keep]
                    kv_keep = v_kv[mask][keep]
                    alloc = pools.allocated(SWA_KV_TAG, int(b_val), pos_keep)
                    if bool(alloc.any()):
                        pools.write(
                            layer_id,
                            SWA_KV_TAG,
                            int(b_val),
                            pos_keep[alloc],
                            kv_keep[alloc],
                        )
            if write_cache_store_impl is not None:
                write_cache_store_impl(layer_id)

    def _run_fused_layers(
        self,
        h: torch.Tensor,
        query_pos_i32: torch.Tensor,
        prefix_i32: torch.Tensor,
        swa_bt: Optional[torch.Tensor],
        batch_size: int,
        gamma: int,
        fmha_impl: Any,
        *,
        dspark_indices: Optional[torch.Tensor] = None,
        dspark_topk_len: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.transformer is not None
        layers = self.transformer.layers
        num_layers = len(layers)
        window = int(self.args.window_size)
        if batch_size > 0:
            if dspark_indices is None or dspark_topk_len is None:
                dspark_indices, dspark_topk_len = ernie_h_dspark_build_propose_indices(
                    prefix_i32,
                    batch_size,
                    gamma,
                    window,
                    indices_out=(
                        fmha_impl.dspark_indices_buf if fmha_impl is not None else None
                    ),
                    topk_len_out=(
                        fmha_impl.dspark_topk_len_buf if fmha_impl is not None else None
                    ),
                )
            if not torch.cuda.is_current_stream_capturing():
                max_pos_hint = int(self.args.max_seq_len) + 256
                for layer in layers:
                    layer.attn._maybe_grow_rope(max_pos_hint)

        kv_table_out = fmha_impl.dspark_kv_table_buf if fmha_impl is not None else None

        def _layer_attn(
            lid: int,
            attn: Any,
            normed: torch.Tensor,
            x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]],
        ) -> torch.Tensor:
            if int(normed.shape[0]) == 0 or batch_size == 0:
                return torch.empty_like(normed)
            assert swa_bt is not None
            assert dspark_indices is not None and dspark_topk_len is not None
            q_rot, gate_raw, kv_raw, _ = attn._project_q_and_gate(
                normed.reshape(int(normed.shape[0]), -1),
                query_pos_i32,
                x_prequant=x_prequant,
            )
            swa_2d, swa_stride_bf16, _, swa_tpb, swa_eb = attn._get_paged_pools(
                self.kv_cache, lid
            )[0]
            kv_table = ernie_h_dspark_propose_kv_gather(
                kv_raw,
                attn.kv_norm_w,
                attn.freqs_ri,
                prefix_i32,
                query_pos_i32,
                swa_2d,
                swa_bt,
                swa_stride_bf16,
                swa_tpb,
                swa_eb,
                batch_size,
                gamma,
                window,
                attn.norm_eps,
                kv_table_out=kv_table_out,
            )
            attn_out = ernie_h_sparse_attn(
                q_rot,
                kv_table,
                dspark_indices,
                attn.attn_sink_f32,
                topk_length=dspark_topk_len,
            )
            return attn._finish_output(
                attn_out,
                query_pos_i32,
                gate_raw,
            )

        prefetched_attn_pre = None
        for layer_id, layer in enumerate(layers):
            fn = lambda normed, x_prequant=None, _lid=layer_id, _attn=layer.attn: _layer_attn(
                _lid, _attn, normed, x_prequant
            )
            next_layer = layers[layer_id + 1] if (layer_id + 1) < num_layers else None
            can_fuse_cross_layer = (
                layer.use_fused
                and next_layer is not None
                and next_layer.use_fused
                and layer.stream_dtype == next_layer.stream_dtype
            )
            if can_fuse_cross_layer:
                assert next_layer is not None
                next_params = (
                    next_layer._attn_map_f32,
                    next_layer._attn_alpha_f32,
                    next_layer._attn_bias_f32,
                    next_layer._pre_ln_gamma,
                    next_layer._attn_map_ozaki,
                    next_layer._attn_map_bmm,
                )
                h, prefetched_attn_pre = layer.forward_with_attn(
                    h,
                    fn,
                    is_decode=True,
                    attn_accepts_prequant=True,
                    prefetched_attn_pre=prefetched_attn_pre,
                    next_attn_pre_params=next_params,
                )
            elif prefetched_attn_pre is not None:
                h = layer.forward_with_attn(
                    h,
                    fn,
                    is_decode=True,
                    attn_accepts_prequant=True,
                    prefetched_attn_pre=prefetched_attn_pre,
                )
                prefetched_attn_pre = None
            else:
                h = layer.forward_with_attn(
                    h,
                    fn,
                    is_decode=True,
                    attn_accepts_prequant=True,
                )
        return h

    def _run_eager_layers(
        self,
        h: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        inputs: PyModelInputs,
        batch_size: int,
        gamma: int,
    ) -> torch.Tensor:
        assert self.transformer is not None
        device = query_positions.device
        pos_flat = query_positions.reshape(-1).to(torch.long)
        pools = (
            ErniePagedPools(
                self.kv_cache,
                block_tables_for(self.kv_cache, inputs.attention_inputs),
                self.args,
                kv_dtype=self.transformer.embed.dtype,
                is_s_padded=True,
            )
            if batch_size > 0
            else None
        )
        max_pos = max(int(pos_flat.max().item()) + 1, 1) if batch_size > 0 else 1

        def _eager_attn(lid: int, attn: Any, normed: torch.Tensor) -> torch.Tensor:
            if int(normed.shape[0]) == 0 or batch_size == 0:
                return torch.empty_like(normed)
            assert pools is not None
            freqs_table = _h_rope_table(attn, max_pos, device)
            freqs_row = freqs_table[pos_flat]
            c_q, q_rot, kv_rot = _h_project(attn, normed, freqs_row)
            out = torch.zeros(
                batch_size * gamma,
                attn.heads,
                attn.head_dim,
                dtype=torch.float32,
                device=device,
            )
            for b in range(batch_size):
                if not bool(active_requests[b]):
                    continue
                p_b = int(prefix_lengths[b])
                n_ctx = min(p_b, attn.window)
                rows = slice(b * gamma, (b + 1) * gamma)
                if n_ctx > 0:
                    ctx_pos = torch.arange(
                        p_b - n_ctx, p_b, device=device, dtype=torch.long
                    )
                    ctx_kv = pools.read(lid, SWA_KV_TAG, b, ctx_pos).to(kv_rot.dtype)
                    keys = torch.cat([ctx_kv, kv_rot[rows]], dim=0)
                else:
                    keys = kv_rot[rows]
                out[rows] = _h_attend(attn, q_rot[rows], keys, None, freqs_row[rows])
            return _h_output(attn, out, c_q, normed.dtype)

        for layer_id, layer in enumerate(self.transformer.layers):
            fn = lambda normed, _lid=layer_id, _attn=layer.attn: _eager_attn(
                _lid, _attn, normed
            )
            h = layer.forward_with_attn(h, fn)
        return h

    def _forward_query_block_fused(
        self,
        query_ids_flat: torch.Tensor,
        query_pos_i32: torch.Tensor,
        prefix_i32: torch.Tensor,
        inputs: PyModelInputs,
        fmha_impl: Any,
        batch_size: int,
        gamma: int,
        *,
        dspark_indices: Optional[torch.Tensor] = None,
        dspark_topk_len: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.transformer is not None
        device = query_ids_flat.device
        T = batch_size * gamma
        if batch_size > 0:
            h = self.transformer.embed_streams_forward(query_ids_flat)
        else:
            h = torch.empty(
                (0, self.transformer.n * int(self.args.dim)),
                dtype=torch.float32,
                device=device,
            )

        is_cg = fmha_impl is not None
        if is_cg:
            max_gbs = max(
                batch_size,
                int(fmha_impl.max_batch_size),
                int(self.transformer.max_generate_batch_size),
            )
            fixed_pad = max_gbs * int(fmha_impl.max_q_len)
            self.transformer.record_cg_decode_fixed_pad(gamma, fixed_pad)
        else:
            fixed_pad = None

        self.transformer.begin_dp_ep_step(
            T, is_cuda_graph=is_cg, fixed_pad_tokens=fixed_pad
        )
        try:
            swa_bt: Optional[torch.Tensor] = None
            if batch_size > 0:
                if fmha_impl is not None and fmha_impl.swa_bt_buf is not None:
                    swa_bt = fmha_impl.swa_bt_buf[:batch_size]
                else:
                    swa_bt = self._extract_swa_block_table(inputs.attention_inputs)[
                        :batch_size
                    ]
            return self._run_fused_layers(
                h,
                query_pos_i32,
                prefix_i32,
                swa_bt,
                batch_size,
                gamma,
                fmha_impl,
                dspark_indices=dspark_indices,
                dspark_topk_len=dspark_topk_len,
            )
        finally:
            self.transformer.end_dp_ep_step()

    def forward_query_block(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        inputs: PyModelInputs,
        fmha_impl: Any,
    ) -> torch.Tensor:
        assert self.transformer is not None
        batch_size = int(query_ids.shape[0])
        gamma = int(self._dspark_width)
        T = batch_size * gamma
        device = query_ids.device

        if self.transformer.use_fused and query_ids.is_cuda:
            ids_flat = query_ids.reshape(-1)
            prefix_i32 = _ensure_i32_contig(prefix_lengths, device)
            query_pos_i32 = _ensure_i32_contig(query_positions.reshape(-1), device)
            return self._forward_query_block_fused(
                ids_flat,
                query_pos_i32,
                prefix_i32,
                inputs,
                fmha_impl,
                batch_size,
                gamma,
            )

        if batch_size > 0:
            h = self.transformer.embed_streams_forward(
                query_ids.reshape(-1).to(torch.long)
            )
        else:
            h = torch.empty(
                (0, self.transformer.n * int(self.args.dim)),
                dtype=torch.float32,
                device=device,
            )

        is_cg = fmha_impl is not None
        if is_cg:
            max_gbs = max(
                batch_size,
                int(fmha_impl.max_batch_size),
                int(self.transformer.max_generate_batch_size),
            )
            fixed_pad = max_gbs * int(fmha_impl.max_q_len)
            self.transformer.record_cg_decode_fixed_pad(gamma, fixed_pad)
        else:
            fixed_pad = None

        self.transformer.begin_dp_ep_step(
            T, is_cuda_graph=is_cg, fixed_pad_tokens=fixed_pad
        )
        try:
            return self._run_eager_layers(
                h,
                query_positions,
                prefix_lengths,
                active_requests,
                inputs,
                batch_size,
                gamma,
            )
        finally:
            self.transformer.end_dp_ep_step()

    def compute_draft_hidden_states(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.transformer is not None
        return self.transformer.head_hidden_forward(hidden)

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        if cuda_graph_selection_mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH:
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "ERNIE-5.5 DSpARK does not support generation prefill CUDA graphs"
            )
        if not is_cuda_graph:
            return None
        assert self.transformer is not None
        device = self.transformer.embed.device
        gamma = int(self._dspark_width)
        window = int(self.args.window_size)
        T_tok = max(int(inputs.input_ids.numel()), gamma)
        propose_bs = max((T_tok + gamma - 1) // gamma, 1)
        max_gbs = max(
            propose_bs,
            int(self.transformer.max_generate_batch_size),
            int(self._max_generate_batch_size),
        )
        max_q_len = max(gamma + 1, self._resolve_max_q_len())
        ep_size = max(int(self.args.ep_size or 1), 1)
        fixed_pad = max_gbs * max_q_len
        if ep_size > 1 and self.transformer._uses_dp_ep_dispatcher:
            fixed_pad = max(((fixed_pad + 3) // 4) * 4, 4)
            disp = self.transformer.dp_ep_dispatcher
            if disp is not None:
                disp._get_fixed_workspace(device, fixed_pad)
        self.transformer.record_cg_decode_fixed_pad(gamma, fixed_pad)
        moe_max_m = fixed_pad * ep_size
        for layer in self.transformer.layers:
            if layer.moe is not None:
                layer.moe.ensure_decode_workspace(device, moe_max_m)
            layer.attn._maybe_grow_rope(int(self.args.max_seq_len) + 256)

        stride_kv = window + gamma
        k_pad64 = _align_sparse_k(stride_kv, device)
        indices_buf = torch.empty(
            (propose_bs * gamma, 1, k_pad64), dtype=torch.int32, device=device
        )
        topk_len_buf = torch.empty(
            (propose_bs * gamma,), dtype=torch.int32, device=device
        )
        kv_table_buf = torch.empty(
            (propose_bs * stride_kv, 1, int(self.args.h_head_dim)),
            dtype=torch.bfloat16,
            device=device,
        )

        swa_bt_buf: Optional[torch.Tensor] = None
        if self.kv_cache is not None:
            by_tag = as_attention_inputs_by_tag(inputs.attention_inputs, self.kv_cache)
            tagged = by_tag[SWA_KV_TAG] if SWA_KV_TAG in by_tag else None
            src_bt = (
                tagged.kv_cache_kernel_block_id_device if tagged is not None else None
            )
            src_cols = (
                int(src_bt.shape[1]) if src_bt is not None and src_bt.numel() > 0 else 0
            )
            tpb = int(self.kv_cache.get_seq_size_per_block(SWA_KV_TAG))
            default_cols = max(
                (int(self.args.max_seq_len) + 256 + tpb - 1) // tpb + 2, 8
            )
            mb_cap = max(default_cols, src_cols)
            swa_bt_buf = torch.empty(
                (max_gbs + 1, mb_cap), dtype=torch.int32, device=device
            )
            if (
                triton is not None
                and device.type == "cuda"
                and swa_bt_buf.stride(-1) == 1
                and (
                    src_bt is None
                    or src_bt.numel() == 0
                    or (src_bt.is_cuda and src_bt.stride(-1) == 1)
                )
            ):
                if src_bt is not None and src_bt.numel() > 0:
                    r_cpy = min(int(src_bt.shape[0]), int(swa_bt_buf.shape[0]))
                    _triton_padded_copy_2d(swa_bt_buf, src_bt, r_cpy, src_cols)
                else:
                    _triton_padded_copy_2d(swa_bt_buf)
            else:
                swa_bt_buf.zero_()
                if src_bt is not None and src_bt.numel() > 0:
                    r_cpy = min(int(src_bt.shape[0]), int(swa_bt_buf.shape[0]))
                    swa_bt_buf[:r_cpy, :src_cols].copy_(src_bt[:r_cpy, :src_cols])

        kv_cache = self.kv_cache

        def _prepare_cg(attn_inputs: Any) -> None:
            if swa_bt_buf is None or kv_cache is None:
                return
            tag_map = as_attention_inputs_by_tag(attn_inputs, kv_cache)
            swa_in = tag_map[SWA_KV_TAG] if SWA_KV_TAG in tag_map else None
            bt = swa_in.kv_cache_kernel_block_id_device if swa_in is not None else None
            use_triton_copy = (
                triton is not None
                and swa_bt_buf.is_cuda
                and swa_bt_buf.stride(-1) == 1
                and (
                    bt is None or bt.numel() == 0 or (bt.is_cuda and bt.stride(-1) == 1)
                )
            )
            if bt is None or bt.numel() == 0:
                if use_triton_copy:
                    _triton_padded_copy_2d(swa_bt_buf)
                else:
                    swa_bt_buf.zero_()
                return
            cols = int(bt.shape[1])
            if cols > int(swa_bt_buf.shape[1]):
                raise RuntimeError(
                    f"Ernie55DSparkModel swa_bt width {cols} exceeds capacity {swa_bt_buf.shape[1]}"
                )
            rows = min(int(bt.shape[0]), int(swa_bt_buf.shape[0]))
            if use_triton_copy:
                _triton_padded_copy_2d(swa_bt_buf, bt, rows, cols)
            else:
                swa_bt_buf.zero_()
                swa_bt_buf[:rows, :cols].copy_(bt[:rows, :cols])

        return SimpleNamespace(
            sched_meta_cache={},
            dspark_indices_buf=indices_buf,
            dspark_topk_len_buf=topk_len_buf,
            dspark_kv_table_buf=kv_table_buf,
            swa_bt_buf=swa_bt_buf,
            max_batch_size=max_gbs,
            max_q_len=max_q_len,
            prepare_cuda_graph=_prepare_cg,
            prepare=_prepare_cg,
            support_cuda_graph=lambda: True,
            cuda_graph_uses_device_metadata=True,
            skip_host_block_table_mirror_d2h=True,
        )

    def _forward_device(self) -> torch.device:
        if self.transformer is None:
            raise RuntimeError("Ernie55DSparkModel is not initialized")
        return self.transformer.embed.device

    @torch.inference_mode()
    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        device = self._forward_device()
        if self.kv_cache is None:
            gamma = int(self._dspark_width)
            batch_size = max((int(inputs.input_ids.numel()) + gamma - 1) // gamma, 1)
            return self.dspark_empty_outputs(batch_size, device)
        if self._commit_only_prefill:
            raise RuntimeError(
                "Ernie55DSparkModel PREFILL commit-only role cannot execute forward_propose"
            )
        return self.run_propose_step(inputs, fmha_impl, device)

    @torch.inference_mode()
    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        device = self._forward_device()
        if self.kv_cache is None:
            return PyModelOutputs(
                torch.zeros(
                    (0, int(self.args.dim)),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
        prev_fmha = self._commit_fmha_impl
        self._commit_fmha_impl = fmha_impl
        try:
            return self.run_commit_step(inputs, device)
        finally:
            self._commit_fmha_impl = prev_fmha

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        raise RuntimeError(
            "Ernie55DSparkModel requires forward_propose or forward_commit"
        )


__all__ = ["Ernie55DSparkModel"]
