"""Qwen4 GDN backend selection and paged cache adaptation."""

import os
from dataclasses import dataclass
from typing import Optional

import torch
import triton

from rtp_llm.models_py.kernels.cuda.gdn_sm120.prefill import (
    sm120_dsl_available,
    sm120_prefill_prepared,
)
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetDecode,
    Qwen3NextGatedDeltaNetPrefill,
)
from rtp_llm.models_py.triton_kernels.causal_conv1d import (
    CausalConv1dMetadata,
    causal_conv1d_fn,
    prepare_causal_conv1d_metadata,
)
from rtp_llm.models_py.triton_kernels.fla.block import (
    load_initial_state_from_block_map,
    store_page_checkpoints_kernel,
)

_GDN_PREFILL_CHUNK_TOKENS_ENV = "RTP_GDN_PREFILL_CHUNK_TOKENS"
_DEFAULT_GDN_PREFILL_CHUNK_TOKENS = 16384
_GDN_PAGE_SIZE = 128


def _gdn_prefill_chunk_tokens() -> int:
    raw = os.environ.get(_GDN_PREFILL_CHUNK_TOKENS_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_GDN_PREFILL_CHUNK_TOKENS
    chunk_tokens = int(raw)
    if chunk_tokens < 0 or (chunk_tokens > 0 and chunk_tokens % _GDN_PAGE_SIZE != 0):
        raise ValueError(
            f"{_GDN_PREFILL_CHUNK_TOKENS_ENV} must be 0 or a positive multiple of {_GDN_PAGE_SIZE}"
        )
    return chunk_tokens


@dataclass(frozen=True)
class _GdnPrefillChunkSpec:
    tok_start: int
    tok_end: int
    max_length: int
    num_checkpoints: int
    continues_from_prev: bool
    continues_to_next: bool
    cu_seqlens_device: torch.Tensor
    prefix_lengths_device: torch.Tensor
    block_map_device: torch.Tensor
    conv_metadata: CausalConv1dMetadata
    checkpoint_starts: Optional[torch.Tensor]


def _build_gdn_chunk_windows(
    lengths: list[int], prefixes: list[int], chunk_tokens: int
) -> list[tuple[int, int, int, int, list[int], list[int], bool, bool]]:
    """Split packed prefill requests into page-aligned windows of <= chunk_tokens.

    Each returned tuple is:
        (tok_start, tok_end, req_start, req_end_exclusive, win_lengths,
         win_prefixes, continues_from_prev, continues_to_next).
    Every mid-request split happens on a 128-token page boundary so paged cache
    checkpoints remain page-aligned while carry-over conv/SSM states bridge the
    split boundary even when intermediate pages are unallocated in block_map.
    """
    windows = []
    num_reqs = len(lengths)
    req_idx = 0
    req_off = 0
    tok_cursor = 0
    while req_idx < num_reqs:
        win_start = tok_cursor
        req_start = req_idx
        continues_from_prev = req_off > 0
        win_rem = chunk_tokens
        win_lengths: list[int] = []
        win_prefixes: list[int] = []
        while req_idx < num_reqs and win_rem > 0:
            rem_in_req = lengths[req_idx] - req_off
            if rem_in_req <= win_rem:
                take = rem_in_req
                win_lengths.append(take)
                win_prefixes.append(prefixes[req_idx] + req_off)
                tok_cursor += take
                win_rem -= take
                req_idx += 1
                req_off = 0
            else:
                take = (win_rem // _GDN_PAGE_SIZE) * _GDN_PAGE_SIZE
                if take == 0:
                    break
                win_lengths.append(take)
                win_prefixes.append(prefixes[req_idx] + req_off)
                tok_cursor += take
                req_off += take
                win_rem = 0
        req_end = req_start + len(win_lengths)
        continues_to_next = req_off > 0
        windows.append(
            (
                win_start,
                tok_cursor,
                req_start,
                req_end,
                win_lengths,
                win_prefixes,
                continues_from_prev,
                continues_to_next,
            )
        )
    return windows


class Qwen4Sm120GdnPrefill(Qwen3NextGatedDeltaNetPrefill):
    def _fla(
        self,
        mixed_qkv,
        b,
        a,
        kv_cache_tensor,
        seq_size_per_block,
        attn_inputs,
        attn_meta,
    ):
        host_lengths = attn_inputs.input_lengths
        host_prefixes = attn_inputs.prefix_lengths
        supported = (
            mixed_qkv.is_cuda
            and torch.version.hip is None
            and torch.cuda.get_device_capability(mixed_qkv.device) == (12, 0)
            and mixed_qkv.dtype == torch.bfloat16
            and 2048 <= mixed_qkv.shape[0] <= 32768
            and self.head_k_dim == self.head_v_dim == 128
            and seq_size_per_block == 128
            and not attn_inputs.is_cuda_graph
            and host_lengths.device.type == "cpu"
            and host_prefixes.device.type == "cpu"
            and sm120_dsl_available()
        )
        if not supported:
            return super()._fla(
                mixed_qkv,
                b,
                a,
                kv_cache_tensor,
                seq_size_per_block,
                attn_inputs,
                attn_meta,
            )
        lengths = tuple(int(n) for n in host_lengths.tolist())
        prefixes = tuple(int(n) for n in host_prefixes.tolist())
        if any(n < 0 or n % 128 for n in prefixes) or any(n <= 0 for n in lengths):
            return super()._fla(
                mixed_qkv,
                b,
                a,
                kv_cache_tensor,
                seq_size_per_block,
                attn_inputs,
                attn_meta,
            )
        from rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare import (
            is_supported as preparation_supported,
        )

        if not preparation_supported(
            mixed_qkv,
            a,
            b,
            self.alog,
            self.dt_bias,
            self.local_num_k_heads,
            self.local_num_v_heads,
        ):
            return super()._fla(
                mixed_qkv,
                b,
                a,
                kv_cache_tensor,
                seq_size_per_block,
                attn_inputs,
                attn_meta,
            )
        states = (
            self._get_ssm_states(kv_cache_tensor)
            if kv_cache_tensor is not None
            else None
        )
        initial = None
        if states is not None:
            initial = torch.empty(
                (len(lengths), self.local_num_v_heads, 128, 128),
                device=mixed_qkv.device,
                dtype=self.ssm_state_dtype,
            )
            load_initial_state_from_block_map(
                attn_inputs.prefix_lengths_device,
                attn_inputs.kv_cache_kernel_block_id_device,
                states,
                initial,
                128,
            )
        from rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare import (
            prepare_sm120_prefill,
        )

        q, k, v, alpha, beta = prepare_sm120_prefill(
            mixed_qkv,
            a,
            b,
            self.alog,
            self.dt_bias,
            self.local_num_k_heads,
            self.local_num_v_heads,
        )
        output, checkpoints, final, starts = sm120_prefill_prepared(
            q, k, v, alpha, beta, initial, attn_inputs.cu_seqlens_device, lengths
        )
        if states is not None:
            store_page_checkpoints_kernel[
                (
                    len(lengths),
                    triton.cdiv(max(lengths), 128),
                    triton.cdiv(self.local_num_v_heads * 128 * 128, 1024),
                )
            ](
                checkpoints,
                final,
                starts,
                attn_inputs.cu_seqlens_device,
                attn_inputs.prefix_lengths_device,
                attn_inputs.kv_cache_kernel_block_id_device,
                states,
                TABLE_STRIDE=attn_inputs.kv_cache_kernel_block_id_device.stride(0),
                CACHE_STRIDE=states.stride(0),
                HEADS=self.local_num_v_heads,
                PAGE=128,
                BLOCK=1024,
            )
        return output.squeeze(0)


class Qwen4FlashInferGdnPrefill(Qwen4Sm120GdnPrefill):
    def get_chunk_plan(self, hidden_states, inputs, kv_cache, meta):
        chunk_tokens = _gdn_prefill_chunk_tokens()
        total_tokens = int(hidden_states.shape[0])
        if chunk_tokens <= 0 or total_tokens <= chunk_tokens:
            return None
        if kv_cache is None or kv_cache.kv_cache_base is None:
            return None
        lengths = inputs.input_lengths
        prefixes = inputs.prefix_lengths
        cu = inputs.cu_seqlens_device
        table = inputs.kv_cache_kernel_block_id_device
        if not (
            hidden_states.is_cuda
            and torch.version.hip is None
            and torch.cuda.get_device_capability(hidden_states.device)[0] == 10
            and hidden_states.dtype == torch.bfloat16
            and self.head_k_dim == self.head_v_dim == 128
            and kv_cache.seq_size_per_block == _GDN_PAGE_SIZE
            and self.ssm_state_dtype == torch.float32
            and self.alog.device
            == self.dt_bias.device
            == self.conv_weights.device
            == hidden_states.device
            and self.alog.dtype in (torch.bfloat16, torch.float32)
            and self.dt_bias.dtype in (torch.bfloat16, torch.float32)
            and self.alog.shape == self.dt_bias.shape == (self.local_num_v_heads,)
            and self.alog.stride(0) == self.dt_bias.stride(0) == 1
            and not inputs.is_cuda_graph
            and not meta.is_target_verify
            and not meta.is_cp_linear_attn
            and not hidden_states.requires_grad
            and lengths.device.type == prefixes.device.type == "cpu"
            and lengths.numel() > 0
            and cu is not None
            and cu.numel() == lengths.numel() + 1
            and table is not None
            and table.shape[0] == lengths.numel()
        ):
            return None

        cached = getattr(meta, "_qwen4_flashinfer_chunk_plan", None)
        if cached is not None and cached[0] is cu and cached[1] == chunk_tokens:
            return cached[2]

        from rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare import (
            checkpoint_starts,
        )

        lengths_host = lengths.tolist()
        prefixes_host = prefixes.tolist()
        valid = (
            all(length > 0 for length in lengths_host)
            and sum(lengths_host) == total_tokens
            and all(
                prefix >= 0 and prefix % _GDN_PAGE_SIZE == 0 for prefix in prefixes_host
            )
        )
        if not valid:
            meta._qwen4_flashinfer_chunk_plan = (cu, chunk_tokens, None)
            return None

        windows = _build_gdn_chunk_windows(lengths_host, prefixes_host, chunk_tokens)
        if len(windows) <= 1:
            meta._qwen4_flashinfer_chunk_plan = (cu, chunk_tokens, None)
            return None

        device = hidden_states.device
        specs: list[_GdnPrefillChunkSpec] = []
        for (
            tok_start,
            tok_end,
            req_start,
            req_end,
            win_lengths,
            win_prefixes,
            continues_from_prev,
            continues_to_next,
        ) in windows:
            cu_list = [0]
            for length in win_lengths:
                cu_list.append(cu_list[-1] + length)
            cu_dev = torch.tensor(cu_list, dtype=torch.int32, device=device)
            pref_dev = torch.tensor(win_prefixes, dtype=torch.int32, device=device)
            num_checkpoints = sum(length // _GDN_PAGE_SIZE for length in win_lengths)
            starts = (
                checkpoint_starts(cu_dev, len(win_lengths)) if num_checkpoints else None
            )
            conv_meta = prepare_causal_conv1d_metadata(
                query_start_loc=cu_dev, device=device
            )
            specs.append(
                _GdnPrefillChunkSpec(
                    tok_start=tok_start,
                    tok_end=tok_end,
                    max_length=max(win_lengths),
                    num_checkpoints=num_checkpoints,
                    continues_from_prev=continues_from_prev,
                    continues_to_next=continues_to_next,
                    cu_seqlens_device=cu_dev,
                    prefix_lengths_device=pref_dev,
                    block_map_device=table[req_start:req_end],
                    conv_metadata=conv_meta,
                    checkpoint_starts=starts,
                )
            )
        meta._qwen4_flashinfer_chunk_plan = (cu, chunk_tokens, specs)
        return specs

    def forward_chunk(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        kv_cache_tensor: torch.Tensor,
        spec: _GdnPrefillChunkSpec,
        *,
        carry_conv: Optional[torch.Tensor] = None,
        carry_ssm: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
        from rtp_llm.models_py.triton_kernels.fla.exact_qk_norm import (
            fused_l2norm_qk_exact,
            supports_exact_qk_norm,
        )
        from rtp_llm.models_py.triton_kernels.fla.gdn_gating_prefill import (
            gdn_gating_prefill,
        )

        state_len = self.conv_weights.shape[1] - 1
        next_carry_conv = (
            mixed_qkv[-state_len:].clone().transpose(0, 1)
            if spec.continues_to_next and state_len > 0
            else None
        )
        fused_heads = (
            (self.local_num_k_heads, self.local_num_v_heads)
            if mixed_qkv.shape[0] >= 2048
            and self.conv_weights.dtype == torch.bfloat16
            and self.local_num_k_heads % 2 == self.local_num_v_heads % 2 == 0
            else None
        )
        conv_states = self._get_conv_states(kv_cache_tensor).transpose(1, 2)
        conv_output = causal_conv1d_fn(
            x=mixed_qkv.transpose(0, 1),
            weight=self.conv_weights,
            bias=None,
            conv_states=conv_states,
            query_start_loc=spec.cu_seqlens_device,
            block_map=spec.block_map_device,
            seq_size_per_block=_GDN_PAGE_SIZE,
            prefix_lengths=spec.prefix_lengths_device,
            metadata=spec.conv_metadata,
            fused_qkv_heads=fused_heads,
            req0_init_state=carry_conv if spec.continues_from_prev else None,
        )
        if fused_heads is not None:
            q, k, v = conv_output
            normalized = True
        else:
            conv_output = conv_output.transpose(0, 1)
            q, k, v = scatter_qkv(
                conv_output, self.local_num_k_heads, self.local_num_v_heads, 128, 128
            )
            del conv_output
            normalized = supports_exact_qk_norm(q, k)
            if normalized:
                q, k = fused_l2norm_qk_exact(q, k)
        if a.stride(1) != 1:
            a = a.contiguous()
        if b.stride(1) != 1:
            b = b.contiguous()
        gate, beta = gdn_gating_prefill(
            self.alog,
            a,
            b,
            self.dt_bias,
            flashinfer=True,
        )

        states = self._get_ssm_states(kv_cache_tensor)
        batch = int(spec.prefix_lengths_device.numel())
        state_shape = (self.local_num_v_heads, 128, 128)
        if spec.continues_from_prev:
            assert carry_ssm is not None
            if batch == 1:
                initial = carry_ssm
            else:
                initial = torch.empty(
                    (batch, *state_shape), device=q.device, dtype=torch.float32
                )
                initial[0].copy_(carry_ssm[0])
                load_initial_state_from_block_map(
                    spec.prefix_lengths_device[1:],
                    spec.block_map_device[1:],
                    states,
                    initial[1:],
                    _GDN_PAGE_SIZE,
                )
        else:
            initial = torch.empty(
                (batch, *state_shape), device=q.device, dtype=torch.float32
            )
            load_initial_state_from_block_map(
                spec.prefix_lengths_device,
                spec.block_map_device,
                states,
                initial,
                _GDN_PAGE_SIZE,
            )
        checkpoints = (
            initial.new_empty((spec.num_checkpoints, *state_shape))
            if spec.checkpoint_starts is not None
            else None
        )
        output, final = chunk_gated_delta_rule(
            q[0],
            k[0],
            v[0],
            g=gate[0],
            beta=beta[0],
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=spec.cu_seqlens_device,
            use_qk_l2norm_in_kernel=not normalized,
            state_checkpoints=checkpoints,
            checkpoint_cu_starts=spec.checkpoint_starts,
            checkpoint_every_n_tokens=(
                _GDN_PAGE_SIZE if checkpoints is not None else 0
            ),
            backend="flashinfer",
            use_cp=False,
            max_seqlen=spec.max_length,
        )
        del q, k, v, gate, beta, initial
        starts = spec.checkpoint_starts
        if checkpoints is None:
            checkpoints = final
            starts = spec.cu_seqlens_device
        table = spec.block_map_device
        store_page_checkpoints_kernel[
            (
                batch,
                triton.cdiv(spec.max_length, _GDN_PAGE_SIZE),
                triton.cdiv(final[0].numel(), 1024),
            )
        ](
            checkpoints,
            final,
            starts,
            spec.cu_seqlens_device,
            spec.prefix_lengths_device,
            table,
            states,
            TABLE_STRIDE=table.stride(0),
            CACHE_STRIDE=states.stride(0),
            HEADS=self.local_num_v_heads,
            PAGE=_GDN_PAGE_SIZE,
            BLOCK=1024,
        )
        next_carry_ssm = (
            (final if batch == 1 else final[-1:].clone())
            if spec.continues_to_next
            else None
        )
        del checkpoints, final
        return output, next_carry_conv, next_carry_ssm

    def _conv_and_fla(
        self, mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
    ):
        lengths = inputs.input_lengths
        prefixes = inputs.prefix_lengths
        cu = inputs.cu_seqlens_device
        if not (
            mixed_qkv.is_cuda
            and torch.version.hip is None
            and torch.cuda.get_device_capability(mixed_qkv.device)[0] == 10
            and mixed_qkv.dtype == torch.bfloat16
            and self.head_k_dim == self.head_v_dim == 128
            and not inputs.is_cuda_graph
            and not meta.is_target_verify
            and not meta.is_cp_linear_attn
            and lengths.device.type == prefixes.device.type == "cpu"
            and lengths.numel() > 0
            and cu is not None
            and cu.numel() == lengths.numel() + 1
            and (
                kv_cache_tensor is None
                or (seq_size_per_block == 128 and self.ssm_state_dtype == torch.float32)
            )
        ):
            return super()._conv_and_fla(
                mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
            )

        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
        from rtp_llm.models_py.triton_kernels.fla.exact_qk_norm import (
            fused_l2norm_qk_exact,
            supports_exact_qk_norm,
        )
        from rtp_llm.models_py.triton_kernels.fla.gdn_gating_prefill import (
            gdn_gating_prefill,
            supports_gdn_gating_prefill,
        )
        from rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare import (
            checkpoint_starts,
        )

        if not supports_gdn_gating_prefill(self.alog, a, b, self.dt_bias):
            return super()._conv_and_fla(
                mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
            )

        # Qwen35 Omega also owns FlashInfer offsets per forward. The host arrays
        # are scheduler metadata, so no device copy is needed to use them.
        plan = getattr(meta, "_qwen4_flashinfer_prefill_plan", None)
        if plan is None or plan[0] is not cu:
            lengths_host = lengths.tolist()
            prefixes_host = prefixes.tolist()
            num_checkpoints = sum(length // 128 for length in lengths_host)
            valid = (
                all(length > 0 for length in lengths_host)
                and sum(lengths_host) == mixed_qkv.shape[0]
                and (
                    kv_cache_tensor is None
                    or all(
                        prefix >= 0 and prefix % 128 == 0 for prefix in prefixes_host
                    )
                )
            )
            starts = (
                checkpoint_starts(cu, len(lengths_host))
                if valid and kv_cache_tensor is not None and num_checkpoints
                else None
            )
            plan = cu, valid, max(lengths_host), num_checkpoints, starts
            meta._qwen4_flashinfer_prefill_plan = plan
        _, valid, max_length, num_checkpoints, starts = plan
        if not valid:
            return super()._conv_and_fla(
                mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
            )

        # Omega's convolution writes separate Q/K/V, preserving the BF16
        # rounding before Q/K L2 normalization.
        fused_heads = (
            (self.local_num_k_heads, self.local_num_v_heads)
            if mixed_qkv.shape[0] >= 2048
            and self.conv_weights.dtype == torch.bfloat16
            and self.local_num_k_heads % 2 == self.local_num_v_heads % 2 == 0
            else None
        )
        conv_output = self._conv1d(
            mixed_qkv,
            kv_cache_tensor,
            seq_size_per_block,
            inputs,
            metadata=meta.get_prefill_conv1d_meta(),
            fused_qkv_heads=fused_heads,
        )
        normalized = fused_heads is not None
        if normalized:
            q, k, v = conv_output
        else:
            if not conv_output.is_contiguous():
                return super()._fla(
                    conv_output, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
                )
            q, k, v = scatter_qkv(
                conv_output, self.local_num_k_heads, self.local_num_v_heads, 128, 128
            )
            normalized = supports_exact_qk_norm(q, k)
            if normalized:
                q, k = fused_l2norm_qk_exact(q, k)
        gate, beta = gdn_gating_prefill(
            self.alog,
            a,
            b,
            self.dt_bias,
            flashinfer=True,
        )

        states = initial = checkpoints = None
        batch = lengths.numel()
        state_shape = (self.local_num_v_heads, 128, 128)
        if kv_cache_tensor is not None:
            states = self._get_ssm_states(kv_cache_tensor)
            initial = torch.empty(
                (batch, *state_shape), device=q.device, dtype=torch.float32
            )
            load_initial_state_from_block_map(
                inputs.prefix_lengths_device,
                inputs.kv_cache_kernel_block_id_device,
                states,
                initial,
                seq_size_per_block,
            )
            if starts is not None:
                checkpoints = initial.new_empty((num_checkpoints, *state_shape))

        result = chunk_gated_delta_rule(
            q[0],
            k[0],
            v[0],
            g=gate[0],
            beta=beta[0],
            initial_state=initial,
            output_final_state=states is not None,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=not normalized,
            state_checkpoints=checkpoints,
            checkpoint_cu_starts=starts,
            checkpoint_every_n_tokens=(
                seq_size_per_block if checkpoints is not None else 0
            ),
            backend="flashinfer",
            use_cp=False,
            max_seqlen=max_length,
        )
        if states is None:
            return result
        output, final = result
        del q, k, v, gate, beta, initial, result
        # The cache writer only reads checkpoints for non-final pages.
        if checkpoints is None:
            checkpoints = final
            starts = cu
        table = inputs.kv_cache_kernel_block_id_device
        store_page_checkpoints_kernel[
            (batch, triton.cdiv(max_length, 128), triton.cdiv(final[0].numel(), 1024))
        ](
            checkpoints,
            final,
            starts,
            cu,
            inputs.prefix_lengths_device,
            table,
            states,
            TABLE_STRIDE=table.stride(0),
            CACHE_STRIDE=states.stride(0),
            HEADS=self.local_num_v_heads,
            PAGE=128,
            BLOCK=1024,
        )
        del checkpoints, final
        return output


class Qwen4FlashInferGdnDecode(Qwen3NextGatedDeltaNetDecode):
    def _fla(self, mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta):
        if not (
            mixed_qkv.is_cuda
            and torch.version.hip is None
            and torch.cuda.get_device_capability(mixed_qkv.device)[0] == 10
            and mixed_qkv.dtype == torch.bfloat16
            and self.head_k_dim == self.head_v_dim == 128
            and self.ssm_state_dtype == torch.float32
            and not self._is_target_verify(inputs, meta)
            and inputs.kv_cache_kernel_block_id_device is not None
        ):
            return super()._fla(
                mixed_qkv, b, a, kv_cache_tensor, seq_size_per_block, inputs, meta
            )
        from rtp_llm.models_py.triton_kernels.fla.flashinfer_decode import (
            flashinfer_gdn_decode,
        )

        heads = (self.local_num_k_heads, self.local_num_k_heads, self.local_num_v_heads)
        q, k, v = mixed_qkv.reshape(-1, 1, sum(heads), 128).split(heads, dim=2)
        return flashinfer_gdn_decode(
            q,
            k,
            v,
            a,
            b,
            self.alog,
            self.dt_bias,
            self._get_ssm_states(kv_cache_tensor),
            inputs.kv_cache_kernel_block_id_device,
            inputs.sequence_lengths_plus_1_device,
            seq_size_per_block,
        ).squeeze(1)


def install_qwen4_gdn_backends(attention):
    backend = os.environ.get("QWEN4_GDN_BACKEND", "native")
    if backend not in ("native", "flashinfer"):
        raise ValueError("QWEN4_GDN_BACKEND must be native or flashinfer")
    prefill_cls = Qwen4Sm120GdnPrefill
    if backend == "flashinfer":
        prefill_cls = Qwen4FlashInferGdnPrefill
        decode = attention.decode_gdn
        attention.decode_gdn = Qwen4FlashInferGdnDecode(
            decode.linear_attn_config, decode.parallelism_config, decode.weights
        )
    prefill = attention.prefill_gdn
    attention.prefill_gdn = prefill_cls(
        prefill.linear_attn_config, prefill.parallelism_config, prefill.weights
    )
