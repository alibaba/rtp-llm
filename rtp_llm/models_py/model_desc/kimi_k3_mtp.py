"""Native recurrent K3 nextn layer; logits and recurrence have distinct outputs."""

import torch

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_reduce,
    all_to_all_single,
    all_to_all_single_splits,
)
from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.factory.linear import LinearFactory
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class KimiK3MtpModel(KimiK3Model):
    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("_mtp_prefill_last_hidden_buffer", None, persistent=False)
        self._mtp_prefill_last_hidden_valid_rows = 0
        self.media_token_id = self.config.k3_runtime_config.media_placeholder_token_id
        weights = self.weight.weights[0]
        # The BF16 MLA prefix path uses skip-head-mid KV-up. Keep its source
        # [in, out] weight contiguous so the linear's [out, in] transpose has
        # the layout required by the packed GEMM, including after Host reuse.
        weights[W.mla_kv_b_w] = weights[W.mla_kv_b_w].contiguous()
        eps = self.config.layernorm_eps
        self.enorm = RMSNorm(weights["kimi_k3.mtp.enorm"], eps)
        self.hnorm = RMSNorm(weights["kimi_k3.mtp.hnorm"], eps)
        self.eh_proj = LinearFactory.create_linear_from_weights(
            weights, "kimi_k3.mtp.eh_proj", hw_kernel_config=self.py_hw_kernel_config
        )

    def initialize(self, init_resource):
        try:
            packed_draft_update = bool(init_resource.packed_mtp_draft_update)
        except AttributeError:
            packed_draft_update = False
        self._packed_draft_update = packed_draft_update
        ready = super().initialize(init_resource)
        self._initialize_mtp_last_handoff(init_resource)
        if self.tp_size > 1 and init_resource.is_decode_role:
            from rtp_llm.models_py.distributed.collective_torch import Bf16TpCollectives

            max_tokens = self._max_moe_tokens
            attention = self.layers[0].attention
            # Q1 proposal and fixed-Q update run serially on the compute stream.
            # Keep MTP's BF16 boundary gathers independent of target FP8
            # projections and the global custom-AllReduce policy.
            # Proposal and update runners initialize this shared model.
            # Captured kernels retain raw pointers into the first workspace.
            existing = attention._mtp_bf16_collectives
            if existing is None:
                attention._mtp_bf16_collectives = Bf16TpCollectives(
                    attention.input.weight.device,
                    max_tokens=max_tokens,
                    hidden_size=self.config.hidden_size,
                )
            elif (
                existing.tp_size != self.tp_size
                or existing.hidden_size != self.config.hidden_size
                or existing.max_tokens < max_tokens
            ):
                raise ValueError(
                    "Cannot replace MTP workspaces retained by CUDA Graphs"
                )
        return ready

    _SP_EMBED_ALL_TO_ALL_MIN_LOCAL_ROWS = 64

    def _mtp_collectives(self):
        layers = getattr(self, "layers", None)
        if not layers:
            return None
        attention = getattr(layers[0], "attention", None)
        return getattr(attention, "_mtp_bf16_collectives", None)

    def _gather_modeling_boundary(self, local_input):
        if self.tp_size == 1:
            return local_input
        collectives = self._mtp_collectives()
        if collectives is not None:
            return collectives.all_gather_modeling_boundary(local_input)
        return all_gather(local_input, Group.TP)

    def _all_to_all_embedding_shards(self, local_shards):
        return all_to_all_single(local_shards, Group.TP)

    def _all_to_all_cp_to_sp(
        self,
        recv_buf: torch.Tensor,
        send_buf: torch.Tensor,
        recv_splits: list[int],
        send_splits: list[int],
    ) -> torch.Tensor:
        return all_to_all_single_splits(
            recv_buf, send_buf, recv_splits, send_splits, Group.TP
        )

    def restore_cp_hidden_to_sp_local(
        self,
        cp_hidden: torch.Tensor,
        restore_indice_cpu: torch.Tensor,
        padding_mask_cpu: torch.Tensor,
        valid_tokens: int,
        actual_input_lengths_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exchange rank-local CP-zigzag target hidden states directly into this
        rank's SP-local slice [sp_local_rows, H] via variable-split all_to_all,
        avoiding the full [valid_tokens, H] AllGather + index_select."""
        tp_size = self.tp_size
        tp_rank = self.tp_rank
        valid_tokens = int(valid_tokens)
        if cp_hidden.ndim != 2:
            raise ValueError("CP target hidden states must be 2D [chunk_len, H]")
        chunk_len, hidden_size = int(cp_hidden.shape[0]), int(cp_hidden.shape[1])
        sp_padded = ((valid_tokens + tp_size - 1) // tp_size) * tp_size
        sp_local_rows = sp_padded // tp_size
        if tp_size <= 1:
            return cp_hidden.narrow(0, 0, valid_tokens).contiguous()

        # Zero-copy send fast path for a single unpadded Zigzag sequence where
        # L is divisible by 2 * tp_size (e.g., BS=1, L=71680 at TP4/TP8):
        # rank r's first half goes to r//2 and second half goes to (tp-1 - r//2),
        # which is strictly ascending in destination rank for every rank r.
        if (
            tp_size % 2 == 0
            and actual_input_lengths_cpu is not None
            and actual_input_lengths_cpu.numel() == 1
            and int(actual_input_lengths_cpu[0].item()) == valid_tokens
            and valid_tokens == padding_mask_cpu.numel()
            and valid_tokens == restore_indice_cpu.numel()
            and valid_tokens % (2 * tp_size) == 0
            and chunk_len == sp_local_rows
        ):
            pair = valid_tokens // (2 * tp_size)
            if (
                int(padding_mask_cpu[valid_tokens - 1].item()) == 1
                and int(restore_indice_cpu[0].item()) == 0
                and int(restore_indice_cpu[valid_tokens - 1].item()) == 2 * pair - 1
            ):
                send_splits = [0] * tp_size
                send_splits[tp_rank // 2] = pair
                send_splits[tp_size - 1 - (tp_rank // 2)] = pair
                recv_splits = [0] * tp_size
                half_tp = tp_size // 2
                if tp_rank < half_tp:
                    recv_splits[2 * tp_rank] = pair
                    recv_splits[2 * tp_rank + 1] = pair
                else:
                    mirror = tp_size - 1 - tp_rank
                    recv_splits[2 * mirror] = pair
                    recv_splits[2 * mirror + 1] = pair
                send_buf = cp_hidden.contiguous()
                recv_buf = torch.empty_like(send_buf)
                self._all_to_all_cp_to_sp(recv_buf, send_buf, recv_splits, send_splits)
                if tp_rank < half_tp:
                    return recv_buf
                out = torch.empty_like(recv_buf)
                out[:pair].copy_(recv_buf[pair:])
                out[pair:].copy_(recv_buf[:pair])
                return out

        # General path: arbitrary multi-request batch, CP padding, and SP padding.
        # Computed strictly from host restore/mask tensors (zero D2H sync).
        mask_cpu = padding_mask_cpu.cpu() if padding_mask_cpu.is_cuda else padding_mask_cpu
        restore_cpu = (
            restore_indice_cpu.cpu() if restore_indice_cpu.is_cuda else restore_indice_cpu
        )
        combined = restore_cpu[mask_cpu != 0].to(torch.long)
        if combined.numel() != valid_tokens:
            raise ValueError(
                f"CP valid token count mismatch: mask={combined.numel()} vs valid_tokens={valid_tokens}"
            )
        src_rank = torch.div(combined, chunk_len, rounding_mode="floor")
        src_off = combined - src_rank * chunk_len
        global_t = torch.arange(valid_tokens, dtype=torch.long)
        dst_rank = torch.div(global_t, sp_local_rows, rounding_mode="floor")

        mine_send = src_rank == tp_rank
        my_dst = dst_rank[mine_send]
        my_src_off = src_off[mine_send]
        send_order = torch.argsort(my_dst, stable=True)
        send_src_offs = my_src_off[send_order]
        send_splits = torch.bincount(my_dst, minlength=tp_size).tolist()
        if send_src_offs.numel() > 0:
            send_buf = cp_hidden.index_select(
                0, send_src_offs.to(cp_hidden.device, non_blocking=True)
            )
        else:
            send_buf = cp_hidden.new_empty((0, hidden_size))

        r_start = tp_rank * sp_local_rows
        r_end = min((tp_rank + 1) * sp_local_rows, valid_tokens)
        if r_start < r_end:
            slice_src = src_rank[r_start:r_end]
            slice_dst_off = torch.arange(r_end - r_start, dtype=torch.long)
            recv_order = torch.argsort(slice_src, stable=True)
            recv_dst_offs = slice_dst_off[recv_order]
            recv_splits = torch.bincount(slice_src, minlength=tp_size).tolist()
            recv_total = r_end - r_start
        else:
            recv_dst_offs = torch.empty(0, dtype=torch.long)
            recv_splits = [0] * tp_size
            recv_total = 0

        recv_buf = cp_hidden.new_empty((recv_total, hidden_size))
        self._all_to_all_cp_to_sp(recv_buf, send_buf, recv_splits, send_splits)

        if recv_total == sp_local_rows:
            out = cp_hidden.new_empty((sp_local_rows, hidden_size))
        else:
            out = cp_hidden.new_zeros((sp_local_rows, hidden_size))
        if recv_total > 0:
            out.index_copy_(
                0, recv_dst_offs.to(cp_hidden.device, non_blocking=True), recv_buf
            )
        return out

    def _prepare_embed_ids(self, inputs: PyModelInputs) -> torch.Tensor:
        """Restore media placeholders in the already shifted draft token layout."""
        ids = inputs.input_ids
        if inputs.multimodal_inputs.multimodal_features:
            text_mask = inputs.embedding_inputs.text_tokens_mask
            if text_mask is None or text_mask.shape != ids.shape:
                raise ValueError(
                    "K3 MTP image features require one text mask entry per input token"
                )
            if self.media_token_id is None:
                raise ValueError(
                    "K3 MTP media tokens require media_placeholder_token_id"
                )
            # C++ has shifted the mask per request; preserve the original hash IDs.
            ids = ids.masked_fill(text_mask == 0, self.media_token_id)
        return ids

    def _embed_inputs(self, inputs: PyModelInputs, *, tp_gather=None) -> torch.Tensor:
        return self.embed_tokens(self._prepare_embed_ids(inputs), tp_gather=tp_gather)

    def _embed_local_sp_inputs(
        self, inputs: PyModelInputs, local_rows: int
    ) -> torch.Tensor | None:
        if (
            self.tp_size <= 1
            or local_rows < self._SP_EMBED_ALL_TO_ALL_MIN_LOCAL_ROWS
            or self._mtp_collectives() is not None
        ):
            return None
        embed = self.embed_tokens
        if (
            getattr(embed, "tp_size", 1) != self.tp_size
            or not callable(getattr(embed, "forward_local_sp", None))
        ):
            return None
        ids = self._prepare_embed_ids(inputs)
        return embed.forward_local_sp(
            ids, local_rows, tp_all_to_all=self._all_to_all_embedding_shards
        )

    def _project_local_mtp_input(self, inputs):
        physical_rows = inputs.input_ids.shape[0]
        layout = self._query_layout
        if layout is not None:
            positions = inputs.combo_position_ids
            if positions is None or positions.numel() == 0:
                # The shared text gatherer omits explicit positions for K3.
                # CP's prepared map still describes real global positions,
                # including prefix reuse and invalid padding rows.
                positions = layout.local_positions
            if (
                physical_rows != layout.local_rows
                or inputs.input_hiddens.shape[0] != physical_rows
                or positions.numel() != physical_rows
            ):
                raise ValueError("MTP CP inputs must share the target rank-local rows")
            # The CP processor already selected tokens/positions and retained
            # this rank's target hidden. Replicated embedding needs no TP gather
            # and these rows must not be divided by TP a second time.
            embedded = self._embed_inputs(inputs)
            # QueryLayout marks padding independently of the token position.
            embedded = embedded * layout.local_valid[:, None]
            return self.eh_proj(
                torch.cat(
                    (
                        self.enorm(embedded),
                        self.hnorm(inputs.input_hiddens.contiguous()),
                    ),
                    dim=-1,
                )
            )
        if physical_rows % self.tp_size:
            raise ValueError("Native K3 MTP requires physical token padding for SP")
        local_rows = physical_rows // self.tp_size
        local_start = self.tp_rank * local_rows
        is_sp_local_h = bool(getattr(inputs, "input_hiddens_is_sp_local", False))
        expected_h_rows = local_rows if is_sp_local_h else physical_rows
        if inputs.input_hiddens.shape[0] != expected_h_rows:
            raise ValueError(
                "Native K3 MTP input_hiddens rows mismatch: "
                f"got {inputs.input_hiddens.shape[0]}, expected {expected_h_rows}"
            )
        # In large-batch Prefill SP, exchange hidden shards directly into this
        # rank's local token slice via all_to_all_single (tp_size x less comm
        # and transpose traffic). Small-batch / Decode CUDA-Graph paths retain
        # the boundary gather.
        local_embedded = self._embed_local_sp_inputs(inputs, local_rows)
        if local_embedded is None:
            embedded = self._embed_inputs(
                inputs, tp_gather=self._gather_modeling_boundary
            )
            local_embedded = embedded.narrow(0, local_start, local_rows)
            detach_local_embedded = True
        else:
            detach_local_embedded = False
        previous_h = (
            inputs.input_hiddens
            if is_sp_local_h
            else inputs.input_hiddens.narrow(0, local_start, local_rows)
        )
        if (
            local_embedded.is_cuda
            and local_embedded.dtype == previous_h.dtype == torch.bfloat16
            and local_embedded.stride(-1) == previous_h.stride(-1) == 1
            and self.enorm.weight.dtype == self.hnorm.weight.dtype == torch.bfloat16
            and self.enorm.weight.is_contiguous()
            and self.hnorm.weight.is_contiguous()
            and self.enorm.variance_epsilon == self.hnorm.variance_epsilon
        ):
            from rtp_llm.models_py.triton_kernels.mla.rmsnorm import (
                fused_q_kv_rmsnorm,
            )

            packed = fused_q_kv_rmsnorm(
                local_embedded,
                previous_h,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
                packed_output=True,
            )
            del local_embedded
            return self.eh_proj(packed)
        # A contiguous narrow is still a view. Detach the local rows so the
        # projection does not retain the complete gathered embedding storage.
        if detach_local_embedded:
            local_embedded = local_embedded.clone()
        return self.eh_proj(
            torch.cat(
                (self.enorm(local_embedded), self.hnorm(previous_h.contiguous())),
                dim=-1,
            )
        )

    def _all_reduce_sp_last_hidden(self, local_last: torch.Tensor) -> torch.Tensor:
        return all_reduce(local_last, Group.TP)

    def _gather_sp_last_hidden(
        self, recurrent: torch.Tensor, last_rows: torch.Tensor
    ) -> torch.Tensor:
        local_rows = recurrent.shape[0]
        if local_rows <= 0:
            raise ValueError("SP last-hidden gather requires non-empty local hidden rows")
        row_idx = last_rows.to(device=recurrent.device, dtype=torch.long)
        if self.tp_size <= 1:
            return recurrent.index_select(0, row_idx)
        owner = torch.div(row_idx, local_rows, rounding_mode="floor")
        local_off = row_idx - owner * local_rows
        mine = owner == self.tp_rank
        local_selected = recurrent.index_select(
            0, local_off.clamp(0, local_rows - 1)
        )
        local_last = torch.where(
            mine.unsqueeze(-1), local_selected, torch.zeros_like(local_selected)
        )
        return self._all_reduce_sp_last_hidden(local_last)

    def forward(self, inputs, fmha_impl=None):
        hidden = self._project_local_mtp_input(inputs)
        recurrent = self._forward_layers(
            hidden, inputs, fmha_impl, sequence_parallel_input=True, gather_output=False
        )
        del hidden
        if self._query_layout is None:
            last_rows = getattr(inputs, "last_hidden_row_indexes", None)
            if (
                last_rows is not None
                and isinstance(last_rows, torch.Tensor)
                and last_rows.numel() > 0
                and self._mtp_collectives() is None
            ):
                last_recurrent = self._gather_sp_last_hidden(recurrent, last_rows)
                outputs = PyModelOutputs(self.norm(last_recurrent), last_recurrent)
                outputs.is_last_hidden_only = True
                return outputs
            recurrent = self._gather_modeling_boundary(recurrent)
        else:
            self._publish_mtp_last_hidden(recurrent)
        return PyModelOutputs(self.norm(recurrent), recurrent)

    def prepare_fmha_impl(
        self, inputs, is_cuda_graph=False, cuda_graph_selection_mode=None
    ):
        fmha = super().prepare_fmha_impl(
            inputs, is_cuda_graph, cuda_graph_selection_mode
        )
        if self._query_layout is not None and self.has_mtp_hidden_buffer():
            self._query_layout.prepare_last_hidden_rows()
        return fmha

    def _initialize_mtp_last_handoff(self, init_resource):
        if not self.has_mtp_hidden_buffer():
            return
        capacity = max(
            self._max_generate_batch_size, int(init_resource.max_context_batch_size)
        )
        shape = (capacity, self.config.hidden_size)
        buffer = self._mtp_prefill_last_hidden_buffer
        if buffer is None:
            self._mtp_prefill_last_hidden_buffer = torch.empty(
                shape, dtype=self.norm.weight.dtype, device=self.norm.weight.device
            )
        elif tuple(buffer.shape) != shape:
            raise ValueError("Cannot replace initialized MTP last-hidden storage")

    def _publish_mtp_last_hidden(self, recurrent):
        buffer = (
            self._buffers["_mtp_prefill_last_hidden_buffer"]
            if "_mtp_prefill_last_hidden_buffer" in self._buffers
            else None
        )
        if buffer is None:
            return
        layout = self._query_layout
        rows = len(layout.lengths)
        if rows > buffer.shape[0]:
            raise ValueError("MTP per-request last-hidden capacity exceeded")
        local_last = layout.local_last_hidden(recurrent)
        # Only [requests, hidden] rows are gathered, with exactly one nonzero
        # owner per request. Never gather the complete local hidden sequence.
        gathered = all_gather(local_last, Group.TP) if self.tp_size > 1 else local_last
        torch.sum(
            gathered.view(self.tp_size, rows, recurrent.shape[1]),
            dim=0,
            out=buffer[:rows],
        )
        self._mtp_prefill_last_hidden_valid_rows = rows

    def get_mtp_last_hidden_states(self, num_tokens):
        buffer = (
            self._buffers["_mtp_prefill_last_hidden_buffer"]
            if "_mtp_prefill_last_hidden_buffer" in self._buffers
            else None
        )
        if buffer is None:
            return None
        valid = self._mtp_prefill_last_hidden_valid_rows
        rows = valid if num_tokens < 0 else int(num_tokens)
        if valid <= 0 or rows < 0 or rows > valid:
            raise ValueError(f"MTP last-hidden rows requested={rows}, written={valid}")
        return buffer[:rows]
