"""Budgeted new-KV transport from query CP producers to PageRR owners."""

import math

import torch

from rtp_llm.models_py.distributed.collective_torch import Group, all_gather_into
from rtp_llm.models_py.triton_kernels.sparse_mla.fp8_indexer_cache import (
    canonical_indexer_views,
)
from rtp_llm.models_py.utils.module_profiler import profile_scope



class DsaKVIngress:
    def __init__(self, params, phase, features):
        from rtp_llm.models_py.modules.hybrid.natural_outer_layout import (
            NaturalOuterLayout,
        )

        self.phase, self.features = phase, features
        owner, layout = params.workspace_owner, params.producer_layout
        self.workspace = owner.phase(phase + "_ingress")
        self.rows = rows = layout.local_rows
        self.shards = shards = params.shard_size
        self.use_fp8 = (
            (phase == "indexer" and bool(owner.indexer_use_fp8) and features == 128)
            or (phase == "sfa" and bool(owner.sfa_use_fp8) and features == 576)
        )
        self.fp8_bytes = 132 if phase == "indexer" else 656
        # Charge routing metadata and pack/gather scratch. The projected KV
        # rows already produced by the model follow the scheduler's token budget.
        fixed = layout.physical_rows * 24 + 64 * 1024 * 1024
        available = owner.prefill_kv_workspace_budget_bytes - fixed
        row_bytes = self.fp8_bytes if self.use_fp8 else features * 2
        per_row = row_bytes * (1 + shards) + shards * 24
        maximum = available // per_row
        page = params.kernel_page_size
        required = math.ceil(rows / page) * page
        capacity = min(required, maximum // page * page)
        if capacity < page:
            raise ValueError(
                "Prefill KV workspace budget cannot hold one aligned DSA KV ingress block"
            )
        self.capacity = capacity
        self.prefixes = tuple(int(p) for p in layout.prefixes)
        self.lengths = tuple(int(n) for n in layout.lengths)
        offsets_list = [0]
        for length in self.lengths:
            offsets_list.append(offsets_list[-1] + length)
        self.new_offsets = tuple(offsets_list)
        self.total_new_tokens = self.new_offsets[-1]
        self.direct_enabled = (
            self.use_fp8
            and self.total_new_tokens > 0
            and self.total_new_tokens * self.fp8_bytes <= available
        )
        self.zero_copy_sfa_direct = (
            self.direct_enabled
            and phase == "sfa"
            and capacity == rows
            and shards * capacity == self.total_new_tokens
            and bool(layout.all_valid)
            and isinstance(layout, NaturalOuterLayout)
        )
        if self.use_fp8:
            self.shapes = {"send_fp8": ((capacity, self.fp8_bytes), torch.uint8)}
            if not self.zero_copy_sfa_direct:
                self.shapes["gather_fp8"] = (
                    (shards * capacity, self.fp8_bytes),
                    torch.uint8,
                )
        else:
            self.shapes = {
                "send": ((capacity, features), torch.bfloat16),
                "gather": ((shards * capacity, features), torch.bfloat16),
            }
        self.local_slots = (
            torch.arange(capacity, device=owner.device, dtype=torch.int64)
            if self.use_fp8
            else None
        )
        req_prefixes = (
            torch.tensor(self.prefixes, device=owner.device, dtype=torch.int32)
            if self.use_fp8 and self.prefixes
            else None
        )
        req_lengths = (
            torch.tensor(self.lengths, device=owner.device, dtype=torch.int32)
            if self.use_fp8 and self.lengths
            else None
        )
        req_new_offsets = (
            torch.tensor(self.new_offsets[:-1], device=owner.device, dtype=torch.int64)
            if self.use_fp8 and self.lengths
            else None
        )
        self.blocks = []
        offsets = torch.arange(capacity, device=owner.device, dtype=torch.int64)
        ranks = torch.arange(shards, device=owner.device, dtype=torch.int64)[:, None]
        for start in range(0, rows, capacity):
            count = min(rows - start, capacity)
            logical = (ranks * rows + start + offsets).reshape(-1)
            safe = logical.clamp(0, layout.physical_rows - 1)
            positions = layout.rankmajor_positions.index_select(0, safe)
            requests = layout.rankmajor_requests.index_select(0, safe)
            valid = (offsets < count).expand(shards, -1).reshape(-1)
            positions = torch.where(valid, positions, -1)
            slots = params.cache_adapter.slot_mapping(
                positions,
                requests,
                params.block_table,
                valid_token_mask=positions >= 0,
                allow_reserved_block_zero=params.is_warmup,
            )
            canonical_dst = None
            if self.direct_enabled and not self.zero_copy_sfa_direct:
                safe_req = requests.clamp(0, len(self.lengths) - 1).to(torch.int64)
                p = req_prefixes.index_select(0, safe_req)
                n = req_lengths.index_select(0, safe_req)
                base = req_new_offsets.index_select(0, safe_req)
                valid_new = (positions >= p) & (positions < p + n) & (requests >= 0)
                canonical_dst = torch.where(
                    valid_new, base + (positions - p).to(torch.int64), -1
                )
            self.blocks.append((start, count, slots, canonical_dst))
        self.required_bytes = fixed + capacity * per_row
        self._direct_buffer = None
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(owner.device))

    def has_direct_buffer(self) -> bool:
        return self._direct_buffer is not None

    def clear_direct_buffer(self) -> None:
        self._direct_buffer = None

    def run(self, values, writer):
        if values.shape != (self.rows, self.features):
            raise ValueError("DSA ingress requires complete local producer KV values")
        stream = torch.cuda.current_stream(values.device)
        stream.wait_event(self.ready)
        self.workspace.reserve(self.shapes)
        send = self.workspace("send", self.shapes["send"][0], torch.bfloat16)
        gathered = self.workspace("gather", self.shapes["gather"][0], torch.bfloat16)
        for start, count, slots, _ in self.blocks:
            slots.record_stream(stream)
            with profile_scope(f"RTP::attention.dsa.{self.phase}.ingress_pack"):
                source = values[start : start + count]
                if count == self.capacity and source.is_contiguous():
                    # The producer stays live until the collective and owner
                    # write have completed on this stream. No extra wire copy.
                    wire = source
                else:
                    send[:count].copy_(source)
                    if count < self.capacity:
                        send[count:].zero_()
                    wire = send
            with profile_scope(f"RTP::attention.dsa.{self.phase}.ingress_all_gather"):
                all_gather_into(output=gathered, tensor=wire, group=Group.TP)
            with profile_scope(f"RTP::attention.dsa.{self.phase}.ingress_owner_write"):
                writer(gathered, slots)
        self.workspace.release()

    def run_fp8_indexer(self, key, cache_view, kernel_page_size):
        from rtp_llm.models_py.triton_kernels.mla.page_rr import (
            scatter_fp8_indexer_kv_to_cache,
        )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        if key.shape != (self.rows, 128) or key.dtype != torch.bfloat16:
            raise ValueError(
                "FP8 Indexer ingress requires BF16 [local_rows, 128] producer keys"
            )
        self._direct_buffer = None
        stream = torch.cuda.current_stream(key.device)
        stream.wait_event(self.ready)
        self.workspace.reserve(self.shapes)
        send = self.workspace("send_fp8", self.shapes["send_fp8"][0], torch.uint8)
        gathered = (
            send
            if self.shards == 1
            else self.workspace("gather_fp8", self.shapes["gather_fp8"][0], torch.uint8)
        )
        direct_buf = (
            torch.empty(
                (self.total_new_tokens, 132), dtype=torch.uint8, device=key.device
            )
            if self.direct_enabled
            else None
        )
        try:
            for start, count, slots, canonical_dst in self.blocks:
                slots.record_stream(stream)
                if canonical_dst is not None:
                    canonical_dst.record_stream(stream)
                with profile_scope("RTP::attention.dsa.indexer.ingress_fp8_quant"):
                    source = key[start : start + count]
                    if not source.is_contiguous():
                        source = source.contiguous()
                    rtp_llm_ops.indexer_k_quant_and_cache(
                        source,
                        send.view(self.capacity, 1, 132),
                        self.local_slots[:count],
                        128,
                        "ue8m0",
                    )
                    if count < self.capacity:
                        send[count:].zero_()
                if self.shards > 1:
                    with profile_scope(
                        "RTP::attention.dsa.indexer.ingress_fp8_all_gather"
                    ):
                        all_gather_into(output=gathered, tensor=send, group=Group.TP)
                with profile_scope(
                    "RTP::attention.dsa.indexer.ingress_fp8_owner_scatter"
                ):
                    scatter_fp8_indexer_kv_to_cache(
                        gathered,
                        slots,
                        cache_view,
                        kernel_page_size,
                        direct_out=direct_buf,
                        canonical_dst=canonical_dst,
                        total_direct_tokens=self.total_new_tokens,
                    )
        finally:
            self.workspace.release()
        self._direct_buffer = direct_buf

    def run_fp8_sfa(
        self, compressed_kv, k_pe, cache_base, kernel_page_size, scale, *, use_ue8m0=False
    ):
        from rtp_llm.models_py.triton_kernels.mla.page_rr import (
            scatter_fp8_sfa_kv_to_cache,
        )
        from rtp_llm.ops import compute_ops

        if (
            compressed_kv.shape != (self.rows, 512)
            or k_pe.shape != (self.rows, 64)
            or compressed_kv.dtype != torch.bfloat16
            or k_pe.dtype != torch.bfloat16
        ):
            raise ValueError(
                "FP8 SFA ingress requires BF16 [local_rows, 512] and [local_rows, 64]"
            )
        self._direct_buffer = None
        stream = torch.cuda.current_stream(compressed_kv.device)
        stream.wait_event(self.ready)
        cache_u8 = cache_base.view(torch.uint8).view(-1, kernel_page_size, 656)
        self.workspace.reserve(self.shapes)
        send = self.workspace("send_fp8", self.shapes["send_fp8"][0], torch.uint8)
        direct_buf = (
            torch.empty(
                (self.total_new_tokens, 656),
                dtype=torch.uint8,
                device=compressed_kv.device,
            )
            if self.direct_enabled
            else None
        )
        gathered = (
            direct_buf
            if self.zero_copy_sfa_direct
            else (
                send
                if self.shards == 1
                else self.workspace(
                    "gather_fp8", self.shapes["gather_fp8"][0], torch.uint8
                )
            )
        )
        extra = {"use_ue8m0": True} if use_ue8m0 else {}
        try:
            for start, count, slots, canonical_dst in self.blocks:
                slots.record_stream(stream)
                if canonical_dst is not None:
                    canonical_dst.record_stream(stream)
                with profile_scope("RTP::attention.dsa.sfa.ingress_fp8_quant"):
                    compute_ops.concat_and_cache_mla(
                        compressed_kv[start : start + count],
                        k_pe[start : start + count],
                        send.view(self.capacity, 1, 656),
                        self.local_slots[:count],
                        "fp8_ds_mla",
                        scale,
                        **extra,
                    )
                    if count < self.capacity:
                        send[count:].zero_()
                if self.shards > 1:
                    with profile_scope("RTP::attention.dsa.sfa.ingress_fp8_all_gather"):
                        all_gather_into(output=gathered, tensor=send, group=Group.TP)
                elif self.zero_copy_sfa_direct:
                    direct_buf.copy_(send)
                with profile_scope("RTP::attention.dsa.sfa.ingress_fp8_owner_scatter"):
                    scatter_fp8_sfa_kv_to_cache(
                        gathered,
                        slots,
                        cache_u8,
                        direct_out=None if self.zero_copy_sfa_direct else direct_buf,
                        canonical_dst=None
                        if self.zero_copy_sfa_direct
                        else canonical_dst,
                    )
        finally:
            self.workspace.release()
        self._direct_buffer = direct_buf

    def _plan_block_slices(self, descriptor):
        plan = []
        pre_reqs, pre_starts, pre_lens = [], [], []
        has_new = False
        for req, start, length in zip(
            descriptor.request_indices,
            descriptor.prefix_starts,
            descriptor.prefix_lens,
        ):
            p = self.prefixes[req]
            pre_len = max(0, min(start + length, p) - start)
            new_start = self.new_offsets[req] + max(start, p) - p
            new_len = length - pre_len
            if pre_len:
                pre_reqs.append(req)
                pre_starts.append(start)
                pre_lens.append(pre_len)
            if new_len:
                has_new = True
            plan.append((pre_len, new_start, new_len))
        return plan, (tuple(pre_reqs), tuple(pre_starts), tuple(pre_lens)), has_new

    @staticmethod
    def _single_direct_span(plan, total_tokens):
        cursor = None
        for pre_len, new_start, new_len in plan:
            if pre_len:
                return None
            if new_len == 0:
                continue
            if cursor is None:
                first = new_start
                cursor = new_start + new_len
            elif new_start == cursor:
                cursor += new_len
            else:
                return None
        if cursor is None:
            return (0, 0)
        return (first, cursor) if cursor - first == total_tokens else None

    def materialize_indexer_block(
        self,
        block,
        raw_cache,
        block_table,
        cache_adapter,
        *,
        workspace=None,
        allow_reserved_block_zero=False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor = block.descriptor
        total_tokens = descriptor.total_tokens
        direct_k, direct_s = canonical_indexer_views(self._direct_buffer)
        plan, (pre_reqs, pre_starts, pre_lens), has_new = self._plan_block_slices(
            descriptor
        )
        if not pre_lens:
            span = self._single_direct_span(plan, total_tokens)
            if span is not None:
                lo, hi = span
                return direct_k[lo:hi], direct_s[lo:hi]
            k_out = torch.empty(
                (total_tokens, 128), dtype=torch.float8_e4m3fn, device=direct_k.device
            )
            s_out = torch.empty(
                (total_tokens,), dtype=torch.float32, device=direct_s.device
            )
            out_off = 0
            for _, new_start, new_len in plan:
                if new_len:
                    k_out[out_off : out_off + new_len].copy_(
                        direct_k[new_start : new_start + new_len]
                    )
                    s_out[out_off : out_off + new_len].copy_(
                        direct_s[new_start : new_start + new_len]
                    )
                    out_off += new_len
            return k_out, s_out
        pre_desc = cache_adapter.build_prefix_chunk_descriptor(
            pre_reqs, pre_starts, pre_lens, feature_width=132
        )
        pre_raw = cache_adapter.read_prefix_chunk(
            raw_cache,
            block_table,
            pre_desc,
            workspace=workspace,
            indexer_fp8=True,
            allow_reserved_block_zero=allow_reserved_block_zero,
        )
        pre_k, pre_s = canonical_indexer_views(pre_raw)
        if not has_new:
            return pre_k, pre_s
        k_out = torch.empty(
            (total_tokens, 128), dtype=torch.float8_e4m3fn, device=direct_k.device
        )
        s_out = torch.empty(
            (total_tokens,), dtype=torch.float32, device=direct_s.device
        )
        out_off = 0
        pre_off = 0
        for pre_len, new_start, new_len in plan:
            if pre_len:
                k_out[out_off : out_off + pre_len].copy_(
                    pre_k[pre_off : pre_off + pre_len]
                )
                s_out[out_off : out_off + pre_len].copy_(
                    pre_s[pre_off : pre_off + pre_len]
                )
                out_off += pre_len
                pre_off += pre_len
            if new_len:
                k_out[out_off : out_off + new_len].copy_(
                    direct_k[new_start : new_start + new_len]
                )
                s_out[out_off : out_off + new_len].copy_(
                    direct_s[new_start : new_start + new_len]
                )
                out_off += new_len
        return k_out, s_out

    def materialize_sfa_block(
        self,
        block,
        raw_cache,
        block_table,
        cache_adapter,
        *,
        workspace=None,
        allow_reserved_block_zero=False,
    ) -> torch.Tensor:
        descriptor = block.descriptor
        total_tokens = descriptor.total_tokens
        direct = self._direct_buffer
        plan, (pre_reqs, pre_starts, pre_lens), has_new = self._plan_block_slices(
            descriptor
        )
        if not pre_lens:
            span = self._single_direct_span(plan, total_tokens)
            if span is not None:
                lo, hi = span
                return direct[lo:hi]
            out = torch.empty(
                (total_tokens, 656), dtype=torch.uint8, device=direct.device
            )
            out_off = 0
            for _, new_start, new_len in plan:
                if new_len:
                    out[out_off : out_off + new_len].copy_(
                        direct[new_start : new_start + new_len]
                    )
                    out_off += new_len
            return out
        pre_desc = cache_adapter.build_prefix_chunk_descriptor(
            pre_reqs, pre_starts, pre_lens, feature_width=656
        )
        pre_raw = cache_adapter.read_prefix_chunk(
            raw_cache,
            block_table,
            pre_desc,
            workspace=workspace,
            allow_reserved_block_zero=allow_reserved_block_zero,
        )
        if not has_new:
            return pre_raw
        out = torch.empty((total_tokens, 656), dtype=torch.uint8, device=direct.device)
        out_off = 0
        pre_off = 0
        for pre_len, new_start, new_len in plan:
            if pre_len:
                out[out_off : out_off + pre_len].copy_(
                    pre_raw[pre_off : pre_off + pre_len]
                )
                out_off += pre_len
                pre_off += pre_len
            if new_len:
                out[out_off : out_off + new_len].copy_(
                    direct[new_start : new_start + new_len]
                )
                out_off += new_len
        return out
