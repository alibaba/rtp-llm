"""Instance-owned Graph for PPU Decode and fixed-width MTP metadata."""

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _ku
from rtp_llm.models_py.modules.dsv4.fp8.decode import decode_fmha_impl as _df
from rtp_llm.models_py.modules.dsv4.ppu.metadata.ppu_metadata_update import (
    update_decode_metadata_in_place_ppu,
)


def _tid(t):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


class PpuDecodeMetadataGraph(_df.DSv4DecodeFmhaImplFP8):
    """Replay existing metadata arithmetic from framework-owned block tables."""

    def __init__(
        self,
        config,
        device,
        attn_inputs,
        *,
        fused_state_slots=False,
        shared_rope_tables=(),
        mask_inactive=False,
    ):
        dev, ql, mbs = torch.device(device), config.q_len, config.max_batch_size
        if (
            dev.type != "cuda"
            or ql not in (1, 2, 3, 4)
            or not 0 < mbs <= 128
            or not config.paged_pool_specs
        ):
            raise ValueError(
                "PPU metadata Graph requires paged PPU Decode q_len=1/2/3/4"
            )
        super().__init__(config, dev, attn_inputs)
        m, rows = self.metadata, mbs * ql
        m.active_token_mask = self._metadata_graph = self._source_tables = None
        self._source_identity = self._capture_stream = self._state_slot_updater = None
        self._positions = torch.empty_like(m.start_pos)
        if mask_inactive:
            if _ku.SWA_KV not in config.paged_pool_specs:
                raise ValueError("Inactive MoE masking requires a paged SWA pool")
            m.active_token_mask = torch.ones(rows, dtype=torch.bool, device=dev)
        if fused_state_slots:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_decode_state_slots import (
                update_compressor_state_slots,
            )

            self._state_slot_updater = update_compressor_state_slots
        self._rope_sources, m.rope_freqs_by_source, self._rope_identity = {}, {}, {}
        for t in shared_rope_tables:
            ok = (
                torch.is_tensor(t)
                and t.device == self._positions.device
                and t.dtype == torch.complex64
                and t.ndim == 2
                and t.shape[0] >= config.max_seq_len
                and t.shape[1] > 0
            )
            if not ok:
                raise ValueError("Shared RoPE requires full complex64 device tables")
            k, buf = id(t), torch.empty(
                (rows, t.shape[1]), dtype=t.dtype, device=t.device
            )
            self._rope_sources[k], m.rope_freqs_by_source[k] = t, buf
            self._rope_identity[k] = (_tid(t), _tid(buf))
        with torch.inference_mode():
            self._update_rope()

    def _update_rope(self):
        m = self.metadata
        for k, tbl in self._rope_sources.items():
            torch.index_select(
                tbl, 0, m.position_ids_long, out=m.rope_freqs_by_source[k]
            )

    def _validate_inputs(self, attn_inputs):
        rows, srcs = self.metadata.rope_freqs_by_source, self._rope_sources
        if set(rows) != set(srcs) or any(
            (_tid(t), _tid(rows[k])) != self._rope_identity[k] for k, t in srcs.items()
        ):
            raise ValueError("Shared RoPE table or output storage changed")
        p = _ku.primary_attention_inputs(attn_inputs)
        if p is None:
            raise ValueError("PPU metadata Graph requires attention inputs")
        if self.config.q_len == 1 and (p.is_target_verify or p.is_prefill):
            raise ValueError("Single-token metadata Graph requires Decode inputs")
        up = p.is_target_verify or (p.is_prefill and self.config.q_len > 1)
        if up:
            attr, pos, dpos = (
                "prefix_lengths_device",
                p.prefix_lengths,
                p.prefix_lengths_device,
            )
        else:
            attr, pos, dpos = (
                "sequence_lengths_plus_1_device",
                p.sequence_lengths,
                p.sequence_lengths_plus_1_device,
            )
        if dpos is not None and dpos.numel():
            if not dpos.is_cuda:
                raise ValueError(f"{attr} must be on device")
            pos = dpos if up else dpos - 1
        batch, dev = self.config.max_batch_size, self._positions.device
        if (
            pos.shape != (batch,)
            or pos.dtype != torch.int32
            or not pos.is_contiguous()
            or (pos.is_cuda and pos.device != dev)
        ):
            raise ValueError("Decode positions must match the captured int32 batch")
        tbls = self._extract_paged_block_tables(attn_inputs)
        if tbls is None or set(tbls) != set(self._paged_entries_per_block):
            raise ValueError("PPU metadata Graph requires every configured cache tag")
        if any(
            t.ndim != 2
            or t.shape[0] < batch
            or t.shape[1] == 0
            or t.dtype != torch.int32
            or t.device != dev
            for t in tbls.values()
        ):
            raise ValueError("Cache tables must be int32 device matrices for the batch")
        ident = {tag: _tid(t) for tag, t in tbls.items()}
        if self._source_identity is not None and ident != self._source_identity:
            raise ValueError(
                "Framework cache table storage changed after metadata capture"
            )
        return pos, tbls, ident

    def _update(self):
        update_decode_metadata_in_place_ppu(
            self.metadata,
            self._positions,
            forbid_realloc=True,
            paged_block_tables=self._source_tables,
            paged_pool_entries_per_block=self._paged_entries_per_block,
            paged_pool_tokens_per_block=self._paged_tokens_per_block,
            compressor_state_slot_updater=self._state_slot_updater,
        )
        self._update_rope()
        if self.metadata.active_token_mask is not None:
            b, w = self.config.max_batch_size, self.config.q_len
            act = (self._source_tables[_ku.SWA_KV][:b] > 0).any(dim=1)[:, None]
            self.metadata.active_token_mask.view(b, w).copy_(act.expand(b, w))

    def prepare_cuda_graph(self, attn_inputs):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Metadata preparation must precede model Graph replay")
        pos, tbls, ident = self._validate_inputs(attn_inputs)
        dev = self._positions.device
        with torch.inference_mode(), torch.cuda.device(dev):
            self._positions.copy_(pos, non_blocking=True)
            if self._metadata_graph is None:
                self._source_tables, self._source_identity = tbls, ident
                cur, stream = torch.cuda.current_stream(dev), torch.cuda.Stream(
                    device=dev
                )
                stream.wait_stream(cur)
                try:
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._update()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=stream, capture_error_mode="thread_local"
                    ):
                        self._update()
                finally:
                    cur.wait_stream(stream)
                self._capture_stream, self._metadata_graph = stream, graph
            self._metadata_graph.replay()
