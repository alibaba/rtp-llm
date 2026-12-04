"""PPU graph metadata update with a replaceable state-slot kernel."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import decode_attn_metadata as _dm

_update_compressor_state_slot_mappings = _dm._update_compressor_state_slot_mappings


def update_decode_metadata_in_place_ppu(
    meta: _dm.DSv4DecodeAttnMetadataFP8,
    attention_inputs: Any,
    *,
    forbid_realloc: bool = False,
    paged_block_tables: Optional[Dict[str, torch.Tensor]] = None,
    paged_pool_entries_per_block: Optional[Dict[str, int]] = None,
    paged_pool_tokens_per_block: Optional[Dict[str, int]] = None,
    capture_full_width_lengths: bool = False,
    compressor_state_slot_updater=None,
) -> None:
    """Recompute every metadata buffer IN PLACE for new attention inputs."""
    m, q_len, win = meta, meta.q_len_per_req, meta.window_size
    dev = m.start_pos.device
    sp = _dm._build_start_pos_from_attention_inputs(
        attention_inputs, dev, m.max_seq_len, q_len
    )
    bs, epb = int(sp.shape[0]), paged_pool_entries_per_block
    tpb = paged_pool_tokens_per_block
    T = bs * q_len
    pids = _dm._build_position_ids_2d(sp, q_len, dev).reshape(-1).contiguous()
    if epb and tpb is None:
        raise ValueError("paged_pool_tokens_per_block is required for paged pools")
    snap = _dm._dm._snapshot_ptrs(m) if forbid_realloc else None

    m.position_ids[:T].copy_(pids)
    if m.position_ids_long is not None:
        m.position_ids_long[:T].copy_(pids.to(torch.long))
    if m.decode_seq_start_per_req is not None:
        m.decode_seq_start_per_req[:bs].copy_(sp)
    m.topk_buffer_compressed[:bs].fill_(-1)

    _fm = None
    if sp.is_cuda:
        from rtp_llm.models_py.modules.dsv4.fp8.decode import (
            _fused_prepare_meta_triton as _fm,
        )

        _fm.fused_update_decode_meta_pure(m, sp, m.max_seq_len)
        _dm._update_topk_lengths_in_place(
            m, sp, bs, full_width=capture_full_width_lengths
        )
    else:
        _dm._fill_meta_cpu(m, sp, bs, capture_full_width_lengths)

    if paged_block_tables and epb:
        tpb = _dm._resolve_paged_pool_tokens_per_block(
            epb, tpb or m.paged_pool_tokens_per_block
        )
        m.paged_pool_tokens_per_block = dict(tpb)
        for at, src in paged_block_tables.items():
            dst = m.pool_block_tables[at] if at in m.pool_block_tables else None
            if dst is not None:
                nr, nc = min(src.shape[0], dst.shape[0]), min(
                    src.shape[1], dst.shape[1]
                )
                dst[bs:].zero_()
                dst[:nr, :nc].copy_(src[:nr, :nc])
                if nc < dst.shape[1]:
                    dst[:nr, nc:].zero_()

        if sp.is_cuda:
            assert _fm is not None
            _fm.fused_phase2b_pool_slot_mapping(m, sp, bs, epb, tpb)
        else:
            c0 = (
                m.pool_block_tables,
                epb,
                _dm._build_position_ids_2d(sp, q_len, dev),
                win,
            )
            c1 = (
                lambda r: r in m.slot_mapping_compressed,
                bs,
                tpb,
                _dm._compressed_domain_tokens_per_block,
            )
            for at, mapped in _dm._dm.compute_paged_write_slots(*c0, *c1).items():
                m.pool_write_slot_mappings[at][:T].copy_(mapped)
        (compressor_state_slot_updater or _update_compressor_state_slot_mappings)(
            m, bs, epb
        )
        _dm._translate_global(m, epb, tpb, bs, T)

    m.batch_size, m.total_tokens = bs, T
    _dm._dm._verify_no_realloc(m, snap)
