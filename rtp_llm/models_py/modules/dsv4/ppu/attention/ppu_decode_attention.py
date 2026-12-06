"""Decode preparation on model-owned streams with unchanged math and pools."""

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.compute_qkv import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import CSA_KV, HCA_KV, SWA_KV
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode import compute_qkv as _cq
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode import output_proj as _op
from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import PpuFp8Linear


def decode_attention_overlap(attn, x, metadata, streams, *, input_quantized=None):
    """Fork independent preparation, joining before any attention pool read."""
    bsz, q_len, _ = x.shape
    if q_len not in (1, 2, 3, 4):
        raise ValueError("PPU Decode overlap requires 1/2/3/4 tokens per request")
    m, a, t = metadata, attn, bsz * q_len
    sp, pids = m.start_pos[:bsz], m.position_ids[:t]
    a._ensure_freqs_cis_bound()
    sf = m.rope_freqs_by_source
    if sf:
        try:
            freqs = sf[id(a.freqs_cis)][:t]
        except KeyError as err:
            raise RuntimeError(
                "Decode RoPE source changed; rebuild metadata Graph"
            ) from err
    else:
        freqs = _cq.decode_select_freqs(a, pids)
    cur, cap = (
        torch.cuda.current_stream(x.device),
        torch.cuda.is_current_stream_capturing(),
    )
    active = [streams["kv"]]
    if a.compress_ratio:
        active.append(streams["compressor"])
    if a.indexer is not None:
        active.append(streams["indexer"])
    for s in active:
        s.wait_stream(cur)
        if not cap:
            for ten in (x, freqs, sp, pids):
                ten.record_stream(s)
    try:
        qr = kv = qq = None
        swa_done, proj = False, a._decode_qkv_projection
        if proj is not None:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_qkv_norm import (
                normalize_decode_qkv,
            )

            raw = (
                proj(x)
                if input_quantized is None
                else proj.forward_quantized(*input_quantized).view(bsz, q_len, 1536)
            )
            wb = a.wq_b
            fuse = (
                a._fuse_qkv_quant
                and type(wb) is PpuFp8Linear
                and wb.quantization == "v2_column"
            )
            sc = a._pool_view_3d_fp8(SWA_KV) if fuse else None
            wsm = m.pool_write_slot_mappings
            ss = wsm[SWA_KV] if (fuse and SWA_KV in wsm) else None
            swa_done = sc is not None and ss is not None and ss.numel() > 0
            kw = dict(quantize_q=True, swa_cache=sc, slot_mapping=ss) if fuse else {}
            res = normalize_decode_qkv(raw, a.q_norm, a.kv_norm, freqs, a.eps, **kw)
            qr, kv = res[0], res[1]
            if fuse:
                qq = res[2]
            streams["kv"].wait_stream(cur)
            if not cap:
                kv.record_stream(streams["kv"])
        with torch.cuda.stream(streams["kv"]):
            if kv is None:
                kv = _cq.decode_compute_kv(a, x, freqs)
            if not swa_done:
                a._decode_write_swa_fp8(kv, bsz, q_len, m)
        if a.compress_ratio:
            with torch.cuda.stream(streams["compressor"]):
                a._decode_update_compressor(x, bsz, q_len, sp, pids, m)
        if qr is None:
            qr = _cq.decode_compute_q_a(a, x)
        if a.indexer is not None:
            kw = {}
            if a._decode_indexer_streams is None or q_len > 1:
                streams["indexer"].wait_stream(cur)
            else:
                kw["q_producer_stream"] = cur
            if not cap:
                qr.record_stream(streams["indexer"])
            with torch.cuda.stream(streams["indexer"]):
                a._decode_update_indexer(x, qr, bsz, q_len, sp, pids, m, **kw)
        if qq is None:
            q = _cq.decode_compute_q_b(a, qr, freqs)
        else:
            q = a.wq_b.forward_quantized(*qq).view(bsz, q_len, a.n_heads, a.head_dim)
            q = fused_rmsnorm_rope(q, None, freqs, a.rope_head_dim, eps=a.eps)
    finally:
        for s in active:
            cur.wait_stream(s)

    r = a.compress_ratio
    if r == 0:
        out = a._forward_decode_swa_only(q, bsz, q_len, m)
    elif r in (4, 128):
        csa = r == 4
        idx = (
            m.topk_buffer_compressed[:bsz]
            if csa
            else m.topk_total_by_ratio[128][:bsz, :, a.window_size :]
        )
        out = a._forward_decode_compressed(
            q, idx, bsz, q_len, m, cmp_attn_type=CSA_KV if csa else HCA_KV
        )
    else:
        raise ValueError("Unsupported PPU Decode compression ratio")
    return _op.decode_output_proj(a, out, freqs, bsz, q_len)
