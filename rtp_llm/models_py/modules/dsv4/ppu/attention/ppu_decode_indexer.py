"""Prepare FP4 Indexer inputs on model-owned PPU streams."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import quantize_q


def prepare_decode_indexer_overlap(
    indexer, x, qr, start_pos, position_ids, metadata, q_producer_stream, streams
):
    """Overlap compressor, weights and Q, joining before the caller scores K."""
    ix, dev = indexer, x.device
    cur, qs, ws = torch.cuda.current_stream(dev), streams["q"], streams["weights"]
    all_s = (cur, q_producer_stream, qs, ws)
    if any(s.device != dev for s in all_s):
        raise ValueError("Indexer streams must belong to the input device")
    if len({s.cuda_stream for s in all_s}) != 4:
        raise ValueError("Indexer requires distinct producer and preparation streams")
    cap, bsz = torch.cuda.is_current_stream_capturing(), x.shape[0]
    try:
        for s in (qs, ws):
            s.wait_stream(cur)
            if not cap:
                x.record_stream(s)
                metadata.positions.record_stream(s)
        if not cap:
            qr.record_stream(qs)
        ix.compressor.forward_decode_vectorized(
            x, start_pos, meta=metadata, position_ids=position_ids
        )
        with torch.cuda.stream(ws):
            weights = F.linear(x.reshape(bsz, -1), ix.weights_proj)
        with torch.cuda.stream(qs):
            qs.wait_stream(q_producer_stream)
            qs.wait_stream(ws)
            if not cap:
                weights.record_stream(qs)
            q = ix._compute_indexer_q(qr, None, apply_rope=False)
            q = q.reshape(bsz, ix.n_heads, 128).contiguous()
            freqs = torch.view_as_real(ix.freqs_cis).flatten(-2)
            q, scales, weights = quantize_q(
                q, weights, ix.weight_scale, freqs, metadata.positions
            )
    finally:
        cur.wait_stream(qs)
        cur.wait_stream(ws)
    if not cap:
        for t in (q, scales, weights):
            t.record_stream(cur)
    return q, scales, weights
