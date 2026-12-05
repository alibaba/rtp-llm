"""Token-Owning-Page 16-slot ring oracle for eager PLE prefill and reuse.

This checks page orchestration against bulk prefill without sharing production
page-resolution helpers.
"""

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    PLE_CONV_RING_SIZE,
    PLE_STATE_TAG,
)


def _apply_ple(self, layer_idx, hyper_states, engram_windows, attention_inputs):
    ple = self.ple_layers[str(layer_idx)]
    state_inputs = attention_inputs[PLE_STATE_TAG]
    assert state_inputs.is_prefill and not state_inputs.is_target_verify
    assert not state_inputs.is_cuda_graph
    state_cache = self.kv_cache.get_layer_cache(layer_idx, PLE_STATE_TAG)
    page_size = state_cache.seq_size_per_block
    state_len = ple.short_conv_state_len
    state_pool = state_cache.kv_cache_base.view(torch.bfloat16).reshape(
        -1, PLE_CONV_RING_SIZE, ple.hc_hidden_size
    )
    state_table = state_inputs.kv_cache_block_id_device.tolist()
    lengths = state_inputs.input_lengths.tolist()
    prefixes = state_inputs.prefix_lengths.tolist() or [0] * len(lengths)
    result = torch.empty_like(hyper_states)
    offset = 0
    with ple.ple_embedding.lookup_context(False):
        for request, (length, prefix) in enumerate(zip(lengths, prefixes)):
            assert length > 0 and prefix >= 0
            if prefix > 0:
                state = hyper_states.new_zeros((1, state_len, ple.hc_hidden_size))
                for slot_k in range(state_len):
                    pos = prefix - state_len + slot_k
                    if pos < 0:
                        continue
                    page = pos // page_size
                    block = state_table[request][page]
                    if block > 0:
                        state[0, slot_k] = state_pool[
                            block, pos & (PLE_CONV_RING_SIZE - 1)
                        ]
            else:
                state = None
            req_hyper = hyper_states[offset : offset + length].unsqueeze(0)
            req_win = engram_windows[offset : offset + length]
            out, normed = ple.prefill_ring(
                req_hyper,
                req_win,
                page_size,
                conv_buffer=state,
                add_residual=True,
            )
            result[offset : offset + length] = out[0]
            normed_2d = normed[0]
            p_first = prefix // page_size
            p_last = (prefix + length - 1) // page_size
            for page in range(p_first, p_last + 1):
                block = state_table[request][page]
                if block <= 0:
                    continue
                seg_start = max(prefix, page * page_size)
                seg_end = min(prefix + length - 1, (page + 1) * page_size - 1)
                tail_start = max(seg_start, seg_end - state_len + 1)
                for pos in range(tail_start, seg_end + 1):
                    state_pool[block, pos & (PLE_CONV_RING_SIZE - 1)] = normed_2d[
                        pos - prefix
                    ]
            offset += length
    return result
