"""ERNIE-5.5 eager paged decode + multi-token target verify.

Supports ``q_len >= 1`` tokens per request:
  * Normal decode (``is_target_verify=False``): per-request start position is
    ``sequence_lengths[b]``, ``q_len = input_lengths[b]`` (default ``1``).
  * Speculative target verify (``is_target_verify=True``): per-request start
    position is ``prefix_lengths[b]`` (fallback ``sequence_lengths[b]``) and
    ``q_len = input_lengths[b]`` (typically ``gen_num_per_cycle + 1``).

Per layer:
  * ``q_len == 1`` executes the exact single-token path (bitwise identical to
    ``Ernie55Transformer.decode_step``).
  * ``q_len > 1`` runs causal multi-token attention over ``[P, P + q_len)``:
    - H: reads prefix ``swa_kv`` tail and partial ``hca_state`` BEFORE ring
      writes, pools any 128-token compressor block(s) completed across
      ``[P, P + q_len)`` into ``hca_kv``, and persists BOTH ring survivors
      (where allocated — required if rejection sampling accepts ``< q_len``
      tokens before a 128/256 boundary) and the retained ``seq_end`` tail in
      ``swa_kv`` and ``hca_state``.
    - D: writes ``[c_kv | k_pe]`` and rotated indexer keys to ``d_kv`` /
      ``ernie_indexer_kv`` and attends causally with per-query DSA top-k ∪
      sliding window over ``0 .. P + q_len - 1``.
"""

from typing import Any, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs
from rtp_llm.models_py.modules.ernie55.attention import (
    _d_allowed,
    _d_attend,
    _d_decode_masks,
    _d_idx_rope_table,
    _d_index_key,
    _d_index_query,
    _d_index_scores,
    _d_output,
    _d_project,
    _d_rope_table,
    _h_attend,
    _h_comp_reduce,
    _h_comp_state,
    _h_output,
    _h_project,
    _h_rope_table,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    D_KV_TAG,
    HCA_KV_TAG,
    HCA_STATE_TAG,
    INDEXER_KV_TAG,
    INPUTS_TAG,
    SWA_KV_TAG,
    ErniePagedPools,
    _host_long,
    block_tables_for,
)
from rtp_llm.models_py.modules.ernie55.prefill.forward import (
    _call_block_forward_with_attn,
    embed_streams,
    head_hidden,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    pack_d_kv_for_pool,
    unpack_d_kv_for_pool,
)
from rtp_llm.models_py.modules.ernie55.transformer import _run_fused_layers_and_head

Req = Tuple[int, int, int]  # (start row, q_len L, start_pos P)

_FUSED_DECODE_OPS: Optional[Tuple[Any, ...]] = None


def _get_fused_decode_ops() -> Tuple[Any, ...]:
    global _FUSED_DECODE_OPS
    if _FUSED_DECODE_OPS is None:
        from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            build_fused_decode_meta,
            cast_f32_to_bf16_triton,
            clear_d_indexer_step_meta,
            prepare_d_indexer_step_meta,
        )

        _FUSED_DECODE_OPS = (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
            build_fused_decode_meta,
            cast_f32_to_bf16_triton,
            clear_d_indexer_step_meta,
            prepare_d_indexer_step_meta,
        )
    return _FUSED_DECODE_OPS


def _first_host_long(
    primary_val: Optional[torch.Tensor],
    fallback_val: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    val = _host_long(primary_val)
    if val is None and fallback_val is not None:
        val = _host_long(fallback_val)
    return val


def _parse_decode_batch(
    attention_inputs: Any, kv_cache: Any, total_tokens: int
) -> Tuple[List[Req], torch.Tensor]:
    """Decode / target-verify metadata → ``(reqs, flat_positions_cpu)``."""
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        raise RuntimeError(f"{INPUTS_TAG}: PyModelInputs carries no attention inputs")
    if int(total_tokens) == 0:
        return [], torch.zeros(0, dtype=torch.long)
    is_target_verify = bool(attn.is_target_verify)
    if is_target_verify:
        starts = _first_host_long(attn.prefix_lengths, attn.prefix_lengths_device)
        if starts is None:
            starts = _host_long(attn.sequence_lengths)
        if starts is None:
            raise RuntimeError(
                f"{INPUTS_TAG}: target verify without prefix_lengths or sequence_lengths"
            )
        B = int(starts.numel())
        lengths = _first_host_long(attn.input_lengths, attn.input_lengths_device)
        if lengths is None:
            if B > 0 and total_tokens % B == 0:
                lengths = torch.full((B,), total_tokens // B, dtype=torch.long)
            else:
                raise RuntimeError(
                    f"{INPUTS_TAG}: target verify without input_lengths "
                    f"(tokens={total_tokens}, batch={B})"
                )
    else:
        starts = _host_long(attn.sequence_lengths)
        if starts is None:
            raise RuntimeError(f"{INPUTS_TAG}: decode without sequence_lengths")
        B = int(starts.numel())
        # C++ NormalModelInputGatherer keeps each decode stream's original
        # prompt length in ``input_lengths`` and sets ``cu_seqlens`` to zeros
        # when ``context_batch_size == 0``; every normal decode request has
        # ``q_len == 1`` whenever ``total_tokens == B``.
        if B == total_tokens:
            lengths = torch.ones(B, dtype=torch.long)
        else:
            lengths = _first_host_long(attn.input_lengths, attn.input_lengths_device)
            if lengths is None:
                raise RuntimeError(
                    f"{INPUTS_TAG}: multi-token decode without input_lengths "
                    f"(tokens={total_tokens}, batch={B})"
                )
    if int(lengths.numel()) != B:
        raise RuntimeError(
            f"{INPUTS_TAG}: input_lengths {lengths.numel()} != batch {B}"
        )
    if B > 0 and (bool((lengths <= 0).any()) or bool((starts < 0).any())):
        raise RuntimeError(
            f"{INPUTS_TAG}: invalid decode lengths={lengths.tolist()} "
            f"or start_positions={starts.tolist()}"
        )
    cu = torch.zeros(B + 1, dtype=torch.long)
    cu[1:] = torch.cumsum(lengths, 0)
    given_cu = _host_long(attn.cu_seqlens)
    if (
        is_target_verify
        and given_cu is not None
        and int(given_cu.numel()) >= B + 1
        and int(given_cu[B]) > 0
    ):
        if not torch.equal(given_cu[: B + 1], cu):
            raise RuntimeError(
                f"{INPUTS_TAG}: cu_seqlens {given_cu[: B + 1].tolist()} disagree with "
                f"input_lengths {lengths.tolist()}"
            )
    if int(cu[-1]) != int(total_tokens):
        raise RuntimeError(
            f"{INPUTS_TAG}: input_lengths sum {int(cu[-1])} != tokens {total_tokens}"
        )
    if B == int(total_tokens):
        reqs: List[Req] = [(b, 1, int(p)) for b, p in enumerate(starts.tolist())]
        positions = starts
    else:
        reqs = []
        pos_parts: List[torch.Tensor] = []
        cu_list = cu.tolist()
        len_list = lengths.tolist()
        start_list = starts.tolist()
        for b in range(B):
            start_row, L, P = int(cu_list[b]), int(len_list[b]), int(start_list[b])
            reqs.append((start_row, L, P))
            pos_parts.append(torch.arange(P, P + L, dtype=torch.long))
        positions = (
            pos_parts[0]
            if len(pos_parts) == 1
            else (
                torch.cat(pos_parts) if pos_parts else torch.zeros(0, dtype=torch.long)
            )
        )
    try:
        combo_attr = attn.combo_position_ids
    except AttributeError:
        combo_attr = None
    combo = _host_long(combo_attr)
    if combo is not None and not torch.equal(combo, positions):
        raise RuntimeError(
            f"{INPUTS_TAG}: combo_position_ids disagree with start_pos+offset positions"
        )
    return reqs, positions


def h_decode_attention(
    attn,
    x: torch.Tensor,
    positions: torch.Tensor,
    pools: ErniePagedPools,
    layer_id: int,
    reqs: Optional[List[Req]] = None,
    *,
    max_pos: Optional[int] = None,
) -> torch.Tensor:
    """H-layer paged decode / target verify. ``x`` [T, C] (normed); ``positions`` [T] long."""
    T = x.shape[0]
    if T == 0:
        return torch.empty_like(x)
    device = x.device
    block, W = attn.block, attn.window
    if reqs is None:
        reqs = [(b, 1, int(positions[b])) for b in range(T)]
    pos = (
        positions
        if (positions.device == device and positions.dtype == torch.long)
        else positions.to(device=device, dtype=torch.long)
    )
    if max_pos is None:
        max_pos = int(pos.max().item()) + 1 if T > 0 else 1
    freqs_table = _h_rope_table(attn, max_pos, device)
    freqs_row = freqs_table[pos]
    c_q, q_rot, kv_rot = _h_project(attn, x, freqs_row)
    state = _h_comp_state(attn, x, pos) if attn.has_compressor else None
    out = torch.empty(T, attn.heads, attn.head_dim, dtype=torch.float32, device=device)
    for b, (start, L, P) in enumerate(reqs):
        if L == 0:
            continue
        if L == 1:
            p = int(P)
            pb = pos[start : start + 1]
            pools.write(layer_id, SWA_KV_TAG, b, pb, kv_rot[start : start + 1])
            if attn.has_compressor:
                assert state is not None
                pools.write(layer_id, HCA_STATE_TAG, b, pb, state[start : start + 1])
                if (p + 1) % block == 0:
                    j = (p + 1) // block - 1
                    st = pools.read(
                        layer_id,
                        HCA_STATE_TAG,
                        b,
                        torch.arange(
                            p - block + 1, p + 1, device=device, dtype=torch.long
                        ),
                    )
                    starts = torch.full(
                        (1,), j * block, device=device, dtype=torch.long
                    )
                    row = _h_comp_reduce(
                        attn, st.unsqueeze(0), starts, freqs_table, x.dtype
                    )
                    pools.write(layer_id, HCA_KV_TAG, b, starts, row)
            lo = max(0, p - W + 1)
            keys = pools.read(
                layer_id,
                SWA_KV_TAG,
                b,
                torch.arange(lo, p + 1, device=device, dtype=torch.long),
            ).to(kv_rot.dtype)
            if attn.has_compressor:
                n_done = (p + 1) // block
                if n_done:
                    blk = pools.read(
                        layer_id,
                        HCA_KV_TAG,
                        b,
                        torch.arange(n_done, device=device, dtype=torch.long) * block,
                    )
                    keys = torch.cat([keys, blk.to(kv_rot.dtype)], dim=0)
            out[start : start + 1] = _h_attend(
                attn,
                q_rot[start : start + 1],
                keys,
                None,
                freqs_row[start : start + 1],
            )
            continue

        rows = slice(start, start + L)
        seq_end = P + L
        new_pos = pos[rows]
        ar = lambda lo, hi: torch.arange(lo, hi, device=device, dtype=torch.long)
        # 1) Read prefix-owned ring entries BEFORE writing verify positions.
        n_tail = min(P, W - 1)
        tail_kv = pools.read(layer_id, SWA_KV_TAG, b, ar(P - n_tail, P))
        # 2) Compressor: pool every 128-token block completed inside [P, P + L).
        j1 = 0
        if attn.has_compressor:
            assert state is not None
            n_part = P % block
            part_state = pools.read(layer_id, HCA_STATE_TAG, b, ar(P - n_part, P))
            j0, j1 = P // block, seq_end // block
            if j1 > j0:
                nb = j1 - j0
                st = torch.cat([part_state, state[rows]], dim=0)[: nb * block]
                starts = ar(j0, j1) * block
                new_blocks = _h_comp_reduce(
                    attn, st.view(nb, block, -1), starts, freqs_table, x.dtype
                )
                pools.write(layer_id, HCA_KV_TAG, b, starts, new_blocks)
        # 3) Speculative-rollback-safe ring writes: persist ring survivors
        #    where allocated (needed if rejection sampling accepts < L tokens
        #    before a 128/256 boundary) plus the retained tail for seq_end.
        kv_new = kv_rot[rows]
        swa_need = pools.retained(SWA_KV_TAG, new_pos, seq_end, W, block)
        swa_opt = (
            pools.ring_survivors(SWA_KV_TAG, new_pos, seq_end)
            & ~swa_need
            & pools.allocated(SWA_KV_TAG, b, new_pos)
        )
        pools.write(layer_id, SWA_KV_TAG, b, new_pos[swa_opt], kv_new[swa_opt])
        pools.write(layer_id, SWA_KV_TAG, b, new_pos[swa_need], kv_new[swa_need])

        if attn.has_compressor:
            assert state is not None
            st_new = state[rows]
            st_need = pools.retained(HCA_STATE_TAG, new_pos, seq_end, W, block)
            st_opt = (
                pools.ring_survivors(HCA_STATE_TAG, new_pos, seq_end)
                & ~st_need
                & pools.allocated(HCA_STATE_TAG, b, new_pos)
            )
            pools.write(layer_id, HCA_STATE_TAG, b, new_pos[st_opt], st_new[st_opt])
            pools.write(layer_id, HCA_STATE_TAG, b, new_pos[st_need], st_new[st_need])
        # 4) Causal attention over [window tail | new tokens | completed blocks].
        tok_keys = torch.cat([tail_kv.to(kv_rot.dtype), kv_new], dim=0)
        tok_pos = ar(P - n_tail, seq_end)
        qp = new_pos.view(L, 1)
        tok_ok = (qp - tok_pos.view(1, -1) < W) & (tok_pos.view(1, -1) <= qp)
        if j1 > 0:
            blk_keys = pools.read(layer_id, HCA_KV_TAG, b, ar(0, j1) * block)
            keys = torch.cat([tok_keys, blk_keys.to(kv_rot.dtype)], dim=0)
            blk_ok = ar(0, j1).view(1, -1) < ((qp + 1) // block)
            allowed = torch.cat([tok_ok, blk_ok], dim=1)
        else:
            keys, allowed = tok_keys, tok_ok
        out[rows] = _h_attend(attn, q_rot[rows], keys, allowed, freqs_row[rows])
    return _h_output(attn, out, c_q, x.dtype)


def d_decode_attention(
    attn,
    x: torch.Tensor,
    positions: torch.Tensor,
    pools: ErniePagedPools,
    layer_id: int,
    reqs: Optional[List[Req]] = None,
    *,
    max_pos: Optional[int] = None,
) -> torch.Tensor:
    """D-layer paged decode / target verify. ``x`` [T, C] (normed); ``positions`` [T] long."""
    T = x.shape[0]
    if T == 0:
        return torch.empty_like(x)
    device = x.device
    W = attn.window
    if reqs is None:
        reqs = [(b, 1, int(positions[b])) for b in range(T)]
    pos = (
        positions
        if (positions.device == device and positions.dtype == torch.long)
        else positions.to(device=device, dtype=torch.long)
    )
    if max_pos is None:
        max_pos = int(pos.max().item()) + 1 if T > 0 else 1
    freqs_row = _d_rope_table(attn, max_pos, device)[pos]
    idx_freqs_row = _d_idx_rope_table(attn, max_pos, device)[pos]
    c_q, q_abs, latent = _d_project(attn, x, freqs_row)
    q_idx_rot, w = _d_index_query(attn, x, c_q, idx_freqs_row)
    k_idx_rot = _d_index_key(attn, x, idx_freqs_row)
    latent_out = torch.empty(
        attn.heads, T, attn.c_kv, dtype=torch.float32, device=device
    )
    for b, (start, L, P) in enumerate(reqs):
        if L == 0:
            continue
        if L == 1:
            p = int(P)
            pb = pos[start : start + 1]
            kv_rows = latent[start : start + 1]
            kv_rows, is_nvfp4_d = pack_d_kv_for_pool(
                pools.view(layer_id, D_KV_TAG), kv_rows
            )
            pools.write(layer_id, D_KV_TAG, b, pb, kv_rows)
            pools.write(layer_id, INDEXER_KV_TAG, b, pb, k_idx_rot[start : start + 1])
            all_pos = torch.arange(p + 1, device=device, dtype=torch.long)
            keys = unpack_d_kv_for_pool(
                pools.read(layer_id, D_KV_TAG, b, all_pos), is_nvfp4_d
            )
            idx_keys = pools.read(layer_id, INDEXER_KV_TAG, b, all_pos)
            scores = _d_index_scores(
                attn, q_idx_rot[start : start + 1], w[start : start + 1], idx_keys
            )
            remote_ok, window_ok = _d_decode_masks(attn, p, p + 1, device)
            allowed = _d_allowed(attn, scores, remote_ok, window_ok)
            latent_out[:, start : start + 1] = _d_attend(
                attn, q_abs[start : start + 1], keys, allowed
            )
            continue

        rows = slice(start, start + L)
        new_pos = pos[rows]
        kv_rows = latent[rows]
        kv_rows, is_nvfp4_d = pack_d_kv_for_pool(
            pools.view(layer_id, D_KV_TAG), kv_rows
        )
        pools.write(layer_id, D_KV_TAG, b, new_pos, kv_rows)
        pools.write(layer_id, INDEXER_KV_TAG, b, new_pos, k_idx_rot[rows])
        all_pos = torch.arange(0, P + L, device=device, dtype=torch.long)
        keys = unpack_d_kv_for_pool(
            pools.read(layer_id, D_KV_TAG, b, all_pos), is_nvfp4_d
        )
        idx_keys = pools.read(layer_id, INDEXER_KV_TAG, b, all_pos)
        scores = _d_index_scores(attn, q_idx_rot[rows], w[rows], idx_keys)
        qp = new_pos.view(L, 1)
        kp = all_pos.view(1, -1)
        remote_ok = kp <= qp - W
        window_ok = (kp <= qp) & (kp > qp - W)
        allowed = _d_allowed(attn, scores, remote_ok, window_ok)
        latent_out[:, rows] = _d_attend(attn, q_abs[rows], keys, allowed)
    return _d_output(attn, latent_out, c_q, x.dtype)


def forward_decode(
    model,
    kv_cache: Any,
    input_ids: torch.Tensor,
    attention_inputs: Any,
    prepare_streams_fn: Any = None,
    return_pre_hc: bool = False,
    *,
    fmha_impl: Any = None,
    aux_hidden_buf: Optional[torch.Tensor] = None,
    moe_plan: Optional[Tuple[int, bool, Optional[Tuple[int, ...]]]] = None,
):
    """Paged decode / target verify (``q_len >= 1`` per request) → final-norm
    hidden ``[T, dim]`` (or ``(hidden, pre_hc)`` when ``return_pre_hc=True``)."""
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
        synchronized_moe_chunk_plan,
    )

    device = model.embed.device
    peer_prefill = bool(fmha_impl is None and moe_plan is not None and moe_plan[1])
    is_moe_decode = not peer_prefill
    use_fused = (
        bool(model.use_fused)
        and model.embed.is_cuda
        and model.embed.dtype == torch.bfloat16
    )
    if use_fused:
        (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
            build_fused_decode_meta,
            cast_f32_to_bf16_triton,
            clear_d_indexer_step_meta,
            prepare_d_indexer_step_meta,
        ) = _get_fused_decode_ops()[-6:]

        ids = (
            input_ids
            if (input_ids.ndim == 1 and input_ids.is_contiguous())
            else input_ids.reshape(-1)
        )
        if not ids.is_cuda:
            ids = ids.to(device=device, non_blocking=True)
        T = int(ids.numel())
        is_cg = fmha_impl is not None
        meta = (
            fmha_impl.meta
            if is_cg
            else build_fused_decode_meta(
                model.args, kv_cache, attention_inputs, T, device
            )
        )

        if prepare_streams_fn is not None:
            h = prepare_streams_fn(ids, meta.positions_i32)
        else:
            h = model.embed_streams_forward(ids)

        try:
            begin_fn = model.begin_dp_ep_step
            end_fn = model.end_dp_ep_step
        except AttributeError:
            begin_fn = None
            end_fn = None
        if begin_fn is not None:
            if is_cg:
                try:
                    raw_gbs = model.max_generate_batch_size
                except AttributeError:
                    raw_gbs = None
                if not raw_gbs:
                    try:
                        raw_gbs = fmha_impl.config.max_generate_batch_size
                    except AttributeError:
                        raw_gbs = None
                max_gbs = int(raw_gbs or fmha_impl.config.max_batch_size)
                cg_q_len = int(fmha_impl.config.q_len)
                fixed_pad = max_gbs * cg_q_len
                try:
                    record_pad = model.record_cg_decode_fixed_pad
                except AttributeError:
                    record_pad = None
                if record_pad is not None:
                    record_pad(cg_q_len, fixed_pad)
            else:
                # Eager fallback must pass fixed_pad_tokens=None so all DP ranks
                # converge identically on _sync_dynamic_pad_tokens (even with idle T=0 or mixed q_len).
                fixed_pad = None
            begin_fn(T, is_cuda_graph=is_cg, fixed_pad_tokens=fixed_pad)
        split_fn = None
        if (
            len(model.layers) >= 12
            and h.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            try:
                from rtp_llm.models_py.distributed.all_reduce import (
                    maybe_split_cuda_graph_after_layer,
                )

                split_fn = maybe_split_cuda_graph_after_layer
            except ImportError:
                split_fn = None

        def _cleanup_decode():
            clear_d_indexer_step_meta(meta)
            if end_fn is not None:
                end_fn()

        def _decode_loop_cm(layers):
            if not peer_prefill:
                import contextlib

                return contextlib.nullcontext()
            assert moe_plan is not None
            return synchronized_moe_chunk_plan(
                layers,
                T,
                device,
                is_decode_forward=False,
                synchronized_tokens=int(moe_plan[0]),
                synchronized_rank_counts=moe_plan[2],
            )

        return _run_fused_layers_and_head(
            model,
            h,
            kv_cache,
            meta,
            is_decode=is_moe_decode,
            return_pre_hc=return_pre_hc,
            aux_hidden_buf=aux_hidden_buf,
            ernie_mhc_head_rmsnorm=ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope=mhc_aux_capture_scope,
            cast_f32_to_bf16_triton=cast_f32_to_bf16_triton,
            loop_cm_fn=_decode_loop_cm if peer_prefill else None,
            enter_fn=lambda _l, _n, _h: prepare_d_indexer_step_meta(
                meta, kv_cache, model.args
            ),
            cleanup_fn=_cleanup_decode,
            post_layer_fn=split_fn,
        )

    ids_flat = (
        input_ids
        if (input_ids.ndim == 1 and input_ids.is_contiguous())
        else input_ids.reshape(-1)
    )
    input_ids = (
        ids_flat
        if (ids_flat.device == device and ids_flat.dtype == torch.long)
        else ids_flat.to(device=device, dtype=torch.long)
    )
    T = int(input_ids.numel())
    reqs, positions = _parse_decode_batch(attention_inputs, kv_cache, T)
    attn_primary = primary_attention_inputs(attention_inputs, kv_cache)
    is_s_padded = bool(attn_primary.is_s_padded) if attn_primary is not None else False
    pools = ErniePagedPools(
        kv_cache,
        block_tables_for(kv_cache, attention_inputs),
        model.args,
        kv_dtype=model.embed.dtype,
        is_s_padded=is_s_padded,
    )
    pos = (
        positions
        if (positions.device == device and positions.dtype == torch.long)
        else positions.to(device=device, dtype=torch.long)
    )
    eager_max_pos = max((P + max(L, 1) for _, L, P in reqs), default=1)
    h = (
        prepare_streams_fn(input_ids, pos)
        if prepare_streams_fn is not None
        else embed_streams(model, input_ids)
    )
    model.begin_dp_ep_step(T, is_cuda_graph=False, fixed_pad_tokens=None)
    try:
        if peer_prefill:
            assert moe_plan is not None
            loop_cm = synchronized_moe_chunk_plan(
                model.layers,
                T,
                device,
                is_decode_forward=False,
                synchronized_tokens=int(moe_plan[0]),
                synchronized_rank_counts=moe_plan[2],
            )
        else:
            import contextlib

            loop_cm = contextlib.nullcontext()
        with loop_cm:
            for layer_id, layer in enumerate(model.layers):
                if layer.is_h:
                    fn = lambda normed, _l=layer, _lid=layer_id: h_decode_attention(
                        _l.attn, normed, pos, pools, _lid, reqs=reqs, max_pos=eager_max_pos
                    )
                else:
                    fn = lambda normed, _l=layer, _lid=layer_id: d_decode_attention(
                        _l.attn, normed, pos, pools, _lid, reqs=reqs, max_pos=eager_max_pos
                    )
                h = _call_block_forward_with_attn(
                    layer, h, fn, is_decode=is_moe_decode
                )
                if aux_hidden_buf is not None:
                    model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
    finally:
        model.end_dp_ep_step()
    pre_hc = h.to(model.embed.dtype).contiguous() if return_pre_hc else None
    hidden = head_hidden(model, h)
    return (hidden, pre_hc) if return_pre_hc else hidden
