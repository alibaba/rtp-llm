"""Hy4-flash text transformer (oracle form): embed → iHC streams → blocks →
hc_head collapse → final norm (reference HYV4FlashTextModel.forward,
modular:1000-1092).

The lm_head stays in the C++ engine (``PyWrappedModel::forwardPostLayers``),
matching the dsv4 family contract.

Module-TP (P3): the embedding table is hidden-sliced (sp_neg1) and the
lookup goes through the TP all_gather (``embed_tokens`` /
``tp_gather_hidden``); the iHC stream math, block loop, hc collapse and
final norm are rank-replicated and need no collectives (the per-block
attention/MoE allreduces run inside their modules and keep every rank's
hidden identical, which is also what the replicated MoE router requires).
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash import dfly_kernels, hc_pre_kernel
from rtp_llm.models_py.modules.hy4flash._utils import prewarm_overlap_stream_state
from rtp_llm.models_py.modules.hy4flash.attention import OracleKVCache
from rtp_llm.models_py.modules.hy4flash.block import Hy4DecoderBlock
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.utils.model_weight import W


def build_ngram_tokens(
    input_ids: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    pad_id: int,
    max_ngram: int,
) -> torch.Tensor:
    """Stack the token at each position with the previous max_ngram-1 tokens
    (reference HYV4FlashTextModel.build_ngram_tokens, modular:979-998).

    Positions whose leading-plane position id restarts (document boundary)
    read the pad id, so an n-gram never spans two documents.
    """
    if position_ids is None:
        document_offsets = torch.arange(
            input_ids.shape[1], device=input_ids.device
        ).unsqueeze(0)
    else:
        document_offsets = position_ids[0] if position_ids.dim() == 3 else position_ids
    shifted = [input_ids]
    for offset in range(1, max_ngram):
        previous = F.pad(input_ids, (offset, 0), value=pad_id)[:, : input_ids.shape[1]]
        shifted.append(torch.where(document_offsets < offset, pad_id, previous))
    return torch.stack(shifted, dim=-1)


def tp_gather_hidden(local: torch.Tensor, tp_size: int, gather=None) -> torch.Tensor:
    """Rebuild the full hidden rows from the TP hidden-dim shard.

    ``W.embedding`` rides sp_neg1 (hidden split): the lookup yields
    [B, S, C / tp]; the all_gather returns the rank-major concatenation
    [tp * B * S, C / tp], and the reshape/transpose rebuilds [B, S, C] —
    the framework ``Embedding.forward`` pattern (modules/base/common/
    embedding.py). ``gather`` receives the flattened [rows, C / tp] local
    block; it defaults to the Group.TP collective (and is the
    single-process test override, signature (flat) -> [tp * rows, C / tp]).
    """
    if tp_size <= 1:
        return local
    batch_shape = local.shape[:-1]
    width = local.shape[-1]
    flat = local.reshape(-1, width)
    if gather is not None:
        gathered = gather(flat)
    else:
        from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

        gathered = all_gather(flat, group=Group.TP)
    rows = flat.shape[0]
    transposed = hc_pre_kernel.ihc_tp_gather_transpose(gathered, tp_size, rows, width)
    if transposed is not None:
        return transposed.view(*batch_shape, tp_size * width)
    return (
        gathered.reshape(tp_size, rows, width)
        .transpose(0, 1)
        .reshape(*batch_shape, tp_size * width)
    )


class _EngramAsyncState:
    """Per-device side stream and fork/join events for Engram host-UVA prefetch."""

    __slots__ = ("stream", "events")

    def __init__(self, device: torch.device, engram_indices: Tuple[int, ...]):
        self.stream = torch.cuda.Stream(device=device)
        self.events = {
            lid: (torch.cuda.Event(), torch.cuda.Event()) for lid in engram_indices
        }


class _EngramStepPlan:
    """Per-step async Engram prefetch state spanning pre-embed launch and block loop."""

    __slots__ = (
        "async_state",
        "main_stream",
        "device",
        "hidden_dtype",
        "prefetch_ngram",
        "trigger_map",
        "pending_engram",
        "captured_engram_keepalive",
        "recorded_ngram_stream",
        "capturing",
    )

    def __init__(
        self,
        async_state: _EngramAsyncState,
        main_stream: torch.cuda.Stream,
        device: torch.device,
        hidden_dtype: torch.dtype,
        prefetch_ngram: torch.Tensor,
        trigger_map: Dict[int, List[Tuple[int, bool]]],
        capturing: bool,
    ):
        self.async_state = async_state
        self.main_stream = main_stream
        self.device = device
        self.hidden_dtype = hidden_dtype
        self.prefetch_ngram = prefetch_ngram
        self.trigger_map = trigger_map
        self.pending_engram: Dict[
            int, Tuple[Tuple[str, torch.Tensor], Optional[torch.cuda.Event]]
        ] = {}
        self.captured_engram_keepalive: List[torch.Tensor] = []
        self.recorded_ngram_stream = False
        self.capturing = capturing


def _cuda_graph_segment_bounds(n_layers: int, layer_idx: int) -> Tuple[int, int]:
    """Return inclusive ``[seg_start, seg_end]`` matching ``will_split_cuda_graph_after_layer``."""
    if n_layers < 12:
        return 0, n_layers - 1
    first_chunk = max(2, min(4, n_layers // 12))
    splits = [
        b - 1
        for b in (first_chunk, 3 * first_chunk, 7 * first_chunk)
        if b < n_layers and (n_layers - b) >= first_chunk
    ]
    seg_start = 0
    for split_after in splits:
        if layer_idx <= split_after:
            return seg_start, split_after
        seg_start = split_after + 1
    return seg_start, n_layers - 1


class Hy4Transformer:
    """``gw``: global weights dict (W keys); ``layer_weights``: per-layer
    dicts; ``engram_layers``: {layer_id: (Hy4EngramLayer, args)} — the
    engram blocks are constructed by the caller (host table plumbing)."""

    def __init__(
        self,
        args,
        gw: Dict,
        layer_weights: List[Dict],
        engram_layers: Optional[Dict] = None,
        on_layer_materialized: Optional[Callable[[int], None]] = None,
    ):
        self.args = args
        self.eps = args.norm_eps
        self.tp_size = int(args.tp_size or 1)
        self.tp_all_gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.embed = gw[W.embedding]
        self.final_ln = gw[W.final_ln_gamma]
        self.hc_head = Hy4HyperHead(args, gw)
        self.rope = Hy4Rope(args)
        self._present_layer_types = tuple(dict.fromkeys(args.layer_types))
        self.blocks: List[Hy4DecoderBlock] = []
        seen_full_indexer = False
        for layer_id in range(args.n_layers):
            engram = (
                engram_layers[layer_id]
                if engram_layers is not None and layer_id in engram_layers
                else None
            )
            indexer = None
            if args.has_own_indexer(layer_id):
                seen_full_indexer = True
                if args.use_compressed_indexer:
                    from rtp_llm.models_py.modules.hy4flash.indexer import (
                        Hy4CompressedIndexer,
                    )

                    indexer = Hy4CompressedIndexer(
                        args, layer_weights[layer_id], self.rope
                    )
                else:
                    from rtp_llm.models_py.modules.hy4flash.indexer import (
                        Hy4TokenIndexer,
                    )

                    indexer = Hy4TokenIndexer(args, layer_weights[layer_id], self.rope)
            elif args.is_shared_indexer(layer_id) and not seen_full_indexer:
                raise ValueError(
                    f"HY4_INDEXER_SHARE: layer {layer_id} uses shared indexer "
                    "without a preceding full indexer layer"
                )
            self.blocks.append(
                Hy4DecoderBlock(
                    args,
                    layer_weights[layer_id],
                    layer_id,
                    self.rope,
                    engram=engram,
                    indexer=indexer,
                )
            )
            if on_layer_materialized is not None:
                on_layer_materialized(layer_id)
        self._engram_indices: Tuple[int, ...] = tuple(
            idx for idx, blk in enumerate(self.blocks) if blk.engram is not None
        )
        self.engram_prefetch_lookahead: int = int(args.engram_prefetch_lookahead)
        self.engram_prefetch_max_ctas: Optional[int] = args.engram_prefetch_max_ctas
        self._engram_async_states: Dict[torch.device, _EngramAsyncState] = {}
        if (
            self.embed.is_cuda
            and torch.version.hip is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            prewarm_overlap_stream_state(self.embed.device)
            if self._engram_indices:
                self._ensure_engram_async_state(self.embed.device)

    def _ensure_engram_async_state(
        self, device: torch.device
    ) -> Optional[_EngramAsyncState]:
        """Lazily allocate per-device prefetch stream/events outside capture."""
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device in self._engram_async_states:
            return self._engram_async_states[device]
        if torch.cuda.is_current_stream_capturing():
            return None
        state = _EngramAsyncState(device, self._engram_indices)
        self._engram_async_states[device] = state
        return state

    def _resolve_engram_trigger(self, lid: int, lookahead: int) -> int:
        """Place an Engram prefetch on an indexed-attention layer when possible."""
        if lookahead <= 0:
            return -1
        raw_trigger = lid - lookahead
        if raw_trigger < 0:
            return -1
        raw_blk = self.blocks[raw_trigger]
        if raw_blk.attn.layer_type == "indexed_attention" and raw_blk.engram is None:
            return raw_trigger
        seg_start, seg_end = _cuda_graph_segment_bounds(len(self.blocks), raw_trigger)
        seg_hi = min(seg_end, lid - 1)
        if seg_start > seg_hi:
            return raw_trigger
        max_dist = max(raw_trigger - seg_start, seg_hi - raw_trigger)
        for require_non_engram in (True, False):
            for dist in range(0, max_dist + 1):
                cands = (
                    (raw_trigger,)
                    if dist == 0
                    else (raw_trigger - dist, raw_trigger + dist)
                )
                for cand in cands:
                    if seg_start <= cand <= seg_hi:
                        blk = self.blocks[cand]
                        if blk.attn.layer_type == "indexed_attention" and (
                            not require_non_engram or blk.engram is None
                        ):
                            return cand
        return raw_trigger

    def _plan_engram_prefetch(
        self,
        device: torch.device,
        hidden_dtype: torch.dtype,
        hidden_dim: int,
        ngram_tokens: torch.Tensor,
        engram_mask: Optional[torch.Tensor],
        lookahead: int,
    ) -> Tuple[
        List[Tuple[int, bool]],
        Dict[int, List[Tuple[int, bool]]],
        Optional[torch.Tensor],
    ]:
        """Prepare UVA lookup state on main stream and schedule async prefetches."""
        pre_loop_targets: List[Tuple[int, bool]] = []
        trigger_map: Dict[int, List[Tuple[int, bool]]] = {}
        for lid in self._engram_indices:
            layer = self.blocks[lid].engram
            if not layer.can_async_prefetch(device, True):
                continue
            layer._prepare_cuda_state(device)
            use_fused_norm = layer.can_use_fused_prefetch(
                hidden_dtype,
                engram_mask,
                ngram_tokens.dtype,
                self.args.hc_mult,
                hidden_dim,
            )
            trigger = self._resolve_engram_trigger(lid, lookahead)
            if trigger < 0:
                pre_loop_targets.append((lid, use_fused_norm))
            else:
                if trigger not in trigger_map:
                    trigger_map[trigger] = []
                trigger_map[trigger].append((lid, use_fused_norm))
        if not pre_loop_targets and not trigger_map:
            return pre_loop_targets, trigger_map, None
        prefetch_ngram = ngram_tokens
        if not prefetch_ngram.is_cuda:
            prefetch_ngram = prefetch_ngram.to(device, non_blocking=True)
        if not prefetch_ngram.is_contiguous():
            prefetch_ngram = prefetch_ngram.contiguous()
        return pre_loop_targets, trigger_map, prefetch_ngram

    def plan_and_launch_engram_pre_loop(
        self,
        device: torch.device,
        hidden_dtype: torch.dtype,
        hidden_dim: int,
        ngram_tokens: Optional[torch.Tensor],
        engram_mask: Optional[torch.Tensor],
        num_tokens: int,
    ) -> Optional[_EngramStepPlan]:
        """Plan per-step Engram prefetch and launch pre-loop targets before embed_tokens."""
        lookahead = self.engram_prefetch_lookahead
        if (
            lookahead <= 0
            or not self._engram_indices
            or ngram_tokens is None
            or num_tokens <= 0
            or device.type != "cuda"
            or torch.version.hip is not None
            or torch.is_grad_enabled()
        ):
            return None
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        async_state = self._ensure_engram_async_state(device)
        if async_state is None:
            return None
        pre_loop_targets, trigger_map, prefetch_ngram = self._plan_engram_prefetch(
            device,
            hidden_dtype,
            hidden_dim,
            ngram_tokens,
            engram_mask,
            lookahead,
        )
        if prefetch_ngram is None:
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        main_stream = torch.cuda.current_stream(device)
        plan = _EngramStepPlan(
            async_state=async_state,
            main_stream=main_stream,
            device=device,
            hidden_dtype=hidden_dtype,
            prefetch_ngram=prefetch_ngram,
            trigger_map=trigger_map,
            capturing=capturing,
        )
        try:
            for target_lid, use_fused_norm in pre_loop_targets:
                plan.recorded_ngram_stream = self._launch_engram_prefetch(
                    async_state,
                    main_stream,
                    device,
                    hidden_dtype,
                    prefetch_ngram,
                    target_lid,
                    use_fused_norm,
                    capturing,
                    plan.recorded_ngram_stream,
                    plan.pending_engram,
                )
        except BaseException:
            self.cleanup_engram_prefetch(plan)
            raise
        return plan

    def cleanup_engram_prefetch(self, plan: Optional[_EngramStepPlan]) -> None:
        """Join any unconsumed async Engram prefetches and record tensor lifetimes."""
        if plan is None or not plan.pending_engram:
            return
        for payload, done_event in plan.pending_engram.values():
            if done_event is not None:
                done_event.wait(plan.main_stream)
            if plan.capturing:
                plan.captured_engram_keepalive.append(payload[1])
            else:
                payload[1].record_stream(plan.main_stream)
        plan.pending_engram.clear()

    def _launch_engram_prefetch(
        self,
        async_state: _EngramAsyncState,
        main_stream: torch.cuda.Stream,
        device: torch.device,
        hidden_dtype: torch.dtype,
        prefetch_ngram: torch.Tensor,
        target_lid: int,
        use_fused_norm: bool,
        capturing: bool,
        recorded_ngram_stream: bool,
        pending_engram: Dict[int, Tuple[Tuple[str, torch.Tensor], torch.cuda.Event]],
    ) -> bool:
        """Fork ``async_state.stream`` from ``main_stream`` to run host-UVA lookup."""
        fork_event, done_event = async_state.events[target_lid]
        layer = self.blocks[target_lid].engram
        fork_event.record(main_stream)
        try:
            with torch.cuda.stream(async_state.stream):
                async_state.stream.wait_event(fork_event)
                try:
                    payload = layer.prefetch_lookup(
                        device,
                        prefetch_ngram,
                        hidden_dtype,
                        use_fused_norm=use_fused_norm,
                        max_ctas=self.engram_prefetch_max_ctas,
                    )
                finally:
                    done_event.record(async_state.stream)
        except BaseException:
            done_event.wait(main_stream)
            raise
        if not capturing and not recorded_ngram_stream:
            prefetch_ngram.record_stream(async_state.stream)
            recorded_ngram_stream = True
        pending_engram[target_lid] = (payload, done_event)
        return recorded_ngram_stream

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Vocab lookup with the TP hidden-dim gather (tp_gather_hidden).

        Under tp>1 the embedding table arrives hidden-sliced (sp_neg1) and
        the raw lookup yields partial [B, S, C / tp] rows; the gather
        rebuilds the full hidden. ``tp_all_gather`` is the single-process
        test override on this transformer instance.
        """
        local = hc_pre_kernel.ihc_embed_lookup(self.embed, input_ids)
        if local is None:
            local = self.embed[input_ids]
        return tp_gather_hidden(local, self.tp_size, self.tp_all_gather)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        ngram_tokens: Optional[torch.Tensor] = None,
        engram_mask: Optional[torch.Tensor] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        write_cache_store_impl: Optional[Any] = None,
        preplanned_engram: Optional[_EngramStepPlan] = None,
    ) -> torch.Tensor:
        """-> final hidden [B, S, C] (lm_head input)."""
        if (input_ids is None) == (hidden is None):
            raise ValueError("specify exactly one of input_ids / hidden")
        plan = preplanned_engram
        if plan is None:
            dev_hint = self.embed.device if hidden is None else hidden.device
            dtype_hint = self.embed.dtype if hidden is None else hidden.dtype
            dim_hint = int(self.args.dim) if hidden is None else int(hidden.shape[2])
            ntok_hint = (
                int(input_ids.numel())
                if hidden is None
                else int(hidden.shape[0] * hidden.shape[1])
            )
            plan = self.plan_and_launch_engram_pre_loop(
                dev_hint,
                dtype_hint,
                dim_hint,
                ngram_tokens,
                engram_mask,
                ntok_hint,
            )
        n_blocks = len(self.blocks)
        prefused_attn_post_hidden = None
        streams = None
        shared_topk_indices = None
        final_hidden = None
        dfly_bus = None
        dfly_completed = False
        try:
            if hidden is None:
                hidden = self.embed_tokens(input_ids)
            B, S, C = hidden.shape
            if position_ids is None:
                position_ids = (
                    torch.arange(S, device=hidden.device).view(1, 1, -1).expand(3, B, S)
                )
            elif position_ids.dim() == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
            device = hidden.device
            capturing = (
                plan.capturing
                if plan is not None
                else (hidden.is_cuda and torch.cuda.is_current_stream_capturing())
            )
            is_capturing = n_blocks >= 12 and hidden.is_cuda and capturing
            split_fn = None
            will_split_fn = None
            if is_capturing:
                try:
                    from rtp_llm.models_py.distributed.all_reduce import (
                        maybe_split_cuda_graph_after_layer,
                        will_split_cuda_graph_after_layer,
                    )

                    split_fn = maybe_split_cuda_graph_after_layer
                    will_split_fn = will_split_cuda_graph_after_layer
                except ImportError:
                    split_fn = None
                    will_split_fn = None
            if n_blocks > 0 and (self.blocks[0].engram is None or ngram_tokens is None):
                b0 = self.blocks[0]
                b0_wants_fp8 = b0._wants_gate_fp8
                fused_entry = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    hidden,
                    b0.attn_hc.fn,
                    b0.attn_hc.scale,
                    b0.attn_hc.base,
                    b0.input_ln,
                    norm_eps=b0.attn_hc.norm_eps,
                    hc_eps=b0.attn_hc.eps,
                    rms_eps=b0.eps,
                    magnitude=b0.attn_hc.magnitude,
                    hc_mult=self.args.hc_mult,
                    return_fp8_ue8m0=b0_wants_fp8,
                )
                if fused_entry is not None:
                    if b0_wants_fp8:
                        streams, p0, h0, fp8_0 = fused_entry
                        prefused_attn_post_hidden = (p0, h0, fp8_0)
                    else:
                        streams, p0, h0 = fused_entry
                        prefused_attn_post_hidden = (p0, h0)
            if streams is None:
                streams = hc_pre_kernel.ihc_expand_streams(
                    hidden, hc_mult=self.args.hc_mult
                )
                if streams is None:
                    streams = (
                        hidden.unsqueeze(2)
                        .expand(B, S, self.args.hc_mult, C)
                        .contiguous()
                    )
            rope_id = id(self.rope)
            rope_cache = {
                (rope_id, lt): self.rope.cos_sin(position_ids, lt)
                for lt in self._present_layer_types
            }
            step_index_cache: Dict = {}
            if cache is not None:
                try:
                    cache_cp_plan_none = cache.cp_plan is None
                except AttributeError:
                    cache_cp_plan_none = True
            else:
                cache_cp_plan_none = True
            if (
                hidden.is_cuda
                and torch.version.hip is None
                and not torch.is_grad_enabled()
                and B * S > 0
                and cache is not None
                and cache.supports_direct_paged
                and cache_cp_plan_none
            ):
                cand_bus = dfly_kernels.get_registered_target_topk_bus(device)
                if cand_bus is not None and cand_bus.active and cand_bus.producers:
                    step_info = dfly_kernels.begin_target_topk_step(
                        cand_bus, B, S, cache.ends, cache.write_starts_t
                    )
                    if step_info is not None:
                        dfly_bus = cand_bus
                        cap_b, cap_s, cap_row_sel = step_info

                        def _on_dfly_producer(lid: int, rec: tuple) -> None:
                            kv_tbl, kv_seq, kv_stride, kv_n_blocks = None, 0, 0, 0
                            if rec[0] == "phys":
                                kv_pool, _, kv_stride = cache.kv_pool_meta(lid)
                                kv_tbl, kv_seq, kv_n_blocks = (
                                    kv_pool.table,
                                    kv_pool.seq,
                                    kv_pool.n_blocks,
                                )
                            dfly_kernels.record_target_topk_layer(
                                dfly_bus,
                                lid,
                                rec,
                                cap_b,
                                S,
                                cap_s,
                                cap_row_sel,
                                table=kv_tbl,
                                seq=kv_seq,
                                stride_slots=kv_stride,
                                n_blocks=kv_n_blocks,
                            )

                        step_index_cache["_dfly_capture"] = (
                            frozenset(dfly_bus.producers),
                            _on_dfly_producer,
                        )
            for idx, block in enumerate(self.blocks):
                if plan is not None and idx in plan.trigger_map:
                    for target_lid, use_fused_norm in plan.trigger_map[idx]:
                        plan.recorded_ngram_stream = self._launch_engram_prefetch(
                            plan.async_state,
                            plan.main_stream,
                            plan.device,
                            plan.hidden_dtype,
                            plan.prefetch_ngram,
                            target_lid,
                            use_fused_norm,
                            plan.capturing,
                            plan.recorded_ngram_stream,
                            plan.pending_engram,
                        )
                prefetched_engram = None
                if plan is not None and idx in plan.pending_engram:
                    prefetched_engram, done_event = plan.pending_engram.pop(idx)
                    if done_event is not None:
                        done_event.wait(plan.main_stream)
                    if plan.capturing:
                        plan.captured_engram_keepalive.append(prefetched_engram[1])
                    else:
                        prefetched_engram[1].record_stream(plan.main_stream)
                next_attn_hc, next_input_ln, next_eps, next_wants_gate_fp8 = (
                    None,
                    None,
                    None,
                    False,
                )
                is_last = idx + 1 == n_blocks
                if not is_last:
                    nxt = self.blocks[idx + 1]
                    if nxt.engram is None or ngram_tokens is None:
                        next_attn_hc, next_input_ln, next_eps, next_wants_gate_fp8 = (
                            nxt.attn_hc,
                            nxt.input_ln,
                            nxt.eps,
                            nxt._wants_gate_fp8,
                        )
                streams, shared_topk_indices, next_state = block._forward_step(
                    streams,
                    position_ids,
                    cache=cache,
                    ngram_tokens=ngram_tokens,
                    engram_mask=engram_mask,
                    indexer_position_ids=indexer_position_ids,
                    shared_topk_indices=shared_topk_indices,
                    rope_cache=rope_cache,
                    step_index_cache=step_index_cache,
                    next_attn_hc=next_attn_hc,
                    prefused_attn_post_hidden=prefused_attn_post_hidden,
                    next_input_ln=next_input_ln,
                    next_eps=next_eps,
                    next_wants_gate_fp8=next_wants_gate_fp8,
                    final_head=self.hc_head if is_last else None,
                    final_ln=self.final_ln if is_last else None,
                    final_eps=self.eps if is_last else None,
                    prefetched_engram=prefetched_engram,
                    write_cache_store_impl=write_cache_store_impl,
                )
                if is_last and next_state is not None:
                    final_hidden = next_state
                    prefused_attn_post_hidden = None
                else:
                    prefused_attn_post_hidden = next_state
                if (
                    split_fn is not None
                    and will_split_fn is not None
                    and will_split_fn(idx, n_blocks)
                ):
                    if plan is not None and plan.pending_engram:
                        for tid_p, (payload_p, ev_p) in list(
                            plan.pending_engram.items()
                        ):
                            if ev_p is not None:
                                ev_p.wait(plan.main_stream)
                                plan.pending_engram[tid_p] = (payload_p, None)
                    split_fn(idx, n_blocks)
            dfly_completed = True
        finally:
            self.cleanup_engram_prefetch(plan)
        if dfly_completed and dfly_bus is not None:
            dfly_kernels.finish_target_topk_step(dfly_bus)
        if final_hidden is not None:
            return final_hidden
        return self.hc_head.forward_norm(streams, self.final_ln, self.eps)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
