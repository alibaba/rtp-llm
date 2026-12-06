"""ERNIE-5.5 standalone transformer (eager reference + fused CUDA path).

embed → fp32 stream expansion (replicate) → N blocks → hc_head (learned
contraction) → final norm → lm_head (+ multimax correction).

Mirrors the dsv4 ``V4Transformer`` standalone-validation pattern: weights
arrive as the framework's ``ModelWeights`` (``global_weights`` keyed by W.*
plus per-layer dicts), the module owns no loading logic.
"""

import contextlib
import gc
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.block import Ernie55Block
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, multimax
from rtp_llm.utils.model_weight import W


def _ensure_dispatcher_capacity(
    disp: Any, max_generate_batch_size: int, max_q_len: int
) -> None:
    if disp is None:
        return
    disp.max_generate_batch_size = max(
        int(disp.max_generate_batch_size),
        int(max_generate_batch_size),
    )
    disp.max_q_len = max(int(disp.max_q_len), int(max_q_len))
    new_pad = max(((disp.max_generate_batch_size * disp.max_q_len + 3) // 4) * 4, 4)
    if new_pad > int(disp.default_fixed_pad_tokens):
        disp.default_fixed_pad_tokens = new_pad
        if not bool(disp.in_step):
            disp._step_pad_tokens = new_pad
            disp._step_valid_tokens = int(disp.ep_size) * new_pad
        dev = disp._device
        if (
            dev is not None
            and dev.type == "cuda"
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            disp._get_fixed_workspace(dev, new_pad)


def _record_cg_decode_fixed_pad(
    table: dict[int, int], q_len: int, fixed_pad: int
) -> None:
    q = int(q_len)
    p = int(fixed_pad)
    cur = table[q] if q in table else 0
    if q > 0 and p > 0 and p > cur:
        table[q] = p


def _resolve_eager_decode_fixed_pad(
    table: dict[int, int], q_len: int, local_tokens: int
) -> Optional[int]:
    q_key = int(q_len)
    pad = table[q_key] if q_key in table else None
    if pad is not None and int(local_tokens) <= pad:
        return pad
    return None


def _init_mega_moe_stack_state(
    layers: Any, dp_ep_dispatcher: Optional[Any], ep_size: int
) -> bool:
    """Warm MegaMoE once per layer stack and return whether any layer still needs dp_ep_dispatcher."""
    warmed_first = False
    needs_dp_ep = False
    for layer in layers:
        moe = layer.moe
        if moe is None:
            continue
        if layer._moe_uses_mega_moe:
            if not warmed_first:
                moe.maybe_warmup_mega_moe_jit_once()
                warmed_first = True
        else:
            needs_dp_ep = True
    return bool(dp_ep_dispatcher is not None and ep_size > 1 and needs_dp_ep)


def _resolve_aux_slot_map(model: Any) -> Optional[dict[int, int]]:
    try:
        return model.aux_hidden_slot_map()
    except AttributeError:
        try:
            ids = model.capture_aux_hidden_layer_ids
        except AttributeError:
            return None
        slot_map: dict[int, int] = {}
        for idx, lid in enumerate(ids):
            if lid not in slot_map:
                slot_map[lid] = idx
        return slot_map


def _resolve_cross_layer_table(model: Any, layers: Any) -> Optional[Tuple[Any, ...]]:
    try:
        table = model._cross_layer_next_params
    except AttributeError:
        return None
    return table if len(table) == len(layers) else None


def _supports_head_aux_fusion(model: Any) -> bool:
    try:
        return bool(model._supports_head_aux_fusion)
    except AttributeError:
        return False


def _run_fused_layers_and_head(
    model: Any,
    h: torch.Tensor,
    kv_cache: Any,
    meta: Any,
    *,
    is_decode: bool,
    return_pre_hc: bool,
    aux_hidden_buf: Optional[torch.Tensor],
    ernie_mhc_head_rmsnorm: Any,
    mhc_aux_capture_scope: Any,
    cast_f32_to_bf16_triton: Any,
    loop_cm_fn: Optional[Any] = None,
    enter_fn: Optional[Any] = None,
    cleanup_fn: Optional[Any] = None,
    post_layer_fn: Optional[Any] = None,
):
    last_layer_aux_offset: Optional[int] = None
    try:
        layers = model.layers
        num_layers = len(layers)
        dim = int(model.args.dim)
        aux_slot_map = (
            _resolve_aux_slot_map(model) if aux_hidden_buf is not None else {}
        )
        cross_table = _resolve_cross_layer_table(model, layers)
        head_aux_ok = aux_hidden_buf is not None and _supports_head_aux_fusion(model)
        prefetched_attn_pre = None
        cm = loop_cm_fn(layers) if loop_cm_fn is not None else contextlib.nullcontext()
        with cm:
            if enter_fn is not None:
                enter_fn(layers, num_layers, h)
            for layer_id, layer in enumerate(layers):
                fn = lambda normed, x_prequant=None, _attn=layer.attn, _lid=layer_id: _attn.forward_paged(
                    normed, _lid, kv_cache, meta, x_prequant=x_prequant
                )
                next_layer = (
                    layers[layer_id + 1] if (layer_id + 1) < num_layers else None
                )
                if cross_table is not None:
                    next_params = cross_table[layer_id]
                    can_fuse_cross_layer = (
                        next_params is not None
                        and next_layer is not None
                        and layer.use_fused
                        and next_layer.use_fused
                        and layer.stream_dtype == next_layer.stream_dtype
                    )
                else:
                    next_params = None
                    try:
                        can_fuse_cross_layer = (
                            bool(layer.use_fused)
                            and next_layer is not None
                            and bool(next_layer.use_fused)
                            and next_layer._attn_map_f32 is not None
                            and layer.stream_dtype == next_layer.stream_dtype
                        )
                    except AttributeError:
                        can_fuse_cross_layer = False
                    if can_fuse_cross_layer:
                        assert next_layer is not None
                        try:
                            next_ozaki = next_layer._attn_map_ozaki
                        except AttributeError:
                            next_ozaki = None
                        try:
                            next_bmm = next_layer._attn_map_bmm
                        except AttributeError:
                            next_bmm = None
                        next_params = (
                            next_layer._attn_map_f32,
                            next_layer._attn_alpha_f32,
                            next_layer._attn_bias_f32,
                            next_layer._pre_ln_gamma,
                            next_ozaki,
                            next_bmm,
                        )
                aux_slot = (
                    aux_slot_map[layer_id]
                    if aux_slot_map is not None and layer_id in aux_slot_map
                    else None
                )
                if can_fuse_cross_layer:
                    assert next_params is not None
                    if aux_slot is not None and aux_hidden_buf is not None:
                        with mhc_aux_capture_scope(
                            aux_hidden_buf, aux_slot * dim, next_params[0]
                        ) as aux_state:
                            h, prefetched_attn_pre = layer.forward_with_attn(
                                h,
                                fn,
                                is_decode=is_decode,
                                attn_accepts_prequant=True,
                                prefetched_attn_pre=prefetched_attn_pre,
                                next_attn_pre_params=next_params,
                            )
                        if not aux_state.captured:
                            model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
                    else:
                        h, prefetched_attn_pre = layer.forward_with_attn(
                            h,
                            fn,
                            is_decode=is_decode,
                            attn_accepts_prequant=True,
                            prefetched_attn_pre=prefetched_attn_pre,
                            next_attn_pre_params=next_params,
                        )
                        if aux_hidden_buf is not None and aux_slot_map is None:
                            model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
                else:
                    if prefetched_attn_pre is not None:
                        h = layer.forward_with_attn(
                            h,
                            fn,
                            is_decode=is_decode,
                            attn_accepts_prequant=True,
                            prefetched_attn_pre=prefetched_attn_pre,
                        )
                        prefetched_attn_pre = None
                    else:
                        h = layer.forward_with_attn(
                            h, fn, is_decode=is_decode, attn_accepts_prequant=True
                        )
                    if aux_hidden_buf is not None:
                        if aux_slot is not None:
                            if layer_id == num_layers - 1 and head_aux_ok:
                                last_layer_aux_offset = aux_slot * dim
                            else:
                                model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
                        elif aux_slot_map is None:
                            model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
                if post_layer_fn is not None:
                    post_layer_fn(layer_id, num_layers)
    finally:
        if cleanup_fn is not None:
            cleanup_fn()

    try:
        head_fn = model.head_hidden_forward
    except AttributeError:
        head_fn = None
    if head_fn is not None:
        if last_layer_aux_offset is not None:
            return head_fn(
                h,
                return_pre_hc=return_pre_hc,
                aux_out=aux_hidden_buf,
                aux_col_offset=last_layer_aux_offset,
            )
        return head_fn(h, return_pre_hc=return_pre_hc)
    pre_hc = cast_f32_to_bf16_triton(h) if return_pre_hc else None
    hidden = ernie_mhc_head_rmsnorm(
        h,
        model.hc_head.weight,
        model.hc_head.base,
        model.hc_head.scale,
        model.final_norm.weight,
        norm_eps=model.args.norm_eps,
        hc_eps=model.hc_head.eps,
        n=model.n,
        dim=model.args.dim,
    )
    return (hidden, pre_hc) if return_pre_hc else hidden


class _Ernie55TransformerBase(torch.nn.Module):
    """Shared runtime setup, mHC stream expansion/contraction, and unpaged execution
    for :class:`Ernie55Transformer` and :class:`Ernie55MtpTransformer`."""

    def _init_common_metadata(
        self,
        args: Ernie55Args,
        mw,
        *,
        use_fused: bool,
        max_generate_batch_size: int,
        max_q_len: int,
        consume_weights: bool,
    ) -> Tuple[Any, bool]:
        super().__init__()
        self.args = args
        self.use_fused: bool = bool(use_fused and torch.cuda.is_available())
        self.max_generate_batch_size: int = int(max_generate_batch_size)
        self.max_q_len: int = int(max_q_len)
        self._init_max_q_len: int = int(max_q_len)
        self._source_weight_id: Optional[int] = None
        effective_consume = bool(self.use_fused and consume_weights)
        self._weights_consumed: bool = effective_consume

        gw = mw.global_weights
        self.n = args.hc_mult
        self.embed = gw[W.embedding]  # [vocab, dim] bf16
        self.multimax_ranges = (
            gw[W.ernie_multimax_ranges] if W.ernie_multimax_ranges in gw else None
        )
        self.multimax_ts = (
            gw[W.ernie_multimax_ts] if W.ernie_multimax_ts in gw else None
        )
        self.multimax_ranges_f32: Optional[torch.Tensor] = (
            self.multimax_ranges.to(device=self.embed.device, dtype=torch.float32)
            .reshape(-1)
            .contiguous()
            if self.multimax_ranges is not None
            else None
        )
        self.multimax_ts_f32: Optional[torch.Tensor] = (
            self.multimax_ts.to(device=self.embed.device, dtype=torch.float32)
            .reshape(-1)
            .contiguous()
            if self.multimax_ts is not None
            else None
        )
        return gw, effective_consume

    def _init_head_and_dispatcher(
        self,
        gw: Any,
        *,
        final_norm_key: str,
        hc_fn_key: str,
        hc_base_key: str,
        hc_scale_key: str,
    ) -> ErnieRMSNorm:
        args = self.args
        norm_mod = ErnieRMSNorm(gw[final_norm_key], args.norm_eps)
        # Alias final_norm so paged prefill/decode head_hidden() works uniformly
        # on both Ernie55Transformer and Ernie55MtpTransformer.
        self.final_norm = norm_mod
        self.hc_head = ErnieHcHead(
            gw[hc_fn_key],
            gw[hc_base_key],
            gw[hc_scale_key],
            dim=args.dim,
            n=args.hc_mult,
        )
        if self.use_fused:
            from rtp_llm.models_py.modules.ernie55.fused_moe import ErnieDpEpDispatcher
            from rtp_llm.models_py.modules.ernie55.hc_kernels import (
                ernie_embed_stream_expand,
                ernie_mhc_head_rmsnorm,
                ernie_multimax,
            )

            self._embed_stream_expand = ernie_embed_stream_expand
            self._mhc_head_rmsnorm = ernie_mhc_head_rmsnorm
            self._ernie_multimax = ernie_multimax
            self._hc_head_fn_f32 = (
                gw[hc_fn_key]
                .to(device=self.embed.device, dtype=torch.float32)
                .contiguous()
            )
            self._hc_head_base_f32 = (
                gw[hc_base_key]
                .to(device=self.embed.device, dtype=torch.float32)
                .reshape(-1)
                .contiguous()
            )
            self._hc_head_scale_f32 = (
                gw[hc_scale_key]
                .to(device=self.embed.device, dtype=torch.float32)
                .reshape(-1)
                .contiguous()
            )
            self._final_ln_gamma_bf16 = self.final_norm.weight.contiguous()
            self.dp_ep_dispatcher = (
                ErnieDpEpDispatcher(
                    ep_size=args.ep_size,
                    ep_rank=args.ep_rank,
                    latent_dim=args.moe_latent_size,
                    topk=args.n_activated_experts,
                    max_generate_batch_size=self.max_generate_batch_size,
                    max_q_len=self.max_q_len,
                    device=self.embed.device,
                )
                if args.ep_size > 1 and args.moe_latent_size > 0
                else None
            )
        else:
            self.dp_ep_dispatcher = None

    def _finalize_layer_stack(self, effective_consume: bool) -> None:
        self._uses_dp_ep_dispatcher: bool = _init_mega_moe_stack_state(
            self.layers, self.dp_ep_dispatcher, self.args.ep_size
        )
        self._cg_decode_fixed_pad_by_qlen: dict[int, int] = {}
        self._cross_layer_next_params: Tuple[Optional[Tuple[Any, ...]], ...] = tuple(
            (
                (
                    self.layers[i + 1]._attn_map_f32,
                    self.layers[i + 1]._attn_alpha_f32,
                    self.layers[i + 1]._attn_bias_f32,
                    self.layers[i + 1]._pre_ln_gamma,
                    self.layers[i + 1]._attn_map_ozaki,
                    self.layers[i + 1]._attn_map_bmm,
                )
                if self.use_fused and (i + 1) < len(self.layers)
                else None
            )
            for i in range(len(self.layers))
        )
        self._supports_head_aux_fusion: bool = True
        if effective_consume:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def ensure_runtime_capacity(
        self, max_generate_batch_size: int, max_q_len: int
    ) -> None:
        self.max_generate_batch_size = max(
            self.max_generate_batch_size, int(max_generate_batch_size)
        )
        self.max_q_len = max(self.max_q_len, int(max_q_len))
        _ensure_dispatcher_capacity(
            self.dp_ep_dispatcher, self.max_generate_batch_size, self.max_q_len
        )

    def record_cg_decode_fixed_pad(self, q_len: int, fixed_pad: int) -> None:
        _record_cg_decode_fixed_pad(self._cg_decode_fixed_pad_by_qlen, q_len, fixed_pad)

    def resolve_eager_decode_fixed_pad(
        self, q_len: int, local_tokens: int
    ) -> Optional[int]:
        return _resolve_eager_decode_fixed_pad(
            self._cg_decode_fixed_pad_by_qlen, q_len, local_tokens
        )

    def begin_dp_ep_step(
        self,
        local_tokens: int,
        *,
        is_cuda_graph: bool = False,
        fixed_pad_tokens: Optional[int] = None,
    ) -> None:
        if self._uses_dp_ep_dispatcher and self.dp_ep_dispatcher is not None:
            self.dp_ep_dispatcher.begin_step(
                local_tokens,
                is_cuda_graph=is_cuda_graph,
                fixed_pad_tokens=fixed_pad_tokens,
            )

    def end_dp_ep_step(self) -> None:
        if self._uses_dp_ep_dispatcher and self.dp_ep_dispatcher is not None:
            self.dp_ep_dispatcher.end_step()

    def embed_streams_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``[T] -> [T, n*dim]`` FP32 stream expansion."""
        ids = input_ids.view(-1) if input_ids.is_contiguous() else input_ids.reshape(-1)
        if self.use_fused:
            return self._embed_stream_expand(
                ids, self.embed, n=self.n, out_dtype=torch.float32
            )
        T = ids.shape[0]
        h = F.embedding(ids, self.embed)
        return (
            h.to(torch.float32)
            .unsqueeze(1)
            .expand(T, self.n, self.args.dim)
            .reshape(T, self.n * self.args.dim)
            .contiguous()
        )

    def head_hidden_forward(
        self,
        h: torch.Tensor,
        return_pre_hc: bool = False,
        *,
        aux_out: Optional[torch.Tensor] = None,
        aux_col_offset: int = 0,
    ):
        """Contract ``[T, n*dim]`` streams + final norm -> ``hidden [T, dim]`` BF16
        (plus ``pre_hc [T, n*dim]`` BF16 when ``return_pre_hc=True``)."""
        T = h.shape[0]
        if self.use_fused:
            pre_hc_out = (
                torch.empty(
                    (T, self.n * self.args.dim),
                    dtype=self.embed.dtype,
                    device=h.device,
                )
                if return_pre_hc
                else None
            )
            hidden = self._mhc_head_rmsnorm(
                h,
                self._hc_head_fn_f32,
                self._hc_head_base_f32,
                self._hc_head_scale_f32,
                self._final_ln_gamma_bf16,
                norm_eps=self.args.norm_eps,
                hc_eps=self.hc_head.eps,
                n=self.n,
                dim=self.args.dim,
                pre_hc_out=pre_hc_out,
                aux_out=aux_out,
                aux_col_offset=aux_col_offset,
            )
            return (hidden, pre_hc_out) if return_pre_hc else hidden

        if aux_out is not None and T > 0:
            dim = int(self.args.dim)
            reduced = h.view(T, self.n, dim).mean(dim=1).to(aux_out.dtype)
            aux_out[:T, aux_col_offset : aux_col_offset + dim].copy_(reduced)
        pre_hc = h.to(self.embed.dtype).contiguous() if return_pre_hc else None
        out = self.hc_head.head(h.view(T, self.n, self.args.dim))
        out = self.final_norm(out)
        return (out, pre_hc) if return_pre_hc else out

    def init_decode_state(self):
        """One ErnieDecodeCache per layer (single request)."""
        from rtp_llm.models_py.modules.ernie55.attention import ErnieDecodeCache

        return [ErnieDecodeCache() for _ in self.layers]

    def _run_layers_and_head(
        self,
        h: torch.Tensor,
        local_tokens: int,
        *,
        positions: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        pos: Optional[int] = None,
        caches: Optional[Any] = None,
        apply_lm_head: bool = True,
        return_pre_hc: bool = False,
        aux_hidden_buf: Optional[torch.Tensor] = None,
        missing_lm_head_msg: str = "no lm_head weight",
    ):
        manage_step = (
            self._uses_dp_ep_dispatcher
            and self.dp_ep_dispatcher is not None
            and not self.dp_ep_dispatcher.in_step
        )
        if manage_step:
            self.begin_dp_ep_step(
                local_tokens, is_cuda_graph=torch.cuda.is_current_stream_capturing()
            )
        try:
            if caches is not None:
                for layer_id, (layer, cache) in enumerate(zip(self.layers, caches)):
                    h = layer.decode_step(h, pos, cache)
                    if aux_hidden_buf is not None:
                        self.capture_aux_hidden(layer_id, h, aux_hidden_buf)
            else:
                for layer_id, layer in enumerate(self.layers):
                    h = layer(h, positions, cu_seqlens)
                    if aux_hidden_buf is not None:
                        self.capture_aux_hidden(layer_id, h, aux_hidden_buf)
        finally:
            if manage_step:
                self.end_dp_ep_step()

        head_res = self.head_hidden_forward(h, return_pre_hc=return_pre_hc)
        if return_pre_hc:
            out, pre_hc = head_res
        else:
            out, pre_hc = head_res, None
        if not apply_lm_head:
            return (out, pre_hc) if return_pre_hc else out
        if self.lm_head is None:
            raise RuntimeError(missing_lm_head_msg)
        logits = F.linear(out, self.lm_head).float()
        if self.use_fused:
            if (
                self.multimax_ranges_f32 is not None
                and self.multimax_ts_f32 is not None
            ):
                logits = self._ernie_multimax(
                    logits, self.multimax_ranges_f32, self.multimax_ts_f32, out=logits
                )
        elif self.multimax_ranges is not None and self.multimax_ts is not None:
            logits = multimax(logits, self.multimax_ranges, self.multimax_ts)
        return (logits, pre_hc) if return_pre_hc else logits


class Ernie55Transformer(_Ernie55TransformerBase):
    _ERNIE_TRANSFORMER_KIND = "decoder"

    def __init__(
        self,
        args: Ernie55Args,
        mw,
        *,
        use_fused: bool = False,
        max_generate_batch_size: int = 64,
        max_q_len: int = 8,
        consume_weights: bool = False,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
    ):
        gw, effective_consume = self._init_common_metadata(
            args,
            mw,
            use_fused=use_fused,
            max_generate_batch_size=max_generate_batch_size,
            max_q_len=max_q_len,
            consume_weights=consume_weights,
        )
        self._init_head_and_dispatcher(
            gw,
            final_norm_key=W.final_ln_gamma,
            hc_fn_key=W.ernie_hc_head_fn,
            hc_base_key=W.ernie_hc_head_base,
            hc_scale_key=W.ernie_hc_head_scale,
        )
        self.lm_head = gw[W.lm_head]  # [vocab, dim] bf16
        if self.use_fused:
            from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
                ernie_capture_aux_hidden,
            )

            self._capture_aux_hidden = ernie_capture_aux_hidden

        self.layers = torch.nn.ModuleList(
            [
                Ernie55Block(
                    args,
                    mw.weights[i],
                    i,
                    use_fused=self.use_fused,
                    dp_ep_dispatcher=self.dp_ep_dispatcher,
                    consume_weights=effective_consume,
                    mega_moe_max_tokens_per_rank=mega_moe_max_tokens_per_rank,
                )
                for i in range(args.n_layers)
            ]
        )
        self.capture_aux_hidden_layer_ids: Tuple[int, ...] = ()
        self._aux_layer_slot_keys: Tuple[int, ...] = ()
        self._aux_layer_slot_map: dict[int, int] = {}
        self.register_buffer("_aux_cg_buffer", None, persistent=False)
        self.register_buffer("_aux_eager_buffer", None, persistent=False)
        self._finalize_layer_stack(effective_consume)

    def set_aux_hidden_capture_layer_ids(self, layer_ids: Tuple[int, ...]) -> None:
        self.capture_aux_hidden_layer_ids = tuple(int(i) for i in layer_ids)
        self._aux_layer_slot_keys = self.capture_aux_hidden_layer_ids
        slot_map: dict[int, int] = {}
        for idx, lid in enumerate(self.capture_aux_hidden_layer_ids):
            if lid not in slot_map:
                slot_map[lid] = idx
        self._aux_layer_slot_map = slot_map
        if not self.capture_aux_hidden_layer_ids:
            self._aux_cg_buffer = None
            self._aux_eager_buffer = None

    def aux_hidden_slot_map(self) -> dict[int, int]:
        ids = self.capture_aux_hidden_layer_ids
        if ids is not self._aux_layer_slot_keys:
            slot_map: dict[int, int] = {}
            for idx, lid in enumerate(ids):
                if lid not in slot_map:
                    slot_map[lid] = idx
            self._aux_layer_slot_keys = ids
            self._aux_layer_slot_map = slot_map
        return self._aux_layer_slot_map

    def _ensure_aux_buffer_attr(
        self, attr_name: str, num_rows: int
    ) -> Optional[torch.Tensor]:
        if not self.capture_aux_hidden_layer_ids:
            return None
        n_capture = len(self.capture_aux_hidden_layer_ids)
        rows = max(int(num_rows), 1)
        need_cols = n_capture * int(self.args.dim)
        buf = self._buffers[attr_name]
        if (
            buf is None
            or int(buf.shape[0]) < rows
            or int(buf.shape[1]) != need_cols
            or buf.device != self.embed.device
            or buf.dtype != self.embed.dtype
        ):
            buf = torch.empty(
                (rows, need_cols), dtype=self.embed.dtype, device=self.embed.device
            )
            self._buffers[attr_name] = buf
        return buf

    def ensure_aux_cg_buffer(self, num_rows: int) -> Optional[torch.Tensor]:
        return self._ensure_aux_buffer_attr("_aux_cg_buffer", num_rows)

    def ensure_aux_hidden_buffer(self, num_rows: int) -> Optional[torch.Tensor]:
        return self._ensure_aux_buffer_attr("_aux_eager_buffer", num_rows)

    def capture_aux_hidden(
        self,
        layer_id: int,
        h_streams: torch.Tensor,
        aux_buf: Optional[torch.Tensor],
    ) -> None:
        if aux_buf is None:
            return
        slot_map = self.aux_hidden_slot_map()
        if layer_id not in slot_map:
            return
        slot = slot_map[layer_id]
        T = int(h_streams.shape[0])
        if T == 0:
            return
        dim = int(self.args.dim)
        if self.use_fused and h_streams.is_cuda and aux_buf.is_cuda:
            self._capture_aux_hidden(
                h_streams,
                aux_buf,
                aux_col_offset=slot * dim,
                n=self.n,
                dim=dim,
            )
            return
        reduced = h_streams.view(T, self.n, dim).mean(dim=1).to(aux_buf.dtype)
        aux_buf[:T, slot * dim : (slot + 1) * dim].copy_(reduced)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        apply_lm_head: bool = True,
        return_pre_hc: bool = False,
        aux_hidden_buf: Optional[torch.Tensor] = None,
    ):
        """Flat multi-request forward. Returns logits or per-token hidden,
        and optionally ``pre_hc [T, n*dim]`` (the 4 residual streams before
        ``hc_head`` contraction, cast to ``embed.dtype``) when
        ``return_pre_hc=True``.
        """
        T = input_ids.shape[0]
        if positions is None:
            positions = torch.arange(T, device=input_ids.device)
        if cu_seqlens is None:
            cu_seqlens = torch.tensor(
                [0, T], dtype=torch.int64, device=input_ids.device
            )
        h = self.embed_streams_forward(input_ids)
        return self._run_layers_and_head(
            h,
            T,
            positions=positions,
            cu_seqlens=cu_seqlens,
            apply_lm_head=apply_lm_head,
            return_pre_hc=return_pre_hc,
            aux_hidden_buf=aux_hidden_buf,
        )

    def decode_step(
        self,
        token_id: torch.Tensor,
        pos: int,
        caches,
        apply_lm_head: bool = True,
        return_pre_hc: bool = False,
        aux_hidden_buf: Optional[torch.Tensor] = None,
    ):
        """Incremental decode of ONE token. Returns logits [1, vocab] (or
        hidden [1, dim] when ``apply_lm_head=False``), plus ``pre_hc`` when
        ``return_pre_hc=True``.
        """
        h = self.embed_streams_forward(token_id.view(1))
        return self._run_layers_and_head(
            h,
            1,
            pos=pos,
            caches=caches,
            apply_lm_head=apply_lm_head,
            return_pre_hc=return_pre_hc,
            aux_hidden_buf=aux_hidden_buf,
        )


class Ernie55MtpTransformer(_Ernie55TransformerBase):
    """ECHO MTP draft (single depth): multi-stream pre_hc fusion → one block → head.

    Reference arithmetic (Megatron-Core ``multi_token_prediction.py`` +
    ``modeling_ernie55/hybrid_stack.py``):
      * ``hidden_streams = hnorm(pre_hc.view(T, n, dim))`` (per-stream RMSNorm,
        downcast to ``hnorm.weight.dtype`` = BF16);
      * ``projected_hidden = h_proj(hidden_streams.reshape(T*n, dim)).view(T, n, dim)``;
      * ``embedded = e_proj(enorm(embed(input_ids))).unsqueeze(1).expand(T, n, dim)``;
      * ``streams = (embedded + projected_hidden).reshape(T, n*dim)`` — kept in
        **BF16** across the MTP ``Ernie55Block`` (D + latent MoE);
      * ``hc_head.head(h.view(T, n, dim))`` → ``shared_head_norm`` → ``[T, dim]``
        (followed by shared ``lm_head`` + MultiMax).
    """

    _ERNIE_TRANSFORMER_KIND = "mtp"

    def __init__(
        self,
        args: Ernie55Args,
        mw,
        *,
        use_fused: bool = False,
        max_generate_batch_size: int = 64,
        max_q_len: int = 8,
        consume_weights: bool = False,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
    ):
        gw, effective_consume = self._init_common_metadata(
            args,
            mw,
            use_fused=use_fused,
            max_generate_batch_size=max_generate_batch_size,
            max_q_len=max_q_len,
            consume_weights=consume_weights,
        )
        self.lm_head = gw[W.lm_head] if W.lm_head in gw else None
        self.enorm = ErnieRMSNorm(gw[W.ernie_mtp_enorm], args.norm_eps)
        self.hnorm = ErnieRMSNorm(gw[W.ernie_mtp_hnorm], args.norm_eps)
        self.shared_head_norm = self._init_head_and_dispatcher(
            gw,
            final_norm_key=W.ernie_mtp_shared_head_norm,
            hc_fn_key=W.ernie_mtp_hc_head_fn,
            hc_base_key=W.ernie_mtp_hc_head_base,
            hc_scale_key=W.ernie_mtp_hc_head_scale,
        )

        if self.use_fused:
            from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
                ErnieFp8Linear,
            )
            from rtp_llm.models_py.modules.ernie55.fused_moe import (
                fused_rmsnorm_fp8_quant_1x128,
            )
            from rtp_llm.models_py.modules.ernie55.hc_kernels import (
                ernie_mtp_broadcast_add,
                ernie_mtp_embed_enorm_fp8_quant,
            )

            self.e_proj = ErnieFp8Linear(
                gw[W.ernie_mtp_e_proj_w],
                gw[W.ernie_mtp_e_proj_s] if W.ernie_mtp_e_proj_s in gw else None,
            )
            self.h_proj = ErnieFp8Linear(
                gw[W.ernie_mtp_h_proj_w],
                gw[W.ernie_mtp_h_proj_s] if W.ernie_mtp_h_proj_s in gw else None,
            )
            if effective_consume:
                try:
                    pop_gw = gw.pop
                except AttributeError:
                    pop_gw = None
                if callable(pop_gw):
                    for k in (
                        W.ernie_mtp_e_proj_w,
                        W.ernie_mtp_e_proj_s,
                        W.ernie_mtp_h_proj_w,
                        W.ernie_mtp_h_proj_s,
                    ):
                        pop_gw(k, None)
            self._mtp_embed_enorm_fp8_quant = ernie_mtp_embed_enorm_fp8_quant
            self._rmsnorm_fp8_quant = fused_rmsnorm_fp8_quant_1x128
            self._mtp_broadcast_add = ernie_mtp_broadcast_add

            self._enorm_weight_contig = self.enorm.weight.contiguous()
            self._hnorm_weight_contig = self.hnorm.weight.contiguous()
            mtp_stream_dtype = self.hnorm.weight.dtype
        else:
            from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear

            self.e_proj = Fp8BlockLinear(
                gw[W.ernie_mtp_e_proj_w],
                gw[W.ernie_mtp_e_proj_s] if W.ernie_mtp_e_proj_s in gw else None,
            )
            self.h_proj = Fp8BlockLinear(
                gw[W.ernie_mtp_h_proj_w],
                gw[W.ernie_mtp_h_proj_s] if W.ernie_mtp_h_proj_s in gw else None,
            )
            mtp_stream_dtype = self.e_proj.weight.dtype

        # the draft block reads layer 0 of its own weight view (the MTP
        # weight class already repoints the ckpt prefix at layer 43 and the
        # transformer_layer.* mHC tensors).  MTP streams stay BF16
        # (hybrid_stack.py:26).
        block = Ernie55Block(
            args,
            mw.weights[0],
            0,
            use_fused=self.use_fused,
            dp_ep_dispatcher=self.dp_ep_dispatcher,
            consume_weights=effective_consume,
            mega_moe_max_tokens_per_rank=mega_moe_max_tokens_per_rank,
        )
        block.stream_dtype = mtp_stream_dtype
        self.layers = torch.nn.ModuleList([block])
        self._finalize_layer_stack(effective_consume)

    def fuse_streams(
        self,
        input_ids: torch.Tensor,
        pre_hc: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse shifted token embeddings with the ``n`` conditioning streams
        ``pre_hc`` (``[T, n*dim]`` or ``[T, n, dim]``) → ``[T, n*dim]`` BF16."""
        ids = input_ids.view(-1) if input_ids.is_contiguous() else input_ids.reshape(-1)
        T = int(ids.shape[0])
        width = self.n * self.args.dim
        if pre_hc.dim() == 3:
            if tuple(pre_hc.shape) != (T, self.n, self.args.dim):
                raise ValueError(
                    f"Ernie55MtpTransformer expected pre_hc shape "
                    f"{(T, self.n, self.args.dim)}, got {tuple(pre_hc.shape)}"
                )
            pre_hc_streams = pre_hc
        elif pre_hc.dim() == 2:
            if tuple(pre_hc.shape) != (T, width):
                raise ValueError(
                    f"Ernie55MtpTransformer expected pre_hc shape {(T, width)} "
                    f"(hc_mult={self.n} * dim={self.args.dim}), "
                    f"got {tuple(pre_hc.shape)}"
                )
            pre_hc_streams = pre_hc.view(T, self.n, self.args.dim)
        else:
            raise ValueError(
                f"Ernie55MtpTransformer expected 2D or 3D pre_hc, "
                f"got shape {tuple(pre_hc.shape)}"
            )

        if self.use_fused:
            if T == 0:
                return torch.empty(
                    (0, width),
                    dtype=self.hnorm.weight.dtype,
                    device=self.embed.device,
                )
            e_scale_ue8m0 = (
                self.e_proj._deepgemm.scale_ue8m0
                if self.e_proj._deepgemm is not None
                else None
            )
            h_scale_ue8m0 = (
                self.h_proj._deepgemm.scale_ue8m0
                if self.h_proj._deepgemm is not None
                else None
            )
            e_fp8, e_scale = self._mtp_embed_enorm_fp8_quant(
                ids,
                self.embed,
                self._enorm_weight_contig,
                self.args.norm_eps,
                positions=positions,
                scale_ue8m0=e_scale_ue8m0,
            )
            e_proj_bf16 = self.e_proj.forward_quantized(e_fp8, e_scale)

            pre_hc_2d = (
                pre_hc.view(T * self.n, self.args.dim)
                if pre_hc.is_contiguous()
                else pre_hc_streams.reshape(T * self.n, self.args.dim)
            )
            h_fp8, h_scale = self._rmsnorm_fp8_quant(
                pre_hc_2d,
                self._hnorm_weight_contig,
                norm_eps=self.args.norm_eps,
                scale_ue8m0=h_scale_ue8m0,
            )
            h_proj_bf16 = self.h_proj.forward_quantized(h_fp8, h_scale)
            out_buf = (
                h_proj_bf16.view(T, width)
                if h_proj_bf16.is_contiguous()
                and h_proj_bf16.shape == (T * self.n, self.args.dim)
                else None
            )
            return self._mtp_broadcast_add(
                e_proj_bf16, h_proj_bf16, n=self.n, out=out_buf
            )

        hidden_streams = self.hnorm(pre_hc_streams.to(self.hnorm.weight.dtype))
        projected_hidden = self.h_proj(
            hidden_streams.reshape(T * self.n, self.args.dim)
        ).view(T, self.n, self.args.dim)
        if positions is not None:
            pos_1d = positions.reshape(-1)
            zero_mask = pos_1d == 0
            safe_ids = torch.where(zero_mask, torch.zeros_like(ids), ids)
            emb = F.embedding(safe_ids, self.embed)
            emb = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(emb), emb)
        else:
            emb = F.embedding(ids, self.embed)
        embedded = (
            self.e_proj(self.enorm(emb)).unsqueeze(1).expand(T, self.n, self.args.dim)
        )
        streams = (embedded + projected_hidden).reshape(T, width).contiguous()
        for layer in self.layers:
            layer.stream_dtype = streams.dtype
        return streams

    def forward(
        self,
        input_ids: torch.Tensor,
        pre_hc: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        apply_lm_head: bool = False,
        return_pre_hc: bool = False,
    ):
        T = int(input_ids.numel())
        if positions is None:
            positions = torch.arange(T, device=input_ids.device)
        if cu_seqlens is None:
            cu_seqlens = torch.tensor(
                [0, T], dtype=torch.int64, device=input_ids.device
            )
        h = self.fuse_streams(input_ids, pre_hc)
        return self._run_layers_and_head(
            h,
            T,
            positions=positions,
            cu_seqlens=cu_seqlens,
            apply_lm_head=apply_lm_head,
            return_pre_hc=return_pre_hc,
            missing_lm_head_msg="Ernie55MtpTransformer has no lm_head weight",
        )

    def decode_step(
        self,
        token_id: torch.Tensor,
        pre_hc: torch.Tensor,
        pos: int,
        caches,
        apply_lm_head: bool = False,
        return_pre_hc: bool = False,
    ):
        """Incremental decode of ONE draft token given ``pre_hc [1, n*dim]``."""
        h = self.fuse_streams(token_id.reshape(1), pre_hc)
        return self._run_layers_and_head(
            h,
            1,
            pos=pos,
            caches=caches,
            apply_lm_head=apply_lm_head,
            return_pre_hc=return_pre_hc,
            missing_lm_head_msg="Ernie55MtpTransformer has no lm_head weight",
        )
