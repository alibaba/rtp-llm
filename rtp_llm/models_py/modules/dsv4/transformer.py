"""DeepSeek-V4 standalone Transformer: embed -> hc-expand -> Blocks -> hc_head -> lm_head."""

import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.decode.decode_attn_metadata import (
        DSv4DecodeAttnMetadata,
    )

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.base.common.embedding import EmbeddingTorch
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.block import Block
from rtp_llm.models_py.modules.dsv4.cp import CPContext, build_cp_context
from rtp_llm.models_py.modules.dsv4.hc import (
    build_hc_head,
    copy_2d_buffer,
    mhc_mean_copy,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    synchronized_moe_chunk_plan,
)


def _default_compress_ratios() -> List[int]:
    return [0, 0] + [4, 128] * 20 + [4, 0]


@dataclass
class V4Args:
    vocab_size: int = 129280
    dim: int = 4096
    n_heads: int = 64
    n_layers: int = 43
    n_mtp_layers: int = 1
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    kernel_tokens_per_block: int = 128
    compress_ratios: List[int] = field(default_factory=_default_compress_ratios)
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    original_seq_len: int = 65536
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    moe_inter_dim: int = 2048
    n_routed_experts: int = 256
    n_physical_experts: Optional[int] = None
    n_shared_experts: int = 1
    moe_strategy: str = "auto"
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    n_hash_layers: int = 3
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-6
    max_batch_size: int = 4
    max_seq_len: int = 4096
    max_tokens_per_rank: int = 8192
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    world_size: int = 1
    world_rank: int = 0
    is_decode_role: bool = False
    commit_only: bool = False
    fp8_kv_cache: bool = True
    skip_python_lm_head: bool = False


def _block_kwargs(
    layer_id: int, args: V4Args, layer_weights=None, commit_only: bool = False
) -> Dict:
    return {
        "layer_id": layer_id,
        "dim": args.dim,
        "n_heads": args.n_heads,
        "q_lora_rank": args.q_lora_rank,
        "head_dim": args.head_dim,
        "rope_head_dim": args.rope_head_dim,
        "o_lora_rank": args.o_lora_rank,
        "o_groups": args.o_groups,
        "window_size": args.window_size,
        "compress_ratio": args.compress_ratios[layer_id],
        "compress_rope_theta": args.compress_rope_theta,
        "rope_theta": args.rope_theta,
        "rope_factor": args.rope_factor,
        "beta_fast": args.beta_fast,
        "beta_slow": args.beta_slow,
        "original_seq_len": args.original_seq_len,
        "max_batch_size": args.max_batch_size,
        "max_seq_len": args.max_seq_len,
        "index_n_heads": args.index_n_heads,
        "index_head_dim": args.index_head_dim,
        "index_topk": args.index_topk,
        "moe_inter_dim": args.moe_inter_dim,
        "n_routed_experts": args.n_routed_experts,
        "n_physical_experts": args.n_physical_experts,
        "n_activated_experts": args.n_activated_experts,
        "n_shared_experts": args.n_shared_experts,
        "moe_strategy": args.moe_strategy,
        "score_func": args.score_func,
        "route_scale": args.route_scale,
        "swiglu_limit": args.swiglu_limit,
        "n_hash_layers": args.n_hash_layers,
        "vocab_size": args.vocab_size,
        "hc_mult": args.hc_mult,
        "hc_sinkhorn_iters": args.hc_sinkhorn_iters,
        "hc_eps": args.hc_eps,
        "norm_eps": args.norm_eps,
        "tp_size": args.tp_size,
        "tp_rank": args.tp_rank,
        "ep_size": args.ep_size,
        "ep_rank": args.ep_rank,
        "world_size": args.world_size,
        "world_rank": args.world_rank,
        "max_tokens_per_rank": args.max_tokens_per_rank,
        "is_decode_role": args.is_decode_role,
        "fp8_kv_cache": args.fp8_kv_cache,
        "layer_weights": layer_weights,
        "commit_only": commit_only,
    }


def _build_block(
    layer_id: int,
    args: V4Args,
    layer_weights: Optional[Dict[str, torch.Tensor]] = None,
    commit_only: bool = False,
) -> Block:
    return Block(
        **_block_kwargs(layer_id, args, layer_weights, commit_only=commit_only)
    )


def _copy_mtp_buf(
    buf: Optional[torch.Tensor], attr_name: str, flat: torch.Tensor
) -> Optional[int]:
    if buf is None:
        return None
    rows = int(flat.size(0))
    assert rows <= buf.size(0), f"{attr_name} overflow: T={rows} > cap={buf.size(0)}"
    copy_2d_buffer(flat, buf, rows=rows)
    return rows


class V4Transformer(nn.Module):
    """V4 forward with framework-provided parallelism and weights."""

    _cp_info = None
    _cp_size, _cp_rank, _kv_cache_sharded = 1, 0, False
    _dsv4_prefill_fast_layer_calls_ready: bool = False
    _dsv4_prefill_fast_layer_calls = None
    fp8_kv_cache: bool = False

    def __init__(self, args: V4Args, mw):
        super().__init__()
        self.args, self.max_seq_len, self.hc_mult = args, args.max_seq_len, args.hc_mult
        co = self.commit_only = bool(args.commit_only)
        self.fp8_kv_cache = args.fp8_kv_cache
        from rtp_llm.utils.model_weight import W

        gw = mw.global_weights
        self._mega_csa_runtime = None
        self._mega_decode_enabled, emb_w = False, None
        if not co:
            emb_w = gw[W.embedding]
            if any(args.compress_ratios[: args.n_layers]):
                from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import (
                    mega_decode_unavailable_reason,
                )

                reason = mega_decode_unavailable_reason(args, emb_w.device)
                self._mega_decode_enabled = reason is None
                msg = (
                    f"enabled (dim={args.dim})"
                    if reason is None
                    else f"unavailable: {reason}"
                )
                logging.info("DSV4 Mega decode %s", msg)

        self.layers = nn.ModuleList(
            _build_block(i, args, mw.weights[i], commit_only=co)
            for i in range(args.n_layers)
        )
        assert args.n_mtp_layers == 0, "V4Transformer does not host MTP layers"
        if co:
            self.embed = self.norm = self.head_weight = self.head_hc = None
        else:
            assert emb_w is not None
            self.embed = EmbeddingTorch(emb_w)
            self.norm = RMSNorm(gw[W.final_ln_gamma], args.norm_eps)
            if self._mega_decode_enabled:
                from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import (
                    MegaCSARuntime,
                )

                rt = self._mega_csa_runtime = MegaCSARuntime()
                for lid, layer in enumerate(self.layers):
                    layer.enable_mega_csa(rt, mw.weights[lid])
                    layer.enable_mega_hca(rt, mw.weights[lid])
            hw = self.head_weight = None if args.skip_python_lm_head else gw[W.lm_head]
            if hw is not None and hw.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"DSV4 lm_head must be FP32/BF16, got {hw.dtype}")
            hfn, hbase, hsc = (
                gw[W.v4_hc_head_fn],
                gw[W.v4_hc_head_base],
                gw[W.v4_hc_head_scale],
            )
            hkw = dict(
                dim=args.dim,
                hc_mult=args.hc_mult,
                norm_eps=args.norm_eps,
                hc_eps=args.hc_eps,
            )
            self.head_hc = build_hc_head(hfn, hbase, hsc, **hkw)

        self.register_buffer("_mtp_hidden_buffer", None, persistent=False)
        self.register_buffer("_mtp_last_hidden_buffer", None, persistent=False)
        self._mtp_hidden_valid_tokens = self._mtp_last_hidden_valid_tokens = 0
        self._prefill_ws_q_rows = self._prefill_ws_q_dim = 0
        self._prefill_ws_full_rows = self._prefill_ws_main_w = (
            self._prefill_ws_idx_w
        ) = 0
        self.capture_aux_hidden_layer_ids: tuple[int, ...] = ()

    def set_aux_hidden_capture_layer_ids(self, layer_ids: Sequence[int]) -> None:
        cids, n = tuple(int(lid) for lid in layer_ids), len(self.layers)
        if len(set(cids)) != len(cids) or any(not 0 <= i < n for i in cids):
            raise ValueError(f"Invalid DSpARK aux capture layer ids: {cids}")
        self.capture_aux_hidden_layer_ids = cids

    def capture_aux_hidden(self, layer_id: int, hidden: torch.Tensor) -> None:
        try:
            seg = self.capture_aux_hidden_layer_ids.index(layer_id)
        except ValueError:
            return
        buf = self._mtp_hidden_buffer
        assert buf is not None, "DSpARK aux capture requires shared _mtp_hidden_buffer"
        hm, dim = int(hidden.size(-2)), int(hidden.size(-1))
        rows = int(hidden.numel() // max(hm * dim, 1))
        assert (seg + 1) * dim <= buf.size(1) and rows <= buf.size(0)
        mhc_mean_copy(hidden, buf, col_offset=seg * dim, rows=rows, dim=dim)

    def _note_aux_hidden_rows(self, rows: int, is_cuda_graph: bool) -> None:
        b = self._mtp_hidden_buffer
        assert b is not None and rows <= b.size(0)
        if not is_cuda_graph:
            self._mtp_hidden_valid_tokens = int(rows)

    def _bind_runtime_buffers(self, buf: Optional[torch.Tensor]) -> None:
        self.register_buffer("_mtp_hidden_buffer", buf, persistent=False)

    def _bind_prefill_workspace_dims(
        self, qr: int, qd: int, fr: int, mw: int, iw: int
    ) -> None:
        self._prefill_ws_q_rows, self._prefill_ws_q_dim = int(qr), int(qd)
        self._prefill_ws_full_rows = int(fr)
        self._prefill_ws_main_w, self._prefill_ws_idx_w = int(mw), int(iw)

    def _allocate_mtp_last_hidden_buffer(self, device, token_capacity: int) -> None:
        cap, buf = int(token_capacity), self._mtp_last_hidden_buffer
        assert cap > 0, cap
        if buf is None or int(buf.size(0)) < cap:
            cols = self.args.hc_mult * self.args.dim
            t = torch.empty(cap, cols, dtype=torch.bfloat16, device=device)
            self.register_buffer("_mtp_last_hidden_buffer", t, persistent=False)

    def _write_mtp_hidden_buffer(self, flat: torch.Tensor, is_cuda_graph: bool) -> None:
        rows = _copy_mtp_buf(self._mtp_hidden_buffer, "_mtp_hidden_buffer", flat)
        if rows is not None and not is_cuda_graph:
            self._mtp_hidden_valid_tokens = rows

    def _write_mtp_last_hidden_buffer(self, flat: torch.Tensor) -> None:
        rows = _copy_mtp_buf(
            self._mtp_last_hidden_buffer, "_mtp_last_hidden_buffer", flat
        )
        if rows is not None:
            self._mtp_last_hidden_valid_tokens = rows

    def set_cp_info(
        self, cp_info, cp_size: int, cp_rank: int, kv_cache_sharded: bool = False
    ) -> None:
        self._cp_info, self._cp_size = copy.copy(cp_info), int(cp_size)
        self._cp_rank, self._kv_cache_sharded = int(cp_rank), bool(kv_cache_sharded)

    def _propagate_cp_ctx(self, cp_ctx: Optional[CPContext]) -> None:
        for layer in self.layers:
            attn = layer.attn
            if attn is None:
                continue
            attn.set_cp_ctx(cp_ctx)
            if attn.compressor is not None:
                attn.compressor.set_cp_ctx(cp_ctx)
            idx = attn.indexer
            if idx is not None:
                idx.set_cp_ctx(cp_ctx)
                if idx.compressor is not None:
                    idx.compressor.set_cp_ctx(cp_ctx)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)

    def _hc_head_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_hc.head(x)

    def begin_decode(self, attn_metadata: object) -> None:
        if self._mega_csa_runtime is not None:
            self._mega_csa_runtime.begin_decode(attn_metadata)

    @torch.inference_mode()
    def forward_decode(
        self,
        input_ids: torch.Tensor,  # [T_total] int (== [B] for q_len=1)
        attn_metadata: "DSv4DecodeAttnMetadata",  # type: ignore[name-defined]
        kv_cache=None,
    ) -> torch.Tensor:
        """Decode-only forward.

        Returns ``hidden [T_total, dim]`` (caller applies lm_head).
        Prefill ``forward`` is untouched — PD-disagg later splits cleanly.
        """
        B = attn_metadata.batch_size
        q_len = attn_metadata.q_len_per_req
        if input_ids.dim() == 1:
            input_ids_2d = input_ids.view(B, q_len)
        else:
            input_ids_2d = input_ids
        h = self.embed(input_ids_2d)  # [B, q_len, dim]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)  # [B, q_len, hc, dim]
        begin_decode = getattr(self, "begin_decode", None)
        if begin_decode is not None:
            begin_decode(attn_metadata)
        layer_forward_range = _profiler.make_layer_forward_range()
        for layer_idx, layer in enumerate(self.layers):
            with layer_forward_range(layer_idx):
                h = layer.forward_decode(
                    h,
                    attn_metadata,
                    input_ids_2d,
                    kv_cache=kv_cache,
                    expert_load=None,
                )
        h = self._hc_head_reduce(h)  # [B, q_len, dim]
        # Framework RMSNorm wants 2D — flatten to [T_total, dim] and
        # return that directly (the next reshape would no-op anyway).
        return self.norm(h.reshape(B * q_len, self.args.dim))

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos=0,
        apply_lm_head: bool = True,
        kv_cache=None,
        block_tables_by_type=None,
        sequence_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standalone forward.

        Returns:
          if apply_lm_head: logits of LAST token [B, vocab_size] (official behavior)
          else:            pre-lm-head hidden state of ALL tokens [B, S, d] — for
                           framework wrapper which applies lm_head externally

        Empty-batch contract: when ``input_ids`` has zero tokens (S=0),
        every downstream module — ``apply_rotary_emb`` in particular,
        which does ``view_as_complex`` on an S=0 unflatten — would
        crash.  Under DP/EP the framework routinely issues forwards to
        ranks that have no local work to do; short-circuit with a
        correctly-shaped empty output so those ranks still participate
        in any collective that other ranks trigger (DeepEP dispatch,
        all_reduce, etc.).
        """
        B = input_ids.size(0)
        S = input_ids.size(1) if input_ids.dim() > 1 else input_ids.size(0)
        # S=0 short-circuit only applies for TP=EP=1.  With ep_size>1,
        # DeepEP dispatch/combine are collectives that ALL ranks must
        # enter together, even the ones with zero local tokens — else
        # the missing rank's absence deadlocks the buffer with "CPU
        # recv timeout".  The caller is responsible for clamping /
        # padding ``start_pos`` so downstream indexing stays in range
        # (see ``DeepSeekV4Model.forward``); individual layers are
        # empty-batch-safe (``apply_rotary_emb`` and the sparse-attn
        # path both short-circuit on zero-element inputs).
        if S == 0 and self.args.ep_size <= 1:
            # No nn.Parameter anymore — pull device from a known-bound tensor.
            device = self.embed.weight.device
            if apply_lm_head:
                return torch.zeros(
                    (B, self.head_weight.size(0)), dtype=torch.float32, device=device
                )
            return torch.zeros(
                (B, 0, self.args.dim), dtype=torch.bfloat16, device=device
            )

        # Build + propagate CP context once per forward.  When CP is
        # active (set_cp_info previously called with a real cp_info +
        # cp_size>1 + this is a prefill step), every layer's attn /
        # compressor / indexer gets a fresh CPContext with the derived
        # global_positions + unpad_restore tensors.  Otherwise we clear
        # any stale context with None so the modules fall through to
        # the single-rank path unchanged.
        _cp_info = getattr(self, "_cp_info", None)
        _cp_size = getattr(self, "_cp_size", 1)
        _cp_rank = getattr(self, "_cp_rank", 0)
        cp_ctx: Optional[CPContext] = None
        if _cp_info is not None and _cp_size > 1 and start_pos == 0 and S > 0:
            device = input_ids.device
            cp_ctx = build_cp_context(
                _cp_info,
                _cp_size,
                _cp_rank,
                S,
                device,
                kv_cache_sharded=bool(getattr(self, "_kv_cache_sharded", False)),
            )
        self._propagate_cp_ctx(cp_ctx)

        h = self.embed(input_ids)  # [B, S, d]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)  # [B, S, hc, d]

        # Bridge to flat Block.forward(x:[T,hc,d], input_ids:[T], positions:[T],
        # cu_seqlens:[B+1]). Standalone tests run with B==1; we flatten before
        # the loop and restore at the end so the hc_head_reduce / norm paths
        # below see the original [B, S, hc, d] shape.
        assert B == 1, (
            f"V4Transformer.forward standalone path expects B==1; got B={B}. "
            "Production inference goes through prefill/forward.py::forward_layers, "
            "which already handles multi-request via cu_seqlens."
        )
        h_flat = h.squeeze(0)  # [S, hc, d]
        input_ids_flat = input_ids.squeeze(0)  # [S]
        _start_pos_int = (
            int(start_pos)
            if isinstance(start_pos, int)
            else int(start_pos.view(-1)[0].item())
        )
        positions = _start_pos_int + torch.arange(
            S, device=input_ids.device, dtype=torch.int64
        )  # [S]
        cu_seqlens = torch.tensor(
            [0, S], dtype=torch.int64, device=input_ids.device
        )  # [2]
        layer_forward_range = _profiler.make_layer_forward_range()
        with synchronized_moe_chunk_plan(self.layers, S, input_ids.device):
            for li, layer in enumerate(self.layers):
                with layer_forward_range(li):
                    h_flat = layer(
                        h_flat,
                        input_ids_flat,
                        positions,
                        cu_seqlens,
                        kv_cache=kv_cache,
                        block_tables_by_type=block_tables_by_type,
                        expert_load=None,
                    )
        h = h_flat.unsqueeze(0)  # [1, S, hc, d]
        h = self._hc_head_reduce(h)  # [B, S, d]
        # Framework RMSNorm wants 2D; collapse [B, S, d] → [B*S, d] and view back.
        bsz, seq, dim_ = h.shape
        h = self.norm(h.reshape(bsz * seq, dim_)).view(bsz, seq, dim_)

        if apply_lm_head:
            # Match h dtype to head_weight so F.linear works regardless of
            # load-time dtype (bf16 when enable_fp32_lm_head=False, f32
            # otherwise).  Final cast to f32 keeps logits dtype stable for
            # callers that feed into f32 sampling / softmax.
            return F.linear(
                h[:, -1].to(self.head_weight.dtype), self.head_weight
            ).float()
        return h
