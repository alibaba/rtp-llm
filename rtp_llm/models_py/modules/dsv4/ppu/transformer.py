"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

import torch
import torch.nn as nn

from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.base.common.embedding import EmbeddingTorch
from rtp_llm.models_py.modules.dsv4 import transformer as _base_tf
from rtp_llm.models_py.modules.dsv4.ppu.block import Block
from rtp_llm.models_py.modules.dsv4.ppu.hc.factory import build_hc_head
from rtp_llm.models_py.modules.dsv4.ppu.tp_norm import tp_gather_hidden, tp_rms_norm

V4Args, _BaseV4Transformer = _base_tf.V4Args, _base_tf.V4Transformer


class V4Transformer(_BaseV4Transformer):
    _cp_info = None
    _cp_size, _cp_rank, _kv_cache_sharded = 1, 0, False

    def __init__(self, args: V4Args, mw, platform_provider: object = None):
        super(_BaseV4Transformer, self).__init__()
        if platform_provider is None:
            raise ValueError("PPU transformer requires an instance-owned provider")
        prov = self.platform_provider = platform_provider
        a = self.args = args
        self.max_seq_len, self.hc_mult = a.max_seq_len, a.hc_mult
        co = self.commit_only = bool(a.commit_only)
        self.fp8_kv_cache = a.fp8_kv_cache
        from rtp_llm.utils.model_weight import W

        gw = mw.global_weights
        bkw = _base_tf._block_kwargs
        self.layers = nn.ModuleList(
            prov.build_block(
                Block,
                **bkw(i, a, mw.weights[i], commit_only=co),
                platform_provider=prov,
            )
            for i in range(a.n_layers)
        )
        assert a.n_mtp_layers == 0, "V4Transformer does not host MTP layers"
        if co:
            self.embed = self.norm = self.head_weight = self.head_hc = None
        else:
            self.embed = EmbeddingTorch(gw[W.embedding])
            self.norm = RMSNorm(gw[W.final_ln_gamma], a.norm_eps)
            hw = self.head_weight = None if a.skip_python_lm_head else gw[W.lm_head]
            if hw is not None and hw.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"DSV4 lm_head must be FP32 or BF16, got {hw.dtype}")
            hkw = dict(dim=a.dim, hc_mult=a.hc_mult, norm_eps=a.norm_eps)
            hkw.update(hc_eps=a.hc_eps, tp_size=a.tp_size, tp_rank=a.tp_rank)
            self.head_hc = build_hc_head(
                gw[W.v4_hc_head_fn],
                gw[W.v4_hc_head_base],
                gw[W.v4_hc_head_scale],
                **hkw,
                platform_provider=prov,
            )

        self.register_buffer("_mtp_hidden_buffer", None, persistent=False)
        self.register_buffer("_mtp_last_hidden_buffer", None, persistent=False)
        self._mtp_hidden_valid_tokens = self._mtp_last_hidden_valid_tokens = 0
        self._prefill_ws_q_rows = self._prefill_ws_q_dim = 0
        self._prefill_ws_full_rows = self._prefill_ws_main_w = 0
        self._prefill_ws_idx_w = 0
        self.capture_aux_hidden_layer_ids: tuple[int, ...] = ()

    def begin_decode(self, attn_metadata: object) -> None:
        del attn_metadata


class PpuV4Transformer(V4Transformer):
    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed tokens and restore the replicated global hidden dimension."""
        h, tp, dim = self.embed(input_ids), self.args.tp_size, self.args.dim
        if tp > 1 and h.shape[-1] != dim:
            h = tp_gather_hidden(h, tp_size=tp)
        if h.shape[-1] != dim:
            raise ValueError(
                f"DSV4 embedding hidden size must be {dim}, got {h.shape[-1]}"
            )
        return h

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Apply final global RMSNorm and restore the full hidden dimension."""
        a = self.args
        n = tp_rms_norm(
            self.norm, x, tp_size=a.tp_size, tp_rank=a.tp_rank, global_dim=a.dim
        )
        return n if n.shape[-1] == a.dim else tp_gather_hidden(n, tp_size=a.tp_size)
