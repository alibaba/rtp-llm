"""DeepSeek-V4 MTP draft model."""

from __future__ import annotations

from typing import Any, Optional

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.deepseek_v4_model import (
    DeepSeekV4Model,
    Dsv4SharedRuntimeBufferStore,
)
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4.chunk_env import (
    DEFAULT_DSV4_CHUNK_TOKENS,
    dsv4_chunk_tokens_from_env,
)
from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear
from rtp_llm.utils.model_weight import W


class DeepSeekV4MtpModel(DeepSeekV4Model):
    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        skw = dict(
            max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config
        )
        skw["py_hw_kernel_config"] = py_hw_kernel_config
        super().__init__(model_config, parallelism_config, weights, moe_config, **skw)
        Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
        self._v4_args.n_hash_layers = 0
        cr = self._v4_args.compress_ratios
        self._v4_args.compress_ratios = [int(cr[0])] if cr else [0]
        self.enorm = self.hnorm = self.e_proj = self.h_proj = None

    def _resolve_mtp_last_hidden_token_capacity(self) -> Optional[int]:
        if self._is_decode_role:
            return None
        return max(self._max_context_batch_size, self._max_generate_batch_size, 1)

    def _should_capture_cuda_graph(self, attn, is_target_verify: bool) -> bool:
        del attn, is_target_verify
        return True

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        return True

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        gw, eps = weights.global_weights, float(self._v4_args.norm_eps)
        self.enorm = RMSNorm(gw[W.v4_mtp_enorm], eps)
        self.hnorm = RMSNorm(gw[W.v4_mtp_hnorm], eps)
        self.e_proj = _v4_fp8_linear(gw[W.v4_mtp_e_proj_w], gw[W.v4_mtp_e_proj_s])
        self.h_proj = _v4_fp8_linear(gw[W.v4_mtp_h_proj_w], gw[W.v4_mtp_h_proj_s])

    def _apply_proj(self, layer, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            return layer(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)
        return layer(x)

    def _mtp_fusion_chunk_tokens(self) -> int:
        return dsv4_chunk_tokens_from_env(
            "DSV4_MTP_FUSION_CHUNK_TOKENS", DEFAULT_DSV4_CHUNK_TOKENS, min_value=1
        )

    def _embed_mtp_inputs(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.v4.embed(input_ids)

    def _fuse_chunk(
        self, input_ids, pre_hc, positions, *, embeds: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        t, hc, dim = pre_hc.shape
        if embeds is None:
            embeds = self._embed_mtp_inputs(input_ids)
        embeds = torch.where(
            positions.reshape(-1, 1) == 0, torch.zeros_like(embeds), embeds
        )
        h_n = self.hnorm(pre_hc.reshape(-1, dim)).view(t, hc, dim)
        return self._apply_proj(self.h_proj, h_n) + self._apply_proj(
            self.e_proj, self.enorm(embeds)
        ).unsqueeze(1)

    def _build_fused(self, input_ids, pre_hc, positions) -> torch.Tensor:
        assert self.enorm is not None and self.hnorm is not None
        assert self.e_proj is not None and self.h_proj is not None
        total, chunk = pre_hc.shape[0], self._mtp_fusion_chunk_tokens()
        if total > chunk and not torch.cuda.is_current_stream_capturing():
            ids_1d, pos_1d = input_ids.reshape(-1), positions[:total]
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                chunk_out = self._fuse_chunk(
                    ids_1d[start:end], pre_hc[start:end], pos_1d[start:end]
                )
                pre_hc[start:end].copy_(chunk_out)
            return pre_hc
        return self._fuse_chunk(input_ids, pre_hc, positions)

    def _pre_hc_from_inputs(self, inputs, total: int) -> torch.Tensor:
        pre_in = inputs.input_hiddens
        if pre_in is None or pre_in.numel() == 0:
            raise RuntimeError("DeepSeekV4MtpModel expected input_hiddens")
        hc, dim = int(self._v4_args.hc_mult), int(self._v4_args.dim)
        pre_hc = pre_in.reshape(-1, pre_in.size(-1))
        if int(pre_hc.size(-1)) != hc * dim or pre_hc.size(0) < total:
            raise RuntimeError(
                f"MTP invalid input_hiddens {tuple(pre_hc.shape)} vs {total}x{hc * dim}"
            )
        return (
            pre_hc[:total].view(total, hc, dim).to(device=self.v4.embed.weight.device)
        )

    def _prepare_decode_hidden(
        self, input_ids: torch.Tensor, meta: Any
    ) -> torch.Tensor:
        bsz, q_len = int(meta.batch_size), int(meta.q_len_per_req)
        tot = bsz * q_len
        pre = self._pre_hc_from_inputs(self._cur_inputs, tot)
        out = self._build_fused(input_ids.reshape(-1), pre, meta.position_ids[:tot])
        return out.view(bsz, q_len, int(self._v4_args.hc_mult), int(self._v4_args.dim))

    def _prepare_prefill_hidden(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        tot = int(input_ids.numel())
        pre = self._pre_hc_from_inputs(self._cur_inputs, tot)
        return self._build_fused(input_ids.reshape(-1), pre, positions[:tot])

    def forward(self, inputs, fmha_impl: Any = None):
        self._cur_inputs = inputs
        try:
            return super().forward(inputs, fmha_impl)
        finally:
            self._cur_inputs = None


__all__ = ["DeepSeekV4MtpModel"]
