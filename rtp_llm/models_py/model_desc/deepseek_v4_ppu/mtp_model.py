"""PPU MTP projections and hidden-shard embedding fusion."""

import torch

from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.deepseek_v4_mtp_model import DeepSeekV4MtpModel
from rtp_llm.models_py.model_desc.deepseek_v4_ppu.model import PpuDeepSeekV4Model
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4.ppu.utils import _v4_fp8_linear
from rtp_llm.utils.model_weight import W


class PpuDeepSeekV4MtpModel(DeepSeekV4MtpModel, PpuDeepSeekV4Model):
    _mtp_input_fusion = None

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        gw, eps, pp = (
            weights.global_weights,
            float(self._v4_args.norm_eps),
            self._platform_provider,
        )
        self.enorm, self.hnorm = RMSNorm(gw[W.v4_mtp_enorm], eps), RMSNorm(
            gw[W.v4_mtp_hnorm], eps
        )
        ep_w, ep_s = gw[W.v4_mtp_e_proj_w], gw[W.v4_mtp_e_proj_s]
        hp_w, hp_s = gw[W.v4_mtp_h_proj_w], gw[W.v4_mtp_h_proj_s]
        self.e_proj = _v4_fp8_linear(ep_w, ep_s, platform_provider=pp)
        self.h_proj = _v4_fp8_linear(hp_w, hp_s, platform_provider=pp)
        self._mtp_input_fusion = pp.build_mtp_input_fusion(
            self.enorm, self.hnorm, self.e_proj, self.h_proj
        )

    def _embed_mtp_inputs(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.v4._embed(input_ids).contiguous()

    def _build_fused(self, input_ids, pre_hc, positions):
        fusion = self._mtp_input_fusion
        if fusion is not None and (
            pre_hc.shape[0] <= self._mtp_fusion_chunk_tokens()
            or torch.cuda.is_current_stream_capturing()
        ):
            embeds = self._embed_mtp_inputs(input_ids)
            fused = fusion(embeds, pre_hc, positions)
            if fused is not None:
                return fused
            return self._fuse_chunk(input_ids, pre_hc, positions, embeds=embeds)
        return super()._build_fused(input_ids, pre_hc, positions)
