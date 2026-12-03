"""Shared NVFP4 weight views without backend runner initialization."""

import torch

from rtp_llm.utils.model_weight import W


class Nvfp4WeightViews:
    def __init__(self, config, quant_config, weights):
        self.config = config
        self.quant_config = quant_config
        self.weights = weights
        # RTP's stacked MoE descriptor already emits [up, gate].
        self.w1 = weights[W.moe_w1].contiguous().view(torch.int64)
        self.w2 = weights[W.moe_w2].contiguous().view(torch.int64)
        self.block_scales = (
            weights[W.moe_s1].contiguous().view(torch.int32),
            weights[W.moe_s2].contiguous().view(torch.int32),
        )
        self.ep_size = config.ep_size
        self.ep_rank = config.ep_rank
        pc = getattr(config, "parallelism_config", None)
        # EP already partitions routed experts; FFN TP also covers shared weights.
        pure_tp = pc is not None and self.ep_size == 1
        self.tp_size = pc.get_ffn_tp_size() if pure_tp else 1
        self.tp_rank = pc.get_ffn_tp_rank() if pure_tp else 0

    def cutlass_quant_scales(self):
        weights = self.weights
        model_quant = getattr(
            getattr(self.config, "model_config", None), "quant_config", None
        )
        allow_per_expert_input_scale = bool(
            model_quant is not None and model_quant.is_quanted()
        )
        for name in (W.moe_w1_i_s, W.moe_w2_i_s):
            scale = weights[name]
            if (
                not bool(torch.isfinite(scale).all())
                or not bool((scale > 0).all())
                or (
                    not allow_per_expert_input_scale
                    and not bool((scale == scale.flatten()[0]).all())
                )
            ):
                raise ValueError(
                    "CUTLASS online NVFP4 requires uniform finite positive activation scales"
                )
        w1_input_scale = weights[W.moe_w1_i_s].amax()
        w2_input_scale = weights[W.moe_w2_i_s].amax()
        return [
            w1_input_scale.reciprocal(),
            self.block_scales[0],
            (w1_input_scale * weights[W.moe_w1_s2].reshape(-1)).contiguous(),
            w2_input_scale.reciprocal(),
            self.block_scales[1],
            (w2_input_scale * weights[W.moe_w2_s2].reshape(-1)).contiguous(),
        ]
