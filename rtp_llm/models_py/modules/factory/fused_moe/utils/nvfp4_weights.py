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
            weights[W.moe_s1].view(torch.int32),
            weights[W.moe_s2].view(torch.int32),
        )
        self.ep_size = config.ep_size
        self.ep_rank = config.ep_rank
        pc = getattr(config, "parallelism_config", None)
        # EP already partitions routed experts; FFN TP also covers shared weights.
        pure_tp = pc is not None and self.ep_size == 1
        self.tp_size = pc.get_ffn_tp_size() if pure_tp else 1
        self.tp_rank = pc.get_ffn_tp_rank() if pure_tp else 0

    def cutlass_quant_scales(self):
        quant_scales = []
        for input_name, outer_name, block_scale in (
            (W.moe_w1_i_s, W.moe_w1_s2, self.block_scales[0]),
            (W.moe_w2_i_s, W.moe_w2_s2, self.block_scales[1]),
        ):
            input_scale = self.weights[input_name].reshape(-1)
            if not bool((torch.isfinite(input_scale) & (input_scale > 0)).all()):
                raise ValueError(
                    "CUTLASS NVFP4 requires finite positive activation scales"
                )
            # FlashInfer selects shared or per-expert quantization from the
            # rank of each projection's activation scale tensor.
            if bool((input_scale == input_scale[0]).all()):
                input_global_scale = input_scale[0].reciprocal()
            else:
                input_global_scale = input_scale.reciprocal()
            gemm_alpha = input_scale * self.weights[outer_name].reshape(-1)
            quant_scales.extend((input_global_scale, block_scale, gemm_alpha))
        return quant_scales
