import copy
import fnmatch
import functools
import re
from typing import Any, Dict, List, Optional, Union

import torch

from rtp_llm.config.quant_config import (
    ModelOptFp4Config,
    QuantizationConfig,
    W4a8Mxfp4QuantConfig,
)
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    MoeAtomicWeight,
    PreShardedTensor,
)
from rtp_llm.model_loader.linear_attn_weight import (
    LinearAttnAtomicWeight,
    split_out_linear_t,
    split_qkvz_t,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CompositeWeight,
    QuantWeight,
    WeightModule,
)

from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0,
    identity,
    is_v4_weight,
    max_scalar,
    pad,
    pad_w13,
    sp_0,
    sp_0_w13,
    sp_head_s_gemm_a4,
    sp_head_s_gemm_a4_group,
    sp_id,
    sp_neg1,
    stack_,
    stack_moe_w1,
    stack_moe_w1_s2,
)
from rtp_llm.utils.util import check_with_info

B_SUFFIX = ".bias"
ACT_S_SUFFIX = ".input_scale"
W_SUFFIX = ".weight"
QW_SUFFIX = ".weight"
QS_SUFFIX = ".weight_scale"
QS_2_SUFFIX = ".weight_scale_2"
_FP8_E4M3_MAX = 448.0


def _rescale_fp4_component_scale(
    scale_tensor: torch.Tensor, scale2_ratio: Union[float, torch.Tensor]
) -> torch.Tensor:
    """Rescale component NVFP4 E4M3 local scales to share the merged global weight_scale_2."""
    if isinstance(scale2_ratio, torch.Tensor):
        rescaled = scale_tensor.float() * scale2_ratio.to(
            device=scale_tensor.device, dtype=torch.float32
        )
    else:
        rescaled = scale_tensor.float() * float(scale2_ratio)
    return rescaled.clamp(min=0.0, max=_FP8_E4M3_MAX).to(scale_tensor.dtype)


def _load_dense_merged_fp4_scales(
    scale: AtomicWeight,
    scale_2: AtomicWeight,
    tensor_source: TensorSource,
    layer_id: Optional[int],
    device: str,
    load_config: LoadConfig,
) -> Dict[str, torch.Tensor]:
    """Load merged dense NVFP4 weight_scale/weight_scale_2, aligning sub-scales to max_s2."""
    scale2_dtype = scale_2.data_type if scale_2.data_type is not None else torch.float32
    raw_s2_list: List[torch.Tensor] = []
    for s2_ckpt in scale_2.weights:
        s2_name = s2_ckpt.tensor_name(layer_id)
        s2_vals = [
            x.to(device) for x in tensor_source.load_tensor(s2_name, scale2_dtype)
        ]
        raw_s2_list.append(s2_ckpt.merge_fun(s2_vals).to(device).to(scale2_dtype))

    merged_s2 = scale_2.process_fun(raw_s2_list).to(device).to(scale2_dtype)
    max_s2_val = float(merged_s2.float().reshape(()).item())

    scale_dtype = (
        scale.data_type if scale.data_type is not None else load_config.compute_dtype
    )
    rescaled_s_list: List[torch.Tensor] = []
    for scale_ckpt, s2_t in zip(scale.weights, raw_s2_list):
        s_name = scale_ckpt.tensor_name(layer_id)
        s_vals = [
            (
                x.unsqueeze(-1).to(device)
                if "scale" in s_name and x.dim() == 1
                else x.to(device)
            )
            for x in tensor_source.load_tensor(s_name, scale_dtype)
        ]
        s_t = scale_ckpt.merge_fun(s_vals).to(device).to(scale_dtype)
        s2_val = float(s2_t.float().reshape(()).item())
        if max_s2_val > 0.0 and s2_val != max_s2_val:
            s_t = _rescale_fp4_component_scale(s_t, s2_val / max_s2_val)
        rescaled_s_list.append(s_t)

    merged_scale = scale.process_fun(rescaled_s_list).to(device).to(scale_dtype)
    return {scale.name: merged_scale, scale_2.name: merged_s2}


def _load_and_rescale_moe_w1_fp4_scales(
    raw_tensors: Dict[str, Any],
    scale: AtomicWeight,
    scale_2: AtomicWeight,
    tensor_source: TensorSource,
    layer_id: Optional[int],
    device: str,
    load_config: LoadConfig,
) -> Dict[str, Any]:
    """Load MoE gate/up weight_scale_2 once and rescale stacked NVFP4 E4M3 scales if they differ."""
    scale2_dtype = scale_2.data_type if scale_2.data_type is not None else torch.float32
    gate_loader = MoeAtomicWeight(
        scale_2.name,
        [scale_2.weights[0]],
        stack_,
        data_type=scale2_dtype,
        config=scale_2.config,
    )
    up_loader = MoeAtomicWeight(
        scale_2.name,
        [scale_2.weights[1]],
        stack_,
        data_type=scale2_dtype,
        config=scale_2.config,
    )
    gate_s2 = gate_loader._load_raw_tensor(
        tensor_source, layer_id, device, load_config
    )[scale_2.name]
    up_s2 = up_loader._load_raw_tensor(tensor_source, layer_id, device, load_config)[
        scale_2.name
    ]
    merged_s2 = (
        scale_2.process_fun(list(gate_s2.unbind(0)) + list(up_s2.unbind(0)))
        .to(device)
        .to(scale2_dtype)
    )
    updates: Dict[str, Any] = {scale_2.name: merged_s2}

    if scale.name not in raw_tensors:
        return updates
    raw_scale = raw_tensors[scale.name]
    is_presharded = isinstance(raw_scale, PreShardedTensor)
    scale_tensor = raw_scale.tensor if is_presharded else raw_scale
    if (
        not isinstance(scale_tensor, torch.Tensor)
        or scale_tensor.dim() != 3
        or scale_tensor.shape[1] % 2 != 0
        or scale_tensor.shape[0] != gate_s2.shape[0]
    ):
        return updates
    g_f = gate_s2.float().reshape(-1, 1, 1).to(scale_tensor.device)
    u_f = up_s2.float().reshape(-1, 1, 1).to(scale_tensor.device)
    if torch.equal(g_f, u_f):
        return updates
    m_f = torch.maximum(g_f, u_f)
    half = scale_tensor.shape[1] // 2
    if not torch.equal(g_f, m_f):
        ratio_g = torch.where(m_f > 0, g_f / m_f, torch.ones_like(m_f))
        scale_tensor[:, :half, :] = _rescale_fp4_component_scale(
            scale_tensor[:, :half, :], ratio_g
        )
    if not torch.equal(u_f, m_f):
        ratio_u = torch.where(m_f > 0, u_f / m_f, torch.ones_like(m_f))
        scale_tensor[:, half:, :] = _rescale_fp4_component_scale(
            scale_tensor[:, half:, :], ratio_u
        )
    if is_presharded:
        updates[scale.name] = PreShardedTensor(scale_tensor)
    return updates


def load_rescaled_merged_fp4_raw_tensors(
    composite: CompositeWeight,
    tensor_source: TensorSource,
    layer_id: Optional[int],
    device: str,
    load_config: LoadConfig,
) -> Dict[str, Any]:
    """Load CompositeWeight raw tensors, rescaling merged NVFP4 E4M3 block scales to shared scale_2."""
    scale = getattr(composite, "scale", None)
    scale_2 = getattr(composite, "scale_2", None)
    dense_merged = (
        scale is not None
        and scale_2 is not None
        and scale.data_type == torch.float8_e4m3fn
        and scale.name in (W.ffn_s13, W.attn_qkv_s, W.linear_attn_qkvz_s)
        and len(scale.weights) > 1
        and len(scale_2.weights) == len(scale.weights)
    )
    if dense_merged:
        raw_tensors: Dict[str, Any] = {}
        for name, sub_weight in composite.sub_weights.items():
            if name in (scale.name, scale_2.name):
                continue
            sub_tensors = sub_weight._load_raw_tensor(
                tensor_source, layer_id, device, load_config
            )
            if isinstance(sub_weight, AtomicWeight) and isinstance(sub_tensors, dict):
                raw_tensors.update(sub_tensors)
            else:
                raw_tensors.update({name: sub_tensors})
        raw_tensors.update(
            _load_dense_merged_fp4_scales(
                scale, scale_2, tensor_source, layer_id, device, load_config
            )
        )
        return raw_tensors

    moe_merged = (
        scale is not None
        and scale_2 is not None
        and scale.data_type == torch.float8_e4m3fn
        and scale.name == W.moe_s1
        and scale_2.name == W.moe_w1_s2
        and len(scale_2.weights) == 2
        and not getattr(scale_2, "stacked_ckpt_keys", False)
    )
    if moe_merged:
        raw_tensors = {}
        for name, sub_weight in composite.sub_weights.items():
            if name == scale_2.name:
                continue
            sub_tensors = sub_weight._load_raw_tensor(
                tensor_source, layer_id, device, load_config
            )
            if isinstance(sub_weight, AtomicWeight) and isinstance(sub_tensors, dict):
                raw_tensors.update(sub_tensors)
            else:
                raw_tensors.update({name: sub_tensors})
        raw_tensors.update(
            _load_and_rescale_moe_w1_fp4_scales(
                raw_tensors, scale, scale_2, tensor_source, layer_id, device, load_config
            )
        )
        return raw_tensors

    return CompositeWeight._load_raw_tensor(
        composite, tensor_source, layer_id, device, load_config
    )


def _matches_excluded_module(quant_config: QuantizationConfig, name: str) -> bool:
    matcher = getattr(quant_config, "is_module_excluded", None)
    if matcher is not None:
        return matcher(name)

    for pattern in getattr(quant_config, "exclude_modules", ()):
        if pattern.startswith("re:"):
            try:
                if re.search(pattern[3:], name):
                    return True
            except re.error as error:
                raise ValueError(
                    f"invalid compressed-tensors ignore regex {pattern!r}"
                ) from error
        elif pattern in name:
            return True
        elif "*" in pattern or "?" in pattern or "[" in pattern:
            # ModelOpt emits module-path globs while checkpoint entries include
            # the parameter suffix (for example `.gate_proj.weight`). Match the
            # complete name as well as the module prefix, preserving the legacy
            # substring behavior above.
            if fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(
                name, pattern + "*"
            ):
                return True
    return False


def _is_fp4_weight_excluded(
    quant_config: QuantizationConfig, src_weight_info: WeightModule
) -> bool:

    checkpoint_names = [
        weight.name for weight in getattr(src_weight_info, "weights", [])
    ]
    if not checkpoint_names:
        return False

    excluded_names = [
        name
        for name in checkpoint_names
        if _matches_excluded_module(quant_config, name)
    ]
    if not excluded_names:
        return False
    if len(excluded_names) == len(checkpoint_names):
        return True

    quantized_names = [name for name in checkpoint_names if name not in excluded_names]
    raise ValueError(
        f"Cannot partially exclude fused FP4 weight '{src_weight_info.name}': "
        "exclude_modules matched only some checkpoint tensors/modules; "
        f"excluded={excluded_names}, quantized={quantized_names}. "
        "Exclude either all component names or none of them."
    )


ATTN_GATE_S2 = getattr(W, "attn_gate_s2", "self_attention_weights.gate.weight_scale_2")
ATTN_GATE_IS = getattr(W, "attn_gate_i_s", "self_attention_weights.gate.input_scale")
LINEAR_ATTN_QKVZ_S2 = getattr(
    W, "linear_attn_qkvz_s2", "linear_attn.in_proj_qkvz.weight_scale_2"
)
LINEAR_ATTN_QKVZ_IS = getattr(
    W, "linear_attn_qkvz_i_s", "linear_attn.in_proj_qkvz.input_scale"
)
LINEAR_ATTN_OUT_S2 = getattr(
    W, "linear_attn_out_s2", "linear_attn.out_proj.weight_scale_2"
)
LINEAR_ATTN_OUT_IS = getattr(
    W, "linear_attn_out_i_s", "linear_attn.out_proj.input_scale"
)


def _wrap_u8_process(fn):
    def wrapped(ts: List[torch.Tensor]) -> torch.Tensor:
        if ts and ts[0].dtype == torch.float8_e8m0fnu:
            return fn([t.view(torch.uint8) for t in ts]).view(torch.float8_e8m0fnu)
        return fn(ts)

    return wrapped


def _wrap_u8_split(fn):
    def wrapped(t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if t.dtype == torch.float8_e8m0fnu:
            return fn(t.view(torch.uint8), *args, **kwargs).view(torch.float8_e8m0fnu)
        return fn(t, *args, **kwargs)

    return wrapped


def gemm_group_fp4_gpt_style_tp_strategy():
    gemm_group_fp4_weight_tp_strategy: Dict[str, Any] = {
        W.attn_o_w: sp_neg1,
        W.attn_o_s: sp_neg1,
        W.attn_o_s2: sp_id,
        W.attn_o_i_s: sp_id,
        W.attn_qkv_w: sp_head_s_gemm_a4,
        W.attn_qkv_s: sp_head_s_gemm_a4_group,
        W.attn_qkv_s2: sp_id,
        W.attn_qkv_i_s: sp_id,
        W.attn_gate_w: sp_0,
        W.attn_gate_s: sp_0,
        ATTN_GATE_S2: sp_id,
        ATTN_GATE_IS: sp_id,
        W.linear_attn_qkvz_w: split_qkvz_t,
        W.linear_attn_qkvz_s: split_qkvz_t,
        LINEAR_ATTN_QKVZ_S2: sp_id,
        LINEAR_ATTN_QKVZ_IS: sp_id,
        W.linear_attn_out_w: split_out_linear_t,
        W.linear_attn_out_s: split_out_linear_t,
        LINEAR_ATTN_OUT_S2: sp_id,
        LINEAR_ATTN_OUT_IS: sp_id,
        W.ffn_w1: sp_0,
        W.ffn_s1: sp_0,
        W.ffn_w1_s2: sp_id,
        W.ffn_w1_i_s: sp_id,
        W.ffn_w3: sp_0,
        W.ffn_s3: sp_0,
        W.ffn_w3_s2: sp_id,
        W.ffn_w3_i_s: sp_id,
        W.ffn_w2: sp_neg1,
        W.ffn_s2: sp_neg1,
        W.ffn_w2_s2: sp_id,
        W.ffn_w2_i_s: sp_id,
        W.ffn_w13: sp_0_w13,
        W.ffn_s13: sp_0_w13,
        W.ffn_w13_s2: sp_id,
        W.ffn_w13_i_s: sp_id,
    }
    tp_strategy = copy.deepcopy(W.gpt_style_tp_strategy)
    tp_strategy.update(gemm_group_fp4_weight_tp_strategy)
    return tp_strategy


_LINEAR_ATTN_FP4_SPLIT_STRATEGY = {
    W.linear_attn_qkvz_w: split_qkvz_t,
    W.linear_attn_qkvz_s: split_qkvz_t,
    W.linear_attn_out_w: split_out_linear_t,
    W.linear_attn_out_s: split_out_linear_t,
}


class W4A4Fp4PerGroupAtomicWeight(AtomicWeight):
    gpt_style_tp_strategy = gemm_group_fp4_gpt_style_tp_strategy()

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

    def _get_split_func(self):
        return self.gpt_style_tp_strategy[self.name]


class W4A4Fp4PerGroupAttnAtomicWeight(
    AttnAtomicWeight, W4A4Fp4PerGroupAtomicWeight
):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


class W4A4Fp4PerGroupLinearAttnAtomicWeight(LinearAttnAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.split_func_factory = _LINEAR_ATTN_FP4_SPLIT_STRATEGY


class W4A4Fp4PerGroupFfnAtomicWeight(FfnAtomicWeight, W4A4Fp4PerGroupAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


class W4A4Fp4PerGroupMoeAtomicWeight(MoeAtomicWeight, W4A4Fp4PerGroupAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


def create_w4a4_fp4_per_group_weight(
    src_weight_info: WeightModule, *args: Any, **kwargs: Any
) -> AtomicWeight:
    if isinstance(src_weight_info, AttnAtomicWeight):
        return W4A4Fp4PerGroupAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, LinearAttnAtomicWeight):
        return W4A4Fp4PerGroupLinearAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, MoeAtomicWeight):
        return W4A4Fp4PerGroupMoeAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, FfnAtomicWeight):
        return W4A4Fp4PerGroupFfnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, AtomicWeight):
        return W4A4Fp4PerGroupAtomicWeight(*args, **kwargs)
    raise NotImplementedError(f"Unsupported weight type: {src_weight_info}")


class PerGroupFp4Weight(CompositeWeight, QuantWeight):
    w4a4_weight_list = {
        W.attn_qkv_w: W.attn_qkv_s,
        W.attn_o_w: W.attn_o_s,
        W.attn_gate_w: W.attn_gate_s,
        W.linear_attn_qkvz_w: W.linear_attn_qkvz_s,
        W.linear_attn_out_w: W.linear_attn_out_s,
        W.ffn_w1: W.ffn_s1,
        W.ffn_w2: W.ffn_s2,
        W.ffn_w3: W.ffn_s3,
        W.ffn_w13: W.ffn_s13,
        W.moe_w1: W.moe_s1,
        W.moe_w2: W.moe_s2,
    }

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        if not quant_config.is_quanted() or not isinstance(
            quant_config, ModelOptFp4Config
        ):
            return False
        name = src_weight_info.name
        if name not in cls.w4a4_weight_list or quant_config.mixed_attention:
            return False
        # V4 names dispatch to V4-specific subclass (V4PerGroupFp4Weight) —
        # exclude from base so the registry "exactly one match" check passes.
        if is_v4_weight(src_weight_info):
            return False
        return not _is_fp4_weight_excluded(quant_config, src_weight_info)

    def __init__(
        self,
        src_weight_info: WeightModule,
        quant_config: QuantizationConfig,
        *args: Any,
        **kwargs: Any,
    ):
        kernel: WeightModule = None
        scale: WeightModule = None
        scale_2: Optional[WeightModule] = None
        input_scale: Optional[WeightModule] = None
        group_size = quant_config.group_size()

        if src_weight_info.name == W.attn_qkv_w:
            kernel, scale, scale_2, input_scale = self._get_qkv_quant_weight(
                src_weight_info
            )
        elif src_weight_info.name == W.attn_o_w:
            kernel, scale, scale_2, input_scale = self._get_mha_attn_out_quant_weight(
                src_weight_info
            )
        elif src_weight_info.name == W.attn_gate_w:
            kernel, scale, scale_2, input_scale = self._get_attn_gate_quant_weight(
                src_weight_info
            )
        elif src_weight_info.name == W.linear_attn_qkvz_w:
            kernel, scale, scale_2, input_scale = (
                self._get_linear_attn_qkvz_quant_weight(src_weight_info)
            )
        elif src_weight_info.name == W.linear_attn_out_w:
            kernel, scale, scale_2, input_scale = (
                self._get_linear_attn_out_quant_weight(src_weight_info)
            )
        elif src_weight_info.name in [W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13]:
            kernel, scale, scale_2, input_scale = self._get_ffn_quant_weight(
                src_weight_info, group_size=group_size
            )
        elif src_weight_info.name == W.moe_w1:
            kernel, scale, scale_2, input_scale = self._get_moe_w1_quant_weight(
                src_weight_info
            )
        elif src_weight_info.name == W.moe_w2:
            kernel, scale, scale_2, input_scale = self._get_moe_w2_quant_weight(
                src_weight_info
            )
        else:
            raise ValueError(f"Unsupported FP4 weight name: {src_weight_info.name}")
        sub_weights = {kernel.name: kernel}
        if scale is not None:
            sub_weights.update({scale.name: scale})
        if scale_2 is not None:
            sub_weights.update({scale_2.name: scale_2})
        if input_scale is not None:
            sub_weights.update({input_scale.name: input_scale})
        super().__init__(sub_weights, quant_config=quant_config, *args, **kwargs)
        self.kernel = sub_weights.get(kernel.name)
        self.scale = sub_weights.get(scale.name) if scale is not None else None
        self.scale_2 = sub_weights.get(scale_2.name) if scale_2 is not None else None
        self.input_scale = (
            sub_weights.get(input_scale.name) if input_scale is not None else None
        )

    def _get_qkv_quant_weight(self, src_weight_info: AttnAtomicWeight):
        assert src_weight_info.name == W.attn_qkv_w
        weights: List[CkptWeightInfo] = src_weight_info.weights
        assert len(weights) == 1 or len(weights) == 3
        qkv_w_list = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + QW_SUFFIX, sub_w.merge_fun)
            for sub_w in weights
        ]
        qkv_s_list = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + QS_SUFFIX, sub_w.merge_fun)
            for sub_w in weights
        ]

        qkv_s2_list = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + QS_2_SUFFIX, identity)
            for sub_w in weights
        ]

        qkv_i_s_list = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + ACT_S_SUFFIX, identity)
            for sub_w in weights
        ]
        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_qkv_w,
            qkv_w_list,
            concat_0,
            data_type=torch.uint8,
            config=src_weight_info.config,
        )

        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_qkv_s,
            qkv_s_list,
            concat_0,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )

        scale_2 = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_qkv_s2,
            qkv_s2_list,
            max_scalar,
            data_type=torch.float32,
            config=src_weight_info.config,
        )

        input_scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_qkv_i_s,
            qkv_i_s_list,
            max_scalar,
            data_type=torch.float32,
            config=src_weight_info.config,
        )
        return [kernel, scale, scale_2, input_scale]

    def _get_mha_attn_out_quant_weight(self, src_weight_info: AttnAtomicWeight):
        check_with_info(
            src_weight_info.name == W.attn_o_w,
            "src_weight_info.name != W.attn_o_w, actual: {}".format(
                src_weight_info.name
            ),
        )
        check_with_info(
            isinstance(src_weight_info, AttnAtomicWeight),
            "src_weight_info is not AttnAtomicWeight, actual: {}".format(
                src_weight_info
            ),
        )
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]

        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_o_w,
            [CkptWeightInfo(w_name + QW_SUFFIX)],
            data_type=torch.uint8,
            config=src_weight_info.config,
        )
        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_o_s,
            [CkptWeightInfo(w_name + QS_SUFFIX)],
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale_2 = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_o_s2,
            [CkptWeightInfo(w_name + QS_2_SUFFIX)],
            data_type=torch.float32,
            config=src_weight_info.config,
        )

        input_scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_o_i_s,
            [CkptWeightInfo(w_name + ACT_S_SUFFIX)],
            data_type=torch.float32,
            config=src_weight_info.config,
        )

        return [kernel, scale, scale_2, input_scale]

    def _get_attn_gate_quant_weight(self, src_weight_info: AttnAtomicWeight):
        assert src_weight_info.name == W.attn_gate_w
        sub_w = src_weight_info.weights[0]
        w_name = sub_w.name[: -len(W_SUFFIX)]
        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_gate_w,
            [CkptWeightInfo(w_name + QW_SUFFIX, sub_w.merge_fun)],
            identity,
            data_type=torch.uint8,
            config=src_weight_info.config,
        )
        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.attn_gate_s,
            [CkptWeightInfo(w_name + QS_SUFFIX, sub_w.merge_fun)],
            identity,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale_2 = W4A4Fp4PerGroupAtomicWeight(
            ATTN_GATE_S2,
            [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)],
            identity,
            data_type=torch.float32,
        )
        input_scale = W4A4Fp4PerGroupAtomicWeight(
            ATTN_GATE_IS,
            [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)],
            identity,
            data_type=torch.float32,
        )
        return [kernel, scale, scale_2, input_scale]

    def _get_linear_attn_qkvz_quant_weight(
        self, src_weight_info: LinearAttnAtomicWeight
    ):
        assert src_weight_info.name == W.linear_attn_qkvz_w
        weights = src_weight_info.weights
        assert len(weights) in (1, 2)
        if len(weights) == 1:
            sub_w = weights[0]
            w_name = sub_w.name[: -len(W_SUFFIX)]
            w_ckpts = [CkptWeightInfo(w_name + QW_SUFFIX, sub_w.merge_fun)]
            s_ckpts = [CkptWeightInfo(w_name + QS_SUFFIX, sub_w.merge_fun)]
            s2_ckpts = [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)]
            is_ckpts = [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)]
            proc_fn = identity
            scalar_proc_fn = identity
        else:
            qkv_name = weights[0].name[: -len(W_SUFFIX)]
            z_name = weights[1].name[: -len(W_SUFFIX)]
            w_ckpts = [
                CkptWeightInfo(qkv_name + QW_SUFFIX, weights[0].merge_fun),
                CkptWeightInfo(z_name + QW_SUFFIX, weights[1].merge_fun),
            ]
            s_ckpts = [
                CkptWeightInfo(qkv_name + QS_SUFFIX, weights[0].merge_fun),
                CkptWeightInfo(z_name + QS_SUFFIX, weights[1].merge_fun),
            ]
            s2_ckpts = [
                CkptWeightInfo(qkv_name + QS_2_SUFFIX, identity),
                CkptWeightInfo(z_name + QS_2_SUFFIX, identity),
            ]
            is_ckpts = [
                CkptWeightInfo(qkv_name + ACT_S_SUFFIX, identity),
                CkptWeightInfo(z_name + ACT_S_SUFFIX, identity),
            ]
            proc_fn = concat_0
            scalar_proc_fn = max_scalar

        kernel = W4A4Fp4PerGroupLinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            w_ckpts,
            proc_fn,
            src_weight_info.config,
            torch.uint8,
        )
        scale = W4A4Fp4PerGroupLinearAttnAtomicWeight(
            W.linear_attn_qkvz_s,
            s_ckpts,
            proc_fn,
            src_weight_info.config,
            torch.float8_e4m3fn,
        )
        scale_2 = W4A4Fp4PerGroupAtomicWeight(
            LINEAR_ATTN_QKVZ_S2,
            s2_ckpts,
            scalar_proc_fn,
            data_type=torch.float32,
        )
        input_scale = W4A4Fp4PerGroupAtomicWeight(
            LINEAR_ATTN_QKVZ_IS,
            is_ckpts,
            scalar_proc_fn,
            data_type=torch.float32,
        )
        return [kernel, scale, scale_2, input_scale]

    def _get_linear_attn_out_quant_weight(
        self, src_weight_info: LinearAttnAtomicWeight
    ):
        assert src_weight_info.name == W.linear_attn_out_w
        sub_w = src_weight_info.weights[0]
        w_name = sub_w.name[: -len(W_SUFFIX)]
        kernel = W4A4Fp4PerGroupLinearAttnAtomicWeight(
            W.linear_attn_out_w,
            [CkptWeightInfo(w_name + QW_SUFFIX, sub_w.merge_fun)],
            identity,
            src_weight_info.config,
            torch.uint8,
        )
        scale = W4A4Fp4PerGroupLinearAttnAtomicWeight(
            W.linear_attn_out_s,
            [CkptWeightInfo(w_name + QS_SUFFIX, sub_w.merge_fun)],
            identity,
            src_weight_info.config,
            torch.float8_e4m3fn,
        )
        scale_2 = W4A4Fp4PerGroupAtomicWeight(
            LINEAR_ATTN_OUT_S2,
            [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)],
            identity,
            data_type=torch.float32,
        )
        input_scale = W4A4Fp4PerGroupAtomicWeight(
            LINEAR_ATTN_OUT_IS,
            [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)],
            identity,
            data_type=torch.float32,
        )
        return [kernel, scale, scale_2, input_scale]

    def _get_ffn_quant_weight(
        self, src_weight_info: FfnAtomicWeight, group_size: int = 16
    ):
        assert src_weight_info.name in [W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13]
        weights = src_weight_info.weights
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        if src_weight_info.name == W.ffn_w13:
            w, s = (W.ffn_w13, W.ffn_s13)
            s_2, i_s = (W.ffn_w13_s2, W.ffn_w13_i_s)
            w1_name = weights[0].name[: -len(W_SUFFIX)]
            w3_name = weights[1].name[: -len(W_SUFFIX)]
            kernel = create_w4a4_fp4_per_group_weight(
                        src_weight_info,
                        w,
                        [
                            CkptWeightInfo(w1_name + QW_SUFFIX, identity),
                            CkptWeightInfo(w3_name + QW_SUFFIX, identity),
                        ],
                        functools.partial(
                            pad_w13,
                            align_size=src_weight_info.config.align_size,
                            dim=0,
                        ),
                        data_type=torch.uint8,
                        config=src_weight_info.config,
            )
            scale = create_w4a4_fp4_per_group_weight(
                        src_weight_info,
                        s,
                        [
                            CkptWeightInfo(w1_name + QS_SUFFIX, identity),
                            CkptWeightInfo(w3_name + QS_SUFFIX, identity),
                        ],
                        functools.partial(
                            pad_w13,
                            align_size=src_weight_info.config.align_size,
                            dim=0,
                        ),
                        data_type=torch.float8_e4m3fn,
                        config=src_weight_info.config,
            )
            scale_2 = create_w4a4_fp4_per_group_weight(
                        src_weight_info,
                        s_2,
                        [
                            CkptWeightInfo(w1_name + QS_2_SUFFIX, identity),
                            CkptWeightInfo(w3_name + QS_2_SUFFIX, identity),
                        ],
                        max_scalar,
                        data_type=torch.float32,
                        config=src_weight_info.config,
            )
            input_scale = create_w4a4_fp4_per_group_weight(
                        src_weight_info,
                        i_s,
                        [
                            CkptWeightInfo(w1_name + ACT_S_SUFFIX, identity),
                            CkptWeightInfo(w3_name + ACT_S_SUFFIX, identity),
                        ],
                        max_scalar,
                        data_type=torch.float32,
                        config=src_weight_info.config,
            )
            return [kernel, scale, scale_2, input_scale]
        elif src_weight_info.name in [W.ffn_w1, W.ffn_w3]:
            if src_weight_info.name == W.ffn_w1:
                w, s = [W.ffn_w1, W.ffn_s1]
                s_2, i_s = [W.ffn_w1_s2, W.ffn_w1_i_s]
            else:
                w, s = [W.ffn_w3, W.ffn_s3]
                s_2, i_s = [W.ffn_w3_s2, W.ffn_w3_i_s]
            kernel = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                w,
                [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size,
                    dim=0,
                ),
                data_type=torch.uint8,
                config=src_weight_info.config,
            )
            scale = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                s,
                [CkptWeightInfo(w_name + QS_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size,
                    dim=0,
                ),
                data_type=torch.float8_e4m3fn,
                config=src_weight_info.config,
            )
            scale_2 = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                s_2,
                [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)],
                data_type=torch.float32,
                config=src_weight_info.config,
            )
            input_scale = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                i_s,
                [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)],
                data_type=torch.float32,
                config=src_weight_info.config,
            )
            return [kernel, scale, scale_2, input_scale]
        else:
            align_size = src_weight_info.config.align_size
            kernel = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                W.ffn_w2,
                [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=align_size // 2 if align_size > 0 else 0,
                    dim=1,
                ),
                data_type=torch.uint8,
                config=src_weight_info.config,
            )
            scale = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                W.ffn_s2,
                [CkptWeightInfo(w_name + QS_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=align_size // group_size if align_size > 0 else 0,
                    dim=1,
                ),
                data_type=torch.float8_e4m3fn,
                config=src_weight_info.config,
            )
            scale_2 = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                W.ffn_w2_s2,
                [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)],
                data_type=torch.float32,
                config=src_weight_info.config,
            )
            input_scale = create_w4a4_fp4_per_group_weight(
                src_weight_info,
                W.ffn_w2_i_s,
                [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)],
                data_type=torch.float32,
                config=src_weight_info.config,
            )
            return [kernel, scale, scale_2, input_scale]

    def _get_moe_w2_quant_weight(self, src_weight_info: MoeAtomicWeight):
        assert src_weight_info.name in [W.moe_w2]
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        preshard = (
            src_weight_info.enable_pure_tp_preshard
            and not src_weight_info.stacked_ckpt_keys
        )
        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w2,
            [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
            stack_,
            data_type=torch.uint8,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_s2,
            [CkptWeightInfo(w_name + QS_SUFFIX, identity)],
            stack_,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale_2 = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w2_s2,
            [CkptWeightInfo(w_name + QS_2_SUFFIX, identity)],
            stack_,
            data_type=torch.float32,
            config=src_weight_info.config,
        )
        input_scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w2_i_s,
            [CkptWeightInfo(w_name + ACT_S_SUFFIX, identity)],
            stack_,
            data_type=torch.float32,
            config=src_weight_info.config,
        )
        return [kernel, scale, scale_2, input_scale]

    def _get_moe_w1_quant_weight(self, src_weight_info: MoeAtomicWeight):
        assert src_weight_info.name in [W.moe_w1]
        preshard = (
            src_weight_info.enable_pure_tp_preshard
            and not src_weight_info.stacked_ckpt_keys
        )
        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w1,
            [
                CkptWeightInfo(w.name[: -len(W_SUFFIX)] + QW_SUFFIX, identity)
                for w in src_weight_info.weights
            ],
            stack_moe_w1,
            data_type=torch.uint8,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_s1,
            [
                CkptWeightInfo(w.name[: -len(W_SUFFIX)] + QS_SUFFIX, identity)
                for w in src_weight_info.weights
            ],
            stack_moe_w1,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale_2 = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w1_s2,
            [
                CkptWeightInfo(w.name[: -len(W_SUFFIX)] + QS_2_SUFFIX, identity)
                for w in src_weight_info.weights
            ],
            stack_moe_w1_s2,
            data_type=torch.float32,
            config=src_weight_info.config,
        )
        input_scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            W.moe_w1_i_s,
            [
                CkptWeightInfo(w.name[: -len(W_SUFFIX)] + ACT_S_SUFFIX, identity)
                for w in src_weight_info.weights
            ],
            stack_moe_w1_s2,
            data_type=torch.float32,
            config=src_weight_info.config,
        )
        return [kernel, scale, scale_2, input_scale]

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ):
        return load_rescaled_merged_fp4_raw_tensors(
            self, tensor_source, layer_id, device, load_config
        )

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        device: str,
        load_config: LoadConfig,
    ):
        processed_res = super()._postprocess(tensor, device, load_config)
        kernel_weight = processed_res[self.kernel.name]
        if self.scale is not None:
            scale_weight = processed_res[self.scale.name]
            if kernel_weight.dim() == 2 and scale_weight.dim() == 2:
                kernel_weight, scale_weight = load_config.exported_device.convert_fp4_gemm_weight_params(
                    kernel_weight, scale_weight
                )

            kernel_weight, scale_weight = (
                load_config.exported_device.maybe_prepare_static_weights_for_fp4_moe(
                    self.kernel.name,
                    self.scale.name,
                    kernel_weight,
                    scale_weight,
                )
            )
            processed_res[self.kernel.name] = kernel_weight
            processed_res[self.scale.name] = scale_weight

        return processed_res


# ---------------------------------------------------------------------------
# DSv4 specialization (FP4 routed experts: e2m1 packed int8 + UE8M0 group=32 scale)
# ---------------------------------------------------------------------------
#
# V4 ckpt format differs from ModelOpt-style FP4:
#   * scale suffix is ``.scale`` (V4) not ``.weight_scale`` (ModelOpt).
#   * NO ``weight_scale_2`` (per-tensor outer scale) — single-level FP4.
#   * NO ``input_scale``     — activation_scheme='dynamic' in V4 quant config.
#   * scale dtype is float8_e8m0fnu  shape ``[N, K/32]`` (rather than fp8e4m3 wrapped).
#   * weight dtype is int8 packed (2 nibbles per byte) shape ``[N, K/2]``.
#
# DeepGEMM's ``fp8_fp4_gemm_nt`` consumes these natively, so we deliberately
# bypass ``PerGroupFp4Weight._postprocess`` (which calls
# ``convert_fp4_gemm_weight_params`` + ``maybe_prepare_static_weights_for_fp4_moe``
# — those transform layouts for ModelOpt-style FP4 + static activation scaling).

# V4 routed-expert MoE keys → scale keys.
_V4_FP4_WEIGHT_LIST: Dict[str, str] = {
    W.v4_routed_w1_w: W.v4_routed_w1_s,
    W.v4_routed_w2_w: W.v4_routed_w2_s,
    W.v4_routed_w3_w: W.v4_routed_w3_s,
}

PerGroupFp4Weight.w4a4_weight_list.update(_V4_FP4_WEIGHT_LIST)


class V4PerGroupFp4Weight(PerGroupFp4Weight):
    """V4 FP4 (e2m1 packed) per-group routed-expert weight.

    Differences vs. base ``PerGroupFp4Weight``:
      - ckpt scale suffix is ``.scale`` (V4) instead of ``.weight_scale``.
      - no ``weight_scale_2`` (per-tensor outer scale absent).
      - no ``input_scale``     (activation scheme is dynamic in V4).
      - ``_postprocess`` is a no-op (only device move) — V4 ckpt weight + scale
        layouts are directly consumed by DeepGEMM's ``fp8_fp4_gemm_nt``.
      - ``support()`` is restricted to V4 namespace.
    """

    V4_W_SUFFIX = ".weight"
    V4_S_SUFFIX = ".scale"

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        if not quant_config.is_quanted() or not isinstance(
            quant_config, ModelOptFp4Config
        ):
            return False
        if not is_v4_weight(src_weight_info):
            return False
        return src_weight_info.name in _V4_FP4_WEIGHT_LIST

    def __init__(
        self,
        src_weight_info: WeightModule,
        quant_config: QuantizationConfig,
        *args: Any,
        **kwargs: Any,
    ):
        scale_name = _V4_FP4_WEIGHT_LIST[src_weight_info.name]
        kernel, scale = self._v4_build_pair(
            src_weight_info, src_weight_info.name, scale_name
        )

        sub_weights = {kernel.name: kernel, scale.name: scale}
        CompositeWeight.__init__(
            self, sub_weights, quant_config=quant_config, *args, **kwargs
        )
        self.kernel = sub_weights[kernel.name]
        self.scale = sub_weights[scale.name]
        self.scale_2 = None
        self.input_scale = None

    def _v4_build_pair(
        self,
        src_weight_info: WeightModule,
        weight_key: str,
        scale_key: str,
    ):
        """Build kernel + scale pair for V4 routed experts.  ``src_weight_info``
        is a ``MoeAtomicWeight`` with per-expert ckpt key templates; we keep
        its merge_fun and just retarget ckpt names to ``.weight`` / ``.scale``.
        """
        kernel = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            weight_key,
            [
                CkptWeightInfo(
                    w.name[: -len(self.V4_W_SUFFIX)] + self.V4_W_SUFFIX, w.merge_fun
                )
                for w in src_weight_info.weights
            ],
            src_weight_info.process_fun,
            data_type=torch.int8,
            config=getattr(src_weight_info, "config", None),
        )
        scale = create_w4a4_fp4_per_group_weight(
            src_weight_info,
            scale_key,
            [
                CkptWeightInfo(
                    w.name[: -len(self.V4_W_SUFFIX)] + self.V4_S_SUFFIX, w.merge_fun
                )
                for w in src_weight_info.weights
            ],
            src_weight_info.process_fun,
            data_type=torch.float8_e8m0fnu,
            config=getattr(src_weight_info, "config", None),
        )
        return [kernel, scale]

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        device: str,
        load_config: LoadConfig,
    ):
        # V4 ckpt weight + UE8M0 scale layout is directly consumed by
        # DeepGEMM's fp8_fp4_gemm_nt; skip ModelOpt-style transforms.
        return CompositeWeight._postprocess(self, tensor, device, load_config)


# ---------------------------------------------------------------------------
# W4A8 MXFP4 dense/linear-attn/ffn weights (DeepGEMM fp8_fp4_gemm_nt, group=32)
# ---------------------------------------------------------------------------


def _w4a8_mxfp4_gpt_style_tp_strategy() -> Dict[str, Any]:
    strategy: Dict[str, Any] = {
        W.attn_o_w: sp_neg1,
        W.attn_o_s: _wrap_u8_split(sp_neg1),
        W.attn_qkv_w: sp_head_s_gemm_a4,
        W.attn_qkv_s: _wrap_u8_split(sp_head_s_gemm_a4_group),
        W.attn_gate_w: sp_0,
        W.attn_gate_s: _wrap_u8_split(sp_0),
        W.ffn_w1: sp_0,
        W.ffn_s1: _wrap_u8_split(sp_0),
        W.ffn_w3: sp_0,
        W.ffn_s3: _wrap_u8_split(sp_0),
        W.ffn_w2: sp_neg1,
        W.ffn_s2: _wrap_u8_split(sp_neg1),
        W.ffn_w13: sp_0_w13,
        W.ffn_s13: _wrap_u8_split(sp_0_w13),
    }
    tp_strategy = copy.deepcopy(W.gpt_style_tp_strategy)
    tp_strategy.update(strategy)
    return tp_strategy


_LINEAR_ATTN_W4A8_SPLIT_STRATEGY = {
    W.linear_attn_qkvz_w: split_qkvz_t,
    W.linear_attn_qkvz_s: _wrap_u8_split(split_qkvz_t),
    W.linear_attn_out_w: split_out_linear_t,
    W.linear_attn_out_s: _wrap_u8_split(split_out_linear_t),
}


class W4a8Mxfp4AtomicWeight(AtomicWeight):
    gpt_style_tp_strategy = _w4a8_mxfp4_gpt_style_tp_strategy()

    def _get_split_func(self):
        return self.gpt_style_tp_strategy[self.name]


class W4a8Mxfp4AttnAtomicWeight(AttnAtomicWeight, W4a8Mxfp4AtomicWeight):
    pass


class W4a8Mxfp4LinearAttnAtomicWeight(LinearAttnAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.split_func_factory = _LINEAR_ATTN_W4A8_SPLIT_STRATEGY


class W4a8Mxfp4FfnAtomicWeight(FfnAtomicWeight, W4a8Mxfp4AtomicWeight):
    pass


class W4a8Mxfp4MoeAtomicWeight(MoeAtomicWeight, W4a8Mxfp4AtomicWeight):
    pass


def _create_w4a8_mxfp4_atomic_weight(
    src_weight_info: WeightModule, *args: Any, **kwargs: Any
) -> AtomicWeight:
    if isinstance(src_weight_info, AttnAtomicWeight):
        return W4a8Mxfp4AttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, LinearAttnAtomicWeight):
        return W4a8Mxfp4LinearAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, MoeAtomicWeight):
        return W4a8Mxfp4MoeAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, FfnAtomicWeight):
        return W4a8Mxfp4FfnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, AtomicWeight):
        return W4a8Mxfp4AtomicWeight(*args, **kwargs)
    raise NotImplementedError(f"Unsupported weight type: {src_weight_info}")


class W4a8Mxfp4Weight(CompositeWeight, QuantWeight):
    """Pre-quantized W4A8 MXFP4 weights for DeepGEMM fp8_fp4_gemm_nt (group=32)."""

    w4a8_weight_list = {
        W.attn_qkv_w: W.attn_qkv_s,
        W.attn_o_w: W.attn_o_s,
        W.attn_gate_w: W.attn_gate_s,
        W.linear_attn_qkvz_w: W.linear_attn_qkvz_s,
        W.linear_attn_out_w: W.linear_attn_out_s,
        W.ffn_w1: W.ffn_s1,
        W.ffn_w2: W.ffn_s2,
        W.ffn_w3: W.ffn_s3,
        W.ffn_w13: W.ffn_s13,
        W.moe_w1: W.moe_s1,
        W.moe_w2: W.moe_s2,
    }

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        if not quant_config.is_quanted() or not isinstance(
            quant_config, W4a8Mxfp4QuantConfig
        ):
            return False
        if src_weight_info.name not in cls.w4a8_weight_list:
            return False
        if is_v4_weight(src_weight_info):
            return False
        return not _is_fp4_weight_excluded(quant_config, src_weight_info)

    def __init__(
        self,
        src_weight_info: WeightModule,
        quant_config: QuantizationConfig,
        *args: Any,
        **kwargs: Any,
    ):
        self.scale_suffix = getattr(
            quant_config, "scale_suffix", W4a8Mxfp4QuantConfig.DEFAULT_SCALE_SUFFIX
        )
        self.group_size = quant_config.group_size()

        name = src_weight_info.name
        if name == W.attn_qkv_w:
            kernel, scale = self._build_qkv_weight(src_weight_info)
        elif name in (W.attn_o_w, W.attn_gate_w):
            kernel, scale = self._build_pair(
                src_weight_info,
                name,
                self.w4a8_weight_list[name],
                process_fn=identity,
            )
        elif name == W.linear_attn_qkvz_w:
            kernel, scale = self._build_linear_attn_qkvz_weight(src_weight_info)
        elif name == W.linear_attn_out_w:
            kernel, scale = self._build_pair(
                src_weight_info,
                W.linear_attn_out_w,
                W.linear_attn_out_s,
                process_fn=identity,
            )
        elif name in (W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13):
            kernel, scale = self._build_ffn_weight(src_weight_info)
        elif name == W.moe_w1:
            kernel, scale = self._build_pair(
                src_weight_info,
                W.moe_w1,
                W.moe_s1,
                process_fn=stack_moe_w1,
                preshard=(
                    src_weight_info.enable_pure_tp_preshard
                    and not src_weight_info.stacked_ckpt_keys
                ),
            )
        elif name == W.moe_w2:
            kernel, scale = self._build_pair(
                src_weight_info,
                W.moe_w2,
                W.moe_s2,
                process_fn=stack_,
                preshard=(
                    src_weight_info.enable_pure_tp_preshard
                    and not src_weight_info.stacked_ckpt_keys
                ),
            )
        else:
            raise ValueError(f"Unsupported W4A8_MXFP4 weight name: {name}")

        sub_weights = {kernel.name: kernel, scale.name: scale}
        super().__init__(sub_weights, quant_config=quant_config, *args, **kwargs)
        self.kernel = sub_weights[kernel.name]
        self.scale = sub_weights[scale.name]

    def _build_pair(
        self,
        src_weight_info: WeightModule,
        weight_key: str,
        scale_key: str,
        process_fn: Any,
        kernel_process_fn: Any = None,
        scale_process_fn: Any = None,
        preshard: bool = False,
    ):
        weights = src_weight_info.weights
        w_ckpts = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + QW_SUFFIX, sub_w.merge_fun)
            for sub_w in weights
        ]
        s_ckpts = [
            CkptWeightInfo(
                sub_w.name[: -len(W_SUFFIX)] + self.scale_suffix,
                _wrap_u8_process(sub_w.merge_fun),
            )
            for sub_w in weights
        ]
        cfg = getattr(src_weight_info, "config", None)
        extra_kwargs: Dict[str, Any] = {"config": cfg}
        if isinstance(src_weight_info, MoeAtomicWeight):
            extra_kwargs["enable_pure_tp_preshard"] = preshard

        k_proc = kernel_process_fn if kernel_process_fn is not None else process_fn
        s_proc = scale_process_fn if scale_process_fn is not None else process_fn
        if isinstance(src_weight_info, LinearAttnAtomicWeight):
            kernel = W4a8Mxfp4LinearAttnAtomicWeight(
                weight_key, w_ckpts, k_proc, cfg, torch.int8
            )
            scale = W4a8Mxfp4LinearAttnAtomicWeight(
                scale_key,
                s_ckpts,
                _wrap_u8_process(s_proc),
                cfg,
                torch.float8_e8m0fnu,
            )
            return kernel, scale

        kernel = _create_w4a8_mxfp4_atomic_weight(
            src_weight_info,
            weight_key,
            w_ckpts,
            k_proc,
            data_type=torch.int8,
            **extra_kwargs,
        )
        scale = _create_w4a8_mxfp4_atomic_weight(
            src_weight_info,
            scale_key,
            s_ckpts,
            _wrap_u8_process(s_proc),
            data_type=torch.float8_e8m0fnu,
            **extra_kwargs,
        )
        return kernel, scale

    def _build_qkv_weight(self, src_weight_info: AttnAtomicWeight):
        assert len(src_weight_info.weights) in (1, 3)
        return self._build_pair(
            src_weight_info,
            W.attn_qkv_w,
            W.attn_qkv_s,
            process_fn=concat_0,
        )

    def _build_linear_attn_qkvz_weight(
        self, src_weight_info: LinearAttnAtomicWeight
    ):
        assert len(src_weight_info.weights) in (1, 2)
        proc = identity if len(src_weight_info.weights) == 1 else concat_0
        return self._build_pair(
            src_weight_info,
            W.linear_attn_qkvz_w,
            W.linear_attn_qkvz_s,
            process_fn=proc,
        )

    def _build_ffn_weight(self, src_weight_info: FfnAtomicWeight):
        name = src_weight_info.name
        align_size = src_weight_info.config.align_size
        if name == W.ffn_w13:
            fn = functools.partial(pad_w13, align_size=align_size, dim=0)
            return self._build_pair(
                src_weight_info, W.ffn_w13, W.ffn_s13, process_fn=fn
            )
        if name in (W.ffn_w1, W.ffn_w3):
            s_key = self.w4a8_weight_list[name]
            fn = functools.partial(pad, align_size=align_size, dim=0)
            return self._build_pair(src_weight_info, name, s_key, process_fn=fn)
        assert name == W.ffn_w2
        k_fn = functools.partial(
            pad, align_size=align_size // 2 if align_size > 0 else 0, dim=1
        )
        s_fn = functools.partial(
            pad,
            align_size=align_size // self.group_size if align_size > 0 else 0,
            dim=1,
        )
        return self._build_pair(
            src_weight_info,
            W.ffn_w2,
            W.ffn_s2,
            process_fn=identity,
            kernel_process_fn=k_fn,
            scale_process_fn=s_fn,
        )

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        device: str,
        load_config: LoadConfig,
    ):
        # Raw [N, K // 2] int8 weight + [N, K // 32] float8_e8m0fnu scale are
        # consumed directly by CudaW4A8Fp4DeepGEMMLinear (which packs scale once at init).
        return CompositeWeight._postprocess(self, tensor, device, load_config)
