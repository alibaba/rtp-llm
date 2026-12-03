import copy
import fnmatch
import functools
import re
from typing import Any, Dict, List, Optional, Union

import torch

from rtp_llm.config.quant_config import ModelOptFp4Config, QuantizationConfig
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight
from rtp_llm.model_loader.ffn_weight import FfnAtomicWeight, MoeAtomicWeight, PreShardedTensor
from rtp_llm.model_loader.linear_attn_weight import LinearAttnAtomicWeight, split_out_linear_t, split_qkvz_t
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight, CompositeWeight, QuantWeight, WeightModule

from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0,
    ffn_sp_0,
    ffn_sp_neg1,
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


def _rescale_fp4_component_scale(scale_tensor: torch.Tensor, scale2_ratio: Union[float, torch.Tensor]) -> torch.Tensor:
    ratio = float(scale2_ratio) if type(scale2_ratio) in (float, int) else scale2_ratio.to(device=scale_tensor.device, dtype=torch.float32)
    return (scale_tensor.float() * ratio).clamp(min=0.0, max=_FP8_E4M3_MAX).to(scale_tensor.dtype)


def _load_dense_merged_fp4_scales(scale: AtomicWeight, scale_2: AtomicWeight, tensor_source: TensorSource, layer_id: Optional[int], device: str, load_config: LoadConfig) -> Dict[str, torch.Tensor]:
    s2_dt = scale_2.data_type if scale_2.data_type is not None else torch.float32
    raw_s2 = [c.merge_fun([x.to(device) for x in tensor_source.load_tensor(c.tensor_name(layer_id), s2_dt)]).to(device).to(s2_dt) for c in scale_2.weights]
    merged_s2 = scale_2.process_fun(raw_s2).to(device).to(s2_dt)
    max_s2 = float(merged_s2.float().reshape(()).item())
    s_dt = scale.data_type if scale.data_type is not None else load_config.compute_dtype
    rescaled = []
    for sc, s2_t in zip(scale.weights, raw_s2):
        sn = sc.tensor_name(layer_id)
        st = sc.merge_fun([(x.unsqueeze(-1) if "scale" in sn and x.dim() == 1 else x).to(device) for x in tensor_source.load_tensor(sn, s_dt)]).to(device).to(s_dt)
        s2_v = float(s2_t.float().reshape(()).item())
        rescaled.append(_rescale_fp4_component_scale(st, s2_v / max_s2) if (max_s2 > 0.0 and s2_v != max_s2) else st)
    return {scale.name: scale.process_fun(rescaled).to(device).to(s_dt), scale_2.name: merged_s2}


def _load_and_rescale_moe_w1_fp4_scales(raw_tensors: Dict[str, Any], scale: AtomicWeight, scale_2: AtomicWeight, tensor_source: TensorSource, layer_id: Optional[int], device: str, load_config: LoadConfig) -> Dict[str, Any]:
    s2_dt = scale_2.data_type if scale_2.data_type is not None else torch.float32
    g_s2, u_s2 = [MoeAtomicWeight(scale_2.name, [w], stack_, data_type=s2_dt, config=scale_2.config)._load_raw_tensor(tensor_source, layer_id, device, load_config)[scale_2.name] for w in scale_2.weights[:2]]
    updates: Dict[str, Any] = {scale_2.name: scale_2.process_fun(list(g_s2.unbind(0)) + list(u_s2.unbind(0))).to(device).to(s2_dt)}
    if scale.name not in raw_tensors:
        return updates
    raw_scale = raw_tensors[scale.name]
    is_ps = type(raw_scale) is PreShardedTensor
    st = raw_scale.tensor if is_ps else raw_scale
    if not torch.is_tensor(st) or st.dim() != 3 or st.shape[1] % 2 != 0 or st.shape[0] != g_s2.shape[0]:
        return updates
    g_f, u_f = g_s2.float().reshape(-1, 1, 1).to(st.device), u_s2.float().reshape(-1, 1, 1).to(st.device)
    if torch.equal(g_f, u_f):
        return updates
    m_f, half = torch.maximum(g_f, u_f), st.shape[1] // 2
    for sl, cf in ((slice(None, half), g_f), (slice(half, None), u_f)):
        if not torch.equal(cf, m_f):
            st[:, sl, :] = _rescale_fp4_component_scale(st[:, sl, :], torch.where(m_f > 0, cf / m_f, torch.ones_like(m_f)))
    if is_ps:
        updates[scale.name] = PreShardedTensor(st)
    return updates


def load_rescaled_merged_fp4_raw_tensors(composite: CompositeWeight, tensor_source: TensorSource, layer_id: Optional[int], device: str, load_config: LoadConfig) -> Dict[str, Any]:
    scale, scale_2 = composite.scale, composite.scale_2
    def _load_except(skip: tuple) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, sw in composite.sub_weights.items():
            if name not in skip:
                sub = sw._load_raw_tensor(tensor_source, layer_id, device, load_config)
                out.update(sub if sw.is_atomic else {name: sub})
        return out
    if scale is not None and scale_2 is not None and scale.data_type == torch.float8_e4m3fn:
        if scale.name in (W.ffn_s13, W.attn_qkv_s, W.linear_attn_qkvz_s) and len(scale.weights) > 1 and len(scale_2.weights) == len(scale.weights):
            raw = _load_except((scale.name, scale_2.name))
            raw.update(_load_dense_merged_fp4_scales(scale, scale_2, tensor_source, layer_id, device, load_config))
            return raw
        if scale.name == W.moe_s1 and scale_2.name == W.moe_w1_s2 and len(scale_2.weights) == 2 and not scale_2.stacked_ckpt_keys:
            raw = _load_except((scale_2.name,))
            raw.update(_load_and_rescale_moe_w1_fp4_scales(raw, scale, scale_2, tensor_source, layer_id, device, load_config))
            return raw
    return CompositeWeight._load_raw_tensor(composite, tensor_source, layer_id, device, load_config)


def _matches_excluded_module(quant_config: QuantizationConfig, name: str) -> bool:
    if (excluded := quant_config.is_module_excluded(name)) is not None:
        return bool(excluded)
    for pat in quant_config.exclude_modules:
        if pat.startswith("re:"):
            try:
                if re.search(pat[3:], name):
                    return True
            except re.error as err:
                raise ValueError(f"invalid compressed-tensors ignore regex {pat!r}") from err
        elif pat in name or (("*" in pat or "?" in pat or "[" in pat) and (fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(name, pat + "*"))):
            return True
    return False


def _is_fp4_weight_excluded(quant_config: QuantizationConfig, src_weight_info: WeightModule) -> bool:
    names = [w.name for w in src_weight_info.weights]
    excluded = [n for n in names if _matches_excluded_module(quant_config, n)]
    if not excluded or len(excluded) == len(names):
        return bool(excluded)
    raise ValueError(f"Cannot partially exclude fused FP4 weight '{src_weight_info.name}': excluded={excluded}, quantized={[n for n in names if n not in excluded]}.")


ATTN_GATE_S2, ATTN_GATE_IS = W.attn_gate_s2, W.attn_gate_i_s
LINEAR_ATTN_QKVZ_S2, LINEAR_ATTN_QKVZ_IS = W.linear_attn_qkvz_s2, W.linear_attn_qkvz_i_s
LINEAR_ATTN_OUT_S2, LINEAR_ATTN_OUT_IS = W.linear_attn_out_s2, W.linear_attn_out_i_s
_wrap_u8_process = lambda fn: (lambda ts: fn([t.view(torch.uint8) for t in ts]).view(torch.float8_e8m0fnu) if ts and ts[0].dtype == torch.float8_e8m0fnu else fn(ts))
_wrap_u8_split = lambda fn: (lambda t, *a, **kw: fn(t.view(torch.uint8), *a, **kw).view(torch.float8_e8m0fnu) if t.dtype == torch.float8_e8m0fnu else fn(t, *a, **kw))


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
        W.attn_gate_w: sp_0, W.attn_gate_s: sp_0, ATTN_GATE_S2: sp_id, ATTN_GATE_IS: sp_id,
        W.linear_attn_qkvz_w: split_qkvz_t, W.linear_attn_qkvz_s: split_qkvz_t, LINEAR_ATTN_QKVZ_S2: sp_id, LINEAR_ATTN_QKVZ_IS: sp_id,
        W.linear_attn_out_w: split_out_linear_t, W.linear_attn_out_s: split_out_linear_t, LINEAR_ATTN_OUT_S2: sp_id, LINEAR_ATTN_OUT_IS: sp_id,
        W.ffn_w1: ffn_sp_0,
        W.ffn_s1: ffn_sp_0,
        W.ffn_w1_s2: sp_id,
        W.ffn_w1_i_s: sp_id,
        W.ffn_w3: ffn_sp_0,
        W.ffn_s3: ffn_sp_0,
        W.ffn_w3_s2: sp_id,
        W.ffn_w3_i_s: sp_id,
        W.ffn_w2: ffn_sp_neg1,
        W.ffn_s2: ffn_sp_neg1,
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


_LINEAR_ATTN_FP4_SPLIT_STRATEGY = {W.linear_attn_qkvz_w: split_qkvz_t, W.linear_attn_qkvz_s: split_qkvz_t, W.linear_attn_out_w: split_out_linear_t, W.linear_attn_out_s: split_out_linear_t}


class W4A4Fp4PerGroupAtomicWeight(AtomicWeight):
    gpt_style_tp_strategy = gemm_group_fp4_gpt_style_tp_strategy()

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

    def _get_split_func(self):
        return self.gpt_style_tp_strategy[self.name]


class W4A4Fp4PerGroupAttnAtomicWeight(AttnAtomicWeight, W4A4Fp4PerGroupAtomicWeight): pass
class W4A4Fp4PerGroupLinearAttnAtomicWeight(LinearAttnAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.split_func_factory = _LINEAR_ATTN_FP4_SPLIT_STRATEGY
class W4A4Fp4PerGroupFfnAtomicWeight(FfnAtomicWeight, W4A4Fp4PerGroupAtomicWeight): pass
class W4A4Fp4PerGroupMoeAtomicWeight(MoeAtomicWeight, W4A4Fp4PerGroupAtomicWeight): pass


def _resolve_atomic_weight_cls(src_weight_info: WeightModule, cls_map: Dict[type, type]) -> type:
    for base in type(src_weight_info).__mro__:
        if base in cls_map and cls_map[base] is not None:
            return cls_map[base]
    raise NotImplementedError(f"Unsupported weight type: {src_weight_info}")


_W4A4_FP4_WEIGHT_CLS_BY_SRC: Dict[type, type] = {
    AttnAtomicWeight: W4A4Fp4PerGroupAttnAtomicWeight, LinearAttnAtomicWeight: W4A4Fp4PerGroupLinearAttnAtomicWeight,
    MoeAtomicWeight: W4A4Fp4PerGroupMoeAtomicWeight, FfnAtomicWeight: W4A4Fp4PerGroupFfnAtomicWeight, AtomicWeight: W4A4Fp4PerGroupAtomicWeight,
}


def create_w4a4_fp4_per_group_weight(src_weight_info: WeightModule, *args: Any, **kwargs: Any) -> AtomicWeight:
    return _resolve_atomic_weight_cls(src_weight_info, _W4A4_FP4_WEIGHT_CLS_BY_SRC)(*args, **kwargs)


class PerGroupFp4Weight(CompositeWeight, QuantWeight):
    quant_weight_kind: Optional[str] = "per_group_fp4"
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
            kernel, scale, scale_2, input_scale = self._get_attn_gate_quant_weight(src_weight_info)
        elif src_weight_info.name == W.linear_attn_qkvz_w:
            kernel, scale, scale_2, input_scale = self._get_linear_attn_qkvz_quant_weight(src_weight_info)
        elif src_weight_info.name == W.linear_attn_out_w:
            kernel, scale, scale_2, input_scale = self._get_linear_attn_out_quant_weight(src_weight_info)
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
        self.kernel = sub_weights[kernel.name]
        self.scale = sub_weights[scale.name] if scale is not None else None
        self.scale_2 = sub_weights[scale_2.name] if scale_2 is not None else None
        self.input_scale = (
            sub_weights[input_scale.name]
            if (input_scale is not None and input_scale.name in sub_weights)
            else None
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

    def _get_fp4_quad(self, src_weight_info: WeightModule, w_key: str, s_key: str, s2_key: str, is_key: str, proc_fn=identity, scalar_fn=identity, use_linear_attn: bool = False):
        ws = src_weight_info.weights
        prefixes = [w.name[: -len(W_SUFFIX)] for w in ws]
        w_ckpts = [CkptWeightInfo(p + QW_SUFFIX, w.merge_fun) for p, w in zip(prefixes, ws)]
        s_ckpts = [CkptWeightInfo(p + QS_SUFFIX, w.merge_fun) for p, w in zip(prefixes, ws)]
        s2_ckpts = [CkptWeightInfo(p + QS_2_SUFFIX, identity) for p in prefixes]
        is_ckpts = [CkptWeightInfo(p + ACT_S_SUFFIX, identity) for p in prefixes]
        k = (W4A4Fp4PerGroupLinearAttnAtomicWeight(w_key, w_ckpts, proc_fn, src_weight_info.config, torch.uint8)
             if use_linear_attn else create_w4a4_fp4_per_group_weight(src_weight_info, w_key, w_ckpts, proc_fn, data_type=torch.uint8, config=src_weight_info.config))
        s = (W4A4Fp4PerGroupLinearAttnAtomicWeight(s_key, s_ckpts, proc_fn, src_weight_info.config, torch.float8_e4m3fn)
             if use_linear_attn else create_w4a4_fp4_per_group_weight(src_weight_info, s_key, s_ckpts, proc_fn, data_type=torch.float8_e4m3fn, config=src_weight_info.config))
        s2 = W4A4Fp4PerGroupAtomicWeight(s2_key, s2_ckpts, scalar_fn, data_type=torch.float32)
        ins = W4A4Fp4PerGroupAtomicWeight(is_key, is_ckpts, scalar_fn, data_type=torch.float32)
        return [k, s, s2, ins]

    def _get_attn_gate_quant_weight(self, src_weight_info: AttnAtomicWeight):
        assert src_weight_info.name == W.attn_gate_w
        return self._get_fp4_quad(src_weight_info, W.attn_gate_w, W.attn_gate_s, ATTN_GATE_S2, ATTN_GATE_IS)

    def _get_linear_attn_qkvz_quant_weight(self, src_weight_info: LinearAttnAtomicWeight):
        assert src_weight_info.name == W.linear_attn_qkvz_w and len(src_weight_info.weights) in (1, 2)
        multi = len(src_weight_info.weights) > 1
        return self._get_fp4_quad(src_weight_info, W.linear_attn_qkvz_w, W.linear_attn_qkvz_s, LINEAR_ATTN_QKVZ_S2, LINEAR_ATTN_QKVZ_IS, concat_0 if multi else identity, max_scalar if multi else identity, use_linear_attn=True)

    def _get_linear_attn_out_quant_weight(self, src_weight_info: LinearAttnAtomicWeight):
        assert src_weight_info.name == W.linear_attn_out_w
        return self._get_fp4_quad(src_weight_info, W.linear_attn_out_w, W.linear_attn_out_s, LINEAR_ATTN_OUT_S2, LINEAR_ATTN_OUT_IS, use_linear_attn=True)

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


class W4a8Mxfp4AtomicWeight(AtomicWeight):
    gpt_style_tp_strategy = (lambda tp: (tp.update({
        W.attn_o_w: sp_neg1, W.attn_o_s: _wrap_u8_split(sp_neg1), W.attn_qkv_w: sp_head_s_gemm_a4, W.attn_qkv_s: _wrap_u8_split(sp_head_s_gemm_a4_group),
        W.attn_gate_w: sp_0, W.attn_gate_s: _wrap_u8_split(sp_0), W.ffn_w1: ffn_sp_0, W.ffn_s1: _wrap_u8_split(ffn_sp_0),
        W.ffn_w3: ffn_sp_0, W.ffn_s3: _wrap_u8_split(ffn_sp_0), W.ffn_w2: ffn_sp_neg1, W.ffn_s2: _wrap_u8_split(ffn_sp_neg1), W.ffn_w13: sp_0_w13, W.ffn_s13: _wrap_u8_split(sp_0_w13),
    }), tp)[-1])(copy.deepcopy(W.gpt_style_tp_strategy))
    def _get_split_func(self): return self.gpt_style_tp_strategy[self.name]


class W4a8Mxfp4AttnAtomicWeight(AttnAtomicWeight, W4a8Mxfp4AtomicWeight): pass
class W4a8Mxfp4FfnAtomicWeight(FfnAtomicWeight, W4a8Mxfp4AtomicWeight): pass
class W4a8Mxfp4MoeAtomicWeight(MoeAtomicWeight, W4a8Mxfp4AtomicWeight): pass
class W4a8Mxfp4LinearAttnAtomicWeight(LinearAttnAtomicWeight):
    _SPLIT = {W.linear_attn_qkvz_w: split_qkvz_t, W.linear_attn_qkvz_s: _wrap_u8_split(split_qkvz_t), W.linear_attn_out_w: split_out_linear_t, W.linear_attn_out_s: _wrap_u8_split(split_out_linear_t)}
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.split_func_factory = self._SPLIT


_W4A8_MXFP4_CLS = {AttnAtomicWeight: W4a8Mxfp4AttnAtomicWeight, LinearAttnAtomicWeight: W4a8Mxfp4LinearAttnAtomicWeight, MoeAtomicWeight: W4a8Mxfp4MoeAtomicWeight, FfnAtomicWeight: W4a8Mxfp4FfnAtomicWeight, AtomicWeight: W4a8Mxfp4AtomicWeight}


class W4a8Mxfp4Weight(CompositeWeight, QuantWeight):
    quant_weight_kind: Optional[str] = "w4a8_mxfp4"
    w4a8_weight_list = {
        W.attn_qkv_w: W.attn_qkv_s, W.attn_o_w: W.attn_o_s, W.attn_gate_w: W.attn_gate_s, W.linear_attn_qkvz_w: W.linear_attn_qkvz_s,
        W.linear_attn_out_w: W.linear_attn_out_s, W.ffn_w1: W.ffn_s1, W.ffn_w2: W.ffn_s2, W.ffn_w3: W.ffn_s3, W.ffn_w13: W.ffn_s13, W.moe_w1: W.moe_s1, W.moe_w2: W.moe_s2,
    }

    @classmethod
    def support(cls, quant_config: QuantizationConfig, src_weight_info: WeightModule) -> bool:
        return bool(quant_config.is_quanted() and quant_config.get_method() == "W4A8_MXFP4" and src_weight_info.name in cls.w4a8_weight_list and not is_v4_weight(src_weight_info) and not _is_fp4_weight_excluded(quant_config, src_weight_info))

    def __init__(self, src_weight_info: WeightModule, quant_config: QuantizationConfig, *args: Any, **kwargs: Any):
        self.scale_suffix, self.group_size, name = quant_config.scale_suffix, quant_config.group_size(), src_weight_info.name
        if name == W.attn_qkv_w:
            assert len(src_weight_info.weights) in (1, 3)
            k, s = self._build_pair(src_weight_info, W.attn_qkv_w, W.attn_qkv_s, concat_0)
        elif name in (W.attn_o_w, W.attn_gate_w, W.linear_attn_out_w):
            k, s = self._build_pair(src_weight_info, name, self.w4a8_weight_list[name], identity)
        elif name == W.linear_attn_qkvz_w:
            assert len(src_weight_info.weights) in (1, 2)
            k, s = self._build_pair(src_weight_info, W.linear_attn_qkvz_w, W.linear_attn_qkvz_s, identity if len(src_weight_info.weights) == 1 else concat_0)
        elif name in (W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13):
            align = src_weight_info.config.align_size
            k, s = self._build_pair(src_weight_info, name, self.w4a8_weight_list[name], identity if name == W.ffn_w2 else functools.partial(pad_w13 if name == W.ffn_w13 else pad, align_size=align, dim=0),
                                    functools.partial(pad, align_size=align // 2 if align > 0 else 0, dim=1) if name == W.ffn_w2 else None,
                                    functools.partial(pad, align_size=align // self.group_size if align > 0 else 0, dim=1) if name == W.ffn_w2 else None)
        elif name in (W.moe_w1, W.moe_w2):
            k, s = self._build_pair(src_weight_info, name, self.w4a8_weight_list[name], stack_moe_w1 if name == W.moe_w1 else stack_, preshard=src_weight_info.enable_pure_tp_preshard and not src_weight_info.stacked_ckpt_keys)
        else:
            raise ValueError(f"Unsupported W4A8_MXFP4 weight name: {name}")
        sub_weights = {k.name: k, s.name: s}
        super().__init__(sub_weights, quant_config=quant_config, *args, **kwargs)
        self.kernel, self.scale = sub_weights[k.name], sub_weights[s.name]

    def _build_pair(self, src_weight_info: WeightModule, weight_key: str, scale_key: str, process_fn: Any, kernel_process_fn: Any = None, scale_process_fn: Any = None, preshard: bool = False):
        ws, cfg = src_weight_info.weights, src_weight_info.config
        w_ckpts = [CkptWeightInfo(w.name[: -len(W_SUFFIX)] + QW_SUFFIX, w.merge_fun) for w in ws]
        s_ckpts = [CkptWeightInfo(w.name[: -len(W_SUFFIX)] + self.scale_suffix, _wrap_u8_process(w.merge_fun)) for w in ws]
        cls = _resolve_atomic_weight_cls(src_weight_info, _W4A8_MXFP4_CLS)
        kp, sp = kernel_process_fn or process_fn, scale_process_fn or process_fn
        if cls is W4a8Mxfp4LinearAttnAtomicWeight:
            return cls(weight_key, w_ckpts, kp, cfg, torch.int8), cls(scale_key, s_ckpts, _wrap_u8_process(sp), cfg, torch.float8_e8m0fnu)
        kw = {"config": cfg, **({"enable_pure_tp_preshard": preshard} if cls is W4a8Mxfp4MoeAtomicWeight else {})}
        return cls(weight_key, w_ckpts, kp, data_type=torch.int8, **kw), cls(scale_key, s_ckpts, _wrap_u8_process(sp), data_type=torch.float8_e8m0fnu, **kw)

    def _postprocess(self, tensor: Union[torch.Tensor, Dict[str, torch.Tensor]], device: str, load_config: LoadConfig):
        return CompositeWeight._postprocess(self, tensor, device, load_config)
