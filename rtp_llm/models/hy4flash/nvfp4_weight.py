"""Hy4-Flash mixed-precision NVFP4 (routed MoE) + FP8 W8A8 (linear) weight loaders."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch

from rtp_llm.config.quant_config import ModelOptFp4Config, QuantizationConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    NVFP4_BLOCK_SIZE,
    quantize_expert_to_nvfp4,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CompositeWeight,
    QuantWeight,
    WeightModule,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
    ceil_to_ue8m0,
    per_block_cast_to_fp8,
)
from rtp_llm.utils.model_weight import CkptWeightInfo, identity

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _load_one_tensor(src: Any, key: str, dtype: Any) -> torch.Tensor:
    """Unpack single-element list returned by TensorSource.load_tensor."""
    ts = src.load_tensor(key, dtype)
    if torch.is_tensor(ts):
        return ts
    if not ts:
        raise KeyError(f"Missing tensor for key {key!r}")
    return ts[0] if len(ts) == 1 else torch.cat(ts, dim=0)


def _stem(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name


def is_hy4_nvfp4_moe(quant_config: Optional[QuantizationConfig]) -> bool:
    """Return True when Hy4-Flash routed MoE experts load/quantize to NVFP4."""
    return quant_config is not None and bool(quant_config.is_modelopt_fp4)


def is_hy4_hybrid_fp8(quant_config: Optional[QuantizationConfig]) -> bool:
    """Return True when attention/dense/shared/latent weights use FP8 block-128 UE8M0."""
    return (
        is_hy4_nvfp4_moe(quant_config)
        and quant_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
    )


def quantize_linear_to_fp8_ue8m0(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16/FP16/FP32 ``[N, K]`` -> ``(float8_e4m3fn, float32 UE8M0)``."""
    if w.dim() != 2:
        raise ValueError(
            f"quantize_linear_to_fp8_ue8m0 expects 2D tensor, got {tuple(w.shape)}"
        )
    wq, ws = per_block_cast_to_fp8(w.contiguous(), use_ue8m0=True)
    return wq.contiguous(), ws.to(torch.float32).contiguous()


def dequantize_nvfp4_weight(
    packed_u8: torch.Tensor,
    block_scale_e4m3: torch.Tensor,
    weight_scale_2: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    block_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 packed E2M1 ``[..., K//2]`` uint8 to ``[..., K]``."""
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed_u8.device)
    lo, hi = lut[(packed_u8 & 0x0F).long()], lut[((packed_u8 >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(
        *packed_u8.shape[:-1], int(packed_u8.shape[-1]) * 2
    )
    gs = weight_scale_2.to(device=packed_u8.device, dtype=torch.float32)
    while gs.dim() < vals.dim():
        gs = gs.unsqueeze(-1)
    scales = block_scale_e4m3.to(device=packed_u8.device, dtype=torch.float32)
    eff = (scales * gs).repeat_interleave(block_size, dim=-1)[..., : vals.shape[-1]]
    return (vals * eff).to(dtype)


def _dequantize_block_fp8(
    w: torch.Tensor,
    s: torch.Tensor,
    block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    rows, cols = int(w.shape[-2]), int(w.shape[-1])
    se = (
        s.float()
        .repeat_interleave(block_size, dim=-2)[..., :rows, :]
        .repeat_interleave(block_size, dim=-1)[..., :, :cols]
    )
    return (w.float() * se).to(dtype)


def _is_ue8m0_scale(scale: torch.Tensor) -> bool:
    pos = scale.float()[scale.float() > 0]
    return pos.numel() == 0 or bool(torch.equal(pos, ceil_to_ue8m0(pos)))


def _select_vec_or_scalar(
    t: torch.Tensor, idx_t: torch.Tensor, count: int
) -> torch.Tensor:
    if t.ndim == 0 or t.numel() == 1:
        return t.reshape(1).expand(count).contiguous()
    return t.reshape(-1).index_select(0, idx_t).contiguous()


class Hy4OnlineFp8BlockWeight(CompositeWeight, QuantWeight):
    """Wrap a 2D Hy4-Flash linear weight for block-128 UE8M0 FP8 W8A8 execution."""

    @classmethod
    def support(cls, quant_config: QuantizationConfig, src: WeightModule) -> bool:
        return False

    def __init__(
        self,
        src_weight_info: AtomicWeight,
        scale_name: str,
        quant_config: QuantizationConfig,
        scale_ckpt_name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ):
        params = src_weight_info.extract_params(
            src_weight_info.__class__, src_weight_info, quant_config
        )
        params["data_type"] = (
            torch.float8_e4m3fn if scale_ckpt_name is not None else None
        )
        kernel = src_weight_info.__class__(**params)
        s_ckpts = [CkptWeightInfo(scale_ckpt_name, identity)] if scale_ckpt_name else []
        scale = AtomicWeight(
            name=scale_name,
            weights=s_ckpts,
            process_fun=identity,
            data_type=torch.float32,
        )
        self._scale_ckpt_template = scale_ckpt_name
        CompositeWeight.__init__(
            self,
            {kernel.name: kernel, scale.name: scale},
            quant_config=quant_config,
            name=src_weight_info.name,
            **{k: v for k, v in kwargs.items() if k != "name"},
        )
        self.kernel, self.scale = kernel, scale

    def get_tensor_names(
        self, layer_id: Optional[int], load_config: LoadConfig
    ) -> set[str]:
        names = set(self.kernel.get_tensor_names(layer_id, load_config))
        if self._scale_ckpt_template is not None and layer_id is not None:
            names.add(self._scale_ckpt_template.format(i=str(layer_id)))
        return names

    def _load_raw_tensor(
        self, src: TensorSource, lid: Optional[int], dev: str, lc: LoadConfig
    ):
        raw = self.kernel._load_raw_tensor(src, lid, dev, lc)
        if self._scale_ckpt_template is not None:
            cname = (
                self._scale_ckpt_template.format(i=str(lid))
                if lid is not None
                else self._scale_ckpt_template
            )
            if src.has_tensor(cname):
                raw.update(self.scale._load_raw_tensor(src, lid, dev, lc))
        return raw

    def _split(
        self, tensor: Union[torch.Tensor, Dict[str, torch.Tensor]], lc: LoadConfig
    ):
        if type(tensor) is not dict:
            return super()._split(tensor, lc)
        kt = tensor[self.kernel.name] if self.kernel.name in tensor else None
        st = tensor[self.scale.name] if self.scale.name in tensor else None
        res = self.kernel._split({self.kernel.name: kt}, lc)
        if st is not None:
            lk = res[self.kernel.name]
            sharded = (
                lc.tp_size > 1
                and kt.dim() == 2
                and st.dim() == 2
                and lk.shape != kt.shape
            )
            aligned = any(
                lk.shape[ax] != kt.shape[ax]
                and lk.shape[ax] % 128 == 0
                and kt.shape[ax] % 128 == 0
                for ax in (0, 1)
            )
            if sharded and not aligned:
                res = self.kernel._split(
                    {self.kernel.name: _dequantize_block_fp8(kt, st)}, lc
                )
            else:
                res.update(self.scale._split({self.scale.name: st}, lc))
        return res

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        dev: str,
        lc: LoadConfig,
    ):
        lk = tensor[self.kernel.name]
        ls = tensor[self.scale.name] if self.scale.name in tensor else None
        if ls is not None:
            if lk.dtype == torch.float8_e4m3fn and _is_ue8m0_scale(ls):
                wq, ws = lk.contiguous(), ls.to(torch.float32).contiguous()
            else:
                wq, ws = quantize_linear_to_fp8_ue8m0(_dequantize_block_fp8(lk, ls))
        else:
            if lk.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise TypeError(
                    f"Hy4OnlineFp8BlockWeight {self.kernel.name}: unsupported dtype {lk.dtype}"
                )
            wq, ws = quantize_linear_to_fp8_ue8m0(lk)
        out = {}
        out.update(self.kernel._postprocess({self.kernel.name: wq}, dev, lc))
        out.update(self.scale._postprocess({self.scale.name: ws}, dev, lc))
        return out


class Hy4Nvfp4MoeWeight(CompositeWeight, QuantWeight):
    """EP-aware NVFP4 W4A4 weight loader/quantizer for Hy4-Flash routed experts."""

    @classmethod
    def support(cls, quant_config: QuantizationConfig, src: WeightModule) -> bool:
        return False

    def __init__(
        self,
        src_kernel: MoeAtomicWeight,
        scale_name: str,
        scale_2_name: str,
        input_scale_name: str,
        quant_config: ModelOptFp4Config,
        prequant_nvfp4: bool = False,
        source_fp8_scale_ckpts: Optional[Sequence[CkptWeightInfo]] = None,
        *args: Any,
        **kwargs: Any,
    ):
        src_fp8_ckpts = list(source_fp8_scale_ckpts or ())
        try:
            stacked = src_kernel.stacked_ckpt_keys
        except AttributeError:
            stacked = False
        kw = dict(
            name=src_kernel.name,
            weights=src_kernel.weights,
            process_fun=src_kernel.process_fun,
            data_type=(
                torch.uint8
                if prequant_nvfp4
                else (torch.float8_e4m3fn if src_fp8_ckpts else None)
            ),
            config=src_kernel.config,
            stacked_ckpt_keys=stacked,
        )
        kernel = MoeAtomicWeight(**kw)
        sub_w: Dict[str, WeightModule] = {kernel.name: kernel}
        comp = {}
        for sn, dt in (
            (scale_name, torch.float8_e4m3fn),
            (scale_2_name, torch.float32),
            (input_scale_name, torch.float32),
        ):
            m = MoeAtomicWeight(
                name=sn,
                weights=[],
                process_fun=identity,
                data_type=dt,
                config=src_kernel.config,
            )
            sub_w[sn] = comp[sn] = m
        CompositeWeight.__init__(
            self,
            sub_w,
            quant_config=quant_config,
            name=kernel.name,
            **{k: v for k, v in kwargs.items() if k != "name"},
        )
        self.kernel, self.scale, self.scale_2, self.input_scale = (
            kernel,
            comp[scale_name],
            comp[scale_2_name],
            comp[input_scale_name],
        )
        self._prequant_nvfp4 = bool(prequant_nvfp4)
        self._source_fp8_scale_ckpts = list(source_fp8_scale_ckpts or ())
        self._block_size = max(int(quant_config.group_size() or 16), NVFP4_BLOCK_SIZE)
        amax = quant_config.activation_amax
        self._default_input_scale = (
            0.0 if amax is None else float(amax) / (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX)
        )

    def get_tensor_names(self, lid: Optional[int], lc: LoadConfig) -> set[str]:
        names = set(self.kernel.get_tensor_names(lid, lc))
        if self._prequant_nvfp4:
            bases = (
                [w.tensor_name(lid) for w in self.kernel.weights if lid is not None]
                if self.kernel.stacked_ckpt_keys
                else list(names)
            )
            for b in bases:
                st = _stem(b)
                names.update(
                    (f"{st}.weight_scale", f"{st}.weight_scale_2", f"{st}.input_scale")
                )
        elif self._source_fp8_scale_ckpts and lid is not None:
            for cw in self._source_fp8_scale_ckpts:
                if self.kernel.stacked_ckpt_keys:
                    names.add(cw.tensor_name(lid))
                else:
                    for eid in lc.get_selected_experts(
                        lid, self.kernel.config.expert_num
                    ):
                        names.add(self.kernel._ckpt_name(cw, lid, eid))
        return names

    def _split(
        self, tensor: Union[torch.Tensor, Dict[str, torch.Tensor]], lc: LoadConfig
    ):
        return tensor

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        dev: str,
        lc: LoadConfig,
    ):
        out: Dict[str, torch.Tensor] = {}
        for k, sw in self.sub_weights.items():
            if k in tensor and tensor[k] is not None:
                out.update(sw._postprocess({k: tensor[k]}, dev, lc))
        return out

    def _nvfp4_out(
        self, w: torch.Tensor, s: torch.Tensor, s2: torch.Tensor, i_s: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        return {
            self.kernel.name: w,
            self.scale.name: s,
            self.scale_2.name: s2,
            self.input_scale.name: i_s,
        }

    def _load_prequant_nvfp4(
        self, src: TensorSource, lid: Optional[int], sel: Sequence[int]
    ) -> Dict[str, torch.Tensor]:
        n_sel = len(sel)
        if self.kernel.stacked_ckpt_keys:
            wn = self.kernel.weights[0].tensor_name(lid)
            st, idx_t = _stem(wn), torch.as_tensor(list(sel), dtype=torch.long)
            w = (
                _load_one_tensor(src, wn, torch.uint8)
                .index_select(0, idx_t)
                .contiguous()
            )
            s = (
                _load_one_tensor(src, f"{st}.weight_scale", torch.float8_e4m3fn)
                .index_select(0, idx_t)
                .contiguous()
            )
            s2 = _select_vec_or_scalar(
                _load_one_tensor(src, f"{st}.weight_scale_2", torch.float32),
                idx_t,
                n_sel,
            )
            if src.has_tensor(f"{st}.input_scale"):
                i_s = _select_vec_or_scalar(
                    _load_one_tensor(src, f"{st}.input_scale", torch.float32),
                    idx_t,
                    n_sel,
                )
            else:
                i_s = torch.full(
                    (n_sel,), self._default_input_scale, dtype=torch.float32
                )
            return self._nvfp4_out(w, s, s2, i_s)

        wl, sl, s2l, il = [], [], [], []
        for eid in sel:
            pw, ps, ps2, pi = [], [], [], []
            for cw in self.kernel.weights:
                wn = self.kernel._ckpt_name(cw, lid, eid)
                st = _stem(wn)
                pw.append(_load_one_tensor(src, wn, torch.uint8))
                ps.append(
                    _load_one_tensor(src, f"{st}.weight_scale", torch.float8_e4m3fn)
                )
                ps2.append(
                    _load_one_tensor(
                        src, f"{st}.weight_scale_2", torch.float32
                    ).reshape(())
                )
                if src.has_tensor(f"{st}.input_scale"):
                    pi.append(
                        _load_one_tensor(
                            src, f"{st}.input_scale", torch.float32
                        ).reshape(())
                    )
            if len(pw) > 1 and not all(torch.equal(p, ps2[0]) for p in ps2[1:]):
                parts = [
                    dequantize_nvfp4_weight(w, s, s2, torch.bfloat16, self._block_size)
                    for w, s, s2 in zip(pw, ps, ps2)
                ]
                qp, qs, qs2 = quantize_expert_to_nvfp4(
                    torch.cat(parts, dim=-2), block_size=self._block_size
                )
                wl.append(qp)
                sl.append(qs)
                s2l.append(qs2.reshape(()))
            else:
                wl.append(torch.cat(pw, dim=-2) if len(pw) > 1 else pw[0])
                sl.append(torch.cat(ps, dim=-2) if len(ps) > 1 else ps[0])
                s2l.append(ps2[0])
            il.append(
                torch.stack(pi).max()
                if len(pi) == len(pw)
                else torch.tensor(self._default_input_scale, dtype=torch.float32)
            )
        return self._nvfp4_out(
            torch.stack(wl).contiguous(),
            torch.stack(sl).contiguous(),
            torch.stack(s2l).contiguous(),
            torch.stack(il).contiguous(),
        )

    def _load_split_expert(
        self, src: TensorSource, lid: Optional[int], eid: int
    ) -> torch.Tensor:
        parts = []
        raw_dtype = torch.float8_e4m3fn if self._source_fp8_scale_ckpts else None
        for idx, cw in enumerate(self.kernel.weights):
            pw = _load_one_tensor(src, self.kernel._ckpt_name(cw, lid, eid), raw_dtype)
            if idx < len(self._source_fp8_scale_ckpts):
                sn = self.kernel._ckpt_name(self._source_fp8_scale_ckpts[idx], lid, eid)
                if src.has_tensor(sn):
                    pw = _dequantize_block_fp8(
                        pw, _load_one_tensor(src, sn, torch.float32)
                    )
            parts.append(pw)
        return torch.cat(parts, dim=-2) if len(parts) > 1 else parts[0]

    def _load_raw_tensor(
        self, src: TensorSource, lid: Optional[int], dev: str, lc: LoadConfig
    ):
        sel = list(lc.get_selected_experts(lid, self.kernel.config.expert_num))
        if not sel:
            raise ValueError("Hy4Nvfp4MoeWeight requires at least one local expert")
        if self._prequant_nvfp4:
            return self._load_prequant_nvfp4(src, lid, sel)

        fp8_ss, stk = None, None
        if self.kernel.stacked_ckpt_keys:
            if self._source_fp8_scale_ckpts:
                sn = self._source_fp8_scale_ckpts[0].tensor_name(lid)
                if src.has_tensor(sn):
                    fp8_ss = _load_one_tensor(src, sn, torch.float32)
            stk = self.kernel._load_raw_tensor(src, lid, dev, lc)[self.kernel.name]

        out = None
        for idx, eid in enumerate(sel):
            ew = stk[idx] if stk is not None else self._load_split_expert(src, lid, eid)
            if stk is not None and fp8_ss is not None:
                ew = _dequantize_block_fp8(ew, fp8_ss[eid])
            if ew.dim() != 2:
                raise ValueError(
                    f"Hy4Nvfp4MoeWeight expected 2D expert, got {tuple(ew.shape)}"
                )
            packed, scale, scale_2 = quantize_expert_to_nvfp4(
                ew, block_size=self._block_size
            )
            if out is None:
                n, pd = len(sel), packed.device
                out = self._nvfp4_out(
                    torch.empty((n, *packed.shape), dtype=packed.dtype, device=pd),
                    torch.empty((n, *scale.shape), dtype=scale.dtype, device=pd),
                    torch.empty((n,), dtype=torch.float32, device=pd),
                    torch.full(
                        (n,), self._default_input_scale, dtype=torch.float32, device=pd
                    ),
                )
            out[self.kernel.name][idx].copy_(packed)
            out[self.scale.name][idx].copy_(scale)
            out[self.scale_2.name][idx].copy_(scale_2.reshape(()))
        return out
