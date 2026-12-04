"""ERNIE-5.5 mixed-precision NVFP4 (routed experts) + FP8_PER_BLOCK + BF16 loaders."""

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch

from rtp_llm.config.quant_config import (Fp8BlockWiseQuantConfig, ModelOptFp4Config, QuantizationConfig)
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (_Fp8ExpertTensorSource,
    quantize_selected_experts_nvfp4, resolve_nvfp4_quant_params,
)
from rtp_llm.model_loader.per_block_fp8_quant_weight import (_ERNIE55_FP8_WEIGHT_LIST,
    create_w8a8_fp8_per_block_weight, is_ernie55_weight,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import (CompositeWeight, QuantWeight, WeightModule)
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity

_ERNIE_ROUTED_COMPANIONS: Dict[str, Tuple[str, str, str]] = {
    W.ernie_routed_w1_w: (W.ernie_routed_w1_s, W.ernie_routed_w1_s2, W.ernie_routed_w1_i_s),
    W.ernie_routed_w2_w: (W.ernie_routed_w2_s, W.ernie_routed_w2_s2, W.ernie_routed_w2_i_s),
    W.ernie_routed_w3_w: (W.ernie_routed_w3_s, W.ernie_routed_w3_s2, W.ernie_routed_w3_i_s),
}

def _strip_w(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name

def _add_db_names(names: set[str], lc: LoadConfig, cands: Iterable[str]) -> set[str]:
    db = lc.database
    if db is not None:
        try:
            has_tensor = db.has_tensor
        except AttributeError:
            has_tensor = None
        if has_tensor is not None:
            names.update(c for c in cands if has_tensor(c))
    return names

class Ernie55MixedFp8Weight(CompositeWeight, QuantWeight):
    """ERNIE-5.5 128x128 UE8M0 FP8 weight wrapper under ``ModelOptFp4Config``."""

    ERNIE_S_SUFFIX = "_scale_inv"

    @classmethod
    def support(cls, quant_config: QuantizationConfig, src_weight_info: WeightModule) -> bool:
        return (
            quant_config.is_modelopt_fp4 and is_ernie55_weight(src_weight_info)
            and quant_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
            and src_weight_info.name != W.ernie_indexer_wq_b_w and src_weight_info.name in _ERNIE55_FP8_WEIGHT_LIST)

    def __init__(self, src_weight_info: WeightModule, quant_config: QuantizationConfig, *args: Any, **kwargs: Any):
        self.group_size = Fp8BlockWiseQuantConfig.DEFAULT_FP8_QUANT_BLOCK_SIZE
        self._fun = src_weight_info.process_fun
        ws = [CkptWeightInfo(c.name, c.merge_fun) for c in src_weight_info.weights]
        self._s_groups = ([CkptWeightInfo(c.name + self.ERNIE_S_SUFFIX, c.merge_fun) for c in ws],
            [CkptWeightInfo(_strip_w(c.name) + ".weight_scale", c.merge_fun) for c in ws],
        )
        cfg = src_weight_info.config
        mk = create_w8a8_fp8_per_block_weight
        s_name = _ERNIE55_FP8_WEIGHT_LIST[src_weight_info.name]
        self._raw_kernel = mk(src_weight_info, src_weight_info.name, ws, self._fun, data_type=None, config=cfg)
        k_w = mk(src_weight_info, src_weight_info.name, ws, self._fun, data_type=torch.float8_e4m3fn, config=cfg)
        s_w = mk(src_weight_info, s_name, [], self._fun, data_type=torch.float32, config=cfg)
        subs = {src_weight_info.name: k_w, s_name: s_w}
        CompositeWeight.__init__(self, subs, quant_config=quant_config, *args, **kwargs)
        self.kernel, self.scale = subs[src_weight_info.name], subs[s_name]

    def _load_scale(self, ts: TensorSource, lid: Optional[int]) -> Optional[torch.Tensor]:
        for grp in self._s_groups:
            names = [i.tensor_name(lid) if lid is not None else i.name for i in grp]
            if all(ts.has_tensor(n) for n in names):
                vals = [i.merge_fun(ts.load_tensor(n, data_type=None)).float() for i, n in zip(grp, names)]
                return self._fun(vals).float()
        return None

    def _load_raw_tensor(self, ts: TensorSource, lid: Optional[int], dev: str, lc: LoadConfig):
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            ceil_to_ue8m0,
            per_block_cast_to_fp8,
        )

        sc = self._load_scale(ts, lid)
        if sc is not None:
            raw = self.kernel._load_raw_tensor(ts, lid, dev, lc)[self.kernel.name]
            if raw.ndim != 2:
                raise ValueError(f"Expected 2D weight for {self.kernel.name}, got {raw.shape}")
            sc_f = sc.float()
            pos = sc_f[sc_f > 0]
            if pos.numel() == 0 or bool(torch.equal(pos, ceil_to_ue8m0(pos))):
                return {self.kernel.name: raw.contiguous(), self.scale.name: sc_f.contiguous()}
            rows, cols = int(raw.shape[0]), int(raw.shape[1])
            bs = self.group_size
            expanded_sc = (
                sc_f.to(raw.device)
                .repeat_interleave(bs, dim=0)[:rows, :]
                .repeat_interleave(bs, dim=1)[:, :cols]
            )
            wdev = dev if torch.device(dev).type == "cuda" else "cpu"
            deq = (raw.float() * expanded_sc).to(device=wdev, dtype=torch.bfloat16)
            w_fp8, w_sc = per_block_cast_to_fp8(deq, use_ue8m0=True)
            return {self.kernel.name: w_fp8.contiguous(), self.scale.name: w_sc.float().contiguous()}

        raw = self._raw_kernel._load_raw_tensor(ts, lid, dev, lc)[self.kernel.name]
        if raw.ndim != 2:
            raise ValueError(f"Expected 2D weight for {self.kernel.name}, got {raw.shape}")
        wdev = dev if torch.device(dev).type == "cuda" else "cpu"
        w_fp8, w_sc = per_block_cast_to_fp8(raw.to(wdev), use_ue8m0=True)
        return {self.kernel.name: w_fp8.contiguous(), self.scale.name: w_sc.float().contiguous()}

    def get_tensor_names(self, lid: Optional[int], lc: LoadConfig) -> set[str]:
        names = set(self._raw_kernel.get_tensor_names(lid, lc))
        cands = [i.tensor_name(lid) if lid is not None else i.name for g in self._s_groups for i in g]
        return _add_db_names(names, lc, cands)

class Ernie55Nvfp4MoeWeight(CompositeWeight, QuantWeight):
    """ERNIE-5.5 routed expert NVFP4 loader (online BF16/F32/FP8 or pre-quantized)."""

    ernie_moe_weight_list = list(_ERNIE_ROUTED_COMPANIONS)

    @classmethod
    def support(cls, quant_config: QuantizationConfig, src_weight_info: WeightModule) -> bool:
        return (
            quant_config.is_modelopt_fp4 and src_weight_info.is_moe_weight
            and src_weight_info.name in _ERNIE_ROUTED_COMPANIONS
        )

    def __init__(self, src_weight_info: MoeAtomicWeight, quant_config: QuantizationConfig, *args: Any, **kwargs: Any):
        sn, s2n, isn = _ERNIE_ROUTED_COMPANIONS[src_weight_info.name]
        stacked = src_weight_info.stacked_ckpt_keys

        def _mk(nm: str, dt: Optional[torch.dtype], has_src: bool = False) -> MoeAtomicWeight:
            w, fn, st = (
                (src_weight_info.weights, src_weight_info.process_fun, stacked)
                if has_src
                else ([], identity, False)
            )
            return MoeAtomicWeight(name=nm, weights=w, process_fun=fn, data_type=dt, config=src_weight_info.config,
                stacked_ckpt_keys=st,
            )

        self._raw_kernel = _mk(src_weight_info.name, None, True)
        subs = [_mk(src_weight_info.name, torch.uint8, True), _mk(sn, torch.float8_e4m3fn), _mk(s2n, torch.float32),
            _mk(isn, torch.float32),
        ]
        smap = {w.name: w for w in subs}
        clean_kw = {k: v for k, v in kwargs.items() if k != "name"}
        CompositeWeight.__init__(self, smap, quant_config=quant_config, name=src_weight_info.name, *args, **clean_kw)
        self.kernel, self.scale, self.scale_2, self.input_scale = (smap[w.name] for w in subs)
        self._names = (src_weight_info.name, sn, s2n, isn)
        self._bs, self._is, self._cache = resolve_nvfp4_quant_params(quant_config)

    def _load_prequantized(
        self, ts: TensorSource, lid: Optional[int], sel: List[int], dev: str
    ) -> Dict[str, torch.Tensor]:
        names = self._names
        cols: Dict[str, List[torch.Tensor]] = {n: [] for n in names}
        cw = self._raw_kernel.weights[0]
        for eid in sel:
            wn = self._raw_kernel._ckpt_name(cw, lid, eid)
            p = _strip_w(wn)
            w = ts.load_tensor(wn, data_type=None)[0]
            s = ts.load_tensor(p + ".weight_scale", data_type=None)[0]
            s2 = ts.load_tensor(p + ".weight_scale_2", data_type=torch.float32)[0]
            has_is = ts.has_tensor(p + ".input_scale")
            i_s = (
                ts.load_tensor(p + ".input_scale", data_type=torch.float32)[0]
                if has_is
                else torch.tensor(self._is, dtype=torch.float32)
            )
            w_u8 = w if w.dtype == torch.uint8 else w.view(torch.uint8)
            s_f8 = (s.view(torch.float8_e4m3fn) if s.dtype == torch.uint8 else s.to(torch.float8_e4m3fn))
            cols[names[0]].append(w_u8.contiguous())
            cols[names[1]].append(s_f8.contiguous())
            cols[names[2]].append(s2.float().reshape(()))
            cols[names[3]].append(i_s.float().reshape(()))
        d = torch.device(dev)
        return {k: torch.stack(v, dim=0).to(d) for k, v in cols.items()}

    def _load_raw_tensor(self, ts: TensorSource, lid: Optional[int], dev: str, lc: LoadConfig):
        sel = list(lc.get_selected_experts(lid, self.kernel.config.expert_num))
        if not sel:
            raise ValueError("Ernie55Nvfp4MoeWeight requires at least one local expert")
        ck0 = self._raw_kernel._ckpt_name(self._raw_kernel.weights[0], lid, sel[0])
        p0 = _strip_w(ck0)
        if ts.has_tensor(p0 + ".weight_scale") and ts.has_tensor(p0 + ".weight_scale_2"):
            return self._load_prequantized(ts, lid, sel, dev)
        is_fp8 = ts.has_tensor(ck0 + "_scale_inv")
        src = (_Fp8ExpertTensorSource(ts, Fp8BlockWiseQuantConfig.DEFAULT_FP8_QUANT_BLOCK_SIZE) if is_fp8 else ts)
        qdev = dev if torch.device(dev).type == "cuda" else "cpu"
        return quantize_selected_experts_nvfp4(self._raw_kernel, src, lid, sel, load_config=lc, names=self._names,
            block_size=self._bs, input_scale=self._is, cache=self._cache, source_fp8=is_fp8, load_device="cpu",
            quant_device=qdev, out_device=dev,
        )

    def get_tensor_names(self, lid: Optional[int], lc: LoadConfig) -> set[str]:
        names = set(self._raw_kernel.get_tensor_names(lid, lc))
        cands = [
            c
            for n in list(names)
            for p in (_strip_w(n),)
            for c in (p + ".weight_scale", p + ".weight_scale_2", p + ".input_scale", n + "_scale_inv")
        ]
        return _add_db_names(names, lc, cands)

    def _postprocess(self, tensor: Union[torch.Tensor, Dict[str, torch.Tensor]], dev: str, lc: LoadConfig):
        d = torch.device(dev)
        return ({k: v.to(d) for k, v in tensor.items()} if type(tensor) is dict else tensor.to(d))
