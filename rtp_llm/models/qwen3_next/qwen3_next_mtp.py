import functools
import json
import os
import struct
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.hybrid_kv_cache import build_hybrid_kv_cache_spec_descs
from rtp_llm.models.qwen3_next.qwen3_next import (
    Qwen35Dense,
    Qwen35Moe,
    Qwen3Next,
    Qwen3NextBase,
)
from rtp_llm.models.qwen3_next.qwen3_next_weight import (
    Qwen3NextWeight,
    build_qwen35_dense_ffn_weights,
    plus_one,
)
from rtp_llm.ops import HybridAttentionType, KVCacheSpecType, RopeStyle
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_id, transpose

_D2T_KEY_CANDIDATES = (("mtp.d2t_map", False), ("d2t_map", False), ("model.d2t", False), ("d2t", True), ("mtp.d2t", True))
_FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_E2M1_LUT = _FP4_E2M1_POS + tuple(-v for v in _FP4_E2M1_POS)


def _d2t_offset_to_absolute(ts: List[torch.Tensor]) -> torch.Tensor:
    offsets = identity(ts).to(torch.int64)
    return offsets + torch.arange(offsets.numel(), dtype=offsets.dtype, device=offsets.device)


def _identity_int64(ts: List[torch.Tensor]) -> torch.Tensor:
    return identity(ts).to(torch.int64)


def _dequantize_mxfp4_to_bf16(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    if packed.dim() != 2 or scale_u8.dim() != 2:
        raise ValueError(f"MXFP4 lm_head expects 2D weight/scale, got {tuple(packed.shape)} and {tuple(scale_u8.shape)}")
    rows, k = packed.shape[0], packed.shape[1] * 2
    if k % 32 != 0 or scale_u8.shape != (rows, k // 32):
        raise ValueError(f"Incompatible MXFP4 shapes {tuple(packed.shape)} and {tuple(scale_u8.shape)}")
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=packed.device)
    pu8 = packed.contiguous().view(torch.uint8)
    vals = lut[torch.stack(((pu8 & 0x0F).to(torch.long), ((pu8 >> 4) & 0x0F).to(torch.long)), -1).reshape(rows, k // 32, 32)]
    exp = scale_u8.contiguous().view(torch.uint8).to(torch.int32)
    scales = torch.where(exp == 0, 2.0**-127, torch.where(exp == 255, 0.0, (exp.clamp(1, 254) << 23).view(torch.float32)))
    return (vals * scales.unsqueeze(-1)).reshape(rows, k).to(torch.bfloat16).contiguous()


def _dequantize_fp8_per_block_rows_to_bf16(weight: torch.Tensor, scale_inv: torch.Tensor, row_idx: Optional[torch.Tensor], bs: int = 128) -> torch.Tensor:
    w_sel = (weight.index_select(0, row_idx) if row_idx is not None else weight).contiguous()
    rows, cols = w_sel.shape
    s = scale_inv.to(device=w_sel.device, dtype=torch.float32)
    if s.dim() == 0 or s.numel() == 1:
        return (w_sel.to(torch.float32) * s.reshape(())).to(torch.bfloat16).contiguous()
    if s.dim() == 2 and s.shape[0] == weight.shape[0] and s.shape[1] == 1:
        return (w_sel.to(torch.float32) * (s.index_select(0, row_idx) if row_idx is not None else s)).to(torch.bfloat16).contiguous()
    if s.dim() != 2:
        raise ValueError(f"Unsupported FP8 lm_head scale_inv shape {tuple(s.shape)}")
    br = (row_idx // bs).to(torch.long) if row_idx is not None else (torch.arange(rows, device=w_sel.device, dtype=torch.long) // bs)
    return (w_sel.to(torch.float32) * s.index_select(0, br).repeat_interleave(bs, 1)[:, :cols]).to(torch.bfloat16).contiguous()


def _load_pruned_mtp_lm_head(ts: List[torch.Tensor], has_scale: bool, d2t_is_offset: bool, expected_draft_vocab: int) -> torch.Tensor:
    if len(ts) != (3 if has_scale else 2):
        raise ValueError(f"Expected {3 if has_scale else 2} tensors for pruned MTP lm_head, got {len(ts)}")
    raw_w, raw_s, raw_d2t = ts[0], (ts[1] if has_scale else None), ts[-1]
    d2t_abs = _d2t_offset_to_absolute([raw_d2t]) if d2t_is_offset else raw_d2t.to(torch.int64)
    if d2t_abs.dim() != 1 or d2t_abs.numel() <= 0 or raw_w.dim() != 2:
        raise ValueError(f"Invalid pruned MTP lm_head shapes d2t={tuple(d2t_abs.shape)} w={tuple(raw_w.shape)}")
    dv = d2t_abs.numel()
    if expected_draft_vocab > 0 and dv != expected_draft_vocab:
        raise ValueError(f"MTP d2t_map length ({dv}) != configured draft vocab_size ({expected_draft_vocab})")
    if raw_w.shape[0] < dv:
        raise ValueError(f"MTP lm_head rows ({raw_w.shape[0]}) smaller than draft vocab ({dv})")
    row_idx = None
    if raw_w.shape[0] > dv:
        row_idx = d2t_abs.to(device=raw_w.device, dtype=torch.long)
        lo, hi = int(row_idx.min().item()), int(row_idx.max().item())
        if lo < 0 or hi >= raw_w.shape[0]:
            raise ValueError(f"MTP d2t_map out of range [0, {raw_w.shape[0]}): [{lo}, {hi}]")
    sel = (lambda t: t.index_select(0, row_idx).contiguous() if row_idx is not None else t.contiguous())
    if raw_s is not None:
        if raw_w.dtype in (torch.int8, torch.uint8):
            return _dequantize_mxfp4_to_bf16(sel(raw_w), sel(raw_s))
        if raw_w.dtype == torch.float8_e4m3fn:
            return _dequantize_fp8_per_block_rows_to_bf16(raw_w, raw_s, row_idx)
        raise ValueError(f"Unsupported quantized MTP lm_head weight dtype {raw_w.dtype} with scale dtype {raw_s.dtype}")
    return sel(raw_w)


class _PrunedMtpLmHeadWeight(AtomicWeight):
    def _get_split_func(self):
        return sp_id

    def _load_raw_tensor(self, tensor_source: Any, layer_id: Optional[int], device: str, load_config: Any):
        before = [cw.merge_fun([x.to(device) for x in tensor_source.load_tensor(cw.tensor_name(layer_id), None)]) for cw in self.weights]
        out = self.process_fun(before).to(device)
        dt = self.data_type if self.data_type is not None else load_config.compute_dtype
        return {self.name: out.to(dt) if (dt is not None and len(before) == 2) else out}


def _read_safetensors_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        hdr = f.read(8)
        hlen = struct.unpack("<Q", hdr)[0] if len(hdr) == 8 else 0
        return {} if (hlen == 0 or hlen > 64 * 1024 * 1024) else json.loads(f.read(hlen).decode("utf-8"))


def _infer_draft_vocab_size_from_ckpt(ckpt_path: str) -> Optional[int]:
    cfg_path = os.path.join(ckpt_path, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if type(raw) is dict:
            text_cfg = raw["text_config"] if "text_config" in raw else None
            for src in (text_cfg, raw):
                if type(src) is dict:
                    for k in ("draft_vocab_size", "mtp_vocab_size"):
                        if k in src and src[k] is not None:
                            return int(src[k])
    idx_p, single = os.path.join(ckpt_path, "model.safetensors.index.json"), os.path.join(ckpt_path, "model.safetensors")
    cands: List[tuple[str, str]] = []
    try:
        if os.path.isfile(idx_p):
            with open(idx_p, "r", encoding="utf-8") as f:
                raw_idx = json.load(f)
                wmap = raw_idx["weight_map"] if "weight_map" in raw_idx else {}
            cands = [(k, os.path.join(ckpt_path, wmap[k])) for k, _ in _D2T_KEY_CANDIDATES if k in wmap]
        elif os.path.isdir(ckpt_path) and os.path.isfile(single):
            cands = [(k, single) for k, _ in _D2T_KEY_CANDIDATES]
    except Exception:
        pass
    for key, shard in cands:
        if os.path.isfile(shard):
            try:
                hdr = _read_safetensors_header(shard)
                meta = hdr[key] if key in hdr else None
                if type(meta) is dict and "shape" in meta and meta["shape"]:
                    return int(meta["shape"][0])
            except Exception:
                continue
    return None


class Qwen3NextMTPWeight(Qwen3NextWeight):
    def __init__(self, *args: List[Any], **kwargs: Dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.prefix, self.model_prefix, self._tie_word_embeddings = "mtp.", "model.", False
        self._d2t_ckpt_name, self._d2t_is_offset, self._lm_head_ckpt_name, self._lm_head_scale_ckpt_name = None, False, "lm_head.weight", None

    def _process_meta(self, meta_dicts: Any, weight_keys: Any):
        super()._process_meta(meta_dicts, weight_keys)
        self._d2t_ckpt_name, self._d2t_is_offset = next(((c, o) for c, o in _D2T_KEY_CANDIDATES if c in weight_keys), (None, False))
        self._lm_head_ckpt_name = (
            "mtp.lm_head.weight" if "mtp.lm_head.weight" in weight_keys
            else ("lm_head.weight" if "lm_head.weight" in weight_keys or not (self._d2t_ckpt_name is not None and self._tie_word_embeddings)
                  else self.model_prefix + "embed_tokens.weight")
        )
        lp = self._lm_head_ckpt_name[: -len(".weight")] if self._lm_head_ckpt_name.endswith(".weight") else self._lm_head_ckpt_name
        self._lm_head_scale_ckpt_name = next((f"{lp}.{s}" for s in ("weight_scale_inv", "weight_scale") if f"{lp}.{s}" in weight_keys), None)

    def _fix_tie_lm_head(self, origin_weight_info: ModelWeightInfo) -> ModelWeightInfo:
        return origin_weight_info if self._d2t_ckpt_name is not None else super()._fix_tie_lm_head(origin_weight_info)

    def _build_lm_head_weight(self) -> AtomicWeight:
        if self._d2t_ckpt_name is None:
            return AtomicWeight(W.lm_head, [CkptWeightInfo(self._lm_head_ckpt_name, identity)], identity)
        ckpts = [CkptWeightInfo(self._lm_head_ckpt_name, identity)]
        if (has_scale := self._lm_head_scale_ckpt_name is not None):
            ckpts.append(CkptWeightInfo(self._lm_head_scale_ckpt_name, identity))
        ckpts.append(CkptWeightInfo(self._d2t_ckpt_name, identity))
        return _PrunedMtpLmHeadWeight(
            W.lm_head, ckpts,
            functools.partial(_load_pruned_mtp_lm_head, has_scale=has_scale, d2t_is_offset=self._d2t_is_offset, expected_draft_vocab=int(self.model_config.vocab_size or 0)),
        )

    def _get_weight_info(self):
        weights: List[WeightModule] = [
            AtomicWeight(W.embedding, [CkptWeightInfo(self.model_prefix + "embed_tokens.weight", identity)], identity),
            self._build_lm_head_weight(),
            AtomicWeight(W.multi_tokens_predict_enorm, [CkptWeightInfo(self.prefix + "pre_fc_norm_embedding.weight", plus_one)], identity),
            AtomicWeight(W.multi_tokens_predict_hnorm, [CkptWeightInfo(self.prefix + "pre_fc_norm_hidden.weight", plus_one)], identity),
            AtomicWeight(W.multi_tokens_predict_eh_proj, [CkptWeightInfo(self.prefix + "fc.weight", identity)], transpose),
            AtomicWeight(W.final_ln_gamma, [CkptWeightInfo(self.prefix + "norm.weight", plus_one)], identity),
        ]
        if self._d2t_ckpt_name is not None:
            weights.append(AtomicWeight(W.multi_tokens_predict_d2t_map, [CkptWeightInfo(self._d2t_ckpt_name, identity)], _d2t_offset_to_absolute if self._d2t_is_offset else _identity_int64, data_type=torch.int64))
        all_lw = [self._create_mqa_weight() + self._create_ffn_weight() + self._create_layer_norm_weight() for _ in range(self._num_layers)]
        return ModelWeightInfo(layer_weights=all_lw, weights=weights)


class Qwen35MoeMTPWeight(Qwen3NextMTPWeight):
    def __init__(self, *args: List[Any], **kwargs: Dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.model_prefix = "model.language_model."


class Qwen35DenseMTPWeight(Qwen35MoeMTPWeight):
    def _create_ffn_weight(self) -> List[WeightModule]:
        return build_qwen35_dense_ffn_weights(self.prefix, self._align_size, self.ffn_config)


def _ckpt_has_weight_key(ckpt_path: Optional[str], weight_key: str) -> bool:
    if not ckpt_path or not os.path.isdir(ckpt_path):
        return False
    idx_p, single = os.path.join(ckpt_path, "model.safetensors.index.json"), os.path.join(ckpt_path, "model.safetensors")
    try:
        if os.path.isfile(idx_p):
            with open(idx_p, "r", encoding="utf-8") as f:
                raw_idx = json.load(f)
                wmap = raw_idx["weight_map"] if "weight_map" in raw_idx else {}
                return weight_key in wmap
        if os.path.isfile(single):
            return weight_key in _read_safetensors_header(single)
    except Exception:
        return False
    return False


class Qwen3NextMTPMixin:
    _mtp_moe_layer_index = (0,)
    _mtp_use_base_rope = False

    def support_pp(self) -> bool:
        return False

    @classmethod
    def speculative_weight_alias_names(cls, target_model: Qwen3NextBase, draft_model_config: ModelConfig) -> tuple[str, ...]:
        if not target_model.supports_qwen3_next_mtp_weight_sharing or target_model.model_config.is_mtp:
            raise TypeError("Qwen3Next MTP requires a Qwen3NextBase target owner")
        if target_model.weight is None:
            return ()
        tc = target_model.model_config
        if int(draft_model_config.hidden_size) != int(tc.hidden_size) or draft_model_config.data_type != tc.data_type:
            return ()
        draft_ckpt, names = draft_model_config.ckpt_path, []
        draft_in = int(draft_model_config.input_vocab_size or draft_model_config.vocab_size)
        if (
            draft_in == int(tc.vocab_size) and bool(tc.embedding_replicated) == bool(draft_model_config.embedding_replicated)
            and target_model.weight.get_global_weight_or_none(W.embedding) is not None and not _ckpt_has_weight_key(draft_ckpt, "mtp.embed_tokens.weight")
        ):
            names.append(W.embedding)
        if (
            int(draft_model_config.vocab_size) == int(tc.vocab_size) and not tc.enable_output_vocab_pruning and not draft_model_config.enable_output_vocab_pruning
            and bool(tc.lm_head_replicated) == bool(draft_model_config.lm_head_replicated) and bool(tc.enable_fp32_lm_head) == bool(draft_model_config.enable_fp32_lm_head)
            and target_model.weight.get_global_weight_or_none(W.lm_head) is not None and not _ckpt_has_weight_key(draft_ckpt, "mtp.lm_head.weight")
        ):
            names.append(W.lm_head)
        return tuple(names)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        dv = _infer_draft_vocab_size_from_ckpt(ckpt_path)
        if dv is not None and dv > 0 and dv != int(config.vocab_size):
            config.input_vocab_size, config.vocab_size, config.lm_head_replicated, config.enable_fp32_lm_head = int(config.vocab_size), int(dv), True, False
        config.hybrid_attention_config.hybrid_attention_types = [HybridAttentionType.NONE]
        config.linear_attention_config.supports_history_state_reclaim = False
        config.moe_layer_index, config.num_layers, config.is_mtp = list(cls._mtp_moe_layer_index), 1, True
        if cls._mtp_use_base_rope:
            config.attn_config.rope_config.style = RopeStyle.Base
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        model_config.kv_cache_spec_descs = build_hybrid_kv_cache_spec_descs([HybridAttentionType.NONE], KVCacheSpecType.MHA)

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel

        self.py_model = Qwen3NextMTPModel(
            self.model_config, self.parallelism_config, self.weight, max_generate_batch_size=self.max_generate_batch_size,
            moe_config=self.moe_config, fmha_config=self.fmha_config, py_hw_kernel_config=self.hw_kernel_config,
        )


class Qwen3NextMTP(Qwen3NextMTPMixin, Qwen3Next):
    @staticmethod
    def get_weight_cls():
        return Qwen3NextMTPWeight


class Qwen35MoeMTP(Qwen3NextMTPMixin, Qwen35Moe):
    _mtp_use_base_rope = True

    @staticmethod
    def get_weight_cls():
        return Qwen35MoeMTPWeight


class Qwen35DenseMTP(Qwen3NextMTPMixin, Qwen35Dense):
    _mtp_moe_layer_index = ()
    _mtp_use_base_rope = True

    @staticmethod
    def get_weight_cls():
        return Qwen35DenseMTPWeight


register_model("qwen3_next_mtp", Qwen3NextMTP, ["Qwen3NextMTPForCausalLM"])
register_model("qwen35_moe_mtp", Qwen35MoeMTP, ["Qwen35MoeMTPForCausalLM"])
register_model("qwen35_dense_mtp", Qwen35DenseMTP)
