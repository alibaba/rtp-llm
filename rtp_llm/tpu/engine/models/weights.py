# -*- coding: utf-8 -*-
"""Minimal TPU engine weight descriptors: universal base + family aliases + Qwen3.8 + DSV4.1 DSpARK."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Collection, Dict, List, Optional, Tuple

from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo, ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity
from .base import TpuMinimalEngineWeightError, is_vision_weight_key

logger = logging.getLogger(__name__)
_EMBED_CANDIDATES: Tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed.weight",
)
_LM_HEAD_CANDIDATES: Tuple[str, ...] = ("lm_head.weight", "head.weight")
_MINIMAL_GLOBAL_ALLOWED: Tuple[str, ...] = _EMBED_CANDIDATES + _LM_HEAD_CANDIDATES
_LAYER_ID_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_MINIMAL_MANIFEST = "tpu_engine_minimal.json"
_Q38_ANCHOR_SUFFIX = "layers.0.attn_hyper_connection.hc_norm.weight"
_Q38_FLAT_SUFFIX = "layers.0.input_layernorm.weight"
_Q38_MIXER_SUFFIX = "hyper_connection_mixer."
_MTP_MARKOV_RE = re.compile(r"^mtp\.(\d+)\.markov_head\.(embed|head|markov_w1|markov_w2)\.weight$")


class TpuMinimalEngineWeightInfo(ModelDeployWeightInfo):
    """Minimal TPU weight descriptor: maps embedding + lm_head with empty layer weights."""

    _weight_error_cls: type = TpuMinimalEngineWeightError
    _line_label: str = "TpuMinimalEngineWeightInfo"
    _default_embed_key: str = "model.embed_tokens.weight"
    _default_lm_head_key: str = "lm_head.weight"
    _log_tag: str = "[tpu-engine-weight]"
    ckpt_path: Any = None
    model_config: Any = None
    tie_word_embeddings: Any = None
    _embed_key: Optional[str] = None
    _lm_head_key: Optional[str] = None
    _minimal_manifest: Optional[Dict[str, Any]] = None
    _skipped_census: Optional[Dict[str, int]] = None
    _num_layers: int = 0
    prefix: str = ""
    _is_engine_minimal: bool = False

    def _raise_weight_error(self, msg: str) -> None:
        raise self._weight_error_cls(f"{self._line_label}: {msg}")

    def _ckpt_dir(self) -> Optional[str]:
        ckpt = self.ckpt_path or (self.model_config.ckpt_path if self.model_config is not None else None)
        return str(ckpt) if ckpt else None

    def _is_tied(self) -> bool:
        if self.tie_word_embeddings is not None:
            return bool(self.tie_word_embeddings)
        return bool(self.model_config is not None and self.model_config.tie_word_embeddings)

    def _ckpt_num_hidden_layers(self, ckpt_dir: Optional[str]) -> Optional[int]:
        if not ckpt_dir:
            return None
        cfg_path = os.path.join(ckpt_dir, "config.json")
        if not os.path.isfile(cfg_path):
            return None
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception:
            return None
        if type(raw) is not dict:
            return None
        val = raw["num_hidden_layers"] if "num_hidden_layers" in raw else None
        if val is None and "text_config" in raw and type(raw["text_config"]) is dict:
            tc = raw["text_config"]
            val = tc["num_hidden_layers"] if "num_hidden_layers" in tc else None
        return val if (type(val) is int and val > 0) else None

    def _is_mtp_or_hack_layers(self, ckpt_dir: Optional[str]) -> bool:
        mc = self.model_config
        if mc is not None:
            if "is_mtp" in dir(mc) and bool(mc.is_mtp):
                return True
            if "hack_layer_num" in dir(mc) and mc.hack_layer_num:
                return True
        from rtp_llm.tpu.engine.config.tpu_config import get_active_tpu_config
        frag = get_active_tpu_config().to_worker_init_fragment()
        frag_hack = frag["hack_layer_num"] if "hack_layer_num" in frag else None
        if type(frag_hack) is int and frag_hack > 0:
            return True
        ckpt_nl = self._ckpt_num_hidden_layers(ckpt_dir)
        return ckpt_nl is not None and 1 <= int(self._num_layers) < ckpt_nl

    def _read_minimal_manifest(self, ckpt_dir: Optional[str]) -> Optional[Dict[str, Any]]:
        if not ckpt_dir:
            return None
        path = os.path.join(ckpt_dir, _MINIMAL_MANIFEST)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            self._raise_weight_error(f"无法解析 {_MINIMAL_MANIFEST} ({path}): {exc}")
        if type(data) is not dict:
            self._raise_weight_error(f"{_MINIMAL_MANIFEST} 顶层须为 JSON 对象，got {type(data).__name__}")
        ml = data["num_hidden_layers"] if "num_hidden_layers" in data else None
        if ml is not None:
            if type(ml) is not int:
                self._raise_weight_error(f"{_MINIMAL_MANIFEST} num_hidden_layers 非法: {ml!r}")
            if ml != int(self._num_layers):
                if self._is_mtp_or_hack_layers(ckpt_dir):
                    if not (1 <= int(self._num_layers) <= ml):
                        self._raise_weight_error(
                            f"{_MINIMAL_MANIFEST} num_hidden_layers={ml} 与引擎 num_layers={self._num_layers} 不兼容"
                        )
                else:
                    self._raise_weight_error(
                        f"{_MINIMAL_MANIFEST} num_hidden_layers={ml} != 引擎 num_layers={self._num_layers}"
                    )
        return data

    def _is_engine_minimal_layout(self, non_mtp_keys: Collection[str], manifest: Optional[Dict[str, Any]]) -> bool:
        return manifest is not None or (
            1 <= len(non_mtp_keys) <= 2
            and not any(_LAYER_ID_RE.search(k) for k in non_mtp_keys)
            and set(non_mtp_keys).issubset(_MINIMAL_GLOBAL_ALLOWED)
        )

    def _resolve_global_keys(self, non_mtp_keys: Collection[str]) -> Tuple[str, str, str]:
        ks = set(non_mtp_keys)
        embeds = [c for c in _EMBED_CANDIDATES if c in non_mtp_keys]
        if len(embeds) != 1:
            msg = (
                f"检测到冲突的多份 embedding 键 {embeds}"
                if embeds
                else f"checkpoint 缺 embedding 权重（期望 {_EMBED_CANDIDATES} 之一）"
            )
            self._raise_weight_error(msg)
        embed_key = embeds[0]
        heads = [c for c in _LM_HEAD_CANDIDATES if c in ks]
        if len(heads) > 1:
            self._raise_weight_error(f"检测到冲突的多份 lm_head 键 {heads}")
        lm_head_key = heads[0] if heads else (embed_key if self._is_tied() else "")
        if not lm_head_key:
            self._raise_weight_error("checkpoint 缺 'lm_head.weight'/'head.weight' 且 tie_word_embeddings=False")
        prefix = "model.language_model." if embed_key.startswith("model.language_model.") else ""
        return prefix, embed_key, lm_head_key

    def _log_skip_census(
        self, meta_dict: Any, weight_keys: Collection[str], *, is_engine_minimal: bool
    ) -> Dict[str, int]:
        del meta_dict
        counts = {"layer_tensors": 0, "vision_tower": 0, "mtp_draft": 0, "other_global": 0}
        mapped = {self._embed_key or self._default_embed_key, self._lm_head_key or self._default_lm_head_key}
        for key in weight_keys:
            if key in mapped:
                continue
            if key.startswith("mtp."):
                counts["mtp_draft"] += 1
            elif is_vision_weight_key(key):
                counts["vision_tower"] += 1
            elif _LAYER_ID_RE.search(key):
                counts["layer_tensors"] += 1
            else:
                counts["other_global"] += 1
        self._skipped_census = counts
        logger.info(
            "%s %s (%s): mapped=%s, layers=%d, skipped=%s",
            self._log_tag,
            self._line_label,
            "engine_minimal" if is_engine_minimal else "full_ckpt",
            sorted(mapped),
            int(self._num_layers),
            counts,
        )
        return counts

    def _process_meta(self, meta_dict: Any, weight_keys: Collection[str]) -> None:
        manifest = self._read_minimal_manifest(self._ckpt_dir())
        non_mtp = [k for k in weight_keys if not str(k).startswith("mtp.")]
        is_min = self._is_engine_minimal_layout(non_mtp, manifest)
        self.prefix, self._embed_key, self._lm_head_key = self._resolve_global_keys(non_mtp)
        self._is_engine_minimal = is_min
        self._minimal_manifest = manifest
        self._log_skip_census(meta_dict, weight_keys, is_engine_minimal=is_min)

    def _get_weight_info(self) -> ModelWeightInfo:
        ek = self._embed_key or self._default_embed_key
        hk = self._lm_head_key or (ek if self._is_tied() else self._default_lm_head_key)
        return ModelWeightInfo(
            layer_weights=[[] for _ in range(int(self._num_layers))],
            weights=[
                AtomicWeight(W.embedding, [CkptWeightInfo(ek, identity)], identity),
                AtomicWeight(W.lm_head, [CkptWeightInfo(hk, identity)], identity),
            ],
        )


class TpuDsv41Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuDsv41Weight"
    _default_embed_key = "embed.weight"
    _default_lm_head_key = "head.weight"


class TpuDsv32Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuDsv32Weight"


class TpuGlm53Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuGlm53Weight"


class TpuGlm5Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuGlm5Weight"


class TpuKimiWeight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuKimiWeight"


class TpuQwen35Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuQwen35Weight"
    _default_embed_key = "model.language_model.embed_tokens.weight"


class TpuQwen3Weight(TpuMinimalEngineWeightInfo):
    _line_label = "TpuQwen3Weight"


class TpuQwen38WeightError(ValueError):
    pass


class TpuQwen38Weight(TpuMinimalEngineWeightInfo, ModelDeployWeightInfo):
    """Minimal weight descriptor for ``qwen4_exp`` (embedding + lm_head, empty layer list)."""

    _weight_error_cls = TpuQwen38WeightError
    _line_label = "TpuQwen38Weight"
    _default_embed_key = "model.language_model.embed_tokens.weight"
    prefix = "model.language_model."
    _skip_census: Optional[Dict[str, int]] = None

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.prefix = "model.language_model."
        self._skip_census = {}

    def _process_meta(self, meta_dict: Any, weight_keys: Collection[str]) -> None:
        manifest = self._read_minimal_manifest(self._ckpt_dir())
        non_mtp = [k for k in weight_keys if not str(k).startswith("mtp.")]
        if self._is_engine_minimal_layout(non_mtp, manifest):
            super()._process_meta(meta_dict, weight_keys)
            return
        anchor = next((k for k in weight_keys if k.endswith(_Q38_ANCHOR_SUFFIX) and "mtp." not in k), None)
        if anchor is None:
            raise TpuQwen38WeightError(
                f"TpuQwen38Weight: 找不到 qwen4_exp 前缀锚（须以 {_Q38_ANCHOR_SUFFIX!r} 结尾，共 {len(weight_keys)} 键）"
            )
        self.prefix = anchor[: -len(_Q38_ANCHOR_SUFFIX)]
        flat = next((k for k in weight_keys if k.endswith(_Q38_FLAT_SUFFIX) and "mtp." not in k), None)
        if flat is not None:
            raise TpuQwen38WeightError(f"TpuQwen38Weight: 检出 qwen3.5 平铺布局（{flat!r}），本键不接受平铺 layernorm")
        for req in (self.prefix + "embed_tokens.weight", "lm_head.weight"):
            if req not in weight_keys:
                raise TpuQwen38WeightError(f"TpuQwen38Weight: 必需键 {req!r} 不在 checkpoint")
        if (self.prefix + "norm.weight") in weight_keys:
            raise TpuQwen38WeightError(f"TpuQwen38Weight: text tower 带独立 final norm（{self.prefix + 'norm.weight'!r}）")
        mixer_keys = sum(1 for k in weight_keys if k.startswith(self.prefix + _Q38_MIXER_SUFFIX))
        if mixer_keys == 0:
            raise TpuQwen38WeightError(f"TpuQwen38Weight: text tower 缺 hyper_connection_mixer.*（前缀 {self.prefix!r}）")
        lp = self.prefix + "layers."
        lids = {int(k[len(lp) :].split(".")[0]) for k in weight_keys if k.startswith(lp)}
        if lids:
            if self._is_mtp_or_hack_layers(self._ckpt_dir()):
                if not (1 <= int(self._num_layers) <= len(lids)):
                    raise TpuQwen38WeightError(
                        f"TpuQwen38Weight: ckpt 层数 {len(lids)} 与引擎 num_layers {self._num_layers} 不兼容"
                    )
            elif len(lids) != int(self._num_layers):
                raise TpuQwen38WeightError(f"TpuQwen38Weight: ckpt 层数 {len(lids)} != 引擎 num_layers {self._num_layers}")
        self._skip_census = self._log_skip_census(meta_dict, weight_keys, mixer_keys)

    def _log_skip_census(
        self, meta_dict: Any, weight_keys: Collection[str], mixer_keys: int = 0, *, is_engine_minimal: bool = False
    ) -> Dict[str, int]:
        if is_engine_minimal:
            self._skip_census = super()._log_skip_census(meta_dict, weight_keys, is_engine_minimal=True)
            return self._skip_census
        lp = self.prefix + "layers."
        mp = self.prefix + _Q38_MIXER_SUFFIX
        ek = self.prefix + "embed_tokens.weight"
        key_set = set(weight_keys)
        counts = {
            "per_layer_bf16": 0,
            "routed_expert_fp8": 0,
            "routed_expert_nvfp4": 0,
            "routed_expert_scale": 0,
            "vision_tower": 0,
            "mtp_draft": 0,
            "other": 0,
        }
        others: List[str] = []
        for k in weight_keys:
            if k in ("lm_head.weight", ek):
                continue
            if k.startswith("model.visual."):
                counts["vision_tower"] += 1
            elif k.startswith("mtp."):
                counts["mtp_draft"] += 1
            elif k.startswith(lp) and ".mlp.experts." in k:
                if k.endswith(".weight"):
                    stem = k[: -len(".weight")]
                    is_nvfp4 = (
                        f"{stem}.weight_scale" in key_set
                        or f"{stem}.weight_scale_2" in key_set
                        or f"{stem}.input_scale" in key_set
                    )
                    if is_nvfp4 and f"{stem}.weight_scale_inv" in key_set:
                        raise TpuQwen38WeightError(f"TpuQwen38Weight: 专家投影混用 FP8 与 NVFP4 scale: {stem}")
                    counts["routed_expert_nvfp4" if is_nvfp4 else "routed_expert_fp8"] += 1
                else:
                    counts["routed_expert_scale"] += 1
            elif k.startswith(lp) or k.startswith(mp):
                counts["per_layer_bf16"] += 1
            else:
                counts["other"] += 1
                others.append(k)
        if others:
            logger.warning("TpuQwen38Weight: %d 个未分类 ckpt 键（样例 %s）", counts["other"], sorted(others)[:5])
        logger.info(
            "TpuQwen38Weight: 前缀=%r mapped=2 skipped=%d (bf16=%d mixer=%d fp8=%d nvfp4=%d scale=%d vision=%d mtp=%d) layers=%d",
            self.prefix,
            sum(counts.values()),
            counts["per_layer_bf16"],
            mixer_keys,
            counts["routed_expert_fp8"],
            counts["routed_expert_nvfp4"],
            counts["routed_expert_scale"],
            counts["vision_tower"],
            counts["mtp_draft"],
            int(self._num_layers),
        )
        self._embed_key = ek
        self._lm_head_key = "lm_head.weight" if ("lm_head.weight" in weight_keys or not self._is_tied()) else ek
        return counts


def _offset_d2t_to_abs_int64(ts: List[Any]) -> Any:
    import torch

    t = ts[0].to(torch.int64)
    return t + torch.arange(t.numel(), dtype=torch.int64, device=t.device)


def _to_int64(ts: List[Any]) -> Any:
    import torch

    return ts[0].to(torch.int64)


def _resolve_markov_keys(weight_keys: Collection[str], num_layers: int) -> Tuple[Optional[str], Optional[str]]:
    ks = set(weight_keys)
    stages = [max(int(num_layers or 1) - 1, 0)] + sorted(
        {int(m.group(1)) for k in weight_keys if (m := _MTP_MARKOV_RE.match(k))},
        reverse=True,
    )
    cands = [
        p
        for i in stages
        for p in (
            (f"mtp.{i}.markov_head.embed.weight", f"mtp.{i}.markov_head.head.weight"),
            (f"mtp.{i}.markov_head.markov_w1.weight", f"mtp.{i}.markov_head.markov_w2.weight"),
        )
    ] + [
        ("markov_head.embed.weight", "markov_head.head.weight"),
        ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight"),
        ("dspark_markov_w1.weight", "dspark_markov_w2.weight"),
        ("model.dspark_markov_w1.weight", "model.dspark_markov_w2.weight"),
        ("dspark_markov_w1", "dspark_markov_w2"),
        ("markov_w1.weight", "markov_w2.weight"),
    ]
    for k1, k2 in cands:
        h1, h2 = k1 in ks, k2 in ks
        if h1 and h2:
            return k1, k2
        if h1 or h2:
            raise TpuMinimalEngineWeightError(
                f"[DsparkDraftWeight] 找到 Markov 权重 {(k1 if h1 else k2)!r}，但缺失配对键 {(k2 if h1 else k1)!r}"
            )
    return None, None


class _TpuDsparkDraftWeightMixin:
    """Shared DSpARK draft weight binding (markov_w1/w2 + d2t) for engine-side weight specs."""

    _markov_w1_key: Optional[str] = None
    _markov_w2_key: Optional[str] = None
    _d2t_key: Optional[str] = None
    _d2t_is_offset: bool = False

    def _process_meta(self, meta_dict: Any, weight_keys: Collection[str]) -> None:
        super()._process_meta(meta_dict, weight_keys)
        n = int(self._num_layers or 1)
        w1, w2 = _resolve_markov_keys(weight_keys, n)
        if w1 is None or w2 is None:
            raise TpuMinimalEngineWeightError(
                f"[{self._line_label}] 缺少 DSpARK Markov 权重（mtp.<stage>.markov_head.{{embed,head}}.weight 或 markov_w{{1,2}}.weight）"
            )
        self._markov_w1_key, self._markov_w2_key = w1, w2
        ks, last = set(weight_keys), max(n - 1, 0)
        self._d2t_key = next((k for k in ("d2t", "model.d2t", f"mtp.{last}.d2t", "multi_tokens_predict_d2t_map") if k in ks), None)
        self._d2t_is_offset = self._d2t_key == "d2t"

    def _get_weight_info(self) -> ModelWeightInfo:
        info = super()._get_weight_info()
        weights = [w for w in info.weights if w.name not in {W.dspark_markov_w1, W.dspark_markov_w2, W.multi_tokens_predict_d2t_map}]
        if self._markov_w1_key and self._markov_w2_key:
            weights += [
                AtomicWeight(W.dspark_markov_w1, [CkptWeightInfo(self._markov_w1_key, identity)], identity),
                AtomicWeight(W.dspark_markov_w2, [CkptWeightInfo(self._markov_w2_key, identity)], identity),
            ]
        if self._d2t_key:
            weights.append(AtomicWeight(W.multi_tokens_predict_d2t_map, [CkptWeightInfo(self._d2t_key, identity)], _offset_d2t_to_abs_int64 if self._d2t_is_offset else _to_int64))
        return ModelWeightInfo(layer_weights=info.layer_weights, weights=weights)


class TpuDsparkDraftDsv41Weight(_TpuDsparkDraftWeightMixin, TpuDsv41Weight):
    """Engine-side CPU minimal weight spec for DSV4.1 DSpARK draft."""

    _line_label = "TpuDsparkDraftDsv41Weight"


class TpuDsparkDraftQwen3Weight(_TpuDsparkDraftWeightMixin, TpuQwen3Weight):
    """Engine-side CPU minimal weight spec for Qwen3 DSpARK draft."""

    _line_label = "TpuDsparkDraftQwen3Weight"


__all__ = [
    "is_vision_weight_key",
    "TpuMinimalEngineWeightError",
    "TpuMinimalEngineWeightInfo",
    "TpuDsv41Weight",
    "TpuDsv32Weight",
    "TpuGlm53Weight",
    "TpuGlm5Weight",
    "TpuKimiWeight",
    "TpuQwen35Weight",
    "TpuQwen3Weight",
    "TpuQwen38WeightError",
    "TpuQwen38Weight",
    "TpuDsparkDraftDsv41Weight",
    "TpuDsparkDraftQwen3Weight",
]
