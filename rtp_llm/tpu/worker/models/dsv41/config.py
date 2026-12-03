# -*- coding: utf-8 -*-
"""DeepSeek V4.1 configuration, layer planning, 5-tag KV cache geometry, and Engram mmap."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
)
from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_P_ALIGN,
    DEFAULT_PREFILL_Q_BUCKETS,
    DEFAULT_Q_CHUNK,
    DEFAULT_S_MAX,
    Q_CHUNK,
    compute_p_max,
)
from rtp_llm.tpu.worker.modules.speculative.dspark import (
    DsparkConfig,
    DsparkDraftPoolSpec,
    dspark_target_layer_ids,
)
from rtp_llm.tpu.worker.quant import fp8 as q_fp8, mxfp as q_mxfp
from rtp_llm.tpu.worker.weights import safetensors_io as st_io, spec_bind as sbind

DEFAULT_DECODE_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16)
DEFAULT_PREFILL_S_MAX: int = DEFAULT_S_MAX
DEFAULT_PREFILL_Q_CHUNK: int = DEFAULT_Q_CHUNK

TAG_SWA, TAG_GLOBAL_KV2, TAG_GLOBAL_KV1, TAG_INDEXER, TAG_CSA_STATE = "swa_kv", "global_kv_2", "global_kv_1", "indexer_kv", "csa_state"
KV_TAGS, ALL_TAGS, _SPMD_SWA_TAGS, _SPMD_COMP_TAGS = (TAG_SWA, TAG_GLOBAL_KV2, TAG_GLOBAL_KV1, TAG_INDEXER), (TAG_SWA, TAG_GLOBAL_KV2, TAG_GLOBAL_KV1, TAG_INDEXER, TAG_CSA_STATE), ("full", "default", "spmd_kv", TAG_SWA), (TAG_GLOBAL_KV2, TAG_GLOBAL_KV1, TAG_INDEXER, TAG_CSA_STATE)
_SLOTPACK, _LANE, _SLOTS_PER_TOKEN_SWA, CSA_NOPE_BYTES_PER_COMPRESSED, CSA_ROPE_BYTES_PER_COMPRESSED, CSA_BYTES_PER_COMPRESSED = 4, 128, 2, 512, 128, 640
HCA_BYTES_PER_RAW, INDEXER_BYTES_PER_ENTRY, SWA_BYTES_PER_TOKEN_PER_LAYER, CSA_STATE_BYTES_PER_TOKEN, DEVICE_HBM_BYTES_DEFAULT, CANDIDATE_SOURCE_LAYER_ID, NUM_MAIN_LAYERS = 1024, 256, 1024, 4096, 192 * (1 << 30), 20, 40
HOST_SWA_BYTES_PER_TOKEN, HOST_GLOBAL_KV_BYTES_PER_ENTRY, HOST_INDEXER_BYTES_PER_ENTRY, HOST_CSA_STATE_ENTRIES = 528, 288, 68, 2
KV_SOURCE_LAYER_IDS, INDEX_SOURCE_LAYER_IDS, ENGRAM_LAYER_IDS, SLICE4_BASE_LAYERS = (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36), (1, 14), (0, 2, 20, 21)
GLOBAL_WEIGHT_NAMES, FFN_GATE_WEIGHT_SUFFIX, FFN_GATE_BIAS_SUFFIXES, ATTN_BF16_SUFFIXES, NORM_BF16_SUFFIXES, ATTN_F32_SUFFIXES = ("embed.weight", "norm.weight", "head.weight"), "ffn.gate.weight", ("ffn.gate.bias", "ffn.gate.bias_vl"), ("attn.q_norm.weight", "attn.kv_norm.weight"), ("attn_norm.weight", "ffn_norm.weight"), ("attn.attn_sink",)
ATTN_MXFP8_LINEAR_SUFFIXES, FFN_SHARED_EXPERT_SUFFIXES = tuple((f"attn.{k}.weight", f"attn.{k}.scale") for k in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")), tuple((f"ffn.shared_experts.{k}.weight", f"ffn.shared_experts.{k}.scale") for k in ("w1", "w2", "w3"))
HC_F32_SUFFIXES, COMPRESSOR_RATIO2_SUFFIXES, COMPRESSOR_RATIO1_SUFFIXES = ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"), ("attn.compressor.wkv.weight", "attn.compressor.wgate.weight", "attn.compressor.norm.weight"), ("attn.compressor.wkv.weight", "attn.compressor.norm.weight")
INDEXER_Q_SUFFIXES, INDEXER_K_SUFFIXES = (("attn.indexer.wq_b.weight", "attn.indexer.wq_b.scale"), ("attn.indexer.weights_proj.weight", "")), (("attn.indexer.wk.weight", ""), ("attn.indexer.k_norm.weight", ""))
ENGRAM_SUFFIXES, ENGRAM_EMBED_SUFFIXES, EXPERT_SUFFIX_TEMPLATES = (("engram.wkv.weight", "engram.wkv.scale"), ("engram.k_weight", ""), ("engram.q_weight", "")), ("engram.embed.weight", "engram.embed.scale"), tuple(f"ffn.experts.{{E}}.{k}.{s}" for k in ("w1", "w2", "w3") for s in ("weight", "scale"))


def _mval(m: Any, key: str, default: Any = None) -> Any:
    return m[key] if key in m else default


def _read_text_config(model_dir: str) -> Dict[str, Any]:
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return dict(raw["text_config"] if "text_config" in raw else raw)


@dataclass
class Dsv41SliceConfig:
    num_main_layers: int = NUM_MAIN_LAYERS
    compress_ratios: Tuple[int, ...] = ()
    kv_source_layer_ids: Tuple[int, ...] = KV_SOURCE_LAYER_IDS
    index_source_layer_ids: Tuple[int, ...] = INDEX_SOURCE_LAYER_IDS
    engram_layer_ids: Tuple[int, ...] = ENGRAM_LAYER_IDS
    candidate_source_layer_id: int = CANDIDATE_SOURCE_LAYER_ID
    num_routed_experts: int = 384
    num_nextn_predict_layers: int = 3

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "Dsv41SliceConfig":
        t = _read_text_config(model_dir)
        n_main, ratios = int(t["num_hidden_layers"]), tuple(int(r) for r in t["compress_ratios"])
        raw_kv = t["kv_source_layer_ids"] if "kv_source_layer_ids" in t else [i for i in range(n_main) if ratios[i] > 0]
        kv_src = tuple(int(i) for i in raw_kv)
        return cls(
            n_main,
            ratios,
            kv_src,
            tuple(int(i) for i in _mval(t, "index_source_layer_ids", kv_src)),
            tuple(int(i) for i in _mval(t, "engram_layer_ids", ())),
            int(_mval(t, "candidate_source_layer_id", kv_src[-1] if kv_src else 0)),
            int(_mval(t, "n_routed_experts", 384)),
            int(_mval(t, "num_nextn_predict_layers", 3)),
        )

    def ratio_of(self, layer_id: int) -> int:
        if not 0 <= layer_id < self.num_main_layers:
            raise ValueError(f"layer {layer_id} out of range [0, {self.num_main_layers})")
        return int(self.compress_ratios[layer_id])


@dataclass(frozen=True)
class Dsv41ModelParams:
    hidden_size: int = 5120
    num_q_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    qk_rope_head_dim: int = 64
    o_lora_rank: int = 1024
    o_groups: int = 8
    indexer_heads: int = 32
    indexer_head_dim: int = 128
    index_topk: int = 2048
    sliding_window: int = 128
    vocab_size: int = 153600
    rms_norm_eps: float = 1e-20
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1
    rope_original_max_pos: int = 4096
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    num_routed_experts: int = 384
    num_shared_experts: int = 1
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2304
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    score_func: str = "sqrtsoftplus"
    norm_topk_prob: bool = True

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "Dsv41ModelParams":
        t = _read_text_config(model_dir)
        sc = _mval(t, "rope_scaling") or {}
        return cls(
            int(t["hidden_size"]),
            int(t["num_attention_heads"]),
            int(_mval(t, "qk_head_dim", _mval(t, "head_dim", cls.head_dim))),
            int(_mval(t, "q_lora_rank", cls.q_lora_rank)),
            int(_mval(t, "qk_rope_head_dim", cls.qk_rope_head_dim)),
            int(_mval(t, "o_lora_rank", cls.o_lora_rank)),
            int(_mval(t, "o_groups", cls.o_groups)),
            int(_mval(t, "index_n_heads", cls.indexer_heads)),
            int(_mval(t, "index_head_dim", cls.indexer_head_dim)),
            int(_mval(t, "index_topk", cls.index_topk)),
            int(_mval(t, "sliding_window", cls.sliding_window)),
            int(t["vocab_size"]),
            float(_mval(t, "rms_norm_eps", cls.rms_norm_eps)),
            float(_mval(t, "rope_theta", cls.rope_theta)),
            float(_mval(t, "compress_rope_theta", cls.compress_rope_theta)),
            float(_mval(sc, "factor", cls.rope_factor)),
            int(_mval(sc, "beta_fast", cls.rope_beta_fast)),
            int(_mval(sc, "beta_slow", cls.rope_beta_slow)),
            int(_mval(sc, "original_max_position_embeddings", cls.rope_original_max_pos)),
            int(_mval(t, "hc_mult", cls.hc_mult)),
            int(_mval(t, "hc_sinkhorn_iters", cls.hc_sinkhorn_iters)),
            float(_mval(t, "hc_eps", cls.hc_eps)),
            int(_mval(t, "n_routed_experts", cls.num_routed_experts)),
            int(_mval(t, "n_shared_experts", cls.num_shared_experts)),
            int(_mval(t, "num_experts_per_tok", cls.num_experts_per_tok)),
            int(_mval(t, "moe_intermediate_size", cls.moe_intermediate_size)),
            float(_mval(t, "routed_scaling_factor", cls.routed_scaling_factor)),
            float(_mval(t, "swiglu_limit", cls.swiglu_limit)),
            str(_mval(t, "scoring_func", cls.score_func)),
            bool(_mval(t, "norm_topk_prob", cls.norm_topk_prob)),
        )


@dataclass
class LayerRoles:
    layer_id: int
    ratio: int
    is_kv_source: bool
    is_index_source: bool
    is_engram: bool
    is_candidate_source: bool
    kv_source_of: Optional[int]
    index_source_of: Optional[int]
    is_restricted_index_source: bool
    swa_only: bool

    def describe(self) -> str:
        return "+".join(
            ["SWA"]
            + ([f"ratio-{self.ratio}"] if self.ratio else [])
            + [l for f, l in ((self.is_kv_source, "kv_source"), (self.is_index_source, "index_source"), (self.is_candidate_source, "candidate_source"), (self.is_restricted_index_source, "restricted"), (self.is_engram, "engram")) if f]
            + ([f"consumer@L{self.kv_source_of}"] if self.ratio and not self.is_kv_source else [])
        )


@dataclass(frozen=True)
class Dsv41LayerPlan:
    layer_id: int
    roles: LayerRoles
    kv_tags: Tuple[str, ...]
    param_groups: Tuple[str, ...]


def layer_roles(layer_id: int, cfg: Dsv41SliceConfig) -> LayerRoles:
    ratio, is_idx = cfg.ratio_of(layer_id), layer_id in cfg.index_source_layer_ids
    kv_src = [i for i in cfg.kv_source_layer_ids if i <= layer_id]
    idx_src = [i for i in cfg.index_source_layer_ids if i <= layer_id]
    return LayerRoles(
        layer_id,
        ratio,
        layer_id in cfg.kv_source_layer_ids,
        is_idx,
        layer_id in cfg.engram_layer_ids,
        layer_id == cfg.candidate_source_layer_id,
        kv_src[-1] if (ratio and kv_src) else None,
        idx_src[-1] if idx_src else None,
        is_idx and layer_id > cfg.candidate_source_layer_id,
        ratio == 0,
    )


def expected_param_groups(roles: LayerRoles) -> Tuple[str, ...]:
    return (
        ("attn", "norms", "hc", "ffn")
        + (("compressor",) if roles.is_kv_source else ())
        + (("indexer",) if (roles.is_index_source or roles.is_kv_source) else ())
        + (("engram",) if roles.is_engram else ())
    )


def build_layer_plans(cfg: Dsv41SliceConfig, layer_ids: Optional[Sequence[int]] = None) -> Tuple[Dsv41LayerPlan, ...]:
    lids = range(cfg.num_main_layers) if layer_ids is None else [int(i) for i in layer_ids]
    out: List[Dsv41LayerPlan] = []
    for lid in lids:
        r = layer_roles(lid, cfg)
        tags = [TAG_SWA]
        if r.ratio == 2:
            tags.extend([TAG_GLOBAL_KV2, TAG_INDEXER])
            if r.is_kv_source:
                tags.append(TAG_CSA_STATE)
        elif r.ratio == 1:
            tags.extend([TAG_GLOBAL_KV1, TAG_INDEXER])
        out.append(Dsv41LayerPlan(lid, r, tuple(tags), expected_param_groups(r)))
    return tuple(out)


def expected_layer_names(layer_id: int, cfg: Dsv41SliceConfig, num_experts: Optional[int] = None, include_engram_embed: bool = False) -> List[str]:
    roles, pre = layer_roles(layer_id, cfg), f"layers.{layer_id}."
    names = [pre + s for pair in ATTN_MXFP8_LINEAR_SUFFIXES + FFN_SHARED_EXPERT_SUFFIXES for s in pair]
    names += [pre + s for s in ATTN_BF16_SUFFIXES + NORM_BF16_SUFFIXES + ATTN_F32_SUFFIXES + HC_F32_SUFFIXES + (FFN_GATE_WEIGHT_SUFFIX,) + FFN_GATE_BIAS_SUFFIXES]
    if roles.is_kv_source:
        names += [pre + s for s in (COMPRESSOR_RATIO2_SUFFIXES if roles.ratio == 2 else COMPRESSOR_RATIO1_SUFFIXES)]
    for cond, pairs in ((roles.is_index_source, INDEXER_Q_SUFFIXES), (roles.is_kv_source, INDEXER_K_SUFFIXES), (roles.is_engram, ENGRAM_SUFFIXES)):
        if cond:
            names += [pre + s for pair in pairs for s in pair if s]
    if roles.is_engram and include_engram_embed:
        names += [pre + s for s in ENGRAM_EMBED_SUFFIXES]
    n_exp = cfg.num_routed_experts if num_experts is None else int(num_experts)
    return names + [pre + tpl.format(E=e) for e in range(n_exp) for tpl in EXPERT_SUFFIX_TEMPLATES]


def resolve_dsv41_pp_stage(cfg_map: Mapping[str, Any], num_main_layers: int) -> Dict[str, Any]:
    pp_size, out = int(_mval(cfg_map, "pp_size") or 1), dict(cfg_map)
    if pp_size <= 1:
        return out
    pp_rank = int(_mval(cfg_map, "pp_rank") or 0)
    if not 0 <= pp_rank < pp_size:
        raise ValueError(f"pp_rank {pp_rank} out of range [0, {pp_size})")
    if _mval(out, "layer_range") is None:
        base = int(num_main_layers) // pp_size
        out["layer_range"] = [pp_rank * base, int(num_main_layers) if pp_rank == pp_size - 1 else (pp_rank + 1) * base]
    out.setdefault("is_first_stage", pp_rank == 0)
    out.setdefault("is_last_stage", pp_rank == pp_size - 1)
    return out


def csa_page_rows(block_size: int, ratio: int) -> int:
    if block_size % ratio:
        raise ValueError(f"block_size {block_size} must divide ratio {ratio}")
    return block_size // ratio


def hca_page_rows(block_size: int, ratio: int = 1) -> int:
    return 2 * csa_page_rows(block_size, ratio)


def indexer_page_rows(block_size: int, ratio: int) -> int:
    rows = csa_page_rows(block_size, ratio)
    if rows % _SLOTPACK:
        raise ValueError(f"indexer rows {rows} must divide {_SLOTPACK}")
    return rows // _SLOTPACK


def swa_physical_rows(block_size: int, phys_pad_tokens: int = 4) -> int:
    if block_size <= 0 or phys_pad_tokens < 0:
        raise ValueError("block_size must be > 0 and phys_pad_tokens >= 0")
    return (block_size + phys_pad_tokens) * _SLOTS_PER_TOKEN_SWA


@dataclass(frozen=True)
class TagPageGeometry:
    tag: str
    entries_per_page: int
    compressed: bool
    ratio: int = 1
    block_bytes: int = 0

    def __post_init__(self) -> None:
        if self.entries_per_page <= 0 or self.ratio <= 0:
            raise ValueError(f"{self.tag}: entries_per_page/ratio must be positive")

    def entries(self, kv_len: int) -> int:
        if int(kv_len) < 0:
            raise ValueError(f"kv_len must be >= 0, got {kv_len}")
        return int(kv_len) // self.ratio if self.compressed else int(kv_len)

    def pages_needed(self, kv_len: int) -> int:
        return -(-self.entries(kv_len) // self.entries_per_page)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "entries_per_page": self.entries_per_page,
            "compressed": self.compressed,
            "ratio": self.ratio,
            **({"block_bytes": int(self.block_bytes)} if self.block_bytes > 0 else {}),
        }


def default_geometries(block_size: int, ratio2: int = 2, ratio1: int = 1) -> Dict[str, TagPageGeometry]:
    if block_size % (4 * ratio2) != 0 or block_size % (4 * ratio1) != 0:
        raise ValueError(f"block_size {block_size} must be divisible by 4 * ratio")
    return {
        TAG_SWA: TagPageGeometry(TAG_SWA, block_size, False, 1),
        TAG_GLOBAL_KV2: TagPageGeometry(TAG_GLOBAL_KV2, block_size // ratio2, True, ratio2),
        TAG_GLOBAL_KV1: TagPageGeometry(TAG_GLOBAL_KV1, block_size, False, ratio1),
        TAG_INDEXER: TagPageGeometry(TAG_INDEXER, block_size, False, 1),
        TAG_CSA_STATE: TagPageGeometry(TAG_CSA_STATE, block_size, False, 1),
    }


@dataclass(frozen=True)
class ArraySpec:
    tag: str
    layer: int
    sub: str
    shape: Tuple[int, ...]
    dtype: str
    bytes_per_entry: int
    entries_per_page: int

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.tag, self.layer, self.sub)

    def nbytes(self) -> int:
        return (1 if self.dtype == "uint8" else 4) * math.prod(self.shape)


@dataclass
class TagSpec:
    tag: str
    layers: Tuple[int, ...]
    lifetime: str
    geometry: TagPageGeometry
    arrays: Tuple[ArraySpec, ...] = field(default_factory=tuple)

    @property
    def num_arrays(self) -> int:
        return len(self.arrays)

    def pages_needed(self, kv_len: int) -> int:
        return self.geometry.pages_needed(kv_len)


def _build_tag_specs(cfg: Dsv41SliceConfig, nb: Dict[str, int], bs: int, swa_pad: int) -> Dict[str, TagSpec]:
    del swa_pad
    kv2 = tuple(i for i in cfg.kv_source_layer_ids if cfg.ratio_of(i) == 2)
    kv1 = tuple(i for i in cfg.kv_source_layer_ids if cfg.ratio_of(i) == 1)
    if not kv2 or not kv1:
        raise ValueError(f"config missing ratio-2/ratio-1 sources: kv2={kv2} kv1={kv1}")
    r2, r1 = cfg.ratio_of(kv2[0]), cfg.ratio_of(kv1[0])
    geoms, csa_r, hca_r = default_geometries(bs, ratio2=r2, ratio1=r1), csa_page_rows(bs, r2), csa_page_rows(bs, r1)
    all_l, out = tuple(range(cfg.num_main_layers)), {}
    idx_r = indexer_page_rows(bs, 1) * _SLOTPACK
    specs = (
        (TAG_SWA, all_l, "window", tuple(ArraySpec(TAG_SWA, l, "kv", (nb[TAG_SWA], bs, HOST_SWA_BYTES_PER_TOKEN), "uint8", HOST_SWA_BYTES_PER_TOKEN, bs) for l in all_l)),
        (TAG_GLOBAL_KV2, kv2, "full_history", tuple(ArraySpec(TAG_GLOBAL_KV2, l, "kv", (nb[TAG_GLOBAL_KV2], csa_r, HOST_GLOBAL_KV_BYTES_PER_ENTRY), "uint8", HOST_GLOBAL_KV_BYTES_PER_ENTRY, csa_r) for l in kv2)),
        (TAG_GLOBAL_KV1, kv1, "full_history", tuple(ArraySpec(TAG_GLOBAL_KV1, l, "kv", (nb[TAG_GLOBAL_KV1], hca_r, HOST_GLOBAL_KV_BYTES_PER_ENTRY), "uint8", HOST_GLOBAL_KV_BYTES_PER_ENTRY, hca_r) for l in kv1)),
        (TAG_INDEXER, tuple(cfg.kv_source_layer_ids), "full_history", tuple(ArraySpec(TAG_INDEXER, l, "kv", (nb[TAG_INDEXER], idx_r, HOST_INDEXER_BYTES_PER_ENTRY), "uint8", HOST_INDEXER_BYTES_PER_ENTRY, idx_r) for l in cfg.kv_source_layer_ids)),
        (TAG_CSA_STATE, kv2, "fixed_ring", tuple(ArraySpec(TAG_CSA_STATE, l, "state", (nb[TAG_CSA_STATE], HOST_CSA_STATE_ENTRIES, 2, 512), "float32", CSA_STATE_BYTES_PER_TOKEN, HOST_CSA_STATE_ENTRIES) for l in kv2)),
    )
    for t, lyrs, life, arrs in specs:
        g, n_blk = geoms[t], int(nb[t])
        if lyrs:
            per_layer = {l: sum(a.nbytes() for a in arrs if a.layer == l) // n_blk for l in lyrs}
            if len(set(per_layer.values())) != 1:
                raise ValueError(f"tag {t!r} has inconsistent per-layer block_bytes: {per_layer}")
            bbytes = int(next(iter(per_layer.values())))
        else:
            bbytes = 0
        out[t] = TagSpec(t, lyrs, life, TagPageGeometry(g.tag, g.entries_per_page, g.compressed, g.ratio, bbytes), arrs)
    return out


class DsaCacheSet:
    def __init__(self, cfg: Dsv41SliceConfig, num_blocks_by_tag: Dict[str, int], block_size: int = 128, swa_phys_pad_tokens: int = 4):
        if block_size <= 0 or [t for t in ALL_TAGS if t not in num_blocks_by_tag]:
            raise ValueError(f"invalid block_size={block_size} or missing tags in {sorted(num_blocks_by_tag)}")
        self.cfg, self.block_size, self.swa_phys_pad_tokens = cfg, int(block_size), int(swa_phys_pad_tokens)
        self.num_blocks_by_tag = {t: int(n) for t, n in num_blocks_by_tag.items()}
        if any(n <= 0 for n in self.num_blocks_by_tag.values()):
            raise ValueError(f"all tag num_blocks must be positive: {self.num_blocks_by_tag}")
        self.tag_specs = _build_tag_specs(cfg, self.num_blocks_by_tag, self.block_size, self.swa_phys_pad_tokens)
        self._free = {t: deque(range(n)) for t, n in self.num_blocks_by_tag.items()}
        self._ledger: Dict[Tuple[int, str], List[int]] = {}
        self._arrays: Dict[Tuple[str, int, str], Any] = {}
        self._device: Any = None
        self._pending_zeros: List[Tuple[str, int]] = []

    @property
    def tags(self) -> Tuple[str, ...]:
        return tuple(sorted(self.tag_specs))

    def num_blocks(self, tag: str) -> int:
        return self.num_blocks_by_tag[tag]

    def free_blocks(self, tag: str) -> int:
        return len(self._free[tag])

    def array(self, tag: str, layer: int, sub: str) -> Any:
        return self._arrays[(tag, layer, sub)]

    def tag_spec(self, tag: str) -> TagSpec:
        if tag not in self.tag_specs:
            raise KeyError(f"unknown tag {tag!r} (available: {self.tags})")
        return self.tag_specs[tag]

    def arrays_of(self, tag: str, layer: Optional[int] = None) -> List[ArraySpec]:
        specs = [a for a in self.tag_spec(tag).arrays if layer is None or a.layer == layer]
        if layer is not None and not specs:
            raise KeyError(f"tag {tag} has no arrays for layer {layer}")
        return specs

    def malloc(self, tag: str, request_id: int, num_blocks: int) -> List[int]:
        if num_blocks < 0 or len(self._free[tag]) < num_blocks:
            raise ValueError(f"tag {tag} cannot allocate {num_blocks} blocks (free={len(self._free[tag])})")
        got = [self._free[tag].popleft() for _ in range(num_blocks)]
        self._ledger.setdefault((int(request_id), tag), []).extend(got)
        return got

    def free(self, tag: str, request_id: int) -> List[int]:
        blocks = self._ledger.pop((int(request_id), tag), [])
        self._free[tag].extend(blocks)
        return blocks

    def zero_blocks(self, updates: Sequence[Tuple[str, int]]) -> Dict[str, List[int]]:
        import numpy as np

        by_tag: Dict[str, List[int]] = {}
        for item in updates:
            if not (type(item) in (list, tuple) and len(item) == 2):
                raise ValueError(f"zero_blocks entry must be (tag, block_id), got {item!r}")
            tag, bid = item
            if tag not in self.num_blocks_by_tag:
                raise KeyError(f"unknown tag {tag!r}")
            if type(bid) is not int or not 0 <= bid < self.num_blocks_by_tag[tag] or any(bid in bs for (_, t), bs in self._ledger.items() if t == tag):
                raise ValueError(f"tag {tag}: invalid or allocated block_id {bid!r}")
            by_tag.setdefault(tag, []).append(bid)
        for tag, ids in by_tag.items():
            self._pending_zeros.extend((tag, bid) for bid in ids)
            for spec in self.tag_specs[tag].arrays:
                if spec.key not in self._arrays:
                    continue
                arr = self._arrays[spec.key]
                if type(arr) is np.ndarray:
                    arr[ids] = 0
                else:
                    jnp = sbind.require_worker_jax()[2]
                    self._arrays[spec.key] = arr.at[jnp.asarray(ids, dtype=jnp.int32)].set(0)
        return by_tag

    def summary(self) -> Dict[str, Any]:
        return {
            "block_size": self.block_size,
            "swa_phys_pad_tokens": self.swa_phys_pad_tokens,
            "device_arrays_created": bool(self._arrays),
            "per_tag": {
                t: {
                    "num_blocks": self.num_blocks_by_tag[t],
                    "layers": list(s.layers),
                    "lifetime": s.lifetime,
                    "array_bytes_total": sum(a.nbytes() for a in s.arrays),
                    "geometry": s.geometry.as_dict(),
                }
                for t, s in self.tag_specs.items()
            },
        }

    def replace_array(self, tag: str, layer: int, sub: str, updated: Any) -> None:
        if (tag, layer, sub) not in self._arrays:
            raise KeyError(f"device array not initialized: {(tag, layer, sub)}")
        self._arrays[(tag, layer, sub)] = updated


def check_kv_meta(mode: str, *, kv_lens: Sequence[int], q_lens: Sequence[int], cu_q: Sequence[int], kv_before: Sequence[int], total_tokens: int) -> None:
    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be prefill/decode, got {mode!r}")
    kv, q, cu, bef, exp_cu = [int(x) for x in kv_lens], [int(x) for x in q_lens], [int(x) for x in cu_q], [int(x) for x in kv_before], [0]
    for x in q:
        exp_cu.append(exp_cu[-1] + x)
    if cu != exp_cu or cu[-1] != int(total_tokens) or kv != [b + x for b, x in zip(bef, q)]:
        raise AssertionError(f"kv meta mismatch: mode={mode} cu={cu} total={total_tokens} kv={kv} q={q}")
    if mode == "decode" and any(x != 1 for x in q):
        raise AssertionError(f"decode batch requires all q_lens == 1, got q={q}")


@dataclass
class CompressorMeta:
    ratio: int
    token_to_req: Any
    kv_slot_mapping: Any
    state_slot_mapping: Any
    state_ring_slots: int
    boundary: Any
    anchors: Any


@dataclass
class DsaForwardMeta:
    mode: str
    num_seqs: int
    total_tokens: int
    q_lens: Any
    kv_before: Any
    kv_lens: Any
    cu_q: Any
    positions: Any
    distribution: Any
    page_indices_by_tag: Dict[str, Any]
    pages_per_seq_by_tag: Dict[str, int]
    geometries: Dict[str, TagPageGeometry]
    num_blocks_by_tag: Dict[str, int]
    active_tags: Tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def build(cls, mode: str, *, token_ids: Sequence[int], positions: Sequence[int], cu_q_lens: Sequence[int], seq_lens: Sequence[int], q_lens: Optional[Sequence[int]], block_tables_by_tag: Dict[str, Sequence[Sequence[int]]], geometries: Dict[str, TagPageGeometry], num_blocks_by_tag: Dict[str, int]) -> "DsaForwardMeta":
        import numpy as np

        n_seq, n_tok, cu_q = len(seq_lens), len(token_ids), np.asarray(cu_q_lens, dtype=np.int64)
        q = np.asarray(q_lens, dtype=np.int64) if q_lens is not None else (np.ones(n_seq, dtype=np.int64) if mode == "decode" else np.diff(cu_q))
        kv_before = np.asarray(seq_lens, dtype=np.int64)
        kv_lens = kv_before + q
        check_kv_meta("decode" if mode == "decode" else "prefill", kv_lens=kv_lens.tolist(), q_lens=q.tolist(), cu_q=cu_q.tolist(), kv_before=kv_before.tolist(), total_tokens=n_tok)
        dist = np.asarray([n_seq, n_seq, n_seq] if mode == "decode" else [0, 0, n_seq], dtype=np.int32)
        pi_map, pps_map = {}, {}
        for tag in sorted(geometries):
            tbl = block_tables_by_tag[tag]
            need = [geometries[tag].pages_needed(int(kv)) for kv in kv_lens]
            w = max(max(need), max(len(r) for r in tbl))
            out = np.full((n_seq, w), int(num_blocks_by_tag[tag]), dtype=np.int32)
            for i, row in enumerate(tbl):
                if len(row) < need[i]:
                    raise ValueError(f"tag {tag}: seq {i} needs {need[i]} pages, got {len(row)}")
                out[i, : need[i]] = [int(b) for b in row[: need[i]]]
            pi_map[tag], pps_map[tag] = out.reshape(-1), w
        return cls(mode, n_seq, n_tok, q, kv_before, kv_lens, cu_q, np.asarray(positions, dtype=np.int64), dist, pi_map, pps_map, dict(geometries), dict(num_blocks_by_tag), tuple(sorted(geometries)))

    @classmethod
    def from_protocol_inputs(cls, inputs: Dict[str, Any], geometries: Dict[str, TagPageGeometry], num_blocks_by_tag: Dict[str, int]) -> "DsaForwardMeta":
        return cls.build(
            _mval(inputs, INPUT_MODE, "decode"),
            token_ids=inputs[INPUT_TOKEN_IDS],
            positions=inputs[INPUT_POSITIONS],
            cu_q_lens=inputs[INPUT_CU_SEQLENS],
            seq_lens=inputs[INPUT_SEQ_LENS],
            q_lens=_mval(inputs, INPUT_Q_LENS),
            block_tables_by_tag=(_mval(inputs, "block_tables_by_tag") or {t: inputs[INPUT_BLOCK_TABLES] for t in geometries}),
            geometries=geometries,
            num_blocks_by_tag=num_blocks_by_tag,
        )

    def compressor_meta(self, ratio: int, state_ring_slots: int = 2) -> CompressorMeta:
        import numpy as np

        pos, bnd = self.positions, (self.positions + 1) % int(ratio) == 0
        return CompressorMeta(int(ratio), np.repeat(np.arange(self.num_seqs, dtype=np.int64), self.q_lens), np.where(bnd, pos // int(ratio), -1), pos % int(state_ring_slots), int(state_ring_slots), bnd, (pos[bnd] // int(ratio)) * int(ratio))


class EngramEmbedMmap:
    def __init__(self, weight_shard: str, scale_shard: str, layer_id: int) -> None:
        self.layer_id, self.weight_shard, self.scale_shard = int(layer_id), weight_shard, scale_shard
        self._w_reader = st_io.SafetensorsByteReader(weight_shard)
        self._s_reader = self._w_reader if scale_shard == weight_shard else st_io.SafetensorsByteReader(scale_shard)
        self.payload = self._w_reader.get_bits(f"layers.{self.layer_id}.engram.embed.weight")
        self.scale = self._s_reader.get_bits(f"layers.{self.layer_id}.engram.embed.scale")
        self.num_embeddings, self.head_dim = int(self.payload.shape[0]), int(self.payload.shape[1])

    def gather(self, row_indices: Sequence[int]) -> Tuple[Any, Any]:
        import numpy as np

        idx = np.asarray(list(row_indices), dtype=np.int64)
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= self.num_embeddings):
            raise ValueError(f"engram row index out of bounds [0, {self.num_embeddings})")
        return np.asarray(self.payload[idx]), np.asarray(self.scale[idx])

    def dequant_rows(self, row_indices: Sequence[int]) -> Any:
        import numpy as np

        pay, sc = self.gather(row_indices)
        return (q_fp8.decode_e4m3(pay) * np.repeat(q_mxfp.e8m0_to_fp32_host_bits(sc, ff_policy="nan"), 32, axis=1)).astype(np.float32)

    def nbytes(self) -> int:
        return int(self.payload.nbytes + self.scale.nbytes)

    def close(self) -> None:
        self.payload = self.scale = None
        self._w_reader.close()
        if self._s_reader is not self._w_reader:
            self._s_reader.close()


class Dsv41AttnWeights(NamedTuple):
    wq_a: Any
    q_norm: Any
    wq_b: Any
    wkv: Any
    kv_norm: Any
    wo_a: Any
    wo_b: Any
    wq_a_scale: Any = None
    wq_b_scale: Any = None
    wkv_scale: Any = None
    wo_a_scale: Any = None
    wo_b_scale: Any = None
    sink: Any = None


class Dsv41NormsWeights(NamedTuple):
    attn_norm: Any
    ffn_norm: Any


class Dsv41HcWeights(NamedTuple):
    attn_fn: Any
    attn_scale: Any
    attn_base: Any
    ffn_fn: Any
    ffn_scale: Any
    ffn_base: Any


class Dsv41SharedExpertsWeights(NamedTuple):
    w1: Any
    w3: Any
    w2: Any
    w1_scale: Any = None
    w3_scale: Any = None
    w2_scale: Any = None


class Dsv41FfnWeights(NamedTuple):
    gate: Any
    gate_bias: Any = None
    gate_bias_vl: Any = None
    shared_experts: Optional[Dsv41SharedExpertsWeights] = None
    w13: Any = None
    w13_scale: Any = None
    w2: Any = None
    w2_scale: Any = None
    w1: Any = None
    w3: Any = None


class Dsv41LayerWeights(NamedTuple):
    attn: Dsv41AttnWeights
    norms: Dsv41NormsWeights
    hc: Dsv41HcWeights
    ffn: Dsv41FfnWeights


class Dsv41CompressorWeights(NamedTuple):
    wkv: Any
    norm: Any
    wgate: Any = None


class Dsv41IndexerWeights(NamedTuple):
    wq_b: Any = None
    wq_b_scale: Any = None
    weights_proj: Any = None
    wk: Any = None
    k_norm: Any = None


class Dsv41CompStepWeights(NamedTuple):
    wkv: Any
    norm: Any
    wk: Any
    k_norm: Any
    wgate: Any = None


class Dsv41GlobalLayerWeights(NamedTuple):
    compressor: Optional[Dsv41CompressorWeights] = None
    indexer: Optional[Dsv41IndexerWeights] = None


class Dsv41EngramWeights(NamedTuple):
    wkv: Any = None
    wkv_scale: Any = None
    k_weight: Any = None
    q_weight: Any = None
    embed: Any = None


@dataclass(frozen=True)
class Dsv41HostLayer:
    layer_id: int
    ratio: int
    roles: str
    attn: Dsv41AttnWeights
    norms: Dsv41NormsWeights
    hc: Dsv41HcWeights
    ffn: Dsv41FfnWeights
    compressor: Optional[Dsv41CompressorWeights] = None
    indexer: Optional[Dsv41IndexerWeights] = None
    engram: Optional[Dsv41EngramWeights] = None


@dataclass(frozen=True)
class Dsv41StageWeights:
    embed: Any
    final_norm: Any
    head: Any
    layers: Tuple[Dsv41HostLayer, ...]


@dataclass
class Slice4Weights:
    jax: Dsv41StageWeights
    layers: Tuple[int, ...]
    expert_mode: str
    linear_dtype: str
    bytes_report: Dict[str, Any]
    validation: Dict[str, Any]
    engram_mmaps: Dict[int, EngramEmbedMmap]


def resolve_aux_capture_layer_ids(config: Mapping[str, Any], num_main_layers: int, model_dir: Optional[str] = None) -> Optional[List[int]]:
    if _mval(config, "capture_aux_hidden_layer_ids") is not None:
        return dspark_target_layer_ids({"dspark_target_layer_ids": config["capture_aux_hidden_layer_ids"]}, num_main_layers)
    if (ids := dspark_target_layer_ids(config, num_main_layers)) is not None:
        return ids
    if _mval(config, "dspark_num_blocks") is not None and model_dir and os.path.isfile(os.path.join(model_dir, "config.json")) and _mval((t := _read_text_config(model_dir)), "dspark_target_layer_ids") is not None:
        return dspark_target_layer_ids(t, num_main_layers)
    return None


def build_dsv41_dspark_config(model_dir: str, num_layers: int, target_layer_ids: Optional[Sequence[int]] = None) -> DsparkConfig:
    return DsparkConfig.from_model_dir(model_dir, num_layers=int(num_layers), target_layer_ids=target_layer_ids)


def build_dsv41_dspark_pool_spec(config: Mapping[str, Any], page_size: int, head_dim: int = 512, phys_pad_tokens: int = 4) -> Optional[DsparkDraftPoolSpec]:
    return DsparkDraftPoolSpec.from_config(config, page_size=int(page_size), num_kv_heads=1, head_dim=int(head_dim), phys_pad_tokens=int(phys_pad_tokens), layout="swa")


def mhc_comb_gated_enabled(cfg_map: Any = None) -> bool:
    return bool(cfg_map and _mval(cfg_map, "mhc_comb_gated", False))


def is_spmd_active(cfg_map: Optional[Mapping[str, Any]]) -> bool:
    if not cfg_map or _mval(cfg_map, "spmd_parallel") is False or bool(_mval(cfg_map, "stage_device_rotate")) or _mval(cfg_map, "decode_parallel_mode") == "rotate":
        return False
    return bool(
        _mval(cfg_map, "prefill_parallel_mode") is not None
        or _mval(cfg_map, "decode_parallel_mode") is not None
        or _mval(cfg_map, "spmd_parallel")
        or any(
            int(_mval(cfg_map, k) or 0) > 1
            for k in (
                "tp_size",
                "spmd_tp_size",
                "spmd_cp_size",
                "spmd_dp_size",
                "spmd_ep_size",
                "cp_size",
                "prefill_cp_size",
                "prefill_tp_size",
                "decode_dp_size",
                "decode_tp_size",
                "dp_size",
                "ep_size",
            )
        )
    )


@dataclass(frozen=True)
class Dsv41ZeroBufCache:
    """Per-(phase, t_pad) pre-allocated mesh zero buffers eliminating dynamic bool compile keys."""
    mm_emb: Any
    mm_mask: Any
    carry_default: Any
    fmap_zero: Any
    cand_bm_true: Any


