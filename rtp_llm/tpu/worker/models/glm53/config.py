# -*- coding: utf-8 -*-
"""GLM-5.3 configuration, layer/KV/SPMD plans, ABI checks, DSA kernels, and KV pools."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, kv_pools, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import pp_stage_slice, spec_bind as sbind

GAPS: Tuple[Tuple[str, str], ...] = ()
TAG_MLA_KV, TAG_INDEXER_KV, TAGS = "mla_kv", "indexer_kv", ("mla_kv", "indexer_kv")
PAGE_SIZE, WORD_BYTES, LANE_BYTES, TOPK, OOB_PAGE, _DEFAULT_BLOCKS = 1024, 4, 128, 2048, 0x7FFFFFFF, 16
INDEXER_FULL, INDEXER_SHARED, INDEXER_HEAD_DIM = "full", "shared", 128
MLA_NOPE_BYTES_PER_TOKEN, MLA_ROPE_BYTES_PER_TOKEN, INDEXER_BYTES_PER_TOKEN = 512, 128, 256
FORWARD_FACE_FULL_TRUNK, FORWARD_FACE_JAX_TRUNK, FORWARD_FACE_PP_STAGE_JIT = "full_trunk", "jax_trunk", "pp_stage_jit"
JAX_TRUNK_CONFIG_KEY, ENGINE_GATE_CONFIG_KEY, FAKE_UNIFORM_ROUTING_CONFIG_KEY = "jax_trunk", "glm53_runner", "glm53_fake_uniform_routing"
K_SCALE_CONFIG_KEY, K_SCALE_POLICY_CONFIG_KEY, PARITY_CONFIG_KEY = "glm53_k_scale", "glm53_k_scale_policy", "glm53_parity"
GLM53_MTP_DRAFT_JIT_CONFIG_KEY, GLM53_MTP_DRAFT_JIT_ENV_KEY = "glm53_mtp_draft_jit", "TPU_GLM53_MTP_DRAFT_JIT"
DEFAULT_DECODE_BUCKETS, DEFAULT_PREFILL_TOKEN_BUCKETS = (1, 2, 4, 8, 16, 32, 64), (128, 256, 512, 1024, 2048, 4096, 8192)
GLM53_SPMD_PREFILL_MODES, GLM53_SPMD_DECODE_MODES = ("single", "tp_ep", "cp_ep", "cp_tp_ep"), ("single", "tp_ep", "dp_ep", "dp_tp_ep")
CP_SUPPORTED_MODES, DP_SUPPORTED_MODES = ("cp_ep", "cp_tp_ep"), ("dp_ep", "dp_tp_ep")
_FP8_BASE_QUANT: Tuple[Tuple[str, Any], ...] = (("quant_method", "fp8"), ("fmt", "e4m3"), ("weight_block_size", [128, 128]), ("activation_scheme", "dynamic"))
GLM53_EXPECTED_QUANT_CONFIG = {**dict(_FP8_BASE_QUANT), "expert_dtype": "fp4", "scale_fmt": "ue8m0"}
EXPERT_LEAF_KEYS, _DEFAULT_BLOCK_SHAPE = frozenset({"w13", "w13_s", "w2", "w2_s"}), (128, 128)
LEAF_SHARD_AXIS: Dict[str, Tuple[str, int]] = {
    **{k: ("tp", 0) for k in ("q_b", "q_b_s", "w_uk", "w_uk_s", "w_uv", "w_uv_s", "gate", "gate_s", "up", "up_s", "sh_gate", "sh_gate_s", "sh_up", "sh_up_s")},
    **{k: ("tp", 1) for k in ("o_proj", "o_proj_s", "down", "down_s", "sh_down", "sh_down_s")},
    **{k: ("ep", 0) for k in ("w13", "w13_s", "w2", "w2_s", "sh_gu_dec", "sh_gu_dec_s")},
    "sh_down_dec": ("ep", 1),
    "sh_down_dec_s": ("ep", 1),
}


class LayerRoleError(ValueError):
    pass


class TrunkJitError(RuntimeError):
    pass


class BindingError(ValueError):
    pass


class ABIError(ValueError):
    pass


class MtpDraftJitError(RuntimeError):
    pass


def indexer_record_width(head_dim: int = INDEXER_HEAD_DIM) -> int:
    return mla_dsa.indexer_record_width(head_dim)


def indexer_cache_shape(num_pages: int, page_size: int = PAGE_SIZE, head_dim: int = INDEXER_HEAD_DIM) -> Tuple[int, int, int, int]:
    return (int(num_pages), int(page_size) // WORD_BYTES, WORD_BYTES, indexer_record_width(head_dim))


def mla_nope_shape(num_pages: int, page_size: int = PAGE_SIZE) -> Tuple[int, int, int]:
    return (int(num_pages), int(page_size), LANE_BYTES)


def mla_rope_shape(num_pages: int, page_size: int = PAGE_SIZE) -> Tuple[int, int, int]:
    return (int(num_pages), int(page_size) // WORD_BYTES, LANE_BYTES)


def full_indexer_layer_ids(num_layers: int = 78, freq: int = 4, offset: int = 3) -> List[int]:
    return [i for i in range(int(num_layers)) if max(i - int(offset) + 1, 0) % int(freq) == 0]


def _rope_theta_of(raw: Mapping[str, Any], default: float) -> float:
    p = raw.get("rope_parameters")
    if type(p) in (dict, MappingProxyType) and p.get("rope_theta") is not None:
        return float(p["rope_theta"])
    return float(raw["rope_theta"]) if raw.get("rope_theta") is not None else float(default)


@dataclass(frozen=True)
class Glm53Geometry:
    num_layers: int = 78
    num_dense_layers: int = 3
    hidden: int = 6144
    dense_inter: int = 12288
    moe_inter: int = 2048
    n_experts: int = 256
    n_shared_experts: int = 1
    topk: int = 8
    vocab: int = 154880
    q_lora: int = 2048
    kv_lora: int = 512
    n_heads: int = 64
    nope: int = 192
    rope: int = 64
    v_head: int = 256
    indexer_heads: int = 32
    indexer_head_dim: int = 128
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    num_nextn_predict_layers: int = 1
    routed_scaling_factor: float = 2.5
    rope_theta: float = 8_000_000.0
    rms_norm_eps: float = 1e-5
    mtp_layer_override: Optional[int] = None

    @property
    def num_moe_layers(self) -> int:
        return self.num_layers - self.num_dense_layers + self.num_nextn_predict_layers

    @property
    def mtp_layer(self) -> int:
        return self.num_layers if self.mtp_layer_override is None else int(self.mtp_layer_override)

    @property
    def head_q_out(self) -> int:
        return self.n_heads * (self.nope + self.rope)

    @property
    def head_kv_out(self) -> int:
        return self.n_heads * (self.nope + self.v_head)

    @property
    def mla_sm_scale(self) -> float:
        return float(mla_dsa.mla_attention_scale(self.nope, self.rope))

    @classmethod
    def from_config_json(cls, raw: Mapping[str, Any], *, mtp_layer_override: Optional[int] = None) -> "Glm53Geometry":
        return cls(
            int(raw.get("num_hidden_layers", cls.num_layers)),
            int(raw.get("first_k_dense_replace", cls.num_dense_layers)),
            int(raw.get("hidden_size", cls.hidden)),
            int(raw.get("intermediate_size", cls.dense_inter)),
            int(raw.get("moe_intermediate_size", cls.moe_inter)),
            int(raw.get("n_routed_experts", cls.n_experts)),
            int(raw.get("n_shared_experts", cls.n_shared_experts)),
            int(raw.get("num_experts_per_tok", cls.topk)),
            int(raw.get("vocab_size", cls.vocab)),
            int(raw.get("q_lora_rank", cls.q_lora)),
            int(raw.get("kv_lora_rank", cls.kv_lora)),
            int(raw.get("num_attention_heads", cls.n_heads)),
            int(raw.get("qk_nope_head_dim", cls.nope)),
            int(raw.get("qk_rope_head_dim", cls.rope)),
            int(raw.get("v_head_dim", cls.v_head)),
            int(raw.get("index_n_heads", cls.indexer_heads)),
            int(raw.get("index_head_dim", cls.indexer_head_dim)),
            int(raw.get("index_topk_freq", cls.index_topk_freq)),
            int(raw.get("index_skip_topk_offset", cls.index_skip_topk_offset)),
            int(raw.get("num_nextn_predict_layers", cls.num_nextn_predict_layers) or 0),
            float(raw.get("routed_scaling_factor", cls.routed_scaling_factor)),
            _rope_theta_of(raw, cls.rope_theta),
            float(raw.get("rms_norm_eps", cls.rms_norm_eps)),
            mtp_layer_override,
        )


def resolve_hack_layer_num(raw_cfg: Mapping[str, Any], init_cfg: Mapping[str, Any], idx_types: Optional[Sequence[str]] = None) -> Tuple[Glm53Geometry, Optional[List[str]]]:
    base_num, hack = int(raw_cfg.get("num_hidden_layers", Glm53Geometry.num_layers)), init_cfg.get("hack_layer_num")
    eff_idx = list(idx_types) if idx_types is not None else None
    if hack is None or hack == base_num:
        return Glm53Geometry.from_config_json(raw_cfg), eff_idx
    if type(hack) is not int or not (1 <= hack <= base_num):
        raise ValueError(f"hack_layer_num must be in [1, {base_num}], got {hack!r}")
    patched = {**raw_cfg, "num_hidden_layers": hack, "first_k_dense_replace": min(int(raw_cfg.get("first_k_dense_replace", Glm53Geometry.num_dense_layers)), hack)}
    return Glm53Geometry.from_config_json(patched, mtp_layer_override=base_num), (eff_idx[:hack] if eff_idx is not None else None)


def _check_quant_fields(qc: Optional[Mapping[str, Any]], pairs: Sequence[Tuple[str, Any]], err_prefix: str) -> Mapping[str, Any]:
    if type(qc) not in (dict, MappingProxyType):
        raise ValueError(f"{err_prefix}; got {qc!r}")
    for k, v in pairs:
        if qc.get(k) != v:
            raise ValueError(f"quantization_config[{k!r}] = {qc.get(k)!r} != required {v!r}")
    if qc.get("ignored_layers") or qc.get("modules_to_not_convert"):
        raise ValueError("quantization_config ignored_layers/modules_to_not_convert must be empty for GLM-5.3")
    return qc


def validate_quantization_config(qc: Optional[Mapping[str, Any]]) -> None:
    _check_quant_fields(qc, list(GLM53_EXPECTED_QUANT_CONFIG.items()), f"GLM-5.3 mixed ckpt requires quantization_config == {GLM53_EXPECTED_QUANT_CONFIG}")


def classify_quant_config(qc: Optional[Mapping[str, Any]]) -> str:
    m = _check_quant_fields(qc, _FP8_BASE_QUANT, "GLM-5.3 requires quantization_config mapping")
    if m.get("expert_dtype") == "fp4" or m.get("scale_fmt") == "ue8m0":
        validate_quantization_config(m)
        return "mixed"
    if m.get("expert_dtype") is not None or m.get("scale_fmt") is not None:
        raise ValueError(f"unsupported quantization_config combination: {dict(m)!r}")
    return "standard_fp8"


def validate_moe_router_dtype(value: object) -> None:
    if value != "float32":
        raise ValueError(f"moe_router_dtype = {value!r} is not supported; GLM-5.3 requires 'float32'.")


def fake_uniform_routing_enabled(cfg_map: Any = None) -> bool:
    return batch_meta.resolve_flag(cfg_map, FAKE_UNIFORM_ROUTING_CONFIG_KEY, default=False).value


def engine_gate_enabled(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    return batch_meta.resolve_flag(cfg_map, ENGINE_GATE_CONFIG_KEY, default=False).value


def jax_trunk_enabled(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    return True if cfg_map is None else bool(cfg_map.get(JAX_TRUNK_CONFIG_KEY, True))


def mtp_draft_jit_enabled(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    return batch_meta.resolve_flag(cfg_map, GLM53_MTP_DRAFT_JIT_CONFIG_KEY, default=False, env_key=GLM53_MTP_DRAFT_JIT_ENV_KEY).value


def mtp_draft_jit_config(cfg_map: Optional[Mapping[str, Any]], *, mtp_enabled: bool, jax_trunk_attached: bool) -> Optional[Dict[str, Any]]:
    del jax_trunk_attached
    if not (mtp_enabled and mtp_draft_jit_enabled(cfg_map)):
        return None
    return {"enabled": True, "k_scale": float((cfg_map or {}).get(K_SCALE_CONFIG_KEY, 1.0)), "parity": bool((cfg_map or {}).get(PARITY_CONFIG_KEY, True))}


def jax_trunk_config(cfg_map: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if not jax_trunk_enabled(cfg_map):
        return None
    raw_k = cfg_map.get(K_SCALE_CONFIG_KEY, 1.0)
    policy = "static" if cfg_map.get(K_SCALE_POLICY_CONFIG_KEY) is None else str(cfg_map[K_SCALE_POLICY_CONFIG_KEY])
    if type(raw_k) not in (int, float) or not (math.isfinite(float(raw_k)) and float(raw_k) > 0) or policy != "static":
        raise ValueError(f"invalid jax_trunk k_scale={raw_k!r} or policy={policy!r}")
    return {"enabled": True, "k_scale": float(raw_k), "k_scale_policy": policy, "parity": bool(cfg_map.get(PARITY_CONFIG_KEY, True))}


@dataclass(frozen=True)
class Glm53LayerPlan:
    num_layers: int
    num_dense_layers: int
    full_indexer_layers: Tuple[int, ...]
    mtp_layer: Optional[int]
    indexer_types_source: str = "derived"
    stage_layers: Optional[Tuple[int, ...]] = None
    stage_first: bool = True
    stage_last: bool = True

    @classmethod
    def from_geometry(cls, geom: Glm53Geometry, idx_types: Optional[Sequence[str]] = None, *, stage: Optional[pp_stage_slice.StageSelection] = None) -> "Glm53LayerPlan":
        if idx_types is not None:
            if len(idx_types) != geom.num_layers or any(t not in (INDEXER_FULL, INDEXER_SHARED) for t in idx_types):
                raise LayerRoleError(f"invalid indexer_types for num_layers={geom.num_layers}")
            full, src = tuple(i for i, t in enumerate(idx_types) if t == INDEXER_FULL), "config"
        else:
            full, src = tuple(full_indexer_layer_ids(geom.num_layers, geom.index_topk_freq, geom.index_skip_topk_offset)), "derived"
        return cls(geom.num_layers, geom.num_dense_layers, full, (geom.mtp_layer if geom.num_nextn_predict_layers > 0 else None), src, (tuple(stage.loaded_layers()) if stage is not None else None), (True if stage is None else bool(stage.is_first_stage)), (True if stage is None else bool(stage.is_last_stage)))

    def validate(self) -> None:
        if self.num_layers <= 0 or not (0 <= self.num_dense_layers <= self.num_layers) or not self.full_indexer_layers or self.full_indexer_layers[0] != 0 or sorted(set(self.full_indexer_layers)) != list(self.full_indexer_layers) or self.full_indexer_layers[-1] >= self.num_layers:
            raise LayerRoleError(f"invalid layer plan {self}")

    def backbone_layers(self) -> List[int]:
        return list(self.stage_layers) if self.stage_layers is not None else list(range(self.num_layers))

    def active_full_indexer_layers(self) -> Tuple[int, ...]:
        return self.full_indexer_layers if self.stage_layers is None else tuple(i for i in self.full_indexer_layers if i in set(self.stage_layers))

    def is_dense(self, layer_id: int) -> bool:
        return 0 <= int(layer_id) < self.num_dense_layers

    def is_moe(self, layer_id: int) -> bool:
        return int(layer_id) >= self.num_dense_layers

    def is_full_indexer(self, layer_id: int) -> bool:
        lid = int(layer_id)
        return lid in self.full_indexer_layers or (self.mtp_layer is not None and lid == self.mtp_layer)

    def indexer_owner(self, layer_id: int) -> int:
        lid = int(layer_id)
        if self.mtp_layer is not None and lid == self.mtp_layer:
            return lid
        return max((f for f in self.full_indexer_layers if f <= lid), default=self.full_indexer_layers[0])

    def summary(self) -> Dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_dense_layers": self.num_dense_layers,
            "full_indexer_layers": list(self.full_indexer_layers),
            "num_full": len(self.full_indexer_layers),
            "num_shared": self.num_layers - len(self.full_indexer_layers),
            "mtp_layer": self.mtp_layer,
            "indexer_types_source": self.indexer_types_source,
            **({"stage_layers": list(self.stage_layers), "stage_full_indexer_layers": list(self.active_full_indexer_layers()), "stage_first": self.stage_first, "stage_last": self.stage_last} if self.stage_layers is not None else {}),
        }


@dataclass(frozen=True)
class ArraySpec:
    name: str
    dtype: str
    block_shape: Tuple[int, ...]
    bytes_per_token: int

    def shape(self, num_blocks: int) -> Tuple[int, ...]:
        return (int(num_blocks),) + tuple(self.block_shape)

    def block_bytes(self) -> int:
        return math.prod(self.block_shape) * (4 if self.dtype == "uint32" else 1)


@dataclass(frozen=True)
class TagGroupPlan:
    tag: str
    layer_ids: Tuple[int, ...]
    arrays: Tuple[ArraySpec, ...]
    shared_block_id: bool

    @property
    def bytes_per_token(self) -> int:
        return sum(a.bytes_per_token for a in self.arrays)

    @property
    def num_rows(self) -> int:
        return len(self.layer_ids)

    def row_of(self, layer_id: int) -> int:
        try:
            return self.layer_ids.index(int(layer_id))
        except ValueError:
            raise LayerRoleError(f"layer {layer_id} has no pool row in tag '{self.tag}'") from None

    def block_bytes(self) -> int:
        return sum(a.block_bytes() for a in self.arrays)


@dataclass(frozen=True)
class RopeLayoutPlan:
    form: str
    token_bytes: int
    tokens_per_row: int
    rows_per_page: int

    def validate(self, page_size: int) -> None:
        if self.form not in ("banded", "packed") or self.token_bytes * self.tokens_per_row != 512 or self.rows_per_page * self.tokens_per_row != page_size:
            raise LayerRoleError(f"invalid rope layout {self} for page_size={page_size}")


_MLA_ARRAYS = (
    ArraySpec("nope", "uint32", (PAGE_SIZE, LANE_BYTES), MLA_NOPE_BYTES_PER_TOKEN),
    ArraySpec("rope", "uint32", (PAGE_SIZE // WORD_BYTES, LANE_BYTES), MLA_ROPE_BYTES_PER_TOKEN),
)
_INDEXER_ARRAYS = (ArraySpec("indexer", "uint8", (PAGE_SIZE // WORD_BYTES, WORD_BYTES, INDEXER_BYTES_PER_TOKEN), INDEXER_BYTES_PER_TOKEN),)


def normalize_glm53_tag(tag: Optional[str]) -> str:
    raw = TAG_MLA_KV if tag is None else str(tag).strip()
    if raw == "default":
        return TAG_MLA_KV
    if raw in TAGS:
        return raw
    raise ValueError(f"unknown GLM-5.3 KV tag {tag!r}; expected 'mla_kv', 'indexer_kv', or 'default'")


@dataclass(frozen=True)
class Glm53KvPlan:
    mla_kv: TagGroupPlan
    indexer_kv: TagGroupPlan
    page_size: int = PAGE_SIZE
    mtp_enabled: bool = False
    rope_layout: Optional[RopeLayoutPlan] = None

    @classmethod
    def from_layer_plan(cls, lp: Glm53LayerPlan, *, mtp_enabled: bool = False, rope_layout: Optional[RopeLayoutPlan] = None) -> "Glm53KvPlan":
        mtp_t, ma = ([lp.mtp_layer] if (mtp_enabled and lp.mtp_layer is not None and lp.stage_last) else []), _MLA_ARRAYS
        if rope_layout is not None:
            rope_layout.validate(PAGE_SIZE)
            ma = (_MLA_ARRAYS[0], ArraySpec("rope", "uint32", (rope_layout.rows_per_page, LANE_BYTES), rope_layout.token_bytes))
        return cls(TagGroupPlan(TAG_MLA_KV, tuple(lp.backbone_layers() + mtp_t), ma, True), TagGroupPlan(TAG_INDEXER_KV, tuple(list(lp.active_full_indexer_layers()) + mtp_t), _INDEXER_ARRAYS, False), PAGE_SIZE, bool(mtp_enabled), rope_layout)

    def tag_group(self, tag: str) -> TagGroupPlan:
        return self.mla_kv if normalize_glm53_tag(tag) == TAG_MLA_KV else self.indexer_kv

    def bytes_per_token(self) -> int:
        return sum(g.num_rows * g.bytes_per_token for g in (self.mla_kv, self.indexer_kv))

    def num_physical_arrays(self) -> int:
        return sum(g.num_rows * len(g.arrays) for g in (self.mla_kv, self.indexer_kv))

    def summary(self) -> Dict[str, Any]:
        gd = lambda g: {"num_rows": g.num_rows, "bytes_per_token": g.bytes_per_token, "block_bytes": g.block_bytes(), "arrays": [{"name": a.name, "dtype": a.dtype, "block_shape": list(a.block_shape)} for a in g.arrays], "shared_block_id": g.shared_block_id}
        return {"tags": list(TAGS), "page_size": self.page_size, "mtp_enabled": self.mtp_enabled, "mla_kv": gd(self.mla_kv), "indexer_kv": gd(self.indexer_kv), "bytes_per_token_total": self.bytes_per_token(), "num_physical_arrays": self.num_physical_arrays()}


@dataclass(frozen=True)
class Glm53TopkBufferPlan:
    max_num_batched_tokens: int
    topk: int = TOPK
    dtype: str = "int32"

    def shape(self) -> Tuple[int, int]:
        return (int(self.max_num_batched_tokens), int(self.topk))

    def validate(self) -> None:
        if self.max_num_batched_tokens <= 0 or self.topk <= 0:
            raise LayerRoleError(f"invalid topk buffer plan {self}")

    def summary(self) -> Dict[str, Any]:
        return {"shape": list(self.shape()), "dtype": self.dtype}


@dataclass(frozen=True)
class DsaStepMeta:
    seq_lens: Any
    q_lens: Any
    cu_q_lens: Any
    page_indices: Any
    num_seqs: int
    total_tokens: int
    pages_per_seq: int
    distribution: Tuple[int, int, int]
    kv_lens: Any
    page_size: int = PAGE_SIZE


def infer_positions(cu_q_lens: Sequence[int], seq_lens: Sequence[int]) -> List[int]:
    return batch_meta.infer_positions(cu_q_lens, [int(seq_lens[i]) - (int(cu_q_lens[i + 1]) - int(cu_q_lens[i])) for i in range(len(seq_lens))])


def build_step_meta(inputs: Mapping[str, Any], *, num_blocks: Mapping[str, int], page_size: int = PAGE_SIZE) -> DsaStepMeta:
    import numpy as np

    cu = [int(x) for x in inputs["cu_seqlens"]]
    kv = [int(x) for x in inputs["kv_lens"]]
    bt = [[int(b) for b in r] for r in inputs["block_tables"]]
    n_seq = len(kv)
    if len(cu) != n_seq + 1 or cu[0] != 0 or len(bt) != n_seq:
        raise BindingError(f"inconsistent cu_seqlens({len(cu)}) / kv_lens({n_seq}) / block_tables({len(bt)})")
    q_lens = [cu[i + 1] - cu[i] for i in range(n_seq)]
    if any(q <= 0 for q in q_lens):
        raise BindingError(f"non-positive q_lens: {q_lens}")
    lim_m, lim_i, pps = int(num_blocks[TAG_MLA_KV]), int(num_blocks[TAG_INDEXER_KV]), max(1, max((len(r) for r in bt), default=1))
    pi, n_dec = np.full((n_seq, pps), OOB_PAGE, np.int32), 0
    for i, row in enumerate(bt):
        n_dec += int(q_lens[i] == 1)
        need = (kv[i] + page_size - 1) // page_size
        if len(row) < need:
            raise BindingError(f"seq {i}: block_table len {len(row)} < required pages {need}")
        for j, b in enumerate(row):
            if not (0 <= b < lim_m) or b >= lim_i:
                raise BindingError(f"seq {i}: block id {b} out of range ({lim_m}, {lim_i})")
            pi[i, j] = b
    if any(q_lens[i] == 1 for i in range(n_dec, n_seq)):
        raise BindingError("decode sequences (q_len==1) must precede prefill sequences")
    kv_a = np.asarray(kv, np.int32)
    return DsaStepMeta(kv_a, np.asarray(q_lens, np.int32), np.asarray(cu, np.int32), pi.reshape(-1), n_seq, cu[-1], pps, (n_dec, n_seq, n_seq), kv_a, page_size)


def _pow2_ceil(v: int, lo: int = 1) -> int:
    return 1 << (max(int(lo), int(v)) - 1).bit_length()


def bucket_shape(total_tokens: int, num_seqs: int, pages_per_seq: int) -> Tuple[int, int, int]:
    return (_pow2_ceil(total_tokens), _pow2_ceil(num_seqs), _pow2_ceil(pages_per_seq))


def step_meta_layout(t_b: int, s_b: int, p_b: int) -> Dict[str, Tuple[int, int]]:
    off, out = 0, {}
    for k, n in (("tok", int(t_b)), ("pos", int(t_b)), ("seq_lens", int(s_b)), ("q_lens", int(s_b)), ("cu_q_lens", int(s_b) + 1), ("page_indices", int(s_b) * int(p_b)), ("distribution", 3), ("scalars", 4)):
        out[k], off = (off, off + n), off + n
    out["_total"] = (0, off)
    return out


def pack_step_meta(t_b: int, s_b: int, p_b: int, step: DsaStepMeta, token_ids: Sequence[int], positions: Sequence[int]) -> Any:
    import numpy as np

    lay = step_meta_layout(t_b, s_b, p_b)
    buf = np.zeros((lay["_total"][1],), np.int32)
    n_tok, n_seq = min(len(token_ids), int(t_b)), min(int(step.num_seqs), int(s_b))
    for k, src, n in (("tok", token_ids, n_tok), ("pos", positions, n_tok), ("seq_lens", step.seq_lens, n_seq), ("q_lens", step.q_lens, n_seq)):
        buf[lay[k][0] : lay[k][0] + n] = np.asarray(src, np.int32)[:n]
    cu, c0 = np.asarray(step.cu_q_lens, np.int32), lay["cu_q_lens"][0]
    buf[c0 : c0 + n_seq + 1] = cu[: n_seq + 1]
    if n_seq < s_b:
        buf[c0 + n_seq + 1 : lay["cu_q_lens"][1]] = cu[n_seq]
    pi = np.full((s_b, p_b), OOB_PAGE, np.int32)
    p_cp = min(int(step.pages_per_seq), int(p_b))
    pi[:n_seq, :p_cp] = np.asarray(step.page_indices, np.int32).reshape(int(step.num_seqs), int(step.pages_per_seq))[:n_seq, :p_cp]
    buf[lay["page_indices"][0] : lay["page_indices"][1]] = pi.reshape(-1)
    buf[lay["distribution"][0] : lay["distribution"][1]] = np.asarray(step.distribution, np.int32)
    buf[lay["scalars"][0] : lay["scalars"][1]] = np.asarray([n_tok, n_seq, int(p_b), int(step.page_size)], np.int32)
    return buf


def _align_buckets(buckets: Tuple[int, ...], align: int) -> Tuple[int, ...]:
    return buckets if align <= 1 else tuple(sorted({max(align, ((b + align - 1) // align) * align) for b in buckets}))


def should_use_spmd_controller(cfg_map: Optional[Mapping[str, Any]]) -> bool:
    if not cfg_map or not jax_trunk_enabled(cfg_map) or bool(cfg_map.get("stage_device_rotate", False)) or cfg_map.get("dsa_backend") == "numpy_ref":
        return False
    return bool(
        any(cfg_map.get(k) not in (None, False) for k in ("prefill_parallel_mode", "decode_parallel_mode", "kv_pool_layout", "enable_cuda_graph", "decode_buckets", "prefill_token_buckets", "aot_dispatch"))
        or any(type(cfg_map.get(k)) is int and cfg_map[k] > 1 for k in ("cp_size", "prefill_cp_size", "dp_size", "tp_size", "ep_size", "pp_size"))
        or (cfg_map.get("layer_range") is not None and (cfg_map.get("jax_trunk") is True or bool(cfg_map.get("glm53_mesh4"))))
    )


@dataclass(frozen=True)
class Glm53SpmdPlan:
    mode_cfg: Any
    prefill_mode: str
    decode_mode: str
    pp_size: int
    pp_rank: int
    stage_devices_count: int
    cp_size: int
    prefill_tp_size: int
    prefill_ep_size: int
    dp_size: int
    decode_tp_size: int
    decode_ep_size: int
    kv_layout: str
    cp_method: str
    cp_zigzag: bool
    enable_cuda_graph: bool
    decode_buckets: Tuple[int, ...]
    prefill_token_buckets: Tuple[int, ...]
    aot_dispatch: bool
    n_experts: int
    n_heads: int
    dense_inter: int
    moe_inter: int

    @property
    def is_spmd(self) -> bool:
        return self.prefill_mode != "single" or self.decode_mode != "single"

    @property
    def uses_cp(self) -> bool:
        return self.cp_size > 1

    @property
    def uses_dp(self) -> bool:
        return self.dp_size > 1

    @property
    def tp_size(self) -> int:
        return self.decode_tp_size if self.decode_tp_size > 1 else self.prefill_tp_size

    @property
    def ep_size(self) -> int:
        return max(self.prefill_ep_size, self.decode_ep_size)

    def bucket_decode_shape(self, num_seqs: int, pages_per_seq: int) -> Tuple[int, int, int]:
        s_b = batch_meta.pick_bucket(max(1, int(num_seqs)), self.decode_buckets, align=max(1, self.dp_size), label="decode")
        return (s_b, s_b, _pow2_ceil(pages_per_seq))

    def bucket_prefill_shape(self, total_tokens: int, num_seqs: int, pages_per_seq: int) -> Tuple[int, int, int]:
        align = (2 * self.cp_size) if (self.cp_size > 1 and self.cp_zigzag) else max(1, self.cp_size)
        return (batch_meta.pick_bucket(max(1, int(total_tokens)), self.prefill_token_buckets, align=align, label="prefill"), _pow2_ceil(num_seqs), _pow2_ceil(pages_per_seq))

    def summary(self) -> Dict[str, Any]:
        return {
            "prefill_mode": self.prefill_mode,
            "decode_mode": self.decode_mode,
            "pp_size": self.pp_size,
            "pp_rank": self.pp_rank,
            "stage_devices_count": self.stage_devices_count,
            "tp_size": self.tp_size,
            "cp_size": self.cp_size,
            "dp_size": self.dp_size,
            "ep_size": self.ep_size,
            "kv_layout": self.kv_layout,
            "cp_method": self.cp_method,
            "cp_zigzag": self.cp_zigzag,
            "enable_cuda_graph": self.enable_cuda_graph,
            "decode_buckets": list(self.decode_buckets),
            "prefill_token_buckets": list(self.prefill_token_buckets),
            "aot_dispatch": self.aot_dispatch,
        }


def _phase_axes(plan: Glm53SpmdPlan, mesh: Any, phase: str) -> Tuple[bool, str, int, Optional[str], int, Any, int, Optional[str]]:
    is_pf = phase == "prefill"
    p_ax = spmd_mesh.AXIS_CP if is_pf else spmd_mesh.AXIS_DP
    p_sz, tp_sz = int(mesh.shape[p_ax]), int(mesh.shape[spmd_mesh.AXIS_TP])
    ep_sz = plan.prefill_ep_size if is_pf else plan.decode_ep_size
    tp_ax = spmd_mesh.AXIS_TP if tp_sz > 1 else None
    ep_ax = (plan.mode_cfg.ep_axis_for_prefill if is_pf else plan.mode_cfg.ep_axis_for_decode) if ep_sz > 1 else None
    kv_ax = p_ax if (plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED and p_sz > 1) else None
    return is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax


def resolve_glm53_spmd_plan(cfg_map: Optional[Mapping[str, Any]], geom: Glm53Geometry, *, visible_devices: Optional[int] = None) -> Glm53SpmdPlan:
    cfg = cfg_map or {}
    mc = resolve_spmd_plan(cfg, is_moe=True, supports_pp=True, visible_devices=visible_devices, default_prefill_buckets=DEFAULT_PREFILL_TOKEN_BUCKETS, default_decode_buckets=DEFAULT_DECODE_BUCKETS).mode
    if mc.prefill_mode not in GLM53_SPMD_PREFILL_MODES or mc.decode_mode not in GLM53_SPMD_DECODE_MODES or any(tp > 1 and (geom.n_heads % tp or geom.dense_inter % tp or geom.moe_inter % tp) for tp in (mc.prefill_tp_size, mc.decode_tp_size)) or any(ep > 1 and geom.n_experts % ep for ep in (mc.prefill_ep_size, mc.decode_ep_size)):
        raise spmd_mesh.ParallelConfigError(f"invalid GLM-5.3 SPMD config prefill={mc.prefill_mode!r}, decode={mc.decode_mode!r}")
    if (raw_m := cfg.get("cp_method") or cfg.get("cp_rotate_method")) is None:
        try:
            raw_m = "allgather" if sbind.require_worker_jax()[0].default_backend() == "tpu" else "ring"
        except Exception:
            raw_m = "ring"
    cp_method, cp_zigzag = str(raw_m).strip().lower(), bool(cfg.get("cp_zigzag", True))
    if cp_method not in ("ring", "allgather"):
        raise ValueError(f"cp_method must be 'ring' or 'allgather', got {raw_m!r}")
    dec_b = _align_buckets(tuple(batch_meta.positive_buckets(cfg["decode_buckets"], "decode_buckets") if cfg.get("decode_buckets") is not None else DEFAULT_DECODE_BUCKETS), mc.decode_dp_size)
    pf_b = _align_buckets(tuple(batch_meta.positive_buckets(cfg["prefill_token_buckets"], "prefill_token_buckets") if cfg.get("prefill_token_buckets") is not None else DEFAULT_PREFILL_TOKEN_BUCKETS), (2 * mc.prefill_cp_size) if (mc.prefill_cp_size > 1 and cp_zigzag) else mc.prefill_cp_size)
    return Glm53SpmdPlan(mc, mc.prefill_mode, mc.decode_mode, mc.pp_size, mc.pp_rank, mc.stage_devices_count, mc.prefill_cp_size, mc.prefill_tp_size, mc.prefill_ep_size, mc.decode_dp_size, mc.decode_tp_size, mc.decode_ep_size, mc.kv_layout, cp_method, cp_zigzag, bool(cfg.get("enable_cuda_graph", False)), dec_b, pf_b, aot_compile.aot_dispatch_enabled(cfg).value, geom.n_experts, geom.n_heads, geom.dense_inter, geom.moe_inter)


def resolve_stage_devices(devices: Sequence[Any], plan: Glm53SpmdPlan, cfg_map: Optional[Mapping[str, Any]] = None) -> List[Any]:
    return pp_stage_slice.select_stage_devices(plan.mode_cfg, devices, cfg_map)


def pspec_for_leaf(key: str, ndim: int, *, tp_axis: Optional[str], ep_axis: Any) -> Any:
    from jax.sharding import PartitionSpec as P

    rule = LEAF_SHARD_AXIS.get(key)
    ax = None if rule is None else (tp_axis if rule[0] == "tp" else ep_axis)
    if rule is None or ax is None or rule[1] >= ndim:
        return P()
    parts: List[Any] = [None] * ndim
    parts[rule[1]] = ax
    return P(*parts)


def build_jw_pspecs(jw: Mapping[str, Any], *, tp_axis: Optional[str], ep_axis: Any) -> Dict[str, Any]:
    from jax.sharding import PartitionSpec as P

    def _w(node: Any, key: str = "") -> Any:
        if type(node) is dict:
            return {k: _w(v, k) for k, v in node.items()}
        if type(node) in (list, tuple):
            return type(node)(_w(v, key) for v in node)
        return P() if node is None else pspec_for_leaf(key, len(node.shape), tp_axis=tp_axis, ep_axis=ep_axis)

    return _w(jw)


def build_pool_pspecs(plan: Glm53SpmdPlan, phase: str) -> Tuple[Any, Any, Any]:
    from jax.sharding import PartitionSpec as P

    if plan.kv_layout != spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
        return P(), P(), P()
    ax = spmd_mesh.AXIS_CP if (phase == "prefill" and plan.uses_cp) else (spmd_mesh.AXIS_DP if (phase == "decode" and plan.uses_dp) else None)
    return (P(ax, None, None), P(ax, None, None), P(ax, None, None, None)) if ax else (P(), P(), P())


def build_dp_migration_plan(block_tables: Sequence[Sequence[int]], slot_indices: Sequence[int], batch_bucket: int, dp_size: int, pages_per_rank: int, logical_to_phys: Dict[int, int]) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    used, copies, out = set(logical_to_phys.values()), [], []
    for row, slot in zip(block_tables, slot_indices):
        rank = spmd_mesh.dp_kv_rank_for_slot(slot, batch_bucket, dp_size)
        lo, hi, mapped = rank * pages_per_rank, (rank + 1) * pages_per_rank, []
        for raw_b in row:
            b = int(raw_b)
            if b == OOB_PAGE or b < 0:
                mapped.append(b)
                continue
            cur = logical_to_phys.get(b, b)
            if lo <= cur < hi:
                logical_to_phys[b] = cur
                mapped.append(cur)
                continue
            cand = lo + (b % pages_per_rank)
            if cand in used:
                cand = next((p for p in range(lo, hi) if p not in used), cand)
            used.discard(cur)
            used.add(cand)
            logical_to_phys[b] = cand
            copies.append((cur, cand))
            mapped.append(cand)
        out.append(mapped)
    return out, copies


def assert_distribution_abi(dist: Any) -> None:
    if len(dist.shape) != 1 or int(dist.shape[0]) != 3:
        raise ABIError(f"distribution shape {tuple(dist.shape)} != (3,)")


def assert_indexer_q_abi(q: Any, n_heads: int = 32, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(q.shape) != 3 or int(q.shape[1]) != int(n_heads) or int(q.shape[2]) != int(head_dim):
        raise ABIError(f"indexer q shape {tuple(q.shape)}")


def assert_indexer_k_rows_abi(k_rows: Any, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(k_rows.shape) != 2 or int(k_rows.shape[1]) != indexer_record_width(head_dim):
        raise ABIError(f"indexer k_rows shape {tuple(k_rows.shape)}")


def assert_folded_weights_abi(weights: Any, n_heads: int = 32) -> None:
    if len(weights.shape) != 2 or int(weights.shape[1]) != int(n_heads):
        raise ABIError(f"indexer weights shape {tuple(weights.shape)}")


def assert_mla_kv_abi(k_nope: Any, k_rope: Any, kv_lora: int = 512, rope_dim: int = 64) -> None:
    if len(k_nope.shape) != 2 or int(k_nope.shape[1]) != int(kv_lora) or len(k_rope.shape) != 2 or int(k_rope.shape[1]) != int(rope_dim):
        raise ABIError("mla kv shape mismatch")


@dataclass(frozen=True)
class DsaBlockConfig:
    split_q_enabled: bool = False
    masked_dense_enabled: bool = False
    masked_dense_limits: Tuple[int, int] = (2048, 6144)


def resolve_dsa_block_config(cfg_map: Optional[Mapping[str, Any]] = None) -> DsaBlockConfig:
    cfg = cfg_map or {}
    return DsaBlockConfig(batch_meta.resolve_flag(cfg, "mla_split_q", default=False).value, batch_meta.resolve_flag(cfg, "mla_masked_dense_prefill", default=False).value)


class Glm53DsaKernels:
    def __init__(self, block_cfg: Optional[DsaBlockConfig] = None) -> None:
        self.block_cfg = block_cfg or DsaBlockConfig()

    def kv_append_indexer(self, cache_kv: Any, k_rows: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        from rtp_llm.tpu.worker.kernels.glm53 import coalesced_kv_append

        return coalesced_kv_append(cache_kv, k_rows, seq_lens, page_indices, cu_q_lens, dist)

    def streamindex_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        from rtp_llm.tpu.worker.kernels.glm53 import streamindex_topk

        return streamindex_topk(q, weights, cache_kv, seq_lens, page_indices, cu_q_lens, dist)

    def mla_kv_update(self, k_nope: Any, k_rope: Any, cache_nope: Any, cache_rope: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Tuple[Any, Any]:
        from rtp_llm.tpu.worker.kernels.glm53 import update_sparse_mla_kv_cache

        return update_sparse_mla_kv_cache(k_nope, k_rope, cache_nope, cache_rope, seq_lens, page_indices, cu_q_lens, dist)

    def mla_attention(self, q_nope: Any, q_rope: Any, cache_nope: Any, cache_rope: Any, topk_indices: Any, page_indices: Any, cu_q_lens: Any, dist: Any, *, sm_scale: float, k_scale: float = 1.0, seq_lens: Any = None) -> Any:
        _, _, jnp = sbind.require_worker_jax()
        from rtp_llm.tpu.worker.kernels.glm53 import sparse_ragged_paged_attention

        sq = self.block_cfg.split_q_enabled
        return mla_dsa.mla_split_q_dispatch((q_nope if sq else jnp.concatenate([q_nope, q_rope], axis=-1)), cache_nope, cache_rope, topk_indices, page_indices, cu_q_lens, dist, sm_scale=sm_scale, k_scale=k_scale, q_pe=(q_rope if sq else None), seq_lens=seq_lens, split_q_enabled=sq, masked_dense_enabled=self.block_cfg.masked_dense_enabled, masked_dense_limits=self.block_cfg.masked_dense_limits, sparse_call=sparse_ragged_paged_attention)


class Glm53KvPools:
    def __init__(self, kv_plan: Glm53KvPlan, num_blocks: Mapping[str, int], *, device: Any = None, layer_devices: Optional[Mapping[int, Any]] = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.kv_plan = kv_plan
        self.num_blocks = {TAG_MLA_KV: int(num_blocks[TAG_MLA_KV]), TAG_INDEXER_KV: int(num_blocks[TAG_INDEXER_KV])}

        def _alloc(sp: ArraySpec, nb: int, dev: Any) -> Any:
            a = jnp.zeros(sp.shape(nb), dtype=(jnp.uint32 if sp.dtype == "uint32" else jnp.uint8))
            return jax.device_put(a, dev) if dev is not None else a

        dev_of = lambda l: layer_devices[l] if (layer_devices and l in layer_devices) else device
        self.mla_nope = {l: _alloc(kv_plan.mla_kv.arrays[0], self.num_blocks[TAG_MLA_KV], dev_of(l)) for l in kv_plan.mla_kv.layer_ids}
        self.mla_rope = {l: _alloc(kv_plan.mla_kv.arrays[1], self.num_blocks[TAG_MLA_KV], dev_of(l)) for l in kv_plan.mla_kv.layer_ids}
        self.indexer_kv = {l: _alloc(kv_plan.indexer_kv.arrays[0], self.num_blocks[TAG_INDEXER_KV], dev_of(l)) for l in kv_plan.indexer_kv.layer_ids}

    def mla_pair(self, layer: int) -> Tuple[Any, Any]:
        return self.mla_nope[int(layer)], self.mla_rope[int(layer)]

    def replace_mla(self, layer: int, nope: Any, rope: Any) -> None:
        self.mla_nope[int(layer)], self.mla_rope[int(layer)] = nope, rope

    def indexer_row(self, layer: int) -> Any:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        return self.indexer_kv[int(layer)]

    def replace_indexer(self, layer: int, arr: Any) -> None:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        self.indexer_kv[int(layer)] = arr

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if not (ids := kv_pools.norm_block_indices(block_ids, "block_ids")):
            return
        _, _, jnp = sbind.require_worker_jax()
        idx, tags = jnp.asarray(ids, jnp.int32), (TAGS if tag is None else (normalize_glm53_tag(tag),))
        if TAG_MLA_KV in tags:
            for l in list(self.mla_nope):
                self.mla_nope[l], self.mla_rope[l] = self.mla_nope[l].at[idx].set(0), self.mla_rope[l].at[idx].set(0)
        if TAG_INDEXER_KV in tags:
            for l in list(self.indexer_kv):
                self.indexer_kv[l] = self.indexer_kv[l].at[idx].set(0)

    def summary(self) -> Dict[str, Any]:
        return {"num_blocks": dict(self.num_blocks), "mla_layers": sorted(self.mla_nope), "indexer_layers": sorted(self.indexer_kv)}


class Glm53TopkBuffer:
    def __init__(self, plan: Glm53TopkBufferPlan, *, device: Any = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.plan = plan
        arr = jnp.full(plan.shape(), -1, jnp.int32)
        self.array = jax.device_put(arr, device) if device is not None else arr

    def replace(self, arr: Any) -> None:
        self.array = arr
