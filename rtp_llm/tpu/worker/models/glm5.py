# -*- coding: utf-8 -*-
"""Flat GLM-5 TPU worker model (config, weights, DSA kernels, trunk JIT, runner)."""
from __future__ import annotations
import dataclasses, json, math, os
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import INPUT_CU_SEQLENS, INPUT_TOKEN_IDS
from rtp_llm.tpu.worker.modules.attention.mla_dsa import DEFAULT_MLA_PAGE_SIZE as PAGE_SIZE, DEFAULT_MLA_TOPK as TOPK, LANE_BYTES, WORD_BYTES, fold_indexer_weights, indexer_record_width, mla_sparse_topk_select, pack_indexer_k_rows, quantize_indexer_q, quantize_mla_kv
from rtp_llm.tpu.worker.modules.base.norms import layer_norm, pin_bf16, rms_norm, silu
from rtp_llm.tpu.worker.modules.base.rope import apply_rope, rope_cos_sin
from rtp_llm.tpu.worker.modules.moe.ep_moe import check_chunk_width, moe_chunk_spans, resolve_moe_chunk
from rtp_llm.tpu.worker.runtime import async_chain as achain, batch_meta as bmeta, bf16_wire as bfw, layer_compile as lcomp, pd_wire as pdw
from rtp_llm.tpu.worker.runtime.bf16_wire import DeviceHiddenHandle, f32_to_bf16_u16, materialize_hidden_states, materialize_wire_response, wire_to_jax
from rtp_llm.tpu.worker.runtime.pd_wire import arr_device as device_of_array
from rtp_llm.tpu.worker.runtime.runner_base import PendingEntry as Glm5Pending
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice as pps, remote_cache as rcache, spec_bind as sbind

__all__ = ["BIND_CARRIER_DTYPES", "BUCKET_P_CONFIG_KEY", "CARRIER_BYTES", "CONTEXT_MAX", "DEFAULT_CHIP_BYTES", "DEFAULT_TRUNK_JIT", "DeviceHiddenHandle", "DsaStepMeta", "GLM53_ONLY_KEYS", "Glm5BoundMoe", "Glm5Config", "Glm5ConfigError", "Glm5DevicePools", "Glm5Geometry", "Glm5LayerWeights", "Glm5MemoryModel", "Glm5MoeError", "Glm5MtpDraftError", "Glm5Pending", "Glm5Runner", "Glm5StageWeights", "Glm5TrunkJitConfig", "Glm5TrunkJitController", "Glm5WeightError", "HIDDEN_MODES", "HIDDEN_MODE_CONFIG_KEY", "HIDDEN_MODE_DEVICE", "HIDDEN_MODE_ENV", "HIDDEN_MODE_MATERIALIZED", "INDEXER_K_NORM_EPS", "LANE_BYTES", "MoeMeshPlan", "PAGE_SIZE", "PENDING", "PureJaxDsaKernels", "TAG_INDEXER_KV", "TAG_MLA_KV", "TOPK", "TRUNK_JIT_CONFIG_KEY", "TRUNK_JIT_ENV", "TrunkJitError", "WORD_BYTES", "bind_moe_layer_mesh", "bucket_shape", "build_dsa_kernels_for_trunk", "build_step_meta", "default_moe_gmm_fn", "device_of_array", "indexer_cache_shape", "jax_moe_gmm", "load_glm5_stage_jax", "load_inventory", "materialize_hidden_states", "materialize_wire_response", "mla_nope_shape", "mla_rope_shape", "moe_mesh_plan", "moe_sublayer_mesh", "pack_step_meta", "resolve_bucket_p", "resolve_hidden_mode", "route_tokens_mesh", "runner_factory", "step_meta_layout", "trunk_jit_config", "trunk_jit_enabled"]

CONTEXT_MAX, OOB_PAGE, TAG_MLA_KV, TAG_INDEXER_KV, _MLA_BYTES_PER_TOK, _IDX_BYTES_PER_TOK = 202752, 1 << 30, "mla_kv", "indexer_kv", 640, 256
KV_TAGS, DEFAULT_TRUNK_JIT, INDEXER_K_NORM_EPS, DEFAULT_CHIP_BYTES = (TAG_MLA_KV, TAG_INDEXER_KV), True, 1e-5, int(94.7 * (1 << 30))
TRUNK_JIT_CONFIG_KEY, TRUNK_JIT_ENV, HIDDEN_MODE_CONFIG_KEY, HIDDEN_MODE_ENV, BUCKET_P_CONFIG_KEY = "glm5_trunk_jit", "RTP_TPU_GLM5_TRUNK_JIT", "glm5_hidden_mode", "RTP_TPU_GLM5_HIDDEN_MODE", "glm5_bucket_p"
HIDDEN_MODE_DEVICE, HIDDEN_MODE_MATERIALIZED, HIDDEN_MODES, CARRIER_BYTES, BIND_CARRIER_DTYPES = "device", "materialized", ("materialized", "device"), {"bf16": 2, "f32": 4, "fp8": 1}, ("bf16", "f32")
GLM53_ONLY_KEYS = ("indexer_types", "index_topk_freq", "index_skip_topk_offset", "index_topk_pattern", "index_share_for_mtp_iteration", "mlp_layer_types", "moe_router_dtype")
_INT_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "q_lora_rank", "kv_lora_rank", "qk_head_dim", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_head_dim", "index_n_heads", "index_topk", "n_routed_experts", "n_shared_experts", "num_experts_per_tok", "moe_intermediate_size", "n_group", "topk_group", "first_k_dense_replace", "moe_layer_freq", "intermediate_size", "vocab_size", "max_position_embeddings", "num_nextn_predict_layers", "pad_token_id")
_STR_KEYS, _BOOL_KEYS, _FLT_KEYS = ("model_type", "scoring_func", "topk_method", "hidden_act"), ("indexer_rope_interleave", "rope_interleave", "norm_topk_prob", "tie_word_embeddings"), ("routed_scaling_factor", "rms_norm_eps")
_F32_L = (("ln1", "input_layernorm.weight"), ("ln2", "post_attention_layernorm.weight"), ("q_a_ln", "self_attn.q_a_layernorm.weight"), ("kv_a_ln", "self_attn.kv_a_layernorm.weight"), ("idx_k_norm_w", "self_attn.indexer.k_norm.weight"), ("idx_k_norm_b", "self_attn.indexer.k_norm.bias"))
_W2D_L = (("q_a", "self_attn.q_a_proj.weight"), ("q_b", "self_attn.q_b_proj.weight"), ("kv_a", "self_attn.kv_a_proj_with_mqa.weight"), ("o_proj", "self_attn.o_proj.weight"), ("idx_wq_b", "self_attn.indexer.wq_b.weight"))
PENDING: Tuple[Glm5Pending, ...] = (Glm5Pending("kv_wire_engine_bridge", "engine-side multi-tag KV bridge", "pending"),)
_JITTED_MOE: Dict[Any, Any] = {}
class Glm5ConfigError(ValueError): pass
class Glm5WeightError(ValueError): pass
class TrunkJitError(ValueError): pass
class Glm5MoeError(ValueError): pass
class Glm5MtpDraftError(ValueError): pass
def _req(raw: Dict[str, Any], key: str, types: Tuple[type, ...]) -> Any:
    if key not in raw or type(raw[key]) not in types: raise Glm5ConfigError(f"config.json invalid/missing key {key!r}")
    return raw[key]
def _read_cfg(model_dir: str) -> Optional[Dict[str, Any]]:
    p = os.path.join(model_dir, "config.json") if model_dir else ""
    if not p or not os.path.isfile(p): return None
    with open(p, encoding="utf-8") as f: return json.load(f)

@dataclass(frozen=True)
class Glm5Geometry:
    num_layers: int
    num_dense_layers: int
    hidden: int
    dense_inter: int
    moe_inter: int
    n_experts: int
    n_shared_experts: int
    topk: int
    vocab: int
    q_lora: int
    kv_lora: int
    n_heads: int
    nope: int
    rope: int
    v_head: int
    indexer_heads: int
    indexer_head_dim: int
    num_nextn_predict_layers: int
    routed_scaling_factor: float
    rope_theta: float
    rms_norm_eps: float
@dataclass(frozen=True)
class Glm5Config:
    architectures: Tuple[str, ...]
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_head_dim: int
    index_n_heads: int
    index_topk: int
    indexer_rope_interleave: bool
    rope_interleave: bool
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    scoring_func: str
    topk_method: str
    norm_topk_prob: bool
    routed_scaling_factor: float
    n_group: int
    topk_group: int
    first_k_dense_replace: int
    moe_layer_freq: int
    intermediate_size: int
    hidden_act: str
    rms_norm_eps: float
    vocab_size: int
    tie_word_embeddings: bool
    dtype: str
    max_position_embeddings: int
    num_nextn_predict_layers: int
    rope_theta: float
    eos_token_id: Tuple[int, ...]
    pad_token_id: int
    glm53_only_keys_present: Tuple[str, ...] = field(default=())
    extra_keys: Tuple[str, ...] = field(default=())
    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Glm5Config":
        if type(raw) not in (dict, MappingProxyType): raise Glm5ConfigError(f"config.json top level must be dict, got {type(raw).__name__}")
        rp = raw["rope_parameters"] if "rope_parameters" in raw else None
        theta = float(rp["rope_theta"]) if (type(rp) in (dict, MappingProxyType) and "rope_theta" in rp) else (float(raw["rope_theta"]) if "rope_theta" in raw else None)
        if theta is None: raise Glm5ConfigError("config.json missing rope_theta")
        dt_raw = (raw["dtype"] if "dtype" in raw else None) or (raw["torch_dtype"] if "torch_dtype" in raw else None) or ""
        cfg = cls(**{k: _req(raw, k, (int,)) for k in _INT_KEYS}, **{k: _req(raw, k, (str,)) for k in _STR_KEYS}, **{k: _req(raw, k, (bool,)) for k in _BOOL_KEYS}, **{k: float(_req(raw, k, (int, float))) for k in _FLT_KEYS}, architectures=tuple(_req(raw, "architectures", (list,))), dtype=str(dt_raw), rope_theta=theta, eos_token_id=tuple(_req(raw, "eos_token_id", (list,))), glm53_only_keys_present=tuple(sorted(set(raw) & set(GLM53_ONLY_KEYS))), extra_keys=tuple(sorted(set(raw) - set(cls.__dataclass_fields__) - {"rope_parameters", "auto_map", "torch_dtype"} - set(GLM53_ONLY_KEYS))))
        cfg.validate()
        return cfg
    @classmethod
    def from_checkpoint(cls, model_dir: str) -> "Glm5Config":
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f: return cls.from_dict(json.load(f))
    moe_layers = property(lambda s: tuple(i for i in range(s.num_hidden_layers) if i >= s.first_k_dense_replace and i % s.moe_layer_freq == 0))
    dense_layers = property(lambda s: tuple(i for i in range(s.num_hidden_layers) if i not in set(s.moe_layers)))
    full_indexer_layers = property(lambda s: tuple(range(s.num_hidden_layers)))
    mtp_layer_count = property(lambda s: int(s.num_nextn_predict_layers))
    def to_family_geometry(self) -> Glm5Geometry: return Glm5Geometry(self.num_hidden_layers, self.first_k_dense_replace, self.hidden_size, self.intermediate_size, self.moe_intermediate_size, self.n_routed_experts, self.n_shared_experts, self.num_experts_per_tok, self.vocab_size, self.q_lora_rank, self.kv_lora_rank, self.num_attention_heads, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim, self.index_n_heads, self.index_head_dim, self.num_nextn_predict_layers, self.routed_scaling_factor, self.rope_theta, self.rms_norm_eps)
    def validate(self) -> None:
        for ok, msg in ((not self.glm53_only_keys_present, f"contains GLM-5.3 keys {self.glm53_only_keys_present}"), ("GlmMoeDsaForCausalLM" in self.architectures and self.model_type == "glm_moe_dsa", "invalid GLM-5 arch/type"), (self.dtype == "bfloat16" and not self.tie_word_embeddings and self.hidden_act == "silu", "requires bfloat16/untied/silu"), (self.qk_head_dim == self.qk_nope_head_dim + self.qk_rope_head_dim and self.head_dim == self.qk_rope_head_dim, "invalid head_dim/qk_head_dim"), (self.rope_interleave and self.indexer_rope_interleave and self.scoring_func == "sigmoid" and self.topk_method == "noaux_tc", "invalid rope/router config"), (0 <= self.first_k_dense_replace <= self.num_hidden_layers and self.moe_layer_freq == 1 and self.num_nextn_predict_layers in (0, 1), "invalid layer/mtp layout")):
            if not ok: raise Glm5ConfigError(msg)
    def summary(self) -> Dict[str, Any]: return {"architectures": list(self.architectures), "model_type": self.model_type, "hidden_size": self.hidden_size, "num_hidden_layers": self.num_hidden_layers, "dense_layers": list(self.dense_layers), "moe_layers": list(self.moe_layers), "full_indexer_layers": list(self.full_indexer_layers), "shared_indexer_layers": [], "mtp_layer_count": self.mtp_layer_count, "mla_geometry": {"q_lora_rank": self.q_lora_rank, "kv_lora_rank": self.kv_lora_rank, "qk_head_dim": self.qk_head_dim, "qk_nope_head_dim": self.qk_nope_head_dim, "qk_rope_head_dim": self.qk_rope_head_dim, "v_head_dim": self.v_head_dim}, "indexer_geometry": {"n_heads": self.index_n_heads, "head_dim": self.index_head_dim, "topk": self.index_topk}, "moe": {"n_routed_experts": self.n_routed_experts, "num_experts_per_tok": self.num_experts_per_tok, "n_shared_experts": self.n_shared_experts, "moe_intermediate_size": self.moe_intermediate_size, "routed_scaling_factor": self.routed_scaling_factor, "norm_topk_prob": self.norm_topk_prob}, "vocab_size": self.vocab_size, "dtype": self.dtype, "max_position_embeddings": self.max_position_embeddings, "rope_theta": self.rope_theta, "head_dim_vestigial": self.head_dim, "glm53_only_keys_absent": list(GLM53_ONLY_KEYS), "extra_keys": list(self.extra_keys)}

class Glm5MemoryModel:
    def __init__(self, cfg: Glm5Config, mtp_enabled: bool = False, stage_layers: Optional[int] = None) -> None: self.cfg, self.mtp_enabled, self._rows = cfg, bool(mtp_enabled), (int(cfg.num_hidden_layers) if stage_layers is None else int(stage_layers)) + (1 if (bool(mtp_enabled) and cfg.mtp_layer_count) else 0)
    def mla_rows(self) -> int: return self._rows
    def indexer_rows(self) -> int: return self._rows
    def block_bytes(self, tag: str) -> int:
        if tag in KV_TAGS: return PAGE_SIZE * (_MLA_BYTES_PER_TOK if tag == TAG_MLA_KV else _IDX_BYTES_PER_TOK)
        raise ValueError(f"unknown GLM-5 KV tag {tag!r}")
    def summary(self) -> Dict[str, Any]:
        mt, it = self._rows * _MLA_BYTES_PER_TOK, self._rows * _IDX_BYTES_PER_TOK
        return {"page_size": PAGE_SIZE, "topk": TOPK, "mla_rows": self._rows, "indexer_rows": self._rows, "mla_bytes_per_token": mt, "indexer_bytes_per_token": it, "bytes_per_token": mt + it, "block_bytes": {t: self.block_bytes(t) for t in KV_TAGS}, "at_max_context": {"context_tokens": CONTEXT_MAX, "kv_gib_per_seq": round((mt + it) * CONTEXT_MAX / (1 << 30), 3)}}

def mla_nope_shape(num_pages: int, page_size: int = PAGE_SIZE) -> Tuple[int, int, int]: return (int(num_pages), int(page_size), LANE_BYTES)
def mla_rope_shape(num_pages: int, page_size: int = PAGE_SIZE) -> Tuple[int, int, int]: return (int(num_pages), int(page_size) // WORD_BYTES, LANE_BYTES)
def indexer_cache_shape(num_pages: int, page_size: int = PAGE_SIZE, head_dim: int = 128) -> Tuple[int, int, int, int]: return (int(num_pages), int(page_size) // WORD_BYTES, WORD_BYTES, indexer_record_width(head_dim))
@dataclass(frozen=True)
class DsaStepMeta:
    kv_lens: Tuple[int, ...]
    q_lens: Tuple[int, ...]
    cu_q_lens: Tuple[int, ...]
    block_tables: Tuple[Tuple[int, ...], ...]
    distribution: Tuple[int, int, int]
    total_tokens: int
    num_seqs: int
    pages_per_seq: int
def build_step_meta(kv_lens: Sequence[int], q_lens: Sequence[int], cu_q_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_blocks: Mapping[str, int]) -> DsaStepMeta:
    ns, qt, kvt, cut, lim, pps_m = len(kv_lens), tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens), tuple(int(x) for x in cu_q_lens), int(num_blocks[TAG_MLA_KV]), max((len(r) for r in block_tables), default=1)
    tables = tuple(tuple(int(b) for b in r) + (OOB_PAGE,) * (pps_m - len(r)) for r in block_tables)
    if any(b != OOB_PAGE and not 0 <= b < lim for r in tables for b in r): raise ValueError(f"block id out of range [0, {lim})")
    return DsaStepMeta(kvt, qt, cut, tables, (sum(1 for q in qt if q == 1), ns, ns), int(cut[-1]), ns, max(1, pps_m))
def resolve_bucket_p(raw: Any, max_pages: int) -> Optional[int]:
    if raw in (None, "max"): return None if raw is None else max(1, int(max_pages))
    raise ValueError(f"bucket_p must be 'max' or None, got {raw!r}")
def bucket_shape(total_tokens: int, num_seqs: int, pages_per_seq: int, *, p_pin: Optional[int] = None) -> Tuple[int, int, int]:
    p2 = lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length()
    return (p2(total_tokens), p2(num_seqs), int(p_pin) if p_pin is not None else p2(pages_per_seq))
def step_meta_layout(t_b: int, s_b: int, p_b: int) -> Tuple[int, int, int, int, int, int, int]:
    o1, o2, o3, o4, o5 = t_b, 2 * t_b, 2 * t_b + s_b + 1, 2 * t_b + 2 * s_b + 1, 2 * t_b + 2 * s_b + 1 + s_b * p_b
    return 0, o1, o2, o3, o4, o5, o5 + 3
def pack_step_meta(t_b: int, s_b: int, p_b: int, step: DsaStepMeta, token_ids: Sequence[int], positions: Sequence[int]) -> Any:
    import numpy as np
    o0, o1, o2, o3, o4, o5, total = step_meta_layout(t_b, s_b, p_b)
    buf, nt, ns, pi = np.zeros((total,), np.int32), step.total_tokens, step.num_seqs, np.full((s_b, p_b), OOB_PAGE, np.int32)
    buf[o0 : o0 + nt], buf[o1 : o1 + nt], buf[o2 : o2 + ns + 1], buf[o2 + ns + 1 : o3], buf[o3 : o3 + ns] = np.asarray(token_ids[:nt], np.int32), np.asarray(positions[:nt], np.int32), np.asarray(step.cu_q_lens, np.int32), int(step.cu_q_lens[-1]), np.asarray(step.kv_lens, np.int32)
    for i, row in enumerate(step.block_tables):
        take = min(len(row), p_b)
        pi[i, :take] = np.asarray(row[:take], np.int32)
    buf[o4:o5], buf[o5 : o5 + 3] = pi.reshape(-1), np.asarray(step.distribution, np.int32)
    return buf
def load_inventory(model_dir: str) -> Dict[str, Any]:
    inv = sbind.load_inventory(model_dir, indexed=True, error=Glm5WeightError)
    return {"tensors": inv.tensors, "shards": inv.shards, "index_names": tuple(sorted(inv.tensors)), "extra": ()}

class Glm5LayerWeights(NamedTuple):
    ln1: Any
    ln2: Any
    q_a_ln: Any
    kv_a_ln: Any
    idx_k_norm_w: Any
    idx_k_norm_b: Any
    q_a: Any
    q_b: Any
    kv_a: Any
    o_proj: Any
    idx_wq_b: Any
    w_uk_t: Any
    w_uv: Any
    idx_wk: Any
    mlp_gate: Any = None
    mlp_up: Any = None
    mlp_down: Any = None
    gate: Any = None
    bias: Any = None
    shared_gate: Any = None
    shared_up: Any = None
    shared_down: Any = None
    w13: Any = None
    w13_scale: Any = None
    w2: Any = None
    w2_scale: Any = None


@dataclass(frozen=True)
class Glm5StageWeights:
    embed: Any
    final_norm: Any
    scan_mode: bool
    primary_device: Any
    layer_devices: Dict[int, Any]
    dense_layers: Tuple[int, ...]
    moe_layers: Tuple[int, ...]
    moe_dtype: str
    per_layer: Dict[int, Glm5LayerWeights]
    loaded_layers: Tuple[int, ...]


@dataclass(frozen=True)
class Glm5TrunkJitConfig:
    parity: bool = True
    k_scale: float = 1.0
    k_scale_policy: str = "static"
    hidden_mode: Optional[str] = None
    bucket_p: Optional[str] = None
    moe_chunk: Optional[int] = None
    moe_dtype: str = "bf16"
    kernel_backend: Optional[str] = None


@dataclass(frozen=True)
class Glm5BoundMoe:
    w13: Any
    w2: Any
    w13_scale: Any
    w2_scale: Any
    gate: Any
    bias: Any
    shared_gate: Any
    shared_up: Any
    shared_down: Any
    activation: str = "silu"
    n_experts: int = 0
    dtype: str = "bf16"
    device: Any = None


def load_glm5_stage_jax(cfg: Glm5Config, cfg_map: Mapping[str, Any], stage: pps.StageSelection, devices: Sequence[Any]) -> Glm5StageWeights:
    import numpy as np
    jax, _, jnp = sbind.require_worker_jax()
    mid = str(cfg_map["model_id"]) if "model_id" in cfg_map else "glm5"
    qc = cfg_map["quantization_config"] if "quantization_config" in cfg_map else None
    src, dev0, g, bsize = rcache.TensorSource.from_config(cfg_map, model_id=mid), devices[0], cfg.to_family_geometry(), (128, 128)
    mp_cfg = str(cfg_map["model_path"]) if "model_path" in cfg_map else ""
    if type(qc) not in (dict, MappingProxyType) and (cd := _read_cfg(mp_cfg)) is not None: qc = cd["quantization_config"] if "quantization_config" in cd else None
    if type(qc) in (dict, MappingProxyType) and "weight_block_size" in qc and type(qc["weight_block_size"]) in (list, tuple): bsize = (int(qc["weight_block_size"][0]), int(qc["weight_block_size"][1]))
    f32 = lambda b, n, d: sbind.bf16_u16_to_jax(b[n], d).astype(jnp.float32) if src.tensor_spec(n).dtype == "BF16" else jax.device_put(np.asarray(b[n], np.float32), d)
    def _w2d(buf: Mapping[str, Any], wn: str, dev: Any, *, keep_fp8: bool = False) -> Any:
        dt, raw = src.tensor_spec(wn).dtype, buf[wn]
        if dt == "F8_E4M3":
            sn = f"{wn[:-7]}.weight_scale_inv" if f"{wn[:-7]}.weight_scale_inv" in buf else f"{wn[:-7]}.scale"
            return sbind.fp8_e4m3_to_jax_and_scale(raw, buf[sn], dev) if keep_fp8 else sbind.blockwise_dequant_fp8_to_bf16_jax(raw, buf[sn], bsize, dev, out_dtype="bfloat16")
        return sbind.bf16_u16_to_jax(raw, dev) if dt == "BF16" else jax.device_put(np.asarray(raw, np.float32), dev).astype(jnp.bfloat16)
    tbuf = dict(src.iter_tensors((["model.embed_tokens.weight"] if stage.is_first_stage else []) + (["model.norm.weight"] if stage.is_last_stage else []), allow_lru=False))
    embed_dev, fnorm_dev = (sbind.bf16_u16_to_jax(tbuf["model.embed_tokens.weight"], dev0) if stage.is_first_stage else None), (f32(tbuf, "model.norm.weight", dev0) if stage.is_last_stage else None)
    del tbuf
    moe_set, layer_devs, per_layer, dense_ids, moe_ids, eff_dt, all_k = set(cfg.moe_layers), {}, {}, [], [], str(cfg_map["glm5_moe_dtype"] if "glm5_moe_dtype" in cfg_map else "bf16"), src.keys()
    for lyr, buf in rcache.iter_layer_buffers(src, [(l, [k for k in all_k if k.startswith(f"model.layers.{l}.")]) for l in stage.loaded_layers()], allow_lru=False):
        dev = pps.stage_layer_device(lyr, stage.layer_start, devices)
        layer_devs[lyr] = dev
        lp = f"model.layers.{lyr}"
        with jax.default_device(dev):
            kvb = _w2d(buf, f"{lp}.self_attn.kv_b_proj.weight", dev).reshape(int(g.n_heads), int(g.nope) + int(g.v_head), int(g.kv_lora))
            idx_wk = _w2d(buf, f"{lp}.self_attn.indexers_proj.weight", dev) if f"{lp}.self_attn.indexers_proj.weight" in buf else jnp.concatenate([_w2d(buf, f"{lp}.self_attn.indexer.wk.weight", dev), _w2d(buf, f"{lp}.self_attn.indexer.weights_proj.weight", dev)], axis=0)
            f32_m = {k: f32(buf, f"{lp}.{s}", dev) for k, s in _F32_L}
            w2d_m = {k: _w2d(buf, f"{lp}.{s}", dev, keep_fp8=True) for k, s in _W2D_L}
            w_uk_t, w_uv = kvb[:, : int(g.nope), :], jnp.transpose(kvb[:, int(g.nope) :, :], (0, 2, 1))
            if lyr not in moe_set:
                dense_ids.append(lyr)
                lw = Glm5LayerWeights(
                    ln1=f32_m["ln1"], ln2=f32_m["ln2"], q_a_ln=f32_m["q_a_ln"], kv_a_ln=f32_m["kv_a_ln"],
                    idx_k_norm_w=f32_m["idx_k_norm_w"], idx_k_norm_b=f32_m["idx_k_norm_b"],
                    q_a=w2d_m["q_a"], q_b=w2d_m["q_b"], kv_a=w2d_m["kv_a"], o_proj=w2d_m["o_proj"],
                    idx_wq_b=w2d_m["idx_wq_b"], w_uk_t=w_uk_t, w_uv=w_uv, idx_wk=idx_wk,
                    mlp_gate=_w2d(buf, f"{lp}.mlp.gate_proj.weight", dev, keep_fp8=True),
                    mlp_up=_w2d(buf, f"{lp}.mlp.up_proj.weight", dev, keep_fp8=True),
                    mlp_down=_w2d(buf, f"{lp}.mlp.down_proj.weight", dev, keep_fp8=True),
                )
            else:
                moe_ids.append(lyr)
                epfx = f"{lp}.mlp.experts"
                g0, d0 = f"{epfx}.0.gate_proj.weight", f"{epfx}.0.down_proj.weight"
                wdt, idim, hdim, ne = src.tensor_spec(g0).dtype, int(buf[g0].shape[0]), int(buf[g0].shape[1]), cfg.n_routed_experts
                if wdt == "F8_E4M3":
                    ssuf = ".weight_scale_inv" if (g0[:-7] + ".weight_scale_inv") in buf else ".scale"
                    si, hb, dr, dc = *buf[g0[:-7] + ssuf].shape, *buf[d0[:-7] + ssuf].shape
                    sf, ps = (lambda a: bfw.bf16_u16_to_f32(a) if np.asarray(a).dtype == np.uint16 else np.asarray(a, np.float32)), ([], [], [], [])
                    for e0 in range(0, ne, min(ne, 64)):
                        e1 = min(ne, e0 + 64)
                        m = e1 - e0
                        w13c, s13c, w2c, s2c = np.empty((m, 2 * idim, hdim), np.uint8), np.empty((m, 2 * si, hb), np.float32), np.empty((m, hdim, idim), np.uint8), np.empty((m, dr, dc), np.float32)
                        for j, e in enumerate(range(e0, e1)):
                            gn, un, dn = f"{epfx}.{e}.gate_proj.weight", f"{epfx}.{e}.up_proj.weight", f"{epfx}.{e}.down_proj.weight"
                            w13c[j, :idim], w13c[j, idim:], s13c[j, :si], s13c[j, si:], w2c[j], s2c[j] = buf.pop(gn), buf.pop(un), sf(buf.pop(gn[:-7] + ssuf)), sf(buf.pop(un[:-7] + ssuf)), buf.pop(dn), sf(buf.pop(dn[:-7] + ssuf))
                        for lst, v in zip(ps, (*sbind.fp8_e4m3_to_jax_and_scale(w13c, s13c, dev, transpose_last2=True), *sbind.fp8_e4m3_to_jax_and_scale(w2c, s2c, dev, transpose_last2=True))): lst.append(v)
                    cat = lambda xs: xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=0)
                    w13_v, w13_s, w2_v, w2_s = cat(ps[0]), cat(ps[1]), cat(ps[2]), cat(ps[3])
                    eff_dt = "fp8"
                else:
                    w13h, w2h, u16 = np.empty((ne, hdim, 2 * idim), np.uint16), np.empty((ne, idim, hdim), np.uint16), (lambda a: a.T if wdt == "BF16" else f32_to_bf16_u16(a.T))
                    for e in range(ne): w13h[e, :, :idim], w13h[e, :, idim:], w2h[e] = u16(buf[f"{epfx}.{e}.gate_proj.weight"]), u16(buf[f"{epfx}.{e}.up_proj.weight"]), u16(buf[f"{epfx}.{e}.down_proj.weight"])
                    w13_v, w13_s, w2_v, w2_s = sbind.bf16_u16_to_jax(w13h, dev), None, sbind.bf16_u16_to_jax(w2h, dev), None
                    eff_dt = "bf16"
                lw = Glm5LayerWeights(
                    ln1=f32_m["ln1"], ln2=f32_m["ln2"], q_a_ln=f32_m["q_a_ln"], kv_a_ln=f32_m["kv_a_ln"],
                    idx_k_norm_w=f32_m["idx_k_norm_w"], idx_k_norm_b=f32_m["idx_k_norm_b"],
                    q_a=w2d_m["q_a"], q_b=w2d_m["q_b"], kv_a=w2d_m["kv_a"], o_proj=w2d_m["o_proj"],
                    idx_wq_b=w2d_m["idx_wq_b"], w_uk_t=w_uk_t, w_uv=w_uv, idx_wk=idx_wk,
                    gate=f32(buf, f"{lp}.mlp.gate.weight", dev),
                    bias=f32(buf, f"{lp}.mlp.gate.e_score_correction_bias", dev),
                    shared_gate=_w2d(buf, f"{lp}.mlp.shared_experts.gate_proj.weight", dev, keep_fp8=True),
                    shared_up=_w2d(buf, f"{lp}.mlp.shared_experts.up_proj.weight", dev, keep_fp8=True),
                    shared_down=_w2d(buf, f"{lp}.mlp.shared_experts.down_proj.weight", dev, keep_fp8=True),
                    w13=w13_v, w13_scale=w13_s, w2=w2_v, w2_scale=w2_s,
                )
        per_layer[lyr] = lw
        del buf
    return Glm5StageWeights(embed=embed_dev, final_norm=fnorm_dev, scan_mode=False, primary_device=dev0, layer_devices=layer_devs, dense_layers=tuple(dense_ids), moe_layers=tuple(moe_ids), moe_dtype=eff_dt, per_layer=per_layer, loaded_layers=tuple(stage.loaded_layers()))

def trunk_jit_enabled(cfg_map: Optional[Mapping[str, Any]] = None, *, flag: Optional[bool] = None) -> bool:
    for lbl, v in (("trunk_jit flag", flag), *((k, cfg_map[k] if (cfg_map is not None and k in cfg_map) else None) for k in (TRUNK_JIT_CONFIG_KEY, "jax_trunk"))):
        if v is not None:
            if type(v) is not bool: raise ValueError(f"{lbl} must be bool, got {v!r}")
            return v
    if not (raw := (os.environ[TRUNK_JIT_ENV] if TRUNK_JIT_ENV in os.environ else None)) or not raw.strip(): return DEFAULT_TRUNK_JIT
    if (tok := raw.strip().lower()) in ("1", "true", "yes", "on", "0", "false", "no", "off"): return tok in ("1", "true", "yes", "on")
    raise ValueError(f"{TRUNK_JIT_ENV} invalid bool token: {raw!r}")
def resolve_hidden_mode(cfg_map: Optional[Mapping[str, Any]] = None, *, mode: Optional[str] = None) -> Optional[str]:
    raw: Any = mode if mode is not None else (next((cfg_map[k] for k in (HIDDEN_MODE_CONFIG_KEY, "jax_trunk_hidden_mode") if k in cfg_map and cfg_map[k] is not None), None) if cfg_map is not None else None)
    if raw is None and (er := (os.environ[HIDDEN_MODE_ENV] if HIDDEN_MODE_ENV in os.environ else None)) and er.strip(): raw = er.strip()
    if raw is None: return None
    if type(raw) is str and raw in HIDDEN_MODES: return HIDDEN_MODE_DEVICE if raw == HIDDEN_MODE_DEVICE else None
    raise ValueError(f"{HIDDEN_MODE_CONFIG_KEY} must be in {list(HIDDEN_MODES)}, got {raw!r}")
def trunk_jit_config(cfg_map: Optional[Mapping[str, Any]] = None, *, flag: Optional[bool] = None, hidden_mode: Optional[str] = None, k_scale: Optional[float] = None, k_scale_policy: Optional[str] = None) -> Optional[Glm5TrunkJitConfig]:
    cm: Mapping[str, Any] = cfg_map or {}
    if not trunk_jit_enabled(cm, flag=flag): return None
    rk = (cm["k_scale"] if "k_scale" in cm else 1.0) if k_scale is None else k_scale
    p_raw = k_scale_policy if k_scale_policy is not None else (cm["k_scale_policy"] if "k_scale_policy" in cm else None)
    pol = "static" if p_raw is None else str(p_raw)
    bp = cm[BUCKET_P_CONFIG_KEY] if BUCKET_P_CONFIG_KEY in cm else (cm["jax_trunk_bucket_p"] if "jax_trunk_bucket_p" in cm else None)
    dt = str(cm["glm5_moe_dtype"] if "glm5_moe_dtype" in cm else "bf16")
    if type(rk) not in (int, float) or not (math.isfinite(float(rk)) and float(rk) > 0.0) or pol != "static" or (bp is not None and bp != "max") or dt not in CARRIER_BYTES: raise ValueError(f"invalid trunk_jit_config: k_scale={rk!r}, k_scale_policy={pol!r} (must be 'static'), bucket_p={bp!r}, dtype={dt!r}")
    par = bool(cm["jax_trunk_parity"] if "jax_trunk_parity" in cm else True)
    kb = cm["glm5_kernel_backend"] if "glm5_kernel_backend" in cm else None
    return Glm5TrunkJitConfig(parity=par, k_scale=float(rk), k_scale_policy="static", hidden_mode=resolve_hidden_mode(cm, mode=hidden_mode), bucket_p=bp, moe_chunk=resolve_moe_chunk(cm), moe_dtype=dt, kernel_backend=kb)

@dataclass(frozen=True)
class MoeMeshPlan:
    layers: Tuple[int, ...]
    num_devices: int
    dtype: str
    chip_bytes: int
    expert_bytes_per_layer: int
    leaf_bytes_per_layer: int
    def per_device_layers(self) -> List[List[int]]:
        out: List[List[int]] = [[] for _ in range(self.num_devices)]
        for lyr in self.layers: out[int(lyr) % self.num_devices].append(int(lyr))
        return out
    def per_device_bytes(self) -> List[int]: return [len(ls) * (self.expert_bytes_per_layer + self.leaf_bytes_per_layer) for ls in self.per_device_layers()]
    def summary(self) -> Dict[str, Any]: return {"layers": list(self.layers), "num_devices": self.num_devices, "dtype": self.dtype, "chip_bytes": self.chip_bytes, "expert_bytes_per_layer": self.expert_bytes_per_layer, "leaf_bytes_per_layer": self.leaf_bytes_per_layer, "per_device_layers": self.per_device_layers(), "per_device_gib": [round(b / (1 << 30), 2) for b in self.per_device_bytes()]}
def moe_mesh_plan(cfg: Glm5Config, num_devices: int, *, dtype: str = "bf16", chip_bytes: int = DEFAULT_CHIP_BYTES, layers: Optional[Sequence[int]] = None) -> MoeMeshPlan:
    if type(num_devices) is not int or num_devices < 1 or dtype not in CARRIER_BYTES or type(chip_bytes) is not int or chip_bytes <= 0: raise Glm5MoeError(f"invalid moe_mesh_plan args: devices={num_devices!r} dtype={dtype!r} chip_bytes={chip_bytes!r}")
    e, i, h, ns = int(cfg.n_routed_experts), int(cfg.moe_intermediate_size), int(cfg.hidden_size), int(cfg.n_shared_experts)
    plan = MoeMeshPlan(tuple(cfg.moe_layers) if layers is None else tuple(int(l) for l in layers), num_devices, dtype, chip_bytes, e * (h * 2 * i + i * h) * CARRIER_BYTES[dtype], e * h * 4 + e * 4 + 3 * ns * i * h * 4)
    if over := [(d, b) for d, b in enumerate(plan.per_device_bytes()) if b > chip_bytes]: raise Glm5MoeError(f"mesh capacity exceeded: {over} > {chip_bytes}")
    return plan
def bind_moe_layer_mesh(mlp: Dict[str, Any], device: Any, *, dtype: str = "bf16", experts: Optional[Any] = None) -> Glm5BoundMoe:
    import numpy as np
    if dtype not in BIND_CARRIER_DTYPES or any(k not in mlp for k in ("experts", "gate", "e_score_correction_bias", "shared_gate", "shared_up", "shared_down")): raise Glm5MoeError(f"invalid bind_moe_layer_mesh dtype={dtype!r} or missing mlp keys")
    jax, lax, jnp = sbind.require_worker_jax()
    st, car, put = (mlp["experts"] if experts is None else experts), (jnp.bfloat16 if dtype == "bf16" else jnp.float32), (lambda x: jax.device_put(np.asarray(x, np.float32), device))
    u13 = st.w13_u16 if st.w13_u16 is not None else np.stack([st.expert_w13_u16(e) for e in range(st.num_experts)])
    u2 = st.w2_u16 if st.w2_u16 is not None else np.stack([st.expert_w2_u16(e) for e in range(st.num_experts)])
    return Glm5BoundMoe(
        w13=jnp.transpose(lax.bitcast_convert_type(jax.device_put(u13, device), jnp.bfloat16), (0, 2, 1)).astype(car),
        w2=jnp.transpose(lax.bitcast_convert_type(jax.device_put(u2, device), jnp.bfloat16), (0, 2, 1)).astype(car),
        w13_scale=None, w2_scale=None, activation="silu", n_experts=int(st.num_experts), dtype=dtype, device=device,
        gate=put(mlp["gate"]), bias=put(mlp["e_score_correction_bias"]),
        shared_gate=put(mlp["shared_gate"]), shared_up=put(mlp["shared_up"]), shared_down=put(mlp["shared_down"]),
    )

def _gemm(x: Any, w: Any, *, parity: bool) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    wf = sbind.blockwise_dequant_fp8_to_bf16_jax(w[0], w[1], (128, 128), out_dtype="float32") if type(w) is tuple else jnp.asarray(w, jnp.float32)
    return pin_bf16(jnp.matmul(jnp.asarray(x, jnp.float32), jnp.transpose(wf), precision=lax.Precision.HIGHEST), parity, jnp=jnp, lax=lax)
def route_tokens_mesh(x: Any, gate: Any, bias: Any, geometry: Any) -> Tuple[Any, Any]:
    jax, lax, jnp = sbind.require_worker_jax()
    sc = jax.nn.sigmoid(jnp.matmul(jnp.asarray(x, jnp.float32), jnp.transpose(jnp.asarray(gate, jnp.float32)), precision=lax.Precision.HIGHEST))
    ids = jnp.argsort(-(sc + jnp.asarray(bias, jnp.float32)[None, :]), axis=-1, stable=True)[:, : int(geometry.topk)].astype(jnp.int32)
    w = jnp.take_along_axis(sc, ids, axis=-1)
    return ids, w / jnp.clip(w.sum(axis=-1, keepdims=True), jnp.float32(1e-20), None) * jnp.float32(float(geometry.routed_scaling_factor))
def jax_moe_gmm(lhs: Any, w13: Any, w2: Any, s13: Any, s2: Any, tw: Any, tids: Any, *, topk: int = 8, activation: str = "silu", num_experts: Optional[int] = None) -> Any:
    del topk, activation
    jax, lax, jnp = sbind.require_worker_jax()
    x, ids, wts, ne, inter = jnp.asarray(lhs, jnp.float32), jnp.asarray(tids, jnp.int32), jnp.asarray(tw, jnp.float32), int(w13.shape[0] if num_experts is None else num_experts), int(w13.shape[2]) // 2
    def _body(e: Any, acc: Any) -> Any:
        mk = ids == e
        def _hit(_: None) -> Any:
            e13 = w13[e].astype(jnp.float32) if s13 is None else jnp.concatenate([sbind.blockwise_dequant_fp8_to_bf16_jax(w13[e, :, :inter], s13[e, :, : int(s13.shape[2]) // 2], (128, 128), out_dtype="float32"), sbind.blockwise_dequant_fp8_to_bf16_jax(w13[e, :, inter:], s13[e, :, int(s13.shape[2]) // 2 :], (128, 128), out_dtype="float32")], axis=-1)
            y = jnp.matmul(x, e13, precision=lax.Precision.HIGHEST)
            g_p, u_p = y[:, :inter], y[:, inter:]
            return acc + jnp.matmul(g_p * jax.nn.sigmoid(g_p) * u_p, w2[e].astype(jnp.float32) if s2 is None else sbind.blockwise_dequant_fp8_to_bf16_jax(w2[e], s2[e], (128, 128), out_dtype="float32"), precision=lax.Precision.HIGHEST) * jnp.sum(jnp.where(mk, wts, jnp.float32(0.0)), axis=-1)[:, None]
        return lax.cond(jnp.any(mk), _hit, lambda _: acc, None)
    return lax.fori_loop(0, ne, _body, jnp.zeros_like(x))
def default_moe_gmm_fn() -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    if jax.default_backend() != "tpu": return jax_moe_gmm
    from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
    exp = lambda s, w: jnp.repeat(s, 128, axis=-1)[:, :, : int(w.shape[-1])] if (s is not None and s.ndim == 3 and int(s.shape[-1]) != int(w.shape[-1])) else s
    return lambda lhs, w13, w2, s13, s2, tw, tids, *, topk=8, activation="silu", num_experts=None: fused_moe_gmm(lhs, w13, w2, exp(s13, w13), exp(s2, w2), tw, tids, topk=topk, activation=activation, num_experts=num_experts)
def _moe_core(h: Any, w13: Any, w2: Any, s13: Any, s2: Any, gw: Any, bw: Any, sg: Any, su: Any, sd: Any, ids: Any, wts: Any, *, g: Any, dtype: str, act: str, ne: int, gmm: Any, parity: bool, chunk: Optional[int]) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    if ids is None or wts is None: ids, wts = route_tokens_mesh(h, gw, bw, g)
    hg, T, pb = (h if dtype == "f32" else h.astype(jnp.bfloat16)), int(h.shape[0]), (lambda a: pin_bf16(a, parity, jnp=jnp, lax=lax))
    call = lambda lo, hi: gmm(hg[lo:hi], w13, w2, s13, s2, wts[lo:hi], ids[lo:hi], topk=int(g.topk), activation=act, num_experts=ne)
    routed = call(0, T) if (chunk is None or T <= chunk) else jnp.concatenate([call(lo, hi) for lo, hi in moe_chunk_spans(T, chunk)], axis=0)
    return pb(pb(jnp.asarray(routed, jnp.float32)) + _gemm(pb(silu(_gemm(h, sg, parity=parity), pin=parity, jnp=jnp, lax=lax) * _gemm(h, su, parity=parity)), sd, parity=parity)), wts, ids
def moe_sublayer_mesh(h: Any, mlp: Optional[Dict[str, Any]], bound: Glm5BoundMoe, geometry: Any, *, topk_ids: Any = None, topk_weights: Any = None, gmm_fn: Any = None, parity: bool = True, moe_chunk: Optional[int] = None) -> Any:
    del mlp
    moe_chunk = None if moe_chunk is None else check_chunk_width(moe_chunk, "moe_chunk")
    jax, _, jnp = sbind.require_worker_jax()
    dev, dt, act, ne = bound.device, str(bound.dtype), str(bound.activation), int(bound.n_experts)
    place = lambda x, jdt: None if x is None else (jnp.asarray(x, jdt) if (jax.core.Tracer in type(x).__mro__ or dev is None or device_of_array(jnp.asarray(x, jdt)) == dev) else jax.device_put(jnp.asarray(x, jdt), dev))
    args, eff = (place(h, jnp.float32), bound.w13, bound.w2, bound.w13_scale, bound.w2_scale, bound.gate, bound.bias, bound.shared_gate, bound.shared_up, bound.shared_down, place(topk_ids, jnp.int32), place(topk_weights, jnp.float32)), (default_moe_gmm_fn() if gmm_fn is None else gmm_fn)
    if jax.core.Tracer not in type(args[0]).__mro__ and gmm_fn is None:
        key = (dt, act, int(geometry.topk), ne, float(geometry.routed_scaling_factor), bool(parity), moe_chunk, args[10] is not None)
        if key not in _JITTED_MOE:
            _JITTED_MOE[key] = jax.jit(lambda *a: _moe_core(*a, g=geometry, dtype=dt, act=act, ne=ne, gmm=eff, parity=parity, chunk=moe_chunk))
        return _JITTED_MOE[key](*args)[0]
    return _moe_core(*args, g=geometry, dtype=dt, act=act, ne=ne, gmm=eff, parity=parity, chunk=moe_chunk)[0]

def _seq_mem(num_tokens: int, cu_q: Any, jnp: Any) -> Tuple[Any, Any, Any]:
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    mem = (tok[:, None] >= cu_q[None, :-1]) & (tok[:, None] < cu_q[None, 1:])
    in_b = jnp.any(mem, axis=1)
    return mem, in_b, jnp.where(in_b, jnp.argmax(mem, axis=1), jnp.int32(0)).astype(jnp.int32)
def _dst_rows(num_tokens: int, seq_lens: Any, page_indices: Any, cu_q: Any, page_size: int, num_pages: int) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    S, P = int(seq_lens.shape[0]), int(page_indices.shape[0]) // int(seq_lens.shape[0])
    mem, in_b, sid = _seq_mem(num_tokens, cu_q, jnp)
    pos = (jnp.arange(num_tokens, dtype=jnp.int32) + jnp.sum(jnp.where(mem, (seq_lens - cu_q[1:])[None, :], jnp.int32(0)), axis=1)).astype(jnp.int32)
    sp = jnp.maximum(pos, jnp.int32(0))
    ord_p = sp // page_size
    pg = page_indices.reshape(S, P)[sid, jnp.clip(ord_p, 0, max(0, P - 1))]
    return jnp.where(in_b & (pos >= 0) & (ord_p >= 0) & (ord_p < P) & (pg >= 0) & (pg < num_pages), pg * page_size + (sp % page_size), jnp.int32(num_pages * page_size))

class PureJaxDsaKernels:
    def __init__(self, *, sm_scale: float, k_scale: float = 1.0, page_size: int = PAGE_SIZE, latent_dim: int = 512, rope_dim: int = 64, indexer_head_dim: int = 128, num_pages: int = 1, topk: int = TOPK) -> None: self.sm_scale, self.k_scale, self.page_size, self.latent_dim, self.rope_dim, self.indexer_head_dim, self.num_pages, self.topk = float(sm_scale), float(k_scale), int(page_size), int(latent_dim), int(rope_dim), int(indexer_head_dim), int(num_pages), int(topk)
    def indexer_k_append(self, cache_kv: Any, k_packed: Any, seq_lens: Any, page_indices: Any, cu_q: Any) -> Any:
        npages = int(cache_kv.shape[0])
        return cache_kv.reshape(npages * self.page_size, int(cache_kv.shape[-1])).at[_dst_rows(int(k_packed.shape[0]), seq_lens, page_indices, cu_q, self.page_size, npages)].set(k_packed, mode="drop").reshape(cache_kv.shape)
    def indexer_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q: Any, dist: Any) -> Any:
        del dist
        return mla_sparse_topk_select(q=q, indexer_weights=weights, cache_kv=cache_kv, seq_lens=seq_lens, page_indices=page_indices, cu_q_lens=cu_q, k=self.topk, page_size=self.page_size, use_tpu=False)
    def mla_kv_update(self, nope: Any, rope: Any, kvc: Any, kpe: Any, seq_lens: Any, bt: Any, cu_q: Any) -> Tuple[Any, Any]:
        _, lax, jnp = sbind.require_worker_jax()
        npages = int(nope.shape[0])
        dst = _dst_rows(int(kvc.shape[0]), seq_lens, bt, cu_q, self.page_size, npages)
        pack = lambda u8: (lambda b: b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24))(u8.reshape(u8.shape[0], WORD_BYTES, u8.shape[1] // WORD_BYTES).astype(jnp.uint32))
        n_new, r_u8 = nope.reshape(npages * self.page_size, LANE_BYTES).at[dst].set(pack(lax.bitcast_convert_type(kvc, jnp.uint8)), mode="drop").reshape(nope.shape), lax.bitcast_convert_type(kpe, jnp.uint8)
        return n_new, rope.reshape(npages * self.page_size, LANE_BYTES // WORD_BYTES).at[dst].set(pack(jnp.pad(r_u8, ((0, 0), (0, LANE_BYTES - int(r_u8.shape[1]))))), mode="drop").reshape(rope.shape)
    def sparse_attention(self, q: Any, nope: Any, rope: Any, topk_idx: Any, page_indices: Any, cu_q: Any, dist: Any, *, seq_lens: Any = None) -> Any:
        del dist, seq_lens
        _, lax, jnp = sbind.require_worker_jax()
        T, S, npages = int(q.shape[0]), int(cu_q.shape[0]) - 1, int(nope.shape[0])
        P = int(page_indices.shape[0]) // S
        bt, (_, in_b, sid), nf, rf = page_indices.reshape(S, P), _seq_mem(T, cu_q, jnp), nope.reshape(npages * self.page_size, LANE_BYTES), rope.reshape(npages * self.page_size, LANE_BYTES // WORD_BYTES)
        unpack = lambda w, tb: jnp.stack([(w >> (8 * i)) & jnp.uint32(0xFF) for i in range(WORD_BYTES)], axis=1).astype(jnp.uint8).reshape(w.shape[0], tb)
        def _one(el: Tuple[Any, Any, Any, Any]) -> Any:
            qt, cols, bid, ok = el
            val, sg = ok & (cols >= 0), jnp.maximum(cols, jnp.int32(0))
            pg = bt[bid, jnp.clip(sg // self.page_size, 0, max(0, P - 1))]
            val = val & (pg >= 0) & (pg < npages)
            rows = jnp.where(val, pg * self.page_size + (sg % self.page_size), jnp.int32(0))
            kv = jnp.concatenate([lax.bitcast_convert_type(unpack(nf[rows], self.latent_dim), jnp.float8_e4m3fn).astype(jnp.float32), lax.bitcast_convert_type(unpack(rf[rows], LANE_BYTES)[:, : self.rope_dim], jnp.float8_e4m3fn).astype(jnp.float32)], axis=-1)
            any_v = jnp.any(val)
            s = jnp.where(val[None, :], jnp.einsum("hd,kd->hk", qt, kv, precision=lax.Precision.HIGHEST) * jnp.float32(self.sm_scale * self.k_scale), -jnp.inf)
            p = jnp.where(val[None, :], jnp.exp(s - jnp.where(any_v, jnp.max(s, axis=-1, keepdims=True), jnp.float32(0.0))), jnp.float32(0.0))
            return jnp.where(any_v, jnp.einsum("hk,kd->hd", p / jnp.where(any_v, jnp.sum(p, axis=-1, keepdims=True), jnp.float32(1.0)), kv, precision=lax.Precision.HIGHEST) * jnp.float32(self.k_scale), jnp.float32(0.0))
        return lax.map(_one, (q.astype(jnp.float32), topk_idx, sid, in_b))

class _TpuDsaKernels:
    def __init__(self, *, sm_scale: float, k_scale: float, page_size: int, latent_dim: int, rope_dim: int, num_pages: int, topk: int = TOPK) -> None:
        from rtp_llm.tpu.worker.kernels.glm53 import KVCacheLayout, KVCacheType, SparseMLAKVCacheSpec, coalesced_kv_append, sparse_ragged_paged_attention, streamindex_topk, update_sparse_mla_kv_cache
        self.sm_scale, self.k_scale, self.topk, self._append, self._topk, self._upd, self._attn = float(sm_scale), float(k_scale), int(topk), coalesced_kv_append, streamindex_topk, update_sparse_mla_kv_cache, sparse_ragged_paged_attention
        self._ns, self._rs = SparseMLAKVCacheSpec.create(KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_pages=num_pages, page_size=page_size, head_dim=latent_dim), SparseMLAKVCacheSpec.create(KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_pages=num_pages, page_size=page_size, head_dim=rope_dim * 2)
    def indexer_k_append(self, c: Any, kp: Any, sl: Any, pi: Any, cu: Any) -> Any: return self._append(c, kp, sl, pi, cu, kv_layout="head_along_sublane")
    def indexer_topk(self, q: Any, w: Any, c: Any, sl: Any, pi: Any, cu: Any, d: Any) -> Any:
        bq = min(128, max(1, int(q.shape[0])))
        return self._topk(q, w, c, sl, pi, cu, d, k=self.topk, compression_ratio=1, num_kv_pages_per_block=(1, 1, 1), num_queries_per_block=(min(16, bq), bq, bq), kv_layout="head_along_sublane")
    def mla_kv_update(self, n: Any, r: Any, kvc: Any, kpe: Any, sl: Any, bt: Any, cu: Any) -> Tuple[Any, Any]: return self._upd(n, r, kvc, kpe, sl, bt, cu, nope_spec=self._ns, rope_spec=self._rs)
    def sparse_attention(self, q: Any, n: Any, r: Any, tk: Any, pi: Any, cu: Any, d: Any, *, seq_lens: Any = None) -> Any:
        del seq_lens
        return self._attn(q, n, r, tk, pi, cu, d, sm_scale=self.sm_scale, k_scale=self.k_scale, cache_layout="sparsecore")
def build_dsa_kernels_for_trunk(geometry: Any, num_pages: int, *, k_scale: float = 1.0, page_size: int = PAGE_SIZE, topk: int = TOPK, kernel_backend: Optional[str] = None) -> Any:
    sm, mode = float(geometry.nope + geometry.rope) ** -0.5, kernel_backend or ("tpu" if sbind.require_worker_jax()[0].default_backend() == "tpu" else "jax_pure")
    if mode == "tpu": return _TpuDsaKernels(sm_scale=sm, k_scale=k_scale, page_size=page_size, latent_dim=int(geometry.kv_lora), rope_dim=int(geometry.rope), num_pages=int(num_pages), topk=int(topk))
    if mode == "jax_pure": return PureJaxDsaKernels(sm_scale=sm, k_scale=k_scale, page_size=page_size, latent_dim=int(geometry.kv_lora), rope_dim=int(geometry.rope), indexer_head_dim=int(geometry.indexer_head_dim), num_pages=int(num_pages), topk=int(topk))
    raise ValueError(f"kernel_backend must be 'tpu'|'jax_pure', got {mode!r}")

def _pow2_ceil(v: int) -> int:
    n = max(1, int(v))
    return 1 if n <= 1 else (1 << (n - 1).bit_length())

class Glm5DevicePools:
    def __init__(self, dense_layers: Sequence[int], moe_layers: Sequence[int], num_blocks: Mapping[str, int], *, max_batched_tokens: int, topk: int = TOPK, page_size: int = PAGE_SIZE, indexer_head_dim: int = 128, scan_mode: bool = False, primary_device: Any = None, layer_devices: Optional[Mapping[int, Any]] = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.dense_layers, self.moe_layers, self.scan_mode = tuple(int(l) for l in dense_layers), tuple(int(l) for l in moe_layers), bool(scan_mode)
        nsh, rsh, ish = mla_nope_shape(num_blocks[TAG_MLA_KV], page_size), mla_rope_shape(num_blocks[TAG_MLA_KV], page_size), indexer_cache_shape(num_blocks[TAG_INDEXER_KV], page_size, indexer_head_dim)
        self.primary_device, dmap = primary_device or jax.devices()[0], dict(layer_devices or {})
        self.topk_buf = jax.device_put(jnp.full((_pow2_ceil(max_batched_tokens), int(topk)), -1, jnp.int32), self.primary_device)
        self.per_layer = {l: (jax.device_put(jnp.zeros(nsh, jnp.uint32), dmap[l] if l in dmap else self.primary_device), jax.device_put(jnp.zeros(rsh, jnp.uint32), dmap[l] if l in dmap else self.primary_device), jax.device_put(jnp.zeros(ish, jnp.uint8), dmap[l] if l in dmap else self.primary_device)) for l in (*self.dense_layers, *self.moe_layers)}

def _mesh_layer_core_fns(geometry: Any, *, kernels: Any, token_bucket: int, seq_capacity: int, pages_per_seq: int, k_scale: float, moe_dtype: str = "bf16", parity: bool = True, hidden_mode: str = "materialized", moe_chunk: Optional[int] = None, gmm_fn: Any = None) -> Tuple[Any, Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    T, S, P, eps, theta, rd = int(token_bucket), int(seq_capacity), int(pages_per_seq), float(geometry.rms_norm_eps), float(geometry.rope_theta), int(geometry.rope)
    o0, o1, o2, o3, o4, o5, _ = step_meta_layout(T, S, P)
    rn, pb = (lambda a, w: rms_norm(a, w, eps, pin=parity, out_dtype=jnp.float32, jnp=jnp, lax=lax)), (lambda a: pin_bf16(a, parity, jnp=jnp, lax=lax))
    def _embed(meta: Any, ew: Any) -> Any: return ew[meta[o0:o1]].astype(jnp.float32)
    def _layer(x: Any, meta: Any, lw: Glm5LayerWeights, lp: Tuple[Any, Any, Any], is_moe: bool) -> Any:
        pos, cu, kvl, pi, dist = meta[o1:o2].astype(jnp.float32), meta[o2:o3], meta[o3:o4], meta[o4:o5], meta[o5 : o5 + 3]
        cos, sin = rope_cos_sin(pos, rd, theta, jnp=jnp)
        ro = lambda a: apply_rope(a, cos, sin, interleaved=True, pin=parity, jnp=jnp, lax=lax)
        h = rn(x, lw.ln1)
        qc = rn(_gemm(h, lw.q_a, parity=parity), lw.q_a_ln)
        q, kvl_a = _gemm(qc, lw.q_b, parity=parity).reshape(T, geometry.n_heads, geometry.nope + geometry.rope), _gemm(h, lw.kv_a, parity=parity)
        kvc, qpe, kpe = rn(kvl_a[:, : geometry.kv_lora], lw.kv_a_ln), ro(q[..., geometry.nope :]), ro(kvl_a[:, geometry.kv_lora :])
        qi, kw = _gemm(qc, lw.idx_wq_b, parity=parity).reshape(T, geometry.indexer_heads, geometry.indexer_head_dim), _gemm(h, lw.idx_wk, parity=parity)
        kp = layer_norm(kw[:, : geometry.indexer_head_dim], lw.idx_k_norm_w, lw.idx_k_norm_b, INDEXER_K_NORM_EPS, pin=parity, out_dtype=jnp.float32, jnp=jnp, lax=lax)
        qf8, qsc = quantize_indexer_q(jnp.concatenate([ro(qi[..., :rd]), qi[..., rd:]], axis=-1))
        wf = fold_indexer_weights(kw[:, geometry.indexer_head_dim :], qsc, float(geometry.indexer_head_dim) ** -0.5, int(geometry.indexer_heads), parity=parity)
        in_n = kernels.indexer_k_append(lp[2], pack_indexer_k_rows(jnp.concatenate([ro(kp[:, :rd]), kp[:, rd:]], axis=-1), int(geometry.indexer_head_dim)), kvl, pi, cu)
        tk, qln = kernels.indexer_topk(qf8, wf.astype(jnp.bfloat16), in_n, kvl, pi, cu, dist), pb(jnp.einsum("thd,hdk->thk", q[..., : geometry.nope], lw.w_uk_t, precision=lax.Precision.HIGHEST))
        nn, rn_ = kernels.mla_kv_update(lp[0], lp[1], *quantize_mla_kv(kvc, kpe, k_scale), kvl, pi, cu)
        att = kernels.sparse_attention(jnp.concatenate([qln, qpe], axis=-1).astype(jnp.bfloat16), nn, rn_, tk, pi, cu, dist, seq_lens=kvl).astype(jnp.float32)[..., : geometry.kv_lora]
        x = pb(x + _gemm(pb(jnp.einsum("thk,hkn->thn", att, lw.w_uv, precision=lax.Precision.HIGHEST)).reshape(T, geometry.n_heads * geometry.v_head), lw.o_proj, parity=parity))
        h2 = rn(x, lw.ln2)
        if not is_moe:
            mlp_out = _gemm(pb(silu(_gemm(h2, lw.mlp_gate, parity=parity), pin=parity, jnp=jnp, lax=lax) * _gemm(h2, lw.mlp_up, parity=parity)), lw.mlp_down, parity=parity)
        else:
            bound_moe = Glm5BoundMoe(w13=lw.w13, w2=lw.w2, w13_scale=lw.w13_scale, w2_scale=lw.w2_scale, gate=lw.gate, bias=lw.bias, shared_gate=lw.shared_gate, shared_up=lw.shared_up, shared_down=lw.shared_down, activation="silu", n_experts=int(geometry.n_experts), dtype=moe_dtype, device=None)
            mlp_out = moe_sublayer_mesh(h2, None, bound_moe, geometry, gmm_fn=gmm_fn, parity=parity, moe_chunk=moe_chunk)
        return pb(x + mlp_out), (nn, rn_, in_n), tk
    def _final(x: Any, meta: Any, fw: Any, ltk: Any, tkb: Any) -> Any:
        rm = (jnp.arange(T) < meta[o2:o3][-1])[:, None]
        tkb = tkb.at[:T].set(jnp.where(rm, ltk, tkb[:T]))
        hid = rn(x, fw) if fw is not None else x
        return ((hd := hid.astype(jnp.bfloat16)), (jnp.isfinite(hd) | ~rm).all(), tkb) if hidden_mode == HIDDEN_MODE_DEVICE else (hid, tkb)
    return _embed, _layer, _final

class Glm5TrunkJitController:
    def __init__(self, glm5_cfg: Glm5Config, runner_weights: Any, num_blocks: Mapping[str, int], *, jit_cfg: Glm5TrunkJitConfig, layers: Optional[Sequence[int]] = None, max_num_batched_tokens: int = 4096, gmm_fn: Any = None, prebound_jw: Optional[Glm5StageWeights] = None, is_first_stage: bool = True, is_last_stage: bool = True) -> None:
        self.glm5_cfg, self.runner_weights, self.geometry = glm5_cfg, runner_weights, glm5_cfg.to_family_geometry()
        self.num_blocks, self.layers, self.max_num_batched_tokens = {str(k): int(v) for k, v in num_blocks.items()}, (list(range(glm5_cfg.num_hidden_layers)) if layers is None else [int(l) for l in layers]), _pow2_ceil(max_num_batched_tokens)
        self.parity, self.k_scale, self.k_scale_policy, self.hidden_mode, self.bucket_p = bool(jit_cfg.parity), float(jit_cfg.k_scale), str(jit_cfg.k_scale_policy), jit_cfg.hidden_mode, resolve_bucket_p(jit_cfg.bucket_p, int(num_blocks[TAG_MLA_KV]))
        self.moe_chunk, self.moe_dtype, self.kernel_backend, self._gmm_fn, self._prebound_jw, self.is_first_stage, self.is_last_stage = jit_cfg.moe_chunk, str(jit_cfg.moe_dtype), jit_cfg.kernel_backend, gmm_fn, prebound_jw, bool(is_first_stage), bool(is_last_stage)
        self._jw: Optional[Glm5StageWeights] = None
        self._kernels = self._pools = None
        self._jitted: Dict[Any, Any] = {}
        self._steps = 0
        self._layer_exec: Optional[lcomp.CompiledLayerExecutor] = None
        self._layer_groups: Tuple[lcomp.LayerGroupSpec, ...] = ()
        self._device_spans: List[Tuple[Any, Tuple[lcomp.LayerGroupSpec, ...]]] = []
    @property
    def layer_exec(self) -> Optional[lcomp.CompiledLayerExecutor]: return self._layer_exec
    def build(self) -> None:
        jax, _, _ = sbind.require_worker_jax()
        if self._prebound_jw is None: raise TrunkJitError("Glm5TrunkJitController requires prebound_jw")
        self._kernels, self._jw = build_dsa_kernels_for_trunk(self.geometry, int(self.num_blocks[TAG_MLA_KV]), k_scale=self.k_scale, topk=int(self.glm5_cfg.index_topk), kernel_backend=self.kernel_backend), self._prebound_jw
        self._pools = Glm5DevicePools(self._jw.dense_layers, self._jw.moe_layers, self.num_blocks, max_batched_tokens=self.max_num_batched_tokens, topk=int(self.glm5_cfg.index_topk), indexer_head_dim=int(self.geometry.indexer_head_dim), primary_device=self._jw.primary_device, layer_devices=self._jw.layer_devices)
        self._layer_exec = lcomp.CompiledLayerExecutor(jax=jax, label="glm5")
        moe_set = set(self._jw.moe_layers)
        self._layer_groups = lcomp.plan_layer_groups(tuple("moe" if l in moe_set else "dense" for l in self.layers))
        self._device_spans = []
        for grp in self._layer_groups:
            dl = self._jw.layer_devices[self.layers[grp.layer_indices[0]]]
            if self._device_spans and self._device_spans[-1][0] == dl:
                self._device_spans[-1] = (dl, self._device_spans[-1][1] + (grp,))
            else:
                self._device_spans.append((dl, (grp,)))
    def _ensure_bucket_fns(self, key: Tuple[int, int, int]) -> Tuple[Any, Any, Any]:
        if key in self._jitted: return self._jitted[key]
        assert self._jw is not None
        fns = _mesh_layer_core_fns(self.geometry, kernels=self._kernels, token_bucket=key[0], seq_capacity=key[1], pages_per_seq=key[2], k_scale=self.k_scale, moe_dtype=self._jw.moe_dtype, parity=self.parity, hidden_mode=HIDDEN_MODE_DEVICE if self.hidden_mode == HIDDEN_MODE_DEVICE else HIDDEN_MODE_MATERIALIZED, moe_chunk=self.moe_chunk, gmm_fn=self._gmm_fn)
        self._jitted[key] = fns
        return fns
    def forward_device(self, token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, *, hidden_in: Any = None, future_map: Any = None) -> Tuple[Any, Any, Tuple[int, int, int]]:
        jax, _, jnp = sbind.require_worker_jax()
        if self._jw is None: self.build()
        assert self._jw is not None and self._pools is not None and self._layer_exec is not None
        key = bucket_shape(step.total_tokens, step.num_seqs, step.pages_per_seq, p_pin=self.bucket_p)
        if key[0] > self.max_num_batched_tokens: raise TrunkJitError(f"token bucket {key[0]} exceeds topk buffer rows {self.max_num_batched_tokens}")
        _embed, _layer, _final = self._ensure_bucket_fns(key)
        tk_k = int(self.glm5_cfg.index_topk)
        dev0, meta_h = self._jw.primary_device, pack_step_meta(*key, step, token_ids, positions)
        mdev: Dict[str, Any] = {str(dev0): jax.device_put(meta_h, dev0)}
        if hidden_in is None:
            if future_map is not None:
                o0, o1 = step_meta_layout(*key)[:2]
                fmap_d = jax.device_put(future_map, dev0)
                carry = self._layer_exec.run_stage(("embed_fmap", "embed", key), lambda _o0=o0, _o1=o1, _t=key[0], _k=tk_k: (lambda m, ew, fm: (ew[achain.resolve_future_token_ids(m[_o0:_o1], fm)].astype(jnp.float32), jnp.full((_t, _k), -1, jnp.int32))), (mdev[str(dev0)], self._jw.embed, fmap_d))
            else:
                carry = self._layer_exec.run_stage(("embed", "embed", key), lambda: (lambda m, ew: (_embed(m, ew), jnp.full((key[0], tk_k), -1, jnp.int32))), (mdev[str(dev0)], self._jw.embed))
        else:
            h_d0 = jax.device_put(jnp.asarray(hidden_in, jnp.float32), dev0)
            r_in = int(h_d0.shape[0])
            carry = self._layer_exec.run_stage(("embed", "hidden_in", (key, r_in)), lambda: (lambda a, _t=key[0], _r=r_in, _k=tk_k: (jnp.pad(a, ((0, _t - _r), (0, 0))) if _r < _t else a, jnp.full((_t, _k), -1, jnp.int32))), (h_d0,))
        def _build_grp(grp: lcomp.LayerGroupSpec) -> Any:
            is_moe = grp.sig[0] == "moe"
            def _step_fn(h_c: Tuple[Any, Any], lp: Tuple[Any, Any, Any], lw: Glm5LayerWeights, meta: Any) -> Tuple[Tuple[Any, Any], Tuple[Any, Any, Any]]:
                x_o, lp_o, tk_o = _layer(h_c[0], meta, lw, lp, is_moe)
                return (x_o, tk_o), lp_o
            return _step_fn
        for dl, dev_groups in self._device_spans:
            ds = str(dl)
            if ds not in mdev: mdev[ds] = jax.device_put(meta_h, dl)
            if device_of_array(carry[0]) != dl: carry = (jax.device_put(carry[0], dl), jax.device_put(carry[1], dl))
            carry, _ = self._layer_exec.run_groups(
                carry, dev_groups, phase="layer", bucket_key=key,
                get_group_weights=lambda g: self._jw.per_layer[self.layers[g.layer_indices[0]]],
                get_group_state=lambda g: self._pools.per_layer[self.layers[g.layer_indices[0]]],
                set_group_state=lambda g, st: self._pools.per_layer.__setitem__(self.layers[g.layer_indices[0]], st),
                build_group_fn=_build_grp, shared_args=(mdev[ds],), donate_argnums=(1,),
            )
        x_d0 = jax.device_put(carry[0], dev0) if device_of_array(carry[0]) != dev0 else carry[0]
        tk_d0 = jax.device_put(carry[1], dev0) if device_of_array(carry[1]) != dev0 else carry[1]
        fout = self._layer_exec.run_stage(("final", "final", key), lambda: (lambda x_i, tkb, m_i, fw, ltk: _final(x_i, m_i, fw, ltk, tkb)), (x_d0, self._pools.topk_buf, mdev[str(dev0)], self._jw.final_norm, tk_d0), donate_argnums=(1,))
        hid, fin, self._pools.topk_buf = fout if self.hidden_mode == HIDDEN_MODE_DEVICE else (fout[0], None, fout[1])
        self._steps += 1
        return hid, fin, key
    def forward(self, token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, *, hidden_in: Any = None, future_map: Any = None) -> Dict[str, Any]:
        import numpy as np
        jax, _, _ = sbind.require_worker_jax()
        hid, fin, key = self.forward_device(token_ids, positions, step, hidden_in=hidden_in, future_map=future_map)
        tot, H = int(step.total_tokens), int(self.geometry.hidden)
        if self.hidden_mode == HIDDEN_MODE_DEVICE:
            return {"hidden_states": (DeviceHiddenHandle(hid, total_tokens=tot, hidden_size=H), "bfloat16", [key[0], H]), "hidden_total_tokens": tot, "hidden_finite_all": bool(np.asarray(jax.device_get(fin)))}
        return {"hidden_states": (f32_to_bf16_u16(np.asarray(jax.device_get(hid[:tot]), np.float32)).tobytes(), "bfloat16", [tot, H])}
    def state(self) -> Dict[str, Any]: return {"face": "jax_trunk", "scan_mode": False, "parity": self.parity, "k_scale": self.k_scale, "k_scale_policy": self.k_scale_policy, "shape_keys": [list(k) for k in sorted(self._jitted)], "steps": self._steps, "topk_buffer_shape": [self.max_num_batched_tokens, int(self.glm5_cfg.index_topk)], **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {}), **{k: v for k, v in (("hidden_mode", self.hidden_mode), ("bucket_p", self.bucket_p), ("moe_chunk", self.moe_chunk)) if v is not None}}

class _Glm5DeferredFuture(achain.JaxArrayFuture):
    """Defers finite-probe read to async fetch so submit/dispatch performs 0 host syncs."""
    def __init__(self, hid_dev: Any, fin_dev: Any) -> None:
        super().__init__(hid_dev)
        self._fin_fut = achain.JaxArrayFuture(fin_dev)
        self._fin_dev, self._fin_ok = fin_dev, None
    def is_ready(self) -> bool:
        return super().is_ready() and self._fin_fut.is_ready()
    def device_get(self) -> Any:
        import numpy as np
        host_h, host_fin = achain.async_d2h_get((self._arr, self._fin_dev))
        self._fin_ok = bool(np.asarray(host_fin).all())
        return bfw.as_bf16_u16(host_h)
    def extra_keys(self) -> Dict[str, Any]:
        return {} if self._fin_ok is None else {"hidden_finite_all": self._fin_ok}


class Glm5Runner(TpuSpmdRunner):
    name = "glm5_runner"
    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self._plan_ready = self.weights_ready = self.mtp_enabled = False
        self.model_path, self.page_size, self.moe_mode, self._max_batched_tokens, self.num_blocks = "", PAGE_SIZE, "mesh", 4096, {}
        self.glm5_config = self.memory = self.stage = self.dsa_backend = self._moe_mesh_plan = self._trunk_jit_cfg = self._trunk_jit = self._layer_exec = None
    @property
    def layer_exec(self) -> Any: return self._layer_exec
    def init_plan(self) -> None:
        cfg, mp = self.config, (self.config["model_path"] if "model_path" in self.config else None)
        if type(mp) is not str or not mp: raise ValueError("init config requires model_path (str)")
        self.model_path = mp
        gcfg = Glm5Config.from_checkpoint(mp)
        if (hack := (cfg["hack_layer_num"] if "hack_layer_num" in cfg else None)) is not None:
            if type(hack) is not int or not 1 <= hack <= gcfg.num_hidden_layers: raise ValueError(f"hack_layer_num out of bounds: {hack!r}")
            if hack < gcfg.num_hidden_layers:
                gcfg = dataclasses.replace(gcfg, num_hidden_layers=hack, first_k_dense_replace=min(gcfg.first_k_dense_replace, hack))
                gcfg.validate()
        self.glm5_config, self.stage = gcfg, pps.resolve_stage_config(cfg, gcfg.num_hidden_layers)
        self.mtp_enabled = bool(cfg["mtp_enabled"]) if "mtp_enabled" in cfg else False
        self.layers, self.is_first_stage, self.is_last_stage = tuple(self.stage.loaded_layers()), self.stage.is_first_stage, self.stage.is_last_stage
        self.memory = Glm5MemoryModel(gcfg, self.mtp_enabled, stage_layers=self.stage.num_stage_layers)
        if type(raw_kv := (cfg["kv_groups"] if "kv_groups" in cfg else None)) is not dict or set(raw_kv) != set(KV_TAGS): raise ValueError("init config requires kv_groups {mla_kv, indexer_kv}")
        self.num_blocks = {t: int(raw_kv[t]["num_blocks"] if type(raw_kv[t]) is dict else raw_kv[t]) for t in KV_TAGS}
        if any(v <= 0 for v in self.num_blocks.values()) or int(cfg["page_size"] if "page_size" in cfg else PAGE_SIZE) != PAGE_SIZE: raise ValueError(f"invalid kv_groups/page_size: {self.num_blocks}")
        raw_mbt = cfg["max_num_batched_tokens"] if ("max_num_batched_tokens" in cfg and cfg["max_num_batched_tokens"] is not None) else max(4096, min(self.num_blocks[TAG_MLA_KV] * PAGE_SIZE, 32768))
        self._max_batched_tokens, self._trunk_jit_cfg, self._plan_ready = _pow2_ceil(int(raw_mbt)), trunk_jit_config(cfg), True
    def init(self) -> None:
        if not self._plan_ready: self.init_plan()
        jax, _, _ = sbind.require_worker_jax()
        if self.mtp_enabled: raise Glm5MtpDraftError("GLM-5 MTP draft proposer is not supported on the unified mesh/streaming device path")
        assert self.glm5_config is not None and self.stage is not None
        vis = list(jax.devices())
        if (sz := (self.config["glm5_moe_mesh_size"] if "glm5_moe_mesh_size" in self.config else None)) is not None:
            if not 1 <= int(sz) <= len(vis): raise ValueError(f"glm5_moe_mesh_size {sz!r} out of [1, {len(vis)}]")
            devs = vis[: int(sz)]
        else: devs = vis[:1] if (self.config["stage_device_rotate"] if "stage_device_rotate" in self.config else None) is False else vis
        jw = load_glm5_stage_jax(self.glm5_config, self.config, self.stage, devs)
        cbytes = int(self.config["glm5_moe_chip_bytes"] if "glm5_moe_chip_bytes" in self.config else DEFAULT_CHIP_BYTES)
        self._moe_mesh_plan = moe_mesh_plan(self.glm5_config, len(devs), dtype=jw.moe_dtype, chip_bytes=cbytes, layers=list(jw.moe_layers))
        base_jc = self._trunk_jit_cfg or trunk_jit_config({**self.config, "glm5_trunk_jit": True})
        assert base_jc is not None
        jc = dataclasses.replace(base_jc, moe_dtype=jw.moe_dtype)
        ctrl = Glm5TrunkJitController(self.glm5_config, None, self.num_blocks, jit_cfg=jc, layers=self.stage.loaded_layers(), max_num_batched_tokens=self._max_batched_tokens, prebound_jw=jw, is_first_stage=self.stage.is_first_stage, is_last_stage=self.stage.is_last_stage)
        ctrl.build()
        pools = ctrl._pools
        assert pools is not None
        self.register_kv_wire((pdw.TagWireDesc(TAG_MLA_KV, lambda: self.num_blocks[TAG_MLA_KV], lambda: tuple(ctrl.layers), lambda l: (pools.per_layer[l][0], pools.per_layer[l][1]), lambda l, a: pools.per_layer.__setitem__(l, (a[0], a[1], pools.per_layer[l][2]))), pdw.TagWireDesc(TAG_INDEXER_KV, lambda: self.num_blocks[TAG_INDEXER_KV], lambda: tuple(ctrl.layers), lambda l: (pools.per_layer[l][2],), lambda l, a: pools.per_layer.__setitem__(l, (pools.per_layer[l][0], pools.per_layer[l][1], a[0])))), aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="glm5 kv")
        backend = str(self.config["dsa_backend"] if "dsa_backend" in self.config else "jax")
        self._trunk_jit_cfg, self._trunk_jit, self._layer_exec, self.dsa_backend, self.weights_ready, self._weights_ready = jc, ctrl, ctrl._layer_exec, backend, True, True
        cap = int(self.config["max_num_seqs"] if "max_num_seqs" in self.config else 64)
        self._init_async_runner(self.config, chain_name="glm5_async", capacity=cap, row_width=1)
    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, achain.ForwardMeta]:
        if not self._plan_ready or self._trunk_jit is None or not self.weights_ready or self.stage is None: raise achain.PreEnqueueError("Glm5Runner forward requires init()")
        if INPUT_TOKEN_IDS not in inputs and INPUT_CU_SEQLENS in inputs: inputs = {**inputs, INPUT_TOKEN_IDS: [0] * int(inputs[INPUT_CU_SEQLENS][-1])}
        try:
            bmeta.validate_forward_batch(inputs, tuple(bmeta.PoolGeometry(self.page_size, self.num_blocks[t], t) for t in KV_TAGS), error=ValueError)
            front, order, ocu = self.parse_forward_front(inputs, reorder_decode_first=True)
            if order is not None: raise achain.PreEnqueueError("async dispatch requires decode-first ordered batch")
            kvl = [s + q for s, q in zip(front.seq_lens, front.q_lens)]
            smeta = build_step_meta(kvl, front.q_lens, front.cu_q, front.block_tables, self.num_blocks)
            key_pre = bucket_shape(smeta.total_tokens, smeta.num_seqs, smeta.pages_per_seq, p_pin=self._trunk_jit.bucket_p)
            if key_pre[0] > self._trunk_jit.max_num_batched_tokens: raise TrunkJitError(f"token bucket {key_pre[0]} exceeds topk buffer rows {self._trunk_jit.max_num_batched_tokens}")
        except achain.PreEnqueueError: raise
        except (ValueError, TypeError, KeyError, TrunkJitError) as exc: raise achain.PreEnqueueError(str(exc)) from exc
        fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled and self.stage.is_first_stage) else None
        hid, fin, key = self._trunk_jit.forward_device(front.token_ids, front.positions, smeta, future_map=fmap)
        fut: Any = _Glm5DeferredFuture(hid, fin) if fin is not None else achain.ensure_future(hid)
        return fut, None, achain.make_forward_meta(total_tokens=int(front.cu_q[-1]), bucket_rows=int(key[0]), hidden_size=int(self._trunk_jit.geometry.hidden), mode=front.mode, num_seqs=len(front.seq_lens))
    def _run(self, inputs: Dict[str, Any], hin: Any = None) -> Dict[str, Any]:
        if not self._plan_ready or self._trunk_jit is None or not self.weights_ready or self.stage is None: raise RuntimeError("Glm5Runner forward requires init()")
        if INPUT_TOKEN_IDS not in inputs and INPUT_CU_SEQLENS in inputs: inputs = {**inputs, INPUT_TOKEN_IDS: [0] * int(inputs[INPUT_CU_SEQLENS][-1])}
        bmeta.validate_forward_batch(inputs, tuple(bmeta.PoolGeometry(self.page_size, self.num_blocks[t], t) for t in KV_TAGS), error=ValueError)
        front, order, ocu = self.parse_forward_front(inputs, reorder_decode_first=True)
        kvl = [s + q for s, q in zip(front.seq_lens, front.q_lens)]
        if hin is None:
            if not self.stage.is_first_stage: raise ValueError("is_first_stage=False requires hidden_states")
            hdev = None
        else:
            hdev = wire_to_jax(hin, self._trunk_jit._jw.primary_device)
            if order is not None:
                jnp = sbind.require_worker_jax()[2]
                hdev = hdev[jnp.asarray([t for i in order for t in range(ocu[i], ocu[i + 1])], jnp.int32)]
        fmap = self._future_token_ids_map if (hin is None and self.token_substitutor is not None and self.token_substitutor.enabled and self.stage.is_first_stage) else None
        return self.finish_forward_resp(materialize_wire_response(self._trunk_jit.forward(front.token_ids, front.positions, build_step_meta(kvl, front.q_lens, front.cu_q, front.block_tables, self.num_blocks), hidden_in=hdev, future_map=fmap)), order, ocu, inputs)
    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]: return super().forward(inputs) if self.async_enabled else self._run(inputs, None)
    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if inputs is None and type(hidden_or_inputs) not in (dict, MappingProxyType): raise TypeError("Glm5Runner.forward_stage requires inputs dict")
        return self._run(dict(hidden_or_inputs), hidden_or_inputs["hidden_states"] if "hidden_states" in hidden_or_inputs else None) if inputs is None else self._run(dict(inputs), hidden_or_inputs)
    def state(self) -> Dict[str, Any]:
        panel = self._trunk_jit.state() if self._trunk_jit is not None else (None if self._trunk_jit_cfg is None else {"face": "jax_trunk", "built": False, "parity": self._trunk_jit_cfg.parity, "k_scale": self._trunk_jit_cfg.k_scale, "k_scale_policy": self._trunk_jit_cfg.k_scale_policy, "hidden_mode": self._trunk_jit_cfg.hidden_mode, "bucket_p": self._trunk_jit_cfg.bucket_p, "moe_dtype": self._trunk_jit_cfg.moe_dtype})
        extra: Dict[str, Any] = {"plan_ready": self._plan_ready, "weights_ready": self.weights_ready, "forward_face": "jax_trunk" if self._trunk_jit_cfg is not None else "pending", "mtp_enabled": self.mtp_enabled, "tp_size": 1, "pending": [p.as_dict() for p in PENDING], **({"trunk_jit": panel} if panel is not None else {}), **({"dsa_backend": self.dsa_backend, "moe_mode": self.moe_mode, **({"moe_mesh": self._moe_mesh_plan.summary()} if self._moe_mesh_plan is not None else {})} if self.dsa_backend is not None else {}), **({"loaded_layers": list(self.layers)} if self.stage is not None else {}), **({"config": self.glm5_config.summary()} if self.glm5_config is not None else {}), **({"memory": self.memory.summary(), "num_blocks": dict(self.num_blocks), "topk_buffer": {"shape": [self._max_batched_tokens, TOPK], "dtype": "int32"}} if self.memory is not None else {})}
        return self.base_state_panel(extra)
def runner_factory(config: Dict[str, Any]) -> Glm5Runner: return Glm5Runner(config)
