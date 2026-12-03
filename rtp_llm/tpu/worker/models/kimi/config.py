# -*- coding: utf-8 -*-
"""Kimi-Linear config, layer routing, pool specs, sharding specs, and parallel/graph plans."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
import os
import re
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import rtp_llm.tpu.mamba_budget as mamba_budget
from rtp_llm.tpu.worker.core.prefill_contract import DEFAULT_PREFILL_Q_BUCKETS
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, spmd_mesh
from rtp_llm.tpu.worker.runtime.runner_base import PendingEntry, positive_pool_field
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import spec_bind

DEFAULT_MLA_PAGE_TOKENS = 128
SHARD_INDEX_NAME = "model.safetensors.index.json"
SOFTPLUS_THRESHOLD = 20.0
RENORM_EPS = 1e-20
TAG_KDA_STATE = "kda_state"
TAG_MLA_KV = "mla_kv"
TAG_MTP_DRAFT = "mtp_draft"
KDA_STATE_SLOTS_INPUT = "kda_state_slots"
SPMD_TP_CONFIG_KEY = "spmd_tp"
SPMD_AXIS_NAME = "tp"
DEFAULT_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_PREFILL_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
PENDING = (PendingEntry("mtp_draft_pool", "Disabled unless pools.mtp_draft is declared", "optional"),)
_TPU_XLA_OPTS = (
    ("xla_tpu_enable_async_collective_fusion", "true"),
    ("xla_tpu_enable_async_collective_fusion_fuse_all_gather", "true"),
    ("xla_tpu_enable_async_collective_fusion_multiple_steps", "true"),
    ("xla_tpu_overlap_compute_collective_tc", "true"),
    ("xla_tpu_enable_sparse_core_collective_offload_all_gather", "false"),
)
_LAYER_SUFFIX_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^layers\.(\d+)\.moe\.experts\.(\d+)\.(w1|w2|w3)$")
_KDA_KEYS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "f_a_proj",
    "f_b_proj",
    "g_a_proj",
    "g_b_proj",
    "b_proj",
    "A_log",
    "dt_bias",
    "o_norm",
    "o_proj",
)
_MLA_KEYS = ("q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "kv_a_layernorm", "o_proj")
_MOE_KEYS = (
    "gate",
    "e_score_correction_bias",
    "w13",
    "w2",
    "shared.gate_proj",
    "shared.up_proj",
    "shared.down_proj",
)
_DENSE_KEYS = ("gate_proj", "up_proj", "down_proj")
_INT_KEYS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "num_experts",
    "num_experts_per_token",
    "num_shared_experts",
    "moe_intermediate_size",
    "num_expert_group",
    "topk_group",
    "first_k_dense_replace",
    "moe_layer_freq",
    "intermediate_size",
    "vocab_size",
    "model_max_length",
    "num_nextn_predict_layers",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)
_STR_KEYS = ("model_type", "moe_router_activation_func", "hidden_act", "dtype")
_BOOL_KEYS = ("mla_use_nope", "moe_renormalize", "use_grouped_topk", "tie_word_embeddings")
_FLT_KEYS = ("routed_scaling_factor", "rms_norm_eps")


class KimiConfigError(ValueError):
    pass


class KimiPendingError(NotImplementedError):
    pass


class KimiWeightError(ValueError):
    pass


class KimiWeightDeviceError(KimiWeightError):
    pass


def _jax_triad() -> Tuple[Any, Any, Any]:
    jax, lax, jnp = spec_bind.require_worker_jax()
    return jax, jnp, lax


def require_worker_jax() -> Any:
    return spec_bind.require_worker_jax()[0]


_SHARDED_UPDATE_JITS: Dict[Tuple[Any, ...], Any] = {}


def _sharded_update(arr: Any, fn: Callable[..., Any], *args: Any) -> Any:
    jax = require_worker_jax()
    from jax.sharding import NamedSharding

    sh = arr.sharding
    if type(sh) is NamedSharding and sh.mesh is not None:
        key = (fn, sh)
        if key not in _SHARDED_UPDATE_JITS:
            _SHARDED_UPDATE_JITS[key] = jax.jit(fn, out_shardings=sh)
        return _SHARDED_UPDATE_JITS[key](arr, *args)
    return fn(arr, *args)


def _req(raw: Mapping[str, Any], k: str, ts: Tuple[type, ...]) -> Any:
    if k in raw and type(raw[k]) in ts:
        return raw[k]
    raise KimiConfigError(f"config.json invalid/missing {k!r}")


@dataclass(frozen=True)
class KimiConfig:
    architectures: Tuple[str, ...]
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_lora_rank: Optional[int]
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_nope: bool
    linear_attn_config: Dict[str, Any]
    num_experts: int
    num_experts_per_token: int
    num_shared_experts: int
    moe_intermediate_size: int
    moe_router_activation_func: str
    routed_scaling_factor: float
    moe_renormalize: bool
    use_grouped_topk: bool
    num_expert_group: int
    topk_group: int
    first_k_dense_replace: int
    moe_layer_freq: int
    intermediate_size: int
    hidden_act: str
    rms_norm_eps: float
    vocab_size: int
    tie_word_embeddings: bool
    dtype: str
    model_max_length: int
    num_nextn_predict_layers: int
    rope_theta: Optional[float]
    rope_scaling: Optional[Any]
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    extra_keys: Tuple[str, ...] = field(default=())

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], allow_nextn: bool = False) -> "KimiConfig":
        if type(raw) is not dict:
            raise KimiConfigError(f"config.json top-level must be dict, got {type(raw).__name__}")
        kwargs: Dict[str, Any] = {}
        for k in _INT_KEYS:
            kwargs[k] = _req(raw, k, (int,))
        for k in _STR_KEYS:
            kwargs[k] = _req(raw, k, (str,))
        for k in _BOOL_KEYS:
            kwargs[k] = _req(raw, k, (bool,))
        for k in _FLT_KEYS:
            kwargs[k] = float(_req(raw, k, (int, float)))
        kwargs["architectures"] = tuple(_req(raw, "architectures", (list,)))
        kwargs["linear_attn_config"] = _req(raw, "linear_attn_config", (dict,))
        kwargs["q_lora_rank"] = raw["q_lora_rank"] if "q_lora_rank" in raw else None
        kwargs["rope_theta"] = raw["rope_theta"] if "rope_theta" in raw else None
        kwargs["rope_scaling"] = raw["rope_scaling"] if "rope_scaling" in raw else None
        kwargs["extra_keys"] = tuple(sorted(set(raw) - set(cls.__dataclass_fields__) - {"auto_map"}))
        cfg = cls(**kwargs)
        cfg.validate(allow_nextn=allow_nextn)
        return cfg

    @classmethod
    def from_checkpoint(cls, d: str, allow_nextn: bool = False) -> "KimiConfig":
        with open(os.path.join(d, "config.json"), "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh), allow_nextn=allow_nextn)

    def _lacs(self, k: str) -> Sequence[int]:
        v = self.linear_attn_config[k] if k in self.linear_attn_config else None
        if type(v) is list and all(type(x) is int for x in v):
            return v
        raise KimiConfigError(f"linear_attn_config[{k!r}] must be list[int]")

    @property
    def kda_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(l - 1 for l in self._lacs("kda_layers")))

    @property
    def full_attn_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(l - 1 for l in self._lacs("full_attn_layers")))

    @property
    def moe_layers(self) -> Tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if i >= self.first_k_dense_replace and i % self.moe_layer_freq == 0)

    @property
    def dense_layers(self) -> Tuple[int, ...]:
        moe_set = set(self.moe_layers)
        return tuple(i for i in range(self.num_hidden_layers) if i not in moe_set)

    @property
    def kda_num_heads(self) -> int:
        return int(self.linear_attn_config["num_heads"])

    @property
    def kda_head_dim(self) -> int:
        return int(self.linear_attn_config["head_dim"])

    @property
    def conv_kernel(self) -> int:
        return int(self.linear_attn_config["short_conv_kernel_size"])

    @property
    def kda_proj_size(self) -> int:
        return self.kda_num_heads * self.kda_head_dim

    @property
    def mla_q_proj_size(self) -> int:
        return self.num_attention_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)

    @property
    def mla_kv_a_size(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def mla_kv_b_size(self) -> int:
        return self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim)

    def validate(self, allow_nextn: bool = False) -> None:
        required_lin = ("num_heads", "head_dim", "short_conv_kernel_size", "kda_layers", "full_attn_layers")
        bad = (
            "KimiLinearForCausalLM" not in self.architectures
            or not (self.mla_use_nope and self.q_lora_rank is None and self.dtype == "bfloat16" and not self.tie_word_embeddings)
            or not ((self.num_nextn_predict_layers == 0 or allow_nextn) and self.moe_router_activation_func == "sigmoid")
            or not all(k in self.linear_attn_config for k in required_lin)
            or set(self.kda_layers) | set(self.full_attn_layers) != set(range(self.num_hidden_layers))
            or bool(set(self.kda_layers) & set(self.full_attn_layers))
            or self.kda_num_heads != self.num_attention_heads
        )
        if bad:
            raise KimiConfigError("KimiConfig validation failed")

    def summary(self) -> Dict[str, Any]:
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "kda_layers": list(self.kda_layers),
            "mla_layers": list(self.full_attn_layers),
            "moe_layers": list(self.moe_layers),
            "dense_layers": list(self.dense_layers),
            "kda_geometry": {
                "num_heads": self.kda_num_heads,
                "head_dim": self.kda_head_dim,
                "conv_kernel": self.conv_kernel,
                "proj_size": self.kda_proj_size,
            },
            "mla_geometry": {
                "q_proj_size": self.mla_q_proj_size,
                "kv_a_size": self.mla_kv_a_size,
                "kv_b_size": self.mla_kv_b_size,
                "kv_lora_rank": self.kv_lora_rank,
                "qk_nope_head_dim": self.qk_nope_head_dim,
                "qk_rope_head_dim": self.qk_rope_head_dim,
                "v_head_dim": self.v_head_dim,
            },
            "moe": {
                "num_experts": self.num_experts,
                "num_experts_per_token": self.num_experts_per_token,
                "num_shared_experts": self.num_shared_experts,
                "moe_intermediate_size": self.moe_intermediate_size,
                "routed_scaling_factor": self.routed_scaling_factor,
                "moe_renormalize": self.moe_renormalize,
                "grouped_topk_degenerate": self.num_expert_group == 1 and self.topk_group == 1,
            },
            "vocab_size": self.vocab_size,
            "dtype": self.dtype,
            "model_max_length": self.model_max_length,
            "num_nextn_predict_layers": self.num_nextn_predict_layers,
            "mla_use_nope": self.mla_use_nope,
            "head_dim_vestigial": self.head_dim,
            "extra_keys": list(self.extra_keys),
        }

    def with_hack_layer_num(self, hack: Any, allow_nextn: bool = False) -> "KimiConfig":
        if type(hack) is not int or not (1 <= hack <= self.num_hidden_layers):
            raise ValueError(f"hack_layer_num {hack!r} invalid")
        if hack == self.num_hidden_layers:
            return self
        new_lin = dict(
            self.linear_attn_config,
            kda_layers=[i + 1 for i in self.kda_layers if i < hack],
            full_attn_layers=[i + 1 for i in self.full_attn_layers if i < hack],
        )
        s = replace(self, num_hidden_layers=hack, linear_attn_config=new_lin)
        s.validate(allow_nextn=allow_nextn)
        return s


@dataclass(frozen=True)
class KimiLayerRoute:
    layer: int
    is_kda: bool
    is_moe: bool

    @property
    def is_mla(self) -> bool:
        return not self.is_kda

    @property
    def is_dense(self) -> bool:
        return not self.is_moe


def build_layer_routes(cfg: KimiConfig) -> Tuple[KimiLayerRoute, ...]:
    kda_set, moe_set = set(cfg.kda_layers), set(cfg.moe_layers)
    return tuple(KimiLayerRoute(i, i in kda_set, i in moe_set) for i in range(cfg.num_hidden_layers))


def state_pool_bytes(cfg: KimiConfig, num_slots: int, gdn_conv_f32: bool = False) -> int:
    if num_slots <= 0:
        raise ValueError(f"num_slots must be positive, got {num_slots}")
    rec_b = cfg.kda_num_heads * cfg.kda_head_dim * cfg.kda_head_dim * 4
    conv_b = 3 * cfg.kda_proj_size * (cfg.conv_kernel - 1) * (4 if gdn_conv_f32 else 2)
    return len(cfg.kda_layers) * (rec_b + conv_b) * int(num_slots)


def memory_summary(cfg: KimiConfig) -> Dict[str, Any]:
    rs = [cfg.kda_num_heads, cfg.kda_head_dim, cfg.kda_head_dim]
    cs = [3 * cfg.kda_proj_size, cfg.conv_kernel - 1]
    ps = len(cfg.kda_layers) * (math.prod(rs) * 4 + math.prod(cs) * 2)
    lt = cfg.mla_kv_a_size * 2 * len(cfg.full_attn_layers)
    return {
        "layer_type_table": {
            "kda_layers": len(cfg.kda_layers),
            "mla_layers": len(cfg.full_attn_layers),
            "moe_layers": len(cfg.moe_layers),
            "dense_layers": len(cfg.dense_layers),
            "total_layers": cfg.num_hidden_layers,
            "num_nextn_predict_layers": cfg.num_nextn_predict_layers,
        },
        "state_dtypes": {"recurrent": "fp32", "conv": "bf16"},
        "recurrent_state_shape": rs,
        "conv_state_shape": cs,
        "fixed_state_bytes_per_seq": ps,
        "fixed_state_per_seq_mib": round(ps / (1 << 20), 4),
        "mla_latent_bytes_per_token": lt,
        "mla_latent_per_token_kib": round(lt / (1 << 10), 4),
        "at_1m": {"mla_latent_gib_per_seq": round((lt * (1 << 20)) / (1 << 30), 4)},
    }


@dataclass(frozen=True)
class KimiMtpConfig:
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    num_hidden_layers: int
    draft_layer_idx: int
    eh_cat_hidden_first: bool = True
    tie_word_embeddings: bool = True

    @classmethod
    def fabricated(
        cls,
        hidden_size: int,
        vocab_size: int,
        *,
        head_dim: int = 128,
        num_kv_heads: int = 2,
        intermediate_size: Optional[int] = None,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        num_hidden_layers: int = 0,
    ) -> "KimiMtpConfig":
        if (
            any(type(v) is not int or v <= 0 for v in (head_dim, hidden_size, num_kv_heads))
            or hidden_size % head_dim != 0
            or (hidden_size // head_dim) % num_kv_heads != 0
        ):
            raise ValueError(f"invalid fabricated MTP geometry hidden={hidden_size!r} hd={head_dim!r} kvh={num_kv_heads!r}")
        return cls(
            int(hidden_size),
            hidden_size // head_dim,
            int(num_kv_heads),
            int(head_dim),
            int(hidden_size if intermediate_size is None else intermediate_size),
            int(vocab_size),
            float(rms_norm_eps),
            float(rope_theta),
            int(num_hidden_layers),
            int(num_hidden_layers),
        )


@dataclass(frozen=True)
class KimiPoolParams:
    state_slots: int
    mla_num_blocks: int
    mla_page_tokens: int
    mtp_draft_num_blocks: Optional[int] = None
    mtp_draft_page_tokens: Optional[int] = None
    state_compact: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class KdaStatePoolSpec:
    num_slots: int
    recurrent_shape: Tuple[int, int, int]
    recurrent_dtype: str
    conv_shape: Tuple[int, ...]
    conv_dtype: str
    layers: Tuple[int, ...]
    gdn_layout: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "num_slots": self.num_slots,
            "recurrent_shape": list(self.recurrent_shape),
            "recurrent_dtype": self.recurrent_dtype,
            "conv_shape": list(self.conv_shape),
            "conv_dtype": self.conv_dtype,
            "layers": list(self.layers),
            "gdn_layout": self.gdn_layout,
        }


@dataclass(frozen=True)
class MlaLatentPoolSpec:
    num_blocks: int
    page_tokens: int
    latent_dim: int
    dtype: str
    layers: Tuple[int, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "page_tokens": self.page_tokens,
            "latent_dim": self.latent_dim,
            "dtype": self.dtype,
            "layers": list(self.layers),
        }


@dataclass(frozen=True)
class KimiPoolBinding:
    kda_state: KdaStatePoolSpec
    mla_latent: MlaLatentPoolSpec

    def as_dict(self) -> Dict[str, Any]:
        return {"kda_state": self.kda_state.as_dict(), "mla_latent": self.mla_latent.as_dict()}


def parse_pools(cfg_map: Mapping[str, Any]) -> KimiPoolParams:
    raw = cfg_map["pools"] if "pools" in cfg_map else None
    if type(raw) is not dict or (set(raw) - {TAG_KDA_STATE, TAG_MLA_KV, TAG_MTP_DRAFT}) or TAG_KDA_STATE not in raw or TAG_MLA_KV not in raw:
        raise ValueError(f"init config requires valid pools dict, got {raw!r}")
    _d = lambda k, f: raw[k] if type(raw[k]) is dict else {f: raw[k]}
    _pg = lambda t, d, df: positive_pool_field(
        t, "page_size", d["page_size"] if ("page_size" in d and d["page_size"] is not None) else (d["page_tokens"] if "page_tokens" in d else None), df
    )
    slots, compact = mamba_budget.resolve_state_slots(TAG_KDA_STATE, _d(TAG_KDA_STATE, "slots"))
    ml_r = _d(TAG_MLA_KV, "num_blocks")
    dr = _d(TAG_MTP_DRAFT, "num_blocks") if (TAG_MTP_DRAFT in raw and raw[TAG_MTP_DRAFT] is not None) else None
    mla_b = positive_pool_field(TAG_MLA_KV, "num_blocks", ml_r["num_blocks"] if "num_blocks" in ml_r else None)
    mla_pt = _pg(TAG_MLA_KV, ml_r, DEFAULT_MLA_PAGE_TOKENS)
    return KimiPoolParams(
        slots,
        mla_b,
        mla_pt,
        positive_pool_field(TAG_MTP_DRAFT, "num_blocks", dr["num_blocks"] if "num_blocks" in dr else None) if dr else None,
        _pg(TAG_MTP_DRAFT, dr, mla_pt) if dr else None,
        compact,
    )


def pool_gdn_layout(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    if cfg_map and "pool_gdn_layout" in cfg_map and cfg_map["pool_gdn_layout"] is not None:
        return bool(cfg_map["pool_gdn_layout"])
    return True


def pools_state_panel(r: Any) -> Dict[str, Any]:
    sc = r.state_compact
    mb = r.mtp_num_blocks
    kda_entry: Dict[str, Any] = {"slots": r.state_slots, "bytes": r.state_pool_bytes}
    if sc is not None:
        kda_entry["compact"] = dict(sc)
    out: Dict[str, Any] = {
        TAG_KDA_STATE: kda_entry,
        TAG_MLA_KV: {"num_blocks": r.mla_num_blocks, "page_tokens": r.mla_page_tokens},
    }
    if mb is not None:
        out[TAG_MTP_DRAFT] = {"num_blocks": mb, "page_tokens": r.mtp_draft_page_tokens}
    return out


def bind_pools(
    cfg_or_mem: Any, state_slots: int, mla_num_blocks: int, mla_page_tokens: int, gdn_layout: bool = False
) -> KimiPoolBinding:
    if any(type(v) is not int or v <= 0 for v in (state_slots, mla_num_blocks, mla_page_tokens)):
        raise ValueError("pool dimensions must be positive ints")
    cfg = cfg_or_mem if type(cfg_or_mem) is KimiConfig else cfg_or_mem.cfg
    h, d, cc, cw = cfg.kda_num_heads, cfg.kda_head_dim, 3 * cfg.kda_proj_size, cfg.conv_kernel - 1
    kda = KdaStatePoolSpec(
        int(state_slots),
        (h, d, d),
        "fp32",
        (cw, cc) if gdn_layout else (cc, cw),
        "fp32" if gdn_layout else "bf16",
        tuple(cfg.kda_layers),
        bool(gdn_layout),
    )
    mla = MlaLatentPoolSpec(int(mla_num_blocks), int(mla_page_tokens), cfg.mla_kv_a_size, "bf16", tuple(cfg.full_attn_layers))
    return KimiPoolBinding(kda, mla)


def spmd_tp_size(cfg_map: Optional[Mapping[str, Any]] = None) -> int:
    r = (cfg_map[SPMD_TP_CONFIG_KEY] if SPMD_TP_CONFIG_KEY in cfg_map else 0) if cfg_map is not None else 0
    if r is None or r is False:
        return 0
    if type(r) is int and r >= 0:
        return 0 if r <= 1 else int(r)
    raise ValueError(f"{SPMD_TP_CONFIG_KEY} must be int >= 0, got {r!r}")


@dataclass(frozen=True)
class KimiSpmdPlan:
    tp_size: int
    hidden_size: int
    num_layers: int
    kda_heads: int
    kda_heads_local: int
    kda_head_dim: int
    mla_heads: int
    mla_heads_local: int
    qk_nope_dim: int
    qk_rope_dim: int
    v_head_dim: int
    kv_lora_rank: int
    num_experts: int
    experts_local: int
    topk: int
    moe_inter: int
    shared_inter: int
    shared_inter_local: int
    dense_inter: int
    dense_inter_local: int
    conv_kernel: int

    def summary(self) -> Dict[str, int]:
        return {
            "tp_size": self.tp_size,
            "kda_heads_local": self.kda_heads_local,
            "mla_heads_local": self.mla_heads_local,
            "experts_local": self.experts_local,
            "dense_inter_local": self.dense_inter_local,
            "shared_inter_local": self.shared_inter_local,
            "allreduces_per_layer": 2,
        }


def build_spmd_plan(cfg: Any, tp_size: int) -> KimiSpmdPlan:
    if type(tp_size) is not int or tp_size < 1:
        raise ValueError(f"SPMD tp_size must be int >= 1, got {tp_size!r}")
    tp = int(tp_size)
    kh, mh = int(cfg.kda_num_heads), int(cfg.num_attention_heads)
    ex, di, mi = int(cfg.num_experts), int(cfg.intermediate_size), int(cfg.moe_intermediate_size)
    si = mi * int(cfg.num_shared_experts)
    if any(val % tp != 0 for val in (kh, mh, ex, di, si)):
        raise ValueError(f"Kimi SPMD TP={tp} divisibility error")
    return KimiSpmdPlan(
        tp,
        int(cfg.hidden_size),
        int(cfg.num_hidden_layers),
        kh,
        kh // tp,
        int(cfg.kda_head_dim),
        mh,
        mh // tp,
        int(cfg.qk_nope_head_dim),
        int(cfg.qk_rope_head_dim),
        int(cfg.v_head_dim),
        int(cfg.kv_lora_rank),
        ex,
        ex // tp,
        int(cfg.num_experts_per_token),
        mi,
        si,
        si // tp,
        di,
        di // tp,
        int(cfg.conv_kernel),
    )


_SPEC_MAP = {
    k: sp
    for sp, ks in (
        (
            (),
            (
                "ln_input",
                "ln_post",
                "kda.f_a_proj",
                "kda.g_a_proj",
                "kda.o_norm",
                "mla.kv_a_proj_with_mqa",
                "mla.kv_a_layernorm",
                "moe.gate",
                "moe.e_score_correction_bias",
            ),
        ),
        (
            ("tp", None),
            (
                "kda.q_proj",
                "kda.k_proj",
                "kda.v_proj",
                "kda.f_b_proj",
                "kda.g_b_proj",
                "kda.b_proj",
                "mla.q_proj",
                "mla.kv_b_proj",
                "dense.gate_proj",
                "dense.up_proj",
                "moe.shared.gate_proj",
                "moe.shared.up_proj",
            ),
        ),
        (("tp", None, None), ("kda.q_conv1d", "kda.k_conv1d", "kda.v_conv1d")),
        (("tp",), ("kda.A_log", "kda.dt_bias")),
        ((None, "tp"), ("kda.o_proj", "mla.o_proj", "dense.down_proj", "moe.shared.down_proj")),
        (("ep", None, None), ("moe.w13", "moe.w2")),
        (("ep", None, None, None), ("moe.w13_scale", "moe.w2_scale")),
    )
    for k in ks
}


def _lookup_spec(rk: Any, tp: Any, ep: Any) -> Tuple[Any, ...]:
    if rk in ("model.embed_tokens", "model.norm"):
        return ()
    m = _LAYER_SUFFIX_RE.match(str(rk))
    if m is None or m.group(2) not in _SPEC_MAP:
        raise KeyError(f"Unknown Kimi runner_key: {rk!r}")
    return tuple((tp if a == "tp" else (ep if a == "ep" else a)) for a in _SPEC_MAP[m.group(2)])


def weight_partition_spec(rk: Any) -> Tuple[Any, ...]:
    return _lookup_spec(rk, SPMD_AXIS_NAME, SPMD_AXIS_NAME)


def phase_weight_spec(rk: Any, mc: Any, ph: str) -> Tuple[Any, ...]:
    tp = SPMD_AXIS_NAME if int(mc.prefill_tp_size if ph == "prefill" else mc.decode_tp_size) > 1 else None
    ep = (mc.ep_axis_for_prefill if mc.uses_ep_prefill else None) if ph == "prefill" else (mc.ep_axis_for_decode if mc.uses_ep_decode else None)
    return _lookup_spec(rk, tp, ep)


def phase_pool_specs(mc: Any, ph: str, gdn: bool) -> Dict[str, Tuple[Any, ...]]:
    tp = SPMD_AXIS_NAME if int(mc.prefill_tp_size if ph == "prefill" else mc.decode_tp_size) > 1 else None
    if mc.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED and mc.uses_dp:
        bax = "cp" if (ph == "prefill" and mc.prefill_cp_size > 1) else ("dp" if ph == "decode" else None)
    else:
        bax = None
    return {
        "rec": (bax, tp, None, None),
        "conv": (bax, None, tp) if gdn else (bax, tp, None),
        "lat": (bax, None, None) if bax is not None else (),
    }


def _tp_conv_order(arr: Any, tp_size: int, gdn: bool, xp: Any, pack: bool) -> Any:
    if xp is None:
        import numpy as xp
    s, tp = tuple(int(x) for x in arr.shape), int(tp_size)
    ch3 = s[2] if gdn else s[1]
    if ch3 % (3 * tp) != 0:
        raise ValueError(f"conv 3C={ch3} not divisible by 3*tp={3 * tp}")
    d1, d2 = (3, tp) if pack else (tp, 3)
    if gdn:
        return xp.swapaxes(arr.reshape(s[0], s[1], d1, d2, ch3 // (3 * tp)), 2, 3).reshape(s)
    return xp.swapaxes(arr.reshape(s[0], d1, d2, ch3 // (3 * tp), s[2]), 1, 2).reshape(s)


def pack_conv_pool_tp_order(a: Any, tp: int, gdn: bool, xp: Any = None) -> Any:
    return _tp_conv_order(a, tp, gdn, xp, True)


def unpack_conv_pool_tp_order(a: Any, tp: int, gdn: bool, xp: Any = None) -> Any:
    return _tp_conv_order(a, tp, gdn, xp, False)


@dataclass(frozen=True)
class KimiCudaGraphConfig:
    enable_cuda_graph: bool
    whole_step: bool
    decode_jit: bool
    prefill_jit: bool
    decode_buckets: Tuple[int, ...]
    prefill_token_buckets: Tuple[int, ...]
    cp_method: str
    aot_dispatch: bool
    precompile_workers: int
    assert_no_runtime_compile: bool = True


@dataclass(frozen=True)
class KimiParallelPlan:
    mode_cfg: Any
    kda_heads: int
    mla_heads: int
    kda_head_dim: int
    qk_nope_dim: int
    qk_rope_dim: int
    v_head_dim: int
    kv_lora_rank: int
    num_experts: int
    moe_inter: int
    shared_inter: int
    dense_inter: int
    conv_kernel: int
    hidden_size: int
    num_layers: int

    @property
    def is_spmd(self) -> bool:
        return self.mode_cfg.prefill_mode != "single" or self.mode_cfg.decode_mode != "single"

    @property
    def kv_layout(self) -> str:
        return str(self.mode_cfg.kv_layout)

    def phase_dims(self, p: str) -> Tuple[int, int, int, str]:
        if p == "prefill":
            return (
                self.mode_cfg.prefill_cp_size,
                self.mode_cfg.prefill_tp_size,
                self.mode_cfg.prefill_ep_size,
                self.mode_cfg.prefill_mode,
            )
        return (
            self.mode_cfg.decode_dp_size,
            self.mode_cfg.decode_tp_size,
            self.mode_cfg.decode_ep_size,
            self.mode_cfg.decode_mode,
        )

    def summary(self) -> Dict[str, Any]:
        mc = self.mode_cfg
        return {
            "prefill_mode": mc.prefill_mode,
            "decode_mode": mc.decode_mode,
            "prefill_cp_size": mc.prefill_cp_size,
            "prefill_tp_size": mc.prefill_tp_size,
            "prefill_ep_size": mc.prefill_ep_size,
            "decode_dp_size": mc.decode_dp_size,
            "decode_tp_size": mc.decode_tp_size,
            "decode_ep_size": mc.decode_ep_size,
            "stage_devices": mc.stage_devices_count,
            "kv_layout": mc.kv_layout,
            "legacy_source": mc.legacy_source,
        }


def _bool_opt(cfg: Mapping[str, Any], k: str, d: bool) -> bool:
    if not cfg or k not in cfg or cfg[k] is None:
        return d
    if type(cfg[k]) is bool:
        return bool(cfg[k])
    raise ValueError(f"{k} must be bool, got {cfg[k]!r}")


def resolve_cuda_graph_config(cfg_map: Optional[Mapping[str, Any]]) -> KimiCudaGraphConfig:
    cfg = cfg_map or {}
    cg = _bool_opt(cfg, "enable_cuda_graph", True)
    per_l = _bool_opt(cfg, "spmd_per_layer", False) or _bool_opt(cfg, "per_layer", False)
    dj = _bool_opt(cfg, "decode_jit", cg)
    pj = _bool_opt(cfg, "prefill_jit", cg)
    cp_m = str((cfg["cp_attention_method"] if "cp_attention_method" in cfg else None) or "ring").strip().lower()
    if cp_m not in ("ring", "allgather"):
        raise ValueError(f"cp_attention_method must be 'ring' or 'allgather', got {cp_m!r}")
    dec_b = DEFAULT_DECODE_BUCKETS if ("decode_buckets" not in cfg or cfg["decode_buckets"] is None) else batch_meta.positive_buckets(cfg["decode_buckets"], "decode_buckets")
    pre_b = DEFAULT_PREFILL_Q_BUCKETS if ("prefill_token_buckets" not in cfg or cfg["prefill_token_buckets"] is None) else batch_meta.positive_buckets(cfg["prefill_token_buckets"], "prefill_token_buckets")
    return KimiCudaGraphConfig(
        cg,
        False if per_l else _bool_opt(cfg, "whole_step", cg or dj or pj),
        dj,
        pj,
        dec_b,
        pre_b,
        cp_m,
        bool(aot_compile.aot_dispatch_enabled(cfg).value),
        int(aot_compile.precompile_workers_from(cfg)),
        _bool_opt(cfg, "assert_no_runtime_compile", True),
    )


def resolve_kimi_parallel_plan(
    cfg: Any, cfg_map: Optional[Mapping[str, Any]], *, visible_devices: Optional[int] = None
) -> KimiParallelPlan:
    raw = None if cfg_map is None else dict(cfg_map)
    if (
        raw is not None
        and visible_devices is not None
        and int(visible_devices) >= 8
        and ("device_indices" not in raw or raw["device_indices"] is None)
        and ("stage_device_count" not in raw or raw["stage_device_count"] is None)
        and (raw["pp_size"] if "pp_size" in raw else None) in (None, 1)
        and not any((k in raw and raw[k] is not None) for k in ("tp_size", "spmd_tp", "prefill_tp_size", "decode_tp_size", "ep_size"))
    ):
        pre_u = {"": "cp_tp_ep", "auto": "cp_tp_ep", "cp": "cp_tp", "cp_ep": "cp_tp_ep"}
        dec_u = {"": "dp_tp_ep", "auto": "dp_tp_ep", "dp": "dp_tp", "dp_ep": "dp_tp_ep"}
        pm = str((raw["prefill_parallel_mode"] if "prefill_parallel_mode" in raw else None) or "").strip().lower()
        dm = str((raw["decode_parallel_mode"] if "decode_parallel_mode" in raw else None) or "").strip().lower()
        cp_r, dp_r = (raw["cp_size"] if "cp_size" in raw else None), (raw["dp_size"] if "dp_size" in raw else None)
        if pm in pre_u and dm in dec_u and type(cp_r) is int and type(dp_r) is int and cp_r == dp_r >= 2 and int(visible_devices) > cp_r and int(visible_devices) % cp_r == 0:
            tp_a = int(visible_devices) // cp_r
            np_m, nd_m = pre_u[pm], dec_u[dm]
            need_ep = np_m.endswith("_ep") or nd_m.endswith("_ep")
            if (
                int(cfg.kda_num_heads) % max(cp_r, tp_a) == 0
                and int(cfg.num_attention_heads) % tp_a == 0
                and (not need_ep or int(cfg.num_experts) % int(visible_devices) == 0)
                and int(cfg.intermediate_size) % tp_a == 0
                and (int(cfg.moe_intermediate_size) * int(cfg.num_shared_experts)) % tp_a == 0
            ):
                upd: Dict[str, Any] = {"tp_size": tp_a, "prefill_parallel_mode": np_m, "decode_parallel_mode": nd_m}
                if need_ep:
                    upd["ep_size"] = int(visible_devices)
                raw.update(upd)
    mc = resolve_spmd_plan(raw, is_moe=True, supports_pp=False, visible_devices=visible_devices).mode
    if mc.uses_dp and mc.kv_layout != spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
        raise spmd_mesh.ParallelConfigError(f"Kimi DP decode requires kv_pool_layout='page_sharded', got {mc.kv_layout!r}")
    for lbl, par, tp, ep in (
        ("prefill_cp_tp", mc.prefill_cp_size, mc.prefill_tp_size, mc.prefill_ep_size),
        ("decode_dp_tp", mc.decode_dp_size, mc.decode_tp_size, mc.decode_ep_size),
    ):
        if par * tp > 1 and any(
            div > 1 and val % div != 0
            for val, div in (
                (int(cfg.kda_num_heads), max(tp, par) if "cp" in lbl else tp),
                (int(cfg.num_attention_heads), tp),
                (int(cfg.num_experts), ep),
                (int(cfg.intermediate_size), tp),
                (int(cfg.moe_intermediate_size) * int(cfg.num_shared_experts), tp),
            )
        ):
            raise ValueError(f"Kimi {lbl} divisibility error")
    mi = int(cfg.moe_intermediate_size)
    return KimiParallelPlan(
        mc,
        int(cfg.kda_num_heads),
        int(cfg.num_attention_heads),
        int(cfg.kda_head_dim),
        int(cfg.qk_nope_head_dim),
        int(cfg.qk_rope_head_dim),
        int(cfg.v_head_dim),
        int(cfg.kv_lora_rank),
        int(cfg.num_experts),
        mi,
        mi * int(cfg.num_shared_experts),
        int(cfg.intermediate_size),
        int(cfg.conv_kernel),
        int(cfg.hidden_size),
        int(cfg.num_hidden_layers),
    )


def order_tpu_ring_devices(devices: Sequence[Any], cfg_map: Optional[Mapping[str, Any]] = None) -> Sequence[Any]:
    if len(devices) <= 1 or (cfg_map is not None and "device_indices" in cfg_map and cfg_map["device_indices"] is not None):
        return list(devices)
    pp_raw: Any = 1
    if cfg_map is not None:
        if "pp_size" in cfg_map and cfg_map["pp_size"] is not None:
            pp_raw = cfg_map["pp_size"]
        elif "parallel" in cfg_map and type(cfg_map["parallel"]) is dict:
            par = cfg_map["parallel"]
            pp_raw = par["pp_size"] if "pp_size" in par else 1
    return spmd_mesh.order_tpu_ring_devices(list(devices), pp_size=max(1, int(pp_raw or 1)))


def mla_attention_scale(c: Any) -> float:
    return float((c.qk_nope_head_dim + c.qk_rope_head_dim) ** -0.5)


def mesh_cache_key(m: Any) -> Tuple[Any, Tuple[str, ...]]:
    return (spmd_mesh.device_ids(list(m.devices.flat)), tuple(m.axis_names))


def choose_bucket(actual: int, buckets: Sequence[int], *, align: int = 1) -> int:
    a, al = max(1, int(actual)), max(1, int(align))
    need = ((a + al - 1) // al) * al
    if buckets and any(int(b) >= need and int(b) % al == 0 for b in buckets):
        return batch_meta.pick_bucket(a, buckets, align=al)
    p2 = 1 << (a - 1).bit_length()
    return ((p2 + al - 1) // al) * al
