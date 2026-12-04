# -*- coding: utf-8 -*-
"""Qwen3.5 hybrid GDN/FullAttn config, TP alignment, sharding, and runner-mode helpers."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
import sys
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core import prefill_contract
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, rope as mod_rope
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import pp_stage_slice as w_pp, quant_bind as w_qb, spec_bind as w_sb

QWEN35_ARCHS = (
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForCausalLM",
)
QWEN35_MODEL_TYPES = ("qwen3_5_moe", "qwen3_5", "qwen3_5_moe_text", "qwen3_5_text")
LAYER_LINEAR = "linear_attention"
LAYER_FULL = "full_attention"
VALID_LAYER_TYPES = (LAYER_LINEAR, LAYER_FULL)
ROPE_DEFAULT_THETA = 10_000_000.0
ROPE_DEFAULT_PARTIAL = 0.25
ROPE_DEFAULT_SECTION = (11, 11, 10)
DEFAULT_KV_PAGE_TOKENS = 16
DEFAULT_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_PREFILL_TOKEN_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_PREFILL_Q_BUCKETS = prefill_contract.DEFAULT_PREFILL_Q_BUCKETS
Q_CHUNK = prefill_contract.Q_CHUNK
TAG_GDN_STATE = "gdn_state"
TAG_FULL_ATTN_KV = "full_attn_kv"
TAG_DRAFT_KV = "draft_kv"


class Qwen35ConfigError(ValueError):
    pass


class Qwen35PendingError(NotImplementedError):
    pass


def _is_map(obj: Any) -> bool:
    return type(obj) in (dict, MappingProxyType)


def _m(d: Optional[Mapping[str, Any]], k: str, default: Any = None) -> Any:
    return d[k] if (d is not None and k in d) else default


def _req_int(d: Mapping[str, Any], k: str, default: Optional[int] = None, *, min_val: int = 1) -> int:
    raw_v = d[k] if k in d else default
    v = default if raw_v is None and default is not None else raw_v
    if type(v) is not int or v < min_val:
        raise Qwen35ConfigError(f"Qwen3.5 {k!r} must be int >= {min_val}, got {v!r}")
    return int(v)


@dataclass(frozen=True)
class Qwen35Config:
    architectures: Tuple[str, ...]
    model_type: str
    text_model_type: str
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    tie_word_embeddings: bool
    layer_types: Tuple[str, ...]
    full_attention_interval: int
    mlp_only_layers: Tuple[int, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    mamba_ssm_dtype: str
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attention_bias: bool
    attn_output_gate: bool
    rope_theta: float
    partial_rotary_factor: float
    mrope_interleaved: bool
    mrope_section: Tuple[int, int, int]
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    intermediate_size: int
    hidden_act: str
    dtype: str
    mtp_num_hidden_layers: int = 0
    mtp_use_dedicated_embeddings: bool = False
    quantization_config: Optional[Dict[str, Any]] = None

    @property
    def rope_parameters(self) -> Dict[str, Any]:
        return {
            "rope_type": "default",
            "rope_theta": float(self.rope_theta),
            "partial_rotary_factor": float(self.partial_rotary_factor),
            "mrope_interleaved": bool(self.mrope_interleaved),
            "mrope_section": list(self.mrope_section),
        }

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0 and self.num_experts_per_tok > 0

    @property
    def gdn_layers(self) -> Tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == LAYER_LINEAR)

    @property
    def full_attn_layers(self) -> Tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_types) if k == LAYER_FULL)

    @property
    def num_gdn_layers(self) -> int:
        return len(self.gdn_layers)

    @property
    def num_full_attn_layers(self) -> int:
        return len(self.full_attn_layers)

    @property
    def gdn_k_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_k_dim + self.gdn_value_dim

    @property
    def gdn_gates_dim(self) -> int:
        return self.linear_num_value_heads

    @property
    def gdn_conv_shape(self) -> Tuple[int, int]:
        return (self.gdn_conv_dim, max(0, self.linear_conv_kernel_dim - 1))

    @property
    def gdn_recurrent_shape(self) -> Tuple[int, int, int]:
        return (self.linear_num_value_heads, self.linear_key_head_dim, self.linear_value_head_dim)

    @property
    def full_attn_q_proj_size(self) -> int:
        return self.num_attention_heads * self.head_dim * (2 if self.attn_output_gate else 1)

    @property
    def full_attn_kv_proj_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def full_attn_o_in_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def mtp_fc_size(self) -> Tuple[int, int]:
        return (self.hidden_size, 2 * self.hidden_size)

    @property
    def gdn_layer_state_bytes(self) -> int:
        conv_b = 2 if str(self.dtype).lower() in ("bfloat16", "float16", "bf16", "fp16") else 4
        ssm_b = 4 if str(self.mamba_ssm_dtype).lower() in ("float32", "fp32", "f32") else 2
        conv_n = self.gdn_conv_dim * max(0, self.linear_conv_kernel_dim - 1) * conv_b
        ssm_n = self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim * ssm_b
        return conv_n + ssm_n

    @property
    def state_bytes_per_slot(self) -> int:
        return self.num_gdn_layers * self.gdn_layer_state_bytes

    def state_pool_bytes(self, slots: int) -> int:
        if type(slots) is not int or slots <= 0:
            raise Qwen35ConfigError(f"slots must be positive int, got {slots!r}")
        return int(slots) * self.state_bytes_per_slot

    def layer_kind(self, layer_idx: int) -> str:
        idx = int(layer_idx)
        if not 0 <= idx < self.num_hidden_layers:
            raise Qwen35ConfigError(f"layer_idx {idx} out of [0, {self.num_hidden_layers})")
        return self.layer_types[idx]

    def is_moe_layer(self, li: int) -> bool:
        return self.is_moe and int(li) not in self.mlp_only_layers

    def kv_layers_table(self) -> Dict[str, List[int]]:
        return {"gdn_layers": list(self.gdn_layers), "full_attn_layers": list(self.full_attn_layers)}

    def stage_layer_table(self, stage: Any) -> Dict[str, List[int]]:
        owned = set(stage.loaded_layers())
        return {
            "gdn_layers": [i for i in self.gdn_layers if i in owned],
            "full_attn_layers": [i for i in self.full_attn_layers if i in owned],
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "text_model_type": self.text_model_type,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            "layer_table": self.kv_layers_table(),
            "full_attn_geometry": {
                "num_heads": self.num_attention_heads,
                "num_kv_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
            },
            "gdn_geometry": {
                "key_heads": self.linear_num_key_heads,
                "value_heads": self.linear_num_value_heads,
                "key_head_dim": self.linear_key_head_dim,
                "value_head_dim": self.linear_value_head_dim,
                "conv_kernel": self.linear_conv_kernel_dim,
            },
            "moe": {
                "is_moe": self.is_moe,
                "num_experts": self.num_experts,
                "topk": self.num_experts_per_tok,
                "moe_inter": self.moe_intermediate_size,
                "shared_inter": self.shared_expert_intermediate_size,
            },
            "mtp": {"num_layers": self.mtp_num_hidden_layers},
        }

    def memory_summary(self) -> Dict[str, int]:
        return {
            "state_bytes_per_slot": self.state_bytes_per_slot,
            "gdn_layer_state_bytes": self.gdn_layer_state_bytes,
            "num_gdn_layers": self.num_gdn_layers,
            "num_full_attn_layers": self.num_full_attn_layers,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Qwen35Config":
        if not _is_map(raw):
            raise Qwen35ConfigError(f"config must be mapping, got {type(raw).__name__}")
        tc = _m(raw, "text_config")
        text = tc if _is_map(tc) else raw
        raw_mt = str(_m(raw, "model_type") or "")
        text_mt = str(_m(text, "model_type") or raw_mt or "qwen3_5")
        if (raw_mt and raw_mt not in QWEN35_MODEL_TYPES) or (text_mt and text_mt not in QWEN35_MODEL_TYPES):
            raise Qwen35ConfigError(f"unexpected model_type {raw_mt!r} / {text_mt!r}")
        nl = _req_int(text, "num_hidden_layers")
        iv = _req_int(text, "full_attention_interval", 4)
        if _m(text, "layer_types") is None:
            lt = tuple(LAYER_FULL if ((i + 1) % iv == 0) else LAYER_LINEAR for i in range(nl))
        else:
            lt = tuple(str(x) for x in text["layer_types"])
        if len(lt) != nl or any(k not in VALID_LAYER_TYPES for k in lt):
            raise Qwen35ConfigError(f"invalid layer_types length={len(lt)}/{nl}")
        hd = _req_int(text, "head_dim", 256)
        nh = _req_int(text, "num_attention_heads")
        nkv = _req_int(text, "num_key_value_heads", nh)
        nk = _req_int(text, "linear_num_key_heads")
        nv = _req_int(text, "linear_num_value_heads")
        if nh % nkv != 0 or nv < nk or nv % nk != 0:
            raise Qwen35ConfigError(f"head divisibility invalid: attn={nh}/{nkv}, gdn={nv}/{nk}")
        rp = _m(text, "rope_parameters") or _m(text, "rope_scaling") or _m(raw, "rope_parameters") or {}
        sec_r = tuple(int(x) for x in _m(rp, "mrope_section", ROPE_DEFAULT_SECTION))
        sec = (sec_r[0], sec_r[1], sec_r[2]) if len(sec_r) >= 3 else ROPE_DEFAULT_SECTION
        pf = float(_m(rp, "partial_rotary_factor", _m(text, "partial_rotary_factor", ROPE_DEFAULT_PARTIAL)))
        if pf <= 0.0 or int(round(hd * pf)) < 2 or int(round(hd * pf)) % 2 != 0:
            raise Qwen35ConfigError(f"invalid partial_rotary_factor={pf} for head_dim={hd}")
        qcfg = _m(raw, "quantization_config") or _m(text, "quantization_config")
        return cls(
            tuple(str(a) for a in _m(raw, "architectures", ())),
            raw_mt or text_mt,
            text_mt,
            _req_int(text, "hidden_size"),
            nl,
            _req_int(text, "vocab_size"),
            _req_int(text, "max_position_embeddings", 32768),
            float(_m(text, "rms_norm_eps", 1e-6)),
            bool(_m(raw, "tie_word_embeddings", _m(text, "tie_word_embeddings", False))),
            lt,
            iv,
            tuple(int(i) for i in _m(text, "mlp_only_layers", ())),
            nk,
            nv,
            _req_int(text, "linear_key_head_dim", 128),
            _req_int(text, "linear_value_head_dim", 128),
            _req_int(text, "linear_conv_kernel_dim", 4),
            str(_m(text, "mamba_ssm_dtype", "float32")),
            nh,
            nkv,
            hd,
            bool(_m(text, "attention_bias", False)),
            bool(_m(text, "attn_output_gate", True)),
            float(_m(rp, "rope_theta", _m(text, "rope_theta", ROPE_DEFAULT_THETA))),
            pf,
            bool(_m(rp, "mrope_interleaved", True)),
            sec,
            _req_int(text, "num_experts", 0, min_val=0),
            _req_int(text, "num_experts_per_tok", 0, min_val=0),
            _req_int(text, "moe_intermediate_size", 0, min_val=0),
            _req_int(text, "shared_expert_intermediate_size", 0, min_val=0),
            _req_int(text, "intermediate_size", 0, min_val=0),
            str(_m(text, "hidden_act", "silu")),
            str(_m(text, "dtype", _m(text, "torch_dtype", "bfloat16"))),
            _req_int(text, "mtp_num_hidden_layers", 0, min_val=0),
            bool(_m(text, "mtp_use_dedicated_embeddings", False)),
            dict(qcfg) if _is_map(qcfg) else None,
        )

    @classmethod
    def from_dir(cls, model_dir: str) -> "Qwen35Config":
        path = os.path.join(model_dir, "config.json")
        if not os.path.isfile(path):
            raise Qwen35ConfigError(f"missing config.json at {path!r}")
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


Qwen35SpmdConfig = Qwen35Config


def check_qwen35_tp_alignment(cfg: Qwen35Config, tp_size: int) -> None:
    tp = int(tp_size)
    if tp <= 1:
        return
    checks = (
        (cfg.num_attention_heads % tp == 0, f"num_attention_heads={cfg.num_attention_heads} % tp={tp}"),
        (
            (cfg.num_key_value_heads % tp == 0 if cfg.num_key_value_heads >= tp else tp % cfg.num_key_value_heads == 0),
            f"kv_heads={cfg.num_key_value_heads} vs tp={tp}",
        ),
        (cfg.linear_num_key_heads % tp == 0 and cfg.linear_num_value_heads % tp == 0, f"GDN heads vs tp={tp}"),
        ((not cfg.is_moe) or cfg.moe_intermediate_size % tp == 0, f"moe_inter={cfg.moe_intermediate_size} % tp={tp}"),
        (
            cfg.shared_expert_intermediate_size == 0 or cfg.shared_expert_intermediate_size % tp == 0,
            f"shared_inter vs tp={tp}",
        ),
        (cfg.intermediate_size == 0 or cfg.intermediate_size % tp == 0, f"inter vs tp={tp}"),
    )
    for ok, msg in checks:
        if not ok:
            raise Qwen35ConfigError(f"TP alignment failed: {msg}")


@dataclass(frozen=True)
class GroupHeadPartition:
    num_kv_heads: int
    tp_size: int
    kv_shards: int
    kv_heads_per_rank: int
    rank_groups: Tuple[int, ...]

    def local_head_range(self, rank: int) -> Tuple[int, int]:
        r = int(rank)
        if self.num_kv_heads >= self.tp_size:
            return (r * self.kv_heads_per_rank, (r + 1) * self.kv_heads_per_rank)
        g = r // (self.tp_size // self.num_kv_heads)
        return (g, g + 1)


@dataclass(frozen=True)
class Qwen35WeightShard:
    rank: int
    tp_size: int
    cfg: Qwen35Config
    full_kv: GroupHeadPartition
    gdn_v_per_k: int


def local_qwen35_config(cfg: Qwen35Config, tp_size: int) -> Qwen35Config:
    tp = max(1, int(tp_size))
    if tp == 1:
        return cfg
    check_qwen35_tp_alignment(cfg, tp)
    return replace(
        cfg,
        linear_num_key_heads=cfg.linear_num_key_heads // tp,
        linear_num_value_heads=cfg.linear_num_value_heads // tp,
        num_attention_heads=cfg.num_attention_heads // tp,
        num_key_value_heads=max(1, cfg.num_key_value_heads // tp) if cfg.num_key_value_heads >= tp else 1,
        moe_intermediate_size=cfg.moe_intermediate_size // tp if cfg.is_moe else 0,
        shared_expert_intermediate_size=(
            cfg.shared_expert_intermediate_size // tp if cfg.shared_expert_intermediate_size else 0
        ),
        intermediate_size=cfg.intermediate_size // tp if cfg.intermediate_size else 0,
    )


def build_qwen35_shard_plan(cfg: Qwen35Config, tp_size: int) -> List[Qwen35WeightShard]:
    tp = max(1, int(tp_size))
    check_qwen35_tp_alignment(cfg, tp)
    if cfg.num_key_value_heads >= tp:
        fkv = GroupHeadPartition(cfg.num_key_value_heads, tp, tp, cfg.num_key_value_heads // tp, tuple(range(tp)))
    else:
        fkv = GroupHeadPartition(
            cfg.num_key_value_heads,
            tp,
            cfg.num_key_value_heads,
            1,
            tuple(r // (tp // cfg.num_key_value_heads) for r in range(tp)),
        )
    lc = local_qwen35_config(cfg, tp)
    v_per_k = cfg.linear_num_value_heads // cfg.linear_num_key_heads
    return [Qwen35WeightShard(r, tp, lc, fkv, v_per_k) for r in range(tp)]


def _slice_ax(arr: Any, ax: int, tp: int, r: int) -> Any:
    s = int(arr.shape[ax]) // int(tp)
    idx = [slice(None)] * arr.ndim
    idx[ax] = slice(int(r) * s, (int(r) + 1) * s)
    return arr[tuple(idx)]


def slice_tensor_for_rank(name: str, tensor: Any, cfg: Qwen35Config, tp_size: int, rank: int) -> Any:
    tp, r = int(tp_size), int(rank)
    if tp <= 1:
        return tensor
    import numpy as np

    if "in_proj_qkv.weight" in name or "conv1d.weight" in name:
        kd, vd = cfg.gdn_k_dim, cfg.gdn_value_dim
        parts = [
            _slice_ax(tensor[:kd], 0, tp, r),
            _slice_ax(tensor[kd : 2 * kd], 0, tp, r),
            _slice_ax(tensor[2 * kd : 2 * kd + vd], 0, tp, r),
        ]
        return np.ascontiguousarray(np.concatenate(parts, axis=0))
    col_keys = (
        "in_proj_z.",
        "in_proj_a.",
        "in_proj_b.",
        "A_log",
        "dt_bias",
        "q_proj.weight",
        "gate_proj.weight",
        "up_proj.weight",
    )
    if any(s in name for s in col_keys):
        return np.ascontiguousarray(_slice_ax(tensor, 0, tp, r))
    if "k_proj.weight" in name or "v_proj.weight" in name:
        h0, h1 = build_qwen35_shard_plan(cfg, tp)[r].full_kv.local_head_range(r)
        return np.ascontiguousarray(tensor[h0 * cfg.head_dim : h1 * cfg.head_dim])
    if "experts.gate_up_proj" in name and tensor.ndim == 3:
        m = int(tensor.shape[1]) // 2
        return np.ascontiguousarray(np.concatenate([_slice_ax(tensor[:, :m], 1, tp, r), _slice_ax(tensor[:, m:], 1, tp, r)], axis=1))
    if "experts.down_proj" in name and tensor.ndim == 3:
        return np.ascontiguousarray(_slice_ax(tensor, 2, tp, r))
    if any(s in name for s in ("o_proj.weight", "out_proj.weight", "down_proj.weight")):
        return np.ascontiguousarray(_slice_ax(tensor, 1, tp, r))
    return tensor


def slice_tensors_for_rank(tensors: Mapping[str, Any], cfg: Qwen35Config, tp_size: int, rank: int) -> Dict[str, Any]:
    return {k: slice_tensor_for_rank(k, v, cfg, tp_size, rank) for k, v in tensors.items()}


def gmm_rhs_pre_enabled(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    return bool(rt_meta.resolve_flag(cfg_map, "gmm_rhs_pre", default=False, env_key="TPU_QWEN35_GMM_RHS_PRE").value)


def resolve_pp_stage(cfg_map: Optional[Mapping[str, Any]], nl: int) -> w_pp.StageSelection:
    return w_pp.resolve_pp_stage(cfg_map, nl, respect_hack_layer_num=True)


def is_fp8_checkpoint(mp: str, *, source: Any = None, raw_cfg: Optional[Mapping[str, Any]] = None) -> bool:
    return w_qb.is_fp8_checkpoint(mp, source=source, raw_cfg=raw_cfg)


def quantize_act_fp8(x: Any, jnp: Any = None) -> Tuple[Any, Any]:
    return mod_linear.quantize_act_fp8(x, jnp=jnp)


def resolve_rope_params(c: Any, head_dim: Optional[int] = None) -> Any:
    if type(c) is Qwen35Config:
        return mod_rope.resolve_rope_params(c.rope_parameters, c.head_dim)
    return mod_rope.resolve_rope_params(c, int(head_dim or 128))


def rope_cos_sin_device(pos: Any, hd: int, pf: float, th: float, xp: Any = None) -> Tuple[Any, Any]:
    return mod_rope.rope_cos_sin_device(pos, hd, pf, th, xp)


def mrope_cos_sin_device(mpos: Any, hd: int, pf: float, th: float, sec: Sequence[int], xp: Any = None) -> Tuple[Any, Any]:
    return mod_rope.mrope_cos_sin_device(mpos, hd, pf, th, sec, xp)


def rpa_kv_cache_shape(nb: int, pt: int, nkv: int, hd: int) -> Tuple[int, int, int, int, int]:
    return (int(nb), int(pt), (max(1, int(nkv)) * 2 + 1) // 2, 2, ((int(hd) + 127) // 128) * 128)


def resolve_runner_mode(cfg_map: Optional[Mapping[str, Any]], qcfg: Qwen35Config) -> Any:
    cfg = dict(cfg_map or {})
    if "visible_devices" in cfg:
        vis: Optional[int] = int(cfg["visible_devices"])
    elif _m(cfg, "device_indices") is not None:
        vis = len(rt_mesh.select_worker_devices(w_sb.require_worker_jax()[0].devices(), cfg))
    elif "jax" in sys.modules:
        vis = len(w_sb.require_worker_jax()[0].devices())
    else:
        vis = None
    mc = resolve_spmd_plan(cfg, is_moe=qcfg.is_moe, supports_pp=True, visible_devices=vis).mode
    if mc.prefill_mode != mc.decode_mode:
        if mc.uses_cp and mc.uses_dp and mc.prefill_cp_size != mc.decode_dp_size:
            raise rt_mesh.ParallelConfigError(
                f"co-located prefill/decode requires prefill_cp_size == decode_dp_size ({mc.prefill_cp_size} vs {mc.decode_dp_size})"
            )
        if mc.prefill_mode != "single" and mc.decode_mode != "single" and mc.uses_ep_prefill != mc.uses_ep_decode:
            raise rt_mesh.ParallelConfigError(
                f"prefill/decode require matching EP topology ({mc.prefill_mode!r} vs {mc.decode_mode!r})"
            )
    return mc


def resolve_qwen35_s_max(cfg_map: Optional[Mapping[str, Any]], *, gdn_slots: int = 64) -> int:
    slots = max(1, int(gdn_slots))
    if cfg_map is not None:
        for key in ("prefill_s_max", "prefill_seq_capacity", "spmd_prefill_seq_cap"):
            if (raw := _m(cfg_map, key)) is not None and int(raw) > 0:
                return max(1, min(slots, int(raw)))
    if (env_s := str(os.environ["RTP_LLM_TPU_PREFILL_S_MAX"] if "RTP_LLM_TPU_PREFILL_S_MAX" in os.environ else "").strip()):
        if (env_v := int(env_s)) > 0:
            return max(1, min(slots, env_v))
    pd_role = str(_m(cfg_map, "pd_role") or "").strip().lower()
    max_ctx = int(_m(cfg_map, "max_context_batch_size") or 0)
    if max_ctx == 1 or (pd_role == "prefill" and max_ctx <= 0):
        return 1
    if max_ctx > 1:
        return max(1, min(slots, max_ctx, prefill_contract.DEFAULT_S_MAX))
    return max(1, min(slots, prefill_contract.DEFAULT_S_MAX))


def resolve_qwen35_prefill_contract(
    cfg: Qwen35Config,
    cfg_map: Optional[Mapping[str, Any]],
    *,
    pages_per_rank: int,
    page_tokens: int,
    cp_size: int = 1,
    tp_size: int = 1,
    gdn_slots: int = 64,
    kv_num_blocks: Optional[int] = None,
    assert_no_runtime_compile: Optional[bool] = None,
) -> prefill_contract.PrefillContractSpec:
    cp_s, tp_s = max(1, int(cp_size)), max(1, int(tp_size))
    ps, ppr = max(1, int(page_tokens)), max(1, int(pages_per_rank))
    pre_cap = max(1, int(kv_num_blocks) if (cp_s > 1 and kv_num_blocks is not None) else (ppr * cp_s if cp_s > 1 else ppr))
    raw_qb = _m(cfg_map, "prefill_token_buckets")
    if raw_qb:
        qb = rt_meta.positive_buckets(raw_qb, "prefill_token_buckets")
    else:
        base_qb = prefill_contract.DEFAULT_PREFILL_Q_BUCKETS
        if cp_s > 1:
            valid_qb = tuple(b for b in base_qb if b % cp_s == 0 and (b // cp_s) >= 64)
            qb = valid_qb if valid_qb else (max(base_qb[-1], 64 * cp_s),)
        else:
            qb = base_qb
    p_max_ov: Optional[int] = None
    if cfg_map is not None:
        for key in ("pages_per_seq", "decode_pages_per_seq"):
            if (raw_p := _m(cfg_map, key)) is not None and int(raw_p) > 0:
                p_max_ov = int(raw_p)
                break
    if p_max_ov is not None:
        p_max = p_max_ov
    else:
        p_max = max(1, min(pre_cap, prefill_contract.compute_p_max(int(cfg.max_position_embeddings), ps, kv_num_blocks=pre_cap, align=1)))
    s_max = resolve_qwen35_s_max(cfg_map, gdn_slots=gdn_slots)
    assert_nrc = (
        bool(rt_meta.resolve_flag(cfg_map, "assert_no_runtime_compile", default=True, env_key="TPU_QWEN35_ASSERT_NO_RUNTIME_COMPILE").value)
        if assert_no_runtime_compile is None
        else bool(assert_no_runtime_compile)
    )
    return prefill_contract.PrefillContractSpec(
        q_buckets=qb,
        q_chunk=max(qb),
        p_max=p_max,
        s_max=s_max,
        page_size=ps,
        cp_size=cp_s,
        tp_size=tp_s,
        assert_no_runtime_compile=assert_nrc,
    )


