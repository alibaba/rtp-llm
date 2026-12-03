# -*- coding: utf-8 -*-
"""Static typed PyTree NamedTuples and frozen configs/contexts for GLM-5.3 (zero-JAX)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, NamedTuple, Optional


class Glm53IndexerJaxWeights(NamedTuple):
    idx_wq_b: Any
    idx_wk: Any
    idx_kn_w: Any
    idx_kn_b: Optional[Any]
    idx_wp: Any
    idx_wq_b_s: Optional[Any] = None
    idx_wk_s: Optional[Any] = None


class Glm53LayerJaxWeights(NamedTuple):
    in_norm: Any
    post_norm: Any
    q_a: Any
    q_a_norm: Any
    q_b: Any
    kv_a: Any
    kv_a_norm: Any
    w_uk: Any
    w_uv: Any
    o_proj: Any
    q_a_s: Optional[Any] = None
    q_b_s: Optional[Any] = None
    kv_a_s: Optional[Any] = None
    w_uk_s: Optional[Any] = None
    w_uv_s: Optional[Any] = None
    o_proj_s: Optional[Any] = None
    indexer: Optional[Glm53IndexerJaxWeights] = None
    gate: Optional[Any] = None
    gate_s: Optional[Any] = None
    up: Optional[Any] = None
    up_s: Optional[Any] = None
    down: Optional[Any] = None
    down_s: Optional[Any] = None
    router_w: Optional[Any] = None
    router_b: Optional[Any] = None
    w13: Optional[Any] = None
    w13_s: Optional[Any] = None
    w2: Optional[Any] = None
    w2_s: Optional[Any] = None
    sh_gate: Optional[Any] = None
    sh_gate_s: Optional[Any] = None
    sh_up: Optional[Any] = None
    sh_up_s: Optional[Any] = None
    sh_down: Optional[Any] = None
    sh_down_s: Optional[Any] = None
    sh_gu_dec: Optional[Any] = None
    sh_gu_dec_s: Optional[Any] = None
    sh_down_dec: Optional[Any] = None
    sh_down_dec_s: Optional[Any] = None


class Glm53StageJaxWeights(NamedTuple):
    layers: Dict[int, Glm53LayerJaxWeights]
    embed: Optional[Any] = None
    final_norm: Optional[Any] = None
    lm_head: Optional[Any] = None


class Glm53DraftJaxWeights(NamedTuple):
    layer: Glm53LayerJaxWeights
    enorm: Any
    hnorm: Any
    eh_proj: Any
    head_norm: Any
    embed: Optional[Any] = None
    head_w: Optional[Any] = None


class Glm53StepMeta(NamedTuple):
    tok: Any
    pos: Any
    seq_lens: Any
    q_lens: Any
    cu_q_lens: Any
    page_indices: Any
    distribution: Any
    scalars: Any


@dataclass(frozen=True)
class Glm53JaxTrunkConfig:
    enabled: bool = True
    k_scale: float = 1.0
    k_scale_policy: str = "static"
    parity: bool = True


@dataclass(frozen=True)
class Glm53MtpDraftJitConfig:
    enabled: bool = True
    k_scale: float = 1.0
    parity: bool = True


@dataclass(frozen=True)
class Glm53PhaseMeshes:
    prefill: Any
    decode: Any

    def for_phase(self, phase: str) -> Any:
        return self.decode if phase == "decode" else self.prefill

    def __getitem__(self, phase: str) -> Any:
        return self.for_phase(phase)


@dataclass(frozen=True)
class Glm53StageTopWeights:
    embed: Optional[Any] = None
    final_norm: Optional[Any] = None


@dataclass(frozen=True)
class Glm53StreamPlan:
    ckpt_form: str
    use_tpu: bool
    pd_role: str
    primary_phase: str
    layer_start: int
    layer_end: int
    has_embed: bool
    has_final_norm: bool
    has_head: bool


@dataclass(frozen=True)
class Glm53RunContext:
    geom: Any
    dsa: Any
    tok_pos: Any
    tok_seq: Any
    tok_valid: Any
    seq_lens: Any
    q_lens: Any
    cu_q_lens: Any
    page_indices: Any
    dist: Any
    s_b: int
    p_b: int
    k_scale: float
    parity: bool
    use_tpu: bool
    is_decode: bool
    tp_axis: Any
    tp_size: int
    ep_axis: Any
    ep_size: int
    p_axis: Any
    p_size: int
    kv_axis: Any
    ppr: int
    cp_method: str
    fake_uniform: bool = False
