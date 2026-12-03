# -*- coding: utf-8 -*-
"""Unified pure-JAX DSpARK speculative draft config, geometry, KV ops, and proposer."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_POSITIONS, INPUT_Q_LENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MTP_INPUT_SEED_HIDDENS, TensorPayload,
)
from rtp_llm.tpu.worker.modules.speculative.mtp import (
    mtp_hidden_from_wire, mtp_hidden_to_wire, parse_draft_pool_config,
)

__all__ = [
    "DSPARK_DTYPE_STR", "DSPARK_NUM_BLOCKS_KEY", "DSPARK_NUM_LAYERS_KEY", "DSPARK_PHASE_COMMIT", "DSPARK_PHASE_KEY",
    "DSPARK_PHASE_PROPOSE", "DSPARK_TARGET_LAYER_IDS_KEY", "DsparkConfig", "DsparkDraftPoolSpec",
    "DsparkDraftWeights", "DsparkGqaLayerWeights", "DsparkJaxPool", "DsparkJaxProposer",
    "DsparkMhcAttnWeights", "DsparkMhcFfnWeights", "DsparkMhcHcWeights", "DsparkMhcLayerWeights",
    "DsparkMhcNormWeights", "DsparkMhcWeights", "DsparkPhaseGeometry",
    "compiled_dspark_noncausal_attention", "dspark_commit_kv_write_jax", "dspark_commit_row_slots",
    "dspark_noncausal_attention_jax", "dspark_phase_geometry", "dspark_query_width",
    "dspark_target_layer_ids", "forward_dspark_payload", "random_dspark_weights_jax",
    "validate_dspark_phase", "validate_dspark_pool_writes",
]

_DSPARK_COMPILE_CACHE: Dict[Any, Any] = {}

DSPARK_DTYPE_STR, DSPARK_NUM_BLOCKS_KEY, DSPARK_NUM_LAYERS_KEY = "bfloat16", "dspark_num_blocks", "dspark_num_layers"
DSPARK_TARGET_LAYER_IDS_KEY, DSPARK_PHASE_KEY = "dspark_target_layer_ids", "dspark_phase"
DSPARK_PHASE_PROPOSE, DSPARK_PHASE_COMMIT = "propose", "commit"
_VALID_PHASES = (DSPARK_PHASE_PROPOSE, DSPARK_PHASE_COMMIT)
_SWA_SLOT_PACK, _SWA_LANE, _SWA_ROWS_PER_TOKEN = 4, 128, 2
_DSPARK_OFF = "dspark {phase} requires DSpARK draft pool: config['dspark_num_blocks'] is absent"


def validate_dspark_phase(inputs: Mapping[str, Any]) -> Optional[str]:
    """Validate optional ``dspark_phase`` in forward inputs (None | 'propose' | 'commit')."""
    if DSPARK_PHASE_KEY not in inputs or (raw := inputs[DSPARK_PHASE_KEY]) is None:
        return None
    if type(raw) is not str or raw not in _VALID_PHASES:
        raise ValueError(f"{DSPARK_PHASE_KEY} must be one of {_VALID_PHASES}, got {raw!r}")
    return raw


def dspark_target_layer_ids(config: Mapping[str, Any], num_target_layers: int) -> Optional[List[int]]:
    """Parse strictly increasing target aux capture layer IDs within ``[0, num_target_layers)``."""
    if DSPARK_TARGET_LAYER_IDS_KEY not in config or (raw := config[DSPARK_TARGET_LAYER_IDS_KEY]) is None:
        return None
    if type(raw) not in (list, tuple) or not raw:
        raise ValueError(f"{DSPARK_TARGET_LAYER_IDS_KEY} must be a non-empty list[int], got {raw!r}")
    ids = []
    for item in raw:
        if type(item) is not int or item < 0:
            raise ValueError(f"{DSPARK_TARGET_LAYER_IDS_KEY} items must be int >= 0, got {item!r}")
        ids.append(int(item))
    if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)) or ids[-1] >= int(num_target_layers):
        raise ValueError(f"{DSPARK_TARGET_LAYER_IDS_KEY} must be strictly increasing < {num_target_layers}, got {ids}")
    return ids


def dspark_query_width(gamma: int, sample_from_anchor: bool) -> int:
    """Propose query block width: ``gamma + (not sample_from_anchor)``."""
    if type(gamma) is not int or gamma < 1:
        raise ValueError(f"gamma must be int >= 1, got {gamma!r}")
    return int(gamma) + (0 if sample_from_anchor else 1)


@dataclass(frozen=True)
class DsparkConfig:
    """Unified DSpARK draft config covering both GQA (Qwen3) and mHC+grouped-O (DSV4.1)."""
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    num_layers: int
    target_layer_ids: Tuple[int, ...]
    arch: str = "gqa"
    q_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    o_lora_rank: int = 0
    o_groups: int = 1
    sliding_window: int = 0
    rope_factor: float = 1.0
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1
    hc_mult: int = 1
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    num_routed_experts: int = 0
    num_shared_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    routed_scaling_factor: float = 1.0
    swiglu_limit: float = 0.0
    score_func: str = "sqrtsoftplus"
    norm_topk_prob: bool = True

    @property
    def aux_feature_dim(self) -> int: return len(self.target_layer_ids) * int(self.hidden_size)
    @property
    def num_q_heads(self) -> int: return int(self.num_heads)
    @property
    def sm_scale(self) -> float: return float(self.head_dim) ** -0.5
    @property
    def is_mhc(self) -> bool: return self.arch == "mhc" or int(self.hc_mult) > 1

    @classmethod
    def from_model_dir(cls, model_dir: str, num_layers: int, target_layer_ids: Optional[Sequence[int]] = None) -> "DsparkConfig":
        """Derive ``DsparkConfig`` from ``<model_dir>/config.json`` for GQA or mHC models."""
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fp:
            raw = json.load(fp)
        t = raw["text_config"] if "text_config" in raw else raw
        num_main = int(t["num_hidden_layers"] if "num_hidden_layers" in t else 0)
        ids_raw = target_layer_ids if target_layer_ids is not None else (t[DSPARK_TARGET_LAYER_IDS_KEY] if DSPARK_TARGET_LAYER_IDS_KEY in t else None)
        if ids_raw is None:
            raise ValueError("dspark_target_layer_ids absent in both init config and model config.json")
        ids = tuple(int(v) for v in ids_raw)
        if not ids or any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)) or (num_main > 0 and ids[-1] >= num_main):
            raise ValueError(f"invalid dspark_target_layer_ids={ids} for num_main={num_main}")
        h, nh = int(t["hidden_size"]), int(t["num_attention_heads"])
        is_mhc = (
            (t["hc_mult"] if "hc_mult" in t else 1) > 1
            or ("dspark_n_routed_experts" in t and t["dspark_n_routed_experts"])
            or ("o_lora_rank" in t and t["o_lora_rank"])
        )
        if not bool(is_mhc):
            return cls(
                h, nh, int(t["num_key_value_heads"]),
                int(t["head_dim"] if "head_dim" in t else h // nh),
                int(t["intermediate_size"]), int(t["vocab_size"]),
                float(t["rms_norm_eps"] if "rms_norm_eps" in t else 1e-6),
                float(t["rope_theta"] if "rope_theta" in t else 1e6),
                bool(t["tie_word_embeddings"] if "tie_word_embeddings" in t else False),
                int(num_layers), ids, arch="gqa",
            )
        sc = (t["rope_scaling"] if "rope_scaling" in t else None) or {}
        qk_hd = t["qk_head_dim"] if "qk_head_dim" in t else (t["head_dim"] if "head_dim" in t else 512)
        moe_int = t["moe_intermediate_size"] if "moe_intermediate_size" in t else (t["intermediate_size"] if "intermediate_size" in t else h)
        routed_n = t["dspark_n_routed_experts"] if "dspark_n_routed_experts" in t else (t["n_routed_experts"] if "n_routed_experts" in t else 0)
        ep_tok = t["dspark_num_experts_per_tok"] if "dspark_num_experts_per_tok" in t else (t["num_experts_per_tok"] if "num_experts_per_tok" in t else 0)
        return cls(
            h, nh,
            int(t["num_key_value_heads"] if "num_key_value_heads" in t else 1),
            int(qk_hd), int(moe_int), int(t["vocab_size"]),
            float(t["rms_norm_eps"] if "rms_norm_eps" in t else 1e-20),
            float(t["rope_theta"] if "rope_theta" in t else 10000.0),
            bool(t["tie_word_embeddings"] if "tie_word_embeddings" in t else False),
            int(num_layers), ids, arch="mhc",
            q_lora_rank=int(t["q_lora_rank"] if "q_lora_rank" in t else 1280),
            qk_rope_head_dim=int(t["qk_rope_head_dim"] if "qk_rope_head_dim" in t else 64),
            o_lora_rank=int(t["o_lora_rank"] if "o_lora_rank" in t else 1024),
            o_groups=int(t["o_groups"] if "o_groups" in t else 8),
            sliding_window=int(t["sliding_window"] if "sliding_window" in t else 128),
            rope_factor=float(sc["factor"] if "factor" in sc else 16.0),
            rope_beta_fast=int(sc["beta_fast"] if "beta_fast" in sc else 32),
            rope_beta_slow=int(sc["beta_slow"] if "beta_slow" in sc else 1),
            hc_mult=int(t["hc_mult"] if "hc_mult" in t else 4),
            hc_sinkhorn_iters=int(t["hc_sinkhorn_iters"] if "hc_sinkhorn_iters" in t else 20),
            hc_eps=float(t["hc_eps"] if "hc_eps" in t else 1e-6),
            num_routed_experts=int(routed_n),
            num_shared_experts=int(t["n_shared_experts"] if "n_shared_experts" in t else 1),
            num_experts_per_tok=int(ep_tok),
            moe_intermediate_size=int(t["moe_intermediate_size"] if "moe_intermediate_size" in t else 2304),
            routed_scaling_factor=float(t["routed_scaling_factor"] if "routed_scaling_factor" in t else 1.5),
            swiglu_limit=float(t["swiglu_limit"] if "swiglu_limit" in t else 10.0),
            score_func=str(t["scoring_func"] if "scoring_func" in t else "sqrtsoftplus"),
            norm_topk_prob=bool(t["norm_topk_prob"] if "norm_topk_prob" in t else True),
        )

    @classmethod
    def small_test_config(
        cls, hidden: int = 64, heads: int = 4, kv_heads: int = 2, head_dim: int = 16, inter: int = 128,
        vocab: int = 97, num_layers: int = 2, target_layer_ids: Sequence[int] = (0,), *, arch: str = "gqa",
    ) -> "DsparkConfig":
        """Compact DSpARK config for CPU-JAX unit tests (supports ``gqa`` and ``mhc``)."""
        ids = tuple(int(v) for v in target_layer_ids)
        if arch == "mhc":
            return cls(
                hidden, heads, 1, head_dim, inter, vocab, 1e-6, 10000.0, False, num_layers, ids, arch="mhc",
                q_lora_rank=max(8, hidden // 2), qk_rope_head_dim=min(8, head_dim), o_lora_rank=max(8, hidden // 4),
                o_groups=min(2, heads), sliding_window=4, hc_mult=2, hc_sinkhorn_iters=5, num_routed_experts=3,
                num_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=max(16, inter // 4),
            )
        return cls(hidden, heads, kv_heads, head_dim, inter, vocab, 1e-6, 10000.0, True, num_layers, ids, arch="gqa")


@dataclass(frozen=True)
class DsparkDraftPoolSpec:
    """Unified DSpARK feature-KV draft pool geometry spec (RPA 4D/5D or SWA packed uint8)."""
    num_layers: int
    num_pages: int
    page_size: int
    num_kv_heads: int = 1
    head_dim: int = 128
    phys_pad_tokens: int = 0
    layout: str = "rpa"
    dtype_nbytes: int = 2

    @property
    def rows_per_page(self) -> int:
        return (int(self.page_size) + int(self.phys_pad_tokens)) * _SWA_ROWS_PER_TOKEN if self.layout == "swa" else int(self.page_size)

    @property
    def layer_shape(self) -> Tuple[int, int, int, int]:
        return (int(self.num_pages), self.rows_per_page, _SWA_SLOT_PACK, _SWA_LANE) if self.layout == "swa" else (int(self.num_pages), int(self.page_size), 2 * int(self.num_kv_heads), int(self.head_dim))

    @property
    def block_nbytes(self) -> int:
        return (self.rows_per_page * _SWA_SLOT_PACK * _SWA_LANE) if self.layout == "swa" else (int(self.page_size) * 2 * int(self.num_kv_heads) * int(self.head_dim) * int(self.dtype_nbytes))

    def state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"dspark_enabled": True, "dspark_num_blocks": int(self.num_pages), "dspark_num_pages": int(self.num_pages), "dspark_num_layers": int(self.num_layers), "dspark_page_size": int(self.page_size)}
        if self.layout == "swa":
            out["dspark_rows_per_page"] = self.rows_per_page
        return out

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], page_size: int, num_kv_heads: int = 1, head_dim: int = 128,
        *, phys_pad_tokens: int = 0, layout: str = "rpa", dtype_nbytes: int = 2,
    ) -> Optional["DsparkDraftPoolSpec"]:
        if (num_pages := parse_draft_pool_config(config, key=DSPARK_NUM_BLOCKS_KEY)) is None:
            return None
        raw_layers = config[DSPARK_NUM_LAYERS_KEY] if DSPARK_NUM_LAYERS_KEY in config else None
        if type(raw_layers) is not int or raw_layers < 1:
            raise ValueError(f"{DSPARK_NUM_LAYERS_KEY} must be int >= 1 when DSpARK is enabled, got {raw_layers!r}")
        if int(page_size) < 1 or int(phys_pad_tokens) < 0:
            raise ValueError(f"invalid page_size={page_size!r} or phys_pad_tokens={phys_pad_tokens!r}")
        return cls(int(raw_layers), int(num_pages), int(page_size), int(num_kv_heads), int(head_dim), int(phys_pad_tokens), str(layout), int(dtype_nbytes))


@dataclass(frozen=True)
class DsparkPhaseGeometry:
    """Validated per-forward geometry shared by DSpARK propose and commit phases."""
    token_ids: List[int]
    positions: List[int]
    cu_q: List[int]
    seq_lens: List[int]
    block_tables: List[List[int]]
    q_lens: List[int]
    num_seqs: int
    total_tokens: int
    kv_lens: List[int]

    @property
    def kv_before(self) -> List[int]: return list(self.seq_lens)


def dspark_phase_geometry(inputs: Mapping[str, Any]) -> DsparkPhaseGeometry:
    """Parse and validate standard forward payload into ``DsparkPhaseGeometry``."""
    token_ids = [int(t) for t in inputs[INPUT_TOKEN_IDS]]
    raw_cu = inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs and inputs[INPUT_CU_SEQLENS] is not None else (inputs["cu_q_lens"] if "cu_q_lens" in inputs else None)
    if raw_cu is None:
        raise ValueError(f"dspark_phase_geometry requires {INPUT_CU_SEQLENS!r}")
    cu_q, seq_lens, tables = [int(x) for x in raw_cu], [int(x) for x in inputs[INPUT_SEQ_LENS]], [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]]
    n_seq, n_tok = len(seq_lens), len(token_ids)
    if len(cu_q) != n_seq + 1 or cu_q[0] != 0 or cu_q[-1] != n_tok or len(tables) != n_seq:
        raise ValueError(f"cu_q/block_tables mismatch (seqs={n_seq}, tokens={n_tok})")
    q_diff = [cu_q[i + 1] - cu_q[i] for i in range(n_seq)]
    if INPUT_Q_LENS in inputs and (raw_q := inputs[INPUT_Q_LENS]) is not None and [int(q) for q in raw_q] != q_diff:
        raise ValueError(f"q_lens {list(raw_q)} != cu_q diff {q_diff}")
    pos_in = inputs[INPUT_POSITIONS] if INPUT_POSITIONS in inputs else None
    positions = [seq_lens[i] + j for i in range(n_seq) for j in range(q_diff[i])] if pos_in is None else [int(p) for p in pos_in]
    if len(positions) != n_tok:
        raise ValueError(f"positions count {len(positions)} != total_tokens {n_tok}")
    return DsparkPhaseGeometry(token_ids, positions, cu_q, seq_lens, tables, q_diff, n_seq, n_tok, [seq_lens[i] + q_diff[i] for i in range(n_seq)])


def dspark_commit_row_slots(
    positions: Sequence[int], cu_q: Sequence[int], block_tables: Sequence[Sequence[int]], page_size: int, num_pages: Optional[int] = None,
) -> List[int]:
    """Map commit token rows to flat paged-pool entry slots ``block * page_size + off``."""
    rows, ps = len(positions), int(page_size)
    if len(cu_q) < 2 or int(cu_q[0]) != 0 or int(cu_q[-1]) != rows or len(block_tables) != len(cu_q) - 1 or ps < 1:
        raise ValueError(f"invalid commit slot inputs: rows={rows}, seqs={len(block_tables)}, page_size={page_size!r}")
    slots, seq_i = [], 0
    for r, raw_pos in enumerate(positions):
        while seq_i < len(cu_q) - 1 and r >= int(cu_q[seq_i + 1]):
            seq_i += 1
        if (pos := int(raw_pos)) < 0:
            raise ValueError(f"row {r}: negative position {pos}")
        page, off = divmod(pos, ps)
        blocks = block_tables[seq_i]
        if page >= len(blocks):
            raise ValueError(f"seq {seq_i} row {r}: pos {pos} needs page {page}, block_table has {len(blocks)}")
        block = int(blocks[page])
        if num_pages is not None and not 0 <= block < int(num_pages):
            raise ValueError(f"seq {seq_i} row {r}: block {block} out of range [0, {num_pages})")
        slots.append(block * ps + off)
    return slots


def validate_dspark_pool_writes(kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], page_size: int, num_pages: int) -> None:
    """Explicit bounds check on draft pool page coverage and block IDs before writing."""
    ps, npg = int(page_size), int(num_pages)
    if ps < 1 or npg < 1 or len(block_tables) != len(kv_lens):
        raise ValueError(f"invalid pool bounds: page_size={ps}, num_pages={npg}, seqs={len(kv_lens)}")
    for i, kv_after in enumerate(kv_lens):
        need, blocks = (int(kv_after) + ps - 1) // ps, block_tables[i]
        if len(blocks) < need:
            raise ValueError(f"seq {i}: needs {need} pages (kv_after={kv_after}), block_table has {len(blocks)}")
        for b in blocks[:need]:
            if not 0 <= int(b) < npg:
                raise ValueError(f"seq {i}: block {b} out of range [0, {npg})")


def _rms_norm_jax(x: Any, weight: Any, eps: float, *, jnp: Any, lax: Any) -> Any:
    xf = jnp.asarray(x, dtype=jnp.float32)
    return (xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))).astype(x.dtype) * jnp.asarray(weight, dtype=x.dtype)


def _rope_cos_sin_jax(positions: Any, rotary_dim: int, theta: float, *, jnp: Any, dtype: Any = None) -> Tuple[Any, Any]:
    """Compute rotate-half RoPE (cos, sin) using exact ``positions / timescale`` division."""
    timescale = jnp.float32(theta) ** ((2.0 * jnp.arange(int(rotary_dim) // 2, dtype=jnp.float32)) / jnp.float32(rotary_dim))
    angles = jnp.asarray(positions, dtype=jnp.float32)[..., None] / timescale
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    return (cos.astype(dtype), sin.astype(dtype)) if dtype is not None else (cos, sin)


def _apply_rope_jax(x: Any, cos: Any, sin: Any, *, jnp: Any) -> Any:
    d2 = int(x.shape[-1]) // 2
    x1, x2, c, s = x[..., :d2], x[..., d2:], cos[..., None, :].astype(x.dtype), sin[..., None, :].astype(x.dtype)
    return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def dspark_commit_kv_write_jax(
    k: Any, v: Any, cache_layer: Any, slots: Any, page_size: int, num_pages: Optional[int] = None,
) -> Any:
    """Scatter interleaved K/V ``[rows, kvh, d]`` into a 5D RPA pool or 4D paged pool (JIT-traceable)."""
    import jax.numpy as jnp
    kj, vj, cache = jnp.asarray(k), jnp.asarray(v), jnp.asarray(cache_layer)
    rows, kvh, d = int(kj.shape[0]), int(kj.shape[1]), int(kj.shape[2])
    if cache.ndim == 5:
        n_pg, ps, nkv2, d_pad = int(cache.shape[0]), int(cache.shape[1]), int(cache.shape[2]) * int(cache.shape[3]), int(cache.shape[4])
    elif cache.ndim == 4:
        n_pg, ps, nkv2, d_pad = int(cache.shape[0]), int(cache.shape[1]), int(cache.shape[2]), int(cache.shape[3])
    elif cache.ndim == 3:
        ps, nkv2, d_pad = int(page_size), int(cache.shape[1]), int(cache.shape[2])
        n_pg = int(num_pages) if num_pages is not None else int(cache.shape[0]) // ps
    else:
        raise ValueError(f"cache_layer must be 3D, 4D, or 5D, got shape {cache.shape}")
    merged = jnp.stack([kj, vj], axis=2).reshape(rows, 2 * kvh, d)
    if nkv2 > 2 * kvh or d_pad > d:
        merged = jnp.pad(merged, ((0, 0), (0, nkv2 - 2 * kvh), (0, d_pad - d)))
    slot_idx = jnp.asarray(slots, jnp.int32)
    return cache.reshape(n_pg * ps, nkv2, d_pad).at[slot_idx].set(merged.astype(cache.dtype), mode="drop").reshape(cache.shape)


def _dspark_noncausal_attn_traceable(
    q: Any, k: Any, v: Any, cache_layer: Any, kv_lens_arr: Any, cu_q_arr: Any, block_tables_arr: Any,
    write_slots_arr: Any, page_size: int, sm_scale: float, *, decode_only: bool = False, use_rpa_kernel: bool = False,
) -> Tuple[Any, Any]:
    """100% XLA-traceable non-causal full-window paged attention (TPU ``rpa_v3`` or ``lax.fori_loop``)."""
    import jax, jax.lax as lax, jax.numpy as jnp
    f32, i32 = jnp.float32, jnp.int32
    qj, kj, vj, cache = jnp.asarray(q), jnp.asarray(k), jnp.asarray(v), jnp.asarray(cache_layer)
    num_seqs, ps = int(kv_lens_arr.shape[0]), int(page_size)
    n_pages = int(cache.shape[0]) if cache.ndim >= 4 else int(cache.shape[0]) // ps
    if use_rpa_kernel and cache.ndim == 5:
        from rtp_llm.tpu.worker.kernels.rpa_v3 import ragged_paged_attention
        dist = jnp.asarray([num_seqs, num_seqs, num_seqs] if decode_only else [0, 0, num_seqs], i32)
        return ragged_paged_attention(qj, kj, vj, cache, kv_lens_arr, block_tables_arr.reshape(-1), cu_q_arr, dist, use_causal_mask=False, update_kv_cache=True, sm_scale=float(sm_scale))
    updated = dspark_commit_kv_write_jax(kj, vj, cache, write_slots_arr, ps, n_pages)
    total_tok, qh, kvh, d = int(qj.shape[0]), int(qj.shape[1]), int(kj.shape[1]), int(qj.shape[2])
    nkv2 = int(cache.shape[2]) * int(cache.shape[3]) if cache.ndim == 5 else int(cache.shape[-2])
    max_pps = int(block_tables_arr.shape[1])
    max_kv = max_pps * ps
    flat, rep, scale = updated.reshape(n_pages * ps, nkv2, int(cache.shape[-1])), max(1, qh // kvh), f32(sm_scale)
    t_idx = jnp.arange(total_tok, dtype=i32)
    kv_pos = jnp.arange(max_kv, dtype=i32)
    pg_off = jnp.arange(ps, dtype=i32)[None, :]
    q_f32 = qj.astype(f32)
    init_out = jnp.zeros((total_tok, qh, d), dtype=qj.dtype)
    if num_seqs == 0 or total_tok == 0:
        return init_out, updated

    def _seq_body(si: Any, acc: Any) -> Any:
        lo, hi, kvl = cu_q_arr[si], cu_q_arr[si + 1], kv_lens_arr[si]
        seq_slots = (jnp.clip(block_tables_arr[si], 0, max(0, n_pages - 1))[:, None] * i32(ps) + pg_off).reshape(max_kv)
        g = flat[seq_slots]
        k_s, v_s = g[:, 0 : 2 * kvh : 2, :d].astype(f32), g[:, 1 : 2 * kvh : 2, :d].astype(f32)
        if rep > 1:
            k_s, v_s = jnp.repeat(k_s, rep, axis=1), jnp.repeat(v_s, rep, axis=1)
        scores = jnp.einsum("qhd,khd->qhk", q_f32, k_s) * scale
        valid_k = kv_pos < kvl
        masked = jnp.where(valid_k[None, None, :], scores, f32(-1e30))
        probs = jnp.where(kvl > 0, jax.nn.softmax(masked, axis=-1), f32(0.0))
        out_i = jnp.einsum("qhk,khd->qhd", probs, v_s).astype(qj.dtype)
        in_seq = (t_idx >= lo) & (t_idx < hi)
        return jnp.where(in_seq[:, None, None], out_i, acc)

    return lax.fori_loop(0, num_seqs, _seq_body, init_out), updated


def _pack_noncausal_meta(kv_lens: Sequence[int], cu_q: Sequence[int], block_tables: Sequence[Sequence[int]], page_size: int, n_pages: int) -> Tuple[Any, Any, Any, Any]:
    import numpy as np
    num_seqs, ps = len(kv_lens), int(page_size)
    pps = max(1, max((int(x) + ps - 1) // ps for x in kv_lens)) if num_seqs else 1
    pi_rows = [([int(b) for b in blk[:pps]] + [n_pages] * max(0, pps - len(blk))) for blk in block_tables]
    w_slots = [int(block_tables[i][(int(kv_lens[i]) - (int(cu_q[i + 1]) - int(cu_q[i])) + j) // ps]) * ps + ((int(kv_lens[i]) - (int(cu_q[i + 1]) - int(cu_q[i])) + j) % ps) for i in range(num_seqs) for j in range(int(cu_q[i + 1]) - int(cu_q[i]))]
    return (
        np.asarray([int(x) for x in kv_lens], dtype=np.int32),
        np.asarray([int(x) for x in cu_q], dtype=np.int32),
        np.asarray(pi_rows, dtype=np.int32).reshape(num_seqs, pps),
        np.asarray(w_slots, dtype=np.int32),
    )


def compiled_dspark_noncausal_attention(
    q: Any, k: Any, v: Any, cache_layer: Any, kv_lens: Sequence[int], cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]], page_size: int, sm_scale: float, *, decode_only: bool = False, use_rpa_kernel: Optional[bool] = None, donate_cache: bool = False,
) -> Tuple[Any, Any]:
    """Static-graph compiled non-causal paged attention (zero eager JAX)."""
    import jax
    from rtp_llm.tpu.worker.runtime import aot_compile
    ps = int(page_size)
    n_pages = int(cache_layer.shape[0]) if cache_layer.ndim >= 4 else int(cache_layer.shape[0]) // ps
    use_rpa = ((cache_layer.ndim == 5 and jax.default_backend() == "tpu") if use_rpa_kernel is None else bool(use_rpa_kernel)) and cache_layer.ndim == 5
    kvl_np, cuq_np, bt_np, ws_np = _pack_noncausal_meta(kv_lens, cu_q, block_tables, ps, n_pages)
    ck = ("dspark_attn", tuple(int(s) for s in q.shape), tuple(int(s) for s in k.shape), tuple(int(s) for s in cache_layer.shape), cache_layer.dtype, tuple(bt_np.shape), ps, round(float(sm_scale), 8), bool(decode_only), bool(use_rpa), bool(donate_cache))
    if ck in _DSPARK_COMPILE_CACHE:
        fn = _DSPARK_COMPILE_CACHE[ck]
    else:
        kw: Dict[str, Any] = {"donate_argnums": (3,)} if donate_cache else {}
        fn = _DSPARK_COMPILE_CACHE.setdefault(
            ck,
            aot_compile.step_jit(jax, **kw)(
                lambda qj, kj, vj, c, kl, cq, bt, ws, _ps=ps, _sc=float(sm_scale), _do=bool(decode_only), _rpa=bool(use_rpa): _dspark_noncausal_attn_traceable(
                    qj, kj, vj, c, kl, cq, bt, ws, _ps, _sc, decode_only=_do, use_rpa_kernel=_rpa,
                )
            ),
        )
    return fn(q, k, v, cache_layer, kvl_np, cuq_np, bt_np, ws_np)


def dspark_noncausal_attention_jax(
    q: Any, k: Any, v: Any, cache_layer: Any, kv_lens: Sequence[int], cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]], page_size: int, sm_scale: float, *, decode_only: bool = False, use_rpa_kernel: Optional[bool] = None,
) -> Tuple[Any, Any]:
    """Non-causal full-window paged attention compiled via ``step_jit`` (TPU ``rpa_v3`` or ``lax.fori_loop``)."""
    return compiled_dspark_noncausal_attention(q, k, v, cache_layer, kv_lens, cu_q, block_tables, page_size, sm_scale, decode_only=decode_only, use_rpa_kernel=use_rpa_kernel, donate_cache=False)


class DsparkJaxPool:
    """Pure-JAX 4D paged feature-KV pool ``(num_pages, page_size, 2*kvh, head_dim)``."""

    def __init__(self, num_layers: int, num_pages: int, page_size: int, num_kv_heads: int, head_dim: int, *, dtype_str: str = DSPARK_DTYPE_STR) -> None:
        import jax.numpy as jnp
        dt = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
        self.num_layers, self.num_pages, self.page_size, self.num_kv_heads, self.head_dim = int(num_layers), int(num_pages), int(page_size), int(num_kv_heads), int(head_dim)
        self._layers: List[Any] = [jnp.zeros((self.num_pages, self.page_size, 2 * self.num_kv_heads, self.head_dim), dt) for _ in range(self.num_layers)]

    @classmethod
    def from_spec(cls, spec: DsparkDraftPoolSpec, *, dtype_str: str = DSPARK_DTYPE_STR) -> "DsparkJaxPool":
        return cls(spec.num_layers, spec.num_pages, spec.page_size, spec.num_kv_heads, spec.head_dim, dtype_str=dtype_str)

    @property
    def layers(self) -> List[Any]: return self._layers

    def replace_layer(self, layer: int, updated: Any) -> None:
        if not 0 <= (idx := int(layer)) < self.num_layers:
            raise ValueError(f"layer {layer} out of range [0, {self.num_layers})")
        self._layers[idx] = updated


class DsparkGqaLayerWeights(NamedTuple):
    qkv: Any
    context_kv: Any
    o: Any
    q_norm: Any
    k_norm: Any
    gate_up: Any
    down: Any
    ln1: Any
    ln2: Any


class DsparkDraftWeights(NamedTuple):
    fc: Any
    hidden_norm: Any
    final_norm: Any
    layers: Tuple[DsparkGqaLayerWeights, ...]
    embed: Any = None


class DsparkMhcAttnWeights(NamedTuple):
    wq_a: Any
    q_norm: Any
    wq_b: Any
    wkv: Any
    kv_norm: Any
    wo_a: Any
    wo_b: Any
    sink: Any
    wo_a_scale: Any = None
    wo_b_scale: Any = None


class DsparkMhcNormWeights(NamedTuple):
    attn_norm: Any
    ffn_norm: Any


class DsparkMhcHcWeights(NamedTuple):
    attn_fn: Any
    attn_scale: Any
    attn_base: Any
    ffn_fn: Any
    ffn_scale: Any
    ffn_base: Any


class DsparkMhcFfnWeights(NamedTuple):
    gate: Any
    gate_bias: Any
    shared: Tuple[Any, Any, Any]
    experts: Tuple[Tuple[Any, Any, Any], ...]


class DsparkMhcLayerWeights(NamedTuple):
    attn: DsparkMhcAttnWeights
    norms: DsparkMhcNormWeights
    hc: DsparkMhcHcWeights
    ffn: DsparkMhcFfnWeights


class DsparkMhcWeights(NamedTuple):
    main_proj: Any
    main_norm: Any
    final_norm: Any
    layers: Tuple[DsparkMhcLayerWeights, ...]
    embed: Any = None


def random_dspark_weights_jax(
    cfg: DsparkConfig, seed: int = 0, *, dtype_str: str = DSPARK_DTYPE_STR, include_embed: bool = True
) -> Union[DsparkDraftWeights, DsparkMhcWeights]:
    """Generate deterministic pure-JAX DSpARK weights (GQA or mHC) for testing and validation."""
    import jax, jax.numpy as jnp
    f32, dt, key, seq_id = jnp.float32, (jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32), jax.random.PRNGKey(int(seed)), [0]

    def normal(*shape: int) -> Any:
        seq_id[0] += 1
        return (jax.random.normal(jax.random.fold_in(key, seq_id[0]), shape, f32) * f32(0.02)).astype(dt)

    h, d = int(cfg.hidden_size), int(cfg.head_dim)
    if cfg.is_mhc:
        qh, hc, inter, n_exp = int(cfg.num_heads), int(cfg.hc_mult), int(cfg.moe_intermediate_size), int(cfg.num_routed_experts)
        hc_w = 2 * hc + hc * hc
        exp = lambda: (normal(inter, h), normal(inter, h), normal(h, inter))
        m_layers = tuple(
            DsparkMhcLayerWeights(
                attn=DsparkMhcAttnWeights(
                    wq_a=normal(cfg.q_lora_rank, h), q_norm=jnp.ones((cfg.q_lora_rank,), dt), wq_b=normal(qh * d, cfg.q_lora_rank),
                    wkv=normal(d, h), kv_norm=jnp.ones((d,), dt), wo_a=normal(cfg.o_groups * cfg.o_lora_rank, (qh * d) // cfg.o_groups),
                    wo_b=normal(h, cfg.o_groups * cfg.o_lora_rank), sink=jnp.zeros((qh,), f32),
                ),
                norms=DsparkMhcNormWeights(attn_norm=jnp.ones((h,), dt), ffn_norm=jnp.ones((h,), dt)),
                hc=DsparkMhcHcWeights(
                    attn_fn=normal(hc_w, hc * h), attn_scale=jnp.ones((3,), f32), attn_base=jnp.zeros((hc_w,), f32),
                    ffn_fn=normal(hc_w, hc * h), ffn_scale=jnp.ones((3,), f32), ffn_base=jnp.zeros((hc_w,), f32),
                ),
                ffn=DsparkMhcFfnWeights(
                    gate=normal(n_exp, h), gate_bias=jnp.zeros((n_exp,), f32),
                    shared=exp(), experts=tuple(exp() for _ in range(n_exp)),
                ),
            )
            for _ in range(cfg.num_layers)
        )
        return DsparkMhcWeights(
            main_proj=normal(h, cfg.aux_feature_dim),
            main_norm=jnp.ones((h,), dt),
            final_norm=jnp.ones((h,), dt),
            layers=m_layers,
            embed=(normal(cfg.vocab_size, h) if include_embed else None),
        )
    q_span, kv_span = int(cfg.num_heads) * d, int(cfg.num_kv_heads) * d
    g_layers = []
    for _ in range(cfg.num_layers):
        qkv = normal(q_span + 2 * kv_span, h)
        g_layers.append(DsparkGqaLayerWeights(
            qkv=qkv, context_kv=qkv[q_span:, :], o=normal(h, q_span),
            q_norm=jnp.ones((d,), dt), k_norm=jnp.ones((d,), dt),
            gate_up=normal(2 * int(cfg.intermediate_size), h), down=normal(h, int(cfg.intermediate_size)),
            ln1=jnp.ones((h,), dt), ln2=jnp.ones((h,), dt),
        ))
    return DsparkDraftWeights(
        fc=normal(h, cfg.aux_feature_dim),
        hidden_norm=jnp.ones((h,), dt),
        final_norm=jnp.ones((h,), dt),
        layers=tuple(g_layers),
        embed=(normal(cfg.vocab_size, h) if include_embed else None),
    )


class DsparkJaxProposer:
    """Unified compiled pure-JAX DSpARK draft proposer (per-layer XLA graphs, zero eager JAX)."""

    def __init__(
        self, cfg: DsparkConfig, weights: DsparkDraftWeights, pool: Any, *, embed_weight: Any = None,
        attention_fn: Optional[Callable[..., Tuple[Any, Any]]] = None, kv_write_fn: Optional[Callable[..., Any]] = None, spmd_runtime: Any = None,
    ) -> None:
        import jax, jax.numpy as jnp
        from rtp_llm.tpu.worker.runtime.layer_compile import CompiledLayerExecutor, plan_layer_groups
        self.cfg, self.pool, self._spmd_runtime = cfg, pool, spmd_runtime
        self._custom_attn, self._custom_kv_write = attention_fn is not None, kv_write_fn is not None
        self.attention_fn, self.kv_write_fn = attention_fn or dspark_noncausal_attention_jax, kv_write_fn or dspark_commit_kv_write_jax
        self.sm_scale = 1.0 / math.sqrt(int(cfg.head_dim))
        w = jax.tree_util.tree_map(lambda x: None if x is None else jnp.asarray(x), weights, is_leaf=lambda x: x is None)
        if embed_weight is not None:
            w = w._replace(embed=jnp.asarray(embed_weight))
        self._weights: DsparkDraftWeights = w
        self._layer_exec = CompiledLayerExecutor(label="dspark")
        self._layer_groups = plan_layer_groups(("dspark_gqa",) * int(cfg.num_layers))

    def _layer_commit_weights(self, lyr: int) -> Tuple[Any, Any]:
        lw = self._weights.layers[lyr]
        return (lw.context_kv, lw.k_norm)

    def _layer_propose_weights(self, lyr: int) -> Tuple[Any, ...]:
        lw = self._weights.layers[lyr]
        return (lw.ln1, lw.qkv, lw.q_norm, lw.k_norm, lw.o, lw.ln2, lw.gate_up, lw.down)

    def commit_forward(self, inputs: Mapping[str, Any], hiddens: Any) -> Any:
        """Commit target ``aux_hidden_states`` into draft feature-KV pools via compiled per-layer XLA graphs."""
        if self._spmd_runtime is not None:
            return self._spmd_runtime.commit_forward(inputs, hiddens)
        import jax.lax as lax, jax.numpy as jnp, numpy as np
        c, w, geo = self.cfg, self._weights, dspark_phase_geometry(inputs)
        flat = jnp.asarray(hiddens)
        shape_f = (1, int(flat.shape[0])) if flat.ndim == 1 else (int(flat.size // int(flat.shape[-1])), int(flat.shape[-1]))
        if shape_f[0] != geo.total_tokens or shape_f[1] != c.aux_feature_dim:
            raise ValueError(f"commit features {shape_f} != expected ({geo.total_tokens}, {c.aux_feature_dim})")
        ps, npg = int(self.pool.page_size), int(self.pool.num_pages)
        slots = dspark_commit_row_slots(geo.positions, geo.cu_q, geo.block_tables, ps, npg)
        pos_np, sl_np = np.asarray(geo.positions, np.int32), np.asarray(slots, np.int32)
        kvh, d, eps, theta = int(c.num_kv_heads), int(c.head_dim), float(c.rms_norm_eps), float(c.rope_theta)
        kv_span = kvh * d
        if self._custom_kv_write:
            main_x = flat.reshape(shape_f).astype(w.fc.dtype) @ w.fc.T
            hidden = _rms_norm_jax(main_x, w.hidden_norm, eps, jnp=jnp, lax=lax)
            cos, sin = _rope_cos_sin_jax(geo.positions, d, theta, jnp=jnp, dtype=hidden.dtype)
            for lyr in range(int(c.num_layers)):
                lw = w.layers[lyr]
                ctx_kv = hidden @ lw.context_kv.T
                k = _apply_rope_jax(_rms_norm_jax(ctx_kv[:, :kv_span].reshape(geo.total_tokens, kvh, d), lw.k_norm, eps, jnp=jnp, lax=lax), cos, sin, jnp=jnp)
                self.pool.replace_layer(lyr, self.kv_write_fn(k, ctx_kv[:, kv_span:].reshape(geo.total_tokens, kvh, d), self.pool.layers[lyr], slots, ps, npg))
            return main_x
        bkey = (geo.total_tokens, ps, npg)

        def _build_proj() -> Callable[..., Tuple[Any, Any, Any, Any]]:
            def _fn(x_in: Any, fc_w: Any, hn_w: Any, pos_a: Any) -> Tuple[Any, Any, Any, Any]:
                f2 = x_in.reshape(geo.total_tokens, c.aux_feature_dim)
                mx = f2.astype(fc_w.dtype) @ fc_w.T
                hd = _rms_norm_jax(mx, hn_w, eps, jnp=jnp, lax=lax)
                co, si = _rope_cos_sin_jax(pos_a, d, theta, jnp=jnp, dtype=hd.dtype)
                return mx, hd, co, si
            return _fn

        main_x, hidden, cos, sin = self._layer_exec.run_stage(("dspark_commit", "proj", bkey), _build_proj, (flat, w.fc, w.hidden_norm, pos_np))

        def _build_commit_layer(_grp: Any) -> Callable[..., Tuple[Any, Any]]:
            def _fn(hd: Any, kv_c: Any, lw: Tuple[Any, Any], co: Any, si: Any, sl: Any) -> Tuple[Any, Any]:
                ctx_w, kn_w = lw
                ctx_kv = hd @ ctx_w.T
                k = _apply_rope_jax(_rms_norm_jax(ctx_kv[:, :kv_span].reshape(geo.total_tokens, kvh, d), kn_w, eps, jnp=jnp, lax=lax), co, si, jnp=jnp)
                v = ctx_kv[:, kv_span:].reshape(geo.total_tokens, kvh, d)
                return hd, dspark_commit_kv_write_jax(k, v, kv_c, sl, ps, npg)
            return _fn

        self._layer_exec.run_groups(
            hidden, self._layer_groups, phase="dspark_commit", bucket_key=bkey,
            get_group_weights=lambda g: self._layer_commit_weights(g.layer_indices[0]),
            get_group_state=lambda g: self.pool.layers[g.layer_indices[0]],
            set_group_state=lambda g, st: self.pool.replace_layer(g.layer_indices[0], st),
            build_group_fn=_build_commit_layer,
            shared_args=(cos, sin, sl_np),
            donate_argnums=(1,),
        )
        return main_x

    def propose_forward(self, inputs: Mapping[str, Any]) -> Any:
        """Run non-causal full-window DSpARK draft backbone via compiled per-layer XLA graphs."""
        if self._spmd_runtime is not None:
            return self._spmd_runtime.propose_forward(inputs)
        import jax, jax.lax as lax, jax.numpy as jnp, numpy as np
        c, w = self.cfg, self._weights
        if w.embed is None:
            raise RuntimeError("DsparkJaxProposer requires 'embed' weight for propose_forward")
        geo = dspark_phase_geometry(inputs)
        ps, npg = int(self.pool.page_size), int(self.pool.num_pages)
        validate_dspark_pool_writes(geo.kv_lens, geo.block_tables, ps, npg)
        qh, kvh, d, eps, theta = int(c.num_heads), int(c.num_kv_heads), int(c.head_dim), float(c.rms_norm_eps), float(c.rope_theta)
        q_span, kv_span = qh * d, kvh * d
        dec_only = all(q == 1 for q in geo.q_lens)
        if self._custom_attn:
            x = w.embed[jnp.asarray(geo.token_ids, jnp.int32)]
            cos, sin = _rope_cos_sin_jax(geo.positions, d, theta, jnp=jnp, dtype=x.dtype)
            for lyr in range(int(c.num_layers)):
                lw = w.layers[lyr]
                qkv = _rms_norm_jax(x, lw.ln1, eps, jnp=jnp, lax=lax) @ lw.qkv.T
                q = _apply_rope_jax(_rms_norm_jax(qkv[:, :q_span].reshape(geo.total_tokens, qh, d), lw.q_norm, eps, jnp=jnp, lax=lax), cos, sin, jnp=jnp)
                k = _apply_rope_jax(_rms_norm_jax(qkv[:, q_span : q_span + kv_span].reshape(geo.total_tokens, kvh, d), lw.k_norm, eps, jnp=jnp, lax=lax), cos, sin, jnp=jnp)
                attn_out, updated = self.attention_fn(q, k, qkv[:, q_span + kv_span :].reshape(geo.total_tokens, kvh, d), self.pool.layers[lyr], geo.kv_lens, geo.cu_q, geo.block_tables, ps, self.sm_scale, decode_only=dec_only)
                self.pool.replace_layer(lyr, updated)
                x = x + attn_out.reshape(geo.total_tokens, q_span) @ lw.o.T
                gu = _rms_norm_jax(x, lw.ln2, eps, jnp=jnp, lax=lax) @ lw.gate_up.T
                half = int(gu.shape[-1]) // 2
                x = x + (jax.nn.silu(gu[:, :half].astype(jnp.float32)) * gu[:, half:].astype(jnp.float32)).astype(x.dtype) @ lw.down.T
            return _rms_norm_jax(x, w.final_norm, eps, jnp=jnp, lax=lax)
        tok_np, pos_np = np.asarray(geo.token_ids, np.int32), np.asarray(geo.positions, np.int32)
        kvl_np, cuq_np, bt_np, ws_np = _pack_noncausal_meta(geo.kv_lens, geo.cu_q, geo.block_tables, ps, npg)
        use_rpa = bool(self.pool.layers[0].ndim == 5 and jax.default_backend() == "tpu") if self.pool.layers else False
        bkey = (geo.total_tokens, tuple(bt_np.shape), ps, npg, dec_only, use_rpa)

        def _build_embed() -> Callable[..., Tuple[Any, Any, Any]]:
            def _fn(emb_w: Any, tids: Any, pos_a: Any) -> Tuple[Any, Any, Any]:
                h0 = emb_w[tids]
                co, si = _rope_cos_sin_jax(pos_a, d, theta, jnp=jnp, dtype=h0.dtype)
                return h0, co, si
            return _fn

        x, cos, sin = self._layer_exec.run_stage(("dspark_propose", "embed", (geo.total_tokens,)), _build_embed, (w.embed, tok_np, pos_np))

        def _build_propose_layer(_grp: Any) -> Callable[..., Tuple[Any, Any]]:
            def _fn(h_in: Any, kv_c: Any, lw: Tuple[Any, ...], co: Any, si: Any, kl: Any, cq: Any, bt: Any, ws: Any) -> Tuple[Any, Any]:
                ln1_w, qkv_w, qn_w, kn_w, o_w, ln2_w, gu_w, dn_w = lw
                qkv = _rms_norm_jax(h_in, ln1_w, eps, jnp=jnp, lax=lax) @ qkv_w.T
                q = _apply_rope_jax(_rms_norm_jax(qkv[:, :q_span].reshape(geo.total_tokens, qh, d), qn_w, eps, jnp=jnp, lax=lax), co, si, jnp=jnp)
                k = _apply_rope_jax(_rms_norm_jax(qkv[:, q_span : q_span + kv_span].reshape(geo.total_tokens, kvh, d), kn_w, eps, jnp=jnp, lax=lax), co, si, jnp=jnp)
                v = qkv[:, q_span + kv_span :].reshape(geo.total_tokens, kvh, d)
                attn_out, kv_u = _dspark_noncausal_attn_traceable(q, k, v, kv_c, kl, cq, bt, ws, ps, self.sm_scale, decode_only=dec_only, use_rpa_kernel=use_rpa)
                h_mid = h_in + attn_out.reshape(geo.total_tokens, q_span) @ o_w.T
                gu = _rms_norm_jax(h_mid, ln2_w, eps, jnp=jnp, lax=lax) @ gu_w.T
                half = int(gu.shape[-1]) // 2
                h_out = h_mid + (jax.nn.silu(gu[:, :half].astype(jnp.float32)) * gu[:, half:].astype(jnp.float32)).astype(h_mid.dtype) @ dn_w.T
                return h_out, kv_u
            return _fn

        x, _ = self._layer_exec.run_groups(
            x, self._layer_groups, phase="dspark_propose", bucket_key=bkey,
            get_group_weights=lambda g: self._layer_propose_weights(g.layer_indices[0]),
            get_group_state=lambda g: self.pool.layers[g.layer_indices[0]],
            set_group_state=lambda g, st: self.pool.replace_layer(g.layer_indices[0], st),
            build_group_fn=_build_propose_layer,
            shared_args=(cos, sin, kvl_np, cuq_np, bt_np, ws_np),
            donate_argnums=(1,),
        )
        return self._layer_exec.run_stage(
            ("dspark_propose", "final_norm", (geo.total_tokens,)),
            lambda: (lambda h_in, fn_w: _rms_norm_jax(h_in, fn_w, eps, jnp=jnp, lax=lax)),
            (x, w.final_norm),
        )

    def sample_tokens(self, hiddens: Any, lm_head: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        """Compiled static-graph sampling from DSpARK propose hiddens (zero eager JAX)."""
        from rtp_llm.tpu.worker.modules.base import sampling
        if float(temperature) <= 0.0:
            return sampling.compiled_greedy_sample_chunked(hiddens, lm_head, chunk_rows=chunk_rows)
        return sampling.compiled_sample_tokens(hiddens, lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)


def forward_dspark_payload(
    proposer: Any, inputs: Mapping[str, Any], phase: Optional[str] = None, *,
    hidden_from_wire: Callable[[bytes, Sequence[int]], Any] = mtp_hidden_from_wire,
    hidden_to_wire: Callable[[Any], Tuple[bytes, str, List[int]]] = mtp_hidden_to_wire,
) -> Dict[str, Any]:
    """Wire-level adapter routing ``dspark_phase`` ('propose'/'commit') into a DSpARK proposer."""
    resolved = validate_dspark_phase(inputs) if phase is None else str(phase)
    if resolved not in _VALID_PHASES:
        raise ValueError(f"{DSPARK_PHASE_KEY} must be one of {_VALID_PHASES}, got {resolved!r}")
    if proposer is None:
        raise NotImplementedError(_DSPARK_OFF.format(phase=resolved))
    if resolved == DSPARK_PHASE_PROPOSE:
        return {"hidden_states": hidden_to_wire(proposer.propose_forward(inputs))}
    if MTP_INPUT_SEED_HIDDENS not in inputs or (raw_h := inputs[MTP_INPUT_SEED_HIDDENS]) is None:
        raise ValueError("dspark commit requires seed_hiddens ([rows, L*H])")
    if type(raw_h) is TensorPayload:
        raw_h.validate()
        hiddens = hidden_from_wire(raw_h.data, list(raw_h.shape))
    elif type(raw_h) in (tuple, list) and len(raw_h) == 3 and type(raw_h[0]) in (bytes, bytearray, memoryview):
        payload = TensorPayload.from_wire(raw_h)
        payload.validate()
        hiddens = hidden_from_wire(payload.data, list(payload.shape))
    else:
        hiddens = raw_h
    return {"hidden_states": hidden_to_wire(proposer.commit_forward(inputs, hiddens))}
