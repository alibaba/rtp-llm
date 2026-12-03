# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next segment batch/layer dataclasses, MM slicing, unified MoE dispatch, and TPU JIT helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, rope as rope_mod
from rtp_llm.tpu.worker.modules.base.ple import PleLayerWeights
from rtp_llm.tpu.worker.modules.moe import ep_moe, router as moe_router
from rtp_llm.tpu.worker.runtime import aot_compile, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, safetensors_io as stio, spec_bind as sbind

from . import tp_dense_sharding
from .config import SegmentExecError


def _np() -> Any:
    import numpy as _n
    return _n


def _dev_kind(d: Any) -> str:
    if d is None or type(d) in (str, int):
        return str(d)
    return str(d.device_kind)


def _is_tpu_dev(d: Any) -> bool:
    return d is not None and "tpu" in _dev_kind(d).lower()


def _ple_meta_of(lkp: Any) -> Any:
    return None if lkp is None else lkp._ple_meta


def _ple_scale_of(lkp: Any) -> float:
    m = _ple_meta_of(lkp)
    if m is None:
        return 1.0
    tbl = m[0]
    if type(tbl) in (ple_device.PleTableDevice, ple_device.PleTableMmap):
        return float(tbl.scale)
    return 1.0


def _mrope_cos_sin(xp: Any, pos: Any, cfg: Any, *, is_3d: Optional[bool] = None) -> Tuple[Any, Any]:
    sec = tuple(int(s) for s in cfg.rope_parameters["mrope_section"])
    theta = float(cfg.rope_parameters["rope_theta"] if "rope_theta" in cfg.rope_parameters else 1e7)
    return rope_mod.mrope_cos_sin_jax(
        pos, int(cfg.rotary_dim), sec, theta, xp, is_3d=is_3d, rope_parameters=cfg.rope_parameters,
    )


def _cos_sin(xp: Any, pos: Any, cfg: Any) -> Tuple[Any, Any]:
    return _mrope_cos_sin(xp, pos, cfg, is_3d=False)


def _f8_pair_1l(f8: Any, which: int) -> Any:
    if not f8:
        return None
    return (f8[0], f8[1], f8[4]) if which == 0 else (f8[2], f8[3], f8[5])


def _linear(lax: Any, jnp: Any, x: Any, w_bf16: Any, fp8_pair: Any) -> Any:
    if fp8_pair is None:
        return lin_mod.bf16_dot(x, w_bf16, lax=lax, jnp=jnp)
    if int(x.shape[0]) <= 127:
        return lin_mod.fp8_decode_linear_w8a16(
            x, fp8_pair[0], fp8_pair[1], w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=lax,
        )
    return lin_mod.fp8_dense_dot(x, w_bf16, fp8_pair, lax=lax, jnp=jnp)


def _qwen38_tpu_step_opts(jax: Any, jnp: Any) -> Optional[Dict[str, str]]:
    if str(jax.default_backend()) != "tpu":
        return None
    merged = {**aot_compile._TPU_STEP_COMPILER_OPTIONS, **aot_compile.get_sampling_compiler_options()}
    return stio.probe_tpu_compiler_options(jax, jnp, tuple(merged.items()), cache_key="qwen38_step", verify_combined=True)


def step_jit_for_qwen38(jax: Any, **kw: Any) -> Any:
    opts = _qwen38_tpu_step_opts(jax, sbind.require_worker_jax()[2]) if str(jax.default_backend()) == "tpu" else None
    return aot_compile.step_jit(jax, extra_compiler_options=opts, **kw) if opts is not None else aot_compile.step_jit(jax, **kw)


@dataclass(frozen=True)
class SegmentBatch:
    token_ids: Tuple[int, ...]
    positions: Tuple[int, ...]
    seq_lens: Tuple[int, ...]
    q_lens: Tuple[int, ...]
    cu_q: Tuple[int, ...]
    block_tables: Tuple[Tuple[int, ...], ...]
    mode: str
    prefill_chunk_override: Optional[int] = None
    partial_batch: bool = False
    rope_positions: Optional[Tuple[Tuple[int, ...], ...]] = None
    mm_features: Optional[Tuple[Any, ...]] = None
    mm_feature_locs: Optional[Tuple[int, ...]] = None
    text_tokens_mask: Optional[Tuple[int, ...]] = None
    mm_extra_input: Optional[Tuple[Tuple[int, ...], ...]] = None


@dataclass(frozen=True)
class SlicedBatchMmFields:
    rope_positions: Optional[Tuple[Tuple[int, ...], ...]] = None
    mm_features: Optional[Tuple[Any, ...]] = None
    mm_feature_locs: Optional[Tuple[int, ...]] = None
    text_tokens_mask: Optional[Tuple[int, ...]] = None
    mm_extra_input: Optional[Tuple[Tuple[int, ...], ...]] = None


def slice_batch_mm_fields(
    batch: SegmentBatch, seq_slices: Sequence[Tuple[int, int]],
) -> SlicedBatchMmFields:
    """Slice multimodal / 3D MRoPE / PLE extra fields for concatenated token slices."""
    out_rope: Optional[Tuple[Tuple[int, ...], ...]] = None
    if batch.rope_positions is not None:
        out_rope = tuple(
            tuple(int(v) for lo, hi in seq_slices for v in axis_row[lo:hi])
            for axis_row in batch.rope_positions
        )
    out_mask: Optional[Tuple[int, ...]] = None
    if batch.text_tokens_mask is not None:
        out_mask = tuple(int(v) for lo, hi in seq_slices for v in batch.text_tokens_mask[lo:hi])
    out_feats: Optional[Tuple[Any, ...]] = None
    out_locs: Optional[Tuple[int, ...]] = None
    out_extra: Optional[Tuple[Tuple[int, ...], ...]] = None
    if batch.mm_features and batch.mm_feature_locs is not None:
        feats_k, locs_k = multimodal.rebase_mm_features_for_slices(batch.mm_features, batch.mm_feature_locs, seq_slices)
        if feats_k:
            out_feats, out_locs = tuple(feats_k), tuple(locs_k)
            if batch.mm_extra_input:
                ex_k, _ = multimodal.rebase_mm_features_for_slices(batch.mm_extra_input, batch.mm_feature_locs, seq_slices)
                if len(ex_k) == len(feats_k):
                    out_extra = tuple(tuple(int(v) for v in ex) for ex in ex_k)
    return SlicedBatchMmFields(
        rope_positions=out_rope,
        mm_features=out_feats,
        mm_feature_locs=out_locs,
        text_tokens_mask=out_mask,
        mm_extra_input=out_extra,
    )


def ple_batch_token_ids(batch: SegmentBatch, eos_token_id: int) -> Tuple[int, ...]:
    """Return token IDs with visual placeholder positions restored or masked for PLE hashing."""
    if batch.text_tokens_mask is None and not batch.mm_extra_input:
        return batch.token_ids
    arr = multimodal.resolve_ple_token_ids(
        batch.token_ids,
        eos_token_id,
        text_tokens_mask=batch.text_tokens_mask,
        mm_extra_input=batch.mm_extra_input,
        mm_feature_locs=batch.mm_feature_locs,
    )
    return tuple(int(v) for v in arr.tolist())


def prefill_chunk_rounds(
    batch: SegmentBatch, q_all: Sequence[int], chunk: Optional[int] = None, *, chunk_size: Optional[int] = None,
) -> List[SegmentBatch]:
    """Split equal-length prefill batch into fixed chunk rounds preserving multimodal fields."""
    raw_c = chunk if chunk is not None else chunk_size
    c_sz = int(raw_c) if raw_c is not None else 0
    if c_sz < 1 or not q_all or len({int(q) for q in q_all}) != 1 or int(q_all[0]) <= c_sz:
        return [batch]
    num_seqs, total_q = len(batch.seq_lens), int(q_all[0])
    lo_all = [int(batch.cu_q[s]) for s in range(num_seqs)]
    out: List[SegmentBatch] = []
    offset = 0
    while offset < total_q:
        qr = min(c_sz, total_q - offset)
        sub_toks: List[int] = []
        sub_pos: List[int] = []
        slices: List[Tuple[int, int]] = []
        for s in range(num_seqs):
            lo = lo_all[s] + offset
            slices.append((lo, lo + qr))
            sub_toks.extend(int(t) for t in batch.token_ids[lo : lo + qr])
            if batch.positions:
                sub_pos.extend(int(p) for p in batch.positions[lo : lo + qr])
        mm_f = slice_batch_mm_fields(batch, slices)
        out.append(SegmentBatch(
            token_ids=tuple(sub_toks), positions=tuple(sub_pos),
            seq_lens=tuple(int(batch.seq_lens[s]) + offset for s in range(num_seqs)),
            q_lens=tuple(qr for _ in range(num_seqs)),
            cu_q=tuple(qr * i for i in range(num_seqs + 1)),
            block_tables=batch.block_tables, mode=batch.mode,
            rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
            mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
            mm_extra_input=mm_f.mm_extra_input,
        ))
        offset += qr
    return out


def validate_segment_batch(
    batch: SegmentBatch, *, state_slots: int, ple_slots: int,
    kv_num_blocks: int, page_tokens: int, ple_layers: Sequence[int],
) -> List[int]:
    n = len(batch.seq_lens)
    if (
        n < 1 or len(batch.cu_q) != n + 1 or batch.cu_q[0] != 0
        or len(batch.token_ids) != int(batch.cu_q[-1]) or n + 1 > state_slots
        or (ple_layers and n + 1 > ple_slots) or len(batch.positions) != len(batch.token_ids)
    ):
        raise SegmentExecError(f"invalid batch geometry num_seqs={n}")
    q_all = [int(batch.cu_q[i + 1] - batch.cu_q[i]) for i in range(n)]
    for i, (prev, q, pages) in enumerate(zip(batch.seq_lens, q_all, batch.block_tables)):
        need = -(-(int(prev) + int(q)) // page_tokens)
        if need > len(pages) or any(not 0 <= int(b) < kv_num_blocks for b in pages[:need]):
            raise SegmentExecError(f"seq {i} invalid block_table")
    return q_all


@dataclass(frozen=True)
class HyperConnectionWeights:
    hc_norm: Any
    mix_down: Any
    mix_up: Any
    block_inject: Optional[Any]
    down_inject: Optional[Any] = None


@dataclass(frozen=True)
class GdnLayerWeights:
    in_proj_qkv: Any
    in_proj_z: Any
    in_proj_a: Any
    in_proj_b: Any
    out_proj: Any
    conv1d: Any
    A_log: Any
    dt_bias: Any
    norm: Any
    in_proj_qkvz: Optional[Any] = None
    in_proj_ba: Optional[Any] = None


class QsaIndexerWeights(NamedTuple):
    index_qk_proj: Any
    q_layernorm: Any
    k_layernorm: Any


class QsaLayerWeights(NamedTuple):
    q_proj: Any
    k_proj: Any
    v_proj: Any
    o_proj: Any
    q_norm: Any
    k_norm: Any
    indexer: QsaIndexerWeights
    qkv_idx_proj: Any = None


@dataclass(frozen=True)
class MoeLayerWeights:
    gate: Any
    experts: Dict[int, Tuple[Any, Any, Any]]
    shared: Tuple[Any, Any, Any]
    shared_gate: Any


@dataclass
class SegmentLayer:
    idx: int
    device: Any
    attn_hc: HyperConnectionWeights
    mlp_hc: HyperConnectionWeights
    moe_w: MoeLayerWeights
    bound: Any
    gdn: Optional[GdnLayerWeights] = None
    qsa: Optional[QsaLayerWeights] = None
    ple: Optional[PleLayerWeights] = None
    ple_lookup: Optional[Callable[..., Any]] = None


def hc_final_mix(jnp: Any, lax: Any, h: Any, mw: Any, hc: int, hidden: int) -> Any:
    nrm = norms.grouped_gemma_rms_norm(h, mw.hc_norm, hidden, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    wd = lin_mod.bf16_dot(nrm, mw.mix_down, lax=lax, jnp=jnp) / jnp.float32(hc)
    gate = norms.sigmoid(lin_mod.bf16_dot(wd * norms.sigmoid(wd, jnp=jnp), mw.mix_up, lax=lax, jnp=jnp), jnp=jnp)
    return jnp.mean(gate.reshape(*nrm.shape[:-1], hc, hidden) * nrm.reshape(*nrm.shape[:-1], hc, hidden), axis=-2).astype(jnp.float32)


def moe_forward_qwen38(
    jax: Any, jnp: Any, lax: Any, cfg: Any, gate_w: Any, shared_w: Sequence[Any], shared_gate_w: Any,
    w13: Any, w2: Any, s13: Any, s2: Any, mixed: Any, *,
    ep_axis: str = "", ep_size: int = 1, sharded_tokens: bool = False, gmm_fn: Any = None,
    fp8_sgu: Any = None, fp8_sdn: Any = None, quant_mode: Optional[str] = None, phase: str = "decode",
    tp_axis: Optional[str] = None, tp_size: int = 1,
) -> Any:
    """Unified routed + shared MoE forward across Qwen3.8 prefill, RS decode, and MTP."""
    is_tpu, ep_s = (str(jax.default_backend()) == "tpu"), max(1, int(ep_size))
    topk, hid = int(cfg.num_experts_per_tok), int(cfg.hidden_size)
    is_prefill = phase == "prefill"
    m_in = jnp.asarray(mixed, jnp.bfloat16 if gate_w.dtype != jnp.float32 else jnp.float32) if is_prefill else mixed
    logits = lin_mod.bf16_dot(m_in, gate_w, lax=lax, jnp=jnp).astype(jnp.float32)
    is_nvfp4 = ((quant_mode == "nvfp4") or (quant_mode is None and cfg.is_nvfp4)) and (s13 is not None) and (s2 is not None)
    t_all = int(m_in.shape[0]) * (ep_s if ((is_prefill and sharded_tokens) or (not is_prefill and ep_s > 1)) else 1)
    regime = "fallback"
    if (not is_nvfp4) and phase == "decode" and ep_axis and ep_s > 1:
        regime = ep_moe.select_decode_moe_regime(
            t_all, int(cfg.num_experts), topk, hid, int(cfg.moe_intermediate_size),
            w13, s13, ep_s, jax, has_shared=(fp8_sgu is not None and fp8_sdn is not None),
        )
        if regime == "lowtok_fused":
            return ep_moe.lowtok_ep_moe_decode_shared(
                lax.axis_index(ep_axis), m_in, logits, w13, w2, s13, s2,
                fp8_sgu[2] if len(fp8_sgu) > 2 else fp8_sgu[0].T, fp8_sgu[1],
                fp8_sdn[2] if len(fp8_sdn) > 2 else fp8_sdn[0].T, fp8_sdn[1],
                shared_gate_w, topk=topk, ep_axis=ep_axis, ep_size=ep_s,
                n_loc_experts=int(w13.shape[0]), jnp=jnp, lax=lax,
            ).astype(jnp.float32)

    topk_w, topk_ids = moe_router.route_softmax_topk(logits, topk, renorm=True, pre_softmax=False, jnp=jnp, lax=lax, jax=jax)
    if is_nvfp4:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe import ep_dispatch as nvfp4_ep

        routed = nvfp4_ep.nvfp4_ep_moe_forward(
            m_in, topk_w, topk_ids, w13, s13, w2, s2,
            ep_axis=(ep_axis or "b"), ep_size=(ep_s if (is_prefill or ep_axis) else 1),
            activation="silu", sharded_tokens=(sharded_tokens if is_prefill else (bool(ep_axis) and ep_s > 1)),
        )
    elif is_prefill:
        wdt = w13.dtype
        is_f4 = (s13 is not None) and (str(wdt) == "float4_e2m1fn" or (wdt == jnp.uint32 and int(w13.shape[1]) * 8 == hid))
        if is_tpu and gmm_fn is None and sharded_tokens and (hid % 128) == 0 and (t_all * topk) >= 128 and (
            is_f4 or (wdt == jnp.float8_e4m3fn and s13 is not None and (hid // int(s13.shape[1])) >= 256)
        ):
            routed = (
                ep_moe.w4a8_ep_moe_prefill_dispatch(m_in, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=ep_axis, ep_size=ep_s, activation="silu")
                if is_f4 else ep_moe.fp8_ep_moe_prefill_ragged(jnp, lax, m_in, topk_w, topk_ids, w13, w2, s13, s2, ep_axis=ep_axis, ep_size=ep_s, activation="silu")
            )
        elif gmm_fn is not None:
            e_l = int(cfg.num_experts) // ep_s

            def _loc(hf: Any, wf: Any, idf: Any, ri: Any) -> Any:
                h_in = hf.astype(jnp.float32) if w13.dtype == jnp.float32 else jnp.asarray(hf, jnp.bfloat16)
                return gmm_fn(h_in, w13, w2, s13, s2, wf, idf, topk=topk, activation="silu", experts_start=jnp.asarray(ri * jnp.int32(e_l), jnp.int32)).astype(jnp.float32)

            if ep_s == 1:
                routed = _loc(m_in, topk_w, topk_ids, jnp.int32(0))
            elif sharded_tokens:
                routed = spmd_mesh.ep_moe_allgather_psum_scatter(m_in, topk_w, topk_ids, _loc, ep_axis)
            else:
                routed = lax.psum(_loc(m_in, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis)
        else:
            s13i = s13[:, :, 0, :] if (not is_tpu and s13 is not None and s13.ndim == 4) else s13
            s2i = s2[:, :, 0, :] if (not is_tpu and s2 is not None and s2.ndim == 4) else s2
            routed = ep_moe.ep_moe_allgather_gmm(
                m_in, topk_w, topk_ids, w13, w2, s13i, s2i, ep_axis=(ep_axis if ep_s > 1 else None), ep_size=ep_s,
                tp_axis=(None if sharded_tokens else ep_axis), tp_size=(1 if sharded_tokens else ep_s),
                n_routed=int(cfg.num_experts), activation="silu",
            )
    else:
        if regime == "w4a8_sparse_sc" and str(w13.dtype) in ("float4_e2m1fn", "uint32") and t_all > 512:
            routed = ep_moe.w4a8_ep_moe_prefill_dispatch(m_in, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=ep_axis, ep_size=ep_s)
        elif regime == "w4a8_sparse_sc" and t_all <= 512:
            routed = ep_moe.ep_moe_w4a8_decode_sc(m_in, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=ep_axis, ep_size=ep_s, jax=jax, jnp=jnp, lax=lax)
        elif gmm_fn is not None:
            h_gmm = m_in.astype(jnp.float32) if (w13.dtype == jnp.float32 or (ep_axis and ep_s > 1)) else jnp.asarray(m_in, jnp.bfloat16)
            routed = gmm_fn(h_gmm, w13, w2, s13, s2, topk_w, topk_ids, topk=topk, activation="silu")
        else:
            s13i = s13[:, :, 0, :] if (s13 is not None and s13.ndim == 4) else s13
            s2i = s2[:, :, 0, :] if (s2 is not None and s2.ndim == 4) else s2
            routed = ep_moe.ep_moe_allgather_gmm(
                m_in, topk_w, topk_ids, w13, w2, s13i, s2i, ep_axis=(ep_axis or None), ep_size=ep_s,
                n_routed=int(cfg.num_experts), activation="silu",
            )

    if is_prefill:
        if len(shared_w) == 2:
            tp_s = max(1, int(tp_size))
            tp_ax = tp_axis if tp_axis is not None else (ep_axis if ep_axis == "tp" else None)
            tp_layer = tp_dense_sharding.TpDenseShardedLayer(
                gdn_qkvz_w=None, gdn_qkvz_f8=None, gdn_ba_w=None, gdn_o_w=None, gdn_o_f8=None,
                qsa_q_w=None, qsa_q_f8=None, qsa_kvi_w=None, qsa_kvi_f8=None, qsa_o_w=None, qsa_o_f8=None,
                shared_gu_w=shared_w[0], shared_gu_f8=fp8_sgu, shared_dn_w=shared_w[1], shared_dn_f8=fp8_sdn,
            )
            shared = tp_dense_sharding.tp_sp_shared_mlp_forward(
                jnp, lax, m_in, tp_layer, shared_gate_w,
                inter_loc=(int(cfg.shared_expert_intermediate_size) // tp_s),
                tp_axis=tp_ax, tp_size=tp_s, use_fp8=bool(is_tpu and fp8_sgu is not None and fp8_sdn is not None),
            )
        else:
            sh_g, sh_u, sh_d = shared_w[0], shared_w[1], shared_w[2]
            if fp8_sgu is not None and is_tpu:
                gu, i_s = lin_mod.fp8_dense_dot(m_in, sh_g, fp8_sgu, lax=lax, jnp=jnp), int(cfg.shared_expert_intermediate_size)
                sg, su = gu[:, :i_s], gu[:, i_s:]
            else:
                sg, su = lin_mod.bf16_dot(m_in, sh_g, lax=lax, jnp=jnp).astype(jnp.float32), lin_mod.bf16_dot(m_in, sh_u, lax=lax, jnp=jnp)
            shared = lin_mod.fp8_dense_dot(
                (sg * norms.sigmoid(sg, jnp=jnp)).astype(m_in.dtype) * su.astype(m_in.dtype), sh_d, fp8_sdn if is_tpu else None, lax=lax, jnp=jnp,
            ).astype(jnp.float32) * norms.sigmoid(lin_mod.bf16_dot(m_in, shared_gate_w, lax=lax, jnp=jnp), jnp=jnp)
    else:
        w_sgu, s_sgu = (fp8_sgu[0], fp8_sgu[1]) if fp8_sgu is not None else ((shared_w[0], shared_w[1]), None)
        w_sd, s_sd = (fp8_sdn[0], fp8_sdn[1]) if fp8_sdn is not None else (shared_w[2], None)
        shared = ep_moe.shared_expert_swiglu_decode(
            m_in, w_sgu, s_sgu, w_sd, s_sd, shared_gate_w, i_s=int(cfg.shared_expert_intermediate_size), w_is_nk=True, jnp=jnp, lax=lax,
        )
    return (routed.astype(jnp.float32) + shared.astype(jnp.float32)).astype(jnp.float32)


__all__ = [
    "GdnLayerWeights", "HyperConnectionWeights", "MoeLayerWeights", "PleLayerWeights",
    "QsaIndexerWeights", "QsaLayerWeights", "SegmentBatch", "SegmentLayer", "SlicedBatchMmFields",
    "_cos_sin", "_dev_kind", "_f8_pair_1l", "_is_tpu_dev", "_linear", "_mrope_cos_sin", "_np",
    "_ple_meta_of", "_ple_scale_of", "_qwen38_tpu_step_opts", "hc_final_mix", "moe_forward_qwen38",
    "ple_batch_token_ids", "prefill_chunk_rounds", "slice_batch_mm_fields", "step_jit_for_qwen38",
    "validate_segment_batch",
]
