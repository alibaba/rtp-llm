"""Synthetic unit & integration tests for unified Inkling2Model (Small & Mini)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.desc import (
    Inkling2,
    Inkling2Loop,
    get_inkling2_config,
    get_inkling2_logical_schedule,
)
from rtp_llm.models.inkling2.kv_cache import (
    FULL_KV_TAG,
    SCONV_STATE_TAG,
    SWA_KV_TAG,
    resolve_local_kv_heads,
    sconv_state_entry_elems,
)
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.model_desc.inkling2 import Inkling2GraphOwner, Inkling2Model
from rtp_llm.models_py.modules.inkling2.moe import dequantize_inkling2_nvfp4
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, PyModelInputs
from rtp_llm.utils.model_weight import W


class _MockTaggedKVCache:
    def __init__(
        self, *, num_logical_layers: int, local_kv_heads: int, head_dim: int,
        hidden_size: int, num_blocks: int, block_size: int, device: torch.device,
        local_layer_ids: set[int], physical_idx_by_logical: List[int], state_tail_pad: int = 0,
    ) -> None:
        self.layer_count = num_logical_layers
        self.group_tags = [SWA_KV_TAG, FULL_KV_TAG, SCONV_STATE_TAG]
        self._block_size = block_size
        self._layers: Dict[Tuple[int, str], LayerKVCache] = {}
        sconv_width = 3 * sconv_state_entry_elems(local_kv_heads, head_dim, hidden_size) + state_tail_pad
        for l_idx in range(num_logical_layers):
            kv_tag = SWA_KV_TAG if physical_idx_by_logical[l_idx] in local_layer_ids else FULL_KV_TAG
            self._layers[(l_idx, kv_tag)] = LayerKVCache(
                torch.zeros((num_blocks, 2, local_kv_heads, block_size, head_dim), dtype=torch.bfloat16, device=device),
                block_size, l_idx, kv_tag,
            )
            self._layers[(l_idx, SCONV_STATE_TAG)] = LayerKVCache(
                torch.zeros((num_blocks, sconv_width), dtype=torch.bfloat16, device=device),
                block_size, l_idx, SCONV_STATE_TAG,
            )

    def get_layer_cache(self, layer_id: int, tag: str = "") -> LayerKVCache:
        return self._layers[(layer_id, tag)]

    def get_layer_cache_groups(self, layer_id: int) -> List[LayerKVCache]:
        return [v for (lid, _), v in self._layers.items() if lid == layer_id]

    def clone_buffers(self) -> Dict[Tuple[int, str], torch.Tensor]:
        return {k: v.kv_cache_base.clone() for k, v in self._layers.items()}

    def restore_buffers(self, snap: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for k, buf in snap.items():
            self._layers[k].kv_cache_base.copy_(buf)


def _pack_synthetic_nvfp4(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e, n, k = w_f32.shape
    device = w_f32.device
    denom = torch.tensor([2688.0], dtype=torch.float32, device=device)
    w_blocks = w_f32.view(e, n, k // 16, 16)
    blk_absmax = w_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    amax = blk_absmax.amax(dim=(1, 2, 3)).clamp(min=1e-6).contiguous()
    scale_e4m3 = ((blk_absmax.squeeze(-1) / 6.0) * (denom / amax).view(e, 1, 1)).clamp(max=448.0).to(torch.float8_e4m3fn)
    fp4_pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    real_scale = (scale_e4m3.float() * (amax.view(e, 1, 1) / denom)).unsqueeze(-1).clamp(min=1e-12)
    norm_w = (w_blocks / real_scale).clamp(-6.0, 6.0)
    codes = (((norm_w < 0).to(torch.uint8) << 3) | torch.argmin((norm_w.abs().unsqueeze(-1) - fp4_pos).abs(), dim=-1).to(torch.uint8)).view(e, n, k // 2, 2)
    return (codes[..., 0] | (codes[..., 1] << 4)).contiguous(), scale_e4m3.contiguous(), amax, denom


def _pack_synthetic_mxfp8(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    e, n, k = w_f32.shape
    w_blocks = w_f32.view(e, n, k // 32, 32)
    exp = torch.ceil(torch.log2(w_blocks.abs().amax(dim=-1).clamp(min=1e-6) / 224.0)).clamp(-20, 20).to(torch.int32)
    ue8m0 = (exp + 127).clamp(1, 254).to(torch.uint8)
    scale_f32 = torch.pow(2.0, (ue8m0.to(torch.float32) - 127.0)).unsqueeze(-1)
    return (w_blocks / scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(e, n, k).contiguous(), ue8m0.contiguous()


def _make_inkling2_test_config(
    *, is_loop: bool, hidden_size: int = 256, intermediate_size: int = 128, num_heads: int = 4,
    num_kv_heads: int = 2, head_dim: int = 128, n_routed_experts: int = 8, top_k: int = 2,
    vocab_size: int = 512, unpadded_vocab_size: int = 500, num_physical_layers: int = 12,
    local_layer_ids: Optional[List[int]] = None, mxfp8_layers: Optional[List[int]] = None,
    sliding_window_size: int = 64, rel_extent: int = 128,
) -> Tuple[ModelConfig, ParallelismConfig, Dict[str, Any]]:
    if local_layer_ids is None:
        local_layer_ids = [i for i in range(num_physical_layers) if (i % 6) != 5]
    if mxfp8_layers is None:
        mxfp8_layers = []
    nvfp4_ids = [i for i in range(num_physical_layers) if i not in set(mxfp8_layers)]
    loop_cfg = {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 16, "is_varloop": False} if is_loop else None
    raw_cfg: Dict[str, Any] = {
        "model_type": "inkling2_loop" if is_loop else "inkling2",
        "text_config": {
            "model_type": "inkling2_loop_text" if is_loop else "inkling2_text",
            "hidden_size": hidden_size, "intermediate_size": intermediate_size, "num_hidden_layers": num_physical_layers,
            "num_attention_heads": num_heads, "num_key_value_heads": num_kv_heads, "swa_num_attention_heads": num_heads,
            "swa_num_key_value_heads": num_kv_heads, "head_dim": head_dim, "swa_head_dim": head_dim, "d_rel": 16,
            "rel_extent": rel_extent, "sliding_window_size": sliding_window_size, "sconv_kernel_size": 4,
            "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0, "rms_norm_eps": 1e-6, "use_value_norm_no_gamma": True,
            "n_layers_per_attn_res_block": 6, "attn_res_normalize_values": True, "n_routed_experts": n_routed_experts,
            "num_experts_per_tok": top_k, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
            "use_gate_bias": True, "vocab_size": vocab_size, "unpadded_vocab_size": unpadded_vocab_size,
            "final_logit_softcapping": 30.0, "q_bias": False, "o_bias": False, "local_layer_ids": local_layer_ids,
            "mxfp8_layers": mxfp8_layers, "nvfp4_layers": nvfp4_ids, "loop_config": loop_cfg,
        },
    }
    cls = Inkling2Loop if is_loop else Inkling2
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(f"{tmpdir}/config.json", "w") as f:
            json.dump(raw_cfg, f)
        hf_quant = {"quant_method": "inkling2", "model": {"parameter_groups": [
            {"compute_dtype": "nvfp4", "tensors": [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in nvfp4_ids]},
            {"compute_dtype": "mxfp8", "tensors": [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in mxfp8_layers]},
        ]}}
        with open(f"{tmpdir}/hf_quant_config.json", "w") as f:
            json.dump(hf_quant, f)
        mc = cls._create_config(tmpdir)
    mc.attn_config.tokens_per_block = 16
    return mc, ParallelismConfig(), get_inkling2_config(mc)


def _build_synthetic_weights(mc: ModelConfig, pc: ParallelismConfig, cfg: Dict[str, Any], device: torch.device, *, seed: int = 42) -> ModelWeights:
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std=0.05, dtype=torch.bfloat16: (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(device=device, dtype=dtype)
    H, E, I = int(mc.hidden_size), int(mc.expert_num), int(mc.moe_inter_size)
    tp_size, ep_size = int(pc.get_attn_tp_size()), int(pc.ep_size)
    e_local, n_phys, n_log = E // ep_size, int(cfg["num_physical_layers"]), int(cfg["num_logical_layers"])
    local_set, mxfp8_set, is_loop = set(int(i) for i in cfg["local_layer_ids"]), set(int(i) for i in (cfg["mxfp8_layers"] if "mxfp8_layers" in cfg else [])), cfg["loop_config"] is not None
    mw = ModelWeights(n_log, str(device), torch.bfloat16)
    mw.global_weights = {
        W.embedding: randn((mc.vocab_size, H // tp_size), std=0.2),
        INKLING2_W.embed_norm_weight: torch.ones(H, dtype=torch.bfloat16, device=device),
        W.final_ln_gamma: torch.ones(H, dtype=torch.bfloat16, device=device),
        W.lm_head: randn((mc.vocab_size // tp_size, H), std=0.1),
        INKLING2_W.attn_res_output_query: randn((H,), std=0.1, dtype=torch.float32),
    }
    if is_loop:
        core_start, core_end, gate_rank = int(cfg["loop_config"]["core_start"]), int(cfg["loop_config"]["core_end"]), int(cfg["loop_config"]["gate_rank"])
        mw.global_weights[INKLING2_W.loop_cross_pass_queries] = randn((core_end - core_start, 4, H), std=0.1, dtype=torch.float32)

    for p in range(n_phys):
        is_loc, is_mxfp8 = p in local_set, p in mxfp8_set
        hq = int(cfg["swa_num_attention_heads"] if is_loc else mc.attn_config.head_num) // tp_size
        hkv = resolve_local_kv_heads(int(cfg["swa_num_key_value_heads"] if is_loc else mc.attn_config.kv_head_num), tp_size)
        hd = int(cfg["swa_head_dim"] if is_loc else mc.attn_config.size_per_head)
        d_rel = int(cfg["d_rel"])
        rel_ext = min(int(cfg["rel_extent"]), int(cfg["sliding_window_size"])) if is_loc else int(cfg["rel_extent"])
        q_dim, kv_dim = hq * hd, hkv * hd
        lw: Dict[str, torch.Tensor] = {INKLING2_W.attn_res_mlp_query: randn((H,), std=0.1, dtype=torch.float32), INKLING2_W.mlp_norm_weight: torch.ones(H, dtype=torch.bfloat16, device=device)}
        if p >= 1:
            lw[INKLING2_W.attn_res_attn_query] = randn((H,) if is_loc else (3, H), std=0.1, dtype=torch.float32)
        if is_loc:
            lw[INKLING2_W.attn_norm_weight] = torch.ones(H, dtype=torch.bfloat16, device=device)
            lw[INKLING2_W.k_sconv_weight], lw[INKLING2_W.v_sconv_weight] = randn((kv_dim, 1, 4), std=0.25), randn((kv_dim, 1, 4), std=0.25)
        else:
            for nk in (INKLING2_W.q_input_norm_weight, INKLING2_W.k_input_norm_weight, INKLING2_W.v_input_norm_weight):
                lw[nk] = torch.ones(H, dtype=torch.bfloat16, device=device)
            lw.update({
                INKLING2_W.k_sconv_static_w: randn((4, kv_dim), std=0.25), INKLING2_W.k_sconv_weight_proj: randn((hkv * 4, H), std=0.1),
                INKLING2_W.v_sconv_static_w: randn((4, kv_dim), std=0.25), INKLING2_W.v_sconv_weight_proj: randn((hkv * 4, H), std=0.1),
            })
        lw.update({
            INKLING2_W.attn_wq_du: randn((q_dim, H)), INKLING2_W.attn_wk_dv: randn((kv_dim, H)), INKLING2_W.attn_wv_dv: randn((kv_dim, H)),
            INKLING2_W.attn_wr_du: randn((hq * d_rel, H)), INKLING2_W.attn_gate_attn: randn((q_dim, H)),
            INKLING2_W.attn_sink_proj: randn((hq, H)), INKLING2_W.attn_wo_ud: randn((H, q_dim)),
            INKLING2_W.attn_q_l2_clip_scale: torch.ones((hq, hd), dtype=torch.bfloat16, device=device),
            INKLING2_W.attn_rel_l2_clip_scale: torch.ones((hq, d_rel), dtype=torch.bfloat16, device=device),
            INKLING2_W.attn_rel_logits_proj: randn((d_rel, rel_ext), std=0.05),
            INKLING2_W.attn_sconv_weight: randn((H, 1, 4), std=0.25), INKLING2_W.mlp_sconv_weight: randn((H, 1, 4), std=0.25),
            INKLING2_W.moe_gate_weight: randn((E, H), std=0.1),
            INKLING2_W.moe_gate_bias: torch.linspace(-4.0, 4.0, E, dtype=torch.float32, device=device),
        })
        if is_loop and (core_start <= p < core_end):
            for cname in INKLING2_W.CONTROLLER_NAMES:
                lw[INKLING2_W.controller_key(cname, "down_weight")] = randn((gate_rank, 2 * H), std=0.08)
                lw[INKLING2_W.controller_key(cname, "forget_weight")] = randn((H, gate_rank), std=0.08)
                lw[INKLING2_W.controller_key(cname, "gain_weight")] = randn((H, gate_rank), std=0.08)
        w13_f32, w2_f32 = randn((e_local, 2 * I, H), std=0.03, dtype=torch.float32), randn((e_local, H, I), std=0.03, dtype=torch.float32)
        if is_mxfp8:
            lw[INKLING2_W.moe_w13_weight], lw[INKLING2_W.moe_w13_scale] = _pack_synthetic_mxfp8(w13_f32)
            lw[INKLING2_W.moe_w2_weight], lw[INKLING2_W.moe_w2_scale] = _pack_synthetic_mxfp8(w2_f32)
        else:
            lw[INKLING2_W.moe_w13_weight], lw[INKLING2_W.moe_w13_scale], lw[INKLING2_W.moe_w13_amax], lw[INKLING2_W.moe_w13_denom] = _pack_synthetic_nvfp4(w13_f32)
            lw[INKLING2_W.moe_w2_weight], lw[INKLING2_W.moe_w2_scale], lw[INKLING2_W.moe_w2_amax], lw[INKLING2_W.moe_w2_denom] = _pack_synthetic_nvfp4(w2_f32)
        mw.weights[p] = lw
    return mw


def _ref_rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(weight.dtype) if weight is not None else normed.to(x.dtype)


def _ref_block_attn_res(blocks: List[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    normed = torch.stack(blocks + [partial], dim=0).float()
    normed = normed * torch.rsqrt(normed.pow(2).mean(dim=-1, keepdim=True) + eps)
    q = query.float() / math.sqrt(float(query.shape[-1]))
    if q.ndim == 1:
        w = torch.softmax(torch.einsum("mth,h->mt", normed, q), dim=0)
        return (w.unsqueeze(-1) * normed).sum(dim=0)
    w = torch.softmax(torch.einsum("mth,qh->qmt", normed, q), dim=1)
    return torch.einsum("qmt,mth->qth", w, normed)


def _ref_message_gate(h: torch.Tensor, m: torch.Tensor, dw: torch.Tensor, fw: torch.Tensor, gw: torch.Tensor, nw: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    z = F.linear(torch.cat([_ref_rms_norm(h.float(), eps=eps).to(dw.dtype), _ref_rms_norm(m.float(), eps=eps).to(dw.dtype)], dim=-1), dw).float()
    mixed = (1.0 - torch.tanh(F.linear(z, fw.float()))) * h.float() + torch.tanh(F.linear(z, gw.float())) * m.float()
    return _ref_rms_norm(mixed, nw, eps=eps)


def _ref_sconv(x: torch.Tensor, w: Optional[torch.Tensor], dyn_in: Optional[torch.Tensor] = None, sw: Optional[torch.Tensor] = None, wp: Optional[torch.Tensor] = None, n_kv: int = 1) -> torch.Tensor:
    T, D = x.shape
    xf = x.float()
    xp = torch.cat([torch.zeros((3, D), dtype=torch.float32, device=x.device), xf], dim=0)
    acc = xf.clone()
    if dyn_in is None:
        wf = w.squeeze(1).float()
        for lag in range(4):
            acc = acc + xp[3 - lag : 3 - lag + T] * wf[:, 3 - lag]
        return (acc / math.sqrt(5.0)).to(x.dtype)
    dw = F.linear(dyn_in.to(wp.dtype), wp).float().view(T, n_kv, 4).repeat_interleave(D // n_kv, dim=1).reshape(T, D, 4)
    for lag in range(4):
        acc = acc + xp[3 - lag : 3 - lag + T] * (sw.float()[lag].unsqueeze(0) + dw[:, :, lag])
    return (acc / 3.0).to(x.dtype)


def _ref_l2_clip(x: torch.Tensor, scale: Any, thresh: float) -> torch.Tensor:
    ratio = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-6) / thresh
    scale_t = scale if torch.is_tensor(scale) else torch.tensor(scale, device=x.device, dtype=torch.float32)
    return torch.where(ratio > 1.0, x / ratio, x) * scale_t


def _ref_inkling2_moe(x: torch.Tensor, lw: Dict[str, torch.Tensor], is_mxfp8: bool, top_k: int, route_scale: float, gate_cap: float, up_cap: float) -> torch.Tensor:
    scores = torch.sigmoid(F.linear(x.float(), lw[INKLING2_W.moe_gate_weight].float()))
    _, topk_idx = torch.topk(scores + lw[INKLING2_W.moe_gate_bias].float().unsqueeze(0), k=top_k, dim=-1, sorted=False)
    raw_w = torch.gather(scores, 1, topk_idx)
    topk_w = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * route_scale
    if is_mxfp8:
        w13 = (lw[INKLING2_W.moe_w13_weight].float() * (lw[INKLING2_W.moe_w13_scale].to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=-1)).float()
        w2 = (lw[INKLING2_W.moe_w2_weight].float() * (lw[INKLING2_W.moe_w2_scale].to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=-1)).float()
    else:
        w13 = dequantize_inkling2_nvfp4(lw[INKLING2_W.moe_w13_weight], lw[INKLING2_W.moe_w13_scale], lw[INKLING2_W.moe_w13_amax], lw[INKLING2_W.moe_w13_denom]).float()
        w2 = dequantize_inkling2_nvfp4(lw[INKLING2_W.moe_w2_weight], lw[INKLING2_W.moe_w2_scale], lw[INKLING2_W.moe_w2_amax], lw[INKLING2_W.moe_w2_denom]).float()
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.shape[0]):
        for ki in range(top_k):
            e = int(topk_idx[t, ki].item())
            gu = F.linear(x.float()[t : t + 1], w13[e])
            g, u = gu[..., 0::2], gu[..., 1::2]
            act = (gate_cap * torch.tanh(g / gate_cap)) * torch.sigmoid(g) * (up_cap * torch.tanh(u / up_cap))
            out[t : t + 1] += topk_w[t, ki] * F.linear(act, w2[e])
    return out.to(x.dtype)


def _ref_single_seq_forward(input_ids: torch.Tensor, mc: ModelConfig, cfg: Dict[str, Any], mw: ModelWeights) -> Tuple[torch.Tensor, torch.Tensor]:
    sched, g = get_inkling2_logical_schedule(mc), mw.global_weights
    is_loop = cfg["loop_config"] is not None
    core_start = int(cfg["loop_config"]["core_start"]) if is_loop else -1
    local_set, mxfp8_set = set(int(i) for i in cfg["local_layer_ids"]), set(int(i) for i in (cfg["mxfp8_layers"] if "mxfp8_layers" in cfg else []))
    T = int(input_ids.shape[0])
    blocks: List[torch.Tensor] = []
    partial = _ref_rms_norm(F.embedding(input_ids.long(), g[W.embedding].to(input_ids.device)), g[INKLING2_W.embed_norm_weight], eps=1e-6).float()
    snap_blocks_len, snap_partial, prev_blocks = 0, None, []

    for step in sched:
        if is_loop:
            if step.physical_idx == core_start and step.pass_idx == 0:
                snap_blocks_len, snap_partial = len(blocks), partial.clone()
            elif step.pass_idx > 0 and step.loop_layer_idx == 0:
                prev_blocks = [b.clone() for b in blocks[snap_blocks_len + 1 :]] + [partial.clone()]
                blocks, partial = blocks[:snap_blocks_len], snap_partial.clone()
        lw, p = mw.weights[step.physical_idx], step.physical_idx
        is_loc = p in local_set
        hq = int(cfg["swa_num_attention_heads"] if is_loc else mc.attn_config.head_num)
        hkv = int(cfg["swa_num_key_value_heads"] if is_loc else mc.attn_config.kv_head_num)
        hd = int(cfg["swa_head_dim"] if is_loc else mc.attn_config.size_per_head)
        d_rel = int(cfg["d_rel"])
        rel_ext = min(int(cfg["rel_extent"]), int(cfg["sliding_window_size"])) if is_loc else int(cfg["rel_extent"])
        msgs = _ref_block_attn_res(prev_blocks[:-1], prev_blocks[-1], g[INKLING2_W.loop_cross_pass_queries][step.loop_layer_idx]) if (is_loop and step.pass_idx > 0) else None
        if p == 0:
            qh = kh = vh = _ref_rms_norm(partial.to(torch.bfloat16), lw[INKLING2_W.attn_norm_weight])
        elif is_loc:
            h_in = _ref_block_attn_res(blocks, partial, lw[INKLING2_W.attn_res_attn_query])
            if msgs is None:
                qh = kh = vh = _ref_rms_norm(h_in.to(torch.float32), lw[INKLING2_W.attn_norm_weight]).to(torch.bfloat16)
            else:
                qh, kh, vh = [
                    _ref_message_gate(h_in, msgs[idx], lw[INKLING2_W.controller_key(cn, "down_weight")], lw[INKLING2_W.controller_key(cn, "forget_weight")], lw[INKLING2_W.controller_key(cn, "gain_weight")], lw[INKLING2_W.attn_norm_weight])
                    for idx, cn in enumerate(("attn", "k", "v"))
                ]
        else:
            h3 = _ref_block_attn_res(blocks, partial, lw[INKLING2_W.attn_res_attn_query])
            nks = (INKLING2_W.q_input_norm_weight, INKLING2_W.k_input_norm_weight, INKLING2_W.v_input_norm_weight)
            if msgs is None:
                qh, kh, vh = [_ref_rms_norm(h3[i], lw[nks[i]]).to(torch.bfloat16) for i in range(3)]
            else:
                qh, kh, vh = [
                    _ref_message_gate(h3[i], msgs[i], lw[INKLING2_W.controller_key(cn, "down_weight")], lw[INKLING2_W.controller_key(cn, "forget_weight")], lw[INKLING2_W.controller_key(cn, "gain_weight")], lw[nks[i]])
                    for i, cn in enumerate(("attn", "k", "v"))
                ]
        q = F.linear(qh, lw[INKLING2_W.attn_wq_du]).view(T, hq, hd).float()
        r = F.linear(qh, lw[INKLING2_W.attn_wr_du]).view(T, hq, d_rel).float()
        gate = F.linear(qh, lw[INKLING2_W.attn_gate_attn]).view(T, hq, hd).float()
        sinks = F.linear(qh, lw[INKLING2_W.attn_sink_proj]).float()
        kr, vr = F.linear(kh, lw[INKLING2_W.attn_wk_dv]), F.linear(vh, lw[INKLING2_W.attn_wv_dv])
        if is_loc:
            k_c = _ref_sconv(kr, lw[INKLING2_W.k_sconv_weight]).view(T, hkv, hd).float()
            v_c = _ref_sconv(vr, lw[INKLING2_W.v_sconv_weight]).view(T, hkv, hd).float()
        else:
            k_c = _ref_sconv(kr, None, kh, lw[INKLING2_W.k_sconv_static_w], lw[INKLING2_W.k_sconv_weight_proj], hkv).view(T, hkv, hd).float()
            v_c = _ref_sconv(vr, None, vh, lw[INKLING2_W.v_sconv_static_w], lw[INKLING2_W.v_sconv_weight_proj], hkv).view(T, hkv, hd).float()
        q = _ref_l2_clip(q, lw[INKLING2_W.attn_q_l2_clip_scale].float(), float(cfg["qk_l2_clip_threshold"]))
        k_c = _ref_l2_clip(k_c, 1.0, float(cfg["qk_l2_clip_threshold"]))
        r = _ref_l2_clip(r, lw[INKLING2_W.attn_rel_l2_clip_scale].float(), float(cfg["rel_l2_clip_threshold"]))
        v_c = v_c * torch.rsqrt(v_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        if not is_loc:
            q = q * (1.0 + float(cfg["log_scaling_alpha"]) * torch.log1p(torch.arange(T, dtype=torch.float32, device=q.device).view(T, 1, 1) / float(cfg["log_scaling_n_floor"])))
        rel_all = torch.matmul(r.reshape(-1, d_rel), lw[INKLING2_W.attn_rel_logits_proj].float()).view(T, hq, rel_ext)
        k_rep, v_rep = k_c.repeat_interleave(hq // hkv, dim=1), v_c.repeat_interleave(hq // hkv, dim=1)
        o_heads, sw, inv_s = [], int(cfg["sliding_window_size"]), 1.0 / math.sqrt(float(hd))
        for ti in range(T):
            lo, hi = (max(0, ti - (sw - 1)) if is_loc else 0), ti + 1
            sc = torch.einsum("hd,shd->hs", q[ti], k_rep[lo:hi]) * inv_s
            dists = ti - torch.arange(lo, hi, device=q.device)
            mr = dists < rel_ext
            if mr.any():
                sc[:, mr] += rel_all[ti, :, dists[mr]]
            s_max = torch.maximum(sc.max(dim=-1).values, sinks[ti])
            es, esk = torch.exp(sc - s_max.unsqueeze(-1)), torch.exp(sinks[ti] - s_max)
            probs = es / (es.sum(dim=-1) + esk).unsqueeze(-1)
            o_heads.append(torch.einsum("hs,shd->hd", probs, v_rep[lo:hi]) * torch.sigmoid(gate[ti]))
        attn_out = _ref_sconv(F.linear(torch.stack(o_heads, dim=0).reshape(T, hq * hd).to(torch.bfloat16), lw[INKLING2_W.attn_wo_ud]), lw[INKLING2_W.attn_sconv_weight])
        blocks, partial = (blocks + [partial], attn_out.float()) if step.is_block_boundary else (blocks, partial + attn_out.float())
        h_mlp = _ref_block_attn_res(blocks, partial, lw[INKLING2_W.attn_res_mlp_query])
        if msgs is None:
            mlp_in = _ref_rms_norm(h_mlp, lw[INKLING2_W.mlp_norm_weight]).to(torch.bfloat16)
        else:
            mlp_in = _ref_message_gate(h_mlp, msgs[3], lw[INKLING2_W.controller_key("mlp", "down_weight")], lw[INKLING2_W.controller_key("mlp", "forget_weight")], lw[INKLING2_W.controller_key("mlp", "gain_weight")], lw[INKLING2_W.mlp_norm_weight])
        mlp_raw = _ref_inkling2_moe(mlp_in, lw, is_mxfp8=(p in mxfp8_set), top_k=int(mc.moe_k), route_scale=float(cfg["route_scale"]), gate_cap=float(cfg["mlp_gate_softcap"]), up_cap=float(cfg["mlp_up_softcap"]))
        partial = partial + _ref_sconv(mlp_raw, lw[INKLING2_W.mlp_sconv_weight]).float()

    final_hidden = _ref_rms_norm(_ref_block_attn_res(blocks, partial, g[INKLING2_W.attn_res_output_query]), g[W.final_ln_gamma], eps=1e-6).to(torch.bfloat16)
    logits = float(cfg["final_logit_softcapping"]) * torch.tanh(F.linear(final_hidden.float(), g[W.lm_head].float()) / float(cfg["final_logit_softcapping"]))
    logits[:, int(cfg["unpadded_vocab_size"]) :] = float("-inf")
    return final_hidden, logits


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().reshape(-1).float(), b.detach().reshape(-1).float()
    return 1.0 if af.numel() == 0 else float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _build_prefill_inputs(token_seqs: List[torch.Tensor], block_tables: List[List[int]], prefix_lens: Optional[List[int]], tags: Tuple[str, ...], device: torch.device) -> PyModelInputs:
    flat_ids = torch.cat(token_seqs, dim=0).to(device=device, dtype=torch.int32)
    cu = [0]
    for s in token_seqs:
        cu.append(cu[-1] + int(s.numel()))
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    in_lens_cpu = torch.tensor([int(s.numel()) for s in token_seqs], dtype=torch.int32)
    pref_cpu = torch.tensor(prefix_lens or [0] * len(token_seqs), dtype=torch.int32)
    max_bt = max(len(bt) for bt in block_tables)
    bt_t = torch.tensor([bt + [0] * (max_bt - len(bt)) for bt in block_tables], dtype=torch.int32, device=device)
    attn_dict: Dict[str, PyAttentionInputs] = {}
    for tag in tags:
        ai = PyAttentionInputs()
        ai.is_prefill, ai.is_target_verify, ai.total_tokens = True, False, int(flat_ids.numel())
        ai.cu_seqlens_device, ai.input_lengths, ai.prefix_lengths = cu_t, in_lens_cpu, pref_cpu
        ai.kv_cache_block_id_device = ai.kv_cache_kernel_block_id_device = bt_t
        attn_dict[tag] = ai
    mi = PyModelInputs()
    mi.input_ids, mi.attention_inputs = flat_ids, attn_dict
    return mi


def _build_decode_inputs(
    token_ids: List[int], kv_lens_plus1: List[int], block_tables: List[List[int]], tags: Tuple[str, ...], device: torch.device,
    *, is_target_verify: bool = False, verify_prefix_lens: Optional[List[int]] = None, verify_q_lens: Optional[List[int]] = None,
) -> PyModelInputs:
    flat_ids = torch.tensor(token_ids, dtype=torch.int32, device=device)
    max_bt = max(len(bt) for bt in block_tables)
    bt_t = torch.tensor([bt + [0] * (max_bt - len(bt)) for bt in block_tables], dtype=torch.int32, device=device)
    seq_p1 = torch.tensor(kv_lens_plus1, dtype=torch.int32, device=device)
    attn_dict: Dict[str, PyAttentionInputs] = {}
    for tag in tags:
        ai = PyAttentionInputs()
        ai.is_prefill, ai.is_target_verify, ai.total_tokens = False, is_target_verify, int(flat_ids.numel())
        ai.kv_cache_block_id_device = ai.kv_cache_kernel_block_id_device = bt_t
        if is_target_verify:
            assert verify_prefix_lens is not None and verify_q_lens is not None
            ai.prefix_lengths = torch.tensor(verify_prefix_lens, dtype=torch.int32)
            ai.input_lengths = torch.tensor(verify_q_lens, dtype=torch.int32)
        else:
            ai.sequence_lengths_plus_1_device = seq_p1
        attn_dict[tag] = ai
    mi = PyModelInputs()
    mi.input_ids, mi.attention_inputs = flat_ids, attn_dict
    return mi


@unittest.skipUnless(torch.cuda.is_available(), "Inkling2Model tests require CUDA B300/Blackwell")
class TestInkling2Model(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)

    def _init_model_and_cache(self, *, is_loop: bool, num_physical_layers: int, mxfp8_layers: Optional[List[int]] = None, num_blocks: int = 32, seed: int = 42, state_tail_pad: int = 0):
        mc, pc, cfg = _make_inkling2_test_config(is_loop=is_loop, num_physical_layers=num_physical_layers, mxfp8_layers=mxfp8_layers)
        mw = _build_synthetic_weights(mc, pc, cfg, self.device, seed=seed)
        model = Inkling2Model(mc, pc, mw, max_generate_batch_size=16)
        sched = get_inkling2_logical_schedule(mc)
        cache = _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]), local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head), hidden_size=int(mc.hidden_size),
            num_blocks=num_blocks, block_size=int(mc.attn_config.tokens_per_block), device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]),
            physical_idx_by_logical=[s.physical_idx for s in sched], state_tail_pad=state_tail_pad,
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=cache)))
        return model, mc, cfg, mw, cache

    def test_linear_small_style_prefill_and_decode_parity(self) -> None:
        model, mc, cfg, mw, cache = self._init_model_and_cache(is_loop=False, num_physical_layers=12, mxfp8_layers=[6, 7, 8, 9, 10, 11], state_tail_pad=16)
        tags = model._expected_cache_tags
        seq0 = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int32, device=self.device)
        seq1 = torch.tensor([101, 102, 103, 104, 105, 106, 107], dtype=torch.int32, device=self.device)
        pref_out = model(_build_prefill_inputs([seq0, seq1], [[1, 2], [3, 4]], [0, 0], tags, self.device)).hidden_states
        pref_logits = model.forward_post_layers(pref_out)
        ref_h0, _, = _ref_single_seq_forward(seq0, mc, cfg, mw)
        ref_h1, _, = _ref_single_seq_forward(seq1, mc, cfg, mw)
        self.assertGreater(_cos_sim(pref_out[:5], ref_h0), 0.95)
        self.assertGreater(_cos_sim(pref_out[5:], ref_h1), 0.95)

        cur_0, cur_1, dec_logits = seq0, seq1, pref_logits
        for step_i in range(3):
            tok0 = int(torch.argmax(pref_logits[4] if step_i == 0 else dec_logits[0]).item())
            tok1 = int(torch.argmax(pref_logits[11] if step_i == 0 else dec_logits[1]).item())
            dec_h = model(_build_decode_inputs([tok0, tok1], [len(cur_0) + 1, len(cur_1) + 1], [[1, 2], [3, 4]], tags, self.device)).hidden_states
            dec_logits = model.forward_post_layers(dec_h)
            cur_0 = torch.cat([cur_0, torch.tensor([tok0], dtype=torch.int32, device=self.device)])
            cur_1 = torch.cat([cur_1, torch.tensor([tok1], dtype=torch.int32, device=self.device)])
        # Verify step-by-step decode continuation matches full Blackwell prefill
        _, mc2, _, _, cache_full = self._init_model_and_cache(is_loop=False, num_physical_layers=12, mxfp8_layers=[6, 7, 8, 9, 10, 11], state_tail_pad=16)
        del mc2
        saved = model.kv_cache
        model.kv_cache = cache_full
        full_h = model(_build_prefill_inputs([cur_0, cur_1], [[5, 6], [7, 8]], [0, 0], tags, self.device)).hidden_states
        model.kv_cache = saved
        self.assertGreater(_cos_sim(dec_h[0], full_h[len(cur_0) - 1]), 0.99)
        self.assertGreater(_cos_sim(dec_h[1], full_h[-1]), 0.99)

    def test_loop_prefill_chunked_prefix_verify_decode_parity(self) -> None:
        model, mc, cfg, mw, _ = self._init_model_and_cache(is_loop=True, num_physical_layers=18, num_blocks=48, seed=7)
        tags = model._expected_cache_tags
        full_seq = torch.arange(10, 30, dtype=torch.int32, device=self.device)
        ref_h, ref_l = _ref_single_seq_forward(full_seq, mc, cfg, mw)
        h_full = model(_build_prefill_inputs([full_seq], [[1, 2]], [0], tags, self.device)).hidden_states
        l_full = model.forward_post_layers(h_full)
        self.assertGreater(_cos_sim(h_full, ref_h), 0.85)
        self.assertGreater(_cos_sim(l_full[:, : cfg["unpadded_vocab_size"]], ref_l[:, : cfg["unpadded_vocab_size"]]), 0.85)

        sched = get_inkling2_logical_schedule(mc)
        make_cache = lambda: _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]), local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head), hidden_size=int(mc.hidden_size), num_blocks=48,
            block_size=int(mc.attn_config.tokens_per_block), device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]), physical_idx_by_logical=[s.physical_idx for s in sched],
        )
        model.initialize(SimpleNamespace(kv_cache=make_cache()))
        h_c1 = model(_build_prefill_inputs([full_seq[:12]], [[5, 6]], [0], tags, self.device)).hidden_states
        h_c2 = model(_build_prefill_inputs([full_seq[12:]], [[5, 6]], [12], tags, self.device)).hidden_states
        h_chunked = torch.cat([h_c1, h_c2], dim=0)
        self.assertGreater(_cos_sim(h_chunked, h_full), 0.9999)
        h_hit = model(_build_prefill_inputs([full_seq[16:]], [[5, 7]], [16], tags, self.device)).hidden_states
        self.assertGreater(_cos_sim(h_hit, h_full[16:]), 0.9999)

        verify_toks = [41, 42, 43]
        dec_ver_h = model(_build_decode_inputs(verify_toks, [], [[5, 7]], tags, self.device, is_target_verify=True, verify_prefix_lens=[20], verify_q_lens=[3])).hidden_states
        ver_seq = torch.cat([full_seq, torch.tensor(verify_toks, dtype=torch.int32, device=self.device)])
        model.initialize(SimpleNamespace(kv_cache=make_cache()))
        h_ver_full = model(_build_prefill_inputs([ver_seq], [[8, 9]], [0], tags, self.device)).hidden_states
        self.assertGreater(_cos_sim(dec_ver_h, h_ver_full[-3:]), 0.97)

    def _run_cuda_graph_decode_suite(self, is_loop: bool) -> None:
        model, _, _, _, cache = self._init_model_and_cache(is_loop=is_loop, num_physical_layers=18 if is_loop else 12, num_blocks=64, seed=23 if is_loop else 29)
        tags = model._expected_cache_tags
        owner = model.prepare_fmha_impl(_build_decode_inputs([1], [1], [[1]], tags, self.device), is_cuda_graph=True)
        self.assertIsInstance(owner, Inkling2GraphOwner)
        seqs = [
            torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32, device=self.device),
            torch.tensor([10, 11, 12], dtype=torch.int32, device=self.device),
            torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=self.device),
        ]
        model(_build_prefill_inputs(seqs, [[1], [2], [3]], [0, 0, 0], tags, self.device))
        graph_bs, max_bt_cols = 4, 4
        static_ids = torch.zeros(graph_bs, dtype=torch.int32, device=self.device)
        static_bt = torch.zeros((graph_bs, max_bt_cols), dtype=torch.int32, device=self.device)
        static_seq_p1 = torch.ones(graph_bs, dtype=torch.int32, device=self.device)
        static_attn = {}
        for t in tags:
            ai = PyAttentionInputs()
            ai.is_prefill, ai.is_target_verify, ai.is_cuda_graph, ai.total_tokens = False, False, True, graph_bs
            ai.kv_cache_block_id_device = ai.kv_cache_kernel_block_id_device = static_bt
            ai.sequence_lengths_plus_1_device = static_seq_p1
            static_attn[t] = ai
        static_mi = PyModelInputs()
        static_mi.input_ids, static_mi.attention_inputs = static_ids, static_attn
        base_snap = cache.clone_buffers()
        static_ids.copy_(torch.tensor([7, 13, 0, 0], dtype=torch.int32, device=self.device))
        static_seq_p1.copy_(torch.tensor([6, 4, 1, 1], dtype=torch.int32, device=self.device))
        static_bt.copy_(torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32, device=self.device))
        owner.prepare_cuda_graph(static_attn)
        _ = model(static_mi, fmha_impl=owner)
        cache.restore_buffers(base_snap)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = model(static_mi, fmha_impl=owner)
        torch.cuda.synchronize()
        cache.restore_buffers(base_snap)
        eager_snap, graph_snap = cache.clone_buffers(), cache.clone_buffers()
        for r_idx in range(10):
            if r_idx % 3 == 0:
                live_bs, toks, lens, bts = 2, [30 + r_idx, 40 + r_idx, 0, 0], [6 + r_idx // 3, 4 + r_idx // 3, 1, 1], [[1, 4, 0, 0], [2, 5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            elif r_idx % 3 == 1:
                live_bs, toks, lens, bts = 3, [50 + r_idx, 60 + r_idx, 70 + r_idx, 0], [7 + r_idx // 3, 5 + r_idx // 3, 5 + r_idx // 3, 1], [[1, 4, 0, 0], [2, 5, 0, 0], [3, 6, 0, 0], [0, 0, 0, 0]]
            else:
                live_bs, toks, lens, bts = 1, [80 + r_idx, 0, 0, 0], [8 + r_idx // 3, 1, 1, 1], [[1, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            static_ids.copy_(torch.tensor(toks, dtype=torch.int32, device=self.device))
            static_seq_p1.copy_(torch.tensor(lens, dtype=torch.int32, device=self.device))
            static_bt.copy_(torch.tensor(bts, dtype=torch.int32, device=self.device))
            cache.restore_buffers(eager_snap)
            eager_h = model(_build_decode_inputs(toks, lens, bts, tags, self.device)).hidden_states[:live_bs].clone()
            eager_snap = cache.clone_buffers()
            cache.restore_buffers(graph_snap)
            owner.prepare_cuda_graph(static_attn)
            graph.replay()
            torch.cuda.synchronize()
            g_h = graph_out.hidden_states[:live_bs].clone()
            graph_snap = cache.clone_buffers()
            self.assertEqual((eager_h - g_h).abs().max().item(), 0.0, f"Replay {r_idx} (is_loop={is_loop}) mismatch")

    def test_cuda_graph_capture_and_10_replays_linear_and_loop(self) -> None:
        self._run_cuda_graph_decode_suite(is_loop=False)
        self._run_cuda_graph_decode_suite(is_loop=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
