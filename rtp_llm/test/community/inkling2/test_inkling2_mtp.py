"""Comprehensive unit, parity, CUDA-Graph, and 2-GPU distributed tests for Inkling-2 MTP, DP+EP, and CP+EP."""

from __future__ import annotations

import faulthandler
import json
import math
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2 import (
    INKLING2_MTP_W,
    Inkling2,
    Inkling2Loop,
    Inkling2LoopMtp,
    Inkling2Mtp,
    Inkling2MtpWeightInfo,
    build_inkling2_mtp_kv_cache_spec_descs,
    get_inkling2_config,
    get_inkling2_logical_schedule,
    get_inkling2_mtp_config,
)
from rtp_llm.models.inkling2.kv_cache import FULL_KV_TAG, SCONV_STATE_TAG, SWA_KV_TAG
from rtp_llm.models.inkling2.mtp import _clamp_target_layer_ids_for_validation
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.model_desc.inkling2 import (
    Inkling2GraphOwner,
    Inkling2Model,
    Inkling2MtpModel,
)
from rtp_llm.models_py.modules.inkling2.mtp_kernels import (
    dflash_block_paged_attn,
    gather_f_rnn,
    mix_rmsnorm,
    rmsnorm_neox_rope,
    scatter_f_rnn,
)
from rtp_llm.ops import (
    CPRotateMethod,
    HWKernelConfig,
    KVCacheSpecType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyContextParallelParams,
    PyModelInputs,
)
from rtp_llm.test.community.inkling2.test_inkling2_model import (
    _build_decode_inputs,
    _build_prefill_inputs,
)
from rtp_llm.test.community.inkling2.test_inkling2_model import (
    _build_synthetic_weights as _build_target_synthetic_weights,
)
from rtp_llm.test.community.inkling2.test_inkling2_model import (
    _cos_sim,
    _make_inkling2_test_config,
    _MockTaggedKVCache,
)
from rtp_llm.utils.model_weight import W

_MINI_CKPT_PATH = os.environ.get(
    "INKLING2_MINI_CKPT_PATH",
    "/mnt/fuse/smoke-test/hf/thinkingmachines--Inkling-2-Mini--1040c7393f82a68d2b0ae53d241c71e440ac7e17",
)
_SMALL_CKPT_PATH = os.environ.get(
    "INKLING2_SMALL_CKPT_PATH",
    "/mnt/fuse/smoke-test/hf/thinkingmachines--Inkling-2-Small--e5c86730e192c7bb39811cabdad82cdbbd66894e",
)


class _MockMtpKVCache:
    """In-memory multi-group KV + OPAQUE_STATE cache matching C++ KVCache API."""

    def __init__(
        self,
        *,
        num_layers: int,
        local_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        num_blocks: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        self.layer_count = int(num_layers)
        self.group_tags = [FULL_KV_TAG, SCONV_STATE_TAG]
        self._block_size = int(block_size)
        self._layers: Dict[Tuple[int, str], LayerKVCache] = {}
        for l_idx in range(self.layer_count):
            kv_buf = torch.zeros(
                (num_blocks, 2, local_kv_heads, block_size, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            self._layers[(l_idx, FULL_KV_TAG)] = LayerKVCache(
                kv_buf, block_size, l_idx, FULL_KV_TAG
            )
            sc_buf = torch.zeros(
                (num_blocks, block_size, hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            self._layers[(l_idx, SCONV_STATE_TAG)] = LayerKVCache(
                sc_buf, block_size, l_idx, SCONV_STATE_TAG
            )

    def get_entries_per_block(self, tag: str) -> int:
        return self._block_size if tag == SCONV_STATE_TAG else 0

    def getEntriesPerBlock(self, tag: str) -> int:
        return self.get_entries_per_block(tag)

    def getKernelSeqSizePerBlock(self, _tag: str) -> int:
        return self._block_size

    def get_layer_cache(self, layer_id: int, tag: str = "") -> LayerKVCache:
        return self._layers[(layer_id, tag)]

    def get_layer_cache_groups(self, layer_id: int) -> List[LayerKVCache]:
        return [
            self._layers[(layer_id, FULL_KV_TAG)],
            self._layers[(layer_id, SCONV_STATE_TAG)],
        ]

    def clone_buffers(self) -> Dict[Tuple[int, str], torch.Tensor]:
        return {k: v.kv_cache_base.clone() for k, v in self._layers.items()}

    def restore_buffers(self, snap: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for k, buf in snap.items():
            self._layers[k].kv_cache_base.copy_(buf)


def _make_synthetic_mtp_config_dict(
    *,
    is_loop: bool = True,
    hidden_size: int = 256,
    inter_size: int = 512,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    num_draft_layers: int = 3,
    local_draft_ids: Optional[List[int]] = None,
    sliding_window_size: int = 16,
    block_size: int = 8,
    markov_rank: int = 64,
    vocab_size: int = 512,
    unpadded_vocab_size: int = 500,
    target_layer_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if local_draft_ids is None:
        local_draft_ids = [0, 2] if num_draft_layers == 3 else [0, 1]
    n_target_phys = 18 if is_loop else 12
    target_local = [i for i in range(n_target_phys) if (i % 6) != 5]
    loop_cfg = (
        {
            "core_start": 6,
            "core_end": 12,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": False,
        }
        if is_loop
        else None
    )
    if target_layer_ids is None:
        target_layer_ids = [2, 11, 23, 30]
    return {
        "architectures": [
            "Inkling2LoopForCausalLM" if is_loop else "Inkling2ForCausalLM"
        ],
        "text_config": {
            "model_type": "inkling2_loop_text" if is_loop else "inkling2_text",
            "torch_dtype": "bfloat16",
            "hidden_size": hidden_size,
            "num_hidden_layers": n_target_phys,
            "vocab_size": vocab_size,
            "unpadded_vocab_size": unpadded_vocab_size,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "d_rel": 16,
            "rel_extent": 128,
            "rms_norm_eps": 1e-6,
            "sliding_window_size": sliding_window_size,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "n_layers_per_attn_res_block": 6,
            "local_layer_ids": target_local,
            "mxfp8_layers": [16, 17] if is_loop else [10, 11],
            "final_logit_softcapping": 30.0,
            "loop_config": loop_cfg,
        },
        "mtp_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_draft_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter_size,
            "local_layer_ids": local_draft_ids,
            "sliding_window_size": sliding_window_size,
            "rope_theta": 1000000.0,
            "block_size": block_size,
            "markov_rank": markov_rank,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": target_layer_ids,
            "rms_norm_eps": 1e-6,
        },
    }


def _build_synthetic_mtp_weights(
    mc: ModelConfig,
    pc: ParallelismConfig,
    device: torch.device,
    *,
    seed: int = 123,
) -> Tuple[ModelWeights, Dict[str, torch.Tensor]]:
    """Build synthetic MTP ModelWeights on ``device`` AND raw CPU weight dict for reference."""
    mtp_cfg = get_inkling2_mtp_config(mc)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rbf16(shape: Tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(
            torch.bfloat16
        )

    def norm_w(dim: int) -> torch.Tensor:
        return (0.9 + 0.2 * torch.rand((dim,), generator=g, dtype=torch.float32)).to(
            torch.bfloat16
        )

    H = int(mtp_cfg["hidden_size"])
    num_layers = int(mtp_cfg["num_layers"])
    num_heads = int(mtp_cfg["num_attention_heads"])
    num_kv_heads = int(mtp_cfg["num_key_value_heads"])
    head_dim = int(mtp_cfg["head_dim"])
    inter_size = int(mtp_cfg["intermediate_size"])
    num_ctx = int(mtp_cfg["num_context_features"])
    rank = int(mtp_cfg["markov_rank"])
    vocab_size = int(mc.vocab_size)
    attn_tp = int(pc.get_attn_tp_size())
    tp_rank = int(pc.tp_rank) if attn_tp > 1 else 0

    raw: Dict[str, torch.Tensor] = {
        W.embedding: rbf16((vocab_size, H), std=0.2),
        INKLING2_W.embed_norm_weight: norm_w(H),
        W.final_ln_gamma: norm_w(H),
        INKLING2_MTP_W.fuse_weight: rbf16((num_layers + 1, num_ctx), std=0.5),
        INKLING2_MTP_W.mask_embed: rbf16((H,), std=0.2),
        INKLING2_MTP_W.markov_dflare_norm: norm_w(H),
        W.dspark_markov_w1: rbf16((vocab_size, rank), std=0.05),
        W.dspark_rnn_proj_w: rbf16((3 * rank, 2 * rank + 2 * H), std=0.05),
        W.dspark_rnn_proj_b: rbf16((3 * rank,), std=0.02),
        W.dspark_hidden_out_w: rbf16((H, rank), std=0.05),
        W.dspark_hidden_out_b: rbf16((H,), std=0.02),
        W.lm_head: rbf16((vocab_size, H), std=0.05),
    }

    mw = ModelWeights(num_layers, str(device), torch.bfloat16)
    mw.global_weights[W.embedding] = (
        raw[W.embedding].chunk(attn_tp, dim=-1)[tp_rank].contiguous().to(device)
    )
    mw.global_weights[INKLING2_W.embed_norm_weight] = raw[
        INKLING2_W.embed_norm_weight
    ].to(device)
    mw.global_weights[W.final_ln_gamma] = raw[W.final_ln_gamma].to(device)
    mw.global_weights[INKLING2_MTP_W.fuse_weight] = raw[INKLING2_MTP_W.fuse_weight].to(
        device
    )
    mw.global_weights[INKLING2_MTP_W.mask_embed] = raw[INKLING2_MTP_W.mask_embed].to(
        device
    )
    mw.global_weights[INKLING2_MTP_W.markov_dflare_norm] = raw[
        INKLING2_MTP_W.markov_dflare_norm
    ].to(device)

    for i in range(num_layers):
        ld: Dict[str, torch.Tensor] = {
            INKLING2_MTP_W.dflare_norm: norm_w(H),
            W.pre_ln_gamma: norm_w(H),
            W.post_ln_gamma: norm_w(H),
            INKLING2_MTP_W.q_proj: rbf16((num_heads * head_dim, H), std=0.05),
            INKLING2_MTP_W.k_proj: rbf16((num_kv_heads * head_dim, H), std=0.05),
            INKLING2_MTP_W.v_proj: rbf16((num_kv_heads * head_dim, H), std=0.05),
            INKLING2_MTP_W.o_proj: rbf16((H, num_heads * head_dim), std=0.05),
            INKLING2_MTP_W.q_norm: norm_w(head_dim),
            INKLING2_MTP_W.k_norm: norm_w(head_dim),
            INKLING2_MTP_W.k_proj_ctx: rbf16((num_kv_heads * head_dim, H), std=0.05),
            INKLING2_MTP_W.v_proj_ctx: rbf16((num_kv_heads * head_dim, H), std=0.05),
            INKLING2_MTP_W.k_norm_ctx: norm_w(head_dim),
            INKLING2_MTP_W.gate_proj: rbf16((inter_size, H), std=0.05),
            INKLING2_MTP_W.up_proj: rbf16((inter_size, H), std=0.05),
            INKLING2_MTP_W.down_proj: rbf16((H, inter_size), std=0.05),
        }
        for k, v in ld.items():
            raw[f"layer.{i}.{k}"] = v
        lw = {
            INKLING2_MTP_W.dflare_norm: ld[INKLING2_MTP_W.dflare_norm].to(device),
            W.pre_ln_gamma: ld[W.pre_ln_gamma].to(device),
            W.post_ln_gamma: ld[W.post_ln_gamma].to(device),
            INKLING2_MTP_W.q_proj: ld[INKLING2_MTP_W.q_proj]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.k_proj: ld[INKLING2_MTP_W.k_proj]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.v_proj: ld[INKLING2_MTP_W.v_proj]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.o_proj: ld[INKLING2_MTP_W.o_proj]
            .chunk(attn_tp, dim=-1)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.q_norm: ld[INKLING2_MTP_W.q_norm].to(device),
            INKLING2_MTP_W.k_norm: ld[INKLING2_MTP_W.k_norm].to(device),
            INKLING2_MTP_W.k_proj_ctx: ld[INKLING2_MTP_W.k_proj_ctx]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.v_proj_ctx: ld[INKLING2_MTP_W.v_proj_ctx]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.k_norm_ctx: ld[INKLING2_MTP_W.k_norm_ctx].to(device),
            INKLING2_MTP_W.gate_proj: ld[INKLING2_MTP_W.gate_proj]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.up_proj: ld[INKLING2_MTP_W.up_proj]
            .chunk(attn_tp, dim=0)[tp_rank]
            .contiguous()
            .to(device),
            INKLING2_MTP_W.down_proj: ld[INKLING2_MTP_W.down_proj]
            .chunk(attn_tp, dim=-1)[tp_rank]
            .contiguous()
            .to(device),
        }
        mw.weights[i] = lw
    return mw, raw


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    r = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * r * w.float()).to(torch.bfloat16)


def _ref_mix_rmsnorm(
    targets: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    mixed = (targets.float() * alpha.float()[None, :, None]).sum(dim=1)
    r = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (mixed * r * weight.float()).to(torch.bfloat16)


def _ref_rmsnorm_neox_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    normed = _ref_rmsnorm(x, weight, eps).float()
    half = x.shape[-1] // 2
    angles = positions.float().unsqueeze(1) * inv_freq.float().unsqueeze(0)
    cos_v = angles.cos()[:, None, :]
    sin_v = angles.sin()[:, None, :]
    n0 = normed[..., :half]
    n1 = normed[..., half:]
    y0 = n0 * cos_v - n1 * sin_v
    y1 = n1 * cos_v + n0 * sin_v
    return torch.cat([y0, y1], dim=-1).to(torch.bfloat16)


def _ref_dflash_full(
    raw: Dict[str, torch.Tensor],
    mtp_cfg: Dict[str, Any],
    context_targets_by_req: List[torch.Tensor],  # list of [L_b, K, H]
    anchor_tokens: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pure PyTorch BF16 reference for Inkling-2 DFlash commit + propose."""
    num_layers, H = int(mtp_cfg["num_layers"]), int(mtp_cfg["hidden_size"])
    num_heads, num_kv_heads, head_dim = (
        int(mtp_cfg["num_attention_heads"]),
        int(mtp_cfg["num_key_value_heads"]),
        int(mtp_cfg["head_dim"]),
    )
    width, swa, local_set, eps = (
        int(mtp_cfg["block_size"]),
        int(mtp_cfg["sliding_window_size"]),
        set(
            int(i)
            for i in (
                mtp_cfg["local_layer_ids"] if "local_layer_ids" in mtp_cfg else []
            )
        ),
        float(mtp_cfg["rms_norm_eps"]),
    )
    inv_freq = 1.0 / (
        float(mtp_cfg["rope_theta"])
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
            / float(head_dim)
        )
    )
    fuse_alpha = torch.softmax(
        raw[INKLING2_MTP_W.fuse_weight].to(device=device, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    batch_size, prefix_lens, gqa = (
        len(context_targets_by_req),
        [int(t.shape[0]) for t in context_targets_by_req],
        num_heads // num_kv_heads,
    )

    # Commit context K, V per request/layer + f_rnn
    ctx_kv: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [
        [] for _ in range(batch_size)
    ]
    f_rnn_list: List[torch.Tensor] = []
    for b, tgt_b in enumerate(context_targets_by_req):
        P = int(tgt_b.shape[0])
        if P == 0:
            for _ in range(num_layers):
                ctx_kv[b].append(
                    (
                        torch.empty(
                            (0, num_kv_heads, head_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        ),
                        torch.empty(
                            (0, num_kv_heads, head_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        ),
                    )
                )
            f_rnn_list.append(torch.zeros((H,), dtype=torch.bfloat16, device=device))
            continue
        pos = torch.arange(P, dtype=torch.long, device=device)
        for i in range(num_layers):
            c_h = _ref_mix_rmsnorm(
                tgt_b,
                fuse_alpha[i],
                raw[f"layer.{i}.{INKLING2_MTP_W.dflare_norm}"].to(device),
                eps,
            )
            kc = F.linear(
                c_h, raw[f"layer.{i}.{INKLING2_MTP_W.k_proj_ctx}"].to(device)
            ).view(P, num_kv_heads, head_dim)
            vc = F.linear(
                c_h, raw[f"layer.{i}.{INKLING2_MTP_W.v_proj_ctx}"].to(device)
            ).view(P, num_kv_heads, head_dim)
            kc = _ref_rmsnorm_neox_rope(
                kc,
                raw[f"layer.{i}.{INKLING2_MTP_W.k_norm_ctx}"].to(device),
                inv_freq,
                pos,
                eps,
            )
            ctx_kv[b].append((kc, vc))
        fr = _ref_mix_rmsnorm(
            tgt_b[-1:],
            fuse_alpha[num_layers],
            raw[INKLING2_MTP_W.markov_dflare_norm].to(device),
            eps,
        ).squeeze(0)
        f_rnn_list.append(fr)

    f_rnn_ref = torch.stack(f_rnn_list, dim=0)

    # Query block embeddings
    emb_w = raw[W.embedding].to(device)
    emb_norm_w = raw[INKLING2_W.embed_norm_weight].to(device)
    mask_emb = raw[INKLING2_MTP_W.mask_embed].to(device)
    anchor_t = torch.tensor(anchor_tokens, dtype=torch.long, device=device)
    anchor_emb = _ref_rmsnorm(F.embedding(anchor_t, emb_w), emb_norm_w, eps)

    x = mask_emb.view(1, 1, H).expand(batch_size, width, H).clone()
    x[:, 0, :] = anchor_emb

    for i in range(num_layers):
        res = x
        h_in = _ref_rmsnorm(x, raw[f"layer.{i}.{W.pre_ln_gamma}"].to(device), eps)
        q = F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.q_proj}"].to(device)).view(
            batch_size, width, num_heads, head_dim
        )
        kq = F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.k_proj}"].to(device)).view(
            batch_size, width, num_kv_heads, head_dim
        )
        vq = F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.v_proj}"].to(device)).view(
            batch_size, width, num_kv_heads, head_dim
        )
        q_pos = (
            torch.tensor(prefix_lens, dtype=torch.long, device=device).unsqueeze(1)
            + torch.arange(width, dtype=torch.long, device=device).unsqueeze(0)
        ).reshape(-1)
        q = _ref_rmsnorm_neox_rope(
            q.view(batch_size * width, num_heads, head_dim),
            raw[f"layer.{i}.{INKLING2_MTP_W.q_norm}"].to(device),
            inv_freq,
            q_pos,
            eps,
        ).view(batch_size, width, num_heads, head_dim)
        kq = _ref_rmsnorm_neox_rope(
            kq.view(batch_size * width, num_kv_heads, head_dim),
            raw[f"layer.{i}.{INKLING2_MTP_W.k_norm}"].to(device),
            inv_freq,
            q_pos,
            eps,
        ).view(batch_size, width, num_kv_heads, head_dim)

        attn_outs = []
        is_loc = i in local_set
        for b in range(batch_size):
            P = prefix_lens[b]
            start = max(0, P - (swa + 1)) if is_loc else 0
            kc_full, vc_full = ctx_kv[b][i]
            k_all = torch.cat([kc_full[start:P], kq[b]], dim=0)  # [L_kv, H_kv, D]
            v_all = torch.cat([vc_full[start:P], vq[b]], dim=0)
            k_all = k_all.repeat_interleave(gqa, dim=1)  # [L_kv, H_q, D]
            v_all = v_all.repeat_interleave(gqa, dim=1)
            scores = torch.einsum(
                "whd,khd->hwk", q[b].float(), k_all.float()
            ) / math.sqrt(float(head_dim))
            probs = torch.softmax(scores, dim=-1)
            out_b = torch.einsum("hwk,khd->whd", probs, v_all.float()).to(
                torch.bfloat16
            )
            attn_outs.append(out_b.reshape(width, num_heads * head_dim))
        attn_cat = torch.stack(attn_outs, dim=0)
        o_out = F.linear(attn_cat, raw[f"layer.{i}.{INKLING2_MTP_W.o_proj}"].to(device))
        h_mid = res + o_out
        mlp_in = _ref_rmsnorm(
            h_mid, raw[f"layer.{i}.{W.post_ln_gamma}"].to(device), eps
        )
        gate = F.linear(mlp_in, raw[f"layer.{i}.{INKLING2_MTP_W.gate_proj}"].to(device))
        up = F.linear(mlp_in, raw[f"layer.{i}.{INKLING2_MTP_W.up_proj}"].to(device))
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        x = h_mid + F.linear(
            act, raw[f"layer.{i}.{INKLING2_MTP_W.down_proj}"].to(device)
        )

    final_h = _ref_rmsnorm(x, raw[W.final_ln_gamma].to(device), eps).reshape(-1, H)
    return final_h, f_rnn_ref


def _build_zigzag_plan(
    lengths: List[int], cp_size: int
) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor, int]:
    per_rank_chunks: List[List[int]] = [[] for _ in range(cp_size)]
    per_rank_global_slots: List[List[int]] = [[] for _ in range(cp_size)]
    full_mask_parts: List[torch.Tensor] = []
    offset = 0
    for L in lengths:
        chunk = ((L + 2 * cp_size - 1) // (2 * cp_size)) * 2
        pair = chunk // 2
        padded = chunk * cp_size
        mask_b = torch.zeros(padded, dtype=torch.int32)
        mask_b[:L] = 1
        full_mask_parts.append(mask_b)
        for r in range(cp_size):
            front_start = r * pair
            back_start = padded - (r + 1) * pair
            tok_idxs = list(range(front_start, front_start + pair)) + list(
                range(back_start, back_start + pair)
            )
            per_rank_chunks[r].append(chunk)
            per_rank_global_slots[r].extend([offset + idx for idx in tok_idxs])
        offset += padded

    mask = torch.cat(full_mask_parts)
    gathered_to_global: List[int] = []
    for r in range(cp_size):
        gathered_to_global.extend(per_rank_global_slots[r])
    padded_total = int(mask.numel())
    restore = torch.zeros(padded_total, dtype=torch.int32)
    for g_idx, pad_pos in enumerate(gathered_to_global):
        restore[pad_pos] = g_idx
    return per_rank_chunks, mask, restore, padded_total


def _slice_rank_zigzag(
    tensors: List[torch.Tensor], cp_size: int, cp_rank: int
) -> Tuple[torch.Tensor, List[int]]:
    chunks: List[torch.Tensor] = []
    chunk_lens: List[int] = []
    for t_b in tensors:
        L = int(t_b.shape[0])
        chunk = ((L + 2 * cp_size - 1) // (2 * cp_size)) * 2
        pair = chunk // 2
        padded = chunk * cp_size
        pad_shape = (padded,) + tuple(t_b.shape[1:])
        pad_t = torch.zeros(pad_shape, dtype=t_b.dtype, device=t_b.device)
        pad_t[:L] = t_b
        f0 = cp_rank * pair
        b0 = padded - (cp_rank + 1) * pair
        chunks.append(torch.cat([pad_t[f0 : f0 + pair], pad_t[b0 : b0 + pair]], dim=0))
        chunk_lens.append(chunk)
    return torch.cat(chunks, dim=0), chunk_lens


def _make_cp_info_for_rank(
    actual_lengths: List[int],
    prefix_lengths: List[int],
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> Tuple[PyContextParallelParams, List[int]]:
    per_rank_chunks, mask, restore, _ = _build_zigzag_plan(actual_lengths, cp_size)
    shuf_parts: List[torch.Tensor] = []
    for b in range(len(actual_lengths)):
        chunk = per_rank_chunks[cp_rank][b]
        pair = chunk // 2
        padded = chunk * cp_size
        f0 = cp_rank * pair
        b0 = padded - (cp_rank + 1) * pair
        shuf_parts.append(
            torch.cat(
                [
                    torch.arange(f0, f0 + pair, dtype=torch.int32),
                    torch.arange(b0, b0 + pair, dtype=torch.int32),
                ]
            )
        )
    info = PyContextParallelParams()
    info.prefill_cp_chunk_lengths = torch.tensor(
        per_rank_chunks[cp_rank], dtype=torch.int32
    )
    info.prefill_qkv_padding_mask_cpu = mask
    info.prefill_qkv_restore_indice_cpu = restore
    info.prefill_qkv_padding_mask = mask.to(device)
    info.prefill_qkv_restore_indice = restore.to(device)
    info.prefill_shuffle_indices = torch.cat(shuf_parts).to(device)
    info.prefill_actual_input_lengths_cpu = torch.tensor(
        actual_lengths, dtype=torch.int32
    )
    info.prefill_prefix_lengths_cpu = torch.tensor(prefix_lengths, dtype=torch.int32)
    return info, per_rank_chunks[cp_rank]


def _setup_dist_groups(
    rank: int,
    world_size: int,
    rendezvous: str,
    *,
    is_dp: bool,
) -> Any:
    from rtp_llm.models_py.distributed import collective_torch as collective

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    gloo = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
    collective._group_map.clear()
    collective._group_map[collective.Group.WORLD] = dist.group.WORLD
    collective._group_map[collective.Group.STAGE] = dist.group.WORLD
    collective._stage_gloo_group = gloo
    if is_dp:
        collective._group_map[collective.Group.DP] = dist.group.WORLD
        # Create per-rank 1-rank TP groups cleanly so Group.TP exists if ever queried
        for r in range(world_size):
            pg = dist.new_group(ranks=[r])
            if r == rank:
                collective._group_map[collective.Group.TP] = pg
        pc_ns = SimpleNamespace(
            tp_size=1,
            tp_rank=0,
            dp_size=world_size,
            dp_rank=rank,
            pp_size=1,
            world_size=world_size,
        )
    else:
        collective._group_map[collective.Group.TP] = dist.group.WORLD
        pc_ns = SimpleNamespace(
            tp_size=world_size,
            tp_rank=rank,
            dp_size=1,
            dp_rank=0,
            pp_size=1,
            world_size=world_size,
        )
    collective._parallelism_config = pc_ns
    collective._initialized = True
    return gloo


def _teardown_dist_groups() -> None:
    from rtp_llm.models_py.distributed import collective_torch as collective

    collective._group_map.clear()
    collective._stage_gloo_group = None
    collective._initialized = False
    if dist.is_initialized():
        dist.destroy_process_group()


def _cp2_mtp_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    tmpdir: str,
    full_targets_list: List[torch.Tensor],
    prefix_lens: List[int],
    anchor_tokens: List[int],
    seed: int,
) -> None:
    faulthandler.dump_traceback_later(90, repeat=False)
    try:
        gloo = _setup_dist_groups(rank, world_size, rendezvous, is_dp=False)
        device = torch.device(f"cuda:{rank}")

        mc = Inkling2LoopMtp._create_config(tmpdir)
        mc.attn_config.tokens_per_block = 16
        pc = ParallelismConfig()
        pc.world_rank = rank
        pc.world_size = world_size
        pc.local_rank = rank
        pc.local_world_size = world_size
        pc.tp_size = world_size
        pc.tp_rank = rank
        pc.ep_size = world_size
        pc.ep_rank = rank
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = False

        mw, _ = _build_synthetic_mtp_weights(mc, pc, device, seed=seed)
        model = Inkling2MtpModel(mc, pc, mw, max_generate_batch_size=8)
        cache = _MockMtpKVCache(
            num_layers=model.num_layers,
            local_kv_heads=model.num_kv_heads,
            head_dim=model.head_dim,
            hidden_size=model.hidden_size,
            num_blocks=64,
            block_size=16,
            device=device,
        )
        model.initialize(SimpleNamespace(kv_cache=cache))

        # Populate prefix blocks cleanly identically to full sequence prefix
        B = len(full_targets_list)
        block_tables: List[List[int]] = []
        next_blk = 1
        actual_lens = [
            int(t.shape[0]) - int(p) for t, p in zip(full_targets_list, prefix_lens)
        ]
        for t, p in zip(full_targets_list, prefix_lens):
            total_l = int(t.shape[0])
            n_blks = (total_l + 8 + 15) // 16 + 1
            bt = list(range(next_blk, next_blk + n_blks))
            next_blk += n_blks
            block_tables.append(bt)

        # If any request has prefix > 0, seed its prefix blocks deterministically first
        prefix_tails = [t[:p] for t, p in zip(full_targets_list, prefix_lens) if p > 0]
        if prefix_tails:
            pref_bt = [bt for bt, p in zip(block_tables, prefix_lens) if p > 0]
            pref_reqs = [t[:p] for t, p in zip(full_targets_list, prefix_lens) if p > 0]
            h_pref = torch.cat(
                [x.reshape(x.shape[0], -1).to(device) for x in pref_reqs], dim=0
            )
            cu_p = [0]
            for x in pref_reqs:
                cu_p.append(cu_p[-1] + int(x.shape[0]))
            max_pbt = max(len(bt) for bt in pref_bt)
            bt_p_t = torch.tensor(
                [bt + [0] * (max_pbt - len(bt)) for bt in pref_bt],
                dtype=torch.int32,
                device=device,
            )
            attn_p = {}
            for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
                ai = PyAttentionInputs()
                ai.is_prefill = True
                ai.is_target_verify = False
                ai.cu_seqlens_device = torch.tensor(
                    cu_p, dtype=torch.int32, device=device
                )
                ai.input_lengths = torch.tensor(
                    [int(x.shape[0]) for x in pref_reqs], dtype=torch.int32
                )
                ai.prefix_lengths = torch.zeros(len(pref_reqs), dtype=torch.int32)
                ai.kv_cache_kernel_block_id_device = bt_p_t
                attn_p[tag] = ai
            mi_p = PyModelInputs()
            mi_p.input_hiddens = h_pref
            mi_p.attention_inputs = attn_p
            model.forward_commit(mi_p)

        # Now run CP prefill forward_commit for the remaining tail tokens
        tail_reqs = [t[p:] for t, p in zip(full_targets_list, prefix_lens)]
        local_chunk_t, chunk_lens = _slice_rank_zigzag(
            [x.reshape(x.shape[0], -1) for x in tail_reqs], world_size, rank
        )
        cp_info, _ = _make_cp_info_for_rank(
            actual_lens, prefix_lens, world_size, rank, device
        )
        max_bt = max(len(bt) for bt in block_tables)
        bt_t = torch.tensor(
            [bt + [0] * (max_bt - len(bt)) for bt in block_tables],
            dtype=torch.int32,
            device=device,
        )
        cu_loc = [0]
        for cl in chunk_lens:
            cu_loc.append(cu_loc[-1] + cl)
        attn_cp = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.cu_seqlens_device = torch.tensor(
                cu_loc, dtype=torch.int32, device=device
            )
            ai.input_lengths = torch.tensor(chunk_lens, dtype=torch.int32)
            ai.prefix_lengths = torch.tensor(prefix_lens, dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            ai.context_parallel_info = cp_info
            attn_cp[tag] = ai

        mi_cp = PyModelInputs()
        mi_cp.input_hiddens = local_chunk_t.to(device=device, dtype=torch.bfloat16)
        mi_cp.attention_inputs = attn_cp
        model.forward_commit(mi_cp)

        # Propose from the committed CP state on this rank
        total_lens = [int(t.shape[0]) for t in full_targets_list]
        q_ids = torch.zeros((B, model.block_size), dtype=torch.int32, device=device)
        q_ids[:, 0] = torch.tensor(anchor_tokens, dtype=torch.int32, device=device)
        attn_prop = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor(total_lens, dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_prop[tag] = ai
        mi_prop = PyModelInputs()
        mi_prop.input_ids = q_ids.reshape(-1)
        mi_prop.attention_inputs = attn_prop
        prop_out = model.forward_propose(mi_prop)
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        torch.save(
            (
                prop_out.hidden_states.detach().cpu(),
                prop_out.mtp_target_hidden_states.detach().cpu(),
            ),
            os.path.join(tmpdir, f"res_cp2_mtp_{rank}.pt"),
        )
        dist.barrier(group=gloo)
    finally:
        _teardown_dist_groups()
        faulthandler.cancel_dump_traceback_later()


def _init_dist_target_model(
    rank: int,
    world_size: int,
    rendezvous: str,
    tmpdir_target: str,
    weights_cpu_dict: Dict[str, Any],
    *,
    is_dp: bool,
    py_hw_kernel_config: Any = None,
):
    gloo = _setup_dist_groups(rank, world_size, rendezvous, is_dp=is_dp)
    device = torch.device(f"cuda:{rank}")
    mc = Inkling2Loop._create_config(tmpdir_target)
    mc.attn_config.tokens_per_block = 16
    mc.capture_aux_hidden_layer_ids = [2, 11, 12]
    pc = ParallelismConfig()
    pc.world_rank = rank
    pc.world_size = world_size
    pc.local_rank = rank
    pc.local_world_size = world_size
    pc.ep_size = world_size
    pc.ep_rank = rank
    if is_dp:
        pc.tp_size = 1
        pc.tp_rank = 0
        pc.dp_size = world_size
        pc.dp_rank = rank
    else:
        pc.tp_size = world_size
        pc.tp_rank = rank
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = False

    cfg = get_inkling2_config(mc)
    schedule = get_inkling2_logical_schedule(mc)
    n_log = int(cfg["num_logical_layers"])
    e_loc = int(mc.expert_num) // world_size
    mw = ModelWeights(n_log, str(device), torch.bfloat16)
    for k, v in weights_cpu_dict["global"].items():
        mw.global_weights[k] = v.to(device)
    moe_sharded_keys = (
        INKLING2_W.moe_w13_weight,
        INKLING2_W.moe_w13_scale,
        INKLING2_W.moe_w13_amax,
        INKLING2_W.moe_w2_weight,
        INKLING2_W.moe_w2_scale,
        INKLING2_W.moe_w2_amax,
    )
    for l_idx, lw_cpu in enumerate(weights_cpu_dict["layers"]):
        mw.weights[l_idx] = {
            k: (
                v[rank * e_loc : (rank + 1) * e_loc].contiguous().to(device)
                if k in moe_sharded_keys
                else v.to(device)
            )
            for k, v in lw_cpu.items()
        }

    model_kw = (
        {}
        if py_hw_kernel_config is None
        else {"py_hw_kernel_config": py_hw_kernel_config}
    )
    model = Inkling2Model(mc, pc, mw, max_generate_batch_size=8, **model_kw)
    cache = _MockTaggedKVCache(
        num_logical_layers=n_log,
        local_kv_heads=int(mc.attn_config.kv_head_num),
        head_dim=int(mc.attn_config.size_per_head),
        hidden_size=int(mc.hidden_size),
        num_blocks=32,
        block_size=16,
        device=device,
        local_layer_ids=set(int(x) for x in cfg["local_layer_ids"]),
        physical_idx_by_logical=[s.physical_idx for s in schedule],
    )
    model.initialize(SimpleNamespace(kv_cache=cache))
    tags = (SWA_KV_TAG, FULL_KV_TAG, SCONV_STATE_TAG)
    return gloo, device, mc, model, cache, tags


def _dp2_ep2_target_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    tmpdir_target: str,
    weights_cpu_dict: Dict[str, Any],
) -> None:
    """Test DP2+EP2 target Inkling2Model with idle DP rank (local_T == 0) + CUDA Graph."""
    faulthandler.dump_traceback_later(90, repeat=False)
    try:
        gloo, device, mc, model, cache, tags = _init_dist_target_model(
            rank, world_size, rendezvous, tmpdir_target, weights_cpu_dict, is_dp=True
        )

        # Rank 0 runs prefill + 2-token decode; Rank 1 runs 0-token idle DP batch!
        if rank == 0:
            mi_pref = _build_prefill_inputs(
                [torch.tensor([11, 22, 33, 44], dtype=torch.int32)],
                [[1]],
                [0],
                tags,
                device,
            )
            _ = model(mi_pref)

            eager_snap = cache.clone_buffers()
            mi_dec = _build_decode_inputs([55], [5], [[1]], tags, device)
            eager_out = model(mi_dec)
            eager_h = eager_out.hidden_states.clone()
            eager_aux = eager_out.mtp_target_hidden_states.clone()
            cache.restore_buffers(eager_snap)
        else:
            # Empty 0-token decode on idle DP rank 1 MUST still enter collective layers safely
            empty_attn = {}
            for tag in tags:
                ai = PyAttentionInputs()
                ai.is_prefill = False
                ai.is_target_verify = False
                ai.total_tokens = 0
                ai.kv_cache_kernel_block_id_device = torch.empty(
                    (0, 1), dtype=torch.int32, device=device
                )
                ai.kv_cache_block_id_device = ai.kv_cache_kernel_block_id_device
                ai.sequence_lengths_plus_1_device = torch.empty(
                    (0,), dtype=torch.int32, device=device
                )
                empty_attn[tag] = ai
            mi_empty = PyModelInputs()
            mi_empty.input_ids = torch.empty((0,), dtype=torch.int32, device=device)
            mi_empty.attention_inputs = empty_attn
            eager_empty_pref = model(mi_empty)
            assert eager_empty_pref.hidden_states.shape == (0, mc.hidden_size)
            eager_empty_dec = model(mi_empty)
            assert eager_empty_dec.hidden_states.shape == (0, mc.hidden_size)

        # Now test CUDA Graph capture & 4 live replays where rank 0 has batch=1..2 and rank 1 stays empty!
        if rank == 0:
            static_ids = torch.tensor([66], dtype=torch.int32, device=device)
            static_seq = torch.tensor([6], dtype=torch.int32, device=device)
            static_bt = torch.tensor([[1]], dtype=torch.int32, device=device)
            static_attn = {}
            for tag in tags:
                ai = PyAttentionInputs()
                ai.is_prefill = False
                ai.is_target_verify = False
                ai.total_tokens = 1
                ai.kv_cache_block_id_device = static_bt
                ai.kv_cache_kernel_block_id_device = static_bt
                ai.sequence_lengths_plus_1_device = static_seq
                static_attn[tag] = ai
            cap_mi = PyModelInputs()
            cap_mi.input_ids = static_ids
            cap_mi.attention_inputs = static_attn
        else:
            static_attn = {}
            for tag in tags:
                ai = PyAttentionInputs()
                ai.is_prefill = False
                ai.is_target_verify = False
                ai.total_tokens = 0
                ai.kv_cache_block_id_device = torch.empty(
                    (0, 1), dtype=torch.int32, device=device
                )
                ai.kv_cache_kernel_block_id_device = ai.kv_cache_block_id_device
                ai.sequence_lengths_plus_1_device = torch.empty(
                    (0,), dtype=torch.int32, device=device
                )
                static_attn[tag] = ai
            cap_mi = PyModelInputs()
            cap_mi.input_ids = torch.empty((0,), dtype=torch.int32, device=device)
            cap_mi.attention_inputs = static_attn

        owner = model.prepare_fmha_impl(cap_mi, is_cuda_graph=True)
        for _ in range(2):
            snap_w = cache.clone_buffers()
            _ = model(cap_mi, fmha_impl=owner)
            cache.restore_buffers(snap_w)

        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = model(cap_mi, fmha_impl=owner)
        torch.cuda.synchronize()
        dist.barrier(group=gloo)

        if rank == 0:
            cache.restore_buffers(eager_snap)
            static_ids.copy_(torch.tensor([55], dtype=torch.int32, device=device))
            static_seq.copy_(torch.tensor([5], dtype=torch.int32, device=device))
        owner.prepare_cuda_graph(static_attn)
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=gloo)

        if rank == 0:
            diff_h = (g_out.hidden_states - eager_h).abs().max().item()
            diff_a = (g_out.mtp_target_hidden_states - eager_aux).abs().max().item()
            torch.save(
                (eager_h.cpu(), eager_aux.cpu(), diff_h, diff_a),
                os.path.join(tmpdir_target, f"res_dp2_{rank}.pt"),
            )
        else:
            torch.save(
                (None, None, 0.0, 0.0),
                os.path.join(tmpdir_target, f"res_dp2_{rank}.pt"),
            )
        dist.barrier(group=gloo)
        graph.reset()
        del graph
    finally:
        _teardown_dist_groups()
        faulthandler.cancel_dump_traceback_later()


def _dp2_ep2_asym_graph_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    tmpdir_target: str,
    weights_cpu_dict: Dict[str, Any],
) -> None:
    """Verify DP2+EP2 simultaneous asymmetric CUDA Graph replays (rank 0 bs=4, rank 1 bs=1)."""
    faulthandler.dump_traceback_later(90, repeat=False)
    try:
        gloo, device, _mc, model, cache, tags = _init_dist_target_model(
            rank,
            world_size,
            rendezvous,
            tmpdir_target,
            weights_cpu_dict,
            is_dp=True,
            py_hw_kernel_config=SimpleNamespace(decode_capture_batch_sizes=[1, 4]),
        )

        # Prefill distinct sequences on each DP rank.
        seqs = (
            [torch.tensor([11 + i, 21 + i], dtype=torch.int32) for i in range(4)]
            if rank == 0
            else [torch.tensor([31, 41], dtype=torch.int32)]
        )
        bts = [[1 + i] for i in range(len(seqs))]
        _ = model(_build_prefill_inputs(seqs, bts, [0] * len(seqs), tags, device))
        snap_base = cache.clone_buffers()

        # Capture bs=4 and bs=1 in descending order (matches C++ CudaGraphRunner::captureDecode).
        graphs = {}
        outs = {}
        static_bufs = {}
        for bs in (4, 1):
            static_ids = torch.full((bs,), 7 + rank, dtype=torch.int32, device=device)
            static_seq = torch.full((bs,), 3, dtype=torch.int32, device=device)
            static_bt = torch.tensor(
                [[(i % len(seqs)) + 1] for i in range(bs)],
                dtype=torch.int32,
                device=device,
            )
            static_attn = {}
            for tag in tags:
                ai = PyAttentionInputs()
                ai.is_prefill = False
                ai.is_target_verify = False
                ai.total_tokens = bs
                ai.kv_cache_block_id_device = static_bt
                ai.kv_cache_kernel_block_id_device = static_bt
                ai.sequence_lengths_plus_1_device = static_seq
                static_attn[tag] = ai
            mi = PyModelInputs()
            mi.input_ids = static_ids
            mi.attention_inputs = static_attn
            owner = model.prepare_fmha_impl(mi, is_cuda_graph=True)
            _ = model(mi, fmha_impl=owner)
            cache.restore_buffers(snap_base)
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                go = model(mi, fmha_impl=owner)
            torch.cuda.synchronize()
            cache.restore_buffers(snap_base)
            graphs[bs] = (g, owner, static_attn)
            outs[bs] = go
            static_bufs[bs] = (static_ids, static_seq, static_bt)

        # Asymmetric replay: Rank 0 replays bs=4 WHILE Rank 1 replays bs=1!
        live_bs = 4 if rank == 0 else 1
        ids_list = [50 + i for i in range(live_bs)] if rank == 0 else [77]
        seq_list = [3] * live_bs
        bt_list = [[1 + i] for i in range(live_bs)]

        cache.restore_buffers(snap_base)
        eager_out = model(
            _build_decode_inputs(ids_list, seq_list, bt_list, tags, device)
        )
        eager_h = eager_out.hidden_states.clone()

        cache.restore_buffers(snap_base)
        s_ids, s_seq, s_bt = static_bufs[live_bs]
        s_ids.copy_(torch.tensor(ids_list, dtype=torch.int32, device=device))
        s_seq.copy_(torch.tensor(seq_list, dtype=torch.int32, device=device))
        s_bt.copy_(torch.tensor(bt_list, dtype=torch.int32, device=device))
        g_live, o_live, a_live = graphs[live_bs]
        o_live.prepare_cuda_graph(a_live)
        dist.barrier(group=gloo)
        g_live.replay()
        torch.cuda.synchronize()
        diff_h = (outs[live_bs].hidden_states - eager_h).abs().max().item()
        torch.save(diff_h, os.path.join(tmpdir_target, f"res_asym_{rank}.pt"))

        dist.barrier(group=gloo)
        for g, _, _ in graphs.values():
            g.reset()
        del graphs
    finally:
        _teardown_dist_groups()
        faulthandler.cancel_dump_traceback_later()


def _cp2_ep2_target_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    tmpdir_target: str,
    weights_cpu_dict: Dict[str, Any],
    toks_cpu: torch.Tensor,
) -> None:
    """Test CP2+EP2 target Inkling2Model prefill + TP2 SConv target tx rollback."""
    faulthandler.dump_traceback_later(90, repeat=False)
    try:
        gloo, device, _mc, model, cache, tags = _init_dist_target_model(
            rank, world_size, rendezvous, tmpdir_target, weights_cpu_dict, is_dp=False
        )

        # CP2 prefill (fast NVFP4/MXFP8 + matched reference-MoE exactness check)
        init_cp_snap = cache.clone_buffers()
        L = int(toks_cpu.numel())
        tok_loc, chunk_lens = _slice_rank_zigzag([toks_cpu], world_size, rank)
        cp_info, _ = _make_cp_info_for_rank([L], [0], world_size, rank, device)
        bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=device)
        cu_loc = torch.tensor([0, chunk_lens[0]], dtype=torch.int32, device=device)
        attn_cp = {}
        for tag in tags:
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.total_tokens = int(tok_loc.numel())
            ai.cu_seqlens_device = cu_loc
            ai.input_lengths = torch.tensor(chunk_lens, dtype=torch.int32)
            ai.prefix_lengths = torch.zeros(1, dtype=torch.int32)
            ai.kv_cache_block_id_device = bt
            ai.kv_cache_kernel_block_id_device = bt
            ai.context_parallel_info = cp_info
            attn_cp[tag] = ai
        mi_cp = PyModelInputs()
        mi_cp.input_ids = tok_loc.to(device=device, dtype=torch.int32)
        mi_cp.attention_inputs = attn_cp
        cp_out = model(mi_cp)

        cache.restore_buffers(init_cp_snap)
        saved_backends = [l.mlp._backend for l in model.layers]
        for l in model.layers:
            l.mlp._backend = "reference"
        cp_ref_out = model(mi_cp)
        for l, b in zip(model.layers, saved_backends):
            l.mlp._backend = b

        # Also check speculative SConv target transaction prepare -> commit(True) -> rollback(False)
        assert model.requires_speculative_target_commit()
        pre_tx_snap = cache.clone_buffers()
        # Switch PC back to attn_tp=1 decode-verify geometry cleanly just for TX check
        mi_ver = _build_decode_inputs(
            [101, 102, 103, 104],
            [L + 4],
            [[1, 2, 3, 4]],
            tags,
            device,
            is_target_verify=True,
            verify_prefix_lens=[L],
            verify_q_lens=[4],
        )
        _ = model(mi_ver)
        acc = torch.tensor([2], dtype=torch.int32, device=device)
        assert model.prepare_speculative_target_commit(acc) == ""
        assert model.finish_speculative_target_commit(True) == ""
        assert model.finish_speculative_target_commit(False) == ""  # rollback!
        max_rollback_err = max(
            (v - pre_tx_snap[k]).abs().max().item()
            for k, v in cache.clone_buffers().items()
            if k[1] == SCONV_STATE_TAG
        )
        model._speculative_commit_enabled = False

        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        torch.save(
            (
                cp_out.hidden_states.detach().cpu(),
                cp_out.mtp_target_hidden_states.detach().cpu(),
                cp_ref_out.hidden_states.detach().cpu(),
                cp_ref_out.mtp_target_hidden_states.detach().cpu(),
                cp_info.prefill_shuffle_indices.cpu(),
                cp_info.prefill_qkv_padding_mask_cpu,
                max_rollback_err,
            ),
            os.path.join(tmpdir_target, f"res_cp2_tgt_{rank}.pt"),
        )
        dist.barrier(group=gloo)
    finally:
        _teardown_dist_groups()
        faulthandler.cancel_dump_traceback_later()


@unittest.skipUnless(
    torch.cuda.is_available(), "Inkling-2 MTP tests require CUDA Blackwell"
)
class TestInkling2MtpRegistrationAndConfig(unittest.TestCase):
    def test_registration_and_cuda_graph_support(self) -> None:
        self.assertTrue(Inkling2.support_cuda_graph(Inkling2.__new__(Inkling2)))
        self.assertTrue(
            Inkling2Mtp.support_cuda_graph(Inkling2Mtp.__new__(Inkling2Mtp))
        )
        self.assertTrue(
            Inkling2LoopMtp.support_cuda_graph(Inkling2LoopMtp.__new__(Inkling2LoopMtp))
        )
        self.assertIs(ModelFactory.get_model_cls("inkling2_mtp"), Inkling2Mtp)
        self.assertIs(ModelFactory.get_model_cls("inkling2_loop_mtp"), Inkling2LoopMtp)

    def test_clamp_target_ids_and_kv_spec_descs(self) -> None:
        self.assertEqual(
            _clamp_target_layer_ids_for_validation([5, 23, 41, 48], 48),
            [5, 23, 41, 47],
        )
        with self.assertRaises(ValueError):
            _clamp_target_layer_ids_for_validation([5, 47, 48], 48)

        descs = build_inkling2_mtp_kv_cache_spec_descs(
            num_layers=3, hidden_size=2304, tokens_per_block=64
        )
        self.assertEqual(len(descs), 3)
        for layer_descs in descs:
            self.assertEqual(len(layer_descs), 2)
            self.assertEqual(layer_descs[0].tag, FULL_KV_TAG)
            self.assertTrue(layer_descs[0].reuse.enable_prefix_reuse)
            self.assertEqual(layer_descs[1].tag, SCONV_STATE_TAG)
            self.assertEqual(layer_descs[1].cache_type, KVCacheSpecType.OPAQUE_STATE)
            self.assertEqual(layer_descs[1].explicit_entry_count, 64)
            self.assertEqual(layer_descs[1].entry_elems, 2304)
            self.assertTrue(layer_descs[1].reuse.enable_prefix_reuse)

    def test_weight_info_and_real_mini_checkpoint_loading(self) -> None:
        from safetensors.torch import load_file, save_file

        cfg_dict = _make_synthetic_mtp_config_dict(is_loop=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_dict, f)
            mc = Inkling2LoopMtp._create_config(tmpdir)
            mtp_cfg = get_inkling2_mtp_config(mc)
            self.assertEqual(mtp_cfg["num_layers"], 3)
            self.assertEqual(mtp_cfg["raw_target_layer_ids"], [2, 11, 23, 30])
            self.assertEqual(mc.dspark_target_layer_ids, [2, 11, 23, 29])
            self.assertEqual(mc.dspark_markov_rank, 64)
            self.assertFalse(mc.dspark_sample_from_anchor)

            pc = ParallelismConfig()
            mw, raw = _build_synthetic_mtp_weights(mc, pc, torch.device("cuda:0"))
            # Save a real mtp.safetensors and validate Inkling2MtpWeightInfo descriptors
            st: Dict[str, torch.Tensor] = {
                "fuse_weight": raw[INKLING2_MTP_W.fuse_weight],
                "mask_embed": raw[INKLING2_MTP_W.mask_embed],
                "norm.weight": raw[W.final_ln_gamma],
                "markov_head.dflare_norm.weight": raw[
                    INKLING2_MTP_W.markov_dflare_norm
                ],
                "markov_head.markov_w1.weight": raw[W.dspark_markov_w1],
                "markov_head.rnn_proj.weight": raw[W.dspark_rnn_proj_w],
                "markov_head.rnn_proj.bias": raw[W.dspark_rnn_proj_b],
                "markov_head.hidden_out.weight": raw[W.dspark_hidden_out_w],
                "markov_head.hidden_out.bias": raw[W.dspark_hidden_out_b],
                "model.llm.embed.weight": raw[W.embedding],
                "model.llm.embed_norm.weight": raw[INKLING2_W.embed_norm_weight],
                "model.llm.unembed.weight": raw[W.lm_head],
            }
            for i in range(3):
                for w_key, ckpt_suffix in (
                    (INKLING2_MTP_W.dflare_norm, f"layers.{i}.dflare_norm.weight"),
                    (W.pre_ln_gamma, f"layers.{i}.input_layernorm.weight"),
                    (W.post_ln_gamma, f"layers.{i}.post_attention_layernorm.weight"),
                    (INKLING2_MTP_W.q_proj, f"layers.{i}.self_attn.q_proj.weight"),
                    (INKLING2_MTP_W.k_proj, f"layers.{i}.self_attn.k_proj.weight"),
                    (INKLING2_MTP_W.v_proj, f"layers.{i}.self_attn.v_proj.weight"),
                    (INKLING2_MTP_W.o_proj, f"layers.{i}.self_attn.o_proj.weight"),
                    (INKLING2_MTP_W.q_norm, f"layers.{i}.self_attn.q_norm.weight"),
                    (INKLING2_MTP_W.k_norm, f"layers.{i}.self_attn.k_norm.weight"),
                    (
                        INKLING2_MTP_W.k_proj_ctx,
                        f"layers.{i}.self_attn.k_proj_ctx.weight",
                    ),
                    (
                        INKLING2_MTP_W.v_proj_ctx,
                        f"layers.{i}.self_attn.v_proj_ctx.weight",
                    ),
                    (
                        INKLING2_MTP_W.k_norm_ctx,
                        f"layers.{i}.self_attn.k_norm_ctx.weight",
                    ),
                    (INKLING2_MTP_W.gate_proj, f"layers.{i}.mlp.gate_proj.weight"),
                    (INKLING2_MTP_W.up_proj, f"layers.{i}.mlp.up_proj.weight"),
                    (INKLING2_MTP_W.down_proj, f"layers.{i}.mlp.down_proj.weight"),
                ):
                    st[ckpt_suffix] = raw[f"layer.{i}.{w_key}"]
            save_file(st, os.path.join(tmpdir, "mtp.safetensors"))

            wi = Inkling2MtpWeightInfo(mc, pc, HWKernelConfig(), None).get_weight_info()
            global_names = {w.name for w in wi.weights}
            self.assertIn(W.dspark_rnn_proj_w, global_names)
            self.assertIn(W.dspark_hidden_out_w, global_names)
            self.assertIn(INKLING2_MTP_W.fuse_weight, global_names)
            dyn = Inkling2MtpWeightInfo(
                mc, pc, HWKernelConfig(), None
            ).create_dynamic_weights()
            softcap_w = [d for d in dyn if d.name == W.dspark_logit_softcap][
                0
            ].process_fun({})
            self.assertEqual(softcap_w.tolist(), [30.0, 500.0])

            model = Inkling2MtpModel(mc, pc, mw, max_generate_batch_size=8)
            self.assertEqual(model.cuda_graph_input_hidden_size(), 4 * 256)
            self.assertTrue(
                torch.allclose(
                    model.fuse_alpha.float().sum(dim=-1),
                    torch.ones(4, device="cuda:0"),
                    atol=1e-2,
                )
            )

        if os.path.isdir(_MINI_CKPT_PATH):
            mc_real = Inkling2LoopMtp._create_config(_MINI_CKPT_PATH)
            self.assertEqual(mc_real.num_layers, 3)
            self.assertEqual(mc_real.hidden_size, 2304)
            self.assertEqual(mc_real.dspark_target_layer_ids, [5, 23, 41, 47])
            self.assertEqual(
                get_inkling2_mtp_config(mc_real)["raw_target_layer_ids"],
                [5, 23, 41, 48],
            )
            mtp_st = load_file(
                os.path.join(_MINI_CKPT_PATH, "mtp.safetensors"), device="cpu"
            )
            self.assertIn("markov_head.rnn_proj.weight", mtp_st)
            self.assertEqual(tuple(mtp_st["fuse_weight"].shape), (4, 4))
        if os.path.isdir(_SMALL_CKPT_PATH):
            mc_small = Inkling2Mtp._create_config(_SMALL_CKPT_PATH)
            self.assertEqual(mc_small.num_layers, 5)
            self.assertEqual(mc_small.hidden_size, 4608)
            self.assertEqual(
                mc_small.dspark_target_layer_ids, [5, 11, 17, 23, 29, 35, 41, 47]
            )


@unittest.skipUnless(
    torch.cuda.is_available(), "Inkling-2 MTP kernels require CUDA Blackwell"
)
class TestInkling2MtpKernels(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.manual_seed(7)

    def test_mix_rmsnorm_and_neox_rope_parity(self) -> None:
        targets = torch.randn((257, 4, 2304), dtype=torch.bfloat16, device=self.device)
        alpha = torch.softmax(
            torch.randn((4,), dtype=torch.float32, device=self.device), dim=0
        ).to(torch.bfloat16)
        weight = (
            0.5 + torch.rand((2304,), dtype=torch.bfloat16, device=self.device)
        ).contiguous()
        out = mix_rmsnorm(targets, alpha, weight, eps=1e-6)
        ref = _ref_mix_rmsnorm(targets, alpha, weight, eps=1e-6)
        max_abs = (out - ref).abs().max().item()
        cos = _cos_sim(out, ref)
        self.assertLessEqual(max_abs, 3.2e-2)
        self.assertGreater(cos, 0.99999)

        x = torch.randn((131, 24, 128), dtype=torch.bfloat16, device=self.device)
        rw = (
            0.5 + torch.rand((128,), dtype=torch.bfloat16, device=self.device)
        ).contiguous()
        inv_freq = 1.0 / (
            1e6
            ** (
                torch.arange(0, 128, 2, dtype=torch.float32, device=self.device) / 128.0
            )
        )
        pos = torch.arange(1020, 1020 + 131, dtype=torch.int32, device=self.device)
        r_out = rmsnorm_neox_rope(x, rw, inv_freq, pos, eps=1e-6, inplace=False)
        r_ref = _ref_rmsnorm_neox_rope(x, rw, inv_freq, pos, eps=1e-6)
        self.assertLessEqual((r_out - r_ref).abs().max().item(), 3.2e-2)
        self.assertGreater(_cos_sim(r_out, r_ref), 0.99999)

    def test_dflash_block_paged_attn_global_and_local_swa_parity(self) -> None:
        B, width, H_q, H_kv, D, tok_blk = 4, 8, 24, 8, 128, 64
        swa = 1024
        prefixes = [0, 17, 1025, 1536]
        kv_base = (
            torch.randn(
                (120, 2, H_kv, tok_blk, D), dtype=torch.bfloat16, device=self.device
            )
            * 0.25
        )
        bt = torch.full((B, 28), -1, dtype=torch.int32, device=self.device)
        blk_ptr = 0
        for b, p in enumerate(prefixes):
            n_b = max(1, (p + tok_blk - 1) // tok_blk)
            bt[b, :n_b] = torch.arange(
                blk_ptr, blk_ptr + n_b, dtype=torch.int32, device=self.device
            )
            blk_ptr += n_b
        pref_t = torch.tensor(prefixes, dtype=torch.int32, device=self.device)
        q = (
            torch.randn((B, width, H_q, D), dtype=torch.bfloat16, device=self.device)
            * 0.5
        )
        kq = (
            torch.randn((B, width, H_kv, D), dtype=torch.bfloat16, device=self.device)
            * 0.5
        )
        vq = (
            torch.randn((B, width, H_kv, D), dtype=torch.bfloat16, device=self.device)
            * 0.5
        )

        gqa = H_q // H_kv
        for is_local in (False, True):
            out = dflash_block_paged_attn(
                q,
                kq,
                vq,
                kv_base,
                bt,
                pref_t,
                sliding_window_size=swa,
                is_local=is_local,
            )
            refs = []
            for b, p in enumerate(prefixes):
                start = max(0, p - (swa + 1)) if is_local else 0
                ks, vs = [], []
                for pos in range(start, p):
                    pb = int(bt[b, pos // tok_blk].item())
                    bo = pos % tok_blk
                    ks.append(kv_base[pb, 0, :, bo, :])
                    vs.append(kv_base[pb, 1, :, bo, :])
                if ks:
                    k_ctx = torch.stack(ks, dim=0)
                    v_ctx = torch.stack(vs, dim=0)
                    k_all = torch.cat([k_ctx, kq[b]], dim=0)
                    v_all = torch.cat([v_ctx, vq[b]], dim=0)
                else:
                    k_all = kq[b]
                    v_all = vq[b]
                k_all = k_all.repeat_interleave(gqa, dim=1)
                v_all = v_all.repeat_interleave(gqa, dim=1)
                sc = torch.einsum(
                    "whd,khd->hwk", q[b].float(), k_all.float()
                ) / math.sqrt(float(D))
                pr = torch.softmax(sc, dim=-1)
                refs.append(
                    torch.einsum("hwk,khd->whd", pr, v_all.float()).to(torch.bfloat16)
                )
            ref = torch.stack(refs, dim=0)
            max_abs = (out - ref).abs().max().item()
            cos = _cos_sim(out, ref)
            self.assertLessEqual(
                max_abs, 2e-2, f"is_local={is_local} max_abs={max_abs}"
            )
            self.assertGreater(cos, 0.9999, f"is_local={is_local} cos={cos}")

    def test_scatter_gather_f_rnn_zero_and_multiblock(self) -> None:
        tok_blk, H = 64, 256
        base = torch.zeros((8, tok_blk, H), dtype=torch.bfloat16, device=self.device)
        bt = torch.tensor(
            [[2, 5, 7], [1, 4, -1]], dtype=torch.int32, device=self.device
        )
        # Write 130 tokens for req 0, 70 for req 1
        src = torch.randn((200, H), dtype=torch.bfloat16, device=self.device)
        req_ids = torch.cat(
            [
                torch.zeros(130, dtype=torch.int64, device=self.device),
                torch.ones(70, dtype=torch.int64, device=self.device),
            ]
        )
        pos = torch.cat(
            [
                torch.arange(130, dtype=torch.int64, device=self.device),
                torch.arange(70, dtype=torch.int64, device=self.device),
            ]
        )
        scatter_f_rnn(src, base, bt, req_ids, pos, tok_blk)
        g = gather_f_rnn(
            base,
            bt,
            torch.tensor([130, 0], dtype=torch.int32, device=self.device),
            H,
            tok_blk,
        )
        self.assertEqual((g[0] - src[129]).abs().max().item(), 0.0)
        self.assertEqual(g[1].abs().max().item(), 0.0)


@unittest.skipUnless(
    torch.cuda.is_available(), "Inkling-2 MTP model tests require CUDA Blackwell"
)
class TestInkling2MtpModelE2EAndCudaGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        self.cfg_dict = _make_synthetic_mtp_config_dict(is_loop=True)
        self.tmpdir = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmpdir.name, "config.json"), "w") as f:
            json.dump(self.cfg_dict, f)
        self.mc = Inkling2LoopMtp._create_config(self.tmpdir.name)
        self.mc.attn_config.tokens_per_block = 16
        self.pc = ParallelismConfig()
        self.mw, self.raw = _build_synthetic_mtp_weights(self.mc, self.pc, self.device)
        self.model = Inkling2MtpModel(
            self.mc, self.pc, self.mw, max_generate_batch_size=8
        )
        self.cache = _MockMtpKVCache(
            num_layers=self.model.num_layers,
            local_kv_heads=self.model.num_kv_heads,
            head_dim=self.model.head_dim,
            hidden_size=self.model.hidden_size,
            num_blocks=64,
            block_size=16,
            device=self.device,
        )
        self.model.initialize(SimpleNamespace(kv_cache=self.cache))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_prefill_verify_overwrite_and_prefix_reuse_parity(self) -> None:
        mtp_cfg = get_inkling2_mtp_config(self.mc)
        H = self.model.hidden_size
        K = self.model.num_context_features
        g = torch.Generator(device="cpu").manual_seed(99)
        ctx0 = (torch.randn((19, K, H), generator=g) * 0.2).to(torch.bfloat16)
        ctx1 = (torch.randn((37, K, H), generator=g) * 0.2).to(torch.bfloat16)
        anchors = [17, 42]
        bt_list = [[1, 2, 3, 4], [5, 6, 7, 8, 9]]
        bt_t = torch.tensor(
            [bt_list[0] + [0], bt_list[1]], dtype=torch.int32, device=self.device
        )

        # Cold full prefill commit
        attn_pref = {}
        cu = torch.tensor([0, 19, 56], dtype=torch.int32, device=self.device)
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.cu_seqlens_device = cu
            ai.input_lengths = torch.tensor([19, 37], dtype=torch.int32)
            ai.prefix_lengths = torch.tensor([0, 0], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_pref[tag] = ai
        mi_pref = PyModelInputs()
        mi_pref.input_hiddens = (
            torch.cat([ctx0, ctx1], dim=0).reshape(-1, K * H).to(self.device)
        )
        mi_pref.attention_inputs = attn_pref
        self.model.forward_commit(mi_pref)

        # First propose
        q_ids = torch.zeros((2, 8), dtype=torch.int32, device=self.device)
        q_ids[:, 0] = torch.tensor(anchors, dtype=torch.int32, device=self.device)
        attn_p0 = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor([19, 37], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_p0[tag] = ai
        mi_p0 = PyModelInputs()
        mi_p0.input_ids = q_ids.reshape(-1)
        mi_p0.attention_inputs = attn_p0
        out0 = self.model.forward_propose(mi_p0)

        ref_h0, ref_fr0 = _ref_dflash_full(
            self.raw,
            mtp_cfg,
            [ctx0.to(self.device), ctx1.to(self.device)],
            anchors,
            self.device,
        )
        self.assertLessEqual((out0.hidden_states - ref_h0).abs().max().item(), 5.5e-2)
        self.assertGreater(_cos_sim(out0.hidden_states, ref_h0), 0.9999)
        fr0 = out0.mtp_target_hidden_states.view(2, 8, H)
        for s in range(8):
            self.assertLessEqual((fr0[:, s] - ref_fr0).abs().max().item(), 3.2e-2)

        # Simulate target verify commit of 8 rows/req starting at [19, 37] where only
        # accept_len=[3, 5] were kept; then next round proposes at [22, 42] and verifies again!
        ver0 = (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16)
        ver1 = (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16)
        attn_ver = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor([19, 37], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_ver[tag] = ai
        mi_ver = PyModelInputs()
        mi_ver.input_hiddens = (
            torch.cat([ver0, ver1], dim=0).reshape(-1, K * H).to(self.device)
        )
        mi_ver.attention_inputs = attn_ver
        self.model.forward_commit(mi_ver)

        # Next commit starting at [22, 42] overwrites rejected tail cleanly
        ver0_b = (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16)
        ver1_b = (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16)
        attn_ver_b = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor([22, 42], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_ver_b[tag] = ai
        mi_ver_b = PyModelInputs()
        mi_ver_b.input_hiddens = (
            torch.cat([ver0_b, ver1_b], dim=0).reshape(-1, K * H).to(self.device)
        )
        mi_ver_b.attention_inputs = attn_ver_b
        self.model.forward_commit(mi_ver_b)

        anchors2 = [101, 202]
        q_ids[:, 0] = torch.tensor(anchors2, dtype=torch.int32, device=self.device)
        attn_p1 = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor([25, 46], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            attn_p1[tag] = ai
        mi_p1 = PyModelInputs()
        mi_p1.input_ids = q_ids.reshape(-1)
        mi_p1.attention_inputs = attn_p1
        out1 = self.model.forward_propose(mi_p1)

        eff0 = torch.cat([ctx0, ver0[:3], ver0_b[:3]], dim=0).to(self.device)
        eff1 = torch.cat([ctx1, ver1[:5], ver1_b[:4]], dim=0).to(self.device)
        ref_h1, ref_fr1 = _ref_dflash_full(
            self.raw, mtp_cfg, [eff0, eff1], anchors2, self.device
        )
        self.assertLessEqual((out1.hidden_states - ref_h1).abs().max().item(), 5.5e-2)
        self.assertGreater(_cos_sim(out1.hidden_states, ref_h1), 0.9999)

        # Prefix cache reuse test: commit [0..32] then tail [32..44] with prefix=32
        cold_ctx = (
            (torch.randn((44, K, H), generator=g) * 0.2)
            .to(torch.bfloat16)
            .to(self.device)
        )
        bt_reuse = torch.tensor(
            [[10, 11, 12, 13]], dtype=torch.int32, device=self.device
        )
        attn_c0 = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_reuse
            attn_c0[tag] = ai
        mi_c0 = PyModelInputs()
        mi_c0.input_hiddens = cold_ctx[:32].reshape(32, K * H)
        mi_c0.attention_inputs = attn_c0
        self.model.forward_commit(mi_c0)

        attn_c1 = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.prefix_lengths = torch.tensor([32], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_reuse
            attn_c1[tag] = ai
        mi_c1 = PyModelInputs()
        mi_c1.input_hiddens = cold_ctx[32:].reshape(12, K * H)
        mi_c1.attention_inputs = attn_c1
        self.model.forward_commit(mi_c1)

        q_r = torch.zeros((1, 8), dtype=torch.int32, device=self.device)
        q_r[:, 0] = 77
        attn_pr = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.prefix_lengths = torch.tensor([44], dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_reuse
            attn_pr[tag] = ai
        mi_pr = PyModelInputs()
        mi_pr.input_ids = q_r.reshape(-1)
        mi_pr.attention_inputs = attn_pr
        warm_out = self.model.forward_propose(mi_pr)
        ref_hr, _ = _ref_dflash_full(self.raw, mtp_cfg, [cold_ctx], [77], self.device)
        self.assertLessEqual(
            (warm_out.hidden_states - ref_hr).abs().max().item(), 5.5e-2
        )
        self.assertGreater(_cos_sim(warm_out.hidden_states, ref_hr), 0.9999)

    def test_cuda_graph_capture_and_10_replays_commit_and_propose(self) -> None:
        B, width, H, K = 2, 8, self.model.hidden_size, self.model.num_context_features
        static_h = torch.randn(
            (B * width, K * H), dtype=torch.bfloat16, device=self.device
        )
        static_ids = torch.zeros((B * width,), dtype=torch.int32, device=self.device)
        static_pref = torch.tensor([16, 20], dtype=torch.int32, device=self.device)
        static_bt = torch.tensor(
            [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=self.device
        )
        static_attn = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = True
            ai.is_cuda_graph = True
            ai.prefix_lengths = static_pref
            ai.kv_cache_kernel_block_id_device = static_bt
            static_attn[tag] = ai
        mi_commit = PyModelInputs()
        mi_commit.input_hiddens = static_h
        mi_commit.attention_inputs = static_attn

        mi_prop = PyModelInputs()
        mi_prop.input_ids = static_ids
        mi_prop.attention_inputs = static_attn

        owner = self.model.prepare_fmha_impl(mi_prop, is_cuda_graph=True)
        self.assertIsInstance(owner, Inkling2GraphOwner)
        owner.prepare_cuda_graph(static_attn)
        with self.assertRaises(RuntimeError):
            owner.prepare_cuda_graph({FULL_KV_TAG: static_attn[FULL_KV_TAG]})

        # Warmup outside graph
        snap0 = self.cache.clone_buffers()
        for _ in range(2):
            self.model.forward_commit(mi_commit, owner)
            self.model.forward_propose(mi_prop, owner)
        self.cache.restore_buffers(snap0)

        g_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            self.model.forward_commit(mi_commit, owner)
        g_prop = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_prop):
            prop_cap_out = self.model.forward_propose(mi_prop, owner)
        torch.cuda.synchronize()
        self.cache.restore_buffers(snap0)

        eager_snap = self.cache.clone_buffers()
        graph_snap = self.cache.clone_buffers()
        g_cpu = torch.Generator(device="cpu").manual_seed(777)

        for r_idx in range(10):
            new_h = (torch.randn((B * width, K * H), generator=g_cpu) * 0.2).to(
                device=self.device, dtype=torch.bfloat16
            )
            p0 = 16 + r_idx
            p1 = 20 + r_idx
            new_pref = torch.tensor([p0, p1], dtype=torch.int32, device=self.device)
            new_ids = torch.zeros((B, width), dtype=torch.int32, device=self.device)
            new_ids[:, 0] = torch.tensor(
                [30 + r_idx, 50 + r_idx], dtype=torch.int32, device=self.device
            )
            new_bt = torch.tensor(
                (
                    [[1, 2, 3, 4], [5, 6, 7, 8]]
                    if r_idx % 2 == 0
                    else [[21, 22, 23, 24], [25, 26, 27, 28]]
                ),
                dtype=torch.int32,
                device=self.device,
            )

            static_h.copy_(new_h)
            static_pref.copy_(new_pref)
            static_ids.copy_(new_ids.reshape(-1))
            static_bt.copy_(new_bt)

            self.cache.restore_buffers(eager_snap)
            self.model.forward_commit(mi_commit)
            eager_out = self.model.forward_propose(mi_prop)
            eh = eager_out.hidden_states.clone()
            ef = eager_out.mtp_target_hidden_states.clone()
            eager_snap = self.cache.clone_buffers()

            self.cache.restore_buffers(graph_snap)
            owner.prepare_cuda_graph(static_attn)
            g_commit.replay()
            g_prop.replay()
            torch.cuda.synchronize()
            graph_snap = self.cache.clone_buffers()

            self.assertEqual((prop_cap_out.hidden_states - eh).abs().max().item(), 0.0)
            self.assertEqual(
                (prop_cap_out.mtp_target_hidden_states - ef).abs().max().item(), 0.0
            )

        g_commit.reset()
        g_prop.reset()

    def test_rnn_markov_fold_softcap_and_vocab_mask_math(self) -> None:
        # Cross-verify FP64 folded lm_head @ hidden_out + RNN step + softcap=30 + unpadded mask
        w1 = self.raw[W.dspark_markov_w1].to(self.device)
        rp_w = self.raw[W.dspark_rnn_proj_w].to(self.device)
        rp_b = self.raw[W.dspark_rnn_proj_b].to(self.device)
        ho_w = self.raw[W.dspark_hidden_out_w].to(self.device)
        ho_b = self.raw[W.dspark_hidden_out_b].to(self.device)
        lm = self.raw[W.lm_head].to(self.device)

        w2_fold = (lm.double() @ ho_w.double()).to(torch.bfloat16)
        b2_fold = (lm.double() @ ho_b.double()).to(torch.bfloat16)

        B, gamma, H, R = 2, 7, self.model.hidden_size, w1.shape[1]
        base_logits = torch.randn(
            (B, gamma, lm.shape[0]), dtype=torch.float32, device=self.device
        )
        step_h = torch.randn((B, gamma, H), dtype=torch.bfloat16, device=self.device)
        f_rnn = torch.randn((B, H), dtype=torch.bfloat16, device=self.device)
        prev = torch.tensor([11, 22], dtype=torch.long, device=self.device)

        state_a = torch.zeros((B, R), dtype=torch.bfloat16, device=self.device)
        for s in range(gamma):
            emb = w1[prev]
            inp = torch.cat([state_a, emb, step_h[:, s], f_rnn], dim=-1)
            c0, c1, c2 = F.linear(inp, rp_w, rp_b).chunk(3, dim=-1)
            gate = torch.sigmoid(c0)
            state_a = (
                gate * state_a + (1.0 - gate).to(torch.bfloat16) * torch.tanh(c1)
            ).to(torch.bfloat16)
            lat = torch.tanh(c2)
            logits_folded = base_logits[:, s] + F.linear(lat, w2_fold, b2_fold).float()
            logits_unfolded = (
                base_logits[:, s] + F.linear(F.linear(lat, ho_w, ho_b), lm).float()
            )
            logits_folded = 30.0 * torch.tanh(logits_folded / 30.0)
            logits_unfolded = 30.0 * torch.tanh(logits_unfolded / 30.0)
            logits_folded[:, 500:] = float("-inf")
            logits_unfolded[:, 500:] = float("-inf")
            self.assertGreater(
                _cos_sim(logits_folded[:, :500], logits_unfolded[:, :500]), 0.99999
            )
            self.assertTrue(torch.isneginf(logits_folded[:, 500:]).all())
            prev = logits_folded.argmax(dim=-1)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.device_count() >= 2,
    "Distributed 2-GPU tests require at least 2 CUDA GPUs",
)
class TestInkling2Distributed2GPU(unittest.TestCase):
    def test_2gpu_cp2_mtp_prefill_parity(self) -> None:
        cfg_dict = _make_synthetic_mtp_config_dict(is_loop=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_dict, f)
            mc = Inkling2LoopMtp._create_config(tmpdir)
            mc.attn_config.tokens_per_block = 16
            mtp_cfg = get_inkling2_mtp_config(mc)
            H = int(mtp_cfg["hidden_size"])
            K = int(mtp_cfg["num_context_features"])
            g = torch.Generator(device="cpu").manual_seed(321)
            full_targets = [
                (torch.randn((67, K, H), generator=g) * 0.2).to(torch.bfloat16),
                (torch.randn((53, K, H), generator=g) * 0.2).to(torch.bfloat16),
            ]
            prefix_lens = [0, 16]
            anchors = [19, 31]

            # 1-GPU golden reference
            pc1 = ParallelismConfig()
            mw1, _ = _build_synthetic_mtp_weights(
                mc, pc1, torch.device("cuda:0"), seed=55
            )
            m1 = Inkling2MtpModel(mc, pc1, mw1, max_generate_batch_size=8)
            c1 = _MockMtpKVCache(
                num_layers=m1.num_layers,
                local_kv_heads=m1.num_kv_heads,
                head_dim=m1.head_dim,
                hidden_size=m1.hidden_size,
                num_blocks=64,
                block_size=16,
                device=torch.device("cuda:0"),
            )
            m1.initialize(SimpleNamespace(kv_cache=c1))
            bt1 = torch.tensor(
                [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]],
                dtype=torch.int32,
                device="cuda:0",
            )
            attn_1 = {}
            for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
                ai = PyAttentionInputs()
                ai.is_prefill = True
                ai.is_target_verify = False
                ai.cu_seqlens_device = torch.tensor(
                    [0, 67, 120], dtype=torch.int32, device="cuda:0"
                )
                ai.input_lengths = torch.tensor([67, 53], dtype=torch.int32)
                ai.prefix_lengths = torch.tensor([0, 0], dtype=torch.int32)
                ai.kv_cache_kernel_block_id_device = bt1
                attn_1[tag] = ai
            mi_1 = PyModelInputs()
            mi_1.input_hiddens = (
                torch.cat(full_targets, dim=0).reshape(-1, K * H).to("cuda:0")
            )
            mi_1.attention_inputs = attn_1
            m1.forward_commit(mi_1)

            q1 = torch.zeros((2, 8), dtype=torch.int32, device="cuda:0")
            q1[:, 0] = torch.tensor(anchors, dtype=torch.int32, device="cuda:0")
            attn_p1 = {}
            for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
                ai = PyAttentionInputs()
                ai.is_prefill = False
                ai.is_target_verify = True
                ai.prefix_lengths = torch.tensor([67, 53], dtype=torch.int32)
                ai.kv_cache_kernel_block_id_device = bt1
                attn_p1[tag] = ai
            mi_p1 = PyModelInputs()
            mi_p1.input_ids = q1.reshape(-1)
            mi_p1.attention_inputs = attn_p1
            ref_out = m1.forward_propose(mi_p1)
            ref_h = ref_out.hidden_states.detach().cpu()
            ref_f = ref_out.mtp_target_hidden_states.detach().cpu()

            rendezvous = os.path.join(tmpdir, "rdv_cp2_mtp")
            mp.spawn(
                _cp2_mtp_worker,
                args=(2, rendezvous, tmpdir, full_targets, prefix_lens, anchors, 55),
                nprocs=2,
                join=True,
            )
            results = {
                r: torch.load(
                    os.path.join(tmpdir, f"res_cp2_mtp_{r}.pt"), weights_only=False
                )
                for r in (0, 1)
            }
            for rank in (0, 1):
                h, fr = results[rank]
                self.assertEqual((h - ref_h).abs().max().item(), 0.0)
                self.assertEqual((fr - ref_f).abs().max().item(), 0.0)

    def test_2gpu_dp2_ep2_with_idle_rank_and_cp2_ep2_target_tx(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mc, pc1, cfg = _make_inkling2_test_config(
                is_loop=True,
                hidden_size=256,
                intermediate_size=128,
                num_heads=4,
                num_kv_heads=2,
                head_dim=128,
                n_routed_experts=8,
                top_k=2,
                num_physical_layers=18,
                local_layer_ids=[i for i in range(18) if (i % 6) != 5],
                mxfp8_layers=[16, 17],
                capture_aux_layer_ids=[2, 11, 12],
                sliding_window_size=64,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
            )
            # Save matching config.json on disk for worker processes
            loop_cfg = cfg["loop_config"]
            raw_cfg = {
                "architectures": ["Inkling2LoopForCausalLM"],
                "text_config": {
                    "model_type": "inkling2_loop_text",
                    "torch_dtype": "bfloat16",
                    "hidden_size": mc.hidden_size,
                    "num_hidden_layers": cfg["num_physical_layers"],
                    "vocab_size": mc.vocab_size,
                    "unpadded_vocab_size": 500,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "d_rel": 16,
                    "rel_extent": 128,
                    "rms_norm_eps": 1e-6,
                    "sliding_window_size": 64,
                    "n_routed_experts": mc.expert_num,
                    "num_experts_per_tok": mc.moe_k,
                    "intermediate_size": mc.moe_inter_size,
                    "moe_intermediate_size": mc.moe_inter_size,
                    "n_layers_per_attn_res_block": 6,
                    "local_layer_ids": cfg["local_layer_ids"],
                    "mxfp8_layers": cfg["mxfp8_layers"],
                    "final_logit_softcapping": 30.0,
                    "loop_config": loop_cfg,
                },
            }
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(raw_cfg, f)
            hf_quant = {
                "quant_method": "inkling2",
                "model": {
                    "parameter_groups": [
                        {
                            "compute_dtype": "nvfp4",
                            "weight_transform": "nvfp4_nearest",
                            "tensors": [
                                f"model.llm.layers.{i}.mlp.experts.w13_weight"
                                for i in range(16)
                            ],
                        },
                        {
                            "compute_dtype": "mxfp8",
                            "weight_transform": "mxfp8_nearest",
                            "tensors": [
                                f"model.llm.layers.{i}.mlp.experts.w13_weight"
                                for i in (16, 17)
                            ],
                        },
                    ]
                },
            }
            with open(os.path.join(tmpdir, "hf_quant_config.json"), "w") as f:
                json.dump(hf_quant, f)

            mw1 = _build_target_synthetic_weights(
                mc, pc1, cfg, torch.device("cuda:0"), seed=88
            )
            weights_cpu_dict = {
                "global": {k: v.detach().cpu() for k, v in mw1.global_weights.items()},
                "layers": [
                    {k: v.detach().cpu() for k, v in lw.items()} for lw in mw1.weights
                ],
            }

            # 1-GPU reference for DP2+EP2 decode check + CP2+EP2 prefill check
            schedule = get_inkling2_logical_schedule(mc)
            n_log = int(cfg["num_logical_layers"])
            m1 = Inkling2Model(mc, pc1, mw1, max_generate_batch_size=8)
            c1 = _MockTaggedKVCache(
                num_logical_layers=n_log,
                local_kv_heads=2,
                head_dim=128,
                hidden_size=mc.hidden_size,
                num_blocks=32,
                block_size=16,
                device=torch.device("cuda:0"),
                local_layer_ids=set(int(x) for x in cfg["local_layer_ids"]),
                physical_idx_by_logical=[s.physical_idx for s in schedule],
            )
            m1.initialize(SimpleNamespace(kv_cache=c1))
            tags = (SWA_KV_TAG, FULL_KV_TAG, SCONV_STATE_TAG)
            snap_init = c1.clone_buffers()

            _ = m1(
                _build_prefill_inputs(
                    [torch.tensor([11, 22, 33, 44], dtype=torch.int32)],
                    [[1]],
                    [0],
                    tags,
                    torch.device("cuda:0"),
                )
            )
            dec1 = m1(
                _build_decode_inputs([55], [5], [[1]], tags, torch.device("cuda:0"))
            )
            ref_dec_h = dec1.hidden_states.detach().cpu()
            ref_dec_aux = dec1.mtp_target_hidden_states.detach().cpu()

            c1.restore_buffers(snap_init)
            toks_cp = torch.arange(10, 49, dtype=torch.int32)
            cp1 = m1(
                _build_prefill_inputs(
                    [toks_cp], [[1, 2, 3, 4]], [0], tags, torch.device("cuda:0")
                )
            )
            ref_cp_h = cp1.hidden_states.detach().cpu()
            ref_cp_aux = cp1.mtp_target_hidden_states.detach().cpu()
            c1.restore_buffers(snap_init)
            for l in m1.layers:
                l.mlp._backend = "reference"
            cp1_ref = m1(
                _build_prefill_inputs(
                    [toks_cp], [[1, 2, 3, 4]], [0], tags, torch.device("cuda:0")
                )
            )
            ref_cp_exact_h = cp1_ref.hidden_states.detach().cpu()
            ref_cp_exact_aux = cp1_ref.mtp_target_hidden_states.detach().cpu()

            mp.spawn(
                _dp2_ep2_target_worker,
                args=(2, os.path.join(tmpdir, "rdv_dp2"), tmpdir, weights_cpu_dict),
                nprocs=2,
                join=True,
            )
            eh0, ea0, dh0, da0 = torch.load(
                os.path.join(tmpdir, "res_dp2_0.pt"), weights_only=False
            )
            self.assertLessEqual(dh0, 0.0)
            self.assertLessEqual(da0, 0.0)
            self.assertGreater(_cos_sim(eh0, ref_dec_h), 0.999)
            self.assertGreater(_cos_sim(ea0, ref_dec_aux), 0.999)

            mp.spawn(
                _dp2_ep2_asym_graph_worker,
                args=(
                    2,
                    os.path.join(tmpdir, "rdv_dp2_asym"),
                    tmpdir,
                    weights_cpu_dict,
                ),
                nprocs=2,
                join=True,
            )
            for rank in (0, 1):
                asym_diff = torch.load(
                    os.path.join(tmpdir, f"res_asym_{rank}.pt"), weights_only=False
                )
                self.assertEqual(
                    asym_diff,
                    0.0,
                    f"Asymmetric DP2+EP2 replay rank {rank} diff={asym_diff}",
                )

            mp.spawn(
                _cp2_ep2_target_worker,
                args=(
                    2,
                    os.path.join(tmpdir, "rdv_cp2_tgt"),
                    tmpdir,
                    weights_cpu_dict,
                    toks_cp,
                ),
                nprocs=2,
                join=True,
            )
            cp_res = {
                r: torch.load(
                    os.path.join(tmpdir, f"res_cp2_tgt_{r}.pt"), weights_only=False
                )
                for r in (0, 1)
            }
            for rank in (0, 1):
                h_loc, aux_loc, h_ref_loc, aux_ref_loc, shuf, _, rbe = cp_res[rank]
                self.assertEqual(rbe, 0.0)
                real_mask = shuf < int(toks_cp.numel())
                real_idx = shuf[real_mask].long()
                expected_h = ref_cp_h.index_select(0, real_idx)
                expected_aux = ref_cp_aux.index_select(0, real_idx)
                # Fast 48-layer W4A4 NVFP4/MXFP8 matches within ~3.5% quant floor (see test_inkling2_model.py:1081).
                self.assertGreater(_cos_sim(h_loc[real_mask], expected_h), 0.95)
                self.assertGreater(_cos_sim(aux_loc[real_mask], expected_aux), 0.97)
                # Matched reference-MoE mode proves exact (>0.999) CP2+EP2 wiring parity across 48 layers.
                self.assertGreater(
                    _cos_sim(
                        h_ref_loc[real_mask], ref_cp_exact_h.index_select(0, real_idx)
                    ),
                    0.999,
                )
                self.assertGreater(
                    _cos_sim(
                        aux_ref_loc[real_mask],
                        ref_cp_exact_aux.index_select(0, real_idx),
                    ),
                    0.999,
                )

    def test_inkling2_tokenizer_dp_ep_graph_consensus_and_aux_replay(self) -> None:
        from unittest import mock
        import torch.distributed as dist

        from rtp_llm.frontend.tokenizer_factory.tokenizer_factory_register import (
            ensure_tokenizer_registered,
        )
        from rtp_llm.models_py.model_desc.inkling2.model import Inkling2Model
        from rtp_llm.ops import CPRotateMethod

        self.assertTrue(ensure_tokenizer_registered("inkling2"))
        self.assertTrue(ensure_tokenizer_registered("inkling2_loop"))

        # Sharded-KV CP must fail closed.
        cfg_dict = _make_synthetic_mtp_config_dict(is_loop=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_dict, f)
            cfg = Inkling2._create_config(tmpdir)
        pc_bad = ParallelismConfig()
        pc_bad.tp_size = 2
        pc_bad.ep_size = 2
        pc_bad.world_size = 2
        pc_bad.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc_bad.prefill_cp_config.kv_cache_sharded = True
        with self.assertRaisesRegex(ValueError, "INKLING2_CP_SHARDED_KV_UNSUPPORTED"):
            Inkling2Model(
                cfg,
                pc_bad,
                ModelWeights(0, torch.device("cpu"), torch.bfloat16),
                max_generate_batch_size=4,
            )

        # Fake Inkling2Model covering prepare_moe_forward + q_len pad keying + on_cuda_graph_replay.
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fake = Inkling2Model.__new__(Inkling2Model)
        fake.dp_size = 2
        fake.ep_size = 2
        fake._has_hw_capture_cfg = True
        fake._dp_ep_capture_max_bs = 4
        fake._dp_ep_capture_max_tokens = 0
        fake._dp_ep_capture_pad_by_qlen = {}
        fake._synced_stage_max_tokens = None
        fake._sconv_graph_transactions = {}
        fake._sconv_transaction = None
        fake._mtp_graph_aux_buffers = {}
        fake._mtp_target_hidden_states = None
        fake._mtp_target_hidden_valid_tokens = 0

        with mock.patch.object(dist, "is_initialized", return_value=True):
            self.assertEqual(
                fake._resolve_dp_ep_stage_max_tokens(
                    4, q_len=1, device=dev, capturing=True
                ),
                4,
            )
            self.assertEqual(
                fake._resolve_dp_ep_stage_max_tokens(
                    12, q_len=3, device=dev, capturing=True
                ),
                12,
            )
        self.assertEqual(fake._dp_ep_capture_pad_by_qlen, {1: 4, 3: 12})

        def _fake_ar_mismatched_q(t, op=None, group=None):
            del op, group
            t.copy_(torch.tensor([4, 0, 0, 3, -1], dtype=torch.int64, device=t.device))

        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_backend", return_value="gloo"),
            mock.patch.object(dist, "all_reduce", side_effect=_fake_ar_mismatched_q),
        ):
            self.assertFalse(
                fake.prepare_moe_forward(2, is_prefill=False, local_can_run_graph=True, q_len=1)
            )
            self.assertEqual(fake._synced_stage_max_tokens, 4)

        def _fake_ar_match_decode(t, op=None, group=None):
            del op, group
            t.copy_(torch.tensor([4, 0, 0, 1, -1], dtype=torch.int64, device=t.device))

        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_backend", return_value="gloo"),
            mock.patch.object(dist, "all_reduce", side_effect=_fake_ar_match_decode),
        ):
            self.assertTrue(
                fake.prepare_moe_forward(2, is_prefill=False, local_can_run_graph=True, q_len=1)
            )
            self.assertIsNone(fake._synced_stage_max_tokens)

        # Decode + Verify graph replay must refresh _mtp_target_hidden_states and valid tokens.
        aux_dec = torch.ones((4, 16), device=dev)
        aux_ver = torch.full((12, 16), 2.0, device=dev)
        fake._mtp_target_hidden_states = aux_dec
        attn_dec = PyAttentionInputs()
        attn_dec.is_target_verify = False
        attn_ver = PyAttentionInputs()
        attn_ver.is_target_verify = True
        in_dec = PyModelInputs(
            input_ids=torch.zeros((3,), dtype=torch.int32, device=dev),
            attention_inputs=attn_dec,
        )
        in_ver = PyModelInputs(
            input_ids=torch.zeros((9,), dtype=torch.int32, device=dev),
            attention_inputs=attn_ver,
        )
        fake.on_cuda_graph_capture(4, in_dec)
        fake._mtp_target_hidden_states = aux_ver
        fake.on_cuda_graph_capture(4, in_ver)
        # Overwrite with prompt buffer (stale prefill) then replay Decode graph key=4.
        fake._mtp_target_hidden_states = torch.zeros((20, 16), device=dev)
        fake._mtp_target_hidden_valid_tokens = 20
        fake.on_cuda_graph_replay(4, in_dec)
        self.assertIs(fake._mtp_target_hidden_states, aux_dec)
        self.assertEqual(fake._mtp_target_hidden_valid_tokens, 3)
        self.assertEqual(fake.get_mtp_target_hidden_states(-1).shape[0], 3)
        fake.on_cuda_graph_replay(4, in_ver)
        self.assertIs(fake._mtp_target_hidden_states, aux_ver)
        self.assertEqual(fake._mtp_target_hidden_valid_tokens, 9)
        self.assertEqual(fake.get_mtp_target_hidden_states(-1).shape[0], 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
