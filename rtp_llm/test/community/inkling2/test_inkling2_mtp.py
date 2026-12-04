"""Unit, parity, and CUDA-Graph tests for Inkling-2 MTP (DFlash / RNN-Markov)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2 import (
    INKLING2_MTP_W,
    Inkling2LoopMtp,
    Inkling2MtpWeightInfo,
    get_inkling2_mtp_config,
)
from rtp_llm.models.inkling2.kv_cache import FULL_KV_TAG, SCONV_STATE_TAG
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.model_desc.inkling2 import Inkling2GraphOwner, Inkling2MtpModel
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, PyModelInputs
from rtp_llm.utils.model_weight import W


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().reshape(-1).float(), b.detach().reshape(-1).float()
    return 1.0 if af.numel() == 0 else float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


class _MockMtpKVCache:
    def __init__(self, *, num_layers: int, local_kv_heads: int, head_dim: int, hidden_size: int, num_blocks: int, block_size: int, device: torch.device) -> None:
        self.layer_count = int(num_layers)
        self.group_tags = [FULL_KV_TAG, SCONV_STATE_TAG]
        self._block_size = int(block_size)
        self._layers: Dict[Tuple[int, str], LayerKVCache] = {}
        for l_idx in range(self.layer_count):
            self._layers[(l_idx, FULL_KV_TAG)] = LayerKVCache(
                torch.zeros((num_blocks, 2, local_kv_heads, block_size, head_dim), dtype=torch.bfloat16, device=device), block_size, l_idx, FULL_KV_TAG
            )
            self._layers[(l_idx, SCONV_STATE_TAG)] = LayerKVCache(
                torch.zeros((num_blocks, block_size, hidden_size), dtype=torch.bfloat16, device=device), block_size, l_idx, SCONV_STATE_TAG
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
        return [self._layers[(layer_id, t)] for t in self.group_tags]

    def clone_buffers(self) -> Dict[Tuple[int, str], torch.Tensor]:
        return {k: v.kv_cache_base.clone() for k, v in self._layers.items()}

    def restore_buffers(self, snap: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for k, buf in snap.items():
            self._layers[k].kv_cache_base.copy_(buf)


def _make_synthetic_mtp_config_dict(
    *, is_loop: bool = True, hidden_size: int = 256, inter_size: int = 512, num_heads: int = 4,
    num_kv_heads: int = 2, head_dim: int = 128, num_draft_layers: int = 3, block_size: int = 8,
    markov_rank: int = 64, vocab_size: int = 512, unpadded_vocab_size: int = 500, target_layer_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    n_target_phys = 18 if is_loop else 12
    target_local = [i for i in range(n_target_phys) if (i % 6) != 5]
    loop_cfg = {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 16, "is_varloop": False} if is_loop else None
    return {
        "architectures": ["Inkling2LoopForCausalLM" if is_loop else "Inkling2ForCausalLM"],
        "text_config": {
            "model_type": "inkling2_loop_text" if is_loop else "inkling2_text", "torch_dtype": "bfloat16",
            "hidden_size": hidden_size, "num_hidden_layers": n_target_phys, "vocab_size": vocab_size,
            "unpadded_vocab_size": unpadded_vocab_size, "num_attention_heads": num_heads, "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim, "d_rel": 16, "rel_extent": 128, "rms_norm_eps": 1e-6, "sliding_window_size": 16,
            "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "n_layers_per_attn_res_block": 6,
            "local_layer_ids": target_local, "mxfp8_layers": [16, 17] if is_loop else [10, 11],
            "final_logit_softcapping": 30.0, "loop_config": loop_cfg,
        },
        "mtp_config": {
            "hidden_size": hidden_size, "num_hidden_layers": num_draft_layers, "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads, "head_dim": head_dim, "intermediate_size": inter_size,
            "local_layer_ids": [0, 2] if num_draft_layers == 3 else [0, 1], "sliding_window_size": 16,
            "rope_theta": 1000000.0, "block_size": block_size, "markov_rank": markov_rank,
            "markov_head_type": "rnn_hidden", "target_layer_ids": target_layer_ids or [2, 11, 23, 30], "rms_norm_eps": 1e-6,
        },
    }


def _build_synthetic_mtp_weights(mc: ModelConfig, pc: ParallelismConfig, device: torch.device, *, seed: int = 123) -> Tuple[ModelWeights, Dict[str, torch.Tensor]]:
    mtp_cfg = get_inkling2_mtp_config(mc)
    g = torch.Generator(device="cpu").manual_seed(seed)
    rbf16 = lambda shape, std=0.05: (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)
    norm_w = lambda dim: (0.9 + 0.2 * torch.rand((dim,), generator=g, dtype=torch.float32)).to(torch.bfloat16)
    H, num_layers = int(mtp_cfg["hidden_size"]), int(mtp_cfg["num_layers"])
    num_heads, num_kv_heads, head_dim = int(mtp_cfg["num_attention_heads"]), int(mtp_cfg["num_key_value_heads"]), int(mtp_cfg["head_dim"])
    inter_size, num_ctx, rank, vocab_size = int(mtp_cfg["intermediate_size"]), int(mtp_cfg["num_context_features"]), int(mtp_cfg["markov_rank"]), int(mc.vocab_size)
    attn_tp = int(pc.get_attn_tp_size())
    tp_rank = int(pc.tp_rank) if attn_tp > 1 else 0

    raw: Dict[str, torch.Tensor] = {
        W.embedding: rbf16((vocab_size, H), std=0.2), INKLING2_W.embed_norm_weight: norm_w(H), W.final_ln_gamma: norm_w(H),
        INKLING2_MTP_W.fuse_weight: rbf16((num_layers + 1, num_ctx), std=0.5), INKLING2_MTP_W.mask_embed: rbf16((H,), std=0.2),
        INKLING2_MTP_W.markov_dflare_norm: norm_w(H), W.dspark_markov_w1: rbf16((vocab_size, rank)),
        W.dspark_rnn_proj_w: rbf16((3 * rank, 2 * rank + 2 * H)), W.dspark_rnn_proj_b: rbf16((3 * rank,), std=0.02),
        W.dspark_hidden_out_w: rbf16((H, rank)), W.dspark_hidden_out_b: rbf16((H,), std=0.02), W.lm_head: rbf16((vocab_size, H)),
    }
    mw = ModelWeights(num_layers, str(device), torch.bfloat16)
    mw.global_weights[W.embedding] = raw[W.embedding].chunk(attn_tp, dim=-1)[tp_rank].contiguous().to(device)
    for k in (INKLING2_W.embed_norm_weight, W.final_ln_gamma, INKLING2_MTP_W.fuse_weight, INKLING2_MTP_W.mask_embed, INKLING2_MTP_W.markov_dflare_norm):
        mw.global_weights[k] = raw[k].to(device)

    for i in range(num_layers):
        ld: Dict[str, torch.Tensor] = {
            INKLING2_MTP_W.dflare_norm: norm_w(H), W.pre_ln_gamma: norm_w(H), W.post_ln_gamma: norm_w(H),
            INKLING2_MTP_W.q_proj: rbf16((num_heads * head_dim, H)), INKLING2_MTP_W.k_proj: rbf16((num_kv_heads * head_dim, H)),
            INKLING2_MTP_W.v_proj: rbf16((num_kv_heads * head_dim, H)), INKLING2_MTP_W.o_proj: rbf16((H, num_heads * head_dim)),
            INKLING2_MTP_W.q_norm: norm_w(head_dim), INKLING2_MTP_W.k_norm: norm_w(head_dim),
            INKLING2_MTP_W.k_proj_ctx: rbf16((num_kv_heads * head_dim, H)), INKLING2_MTP_W.v_proj_ctx: rbf16((num_kv_heads * head_dim, H)),
            INKLING2_MTP_W.k_norm_ctx: norm_w(head_dim), INKLING2_MTP_W.gate_proj: rbf16((inter_size, H)),
            INKLING2_MTP_W.up_proj: rbf16((inter_size, H)), INKLING2_MTP_W.down_proj: rbf16((H, inter_size)),
        }
        for k, v in ld.items():
            raw[f"layer.{i}.{k}"] = v
        row_shard = {INKLING2_MTP_W.q_proj, INKLING2_MTP_W.k_proj, INKLING2_MTP_W.v_proj, INKLING2_MTP_W.k_proj_ctx, INKLING2_MTP_W.v_proj_ctx, INKLING2_MTP_W.gate_proj, INKLING2_MTP_W.up_proj}
        col_shard = {INKLING2_MTP_W.o_proj, INKLING2_MTP_W.down_proj}
        mw.weights[i] = {
            k: (v.chunk(attn_tp, dim=0)[tp_rank].contiguous().to(device) if k in row_shard else (v.chunk(attn_tp, dim=-1)[tp_rank].contiguous().to(device) if k in col_shard else v.to(device)))
            for k, v in ld.items()
        }
    return mw, raw


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)


def _ref_mix_rmsnorm(targets: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    mixed = (targets.float() * alpha.float()[None, :, None]).sum(dim=1)
    return (mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(torch.bfloat16)


def _ref_rmsnorm_neox_rope(x: torch.Tensor, weight: torch.Tensor, inv_freq: torch.Tensor, positions: torch.Tensor, eps: float) -> torch.Tensor:
    normed = _ref_rmsnorm(x, weight, eps).float()
    half = x.shape[-1] // 2
    angles = positions.float().unsqueeze(1) * inv_freq.float().unsqueeze(0)
    cos_v, sin_v = angles.cos()[:, None, :], angles.sin()[:, None, :]
    n0, n1 = normed[..., :half], normed[..., half:]
    return torch.cat([n0 * cos_v - n1 * sin_v, n1 * cos_v + n0 * sin_v], dim=-1).to(torch.bfloat16)


def _ref_dflash_full(raw: Dict[str, torch.Tensor], mtp_cfg: Dict[str, Any], context_targets_by_req: List[torch.Tensor], anchor_tokens: List[int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    num_layers, H = int(mtp_cfg["num_layers"]), int(mtp_cfg["hidden_size"])
    num_heads, num_kv_heads, head_dim = int(mtp_cfg["num_attention_heads"]), int(mtp_cfg["num_key_value_heads"]), int(mtp_cfg["head_dim"])
    width, swa, local_set, eps = int(mtp_cfg["block_size"]), int(mtp_cfg["sliding_window_size"]), set(int(i) for i in (mtp_cfg["local_layer_ids"] if "local_layer_ids" in mtp_cfg else [])), float(mtp_cfg["rms_norm_eps"])
    inv_freq = 1.0 / (float(mtp_cfg["rope_theta"]) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
    fuse_alpha = torch.softmax(raw[INKLING2_MTP_W.fuse_weight].to(device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    batch_size, prefix_lens, gqa = len(context_targets_by_req), [int(t.shape[0]) for t in context_targets_by_req], num_heads // num_kv_heads

    ctx_kv: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(batch_size)]
    f_rnn_list: List[torch.Tensor] = []
    for b, tgt_b in enumerate(context_targets_by_req):
        P = int(tgt_b.shape[0])
        pos = torch.arange(P, dtype=torch.long, device=device)
        for i in range(num_layers):
            c_h = _ref_mix_rmsnorm(tgt_b, fuse_alpha[i], raw[f"layer.{i}.{INKLING2_MTP_W.dflare_norm}"].to(device), eps)
            kc = _ref_rmsnorm_neox_rope(F.linear(c_h, raw[f"layer.{i}.{INKLING2_MTP_W.k_proj_ctx}"].to(device)).view(P, num_kv_heads, head_dim), raw[f"layer.{i}.{INKLING2_MTP_W.k_norm_ctx}"].to(device), inv_freq, pos, eps)
            vc = F.linear(c_h, raw[f"layer.{i}.{INKLING2_MTP_W.v_proj_ctx}"].to(device)).view(P, num_kv_heads, head_dim)
            ctx_kv[b].append((kc, vc))
        f_rnn_list.append(_ref_mix_rmsnorm(tgt_b[-1:], fuse_alpha[num_layers], raw[INKLING2_MTP_W.markov_dflare_norm].to(device), eps).squeeze(0))

    x = raw[INKLING2_MTP_W.mask_embed].to(device).view(1, 1, H).expand(batch_size, width, H).clone()
    x[:, 0, :] = _ref_rmsnorm(F.embedding(torch.tensor(anchor_tokens, dtype=torch.long, device=device), raw[W.embedding].to(device)), raw[INKLING2_W.embed_norm_weight].to(device), eps)
    q_pos = (torch.tensor(prefix_lens, dtype=torch.long, device=device).unsqueeze(1) + torch.arange(width, dtype=torch.long, device=device).unsqueeze(0)).reshape(-1)
    for i in range(num_layers):
        res = x
        h_in = _ref_rmsnorm(x, raw[f"layer.{i}.{W.pre_ln_gamma}"].to(device), eps)
        q = _ref_rmsnorm_neox_rope(F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.q_proj}"].to(device)).view(batch_size * width, num_heads, head_dim), raw[f"layer.{i}.{INKLING2_MTP_W.q_norm}"].to(device), inv_freq, q_pos, eps).view(batch_size, width, num_heads, head_dim)
        kq = _ref_rmsnorm_neox_rope(F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.k_proj}"].to(device)).view(batch_size * width, num_kv_heads, head_dim), raw[f"layer.{i}.{INKLING2_MTP_W.k_norm}"].to(device), inv_freq, q_pos, eps).view(batch_size, width, num_kv_heads, head_dim)
        vq = F.linear(h_in, raw[f"layer.{i}.{INKLING2_MTP_W.v_proj}"].to(device)).view(batch_size, width, num_kv_heads, head_dim)
        attn_outs = []
        for b in range(batch_size):
            P = prefix_lens[b]
            start = max(0, P - (swa + 1)) if (i in local_set) else 0
            k_all = torch.cat([ctx_kv[b][i][0][start:P], kq[b]], dim=0).repeat_interleave(gqa, dim=1)
            v_all = torch.cat([ctx_kv[b][i][1][start:P], vq[b]], dim=0).repeat_interleave(gqa, dim=1)
            probs = torch.softmax(torch.einsum("whd,khd->hwk", q[b].float(), k_all.float()) / math.sqrt(float(head_dim)), dim=-1)
            attn_outs.append(torch.einsum("hwk,khd->whd", probs, v_all.float()).to(torch.bfloat16).reshape(width, num_heads * head_dim))
        h_mid = res + F.linear(torch.stack(attn_outs, dim=0), raw[f"layer.{i}.{INKLING2_MTP_W.o_proj}"].to(device))
        mlp_in = _ref_rmsnorm(h_mid, raw[f"layer.{i}.{W.post_ln_gamma}"].to(device), eps)
        act = (F.silu(F.linear(mlp_in, raw[f"layer.{i}.{INKLING2_MTP_W.gate_proj}"].to(device)).float()) * F.linear(mlp_in, raw[f"layer.{i}.{INKLING2_MTP_W.up_proj}"].to(device)).float()).to(torch.bfloat16)
        x = h_mid + F.linear(act, raw[f"layer.{i}.{INKLING2_MTP_W.down_proj}"].to(device))
    return _ref_rmsnorm(x, raw[W.final_ln_gamma].to(device), eps).reshape(-1, H), torch.stack(f_rnn_list, dim=0)


@unittest.skipUnless(torch.cuda.is_available(), "Inkling-2 MTP tests require CUDA Blackwell")
class TestInkling2Mtp(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        self.tmpdir = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmpdir.name, "config.json"), "w") as f:
            json.dump(_make_synthetic_mtp_config_dict(is_loop=True), f)
        self.mc = Inkling2LoopMtp._create_config(self.tmpdir.name)
        self.mc.attn_config.tokens_per_block = 16
        self.pc = ParallelismConfig()
        self.mw, self.raw = _build_synthetic_mtp_weights(self.mc, self.pc, self.device)
        self.model = Inkling2MtpModel(self.mc, self.pc, self.mw, max_generate_batch_size=8)
        self.cache = _MockMtpKVCache(num_layers=self.model.num_layers, local_kv_heads=self.model.num_kv_heads, head_dim=self.model.head_dim, hidden_size=self.model.hidden_size, num_blocks=64, block_size=16, device=self.device)
        self.model.initialize(SimpleNamespace(kv_cache=self.cache))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_weight_info_and_real_mini_checkpoint_loading(self) -> None:
        mtp_cfg = get_inkling2_mtp_config(self.mc)
        self.assertEqual((mtp_cfg["num_layers"], mtp_cfg["raw_target_layer_ids"], self.mc.dspark_target_layer_ids), (3, [2, 11, 23, 30], [2, 11, 23, 29]))
        wi = Inkling2MtpWeightInfo(self.mc, self.pc, HWKernelConfig(), None).get_weight_info()
        global_names = {w.name for w in wi.weights}
        self.assertTrue({W.dspark_rnn_proj_w, W.dspark_hidden_out_w, INKLING2_MTP_W.fuse_weight}.issubset(global_names))
        dyn = Inkling2MtpWeightInfo(self.mc, self.pc, HWKernelConfig(), None).create_dynamic_weights()
        self.assertEqual([d for d in dyn if d.name == W.dspark_logit_softcap][0].process_fun({}).tolist(), [30.0, 500.0])
        self.assertEqual(self.model.cuda_graph_input_hidden_size(), 4 * 256)
        self.assertTrue(torch.allclose(self.model.fuse_alpha.float().sum(dim=-1), torch.ones(4, device=self.device), atol=1e-2))

    def _make_attn(self, *, is_prefill: bool, is_verify: bool, prefix_lens: List[int], bt_t: torch.Tensor, cu=None, in_lens=None, is_cg: bool = False):
        out = {}
        for tag in (FULL_KV_TAG, SCONV_STATE_TAG):
            ai = PyAttentionInputs()
            ai.is_prefill, ai.is_target_verify, ai.is_cuda_graph = is_prefill, is_verify, is_cg
            ai.prefix_lengths = prefix_lens if torch.is_tensor(prefix_lens) else torch.tensor(prefix_lens, dtype=torch.int32)
            ai.kv_cache_kernel_block_id_device = bt_t
            if cu is not None:
                ai.cu_seqlens_device = cu
            if in_lens is not None:
                ai.input_lengths = torch.tensor(in_lens, dtype=torch.int32)
            out[tag] = ai
        return out

    def test_prefill_verify_overwrite_and_prefix_reuse_parity(self) -> None:
        mtp_cfg = get_inkling2_mtp_config(self.mc)
        H, K = self.model.hidden_size, self.model.num_context_features
        g = torch.Generator(device="cpu").manual_seed(99)
        ctx0, ctx1 = (torch.randn((19, K, H), generator=g) * 0.2).to(torch.bfloat16), (torch.randn((37, K, H), generator=g) * 0.2).to(torch.bfloat16)
        bt_t = torch.tensor([[1, 2, 3, 4, 0], [5, 6, 7, 8, 9]], dtype=torch.int32, device=self.device)
        mi_pref = PyModelInputs()
        mi_pref.input_hiddens = torch.cat([ctx0, ctx1], dim=0).reshape(-1, K * H).to(self.device)
        mi_pref.attention_inputs = self._make_attn(is_prefill=True, is_verify=False, prefix_lens=[0, 0], bt_t=bt_t, cu=torch.tensor([0, 19, 56], dtype=torch.int32, device=self.device), in_lens=[19, 37])
        self.model.forward_commit(mi_pref)

        for ver_pref, ver_lens, next_pref, next_acc, anchors, prev_ctx in [
            ([19, 37], [8, 8], [22, 42], (3, 5), [101, 202], None),
        ]:
            ver0, ver1 = (torch.randn((ver_lens[0], K, H), generator=g) * 0.2).to(torch.bfloat16), (torch.randn((ver_lens[1], K, H), generator=g) * 0.2).to(torch.bfloat16)
            mi_v = PyModelInputs()
            mi_v.input_hiddens, mi_v.attention_inputs = torch.cat([ver0, ver1], dim=0).reshape(-1, K * H).to(self.device), self._make_attn(is_prefill=False, is_verify=True, prefix_lens=ver_pref, bt_t=bt_t)
            self.model.forward_commit(mi_v)

            ver0_b, ver1_b = (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16), (torch.randn((8, K, H), generator=g) * 0.2).to(torch.bfloat16)
            mi_vb = PyModelInputs()
            mi_vb.input_hiddens, mi_vb.attention_inputs = torch.cat([ver0_b, ver1_b], dim=0).reshape(-1, K * H).to(self.device), self._make_attn(is_prefill=False, is_verify=True, prefix_lens=next_pref, bt_t=bt_t)
            self.model.forward_commit(mi_vb)

            q_ids = torch.zeros((2, 8), dtype=torch.int32, device=self.device)
            q_ids[:, 0] = torch.tensor(anchors, dtype=torch.int32, device=self.device)
            mi_p = PyModelInputs()
            mi_p.input_ids, mi_p.attention_inputs = q_ids.reshape(-1), self._make_attn(is_prefill=False, is_verify=True, prefix_lens=[25, 46], bt_t=bt_t)
            out1 = self.model.forward_propose(mi_p)
            eff0, eff1 = torch.cat([ctx0, ver0[: next_acc[0]], ver0_b[:3]], dim=0).to(self.device), torch.cat([ctx1, ver1[: next_acc[1]], ver1_b[:4]], dim=0).to(self.device)
            ref_h1, _ = _ref_dflash_full(self.raw, mtp_cfg, [eff0, eff1], anchors, self.device)
            self.assertLessEqual((out1.hidden_states - ref_h1).abs().max().item(), 5.5e-2)
            self.assertGreater(_cos_sim(out1.hidden_states, ref_h1), 0.9999)

        cold_ctx = (torch.randn((44, K, H), generator=g) * 0.2).to(torch.bfloat16).to(self.device)
        bt_reuse = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32, device=self.device)
        for sl, pref in ((slice(None, 32), 0), (slice(32, None), 32)):
            mi_c = PyModelInputs()
            mi_c.input_hiddens, mi_c.attention_inputs = cold_ctx[sl].reshape(-1, K * H), self._make_attn(is_prefill=True, is_verify=False, prefix_lens=[pref], bt_t=bt_reuse)
            self.model.forward_commit(mi_c)
        q_r = torch.zeros((1, 8), dtype=torch.int32, device=self.device)
        q_r[:, 0] = 77
        mi_pr = PyModelInputs()
        mi_pr.input_ids, mi_pr.attention_inputs = q_r.reshape(-1), self._make_attn(is_prefill=False, is_verify=True, prefix_lens=[44], bt_t=bt_reuse)
        warm_out = self.model.forward_propose(mi_pr)
        ref_hr, _ = _ref_dflash_full(self.raw, mtp_cfg, [cold_ctx], [77], self.device)
        self.assertLessEqual((warm_out.hidden_states - ref_hr).abs().max().item(), 5.5e-2)
        self.assertGreater(_cos_sim(warm_out.hidden_states, ref_hr), 0.9999)

    def test_cuda_graph_capture_and_10_replays_commit_and_propose(self) -> None:
        B, width, H, K = 2, 8, self.model.hidden_size, self.model.num_context_features
        static_h = torch.randn((B * width, K * H), dtype=torch.bfloat16, device=self.device)
        static_ids = torch.zeros((B * width,), dtype=torch.int32, device=self.device)
        static_pref = torch.tensor([16, 20], dtype=torch.int32, device=self.device)
        static_bt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=self.device)
        static_attn = self._make_attn(is_prefill=False, is_verify=True, prefix_lens=static_pref, bt_t=static_bt, is_cg=True)
        mi_commit, mi_prop = PyModelInputs(), PyModelInputs()
        mi_commit.input_hiddens, mi_commit.attention_inputs = static_h, static_attn
        mi_prop.input_ids, mi_prop.attention_inputs = static_ids, static_attn

        owner = self.model.prepare_fmha_impl(mi_prop, is_cuda_graph=True)
        self.assertIsInstance(owner, Inkling2GraphOwner)
        owner.prepare_cuda_graph(static_attn)
        with self.assertRaises(RuntimeError):
            owner.prepare_cuda_graph({FULL_KV_TAG: static_attn[FULL_KV_TAG]})

        snap0 = self.cache.clone_buffers()
        for _ in range(2):
            self.model.forward_commit(mi_commit, owner)
            self.model.forward_propose(mi_prop, owner)
        self.cache.restore_buffers(snap0)

        g_commit, g_prop = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            self.model.forward_commit(mi_commit, owner)
        with torch.cuda.graph(g_prop):
            prop_cap_out = self.model.forward_propose(mi_prop, owner)
        torch.cuda.synchronize()
        self.cache.restore_buffers(snap0)

        eager_snap, graph_snap = self.cache.clone_buffers(), self.cache.clone_buffers()
        g_cpu = torch.Generator(device="cpu").manual_seed(777)
        for r_idx in range(10):
            static_h.copy_((torch.randn((B * width, K * H), generator=g_cpu) * 0.2).to(device=self.device, dtype=torch.bfloat16))
            static_pref.copy_(torch.tensor([16 + r_idx, 20 + r_idx], dtype=torch.int32, device=self.device))
            new_ids = torch.zeros((B, width), dtype=torch.int32, device=self.device)
            new_ids[:, 0] = torch.tensor([30 + r_idx, 50 + r_idx], dtype=torch.int32, device=self.device)
            static_ids.copy_(new_ids.reshape(-1))
            static_bt.copy_(torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]] if r_idx % 2 == 0 else [[21, 22, 23, 24], [25, 26, 27, 28]], dtype=torch.int32, device=self.device))

            self.cache.restore_buffers(eager_snap)
            self.model.forward_commit(mi_commit)
            eager_out = self.model.forward_propose(mi_prop)
            eh, ef = eager_out.hidden_states.clone(), eager_out.mtp_target_hidden_states.clone()
            eager_snap = self.cache.clone_buffers()

            self.cache.restore_buffers(graph_snap)
            owner.prepare_cuda_graph(static_attn)
            g_commit.replay(); g_prop.replay(); torch.cuda.synchronize()
            graph_snap = self.cache.clone_buffers()
            self.assertEqual((prop_cap_out.hidden_states - eh).abs().max().item(), 0.0)
            self.assertEqual((prop_cap_out.mtp_target_hidden_states - ef).abs().max().item(), 0.0)
        g_commit.reset(); g_prop.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
