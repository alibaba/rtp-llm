"""Shared test helpers, fixtures, and assertion utilities for hy4flash unit tests."""

import dataclasses
import json
import math
import os
import unittest
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.paged import (
    _ALL_TAGS,
    HY_KV_TAG,
    SWA_KV_TAG,
    _entry_elems,
    _layer_tags,
)
from rtp_llm.utils.model_weight import W

torch.manual_seed(0)

DEFAULT_MINI_PRIMES = [
    [101, 103, 107, 109, 113, 127, 131, 137],
    [139, 149, 151, 157, 163, 167, 173, 179],
]


def _mini_args(**kw) -> Hy4Args:
    base = dict(
        dim=16,
        n_layers=3,
        vocab_size=32,
        norm_eps=1e-5,
        heads=2,
        swa_heads=3,
        q_lora_rank=8,
        kv_lora_rank=6,
        qk_nope=4,
        qk_rope=4,
        v_head=6,
        sliding_window=4,
        mrope_section=[1, 1, 0],
        rope_theta_indexed=10000.0,
        rope_theta_sliding=100.0,
        indexer_heads=2,
        indexer_head_dim=8,
        indexer_group_topk=3,
        indexer_compress_ratio=2,
        n_routed_experts=4,
        n_activated_experts=2,
        n_shared_experts=1,
        moe_inter_dim=6,
        routed_expert_hidden=5,
        route_scale=3.998,
        swiglu_limit=10.0,
        dense_inter_dim=12,
        hc_mult=2,
        hc_eps=1e-6,
        hc_magnitude=2.0,
        engram_layer_ids=[],
        engram_max_ngram=3,
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=8,
        engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
        engram_pad_id=2,
        engram_lookup_table_size=10,
        engram_fp8_embedding=False,
        engram_seed=0,
        layer_types=["indexed_attention", "sliding_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse", "sparse"],
        image_token_id=7,
        video_token_id=8,
    )
    base.update(kw)
    return Hy4Args(**base)


def _r(*shape, dtype=torch.float32):
    return torch.randn(*shape, dtype=dtype) * 0.5


def _hidden(args, b: int, s: int, device, seed: int = 7) -> torch.Tensor:
    torch.manual_seed(seed)
    return (torch.randn(b, s, args.dim, device=device) * 0.5).to(torch.bfloat16)


def _pos_ids(b: int, s: int, device) -> torch.Tensor:
    return torch.arange(s, device=device).repeat(b).reshape(b, s)


class TestLayeredKVCache:
    """Duck-typed LayeredKVCache container for paged tests.

    The pybind ``KVCache`` class itself is not constructible from Python; the
    per-layer groups are real ``LayerKVCache`` objects built with the pybind
    constructor so the bridge under test consumes production-shaped views.
    """

    def __init__(self, groups: List[List[Any]]):
        self._groups = groups
        tags: List[str] = []
        for layer_groups in groups:
            for group in layer_groups:
                if group.tag not in tags:
                    tags.append(group.tag)
        self.group_tags = tags

    @property
    def layer_count(self) -> int:
        return len(self._groups)

    def get_layer_cache_groups(self, layer_id: int) -> List[Any]:
        return self._groups[layer_id]


def build_paged_test_cache(
    args, tokens_per_block: int = 3, num_blocks: int = 8, device: str = "cpu"
) -> TestLayeredKVCache:
    """Per-layer opaque pools matching the hy4flash KV cache spec descriptors."""
    from rtp_llm.ops.compute_ops import LayerKVCache

    groups = []
    for layer_id in range(args.n_layers):
        layer_groups = []
        for tag in _layer_tags(args, layer_id):
            entry = _entry_elems(args, tag)
            pool_dtype = (
                torch.uint8
                if (bool(args.fp8_kv_cache) and tag in (HY_KV_TAG, SWA_KV_TAG))
                else torch.bfloat16
            )
            pool = torch.zeros(
                (num_blocks, tokens_per_block * entry),
                dtype=pool_dtype,
                device=device,
            )
            layer_groups.append(LayerKVCache(pool, tokens_per_block, layer_id, tag))
        groups.append(layer_groups)
    return TestLayeredKVCache(groups)


def build_paged_test_attention_inputs(
    request_token_counts: Sequence[int],
    tokens_per_block: int = 3,
    device: str = "cpu",
    first_block: int = 0,
    tags: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Tagged attention inputs whose block tables pre-allocate each request's
    final total length. Blocks are distinct per (tag, request)."""
    from rtp_llm.ops.compute_ops import PyAttentionInputs

    width = max(
        (int(math.ceil(count / tokens_per_block)) for count in request_token_counts),
        default=1,
    )
    inputs: Dict[str, Any] = {}
    for tag in tags if tags is not None else _ALL_TAGS[:3]:
        entry = PyAttentionInputs()
        table = torch.zeros(
            (len(request_token_counts), width), dtype=torch.int32, device=device
        )
        next_block = first_block
        for request_idx, count in enumerate(request_token_counts):
            needed = int(math.ceil(count / tokens_per_block))
            table[request_idx, :needed] = torch.tensor(
                range(next_block, next_block + needed), dtype=torch.int32
            )
            next_block += needed
        entry.kv_cache_kernel_block_id_device = table
        entry.kv_cache_kernel_block_id = table.cpu()
        inputs[tag] = entry
    return inputs


@dataclass
class _FakeAttn:
    kv_cache_kernel_block_id_device: Any = None
    kv_cache_kernel_block_id: Any = None
    is_prefill: bool = False
    is_target_verify: bool = False
    is_cuda_graph: bool = False
    is_s_padded: bool = False
    input_lengths: Any = None
    input_lengths_device: Any = None
    prefix_lengths: Any = None
    prefix_lengths_device: Any = None
    sequence_lengths: Any = None
    sequence_lengths_plus_1_device: Any = None
    cu_seqlens: Any = None
    context_parallel_info: Any = None
    combo_position_ids: Any = None
    cache_store_inputs: Any = None


@dataclass
class _FakeMM:
    multimodal_features: Any = None
    mm_features_locs: Any = None


@dataclass
class _FakeInputs:
    input_ids: Any = None
    attention_inputs: Any = None
    combo_position_ids: Any = None
    engram_token_windows: Any = None
    multimodal_inputs: Any = None
    input_hiddens: Any = None
    cache_store_inputs: Any = None


def make_kernel_args(**kw) -> Hy4Args:
    """Production MLA/RoPE dimensions (kv_lora=512, rope=64) with compact width."""
    base = dict(
        dim=64,
        n_layers=2,
        vocab_size=64,
        norm_eps=1e-5,
        heads=32,
        swa_heads=64,
        q_lora_rank=96,
        kv_lora_rank=512,
        qk_nope=192,
        qk_rope=64,
        v_head=96,
        sliding_window=512,
        mrope_section=[12, 10, 10],
        rope_theta_indexed=1e7,
        rope_theta_sliding=1e4,
        layer_types=["sliding_attention", "indexed_attention"],
        mlp_layer_types=["dense", "dense"],
        engram_layer_ids=[],
    )
    base.update(kw)
    return Hy4Args(**base)


def make_dfly_args(n_layers: int = 2, num_speculative_tokens: int = 3, **kw):
    from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

    dfly_kw = dict(
        num_speculative_tokens=num_speculative_tokens,
        mask_token_id=7,
        target_kv_layers=[5, 9, 13, 17, 21][:n_layers],
        target_index_layers=[5, 9, 13, 17, 21][:n_layers],
        target_index_topk=4,
        context_local_window=0,
        enable_hidden_correction=True,
        mtp_fusion_mode="slot0",
    )
    dfly_kw.update(kw)
    base = dataclasses.asdict(
        _mini_args(
            n_layers=n_layers,
            layer_types=["indexed_attention"] * n_layers,
            mlp_layer_types=["dense"] * n_layers,
        )
    )
    base.update(dfly_kw)
    return Hy4DflyArgs(**base)


def make_dfly_layer_weights(args, layer_id: int, device: str = "cpu") -> Dict:
    heads = args.heads_for(layer_id)
    qk = args.qk_nope + args.qk_rope
    return {
        W.pre_ln_gamma: torch.ones(args.dim, device=device),
        W.post_ln_gamma: torch.ones(args.dim, device=device),
        W.hy4_q_a_w: _r(args.q_lora_rank, args.dim).to(device),
        W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank, device=device),
        W.hy4_q_b_w: _r(heads * qk, args.q_lora_rank).to(device),
        W.hy4_kv_a_w: _r(args.kv_lora_rank + args.qk_rope, args.dim).to(device),
        W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank, device=device),
        W.hy4_kv_kc: _r(heads * args.qk_nope * args.kv_lora_rank).to(device),
        W.hy4_kv_vc: _r(heads * args.v_head * args.kv_lora_rank).to(device),
        W.hy4_gate_w: _r(heads * args.v_head, args.dim).to(device),
        W.hy4_o_w: _r(args.dim, heads * args.v_head).to(device),
        W.hy4_post_proj_norm: torch.ones(args.dim, device=device),
        W.hy4_attn_sink: _r(heads).to(device),
        W.hy4_dense_w1: _r(args.dense_inter_dim, args.dim).to(device),
        W.hy4_dense_w2: _r(args.dim, args.dense_inter_dim).to(device),
        W.hy4_dense_w3: _r(args.dense_inter_dim, args.dim).to(device),
    }


def make_dfly_global_weights(args, vocab: int = 32, device: str = "cpu") -> Dict:
    from rtp_llm.models_py.modules.hy4flash.dfly import DflyW

    inter = args.dim
    return {
        W.embedding: _r(vocab, args.dim).to(device),
        W.final_ln_gamma: torch.ones(args.dim, device=device),
        DflyW.FUSION_EH_PROJ: _r(args.dim, 2 * args.dim).to(device),
        DflyW.FUSION_ENORM: torch.ones(args.dim, device=device),
        DflyW.FUSION_HNORM: torch.ones(args.dim, device=device),
        DflyW.FUSION_GATE: _r(args.dim).to(device),
        DflyW.CORR_GATE_PROJ: _r(inter, 2 * args.dim).to(device),
        DflyW.CORR_UP_PROJ: _r(inter, 2 * args.dim).to(device),
        DflyW.CORR_DOWN_PROJ: _r(args.dim, inter).to(device),
        DflyW.CORR_HIDDEN_NORM: torch.ones(args.dim, device=device),
        DflyW.CORR_EMBED_NORM: torch.ones(args.dim, device=device),
        DflyW.CONF_WEIGHT: _r(1, args.dim).to(device),
        DflyW.CONF_BIAS: _r(1).to(device),
    }


def make_attn_weights(
    args: Hy4Args,
    layer_id: int = 0,
    device: str = "cpu",
    seed: int = 0,
    sink_scale: float = 0.5,
) -> Dict:
    torch.manual_seed(seed)
    heads = args.heads_for(layer_id)
    qk = args.qk_nope + args.qk_rope

    def r(*shape):
        return torch.randn(*shape, device=device) * 0.05

    return {
        W.hy4_q_a_w: r(args.q_lora_rank, args.dim).to(torch.bfloat16),
        W.mla_q_a_ln_gamma: torch.ones(args.q_lora_rank, device=device),
        args.q_b_key(layer_id): r(heads * qk, args.q_lora_rank).to(torch.bfloat16),
        W.hy4_kv_a_w: r(args.kv_lora_rank + args.qk_rope, args.dim).to(torch.bfloat16),
        W.mla_kv_a_ln_gamma: torch.ones(args.kv_lora_rank, device=device),
        W.hy4_kv_kc: r(heads * args.qk_nope * args.kv_lora_rank).to(torch.bfloat16),
        W.hy4_kv_vc: r(heads * args.v_head * args.kv_lora_rank).to(torch.bfloat16),
        args.gate_key(layer_id): r(heads * args.v_head, args.dim).to(torch.bfloat16),
        args.o_key(layer_id): r(args.dim, heads * args.v_head).to(torch.bfloat16),
        W.hy4_post_proj_norm: torch.ones(args.dim, device=device),
        W.hy4_attn_sink: torch.randn(heads, device=device) * sink_scale,
    }


def make_indexer_weights(args: Hy4Args, device: str = "cpu", seed: int = 11) -> Dict:
    torch.manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, device=device) * 0.05

    return {
        W.hy4_indexer_wq: r(
            args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
        ).to(torch.bfloat16),
        W.hy4_indexer_head_w: r(args.indexer_heads, args.dim).to(torch.bfloat16),
        W.hy4_indexer_wk: r(args.indexer_head_dim, args.dim).to(torch.bfloat16),
        W.hy4_indexer_token_norm: torch.ones(args.indexer_head_dim, device=device),
        W.hy4_indexer_kv_proj: r(args.indexer_head_dim, args.indexer_head_dim),
        W.hy4_indexer_kgate: r(args.indexer_head_dim, args.indexer_head_dim),
        W.hy4_indexer_key_norm: torch.ones(args.indexer_head_dim, device=device),
        W.hy4_indexer_ape: r(args.indexer_compress_ratio, args.indexer_head_dim),
    }


def make_engram_args(**kw) -> Hy4Args:
    base = dict(
        dim=32,
        norm_eps=1e-5,
        hc_mult=2,
        hc_eps=1e-6,
        hc_magnitude=2.0,
        engram_layer_ids=[],
        engram_max_ngram=3,
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=8,
        engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
        engram_pad_id=2,
        engram_lookup_table_size=10,
        engram_fp8_embedding=True,
        engram_seed=0,
    )
    base.update(kw)
    return Hy4Args(**base)


def make_engram_weights(args: Hy4Args, device: str = "cpu", seed: int = 3) -> Dict:
    n, c = args.hc_mult, args.dim
    head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
    flat_dim = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
    n_head = (args.engram_max_ngram - 1) * args.engram_n_head_per_ngram
    torch.manual_seed(seed)

    def r(*shape):
        return (torch.randn(*shape) * 0.5).to(device)

    return {
        "value_proj_w": r(c, flat_dim),
        "value_proj_b": r(c),
        "key_projs": [r(c, flat_dim) for _ in range(n)],
        "key_biases": [r(c) for _ in range(n)],
        "norm_key": [torch.ones(c, device=device) for _ in range(n)],
        "norm_query": [torch.ones(c, device=device) for _ in range(n)],
        "head_norms": [torch.ones(head_dim, device=device) for _ in range(n_head)],
        "pre_gamma": torch.ones(c, device=device),
        "per_hc_scales": [r(c) for _ in range(n)],
    }


def banked_reducer(bank: list):
    """Capture stub: appends partial to bank and returns it unreduced."""

    def reducer(t):
        bank.append(t)
        return t

    return reducer


def replay_reducer(bank: list):
    """Replay stub: sums the peer partial previously banked in matching order."""

    def reducer(t):
        return t + bank.pop(0)

    return reducer


def sum_banked_reducer(bank: list):
    """Rank-0 replay stub for tp > 2: sums all banked peer partials."""

    def reducer(t):
        total = t
        while bank:
            total = total + bank.pop(0)
        return total

    return reducer


def make_fake_model_weights(
    args: Hy4Args,
    quant_fp8: bool = True,
    device: str = "cpu",
    *,
    fp8_attn: bool = True,
):
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    def r(*shape):
        return _r(*shape).to(device)

    mw = ModelWeights(args.n_layers, device, torch.bfloat16)
    mw.global_weights[W.embedding] = r(args.vocab_size, args.dim).to(torch.bfloat16)
    mw.global_weights[W.final_ln_gamma] = torch.ones(args.dim, device=device)
    mw.global_weights[W.hy4_hc_head_fn] = r(args.hc_mult, args.hc_mult * args.dim)
    mw.global_weights[W.hy4_hc_head_base] = r(args.hc_mult)
    mw.global_weights[W.hy4_hc_head_scale] = r(1)

    for layer_id in range(args.n_layers):
        raw = mw.weights[layer_id]
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        raw[W.hy4_q_a_w] = r(args.q_lora_rank, args.dim).to(torch.bfloat16)
        raw[W.mla_q_a_ln_gamma] = torch.ones(args.q_lora_rank, device=device)
        raw[W.hy4_kv_a_w] = r(args.kv_lora_rank + args.qk_rope, args.dim).to(
            torch.bfloat16
        )
        raw[W.mla_kv_a_ln_gamma] = torch.ones(args.kv_lora_rank, device=device)
        raw[W.hy4_kv_kc] = r(heads * args.qk_nope * args.kv_lora_rank).to(
            torch.bfloat16
        )
        raw[W.hy4_kv_vc] = r(heads * args.v_head * args.kv_lora_rank).to(torch.bfloat16)
        raw[W.hy4_post_proj_norm] = torch.ones(args.dim, device=device)
        raw[W.hy4_attn_sink] = r(heads)
        raw[W.pre_ln_gamma] = torch.ones(args.dim, device=device)
        raw[W.post_ln_gamma] = torch.ones(args.dim, device=device)
        for k_fn, k_base, k_scale in (
            (W.hy4_hc_attn_fn, W.hy4_hc_attn_base, W.hy4_hc_attn_scale),
            (W.hy4_hc_ffn_fn, W.hy4_hc_ffn_base, W.hy4_hc_ffn_scale),
        ):
            raw[k_fn] = r(2 * args.hc_mult, args.hc_mult * args.dim)
            raw[k_base] = r(2 * args.hc_mult)
            raw[k_scale] = r(2)
        trio = {
            args.q_b_key(layer_id): (heads * qk, args.q_lora_rank),
            args.gate_key(layer_id): (heads * args.v_head, args.dim),
            args.o_key(layer_id): (args.dim, heads * args.v_head),
        }
        scale_keys = (
            {
                W.hy4_q_b_w: W.hy4_q_b_s,
                W.hy4_o_w: W.hy4_o_s,
                W.hy4_gate_w: W.hy4_gate_s,
            }
            if fp8_attn
            else {}
        )
        for name, (out_d, in_d) in trio.items():
            if quant_fp8 and layer_id != 0 and name in scale_keys:
                kernel = r(out_d, in_d).to(torch.float8_e4m3fn)
                scale = r(max(1, out_d // 128), max(1, in_d // 128)).to(torch.bfloat16)
                raw[name] = kernel
                raw[scale_keys[name]] = scale
            else:
                raw[name] = r(out_d, in_d).to(torch.bfloat16)
        if args.is_indexed(layer_id):
            raw[W.hy4_indexer_wq] = r(
                args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
            ).to(torch.bfloat16)
            raw[W.hy4_indexer_head_w] = r(args.indexer_heads, args.dim).to(
                torch.bfloat16
            )
            raw[W.hy4_indexer_wk] = r(args.indexer_head_dim, args.dim).to(
                torch.bfloat16
            )
            raw[W.hy4_indexer_token_norm] = torch.ones(
                args.indexer_head_dim, device=device
            )
            raw[W.hy4_indexer_kv_proj] = r(args.indexer_head_dim, args.indexer_head_dim)
            raw[W.hy4_indexer_kgate] = r(args.indexer_head_dim, args.indexer_head_dim)
            raw[W.hy4_indexer_key_norm] = torch.ones(
                args.indexer_head_dim, device=device
            )
            raw[W.hy4_indexer_ape] = r(
                args.indexer_compress_ratio, args.indexer_head_dim
            )
        if args.is_sparse_mlp(layer_id):
            raw[W.moe_gate] = r(args.n_routed_experts, args.dim).to(torch.bfloat16)
            raw[W.e_score_correction_b] = r(args.n_routed_experts)
            if quant_fp8:
                raw[W.hy4_moe_gate_up_w] = r(
                    args.n_routed_experts,
                    2 * args.moe_inter_dim,
                    args.routed_expert_hidden,
                ).to(torch.float8_e4m3fn)
                raw[W.hy4_moe_gate_up_s] = r(args.n_routed_experts, 1, 1).to(
                    torch.bfloat16
                )
                raw[W.hy4_moe_down_w] = r(
                    args.n_routed_experts,
                    args.routed_expert_hidden,
                    args.moe_inter_dim,
                ).to(torch.float8_e4m3fn)
                raw[W.hy4_moe_down_s] = r(args.n_routed_experts, 1, 1).to(
                    torch.bfloat16
                )
            else:
                raw[W.hy4_moe_gate_up_w] = r(
                    args.n_routed_experts,
                    2 * args.moe_inter_dim,
                    args.routed_expert_hidden,
                ).to(torch.bfloat16)
                raw[W.hy4_moe_down_w] = r(
                    args.n_routed_experts,
                    args.routed_expert_hidden,
                    args.moe_inter_dim,
                ).to(torch.bfloat16)
            for name, shape in (
                (W.hy4_routed_expert_down_w, (args.routed_expert_hidden, args.dim)),
                (W.hy4_routed_expert_up_w, (args.dim, args.routed_expert_hidden)),
                (W.hy4_shared_w1, (args.moe_inter_dim, args.dim)),
                (W.hy4_shared_w2, (args.dim, args.moe_inter_dim)),
                (W.hy4_shared_w3, (args.moe_inter_dim, args.dim)),
            ):
                raw[name] = r(*shape).to(torch.bfloat16)
            raw[W.hy4_moe_norm] = torch.ones(args.dim, device=device)
        else:
            for name, shape in (
                (W.hy4_dense_w1, (args.dense_inter_dim, args.dim)),
                (W.hy4_dense_w2, (args.dim, args.dense_inter_dim)),
                (W.hy4_dense_w3, (args.dense_inter_dim, args.dim)),
            ):
                raw[name] = r(*shape).to(torch.bfloat16)
            raw[W.hy4_post_fc2_norm] = torch.ones(args.dim, device=device)
    return mw


def make_bf16_model_weights(args: Hy4Args, device: str = "cpu"):
    """Small-scale BF16 ModelWeights for production-width chunked prefill parity."""
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    def r(*shape, scale: float = 0.05):
        return (torch.randn(*shape, dtype=torch.float32, device=device) * scale).to(
            torch.bfloat16
        )

    def rf(*shape, scale: float = 0.05):
        return torch.randn(*shape, dtype=torch.float32, device=device) * scale

    mw = ModelWeights(args.n_layers, device, torch.bfloat16)
    mw.global_weights[W.embedding] = r(args.vocab_size, args.dim, scale=0.2)
    mw.global_weights[W.final_ln_gamma] = torch.ones(args.dim, device=device)
    mw.global_weights[W.hy4_hc_head_fn] = rf(args.hc_mult, args.hc_mult * args.dim)
    mw.global_weights[W.hy4_hc_head_base] = rf(args.hc_mult)
    mw.global_weights[W.hy4_hc_head_scale] = rf(1)

    for layer_id in range(args.n_layers):
        raw = mw.weights[layer_id]
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        raw[W.hy4_q_a_w] = r(args.q_lora_rank, args.dim)
        raw[W.mla_q_a_ln_gamma] = torch.ones(args.q_lora_rank, device=device)
        raw[W.hy4_kv_a_w] = r(args.kv_lora_rank + args.qk_rope, args.dim)
        raw[W.mla_kv_a_ln_gamma] = torch.ones(args.kv_lora_rank, device=device)
        raw[W.hy4_kv_kc] = r(heads * args.qk_nope * args.kv_lora_rank)
        raw[W.hy4_kv_vc] = r(heads * args.v_head * args.kv_lora_rank)
        raw[W.hy4_post_proj_norm] = torch.ones(args.dim, device=device)
        raw[W.hy4_attn_sink] = rf(heads, scale=0.1)
        raw[W.pre_ln_gamma] = torch.ones(args.dim, device=device)
        raw[W.post_ln_gamma] = torch.ones(args.dim, device=device)
        for k_fn, k_base, k_scale in (
            (W.hy4_hc_attn_fn, W.hy4_hc_attn_base, W.hy4_hc_attn_scale),
            (W.hy4_hc_ffn_fn, W.hy4_hc_ffn_base, W.hy4_hc_ffn_scale),
        ):
            raw[k_fn] = rf(2 * args.hc_mult, args.hc_mult * args.dim)
            raw[k_base] = rf(2 * args.hc_mult)
            raw[k_scale] = rf(2)
        raw[args.q_b_key(layer_id)] = r(heads * qk, args.q_lora_rank)
        raw[args.gate_key(layer_id)] = r(heads * args.v_head, args.dim)
        raw[args.o_key(layer_id)] = r(args.dim, heads * args.v_head)
        if args.is_indexed(layer_id):
            raw[W.hy4_indexer_wq] = r(
                args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
            )
            raw[W.hy4_indexer_head_w] = r(args.indexer_heads, args.dim)
            raw[W.hy4_indexer_wk] = r(args.indexer_head_dim, args.dim)
            raw[W.hy4_indexer_token_norm] = torch.ones(
                args.indexer_head_dim, device=device
            )
            raw[W.hy4_indexer_kv_proj] = rf(
                args.indexer_head_dim, args.indexer_head_dim
            )
            raw[W.hy4_indexer_kgate] = rf(args.indexer_head_dim, args.indexer_head_dim)
            raw[W.hy4_indexer_key_norm] = torch.ones(
                args.indexer_head_dim, device=device
            )
            raw[W.hy4_indexer_ape] = rf(
                args.indexer_compress_ratio, args.indexer_head_dim
            )
        if args.is_sparse_mlp(layer_id):
            raw[W.moe_gate] = r(args.n_routed_experts, args.dim)
            raw[W.e_score_correction_b] = rf(args.n_routed_experts)
            raw[W.hy4_moe_gate_up_w] = r(
                args.n_routed_experts,
                2 * args.moe_inter_dim,
                args.routed_expert_hidden,
            )
            raw[W.hy4_moe_down_w] = r(
                args.n_routed_experts,
                args.routed_expert_hidden,
                args.moe_inter_dim,
            )
            raw[W.hy4_routed_expert_down_w] = r(args.routed_expert_hidden, args.dim)
            raw[W.hy4_routed_expert_up_w] = r(args.dim, args.routed_expert_hidden)
            raw[W.hy4_shared_w1] = r(args.moe_inter_dim, args.dim)
            raw[W.hy4_shared_w2] = r(args.dim, args.moe_inter_dim)
            raw[W.hy4_shared_w3] = r(args.moe_inter_dim, args.dim)
            raw[W.hy4_moe_norm] = torch.ones(args.dim, device=device)
        else:
            raw[W.hy4_dense_w1] = r(args.dense_inter_dim, args.dim)
            raw[W.hy4_dense_w2] = r(args.dim, args.dense_inter_dim)
            raw[W.hy4_dense_w3] = r(args.dense_inter_dim, args.dim)
            raw[W.hy4_post_fc2_norm] = torch.ones(args.dim, device=device)
    return mw


class _FakeCfg(SimpleNamespace):
    pass


def make_fake_model_config(
    args: Hy4Args,
    ckpt_path: str = "/nonexistent",
    max_seq_len: int = 512,
):
    text = {
        "layer_types": args.layer_types,
        "mlp_layer_types": args.mlp_layer_types,
        "swa_num_attention_heads": args.swa_heads,
        "sliding_window": args.sliding_window,
        "rope_parameters": {
            "sliding_attention": {
                "mrope_section": args.mrope_section,
                "rope_theta": args.rope_theta_sliding,
            },
            "deepseek_sparse_attention": {
                "mrope_section": args.mrope_section,
                "rope_theta": args.rope_theta_indexed,
            },
        },
        "compressed_indexer_num_attention_heads": args.indexer_heads,
        "compressed_indexer_head_dim": args.indexer_head_dim,
        "compressed_indexer_group_topk": args.indexer_group_topk,
        "compressed_indexer_compress_ratio": args.indexer_compress_ratio,
        "index_topk": args.index_topk,
        "routed_expert_hidden_size": args.routed_expert_hidden,
        "swiglu_limit": args.swiglu_limit,
        "intermediate_size": args.dense_inter_dim,
        "engram_layer_ids": [layer + 1 for layer in args.engram_layer_ids],
        "engram_layer_head_vocab_sizes": {
            str(k): v for k, v in args.engram_head_vocab_sizes.items()
        },
        "engram_max_ngram_size": args.engram_max_ngram,
        "engram_n_head_per_ngram": args.engram_n_head_per_ngram,
        "engram_n_embed_per_ngram": args.engram_n_embed_per_ngram,
        "engram_pad_id": args.engram_pad_id,
        "engram_lookup_table_size": args.engram_lookup_table_size,
        "engram_fp8_embedding": args.engram_fp8_embedding,
        "engram_seed": args.engram_seed,
    }

    from rtp_llm.ops import KvCacheDataType

    attn_cfg = SimpleNamespace(
        head_num=args.heads,
        kv_head_num=args.heads,
        nope_head_dim=args.qk_nope,
        rope_head_dim=args.qk_rope,
        v_head_dim=args.v_head,
        q_lora_rank=args.q_lora_rank,
        kv_lora_rank=args.kv_lora_rank,
        kv_cache_dtype=(
            KvCacheDataType.FP8 if bool(args.fp8_kv_cache) else KvCacheDataType.BASE
        ),
    )
    return _FakeCfg(
        hidden_size=args.dim,
        num_layers=args.n_layers,
        vocab_size=args.vocab_size,
        layernorm_eps=args.norm_eps,
        expert_num=args.n_routed_experts,
        moe_k=args.n_activated_experts,
        moe_inter_size=args.moe_inter_dim,
        n_shared_experts=args.n_shared_experts,
        routed_scaling_factor=args.route_scale,
        hc_mult=args.hc_mult,
        hc_eps=args.hc_eps,
        capture_aux_hidden_layer_ids=(),
        attn_config=attn_cfg,
        hy4_config=text,
        ckpt_path=ckpt_path,
        max_seq_len=max_seq_len,
        mm_model_config=None,
        gen_num_per_cycle=0,
        is_mtp=False,
    )


class _TestRefKVCache:
    supports_direct_paged = False
    supports_split_kv = False
    supports_paged_indexer = False
    packed_plan = None
    K_max = None

    def __init__(self):
        self._kv: Dict[int, tuple] = {}
        self._idx: Dict[int, torch.Tensor] = {}

    def update(self, layer_id: int, latent: torch.Tensor, k_rope: torch.Tensor):
        prev = self._kv[layer_id] if layer_id in self._kv else None
        if prev is None:
            lat_f, rope_f = latent, k_rope
        else:
            lat_f = torch.cat([prev[0], latent], dim=1)
            rope_f = torch.cat([prev[1], k_rope], dim=1)
        self._kv[layer_id] = (lat_f, rope_f)
        return lat_f, rope_f

    def update_indexer(self, layer_id: int, token_keys: torch.Tensor):
        prev = self._idx[layer_id] if layer_id in self._idx else None
        full = token_keys if prev is None else torch.cat([prev, token_keys], dim=1)
        self._idx[layer_id] = full
        return full

    def kv_len(self, layer_id: int) -> int:
        return int(self._kv[layer_id][0].shape[1]) if layer_id in self._kv else 0

    def kv_lens(self, layer_id: int) -> Optional[int]:
        return self.kv_len(layer_id) if layer_id in self._kv else None


def write_fake_engram_ckpt(
    tmpdir: str,
    args: Hy4Args,
    layer_one_based: int = 2,
    *,
    lookup_vocab: bool = False,
    weight_scale: float = 1.0,
    bias_scale: float = 1.0,
    hc_scale_ones: bool = False,
) -> str:
    from safetensors.torch import save_file

    prefix = f"model.layers.{layer_one_based - 1}.engram_layer."
    n = args.hc_mult
    flat = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
    head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
    primes = [
        p for order in args.engram_head_vocab_sizes[layer_one_based] for p in order
    ]
    lookup_len = args.vocab_size if lookup_vocab else 10
    tensors = {
        prefix
        + "value_proj.weight": (_r(args.dim, flat) * weight_scale).to(torch.bfloat16),
        prefix + "value_proj.bias": (_r(args.dim) * bias_scale).to(torch.bfloat16),
        prefix
        + "multi_head_embedding.embedding.weight": (
            _r(sum(primes), head_dim) * weight_scale
        ).to(torch.bfloat16),
        prefix + "lookup_table": torch.arange(lookup_len, dtype=torch.int32),
        prefix
        + "unified_pre_gamma": (
            _r(args.dim) * weight_scale + (1.0 if hc_scale_ones else 0.0)
        ).to(torch.bfloat16),
    }
    for c in range(n):
        tensors[f"{prefix}key_projs.{c}.weight"] = (
            _r(args.dim, flat) * weight_scale
        ).to(torch.bfloat16)
        tensors[f"{prefix}key_projs.{c}.bias"] = (_r(args.dim) * bias_scale).to(
            torch.bfloat16
        )
        tensors[f"{prefix}norm_key.{c}.weight"] = torch.ones(args.dim)
        tensors[f"{prefix}norm_query.{c}.weight"] = torch.ones(args.dim)
        tensors[f"{prefix}unified_per_hc_scales.{c}"] = (
            _r(args.dim) * weight_scale + (1.0 if hc_scale_ones else 0.0)
        ).to(torch.bfloat16)
    for h in range(len(primes)):
        tensors[f"{prefix}lookup_per_head_norms.{h}.weight"] = torch.ones(head_dim)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(tmpdir, shard))
    with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: shard for k in tensors}}, f)
    return os.path.join(tmpdir, shard)


def make_engram_windows(
    full_ids: torch.Tensor, start: int, length: int
) -> torch.Tensor:
    """Host-side equivalent of EngramTokenHistory fillEngramTokenWindows."""
    ids = full_ids.reshape(-1).cpu()
    win = torch.full((length, 4), -1, dtype=torch.int32)
    for i in range(length):
        pos = start + i
        for lag in range(4):
            src = pos - lag
            if src >= 0:
                win[i, lag] = int(ids[src].item())
    return win


def make_mini_hy4_config_dict(num_layers: int = 6) -> dict:
    layer_types = [
        "deepseek_sparse_attention",
        "sliding_attention",
        "sliding_attention",
        "deepseek_sparse_attention",
        "sliding_attention",
        "deepseek_sparse_attention",
    ][:num_layers]
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "dtype": "bfloat16",
        "text_config": {
            "attention_bias": False,
            "bos_token_id": 120000,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_num_attention_heads": 16,
            "eos_token_id": 120025,
            "engram_fp8_embedding": True,
            "engram_layer_head_vocab_sizes": {
                "2": DEFAULT_MINI_PRIMES,
                "4": DEFAULT_MINI_PRIMES,
            },
            "engram_layer_ids": [2, 4],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "first_k_dense_replace": 1,
            "hc_eps": 1e-06,
            "hc_magnitude": 2.0,
            "hc_mult": 4,
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "kv_lora_rank": 512,
            "layer_types": layer_types,
            "learnable_sink_init": 0.0,
            "max_position_embeddings": 1048576,
            "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
            "moe_intermediate_size": 1536,
            "moe_router_enable_expert_bias": True,
            "moe_router_use_sigmoid": True,
            "n_routed_experts": 512,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "num_attention_heads": 32,
            "num_experts_per_tok": 16,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 32,
            "pad_token_id": 120002,
            "q_lora_rank": 1024,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {
                "sliding_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000,
                },
                "deepseek_sparse_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000000,
                },
            },
            "routed_expert_hidden_size": 1536,
            "routed_scaling_factor": 3.998,
            "sliding_window": 512,
            "swa_num_attention_heads": 64,
            "swa_qk_nope_head_dim": 192,
            "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 256,
            "swiglu_limit": 10.0,
            "tie_word_embeddings": False,
            "v_head_dim": 256,
            "vocab_size": 120832,
        },
        "vision_config": {
            "hidden_size": 1152,
            "num_hidden_layers": 2,
        },
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [1, 2, 3, 4, 5],
        "dfly_target_index_layer": [1, 2, 3, 4, 5],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
    }


def write_config_json(tmpdir: str, config: dict) -> str:
    path = os.path.join(tmpdir, "config.json")
    with open(path, "w") as f:
        f.write(json.dumps(config))
    return path


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def assert_bf16_ulp_bounded(
    test: unittest.TestCase,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    factor: float = 2**-6,
    msg: str = "drift exceeds one bf16 ulp — not the documented reduction-order relaxation",
) -> None:
    mism = got != ref
    if not mism.any():
        return
    diff = (got.float() - ref.float()).abs()[mism]
    rel = diff / ref.float().abs()[mism].clamp_min(1e-6)
    test.assertLess(rel.max().item(), factor, msg)


def capture_cuda_graph(capture_fn, *, warmup_fn=None):
    """Warm up on CUDA if needed, synchronize, then capture capture_fn()."""
    if warmup_fn is not None:
        warmup_fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = capture_fn()
    return graph, out


def make_fp8_kv_pool_and_deq(
    device: torch.device,
    total_slots: int,
    kv_lora: int = 512,
    rope_d: int = 64,
    scale: float = 0.15,
):
    """Pack random normalized BF16 KV slots into 656B FP8 + exact dequantized 576B pool."""
    from rtp_llm.models_py.modules.hy4flash import paged_kernels

    lat = (torch.randn(total_slots, kv_lora, device=device) * scale).to(torch.bfloat16)
    rp = (torch.randn(total_slots, rope_d, device=device) * scale).to(torch.bfloat16)
    kv_bf_raw = (
        torch.cat([lat, rp], dim=-1).view(total_slots, 1, kv_lora + rope_d).contiguous()
    )
    kv_fp8_u8 = paged_kernels.pack_mla_kv_fp8(lat, rp).view(total_slots, 1, 656)
    kv_f32 = kv_fp8_u8.view(-1, 656).view(torch.float32)
    lat_q = kv_fp8_u8.view(-1, 656)[:, :512].view(torch.float8_e4m3fn).float()
    sc = kv_f32[:, 128:132].repeat_interleave(128, dim=1)
    lat_deq = (lat_q * sc).to(torch.bfloat16)
    rp_deq = kv_fp8_u8.view(-1, 656).view(torch.bfloat16)[:, 264:328]
    kv_bf_deq = (
        torch.cat([lat_deq, rp_deq], dim=-1).view(total_slots, 1, 576).contiguous()
    )
    return kv_fp8_u8, kv_bf_deq, kv_bf_raw


def make_mla_layer_setup(
    device: torch.device,
    *,
    heads: int = 32,
    swa_heads: Optional[int] = None,
    dim: int = 128,
    q_lora_rank: int = 256,
    kv_lora_rank: int = 512,
    qk_nope: int = 192,
    qk_rope: int = 64,
    v_head: int = 256,
    sliding_window: int = 512,
    layer_type: str = "sliding_attention",
    fp8_kv_cache: bool = False,
    with_indexer: bool = False,
    indexer_heads: int = 8,
    indexer_group_topk: int = 64,
    indexer_compress_ratio: int = 4,
    index_topk: int = 2048,
    num_blocks: int = 24,
    tpb: int = 64,
    lw: Optional[Dict] = None,
):
    """Build (Hy4Args, lw, Hy4Rope, indexer_or_None, Hy4GatedMla, paged_kv_cache)."""
    from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
    from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
    from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

    eff_swa = heads if swa_heads is None else swa_heads
    args = Hy4Args(
        dim=dim,
        n_layers=1,
        vocab_size=64,
        heads=heads,
        swa_heads=eff_swa,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope=qk_nope,
        qk_rope=qk_rope,
        v_head=v_head,
        sliding_window=sliding_window,
        mrope_section=(12, 10, 10),
        layer_types=[layer_type],
        mlp_layer_types=["dense"],
        engram_layer_ids=[],
        indexer_heads=indexer_heads,
        indexer_head_dim=128,
        indexer_group_topk=indexer_group_topk,
        indexer_compress_ratio=indexer_compress_ratio,
        index_topk=index_topk,
        fp8_kv_cache=fp8_kv_cache,
    )
    rope = Hy4Rope(args)
    if lw is None:
        h_eff = args.heads_for(0)
        lw = {
            W.hy4_q_a_w: (torch.randn(q_lora_rank, dim, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(
                q_lora_rank, device=device, dtype=torch.bfloat16
            ),
            args.q_b_key(0): (
                torch.randn(h_eff * (qk_nope + qk_rope), q_lora_rank, device=device)
                * 0.05
            ).to(torch.bfloat16),
            W.hy4_kv_a_w: (
                torch.randn(kv_lora_rank + qk_rope, dim, device=device) * 0.05
            ).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: torch.ones(
                kv_lora_rank, device=device, dtype=torch.bfloat16
            ),
            W.hy4_kv_kc: (
                torch.randn(h_eff * qk_nope * kv_lora_rank, device=device) * 0.03
            ).to(torch.bfloat16),
            W.hy4_kv_vc: (
                torch.randn(h_eff * v_head * kv_lora_rank, device=device) * 0.03
            ).to(torch.bfloat16),
            args.gate_key(0): (
                torch.randn(h_eff * v_head, dim, device=device) * 0.05
            ).to(torch.bfloat16),
            args.o_key(0): (torch.randn(dim, h_eff * v_head, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: torch.ones(dim, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.randn(h_eff, device=device, dtype=torch.float32)
            * 0.4,
        }
        if with_indexer:
            lw.update(
                {
                    W.hy4_indexer_wq: (
                        torch.randn(indexer_heads * 128, q_lora_rank, device=device)
                        * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_indexer_head_w: (
                        torch.randn(indexer_heads, dim, device=device) * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_indexer_wk: (torch.randn(128, dim, device=device) * 0.05).to(
                        torch.bfloat16
                    ),
                    W.hy4_indexer_token_norm: torch.ones(
                        128, device=device, dtype=torch.bfloat16
                    ),
                    W.hy4_indexer_kv_proj: (
                        torch.randn(128, 128, device=device) * 0.05
                    ).to(torch.float32),
                    W.hy4_indexer_kgate: (
                        torch.randn(128, 128, device=device) * 0.05
                    ).to(torch.float32),
                    W.hy4_indexer_key_norm: torch.ones(
                        128, device=device, dtype=torch.float32
                    ),
                    W.hy4_indexer_ape: (
                        torch.randn(indexer_compress_ratio, 128, device=device) * 0.05
                    ).to(torch.float32),
                }
            )
    indexer = Hy4CompressedIndexer(args, lw, rope) if with_indexer else None
    mod = Hy4GatedMla(args, lw, 0, rope, indexer=indexer)
    kv = build_paged_test_cache(
        args, tokens_per_block=tpb, num_blocks=num_blocks, device=str(device)
    )
    return args, lw, rope, indexer, mod, kv
