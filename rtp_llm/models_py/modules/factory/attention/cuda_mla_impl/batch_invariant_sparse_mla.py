"""Fixed-order absorbed sparse MLA for the GLM-5.3 paged KV layout."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
    SparseMlaImpl,
    SparseMlaOp,
)
from rtp_llm.utils.model_weight import W


@triton.jit
def _head_bmm(
    X,
    WGT,
    OUT,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    XM: tl.constexpr,
    XH: tl.constexpr,
    XK: tl.constexpr,
    WH: tl.constexpr,
    WK: tl.constexpr,
    WN: tl.constexpr,
    OM: tl.constexpr,
    OH: tl.constexpr,
    ON: tl.constexpr,
):
    # Each head owns a separate [K, N] weight. Only M varies with batching.
    m = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    n = tl.program_id(1).to(tl.int64) * 64 + tl.arange(0, 64)
    head = tl.program_id(2).to(tl.int64)
    acc = tl.full((16, 64), 0, tl.float32)
    for start in range(0, K, 32):
        k = start + tl.arange(0, 32)
        a = tl.load(
            X + m[:, None] * XM + head * XH + k[None, :] * XK,
            (m[:, None] < rows) & (k[None, :] < K),
            0,
        )
        b = tl.load(
            WGT + head * WH + k[:, None] * WK + n[None, :] * WN,
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc = tl.dot(a, b, acc)
    tl.store(
        OUT + m[:, None] * OM + head * OH + n[None, :] * ON,
        acc,
        (m[:, None] < rows) & (n[None, :] < N),
    )


def _project_heads(x, weight, out):
    rows, heads, width = x.shape
    if (
        weight.shape != (heads, width, out.size(-1))
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
    ):
        raise ValueError(
            "GLM-5.3 absorbed MLA requires per-head BF16 projection weights"
        )
    if rows:
        _head_bmm[(triton.cdiv(rows, 16), triton.cdiv(out.size(-1), 64), heads)](
            x,
            weight,
            out,
            rows,
            width,
            out.size(-1),
            *x.stride(),
            *weight.stride(),
            *out.stride(),
            num_warps=4,
        )


@triton.jit
def _load_latent(record, valid, d, packed: tl.constexpr):
    if packed:
        # FP8 MLA records contain 512 E4M3 bytes, four FP32 scales and
        # 64 unquantized BF16 RoPE values. V uses just the latent prefix.
        bits = tl.load(record[:, None] + d[None, :], valid[:, None], 0)
        sf = (record + 512).to(tl.pointer_type(tl.float32))
        norms = tl.load(sf[:, None] + d[None, :] // 128, valid[:, None], 0)
        return (bits.to(tl.float8e4nv, bitcast=True).to(tl.float32) * norms).to(
            tl.bfloat16
        )
    else:
        ptr = record.to(tl.pointer_type(tl.bfloat16))
        return tl.load(ptr[:, None] + d[None, :], valid[:, None], 0)


@triton.jit
def _qk_scores(
    q_latent, q_rope, record, latent, valid, packed: tl.constexpr, scale: tl.constexpr
):
    if packed:
        rope_ptr = (record + 528).to(tl.pointer_type(tl.bfloat16))
    else:
        rope_ptr = record.to(tl.pointer_type(tl.bfloat16)) + 512
    r = tl.arange(0, 64)
    rope = tl.load(rope_ptr[:, None] + r[None, :], valid[:, None], 0)
    scores = tl.dot(q_latent, tl.trans(latent))
    scores = tl.dot(q_rope, tl.trans(rope), scores) * scale
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit
def _mla_score_tiles(
    Q,
    CACHE,
    SLOTS,
    LENGTHS,
    SCORES,
    heads: tl.constexpr,
    topk: tl.constexpr,
    scale: tl.constexpr,
    page_size: tl.constexpr,
    page_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    num_slots,
    packed: tl.constexpr,
):
    start = tl.program_id(0) * 32
    token = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2) * 16 + tl.arange(0, 16)
    count = tl.minimum(tl.load(LENGTHS + token), topk)
    if start < count:
        n = start + tl.arange(0, 32)
        slot = tl.load(SLOTS + token * topk + n, n < count, -1).to(tl.int64)
        valid = (slot >= 0) & (slot < num_slots)
        record = (
            CACHE + (slot // page_size) * page_stride + (slot % page_size) * slot_stride
        )
        d = tl.arange(0, 512)
        r = tl.arange(0, 64)
        qbase = Q + (token * heads + h[:, None]) * 576
        q_latent = tl.load(qbase + d[None, :], h[:, None] < heads, 0)
        q_rope = tl.load(qbase + 512 + r[None, :], h[:, None] < heads, 0)
        latent = _load_latent(record, valid, d, packed)
        scores = _qk_scores(q_latent, q_rope, record, latent, valid, packed, scale)
        tl.store(
            SCORES + (token * heads + h[:, None]) * topk + n[None, :],
            scores,
            (h[:, None] < heads) & (n[None, :] < topk),
        )


@triton.jit
def _mma_sum_32(prob):
    # Match the fused 16x32 QK MMA layout: adjacent pairs inside each lane,
    # then the lane and warp reductions at column distances 4, 2, 16, 8.
    lanes = tl.permute(tl.reshape(prob, (16, 2, 2, 2, 2, 2)), (0, 2, 1, 4, 3, 5))
    a, b = tl.split(lanes)
    a, b = tl.split(a + b)
    a, b = tl.split(a + b)
    a, b = tl.split(a + b)
    a, b = tl.split(a + b)
    return a + b


@triton.jit
def _paged_mla(
    Q,
    CACHE,
    SLOTS,
    LENGTHS,
    OUT,
    heads: tl.constexpr,
    topk: tl.constexpr,
    scale: tl.constexpr,
    page_size: tl.constexpr,
    page_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    num_slots,
    packed: tl.constexpr,
    SCORES=None,
    VALUE_WIDTH: tl.constexpr = 512,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * VALUE_WIDTH + tl.arange(0, VALUE_WIDTH)
    if SCORES is None:
        r = tl.arange(0, 64)
        qbase = Q + (token * heads + h[:, None]) * 576
        q_latent = tl.load(qbase + d[None, :], h[:, None] < heads, 0)
        q_rope = tl.load(qbase + 512 + r[None, :], h[:, None] < heads, 0)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    total = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, VALUE_WIDTH), tl.float32)
    count = tl.minimum(tl.load(LENGTHS + token), topk)
    for start in tl.range(0, count, 32):
        n = start + tl.arange(0, 32)
        slot = tl.load(SLOTS + token * topk + n, n < count, -1).to(tl.int64)
        valid = (slot >= 0) & (slot < num_slots)
        record = (
            CACHE + (slot // page_size) * page_stride + (slot % page_size) * slot_stride
        )
        latent = _load_latent(record, valid, d, packed)
        if SCORES is None:
            scores = _qk_scores(q_latent, q_rope, record, latent, valid, packed, scale)
        else:
            scores = tl.load(
                SCORES + (token * heads + h[:, None]) * topk + n[None, :],
                (h[:, None] < heads) & (n[None, :] < count),
                -float("inf"),
            )
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        base = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp(maximum - base)
        prob = tl.exp(scores - base[:, None])
        if SCORES is None:
            tile_sum = tl.sum(prob, axis=1)
        else:
            tile_sum = _mma_sum_32(prob)
        total = total * correction + tile_sum
        acc = acc * correction[:, None] + tl.dot(prob.to(tl.bfloat16), latent)
        maximum = next_max
    out = acc / tl.where(total > 0.0, total, 1.0)[:, None]
    tl.store(
        OUT + (token * heads + h[:, None]) * 512 + d[None, :], out, h[:, None] < heads
    )


class _PagedSparseMlaOp(SparseMlaOp):
    expects_paged_kv = True

    def forward(self, q, kv, topk_indices, kv_scale=None, layer_id=0):
        rows, heads, width = q.shape
        cache = kv.view(torch.uint8)
        if (
            width != 576
            or q.dtype != torch.bfloat16
            or cache.ndim != 3
            or cache.size(1) != self.token_per_block
            or cache.size(2) not in (656, 1152)
        ):
            raise ValueError("incompatible GLM-5.3 MLA query or paged KV cache")
        output = q.new_empty((rows, heads, 512))
        if rows:
            slots = self._convert_topk_indices_to_global(topk_indices).contiguous()
            query = q.contiguous()
            lengths = self.mla_params.expanded_seq_lens
            packed = cache.size(2) == 656
            layout = (
                heads,
                self.top_k,
                self.scale,
                self.token_per_block,
                cache.stride(0),
                cache.stride(1),
                cache.size(0) * self.token_per_block,
                packed,
            )
            head_tiles = triton.cdiv(heads, 16)
            programs = rows * head_tiles
            sm103 = torch.cuda.get_device_capability(q.device) == (10, 3)
            scores = None
            value_width = 512
            # The fused kernel has one CTA per row and head tile. When this
            # leaves SMs idle, distribute QK over key tiles and PV over values.
            # The final kernel still visits all 32-key tiles in sequence.
            if (
                sm103
                and 256 <= self.top_k <= 2048
                and programs <= 64
                and (packed or heads <= 16)
            ):
                scores = q.new_empty((rows, heads, self.top_k), dtype=torch.float32)
                _mla_score_tiles[(triton.cdiv(self.top_k, 32), rows, head_tiles)](
                    query, cache, slots, lengths, scores, *layout, num_warps=4
                )
                value_width = 16 if programs <= 4 else 32
            _paged_mla[(rows, head_tiles, 512 // value_width)](
                query,
                cache,
                slots,
                lengths,
                output,
                *layout,
                scores,
                value_width,
                num_warps=4,
                num_stages=1 if sm103 and packed and scores is None else 3,
            )
        return output


class BatchInvariantSparseMla(SparseMlaImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, fmha_impl=_PagedSparseMlaOp)
        # The same RoPE + KV writer handles chunked prefill and decode replay.
        self._fuse_qk_rope_cat_cache_mla = True

    def _refresh_paged_mqa_schedule_metadata(self, attn_inputs, forbid_realloc):
        # The fixed-tile indexer reads causal lengths directly in both phases.
        return

    def _apply_input_bmm(self, q, layer_id, out=None):
        if out is None:
            out = q.new_empty((*q.shape[:2], self.kv_lora_rank + self.rope_head_dim))
        _project_heads(
            q[..., : self.nope_head_dim],
            self.weights[layer_id][W.mla_kc],
            out[..., : self.kv_lora_rank],
        )
        out[..., self.kv_lora_rank :].copy_(q[..., self.nope_head_dim :])
        return out

    def _apply_output_bmm(self, attn_output, layer_id):
        weight = self.weights[layer_id][W.mla_vc]
        out = attn_output.new_empty((*attn_output.shape[:2], weight.size(-1)))
        _project_heads(attn_output, weight, out)
        return out
