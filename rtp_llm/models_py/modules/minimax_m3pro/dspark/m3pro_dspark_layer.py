"""Real dense/SWA draft layer for MiniMax-M3 Pro DSpark.

Ported from MiniMax-M3.1's minimax_m31_dspark_layer.py, adapted to the M3 Pro
draft: GQA 128/1 with head_dim 256 (M3.1 used 64/4 with head_dim 128), and
projections built from the checkpoint's native MXFP8 recipe
(F8_E4M3 + U8 scale [N, K/32]) via M3ProMXFP8Linear instead of the
LinearFactory MXFP8 path.  The caller supplies already-fused context features
and an explicit attention mask/window contract. This module does not guess
auxiliary normalization, target feature capture boundaries, query alignment,
or CP cache ownership.
"""

import logging

import flashinfer
import torch
import triton
import triton.language as tl
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.modules.minimax_m3pro.dense_mlp import M3ProDenseMLP
from rtp_llm.models_py.modules.minimax_m3pro.dspark.dspark_gemma_rope import (
    dspark_gemma_qk_norm_rope,
    dspark_rope_inv_freq,
)
from rtp_llm.models_py.modules.minimax_m3pro.dspark.dspark_swa import (
    DSparkGemmaRMSNorm,
    commit_paged_gqa_kv,
    paged_gqa_swa,
)

# Layer weight dict keys (populated by MiniMaxM3ProDSparkWeight registration).
QKV_WEIGHT = "minimax_m3pro_dspark.qkv_weight"
QKV_SCALE = "minimax_m3pro_dspark.qkv_scale"
O_WEIGHT = "minimax_m3pro_dspark.o_weight"
O_SCALE = "minimax_m3pro_dspark.o_scale"
GATE_WEIGHT = "minimax_m3pro_dspark.gate_weight"
GATE_SCALE = "minimax_m3pro_dspark.gate_scale"
UP_WEIGHT = "minimax_m3pro_dspark.up_weight"
UP_SCALE = "minimax_m3pro_dspark.up_scale"
DOWN_WEIGHT = "minimax_m3pro_dspark.down_weight"
DOWN_SCALE = "minimax_m3pro_dspark.down_scale"
INPUT_NORM = "minimax_m3pro_dspark.input_norm"
POST_NORM = "minimax_m3pro_dspark.post_norm"
Q_NORM = "minimax_m3pro_dspark.q_norm"
K_NORM = "minimax_m3pro_dspark.k_norm"

# M3ProDenseMLP reads its projections from these fixed keys.
_M3PRO_DENSE_MLP_KEYS = {
    GATE_WEIGHT: "minimax_m3pro.dense_gate_weight",
    GATE_SCALE: "minimax_m3pro.dense_gate_scale",
    UP_WEIGHT: "minimax_m3pro.dense_up_weight",
    UP_SCALE: "minimax_m3pro.dense_up_scale",
    DOWN_WEIGHT: "minimax_m3pro.dense_down_weight",
    DOWN_SCALE: "minimax_m3pro.dense_down_scale",
}


@triton.jit
def _add_mask_proposal_rows(
    HIDDEN, MLP, LENS, OUT, WIDTH: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = row % WIDTH < tl.load(LENS + row // WIDTH)
    lhs = tl.load(HIDDEN + row.to(tl.int64) * DIM + col, mask=col < DIM, other=0).to(
        tl.float32
    )
    rhs = tl.load(MLP + row.to(tl.int64) * DIM + col, mask=col < DIM, other=0).to(
        tl.float32
    )
    tl.store(
        OUT + row.to(tl.int64) * DIM + col,
        tl.where(valid, lhs + rhs, 0).to(OUT.dtype.element_ty),
        mask=col < DIM,
    )


def _add_and_mask_proposals(
    hidden: torch.Tensor, mlp: torch.Tensor, query_lens: torch.Tensor, width: int
) -> torch.Tensor:
    rows, dim = hidden.shape
    output = torch.empty_like(hidden)
    _add_mask_proposal_rows[(rows,)](
        hidden,
        mlp,
        query_lens,
        output,
        WIDTH=width,
        DIM=dim,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=8,
    )
    return output.view(query_lens.shape[0], width, dim)


@triton.jit
def _add_post_norm(
    HIDDEN,
    OUTPUT,
    WEIGHT,
    RESIDUAL,
    NORM,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * DIM + col
    lhs = tl.load(HIDDEN + offset, col < DIM, other=0).to(tl.float32)
    rhs = tl.load(OUTPUT + offset, col < DIM, other=0).to(tl.float32)
    # Match torch.add's BF16 output before the existing FP32 RMS reduction.
    residual = (lhs + rhs).to(tl.bfloat16)
    tl.store(RESIDUAL + offset, residual, col < DIM)
    x = residual.to(tl.float32)
    weight = tl.load(WEIGHT + col, col < DIM, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    tl.store(NORM + offset, (x * inv) * (1.0 + weight), col < DIM)


def _fused_add_post_norm(hidden, output, post_norm):
    rows, dim = hidden.shape
    if (
        not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or output.shape != hidden.shape
        or output.dtype != torch.bfloat16
        or output.device != hidden.device
        or not hidden.is_contiguous()
        or not output.is_contiguous()
        or dim <= 0
        or dim > 16384
        or post_norm.weight.dtype != torch.bfloat16
        or post_norm.weight.device != hidden.device
        or not post_norm.weight.is_contiguous()
    ):
        residual = hidden + output
        return residual, post_norm(residual)
    residual = torch.empty_like(hidden)
    norm = torch.empty_like(hidden)
    if rows:
        block = triton.next_power_of_2(dim)
        _add_post_norm[(rows,)](
            hidden,
            output,
            post_norm.weight,
            residual,
            norm,
            dim,
            post_norm.eps,
            block,
            num_warps=4 if block <= 1024 else 8,
            enable_fp_fusion=False,
        )
    return residual, norm


class MiniMaxM3ProDSparkLayer(nn.Module):
    """One loaded MXFP8 projection + BF16 GQA SWA + dense SwiGLU-OAI layer."""

    def __init__(self, config, parallelism, weights, hw_kernel_config=None):
        super().__init__()
        self.tp_size = parallelism.get_attn_tp_size()
        attn = config.attn_config
        self.heads, self.kv_heads = attn.head_num, attn.kv_head_num
        self.dim = attn.size_per_head
        if self.dim not in (128, 256) or self.heads % self.kv_heads:
            raise ValueError(
                "M3 Pro DSpark draft layer requires GQA with head_dim 128/256"
            )
        self.q_size, self.kv_size = self.heads * self.dim, self.kv_heads * self.dim
        self.rope_dim = attn.rope_config.dim
        self.rope_theta = attn.rope_config.base
        if self.rope_dim != 64:
            raise ValueError("M3 Pro DSpark draft layer requires rotary_dim=64")

        from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import (
            M3ProMXFP8Linear,
        )

        # Fused QKV: checkpoint q/k/v projections are [N_i, K] MXFP8 pairs
        # merged along dim 0 at load time; the split below matches q/kv sizes.
        self.qkv_proj = M3ProMXFP8Linear(weights[QKV_WEIGHT], weights[QKV_SCALE])
        self.o_proj = M3ProMXFP8Linear(weights[O_WEIGHT], weights[O_SCALE])
        # Commit has no Q consumer. Slice the loaded tensor, not a copy, and
        # avoid computing/discarding 128 Q heads for each committed feature row.
        self.kv_proj = M3ProMXFP8Linear(
            weights[QKV_WEIGHT][self.q_size :],
            weights[QKV_SCALE][self.q_size :],
        )
        self.input_norm = DSparkGemmaRMSNorm(
            weights[INPUT_NORM], config.layernorm_eps
        )
        self.post_norm = DSparkGemmaRMSNorm(
            weights[POST_NORM], config.layernorm_eps
        )
        self.q_norm = DSparkGemmaRMSNorm(weights[Q_NORM], config.layernorm_eps)
        self.k_norm = DSparkGemmaRMSNorm(weights[K_NORM], config.layernorm_eps)
        self.register_buffer(
            "rope_inv_freq",
            dspark_rope_inv_freq(
                float(self.rope_theta), weights[Q_NORM].device, self.rope_dim
            ),
            persistent=False,
        )
        mlp_weights = {
            target: weights[source] for source, target in _M3PRO_DENSE_MLP_KEYS.items()
        }
        self.mlp = M3ProDenseMLP(
            mlp_weights,
            config.inter_size,
            alpha=config.swiglu_alpha,
            limit=config.swiglu_limit,
        )

    def _rope(self, q, k, positions):
        flashinfer.apply_rope_pos_ids_inplace(
            q,
            k,
            positions,
            rotary_dim=self.rope_dim,
            interleave=False,
            rope_theta=self.rope_theta,
        )

    def project_context_kv(self, features, positions, *, input_scales=None):
        """Project the same fused context features independently at each layer.

        No layer input norm or attention/MLP is applied to these features.
        The M3 Pro path quantizes the BF16 features inside M3ProMXFP8Linear;
        ``input_scales`` is accepted and ignored for interface compatibility.
        Cache ownership/mapping remains the caller's job.
        """
        if features.ndim != 2 or positions.shape != (features.shape[0],):
            raise ValueError("context features/positions must be [T,H] and [T]")
        if input_scales is not None:
            logging.getLogger(__name__).warning(
                "M3 Pro DSpark context projection quantizes internally; "
                "ignoring caller-supplied input scales"
            )
        if features.shape[0] == 0:
            empty = torch.empty(
                0, self.kv_heads, self.dim, dtype=torch.bfloat16, device=features.device
            )
            return empty, empty
        kv = self.kv_proj(features)
        k, v = kv.split(self.kv_size, dim=-1)
        k = self.k_norm(k.reshape(-1, self.dim)).view(-1, self.kv_heads, self.dim)
        # The paged writer and CP stack accept this interleaved row stride.
        v = v.reshape(-1, self.kv_heads, self.dim)
        # FlashInfer accepts independent Q/K head counts, including zero Q
        # heads. Only K rotates; no dummy Q allocation proportional to tokens.
        empty_q = k.new_empty(k.shape[0], 0, self.dim)
        self._rope(empty_q, k, positions)
        return k, v

    def commit(
        self, features, positions, cache, slot_ids, valid_mask, *, input_scales=None
    ):
        k, v = self.project_context_kv(features, positions, input_scales=input_scales)
        commit_paged_gqa_kv(k, v, cache, slot_ids, valid_mask)

    def forward(
        self,
        hidden,
        positions,
        cache,
        block_table,
        context_lens,
        query_lens,
        *,
        causal: bool,
        window_left: int,
    ):
        """Run query-block math; transient tail KV never overwrites history.

        Feature commit replaces tail rows before they become accepted history.
        Temporary proposal KV is not published to the PD cache store.
        """
        batch, width, hidden_dim = hidden.shape
        if batch == 0:
            return hidden
        residual = hidden.reshape(-1, hidden_dim)
        qkv = self.qkv_proj(self.input_norm(residual))
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        # Query Q/K retain FP32 normalization through RoPE in the demo.
        # Context injection intentionally keeps its separate BF16 K-norm path.
        q, k = dspark_gemma_qk_norm_rope(
            q.reshape(-1, self.heads, self.dim),
            k.reshape(-1, self.kv_heads, self.dim),
            self.q_norm.weight,
            self.k_norm.weight,
            positions.reshape(-1),
            eps=self.q_norm.eps,
            rope_theta=self.rope_theta,
            rotary_dim=self.rope_dim,
            inv_freq=self.rope_inv_freq,
        )
        # The M3 Pro draft (head_dim 256) uses the generic Triton SWA kernel;
        # the M3.1 FA4 fast path is 128-only and intentionally not ported.
        attention = paged_gqa_swa
        query_v = v.reshape(batch, width, self.kv_heads, self.dim)
        query_v = query_v.contiguous()
        output = attention(
            q.view(batch, width, self.heads, self.dim).contiguous(),
            k.view(batch, width, self.kv_heads, self.dim).contiguous(),
            query_v,
            cache,
            block_table,
            context_lens,
            query_lens,
            causal=causal,
            window_left=window_left,
        )
        output = self.o_proj(output.reshape(batch * width, self.q_size))
        if self.tp_size > 1:
            output = all_reduce(output, group=Group.TP)
        hidden, post_norm = _fused_add_post_norm(residual, output, self.post_norm)
        return _add_and_mask_proposals(hidden, self.mlp(post_norm), query_lens, width)
