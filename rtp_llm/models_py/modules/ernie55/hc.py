"""ERNIE-5.5 manifold-constrained hyper-connections (mHC).

Reference arithmetic (Megatron-Bridge ``modeling_ernie55/hyper_connection.py``):

Per token, streams ``X = [x_1..x_n]`` stored ``[..., n*C]`` (n = hc_mult = 4):

* ``proj = fp32(X) @ W^T``, ``W = mapping_proj.weight`` — the checkpoint
  stores it TRANSPOSED ``[n*C, n^2+2n]``, so ``W = ckpt.T`` (``[24, 16384]``);
* ``r = 1 / (||fp32(X)||_2 / sqrt(K) + eps)`` (eps OUTSIDE the sqrt);
* ``h = r * proj * [a_pre]*n ++ [a_post]*n ++ [a_res]*n^2 + bias`` — the
  checkpoint stores alpha_pre/alpha_post/alpha_res as SCALARS ``[1]``
  broadcast to n / n^2 entries;
* ``h_pre = sigmoid(h[:n]) + eps_h`` (1e-6), ``h_post = 2*sigmoid(h[n:2n])``;
* ``H_res = sinkhorn(h[2n:].view(n, n))``:
  ``M = softmax(logits, -1) + eps`` → column-normalize ``M/(colsum+eps)``
  → ``iters-1`` rounds of (row-normalize, column-normalize);
* layer input ``a = sum_j h_pre_j x_j`` (fp32);
* residual update ``x_i <- sum_j H_res[j,i] x_j + h_post_i * y`` in fp32,
  rounded once to the stream dtype.

The head contraction (``hc_head_base [n]``, ``hc_head_fn`` stored
``[n*C, n]`` = ``W.T`` with ``W = [n, n*C]``, ``hc_head_scale [1]``) reduces
the final streams to the single residual for the final norm via a
sigmoid-gated weighted sum (mcore ``learned_output_contract``).
"""

import math
from typing import Dict, NamedTuple, Tuple

import torch

from rtp_llm.utils.model_weight import W


class ErnieHcWeightKeys(NamedTuple):
    alpha_pre: str
    alpha_post: str
    alpha_res: str
    bias: str
    mapping: str


HC_WEIGHT_KEYS: Dict[str, ErnieHcWeightKeys] = {
    "attn": ErnieHcWeightKeys(
        alpha_pre=W.ernie_hc_attn_alpha_pre,
        alpha_post=W.ernie_hc_attn_alpha_post,
        alpha_res=W.ernie_hc_attn_alpha_res,
        bias=W.ernie_hc_attn_bias,
        mapping=W.ernie_hc_attn_mapping,
    ),
    "ffn": ErnieHcWeightKeys(
        alpha_pre=W.ernie_hc_ffn_alpha_pre,
        alpha_post=W.ernie_hc_ffn_alpha_post,
        alpha_res=W.ernie_hc_ffn_alpha_res,
        bias=W.ernie_hc_ffn_bias,
        mapping=W.ernie_hc_ffn_mapping,
    ),
}


def ernie_sinkhorn(logits: torch.Tensor, iterations: int, eps: float) -> torch.Tensor:
    """Sinkhorn-Knopp projection of ``[..., n, n]`` logits onto doubly
    stochastic matrices (plain autograd, REF ernie55_sinkhorn)."""
    matrix = logits.softmax(dim=-1) + eps
    matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    return matrix


class ErnieHyperConnection(torch.nn.Module):
    """One sublayer's mHC unit (attn or ffn slot).

    Reads its tensors from the framework ``ModelWeights`` layer dict at
    construction (``mw.weights[layer_id]``), following the dsv4 module
    convention.  ``tag`` selects the attn/ffn weight family.
    """

    def __init__(
        self, args, layer_weights, tag: str, stream_dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.n = args.hc_mult
        self.dim = args.dim
        self.width = self.n * args.dim
        self.sinkhorn_iterations = args.hc_sinkhorn_iters
        self.sinkhorn_eps = args.hc_eps
        self.h_eps = 1e-6
        self.norm_eps = args.hc_eps
        self.stream_dtype = stream_dtype

        if tag not in HC_WEIGHT_KEYS:
            raise ValueError(
                f"Unknown ERNIE mHC tag {tag!r}; expected one of {tuple(HC_WEIGHT_KEYS)}"
            )
        hc_keys = HC_WEIGHT_KEYS[tag]

        # checkpoint tensors: mapping_proj.weight stored [n*C, n^2+2n]
        # (transposed); alpha_* are [1] scalars; bias is [n^2+2n].
        mapping = layer_weights[hc_keys.mapping]
        assert mapping.shape == (
            self.width,
            self.n * self.n + 2 * self.n,
        ), f"mapping_proj {tuple(mapping.shape)} != {(self.width, self.n*self.n+2*self.n)}"
        self.mapping_weight = mapping.t().contiguous()  # [n^2+2n, n*C]
        self._mapping_t_f32 = self.mapping_weight.to(torch.float32).t()  # [n*C, n^2+2n]
        self.alpha_pre = layer_weights[hc_keys.alpha_pre].to(torch.float32)
        self.alpha_post = layer_weights[hc_keys.alpha_post].to(torch.float32)
        self.alpha_res = layer_weights[hc_keys.alpha_res].to(torch.float32)
        self.bias = layer_weights[hc_keys.bias].to(torch.float32)
        self._alpha_f32 = torch.cat(
            [
                self.alpha_pre.expand(self.n),
                self.alpha_post.expand(self.n),
                self.alpha_res.expand(self.n * self.n),
            ]
        ).contiguous()
        self.tag = tag

    def compute_mappings(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``x``: ``[..., n*C]`` streams; returns fp32 ``(h_pre, h_post, H_res)``."""
        n = self.n
        x_fp32 = x.to(torch.float32)
        proj = torch.matmul(x_fp32, self._mapping_t_f32)
        r = 1.0 / (
            x_fp32.norm(dim=-1, keepdim=True) / math.sqrt(self.width) + self.norm_eps
        )
        h = r * proj * self._alpha_f32 + self.bias
        h_pre = h[..., :n].sigmoid() + self.h_eps
        h_post = h[..., n : 2 * n].sigmoid() * 2
        h_res = ernie_sinkhorn(
            h[..., 2 * n :].reshape(*h.shape[:-1], n, n),
            self.sinkhorn_iterations,
            self.sinkhorn_eps,
        )
        return h_pre, h_post, h_res

    def aggregate(self, x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        """fp32 layer input ``sum_j h_pre_j x_j`` from ``[..., n*C]`` streams."""
        streams = x.view(*x.shape[:-1], self.n, self.dim)
        mixed = (streams.to(torch.float32) * h_pre.unsqueeze(-1)).sum(dim=-2)
        return mixed

    def residual_update(
        self,
        h_res: torch.Tensor,
        original_residual: torch.Tensor,
        h_post: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """``x_i <- sum_j H_res[j,i] x_j + h_post_i * y`` (fp32, round once)."""
        streams = original_residual.view(
            *original_residual.shape[:-1], self.n, self.dim
        )
        residual = streams.to(torch.float32)
        # mixed[i] = sum_j H_res[j, i] * x_j
        mixed = torch.einsum("...ji,...jc->...ic", h_res, residual)
        output = h_post.unsqueeze(-1) * y.to(torch.float32).unsqueeze(-2)
        out = output + mixed
        return out.reshape(*original_residual.shape).to(self.stream_dtype)


class ErnieHcHead(torch.nn.Module):
    """Learned stream contraction: streams ``[..., n*C]`` → ``[..., C]``.

    Checkpoint: ``hc_head_fn`` stored ``[n*C, n]`` = ``W.T`` with
    ``W = [n, n*C]``; ``hc_head_base [n]``; ``hc_head_scale [1]``.
    Semantics (mcore ``learned_output_contract``, verified against
    NVIDIA/Megatron-LM main megatron/core/transformer/hyper_connection.py):

    ``rsqrt = rsqrt(mean(x_f32^2 over n*C) + eps)``
    ``mixes = (x_f32 @ W^T) * rsqrt``              → ``[..., n]``
    ``pre = sigmoid(mixes * scale + base) + eps``
    ``y = sum_n pre_n * x_n``
    """

    def __init__(
        self,
        fn_t: torch.Tensor,
        base: torch.Tensor,
        scale: torch.Tensor,
        dim: int,
        n: int,
    ):
        super().__init__()
        self.weight = fn_t.t().contiguous()  # [n, n*C]
        self._weight_t_f32 = self.weight.to(torch.float32).t()  # [n*C, n]
        self.base = base.to(torch.float32)
        self.scale = scale.to(torch.float32).reshape(())
        self.n = n
        self.dim = dim
        self.eps = 1e-6

    def head(self, streams: torch.Tensor) -> torch.Tensor:
        # streams [..., n, C] or [..., n*C]
        if (
            streams.is_cuda
            and self._weight_t_f32.is_cuda
            and streams.stride(-1) == 1
            and (
                (
                    streams.ndim >= 2
                    and streams.shape[-2:] == (self.n, self.dim)
                    and streams.stride(-2) == self.dim
                    and (streams.ndim == 2 or streams.is_contiguous())
                )
                or (
                    streams.shape[-1] == self.n * self.dim
                    and (streams.ndim <= 2 or streams.is_contiguous())
                )
            )
        ):
            from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
                ernie_hc_head_contract,
            )

            return ernie_hc_head_contract(
                streams,
                self._weight_t_f32,
                self.base,
                self.scale,
                hc_eps=self.eps,
                n=self.n,
                dim=self.dim,
            )
        if streams.shape[-1] == self.n * self.dim:
            streams = streams.view(*streams.shape[:-1], self.n, self.dim)
        out_dtype = streams.dtype
        x = streams.to(torch.float32)
        flat = x.reshape(*x.shape[:-2], self.n * self.dim)
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
        mixes = torch.matmul(flat, self._weight_t_f32) * rsqrt
        pre = torch.sigmoid(mixes * self.scale + self.base) + self.eps
        out = (x * pre.unsqueeze(-1)).sum(dim=-2)
        return out.to(out_dtype)
