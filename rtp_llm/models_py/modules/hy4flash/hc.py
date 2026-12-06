"""Hy4-flash iHC hyper-connection streams (eager, fp32 contract).

Reference math (independent transcription, hy_v4/modeling_hy_v4.py:605-667
in transformers PR #50903 @ c2ec850):

  flat  = streams [T, N, C] flattened to [T, N*C], fp32
  mixes = linear(flat, fn) * unweighted_rms(flat)
  pre   = sigmoid(pre_logits * pre_scale + pre_b) + eps          # [T, N]
  post  = magnitude * sigmoid(post_logits * post_scale + post_b) + eps
  out   = sum_c(pre_c * stream_c)                                 # [T, C]

The decoder layer combines a sublayer output S (fp32) as
  streams' = post[..., None] * S[..., None, :] + residual.
The final head collapses the streams with its own fn/base/scale.

P2 iHC fusion stage 1: the weighted-sum collapse (``ihc_apply_mix``), the
layer merge (``ihc_combine``) and the head (``ihc_head_fuse``) dispatch to
the vendored TileLang mhc kernels through ``hc_kernels`` when the
activation gates pass (bf16 CUDA streams, hc_mult=4, (hc*dim)%256==0,
no-grad). Gate miss keeps every eager body below byte-identical — that is
the CPU oracle contract.

P2 iHC fusion stage 2: the sublayer mixes chain (fp32 flat copy + GEMM +
inv-rms + sigmoid tails) additionally dispatches to the Triton
``ihc_pre_fuse`` kernel through ``hc_pre_kernel`` under the same gates —
the 100.7 MB fp32 flat materialization (and its equal-size ``square()``
transient) never exists on the kernel path. The eager fallback body is
unchanged; the kernel-path pre/post get the family bf16 tolerance, so the
stage-1 "post is always eager — bit-identical" pin is consciously
re-contracted in the stage-2 tests (see hc_pre_kernel's docstring).

R6 iHC epilogue fusion (stage 3, opt-in): ``combine`` can dispatch the
merge to the Triton ``ihc_post_merge`` kernel through
``ihc_epilogue_kernels`` (bit-exact vs the eager fp32 oracle — elementwise,
FMA disabled, no reductions) instead of the stage-1 TileLang
``mhc_post``+identity-comb route (3 launches + 64 B/token comb per call);
that dispatch is opt-in via the ``use_ihc_epilogue`` args flag (the
FlashMLA opt-in pattern; default off keeps the stage-1 behavior). In
addition, ``Hy4HyperHead`` asks the TileLang head kernel FIRST so the
eagerly computed fp32 mixes chain is skipped whenever the kernel path
runs (pure dispatch-order code motion — it was computed unconditionally
and discarded before; values identical, eager body verbatim on miss).
Gate misses keep every eager body below verbatim — the CPU oracle
contract.
"""

from typing import Dict

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel, ihc_epilogue_kernels
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.utils.model_weight import W


def _maybe_squeeze_hc_1d(t: torch.Tensor) -> torch.Tensor:
    """Undo the loader's generic 1-D "scale" -> [N, 1] promotion for HC
    scales (model_weight weight_module promotes any 1-D tensor whose
    checkpoint name contains "scale" BEFORE merge_fun, so hy4_hc_*_scale
    arrive as [2, 1] / hy4_hc_head_scale as [1, 1]). Local copy of the dsv4
    hc/utils helper — pure torch, kept local so the hy4flash package has no
    module-level cross-model import on the CPU path."""
    if t.dim() == 2 and t.shape[-1] == 1:
        return t.squeeze(-1)
    return t


def _inv_rms(flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference HYV4UnweightedRMSNorm: returns ONLY the inverse rms scalar
    ([..., 1], keepdim) — the linear mix is multiplied by this per-token
    normalization factor ("norm as residual"), not by a normed tensor."""
    return torch.rsqrt(flat.float().square().mean(dim=-1, keepdim=True) + eps).to(
        flat.dtype
    )


class Hy4HyperConnection:
    """One sublayer's stream gate (attn_hc / ffn_hc).

    ``lw`` is the per-layer weight dict keyed by W names
    (W.hy4_hc_{attn,ffn}_{fn,base,scale}); weights are fp32 by contract.
    """

    def __init__(self, args, lw: Dict, sublayer: str):
        self.n = args.hc_mult
        self.c = args.dim
        self.eps = args.hc_eps
        # The unweighted input RMS uses the model's rms_norm_eps (REF
        # modeling_hy_v4_flash.py:824: HYV4FlashUnweightedRMSNorm(eps=
        # config.rms_norm_eps)); the 1e-6 class default is never taken.
        self.norm_eps = args.norm_eps
        self.magnitude = args.hc_magnitude
        if sublayer == "attn":
            fn_key, base_key, scale_key = (
                W.hy4_hc_attn_fn,
                W.hy4_hc_attn_base,
                W.hy4_hc_attn_scale,
            )
        else:
            fn_key, base_key, scale_key = (
                W.hy4_hc_ffn_fn,
                W.hy4_hc_ffn_base,
                W.hy4_hc_ffn_scale,
            )
        self.fn = lw[fn_key].float()
        self.base = lw[base_key].float()
        # The loader delivers [2, 1] (generic "scale" promotion); normalize
        # to the 1-D [2] contract once (dsv4 factory precedent; unbind(0)
        # tolerated both shapes before, this is hygiene + stage-2 prep).
        self.scale = _maybe_squeeze_hc_1d(lw[scale_key].float())
        if self.fn.shape != (2 * self.n, self.n * self.c):
            raise ValueError(
                f"hy4 hc fn shape {tuple(self.fn.shape)} != {(2 * self.n, self.n * self.c)}"
            )

    def __call__(self, streams: torch.Tensor):
        """[T, N, C] or [B, S, N, C] -> (post [..., N], mixed [..., C]);
        fp32 interior. The reference flattens the trailing (N*C) axes
        (``hidden_streams.flatten(2)`` for the 4-D batched form)."""
        dtype = streams.dtype
        stream_dim = 2 if streams.dim() == 4 else 1
        pre, post = self._compute_pre_post(streams)
        out = (pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim).to(dtype)
        return post, out

    def _compute_pre_post(self, streams: torch.Tensor):
        if streams.dim() == 4:
            flat = streams.flatten(2).float()
        else:
            flat = streams.flatten(1).float()
        mixes = F.linear(flat, self.fn) * _inv_rms(flat, self.norm_eps)
        pre_b, post_b = self.base.split(self.n, dim=-1)
        pre_scale, post_scale = self.scale.unbind(0)
        pre_logits, post_logits = mixes.split(self.n, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.eps
        post = (
            self.magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.eps
        )
        return pre, post

    def forward_norm(self, streams: torch.Tensor, gamma: torch.Tensor, eps: float):
        """Fused ``(post, hy4_rmsnorm(mixed, gamma, eps))`` avoiding HBM
        round-trips of ``pre`` and ``mixed``."""
        fused = hc_pre_kernel.ihc_pre_mix_rmsnorm(
            streams,
            self.fn,
            self.scale,
            self.base,
            gamma,
            norm_eps=self.norm_eps,
            hc_eps=self.eps,
            rms_eps=eps,
            magnitude=self.magnitude,
            hc_mult=self.n,
        )
        if fused is not None:
            return fused
        pre, post = self._compute_pre_post(streams)
        stream_dim = 2 if streams.dim() == 4 else 1
        mixed = (
            (pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim).to(streams.dtype)
        )
        return post, hy4_rmsnorm(mixed, gamma, eps)

    @staticmethod
    def combine(
        post: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Reference layer merge: post-gated sublayer output + per-stream
        residual, computed in fp32 and cast back once.

        IN-PLACE contract (kernel path): when the kernel gates pass, the
        merge writes the merged streams back INTO the residual buffer and
        returns that same buffer (Triton ``ihc_post_merge``). Gate miss
        keeps the eager fp32 body below byte-identical.
        """
        dtype = residual.dtype
        merged = ihc_epilogue_kernels.ihc_post_merge(
            post,
            sublayer_out,
            residual,
            hc_mult=int(residual.shape[-2]),
        )
        if merged is not None:
            return merged
        merged = (
            post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2)
            + residual.float()
        )
        return merged.to(dtype)


class Hy4HyperHead:
    """Final stream collapse before the shared RMSNorm."""

    def __init__(self, args, gw: Dict):
        self.n = args.hc_mult
        self.eps = args.hc_eps
        # Same REF rule as Hy4HyperConnection: unweighted RMS eps is
        # config.rms_norm_eps (review 2026-11-19 P2; the iHC stage-1
        # adapter must pass THIS value as the kernel's rms_eps, not 1e-6
        # and not args.hc_eps — the two eps must not be swapped).
        self.norm_eps = args.norm_eps
        self.fn = gw[W.hy4_hc_head_fn].float()
        self.base = gw[W.hy4_hc_head_base].float()
        # Loader delivers [1, 1] (generic "scale" promotion); the kernel
        # wrapper normalizes via reshape(1), eager broadcasts either way.
        self.scale = _maybe_squeeze_hc_1d(gw[W.hy4_hc_head_scale].float())

    def __call__(self, streams: torch.Tensor) -> torch.Tensor:
        dtype = streams.dtype
        stream_dim = 2 if streams.dim() == 4 else 1
        if streams.dim() == 4:
            flat = streams.flatten(2).float()
        else:
            flat = streams.flatten(1).float()
        mixes = F.linear(flat, self.fn) * _inv_rms(flat, self.norm_eps)
        pre = torch.sigmoid(mixes * self.scale.float() + self.base) + self.eps
        out = (pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim)
        return out.to(dtype)

    def forward_norm(
        self, streams: torch.Tensor, gamma: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """Fused final stream collapse + final RMSNorm (2 PDL/GDC stream-split
        kernels on CUDA, with exact fallback to ``hy4_rmsnorm(self(streams))``)."""
        fused = hc_pre_kernel.ihc_head_rmsnorm(
            streams,
            self.fn,
            self.scale,
            self.base,
            gamma,
            norm_eps=self.norm_eps,
            hc_eps=self.eps,
            rms_eps=eps,
            hc_mult=self.n,
        )
        if fused is not None:
            return fused
        return hy4_rmsnorm(self(streams), gamma, eps)
