"""Hy4-flash iHC hyper-connection streams."""
from typing import Dict
import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel, ihc_epilogue_kernels
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.utils.model_weight import W
def _maybe_squeeze_hc_1d(t: torch.Tensor) -> torch.Tensor:
    'Undo the loader\'s generic 1-D "scale" -> [N, 1] promotion for HC'
    if t.dim() == 2 and t.shape[-1] == 1:
        return t.squeeze(-1)
    return t
def _inv_rms(flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    'Reference HYV4UnweightedRMSNorm: returns ONLY the inverse rms scalar'
    return torch.rsqrt(flat.float().square().mean(dim=-1, keepdim=True) + eps).to(flat.dtype)
class Hy4HyperConnection:
    "One sublayer's stream gate (attn_hc / ffn_hc)."
    def __init__(self, args, lw: Dict, sublayer: str):
        self.n = args.hc_mult
        self.c = args.dim
        self.eps = args.hc_eps
        self.norm_eps = args.norm_eps
        self.magnitude = args.hc_magnitude
        if sublayer == "attn":
            fn_key, base_key, scale_key = (W.hy4_hc_attn_fn, W.hy4_hc_attn_base, W.hy4_hc_attn_scale,)
        else:
            fn_key, base_key, scale_key = (W.hy4_hc_ffn_fn, W.hy4_hc_ffn_base, W.hy4_hc_ffn_scale,)
        self.fn = lw[fn_key].float()
        self.base = lw[base_key].float()
        self.scale = _maybe_squeeze_hc_1d(lw[scale_key].float())
        if self.fn.shape != (2 * self.n, self.n * self.c):
            raise ValueError(f"hy4 hc fn shape {tuple(self.fn.shape)} != {(2 * self.n, self.n * self.c)}")
    def __call__(self, streams: torch.Tensor):
        '[T, N, C] or [B, S, N, C] -> (post [..., N], mixed [..., C]);'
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
        post = (self.magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.eps)
        return pre, post
    def forward_norm(self, streams: torch.Tensor, gamma: torch.Tensor, eps: float):
        'Fused ``(post, hy4_rmsnorm(mixed, gamma, eps))`` avoiding HBM'
        fused = hc_pre_kernel.ihc_pre_mix_rmsnorm(streams, self.fn, self.scale, self.base, gamma,
            norm_eps=self.norm_eps, hc_eps=self.eps, rms_eps=eps, magnitude=self.magnitude, hc_mult=self.n,)
        if fused is not None:
            return fused
        pre, post = self._compute_pre_post(streams)
        stream_dim = 2 if streams.dim() == 4 else 1
        mixed = ((pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim).to(streams.dtype))
        return post, hy4_rmsnorm(mixed, gamma, eps)
    @staticmethod
    def combine(post: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        'Reference layer merge: post-gated sublayer output + per-stream'
        dtype = residual.dtype
        merged = ihc_epilogue_kernels.ihc_post_merge(post, sublayer_out, residual, hc_mult=int(residual.shape[-2]),)
        if merged is not None:
            return merged
        merged = (post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2) + residual.float())
        return merged.to(dtype)
class Hy4HyperHead:
    """Final stream collapse before the shared RMSNorm."""
    def __init__(self, args, gw: Dict):
        self.n = args.hc_mult
        self.eps = args.hc_eps
        self.norm_eps = args.norm_eps
        self.fn = gw[W.hy4_hc_head_fn].float()
        self.base = gw[W.hy4_hc_head_base].float()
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
    def forward_norm(self, streams: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        'Fused final stream collapse + final RMSNorm (2 PDL/GDC stream-split'
        fused = hc_pre_kernel.ihc_head_rmsnorm(streams, self.fn, self.scale, self.base, gamma, norm_eps=self.norm_eps,
            hc_eps=self.eps, rms_eps=eps, hc_mult=self.n,)
        if fused is not None:
            return fused
        return hy4_rmsnorm(self(streams), gamma, eps)
