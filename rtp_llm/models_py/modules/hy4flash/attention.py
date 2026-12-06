"""Hy4-flash gated MLA attention (direct-paged)."""

import logging
import operator
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as flash_mla_decode
from rtp_llm.models_py.modules.hy4flash import (
    attention_softmax_kernels,
    fused_kv_write,
    ihc_epilogue_kernels,
    mla_materialize,
    swa_folded_mla,
)
from rtp_llm.models_py.modules.hy4flash._utils import get_overlap_stream_state
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.utils.model_weight import W

_K_ROPE_STUB_CACHE_MAX = 64
_ATTN_FP8_SCALE_KEYS = {
    W.hy4_q_b_w: W.hy4_q_b_s,
    W.hy4_gate_w: W.hy4_gate_s,
    W.hy4_o_w: W.hy4_o_s,
}
_FP8_RUNTIME_OK: Dict[int, bool] = {}


def _attn_fp8_runtime_ok(device: torch.device) -> bool:
    """SM90+ and DeepGEMM + FP8 quant kernel availability (cached per device)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _FP8_RUNTIME_OK[idx] if idx in _FP8_RUNTIME_OK else None
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.is_available() and not torch.version.hip:
            major, _ = torch.cuda.get_device_capability(idx)
            if major >= 9:
                from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
                    has_deep_gemm,
                )
                from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                    requant_weight_ue8m0,
                    sgl_per_token_group_quant_fp8,
                )

                ok = bool(
                    has_deep_gemm()
                    and callable(requant_weight_ue8m0)
                    and callable(sgl_per_token_group_quant_fp8)
                )
    except Exception:
        ok = False
    _FP8_RUNTIME_OK[idx] = ok
    return ok


def attn_fp8_usable(kernel: torch.Tensor, scale: Optional[torch.Tensor]) -> bool:
    "Whether a 2-D block-128 FP8 attention projection can execute natively"
    if scale is None or not torch.is_tensor(kernel) or not torch.is_tensor(scale):
        return False
    if not kernel.is_cuda or not scale.is_cuda:
        return False
    if kernel.dtype != torch.float8_e4m3fn or kernel.dim() != 2 or scale.dim() != 2:
        return False
    n, k = int(kernel.shape[0]), int(kernel.shape[1])
    if n < 128 or k < 128 or (n % 128) != 0 or (k % 128) != 0:
        return False
    if tuple(scale.shape) != (n // 128, k // 128):
        return False
    return _attn_fp8_runtime_ok(kernel.device)


def _prepare_fp8_linear(kernel: torch.Tensor, scale: Optional[torch.Tensor]):
    "Prepare an attention linear weight for native DeepGEMM FP8 execution"
    if scale is not None and attn_fp8_usable(kernel, scale):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )

        use_ue8m0 = bool(is_deep_gemm_e8m0_used())
        if use_ue8m0:
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import requant_weight_ue8m0

            w_fp8, w_s = requant_weight_ue8m0(
                kernel.contiguous(), scale.float().contiguous()
            )
        else:
            w_fp8 = kernel.contiguous()
            w_s = scale.float().contiguous()
        return w_fp8, (w_fp8, w_s, use_ue8m0)
    if scale is not None and kernel.dtype == torch.float8_e4m3fn:
        rows, cols = int(kernel.shape[0]), int(kernel.shape[1])
        s = (
            scale.float()
            .repeat_interleave(128, dim=0)[:rows]
            .repeat_interleave(128, dim=1)[:, :cols]
        )
        return (kernel.float() * s).to(torch.bfloat16), None
    return kernel, None


def _dequant_fp8_or_keep(
    weight: torch.Tensor,
    scale: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a block-128 FP8 weight on-the-fly for eager/grad fallback."""
    if weight.dtype != torch.float8_e4m3fn:
        return weight
    if scale is None:
        return weight.to(dtype)
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    s = (
        scale.float()
        .repeat_interleave(128, dim=0)[:rows]
        .repeat_interleave(128, dim=1)[:, :cols]
    )
    return (weight.float() * s).to(dtype)


def _linear_fp8_or_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    fp8_meta,
    raw_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    "Execute ``x @ weight.T`` natively via DeepGEMM ``fp8_gemm_nt`` when"
    if (
        fp8_meta is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not x.requires_grad
    ):
        w_fp8, w_s, use_ue8m0 = fp8_meta
        batch_shape = x.shape[:-1]
        k = int(x.shape[-1])
        n = int(w_fp8.shape[0])
        x_2d = x.reshape(-1, k).contiguous()
        m = int(x_2d.shape[0])
        if m == 0:
            return torch.empty((*batch_shape, n), dtype=torch.bfloat16, device=x.device)
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_gemm_nt
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )

        x_fp8, x_s = sgl_per_token_group_quant_fp8(
            x_2d,
            group_size=128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=use_ue8m0,
        )
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fp8_gemm_nt(
            (x_fp8, x_s),
            (w_fp8, w_s),
            out,
            disable_ue8m0_cast=not use_ue8m0,
        )
        return out.view(*batch_shape, n)
    if weight.dtype == torch.float8_e4m3fn:
        scale = (
            raw_scale
            if raw_scale is not None
            else (
                fp8_meta[1] if fp8_meta is not None and not bool(fp8_meta[2]) else None
            )
        )
        weight = _dequant_fp8_or_keep(weight, scale, x.dtype)
    return F.linear(x, weight)


def _linear_fp8_prequant(
    x_fp8: torch.Tensor,
    x_s: torch.Tensor,
    fp8_meta: tuple,
    batch_shape: tuple,
) -> torch.Tensor:
    """Execute DeepGEMM FP8 linear directly from pre-quantized ``(x_fp8, x_s)``."""
    w_fp8, w_s, use_ue8m0 = fp8_meta
    m = int(x_fp8.shape[0])
    n = int(w_fp8.shape[0])
    if m == 0:
        return torch.empty((*batch_shape, n), dtype=torch.bfloat16, device=x_fp8.device)
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_gemm_nt

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
    fp8_gemm_nt(
        (x_fp8, x_s),
        (w_fp8, w_s),
        out,
        disable_ue8m0_cast=not use_ue8m0,
    )
    return out.view(*batch_shape, n)


class OracleKVCache:
    """In-memory reference KV cache for unit and oracle attention tests."""

    cp_plan: Optional[Any] = None
    K_max: Optional[int] = None
    supports_direct_paged: bool = False
    supports_split_kv: bool = False
    supports_paged_indexer: bool = False
    sequential_indexer_positions: bool = False

    def is_sequential_indexer_pos(self, pos: Optional[torch.Tensor]) -> bool:
        return False

    def swa_needs_cur_kv(self, layer_id: int) -> bool:
        return False

    def __init__(self):
        self.latent: Dict[int, torch.Tensor] = {}
        self.rope: Dict[int, torch.Tensor] = {}
        self.token_keys: Dict[int, torch.Tensor] = {}
        self.indexer_position_ids: Optional[torch.Tensor] = None

    def kv_lens(self, layer_id) -> Optional[torch.Tensor]:
        return None

    def update(self, layer_id, k_latent, k_rope):
        if layer_id in self.latent:
            self.latent[layer_id] = torch.cat([self.latent[layer_id], k_latent], dim=1)
            self.rope[layer_id] = torch.cat([self.rope[layer_id], k_rope], dim=1)
        else:
            self.latent[layer_id] = k_latent
            self.rope[layer_id] = k_rope
        return (self.latent[layer_id], self.rope[layer_id])

    def update_indexer(self, layer_id, token_keys):
        if layer_id in self.token_keys:
            self.token_keys[layer_id] = torch.cat(
                [self.token_keys[layer_id], token_keys], dim=1
            )
        else:
            self.token_keys[layer_id] = token_keys
        return self.token_keys[layer_id]

    def kv_len(self, layer_id) -> int:
        return 0 if layer_id not in self.latent else self.latent[layer_id].shape[1]


class Hy4GatedMla:
    def __init__(self, args, lw: Dict, layer_id: int, rope: Hy4Rope, indexer=None):
        self.args = args
        self.layer_id = layer_id
        self.layer_type = args.layer_types[layer_id]
        self.heads = args.heads_for(layer_id)
        self.tp_size = int(args.tp_size or 1)
        self.tp_rank = int(args.tp_rank or 0)
        self.tp_all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.nope = args.qk_nope
        self.rope_dim = args.qk_rope
        self.v = args.v_head
        self.q_lora = args.q_lora_rank
        self.kv_lora = args.kv_lora_rank
        self.eps = args.norm_eps
        self.window = args.sliding_window
        self.rope = rope
        self.indexer = indexer
        self.is_shared_indexer = bool(args.is_shared_indexer(layer_id))
        self._has_shared_indexers = any(
            args.is_shared_indexer(i)
            for i in range(min(args.n_layers, len(args.layer_types)))
        )
        self.q_a = lw[W.hy4_q_a_w]
        self.q_a_ln = lw[W.mla_q_a_ln_gamma]
        qa_s = lw[W.hy4_q_a_s] if W.hy4_q_a_s in lw else None
        q_b_key = args.q_b_key(layer_id)
        qb_s_key = (
            _ATTN_FP8_SCALE_KEYS[q_b_key] if q_b_key in _ATTN_FP8_SCALE_KEYS else None
        )
        self.q_b, self._q_b_fp8 = _prepare_fp8_linear(
            lw[q_b_key],
            lw[qb_s_key] if (qb_s_key is not None and qb_s_key in lw) else None,
        )
        self.kv_a = lw[W.hy4_kv_a_w]
        self.kv_a_ln = lw[W.mla_kv_a_ln_gamma]
        kva_s = lw[W.hy4_kv_a_s] if W.hy4_kv_a_s in lw else None
        self._q_kv_a = None
        self._q_kv_a_fp8 = None
        self._q_kv_a_out_cols = self.q_lora + self.kv_lora + self.rope_dim
        self._q_a_s_raw = qa_s
        self._kv_a_s_raw = kva_s
        self._q_kv_a_ptrs = None
        qkv_pair_ok = (
            self.q_a.is_cuda
            and self.kv_a.is_cuda
            and self.q_a.dim() == 2
            and self.kv_a.dim() == 2
            and int(self.q_a.shape[1]) == int(self.kv_a.shape[1])
            and self.q_lora in (512, 1024, 2048)
            and self.kv_lora == 512
            and self.rope_dim == 64
            and int(self.q_a.shape[0]) == self.q_lora
            and int(self.kv_a.shape[0]) == self.kv_lora + self.rope_dim
        )
        if (
            qkv_pair_ok
            and qa_s is not None
            and kva_s is not None
            and qa_s.is_cuda
            and kva_s.is_cuda
            and self.q_a.dtype == torch.float8_e4m3fn
            and self.kv_a.dtype == torch.float8_e4m3fn
            and (self.q_lora % 128) == 0
            and attn_fp8_usable(self.q_a, qa_s)
            and _attn_fp8_runtime_ok(self.kv_a.device)
        ):
            kv_rows = int(self.kv_a.shape[0])
            kv_pad_rows = ((kv_rows + 127) // 128) * 128
            pad, dim = kv_pad_rows - kv_rows, int(self.kv_a.shape[1])
            if tuple(kva_s.shape) == (kv_pad_rows // 128, dim // 128):
                kva_pad = (
                    torch.cat(
                        [
                            self.kv_a,
                            torch.zeros(
                                (pad, dim),
                                dtype=self.kv_a.dtype,
                                device=self.kv_a.device,
                            ),
                        ],
                        dim=0,
                    )
                    if pad > 0
                    else self.kv_a
                )
                _, self._q_kv_a_fp8 = _prepare_fp8_linear(
                    torch.cat([self.q_a, kva_pad], dim=0).contiguous(),
                    torch.cat([qa_s, kva_s], dim=0).contiguous(),
                )
        if self._q_kv_a_fp8 is None and (
            (qa_s is not None and self.q_a.dtype == torch.float8_e4m3fn)
            or (kva_s is not None and self.kv_a.dtype == torch.float8_e4m3fn)
        ):
            self.q_a, _ = _prepare_fp8_linear(self.q_a, qa_s)
            self.kv_a, _ = _prepare_fp8_linear(self.kv_a, kva_s)
        if (
            self._q_kv_a_fp8 is None
            and qkv_pair_ok
            and self.q_a.dtype == torch.bfloat16
            and self.kv_a.dtype == torch.bfloat16
        ):
            self._q_kv_a = torch.cat([self.q_a, self.kv_a], dim=0).contiguous()
            self.q_a = self._q_kv_a[: self.q_lora]
            self.kv_a = self._q_kv_a[self.q_lora :]
            self._q_kv_a_ptrs = (self.q_a.data_ptr(), self.kv_a.data_ptr())
        self.kc = lw[W.hy4_kv_kc].view(self.heads, self.nope, self.kv_lora)
        self.vc = lw[W.hy4_kv_vc].view(self.heads, self.v, self.kv_lora)
        gate_key = args.gate_key(layer_id)
        gate_s_key = (
            _ATTN_FP8_SCALE_KEYS[gate_key] if gate_key in _ATTN_FP8_SCALE_KEYS else None
        )
        self.gate_w, self._gate_fp8 = _prepare_fp8_linear(
            lw[gate_key],
            lw[gate_s_key] if (gate_s_key is not None and gate_s_key in lw) else None,
        )
        o_key = args.o_key(layer_id)
        o_s_key = _ATTN_FP8_SCALE_KEYS[o_key] if o_key in _ATTN_FP8_SCALE_KEYS else None
        self.o_w, self._o_fp8 = _prepare_fp8_linear(
            lw[o_key], lw[o_s_key] if (o_s_key is not None and o_s_key in lw) else None
        )
        self.post_norm = (
            lw[W.hy4_post_proj_norm] if W.hy4_post_proj_norm in lw else None
        )
        self.sink = lw[W.hy4_attn_sink].float()
        self._sink_pad: Optional[torch.Tensor] = None
        self._sink_pad_src_ptr: int = 0
        if self.sink.is_cuda and (self.heads % 64) != 0:
            kh = ((self.heads + 63) // 64) * 64
            self._sink_pad = F.pad(self.sink, (0, kh - self.heads), value=float("inf"))
            self._sink_pad_src_ptr = self.sink.data_ptr()
        self._qkv_idx_proj = None
        self._qkv_idx_ptrs = None
        self._idx_hw_dim = 0
        self._idx_k_dim = 0
        self._qb_idx_q = None
        self._qb_idx_ptrs = None
        if self.indexer is not None and not self.is_shared_indexer:
            is_tok_idx = bool(self.indexer.is_token_indexer)
            idx_k_w = self.indexer.wk if is_tok_idx else self.indexer.token_key_w
            idx_hw = self.indexer.head_w
            if (
                self._q_kv_a is not None
                and idx_hw.is_cuda
                and idx_k_w.is_cuda
                and idx_hw.dtype == torch.bfloat16
                and idx_k_w.dtype == torch.bfloat16
                and idx_hw.dim() == 2
                and idx_k_w.dim() == 2
                and idx_hw.shape[1] == self._q_kv_a.shape[1]
                and idx_k_w.shape[1] == self._q_kv_a.shape[1]
            ):
                hw_rows = int(idx_hw.shape[0])
                k_rows = int(idx_k_w.shape[0])
                self._qkv_idx_proj = torch.cat(
                    [self._q_kv_a, idx_hw, idx_k_w], dim=0
                ).contiguous()
                self._idx_hw_dim = hw_rows
                self._idx_k_dim = k_rows
                self._qkv_idx_ptrs = (
                    self.q_a.data_ptr(),
                    self.kv_a.data_ptr(),
                    idx_hw.data_ptr(),
                    idx_k_w.data_ptr(),
                )
            idx_wq = self.indexer.wq_b if is_tok_idx else self.indexer.query_w
            if (
                self._q_b_fp8 is None
                and self.q_b.is_cuda
                and idx_wq.is_cuda
                and self.q_b.dtype == torch.bfloat16
                and idx_wq.dtype == torch.bfloat16
                and self.q_b.dim() == 2
                and idx_wq.dim() == 2
                and self.q_b.shape[1] == idx_wq.shape[1]
            ):
                self._qb_idx_q = torch.cat([self.q_b, idx_wq], dim=0).contiguous()
                self._qb_idx_ptrs = (self.q_b.data_ptr(), idx_wq.data_ptr())
        self.scale = (self.nope + self.rope_dim) ** -0.5
        self.use_flash_mla_decode = True
        self.use_fused_kv_write = True
        self._kv_rope_fused = False
        self._k_rope_stubs = {}

    def _wants_pre_gate_fp8(self) -> bool:
        return bool(
            (self._gate_fp8 is not None and bool(self._gate_fp8[2]))
            or (self._q_kv_a_fp8 is not None and bool(self._q_kv_a_fp8[2]))
        )

    def _eval_q_kv_a(
        self,
        hidden: torch.Tensor,
        *,
        pre_gate_fp8: Optional[tuple] = None,
    ) -> Optional[torch.Tensor]:
        if (
            self._q_kv_a_fp8 is None
            or not hidden.is_cuda
            or hidden.dtype != torch.bfloat16
            or hidden.requires_grad
        ):
            return None
        if pre_gate_fp8 is not None and bool(self._q_kv_a_fp8[2]):
            out = _linear_fp8_prequant(
                pre_gate_fp8[0], pre_gate_fp8[1], self._q_kv_a_fp8, hidden.shape[:-1]
            )
            return out[..., : self._q_kv_a_out_cols].contiguous()
        out = _linear_fp8_or_bf16(hidden, self._q_kv_a_fp8[0], self._q_kv_a_fp8)
        return out[..., : self._q_kv_a_out_cols].contiguous()

    def _project(
        self,
        hidden: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        *,
        pre_gate_fp8: Optional[tuple] = None,
    ):
        "hidden [B, S, C] -> q [B, S, H, qk], gate [B, S, H, v], latent"
        B, S, C = hidden.shape
        use_qkv_fp8 = (
            self._q_kv_a_fp8 is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and not hidden.requires_grad
        )
        use_qkv_cat = use_qkv_fp8 or (
            self._q_kv_a is not None
            and self._q_kv_a_ptrs == (self.q_a.data_ptr(), self.kv_a.data_ptr())
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        fused_kv_row = None
        q_fp8_pair = None
        if use_qkv_cat:
            qkv = (
                self._eval_q_kv_a(hidden, pre_gate_fp8=pre_gate_fp8)
                if use_qkv_fp8
                else F.linear(hidden, self._q_kv_a)
            )
            if cos is not None and sin is not None and self.use_fused_kv_write:
                want_q_fp8 = (
                    self.indexer is None
                    and self._q_b_fp8 is not None
                    and bool(self._q_b_fp8[2])
                    and not hidden.requires_grad
                )
                fused = fused_kv_write.fused_qkv_norm_rope(
                    qkv,
                    self.q_a_ln,
                    self.kv_a_ln,
                    cos,
                    sin,
                    q_lora=self.q_lora,
                    kv_lora=self.kv_lora,
                    rope_dim=self.rope_dim,
                    eps=self.eps,
                    return_q_fp8_ue8m0=want_q_fp8,
                )
                if fused is not None:
                    q_out, fused_kv_row = fused
                    if want_q_fp8:
                        q_fp8_pair = q_out
                        q_resid = None
                    else:
                        q_resid = q_out
            if fused_kv_row is None:
                q_raw, compressed_kv = qkv.split(
                    [self.q_lora, self.kv_lora + self.rope_dim], dim=-1
                )
                q_resid = hy4_rmsnorm(q_raw, self.q_a_ln, self.eps)
        else:
            q_a_w = self.q_a
            kv_a_w = self.kv_a
            if q_a_w.dtype == torch.float8_e4m3fn and self._q_a_s_raw is not None:
                q_a_w, _ = _prepare_fp8_linear(q_a_w, self._q_a_s_raw)
            if kv_a_w.dtype == torch.float8_e4m3fn and self._kv_a_s_raw is not None:
                kv_a_w, _ = _prepare_fp8_linear(kv_a_w, self._kv_a_s_raw)
            q_resid = hy4_rmsnorm(F.linear(hidden, q_a_w), self.q_a_ln, self.eps)
            compressed_kv = F.linear(hidden, kv_a_w)
        if q_fp8_pair is not None:
            q = _linear_fp8_prequant(
                q_fp8_pair[0], q_fp8_pair[1], self._q_b_fp8, (B, S)
            ).view(B, S, self.heads, -1)
        else:
            q = _linear_fp8_or_bf16(q_resid, self.q_b, self._q_b_fp8).view(
                B, S, self.heads, -1
            )
        if (
            pre_gate_fp8 is not None
            and self._gate_fp8 is not None
            and bool(self._gate_fp8[2])
            and not hidden.requires_grad
        ):
            gate = _linear_fp8_prequant(
                pre_gate_fp8[0], pre_gate_fp8[1], self._gate_fp8, (B, S)
            ).view(B, S, self.heads, self.v)
        else:
            gate = _linear_fp8_or_bf16(hidden, self.gate_w, self._gate_fp8).view(
                B, S, self.heads, self.v
            )
        if fused_kv_row is not None:
            self._kv_rope_fused = True
            latent, k_rope = fused_kv_row.split([self.kv_lora, self.rope_dim], dim=-1)
            return q, gate, latent, k_rope, q_resid
        fused_row = None
        if cos is not None and sin is not None and self.use_fused_kv_write:
            fused_row = fused_kv_write.fused_kv_norm_rope(
                compressed_kv, self.kv_a_ln, cos, sin, eps=self.eps
            )
        self._kv_rope_fused = fused_row is not None
        if fused_row is not None:
            latent, k_rope = fused_row.split([self.kv_lora, self.rope_dim], dim=-1)
        else:
            latent, k_rope = compressed_kv.split([self.kv_lora, self.rope_dim], dim=-1)
            latent = hy4_rmsnorm(latent, self.kv_a_ln, self.eps)
        return q, gate, latent, k_rope, q_resid

    def _k_rope_stub(self, B: int, S: int, ref: torch.Tensor) -> torch.Tensor:
        "Zero-head k placeholder for the fused path's q-only rope call:"
        key = (B, S)
        stub = self._k_rope_stubs[key] if key in self._k_rope_stubs else None
        if stub is None or stub.dtype != ref.dtype or stub.device != ref.device:
            if len(self._k_rope_stubs) >= _K_ROPE_STUB_CACHE_MAX:
                self._k_rope_stubs.clear()
            stub = ref.new_empty(B, S, 0, self.rope_dim)
            self._k_rope_stubs[key] = stub
        return stub

    def _rope_qk(self, q_rot, k_rope, cos, sin, B: int, S: int):
        "The pre-cache rope call. Eager path: the joint q+k"
        if self._kv_rope_fused:
            q_rot_r, _ = apply_hy4_rope(q_rot, self._k_rope_stub(B, S, q_rot), cos, sin)
            return q_rot_r, k_rope
        k_rot = k_rope.unsqueeze(2)
        q_rot_r, k_rot_r = apply_hy4_rope(
            q_rot, k_rot.expand(B, S, 1, self.rope_dim), cos, sin
        )
        return q_rot_r, k_rot_r.squeeze(2)

    def _expand_kv(self, latent: torch.Tensor, k_rope: torch.Tensor):
        "[B, K, kv_lora] + [B, K, rope] -> key [B, H, K, qk], value"
        B, K, _ = latent.shape
        k_nope = torch.einsum("bkl,hol->bhko", latent, self.kc)
        value = torch.einsum("bkl,hvl->bhkv", latent, self.vc)
        key, value_c = mla_materialize.materialize_kv(k_nope, value, k_rope)
        if key is not None:
            return key, value_c
        k_rope_h = k_rope.unsqueeze(1).expand(B, self.heads, K, self.rope_dim)
        key = torch.cat([k_nope, k_rope_h.to(k_nope.dtype)], dim=-1)
        return key, value

    def _build_attn_mask(
        self,
        kv_lens,
        S: int,
        K,
        device,
        q_positions=None,
        *,
        window: Optional[int] = None,
    ):
        try:
            K = operator.index(K)
        except TypeError:
            K = int(kv_lens)
        if not torch.is_tensor(kv_lens):
            kv_lens = torch.tensor([int(kv_lens)], dtype=torch.long, device=device)
        kv_lens = kv_lens.reshape(-1).to(device=device, dtype=torch.long)
        if q_positions is not None:
            q_pos = q_positions.reshape(kv_lens.shape[0], S).to(
                device=device, dtype=torch.long
            )
        else:
            q_pos = kv_lens[:, None] - S + torch.arange(S, device=device)
        k_idx = torch.arange(K, device=device)
        if window is not None:
            visible = (k_idx <= q_pos[..., None]) & (k_idx > q_pos[..., None] - window)
            mask = ~visible | (k_idx >= kv_lens[:, None, None])
        else:
            mask = (k_idx > q_pos[..., None]) | (k_idx >= kv_lens[:, None, None])
        return mask.unsqueeze(1)

    def _sliding_mask(self, kv_lens, S: int, K, device, q_positions=None):
        """Sliding-window causal mask; True = masked."""
        return self._build_attn_mask(
            kv_lens, S, K, device, q_positions, window=self.window
        )

    def _causal_mask(self, kv_lens, S: int, K: int, device, q_positions=None):
        """Causal mask plus pad-column masking; True = masked."""
        return self._build_attn_mask(kv_lens, S, K, device, q_positions, window=None)

    def _project_q_with_opt_idx_q(
        self,
        q_resid: torch.Tensor,
        B: int,
        S: int,
        *,
        idx_wq: Optional[torch.Tensor],
        dense_short: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if (
            not dense_short
            and self._qb_idx_q is not None
            and idx_wq is not None
            and self._qb_idx_ptrs == (self.q_b.data_ptr(), idx_wq.data_ptr())
        ):
            q_all = F.linear(q_resid, self._qb_idx_q)
            q_cols = self.heads * (self.nope + self.rope_dim)
            return q_all[..., :q_cols].view(B, S, self.heads, -1), q_all[..., q_cols:]
        return (
            _linear_fp8_or_bf16(q_resid, self.q_b, self._q_b_fp8).view(
                B, S, self.heads, -1
            ),
            None,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[Any] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        *,
        pre_gate_fp8: Optional[tuple] = None,
        skip_post_norm: bool = False,
    ):
        "hidden [B, S, C]; position_ids [3, B, S] or [B, S]."
        out, _ = self._forward_impl(
            hidden,
            position_ids,
            cache=cache,
            indexer_position_ids=indexer_position_ids,
            shared_topk_indices=shared_topk_indices,
            pre_gate_fp8=pre_gate_fp8,
            skip_post_norm=skip_post_norm,
        )
        return out

    def _linear_o(self, attn: torch.Tensor) -> torch.Tensor:
        return _linear_fp8_or_bf16(attn, self.o_w, self._o_fp8)

    def _linear_o_fp8_prequant(
        self, x_fp8: torch.Tensor, x_s: torch.Tensor, B: int, S: int
    ) -> torch.Tensor:
        "Execute ``o_proj`` directly on pre-quantized FP8 UE8M0 inputs"
        w_fp8, w_s, use_ue8m0 = self._o_fp8
        m = int(x_fp8.shape[0])
        n = int(w_fp8.shape[0])
        if m == 0:
            return torch.empty((B, S, n), dtype=torch.bfloat16, device=x_fp8.device)
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_gemm_nt

        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
        fp8_gemm_nt(
            (x_fp8, x_s),
            (w_fp8, w_s),
            out,
            disable_ue8m0_cast=not use_ue8m0,
        )
        return out.view(B, S, n)

    def _get_sink_pad(self) -> Optional[torch.Tensor]:
        if (
            self._sink_pad is not None
            and self._sink_pad_src_ptr == self.sink.data_ptr()
        ):
            return self._sink_pad
        return None

    def _cp_group_align(self, kv_dtype: torch.dtype, segs=None) -> int:
        align_g = (
            128 // int(self.heads)
            if (self.heads == 32 or (self.heads == 64 and kv_dtype == torch.uint8))
            else 0
        )
        if segs is None:
            return align_g
        if align_g > 0 and all((sg.real_q % align_g) == 0 for sg in segs):
            return align_g
        return 0

    def _dispatch_window(
        self,
        *,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        gate: torch.Tensor,
        kv_3d: torch.Tensor,
        table: torch.Tensor,
        seq: int,
        stride_slots: int,
        n_blocks: int,
        ends: torch.Tensor,
        q_len: int,
        window: Optional[int],
        max_width: int,
        step_index_cache: Optional[Dict] = None,
        q_pe_cos_sin=None,
        return_fp8_ue8m0: bool = False,
        sink_pad: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None,
        consecutive_group_align: int = 0,
        tok_req_id: Optional[torch.Tensor] = None,
        tok_is_real: Optional[torch.Tensor] = None,
        force_fp8_prefill: bool = False,
        use_dense_indexed: bool = False,
    ):
        return swa_folded_mla.dispatch_direct_paged_window(
            force_fp8_prefill=force_fp8_prefill,
            use_dense_indexed=use_dense_indexed,
            q_nope=q_nope,
            q_pe=q_pe,
            kc=self.kc,
            vc=self.vc,
            gate=gate,
            sink=self.sink,
            kv_3d=kv_3d,
            table=table,
            seq=seq,
            stride_slots=stride_slots,
            n_blocks=n_blocks,
            ends=ends,
            q_len=q_len,
            window=window,
            max_width=max_width,
            scale=self.scale,
            step_index_cache=step_index_cache,
            q_pe_cos_sin=q_pe_cos_sin,
            return_fp8_ue8m0=return_fp8_ue8m0,
            sink_pad=sink_pad,
            q_positions=q_positions,
            consecutive_group_align=consecutive_group_align,
            tok_req_id=tok_req_id,
            tok_is_real=tok_is_real,
        )

    def _dispatch_topk(
        self,
        *,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        gate: torch.Tensor,
        kv_3d: torch.Tensor,
        table: torch.Tensor,
        seq: int,
        stride_slots: int,
        n_blocks: int,
        kv_lens: torch.Tensor,
        topk_indices: Optional[torch.Tensor],
        width_limit: int,
        topk_length: Optional[torch.Tensor] = None,
        step_index_cache: Optional[Dict] = None,
        fp8_sched_cache: Optional[Dict] = None,
        q_pe_cos_sin=None,
        return_fp8_ue8m0: bool = False,
        sink_pad: Optional[torch.Tensor] = None,
        pre_phys_indices: Optional[tuple] = None,
        tok_is_real: Optional[torch.Tensor] = None,
        force_fp8_prefill: bool = False,
    ):
        return swa_folded_mla.dispatch_direct_paged_topk(
            force_fp8_prefill=force_fp8_prefill,
            q_nope=q_nope,
            q_pe=q_pe,
            kc=self.kc,
            vc=self.vc,
            gate=gate,
            sink=self.sink,
            kv_3d=kv_3d,
            table=table,
            seq=seq,
            stride_slots=stride_slots,
            n_blocks=n_blocks,
            kv_lens=kv_lens,
            topk_indices=topk_indices,
            scale=self.scale,
            width_limit=width_limit,
            topk_length=topk_length,
            step_index_cache=step_index_cache,
            fp8_sched_cache=fp8_sched_cache,
            q_pe_cos_sin=q_pe_cos_sin,
            return_fp8_ue8m0=return_fp8_ue8m0,
            sink_pad=sink_pad,
            pre_phys_indices=pre_phys_indices,
            tok_is_real=tok_is_real,
        )

    def _forward_impl(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[Any] = None,
        indexer_position_ids: Optional[torch.Tensor] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        rope_cache: Optional[Dict] = None,
        step_index_cache: Optional[Dict] = None,
        pre_gate_fp8: Optional[tuple] = None,
        skip_post_norm: bool = False,
    ):
        "Core forward returning ``(out [B, S, C], next_shared_topk)`` so"
        B, S, C = hidden.shape
        rope_key = (id(self.rope), self.layer_type)
        if rope_cache is not None and rope_key in rope_cache:
            cos, sin = rope_cache[rope_key]
        else:
            cos, sin = self.rope.cos_sin(position_ids, self.layer_type)
        if cache is not None:
            try:
                cp_plan = cache.cp_plan
            except AttributeError:
                cp_plan = None
            if cp_plan is not None:
                return self._forward_cp_impl(
                    hidden,
                    position_ids,
                    cache,
                    cos=cos,
                    sin=sin,
                    shared_topk_indices=shared_topk_indices,
                    rope_cache=rope_cache,
                    step_index_cache=step_index_cache,
                    pre_gate_fp8=pre_gate_fp8,
                    skip_post_norm=skip_post_norm,
                )
            try:
                packed_plan = cache.packed_plan
            except AttributeError:
                packed_plan = None
            if packed_plan is not None:
                return self._forward_packed_prefill(
                    hidden,
                    position_ids,
                    cache,
                    cos=cos,
                    sin=sin,
                    shared_topk_indices=shared_topk_indices,
                    rope_cache=rope_cache,
                    step_index_cache=step_index_cache,
                    pre_gate_fp8=pre_gate_fp8,
                    skip_post_norm=skip_post_norm,
                )
        direct_paged = (
            cache is not None
            and cache.supports_direct_paged
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        kv_pool = None
        kv_3d = None
        kv_stride_slots = 0
        q_pe_deferred = False
        latent_full, rope_full = None, None
        split_kv = False
        idx_k_written = False
        idx_pool = None
        swa_cur_kv_mode = (
            cache is not None
            and cache.supports_direct_paged
            and self.layer_type == "sliding_attention"
            and cache.swa_needs_cur_kv(self.layer_id)
        )
        swa_eff_kv = None
        swa_eff_ends = None
        swa_cur_meta = None
        pre_idx_hw = None
        pre_idx_k = None

        def _compute_gate_tensor() -> torch.Tensor:
            if (
                pre_gate_fp8 is not None
                and self._gate_fp8 is not None
                and bool(self._gate_fp8[2])
                and not hidden.requires_grad
            ):
                return _linear_fp8_prequant(
                    pre_gate_fp8[0], pre_gate_fp8[1], self._gate_fp8, (B, S)
                ).view(B, S, self.heads, self.v)
            return _linear_fp8_or_bf16(hidden, self.gate_w, self._gate_fp8).view(
                B, S, self.heads, self.v
            )

        q = None
        q_pass = None
        q_rot = None
        q_resid = None
        q_fp8_pair = None
        gate = None
        pre_idx_q = None
        kv_limit = cache.K_max if cache is not None else None
        if direct_paged:
            kv_pool, kv_3d, kv_stride_slots = cache.kv_pool_meta(self.layer_id)
            fused_q_res = None
            want_q_fp8 = False
            want_q_bf16 = False
            swa_ov = (
                get_overlap_stream_state(hidden.device)
                if (
                    self.indexer is None
                    and not self.is_shared_indexer
                    and self.use_fused_kv_write
                    and kv_pool.dtype in (torch.bfloat16, torch.uint8)
                    and kv_pool.device == hidden.device
                    and torch.version.hip is None
                    and (
                        (
                            self._q_kv_a is not None
                            and self._q_kv_a_ptrs
                            == (self.q_a.data_ptr(), self.kv_a.data_ptr())
                        )
                        or (self._q_kv_a_fp8 is not None and not hidden.requires_grad)
                    )
                )
                else None
            )
            swa_gate = None
            swa_main_stream = None
            if swa_ov is not None:
                swa_main_stream = torch.cuda.current_stream(hidden.device)
                swa_capturing = torch.cuda.is_current_stream_capturing()
                swa_ov.fork_event.record(swa_main_stream)
                with torch.cuda.stream(swa_ov.stream):
                    try:
                        swa_ov.stream.wait_event(swa_ov.fork_event)
                        swa_gate = _compute_gate_tensor()
                    finally:
                        swa_ov.join_event.record(swa_ov.stream)
                if not swa_capturing:
                    hidden.record_stream(swa_ov.stream)
                    if pre_gate_fp8 is not None:
                        pre_gate_fp8[0].record_stream(swa_ov.stream)
                        pre_gate_fp8[1].record_stream(swa_ov.stream)
                    if swa_gate is not None:
                        swa_gate.record_stream(swa_main_stream)
            try:
                if (
                    self.use_fused_kv_write
                    and kv_pool.dtype in (torch.bfloat16, torch.uint8)
                    and kv_pool.device == hidden.device
                ):
                    qkv = None
                    qkv_all = None
                    qkv_cols = self.q_lora + self.kv_lora + self.rope_dim
                    if (
                        self.indexer is not None
                        and not self.is_shared_indexer
                        and self._qkv_idx_proj is not None
                    ):
                        is_tok_idx = bool(self.indexer.is_token_indexer)
                        idx_k_w = (
                            self.indexer.wk if is_tok_idx else self.indexer.token_key_w
                        )
                        idx_hw = self.indexer.head_w
                        if (
                            idx_k_w is not None
                            and idx_hw is not None
                            and self._qkv_idx_ptrs
                            == (
                                self.q_a.data_ptr(),
                                self.kv_a.data_ptr(),
                                idx_hw.data_ptr(),
                                idx_k_w.data_ptr(),
                            )
                        ):
                            qkv_all = F.linear(hidden, self._qkv_idx_proj)
                            qkv = qkv_all[..., :qkv_cols]
                            pre_idx_hw = qkv_all[
                                ..., qkv_cols : qkv_cols + self._idx_hw_dim
                            ]
                            pre_idx_k = qkv_all[..., qkv_cols + self._idx_hw_dim :]
                    if (
                        qkv is None
                        and self._q_kv_a_fp8 is not None
                        and not hidden.requires_grad
                    ):
                        qkv = self._eval_q_kv_a(hidden, pre_gate_fp8=pre_gate_fp8)
                    if (
                        qkv is None
                        and self._q_kv_a is not None
                        and self._q_kv_a_ptrs
                        == (self.q_a.data_ptr(), self.kv_a.data_ptr())
                    ):
                        qkv = F.linear(hidden, self._q_kv_a)
                    if qkv is not None:
                        try:
                            is_nvfp4_kv = bool(kv_pool.is_nvfp4)
                        except AttributeError:
                            is_nvfp4_kv = False
                        validate_kv = cache.validate_tag_once(
                            self.layer_id, kv_pool.tag, kv_pool
                        )
                        want_q_fp8 = (
                            self._q_b_fp8 is not None
                            and bool(self._q_b_fp8[2])
                            and not hidden.requires_grad
                        )
                        want_q_bf16 = (
                            self.indexer is not None and not self.is_shared_indexer
                        )
                        fuse_idx_k = (
                            not is_nvfp4_kv
                            and qkv_all is not None
                            and pre_idx_k is not None
                            and self.indexer is not None
                            and not self.is_shared_indexer
                            and not self.indexer.is_token_indexer
                            and cache.supports_paged_indexer
                            and self._idx_k_dim == 128
                            and self.indexer.token_key_norm.is_cuda
                            and int(self.indexer.token_key_norm.numel()) == 128
                        )
                        idx_kw = {}
                        idx_flags = None
                        validate_idx = False
                        if fuse_idx_k:
                            idx_pool = cache.indexer_pool_meta(self.layer_id)
                            try:
                                idx_is_nvfp4 = bool(idx_pool.is_nvfp4)
                            except AttributeError:
                                idx_is_nvfp4 = False
                            if (
                                idx_pool.dtype in (torch.bfloat16, torch.uint8)
                                and not idx_is_nvfp4
                                and idx_pool.device == hidden.device
                            ):
                                validate_idx = cache.validate_tag_once(
                                    self.layer_id, idx_pool.tag, idx_pool
                                )
                            else:
                                fuse_idx_k = False
                        validate_any = validate_kv or validate_idx
                        flags = kv_pool._flags() if validate_any else None
                        if fuse_idx_k:
                            idx_flags = idx_pool._flags() if validate_any else None
                            idx_kw = {
                                "idx_k_offset": qkv_cols + self._idx_hw_dim,
                                "idx_k_ln": self.indexer.token_key_norm,
                                "idx_pool_flat": idx_pool.flat,
                                "idx_table": idx_pool.table,
                                "idx_flags": idx_flags,
                                "idx_seq": idx_pool.seq,
                                "idx_row_stride": idx_pool.row,
                                "idx_n_blocks": idx_pool.n_blocks,
                            }
                        if swa_cur_kv_mode or is_nvfp4_kv:
                            fused_cur = fused_kv_write.fused_qkv_norm_rope(
                                qkv,
                                self.q_a_ln,
                                self.kv_a_ln,
                                cos,
                                sin,
                                q_lora=self.q_lora,
                                kv_lora=self.kv_lora,
                                rope_dim=self.rope_dim,
                                eps=self.eps,
                                return_q_fp8_ue8m0=want_q_fp8,
                                return_q_bf16=want_q_bf16,
                            )
                            if fused_cur is not None:
                                fused_q_res, packed_cur = fused_cur
                                kv_pool.write_pair(
                                    cache.write_starts_t,
                                    packed_cur[..., : self.kv_lora],
                                    packed_cur[..., self.kv_lora :],
                                    validate=validate_kv,
                                    allow_null=(self.layer_type == "sliding_attention"),
                                )
                                if validate_kv:
                                    cache.mark_tag_validated(
                                        kv_pool.tag, kv_pool.n_blocks
                                    )
                                if swa_cur_kv_mode:
                                    swa_eff_kv, swa_eff_ends = cache.prepare_swa_cur_kv(
                                        self.layer_id, packed_cur
                                    )
                                    swa_cur_meta = cache.cur_kv_pool_meta(swa_eff_kv)
                        if fused_q_res is None and not is_nvfp4_kv:
                            fused_q_res = (
                                fused_kv_write.fused_qkv_norm_rope_paged_write(
                                    qkv_all if fuse_idx_k else qkv,
                                    self.q_a_ln,
                                    self.kv_a_ln,
                                    cos,
                                    sin,
                                    kv_pool.flat,
                                    cache.write_starts_t,
                                    kv_pool.table,
                                    flags,
                                    q_lora=self.q_lora,
                                    kv_lora=self.kv_lora,
                                    rope_dim=self.rope_dim,
                                    seq=kv_pool.seq,
                                    row_stride=kv_pool.row,
                                    n_blocks=kv_pool.n_blocks,
                                    eps=self.eps,
                                    validate=validate_any,
                                    return_q_fp8_ue8m0=want_q_fp8,
                                    return_q_bf16=want_q_bf16,
                                    **idx_kw,
                                )
                            )
                            if fused_q_res is not None:
                                if validate_kv:
                                    if bool(flags.any()):
                                        raise RuntimeError(
                                            f"HY4_PAGED_BLOCK_ID: tag={kv_pool.tag} layer "
                                            f"{self.layer_id}: invalid block id in fused write "
                                            f"(pool [0, {kv_pool.n_blocks}))"
                                        )
                                    cache.mark_tag_validated(
                                        kv_pool.tag, kv_pool.n_blocks
                                    )
                                if fuse_idx_k:
                                    if validate_idx:
                                        if idx_flags is not None and bool(
                                            idx_flags.any()
                                        ):
                                            raise RuntimeError(
                                                f"HY4_PAGED_BLOCK_ID: tag={idx_pool.tag} layer "
                                                f"{self.layer_id}: invalid block id in fused "
                                                f"indexer write (pool [0, {idx_pool.n_blocks}))"
                                            )
                                        cache.mark_tag_validated(
                                            idx_pool.tag, idx_pool.n_blocks
                                        )
                                    idx_k_written = True
                if fused_q_res is not None:
                    if want_q_fp8 and want_q_bf16:
                        q_resid, q_fp8_pair = fused_q_res
                    elif want_q_fp8:
                        q = _linear_fp8_prequant(
                            fused_q_res[0], fused_q_res[1], self._q_b_fp8, (B, S)
                        ).view(B, S, self.heads, -1)
                        q_resid = None
                    else:
                        q_resid = fused_q_res
                        idx_wq = None
                        dense_short = False
                        if (
                            self.indexer is not None
                            and not self.is_shared_indexer
                            and self._qb_idx_q is not None
                        ):
                            is_tok_idx = bool(self.indexer.is_token_indexer)
                            idx_wq = (
                                self.indexer.wq_b
                                if is_tok_idx
                                else self.indexer.query_w
                            )
                            idx_lim = (
                                self.indexer.topk
                                if is_tok_idx
                                else self.indexer.args.candidate_topk
                            )
                            dense_short = (
                                self.use_flash_mla_decode
                                and self.layer_type == "indexed_attention"
                                and kv_limit is not None
                                and int(kv_limit) <= int(idx_lim)
                            )
                        q, pre_idx_q = self._project_q_with_opt_idx_q(
                            q_resid, B, S, idx_wq=idx_wq, dense_short=dense_short
                        )
                    if q is not None:
                        q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
                    q_pe_deferred = True
            finally:
                if swa_ov is not None:
                    swa_main_stream.wait_event(swa_ov.join_event)
            if swa_gate is not None:
                gate = swa_gate
            if fused_q_res is None:
                q, proj_gate, latent, k_rope, q_resid = self._project(
                    hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
                )
                if gate is None:
                    gate = proj_gate
                q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
                q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)
                cache.write_only(
                    self.layer_id, latent, k_rope, allow_null=swa_cur_kv_mode
                )
                if swa_cur_kv_mode:
                    swa_eff_kv, swa_eff_ends = cache.prepare_swa_cur_kv(
                        self.layer_id, torch.cat([latent, k_rope], dim=-1)
                    )
                    swa_cur_meta = cache.cur_kv_pool_meta(swa_eff_kv)
            split_kv = self.layer_type == "indexed_attention"
            K = (
                int(swa_eff_kv.shape[1])
                if swa_eff_kv is not None
                else (
                    int(cache.K_max)
                    if self.layer_type == "indexed_attention"
                    else int(cache.W_max)
                )
            )
        else:
            q, gate, latent, k_rope, q_resid = self._project(
                hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
            )
            q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
            q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)
            split_kv = (
                cache is not None
                and self.layer_type == "indexed_attention"
                and cache.supports_split_kv
            )
            if split_kv:
                cache.write_only(self.layer_id, latent, k_rope)
                latent_full, rope_full = None, None
                K = int(cache.K_max)
            elif cache is not None and swa_cur_kv_mode:
                cache.write_only(self.layer_id, latent, k_rope, allow_null=True)
                swa_eff_kv, swa_eff_ends = cache.prepare_swa_cur_kv(
                    self.layer_id, torch.cat([latent, k_rope], dim=-1)
                )
                latent_full = swa_eff_kv[..., : self.kv_lora]
                rope_full = swa_eff_kv[..., self.kv_lora :]
                K = int(swa_eff_kv.shape[1])
            elif cache is not None:
                latent_full, rope_full = cache.update(self.layer_id, latent, k_rope)
                K = latent_full.shape[1]
            else:
                latent_full, rope_full = latent, k_rope
                K = latent_full.shape[1]
        lens = (
            swa_eff_ends
            if swa_eff_ends is not None
            else (
                None
                if (direct_paged and self.layer_type == "sliding_attention")
                else (cache.kv_lens(self.layer_id) if cache is not None else None)
            )
        )
        can_flash_indexed = (
            self.use_flash_mla_decode
            and self.layer_type == "indexed_attention"
            and lens is not None
            and flash_mla_decode.can_use_flash_mla(
                q_pass if q_pass is not None else hidden.unsqueeze(2),
                self.sink,
                self.kv_lora,
                self.rope_dim,
                window=None,
            )
        )
        active_topk = None
        active_topk_len = None
        active_phys_topk = None
        indexer_mask = None
        next_shared_topk = shared_topk_indices
        if self.indexer is not None:
            idx_qhw_kw = {}
            if pre_idx_q is not None:
                idx_qhw_kw["pre_q"] = pre_idx_q
            if pre_idx_hw is not None:
                idx_qhw_kw["pre_hw"] = pre_idx_hw
            idx_k_kw = {"pre_k": pre_idx_k} if pre_idx_k is not None else {}
            if self.indexer.is_token_indexer:
                if (
                    direct_paged
                    and cache.supports_paged_indexer
                    and self.indexer.can_score_paged(hidden)
                ):
                    idx_pool = cache.indexer_pool_meta(self.layer_id)
                    idx_val = cache.validate_tag_once(
                        self.layer_id, idx_pool.tag, idx_pool
                    )
                    self.indexer.write_token_keys_paged(
                        hidden,
                        position_ids,
                        idx_pool,
                        cache.write_starts_t,
                        cos_sin=(cos, sin),
                        validate=idx_val,
                        **idx_k_kw,
                    )
                    if idx_val:
                        cache.mark_tag_validated(idx_pool.tag, idx_pool.n_blocks)
                    active_topk = self.indexer.topk_indices(
                        hidden,
                        q_resid,
                        None,
                        position_ids,
                        lens if lens is not None else K,
                        kv_limit=kv_limit,
                        allow_dense_shortcut=True,
                        cos_sin=(cos, sin),
                        indexer_pool=idx_pool,
                        k_max=K,
                        step_index_cache=step_index_cache,
                        **idx_qhw_kw,
                    )
                else:
                    token_keys = self.indexer.token_keys(
                        hidden, position_ids, cos_sin=(cos, sin), **idx_k_kw
                    )
                    if cache is not None:
                        keys_full = cache.update_indexer(self.layer_id, token_keys)
                    else:
                        keys_full = token_keys
                    active_topk = self.indexer.topk_indices(
                        hidden,
                        q_resid,
                        keys_full,
                        position_ids,
                        lens if lens is not None else K,
                        kv_limit=kv_limit if cache is not None else K,
                        allow_dense_shortcut=True,
                        cos_sin=(cos, sin),
                        **idx_qhw_kw,
                    )
                next_shared_topk = active_topk
            elif cache is not None:
                idx_pos = (
                    indexer_position_ids
                    if indexer_position_ids is not None
                    else position_ids
                )
                try:
                    seq_idx_pos = bool(
                        cache.is_sequential_indexer_pos(indexer_position_ids)
                    )
                except AttributeError:
                    seq_idx_pos = False
                if (
                    direct_paged
                    and can_flash_indexed
                    and cache.supports_paged_indexer
                    and self.indexer.can_pool_paged(hidden)
                ):
                    if not idx_k_written:
                        token_keys = self.indexer.token_keys(hidden, **idx_k_kw)
                        cache.write_indexer_only(self.layer_id, token_keys)
                    if idx_pool is None:
                        idx_pool = cache.indexer_pool_meta(self.layer_id)
                    can_phys_direct = (
                        not self._has_shared_indexers
                        and kv_pool is not None
                        and kv_3d is not None
                        and (
                            kv_3d.dtype == torch.bfloat16
                            or flash_mla_decode.is_nvfp4_kv_3d(kv_3d)
                            or flash_mla_decode.can_use_fp8_kvcache_direct_paged(
                                kv_3d, B, S
                            )
                        )
                        and kv_3d.is_cuda
                        and kv_3d.is_contiguous()
                    )
                    if can_phys_direct:
                        idx_ov = (
                            get_overlap_stream_state(hidden.device)
                            if (
                                (q is None or gate is None)
                                and torch.version.hip is None
                            )
                            else None
                        )

                        def _run_topk_phys():
                            return self.indexer.topk_phys_indices(
                                hidden,
                                q_resid,
                                None,
                                position_ids,
                                idx_pos,
                                lens,
                                kv_limit=kv_limit,
                                kv_phys_meta=(
                                    kv_pool.table,
                                    kv_pool.seq,
                                    kv_stride_slots,
                                    kv_pool.n_blocks,
                                ),
                                allow_dense_shortcut=(kv_limit is not None),
                                cos_sin=(cos, sin),
                                rope_cache=rope_cache,
                                indexer_pool=idx_pool,
                                k_max=K,
                                sequential_group_positions=seq_idx_pos,
                                step_index_cache=step_index_cache,
                                write_starts=cache.write_starts_t,
                                allow_pad_split_kv=(
                                    self.layer_type == "indexed_attention"
                                    and bool(direct_paged and can_flash_indexed)
                                    and not self._has_shared_indexers
                                ),
                                **idx_qhw_kw,
                            )

                        if idx_ov is not None:
                            need_q = q is None and q_fp8_pair is not None
                            need_gate = gate is None
                            main_stream = torch.cuda.current_stream(hidden.device)
                            capturing = torch.cuda.is_current_stream_capturing()
                            idx_ov.fork_event.record(main_stream)
                            try:
                                with torch.cuda.stream(idx_ov.stream):
                                    try:
                                        idx_ov.stream.wait_event(idx_ov.fork_event)
                                        if need_q:
                                            q = _linear_fp8_prequant(
                                                q_fp8_pair[0],
                                                q_fp8_pair[1],
                                                self._q_b_fp8,
                                                (B, S),
                                            ).view(B, S, self.heads, -1)
                                            q_pass, q_rot = q.split(
                                                [self.nope, self.rope_dim], dim=-1
                                            )
                                        if need_gate:
                                            gate = _compute_gate_tensor()
                                    finally:
                                        idx_ov.join_event.record(idx_ov.stream)
                                if not capturing:
                                    if need_q:
                                        q_fp8_pair[0].record_stream(idx_ov.stream)
                                        q_fp8_pair[1].record_stream(idx_ov.stream)
                                        if q is not None:
                                            q.record_stream(main_stream)
                                    if need_gate:
                                        hidden.record_stream(idx_ov.stream)
                                        if pre_gate_fp8 is not None:
                                            pre_gate_fp8[0].record_stream(idx_ov.stream)
                                            pre_gate_fp8[1].record_stream(idx_ov.stream)
                                        if gate is not None:
                                            gate.record_stream(main_stream)
                                phys_res = _run_topk_phys()
                            finally:
                                main_stream.wait_event(idx_ov.join_event)
                        else:
                            phys_res = _run_topk_phys()
                        if phys_res is not None:
                            if phys_res[2]:
                                active_phys_topk = (phys_res[0], phys_res[1])
                            else:
                                active_topk, active_topk_len = phys_res[0], phys_res[1]
                    else:
                        res = self.indexer.topk_indices(
                            hidden,
                            q_resid,
                            None,
                            position_ids,
                            idx_pos,
                            lens,
                            kv_limit=kv_limit,
                            allow_dense_shortcut=(kv_limit is not None),
                            cos_sin=(cos, sin),
                            rope_cache=rope_cache,
                            indexer_pool=idx_pool,
                            k_max=K,
                            sequential_group_positions=seq_idx_pos,
                            step_index_cache=step_index_cache,
                            write_starts=cache.write_starts_t,
                            **idx_qhw_kw,
                        )
                        if res is not None:
                            active_topk, active_topk_len = res
                else:
                    if idx_k_written:
                        idx_pool_r = (
                            idx_pool
                            if idx_pool is not None
                            else cache.indexer_pool_meta(self.layer_id)
                        )
                        token_keys_full = idx_pool_r.read(
                            cache._zero_starts,
                            cache.ends,
                            cache.K_max,
                            validate=not cache.graph_mode,
                        )
                    else:
                        token_keys = self.indexer.token_keys(hidden, **idx_k_kw)
                        token_keys_full = cache.update_indexer(
                            self.layer_id, token_keys
                        )
                    if can_flash_indexed:
                        res = self.indexer.topk_indices(
                            hidden,
                            q_resid,
                            token_keys_full,
                            position_ids,
                            idx_pos,
                            lens,
                            kv_limit=kv_limit,
                            allow_dense_shortcut=(kv_limit is not None),
                            cos_sin=(cos, sin),
                            rope_cache=rope_cache,
                            sequential_group_positions=seq_idx_pos,
                            step_index_cache=step_index_cache,
                            **idx_qhw_kw,
                        )
                        if res is not None:
                            active_topk, active_topk_len = res
                    else:
                        indexer_mask = self.indexer.token_mask(
                            hidden,
                            q_resid,
                            token_keys_full,
                            position_ids,
                            idx_pos,
                            lens if lens is not None else K,
                            kv_limit=kv_limit,
                            cos_sin=(cos, sin),
                            rope_cache=rope_cache,
                            **idx_qhw_kw,
                        )
        elif self.is_shared_indexer:
            active_topk = shared_topk_indices
        if q is None:
            q = _linear_fp8_prequant(
                q_fp8_pair[0], q_fp8_pair[1], self._q_b_fp8, (B, S)
            ).view(B, S, self.heads, -1)
            q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
        if gate is None:
            gate = _compute_gate_tensor()
        flash_attn = None
        q_pe_cos_sin = (cos, sin) if q_pe_deferred else None
        sink_pad = self._get_sink_pad()
        use_o_fp8_ue8m0 = (
            self._o_fp8 is not None
            and bool(self._o_fp8[2])
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not hidden.requires_grad
        )
        if self.use_flash_mla_decode and (lens is not None or direct_paged):
            if (
                self.layer_type == "indexed_attention"
                and (active_phys_topk is not None or active_topk is not None)
                and S >= 1
            ):
                lens_t = (
                    lens.reshape(-1).to(device=hidden.device, dtype=torch.long)
                    if torch.is_tensor(lens)
                    else torch.full(
                        (B,), int(lens), dtype=torch.long, device=hidden.device
                    )
                )
                if direct_paged and kv_pool is not None and can_flash_indexed:
                    if (
                        step_index_cache is not None
                        and self.indexer is not None
                        and not self.is_shared_indexer
                    ):
                        step_index_cache.pop("_phys_topk", None)
                    flash_attn = self._dispatch_topk(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        gate=gate,
                        kv_3d=kv_3d,
                        table=kv_pool.table,
                        seq=kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=kv_pool.n_blocks,
                        kv_lens=lens_t,
                        topk_indices=active_topk,
                        width_limit=K,
                        topk_length=active_topk_len,
                        step_index_cache=(
                            step_index_cache if self._has_shared_indexers else None
                        ),
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                        pre_phys_indices=active_phys_topk,
                    )
                if flash_attn is None and active_topk is not None:
                    if q_pe_deferred:
                        q_rot, _ = apply_hy4_rope(
                            q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                        )
                        q_pe_deferred = False
                    if active_topk_len is not None:
                        topk_len = active_topk_len
                    else:
                        q_pos = (
                            lens_t[:, None]
                            - S
                            + torch.arange(S, device=hidden.device, dtype=torch.long)
                        )
                        topk_len = (q_pos + 1).clamp(
                            min=1, max=int(active_topk.shape[-1])
                        )
                    raw_topk = int(active_topk.shape[-1])
                    if split_kv and can_flash_indexed and (S * raw_topk < K):
                        gathered_kv = cache.read_indices(self.layer_id, active_topk)
                        flash_attn = flash_mla_decode.topk_indices_flash_mla(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            kc=self.kc,
                            vc=self.vc,
                            gate=gate,
                            sink=self.sink,
                            kv_lens=lens_t,
                            topk_indices=active_topk,
                            scale=self.scale,
                            topk_length=topk_len,
                            gathered_kv=gathered_kv,
                            width_limit=K,
                        )
                    else:
                        if latent_full is None:
                            latent_full, rope_full = cache.read_full(self.layer_id)
                        flash_attn = flash_mla_decode.topk_indices_flash_mla(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            kc=self.kc,
                            vc=self.vc,
                            gate=gate,
                            sink=self.sink,
                            latent_full=latent_full,
                            rope_full=rope_full,
                            kv_lens=lens_t,
                            topk_indices=active_topk,
                            scale=self.scale,
                            topk_length=topk_len,
                        )
            elif S >= 1 and (
                (direct_paged and kv_pool is not None)
                or S <= flash_mla_decode.PREFILL_MAX_Q_LEN
            ):
                if self.layer_type == "sliding_attention":
                    if direct_paged and swa_cur_meta is not None:
                        eff_kv_3d, eff_tbl, eff_stride, eff_n_blocks = swa_cur_meta
                        flash_attn = flash_mla_decode.direct_paged_window_flash_mla(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            kc=self.kc,
                            vc=self.vc,
                            gate=gate,
                            sink=self.sink,
                            kv_3d=eff_kv_3d,
                            table=eff_tbl,
                            seq=eff_stride,
                            stride_slots=eff_stride,
                            n_blocks=eff_n_blocks,
                            ends=swa_eff_ends,
                            q_len=S,
                            window=self.window,
                            max_width=min(int(swa_eff_kv.shape[1]), int(self.window)),
                            scale=self.scale,
                            step_index_cache=step_index_cache,
                            q_pe_cos_sin=q_pe_cos_sin,
                            return_fp8_ue8m0=use_o_fp8_ue8m0,
                            sink_pad=sink_pad,
                        )
                    elif direct_paged and kv_pool is not None:
                        flash_attn = self._dispatch_window(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            gate=gate,
                            kv_3d=kv_3d,
                            table=kv_pool.table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            ends=cache.ends,
                            q_len=S,
                            window=self.window,
                            max_width=min(int(cache.K_max), int(self.window)),
                            step_index_cache=step_index_cache,
                            q_pe_cos_sin=q_pe_cos_sin,
                            return_fp8_ue8m0=use_o_fp8_ue8m0,
                            sink_pad=sink_pad,
                            consecutive_group_align=(
                                2
                                if (
                                    self.heads == 64
                                    and S > 16
                                    and (S % 2) == 0
                                    and kv_3d.dtype != torch.uint8
                                )
                                else 0
                            ),
                        )
                    if flash_attn is None and S <= flash_mla_decode.PREFILL_MAX_Q_LEN:
                        if swa_eff_kv is not None:
                            latent_full = swa_eff_kv[..., : self.kv_lora]
                            rope_full = swa_eff_kv[..., self.kv_lora :]
                            lens = swa_eff_ends
                        else:
                            if lens is None and cache is not None:
                                lens = cache.kv_lens(self.layer_id)
                            if latent_full is None:
                                latent_full, rope_full = cache.read_full(self.layer_id)
                        if q_pe_deferred:
                            q_rot, _ = apply_hy4_rope(
                                q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                            )
                            q_pe_deferred = False
                        flash_attn = flash_mla_decode.sliding_window_flash_mla(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            kc=self.kc,
                            vc=self.vc,
                            gate=gate,
                            sink=self.sink,
                            latent_full=latent_full,
                            rope_full=rope_full,
                            kv_lens=lens,
                            q_len=S,
                            window=self.window,
                            scale=self.scale,
                            step_index_cache=step_index_cache,
                        )
                elif self.layer_type == "indexed_attention" and (
                    (self.indexer is None and not self.is_shared_indexer)
                    or (
                        active_topk is None
                        and active_phys_topk is None
                        and kv_limit is not None
                        and int(kv_limit) <= self.args.candidate_topk
                    )
                ):
                    if direct_paged and kv_pool is not None:
                        flash_attn = self._dispatch_window(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            gate=gate,
                            kv_3d=kv_3d,
                            table=kv_pool.table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            ends=cache.ends,
                            q_len=S,
                            window=None,
                            max_width=K,
                            step_index_cache=step_index_cache,
                            q_pe_cos_sin=q_pe_cos_sin,
                            return_fp8_ue8m0=use_o_fp8_ue8m0,
                            sink_pad=sink_pad,
                            use_dense_indexed=True,
                        )
                    if flash_attn is None and S <= flash_mla_decode.PREFILL_MAX_Q_LEN:
                        if latent_full is None:
                            latent_full, rope_full = cache.read_full(self.layer_id)
                        if q_pe_deferred:
                            q_rot, _ = apply_hy4_rope(
                                q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                            )
                            q_pe_deferred = False
                        flash_attn = flash_mla_decode.dense_causal_flash_mla(
                            q_nope=q_pass,
                            q_pe=q_rot,
                            kc=self.kc,
                            vc=self.vc,
                            gate=gate,
                            sink=self.sink,
                            latent_full=latent_full,
                            rope_full=rope_full,
                            kv_lens=lens,
                            q_len=S,
                            scale=self.scale,
                            step_index_cache=step_index_cache,
                        )
                elif (
                    self.layer_type == "indexed_attention"
                    and S == 1
                    and indexer_mask is not None
                    and torch.is_tensor(lens)
                    and lens.is_cuda
                ):
                    if latent_full is None:
                        latent_full, rope_full = cache.read_full(self.layer_id)
                    if q_pe_deferred:
                        q_rot, _ = apply_hy4_rope(
                            q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                        )
                        q_pe_deferred = False
                    flash_attn = flash_mla_decode.indexed_recall_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        latent_full=latent_full,
                        rope_full=rope_full,
                        kv_lens=lens,
                        indexer_mask=indexer_mask,
                        width=K,
                        scale=self.scale,
                    )
        if flash_attn is not None:
            attn = flash_attn
        else:
            if swa_eff_kv is not None:
                if latent_full is None:
                    latent_full = swa_eff_kv[..., : self.kv_lora]
                    rope_full = swa_eff_kv[..., self.kv_lora :]
                lens = swa_eff_ends
            else:
                if lens is None and cache is not None:
                    lens = cache.kv_lens(self.layer_id)
                if latent_full is None:
                    latent_full, rope_full = cache.read_full(self.layer_id)
            if q_pe_deferred:
                q_rot, _ = apply_hy4_rope(
                    q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                )
            if active_topk is not None and indexer_mask is None:
                valid_idx = (active_topk >= 0) & (active_topk < K)
                scratch = torch.where(
                    valid_idx,
                    active_topk.long(),
                    torch.full_like(active_topk, K, dtype=torch.long),
                )
                keep = torch.zeros(B, S, K + 1, dtype=torch.bool, device=hidden.device)
                keep.scatter_(-1, scratch, True)
                indexer_mask = keep[..., :K]
            key, value = self._expand_kv(latent_full, rope_full)
            q_full = torch.cat([q_pass, q_rot], dim=-1).transpose(1, 2)
            raw_scores = torch.matmul(q_full.float(), key.float().transpose(-1, -2))
            lens_dev = lens
            if lens_dev is not None and not torch.is_tensor(lens_dev):
                lens_dev = torch.tensor(
                    [int(lens_dev)], dtype=torch.long, device=raw_scores.device
                )
            p5_ok = (
                lens_dev is not None
                and lens_dev.is_cuda
                and attention_softmax_kernels._can_use_attn_softmax(
                    raw_scores, lens_dev, self.sink, indexer_mask
                )
            )
            if p5_ok:
                probs = attention_softmax_kernels.attn_softmax_fused(
                    raw_scores,
                    lens_dev,
                    self.sink,
                    self.scale,
                    (int(self.window) if self.layer_type == "sliding_attention" else 0),
                    indexer_mask if indexer_mask is not None else None,
                    self.layer_type == "sliding_attention",
                )
                attn = torch.matmul(probs, value)
            elif attention_softmax_kernels._can_use_attn_softmax_splitk(
                raw_scores, lens_dev, self.sink, indexer_mask
            ):
                probs = attention_softmax_kernels.attn_softmax_fused_splitk(
                    raw_scores,
                    lens_dev,
                    self.sink,
                    self.scale,
                    (int(self.window) if self.layer_type == "sliding_attention" else 0),
                    indexer_mask if indexer_mask is not None else None,
                    self.layer_type == "sliding_attention",
                )
                attn = torch.matmul(probs, value)
            else:
                scores = raw_scores * self.scale
                if self.layer_type == "sliding_attention":
                    neg_mask = self._sliding_mask(
                        lens if lens is not None else K, S, K, hidden.device
                    )
                else:
                    neg_mask = self._causal_mask(
                        lens if lens is not None else K, S, K, hidden.device
                    )
                    if indexer_mask is not None:
                        neg_mask = neg_mask | ~indexer_mask.bool().unsqueeze(1)
                scores = scores.masked_fill(neg_mask, float("-inf"))
                sink_col = self.sink.view(1, self.heads, 1, 1).expand(
                    B, self.heads, S, 1
                )
                combined = torch.cat([scores, sink_col.to(scores.dtype)], dim=-1)
                combined = combined - combined.max(dim=-1, keepdim=True).values
                probs = torch.softmax(combined, dim=-1)
                probs = probs[..., :-1]
                attn = torch.matmul(probs.to(value.dtype), value)
            gated = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
            if gated is not None:
                attn = gated
            else:
                gate_sig = torch.sigmoid(gate).transpose(1, 2)
                attn = attn * gate_sig
                attn = attn.transpose(1, 2).reshape(B, S, self.heads * self.v)
        if not torch.is_tensor(attn):
            out = self._linear_o_fp8_prequant(attn[0], attn[1], B, S)
        else:
            out = self._linear_o(attn)
        if self.tp_size > 1:
            if (
                not skip_post_norm
                and self.post_norm is not None
                and self.tp_all_reduce is None
                and out.is_cuda
                and self.post_norm.is_cuda
                and self.post_norm.dtype == out.dtype
                and self.post_norm.is_contiguous()
            ):
                from rtp_llm.models_py.distributed.collective_torch import (
                    Group,
                    all_reduce_residual_rmsnorm,
                    get_nvlink_comm,
                )

                nvlink_comm = get_nvlink_comm(Group.TP)
                if nvlink_comm is not None:
                    flat = out.reshape(-1, out.shape[-1])
                    if (
                        flat.is_contiguous()
                        and nvlink_comm.can_all_reduce(flat)
                        and flat.numel() * flat.element_size()
                        <= nvlink_comm.ar_slot_bytes
                        and (flat.shape[-1] * flat.element_size()) % 16 == 0
                    ):
                        normed = all_reduce_residual_rmsnorm(
                            flat, None, self.post_norm, self.eps, Group.TP
                        )
                        return normed.view_as(out), next_shared_topk
            out = self._tp_output_all_reduce(out)
        if not skip_post_norm and self.post_norm is not None:
            out = hy4_rmsnorm(out, self.post_norm, self.eps)
        return out, next_shared_topk

    def _eager_attn_from_kv(
        self,
        q_pass_seg: torch.Tensor,
        q_rot_seg: torch.Tensor,
        gate_seg: torch.Tensor,
        latent_kv: torch.Tensor,
        rope_kv: torch.Tensor,
        kv_len_t: torch.Tensor,
        indexer_mask_seg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B_s, S_seg, _, _ = q_pass_seg.shape
        K = int(latent_kv.shape[1])
        key, value = self._expand_kv(latent_kv, rope_kv)
        q_full = torch.cat([q_pass_seg, q_rot_seg], dim=-1).transpose(1, 2)
        scores = (
            torch.matmul(q_full.float(), key.float().transpose(-1, -2)) * self.scale
        )
        if self.layer_type == "sliding_attention":
            neg_mask = self._sliding_mask(kv_len_t, S_seg, K, q_pass_seg.device)
        else:
            neg_mask = self._causal_mask(kv_len_t, S_seg, K, q_pass_seg.device)
            if indexer_mask_seg is not None:
                neg_mask = neg_mask | ~indexer_mask_seg.bool().unsqueeze(1)
        scores = scores.masked_fill(neg_mask, float("-inf"))
        sink_col = self.sink.view(1, self.heads, 1, 1).expand(B_s, self.heads, S_seg, 1)
        combined = torch.cat([scores, sink_col.to(scores.dtype)], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = torch.softmax(combined, dim=-1)[..., :-1]
        attn = torch.matmul(probs.to(value.dtype), value)
        gated = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate_seg)
        if gated is not None:
            return gated
        attn_g = attn * torch.sigmoid(gate_seg).transpose(1, 2)
        return attn_g.transpose(1, 2).reshape(B_s, S_seg, self.heads * self.v)

    def _forward_packed_prefill(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_topk_indices=None,
        rope_cache: Optional[Dict] = None,
        step_index_cache: Optional[Dict] = None,
        pre_gate_fp8: Optional[tuple] = None,
        skip_post_norm: bool = False,
    ):
        plan = cache.packed_plan
        B, S, _ = hidden.shape
        device = hidden.device
        q, gate, latent, k_rope, q_resid = self._project(
            hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
        )
        q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
        q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)
        direct_paged = (
            cache.supports_direct_paged
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        kv_pool, kv_3d, kv_stride_slots = cache.kv_pool_meta(self.layer_id)
        ends_t = cache.ends
        zero_1 = torch.zeros((1,), dtype=torch.long, device=device)
        swa_cur = self.layer_type == "sliding_attention" and cache.swa_needs_cur_kv(
            self.layer_id
        )
        attn_out = torch.zeros(
            (1, S, self.heads * self.v), dtype=hidden.dtype, device=device
        )
        next_shared = (
            {}
            if (
                self.layer_type == "indexed_attention"
                and self.indexer is not None
                and not self.is_shared_indexer
            )
            else shared_topk_indices
        )
        for req_b, (off, length, prefix_b, total_kv) in enumerate(plan.req_ranges):
            if length <= 0:
                continue
            h_b = hidden[:, off : off + length]
            pos_b = position_ids[:, :, off : off + length]
            cos_b = cos[:, off : off + length]
            sin_b = sin[:, off : off + length]
            qp_b = q_pass[:, off : off + length]
            qr_b = q_rot[:, off : off + length]
            g_b = gate[:, off : off + length]
            lat_b = latent[:, off : off + length]
            kr_b = k_rope[:, off : off + length]
            qres_b = q_resid[:, off : off + length] if q_resid is not None else None
            ws_b = cache.write_starts_t[req_b : req_b + 1]
            end_b = ends_t[req_b : req_b + 1]
            req_kv_pool = cache._pool_req(self.layer_id, kv_pool.tag, req_b)
            val_kv = cache.validate_tag_once(self.layer_id, kv_pool.tag, req_kv_pool)
            req_kv_pool.write_pair(
                ws_b, lat_b, kr_b, validate=val_kv, allow_null=swa_cur
            )
            if val_kv:
                cache.mark_tag_validated(kv_pool.tag, req_kv_pool.n_blocks)
            swa_eff_kv = None
            swa_eff_end = None
            if swa_cur:
                cur_kv_b = torch.cat([lat_b, kr_b], dim=-1)
                if prefix_b > 0 and self.window > 0:
                    w_lo = max(0, int(prefix_b) - (int(self.window) - 1))
                    pre_len = max(0, int(prefix_b) - w_lo)
                    if pre_len > 0:
                        seq_s = max(1, int(req_kv_pool.seq))
                        col_lo = w_lo // seq_s
                        col_hi = (int(prefix_b) - 1) // seq_s
                        tbl_slice = req_kv_pool.table[0, col_lo : col_hi + 1]
                        if tbl_slice.numel() > 0 and bool((tbl_slice < 0).any()):
                            logging.warning(
                                "Hy4Attention packed SWA prefill: negative block table entry in "
                                "prefix window [%d, %d) (req=%d, layer=%d)",
                                w_lo,
                                int(prefix_b),
                                req_b,
                                self.layer_id,
                            )
                        pre_s = torch.tensor([w_lo], dtype=torch.long, device=device)
                        pre_kv = req_kv_pool.read(pre_s, ws_b, pre_len, validate=False)
                        swa_eff_kv = torch.cat([pre_kv, cur_kv_b], dim=1)
                        swa_eff_end = torch.tensor(
                            [pre_len + length], dtype=torch.long, device=device
                        )
                if swa_eff_kv is None:
                    swa_eff_kv = cur_kv_b.contiguous()
                    swa_eff_end = torch.tensor(
                        [length], dtype=torch.long, device=device
                    )
            can_flash_idx = (
                self.use_flash_mla_decode
                and self.layer_type == "indexed_attention"
                and flash_mla_decode.can_use_flash_mla(
                    qp_b, self.sink, self.kv_lora, self.rope_dim, window=None
                )
            )
            active_topk = None
            active_len = None
            active_phys = None
            idx_mask = None
            if self.layer_type == "indexed_attention":
                if self.is_shared_indexer and type(shared_topk_indices) is dict:
                    cached_b = (
                        shared_topk_indices[req_b]
                        if req_b in shared_topk_indices
                        else None
                    )
                    if cached_b is not None:
                        active_topk, active_len = cached_b
                elif self.indexer is not None:
                    req_idx_pool = cache.indexer_pool_req_meta(self.layer_id, req_b)
                    val_idx = cache.validate_tag_once(
                        self.layer_id, req_idx_pool.tag, req_idx_pool
                    )
                    idx_pos_b = cache.req_indexer_position_ids(req_b, total_kv)
                    if self.indexer.is_token_indexer:
                        if (
                            direct_paged
                            and cache.supports_paged_indexer
                            and self.indexer.can_score_paged(h_b)
                        ):
                            self.indexer.write_token_keys_paged(
                                h_b,
                                pos_b,
                                req_idx_pool,
                                ws_b,
                                cos_sin=(cos_b, sin_b),
                                validate=val_idx,
                            )
                            if val_idx:
                                cache.mark_tag_validated(
                                    req_idx_pool.tag, req_idx_pool.n_blocks
                                )
                            active_topk = self.indexer.topk_indices(
                                h_b,
                                qres_b,
                                None,
                                pos_b,
                                end_b,
                                kv_limit=total_kv,
                                allow_dense_shortcut=True,
                                cos_sin=(cos_b, sin_b),
                                indexer_pool=req_idx_pool,
                                k_max=total_kv,
                                step_index_cache=step_index_cache,
                            )
                        else:
                            idx_keys_b = self.indexer.token_keys(
                                h_b, pos_b, cos_sin=(cos_b, sin_b)
                            )
                            req_idx_pool.write_pair(
                                ws_b, idx_keys_b, None, validate=val_idx
                            )
                            if val_idx:
                                cache.mark_tag_validated(
                                    req_idx_pool.tag, req_idx_pool.n_blocks
                                )
                            idx_full = req_idx_pool.read(
                                zero_1, end_b, total_kv, validate=False
                            )
                            active_topk = self.indexer.topk_indices(
                                h_b,
                                qres_b,
                                idx_full,
                                pos_b,
                                end_b,
                                kv_limit=total_kv,
                                allow_dense_shortcut=True,
                                cos_sin=(cos_b, sin_b),
                                step_index_cache=step_index_cache,
                            )
                    else:
                        idx_keys_b = self.indexer.token_keys(h_b)
                        req_idx_pool.write_pair(
                            ws_b, idx_keys_b, None, validate=val_idx
                        )
                        if val_idx:
                            cache.mark_tag_validated(
                                req_idx_pool.tag, req_idx_pool.n_blocks
                            )
                        if (
                            direct_paged
                            and can_flash_idx
                            and self.indexer.can_pool_paged(h_b)
                        ):
                            if not self._has_shared_indexers:
                                phys_res = self.indexer.topk_phys_indices(
                                    h_b,
                                    qres_b,
                                    None,
                                    pos_b,
                                    idx_pos_b,
                                    end_b,
                                    kv_limit=total_kv,
                                    kv_phys_meta=(
                                        req_kv_pool.table,
                                        req_kv_pool.seq,
                                        kv_stride_slots,
                                        req_kv_pool.n_blocks,
                                    ),
                                    allow_dense_shortcut=True,
                                    cos_sin=(cos_b, sin_b),
                                    rope_cache=rope_cache,
                                    indexer_pool=req_idx_pool,
                                    k_max=total_kv,
                                    sequential_group_positions=True,
                                    step_index_cache=step_index_cache,
                                    write_starts=ws_b,
                                    allow_pad_split_kv=True,
                                )
                                if phys_res is not None:
                                    if phys_res[2]:
                                        active_phys = (phys_res[0], phys_res[1])
                                    else:
                                        active_topk, active_len = (
                                            phys_res[0],
                                            phys_res[1],
                                        )
                            else:
                                res = self.indexer.topk_indices(
                                    h_b,
                                    qres_b,
                                    None,
                                    pos_b,
                                    idx_pos_b,
                                    end_b,
                                    kv_limit=total_kv,
                                    allow_dense_shortcut=True,
                                    cos_sin=(cos_b, sin_b),
                                    rope_cache=rope_cache,
                                    indexer_pool=req_idx_pool,
                                    k_max=total_kv,
                                    sequential_group_positions=True,
                                    step_index_cache=step_index_cache,
                                    write_starts=ws_b,
                                )
                                if res is not None:
                                    active_topk, active_len = res
                        else:
                            idx_full = req_idx_pool.read(
                                zero_1, end_b, total_kv, validate=False
                            )
                            res = self.indexer.topk_indices(
                                h_b,
                                qres_b,
                                idx_full,
                                pos_b,
                                idx_pos_b,
                                end_b,
                                kv_limit=total_kv,
                                allow_dense_shortcut=bool(can_flash_idx),
                                cos_sin=(cos_b, sin_b),
                                rope_cache=rope_cache,
                                step_index_cache=step_index_cache,
                            )
                            if res is not None:
                                active_topk, active_len = res
                    if type(next_shared) is dict:
                        next_shared[req_b] = (active_topk, active_len)
            req_attn = None
            if self.use_flash_mla_decode and direct_paged:
                if (
                    self.layer_type == "indexed_attention"
                    and can_flash_idx
                    and (active_phys is not None or active_topk is not None)
                ):
                    req_attn = self._dispatch_topk(
                        q_nope=qp_b,
                        q_pe=qr_b,
                        gate=g_b,
                        kv_3d=kv_3d,
                        table=req_kv_pool.table,
                        seq=req_kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=req_kv_pool.n_blocks,
                        kv_lens=end_b,
                        topk_indices=active_topk,
                        width_limit=total_kv,
                        topk_length=active_len,
                        pre_phys_indices=active_phys,
                        return_fp8_ue8m0=False,
                        sink_pad=self._get_sink_pad(),
                    )
                elif self.layer_type == "sliding_attention":
                    if swa_eff_kv is not None:
                        eff_3d, eff_tbl, eff_st, eff_nb = cache.cur_kv_pool_meta(
                            swa_eff_kv
                        )
                        req_attn = flash_mla_decode.direct_paged_window_flash_mla(
                            q_nope=qp_b,
                            q_pe=qr_b,
                            kc=self.kc,
                            vc=self.vc,
                            gate=g_b,
                            sink=self.sink,
                            kv_3d=eff_3d,
                            table=eff_tbl,
                            seq=eff_st,
                            stride_slots=eff_st,
                            n_blocks=eff_nb,
                            ends=swa_eff_end,
                            q_len=length,
                            window=self.window,
                            max_width=min(int(swa_eff_kv.shape[1]), int(self.window)),
                            scale=self.scale,
                            return_fp8_ue8m0=False,
                            sink_pad=self._get_sink_pad(),
                        )
                    else:
                        req_attn = self._dispatch_window(
                            q_nope=qp_b,
                            q_pe=qr_b,
                            gate=g_b,
                            kv_3d=kv_3d,
                            table=req_kv_pool.table,
                            seq=req_kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=req_kv_pool.n_blocks,
                            ends=end_b,
                            q_len=length,
                            window=self.window,
                            max_width=min(total_kv, int(self.window)),
                            return_fp8_ue8m0=False,
                            sink_pad=self._get_sink_pad(),
                            consecutive_group_align=(
                                2
                                if (
                                    self.heads == 64
                                    and length > 16
                                    and (length % 2) == 0
                                    and kv_3d.dtype != torch.uint8
                                )
                                else 0
                            ),
                        )
                elif self.layer_type == "indexed_attention" and (
                    (self.indexer is None and not self.is_shared_indexer)
                    or (
                        active_topk is None
                        and active_phys is None
                        and total_kv <= self.args.candidate_topk
                    )
                ):
                    req_attn = self._dispatch_window(
                        q_nope=qp_b,
                        q_pe=qr_b,
                        gate=g_b,
                        kv_3d=kv_3d,
                        table=req_kv_pool.table,
                        seq=req_kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=req_kv_pool.n_blocks,
                        ends=end_b,
                        q_len=length,
                        window=None,
                        max_width=total_kv,
                        return_fp8_ue8m0=False,
                        sink_pad=self._get_sink_pad(),
                        use_dense_indexed=True,
                    )
            if req_attn is None:
                if swa_eff_kv is not None:
                    lat_full = swa_eff_kv[..., : self.kv_lora]
                    kr_full = swa_eff_kv[..., self.kv_lora :]
                    eff_len = swa_eff_end
                else:
                    kv_full = req_kv_pool.read(zero_1, end_b, total_kv, validate=False)
                    lat_full = kv_full[..., : self.kv_lora]
                    kr_full = kv_full[..., self.kv_lora :]
                    eff_len = end_b
                if active_topk is not None:
                    valid_idx = (active_topk >= 0) & (active_topk < total_kv)
                    scratch = torch.where(
                        valid_idx,
                        active_topk.long(),
                        torch.full_like(active_topk, total_kv, dtype=torch.long),
                    )
                    keep = torch.zeros(
                        1, length, total_kv + 1, dtype=torch.bool, device=device
                    )
                    keep.scatter_(-1, scratch, True)
                    idx_mask = keep[..., :total_kv]
                req_attn = self._eager_attn_from_kv(
                    qp_b, qr_b, g_b, lat_full, kr_full, eff_len, idx_mask
                )
            attn_out[:, off : off + length] = req_attn
        out = self._linear_o(attn_out)
        if self.tp_size > 1:
            if (
                not skip_post_norm
                and self.post_norm is not None
                and self.tp_all_reduce is None
                and out.is_cuda
                and self.post_norm.is_cuda
                and self.post_norm.dtype == out.dtype
                and self.post_norm.is_contiguous()
            ):
                from rtp_llm.models_py.distributed.collective_torch import (
                    Group,
                    all_reduce_residual_rmsnorm,
                    get_nvlink_comm,
                )

                nvlink_comm = get_nvlink_comm(Group.TP)
                if nvlink_comm is not None:
                    flat = out.reshape(-1, out.shape[-1])
                    if (
                        flat.is_contiguous()
                        and nvlink_comm.can_all_reduce(flat)
                        and flat.numel() * flat.element_size()
                        <= nvlink_comm.ar_slot_bytes
                        and (flat.shape[-1] * flat.element_size()) % 16 == 0
                    ):
                        normed = all_reduce_residual_rmsnorm(
                            flat, None, self.post_norm, self.eps, Group.TP
                        )
                        return normed.view_as(out), next_shared
            out = self._tp_output_all_reduce(out)
        if not skip_post_norm and self.post_norm is not None:
            out = hy4_rmsnorm(out, self.post_norm, self.eps)
        return out, next_shared

    def _eager_cp_attention(
        self,
        q_pass_seg: torch.Tensor,
        q_rot_seg: torch.Tensor,
        gate_seg: torch.Tensor,
        latent_kv: torch.Tensor,
        rope_kv: torch.Tensor,
        kv_len_t: torch.Tensor,
        q_pos_seg: torch.Tensor,
        indexer_mask_seg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact eager BF16/FP32 reference attention for a CP query segment -> gated [1, S_seg, H*v]."""
        B_s, S_seg, _, _ = q_pass_seg.shape
        K = int(latent_kv.shape[1])
        key, value = self._expand_kv(latent_kv, rope_kv)
        q_full = torch.cat([q_pass_seg, q_rot_seg], dim=-1).transpose(1, 2)
        scores = (
            torch.matmul(q_full.float(), key.float().transpose(-1, -2)) * self.scale
        )
        if self.layer_type == "sliding_attention":
            neg_mask = self._sliding_mask(
                kv_len_t, S_seg, K, q_pass_seg.device, q_positions=q_pos_seg
            )
        else:
            neg_mask = self._causal_mask(
                kv_len_t, S_seg, K, q_pass_seg.device, q_positions=q_pos_seg
            )
            if indexer_mask_seg is not None:
                neg_mask = neg_mask | ~indexer_mask_seg.bool().unsqueeze(1)
        scores = scores.masked_fill(neg_mask, float("-inf"))
        sink_col = self.sink.view(1, self.heads, 1, 1).expand(B_s, self.heads, S_seg, 1)
        combined = torch.cat([scores, sink_col.to(scores.dtype)], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = torch.softmax(combined, dim=-1)[..., :-1]
        attn = torch.matmul(probs.to(value.dtype), value)  # [1, H, S_seg, v]
        gated = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate_seg)
        if gated is not None:
            return gated
        attn_g = attn * torch.sigmoid(gate_seg).transpose(1, 2)
        return attn_g.transpose(1, 2).reshape(B_s, S_seg, self.heads * self.v)

    def _dispatch_cp_swa_req(
        self,
        *,
        cache,
        segs,
        kv_pool,
        kv_3d: torch.Tensor,
        kv_stride_slots: int,
        req_table: torch.Tensor,
        ends_req_t: torch.Tensor,
        req_total_kv: int,
        q_pass: torch.Tensor,
        q_rot: torch.Tensor,
        gate: torch.Tensor,
        S: int,
        q_pos: torch.Tensor,
        q_pe_cs,
        use_o_fp8_ue8m0: bool,
        sink_pad,
        swa_req_kv,
        step_index_cache,
        device: torch.device,
        force_fp8_prefill: bool = False,
        cache_seg_end: bool = False,
    ):
        if swa_req_kv is not None:
            from rtp_llm.models_py.modules.hy4flash import paged_kernels

            req_kv_eff, start_eff = swa_req_kv
            eff_kv_3d, eff_tbl, eff_stride, eff_n_blocks = cache.cur_kv_pool_meta(
                req_kv_eff.unsqueeze(0)
            )
            eff_end_val = req_total_kv - int(start_eff)
            eff_q_pos = q_pos - int(start_eff) if start_eff != 0 else q_pos
            if start_eff == 0:
                eff_end_t = ends_req_t
            elif cache_seg_end and step_index_cache is not None:
                ekey = ("cp_seg_end", eff_end_val, device)
                eff_end_t = step_index_cache[ekey] if ekey in step_index_cache else None
                if eff_end_t is None:
                    eff_end_t = paged_kernels.scalar_i64_triton(eff_end_val, device)
                    step_index_cache[ekey] = eff_end_t
            else:
                eff_end_t = paged_kernels.scalar_i64_triton(eff_end_val, device)
            cp_group_align = self._cp_group_align(eff_kv_3d.dtype, segs)
            return self._dispatch_window(
                force_fp8_prefill=force_fp8_prefill,
                q_nope=q_pass,
                q_pe=q_rot,
                gate=gate,
                kv_3d=eff_kv_3d,
                table=eff_tbl,
                seq=eff_stride,
                stride_slots=eff_stride,
                n_blocks=eff_n_blocks,
                ends=eff_end_t,
                q_len=S,
                window=self.window,
                max_width=min(eff_end_val, int(self.window)),
                step_index_cache=step_index_cache,
                q_pe_cos_sin=q_pe_cs,
                return_fp8_ue8m0=use_o_fp8_ue8m0,
                sink_pad=sink_pad,
                q_positions=eff_q_pos,
                consecutive_group_align=cp_group_align,
            )
        cp_group_align = self._cp_group_align(kv_pool.dtype, segs)
        return self._dispatch_window(
            force_fp8_prefill=force_fp8_prefill,
            q_nope=q_pass,
            q_pe=q_rot,
            gate=gate,
            kv_3d=kv_3d,
            table=req_table,
            seq=kv_pool.seq,
            stride_slots=kv_stride_slots,
            n_blocks=kv_pool.n_blocks,
            ends=ends_req_t,
            q_len=S,
            window=self.window,
            max_width=min(req_total_kv, int(self.window)),
            step_index_cache=step_index_cache,
            q_pe_cos_sin=q_pe_cs,
            return_fp8_ue8m0=use_o_fp8_ue8m0,
            sink_pad=sink_pad,
            q_positions=q_pos,
            consecutive_group_align=cp_group_align,
        )

    def _topk_phys_or_translate(
        self,
        *,
        hidden_in: torch.Tensor,
        q_resid_in: torch.Tensor,
        pos_ids_in: torch.Tensor,
        idx_pos_g: torch.Tensor,
        kv_lens_g: torch.Tensor,
        k_max_g: int,
        table_g: torch.Tensor,
        kv_pool,
        kv_stride_slots: int,
        cos_sin_g,
        rope_cache,
        idx_pool_g,
        pre_q: torch.Tensor,
        pre_hw: torch.Tensor,
        q_pos_g,
        seq_pos,
        step_index_cache,
        q_grp_g,
        write_starts,
    ):
        phys_res = self.indexer.topk_phys_indices(
            hidden_in,
            q_resid_in,
            None,
            pos_ids_in,
            idx_pos_g,
            kv_lens_g,
            kv_limit=k_max_g,
            kv_phys_meta=(
                table_g,
                kv_pool.seq,
                kv_stride_slots,
                kv_pool.n_blocks,
            ),
            allow_dense_shortcut=False,
            cos_sin=cos_sin_g,
            rope_cache=rope_cache,
            indexer_pool=idx_pool_g,
            k_max=k_max_g,
            pre_q=pre_q,
            pre_hw=pre_hw,
            q_positions=q_pos_g,
            sequential_group_positions=seq_pos,
            step_index_cache=step_index_cache,
            query_group_index_override=q_grp_g,
            write_starts=write_starts,
        )
        if phys_res is None:
            return None
        if phys_res[2]:
            return phys_res[0], phys_res[1]
        return flash_mla_decode._translate_topk_to_phys_slots(
            phys_res[0],
            kv_lens_g,
            table_g,
            kv_pool.seq,
            kv_stride_slots,
            kv_pool.n_blocks,
            k_max_g,
            topk_length_in=phys_res[1],
        )

    def _forward_cp_impl(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_topk_indices=None,
        rope_cache: Optional[Dict] = None,
        step_index_cache: Optional[Dict] = None,
        pre_gate_fp8: Optional[tuple] = None,
        skip_post_norm: bool = False,
    ):
        """Context-Parallel prefill forward:

        1. Project rank-local Q, gate, compressed [latent, k_rope] (+ indexer
           token_keys) over the rank's ZigZag chunk ``hidden [1, chunk_len, C]``.
        2. Gather + unpad [latent, k_rope (+ token_keys)] once across
           ``Group.TP`` and write full ``[prefix_b, prefix_b + L_b)`` KV pages
           into the engine pools on every rank.
        3. Score rank-local queries against the full paged pool using exact
           per-request/half ZigZag coordinates (unified single-pass FlashMLA
           direct-paged fast lane when eligible, else exact eager ``q_positions``
           mask fallback).
        """
        cp_plan = cache.cp_plan
        B, S, _ = hidden.shape
        device = hidden.device
        from rtp_llm.models_py.modules.hy4flash import paged_kernels

        is_tok_idx = bool(
            self.indexer is not None
            and not self.is_shared_indexer
            and self.indexer.is_token_indexer
        )
        direct_paged = (
            cache.supports_direct_paged
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        kv_pool, kv_3d, kv_stride_slots = (
            cache.kv_pool_meta(self.layer_id) if direct_paged else (None, None, 0)
        )

        # Wave 1 + R3B CP fused projection + packed QKV(+IdxK) norm/rope (+ dual
        # UE8M0 FP8 q_resid) + 1-launch paged scatter + deferred Q-RoPE into
        # FlashMLA q_abs + pre-quantized gate GEMM.
        pre_idx_hw = None
        pre_idx_q = None
        q_pe_deferred = False
        fused_cp_done = False
        swa_cur_kv_mode = (
            cache.supports_direct_paged
            and self.layer_type == "sliding_attention"
            and cache.swa_needs_cur_kv(self.layer_id)
        )
        swa_req_kvs = None
        kv_is_nvfp4 = False
        if kv_pool is not None:
            try:
                kv_is_nvfp4 = bool(kv_pool.is_nvfp4)
            except AttributeError:
                kv_is_nvfp4 = False
        if (
            direct_paged
            and self.use_fused_kv_write
            and kv_pool is not None
            and kv_pool.dtype in (torch.bfloat16, torch.uint8)
            and not kv_is_nvfp4
            and kv_pool.device == device
            and not is_tok_idx
        ):
            has_comp_idx = self.indexer is not None and not self.is_shared_indexer
            fused_out = None
            want_q_fp8 = (
                self._q_b_fp8 is not None
                and bool(self._q_b_fp8[2])
                and not hidden.requires_grad
            )
            want_q_bf16 = has_comp_idx
            if has_comp_idx and self._qkv_idx_proj is not None:
                idx_k_w = self.indexer.token_key_w
                idx_hw = self.indexer.head_w
                if (
                    idx_k_w is not None
                    and idx_hw is not None
                    and self._qkv_idx_ptrs
                    == (
                        self.q_a.data_ptr(),
                        self.kv_a.data_ptr(),
                        idx_hw.data_ptr(),
                        idx_k_w.data_ptr(),
                    )
                ):
                    qkv_all = F.linear(hidden, self._qkv_idx_proj)
                    qkv_cols = self.q_lora + self.kv_lora + self.rope_dim
                    pre_idx_hw = qkv_all[..., qkv_cols : qkv_cols + self._idx_hw_dim]
                    idx_pool_cp = cache.indexer_pool_meta(self.layer_id)
                    fused_out = fused_kv_write.fused_qkv_norm_rope(
                        qkv_all,
                        self.q_a_ln,
                        self.kv_a_ln,
                        cos,
                        sin,
                        q_lora=self.q_lora,
                        kv_lora=self.kv_lora,
                        rope_dim=self.rope_dim,
                        eps=self.eps,
                        return_q_fp8_ue8m0=want_q_fp8,
                        return_q_bf16=want_q_bf16,
                        idx_k_ln=self.indexer.token_key_norm,
                        idx_src_off=qkv_cols + self._idx_hw_dim,
                        idx_dim=int(self.indexer.head_dim),
                        fp8_kv=(kv_pool.dtype == torch.uint8),
                        fp8_idx_k=(idx_pool_cp.dtype == torch.uint8),
                    )
            elif (
                not has_comp_idx
                and self._q_kv_a is not None
                and self._q_kv_a_ptrs == (self.q_a.data_ptr(), self.kv_a.data_ptr())
            ):
                qkv = F.linear(hidden, self._q_kv_a)
                fused_out = fused_kv_write.fused_qkv_norm_rope(
                    qkv,
                    self.q_a_ln,
                    self.kv_a_ln,
                    cos,
                    sin,
                    q_lora=self.q_lora,
                    kv_lora=self.kv_lora,
                    rope_dim=self.rope_dim,
                    eps=self.eps,
                    return_q_fp8_ue8m0=want_q_fp8,
                    return_q_bf16=False,
                    fp8_kv=(kv_pool.dtype == torch.uint8),
                )
            if fused_out is not None:
                q_out, packed_local = fused_out
                swa_req_kvs = cache.write_cp_full_kv_packed(
                    self.layer_id,
                    packed_local,
                    has_indexer=has_comp_idx,
                    return_swa_req_kv=bool(swa_cur_kv_mode),
                )
                if want_q_fp8 and want_q_bf16:
                    q_resid, q_fp8_pair = q_out
                    q = _linear_fp8_prequant(
                        q_fp8_pair[0], q_fp8_pair[1], self._q_b_fp8, (B, S)
                    ).view(B, S, self.heads, -1)
                elif want_q_fp8:
                    q = _linear_fp8_prequant(
                        q_out[0], q_out[1], self._q_b_fp8, (B, S)
                    ).view(B, S, self.heads, -1)
                    q_resid = None
                else:
                    q_resid = q_out
                    idx_wq = None
                    dense_short = False
                    if has_comp_idx and self._qb_idx_q is not None:
                        idx_wq = self.indexer.query_w
                        idx_lim = int(self.indexer.args.candidate_topk)
                        max_req_tot = (
                            max(cp_plan.req_totals) if cp_plan.req_totals else 0
                        )
                        dense_short = (
                            self.use_flash_mla_decode
                            and self.layer_type == "indexed_attention"
                            and max_req_tot <= idx_lim
                        )
                    q, pre_idx_q = self._project_q_with_opt_idx_q(
                        q_resid, B, S, idx_wq=idx_wq, dense_short=dense_short
                    )
                if (
                    pre_gate_fp8 is not None
                    and self._gate_fp8 is not None
                    and bool(self._gate_fp8[2])
                    and not hidden.requires_grad
                ):
                    gate = _linear_fp8_prequant(
                        pre_gate_fp8[0], pre_gate_fp8[1], self._gate_fp8, (B, S)
                    ).view(B, S, self.heads, self.v)
                else:
                    gate = _linear_fp8_or_bf16(
                        hidden, self.gate_w, self._gate_fp8
                    ).view(B, S, self.heads, self.v)
                q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
                q_pe_deferred = True
                fused_cp_done = True

        if not fused_cp_done:
            q, gate, latent, k_rope, q_resid = self._project(
                hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
            )
            q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
            q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)

            token_keys = None
            if self.indexer is not None and not self.is_shared_indexer:
                if is_tok_idx:
                    token_keys = self.indexer.token_keys(
                        hidden, position_ids, cos_sin=(cos, sin)
                    )
                else:
                    token_keys = self.indexer.token_keys(hidden)

            if swa_cur_kv_mode:
                swa_req_kvs = cache.write_cp_full_kv(
                    self.layer_id,
                    latent,
                    k_rope,
                    token_keys,
                    return_swa_req_kv=True,
                )
            else:
                swa_req_kvs = cache.write_cp_full_kv(
                    self.layer_id,
                    latent,
                    k_rope,
                    token_keys,
                )

        can_flash_indexed = (
            self.use_flash_mla_decode
            and self.layer_type == "indexed_attention"
            and flash_mla_decode.can_use_flash_mla(
                q_pass, self.sink, self.kv_lora, self.rope_dim, window=None
            )
        )
        sink_pad = self._get_sink_pad()
        use_o_fp8_ue8m0 = (
            self._o_fp8 is not None
            and bool(self._o_fp8[2])
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not hidden.requires_grad
        )

        next_shared = {} if self.layer_type == "indexed_attention" else None
        if (
            self.is_shared_indexer
            and shared_topk_indices is not None
            and not torch.is_tensor(shared_topk_indices)
        ):
            next_shared = shared_topk_indices

        hy_table = (
            cache._tag_table(
                "hy_kv" if self.layer_type == "indexed_attention" else "swa_kv"
            )
            if direct_paged
            else None
        )

        if (
            step_index_cache is not None
            and self.indexer is not None
            and not self.is_shared_indexer
        ):
            step_index_cache.pop("_phys_topk", None)

        attn_full = None
        unified_out = None
        idx_ratio = int(self.args.indexer_compress_ratio or 4)

        unified_out, next_shared, unified_handled = self._try_forward_cp_unified(
            hidden=hidden,
            position_ids=position_ids,
            q_pass=q_pass,
            q_rot=q_rot,
            gate=gate,
            q_resid=q_resid,
            cos=cos,
            sin=sin,
            pre_idx_q=pre_idx_q,
            pre_idx_hw=pre_idx_hw,
            q_pe_deferred=q_pe_deferred,
            cache=cache,
            cp_plan=cp_plan,
            direct_paged=direct_paged,
            is_tok_idx=is_tok_idx,
            can_flash_indexed=can_flash_indexed,
            kv_pool=kv_pool,
            kv_3d=kv_3d,
            kv_stride_slots=kv_stride_slots,
            hy_table=hy_table,
            sink_pad=sink_pad,
            use_o_fp8_ue8m0=use_o_fp8_ue8m0,
            idx_ratio=idx_ratio,
            shared_topk_indices=shared_topk_indices,
            next_shared=next_shared,
            rope_cache=rope_cache,
            step_index_cache=step_index_cache,
            swa_req_kvs=swa_req_kvs,
        )

        for req_b in [] if unified_handled else range(cp_plan.B_req):
            segs = cp_plan.req_segs[req_b]
            if not segs:
                continue
            req_total_kv = int(cp_plan.req_totals[req_b])
            if step_index_cache is not None:
                lkey = ("cp_req_kv_len", req_total_kv, device)
                kv_len_req_t = (
                    step_index_cache[lkey] if lkey in step_index_cache else None
                )
                if kv_len_req_t is None:
                    kv_len_req_t = paged_kernels.scalar_i64_triton(req_total_kv, device)
                    step_index_cache[lkey] = kv_len_req_t
            else:
                kv_len_req_t = paged_kernels.scalar_i64_triton(req_total_kv, device)

            # Hoist per-request ZigZag q_positions + q_group_index ONCE per step.
            seg_sig = tuple((sg.q_start, sg.real_q) for sg in segs)
            if step_index_cache is not None:
                qkey = ("cp_qpos_grp", req_b, seg_sig, idx_ratio, device)
                cached_qg = step_index_cache[qkey] if qkey in step_index_cache else None
                if cached_qg is None:
                    cached_qg = paged_kernels.build_cp_qpos_triton(
                        segs, device, ratio=idx_ratio
                    )
                    step_index_cache[qkey] = cached_qg
                q_pos_b, q_grp_b = cached_qg
            else:
                q_pos_b, q_grp_b = paged_kernels.build_cp_qpos_triton(
                    segs, device, ratio=idx_ratio
                )

            segs_contiguous = all(
                segs[i].s1 == segs[i + 1].s0 for i in range(len(segs) - 1)
            )
            s_lo = segs[0].s0
            s_hi = segs[-1].s1
            full_unified_req = (
                cp_plan.B_req == 1 and segs_contiguous and s_lo == 0 and s_hi == S
            )
            req_table = hy_table[req_b : req_b + 1] if hy_table is not None else None

            seg_topk_list = [None] * len(segs)
            seg_topk_len_list = [None] * len(segs)
            seg_mask_list = [None] * len(segs)
            res_topk = None
            res_len = None
            res_phys_topk = None
            mask_b = None

            if self.layer_type == "indexed_attention":
                if self.is_shared_indexer:
                    if shared_topk_indices is not None and not torch.is_tensor(
                        shared_topk_indices
                    ):
                        cached_req = (
                            shared_topk_indices[req_b]
                            if req_b in shared_topk_indices
                            else None
                        )
                        if cached_req is not None:
                            (
                                seg_topk_list,
                                seg_topk_len_list,
                                seg_mask_list,
                                res_topk,
                                res_len,
                                mask_b,
                            ) = cached_req
                elif self.indexer is not None:
                    if segs_contiguous:
                        h_b = hidden[:, s_lo:s_hi]
                        qr_b = q_resid[:, s_lo:s_hi] if q_resid is not None else None
                        pos_b = position_ids[:, :, s_lo:s_hi]
                        cos_b = cos[:, s_lo:s_hi]
                        sin_b = sin[:, s_lo:s_hi]
                        pre_q_b = (
                            pre_idx_q[:, s_lo:s_hi] if pre_idx_q is not None else None
                        )
                        pre_hw_b = (
                            pre_idx_hw[:, s_lo:s_hi] if pre_idx_hw is not None else None
                        )
                    else:
                        h_b = torch.cat(
                            [hidden[:, sg.s0 : sg.s1] for sg in segs], dim=1
                        )
                        qr_b = (
                            torch.cat(
                                [q_resid[:, sg.s0 : sg.s1] for sg in segs], dim=1
                            )
                            if q_resid is not None
                            else None
                        )
                        pos_b = torch.cat(
                            [position_ids[:, :, sg.s0 : sg.s1] for sg in segs], dim=2
                        )
                        cos_b = torch.cat([cos[:, sg.s0 : sg.s1] for sg in segs], dim=1)
                        sin_b = torch.cat([sin[:, sg.s0 : sg.s1] for sg in segs], dim=1)
                        pre_q_b = (
                            torch.cat(
                                [pre_idx_q[:, sg.s0 : sg.s1] for sg in segs], dim=1
                            )
                            if pre_idx_q is not None
                            else None
                        )
                        pre_hw_b = (
                            torch.cat(
                                [pre_idx_hw[:, sg.s0 : sg.s1] for sg in segs], dim=1
                            )
                            if pre_idx_hw is not None
                            else None
                        )

                    if is_tok_idx:
                        if direct_paged and self.indexer.can_score_paged(hidden):
                            idx_pool_b = cache.indexer_pool_req_meta(
                                self.layer_id, req_b
                            )
                            res_topk = self.indexer.topk_indices(
                                h_b,
                                qr_b,
                                None,
                                pos_b,
                                kv_len_req_t,
                                kv_limit=req_total_kv,
                                allow_dense_shortcut=True,
                                cos_sin=(cos_b, sin_b),
                                indexer_pool=idx_pool_b,
                                k_max=req_total_kv,
                                q_positions=q_pos_b,
                            )
                        else:
                            keys_full_b = cache.read_req_indexer(
                                self.layer_id, req_b, 0, req_total_kv
                            )
                            res_topk = self.indexer.topk_indices(
                                h_b,
                                qr_b,
                                keys_full_b,
                                pos_b,
                                kv_len_req_t,
                                kv_limit=req_total_kv,
                                allow_dense_shortcut=True,
                                cos_sin=(cos_b, sin_b),
                                q_positions=q_pos_b,
                            )
                        if res_topk is not None:
                            res_len = (
                                (q_pos_b + 1)
                                .clamp(min=1, max=int(res_topk.shape[-1]))
                                .to(torch.int32)
                            )
                    else:
                        idx_pos_b = cache.req_indexer_position_ids(req_b, req_total_kv)
                        idx_kw = {}
                        if pre_q_b is not None:
                            idx_kw["pre_q"] = pre_q_b
                        if pre_hw_b is not None:
                            idx_kw["pre_hw"] = pre_hw_b
                        if can_flash_indexed:
                            if direct_paged and self.indexer.can_pool_paged(hidden):
                                idx_pool_b = cache.indexer_pool_req_meta(
                                    self.layer_id, req_b
                                )
                                can_cp_phys = (
                                    full_unified_req
                                    and not self._has_shared_indexers
                                    and kv_pool is not None
                                    and req_table is not None
                                    and kv_3d is not None
                                    and (
                                        kv_3d.dtype == torch.bfloat16
                                        or flash_mla_decode.is_nvfp4_kv_3d(kv_3d)
                                        or flash_mla_decode.can_use_fp8_kvcache_direct_paged(
                                            kv_3d, int(h_b.shape[0]), int(h_b.shape[1])
                                        )
                                    )
                                    and kv_3d.is_cuda
                                    and kv_3d.is_contiguous()
                                )
                                if can_cp_phys:
                                    phys_res = self.indexer.topk_phys_indices(
                                        h_b,
                                        qr_b,
                                        None,
                                        pos_b,
                                        idx_pos_b,
                                        kv_len_req_t,
                                        kv_limit=req_total_kv,
                                        kv_phys_meta=(
                                            req_table,
                                            kv_pool.seq,
                                            kv_stride_slots,
                                            kv_pool.n_blocks,
                                        ),
                                        allow_dense_shortcut=True,
                                        cos_sin=(cos_b, sin_b),
                                        rope_cache=rope_cache,
                                        indexer_pool=idx_pool_b,
                                        k_max=req_total_kv,
                                        q_positions=q_pos_b,
                                        step_index_cache=step_index_cache,
                                        query_group_index_override=q_grp_b,
                                        write_starts=cache.write_starts_t[
                                            req_b : req_b + 1
                                        ],
                                        allow_pad_split_kv=(
                                            self.layer_type == "indexed_attention"
                                            and bool(direct_paged and can_flash_indexed)
                                            and not self._has_shared_indexers
                                        ),
                                        **idx_kw,
                                    )
                                    if phys_res is not None:
                                        if phys_res[2]:
                                            res_phys_topk = (phys_res[0], phys_res[1])
                                        else:
                                            res_topk, res_len = phys_res[0], phys_res[1]
                                else:
                                    idx_res = self.indexer.topk_indices(
                                        h_b,
                                        qr_b,
                                        None,
                                        pos_b,
                                        idx_pos_b,
                                        kv_len_req_t,
                                        kv_limit=req_total_kv,
                                        allow_dense_shortcut=True,
                                        cos_sin=(cos_b, sin_b),
                                        rope_cache=rope_cache,
                                        indexer_pool=idx_pool_b,
                                        k_max=req_total_kv,
                                        q_positions=q_pos_b,
                                        step_index_cache=step_index_cache,
                                        query_group_index_override=q_grp_b,
                                        write_starts=cache.write_starts_t[
                                            req_b : req_b + 1
                                        ],
                                        **idx_kw,
                                    )
                                    if idx_res is not None:
                                        res_topk, res_len = idx_res
                            else:
                                keys_full_b = cache.read_req_indexer(
                                    self.layer_id, req_b, 0, req_total_kv
                                )
                                idx_res = self.indexer.topk_indices(
                                    h_b,
                                    qr_b,
                                    keys_full_b,
                                    pos_b,
                                    idx_pos_b,
                                    kv_len_req_t,
                                    kv_limit=req_total_kv,
                                    allow_dense_shortcut=True,
                                    cos_sin=(cos_b, sin_b),
                                    rope_cache=rope_cache,
                                    q_positions=q_pos_b,
                                    step_index_cache=step_index_cache,
                                    query_group_index_override=q_grp_b,
                                    **idx_kw,
                                )
                                if idx_res is not None:
                                    res_topk, res_len = idx_res
                        else:
                            keys_full_b = cache.read_req_indexer(
                                self.layer_id, req_b, 0, req_total_kv
                            )
                            mask_b = self.indexer.token_mask(
                                h_b,
                                qr_b,
                                keys_full_b,
                                pos_b,
                                idx_pos_b,
                                kv_len_req_t,
                                kv_limit=req_total_kv,
                                cos_sin=(cos_b, sin_b),
                                rope_cache=rope_cache,
                                q_positions=q_pos_b,
                                **idx_kw,
                            )

                    off = 0
                    for idx_s, sg in enumerate(segs):
                        nxt_off = off + sg.real_q
                        if res_topk is not None:
                            seg_topk_list[idx_s] = res_topk[:, off:nxt_off]
                        if res_len is not None:
                            seg_topk_len_list[idx_s] = res_len[:, off:nxt_off]
                        if mask_b is not None:
                            seg_mask_list[idx_s] = mask_b[:, off:nxt_off]
                        off = nxt_off
                    if next_shared is not None:
                        next_shared[req_b] = (
                            seg_topk_list,
                            seg_topk_len_list,
                            seg_mask_list,
                            res_topk,
                            res_len,
                            mask_b,
                        )

            # Unified single-pass FlashMLA over ALL S local tokens (both ZigZag
            # halves together): halves FlashMLA/BMM/epilogue launches (84->42),
            # eliminates attn_full torch.zeros + 84 slice copies, skips logical
            # -> physical translation on indexed layers via res_phys_topk, and
            # fuses sigmoid_gate_mul directly into FP8 UE8M0 for o_proj!
            if (
                full_unified_req
                and self.use_flash_mla_decode
                and direct_paged
                and kv_pool is not None
                and req_table is not None
            ):
                q_pe_cs = (cos, sin) if q_pe_deferred else None
                if self.layer_type == "sliding_attention":
                    unified_out = self._dispatch_cp_swa_req(
                        cache=cache,
                        segs=segs,
                        kv_pool=kv_pool,
                        kv_3d=kv_3d,
                        kv_stride_slots=kv_stride_slots,
                        req_table=req_table,
                        ends_req_t=kv_len_req_t,
                        req_total_kv=req_total_kv,
                        q_pass=q_pass,
                        q_rot=q_rot,
                        gate=gate,
                        S=S,
                        q_pos=q_pos_b,
                        q_pe_cs=q_pe_cs,
                        use_o_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                        swa_req_kv=(
                            swa_req_kvs[req_b] if swa_req_kvs is not None else None
                        ),
                        step_index_cache=step_index_cache,
                        device=device,
                    )
                elif (
                    res_phys_topk is not None or res_topk is not None
                ) and can_flash_indexed:
                    unified_out = self._dispatch_topk(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        gate=gate,
                        kv_3d=kv_3d,
                        table=req_table,
                        seq=kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=kv_pool.n_blocks,
                        kv_lens=kv_len_req_t,
                        topk_indices=res_topk,
                        width_limit=req_total_kv,
                        topk_length=res_len,
                        step_index_cache=(
                            step_index_cache if self._has_shared_indexers else None
                        ),
                        q_pe_cos_sin=q_pe_cs,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                        pre_phys_indices=res_phys_topk,
                    )
                elif res_phys_topk is None and res_topk is None and mask_b is None:
                    unified_out = self._dispatch_window(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        gate=gate,
                        kv_3d=kv_3d,
                        table=req_table,
                        seq=kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=kv_pool.n_blocks,
                        ends=kv_len_req_t,
                        q_len=S,
                        window=None,
                        max_width=req_total_kv,
                        step_index_cache=step_index_cache,
                        q_pe_cos_sin=q_pe_cs,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                        q_positions=q_pos_b,
                        use_dense_indexed=True,
                    )
                if unified_out is not None:
                    break

            if attn_full is None:
                attn_full = torch.zeros(
                    (B, S, self.heads * self.v), dtype=hidden.dtype, device=device
                )

            for idx_s, sg in enumerate(segs):
                qp_s = q_pass[:, sg.s0 : sg.s1]
                qr_s = q_rot[:, sg.s0 : sg.s1]
                g_s = gate[:, sg.s0 : sg.s1]
                q_pe_cs_s = (
                    (cos[:, sg.s0 : sg.s1], sin[:, sg.s0 : sg.s1])
                    if q_pe_deferred
                    else None
                )
                active_topk_s = seg_topk_list[idx_s]
                active_len_s = seg_topk_len_list[idx_s]
                mask_s = seg_mask_list[idx_s]

                seg_flash = None
                if (
                    self.use_flash_mla_decode
                    and direct_paged
                    and kv_pool is not None
                    and req_table is not None
                ):

                    def _cp_seg_end(end_val: int) -> torch.Tensor:
                        if step_index_cache is not None:
                            ekey = ("cp_seg_end", end_val, device)
                            t = (
                                step_index_cache[ekey]
                                if ekey in step_index_cache
                                else None
                            )
                            if t is None:
                                t = paged_kernels.scalar_i64_triton(end_val, device)
                                step_index_cache[ekey] = t
                            return t
                        return paged_kernels.scalar_i64_triton(end_val, device)

                    if self.layer_type == "sliding_attention":
                        if swa_req_kvs is not None and swa_req_kvs[req_b] is not None:
                            req_kv_eff, start_eff = swa_req_kvs[req_b]
                            eff_kv_3d, eff_tbl, eff_stride, eff_n_blocks = (
                                cache.cur_kv_pool_meta(req_kv_eff.unsqueeze(0))
                            )
                            seg_end_eff = int(sg.kv_end) - int(start_eff)
                            seg_end_t = _cp_seg_end(seg_end_eff)
                            seg_flash = self._dispatch_window(
                                q_nope=qp_s,
                                q_pe=qr_s,
                                gate=g_s,
                                kv_3d=eff_kv_3d,
                                table=eff_tbl,
                                seq=eff_stride,
                                stride_slots=eff_stride,
                                n_blocks=eff_n_blocks,
                                ends=seg_end_t,
                                q_len=sg.real_q,
                                window=self.window,
                                max_width=min(seg_end_eff, int(self.window)),
                                step_index_cache=step_index_cache,
                                q_pe_cos_sin=q_pe_cs_s,
                                return_fp8_ue8m0=False,
                                sink_pad=sink_pad,
                            )
                        else:
                            seg_end_t = _cp_seg_end(int(sg.kv_end))
                            seg_flash = self._dispatch_window(
                                q_nope=qp_s,
                                q_pe=qr_s,
                                gate=g_s,
                                kv_3d=kv_3d,
                                table=req_table,
                                seq=kv_pool.seq,
                                stride_slots=kv_stride_slots,
                                n_blocks=kv_pool.n_blocks,
                                ends=seg_end_t,
                                q_len=sg.real_q,
                                window=self.window,
                                max_width=min(int(sg.kv_end), int(self.window)),
                                step_index_cache=step_index_cache,
                                q_pe_cos_sin=q_pe_cs_s,
                                return_fp8_ue8m0=False,
                                sink_pad=sink_pad,
                            )
                    elif active_topk_s is not None and can_flash_indexed:
                        seg_flash = self._dispatch_topk(
                            q_nope=qp_s,
                            q_pe=qr_s,
                            gate=g_s,
                            kv_3d=kv_3d,
                            table=req_table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            kv_lens=kv_len_req_t,
                            topk_indices=active_topk_s,
                            width_limit=req_total_kv,
                            topk_length=active_len_s,
                            step_index_cache=(
                                step_index_cache if self._has_shared_indexers else None
                            ),
                            q_pe_cos_sin=q_pe_cs_s,
                            return_fp8_ue8m0=False,
                            sink_pad=sink_pad,
                        )
                    elif active_topk_s is None and mask_s is None:
                        seg_end_t = _cp_seg_end(int(sg.kv_end))
                        seg_flash = self._dispatch_window(
                            q_nope=qp_s,
                            q_pe=qr_s,
                            gate=g_s,
                            kv_3d=kv_3d,
                            table=req_table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            ends=seg_end_t,
                            q_len=sg.real_q,
                            window=None,
                            max_width=int(sg.kv_end),
                            step_index_cache=step_index_cache,
                            q_pe_cos_sin=q_pe_cs_s,
                            return_fp8_ue8m0=False,
                            sink_pad=sink_pad,
                            use_dense_indexed=True,
                        )

                if seg_flash is None:
                    if q_pe_deferred:
                        qr_s, _ = apply_hy4_rope(
                            qr_s,
                            self._k_rope_stub(1, sg.real_q, qr_s),
                            cos[:, sg.s0 : sg.s1],
                            sin[:, sg.s0 : sg.s1],
                        )
                    q_pos_seg = torch.arange(
                        sg.q_start,
                        sg.q_start + sg.real_q,
                        device=device,
                        dtype=torch.long,
                    ).unsqueeze(0)
                    if self.layer_type == "sliding_attention":
                        read_start = max(0, sg.q_start - (self.window - 1))
                        if swa_req_kvs is not None and swa_req_kvs[req_b] is not None:
                            req_kv_eff, start_eff = swa_req_kvs[req_b]
                            read_start = max(read_start, int(start_eff))
                            sl = req_kv_eff[
                                read_start - int(start_eff) : sg.kv_end - int(start_eff)
                            ].unsqueeze(0)
                            lat_s = sl[..., : self.kv_lora]
                            rope_s = sl[..., self.kv_lora :]
                        else:
                            lat_s, rope_s = cache.read_req_kv(
                                self.layer_id, req_b, read_start, sg.kv_end
                            )
                        kv_len_seg = torch.tensor(
                            [sg.kv_end - read_start], dtype=torch.long, device=device
                        )
                        seg_flash = self._eager_cp_attention(
                            qp_s,
                            qr_s,
                            g_s,
                            lat_s,
                            rope_s,
                            kv_len_seg,
                            q_pos_seg - read_start,
                        )
                    else:
                        lat_s, rope_s = cache.read_req_kv(
                            self.layer_id, req_b, 0, sg.kv_end
                        )
                        kv_len_seg = torch.tensor(
                            [sg.kv_end], dtype=torch.long, device=device
                        )
                        if active_topk_s is not None and mask_s is None:
                            valid_idx = (active_topk_s >= 0) & (
                                active_topk_s < sg.kv_end
                            )
                            scratch = torch.where(
                                valid_idx,
                                active_topk_s.long(),
                                torch.full_like(
                                    active_topk_s, sg.kv_end, dtype=torch.long
                                ),
                            )
                            keep = torch.zeros(
                                1,
                                sg.real_q,
                                sg.kv_end + 1,
                                dtype=torch.bool,
                                device=device,
                            )
                            keep.scatter_(-1, scratch, True)
                            mask_seg_use = keep[..., : sg.kv_end]
                        elif mask_s is not None:
                            mask_seg_use = mask_s[..., : sg.kv_end]
                        else:
                            mask_seg_use = None
                        seg_flash = self._eager_cp_attention(
                            qp_s,
                            qr_s,
                            g_s,
                            lat_s,
                            rope_s,
                            kv_len_seg,
                            q_pos_seg,
                            indexer_mask_seg=mask_seg_use,
                        )
                attn_full[:, sg.s0 : sg.s1] = seg_flash

        if unified_out is not None:
            if not torch.is_tensor(unified_out):
                out = self._linear_o_fp8_prequant(unified_out[0], unified_out[1], B, S)
            else:
                out = self._linear_o(unified_out)
        else:
            if attn_full is None:
                attn_full = torch.zeros(
                    (B, S, self.heads * self.v), dtype=hidden.dtype, device=device
                )
            out = self._linear_o(attn_full)
        if cp_plan.cp_ctx is None and self.tp_size > 1:
            out = self._tp_output_all_reduce(out)
        if not skip_post_norm and self.post_norm is not None:
            out = hy4_rmsnorm(out, self.post_norm, self.eps)
        return out, next_shared

    def _try_forward_cp_unified(
        self,
        *,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        q_pass: torch.Tensor,
        q_rot: torch.Tensor,
        gate: torch.Tensor,
        q_resid: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        pre_idx_q: Optional[torch.Tensor],
        pre_idx_hw: Optional[torch.Tensor],
        q_pe_deferred: bool,
        cache,
        cp_plan,
        direct_paged: bool,
        is_tok_idx: bool,
        can_flash_indexed: bool,
        kv_pool,
        kv_3d: Optional[torch.Tensor],
        kv_stride_slots: int,
        hy_table: Optional[torch.Tensor],
        sink_pad: Optional[torch.Tensor],
        use_o_fp8_ue8m0: bool,
        idx_ratio: int,
        shared_topk_indices,
        next_shared,
        rope_cache: Optional[Dict],
        step_index_cache: Optional[Dict],
        swa_req_kvs: Optional[list] = None,
    ):
        """Unified ragged CP prefill fast path covering arbitrary ``B_req >= 1``,
        heterogeneous lengths/prefixes, and padded local chunks in ONE batched
        indexer pass + ONE FlashMLA pass (collapsing up to 1,680 launches to 42)."""
        B, S, _ = hidden.shape
        device = hidden.device
        kv_pool_row = int(kv_3d.shape[-1]) if kv_3d is not None else 0
        if kv_pool is not None:
            try:
                kv_pool_row = int(kv_pool.row)
            except AttributeError:
                pass
        kv_is_fp8_656 = bool(
            kv_pool is not None
            and kv_3d is not None
            and kv_3d.dtype == torch.uint8
            and (int(kv_pool.seq) % 64) == 0
            and (kv_pool_row % 656) == 0
            and int(kv_3d.shape[0] * kv_3d.shape[1]) % 64 == 0
            and int(kv_3d.shape[-1]) == 656
            and swa_folded_mla._get_native_fp8_with_kvcache() is not None
        )
        if (
            not self.use_flash_mla_decode
            or not direct_paged
            or kv_pool is None
            or kv_3d is None
            or kv_3d.dtype not in (torch.bfloat16, torch.uint8)
            or (kv_3d.dtype == torch.uint8 and not kv_is_fp8_656)
            or not kv_3d.is_cuda
            or not kv_3d.is_contiguous()
            or hy_table is None
            or torch.is_grad_enabled()
            or is_tok_idx
        ):
            return None, next_shared, False

        if S == 0:
            return (
                torch.zeros(
                    (B, 0, self.heads * self.v), dtype=hidden.dtype, device=device
                ),
                next_shared,
                True,
            )

        from rtp_llm.models_py.modules.hy4flash import paged_kernels

        # Fast-path B_req==1 full contiguous keeps consecutive_group_align SWA folding
        if cp_plan.B_req == 1:
            segs = cp_plan.req_segs[0]
            if not segs:
                return (
                    torch.zeros(
                        (B, S, self.heads * self.v), dtype=hidden.dtype, device=device
                    ),
                    next_shared,
                    True,
                )
            segs_contiguous = all(
                segs[i].s1 == segs[i + 1].s0 for i in range(len(segs) - 1)
            )
            if (
                segs_contiguous
                and segs[0].s0 == 0
                and segs[-1].s1 == S
                and self.layer_type == "sliding_attention"
            ):
                req_total_kv = int(cp_plan.req_totals[0])
                seg_sig = tuple((sg.q_start, sg.real_q) for sg in segs)
                if step_index_cache is not None:
                    qkey = ("cp_qpos_grp", 0, seg_sig, idx_ratio, device)
                    cached_qg = (
                        step_index_cache[qkey] if qkey in step_index_cache else None
                    )
                    if cached_qg is None:
                        cached_qg = paged_kernels.build_cp_qpos_triton(
                            segs, device, ratio=idx_ratio
                        )
                        step_index_cache[qkey] = cached_qg
                    q_pos_0, _ = cached_qg
                else:
                    q_pos_0, _ = paged_kernels.build_cp_qpos_triton(
                        segs, device, ratio=idx_ratio
                    )
                q_pe_cs = (cos, sin) if q_pe_deferred else None
                u_out = self._dispatch_cp_swa_req(
                    cache=cache,
                    segs=segs,
                    kv_pool=kv_pool,
                    kv_3d=kv_3d,
                    kv_stride_slots=kv_stride_slots,
                    req_table=hy_table[:1],
                    ends_req_t=cache.ends[:1],
                    req_total_kv=req_total_kv,
                    q_pass=q_pass,
                    q_rot=q_rot,
                    gate=gate,
                    S=S,
                    q_pos=q_pos_0,
                    q_pe_cs=q_pe_cs,
                    use_o_fp8_ue8m0=use_o_fp8_ue8m0,
                    sink_pad=sink_pad,
                    swa_req_kv=(swa_req_kvs[0] if swa_req_kvs is not None else None),
                    step_index_cache=step_index_cache,
                    device=device,
                    force_fp8_prefill=True,
                    cache_seg_end=True,
                )
                if u_out is not None:
                    return u_out, next_shared, True
                return None, next_shared, False

        if (
            self.layer_type == "sliding_attention"
            and swa_req_kvs is not None
            and any(x is not None for x in swa_req_kvs)
        ):
            return None, next_shared, False

        tok_req_id, tok_q_pos, _tok_q_grp, tok_is_real, all_real = (
            cache.get_cp_ragged_attn_meta(S, ratio=idx_ratio)
        )
        real_mask = None if all_real else tok_is_real
        q_pe_cs = (cos, sin) if q_pe_deferred else None

        if self.layer_type == "sliding_attention":
            if (
                int(sum(int(sg.real_q) for segs in cp_plan.req_segs for sg in segs))
                == 0
            ):
                return (
                    torch.zeros(
                        (B, S, self.heads * self.v), dtype=hidden.dtype, device=device
                    ),
                    next_shared,
                    True,
                )
            fold_g = self._cp_group_align(kv_pool.dtype)
            swa_fold = (
                cache.get_cp_swa_fold_meta(S, ratio=idx_ratio, fold_g=fold_g)
                if fold_g in (2, 4)
                else {"mode": "none"}
            )
            swa_mode = swa_fold["mode"] if "mode" in swa_fold else "none"
            max_w = min(int(cache.K_max), int(self.window))
            if swa_mode == "zero_copy":
                u_out = self._dispatch_window(
                    force_fp8_prefill=True,
                    q_nope=q_pass,
                    q_pe=q_rot,
                    gate=gate,
                    kv_3d=kv_3d,
                    table=hy_table,
                    seq=kv_pool.seq,
                    stride_slots=kv_stride_slots,
                    n_blocks=kv_pool.n_blocks,
                    ends=cache.ends,
                    q_len=S,
                    window=self.window,
                    max_width=max_w,
                    step_index_cache=step_index_cache,
                    q_pe_cos_sin=q_pe_cs,
                    return_fp8_ue8m0=use_o_fp8_ue8m0,
                    sink_pad=sink_pad,
                    q_positions=tok_q_pos.unsqueeze(0),
                    tok_req_id=tok_req_id,
                    tok_is_real=None,
                    consecutive_group_align=fold_g,
                )
                if u_out is not None:
                    return u_out, next_shared, True
            elif swa_mode == "split" and B == 1:
                fold_idx = swa_fold["fold_idx"]
                n_fold = int(swa_fold["n_fold"])
                f_cs = (
                    (cos.index_select(1, fold_idx), sin.index_select(1, fold_idx))
                    if q_pe_cs is not None
                    else None
                )
                f_out = self._dispatch_window(
                    force_fp8_prefill=True,
                    q_nope=q_pass.index_select(1, fold_idx),
                    q_pe=q_rot.index_select(1, fold_idx),
                    gate=gate.index_select(1, fold_idx),
                    kv_3d=kv_3d,
                    table=hy_table,
                    seq=kv_pool.seq,
                    stride_slots=kv_stride_slots,
                    n_blocks=kv_pool.n_blocks,
                    ends=cache.ends,
                    q_len=n_fold,
                    window=self.window,
                    max_width=max_w,
                    step_index_cache=step_index_cache,
                    q_pe_cos_sin=f_cs,
                    return_fp8_ue8m0=False,
                    sink_pad=sink_pad,
                    q_positions=swa_fold["fold_qpos"].unsqueeze(0),
                    tok_req_id=swa_fold["fold_req"],
                    tok_is_real=None,
                    consecutive_group_align=fold_g,
                )
                if f_out is not None:
                    n_tail = int(swa_fold["n_tail"])
                    t_out = None
                    if n_tail > 0:
                        tail_idx = swa_fold["tail_idx"]
                        t_cs = (
                            (
                                cos.index_select(1, tail_idx),
                                sin.index_select(1, tail_idx),
                            )
                            if q_pe_cs is not None
                            else None
                        )
                        t_out = self._dispatch_window(
                            force_fp8_prefill=True,
                            q_nope=q_pass.index_select(1, tail_idx),
                            q_pe=q_rot.index_select(1, tail_idx),
                            gate=gate.index_select(1, tail_idx),
                            kv_3d=kv_3d,
                            table=hy_table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            ends=cache.ends,
                            q_len=n_tail,
                            window=self.window,
                            max_width=max_w,
                            step_index_cache=step_index_cache,
                            q_pe_cos_sin=t_cs,
                            return_fp8_ue8m0=False,
                            sink_pad=sink_pad,
                            q_positions=swa_fold["tail_qpos"].unsqueeze(0),
                            tok_req_id=swa_fold["tail_req"],
                            tok_is_real=None,
                            consecutive_group_align=0,
                        )
                    if n_tail == 0 or t_out is not None:
                        combined = torch.zeros(
                            (1, S, self.heads * self.v),
                            dtype=f_out.dtype,
                            device=device,
                        )
                        combined.index_copy_(1, fold_idx, f_out)
                        if t_out is not None:
                            combined.index_copy_(1, swa_fold["tail_idx"], t_out)
                        return combined, next_shared, True
            u_out = self._dispatch_window(
                force_fp8_prefill=True,
                q_nope=q_pass,
                q_pe=q_rot,
                gate=gate,
                kv_3d=kv_3d,
                table=hy_table,
                seq=kv_pool.seq,
                stride_slots=kv_stride_slots,
                n_blocks=kv_pool.n_blocks,
                ends=cache.ends,
                q_len=S,
                window=self.window,
                max_width=max_w,
                step_index_cache=step_index_cache,
                q_pe_cos_sin=q_pe_cs,
                return_fp8_ue8m0=use_o_fp8_ue8m0,
                sink_pad=sink_pad,
                q_positions=tok_q_pos.unsqueeze(0),
                tok_req_id=tok_req_id,
                tok_is_real=real_mask,
            )
            if u_out is not None:
                return u_out, next_shared, True
            return None, next_shared, False

        # Indexed attention across arbitrary ragged B_req >= 1
        meta_sig = (
            int(hy_table.data_ptr()),
            int(kv_pool.seq),
            int(kv_stride_slots),
            int(kv_pool.n_blocks),
        )
        unified_phys_topk = None
        use_dense_unified = False
        if self.is_shared_indexer:
            if (
                shared_topk_indices is not None
                and not torch.is_tensor(shared_topk_indices)
                and "__ragged__" in shared_topk_indices
            ):
                r_phys, r_dense, r_sig = shared_topk_indices["__ragged__"]
                if r_sig == meta_sig:
                    unified_phys_topk = r_phys
                    use_dense_unified = r_dense
                else:
                    return None, next_shared, False
            elif shared_topk_indices is None:
                use_dense_unified = True
            else:
                return None, next_shared, False
        elif self.indexer is not None:
            plan_info = cache.get_cp_indexer_groups(S, ratio=idx_ratio)
            if "empty" in plan_info and plan_info["empty"]:
                return (
                    torch.zeros(
                        (B, S, self.heads * self.v), dtype=hidden.dtype, device=device
                    ),
                    next_shared,
                    True,
                )
            active_max_kv = max(
                (
                    int(cp_plan.req_totals[b])
                    for b, segs in enumerate(cp_plan.req_segs)
                    if any(int(sg.real_q) > 0 for sg in segs)
                ),
                default=0,
            )
            cand = int(self.args.candidate_topk)
            if active_max_kv <= cand:
                use_dense_unified = True
            elif (
                can_flash_indexed
                and not self.indexer.is_token_indexer
                and self.indexer.can_pool_paged(hidden)
                and int(self.indexer.head_dim) == 128
                and int(self.indexer.heads) == 16
                and idx_ratio == 4
                and (cand % 64) == 0
            ):
                q_src_all = (
                    pre_idx_q
                    if pre_idx_q is not None
                    else F.linear(q_resid, self.indexer.query_w)
                )
                hw_all = (
                    pre_idx_hw
                    if pre_idx_hw is not None
                    else F.linear(hidden, self.indexer.head_w)
                )
                seq_pos = cache.sequential_indexer_positions
                if "uniform" in plan_info and plan_info["uniform"]:
                    b_g = int(plan_info["b_g"])
                    s_g = int(plan_info["s_g"])
                    k_max_g = int(plan_info["k_max"])
                    idx_pool = cache.indexer_pool_meta(self.layer_id)
                    idx_pos_g = cache.indexer_position_ids[:b_g, :k_max_g]
                    unified_phys_topk = self._topk_phys_or_translate(
                        hidden_in=hidden.view(b_g, s_g, -1),
                        q_resid_in=(
                            q_resid.view(b_g, s_g, -1)
                            if q_resid is not None
                            else hidden.view(b_g, s_g, -1)
                        ),
                        pos_ids_in=position_ids.view(3, b_g, s_g),
                        idx_pos_g=idx_pos_g,
                        kv_lens_g=cache.ends,
                        k_max_g=k_max_g,
                        table_g=hy_table,
                        kv_pool=kv_pool,
                        kv_stride_slots=kv_stride_slots,
                        cos_sin_g=(cos.view(b_g, s_g, -1), sin.view(b_g, s_g, -1)),
                        rope_cache=rope_cache,
                        idx_pool_g=idx_pool,
                        pre_q=q_src_all.view(b_g, s_g, -1),
                        pre_hw=hw_all.view(b_g, s_g, -1),
                        q_pos_g=plan_info["q_pos"],
                        seq_pos=seq_pos,
                        step_index_cache=step_index_cache,
                        q_grp_g=plan_info["q_grp"],
                        write_starts=cache.write_starts_t,
                    )
                    if unified_phys_topk is None:
                        return None, next_shared, False
                else:
                    q_src_flat = q_src_all.reshape(S, -1)
                    hw_flat = hw_all.reshape(S, -1)
                    cos_flat = cos.reshape(S, -1)
                    sin_flat = sin.reshape(S, -1)
                    if all_real:
                        out_phys_idx = torch.empty(
                            (S, cand), dtype=torch.int32, device=device
                        )
                        out_phys_len = torch.empty(
                            (S,), dtype=torch.int32, device=device
                        )
                    else:
                        out_phys_idx = torch.full(
                            (S, cand), -1, dtype=torch.int32, device=device
                        )
                        out_phys_len = torch.ones(
                            (S,), dtype=torch.int32, device=device
                        )
                    for grp in plan_info["groups"]:
                        b_g = int(grp["b_g"])
                        s_max_g = int(grp["s_max_g"])
                        k_max_g = int(grp["k_max_g"])
                        src_1d = grp["src_idx_1d"]
                        q_src_g = q_src_flat.index_select(0, src_1d).view(
                            b_g, s_max_g, -1
                        )
                        hw_g = hw_flat.index_select(0, src_1d).view(b_g, s_max_g, -1)
                        cos_g = cos_flat.index_select(0, src_1d).view(b_g, s_max_g, -1)
                        sin_g = sin_flat.index_select(0, src_1d).view(b_g, s_max_g, -1)
                        h_stub = hidden[:, :1, :].expand(b_g, s_max_g, -1)
                        pos_stub = position_ids[:, :, :1].expand(3, b_g, s_max_g)
                        idx_pos_g = cache.indexer_position_ids[:b_g, :k_max_g]
                        if grp["is_full_identity"]:
                            idx_pool_g = cache.indexer_pool_meta(self.layer_id)
                            table_g = hy_table
                        else:
                            idx_pool_g = cache.indexer_pool_sub_meta(
                                self.layer_id, grp["req_ids_tuple"], grp["req_ids_t"]
                            )
                            table_g = hy_table.index_select(0, grp["req_ids_t"])
                        tr = self._topk_phys_or_translate(
                            hidden_in=h_stub,
                            q_resid_in=h_stub,
                            pos_ids_in=pos_stub,
                            idx_pos_g=idx_pos_g,
                            kv_lens_g=grp["kv_lens_g"],
                            k_max_g=k_max_g,
                            table_g=table_g,
                            kv_pool=kv_pool,
                            kv_stride_slots=kv_stride_slots,
                            cos_sin_g=(cos_g, sin_g),
                            rope_cache=rope_cache,
                            idx_pool_g=idx_pool_g,
                            pre_q=q_src_g,
                            pre_hw=hw_g,
                            q_pos_g=grp["q_pos_g"],
                            seq_pos=seq_pos,
                            step_index_cache=step_index_cache,
                            q_grp_g=grp["q_grp_g"],
                            write_starts=grp["ws_g"],
                        )
                        if tr is None:
                            return None, next_shared, False
                        p_idx_g, p_len_g = tr
                        paged_kernels.scatter_ragged_phys_topk(
                            p_idx_g,
                            p_len_g,
                            grp["scatter_dst_1d"],
                            out_phys_idx,
                            out_phys_len,
                        )
                    unified_phys_topk = (
                        out_phys_idx.view(S, 1, cand),
                        out_phys_len,
                    )
            else:
                return None, next_shared, False

            if next_shared is not None:
                next_shared["__ragged__"] = (
                    unified_phys_topk,
                    use_dense_unified,
                    meta_sig,
                )

        if unified_phys_topk is not None and can_flash_indexed:
            u_out = self._dispatch_topk(
                force_fp8_prefill=True,
                q_nope=q_pass,
                q_pe=q_rot,
                gate=gate,
                kv_3d=kv_3d,
                table=hy_table,
                seq=kv_pool.seq,
                stride_slots=kv_stride_slots,
                n_blocks=kv_pool.n_blocks,
                kv_lens=cache.ends,
                topk_indices=None,
                width_limit=int(cache.K_max),
                topk_length=None,
                step_index_cache=None,
                fp8_sched_cache=(
                    step_index_cache if step_index_cache is not None else next_shared
                ),
                q_pe_cos_sin=q_pe_cs,
                return_fp8_ue8m0=use_o_fp8_ue8m0,
                sink_pad=sink_pad,
                pre_phys_indices=unified_phys_topk,
                tok_is_real=real_mask,
            )
            if u_out is not None:
                return u_out, next_shared, True
        elif use_dense_unified:
            u_out = self._dispatch_window(
                force_fp8_prefill=True,
                use_dense_indexed=True,
                q_nope=q_pass,
                q_pe=q_rot,
                gate=gate,
                kv_3d=kv_3d,
                table=hy_table,
                seq=kv_pool.seq,
                stride_slots=kv_stride_slots,
                n_blocks=kv_pool.n_blocks,
                ends=cache.ends,
                q_len=S,
                window=None,
                max_width=int(cache.K_max),
                step_index_cache=step_index_cache,
                q_pe_cos_sin=q_pe_cs,
                return_fp8_ue8m0=use_o_fp8_ue8m0,
                sink_pad=sink_pad,
                q_positions=tok_q_pos.unsqueeze(0),
                tok_req_id=tok_req_id,
                tok_is_real=real_mask,
            )
            if u_out is not None:
                return u_out, next_shared, True

        return None, next_shared, False

    def _tp_output_all_reduce(self, out: torch.Tensor) -> torch.Tensor:
        "Sum the rank-partial o_proj output across the attention TP group."
        reducer = self.tp_all_reduce
        if reducer is not None:
            return reducer(out)
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        return all_reduce(out, Group.TP, inplace=True)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
