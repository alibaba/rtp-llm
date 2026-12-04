"""DeepSeek-V4 FP8 Attention with HCA / CSA / SWA-only path selection."""

from __future__ import annotations

import functools
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Dict, Optional, Tuple

import torch
import torch.nn as nn

import rtp_llm.models_py.utils.flash_mla_legacy as _fml_wrapper
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4._fused_inv_rope_fp8_quant_triton import (
    fused_inv_rope_fp8_quant,
)
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_fp8_quant_triton import (
    rmsnorm_fp8_quant_ue8m0,
)
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.chunk_env import dsv4_chunk_tokens_from_env
from rtp_llm.models_py.modules.dsv4.cp import (
    _CP_ROLE_MAIN,
    CPContext,
    cp_all_gather_full_varlen,
)
from rtp_llm.models_py.modules.dsv4.fp8 import _kv_cache_utils as _kv_utils
from rtp_llm.models_py.modules.dsv4.fp8 import _prefill_workspace_attn as _ws_attn
from rtp_llm.models_py.modules.dsv4.fp8 import prefill_meta as _pm
from rtp_llm.models_py.modules.dsv4.fp8._fused_qnorm_quant_triton import (
    can_fuse_qnorm_fp8_ue8m0_quant,
    fused_rmsnorm_fp8_ue8m0_quant,
)
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8, CompressorMeta
from rtp_llm.models_py.modules.dsv4.fp8.indexer import IndexerFP8
from rtp_llm.models_py.modules.dsv4.fp8.prefill_meta import (  # noqa: F401
    BIND_KEEP,
    CsaPrefillMeta,
    HcaPrefillMeta,
    PrefillMeta,
    PrefillQKV,
    SwaPrefillMeta,
    WorkspaceMeta,
    _build_pool_spec,
    bind_attn_cache,
    is_cuda_stream_capturing,
)
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear
from rtp_llm.models_py.utils.memory import dispose_tensor

_DEEPGEMM_MOD = "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear"
_DSV4_FP8_KV_ENTRY_BYTES = 584
_DSV4_FP8_INDEXER_ENTRY_BYTES = 132

_FLASH_MLA_SPARSE_Q_CHUNK = dsv4_chunk_tokens_from_env(
    "DSV4_FLASH_MLA_SPARSE_Q_CHUNK", min_value=0
)
if _FLASH_MLA_SPARSE_Q_CHUNK <= 0:
    raise ValueError("DSV4_FLASH_MLA_SPARSE_Q_CHUNK must be positive")


def _resolve_flash_mla_sparse_fwd() -> Any:
    for name in ("flash_mla_legacy", "flash_mla"):
        mod = sys.modules[name] if name in sys.modules else None
        if mod is not None:
            return mod.flash_mla_sparse_fwd
    return _fml_wrapper.flash_mla_sparse_fwd


def _is_dg_linear(t: type) -> bool:
    return t.__name__ == "CudaFp8DeepGEMMLinear" and t.__module__ == _DEEPGEMM_MOD


def _supports_out_linear(layer: nn.Module) -> bool:
    return _is_dg_linear(type(layer))


def _linear_quant_props(layer: Any) -> Tuple[bool, bool, Any, bool]:
    if layer is None:
        return False, False, None, False
    if _is_dg_linear(type(layer)):
        return True, True, layer.K, bool(layer.scale_ue8m0)
    try:
        q_in = layer.quantize_input is not None
    except AttributeError:
        q_in = False
    try:
        f_q = layer.forward_quantized is not None
    except AttributeError:
        f_q = False
    try:
        k_dim = layer.K
    except AttributeError:
        k_dim = None
    try:
        ue8m0 = bool(layer.scale_ue8m0)
    except AttributeError:
        ue8m0 = False
    return q_in, f_q, k_dim, ue8m0


def _cuda_device_index(device: torch.device) -> int:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"expected a CUDA device, got {device}")
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.lru_cache(maxsize=16)
def _cached_cp_cuda_stream(role: str, idx: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=torch.device("cuda", idx))


def _get_cp_comm_stream(dev: torch.device) -> torch.cuda.Stream:
    return _cached_cp_cuda_stream("comm", _cuda_device_index(dev))


def _get_cp_post_gather_stream(dev: torch.device) -> torch.cuda.Stream:
    return _cached_cp_cuda_stream("post_gather", _cuda_device_index(dev))


def _prepare_wo_a_stacked(
    w_fp8: torch.Tensor, s_raw: torch.Tensor, G: int, R: int, K: int
) -> tuple:
    from deep_gemm.utils.layout import get_mn_major_tma_aligned_packed_ue8m0_tensor

    idx = torch.arange(R, device=s_raw.device) // 128
    s_rep = s_raw.float().view(G, R // 128, K // 128).index_select(-2, idx).contiguous()
    p_s = get_mn_major_tma_aligned_packed_ue8m0_tensor(s_rep)
    return w_fp8.view(G, R, K).contiguous(), p_s


def _slice_fp8_scale(s: torch.Tensor, sl: slice, col: bool) -> torch.Tensor:
    if s.dtype == torch.int32:
        if not col:
            return s[sl]
        ok = sl.start % 512 == 0 and sl.stop % 512 == 0
        assert ok, f"col_slice {sl} not 512-aligned"
        return s[:, sl.start // 512 : sl.stop // 512]
    sb = slice(sl.start // 128, sl.stop // 128)
    return s[:, sb] if col else s[sb]


def _sliced_fp8_linear(weights: dict, wk: str, sk: str, r_sl=None, c_sl=None):
    w, s = weights[wk], weights[sk]
    if r_sl is not None:
        w, s = w[r_sl].contiguous(), _slice_fp8_scale(s, r_sl, False).contiguous()
    if c_sl is not None:
        w, s = w[:, c_sl].contiguous(), _slice_fp8_scale(s, c_sl, True).contiguous()
    return _v4_fp8_linear(w, s)


def _tp_slice(tp_size: int, tp_rank: int, width: int) -> Optional[slice]:
    return slice(tp_rank * width, (tp_rank + 1) * width) if tp_size > 1 else None


def _build_comp_and_idx(lid, ratio, dims_cfg, idx_cfg, lw):
    if not ratio:
        return None, None
    from rtp_llm.utils.model_weight import W

    dim, head_dim, rope_head_dim, max_batch_size, max_seq_len, norm_eps = dims_cfg
    t_map = (("ape", W.v4_compressor_ape), ("wkv", W.v4_compressor_wkv))
    t_map2 = (("wgate", W.v4_compressor_wgate), ("norm", W.v4_compressor_norm))
    cw = {k: lw[t] for k, t in (*t_map, *t_map2)}
    ca = (dim, head_dim, rope_head_dim, ratio, max_batch_size)
    ckw = {"cp_role": _CP_ROLE_MAIN, "norm_eps": norm_eps}
    c = CompressorFP8(*ca, **ckw, compressor_weights=cw)
    c._profile_label = f"L{lid:02d}.{'csa_main' if ratio == 4 else 'hca_main'}"
    c.configure_kv_cache_shape(max_seq_len // ratio)
    if ratio != 4:
        return c, None
    q_lora_rank, index_n_heads, index_head_dim, index_topk = idx_cfg
    ia1 = (dim, q_lora_rank, index_n_heads, index_head_dim, rope_head_dim)
    ia2 = (index_topk, ratio, max_batch_size, max_seq_len)
    ix = IndexerFP8(*ia1, *ia2, norm_eps=norm_eps, layer_weights=lw)
    if ix.compressor is not None:
        ix.compressor._profile_label = f"L{lid:02d}.csa_nested_indexer"
        ix.compressor.configure_kv_cache_shape(max_seq_len // ratio)
    return c, ix


def _qkv_norm_and_quant(attn, qp: torch.Tensor, ws: Any):
    qp2 = qp.reshape(-1, qp.shape[-1])
    if not attn._can_use_qr_fused_quant(qp2, attn.q_norm):
        return attn._rmsnorm_weighted(qp, attn.q_norm).squeeze(0), None
    en = not attn._indexer_can_consume_qr_quant()
    hws = ws is not None and qp2.shape[0] > 0
    sh, f8 = tuple(qp2.shape), torch.float8_e4m3fn
    oq = ws.scratch("attn_qr_fp8", sh, f8) if hws else None
    os_ = ws.scratch_ue8m0_scale("attn_qr_scale", *sh) if hws else None
    on = qp2 if (en and hws) else None
    qkw = {"eps": attn.eps, "group_size": 128, "clamp_eps": 1.0e-4}
    qkw.update(emit_norm=en, out_norm=on, out_q=oq, out_scale=os_)
    return fused_rmsnorm_fp8_ue8m0_quant(qp2, attn.q_norm, **qkw)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _assert_flash_mla_inputs(q, q_ws, idxs, tkl, fc, nh, hd):
    sq, bf16 = int(q.shape[0]), torch.bfloat16
    _req(q.dtype == bf16 and q.is_contiguous(), "prefill Q must be contiguous bfloat16")
    _req(tuple(q.shape[1:]) == (nh, hd), "prefill Q head shape mismatch")
    reused = q.numel() == q_ws.numel() and q.data_ptr() == q_ws.data_ptr()
    _req(reused, "prefill Q must reuse PrefillWorkspace storage")
    row_ok = int(idxs.shape[0]) == sq and int(fc.shape[0]) == sq
    _req(row_ok, "indices/freqs_cis row count mismatch")
    _req(tkl.ndim == 1 and int(tkl.shape[0]) == sq, "topk_length shape mismatch")


class AttentionFP8(nn.Module):
    """DeepSeek-V4 Multi-Head Attention supporting FP8 KV cache and HCA/CSA/SWA modes."""

    prefill_fast_protocol: ClassVar[str] = "dsv4.fp8-attention.v1"
    supports_ppu_prefill_fast: bool = False
    allow_fused_qkv: bool = True
    allow_fused_proj: bool = True
    allow_ws_reuse: bool = True
    allow_cp_coalesce: bool = True
    forward_decode_with_hc_pre: Any = None

    _profile_prefill_name: str = "dsv4.fp8.attn.prefill"
    _pool_spec: Mapping[str, Any] = MappingProxyType({})
    _kv_cache: Any = None
    _block_tables_by_type: Optional[Dict[str, torch.Tensor]] = None
    _cp_ctx: Optional[CPContext] = None
    _prefill_meta_shared: Optional[PrefillMeta] = None
    _fp8_decode_op: Any = None
    freqs_cis: Any = None
    layer_id: int = 0
    compress_ratio: int = 0
    indexer: Any = _kv_utils.OptionalModuleDefault("indexer")
    compressor: Any = _kv_utils.OptionalModuleDefault("compressor")
    wq_a: Any = _kv_utils.OptionalModuleDefault("wq_a")
    wq_b: Any = _kv_utils.OptionalModuleDefault("wq_b")
    wkv: Any = _kv_utils.OptionalModuleDefault("wkv")
    wo_b: Any = _kv_utils.OptionalModuleDefault("wo_b")
    wo_a_w: Any = None

    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        q_lora_rank: int,
        head_dim: int,
        rope_head_dim: int,
        o_lora_rank: int,
        o_groups: int,
        window_size: int,
        compress_ratio: int,
        compress_rope_theta: float,
        rope_theta: float,
        rope_factor: float,
        beta_fast: int,
        beta_slow: int,
        original_seq_len: int,
        max_batch_size: int,
        max_seq_len: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        norm_eps: float = 1e-6,
        layer_weights: Optional[Dict[str, torch.Tensor]] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        *,
        _commit_only: bool = False,
    ):
        super().__init__()
        bad_co = (
            layer_weights is None
            or int(compress_ratio) != 0
            or tp_size <= 0
            or n_heads % tp_size
            or o_groups % tp_size
        )
        if _commit_only and bad_co:
            w_ok = layer_weights is not None
            raise ValueError(
                f"invalid commit-only args: weights={w_ok} ratio={compress_ratio} tp={tp_size}"
            )
        ok_tp = n_heads % tp_size == 0 and o_groups % tp_size == 0
        assert ok_tp and (n_heads * head_dim) % o_groups == 0
        ratio = 0 if _commit_only else int(compress_ratio)
        if ratio not in (0, 4, 128):
            raise ValueError(f"unsupported compress_ratio={ratio}")
        self.layer_id = lid = int(layer_id)
        self._profile_prefill_name = f"dsv4.fp8.attn.L{lid:02d}.prefill"
        self.dim, self.q_lora_rank = int(dim), int(q_lora_rank)
        self.o_lora_rank, self.window_size = int(o_lora_rank), int(window_size)
        self.tp_size, self.tp_rank = int(tp_size), int(tp_rank)
        self.n_heads, self.n_groups = int(n_heads) // tp_size, int(o_groups) // tp_size
        self.head_dim, self.rope_head_dim = int(head_dim), int(rope_head_dim)
        self.eps, self.compress_ratio = float(norm_eps), ratio
        self.softmax_scale = self.head_dim**-0.5
        self._rope_dim, self._rope_max_seq_len = self.rope_head_dim, int(max_seq_len)
        self._rope_o_seq_len = int(original_seq_len) if ratio > 0 else 0
        self._rope_base = float(compress_rope_theta if ratio > 0 else rope_theta)
        self._rope_factor = float(rope_factor)
        self._rope_beta_fast, self._rope_beta_slow = int(beta_fast), int(beta_slow)
        self.freqs_cis = self._kv_cache = self._block_tables_by_type = None
        self._cp_ctx = self._prefill_meta_shared = self._fp8_decode_op = None
        self._pool_spec = _build_pool_spec(self.head_dim, int(index_head_dim))
        from rtp_llm.utils.model_weight import W

        lw = layer_weights
        self.wkv = _v4_fp8_linear(lw[W.v4_attn_wkv_w], lw[W.v4_attn_wkv_s])
        self.kv_norm = lw[W.v4_attn_kv_norm]
        if _commit_only:
            self.attn_sink = self.wq_a = self.wq_b = self.wo_a_w = self.wo_a_s = None
            self.wo_b = self.q_norm = self.compressor = self.indexer = None
            self.register_buffer("_wo_a_stk_w", None, persistent=False)
            self.register_buffer("_wo_a_stk_s", None, persistent=False)
            return
        nh, ng, sf = self.n_heads, self.n_groups, _sliced_fp8_linear
        qb_sl = _tp_slice(tp_size, tp_rank, nh * head_dim)
        wo_sl = _tp_slice(tp_size, tp_rank, ng * o_lora_rank)
        self.wq_a = sf(lw, W.v4_attn_wq_a_w, W.v4_attn_wq_a_s)
        self.wq_b = sf(lw, W.v4_attn_wq_b_w, W.v4_attn_wq_b_s, r_sl=qb_sl)
        wow, wos = lw[W.v4_attn_wo_a_w], lw[W.v4_attn_wo_a_s]
        if wo_sl is not None:
            wow = wow[wo_sl].contiguous()
            wos = _slice_fp8_scale(wos, wo_sl, False).contiguous()
        self.wo_a_w, self.wo_a_s = wow, wos
        sw, ss = _prepare_wo_a_stacked(wow, wos, ng, o_lora_rank, nh * head_dim // ng)
        self.register_buffer("_wo_a_stk_w", sw, persistent=False)
        self.register_buffer("_wo_a_stk_s", ss, persistent=False)
        self.wo_b = sf(lw, W.v4_attn_wo_b_w, W.v4_attn_wo_b_s, c_sl=wo_sl)
        self.q_norm, sink = lw[W.v4_attn_q_norm], lw[W.v4_attn_sink]
        sk_sl = _tp_slice(tp_size, tp_rank, nh)
        self.attn_sink = sink[sk_sl].contiguous() if sk_sl is not None else sink
        dims_cfg = (dim, head_dim, rope_head_dim, max_batch_size, max_seq_len, norm_eps)
        idx_cfg = (q_lora_rank, index_n_heads, index_head_dim, index_topk)
        self.compressor, self.indexer = _build_comp_and_idx(
            lid, ratio, dims_cfg, idx_cfg, lw
        )

    def set_cp_ctx(self, cp_ctx: Optional[CPContext]) -> None:
        self._cp_ctx = cp_ctx

    def _pool_view(self, attn_type: str) -> Optional[torch.Tensor]:
        return _kv_utils.PoolBinding.from_owner(self).pool_view(attn_type)

    def _pool_view_3d_fp8(self, attn_type: str) -> Optional[torch.Tensor]:
        return _kv_utils.PoolBinding.from_owner(self).pool_view_3d_fp8(attn_type)

    def _pool_raw_u8(self, attn_type: str) -> Optional[torch.Tensor]:
        return _kv_utils.PoolBinding.from_owner(self).pool_raw_u8(attn_type)

    def _pool_entries_per_block(self, attn_type: str) -> int:
        return _kv_utils.PoolBinding.from_owner(self).pool_entries_per_block(attn_type)

    def _swa_cp_byte_sliced(self) -> bool:
        return _kv_utils.PoolBinding.from_owner(self).swa_cp_byte_sliced()

    def _swa_entries_per_block(self) -> int:
        if self._swa_cp_byte_sliced():
            raw = self._pool_raw_u8(_kv.SWA_KV)
            if raw is not None:
                return (
                    int(raw.shape[1]) * int(self._cp_ctx.cp_size)
                ) // _kv_utils._DSV4_FP8_KV_ENTRY_BYTES
        return self._pool_entries_per_block(_kv.SWA_KV)

    def _build_swa_cp_byte_compaction(
        self, smap, fepb, site, neg, gather_lens=None
    ) -> Optional[CPByteSlicedSlotCompaction]:
        if not self._swa_cp_byte_sliced():
            return None
        raw = self._pool_raw_u8(_kv.SWA_KV)
        assert raw is not None, "byte-sliced FP8 SWA pool unavailable"
        return _kv_utils.build_swa_cp_byte_compaction_for_raw(
            raw, self._cp_ctx, smap, fepb, site, neg, gather_lens=gather_lens
        )

    def _set_compressor_pool_context(self) -> None:
        _kv_utils.PoolBinding.from_owner(self).set_compressor_pool_context()

    def _clear_compressor_pool_context(self) -> None:
        _kv_utils.PoolBinding.from_owner(self).clear_compressor_pool_context()

    def init_rope_cache(self, device=None) -> None:
        ra = (
            self._rope_dim,
            self._rope_max_seq_len,
            self._rope_o_seq_len,
            self._rope_base,
            self._rope_factor,
            self._rope_beta_fast,
            self._rope_beta_slow,
        )
        fc = precompute_freqs_cis(*ra, device=device)
        self.freqs_cis = fc
        if self.compressor is not None:
            self.compressor.init_rope_cache(fc)
        if self.indexer is not None:
            self.indexer.freqs_cis = fc
            if self.indexer.compressor is not None:
                self.indexer.compressor.init_rope_cache(fc)

    def _get_fp8_decode_op(self):
        if self._fp8_decode_op is None:
            from rtp_llm.models_py.modules.dsv4.fp8.decode.fp8_sparse_attn_decode_op import (
                SparseAttnV4DecodeFp8Op,
            )

            kw = {"n_heads": self.n_heads, "head_dim": self.head_dim}
            self._fp8_decode_op = SparseAttnV4DecodeFp8Op(
                **kw, softmax_scale=self.softmax_scale
            )
        return self._fp8_decode_op

    def _rmsnorm_weighted(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        import flashinfer

        return flashinfer.norm.rmsnorm(
            x.reshape(-1, x.shape[-1]), w, eps=self.eps
        ).view(x.shape)

    def _lin(
        self, layer: nn.Module, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        xi = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        y = layer(xi, out=out) if out is not None else layer(xi)
        return y.view(*x.shape[:-1], y.shape[-1]) if x.dim() > 2 else y

    def _can_reuse_qkv_input_quant(self) -> bool:
        q0, q1, q2, q3 = _linear_quant_props(self.wq_a)
        _, k1, k2, k3 = _linear_quant_props(self.wkv)
        return q0 and q1 and k1 and q2 == k2 and q3 == k3

    def _can_reuse_qkv_input_quant_ue8m0(self) -> bool:
        q0, q1, q2, q3 = _linear_quant_props(self.wq_a)
        _, k1, k2, k3 = _linear_quant_props(self.wkv)
        return q0 and q1 and k1 and q2 == k2 and q3 and k3

    def can_fuse_prefill_attn_norm_input_quant(
        self, x: torch.Tensor, nw: torch.Tensor
    ) -> bool:
        _, _, _, qu = _linear_quant_props(self.wq_a)
        ok = self._can_reuse_qkv_input_quant() and qu
        ok = ok and x.dim() == 2 and x.shape[-1] % 128 == 0
        if not (ok and nw.shape == (x.shape[-1],)):
            return False
        bf = torch.bfloat16
        return all(t.dtype == bf and t.is_cuda and t.is_contiguous() for t in (x, nw))

    def prefill_fused_attn_norm_input_quant(
        self, x: torch.Tensor, nw: torch.Tensor, eps: float
    ):
        with record_function_range("dsv4.fp8.attn.qkv.fused_attn_norm_input_quant"):
            normed, xq, xs = rmsnorm_fp8_quant_ue8m0(
                x, nw, eps=float(eps), group_size=128
            )
            return normed, (xq, xs)

    def _indexer_can_consume_qr_quant(self) -> bool:
        idx = self.indexer
        if idx is None or not self.allow_fused_qkv:
            return idx is None
        if type(idx) is not IndexerFP8:
            return False
        _, _, ik, _ = _linear_quant_props(idx.wq_b)
        return idx.can_use_qr_quant() and ik == int(self.q_lora_rank)

    def _can_use_qr_fused_quant(self, qp: torch.Tensor, qn: torch.Tensor) -> bool:
        _, hfq, qk, qu = _linear_quant_props(self.wq_b)
        ok = (
            self.allow_fused_qkv
            and type(self)._materialize_prefill_q is AttentionFP8._materialize_prefill_q
            and hfq
            and qu
            and qk == int(qp.shape[-1])
            and qp.shape[0] > 0
        )
        return (
            ok
            and can_fuse_qnorm_fp8_ue8m0_quant(qp, qn, group_size=128)
            and qp.data_ptr() % 16 == 0
            and qn.data_ptr() % 16 == 0
        )

    def _lin_from_shared_quant(
        self, layer: nn.Module, q_in, shape: torch.Size, out=None
    ) -> torch.Tensor:
        fn = layer.forward_quantized
        y = fn(*q_in, out=out) if out is not None else fn(*q_in)
        return y.view(*shape[:-1], y.shape[-1])

    def _wo_a_einsum_from_fp8(
        self, o_fp8, o_scale, B: int, S: int, workspace=None
    ) -> torch.Tensor:
        import deep_gemm

        M, G, R = o_fp8.shape[0], o_fp8.shape[1], self.o_lora_rank
        out = _ws_attn.alloc_scratch(
            workspace, "attn_wo_a", (M, G, R), torch.bfloat16, o_fp8.device, M > 0
        )
        a_stk = (self._wo_a_stk_w, self._wo_a_stk_s)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd", (o_fp8, o_scale), a_stk, out, recipe=(1, 1, 128)
        )
        return out.view(B, S, G, R)

    def _opt_ws(self, ws: Any) -> Dict[str, Any]:
        return {"workspace": ws} if (ws is not None and self.allow_ws_reuse) else {}

    def forward_decode(
        self, x: torch.Tensor, attn_metadata: Any, kv_cache: Optional[Any] = None
    ) -> torch.Tensor:
        with bind_attn_cache(self, kv_cache, attn_metadata.pool_block_tables):
            self._set_compressor_pool_context()
            try:
                return self._forward_decode_body(x, attn_metadata)
            finally:
                self._clear_compressor_pool_context()

    def _forward_decode_body(self, x: torch.Tensor, attn_metadata: Any) -> torch.Tensor:
        from rtp_llm.models_py.modules.dsv4.fp8.decode import compute_qkv as _dq
        from rtp_llm.models_py.modules.dsv4.fp8.decode import output_proj as _dop
        from rtp_llm.models_py.modules.dsv4.fp8.decode import write_swa as _dsw

        m, (bsz, q_len, _) = attn_metadata, x.size()
        sp, pids = m.start_pos[:bsz], m.position_ids[: bsz * q_len]
        self._ensure_freqs_cis_bound()
        qkv = _dq.decode_compute_qkv(self, x, pids, return_freqs_cis=False)
        wsm = m.pool_write_slot_mappings
        sm = wsm[_kv.SWA_KV] if _kv.SWA_KV in wsm else None
        sp3 = self._pool_view_3d_fp8(_kv.SWA_KV)
        _dsw.decode_write_swa_fp8(
            qkv.kv, sm, sp3, bsz=bsz, q_len=q_len, head_dim=self.head_dim
        )
        r = self.compress_ratio
        if r == 0:
            o = self._forward_decode_swa_only(qkv.q, bsz, q_len, m)
        elif r == 4:
            o = self._forward_decode_csa(x, qkv, bsz, q_len, sp, pids, m)
        elif r == 128:
            o = self._forward_decode_hca(x, qkv, bsz, q_len, sp, pids, m)
        else:
            raise ValueError(f"unknown compress_ratio={r}")
        fc = self.freqs_cis
        return _dop.decode_output_proj(self, o, fc, bsz, q_len, position_ids=pids)

    def _decode_compressor_meta_from_metadata(
        self,
        meta: Any,
        *,
        state_attn_type: str,
        kv_attn_type: str,
        bsz: int,
        q_len: int,
    ) -> CompressorMeta:
        m, T = meta, bsz * q_len
        st_m, wr_m = m.compressor_state_slot_mappings, m.pool_write_slot_mappings
        st = st_m[state_attn_type] if state_attn_type in st_m else None
        kv = wr_m[kv_attn_type] if kv_attn_type in wr_m else None
        ratios = {_kv.CSA_KV: 4, _kv.INDEXER_KV: 4, _kv.HCA_KV: 128}
        r = ratios[kv_attn_type] if kv_attn_type in ratios else None
        cl_d = m.compressed_lens_per_token
        cl = cl_d[r][:bsz, :q_len] if r in cl_d else None
        a1 = (m.position_ids_long[:T], m.req_id_per_token_long[:T], st[:T], kv[:T])
        a2 = (m.req_id_per_token[:T], True, q_len > 1, m.decode_seq_start_per_req[:bsz])
        return CompressorMeta(*a1, *a2, m.decode_cu_seq_per_req[: bsz + 1], cl)

    def _prepare_decode_swa_ctx(
        self, meta: Any, bsz: int, q_len: int, extra_at: Optional[str]
    ):
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
            get_or_build_sched_meta,
        )

        p = self._pool_view_3d_fp8(_kv.SWA_KV)
        pbt = meta.pool_block_tables
        bt = pbt[_kv.SWA_KV] if (pbt and _kv.SWA_KV in pbt) else None
        if None in (p, bt, meta.swa_abs_idx, meta.swa_global_slots) or bt.numel() <= 0:
            raise RuntimeError(f"[DSV4 decode] SWA missing (L={self.layer_id})")
        win = self.window_size
        skw = {"batch_size": bsz, "q_len": q_len, "num_heads": self.n_heads}
        sched = get_or_build_sched_meta(meta, **skw, topk=win, extra_attn_type=extra_at)
        sl = meta.swa_topk_length[:bsz] if meta.swa_topk_length is not None else None
        stk = meta.swa_global_slots[: bsz * q_len].view(bsz, q_len, win).contiguous()
        return p, bt[:bsz], stk, sched, sl

    def _forward_decode_swa_only(
        self, q: torch.Tensor, bsz: int, q_len: int, meta: Any
    ) -> torch.Tensor:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.attention_kernels import (
            attn_fp8_swa_paged,
        )

        p, bt, tk, sched, sl = self._prepare_decode_swa_ctx(meta, bsz, q_len, None)
        k1 = {"q": q, "swa_pool_3d": p, "attn_sink": self.attn_sink, "topk_length": sl}
        k2 = {"swa_topk_3d": tk, "swa_block_table": bt, "sched_meta": sched}
        return attn_fp8_swa_paged(**k1, **k2, fp8_op=self._get_fp8_decode_op())

    def _forward_decode_cmp_mode(
        self, x, qkv, bsz, q_len, sp, pids, meta, st_t, kv_t, cmp_tk
    ) -> torch.Tensor:
        cm = self._decode_compressor_meta_from_metadata(
            meta, state_attn_type=st_t, kv_attn_type=kv_t, bsz=bsz, q_len=q_len
        )
        self.compressor.forward_decode_vectorized(x, sp, position_ids=pids, meta=cm)
        return self._forward_decode_compressed(
            qkv.q, cmp_tk, bsz, q_len, meta, cmp_attn_type=kv_t
        )

    def _forward_decode_csa(self, x, qkv, bsz, q_len, sp, pids, meta) -> torch.Tensor:
        ikw = {"state_attn_type": _kv.INDEXER_STATE, "kv_attn_type": _kv.INDEXER_KV}
        im = self._decode_compressor_meta_from_metadata(
            meta, **ikw, bsz=bsz, q_len=q_len
        )
        tb = meta.topk_buffer_compressed[:bsz]
        self.indexer.forward_decode_vectorized(
            x, qkv.qr, sp, tb, position_ids=pids, compressor_meta=im
        )
        args = (x, qkv, bsz, q_len, sp, pids, meta, _kv.CSA_STATE, _kv.CSA_KV, tb)
        return self._forward_decode_cmp_mode(*args)

    def _forward_decode_hca(self, x, qkv, bsz, q_len, sp, pids, meta) -> torch.Tensor:
        cr = int(self.compress_ratio)
        ttr = meta.topk_total_by_ratio
        tt = ttr[cr] if cr in ttr else None
        if tt is None:
            raise RuntimeError(
                f"[DSV4 decode HCA] topk_total missing (L={self.layer_id})"
            )
        tk = tt[:bsz, :, self.window_size :]
        args = (x, qkv, bsz, q_len, sp, pids, meta, _kv.HCA_STATE, _kv.HCA_KV, tk)
        return self._forward_decode_cmp_mode(*args)

    def _forward_decode_compressed(
        self, q, cmp_raw, bsz, q_len, meta, cmp_attn_type: str
    ) -> torch.Tensor:
        from rtp_llm.models_py.modules.dsv4.fp8.decode import attention_kernels as _dak
        from rtp_llm.models_py.modules.dsv4.fp8.decode import (
            paged_topk_translator as _dpt,
        )

        sp, sbt, stk, sched, sl = self._prepare_decode_swa_ctx(
            meta, bsz, q_len, cmp_attn_type
        )
        cp = self._pool_view_3d_fp8(cmp_attn_type)
        cbt = (
            meta.pool_block_tables[cmp_attn_type]
            if cmp_attn_type in meta.pool_block_tables
            else None
        )
        if None in (cp, cbt, meta.req_id_per_token) or cbt.numel() <= 0:
            raise RuntimeError(f"[DSV4 decode] cmp missing (L={self.layer_id})")
        T, Kc, cr = bsz * q_len, cmp_raw.shape[-1], int(self.compress_ratio)
        if self.indexer is None and meta.hca_cmp_global_slots is not None:
            cg = meta.hca_cmp_global_slots[:T]
        else:
            tpb = int(meta.paged_pool_tokens_per_block[cmp_attn_type]) // cr
            tkw = {"entries_per_block": self._pool_entries_per_block(cmp_attn_type)}
            tkw["tokens_per_block_for_block_table"] = tpb
            r_id = meta.req_id_per_token[:T]
            cg = _dpt.translate_local_to_global_slots(
                r_id, cbt[:bsz], cmp_raw.reshape(T, Kc), **tkw
            )
        cl_m = meta.compressed_topk_length_by_ratio
        cl = cl_m[cr] if cr in cl_m else None
        k1 = {"q": q, "swa_pool_3d": sp, "cmp_pool_3d": cp, "attn_sink": self.attn_sink}
        k2 = {"swa_topk_3d": stk, "cmp_topk_3d": cg.view(bsz, q_len, Kc).contiguous()}
        k3 = {"swa_block_table": sbt, "sched_meta": sched}
        k3["fp8_op"] = self._get_fp8_decode_op()
        etl = cl[:bsz] if cl is not None else None
        return _dak.attn_fp8_dual_paged(
            **k1, **k2, **k3, topk_length=sl, extra_topk_length=etl
        )

    def _forward_prefill_bound(
        self, x, positions, kv_cache, bt, sq=None
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(
                f"DSv4 Attention prefill expects flat [T, dim]; got shape {tuple(x.shape)}"
            )
        if x.size(0) == 0:
            return x
        with bind_attn_cache(self, kv_cache, bt):
            self._set_compressor_pool_context()
            try:
                with record_function_range(self._profile_prefill_name):
                    return self._forward_prefill(x, positions, shared_input_quant=sq)
            finally:
                self._clear_compressor_pool_context()

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache=None,
        block_tables_by_type=None,
    ) -> torch.Tensor:
        return self._forward_prefill_bound(x, positions, kv_cache, block_tables_by_type)

    def forward_with_shared_input_quant(
        self, x, positions, shared_input_quant, kv_cache=None, block_tables_by_type=None
    ) -> torch.Tensor:
        return self._forward_prefill_bound(
            x, positions, kv_cache, block_tables_by_type, shared_input_quant
        )

    def _should_overlap_cp_for_prefill(self, c: PrefillMeta) -> bool:
        ok = c.cp_on and c.cp_ctx is not None and c.cp_ctx.cp_size > 1
        return (
            ok
            and self.compress_ratio in (4, 128)
            and c.device.type == "cuda"
            and not is_cuda_stream_capturing()
        )

    def _cp_kv_cache_sharded(self, c: Optional[PrefillMeta] = None) -> bool:
        ctx = self._cp_ctx or (c.cp_ctx if c else None)
        return bool(ctx.kv_cache_sharded) if ctx is not None else False

    def _should_async_workspace_reads_for_prefill(self, c: PrefillMeta) -> bool:
        return self._should_overlap_cp_for_prefill(c) and self._cp_kv_cache_sharded(c)

    def _get_cp_gather_stream(self, device: torch.device) -> torch.cuda.Stream:
        return _get_cp_comm_stream(device)

    def _cp_can_coalesce_qkv_compressor(self, x: torch.Tensor, c: PrefillMeta) -> bool:
        ctx = c.cp_ctx
        ok = (
            self.allow_cp_coalesce
            and self._should_overlap_cp_for_prefill(c)
            and type(ctx) is CPContext
            and ctx.seq_len_full <= 32768
            and type(self)._ensure_prefill_kv_full
            is AttentionFP8._ensure_prefill_kv_full
        )
        if not (ok and _ws_attn.is_coalesced_nccl_ready(x)):
            return False

        def _ok(m: Any) -> bool:
            return type(m) is CompressorFP8 and m._cp_ctx is ctx

        if not _ok(self.compressor):
            return False
        if self.compress_ratio == 4:
            ix = self.indexer
            return (
                c.csa_meta is not None
                and type(ix) is IndexerFP8
                and ix._cp_ctx is ctx
                and _ok(ix.compressor)
            )
        return self.compress_ratio == 128 and c.hca_meta is not None

    def _forward_prefill(
        self, x: torch.Tensor, positions: torch.Tensor, shared_input_quant=None
    ) -> torch.Tensor:
        with record_function_range("dsv4.fp8.attn.prefill.common_setup"):
            c = self._prefill_common_setup(x, positions)
        with record_function_range("dsv4.fp8.attn.prefill.compute_qkv"):
            qkv = self._prefill_compute_qkv(x, c, shared_input_quant=shared_input_quant)
        if self._should_overlap_cp_for_prefill(c):
            if self.compress_ratio == 128:
                return self._forward_prefill_hca_overlapped(x, qkv, c)
            if self.compress_ratio == 4:
                return self._forward_prefill_csa_overlapped(x, qkv, c)
        qkv = self._ensure_prefill_kv_full(qkv, c)
        with record_function_range("dsv4.fp8.attn.prefill.swa_write"):
            self._prefill_write_swa_fp8_paged(c, qkv.kv_full)
        if self.compress_ratio == 0:
            return self._forward_prefill_swa_only(qkv, c)
        if self.compress_ratio == 4:
            return self._forward_prefill_csa(x, qkv, c)
        if self.compress_ratio == 128:
            return self._forward_prefill_hca(x, qkv, c)
        raise ValueError(f"unknown compress_ratio={self.compress_ratio}")

    def _forward_prefill_swa_only(
        self, qkv: PrefillQKV, common: PrefillMeta
    ) -> torch.Tensor:
        return _ws_attn.forward_prefill_swa_only(self, qkv, common)

    def _forward_prefill_csa(
        self, x: torch.Tensor, qkv: PrefillQKV, c: PrefillMeta
    ) -> torch.Tensor:
        return _ws_attn.forward_prefill_csa(self, x, qkv, c)

    def _forward_prefill_csa_overlapped(
        self, x: torch.Tensor, qkv: PrefillQKV, common: PrefillMeta
    ) -> torch.Tensor:
        return _ws_attn.forward_prefill_overlapped(self, x, qkv, common, True)

    def _forward_prefill_hca(
        self, x: torch.Tensor, qkv: PrefillQKV, common: PrefillMeta
    ) -> torch.Tensor:
        return _ws_attn.forward_prefill_hca(self, x, qkv, common)

    def _forward_prefill_hca_overlapped(
        self, x: torch.Tensor, qkv: PrefillQKV, common: PrefillMeta
    ) -> torch.Tensor:
        return _ws_attn.forward_prefill_overlapped(self, x, qkv, common, False)

    def _forward_prefill_compressed(self, *args, **kwargs) -> torch.Tensor:
        return _ws_attn.forward_prefill_compressed(self, *args, **kwargs)

    def _attn_via_workspace(self, *args, **kwargs) -> torch.Tensor:
        return _ws_attn.run_workspace_sparse_attn(self, *args, **kwargs)

    def _cp_full_req_ids_and_positions(
        self, common: PrefillMeta
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del self
        return _ws_attn.cp_full_req_ids_and_positions(common)

    @staticmethod
    def _cp_local_full_row_indices(common: PrefillMeta) -> torch.Tensor:
        return _ws_attn.cp_local_full_row_indices(common)

    def _attn_via_workspace_cp_raw_q_merge(
        self, *, qkv, common, workspace_meta, cmp_topk_runtime, cmp_pool_3d, swa_pool_3d
    ) -> torch.Tensor:
        a1 = (self, qkv, common, workspace_meta, cmp_topk_runtime)
        kw = {"cmp_pool_3d": cmp_pool_3d, "swa_pool_3d": swa_pool_3d}
        return _ws_attn.run_workspace_sparse_attn(*a1, raw_q_merge=True, **kw)

    def _set_prefill_meta_shared(self, meta: Optional[PrefillMeta]) -> None:
        self._prefill_meta_shared = meta

    def _ensure_freqs_cis_bound(self) -> None:
        if not self.compress_ratio:
            return
        for m in (self.compressor, self.indexer):
            if m is not None and m.freqs_cis is None:
                m.freqs_cis = self.freqs_cis
        ic = self.indexer.compressor if self.indexer is not None else None
        if ic is not None and ic.freqs_cis is None:
            ic.freqs_cis = self.freqs_cis

    def _validate_reusable_prefill_common(self, *args, **kwargs) -> None:
        _pm.validate_reusable_prefill_common(self, *args, **kwargs)

    def _build_shared_prefill_meta(self, *args, **kwargs) -> PrefillMeta:
        return _pm.build_shared_prefill_meta(self, *args, **kwargs)

    def _prepare_main_compressor_meta(self, a: dict, cpon: bool, ein=None):
        return _pm.prepare_main_compressor_meta(self, a, cpon, ein)

    def _build_csa_prefill_meta(self, *args, **kwargs) -> CsaPrefillMeta:
        return _pm.build_compressed_submeta(self, True, *args, **kwargs)

    def _build_hca_prefill_meta(self, *args, **kwargs) -> HcaPrefillMeta:
        return _pm.build_compressed_submeta(self, False, *args, **kwargs)

    def _build_workspace_meta(self, *args, **kwargs) -> Optional[WorkspaceMeta]:
        return _pm.build_workspace_meta(self, *args, **kwargs)

    def _build_compressor_meta(self, *args, **kwargs):
        return _pm.build_compressor_meta(self, *args, **kwargs)

    def _prefill_common_setup(
        self, x: torch.Tensor, positions: torch.Tensor
    ) -> PrefillMeta:
        del x, positions
        if self._prefill_meta_shared is None:
            raise RuntimeError(
                "AttentionFP8 prefill requires build_and_propagate_prefill_meta_fp8; standalone prefill is unsupported."
            )
        return self._prefill_meta_shared

    def _build_swa_prefill_meta_varlen(self, *args, **kwargs) -> SwaPrefillMeta:
        return _pm.build_swa_prefill_meta_varlen(self, *args, **kwargs)

    def _prefill_compute_qkv(
        self, x: torch.Tensor, c: PrefillMeta, shared_input_quant=None
    ) -> PrefillQKV:
        x3, ws, bf = x.unsqueeze(0), c.workspace, torch.bfloat16
        rows = int(x.shape[0]) if x.dim() == 2 else int(x.numel() // x.shape[-1])
        sq = None
        if self._can_reuse_qkv_input_quant():
            sq = shared_input_quant
            if sq is None:
                sq = self.wq_a.quantize_input(x3.reshape(-1, x3.shape[-1]))

        def _proj(layer: nn.Module, name: str) -> torch.Tensor:
            can_s = ws is not None and rows > 0 and _supports_out_linear(layer)
            buf = ws.scratch(name, (rows, int(layer.N)), bf) if can_s else None
            if sq is not None:
                return self._lin_from_shared_quant(layer, sq, x3.shape, out=buf)
            return self._lin(layer, x3, out=buf)

        with record_function_range("dsv4.fp8.attn.qkv.q_lora_a_norm"):
            qp = _proj(self.wq_a, "attn_q_proj")
            qr, qrq = _qkv_norm_and_quant(self, qp, ws)

        with record_function_range("dsv4.fp8.attn.qkv.kv_proj_rope"):
            kvi = _proj(self.wkv, "attn_kv_in")
            use_kb = ws is not None and rows > 0 and self.allow_fused_qkv
            use_kb = use_kb and kvi.is_cuda and kvi.is_contiguous()
            kname = "attn_kv_local" if c.cp_on else "attn_kv_full"
            kvb = ws.scratch(kname, tuple(kvi.shape), kvi.dtype) if use_kb else None
            okw = (
                {"eps": self.eps, "out": kvb} if kvb is not None else {"eps": self.eps}
            )
            kv = fused_rmsnorm_rope(kvi, self.kv_norm, c.freqs_cis, c.rd, **okw)

        if not c.cp_on:
            return PrefillQKV(qr=qr, q=None, kv_full=kv.squeeze(0), qr_quant=qrq)
        kvl = kv.reshape(kv.size(0) * kv.size(1), *kv.shape[2:])
        qkv = PrefillQKV(qr=qr, q=None, kv_full=None, qr_quant=qrq, kv_local=kvl)
        if self._cp_can_coalesce_qkv_compressor(x, c):
            return qkv
        return self._ensure_prefill_kv_full(qkv, c)

    def _materialize_prefill_q(self, qkv: PrefillQKV, c: PrefillMeta) -> PrefillQKV:
        if qkv.q is not None:
            return qkv
        if c.workspace is None:
            raise RuntimeError("prefill workspace not bound")
        with record_function_range("dsv4.fp8.attn.qkv.q_lora_b_rope"):
            _, hfq, _, _ = _linear_quant_props(self.wq_b)
            use_fq = qkv.qr_quant is not None and hfq
            if use_fq:
                sl = int(qkv.qr_quant[0].shape[0])
                qf = c.workspace.prefill_q(sl).view(sl, self.n_heads * self.head_dim)
                ql = self.wq_b.forward_quantized(*qkv.qr_quant, out=qf)
            else:
                assert qkv.qr is not None
                sl = int(qkv.qr.reshape(-1, qkv.qr.shape[-1]).shape[0])
                qf = c.workspace.prefill_q(sl).view(sl, self.n_heads * self.head_dim)
                ql = self._lin(self.wq_b, qkv.qr.unsqueeze(0), out=qf)
            ql = ql.view(1, sl, self.n_heads, self.head_dim)
            ql = fused_rmsnorm_rope(ql, None, c.freqs_cis, c.rd, eps=self.eps, out=ql)
        return qkv._replace(q=ql.squeeze(0))

    def _ensure_prefill_kv_full(self, qkv: PrefillQKV, c: PrefillMeta) -> PrefillQKV:
        if qkv.kv_full is not None:
            return qkv
        pn = f"dsv4.cp.all_gather.L{self.layer_id:02d}.swa_kv_full.varlen"
        ag = cp_all_gather_full_varlen
        kf = ag(qkv.kv_local, c.cp_ctx, profile_name=pn) if c.cp_on else qkv.kv_local
        return qkv._replace(kv_full=kf, kv_local=None)

    def _prefill_write_swa_fp8_paged(
        self, c: PrefillMeta, kv_full: torch.Tensor
    ) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8 import _swa_kv_insert_triton as _ins

        m = c.swa_meta
        if m is None or m.slot_mapping is None:
            return
        bs, sk = self._swa_cp_byte_sliced(), _kv.SWA_KV
        pool = self._pool_raw_u8(sk) if bs else self._pool_view_3d_fp8(sk)
        if pool is None:
            return
        k = kv_full.reshape(-1, self.head_dim)
        if k.dtype != torch.bfloat16:
            k = k.to(torch.bfloat16)
        if bs:
            cp = c.cp_ctx
            kw = {"full_entries_per_block": self._swa_entries_per_block()}
            kw.update(cp_rank=int(cp.cp_rank), cp_size=int(cp.cp_size))
            _ins.quantize_and_insert_k_cache_cp_byte_sliced(
                k, pool, m.slot_mapping, **kw, compaction=m.slot_compaction
            )
        else:
            _ins.quantize_and_insert_k_cache(k, pool, m.slot_mapping)

    def _flash_mla_sparse_fwd_chunked_projected(
        self,
        *,
        q,
        kv,
        indices,
        topk_length,
        freqs_cis,
        prefill_workspace,
        profile_name,
        out=None,
    ) -> torch.Tensor:
        if prefill_workspace is None:
            raise AssertionError("prefill workspace not bound")
        sq, bf16 = int(q.shape[0]), torch.bfloat16
        if sq <= 0:
            raise AssertionError("requires at least one Q row")
        q_ws = prefill_workspace.prefill_q(sq)
        _assert_flash_mla_inputs(
            q, q_ws, indices, topk_length, freqs_cis, self.n_heads, self.head_dim
        )
        flash_mla = _resolve_flash_mla_sparse_fwd()
        cr = min(_FLASH_MLA_SPARSE_Q_CHUNK, sq)
        if out is None:
            re = prefill_workspace.reuse_layer_out_scratch
            oa = (prefill_workspace, "attn_out", (sq, self.dim), bf16, q.device, re)
            out = _ws_attn.alloc_scratch(*oa)
        ws_kw = self._opt_ws(prefill_workspace)
        for st in range(0, sq, cr):
            sl = slice(st, min(st + cr, sq))
            fkw = {"q": q[sl], "indices": indices[sl], "topk_length": topk_length[sl]}
            fkw.update(kv=kv, sm_scale=self.softmax_scale, attn_sink=self.attn_sink)
            with record_function_range(profile_name):
                op, _, _ = flash_mla(**fkw)
            self._prefill_output_proj_into(op, freqs_cis[sl], out=out[sl, :], **ws_kw)
            dispose_tensor(op)
        self._prefill_output_all_reduce(out)
        return out

    def _attn_fp8_swa_via_kv_full(
        self, qkv: PrefillQKV, c: PrefillMeta
    ) -> torch.Tensor:
        ti = c.topk_idxs.squeeze(0) if c.topk_idxs.dim() == 3 else c.topk_idxs
        idx, tl = ti.unsqueeze(1).to(torch.int32), c.swa_meta.topk_length_kv_full
        k1 = {"q": qkv.q, "kv": qkv.kv_full.unsqueeze(1), "freqs_cis": c.freqs_cis}
        k1.update(indices=idx, topk_length=tl, prefill_workspace=c.workspace)
        pn = "dsv4.fp8.attn.swa.flash_mla_kv_full"
        out = self._flash_mla_sparse_fwd_chunked_projected(**k1, profile_name=pn)
        if c.workspace is None or not c.workspace.owns_tensor(qkv.kv_full):
            dispose_tensor(qkv.kv_full)
        return out

    def _attn_fp8_swa_via_concat(self, qkv: PrefillQKV, c: PrefillMeta) -> torch.Tensor:
        m, bs = c.swa_meta, self._swa_cp_byte_sliced()
        ru8 = self._pool_raw_u8(_kv.SWA_KV) if bs else None
        p3 = None if bs else self._pool_view_3d_fp8(_kv.SWA_KV)
        if (ru8 if bs else p3) is None:
            raise RuntimeError("FP8 SWA pool unavailable")
        B, D, ws, bf = c.batch_size, self.head_dim, c.workspace, torch.bfloat16
        ur = m.cu_swa_offsets is not None
        wshape = (max(m.total_ws_rows, 1), D) if ur else (B, m.M, D)
        ws_buf = _ws_attn.alloc_scratch(ws, "attn_ws", wshape, bf, qkv.q.device)
        if m.prefix_len_max > 0:
            _ws_attn.gather_swa_prefix_sync(self, ws_buf, bs, ru8, p3, c.cp_ctx, 0, m)
        ws_flat = ws_buf if ur else ws_buf.view(B * m.M, D)
        span = "dsv4.fp8.attn.swa_concat.overlay_new_k"
        oa = (ws, ws_flat, m.slot_in_flat, qkv.kv_full, D, span)
        _ws_attn.overlay_new_k_and_dispose(*oa)
        idx = m.combined_indices.unsqueeze(1)
        k1 = {"q": qkv.q, "kv": ws_flat.unsqueeze(1), "freqs_cis": c.freqs_cis}
        k1.update(indices=idx, topk_length=m.combined_lens, prefill_workspace=ws)
        pn = "dsv4.fp8.attn.swa_concat.flash_mla"
        return self._flash_mla_sparse_fwd_chunked_projected(**k1, profile_name=pn)

    def _prefill_output_all_reduce(self, out: torch.Tensor) -> None:
        if self.tp_size <= 1:
            return
        from rtp_llm.models_py.distributed.collective_torch import all_reduce

        with record_function_range("dsv4.fp8.attn.out.tp_all_reduce"):
            r = all_reduce(out, Group.TP, inplace=True)
            if r is not out:
                out.copy_(r)

    def _prefill_output_proj(
        self, o: torch.Tensor, freqs_cis: torch.Tensor, *, workspace=None
    ) -> torch.Tensor:
        sl, ws, bf = o.shape[-3], workspace, torch.bfloat16
        re = ws is not None and ws.reuse_layer_out_scratch and sl > 0
        sh = (int(sl), self.dim)
        out = _ws_attn.alloc_scratch(ws, "attn_out", sh, bf, o.device, re)
        kw = self._opt_ws(workspace)
        self._prefill_output_proj_into(o, freqs_cis, out=out, **kw)
        return out

    def _prefill_output_proj_into(
        self,
        o: torch.Tensor,
        freqs_cis: torch.Tensor,
        *,
        out: torch.Tensor,
        workspace=None,
    ) -> None:
        o3 = o.view(-1, self.n_heads, self.head_dim)
        ng, hd = self.n_groups, self.head_dim
        sl, hpg, rh = o3.shape[0], self.n_heads // ng, self.rope_head_dim
        fbuf = sbuf = None
        ok_dim = self.n_heads % ng == 0 and hd % 128 == 0 and hd // 128 <= 4
        can_buf = workspace is not None and sl > 0 and ok_dim and self.allow_fused_proj
        if can_buf:
            f8 = torch.float8_e4m3fn
            fbuf = workspace.scratch("attn_out_fp8", (ng, sl, hpg * hd), f8)
            sbuf = workspace.scratch_inv_rope_scale("attn_out_scale", sl, ng, hpg)
        qkw = {"n_groups": ng, "heads_per_group": hpg, "nope_dim": hd - rh}
        qkw.update(rope_head_dim=rh, fp8_buf=fbuf, scale_buf=sbuf)
        with record_function_range("dsv4.fp8.attn.out.fused_inv_rope_quant"):
            of8, osc = fused_inv_rope_fp8_quant(o3, freqs_cis, **qkw)
        kw = self._opt_ws(workspace)
        op = self._wo_a_einsum_from_fp8(of8, osc, 1, sl, **kw)
        with record_function_range("dsv4.fp8.attn.out.wo_b"):
            self.wo_b(op.flatten(2).reshape(sl, -1), out=out)


class CommitOnlyAttentionFP8(AttentionFP8):
    """Minimal SWA attention state required by DSpARK's commit path."""

    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["_commit_only"] = True
        super().__init__(*args, **kwargs)
