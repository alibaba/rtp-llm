"""DeepSeek-V4 Compressor — FP8 KV pool path (per-token state pool)."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as _cc
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_cp_state as _cs
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as _cvt
from rtp_llm.models_py.modules.dsv4.fp8 import _fused_compressor_meta_triton as fcmt
from rtp_llm.models_py.modules.dsv4.fp8._compressor_cp_state import (
    _build_cp_full_state_read_cache,
    _cp_sliced_state_read_needed,
)
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import PoolBackedModule
from rtp_llm.ops.compute_ops import rtp_llm_ops

cp_all_gather_full_async = _cp.cp_all_gather_full_async
cp_wait_gather_full = _cp.cp_wait_gather_full
build_cos_sin_cache = _cvt.build_cos_sin_cache
run_fused_compress_kv_write = _cvt.run_fused_compress_kv_write
run_save_partial_states = _cvt.run_save_partial_states

try:
    _CUBLAS_GEMM_BF16_BF16_FP32 = rtp_llm_ops.cublas_gemm_bf16_bf16_fp32
except AttributeError:
    _CUBLAS_GEMM_BF16_BF16_FP32 = None
_SHARED_COS_SIN_CACHE = weakref.WeakValueDictionary()
_T, _OptT = torch.Tensor, Optional[torch.Tensor]


def _linear_bf16_bf16_fp32(x: _T, w: _T) -> _T:
    assert x.dtype == torch.bfloat16 == w.dtype
    assert (
        _CUBLAS_GEMM_BF16_BF16_FP32 is not None
        and x.is_contiguous()
        and w.is_contiguous()
    )
    y = _CUBLAS_GEMM_BF16_BF16_FP32(x.reshape(-1, x.shape[-1]), w)
    return y.reshape(*x.shape[:-1], w.shape[0])


@dataclass(frozen=True)
class CompressorMeta:
    """Pre-computed per-token launch metadata."""

    positions: _T
    b_idx: _T
    state_slots: _OptT
    kv_slots: _OptT
    token_to_req: _T
    has_prefix: bool
    is_batched: bool = False
    seq_start_per_req: _OptT = None
    cu_seq_per_req: _OptT = None
    compressed_lens_per_token: _OptT = None
    active_state_indices: _OptT = None
    raw_boundary_indices: _OptT = None
    cached_boundary_indices: _OptT = None
    active_boundary_indices: _OptT = None
    can_skip_state_cache_read: bool = False
    cp_state_tail_rows: int = 0
    any_cached_boundary_global: bool = True


@dataclass
class _CompressorPending:
    """In-flight state between start_prefill and finish_prefill."""

    fused_flat: _T
    fused_gather_handle: Optional[Any]
    sp: int
    bsz: int
    seqlen: int
    meta: Optional[CompressorMeta]
    out_dim: int
    profile_label: Optional[str] = None
    unpad_restore: _OptT = None
    state_read_cache_override: Optional[Tuple[_T, _T]] = None


class _CompressorNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))


class CompressorFP8(PoolBackedModule):
    """FP8 KV cache compressor — vLLM-aligned per-token state pool path."""

    overlap: bool = False
    head_dim: int = _cc.KV_HEAD_DIM
    _kv_cache_t: int = 0
    freqs_cis: _OptT = None
    _cos_sin_cache: _OptT = None
    _cp_ctx: Optional[_cp.CPContext] = None
    _kv_cache_sharded: bool = False
    _profile_label: Optional[str] = None
    _kv_pool_view = _kv_block_table = _state_pool_3d = _state_block_table = None
    _kv_eb = _kv_tokens_per_block = _kv_owner_tokens_per_block = 0
    _state_eb = _state_tokens_per_block = 0

    def __init__(
        self,
        dim: int,
        head_dim: int,
        rope_head_dim: int,
        compress_ratio: int,
        max_batch_size: int,
        *,
        cp_role: str,
        norm_eps: float = 1e-6,
        rotate: bool = False,
        compressor_weights: Optional[Dict[str, _T]] = None,
    ):
        del max_batch_size
        super().__init__()
        cw = compressor_weights
        assert head_dim in (_cc.KV_HEAD_DIM, _cc.INDEXER_HEAD_DIM) and cw is not None
        assert cp_role in (_cp._CP_ROLE_MAIN, _cp._CP_ROLE_INDEXER)
        self.dim, self.head_dim, self._cp_role = dim, head_dim, cp_role
        self.rope_head_dim, self.compress_ratio = rope_head_dim, compress_ratio
        self.overlap, self.rotate, self.norm_eps = compress_ratio == 4, rotate, norm_eps
        self.coff = coff = 1 + self.overlap
        eb = (
            _cc.KV_ENTRY_BYTES
            if head_dim == _cc.KV_HEAD_DIM
            else _cc.INDEXER_ENTRY_BYTES
        )
        self._pool_entry_bytes = eb
        self.ape = nn.Parameter(cw["ape"].float().contiguous(), requires_grad=False)
        self.wkv = nn.Linear(dim, coff * head_dim, bias=False)
        self.wgate = nn.Linear(dim, coff * head_dim, bias=False)
        self.norm, self._wkv_wgate_fused = _CompressorNorm(head_dim), None
        bf16 = torch.bfloat16
        with torch.no_grad():
            self.wkv.weight = nn.Parameter(cw["wkv"].to(bf16), requires_grad=False)
            self.wgate.weight = nn.Parameter(cw["wgate"].to(bf16), requires_grad=False)
            self.norm.weight = nn.Parameter(cw["norm"].to(bf16), requires_grad=False)
        self._fuse_wkv_wgate(coff)

    def _fuse_wkv_wgate(self, coff: int) -> None:
        od = coff * self.head_dim
        with torch.no_grad():
            wp = [
                self.wkv.weight.to(torch.bfloat16),
                self.wgate.weight.to(torch.bfloat16),
            ]
            self._wkv_wgate_fused = f = torch.cat(wp, dim=0).contiguous()
            self.wkv.weight = nn.Parameter(f[:od], requires_grad=False)
            self.wgate.weight = nn.Parameter(f[od:], requires_grad=False)

    def _window_size(self) -> int:
        return (1 + int(self.overlap)) * self.compress_ratio

    def _cp_profile_name(self, profile_label: Optional[str]) -> str:
        lbl = profile_label or self._profile_label
        if not lbl:
            role = "indexer" if self._cp_role == _cp._CP_ROLE_INDEXER else "attn"
            lbl = f"{role}.ratio{self.compress_ratio}.hd{self.head_dim}"
        return f"dsv4.cp.all_gather.{lbl}.kv_score"

    def configure_kv_cache_shape(self, kv_cache_t: int) -> None:
        self._kv_cache_t = int(kv_cache_t)

    def set_cp_ctx(self, cp_ctx: Optional[_cp.CPContext]) -> None:
        self._cp_ctx = cp_ctx
        self._kv_cache_sharded = bool(
            cp_ctx and cp_ctx.kv_cache_sharded and cp_ctx.cp_size > 1
        )

    def _kv_pool_rows(self) -> int:
        pv = self._kv_pool_view
        return 0 if pv is None else int(pv.numel() // pv.shape[-1])

    def _has_pools(self) -> bool:
        return (
            self._state_pool_3d is not None
            and self._kv_pool_view is not None
            and self._state_block_table is not None
            and self._kv_block_table is not None
        )

    def _pools_ready(self) -> bool:
        return (
            self._state_pool_3d is not None
            and self._kv_pool_view is not None
            and self._kv_eb > 0
        )

    def prepare_metadata(
        self,
        positions: _T,
        b_idx: _T,
        has_prefix: bool,
        is_batched: bool = False,
        seq_start_per_req: _OptT = None,
        cu_seq_per_req: _OptT = None,
        prefix_lengths_host: Optional[Tuple[int, ...]] = None,
        host_input_lengths: Optional[Tuple[int, ...]] = None,
    ) -> CompressorMeta:
        pos, ss, cu = positions, seq_start_per_req, cu_seq_per_req
        assert pos.dim() == 1 == b_idx.dim() and pos.numel() == b_idx.numel()
        if self._state_block_table is None or self._state_eb <= 0:
            t2r = b_idx.to(torch.int32)
            return CompressorMeta(
                pos, b_idx, None, None, t2r, has_prefix, is_batched, ss, cu
            )
        assert ss is not None and cu is not None
        if not fcmt._TRITON_AVAILABLE:
            raise RuntimeError("DSV4 FP8 compressor requires Triton metadata")
        return _cs._prepare_compressor_metadata_core(
            self,
            pos,
            b_idx,
            has_prefix,
            is_batched,
            ss,
            cu,
            prefix_lengths_host,
            host_input_lengths,
            fcmt.fused_compressor_slot_mapping,
            CompressorMeta,
        )

    def init_rope_cache(self, freqs_cis: _T) -> None:
        self.freqs_cis = freqs_cis
        key = (
            id(freqs_cis),
            freqs_cis.device,
            tuple(map(int, freqs_cis.shape)),
            freqs_cis.dtype,
        )
        shared = _SHARED_COS_SIN_CACHE.get(key)
        if shared is None:
            shared, _ = build_cos_sin_cache(freqs_cis)
            _SHARED_COS_SIN_CACHE[key] = shared
        self._cos_sin_cache = shared

    def _build_read_cache(self, ss, cp_ctx, **kw):
        kw.update(seq_start_per_req=ss, token_count=self._window_size())
        kw["state_tokens_per_block"] = self._state_tokens_per_block
        sc, bt = self._state_pool_3d, self._state_block_table
        return _build_cp_full_state_read_cache(sc, bt, int(cp_ctx.cp_size), **kw)

    def _resolve_read_cache(
        self, meta, eff_ss, *, raw_disabled, state_read_cache_override
    ):
        if state_read_cache_override is not None:
            return state_read_cache_override
        if _cp_sliced_state_read_needed(meta, self._cp_ctx, raw_disabled):
            assert self._cp_ctx is not None
            with record_function_range(
                "dsv4.fp8.compressor.launch.cp_gather_state_read_cache"
            ):
                tail = 0 if raw_disabled else meta.cp_state_tail_rows
                return self._build_read_cache(
                    eff_ss, self._cp_ctx, selection_cache_key=meta, tail_rows=tail
                )
        return self._state_pool_3d, self._state_block_table

    def _fused_linear(self, x: _T, w: _T) -> _T:
        return _linear_bf16_bf16_fp32(x, w)

    def _launch(
        self,
        kv_flat,
        score_flat,
        meta,
        seq_start=None,
        is_decode: bool = False,
        *,
        unpad_restore=None,
        state_read_cache_override=None,
    ):
        del is_decode
        a = (
            kv_flat,
            score_flat,
            meta,
            seq_start,
            unpad_restore,
            state_read_cache_override,
        )
        _cs._run_compressor_launch_core(
            self, *a, run_save_partial_states, run_fused_compress_kv_write
        )

    def start_prefill(
        self,
        x,
        start_pos,
        *,
        meta=None,
        cp_gather_stream=None,
        profile_label=None,
        workspace,
    ) -> Optional[_CompressorPending]:
        fused = self.compute_prefill_fused(x, start_pos)
        if fused is None:
            return None
        fused_flat, sp, bsz, seqlen, out_dim = fused
        cp_ctx, handle = self._cp_ctx, None
        if _cp.cp_should_gather(cp_ctx, start_pos):
            assert (
                cp_ctx is not None
                and meta is not None
                and int(meta.positions.numel()) == int(cp_ctx.seq_len_full)
            )
            g_s = (
                cp_gather_stream
                if (cp_gather_stream is not None or not fused_flat.is_cuda)
                else torch.cuda.Stream(device=fused_flat.device)
            )
            lbl = f".{profile_label}" if profile_label else ""
            ckw = {
                "stream": g_s,
                "profile_name": self._cp_profile_name(profile_label),
                "workspace": workspace,
                "cp_role": self._cp_role,
            }
            with record_function_range(
                f"dsv4.fp8.compressor.prefill{lbl}.cp_gather_kv_score"
            ):
                handle = cp_all_gather_full_async(fused_flat, cp_ctx, **ckw)
        return _CompressorPending(
            fused_flat, handle, sp, bsz, seqlen, meta, out_dim, profile_label
        )

    def _wait_cp_gather(self, handle: Any) -> Tuple[_T, _OptT]:
        if (
            type(self)._launch is CompressorFP8._launch
            and type(handle) is _cp.CPCudaAsyncGatherHandle
        ):
            if not handle.cp_ctx.unpad_restore_is_prefix:
                if handle.cp_ctx.unpad_restore.device == handle.gathered.device:
                    return _cp.cp_wait_gather_raw(handle), handle.cp_ctx.unpad_restore
        return cp_wait_gather_full(handle), None

    def compute_prefill_fused(self, x: _T, start_pos):
        bsz, seqlen = (
            (1, int(x.size(0))) if x.dim() == 2 else (int(x.size(0)), int(x.size(1)))
        )
        sp = int(start_pos.item()) if torch.is_tensor(start_pos) else int(start_pos)
        if not self._pools_ready():
            return None
        out_dim = (1 + self.overlap) * self.head_dim
        with record_function_range("dsv4.fp8.compressor.prefill.fused_linear"):
            fused_flat = self._fused_linear(x, self._wkv_wgate_fused).reshape(
                bsz * seqlen, -1
            )
        return fused_flat, sp, bsz, seqlen, out_dim

    def _cp_state_read_eligible(self, meta, cp_ctx) -> bool:
        bt, sc = self._state_block_table, self._state_pool_3d
        if not (
            meta
            and cp_ctx
            and sc is not None
            and bt is not None
            and int(bt.numel()) > 0
            and sc.is_cuda
        ):
            return False
        if (
            not meta.is_batched
            or meta.seq_start_per_req is None
            or meta.cu_seq_per_req is None
        ):
            return False
        return _cp_sliced_state_read_needed(meta, cp_ctx, raw_disabled=False)

    def prepare_cp_state_read_payload(
        self, meta, cp_ctx, *, slot_key="compressor.state_read.payload"
    ):
        return _cs._prepare_cp_state_read_payload_core(self, meta, cp_ctx, slot_key)

    def finalize_cp_state_read_cache(
        self,
        meta,
        cp_ctx,
        prepared,
        gathered_payload,
        *,
        read_cache_slot_key="compressor.state_read_cache",
    ):
        return _cs._finalize_cp_state_read_cache_core(
            self, meta, cp_ctx, prepared, gathered_payload, read_cache_slot_key
        )

    def make_prefill_pending_from_gathered(
        self,
        *,
        fused_flat,
        sp,
        bsz,
        seqlen,
        out_dim,
        meta,
        unpad_restore,
        state_read_cache_override=None,
        profile_label=None,
    ) -> _CompressorPending:
        p1 = (fused_flat, None, sp, bsz, seqlen, meta, out_dim, profile_label)
        return _CompressorPending(*p1, unpad_restore, state_read_cache_override)

    def wait_prefill_gather(self, pending: Optional[_CompressorPending]) -> None:
        if pending is None or pending.fused_gather_handle is None:
            return
        lbl = f".{pending.profile_label}" if pending.profile_label else ""
        with record_function_range(
            f"dsv4.fp8.compressor.prefill{lbl}.cp_wait_kv_score"
        ):
            ff, ur = self._wait_cp_gather(pending.fused_gather_handle)
            pending.fused_flat, pending.unpad_restore = ff, ur
            pending.fused_gather_handle = None

    def finish_prefill(self, pending: Optional[_CompressorPending]) -> None:
        if pending is None:
            return
        self.wait_prefill_gather(pending)
        fused_flat, out_dim, meta = pending.fused_flat, pending.out_dim, pending.meta
        with record_function_range("dsv4.fp8.compressor.prefill.split_kv_score"):
            assert fused_flat.dim() == 2 and fused_flat.size(1) == 2 * out_dim
            kv_flat, score_flat = fused_flat[:, :out_dim], fused_flat[:, out_dim:]
        if meta is None:
            with record_function_range("dsv4.fp8.compressor.prefill.build_meta"):
                a = (self, pending.sp, pending.bsz, pending.seqlen, fused_flat.device)
                meta = build_prefill_metadata(*a)
        kw: Dict[str, Any] = {"seq_start": None if meta.is_batched else pending.sp}
        src_o = pending.state_read_cache_override
        if src_o is not None and type(self)._launch is CompressorFP8._launch:
            kw["state_read_cache_override"] = src_o
        if pending.unpad_restore is not None:
            kw["unpad_restore"] = pending.unpad_restore
        with record_function_range("dsv4.fp8.compressor.prefill.launch"):
            self._launch(kv_flat, score_flat, meta, **kw)

    def forward(
        self, x: _T, start_pos, sequence_lengths: _OptT = None, meta=None, *, workspace
    ) -> _OptT:
        del sequence_lengths
        self.finish_prefill(
            self.start_prefill(x, start_pos, meta=meta, workspace=workspace)
        )
        return None

    def _build_decode_meta(self, start_pos, position_ids, bsz: int, q_len: int, dev):
        if position_ids is None:
            pos = start_pos.to(device=dev, dtype=torch.long).reshape(bsz)
            b_idx, ss = torch.arange(bsz, device=dev, dtype=torch.long), pos
        else:
            pos = (
                position_ids.to(device=dev, dtype=torch.long)
                .reshape(bsz * q_len)
                .contiguous()
            )
            b_idx = (
                torch.arange(bsz, device=dev, dtype=torch.long)
                .repeat_interleave(q_len)
                .contiguous()
            )
            ss = pos.view(bsz, q_len)[:, 0].to(torch.long).contiguous()
        cu = torch.arange(0, (bsz + 1) * q_len, q_len, device=dev, dtype=torch.long)
        kw = {
            "has_prefix": True,
            "is_batched": position_ids is not None and q_len > 1,
            "seq_start_per_req": ss,
        }
        return self.prepare_metadata(pos, b_idx, **kw, cu_seq_per_req=cu)

    def forward_decode_vectorized(self, x, start_pos, meta=None, position_ids=None):
        bsz, q_len = int(x.size(0)), int(x.size(1))
        assert position_ids is not None or q_len == 1
        if not self._pools_ready():
            return None
        T, out_dim = bsz * q_len, (1 + self.overlap) * self.head_dim
        fused = self._fused_linear(x, self._wkv_wgate_fused)
        if meta is None:
            meta = self._build_decode_meta(
                start_pos, position_ids, bsz, q_len, x.device
            )
        self._launch(
            fused[..., :out_dim].view(T, -1),
            fused[..., out_dim:].view(T, -1),
            meta,
            is_decode=True,
        )
        return None


def _build_prefill_positions(sp: int, bsz: int, seqlen: int, device):
    assert bsz == 1, f"_build_prefill_positions is B==1 only; got bsz={bsz}"
    p = torch.arange(sp, sp + seqlen, device=device, dtype=torch.long)
    return p, torch.zeros(seqlen, device=device, dtype=torch.long)


def build_prefill_metadata(compressor, sp: int, bsz: int, seqlen: int, device):
    pos, b_idx = _build_prefill_positions(sp, bsz, seqlen, device)
    ss = torch.tensor([sp], dtype=torch.long, device=device)
    cu = torch.tensor([0, seqlen], dtype=torch.long, device=device)
    kw = {"has_prefix": sp > 0, "seq_start_per_req": ss, "cu_seq_per_req": cu}
    return compressor.prepare_metadata(pos, b_idx, **kw)


def build_prepare_metadata_args(
    *,
    use_varlen: bool,
    has_prefix: bool,
    device: torch.device,
    sp_int: int,
    seqlen: int,
    position_ids: _OptT = None,
    req_id_per_token: _OptT = None,
    seq_start_per_req: _OptT = None,
    cu_seqlens: _OptT = None,
) -> Dict[str, Any]:
    if not use_varlen:
        pos, b_idx = _build_prefill_positions(sp_int, 1, seqlen, device)
        ss = cu = None
    else:
        assert None not in (
            position_ids,
            req_id_per_token,
            seq_start_per_req,
            cu_seqlens,
        )
        _to_l = lambda t: t.to(device=device, dtype=torch.long).reshape(-1).contiguous()
        pos, b_idx, ss, cu = map(
            _to_l, (position_ids, req_id_per_token, seq_start_per_req, cu_seqlens)
        )
    return dict(
        positions=pos,
        b_idx=b_idx,
        has_prefix=has_prefix,
        is_batched=use_varlen,
        seq_start_per_req=ss,
        cu_seq_per_req=cu,
    )


def build_decode_metadata(compressor, start_pos: _T, bsz: int):
    return compressor._build_decode_meta(start_pos, None, bsz, 1, start_pos.device)
