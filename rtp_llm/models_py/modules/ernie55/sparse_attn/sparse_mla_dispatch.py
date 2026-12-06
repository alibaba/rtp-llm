"""ERNIE-5.5 H/D FlashMLA sparse attention dispatch, Q absorption, and V up-projection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import triton
import triton.language as tl

deep_gemm = None
_DG_FP8_MQA_LOGITS = None
_DG_FP8_PAGED_MQA_LOGITS = None
_DG_GET_PAGED_MQA_LOGITS_METADATA = None
if torch.cuda.is_available():
    try:
        import deep_gemm
    except Exception:
        deep_gemm = None

    if deep_gemm is not None:
        try:
            _DG_FP8_MQA_LOGITS = deep_gemm.fp8_mqa_logits
        except AttributeError:
            _DG_FP8_MQA_LOGITS = None

        try:
            _DG_FP8_PAGED_MQA_LOGITS = deep_gemm.fp8_paged_mqa_logits
        except AttributeError:
            _DG_FP8_PAGED_MQA_LOGITS = None

        try:
            _DG_GET_PAGED_MQA_LOGITS_METADATA = deep_gemm.get_paged_mqa_logits_metadata
        except AttributeError:
            _DG_GET_PAGED_MQA_LOGITS_METADATA = None

from rtp_llm.models_py.utils.arch import get_sm, is_sm12x, is_sm90
from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd


def _ensure_l2_persist_configured() -> None:
    """Disable FlashMLA per-call persisting-L2 partitioning once per process.

    ``flash_mla_sparse_fwd`` otherwise calls ``cudaDeviceSetLimit`` to lock up
    to ~79 MiB of L2 for persisting KV without resetting it afterward, starving
    subsequent HBM-bound kernels by ~1.3x-2.2x on SM103. Delegate to DSv4.1's
    cached process policy unless ``FLASH_MLA_NO_L2_PERSIST=0`` is requested.
    """
    try:
        from rtp_llm.models_py.modules.dsv41.fp8.attention import (
            _configure_flash_mla_l2_persist,
        )
    except ImportError:
        return
    _configure_flash_mla_l2_persist()


try:
    from rtp_llm.ops.compute_ops import rtp_llm_ops
except Exception:
    rtp_llm_ops = None

try:
    from librtp_compute_ops.rtp_llm_ops import topk_v3 as _RTP_TOPK_V3
except (ImportError, AttributeError):
    _RTP_TOPK_V3 = None

try:
    from librtp_compute_ops.rtp_llm_ops import (
        dsv4_persistent_topk as _RTP_DSV4_PERSISTENT_TOPK,
    )
except (ImportError, AttributeError):
    _RTP_DSV4_PERSISTENT_TOPK = None

try:
    from librtp_compute_ops.rtp_llm_ops import (
        fast_topk_v2_variable as _RTP_FAST_TOPK_V2_VARIABLE,
    )
except (ImportError, AttributeError):
    _RTP_FAST_TOPK_V2_VARIABLE = None

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
H_SM_SCALE = 512.0**-0.5
D_SM_SCALE = 1.0 / 16.0

# FP8-KV replay simulation flag (set by the smoke harness on the --fp8_kv_cache
# lane): round-trips in-register D latents through the pool quantization so
# engine-vs-replay parity compares identical quantization.
_FP8_KV_REPLAY_SIM = False
SM120_TOPK_WORKSPACE_BYTES = 1024 * 1024
_SM120_PREFILL_TOPK_WORKSPACE_BYTES = 2 * 1024 * 1024
_SM120_TOPK_WORKSPACE_CACHE: Dict[int, torch.Tensor] = {}
_SM10X_TOPK_V3_DUMMY_WS: Dict[int, torch.Tensor] = {}
_DG_SM100_MQA_FUNCS: Optional[Tuple[object, object, object, object]] = None
_DG_SM100_MQA_PROBED: bool = False


def _get_dg_sm100_mqa_funcs() -> Tuple[object, object, object, object]:
    """Resolve DeepGEMM MQA/cuBLASLt helpers once without reflection calls."""
    global _DG_SM100_MQA_FUNCS, _DG_SM100_MQA_PROBED
    if _DG_SM100_MQA_PROBED:
        assert _DG_SM100_MQA_FUNCS is not None
        return _DG_SM100_MQA_FUNCS
    fp8_fp4_mqa = None
    get_mqa_meta = None
    cublaslt_nt = None
    fp8_mqa = None
    if deep_gemm is not None:
        try:
            fp8_fp4_mqa = deep_gemm.fp8_fp4_mqa_logits
        except AttributeError:
            fp8_fp4_mqa = None
        try:
            get_mqa_meta = deep_gemm.get_mqa_logits_metadata
        except AttributeError:
            get_mqa_meta = None
        try:
            cublaslt_nt = deep_gemm.cublaslt_gemm_nt
        except AttributeError:
            cublaslt_nt = None
        try:
            fp8_mqa = deep_gemm.fp8_mqa_logits
        except AttributeError:
            fp8_mqa = None
    _DG_SM100_MQA_FUNCS = (fp8_fp4_mqa, get_mqa_meta, cublaslt_nt, fp8_mqa)
    _DG_SM100_MQA_PROBED = True
    return _DG_SM100_MQA_FUNCS


def _pow2_shift(value: int) -> int:
    v = int(value)
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return -1


@triton.jit
def _had128_butterfly_1d_step(
    x,
    N_GROUPS: tl.constexpr,
    STRIDE: tl.constexpr,
):
    x3 = x.reshape(N_GROUPS, 2, STRIDE)
    x3p = tl.permute(x3, (0, 2, 1))
    a, b = tl.split(x3p)
    x3p = tl.join(a + b, a - b)
    x3 = tl.permute(x3p, (0, 2, 1))
    return x3.reshape(128)


@triton.jit
def _had128_inline_1d(x):
    a0, b0 = tl.split(x.reshape(64, 2))
    x = tl.join(a0 + b0, a0 - b0).reshape(128)
    x = _had128_butterfly_1d_step(x, 32, 2)
    x = _had128_butterfly_1d_step(x, 16, 4)
    x = _had128_butterfly_1d_step(x, 8, 8)
    x = _had128_butterfly_1d_step(x, 4, 16)
    x = _had128_butterfly_1d_step(x, 2, 32)
    a6, b6 = tl.split(tl.permute(x.reshape(2, 64), (1, 0)))
    return tl.permute(tl.join(a6 + b6, a6 - b6), (1, 0)).reshape(128)


def _can_use_sm10x_topk_v3(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and _RTP_TOPK_V3 is not None
        and get_sm(device)[0] >= 10
        and not is_sm12x(device)
    )


def _get_sm10x_topk_v3_workspace(
    device: torch.device,
    provided: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        provided is not None
        and provided.is_cuda
        and provided.device == device
        and provided.dtype == torch.uint8
        and provided.is_contiguous()
    ):
        return provided
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if dev_idx in _SM10X_TOPK_V3_DUMMY_WS:
        return _SM10X_TOPK_V3_DUMMY_WS[dev_idx]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"SM10x topk_v3 dummy workspace on cuda:{dev_idx} was not preallocated "
            "prior to CUDA Graph capture."
        )
    ws = torch.empty((64,), dtype=torch.uint8, device=device)
    _SM10X_TOPK_V3_DUMMY_WS[dev_idx] = ws
    return ws


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _sparse_indices_pad_align(
    device: Optional[Union[int, torch.device]] = None,
) -> int:
    if device is not None:
        try:
            int(device)
        except TypeError:
            if device.type != "cuda":
                return 64
    return 128 if is_sm90(device) else 64


def _align_sparse_k(
    value: int,
    device: Optional[Union[int, torch.device]] = None,
) -> int:
    gran = _sparse_indices_pad_align(device)
    return max(gran, _align_up(int(value), gran))


def allocate_sm120_topk_workspace(
    device: torch.device,
    *,
    max_rows: int = 256,
    min_bytes: int = SM120_TOPK_WORKSPACE_BYTES,
) -> torch.Tensor:
    need_bytes = max(int(min_bytes), int(max_rows) * 3200)
    return torch.empty((need_bytes,), dtype=torch.uint8, device=device)


def _get_sm120_topk_workspace(
    device: torch.device,
    *,
    num_rows: int = 256,
) -> torch.Tensor:
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    need_bytes = max(_SM120_PREFILL_TOPK_WORKSPACE_BYTES, int(num_rows) * 3200)
    ws = (
        _SM120_TOPK_WORKSPACE_CACHE[dev_idx]
        if dev_idx in _SM120_TOPK_WORKSPACE_CACHE
        else None
    )
    if ws is not None and int(ws.numel()) >= need_bytes:
        return ws
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"SM120 dsv4_persistent_topk workspace on cuda:{dev_idx} was not preallocated "
            "prior to CUDA Graph capture."
        )
    ws = torch.empty((need_bytes,), dtype=torch.uint8, device=device)
    _SM120_TOPK_WORKSPACE_CACHE[dev_idx] = ws
    return ws


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "in_width",
        "out_width",
        "in_stride_t",
        "in_stride_k",
        "out_stride_t",
    ]
)
def _mla_pad_indices_3d_kernel(
    in_ptr,
    out_ptr,
    num_rows,
    in_width,
    out_width,
    in_stride_t,
    in_stride_k,
    out_stride_t,
    BLOCK_K: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_rows:
        return

    in_row = in_ptr + pid_t * in_stride_t
    out_row = out_ptr + pid_t * out_stride_t
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, out_width, BLOCK_K):
        cols = k0 + offs
        out_m = cols < out_width
        in_m = cols < in_width
        vals = tl.load(in_row + cols.to(tl.int64) * in_stride_k, mask=in_m, other=-1)
        tl.store(out_row + cols, vals.to(tl.int32), mask=out_m)


def _ensure_indices_3d_pad64(indices: torch.Tensor) -> torch.Tensor:
    if indices.dtype != torch.int32:
        indices = indices.to(torch.int32)
    if indices.ndim == 2:
        indices = indices.unsqueeze(1)
    if indices.ndim != 3 or indices.shape[1] != 1:
        raise ValueError(
            f"indices must have shape [T, 1, K] or [T, K], got {tuple(indices.shape)}"
        )
    k_width = int(indices.shape[-1])
    k_pad = _align_sparse_k(k_width, indices.device)
    if k_pad == k_width and indices.stride(-1) == 1:
        return indices
    if indices.is_cuda:
        num_rows = int(indices.shape[0])
        out = torch.empty(
            (num_rows, 1, k_pad), dtype=torch.int32, device=indices.device
        )
        if num_rows > 0:
            _mla_pad_indices_3d_kernel[(num_rows,)](
                indices,
                out,
                num_rows,
                k_width,
                k_pad,
                indices.stride(0),
                indices.stride(2),
                out.stride(0),
                BLOCK_K=128 if k_pad >= 128 else 64,
                num_warps=4,
            )
        return out
    if k_pad != k_width or indices.stride(-1) != 1:
        out = torch.full(
            (int(indices.shape[0]), 1, k_pad),
            -1,
            dtype=torch.int32,
            device=indices.device,
        )
        if k_width > 0 and int(indices.shape[0]) > 0:
            out[:, :, :k_width].copy_(indices)
        return out
    return indices


# ---------------------------------------------------------------------------
# L2 persistence disable & generalized SM-wave Split-KV FlashMLA dispatcher
# ---------------------------------------------------------------------------

_ORIG_FLASH_MLA_SPARSE_FWD = flash_mla_sparse_fwd

_SM_COUNT_CACHE: Dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if idx not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[idx] = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
    return _SM_COUNT_CACHE[idx]


def _choose_sparse_split_kv(
    num_tokens: int,
    k_pad: int,
    device: torch.device,
) -> Tuple[int, int]:
    """Select SM-wave optimal (ns, chunk) across arbitrary batch/context sizes."""
    gran = _sparse_indices_pad_align(device)
    min_chunk = max(128, gran)
    if num_tokens <= 0 or k_pad < 2 * min_chunk:
        return 1, k_pad
    sm_count = _get_sm_count(device)
    if num_tokens >= sm_count:
        return 1, k_pad
    if k_pad < 3 * min_chunk and num_tokens * 2 >= sm_count:
        return 1, k_pad

    max_ns = min(24, max(2, (2 * sm_count) // num_tokens))
    candidates: List[Tuple[int, int]] = []
    num_blocks = k_pad // gran
    if num_blocks * gran == k_pad:
        for d in range(2, min(max_ns, num_blocks) + 1):
            if num_blocks % d == 0:
                chunk = (num_blocks // d) * gran
                if chunk >= min_chunk:
                    candidates.append((d, chunk))

    base_target = sm_count // num_tokens
    for ns_target in (
        max(2, base_target - 1),
        max(2, base_target),
        max(2, base_target + 1),
        max_ns,
    ):
        if ns_target > max_ns:
            continue
        chunk = _align_up((k_pad + ns_target - 1) // ns_target, gran)
        chunk = max(chunk, min_chunk)
        ns_eff = (k_pad + chunk - 1) // chunk
        if 2 <= ns_eff <= 24 and chunk < k_pad:
            candidates.append((ns_eff, chunk))
    for ns_try in range(2, min(16, max_ns) + 1):
        chunk = max(min_chunk, _align_up((k_pad + ns_try - 1) // ns_try, gran))
        ns_eff = (k_pad + chunk - 1) // chunk
        if 2 <= ns_eff <= 24 and chunk < k_pad:
            candidates.append((ns_eff, chunk))

    if not candidates:
        return 1, k_pad

    def _wave_us(kv_chunk: int) -> float:
        return max(7.4, 4.6 + 0.0165 * float(kv_chunk))

    unsplit_waves = (num_tokens + sm_count - 1) // sm_count
    best_ns, best_chunk = 1, k_pad
    best_cost = float(unsplit_waves) * max(9.2, 5.0 + 0.0165 * float(k_pad))
    seen = set()
    for ns, chunk in candidates:
        if (ns, chunk) in seen:
            continue
        seen.add((ns, chunk))
        waves = (num_tokens * ns + sm_count - 1) // sm_count
        pad_elems = max(0, num_tokens * (ns * chunk - k_pad))
        pad_cost = 0.0 if pad_elems == 0 else (0.35 + 0.00015 * float(pad_elems))
        overhead = (
            2.1
            + 0.05 * float(num_tokens)
            + 0.45 * float(ns)
            + 1.5 * float(num_tokens * ns) / float(sm_count)
            + pad_cost
        )
        cost = float(waves) * _wave_us(chunk) + overhead
        if cost < best_cost:
            best_cost = cost
            best_ns, best_chunk = ns, chunk
    return best_ns, best_chunk


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "k_pad",
        "chunk",
        "need_k",
        "q_stride_t",
        "q_stride_h",
        "q_out_stride_t",
        "q_out_stride_h",
        "idx_in_stride_t",
    ]
)
def _ernie_splitkv_q_len_pack_kernel(
    q_ptr,
    tlen_ptr,
    q_out_ptr,
    split_len_ptr,
    idx_in_ptr,
    idx_out_ptr,
    num_tokens,
    k_pad,
    chunk,
    need_k,
    q_stride_t,
    q_stride_h,
    q_out_stride_t,
    q_out_stride_h,
    idx_in_stride_t,
    NS: tl.constexpr,
    NS_PAD: tl.constexpr,
    Q_DIM: tl.constexpr,
    HAS_IDX_PAD: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens or pid_h >= 64:
        return

    q_in = q_ptr + pid_t * q_stride_t + pid_h * q_stride_h
    c512 = tl.arange(0, 512)
    q_nope = tl.load(q_in + c512)
    if Q_DIM == 576:
        c64 = tl.arange(0, 64)
        q_pe = tl.load(q_in + 512 + c64)
        for s in tl.static_range(0, NS):
            out_row = (
                q_out_ptr + (pid_t * NS + s) * q_out_stride_t + pid_h * q_out_stride_h
            )
            tl.store(out_row + c512, q_nope)
            tl.store(out_row + 512 + c64, q_pe)
    else:
        for s in tl.static_range(0, NS):
            out_row = (
                q_out_ptr + (pid_t * NS + s) * q_out_stride_t + pid_h * q_out_stride_h
            )
            tl.store(out_row + c512, q_nope)

    if HAS_IDX_PAD:
        idx_in_row = idx_in_ptr + pid_t * idx_in_stride_t
        idx_out_row = idx_out_ptr + pid_t * need_k
        for off in range(pid_h * 64, need_k, 64 * 64):
            k_offs = off + tl.arange(0, 64)
            val = tl.load(idx_in_row + k_offs, mask=k_offs < k_pad, other=-1)
            tl.store(idx_out_row + k_offs, val, mask=k_offs < need_k)

    if pid_h == 0:
        tlen = tl.load(tlen_ptr + pid_t).to(tl.int32)
        s_offs = tl.arange(0, NS_PAD)
        s_start = s_offs * chunk
        rem = tl.maximum(0, k_pad - s_start)
        cap = tl.minimum(chunk, rem)
        w_s = tl.maximum(0, tl.minimum(cap, tlen - s_start))
        tl.store(
            split_len_ptr + pid_t * NS + s_offs,
            w_s.to(tl.int32),
            mask=s_offs < NS,
        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "o_stride_t",
        "o_stride_h",
        "lse_stride_t",
        "lse_stride_h",
        "out_stride_t",
        "out_stride_h",
    ]
)
def _ernie_splitkv_lse_sink_combine_kernel(
    o_ptr,
    lse_ptr,
    sink_ptr,
    split_len_ptr,
    out_ptr,
    num_tokens,
    o_stride_t,
    o_stride_h,
    lse_stride_t,
    lse_stride_h,
    out_stride_t,
    out_stride_h,
    NS: tl.constexpr,
    NS_PAD: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens or pid_h >= 64:
        return

    s_offs = tl.arange(0, NS_PAD)
    in_range = s_offs < NS
    split_base = pid_t * NS
    w_vec = tl.load(split_len_ptr + split_base + s_offs, mask=in_range, other=0)
    lse_vec = tl.load(
        lse_ptr + (split_base + s_offs) * lse_stride_t + pid_h * lse_stride_h,
        mask=in_range,
        other=-float("inf"),
    )
    valid = in_range & (w_vec > 0) & (lse_vec == lse_vec) & (lse_vec > -1e30)
    lse_safe = tl.where(valid, lse_vec, -float("inf"))
    m_max = tl.max(lse_safe, axis=0)

    d_offs = tl.arange(0, 512)
    out_row = out_ptr + pid_t * out_stride_t + pid_h * out_stride_h
    if m_max <= -1e30:
        tl.store(out_row + d_offs, tl.zeros((512,), dtype=tl.bfloat16))
        return

    peak = m_max
    sink_term = 0.0
    if HAS_SINK:
        s_h = tl.load(sink_ptr + pid_h).to(tl.float32)
        if s_h > 1e30:
            tl.store(out_row + d_offs, tl.zeros((512,), dtype=tl.bfloat16))
            return
        if s_h > -1e30:
            peak = tl.maximum(m_max, s_h)
            sink_term = tl.exp(s_h - peak)

    weights = tl.where(valid, tl.exp(lse_safe - peak), 0.0)
    denom = tl.sum(weights, axis=0) + sink_term
    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    if inv_denom == 0.0:
        tl.store(out_row + d_offs, tl.zeros((512,), dtype=tl.bfloat16))
        return

    acc = tl.zeros((512,), dtype=tl.float32)
    for s in tl.static_range(0, NS):
        has_s = tl.sum(tl.where(s_offs == s, valid.to(tl.int32), 0), axis=0) > 0
        if has_s:
            alpha = tl.sum(tl.where(s_offs == s, weights, 0.0), axis=0)
            o_s = tl.load(
                o_ptr + (split_base + s) * o_stride_t + pid_h * o_stride_h + d_offs
            ).to(tl.float32)
            acc += alpha * o_s

    tl.store(out_row + d_offs, (acc * inv_denom).to(tl.bfloat16))


def _run_flash_mla_sparse_fwd_splitkv_exact(
    q_contig: torch.Tensor,
    kv_contig: torch.Tensor,
    idx_3d: torch.Tensor,
    sm_scale: float,
    attn_sink: Optional[torch.Tensor],
    topk_len: torch.Tensor,
    ns: int,
    chunk: int,
) -> torch.Tensor:
    T = int(q_contig.shape[0])
    q_dim = int(q_contig.shape[2])
    k_pad = int(idx_3d.shape[-1])
    tlen_c = (
        topk_len.reshape(T).to(device=q_contig.device, dtype=torch.int32).contiguous()
    )
    q_split = torch.empty(
        (T * ns, 64, q_dim), dtype=q_contig.dtype, device=q_contig.device
    )
    split_len = torch.empty((T * ns,), dtype=torch.int32, device=q_contig.device)
    need_k = ns * chunk
    has_idx_pad = need_k != k_pad
    if has_idx_pad:
        active_indices = torch.empty(
            (T * ns, 1, chunk), dtype=torch.int32, device=q_contig.device
        )
        idx_out_arg = active_indices
    else:
        active_indices = idx_3d.view(T * ns, 1, chunk)
        idx_out_arg = split_len

    ns_pad = triton.next_power_of_2(ns)
    _ernie_splitkv_q_len_pack_kernel[(T, 64)](
        q_contig,
        tlen_c,
        q_split,
        split_len,
        idx_3d,
        idx_out_arg,
        T,
        k_pad,
        chunk,
        need_k,
        int(q_contig.stride(0)),
        int(q_contig.stride(1)),
        int(q_split.stride(0)),
        int(q_split.stride(1)),
        int(idx_3d.stride(0)),
        NS=ns,
        NS_PAD=ns_pad,
        Q_DIM=q_dim,
        HAS_IDX_PAD=has_idx_pad,
        num_warps=4,
    )

    o_sp, _, lse_sp = flash_mla_sparse_fwd(
        q=q_split,
        kv=kv_contig,
        indices=active_indices,
        sm_scale=sm_scale,
        d_v=512,
        attn_sink=None,
        topk_length=split_len,
    )
    out = torch.empty((T, 64, 512), dtype=q_contig.dtype, device=q_contig.device)
    has_sink = attn_sink is not None
    sink_ptr = (
        attn_sink.reshape(64)
        .to(device=q_contig.device, dtype=torch.float32)
        .contiguous()
        if has_sink
        else split_len
    )
    _ernie_splitkv_lse_sink_combine_kernel[(T, 64)](
        o_sp,
        lse_sp,
        sink_ptr,
        split_len,
        out,
        T,
        int(o_sp.stride(0)),
        int(o_sp.stride(1)),
        int(lse_sp.stride(0)),
        int(lse_sp.stride(1)),
        int(out.stride(0)),
        int(out.stride(1)),
        NS=ns,
        NS_PAD=ns_pad,
        HAS_SINK=has_sink,
        num_warps=4,
    )
    return out


def _run_flash_mla_sparse_fwd_maybe_splitkv(
    q_contig: torch.Tensor,
    kv_contig: torch.Tensor,
    idx_3d: torch.Tensor,
    sm_scale: float,
    attn_sink: Optional[torch.Tensor],
    topk_len: Optional[torch.Tensor],
) -> torch.Tensor:
    _ensure_l2_persist_configured()
    T = int(q_contig.shape[0])
    k_pad = int(idx_3d.shape[-1])
    if (
        topk_len is not None
        and not q_contig.requires_grad
        and not kv_contig.requires_grad
        and q_contig.is_cuda
        and q_contig.dtype == torch.bfloat16
        and q_contig.ndim == 3
        and int(q_contig.shape[1]) == 64
        and int(q_contig.shape[2]) in (512, 576)
        and idx_3d.ndim == 3
        and int(idx_3d.shape[0]) == T
        and int(idx_3d.shape[1]) == 1
        and flash_mla_sparse_fwd is _ORIG_FLASH_MLA_SPARSE_FWD
    ):
        ns, chunk = _choose_sparse_split_kv(T, k_pad, q_contig.device)
    else:
        ns, chunk = 1, k_pad

    if ns <= 1:
        mla_out, _, _ = flash_mla_sparse_fwd(
            q=q_contig,
            kv=kv_contig,
            indices=idx_3d,
            sm_scale=sm_scale,
            d_v=512,
            attn_sink=attn_sink,
            topk_length=topk_len,
        )
        return mla_out

    assert topk_len is not None
    return _run_flash_mla_sparse_fwd_splitkv_exact(
        q_contig, kv_contig, idx_3d, sm_scale, attn_sink, topk_len, ns, chunk
    )


# ---------------------------------------------------------------------------
# H-layer Triton sparse index builder & FlashMLA wrapper
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_docs",
        "num_kv_tokens",
        "window_size",
        "block_size",
        "indices_stride_t",
        "k_pad64",
    ]
)
def _build_h_attn_window_block_indices_kernel(
    pos_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    kv_start_pos_ptr,
    cu_blocks_ptr,
    indices_ptr,
    topk_len_ptr,
    num_tokens,
    num_docs,
    num_kv_tokens,
    window_size,
    block_size,
    indices_stride_t,
    k_pad64,
    BLOCK_K: tl.constexpr,
    HAS_KV_START_POS: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_docs.to(tl.int32)
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        mid_q = tl.load(cu_q_ptr + mid).to(tl.int64)
        if pid_t < mid_q:
            hi = mid
        else:
            lo = mid
    doc_id = lo

    p = tl.load(pos_ptr + pid_t).to(tl.int32)
    kv_base = tl.load(cu_kv_ptr + doc_id).to(tl.int32)
    kv_end = tl.load(cu_kv_ptr + doc_id + 1).to(tl.int32)
    kv_len = kv_end - kv_base
    kv_pos_lo = (
        tl.load(kv_start_pos_ptr + doc_id).to(tl.int32) if HAS_KV_START_POS else 0
    )
    kv_pos_hi = kv_pos_lo + kv_len - 1

    win_pos_lo = tl.maximum(0, p - window_size + 1)
    eff_lo = tl.maximum(win_pos_lo, kv_pos_lo)
    eff_hi = tl.minimum(p, kv_pos_hi)
    n_win = tl.maximum(0, eff_hi - eff_lo + 1)
    win_kv_start = kv_base + (eff_lo - kv_pos_lo)

    blk_doc_start = tl.load(cu_blocks_ptr + doc_id).to(tl.int32)
    blk_doc_end = tl.load(cu_blocks_ptr + doc_id + 1).to(tl.int32)
    blk_doc_cnt = blk_doc_end - blk_doc_start
    n_blk = tl.minimum(tl.maximum(0, (p + 1) // block_size), blk_doc_cnt)
    blk_kv_start = num_kv_tokens + blk_doc_start

    total_valid = n_win + n_blk
    tl.store(topk_len_ptr + pid_t, total_valid)

    row_ptr = indices_ptr + pid_t * indices_stride_t
    k_offs = tl.arange(0, BLOCK_K)
    for k_base in range(0, k_pad64, BLOCK_K):
        idx = k_base + k_offs
        mask = idx < k_pad64
        win_val = win_kv_start + idx
        blk_val = blk_kv_start + (idx - n_win)
        val = tl.where(
            idx < n_win,
            win_val,
            tl.where(idx < total_valid, blk_val, -1),
        )
        tl.store(row_ptr + idx, val.to(tl.int32), mask=mask)


def build_h_window_block_indices(
    positions: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_kv_tokens: int,
    max_blocks_per_doc: Optional[int] = None,
    window_size: int = 128,
    block_size: int = 128,
    *,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    kv_start_pos: Optional[torch.Tensor] = None,
    cu_blocks: Optional[torch.Tensor] = None,
    num_total_blocks: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(indices [T, 1, K_pad64], topk_length [T])`` for H sparse attention.

    Lays out ``[window_keys | complete_compressor_blocks | -1 ...]`` compactly per
    query row in a single Triton launch (zero Python per-token or per-doc loops).
    """
    if not positions.is_cuda or not cu_seqlens_q.is_cuda:
        raise ValueError("positions and cu_seqlens_q must be CUDA tensors")
    if positions.ndim != 1 or cu_seqlens_q.ndim != 1 or cu_seqlens_q.numel() < 1:
        raise ValueError("positions must be [T] and cu_seqlens_q must be [B + 1]")

    num_tokens = int(positions.shape[0])
    num_docs = int(cu_seqlens_q.numel()) - 1
    pos_i32 = positions.to(torch.int32).contiguous()
    cu_q_i32 = cu_seqlens_q.to(torch.int32).contiguous()
    cu_kv_i32 = (
        cu_seqlens_kv.to(torch.int32).contiguous()
        if cu_seqlens_kv is not None
        else cu_q_i32
    )

    has_kv_start = kv_start_pos is not None
    kv_start_i32 = (
        kv_start_pos.to(torch.int32).contiguous() if has_kv_start else cu_q_i32
    )

    if max_blocks_per_doc is None:
        if num_total_blocks is not None:
            max_blocks_per_doc = int(num_total_blocks)
        else:
            max_blocks_per_doc = max(0, int(num_kv_tokens) // int(block_size))

    if int(max_blocks_per_doc) <= 0:
        max_blocks_per_doc = 0
        cu_blocks_i32 = torch.zeros(
            (max(num_docs, 0) + 1,), dtype=torch.int32, device=positions.device
        )
    elif cu_blocks is not None:
        cu_blocks_i32 = cu_blocks.to(torch.int32).contiguous()
    elif num_docs > 0:
        doc_kv_lens = cu_kv_i32[1:] - cu_kv_i32[:-1]
        doc_end_pos = kv_start_i32 + doc_kv_lens if has_kv_start else doc_kv_lens
        blocks_per_doc = torch.clamp(doc_end_pos // block_size, min=0)
        cu_blocks_i32 = torch.zeros(
            (num_docs + 1,), dtype=torch.int32, device=positions.device
        )
        torch.cumsum(blocks_per_doc, dim=0, dtype=torch.int32, out=cu_blocks_i32[1:])
    else:
        cu_blocks_i32 = torch.zeros(1, dtype=torch.int32, device=positions.device)

    k_pad64 = _align_sparse_k(
        int(window_size) + int(max_blocks_per_doc), positions.device
    )
    indices = torch.empty(
        (num_tokens, 1, k_pad64), dtype=torch.int32, device=positions.device
    )
    topk_length = torch.empty((num_tokens,), dtype=torch.int32, device=positions.device)
    if num_tokens == 0 or num_docs == 0:
        indices.fill_(-1)
        topk_length.zero_()
        return indices, topk_length

    block_k = 128 if k_pad64 >= 128 else 64
    _build_h_attn_window_block_indices_kernel[(num_tokens,)](
        pos_i32,
        cu_q_i32,
        cu_kv_i32,
        kv_start_i32,
        cu_blocks_i32,
        indices,
        topk_length,
        num_tokens,
        num_docs,
        int(num_kv_tokens),
        int(window_size),
        int(block_size),
        indices.stride(0),
        k_pad64,
        BLOCK_K=block_k,
        HAS_KV_START_POS=has_kv_start,
        num_warps=4,
    )
    return indices, topk_length


def ernie_h_sparse_attn(
    q_rot_bf16: torch.Tensor,
    kv_table_bf16: torch.Tensor,
    indices_i32: torch.Tensor,
    attn_sink_f32: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """H-layer sparse attention forward (pre-inverse-RoPE ``[T, H_q, 512]`` BF16)."""
    if (
        q_rot_bf16.ndim != 3
        or q_rot_bf16.shape[1] not in (32, 64)
        or q_rot_bf16.shape[2] != 512
    ):
        raise ValueError(
            f"q_rot_bf16 must have shape [T, 32|64, 512], got {tuple(q_rot_bf16.shape)}"
        )
    if q_rot_bf16.dtype != torch.bfloat16 or not q_rot_bf16.is_cuda:
        raise ValueError("q_rot_bf16 must be CUDA bfloat16")

    num_q = int(q_rot_bf16.shape[0])
    num_heads = int(q_rot_bf16.shape[1])
    if num_q == 0:
        return out if out is not None else torch.empty_like(q_rot_bf16)

    if kv_table_bf16.ndim == 2:
        kv_3d = kv_table_bf16.unsqueeze(1)
    elif kv_table_bf16.ndim == 3 and kv_table_bf16.shape[1] == 1:
        kv_3d = kv_table_bf16
    else:
        raise ValueError(
            f"kv_table_bf16 must be [S_kv, 1, 512] or [S_kv, 512], got {tuple(kv_table_bf16.shape)}"
        )
    if kv_3d.shape[-1] != 512 or kv_3d.dtype != torch.bfloat16:
        raise ValueError(
            f"kv_table_bf16 must be bfloat16 with dim 512, got dtype={kv_3d.dtype}, shape={tuple(kv_3d.shape)}"
        )

    idx_3d = _ensure_indices_3d_pad64(indices_i32)

    sink = None
    if attn_sink_f32 is not None:
        sink = (
            attn_sink_f32
            if (attn_sink_f32.dtype == torch.float32 and attn_sink_f32.is_contiguous())
            else attn_sink_f32.to(torch.float32).contiguous()
        )
        if sink.shape != (num_heads,):
            raise ValueError(
                f"attn_sink_f32 must be [{num_heads}], got {tuple(sink.shape)}"
            )

    topk_len = None
    if topk_length is not None:
        topk_len = (
            topk_length
            if (topk_length.dtype == torch.int32 and topk_length.is_contiguous())
            else topk_length.to(torch.int32).contiguous()
        )

    q_contig = q_rot_bf16 if q_rot_bf16.is_contiguous() else q_rot_bf16.contiguous()
    kv_contig = kv_3d if kv_3d.is_contiguous() else kv_3d.contiguous()
    mla_out = _run_flash_mla_sparse_fwd_maybe_splitkv(
        q_contig,
        kv_contig,
        idx_3d,
        H_SM_SCALE,
        sink,
        topk_len,
    )
    if out is not None:
        out.copy_(mla_out)
        return out
    return mla_out


# ---------------------------------------------------------------------------
# D-layer MLA absorption, value projection & FlashMLA sparse attention wrapper
# ---------------------------------------------------------------------------


def d_absorb_q(
    q_nope: Optional[torch.Tensor],
    w_uk: Optional[torch.Tensor],
    q_pe: Optional[torch.Tensor],
    *,
    q_nope_htd: Optional[torch.Tensor] = None,
    w_uk_t: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    q_pe_written: bool = False,
) -> torch.Tensor:
    """Absorb ``q_nope [T, 64, 192]`` with ``w_uk [64, 512, 192]`` and pack ``q_pe [T, 64, 64]`` -> ``[T, 64, 576]`` BF16."""
    if q_nope_htd is not None:
        if (
            q_nope_htd.ndim != 3
            or q_nope_htd.shape[0] != 64
            or q_nope_htd.shape[2] != 192
        ):
            raise ValueError(
                f"q_nope_htd must be [64, T, 192], got {tuple(q_nope_htd.shape)}"
            )
        num_tokens = int(q_nope_htd.shape[1])
        qn_htd = (
            q_nope_htd
            if q_nope_htd.dtype == torch.bfloat16
            else q_nope_htd.to(torch.bfloat16)
        )
    else:
        if q_nope is None or q_nope.ndim != 3 or q_nope.shape[1:] != (64, 192):
            raise ValueError(
                f"q_nope must be [T, 64, 192], got {None if q_nope is None else tuple(q_nope.shape)}"
            )
        num_tokens = int(q_nope.shape[0])
        q_nope_bf16 = (
            q_nope if q_nope.dtype == torch.bfloat16 else q_nope.to(torch.bfloat16)
        )
        qn_htd = q_nope_bf16.transpose(0, 1)

    if w_uk_t is not None:
        if w_uk_t.shape != (64, 192, 512):
            raise ValueError(
                f"w_uk_t must be [64, 192, 512], got {tuple(w_uk_t.shape)}"
            )
        w_rhs = w_uk_t if w_uk_t.dtype == torch.bfloat16 else w_uk_t.to(torch.bfloat16)
    else:
        if w_uk is None or w_uk.shape != (64, 512, 192):
            raise ValueError(
                f"w_uk must be [64, 512, 192], got {None if w_uk is None else tuple(w_uk.shape)}"
            )
        w_uk_bf16 = w_uk if w_uk.dtype == torch.bfloat16 else w_uk.to(torch.bfloat16)
        w_rhs = w_uk_bf16.transpose(1, 2)

    if not q_pe_written:
        if q_pe is None or q_pe.ndim != 3 or q_pe.shape != (num_tokens, 64, 64):
            raise ValueError(
                f"q_pe must be [{num_tokens}, 64, 64], got {None if q_pe is None else tuple(q_pe.shape)}"
            )

    if out is None:
        out = torch.empty(
            (num_tokens, 64, 576), dtype=torch.bfloat16, device=qn_htd.device
        )
    elif out.shape != (num_tokens, 64, 576) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out must be bfloat16 [{num_tokens}, 64, 576], got {out.dtype} {tuple(out.shape)}"
        )
    if num_tokens == 0:
        return out

    # [64, T, 192] x [64, 192, 512] -> directly into out[:, :, :512].transpose(0, 1)
    # via cuBLAS strided batched GEMM epilogue (bit-exact, eliminates the
    # intermediate [64, T, 512] buffer and _d_attn_pack_q_abs_kernel).
    torch.bmm(qn_htd, w_rhs, out=out[:, :, :512].transpose(0, 1))
    if not q_pe_written:
        assert q_pe is not None
        q_pe_bf16 = q_pe if q_pe.dtype == torch.bfloat16 else q_pe.to(torch.bfloat16)
        out[:, :, 512:].copy_(q_pe_bf16)
    return out


def d_project_v(
    latent_out: torch.Tensor,
    w_uv: Optional[torch.Tensor] = None,
    *,
    w_uv_t: Optional[torch.Tensor] = None,
    contiguous: bool = True,
) -> torch.Tensor:
    """Project ``latent_out [T, 64, 512]`` with ``w_uv [64, 256, 512]`` -> ``[T, 64, 256]`` BF16."""
    if latent_out.ndim != 3 or latent_out.shape[1:] != (64, 512):
        raise ValueError(
            f"latent_out must be [T, 64, 512], got {tuple(latent_out.shape)}"
        )
    if w_uv_t is not None:
        if w_uv_t.shape != (64, 512, 256):
            raise ValueError(
                f"w_uv_t must be [64, 512, 256], got {tuple(w_uv_t.shape)}"
            )
        w_rhs = w_uv_t if w_uv_t.dtype == torch.bfloat16 else w_uv_t.to(torch.bfloat16)
    else:
        if w_uv is None or w_uv.shape != (64, 256, 512):
            raise ValueError(
                f"w_uv must be [64, 256, 512], got {None if w_uv is None else tuple(w_uv.shape)}"
            )
        w_uv_bf16 = w_uv if w_uv.dtype == torch.bfloat16 else w_uv.to(torch.bfloat16)
        w_rhs = w_uv_bf16.transpose(1, 2)

    num_tokens = int(latent_out.shape[0])
    if num_tokens == 0:
        return torch.empty((0, 64, 256), dtype=torch.bfloat16, device=latent_out.device)

    lat_bf16 = (
        latent_out
        if latent_out.dtype == torch.bfloat16
        else latent_out.to(torch.bfloat16)
    )

    # [64, T, 512] x [64, 512, 256] -> [T, 64, 256] directly via transposed view.
    out = torch.empty(
        (num_tokens, 64, 256), dtype=torch.bfloat16, device=lat_bf16.device
    )
    torch.bmm(lat_bf16.transpose(0, 1), w_rhs, out=out.transpose(0, 1))
    return out


def ernie_d_sparse_attn(
    q_abs_bf16: torch.Tensor,
    latent_kv_bf16: torch.Tensor,
    indices_i32: torch.Tensor,
    softmax_offset_f32: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    step_sched_cache: Optional[Dict[Tuple[int, ...], Any]] = None,
    step_sched_tag: Tuple[int, ...] = (),
) -> torch.Tensor:
    """D-layer sparse attention forward returning ``latent_out [T, H_q, 512]`` BF16.

    ``latent_kv_bf16`` is the D-layer latent pool: either the legacy BF16
    ``[S_kv, 576]`` view or the FP8-KV container ``[S_kv, 656]`` /
    ``[num_blocks, page, 656]`` uint8 written by
    ``concat_and_cache_mla("fp8_ds_mla")`` — the uint8 form routes to the
    ``flash_mla_with_kvcache(is_fp8_kvcache=True)`` fast path (sm9x/sm10x).
    """
    if (
        q_abs_bf16.ndim != 3
        or q_abs_bf16.shape[1] not in (32, 64)
        or q_abs_bf16.shape[2] != 576
    ):
        raise ValueError(
            f"q_abs_bf16 must have shape [T, 32|64, 576], got {tuple(q_abs_bf16.shape)}"
        )
    if q_abs_bf16.dtype != torch.bfloat16 or not q_abs_bf16.is_cuda:
        raise ValueError("q_abs_bf16 must be CUDA bfloat16")

    num_q = int(q_abs_bf16.shape[0])
    num_heads = int(q_abs_bf16.shape[1])
    if num_q == 0:
        return (
            out
            if out is not None
            else torch.empty(
                (0, num_heads, 512), dtype=torch.bfloat16, device=q_abs_bf16.device
            )
        )

    if (
        latent_kv_bf16.dtype in (torch.uint8, torch.float8_e4m3fn)
        and latent_kv_bf16.shape[-1] == 656
    ):
        # FP8-KV container path (656 B: 512 e4m3 NoPE + 4 fp32 128-block
        # scales + 64 bf16 RoPE — the concat_and_cache_mla layout).
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_fp8_sparse_decode import (
            ernie_d_fp8_sparse_decode,
            fp8_sparse_decode_available,
        )

        if latent_kv_bf16.ndim == 3:
            kv_packed = latent_kv_bf16
            if page_size is None:
                page_size = int(kv_packed.shape[1])
        elif latent_kv_bf16.ndim == 2:
            kv_packed = latent_kv_bf16
            if page_size is None:
                raise ValueError(
                    "page_size is required for a flat [S_kv, 656] FP8 pool view"
                )
        else:
            raise ValueError(
                f"FP8 kv pool must be [S_kv, 656] or [blocks, page, 656], got {tuple(latent_kv_bf16.shape)}"
            )
        if kv_packed.shape[-1] != 656:
            raise ValueError(
                f"FP8 kv pool entry must be 656 bytes, got {kv_packed.shape[-1]}"
            )
        if not fp8_sparse_decode_available(q_abs_bf16, kv_packed):
            raise RuntimeError(
                "FP8-KV d_kv pool requires the flash_mla fast path (sm9x/sm10x "
                "with the wheel present); sm120 keeps the in-repo SparseMLA "
                "kernel — do not enable fp8_kv on that lane"
            )
        return ernie_d_fp8_sparse_decode(
            q_abs_bf16,
            kv_packed,
            indices_i32,
            page_size,
            attn_sink=softmax_offset_f32,
            topk_length=topk_length,
            sm_scale=D_SM_SCALE,
            out=out,
            step_sched_cache=step_sched_cache,
            step_sched_tag=step_sched_tag,
        )

    if latent_kv_bf16.ndim == 2:
        kv_3d = latent_kv_bf16.unsqueeze(1)
    elif latent_kv_bf16.ndim == 3 and latent_kv_bf16.shape[1] == 1:
        kv_3d = latent_kv_bf16
    else:
        raise ValueError(
            f"latent_kv_bf16 must be [S_kv, 1, 576] or [S_kv, 576], got {tuple(latent_kv_bf16.shape)}"
        )
    if kv_3d.shape[-1] != 576 or kv_3d.dtype != torch.bfloat16:
        raise ValueError(
            f"latent_kv_bf16 must be bfloat16 with dim 576, got dtype={kv_3d.dtype}, shape={tuple(kv_3d.shape)}"
        )

    idx_3d = _ensure_indices_3d_pad64(indices_i32)

    sink = None
    if softmax_offset_f32 is not None:
        sink = (
            softmax_offset_f32
            if (
                softmax_offset_f32.dtype == torch.float32
                and softmax_offset_f32.is_contiguous()
            )
            else softmax_offset_f32.to(torch.float32).contiguous()
        )
        if sink.shape != (num_heads,):
            raise ValueError(
                f"softmax_offset_f32 must be [{num_heads}], got {tuple(sink.shape)}"
            )

    topk_len = None
    if topk_length is not None:
        topk_len = (
            topk_length
            if (topk_length.dtype == torch.int32 and topk_length.is_contiguous())
            else topk_length.to(torch.int32).contiguous()
        )

    q_contig = q_abs_bf16 if q_abs_bf16.is_contiguous() else q_abs_bf16.contiguous()
    kv_contig = kv_3d if kv_3d.is_contiguous() else kv_3d.contiguous()
    if _FP8_KV_REPLAY_SIM and kv_contig.dtype == torch.bfloat16:
        # FP8-faithful replay: round-trip the in-register latent through the
        # same pack/unpack the engine's d_kv pool applies, so engine-vs-
        # replay parity compares identical quantization (the harness enables
        # this for the --fp8_kv_cache lane; the eager ORACLE stays pure bf16).
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_fp8_sparse_decode import (
            pack_d_kv_fp8,
            unpack_d_kv_fp8,
        )

        flat = kv_contig.reshape(-1, 576)
        kv_contig = unpack_d_kv_fp8(pack_d_kv_fp8(flat)).view_as(kv_contig)
    mla_out = _run_flash_mla_sparse_fwd_maybe_splitkv(
        q_contig,
        kv_contig,
        idx_3d,
        D_SM_SCALE,
        sink,
        topk_len,
    )
    if out is not None:
        out.copy_(mla_out)
        return out
    return mla_out
