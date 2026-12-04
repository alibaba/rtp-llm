# -*- coding: utf-8 -*-
"""Unified JAX dense & FP8 quantized linear projections (zero top-level jax/numpy imports)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple

__all__ = [
    "bf16_dot", "fast_linear_pair_tpu", "fast_linear_tpu", "fp8_decode_linear_w8a16",
    "fp8_dense_dot", "head_dot_fp8", "head_proj", "merged_linear_bf16", "quantize_act_fp8",
    "quantized_linear_tpu", "requant_2d_fp8", "requant_3d_fp8", "select_qmm_tuned",
]

_MAX_VMEM_BYTES = 42 * 1024 * 1024


def _resolve_jnp_lax(jnp: Any, lax: Any) -> Tuple[Any, Any]:
    if jnp is not None and lax is not None:
        return jnp, lax
    import jax, jax.numpy as _jnp
    return (_jnp if jnp is None else jnp), (jax.lax if lax is None else lax)


def _next_mult(val: int, align: int) -> int:
    return ((int(val) + align - 1) // align) * align


def _as_f8(w: Any, jnp: Any, lax: Any) -> Any:
    return lax.bitcast_convert_type(w, jnp.float8_e4m3fn) if w.dtype == jnp.uint8 else w


def _lookup_tuned_v7(n_batch: int, n_out: int, n_in: int, x_q_dtype_name: str) -> Optional[Tuple[int, ...]]:
    from rtp_llm.tpu.worker.quant import tuned_v7
    return tuned_v7.lookup(int(n_batch), int(n_out), int(n_in), x_q_dtype_name, "float8_e4m3fn")


def bf16_dot(
    x: Any, w: Any, *, transpose_rhs: bool = True, out_dtype: Any = None, lax: Any = None, jnp: Any = None,
) -> Any:
    """BF16 MXU matrix multiply (or f32 when ``w`` is f32) with float32 accumulation."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    w_arr = jnp.asarray(w)
    dt = jnp.bfloat16 if w_arr.dtype != jnp.float32 else jnp.float32
    out = lax.dot_general(jnp.asarray(x, dt), jnp.asarray(w_arr, dt), (((x.ndim - 1,), (1 if transpose_rhs else 0,)), ((), ())), preferred_element_type=jnp.float32)
    return out if out_dtype is None else out.astype(out_dtype)


def merged_linear_bf16(
    x: Any, merged_w: Any, widths: Sequence[int], *, transpose_rhs: bool = True, out_dtype: Any = None, lax: Any = None, jnp: Any = None,
) -> Tuple[Any, ...]:
    """Single BF16 projection against concatenated weights sliced by ``widths``."""
    fused = bf16_dot(x, merged_w, transpose_rhs=transpose_rhs, out_dtype=out_dtype, lax=lax, jnp=jnp)
    out, off = [], 0
    for wd in widths:
        w_i = int(wd)
        out.append(fused[..., off : off + w_i])
        off += w_i
    return tuple(out)


def _quantize_fp8_axis(x: Any, axis: int, jnp: Any) -> Tuple[Any, Any]:
    if jnp is None:
        import jax.numpy as jnp
    xf, f32 = jnp.asarray(x, jnp.float32), jnp.float32
    sc = (jnp.maximum(jnp.max(jnp.abs(xf), axis=axis, keepdims=True), f32(1e-12)) / f32(448.0)).astype(f32)
    return jnp.clip(xf / sc, -448.0, 448.0).astype(jnp.float8_e4m3fn), sc


def quantize_act_fp8(x: Any, *, jnp: Any = None) -> Tuple[Any, Any]:
    """Per-row symmetric E4M3FN activation quantization returning ``(x_q, x_scale)``."""
    return _quantize_fp8_axis(x, -1, jnp)


def requant_2d_fp8(w_2d: Any, *, jnp: Any = None) -> Tuple[Any, Any]:
    """Quantize 2D weight ``[N, K]`` per output channel to ``(e4m3fn [N, K], f32 scale [N])``."""
    w_q, sc = _quantize_fp8_axis(w_2d, 1, jnp)
    return w_q, sc.reshape((int(w_q.shape[0]),))


def requant_3d_fp8(w_3d: Any, *, jnp: Any = None) -> Tuple[Any, Any]:
    """Quantize 3D per-head projection ``[H, K, N]`` per ``(H, N)`` slice to ``float8_e4m3fn``."""
    return _quantize_fp8_axis(w_3d, 1, jnp)


def fp8_decode_linear_w8a16(
    x: Any, w_q: Any, w_s: Optional[Any], *, w_is_nk: bool = False, out_dtype: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """Zero-quant W8A16 FP8 linear supporting per-channel ``[N]`` and blockwise ``[K//128, N//128]`` scales."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, bf16 = jnp.float32, jnp.bfloat16
    lead, k = tuple(int(d) for d in x.shape[:-1]), int(x.shape[-1])
    x_2d, dt, w_arr = x.reshape(-1, k), (x.dtype if out_dtype is None else out_dtype), jnp.asarray(w_q)
    n, cdim = int(w_arr.shape[0] if w_is_nk else w_arr.shape[1]), (((1,), (1,)) if w_is_nk else ((1,), (0,)))
    if w_s is None:
        w_c = w_arr if w_arr.dtype == x_2d.dtype else w_arr.astype(x_2d.dtype)
        return lax.dot_general(x_2d, w_c, dimension_numbers=(cdim, ((), ())), preferred_element_type=f32).astype(dt).reshape(*lead, n)
    w_f8 = lax.bitcast_convert_type(w_arr, jnp.float8_e4m3fn) if w_arr.dtype.kind in ("u", "i") else w_arr
    x_in, ws = (x_2d if x_2d.dtype == bf16 else x_2d.astype(bf16)), jnp.asarray(w_s, f32)
    pc_shape = (n, 1) if w_is_nk else (1, n)
    if ws.ndim <= 1 or (ws.ndim == 2 and ws.shape == pc_shape):
        acc = lax.dot_general(x_in, w_f8, dimension_numbers=(cdim, ((), ())), preferred_element_type=f32)
        ws_bc = ws if ws.ndim == 0 else (ws.reshape(()) if ws.size == 1 else ws.reshape(1, n))
        return (acc * ws_bc).astype(dt).reshape(*lead, n)
    if ws.ndim != 2:
        raise ValueError(f"Unsupported FP8 weight scale shape {tuple(ws.shape)} for (K={k}, N={n})")
    s_kn, w_kn = (ws.T, w_f8.T) if w_is_nk else (ws, w_f8)
    sk, sn = int(s_kn.shape[0]), int(s_kn.shape[1])
    if sk == 1 and sn == 1:
        out = lax.dot_general(x_in, w_f8, dimension_numbers=(cdim, ((), ())), preferred_element_type=f32) * s_kn[0, 0]
    elif (k == sk * 128 and n == sn * 128) or ((k % sk) == 0 and (n % sn) == 0 and sk != (k + 127) // 128 and sn != (n + 127) // 128):
        bk, bn = k // sk, n // sn
        acc_b = lax.dot_general(x_in.reshape(-1, sk, bk), w_kn.reshape(sk, bk, sn, bn), dimension_numbers=(((2,), (1,)), ((1,), (0,))), preferred_element_type=f32)
        out = jnp.sum(acc_b * s_kn[:, None, :, None], axis=0).reshape(-1, n)
    else:
        bk = 128 if sk == (k + 127) // 128 else max(1, (k + sk - 1) // sk)
        bn = 128 if sn == (n + 127) // 128 else max(1, (n + sn - 1) // sn)
        w_deq = (w_kn.astype(f32) * jnp.repeat(jnp.repeat(s_kn, bk, axis=0)[:k], bn, axis=1)[:, :n]).astype(bf16)
        out = lax.dot_general(x_in, w_deq, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=f32)
    return out.astype(dt).reshape(*lead, n)


def _est_qmm_vmem_bytes(n_batch: int, n_out: int, n_in: int, bbs: int, obs: int, ibs: int, x_q_bits: int, quantize_act: bool) -> int:
    nb, no, ni = n_batch // bbs, n_out // obs, n_in // ibs
    x_bits, x_max_bits, w_bits, ws_bits, out_bits = bbs * ibs * 16, bbs * 32, obs * ibs * 8, obs * 32, bbs * obs * 16
    vmem = (x_bits + x_max_bits + w_bits + ws_bits + out_bits) * 2
    vmem += (x_bits if (nb > 1 or ni > 1) else 0) + (x_max_bits if nb > 1 else 0) + (w_bits if (no > 1 or ni > 1) else 0) + (ws_bits if no > 1 else 0) + (out_bits if (nb > 1 or no > 1) else 0)
    scratch = (bbs * obs * 32 if ni > 1 else 0) + ((bbs * ibs * x_q_bits + bbs * 32) if (quantize_act and ni == 1 and no > 1) else 0)
    return (vmem + 2 * scratch) // 8


def select_qmm_tuned(n_batch: int, n_out: int, n_in: int, x_q_dtype_name: str, *, tpu_version: Optional[int] = None) -> Tuple[int, int, int, int]:
    """Select ``(bbs, obs, ibs, n_lane_mult)`` from tuned tables or VMEM-safe heuristics."""
    hit = None
    try:
        from rtp_llm.tpu.worker.kernels.fp8.quantized_matmul import tuned_block_sizes as tbs
        ver = int(tbs.get_tpu_version() if tpu_version is None else tpu_version)
        hit = tbs.TUNED_BLOCK_SIZES.get(tbs.TunedKey(ver, int(n_batch), int(n_out), int(n_in), x_q_dtype_name, "float8_e4m3fn"))
    except ImportError:
        hit = None
    if hit is not None:
        return int(hit.batch_block_size), int(hit.out_block_size), int(hit.in_block_size), int(hit.n_lane_multiplier)
    if (tv7 := _lookup_tuned_v7(n_batch, n_out, n_in, x_q_dtype_name)) is not None:
        return int(tv7[0]), int(tv7[1]), int(tv7[2]), int(tv7[3]) if len(tv7) > 3 else 1
    quant_act = x_q_dtype_name != "bfloat16"
    x_q_bits = 8 if quant_act else 16
    bbs_cands = [b for b in (1024, 512, 256, 128) if b <= _next_mult(n_batch, 128)] if int(n_batch) >= 128 else [min(512, _next_mult(n_batch, 16))]
    obs_cands = [c for c in (4096, 2048, 1024, 512, 256, 128) if c <= min(4096 if quant_act else 2048, max(256, _next_mult(n_out, 128)))]
    in_lim = (int(n_in) if int(n_in) % 128 == 0 else _next_mult(n_in, 128)) if quant_act else 16384
    ibs_cands = [c for c in (16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256, 128) if c <= min(in_lim, max(128, _next_mult(n_in, 128)))]
    eff_batch = _next_mult(n_batch, 16) if int(n_batch) < 128 else int(n_batch)
    best, best_cost, denom_vol = None, float("inf"), float(max(1, eff_batch * int(n_out) * int(n_in)))
    for bbs in bbs_cands:
        p_batch = _next_mult(n_batch, bbs)
        nb = p_batch // bbs
        for obs in obs_cands:
            p_out = _next_mult(n_out, obs)
            no = p_out // obs
            for ibs in ibs_cands:
                if quant_act and ibs > 8192 and (int(n_in) != ibs or bbs > 512):
                    continue
                p_in = _next_mult(n_in, ibs)
                ni = p_in // ibs
                pad_ratio = (p_batch * p_out * p_in) / denom_vol
                if pad_ratio <= 1.20 and _est_qmm_vmem_bytes(p_batch, p_out, p_in, bbs, obs, ibs, x_q_bits, quant_act) <= _MAX_VMEM_BYTES:
                    hbm = (no * p_batch * p_in * 2 + nb * p_out * p_in) * pad_ratio
                    k_pen = 1.0 + (0.20 if nb <= 8 else 0.12) * (ni - 1)
                    small_pen = (1.15 if obs < 256 else 1.0) * (1.15 if bbs < 256 and int(n_batch) >= 256 else 1.0)
                    cost = hbm * k_pen * small_pen + nb * no * ni * 5e5
                    if cost < best_cost:
                        best_cost, best = cost, (bbs, obs, ibs, 1)
    if best is not None:
        return best
    return (min(512, _next_mult(n_batch, 16)) if int(n_batch) < 128 else min(1024, _next_mult(n_batch, 128))), 128, 128, 1


def quantized_linear_tpu(
    x: Any, w_q: Any, row_s: Any, *, w8a16_max_rows: int = 63, tuned_selector: Optional[Callable[..., Tuple[int, int, int, int]]] = None,
) -> Optional[Any]:
    """Per-channel FP8 linear via Pallas ``quantized_matmul_kernel`` on TPU; returns ``None`` if unadmitted."""
    import jax, jax.numpy as jnp
    if str(jax.default_backend()) != "tpu":
        return None
    from rtp_llm.tpu.worker.kernels.fp8.quantized_matmul import kernel as qm_kernel, tuned_block_sizes as tbs
    m_dim, k_dim, n_dim = int(x.shape[0]), int(x.shape[1]), int(w_q.shape[0])
    if m_dim <= 0 or k_dim <= 0 or n_dim <= 0:
        return None
    wf = _as_f8(w_q, jnp, jax.lax)
    if wf.dtype != jnp.float8_e4m3fn:
        return None
    bf16 = jnp.bfloat16
    x_bf, s_f32, use_w8a16 = jnp.asarray(x, bf16), jnp.asarray(row_s, jnp.float32).reshape((n_dim,)), m_dim <= int(w8a16_max_rows)
    x_q_dt, x_q_name = (bf16, "bfloat16") if use_w8a16 else (jnp.float8_e4m3fn, "float8_e4m3fn")
    tv = tbs.TunedValue(*(select_qmm_tuned if tuned_selector is None else tuned_selector)(m_dim, n_dim, k_dim, x_q_name))
    if use_w8a16:
        return qm_kernel.quantized_matmul_kernel(x_bf, wf, s_f32, x_q_dtype=x_q_dt, tuned_value=tv).astype(bf16)
    row_zero = jnp.max(jnp.abs(x_bf), axis=-1, keepdims=True) == bf16(0.0)
    x_safe = x_bf.at[:, :1].set(jnp.where(row_zero, bf16(1.0), x_bf[:, :1]))
    return jnp.where(row_zero, bf16(0.0), qm_kernel.quantized_matmul_kernel(x_safe, wf, s_f32, x_q_dtype=x_q_dt, tuned_value=tv).astype(bf16))


def fp8_dense_dot(
    x: Any, w_bf16: Any, fp8_pair: Optional[Tuple[Any, ...]] = None, *, w8a16_max_rows: int = 127,
    out_dtype: Any = None, lax: Any = None, jnp: Any = None,
) -> Any:
    """W8A8/W8A16 Pallas ``quantized_matmul_kernel`` on TPU, with BF16 MXU fallback."""
    import jax
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    tgt = jnp.float32 if out_dtype is None else out_dtype
    if fp8_pair is None or str(jax.default_backend()) != "tpu":
        return bf16_dot(x, w_bf16, transpose_rhs=True, out_dtype=tgt, lax=lax, jnp=jnp)
    x_2d, w_q_f8, w_s_f32 = jnp.asarray(x, jnp.bfloat16), _as_f8(fp8_pair[0], jnp, lax), jnp.asarray(fp8_pair[1], jnp.float32)
    w_ndim = int(w_q_f8.ndim)
    n_out, n_in = (int(w_q_f8.shape[0]), int(w_q_f8.shape[1])) if w_ndim == 2 else (0, 0)
    pc_scale = (
        w_s_f32.ndim == 0
        or (w_s_f32.ndim == 1 and w_s_f32.size in (n_out, 1))
        or (w_s_f32.ndim == 2 and w_s_f32.shape in ((n_out, 1), (1, 1)))
    )
    if w_ndim == 2 and w_q_f8.dtype == jnp.float8_e4m3fn and (n_out % 128) == 0 and (n_in % 128) == 0 and pc_scale:
        from rtp_llm.tpu.worker.kernels.fp8 import quantized_matmul as qm
        n_batch = int(x_2d.shape[0])
        use_f8 = n_batch > int(w8a16_max_rows)
        x_q_dt, x_q_name = (w_q_f8.dtype, "float8_e4m3fn") if use_f8 else (None, "bfloat16")
        tv_tuple = select_qmm_tuned(n_batch, n_out, n_in, x_q_name)
        ws_1d = w_s_f32.reshape(n_out) if w_s_f32.size == n_out else jnp.broadcast_to(w_s_f32.reshape(()), (n_out,))
        try:
            tv = qm.TunedValue(*tv_tuple)
        except ImportError:
            tv = None
        if tv is not None:
            return qm.quantized_matmul_kernel(x_2d, w_q_f8, ws_1d, x_q_dtype=x_q_dt, tuned_value=tv).astype(tgt)
        return qm.quantized_matmul_kernel(x_2d, w_q_f8, ws_1d, x_q_dtype=x_q_dt).astype(tgt)
    return fp8_decode_linear_w8a16(x_2d, w_q_f8, w_s_f32, w_is_nk=True, out_dtype=tgt, jnp=jnp, lax=lax)


def fast_linear_tpu(x: Any, w: Any, w_scale: Optional[Any] = None, *, out_dtype: Any = None) -> Any:
    """Linear projection: W8A8 FP8 MXU on TPU across prefill & decode; BF16 fallback off-TPU."""
    import jax, jax.numpy as jnp
    tgt, f32, dn = (x.dtype if out_dtype is None else out_dtype), jnp.float32, (((1,), (1,)), ((), ()))
    if w_scale is not None:
        wf = _as_f8(w, jnp, jax.lax)
        if str(jax.default_backend()) != "tpu" and int(x.shape[0]) <= 64:
            return (jax.lax.dot_general(x.astype(jnp.bfloat16), wf.astype(jnp.bfloat16), dn, preferred_element_type=f32) * w_scale.astype(f32)[None]).astype(tgt)
        xq, xs = quantize_act_fp8(x, jnp=jnp)
        return (jax.lax.dot_general(xq, wf, dn, preferred_element_type=f32) * xs * w_scale.astype(f32)[None]).astype(tgt)
    return jax.lax.dot_general(x if x.dtype == w.dtype else x.astype(w.dtype), w, dn, preferred_element_type=f32).astype(tgt)


def fast_linear_pair_tpu(x: Any, wa: Any, sa: Optional[Any], wb: Any, sb: Optional[Any], *, out_dtype: Any = None) -> Tuple[Any, Any]:
    """Paired linear sharing W8A8 activation quantization on TPU."""
    import jax, jax.numpy as jnp
    if sa is not None and sb is not None and str(jax.default_backend()) == "tpu":
        tgt, f32, dn = (x.dtype if out_dtype is None else out_dtype), jnp.float32, (((1,), (1,)), ((), ()))
        xq, xs = quantize_act_fp8(x, jnp=jnp)
        wfa, wfb = _as_f8(wa, jnp, jax.lax), _as_f8(wb, jnp, jax.lax)
        return (
            (jax.lax.dot_general(xq, wfa, dn, preferred_element_type=f32) * xs * sa.astype(f32)[None]).astype(tgt),
            (jax.lax.dot_general(xq, wfb, dn, preferred_element_type=f32) * xs * sb.astype(f32)[None]).astype(tgt),
        )
    return fast_linear_tpu(x, wa, sa, out_dtype=out_dtype), fast_linear_tpu(x, wb, sb, out_dtype=out_dtype)


def head_dot_fp8(a: Any, w_pair: Tuple[Any, Any], *, use_tpu: bool = False) -> Any:
    """Per-head projection ``[T, H, K] @ [H, K, N] -> [T, H, N]`` via W8A8/W8A16 FP8 dot."""
    import jax, jax.numpy as jnp
    f32, bf16, dn = jnp.float32, jnp.bfloat16, (((2,), (1,)), ((1,), (0,)))
    w_q, s_f32 = w_pair
    wf, is_pf = _as_f8(w_q, jnp, jax.lax), use_tpu and int(a.shape[0]) >= 64
    if is_pf and str(wf.dtype) == "float8_e4m3fn":
        a_q, a_s = quantize_act_fp8(a, jnp=jnp)
        return (jax.lax.dot_general(a_q, wf, dn, preferred_element_type=f32) * a_s.transpose(1, 0, 2) * jnp.asarray(s_f32, f32)).transpose(1, 0, 2).astype(bf16)
    w_rhs = wf if (use_tpu and not is_pf and str(jax.default_backend()) == "tpu") else wf.astype(bf16)
    acc = jax.lax.dot_general(jnp.asarray(a, bf16), w_rhs, dn, preferred_element_type=f32)
    return (jnp.asarray(acc, f32) * jnp.asarray(s_f32, f32)).transpose(1, 0, 2).astype(bf16 if use_tpu else f32)


def head_proj(a: Any, w: Any, *, parity: bool = True, use_tpu: bool = False) -> Any:
    """Per-head MLA projection ``[T, H, K] @ [H, K, N] -> [T, H, N]`` (FP8 tuple or BF16/F32)."""
    if type(w) is tuple:
        return head_dot_fp8(a, w, use_tpu=use_tpu)
    import jax, jax.numpy as jnp
    if use_tpu:
        return jax.lax.dot_general(jnp.asarray(a, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16), (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.float32).transpose(1, 0, 2).astype(jnp.bfloat16)
    y = jnp.einsum("thk,hkn->thn", a, jnp.asarray(w, jnp.float32))
    return jax.lax.reduce_precision(jnp.asarray(y, jnp.float32), 8, 7) if parity else y
