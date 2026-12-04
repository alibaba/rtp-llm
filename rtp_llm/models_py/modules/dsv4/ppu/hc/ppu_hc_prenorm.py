"""Deterministic M890P HC PRE adapter over the existing DeepGEMM kernel."""

import logging
from functools import lru_cache
from pathlib import Path

import torch

_HDR = (
    "using gemm_t = deep_gemm::HcPrenormGemm<\n"
    "    {N}, {K}, {BLOCK_M}, {BLOCK_N}, {BLOCK_K}, {NUM_SPLITS},\n"
    "    {FAST_BF16_TO_TF32}, "
)
_TEMPLATE = (
    _HDR + "false>;\ngemm_t::run(d, sqr_sum, m, a, b, stream, num_sms, smem_size);"
)
_WORKSPACE_TEMPLATE = (
    _HDR + "{BLOCK_M} * 2, 2, (1u << 22)>;\n"
    "gemm_t::run(reduced, reduced_squares, m, a, b, stream, num_sms, smem_size,\n"
    "            d, sqr_sum, counter);"
)


def launch_geometry(m: int, k: int, n: int, *, is_ppu1v5: bool = True) -> dict:
    """Match the vendor's M890P AIU and 810E CuTe tile alignment."""
    if m <= 0 or k != 16384 or n != 24:
        raise ValueError(
            "deterministic PPU HC requires M>0, K=16384, N=24 (DSV4 Flash)"
        )
    # AIU load + two 4096-element stages require 64x64 tiles; larger tiles misread.
    bk, align = 64, 8 if is_ppu1v5 else 16
    splits = 64 if m <= 256 else (32 if m <= 512 or m >= 8192 else 16)
    return {
        "N": n,
        "K": k,
        "BLOCK_M": 64,
        "BLOCK_K": bk,
        "BLOCK_N": min(((n + align - 1) // align) * align, 32),
        "NUM_SPLITS": max(1, min(splits, k // bk)),
        # SDK 2.2 810E backend emits an invalid sreg if BF16->TF32 rounding runs.
        "FAST_BF16_TO_TF32": "true",
    }


@lru_cache(maxsize=None)
def _require_device(index: int) -> None:
    del index
    logging.info(
        "DSV4_HC_BACKEND deepgemm_deterministic: existing DeepGEMM partials + torch.sum"
    )


def _validate_tensors(dev: torch.device, tensors, alias_msg: str) -> None:
    if any(t.device != dev or not t.is_cuda or not t.is_contiguous() for t in tensors):
        raise ValueError("HC tensors must be contiguous and on the same PPU")
    if len({t.untyped_storage().data_ptr() for t in tensors}) != len(tensors):
        raise ValueError(alias_msg)


def _check_inputs(x, weight):
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("HC input and weight must be matrices")
    (m, k), (n, wk) = x.shape, weight.shape
    if k != wk:
        raise ValueError("HC input/weight K mismatch")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.float32:
        raise TypeError("HC requires BF16 input and FP32 weight")
    _validate_tensors(x.device, (x, weight), "HC input and weight must not alias")
    _require_device(x.device.index)
    return launch_geometry(
        m, k, n, is_ppu1v5=torch.cuda.get_device_capability(x.device) == (8, 9)
    )


def tf32_hc_prenorm_gemm(x, weight, out, sqrsum, requested_splits=None):
    """Fill the single-plane FP32 output ABI via deterministic split-K reduction."""
    del requested_splits
    cfg = _check_inputs(x, weight)
    m, n = x.shape[0], weight.shape[0]
    if any(t.dtype != torch.float32 for t in (out, sqrsum)):
        raise TypeError("HC requires FP32 outputs")
    if tuple(out.shape) != (1, m, n) or tuple(sqrsum.shape) != (1, m):
        raise ValueError("HC outputs must retain the single-plane ABI")
    _validate_tensors(
        x.device,
        (x, weight, out, sqrsum),
        "HC input, weight and outputs must not alias",
    )
    partials, squares = _launch_partials(x, weight, cfg)
    torch.sum(partials, dim=0, out=out[0])
    torch.sum(squares, dim=0, out=sqrsum[0])
    return out


def tf32_hc_prenorm_partials(x, weight):
    """Expose split planes for consumers with their own reduction."""
    return _launch_partials(x, weight, _check_inputs(x, weight))


def _launch_partials(x, weight, cfg):
    import deep_gemm
    from deep_gemm.jit_kernels.tuner import jit_tuner
    from deep_gemm.jit_kernels.utils import get_num_sms

    splits, (m, n), dev = cfg["NUM_SPLITS"], (x.shape[0], weight.shape[0]), x.device
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    partials = torch.empty((splits, m, n), dtype=f32, device=dev)
    squares = torch.empty((splits, m), dtype=f32, device=dev)
    bm, bn, bk = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]
    smem = 2 * (bm * (bk + 8) * 2 + bn * (bk + 4) * 4)
    st, nsm = torch.cuda.current_stream(dev), get_num_sms()
    args = (x, weight, partials, squares, m, st, nsm, smem)
    sub = "include/deep_gemm/impls/tf32_hc_prenorm_gemm.cuh"
    arg_defs = [("a", bf16), ("b", f32), ("d", f32), ("sqr_sum", f32), ("m", int)]
    arg_defs += [("stream", torch.cuda.Stream), ("num_sms", int), ("smem_size", int)]
    if (Path(deep_gemm.__file__).parent / sub).is_file():
        r = torch.empty((m, n), dtype=f32, device=dev)
        rs = torch.empty((m,), dtype=f32, device=dev)
        args += (r, rs, torch.zeros(((m + bm - 1) // bm,), dtype=i32, device=dev))
        arg_defs += [("reduced", f32), ("reduced_squares", f32), ("counter", i32)]
        inc = "<deep_gemm/impls/tf32_hc_prenorm_gemm.cuh>"
        nm, tmpl = "rtp_dsv4_hc_prenorm_workspace", _WORKSPACE_TEMPLATE
    else:
        inc = '"../deep_gemm/tf32_hc_prenorm_gemm.cuh"'
        nm, tmpl = "rtp_dsv4_hc_prenorm_partials", _TEMPLATE
    # Distinct kernel name prevents vendor tuner collisions with cached atomic builds.
    kw = dict(name=nm, keys=cfg, space=(), includes=(inc,), arg_defs=tuple(arg_defs))
    kw.update(template=tmpl, args=args, jit_include_dir="actlize_v1.0.0")
    jit_tuner.compile_and_tune(**kw)(*args)
    return partials, squares
