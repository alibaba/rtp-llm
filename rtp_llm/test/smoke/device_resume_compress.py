"""Dense arithmetic reference for the SM103 compressed KV writer.

The caller reconstructs absolute input windows, CP ownership and destination bytes.
This function has no access to the block tables, writer slot mappings or KV pool.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _dense_projection(
    keys,
    scores,
    weight,
    frequencies,
    output,
    pooled_out,
    norm_out,
    epsilon: tl.constexpr,
    DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    ROPE: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.arange(0, WINDOW)
    lane = tl.arange(0, DIM)
    off = (row * WINDOW + token[:, None]) * DIM + lane[None, :]
    k = tl.load(keys + off)
    score = tl.load(scores + off)
    probabilities = tl.softmax(score, dim=0)
    pooled = tl.sum(k * probabilities, axis=0)
    variance = tl.sum(pooled * pooled, axis=0) / DIM
    normalized = (
        pooled * tl.rsqrt(variance + epsilon) * tl.load(weight + lane).to(tl.float32)
    )
    pair = tl.arange(0, DIM // 2)
    local = pair - (DIM - ROPE) // 2
    fbase = frequencies + row * ROPE + tl.maximum(local, 0)
    cos = tl.load(fbase, mask=local >= 0, other=1.0)
    sin = tl.load(fbase + ROPE // 2, mask=local >= 0, other=0.0)
    even, odd = tl.split(tl.reshape(normalized, (DIM // 2, 2)))
    rotated = tl.interleave(even * cos - odd * sin, odd * cos + even * sin)
    tl.store(output + row * DIM + lane, rotated)
    tl.store(pooled_out + row * DIM + lane, pooled)
    tl.store(norm_out + row * DIM + lane, normalized)


def staged_projection(keys, scores, weight, frequencies, epsilon):
    n, window, dim = keys.shape
    out = torch.empty((n, dim), device=keys.device, dtype=torch.float32)
    pooled, norm = torch.empty_like(out), torch.empty_like(out)
    _dense_projection[(n,)](
        keys.contiguous(),
        scores.contiguous(),
        weight,
        frequencies.contiguous(),
        out,
        pooled,
        norm,
        float(epsilon),
        dim,
        window,
        frequencies.shape[-1],
        num_warps=1 if dim == 128 else 16 if window == 128 else 4,
    )
    return out, pooled, norm


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0,$1,$2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0,$1,$2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0,$1,$2,$3;",
        "=f,f,f,f",
        [a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _div(a, b):
    return tl.inline_asm_elementwise(
        "div.full.f32 $0,$1,$2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _csa_projection(
    keys,
    scores,
    weight,
    frequencies,
    output,
    pooled_out,
    norm_out,
    epsilon: tl.constexpr,
):
    # The aligned SM103 ratio-4, head_dim=512 native compressor uses four FP32
    # channels per thread. Express its FP32 contraction schedule explicitly.
    i = tl.program_id(0)
    ch = tl.arange(0, 512)
    base = i * 8 * 512 + ch
    peak = tl.load(scores + base)
    for j in tl.static_range(1, 8):
        peak = tl.maximum(peak, tl.load(scores + base + j * 512))
    exps = ()
    for j in tl.static_range(8):
        s = tl.load(scores + base + j * 512)
        argument = _mul(s - peak, 1.4426950408889634)
        exp = tl.inline_asm_elementwise(
            "ex2.approx.f32 $0,$1;",
            "=f,f",
            [argument],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        exps += (exp,)
    denominator = exps[0]
    for j in tl.static_range(1, 8):
        denominator = _add(denominator, exps[j])
    acc = _mul(tl.load(keys + base + 512), _div(exps[1], denominator))
    acc = _fma(tl.load(keys + base), _div(exps[0], denominator), acc)
    for j in tl.static_range(2, 8):
        acc = _fma(tl.load(keys + base + j * 512), _div(exps[j], denominator), acc)

    ac, bd = tl.split(tl.reshape(acc, (128, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    group = _fma(b, b, _mul(a, a))
    group = _add(group, _mul(c, c))
    group = _fma(d, d, group)
    variance = tl.sum(group, axis=0) / 512.0
    inv = tl.rsqrt(_add(variance, epsilon))
    norm = _mul(_mul(acc, inv), tl.load(weight + ch).to(tl.float32))
    pair = tl.arange(0, 256)
    local = pair - 224
    fbase = frequencies + i * 64 + tl.maximum(local, 0)
    cos = tl.load(fbase, mask=local >= 0, other=1.0)
    sin = tl.load(fbase + 32, mask=local >= 0, other=0.0)
    even, odd = tl.split(tl.reshape(norm, (256, 2)))
    rotated = tl.interleave(
        _fma(even, cos, -_mul(odd, sin)), _fma(odd, cos, _mul(even, sin))
    )
    tl.store(output + i * 512 + ch, tl.where(ch < 448, norm, rotated))
    tl.store(pooled_out + i * 512 + ch, acc)
    tl.store(norm_out + i * 512 + ch, norm)


def independent_projection(keys, scores, weight, frequencies, epsilon):
    if keys.shape[1:] != (8, 512):
        return staged_projection(keys, scores, weight, frequencies, epsilon)
    n = keys.shape[0]
    projected = torch.empty((n, 512), device=keys.device, dtype=torch.float32)
    pooled, norm = torch.empty_like(projected), torch.empty_like(projected)
    _csa_projection[(n,)](
        keys.contiguous(),
        scores.contiguous(),
        weight,
        frequencies.contiguous(),
        projected,
        pooled,
        norm,
        float(epsilon),
        num_warps=4,
    )
    return projected, pooled, norm


_NATIVE_HASH = "8a8ceac25f47544e3467492cec118ac97acea1dafae646a61c2a0a72e44c7823"


@lru_cache(maxsize=1)
def _native_source():
    from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as kernel

    digest = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    if triton.__version__ != "3.6.0" or digest != _NATIVE_HASH:
        raise AssertionError(
            ("unsupported compressor arithmetic", triton.__version__, digest)
        )
    return digest


def dispatch(ctx):
    kw = ctx.kwargs
    dim, ratio, rope = kw["head_dim"], kw["compress_ratio"], kw["rope_head_dim"]
    geometry = dim, ratio, rope, kw["overlap"]
    warps = {(512, 4, 64, True): 4, (128, 4, 64, True): 1, (512, 128, 64, False): 16}
    tensors = {
        i: arg for i, arg in enumerate(ctx.args[:14]) if isinstance(arg, torch.Tensor)
    }
    unaligned = [i for i, arg in tensors.items() if arg.data_ptr() % 16]
    architecture = torch.cuda.get_device_capability(tensors[0].device)
    if architecture != (10, 3) or geometry not in warps or unaligned:
        raise AssertionError(
            ("unsupported compressor dispatch", architecture, geometry, unaligned)
        )
    return {
        "source_sha256": _native_source(),
        "triton": triton.__version__,
        "sm": architecture,
        "head_dim": dim,
        "ratio": ratio,
        "rope": rope,
        "warps": warps[geometry],
        "input_dtypes": {str(i): str(t.dtype) for i, t in tensors.items()},
        "input_strides": {str(i): list(t.stride()) for i, t in tensors.items()},
        "pointer_align_bytes": 16,
        "batched": not kw.get("disable_raw_path", False)
        and kw.get("seq_start_per_req") is not None
        and kw.get("cu_seq_per_req") is not None,
    }


def physical_rows(pool, slots, dim):
    width, scale, valid_scale = (128, 4, 4) if dim == 128 else (576, 8, 7)
    entries = pool.shape[1]
    if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
        raise AssertionError(
            ("bad compressor slot dtype/shape", slots.dtype, slots.shape)
        )
    if pool.dtype != torch.uint8 or pool.stride(0) < entries * (width + scale):
        raise AssertionError(("bad compressed pool", pool.dtype, pool.stride()))
    raw = pool.as_strided(
        (pool.shape[0], entries * (width + scale)), (pool.stride(0), 1)
    )
    pages = slots.long() // entries
    lane = slots.long() % entries
    if (pages <= 0).any() or (pages >= pool.shape[0]).any():
        raise AssertionError("compressed slot points outside native pool")
    data = lane[:, None] * width + torch.arange(width, device=raw.device)
    scales = (
        entries * width
        + lane[:, None] * scale
        + torch.arange(valid_scale, device=raw.device)
    )
    return raw[pages[:, None], torch.cat((data, scales), dim=1)], pages, lane


def pack(vector, attention_pack):
    prepared = vector.bfloat16()
    if prepared.shape[1] == 512:
        return attention_pack(prepared)
    amplitude = prepared.float().abs().amax(1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amplitude / 448)))
    data = (
        (prepared.float() / scale)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    return torch.cat((data, scale.contiguous().view(torch.uint8)), dim=1)


def verify_writer(packet, runtime, rank, cp, ratio):
    row_ids = packet["ids"]
    meta = packet["dispatch"]
    if (packet["rank"], packet["cp"], meta["ratio"], meta["source_sha256"]) != (
        rank,
        cp,
        ratio,
        _NATIVE_HASH,
    ):
        raise AssertionError("wrong compressed writer rank, layout or source")
    if (
        row_ids.dtype != torch.int64
        or row_ids.ndim != 1
        or any(
            packet[key].dtype != torch.int64 or packet[key].shape != row_ids.shape
            for key in ("lanes", "pages")
        )
    ):
        raise AssertionError("malformed compressed row, page or slot ID")
    ends = (row_ids + 1) * ratio - 1
    if (
        ends // packet["physical"] % cp != rank
    ).any() or row_ids.unique().numel() != len(row_ids):
        raise AssertionError("duplicate or misowned compressor positions")
    if not torch.equal(packet["lanes"], ends % (ratio * packet["entries"]) // ratio):
        raise AssertionError("wrong native kernel slot for absolute position")
    by_id = {int(v): i for i, v in enumerate(runtime["ids"].tolist())}
    positions = torch.tensor([by_id[i] for i in row_ids.tolist()], dtype=torch.long)
    if not torch.equal(runtime["page_ids"][positions], packet["pages"]):
        raise AssertionError(
            "writer and independently addressed runtime page IDs differ"
        )
    physical = runtime["rows"][positions]
    if not torch.equal(physical, packet["native"]):
        raise AssertionError(
            "writer slots and independently addressed runtime bytes differ"
        )
    for name in ("packed", "eager"):
        if packet[name].dtype != torch.uint8 or packet[name].shape != physical.shape:
            raise AssertionError(("malformed compressor evidence", name))
    staged_diff = (physical != packet["packed"]).nonzero()
    eager_diff = (physical != packet["eager"]).nonzero()
    if staged_diff.numel():
        raise AssertionError(
            (
                "unexplained staged compressor byte",
                [(row_ids[r].item(), c) for r, c in staged_diff.tolist()],
            )
        )
    return {
        "rows": len(row_ids),
        "bytes": physical.numel(),
        "native_staged_mismatches": 0,
        "eager_native_disagreements": [
            [row_ids[r].item(), c, packet["eager"][r, c].item(), physical[r, c].item()]
            for r, c in eager_diff.tolist()
        ],
        "dispatch": meta,
    }
