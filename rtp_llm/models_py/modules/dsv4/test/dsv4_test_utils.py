"""Shared fixtures, stubs, CP generators, and CUDA Graph helpers."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import random
import sys
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[5]
DSV4_ROOT = REPO_ROOT / "rtp_llm/models_py/modules/dsv4"
close, eq = torch.testing.assert_close, torch.equal


def i32(vals, dev="cpu") -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int32, device=dev)


def i64(vals, dev="cpu") -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int64, device=dev)


def bare_module(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


@contextmanager
def patch_attrs(target, items):
    with ExitStack() as st:
        for k, v in items:
            st.enter_context(patch.object(target, k, v))
        yield


@contextmanager
def patch_returns(target, **returns):
    with ExitStack() as st:
        for k, v in returns.items():
            st.enter_context(patch.object(target, k, return_value=v))
        yield


def gpu_test_enabled() -> bool:
    return os.environ.get("GPU_COUNT", "0") != "0"


_ASYNC_IDENTITY_MODS: set[int] = set()


def _add_mod(name: str, path: list | None = None):
    if name in sys.modules:
        return sys.modules[name], False
    m = types.ModuleType(name)
    if path is not None:
        m.__path__ = path
    sys.modules[name] = m
    return m, True


def install_cpu_native_stubs(*, include_deep_gemm: bool = False) -> None:
    if gpu_test_enabled():
        return
    try:
        import librtp_compute_ops  # noqa: F401
    except ImportError:
        sub, _ = _add_mod("librtp_compute_ops.rtp_llm_ops")
        pkg, created = _add_mod("librtp_compute_ops")
        if created:
            pkg.rtp_llm_ops = sub
    if include_deep_gemm:
        try:
            import deep_gemm  # noqa: F401
        except ImportError:
            fn = lambda *a, **k: None
            lay, created_lay = _add_mod("deep_gemm.utils.layout")
            if created_lay:
                lay.get_mn_major_tma_aligned_packed_ue8m0_tensor = fn
            utils, created_u = _add_mod("deep_gemm.utils")
            if created_u:
                utils.layout = lay
            dg, created_dg = _add_mod("deep_gemm")
            if created_dg:
                dg.utils = utils


def _stub_dequant_triton(dequant_calls) -> None:
    _dqk = "out k_cache seq_lens gather_lens block_table block_size offset".split()

    def _rec(*a, **kw):
        d = {**dict(zip(_dqk, a)), **kw}
        dequant_calls.append(d)
        d["out"].zero_()

    def _dq_flat(out, packed):
        w = min(out.shape[-1], packed.shape[-1])
        out.zero_()
        out[..., :w].copy_(packed[..., :w].to(out.dtype))

    def _ag(lt, dev, _sz, rw, _k, _p, *, stream=None, ag_fn=None, **_kw):
        if stream is None:
            return ag_fn(lt, group=None)
        ct = sys.modules["rtp_llm.models_py.distributed.collective_torch"]
        pg = ct._get_group(ct.Group.TP)
        ws = torch.distributed.get_world_size(pg)
        cur = torch.cuda.current_stream(dev)
        gat = torch.empty((ws * int(lt.shape[0]), rw), dtype=lt.dtype, device=dev)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            work = torch.distributed.all_gather_into_tensor(
                gat, lt, group=pg, async_op=True
            )
            (ev := torch.cuda.Event()).record(stream)
        return gat, work, ev, cur

    def _no_fast(*_a, **_k):
        return False

    dq, created = _add_mod("rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton")
    if created:
        dq.ENTRY_BYTES = 584
        dq.dequantize_and_gather_k_cache = _rec
        dq.gather_k_cache_packed = _rec
        dq.dequantize_packed_k_cache_flat = _dq_flat
        dq.cp_direct_flat_pack_enabled = _no_fast
        dq.try_gather_k_cache_packed_to_flat = _no_fast
        dq.try_restore_dequantize_scatter_packed_k_cache_flat = _no_fast
        dq._cp_tp_all_gather = _ag


def stub_rtp_llm_packages(
    *, stub_collective=False, stub_profiler=False, dequant_calls=None
):
    for rel in (
        "rtp_llm rtp_llm/models_py rtp_llm/models_py/distributed"
        " rtp_llm/models_py/modules rtp_llm/models_py/modules/dsv4"
        " rtp_llm/models_py/modules/dsv4/fp8"
    ).split():
        _add_mod(rel.replace("/", "."), [str(REPO_ROOT / rel)])
    if stub_collective:
        grp = type("Group", (), {"TP": "TP", "DP": "DP"})
        ct, created = _add_mod("rtp_llm.models_py.distributed.collective_torch")
        if created:
            ct.Group = grp
            ct.all_gather = lambda loc, group=None: loc
            ct.acquire_grow_only_buffer = None
            ct.acquire_grow_only_u8_holder = None
            ct.all_gather_into = None
            ct._get_group = None
            ct._GROW_ONLY_CLEAR_EPOCH = 0
            ct._initialized = False
    if stub_profiler:

        @contextmanager
        def _noop(*_a, **_kw):
            yield

        pm, created = _add_mod("rtp_llm.models_py.modules.dsv4._profiler")
        if created:
            pm.record_function_range = _noop
    if dequant_calls is not None:
        _stub_dequant_triton(dequant_calls)


def load_dsv4_module(rel_path: str, module_name: str | None = None):
    suf = rel_path.replace("/", "_").removesuffix(".py")
    name = module_name or ("_dsv4_ut_" + suf)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, DSV4_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_cp_module(*, async_identity=False, dequant_calls=None):
    stub_rtp_llm_packages(
        stub_collective=True, stub_profiler=True, dequant_calls=dequant_calls
    )
    mod = load_dsv4_module("cp.py", "rtp_llm.models_py.modules.dsv4.cp")
    if async_identity and id(mod) not in _ASYNC_IDENTITY_MODS:
        fn = lambda loc, ctx, group=None: SimpleNamespace(wait=lambda: loc)
        mod.cp_all_gather_full_async = fn
        _ASYNC_IDENTITY_MODS.add(id(mod))
    return mod


def inspect_cuda_graph_nodes(graph: torch.cuda.CUDAGraph) -> dict[str, int]:
    rt, vp = ctypes.CDLL("libcudart.so"), ctypes.c_void_p
    gn, gt = rt.cudaGraphGetNodes, rt.cudaGraphNodeGetType
    gn.argtypes = [vp, ctypes.POINTER(vp), ctypes.POINTER(ctypes.c_size_t)]
    gt.argtypes = [vp, ctypes.POINTER(ctypes.c_int)]
    gn.restype = gt.restype = ctypes.c_int
    raw, num = vp(graph.raw_cuda_graph()), ctypes.c_size_t(0)
    assert gn(raw, None, ctypes.byref(num)) == 0
    n = int(num.value)
    counts = {"total": n, "kernel": 0, "memcpy": 0, "memset": 0, "other": 0}
    if not n:
        return counts
    nodes, nt = (vp * n)(), ctypes.c_int(-1)
    assert gn(raw, nodes, ctypes.byref(num)) == 0
    names = {0: "kernel", 1: "memcpy", 2: "memset"}
    for i in range(n):
        assert gt(nodes[i], ctypes.byref(nt)) == 0
        nv = int(nt.value)
        counts[names[nv] if nv in names else "other"] += 1
    return counts


def capture_cuda_graph(
    fn, *, warmup=3, repeats_in_graph=1, inspect_nodes=True, extra=None, stream=None
):
    for _ in range(warmup):
        fn()
    if extra:
        extra()
    torch.cuda.synchronize()
    graph, out = torch.cuda.CUDAGraph(keep_graph=inspect_nodes), None
    gctx = (
        torch.cuda.graph(graph)
        if stream is None
        else torch.cuda.graph(graph, stream=stream)
    )
    with gctx, torch.inference_mode():
        for _ in range(repeats_in_graph):
            out = fn()
    torch.cuda.synchronize()
    return graph, out, (inspect_cuda_graph_nodes(graph) if inspect_nodes else {})


def make_freqs_cis(rows: int, rope_dim: int = 64, device="cuda") -> torch.Tensor:
    ang = torch.rand(rows, rope_dim // 2, device=device) * 6.28
    return torch.polar(torch.ones_like(ang), ang).to(torch.complex64).contiguous()


def make_tilelang_hc_unit(
    *,
    dim=4096,
    device="cpu",
    seed=0,
    layer_id=0,
    name="attn_hc",
    hc_mult=4,
    sinkhorn_iters=20,
    cls=None,
):
    if cls is None:
        from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import TileLangHCUnit

        cls = TileLangHCUnit
    g, m = torch.Generator(device="cpu").manual_seed(seed), (2 + hc_mult) * hc_mult
    fn = (torch.randn((m, hc_mult * dim), generator=g) * 0.02).to(device)
    base = (torch.randn((m,), generator=g) * 0.05).to(device)
    scale = (torch.rand((3,), generator=g) * 0.5 + 0.5).to(device)
    return cls(
        fn,
        base,
        scale,
        dim=dim,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=sinkhorn_iters,
        norm_eps=1e-6,
        hc_eps=1e-6,
        layer_id=layer_id,
        name=name,
    )


def make_rmsnorm(dim: int = 4096, *, device="cpu", seed: int = 1):
    from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((dim,), generator=g, dtype=torch.bfloat16) * 0.1
    w = (torch.ones((dim,), dtype=torch.bfloat16) + noise).to(device)
    return RMSNorm(w, eps=1e-6)


def make_tilelang_hc_pair(
    dim: int = 4096, device="cpu", seed: int = 0, layer_id: int = 0
):
    kw = dict(dim=dim, device=device, layer_id=layer_id)
    u0 = make_tilelang_hc_unit(**kw, seed=seed, name="attn_hc")
    u1 = make_tilelang_hc_unit(**kw, seed=seed + 1, name="ffn_hc")
    return u0, u1, make_rmsnorm(dim=dim, device=device, seed=seed + 2)


def ref_mhc_post(x, res, post, comb):
    lead, dim, hc = x.shape[:-1], x.shape[-1], res.shape[-2]
    xf, rf = x.reshape(-1, dim).float(), res.reshape(-1, hc, dim).float()
    pf, cf = post.reshape(-1, hc, 1).float(), comb.reshape(-1, hc, hc).float()
    out = pf * xf.unsqueeze(1) + torch.einsum("tio,tid->tod", cf, rf)
    return out.to(torch.bfloat16).reshape(*lead, hc, dim)


def zigzag_restore_indices(chunk_lengths: list[int], cp_size: int) -> torch.Tensor:
    tot = sum(chunk_lengths)
    res = torch.empty(cp_size * tot, dtype=torch.int32)
    c_off = s_off = 0
    for chk in chunk_lengths:
        pair, padded = chk // 2, chk * cp_size
        for r in range(cp_size):
            dst = r * tot + c_off
            res[s_off + r * pair : s_off + (r + 1) * pair] = torch.arange(
                dst, dst + pair, dtype=torch.int32
            )
            lo, hi = s_off + padded - (r + 1) * pair, s_off + padded - r * pair
            res[lo:hi] = torch.arange(dst + pair, dst + 2 * pair, dtype=torch.int32)
        c_off, s_off = c_off + chk, s_off + padded
    return res


def padding_mask_multi(
    chunk_lengths: list[int], actual_lengths: list[int], cp_size: int
):
    return torch.cat(
        [
            fn(sz, dtype=torch.int32)
            for c, a in zip(chunk_lengths, actual_lengths)
            for fn, sz in ((torch.ones, a), (torch.zeros, c * cp_size - a))
        ]
    )


def make_cp_forward_inputs(
    lengths: list[int], prefixes: list[int], cp_size: int, cp_rank: int, device="cuda"
):
    align = 2 * cp_size
    chunks = [((ln + align - 1) // align) * 2 for ln in lengths]
    tot, p_tot = sum(chunks), cp_size * sum(chunks)
    pad = torch.zeros(p_tot, dtype=torch.int32)
    res = torch.empty(p_tot, dtype=torch.int32)
    shuf, c_off, p_off = [], 0, 0
    for ln, chk in zip(lengths, chunks):
        padded, pair = chk * cp_size, chk // 2
        pad[p_off : p_off + ln] = 1
        for r in range(cp_size):
            a = list(range(r * pair, (r + 1) * pair))
            b = list(range(padded - (r + 1) * pair, padded - r * pair))
            rs = a + b
            for li, pi in enumerate(rs):
                res[p_off + pi] = r * tot + c_off + li
            if r == cp_rank:
                shuf.extend(rs)
        c_off, p_off = c_off + chk, p_off + padded
    return {
        "lengths": i32(lengths, device),
        "chunks": i32(chunks, device),
        "prefixes": i32(prefixes, device),
        "padding": pad.to(device),
        "restore": res.to(device),
        "shuffle": i32(shuf, device),
        "chunk_length": tot,
        "seq_len_full": sum(lengths),
        "cp_size": cp_size,
    }


class CountingWork:
    def __init__(self) -> None:
        self.wait_calls = 0

    def wait(self) -> None:
        self.wait_calls += 1


def make_fake_cp_ctx(cp_size: int, cp_rank: int = 0):
    return SimpleNamespace(cp_size=cp_size, cp_rank=cp_rank)


def raw_byte_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av = a.contiguous().view(torch.uint8).to(torch.int16)
    bv = b.contiguous().view(torch.uint8).to(torch.int16)
    return (av - bv).abs()


def assert_fp8_scale_parity(
    tc,
    fp8_ref,
    fp8_cand,
    scale_ref,
    scale_cand,
    *,
    min_fp8_exact=0.95,
    min_scale_exact=0.99,
    max_fp8_ulp=None,
    max_scale_byte=1,
    label="",
):
    df, ds = raw_byte_diff(fp8_ref, fp8_cand), raw_byte_diff(scale_ref, scale_cand)
    ef = int((df == 0).sum().item()) / max(df.numel(), 1)
    es = int((ds == 0).sum().item()) / max(ds.numel(), 1)
    p = f"{label}: " if label else ""
    for bnd, fn, val, msg in (
        (min_fp8_exact, tc.assertGreaterEqual, ef, f"{p}fp8 exact {ef:.5f}"),
        (min_scale_exact, tc.assertGreaterEqual, es, f"{p}scale exact {es:.5f}"),
        (max_fp8_ulp, tc.assertLessEqual, int(df.max().item()), f"{p}fp8 ulp"),
        (max_scale_byte, tc.assertLessEqual, int(ds.max().item()), f"{p}scale byte"),
    ):
        if bnd is not None and (fn is tc.assertLessEqual or bnd > 0):
            fn(val, bnd, f"{msg} vs {bnd}")


def random_varlen_case(batch_size: int, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    ls = [rng.randrange(0, 48) for _ in range(batch_size)]
    ls[0] = max(ls[0], 1)
    return ls, [rng.randrange(0, 1 << 20) for _ in range(batch_size)]


def make_attn_inputs(**kw):
    defaults = dict(
        is_prefill=False,
        is_s_padded=False,
        is_cuda_graph=False,
        is_target_verify=False,
        is_draft_extend=False,
        input_lengths=None,
        input_lengths_device=None,
        prefix_lengths=None,
        prefix_lengths_device=None,
        sequence_lengths=None,
        sequence_lengths_plus_1_device=None,
        decode_cu_seqlens=None,
        decode_cu_seqlens_device=None,
        decode_cu_seqlens_d=None,
        cu_seqlens=None,
        cu_seqlens_device=None,
        cu_kv_seqlens_device=None,
        context_total_kv_length=0,
        total_tokens=0,
        combo_position_ids=None,
        context_parallel_info=None,
        kv_cache_block_id=None,
        kv_cache_block_id_device=None,
        kv_cache_kernel_block_id=None,
        kv_cache_kernel_block_id_device=None,
        padding_offset=None,
        mtp_indexer_seed_rows=None,
        linear_replay=None,
        prefill_cuda_graph_copy_params=None,
        headwise_config=None,
        dtype=None,
        cache_store_inputs=None,
        cache_store_writer=None,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)
