"""Shared test builders, pools, stubs, and parity helpers for DSv4 FP8 UTs."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import patch

import torch
import triton
import triton.language as tl

TOKENS_PER_STATE_BLOCK = 256
SWA_FP8_ENTRY_BYTES = KV_ENTRY_BYTES = 584
KV_HEAD_DIM, INDEXER_HEAD_DIM, INDEXER_ENTRY_BYTES = 512, 128, 132
FP8_E4M3_MAX, TOPK_WORKSPACE_BYTES = 448.0, 1024 * 1024


def default_device(device: Optional[torch.device] = None) -> torch.device:
    return device or torch.device("cuda" if torch.cuda.is_available() else "cpu")


def t32(vals: Any, dev: Any = "cuda") -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int32, device=dev)


def t64(vals: Any, dev: Any = "cuda") -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int64, device=dev)


def eq(a: torch.Tensor, b: torch.Tensor, msg: str = "") -> None:
    assert torch.equal(a, b), msg or f"tensor mismatch: {a.shape} vs {b.shape}"


_RTP_OP_GETTERS: dict[str, Callable[[Any], Any]] = {
    "cp_gather_indexer_k_quant_cache": lambda m: m.cp_gather_indexer_k_quant_cache,
    "cublas_gemm_bf16_bf16_fp32": lambda m: m.cublas_gemm_bf16_bf16_fp32,
    "dsv4_persistent_topk": lambda m: m.dsv4_persistent_topk,
    "dsv4_top_k_per_row_prefill": lambda m: m.dsv4_top_k_per_row_prefill,
    "fast_topk_v2_variable": lambda m: m.fast_topk_v2_variable,
    "indexer_k_quant_and_cache": lambda m: m.indexer_k_quant_and_cache,
    "topk_v3": lambda m: m.topk_v3,
}


def has_rtp_op(name: str) -> bool:
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    if name not in _RTP_OP_GETTERS:
        raise KeyError(f"Unknown rtp_llm_ops symbol: {name}")
    getter = _RTP_OP_GETTERS[name]
    try:
        getter(rtp_llm_ops)
        return True
    except AttributeError:
        return False


def load_fp8_submodule(module_name: str, rel_path: str) -> types.ModuleType:
    target = Path(__file__).resolve().parent.parent / rel_path
    spec = importlib.util.spec_from_file_location(module_name, target)
    assert spec and spec.loader, f"cannot load {target}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def triton_cache_size(kernel_fn: Any) -> int:
    return sum(len(kc) for kc, *_ in kernel_fn.device_caches.values())


def make_block_table(
    n_reqs: int, bpr: int, dev: Any, *, dtype: Any = torch.int64, start: int = 1
) -> torch.Tensor:
    ar = torch.arange(start, start + n_reqs * bpr, dtype=dtype, device=dev)
    return ar.view(n_reqs, -1)


def flat_positions(prefixes: list[int], inputs: list[int], dev: Any):
    ar, fl = torch.arange, torch.full
    pos = torch.cat(
        [ar(p, p + n, dtype=torch.int64, device=dev) for n, p in zip(inputs, prefixes)]
    )
    req = torch.cat(
        [fl((n,), b, dtype=torch.int32, device=dev) for b, n in enumerate(inputs)]
    )
    cu = torch.zeros(len(inputs) + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(t32(inputs, dev), dim=0)
    return pos, req, cu


def build_varlen_inputs(prefixes: list[int], inputs: list[int], dev: Any):
    pos, req, cu = flat_positions(prefixes, inputs, dev)
    return {
        "cu_seqlens": cu,
        "input_lengths": t32(inputs, dev),
        "prefix_lengths": t32(prefixes, dev),
        "position_ids": pos,
        "req_id_per_token": req,
    }


def build_test_compressor(
    *, dim: int, head_dim: int, rope_head_dim: int, compress_ratio: int, **kw: Any
) -> Any:
    from rtp_llm.models_py.modules.dsv4.cp import _CP_ROLE_INDEXER, _CP_ROLE_MAIN
    from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8

    dev = kw["device"] if "device" in kw else torch.device("cuda")
    seed = kw["seed"] if "seed" in kw else None
    dt = kw["weights_dtype"] if "weights_dtype" in kw else torch.bfloat16
    coff = 1 + (compress_ratio == 4)
    gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    rn = lambda sh, s: torch.randn(*sh, dtype=dt, generator=gen).mul_(s).to(dev)
    chd = coff * head_dim
    ape = (
        torch.zeros(compress_ratio, chd, dtype=torch.float32, device=dev)
        if ("zero_ape" in kw and kw["zero_ape"])
        else rn((compress_ratio, chd), 0.1)
    )
    ws = {
        "ape": ape,
        "wkv": rn((chd, dim), 0.05),
        "wgate": rn((chd, dim), 0.05),
        "norm": torch.ones(head_dim, dtype=torch.bfloat16, device=dev),
    }
    role = _CP_ROLE_INDEXER if head_dim == INDEXER_HEAD_DIM else _CP_ROLE_MAIN
    cmp = CompressorFP8(
        dim=dim,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        max_batch_size=kw["max_batch_size"] if "max_batch_size" in kw else 1,
        cp_role=role,
        norm_eps=1e-6,
        compressor_weights=ws,
    ).to(dev)
    if cmp._wkv_wgate_fused is not None and cmp._wkv_wgate_fused.device != dev:
        cmp._wkv_wgate_fused = cmp._wkv_wgate_fused.to(dev)
    if cmp.ape.device != dev:
        cmp.ape = torch.nn.Parameter(cmp.ape.data.to(dev), requires_grad=False)
    if rope_head_dim > 0:
        ms = kw["max_seq_len"] if "max_seq_len" in kw else 8192
        cmp.init_rope_cache(
            torch.ones(ms, rope_head_dim // 2, dtype=torch.complex64, device=dev)
        )
    return cmp


def bind_compressor_pools(
    cmp: Any,
    *,
    bsz: int = 1,
    head_dim: int,
    coff: int,
    compress_ratio: int,
    max_seq_total: int,
    device: torch.device,
):
    seb = TOKENS_PER_STATE_BLOCK
    sb = max(2 if bsz == 1 else 1, (max_seq_total + seb - 1) // seb)
    sv = torch.zeros(
        (1 + bsz * sb) * seb, 2 * coff * head_dim, dtype=torch.float32, device=device
    )
    sbt = make_block_table(bsz, sb, device, dtype=torch.int32)
    keb = seb // compress_ratio
    kb = max(
        1, ((max_seq_total + compress_ratio - 1) // compress_ratio + keb - 1) // keb
    )
    eb = INDEXER_ENTRY_BYTES if head_dim == INDEXER_HEAD_DIM else KV_ENTRY_BYTES
    kp = torch.zeros(1 + bsz * kb, keb, eb, dtype=torch.uint8, device=device)
    cmp.set_pool_context(
        kv_pool_view=kp,
        kv_block_table=make_block_table(bsz, kb, device, dtype=torch.int32),
        kv_eb=keb,
        state_pool_view=sv,
        state_block_table=sbt,
        state_eb=seb,
        state_tokens_per_block=seb,
        kv_tokens_per_block=keb * compress_ratio,
    )
    return sv, kp, sbt


def make_compressor_with_pools(
    *,
    dim: int = 128,
    head_dim: int = KV_HEAD_DIM,
    rope_head_dim: int = 64,
    compress_ratio: int = 4,
    max_seq_total: int = 32,
    bsz: int = 1,
    max_batch_size: Optional[int] = None,
    device: Any = None,
    seed: int = 0,
    **kw: Any,
):
    dev = default_device(device)
    c = build_test_compressor(
        dim=dim,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        max_batch_size=bsz if max_batch_size is None else max_batch_size,
        device=dev,
        seed=seed,
        **kw,
    )
    sv, kp, sbt = bind_compressor_pools(
        c,
        bsz=bsz,
        head_dim=head_dim,
        coff=1 + (compress_ratio == 4),
        compress_ratio=compress_ratio,
        max_seq_total=max_seq_total,
        device=dev,
    )
    return c, sv, kp, sbt


class CountingDeepGemm:
    def __init__(self, inner: Any) -> None:
        self._inner, self.__version__ = inner, inner.__version__
        self.calls = {"fp8_paged_mqa_logits": 0, "fp8_mqa_logits": 0}

    def get_paged_mqa_logits_metadata(self, *a: Any, **kw: Any) -> Any:
        return self._inner.get_paged_mqa_logits_metadata(*a, **kw)

    def fp8_paged_mqa_logits(self, *a: Any, **kw: Any) -> Any:
        self.calls["fp8_paged_mqa_logits"] += 1
        return self._inner.fp8_paged_mqa_logits(*a, **kw)

    def fp8_mqa_logits(self, *a: Any, **kw: Any) -> Any:
        self.calls["fp8_mqa_logits"] += 1
        return self._inner.fp8_mqa_logits(*a, **kw)


@contextlib.contextmanager
def count_indexer_dispatch(_mode: str = "all"):
    from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as sc_mod
    from rtp_llm.models_py.triton_kernels import legacy_fp8_indexer_score as leg_mod

    fb, dg = {"paged": 0, "mqa": 0}, sc_mod._deep_gemm
    ctr = CountingDeepGemm(dg if dg is not None else SimpleNamespace(__version__=""))
    op_p, op_m = leg_mod.legacy_fp8_paged_mqa_logits, leg_mod.legacy_fp8_mqa_logits
    _wp = lambda *a, **kw: fb.__setitem__("paged", fb["paged"] + 1) or op_p(*a, **kw)
    _wm = lambda *a, **kw: fb.__setitem__("mqa", fb["mqa"] + 1) or op_m(*a, **kw)
    with (
        patch.object(sc_mod, "_deep_gemm", ctr if dg is not None else None),
        patch.object(leg_mod, "legacy_fp8_paged_mqa_logits", _wp),
        patch.object(leg_mod, "legacy_fp8_mqa_logits", _wm),
    ):
        yield ctr, fb


def assert_indexer_dispatch(
    ctr: CountingDeepGemm,
    fb: dict[str, int],
    *,
    mode: str,
    expected_calls: int = 1,
    block_size: Optional[int] = None,
) -> None:
    from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as sc_mod

    dev = torch.cuda.current_device()
    dg_on = (
        sc_mod.supports_paged_mqa_logits(dev, block_size)
        if mode == "paged"
        else sc_mod.supports_mqa_logits(dev)
    )
    k_dg = "fp8_paged_mqa_logits" if mode == "paged" else "fp8_mqa_logits"
    got, other = (ctr.calls[k_dg], fb[mode]) if dg_on else (fb[mode], ctr.calls[k_dg])
    assert (
        got == expected_calls and other == 0
    ), f"{mode}: {got}/{other} != {expected_calls}"


def make_topk_inputs(
    n_rows: int, max_t: int, *, seed: int = 0, lengths_mode: str = "full"
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ri = lambda lo, hi: torch.randint(
        lo, hi, (n_rows,), dtype=torch.int32, device="cuda", generator=g
    )
    fl = lambda v: torch.full((n_rows,), v, dtype=torch.int32, device="cuda")
    lens = {
        "full": lambda: fl(max_t),
        "half": lambda: fl(max_t // 2),
        "varied": lambda: ri(1, max_t + 1),
        "small": lambda: ri(1, max(2, max_t // 8)),
        "all_zero": lambda: fl(0),
    }[lengths_mode]()
    return torch.randn(n_rows, max_t, device="cuda", generator=g), lens


def assert_topk_equiv(
    out: torch.Tensor,
    logits: torch.Tensor,
    lengths: torch.Tensor,
    k: int,
    *,
    tag: str,
    allow_ties: bool = False,
) -> None:
    oh = out.cpu()
    for r, sl in enumerate(lengths.cpu().tolist()):
        keep = min(k, sl)
        assert (oh[r, keep:] == -1).all(), f"{tag}: row {r} pad not -1"
        v = oh[r, :keep].tolist()
        assert -1 not in v and len(set(v)) == len(v), f"{tag}: row {r} dup/inv"
        if keep == 0:
            continue
        if allow_ties:
            vt = t64(v, logits.device)
            assert ((vt >= 0) & (vt < sl)).all()
            eq(
                logits[r, vt].sort().values,
                logits[r, :sl].topk(keep, sorted=False).values.sort().values,
                tag,
            )
        else:
            assert set(v) == set(
                logits[r, :sl].topk(keep, dim=-1)[1].tolist()
            ), f"{tag}: row {r}"


def bench_cuda_ms(
    fn: Callable[..., Any], *a: Any, warmup: int = 50, iters: int = 500
) -> float:
    for _ in range(warmup):
        fn(*a)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn(*a)
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / iters


def alloc_hca_kv_cache(num_blocks: int, block_size: int, device: torch.device):
    st = ((block_size * 584 + 575) // 576) * 576
    flat = torch.zeros((num_blocks, st), dtype=torch.uint8, device=device)
    return flat.as_strided((num_blocks, block_size, 576), (st, 576, 1)), flat


class StubKvCache:
    def __init__(self, tpb: Any = 256, *, tags: Any = None) -> None:
        self._tpb, self.group_tags = tpb, list(tags or [])

    def get_seq_size_per_block(self, t: str) -> int:
        if type(self._tpb) is dict:
            return int(self._tpb[t]) if t in self._tpb else 256
        return int(self._tpb)

    def get_kernel_seq_size_per_block(self, t: str) -> int:
        return self.get_seq_size_per_block(t)


def make_bare_attn(
    layer_id: int = 0,
    compress_ratio: int = 0,
    window_size: int = 8,
    head_dim: int = 512,
    *,
    dim: int = 0,
    _cp_ctx: Any = None,
    _kv_cache: Any = None,
    _block_tables_by_type: Any = None,
    **hooks: Any,
) -> Any:
    from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8

    lay = AttentionFP8.__new__(AttentionFP8)
    torch.nn.Module.__init__(lay)
    lay.layer_id, lay.compress_ratio = layer_id, compress_ratio
    lay.window_size, lay.head_dim, lay.dim = window_size, head_dim, dim
    lay.q_lora_rank, lay.n_heads, lay.n_groups = 0, 1, 1
    lay.rope_head_dim, lay.rd, lay.eps, lay.tp_size = 0, 0, 1e-6, 1
    lay.softmax_scale, lay.attn_sink = 1.0, None
    lay.allow_fused_qkv, lay.allow_ws_reuse, lay.allow_cp_coalesce = True, False, False
    lay._cp_ctx, lay._kv_cache = _cp_ctx, _kv_cache
    lay._block_tables_by_type, lay._prefill_meta_shared = _block_tables_by_type, None
    lay._pool_spec, lay.freqs_cis = MappingProxyType({}), None
    lay.compressor = lay.indexer = lay.wq_a = lay.wq_b = lay.wkv = None
    lay.q_norm = lay.kv_norm = None
    if "_swa_cp_byte_sliced" in hooks and hooks["_swa_cp_byte_sliced"] is not None:
        lay._swa_cp_byte_sliced = hooks["_swa_cp_byte_sliced"]
    if (
        "_should_async_workspace_reads_for_prefill" in hooks
        and hooks["_should_async_workspace_reads_for_prefill"] is not None
    ):
        lay._should_async_workspace_reads_for_prefill = hooks[
            "_should_async_workspace_reads_for_prefill"
        ]
    if (
        "_pool_entries_per_block" in hooks
        and hooks["_pool_entries_per_block"] is not None
    ):
        lay._pool_entries_per_block = hooks["_pool_entries_per_block"]
    if (
        "_swa_entries_per_block" in hooks
        and hooks["_swa_entries_per_block"] is not None
    ):
        lay._swa_entries_per_block = hooks["_swa_entries_per_block"]
    if "_pool_raw_u8" in hooks and hooks["_pool_raw_u8"] is not None:
        lay._pool_raw_u8 = hooks["_pool_raw_u8"]
    if "_pool_view_3d_fp8" in hooks and hooks["_pool_view_3d_fp8"] is not None:
        lay._pool_view_3d_fp8 = hooks["_pool_view_3d_fp8"]
    return lay


def make_prefill_meta(
    sl: int, slf: int, dev: Any, *, cp_ctx: Any = None, **kw: Any
) -> Any:
    from rtp_llm.models_py.modules.dsv4.fp8.attention import PrefillMeta

    p: dict[str, Any] = {
        "seqlen": sl,
        "seqlen_full": slf,
        "rd": kw.pop("rd", 0),
        "device": dev,
        "cp_ctx": cp_ctx,
        "cp_on": kw.pop("cp_on", cp_ctx is not None),
        "sp_int": kw.pop("sp_int", 0),
        "any_cont": kw.pop("any_cont", False),
        "freqs_cis": kw.pop("freqs_cis", torch.zeros(sl, 2, device=dev)),
        "topk_idxs": kw.pop(
            "topk_idxs", torch.zeros(sl, 0, dtype=torch.int32, device=dev)
        ),
        "row_seqlens_full": kw.pop("row_seqlens_full", t64([slf], dev)),
    }
    p.update(kw)
    return PrefillMeta(**p)


def make_prefill_qkv(
    sl: int, hd: int = 512, *, dev: Any = "cpu", kv_full: Optional[torch.Tensor] = None
) -> Any:
    from rtp_llm.models_py.modules.dsv4.fp8.attention import PrefillQKV

    kv_t = (
        kv_full.clone()
        if kv_full is not None
        else torch.zeros(sl, hd, dtype=torch.bfloat16, device=dev)
    )
    return PrefillQKV(
        qr=torch.zeros(sl, hd, dtype=torch.bfloat16, device=dev),
        q=torch.zeros(sl, 1, hd, dtype=torch.bfloat16, device=dev),
        kv_full=kv_t,
    )


@triton.jit
def _idx_ptrs(
    cp, sl, cbs: tl.constexpr, csb: tl.constexpr, ncb: tl.constexpr, D: tl.constexpr
):
    bi, bo = sl // cbs, sl % cbs
    if bi < 0 or bi >= ncb:
        tl.inline_asm_elementwise(
            "trap; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    bb = cp + bi * csb
    return (bb + bo * D + tl.arange(0, D)).to(tl.pointer_type(tl.uint8)), (
        bb + cbs * D + bo * 4
    ).to(tl.pointer_type(tl.float32))


@triton.jit(do_not_specialize=["T"])
def _idx_q_k(
    kp,
    sp,
    cp,
    T,
    D: tl.constexpr,
    cbs: tl.constexpr,
    csb: tl.constexpr,
    ncb: tl.constexpr,
    fmax: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= T:
        return
    sl = tl.load(sp + pid).to(tl.int64)
    if sl < 0:
        return
    kd, sd = _idx_ptrs(cp, sl, cbs, csb, ncb, D)
    kv = tl.load(kp + pid * D + tl.arange(0, D)).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(kv), axis=0) / fmax, 1e-12)
    tl.store(kd, (kv / sc).to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    tl.store(sd, sc)


@triton.jit(do_not_specialize=["T"])
def _idx_dq_k(
    cp,
    sp,
    op,
    T,
    D: tl.constexpr,
    cbs: tl.constexpr,
    csb: tl.constexpr,
    ncb: tl.constexpr,
    DT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= T:
        return
    out_p, sl = op + pid * D + tl.arange(0, D), tl.load(sp + pid).to(tl.int64)
    if sl < 0:
        tl.store(out_p, tl.zeros([D], dtype=tl.float32).to(DT))
        return
    ks, ss = _idx_ptrs(cp, sl, cbs, csb, ncb, D)
    tl.store(
        out_p,
        (tl.load(ks).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(ss)).to(
            DT
        ),
    )


def _prep_idx_slots(kc: torch.Tensor, sm: torch.Tensor):
    assert (
        kc.dim() == 3
        and kc.dtype == torch.uint8
        and kc.shape[-1] == INDEXER_ENTRY_BYTES
        and sm.dim() == 1
    )
    s = (sm if sm.dtype == torch.int64 else sm.to(torch.int64)).contiguous()
    cbs = int(kc.shape[1])
    return s, s.shape[0], cbs, cbs * INDEXER_ENTRY_BYTES


def quantize_indexer_k(
    k_bf16: torch.Tensor, slot_mapping: torch.Tensor, kv_cache_packed: torch.Tensor
) -> None:
    from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

    D = INDEXER_HEAD_DIM
    assert (
        k_bf16.dim() == 2
        and k_bf16.shape[1] == D
        and k_bf16.dtype == torch.bfloat16
        and k_bf16.is_contiguous()
    )
    sm, T, cbs, sb = _prep_idx_slots(kv_cache_packed, slot_mapping)
    assert T == k_bf16.shape[0]
    if T > 0:
        cfg = (T, D, cbs, sb, int(kv_cache_packed.shape[0]), FP8_E4M3_MAX)
        fast_launch(_idx_q_k, (T,), k_bf16, sm, kv_cache_packed, *cfg, num_warps=4)


def dequantize_indexer_k(
    kv_cache_packed: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

    sm, T, cbs, sb = _prep_idx_slots(kv_cache_packed, slot_mapping)
    if out is None:
        out = torch.empty(
            T, INDEXER_HEAD_DIM, dtype=out_dtype, device=kv_cache_packed.device
        )
    else:
        assert out.shape == (T, INDEXER_HEAD_DIM) and out.dtype == out_dtype
    if T > 0:
        dt = {
            torch.float32: tl.float32,
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
        }[out_dtype]
        cfg = (T, INDEXER_HEAD_DIM, cbs, sb, int(kv_cache_packed.shape[0]), dt)
        fast_launch(_idx_dq_k, (T,), kv_cache_packed, sm, out, *cfg, num_warps=4)
    return out
