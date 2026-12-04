"""Declarative startup JIT warmup registry and runners for DSV4 kernels."""

from __future__ import annotations

import itertools
import json
import logging
import os
import time
from datetime import timedelta
from typing import Any, Callable, Optional

import torch

from rtp_llm.ops import RoleType
from rtp_llm.utils.warmup import model_warm_up_enabled

from . import _warmup_triton as _wm_tri
from ._warmup_manifest import (
    _WARMUP_SPECS,
    _generate_dense_gemm_warmup_m_grid,
    _generate_mhc_prenorm_warmup_specs,
    _step_warmup,
    collect_warmup_manifest,
)
from ._warmup_triton import (
    _buckets,
    _collect_dsv4_branch_kernel_configs,
    _cp_padded_tokens_per_rank_bound,
    _swa_kv_local_slice_bytes,
    _warmup_prefill_cp_metadata_kernels,
)

_WKEYS = (
    "branch dense_gemm batched_fp8_einsum mhc_prenorm mhc_head_fused "
    "mega_mhc fp8_mqa_logits swa_slot_dequant cp_metadata"
).split()
_WARMED_KEYS: dict[str, set[tuple]] = {k: set() for k in _WKEYS}
_CP_METADATA_EPOCHS = itertools.count(1)
_CP_METADATA_WARMUP_TIMEOUT_SECONDS = 600
_TL_MSG = ("cannot open source file", "/tmp/tmpxft_", ".ii")


def _dist():
    import torch.distributed as dist

    return dist if dist.is_available() and dist.is_initialized() else None


def _dist_rank() -> int:
    try:
        if (d := _dist()) is not None:
            return int(d.get_rank())
    except Exception:
        pass
    for k in ("WORLD_RANK", "RANK", "LOCAL_RANK"):
        if (v := os.environ.get(k)) is not None and v.lstrip("-").isdigit():
            return int(v)
    return 0


def _dist_barrier() -> None:
    if (d := _dist()) is not None:
        d.barrier()


def _is_cuda_device(d: Any) -> bool:
    return torch.device(d).type == "cuda" and torch.cuda.is_available()


def _sync_cuda(d: Any) -> None:
    if _is_cuda_device(d):
        torch.cuda.synchronize(d)


def _release_cuda_cache(d: Any) -> None:
    if _is_cuda_device(d):
        torch.cuda.empty_cache()


def _assert_not_capturing() -> None:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("DSV4 warmup disallowed during CUDA graph capture")


def _cuda_warmup_dev(device: Any) -> Optional[torch.device]:
    if not model_warm_up_enabled():
        return None
    if not _is_cuda_device(dev := torch.device(device)):
        return None
    _assert_not_capturing()
    return dev


def _get_deep_gemm_num_sms(device: torch.device) -> int:
    try:
        import deep_gemm

        if (n := int(deep_gemm.get_num_sms())) > 0:
            return n
    except Exception:
        pass
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _run_deepgemm_warmup_launches_serialized(label: str, fn: Any) -> None:
    import fcntl

    del label
    c = os.environ.get("DG_JIT_CACHE_DIR") or os.environ.get("DEEP_GEMM_CACHE_DIR")
    try:
        os.makedirs(cd := os.path.expanduser(c or "~/.deep_gemm/cache"), exist_ok=True)
        lp = os.path.join(cd, ".rtp_llm_dsv4_deepgemm_warmup.lock")
    except Exception:
        lp = f"/tmp/rtp_llm_dsv4_deepgemm_warmup_{os.getuid()}.lock"
    with open(lp, "a", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            fn()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _iter_exc(err: BaseException):
    seen, pend = set(), [err]
    while pend:
        if id(c := pend.pop()) not in seen:
            seen.add(id(c))
            yield c
            pend.extend(x for x in (c.__cause__, c.__context__) if x is not None)


def _is_triton_transient(err: BaseException) -> bool:
    ptx = log = False
    for c in _iter_exc(err):
        m = str(c)
        ptx = ptx or ("ptxas" in m and "non-zero exit status" in m)
        if type(c) is FileNotFoundError:
            bn = os.path.basename(str(c.filename or m).strip("'\""))
            log = log or (bn.startswith("tmp") and bn.endswith(".log"))
    return ptx and log


_RETRY_POLICIES: dict[str, tuple[tuple[type[BaseException], ...], Callable, bool]] = {
    "deepgemm": ((RuntimeError,), lambda e: "NVCC compilation failed" in str(e), False),
    "tilelang": (
        (RuntimeError,),
        lambda e: any(all(p in str(x) for p in _TL_MSG) for x in _iter_exc(e)),
        False,
    ),
    "triton": ((Exception,), _is_triton_transient, True),
}


def _set_triton_tmpdir(env: os._Environ) -> None:
    b = (
        (env["TRITON_CACHE_DIR"] if "TRITON_CACHE_DIR" in env else None)
        or (env["DG_JIT_CACHE_DIR"] if "DG_JIT_CACHE_DIR" in env else None)
        or "/tmp"
    )
    sub = ("rtp_llm_dsv4_triton_warmup_tmp", f"rank_{_dist_rank()}")
    for root in (b, "/tmp"):
        try:
            os.makedirs(td := os.path.join(root, *sub), exist_ok=True)
            env["TMPDIR"] = td
            return
        except Exception:
            pass


def _retry_with_policy(
    kind: str, label: str, detail: str, fn: Any, device: Any
) -> None:
    err_t, is_tr, use_tmp = _RETRY_POLICIES[kind]
    env, prev, last = os.environ, os.environ.get("TMPDIR"), None
    if use_tmp:
        _set_triton_tmpdir(env)
    try:
        for a in range(1, 4):
            try:
                return fn()
            except err_t as e:
                if not is_tr(e):
                    raise
                last = e
                if a < 3:
                    logging.warning("[%s] %s retry %d", label, detail, a)
                    _sync_cuda(device)
                    _release_cuda_cache(device)
                    time.sleep(0.2 * a)
        raise last
    finally:
        if use_tmp:
            env.pop("TMPDIR", None) if prev is None else env.__setitem__("TMPDIR", prev)


def _run_cp_metadata_warmup(local_warmup: Callable[[], bool]) -> bool:
    if (d := _dist()) is None or (ws := d.get_world_size()) <= 1:
        return local_warmup()
    ep, r = next(_CP_METADATA_EPOCHS), d.get_rank()
    st, pfx = d.distributed_c10d._get_default_store(), f"rtp_llm/dsv4/cp_metadata/{ep}/"
    err, ok, to = None, False, _CP_METADATA_WARMUP_TIMEOUT_SECONDS
    try:
        ok = local_warmup()
    except Exception as e:
        err = e
    msg = f"{type(err).__name__}: {err}" if err else None
    try:
        st.set(pfx + str(r), json.dumps({"completed": ok, "error": msg}).encode())
        ks = [pfx + str(i) for i in range(ws)]
        st.wait(ks, timedelta(seconds=to))
        outs = [json.loads(st.get(k)) for k in ks]
    except Exception as se:
        raise (err or RuntimeError(f"CP metadata warmup timeout ({to}s)")) from se
    if fails := [f"rank {i}: {o['error']}" for i, o in enumerate(outs) if o["error"]]:
        raise (err or RuntimeError("CP metadata warmup failed: " + "; ".join(fails)))
    if any(o["completed"] != ok for o in outs):
        raise RuntimeError("CP metadata fusion support differs across ranks")
    return ok


@torch.inference_mode()
def warmup_prefill_cp_metadata_jit(
    is_dec, cp_en, cp_sz, max_bs, fp8_kv, kv_sh, device
) -> None:
    if is_dec or not cp_en or int(cp_sz) <= 1 or not model_warm_up_enabled():
        return
    if (dev := _cuda_warmup_dev(device)) is None:
        return
    bs = _buckets(max_bs, 64)
    k = (int(cp_sz), bs, bool(fp8_kv), bool(kv_sh), str(dev))
    if k not in _WARMED_KEYS["cp_metadata"]:
        if _run_cp_metadata_warmup(
            lambda: _warmup_prefill_cp_metadata_kernels(
                bs, cp_sz, fp8_kv, kv_sh, dev, _retry_with_policy
            )
        ):
            _WARMED_KEYS["cp_metadata"].add(k)


def resolve_dense_gemm_warmup_max_m(
    msl, mbs, role, ck=0, mtok=0, spec=False, gen=0, cp_sz=1, cp_en=False
) -> int:
    if str(role).upper().split(".")[-1] != "DECODE":
        if int(ck or 0) > 0:
            return int(ck)
        if int(mtok or 0) > 0:
            return max(int(mtok), 1)
        mm, cp = max(int(msl), 1), max(int(cp_sz or 1), 1)
        return max(_cp_padded_tokens_per_rank_bound(mm, cp), 1) if cp_en else mm
    return max(int(mbs), 1) * (max(int(gen or 0) + 1, 1) if spec else 1)


@torch.inference_mode()
def warmup_compressor_combine_branch_kernels(
    *,
    device,
    v4=None,
    v4_args=None,
    gen_num_per_cycle: int,
    fixed_region_cp_size: int = 1,
    fixed_region_prefill_sliced: bool = False,
) -> None:
    if (dev := _cuda_warmup_dev(device)) is None:
        return
    cfgs = _collect_dsv4_branch_kernel_configs(v4, v4_args)
    gn, cp = int(gen_num_per_cycle), int(fixed_region_cp_size or 1)
    sl = bool(fixed_region_prefill_sliced)
    wk = (cfgs["combine"], cfgs["compressor"], gn, cp, sl, str(dev))
    if wk in _WARMED_KEYS["branch"]:
        return
    _dist_barrier()
    _wm_tri._launch_branch_triton_kernels(cfgs, gn, cp, sl, dev)
    _sync_cuda(dev)
    _dist_barrier()
    _WARMED_KEYS["branch"].add(wk)


def _kind_supported(kind: str, dev: torch.device) -> bool:
    if kind == "mega_mhc":
        from .hc import mega_mhc as _mm

        return _mm._get_mega_mhc() is not None and _mm._is_sm10x_device(dev)
    if kind == "fp8_mqa_logits":
        try:
            from deep_gemm import fp8_mqa_logits
        except ImportError:
            return False
        return fp8_mqa_logits is not None
    return True


def _build_warmup_plan(kind: str, mode: str, shapes: dict, mm: int, dev: torch.device):
    ks = sorted(shapes)
    if mode == "unit":
        return (tuple(ks), str(dev)), {k: (None,) for k in ks}
    sms, imap = _get_deep_gemm_num_sms(dev), {}
    if mode in ("dense", "einsum"):
        gg = _generate_dense_gemm_warmup_m_grid
        for k in ks:
            gt, ng = (str(k[0]), 1) if mode == "dense" else ("fp8_batched", int(k[0]))
            if g := gg(mm, int(k[1]), int(k[2]), gt, sms, num_groups=ng):
                imap[k] = g
        return (mm, tuple(imap.items()), sms, str(dev)), imap
    if mode == "mhc":
        ms = _generate_mhc_prenorm_warmup_specs
        for k in ks:
            if s := ms(max_m=mm, k_value=int(k[1]), num_sms=sms):
                imap[k] = s
        return (mm, "deepgemm", tuple(imap.items()), sms, str(dev)), imap
    from .hc import mega_mhc as _mm

    sk = _mm._stream_key(dev)
    for k in ks:
        if t := _mm.representative_tokens(mm, sms, hidden=int(shapes[k]["dim"])):
            imap[k] = t
    return (mm, tuple(imap.items()), sms, str(dev), int(sk[1])), imap


@torch.inference_mode()
def _run_warmup_entry(kind: str, shapes: dict, device: Any, max_m: int = 0) -> None:
    if not shapes or (dev := _cuda_warmup_dev(device)) is None:
        return
    if not _kind_supported(kind, dev):
        return
    label, mode = _WARMUP_SPECS[kind]
    wkey, item_map = _build_warmup_plan(kind, mode, shapes, int(max_m), dev)
    if not item_map or wkey in _WARMED_KEYS[kind]:
        return

    def _exec() -> None:
        for k, vals in item_map.items():
            for v in vals:
                _step_warmup(kind, k, shapes[k], v, dev, _retry_with_policy)
            _sync_cuda(dev)
            _release_cuda_cache(dev)

    rank, t0 = _dist_rank(), time.time()
    _run_deepgemm_warmup_launches_serialized(label, _exec)
    if rank == 0:
        logging.info("[%s] JIT warmup done in %.2fs", label, time.time() - t0)
    _WARMED_KEYS[kind].add(wkey)


@torch.inference_mode()
def warmup_dsv4_fp8_swa_slot_dequant_jit(
    kv_cache, cp_size, device, max_batch_size=1
) -> None:
    if kv_cache is None or int(cp_size) <= 1:
        return
    if (dev := _cuda_warmup_dev(device)) is None:
        return
    if (lb := _swa_kv_local_slice_bytes(kv_cache)) > 0:
        _wm_tri._warmup_swa_slot_dequant(
            lb,
            int(cp_size),
            dev,
            max_batch_size,
            _WARMED_KEYS["swa_slot_dequant"],
            _retry_with_policy,
        )


_WARMUP_STEPS = (
    ("m", "dense_gemm", True),
    ("v4", "batched_fp8_einsum", True),
    ("v4", "mhc_prenorm", True),
    ("v4", "mhc_head_fused", False),
    ("v4", "mega_mhc", True),
    ("v4", "fp8_mqa_logits", False),
)


def _resolve_model_warmup_cfg(model: Any, va: Any) -> tuple:
    from .chunk_env import chunked_moe_enabled, moe_chunk_tokens_from_env

    pc, is_dec = model.parallelism_config, model._is_decode_role
    cc = None if pc is None else pc.prefill_cp_config
    tp = 1 if pc is None else int(pc.tp_size)
    kv_sh = False if cc is None else bool(cc.kv_cache_sharded)
    cp_on = cc is not None and bool(cc.is_enabled())
    f_cp, f_sl = (max(tp, 1), max(tp, 1) > 1) if (kv_sh and not is_dec) else (1, False)
    if kv_sh and is_dec and cc is not None and bool(cc.is_prefill_enabled()):
        f_cp = max(int(cc.prefill_cp_size), 1)
    cp_size = tp if cp_on else 1
    m_cb, m_gb = model._max_context_batch_size, model._max_generate_batch_size
    max_bs = max(int(m_cb), int(m_gb), 1)
    c_on = not is_dec and chunked_moe_enabled()
    csz = max(int(moe_chunk_tokens_from_env()), 0) if c_on else 0
    rt = RoleType.DECODE if is_dec else RoleType.PREFILL
    a_mm = (
        int(va.max_seq_len),
        int(va.max_batch_size),
        rt,
        csz,
        int(va.max_tokens_per_rank),
    )
    b_mm = (model._is_speculative, model._gen_num_per_cycle, cp_size, cp_on)
    mm = resolve_dense_gemm_warmup_max_m(*a_mm, *b_mm)
    return is_dec, cp_on, kv_sh, f_cp, f_sl, cp_size, max_bs, mm


def warmup_dsv4_model_jit(model: Any, device_str: str) -> None:
    """Run all DSV4 TileLang, Triton, FlashMLA, MegaMoE, and DeepGEMM prewarms."""
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import (
        mega_gate as mg,
    )
    from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd

    from . import tilelang_kernels  # noqa: F401

    v4, va, dev = model.v4, model._v4_args, torch.device(device_str)
    a0 = v4.layers[0].attn
    hs, ds, ws = int(a0.n_heads), int(a0.head_dim), int(a0.window_size)
    z, fl, ar, t = _wm_tri._z, _wm_tri._fl, _wm_tri._ar, _wm_tri._t
    bf, f32, i64 = _wm_tri._BF, _wm_tri._F32, _wm_tri._I64
    idx_s, n_fl = fl(dev, (2, 1, ws), -1), min(_dist_rank() + 1, 5, ws)
    idx_s[0, 0, :n_fl], idx_s[1, 0, :5] = ar(dev, n_fl), ar(dev, 5)
    qs, kvs = z(dev, 2, hs, ds, dt=bf), z(dev, 5, 1, ds, dt=bf)
    sc, tl_t = float(a0.softmax_scale), t(dev, [n_fl, 5])
    flash_mla_sparse_fwd(qs, kvs, idx_s, sc, attn_sink=a0.attn_sink, topk_length=tl_t)
    if (moe0 := v4.layers[0].ffn).strategy_name in ("mega_moe", "mega_moe_se"):
        ex = moe0.fused_moe.fused_experts
        _dist_barrier()
        c = ex.cfg
        na, st = int(c.n_activated_experts), int(c.local_expert_start)
        en = max(int(c.local_expert_end), st + 1)
        wm = z(dev, 1, na, dt=f32)
        xm = ((ar(dev, na, dt=i64) % (en - st)) + st).unsqueeze(0).contiguous()
        wm[:, 0] = 1.0
        ex(z(dev, 1, int(c.dim), dt=bf), wm, xm)
        torch.cuda.synchronize()
        _dist_barrier()
    is_dec, cp_on, kv_sh, f_cp, f_sl, cp_size, max_bs, mm = _resolve_model_warmup_cfg(
        model, va
    )
    bkw = {"v4": v4, "v4_args": va, "device": dev}
    bkw |= {"gen_num_per_cycle": model._gen_num_per_cycle}
    bkw |= {"fixed_region_cp_size": f_cp, "fixed_region_prefill_sliced": f_sl}
    warmup_compressor_combine_branch_kernels(**bkw)
    fp8_kv = model.fp8_kv_cache
    warmup_prefill_cp_metadata_jit(is_dec, cp_on, cp_size, max_bs, fp8_kv, kv_sh, dev)
    m_mf = collect_warmup_manifest(model, ("dense_gemm",))
    v4_ks = tuple(k for s, k, _ in _WARMUP_STEPS if s == "v4")
    v4_mf = collect_warmup_manifest(v4, v4_ks)
    src_d = {"m": m_mf, "v4": v4_mf}
    for src_k, k, um in _WARMUP_STEPS:
        _run_warmup_entry(k, src_d[src_k][k], dev, mm if um else 0)
    if fp8_kv and not is_dec and cp_on and cp_size > 1 and kv_sh:
        warmup_dsv4_fp8_swa_slot_dequant_jit(model.kv_cache, cp_size, dev, max_bs)
    if model_warm_up_enabled() and _is_cuda_device(dev):
        _assert_not_capturing()
        if specs := mg.collect_mega_gate_specs_from_model(model):
            mg.warmup_bf16_mega_gate_specs(specs, max_tokens=int(mm), device=dev)
    torch.cuda.synchronize()
