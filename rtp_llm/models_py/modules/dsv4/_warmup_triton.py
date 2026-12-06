"""Triton kernel warmup helpers for DSV4 CP metadata, branch compression, and SWA."""

from __future__ import annotations

import itertools
from functools import partial
from typing import Any

import torch

from .kv_cache_utils import SWA_KV

_I32, _I64, _F32 = torch.int32, torch.int64, torch.float32
_BF, _U8, _FP8 = torch.bfloat16, torch.uint8, torch.float8_e4m3fn


def _mk(fn, d, *s, dt=_I32):
    return fn(s, dtype=dt, device=d)


def _t(d, v, dt=_I32):
    return torch.tensor(v, dtype=dt, device=d)


def _ar(d, *a, dt=_I32):
    return torch.arange(*a, dtype=dt, device=d)


def _fl(d, s, v, dt=_I32):
    return torch.full(s, v, dtype=dt, device=d)


_z, _o = partial(_mk, torch.zeros), partial(_mk, torch.ones)
_e = partial(_mk, torch.empty, dt=_BF)


def _ts(x: Any, dt: Any = None, sh: Any = None) -> bool:
    if not torch.is_tensor(x) or (dt is not None and x.dtype != dt):
        return False
    return sh is None or tuple(x.shape) == sh


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _cp_padded_tokens_per_rank_bound(max_seq_len: int, cp_size: int) -> int:
    cp, ms = max(int(cp_size), 1), max(int(max_seq_len), 0)
    return ms if (cp <= 1 or ms == 0) else (((ms + cp * 2 - 1) // (cp * 2)) * 2)


def _buckets(max_b: int, cap: int) -> tuple[int, ...]:
    b = min(max(int(max_b), 1), int(cap))
    return tuple(1 << i for i in range((b - 1).bit_length() + 1))


def _state_ring_entries_warmup_values(
    cr: int, ov: bool, gen: int, cp: int, ps: bool
) -> tuple[int, ...]:
    me = max((((1 + int(bool(ov))) * int(cr)) + int(gen) + 1) & ~1, 1)
    cp = max(int(cp or 1), 1)
    cap = _cdiv(me, cp) * cp
    v0 = me if cp <= 1 else (max(cap // cp, 1) if ps else cap)
    return tuple(sorted({v for v in ([v0, cap] if cp > 1 and ps else [v0]) if v > 0}))


def _chk(ok: bool, name: str) -> None:
    if not ok:
        raise RuntimeError(f"CP {name} warmup failed")


def _warmup_prefill_cp_metadata_kernels(
    bt, cp_sz, fp8_kv, kv_sh, dev, retry: Any
) -> bool:
    from . import _cp_metadata_triton as cpm
    from .cp import cp_padded_local_kv_len
    from .fp8 import _fused_compressor_meta_triton as fcm
    from .fp8 import _indexer_cp_gather_triton as icg
    from .fp8 import _indexer_quant_triton as iqt

    if not cpm.cp_metadata_fusion_supported():
        return False
    fm, pm = cpm.try_build_cp_forward_metadata, cpm.try_build_cp_full_prefill_positions
    rm, gm = cpm.try_build_cp_restore_indices, icg.try_gather_indexer_k_to_padded
    for b in bt:
        ls, tot = _fl(dev, (b,), 2, _I64), 2 * b
        pf, ch = _z(dev, b, dt=_I64), _fl(dev, (b,), 2)
        pad = _z(dev, b, 2 * cp_sz)
        pad[:, :2] = 1
        pad, sh = pad.flatten(), _t(dev, [0, 2 * cp_sz - 1] * b)
        ic = _z(dev, 2, 4, iqt.INDEXER_ENTRY_BYTES, dt=_U8)
        it, al = _o(dev, b, 1), _o(dev, b, dt=_I64)
        iq, is_ = _e(dev, tot, iqt.INDEXER_HEAD_DIM, dt=_FP8), _e(dev, tot, 4, dt=_U8)
        arp, l32, p32 = _ar(dev, pad.numel()), ls.to(_I32), pf.to(_I32)
        lkv = cp_padded_local_kv_len(2, cp_sz, 4) * b
        fkw = {"cp_size": cp_sz, "cp_rank": 0, "chunk_length": tot, "seq_len_full": tot}
        rkw = {"cp_size": cp_sz, "owner_block_size": 4, "total_tokens": tot}
        rkw["total_local_kv"] = lkv

        def _launch() -> None:
            _chk(fm(l32, ch, p32, pad, arp, sh, **fkw) is not None, "forward metadata")
            if b > 1:
                _chk(pm(ls, pf, total_tokens=tot) is not None, "positions")
            if kv_sh:
                _chk(rm(ls, **rkw) is not None, "restore metadata")
                if fp8_kv:
                    _chk(
                        gm(ic, it, ls, al, iq, is_, total_actual_tokens=b),
                        "indexer gather",
                    )

        retry("triton", "DSV4 CPMetadata", f"b={b}", _launch, dev)
    if fp8_kv:
        pos, req, tbl = _ar(dev, 2, dt=_I64), _z(dev, 2, dt=_I64), _o(dev, 1, 2)
        cs = cp_sz if kv_sh else 1
        kw = {"kv_tokens_per_block": 4, "cp_size": cs, "cp_rank": 0}
        kw["kv_owner_tokens_per_block"] = 4
        sm = fcm.fused_compressor_slot_mapping
        for sdt, cdt in itertools.product((_I32, _I64), repeat=2):
            a = (pos, req, tbl, 4, tbl, 1, 4, _z(dev, 1, dt=sdt), _t(dev, [0, 2], cdt))
            retry(
                "triton",
                "DSV4 CPCompMeta",
                f"{sdt}/{cdt}",
                partial(sm, *a, 4, 2, **kw),
                dev,
            )
    torch.cuda.synchronize(dev)
    return True


def _pos_ints(vs: Any) -> list[int]:
    return [int(v) for v in (vs or ()) if type(v) in (int, float) and v > 0]


def _collect_dsv4_branch_kernel_configs(v4: Any, v4_args: Any) -> dict:
    ratios = _pos_ints(v4_args.compress_ratios if v4_args is not None else ())
    ls = (v4.layers or ()) if v4 is not None else ()
    if not ratios and ls:
        ratios = _pos_ints(ly.attn.compress_ratio for ly in ls if ly.attn is not None)
    a0 = ls[0].attn if ls else None
    w0 = (v4_args.window_size if v4_args is not None else 0) or (
        a0.window_size if a0 is not None else 1
    )
    r0 = v4_args.rope_head_dim if v4_args is not None else 0
    r1 = a0.rope_head_dim if a0 is not None else 64
    win, rhd = int(w0 or 1), int(r0 or r1 or 64)
    tk = int((v4_args.index_topk if v4_args is not None else 0) or 0)
    comb, comp = {(win, 1, 0)}, set()
    for r in sorted(set(ratios)):
        comb.add((win, r, tk))
        comp.add((512, rhd, r, r == 4))
        if r == 4:
            comp.add((128, rhd, r, True))
    return {"combine": tuple(sorted(comb)), "compressor": tuple(sorted(comp))}


def _warmup_fused_kv_compress_norm_rope_insert(
    hd, rhd, cr, ov, dev, gen, cp, sl
) -> None:
    from .fp8 import _compressor_consts as cc
    from .fp8 import _compressor_vllm_triton as cvt

    assert gen >= 0
    hd, rhd, cr = int(hd), int(rhd), int(cr)
    coff, nt = 1 + int(bool(ov)), 32
    pos = _ar(dev, nt, dt=_I64) * cr + (cr - 1)
    mp = int(pos[-1].item()) if nt else 0
    n_raw, rw, sbs = max(mp + 1, coff * cr), coff * hd, cc.DSV4_KERNEL_TOKENS_PER_BLOCK
    fused = _z(dev, n_raw, 2 * rw, dt=_F32)
    eb = cc.KV_ENTRY_BYTES if hd == 512 else cc.INDEXER_ENTRY_BYTES
    kw = {"token_to_req_indices": _z(dev, nt), "positions": pos, "rms_norm_eps": 1e-6}
    kw |= {
        "slot_mapping": _ar(dev, nt, dt=_I64),
        "rms_norm_weight": _o(dev, hd, dt=_BF),
    }
    kw |= {"cos_sin_cache": _z(dev, mp + 1, rhd, dt=_F32)}
    kw |= {
        "kv_cache": _z(dev, 1, 64, eb, dt=_U8),
        "kv_slot_mapping": _z(dev, nt, dt=_I64),
    }
    kw |= {"kv_raw": fused[:, :rw], "score_raw": fused[:, rw:]}
    kw |= {"ape": _z(dev, cr, rw, dt=_F32), "seq_start": 0, "disable_raw_path": False}
    kw |= {"head_dim": hd, "rope_head_dim": rhd, "compress_ratio": cr}
    kw |= {"overlap": bool(ov), "state_tokens_per_block": sbs}
    cu_req = _t(dev, [0, n_raw], _I64)
    for ring in _state_ring_entries_warmup_values(cr, ov, gen, cp, sl):
        sb = max(mp // sbs + 1, 1)
        bt, sc = _z(dev, 1, sb), _z(dev, sb, ring, 2 * rw, dt=_F32)
        ex = {"seq_start_per_req": _z(dev, 1, dt=_I64), "cu_seq_per_req": cu_req}
        for bat in (False, True):
            cvt.run_fused_compress_kv_write(
                state_cache=sc, block_table=bt, **kw, **(ex if bat else {})
            )


def _launch_branch_triton_kernels(
    cfgs: dict, gn: int, cp: int, sl: bool, dev: Any
) -> None:
    from .fp8._swa_ops_triton import combine_topk_swa_indices_cp as _comb

    for w, r, tk in cfgs["combine"]:
        nt, tw = 32, max(int(tk), 0)
        mv, nv = max(int(w) + max(tw, 1) + 128, 256), (64 if tw else 0)
        d = {"topk_indices": _z(dev, nt, tw), "global_positions": _ar(dev, nt, dt=_I64)}
        d |= {"sp_int": 0, "window_size": int(w), "compress_ratio": int(r), "topk": tw}
        rk = {"req_id_per_token": _z(dev, nt), "prefix_lengths": _z(dev, 1)}
        fb = {**rk, "M": 0, "N": 0, "flash_mla_indices": True}
        fb["cu_swa_offsets"] = _fl(dev, (1,), nv)
        _comb(**d, M=mv, N=nv, req_id_per_token=None, prefix_lengths=None)
        _comb(**d, **rk, M=mv, N=nv)
        if tw > 0:
            cu = _z(dev, 1)
            for f in (False, True) if int(r) == 128 else (False,):
                _comb(**d, **fb, dense_arange_topk=f, cu_cmp_offsets=cu)
        else:
            _comb(**d, **fb, cu_cmp_offsets=None)
    for hd, rhd, r, ov in cfgs["compressor"]:
        _warmup_fused_kv_compress_norm_rope_insert(hd, rhd, r, ov, dev, gn, cp, sl)


def _swa_kv_local_slice_bytes(kv_cache: Any) -> int:
    if kv_cache is None:
        return 0
    for lid in range(int(kv_cache.layer_count or 0)):
        lc = kv_cache.get_layer_cache(lid, SWA_KV)
        base = lc.kv_cache_base if lc is not None else None
        if torch.is_tensor(base) and base.numel() > 0 and base.dim() == 2:
            return int(base.view(_U8).shape[1])
    return 0


def _warmup_swa_slot_dequant(
    lb: int,
    cp_size: int,
    dev: Any,
    max_batch_size: int,
    warmed_keys: set[tuple],
    retry: Any,
) -> None:
    from .fp8 import _swa_dequant_triton as sd
    from .fp8 import _swa_ops_triton as so

    eb, hd, fb = sd.ENTRY_BYTES, sd.HEAD_DIM, lb * cp_size
    if (epb := fb // eb) <= 0:
        return
    da = sd.direct_triton_fast_path_supported(dev)
    ds = sd.cp_swa_direct_dequant_scatter_enabled() and da
    fp = sd.cp_direct_flat_pack_enabled() and da
    gb = _buckets(max_batch_size, 64) if fp else ()
    rb, mb = (_buckets(64, 64) if da else ()), _buckets(max_batch_size, 1024)
    wk = (fb, epb, bool(ds), gb, rb, mb, str(dev))
    if wk in warmed_keys:
        return
    f_raw = _z(dev, 1, fb, dt=_U8)
    fv = f_raw.as_strided((1, epb, eb), (fb, eb, 1))
    sd.dequantize_slots_to_bf16(fv, _t(dev, [0, -1], _I64))
    sfn = so.compute_swa_slot_in_flat_from_cu
    for bs in mb:
        tot = 2 * bs
        cu, pf, cso = _ar(dev, 0, tot + 1, 2), _z(dev, bs), _ar(dev, 0, tot, 2)
        ckw = {"num_tokens": tot, "M": 0, "window_size": 128, "base_offset": 0}
        ckw["cu_swa_offsets"] = cso
        retry(
            "triton",
            "DSV4 SWA SlotMetadata",
            f"bs={bs}",
            partial(sfn, cu, pf, **ckw),
            dev,
        )
    if ds:
        sm, gl = _t(dev, [[0, 1], [1, -1]], _I64), _t(dev, [2, 1])
        fv_cp = f_raw.view(cp_size, lb)
        ex2 = {"cu_tiles": _t(dev, [0, 1, 2]), "total_tiles": 2}
        ex2["cu_dst_offsets"] = _t(dev, [0, 2])
        dqw = sd.try_dequantize_and_gather_k_cache_slots_to_workspace
        dqrm = sd._launch_dequantize_and_gather_k_slots_cp_rank_major_unchecked
        for buf, off, ex in ((_e(dev, 2, 4, hd), 1, {}), (_e(dev, 4, hd), 0, ex2)):
            assert dqw(
                out=buf, k_cache=fv, slot_mapping=sm, gather_lens=gl, offset=off, **ex
            )
            rkw = {"full_entries_per_block": epb, "num_unique_blocks": 1, **ex}
            dqrm(buf, fv_cp, sm, gl, off, **rkw)
    gfn = sd.try_gather_k_cache_packed_to_flat
    for bs in gb:
        a = (_e(dev, 2 * bs, eb, dt=_U8), _z(dev, 2, 4, eb, dt=_U8), _z(dev, bs, 1))
        assert gfn(
            *a, _fl(dev, (bs,), 2), _o(dev, bs), block_size=4, has_actual_tokens=True
        )
    rfn = sd.try_restore_dequantize_scatter_packed_k_cache_flat
    for bs in rb:
        p = (
            _e(dev, bs, hd),
            _z(dev, bs, eb, dt=_U8),
            _ar(dev, bs, dt=_I64),
            _o(dev, bs),
            0,
        )
        assert rfn(*p, seq_lens_total=bs, cu_dst_offsets=_ar(dev, bs))
    torch.cuda.synchronize(dev)
    warmed_keys.add(wk)
