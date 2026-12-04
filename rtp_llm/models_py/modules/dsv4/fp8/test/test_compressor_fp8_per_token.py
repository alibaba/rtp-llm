"""UT for per-token state-pool ``CompressorFP8`` prefill/decode writes and cyclic lookup."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as cc
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as cv
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as cmp_mod
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace

D, HD, EB = torch.device("cuda"), cc.KV_HEAD_DIM, fu.TOKENS_PER_STATE_BLOCK
_WS = PrefillWorkspace(
    torch.device("cpu"), q_rows=1, q_dim=1, reserve_cp=False, align_bytes=1
)


def _mk(seed: int, *, dim=128, hd=HD, ratio=4, coff=2, seq=32):
    c = fu.build_test_compressor(
        dim=dim,
        head_dim=hd,
        rope_head_dim=64,
        compress_ratio=ratio,
        device=D,
        seed=seed,
    )
    st, kv, sbt = fu.bind_compressor_pools(
        c, head_dim=hd, coff=coff, compress_ratio=ratio, max_seq_total=seq, device=D
    )
    return c, st, kv, sbt


def _check_writes(cmp, x, st_3d, st_bt, kv_3d, *, hd: int, ratio: int, coff: int):
    ref = cmp_mod._linear_bf16_bf16_fp32(x, cmp._wkv_wgate_fused)
    half, bt = coff * hd, st_bt.long()
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            bid = int(bt[b, (t // EB) % bt.shape[1]].item())
            assert (
                st_3d[bid, t % EB, :half] - ref[b, t, :half]
            ).abs().max().item() <= 1e-4
            assert (
                st_3d[bid, t % EB, half:] - (ref[b, t, half:] + cmp.ape[t % ratio])
            ).abs().max().item() <= 1e-4
    kv_eb = EB // ratio
    for cp in range(x.shape[1] // ratio):
        assert kv_3d[1 + cp // kv_eb, cp % kv_eb].any().item()
    assert not kv_3d[0].any().item()


def test_csa_idx_hca_per_token_and_cp_early_exit() -> None:
    for seed, dim, hd, ratio in (
        (0, 128, HD, 4),
        (1, 64, cc.INDEXER_HEAD_DIM, 4),
        (7, 128, HD, 128),
    ):
        torch.manual_seed(seed)
        coff = 1 + (ratio == 4)
        seq = 256 if ratio == 128 else (64 if hd == HD else 32)
        c, st, kv, sbt = _mk(seed, dim=dim, hd=hd, ratio=ratio, coff=coff, seq=seq)
        x = torch.randn(1, seq, dim, dtype=torch.bfloat16, device=D) * 0.1
        c.forward(x, 0, workspace=_WS)
        torch.cuda.synchronize()
        _check_writes(
            c, x, st.view(-1, EB, 2 * coff * hd), sbt, kv, hd=hd, ratio=ratio, coff=coff
        )

    torch.manual_seed(17)
    c_cp, st_cp, kv_cp, sbt_cp = _mk(17, dim=64, seq=32)
    x_cp = torch.randn(32, 64, dtype=torch.bfloat16, device=D) * 0.1
    fused = cmp_mod._linear_bf16_bf16_fp32(x_cp, c_cp._wkv_wgate_fused)
    kv_f, sc_f = fused[:, : 2 * HD], fused[:, 2 * HD :]
    meta = cmp_mod.build_prefill_metadata(c_cp, 0, 1, 32, D)
    cv.run_save_partial_states(
        kv_f, sc_f, c_cp.ape, meta.positions, st_cp, meta.state_slots, compress_ratio=4
    )
    k_sh = meta.kv_slots.clone()
    k_sh[((meta.positions + 1) % 4 == 0) & (((meta.positions // 4) % 2) == 1)] = -1
    kv_ref = torch.zeros_like(kv_cp)
    for dst, ks in ((kv_ref, meta.kv_slots), (kv_cp, k_sh)):
        cv.run_fused_compress_kv_write(
            st_cp,
            meta.token_to_req,
            meta.positions,
            meta.state_slots,
            sbt_cp,
            c_cp.norm.weight,
            c_cp.norm_eps,
            c_cp._cos_sin_cache,
            dst,
            ks,
            kv_f,
            sc_f,
            c_cp.ape,
            0,
            head_dim=HD,
            rope_head_dim=64,
            compress_ratio=4,
            overlap=True,
            state_tokens_per_block=EB,
            may_use_cache=False,
        )
    blk, rblk, sb = (
        kv_cp[1].reshape(-1),
        kv_ref[1].reshape(-1),
        kv_cp.shape[1] * cc.KV_TOKEN_DATA_SIZE,
    )
    for cp in range(8):
        d0, d1 = cp * cc.KV_TOKEN_DATA_SIZE, (cp + 1) * cc.KV_TOKEN_DATA_SIZE
        s0, s1 = (
            sb + cp * cc.KV_SCALES_PER_TOKEN,
            sb + (cp + 1) * cc.KV_SCALES_PER_TOKEN,
        )
        if cp % 2 == 1:
            assert not blk[d0:d1].any().item() and not blk[s0:s1].any().item()
        else:
            assert torch.equal(blk[d0:d1], rblk[d0:d1]) and torch.equal(
                blk[s0:s1], rblk[s0:s1]
            )


def test_decode_vectorized_cyclic_prepared_strided_and_clear_pool() -> None:
    torch.manual_seed(2)
    c, _, kv_3d, _ = _mk(2, seq=16)
    for pos in (8, 9, 10, 11):
        c.forward_decode_vectorized(
            torch.randn(1, 1, 128, dtype=torch.bfloat16, device=D) * 0.1,
            fu.t64([pos], D),
        )
    torch.cuda.synchronize()
    assert kv_3d[1, 2].any().item() and not kv_3d[1, 3].any().item()

    for hd in (cc.INDEXER_HEAD_DIM, HD):
        torch.manual_seed(20260518)
        cmpl, stl, kvl, sbtl = _mk(20260518, hd=hd, seq=4096)
        st_v = stl.view(-1, EB, 4 * hd)
        for p in range(4088, 4095):
            st_v[int(sbtl[0, (p // EB) % sbtl.shape[1]]), p % EB, : 2 * hd].fill_(0.25)
        cmpl.forward_decode_vectorized(
            torch.randn(1, 1, 128, dtype=torch.bfloat16, device=D) * 0.1,
            fu.t64([4095], D),
            position_ids=fu.t64([[4095]], D),
        )
        torch.cuda.synchronize()
        cp = 4095 // 4
        assert kvl[1 + cp // (EB // 4), cp % (EB // 4)].any().item()

    ca, sa, kva, _ = _mk(3, seq=32)
    cb, sb, kvb, _ = _mk(3, seq=32)
    xp = torch.randn(1, 32, 128, dtype=torch.bfloat16, device=D) * 0.1
    ca.forward(xp, 0, workspace=_WS)
    cb.forward(
        xp, 0, meta=cmp_mod.build_prefill_metadata(cb, 0, 1, 32, D), workspace=_WS
    )
    torch.cuda.synchronize()
    assert torch.equal(sa, sb) and torch.equal(kva, kvb)

    cc_, _, kvc, _ = _mk(3, seq=16)
    spd = fu.t64([3], D)
    cc_.forward_decode_vectorized(
        torch.randn(1, 1, 128, dtype=torch.bfloat16, device=D) * 0.1,
        spd,
        meta=cmp_mod.build_decode_metadata(cc_, spd, 1),
    )
    torch.cuda.synchronize()
    assert kvc[1, 0].any().item()

    cs, ss, kvs, _ = _mk(4, seq=4)
    cg, sg, kvg, _ = _mk(4, seq=4)
    p4, b4 = torch.arange(4, dtype=torch.long, device=D), torch.zeros(
        4, dtype=torch.long, device=D
    )
    kw4 = dict(
        has_prefix=True,
        is_batched=True,
        seq_start_per_req=fu.t32([0], D),
        cu_seq_per_req=fu.t32([0, 4], D),
    )
    ms, mg = cs.prepare_metadata(p4, b4, **kw4), cg.prepare_metadata(p4, b4, **kw4)
    x4 = torch.randn(1, 4, 128, dtype=torch.bfloat16, device=D) * 0.1
    cs.forward_decode_vectorized(
        x4, fu.t64([0], D), meta=ms, position_ids=p4.to(torch.int32)
    )
    fo = cmp_mod._linear_bf16_bf16_fp32(x4, cg._wkv_wgate_fused)
    cg._launch(
        fo[..., : 2 * HD].view(4, 2 * HD).contiguous(),
        fo[..., 2 * HD :].view(4, 2 * HD).contiguous(),
        mg,
        seq_start=None,
    )
    torch.cuda.synchronize()
    assert torch.equal(ss, sg) and torch.equal(kvs, kvg)

    cc_.clear_pool_context()
    assert (
        cc_._state_pool_3d is None
        and cc_._kv_pool_view is None
        and cc_.forward(x4, 0, workspace=_WS) is None
    )


if __name__ == "__main__":
    test_csa_idx_hca_per_token_and_cp_early_exit()
    test_decode_vectorized_cyclic_prepared_strided_and_clear_pool()
