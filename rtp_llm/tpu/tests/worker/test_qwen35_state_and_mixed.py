# -*- coding: utf-8 -*-
"""Qwen3.5 GDN request-state isolation, mixed P+D 4-device parity, and lax.rsqrt / exact RoPE invariants."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, decode_bf16_wire, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MODE,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.models import qwen35 as q35
from rtp_llm.tpu.worker.modules.base import norms as mod_norms
from rtp_llm.tpu.worker.modules.base import rope as mod_rope
from rtp_llm.tpu.worker.runtime import batch_meta as bm

_NL, _CONV_SH, _REC_SH = 2, (1, 6, 3), (1, 2, 4, 5)


def _pre(**kw):
    return qck.q35_req([11, 22, 33], [0], [0, 3], [[5]], MODE_PREFILL, **{INPUT_Q_LENS: [3], **kw})


def _dec(**kw):
    return qck.q35_req([44], [3], [0, 1], [[5, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], **kw})


def _rcfg(ckpt: str, **kw):
    return {
        "model_path": ckpt,
        "pools": qck.q35_pools(num_blocks=32),
        "decode_buckets": [1, 2, 4],
        "prefill_token_buckets": [8, 16],
        **kw,
    }


def _bstate(val: float, n: int = 1, nl: int = _NL) -> q35.GdnStackStates:
    st = q35.GdnStackStates.fresh(n, nl)
    for li in range(nl):
        st.conv[li] = np.full((n,) + _CONV_SH[1:], val, np.float32)
        st.recurrent[li] = np.full((n,) + _REC_SH[1:], val, np.float32)
    return st


def _vals(st: q35.GdnStackStates):
    return [
        x
        for li in range(st.num_layers)
        for x in (
            np.asarray(st.conv[li]).ravel().tolist() if st.conv[li] is not None else None,
            np.asarray(st.recurrent[li]).ravel().tolist() if st.recurrent[li] is not None else None,
        )
    ]


class _FakeExec:
    def __init__(self) -> None:
        self.seen: list = []

    def run(self, cyc: q35.GdnRequestStateCycle, inp: dict):
        inc = cyc.incoming(inp)
        self.seen.append(inc)
        if inc is None:
            out = _bstate(1.0, len(inp[INPUT_SEQ_LENS]))
        else:
            out = q35.GdnStackStates.fresh(inc.num_seqs, inc.num_layers)
            for li in range(inc.num_layers):
                out.conv[li] = None if inc.conv[li] is None else np.asarray(inc.conv[li]) + 1.0
                out.recurrent[li] = None if inc.recurrent[li] is None else np.asarray(inc.recurrent[li]) + 1.0
        cyc.outgoing(inp, out)
        return out


def test_qwen35_gdn_state_isolation_invariants_and_4dev_mixed_pd_parity(tmp_path) -> None:
    """Verify lax.rsqrt/exact-RoPE invariants, GDN state cycle & LRU, mixed permutation, and 4-dev mixed P+D parity."""
    _, jnp, _ = require_jax(4)

    # 1. Numerical invariants: lax.rsqrt and exact positions / timescale RoPE
    for fn in (mod_norms.rms_norm, mod_norms.zero_centered_rms_norm, mod_norms.gated_rms_norm, q35._gdn_multi_seq_recurrence):
        src = inspect.getsource(fn)
        assert "lax.rsqrt" in src and "/ jnp.sqrt" not in src
    for fn in (mod_rope.rope_cos_sin, mod_rope.mrope_cos_sin_jax):
        src = inspect.getsource(fn)
        assert "/ timescale" in src and "1.0 / timescale" not in src

    big_pos, rot, theta = np.array([0, 100003, 262141], dtype=np.int32), 16, 10000000.0
    ts_j = jnp.float32(theta) ** (2.0 * jnp.arange(rot // 2, dtype=jnp.float32) / float(rot))
    exact_freqs = jnp.asarray(big_pos, jnp.float32)[:, None] / ts_j[None, :]
    c_got, s_got = mod_rope.rope_cos_sin_device(jnp.asarray(big_pos), 64, 0.25, theta, jnp)
    np.testing.assert_array_equal(np.asarray(c_got)[:, : rot // 2], np.asarray(jnp.cos(exact_freqs)))
    np.testing.assert_array_equal(np.asarray(s_got)[:, : rot // 2], np.asarray(jnp.sin(exact_freqs)))

    # 2. GDN request-state isolation, LRU eviction, async reset, and mixed batch permutation
    assert q35.fresh_request_rows(_pre()) == [0] and q35.fresh_request_rows(_dec()) == []
    assert bm.fresh_request_rows({
        INPUT_MODE: MODE_MIXED, INPUT_SEQ_LENS: [0, 5, 0, 3], INPUT_Q_LENS: [4, 1, 1, 2], INPUT_CU_SEQLENS: [0, 4, 5, 6, 8],
    }) == [0, 2]
    cyc, ex = q35.GdnRequestStateCycle(capacity=8, num_layers=_NL), _FakeExec()
    out1 = ex.run(cyc, _pre())
    first = ex.run(cyc, _dec())
    assert ex.seen[-1] is not None and _vals(ex.seen[-1]) == _vals(out1)
    ex.run(cyc, _pre())
    assert cyc.last_plan.released_keys == [5] and ex.seen[-1] is None and _vals(ex.run(cyc, _dec())) == _vals(first)

    c_lru = q35.GdnRequestStateCycle(capacity=2, num_layers=_NL)
    with pytest.raises(RuntimeError):
        c_lru.incoming(_dec())
    with pytest.raises(ValueError, match="num_seqs"):
        c_lru.outgoing(_pre(), _bstate(1.0, 2))
    _FakeExec().run(c_lru, _pre(**{INPUT_BLOCK_TABLES: [[5]]}))
    _FakeExec().run(c_lru, _pre(**{INPUT_BLOCK_TABLES: [[9]]}))
    _FakeExec().run(c_lru, _dec(**{INPUT_BLOCK_TABLES: [[5, 6]]}))
    assert c_lru.outgoing(_pre(**{INPUT_BLOCK_TABLES: [[12]]}), _bstate(1.0)) == [9]
    assert c_lru.state_summary()["keys"] == [5, 12]

    assert q35.Qwen35Runner.supports_mixed_pd_step is True
    om = q35.RequestOwnerMap(num_ranks=2, pages_per_rank=4)
    om.owner_for("req-1", preferred_rank=0)
    fake_ex = SimpleNamespace(owner_map=om, kv=SimpleNamespace(kv_shards=2, pages_per_rank=4))
    fr = SimpleNamespace(
        _gdn_cycle=q35.GdnRequestStateCycle(4, _NL),
        _last_request_state_plan=object(),
        _future_token_ids_map={0: 7},
        _executor=fake_ex,
    )
    q35.on_qwen35_async_reset(fr, [1])
    assert fr._gdn_cycle is None and fr._future_token_ids_map is None and fake_ex.owner_map is not om

    rev_plan = q35.resolve_mixed_batch_plan([0, 4, 0, 2], [0, 3, 4, 6, 7], [[10], [20], [30], [40]], mode=MODE_MIXED, seq_keys=[10, 20, 30, 40])
    assert rev_plan.is_mixed and rev_plan.perm == (1, 3, 0, 2) and rev_plan.inv_perm == (2, 0, 3, 1)

    # 3. 4-device mixed P+D step parity (canonical + reversed order) and zero-recompile check
    ckpt = qck.write_q35_ckpt(str(tmp_path / "mix"), qck.q35_config(), shards=2)
    kw = dict(prefill_parallel_mode="tp_ep", decode_parallel_mode="tp_ep", tp_size=2, ep_size=4)
    for rev in (False, True):
        mix_r, ref_a, ref_b = (q35.Qwen35Runner(_rcfg(ckpt, **kw)) for _ in range(3))
        for r in (mix_r, ref_a, ref_b):
            r.init()
        pa = qck.q35_req([3, 7, 11], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3]})
        assert cos_sim(mix_r.forward(pa)["hidden_states"], ref_a.forward(pa)["hidden_states"]) >= 0.9999
        ha = decode_bf16_wire(ref_a.forward(qck.q35_req([15], [3], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])
        hb = decode_bf16_wire(ref_b.forward(qck.q35_req([21, 25, 29, 33], [0], [0, 4], [[2]], MODE_PREFILL, **{INPUT_Q_LENS: [4]}))["hidden_states"])
        req = (
            qck.q35_req([21, 25, 29, 33, 15], [0, 3], [0, 4, 5], [[2], [1]], MODE_MIXED, **{INPUT_Q_LENS: [4, 1]})
            if rev
            else qck.q35_req([15, 21, 25, 29, 33], [3, 0], [0, 1, 5], [[1], [2]], MODE_MIXED, **{INPUT_Q_LENS: [1, 4]})
        )
        hm = decode_bf16_wire(mix_r.forward(req)["hidden_states"])
        assert cos_sim(hm[:4] if rev else hm[1:], hb) >= 0.9999
        assert cos_sim(hm[4:] if rev else hm[:1], ha) >= 0.9999
        n_j = len(mix_r._executor._prefill_jitted)
        mix_r.forward(qck.q35_req([41, 43], [4, 4], [0, 1, 2], [[1], [2]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1]}))
        assert len(mix_r._executor._prefill_jitted) == n_j
