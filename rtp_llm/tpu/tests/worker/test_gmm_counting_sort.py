# SPDX-License-Identifier: Apache-2.0
"""CPU and CPU-JAX tests for MoE counting-sort gate, oracle/A-B parity, and lowtok_opts decode gate."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.worker import server as worker_server
from rtp_llm.tpu.worker.kernels import moe_decode
from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch as cd
from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter as gma

_CD_PATH = Path(__file__).resolve().parents[2] / "worker" / "kernels" / "gmm" / "combine_dispatch.py"


@contextlib.contextmanager
def _jax_stub_ctx():
    stub = types.ModuleType("jax")
    old = (sys.modules.get("jax"), sys.modules.get("jax.numpy"))
    stub.numpy = types.ModuleType("jax.numpy")
    sys.modules["jax"] = stub
    sys.modules["jax.numpy"] = stub.numpy
    try:
        yield
    finally:
        for k, v in zip(("jax", "jax.numpy"), old):
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_counting_sort_oracle_ab_and_lowtok_opts_gate() -> None:
    """Verify counting-sort gate/oracle/single-sort/A-B parity and lowtok_opts decode gate + select_topk_table."""
    # 1. Counting-sort gate & worker_server publish seam
    with _jax_stub_ctx():
        sys.modules.pop("_cs_gate_cd", None)
        spec = importlib.util.spec_from_file_location("_cs_gate_cd", _CD_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_cs_gate_cd"] = mod
        spec.loader.exec_module(mod)
    try:
        assert mod._COUNTING_SORT is False and mod._COMBINE_MODE == "auto" and mod._SINGLE_SORT is True
        for on_v in ("1", "on", "true", True, "yes"):
            mod.configure(counting_sort=on_v)
            assert mod._COUNTING_SORT is True and mod.use_counting_sort(64, 32) is True
        for off_v in ("0", "false", "off", False):
            mod.configure(counting_sort=off_v)
            assert mod._COUNTING_SORT is False and mod.use_counting_sort(64, 32) is False
        mod.configure(counting_sort="1")
        mod.configure(counting_sort=None)
        mod.configure(combine="plain", single_sort="0")
        assert (mod._COUNTING_SORT, mod._COMBINE_MODE, mod._SINGLE_SORT) == (True, "plain", False)
        assert (
            mod.use_counting_sort(2048, 160) is True
            and mod.use_counting_sort(2049, 160) is False
            and mod.use_counting_sort(0, 160) is False
            and mod.counting_sort_scatter_max_rows() == 512
        )
    finally:
        sys.modules.pop("_cs_gate_cd", None)

    jax, jnp, _ = require_jax(1)
    saved = (cd._COMBINE_MODE, cd._SINGLE_SORT, cd._COUNTING_SORT)
    try:
        worker_server._publish_kernel_gate_config({"gmm_counting_sort": "1"})
        assert cd._COUNTING_SORT is True
        worker_server._publish_kernel_gate_config(
            {"gmm_combine": "plain", "gmm_single_sort": "0", "gmm_counting_sort": "off"}
        )
        assert (cd._COMBINE_MODE, cd._SINGLE_SORT, cd._COUNTING_SORT) == ("plain", False, False)

        # 2. Counting-sort oracle + single-sort permutation parity + decline cases
        assert cd.counting_sort_positions(jnp.zeros(128, jnp.int32), 300) == (None, None)
        assert cd.counting_sort_positions(jnp.zeros(16, jnp.int32), 17) == (None, None)
        for m, e in ((16, 4), (64, 32), (514, 32), (1024, 160), (2048, 256), (38, 3)):
            rng = np.random.default_rng(m * 1000 + e)
            keys = rng.integers(0, e, size=m).astype(np.int32)
            keys[rng.choice(m, max(1, m // 7), replace=False)] = e
            pos, counts = cd.counting_sort_positions(jnp.asarray(keys), e + 1)
            order = np.argsort(keys, kind="stable")
            want_pos = np.empty(m, dtype=np.int64)
            want_pos[order] = np.arange(m)
            assert pos is not None and counts is not None
            assert np.array_equal(np.asarray(pos), want_pos)
            assert np.array_equal(np.asarray(counts), np.bincount(keys.astype(np.int64), minlength=e + 1))

        for m, e, topk in ((64, 32, 8), (514, 32, 2)):
            rng = np.random.default_rng(m + e)
            ids = rng.integers(0, e, size=(m // topk, topk)).astype(np.int32)
            ids[rng.random(ids.shape) < 0.1] = -1
            keys = np.where(ids >= 0, ids, e).reshape(-1).astype(np.int32)
            pos, counts = cd.counting_sort_positions(jnp.asarray(keys), e + 1)
            _, s_revert, s_tok = cd.single_sort_permutation(jnp.asarray(keys), topk)
            tok_flat = jnp.asarray(np.arange(m // topk, dtype=np.int32).repeat(topk))
            assert np.array_equal(np.asarray(pos), np.asarray(s_revert))
            assert np.array_equal(
                np.asarray(jnp.zeros_like(tok_flat).at[pos].set(tok_flat, unique_indices=True)),
                np.asarray(s_tok),
            )
            assert np.array_equal(
                np.asarray(counts)[:e],
                np.array([int((ids == g).sum()) for g in range(e)], dtype=np.int64),
            )

        # 3. prepare_routed_inputs A/B + JIT parity
        for t, e, skip in ((8, 32, False), (80, 32, False), (8, 256, False), (8, 32, True)):
            rng = np.random.default_rng(t * 31 + e)
            h = jnp.asarray(rng.standard_normal((t, 64)).astype(np.float32))
            ids_np = rng.integers(0, e, size=(t, 8)).astype(np.int32)
            w_np = rng.random((t, 8)).astype(np.float32)
            ids_np[rng.random(ids_np.shape) < 0.15] = -1
            if skip:
                w_np[rng.random(w_np.shape) < 0.1] = 0.0
            ids_j, w_j = jnp.asarray(ids_np), jnp.asarray(w_np)
            cd.configure(counting_sort="0")
            off = gma.prepare_routed_inputs(h, ids_j, w_j, local_num_experts=e, topk=8, skip_padded_tokens=skip)
            cd.configure(counting_sort="1")
            on = gma.prepare_routed_inputs(h, ids_j, w_j, local_num_experts=e, topk=8, skip_padded_tokens=skip)
            cd.configure(counting_sort="0")
            assert len(off) == len(on) == 6
            assert all(np.array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32)) for a, b in zip(off, on))
            if (t, e, skip) == (8, 32, False):
                jfn = jax.jit(lambda hh, ii, ww: gma.prepare_routed_inputs(hh, ii, ww, local_num_experts=32, topk=8))
                cd.configure(counting_sort="1")
                jon = jfn(h, ids_j, w_j)
                cd.configure(counting_sort="0")
                joff = jfn(h, ids_j, w_j)
                assert all(np.array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32)) for a, b in zip(jon, joff))
    finally:
        cd._COMBINE_MODE, cd._SINGLE_SORT, cd._COUNTING_SORT = saved

    # 4. Lowtok MoE decode options gate, ring sizing, and in-kernel select_topk_table exactness
    env_key = moe_decode.MOE_DECODE_LOWTOK_OPTS_ENV
    assert moe_decode.lowtok_opts_enabled(env={}) is False
    assert moe_decode.lowtok_opts_enabled(env={env_key: "1"}) is True
    with pytest.raises(ValueError):
        moe_decode.lowtok_opts_enabled(env={env_key: "maybe"})
    opts_off = moe_decode.resolve_lowtok_opts(env={})
    opts_on = moe_decode.resolve_lowtok_opts(env={env_key: "on"}, in_kernel_topk=True)
    assert (opts_off.enabled, opts_off.row_tile, opts_off.vmem_fraction) == (False, 16, 1.0)
    assert (opts_on.enabled, opts_on.row_tile, opts_on.vmem_fraction, opts_on.in_kernel_topk) == (True, 8, 0.75, True)
    assert moe_decode.align_rows(5, 8) == 8 and moe_decode.align_rows(5, 16) == 16
    assert moe_decode.resolve_w13_parts(512) == 2 and moe_decode.ring_units_for_w13_parts(2) == 3

    rng_tk = np.random.default_rng(77)
    logits = rng_tk.standard_normal((8, 128)).astype(np.float32)
    got_wt = np.asarray(moe_decode.select_topk_table(jnp.asarray(logits), 4, from_logits=True), np.float32)
    ref_wt = np.zeros_like(logits)
    top_idx = np.argsort(-logits, axis=-1, kind="stable")[:, :4]
    top_v = np.take_along_axis(logits, top_idx, axis=-1)
    top_p = np.exp(top_v - np.max(top_v, axis=-1, keepdims=True))
    top_p /= np.sum(top_p, axis=-1, keepdims=True)
    for row in range(8):
        ref_wt[row, top_idx[row]] = top_p[row]
    np.testing.assert_allclose(got_wt, ref_wt, atol=2e-2, rtol=2e-2)
