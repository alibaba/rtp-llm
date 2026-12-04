# -*- coding: utf-8 -*-
"""CPU & TPU-mocked unit tests for Merge #2 adaptive MoE dispatch, safety guards, and Qwen3.5 W8A8."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import types
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import numpy as np
import pytest

from _test_helpers import rel_l2, require_jax
from rtp_llm.tpu.worker.kernels import _whl_loader
from rtp_llm.tpu.worker.kernels.moe_dispatch import (
    AdaptiveMoeDispatcher,
    MoeDispatchPolicy,
    MoeDispatchSpec,
    MoeForwardInputs,
    OssKernelAvailability,
    probe_oss_kernel_availability,
    select_moe_regime,
)
from rtp_llm.tpu.worker.runtime import spmd_mesh as spmd

_ALL_AVAIL = OssKernelAvailability(True, True, True, True, True, True)


def _spec(**kw: Any) -> MoeDispatchSpec:
    base = dict(
        model_key="qwen38", phase="prefill", dtype="fp8", total_tokens=512, hidden_size=2048,
        moe_inter=768, num_experts=128, topk=8, ep_size=8, ep_axis="ep", tp_size=1, tp_axis="tp",
        layout="cp_ep", scale_block_k=0, has_shared=False, is_tpu=True, skew_expected=False,
        vmem_capacity_bytes=67_108_864, sharded_tokens=True,
    )
    base.update(kw)
    return MoeDispatchSpec(**base)


@pytest.mark.parametrize(
    ("overrides", "exp_backend", "exp_qb256", "exp_tp_psum"),
    [
        # tpu_inf_moe_lowtok eligible & guards
        ({"phase": "decode", "total_tokens": 16, "moe_inter": 768, "num_experts": 128}, "tpu_inf_moe_lowtok", False, False),
        ({"phase": "decode", "total_tokens": 128, "hidden_size": 4096, "moe_inter": 1024, "num_experts": 512, "scale_block_k": 4096}, "tpu_inf_moe_lowtok", False, False),
        ({"phase": "decode", "total_tokens": 16, "moe_inter": 384}, "repo_ep_ag_gmm_dp", False, False),
        ({"phase": "decode", "total_tokens": 129, "moe_inter": 768}, "repo_ep_ag_gmm_dp", False, False),
        ({"phase": "decode", "total_tokens": 16, "num_experts": 2048, "ep_size": 8}, "repo_ep_ag_gmm_dp", False, False),
        ({"phase": "decode", "total_tokens": 16, "model_key": "qwen35", "scale_block_k": 512}, "repo_ep_ag_gmm_dp", False, False),
        # tpu_inf_gmm_fused_rs eligible & safety blocks
        ({"total_tokens": 512, "num_experts": 128, "topk": 8}, "tpu_inf_gmm_fused_rs", False, False),
        ({"model_key": "qwen35", "total_tokens": 4096, "num_experts": 256, "topk": 8, "scale_block_k": 512}, "tpu_inf_gmm_fused_rs", False, False),
        ({"model_key": "qwen35", "total_tokens": 4096, "num_experts": 512, "topk": 10, "scale_block_k": 512}, "tpu_inf_gmm_fused_rs", False, False),
        ({"model_key": "glm53", "total_tokens": 4096, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256}, "repo_ep_ag_gmm_dp", False, False),
        ({"model_key": "glm53_78_1l", "total_tokens": 4096, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256}, "repo_ep_ag_gmm_dp", False, False),
        ({"model_key": "glm53_19_1l", "total_tokens": 512, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256}, "repo_ep_ag_gmm_dp", False, False),
        ({"model_key": "glm53_hack19", "total_tokens": 4096, "hidden_size": 2048, "moe_inter": 768, "num_experts": 128}, "repo_ep_ag_gmm_dp", False, False),
        ({"model_key": "GLM53_test", "total_tokens": 4096, "hidden_size": 2048, "moe_inter": 768, "num_experts": 128}, "repo_ep_ag_gmm_dp", False, False),
        ({"total_tokens": 32768, "num_experts": 256, "topk": 8}, "repo_ep_ag_gmm_dp", False, False),
        ({"total_tokens": 520, "num_experts": 128, "topk": 3}, "repo_ep_ag_gmm_dp", False, False),
        ({"total_tokens": 4096, "skew_expected": True}, "repo_ep_ag_gmm_dp", False, False),
        # tp_ep vs cp_ep
        ({"layout": "tp_ep", "ep_axis": "tp", "tp_axis": "tp", "tp_size": 8, "sharded_tokens": False, "total_tokens": 4096}, "repo_ep_ag_gmm_tp", False, True),
        ({"layout": "cp_ep", "ep_axis": "ep", "tp_axis": "tp", "tp_size": 1, "sharded_tokens": True, "total_tokens": 4096}, "tpu_inf_gmm_fused_rs", False, False),
        # mxfp4: inside-shard_map default routes to mxfp_ragged_tokamax qb=256 (tokamax_fused_moe disabled by default)
        ({"model_key": "glm53", "phase": "decode", "dtype": "mxfp4", "total_tokens": 64, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256}, "mxfp_ragged_tokamax", True, False),
        ({"model_key": "glm53", "phase": "decode", "dtype": "mxfp4", "total_tokens": 128, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256}, "mxfp_ragged_tokamax", True, False),
        ({"model_key": "glm53", "phase": "decode", "dtype": "mxfp4", "total_tokens": 64, "hidden_size": 6144, "moe_inter": 2048, "num_experts": 256, "vmem_capacity_bytes": 1024}, "mxfp_ragged_tokamax", True, False),
        ({"model_key": "qwen38", "phase": "prefill", "dtype": "mxfp4", "total_tokens": 512, "hidden_size": 2048, "moe_inter": 384}, "mxfp_ragged_tokamax", False, False),
        # nvfp4 & lowtok_shared
        ({"phase": "decode", "dtype": "nvfp4", "total_tokens": 16, "has_shared": True, "hidden_size": 2048, "moe_inter": 768}, "repo_lowtok_shared", False, False),
        ({"phase": "prefill", "dtype": "nvfp4", "total_tokens": 512}, "nvfp4_tokamax_ep", False, False),
    ],
)
def test_select_moe_regime_all_regimes_and_guards(
    overrides: dict[str, Any], exp_backend: str, exp_qb256: bool, exp_tp_psum: bool
) -> None:
    reg = select_moe_regime(_spec(**overrides), MoeDispatchPolicy(), _ALL_AVAIL)
    assert reg.backend == exp_backend
    assert reg.use_qb256_requant is exp_qb256
    assert reg.use_tp_local_psum is exp_tp_psum


def test_whl_loader_sharding_axis_name_mlp_data_and_probe() -> None:
    mods = (
        "tpu_inference", "tpu_inference.utils", "tpu_inference.logger",
        "tpu_inference.layers", "tpu_inference.layers.common", "tpu_inference.layers.common.sharding",
    )
    saved = {m: sys.modules.pop(m) for m in mods if m in sys.modules}
    fake_spec = SimpleNamespace(submodule_search_locations=["/tmp/fake_tpu_inf"], origin="/tmp/fake_tpu_inf/__init__.py")
    fake_lowtok = SimpleNamespace(moe_lowtok=object())
    fake_rs = SimpleNamespace(moe_gmm_local_rs_nodedup=object())

    def _find_spec(name: str) -> Any:
        if name in ("tpu_inference", "tokamax", "tokamax._src.ops.gmm_v2.gmm_v2", "tokamax._src.ops.experimental.fused_moe.layer"):
            return fake_spec
        return None

    def _imp_tpu_inf(sub: str) -> Any:
        return fake_lowtok if "moe_lowtok" in sub else fake_rs

    try:
        with patch.object(importlib.util, "find_spec", side_effect=_find_spec):
            _whl_loader.ensure_tpu_inference_loaded()
            shard_mod = sys.modules["tpu_inference.layers.common.sharding"]
            assert shard_mod.ShardingAxisName.MLP_DATA == ("data", "attn_dp", "attn_dp_expert")
            with patch("rtp_llm.tpu.worker.kernels.moe_dispatch.import_tpu_inference", side_effect=_imp_tpu_inf):
                avail = probe_oss_kernel_availability(force_refresh=True)
            assert avail == OssKernelAvailability(True, True, True, True, True, True)
    finally:
        for m in mods:
            sys.modules.pop(m, None)
        sys.modules.update(saved)
        probe_oss_kernel_availability(force_refresh=True)


def test_ep_moe_m4live_safety_fp8_lhs_and_glm53_block() -> None:
    jax, jnp, devs = require_jax(2)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch, sparse_core, tokamax_adapter
    from rtp_llm.tpu.worker.modules.moe import ep_moe
    from rtp_llm.tpu.worker.kernels import moe_dispatch

    mesh2 = Mesh(np.array(devs[:2]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh2, P("ep", None)), NamedSharding(mesh2, P("ep", None, None))
    rng = np.random.default_rng(7)
    h = jax.device_put(jnp.asarray(rng.normal(0.0, 0.25, (4, 128)), dtype=jnp.bfloat16), sh_x)
    tw = jax.device_put(jnp.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=jnp.float32), sh_x)
    ti = jax.device_put(jnp.array([[0, 2], [1, 3], [0, 3], [1, 2]], dtype=jnp.int32), sh_x)
    w13 = jax.device_put(jnp.asarray(rng.normal(0.0, 0.1, (2, 128, 256)), dtype=jnp.float8_e4m3fn), sh_e)
    w2 = jax.device_put(jnp.asarray(rng.normal(0.0, 0.1, (2, 128, 128)), dtype=jnp.float8_e4m3fn), sh_e)
    s13 = jax.device_put(jnp.ones((2, 1, 1, 256), dtype=jnp.float32), sh_e)
    s2 = jax.device_put(jnp.ones((2, 1, 1, 128), dtype=jnp.float32), sh_e)

    orig_gmm, orig_rgr = tokamax_adapter.tokamax_gmm_call, sparse_core.ragged_gather_reduce
    seen_zero_init: List[bool] = []
    seen_sc_wts_masked: List[bool] = []
    seen_lhs_qdt: List[Any] = []

    def _spy_gmm(*a: Any, **kw: Any) -> Any:
        seen_zero_init.append(bool(kw.get("zero_initialize")))
        seen_lhs_qdt.append(kw.get("lhs_quant_dtype"))
        with patch.object(jax, "default_backend", lambda: "cpu"):
            return orig_gmm(*a, **kw)

    def _spy_rgr(values: Any, gather_idx: Any, weights: Any, valid_mask: Any, topk: int) -> Any:
        seen_sc_wts_masked.append(True)
        g = gather_idx.reshape(-1, topk)
        w = weights.reshape(-1, topk).astype(jnp.float32)
        return jnp.sum(values[g].astype(jnp.float32) * w[:, :, None], axis=1).astype(values.dtype)

    src_sc = inspect.getsource(ep_moe.ep_moe_w4a8_decode_sc)
    assert "zero_initialize=True" in src_sc and "jnp.where(is_loc, wts_flat" in src_sc and "topk != 8" in src_sc

    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _spy_gmm),
        patch.object(sparse_core, "ragged_gather_reduce", _spy_rgr),
    ):
        spmd.shard_map_compat(
            jax,
            lambda hx, wx, ix, w1, c1, w2_, c2: ep_moe.ep_moe_w4a8_decode_sc(
                hx, wx, ix, w1, c1, w2_, c2, ep_axis="ep", ep_size=2
            ),
            mesh=mesh2, in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None), P("ep", None, None, None)),
            out_specs=P("ep", None),
        )(h, tw, ti, w13, s13, w2, s2)
    assert seen_zero_init and all(seen_zero_init)
    assert seen_sc_wts_masked and all(seen_sc_wts_masked)

    # Verify topk == 8 skips SparseCore ragged_gather_reduce (matching combine_dispatch.py:139)
    seen_sc_wts_masked.clear()
    tw8 = jax.device_put(jnp.full((4, 8), 0.125, dtype=jnp.float32), sh_x)
    ti8 = jax.device_put(jnp.tile(jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32), (4, 1)), sh_x)
    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _spy_gmm),
        patch.object(sparse_core, "ragged_gather_reduce", _spy_rgr),
    ):
        spmd.shard_map_compat(
            jax,
            lambda hx, wx, ix, w1, c1, w2_, c2: ep_moe.ep_moe_w4a8_decode_sc(
                hx, wx, ix, w1, c1, w2_, c2, ep_axis="ep", ep_size=2
            ),
            mesh=mesh2, in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None), P("ep", None, None, None)),
            out_specs=P("ep", None),
        )(h, tw8, ti8, w13, s13, w2, s2)
    assert seen_sc_wts_masked == []

    seen_lhs_qdt.clear()
    h_big = jax.device_put(jnp.asarray(rng.normal(0.0, 0.25, (128, 128)), dtype=jnp.bfloat16), sh_x)
    tw_big = jax.device_put(jnp.tile(tw, (32, 1)), sh_x)
    ti_big = jax.device_put(jnp.tile(ti, (32, 1)), sh_x)
    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(combine_dispatch, "try_sparse_core_combine", lambda *a, **k: None),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _spy_gmm),
        patch.object(moe_dispatch, "DEFAULT_MOE_DISPATCHER", AdaptiveMoeDispatcher(avail=OssKernelAvailability(True, True, False, False, False, False))),
    ):
        spmd.shard_map_compat(
            jax,
            lambda hx, wx, ix, w1, c1, w2_, c2: ep_moe.ep_moe_allgather_gmm(
                hx, wx, ix, w1, w2_, c1, c2, ep_axis="ep", ep_size=2, n_routed=4, gmm_rhs_pre=True,
            ),
            mesh=mesh2, in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None), P("ep", None, None, None)),
            out_specs=P("ep", None),
        )(h_big, tw_big, ti_big, w13, s13, w2, s2)
    assert any(dt == jnp.dtype(jnp.float8_e4m3fn) for dt in seen_lhs_qdt)

    # glm53 6144x2048 block inside ep_moe.fp8_ep_moe_prefill_ragged vs qwen38 fused_rs dispatch
    dispatched: List[str] = []

    class _SpyDisp:
        def select(self, spec: MoeDispatchSpec) -> Any:
            return select_moe_regime(spec, MoeDispatchPolicy(), _ALL_AVAIL)

        def forward(self, inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
            dispatched.append(self.select(spec).backend)
            return jnp.zeros_like(inputs.h_local)

    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", lambda x, *a, **k: x, create=True),
        patch.object(moe_dispatch, "DEFAULT_MOE_DISPATCHER", _SpyDisp()),
        patch.object(ep_moe, "_has_ragged_a2a", return_value=True),
    ):
        w13_g = SimpleNamespace(shape=(16, 6144, 4096), dtype=jnp.float8_e4m3fn)
        w2_g = SimpleNamespace(shape=(16, 2048, 6144), dtype=jnp.float8_e4m3fn)
        s13_g = SimpleNamespace(shape=(16, 1, 1, 4096), ndim=4, dtype=jnp.float32)
        s2_g = SimpleNamespace(shape=(16, 1, 1, 6144), ndim=4, dtype=jnp.float32)
        with patch.object(ep_moe, "ragged_a2a_schedule", side_effect=RuntimeError("_REACHED_RAGGED_FALLBACK")):
            with pytest.raises(RuntimeError, match="_REACHED_RAGGED_FALLBACK"):
                ep_moe.fp8_ep_moe_prefill_ragged(
                    jnp, jax.lax, jnp.zeros((256, 6144), jnp.bfloat16), jnp.ones((256, 8), jnp.float32),
                    jnp.zeros((256, 8), jnp.int32), w13_g, w2_g, s13_g, s2_g, ep_axis="ep", ep_size=2,
                )
        assert dispatched == []
        ep_moe.fp8_ep_moe_prefill_ragged(
            jnp, jax.lax, jnp.zeros((256, 2048), jnp.bfloat16), jnp.ones((256, 8), jnp.float32),
            jnp.zeros((256, 8), jnp.int32), jnp.zeros((16, 2048, 1536), jnp.float8_e4m3fn),
            jnp.zeros((16, 768, 2048), jnp.float8_e4m3fn), None, None, ep_axis="ep", ep_size=2,
        )
        assert dispatched == ["tpu_inf_gmm_fused_rs"]


def test_qwen35_dense_dot_w8a8_parity_fallback_and_zero_recompile() -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.models.qwen35 import exec_prefill
    from rtp_llm.tpu.worker.modules.base import linear as mod_linear

    rng = np.random.default_rng(11)
    k, n = 256, 384
    w_kn_f32 = rng.normal(0.0, 0.2, (k, n)).astype(np.float32)
    s_n = np.maximum(np.max(np.abs(w_kn_f32), axis=0) / 448.0, 1e-6).astype(np.float32)
    w_kn_f8 = jnp.asarray(w_kn_f32 / s_n[None, :], dtype=jnp.float8_e4m3fn)
    s_j = jnp.asarray(s_n, dtype=jnp.float32)
    w_ref = w_kn_f8.astype(jnp.float32) * s_j[None, :]

    fb_calls: List[int] = []
    orig_w8a16 = mod_linear.fp8_decode_linear_w8a16

    def _spy_w8a16(*a: Any, **kw: Any) -> Any:
        fb_calls.append(1)
        return orig_w8a16(*a, **kw)

    with patch.object(mod_linear, "fp8_decode_linear_w8a16", _spy_w8a16):
        fn_jit = jax.jit(lambda x_in: exec_prefill._dense_dot(x_in, w_kn_f8, s_j, jax.lax, jnp))
        for m in (128, 256):
            x_m = jnp.asarray(rng.normal(0.0, 0.5, (m, k)), dtype=jnp.bfloat16)
            y_got = np.asarray(fn_jit(x_m), dtype=np.float32)
            y_ref = np.asarray(x_m.astype(jnp.float32) @ w_ref, dtype=np.float32)
            assert rel_l2(y_got, y_ref) < 0.08
            comp_0 = int(fn_jit._cache_size()) if "_cache_size" in dir(fn_jit) else len(jax.jit(lambda z: z)._clear_cache() or [])
            _ = np.asarray(fn_jit(x_m * 0.9), dtype=np.float32)
            comp_1 = int(fn_jit._cache_size()) if "_cache_size" in dir(fn_jit) else comp_0
            assert comp_1 - comp_0 == 0
        assert fb_calls == []

        # M <= 127 and unaligned shapes must fall back to fp8_decode_linear_w8a16(..., w_is_nk=False)
        _ = exec_prefill._dense_dot(jnp.ones((64, k), jnp.bfloat16), w_kn_f8, s_j, jax.lax, jnp)
        w_un = jnp.ones((192, 256), jnp.float8_e4m3fn)
        _ = exec_prefill._dense_dot(jnp.ones((160, 192), jnp.bfloat16), w_un, jnp.ones((256,), jnp.float32), jax.lax, jnp)
        assert len(fb_calls) == 2

    assert rel_l2(np.asarray(exec_prefill._dense_dot(jnp.ones((16, 128), jnp.bfloat16), jnp.ones((128, 128), jnp.bfloat16), None, jax.lax, jnp), dtype=np.float32), np.full((16, 128), 128.0, dtype=np.float32)) < 1e-4


def test_qwen35_eval_ffn_layer_cp_ep_vs_tp_ep_routing() -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.kernels import moe_dispatch
    from rtp_llm.tpu.worker.models.qwen35 import exec_prefill
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    lw = SimpleNamespace(
        gate_t=jnp.zeros((256, 16), jnp.bfloat16), w13=jnp.zeros((4, 256, 512), jnp.float8_e4m3fn),
        s13=jnp.ones((4, 1, 1, 512), jnp.float32), w2=jnp.zeros((4, 256, 256), jnp.float8_e4m3fn),
        s2=jnp.ones((4, 1, 1, 256), jnp.float32), w_sgu=None,
    )
    events: List[tuple[str, str, bool]] = []

    class _SpyDisp:
        def select(self, spec: MoeDispatchSpec) -> Any:
            return select_moe_regime(spec, MoeDispatchPolicy(), _ALL_AVAIL)

        def forward(self, inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
            reg = self.select(spec)
            events.append((reg.backend, spec.layout, spec.sharded_tokens))
            return jnp.zeros_like(inputs.h_local)

    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    orig_gmm = tokamax_adapter.tokamax_gmm_call

    def _cpu_gmm(*a: Any, **kw: Any) -> Any:
        with patch.object(jax, "default_backend", lambda: "cpu"):
            return orig_gmm(*a, **kw)

    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _cpu_gmm),
        patch.object(moe_dispatch, "DEFAULT_MOE_DISPATCHER", _SpyDisp()),
        patch.object(ep_moe, "_moe_local_fori", lambda h, *a, **k: jnp.zeros_like(h)),
        patch.object(jax.lax, "psum", lambda x, ax: x),
        patch.object(jax.lax, "axis_index", lambda ax: jnp.int32(0)),
        patch.object(spmd, "ep_moe_allgather_psum_scatter", lambda h, *a, **k: jnp.zeros_like(h)),
    ):
        exec_prefill._eval_ffn_layer(jnp.zeros((128, 256), jnp.bfloat16), lw, True, 8, 16, "ep", 4, "tp", 1, True, jax, jnp, jax.lax, cp_sz=4)
        exec_prefill._eval_ffn_layer(jnp.zeros((8, 256), jnp.bfloat16), lw, True, 8, 16, "dp", 4, "tp", 1, True, jax, jnp, jax.lax, cp_sz=1)
        exec_prefill._eval_ffn_layer(jnp.zeros((128, 256), jnp.bfloat16), lw, True, 8, 16, "tp", 4, "tp", 4, True, jax, jnp, jax.lax, cp_sz=1)
        exec_prefill._eval_ffn_layer(jnp.zeros((8192, 256), jnp.bfloat16), lw, True, 8, 16, "ep", 4, "tp", 1, True, jax, jnp, jax.lax, cp_sz=4)
    assert events == [
        ("tpu_inf_gmm_fused_rs", "cp_ep", True),
        ("tpu_inf_moe_lowtok", "cp_ep", True),
    ]


@pytest.mark.parametrize(
    ("cp_s", "ep_a", "ep_s", "tp_a", "tp_s", "t_loc", "exp_sharded", "exp_backend"),
    [
        (1, "dp", 4, "tp", 1, 8, True, "tpu_inf_moe_lowtok"),
        (4, "ep", 4, "tp", 1, 128, True, "tpu_inf_gmm_fused_rs"),
        (1, "tp", 4, "tp", 4, 8, False, None),
    ],
)
def test_qwen35_run_transformer_layer_sharded_tokens_and_dp_ep_decode(
    cp_s: int, ep_a: str, ep_s: int, tp_a: str, tp_s: int, t_loc: int, exp_sharded: bool, exp_backend: Any,
) -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.kernels import moe_dispatch
    from rtp_llm.tpu.worker.models.qwen35 import exec_prefill
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    lw = SimpleNamespace(
        ln1=jnp.ones((256,), jnp.float32), ln2=jnp.ones((256,), jnp.float32),
        gate_t=jnp.zeros((256, 16), jnp.bfloat16), w13=jnp.zeros((4, 256, 512), jnp.float8_e4m3fn),
        s13=jnp.ones((4, 1, 1, 512), jnp.float32), w2=jnp.zeros((4, 256, 256), jnp.float8_e4m3fn),
        s2=jnp.ones((4, 1, 1, 256), jnp.float32), w_sgu=None,
    )
    cfg = SimpleNamespace(rms_norm_eps=1e-6, num_experts_per_tok=8, num_experts=16)
    seen: List[tuple[Any, Any]] = []

    class _SpyDisp:
        def select(self, spec: MoeDispatchSpec) -> Any:
            return select_moe_regime(spec, MoeDispatchPolicy(), _ALL_AVAIL)

        def forward(self, inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
            seen.append((self.select(spec).backend, spec.sharded_tokens))
            return jnp.zeros_like(inputs.h_local)

    def _spy_ag(h_loc: Any, *a: Any, **kw: Any) -> Any:
        seen.append(("ag_call", kw.get("sharded_tokens")))
        return orig_ag(h_loc, *a, **kw)

    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    orig_ag, orig_gmm = ep_moe.ep_moe_allgather_gmm, tokamax_adapter.tokamax_gmm_call

    def _cpu_gmm(*a: Any, **kw: Any) -> Any:
        with patch.object(jax, "default_backend", lambda: "cpu"):
            return orig_gmm(*a, **kw)

    ib_ctx = (
        patch.object(jax.dtypes, "itemsize_bits", lambda dt: int(jnp.finfo(dt).bits) if jnp.issubdtype(dt, jnp.floating) else 8, create=True)
        if "itemsize_bits" not in dir(jax.dtypes) else patch.object(jax.dtypes, "itemsize_bits", jax.dtypes.itemsize_bits)
    )
    with (
        ib_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(exec_prefill, "_full_attn_block", lambda x, *a, **k: (jnp.zeros_like(x), None)),
        patch.object(ep_moe, "ep_moe_allgather_gmm", _spy_ag),
        patch.object(moe_dispatch, "DEFAULT_MOE_DISPATCHER", _SpyDisp()),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _cpu_gmm),
        patch.object(jax.lax, "psum", lambda x, ax: x),
        patch.object(jax.lax, "axis_index", lambda ax: jnp.int32(0)),
    ):
        exec_prefill._run_transformer_layer(
            jnp.zeros((t_loc, 256), jnp.bfloat16), lw, "full", True, cfg, cfg,
            None, None, None, None, None, None, cp_s > 1, False, 0,
            None, None, None, None, None, None, None, 1, 1, t_loc,
            "cp" if cp_s > 1 else None, cp_s, ep_a, ep_s, tp_a, tp_s, True, 0.125, jax, jnp, jax.lax,
        )
    assert seen[0] == ("ag_call", exp_sharded)
    if exp_backend is not None:
        assert seen[1] == (exp_backend, True)
    else:
        assert len(seen) == 1


@pytest.mark.parametrize("s_val", [1.0, 0.0018, 0.0002])
@pytest.mark.parametrize("out_dt_name", ["bfloat16", "float32"])
def test_gmm_v2_xla_fallback_small_scale_no_underflow(s_val: float, out_dt_name: str) -> None:
    _, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import gmm_v2_xla_fallback

    rng = np.random.default_rng(0)
    out_dt = jnp.bfloat16 if out_dt_name == "bfloat16" else jnp.float32
    xq = jnp.asarray(rng.uniform(-10, 10, (16, 128)), jnp.float8_e4m3fn)
    w = jnp.asarray(rng.uniform(-10, 10, (2, 128, 256)), jnp.float8_e4m3fn)
    s = jnp.full((2, 1, 1, 256), s_val, jnp.float32)
    y = gmm_v2_xla_fallback(
        xq, w, jnp.array([8, 8], jnp.int32), rhs_scale=s,
        preferred_element_type=out_dt, maybe_quantize_lhs=False, rhs_quant_dtype=jnp.float8_e4m3fn,
    )
    y_ref = jnp.concatenate([
        xq[:8].astype(jnp.float32) @ (w[0].astype(jnp.float32) * s[0, 0]),
        xq[8:].astype(jnp.float32) @ (w[1].astype(jnp.float32) * s[1, 0]),
    ], axis=0)
    yf, rf = np.asarray(y, np.float32).ravel(), np.asarray(y_ref, np.float32).ravel()
    cos = float(np.dot(yf, rf) / (np.linalg.norm(yf) * np.linalg.norm(rf)))
    assert float(jnp.max(jnp.abs(y))) > 0.0 and cos > 0.999


@pytest.mark.parametrize(
    ("k_dim", "n_dim", "s_shape", "expect_fallback"),
    [
        (256, 128, (128,), False),
        (256, 128, (1, 128), False),
        (16384, 128, (128, 1), True),
        (4096, 512, (32, 4), True),
    ],
)
def test_qwen35_dense_dot_rejects_blockwise_scale_shapes(
    k_dim: int, n_dim: int, s_shape: tuple[int, ...], expect_fallback: bool,
) -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.models.qwen35 import exec_prefill
    from rtp_llm.tpu.worker.modules.base import linear as mod_linear

    rng = np.random.default_rng(123 + k_dim + n_dim)
    x = jnp.asarray(rng.normal(0.0, 1.0, (128, k_dim)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-4.0, 4.0, (k_dim, n_dim)), jnp.float8_e4m3fn)
    s_np = rng.uniform(0.001, 0.05, s_shape).astype(np.float32)
    s = jnp.asarray(s_np, jnp.float32)

    fb_calls: List[int] = []
    orig_w8a16 = mod_linear.fp8_decode_linear_w8a16

    def _spy_w8a16(*a: Any, **kw: Any) -> Any:
        fb_calls.append(1)
        return orig_w8a16(*a, **kw)

    with patch.object(mod_linear, "fp8_decode_linear_w8a16", _spy_w8a16):
        y = exec_prefill._dense_dot(x, w, s, jax.lax, jnp)
    assert bool(fb_calls) is expect_fallback

    w_f32 = np.asarray(w, np.float32)
    if len(s_shape) == 1:
        w_deq = w_f32 * s_np[None, :]
    elif len(s_shape) == 2 and s_shape[0] == 1:
        w_deq = w_f32 * s_np
    else:
        w_deq = w_f32 * np.repeat(np.repeat(s_np, 128, axis=0)[:k_dim], 128, axis=1)[:, :n_dim]
    ref = np.asarray(x, np.float32) @ w_deq
    yf, rf = np.asarray(y, np.float64).ravel(), ref.astype(np.float64).ravel()
    cos = float(np.dot(yf, rf) / (np.linalg.norm(yf) * np.linalg.norm(rf)))
    assert cos >= (0.999 if expect_fallback else 0.99)


def test_fp8_decode_linear_w8a16_scale_disambiguation_and_parity() -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.modules.base import linear as mod_linear

    rng = np.random.default_rng(42)

    def _cos(a: Any, b: np.ndarray) -> float:
        af, bf = np.asarray(a, np.float64).ravel(), b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))

    # 1. Blockwise vs per-channel collision cases: ceil(K/128) == N with N <= 128
    for k_dim, n_dim in ((16384, 128), (8192, 64)):
        x = jnp.asarray(rng.normal(0.0, 1.0, (16, k_dim)), jnp.bfloat16)
        w_kn = jnp.asarray(rng.uniform(-4.0, 4.0, (k_dim, n_dim)), jnp.float8_e4m3fn)
        w_nk = w_kn.T
        sk = (k_dim + 127) // 128
        s_blk_kn = rng.uniform(0.001, 0.05, (sk, 1)).astype(np.float32)
        w_deq_blk = np.asarray(w_kn, np.float32) * np.repeat(s_blk_kn, 128, axis=0)[:k_dim]
        ref_blk = np.asarray(x, np.float32) @ w_deq_blk

        y_kn_blk = mod_linear.fp8_decode_linear_w8a16(x, w_kn, jnp.asarray(s_blk_kn), w_is_nk=False, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        y_nk_blk = mod_linear.fp8_decode_linear_w8a16(x, w_nk, jnp.asarray(s_blk_kn.T), w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        assert _cos(y_kn_blk, ref_blk) >= 0.999
        assert _cos(y_nk_blk, ref_blk) >= 0.999

        # Per-channel (N,), (1, N) for w_is_nk=False, and (N, 1) for w_is_nk=True must remain identical
        s_pc = rng.uniform(0.001, 0.05, (n_dim,)).astype(np.float32)
        ref_pc = np.asarray(x, np.float32) @ (np.asarray(w_kn, np.float32) * s_pc[None, :])
        y_kn_1d = mod_linear.fp8_decode_linear_w8a16(x, w_kn, jnp.asarray(s_pc), w_is_nk=False, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        y_kn_2d = mod_linear.fp8_decode_linear_w8a16(x, w_kn, jnp.asarray(s_pc.reshape(1, n_dim)), w_is_nk=False, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        y_nk_1d = mod_linear.fp8_decode_linear_w8a16(x, w_nk, jnp.asarray(s_pc), w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        y_nk_2d = mod_linear.fp8_decode_linear_w8a16(x, w_nk, jnp.asarray(s_pc.reshape(n_dim, 1)), w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        assert _cos(y_kn_1d, ref_pc) >= 0.999
        assert _cos(y_nk_1d, ref_pc) >= 0.999
        np.testing.assert_allclose(np.asarray(y_kn_1d), np.asarray(y_kn_2d), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(y_nk_1d), np.asarray(y_nk_2d), atol=1e-5, rtol=1e-5)

    # 2. Per-tensor () and (1, 1) scales
    x_pt = jnp.asarray(rng.normal(0.0, 1.0, (8, 256)), jnp.bfloat16)
    w_pt = jnp.asarray(rng.uniform(-4.0, 4.0, (256, 128)), jnp.float8_e4m3fn)
    s_val = np.float32(0.023)
    ref_pt = (np.asarray(x_pt, np.float32) @ np.asarray(w_pt, np.float32)) * float(s_val)
    for sc in (jnp.asarray(s_val), jnp.full((1, 1), s_val, jnp.float32)):
        for nk_flag, w_arg in ((False, w_pt), (True, w_pt.T)):
            assert _cos(mod_linear.fp8_decode_linear_w8a16(x_pt, w_arg, sc, w_is_nk=nk_flag, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax), ref_pt) >= 0.999

    # 3. fp8_dense_dot must reject (1, 128) blockwise scale at (N=128, K=16384) and fall back to fp8_decode_linear_w8a16
    x_dd = jnp.asarray(rng.normal(0.0, 1.0, (16, 16384)), jnp.bfloat16)
    w_dd = jnp.asarray(rng.uniform(-4.0, 4.0, (128, 16384)), jnp.float8_e4m3fn)
    s_dd_blk = rng.uniform(0.001, 0.05, (1, 128)).astype(np.float32)
    ref_dd_blk = np.asarray(x_dd, np.float32) @ (np.asarray(w_dd.T, np.float32) * np.repeat(s_dd_blk.T, 128, axis=0))
    qmm_calls: List[int] = []
    fake_qm = types.ModuleType("rtp_llm.tpu.worker.kernels.fp8.quantized_matmul")
    fake_qm.TunedValue = lambda *a: a  # type: ignore[attr-defined]
    fake_qm.quantized_matmul_kernel = lambda *a, **k: (qmm_calls.append(1), jnp.zeros((16, 128), jnp.float32))[1]  # type: ignore[attr-defined]
    with patch.object(jax, "default_backend", lambda: "tpu"), patch.dict(sys.modules, {"rtp_llm.tpu.worker.kernels.fp8.quantized_matmul": fake_qm}):
        y_dd_blk = mod_linear.fp8_dense_dot(x_dd, w_dd.astype(jnp.bfloat16), (w_dd, jnp.asarray(s_dd_blk)), out_dtype=jnp.float32, lax=jax.lax, jnp=jnp)
        assert qmm_calls == []
        assert _cos(y_dd_blk, ref_dd_blk) >= 0.999
        _ = mod_linear.fp8_dense_dot(x_dd, w_dd.astype(jnp.bfloat16), (w_dd, jnp.ones((128, 1), jnp.float32)), out_dtype=jnp.float32, lax=jax.lax, jnp=jnp)
        assert len(qmm_calls) == 1


def test_tokamax_fused_moe_removed_inside_shard_map_and_fused_rs_shapes() -> None:
    jax, jnp, devs = require_jax(2)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels import moe_dispatch
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    assert "router_logits" not in inspect.signature(ep_moe.ep_moe_w4a8_decode_sc).parameters
    assert "_run_tokamax_fused_moe" not in dir(moe_dispatch)

    # Even if explicitly opted in via policy, AdaptiveMoeDispatcher.forward uses mxfp_ragged_tokamax, never fused_ep_moe_v2.
    opt_disp = AdaptiveMoeDispatcher(MoeDispatchPolicy(enable_tokamax_fused_moe=True), _ALL_AVAIL)
    spec_mx = _spec(model_key="glm53", phase="decode", dtype="mxfp4", total_tokens=64, hidden_size=6144, moe_inter=2048, num_experts=256)
    assert opt_disp.select(spec_mx).backend == "tokamax_fused_moe"
    from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_dispatch as mxfp_ep_dispatch
    called: List[str] = []
    with (
        patch.object(mxfp_ep_dispatch, "ep_dispatch_mxfp8_ragged_a2a", lambda h, *a, **k: (called.append(str(k.get("gemm_mode"))), jnp.zeros_like(h))[1]),
        patch.object(moe_dispatch, "import_tokamax", side_effect=AssertionError("fused_ep_moe_v2 must not be imported")),
    ):
        opt_disp.forward(MoeForwardInputs(h_local=jnp.zeros((8, 6144), jnp.bfloat16), w13=None, w2=None), spec_mx)
    assert called == ["tokamax_b256_fused"]

    # Verify _run_tpu_inf_gmm_fused_rs passes (T_all, H) h_all, (T_all, K) ids_all, and (T_loc, K) topk_weights for sp_enabled=True.
    seen_rs: List[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], bool]] = []

    def _spy_fused_rs(h_all: Any, w1: Any, w1_s: Any, _b1: Any, w2: Any, w2_s: Any, _b2: Any, _g1: Any, _g2: Any, go: Any, tw: Any, ids: Any, **kw: Any) -> Any:
        seen_rs.append((tuple(h_all.shape), tuple(ids.shape), tuple(tw.shape), bool(kw.get("sp_enabled"))))
        return jnp.zeros((int(tw.shape[0]), int(h_all.shape[1])), jnp.bfloat16)

    mesh2 = Mesh(np.array(devs[:2]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh2, P("ep", None)), NamedSharding(mesh2, P("ep", None, None))
    h_in = jax.device_put(jnp.zeros((16, 128), jnp.bfloat16), sh_x)
    tw_in = jax.device_put(jnp.full((16, 4), 0.25, jnp.float32), sh_x)
    ti_in = jax.device_put(jnp.zeros((16, 4), jnp.int32), sh_x)
    w13_in = jax.device_put(jnp.zeros((2, 128, 256), jnp.float8_e4m3fn), sh_e)
    w2_in = jax.device_put(jnp.zeros((2, 128, 128), jnp.float8_e4m3fn), sh_e)
    fake_rs = SimpleNamespace(moe_gmm_local_rs_nodedup=_spy_fused_rs)
    spec_rs = _spec(total_tokens=32, hidden_size=128, moe_inter=128, num_experts=4, topk=4, ep_size=2)
    with patch.object(moe_dispatch, "import_tpu_inference", return_value=fake_rs):
        spmd.shard_map_compat(
            jax,
            lambda hx, wx, ix, w1, w2_: moe_dispatch._run_tpu_inf_gmm_fused_rs(
                MoeForwardInputs(h_local=hx, w13=w1, w2=w2_, topk_weights=wx, topk_ids=ix), spec_rs
            ),
            mesh=mesh2, in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None)), out_specs=P("ep", None),
        )(h_in, tw_in, ti_in, w13_in, w2_in)
    assert seen_rs == [((16, 128), (16, 4), (8, 4), True)]


def test_tpu_inf_moe_lowtok_ep8_passes_zero_experts_start_with_local_routing_table() -> None:
    """Verify local routing_table(loc_ids, wts, e_loc) passes experts_start=0 across ep=8 ranks 0..7."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels import moe_dispatch

    e_loc, ep_size, topk, t_all, h_dim, inter = 32, 8, 8, 16, 128, 256
    num_experts = e_loc * ep_size
    mesh8 = Mesh(np.array(devs[:ep_size]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh8, P("ep", None)), NamedSharding(mesh8, P("ep", None, None))
    sh_s = NamedSharding(mesh8, P("ep", None, None, None))

    h_in = jax.device_put(jnp.ones((t_all, h_dim), jnp.bfloat16), sh_x)
    # Route tokens across all 8 ranks (0..255), specifically exercising ranks 4..7 (exp_start >= 128).
    ti_np = ((np.arange(t_all)[:, None] * 17 + np.arange(topk)[None, :] * e_loc) % num_experts).astype(np.int32)
    tw_np = np.full((t_all, topk), 1.0 / topk, dtype=np.float32)
    ti_in = jax.device_put(jnp.asarray(ti_np), sh_x)
    tw_in = jax.device_put(jnp.asarray(tw_np), sh_x)
    w13_in = jax.device_put(jnp.zeros((num_experts, h_dim, 2 * inter), jnp.float8_e4m3fn), sh_e)
    w2_in = jax.device_put(jnp.zeros((num_experts, inter, h_dim), jnp.float8_e4m3fn), sh_e)
    s13_in = jax.device_put(jnp.ones((num_experts, 1, 1, 2 * inter), jnp.float32), sh_s)
    s2_in = jax.device_put(jnp.ones((num_experts, 1, 1, h_dim), jnp.float32), sh_s)

    seen_rt_e_loc: List[int] = []
    seen_calls: List[tuple[Any, Any, Any, tuple[int, ...], int]] = []

    def _fake_routing_table(loc_ids: Any, wts: Any, n_loc: int) -> Any:
        seen_rt_e_loc.append(int(n_loc))
        lanes = ((int(n_loc) + 127) // 128) * 128
        hits_s = jnp.zeros((int(loc_ids.shape[0]), lanes), dtype=jnp.float32)
        for slot in range(int(loc_ids.shape[1])):
            lid = loc_ids[:, slot]
            valid = (lid >= 0) & (lid < int(n_loc))
            safe_lid = jnp.where(valid, lid, jnp.int32(0))
            hits_s = hits_s.at[jnp.arange(int(loc_ids.shape[0])), safe_lid].add(jnp.where(valid, wts[:, slot], 0.0))
        return hits_s

    def _fake_moe_lowtok(
        h_all: Any, rt_or_lg: Any, w1: Any, _s1: Any, w2_: Any, _s2: Any,
        *, experts_start: Any = 0, topk: Any = None, from_logits: bool = False,
    ) -> Any:
        seen_calls.append((experts_start, topk, from_logits, tuple(rt_or_lg.shape), int(w1.shape[0])))
        gid = experts_start + jnp.arange(int(w1.shape[0]), dtype=jnp.int32)
        oob = jnp.any((gid < 0) | (gid >= int(rt_or_lg.shape[1])))
        safe_gid = jnp.clip(gid, 0, int(rt_or_lg.shape[1]) - 1)
        rank_wt = jnp.sum(rt_or_lg[:, safe_gid], axis=1, keepdims=True)
        return jnp.where(oob, jnp.nan, jnp.broadcast_to(rank_wt.astype(h_all.dtype), h_all.shape))

    fake_lt = SimpleNamespace(routing_table=_fake_routing_table, moe_lowtok=_fake_moe_lowtok)
    spec_lt = _spec(
        model_key="qwen35", phase="decode", dtype="fp8", total_tokens=t_all,
        hidden_size=h_dim, moe_inter=inter, num_experts=num_experts, topk=topk, ep_size=ep_size,
    )
    disp = AdaptiveMoeDispatcher(avail=_ALL_AVAIL)
    assert disp.select(spec_lt).backend == "tpu_inf_moe_lowtok"

    with patch.object(moe_dispatch, "import_tpu_inference", return_value=fake_lt):
        y_out = spmd.shard_map_compat(
            jax,
            lambda hx, wx, ix, w1, s1, w2_, s2: disp.forward(
                MoeForwardInputs(h_local=hx, w13=w1, w2=w2_, s13=s1, s2=s2, topk_weights=wx, topk_ids=ix), spec_lt
            ),
            mesh=mesh8,
            in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None), P("ep", None, None, None)),
            out_specs=P("ep", None),
        )(h_in, tw_in, ti_in, w13_in, s13_in, w2_in, s2_in)

    assert seen_rt_e_loc == [e_loc]
    assert len(seen_calls) == 1
    exp_start_arg, topk_arg, from_logits_arg, rt_shape, n_loc = seen_calls[0]
    assert topk_arg is None and from_logits_arg is False
    assert rt_shape == (t_all, 128) and n_loc == e_loc
    assert int(exp_start_arg) == 0
    y_np = np.asarray(y_out, dtype=np.float32)
    assert y_np.shape == (t_all, h_dim) and np.all(np.isfinite(y_np))
    np.testing.assert_allclose(y_np, 1.0, atol=1e-2)
