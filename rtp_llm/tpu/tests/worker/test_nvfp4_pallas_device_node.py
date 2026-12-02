# -*- coding: utf-8 -*-
"""Real-TPU7x device parity tests for NVFP4 g16 Pallas GMM, native float4_e2m1fn, EP MoE, and BF16 PLE."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import rel_l2, require_tpu
from rtp_llm.tpu.worker.kernels.nvfp4_moe import (
    NVFP4_GROUP_SIZE,
    concat_gate_up_nvfp4,
    ep_nvfp4_moe_decode,
    ep_nvfp4_moe_prefill,
    fold_nvfp4_g16_scales_np,
    has_native_fp4,
    nvfp4_gmm_ref,
    pack_nvfp4_kn_u8_np,
    pack_nvfp4_to_tpu_rhs,
    pallas_nvfp4_g16_gmm,
)
from rtp_llm.tpu.worker.models.qwen38 import batch_types as qbt
from rtp_llm.tpu.worker.models.qwen38 import weight_patterns
from rtp_llm.tpu.worker.quant.fp8 import encode_e4m3
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device as qple
from rtp_llm.tpu.worker.weights import spec_bind as sbind


def _make_nvfp4_tensor(
    rng: np.random.Generator, shape_nk: Tuple[int, int], *, scale_2_val: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_dim, k_dim = shape_nk
    assert k_dim % NVFP4_GROUP_SIZE == 0
    lo_idx = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
    hi_idx = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
    q_u8 = (lo_idx | (hi_idx << np.uint8(4))).astype(np.uint8)
    ws_u8 = encode_e4m3(rng.uniform(0.05, 1.5, size=(n_dim, k_dim // NVFP4_GROUP_SIZE)).astype(np.float32))
    ws2 = np.array([scale_2_val], dtype=np.float32)
    return q_u8, ws_u8, ws2


def test_tpu7x_pallas_nvfp4_g16_gmm_and_native_fp4_parity() -> None:
    jax, jnp, _ = require_tpu(1)
    rng = np.random.default_rng(20261202)
    num_e, k_dim, n_dim = 4, 640, 256
    group_sizes = np.array([3, 0, 5, 8], dtype=np.int32)
    m_tokens = int(group_sizes.sum())

    w_q_list, s_list = [], []
    for e in range(num_e):
        wq, ws, ws2 = _make_nvfp4_tensor(rng, (n_dim, k_dim), scale_2_val=0.2 + 0.05 * e)
        w_q_list.append(pack_nvfp4_kn_u8_np(wq))
        s_list.append(fold_nvfp4_g16_scales_np(ws, ws2, to_bf16_u16=False))
    w_q_st = np.stack(w_q_list, axis=0)
    s_st = np.stack(s_list, axis=0)
    lhs = rng.normal(0.0, 0.3, size=(m_tokens, k_dim)).astype(np.float32)

    rhs_packed = pack_nvfp4_to_tpu_rhs(jnp.asarray(w_q_st), allow_native_fp4=True)
    if has_native_fp4(jnp):
        assert rhs_packed.dtype == jnp.float4_e2m1fn

    ref_out = np.asarray(
        jax.device_get(
            nvfp4_gmm_ref(
                jnp.asarray(lhs, jnp.bfloat16),
                jnp.asarray(w_q_st),
                jnp.asarray(s_st),
                jnp.asarray(group_sizes),
                out_dtype=jnp.float32,
            )
        )
    )
    pallas_out = np.asarray(
        jax.device_get(
            pallas_nvfp4_g16_gmm(
                jnp.asarray(lhs, jnp.bfloat16),
                rhs_packed,
                jnp.asarray(s_st),
                jnp.asarray(group_sizes),
                out_dtype=jnp.float32,
            )
        )
    )
    assert pallas_out.shape == (m_tokens, n_dim)
    assert np.all(np.isfinite(pallas_out))
    assert rel_l2(pallas_out, ref_out) < 2e-2


def test_tpu7x_ep_nvfp4_moe_prefill_decode_and_bf16_ple_device_lookup(tmp_path: Path) -> None:
    jax, jnp, devs = require_tpu(1)
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(20261203)
    hidden, inter, sh_inter, num_e, topk, n_tok = 256, 640, 128, 4, 2, 8
    cfg = qck.q38_nvfp4_config(
        _text={
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": sh_inter,
            "num_experts": num_e,
            "num_experts_per_tok": topk,
        }
    )

    w13_q_list, s13_list, w2_q_list, s2_list = [], [], [], []
    for e in range(num_e):
        gw, gs, gs2 = _make_nvfp4_tensor(rng, (inter, hidden), scale_2_val=0.2 + 0.03 * e)
        uw, us, us2 = _make_nvfp4_tensor(rng, (inter, hidden), scale_2_val=0.35)
        dw, ds, ds2 = _make_nvfp4_tensor(rng, (hidden, inter), scale_2_val=0.25)
        w13_q, s13 = concat_gate_up_nvfp4(gw, gs, gs2, uw, us, us2, to_bf16_u16=False)
        w13_q_list.append(w13_q)
        s13_list.append(s13)
        w2_q_list.append(pack_nvfp4_kn_u8_np(dw))
        s2_list.append(fold_nvfp4_g16_scales_np(ds, ds2, to_bf16_u16=False))

    moe_w = qbt.MoeLayerWeights(
        gate=jnp.asarray(rng.normal(0.0, 0.2, (num_e, hidden)), jnp.float32),
        experts={},
        shared=(
            jnp.asarray(rng.normal(0.0, 0.15, (sh_inter, hidden)), jnp.bfloat16),
            jnp.asarray(rng.normal(0.0, 0.15, (sh_inter, hidden)), jnp.bfloat16),
            jnp.asarray(rng.normal(0.0, 0.15, (hidden, sh_inter)), jnp.bfloat16),
        ),
        shared_gate=jnp.asarray(rng.normal(0.0, 0.2, (1, hidden)), jnp.float32),
    )
    w13_t = pack_nvfp4_to_tpu_rhs(jnp.asarray(np.stack(w13_q_list, axis=0)), allow_native_fp4=True)
    w2_t = pack_nvfp4_to_tpu_rhs(jnp.asarray(np.stack(w2_q_list, axis=0)), allow_native_fp4=True)
    s13_t = jnp.asarray(np.stack(s13_list, axis=0))
    s2_t = jnp.asarray(np.stack(s2_list, axis=0))
    x = jnp.asarray(rng.normal(0.0, 0.3, (n_tok, hidden)), jnp.bfloat16)

    pre_out = np.asarray(
        jax.device_get(
            ep_nvfp4_moe_prefill(
                jnp, lax, cfg, moe_w, w13_t, w2_t, s13_t, s2_t, x, ep_axis="b", ep_size=1, sharded_tokens=False
            )
        )
    )
    dec_out = np.asarray(
        jax.device_get(
            ep_nvfp4_moe_decode(
                jnp, lax, cfg, moe_w, w13_t, w2_t, s13_t, s2_t, x, ep_axis="b", ep_size=1, sharded_tokens=False
            )
        )
    )
    assert pre_out.shape == (n_tok, hidden) and np.all(np.isfinite(pre_out))
    assert rel_l2(pre_out, dec_out) < 1e-2

    # Real TPU7x BF16 PleTableDevice sharded lookup parity.
    ple_cfg = qck.q38_nvfp4_config()
    raw, _ = qck.build_q38_nvfp4_raw_ckpt(ple_cfg, seed=47)
    ckpt_dir = qck.write_q38_raw_safetensors(
        str(tmp_path / "tpu_bf16_ple"),
        raw,
        write_index=True,
        cfg=ple_cfg,
        quantization_config=qck.NVFP4_QCFG,
    )
    use_devs = devs[: min(4, len(devs))]
    n_ranks = len(use_devs)
    refs = weight_patterns.load_shard_refs(ckpt_dir)
    ple_lyr = ple_cfg.ple_layers[0]
    put = sbind.DevicePutFace(jax, lax, jnp, use_devs)
    tbl_dev = qple.stream_ple_table_to_device(
        ckpt_dir, refs, ple_cfg, ple_lyr, use_devs, put, verify=True, ple_dtype="BF16"
    )
    assert tbl_dev.ple_dtype == "BF16" and len(tbl_dev.shards) == n_ranks

    mesh = Mesh(np.asarray(use_devs, dtype=object), ("b",))
    sh_tbl = jax.make_array_from_single_device_arrays(
        (n_ranks, tbl_dev.packed_rows_per_rank, tbl_dev.packed_cols),
        NamedSharding(mesh, P("b")),
        list(tbl_dev.shards),
    )
    ids_np = np.arange(n_ranks * 4, dtype=np.int32).reshape(n_ranks, 2, 2) % tbl_dev.num_rows
    hids = jax.device_put(jnp.asarray(ids_np), NamedSharding(mesh, P("b")))
    got = np.asarray(
        jax.device_get(
            jax.jit(
                spmd_mesh.shard_map_compat(
                    jax,
                    lambda t_s, id_l: qple.sharded_ple_lookup_body(
                        jnp,
                        lax,
                        t_s,
                        id_l[0],
                        1.0,
                        rows_per_rank=tbl_dev.rows_per_rank,
                        pack_rows=tbl_dev.pack_rows,
                        head_dim=tbl_dev.head_dim,
                        axis_name="b",
                        n_ranks=n_ranks,
                        ple_dtype="BF16",
                    )[None, :, :],
                    mesh=mesh,
                    in_specs=(P("b"), P("b")),
                    out_specs=P("b"),
                )
            )(sh_tbl, hids)
        )
    )
    want = tbl_dev.dequant_rows(ids_np.reshape(-1)).reshape(n_ranks, 2, 2 * tbl_dev.head_dim)
    np.testing.assert_allclose(got, want, atol=2e-2, rtol=2e-2)
