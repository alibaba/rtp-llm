# -*- coding: utf-8 -*-
"""TPU device probe for DP+EP decode + AOT + async(2) + token subst + MTP/DSpARK aux."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from _test_helpers import cos_sim, decode_bf16_wire as _unwire_bf16, make_qwen3_tiny, require_tpu
from rtp_llm.tpu.protocol import AUX_HIDDEN_STATES_KEY, INPUT_CAPTURE_AUX_HIDDEN, attach_aux_hidden_states
from rtp_llm.tpu.worker.models import qwen3 as q3
from rtp_llm.tpu.worker.modules.speculative import dspark as ds
from rtp_llm.tpu.worker.runtime import aot_compile as aot, async_chain as ad, runner_base as rb, spmd_mesh as spmd


class _TpuAsyncSubstRunner(rb.GenericAsyncRunnerMixin):
    def __init__(self, eng: q3.Qwen3SpmdEngine) -> None:
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.eng = eng
        self._rep_sh = NamedSharding(eng.decode_mesh, P())
        self._init_async_runner(
            {"async_max_in_flight": 2, "async_token_subst": True},
            chain_name="tpu_trio_probe",
            capacity=16,
            row_width=1,
        )
        self.ensure_future_token_map(sharding_or_device=self._rep_sh)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, ad.ForwardMeta]:
        import jax
        import jax.numpy as jnp

        tids_in = np.asarray(inputs["token_ids"], dtype=np.int32)
        if np.any(tids_in < 0):
            resolved = np.asarray(
                jax.device_get(self.resolve_device_input_ids(jax.device_put(jnp.asarray(tids_in, jnp.int32), self._rep_sh))),
                np.int32,
            )
        else:
            resolved = tids_in
        tids = [int(t) for t in resolved]
        cap = bool(inputs[INPUT_CAPTURE_AUX_HIDDEN] if INPUT_CAPTURE_AUX_HIDDEN in inputs else False)
        res = self.eng.decode(
            tids,
            [int(p) for p in inputs["positions"]],
            [int(s) + 1 for s in inputs["seq_lens"]],
            [[int(b) for b in r] for r in inputs["block_tables"]],
            len(inputs["seq_lens"]),
            return_aux=cap,
        )
        hid, aux = res if cap else (res, None)
        if "slot_indices" in inputs and inputs["slot_indices"] is not None:
            self.update_device_future_map(
                jax.device_put(jnp.asarray(inputs["slot_indices"], jnp.int32), self._rep_sh),
                jnp.argmax(jnp.asarray(hid, jnp.float32) @ self.eng.dec_w.embed.T, axis=-1).astype(jnp.int32),
                sharding_or_device=self._rep_sh,
            )
        return hid, aux, ad.make_forward_meta(len(tids), int(hid.shape[0]), int(hid.shape[1]), mode="DECODE")


def test_tpu_dpep_decode_aot_async_subst_and_dspark_aux() -> None:
    """Verify DP+EP bucketed AOT parity, async(2) token substitution, and DSpARK/MTP aux propagation on 4 TPUs."""
    jax, jnp, devs4 = require_tpu(4)
    from jax.sharding import NamedSharding, PartitionSpec as P

    # 1. DP+EP bucketed AOT decode parity
    mode_cfg = spmd.resolve_parallel_mode(
        {"prefill_parallel_mode": "cp_ep", "decode_parallel_mode": "dp_ep", "cp_size": 4, "dp_size": 4, "ep_size": 4},
        is_moe=True,
        visible_devices=4,
    )
    mesh, rng = spmd.build_decode_mesh(mode_cfg, devs4[:4]), np.random.default_rng(771)
    dp_n, hidden, n_exp, top_k, ppr, pdim = 4, 16, 4, 2, 4, 16
    kv_pool = rng.normal(scale=0.3, size=(dp_n, ppr, pdim)).astype(np.float32)
    w_q = rng.normal(scale=0.25, size=(hidden, hidden)).astype(np.float32)
    e_w1, e_w2 = (rng.normal(scale=0.2, size=(n_exp, hidden, hidden)).astype(np.float32) for _ in range(2))
    weights = {
        "wq": jax.device_put(w_q, NamedSharding(mesh, P())),
        **{k: jax.device_put(a, NamedSharding(mesh, P("dp", None, None))) for k, a in (("kv", kv_pool), ("w1", e_w1), ("w2", e_w2))},
    }
    traces, disp = [0], aot.AotDispatcher()

    def _compile_bucket():
        def _body(xl, lpl, wil, iil, wql, kvl, w1l, w2l):
            kv_sel = kvl[0, lpl]
            attn = xl + jax.nn.sigmoid(jnp.sum((xl @ wql) * kv_sel, axis=-1, keepdims=True)) * kv_sel

            def _loc(hf, wf, if_, rk):
                return sum(
                    (jnp.tanh(hf @ w1l[0]) @ w2l[0]) * (wf[:, s : s + 1] * (if_[:, s] == rk).astype(jnp.float32)[:, None])
                    for s in range(top_k)
                )

            return spmd.ep_moe_allgather_psum_scatter(attn, wil, iil, _loc, "dp")

        mapped = spmd.shard_map_compat(
            jax, _body, mesh=mesh,
            in_specs=(P("dp", None), P("dp"), P("dp", None), P("dp", None), P(), P("dp", None, None), P("dp", None, None), P("dp", None, None)),
            out_specs=P("dp", None),
        )

        def _jfn(x_a, lp_a, wi_a, ii_a, st):
            traces[0] += 1
            return mapped(x_a, lp_a, wi_a, ii_a, st["wq"], st["kv"], st["w1"], st["w2"])

        return jax.jit(_jfn)

    compiled = {b: _compile_bucket() for b in (4, 8)}
    for b in (4, 8):
        for _ in range(3):
            x_np = rng.normal(scale=0.4, size=(b, hidden)).astype(np.float32)
            lp_np = rng.integers(0, ppr, size=(b,), dtype=np.int32)
            topk_ids = rng.integers(0, n_exp, size=(b, top_k), dtype=np.int32)
            raw_w = np.exp(rng.normal(size=(b, top_k)).astype(np.float32))
            topk_wts = (raw_w / np.sum(raw_w, axis=-1, keepdims=True)).astype(np.float32)
            head = tuple(
                jax.device_put(a, NamedSharding(mesh, p))
                for a, p in ((x_np, P("dp", None)), (lp_np, P("dp")), (topk_wts, P("dp", None)), (topk_ids, P("dp", None)))
            )
            got = np.asarray(jax.device_get(disp.call(("dp_ep", b), compiled[b], head, weights, ())), np.float32)
            q_ref, ref = x_np @ w_q, np.zeros_like(x_np)
            for row in range(b):
                kv_v = kv_pool[spmd.dp_kv_rank_for_slot(row, batch_bucket=b, dp_size=dp_n), lp_np[row]]
                a_r = x_np[row] + (1.0 / (1.0 + np.exp(-np.dot(q_ref[row], kv_v)))) * kv_v
                for s in range(top_k):
                    ref[row] += topk_wts[row, s] * (np.tanh(a_r @ e_w1[int(topk_ids[row, s])]) @ e_w2[int(topk_ids[row, s])])
            assert cos_sim(got, ref) >= 0.99
    assert traces[0] == 2 and disp.stats()["aot_calls"] == 4 and disp.stats()["capture_failures"] == 0

    # 2. Async token substitution & DSpARK/MTP aux propagation
    cfg, raw_w = make_qwen3_tiny(num_layers=2, num_heads=8, num_kv_heads=4, head_dim=8, vocab_size=64, max_position_embeddings=128, seed=55, embed_scale=0.2)
    eng = q3.Qwen3SpmdEngine(
        cfg, raw_w,
        {
            "prefill_parallel_mode": "cp", "decode_parallel_mode": "dp", "cp_size": 4, "dp_size": 4,
            "prefill_token_buckets": [8], "decode_buckets": [4], "aot_dispatch": True,
            "enable_cuda_graph": True, "dspark_target_layer_ids": [0, 1],
        },
        devices=devs4[:4], pages_per_rank=8, page_size=16,
    )
    eng.warmup()
    eng.prefill([1, 2, 3, 4], [0, 1, 2, 3], [0, 4], [0], [[0]], 1)
    runner = _TpuAsyncSubstRunner(eng)
    runner.update_device_future_map(
        jax.device_put(jnp.asarray([0, 1], jnp.int32), runner._rep_sh),
        jax.device_put(jnp.asarray([17, 23], jnp.int32), runner._rep_sh),
        sharding_or_device=runner._rep_sh,
    )
    ph0 = int(runner.token_substitutor.layout.placeholder(0))
    ph1 = int(runner.token_substitutor.layout.placeholder(1))
    assert (ph0, ph1) == (-1, -2)
    h1 = runner.submit_async({"token_ids": [ph0, ph1], "positions": [4, 4], "seq_lens": [4, 4], "block_tables": [[0], [1]], "slot_indices": [0, 1], INPUT_CAPTURE_AUX_HIDDEN: True})
    h2 = runner.submit_async({"token_ids": [ph0, 9], "positions": [5, 5], "seq_lens": [5, 5], "block_tables": [[0], [1]], "slot_indices": [0, 1], INPUT_CAPTURE_AUX_HIDDEN: True})
    ack1, ack2 = runner.fetch_async(h1, block=True), runner.fetch_async(h2, block=True)
    assert ack1["ready"] and ack2["ready"] and _unwire_bf16(ack1[AUX_HIDDEN_STATES_KEY]).shape == (2, 2 * cfg.hidden_size)
    runner.async_chain.reset()
    assert eng.aot is not None and eng.aot.stats()["aot_calls"] >= 2 and eng.aot.stats()["capture_failures"] == 0

    hid_dp, aux_dp = eng.decode([11, 13], [4, 4], [5, 5], [[0], [1]], 2, return_aux=True)
    aux_np = np.asarray(jax.device_get(aux_dp), np.float32)
    d_cfg = ds.DsparkConfig.small_test_config(hidden=cfg.hidden_size, heads=cfg.num_heads, kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim, inter=cfg.intermediate_size, vocab=cfg.vocab_size, num_layers=2, target_layer_ids=(0, 1))
    d_prop = ds.DsparkJaxProposer(d_cfg, ds.random_dspark_weights_jax(d_cfg, seed=5, include_embed=False), ds.DsparkJaxPool(2, 8, 16, cfg.num_kv_heads, cfg.head_dim), embed_weight=raw_w["embed"])
    c_out = d_prop.commit_forward({"token_ids": [1, 2, 3, 4], "positions": [0, 1, 0, 1], "cu_seqlens": [0, 2, 4], "seq_lens": [0, 0], "q_lens": [2, 2], "block_tables": [[0, 1], [2, 3]], "mode": "prefill"}, np.repeat(aux_np, 2, axis=0))
    p_out = d_prop.propose_forward({"token_ids": [5, 6, 7, 8], "positions": [2, 3, 2, 3], "cu_seqlens": [0, 2, 4], "seq_lens": [2, 2], "q_lens": [2, 2], "block_tables": [[0, 1], [2, 3]], "mode": "prefill"})
    assert tuple(c_out.shape) == (4, cfg.hidden_size) and tuple(p_out.shape) == (4, cfg.hidden_size)
    assert attach_aux_hidden_states({}, ad.hidden_to_wire(np.asarray(jax.device_get(hid_dp)), 2))[AUX_HIDDEN_STATES_KEY] is not None
