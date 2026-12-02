"""CPU + CPU-JAX unit tests for ``rtp_llm.tpu.worker.modules.speculative.dspark``."""
from __future__ import annotations

import json
import numpy as np
import pytest

from _test_helpers import ServerHandle, encode_bf16_wire, require_jax
from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker.modules.speculative import dspark as ds
from rtp_llm.tpu.worker.server import RunnerBase

def _phase_inputs(token_ids, q_lens, seq_lens, block_tables, positions=None, phase=None, hiddens_wire=None, extra=None):
    cu_q = [0]
    for q in q_lens:
        cu_q.append(cu_q[-1] + int(q))
    out = {
        protocol.INPUT_TOKEN_IDS: [int(t) for t in token_ids], protocol.INPUT_SEQ_LENS: [int(s) for s in seq_lens],
        protocol.INPUT_CU_SEQLENS: cu_q, protocol.INPUT_Q_LENS: [int(q) for q in q_lens],
        protocol.INPUT_BLOCK_TABLES: [list(map(int, row)) for row in block_tables], protocol.INPUT_MODE: protocol.MODE_PREFILL,
    }
    for k, v in ((protocol.INPUT_POSITIONS, None if positions is None else [int(p) for p in positions]), (ds.DSPARK_PHASE_KEY, phase), (protocol.MTP_INPUT_SEED_HIDDENS, hiddens_wire)):
        if v is not None:
            out[k] = v
    return {**out, **(extra or {})}

def test_dspark_config_slots_geometry_and_pool_spec(tmp_path) -> None:
    assert ds.DsparkConfig.small_test_config().aux_feature_dim == 64 and ds.DsparkConfig.small_test_config(num_layers=5, target_layer_ids=(0, 2, 5)).aux_feature_dim == 3 * 64
    raw = {"hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9728, "vocab_size": 151936, "num_hidden_layers": 36, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    loaded = ds.DsparkConfig.from_model_dir(str(tmp_path), num_layers=5, target_layer_ids=[3, 17, 29])
    assert (loaded.hidden_size, loaded.num_kv_heads, loaded.head_dim, loaded.aux_feature_dim, loaded.target_layer_ids) == (2560, 8, 128, 3 * 2560, (3, 17, 29))
    assert ds.dspark_commit_row_slots([0, 1, 2, 130], [0, 4], [[0, 1]], 128) == [0, 1, 2, 130]
    assert ds.dspark_commit_row_slots([0, 1, 5, 130], [0, 2, 4], [[0, 1], [2, 3]], 128) == [0, 1, 261, 386] and ds.dspark_commit_row_slots([130], [0, 1], [[5, 7]], 128) == [7 * 128 + 2]
    for args in (([0, 1], [0, 3], [[0, 1]], 128, 4), ([0, 130], [0, 2], [[0]], 128, 4), ([0], [0, 1], [[9]], 128, 4), ([-1], [0, 1], [[0]], 128, 4)):
        with pytest.raises(ValueError):
            ds.dspark_commit_row_slots(*args)
    geo = ds.dspark_phase_geometry(_phase_inputs([7, 8, 9, 10], [3, 1], [5, 40], [[0, 1], [2, 3]]))
    assert (geo.q_lens, geo.cu_q, geo.kv_lens, geo.positions) == ([3, 1], [0, 3, 4], [8, 41], [5, 6, 7, 40]) and ds.DsparkDraftPoolSpec.from_config({}, 128, 8, 128) is None
    spec = ds.DsparkDraftPoolSpec.from_config({"dspark_num_blocks": 16, "dspark_num_layers": 2}, 128, 8, 128)
    assert spec is not None and spec.state()["dspark_enabled"] is True and spec.num_pages == 16 and ds.dspark_target_layer_ids({"dspark_target_layer_ids": [0, 4, 7]}, 8) == [0, 4, 7]
    assert (ds.dspark_query_width(3, True), ds.dspark_query_width(3, False), ds.validate_dspark_phase({ds.DSPARK_PHASE_KEY: ds.DSPARK_PHASE_PROPOSE})) == (3, 4, "propose")
    with pytest.raises(ValueError):
        ds.dspark_target_layer_ids({"dspark_target_layer_ids": [4, 4]}, 8)
    with pytest.raises(ValueError):
        ds.validate_dspark_phase({ds.DSPARK_PHASE_KEY: "bogus"})

def test_dspark_jax_commit_propose_noncausal_and_server_roundtrip() -> None:
    _, jnp, _ = require_jax(1)
    cfg = ds.DsparkConfig.small_test_config(num_layers=2, target_layer_ids=(0, 1))
    w1, w2, w3 = (ds.random_dspark_weights_jax(cfg, seed=s, dtype_str="float32") for s in (11, 11, 12))
    assert np.array_equal(np.asarray(w1["fc"]), np.asarray(w2["fc"])) and not np.array_equal(np.asarray(w1["fc"]), np.asarray(w3["fc"]))
    pool = ds.DsparkJaxPool(2, 8, 4, cfg.num_kv_heads, cfg.head_dim, dtype_str="float32")
    proposer, rng = ds.DsparkJaxProposer(cfg, w1, pool), np.random.default_rng(5)
    feat = jnp.asarray(rng.standard_normal((5, cfg.aux_feature_dim)).astype(np.float32))
    main_x = proposer.commit_forward(_phase_inputs([1, 2, 3, 4, 5], [3, 2], [5, 8], [[0, 1, 2], [3, 4, 5]], positions=[5, 6, 7, 10, 11]), feat)
    np.testing.assert_allclose(np.asarray(main_x), np.asarray(feat @ w1["fc"].T), atol=1e-4)
    assert np.count_nonzero(np.asarray(pool.layers[0])[0, 0]) == 0 and np.count_nonzero(np.asarray(pool.layers[0])[1, 1]) > 0
    with pytest.raises(ValueError):
        proposer.commit_forward(_phase_inputs([1, 2], [2], [0], [[0]]), jnp.zeros((3, cfg.aux_feature_dim)))

    cfg1 = ds.DsparkConfig.small_test_config(num_layers=1, target_layer_ids=(0,))
    w_s, seed_f = ds.random_dspark_weights_jax(cfg1, seed=23, dtype_str="float32"), jnp.asarray(rng.standard_normal((4, cfg1.aux_feature_dim)).astype(np.float32))
    def _run_prop(block):
        pl = ds.DsparkJaxPool(1, 8, 4, cfg1.num_kv_heads, cfg1.head_dim, dtype_str="float32")
        pr = ds.DsparkJaxProposer(cfg1, w_s, pl)
        pr.commit_forward(_phase_inputs([1, 2, 3, 4], [4], [0], [[0, 1]], positions=[0, 1, 2, 3]), seed_f)
        return pl, pr, np.asarray(pr.propose_forward(_phase_inputs(block, [3], [4], [[0, 1]], positions=[4, 5, 6])))
    pl_a, pr_a, out_a = _run_prop([5, 6, 7])
    assert not np.allclose(out_a[0], _run_prop([5, 6, 70])[2][0], atol=1e-4)
    stale = np.asarray(pl_a.layers[0])[1, 1].copy()
    pr_a.commit_forward(_phase_inputs([30, 31], [2], [4], [[0, 1]], positions=[4, 5]), jnp.asarray(rng.standard_normal((2, cfg1.aux_feature_dim)).astype(np.float32)))
    assert not np.allclose(stale, np.asarray(pl_a.layers[0])[1, 1], atol=1e-6)
    with pytest.raises(NotImplementedError, match="dspark_num_blocks"):
        ds.forward_dspark_payload(None, _phase_inputs([21, 90, 91], [3], [0], [[0, 1]], phase=ds.DSPARK_PHASE_PROPOSE))
    assert ds.forward_dspark_payload(proposer, _phase_inputs([1, 2, 3], [3], [0], [[0, 1]], phase=ds.DSPARK_PHASE_COMMIT, hiddens_wire=encode_bf16_wire(rng.standard_normal((3, cfg.aux_feature_dim)).astype(np.float32) * 0.5)))["hidden_states"][2] == [3, cfg.hidden_size]

    class _DsparkRunner(RunnerBase):
        name = "delegating_dspark_runner"
        def init(self) -> None:
            c = ds.DsparkConfig.small_test_config(num_layers=1, target_layer_ids=(0,))
            self._draft = ds.DsparkJaxProposer(c, ds.random_dspark_weights_jax(c, seed=41), ds.DsparkJaxPool(1, 8, 4, c.num_kv_heads, c.head_dim))
        def forward(self, inputs):
            return ds.forward_dspark_payload(self._draft, inputs)
    h = ServerHandle(_DsparkRunner)
    try:
        cli = h.client()
        cli.init({"model_path": "/fake/model"})
        payload = protocol.TensorPayload.from_wire(cli.forward(_phase_inputs([21, 90, 91], [3], [0], [[0, 1]], phase=ds.DSPARK_PHASE_PROPOSE))["hidden_states"])
        payload.validate()
        assert payload.shape == [3, 64] and payload.dtype == "bfloat16"
        cli.close()
    finally:
        h.close()
