# -*- coding: utf-8 -*-
"""8-device CPU-JAX end-to-end PD CP+EP -> DP+EP & disjoint sub-mesh handoff tests across 4 MoE models."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from _test_helpers import cos_sim, dev_ids_of, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.tests.worker import glm53_spmd_ckpt_helper as ghlp

_P_DEVS, _D_DEVS = {0, 1, 2, 3}, {4, 5, 6, 7}
_Q38_STATE_TAGS = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")
_Q38_DRAFT_TAGS = ("draft_kv", "draft_indexer_kv", "draft_indexer_state")


def test_qwen35_pd_cpep_to_dpep_handoff(tmp_path: Path) -> None:
    require_jax(8)
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker.models import qwen35 as q35

    ckpt = qck.write_q35_ckpt(str(tmp_path / "q35"), qck.q35_config(), shards=2)
    base = {
        "model_path": ckpt,
        "conv_state_dtype": "float32",
        "pools": qck.q35_pools(),
        "prefill_token_buckets": [16],
        "decode_buckets": [4],
        "aot_dispatch": True,
    }
    r_ref = q35.Qwen35Runner({**base, "decode_jit": True, "decode_buckets": [1, 4]})
    r_p = q35.Qwen35Runner({
        **base,
        "device_indices": [0, 1, 2, 3],
        "prefill_parallel_mode": "cp_ep",
        "decode_parallel_mode": "single",
        "cp_size": 4,
        "ep_size": 4,
    })
    r_d = q35.Qwen35Runner({
        **base,
        "device_indices": [4, 5, 6, 7],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "dp_ep",
        "dp_size": 4,
        "ep_size": 4,
        "enable_cuda_graph": True,
    })
    for r in (r_ref, r_p, r_d):
        r.init()
    assert dev_ids_of(r_p.kv.layers).issubset(_P_DEVS) and dev_ids_of(r_d.kv.layers).issubset(_D_DEVS)
    cbt = {"linear": [[1]]}
    pre = qck.q35_req(
        [3, 17, 42, 5, 9], [0], [0, 5], [[1, 2]], MODE_PREFILL,
        **{INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [101]},
    )
    assert cos_sim(r_p.forward(dict(pre))["hidden_states"], r_ref.forward(dict(pre))["hidden_states"]) >= 0.999
    r_d.kv_write([1, 2], None, r_p.kv_read([1, 2], None, tag="full"), tag="full")
    r_d.kv_write([1], None, r_p.kv_read([1], None, tag="linear"), tag="linear")
    assert dev_ids_of(r_d.kv.layers).issubset(_D_DEVS)
    for tok, kvl in ((11, 5), (23, 6)):
        dec = qck.q35_req(
            [tok], [kvl], [0, 1], [[1, 2]], MODE_DECODE,
            **{INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [101]},
        )
        assert cos_sim(r_d.forward(dict(dec))["hidden_states"], r_ref.forward(dict(dec))["hidden_states"]) >= 0.999


def test_glm53_pd_cpep_to_dpep_handoff(tmp_path: Path) -> None:
    require_jax(8)
    from rtp_llm.tpu.worker.models import glm53 as g53

    ckpt = ghlp.make_synth_glm53_ckpt(tmp_path / "glm53", form="mixed", n_heads=8)
    base = {
        "model_path": str(ckpt),
        "kv_groups": dict(ghlp.KV_GROUPS),
        "jax_trunk": True,
        "prefill_token_buckets": [8],
        "decode_buckets": [4],
        "aot_dispatch": True,
    }
    r_ref = g53.Glm53Runner({
        **base,
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "decode_buckets": [2],
    })
    r_p = g53.Glm53Runner({
        **base,
        "device_indices": [0, 1, 2, 3],
        "prefill_parallel_mode": "cp_ep",
        "decode_parallel_mode": "single",
        "cp_size": 4,
        "ep_size": 4,
        "kv_pool_layout": "page_sharded",
    })
    r_d = g53.Glm53Runner({
        **base,
        "device_indices": [4, 5, 6, 7],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "dp_ep",
        "dp_size": 4,
        "ep_size": 4,
        "kv_pool_layout": "page_sharded",
        "enable_cuda_graph": True,
    })
    for r in (r_ref, r_p, r_d):
        r.init()
    assert dev_ids_of(r_p.kv_layers("mla_kv")).issubset(_P_DEVS)
    assert dev_ids_of(r_d.kv_layers("mla_kv")).issubset(_D_DEVS)
    pre = {
        INPUT_TOKEN_IDS: [2, 3, 4, 5],
        INPUT_POSITIONS: [0, 1, 2, 3],
        INPUT_CU_SEQLENS: [0, 4],
        "kv_lens": [4],
        INPUT_MODE: MODE_PREFILL,
        INPUT_BLOCK_TABLES: [[0]],
    }
    assert cos_sim(r_p.forward(dict(pre))["hidden_states"], r_ref.forward(dict(pre))["hidden_states"]) >= 0.999
    for tag in ("mla_kv", "indexer_kv"):
        r_d.kv_write([0], None, r_p.kv_read([0], None, tag=tag), tag=tag)
    assert dev_ids_of(r_d.kv_layers("mla_kv")).issubset(_D_DEVS)
    for tok, pos in ((10, 4), (11, 5)):
        dec = {
            INPUT_TOKEN_IDS: [tok],
            INPUT_POSITIONS: [pos],
            INPUT_CU_SEQLENS: [0, 1],
            "kv_lens": [pos + 1],
            INPUT_MODE: MODE_DECODE,
            INPUT_BLOCK_TABLES: [[0]],
        }
        assert cos_sim(r_d.forward(dict(dec))["hidden_states"], r_ref.forward(dict(dec))["hidden_states"]) >= 0.999


def test_kimi_pd_cpep_to_dpep_handoff(tmp_path: Path) -> None:
    require_jax(8)
    import _kimi_test_ckpt as lib
    from rtp_llm.tpu.worker.models import kimi as km

    km.reset_whole_step_caches()
    cdir = tmp_path / "kimi"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "config.json").write_text(json.dumps(lib.tiny_cfg_dict(256)), encoding="utf-8")
    weights = lib.spmd_weights(np.random.default_rng(404), lib.spmd_cfg(hidden_size=256))
    base = {
        "model_path": str(cdir),
        "forward_wiring": True,
        "decode_wiring": True,
        "pools": {"kda_state": {"slots": 8}, "mla_kv": {"num_blocks": 16, "page_tokens": 4}},
        "prefill_token_buckets": [16],
        "decode_buckets": [4],
        "aot_dispatch": True,
    }
    r_ref = km.KimiRunner({
        **base,
        "device_indices": [0, 1],
        "prefill_parallel_mode": "tp_ep",
        "decode_parallel_mode": "tp_ep",
        "tp_size": 2,
        "ep_size": 2,
    })
    r_p = km.KimiRunner({
        **base,
        "device_indices": [0, 1, 2, 3],
        "prefill_parallel_mode": "cp_ep",
        "decode_parallel_mode": "single",
        "cp_size": 4,
        "ep_size": 4,
        "kv_pool_layout": "page_sharded",
    })
    r_d = km.KimiRunner({
        **base,
        "device_indices": [4, 5, 6, 7],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "dp_ep",
        "dp_size": 4,
        "ep_size": 4,
        "kv_pool_layout": "page_sharded",
        "enable_cuda_graph": True,
    })
    for r, ph in ((r_ref, "prefill"), (r_p, "prefill"), (r_d, "decode")):
        r.init()
        r._device_weights = km.KimiDeviceWeights(r._spmd_engine.shard_weights(weights, phase=ph), "test_spmd")
        r.weights_ready = True
    assert dev_ids_of(r_p.kv_layers("mla_kv")).issubset(_P_DEVS)
    assert dev_ids_of(r_d.kv_layers("mla_kv")).issubset(_D_DEVS)
    cbt = {"linear": [[0]]}
    pre = {
        INPUT_TOKEN_IDS: [1, 5, 7, 9],
        INPUT_SEQ_LENS: [0],
        INPUT_CU_SEQLENS: [0, 4],
        INPUT_Q_LENS: [4],
        INPUT_BLOCK_TABLES: [[0, 1]],
        INPUT_CACHE_BLOCK_TABLES: cbt,
        INPUT_MODE: MODE_PREFILL,
        "request_ids": [202],
    }
    assert cos_sim(r_p.forward(dict(pre))["hidden_states"], r_ref.forward(dict(pre))["hidden_states"]) >= 0.999
    r_d.kv_write([0, 1], None, r_p.kv_read([0, 1], None, tag="mla_kv"), tag="mla_kv")
    r_d.kv_write([0], None, r_p.kv_read([0], None, tag="linear"), tag="linear")
    assert dev_ids_of(r_d.kv_layers("mla_kv")).issubset(_D_DEVS)
    for tok, kvl in ((12, 4), (19, 5)):
        dec = {
            INPUT_TOKEN_IDS: [tok],
            INPUT_SEQ_LENS: [kvl],
            INPUT_CU_SEQLENS: [0, 1],
            INPUT_Q_LENS: [1],
            INPUT_BLOCK_TABLES: [[0, 1]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_DECODE,
            "request_ids": [202],
        }
        assert cos_sim(r_d.forward(dict(dec))["hidden_states"], r_ref.forward(dict(dec))["hidden_states"]) >= 0.999


def test_qwen38_pd_cpep_to_dpep_handoff(tmp_path: Path) -> None:
    require_jax(8)
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r

    ckpt = str(tmp_path / "q38")
    qck.write_q38_ckpt(ckpt, qck.q38_config(), seed=11)
    base = {
        "model_path": ckpt,
        "pools": dict(qck.Q38_POOLS),
        "segment_jit": False,
        "prefill_token_buckets": [16],
        "prefill_chunk_tokens": 16,
        "segment_jit_buckets": [4],
        "aot_dispatch": True,
    }
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r_ref = q38r.Qwen38Runner({**base, "decode_jit": False})
        r_p = q38r.Qwen38Runner({
            **base,
            "device_indices": [0, 1, 2, 3],
            "prefill_parallel_mode": "cp_ep",
            "decode_parallel_mode": "single",
            "cp_size": 4,
            "ep_size": 4,
        })
        r_d = q38r.Qwen38Runner({
            **base,
            "device_indices": [4, 5, 6, 7],
            "prefill_parallel_mode": "single",
            "decode_parallel_mode": "dp_ep",
            "dp_size": 4,
            "ep_size": 4,
            "segment_rs": 4,
            "segment_rs_ep": True,
            "segment_rs_alloc": True,
            "enable_cuda_graph": True,
        })
        for r in (r_ref, r_p, r_d):
            r.init()
        assert dev_ids_of(r_p.kv_layers("qsa_kv")).issubset(_P_DEVS)
        assert dev_ids_of(r_d.kv_layers("qsa_kv")).issubset(_D_DEVS)
        assert {int(d.id) for d in r_d._decode_rs._mesh.devices.flat}.issubset(_D_DEVS)
        cbt = {t: [[0]] for t in _Q38_STATE_TAGS}
        pre = {
            INPUT_TOKEN_IDS: list(range(1, 9)),
            INPUT_POSITIONS: list(range(8)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [8],
            INPUT_CU_SEQLENS: [0, 8],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
            "request_ids": [303],
        }
        assert cos_sim(r_p.forward(dict(pre))["hidden_states"], r_ref.forward(dict(pre))["hidden_states"]) >= 0.998
        handoff_tags = ("qsa_kv", "indexer_kv", *_Q38_STATE_TAGS) + (_Q38_DRAFT_TAGS if r_p.mtp_enabled else ())
        for tag in handoff_tags:
            r_d.kv_write([0], None, r_p.kv_read([0], None, tag=tag), tag=tag)
        for tok, kvl in ((5, 8), (6, 9)):
            dec = {
                INPUT_TOKEN_IDS: [tok],
                INPUT_POSITIONS: [kvl],
                INPUT_SEQ_LENS: [kvl],
                INPUT_Q_LENS: [1],
                INPUT_CU_SEQLENS: [0, 1],
                INPUT_BLOCK_TABLES: [[0]],
                INPUT_CACHE_BLOCK_TABLES: cbt,
                INPUT_MODE: MODE_DECODE,
                "request_ids": [303],
            }
            assert cos_sim(r_d.forward(dict(dec))["hidden_states"], r_ref.forward(dict(dec))["hidden_states"]) >= 0.998
