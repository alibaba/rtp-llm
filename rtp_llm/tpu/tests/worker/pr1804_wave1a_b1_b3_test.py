# -*- coding: utf-8 -*-
"""Unit tests for PR #1804 Wave 1A fixes (Batches B2 + B3)."""

from __future__ import annotations

import importlib
import json
import sys
import types

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MM_EXTRA_INPUT,
    INPUT_MM_FEATURE_LOCS,
    INPUT_MM_FEATURES,
    INPUT_MROPE_POSITIONS,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TEXT_TOKENS_MASK,
    INPUT_TOKEN_IDS,
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
    WorkerRequestError,
)
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import multimodal as mm_mod
from rtp_llm.tpu.worker.modules.base import rope
from rtp_llm.tpu.worker.modules.moe import ep_moe
from rtp_llm.tpu.worker.modules.speculative import dspark, mtp, mtp_mixin
from rtp_llm.tpu.worker.quant import mxfp, tuned_v7


def _wire_arr(arr: np.ndarray) -> tuple[bytes, str, list[int]]:
    dt = "float32" if arr.dtype == np.float32 else str(arr.dtype)
    return np.ascontiguousarray(arr).tobytes(), dt, [int(d) for d in arr.shape]


def test_kernels_init_unknown_attr_raises_attribute_error() -> None:
    pkgs = [
        "rtp_llm.tpu.worker.kernels",
        "rtp_llm.tpu.worker.kernels.dsv4",
        "rtp_llm.tpu.worker.kernels.fp8",
        "rtp_llm.tpu.worker.kernels.fp8.quantized_matmul",
        "rtp_llm.tpu.worker.kernels.glm53",
        "rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense",
        "rtp_llm.tpu.worker.kernels.gmm",
        "rtp_llm.tpu.worker.kernels.gmm.sparse_core",
        "rtp_llm.tpu.worker.kernels.kda.vtt",
        "rtp_llm.tpu.worker.kernels.moe_decode",
        "rtp_llm.tpu.worker.kernels.mxfp_moe",
        "rtp_llm.tpu.worker.kernels.nvfp4_moe",
        "rtp_llm.tpu.worker.kernels.rpa_v3",
    ]
    for pkg in pkgs:
        mod = importlib.import_module(pkg)
        with pytest.raises(AttributeError):
            mod.__getattr__("__definitely_missing_pr1804_symbol__")


def test_tuned_v7_clamp_activation_and_lookup() -> None:
    assert tuned_v7.is_supported_activation("silu") is True
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp") is True
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp:5.0") is True
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp:0.0") is False
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp:-2.5") is False
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp:nan") is False
    assert tuned_v7.is_supported_activation("silu_and_mul_with_clamp:inf") is False
    assert tuned_v7.is_supported_activation("silu_and_mul") is False
    assert tuned_v7.is_supported_activation("gelu") is True
    assert tuned_v7.is_supported_activation("unknown_act") is False
    assert tuned_v7.lookup(16, 3072, 4096, "float8_e4m3fn", "float8_e4m3fn") == (16, 1536, 4096)
    assert tuned_v7.lookup(16, 99999, 4096, "float8_e4m3fn", "float8_e4m3fn") is None


def test_mxfp_validate_and_clamp_parse() -> None:
    valid_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
        "weight_block_size": [32, 32],
    }
    assert mxfp.validate_quantization_config(valid_cfg) is None
    with pytest.raises(ValueError):
        mxfp.validate_quantization_config({"quant_method": "fp8"})
    assert mxfp.parse_clamp_limit("silu_and_mul_with_clamp:7.0") == 7.0
    assert mxfp.parse_clamp_limit("silu_and_mul_with_clamp") == mxfp.DEFAULT_SILU_CLAMP_LIMIT
    with pytest.raises(ValueError):
        mxfp.parse_clamp_limit("silu_and_mul")


def test_spmd_ep_w4a8_prefill_cpu_jax() -> None:
    jax, jnp, _ = require_jax()
    from jax.experimental import shard_map
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.mxfp_moe import spmd_ep_w4a8

    mesh = Mesh(np.array([jax.devices()[0]]), ("ep",))
    rng = np.random.default_rng(7)
    t_loc, hidden, inter, n_exp = 4, 128, 64, 2
    h_loc = jnp.asarray(rng.normal(scale=0.1, size=(t_loc, hidden)).astype(np.float32), jnp.bfloat16)
    topk_w = jnp.asarray([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]], jnp.float32)
    topk_ids = jnp.asarray([[0, 1], [1, 0], [0, 1], [1, 0]], jnp.int32)
    w13 = jnp.asarray(rng.normal(scale=0.1, size=(n_exp, hidden, 2 * inter)), jnp.float8_e4m3fn)
    w2 = jnp.asarray(rng.normal(scale=0.1, size=(n_exp, inter, hidden)), jnp.float8_e4m3fn)
    s13 = jnp.ones((n_exp, 1, 1, 2 * inter), jnp.float32)
    s2 = jnp.ones((n_exp, 1, 1, hidden), jnp.float32)

    fn = shard_map.shard_map(
        lambda h, w, ids, _w13, _s13, _w2, _s2: spmd_ep_w4a8.ep_moe_w4a8_prefill(
            h, w, ids, _w13, _s13, _w2, _s2, ep_axis="ep", ep_size=1, activation="silu",
            min_cap=128, use_sc_gather=False, use_sc_reduce=False,
        ),
        mesh=mesh,
        in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None), P("ep", None, None, None)),
        out_specs=P("ep", None),
        check_rep=False,
    )
    out = fn(h_loc, topk_w, topk_ids, w13, s13, w2, s2)
    assert tuple(out.shape) == (t_loc, hidden)
    assert out.dtype == jnp.bfloat16


def test_ep_moe_lowtok_pack_logits_ag_returns_2d_logits() -> None:
    jax, jnp, _ = require_jax()
    from jax.experimental import shard_map
    from jax.sharding import Mesh, PartitionSpec as P
    import rtp_llm.tpu.worker.kernels.moe_decode as moe_dec_pkg

    captured = {}

    def _fake_lowtok(rank, h_all, w13, w2, s13, s2, sw1, sw1s, sw2, sw2s, sg_w, **kw):
        captured["router_logits_shape"] = tuple(int(d) for d in kw["router_logits"].shape)
        captured["h_all_shape"] = tuple(int(d) for d in h_all.shape)
        return h_all

    fake_lowtok_mod = types.ModuleType("rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused")
    fake_lowtok_mod.fused_moe_decode_lowtok = _fake_lowtok
    old_mod = sys.modules["rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused"] if "rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused" in sys.modules else None
    sys.modules["rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused"] = fake_lowtok_mod
    try:
        mesh = Mesh(np.array([jax.devices()[0]]), ("ep",))
        h_loc = jnp.ones((2, 128), jnp.bfloat16)
        logits_loc = jnp.ones((2, 4), jnp.float32)
        w13 = jnp.ones((2, 128, 128), jnp.float8_e4m3fn)
        w2 = jnp.ones((2, 64, 128), jnp.float8_e4m3fn)
        s13 = jnp.ones((2, 1, 1, 128), jnp.float32)
        s2 = jnp.ones((2, 1, 1, 128), jnp.float32)
        sw1 = jnp.ones((128, 128), jnp.float8_e4m3fn)
        sw1s = jnp.ones((1, 128), jnp.float32)
        sw2 = jnp.ones((64, 128), jnp.float8_e4m3fn)
        sw2s = jnp.ones((1, 128), jnp.float32)
        fn = shard_map.shard_map(
            lambda r, h, lg, _w13, _w2, _s13, _s2, _sw1, _sw1s, _sw2, _sw2s: ep_moe.lowtok_ep_moe_decode_shared(
                r[0], h, lg, _w13, _w2, _s13, _s2, _sw1, _sw1s, _sw2, _sw2s, None,
                topk=2, ep_axis="ep", ep_size=1, n_loc_experts=2, pack_logits_ag=True,
            ),
            mesh=mesh,
            in_specs=(P("ep"), P("ep", None), P("ep", None), P("ep", None, None), P("ep", None, None), P("ep", None, None, None), P("ep", None, None, None), P(), P(), P(), P()),
            out_specs=P("ep", None),
            check_rep=False,
        )
        out = fn(jnp.asarray([0], jnp.int32), h_loc, logits_loc, w13, w2, s13, s2, sw1, sw1s, sw2, sw2s)
        assert tuple(out.shape) == (2, 128)
        assert captured["h_all_shape"] == (2, 128)
        assert captured["router_logits_shape"] == (2, 4)
        assert moe_dec_pkg.__name__ == "rtp_llm.tpu.worker.kernels.moe_decode"
    finally:
        if old_mod is None:
            sys.modules.pop("rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused", None)
        else:
            sys.modules["rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused"] = old_mod


def test_mla_dsa_streamindex_topk_defaults_and_split_masked_dense() -> None:
    jax, jnp, _ = require_jax()

    captured_topk = {}

    def _fake_streamindex(q, iw, ckv, seq_lens, page_indices, cu_q_lens, distribution, **kw):
        captured_topk["kw"] = kw
        return jnp.zeros((q.shape[0], kw["k"]), jnp.int32)

    fake_dsv4 = types.ModuleType("rtp_llm.tpu.worker.kernels.dsv4")
    fake_dsv4.streamindex_topk = _fake_streamindex
    old_dsv4 = sys.modules["rtp_llm.tpu.worker.kernels.dsv4"] if "rtp_llm.tpu.worker.kernels.dsv4" in sys.modules else None
    sys.modules["rtp_llm.tpu.worker.kernels.dsv4"] = fake_dsv4
    try:
        q = jnp.ones((8, 64, 128), jnp.bfloat16)
        out_tk = mla_dsa.mla_sparse_topk_select(
            k=2048, use_tpu=True, q=q, indexer_weights=jnp.ones((8, 64), jnp.float32),
            cache_kv=jnp.ones((2, 64, 128), jnp.uint8), seq_lens=jnp.asarray([8], jnp.int32),
            page_indices=jnp.asarray([0, 1], jnp.int32), cu_q_lens=jnp.asarray([0, 8], jnp.int32),
            distribution=jnp.asarray([0, 0, 1], jnp.int32),
        )
        assert tuple(out_tk.shape) == (8, 2048)
        assert captured_topk["kw"]["k"] == 2048
        assert captured_topk["kw"]["compression_ratio"] == 1
        assert captured_topk["kw"]["num_kv_pages_per_block"] == (1, 1, 1)
        assert captured_topk["kw"]["num_queries_per_block"] == (8, 8, 8)
        assert captured_topk["kw"]["kv_layout"] == "head_along_sublane"
    finally:
        if old_dsv4 is None:
            sys.modules.pop("rtp_llm.tpu.worker.kernels.dsv4", None)
        else:
            sys.modules["rtp_llm.tpu.worker.kernels.dsv4"] = old_dsv4

    split_calls = {"sparse_lse": [], "md_seq_starts": []}

    def _fake_prepare_q(q_in):
        return jnp.pad(q_in, ((0, 0), (0, 0), (0, 64)))

    def _fake_prepare_gather(topk_indices, page_indices, cu_q_lens, *, page_size, total_num_pages):
        n_tok, k_dim = int(topk_indices.shape[0]), int(topk_indices.shape[1])
        return jnp.ones((n_tok,), jnp.int32), jnp.zeros((n_tok, k_dim), jnp.int32)

    def _fake_sparse_chunk(q_in, *, lse, start_pos, end_pos, token_end, **kw):
        split_calls["sparse_lse"].append(lse)
        rows = jnp.arange(q_in.shape[0], dtype=jnp.int32)
        mask = (rows >= start_pos) & (rows < end_pos) & (rows < token_end)
        return jnp.where(mask[:, None, None], jnp.full_like(q_in, 3.0), q_in)

    def _fake_masked_dense(q_in, nope, rope_c, seq_lens, topk_idx, page_idx, cu_q, dist, *, sequence_start=None, **kw):
        split_calls["md_seq_starts"].append(sequence_start is not None)
        rows = jnp.arange(q_in.shape[0], dtype=jnp.int32)
        if sequence_start is None:
            return jnp.full_like(q_in, 7.0)
        split_tok = cu_q[sequence_start]
        # Overwrite prefix with 9.0 and scale suffix from q_in so caller must both
        # preserve qf suffix (1.0 -> 7.0) and keep qf prefix (3.0) over 9.0!
        return jnp.where((rows < split_tok)[:, None, None], jnp.full_like(q_in, 9.0), q_in * 7.0)

    fake_sp = types.ModuleType("rtp_llm.tpu.worker.kernels.glm53.mla.sparse.kernel")
    fake_sp.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 16
    fake_sp.prepare_q_inputs = _fake_prepare_q
    fake_sp.prepare_gather_indices = _fake_prepare_gather
    fake_sp.sparse_attention_chunk = _fake_sparse_chunk
    fake_sp.sparse_ragged_paged_attention = lambda q_in, *a, **k: q_in
    fake_md = types.ModuleType("rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense.kernel")
    fake_md.masked_dense_ragged_paged_attention = _fake_masked_dense
    fake_glm_sp = types.ModuleType("rtp_llm.tpu.worker.kernels.glm53.mla.sparse")
    fake_glm_sp.kernel = fake_sp
    fake_glm_md = types.ModuleType("rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense")
    fake_glm_md.kernel = fake_md

    saved_mods = {}
    targets = {
        "rtp_llm.tpu.worker.kernels.glm53.mla.sparse": fake_glm_sp,
        "rtp_llm.tpu.worker.kernels.glm53.mla.sparse.kernel": fake_sp,
        "rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense": fake_glm_md,
        "rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense.kernel": fake_md,
    }
    for name, mod in targets.items():
        saved_mods[name] = sys.modules[name] if name in sys.modules else None
        sys.modules[name] = mod
    try:
        # 576 tokens total (>= MASKED_DENSE_MIN_TOKEN_BUCKET=512):
        # seq0 has 8 tok (kv=7000 > 6144 -> sparse prefix), seq1 has 568 tok (kv=1024 <= 2048 -> masked_dense suffix)
        n_tok = 576
        q_op = jnp.ones((n_tok, 64, 576), jnp.bfloat16)
        cu_q = jnp.asarray([0, 8, n_tok], jnp.int32)
        seq_lens = jnp.asarray([7000, 1024], jnp.int32)
        dist = jnp.asarray([0, 0, 2], jnp.int32)
        # page_size=1024 -> sc_nope [pages, 1024, 128] u32, sc_rope [pages, 256, 128] u32
        nope = jnp.zeros((4, 1024, 128), jnp.uint32)
        rope_c = jnp.zeros((4, 256, 128), jnp.uint32)
        topk_idx = jnp.zeros((n_tok, 2048), jnp.int32)
        page_idx = jnp.zeros((16,), jnp.int32)
        out = mla_dsa.mla_split_q_dispatch(
            q_op, nope, rope_c, topk_idx, page_idx, cu_q, dist,
            sm_scale=0.1, seq_lens=seq_lens, masked_dense_enabled=True,
        )
        assert tuple(out.shape) == (n_tok, 64, 576)
        assert len(split_calls["sparse_lse"]) > 0
        assert all(v is None for v in split_calls["sparse_lse"])
        assert True in split_calls["md_seq_starts"]
        assert np.allclose(np.asarray(out[:8, 0, 0], dtype=np.float32), 3.0)
        assert np.allclose(np.asarray(out[8:, 0, 0], dtype=np.float32), 7.0)
    finally:
        for name, old in saved_mods.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def test_mtp_commit_multimodal_guard_and_forwarding() -> None:
    calls = []

    class _MmProposer:
        def commit(self, acc, paired, tables, kv_lens, *, mm_features=None, mm_feature_locs=None):
            calls.append(("commit", mm_features, mm_feature_locs))
            return mtp.MtpCommitResult(paired, [1], paired[:1])

        def commit_and_propose(self, acc, paired, tables, kv_lens, num_tokens, *, mm_features=None, mm_feature_locs=None):
            calls.append(("round", num_tokens, mm_features, mm_feature_locs))
            return mtp.MtpRoundResult(paired, [1], paired[:1], np.asarray([[2]], np.int32), np.zeros((1, 4), np.float32), [2])

    class _TextOnlyProposer:
        def commit(self, acc, paired, tables, kv_lens):
            calls.append(("text_commit", len(acc)))
            return mtp.MtpCommitResult(paired, [1], paired[:1])

        def commit_and_propose(self, acc, paired, tables, kv_lens, num_tokens):
            calls.append(("text_round", num_tokens))
            return mtp.MtpRoundResult(paired, [1], paired[:1], np.asarray([[2]], np.int32), np.zeros((1, 4), np.float32), [2])

    class _BlockedBaseProposer(mtp.MtpDraftRunnerBase):
        supports_multimodal_commit = False

        def commit(self, acc, paired, tables, kv_lens, **kw):
            return mtp.MtpCommitResult(paired, [1], paired[:1])

    from rtp_llm.tpu.worker.runtime import bf16_wire
    paired_w = bf16_wire.encode_bf16_wire(np.ones((2, 4), np.float32))
    feat_w = _wire_arr(np.ones((1, 4), np.float32))
    base_payload = {
        MTP_INPUT_ACCEPTED_TOKENS: [[10, 11]],
        MTP_INPUT_PAIRED_HIDDENS: paired_w,
        MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
        MTP_INPUT_DRAFT_KV_LENS: [1],
        MTP_INPUT_NUM_TOKENS: 1,
    }
    mm_payload = {
        **base_payload,
        INPUT_MM_FEATURES: [feat_w],
        INPUT_MM_FEATURE_LOCS: [0],
    }

    mtp.mtp_commit_from_payload(_MmProposer(), mm_payload)
    mtp.mtp_commit_and_propose_from_payload(_MmProposer(), mm_payload)
    assert len(calls) == 2 and len(calls[0][1]) == 1 and calls[1][3] == [0]

    mtp.mtp_commit_from_payload(_TextOnlyProposer(), base_payload)
    mtp.mtp_commit_and_propose_from_payload(_TextOnlyProposer(), base_payload)
    assert len(calls) == 4

    with pytest.raises(WorkerRequestError):
        mtp.mtp_commit_from_payload(_TextOnlyProposer(), mm_payload)
    with pytest.raises(WorkerRequestError):
        mtp.mtp_commit_and_propose_from_payload(_TextOnlyProposer(), mm_payload)
    with pytest.raises(WorkerRequestError):
        mtp.mtp_commit_from_payload(_BlockedBaseProposer(), mm_payload)


def test_mtp_round_dispatch_mm_guard_and_qwen38_face_device_inspect() -> None:
    from rtp_llm.tpu.worker.models.glm53.mtp_draft import Glm53MtpProposer
    from rtp_llm.tpu.worker.models.qwen3 import Qwen3MtpProposer
    from rtp_llm.tpu.worker.models.qwen35.state_mtp import Q35SpmdMtpProposer
    from rtp_llm.tpu.worker.models.qwen38.mtp_exec import Qwen38MtpFace
    from rtp_llm.tpu.worker.runtime import bf16_wire

    class _DummyRunner(mtp_mixin.MtpRunnerMixin):
        def __init__(self, prop):
            self._mtp_proposer = prop

    class _DevMmProposer:
        def __init__(self):
            self.calls = []

        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens, *, mm_features=None, mm_feature_locs=None):
            self.calls.append((len(acc), num_tokens, mm_features, mm_feature_locs))
            res = mtp.MtpRoundResult(paired, [2], paired[:1], np.asarray([[2]], np.int32), np.zeros((1, 4), np.float32), [2])
            return res, np.asarray([2], np.int32), None, [0, len(acc[0])]

    assert mtp._supports_mm_commit(Qwen38MtpFace.__new__(Qwen38MtpFace), "commit_and_propose") is True
    assert mtp._supports_mm_commit(Qwen38MtpFace.__new__(Qwen38MtpFace), "commit") is True
    assert mtp._supports_mm_commit(Qwen3MtpProposer.__new__(Qwen3MtpProposer), "commit_and_propose") is False
    assert mtp._supports_mm_commit(Q35SpmdMtpProposer.__new__(Q35SpmdMtpProposer), "commit_and_propose") is False
    assert mtp._supports_mm_commit(Glm53MtpProposer.__new__(Glm53MtpProposer), "commit_and_propose") is False

    paired_w = bf16_wire.encode_bf16_wire(np.ones((2, 4), np.float32))
    feat_w = _wire_arr(np.ones((1, 4), np.float32))
    mm_payload = {
        MTP_INPUT_ACCEPTED_TOKENS: [[10, 11]],
        MTP_INPUT_PAIRED_HIDDENS: paired_w,
        MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
        MTP_INPUT_DRAFT_KV_LENS: [1],
        MTP_INPUT_NUM_TOKENS: 1,
        MTP_INPUT_SKIP_WIRE_HIDDENS: True,
        INPUT_MM_FEATURES: [feat_w],
        INPUT_MM_FEATURE_LOCS: [0],
    }

    for cls in (Qwen3MtpProposer, Q35SpmdMtpProposer, Glm53MtpProposer):
        runner = _DummyRunner(cls.__new__(cls))
        with pytest.raises(WorkerRequestError):
            runner.mtp_round_dispatch(mm_payload)
        with pytest.raises(WorkerRequestError):
            runner.mtp_commit_and_propose(mm_payload)

    mm_prop = _DevMmProposer()
    mm_runner = _DummyRunner(mm_prop)
    out = mm_runner.mtp_commit_and_propose(mm_payload)
    assert out["wire_hiddens_skipped"] is True
    assert len(mm_prop.calls) == 1 and len(mm_prop.calls[0][2]) == 1 and mm_prop.calls[0][3] == [0]


def test_mtp_supports_mm_commit_base_and_device_override_hardening() -> None:
    from rtp_llm.tpu.worker.models.kimi.mtp import KimiMtpSpmdExecutor
    from rtp_llm.tpu.worker.runtime import bf16_wire

    class _DummyRunner(mtp_mixin.MtpRunnerMixin):
        def __init__(self, prop):
            self._mtp_proposer = prop

    class _BaseDevNoMm(mtp.MtpDraftRunnerBase):
        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens):
            raise AssertionError("should be rejected before calling commit_and_propose_device")

    class _BaseNoneDevNoMm(mtp.MtpDraftRunnerBase):
        supports_multimodal_commit = None

        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens):
            raise AssertionError("should be rejected before calling commit_and_propose_device")

    class _DuckDevNoMmCapMm:
        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens):
            raise AssertionError("should be rejected before calling commit_and_propose_device")

        def commit_and_propose(self, acc, paired, tables, kv_lens, num_tokens, *, mm_features=None, mm_feature_locs=None):
            raise AssertionError("commit_and_propose_device takes precedence in mtp_round_dispatch")

    class _BaseOptInDevMm(mtp.MtpDraftRunnerBase):
        supports_multimodal_commit = None

        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens, *, mm_features=None, mm_feature_locs=None):
            return None

    assert mtp.MtpDraftRunnerBase.supports_multimodal_commit is False
    kimi_prop = KimiMtpSpmdExecutor.__new__(KimiMtpSpmdExecutor)
    assert mtp._supports_mm_commit(kimi_prop, "commit_and_propose") is False
    assert mtp._supports_mm_commit(kimi_prop, "commit") is False
    assert mtp._supports_mm_commit(_BaseDevNoMm(), "commit_and_propose") is False
    assert mtp._supports_mm_commit(_BaseDevNoMm(), "commit") is False
    assert mtp._supports_mm_commit(_BaseNoneDevNoMm(), "commit_and_propose") is False
    assert mtp._supports_mm_commit(_DuckDevNoMmCapMm(), "commit_and_propose") is False
    assert mtp._supports_mm_commit(_BaseOptInDevMm(), "commit_and_propose") is True

    paired_w = bf16_wire.encode_bf16_wire(np.ones((2, 4), np.float32))
    feat_w = _wire_arr(np.ones((1, 4), np.float32))
    mm_payload = {
        MTP_INPUT_ACCEPTED_TOKENS: [[10, 11]],
        MTP_INPUT_PAIRED_HIDDENS: paired_w,
        MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
        MTP_INPUT_DRAFT_KV_LENS: [1],
        MTP_INPUT_NUM_TOKENS: 1,
        MTP_INPUT_SKIP_WIRE_HIDDENS: True,
        INPUT_MM_FEATURES: [feat_w],
        INPUT_MM_FEATURE_LOCS: [0],
    }
    for prop in (kimi_prop, _BaseDevNoMm(), _BaseNoneDevNoMm(), _DuckDevNoMmCapMm()):
        runner = _DummyRunner(prop)
        with pytest.raises(WorkerRequestError):
            runner.mtp_round_dispatch(mm_payload)
        with pytest.raises(WorkerRequestError):
            runner.mtp_commit_and_propose(mm_payload)


def test_multimodal_rope_and_dspark_dict_access_paths(tmp_path) -> None:
    feat_w = _wire_arr(np.ones((2, 4), np.float32))
    payload = {
        INPUT_MM_FEATURES: [feat_w],
        INPUT_MM_FEATURE_LOCS: [1],
        INPUT_MM_EXTRA_INPUT: [[9, 10]],
        INPUT_TEXT_TOKENS_MASK: [1, 0, 0, 1],
        INPUT_MROPE_POSITIONS: [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
    }
    feats, locs = mm_mod.decode_mm_features(payload)
    assert len(feats) == 1 and locs == [1]
    assert mm_mod.decode_mm_extra_input(payload) == [[9, 10]]
    assert mm_mod.parse_text_tokens_mask(payload, 4) == [1, 0, 0, 1]
    assert tuple(mm_mod.parse_mrope_positions(payload, 4).shape) == (3, 4)
    sliced = mm_mod.slice_multimodal_inputs(payload, 1, 3, total_tokens=4)
    assert sliced[INPUT_MM_FEATURE_LOCS] == [0]
    assert mm_mod.decode_mm_features({}) == ([], [])

    rrp = rope.resolve_rope_params({"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 1024}, 64)
    assert rrp["rope_type"] == "yarn"
    assert "__absent__" not in rrp
    assert rrp.get("rope_type") == "yarn"
    assert rrp.get("__absent__", 42) == 42
    assert rope.resolve_rope_params({}, 64).rope_type == "default"

    assert dspark.validate_dspark_phase({}) is None
    assert dspark.validate_dspark_phase({"dspark_phase": "commit"}) == "commit"
    geom = dspark.dspark_phase_geometry({
        INPUT_TOKEN_IDS: [1, 2],
        "cu_q_lens": [0, 2],
        INPUT_SEQ_LENS: [0],
        INPUT_BLOCK_TABLES: [[0]],
        INPUT_Q_LENS: [2],
        INPUT_POSITIONS: [0, 1],
    })
    assert geom.total_tokens == 2
    gqa_dir = tmp_path / "gqa"
    gqa_dir.mkdir()
    (gqa_dir / "config.json").write_text(json.dumps({
        "hidden_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
        "intermediate_size": 256, "vocab_size": 1000, "num_hidden_layers": 8,
    }))
    gqa_spec = dspark.DsparkConfig.from_model_dir(str(gqa_dir), num_layers=1, target_layer_ids=[2])
    assert gqa_spec.arch == "gqa"
    mhc_dir = tmp_path / "mhc"
    mhc_dir.mkdir()
    (mhc_dir / "config.json").write_text(json.dumps({
        "text_config": {
            "hidden_size": 128, "num_attention_heads": 4, "vocab_size": 1000,
            "num_hidden_layers": 8, "hc_mult": 4, "rope_scaling": {"factor": 8.0},
        }
    }))
    mhc_spec = dspark.DsparkConfig.from_model_dir(str(mhc_dir), num_layers=1, target_layer_ids=[7])
    assert mhc_spec.arch == "mhc" and mhc_spec.rope_factor == 8.0


def test_dsa_gather_bitcast_geometry_diagnostic() -> None:
    jax, jnp, _ = require_jax()
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import dsa_gather

    def _probe_kernel(u8_ref, out_shape_ref):
        i32_view = u8_ref.bitcast(jnp.int32)
        if tuple(int(d) for d in i32_view.shape) != (u8_ref.shape[0] // 4, 128):
            raise ValueError(f"unexpected bitcast shape {i32_view.shape} from {u8_ref.shape}")

    u8_in = jnp.zeros((16, 128), jnp.uint8)
    lowered = jax.jit(
        lambda x: pl.pallas_call(
            _probe_kernel,
            out_shape=jax.ShapeDtypeStruct((4, 128), jnp.int32),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        )(x)
    ).trace(u8_in)
    assert lowered is not None
    assert dsa_gather.dsa_gather is not None

