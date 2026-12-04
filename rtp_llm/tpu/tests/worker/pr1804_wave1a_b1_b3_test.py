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
    pytest.importorskip("tokamax")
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


@pytest.mark.parametrize("cp_zigzag,kv_axis", [(True, None), (True, "cp"), (False, None), (False, "cp")])
def test_glm53_cp_zigzag_dsa_attention_parity_and_tpu_routing(cp_zigzag: bool, kv_axis: str | None) -> None:
    from unittest import mock

    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, layer_ops as g53_ops
    from rtp_llm.tpu.worker.models.glm53.types import Glm53IndexerJaxWeights, Glm53LayerJaxWeights
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    rng = np.random.default_rng(101)
    geom = g53_cfg.Glm53Geometry(num_layers=1, num_dense_layers=1, hidden=128, dense_inter=128, moe_inter=128, n_experts=4, topk=2, vocab=64, q_lora=64, kv_lora=512, n_heads=4, nope=192, rope=64, v_head=256, indexer_heads=4, indexer_head_dim=128)
    dsa, rand = g53_ops._PureJaxStageDsa(geom), (lambda shp: jnp.asarray(rng.normal(scale=0.05, size=shp).astype(np.float32)))
    lw = Glm53LayerJaxWeights(in_norm=jnp.ones((128,), jnp.float32), post_norm=jnp.ones((128,), jnp.float32), q_a=rand((64, 128)), q_a_norm=jnp.ones((64,), jnp.float32), q_b=rand((4 * 256, 64)), kv_a=rand((576, 128)), kv_a_norm=jnp.ones((512,), jnp.float32), w_uk=rand((4, 192, 512)), w_uv=rand((4, 512, 256)), o_proj=rand((128, 4 * 256)), gate=rand((128, 128)), up=rand((128, 128)), down=rand((128, 128)))
    iw = Glm53IndexerJaxWeights(idx_wq_b=rand((4 * 128, 64)), idx_wk=rand((128, 128)), idx_kn_w=jnp.ones((128,), jnp.float32), idx_kn_b=jnp.zeros((128,), jnp.float32), idx_wp=rand((4, 128)))
    t_b, s_b, p_b, n_pg, cp_size = 32, 4, 2, 8, 4
    x_full = rand((t_b, 128))
    pos_np, seq_np, val_np = np.zeros((t_b,), np.int32), np.zeros((t_b,), np.int32), np.zeros((t_b,), bool)
    pos_np[:12], pos_np[12:20], seq_np[12:20], val_np[:20] = np.arange(4, 16), np.arange(8), 1, True
    sl, ql, cu = jnp.asarray([16, 8, 0, 0], jnp.int32), jnp.asarray([12, 8, 0, 0], jnp.int32), jnp.asarray([0, 12, 20, 20, 20], jnp.int32)
    bt, dist = jnp.asarray([[0, 1], [2, 3], [0, 0], [0, 0]], jnp.int32).reshape(-1), jnp.asarray([0, 2, 2], jnp.int32)
    mn0, mr0 = jnp.asarray(rng.integers(0, 100, size=(n_pg, 1024, 128), dtype=np.uint32)), jnp.asarray(rng.integers(0, 100, size=(n_pg, 256, 128), dtype=np.uint32))
    ix0, tk0 = jnp.asarray(rng.integers(0, 50, size=(n_pg, 256, 4, 256), dtype=np.uint8)), jnp.full((t_b, g53_cfg.TOPK), -1, jnp.int32)
    ckw = dict(has_idx=True, is_moe=False, eval_ep_moe_fn=g53_ops.eval_ep_moe, geom=geom, seq_lens=sl, q_lens=ql, cu_q_lens=cu, page_indices=bt, dist=dist, s_b=s_b, p_b=p_b, k_scale=1.0, parity=False, use_tpu=False, is_decode=False, tp_axis=None, tp_size=1, ep_axis=None, ep_size=1, cp_method="allgather")
    y_ref = g53_ops.run_layer_core(x_full, lw, iw, mn0, mr0, ix0, tk0, dsa=dsa, tok_pos=jnp.asarray(pos_np), tok_seq=jnp.asarray(seq_np), tok_valid=jnp.asarray(val_np), p_axis=None, p_size=1, kv_axis=None, ppr=n_pg, **ckw)[0]
    mesh, ppr = Mesh(np.array(devs[:cp_size]), ("cp",)), (n_pg // cp_size if kv_axis else n_pg)
    kv_sp, ix_sp = (P("cp", None, None) if kv_axis else P()), (P("cp", None, None, None) if kv_axis else P())
    shard_cp = lambda a: spmd_mesh.cp_shard_sequence(a, cp_size, seq_axis=0, zigzag=cp_zigzag)
    cp_in = (shard_cp(x_full), shard_cp(jnp.asarray(pos_np)), shard_cp(jnp.asarray(seq_np)), shard_cp(jnp.asarray(val_np)), tk0, mn0, mr0, ix0)
    y_cp = spmd_mesh.shard_map_compat(jax, lambda x_l, p_l, s_l, v_l, tk_l, mn_l, mr_l, ix_l: g53_ops.run_layer_core(x_l, lw, iw, mn_l, mr_l, ix_l, tk_l, dsa=dsa, tok_pos=p_l, tok_seq=s_l, tok_valid=v_l, p_axis="cp", p_size=cp_size, kv_axis=kv_axis, ppr=ppr, cp_zigzag=cp_zigzag, **ckw)[0], mesh=mesh, in_specs=(P("cp", None), P("cp"), P("cp"), P("cp"), P("cp", None), kv_sp, kv_sp, ix_sp), out_specs=P("cp", None))(*cp_in)
    np.testing.assert_allclose(np.asarray(spmd_mesh.cp_unshard_sequence(y_cp, cp_size, seq_axis=0, zigzag=cp_zigzag)[:20]), np.asarray(y_ref[:20]), atol=1e-2, rtol=1e-2)
    if cp_zigzag and kv_axis is None:
        calls: list[tuple[str, int, tuple[int, ...]]] = []
        class _SpyDsa:
            def streamindex_topk(self, q, weights, cache_kv, seq_lens, page_indices, cu_q_lens, dist):
                calls.append(("topk", int(q.shape[0]), tuple(int(d) for d in seq_lens.shape)))
                return jnp.zeros((q.shape[0], g53_cfg.TOPK), jnp.int32)
            def mla_attention(self, q_n, q_r, c_n, c_r, topk_i, page_indices, cu_q_lens, dist, *, sm_scale, k_scale=1.0, seq_lens=None):
                calls.append(("attn", int(q_n.shape[0]), tuple(int(d) for d in cu_q_lens.shape)))
                return jnp.zeros_like(q_n)
        with mock.patch.object(g53_ops, "_indexer_topk_from_pages", side_effect=AssertionError("pure-JAX fallback")), mock.patch.object(g53_ops, "_mla_attn_from_pages", side_effect=AssertionError("pure-JAX fallback")), mock.patch.object(mla_dsa, "mla_cp_gather_kv", side_effect=AssertionError("unexpected pool gather")):
            spmd_mesh.shard_map_compat(jax, lambda x_l, p_l, s_l, v_l, tk_l, mn_l, mr_l, ix_l: g53_ops.run_layer_core(x_l, lw, iw, mn_l, mr_l, ix_l, tk_l, dsa=_SpyDsa(), tok_pos=p_l, tok_seq=s_l, tok_valid=v_l, p_axis="cp", p_size=cp_size, kv_axis=None, ppr=n_pg, cp_zigzag=True, **ckw)[0], mesh=mesh, in_specs=(P("cp", None), P("cp"), P("cp"), P("cp"), P("cp", None), P(), P(), P()), out_specs=P("cp", None))(*cp_in)
        assert [c[0] for c in calls] == ["topk", "attn", "topk", "attn"] and all(c[1] == 4 for c in calls)


def test_mla_masked_dense_bucket_128_tpu_defaults_and_cp_buckets() -> None:
    from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, kv_pools as g53_kv

    assert mla_dsa.MASKED_DENSE_MIN_TOKEN_BUCKET == 128
    tpu_cfg = g53_kv.resolve_dsa_block_config({}, use_tpu=True)
    cpu_cfg = g53_kv.resolve_dsa_block_config({}, use_tpu=False)
    ovr_cfg = g53_kv.resolve_dsa_block_config({"mla_split_q": False, "mla_masked_dense_prefill": True}, use_tpu=True)
    assert (tpu_cfg.split_q_enabled, tpu_cfg.masked_dense_enabled) == (True, True)
    assert (cpu_cfg.split_q_enabled, cpu_cfg.masked_dense_enabled) == (False, False)
    assert (ovr_cfg.split_q_enabled, ovr_cfg.masked_dense_enabled) == (False, True)

    geom = g53_cfg.Glm53Geometry()
    p1 = g53_cfg.resolve_glm53_spmd_plan({"prefill_parallel_mode": "single"}, geom, visible_devices=1)
    assert p1.prefill_token_buckets == g53_cfg.DEFAULT_PREFILL_TOKEN_BUCKETS
    p16 = g53_cfg.resolve_glm53_spmd_plan({"prefill_parallel_mode": "cp_ep", "cp_size": 16, "ep_size": 16, "max_seq_len": 32768}, geom, visible_devices=16)
    p32 = g53_cfg.resolve_glm53_spmd_plan({"prefill_parallel_mode": "cp_ep", "cp_size": 32, "ep_size": 32, "max_seq_len": 32768}, geom, visible_devices=32)
    p_qc = g53_cfg.resolve_glm53_spmd_plan({"prefill_parallel_mode": "cp_ep", "cp_size": 8, "ep_size": 8, "q_chunk": 32768}, geom, visible_devices=8)
    assert 16384 in p16.prefill_token_buckets and p16.q_chunk == 16384
    assert 16384 in p32.prefill_token_buckets and 32768 in p32.prefill_token_buckets and p32.q_chunk == 32768
    assert 16384 in p_qc.prefill_token_buckets and 32768 in p_qc.prefill_token_buckets and p_qc.q_chunk == 32768


@pytest.mark.parametrize("mesh_mode", ["1d_ep", "2d_dp_tp"])
def test_lowtok_tiled_shared_vmem_interpret_parity_and_opts(mesh_mode: str) -> None:
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.moe_decode import lowtok_fused, lowtok_opts, lowtok_slots

    assert lowtok_slots.shared_tile_width(2048) == 256
    opts = lowtok_opts.resolve_lowtok_opts(enabled=True, row_tile=8, vmem_fraction=0.75, use_w13_parts_ring=True, in_kernel_topk=True)
    assert opts.row_tile == 8 and lowtok_opts.resolve_w13_parts(2048) == 2
    ws = lowtok_slots.fit_weight_slots(16, 6144, 2048, 2048, 16, n_ranks=16, i_block=256, q_block=256, info=types.SimpleNamespace(vmem_capacity_bytes=64 << 20))
    assert ws.fits and ws.nbuf == 3 and ws.vmem_bytes < (26 << 20)
    for m_chk in (8, 16):
        ib_chk, parts_chk = lowtok_slots.plan_lowtok_decode_ring(
            m_chk, 6144, 2048, 2048, 32, 8, "int8", q_block=256, vmem_fraction=0.75,
            vmem_capacity=64 << 20, route_lanes=128, in_kernel_topk=True, shared_i_block=256, scatter_rows=True,
        )
        assert ib_chk == 1024 and parts_chk == 2

    rng, t, h, i, i_s, exp = np.random.default_rng(123), 6, 256, 256, 512, 4
    bf, f8, f32 = jnp.bfloat16, jnp.float8_e4m3fn, jnp.float32
    _n = lambda shp, sc, dt: jnp.asarray(rng.normal(scale=sc, size=shp).astype(np.float32), dt)
    x, w1, w2 = _n((t, h), 0.3, bf), _n((exp, h, 2 * i), 0.1, f8), _n((exp, i, h), 0.1, f8)
    s1, s2 = jnp.ones((exp, 1, 1, 2 * i), f32) * 0.5, jnp.ones((exp, 1, 1, h), f32) * 0.5
    sw1, sw2, sw1s, sw2s, sgw = _n((h, 2 * i_s), 0.1, f8), _n((i_s, h), 0.1, f8), jnp.ones((1, 2 * i_s), f32) * 0.5, jnp.ones((1, h), f32) * 0.5, _n((h, 1), 0.2, bf)
    tw, ti = jnp.asarray(np.full((t, 2), 0.5, np.float32)), jnp.asarray(rng.integers(0, exp, size=(t, 2), dtype=np.int32))
    ref = lowtok_opts.fused_moe_decode_cpu_twin(x, w1, w2, s1, s2, sw1, sw1s, sw2, sw2s, sgw, tw, ti, expert_start=0, n_chunk=128, q_block=128)
    is1d = mesh_mode == "1d_ep"
    mesh = Mesh(np.array([devs[0]]), ("ep",)) if is1d else Mesh(np.array(devs[:4]).reshape(2, 2), ("dp", "tp"))
    in_sp = (P(),) * 12 if is1d else (P(), P("dp", None, None), P("dp", None, None), P("dp", None, None, None), P("dp", None, None, None), P(), P(), P(), P(), P(), P(), P())
    def _run_lt(_x, _w1, _w2, _s1, _s2, _sw1, _sw1s, _sw2, _sw2s, _sgw, _tw, _ti):
        rk = jax.lax.axis_index("ep" if is1d else "dp")
        es = jnp.int32(0) if is1d else rk * jnp.int32(2)
        return lowtok_fused.fused_moe_decode_lowtok(rk, _x, _w1, _w2, _s1, _s2, _sw1, (_sw1s if is1d else jnp.where(rk == 0, _sw1s, 0.0)), _sw2, (_sw2s if is1d else jnp.where(rk == 0, _sw2s, 0.0)), _sgw, _tw, _ti, n_ranks=(1 if is1d else 2), expert_start=es, n_chunk=128, q_block=128, lowtok_opts=opts, **({} if is1d else {"ep_axis": "dp"}), interpret=True)
    got = jax.shard_map(_run_lt, mesh=mesh, in_specs=in_sp, out_specs=P(), check_vma=False)(x, w1, w2, s1, s2, sw1, sw1s, sw2, sw2s, sgw, tw, ti)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), atol=5e-2, rtol=5e-2)


def test_glm53_write_mla_kv_jax_4band_parity_and_oob_guard() -> None:
    import pathlib

    jax, jnp, _ = require_jax()
    from jax import lax
    from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, layer_ops as g53_ops
    from rtp_llm.tpu.worker.modules.attention import mla_dsa

    t_n, n_pg, ps = 4, 2, g53_cfg.PAGE_SIZE
    k_n_u8 = jnp.arange(t_n * 512, dtype=jnp.uint16).astype(jnp.uint8).reshape(t_n, 512)
    k_r_u8 = (jnp.arange(t_n * 64, dtype=jnp.uint16).astype(jnp.uint8) + 17).reshape(t_n, 64)
    k_n = lax.bitcast_convert_type(k_n_u8, jnp.float8_e4m3fn)
    k_r = lax.bitcast_convert_type(k_r_u8, jnp.float8_e4m3fn)
    c_n = jnp.zeros((n_pg, ps, 128), dtype=jnp.uint32)
    c_r = jnp.zeros((n_pg, ps // 4, 128), dtype=jnp.uint32)
    bt = jnp.array([[1], [0]], dtype=jnp.int32)
    pos = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    seq_id = jnp.zeros((t_n,), dtype=jnp.int32)
    valid = jnp.ones((t_n,), dtype=jnp.bool_)
    mn, mr = g53_ops._write_mla_kv_jax(c_n, c_r, k_n, k_r, pos, seq_id, valid, bt, page_size=ps)

    def _pack_ref(vals: Any, tb: int) -> Any:
        u8 = lax.bitcast_convert_type(vals, jnp.uint8).reshape(vals.shape[0], -1)
        if int(u8.shape[-1]) < tb:
            u8 = jnp.pad(u8, ((0, 0), (0, tb - int(u8.shape[-1]))))
        b = u8.reshape(u8.shape[0], 4, tb // 4).astype(jnp.uint32)
        return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)

    np.testing.assert_array_equal(np.asarray(mn[1, :t_n]), np.asarray(_pack_ref(k_n, 512)))
    np.testing.assert_array_equal(np.asarray(mr[1].reshape(ps, 32)[:t_n]), np.asarray(_pack_ref(k_r, 128)))
    tc_n = mla_dsa.sc_nope_to_tc_view(jnp, mn).reshape(n_pg, ps, 512)[1, :t_n]
    tc_r = mla_dsa.sc_rope_to_tc_view(jnp, mr).reshape(n_pg, ps, 128)[1, :t_n, :64]
    np.testing.assert_array_equal(np.asarray(tc_n), np.asarray(k_n_u8))
    np.testing.assert_array_equal(np.asarray(tc_r), np.asarray(k_r_u8))

    rng = np.random.default_rng(7)
    q_abs = jnp.asarray(rng.normal(scale=0.1, size=(t_n, 4, 512)).astype(np.float32))
    q_rp = jnp.asarray(rng.normal(scale=0.1, size=(t_n, 4, 64)).astype(np.float32))
    k_n_f = lax.bitcast_convert_type(jnp.asarray(rng.normal(scale=0.2, size=(t_n, 512)).astype(np.float32), jnp.float8_e4m3fn), jnp.float8_e4m3fn)
    k_r_f = lax.bitcast_convert_type(jnp.asarray(rng.normal(scale=0.2, size=(t_n, 64)).astype(np.float32), jnp.float8_e4m3fn), jnp.float8_e4m3fn)
    mn2, mr2 = g53_ops._write_mla_kv_jax(c_n, c_r, k_n_f, k_r_f, pos, seq_id, valid, bt, page_size=ps)
    got = g53_ops._mla_attn_from_pages(q_abs, q_rp, mn2[1:2][None], mr2[1:2][None], jnp.broadcast_to(jnp.arange(t_n, dtype=jnp.int32)[None, :], (t_n, t_n)), jnp.array([t_n], jnp.int32), pos, seq_id, valid, rope_dim=64, sm_scale=0.1, k_scale=1.0)
    kl_ref, kr_ref = k_n_f.astype(jnp.float32), k_r_f.astype(jnp.float32)
    lg = (jnp.einsum("thd,md->thm", q_abs, kl_ref) + jnp.einsum("thr,mr->thm", q_rp, kr_ref)) * 0.1
    lg = jnp.where((jnp.arange(t_n)[None, :] <= pos[:, None])[:, None, :], lg, -jnp.inf)
    ref_out = jnp.einsum("thm,md->thd", jax.nn.softmax(lg, axis=-1), kl_ref)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref_out, np.float32), atol=1e-5, rtol=1e-5)

    ksrc = pathlib.Path(__file__).resolve().parents[2] / "worker" / "kernels" / "glm53" / "mla" / "sparse" / "kernel.py"
    ktxt = ksrc.read_text(encoding="utf-8")
    assert "(page_ids < 0) | (page_ids >= total_num_pages)" in ktxt


