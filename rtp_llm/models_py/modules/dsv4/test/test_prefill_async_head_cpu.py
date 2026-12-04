"""CPU regression tests for FP8 prefill metadata and full CP compressor gathers."""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv4 import cp, kv_cache_utils
from rtp_llm.models_py.modules.dsv4.fp8 import attention as attn_mod
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as compressor_mod
from rtp_llm.models_py.modules.dsv4.fp8 import indexer as indexer_mod
from rtp_llm.models_py.modules.dsv4.fp8 import prefill_meta
from rtp_llm.models_py.utils import arch as arch_mod

kvu = kv_cache_utils


class _LocalPoolReaderStub:
    """Stateless strategy object: equal by type for the meta comparators."""

    def __eq__(self, other):
        return type(other) is type(self)

    def __hash__(self):
        return hash(type(self))

    def fill(self, **kwargs):
        raise NotImplementedError


def _make_compressed_k_pool_reader_stub(
    cp_ctx=None,
    kv_cache_sharded=False,
    per_req_total_kv_lens=None,
    block_size=None,
    owner_block_size=None,
    total_kv_len=None,
):
    assert not kv_cache_sharded, "sharded reader is out of scope for the CPU test"
    return _LocalPoolReaderStub()


def _build_prefill_positions_unexpected(*args, **kwargs):
    raise AssertionError(
        "compressor.forward must use the caller-supplied CompressorMeta in "
        "this fixture; the meta=None fallback is out of scope"
    )


_bind_attn_cache = attn_mod.bind_attn_cache


# ---------------------------------------------------------------------------
# Stub pool plumbing
# ---------------------------------------------------------------------------


class _StubKvCache:
    seq_size_per_block = 256
    kernel_seq_size_per_block = 256

    def get_seq_size_per_block(self, tag):
        return self.seq_size_per_block

    def get_kernel_seq_size_per_block(self, tag):
        return self.kernel_seq_size_per_block


# entries-per-block per pool (fixture). Production geometry: 256 raw tokens
# per block-table row; the compressed pools hold 256/ratio entries per block
# (CSA r=4 -> 64, HCA r=128 -> 2, indexer r=4 -> 64).


def _make_tables(n_blocks, variant=0):
    """One block table per pool tag with distinct, deterministic block ids.

    Block ids stay small (valid pool indices) but differ per ``variant`` so a
    stale-table reuse is visible in every slot field. Per tag the ids are
    rotated so a cross-tag mix-up would also show.
    """
    tables = {}
    for i, tag in enumerate(_KV_CACHE.group_tags):
        ids = torch.arange(1, n_blocks + 1, dtype=torch.int32)
        if variant:
            ids = ids.roll(3 + variant + i)
        tables[tag] = ids.view(1, n_blocks).contiguous()
    return tables


class _StubCompressor(compressor_mod.CompressorFP8):
    """Carries the pool context + the REAL ``prepare_metadata``."""

    def __init__(self, compress_ratio, head_dim):
        torch.nn.Module.__init__(self)
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.overlap = 1
        self._cp_ctx = None
        self._kv_cache_sharded = False
        self.freqs_cis = None
        self.clear_pool_context()


class _StubIndexer(indexer_mod.IndexerFP8):
    """Carries the pool context + the REAL ``prepare``."""

    def __init__(self, compress_ratio, freqs_cis):
        torch.nn.Module.__init__(self)
        self.compress_ratio = compress_ratio
        self.freqs_cis = freqs_cis
        self._cp_ctx = None
        self.compressor = _StubCompressor(compress_ratio, 128)
        self.clear_pool_context()

    def _propagate_pool_to_nested(self):
        self.compressor.set_pool_context(
            self._kv_pool_view,
            self._kv_block_table,
            self._kv_eb,
            None,
            self._state_block_table,
            self._state_eb,
            state_tokens_per_block=256,
            kv_tokens_per_block=256,
        )


class _StubAttention(attn_mod.AttentionFP8):
    """Carries what the production builders + propagation path read off ``self``."""

    def __init__(self, *, compress_ratio, freqs_cis, cp_ctx, window_size=64):
        torch.nn.Module.__init__(self)
        self.compress_ratio = compress_ratio
        self.rope_head_dim = 64
        self.window_size = window_size
        self.freqs_cis = freqs_cis
        self._cp_ctx = cp_ctx
        self._kv_cache = _KV_CACHE
        self._block_tables_by_type = None
        self._prefill_meta_shared = None
        self.compressor = (
            _StubCompressor(compress_ratio, 512) if compress_ratio in (4, 128) else None
        )
        self.indexer = (
            _StubIndexer(compress_ratio, freqs_cis) if compress_ratio == 4 else None
        )

    # --- pool helpers ---
    def _pool_entries_per_block(self, tag):
        return int(_EB[tag] if tag in _EB else 0)

    def _swa_entries_per_block(self):
        return int(_EB[kv_cache_utils.SWA_KV])

    def _swa_cp_byte_sliced(self):
        return False

    def _pool_raw_u8(self, tag):
        return None

    def _ensure_freqs_cis_bound(self):
        return None

    def _set_prefill_meta_shared(self, meta):
        self._prefill_meta_shared = meta

    def set_cp_ctx(self, ctx):
        # Mirror ``V4Transformer._propagate_cp_ctx``'s traversal.
        self._cp_ctx = ctx
        if self.compressor is not None:
            self.compressor.set_cp_ctx(ctx)
        if self.indexer is not None:
            self.indexer.set_cp_ctx(ctx)
            self.indexer.compressor.set_cp_ctx(ctx)

    def _set_compressor_pool_context(self):
        # Mirror of the production bind: compressor gets its ratio's pools,
        # the indexer gets the INDEXER pools, from the CURRENT
        # ``_block_tables_by_type``. The fake pool view is sized so the
        # slot values land inside the ``pool_rows`` guard.
        tables = self._block_tables_by_type

        def _pool_view(tag):
            tag_table = tables[tag] if tag in tables else None
            n_blocks = int(tag_table.shape[1]) if tag_table is not None else 1
            eb = self._pool_entries_per_block(tag)
            return torch.zeros(n_blocks + 64, max(eb, 1), 8)

        if self.compressor is not None:
            kv_at, state_at = {
                4: (kv_cache_utils.CSA_KV, kv_cache_utils.CSA_STATE),
                128: (kv_cache_utils.HCA_KV, kv_cache_utils.HCA_STATE),
            }[self.compress_ratio]
            self.compressor.set_pool_context(
                _pool_view(kv_at),
                tables[kv_at] if kv_at in tables else None,
                self._pool_entries_per_block(kv_at),
                None,
                tables[state_at] if state_at in tables else None,
                self._pool_entries_per_block(state_at),
                state_tokens_per_block=256,
                kv_tokens_per_block=256,
            )
        if self.indexer is not None:
            self.indexer.set_pool_context(
                _pool_view(kv_cache_utils.INDEXER_KV),
                (
                    tables[kv_cache_utils.INDEXER_KV]
                    if kv_cache_utils.INDEXER_KV in tables
                    else None
                ),
                self._pool_entries_per_block(kv_cache_utils.INDEXER_KV),
                None,
                (
                    tables[kv_cache_utils.INDEXER_STATE]
                    if kv_cache_utils.INDEXER_STATE in tables
                    else None
                ),
                self._pool_entries_per_block(kv_cache_utils.INDEXER_STATE),
                state_tokens_per_block=256,
                kv_tokens_per_block=256,
            )

    def _clear_compressor_pool_context(self):
        if self.compressor is not None:
            self.compressor.clear_pool_context()
        if self.indexer is not None:
            self.indexer._kv_pool_view = None
            self.indexer._kv_block_table = None
            self.indexer._kv_eb = 0
            self.indexer._state_block_table = None
            self.indexer._state_eb = 0

    # --- extracted real methods, bound in ``setUpModule`` ---


# ``_build_csa_prefill_meta`` does function-level imports of the compressor and
# indexer modules (which need native deps); install stub modules exposing the
# referenced symbols with the fixture classes bound.


def _build_prepare_metadata_args_unsupported(*a, **k):
    raise AssertionError(
        "non-CP compressor meta path is out of scope for synchronous-meta tests"
    )


class _StubLayer:
    def __init__(self, attn):
        self.attn = attn


class _StubV4:
    def __init__(self, attns):
        self.layers = [_StubLayer(a) for a in attns]
        self.fp8_kv_cache = True
        self.max_seq_len = 32832


# ---------------------------------------------------------------------------
# Geometry fixtures
# ---------------------------------------------------------------------------


def _cp_zigzag_slices(seq_len, cp_size, cp_rank):
    """Global positions of rank ``cp_rank``'s local tokens for one request.

    The CP zigzag splits the padded request into ``2 * cp_size`` contiguous
    slices; rank ``r`` owns slice ``r`` and slice ``2 * cp_size - 1 - r``.
    """
    half = seq_len // (2 * cp_size)
    front = list(range(cp_rank * half, (cp_rank + 1) * half))
    back = list(range(seq_len - (cp_rank + 1) * half, seq_len - cp_rank * half))
    return front + back


def _recipe_cp_info():
    """The framework's per-chunk inputs for a full 4096-token CP4 chunk."""
    gather_order = []
    for r in range(4):
        gather_order += _cp_zigzag_slices(4096, 4, r)
    assert sorted(gather_order) == list(range(4096))
    restore = torch.empty(4096, dtype=torch.int32)
    for gather_index, global_pos in enumerate(gather_order):
        restore[global_pos] = gather_index
    info = types.SimpleNamespace(
        prefill_qkv_padding_mask=torch.ones(4096, dtype=torch.int32),
        prefill_qkv_restore_indice=restore.contiguous(),
        prefill_actual_input_lengths_cpu=torch.tensor([4096], dtype=torch.int32),
        prefill_cp_chunk_lengths=torch.tensor([1024], dtype=torch.int32),
    )
    return info


def _build_ctx(cp_rank, prefix):
    info = _recipe_cp_info()
    return cp.build_cp_context_for_forward(
        info,
        4,
        cp_rank,
        1024,
        torch.device("cpu"),
        prefix_lengths=torch.tensor([prefix], dtype=torch.int32),
        kv_cache_sharded=False,
    )


def _meta_kwargs(ctx):
    """The meta-build arg set, mirroring prefill/forward.py's prep block."""
    return dict(
        sp_per_req=ctx.prefix_lengths.to(torch.int64).contiguous(),
        cu_seqlens=torch.tensor([0, 1024], dtype=torch.int32),
        batch_size=1,
        input_lengths=torch.tensor([1024], dtype=torch.int32),
        prefix_lengths=ctx.prefix_lengths.to(torch.int32).contiguous(),
        position_ids=ctx.global_positions.to(torch.long),
        req_id_per_token=ctx.req_id_per_token.to(torch.int32).contiguous(),
        max_seqlen_q=1024,
    )


def _make_attns(ctx, shared_freqs=None):
    freqs = (
        shared_freqs
        if shared_freqs is not None
        else (torch.arange(33000 * 8, dtype=torch.float32).reshape(33000, 8) / 1000.0)
    )
    attns = {
        0: _StubAttention(compress_ratio=0, freqs_cis=freqs, cp_ctx=None),
        4: _StubAttention(compress_ratio=4, freqs_cis=freqs, cp_ctx=None),
        128: _StubAttention(compress_ratio=128, freqs_cis=freqs, cp_ctx=None),
    }
    for a in attns.values():
        a.set_cp_ctx(ctx)
    return attns


def _legacy_build(cp_rank, prefix, tables, shared_freqs=None):
    """The eager path: context + 3-bucket metas for chunk (rank, prefix)."""
    ctx = _build_ctx(cp_rank, prefix)
    attns = _make_attns(ctx, shared_freqs)
    args = _meta_kwargs(ctx)
    sp_int = int(ctx.global_positions[0].item())
    metas = {}
    for r, attn in attns.items():
        attn._block_tables_by_type = tables
        with _bind_attn_cache(attn, _KV_CACHE, tables):
            metas[r] = attn._build_shared_prefill_meta(
                torch.zeros(1024, 4),
                sp_int,
                **args,
            )._replace(workspace=None)
        attn._block_tables_by_type = None
    return ctx, metas, attns


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class SynchronousMetadataTest(unittest.TestCase):
    """Actual builders vs independent Python coordinate oracles."""

    def _assert_cp4_coordinate_oracle(self, rank, prefix, ctx, metas):
        # Global positions: prefix + this rank's zigzag slices.
        gp = torch.tensor(
            [prefix + i for i in _cp_zigzag_slices(4096, 4, rank)],
            dtype=torch.long,
        )
        self.assertTrue(
            torch.equal(ctx.global_positions, gp),
            "ctx.global_positions",
        )

        # Indexer meta (ratio-4 bucket): T=(p+4096)//4 compressed
        # tokens, end_pos is the absolute sequence end, ks is
        # all-zero (B==1 request starts at flat-K offset 0), ke is
        # the per-token causal clamp to T.
        idx = metas[4].csa_meta.indexer_meta
        T = (prefix + 4096) // 4
        self.assertEqual(idx.T, T)
        self.assertEqual(idx.end_pos, prefix + 4096)
        self.assertTrue(
            torch.equal(idx.ks, torch.zeros(1024, dtype=torch.int32)),
            "indexer ks",
        )
        want_ke = torch.clamp((gp.to(torch.int64) + 1) // 4, max=T).to(torch.int32)
        self.assertTrue(torch.equal(idx.ke, want_ke), "indexer ke")
        self.assertEqual(idx.cu_kv_seqlens.tolist(), [0, T], "indexer cu_kv_seqlens")

        # Workspace meta for the compressed buckets: N compressed
        # rows, then min(prefix, win-1) prefix-tail rows, then the
        # 4096 fresh rows, so M = N + 4096 + min(p, 63).
        for ratio in (4, 128):
            meta = metas[ratio]
            wm = (
                meta.csa_meta.workspace_meta
                if ratio == 4
                else meta.hca_meta.workspace_meta
            )
            N = (prefix + 4096) // ratio
            want_M = N + 4096 + min(prefix, 63)
            self.assertEqual(wm.N, N, f"ratio={ratio} N")
            self.assertEqual(wm.M, want_M, f"ratio={ratio} M")
            self.assertEqual(
                wm.cmp_seq_lens.tolist(), [N], f"ratio={ratio} cmp_seq_lens"
            )
            self.assertEqual(
                wm.swa_gather_lens.tolist(),
                [4096 + min(prefix, 63)],
                f"ratio={ratio} swa_gather_lens",
            )
            self.assertEqual(
                wm.new_k_slot_in_flat.tolist(),
                [N + min(prefix, 63) + i for i in range(4096)],
                f"ratio={ratio} new_k_slot_in_flat",
            )
        for ratio in (0, 4, 128):
            self.assertEqual(
                metas[ratio].any_cont,
                prefix > 0,
                f"ratio={ratio} any_cont",
            )
            self.assertEqual(
                metas[ratio].row_seqlens_full.tolist(),
                [4096],
                f"ratio={ratio} row_seqlens_full",
            )

    def test_cp4_builders_and_tensor_fallback_match_coordinate_oracle(self):
        for drop_host_mirrors in (False, True):
            for rank in (0, 1, 2, 3):
                for prefix in (0, 4096, 28672):
                    with self.subTest(
                        drop_host=drop_host_mirrors, rank=rank, prefix=prefix
                    ):
                        ctx = _build_ctx(rank, prefix)
                        if drop_host_mirrors:
                            ctx.input_lengths_global_host = None
                            ctx.prefix_lengths_host = None
                        with patch(f"{__name__}._build_ctx", return_value=ctx):
                            built_ctx, metas, _ = _legacy_build(
                                rank, prefix, _make_tables(128)
                            )
                        self.assertIs(built_ctx, ctx)
                        self._assert_cp4_coordinate_oracle(
                            rank, prefix, built_ctx, metas
                        )

    def test_eager_metadata_propagates_and_clears_by_ratio(self):
        """Actual ``build_and_propagate_prefill_meta_fp8`` + clear."""
        for prefix in (0, 4096):
            with self.subTest(prefix=prefix):
                ctx = _build_ctx(2, prefix)
                shared_freqs = (
                    torch.arange(33000 * 8, dtype=torch.float32).reshape(33000, 8)
                    / 1000.0
                )
                ratios = (0, 4, 128, 4, 128)
                attns = [
                    _StubAttention(
                        compress_ratio=r, freqs_cis=shared_freqs, cp_ctx=None
                    )
                    for r in ratios
                ]
                for a in attns:
                    a.set_cp_ctx(ctx)
                v4 = _StubV4(attns)
                tables = _make_tables(128)
                marker = object()

                prefill_meta.build_and_propagate_prefill_meta_fp8(
                    v4,
                    torch.zeros(1024, 4),
                    int(ctx.global_positions[0].item()),
                    _KV_CACHE,
                    tables,
                    **_meta_kwargs(ctx),
                    workspace=marker,
                )

                slot_for = [a._prefill_meta_shared for a in attns]
                # Same-ratio layers share one meta object.
                self.assertIs(slot_for[1], slot_for[3], "ratio4 identity")
                self.assertIs(slot_for[2], slot_for[4], "ratio128 identity")
                self.assertIsNot(slot_for[0], slot_for[1])
                # The forward's workspace object is threaded onto every meta.
                for i, meta in enumerate(slot_for):
                    self.assertIs(meta.workspace, marker, f"layer {i} workspace")

                m0, m4, m128 = slot_for[0], slot_for[1], slot_for[2]
                # Ratio-specific geometry stays independent.
                self.assertEqual(m4.csa_meta.workspace_meta.N, (prefix + 4096) // 4)
                self.assertEqual(m128.hca_meta.workspace_meta.N, (prefix + 4096) // 128)
                self.assertEqual(m4.csa_meta.indexer_meta.T, (prefix + 4096) // 4)
                self.assertEqual(m4.csa_meta.indexer_meta.end_pos, prefix + 4096)
                # Reused common fields alias the ratio-0 source tensors.
                for m in (m4, m128):
                    self.assertIs(m.topk_idxs, m0.topk_idxs, "topk_idxs shared")
                    self.assertIs(
                        m.row_seqlens_full,
                        m0.row_seqlens_full,
                        "row_seqlens_full shared",
                    )
                    self.assertIsNot(m.swa_meta, m0.swa_meta)
                    for field, val, val0 in (
                        (
                            "slot_mapping",
                            m.swa_meta.slot_mapping,
                            m0.swa_meta.slot_mapping,
                        ),
                        (
                            "query_start_loc",
                            m.swa_meta.query_start_loc,
                            m0.swa_meta.query_start_loc,
                        ),
                        (
                            "combined_seq_lens",
                            m.swa_meta.combined_seq_lens,
                            m0.swa_meta.combined_seq_lens,
                        ),
                        (
                            "topk_length_kv_full",
                            m.swa_meta.topk_length_kv_full,
                            m0.swa_meta.topk_length_kv_full,
                        ),
                        (
                            "slot_compaction",
                            m.swa_meta.slot_compaction,
                            m0.swa_meta.slot_compaction,
                        ),
                    ):
                        self.assertIs(val, val0, f"swa_meta.{field} shared")
                # Compressed-RoPE buckets reuse one gathered freqs_cis.
                self.assertIs(m4.freqs_cis, m128.freqs_cis, "freqs_cis shared")
                for m in (m0, m4, m128):
                    self.assertEqual(
                        m.freqs_cis_source_id, id(shared_freqs), "freqs source id"
                    )

                # The real clear walks every layer and empties the slot.
                prefill_meta.clear_prefill_meta_shared_fp8(v4)
                for a in attns:
                    self.assertIsNone(a._prefill_meta_shared, "cleared slot")

    def test_full_cp_gather_is_used_for_ordinary_and_irregular_geometry(self):
        for full_len in (4096, 40):
            for rank in (0, 1, 2, 3):
                for start_pos in (0, 4096):
                    with self.subTest(
                        full_len=full_len, rank=rank, start_pos=start_pos
                    ):
                        full = torch.arange(full_len * 8, dtype=torch.float32).reshape(
                            full_len, 8
                        )
                        local = full[
                            torch.tensor(
                                _cp_zigzag_slices(full_len, 4, rank), dtype=torch.long
                            )
                        ].contiguous()
                        self.assertEqual(tuple(local.shape), (full_len // 4, 8))
                        launched = []
                        marker = object()
                        harness = types.SimpleNamespace(
                            overlap=1,
                            head_dim=2,
                            _state_pool_3d=torch.zeros(1, 1, 1),
                            _kv_pool_view=torch.zeros(1, 1, 1),
                            _state_block_table=None,
                            _kv_block_table=None,
                            _kv_eb=1,
                            _cp_ctx=types.SimpleNamespace(
                                cp_size=4, seq_len_full=full_len
                            ),
                            _project_prefill=lambda x: x,
                            _cp_profile_name=lambda _label: "test",
                            _cp_role="main",
                            _launch=lambda *a, **kw: launched.append((a, kw)),
                        )
                        meta = types.SimpleNamespace(
                            positions=torch.arange(full_len, dtype=torch.long),
                            is_batched=True,
                        )
                        handle = object()
                        start_calls, wait_calls = [], []

                        def fake_start(local_2d, cp_ctx, stream=None, **kwargs):
                            start_calls.append(((local_2d, cp_ctx, stream), kwargs))
                            return handle

                        def fake_wait(h):
                            wait_calls.append(h)
                            return full

                        with (
                            patch.object(
                                compressor_mod,
                                "cp_all_gather_full_async",
                                side_effect=fake_start,
                            ),
                            patch.object(
                                compressor_mod,
                                "cp_wait_gather_full",
                                side_effect=fake_wait,
                            ),
                        ):
                            self.assertIsNone(
                                compressor_mod.CompressorFP8.forward(
                                    harness,
                                    local,
                                    start_pos,
                                    meta=meta,
                                    workspace=marker,
                                )
                            )
                        self.assertEqual(len(start_calls), 1)
                        self.assertEqual(wait_calls, [handle])
                        (args, kwargs) = start_calls[0]
                        self.assertTrue(torch.equal(args[0], local))
                        self.assertIs(args[1], harness._cp_ctx)
                        self.assertIsNone(args[2])
                        self.assertIs(kwargs["workspace"], marker)
                        self.assertEqual(kwargs["cp_role"], "main")
                        self.assertEqual(len(launched), 1)
                        kv_flat, score_flat, meta_arg = launched[0][0]
                        self.assertTrue(
                            torch.equal(torch.cat([kv_flat, score_flat], dim=1), full)
                        )
                        self.assertIs(meta_arg, meta)
                        self.assertIsNone(launched[0][1]["seq_start"])


_StubKvCache.group_tags = [
    kv_cache_utils.SWA_KV,
    kv_cache_utils.CSA_KV,
    kv_cache_utils.HCA_KV,
    kv_cache_utils.INDEXER_KV,
    kv_cache_utils.INDEXER_STATE,
    kv_cache_utils.CSA_STATE,
    kv_cache_utils.HCA_STATE,
]

_KV_CACHE = _StubKvCache()

_EB = {
    kv_cache_utils.SWA_KV: 32,
    kv_cache_utils.CSA_KV: 64,
    kv_cache_utils.HCA_KV: 2,
    kv_cache_utils.INDEXER_KV: 64,
    kv_cache_utils.INDEXER_STATE: 8,
    kv_cache_utils.CSA_STATE: 8,
    kv_cache_utils.HCA_STATE: 8,
}


def setUpModule():
    patches = [
        patch.object(
            attn_mod,
            "make_compressed_k_pool_reader",
            _make_compressed_k_pool_reader_stub,
        ),
        patch.object(attn_mod, "LocalPoolReader", _LocalPoolReaderStub),
        patch.object(arch_mod, "is_sm120", side_effect=lambda device=None: False),
        patch.object(arch_mod, "is_sm12x", side_effect=lambda: False),
        patch.object(
            compressor_mod,
            "build_prepare_metadata_args",
            _build_prepare_metadata_args_unsupported,
        ),
        patch.object(
            compressor_mod,
            "_build_prefill_positions",
            _build_prefill_positions_unexpected,
        ),
    ]
    for p in patches:
        p.start()
        unittest.addModuleCleanup(p.stop)


if __name__ == "__main__":
    unittest.main()
