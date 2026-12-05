"""CUDA exactness coverage for cross-ratio prefill metadata reuse."""

from __future__ import annotations

import unittest
from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.cp import CPContext
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
    build_cp_byte_sliced_slot_compaction,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    AttentionFP8,
    PrefillMeta,
    SwaPrefillMeta,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import SWA_KV

_SWA_FP8_ENTRY_BYTES = 584


class _StubKvCache:
    group_tags, seq_size_per_block, kernel_seq_size_per_block = [SWA_KV], 16, 8

    def get_seq_size_per_block(self, _tag: str) -> int:
        return self.seq_size_per_block

    def get_kernel_seq_size_per_block(self, _tag: str) -> int:
        return self.kernel_seq_size_per_block


class _MetadataAttention:
    """Minimal owner for the production common/SWA metadata methods."""

    _build_shared_prefill_meta = AttentionFP8._build_shared_prefill_meta
    _build_swa_prefill_meta_varlen = AttentionFP8._build_swa_prefill_meta_varlen
    _validate_reusable_prefill_common = AttentionFP8._validate_reusable_prefill_common

    def __init__(
        self,
        *,
        compress_ratio: int,
        freqs_cis: torch.Tensor,
        cp_ctx: CPContext,
        block_table: torch.Tensor,
        entries_per_block: int,
    ) -> None:
        self.compress_ratio, self.freqs_cis, self.rope_head_dim, self.window_size = (
            int(compress_ratio),
            freqs_cis,
            int(freqs_cis.shape[-1]) * 2,
            8,
        )
        (
            self._cp_ctx,
            self._kv_cache,
            self._block_tables_by_type,
            self._entries_per_block,
        ) = (cp_ctx, _StubKvCache(), {SWA_KV: block_table}, int(entries_per_block))
        nb = int(block_table.max().item()) + 1
        lsb = self._entries_per_block * _SWA_FP8_ENTRY_BYTES // int(cp_ctx.cp_size)
        self._raw_swa_pool = torch.empty(
            (nb, lsb), dtype=torch.uint8, device=block_table.device
        )

    def _ensure_freqs_cis_bound(self) -> None:
        pass

    def _build_csa_prefill_meta(self, *args: Any, **kwargs: Any) -> None:
        return None

    def _build_hca_prefill_meta(self, *args: Any, **kwargs: Any) -> None:
        return None

    def _pool_entries_per_block(self, tag: str) -> int:
        return self._entries_per_block if tag == SWA_KV else 0

    def _pool_raw_u8(self, tag: str) -> Optional[torch.Tensor]:
        return self._raw_swa_pool if tag == SWA_KV else None

    def _swa_cp_byte_sliced(self) -> bool:
        return int(self._cp_ctx.cp_size) > 1 and bool(self._cp_ctx.kv_cache_sharded)

    def _swa_entries_per_block(self) -> int:
        if not self._swa_cp_byte_sliced():
            return self._entries_per_block
        return (
            int(self._raw_swa_pool.shape[1]) * int(self._cp_ctx.cp_size)
        ) // _SWA_FP8_ENTRY_BYTES

    def _build_swa_cp_byte_compaction(
        self,
        slot_mapping: torch.Tensor,
        full_entries_per_block: int,
        validation_site: str,
        negative_mode: str,
        gather_lens: Optional[torch.Tensor] = None,
    ) -> Optional[CPByteSlicedSlotCompaction]:
        if not self._swa_cp_byte_sliced():
            return None
        return build_cp_byte_sliced_slot_compaction(
            slot_mapping,
            full_entries_per_block=full_entries_per_block,
            num_blocks=int(self._raw_swa_pool.shape[0]),
            validation_site=validation_site,
            negative_mode=negative_mode,
            gather_lens=gather_lens,
        )


def _assert_exact(
    test: unittest.TestCase, actual: Any, expected: Any, path: str
) -> None:
    """Recursively compare every metadata tensor, scalar, and optional field."""
    test.assertIs(type(actual), type(expected), path)
    if type(actual) is torch.Tensor:
        test.assertEqual(
            (actual.dtype, actual.device, tuple(actual.shape)),
            (expected.dtype, expected.device, tuple(expected.shape)),
            path,
        )
        test.assertTrue(torch.equal(actual, expected), path)
        return
    if tuple in type(actual).__bases__:
        for name, act_v, exp_v in zip(actual._fields, actual, expected):
            _assert_exact(test, act_v, exp_v, f"{path}.{name}")
        return
    if type(actual) is tuple:
        test.assertEqual(len(actual), len(expected), path)
        for idx, (act_v, exp_v) in enumerate(zip(actual, expected)):
            _assert_exact(test, act_v, exp_v, f"{path}[{idx}]")
        return
    if type(actual) is CPContext:
        test.assertIs(actual, expected, path)
        return
    test.assertEqual(actual, expected, path)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton metadata")
class PrefillCommonMetadataCudaTest(unittest.TestCase):
    def _init_batch(
        self,
        cp_size: int,
        sharded: bool,
        inp_l,
        inp_g,
        pf_l,
        cu_l,
        cu_g,
        pos_l,
        req_l,
        rel_l,
        pf0: int,
        n_g: int,
        sl_tot: int,
        unpad_n: int,
        chunks,
    ):
        dev = self.device
        t32, t64 = lambda v: torch.tensor(
            v, dtype=torch.int32, device=dev
        ), lambda v: torch.tensor(v, dtype=torch.long, device=dev)
        self.input_lengths, self.input_lengths_global = t32(inp_l), t32(inp_g)
        self.prefix_lengths = t32(pf_l)
        self.sp_per_req = self.prefix_lengths.to(torch.int64)
        self.cu_seqlens, self.cu_seqlens_global = t32(cu_l), t32(cu_g)
        self.position_ids, self.req_id_per_token = t64(pos_l), t32(req_l)
        self.cp_ctx = CPContext(
            cp_size,
            0,
            sum(inp_l),
            cp_size * sum(inp_l),
            n_g,
            t64(rel_l),
            pf0,
            self.position_ids,
            torch.ones(sum(inp_l), dtype=torch.bool, device=dev),
            torch.arange(unpad_n, dtype=torch.long, device=dev),
            sl_tot,
            object(),
            self.req_id_per_token,
            self.sp_per_req,
            self.input_lengths_global,
            self.cu_seqlens_global,
            unpad_restore_is_prefix=True,
            chunk_lengths_per_req=chunks,
            kv_cache_sharded=sharded,
            input_lengths_global_host=tuple(inp_g),
            prefix_lengths_host=tuple(pf_l),
        )
        self.x = torch.empty((sum(inp_l), 16), dtype=torch.bfloat16, device=dev)

    def setUp(self) -> None:
        dev = self.device = torch.device("cuda")
        self.entries_per_block = 8
        self._init_batch(
            2,
            True,
            [3, 2],
            [5, 3],
            [10, 20],
            [0, 3, 5],
            [0, 5, 8],
            [10, 11, 14, 20, 22],
            [0, 0, 0, 1, 1],
            [0, 1, 4, 0, 2],
            10,
            8,
            23,
            8,
            (3, 2),
        )
        self.block_table = torch.tensor(
            [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=dev
        )
        pos = torch.arange(64, dtype=torch.float32, device=dev)[:, None].expand(-1, 4)
        self.base_rope = torch.complex(
            pos, torch.zeros((64, 4), dtype=torch.float32, device=dev)
        )
        self.compressed_rope = torch.complex(
            pos + 1000.0, torch.ones((64, 4), dtype=torch.float32, device=dev)
        )

    def _owner(self, ratio: int) -> _MetadataAttention:
        return _MetadataAttention(
            compress_ratio=ratio,
            freqs_cis=self.base_rope if ratio == 0 else self.compressed_rope,
            cp_ctx=self.cp_ctx,
            block_table=self.block_table,
            entries_per_block=self.entries_per_block,
        )

    def _build(
        self,
        owner: _MetadataAttention,
        *,
        reuse_common_meta: Optional[PrefillMeta] = None,
        reuse_freqs_meta: Optional[PrefillMeta] = None,
    ) -> PrefillMeta:
        return owner._build_shared_prefill_meta(
            self.x,
            int(self.sp_per_req[0].item()),
            sp_per_req=self.sp_per_req,
            cu_seqlens=self.cu_seqlens,
            batch_size=2,
            input_lengths=self.input_lengths,
            prefix_lengths=self.prefix_lengths,
            position_ids=self.position_ids,
            req_id_per_token=self.req_id_per_token,
            max_seqlen_q=3,
            reuse_common_meta=reuse_common_meta,
            reuse_freqs_meta=reuse_freqs_meta,
        )

    def _build_references_and_reused(
        self,
    ) -> tuple[dict[int, PrefillMeta], dict[int, PrefillMeta]]:
        refs = {r: self._build(self._owner(r)) for r in (0, 4, 128)}
        r0 = self._build(self._owner(0))
        r4 = self._build(self._owner(4), reuse_common_meta=r0)
        r128 = self._build(self._owner(128), reuse_common_meta=r0, reuse_freqs_meta=r4)
        reused = {0: r0, 4: r4, 128: r128}
        torch.cuda.synchronize(self.device)
        for r in (0, 4, 128):
            _assert_exact(self, reused[r], refs[r], f"ratio{r}")
        self.assertIsNot(r0.freqs_cis, r4.freqs_cis)
        self.assertFalse(torch.equal(r0.freqs_cis, r4.freqs_cis))
        self.assertIs(r128.freqs_cis, r4.freqs_cis)
        return refs, reused

    def test_cp_b2_reused_metadata_matches_three_independent_builds(self) -> None:
        _, reused = self._build_references_and_reused()
        r0 = reused[0]
        for meta in (reused[4], reused[128]):
            for a, b in (
                (meta.topk_idxs, r0.topk_idxs),
                (meta.row_seqlens_full, r0.row_seqlens_full),
                (meta.swa_meta.slot_mapping, r0.swa_meta.slot_mapping),
                (meta.swa_meta.slot_compaction, r0.swa_meta.slot_compaction),
            ):
                self.assertIs(a, b)
        self.assertIs(type(r0.swa_meta), SwaPrefillMeta)
        self.assertIsNotNone(r0.swa_meta.slot_compaction)
        self.assertEqual(
            (tuple(r0.swa_meta.slot_mapping.shape), tuple(r0.topk_idxs.shape)),
            ((8,), (5, 8)),
        )


if __name__ == "__main__":
    unittest.main()
