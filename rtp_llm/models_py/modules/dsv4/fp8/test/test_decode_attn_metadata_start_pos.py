"""CUDA tests for DSv4 FP8 decode metadata start-position selection."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Optional

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as ku
from rtp_llm.models_py.modules.dsv4.fp8.decode.paged_topk_translator import (
    translate_local_to_global_slots as xlate,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

t32, eq = fu.t32, fu.eq
_KVS = (ku.SWA_KV, ku.CSA_KV, ku.INDEXER_KV, ku.HCA_KV)
_STS = (ku.CSA_STATE, ku.INDEXER_STATE, ku.HCA_STATE)
_ALL_P = _KVS + _STS
_mm = fu.load_fp8_submodule(
    "dsv4_fp8_decode_attn_metadata_under_test", "decode/decode_attn_metadata.py"
)
alloc_m, build_m, upd_m = (
    _mm.allocate_decode_metadata_fp8,
    _mm.build_decode_metadata_fp8,
    _mm.update_decode_metadata_in_place_fp8,
)


def _pkw(btm, epb, tpb):
    return {
        "paged_block_tables": btm,
        "paged_pool_entries_per_block": epb,
        "paged_pool_tokens_per_block": tpb,
    }


def _ref_slots(
    bt,
    pos,
    ridx,
    *,
    epb: int,
    tpb: int,
    ratio: int = 1,
    wrap: bool = False,
    ring: Optional[int] = None,
):
    p, r, bl = pos.long(), ridx.long(), bt.long()
    if ratio > 1:
        on = ((p + 1) % ratio) == 0
        cp = torch.where(on, (p + 1) // ratio - 1, -1)
        bid = bl[
            r, (torch.where(on, cp, 0) // (tpb // ratio)).clamp(0, bl.shape[1] - 1)
        ]
        return torch.where(
            on & (bid > 0), bid * epb + (torch.where(on, cp, 0) % epb), -1
        )
    if wrap:
        bid = bl[r, (p // epb) % bl.shape[1]]
        return torch.where(bid > 0, bid * epb + (p % epb), -1)
    bis = p // tpb
    bid = bl[r, bis.clamp(0, bl.shape[1] - 1)]
    return torch.where(
        (p >= 0) & (bis < bl.shape[1]) & (bid > 0), bid * epb + (p % ring), -1
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused decode meta")
class TestDecodeMetadataStartPos(unittest.TestCase):
    def test_paged_pool_layouts_and_global_translation(self):
        dev, ql = torch.device("cuda"), 3
        spu = {
            at: (
                (
                    256
                    if "state" in at or at == ku.SWA_KV
                    else (64 if at != ku.HCA_KV else 2)
                ),
                256,
                4,
            )
            for at in _ALL_P
        }
        bases = tuple(zip(_ALL_P, (11, 101, 301, 501, 701, 901, 1101)))
        mk_bt = lambda bs_l, w: torch.stack(
            [torch.arange(b, b + w, dtype=torch.int32, device=dev) for b in bs_l]
        )
        btu = {at: mk_bt((base, base + 100), 4) for at, base in bases}
        sps = {
            ku.SWA_KV: (132, 16384, 130),
            ku.CSA_KV: (32, 128, 130),
            ku.INDEXER_KV: (32, 128, 130),
            ku.HCA_KV: (1, 128, 130),
        }
        bts = {at: mk_bt((base, base + 1000), 130) for at, base in bases[:4]}
        for ms, pf, spc, btm in (
            (1024, [2, 254], spu, btu),
            (32768, [0, 16382], sps, bts),
        ):
            meta = alloc_m(2, ql, 128, 512, ms, [4, 128], 16, dev, paged_pool_specs=spc)
            epb, tpb = {k: v[0] for k, v in spc.items()}, {
                k: v[1] for k, v in spc.items()
            }
            ai = SimpleNamespace(
                is_prefill=True,
                is_target_verify=True,
                sequence_lengths=t32([], dev),
                prefix_lengths=t32(pf, dev),
                prefix_lengths_device=None,
                sequence_lengths_plus_1_device=None,
            )
            upd_m(meta, ai, forbid_realloc=True, **_pkw(btm, epb, tpb))
            T, pos = 6, t32([p + d for p in pf for d in range(ql)], dev).long()
            ridx = t32([0, 0, 0, 1, 1, 1], dev).long()
            eq(
                meta.pool_write_slot_mappings[ku.SWA_KV][:T],
                _ref_slots(
                    btm[ku.SWA_KV],
                    pos,
                    ridx,
                    epb=epb[ku.SWA_KV],
                    tpb=tpb[ku.SWA_KV],
                    ring=epb[ku.SWA_KV],
                ),
            )
            for at, rt in ((ku.CSA_KV, 4), (ku.INDEXER_KV, 4), (ku.HCA_KV, 128)):
                eq(
                    meta.pool_write_slot_mappings[at][:T],
                    _ref_slots(btm[at], pos, ridx, epb=epb[at], tpb=tpb[at], ratio=rt),
                )
            for st in _STS:
                if st in spc:
                    eq(
                        meta.compressor_state_slot_mappings[st][:T],
                        _ref_slots(
                            btm[st], pos, ridx, epb=epb[st], tpb=tpb[st], wrap=True
                        ),
                    )
            rid = meta.req_id_per_token[:T]
            eq(
                meta.swa_global_slots[:T],
                xlate(
                    rid,
                    btm[ku.SWA_KV],
                    meta.swa_abs_idx[:2].reshape(T, 128),
                    epb[ku.SWA_KV],
                    tpb[ku.SWA_KV],
                ),
            )
            eq(
                meta.hca_cmp_global_slots[:T],
                xlate(
                    rid,
                    btm[ku.HCA_KV],
                    meta.topk_total_by_ratio[128][:2, :, 128:].reshape(T, -1),
                    epb[ku.HCA_KV],
                    epb[ku.HCA_KV],
                ),
            )


class TestDecodeMetadataDevicePriorityAndFusedParity(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_device_tensors_take_precedence_over_stale_host_tensors(self):
        dev = torch.device("cuda")
        cases = (
            (
                SimpleNamespace(
                    is_target_verify=False,
                    is_prefill=False,
                    sequence_lengths=t32([3, 4], "cpu"),
                    sequence_lengths_plus_1_device=t32([11, 22], dev),
                ),
                1,
                [10, 21],
            ),
            (
                SimpleNamespace(
                    is_target_verify=True,
                    is_prefill=False,
                    prefix_lengths=t32([5, 6], "cpu"),
                    prefix_lengths_device=t32([100, 200], dev),
                ),
                4,
                [100, 200],
            ),
            (
                SimpleNamespace(
                    is_target_verify=False,
                    is_prefill=False,
                    sequence_lengths=t32([3, 4], "cpu"),
                ),
                1,
                [3, 4],
            ),
        )
        for ai, ql, exp in cases:
            self.assertEqual(
                _mm._build_start_pos_from_attention_inputs(
                    ai, dev, max_seq_len=512, q_len=ql
                ).tolist(),
                exp,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_update_decode_metadata_in_place_matches_eager_on_cuda(self):
        dev, max_bs, win, mb, ratios = torch.device("cuda"), 4, 128, 12, [4, 128]
        epb = dict(zip(_ALL_P, (132, 32, 32, 1, 4, 4, 2)))
        tpb = dict(zip(_ALL_P, (16384, 128, 128, 128, 64, 64, 128)))
        bts = {}
        for i, p in enumerate(_ALL_P):
            rs = [
                torch.arange(
                    (i + 1) * 100 + r * 20,
                    (i + 1) * 100 + r * 20 + mb,
                    dtype=torch.int32,
                    device=dev,
                )
                for r in range(max_bs)
            ]
            rs[-1][-2:] = -1
            bts[p] = torch.stack(rs)
        ckw = dict(
            window_size=win,
            head_dim=64,
            max_seq_len=1024,
            compress_ratios=ratios,
            index_topk=512,
            device=dev,
            paged_pool_entries_per_block=epb,
            paged_pool_tokens_per_block=tpb,
        )
        for ql in (1, 4):
            meta = build_m(
                torch.zeros(max_bs, dtype=torch.int32, device=dev),
                q_len=ql,
                paged_block_tables=bts,
                **ckw,
            )
            for bs, tv, spv in (
                (max_bs, False, [3, 127, 128, 515]),
                (3, True, [0, 125, 384]),
            ):
                T = bs * ql
                extra = (
                    {
                        "prefix_lengths": torch.full((bs,), 9999, dtype=torch.int32),
                        "prefix_lengths_device": t32(spv, dev),
                    }
                    if tv
                    else {
                        "sequence_lengths": torch.full((bs,), 9999, dtype=torch.int32),
                        "sequence_lengths_plus_1_device": t32(
                            [v + 1 for v in spv], dev
                        ),
                    }
                )
                sa, sbt = SimpleNamespace(
                    is_target_verify=tv, is_prefill=False, **extra
                ), {p: t[:bs] for p, t in bts.items()}
                eager = build_m(sa, q_len=ql, paged_block_tables=sbt, **ckw)
                upd_m(
                    meta,
                    sa,
                    forbid_realloc=True,
                    **_pkw(sbt, epb, tpb),
                    capture_full_width_lengths=False,
                )
                for nm, mv, ev, lim in (
                    ("start_pos", meta.start_pos, eager.start_pos, bs),
                    ("position_ids", meta.position_ids, eager.position_ids, T),
                    (
                        "position_ids_long",
                        meta.position_ids_long,
                        eager.position_ids_long,
                        T,
                    ),
                    (
                        "slot_mapping_swa",
                        meta.slot_mapping_swa,
                        eager.slot_mapping_swa,
                        T,
                    ),
                    (
                        "topk_window_idxs",
                        meta.topk_window_idxs,
                        eager.topk_window_idxs,
                        bs,
                    ),
                    (
                        "topk_buffer_compressed",
                        meta.topk_buffer_compressed,
                        eager.topk_buffer_compressed,
                        bs,
                    ),
                    ("swa_abs_idx", meta.swa_abs_idx, eager.swa_abs_idx, bs),
                    (
                        "swa_global_slots",
                        meta.swa_global_slots,
                        eager.swa_global_slots,
                        T,
                    ),
                    (
                        "hca_cmp_global_slots",
                        meta.hca_cmp_global_slots,
                        eager.hca_cmp_global_slots,
                        T,
                    ),
                    (
                        "swa_topk_length",
                        meta.swa_topk_length,
                        eager.swa_topk_length,
                        bs,
                    ),
                ):
                    eq(mv[:lim], ev, nm)
                for r in ratios:
                    for nm, md_r, ed_r, lim in (
                        (
                            "slot_mapping_compressed",
                            meta.slot_mapping_compressed,
                            eager.slot_mapping_compressed,
                            T,
                        ),
                        (
                            "compressed_lens",
                            meta.compressed_lens,
                            eager.compressed_lens,
                            bs,
                        ),
                        (
                            "compressed_lens_per_token",
                            meta.compressed_lens_per_token,
                            eager.compressed_lens_per_token,
                            bs,
                        ),
                        (
                            "topk_total_by_ratio",
                            meta.topk_total_by_ratio,
                            eager.topk_total_by_ratio,
                            bs,
                        ),
                        (
                            "compressed_topk_length_by_ratio",
                            meta.compressed_topk_length_by_ratio,
                            eager.compressed_topk_length_by_ratio,
                            bs,
                        ),
                    ):
                        eq(md_r[r][:lim], ed_r[r], f"{nm}[{r}]")
                for p in _KVS:
                    eq(
                        meta.pool_write_slot_mappings[p][:T],
                        eager.pool_write_slot_mappings[p],
                    )
                for sp in _STS:
                    eq(
                        meta.compressor_state_slot_mappings[sp][:T],
                        eager.compressor_state_slot_mappings[sp],
                    )
            meta.swa_topk_length.fill_(777)
            for r in ratios:
                meta.compressed_topk_length_by_ratio[r].fill_(888)
            sa_c = SimpleNamespace(
                is_target_verify=False,
                is_prefill=False,
                sequence_lengths_plus_1_device=t32([2] * max_bs, dev),
            )
            upd_m(
                meta,
                sa_c,
                forbid_realloc=True,
                **_pkw(bts, epb, tpb),
                capture_full_width_lengths=True,
            )
            self.assertEqual(meta.swa_topk_length[:max_bs].tolist(), [win] * max_bs)
            for r in ratios:
                self.assertEqual(
                    meta.compressed_topk_length_by_ratio[r][:max_bs].tolist(),
                    [int(meta.topk_total_by_ratio[r].shape[-1]) - win] * max_bs,
                )


class DecodeFmhaAndAttentionInitRegressionTest(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA required for DSv4DecodeFmhaImplFP8"
    )
    def test_decode_fmha_impl_zero_arg_subclass_update_no_collision(self) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplConfigFP8,
            DSv4DecodeFmhaImplFP8,
        )

        class _SubImpl(DSv4DecodeFmhaImplFP8):
            def __init__(self, cfg, dev, attn_inputs):
                self.sub_calls = 0
                super().__init__(cfg, dev, attn_inputs)

            def _update(self) -> None:
                self.sub_calls += 1

        dev = torch.device("cuda")
        cfg = DSv4DecodeFmhaImplConfigFP8(
            max_batch_size=2,
            q_len=1,
            window_size=16,
            head_dim=512,
            max_seq_len=64,
            compress_ratios=[4],
            index_topk=16,
            paged_pool_specs={ku.SWA_KV: (16, 16, 4)},
            group_tags=[ku.SWA_KV],
        )

        def _make_inputs(seqs):
            return {
                ku.SWA_KV: SimpleNamespace(
                    is_prefill=False,
                    is_target_verify=False,
                    sequence_lengths=torch.tensor(seqs, dtype=torch.int32),
                    sequence_lengths_plus_1_device=torch.tensor(
                        [s + 1 for s in seqs], dtype=torch.int32, device=dev
                    ),
                    prefix_lengths=torch.zeros(2, dtype=torch.int32),
                    kv_cache_kernel_block_id_device=torch.arange(
                        1, 9, dtype=torch.int32, device=dev
                    ).view(2, 4),
                )
            }

        impl = _SubImpl(cfg, dev, _make_inputs([2, 4]))
        self.assertEqual(impl.sub_calls, 0)
        self.assertEqual(impl.metadata.start_pos.tolist(), [2, 4])

        impl.prepare(_make_inputs([3, 5]))
        self.assertEqual(impl.sub_calls, 0)
        self.assertEqual(impl.metadata.start_pos.tolist(), [3, 5])

        impl.update_on_device(_make_inputs([6, 7]))
        self.assertEqual(impl.sub_calls, 0)
        self.assertEqual(impl.metadata.start_pos.tolist(), [6, 7])

        impl.prepare_cuda_graph(_make_inputs([8, 9]))
        self.assertEqual(impl.sub_calls, 0)
        self.assertEqual(impl.metadata.start_pos.tolist(), [8, 9])

    def test_attention_fp8_rope_o_seq_len_gated_by_ratio(self) -> None:
        from unittest.mock import patch

        from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as idx_score
        from rtp_llm.models_py.modules.dsv4.fp8 import attention as attn_m
        from rtp_llm.utils.model_weight import W

        bf16, f8, ue = torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu
        lw = {
            W.v4_attn_wkv_w: torch.zeros(512, 128, dtype=f8),
            W.v4_attn_wkv_s: torch.ones(4, 1, dtype=ue),
            W.v4_attn_kv_norm: torch.ones(512, dtype=bf16),
            W.v4_attn_wq_a_w: torch.zeros(128, 128, dtype=f8),
            W.v4_attn_wq_a_s: torch.ones(1, 1, dtype=ue),
            W.v4_attn_wq_b_w: torch.zeros(2048, 128, dtype=f8),
            W.v4_attn_wq_b_s: torch.ones(16, 1, dtype=ue),
            W.v4_attn_wo_a_w: torch.zeros(128, 2048, dtype=f8),
            W.v4_attn_wo_a_s: torch.ones(1, 16, dtype=ue),
            W.v4_attn_wo_b_w: torch.zeros(128, 128, dtype=f8),
            W.v4_attn_wo_b_s: torch.ones(1, 1, dtype=ue),
            W.v4_attn_q_norm: torch.ones(128, dtype=bf16),
            W.v4_attn_sink: torch.zeros(4, dtype=torch.float32),
            W.v4_compressor_ape: torch.zeros(4, 1024, dtype=torch.float32),
            W.v4_compressor_wkv: torch.zeros(1024, 128, dtype=bf16),
            W.v4_compressor_wgate: torch.zeros(1024, 128, dtype=bf16),
            W.v4_compressor_norm: torch.ones(512, dtype=bf16),
            W.v4_indexer_wq_b_w: torch.zeros(512, 128, dtype=f8),
            W.v4_indexer_wq_b_s: torch.ones(4, 1, dtype=ue),
            W.v4_indexer_weights_proj_w: torch.zeros(4, 128, dtype=bf16),
            W.v4_indexer_compressor_ape: torch.zeros(4, 256, dtype=torch.float32),
            W.v4_indexer_compressor_wkv: torch.zeros(256, 128, dtype=bf16),
            W.v4_indexer_compressor_wgate: torch.zeros(256, 128, dtype=bf16),
            W.v4_indexer_compressor_norm: torch.ones(128, dtype=bf16),
        }
        common = dict(
            layer_id=0,
            dim=128,
            n_heads=4,
            q_lora_rank=128,
            head_dim=512,
            rope_head_dim=64,
            o_lora_rank=128,
            o_groups=1,
            window_size=128,
            compress_rope_theta=160000.0,
            rope_theta=10000.0,
            rope_factor=16.0,
            beta_fast=32,
            beta_slow=1,
            original_seq_len=32768,
            max_batch_size=8,
            max_seq_len=65536,
            index_n_heads=4,
            index_head_dim=128,
            index_topk=64,
            norm_eps=1e-6,
            layer_weights=lw,
            tp_size=1,
            tp_rank=0,
        )
        lw_hca = dict(lw)
        lw_hca.update(
            {
                W.v4_compressor_ape: torch.zeros(128, 512, dtype=torch.float32),
                W.v4_compressor_wkv: torch.zeros(512, 128, dtype=bf16),
                W.v4_compressor_wgate: torch.zeros(512, 128, dtype=bf16),
            }
        )
        with (
            patch.object(attn_m, "_v4_fp8_linear", lambda w, s: torch.nn.Module()),
            patch.object(
                attn_m,
                "_prepare_wo_a_stacked",
                lambda wow, wos, ng, r, k: (wow.view(ng, r, k), wos),
            ),
            patch.object(idx_score, "has_fp8_paged_mqa_logits", lambda: True),
        ):
            attn_swa = attn_m.AttentionFP8(compress_ratio=0, **common)
            attn_csa = attn_m.AttentionFP8(compress_ratio=4, **common)
            hca_common = dict(common)
            hca_common["layer_weights"] = lw_hca
            attn_hca = attn_m.AttentionFP8(compress_ratio=128, **hca_common)
            attn_commit = attn_m.CommitOnlyAttentionFP8(compress_ratio=0, **common)
        expected_scale = common["head_dim"] ** -0.5
        self.assertEqual(attn_swa._rope_o_seq_len, 0)
        self.assertEqual(attn_csa._rope_o_seq_len, 32768)
        self.assertEqual(attn_hca._rope_o_seq_len, 32768)
        self.assertEqual(attn_commit._rope_o_seq_len, 0)
        for mod in (attn_swa, attn_csa, attn_hca, attn_commit):
            self.assertEqual(mod.softmax_scale, expected_scale)


if __name__ == "__main__":
    unittest.main()
