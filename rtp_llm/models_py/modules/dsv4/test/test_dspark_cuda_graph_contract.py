import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dsv4_test_utils as _u
import torch

import rtp_llm.models_py.model_desc.deepseek_v4_dspark_model as dspark_mod
from rtp_llm.models_py.model_desc.deepseek_v4_dspark_model import DeepSeekV4DSparkModel
from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows


def _harness(gamma: int = 5) -> DeepSeekV4DSparkModel:
    m = _u.bare_module(DeepSeekV4DSparkModel)
    m._gen_num_per_cycle, m._dspark_commit_cp_enabled, m._dspark_kv_cache_sharded = (
        gamma,
        False,
        False,
    )
    m.kv_cache, m.tp_size, m.tp_rank = None, 2, 0
    m._v4_args = SimpleNamespace(window_size=128, dim=8, vocab_size=17)
    return m


def _fake_attn_cls(*, byte_sliced: bool = False):
    class FakeAttention:
        compress_ratio, rope_head_dim, head_dim, eps = 0, 2, 4, 1e-6

        def __init__(self) -> None:
            (
                self._byte_sliced,
                self._kv_cache,
                self._block_tables_by_type,
                self._cp_ctx,
            ) = (byte_sliced, None, {}, None)
            self.freqs_cis, self.wkv, self.kv_norm = (
                torch.zeros((32, 2)),
                object(),
                object(),
            )
            self.raw_pool, self.compaction = (
                torch.zeros((64,), dtype=torch.uint8),
                object(),
            )

        _ensure_freqs_cis_bound = lambda self: None
        _pool_entries_per_block = lambda self, _r: 134
        _swa_entries_per_block = lambda self: 16 if self._byte_sliced else 134
        _swa_cp_byte_sliced = lambda self: self._byte_sliced
        _pool_view_3d_fp8 = lambda self, _r: torch.zeros(
            (4 if self._byte_sliced else 2, self._swa_entries_per_block(), 1),
            dtype=torch.uint8,
        )
        _pool_raw_u8 = lambda self, _r: self.raw_pool
        _build_swa_cp_byte_compaction = lambda self, *_a, **_kw: self.compaction
        _lin = lambda self, _w, x: x

    return FakeAttention


class DSparkCudaGraphContractTest(unittest.TestCase):
    def test_map_context_rows_cp_map_and_persistent_fmha(self) -> None:
        l1 = _u.i32([3, 0])
        r1, p1 = map_context_rows(
            (l1.cumsum(0) - l1).to(torch.int32), l1, _u.i32([10, 0]), row_count=12
        )
        self.assertEqual((r1[:3].tolist(), p1[:3].tolist()), ([0, 0, 0], [7, 8, 9]))
        self.assertTrue(torch.all(r1[3:] == -1) and torch.all(p1[3:] == -1))

        l2 = _u.i32([4, 4])
        r2, p2 = map_context_rows(
            (l2.cumsum(0) - l2).to(torch.int32), l2, _u.i32([123, 367]), row_count=12
        )
        er, ep = torch.full((12,), -1, dtype=torch.int32), torch.full(
            (12,), -1, dtype=torch.int32
        )
        er[:4], er[4:8], ep[:4], ep[4:8] = (
            0,
            1,
            _u.i32([119, 120, 121, 122]),
            _u.i32([363, 364, 365, 366]),
        )
        self.assertTrue(_u.eq(r2, er) and _u.eq(p2, ep))

        m = _harness(gamma=3)
        m._dspark_commit_cp_enabled = True
        cp_ctx = SimpleNamespace(
            global_positions=_u.i64([10, 13]),
            local_is_real=torch.tensor([True, True]),
            req_id_per_token=_u.i32([0, 0]),
            cp_size=2,
            cp_rank=0,
            kv_cache_sharded=False,
        )
        cp_in = SimpleNamespace(
            attention_inputs=_u.make_attn_inputs(
                context_parallel_info=SimpleNamespace(
                    prefill_qkv_padding_mask=torch.ones(4, dtype=torch.bool),
                    prefill_prefix_lengths_cpu=None,
                ),
                prefix_lengths=_u.i32([10]),
            )
        )
        with patch.object(
            dspark_mod, "build_cp_context_for_forward", return_value=cp_ctx
        ) as bm:
            r, p, ctx = m.map_commit_rows(
                _u.i32([0]), _u.i32([4]), _u.i32([14]), row_count=2, inputs=cp_in
            )
        self.assertEqual(
            (r.tolist(), p.tolist(), bm.call_args.args[3]), ([0, 0], [10, 13], 2)
        )
        self.assertIs(ctx, cp_ctx)

        dense_in = SimpleNamespace(
            attention_inputs=_u.make_attn_inputs(
                context_parallel_info=None, prefix_lengths=_u.i32([10])
            )
        )
        rd, pd, ctxd = m.map_commit_rows(
            _u.i32([0]), _u.i32([4]), _u.i32([14]), row_count=4, inputs=dense_in
        )
        self.assertEqual(
            (rd.tolist(), pd.tolist(), ctxd), ([0, 0, 0, 0], [10, 11, 12, 13], None)
        )

        meta = m.prepare_fmha_impl(inputs=None, is_cuda_graph=True)
        self.assertTrue(
            meta is not None
            and meta.sched_meta_cache == {}
            and meta.support_cuda_graph()
            and not meta.requires_host_attention_inputs()
        )
        meta.prepare_cuda_graph(None)

    def test_commit_write_and_cp_writer_selection(self) -> None:
        m = _harness(gamma=1)
        m.v4, m.kv_cache = (
            SimpleNamespace(layers=[SimpleNamespace(attn=_fake_attn_cls()())]),
            object(),
        )
        reqs, cpos, pref, exp_s = (
            _u.i32([0, 0, -1, -1]),
            _u.i32([10, 11, -1, -1]),
            _u.i32([12]),
            _u.i64([144, 145, -1, -1]),
        )
        z4 = torch.zeros((4, 4), dtype=torch.bfloat16)
        with patch.object(
            dspark_mod, "fused_rmsnorm_rope", return_value=z4
        ), patch.object(
            dspark_mod, "compute_swa_slot_mapping_from_positions", return_value=exp_s
        ) as sm, patch.object(
            dspark_mod, "decode_write_swa_fp8"
        ) as cw:
            m._commit_layer_features(0, z4, reqs, cpos, pref, _u.i32([[1]]), 256, 1)
        kw = sm.call_args.kwargs
        self.assertTrue(
            _u.eq(kw["req_id_per_token"], reqs)
            and _u.eq(kw["positions"], cpos)
            and _u.eq(kw["seq_lens"], pref)
        )
        self.assertEqual(
            (
                kw["num_tokens"],
                kw["pool_entries_per_block"],
                kw["tokens_per_block_for_block_table"],
                kw["ring_entries"],
            ),
            (4, 134, 256, 134),
        )
        self.assertTrue(_u.eq(cw.call_args.kwargs["slot_mapping"], exp_s))

        lkv = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        gkv, gpos, gexp = (
            torch.cat((lkv, lkv + 10), dim=0),
            _u.i32([10, 12, 11, 13]),
            _u.i64([26, 28, 27, 29]),
        )
        for bs_mode in (False, True):
            mc, att = _harness(gamma=1), _fake_attn_cls(byte_sliced=bs_mode)()
            mc.v4, mc.kv_cache = (
                SimpleNamespace(layers=[SimpleNamespace(attn=att)]),
                object(),
            )
            with _u.patch_attrs(
                dspark_mod, [("fused_rmsnorm_rope", lambda *_a, **_k: lkv)]
            ), patch(
                "rtp_llm.models_py.distributed.collective_torch.all_gather",
                return_value=gkv,
            ) as ag, patch.object(
                dspark_mod, "compute_swa_slot_mapping_from_positions", return_value=gexp
            ) as sm2, patch.object(
                dspark_mod, "decode_write_swa_fp8"
            ) as rw, patch(
                "rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton.quantize_and_insert_k_cache_cp_byte_sliced"
            ) as sw:
                mc._commit_layer_features(
                    0,
                    torch.zeros((2, 4), dtype=torch.bfloat16),
                    _u.i32([0, 0]),
                    _u.i32([10, 12]),
                    _u.i32([14]),
                    _u.i32([[1]]),
                    16,
                    1,
                    gathered_req_ids=torch.zeros(4, dtype=torch.int32),
                    gathered_positions=gpos,
                    cp_ctx=SimpleNamespace(cp_rank=1, cp_size=2),
                )
            ag.assert_called_once()
            self.assertTrue(_u.eq(sm2.call_args.kwargs["positions"], gpos))
            if bs_mode:
                rw.assert_not_called()
                sw.assert_called_once()
                self.assertEqual(
                    (sw.call_args.kwargs["cp_rank"], sw.call_args.kwargs["cp_size"]),
                    (1, 2),
                )
                self.assertIs(sw.call_args.kwargs["compaction"], att.compaction)
                self.assertTrue(_u.eq(sw.call_args.args[2], gexp))
            else:
                sw.assert_not_called()
                rw.assert_called_once()
                self.assertTrue(_u.eq(rw.call_args.kwargs["kv"], gkv))


if __name__ == "__main__":
    unittest.main()
