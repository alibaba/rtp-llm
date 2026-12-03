"""CUDA correctness and graph-replay regressions for Qwen4 MTP draft optimizations."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import sparse_paged_gqa_attn
from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpAttention
from rtp_llm.models_py.model_desc.qwen4_exp_mtp import (
    Qwen4ExpMTPInputProjection,
    Qwen4ExpMTPModel,
    normalize_mtp_decode_positions,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context import (
    Qwen4ExpQSARuntimeContext,
)
from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
    ZeroCenteredFusedQKRMSNorm,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.hybrid.gated_residual import inject_into_residual
from rtp_llm.models_py.modules.qwen4_exp.draft_bf16_projections import (
    DraftPackedBf16Linear,
    prepare_draft_bf16_projections,
)
from rtp_llm.models_py.modules.qwen4_exp.gated_residual import Qwen4GatedResidual
from rtp_llm.models_py.modules.qwen4_exp.qsa.draft_decode_positions import (
    try_prepare_decode_positions,
    try_prepare_mtp_step_positions,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import Qwen4ExpQSAIndexer
from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import SparseGqaFmhaImpl
from rtp_llm.ops import AttentionConfigs, RopeStyle
from rtp_llm.ops.fused_rope_kvcache_op import (
    FusedRopeKVCacheDecodeOp,
    _get_fused_rope_kvcache,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class Qwen4MtpDraftDecodeOptTest(unittest.TestCase):
    def setUp(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("SM120 draft kernels")
        torch.manual_seed(20261202)

    def test_bf16_persistent_hc_mix_parity_and_two_step_graph_replay(self):
        for has_inject in (True, False):
            norm_g = torch.randn(10240, device="cuda", dtype=torch.bfloat16) * 0.05
            w_down = torch.randn(320, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
            w_up = torch.randn(10240, 320, device="cuda", dtype=torch.bfloat16) * 0.02
            w_inj = (
                torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
                if has_inject
                else None
            )
            ref = Qwen4GatedResidual(
                norm_g,
                w_down.clone(),
                w_up.clone(),
                w_inj.clone() if has_inject else None,
                hc_mult=4,
                norm_eps=1e-6,
                role="DECODE",
                is_mtp=False,
            )
            opt = Qwen4GatedResidual(
                norm_g,
                w_down.clone(),
                w_up.clone(),
                w_inj.clone() if has_inject else None,
                hc_mult=4,
                norm_eps=1e-6,
                role="DECODE",
                is_mtp=True,
            )
            self.assertIsNone(ref._bf16_mix_raw)
            self.assertIsNotNone(opt._bf16_mix_raw)

            for rows in (1, 4, 8, 16, 24):
                x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16) * 0.2
                sub = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16) * 0.2
                ig = torch.randn(rows, 4, device="cuda", dtype=torch.bfloat16) * 0.2
                for _ in range(2):
                    opt(x)
                    opt.forward_with_injection(x, sub, ig)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    o1, _, g1 = opt(x)
                    o2, r2, g2 = opt.forward_with_injection(x, sub, ig)
                for _ in range(3):
                    x.normal_(0, 0.2)
                    sub.normal_(0, 0.2)
                    ig.normal_(0, 0.2)
                    graph.replay()
                    ro1, _, rg1 = ref(x)
                    ro2, rr2, rg2 = ref.forward_with_injection(x, sub, ig)
                    torch.testing.assert_close(o1, ro1, rtol=1e-2, atol=5e-3)
                    torch.testing.assert_close(o2, ro2, rtol=1e-2, atol=5e-3)
                    torch.testing.assert_close(r2, rr2, rtol=0, atol=0)
                    if has_inject:
                        torch.testing.assert_close(g1, rg1, rtol=1e-2, atol=2e-2)
                        torch.testing.assert_close(g2, rg2, rtol=1e-2, atol=2e-2)
                    else:
                        self.assertIsNone(g1)
                        self.assertIsNone(g2)
                graph.reset()

    def test_draft_packed_bf16_linear_and_strided_consumers(self):
        w_kn = torch.randn(2560, 2560, device="cuda", dtype=torch.bfloat16) * 0.02
        packed = DraftPackedBf16Linear(w_kn.t().contiguous(), tinygemm_max_m=8)
        for rows in (1, 8, 16, 32):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            for _ in range(2):
                packed(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = packed(x)
            x.normal_()
            graph.replay()
            expected = F.linear(x, w_kn.t())
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)
            graph.reset()

        # Non-MTP models must remain untouched by prepare_draft_bf16_projections.
        dummy_lin = CudaF16Linear(w_kn.clone())
        non_mtp = SimpleNamespace(
            config=SimpleNamespace(is_mtp=False),
            mtp_input_projection=SimpleNamespace(fc_embedding=dummy_lin),
            layers=[],
        )
        prepare_draft_bf16_projections(non_mtp)
        self.assertIs(non_mtp.mtp_input_projection.fc_embedding, dummy_lin)

        # ZeroCenteredFusedQKRMSNorm strided -> contiguous is bit-exact.
        qg = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
        kg = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
        norm = ZeroCenteredFusedQKRMSNorm(qg, kg, 12, 1, 256, 1e-6)
        for rows in (1, 8, 16):
            merged = torch.randn(rows, 7296, device="cuda", dtype=torch.bfloat16)
            qkv_strided = merged[:, :3584]
            qkv_contig = qkv_strided.clone()
            out_s = norm(qkv_strided)
            out_c = norm(qkv_contig)
            self.assertTrue(out_s.is_contiguous())
            torch.testing.assert_close(out_s, out_c, rtol=0, atol=0)

    def test_packed_qsa_tail_fmha_mixed_lengths_and_strided_gate(self):
        pages = 512
        cache = torch.randn(
            pages, 2, 1, 128, 256, device="cuda", dtype=torch.bfloat16
        ).to(torch.float8_e4m3fn)
        scale = torch.ones(pages, 2, 1, 128, device="cuda", dtype=torch.float32) * 0.05
        lens = [0, 1, 2, 3, 4, 5, 63, 64, 65, 384, 385, 2047, 2048, 2049, 4096, 4097]
        bs = len(lens)
        q = torch.randn(bs, 12, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        table = (
            torch.arange(1, 1 + 64 * bs, device="cuda", dtype=torch.int32).reshape(
                bs, 64
            )
            % (pages - 1)
            + 1
        )
        kv_lens = torch.tensor(lens, device="cuda", dtype=torch.int32).unsqueeze(1)
        selected = torch.full((bs, 1, 2051), -1, device="cuda", dtype=torch.int32)
        for i, seq_len in enumerate(lens):
            comp = min((seq_len // 4) * 4, 2048)
            if comp > 0:
                if seq_len > 2048:
                    blocks = torch.randperm(seq_len // 4, device="cuda")[:512].to(
                        torch.int32
                    )
                    selected[i, 0, :2048] = (
                        blocks[:, None] * 4
                        + torch.arange(4, device="cuda", dtype=torch.int32)[None, :]
                    ).reshape(-1)
                else:
                    selected[i, 0, :comp] = torch.arange(
                        comp, device="cuda", dtype=torch.int32
                    )
            tail = seq_len % 4
            if tail:
                selected[i, 0, 2048 : 2048 + tail] = (seq_len // 4) * 4 + torch.arange(
                    tail, device="cuda", dtype=torch.int32
                )
        merged = torch.randn(bs, 7296, device="cuda", dtype=torch.bfloat16)
        gate_strided = merged[:, 3584:6656].view(bs, 1, 12, 256)
        gate_contig = gate_strided.contiguous()

        ref = sparse_paged_gqa_attn(
            q,
            cache,
            table,
            kv_lens,
            selected,
            page_size=128,
            kv_scale=scale,
            output_gate=gate_contig,
            packed_qsa_tail=False,
        )
        opt = sparse_paged_gqa_attn(
            q,
            cache,
            table,
            kv_lens,
            selected,
            page_size=128,
            kv_scale=scale,
            output_gate=gate_strided,
            packed_qsa_tail=True,
        )
        torch.testing.assert_close(opt, ref, rtol=1e-3, atol=2e-3)

    def test_fused_step_positions_and_masked_decode_positions_bit_exact(self):
        bs = 8
        plus_one = torch.tensor(
            [1, 4, 5, 128, 385, 1024, 2049, 1], dtype=torch.int32, device="cuda"
        )
        rope_seq = torch.zeros(bs, dtype=torch.int32, device="cuda")
        pos0 = torch.zeros(bs * 3, dtype=torch.int32, device="cuda")
        pos1 = torch.zeros(bs * 3, dtype=torch.int32, device="cuda")
        ok = try_prepare_mtp_step_positions(plus_one, [rope_seq], [pos0, pos1], 3)
        self.assertTrue(ok)
        expected_seq = plus_one - 1
        expected_pos = expected_seq.repeat_interleave(3)
        torch.testing.assert_close(rope_seq, expected_seq, rtol=0, atol=0)
        torch.testing.assert_close(pos0, expected_pos, rtol=0, atol=0)
        torch.testing.assert_close(pos1, expected_pos, rtol=0, atol=0)

        # Masked decode positions with mixed active & all-zero padded rows.
        rope_cfg = SimpleNamespace(
            style=RopeStyle.Base,
            index_factor=3,
            dim=64,
            base=10000000.0,
            scale=1.0,
            indexer_is_neox_style=True,
        )
        freq = 10000000.0 ** (
            -2.0 * torch.arange(32, dtype=torch.float32, device="cuda") / 64.0
        )
        state_table = torch.randint(0, 5, (bs, 67), dtype=torch.int32, device="cuda")
        main_table = torch.randint(0, 5, (bs, 67), dtype=torch.int32, device="cuda")
        # Make row 0 inactive in state_table, row 7 inactive in both, row 6 inactive in main_table.
        state_table[0].zero_()
        state_table[7].zero_()
        main_table[6].zero_()
        main_table[7].zero_()

        ref_unmasked = try_prepare_decode_positions(expected_seq, pos0, freq, rope_cfg)
        self.assertIsNotNone(ref_unmasked)
        ref_cc, ref_cs, ref_bc, ref_bs, ref_vis, ref_comp = ref_unmasked
        state_active = state_table.ne(0).any(dim=1)
        main_active = main_table.ne(0).any(dim=1)
        ref_vis = torch.where(state_active, ref_vis, 0)
        ref_comp = torch.where(state_active, ref_comp, 0)
        ref_main = torch.where(main_active, expected_seq + 1, 0)

        fused = try_prepare_decode_positions(
            plus_one,
            pos0,
            freq,
            rope_cfg,
            sub_one=True,
            state_table=state_table,
            main_table=main_table,
            compute_main_kv_lens=True,
        )
        self.assertIsNotNone(fused)
        seq_out, cc, cs, bc, bs_t, vis, comp, main_lens = fused
        torch.testing.assert_close(seq_out, expected_seq, rtol=0, atol=0)
        torch.testing.assert_close(cc, ref_cc, rtol=0, atol=0)
        torch.testing.assert_close(cs, ref_cs, rtol=0, atol=0)
        torch.testing.assert_close(bc, ref_bc, rtol=0, atol=0)
        torch.testing.assert_close(bs_t, ref_bs, rtol=0, atol=0)
        torch.testing.assert_close(vis, ref_vis, rtol=0, atol=0)
        torch.testing.assert_close(comp, ref_comp, rtol=0, atol=0)
        torch.testing.assert_close(main_lens, ref_main, rtol=0, atol=0)

    def test_b8_b16_cub_packed_draft_topk_16k_short_and_long_prefixes_graph(self):
        from rtp_llm.models_py.kernels.cuda.qsa import cub_topk as cub
        from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import draft_rows
        from rtp_llm.models_py.kernels.cuda.qsa.test.reference.cub_topk_reference import (
            cub_topk_reference,
        )

        for batch in (8, 16):
            rows = batch * 4
            for cols in (2144, 4096, 4192):
                scores = torch.randn(rows, cols, device="cuda")
                lengths = torch.full((batch,), 4, device="cuda", dtype=torch.int32)
                prefix = torch.full_like(lengths, 128)
                cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * 4

                def call():
                    _, _, _, _, visible = draft_rows(lengths, prefix, cu, rows)
                    return cub.try_cub_draft_qsa_tokens(
                        scores, visible.flatten(), lengths, cu
                    )

                warm = call()
                self.assertIsNotNone(warm)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = call()
                prefix_choices = torch.tensor(
                    [
                        0,
                        1,
                        2,
                        3,
                        4,
                        125,
                        127,
                        128,
                        384,
                        2044,
                        2047,
                        2048,
                        2050,
                        4095,
                        4097,
                        cols * 4 - 4,
                    ],
                    device="cuda",
                    dtype=torch.int32,
                )
                for gen in range(24):
                    req = torch.arange(batch, device="cuda", dtype=torch.int32)
                    if gen == 0:
                        lengths.zero_()
                    elif gen == 1:
                        lengths.fill_(4)
                    else:
                        lengths.copy_((req + gen) % 5)
                    cu[0] = 0
                    cu[1:].copy_(lengths.cumsum(0))
                    # Mix short (<=2048 -> short-row exact CUB) and long (>2048 -> full 8192 CUB).
                    prefix.copy_(prefix_choices[(req + gen) % prefix_choices.numel()])
                    scores.normal_()
                    kind = gen % 6
                    if kind == 1:
                        scores.zero_()
                    elif kind == 2:
                        scores.copy_(torch.randint(-3, 4, scores.shape, device="cuda"))
                    elif kind == 3:
                        scores[:, ::3] = float("inf")
                        scores[:, 1::5] = float("nan")
                        scores[:, 2::7] = float("-inf")
                    elif kind == 4:
                        scores[:, ::5] = float("nan")
                        scores.view(torch.int32)[:, ::7] = -4194303
                    elif kind == 5:
                        scores.zero_()
                        scores.view(torch.int32)[:, ::2] = -2147483648
                    _, inverse, valid, _, visible = draft_rows(
                        lengths, prefix, cu, rows
                    )
                    fixed = cub_topk_reference(scores, visible.flatten())
                    expected = torch.where(
                        valid[:, None], fixed.index_select(0, inverse), -1
                    )
                    graph.replay()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                graph.reset()

        # Fallback checks on unsupported batch/width.
        bad_scores_b17 = torch.randn(68, 4192, device="cuda")
        bad_vis_b17 = torch.full((68,), 128, device="cuda", dtype=torch.int32)
        bad_len_b17 = torch.full((17,), 4, device="cuda", dtype=torch.int32)
        bad_cu_b17 = torch.arange(18, device="cuda", dtype=torch.int32) * 4
        self.assertIsNone(
            cub.try_cub_draft_qsa_tokens(
                bad_scores_b17, bad_vis_b17, bad_len_b17, bad_cu_b17
            )
        )
        ok_len = torch.full((16,), 4, device="cuda", dtype=torch.int32)
        ok_cu = torch.arange(17, device="cuda", dtype=torch.int32) * 4
        ok_vis = torch.full((64,), 128, device="cuda", dtype=torch.int32)
        self.assertIsNone(
            cub.try_cub_draft_qsa_tokens(
                torch.randn(64, 2048, device="cuda"), ok_vis, ok_len, ok_cu
            )
        )
        self.assertIsNone(
            cub.try_cub_draft_qsa_tokens(
                torch.randn(64, 8193, device="cuda"), ok_vis, ok_len, ok_cu
            )
        )

    def test_b8_b16_draft_prepare_writer_fmha_and_indexer_score_graph(self):
        import os
        from unittest.mock import patch

        from rtp_llm.models_py.kernels.cuda.qsa.draft_layout_triton import (
            try_pack_inputs,
            try_restore_selection,
            try_unpack_output,
        )
        from rtp_llm.models_py.kernels.cuda.qsa.draft_metadata_triton import draft_rows
        from rtp_llm.models_py.kernels.cuda.qsa.draft_paged_fmha import (
            try_draft_paged_attention,
        )
        from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
            qsa_paged_indexer_score,
        )
        from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
            exact_head_rms_norm,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.draft_prepare import (
            try_prepare_metadata,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
            apply_partial_rope,
            build_qsa_rope_from_logical_positions,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
            restore_indexer_cache,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_decode import (
            write_draft_window_with_undo_,
        )

        rope_cfg = SimpleNamespace(
            style=RopeStyle.Base,
            index_factor=3,
            dim=64,
            base=10000000.0,
            scale=1.0,
            indexer_is_neox_style=True,
        )
        freq = 10000000.0 ** (
            -2.0 * torch.arange(32, dtype=torch.float32, device="cuda") / 64.0
        )

        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            for batch in (8, 16):
                rows = batch * 4
                # Merged-projection-like row stride (7296).
                merged = (
                    torch.randn(rows, 7296, device="cuda", dtype=torch.bfloat16) * 0.2
                )
                qkv_strided = merged[:, :3584]
                gate_strided = merged[:, 3584:6656]
                idx_q_strided = merged[:, 6656:7168].view(rows, 4, 128)
                idx_k_strided = merged[:, 7168:7296]

                q_gamma = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
                k_gamma = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1

                # 1. ZeroCenteredFusedQKRMSNorm strided -> contiguous up to 64 rows.
                qg = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
                kg = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
                norm = ZeroCenteredFusedQKRMSNorm(qg, kg, 12, 1, 256, 1e-6)
                out_s = norm(qkv_strided)
                out_c = norm(qkv_strided.clone())
                self.assertTrue(out_s.is_contiguous())
                torch.testing.assert_close(out_s, out_c, rtol=0, atol=0)

                # 2. try_prepare_metadata + write_draft_window_with_undo_ with page crossings + undo.
                lengths = torch.tensor(
                    [(i + 1) % 5 for i in range(batch)],
                    device="cuda",
                    dtype=torch.int32,
                )
                prefixes = torch.tensor(
                    [125 + (i % 7) for i in range(batch)],
                    device="cuda",
                    dtype=torch.int32,
                )
                cu = torch.cat(
                    (
                        torch.zeros(1, device="cuda", dtype=torch.int32),
                        lengths.cumsum(0).int(),
                    )
                )
                prep = try_prepare_metadata(
                    idx_q_strided,
                    lengths,
                    prefixes,
                    cu,
                    freq,
                    rope_config=rope_cfg,
                    q_gamma=q_gamma,
                    norm_eps=1e-6,
                )
                self.assertIsNotNone(prep)
                padded, bcos, bsin, weights, comp_lens, visible = prep

                # Reference prepare.
                sources, inverse, valid, positions, ref_vis = draft_rows(
                    lengths, prefixes, cu, rows
                )
                ref_q = exact_head_rms_norm(idx_q_strided, q_gamma, 1e-6)
                ref_cos, ref_sin = build_qsa_rope_from_logical_positions(
                    positions,
                    rope_cfg,
                    token_count=rows,
                    dtype=torch.bfloat16,
                    device=idx_q_strided.device,
                    inv_freq=freq,
                )
                ref_padded = (
                    apply_partial_rope(
                        ref_q, ref_cos.unsqueeze(1), ref_sin.unsqueeze(1)
                    )
                    .index_select(0, sources)
                    .reshape(batch, 4, 4, 128)
                )
                torch.testing.assert_close(visible, ref_vis, rtol=0, atol=0)
                torch.testing.assert_close(comp_lens, ref_vis // 4, rtol=0, atol=0)
                torch.testing.assert_close(padded, ref_padded, rtol=0, atol=0)

                # Writer parity + undo + dynamic CUDA Graph replay.
                kv_pool = torch.randn(
                    batch * 2 + 1, 32, 128, device="cuda", dtype=torch.bfloat16
                )
                st_pool = torch.randn(
                    batch * 2 + 1, 8, 128, device="cuda", dtype=torch.float32
                )
                kt = torch.arange(
                    1, batch * 2 + 1, device="cuda", dtype=torch.int32
                ).reshape(batch, 2)
                st = kt.clone()
                init_kv = kv_pool.clone()
                init_st = st_pool.clone()
                with patch(
                    "rtp_llm.models_py.modules.qwen4_exp.qsa.draft_writer.try_write_draft_window",
                    return_value=None,
                ):
                    ref_undo = write_draft_window_with_undo_(
                        idx_k_strided,
                        cu,
                        prefixes,
                        lengths,
                        bcos,
                        bsin,
                        k_gamma,
                        kv_pool,
                        kt,
                        st_pool,
                        st,
                        norm_eps=1e-6,
                    )
                ref_kv_after = kv_pool.clone()
                ref_st_after = st_pool.clone()
                kv_pool.copy_(init_kv)
                st_pool.copy_(init_st)
                opt_undo = write_draft_window_with_undo_(
                    idx_k_strided,
                    cu,
                    prefixes,
                    lengths,
                    bcos,
                    bsin,
                    k_gamma,
                    kv_pool,
                    kt,
                    st_pool,
                    st,
                    norm_eps=1e-6,
                )
                self.assertTrue(
                    torch.equal(
                        kv_pool.view(torch.uint8), ref_kv_after.view(torch.uint8)
                    )
                )
                self.assertTrue(
                    torch.equal(
                        st_pool.view(torch.uint8), ref_st_after.view(torch.uint8)
                    )
                )
                restore_indexer_cache(opt_undo)
                self.assertTrue(
                    torch.equal(kv_pool.view(torch.uint8), init_kv.view(torch.uint8))
                )
                self.assertTrue(
                    torch.equal(st_pool.view(torch.uint8), init_st.view(torch.uint8))
                )

                # 3. qsa_paged_indexer_score early-exit parity with T=0 inactive lanes and 4192 cols.
                score_pages = 40
                score_pool = (
                    torch.randn(
                        score_pages * 32, 128, device="cuda", dtype=torch.bfloat16
                    )
                    * 0.2
                )
                score_bt = (
                    torch.arange(
                        1, 1 + batch * 131, device="cuda", dtype=torch.int32
                    ).reshape(batch, 131)
                    % (score_pages - 1)
                    + 1
                )
                logits = qsa_paged_indexer_score(
                    padded.contiguous(),
                    weights,
                    score_pool,
                    score_bt,
                    comp_lens,
                    block_size=32,
                    max_ctx_len=4192,
                    validate_block_table=False,
                )
                self.assertEqual(tuple(logits.shape), (rows, 4192))
                for r in range(rows):
                    t_lim = int(comp_lens.reshape(-1)[r].item())
                    self.assertTrue(
                        torch.all(logits[r, t_lim:] == float("-inf")).item()
                    )
                    if t_lim > 0:
                        self.assertTrue(
                            torch.all(torch.isfinite(logits[r, :t_lim])).item()
                        )

                # 4. try_draft_paged_attention(packed_qsa_tail=True) + strided gate + dynamic graph replay.
                # Mix short, page-crossing, 2048-boundary, and long (>2048) prefixes!
                max_blocks = 36  # 36 * 128 = 4608 tokens
                pages = 256
                cache = (torch.randn(pages, 65536 + 128, device="cuda") * 0.1).to(
                    torch.float8_e4m3fn
                )
                scale = torch.rand(pages, 256 + 16, device="cuda") + 0.1
                table = (
                    torch.arange(
                        1, 1 + batch * max_blocks, device="cuda", dtype=torch.int32
                    ).reshape(batch, max_blocks)
                    % (pages - 1)
                    + 1
                )
                selected_packed = torch.full(
                    (rows, 2051), -1, device="cuda", dtype=torch.int32
                )

                def build_qsa_selection(lens_t, pref_t, cu_t):
                    selected_packed.fill_(-1)
                    l_list = lens_t.tolist()
                    p_list = pref_t.tolist()
                    c_list = cu_t.tolist()
                    for req_i, (cnt, pref) in enumerate(zip(l_list, p_list)):
                        for lane_i in range(cnt):
                            vis = pref + lane_i + 1
                            row_i = c_list[req_i] + lane_i
                            comp = min((vis // 4) * 4, 2048)
                            if comp > 0:
                                if vis > 2048:
                                    blks = torch.randperm(vis // 4, device="cuda")[
                                        :512
                                    ].to(torch.int32)
                                    selected_packed[row_i, :2048] = (
                                        blks[:, None] * 4
                                        + torch.arange(
                                            4, device="cuda", dtype=torch.int32
                                        )[None, :]
                                    ).reshape(-1)
                                else:
                                    selected_packed[row_i, :comp] = torch.arange(
                                        comp, device="cuda", dtype=torch.int32
                                    )
                            tail = vis % 4
                            if tail:
                                selected_packed[row_i, 2048 : 2048 + tail] = (
                                    vis // 4
                                ) * 4 + torch.arange(
                                    tail, device="cuda", dtype=torch.int32
                                )

                # Warm & capture graph for packed_qsa_tail=True with strided gate.
                build_qsa_selection(lengths, prefixes, cu)
                warm_out = try_draft_paged_attention(
                    out_s,
                    selected_packed,
                    lengths,
                    prefixes,
                    cu,
                    cache,
                    table,
                    heads=12,
                    kv_heads=1,
                    head_dim=256,
                    page_size=128,
                    kv_scale=scale,
                    gate=gate_strided,
                    packed_qsa_tail=True,
                )
                self.assertIsNotNone(warm_out)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_out = try_draft_paged_attention(
                        out_s,
                        selected_packed,
                        lengths,
                        prefixes,
                        cu,
                        cache,
                        table,
                        heads=12,
                        kv_heads=1,
                        head_dim=256,
                        page_size=128,
                        kv_scale=scale,
                        gate=gate_strided,
                        packed_qsa_tail=True,
                    )
                pref_pattern = [
                    0,
                    1,
                    2,
                    3,
                    125,
                    127,
                    128,
                    384,
                    385,
                    2044,
                    2047,
                    2048,
                    2049,
                    4094,
                    4096,
                    4097,
                ]
                for step in range(8):
                    new_lens = [(i + step) % 5 for i in range(batch)]
                    if step == 0:
                        new_lens = [0] * batch
                    lengths.copy_(
                        torch.tensor(new_lens, device="cuda", dtype=torch.int32)
                    )
                    cu[0] = 0
                    cu[1:].copy_(lengths.cumsum(0))
                    new_prefs = [
                        pref_pattern[(i + step) % len(pref_pattern)]
                        for i in range(batch)
                    ]
                    prefixes.copy_(
                        torch.tensor(new_prefs, device="cuda", dtype=torch.int32)
                    )
                    merged.normal_(0, 0.2)
                    out_s.copy_(norm(qkv_strided))
                    build_qsa_selection(lengths, prefixes, cu)

                    # Reference: packed_qsa_tail=False via try_pack_inputs + sparse_paged_gqa_attn + try_unpack_output.
                    src_r, inv_r, val_r, _, vis_r = draft_rows(
                        lengths, prefixes, cu, rows
                    )
                    packed_r = try_pack_inputs(
                        out_s, selected_packed, src_r, vis_r, heads=12, head_dim=256
                    )
                    self.assertIsNotNone(packed_r)
                    q_r, sel_r = packed_r
                    attn_r = sparse_paged_gqa_attn(
                        q_r,
                        cache,
                        table,
                        vis_r,
                        sel_r,
                        page_size=128,
                        kv_head_num=1,
                        kv_scale=scale,
                        graph_capture=True,
                        packed_qsa_tail=False,
                    )
                    ref_out = try_unpack_output(attn_r, inv_r, val_r, gate=gate_strided)
                    self.assertIsNotNone(ref_out)
                    ref_restored = try_restore_selection(selected_packed, inv_r, val_r)
                    self.assertIsNotNone(ref_restored)

                    graph.replay()
                    torch.testing.assert_close(graph_out, ref_out, rtol=1e-3, atol=2e-3)
                graph.reset()

    def test_extend_merged_bf16_projection_parity_dispatch_and_ab_switch(self):
        import os
        from unittest.mock import patch

        from rtp_llm.models_py.triton_kernels.gated_residual.prefill_inject_norm import (
            try_inject_grouped_norm,
        )

        # 1. Verify final inject+norm fusion up to 64 rows (BS16 extend).
        x = torch.randn(64, 10240, device="cuda", dtype=torch.bfloat16) * 0.2
        sub = torch.randn(64, 2560, device="cuda", dtype=torch.bfloat16) * 0.2
        gates = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16) * 0.2
        gamma = torch.randn(10240, device="cuda", dtype=torch.bfloat16) * 0.05
        fused_inj = try_inject_grouped_norm(
            x, sub, gates, gamma, 1e-6, collect_scale=False
        )
        self.assertIsNotNone(fused_inj)
        # FP8 collect_scale=True must keep its <=32 gate unchanged.
        self.assertIsNone(
            try_inject_grouped_norm(x, sub, gates, gamma, 1e-6, collect_scale=True)
        )
        res_f, norm_f, scale_f = fused_inj
        self.assertIsNone(scale_f)
        res_ref = inject_into_residual(x, sub, gates)
        torch.testing.assert_close(res_f, res_ref, rtol=0, atol=0)
        # Branch-local RMSNorm parity.
        res_4 = res_ref.view(64, 4, 2560).float()
        g_4 = gamma.view(1, 4, 2560).float()
        norm_ref = (
            (
                res_4
                * torch.rsqrt(res_4.pow(2).mean(-1, keepdim=True) + 1e-6)
                * (1.0 + g_4)
            )
            .to(torch.bfloat16)
            .view(64, 10240)
        )
        torch.testing.assert_close(norm_f, norm_ref, rtol=1e-2, atol=1e-2)

        # 2. Full Qwen4ExpAttention draft extend graph dispatch + A/B switch + parity at B=8 and B=16.
        for batch in (8, 16):
            rows = batch * 4
            w_qkv = torch.randn(3584, 2560, device="cuda", dtype=torch.bfloat16) * 0.02
            w_gate = torch.randn(3072, 2560, device="cuda", dtype=torch.bfloat16) * 0.02
            w_idx = torch.randn(640, 2560, device="cuda", dtype=torch.bfloat16) * 0.02
            w_o = torch.randn(2560, 3072, device="cuda", dtype=torch.bfloat16) * 0.02
            q_norm_g = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
            k_norm_g = torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1
            idx_qg = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
            idx_kg = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1

            rope_cfg = SimpleNamespace(
                style=RopeStyle.Base,
                index_factor=3,
                dim=64,
                base=10000000.0,
                scale=1.0,
                indexer_is_neox_style=True,
            )
            attn_cfg = AttentionConfigs()
            attn_cfg.head_num = 12
            attn_cfg.kv_head_num = 1
            attn_cfg.size_per_head = 256
            attn_cfg.kernel_tokens_per_block = 128
            attn_cfg.max_seq_len = 16384
            attn_cfg.is_sparse = True
            attn_cfg.use_sparse_gqa_fmha = True
            attn_cfg.use_mla = False
            attn_cfg.indexer_topk = 512
            attn_cfg.rope_config.style = RopeStyle.Base
            attn_cfg.rope_config.dim = 64
            attn_cfg.rope_config.base = 10000000
            attn_cfg.rope_config.index_factor = 3
            attn_cfg.rope_config.scale = 1.0

            attn = Qwen4ExpAttention.__new__(Qwen4ExpAttention)
            torch.nn.Module.__init__(attn)
            attn.layer_idx = 0
            attn.tp_size = 1
            attn.is_mtp_draft = True
            attn.qkv_proj = CudaF16Linear(w_qkv.t().contiguous())
            attn.gate = CudaF16Linear(w_gate.t().contiguous())
            attn.o_proj = CudaF16Linear(w_o.t().contiguous())
            attn.qk_fuse_norm = ZeroCenteredFusedQKRMSNorm(
                q_norm_g, k_norm_g, 12, 1, 256, 1e-6
            )
            attn.qsa_rope_config = rope_cfg
            attn.qsa_indexer = Qwen4ExpQSAIndexer(
                w_idx,
                idx_qg,
                idx_kg,
                n_heads=4,
                kv_heads=1,
                head_dim=128,
                token_budget=2048,
                compress_ratio=4,
                norm_eps=1e-6,
                rope_config=rope_cfg,
            )

            dummy_model = SimpleNamespace(
                config=SimpleNamespace(is_mtp=True),
                mtp_input_projection=None,
                layers=[SimpleNamespace(self_attn=attn, mlp=None)],
            )
            prepare_draft_bf16_projections(dummy_model)
            self.assertIsNotNone(attn._draft_merged_qkv_gate_idx)

            # Build caches & inputs for draft extend graph.
            pages = batch * 4 + 2
            main_cache_base = (torch.randn(pages, 65536, device="cuda") * 0.1).to(
                torch.float8_e4m3fn
            )
            main_scale_base = (
                torch.ones(pages, 256, device="cuda", dtype=torch.float32) * 0.5
            )
            idx_kv_raw = torch.randn(
                pages, 32 * 128, device="cuda", dtype=torch.bfloat16
            ).view(torch.uint8)
            idx_st_raw = torch.randn(pages, 8 * 128, device="cuda", dtype=torch.float32)

            lens_list = [(i + 1) % 5 for i in range(batch)]
            pref_list = [125 + (i % 7) for i in range(batch)]
            cu_list = [0]
            for l in lens_list:
                cu_list.append(cu_list[-1] + l)
            lengths_d = torch.tensor(lens_list, device="cuda", dtype=torch.int32)
            prefixes_d = torch.tensor(pref_list, device="cuda", dtype=torch.int32)
            cu_d = torch.tensor(cu_list, device="cuda", dtype=torch.int32)
            bt_d = (
                torch.arange(
                    1, 1 + batch * 131, device="cuda", dtype=torch.int32
                ).reshape(batch, 131)
                % (pages - 1)
                + 1
            )

            attn_inputs = SimpleNamespace(
                is_prefill=True,
                is_cuda_graph=True,
                is_target_verify=False,
                is_s_padded=False,
                context_parallel_info=None,
                cache_store_inputs=None,
                input_lengths=lengths_d.cpu(),
                prefix_lengths=prefixes_d.cpu(),
                sequence_lengths=prefixes_d.cpu(),
                input_lengths_device=lengths_d,
                prefix_lengths_device=prefixes_d,
                cu_seqlens_device=cu_d,
                cu_kv_seqlens_device=cu_d,
                combo_position_ids=torch.zeros(
                    rows * 3, device="cuda", dtype=torch.int32
                ),
                kv_cache_kernel_block_id_device=bt_d,
                kv_cache_block_id_device=bt_d,
            )
            main_cache = SimpleNamespace(
                tag="full",
                kv_cache_base=main_cache_base,
                kv_scale_base=main_scale_base,
                seq_size_per_block=128,
            )
            idx_kv_cache = SimpleNamespace(
                tag=INDEXER_KV_TAG,
                kv_cache_base=idx_kv_raw,
                kv_scale_base=None,
                seq_size_per_block=128,
            )
            idx_st_cache = SimpleNamespace(
                tag=INDEXER_STATE_TAG,
                kv_cache_base=idx_st_raw,
                kv_scale_base=None,
                seq_size_per_block=128,
            )

            # Minimal SparseGqaFmhaImpl with identity RoPE/KV writer (tests full QSA + strided gate + norm).
            fmha = SparseGqaFmhaImpl.__new__(SparseGqaFmhaImpl)
            fmha.attn_configs = attn_cfg
            fmha.attn_inputs = attn_inputs
            fmha.parallelism_config = None
            fmha.head_num = 12
            fmha.kv_head_num = 1
            fmha.head_dim = 256
            fmha.q_width = 3072
            fmha.kv_width = 256
            fmha.is_prefill = True
            fmha.is_target_verify = False
            fmha._is_mtp_draft = True
            fmha._selected_indices = None
            fmha._trusted_selected_indices = False
            fmha._packed_qsa_decode_selection = False
            fmha._trusted_prefill_cu_seqlens = None
            fmha._qsa_main_cache_mutation_started = False
            fmha._qsa_target_visible_lengths = None
            fmha._qsa_main_geometry = None
            fmha.rope_params = SimpleNamespace(position_ids=None, max_prefix_length=0)
            fmha.write_cache_store_impl = None
            fmha.rope_kvcache_impl = SimpleNamespace(
                forward=lambda qkv, cache, params: (
                    self.assertTrue(qkv.is_contiguous()) or qkv
                )
            )

            hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16) * 0.2
            init_idx_kv = idx_kv_raw.clone()
            init_idx_st = idx_st_raw.clone()

            def run_once(env_val, forbid_separate=False):
                idx_kv_raw.copy_(init_idx_kv)
                idx_st_raw.copy_(init_idx_st)
                ctx = Qwen4ExpQSARuntimeContext(
                    main_cache=main_cache,
                    main_inputs=attn_inputs,
                    indexer_kv_cache=idx_kv_cache,
                    indexer_kv_inputs=attn_inputs,
                    indexer_state_cache=idx_st_cache,
                    indexer_state_inputs=attn_inputs,
                    is_mtp_draft=True,
                )
                with (
                    patch.dict(
                        os.environ,
                        {
                            "RTP_QWEN4_DRAFT_EXTEND_MERGED_PROJ": env_val,
                            "RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1",
                        },
                    ),
                    patch.object(
                        fmha, "validate_qsa_before_side_write", lambda *a, **kw: None
                    ),
                ):
                    if forbid_separate:
                        with (
                            patch.object(
                                CudaF16Linear,
                                "forward",
                                side_effect=AssertionError("separate linear called"),
                            ),
                            patch(
                                "rtp_llm.models_py.kernels.cuda.qsa.cub_topk.try_cub_draft_qsa_tokens",
                                wraps=__import__(
                                    "rtp_llm.models_py.kernels.cuda.qsa.cub_topk",
                                    fromlist=["try_cub_draft_qsa_tokens"],
                                ).try_cub_draft_qsa_tokens,
                            ) as spy_topk,
                            patch(
                                "rtp_llm.models_py.kernels.cuda.qsa.draft_paged_fmha.try_draft_paged_attention",
                                wraps=__import__(
                                    "rtp_llm.models_py.kernels.cuda.qsa.draft_paged_fmha",
                                    fromlist=["try_draft_paged_attention"],
                                ).try_draft_paged_attention,
                            ) as spy_fmha,
                        ):
                            out = attn(
                                hidden, fmha, main_cache, attn_inputs, qsa_runtime=ctx
                            )
                            self.assertEqual(spy_topk.call_count, 1)
                            self.assertEqual(spy_fmha.call_count, 1)
                            fmha_kwargs = spy_fmha.call_args.kwargs
                            self.assertIn("packed_qsa_tail", fmha_kwargs)
                            self.assertTrue(fmha_kwargs["packed_qsa_tail"])
                            return out, idx_kv_raw.clone(), idx_st_raw.clone()
                    out = attn(hidden, fmha, main_cache, attn_inputs, qsa_runtime=ctx)
                    return out, idx_kv_raw.clone(), idx_st_raw.clone()

            out_merged, kv_m, st_m = run_once("1", forbid_separate=True)
            out_sep, kv_s, st_s = run_once("0", forbid_separate=False)
            torch.testing.assert_close(out_merged, out_sep, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(
                kv_m.view(torch.bfloat16),
                kv_s.view(torch.bfloat16),
                rtol=1e-2,
                atol=2e-2,
            )
            torch.testing.assert_close(st_m, st_s, rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
