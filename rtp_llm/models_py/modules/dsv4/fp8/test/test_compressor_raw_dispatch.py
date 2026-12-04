"""UT: CompressorFP8 raw/cache dispatch, HCA online-softmax, varlen/flat/toggle parity."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as cc
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as cvt
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as cmp_mod
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace

DEV = fu.default_device()
t32, t64, eq = fu.t32, fu.t64, fu.eq


class CompressorRawPathVariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(0)

    def _mk(
        self,
        hd: int,
        rd: int,
        ratio: int,
        max_seq: int,
        bsz: int = 1,
        wdt=torch.float32,
    ):
        c, sv, kp, _ = fu.make_compressor_with_pools(
            dim=64,
            head_dim=hd,
            rope_head_dim=rd,
            compress_ratio=ratio,
            max_seq_total=max_seq,
            bsz=bsz,
            max_seq_len=4096,
            device=DEV,
            seed=42,
            weights_dtype=wdt,
        )
        return c, sv, kp

    def test_raw_path_toggle_and_2d_3d_flat_parity(self) -> None:
        ws = PrefillWorkspace(
            torch.device("cpu"), q_rows=1, q_dim=1, reserve_cp=False, align_bytes=1
        )
        cases = (
            (cc.KV_HEAD_DIM, 64, 4, 64, 0),
            (cc.KV_HEAD_DIM, 64, 4, 32, 128),
            (cc.INDEXER_HEAD_DIM, 128, 4, 64, 0),
        )
        for hd, rd, ratio, seqlen, sp in cases:
            self.assertLessEqual(seqlen, fu.TOKENS_PER_STATE_BLOCK)
            xf = torch.randn(seqlen, 64, dtype=torch.bfloat16, device=DEV)
            c2, s2, k2 = self._mk(hd, rd, ratio, seqlen, wdt=torch.bfloat16)
            c3, s3, k3 = self._mk(hd, rd, ratio, seqlen, wdt=torch.bfloat16)
            c2.forward(xf, sp, workspace=ws)
            c3.forward(xf.unsqueeze(0), sp, workspace=ws)
            torch.cuda.synchronize()
            eq(s2, s3)
            eq(k2, k3)

            res = []
            for raw_on in (True, False):
                c, sv, kp = self._mk(hd, rd, ratio, seqlen)
                torch.manual_seed(123)
                fo = cmp_mod._linear_bf16_bf16_fp32(
                    torch.randn(seqlen, 64, dtype=torch.bfloat16, device=DEV),
                    c._wkv_wgate_fused,
                )
                od = (1 + c.overlap) * c.head_dim
                pos, b_idx = cmp_mod._build_prefill_positions(sp, 1, seqlen, DEV)
                m = c.prepare_metadata(
                    positions=pos,
                    b_idx=b_idx,
                    has_prefix=sp > 0,
                    seq_start_per_req=t64([sp], DEV),
                    cu_seq_per_req=t64([0, seqlen], DEV),
                )
                c._launch(
                    fo[..., :od].reshape(seqlen, -1).contiguous(),
                    fo[..., od:].reshape(seqlen, -1).contiguous(),
                    m,
                    seq_start=(sp if raw_on else None),
                )
                torch.cuda.synchronize()
                res.append((sv.clone(), kp.clone()))
            eq(res[0][0], res[1][0])
            eq(res[0][1], res[1][1])

    def test_varlen_batched_eq_per_request_and_guards(self) -> None:
        hd, rd, ratio, sps, lens = cc.KV_HEAD_DIM, 64, 4, [0, 64], [64, 32]
        max_seq = max(sps[b] + lens[b] for b in range(2))
        torch.manual_seed(7)
        xs = [
            torch.randn(lens[b], 64, dtype=torch.bfloat16, device=DEV) for b in range(2)
        ]
        (ca, sa, ka), (cb, sb, kb) = self._mk(hd, rd, ratio, max_seq, bsz=4), self._mk(
            hd, rd, ratio, max_seq, bsz=4
        )
        pos = torch.cat(
            [
                torch.arange(sps[b], sps[b] + lens[b], device=DEV, dtype=torch.long)
                for b in range(2)
            ]
        )
        b_idx = torch.cat(
            [torch.full((lens[b],), b, device=DEV, dtype=torch.long) for b in range(2)]
        )
        ma = ca.prepare_metadata(
            pos,
            b_idx,
            has_prefix=True,
            is_batched=True,
            seq_start_per_req=t32(sps, DEV),
            cu_seq_per_req=t32([0, lens[0], sum(lens)], DEV),
        )
        od = (1 + ca.overlap) * ca.head_dim
        fa = cmp_mod._linear_bf16_bf16_fp32(torch.cat(xs, 0), ca._wkv_wgate_fused)
        ca._launch(
            fa[..., :od].contiguous(), fa[..., od:].contiguous(), ma, seq_start=None
        )
        for b in range(2):
            fb = cmp_mod._linear_bf16_bf16_fp32(xs[b], cb._wkv_wgate_fused)
            pb = torch.arange(sps[b], sps[b] + lens[b], device=DEV, dtype=torch.long)
            mb = cb.prepare_metadata(
                pb,
                torch.full((lens[b],), b, device=DEV, dtype=torch.long),
                has_prefix=sps[b] > 0,
                seq_start_per_req=t64([sps[b]], DEV),
                cu_seq_per_req=t64([0, lens[b]], DEV),
            )
            cb._launch(
                fb[..., :od].contiguous(),
                fb[..., od:].contiguous(),
                mb,
                seq_start=sps[b],
            )
        torch.cuda.synchronize()
        eq(sa, sb)
        eq(ka, kb)

        cmp = fu.build_test_compressor(
            dim=256,
            head_dim=hd,
            rope_head_dim=64,
            compress_ratio=4,
            max_batch_size=1,
            device=DEV,
            seed=0,
            weights_dtype=torch.float32,
        )
        kv_raw = torch.randn(8, 2 * hd, dtype=torch.float32, device=DEV)
        kv_pool = torch.zeros(2, 4, cc.KV_ENTRY_BYTES, dtype=torch.uint8, device=DEV)
        cs, _ = cvt.build_cos_sin_cache(
            torch.ones(64, 32, dtype=torch.complex64, device=DEV)
        )
        bkw = dict(
            state_cache=torch.zeros(2, 16, 4 * hd, dtype=torch.float32, device=DEV),
            token_to_req_indices=torch.zeros(8, dtype=torch.int32, device=DEV),
            positions=torch.arange(8, dtype=torch.int64, device=DEV),
            slot_mapping=torch.arange(8, dtype=torch.int64, device=DEV),
            rms_norm_weight=cmp.norm.weight,
            rms_norm_eps=cmp.norm_eps,
            cos_sin_cache=cs,
            kv_cache=kv_pool,
            kv_slot_mapping=t64([-1, -1, -1, 0, -1, -1, -1, 1], DEV),
            score_raw=torch.randn_like(kv_raw),
            ape=cmp.ape,
            seq_start=0,
            head_dim=hd,
            rope_head_dim=64,
            compress_ratio=4,
            overlap=True,
            state_tokens_per_block=16,
        )
        cvt.run_fused_compress_kv_write(
            block_table=torch.empty((1, 0), dtype=torch.int32, device=DEV),
            kv_raw=kv_raw,
            may_use_cache=True,
            **bkw,
        )
        torch.cuda.synchronize()
        self.assertGreater(int(kv_pool[0, :2].abs().sum().item()), 0)
        with self.assertRaisesRegex(TypeError, "requires float32"):
            cvt.run_fused_compress_kv_write(
                block_table=torch.ones((1, 1), dtype=torch.int32, device=DEV),
                kv_raw=kv_raw.to(torch.bfloat16),
                may_use_cache=False,
                **bkw,
            )


if __name__ == "__main__":
    unittest.main()
