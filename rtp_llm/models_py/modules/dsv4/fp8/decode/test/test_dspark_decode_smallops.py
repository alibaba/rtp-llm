"""CUDA parity & CUDA Graph audit for DeepSeekV4DSparkModel decode small-op optimizations."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from dsv4_test_utils import capture_cuda_graph, close

from rtp_llm.models_py.model_desc import deepseek_v4_dspark_model as dspark_mod
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
    dequantize_slots_to_bf16,
)
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.test.utils.numeric_util import calc_diff


class DSparkDecodeSmallOpsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        cls.device = torch.device("cuda", torch.cuda.current_device())

    @torch.inference_mode()
    def test_compute_draft_hidden_states_inplace_rmsnorm_and_custom_norm_guard(
        self,
    ) -> None:
        dim, dev = 4096, self.device
        m = dspark_mod.DeepSeekV4DSparkModel.__new__(dspark_mod.DeepSeekV4DSparkModel)
        m._v4_args = SimpleNamespace(dim=dim)
        rn, red = (
            RMSNorm(torch.rand(dim, dtype=torch.bfloat16, device=dev).add_(0.5), 1e-6),
            lambda h: h.sum(dim=2).contiguous(),
        )
        m.v4 = SimpleNamespace(_hc_head_reduce=red, norm=rn)
        for bs in (1, 16, 32, 64):
            with self.subTest(bs=bs):
                h = torch.randn(bs, 4, 4, dim, dtype=torch.bfloat16, device=dev).mul_(
                    0.1
                )
                got = m.compute_draft_hidden_states(h)
                self.assertEqual(tuple(got.shape), (bs * 4, dim))
                self.assertLess(
                    calc_diff(
                        got.float(), rn(h.sum(dim=2).reshape(bs * 4, dim)).float()
                    ),
                    1e-5,
                )

        class CustomNorm(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 2.0

        m.v4 = SimpleNamespace(_hc_head_reduce=red, norm=CustomNorm())
        hs = torch.randn(4, 4, 4, dim, dtype=torch.bfloat16, device=dev)
        close(
            m.compute_draft_hidden_states(hs),
            hs.sum(dim=2).reshape(16, dim) * 2.0,
            rtol=0.0,
            atol=0.0,
        )

    @torch.inference_mode()
    def test_commit_layer_features_inplace_fused_rmsnorm_rope_and_cuda_graph(
        self,
    ) -> None:
        dev, hd, rd, epb, tpb = self.device, 512, 64, 128, 256
        freqs = precompute_freqs_cis(
            dim=rd,
            seqlen=1024,
            original_seq_len=1024,
            base=10000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
            device=dev,
        )
        fa = SimpleNamespace(
            head_dim=hd,
            rope_head_dim=rd,
            eps=1e-6,
            freqs_cis=freqs,
            kv_norm=torch.rand(hd, dtype=torch.bfloat16, device=dev).add_(0.5),
            wkv=torch.randn(hd, hd, dtype=torch.bfloat16, device=dev).mul_(0.03),
            _swa_cp_byte_sliced=lambda: False,
            _lin=lambda w, x: torch.matmul(x, w.t()),
        )
        pgot = torch.zeros((16, epb, 584), dtype=torch.uint8, device=dev)
        pref = torch.zeros_like(pgot)
        mg = dspark_mod.DeepSeekV4DSparkModel.__new__(dspark_mod.DeepSeekV4DSparkModel)

        @contextmanager
        def _bound(_l, _bt, cp_ctx=None):
            yield fa, epb, pgot

        mg._swa_cache_bound = _bound  # type: ignore[method-assign]
        bs, n_tok = 16, 64
        mx = torch.randn(n_tok, hd, dtype=torch.bfloat16, device=dev).mul_(0.2)
        reqs = (
            torch.arange(bs, dtype=torch.int32, device=dev)[:, None]
            .expand(bs, 4)
            .reshape(-1)
            .contiguous()
        )
        cpos = (
            (
                (torch.arange(bs, dtype=torch.int32, device=dev) * 7 + 10)[:, None]
                + torch.arange(4, dtype=torch.int32, device=dev)
            )
            .reshape(-1)
            .contiguous()
        )
        bt = torch.arange(1, bs + 1, dtype=torch.int32, device=dev).view(bs, 1)
        slots = torch.arange(n_tok, dtype=torch.long, device=dev)

        def run_ref():
            kv = fused_rmsnorm_rope(
                fa._lin(fa.wkv, mx),
                fa.kv_norm,
                fa.freqs_cis,
                rd,
                eps=1e-6,
                position_ids=cpos,
                inplace=False,
            )
            dspark_mod.decode_write_swa_fp8(
                kv=kv,
                slot_mapping=slots,
                swa_pool_3d=pref,
                bsz=n_tok,
                q_len=1,
                head_dim=hd,
            )

        ckw = dict(
            layer_idx=0,
            main_x=mx,
            context_req_ids=reqs,
            context_positions=cpos,
            committed_ends=torch.arange(bs, dtype=torch.int32, device=dev) * 7 + 14,
            block_table=bt,
            tokens_per_block=tpb,
            batch_size=bs,
            precomputed_slots=(epb, slots),
        )
        run_ref()
        mg._commit_layer_features(**ckw)
        self.assertLess(
            calc_diff(
                dequantize_slots_to_bf16(pgot, slots).float(),
                dequantize_slots_to_bf16(pref, slots).float(),
            ),
            1e-5,
        )
        g, _, nodes = capture_cuda_graph(lambda: mg._commit_layer_features(**ckw))
        self.assertEqual((nodes["memset"], nodes["memcpy"]), (0, 0))
        mx.copy_(torch.randn_like(mx).mul_(0.3))
        run_ref()
        g.replay()
        torch.cuda.synchronize()
        self.assertLess(
            calc_diff(
                dequantize_slots_to_bf16(pgot, slots).float(),
                dequantize_slots_to_bf16(pref, slots).float(),
            ),
            1e-5,
        )


if __name__ == "__main__":
    unittest.main()
