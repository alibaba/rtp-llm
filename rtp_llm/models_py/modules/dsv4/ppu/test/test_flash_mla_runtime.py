"""Numerical gate for the runtime-selected PPU sparse attention wheel."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from rtp_llm.device.device_type import is_ppu

@unittest.skipUnless(
    is_ppu(),
    "requires a PPU",
)
class FlashMlaRuntimeTest(unittest.TestCase):
    def test_swa_decode_selects_invariant_sparse_attention_only_when_enabled(self):
        from rtp_llm.models_py.kernels.ppu.attention import batch_invariant
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import SWA_KV
        from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import AttentionFP8
        from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode import (
            attention_kernels, decode_attn_metadata,
        )

        layer = AttentionFP8.__new__(AttentionFP8)
        torch.nn.Module.__init__(layer)
        layer.window_size = layer.n_heads = 1
        layer.attn_sink = torch.zeros(1)
        layer.softmax_scale = 512**-0.5
        layer._platform_provider = None
        layer._pool_view_3d_fp8 = Mock(return_value=torch.empty(1, 1, 584, dtype=torch.uint8))
        layer._get_fp8_decode_op = Mock()
        slots = torch.zeros(1, 1, dtype=torch.int32)
        metadata = SimpleNamespace(
            pool_block_tables={SWA_KV: slots}, swa_abs_idx=slots, swa_global_slots=slots,
            swa_topk_length=torch.ones(1, dtype=torch.int32),
        )
        q = torch.zeros(1, 1, 1, 512, dtype=torch.bfloat16)
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                patch.object(batch_invariant, "sparse_attention") as fixed,
                patch.object(attention_kernels, "attn_fp8_swa_paged") as flash,
                patch.object(decode_attn_metadata, "get_or_build_sched_meta"),
            ):
                layer._batch_invariant = enabled
                result = layer._forward_decode_swa_only(q, 1, 1, metadata)
                selected, unused = (fixed, flash) if enabled else (flash, fixed)
                selected.assert_called_once()
                unused.assert_not_called()
                self.assertIs(result, selected.return_value)

    def test_sparse_prefill_with_sink_and_masked_indices(self):
        from flash_mla import flash_mla_sparse_fwd

        torch.manual_seed(1434)
        rows, heads, dim, tokens, topk = 4, 64, 512, 256, 128
        q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.1
        kv = torch.randn(tokens, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.1
        sink = torch.linspace(-1, 1, heads, device="cuda")
        indices = torch.randint(tokens, (rows, topk), device="cuda", dtype=torch.int32)
        indices[:, -32:] = -1
        selected = kv[indices.clamp_min(0).long(), 0].float()
        logits = torch.einsum("shd,skd->shk", q.float(), selected) * dim**-0.5
        logits.masked_fill_(indices[:, None, :] < 0, -torch.inf)
        normalizer = torch.logsumexp(
            torch.cat((logits, sink[None, :, None].expand(rows, -1, -1)), dim=-1),
            dim=-1,
            keepdim=True,
        )
        expected = torch.einsum("shk,skd->shd", (logits - normalizer).exp(), selected)
        output, _, _ = flash_mla_sparse_fwd(
            q, kv, indices[:, None, :], dim**-0.5, attn_sink=sink
        )
        torch.cuda.synchronize()
        self.assertEqual(output.shape, q.shape)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(bool(output.isfinite().all()))
        relative_mean = (output.float() - expected).abs().mean() / expected.abs().mean()
        self.assertLess(float(relative_mean), 5e-3)


if __name__ == "__main__":
    unittest.main()
