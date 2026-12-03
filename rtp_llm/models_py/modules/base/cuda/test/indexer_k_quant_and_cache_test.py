from unittest import SkipTest, TestCase, main

import torch

from rtp_llm.ops.compute_ops import rtp_llm_ops


class IndexerKQuantAndCacheTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)

    def test_rejects_short_slot_mapping_before_kernel_launch(self):
        k = torch.randn(1, 128, dtype=torch.bfloat16, device=self.device)
        kv_cache = torch.empty(1, 64, 132, dtype=torch.uint8, device=self.device)
        slot_mapping = torch.empty(0, dtype=torch.int64, device=self.device)

        with self.assertRaisesRegex(RuntimeError, "slot_mapping size"):
            rtp_llm_ops.indexer_k_quant_and_cache(
                k, kv_cache, slot_mapping, 128, "ue8m0"
            )

    def test_valid_single_token_write(self):
        k = torch.randn(1, 128, dtype=torch.bfloat16, device=self.device)
        kv_cache = torch.zeros(1, 64, 132, dtype=torch.uint8, device=self.device)
        slot_mapping = torch.tensor([0], dtype=torch.int64, device=self.device)

        rtp_llm_ops.indexer_k_quant_and_cache(k, kv_cache, slot_mapping, 128, "ue8m0")
        torch.cuda.synchronize()
        self.assertGreater(int(kv_cache.sum().item()), 0)

    def test_mxfp8_exact_encoding_and_cp_gather_snan_safety(self):
        gen = torch.Generator(device=self.device).manual_seed(1234)
        k = torch.randn(4, 128, generator=gen, dtype=torch.bfloat16, device=self.device)
        k[0, :32] = 0.0
        k[1, 32:64] = 448.0  # exact power-of-two raw scale = 1.0 -> exp 127
        k[1, 64:96] = 450.0  # just above 448.0 -> ceil power-of-two = 2.0 -> exp 128
        k[2, 96:128] *= 64.0
        kv_cache = torch.zeros(2, 4, 132, dtype=torch.uint8, device=self.device)
        slot_mapping = torch.tensor([1, 3, 4, 6], dtype=torch.int64, device=self.device)

        rtp_llm_ops.indexer_k_quant_and_cache(
            k, kv_cache, slot_mapping, 128, "mxfp8"
        )
        torch.cuda.synchronize()

        for tok_idx, slot in enumerate(slot_mapping.tolist()):
            blk, off = divmod(slot, 4)
            flat_blk = kv_cache[blk].reshape(-1)
            data_bytes = flat_blk[: 4 * 128].reshape(4, 128)[off]
            scale_bytes = flat_blk[4 * 128 + off * 4 : 4 * 128 + (off + 1) * 4]
            groups = k[tok_idx].float().reshape(4, 32)
            amax = groups.abs().amax(dim=-1).clamp_min(1e-4) / 448.0
            bits = amax.view(torch.int32)
            exp_ref = (((bits >> 23) & 0xFF) + ((bits & 0x007FFFFF) != 0).to(torch.int32)).clamp(1, 254).to(torch.uint8)
            self.assertTrue(
                torch.equal(scale_bytes, exp_ref),
                f"token {tok_idx}: got {scale_bytes.tolist()} vs {exp_ref.tolist()}",
            )
            scales = torch.pow(2.0, exp_ref.float() - 127.0).unsqueeze(-1)
            fp8_ref = (groups / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(128)
            self.assertTrue(
                torch.equal(data_bytes, fp8_ref.view(torch.uint8)),
                f"token {tok_idx}: FP8 payload mismatch",
            )

        # Inject a packed 4xUE8M0 pattern (0x7F817F7F) whose 32-bit word is an
        # IEEE-754 sNaN in FP32; cp_gather must preserve all 32 bits unchanged.
        snan_bytes = torch.tensor([0x7F, 0x7F, 0x81, 0x7F], dtype=torch.uint8, device=self.device)
        kv_cache[0].reshape(-1)[4 * 128 + 1 * 4 : 4 * 128 + 2 * 4].copy_(snan_bytes)
        dst_k = torch.empty((2, 128), dtype=torch.float8_e4m3fn, device=self.device)
        dst_scale = torch.empty((2, 4), dtype=torch.uint8, device=self.device)
        block_table = torch.tensor([[0]], dtype=torch.int32, device=self.device)
        cu_seq_lens = torch.tensor([0, 2], dtype=torch.int32, device=self.device)
        rtp_llm_ops.cp_gather_indexer_k_quant_cache(
            kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
        )
        torch.cuda.synchronize()
        self.assertEqual(dst_scale[1].tolist(), snan_bytes.tolist())


if __name__ == "__main__":
    main()
