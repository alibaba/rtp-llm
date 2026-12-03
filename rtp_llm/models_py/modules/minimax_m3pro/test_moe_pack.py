import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.minimax_m3pro import moe_pack
from rtp_llm.models_py.modules.minimax_m3pro.moe_pack import pack_m3pro_nvfp4_inputs


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProMoePackTest(unittest.TestCase):
    def test_pack_matches_group16_quantization_contract(self):
        torch.manual_seed(53)
        rows, hidden, topk = 3, 7168, 4
        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(rows, topk, dtype=torch.float32, device="cuda")
        indices = torch.randint(0, 384, (rows, topk), dtype=torch.int64, device="cuda")
        buffer = SimpleNamespace(
            num_topk=topk,
            num_max_tokens_per_rank=rows,
            x=torch.empty(rows, hidden // 2, dtype=torch.int8, device="cuda"),
            x_sf=torch.empty(rows, hidden // 64, dtype=torch.int32, device="cuda"),
            x_gsf=torch.empty(rows, dtype=torch.float32, device="cuda"),
            topk_idx=torch.empty(rows, topk, dtype=torch.int64, device="cuda"),
            topk_weights=torch.empty(rows, topk, dtype=torch.float32, device="cuda"),
        )
        pack_m3pro_nvfp4_inputs(x, weights, indices, buffer)
        torch.testing.assert_close(buffer.topk_weights, weights, rtol=0, atol=0)
        self.assertTrue(torch.equal(buffer.topk_idx, indices))
        expected_global = x.float().abs().amax(-1) / (6.0 * 448.0)
        torch.testing.assert_close(buffer.x_gsf, expected_global, rtol=2e-6, atol=1e-12)

        packed = buffer.x.view(torch.uint8)
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
        levels = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device="cuda",
        )
        scale_code = buffer.x_sf.view(torch.uint8).reshape(rows, hidden // 16)
        scale = scale_code.view(torch.float8_e4m3fn).float() * buffer.x_gsf[:, None]
        dequantized = levels[codes] * scale.repeat_interleave(16, -1)
        error = (dequantized - x.float()).abs().reshape(rows, -1, 16)
        bound = scale.reshape(rows, -1, 1) * 1.01 + 2e-3
        self.assertTrue(bool((error <= bound).all()))

        buffer.topk_weights = torch.empty(rows, topk, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "share one device"):
            pack_m3pro_nvfp4_inputs(x, weights, indices, buffer)

    def test_gc_decode_matches_original_staging_bytes(self):
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest("requires SM100/103")
        from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

        setup_cutlass_import_path()
        import flashinfer
        from gc_moe.layout.nvfp4_gc_moe import (
            TOKEN_ALIGNMENT,
            NVFP4GCBufferLayout,
            scale_buffer_rows,
        )

        from rtp_llm.models_py.triton_kernels.moe.mega_moe_se_input_pack import (
            stage_mega_moe_se_shared_l1_scales,
        )

        capacity, hidden, topk = 256, 7168, 4
        x = torch.randn(capacity, hidden, dtype=torch.bfloat16, device="cuda")
        x[:, :32] = -0.0
        # Global scale 1, group scale 1: exercise FP4 round-to-nearest-even ties.
        x[0, -1] = 2688.0
        x[0, 32:48] = x.new_tensor(
            [
                -5,
                -3.5,
                -2.5,
                -1.75,
                -1.25,
                -0.75,
                -0.25,
                -0.0,
                0.0,
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                6,
            ]
        )
        weights = torch.rand((capacity, topk), device="cuda")
        ids = torch.randint(0, 384, (capacity, topk), device="cuda")

        for shared in (False, True):
            views = NVFP4GCBufferLayout(
                num_ranks=4,
                num_experts=384,
                capacity=capacity,
                topk=topk,
                hidden=hidden,
                intermediate=5120 if shared else 2560,
                ring_tokens=TOKEN_ALIGNMENT,
                sf_ring_tokens=scale_buffer_rows(TOKEN_ALIGNMENT),
                num_shared_experts=int(shared),
                routed_input_row=shared,
            ).views
            names = ["x", "x_sf", "x_gsf", "topk_idx", "topk_weights"]
            if shared:
                names.extend(("shared_l1_acts", "shared_l1_acts_sf"))

            def make_buffer():
                size = max(views[k].offset + views[k].nbytes for k in names)
                storage = torch.empty(size, dtype=torch.uint8, device="cuda")
                buffer = SimpleNamespace(
                    num_topk=topk, num_max_tokens_per_rank=capacity
                )
                for k in names:
                    v = views[k]
                    data = storage.narrow(0, v.offset, v.nbytes).view(
                        getattr(torch, v.dtype)
                    )
                    setattr(
                        buffer,
                        k,
                        (
                            data.as_strided(v.shape, v.stride)
                            if v.stride
                            else data.view(v.shape)
                        ),
                    )
                return storage, buffer

            ref_bytes, ref = make_buffer()
            actual_bytes, actual = make_buffer()
            for rows, tile in (
                (0, 16),
                (1, 16),
                (33, 16),
                (32, 32),
                (35, 64),
                (127, 128),
                (128, 128),
                (129, 128),
                (256, 128),
            ):
                with self.subTest(shared=shared, rows=rows, tile=tile), patch.object(
                    moe_pack, "_MOE_PACK_FUSED_ENABLED", False
                ):
                    ref_bytes.fill_(0x55)
                    actual_bytes.fill_(0x55)
                    args = x[:rows], weights[:rows], ids[:rows]
                    pack_m3pro_nvfp4_inputs(*args, ref)
                    if shared and rows:
                        q, scale = flashinfer.mxfp8_quantize(
                            args[0],
                            is_sf_swizzled_layout=False,
                            alignment=32,
                            backend="cute-dsl",
                        )
                        ref.shared_l1_acts[:rows].view(q.dtype).copy_(q)
                        stage_mega_moe_se_shared_l1_scales(
                            scale.reshape(rows, hidden // 32)
                            .contiguous()
                            .clamp_min(1)
                            .view(torch.int32),
                            ref.shared_l1_acts_sf,
                            rows,
                            tile,
                        )
                    pack_m3pro_nvfp4_inputs(
                        *args,
                        actual,
                        gc_decode=True,
                        shared_block_m=tile if shared else 0,
                    )
                    # Includes row gaps, active padding and the untouched tail.
                    self.assertTrue(torch.equal(actual_bytes, ref_bytes))

    def test_gc_se_interleaved_rows_match_contiguous_and_preserve_padding(self):
        rows, hidden, topk = 5, 7168, 4
        storage = torch.full((rows + 1, 4064), 0x33, dtype=torch.uint8, device="cuda")
        strided = SimpleNamespace(
            num_topk=topk,
            num_max_tokens_per_rank=rows,
            x=storage[:, :3584].view(torch.int8),
            x_sf=storage[:, 3584:4032].view(torch.int32),
            x_gsf=storage[:, 4032:4036].view(torch.float32)[:, 0],
            topk_weights=storage[:, 4036:4052].view(torch.float32),
            topk_idx=torch.empty((rows + 1, topk), dtype=torch.int64, device="cuda"),
        )
        names = ("x", "x_sf", "x_gsf", "topk_weights", "topk_idx")
        contiguous = SimpleNamespace(
            num_topk=topk,
            num_max_tokens_per_rank=rows,
            **{
                k: torch.empty_like(
                    getattr(strided, k), memory_format=torch.contiguous_format
                )
                for k in names
            },
        )
        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        scores = torch.rand(rows, topk, device="cuda")
        ids = torch.arange(rows * topk, device="cuda").reshape(rows, topk)
        for fused in (False, True):
            with self.subTest(fused=fused), patch.object(
                moe_pack, "_MOE_PACK_FUSED_ENABLED", fused
            ):
                storage.fill_(0x33)
                pack_m3pro_nvfp4_inputs(x, scores, ids, contiguous)
                pack_m3pro_nvfp4_inputs(x, scores, ids, strided)
                for k in names:
                    self.assertTrue(
                        torch.equal(
                            getattr(strided, k)[:rows], getattr(contiguous, k)[:rows]
                        ),
                        k,
                    )
                self.assertTrue((storage[:, 4052:] == 0x33).all())
                self.assertTrue((storage[rows] == 0x33).all())


if __name__ == "__main__":
    unittest.main()
